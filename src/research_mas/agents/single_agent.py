"""Single-agent ReAct baseline research execution arm."""

from __future__ import annotations

from research_mas.control.budget import BudgetExceededError
from research_mas.control.controller import ControlLayer
from research_mas.control.kill_switch import KillSwitchError
from research_mas.hitl.manager import HumanInterruptError
from research_mas.llm.client import LLMClient
from research_mas.llm.prompts import build_single_agent_messages
from research_mas.memory.checkpoint import CheckpointStore
from research_mas.middleware.base import GuardrailViolationError
from research_mas.schemas import (
    AgentAction,
    ExtractedClaim,
    RunState,
    SourceDocument,
    SubagentFindings,
    merge_sources,
)
from research_mas.tools.base import ToolContext
from research_mas.tools.builtins import WebFetchTool, WebSearchTool
from research_mas.tools.layer import ToolLayer
from research_mas.tools.registry import ToolAuthorizationError, ToolBelt


def _format_sources_summary(
    sources: dict[str, SourceDocument], *, max_chars: int = 300
) -> str:
    """Format collected SourceDocuments concisely for single-agent prompts."""
    if not sources:
        return ""
    lines: list[str] = []
    for sid, doc in sources.items():
        excerpt = (doc.extracted_text or doc.snippet or "").strip()
        if len(excerpt) > max_chars:
            excerpt = excerpt[: max_chars - 3] + "..."
        lines.append(f"[{sid}] {doc.title} | URL: {doc.url}")
        if excerpt:
            lines.append(f"  Excerpt: {excerpt}")
    return "\n".join(lines)


class SingleAgentArm:
    """Baseline single-agent ReAct loop dispatching through a scoped ToolBelt."""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolLayer | None,
        control: ControlLayer,
        checkpoints: CheckpointStore,
        *,
        tool_belt: ToolBelt | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.control = control
        self.checkpoints = checkpoints
        if tool_belt is not None:
            self.tool_belt = tool_belt
        elif tools is not None:
            self.tool_belt = ToolBelt(
                "single_agent",
                {
                    "web_search": WebSearchTool(tools),
                    "web_fetch": WebFetchTool(tools),
                },
                control=control,
                tracer=control.tracer,
            )
        else:
            raise ValueError("SingleAgentArm requires either `tool_belt` or `tools`.")

    async def run(self, state: RunState) -> list[SubagentFindings]:
        """Execute bounded single-agent ReAct research and checkpoint findings."""
        if (
            state.single_agent_findings is not None
            and state.single_agent_findings.status == "ok"
        ):
            return [state.single_agent_findings]

        max_steps = self.control.config.max_single_agent_steps
        history_steps: list[str] = []
        last_claims: list[ExtractedClaim] = []
        last_open_questions: list[str] = []
        findings: SubagentFindings | None = None
        tools_desc = self.tool_belt.prompt_descriptions()
        ctx = ToolContext(agent_id="single_agent", run_id=state.run_id)

        try:
            for step_idx in range(max_steps):
                messages = build_single_agent_messages(
                    query=state.query,
                    history_steps=history_steps,
                    sources_summary=_format_sources_summary(state.sources),
                    step_idx=step_idx,
                    max_steps=max_steps,
                    tools_description=tools_desc,
                    human_feedback=state.human_feedback,
                )
                action = await self.control.call_llm_structured(
                    self.llm,
                    "worker",
                    messages,
                    AgentAction,
                    component="single_agent",
                    step_name=f"step_{step_idx + 1}",
                    agent_id="single_agent",
                )

                if action.claims:
                    last_claims = list(action.claims)
                if action.open_questions:
                    last_open_questions = list(action.open_questions)

                if action.action == "finish":
                    summary = (action.summary or "").strip() or (
                        f"Completed research for: {state.query}"
                    )
                    findings = SubagentFindings(
                        brief_id="single_agent",
                        objective=state.query,
                        summary=summary,
                        claims=list(action.claims),
                        sources=list(state.sources.values()),
                        open_questions=list(action.open_questions),
                        status="ok",
                    )
                    break

                await self._handle_tool_action(state, action, history_steps, ctx)

            if findings is None:
                findings = SubagentFindings(
                    brief_id="single_agent",
                    objective=state.query,
                    summary=(
                        f"Reached maximum single-agent steps ({max_steps}) with "
                        f"{len(state.sources)} collected source(s)."
                    ),
                    claims=last_claims,
                    sources=list(state.sources.values()),
                    open_questions=last_open_questions,
                    status="partial",
                )
        except (KillSwitchError, HumanInterruptError):
            raise
        except BudgetExceededError as exc:
            findings = SubagentFindings(
                brief_id="single_agent",
                objective=state.query,
                summary=(
                    f"Stopped due to budget limit after collecting "
                    f"{len(state.sources)} source(s): {exc}"
                ),
                claims=last_claims,
                sources=list(state.sources.values()),
                open_questions=last_open_questions,
                status="budget_stopped",
                error=str(exc),
            )

        state.single_agent_findings = findings
        state.usage = self.control.budget.snapshot()
        self.checkpoints.save(state)
        return [findings]

    async def _handle_tool_action(
        self,
        state: RunState,
        action: AgentAction,
        history_steps: list[str],
        ctx: ToolContext,
    ) -> None:
        tool_name: str | None = None
        raw_args: dict[str, object] = {}
        if action.action == "search":
            tool_name = "web_search"
            raw_args = {
                "query": (action.query or "").strip() or state.query,
                "max_results": action.max_results,
            }
        elif action.action == "fetch":
            target_url = (action.url or "").strip()
            if not target_url:
                history_steps.append("[fetch] skipped: no URL provided")
                return
            tool_name = "web_fetch"
            raw_args = {"url": target_url}
        elif action.action == "tool":
            tool_name = (action.tool_name or "").strip()
            raw_args = dict(action.tool_args)

        if not tool_name:
            history_steps.append("[tool] skipped: no tool_name provided")
            return

        try:
            result = await self.tool_belt.call(
                tool_name,
                raw_args,
                ctx=ctx,
                state=state,
            )
        except (KillSwitchError, BudgetExceededError, HumanInterruptError):
            raise
        except (ToolAuthorizationError, GuardrailViolationError) as exc:
            history_steps.append(f"[{tool_name}] blocked: {exc}")
            return
        except Exception as exc:
            history_steps.append(f"[{tool_name}] -> error: {exc}")
            return

        if result.sources:
            state.sources = merge_sources(state.sources, result.sources)
        history_steps.append(result.observation)
