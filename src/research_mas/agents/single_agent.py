"""Single-agent ReAct baseline research execution arm."""

from __future__ import annotations

from research_mas.control.budget import BudgetExceededError
from research_mas.control.controller import ControlLayer
from research_mas.control.kill_switch import KillSwitchError
from research_mas.llm.client import LLMClient
from research_mas.llm.prompts import build_single_agent_messages
from research_mas.memory.checkpoint import CheckpointStore
from research_mas.schemas import (
    AgentAction,
    ExtractedClaim,
    RunState,
    SourceDocument,
    SubagentFindings,
    merge_sources,
)
from research_mas.tools.layer import ToolLayer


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
    """Baseline single-agent ReAct loop calling search and fetch tools directly."""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolLayer,
        control: ControlLayer,
        checkpoints: CheckpointStore,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.control = control
        self.checkpoints = checkpoints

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

        try:
            for step_idx in range(max_steps):
                messages = build_single_agent_messages(
                    query=state.query,
                    history_steps=history_steps,
                    sources_summary=_format_sources_summary(state.sources),
                    step_idx=step_idx,
                    max_steps=max_steps,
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

                if action.action == "search":
                    await self._handle_search(state, action, history_steps)
                elif action.action == "fetch":
                    await self._handle_fetch(state, action, history_steps)
                elif action.action == "finish":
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
        except KillSwitchError:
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

    async def _handle_search(
        self,
        state: RunState,
        action: AgentAction,
        history_steps: list[str],
    ) -> None:
        search_query = (action.query or "").strip() or state.query
        try:
            results, _ = await self.tools.search(
                search_query,
                max_results=action.max_results,
                agent_id="single_agent",
            )
        except (KillSwitchError, BudgetExceededError):
            raise
        except Exception as exc:
            history_steps.append(f"[search] query={search_query!r} -> error: {exc}")
            return

        new_docs = [
            SourceDocument(
                source_id="",
                url=item.url,
                title=item.title or item.url,
                snippet=item.snippet,
                retrieved_by="single_agent",
            )
            for item in results
            if item.url
        ]
        if new_docs:
            state.sources = merge_sources(state.sources, new_docs)
        url_preview = ", ".join(item.url for item in results[:5] if item.url) or "none"
        history_steps.append(
            f"[search] query={search_query!r} -> {len(results)} result(s): {url_preview}"
        )

    async def _handle_fetch(
        self,
        state: RunState,
        action: AgentAction,
        history_steps: list[str],
    ) -> None:
        target_url = (action.url or "").strip()
        if not target_url:
            history_steps.append("[fetch] skipped: no URL provided")
            return
        try:
            page, _ = await self.tools.fetch(
                target_url,
                agent_id="single_agent",
            )
        except (KillSwitchError, BudgetExceededError):
            raise
        except Exception as exc:
            history_steps.append(f"[fetch] url={target_url!r} -> error: {exc}")
            return

        if page.url:
            state.sources = merge_sources(
                state.sources,
                [
                    SourceDocument(
                        source_id="",
                        url=page.url,
                        title=page.title or page.url,
                        extracted_text=page.content,
                        retrieved_by="single_agent",
                    )
                ],
            )
        history_steps.append(
            f"[fetch] url={page.url!r} status={page.status_code} "
            f"title={page.title!r} chars={len(page.content)}"
        )
