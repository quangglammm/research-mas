"""Isolated ReAct search subagent executing scoped SubagentBrief tasks."""

from __future__ import annotations

from research_mas.control.budget import BudgetExceededError
from research_mas.control.controller import ControlLayer
from research_mas.control.kill_switch import KillSwitchError
from research_mas.hitl.manager import HumanInterruptError
from research_mas.llm.client import LLMClient
from research_mas.llm.prompts import build_subagent_messages
from research_mas.middleware.base import GuardrailViolationError
from research_mas.schemas import (
    AgentAction,
    ExtractedClaim,
    InterruptResponse,
    ResearchPlan,
    RunState,
    SourceDocument,
    SubagentBrief,
    SubagentFindings,
)
from research_mas.tools.base import ToolContext
from research_mas.tools.builtins import WebFetchTool, WebSearchTool
from research_mas.tools.layer import ToolLayer
from research_mas.tools.registry import ToolAuthorizationError, ToolBelt


def _is_valid_http_url(url: str | None) -> bool:
    if not url:
        return False
    stripped = url.strip()
    return stripped.startswith("http://") or stripped.startswith("https://")


def normalize_briefs(briefs: list[SubagentBrief], prefix: str) -> list[SubagentBrief]:
    """Ensure every SubagentBrief has a non-empty, unique brief_id."""
    seen: set[str] = set()
    normalized: list[SubagentBrief] = []
    for idx, brief in enumerate(briefs, start=1):
        bid = brief.brief_id.strip()
        if not bid or bid in seen:
            candidate = f"{prefix}_{idx}"
            suffix = 1
            while candidate in seen:
                suffix += 1
                candidate = f"{prefix}_{idx}_{suffix}"
            bid = candidate
        seen.add(bid)
        normalized.append(
            brief.model_copy(update={"brief_id": bid})
            if bid != brief.brief_id
            else brief
        )
    return normalized


def apply_plan_decision(
    plan: ResearchPlan,
    resp: InterruptResponse | None,
    prefix: str,
) -> str:
    """Apply a human plan_approval decision to a ResearchPlan; returns 'proceed' or 'synthesize_now'."""
    if resp is None:
        return "proceed"
    if resp.decision == "reject":
        raise KillSwitchError(
            f"Human rejected plan: {resp.feedback.strip() or 'rejected'}"
        )
    if resp.decision == "synthesize_now":
        return "synthesize_now"
    if resp.decision == "modify":
        raw_subtasks = resp.modifications.get("subtasks")
        if isinstance(raw_subtasks, list) and raw_subtasks:
            updated = [SubagentBrief.model_validate(item) for item in raw_subtasks]
            plan.subtasks = normalize_briefs(updated, prefix)
        elif resp.feedback.strip():
            note = resp.feedback.strip()
            for brief in plan.subtasks:
                if note not in brief.focus_questions:
                    brief.focus_questions.append(note)
    return "proceed"


class SearchSubagent:
    """Executes a scoped search-and-tool ReAct loop within an isolated context."""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolLayer | None,
        control: ControlLayer,
        *,
        tool_belt: ToolBelt | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.control = control
        if tool_belt is not None:
            self.tool_belt = tool_belt
        elif tools is not None:
            self.tool_belt = ToolBelt(
                "search_subagent",
                {
                    "web_search": WebSearchTool(tools),
                    "web_fetch": WebFetchTool(tools),
                },
                control=control,
                tracer=control.tracer,
            )
        else:
            raise ValueError("SearchSubagent requires either `tool_belt` or `tools`.")

    @staticmethod
    def _resolve_search_query(action: AgentAction, brief: SubagentBrief) -> str:
        """Select action query, falling back to suggested queries or objective."""
        if action.query and action.query.strip():
            return action.query.strip()
        for candidate in brief.suggested_queries:
            if candidate.strip():
                return candidate.strip()
        return brief.objective

    @staticmethod
    def _merge_local_sources(
        brief_id: str,
        incoming: list[SourceDocument],
        seen_urls: dict[str, SourceDocument],
        local_sources: list[SourceDocument],
    ) -> None:
        """Merge tool-returned SourceDocuments into isolated subagent sources."""
        for doc in incoming:
            clean_url = doc.url.strip()
            if not clean_url:
                continue
            existing = seen_urls.get(clean_url)
            if existing is None:
                entry = SourceDocument(
                    source_id=f"{brief_id}_s{len(local_sources) + 1}",
                    url=clean_url,
                    title=doc.title.strip() or clean_url,
                    snippet=doc.snippet.strip(),
                    extracted_text=doc.extracted_text,
                    retrieved_by=brief_id,
                )
                seen_urls[clean_url] = entry
                local_sources.append(entry)
            else:
                if len(doc.extracted_text) > len(existing.extracted_text):
                    existing.extracted_text = doc.extracted_text
                if (
                    not existing.title or existing.title == existing.url
                ) and doc.title.strip():
                    existing.title = doc.title.strip()
                if not existing.snippet and doc.snippet.strip():
                    existing.snippet = doc.snippet.strip()

    async def run(
        self,
        brief: SubagentBrief,
        *,
        round_idx: int | None = None,
        state: RunState | None = None,
    ) -> SubagentFindings:
        """Run an isolated ReAct loop for the given brief and return SubagentFindings."""
        history_steps: list[str] = []
        local_sources: list[SourceDocument] = []
        seen_urls: dict[str, SourceDocument] = {}
        last_summary = ""
        last_claims: list[ExtractedClaim] = []
        last_open_questions: list[str] = []

        max_steps = min(brief.max_steps, self.control.config.max_subagent_steps)
        active_belt = (
            self.tool_belt.subset(brief.allowed_tools)
            if brief.allowed_tools is not None
            else self.tool_belt
        )
        tools_desc = active_belt.prompt_descriptions()
        feedback = state.human_feedback if state is not None else None
        ctx = ToolContext(
            agent_id=brief.brief_id,
            round_idx=round_idx,
            run_id=state.run_id if state is not None else "",
        )

        try:
            async with self.control.subagent_slot(brief.brief_id):
                for step_idx in range(max_steps):
                    action = await self.control.call_llm_structured(
                        self.llm,
                        "worker",
                        build_subagent_messages(
                            brief,
                            history_steps,
                            step_idx,
                            max_steps,
                            tools_description=tools_desc,
                            human_feedback=feedback,
                        ),
                        AgentAction,
                        component="subagent",
                        step_name=f"step_{step_idx + 1}",
                        agent_id=brief.brief_id,
                        round_idx=round_idx,
                    )
                    if action.summary:
                        last_summary = action.summary
                    elif action.thought:
                        last_summary = action.thought
                    if action.claims:
                        last_claims = list(action.claims)
                    if action.open_questions:
                        last_open_questions = list(action.open_questions)

                    if action.action == "finish":
                        return SubagentFindings(
                            brief_id=brief.brief_id,
                            objective=brief.objective,
                            summary=action.summary or action.thought,
                            claims=action.claims,
                            sources=list(local_sources),
                            open_questions=action.open_questions,
                            status="ok",
                        )

                    tool_name: str | None = None
                    raw_args: dict[str, object] = {}
                    if action.action == "search":
                        tool_name = "web_search"
                        raw_args = {
                            "query": self._resolve_search_query(action, brief),
                            "max_results": action.max_results,
                        }
                    elif action.action == "fetch":
                        if not _is_valid_http_url(action.url):
                            history_steps.append(
                                f"[fetch] Skipped invalid or missing URL: {action.url!r}."
                            )
                            continue
                        tool_name = "web_fetch"
                        raw_args = {"url": action.url.strip()}  # type: ignore[union-attr]
                    elif action.action == "tool":
                        tool_name = (action.tool_name or "").strip()
                        raw_args = dict(action.tool_args)

                    if not tool_name:
                        history_steps.append("[tool] Skipped action with missing tool_name.")
                        continue

                    try:
                        result = await active_belt.call(
                            tool_name,
                            raw_args,
                            ctx=ctx,
                            state=state,
                        )
                        self._merge_local_sources(
                            brief.brief_id,
                            result.sources,
                            seen_urls,
                            local_sources,
                        )
                        history_steps.append(result.observation)
                    except (KillSwitchError, BudgetExceededError, HumanInterruptError):
                        raise
                    except ToolAuthorizationError as exc:
                        history_steps.append(f"[tool_denied] {exc}")
                    except GuardrailViolationError as exc:
                        history_steps.append(f"[guardrail_blocked] {exc}")

            fallback_summary = (
                last_summary
                or f"Completed {max_steps} step(s) for '{brief.objective}' with {len(local_sources)} source(s)."
            )
            return SubagentFindings(
                brief_id=brief.brief_id,
                objective=brief.objective,
                summary=fallback_summary,
                claims=last_claims,
                sources=list(local_sources),
                open_questions=last_open_questions,
                status="partial",
            )
        except (KillSwitchError, HumanInterruptError):
            raise
        except BudgetExceededError as exc:
            return SubagentFindings(
                brief_id=brief.brief_id,
                objective=brief.objective,
                summary=last_summary
                or f"Stopped by budget limit after collecting {len(local_sources)} source(s).",
                claims=last_claims,
                sources=list(local_sources),
                open_questions=last_open_questions,
                status="budget_stopped",
                error=str(exc),
            )
        except Exception as exc:
            return SubagentFindings(
                brief_id=brief.brief_id,
                objective=brief.objective,
                summary=last_summary
                or f"Subagent failed after collecting {len(local_sources)} source(s).",
                claims=last_claims,
                sources=list(local_sources),
                open_questions=last_open_questions,
                status="failed",
                error=str(exc),
            )
