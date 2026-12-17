"""Standalone Single-Agent ReAct execution arm with skills, planning, scratchpad, and deterministic citation verification."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from research_mas.agents.citation_verifier import verify_and_format_citations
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
    ClaimVerification,
    ExecutionMode,
    ExtractedClaim,
    FinalReport,
    PlanStep,
    RunState,
    SourceDocument,
    SubagentFindings,
    merge_sources,
)
from research_mas.skills.registry import SkillRegistry
from research_mas.tools.agent_tools import (
    InspectSourceTool,
    LoadSkillTool,
    ManagePlanTool,
    ScratchpadTool,
    VerifyCitationsTool,
)
from research_mas.tools.base import ToolContext
from research_mas.tools.registry import ToolAuthorizationError, ToolBelt

if TYPE_CHECKING:
    from research_mas.runtime.context import RunContext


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


def _claims_to_verifications(
    claims: list[ExtractedClaim],
    sources: dict[str, SourceDocument],
    fallback_sids: list[str],
) -> list[ClaimVerification]:
    """Convert agent-extracted claims into ClaimVerification objects for deterministic checking."""
    by_url = {doc.url: sid for sid, doc in sources.items()}
    checks: list[ClaimVerification] = []
    for claim in claims:
        sids: list[str] = []
        for url in claim.source_urls:
            sid = by_url.get(url)
            if sid and sid not in sids:
                sids.append(sid)
        if not sids and fallback_sids:
            sids = list(fallback_sids[:1])
        checks.append(
            ClaimVerification(
                claim=claim.claim,
                source_ids=sids,
                status="supported" if sids else "unsupported",
                note=claim.evidence[:200] if claim.evidence else "",
            )
        )
    return checks


def _build_direct_markdown(
    state: RunState,
    action: AgentAction | None,
    claims: list[ExtractedClaim],
    summary: str,
) -> tuple[str, str, list[str]]:
    """Resolve title, markdown body with [S#] markers, and used_source_ids directly from the single agent."""
    title = (
        action.title.strip()
        if action and action.title and action.title.strip()
        else f"Research Report: {state.query[:80]}"
    )
    used_sids = list(action.used_source_ids) if action else []

    if action and action.answer_markdown and action.answer_markdown.strip():
        body = action.answer_markdown.strip()
    else:
        available_sids = list(state.sources.keys())
        by_url = {doc.url: sid for sid, doc in state.sources.items()}
        sections: list[str] = []
        if summary:
            lead_cite = f" [{available_sids[0]}]" if available_sids else ""
            sections.append(f"## Overview\n\n{summary}{lead_cite}")
        if claims:
            bullets: list[str] = []
            for idx, c in enumerate(claims):
                c_sids = [by_url[u] for u in c.source_urls if u in by_url]
                if not c_sids and available_sids:
                    c_sids = [available_sids[idx % len(available_sids)]]
                for sid in c_sids:
                    if sid not in used_sids:
                        used_sids.append(sid)
                markers = "".join(f"[{sid}]" for sid in c_sids)
                bullets.append(
                    f"- {c.claim}" + (f" {markers}" if markers else "")
                )
            sections.append("## Key Findings\n\n" + "\n".join(bullets))
        if state.scratchpad:
            note_lines = [
                f"- **{k}**: {v[:300]}" for k, v in state.scratchpad.items() if v.strip()
            ]
            if note_lines:
                sections.append("## Working Notes\n\n" + "\n".join(note_lines))
        body = (
            "\n\n".join(sections)
            if sections
            else f"## Overview\n\nCompleted research for: {state.query}"
        )

    if not used_sids and state.sources:
        by_url = {doc.url: sid for sid, doc in state.sources.items()}
        for claim in claims:
            for u in claim.source_urls:
                sid = by_url.get(u)
                if sid and sid not in used_sids:
                    used_sids.append(sid)

    return title, body, used_sids


class SingleAgentArm:
    """Standalone single-agent ReAct loop with skills, tools, and deterministic citation checking.

    Makes zero calls to AnswerSynthesizer or CitationAgent LLMs.
    """

    name: ExecutionMode = "single"

    def __init__(
        self,
        llm: LLMClient | None = None,
        tool_belt: ToolBelt | None = None,
        control: ControlLayer | None = None,
        checkpoints: CheckpointStore | None = None,
        *,
        skill_registry: SkillRegistry | None = None,
    ) -> None:
        self.llm = llm
        self.tool_belt = tool_belt
        self.control = control
        self.checkpoints = checkpoints
        self.skill_registry = skill_registry

    def _build_local_tools(
        self,
        state: RunState,
        skills: SkillRegistry,
        ctx: "RunContext | None",
    ) -> list[Any]:
        def _on_skill(skill_name: str) -> None:
            if ctx is not None:
                ctx.emit(
                    "skill_loaded",
                    component="single_agent",
                    step_name="load_skill",
                    metadata={"skill_name": skill_name},
                )

        def _on_plan(steps: list[PlanStep]) -> None:
            if ctx is not None:
                ctx.emit(
                    "plan_updated",
                    component="single_agent",
                    step_name="manage_plan",
                    metadata={"steps": [s.model_dump() for s in steps]},
                )

        def _on_scratchpad(pad: dict[str, str]) -> None:
            if ctx is not None:
                ctx.emit(
                    "scratchpad_updated",
                    component="single_agent",
                    step_name="scratchpad",
                    metadata={"keys": list(pad.keys())},
                )

        return [
            LoadSkillTool(skills, state, on_skill_loaded=_on_skill),
            ManagePlanTool(state, on_plan_updated=_on_plan),
            ScratchpadTool(state, on_scratchpad_updated=_on_scratchpad),
            InspectSourceTool(state),
            VerifyCitationsTool(state),
        ]

    async def execute(self, state: RunState, ctx: "RunContext") -> FinalReport:
        """Execute standalone single-agent research and return a verified FinalReport."""
        skills = self.skill_registry or ctx.services.skill_registry
        extra_tools = self._build_local_tools(state, skills, ctx)
        belt = ctx.bind_tools("single_agent", extra_tools=extra_tools)
        return await self._execute_loop(
            state,
            llm=ctx.services.llm,
            tool_belt=belt,
            control=ctx.control,
            checkpoints=ctx.services.checkpoints,
            skills=skills,
            ctx=ctx,
        )

    async def run(self, state: RunState) -> list[SubagentFindings]:
        """Direct helper for unit tests calling SingleAgentArm without RunContext."""
        if (
            self.llm is None
            or self.tool_belt is None
            or self.control is None
            or self.checkpoints is None
        ):
            raise RuntimeError(
                "SingleAgentArm.run() requires llm, tool_belt, control, and checkpoints; "
                "use execute(state, ctx) when running via ArmRegistry."
            )
        skills = self.skill_registry or SkillRegistry()
        await self._execute_loop(
            state,
            llm=self.llm,
            tool_belt=self.tool_belt,
            control=self.control,
            checkpoints=self.checkpoints,
            skills=skills,
            ctx=None,
        )
        assert state.single_agent_findings is not None
        return [state.single_agent_findings]

    async def _execute_loop(
        self,
        state: RunState,
        *,
        llm: LLMClient,
        tool_belt: ToolBelt,
        control: ControlLayer,
        checkpoints: CheckpointStore,
        skills: SkillRegistry,
        ctx: "RunContext | None",
    ) -> FinalReport:
        t0 = time.perf_counter()
        if state.report is not None and state.stage == "completed":
            return state.report

        max_steps = control.config.max_single_agent_steps
        history_steps = list(state.single_agent_history)
        last_claims: list[ExtractedClaim] = []
        last_open_questions: list[str] = []
        finish_action: AgentAction | None = None
        findings: SubagentFindings | None = None
        tools_desc = tool_belt.prompt_descriptions()
        skills_catalog = skills.catalog_prompt()
        tool_ctx = ToolContext(agent_id="single_agent", run_id=state.run_id)
        budget_error: str | None = None

        try:
            start_step = min(len(history_steps), max(0, max_steps - 1))
            for step_idx in range(start_step, max_steps):
                messages = build_single_agent_messages(
                    query=state.query,
                    history_steps=history_steps,
                    sources_summary=_format_sources_summary(state.sources),
                    step_idx=step_idx,
                    max_steps=max_steps,
                    tools_description=tools_desc,
                    skills_catalog=skills_catalog,
                    loaded_skills=state.loaded_skills,
                    agent_plan=state.agent_plan,
                    scratchpad=state.scratchpad,
                    human_feedback=state.human_feedback,
                )
                action = await control.call_llm_structured(
                    llm,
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
                    finish_action = action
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

                await self._handle_tool_action(
                    state, action, history_steps, tool_ctx, tool_belt
                )
                state.single_agent_history = list(history_steps)
                state.usage = control.budget.snapshot()
                checkpoints.save(state)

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
            state.single_agent_history = list(history_steps)
            raise
        except BudgetExceededError as exc:
            budget_error = str(exc)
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
                error=budget_error,
            )

        state.single_agent_history = list(history_steps)
        state.single_agent_findings = findings

        active_claims = (
            list(finish_action.claims) if finish_action and finish_action.claims else last_claims
        )
        title, draft_md, used_sids = _build_direct_markdown(
            state, finish_action, active_claims, findings.summary
        )
        claim_checks = _claims_to_verifications(active_claims, state.sources, used_sids)
        verified = verify_and_format_citations(
            draft_md,
            used_sids,
            claim_checks,
            state.sources,
        )

        report_status = "partial_budget" if budget_error is not None else "completed"
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        report = FinalReport(
            run_id=state.run_id,
            query=state.query,
            mode="single",
            title=title,
            markdown=verified.final_markdown,
            citations=verified.citations,
            claim_checks=verified.claim_checks,
            unsupported_claims=verified.unsupported_claims,
            citation_coverage=verified.citation_coverage,
            sources=list(state.sources.values()),
            usage=control.budget.snapshot(),
            latency_ms=latency_ms,
            status=report_status,  # type: ignore[arg-type]
            error=budget_error,
        )
        state.report = report
        state.stage = "cited"
        state.usage = report.usage
        checkpoints.save(state)
        if ctx is not None:
            ctx.emit(
                "report_ready",
                component="single_agent",
                step_name="finish",
                metadata={
                    "citation_coverage": report.citation_coverage,
                    "source_count": len(report.sources),
                    "loaded_skills": list(state.loaded_skills),
                },
            )
        return report

    async def _handle_tool_action(
        self,
        state: RunState,
        action: AgentAction,
        history_steps: list[str],
        ctx: ToolContext,
        tool_belt: ToolBelt,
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
            result = await tool_belt.call(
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
