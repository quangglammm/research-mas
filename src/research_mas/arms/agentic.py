"""Agentic orchestrator execution arm owning iterative subagents, synthesis, and citation."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from research_mas.agents.citation import CitationAgent
from research_mas.agents.orchestrator import OrchestratorArm
from research_mas.agents.subagent import SearchSubagent
from research_mas.agents.synthesizer import AnswerSynthesizer
from research_mas.arms.base import (
    build_fallback_draft,
    build_fallback_report,
    collect_findings,
)
from research_mas.control.budget import BudgetExceededError
from research_mas.schemas import ExecutionMode, FinalReport, RunState

if TYPE_CHECKING:
    from research_mas.runtime.context import RunContext


class AgenticOrchestratorArm:
    """Multi-agent orchestrator arm: recall -> iterative subagents -> synthesize -> cite."""

    name: ExecutionMode = "agentic"

    async def execute(self, state: RunState, ctx: "RunContext") -> FinalReport:
        """Execute multi-round parallel subagents, synthesis, and citation verification."""
        t0 = time.perf_counter()
        subagent_belt = ctx.bind_tools("search_subagent")
        subagent = SearchSubagent(ctx.services.llm, subagent_belt, ctx.control)
        orchestrator = OrchestratorArm(
            ctx.services.llm,
            subagent,
            ctx.control,
            ctx.services.checkpoints,
            ctx.services.knowledge_store,
            hitl=ctx.hitl,
            available_worker_tools=subagent_belt.allowed_names(),
        )
        synthesizer = AnswerSynthesizer(ctx.services.llm, ctx.control)
        citation_agent = CitationAgent(ctx.services.llm, ctx.control)

        budget_hit = False
        budget_reason = ""

        if state.draft is None and state.stage in (
            "init",
            "classified",
            "researching",
            "killed",
            "failed",
        ):
            findings = await orchestrator.run(state)
            if any(f.status == "budget_stopped" for f in findings):
                budget_hit = True
                budget_reason = "Research arm reached token or cost budget limit."
        else:
            findings = collect_findings(state)

        if state.draft is None:
            ctx.emit(
                "stage_changed",
                component="synthesizer",
                step_name="synthesize_start",
                metadata={"finding_count": len(findings)},
            )
            try:
                state.draft = await synthesizer.synthesize(
                    state.query,
                    "agentic",
                    findings,
                    state.sources,
                    state.recalled_knowledge,
                )
            except BudgetExceededError as exc:
                budget_hit = True
                budget_reason = str(exc)
                state.draft = build_fallback_draft(
                    state.query, findings, state.sources, budget_reason
                )
            state.stage = "synthesized"
            state.usage = ctx.control.budget.snapshot()
            ctx.services.checkpoints.save(state)

        if state.report is None:
            preferred_urls = {
                url
                for finding in findings
                for claim in finding.claims
                for url in claim.source_urls
            }
            ctx.emit(
                "stage_changed",
                component="citation_agent",
                step_name="cite_start",
                metadata={"source_count": len(state.sources)},
            )
            try:
                report = await citation_agent.cite(
                    state.run_id,
                    state.query,
                    "agentic",
                    state.draft,
                    state.sources,
                    preferred_urls=preferred_urls,
                )
            except BudgetExceededError as exc:
                budget_hit = True
                budget_reason = str(exc)
                report = build_fallback_report(
                    run_id=state.run_id,
                    query=state.query,
                    mode="agentic",
                    draft=state.draft,
                    sources=state.sources,
                    usage=ctx.control.budget.snapshot(),
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    status="partial_budget",
                    error=budget_reason,
                )

            if budget_hit:
                report.status = "partial_budget"
                if not report.error and budget_reason:
                    report.error = budget_reason

            report.usage = ctx.control.budget.snapshot()
            report.latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            state.report = report
            state.stage = "cited"
            state.usage = report.usage
            ctx.services.checkpoints.save(state)
            ctx.emit(
                "report_ready",
                component="citation_agent",
                step_name="cite_done",
                metadata={
                    "citation_coverage": report.citation_coverage,
                    "source_count": len(report.sources),
                },
            )

        assert state.report is not None
        return state.report
