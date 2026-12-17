"""Thin ResearchSystem coordinator delegating infra to AppServices, per-run deps to RunContext, and execution to ArmRegistry."""

from __future__ import annotations

import time
from typing import Any

from research_mas.agents.classifier import QueryClassifier
from research_mas.arms.base import (
    build_fallback_draft,
    build_fallback_report,
    collect_findings,
)
from research_mas.config import AppConfig
from research_mas.control.budget import BudgetExceededError
from research_mas.control.controller import ControlLayer
from research_mas.control.kill_switch import KillSwitchError
from research_mas.eval.judge import LLMJudge
from research_mas.hitl.manager import (
    HITLManager,
    HumanInterruptError,
    HumanReviewHandler,
)
from research_mas.llm.client import LLMClient
from research_mas.memory.checkpoint import CheckpointStore
from research_mas.memory.knowledge_store import KnowledgeStore
from research_mas.middleware import (
    GuardrailViolationError,
    MiddlewarePipeline,
    redact_pii,
)
from research_mas.observability.tracer import TraceLogger
from research_mas.runtime import (
    AppServices,
    ArmRegistry,
    RunContext,
    build_default_arm_registry,
)
from research_mas.schemas import (
    ExecutionMode,
    FinalReport,
    HITLDecisionType,
    KnowledgeEntry,
    ResearchRequest,
    RunState,
    SubagentFindings,
    new_id,
)
from research_mas.skills.registry import SkillRegistry
from research_mas.tools.cache import DiskCache
from research_mas.tools.fetch import FetchBackend
from research_mas.tools.registry import ToolPool
from research_mas.tools.search import SearchBackend


def _extract_knowledge_entries(
    state: RunState,
    findings: list[SubagentFindings],
) -> list[KnowledgeEntry]:
    """Convert verified high-confidence findings into cross-run KnowledgeEntry items."""
    by_url = {doc.url: doc for doc in state.sources.values()}
    entries: list[KnowledgeEntry] = []

    for finding in findings:
        if finding.status == "failed":
            continue
        for claim in finding.claims:
            if claim.confidence < 0.6 or not claim.claim.strip():
                continue
            target_urls = claim.source_urls or [doc.url for doc in finding.sources[:1]]
            if not target_urls:
                continue
            primary_url = target_urls[0]
            doc = by_url.get(primary_url)
            entries.append(
                KnowledgeEntry(
                    run_id=state.run_id,
                    query=state.query,
                    claim=claim.claim.strip(),
                    evidence=claim.evidence.strip() or finding.summary[:300],
                    source_url=primary_url,
                    source_title=doc.title if doc else "",
                    confidence=claim.confidence,
                )
            )
    return entries


class ResearchSystem:
    """Thin facade coordinating run lifecycle, guardrails, HITL gates, and memory persistence."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        llm: LLMClient | None = None,
        search_backend: SearchBackend | None = None,
        fetch_backend: FetchBackend | None = None,
        tool_pool: ToolPool | None = None,
        middleware: MiddlewarePipeline | None = None,
        hitl_handler: HumanReviewHandler | None = None,
        skill_registry: SkillRegistry | None = None,
        services: AppServices | None = None,
        arms: ArmRegistry | None = None,
        event_bus: Any = None,
    ) -> None:
        self.services = services or AppServices.from_config(
            config,
            llm=llm,
            search_backend=search_backend,
            fetch_backend=fetch_backend,
            tool_pool=tool_pool,
            middleware=middleware,
            hitl_handler=hitl_handler,
            skill_registry=skill_registry,
        )
        self.arms = arms or build_default_arm_registry()
        self.event_bus = event_bus
        self.tool_pool = tool_pool

    @property
    def config(self) -> AppConfig:
        return self.services.config

    @property
    def llm(self) -> LLMClient:
        return self.services.llm

    @property
    def search_backend(self) -> SearchBackend:
        return self.services.search_backend

    @property
    def fetch_backend(self) -> FetchBackend:
        return self.services.fetch_backend

    @property
    def cache(self) -> DiskCache:
        return self.services.cache

    @property
    def checkpoints(self) -> CheckpointStore:
        return self.services.checkpoints

    @property
    def knowledge_store(self) -> KnowledgeStore:
        return self.services.knowledge_store

    @property
    def skill_registry(self) -> SkillRegistry:
        return self.services.skill_registry

    @property
    def middleware(self) -> MiddlewarePipeline | None:
        return self.services.middleware

    @middleware.setter
    def middleware(self, value: MiddlewarePipeline | None) -> None:
        self.services.middleware = value

    @property
    def hitl_handler(self) -> HumanReviewHandler | None:
        return self.services.hitl_handler

    @hitl_handler.setter
    def hitl_handler(self, value: HumanReviewHandler | None) -> None:
        self.services.hitl_handler = value

    def build_judge(self, run_id: str | None = None) -> LLMJudge:
        """Create an LLMJudge instance wired to a fresh ControlLayer and TraceLogger."""
        rid = run_id or new_id("judge")
        tracer = TraceLogger(rid, self.config.storage.traces_dir)
        control = ControlLayer(self.config.control, tracer)
        return LLMJudge(self.llm, control)

    async def run(
        self,
        query: str,
        *,
        mode_override: ExecutionMode | None = None,
        run_id: str | None = None,
    ) -> FinalReport:
        """Execute a new research run from scratch and return the cited FinalReport."""
        req = (
            ResearchRequest(query=query, mode_override=mode_override, run_id=run_id)
            if run_id is not None
            else ResearchRequest(query=query, mode_override=mode_override)
        )
        state = RunState(
            run_id=req.run_id,
            query=req.query,
            mode_override=req.mode_override,
        )
        return await self._execute_state(state)

    async def resume(
        self,
        run_id: str,
        *,
        decision: HITLDecisionType | None = None,
        feedback: str = "",
        modifications: dict[str, Any] | None = None,
    ) -> FinalReport:
        """Load a saved checkpoint by run_id and resume execution from the last stage."""
        state = self.checkpoints.load(run_id)
        if state.stage == "completed" and state.report is not None:
            return state.report
        if state.stage == "blocked":
            raise GuardrailViolationError(
                state.error or "Run was previously blocked by a guardrail.",
                rule="checkpoint_blocked",
                stage="resume",
            )
        await HITLManager.resolve_pending_on_resume(
            state,
            run_id=run_id,
            decision=decision,
            feedback=feedback,
            modifications=modifications,
            handler=self.hitl_handler,
            hitl_mode=self.config.hitl.mode,
            checkpoints=self.checkpoints,
        )
        if state.stage in ("killed", "failed"):
            state.error = None
        return await self._execute_state(state)

    async def _execute_state(self, state: RunState) -> FinalReport:
        t0 = time.perf_counter()
        await self.knowledge_store.initialize()
        ctx = RunContext.create(
            state,
            self.services,
            hitl_handler=self.hitl_handler,
            event_bus=self.event_bus,
        )
        mode: ExecutionMode = state.mode_override or "single"
        ctx.emit(
            "run_started",
            component="runner",
            step_name="start",
            metadata={"mode_override": state.mode_override},
        )

        try:
            # 0. Input Guardrail Middleware (persist initial checkpoint only after redaction)
            if state.stage == "init":
                guarded_query = await ctx.middleware.run_before_run(state.query, state)
                state.query = guarded_query
                self.checkpoints.save(state)

            # 1. Classify / Mode Override
            if state.classification is None:
                req = ResearchRequest(
                    query=state.query,
                    run_id=state.run_id,
                    mode_override=state.mode_override,
                )
                classifier = QueryClassifier(self.llm, ctx.control, ctx.tracer)
                state.classification = await classifier.classify(req)
                state.stage = "classified"
                state.usage = ctx.control.budget.snapshot()
                self.checkpoints.save(state)
                ctx.emit(
                    "classification_done",
                    component="classifier",
                    step_name="classified",
                    metadata={
                        "mode": state.classification.mode,
                        "complexity": state.classification.complexity,
                        "source": state.classification.source,
                    },
                )

            mode = state.classification.mode

            # 2. Execution Arm Dispatch
            if state.report is None and state.stage in (
                "init",
                "classified",
                "researching",
                "synthesized",
                "killed",
                "failed",
            ):
                if state.stage != "synthesized":
                    state.stage = "researching"
                    self.checkpoints.save(state)
                ctx.emit(
                    "stage_changed",
                    component="runner",
                    step_name="arm_execute",
                    metadata={"stage": state.stage, "mode": mode},
                )
                arm = self.arms.get(mode)
                state.report = await arm.execute(state, ctx)

            assert state.report is not None

            # 3. Post-Citation Low-Coverage HITL Gate
            if (
                ctx.hitl.find_resolved(state, "post_citation") is not None
                or (
                    ctx.hitl.is_gate_enabled("low_citation")
                    and state.report.citation_coverage
                    < self.config.hitl.min_citation_coverage
                )
            ):
                cit_resp = await ctx.hitl.request_review(
                    state,
                    gate="low_citation",
                    stage="post_citation",
                    summary=(
                        f"Citation coverage ({state.report.citation_coverage * 100:.1f}%) is below "
                        f"threshold ({self.config.hitl.min_citation_coverage * 100:.1f}%)."
                    ),
                    payload={
                        "citation_coverage": state.report.citation_coverage,
                        "unsupported_claims": state.report.unsupported_claims,
                    },
                    interrupt_id="post_citation",
                )
                if cit_resp is not None and cit_resp.decision == "reject":
                    raise KillSwitchError(
                        f"Human rejected low-citation report: {cit_resp.feedback or 'rejected'}"
                    )

            # 4. Output Guardrail Middleware
            state.report = await ctx.middleware.run_after_run(
                state.report, state=state
            )

            # 5. Persist Cross-Run Knowledge
            findings = collect_findings(state)
            entries = _extract_knowledge_entries(state, findings)
            if entries:
                entries = await ctx.middleware.run_before_memory_write(
                    entries, state=state
                )
                if entries:
                    await self.knowledge_store.add_entries(entries)

            state.stage = "completed"
            state.usage = ctx.control.budget.snapshot()
            self.checkpoints.save(state)
            ctx.emit(
                "run_finished",
                component="runner",
                step_name="completed",
                status="ok",
                metadata={
                    "report_status": state.report.status,
                    "mode": mode,
                },
            )
            return state.report

        except HumanInterruptError as exc:
            state.pending_interrupt = exc.request
            return self._finalize_error_report(
                state,
                exc,
                ctx=ctx,
                stage="awaiting_human",
                status="awaiting_human",
                mode=mode,
                t0=t0,
            )
        except GuardrailViolationError as exc:
            if (
                self.config.guardrails.enabled
                and self.config.guardrails.enable_pii_redaction
            ):
                state.query = redact_pii(state.query)[0]
            return self._finalize_error_report(
                state,
                exc,
                ctx=ctx,
                stage="blocked",
                status="blocked",
                mode=mode,
                t0=t0,
            )
        except KillSwitchError as exc:
            return self._finalize_error_report(
                state,
                exc,
                ctx=ctx,
                stage="killed",
                status="killed",
                mode=mode,
                t0=t0,
            )
        except BudgetExceededError as exc:
            return self._finalize_error_report(
                state,
                exc,
                ctx=ctx,
                stage=None,
                status="partial_budget",
                mode=mode,
                t0=t0,
            )
        except Exception as exc:
            return self._finalize_error_report(
                state,
                exc,
                ctx=ctx,
                stage="failed",
                status="failed",
                mode=mode,
                t0=t0,
            )

    def _finalize_error_report(
        self,
        state: RunState,
        exc: Exception,
        *,
        ctx: RunContext,
        stage: str | None,
        status: str,
        mode: ExecutionMode,
        t0: float,
    ) -> FinalReport:
        if stage is not None:
            state.stage = stage  # type: ignore[assignment]
        state.error = str(exc)
        state.usage = ctx.control.budget.snapshot()
        self.checkpoints.save(state)
        resolved_mode = (
            state.classification.mode if state.classification else mode
        )
        draft = state.draft or build_fallback_draft(
            state.query,
            collect_findings(state),
            state.sources,
            str(exc),
        )
        trace_status = {
            "awaiting_human": "awaiting_human",
            "blocked": "blocked",
            "killed": "killed",
            "partial_budget": "budget_exceeded",
        }.get(status, "error")
        ctx.emit(
            "run_finished",
            component="runner",
            step_name=status,
            status=trace_status,
            metadata={"report_status": status, "error": str(exc)},
        )
        return build_fallback_report(
            run_id=state.run_id,
            query=state.query,
            mode=resolved_mode,
            draft=draft,
            sources=state.sources,
            usage=state.usage,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            status=status,
            error=str(exc),
        )
