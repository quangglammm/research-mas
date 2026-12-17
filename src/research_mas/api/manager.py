"""Async RunManager coordinating live ResearchSystem tasks, EventBuses, and HITL futures."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from research_mas.api.schemas import (
    CreateRunRequest,
    HITLDecisionRequest,
    ResumeRunRequest,
    RunDetailResponse,
    RunListItem,
    ToolInfoResponse,
    ToolsCatalogResponse,
)
from research_mas.config import AppConfig
from research_mas.control.kill_switch import clear_kill_file, write_kill_file
from research_mas.eval.taxonomy import FailureClassifier
from research_mas.hitl import AsyncQueueReviewHandler
from research_mas.observability import RunEventBus, TraceLogger
from research_mas.runner import ResearchSystem
from research_mas.runtime import AppServices
from research_mas.schemas import (
    EvalReport,
    ExecutionMode,
    InterruptRequest,
    InterruptResponse,
    RunState,
    TraceEvent,
    new_id,
)
from research_mas.tools.agent_tools import (
    InspectSourceTool,
    LoadSkillTool,
    ManagePlanTool,
    ScratchpadTool,
    VerifyCitationsTool,
)


@dataclass
class ActiveRun:
    """In-memory handle for a currently executing background research run."""

    run_id: str
    query: str
    mode: str
    config: AppConfig
    event_bus: RunEventBus
    hitl_handler: AsyncQueueReviewHandler | None
    task: asyncio.Task[Any] | None = None
    done: bool = False
    error: str | None = None
    state_snapshot: RunState | None = field(default=None)


class RunManager:
    """Manages active background runs, historical checkpoints, traces, and live HITL."""

    def __init__(
        self,
        base_config: AppConfig | None = None,
        *,
        llm_factory: Any = None,
        search_backend_factory: Any = None,
        fetch_backend_factory: Any = None,
    ) -> None:
        self.base_config = base_config or AppConfig.from_env()
        self.base_config.storage.ensure_dirs()
        self._llm_factory = llm_factory
        self._search_backend_factory = search_backend_factory
        self._fetch_backend_factory = fetch_backend_factory
        self._active: dict[str, ActiveRun] = {}
        self._services = AppServices.from_config(self.base_config)

    @property
    def services(self) -> AppServices:
        return self._services

    def _build_run_config(
        self,
        *,
        use_mock: bool | None = None,
        hitl_enabled: bool | None = None,
        hitl_gates: list[Any] | None = None,
        max_tokens: int | None = None,
        max_rounds: int | None = None,
        max_single_steps: int | None = None,
    ) -> AppConfig:
        cfg = self.base_config.model_copy(deep=True)
        if use_mock is not None:
            cfg.use_mock = use_mock
        if hitl_enabled is not None:
            cfg.hitl.enabled = hitl_enabled
        if cfg.hitl.enabled:
            cfg.hitl.mode = "interactive"
        if hitl_gates is not None:
            cfg.hitl.gates = list(hitl_gates)
        if max_tokens is not None:
            cfg.control.max_total_tokens = max_tokens
        if max_rounds is not None:
            cfg.control.max_rounds = max_rounds
        if max_single_steps is not None:
            cfg.control.max_single_agent_steps = max_single_steps
        cfg.storage.ensure_dirs()
        return cfg

    def _build_system(
        self,
        cfg: AppConfig,
        *,
        event_bus: RunEventBus,
        hitl_handler: AsyncQueueReviewHandler | None,
    ) -> ResearchSystem:
        llm = self._llm_factory(cfg) if self._llm_factory is not None else None
        search_backend = (
            self._search_backend_factory(cfg)
            if self._search_backend_factory is not None
            else None
        )
        fetch_backend = (
            self._fetch_backend_factory(cfg)
            if self._fetch_backend_factory is not None
            else None
        )
        return ResearchSystem(
            cfg,
            llm=llm,
            search_backend=search_backend,
            fetch_backend=fetch_backend,
            hitl_handler=hitl_handler,
            event_bus=event_bus,
        )

    def get_event_bus(self, run_id: str) -> RunEventBus | None:
        active = self._active.get(run_id)
        return active.event_bus if active is not None else None

    async def start_run(self, req: CreateRunRequest) -> ActiveRun:
        """Start a new research run in the background and return its ActiveRun handle."""
        run_id = req.run_id or new_id("run")
        mode_override: ExecutionMode | None = (
            None if req.mode == "auto" else req.mode  # type: ignore[assignment]
        )
        cfg = self._build_run_config(
            use_mock=req.use_mock,
            hitl_enabled=req.hitl_enabled,
            hitl_gates=req.hitl_gates,
            max_tokens=req.max_tokens,
            max_rounds=req.max_rounds,
            max_single_steps=req.max_single_steps,
        )

        # Ensure stale kill file for explicit run_id doesn't linger
        clear_kill_file(cfg.storage.data_dir / f"KILL_{run_id}")

        bus = RunEventBus(run_id)
        hitl_handler = AsyncQueueReviewHandler(event_bus=bus) if cfg.hitl.enabled else None
        system = self._build_system(cfg, event_bus=bus, hitl_handler=hitl_handler)

        active = ActiveRun(
            run_id=run_id,
            query=req.query,
            mode=req.mode,
            config=cfg,
            event_bus=bus,
            hitl_handler=hitl_handler,
            state_snapshot=RunState(
                run_id=run_id,
                query=req.query,
                mode_override=mode_override,
            ),
        )
        self._active[run_id] = active

        async def _runner() -> None:
            try:
                await system.run(
                    req.query,
                    mode_override=mode_override,
                    run_id=run_id,
                )
            except Exception as exc:
                active.error = str(exc)
            finally:
                active.done = True
                bus.close()

        active.task = asyncio.create_task(_runner(), name=f"research_run_{run_id}")
        return active

    async def resume_run(self, run_id: str, req: ResumeRunRequest) -> ActiveRun:
        """Resume a checkpointed run in the background."""
        state = self._services.checkpoints.load(run_id)
        cfg = self._build_run_config(
            hitl_enabled=req.hitl_enabled
            if req.hitl_enabled is not None
            else (state.stage == "awaiting_human"),
            hitl_gates=req.hitl_gates,
        )
        clear_kill_file(cfg.storage.data_dir / f"KILL_{run_id}")

        bus = RunEventBus(run_id)
        hitl_handler = AsyncQueueReviewHandler(event_bus=bus) if cfg.hitl.enabled else None
        system = self._build_system(cfg, event_bus=bus, hitl_handler=hitl_handler)

        mode = (
            state.classification.mode
            if state.classification is not None
            else (state.mode_override or "auto")
        )
        active = ActiveRun(
            run_id=run_id,
            query=state.query,
            mode=mode,
            config=cfg,
            event_bus=bus,
            hitl_handler=hitl_handler,
            state_snapshot=state,
        )
        self._active[run_id] = active

        async def _runner() -> None:
            try:
                await system.resume(
                    run_id,
                    decision=req.decision,
                    feedback=req.feedback,
                    modifications=req.modifications or None,
                )
            except Exception as exc:
                active.error = str(exc)
            finally:
                active.done = True
                bus.close()

        active.task = asyncio.create_task(_runner(), name=f"research_resume_{run_id}")
        return active

    async def submit_hitl(
        self, run_id: str, req: HITLDecisionRequest
    ) -> dict[str, Any]:
        """Resolve an awaiting HITL review either live in memory or via checkpoint resume."""
        active = self._active.get(run_id)
        if active is not None and not active.done and active.hitl_handler is not None:
            pending = active.hitl_handler.pending_requests()
            target_id = req.interrupt_id or (pending[0].interrupt_id if pending else None)
            if target_id is not None:
                ok = active.hitl_handler.resolve(
                    target_id,
                    InterruptResponse(
                        interrupt_id=target_id,
                        decision=req.decision,
                        feedback=req.feedback,
                        modifications=dict(req.modifications),
                    ),
                )
                if ok:
                    return {
                        "run_id": run_id,
                        "interrupt_id": target_id,
                        "resolved": True,
                        "mode": "live",
                    }

        state = self._services.checkpoints.load(run_id)
        if state.stage != "awaiting_human" or state.pending_interrupt is None:
            raise ValueError(
                f"Run {run_id!r} has no pending HITL interrupt (stage={state.stage!r})."
            )
        await self.resume_run(
            run_id,
            ResumeRunRequest(
                decision=req.decision,
                feedback=req.feedback,
                modifications=req.modifications,
            ),
        )
        return {
            "run_id": run_id,
            "interrupt_id": state.pending_interrupt.interrupt_id,
            "resolved": True,
            "mode": "resumed",
        }

    def kill_run(self, run_id: str, reason: str = "Killed via UI") -> dict[str, Any]:
        """Write per-run kill file and unblock any awaiting HITL futures."""
        target = self.base_config.storage.data_dir / f"KILL_{run_id}"
        write_kill_file(target, reason=reason)
        active = self._active.get(run_id)
        if active is not None and active.hitl_handler is not None:
            active.hitl_handler.cancel_all(reason)
        return {"run_id": run_id, "killed": True, "kill_file": str(target)}

    def list_runs(self) -> list[RunListItem]:
        """Return merged list of active and checkpointed runs ordered newest first."""
        items_by_id: dict[str, RunListItem] = {}
        for meta in self._services.checkpoints.list_runs():
            rid = str(meta["run_id"])
            total_tokens = 0
            cost_usd = 0.0
            citation_cov: float | None = None
            try:
                st = self._services.checkpoints.load(rid)
                total_tokens = st.usage.total_tokens
                cost_usd = st.usage.cost_usd
                if st.report is not None:
                    citation_cov = st.report.citation_coverage
            except Exception:
                pass
            active = self._active.get(rid)
            items_by_id[rid] = RunListItem(
                run_id=rid,
                query=str(meta.get("query", "")),
                stage=str(meta.get("stage", "")),
                mode=meta.get("mode"),
                active=bool(active is not None and not active.done),
                updated_at=str(meta.get("updated_at", "")),
                total_tokens=total_tokens,
                cost_usd=cost_usd,
                citation_coverage=citation_cov,
            )

        for rid, active in self._active.items():
            if rid not in items_by_id and active.state_snapshot is not None:
                st = active.state_snapshot
                items_by_id[rid] = RunListItem(
                    run_id=rid,
                    query=st.query,
                    stage=st.stage,
                    mode=active.mode,
                    active=not active.done,
                    updated_at=st.updated_at,
                )

        items = list(items_by_id.values())
        items.sort(key=lambda item: item.updated_at, reverse=True)
        return items

    def get_run_detail(self, run_id: str) -> RunDetailResponse:
        """Load full RunState, trace events, summary, failures, and pending HITL items."""
        active = self._active.get(run_id)
        is_active = bool(active is not None and not active.done)

        if self._services.checkpoints.exists(run_id):
            state = self._services.checkpoints.load(run_id)
        elif active is not None and active.state_snapshot is not None:
            state = active.state_snapshot
        else:
            raise FileNotFoundError(f"Run {run_id!r} not found")

        trace_path = self.base_config.storage.traces_dir / f"{run_id}.jsonl"
        events: list[TraceEvent]
        if trace_path.exists():
            events = TraceLogger.load_trace(trace_path)
        elif active is not None:
            events = active.event_bus.history()
        else:
            events = []

        summary = TraceLogger.summarize_events(run_id, events)
        failures = (
            FailureClassifier.classify(state.report, events)
            if state.report is not None
            else []
        )
        pending: list[InterruptRequest] = []
        if active is not None and active.hitl_handler is not None:
            pending.extend(active.hitl_handler.pending_requests())
        if not pending and state.pending_interrupt is not None:
            pending.append(state.pending_interrupt)

        return RunDetailResponse(
            state=state,
            active=is_active,
            events=events,
            trace_summary=summary,
            failures=failures,
            pending_interrupts=pending,
        )

    def get_tools_catalog(self) -> ToolsCatalogResponse:
        """Return all built-in + single-agent tools and role assignment policies."""
        dummy_state = RunState(run_id="catalog", query="catalog")
        all_tools = list(self._services.base_tool_pool.list_tools()) + [
            LoadSkillTool(self._services.skill_registry, dummy_state),
            ManagePlanTool(dummy_state),
            ScratchpadTool(dummy_state),
            InspectSourceTool(dummy_state),
            VerifyCitationsTool(dummy_state),
        ]
        policies = self.base_config.tools.agent_tool_policies
        tool_infos: list[ToolInfoResponse] = []
        seen: set[str] = set()
        for tool in all_tools:
            if tool.name in seen:
                continue
            seen.add(tool.name)
            assigned = [role for role, names in policies.items() if tool.name in names]
            tool_infos.append(
                ToolInfoResponse(
                    name=tool.name,
                    description=tool.description,
                    risk_level=tool.risk_level,
                    cacheable=tool.cacheable,
                    args_schema=tool.args_schema.model_json_schema(),
                    assigned_roles=assigned,
                )
            )
        return ToolsCatalogResponse(tools=tool_infos, policies=policies)

    def list_evals(self) -> list[dict[str, Any]]:
        """List saved EvalReport JSON summaries newest-first."""
        evals_dir = self.base_config.storage.evals_dir
        if not evals_dir.exists():
            return []
        items: list[dict[str, Any]] = []
        for path in sorted(
            evals_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            try:
                report = EvalReport.model_validate_json(path.read_text(encoding="utf-8"))
                items.append(
                    {
                        "eval_id": report.eval_id,
                        "created_at": report.created_at,
                        "arms": report.arms,
                        "case_count": len(report.results),
                        "arm_summaries": report.arm_summaries,
                        "failure_counts": report.failure_counts,
                    }
                )
            except Exception:
                continue
        return items

    def get_eval(self, eval_id: str) -> EvalReport:
        """Load a single EvalReport JSON by eval_id."""
        path = self.base_config.storage.evals_dir / f"{eval_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"EvalReport {eval_id!r} not found")
        return EvalReport.model_validate_json(path.read_text(encoding="utf-8"))
