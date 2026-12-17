"""Typed per-run execution context replacing untyped runtime dicts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from research_mas.control.controller import ControlLayer
from research_mas.control.kill_switch import KillSwitch
from research_mas.hitl.manager import HITLManager, HumanReviewHandler
from research_mas.middleware import (
    MiddlewarePipeline,
    build_default_middleware_pipeline,
)
from research_mas.observability.tracer import TraceLogger
from research_mas.runtime.services import AppServices
from research_mas.schemas import RunState, TraceEvent
from research_mas.tools.base import BaseTool
from research_mas.tools.registry import ToolBelt, ToolPool


@dataclass
class RunContext:
    """Per-run dependencies scoped to a single ResearchSystem execution."""

    run_id: str
    services: AppServices
    tracer: TraceLogger
    kill_switch: KillSwitch
    control: ControlLayer
    hitl: HITLManager
    middleware: MiddlewarePipeline
    event_bus: Any = None

    @classmethod
    def create(
        cls,
        state: RunState,
        services: AppServices,
        *,
        hitl_handler: HumanReviewHandler | None = None,
        event_bus: Any = None,
    ) -> "RunContext":
        """Build a fresh RunContext for `state`, restoring prior usage/subagent counters."""
        cfg = services.config
        extra_sinks: list[Any] = []
        if event_bus is not None:
            from research_mas.observability.events import EventBusSink

            extra_sinks.append(EventBusSink(event_bus))

        tracer = TraceLogger(
            state.run_id,
            cfg.storage.traces_dir,
            extra_sinks=extra_sinks or None,
        )
        run_kill_file = cfg.storage.data_dir / f"KILL_{state.run_id}"
        kill_switch = KillSwitch(
            global_kill_file=cfg.storage.global_kill_file,
            run_kill_file=run_kill_file,
        )
        kill_switch.install_signal_handlers()

        control = ControlLayer(cfg.control, tracer, kill_switch=kill_switch)
        if state.usage.total_tokens > 0 or state.subagents_spawned > 0:
            control.restore_state(
                usage=state.usage,
                subagents_spawned=state.subagents_spawned,
            )

        resolved_handler = (
            hitl_handler if hitl_handler is not None else services.hitl_handler
        )
        hitl = HITLManager(
            cfg.hitl,
            handler=resolved_handler,
            control=control,
            tracer=tracer,
        )
        if services.middleware is not None:
            middleware = services.middleware.with_runtime(tracer=tracer, hitl=hitl)
        else:
            middleware = build_default_middleware_pipeline(
                cfg,
                tracer=tracer,
                hitl=hitl,
                llm=services.llm,
                control=control,
            )
        control.middleware = middleware

        return cls(
            run_id=state.run_id,
            services=services,
            tracer=tracer,
            kill_switch=kill_switch,
            control=control,
            hitl=hitl,
            middleware=middleware,
            event_bus=event_bus,
        )

    def bind_tools(
        self,
        agent_role: str,
        *,
        extra_tools: Sequence[BaseTool] | None = None,
    ) -> ToolBelt:
        """Bind a least-privilege ToolBelt for `agent_role`, optionally adding run-scoped tools."""
        pool = ToolPool()
        for tool in self.services.base_tool_pool.list_tools():
            pool.register(tool)
        if extra_tools:
            for tool in extra_tools:
                if not pool.has(tool.name):
                    pool.register(tool)

        policies = self.services.config.tools.agent_tool_policies
        if agent_role in policies:
            allowed = [name for name in policies[agent_role] if pool.has(name)]
        else:
            allowed = pool.names()

        return pool.bind(
            agent_role,
            allowed,
            cache=self.services.cache,
            control=self.control,
            tracer=self.tracer,
            middleware=self.middleware,
            hitl=self.hitl,
        )

    def emit(
        self,
        event_type: str,
        *,
        component: str = "lifecycle",
        step_name: str,
        agent_id: str = "main",
        round_idx: int | None = None,
        status: str = "ok",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Emit a structured lifecycle or trace event via TraceLogger."""
        self.tracer.log(
            TraceEvent(
                run_id=self.run_id,
                event_type=event_type,
                component=component,
                step_name=step_name,
                agent_id=agent_id,
                round_idx=round_idx,
                status=status,  # type: ignore[arg-type]
                metadata=dict(metadata or {}),
            )
        )
