"""Composable middleware base classes, decisions, and execution pipeline."""

from __future__ import annotations

from abc import ABC
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from research_mas.schemas import FinalReport, KnowledgeEntry, RunState, TraceEvent

MiddlewareAction = Literal["allow", "sanitize", "block", "escalate"]


class GuardrailViolationError(RuntimeError):
    """Non-retryable error raised when a guardrail blocks execution."""

    def __init__(
        self,
        message: str,
        *,
        rule: str = "",
        stage: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.rule = rule
        self.stage = stage
        self.metadata = dict(metadata or {})


class MiddlewareDecision(BaseModel):
    """Outcome returned by a middleware hook."""

    action: MiddlewareAction = "allow"
    reason: str = ""
    rule: str = ""
    payload: Any = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Middleware(ABC):
    """Base class for composable guardrails and lifecycle middlewares."""

    name: str = "middleware"

    async def before_run(self, query: str, state: RunState) -> MiddlewareDecision:
        return MiddlewareDecision()

    async def before_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        ctx: Any,
        *,
        state: RunState | None = None,
    ) -> MiddlewareDecision:
        return MiddlewareDecision()

    async def after_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        result: Any,
        ctx: Any,
        *,
        state: RunState | None = None,
    ) -> MiddlewareDecision:
        return MiddlewareDecision()

    async def before_llm(
        self,
        role: str,
        messages: list[Any],
        *,
        state: RunState | None = None,
    ) -> MiddlewareDecision:
        return MiddlewareDecision()

    async def after_llm(
        self,
        role: str,
        output: Any,
        *,
        state: RunState | None = None,
    ) -> MiddlewareDecision:
        return MiddlewareDecision()

    async def before_memory_write(
        self,
        entries: list[KnowledgeEntry],
        *,
        state: RunState | None = None,
    ) -> MiddlewareDecision:
        return MiddlewareDecision()

    async def after_run(
        self,
        report: FinalReport,
        *,
        state: RunState | None = None,
    ) -> MiddlewareDecision:
        return MiddlewareDecision()


class MiddlewarePipeline:
    """Executes ordered middlewares across run, tool, LLM, and memory boundaries."""

    def __init__(
        self,
        middlewares: Sequence[Middleware] | None = None,
        *,
        tracer: Any = None,
        hitl: Any = None,
    ) -> None:
        self.middlewares: list[Middleware] = list(middlewares or [])
        self.tracer = tracer
        self.hitl = hitl

    def with_runtime(
        self,
        *,
        tracer: Any = None,
        hitl: Any = None,
    ) -> "MiddlewarePipeline":
        """Return a run-scoped pipeline copy without mutating shared tracer/hitl state."""
        return MiddlewarePipeline(
            self.middlewares,
            tracer=tracer if tracer is not None else self.tracer,
            hitl=hitl if hitl is not None else self.hitl,
        )

    def _log_intervention(
        self,
        *,
        hook: str,
        mw_name: str,
        decision: MiddlewareDecision,
        agent_id: str = "main",
        round_idx: int | None = None,
    ) -> None:
        if self.tracer is None or decision.action == "allow":
            return
        status_map: dict[MiddlewareAction, Literal["blocked", "sanitized", "awaiting_human", "ok"]] = {
            "block": "blocked",
            "sanitize": "sanitized",
            "escalate": "awaiting_human",
            "allow": "ok",
        }
        meta = dict(decision.metadata)
        meta["rule"] = decision.rule or mw_name
        if decision.reason:
            meta["reason"] = decision.reason
        self.tracer.log(
            TraceEvent(
                run_id=self.tracer.run_id,
                component="middleware",
                step_name=f"{hook}:{mw_name}",
                agent_id=agent_id,
                round_idx=round_idx,
                status=status_map[decision.action],
                error_type="GuardrailViolationError" if decision.action == "block" else None,
                metadata=meta,
            )
        )

    async def _resolve_decision(
        self,
        *,
        hook: str,
        mw_name: str,
        decision: MiddlewareDecision,
        current_payload: Any,
        state: RunState | None,
        agent_id: str = "main",
        round_idx: int | None = None,
    ) -> Any:
        if decision.action == "allow":
            return current_payload

        self._log_intervention(
            hook=hook,
            mw_name=mw_name,
            decision=decision,
            agent_id=agent_id,
            round_idx=round_idx,
        )

        if decision.action == "sanitize":
            return decision.payload if decision.payload is not None else current_payload

        if decision.action == "block":
            raise GuardrailViolationError(
                decision.reason or f"Blocked by {mw_name} at {hook}",
                rule=decision.rule or mw_name,
                stage=hook,
                metadata=decision.metadata,
            )

        # action == "escalate"
        if (
            self.hitl is not None
            and self.hitl.is_gate_enabled("guardrail_escalation")
            and state is not None
        ):
            rule_tag = decision.rule or mw_name
            resp = await self.hitl.request_review(
                state,
                gate="guardrail_escalation",
                stage=f"middleware:{hook}",
                summary=decision.reason or f"Guardrail {rule_tag} escalated at {hook}",
                payload={
                    "hook": hook,
                    "middleware": mw_name,
                    "rule": rule_tag,
                    "reason": decision.reason,
                    "metadata": decision.metadata,
                },
                interrupt_id=f"mw_{hook}_{rule_tag}",
            )
            if resp is not None:
                if resp.decision == "reject":
                    raise GuardrailViolationError(
                        decision.reason or f"Guardrail escalation rejected ({rule_tag})",
                        rule=rule_tag,
                        stage=hook,
                        metadata=decision.metadata,
                    )
                if resp.decision == "modify" and decision.payload is not None:
                    return decision.payload
                return current_payload

        if decision.payload is not None:
            return decision.payload

        raise GuardrailViolationError(
            decision.reason or f"Escalated by {mw_name} at {hook} (HITL disabled)",
            rule=decision.rule or mw_name,
            stage=hook,
            metadata=decision.metadata,
        )

    async def run_before_run(self, query: str, state: RunState) -> str:
        current = query
        for mw in self.middlewares:
            decision = await mw.before_run(current, state)
            current = await self._resolve_decision(
                hook="before_run",
                mw_name=mw.name,
                decision=decision,
                current_payload=current,
                state=state,
            )
        return current

    async def run_before_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        ctx: Any,
        *,
        state: RunState | None = None,
    ) -> dict[str, Any]:
        current = dict(args)
        agent_id = getattr(ctx, "agent_id", "main")
        round_idx = getattr(ctx, "round_idx", None)
        for mw in self.middlewares:
            decision = await mw.before_tool(tool_name, current, ctx, state=state)
            current = await self._resolve_decision(
                hook="before_tool",
                mw_name=mw.name,
                decision=decision,
                current_payload=current,
                state=state,
                agent_id=agent_id,
                round_idx=round_idx,
            )
        return current

    async def run_after_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        result: Any,
        ctx: Any,
        *,
        state: RunState | None = None,
    ) -> Any:
        current = result
        agent_id = getattr(ctx, "agent_id", "main")
        round_idx = getattr(ctx, "round_idx", None)
        for mw in self.middlewares:
            decision = await mw.after_tool(tool_name, args, current, ctx, state=state)
            current = await self._resolve_decision(
                hook="after_tool",
                mw_name=mw.name,
                decision=decision,
                current_payload=current,
                state=state,
                agent_id=agent_id,
                round_idx=round_idx,
            )
        return current

    async def run_before_llm(
        self,
        role: str,
        messages: list[Any],
        *,
        state: RunState | None = None,
    ) -> list[Any]:
        current = list(messages)
        for mw in self.middlewares:
            decision = await mw.before_llm(role, current, state=state)
            current = await self._resolve_decision(
                hook="before_llm",
                mw_name=mw.name,
                decision=decision,
                current_payload=current,
                state=state,
            )
        return current

    async def run_after_llm(
        self,
        role: str,
        output: Any,
        *,
        state: RunState | None = None,
    ) -> Any:
        current = output
        for mw in self.middlewares:
            decision = await mw.after_llm(role, current, state=state)
            current = await self._resolve_decision(
                hook="after_llm",
                mw_name=mw.name,
                decision=decision,
                current_payload=current,
                state=state,
            )
        return current

    async def run_before_memory_write(
        self,
        entries: list[KnowledgeEntry],
        *,
        state: RunState | None = None,
    ) -> list[KnowledgeEntry]:
        current = list(entries)
        for mw in self.middlewares:
            decision = await mw.before_memory_write(current, state=state)
            current = await self._resolve_decision(
                hook="before_memory_write",
                mw_name=mw.name,
                decision=decision,
                current_payload=current,
                state=state,
            )
        return current

    async def run_after_run(
        self,
        report: FinalReport,
        *,
        state: RunState | None = None,
    ) -> FinalReport:
        current = report
        for mw in self.middlewares:
            decision = await mw.after_run(current, state=state)
            current = await self._resolve_decision(
                hook="after_run",
                mw_name=mw.name,
                decision=decision,
                current_payload=current,
                state=state,
            )
        return current
