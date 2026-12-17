"""Human-in-the-loop (HITL) interrupt handling, interactive CLI handler, and checkpoint gates."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from typing import Any, Protocol, runtime_checkable

from research_mas.config import HITLConfig
from research_mas.schemas import (
    HITLDecisionType,
    HITLGateType,
    HITLRecord,
    InterruptRequest,
    InterruptResponse,
    RunState,
    TraceEvent,
    new_id,
)


class HumanInterruptError(Exception):
    """Raised in checkpoint HITL mode to pause execution cleanly for human review."""

    def __init__(self, request: InterruptRequest) -> None:
        super().__init__(
            f"Human review required at gate {request.gate!r} ({request.stage}): {request.summary}"
        )
        self.request = request


@runtime_checkable
class HumanReviewHandler(Protocol):
    """Protocol for interactive or programmatic HITL review handlers."""

    async def review(self, request: InterruptRequest) -> InterruptResponse:
        """Present an InterruptRequest and return a resolved InterruptResponse."""
        ...


class CallbackReviewHandler:
    """Adapter wrapping a sync or async callback into a HumanReviewHandler."""

    def __init__(
        self,
        fn: Callable[
            [InterruptRequest], InterruptResponse | Awaitable[InterruptResponse]
        ],
    ) -> None:
        self._fn = fn

    async def review(self, request: InterruptRequest) -> InterruptResponse:
        res = self._fn(request)
        if inspect.isawaitable(res):
            return await res
        return res


class InteractiveCLIReviewHandler:
    """Interactive terminal prompt handler for --hitl interactive mode."""

    _CHOICE_MAP: dict[str, HITLDecisionType] = {
        "a": "approve",
        "approve": "approve",
        "r": "reject",
        "reject": "reject",
        "m": "modify",
        "modify": "modify",
        "s": "synthesize_now",
        "synthesize": "synthesize_now",
        "synthesize_now": "synthesize_now",
    }

    async def review(self, request: InterruptRequest) -> InterruptResponse:
        def _prompt() -> InterruptResponse:
            print("\n=== Human-in-the-Loop Review ===")
            print(f"Gate:    {request.gate}")
            print(f"Stage:   {request.stage}")
            print(f"Summary: {request.summary}")
            if request.payload:
                print(
                    "Details:\n"
                    + json.dumps(request.payload, indent=2, ensure_ascii=False)[:1500]
                )
            raw_choice = (
                input("Decision ([a]pprove / [r]eject / [m]odify / [s]ynthesize_now) [a]: ")
                .strip()
                .lower()
            )
            decision: HITLDecisionType = self._CHOICE_MAP.get(raw_choice, "approve")
            feedback = ""
            if decision in ("modify", "reject", "approve"):
                feedback = input("Optional feedback (Enter to skip): ").strip()
            return InterruptResponse(
                interrupt_id=request.interrupt_id,
                decision=decision,
                feedback=feedback,
            )

        return await asyncio.to_thread(_prompt)


class HITLManager:
    """Coordinates opt-in human review gates, deadline pausing, and checkpoint persistence."""

    def __init__(
        self,
        config: HITLConfig,
        *,
        handler: HumanReviewHandler | None = None,
        control: Any = None,
        tracer: Any = None,
    ) -> None:
        self.config = config
        self.handler = handler
        self.control = control
        self.tracer = tracer
        self._review_lock = asyncio.Lock()

    def is_gate_enabled(self, gate: HITLGateType) -> bool:
        """Return True only if HITL is globally enabled and `gate` is configured."""
        return bool(self.config.enabled and gate in self.config.gates)

    @staticmethod
    def find_resolved(state: RunState, interrupt_id: str) -> InterruptResponse | None:
        """Look up a previously resolved HITL decision in RunState history."""
        for record in reversed(state.hitl_history):
            if record.request.interrupt_id == interrupt_id:
                return record.response
        return None

    def _log_event(
        self,
        *,
        step_name: str,
        status: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if self.tracer is None:
            return
        self.tracer.log(
            TraceEvent(
                run_id=self.tracer.run_id,
                component="hitl",
                step_name=step_name,
                status=status,  # type: ignore[arg-type]
                metadata=metadata or {},
            )
        )

    async def request_review(
        self,
        state: RunState,
        *,
        gate: HITLGateType,
        stage: str,
        summary: str,
        payload: dict[str, Any] | None = None,
        interrupt_id: str | None = None,
    ) -> InterruptResponse | None:
        """Request human review at `gate`, returning None if disabled or response if resolved."""
        if interrupt_id is not None:
            existing = self.find_resolved(state, interrupt_id)
            if existing is not None:
                return existing

        if not self.is_gate_enabled(gate):
            return None

        async with self._review_lock:
            iid = interrupt_id or new_id("hitl")
            existing = self.find_resolved(state, iid)
            if existing is not None:
                return existing

            request = InterruptRequest(
                interrupt_id=iid,
                gate=gate,
                stage=stage,
                summary=summary,
                payload=dict(payload or {}),
            )
            self._log_event(
                step_name=gate,
                status="awaiting_human",
                metadata={"interrupt_id": iid, "stage": stage},
            )

            active_handler = self.handler
            if active_handler is None and self.config.mode == "interactive":
                active_handler = InteractiveCLIReviewHandler()

            if active_handler is None:
                state.pending_interrupt = request
                raise HumanInterruptError(request)

            pause_ctx = (
                self.control.pause_deadline()
                if self.control is not None and hasattr(self.control, "pause_deadline")
                else nullcontext()
            )
            with pause_ctx:
                if self.config.timeout_s is not None:
                    try:
                        response = await asyncio.wait_for(
                            active_handler.review(request),
                            timeout=self.config.timeout_s,
                        )
                    except TimeoutError:
                        fallback_decision: HITLDecisionType = (
                            "approve"
                            if self.config.on_timeout == "auto_approve"
                            else "reject"
                        )
                        response = InterruptResponse(
                            interrupt_id=iid,
                            decision=fallback_decision,
                            feedback=f"HITL review timed out after {self.config.timeout_s}s ({self.config.on_timeout}).",
                        )
                else:
                    response = await active_handler.review(request)

            state.pending_interrupt = None
            state.hitl_history.append(HITLRecord(request=request, response=response))
            if response.feedback.strip():
                state.human_feedback.append(response.feedback.strip())

            self._log_event(
                step_name=f"{gate}:{response.decision}",
                status="ok",
                metadata={"interrupt_id": iid, "stage": stage},
            )
            return response

    @staticmethod
    async def resolve_pending_on_resume(
        state: RunState,
        *,
        run_id: str,
        decision: HITLDecisionType | None,
        feedback: str,
        modifications: dict[str, Any] | None,
        handler: HumanReviewHandler | None,
        hitl_mode: str,
        checkpoints: Any,
    ) -> None:
        """Resolve a persisted awaiting_human interrupt before resuming execution."""
        if state.stage != "awaiting_human" or state.pending_interrupt is None:
            return
        pending = state.pending_interrupt
        if decision is None:
            if handler is None and hitl_mode != "interactive":
                raise ValueError(
                    f"Run {run_id!r} is awaiting human review at gate {pending.gate!r}; "
                    "provide decision='approve'|'reject'|'modify'|'synthesize_now'."
                )
            active_handler = handler or InteractiveCLIReviewHandler()
            resp = await active_handler.review(pending)
            decision = resp.decision
            feedback = resp.feedback or feedback
            modifications = resp.modifications or modifications

        if decision is None:
            return

        state.hitl_history.append(
            HITLRecord(
                request=pending,
                response=InterruptResponse(
                    interrupt_id=pending.interrupt_id,
                    decision=decision,
                    feedback=feedback,
                    modifications=dict(modifications or {}),
                ),
            )
        )
        if feedback.strip():
            state.human_feedback.append(feedback.strip())
        state.pending_interrupt = None
        state.error = None
        if (
            pending.stage.startswith("middleware:before_run")
            or state.classification is None
        ):
            state.stage = "init"
        elif pending.gate == "low_citation" and state.report is not None:
            state.stage = "cited"
        else:
            state.stage = "researching"
        checkpoints.save(state)
