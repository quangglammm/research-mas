"""Async future-backed HumanReviewHandler for live UI/API human-in-the-loop reviews."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from research_mas.observability.events import RunEventBus
from research_mas.schemas import InterruptRequest, InterruptResponse, TraceEvent


class AsyncQueueReviewHandler:
    """HumanReviewHandler suspending execution on an asyncio.Future until resolved via API/UI."""

    def __init__(
        self,
        *,
        event_bus: RunEventBus | None = None,
        on_request: Callable[[InterruptRequest], None] | None = None,
    ) -> None:
        self.event_bus = event_bus
        self.on_request = on_request
        self._pending: dict[
            str, tuple[InterruptRequest, asyncio.Future[InterruptResponse]]
        ] = {}

    def pending_requests(self) -> list[InterruptRequest]:
        """Return currently awaiting InterruptRequest objects."""
        return [req for req, fut in self._pending.values() if not fut.done()]

    def has_pending(self, interrupt_id: str) -> bool:
        entry = self._pending.get(interrupt_id)
        return entry is not None and not entry[1].done()

    async def review(self, request: InterruptRequest) -> InterruptResponse:
        """Suspend until a matching resolve() call supplies an InterruptResponse."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future[InterruptResponse] = loop.create_future()
        self._pending[request.interrupt_id] = (request, future)

        if self.on_request is not None:
            self.on_request(request)

        if self.event_bus is not None:
            self.event_bus.publish(
                TraceEvent(
                    run_id=self.event_bus.run_id,
                    event_type="hitl_requested",
                    component="hitl",
                    step_name=request.gate,
                    status="awaiting_human",
                    metadata={
                        "interrupt_id": request.interrupt_id,
                        "gate": request.gate,
                        "stage": request.stage,
                        "summary": request.summary,
                        "payload": request.payload,
                    },
                )
            )

        try:
            return await future
        finally:
            self._pending.pop(request.interrupt_id, None)

    def resolve(
        self,
        interrupt_id: str,
        response: InterruptResponse,
    ) -> bool:
        """Resolve an awaiting InterruptRequest with `response`."""
        entry = self._pending.get(interrupt_id)
        if entry is None:
            return False
        request, future = entry
        if future.done():
            return False

        def _set() -> None:
            if not future.done():
                future.set_result(response)

        loop = future.get_loop()
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            _set()
        else:
            loop.call_soon_threadsafe(_set)

        if self.event_bus is not None:
            self.event_bus.publish(
                TraceEvent(
                    run_id=self.event_bus.run_id,
                    event_type="hitl_resolved",
                    component="hitl",
                    step_name=f"{request.gate}:{response.decision}",
                    status="ok",
                    metadata={
                        "interrupt_id": interrupt_id,
                        "decision": response.decision,
                        "feedback": response.feedback,
                    },
                )
            )
        return True

    def cancel_all(self, reason: str = "Run cancelled") -> int:
        """Reject/cancel all pending futures cleanly."""
        cancelled = 0
        for iid, (_, future) in list(self._pending.items()):
            if not future.done():
                future.set_result(
                    InterruptResponse(
                        interrupt_id=iid,
                        decision="reject",
                        feedback=reason,
                    )
                )
                cancelled += 1
        return cancelled
