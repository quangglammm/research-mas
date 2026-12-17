"""Pluggable TraceSinks and async RunEventBus for real-time observability streaming."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Protocol, runtime_checkable

from research_mas.schemas import TraceEvent


@runtime_checkable
class TraceSink(Protocol):
    """Destination for structured TraceEvents emitted during a run."""

    def emit(self, event: TraceEvent) -> None:
        """Persist or broadcast a single TraceEvent."""
        ...


class JsonlFileSink:
    """Thread-safe append-only JSONL file sink."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: TraceEvent) -> None:
        line = event.model_dump_json()
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")


class RunEventBus:
    """In-memory per-run pub/sub event bus with replay support for SSE clients."""

    def __init__(self, run_id: str, *, max_history: int = 2000) -> None:
        self.run_id = run_id
        self.max_history = max_history
        self._history: list[TraceEvent] = []
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[TraceEvent | None]]] = set()
        self._closed = False
        self._lock = threading.Lock()

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def history(self) -> list[TraceEvent]:
        """Return a snapshot of buffered events."""
        with self._lock:
            return list(self._history)

    def publish(self, event: TraceEvent) -> None:
        """Record an event and deliver it to all active async subscribers."""
        with self._lock:
            self._history.append(event)
            if len(self._history) > self.max_history:
                self._history = self._history[-self.max_history :]
            subscribers = list(self._subscribers)

        for loop, queue in subscribers:
            self._deliver(loop, queue, event)

    def close(self) -> None:
        """Signal end-of-stream to all active subscribers."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            subscribers = list(self._subscribers)

        for loop, queue in subscribers:
            self._deliver(loop, queue, None)

    @staticmethod
    def _deliver(
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[TraceEvent | None],
        item: TraceEvent | None,
    ) -> None:
        if loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            queue.put_nowait(item)
        else:
            loop.call_soon_threadsafe(queue.put_nowait, item)

    async def subscribe(self, *, replay: bool = True) -> AsyncIterator[TraceEvent]:
        """Yield historical (optional) and live events until the bus closes."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[TraceEvent | None] = asyncio.Queue()

        with self._lock:
            past = list(self._history) if replay else []
            closed = self._closed
            if not closed:
                self._subscribers.add((loop, queue))

        try:
            for evt in past:
                yield evt
            if closed:
                return
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            with self._lock:
                self._subscribers.discard((loop, queue))


class EventBusSink:
    """TraceSink forwarding every logged TraceEvent to a RunEventBus."""

    def __init__(self, bus: RunEventBus) -> None:
        self.bus = bus

    def emit(self, event: TraceEvent) -> None:
        self.bus.publish(event)
