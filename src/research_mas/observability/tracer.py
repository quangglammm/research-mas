"""Structured JSONL trace logging, pluggable sinks, and run summary aggregation."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from research_mas.observability.events import JsonlFileSink, TraceSink
from research_mas.schemas import TokenUsage, TraceEvent, TraceSummary


class TraceLogger:
    """Sink-based trace logger for a single research run."""

    def __init__(
        self,
        run_id: str,
        traces_dir: Path,
        *,
        sinks: Sequence[TraceSink] | None = None,
        extra_sinks: Sequence[TraceSink] | None = None,
    ) -> None:
        self.run_id = run_id
        self.traces_dir = Path(traces_dir)
        self.path = self.traces_dir / f"{run_id}.jsonl"
        self.events: list[TraceEvent] = []
        self._lock = threading.Lock()
        self.traces_dir.mkdir(parents=True, exist_ok=True)

        if sinks is not None:
            self._sinks: list[TraceSink] = list(sinks)
        else:
            self._sinks = [JsonlFileSink(self.path)]
        if extra_sinks:
            self._sinks.extend(extra_sinks)

    def add_sink(self, sink: TraceSink) -> None:
        """Attach an additional TraceSink at runtime."""
        with self._lock:
            self._sinks.append(sink)

    def log(self, event: TraceEvent) -> None:
        """Validate, record in memory, and dispatch an event to all configured sinks."""
        if event.run_id != self.run_id:
            raise ValueError(
                f"TraceEvent run_id {event.run_id!r} does not match TraceLogger run_id {self.run_id!r}"
            )
        with self._lock:
            self.events.append(event)
            sinks = list(self._sinks)
        for sink in sinks:
            sink.emit(event)

    def emit_lifecycle(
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
        """Convenience helper to emit a non-LLM/non-tool lifecycle TraceEvent."""
        self.log(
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

    def summarize(self) -> TraceSummary:
        """Compute a TraceSummary over all logged events for this run."""
        return self.summarize_events(self.run_id, self.events)

    @staticmethod
    def load_trace(path: Path) -> list[TraceEvent]:
        """Load TraceEvent records from a JSONL trace file."""
        events: list[TraceEvent] = []
        with Path(path).open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if line:
                    events.append(TraceEvent.model_validate_json(line))
        return events

    @staticmethod
    def summarize_events(run_id: str, events: list[TraceEvent]) -> TraceSummary:
        """Aggregate token usage, latency, cache stats, and errors across events."""
        total_llm_calls = 0
        total_tool_calls = 0
        cache_hits = 0
        cache_eligible = 0
        input_tokens = 0
        output_tokens = 0
        total_tokens = 0
        cost_usd = 0.0
        total_latency_ms = 0.0
        by_component: dict[str, dict[str, float | int]] = {}
        errors: list[str] = []

        for event in events:
            is_trace = event.event_type == "trace"
            is_llm = is_trace and (
                event.model is not None
                or (event.total_tokens > 0 and event.cache_hit is None)
            )
            is_tool = (
                is_trace
                and (not is_llm)
                and (
                    event.cache_hit is not None
                    or event.component == "tool"
                    or event.component.startswith("tool.")
                )
            )
            if is_llm:
                total_llm_calls += 1
            elif is_tool:
                total_tool_calls += 1

            if event.cache_hit is not None:
                cache_eligible += 1
                if event.cache_hit:
                    cache_hits += 1

            input_tokens += event.input_tokens
            output_tokens += event.output_tokens
            total_tokens += event.total_tokens
            cost_usd += event.cost_usd
            total_latency_ms += event.latency_ms

            comp = by_component.setdefault(
                event.component,
                {
                    "events": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                    "latency_ms": 0.0,
                    "errors": 0,
                },
            )
            comp["events"] = int(comp["events"]) + 1
            comp["total_tokens"] = int(comp["total_tokens"]) + event.total_tokens
            comp["cost_usd"] = round(float(comp["cost_usd"]) + event.cost_usd, 8)
            comp["latency_ms"] = round(float(comp["latency_ms"]) + event.latency_ms, 3)

            if (
                event.status in ("error", "killed", "budget_exceeded", "blocked")
                or event.error_type is not None
            ):
                comp["errors"] = int(comp["errors"]) + 1
                detail = event.error_type or event.status
                reason = event.metadata.get("error") or event.metadata.get("reason")
                msg = f"{event.component}.{event.step_name}: {detail}"
                if reason:
                    msg = f"{msg} ({reason})"
                errors.append(msg)

        cache_hit_rate = cache_hits / cache_eligible if cache_eligible > 0 else 0.0
        usage = TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cost_usd=round(cost_usd, 8),
        )
        return TraceSummary(
            run_id=run_id,
            total_events=len(events),
            total_llm_calls=total_llm_calls,
            total_tool_calls=total_tool_calls,
            cache_hits=cache_hits,
            cache_hit_rate=cache_hit_rate,
            usage=usage,
            total_latency_ms=round(total_latency_ms, 3),
            by_component=by_component,
            errors=errors,
        )
