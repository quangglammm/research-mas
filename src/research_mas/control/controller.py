"""Central control layer gating LLM calls, tools, and bounded subagent slots."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from pydantic import BaseModel

from research_mas.config import ControlConfig
from research_mas.control.budget import BudgetExceededError, BudgetTracker
from research_mas.control.kill_switch import KillSwitch, KillSwitchError
from research_mas.control.retry import retry_async
from research_mas.observability.tracer import TraceLogger
from research_mas.schemas import TokenUsage, TraceEvent

if TYPE_CHECKING:
    from research_mas.llm.client import LLMClient, LLMMessage

T = TypeVar("T")
ModelT = TypeVar("ModelT", bound=BaseModel)


class SubagentLimitError(RuntimeError):
    """Raised when a run exceeds its maximum allowed number of spawned subagents."""


def _resolve_model_name(llm: Any, role: str) -> str:
    for attr in ("models", "config"):
        cfg = getattr(llm, attr, None)
        if cfg is not None and hasattr(cfg, "for_role"):
            try:
                endpoint = cfg.for_role(role)
                model = getattr(endpoint, "model", None)
                if model:
                    return str(model)
            except Exception:
                pass
    return role


def _is_retryable_tool_error(exc: BaseException, *, step_name: str) -> bool:
    """Return False for permanent client/validation errors and fetch timeouts."""
    if isinstance(exc, ValueError):
        return False
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if isinstance(status_code, int) and 400 <= status_code < 500:
        return False
    if step_name in ("fetch", "web_fetch") and (
        isinstance(exc, TimeoutError) or "Timeout" in type(exc).__name__
    ):
        return False
    return True


class ControlLayer:
    """Enforces budgets, timeouts, kill switches, retries, and trace logging."""

    def __init__(
        self,
        config: ControlConfig,
        tracer: TraceLogger,
        *,
        budget: BudgetTracker | None = None,
        kill_switch: KillSwitch | None = None,
        subagents_spawned: int = 0,
        middleware: Any = None,
    ) -> None:
        self.config = config
        self.tracer = tracer
        self.budget = budget or BudgetTracker(
            max_total_tokens=config.max_total_tokens,
            max_cost_usd=config.max_cost_usd,
        )
        self.kill_switch = kill_switch or KillSwitch()
        self.run_deadline = time.monotonic() + config.run_timeout_s
        self._subagent_sem = asyncio.Semaphore(config.max_concurrent_subagents)
        self._subagents_spawned = subagents_spawned
        self._spawn_lock = asyncio.Lock()
        self.middleware = middleware

    @property
    def subagents_spawned(self) -> int:
        """Return total subagents spawned in this run."""
        return self._subagents_spawned

    def _check_kill_and_deadline(self) -> None:
        self.kill_switch.check()
        if time.monotonic() >= self.run_deadline:
            raise TimeoutError(f"Run timeout of {self.config.run_timeout_s}s exceeded")

    def check_can_continue(self) -> None:
        """Verify kill switch, run timeout, and budget all permit continuing."""
        self._check_kill_and_deadline()
        self.budget.check_available()

    @contextmanager
    def pause_deadline(self) -> Iterator[None]:
        """Extend run_deadline by wall time spent waiting on human review."""
        t0 = time.monotonic()
        try:
            yield
        finally:
            paused = max(0.0, time.monotonic() - t0)
            self.run_deadline += paused

    def remaining_run_timeout(self, requested: float) -> float:
        """Cap a requested timeout by the remaining run deadline."""
        remaining = self.run_deadline - time.monotonic()
        if remaining <= 0.0:
            return 0.0
        return min(requested, remaining)

    def remaining_subagents(self) -> int:
        """Return the number of additional subagents allowed in this run."""
        return max(0, self.config.max_total_subagents - self._subagents_spawned)

    def restore_state(self, *, usage: TokenUsage, subagents_spawned: int) -> None:
        """Restore budget usage and subagent count from a checkpoint."""
        self.budget.restore(usage)
        self._subagents_spawned = subagents_spawned

    def _log_failure(
        self,
        *,
        exc: BaseException,
        component: str,
        step_name: str,
        agent_id: str,
        round_idx: int | None,
        start: float,
        model: str | None = None,
        usage: TokenUsage | None = None,
        cache_hit: bool | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if isinstance(exc, KillSwitchError):
            status: Literal[
                "killed", "budget_exceeded", "blocked", "awaiting_human", "error"
            ] = "killed"
        elif isinstance(exc, BudgetExceededError):
            status = "budget_exceeded"
        elif type(exc).__name__ == "GuardrailViolationError":
            status = "blocked"
        elif type(exc).__name__ == "HumanInterruptError":
            status = "awaiting_human"
        else:
            status = "error"
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        merged_meta = dict(metadata) if metadata else {}
        merged_meta["error"] = str(exc)
        self.tracer.log(
            TraceEvent(
                run_id=self.tracer.run_id,
                component=component,
                step_name=step_name,
                agent_id=agent_id,
                round_idx=round_idx,
                model=model,
                input_tokens=usage.input_tokens if usage is not None else 0,
                output_tokens=usage.output_tokens if usage is not None else 0,
                total_tokens=usage.total_tokens if usage is not None else 0,
                cost_usd=usage.cost_usd if usage is not None else 0.0,
                latency_ms=latency_ms,
                status=status,
                cache_hit=cache_hit,
                error_type=type(exc).__name__,
                metadata=merged_meta,
            )
        )

    async def call_llm_structured(
        self,
        llm: LLMClient | Any,
        role: str,
        messages: list[LLMMessage] | list[Any],
        schema: type[ModelT],
        *,
        component: str,
        step_name: str,
        agent_id: str = "main",
        round_idx: int | None = None,
    ) -> ModelT:
        """Execute a gated, retried, traced structured LLM call."""
        model_name = _resolve_model_name(llm, role)
        start = time.perf_counter()
        usage = TokenUsage()
        recorded_usage = False

        try:
            self.check_can_continue()
            timeout_s = self.remaining_run_timeout(self.config.llm_timeout_s)
            if timeout_s <= 0.0:
                raise TimeoutError(
                    f"Run timeout of {self.config.run_timeout_s}s exceeded"
                )

            if self.middleware is not None:
                messages = await self.middleware.run_before_llm(role, messages)

            async def _invoke() -> Any:
                return await llm.complete_structured(
                    role,
                    messages,
                    schema,
                    repair_retries=self.config.json_repair_retries,
                )

            response = await retry_async(
                _invoke,
                max_retries=self.config.max_retries,
                base_delay_s=self.config.retry_base_delay_s,
                timeout_s=timeout_s,
                non_retryable=(KillSwitchError, BudgetExceededError),
                check_before=self.check_can_continue,
            )

            if isinstance(response, tuple) and len(response) == 2:
                raw_parsed, llm_resp = response
                parsed = (
                    raw_parsed
                    if isinstance(raw_parsed, schema)
                    else schema.model_validate(raw_parsed)
                )
                resp_usage = getattr(llm_resp, "usage", None)
                if isinstance(resp_usage, TokenUsage):
                    usage = resp_usage
                resp_model = getattr(llm_resp, "model", None)
                if resp_model:
                    model_name = str(resp_model)
            elif isinstance(response, schema):
                parsed = response
            else:
                raw_parsed = getattr(response, "parsed", response)
                parsed = (
                    raw_parsed
                    if isinstance(raw_parsed, schema)
                    else schema.model_validate(raw_parsed)
                )
                resp_usage = getattr(response, "usage", None)
                if isinstance(resp_usage, TokenUsage):
                    usage = resp_usage
                resp_model = getattr(response, "model", None)
                if resp_model:
                    model_name = str(resp_model)

            if self.middleware is not None:
                parsed = await self.middleware.run_after_llm(role, parsed)

            recorded_usage = True
            await self.budget.record(usage)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            self.tracer.log(
                TraceEvent(
                    run_id=self.tracer.run_id,
                    component=component,
                    step_name=step_name,
                    agent_id=agent_id,
                    round_idx=round_idx,
                    model=model_name,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    total_tokens=usage.total_tokens,
                    cost_usd=usage.cost_usd,
                    latency_ms=latency_ms,
                    status="ok",
                )
            )
            return parsed
        except Exception as exc:
            self._log_failure(
                exc=exc,
                component=component,
                step_name=step_name,
                agent_id=agent_id,
                round_idx=round_idx,
                start=start,
                model=model_name,
                usage=usage if recorded_usage else None,
            )
            raise

    async def call_tool(
        self,
        fn: Callable[[], Awaitable[T]],
        *,
        component: str = "tool",
        step_name: str,
        agent_id: str = "main",
        round_idx: int | None = None,
        cache_hit: bool = False,
        metadata: dict[str, Any] | None = None,
        max_retries: int | None = None,
        timeout_s: float | None = None,
    ) -> T:
        """Execute a kill-switch and deadline-gated tool call with retries and tracing."""
        start = time.perf_counter()
        base_meta = dict(metadata) if metadata else {}

        try:
            self._check_kill_and_deadline()
            requested_timeout = (
                self.config.tool_timeout_s if timeout_s is None else timeout_s
            )
            effective_timeout = self.remaining_run_timeout(requested_timeout)
            if effective_timeout <= 0.0:
                raise TimeoutError(
                    f"Run timeout of {self.config.run_timeout_s}s exceeded"
                )
            effective_retries = (
                self.config.max_retries if max_retries is None else max_retries
            )

            result = await retry_async(
                fn,
                max_retries=effective_retries,
                base_delay_s=self.config.retry_base_delay_s,
                timeout_s=effective_timeout,
                non_retryable=(KillSwitchError, BudgetExceededError),
                should_retry=lambda exc: _is_retryable_tool_error(
                    exc, step_name=step_name
                ),
                check_before=self._check_kill_and_deadline,
            )
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            self.tracer.log(
                TraceEvent(
                    run_id=self.tracer.run_id,
                    component=component,
                    step_name=step_name,
                    agent_id=agent_id,
                    round_idx=round_idx,
                    latency_ms=latency_ms,
                    status="ok",
                    cache_hit=cache_hit,
                    metadata=base_meta,
                )
            )
            return result
        except Exception as exc:
            self._log_failure(
                exc=exc,
                component=component,
                step_name=step_name,
                agent_id=agent_id,
                round_idx=round_idx,
                start=start,
                cache_hit=cache_hit,
                metadata=base_meta,
            )
            raise

    @asynccontextmanager
    async def subagent_slot(self, brief_id: str) -> AsyncIterator[None]:
        """Reserve a bounded subagent slot enforcing concurrency, total count, and timeout."""
        async with self._spawn_lock:
            self.check_can_continue()
            if self._subagents_spawned >= self.config.max_total_subagents:
                raise SubagentLimitError(
                    f"Subagent limit reached ({self._subagents_spawned}/{self.config.max_total_subagents}) "
                    f"while scheduling {brief_id}"
                )
            self._subagents_spawned += 1

        async with self._subagent_sem:
            timeout_s = self.remaining_run_timeout(self.config.subagent_timeout_s)
            if timeout_s <= 0.0:
                raise TimeoutError(
                    f"Run timeout of {self.config.run_timeout_s}s exceeded"
                )
            async with asyncio.timeout(timeout_s):
                yield
