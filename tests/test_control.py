"""Unit and integration tests for deterministic control layer components."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from research_mas.config import ControlConfig
from research_mas.control.budget import BudgetExceededError, BudgetTracker
from research_mas.control.controller import ControlLayer, SubagentLimitError
from research_mas.control.kill_switch import (
    KillSwitch,
    KillSwitchError,
    clear_kill_file,
    write_kill_file,
)
from research_mas.control.retry import retry_async
from research_mas.llm.client import (
    LLMMessage,
    LLMParseError,
    LLMResponse,
    MockLLMClient,
)
from research_mas.observability.tracer import TraceLogger
from research_mas.schemas import ClassificationResult, TokenUsage


class _CustomAbortError(RuntimeError):
    """Custom exception used to verify explicit non_retryable handling."""


async def test_budget_tracker_token_limit_enforcement() -> None:
    """BudgetTracker enforces token limits on both record() and check_available()."""
    tracker = BudgetTracker(max_total_tokens=100, max_cost_usd=10.0)
    tracker.check_available()

    recorded = await tracker.record(
        TokenUsage(input_tokens=60, output_tokens=40, total_tokens=100, cost_usd=0.01)
    )
    assert recorded.total_tokens == 100
    assert tracker.remaining_tokens() == 0

    with pytest.raises(
        BudgetExceededError, match="Token budget exhausted"
    ) as exhausted_exc:
        tracker.check_available()
    assert exhausted_exc.value.usage.total_tokens == 100

    with pytest.raises(
        BudgetExceededError, match="Token budget exceeded"
    ) as exceeded_exc:
        await tracker.record(
            TokenUsage(input_tokens=5, output_tokens=5, total_tokens=10, cost_usd=0.001)
        )
    assert exceeded_exc.value.usage.total_tokens == 110


async def test_budget_tracker_cost_limit_enforcement() -> None:
    """BudgetTracker enforces USD cost limits across cumulative record() calls."""
    tracker = BudgetTracker(max_total_tokens=100_000, max_cost_usd=0.05)

    await tracker.record(
        TokenUsage(input_tokens=10, output_tokens=10, total_tokens=20, cost_usd=0.04)
    )
    tracker.check_available()

    with pytest.raises(BudgetExceededError, match="Cost budget exceeded") as exc_info:
        await tracker.record(
            TokenUsage(
                input_tokens=10, output_tokens=10, total_tokens=20, cost_usd=0.02
            )
        )
    assert exc_info.value.usage.cost_usd == pytest.approx(0.06)
    assert tracker.snapshot().cost_usd == pytest.approx(0.06)

    with pytest.raises(BudgetExceededError, match="Cost budget exhausted"):
        tracker.check_available()


async def test_budget_tracker_zero_cost_cap() -> None:
    """Zero USD cap permits zero-cost usage and rejects any positive spend."""
    tracker = BudgetTracker(max_total_tokens=1_000, max_cost_usd=0.0)
    tracker.check_available()
    await tracker.record(
        TokenUsage(input_tokens=50, output_tokens=50, total_tokens=100, cost_usd=0.0)
    )
    tracker.check_available()

    with pytest.raises(BudgetExceededError, match="Cost budget exceeded"):
        await tracker.record(
            TokenUsage(input_tokens=1, output_tokens=1, total_tokens=2, cost_usd=0.0001)
        )


async def test_budget_tracker_restore_snapshot_and_remaining_tokens() -> None:
    """restore(), snapshot(), and remaining_tokens() preserve isolation and bounds."""
    tracker = BudgetTracker(max_total_tokens=500, max_cost_usd=2.0)
    assert tracker.remaining_tokens() == 500

    saved = TokenUsage(
        input_tokens=200, output_tokens=120, total_tokens=320, cost_usd=0.25
    )
    tracker.restore(saved)
    saved.total_tokens = 999

    snap = tracker.snapshot()
    assert snap.total_tokens == 320
    assert snap.cost_usd == pytest.approx(0.25)
    assert tracker.remaining_tokens() == 180

    snap.total_tokens = 0
    assert tracker.snapshot().total_tokens == 320

    tracker.restore(
        TokenUsage(input_tokens=400, output_tokens=250, total_tokens=650, cost_usd=0.5)
    )
    assert tracker.remaining_tokens() == 0


def test_kill_switch_programmatic_trigger() -> None:
    """Programmatic trigger() activates KillSwitch with the supplied reason."""
    ks = KillSwitch()
    assert not ks.is_triggered()
    ks.check()

    ks.trigger("Manual operator halt")
    assert ks.is_triggered()

    with pytest.raises(KillSwitchError, match="Manual operator halt") as exc_info:
        ks.check()
    assert exc_info.value.reason == "Manual operator halt"


def test_kill_switch_global_and_run_files(tmp_path: Path) -> None:
    """write_kill_file/clear_kill_file manage global and run-specific sentinel files."""
    global_file = tmp_path / "KILL"
    run_file = tmp_path / "KILL_run_123"
    ks = KillSwitch(global_kill_file=global_file, run_kill_file=run_file)
    assert not ks.is_triggered()

    write_kill_file(global_file, reason="Global emergency stop")
    assert ks.is_triggered()
    with pytest.raises(KillSwitchError, match="Global emergency stop"):
        ks.check()

    write_kill_file(run_file, reason="Run 123 cancelled")
    with pytest.raises(KillSwitchError, match="Run 123 cancelled") as run_exc:
        ks.check()
    assert run_exc.value.reason == "Run 123 cancelled"

    assert clear_kill_file(run_file) is True
    assert clear_kill_file(run_file) is False
    with pytest.raises(KillSwitchError, match="Global emergency stop"):
        ks.check()

    assert clear_kill_file(global_file) is True
    assert clear_kill_file(global_file) is False
    assert not ks.is_triggered()
    ks.check()


def test_kill_switch_empty_file_uses_default_reason(tmp_path: Path) -> None:
    """Empty sentinel kill file falls back to a descriptive path-based reason."""
    global_file = tmp_path / "KILL"
    write_kill_file(global_file, reason="   ")
    ks = KillSwitch(global_kill_file=global_file)

    with pytest.raises(KillSwitchError, match="Kill file detected:") as exc_info:
        ks.check()
    assert str(global_file) in str(exc_info.value)


async def test_retry_async_succeeds_after_transient_failures() -> None:
    """retry_async retries transient failures up to max_retries and returns result."""
    attempts = 0

    async def _flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError(f"transient failure {attempts}")
        return "ok"

    result = await retry_async(
        _flaky,
        max_retries=2,
        base_delay_s=0.001,
        timeout_s=1.0,
    )
    assert result == "ok"
    assert attempts == 3


async def test_retry_async_respects_max_retries() -> None:
    """retry_async stops after max_retries + 1 attempts and propagates last error."""
    attempts = 0

    async def _always_fails() -> None:
        nonlocal attempts
        attempts += 1
        raise ValueError("persistent error")

    with pytest.raises(ValueError, match="persistent error"):
        await retry_async(
            _always_fails,
            max_retries=2,
            base_delay_s=0.001,
            timeout_s=1.0,
        )
    assert attempts == 3


async def test_retry_async_raises_timeout_on_hung_call() -> None:
    """retry_async raises TimeoutError when an attempt exceeds timeout_s."""
    attempts = 0

    async def _hung() -> str:
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(0.3)
        return "never"

    with pytest.raises(TimeoutError):
        await retry_async(
            _hung,
            max_retries=0,
            base_delay_s=0.001,
            timeout_s=0.02,
        )
    assert attempts == 1

    with pytest.raises(TimeoutError, match="exhausted before attempt"):
        await retry_async(
            _hung,
            max_retries=1,
            base_delay_s=0.001,
            timeout_s=0.0,
        )


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: KillSwitchError("halted"),
        lambda: BudgetExceededError("over budget", TokenUsage(total_tokens=10)),
        lambda: LLMParseError("bad json", raw_text="not json", last_error="decode"),
        lambda: _CustomAbortError("abort"),
    ],
)
async def test_retry_async_immediately_reraises_non_retryable(exc_factory) -> None:
    """KillSwitchError, BudgetExceededError, LLMParseError, and non_retryable are never retried."""
    attempts = 0

    async def _fail_once() -> None:
        nonlocal attempts
        attempts += 1
        raise exc_factory()

    expected_exc = exc_factory()
    with pytest.raises(type(expected_exc)):
        await retry_async(
            _fail_once,
            max_retries=3,
            base_delay_s=0.001,
            timeout_s=1.0,
            non_retryable=(KillSwitchError, BudgetExceededError, _CustomAbortError),
        )
    assert attempts == 1


async def test_retry_async_check_before_aborts_before_invoking_fn() -> None:
    """check_before runs prior to each attempt and aborts without calling fn."""
    called = False

    async def _target() -> str:
        nonlocal called
        called = True
        return "ok"

    def _deny() -> None:
        raise KillSwitchError("killed before attempt")

    with pytest.raises(KillSwitchError, match="killed before attempt"):
        await retry_async(
            _target,
            max_retries=2,
            base_delay_s=0.001,
            timeout_s=1.0,
            check_before=_deny,
        )
    assert called is False


async def test_control_layer_enforces_max_concurrent_subagents(
    trace_logger: TraceLogger,
) -> None:
    """subagent_slot bounds peak concurrent active subagents to max_concurrent_subagents."""
    cfg = ControlConfig(
        max_concurrent_subagents=2,
        max_total_subagents=6,
        retry_base_delay_s=0.001,
    )
    control = ControlLayer(cfg, trace_logger)
    active = 0
    peak = 0

    async def _worker(idx: int) -> int:
        nonlocal active, peak
        async with control.subagent_slot(f"brief_{idx}"):
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
        return idx

    results = await asyncio.gather(*(_worker(i) for i in range(6)))
    assert sorted(results) == [0, 1, 2, 3, 4, 5]
    assert peak <= 2
    assert peak == 2
    assert control.subagents_spawned == 6
    assert control.remaining_subagents() == 0


async def test_control_layer_enforces_max_total_subagents(
    trace_logger: TraceLogger,
) -> None:
    """subagent_slot raises SubagentLimitError once max_total_subagents is exhausted."""
    cfg = ControlConfig(
        max_concurrent_subagents=3,
        max_total_subagents=2,
        retry_base_delay_s=0.001,
    )
    control = ControlLayer(cfg, trace_logger)

    async with control.subagent_slot("brief_1"):
        pass
    async with control.subagent_slot("brief_2"):
        pass

    assert control.subagents_spawned == 2
    assert control.remaining_subagents() == 0

    with pytest.raises(SubagentLimitError, match="Subagent limit reached"):
        async with control.subagent_slot("brief_3"):
            pass
    assert control.subagents_spawned == 2


async def test_control_layer_call_llm_structured_logs_trace_on_success(
    control_layer: ControlLayer,
    trace_logger: TraceLogger,
) -> None:
    """call_llm_structured records budget usage and logs an ok TraceEvent on success."""
    mock_llm = MockLLMClient(model_name="mock-test-model")
    messages = [LLMMessage(role="user", content="Query: What is SQLite FTS5?")]

    result = await control_layer.call_llm_structured(
        mock_llm,
        "cheap",
        messages,
        ClassificationResult,
        component="classifier",
        step_name="classify_query",
        agent_id="main",
        round_idx=0,
    )
    assert isinstance(result, ClassificationResult)
    assert control_layer.budget.snapshot().total_tokens > 0
    assert len(trace_logger.events) == 1

    event = trace_logger.events[0]
    assert event.status == "ok"
    assert event.component == "classifier"
    assert event.step_name == "classify_query"
    assert event.agent_id == "main"
    assert event.round_idx == 0
    assert event.model == "mock-test-model"
    assert event.total_tokens == control_layer.budget.snapshot().total_tokens
    assert event.latency_ms >= 0.0

    persisted = TraceLogger.load_trace(trace_logger.path)
    assert len(persisted) == 1
    assert persisted[0].event_id == event.event_id


async def test_control_layer_call_llm_structured_logs_trace_on_failure(
    trace_logger: TraceLogger,
) -> None:
    """call_llm_structured logs error/killed/budget_exceeded TraceEvents on failure."""
    cfg = ControlConfig(
        max_total_tokens=50, max_cost_usd=1.0, max_retries=1, retry_base_delay_s=0.001
    )
    control = ControlLayer(cfg, trace_logger)
    messages = [LLMMessage(role="user", content="Query: test failure")]

    class _FailingLLM:
        async def complete_structured(
            self, role, messages, schema, *, repair_retries=2
        ):
            raise LLMParseError("malformed JSON", raw_text="{", last_error="EOF")

    with pytest.raises(LLMParseError, match="malformed JSON"):
        await control.call_llm_structured(
            _FailingLLM(),
            "worker",
            messages,
            ClassificationResult,
            component="worker",
            step_name="bad_parse",
        )

    assert len(trace_logger.events) == 1
    err_evt = trace_logger.events[0]
    assert err_evt.status == "error"
    assert err_evt.error_type == "LLMParseError"
    assert "malformed JSON" in str(err_evt.metadata.get("error", ""))

    class _OverBudgetLLM:
        async def complete_structured(
            self, role, messages, schema, *, repair_retries=2
        ):
            parsed = ClassificationResult(
                complexity="simple",
                mode="single",
                reasoning="ok",
                estimated_subtasks=1,
            )
            resp = LLMResponse(
                content="{}",
                usage=TokenUsage(
                    input_tokens=40, output_tokens=30, total_tokens=70, cost_usd=0.01
                ),
                model="heavy-model",
                latency_ms=5.0,
            )
            return parsed, resp

    with pytest.raises(BudgetExceededError):
        await control.call_llm_structured(
            _OverBudgetLLM(),
            "worker",
            messages,
            ClassificationResult,
            component="worker",
            step_name="over_budget",
        )

    budget_evt = trace_logger.events[1]
    assert budget_evt.status == "budget_exceeded"
    assert budget_evt.error_type == "BudgetExceededError"
    assert budget_evt.total_tokens == 70

    control.kill_switch.trigger("abort test")
    with pytest.raises(KillSwitchError):
        await control.call_llm_structured(
            MockLLMClient(),
            "cheap",
            messages,
            ClassificationResult,
            component="classifier",
            step_name="killed_call",
        )

    killed_evt = trace_logger.events[2]
    assert killed_evt.status == "killed"
    assert killed_evt.error_type == "KillSwitchError"
    assert len(TraceLogger.load_trace(trace_logger.path)) == 3


async def test_control_layer_call_tool_skips_retries_for_non_retryable_errors(
    trace_logger: TraceLogger,
) -> None:
    """call_tool skips retries for ValueError, HTTP 4xx, and fetch TimeoutError, but retries 5xx/transient."""
    import httpx

    cfg = ControlConfig(max_retries=2, retry_base_delay_s=0.001, tool_timeout_s=5.0)
    control = ControlLayer(cfg, trace_logger)

    def _http_status_err(code: int) -> httpx.HTTPStatusError:
        req = httpx.Request("GET", "https://example.com/test")
        resp = httpx.Response(code, request=req)
        return httpx.HTTPStatusError(f"HTTP {code}", request=req, response=resp)

    # 1. ValueError -> 1 attempt
    attempts_val = 0

    async def _raise_val() -> None:
        nonlocal attempts_val
        attempts_val += 1
        raise ValueError("bad url")

    with pytest.raises(ValueError):
        await control.call_tool(_raise_val, step_name="fetch")
    assert attempts_val == 1

    # 2. HTTP 403, 404, 429 -> 1 attempt each
    for code in (403, 404, 429):
        attempts_4xx = 0

        async def _raise_4xx(c: int = code) -> None:
            nonlocal attempts_4xx
            attempts_4xx += 1
            raise _http_status_err(c)

        with pytest.raises(httpx.HTTPStatusError):
            await control.call_tool(_raise_4xx, step_name="fetch")
        assert attempts_4xx == 1

    # 3. fetch TimeoutError -> 1 attempt
    attempts_timeout = 0

    async def _raise_timeout() -> None:
        nonlocal attempts_timeout
        attempts_timeout += 1
        raise TimeoutError("timed out")

    with pytest.raises(TimeoutError):
        await control.call_tool(_raise_timeout, step_name="fetch")
    assert attempts_timeout == 1

    # 4. Transient RuntimeError and HTTP 500 -> retried up to max_retries
    attempts_runtime = 0

    async def _flaky_runtime() -> str:
        nonlocal attempts_runtime
        attempts_runtime += 1
        if attempts_runtime < 3:
            raise RuntimeError("transient")
        return "ok"

    assert await control.call_tool(_flaky_runtime, step_name="fetch") == "ok"
    assert attempts_runtime == 3

    attempts_500 = 0

    async def _flaky_500() -> str:
        nonlocal attempts_500
        attempts_500 += 1
        if attempts_500 < 2:
            raise _http_status_err(500)
        return "recovered"

    assert await control.call_tool(_flaky_500, step_name="fetch") == "recovered"
    assert attempts_500 == 2
