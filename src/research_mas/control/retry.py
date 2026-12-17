"""Async retry wrapper with exponential backoff, jitter, and timeouts."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")
_NEVER_RETRY_NAMES = frozenset(
    {
        "LLMParseError",
        "KillSwitchError",
        "BudgetExceededError",
        "GuardrailViolationError",
        "HumanInterruptError",
    }
)


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    max_retries: int,
    base_delay_s: float,
    timeout_s: float,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    non_retryable: tuple[type[BaseException], ...] = (),
    should_retry: Callable[[BaseException], bool] | None = None,
    check_before: Callable[[], None] | None = None,
) -> T:
    """Execute an async callable with pre-attempt checks, timeout, and backoff."""
    for attempt in range(max_retries + 1):
        if check_before is not None:
            check_before()
        if timeout_s <= 0.0:
            raise TimeoutError("Operation timeout exhausted before attempt")
        try:
            return await asyncio.wait_for(fn(), timeout=timeout_s)
        except non_retryable:
            raise
        except retry_on as exc:
            if (
                isinstance(exc, asyncio.CancelledError)
                or type(exc).__name__ in _NEVER_RETRY_NAMES
                or (should_retry is not None and not should_retry(exc))
            ):
                raise
            if attempt >= max_retries:
                raise
            delay = base_delay_s * (2**attempt)
            jitter = random.uniform(0.0, 0.25 * delay) if delay > 0.0 else 0.0
            await asyncio.sleep(delay + jitter)
    raise AssertionError("Unreachable retry loop exit")
