"""Async-safe token and cost budget enforcement."""

from __future__ import annotations

import asyncio

from research_mas.schemas import TokenUsage


class BudgetExceededError(RuntimeError):
    """Raised when a run exceeds its configured token or cost cap."""

    def __init__(self, reason: str, usage: TokenUsage) -> None:
        super().__init__(reason)
        self.reason = reason
        self.usage = usage


class BudgetTracker:
    """Tracks cumulative token and cost usage against hard limits."""

    def __init__(self, max_total_tokens: int, max_cost_usd: float) -> None:
        self.max_total_tokens = max_total_tokens
        self.max_cost_usd = max_cost_usd
        self._usage = TokenUsage()
        self._lock = asyncio.Lock()

    def check_available(self) -> None:
        """Raise BudgetExceededError if accumulated usage is already at or above cap."""
        if self._usage.total_tokens >= self.max_total_tokens:
            raise BudgetExceededError(
                f"Token budget exhausted: {self._usage.total_tokens}/{self.max_total_tokens}",
                self._usage.model_copy(),
            )
        cost_exhausted = (
            self._usage.cost_usd >= self.max_cost_usd
            if self.max_cost_usd > 0.0
            else self._usage.cost_usd > 0.0
        )
        if cost_exhausted:
            raise BudgetExceededError(
                f"Cost budget exhausted: ${self._usage.cost_usd:.6f}/${self.max_cost_usd:.6f}",
                self._usage.model_copy(),
            )

    async def record(self, usage: TokenUsage) -> TokenUsage:
        """Atomically add usage and raise BudgetExceededError if limits are exceeded."""
        async with self._lock:
            self._usage = self._usage.add(usage)
            current = self._usage.model_copy()
            if current.total_tokens > self.max_total_tokens:
                raise BudgetExceededError(
                    f"Token budget exceeded: {current.total_tokens} > {self.max_total_tokens}",
                    current,
                )
            if current.cost_usd > self.max_cost_usd:
                raise BudgetExceededError(
                    f"Cost budget exceeded: ${current.cost_usd:.6f} > ${self.max_cost_usd:.6f}",
                    current,
                )
            return current

    def restore(self, usage: TokenUsage) -> None:
        """Restore accumulated usage from a saved checkpoint."""
        self._usage = usage.model_copy()

    def snapshot(self) -> TokenUsage:
        """Return a defensive copy of current accumulated usage."""
        return self._usage.model_copy()

    def remaining_tokens(self) -> int:
        """Return remaining token budget, floored at zero."""
        return max(0, self.max_total_tokens - self._usage.total_tokens)
