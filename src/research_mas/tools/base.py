"""Base tool abstractions, execution context, and normalized tool results."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractAsyncContextManager
from typing import Any

from pydantic import BaseModel, Field

from research_mas.schemas import SourceDocument, ToolRiskLevel


class ToolContext(BaseModel):
    """Execution metadata passed to every tool invocation."""

    agent_id: str = "main"
    round_idx: int | None = None
    run_id: str = ""


class ToolResult(BaseModel):
    """Normalized output returned by BaseTool implementations."""

    tool_name: str
    data: Any = None
    observation: str
    cache_hit: bool = False
    sources: list[SourceDocument] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseTool(ABC):
    """Abstract base class for tools registered in a ToolPool.

    Each tool owns only its own backend and optionally declares caching,
    throttling, retry/timeout, and tracing metadata policies executed
    uniformly by ToolBelt.
    """

    name: str
    description: str
    args_schema: type[BaseModel]
    risk_level: ToolRiskLevel = "read_only"
    cacheable: bool = False
    cache_namespace: str = ""

    @abstractmethod
    async def execute(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        """Execute the tool with validated arguments and execution context."""
        ...

    def cache_key(self, args: BaseModel) -> str | None:
        """Return a deterministic cache key for `args`, or None to bypass caching."""
        return None

    def serialize_cache(self, result: ToolResult) -> str | None:
        """Serialize `result` for DiskCache storage, or return None to skip caching."""
        return None

    def deserialize_cache(
        self,
        raw_json: str,
        args: BaseModel,
        ctx: ToolContext,
    ) -> tuple[ToolResult | None, str | None]:
        """Rebuild a ToolResult from cached JSON, optionally returning healed JSON."""
        return None, None

    def throttle(self) -> AbstractAsyncContextManager[Any] | None:
        """Return an optional async throttle context entered before ControlLayer.call_tool."""
        return None

    def call_options(self, control: Any) -> dict[str, Any]:
        """Return optional keyword overrides (`max_retries`, `timeout_s`) for ControlLayer.call_tool."""
        return {}

    def trace_metadata(
        self,
        args: BaseModel,
        result: ToolResult | None = None,
    ) -> dict[str, Any]:
        """Return structured metadata logged on TraceEvent for this tool."""
        return {}
