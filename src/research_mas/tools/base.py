"""Base tool abstractions, execution context, and normalized tool results."""

from __future__ import annotations

from abc import ABC, abstractmethod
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
    """Abstract base class for tools registered in a ToolPool."""

    name: str
    description: str
    args_schema: type[BaseModel]
    risk_level: ToolRiskLevel = "read_only"
    cacheable: bool = False

    @abstractmethod
    async def execute(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        """Execute the tool with validated arguments and execution context."""
        ...
