"""Tool layer exports: caching, web search, page fetching, tool pool, and ToolBelts."""

from research_mas.tools.base import BaseTool, ToolContext, ToolResult
from research_mas.tools.builtins import (
    KnowledgeSearchTool,
    WebFetchTool,
    WebSearchTool,
)
from research_mas.tools.cache import DiskCache
from research_mas.tools.fetch import FetchBackend, HttpTrafilaturaFetcher, MockFetcher
from research_mas.tools.layer import ToolLayer
from research_mas.tools.registry import ToolAuthorizationError, ToolBelt, ToolPool
from research_mas.tools.search import (
    DuckDuckGoSearchBackend,
    MockSearchBackend,
    SearchBackend,
)

__all__ = [
    "BaseTool",
    "DiskCache",
    "DuckDuckGoSearchBackend",
    "FetchBackend",
    "HttpTrafilaturaFetcher",
    "KnowledgeSearchTool",
    "MockFetcher",
    "MockSearchBackend",
    "SearchBackend",
    "ToolAuthorizationError",
    "ToolBelt",
    "ToolContext",
    "ToolLayer",
    "ToolPool",
    "ToolResult",
    "WebFetchTool",
    "WebSearchTool",
]
