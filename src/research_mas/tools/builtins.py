"""Built-in research tools wrapping ToolLayer and KnowledgeStore."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from research_mas.memory.knowledge_store import KnowledgeStore
from research_mas.schemas import SourceDocument, ToolRiskLevel
from research_mas.tools.base import BaseTool, ToolContext, ToolResult
from research_mas.tools.layer import ToolLayer
from research_mas.tools.search import is_valid_http_url


class WebSearchArgs(BaseModel):
    """Arguments for the web_search tool."""

    query: str = Field(min_length=1, description="Search query string.")
    max_results: int = Field(
        default=5, ge=1, le=15, description="Maximum search results to return."
    )


class WebSearchTool(BaseTool):
    """Cached, control-guarded web search tool backed by ToolLayer."""

    name = "web_search"
    description = "Search the web for relevant articles and URLs."
    args_schema = WebSearchArgs
    risk_level: ToolRiskLevel = "network"
    cacheable = True

    def __init__(self, tool_layer: ToolLayer) -> None:
        self.tool_layer = tool_layer

    async def execute(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        parsed = WebSearchArgs.model_validate(args)
        results, cache_hit = await self.tool_layer.search(
            parsed.query,
            max_results=parsed.max_results,
            agent_id=ctx.agent_id,
            round_idx=ctx.round_idx,
        )
        sources = [
            SourceDocument(
                source_id="",
                url=item.url.strip(),
                title=item.title.strip() or item.url.strip(),
                snippet=item.snippet.strip(),
                retrieved_by=ctx.agent_id,
            )
            for item in results
            if item.url.strip()
        ]
        if not results:
            observation = f"[search] query={parsed.query!r} (cache_hit={cache_hit}) returned 0 results."
        else:
            preview = "; ".join(f"{r.title or r.url} ({r.url})" for r in results[:5])
            observation = (
                f"[search] query={parsed.query!r} (cache_hit={cache_hit}) -> "
                f"{len(results)} results: {preview}"
            )
        return ToolResult(
            tool_name=self.name,
            data=results,
            observation=observation,
            cache_hit=cache_hit,
            sources=sources,
            metadata={"query": parsed.query, "result_count": len(results)},
        )


class WebFetchArgs(BaseModel):
    """Arguments for the web_fetch tool."""

    url: str = Field(min_length=1, description="HTTP(S) URL of the page to fetch.")


class WebFetchTool(BaseTool):
    """Cached, control-guarded web page fetch tool backed by ToolLayer."""

    name = "web_fetch"
    description = "Fetch and extract readable text from an HTTP(S) URL."
    args_schema = WebFetchArgs
    risk_level: ToolRiskLevel = "network"
    cacheable = True

    def __init__(self, tool_layer: ToolLayer) -> None:
        self.tool_layer = tool_layer

    async def execute(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        parsed = WebFetchArgs.model_validate(args)
        clean_url = parsed.url.strip()
        page, cache_hit = await self.tool_layer.fetch(
            clean_url,
            agent_id=ctx.agent_id,
            round_idx=ctx.round_idx,
        )
        doc = SourceDocument(
            source_id="",
            url=page.url or clean_url,
            title=page.title.strip() or clean_url,
            extracted_text=page.content,
            retrieved_by=ctx.agent_id,
        )
        excerpt = " ".join(page.content.split())[:400]
        observation = (
            f"[fetch] Fetched: {clean_url} (status={page.status_code}, cache_hit={cache_hit}) "
            f"- {page.title or clean_url}: {excerpt}"
        )
        return ToolResult(
            tool_name=self.name,
            data=page,
            observation=observation,
            cache_hit=cache_hit,
            sources=[doc],
            metadata={
                "url": clean_url,
                "status_code": page.status_code,
                "content_chars": len(page.content),
            },
        )


class KnowledgeSearchArgs(BaseModel):
    """Arguments for the knowledge_search tool."""

    query: str = Field(min_length=1, description="Query for cross-run knowledge store.")
    limit: int = Field(
        default=5, ge=1, le=20, description="Maximum recalled knowledge entries."
    )


class KnowledgeSearchTool(BaseTool):
    """Read-only search over verified cross-run KnowledgeStore entries."""

    name = "knowledge_search"
    description = "Search the local cross-run knowledge store for verified prior claims."
    args_schema = KnowledgeSearchArgs
    risk_level: ToolRiskLevel = "read_only"
    cacheable = False

    def __init__(self, knowledge_store: KnowledgeStore, control: Any = None) -> None:
        self.knowledge_store = knowledge_store
        self.control = control

    async def execute(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        parsed = KnowledgeSearchArgs.model_validate(args)

        async def _run_search() -> list[Any]:
            await self.knowledge_store.initialize()
            return await self.knowledge_store.search(parsed.query, limit=parsed.limit)

        if self.control is not None:
            entries = await self.control.call_tool(
                _run_search,
                component="tool",
                step_name=self.name,
                agent_id=ctx.agent_id,
                round_idx=ctx.round_idx,
                cache_hit=False,
                metadata={"query": parsed.query, "limit": parsed.limit},
            )
        else:
            entries = await _run_search()

        sources: list[SourceDocument] = []
        for entry in entries:
            if is_valid_http_url(entry.source_url):
                sources.append(
                    SourceDocument(
                        source_id="",
                        url=entry.source_url,
                        title=entry.source_title or entry.source_url,
                        snippet=entry.evidence or entry.claim,
                        retrieved_by=ctx.agent_id,
                    )
                )

        if not entries:
            observation = (
                f"[knowledge_search] query={parsed.query!r} returned 0 prior entries."
            )
        else:
            lines = [
                f"{e.claim} (source: {e.source_url}, confidence={e.confidence:.2f})"
                for e in entries[:5]
            ]
            observation = (
                f"[knowledge_search] query={parsed.query!r} -> "
                f"{len(entries)} entries: " + "; ".join(lines)
            )

        return ToolResult(
            tool_name=self.name,
            data=entries,
            observation=observation,
            cache_hit=False,
            sources=sources,
            metadata={"query": parsed.query, "entry_count": len(entries)},
        )
