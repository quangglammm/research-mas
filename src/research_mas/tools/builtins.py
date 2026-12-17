"""Built-in research tools directly owning their respective backends."""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from typing import Any

from pydantic import BaseModel, Field, TypeAdapter

from research_mas.memory.knowledge_store import KnowledgeStore
from research_mas.schemas import (
    FetchedPage,
    SearchResultItem,
    SourceDocument,
    ToolRiskLevel,
)
from research_mas.tools.base import BaseTool, ToolContext, ToolResult
from research_mas.tools.fetch import FetchBackend
from research_mas.tools.search import SearchBackend, is_valid_http_url

_SEARCH_RESULTS_ADAPTER = TypeAdapter(list[SearchResultItem])


def _sanitize_search_items(
    items: list[SearchResultItem],
) -> tuple[list[SearchResultItem], bool]:
    """Filter search items to valid http(s) URLs with contiguous 1..N ranks."""
    cleaned: list[SearchResultItem] = []
    changed = False
    for item in items:
        if not is_valid_http_url(item.url):
            changed = True
            continue
        new_rank = len(cleaned) + 1
        if item.rank != new_rank:
            changed = True
            cleaned.append(item.model_copy(update={"rank": new_rank}))
        else:
            cleaned.append(item)
    return cleaned, changed


class WebSearchArgs(BaseModel):
    """Arguments for the web_search tool."""

    query: str = Field(min_length=1, description="Search query string.")
    max_results: int = Field(
        default=5, ge=1, le=15, description="Maximum search results to return."
    )


class WebSearchTool(BaseTool):
    """Web search tool owning only a SearchBackend; caching and control run in ToolBelt."""

    name = "web_search"
    description = "Search the web for relevant articles and URLs."
    args_schema = WebSearchArgs
    risk_level: ToolRiskLevel = "network"
    cacheable = True
    cache_namespace = "search"

    def __init__(self, backend: SearchBackend) -> None:
        self.backend = backend

    def _backend_name(self) -> str:
        return str(getattr(self.backend, "name", type(self.backend).__name__))

    def cache_key(self, args: BaseModel) -> str:
        parsed = WebSearchArgs.model_validate(args)
        return f"{self._backend_name()}:{parsed.max_results}:{parsed.query.strip().lower()}"

    def throttle(self) -> AbstractAsyncContextManager[Any] | None:
        throttle_fn = getattr(self.backend, "throttle", None)
        if callable(throttle_fn):
            return throttle_fn()
        return None

    def _build_result(
        self,
        query: str,
        cleaned: list[SearchResultItem],
        *,
        cache_hit: bool,
        ctx: ToolContext,
    ) -> ToolResult:
        sources = [
            SourceDocument(
                source_id="",
                url=item.url.strip(),
                title=item.title.strip() or item.url.strip(),
                snippet=item.snippet.strip(),
                retrieved_by=ctx.agent_id,
            )
            for item in cleaned
            if item.url.strip()
        ]
        if not cleaned:
            observation = (
                f"[search] query={query!r} (cache_hit={cache_hit}) returned 0 results."
            )
        else:
            preview = "; ".join(f"{r.title or r.url} ({r.url})" for r in cleaned[:5])
            observation = (
                f"[search] query={query!r} (cache_hit={cache_hit}) -> "
                f"{len(cleaned)} results: {preview}"
            )
        return ToolResult(
            tool_name=self.name,
            data=cleaned,
            observation=observation,
            cache_hit=cache_hit,
            sources=sources,
            metadata={"query": query, "result_count": len(cleaned)},
        )

    async def execute(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        parsed = WebSearchArgs.model_validate(args)
        raw_items = await self.backend.search(
            parsed.query, max_results=parsed.max_results
        )
        cleaned, _ = _sanitize_search_items(raw_items)
        return self._build_result(parsed.query, cleaned, cache_hit=False, ctx=ctx)

    def serialize_cache(self, result: ToolResult) -> str | None:
        items = result.data or []
        if not items:
            return None
        return _SEARCH_RESULTS_ADAPTER.dump_json(items).decode("utf-8")

    def deserialize_cache(
        self,
        raw_json: str,
        args: BaseModel,
        ctx: ToolContext,
    ) -> tuple[ToolResult | None, str | None]:
        parsed = WebSearchArgs.model_validate(args)
        items = _SEARCH_RESULTS_ADAPTER.validate_json(raw_json)
        cleaned, changed = _sanitize_search_items(items)
        if not cleaned:
            return None, None
        healed_json = (
            _SEARCH_RESULTS_ADAPTER.dump_json(cleaned).decode("utf-8")
            if changed
            else None
        )
        return (
            self._build_result(parsed.query, cleaned, cache_hit=True, ctx=ctx),
            healed_json,
        )

    def trace_metadata(
        self,
        args: BaseModel,
        result: ToolResult | None = None,
    ) -> dict[str, Any]:
        parsed = WebSearchArgs.model_validate(args)
        meta: dict[str, Any] = {"query": parsed.query}
        if result is not None and isinstance(result.data, list):
            meta["result_count"] = len(result.data)
        return meta


class WebFetchArgs(BaseModel):
    """Arguments for the web_fetch tool."""

    url: str = Field(min_length=1, description="HTTP(S) URL of the page to fetch.")


class WebFetchTool(BaseTool):
    """Web page fetch tool owning only a FetchBackend; caching and control run in ToolBelt."""

    name = "web_fetch"
    description = "Fetch and extract readable text from an HTTP(S) URL."
    args_schema = WebFetchArgs
    risk_level: ToolRiskLevel = "network"
    cacheable = True
    cache_namespace = "fetch"

    def __init__(self, backend: FetchBackend, *, max_chars: int = 12_000) -> None:
        self.backend = backend
        self.max_chars = max_chars

    def _backend_name(self) -> str:
        return str(getattr(self.backend, "name", type(self.backend).__name__))

    def cache_key(self, args: BaseModel) -> str:
        parsed = WebFetchArgs.model_validate(args)
        return f"{self._backend_name()}:{self.max_chars}:{parsed.url.strip()}"

    def call_options(self, control: Any) -> dict[str, Any]:
        return {
            "max_retries": min(1, control.config.max_retries),
            "timeout_s": min(12.0, control.config.tool_timeout_s),
        }

    def _build_result(
        self,
        clean_url: str,
        page: FetchedPage,
        *,
        cache_hit: bool,
        ctx: ToolContext,
    ) -> ToolResult:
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
                "truncated": page.truncated,
            },
        )

    async def execute(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        parsed = WebFetchArgs.model_validate(args)
        clean_url = parsed.url.strip()
        page = await self.backend.fetch(clean_url, max_chars=self.max_chars)
        return self._build_result(clean_url, page, cache_hit=False, ctx=ctx)

    def serialize_cache(self, result: ToolResult) -> str | None:
        if isinstance(result.data, FetchedPage):
            return result.data.model_dump_json()
        return None

    def deserialize_cache(
        self,
        raw_json: str,
        args: BaseModel,
        ctx: ToolContext,
    ) -> tuple[ToolResult | None, str | None]:
        parsed = WebFetchArgs.model_validate(args)
        page = FetchedPage.model_validate_json(raw_json)
        return (
            self._build_result(parsed.url.strip(), page, cache_hit=True, ctx=ctx),
            None,
        )

    def trace_metadata(
        self,
        args: BaseModel,
        result: ToolResult | None = None,
    ) -> dict[str, Any]:
        parsed = WebFetchArgs.model_validate(args)
        meta: dict[str, Any] = {"url": parsed.url.strip()}
        if result is not None and isinstance(result.data, FetchedPage):
            meta["status_code"] = result.data.status_code
            meta["content_chars"] = len(result.data.content)
            meta["truncated"] = result.data.truncated
        return meta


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

    def __init__(self, knowledge_store: KnowledgeStore) -> None:
        self.knowledge_store = knowledge_store

    async def execute(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        parsed = KnowledgeSearchArgs.model_validate(args)
        await self.knowledge_store.initialize()
        entries = await self.knowledge_store.search(parsed.query, limit=parsed.limit)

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

    def trace_metadata(
        self,
        args: BaseModel,
        result: ToolResult | None = None,
    ) -> dict[str, Any]:
        parsed = KnowledgeSearchArgs.model_validate(args)
        return {"query": parsed.query, "limit": parsed.limit}
