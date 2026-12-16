"""Controlled, cached, and traced ToolLayer wrapping search and fetch backends."""

from __future__ import annotations

import time
from typing import Any

from pydantic import TypeAdapter

from research_mas.schemas import FetchedPage, SearchResultItem, TraceEvent
from research_mas.tools.cache import DiskCache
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


class ToolLayer:
    """Cache-first wrapper enforcing control checks and observability tracing for tools."""

    def __init__(
        self,
        search_backend: SearchBackend,
        fetch_backend: FetchBackend,
        cache: DiskCache,
        control: Any,
        tracer: Any,
        fetch_max_chars: int = 12_000,
    ) -> None:
        self.search_backend = search_backend
        self.fetch_backend = fetch_backend
        self.cache = cache
        self.control = control
        self.tracer = tracer
        self.fetch_max_chars = fetch_max_chars

    def _log_cache_hit(
        self,
        *,
        step_name: str,
        agent_id: str,
        round_idx: int | None,
        latency_ms: float,
        metadata: dict[str, Any],
    ) -> None:
        if self.tracer is None:
            return
        self.tracer.log(
            TraceEvent(
                run_id=self.tracer.run_id,
                component="tool",
                step_name=step_name,
                agent_id=agent_id,
                round_idx=round_idx,
                latency_ms=latency_ms,
                status="ok",
                cache_hit=True,
                metadata=metadata,
            )
        )

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        agent_id: str = "main",
        round_idx: int | None = None,
    ) -> tuple[list[SearchResultItem], bool]:
        """Execute a cached, control-guarded search query and return (results, cache_hit)."""
        self.control.check_can_continue()
        cache_key = f"{self.search_backend.name}:{max_results}:{query.strip().lower()}"
        t0 = time.perf_counter()

        cached_json = await self.cache.get("search", cache_key)
        if cached_json is not None:
            items = _SEARCH_RESULTS_ADAPTER.validate_json(cached_json)
            cleaned, changed = _sanitize_search_items(items)
            if cleaned:
                if changed:
                    cleaned_json = _SEARCH_RESULTS_ADAPTER.dump_json(cleaned).decode(
                        "utf-8"
                    )
                    await self.cache.set("search", cache_key, cleaned_json)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                self._log_cache_hit(
                    step_name="search",
                    agent_id=agent_id,
                    round_idx=round_idx,
                    latency_ms=latency_ms,
                    metadata={"query": query, "result_count": len(cleaned)},
                )
                return cleaned, True

        throttle = getattr(self.search_backend, "throttle", None)
        if callable(throttle):
            async with throttle():
                items = await self.control.call_tool(
                    lambda: self.search_backend.search(query, max_results=max_results),
                    component="tool",
                    step_name="search",
                    agent_id=agent_id,
                    round_idx=round_idx,
                    cache_hit=False,
                    metadata={"query": query},
                )
        else:
            items = await self.control.call_tool(
                lambda: self.search_backend.search(query, max_results=max_results),
                component="tool",
                step_name="search",
                agent_id=agent_id,
                round_idx=round_idx,
                cache_hit=False,
                metadata={"query": query},
            )
        cleaned, _ = _sanitize_search_items(items)
        if cleaned:
            payload_json = _SEARCH_RESULTS_ADAPTER.dump_json(cleaned).decode("utf-8")
            await self.cache.set("search", cache_key, payload_json)
        return cleaned, False

    async def fetch(
        self,
        url: str,
        *,
        agent_id: str = "main",
        round_idx: int | None = None,
    ) -> tuple[FetchedPage, bool]:
        """Fetch a page with cache-first lookup, control enforcement, and trace logging."""
        self.control.check_can_continue()
        backend_name = getattr(
            self.fetch_backend, "name", type(self.fetch_backend).__name__
        )
        cache_key = f"{backend_name}:{self.fetch_max_chars}:{url.strip()}"
        t0 = time.perf_counter()

        cached_json = await self.cache.get("fetch", cache_key)
        if cached_json is not None:
            page = FetchedPage.model_validate_json(cached_json)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            self._log_cache_hit(
                step_name="fetch",
                agent_id=agent_id,
                round_idx=round_idx,
                latency_ms=latency_ms,
                metadata={
                    "url": url,
                    "status_code": page.status_code,
                    "content_chars": len(page.content),
                    "truncated": page.truncated,
                },
            )
            return page, True

        page = await self.control.call_tool(
            lambda: self.fetch_backend.fetch(url, max_chars=self.fetch_max_chars),
            component="tool",
            step_name="fetch",
            agent_id=agent_id,
            round_idx=round_idx,
            cache_hit=False,
            metadata={"url": url},
            max_retries=min(1, self.control.config.max_retries),
            timeout_s=min(12.0, self.control.config.tool_timeout_s),
        )
        await self.cache.set("fetch", cache_key, page.model_dump_json())
        return page, False
