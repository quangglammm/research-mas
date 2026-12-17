"""Unit and integration tests for DiskCache, ToolBelt, built-in tools, Memory stores, and HttpTrafilaturaFetcher."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

import research_mas.tools.fetch as fetch_module
from research_mas.control.controller import ControlLayer
from research_mas.memory.checkpoint import CheckpointStore
from research_mas.memory.knowledge_store import KnowledgeStore
from research_mas.observability.tracer import TraceLogger
from research_mas.schemas import (
    ClassificationResult,
    FetchedPage,
    KnowledgeEntry,
    RunState,
    SearchResultItem,
)
from research_mas.tools.builtins import WebFetchTool, WebSearchTool
from research_mas.tools.cache import DiskCache
from research_mas.tools.fetch import HttpTrafilaturaFetcher
from research_mas.tools.registry import ToolPool
from research_mas.tools.search import DuckDuckGoSearchBackend


class _SpySearchBackend:
    """Counting search backend wrapper for verifying cache-first ToolBelt behavior."""

    name = "spy_search"

    def __init__(self, items: list[SearchResultItem]) -> None:
        self.items = items
        self.calls: list[tuple[str, int]] = []

    async def search(self, query: str, max_results: int = 5) -> list[SearchResultItem]:
        self.calls.append((query, max_results))
        return self.items[:max_results]


class _SpyFetchBackend:
    """Counting fetch backend wrapper for verifying cache-first ToolBelt behavior."""

    name = "spy_fetch"

    def __init__(self, page: FetchedPage) -> None:
        self.page = page
        self.calls: list[tuple[str, int]] = []

    async def fetch(self, url: str, max_chars: int = 12_000) -> FetchedPage:
        self.calls.append((url, max_chars))
        return self.page.model_copy(update={"url": url})


async def test_disk_cache_miss_returns_none(tmp_path: Path) -> None:
    """DiskCache.get returns None on missing keys."""
    cache = DiskCache(tmp_path / "cache.db")
    assert await cache.get("search", "missing-key") is None
    assert await cache.stats() == {"entries": 0, "total_hits": 0}


async def test_disk_cache_set_get_round_trip_and_stats_hits(tmp_path: Path) -> None:
    """DiskCache stores payloads, normalizes whitespace, and increments hit_count."""
    cache = DiskCache(tmp_path / "cache.db")
    await cache.set("search", "  vllm pagedattention  ", '{"ok": true}')
    assert await cache.stats() == {"entries": 1, "total_hits": 0}

    first = await cache.get("search", "vllm pagedattention")
    second = await cache.get("search", "  vllm pagedattention")
    assert first == '{"ok": true}'
    assert second == '{"ok": true}'
    assert await cache.get("fetch", "vllm pagedattention") is None
    assert await cache.stats() == {"entries": 1, "total_hits": 2}


async def test_disk_cache_ttl_expiry_evicts_entry(tmp_path: Path) -> None:
    """Expired entries are evicted on get() and return None."""
    cache = DiskCache(tmp_path / "cache.db")
    await cache.set(
        "fetch", "https://example.com", '{"url": "https://example.com"}', ttl_s=0
    )
    await asyncio.sleep(0.05)

    assert await cache.get("fetch", "https://example.com") is None
    assert await cache.stats() == {"entries": 0, "total_hits": 0}


async def test_disk_cache_clear(tmp_path: Path) -> None:
    """DiskCache.clear removes all cached rows and resets stats."""
    cache = DiskCache(tmp_path / "cache.db")
    await cache.set("search", "q1", "[]")
    await cache.set("fetch", "u1", "{}")
    assert (await cache.stats())["entries"] == 2

    await cache.clear()
    assert await cache.stats() == {"entries": 0, "total_hits": 0}
    assert await cache.get("search", "q1") is None
    assert await cache.get("fetch", "u1") is None


async def test_tool_belt_cache_first_search_and_fetch_with_trace(
    tmp_path: Path,
    control_layer: ControlLayer,
    trace_logger: TraceLogger,
) -> None:
    """ToolBelt serves repeated WebSearchTool and WebFetchTool calls from DiskCache and traces cache_hit."""
    from research_mas.tools.base import ToolContext

    search_backend = _SpySearchBackend(
        [
            SearchResultItem(
                title="SQLite FTS5",
                url="https://sqlite.org/fts5.html",
                snippet="Full-text search extension",
                rank=1,
            )
        ]
    )
    fetch_backend = _SpyFetchBackend(
        FetchedPage(
            url="https://sqlite.org/fts5.html",
            title="SQLite FTS5",
            content="FTS5 supports BM25 ranking.",
            status_code=200,
            content_type="text/html",
            truncated=False,
        )
    )
    cache = DiskCache(tmp_path / "tool_cache.db")
    pool = ToolPool(
        [
            WebSearchTool(search_backend),
            WebFetchTool(fetch_backend, max_chars=4_000),
        ]
    )
    belt = pool.bind(
        "worker",
        cache=cache,
        control=control_layer,
        tracer=trace_logger,
    )
    ctx = ToolContext(agent_id="worker_1", round_idx=0)

    res_1 = await belt.call("web_search", {"query": "sqlite fts5", "max_results": 3}, ctx=ctx)
    res_2 = await belt.call("web_search", {"query": "  SQLite FTS5 ", "max_results": 3}, ctx=ctx)
    assert res_1.cache_hit is False
    assert res_2.cache_hit is True
    assert res_1.data == res_2.data
    assert len(search_backend.calls) == 1

    fres_1 = await belt.call("web_fetch", {"url": "https://sqlite.org/fts5.html"}, ctx=ctx)
    fres_2 = await belt.call("web_fetch", {"url": "https://sqlite.org/fts5.html"}, ctx=ctx)
    assert fres_1.cache_hit is False
    assert fres_2.cache_hit is True
    assert fres_1.data == fres_2.data
    assert len(fetch_backend.calls) == 1
    assert fetch_backend.calls[0] == ("https://sqlite.org/fts5.html", 4_000)

    assert len(trace_logger.events) == 4
    assert [(e.step_name, e.cache_hit, e.status) for e in trace_logger.events] == [
        ("web_search", False, "ok"),
        ("web_search", True, "ok"),
        ("web_fetch", False, "ok"),
        ("web_fetch", True, "ok"),
    ]


async def test_checkpoint_store_atomic_save_load_exists_and_list_runs(
    tmp_path: Path,
) -> None:
    """CheckpointStore atomically saves, loads, checks existence, and sorts runs newest-first."""
    store = CheckpointStore(tmp_path / "checkpoints")
    assert not store.exists("run_alpha")

    with pytest.raises(FileNotFoundError):
        store.load("run_alpha")

    state_old = RunState(
        run_id="run_old",
        query="Old query",
        stage="classified",
        classification=ClassificationResult(
            complexity="simple",
            mode="single",
            reasoning="focused",
            estimated_subtasks=1,
        ),
    )
    saved_path = store.save(state_old)
    assert saved_path.is_file()
    assert list((tmp_path / "checkpoints").glob("*.tmp")) == []
    assert store.exists("run_old")

    loaded = store.load("run_old")
    assert loaded.run_id == "run_old"
    assert loaded.query == "Old query"
    assert loaded.stage == "classified"

    await asyncio.sleep(0.02)
    state_mid = RunState(
        run_id="run_mid",
        query="Mid query",
        stage="researching",
        mode_override="pipeline",
    )
    store.save(state_mid)

    await asyncio.sleep(0.02)
    state_new = RunState(
        run_id="run_new", query="New query", stage="completed", mode_override="agentic"
    )
    store.save(state_new)

    runs = store.list_runs()
    assert [item["run_id"] for item in runs] == ["run_new", "run_mid", "run_old"]
    assert runs[0]["stage"] == "completed"
    assert runs[0]["mode"] == "agentic"
    assert runs[2]["mode"] == "single"


async def test_knowledge_store_deduplicates_claim_and_source_url(
    tmp_path: Path,
) -> None:
    """add_entries() deduplicates identical (claim, source_url) pairs across and within batches."""
    store = KnowledgeStore(tmp_path / "knowledge.db")
    await store.initialize()

    entry_1 = KnowledgeEntry(
        entry_id="ke_1",
        run_id="run_1",
        query="vllm caching",
        claim="vLLM uses PagedAttention for KV cache blocks.",
        evidence="Blocks eliminate external fragmentation.",
        source_url="https://docs.vllm.ai/paged",
        source_title="vLLM Docs",
        confidence=0.9,
    )
    entry_1_dup_in_batch = KnowledgeEntry(
        entry_id="ke_2",
        run_id="run_1",
        query="vllm caching",
        claim="vLLM uses PagedAttention for KV cache blocks.",
        evidence="Duplicate in same batch",
        source_url="https://docs.vllm.ai/paged",
        source_title="vLLM Docs",
        confidence=0.8,
    )
    entry_same_claim_diff_url = KnowledgeEntry(
        entry_id="ke_3",
        run_id="run_1",
        query="vllm caching",
        claim="vLLM uses PagedAttention for KV cache blocks.",
        evidence="Corroborated elsewhere.",
        source_url="https://mock.research.local/vllm",
        source_title="Benchmark Note",
        confidence=0.85,
    )

    inserted_first = await store.add_entries(
        [entry_1, entry_1_dup_in_batch, entry_same_claim_diff_url]
    )
    assert inserted_first == 2
    assert await store.count() == 2

    entry_1_dup_later = KnowledgeEntry(
        entry_id="ke_4",
        run_id="run_2",
        query="vllm caching",
        claim="vLLM uses PagedAttention for KV cache blocks.",
        evidence="Later run duplicate",
        source_url="https://docs.vllm.ai/paged",
        source_title="vLLM Docs",
        confidence=0.95,
    )
    inserted_second = await store.add_entries([entry_1_dup_later])
    assert inserted_second == 0
    assert await store.count() == 2


async def test_knowledge_store_search_punctuation_and_list_recent(
    tmp_path: Path,
) -> None:
    """search() handles punctuation safely without FTS5 syntax errors and list_recent() orders newest-first."""
    store = KnowledgeStore(tmp_path / "knowledge.db")
    entries = [
        KnowledgeEntry(
            entry_id="ke_old",
            run_id="run_1",
            query="sqlite",
            claim="SQLite FTS5 supports BM25 ranking.",
            evidence="Full-text search extension.",
            source_url="https://sqlite.org/fts5.html",
            source_title="SQLite FTS5",
            confidence=0.75,
            created_at="2026-01-01T00:00:00+00:00",
        ),
        KnowledgeEntry(
            entry_id="ke_mid",
            run_id="run_2",
            query="vllm",
            claim="vLLM supports C++ custom kernels and PagedAttention for test workloads.",
            evidence="High throughput inference engine.",
            source_url="https://docs.vllm.ai/en/latest/",
            source_title="vLLM Engine",
            confidence=0.92,
            created_at="2026-01-02T00:00:00+00:00",
        ),
        KnowledgeEntry(
            entry_id="ke_new",
            run_id="run_3",
            query="sglang",
            claim="SGLang uses RadixAttention for prefix sharing.",
            evidence="Radix tree KV cache reuse.",
            source_url="https://docs.sglang.ai/",
            source_title="SGLang Runtime",
            confidence=0.88,
            created_at="2026-01-03T00:00:00+00:00",
        ),
    ]
    assert await store.add_entries(entries) == 3
    assert await store.count() == 3

    hits = await store.search("C++ & vLLM: (test)?", limit=5)
    assert len(hits) >= 1
    assert hits[0].entry_id == "ke_mid"
    assert all(isinstance(item, KnowledgeEntry) for item in hits)

    assert await store.search("??? !!! ---", limit=5) == []

    recent = await store.list_recent(limit=2)
    assert [item.entry_id for item in recent] == ["ke_new", "ke_mid"]


@pytest.mark.parametrize(
    "bad_url",
    [
        "ftp://example.com/archive.tar.gz",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "not-a-url",
        "https://",
    ],
)
async def test_http_fetcher_rejects_non_http_urls(bad_url: str) -> None:
    """HttpTrafilaturaFetcher rejects non-http(s) or hostless URLs with ValueError."""
    fetcher = HttpTrafilaturaFetcher()
    with pytest.raises(ValueError, match="http or https"):
        await fetcher.fetch(bad_url)


class _FakeStreamResponse:
    """Minimal async streamed HTTP response stub matching httpx.Response interface."""

    def __init__(
        self,
        chunks: list[bytes],
        *,
        status_code: int = 200,
        content_type: str = "text/html; charset=utf-8",
        encoding: str | None = "utf-8",
    ) -> None:
        self._chunks = chunks
        self.status_code = status_code
        self.headers = {"content-type": content_type}
        self.encoding = encoding

    def raise_for_status(self) -> None:
        return None

    async def aiter_bytes(self):
        for chunk in self._chunks:
            yield chunk

    async def __aenter__(self) -> "_FakeStreamResponse":
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None


class _FakeAsyncClient:
    """Minimal httpx.AsyncClient replacement yielding a preset _FakeStreamResponse."""

    def __init__(self, response: _FakeStreamResponse) -> None:
        self._response = response

    def stream(self, method: str, url: str) -> _FakeStreamResponse:
        assert method == "GET"
        return self._response

    async def __aenter__(self) -> "_FakeAsyncClient":
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None


async def test_http_fetcher_extracts_html_from_streamed_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HttpTrafilaturaFetcher extracts clean HTML text and title from streamed chunks."""
    html_doc = (
        "<html><head><title>vLLM Architecture Overview</title>"
        "<script>console.log('ignore_script_body');</script></head>"
        "<body><article><h1>PagedAttention</h1>"
        "<p>PagedAttention partitions KV cache tensors into fixed blocks to prevent fragmentation.</p>"
        "<p>Continuous batching schedules requests at each decoding iteration for higher throughput.</p>"
        "</article></body></html>"
    ).encode("utf-8")
    mid = len(html_doc) // 2
    fake_response = _FakeStreamResponse([html_doc[:mid], html_doc[mid:]])

    monkeypatch.setattr(
        fetch_module.httpx,
        "AsyncClient",
        lambda **_kwargs: _FakeAsyncClient(fake_response),
    )

    fetcher = HttpTrafilaturaFetcher()
    page = await fetcher.fetch("https://docs.vllm.ai/paged", max_chars=5_000)

    assert page.url == "https://docs.vllm.ai/paged"
    assert page.title == "vLLM Architecture Overview"
    assert page.status_code == 200
    assert page.content_type == "text/html"
    assert page.truncated is False
    assert "PagedAttention" in page.content
    assert "ignore_script_body" not in page.content


async def test_http_fetcher_extracts_and_truncates_plain_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HttpTrafilaturaFetcher preserves text/plain bodies and enforces max_chars truncation."""
    raw_body = b"Line one of plain text evidence. Line two exceeds the max_chars limit."
    fake_response = _FakeStreamResponse(
        [raw_body],
        status_code=200,
        content_type="text/plain; charset=utf-8",
    )

    monkeypatch.setattr(
        fetch_module.httpx,
        "AsyncClient",
        lambda **_kwargs: _FakeAsyncClient(fake_response),
    )

    fetcher = HttpTrafilaturaFetcher()
    page = await fetcher.fetch("https://example.com/notes.txt", max_chars=24)

    assert page.content_type == "text/plain"
    assert page.status_code == 200
    assert page.truncated is True
    assert page.content == "Line one of plain text e"
    assert len(page.content) == 24


async def test_duckduckgo_backend_filters_non_http_urls_and_preserves_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DuckDuckGoSearchBackend skips relative and non-http(s) URLs with contiguous ranks."""
    backend = DuckDuckGoSearchBackend()
    raw_hits = [
        {"title": "Relative Redirect", "href": "/go/v1/AS6ICZCqz", "body": "skip me"},
        {
            "title": "Valid HTTPS",
            "href": "https://docs.vllm.ai/en/latest/",
            "body": "vllm",
        },
        {"title": "JS Link", "href": "javascript:void(0)", "body": "skip js"},
        {
            "title": "FTP Link",
            "href": "ftp://files.example.com/a.txt",
            "body": "skip ftp",
        },
        {"title": "Valid HTTP", "href": "http://example.org/guide", "body": "guide"},
    ]
    monkeypatch.setattr(backend, "_search_sync", lambda _q, _n: raw_hits)

    results = await backend.search("vllm", max_results=5)
    assert [item.url for item in results] == [
        "https://docs.vllm.ai/en/latest/",
        "http://example.org/guide",
    ]
    assert [item.rank for item in results] == [1, 2]


async def test_web_search_tool_sanitizes_stale_cached_relative_urls(
    tmp_path: Path,
    control_layer: ControlLayer,
    trace_logger: TraceLogger,
) -> None:
    """WebSearchTool via ToolBelt strips invalid cached URLs, heals cache, and falls back if all invalid."""
    from pydantic import TypeAdapter

    adapter = TypeAdapter(list[SearchResultItem])
    cache = DiskCache(tmp_path / "stale_cache.db")

    # 1. Mixed stale entry: 1 invalid /go/v1/... + 1 valid https URL
    mixed_items = [
        SearchResultItem(title="Bad", url="/go/v1/abc", snippet="bad", rank=1),
        SearchResultItem(
            title="Good",
            url="https://docs.pydantic.dev/latest/",
            snippet="good",
            rank=2,
        ),
    ]
    await cache.set(
        "search",
        "spy_search:5:pydantic v2",
        adapter.dump_json(mixed_items).decode("utf-8"),
    )

    # 2. All-invalid stale entry: should bypass cache and invoke live backend
    bad_only_items = [
        SearchResultItem(title="OnlyBad", url="/go/v1/onlybad", snippet="bad", rank=1)
    ]
    await cache.set(
        "search",
        "spy_search:5:all bad query",
        adapter.dump_json(bad_only_items).decode("utf-8"),
    )

    live_item = SearchResultItem(
        title="Live Valid",
        url="https://sqlite.org/fts5.html",
        snippet="live",
        rank=1,
    )
    search_backend = _SpySearchBackend([live_item])
    pool = ToolPool([WebSearchTool(search_backend)])
    belt = pool.bind("worker", cache=cache, control=control_layer, tracer=trace_logger)

    res_cleaned = await belt.call("web_search", {"query": "pydantic v2", "max_results": 5})
    assert res_cleaned.cache_hit is True
    assert [(i.url, i.rank) for i in res_cleaned.data] == [
        ("https://docs.pydantic.dev/latest/", 1)
    ]
    assert len(search_backend.calls) == 0

    healed_raw = await cache.get("search", "spy_search:5:pydantic v2")
    assert healed_raw is not None
    assert "/go/v1/abc" not in healed_raw

    res_live = await belt.call("web_search", {"query": "all bad query", "max_results": 5})
    assert res_live.cache_hit is False
    assert [(i.url, i.rank) for i in res_live.data] == [
        ("https://sqlite.org/fts5.html", 1)
    ]
    assert len(search_backend.calls) == 1


async def test_duckduckgo_backend_serializes_concurrent_searches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DuckDuckGoSearchBackend enforces max_concurrency=1 across concurrent calls."""
    import time as time_mod

    backend = DuckDuckGoSearchBackend(max_concurrency=1, min_interval_s=0.0)
    active = 0
    peak = 0

    def _slow_sync(query: str, max_results: int) -> list[dict[str, object]]:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        time_mod.sleep(0.03)
        active -= 1
        return [{"title": query, "href": "https://example.com/a", "body": "ok"}]

    monkeypatch.setattr(backend, "_search_sync", _slow_sync)
    results = await asyncio.gather(
        backend.search("q1", max_results=1),
        backend.search("q2", max_results=1),
        backend.search("q3", max_results=1),
    )
    assert peak == 1
    assert all(len(r) == 1 for r in results)


async def test_web_search_tool_does_not_cache_empty_results(
    tmp_path: Path,
    control_layer: ControlLayer,
    trace_logger: TraceLogger,
) -> None:
    """WebSearchTool via ToolBelt must not cache empty [] results so later calls can recover."""

    class _FlakyEmptySearchBackend:
        name = "flaky_search"

        def __init__(self) -> None:
            self.calls = 0

        async def search(
            self, query: str, max_results: int = 5
        ) -> list[SearchResultItem]:
            self.calls += 1
            if self.calls == 1:
                return []
            return [
                SearchResultItem(
                    title="Recovered",
                    url="https://example.com/recovered",
                    snippet="valid hit",
                    rank=1,
                )
            ]

    backend = _FlakyEmptySearchBackend()
    cache = DiskCache(tmp_path / "empty_cache.db")
    belt = ToolPool([WebSearchTool(backend)]).bind(
        "worker", cache=cache, control=control_layer, tracer=trace_logger
    )

    res1 = await belt.call("web_search", {"query": "transient empty", "max_results": 5})
    assert res1.data == []
    assert res1.cache_hit is False
    assert backend.calls == 1

    res2 = await belt.call("web_search", {"query": "transient empty", "max_results": 5})
    assert res2.cache_hit is False
    assert len(res2.data) == 1
    assert res2.data[0].url == "https://example.com/recovered"
    assert backend.calls == 2

    res3 = await belt.call("web_search", {"query": "transient empty", "max_results": 5})
    assert res3.cache_hit is True
    assert len(res3.data) == 1
    assert backend.calls == 2


async def test_web_search_tool_throttle_outside_call_timeout(
    tmp_path: Path,
    trace_logger: TraceLogger,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Queued concurrent searches wait on throttle() before call_tool's per-call timeout starts."""
    import time as time_mod

    from research_mas.config import ControlConfig

    cfg = ControlConfig(tool_timeout_s=0.12, max_retries=0, retry_base_delay_s=0.001)
    control = ControlLayer(cfg, trace_logger)
    backend = DuckDuckGoSearchBackend(max_concurrency=1, min_interval_s=0.0)

    def _slow_sync(query: str, max_results: int) -> list[dict[str, object]]:
        time_mod.sleep(0.07)
        return [{"title": query, "href": f"https://example.com/{query}", "body": "ok"}]

    monkeypatch.setattr(backend, "_search_sync", _slow_sync)
    cache = DiskCache(tmp_path / "throttle_cache.db")
    belt = ToolPool([WebSearchTool(backend)]).bind(
        "worker", cache=cache, control=control, tracer=trace_logger
    )

    # 3 serialized calls * 0.07s = ~0.21s > tool_timeout_s (0.12s); all 3 must succeed
    results = await asyncio.gather(
        belt.call("web_search", {"query": "q1", "max_results": 1}),
        belt.call("web_search", {"query": "q2", "max_results": 1}),
        belt.call("web_search", {"query": "q3", "max_results": 1}),
    )
    assert all(len(res.data) == 1 and res.cache_hit is False for res in results)
