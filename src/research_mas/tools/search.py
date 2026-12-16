"""Search backend protocol and DuckDuckGo / deterministic mock implementations."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Protocol, runtime_checkable
from urllib.parse import urlparse

from research_mas.schemas import SearchResultItem

_DDG_THROTTLED: ContextVar[bool] = ContextVar("_ddg_throttled", default=False)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "how",
        "what",
        "why",
        "when",
        "where",
        "which",
        "who",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "vs",
        "versus",
        "about",
        "into",
        "using",
    }
)


@dataclass(frozen=True, slots=True)
class MockArticle:
    """Canonical mock search + fetch corpus record."""

    url: str
    title: str
    snippet: str
    keywords: tuple[str, ...]
    content: str


MOCK_CORPUS: tuple[MockArticle, ...] = (
    MockArticle(
        url="https://sqlite.org/fts5.html",
        title="SQLite FTS5 Extension: Full-Text Search, BM25 Ranking, and Tokenizers",
        snippet=(
            "FTS5 is an SQLite virtual table module providing full-text search, built-in "
            "BM25 ranking, unicode61/porter/trigram tokenizers, and external content tables."
        ),
        keywords=(
            "sqlite",
            "fts5",
            "bm25",
            "full-text",
            "search",
            "tokenizer",
            "unicode61",
            "porter",
            "trigram",
            "virtual",
        ),
        content=(
            "SQLite FTS5 is a virtual table module that provides high-performance full-text search "
            "capabilities directly inside SQLite databases. Unlike standard B-tree indexes, FTS5 "
            "maintains an inverted index mapping terms to document rowids and positions.\n\n"
            "Key capabilities include:\n"
            "1. BM25 Ranking: The built-in bm25(table) auxiliary function scores matching rows using "
            "Okapi BM25. Note that SQLite's bm25() returns negative numbers so that ORDER BY bm25(tbl) "
            "ASC places the most relevant matches first. Custom column weights can be passed as "
            "trailing arguments to bm25().\n"
            "2. Tokenizers: FTS5 ships with unicode61 (default, case-insensitive with diacritic "
            "removal), ascii, porter (English stemming wrapping unicode61), and trigram (for "
            "substring matching).\n"
            "3. External Content and Contentless Tables: Using content='source_table' and "
            "content_rowid='id', teams can avoid duplicating raw text while keeping FTS5 indexes "
            "synchronized via INSERT/UPDATE/DELETE triggers.\n"
            "4. Query Syntax: Supports boolean operators (AND, OR, NOT), phrase queries in double "
            "quotes, prefix queries with '*', and column filters such as title:sqlite."
        ),
    ),
    MockArticle(
        url="https://mock.research.local/sqlite-fts5-patterns",
        title="Production SQLite FTS5 Patterns in Async Python Applications",
        snippet=(
            "Best practices for SQLite FTS5 with WAL mode, asyncio.Lock + asyncio.to_thread, "
            "safe MATCH query escaping, and clean connection teardown on Windows."
        ),
        keywords=(
            "sqlite",
            "fts5",
            "python",
            "asyncio",
            "wal",
            "windows",
            "lock",
            "match",
            "knowledge",
        ),
        content=(
            "Running SQLite FTS5 inside Python asyncio services requires careful concurrency and "
            "resource management, especially on Windows where open file handles block directory cleanup.\n\n"
            "Recommended patterns:\n"
            "- Enable PRAGMA journal_mode=WAL; so concurrent readers do not block writers.\n"
            "- Serialize writes with an asyncio.Lock and offload blocking sqlite3 calls via "
            "asyncio.to_thread().\n"
            "- Open and close sqlite3.connect(db_path, timeout=30.0) per operation inside a "
            "try...finally: conn.close() block rather than holding long-lived connections.\n"
            "- Sanitize user queries before passing them to MATCH by quoting individual tokens "
            "with double quotes so punctuation such as hyphens or colons does not trigger FTS5 "
            "syntax errors."
        ),
    ),
    MockArticle(
        url="https://docs.vllm.ai/en/latest/architecture/paged_attention",
        title="vLLM Architecture: PagedAttention, Continuous Batching, and Prefix Caching",
        snippet=(
            "vLLM eliminates KV-cache fragmentation via PagedAttention, supports continuous "
            "batching, automatic prefix caching, and OpenAI-compatible serving."
        ),
        keywords=(
            "vllm",
            "pagedattention",
            "kv",
            "cache",
            "batching",
            "inference",
            "serving",
            "sglang",
            "openai",
        ),
        content=(
            "vLLM is a high-throughput, memory-efficient LLM inference and serving engine built "
            "around PagedAttention. PagedAttention partitions each sequence's KV cache into fixed-size "
            "blocks mapped through a block table, eliminating external fragmentation and enabling "
            "near-zero waste in KV memory allocation.\n\n"
            "Core features in vLLM:\n"
            "- Continuous (iteration-level) batching allows new requests to join and finished "
            "requests to leave at every decoding step, maximizing GPU utilization.\n"
            "- Automatic Prefix Caching (APC) hashes KV blocks of shared system prompts and few-shot "
            "prefixes so subsequent requests skip redundant prefill computation.\n"
            "- Structured outputs are supported via guided decoding backends (xgrammar, outlines, "
            "lm-format-enforcer) exposed through an OpenAI-compatible /v1/chat/completions API.\n"
            "- Ecosystem maturity: broad model architecture support, tensor/pipeline parallelism, "
            "and production observability metrics via Prometheus."
        ),
    ),
    MockArticle(
        url="https://docs.sglang.ai/backend/radix_attention",
        title="SGLang Runtime: RadixAttention, Zero-Overhead Scheduling, and Constrained Decoding",
        snippet=(
            "SGLang uses RadixAttention to retain KV caches in a radix tree across multi-turn "
            "calls and accelerates JSON schema decoding with compressed finite state machines."
        ),
        keywords=(
            "sglang",
            "radixattention",
            "radix",
            "vllm",
            "kv",
            "cache",
            "structured",
            "json",
            "inference",
        ),
        content=(
            "SGLang is a structured generation language and fast runtime for LLMs. Its centerpiece "
            "memory management mechanism, RadixAttention, organizes cached KV tensors in a radix "
            "tree (prefix trie) managed with an LRU eviction policy.\n\n"
            "Why RadixAttention matters for multi-agent and tree-search workloads:\n"
            "- Unlike request-scoped KV caches, RadixAttention preserves prefixes across multi-turn "
            "conversations, self-consistency branches, and agent tool-call loops automatically.\n"
            "- SGLang's compressed Finite State Machine (FSM) jumps through deterministic JSON "
            "boilerplate tokens in a single step, significantly cutting structured-output latency.\n"
            "- Zero-overhead CPU scheduler overlaps scheduling with GPU kernel execution, improving "
            "time-to-first-token (TTFT) and inter-token latency (ITL) under high concurrency."
        ),
    ),
    MockArticle(
        url="https://mock.research.local/vllm-vs-sglang-benchmarks",
        title="Comparing vLLM vs SGLang for Multi-Agent and Structured JSON Workloads",
        snippet=(
            "Tradeoff comparison of vLLM and SGLang covering KV-cache reuse, structured JSON "
            "throughput, hardware support, and operational tradeoffs."
        ),
        keywords=(
            "vllm",
            "sglang",
            "compare",
            "comparison",
            "benchmark",
            "throughput",
            "latency",
            "json",
            "agent",
        ),
        content=(
            "Choosing between vLLM and SGLang depends on workload structure and operational needs.\n\n"
            "1. Prefix Reuse: SGLang's RadixAttention excels when agents repeatedly branch off "
            "shared multi-turn histories or tree-structured prompts, achieving high cache hit rates "
            "automatically. vLLM's Automatic Prefix Caching achieves similar savings on fixed shared "
            "system prefixes once enabled.\n"
            "2. Structured Outputs: SGLang's compressed FSM decoding and xgrammar integration reduce "
            "schema-enforcement overhead on JSON-heavy pipelines; modern vLLM releases also integrate "
            "xgrammar for fast grammar masking.\n"
            "3. Operational Maturity & Model Breadth: vLLM typically leads in day-zero support for "
            "diverse model architectures, multi-node Ray/Kubernetes integrations, and hardware backends "
            "(NVIDIA, AMD ROCm, TPU, CPU). SGLang often leads on raw throughput for structured "
            "agentic loops on NVIDIA GPUs."
        ),
    ),
    MockArticle(
        url="https://mock.research.local/multi-agent-research-system",
        title="Multi-Agent Research Architectures: Orchestrator-Worker Patterns and Tradeoffs",
        snippet=(
            "Orchestrator-worker multi-agent systems parallelize search across isolated subagent "
            "context windows, trading 4x-15x token usage for higher recall on complex queries."
        ),
        keywords=(
            "multi-agent",
            "orchestrator",
            "subagent",
            "worker",
            "research",
            "architecture",
            "single",
            "pipeline",
            "token",
        ),
        content=(
            "Multi-agent research systems decompose complex open-ended questions into focused "
            "subtasks executed in parallel by specialized subagents.\n\n"
            "Architectural comparison:\n"
            "- Single-Agent ReAct: Low coordination overhead and minimal token usage; works well "
            "for simple fact lookup, but suffers context bloat when exploring many sources.\n"
            "- Fixed Fan-Out Pipeline: Plans subtasks once and executes workers in parallel before "
            "synthesis; predictable cost, though unable to adapt when initial searches miss key facts.\n"
            "- Iterative Orchestrator-Worker (Agentic): Runs multi-round search, assesses evidence "
            "coverage after each round, and spawns targeted follow-up subagents for remaining gaps.\n\n"
            "Empirical studies report that multi-agent setups can substantially outperform single-agent "
            "baselines on breadth-first research tasks while consuming roughly 4x to 15x more tokens, "
            "making adaptive query routing essential."
        ),
    ),
    MockArticle(
        url="https://mock.research.local/multi-agent-failure-modes",
        title="Failure Modes in Multi-Agent Research Systems and Deterministic Guardrails",
        snippet=(
            "Common failure modes include token amplification, cascading timeouts, JSON parse "
            "errors, hallucinated citations, and runaway subagent spawning."
        ),
        keywords=(
            "multi-agent",
            "failure",
            "modes",
            "guardrails",
            "control",
            "budget",
            "hallucinated",
            "citation",
            "timeout",
            "error",
        ),
        content=(
            "Production multi-agent research pipelines fail in predictable ways unless bounded by "
            "a deterministic control layer outside the LLM prompt loop:\n\n"
            "1. Budget & Token Amplification: Unbounded reflection loops or too many parallel "
            "subagents exhaust token and USD budgets before synthesis begins.\n"
            "2. Cascading Timeouts & Transient Tool Errors: Web search and page fetchers experience "
            "rate limits and hung sockets; per-call timeouts, exponential backoff retries, and "
            "disk caching prevent transient errors from aborting an entire run.\n"
            "3. Structured Output Parse Failures: Weak or unguided models emit malformed JSON; "
            "Pydantic v2 validation with bounded JSON-repair retries isolates parse errors.\n"
            "4. Hallucinated or Unverified Citations: Synthesizers may cite URLs never retrieved; "
            "a dedicated citation verification pass checking claims against SourceDocuments detects "
            "unsupported claims and computes citation coverage.\n"
            "5. Lack of Kill Switches & Checkpoints: Global kill flags and per-stage checkpoints "
            "allow graceful termination and partial recovery."
        ),
    ),
    MockArticle(
        url="https://docs.pydantic.dev/latest/concepts/models/",
        title="Pydantic v2 Concepts: BaseModel, Rust-Powered Validation, and JSON Schema",
        snippet=(
            "Pydantic v2 uses pydantic-core in Rust for fast validation via model_validate_json, "
            "TypeAdapter, strict typing, and JSON schema generation."
        ),
        keywords=(
            "pydantic",
            "v2",
            "basemodel",
            "validation",
            "schema",
            "json",
            "typeadapter",
            "rust",
            "python",
        ),
        content=(
            "Pydantic v2 replaces the pure-Python validation engine with pydantic-core written in "
            "Rust, delivering order-of-magnitude speedups for parsing and serialization.\n\n"
            "Key APIs for structured LLM and tool pipelines:\n"
            "- model_validate() and model_validate_json(): Parse dicts or raw JSON strings directly "
            "into strongly typed BaseModel instances in a single Rust pass.\n"
            "- model_dump() and model_dump_json(): Serialize models cleanly for SQLite caches, "
            "JSONL trace logs, and checkpoint files.\n"
            "- TypeAdapter: Validate and serialize non-BaseModel types such as list[SearchResultItem] "
            "or union types without boilerplate wrapper models.\n"
            "- Field constraints (ge, le, min_length) and model_json_schema() enable contract-first "
            "schemas shared across agents, tools, and evaluation harnesses."
        ),
    ),
    MockArticle(
        url="https://docs.python.org/3/library/asyncio-task.html",
        title="Python 3.11+ Asyncio: TaskGroup, Semaphores, Timeouts, and to_thread",
        snippet=(
            "Structured concurrency with asyncio.TaskGroup, bounded parallelism via Semaphore, "
            "asyncio.timeout, and offloading blocking I/O with asyncio.to_thread."
        ),
        keywords=(
            "python",
            "asyncio",
            "taskgroup",
            "semaphore",
            "lock",
            "timeout",
            "to_thread",
            "gather",
            "concurrency",
        ),
        content=(
            "Modern Python 3.11+ asyncio provides structured primitives for reliable concurrent "
            "agent orchestration:\n\n"
            "- asyncio.Semaphore limits concurrent subagents or HTTP requests so external APIs and "
            "local vLLM servers are not overwhelmed.\n"
            "- asyncio.TaskGroup enforces structured concurrency, cancelling sibling tasks cleanly "
            "when an unhandled error occurs, while asyncio.gather(..., return_exceptions=True) "
            "allows partial subagent results to be salvaged.\n"
            "- asyncio.wait_for and asyncio.timeout enforce strict per-tool, per-subagent, and "
            "overall run deadlines.\n"
            "- asyncio.to_thread offloads synchronous libraries (such as sqlite3, trafilatura, or "
            "ddgs) onto a worker thread without blocking the event loop."
        ),
    ),
    MockArticle(
        url="https://mock.research.local/citation-verification-evals",
        title="Citation Grounding and LLM-as-a-Judge Ablation Benchmarks",
        snippet=(
            "Evaluating research agents across single, pipeline, and agentic arms using "
            "claim-level citation coverage, failure taxonomy, and rubric-based LLM judges."
        ),
        keywords=(
            "citation",
            "verification",
            "eval",
            "ablation",
            "judge",
            "rubric",
            "grounding",
            "coverage",
            "benchmark",
        ),
        content=(
            "Evaluating multi-agent research systems requires more than final-answer fluency. "
            "Robust benchmarks compare multiple execution arms (single-agent, fixed pipeline, "
            "iterative agentic) across identical queries while tracking cost, latency, citation "
            "coverage, and classified failure modes.\n\n"
            "Essential metrics include:\n"
            "- Citation Coverage: Fraction of substantive claims backed by at least one verified "
            "SourceDocument retrieved during the run.\n"
            "- Groundedness & Accuracy: Structured LLM-as-a-Judge scores across relevance, "
            "completeness, factual grounding, citation accuracy, and coherence.\n"
            "- Efficiency Tradeoffs: Quality-per-token and quality-per-dollar across simple, "
            "comparative, and complex research queries."
        ),
    ),
)

_CORPUS_BY_URL: dict[str, MockArticle] = {
    article.url: article for article in MOCK_CORPUS
}


def get_mock_article(url: str) -> MockArticle | None:
    """Return a built-in mock article matching the exact URL, if present."""
    return _CORPUS_BY_URL.get(url.strip())


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9_-]*", text.lower())
    return [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:48] or "research-topic"


@runtime_checkable
class SearchBackend(Protocol):
    """Protocol implemented by all web/mock search backends."""

    name: str

    async def search(self, query: str, max_results: int = 5) -> list[SearchResultItem]:
        """Execute a search query and return ranked SearchResultItem hits."""
        ...


def is_valid_http_url(url: str) -> bool:
    """Return True if URL uses http/https scheme and includes a network host."""
    parsed = urlparse(url.strip())
    return parsed.scheme.lower() in ("http", "https") and bool(parsed.netloc)


_is_valid_http_url = is_valid_http_url


class DuckDuckGoSearchBackend:
    """Live web search backend powered by ddgs."""

    name = "duckduckgo"

    def __init__(
        self,
        *,
        max_concurrency: int = 1,
        min_interval_s: float = 0.4,
        timeout_s: int = 12,
    ) -> None:
        self._sem = asyncio.Semaphore(max(1, max_concurrency))
        self.min_interval_s = max(0.0, min_interval_s)
        self.timeout_s = max(1, timeout_s)
        self._last_call_ts = 0.0

    @asynccontextmanager
    async def throttle(self) -> AsyncIterator[None]:
        """Serialize live DDG calls and enforce pacing outside per-call timeouts."""
        if _DDG_THROTTLED.get():
            yield
            return
        async with self._sem:
            if self._last_call_ts > 0.0 and self.min_interval_s > 0.0:
                elapsed = time.monotonic() - self._last_call_ts
                if elapsed < self.min_interval_s:
                    await asyncio.sleep(self.min_interval_s - elapsed)
            token = _DDG_THROTTLED.set(True)
            try:
                yield
            finally:
                self._last_call_ts = time.monotonic()
                _DDG_THROTTLED.reset(token)

    def _search_sync(self, query: str, max_results: int) -> list[dict[str, object]]:
        from ddgs import DDGS

        raw = DDGS(timeout=self.timeout_s).text(query, max_results=max_results)
        return list(raw or [])

    async def search(self, query: str, max_results: int = 5) -> list[SearchResultItem]:
        """Run DuckDuckGo text search in a worker thread and map results."""
        if max_results <= 0:
            return []
        async with self.throttle():
            raw_items = await asyncio.to_thread(self._search_sync, query, max_results)
        results: list[SearchResultItem] = []
        for item in raw_items:
            url = str(
                item.get("href") or item.get("link") or item.get("url") or ""
            ).strip()
            if not url or not is_valid_http_url(url):
                continue
            title = str(item.get("title") or url).strip()
            snippet = str(item.get("body") or item.get("snippet") or "").strip()
            results.append(
                SearchResultItem(
                    title=title,
                    url=url,
                    snippet=snippet,
                    rank=len(results) + 1,
                )
            )
            if len(results) >= max_results:
                break
        return results


class MockSearchBackend:
    """Deterministic offline search backend with technical corpus and synthetic fallback."""

    name = "mock_search"

    async def search(self, query: str, max_results: int = 5) -> list[SearchResultItem]:
        """Return matching corpus articles plus synthetic results for unseen queries."""
        if max_results <= 0:
            return []

        query_clean = query.strip()
        query_lower = query_clean.lower()
        tokens = _tokenize(query_clean)

        scored: list[tuple[int, MockArticle]] = []
        for article in MOCK_CORPUS:
            score = 0
            haystack_title = article.title.lower()
            haystack_snippet = article.snippet.lower()
            keyword_set = set(article.keywords)
            for tok in tokens:
                if tok in keyword_set:
                    score += 4
                if tok in haystack_title:
                    score += 3
                if tok in haystack_snippet:
                    score += 2
                if tok in article.content.lower():
                    score += 1
            if query_lower and query_lower in haystack_title:
                score += 6
            if score > 0:
                scored.append((score, article))

        scored.sort(key=lambda pair: (-pair[0], pair[1].url))

        results: list[SearchResultItem] = []
        seen_urls: set[str] = set()
        for _, article in scored[:max_results]:
            seen_urls.add(article.url)
            results.append(
                SearchResultItem(
                    title=article.title,
                    url=article.url,
                    snippet=article.snippet,
                    rank=len(results) + 1,
                )
            )

        slug = _slugify(query_clean)
        topic_label = query_clean or "general research"
        synthetic_templates = (
            (
                f"{topic_label}: Core Concepts, Architecture, and Overview",
                f"Comprehensive technical overview of {topic_label}, covering foundational design principles, key mechanisms, and practical usage patterns.",
            ),
            (
                f"{topic_label}: Empirical Benchmarks, Tradeoffs, and Best Practices",
                f"Analysis of {topic_label} performance characteristics, operational tradeoffs, common pitfalls, and recommended production configurations.",
            ),
            (
                f"{topic_label}: Implementation Guide and Failure Mode Mitigation",
                f"Detailed engineering guide to implementing {topic_label} reliably, including edge-case handling, testing strategies, and observability.",
            ),
        )

        synth_idx = 1
        while len(results) < max_results:
            template_idx = (synth_idx - 1) % len(synthetic_templates)
            title_tmpl, snippet_tmpl = synthetic_templates[template_idx]
            if synth_idx > len(synthetic_templates):
                title = f"{title_tmpl} (Part {synth_idx})"
            else:
                title = title_tmpl
            url = f"https://mock.research.local/articles/{slug}-{synth_idx}"
            synth_idx += 1
            if url in seen_urls:
                continue
            seen_urls.add(url)
            results.append(
                SearchResultItem(
                    title=title,
                    url=url,
                    snippet=snippet_tmpl,
                    rank=len(results) + 1,
                )
            )

        return results
