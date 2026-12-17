"""Long-lived application services container for ResearchSystem."""

from __future__ import annotations

from dataclasses import dataclass

from research_mas.config import AppConfig
from research_mas.hitl.manager import HumanReviewHandler
from research_mas.llm.client import LangChainOpenAIClient, LLMClient, MockLLMClient
from research_mas.memory.checkpoint import CheckpointStore
from research_mas.memory.knowledge_store import KnowledgeStore
from research_mas.middleware import (
    GuardrailViolationError,
    MiddlewarePipeline,
    SSRFAndDomainGuardMiddleware,
)
from research_mas.skills.registry import SkillRegistry
from research_mas.tools.builtins import (
    KnowledgeSearchTool,
    WebFetchTool,
    WebSearchTool,
)
from research_mas.tools.cache import DiskCache
from research_mas.tools.fetch import FetchBackend, HttpTrafilaturaFetcher, MockFetcher
from research_mas.tools.registry import ToolPool
from research_mas.tools.search import (
    DuckDuckGoSearchBackend,
    MockSearchBackend,
    SearchBackend,
)


def _build_default_fetch_backend(config: AppConfig) -> FetchBackend:
    if config.use_mock:
        return MockFetcher()

    url_validator = None
    if config.guardrails.enabled and config.guardrails.enable_ssrf_guard:
        ssrf_guard = SSRFAndDomainGuardMiddleware(
            blocked_domains=config.guardrails.blocked_domains,
            allow_mock_local=config.use_mock,
        )

        async def _validate_redirect_url(target_url: str) -> None:
            reason = await ssrf_guard.validate_url(target_url)
            if reason is not None:
                raise GuardrailViolationError(
                    reason,
                    rule="ssrf_or_blocked_domain",
                    stage="http_redirect",
                )

        url_validator = _validate_redirect_url

    return HttpTrafilaturaFetcher(
        timeout_s=min(12.0, config.control.tool_timeout_s),
        url_validator=url_validator,
    )


def _build_base_tool_pool(
    config: AppConfig,
    search_backend: SearchBackend,
    fetch_backend: FetchBackend,
    knowledge_store: KnowledgeStore,
    custom_pool: ToolPool | None,
) -> ToolPool:
    pool = ToolPool()
    if custom_pool is not None:
        for custom_tool in custom_pool.list_tools():
            pool.register(custom_tool)
    for builtin_tool in (
        WebSearchTool(search_backend),
        WebFetchTool(
            fetch_backend,
            max_chars=config.storage.fetch_max_chars,
        ),
        KnowledgeSearchTool(knowledge_store),
    ):
        if not pool.has(builtin_tool.name):
            pool.register(builtin_tool)
    return pool


@dataclass
class AppServices:
    """Long-lived infrastructure shared across runs."""

    config: AppConfig
    llm: LLMClient
    search_backend: SearchBackend
    fetch_backend: FetchBackend
    cache: DiskCache
    checkpoints: CheckpointStore
    knowledge_store: KnowledgeStore
    base_tool_pool: ToolPool
    skill_registry: SkillRegistry
    middleware: MiddlewarePipeline | None = None
    hitl_handler: HumanReviewHandler | None = None

    @classmethod
    def from_config(
        cls,
        config: AppConfig | None = None,
        *,
        llm: LLMClient | None = None,
        search_backend: SearchBackend | None = None,
        fetch_backend: FetchBackend | None = None,
        tool_pool: ToolPool | None = None,
        middleware: MiddlewarePipeline | None = None,
        hitl_handler: HumanReviewHandler | None = None,
        skill_registry: SkillRegistry | None = None,
    ) -> "AppServices":
        """Construct AppServices with defaults derived from AppConfig."""
        cfg = config or AppConfig.from_env()
        cfg.storage.ensure_dirs()

        resolved_llm: LLMClient = llm or (
            MockLLMClient()
            if cfg.use_mock
            else LangChainOpenAIClient(
                cfg.models,
                timeout_s=cfg.control.llm_timeout_s,
            )
        )
        resolved_search: SearchBackend = search_backend or (
            MockSearchBackend() if cfg.use_mock else DuckDuckGoSearchBackend()
        )
        resolved_fetch: FetchBackend = (
            fetch_backend
            if fetch_backend is not None
            else _build_default_fetch_backend(cfg)
        )
        cache = DiskCache(
            cfg.storage.cache_db_path,
            default_ttl_s=cfg.storage.cache_ttl_seconds,
        )
        checkpoints = CheckpointStore(cfg.storage.checkpoints_dir)
        knowledge_store = KnowledgeStore(cfg.storage.knowledge_db_path)
        base_pool = _build_base_tool_pool(
            cfg,
            resolved_search,
            resolved_fetch,
            knowledge_store,
            tool_pool,
        )
        extra_dirs = (
            [cfg.storage.skills_dir] if cfg.storage.skills_dir is not None else None
        )
        skills = skill_registry or SkillRegistry(extra_dirs=extra_dirs)

        return cls(
            config=cfg,
            llm=resolved_llm,
            search_backend=resolved_search,
            fetch_backend=resolved_fetch,
            cache=cache,
            checkpoints=checkpoints,
            knowledge_store=knowledge_store,
            base_tool_pool=base_pool,
            skill_registry=skills,
            middleware=middleware,
            hitl_handler=hitl_handler,
        )
