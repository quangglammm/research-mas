"""Tests for ToolPool, least-privilege ToolBelts, built-in tools, and agent tool scoping."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel, Field

from research_mas.agents.single_agent import SingleAgentArm
from research_mas.agents.subagent import SearchSubagent
from research_mas.config import AppConfig
from research_mas.control.controller import ControlLayer
from research_mas.llm.client import MockLLMClient
from research_mas.memory.checkpoint import CheckpointStore
from research_mas.memory.knowledge_store import KnowledgeStore
from research_mas.observability.tracer import TraceLogger
from research_mas.runner import ResearchSystem
from research_mas.schemas import AgentAction, KnowledgeEntry, RunState, SubagentBrief
from research_mas.tools.base import BaseTool, ToolContext, ToolResult
from research_mas.tools.builtins import (
    KnowledgeSearchTool,
    WebFetchTool,
    WebSearchTool,
)
from research_mas.tools.cache import DiskCache
from research_mas.tools.fetch import MockFetcher
from research_mas.tools.layer import ToolLayer
from research_mas.tools.registry import ToolAuthorizationError, ToolPool
from research_mas.tools.search import MockSearchBackend


class _DummyArgs(BaseModel):
    value: str = Field(min_length=1)


class _DummyTool(BaseTool):
    name = "dummy_tool"
    description = "Dummy read-only test tool."
    args_schema = _DummyArgs
    risk_level = "read_only"

    async def execute(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        parsed = _DummyArgs.model_validate(args)
        return ToolResult(
            tool_name=self.name,
            data=parsed.value,
            observation=f"[dummy] {parsed.value}",
        )


def test_tool_pool_registration_and_binding(
    tmp_path: Path,
    control_layer: ControlLayer,
    trace_logger: TraceLogger,
) -> None:
    """ToolPool registers tools, rejects duplicates/unknowns, and binds scoped ToolBelts."""
    layer = ToolLayer(
        MockSearchBackend(),
        MockFetcher(),
        DiskCache(tmp_path / "cache.db"),
        control_layer,
        trace_logger,
    )
    pool = ToolPool([WebSearchTool(layer), WebFetchTool(layer), _DummyTool()])

    assert pool.names() == ["web_search", "web_fetch", "dummy_tool"]
    with pytest.raises(ValueError, match="already registered"):
        pool.register(_DummyTool())

    with pytest.raises(KeyError, match="Unknown tool"):
        pool.get("missing_tool")

    with pytest.raises(KeyError, match="unknown tools"):
        pool.bind("worker", ["web_search", "nonexistent"])

    belt = pool.bind("worker", ["web_search"], tracer=trace_logger)
    assert belt.allowed_names() == ["web_search"]
    assert belt.has_tool("web_search") is True
    assert belt.has_tool("web_fetch") is False
    assert "web_search" in belt.prompt_descriptions()
    assert "dummy_tool" not in belt.prompt_descriptions()


async def test_tool_belt_blocks_unauthorized_tool_and_logs_trace(
    control_layer: ControlLayer,
    trace_logger: TraceLogger,
) -> None:
    """Calling a tool outside the bound ToolBelt raises ToolAuthorizationError and logs blocked trace."""
    pool = ToolPool([_DummyTool()])
    empty_belt = pool.bind("classifier", [], control=control_layer, tracer=trace_logger)

    with pytest.raises(ToolAuthorizationError, match="not authorized"):
        await empty_belt.call(
            "dummy_tool",
            {"value": "hello"},
            ctx=ToolContext(agent_id="classifier_1"),
        )

    assert len(trace_logger.events) == 1
    evt = trace_logger.events[0]
    assert evt.status == "blocked"
    assert evt.error_type == "ToolAuthorizationError"
    assert evt.step_name == "dummy_tool"


def test_tool_belt_subset_clamps_permissions(trace_logger: TraceLogger) -> None:
    """ToolBelt.subset() intersects allowed tools and cannot escalate privileges."""
    t1 = _DummyTool()

    class _SecondTool(_DummyTool):
        name = "second_tool"

    pool = ToolPool([t1, _SecondTool()])
    worker_belt = pool.bind("search_subagent", ["dummy_tool"], tracer=trace_logger)
    clamped = worker_belt.subset(["dummy_tool", "second_tool"])
    assert clamped.allowed_names() == ["dummy_tool"]


async def test_search_subagent_and_single_agent_execute_knowledge_search_and_handle_denied_tool(
    tmp_path: Path,
    temp_app_config: AppConfig,
    control_layer: ControlLayer,
    trace_logger: TraceLogger,
) -> None:
    """Agents execute assigned tools via ToolBelt and gracefully observe denied tool calls."""
    ks = KnowledgeStore(temp_app_config.storage.knowledge_db_path)
    await ks.initialize()
    await ks.add_entries(
        [
            KnowledgeEntry(
                run_id="r_prev",
                query="sqlite fts5",
                claim="SQLite FTS5 supports BM25 ranking natively.",
                evidence="Verified documentation.",
                source_url="https://sqlite.org/fts5.html",
                source_title="SQLite FTS5",
                confidence=0.9,
            )
        ]
    )

    layer = ToolLayer(
        MockSearchBackend(),
        MockFetcher(),
        DiskCache(tmp_path / "cache.db"),
        control_layer,
        trace_logger,
    )
    pool = ToolPool(
        [
            WebSearchTool(layer),
            WebFetchTool(layer),
            KnowledgeSearchTool(ks, control_layer),
        ]
    )

    # Subagent allowed only knowledge_search tries web_fetch (denied) -> knowledge_search -> finish
    sub_belt = pool.bind(
        "search_subagent",
        ["knowledge_search"],
        control=control_layer,
        tracer=trace_logger,
    )
    sub_llm = MockLLMClient(
        responses={
            "worker": [
                AgentAction(
                    thought="Try unauthorized web_fetch",
                    action="fetch",
                    url="https://sqlite.org/fts5.html",
                ),
                AgentAction(
                    thought="Use assigned knowledge_search tool",
                    action="tool",
                    tool_name="knowledge_search",
                    tool_args={"query": "sqlite fts5", "limit": 3},
                ),
                AgentAction(
                    thought="Finish with recalled source",
                    action="finish",
                    summary="Found BM25 fact in knowledge store.",
                    claims=[],
                ),
            ]
        }
    )
    subagent = SearchSubagent(sub_llm, layer, control_layer, tool_belt=sub_belt)
    brief = SubagentBrief(
        brief_id="brief_ks_1",
        objective="Check FTS5 BM25",
        allowed_tools=["knowledge_search", "web_fetch"],  # clamped to knowledge_search
    )
    findings = await subagent.run(brief)
    assert findings.status == "ok"
    assert len(findings.sources) == 1
    assert findings.sources[0].url == "https://sqlite.org/fts5.html"
    assert any(
        e.status == "blocked" and e.step_name == "web_fetch"
        for e in trace_logger.events
    )

    # SingleAgentArm using custom ToolPool via ResearchSystem
    custom_pool = ToolPool([_DummyTool()])
    cfg = temp_app_config.model_copy(deep=True)
    cfg.tools.agent_tool_policies["single_agent"] = [
        "web_search",
        "web_fetch",
        "dummy_tool",
    ]
    single_llm = MockLLMClient(
        responses={
            "worker": [
                AgentAction(
                    thought="Call custom dummy tool",
                    action="tool",
                    tool_name="dummy_tool",
                    tool_args={"value": "ping"},
                ),
                AgentAction(
                    thought="Search web",
                    action="search",
                    query="SQLite FTS5",
                ),
                AgentAction(
                    thought="Finish",
                    action="finish",
                    summary="Combined custom dummy tool and search.",
                ),
            ]
        }
    )
    system = ResearchSystem(
        cfg,
        llm=single_llm,
        search_backend=MockSearchBackend(),
        fetch_backend=MockFetcher(),
        tool_pool=custom_pool,
    )
    report = await system.run("SQLite FTS5", mode_override="single")
    assert report.status == "completed"
    assert len(report.sources) > 0

    # Direct SingleAgentArm test with KnowledgeSearchTool
    single_belt = pool.bind(
        "single_agent",
        ["knowledge_search"],
        control=control_layer,
        tracer=trace_logger,
    )
    direct_llm = MockLLMClient(
        responses={
            "worker": [
                AgentAction(
                    thought="Recall from knowledge store",
                    action="tool",
                    tool_name="knowledge_search",
                    tool_args={"query": "BM25"},
                ),
                AgentAction(thought="Done", action="finish", summary="Done."),
            ]
        }
    )
    arm = SingleAgentArm(
        direct_llm,
        layer,
        control_layer,
        CheckpointStore(tmp_path / "cp"),
        tool_belt=single_belt,
    )
    res = await arm.run(RunState(run_id="r_single_ks", query="BM25"))
    assert res[0].status == "ok"
    assert len(res[0].sources) == 1
