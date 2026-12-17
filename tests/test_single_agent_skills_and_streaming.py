"""Tests for standalone SingleAgentArm (tools + skills, zero delegation), RunEventBus, and AsyncQueueReviewHandler."""

from __future__ import annotations

import asyncio
from pathlib import Path

from research_mas.config import AppConfig
from research_mas.hitl import AsyncQueueReviewHandler
from research_mas.llm.client import MockLLMClient
from research_mas.observability import RunEventBus, TraceLogger
from research_mas.runner import ResearchSystem
from research_mas.schemas import (
    AgentAction,
    ExtractedClaim,
    InterruptRequest,
    InterruptResponse,
    TraceEvent,
)
from research_mas.skills import SkillRegistry
from research_mas.tools.fetch import MockFetcher
from research_mas.tools.search import MockSearchBackend


def test_skill_registry_loads_builtin_and_custom_skills(tmp_path: Path) -> None:
    """SkillRegistry loads built-in SKILL.md definitions and optional custom skill directories."""
    custom_dir = tmp_path / "custom_skills" / "domain_audit"
    custom_dir.mkdir(parents=True)
    (custom_dir / "SKILL.md").write_text(
        "---\n"
        "name: domain_audit\n"
        "description: Audit domain-specific compliance constraints.\n"
        "tags: [audit, compliance]\n"
        "---\n\n"
        "# Domain Audit\n\nCheck regulatory constraints first.\n",
        encoding="utf-8",
    )

    registry = SkillRegistry(extra_dirs=[tmp_path / "custom_skills"])
    names = registry.names()
    for builtin in (
        "deep_research",
        "comparative_analysis",
        "citation_grounding",
        "fact_checking",
    ):
        assert builtin in names
    assert "domain_audit" in names

    spec = registry.get("domain_audit")
    assert spec.tags == ["audit", "compliance"]
    assert "regulatory constraints" in spec.instructions
    assert "domain_audit" in registry.catalog_prompt()


async def test_single_agent_is_standalone_zero_delegation_and_uses_tools_and_skills(
    temp_app_config: AppConfig,
) -> None:
    """SingleAgentArm executes end-to-end with 0 synthesizer/citation LLM calls and uses skills/tools."""
    cfg = temp_app_config.model_copy(deep=True)
    cfg.control.max_single_agent_steps = 10

    llm = MockLLMClient()
    bus = RunEventBus("run_single_standalone")
    system = ResearchSystem(
        cfg,
        llm=llm,
        search_backend=MockSearchBackend(),
        fetch_backend=MockFetcher(),
        event_bus=bus,
    )

    report = await system.run(
        "How does SQLite FTS5 implement BM25 ranking?",
        mode_override="single",
        run_id="run_single_standalone",
    )

    assert report.status == "completed"
    assert report.mode == "single"
    assert "## References" in report.markdown
    assert len(report.citations) > 0
    assert report.citation_coverage > 0.0

    # Zero delegation to AnswerSynthesizer or CitationAgent LLMs
    roles_called = [call["role"] for call in llm.calls]
    assert "synthesizer" not in roles_called
    assert "citation" not in roles_called
    assert "orchestrator" not in roles_called
    assert all(r == "worker" for r in roles_called)

    # Skills and planning tools were exercised and persisted in RunState
    state = system.checkpoints.load("run_single_standalone")
    assert "deep_research" in state.loaded_skills
    assert len(state.agent_plan) >= 1

    # EventBus captured tool, trace, and lifecycle events
    history = bus.history()
    assert any(e.event_type == "skill_loaded" for e in history)
    assert any(e.event_type == "plan_updated" for e in history)
    assert any(e.component == "tool" and e.step_name == "verify_citations" for e in history)


async def test_single_agent_scratchpad_and_inspect_source_tools(
    temp_app_config: AppConfig,
) -> None:
    """SingleAgentArm executes scratchpad and inspect_source via ToolBelt and verifies citations."""
    cfg = temp_app_config.model_copy(deep=True)
    cfg.control.max_single_agent_steps = 8

    llm = MockLLMClient(
        responses={
            "worker": [
                AgentAction(
                    thought="Search FTS5",
                    action="search",
                    query="SQLite FTS5 BM25",
                ),
                AgentAction(
                    thought="Fetch primary URL",
                    action="fetch",
                    url="https://mock.research.local/sqlite-fts5-patterns",
                ),
                AgentAction(
                    thought="Inspect fetched source S1",
                    action="tool",
                    tool_name="inspect_source",
                    tool_args={"source_id": "S1", "query": "BM25", "max_chars": 600},
                ),
                AgentAction(
                    thought="Save structured note in scratchpad",
                    action="tool",
                    tool_name="scratchpad",
                    tool_args={
                        "action": "write",
                        "key": "bm25_notes",
                        "content": "FTS5 bm25() returns negative scores [S1].",
                    },
                ),
                AgentAction(
                    thought="Verify citations deterministically",
                    action="tool",
                    tool_name="verify_citations",
                    tool_args={
                        "draft_markdown": "SQLite FTS5 uses negative BM25 scores [S1].",
                        "used_source_ids": ["S1"],
                        "claims": [
                            {
                                "claim": "SQLite FTS5 uses negative BM25 scores.",
                                "source_ids": ["S1"],
                                "status": "supported",
                            }
                        ],
                    },
                ),
                AgentAction(
                    thought="Finish directly",
                    action="finish",
                    title="SQLite FTS5 BM25 Analysis",
                    answer_markdown="SQLite FTS5 uses negative BM25 scores for sorting [S1].",
                    used_source_ids=["S1"],
                    summary="Verified FTS5 BM25 behavior.",
                    claims=[
                        ExtractedClaim(
                            claim="SQLite FTS5 uses negative BM25 scores.",
                            evidence="Observed in S1.",
                            source_urls=["https://mock.research.local/sqlite-fts5-patterns"],
                            confidence=0.92,
                        )
                    ],
                ),
            ]
        }
    )

    system = ResearchSystem(
        cfg,
        llm=llm,
        search_backend=MockSearchBackend(),
        fetch_backend=MockFetcher(),
    )
    report = await system.run(
        "SQLite FTS5 BM25",
        mode_override="single",
        run_id="run_single_tools",
    )
    assert report.status == "completed"
    assert report.title == "SQLite FTS5 BM25 Analysis"
    assert "SQLite FTS5 uses negative BM25 scores for sorting [1]." in report.markdown
    assert report.citation_coverage == 1.0

    state = system.checkpoints.load("run_single_tools")
    assert state.scratchpad["bm25_notes"] == "FTS5 bm25() returns negative scores [S1]."
    assert [call["role"] for call in llm.calls] == ["worker"] * 6


async def test_event_bus_replay_and_live_streaming(tmp_path: Path) -> None:
    """RunEventBus replays prior events and streams live events until close()."""
    bus = RunEventBus("run_stream_01")
    logger = TraceLogger("run_stream_01", tmp_path / "traces")
    from research_mas.observability import EventBusSink

    logger.add_sink(EventBusSink(bus))

    logger.emit_lifecycle("run_started", component="runner", step_name="start")

    received: list[TraceEvent] = []

    async def _consumer() -> None:
        async for evt in bus.subscribe(replay=True):
            received.append(evt)

    task = asyncio.create_task(_consumer())
    await asyncio.sleep(0.02)

    logger.log(
        TraceEvent(
            run_id="run_stream_01",
            component="tool",
            step_name="web_search",
            cache_hit=False,
            latency_ms=10.0,
        )
    )
    logger.emit_lifecycle("run_finished", component="runner", step_name="completed")
    bus.close()
    await task

    assert [e.step_name for e in received] == ["start", "web_search", "completed"]
    # Lifecycle events must NOT be counted as LLM or tool calls in TraceSummary
    summary = logger.summarize()
    assert summary.total_events == 3
    assert summary.total_llm_calls == 0
    assert summary.total_tool_calls == 1


async def test_async_queue_review_handler_resolves_and_emits_events(
    temp_app_config: AppConfig,
) -> None:
    """AsyncQueueReviewHandler suspends run until resolved asynchronously and resumes in place."""
    cfg = temp_app_config.model_copy(deep=True)
    cfg.control.max_rounds = 1
    cfg.hitl.enabled = True
    cfg.hitl.mode = "interactive"
    cfg.hitl.gates = ["plan_approval"]

    bus = RunEventBus("run_async_hitl")
    handler = AsyncQueueReviewHandler(event_bus=bus)

    system = ResearchSystem(
        cfg,
        llm=MockLLMClient(),
        search_backend=MockSearchBackend(),
        fetch_backend=MockFetcher(),
        hitl_handler=handler,
        event_bus=bus,
    )

    run_task = asyncio.create_task(
        system.run(
            "Analyze multi-agent failure modes",
            mode_override="agentic",
            run_id="run_async_hitl",
        )
    )

    # Wait for pending HITL request to appear
    for _ in range(50):
        if handler.pending_requests():
            break
        await asyncio.sleep(0.01)

    pending = handler.pending_requests()
    assert len(pending) == 1
    req: InterruptRequest = pending[0]
    assert req.gate == "plan_approval"

    ok = handler.resolve(
        req.interrupt_id,
        InterruptResponse(
            interrupt_id=req.interrupt_id,
            decision="approve",
            feedback="Approved from async UI test",
        ),
    )
    assert ok is True

    report = await run_task
    assert report.status == "completed"
    events = bus.history()
    assert any(e.event_type == "hitl_requested" for e in events)
    assert any(e.event_type == "hitl_resolved" for e in events)
    state = system.checkpoints.load("run_async_hitl")
    assert "Approved from async UI test" in state.human_feedback
