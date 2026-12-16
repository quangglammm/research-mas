"""Unit and integration tests for LLM client, routing, execution arms, control, and citations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from research_mas.agents.citation import CitationAgent
from research_mas.agents.classifier import QueryClassifier
from research_mas.config import AppConfig, ModelEndpointConfig, ModelsConfig
from research_mas.control.controller import ControlLayer
from research_mas.control.kill_switch import clear_kill_file, write_kill_file
from research_mas.llm.client import (
    LangChainOpenAIClient,
    LLMMessage,
    LLMParseError,
    MockLLMClient,
    extract_json_payload,
)
from research_mas.llm.prompts import (
    build_citation_messages,
    build_synthesis_messages,
    select_top_sources,
)
from research_mas.observability.tracer import TraceLogger
from research_mas.runner import ResearchSystem
from research_mas.schemas import (
    AnswerDraft,
    CitationAgentOutput,
    ClaimVerification,
    ClassificationResult,
    ResearchRequest,
    SearchResultItem,
    SourceDocument,
)
from research_mas.tools.fetch import MockFetcher
from research_mas.tools.search import MockSearchBackend


def test_extract_json_payload_strips_think_and_extracts_fences() -> None:
    """Verify think blocks are stripped and fenced or embedded JSON is extracted."""
    raw_fenced = '<think>Analyzing {not: json} internal reasoning</think>\n```json\n{"a": 1, "b": "ok"}\n```'
    assert extract_json_payload(raw_fenced) == '{"a": 1, "b": "ok"}'

    raw_prose = (
        'Here is the structured payload:\n```\n{"nested": {"x": [1, 2]}}\n```\nDone.'
    )
    assert extract_json_payload(raw_prose) == '{"nested": {"x": [1, 2]}}'

    assert extract_json_payload("<think>unclosed reasoning block") == ""


async def test_langchain_client_repair_retry_and_token_accumulation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify repair retries recover from invalid JSON/schema and accumulate token usage."""
    models = ModelsConfig(
        cheap=ModelEndpointConfig(
            input_cost_per_1m=1.0,
            output_cost_per_1m=2.0,
            structured_output_mode="json_prompt",
        )
    )
    client = LangChainOpenAIClient(models)

    responses = [
        AIMessage(
            content="<think>drafting</think>not valid json",
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120,
            },
        ),
        AIMessage(
            content='{"complexity": "invalid_tier", "mode": "single", "reasoning": "bad", "estimated_subtasks": 1}',
            usage_metadata={
                "input_tokens": 150,
                "output_tokens": 30,
                "total_tokens": 180,
            },
        ),
        AIMessage(
            content=(
                "<think>fixed</think>\n```json\n"
                '{"complexity": "compare", "mode": "pipeline", "reasoning": "Comparison query", "estimated_subtasks": 3}'
                "\n```"
            ),
            usage_metadata={
                "input_tokens": 200,
                "output_tokens": 40,
                "total_tokens": 240,
            },
        ),
    ]
    call_count = 0

    async def fake_ainvoke(
        self: ChatOpenAI, messages: Any, *args: Any, **kwargs: Any
    ) -> AIMessage:
        nonlocal call_count
        msg = responses[call_count]
        call_count += 1
        return msg

    monkeypatch.setattr(ChatOpenAI, "ainvoke", fake_ainvoke)

    parsed, resp = await client.complete_structured(
        "cheap",
        [LLMMessage(role="user", content="Compare vLLM vs SGLang")],
        ClassificationResult,
        repair_retries=2,
    )

    assert call_count == 3
    assert parsed.complexity == "compare"
    assert parsed.mode == "pipeline"
    assert resp.usage.input_tokens == 450
    assert resp.usage.output_tokens == 90
    assert resp.usage.total_tokens == 540
    assert resp.usage.cost_usd == pytest.approx(0.00063)


async def test_langchain_client_raises_parse_error_when_retries_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify LLMParseError is raised when all repair retries fail."""
    models = ModelsConfig(
        cheap=ModelEndpointConfig(structured_output_mode="json_prompt")
    )
    client = LangChainOpenAIClient(models)
    call_count = 0

    async def fake_ainvoke(
        self: ChatOpenAI, messages: Any, *args: Any, **kwargs: Any
    ) -> AIMessage:
        nonlocal call_count
        call_count += 1
        return AIMessage(
            content="{malformed",
            usage_metadata={
                "input_tokens": 20,
                "output_tokens": 10,
                "total_tokens": 30,
            },
        )

    monkeypatch.setattr(ChatOpenAI, "ainvoke", fake_ainvoke)

    with pytest.raises(LLMParseError) as exc_info:
        await client.complete_structured(
            "cheap",
            [LLMMessage(role="user", content="Classify this")],
            ClassificationResult,
            repair_retries=1,
        )

    assert call_count == 2
    assert exc_info.value.raw_text == "{malformed"
    assert exc_info.value.last_error


async def test_query_classifier_routing_consistency_and_override(
    control_layer: ControlLayer,
    trace_logger: TraceLogger,
) -> None:
    """Verify routing tiers, complexity-mode enforcement, and mode_override behavior."""
    llm = MockLLMClient()
    classifier = QueryClassifier(llm, control_layer, trace_logger)

    simple_res = await classifier.classify(
        ResearchRequest(query="What is SQLite FTS5?")
    )
    assert simple_res.complexity == "simple"
    assert simple_res.mode == "single"

    compare_res = await classifier.classify(
        ResearchRequest(query="Compare vLLM vs SGLang")
    )
    assert compare_res.complexity == "compare"
    assert compare_res.mode == "pipeline"

    complex_res = await classifier.classify(
        ResearchRequest(query="Analyze failure modes in multi-agent systems")
    )
    assert complex_res.complexity == "complex"
    assert complex_res.mode == "agentic"

    mismatched_llm = MockLLMClient(
        responses={
            "cheap": [
                ClassificationResult(
                    complexity="complex",
                    mode="single",
                    reasoning="Inconsistent output from model.",
                    estimated_subtasks=2,
                )
            ]
        }
    )
    mismatched_classifier = QueryClassifier(mismatched_llm, control_layer, trace_logger)
    enforced = await mismatched_classifier.classify(
        ResearchRequest(query="Design a system")
    )
    assert enforced.complexity == "complex"
    assert enforced.mode == "agentic"
    assert enforced.source == "classifier"

    override_llm = MockLLMClient()
    override_classifier = QueryClassifier(override_llm, control_layer, trace_logger)
    overridden = await override_classifier.classify(
        ResearchRequest(query="Any query", mode_override="pipeline")
    )
    assert len(override_llm.calls) == 0
    assert overridden.mode == "pipeline"
    assert overridden.complexity == "compare"
    assert overridden.source == "override"
    last_event = trace_logger.events[-1]
    assert last_event.component == "classifier"
    assert last_event.step_name == "mode_override"
    assert last_event.status == "skipped"


async def test_single_arm_end_to_end(mock_system: ResearchSystem) -> None:
    """Verify single arm completes with ## References and non-zero sources."""
    report = await mock_system.run(
        "How does SQLite FTS5 implement BM25 ranking?",
        mode_override="single",
    )

    assert report.status == "completed"
    assert report.mode == "single"
    assert "## References" in report.markdown
    assert len(report.sources) > 0
    assert len(report.citations) > 0
    assert report.usage.total_tokens > 0


async def test_pipeline_arm_end_to_end_parallel_dedup(
    mock_system: ResearchSystem,
) -> None:
    """Verify pipeline arm fans out parallel subagents and merges deduplicated S1..SN sources."""
    report = await mock_system.run(
        "Compare vLLM PagedAttention vs SGLang RadixAttention",
        mode_override="pipeline",
    )

    assert report.status == "completed"
    assert report.mode == "pipeline"
    assert "## References" in report.markdown
    assert len(report.sources) > 0

    state = mock_system.checkpoints.load(report.run_id)
    assert len(state.rounds) == 1
    assert len(state.rounds[0].findings) >= 2
    assert state.subagents_spawned >= 2

    source_ids = [doc.source_id for doc in report.sources]
    assert source_ids == [f"S{i}" for i in range(1, len(report.sources) + 1)]
    urls = [doc.url for doc in report.sources]
    assert len(urls) == len(set(urls))


async def test_agentic_arm_multi_round_and_cross_run_recall(
    temp_app_config: AppConfig,
) -> None:
    """Verify multi-round agentic orchestration persists knowledge recalled by a later run."""
    system1 = ResearchSystem(
        temp_app_config,
        llm=MockLLMClient(),
        search_backend=MockSearchBackend(),
        fetch_backend=MockFetcher(),
    )
    report1 = await system1.run(
        "Analyze SQLite FTS5 BM25 ranking and failure modes",
        mode_override="agentic",
    )

    assert report1.status == "completed"
    assert report1.mode == "agentic"

    state1 = system1.checkpoints.load(report1.run_id)
    assert len(state1.rounds) == 2
    assert state1.rounds[0].assessment is not None
    assert state1.rounds[0].assessment.sufficient is False
    assert state1.rounds[1].assessment is not None
    assert state1.rounds[1].assessment.sufficient is True
    assert await system1.knowledge_store.count() > 0

    system2 = ResearchSystem(
        temp_app_config,
        llm=MockLLMClient(),
        search_backend=MockSearchBackend(),
        fetch_backend=MockFetcher(),
    )
    report2 = await system2.run(
        "Analyze SQLite FTS5 BM25 ranking tradeoffs",
        mode_override="agentic",
    )

    assert report2.status == "completed"
    state2 = system2.checkpoints.load(report2.run_id)
    assert len(state2.recalled_knowledge) > 0


async def test_budget_exhaustion_produces_partial_budget(
    temp_app_config: AppConfig,
) -> None:
    """Verify tight token budgets stop execution gracefully with partial_budget status."""
    tight_config = temp_app_config.model_copy(deep=True)
    tight_config.control.max_total_tokens = 200

    system = ResearchSystem(
        tight_config,
        llm=MockLLMClient(),
        search_backend=MockSearchBackend(),
        fetch_backend=MockFetcher(),
    )
    report = await system.run("What is SQLite FTS5?", mode_override="single")

    assert report.status == "partial_budget"
    assert report.error is not None
    assert "## References" in report.markdown


async def test_mid_run_kill_and_resume(temp_app_config: AppConfig) -> None:
    """Verify mid-run kill file halts run with checkpoint and resume completes it."""
    run_id = "run_kill_resume_01"
    kill_file = temp_app_config.storage.data_dir / f"KILL_{run_id}"

    class _KillOnFirstSearch(MockSearchBackend):
        def __init__(self, target_kill_file: Path) -> None:
            self._target_kill_file = target_kill_file
            self._killed_once = False

        async def search(
            self, query: str, max_results: int = 5
        ) -> list[SearchResultItem]:
            if not self._killed_once:
                self._killed_once = True
                write_kill_file(self._target_kill_file, "Mid-run kill requested")
            return await super().search(query, max_results=max_results)

    system = ResearchSystem(
        temp_app_config,
        llm=MockLLMClient(),
        search_backend=_KillOnFirstSearch(kill_file),
        fetch_backend=MockFetcher(),
    )
    killed_report = await system.run(
        "Analyze multi-agent failure modes",
        mode_override="agentic",
        run_id=run_id,
    )

    assert killed_report.status == "killed"
    killed_state = system.checkpoints.load(run_id)
    assert killed_state.stage == "killed"

    assert clear_kill_file(kill_file) is True
    resumed_report = await system.resume(run_id)

    assert resumed_report.status == "completed"
    assert "## References" in resumed_report.markdown
    resumed_state = system.checkpoints.load(run_id)
    assert resumed_state.stage == "completed"


async def test_citation_agent_strips_hallucinations_and_computes_coverage(
    control_layer: ControlLayer,
) -> None:
    """Verify CitationAgent strips unknown source IDs, flags unsupported claims, and formats references."""
    sources = {
        "S1": SourceDocument(
            source_id="S1",
            url="https://example.com/1",
            title="Source One",
            snippet="First verified snippet.",
        ),
        "S2": SourceDocument(
            source_id="S2",
            url="https://example.com/2",
            title="Source Two",
            snippet="Second verified snippet.",
        ),
    }
    draft = AnswerDraft(
        title="Citation Verification Test",
        executive_summary="Executive summary.",
        draft_markdown="Claim A. Claim B. Claim C.",
        key_claims=["Claim A", "Claim B", "Claim C"],
    )

    llm = MockLLMClient(
        responses={
            "citation": [
                CitationAgentOutput(
                    cited_markdown=(
                        "Claim A [1]. Claim B [2]. Claim C [3].\n\n"
                        "## References\n\n"
                        "[2] Fake Hallucinated Source"
                    ),
                    used_source_ids=["S1", "S999", "S2"],
                    claim_checks=[
                        ClaimVerification(
                            claim="Claim A",
                            citation_numbers=[1],
                            status="supported",
                            note="Grounded in S1.",
                        ),
                        ClaimVerification(
                            claim="Claim B",
                            citation_numbers=[2],
                            status="supported",
                            note="",
                        ),
                        ClaimVerification(
                            claim="Claim C",
                            citation_numbers=[3],
                            status="supported",
                            note="Grounded in S2.",
                        ),
                    ],
                )
            ]
        }
    )
    agent = CitationAgent(llm, control_layer)
    report = await agent.cite("run_cit_01", "test query", "single", draft, sources)

    assert [c.source_id for c in report.citations] == ["S1", "S2"]
    assert [c.citation_number for c in report.citations] == [1, 2]
    assert report.claim_checks[0].status == "supported"
    assert report.claim_checks[0].citation_numbers == [1]
    assert report.claim_checks[1].status == "unsupported"
    assert report.claim_checks[1].citation_numbers == []
    assert report.claim_checks[2].status == "supported"
    assert report.claim_checks[2].citation_numbers == [2]
    assert report.citation_coverage == pytest.approx(2 / 3, abs=1e-4)
    assert "Claim B" in report.unsupported_claims
    assert any("S999" in entry for entry in report.unsupported_claims)
    assert "[unverified]" in report.markdown
    assert "Fake Hallucinated Source" not in report.markdown
    expected_refs = (
        "## References\n\n"
        "[1] [Source One](https://example.com/1) (S1)\n"
        "[2] [Source Two](https://example.com/2) (S2)"
    )
    assert expected_refs in report.markdown


def test_models_config_defaults_higher_max_tokens_for_synthesis_and_citation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Synthesizer and citation tiers default to 6144 max_tokens with env override support."""
    models = ModelsConfig()
    assert models.synthesizer.max_tokens == 6144
    assert models.citation.max_tokens == 6144
    assert models.worker.max_tokens == 2048

    monkeypatch.delenv("RESEARCH_MAS_SYNTHESIZER_MAX_TOKENS", raising=False)
    monkeypatch.delenv("RESEARCH_MAS_CITATION_MAX_TOKENS", raising=False)
    monkeypatch.delenv("RESEARCH_MAS_WORKER_MAX_TOKENS", raising=False)
    env_cfg = AppConfig.from_env(use_mock=True)
    assert env_cfg.models.synthesizer.max_tokens == 6144
    assert env_cfg.models.citation.max_tokens == 6144
    assert env_cfg.models.worker.max_tokens == 2048

    monkeypatch.setenv("RESEARCH_MAS_SYNTHESIZER_MAX_TOKENS", "8192")
    override_cfg = AppConfig.from_env(use_mock=True)
    assert override_cfg.models.synthesizer.max_tokens == 8192


def test_select_top_sources_and_prompt_source_capping() -> None:
    """select_top_sources caps sources, prioritizes claimed/fetched/cited docs, and limits per domain."""
    sources: dict[str, SourceDocument] = {}
    for idx in range(1, 36):
        sid = f"S{idx}"
        domain = "same.example.com" if idx <= 10 else f"host{idx}.example.com"
        sources[sid] = SourceDocument(
            source_id=sid,
            url=f"https://{domain}/page-{idx}",
            title=f"Title {idx}",
            snippet=f"Snippet {idx}",
            extracted_text="Full extracted body" if idx == 20 else "",
        )

    capped = select_top_sources(
        sources,
        max_sources=12,
        preferred_urls={"https://host30.example.com/page-30"},
        preferred_source_ids={"S25"},
        max_per_domain=3,
    )
    assert len(capped) == 12
    assert "S25" in capped
    assert "S30" in capped
    assert "S20" in capped
    same_domain_count = sum(
        1 for doc in capped.values() if "same.example.com" in doc.url
    )
    assert same_domain_count <= 3

    synth_msgs = build_synthesis_messages(
        "Test synthesis capping",
        "pipeline",
        [],
        sources,
    )
    assert len([s for s in sources if f"[{s}]" in synth_msgs[1].content]) == 24

    draft = AnswerDraft(
        title="Draft",
        executive_summary="Summary",
        draft_markdown="Anchored on S33 and S34.",
        key_claims=["Claim 1"],
    )
    cit_msgs = build_citation_messages("Test citation capping", draft, sources)
    assert "[S33]" in cit_msgs[1].content
    assert "[S34]" in cit_msgs[1].content
    assert len([s for s in sources if f"[{s}]" in cit_msgs[1].content]) == 24


async def test_citation_agent_canonical_source_ids_and_code_fences(
    control_layer: ControlLayer,
) -> None:
    """Verify canonical [S#] / [S1, S4] citations, auto-registration, and code fence safety."""
    sources = {
        f"S{idx}": SourceDocument(
            source_id=f"S{idx}",
            url=f"https://example.com/{idx}",
            title=f"Source {idx}",
            snippet=f"Snippet {idx}.",
        )
        for idx in range(1, 5)
    }
    draft = AnswerDraft(
        title="Canonical Citation Test",
        executive_summary="Summary.",
        draft_markdown="Claim A. Claim B.",
        key_claims=["Claim A", "Claim B", "Claim C"],
    )
    llm = MockLLMClient(
        responses={
            "citation": [
                CitationAgentOutput(
                    cited_markdown=(
                        "Claim A [S1, S4]. Claim B [S3]. Bad [S999].\n\n"
                        "```python\n"
                        "items = [1, 2, 3]\n"
                        "val = items[0]\n"
                        "other = arr[99]\n"
                        "```\n"
                    ),
                    used_source_ids=["S1", "S4"],
                    claim_checks=[
                        ClaimVerification(
                            claim="Claim A",
                            source_ids=["S1", "S4"],
                            status="supported",
                            note="Verified in S1 and S4.",
                        ),
                        ClaimVerification(
                            claim="Claim B",
                            source_ids=["S3"],
                            status="supported",
                            note="Verified in S3.",
                        ),
                        ClaimVerification(
                            claim="Claim C",
                            source_ids=["S999"],
                            status="supported",
                            note="",
                        ),
                    ],
                )
            ]
        }
    )
    agent = CitationAgent(llm, control_layer)
    report = await agent.cite("run_cit_sid", "test query", "single", draft, sources)

    assert [c.source_id for c in report.citations] == ["S1", "S4", "S3"]
    assert [c.citation_number for c in report.citations] == [1, 2, 3]
    assert "Claim A [1][2]. Claim B [3]. Bad [unverified]." in report.markdown
    assert "val = items[0]" in report.markdown
    assert "other = arr[99]" in report.markdown

    assert report.claim_checks[0].status == "supported"
    assert report.claim_checks[0].citation_numbers == [1, 2]
    assert report.claim_checks[0].source_ids == ["S1", "S4"]
    assert report.claim_checks[1].status == "supported"
    assert report.claim_checks[1].citation_numbers == [3]
    assert report.claim_checks[1].source_ids == ["S3"]
    assert report.claim_checks[2].status == "unsupported"
    assert report.claim_checks[2].citation_numbers == []
    assert report.claim_checks[2].source_ids == []
    assert report.citation_coverage == pytest.approx(2 / 3, abs=1e-4)
    assert "Claim C" in report.unsupported_claims
    assert any("S999" in u for u in report.unsupported_claims)


async def test_citation_agent_recovers_source_id_numeric_markers(
    control_layer: ControlLayer,
) -> None:
    """Verify legacy numeric markers matching S<N> IDs remap cleanly without false unsupported flags."""
    sources = {
        f"S{idx}": SourceDocument(
            source_id=f"S{idx}",
            url=f"https://example.com/{idx}",
            title=f"Source {idx}",
            snippet=f"Snippet {idx}.",
        )
        for idx in (1, 13, 54)
    }
    draft = AnswerDraft(
        title="Numeric S-ID Recovery",
        executive_summary="Summary.",
        draft_markdown="Facts.",
        key_claims=["Claim 1", "Claim 13", "Claim 54"],
    )
    llm = MockLLMClient(
        responses={
            "citation": [
                CitationAgentOutput(
                    cited_markdown="One [1]. Thirteen [13]. Fifty-four [54].",
                    used_source_ids=["S1", "S13", "S54"],
                    claim_checks=[
                        ClaimVerification(
                            claim="Claim 1",
                            citation_numbers=[1],
                            status="supported",
                            note="S1.",
                        ),
                        ClaimVerification(
                            claim="Claim 13",
                            citation_numbers=[13],
                            status="supported",
                            note="S13.",
                        ),
                        ClaimVerification(
                            claim="Claim 54",
                            citation_numbers=[54],
                            status="supported",
                            note="S54.",
                        ),
                    ],
                )
            ]
        }
    )
    agent = CitationAgent(llm, control_layer)
    report = await agent.cite("run_cit_rec", "test query", "agentic", draft, sources)

    assert "One [1]. Thirteen [2]. Fifty-four [3]." in report.markdown
    assert report.citation_coverage == 1.0
    assert report.unsupported_claims == []
    assert [c.citation_numbers for c in report.claim_checks] == [[1], [2], [3]]
    assert [c.source_ids for c in report.claim_checks] == [["S1"], ["S13"], ["S54"]]


def test_build_citation_messages_honors_preferred_urls() -> None:
    """Verify build_citation_messages keeps preferred_urls even with no S# IDs in draft."""
    sources = {
        f"S{idx}": SourceDocument(
            source_id=f"S{idx}",
            url=f"https://host{idx}.example.com/doc-{idx}",
            title=f"Doc {idx}",
            snippet=f"Snippet {idx}",
        )
        for idx in range(1, 35)
    }
    draft = AnswerDraft(
        title="Draft",
        executive_summary="Summary",
        draft_markdown="Plain prose without explicit source IDs.",
        key_claims=["Claim 1"],
    )
    cit_msgs = build_citation_messages(
        "Test preferred urls",
        draft,
        sources,
        preferred_urls={"https://host33.example.com/doc-33"},
    )
    assert "[S33]" in cit_msgs[1].content
    assert "https://host33.example.com/doc-33" in cit_msgs[1].content


async def test_citation_agent_inline_code_lowercase_sid_and_dedup_invalid(
    control_layer: ControlLayer,
) -> None:
    """Verify inline code spans are ignored, lowercase [s#] works, and unknown IDs deduplicate."""
    sources = {
        "S1": SourceDocument(
            source_id="S1",
            url="https://example.com/1",
            title="Source One",
            snippet="First snippet.",
        ),
        "S2": SourceDocument(
            source_id="S2",
            url="https://example.com/2",
            title="Source Two",
            snippet="Second snippet.",
        ),
    }
    draft = AnswerDraft(
        title="Inline Code and Dedup Test",
        executive_summary="Summary.",
        draft_markdown="Use `weights[0]` and `rows[99]`.",
        key_claims=["Claim 1", "Claim 2"],
    )
    llm = MockLLMClient(
        responses={
            "citation": [
                CitationAgentOutput(
                    cited_markdown=(
                        "Use `weights[0]` and `rows[99]` safely [s1, s2]. "
                        "Also bad [S999] and again [s999]."
                    ),
                    used_source_ids=["s1", "S999"],
                    claim_checks=[
                        ClaimVerification(
                            claim="Claim 1",
                            source_ids=["s1", "s2"],
                            status="supported",
                            note="Verified.",
                        ),
                        ClaimVerification(
                            claim="Claim 2",
                            source_ids=["S999"],
                            status="supported",
                            note="",
                        ),
                    ],
                )
            ]
        }
    )
    agent = CitationAgent(llm, control_layer)
    report = await agent.cite("run_cit_inline", "test query", "single", draft, sources)

    assert "`weights[0]`" in report.markdown
    assert "`rows[99]`" in report.markdown
    assert (
        "safely [1][2]. Also bad [unverified] and again [unverified]."
        in report.markdown
    )
    assert not any("Dangling inline citation" in u for u in report.unsupported_claims)
    s999_notes = [u for u in report.unsupported_claims if "999" in u]
    assert len(s999_notes) == 1
    assert report.claim_checks[0].source_ids == ["S1", "S2"]
    assert report.claim_checks[0].citation_numbers == [1, 2]
    assert report.claim_checks[1].status == "unsupported"
