"""Unit and integration tests for trace logging, failure taxonomy, LLM judge, and eval harness."""

from __future__ import annotations

from pathlib import Path

import pytest

from research_mas.config import AppConfig
from research_mas.control.controller import ControlLayer
from research_mas.eval.harness import (
    EvalHarness,
    format_markdown_table,
    load_eval_cases,
)
from research_mas.eval.judge import LLMJudge
from research_mas.eval.taxonomy import FailureClassifier
from research_mas.llm.client import MockLLMClient
from research_mas.observability.tracer import TraceLogger
from research_mas.runner import ResearchSystem
from research_mas.schemas import (
    EvalCase,
    EvalReport,
    FailureCategory,
    FinalReport,
    JudgeScore,
    SourceDocument,
    TokenUsage,
    TraceEvent,
)
from research_mas.tools.fetch import MockFetcher
from research_mas.tools.search import MockSearchBackend


def _make_report(**overrides: object) -> FinalReport:
    base: dict[str, object] = {
        "run_id": "run_eval_01",
        "query": "How does SQLite FTS5 work?",
        "mode": "single",
        "title": "SQLite FTS5 Overview",
        "markdown": (
            "## Overview\n\n"
            "SQLite FTS5 maintains an inverted index with built-in BM25 ranking [1] "
            "and supports unicode61, ascii, porter, and trigram tokenizers.\n\n"
            "## References\n\n"
            "[1] [SQLite FTS5](https://sqlite.org/fts5.html) (S1)"
        ),
        "citations": [],
        "claim_checks": [],
        "unsupported_claims": [],
        "citation_coverage": 1.0,
        "sources": [
            SourceDocument(
                source_id="S1",
                url="https://sqlite.org/fts5.html",
                title="SQLite FTS5",
                snippet="FTS5 documentation.",
            )
        ],
        "usage": TokenUsage(
            input_tokens=100, output_tokens=50, total_tokens=150, cost_usd=0.001
        ),
        "latency_ms": 42.0,
        "status": "completed",
        "error": None,
    }
    base.update(overrides)
    return FinalReport.model_validate(base)


def test_trace_logger_jsonl_roundtrip_and_summary(tmp_path: Path) -> None:
    """Verify TraceLogger writes valid JSONL, round-trips events, and aggregates summaries."""
    run_id = "run_trace_01"
    logger = TraceLogger(run_id, tmp_path / "traces")

    events = [
        TraceEvent(
            run_id=run_id,
            component="classifier",
            step_name="classify",
            model="mock-qwen",
            input_tokens=100,
            output_tokens=20,
            total_tokens=120,
            cost_usd=0.001,
            latency_ms=30.0,
            status="ok",
        ),
        TraceEvent(
            run_id=run_id,
            component="synthesizer",
            step_name="synthesize",
            model="mock-qwen",
            input_tokens=200,
            output_tokens=80,
            total_tokens=280,
            cost_usd=0.002,
            latency_ms=70.0,
            status="ok",
        ),
        TraceEvent(
            run_id=run_id,
            component="tool",
            step_name="search",
            cache_hit=False,
            latency_ms=25.0,
            status="ok",
        ),
        TraceEvent(
            run_id=run_id,
            component="tool",
            step_name="fetch",
            cache_hit=True,
            latency_ms=2.0,
            status="ok",
        ),
        TraceEvent(
            run_id=run_id,
            component="tool",
            step_name="fetch",
            cache_hit=False,
            latency_ms=10.0,
            status="error",
            error_type="TimeoutError",
            metadata={"error": "timed out"},
        ),
    ]
    for event in events:
        logger.log(event)

    assert logger.path.is_file()
    raw_lines = [
        line
        for line in logger.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(raw_lines) == 5
    for line in raw_lines:
        TraceEvent.model_validate_json(line)

    loaded = TraceLogger.load_trace(logger.path)
    assert loaded == events

    summary = TraceLogger.summarize_events(run_id, loaded)
    assert summary == logger.summarize()
    assert summary.total_events == 5
    assert summary.total_llm_calls == 2
    assert summary.total_tool_calls == 3
    assert summary.cache_hits == 1
    assert summary.cache_hit_rate == pytest.approx(1 / 3)
    assert summary.usage.input_tokens == 300
    assert summary.usage.output_tokens == 100
    assert summary.usage.total_tokens == 400
    assert summary.usage.cost_usd == pytest.approx(0.003)
    assert summary.by_component["classifier"]["events"] == 1
    assert summary.by_component["classifier"]["total_tokens"] == 120
    assert summary.by_component["tool"]["events"] == 3
    assert summary.by_component["tool"]["errors"] == 1
    assert summary.errors == ["tool.fetch: TimeoutError (timed out)"]


def test_failure_classifier_all_taxonomy_categories() -> None:
    """Verify FailureClassifier detects every FailureCategory in the taxonomy."""
    clean_score = JudgeScore(
        relevance=5,
        completeness=5,
        factual_grounding=5,
        citation_accuracy=5,
        coherence=5,
        overall_score=5.0,
        reasoning="Solid report.",
    )
    assert (
        FailureClassifier.classify(
            _make_report(),
            [],
            expected_mode="single",
            judge_score=clean_score,
        )
        == []
    )

    detected_categories: set[FailureCategory] = set()

    cases: list[
        tuple[
            FinalReport,
            list[TraceEvent],
            str | None,
            JudgeScore | None,
            FailureCategory,
        ]
    ] = [
        (_make_report(status="killed"), [], None, None, FailureCategory.KILLED),
        (
            _make_report(status="partial_budget"),
            [],
            None,
            None,
            FailureCategory.BUDGET_EXHAUSTED,
        ),
        (
            _make_report(mode="single"),
            [],
            "agentic",
            None,
            FailureCategory.ROUTING_ERROR,
        ),
        (
            _make_report(),
            [
                TraceEvent(
                    run_id="run_eval_01",
                    component="tool",
                    step_name="fetch",
                    status="error",
                    error_type="TimeoutError",
                )
            ],
            None,
            None,
            FailureCategory.TIMEOUT,
        ),
        (
            _make_report(),
            [
                TraceEvent(
                    run_id="run_eval_01",
                    component="classifier",
                    step_name="classify",
                    status="error",
                    error_type="LLMParseError",
                )
            ],
            None,
            None,
            FailureCategory.PARSE_VALIDATION_ERROR,
        ),
        (
            _make_report(),
            [
                TraceEvent(
                    run_id="run_eval_01",
                    component="tool",
                    step_name="search",
                    status="error",
                )
            ],
            None,
            None,
            FailureCategory.TOOL_FAILURE,
        ),
        (
            _make_report(),
            [
                TraceEvent(
                    run_id="run_eval_01",
                    component="subagent",
                    step_name="step_1",
                    status="error",
                )
            ],
            None,
            None,
            FailureCategory.SUBAGENT_FAILURE,
        ),
        (
            _make_report(sources=[]),
            [],
            None,
            None,
            FailureCategory.EMPTY_OR_LOW_EVIDENCE,
        ),
        (
            _make_report(
                unsupported_claims=["Ungrounded claim"], citation_coverage=0.25
            ),
            [],
            None,
            None,
            FailureCategory.HALLUCINATED_CITATION,
        ),
        (
            _make_report(),
            [],
            None,
            JudgeScore(
                relevance=2,
                completeness=2,
                factual_grounding=2,
                citation_accuracy=2,
                coherence=2,
                overall_score=2.0,
                reasoning="Weak synthesis.",
            ),
            FailureCategory.LOW_QUALITY_SYNTHESIS,
        ),
        (
            _make_report(status="blocked"),
            [
                TraceEvent(
                    run_id="run_eval_01",
                    component="middleware",
                    step_name="before_run:harmful_content",
                    status="blocked",
                    error_type="GuardrailViolationError",
                )
            ],
            None,
            None,
            FailureCategory.GUARDRAIL_BLOCKED,
        ),
    ]

    for report, events, expected_mode, judge_score, expected_cat in cases:
        records = FailureClassifier.classify(
            report,
            events,
            expected_mode=expected_mode,  # type: ignore[arg-type]
            judge_score=judge_score,
        )
        cats = {rec.category for rec in records}
        assert expected_cat in cats
        detected_categories.update(cats)

    assert detected_categories == set(FailureCategory)


async def test_llm_judge_scores_report(control_layer: ControlLayer) -> None:
    """Verify LLMJudge returns a valid JudgeScore for a FinalReport and EvalCase."""
    case = EvalCase(
        case_id="case_fts5",
        query="How does SQLite FTS5 implement BM25 ranking?",
        expected_complexity="simple",
        expected_mode="single",
        key_facts=["bm25() returns negative scores"],
        rubric="Explain BM25 ranking clearly with citations.",
    )
    report = _make_report()
    judge = LLMJudge(MockLLMClient(), control_layer)
    score = await judge.score(case, report)

    assert isinstance(score, JudgeScore)
    assert 1 <= score.relevance <= 5
    assert 1 <= score.completeness <= 5
    assert 1 <= score.factual_grounding <= 5
    assert 1 <= score.citation_accuracy <= 5
    assert 1 <= score.coherence <= 5
    assert 1.0 <= score.overall_score <= 5.0
    assert score.reasoning


async def test_eval_harness_runs_four_arms_and_formats_table(
    temp_app_config: AppConfig,
) -> None:
    """Verify EvalHarness loads sample_benchmark.json subset, runs 4 arms, saves JSON, and formats Markdown."""
    benchmark_path = (
        Path(__file__).resolve().parents[1] / "evals" / "sample_benchmark.json"
    )
    all_cases = load_eval_cases(benchmark_path)
    assert len(all_cases) >= 2
    subset = [all_cases[0], all_cases[2]]

    harness = EvalHarness(
        system_factory=lambda: ResearchSystem(
            temp_app_config,
            llm=MockLLMClient(),
            search_backend=MockSearchBackend(),
            fetch_backend=MockFetcher(),
        ),
        judge_factory=lambda: ResearchSystem(
            temp_app_config,
            llm=MockLLMClient(),
            search_backend=MockSearchBackend(),
            fetch_backend=MockFetcher(),
        ).build_judge(),
        evals_dir=temp_app_config.storage.evals_dir,
        traces_dir=temp_app_config.storage.traces_dir,
    )

    arms = ["auto", "single", "pipeline", "agentic"]
    eval_report = await harness.run(subset, arms=arms, use_judge=True)

    assert eval_report.arms == arms
    assert len(eval_report.results) == len(subset) * len(arms)
    assert all(result.judge_score is not None for result in eval_report.results)

    saved_path = temp_app_config.storage.evals_dir / f"{eval_report.eval_id}.json"
    assert saved_path.is_file()
    round_tripped = EvalReport.model_validate_json(
        saved_path.read_text(encoding="utf-8")
    )
    assert round_tripped == eval_report

    table = format_markdown_table(eval_report)
    assert "| Arm | Cases |" in table
    for arm in arms:
        assert arm in eval_report.arm_summaries
        assert f"| {arm} |" in table
