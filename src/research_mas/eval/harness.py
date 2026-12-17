"""Evaluation harness for running multi-arm ablation benchmarks and reporting results."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

from research_mas.eval.judge import LLMJudge
from research_mas.eval.taxonomy import FailureClassifier
from research_mas.observability.tracer import TraceLogger
from research_mas.schemas import (
    EvalCase,
    EvalCaseResult,
    EvalReport,
    ExecutionMode,
    FinalReport,
    JudgeScore,
)

_VALID_MODES: tuple[ExecutionMode, ...] = ("single", "pipeline", "agentic")


def load_eval_cases(path: Path) -> list[EvalCase]:
    """Load EvalCase items from a .json (array or {'cases': [...]}) or .jsonl file."""
    file_path = Path(path)
    raw_text = file_path.read_text(encoding="utf-8")

    if file_path.suffix.lower() == ".jsonl":
        cases: list[EvalCase] = []
        for line_num, raw_line in enumerate(raw_text.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                cases.append(EvalCase.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(
                    f"Invalid EvalCase on line {line_num} of {file_path}: {exc}"
                ) from exc
        return cases

    payload = json.loads(raw_text)
    if isinstance(payload, dict):
        if "cases" not in payload or not isinstance(payload["cases"], list):
            raise ValueError(f"Expected JSON object with 'cases' list in {file_path}")
        raw_items = payload["cases"]
    elif isinstance(payload, list):
        raw_items = payload
    else:
        raise ValueError(
            f"Unsupported JSON root type in {file_path}: {type(payload).__name__}"
        )

    return [EvalCase.model_validate(item) for item in raw_items]


def _summarize_arm(arm: str, arm_results: list[EvalCaseResult]) -> dict[str, Any]:
    """Compute aggregate metrics for a single evaluation arm."""
    count = len(arm_results)
    if count == 0:
        return {
            "arm": arm,
            "cases": 0,
            "completed_cases": 0,
            "completion_rate": 0.0,
            "routing_accuracy": None,
            "avg_score": None,
            "avg_citation_coverage": 0.0,
            "avg_tokens": 0.0,
            "avg_cost_usd": 0.0,
            "avg_latency_ms": 0.0,
            "failures": 0,
        }

    completed_cases = sum(1 for r in arm_results if r.report_status == "completed")
    completion_rate = completed_cases / count

    routed = [r for r in arm_results if r.classification_correct is not None]
    routing_accuracy: float | None = (
        sum(1 for r in routed if r.classification_correct) / len(routed)
        if routed
        else None
    )

    scored = [
        r.judge_score.overall_score for r in arm_results if r.judge_score is not None
    ]
    avg_score: float | None = sum(scored) / len(scored) if scored else None

    avg_citation_coverage = sum(r.citation_coverage for r in arm_results) / count
    avg_tokens = sum(r.usage.total_tokens for r in arm_results) / count
    avg_cost_usd = sum(r.usage.cost_usd for r in arm_results) / count
    avg_latency_ms = sum(r.latency_ms for r in arm_results) / count
    failures = sum(len(r.failures) for r in arm_results)

    return {
        "arm": arm,
        "cases": count,
        "completed_cases": completed_cases,
        "completion_rate": round(completion_rate, 4),
        "routing_accuracy": round(routing_accuracy, 4)
        if routing_accuracy is not None
        else None,
        "avg_score": round(avg_score, 3) if avg_score is not None else None,
        "avg_citation_coverage": round(avg_citation_coverage, 4),
        "avg_tokens": round(avg_tokens, 2),
        "avg_cost_usd": round(avg_cost_usd, 6),
        "avg_latency_ms": round(avg_latency_ms, 2),
        "failures": failures,
    }


def format_markdown_table(report: EvalReport) -> str:
    """Render an ablation comparison Markdown table across all arms in an EvalReport."""
    headers = [
        "Arm",
        "Cases",
        "Completion Rate",
        "Routing Accuracy",
        "Avg Score",
        "Avg Citation Cov",
        "Avg Tokens",
        "Avg Cost ($)",
        "Avg Latency (ms)",
        "Failures",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| "
        + " | ".join(
            [
                "---",
                "---:",
                "---:",
                "---:",
                "---:",
                "---:",
                "---:",
                "---:",
                "---:",
                "---:",
            ]
        )
        + " |",
    ]

    for arm in report.arms:
        summary = report.arm_summaries.get(arm)
        if summary is None:
            arm_results = [r for r in report.results if r.arm == arm]
            summary = _summarize_arm(arm, arm_results)

        cases_val = int(summary.get("cases", 0))
        comp_rate = summary.get("completion_rate", 0.0)
        routing_acc = summary.get("routing_accuracy")
        avg_score = summary.get("avg_score")
        avg_cit = summary.get("avg_citation_coverage", 0.0)
        avg_tokens = summary.get("avg_tokens", 0.0)
        avg_cost = summary.get("avg_cost_usd", 0.0)
        avg_latency = summary.get("avg_latency_ms", 0.0)
        failures = int(summary.get("failures", 0))

        routing_str = (
            f"{float(routing_acc) * 100:.1f}%" if routing_acc is not None else "N/A"
        )
        score_str = f"{float(avg_score):.2f}" if avg_score is not None else "N/A"

        row = [
            arm,
            str(cases_val),
            f"{float(comp_rate) * 100:.1f}%",
            routing_str,
            score_str,
            f"{float(avg_cit) * 100:.1f}%",
            f"{float(avg_tokens):.0f}",
            f"{float(avg_cost):.4f}",
            f"{float(avg_latency):.1f}",
            str(failures),
        ]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


class EvalHarness:
    """Runs benchmark EvalCases across execution arms, scores outputs, and persists EvalReports."""

    def __init__(
        self,
        system_factory: Callable[[], Any],
        judge_factory: Callable[[], LLMJudge] | None = None,
        evals_dir: Path = Path("data/evals"),
        traces_dir: Path = Path("data/traces"),
    ) -> None:
        self.system_factory = system_factory
        self.judge_factory = judge_factory
        self.evals_dir = Path(evals_dir)
        self.traces_dir = Path(traces_dir)

    async def run(
        self,
        cases: list[EvalCase],
        arms: Sequence[str] = ("auto", "single", "pipeline", "agentic"),
        use_judge: bool = True,
    ) -> EvalReport:
        """Execute all cases across the requested arms and persist an EvalReport JSON artifact."""
        arm_list = list(arms)
        for arm in arm_list:
            if arm != "auto" and arm not in _VALID_MODES:
                raise ValueError(f"Unsupported evaluation arm: {arm!r}")

        results: list[EvalCaseResult] = []
        arm_summaries: dict[str, dict[str, Any]] = {}
        failure_counts: dict[str, int] = {}

        for arm in arm_list:
            mode_override: ExecutionMode | None = (
                None if arm == "auto" else cast(ExecutionMode, arm)
            )
            arm_results: list[EvalCaseResult] = []

            for case in cases:
                system = self.system_factory()
                if hasattr(system, "config") and hasattr(system.config, "hitl"):
                    system.config.hitl.enabled = False
                report: FinalReport = await system.run(
                    case.query, mode_override=mode_override
                )

                trace_path = self.traces_dir / f"{report.run_id}.jsonl"
                trace_events = (
                    TraceLogger.load_trace(trace_path) if trace_path.exists() else []
                )

                judge_score: JudgeScore | None = None
                if use_judge and self.judge_factory is not None:
                    try:
                        judge = self.judge_factory()
                        judge_score = await judge.score(case, report)
                    except Exception:
                        judge_score = None

                expected_mode: ExecutionMode | None = (
                    case.expected_mode if arm == "auto" else None
                )
                failures = FailureClassifier.classify(
                    report,
                    trace_events,
                    expected_mode=expected_mode,
                    judge_score=judge_score,
                )
                for failure in failures:
                    key = failure.category.value
                    failure_counts[key] = failure_counts.get(key, 0) + 1

                classification_correct: bool | None = (
                    report.mode == case.expected_mode if arm == "auto" else None
                )

                case_result = EvalCaseResult(
                    case_id=case.case_id,
                    query=case.query,
                    arm=arm,
                    actual_mode=report.mode,
                    classification_correct=classification_correct,
                    report_status=report.status,
                    usage=report.usage,
                    latency_ms=report.latency_ms,
                    citation_coverage=report.citation_coverage,
                    source_count=len(report.sources),
                    judge_score=judge_score,
                    failures=failures,
                    run_id=report.run_id,
                )
                arm_results.append(case_result)
                results.append(case_result)

            arm_summaries[arm] = _summarize_arm(arm, arm_results)

        eval_report = EvalReport(
            arms=arm_list,
            results=results,
            arm_summaries=arm_summaries,
            failure_counts=failure_counts,
        )

        self.evals_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.evals_dir / f"{eval_report.eval_id}.json"
        out_path.write_text(eval_report.model_dump_json(indent=2), encoding="utf-8")

        return eval_report
