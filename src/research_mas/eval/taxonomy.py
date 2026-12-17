"""Deterministic failure taxonomy classifier for research runs."""

from __future__ import annotations

from research_mas.schemas import (
    ExecutionMode,
    FailureCategory,
    FailureRecord,
    FinalReport,
    JudgeScore,
    TraceEvent,
)


class FailureClassifier:
    """Deterministically classifies run outcomes and trace events into FailureCategory records."""

    @staticmethod
    def classify(
        report: FinalReport,
        trace_events: list[TraceEvent],
        *,
        expected_mode: ExecutionMode | None = None,
        judge_score: JudgeScore | None = None,
    ) -> list[FailureRecord]:
        """Inspect a FinalReport, trace events, and optional judge score for failures."""
        failures: list[FailureRecord] = []

        killed_events = [
            e.event_id
            for e in trace_events
            if e.status == "killed" or e.error_type == "KillSwitchError"
        ]
        if report.status == "killed" or killed_events:
            failures.append(
                FailureRecord(
                    category=FailureCategory.KILLED,
                    severity="high",
                    message="Run terminated by kill switch.",
                    evidence={
                        "report_status": report.status,
                        "event_ids": killed_events,
                    },
                )
            )

        budget_events = [
            e.event_id
            for e in trace_events
            if e.status == "budget_exceeded" or e.error_type == "BudgetExceededError"
        ]
        if report.status == "partial_budget" or budget_events:
            failures.append(
                FailureRecord(
                    category=FailureCategory.BUDGET_EXHAUSTED,
                    severity="high",
                    message="Run exhausted configured token or USD cost budget.",
                    evidence={
                        "report_status": report.status,
                        "total_tokens": report.usage.total_tokens,
                        "cost_usd": report.usage.cost_usd,
                        "event_ids": budget_events,
                    },
                )
            )

        if expected_mode is not None and report.mode != expected_mode:
            failures.append(
                FailureRecord(
                    category=FailureCategory.ROUTING_ERROR,
                    severity="medium",
                    message=f"Expected execution mode {expected_mode!r}, got {report.mode!r}.",
                    evidence={
                        "expected_mode": expected_mode,
                        "actual_mode": report.mode,
                    },
                )
            )

        timeout_events = [
            e.event_id for e in trace_events if e.error_type == "TimeoutError"
        ]
        report_timeout = report.error is not None and "timeout" in report.error.lower()
        if timeout_events or report_timeout:
            failures.append(
                FailureRecord(
                    category=FailureCategory.TIMEOUT,
                    severity="high",
                    message="Run or component exceeded its timeout deadline.",
                    evidence={
                        "event_ids": timeout_events,
                        "report_error": report.error,
                    },
                )
            )

        parse_events = [
            e.event_id
            for e in trace_events
            if e.error_type in ("LLMParseError", "ValidationError")
        ]
        if parse_events:
            failures.append(
                FailureRecord(
                    category=FailureCategory.PARSE_VALIDATION_ERROR,
                    severity="medium",
                    message="Structured LLM output failed JSON parsing or schema validation.",
                    evidence={"event_ids": parse_events, "count": len(parse_events)},
                )
            )

        tool_events = [
            e.event_id
            for e in trace_events
            if e.component == "tool" and e.status == "error"
        ]
        if tool_events:
            failures.append(
                FailureRecord(
                    category=FailureCategory.TOOL_FAILURE,
                    severity="medium",
                    message="One or more tool invocations failed.",
                    evidence={"event_ids": tool_events, "count": len(tool_events)},
                )
            )

        subagent_events = [
            e.event_id
            for e in trace_events
            if (e.component == "subagent" and e.status == "error")
            or e.error_type == "SubagentLimitError"
        ]
        if subagent_events:
            failures.append(
                FailureRecord(
                    category=FailureCategory.SUBAGENT_FAILURE,
                    severity="medium",
                    message="One or more subagents failed or hit the subagent spawn limit.",
                    evidence={
                        "event_ids": subagent_events,
                        "count": len(subagent_events),
                    },
                )
            )

        markdown_len = len(report.markdown.strip())
        if len(report.sources) == 0 or (
            report.status == "completed" and markdown_len < 80
        ):
            failures.append(
                FailureRecord(
                    category=FailureCategory.EMPTY_OR_LOW_EVIDENCE,
                    severity="high",
                    message="Report has zero collected sources or insufficient synthesized content.",
                    evidence={
                        "source_count": len(report.sources),
                        "markdown_length": markdown_len,
                        "report_status": report.status,
                    },
                )
            )

        if len(report.unsupported_claims) > 0 or (
            len(report.sources) > 0 and report.citation_coverage < 0.5
        ):
            failures.append(
                FailureRecord(
                    category=FailureCategory.HALLUCINATED_CITATION,
                    severity="high",
                    message="Report contains unsupported claims or low citation coverage.",
                    evidence={
                        "unsupported_claims": list(report.unsupported_claims),
                        "citation_coverage": report.citation_coverage,
                        "source_count": len(report.sources),
                    },
                )
            )

        if judge_score is not None and judge_score.overall_score < 3.0:
            failures.append(
                FailureRecord(
                    category=FailureCategory.LOW_QUALITY_SYNTHESIS,
                    severity="medium",
                    message=f"Judge overall score ({judge_score.overall_score:.2f}) fell below 3.0.",
                    evidence={
                        "overall_score": judge_score.overall_score,
                        "detected_issues": list(judge_score.detected_issues),
                    },
                )
            )

        guardrail_events = [
            e.event_id
            for e in trace_events
            if e.status == "blocked" or e.error_type == "GuardrailViolationError"
        ]
        if report.status == "blocked" or guardrail_events:
            failures.append(
                FailureRecord(
                    category=FailureCategory.GUARDRAIL_BLOCKED,
                    severity="high",
                    message="Run or action was blocked by a guardrail or tool policy.",
                    evidence={
                        "report_status": report.status,
                        "event_ids": guardrail_events,
                    },
                )
            )

        return failures
