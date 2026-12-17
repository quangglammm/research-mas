"""ExecutionArm protocol and shared report/fallback builders."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from research_mas.schemas import (
    AnswerDraft,
    CitationItem,
    ExecutionMode,
    FinalReport,
    RunState,
    SourceDocument,
    SubagentFindings,
)

if TYPE_CHECKING:
    from research_mas.runtime.context import RunContext


@runtime_checkable
class ExecutionArm(Protocol):
    """Strategy interface implemented by each research execution mode."""

    name: ExecutionMode

    async def execute(self, state: RunState, ctx: "RunContext") -> FinalReport:
        """Execute research for `state` under `ctx` and return a FinalReport."""
        ...


def collect_findings(state: RunState) -> list[SubagentFindings]:
    """Extract all SubagentFindings collected so far from RunState."""
    if state.single_agent_findings is not None:
        return [state.single_agent_findings]
    return [finding for rnd in state.rounds for finding in rnd.findings]


def build_fallback_draft(
    query: str,
    findings: list[SubagentFindings],
    sources: dict[str, SourceDocument],
    reason: str,
) -> AnswerDraft:
    """Create a deterministic best-effort AnswerDraft when budget stops synthesis."""
    bullets = [f"- **{f.objective}**: {f.summary}" for f in findings if f.summary]
    if not bullets and sources:
        bullets = [
            f"- [{sid}] {doc.title}: {doc.snippet}"
            for sid, doc in list(sources.items())[:5]
        ]
    body = (
        "\n".join(bullets)
        if bullets
        else "_Partial evidence gathered before budget limit._"
    )
    markdown = (
        f"## Partial Research Summary\n\n{body}\n\n_Note: Stopped early ({reason})._"
    )
    claims = [c.claim for f in findings for c in f.claims][:6]
    return AnswerDraft(
        title=f"Partial Research Report: {query[:80]}",
        executive_summary=f"Partial findings compiled prior to stopping: {reason}",
        draft_markdown=markdown,
        key_claims=claims,
        limitations=[reason],
    )


def build_fallback_report(
    *,
    run_id: str,
    query: str,
    mode: ExecutionMode,
    draft: AnswerDraft,
    sources: dict[str, SourceDocument],
    usage: Any,
    latency_ms: float,
    status: str,
    error: str,
) -> FinalReport:
    """Build a deterministic FinalReport when citation step cannot run."""
    citations = [
        CitationItem(
            citation_number=idx,
            source_id=doc.source_id,
            url=doc.url,
            title=doc.title or doc.url,
            supporting_excerpt=(doc.snippet or doc.extracted_text or "")[:240],
        )
        for idx, doc in enumerate(list(sources.values())[:10], start=1)
    ]
    refs = (
        "\n".join(
            f"[{c.citation_number}] [{c.title}]({c.url}) ({c.source_id})"
            for c in citations
        )
        if citations
        else "_No verified external references._"
    )
    markdown = f"{draft.draft_markdown}\n\n## References\n\n{refs}"
    return FinalReport(
        run_id=run_id,
        query=query,
        mode=mode,
        title=draft.title,
        markdown=markdown,
        citations=citations,
        claim_checks=[],
        unsupported_claims=[],
        citation_coverage=0.0,
        sources=list(sources.values()),
        usage=usage,
        latency_ms=latency_ms,
        status=status,  # type: ignore[arg-type]
        error=error,
    )
