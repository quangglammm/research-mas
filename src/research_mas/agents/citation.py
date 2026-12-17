"""Post-synthesis citation agent with deterministic source and claim verification."""

from __future__ import annotations

import time

from research_mas.agents.citation_verifier import (
    build_verified_citations,
    format_references_section,
    normalize_sid,
    remap_and_check_inline_citations,
    strip_llm_references_section,
    verify_and_format_citations,
    verify_claim_checks,
)
from research_mas.control.controller import ControlLayer
from research_mas.llm.client import LLMClient
from research_mas.llm.prompts import build_citation_messages
from research_mas.schemas import (
    AnswerDraft,
    CitationAgentOutput,
    ExecutionMode,
    FinalReport,
    SourceDocument,
)

# Re-export pure helpers for backward compatibility
_normalize_sid = normalize_sid
_strip_llm_references_section = strip_llm_references_section
_build_verified_citations = build_verified_citations
_remap_and_check_inline_citations = remap_and_check_inline_citations
_verify_claim_checks = verify_claim_checks
_format_references_section = format_references_section


class CitationAgent:
    """Grounds synthesized AnswerDraft markdown with verified inline citations."""

    def __init__(self, llm: LLMClient, control: ControlLayer) -> None:
        self.llm = llm
        self.control = control

    async def cite(
        self,
        run_id: str,
        query: str,
        mode: ExecutionMode,
        draft: AnswerDraft,
        sources: dict[str, SourceDocument],
        *,
        preferred_urls: set[str] | None = None,
    ) -> FinalReport:
        """Verify claims and attach deterministic numbered references to produce FinalReport."""
        t0 = time.perf_counter()
        output = await self.control.call_llm_structured(
            self.llm,
            "citation",
            build_citation_messages(
                query, draft, sources, preferred_urls=preferred_urls
            ),
            CitationAgentOutput,
            component="citation_agent",
            step_name="cite",
        )

        verified = verify_and_format_citations(
            output.cited_markdown,
            output.used_source_ids,
            output.claim_checks,
            sources,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return FinalReport(
            run_id=run_id,
            query=query,
            mode=mode,
            title=draft.title,
            markdown=verified.final_markdown,
            citations=verified.citations,
            claim_checks=verified.claim_checks,
            unsupported_claims=verified.unsupported_claims,
            citation_coverage=verified.citation_coverage,
            sources=list(sources.values()),
            usage=self.control.budget.snapshot(),
            latency_ms=latency_ms,
            status="completed",
        )
