"""Post-synthesis citation agent with deterministic source and claim verification."""

from __future__ import annotations

import re
import time

from research_mas.control.controller import ControlLayer
from research_mas.llm.client import LLMClient
from research_mas.llm.prompts import build_citation_messages
from research_mas.schemas import (
    AnswerDraft,
    CitationAgentOutput,
    CitationItem,
    ClaimVerification,
    ExecutionMode,
    FinalReport,
    SourceDocument,
)

_INLINE_CITE_RE = re.compile(r"\[(\d+)\]")
_CODE_SPAN_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")
_INLINE_MULTI_SID_RE = re.compile(r"\[([sS]\d+(?:\s*,\s*[sS]\d+)+)\]")
_INLINE_SID_RE = re.compile(r"\[([sS]\d+)\]")
_INLINE_TOKEN_RE = re.compile(r"\[([sS]\d+|\d+)\]")
_TRAILING_REFS_RE = re.compile(
    r"(?:\r?\n)+#{1,3}\s+References\s*(?:\r?\n[\s\S]*)?$",
    flags=re.IGNORECASE,
)


def _normalize_sid(raw: str) -> str:
    """Normalize a source ID such as ' s12 ' to 'S12'."""
    cleaned = raw.strip()
    if re.fullmatch(r"[sS]\d+", cleaned):
        return "S" + cleaned[1:]
    return cleaned


def _expand_multi_sid_brackets(markdown: str) -> str:
    """Expand multi-source brackets like [S1, S4] into [S1][S4] outside code spans/fences."""
    parts = _CODE_SPAN_RE.split(markdown)
    for idx in range(0, len(parts), 2):
        parts[idx] = _INLINE_MULTI_SID_RE.sub(
            lambda m: "".join(
                f"[{_normalize_sid(part)}]" for part in m.group(1).split(",")
            ),
            parts[idx],
        )
    return "".join(parts)


def _strip_llm_references_section(markdown: str) -> str:
    """Remove any LLM-generated trailing References heading so ours is canonical."""
    return _TRAILING_REFS_RE.sub("", markdown).rstrip()


def _build_verified_citations(
    used_source_ids: list[str],
    body: str,
    claim_checks: list[ClaimVerification],
    sources: dict[str, SourceDocument],
) -> tuple[list[CitationItem], dict[int, int], dict[str, int], list[str]]:
    """Filter source IDs to valid SourceDocuments and build 1..N citation mappings."""
    citations: list[CitationItem] = []
    sid_to_new_num: dict[str, int] = {}
    old_to_new: dict[int, int] = {}
    invalid_notes: list[str] = []
    seen_invalid_sids: set[str] = set()

    def _register(sid: str) -> int | None:
        doc = sources.get(sid)
        if doc is None:
            return None
        new_num = sid_to_new_num.get(sid)
        if new_num is None:
            new_num = len(citations) + 1
            sid_to_new_num[sid] = new_num
            excerpt = (doc.snippet or doc.extracted_text or "").strip()[:240]
            citations.append(
                CitationItem(
                    citation_number=new_num,
                    source_id=doc.source_id,
                    url=doc.url,
                    title=doc.title or doc.url,
                    supporting_excerpt=excerpt,
                )
            )
        return new_num

    for old_num, raw_sid in enumerate(used_source_ids, start=1):
        sid = _normalize_sid(raw_sid)
        new_num = _register(sid)
        if new_num is None:
            seen_invalid_sids.add(sid)
            invalid_notes.append(
                f"Citation [{old_num}] referenced unknown source ID {raw_sid!r}."
            )
            continue
        old_to_new[old_num] = new_num

    expanded_body = _expand_multi_sid_brackets(body)
    body_parts = _CODE_SPAN_RE.split(expanded_body)
    candidate_sids: list[str] = []
    for idx in range(0, len(body_parts), 2):
        candidate_sids.extend(_INLINE_SID_RE.findall(body_parts[idx]))
    for check in claim_checks:
        candidate_sids.extend(check.source_ids)

    for raw_sid in candidate_sids:
        sid = _normalize_sid(raw_sid)
        if _register(sid) is None:
            if sid in seen_invalid_sids:
                continue
            seen_invalid_sids.add(sid)
            invalid_notes.append(
                f"Inline or claim citation referenced unknown source ID {raw_sid!r}."
            )

    return citations, old_to_new, sid_to_new_num, invalid_notes


def _remap_and_check_inline_citations(
    markdown: str,
    old_to_new: dict[int, int],
    sid_to_new_num: dict[str, int],
    raw_count: int,
    valid_count: int,
) -> tuple[str, list[int], list[str], bool]:
    """Remap inline [S#] and [n] markers to verified 1..N indices and flag dangling markers."""
    issues: list[str] = []
    expanded = _expand_multi_sid_brackets(markdown)
    parts = _CODE_SPAN_RE.split(expanded)

    has_sid_markers = False
    numeric_vals: list[int] = []
    for idx in range(0, len(parts), 2):
        for tok in _INLINE_TOKEN_RE.findall(parts[idx]):
            if tok[0] in ("S", "s"):
                has_sid_markers = True
            else:
                numeric_vals.append(int(tok))

    source_id_number_mode = (
        not has_sid_markers
        and raw_count > 0
        and bool(numeric_vals)
        and any(n > raw_count for n in numeric_vals)
        and all(f"S{n}" in sid_to_new_num for n in numeric_vals)
    )

    def _replace(match: re.Match[str]) -> str:
        tok = match.group(1)
        if tok[0] in ("S", "s"):
            sid = _normalize_sid(tok)
            if sid in sid_to_new_num:
                return f"[{sid_to_new_num[sid]}]"
            return "[unverified]"

        old_num = int(tok)
        if source_id_number_mode:
            return f"[{sid_to_new_num[f'S{old_num}']}]"
        if old_num in old_to_new:
            return f"[{old_to_new[old_num]}]"
        if 1 <= old_num <= raw_count:
            return "[unverified]"
        sid_guess = f"S{old_num}"
        if sid_guess in sid_to_new_num:
            return f"[{sid_to_new_num[sid_guess]}]"
        return match.group(0)

    for idx in range(0, len(parts), 2):
        parts[idx] = _INLINE_TOKEN_RE.sub(_replace, parts[idx])

    remapped = "".join(parts)
    inline_nums: list[int] = []
    for idx in range(0, len(parts), 2):
        inline_nums.extend(int(n) for n in _INLINE_CITE_RE.findall(parts[idx]))

    seen_dangling: set[int] = set()
    for num in inline_nums:
        if not (1 <= num <= valid_count) and num not in seen_dangling:
            seen_dangling.add(num)
            issues.append(
                f"Dangling inline citation [{num}] does not map to any verified reference."
            )

    return remapped, inline_nums, issues, source_id_number_mode


def _verify_claim_checks(
    claim_checks: list[ClaimVerification],
    old_to_new: dict[int, int],
    sid_to_new_num: dict[str, int],
    raw_count: int,
    valid_count: int,
    source_id_number_mode: bool,
) -> tuple[list[ClaimVerification], list[str]]:
    """Normalize claim citation numbers/source_ids and enforce unsupported status when ungrounded."""
    verified: list[ClaimVerification] = []
    unsupported: list[str] = []
    num_to_sid = {num: sid for sid, num in sid_to_new_num.items()}

    for check in claim_checks:
        remapped_nums: list[int] = []
        seen: set[int] = set()

        for raw_sid in check.source_ids:
            sid = _normalize_sid(raw_sid)
            mapped = sid_to_new_num.get(sid)
            if mapped is not None and 1 <= mapped <= valid_count and mapped not in seen:
                seen.add(mapped)
                remapped_nums.append(mapped)

        for raw_num in check.citation_numbers:
            if source_id_number_mode or (
                raw_num > raw_count and f"S{raw_num}" in sid_to_new_num
            ):
                mapped = sid_to_new_num.get(f"S{raw_num}")
            else:
                mapped = old_to_new.get(raw_num)
            if mapped is not None and 1 <= mapped <= valid_count and mapped not in seen:
                seen.add(mapped)
                remapped_nums.append(mapped)

        resolved_sids = [num_to_sid[num] for num in remapped_nums if num in num_to_sid]
        status = check.status
        note = check.note
        if not remapped_nums:
            status = "unsupported"
            if not note:
                note = "No valid verified citation numbers linked to this claim."

        item = ClaimVerification(
            claim=check.claim,
            citation_numbers=remapped_nums,
            source_ids=resolved_sids,
            status=status,
            note=note,
        )
        verified.append(item)
        if item.status == "unsupported":
            unsupported.append(item.claim)

    return verified, unsupported


def _format_references_section(citations: list[CitationItem]) -> str:
    """Build deterministic Markdown References strictly from verified CitationItems."""
    if not citations:
        return "## References\n\n_No verified external references._"
    lines = [
        f"[{item.citation_number}] [{item.title}]({item.url}) ({item.source_id})"
        for item in citations
    ]
    return "## References\n\n" + "\n".join(lines)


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

        body = _strip_llm_references_section(output.cited_markdown)
        citations, old_to_new, sid_to_new_num, invalid_sid_issues = (
            _build_verified_citations(
                output.used_source_ids,
                body,
                output.claim_checks,
                sources,
            )
        )
        remapped_body, inline_nums, dangling_issues, source_id_number_mode = (
            _remap_and_check_inline_citations(
                body,
                old_to_new,
                sid_to_new_num,
                len(output.used_source_ids),
                len(citations),
            )
        )
        verified_checks, unsupported_claims = _verify_claim_checks(
            output.claim_checks,
            old_to_new,
            sid_to_new_num,
            len(output.used_source_ids),
            len(citations),
            source_id_number_mode,
        )

        all_unsupported = list(unsupported_claims)
        for issue in (*invalid_sid_issues, *dangling_issues):
            if issue not in all_unsupported:
                all_unsupported.append(issue)

        if verified_checks:
            supported_count = sum(
                1
                for c in verified_checks
                if c.status in ("supported", "partially_supported")
            )
            coverage = round(supported_count / len(verified_checks), 4)
        else:
            has_valid_inline = any(1 <= n <= len(citations) for n in inline_nums)
            coverage = 1.0 if (citations and has_valid_inline) else 0.0

        refs_section = _format_references_section(citations)
        final_markdown = (
            f"{remapped_body}\n\n{refs_section}" if remapped_body else refs_section
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return FinalReport(
            run_id=run_id,
            query=query,
            mode=mode,
            title=draft.title,
            markdown=final_markdown,
            citations=citations,
            claim_checks=verified_checks,
            unsupported_claims=all_unsupported,
            citation_coverage=coverage,
            sources=list(sources.values()),
            usage=self.control.budget.snapshot(),
            latency_ms=latency_ms,
            status="completed",
        )
