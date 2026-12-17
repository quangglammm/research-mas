"""Pure-Python deterministic citation verification and Markdown reference formatting."""

from __future__ import annotations

import re
from dataclasses import dataclass

from research_mas.schemas import (
    CitationItem,
    ClaimVerification,
    SourceDocument,
)

INLINE_CITE_RE = re.compile(r"\[(\d+)\]")
CODE_SPAN_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")
INLINE_MULTI_SID_RE = re.compile(r"\[([sS]\d+(?:\s*,\s*[sS]\d+)+)\]")
INLINE_SID_RE = re.compile(r"\[([sS]\d+)\]")
INLINE_TOKEN_RE = re.compile(r"\[([sS]\d+|\d+)\]")
TRAILING_REFS_RE = re.compile(
    r"(?:\r?\n)+#{1,3}\s+References\s*(?:\r?\n[\s\S]*)?$",
    flags=re.IGNORECASE,
)


@dataclass
class VerifiedCitationResult:
    """Result of deterministic citation verification and reference rendering."""

    body_markdown: str
    final_markdown: str
    citations: list[CitationItem]
    claim_checks: list[ClaimVerification]
    unsupported_claims: list[str]
    citation_coverage: float
    issues: list[str]


def normalize_sid(raw: str) -> str:
    """Normalize a source ID such as ' s12 ' to 'S12'."""
    cleaned = raw.strip()
    if re.fullmatch(r"[sS]\d+", cleaned):
        return "S" + cleaned[1:]
    return cleaned


def expand_multi_sid_brackets(markdown: str) -> str:
    """Expand multi-source brackets like [S1, S4] into [S1][S4] outside code spans/fences."""
    parts = CODE_SPAN_RE.split(markdown)
    for idx in range(0, len(parts), 2):
        parts[idx] = INLINE_MULTI_SID_RE.sub(
            lambda m: "".join(
                f"[{normalize_sid(part)}]" for part in m.group(1).split(",")
            ),
            parts[idx],
        )
    return "".join(parts)


def strip_llm_references_section(markdown: str) -> str:
    """Remove any LLM-generated trailing References heading so ours is canonical."""
    return TRAILING_REFS_RE.sub("", markdown).rstrip()


def build_verified_citations(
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
        sid = normalize_sid(raw_sid)
        new_num = _register(sid)
        if new_num is None:
            seen_invalid_sids.add(sid)
            invalid_notes.append(
                f"Citation [{old_num}] referenced unknown source ID {raw_sid!r}."
            )
            continue
        old_to_new[old_num] = new_num

    expanded_body = expand_multi_sid_brackets(body)
    body_parts = CODE_SPAN_RE.split(expanded_body)
    candidate_sids: list[str] = []
    for idx in range(0, len(body_parts), 2):
        candidate_sids.extend(INLINE_SID_RE.findall(body_parts[idx]))
    for check in claim_checks:
        candidate_sids.extend(check.source_ids)

    for raw_sid in candidate_sids:
        sid = normalize_sid(raw_sid)
        if _register(sid) is None:
            if sid in seen_invalid_sids:
                continue
            seen_invalid_sids.add(sid)
            invalid_notes.append(
                f"Inline or claim citation referenced unknown source ID {raw_sid!r}."
            )

    return citations, old_to_new, sid_to_new_num, invalid_notes


def remap_and_check_inline_citations(
    markdown: str,
    old_to_new: dict[int, int],
    sid_to_new_num: dict[str, int],
    raw_count: int,
    valid_count: int,
) -> tuple[str, list[int], list[str], bool]:
    """Remap inline [S#] and [n] markers to verified 1..N indices and flag dangling markers."""
    issues: list[str] = []
    expanded = expand_multi_sid_brackets(markdown)
    parts = CODE_SPAN_RE.split(expanded)

    has_sid_markers = False
    numeric_vals: list[int] = []
    for idx in range(0, len(parts), 2):
        for tok in INLINE_TOKEN_RE.findall(parts[idx]):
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
            sid = normalize_sid(tok)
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
        parts[idx] = INLINE_TOKEN_RE.sub(_replace, parts[idx])

    remapped = "".join(parts)
    inline_nums: list[int] = []
    for idx in range(0, len(parts), 2):
        inline_nums.extend(int(n) for n in INLINE_CITE_RE.findall(parts[idx]))

    seen_dangling: set[int] = set()
    for num in inline_nums:
        if not (1 <= num <= valid_count) and num not in seen_dangling:
            seen_dangling.add(num)
            issues.append(
                f"Dangling inline citation [{num}] does not map to any verified reference."
            )

    return remapped, inline_nums, issues, source_id_number_mode


def verify_claim_checks(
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
            sid = normalize_sid(raw_sid)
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


def format_references_section(citations: list[CitationItem]) -> str:
    """Build deterministic Markdown References strictly from verified CitationItems."""
    if not citations:
        return "## References\n\n_No verified external references._"
    lines = [
        f"[{item.citation_number}] [{item.title}]({item.url}) ({item.source_id})"
        for item in citations
    ]
    return "## References\n\n" + "\n".join(lines)


def verify_and_format_citations(
    draft_markdown: str,
    used_source_ids: list[str],
    claim_checks: list[ClaimVerification],
    sources: dict[str, SourceDocument],
) -> VerifiedCitationResult:
    """Verify inline citations and claims against SourceDocuments without any LLM call."""
    body = strip_llm_references_section(draft_markdown)
    citations, old_to_new, sid_to_new_num, invalid_sid_issues = (
        build_verified_citations(used_source_ids, body, claim_checks, sources)
    )
    remapped_body, inline_nums, dangling_issues, source_id_number_mode = (
        remap_and_check_inline_citations(
            body,
            old_to_new,
            sid_to_new_num,
            len(used_source_ids),
            len(citations),
        )
    )
    verified_checks, unsupported_claims = verify_claim_checks(
        claim_checks,
        old_to_new,
        sid_to_new_num,
        len(used_source_ids),
        len(citations),
        source_id_number_mode,
    )

    issues = [*invalid_sid_issues, *dangling_issues]
    all_unsupported = list(unsupported_claims)
    for issue in issues:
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

    refs_section = format_references_section(citations)
    final_markdown = (
        f"{remapped_body}\n\n{refs_section}" if remapped_body else refs_section
    )

    return VerifiedCitationResult(
        body_markdown=remapped_body,
        final_markdown=final_markdown,
        citations=citations,
        claim_checks=verified_checks,
        unsupported_claims=all_unsupported,
        citation_coverage=coverage,
        issues=issues,
    )
