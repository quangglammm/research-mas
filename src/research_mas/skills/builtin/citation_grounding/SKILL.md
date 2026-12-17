---
name: citation_grounding
description: Strict inline [S#] citation formatting rules and pre-finish deterministic verification loop.
tags: [citations, grounding, verification]
---

# Citation Grounding & Verification Discipline

Follow these rules to achieve 100% citation coverage with zero hallucinated references:

1. **Use Canonical Source IDs Only**:
   - Cite sources strictly using `[S1]`, `[S2]`, etc. from your collected sources list.
   - Never invent `[S99]` or hand-write a `## References` section; the deterministic verifier builds `## References` automatically from verified citations.
2. **Claim-Level Attachment**:
   - Place `[S#]` immediately after the sentence or bullet containing the factual claim.
   - Populate `used_source_ids` and `claims` (with exact `source_urls` or `source_ids`) consistently on `finish`.
3. **Pre-Finish Check (`verify_citations`)**:
   - Call `verify_citations` with your candidate `draft_markdown`, `used_source_ids`, and `claims`.
   - Inspect any returned `issues` or `unsupported_claims`: either attach a valid supporting `[S#]` after checking `inspect_source`, or soften/remove the ungrounded claim.
