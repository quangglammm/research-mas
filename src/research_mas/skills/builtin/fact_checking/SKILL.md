---
name: fact_checking
description: Primary-source corroboration protocol for verifying disputed, numerical, or version-sensitive claims.
tags: [verification, accuracy, sources]
---

# Fact-Checking Protocol

Apply these checks when accuracy, numbers, or recent behavior matter:

1. **Prefer Primary & Authoritative Sources**:
   - Official documentation, RFCs, specification pages, and peer-reviewed papers outrank secondary summaries.
2. **Corroborate Key Numbers & Constraints**:
   - Cross-check quantitative metrics, default settings, and version limits across at least two independent sources when available.
3. **Inspect Full Excerpts (`inspect_source`)**:
   - Do not rely solely on short search snippets; fetch the page and use `inspect_source` to verify surrounding context and caveats.
4. **Surface Uncertainty Explicitly**:
   - If sources conflict or omit a detail, state the conflict or gap clearly rather than interpolating.
