---
name: comparative_analysis
description: Structured side-by-side comparison framework using balanced dimensions, apples-to-apples sourcing, and tradeoff matrices.
tags: [comparison, tradeoffs, matrix]
---

# Comparative Analysis Workflow

Use this workflow whenever a query compares two or more technologies, architectures, or approaches:

1. **Define Evaluation Dimensions (`manage_plan`)**:
   - Establish 4-6 explicit comparison axes (e.g., core mechanism, latency/throughput, memory footprint, ecosystem/hardware support, operational complexity, failure modes).
2. **Gather Balanced Evidence (`web_search`, `web_fetch`, `inspect_source`)**:
   - Search each subject independently so neither side is under-researched.
   - Prefer primary documentation and reproducible benchmarks over marketing summaries.
3. **Record Structured Matrix (`scratchpad`)**:
   - Maintain a `comparison_matrix` note mapping each dimension to concrete evidence and `[S#]` source IDs for every option.
   - Explicitly note where benchmarks differ in hardware, batch size, or workload assumptions.
4. **Draft Balanced Output**:
   - Include a concise Markdown comparison table followed by mechanism deep-dives, concrete tradeoffs, and "when to choose X vs Y" guidance, citing `[S#]` inline throughout.
5. **Self-Verify (`verify_citations`)**:
   - Ensure every comparative claim in the table and prose cites a valid `[S#]` source before calling `finish`.
