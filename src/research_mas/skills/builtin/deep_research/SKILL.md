---
name: deep_research
description: Systematic multi-step research workflow: plan sub-questions, search/fetch primary sources, take structured scratchpad notes, and verify citations.
tags: [research, planning, synthesis]
---

# Deep Research Workflow

Follow this disciplined workflow when investigating non-trivial or technical questions:

1. **Decompose & Plan (`manage_plan`)**:
   - Break the query into 2-4 concrete sub-questions (definitions, mechanisms, benchmarks/evidence, limitations).
   - Set your plan early so progress is tracked cleanly.
2. **Recall & Search (`knowledge_search`, `web_search`)**:
   - Check `knowledge_search` if prior verified facts may exist.
   - Run targeted `web_search` queries with specific technical keywords rather than broad natural-language sentences.
3. **Read Primary Sources (`web_fetch`, `inspect_source`)**:
   - Fetch the top authoritative pages (official docs, papers, primary engineering blogs).
   - Use `inspect_source` to read or search deep into long fetched pages without cluttering your action history.
4. **Synthesize Incrementally (`scratchpad`)**:
   - Store verified facts, metrics, and exact `[S#]` source IDs in `scratchpad` under clear keys (e.g. `mechanisms`, `benchmarks`, `caveats`).
5. **Verify & Finish (`verify_citations` -> `finish`)**:
   - Draft concise, structured Markdown with inline `[S#]` citations on every factual claim.
   - Run `verify_citations` before calling `finish` to catch dangling `[S#]` IDs or unsupported claims, then fix any gaps.
