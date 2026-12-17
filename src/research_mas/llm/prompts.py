"""Pure prompt builder functions returning list[LLMMessage] for all agent roles."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from research_mas.llm.client import LLMMessage
from research_mas.schemas import (
    AnswerDraft,
    EvalCase,
    ExecutionMode,
    FinalReport,
    KnowledgeEntry,
    PlanStep,
    ResearchPlan,
    RoundState,
    SourceDocument,
    SubagentBrief,
    SubagentFindings,
)


def _truncate(text: str, limit: int = 1200) -> str:
    """Truncate long strings cleanly for prompt inclusion."""
    stripped = text.strip()
    if len(stripped) <= limit:
        return stripped
    return stripped[: limit - 3] + "..."


def _format_history(history_steps: list[str]) -> str:
    """Format prior ReAct steps for agent prompts."""
    if not history_steps:
        return "(none yet)"
    return "\n".join(
        f"{idx + 1}. {_truncate(step, 800)}" for idx, step in enumerate(history_steps)
    )


def _format_knowledge(entries: list[KnowledgeEntry]) -> str:
    """Format recalled KnowledgeEntry records for orchestrator and synthesizer prompts."""
    if not entries:
        return "(none)"
    lines: list[str] = []
    for idx, entry in enumerate(entries, start=1):
        lines.append(
            f"{idx}. Claim: {entry.claim} | Evidence: {_truncate(entry.evidence, 240)} "
            f"| Source: {entry.source_title or entry.source_url} ({entry.source_url}) "
            f"| Confidence: {entry.confidence:.2f}"
        )
    return "\n".join(lines)


def _format_rounds(rounds: list[RoundState]) -> str:
    """Format previous RoundState objects into a concise summary."""
    if not rounds:
        return "(no previous rounds)"
    sections: list[str] = []
    for rnd in rounds:
        lines = [f"--- Round {rnd.round_idx + 1} ---"]
        for finding in rnd.findings:
            lines.append(
                f"Subagent [{finding.brief_id}] ({finding.status}) - Objective: {finding.objective}"
            )
            lines.append(f"  Summary: {_truncate(finding.summary, 400)}")
            for claim in finding.claims[:5]:
                src_list = ", ".join(claim.source_urls[:3]) or "none"
                lines.append(
                    f"  - Claim ({claim.confidence:.2f}): {claim.claim} [sources: {src_list}]"
                )
            if finding.open_questions:
                lines.append(
                    f"  Open questions: {'; '.join(finding.open_questions[:3])}"
                )
        if rnd.assessment is not None:
            lines.append(
                f"Assessment: sufficient={rnd.assessment.sufficient}, "
                f"coverage={rnd.assessment.coverage_score:.2f}, "
                f"gaps={rnd.assessment.gaps}"
            )
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def select_top_sources(
    sources: dict[str, SourceDocument],
    *,
    max_sources: int = 24,
    preferred_urls: set[str] | None = None,
    preferred_source_ids: set[str] | None = None,
    max_per_domain: int = 3,
) -> dict[str, SourceDocument]:
    """Rank and cap SourceDocuments to prevent synthesis/citation prompt bloat."""
    if max_sources <= 0:
        return {}
    if len(sources) <= max_sources:
        return sources

    pref_urls = preferred_urls or set()
    pref_ids = preferred_source_ids or set()

    scored: list[tuple[int, int, str, SourceDocument]] = []
    for idx, (sid, doc) in enumerate(sources.items()):
        score = 0
        if sid in pref_ids:
            score += 10
        if doc.url in pref_urls:
            score += 8
        if doc.extracted_text.strip():
            score += 5
        if doc.snippet.strip():
            score += 2
        scored.append((score, -idx, sid, doc))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

    selected: dict[str, SourceDocument] = {}
    domain_counts: dict[str, int] = {}
    deferred: list[tuple[str, SourceDocument]] = []

    for _, _, sid, doc in scored:
        if len(selected) >= max_sources:
            break
        domain = urlparse(doc.url).netloc.lower()
        if (
            domain
            and max_per_domain > 0
            and domain_counts.get(domain, 0) >= max_per_domain
        ):
            deferred.append((sid, doc))
            continue
        selected[sid] = doc
        if domain:
            domain_counts[domain] = domain_counts.get(domain, 0) + 1

    if len(selected) < max_sources:
        for sid, doc in deferred:
            if len(selected) >= max_sources:
                break
            selected[sid] = doc

    return selected


def _format_sources(
    sources: dict[str, SourceDocument], *, max_text_chars: int = 900
) -> str:
    """Format deduplicated SourceDocuments keyed by S1, S2, ... IDs."""
    if not sources:
        return "(no sources collected)"
    blocks: list[str] = []
    for sid, doc in sources.items():
        body = _truncate(
            doc.extracted_text or doc.snippet or "(no excerpt)", max_text_chars
        )
        blocks.append(f"[{sid}] {doc.title}\nURL: {doc.url}\nExcerpt: {body}")
    return "\n\n".join(blocks)


def build_classifier_messages(query: str) -> list[LLMMessage]:
    """Build messages for query complexity and execution mode classification."""
    system = (
        "You are a research routing classifier. Analyze the user's query and choose the "
        "most appropriate complexity tier and execution mode:\n"
        "- simple -> single: focused lookups or single-topic questions handled by one autonomous research agent.\n"
        "- complex -> agentic: side-by-side comparisons, architectural tradeoffs, multi-part, or deep investigations.\n"
        "Provide concise reasoning and estimated_subtasks (1-12)."
    )
    user = f"Query: {query}"
    return [
        LLMMessage(role="system", content=system),
        LLMMessage(role="user", content=user),
    ]


def _format_plan_steps(plan: list[PlanStep]) -> str:
    if not plan:
        return "(none yet)"
    return "\n".join(
        f"- [{s.status}] ({s.id}) {s.task}" + (f" — {s.notes}" if s.notes else "")
        for s in plan
    )


def _format_scratchpad_summary(scratchpad: dict[str, str]) -> str:
    if not scratchpad:
        return "(empty)"
    return "\n".join(
        f"- {k}: {_truncate(v, 300)}" for k, v in scratchpad.items()
    )


def build_single_agent_messages(
    query: str,
    history_steps: list[str],
    sources_summary: str,
    step_idx: int,
    max_steps: int,
    *,
    tools_description: str = "",
    skills_catalog: str = "",
    loaded_skills: list[str] | None = None,
    agent_plan: list[PlanStep] | None = None,
    scratchpad: dict[str, str] | None = None,
    human_feedback: list[str] | None = None,
) -> list[LLMMessage]:
    """Build messages for a standalone single-agent ReAct research step."""
    tools_block = (
        f"\nAssigned Tools:\n{tools_description}\n"
        if tools_description
        else ""
    )
    skills_block = (
        f"\nAvailable Skills (call `load_skill` to load full instructions):\n{skills_catalog}\n"
        if skills_catalog
        else ""
    )
    loaded_block = ", ".join(loaded_skills or []) or "(none)"
    system = (
        "You are an autonomous standalone research agent operating in a bounded ReAct loop. "
        "You handle the entire research task end-to-end without delegating to other agents. "
        "At each step choose one AgentAction:\n"
        "- 'search': provide `query` and `max_results` to discover relevant URLs.\n"
        "- 'fetch': provide `url` from discovered results to read full page content.\n"
        "- 'tool': invoke an assigned tool by setting `tool_name` and `tool_args` "
        "(e.g. `load_skill`, `manage_plan`, `scratchpad`, `inspect_source`, `verify_citations`, `knowledge_search`).\n"
        "- 'finish': produce the final cited answer directly by setting `title`, "
        "`answer_markdown` (clear structured Markdown with inline `[S1]`, `[S2]` source markers—do NOT write a `## References` section), "
        "`used_source_ids` (e.g. ['S1', 'S2']), `summary`, `claims` (with `source_urls`), and `open_questions`.\n"
        "Use `load_skill` and `manage_plan` when helpful, run `verify_citations` before finishing if sources were collected, "
        "and always finish on or before the final step with grounded inline `[S#]` citations."
        f"{tools_block}"
        f"{skills_block}"
    )
    feedback_block = (
        "\nHuman Guidance:\n"
        + "\n".join(f"- {fb}" for fb in human_feedback)
        + "\n"
        if human_feedback
        else ""
    )
    user = (
        f"Query: {query}\n"
        f"Step {step_idx + 1} of {max_steps}\n"
        f"Loaded Skills: {loaded_block}\n\n"
        f"Current Plan:\n{_format_plan_steps(agent_plan or [])}\n\n"
        f"Scratchpad:\n{_format_scratchpad_summary(scratchpad or {})}"
        f"{feedback_block}\n\n"
        f"Action History:\n{_format_history(history_steps)}\n\n"
        f"Sources Collected So Far:\n{sources_summary.strip() or '(none yet)'}"
    )
    return [
        LLMMessage(role="system", content=system),
        LLMMessage(role="user", content=user),
    ]


def build_orchestrator_plan_messages(
    query: str,
    recalled_knowledge: list[KnowledgeEntry],
    previous_rounds: list[RoundState],
    round_idx: int,
    max_rounds: int,
    remaining_subagents: int,
    *,
    available_tools: list[str] | None = None,
    human_feedback: list[str] | None = None,
) -> list[LLMMessage]:
    """Build messages for iterative orchestrator round planning."""
    tools_note = (
        f"\nAvailable worker tools: {', '.join(available_tools)}. "
        "You may optionally set `allowed_tools` on any SubagentBrief to scope its tools."
        if available_tools
        else ""
    )
    system = (
        "You are an iterative research orchestrator. Plan the next round of parallel "
        "search subagents to maximize evidence coverage while avoiding duplicate work. "
        "Never exceed the remaining subagent budget."
        f"{tools_note}"
    )
    feedback_block = (
        "\n\nHuman Guidance:\n" + "\n".join(f"- {fb}" for fb in human_feedback)
        if human_feedback
        else ""
    )
    user = (
        f"Query: {query}\n"
        f"Round {round_idx + 1} of {max_rounds}\n"
        f"Remaining subagents: {remaining_subagents}\n\n"
        f"Recalled Cross-Run Knowledge:\n{_format_knowledge(recalled_knowledge)}\n\n"
        f"Previous Rounds:\n{_format_rounds(previous_rounds)}"
        f"{feedback_block}"
    )
    return [
        LLMMessage(role="system", content=system),
        LLMMessage(role="user", content=user),
    ]


def build_orchestrator_assess_messages(
    query: str,
    plan: ResearchPlan,
    rounds: list[RoundState],
    round_idx: int,
    max_rounds: int,
) -> list[LLMMessage]:
    """Build messages for orchestrator evidence sufficiency assessment."""
    system = (
        "You are an orchestrator evaluating whether gathered research findings are sufficient "
        "to answer the user's query accurately and thoroughly. Identify any remaining gaps "
        "and next focus areas if another round is warranted."
    )
    criteria = (
        ", ".join(plan.done_criteria) if plan.done_criteria else "(none specified)"
    )
    user = (
        f"Query: {query}\n"
        f"Round {round_idx + 1} of {max_rounds}\n"
        f"Plan Goal: {plan.goal}\n"
        f"Done Criteria: {criteria}\n\n"
        f"Accumulated Rounds:\n{_format_rounds(rounds)}"
    )
    return [
        LLMMessage(role="system", content=system),
        LLMMessage(role="user", content=user),
    ]


def build_subagent_messages(
    brief: SubagentBrief,
    history_steps: list[str],
    step_idx: int,
    max_steps: int,
    *,
    tools_description: str = "",
    human_feedback: list[str] | None = None,
) -> list[LLMMessage]:
    """Build messages for a scoped SearchSubagent ReAct step."""
    tools_block = (
        f"\nAssigned Tools:\n{tools_description}\n"
        if tools_description
        else ""
    )
    system = (
        "You are a specialized search subagent executing a scoped research brief. "
        "Choose one AgentAction per step:\n"
        "- 'search': query web search for relevant pages.\n"
        "- 'fetch': retrieve full text of a promising URL.\n"
        "- 'tool': invoke an assigned tool by setting `tool_name` and `tool_args`.\n"
        "- 'finish': summarize findings, extracted claims with source_urls, and open_questions.\n"
        "Stay strictly within your assigned objective and finish by the final step."
        f"{tools_block}"
    )
    questions = "\n".join(f"- {q}" for q in brief.focus_questions) or "- (none)"
    queries = ", ".join(brief.suggested_queries) or "(none)"
    feedback_block = (
        "\nHuman Guidance:\n" + "\n".join(f"- {fb}" for fb in human_feedback) + "\n"
        if human_feedback
        else ""
    )
    user = (
        f"Brief ID: {brief.brief_id}\n"
        f"Objective: {brief.objective}\n"
        f"Step {step_idx + 1} of {max_steps}\n"
        f"Focus Questions:\n{questions}\n"
        f"Suggested Queries: {queries}\n"
        f"{feedback_block}\n"
        f"Action History:\n{_format_history(history_steps)}"
    )
    return [
        LLMMessage(role="system", content=system),
        LLMMessage(role="user", content=user),
    ]


def build_synthesis_messages(
    query: str,
    mode: ExecutionMode,
    findings: list[SubagentFindings],
    sources: dict[str, SourceDocument],
    recalled_knowledge: list[KnowledgeEntry] | None = None,
) -> list[LLMMessage]:
    """Build messages for AnswerDraft synthesis across gathered findings and sources."""
    system = (
        "You are an expert research synthesizer. Combine verified findings and retrieved "
        "sources into a clear, well-structured AnswerDraft with title, executive_summary, "
        "draft_markdown, key_claims, and limitations. Do not invent facts unsupported by evidence. "
        "Annotate factual claims in `draft_markdown` with canonical source IDs like [S1], [S4] from "
        "Collected Sources where supported, so downstream citation verification aligns with the exact sources relied upon. "
        "Keep `draft_markdown` concise and structured (~500-900 words, <= 4500 chars) and limit "
        "`key_claims` to 5-8 crisp, self-contained claims so the JSON response remains compact and valid."
    )
    finding_blocks: list[str] = []
    preferred_urls: set[str] = set()
    for f in findings:
        claims_txt = (
            "\n".join(
                f"  * {c.claim} (confidence={c.confidence:.2f}, urls={', '.join(c.source_urls[:3])})"
                for c in f.claims
            )
            or "  * (no structured claims)"
        )
        for c in f.claims:
            preferred_urls.update(c.source_urls)
        finding_blocks.append(
            f"[{f.brief_id}] ({f.status}) {f.objective}\n"
            f"Summary: {_truncate(f.summary, 600)}\n"
            f"Claims:\n{claims_txt}"
        )
    findings_text = (
        "\n\n".join(finding_blocks) if finding_blocks else "(no subagent findings)"
    )
    knowledge_text = _format_knowledge(recalled_knowledge or [])
    capped_sources = select_top_sources(
        sources,
        max_sources=24,
        preferred_urls=preferred_urls,
    )
    sources_text = _format_sources(capped_sources, max_text_chars=700)

    user = (
        f"Query: {query}\n"
        f"Execution Mode: {mode}\n\n"
        f"Findings:\n{findings_text}\n\n"
        f"Recalled Knowledge:\n{knowledge_text}\n\n"
        f"Collected Sources:\n{sources_text}"
    )
    return [
        LLMMessage(role="system", content=system),
        LLMMessage(role="user", content=user),
    ]


def build_citation_messages(
    query: str,
    draft: AnswerDraft,
    sources: dict[str, SourceDocument],
    *,
    preferred_urls: set[str] | None = None,
) -> list[LLMMessage]:
    """Build messages for CitationAgent verification against canonical SourceDocuments."""
    system = (
        "You are a strict citation verification agent. Annotate inline citations in `cited_markdown` "
        "with exact source IDs from Available Sources like [S1], [S4] (NOT renumbered [1], [2]; final "
        "[1]..[N] numbering is assigned deterministically afterwards). "
        "Only use valid source IDs (e.g. S1, S2) from the provided Available Sources list, and list "
        'every cited valid source ID in `used_source_ids` (e.g. ["S1", "S4"]). '
        "Verify each key claim in `claim_checks` by populating `source_ids` with the exact supporting "
        "source IDs (e.g. [\"S1\", \"S4\"]), setting `status` to 'supported', 'partially_supported', or "
        "'unsupported' based strictly on the provided excerpts, and leaving `citation_numbers` as []. "
        "Preserve the concise draft structure (<= 5000 chars), cite only relevant verified source IDs, "
        "and keep `claim_checks` focused on the listed key claims."
    )
    preferred_ids = set(re.findall(r"\b(S\d+)\b", draft.draft_markdown))
    capped_sources = select_top_sources(
        sources,
        max_sources=24,
        preferred_urls=preferred_urls,
        preferred_source_ids=preferred_ids,
    )
    claims_list = "\n".join(f"- {c}" for c in draft.key_claims) or "- (none)"
    user = (
        f"Query: {query}\n\n"
        f"Draft Title: {draft.title}\n"
        f"Executive Summary: {draft.executive_summary}\n\n"
        f"Key Claims to Verify:\n{claims_list}\n\n"
        f"Draft Markdown:\n{_truncate(draft.draft_markdown, 5000)}\n\n"
        f"Available Sources:\n{_format_sources(capped_sources, max_text_chars=900)}"
    )
    return [
        LLMMessage(role="system", content=system),
        LLMMessage(role="user", content=user),
    ]


def build_judge_messages(case: EvalCase, report: FinalReport) -> list[LLMMessage]:
    """Build messages for LLMJudge rubric scoring of a FinalReport."""
    system = (
        "You are an impartial evaluation judge scoring a research report on a 1-5 scale for "
        "relevance, completeness, factual_grounding, citation_accuracy, and coherence, plus "
        "overall_score (1.0-5.0). Identify any missing_facts and detected_issues."
    )
    key_facts = "\n".join(f"- {f}" for f in case.key_facts) or "- (none specified)"
    citations_txt = (
        "\n".join(
            f"[{c.citation_number}] {c.source_id}: {c.title} ({c.url})"
            for c in report.citations
        )
        or "(none)"
    )
    user = (
        f"Case ID: {case.case_id}\n"
        f"Query: {case.query}\n"
        f"Expected Complexity/Mode: {case.expected_complexity} / {case.expected_mode}\n"
        f"Rubric: {case.rubric or '(standard research quality rubric)'}\n"
        f"Key Facts Expected:\n{key_facts}\n\n"
        f"Actual Mode: {report.mode} | Status: {report.status} | "
        f"Citation Coverage: {report.citation_coverage:.2f}\n"
        f"Report Title: {report.title}\n"
        f"Report Markdown:\n{_truncate(report.markdown, 4500)}\n\n"
        f"Citations:\n{citations_txt}\n\n"
        f"Unsupported Claims: {report.unsupported_claims}"
    )
    return [
        LLMMessage(role="system", content=system),
        LLMMessage(role="user", content=user),
    ]
