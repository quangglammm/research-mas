"""Canonical Pydantic v2 schemas and enums shared across all modules."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

QueryComplexity = Literal["simple", "complex"]
ExecutionMode = Literal["single", "agentic"]
ToolRiskLevel = Literal["read_only", "network", "write", "high_risk"]
HITLGateType = Literal[
    "plan_approval",
    "round_escalation",
    "budget_threshold",
    "high_risk_tool",
    "guardrail_escalation",
    "low_citation",
]
HITLDecisionType = Literal["approve", "reject", "modify", "synthesize_now"]
RunStage = Literal[
    "init",
    "classified",
    "researching",
    "synthesized",
    "cited",
    "awaiting_human",
    "blocked",
    "completed",
    "failed",
    "killed",
]


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str = "") -> str:
    """Generate a compact unique identifier."""
    token = uuid4().hex[:12]
    return f"{prefix}_{token}" if prefix else token


class TokenUsage(BaseModel):
    """Cumulative token and cost accounting."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)

    def add(self, other: "TokenUsage") -> "TokenUsage":
        """Return a new TokenUsage summing self and other."""
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cost_usd=round(self.cost_usd + other.cost_usd, 8),
        )

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return self.add(other)


class ResearchRequest(BaseModel):
    """Input request for a research run."""

    query: str = Field(min_length=1)
    run_id: str = Field(default_factory=lambda: new_id("run"))
    mode_override: ExecutionMode | None = None


class ClassificationResult(BaseModel):
    """Output of the query classifier or mode override."""

    complexity: QueryComplexity
    mode: ExecutionMode
    reasoning: str
    estimated_subtasks: int = Field(default=1, ge=1, le=12)
    source: Literal["classifier", "override"] = "classifier"


class SearchResultItem(BaseModel):
    """A single search engine hit."""

    title: str
    url: str
    snippet: str = ""
    rank: int = 0


class FetchedPage(BaseModel):
    """Extracted content from a fetched web page."""

    url: str
    title: str = ""
    content: str = ""
    status_code: int = 200
    content_type: str = "text/html"
    truncated: bool = False


class SourceDocument(BaseModel):
    """Canonical deduplicated source tracked across the run."""

    source_id: str
    url: str
    title: str
    snippet: str = ""
    extracted_text: str = ""
    retrieved_by: str = ""


class ExtractedClaim(BaseModel):
    """A single factual claim extracted with supporting evidence."""

    claim: str
    evidence: str = ""
    source_urls: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)


class SubagentBrief(BaseModel):
    """Scoped task brief passed from planner/orchestrator to a search subagent."""

    brief_id: str
    objective: str
    focus_questions: list[str] = Field(default_factory=list)
    suggested_queries: list[str] = Field(default_factory=list)
    max_steps: int = Field(default=4, ge=1, le=12)
    allowed_tools: list[str] | None = None


class SubagentFindings(BaseModel):
    """Structured findings returned by a search subagent or single agent."""

    brief_id: str
    objective: str
    summary: str
    claims: list[ExtractedClaim] = Field(default_factory=list)
    sources: list[SourceDocument] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    status: Literal["ok", "partial", "failed", "budget_stopped"] = "ok"
    error: str | None = None


class ResearchPlan(BaseModel):
    """Plan produced by the fixed fan-out planner or iterative orchestrator."""

    goal: str
    strategy: str
    subtasks: list[SubagentBrief] = Field(default_factory=list)
    done_criteria: list[str] = Field(default_factory=list)


class AssessmentResult(BaseModel):
    """Orchestrator assessment of gathered evidence after a round."""

    sufficient: bool
    coverage_score: float = Field(default=0.5, ge=0.0, le=1.0)
    gaps: list[str] = Field(default_factory=list)
    next_focus: list[str] = Field(default_factory=list)
    rationale: str


class AgentAction(BaseModel):
    """ReAct step output for SearchSubagent and SingleAgentArm."""

    thought: str
    action: Literal["search", "fetch", "tool", "finish"]
    query: str | None = None
    url: str | None = None
    max_results: int = Field(default=5, ge=1, le=15)
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    title: str | None = None
    answer_markdown: str | None = None
    used_source_ids: list[str] = Field(default_factory=list)
    summary: str | None = None
    claims: list[ExtractedClaim] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


class PlanStep(BaseModel):
    """Structured checklist step tracked by an agent via manage_plan."""

    id: str = Field(min_length=1)
    task: str = Field(min_length=1)
    status: Literal["pending", "in_progress", "done"] = "pending"
    notes: str = ""


class RoundState(BaseModel):
    """Recorded state for one research round."""

    round_idx: int = Field(ge=0)
    briefs: list[SubagentBrief] = Field(default_factory=list)
    findings: list[SubagentFindings] = Field(default_factory=list)
    assessment: AssessmentResult | None = None


class KnowledgeEntry(BaseModel):
    """Verified cross-run finding stored in the SQLite FTS5 knowledge store."""

    entry_id: str = Field(default_factory=lambda: new_id("ke"))
    run_id: str
    query: str
    claim: str
    evidence: str = ""
    source_url: str
    source_title: str = ""
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    created_at: str = Field(default_factory=utc_now_iso)


class AnswerDraft(BaseModel):
    """Synthesized answer draft prior to citation verification."""

    title: str
    executive_summary: str
    draft_markdown: str
    key_claims: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class CitationItem(BaseModel):
    """A numbered reference verified against collected SourceDocuments."""

    citation_number: int = Field(ge=1)
    source_id: str
    url: str
    title: str
    supporting_excerpt: str = ""


class ClaimVerification(BaseModel):
    """Verification status of an individual claim in the synthesized report."""

    claim: str
    citation_numbers: list[int] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    status: Literal["supported", "partially_supported", "unsupported"]
    note: str = ""


class CitationAgentOutput(BaseModel):
    """Structured LLM output for the CitationAgent."""

    cited_markdown: str
    used_source_ids: list[str] = Field(default_factory=list)
    claim_checks: list[ClaimVerification] = Field(default_factory=list)


class FinalReport(BaseModel):
    """Final cited research output returned by ResearchSystem."""

    run_id: str
    query: str
    mode: ExecutionMode
    title: str
    markdown: str
    citations: list[CitationItem] = Field(default_factory=list)
    claim_checks: list[ClaimVerification] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    citation_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    sources: list[SourceDocument] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(default=0.0, ge=0.0)
    status: Literal[
        "completed",
        "partial_budget",
        "killed",
        "failed",
        "blocked",
        "awaiting_human",
    ] = "completed"
    error: str | None = None


class InterruptRequest(BaseModel):
    """Human-in-the-loop review request raised at a configured HITL gate."""

    interrupt_id: str = Field(default_factory=lambda: new_id("hitl"))
    gate: HITLGateType
    stage: str
    summary: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class InterruptResponse(BaseModel):
    """Human reviewer decision and optional guidance for an InterruptRequest."""

    interrupt_id: str
    decision: HITLDecisionType
    feedback: str = ""
    modifications: dict[str, Any] = Field(default_factory=dict)
    responded_at: str = Field(default_factory=utc_now_iso)


class HITLRecord(BaseModel):
    """Paired HITL request and resolved human response stored in RunState."""

    request: InterruptRequest
    response: InterruptResponse


class RunState(BaseModel):
    """Full checkpointable state for a research run."""

    run_id: str
    query: str
    mode_override: ExecutionMode | None = None
    stage: RunStage = "init"
    classification: ClassificationResult | None = None
    recalled_knowledge: list[KnowledgeEntry] = Field(default_factory=list)
    plan: ResearchPlan | None = None
    rounds: list[RoundState] = Field(default_factory=list)
    single_agent_findings: SubagentFindings | None = None
    loaded_skills: list[str] = Field(default_factory=list)
    agent_plan: list[PlanStep] = Field(default_factory=list)
    scratchpad: dict[str, str] = Field(default_factory=dict)
    single_agent_history: list[str] = Field(default_factory=list)
    sources: dict[str, SourceDocument] = Field(default_factory=dict)
    draft: AnswerDraft | None = None
    report: FinalReport | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    subagents_spawned: int = Field(default=0, ge=0)
    pending_interrupt: InterruptRequest | None = None
    hitl_history: list[HITLRecord] = Field(default_factory=list)
    human_feedback: list[str] = Field(default_factory=list)
    started_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    error: str | None = None


class TraceEvent(BaseModel):
    """Single JSONL trace event emitted by observability."""

    event_id: str = Field(default_factory=lambda: new_id("evt"))
    run_id: str
    timestamp: str = Field(default_factory=utc_now_iso)
    event_type: str = "trace"
    span_id: str | None = None
    parent_span_id: str | None = None
    component: str
    step_name: str
    agent_id: str = "main"
    round_idx: int | None = None
    model: str | None = None
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    status: Literal[
        "ok",
        "error",
        "skipped",
        "killed",
        "budget_exceeded",
        "blocked",
        "sanitized",
        "awaiting_human",
    ] = "ok"
    cache_hit: bool | None = None
    error_type: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TraceSummary(BaseModel):
    """Aggregated summary computed from a run's trace events."""

    run_id: str
    total_events: int
    total_llm_calls: int
    total_tool_calls: int
    cache_hits: int
    cache_hit_rate: float
    usage: TokenUsage
    total_latency_ms: float
    by_component: dict[str, dict[str, float | int]] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)


class FailureCategory(str, Enum):
    """Failure taxonomy categories for observability and evals."""

    ROUTING_ERROR = "routing_error"
    BUDGET_EXHAUSTED = "budget_exhausted"
    TIMEOUT = "timeout"
    TOOL_FAILURE = "tool_failure"
    PARSE_VALIDATION_ERROR = "parse_validation_error"
    SUBAGENT_FAILURE = "subagent_failure"
    EMPTY_OR_LOW_EVIDENCE = "empty_or_low_evidence"
    HALLUCINATED_CITATION = "hallucinated_citation"
    LOW_QUALITY_SYNTHESIS = "low_quality_synthesis"
    KILLED = "killed"
    GUARDRAIL_BLOCKED = "guardrail_blocked"


class FailureRecord(BaseModel):
    """A single classified failure instance."""

    category: FailureCategory
    severity: Literal["low", "medium", "high"]
    message: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class EvalCase(BaseModel):
    """Benchmark test case for ablation evaluations."""

    case_id: str
    query: str
    expected_complexity: QueryComplexity
    expected_mode: ExecutionMode
    key_facts: list[str] = Field(default_factory=list)
    rubric: str = ""


class JudgeScore(BaseModel):
    """Structured rubric score returned by LLMJudge."""

    relevance: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    factual_grounding: int = Field(ge=1, le=5)
    citation_accuracy: int = Field(ge=1, le=5)
    coherence: int = Field(ge=1, le=5)
    overall_score: float = Field(ge=1.0, le=5.0)
    reasoning: str
    missing_facts: list[str] = Field(default_factory=list)
    detected_issues: list[str] = Field(default_factory=list)


class EvalCaseResult(BaseModel):
    """Evaluation result for one case on one arm."""

    case_id: str
    query: str
    arm: str
    actual_mode: ExecutionMode
    classification_correct: bool | None = None
    report_status: str
    usage: TokenUsage
    latency_ms: float
    citation_coverage: float
    source_count: int
    judge_score: JudgeScore | None = None
    failures: list[FailureRecord] = Field(default_factory=list)
    run_id: str


class EvalReport(BaseModel):
    """Full evaluation and ablation comparison report."""

    eval_id: str = Field(default_factory=lambda: new_id("eval"))
    created_at: str = Field(default_factory=utc_now_iso)
    arms: list[str] = Field(default_factory=list)
    results: list[EvalCaseResult] = Field(default_factory=list)
    arm_summaries: dict[str, dict[str, Any]] = Field(default_factory=dict)
    failure_counts: dict[str, int] = Field(default_factory=dict)


def merge_sources(
    existing: dict[str, SourceDocument],
    new_sources: list[SourceDocument],
) -> dict[str, SourceDocument]:
    """Deduplicate sources by URL, assigning deterministic S1, S2, ... IDs."""
    merged = {sid: doc.model_copy(deep=True) for sid, doc in existing.items()}
    by_url: dict[str, str] = {doc.url: sid for sid, doc in merged.items()}

    next_idx = len(merged) + 1
    existing_ids = set(merged.keys())

    for doc in new_sources:
        if not doc.url:
            continue
        if doc.url in by_url:
            sid = by_url[doc.url]
            cur = merged[sid]
            # Enrich extracted_text / title if newer fetch is fuller
            if len(doc.extracted_text) > len(cur.extracted_text):
                cur.extracted_text = doc.extracted_text
            if not cur.title and doc.title:
                cur.title = doc.title
            if not cur.snippet and doc.snippet:
                cur.snippet = doc.snippet
            continue

        while f"S{next_idx}" in existing_ids:
            next_idx += 1
        sid = f"S{next_idx}"
        next_idx += 1
        existing_ids.add(sid)
        by_url[doc.url] = sid
        merged[sid] = SourceDocument(
            source_id=sid,
            url=doc.url,
            title=doc.title or doc.url,
            snippet=doc.snippet,
            extracted_text=doc.extracted_text,
            retrieved_by=doc.retrieved_by,
        )
    return merged
