"""Request and response Pydantic schemas for the research-mas REST/SSE API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from research_mas.schemas import (
    EvalReport,
    FailureRecord,
    HITLDecisionType,
    HITLGateType,
    InterruptRequest,
    KnowledgeEntry,
    RunState,
    TraceEvent,
    TraceSummary,
)


class CreateRunRequest(BaseModel):
    """Payload to start a new research run."""

    query: str = Field(min_length=1)
    mode: Literal["auto", "single", "agentic"] = "auto"
    use_mock: bool | None = None
    hitl_enabled: bool = False
    hitl_gates: list[HITLGateType] | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_rounds: int | None = Field(default=None, ge=1)
    max_single_steps: int | None = Field(default=None, ge=1)
    run_id: str | None = None


class RunStartedResponse(BaseModel):
    """Response returned when a background run is launched or resumed."""

    run_id: str
    status: str
    query: str
    mode: str


class HITLDecisionRequest(BaseModel):
    """Payload to resolve a live or checkpointed HITL interrupt."""

    interrupt_id: str | None = None
    decision: HITLDecisionType
    feedback: str = ""
    modifications: dict[str, Any] = Field(default_factory=dict)


class ResumeRunRequest(BaseModel):
    """Payload to resume a checkpointed run."""

    decision: HITLDecisionType | None = None
    feedback: str = ""
    modifications: dict[str, Any] = Field(default_factory=dict)
    hitl_enabled: bool | None = None
    hitl_gates: list[HITLGateType] | None = None


class KillRunRequest(BaseModel):
    """Optional payload when triggering the per-run kill switch."""

    reason: str = "Killed via UI"


class RunListItem(BaseModel):
    """Compact summary entry for the runs list."""

    run_id: str
    query: str
    stage: str
    mode: str | None = None
    active: bool = False
    updated_at: str = ""
    total_tokens: int = 0
    cost_usd: float = 0.0
    citation_coverage: float | None = None


class RunDetailResponse(BaseModel):
    """Full run inspection payload combining RunState, traces, summary, and failures."""

    state: RunState
    active: bool = False
    events: list[TraceEvent] = Field(default_factory=list)
    trace_summary: TraceSummary
    failures: list[FailureRecord] = Field(default_factory=list)
    pending_interrupts: list[InterruptRequest] = Field(default_factory=list)


class SkillInfoResponse(BaseModel):
    """Skill metadata returned to the UI."""

    name: str
    description: str
    instructions: str
    tags: list[str] = Field(default_factory=list)
    path: str = ""


class ToolInfoResponse(BaseModel):
    """Tool metadata returned to the UI."""

    name: str
    description: str
    risk_level: str
    cacheable: bool
    args_schema: dict[str, Any] = Field(default_factory=dict)
    assigned_roles: list[str] = Field(default_factory=list)


class ToolsCatalogResponse(BaseModel):
    """Registered tools and role policies."""

    tools: list[ToolInfoResponse]
    policies: dict[str, list[str]]


class KnowledgeSearchResponse(BaseModel):
    """Response for cross-run knowledge queries."""

    query: str
    total_count: int
    entries: list[KnowledgeEntry]


class EvalListItem(BaseModel):
    """Summary entry for a saved EvalReport JSON."""

    eval_id: str
    created_at: str
    arms: list[str]
    case_count: int
    arm_summaries: dict[str, dict[str, Any]]
    failure_counts: dict[str, int]


class EvalDetailResponse(BaseModel):
    """Wrapper returning a full EvalReport."""

    report: EvalReport
