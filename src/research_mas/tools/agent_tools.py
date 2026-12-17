"""Single-agent capability tools: skills, planning, scratchpad, source inspection, and citation verification."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from research_mas.agents.citation_verifier import (
    normalize_sid,
    verify_and_format_citations,
)
from research_mas.schemas import ClaimVerification, PlanStep, RunState, ToolRiskLevel
from research_mas.skills.registry import SkillRegistry
from research_mas.tools.base import BaseTool, ToolContext, ToolResult


class LoadSkillArgs(BaseModel):
    """Arguments for the load_skill tool."""

    name: str = Field(min_length=1, description="Name of the skill to load.")


class LoadSkillTool(BaseTool):
    """Load full workflow instructions for a registered skill on demand."""

    name = "load_skill"
    description = (
        "Load detailed workflow instructions for a named skill from the SkillRegistry."
    )
    args_schema = LoadSkillArgs
    risk_level: ToolRiskLevel = "read_only"
    cacheable = False

    def __init__(
        self,
        registry: SkillRegistry,
        state: RunState,
        *,
        on_skill_loaded: Callable[[str], None] | None = None,
    ) -> None:
        self.registry = registry
        self.state = state
        self.on_skill_loaded = on_skill_loaded

    async def execute(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        parsed = LoadSkillArgs.model_validate(args)
        skill_name = parsed.name.strip()
        if not self.registry.has(skill_name):
            available = ", ".join(self.registry.names()) or "(none)"
            return ToolResult(
                tool_name=self.name,
                data={"loaded": False, "available": self.registry.names()},
                observation=f"[load_skill] Unknown skill {skill_name!r}. Available: {available}",
                metadata={"skill_name": skill_name, "loaded": False},
            )

        spec = self.registry.get(skill_name)
        if spec.name not in self.state.loaded_skills:
            self.state.loaded_skills.append(spec.name)
        if self.on_skill_loaded is not None:
            self.on_skill_loaded(spec.name)

        observation = (
            f"[load_skill] Loaded skill '{spec.name}': {spec.description}\n"
            f"Instructions:\n{spec.instructions}"
        )
        return ToolResult(
            tool_name=self.name,
            data=spec.model_dump(),
            observation=observation,
            metadata={"skill_name": spec.name, "loaded": True},
        )

    def trace_metadata(
        self, args: BaseModel, result: ToolResult | None = None
    ) -> dict[str, Any]:
        parsed = LoadSkillArgs.model_validate(args)
        return {"skill_name": parsed.name.strip()}


class PlanStepInput(BaseModel):
    """Input item for manage_plan set/add/update operations."""

    id: str | None = None
    task: str = Field(default="")
    status: Literal["pending", "in_progress", "done"] = "pending"
    notes: str = ""


class ManagePlanArgs(BaseModel):
    """Arguments for the manage_plan tool."""

    action: Literal["set", "add", "update", "list"] = Field(
        default="list",
        description="Checklist action: 'set' replaces items, 'add' appends, 'update' modifies by id, 'list' shows current plan.",
    )
    items: list[PlanStepInput] = Field(
        default_factory=list,
        description="Plan step items for set/add/update.",
    )
    step_id: str | None = Field(
        default=None,
        description="Optional step id when updating a single step.",
    )
    status: Literal["pending", "in_progress", "done"] | None = Field(
        default=None,
        description="Optional status when updating a single step by step_id.",
    )
    notes: str | None = Field(
        default=None,
        description="Optional notes when updating a single step by step_id.",
    )


def _format_plan(steps: list[PlanStep]) -> str:
    if not steps:
        return "(plan is empty)"
    lines: list[str] = []
    for step in steps:
        note = f" — {step.notes}" if step.notes else ""
        lines.append(f"- [{step.status}] ({step.id}) {step.task}{note}")
    return "\n".join(lines)


class ManagePlanTool(BaseTool):
    """Create, update, and inspect a structured research plan checklist in RunState."""

    name = "manage_plan"
    description = (
        "Manage a structured research checklist (actions: set, add, update, list)."
    )
    args_schema = ManagePlanArgs
    risk_level: ToolRiskLevel = "read_only"
    cacheable = False

    def __init__(
        self,
        state: RunState,
        *,
        on_plan_updated: Callable[[list[PlanStep]], None] | None = None,
    ) -> None:
        self.state = state
        self.on_plan_updated = on_plan_updated

    async def execute(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        parsed = ManagePlanArgs.model_validate(args)

        if parsed.action == "set":
            new_steps: list[PlanStep] = []
            for idx, item in enumerate(parsed.items, start=1):
                task = item.task.strip()
                if not task:
                    continue
                sid = (item.id or f"step_{idx}").strip()
                new_steps.append(
                    PlanStep(
                        id=sid,
                        task=task,
                        status=item.status,
                        notes=item.notes.strip(),
                    )
                )
            self.state.agent_plan = new_steps
        elif parsed.action == "add":
            existing_ids = {s.id for s in self.state.agent_plan}
            next_num = len(self.state.agent_plan) + 1
            for item in parsed.items:
                task = item.task.strip()
                if not task:
                    continue
                sid = (item.id or f"step_{next_num}").strip()
                while sid in existing_ids:
                    next_num += 1
                    sid = f"step_{next_num}"
                existing_ids.add(sid)
                next_num += 1
                self.state.agent_plan.append(
                    PlanStep(
                        id=sid,
                        task=task,
                        status=item.status,
                        notes=item.notes.strip(),
                    )
                )
        elif parsed.action == "update":
            by_id = {s.id: s for s in self.state.agent_plan}
            if parsed.step_id and parsed.step_id in by_id:
                target = by_id[parsed.step_id]
                if parsed.status is not None:
                    target.status = parsed.status
                if parsed.notes is not None:
                    target.notes = parsed.notes.strip()
            for item in parsed.items:
                if item.id and item.id in by_id:
                    target = by_id[item.id]
                    if item.task.strip():
                        target.task = item.task.strip()
                    target.status = item.status
                    if item.notes:
                        target.notes = item.notes.strip()

        if parsed.action != "list" and self.on_plan_updated is not None:
            self.on_plan_updated(self.state.agent_plan)

        formatted = _format_plan(self.state.agent_plan)
        return ToolResult(
            tool_name=self.name,
            data=[s.model_dump() for s in self.state.agent_plan],
            observation=f"[manage_plan] action={parsed.action}\n{formatted}",
            metadata={
                "action": parsed.action,
                "step_count": len(self.state.agent_plan),
            },
        )

    def trace_metadata(
        self, args: BaseModel, result: ToolResult | None = None
    ) -> dict[str, Any]:
        parsed = ManagePlanArgs.model_validate(args)
        return {"action": parsed.action, "step_count": len(self.state.agent_plan)}


class ScratchpadArgs(BaseModel):
    """Arguments for the scratchpad tool."""

    action: Literal["write", "read", "list", "delete"] = Field(
        default="list",
        description="Scratchpad operation.",
    )
    key: str = Field(default="", description="Note key for write/read/delete.")
    content: str = Field(default="", description="Note body when action='write'.")


class ScratchpadTool(BaseTool):
    """Persistent per-run working memory scratchpad for notes, metrics, and outlines."""

    name = "scratchpad"
    description = (
        "Read/write working research notes in RunState.scratchpad (actions: write, read, list, delete)."
    )
    args_schema = ScratchpadArgs
    risk_level: ToolRiskLevel = "read_only"
    cacheable = False

    def __init__(
        self,
        state: RunState,
        *,
        on_scratchpad_updated: Callable[[dict[str, str]], None] | None = None,
    ) -> None:
        self.state = state
        self.on_scratchpad_updated = on_scratchpad_updated

    async def execute(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        parsed = ScratchpadArgs.model_validate(args)
        key = parsed.key.strip()

        if parsed.action == "write":
            if not key:
                return ToolResult(
                    tool_name=self.name,
                    data=self.state.scratchpad,
                    observation="[scratchpad] write skipped: missing key.",
                )
            self.state.scratchpad[key] = parsed.content.strip()
            if self.on_scratchpad_updated is not None:
                self.on_scratchpad_updated(self.state.scratchpad)
            obs = f"[scratchpad] saved '{key}' ({len(self.state.scratchpad[key])} chars)."
        elif parsed.action == "read":
            val = self.state.scratchpad.get(key)
            if val is None:
                obs = f"[scratchpad] key '{key}' not found. Keys: {list(self.state.scratchpad.keys())}"
            else:
                obs = f"[scratchpad] {key}:\n{val}"
        elif parsed.action == "delete":
            removed = self.state.scratchpad.pop(key, None)
            if removed is not None and self.on_scratchpad_updated is not None:
                self.on_scratchpad_updated(self.state.scratchpad)
            obs = (
                f"[scratchpad] deleted '{key}'."
                if removed is not None
                else f"[scratchpad] key '{key}' not found."
            )
        else:
            if not self.state.scratchpad:
                obs = "[scratchpad] (empty)"
            else:
                summary = "\n".join(
                    f"- {k} ({len(v)} chars): {v[:120]}"
                    for k, v in self.state.scratchpad.items()
                )
                obs = f"[scratchpad] keys ({len(self.state.scratchpad)}):\n{summary}"

        return ToolResult(
            tool_name=self.name,
            data=dict(self.state.scratchpad),
            observation=obs,
            metadata={
                "action": parsed.action,
                "key": key,
                "note_count": len(self.state.scratchpad),
            },
        )

    def trace_metadata(
        self, args: BaseModel, result: ToolResult | None = None
    ) -> dict[str, Any]:
        parsed = ScratchpadArgs.model_validate(args)
        return {"action": parsed.action, "key": parsed.key.strip()}


class InspectSourceArgs(BaseModel):
    """Arguments for the inspect_source tool."""

    source_id: str = Field(
        min_length=1,
        description="Canonical source ID such as 'S1' or 'S2'.",
    )
    query: str = Field(
        default="",
        description="Optional keyword filter to extract matching lines/passages.",
    )
    max_chars: int = Field(
        default=3000,
        ge=200,
        le=12000,
        description="Maximum characters to return from the source.",
    )


class InspectSourceTool(BaseTool):
    """Inspect or keyword-search the full text of a collected SourceDocument."""

    name = "inspect_source"
    description = (
        "Read or keyword-search full extracted text of a collected source (e.g. S1, S2)."
    )
    args_schema = InspectSourceArgs
    risk_level: ToolRiskLevel = "read_only"
    cacheable = False

    def __init__(self, state: RunState) -> None:
        self.state = state

    async def execute(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        parsed = InspectSourceArgs.model_validate(args)
        sid = normalize_sid(parsed.source_id)
        doc = self.state.sources.get(sid)
        if doc is None:
            available = ", ".join(self.state.sources.keys()) or "(none)"
            return ToolResult(
                tool_name=self.name,
                data=None,
                observation=f"[inspect_source] Unknown source_id {parsed.source_id!r}. Available: {available}",
                metadata={"source_id": sid, "found": False},
            )

        body = (doc.extracted_text or doc.snippet or "").strip()
        if parsed.query.strip() and body:
            terms = [t.lower() for t in parsed.query.split() if t.strip()]
            lines = body.splitlines()
            matched = [
                line for line in lines if any(term in line.lower() for term in terms)
            ]
            if matched:
                body = "\n".join(matched)

        excerpt = body[: parsed.max_chars] if body else "(no text available)"
        observation = (
            f"[inspect_source] [{doc.source_id}] {doc.title} ({doc.url})\n"
            f"{excerpt}"
        )
        return ToolResult(
            tool_name=self.name,
            data={"source_id": doc.source_id, "url": doc.url, "excerpt": excerpt},
            observation=observation,
            metadata={
                "source_id": doc.source_id,
                "found": True,
                "returned_chars": len(excerpt),
            },
        )

    def trace_metadata(
        self, args: BaseModel, result: ToolResult | None = None
    ) -> dict[str, Any]:
        parsed = InspectSourceArgs.model_validate(args)
        return {"source_id": normalize_sid(parsed.source_id), "query": parsed.query}


class VerifyCitationsArgs(BaseModel):
    """Arguments for the deterministic verify_citations self-check tool."""

    draft_markdown: str = Field(
        min_length=1,
        description="Candidate answer markdown containing inline [S#] markers.",
    )
    used_source_ids: list[str] = Field(
        default_factory=list,
        description="List of source IDs (e.g. ['S1', 'S2']) cited in the draft.",
    )
    claims: list[dict[str, Any] | str] = Field(
        default_factory=list,
        description="Optional list of key claims or ClaimVerification dicts to verify.",
    )


def _coerce_claim_checks(
    raw_claims: list[dict[str, Any] | str],
) -> list[ClaimVerification]:
    checks: list[ClaimVerification] = []
    for item in raw_claims:
        if isinstance(item, str):
            text = item.strip()
            if text:
                checks.append(
                    ClaimVerification(
                        claim=text,
                        source_ids=[],
                        status="supported",
                    )
                )
        elif isinstance(item, dict):
            claim_text = str(item.get("claim", "")).strip()
            if not claim_text:
                continue
            raw_sids = item.get("source_ids") or []
            source_ids = [str(s) for s in raw_sids if str(s).strip()]
            raw_nums = item.get("citation_numbers") or []
            cit_nums = [int(n) for n in raw_nums if isinstance(n, int)]
            status = item.get("status", "supported")
            if status not in ("supported", "partially_supported", "unsupported"):
                status = "supported"
            checks.append(
                ClaimVerification(
                    claim=claim_text,
                    source_ids=source_ids,
                    citation_numbers=cit_nums,
                    status=status,
                    note=str(item.get("note", "")),
                )
            )
    return checks


class VerifyCitationsTool(BaseTool):
    """Pure-Python deterministic citation checker allowing single agent self-verification."""

    name = "verify_citations"
    description = (
        "Deterministically verify inline [S#] citations and claims against collected sources (no LLM call)."
    )
    args_schema = VerifyCitationsArgs
    risk_level: ToolRiskLevel = "read_only"
    cacheable = False

    def __init__(self, state: RunState) -> None:
        self.state = state

    async def execute(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        parsed = VerifyCitationsArgs.model_validate(args)
        checks = _coerce_claim_checks(parsed.claims)
        verified = verify_and_format_citations(
            parsed.draft_markdown,
            parsed.used_source_ids,
            checks,
            self.state.sources,
        )

        payload = {
            "valid_citation_count": len(verified.citations),
            "cited_source_ids": [c.source_id for c in verified.citations],
            "citation_coverage": verified.citation_coverage,
            "issues": verified.issues,
            "unsupported_claims": verified.unsupported_claims,
        }
        issue_text = (
            "; ".join(verified.issues) if verified.issues else "none"
        )
        observation = (
            f"[verify_citations] verified={len(verified.citations)} source(s), "
            f"coverage={verified.citation_coverage * 100:.1f}%, "
            f"unsupported={len(verified.unsupported_claims)}, "
            f"issues={issue_text}"
        )
        return ToolResult(
            tool_name=self.name,
            data=payload,
            observation=observation,
            metadata=payload,
        )

    def trace_metadata(
        self, args: BaseModel, result: ToolResult | None = None
    ) -> dict[str, Any]:
        if result is not None and isinstance(result.data, dict):
            return {
                "valid_citation_count": result.data.get("valid_citation_count", 0),
                "citation_coverage": result.data.get("citation_coverage", 0.0),
            }
        return {}
