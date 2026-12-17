"""Fixed fan-out parallel pipeline research execution arm."""

from __future__ import annotations

import asyncio

from research_mas.agents.subagent import (
    SearchSubagent,
    apply_plan_decision,
    normalize_briefs,
)
from research_mas.control.controller import ControlLayer
from research_mas.control.kill_switch import KillSwitchError
from research_mas.hitl.manager import HITLManager, HumanInterruptError
from research_mas.llm.client import LLMClient
from research_mas.llm.prompts import build_pipeline_plan_messages
from research_mas.memory.checkpoint import CheckpointStore
from research_mas.schemas import (
    ResearchPlan,
    RoundState,
    RunState,
    SourceDocument,
    SubagentBrief,
    SubagentFindings,
    merge_sources,
)


class FixedFanOutPipelineArm:
    """Two-stage parallel pipeline: single LLM plan followed by deterministic fan-out."""

    def __init__(
        self,
        llm: LLMClient,
        subagent: SearchSubagent,
        control: ControlLayer,
        checkpoints: CheckpointStore,
        *,
        hitl: HITLManager | None = None,
        available_worker_tools: list[str] | None = None,
    ) -> None:
        self.llm = llm
        self.subagent = subagent
        self.control = control
        self.checkpoints = checkpoints
        self.hitl = hitl
        self.available_worker_tools = available_worker_tools

    async def run(self, state: RunState) -> list[SubagentFindings]:
        """Plan once (unless resumed) and dispatch parallel SearchSubagents."""
        if state.plan is None:
            remaining = self.control.remaining_subagents()
            plan = await self.control.call_llm_structured(
                self.llm,
                "orchestrator",
                build_pipeline_plan_messages(
                    state.query,
                    remaining,
                    available_tools=self.available_worker_tools,
                    human_feedback=state.human_feedback,
                ),
                ResearchPlan,
                component="pipeline",
                step_name="plan",
            )
            if not plan.subtasks:
                fallback_steps = min(max(1, self.control.config.max_subagent_steps), 12)
                plan.subtasks = [
                    SubagentBrief(
                        brief_id="brief_p_1",
                        objective=state.query,
                        focus_questions=[state.query],
                        suggested_queries=[state.query],
                        max_steps=fallback_steps,
                    )
                ]
            cap = max(0, self.control.remaining_subagents())
            plan.subtasks = normalize_briefs(plan.subtasks[:cap], "brief_p")
            state.plan = plan
            state.usage = self.control.budget.snapshot()
            self.checkpoints.save(state)

        if self.hitl is not None and not (
            state.rounds and any(f.status in ("ok", "partial") for f in state.rounds[0].findings)
        ):
            resp = await self.hitl.request_review(
                state,
                gate="plan_approval",
                stage="pipeline_plan",
                summary=f"Approve pipeline plan ({len(state.plan.subtasks)} subtask(s)): {state.plan.goal}",
                payload={
                    "goal": state.plan.goal,
                    "strategy": state.plan.strategy,
                    "subtasks": [b.model_dump() for b in state.plan.subtasks],
                },
                interrupt_id="plan_pipeline",
            )
            outcome = apply_plan_decision(state.plan, resp, "brief_p")
            self.checkpoints.save(state)
            if outcome == "synthesize_now":
                return []

        briefs = list(state.plan.subtasks)
        finished_by_id: dict[str, SubagentFindings] = {}
        if state.rounds:
            for finding in state.rounds[0].findings:
                if finding.status in ("ok", "partial"):
                    finished_by_id[finding.brief_id] = finding

        pending_briefs = [
            brief for brief in briefs if brief.brief_id not in finished_by_id
        ]
        new_findings_by_id: dict[str, SubagentFindings] = {}

        pending_interrupt: HumanInterruptError | None = None
        if pending_briefs:
            results = await asyncio.gather(
                *(
                    self.subagent.run(brief, round_idx=0, state=state)
                    for brief in pending_briefs
                ),
                return_exceptions=True,
            )
            for res in results:
                if isinstance(res, KillSwitchError):
                    raise res
            for brief, res in zip(pending_briefs, results):
                if isinstance(res, HumanInterruptError):
                    if pending_interrupt is None:
                        pending_interrupt = res
                    continue
                if isinstance(res, BaseException):
                    new_findings_by_id[brief.brief_id] = SubagentFindings(
                        brief_id=brief.brief_id,
                        objective=brief.objective,
                        summary=f"Subagent execution failed: {res}",
                        status="failed",
                        error=str(res),
                    )
                else:
                    new_findings_by_id[brief.brief_id] = res

        all_findings: list[SubagentFindings] = []
        for brief in briefs:
            if brief.brief_id in finished_by_id:
                all_findings.append(finished_by_id[brief.brief_id])
            elif brief.brief_id in new_findings_by_id:
                all_findings.append(new_findings_by_id[brief.brief_id])

        collected_sources: list[SourceDocument] = []
        for finding in all_findings:
            collected_sources.extend(finding.sources)
        if collected_sources:
            state.sources = merge_sources(state.sources, collected_sources)

        state.rounds = [RoundState(round_idx=0, briefs=briefs, findings=all_findings)]
        state.subagents_spawned = self.control.subagents_spawned
        state.usage = self.control.budget.snapshot()
        self.checkpoints.save(state)
        if pending_interrupt is not None:
            raise pending_interrupt
        return all_findings
