"""Iterative agentic orchestrator execution arm."""

from __future__ import annotations

import asyncio

from research_mas.agents.subagent import SearchSubagent, normalize_briefs
from research_mas.control.budget import BudgetExceededError
from research_mas.control.controller import ControlLayer
from research_mas.control.kill_switch import KillSwitchError
from research_mas.llm.client import LLMClient
from research_mas.llm.prompts import (
    build_orchestrator_assess_messages,
    build_orchestrator_plan_messages,
)
from research_mas.memory.checkpoint import CheckpointStore
from research_mas.memory.knowledge_store import KnowledgeStore
from research_mas.schemas import (
    AssessmentResult,
    ResearchPlan,
    RoundState,
    RunState,
    SourceDocument,
    SubagentBrief,
    SubagentFindings,
    merge_sources,
)


class OrchestratorArm:
    """Bounded iterative plan -> spawn -> assess research orchestrator."""

    def __init__(
        self,
        llm: LLMClient,
        subagent: SearchSubagent,
        control: ControlLayer,
        checkpoints: CheckpointStore,
        knowledge_store: KnowledgeStore,
    ) -> None:
        self.llm = llm
        self.subagent = subagent
        self.control = control
        self.checkpoints = checkpoints
        self.knowledge_store = knowledge_store

    async def run(self, state: RunState) -> list[SubagentFindings]:
        """Execute resumable multi-round orchestration with cross-run recall."""
        if not state.recalled_knowledge and len(state.rounds) == 0:
            state.recalled_knowledge = await self.knowledge_store.search(
                state.query, limit=5
            )

        max_rounds = self.control.config.max_rounds
        try:
            for round_idx in range(max_rounds):
                if round_idx < len(state.rounds):
                    round_state = state.rounds[round_idx]
                    if round_state.assessment is not None:
                        if (
                            round_state.assessment.sufficient
                            or self.control.remaining_subagents() <= 0
                        ):
                            break
                        continue
                else:
                    if self.control.remaining_subagents() <= 0:
                        break
                    round_state = await self._plan_round(state, round_idx, max_rounds)

                await self._execute_round_briefs(state, round_state, round_idx)
                assessment = await self._assess_round(
                    state, round_state, round_idx, max_rounds
                )
                if assessment.sufficient or self.control.remaining_subagents() <= 0:
                    break
        except KillSwitchError:
            raise
        except BudgetExceededError:
            state.usage = self.control.budget.snapshot()
            self.checkpoints.save(state)

        return [finding for rnd in state.rounds for finding in rnd.findings]

    async def _plan_round(
        self,
        state: RunState,
        round_idx: int,
        max_rounds: int,
    ) -> RoundState:
        remaining = self.control.remaining_subagents()
        plan = await self.control.call_llm_structured(
            self.llm,
            "orchestrator",
            build_orchestrator_plan_messages(
                query=state.query,
                recalled_knowledge=state.recalled_knowledge,
                previous_rounds=state.rounds,
                round_idx=round_idx,
                max_rounds=max_rounds,
                remaining_subagents=remaining,
            ),
            ResearchPlan,
            component="orchestrator",
            step_name="plan",
            round_idx=round_idx,
        )
        cap = max(0, self.control.remaining_subagents())
        if not plan.subtasks and cap > 0:
            fallback_steps = min(max(1, self.control.config.max_subagent_steps), 12)
            plan.subtasks = [
                SubagentBrief(
                    brief_id=f"brief_r{round_idx}_1",
                    objective=state.query,
                    focus_questions=[state.query],
                    suggested_queries=[state.query],
                    max_steps=fallback_steps,
                )
            ]
        plan.subtasks = normalize_briefs(plan.subtasks[:cap], f"brief_r{round_idx}")
        state.plan = plan
        round_state = RoundState(round_idx=round_idx, briefs=list(plan.subtasks))
        state.rounds.append(round_state)
        state.usage = self.control.budget.snapshot()
        self.checkpoints.save(state)
        return round_state

    async def _execute_round_briefs(
        self,
        state: RunState,
        round_state: RoundState,
        round_idx: int,
    ) -> None:
        briefs = list(round_state.briefs)
        finished_by_id: dict[str, SubagentFindings] = {
            finding.brief_id: finding
            for finding in round_state.findings
            if finding.status in ("ok", "partial")
        }
        pending_briefs = [
            brief for brief in briefs if brief.brief_id not in finished_by_id
        ]
        if not pending_briefs:
            return

        results = await asyncio.gather(
            *(
                self.subagent.run(brief, round_idx=round_idx)
                for brief in pending_briefs
            ),
            return_exceptions=True,
        )
        for res in results:
            if isinstance(res, KillSwitchError):
                raise res

        new_findings_by_id: dict[str, SubagentFindings] = {}
        for brief, res in zip(pending_briefs, results):
            if isinstance(res, BaseException):
                status = (
                    "budget_stopped"
                    if isinstance(res, BudgetExceededError)
                    else "failed"
                )
                new_findings_by_id[brief.brief_id] = SubagentFindings(
                    brief_id=brief.brief_id,
                    objective=brief.objective,
                    summary=f"Subagent execution failed: {res}",
                    status=status,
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

        round_state.findings = all_findings
        state.subagents_spawned = self.control.subagents_spawned
        state.usage = self.control.budget.snapshot()
        self.checkpoints.save(state)

    async def _assess_round(
        self,
        state: RunState,
        round_state: RoundState,
        round_idx: int,
        max_rounds: int,
    ) -> AssessmentResult:
        active_plan = state.plan or ResearchPlan(
            goal=state.query,
            strategy="Iterative multi-round research",
            subtasks=list(round_state.briefs),
        )
        assessment = await self.control.call_llm_structured(
            self.llm,
            "orchestrator",
            build_orchestrator_assess_messages(
                query=state.query,
                plan=active_plan,
                rounds=state.rounds,
                round_idx=round_idx,
                max_rounds=max_rounds,
            ),
            AssessmentResult,
            component="orchestrator",
            step_name="assess",
            round_idx=round_idx,
        )
        round_state.assessment = assessment
        state.usage = self.control.budget.snapshot()
        self.checkpoints.save(state)
        return assessment
