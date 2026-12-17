"""Iterative agentic orchestrator execution arm."""

from __future__ import annotations

import asyncio

from research_mas.agents.subagent import (
    SearchSubagent,
    apply_plan_decision,
    normalize_briefs,
)
from research_mas.control.budget import BudgetExceededError
from research_mas.control.controller import ControlLayer
from research_mas.control.kill_switch import KillSwitchError
from research_mas.hitl.manager import HITLManager, HumanInterruptError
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
        *,
        hitl: HITLManager | None = None,
        available_worker_tools: list[str] | None = None,
    ) -> None:
        self.llm = llm
        self.subagent = subagent
        self.control = control
        self.checkpoints = checkpoints
        self.knowledge_store = knowledge_store
        self.hitl = hitl
        self.available_worker_tools = available_worker_tools

    def _budget_usage_ratio(self) -> float:
        snap = self.control.budget.snapshot()
        cfg = self.control.config
        token_ratio = (
            snap.total_tokens / cfg.max_total_tokens if cfg.max_total_tokens > 0 else 0.0
        )
        cost_ratio = (
            snap.cost_usd / cfg.max_cost_usd if cfg.max_cost_usd > 0 else 0.0
        )
        return max(token_ratio, cost_ratio)

    async def _check_post_round_gates(
        self,
        state: RunState,
        round_state: RoundState,
        round_idx: int,
        max_rounds: int,
    ) -> bool:
        """Evaluate budget_threshold and round_escalation HITL gates; return True to stop rounds."""
        if self.hitl is None or (round_idx + 1) >= max_rounds:
            return False
        assert round_state.assessment is not None

        budget_iid = f"budget_r{round_idx}"
        usage_ratio = self._budget_usage_ratio()
        if (
            self.hitl.find_resolved(state, budget_iid) is not None
            or (
                self.hitl.is_gate_enabled("budget_threshold")
                and usage_ratio >= self.hitl.config.budget_threshold_ratio
            )
        ):
            budget_resp = await self.hitl.request_review(
                state,
                gate="budget_threshold",
                stage=f"orchestrator_budget_r{round_idx}",
                summary=(
                    f"Budget usage reached {usage_ratio * 100:.0f}% after Round "
                    f"{round_idx + 1}; continue to next round?"
                ),
                payload={
                    "round": round_idx + 1,
                    "usage_ratio": round(usage_ratio, 4),
                    "usage": self.control.budget.snapshot().model_dump(),
                },
                interrupt_id=budget_iid,
            )
            if budget_resp is not None:
                if budget_resp.decision == "reject":
                    raise KillSwitchError(
                        f"Human rejected continuation at budget gate: {budget_resp.feedback or 'rejected'}"
                    )
                if budget_resp.decision == "synthesize_now":
                    return True

        round_iid = f"round_r{round_idx}"
        round_resp = await self.hitl.request_review(
            state,
            gate="round_escalation",
            stage=f"orchestrator_round_r{round_idx}",
            summary=(
                f"Round {round_idx + 1} assessment not yet sufficient "
                f"(coverage={round_state.assessment.coverage_score:.2f}); run Round {round_idx + 2}?"
            ),
            payload={
                "round": round_idx + 1,
                "coverage_score": round_state.assessment.coverage_score,
                "gaps": round_state.assessment.gaps,
                "next_focus": round_state.assessment.next_focus,
            },
            interrupt_id=round_iid,
        )
        if round_resp is not None:
            if round_resp.decision == "reject":
                raise KillSwitchError(
                    f"Human rejected round escalation: {round_resp.feedback or 'rejected'}"
                )
            if round_resp.decision == "synthesize_now":
                return True
        return False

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
                        if round_idx == len(state.rounds) - 1:
                            if await self._check_post_round_gates(
                                state, round_state, round_idx, max_rounds
                            ):
                                break
                        continue
                else:
                    if self.control.remaining_subagents() <= 0:
                        break
                    round_state = await self._plan_round(state, round_idx, max_rounds)

                if self.hitl is not None and not round_state.findings:
                    resp = await self.hitl.request_review(
                        state,
                        gate="plan_approval",
                        stage=f"orchestrator_plan_r{round_idx}",
                        summary=(
                            f"Approve Round {round_idx + 1} plan "
                            f"({len(round_state.briefs)} subtask(s))"
                        ),
                        payload={
                            "round": round_idx + 1,
                            "goal": state.plan.goal if state.plan else state.query,
                            "subtasks": [b.model_dump() for b in round_state.briefs],
                        },
                        interrupt_id=f"plan_r{round_idx}",
                    )
                    if state.plan is not None:
                        outcome = apply_plan_decision(
                            state.plan, resp, f"brief_r{round_idx}"
                        )
                        round_state.briefs = list(state.plan.subtasks)
                        self.checkpoints.save(state)
                        if outcome == "synthesize_now":
                            break

                await self._execute_round_briefs(state, round_state, round_idx)
                assessment = await self._assess_round(
                    state, round_state, round_idx, max_rounds
                )
                if assessment.sufficient or self.control.remaining_subagents() <= 0:
                    break

                if await self._check_post_round_gates(
                    state, round_state, round_idx, max_rounds
                ):
                    break
        except (KillSwitchError, HumanInterruptError):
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
                available_tools=self.available_worker_tools,
                human_feedback=state.human_feedback,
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

        if self.control.tracer is not None:
            for brief in pending_briefs:
                self.control.tracer.emit_lifecycle(
                    "subagent_started",
                    component="orchestrator",
                    step_name="spawn_subagent",
                    agent_id=brief.brief_id,
                    round_idx=round_idx,
                    metadata={"objective": brief.objective},
                )

        results = await asyncio.gather(
            *(
                self.subagent.run(brief, round_idx=round_idx, state=state)
                for brief in pending_briefs
            ),
            return_exceptions=True,
        )
        for res in results:
            if isinstance(res, KillSwitchError):
                raise res

        pending_interrupt: HumanInterruptError | None = None
        new_findings_by_id: dict[str, SubagentFindings] = {}
        for brief, res in zip(pending_briefs, results):
            if isinstance(res, HumanInterruptError):
                if pending_interrupt is None:
                    pending_interrupt = res
                continue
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
        if self.control.tracer is not None:
            for finding in new_findings_by_id.values():
                self.control.tracer.emit_lifecycle(
                    "subagent_finished",
                    component="orchestrator",
                    step_name="subagent_done",
                    agent_id=finding.brief_id,
                    round_idx=round_idx,
                    status="ok" if finding.status in ("ok", "partial") else "error",
                    metadata={
                        "finding_status": finding.status,
                        "source_count": len(finding.sources),
                        "claim_count": len(finding.claims),
                    },
                )
        if pending_interrupt is not None:
            raise pending_interrupt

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
