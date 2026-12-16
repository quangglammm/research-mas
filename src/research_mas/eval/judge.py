"""LLM-as-a-Judge rubric scoring for FinalReport outputs."""

from __future__ import annotations

from research_mas.control.controller import ControlLayer
from research_mas.llm.client import LLMClient
from research_mas.llm.prompts import build_judge_messages
from research_mas.schemas import EvalCase, FinalReport, JudgeScore


class LLMJudge:
    """Evaluates FinalReport outputs against EvalCase rubrics via ControlLayer."""

    def __init__(self, llm: LLMClient, control: ControlLayer) -> None:
        self.llm = llm
        self.control = control

    async def score(self, case: EvalCase, report: FinalReport) -> JudgeScore:
        """Score a research report against an evaluation case and return a structured JudgeScore."""
        return await self.control.call_llm_structured(
            self.llm,
            "judge",
            build_judge_messages(case, report),
            JudgeScore,
            component="eval_judge",
            step_name=f"judge_{case.case_id}",
        )
