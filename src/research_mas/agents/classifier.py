"""Query complexity classifier and deterministic execution mode router."""

from __future__ import annotations

from research_mas.control.controller import ControlLayer
from research_mas.llm.client import LLMClient
from research_mas.llm.prompts import build_classifier_messages
from research_mas.observability.tracer import TraceLogger
from research_mas.schemas import (
    ClassificationResult,
    ExecutionMode,
    QueryComplexity,
    ResearchRequest,
    TraceEvent,
)

_MODE_TO_COMPLEXITY: dict[ExecutionMode, QueryComplexity] = {
    "single": "simple",
    "pipeline": "compare",
    "agentic": "complex",
}

_COMPLEXITY_TO_MODE: dict[QueryComplexity, ExecutionMode] = {
    "simple": "single",
    "compare": "pipeline",
    "complex": "agentic",
}

_MODE_DEFAULT_SUBTASKS: dict[ExecutionMode, int] = {
    "single": 1,
    "pipeline": 3,
    "agentic": 3,
}


class QueryClassifier:
    """Routes incoming research queries to single, pipeline, or agentic execution."""

    def __init__(
        self,
        llm: LLMClient,
        control: ControlLayer,
        tracer: TraceLogger,
    ) -> None:
        self.llm = llm
        self.control = control
        self.tracer = tracer

    async def classify(self, request: ResearchRequest) -> ClassificationResult:
        """Classify a research query or apply an explicit mode override."""
        if request.mode_override is not None:
            mode = request.mode_override
            complexity = _MODE_TO_COMPLEXITY[mode]
            self.tracer.log(
                TraceEvent(
                    run_id=self.tracer.run_id,
                    component="classifier",
                    step_name="mode_override",
                    status="skipped",
                    metadata={"mode_override": mode},
                )
            )
            return ClassificationResult(
                complexity=complexity,
                mode=mode,
                reasoning=f"Execution mode explicitly overridden to '{mode}'.",
                estimated_subtasks=_MODE_DEFAULT_SUBTASKS[mode],
                source="override",
            )

        raw_result = await self.control.call_llm_structured(
            self.llm,
            "cheap",
            build_classifier_messages(request.query),
            ClassificationResult,
            component="classifier",
            step_name="classify",
        )
        enforced_mode = _COMPLEXITY_TO_MODE[raw_result.complexity]
        return raw_result.model_copy(
            update={
                "mode": enforced_mode,
                "source": "classifier",
            }
        )
