"""Synthesizes subagent findings, recalled knowledge, and sources into an AnswerDraft."""

from __future__ import annotations

from research_mas.control.controller import ControlLayer
from research_mas.llm.client import LLMClient
from research_mas.llm.prompts import build_synthesis_messages
from research_mas.schemas import (
    AnswerDraft,
    ExecutionMode,
    KnowledgeEntry,
    SourceDocument,
    SubagentFindings,
)


class AnswerSynthesizer:
    """Produces a structured AnswerDraft from collected research evidence."""

    def __init__(self, llm: LLMClient, control: ControlLayer) -> None:
        self.llm = llm
        self.control = control

    async def synthesize(
        self,
        query: str,
        mode: ExecutionMode,
        findings: list[SubagentFindings],
        sources: dict[str, SourceDocument],
        recalled_knowledge: list[KnowledgeEntry] | None = None,
    ) -> AnswerDraft:
        """Synthesize verified findings and sources into an AnswerDraft."""
        return await self.control.call_llm_structured(
            self.llm,
            "synthesizer",
            build_synthesis_messages(
                query, mode, findings, sources, recalled_knowledge
            ),
            AnswerDraft,
            component="synthesizer",
            step_name="synthesize",
        )
