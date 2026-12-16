"""Agent roles and research execution arms."""

from __future__ import annotations

from research_mas.agents.citation import CitationAgent
from research_mas.agents.classifier import QueryClassifier
from research_mas.agents.orchestrator import OrchestratorArm
from research_mas.agents.pipeline import FixedFanOutPipelineArm
from research_mas.agents.single_agent import SingleAgentArm
from research_mas.agents.subagent import SearchSubagent
from research_mas.agents.synthesizer import AnswerSynthesizer

__all__ = [
    "AnswerSynthesizer",
    "CitationAgent",
    "FixedFanOutPipelineArm",
    "OrchestratorArm",
    "QueryClassifier",
    "SearchSubagent",
    "SingleAgentArm",
]
