"""LLM client abstractions, implementations, and prompt builders."""

from research_mas.llm.client import (
    LangChainOpenAIClient,
    LLMClient,
    LLMMessage,
    LLMParseError,
    LLMResponse,
    MockLLMClient,
    extract_json_payload,
)
from research_mas.llm.prompts import (
    build_citation_messages,
    build_classifier_messages,
    build_judge_messages,
    build_orchestrator_assess_messages,
    build_orchestrator_plan_messages,
    build_pipeline_plan_messages,
    build_single_agent_messages,
    build_subagent_messages,
    build_synthesis_messages,
    select_top_sources,
)

__all__ = [
    "LLMClient",
    "LLMMessage",
    "LLMParseError",
    "LLMResponse",
    "LangChainOpenAIClient",
    "MockLLMClient",
    "extract_json_payload",
    "build_citation_messages",
    "build_classifier_messages",
    "build_judge_messages",
    "build_orchestrator_assess_messages",
    "build_orchestrator_plan_messages",
    "build_pipeline_plan_messages",
    "build_single_agent_messages",
    "build_subagent_messages",
    "build_synthesis_messages",
    "select_top_sources",
]
