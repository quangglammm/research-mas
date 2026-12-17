"""Middleware and guardrails exports plus default pipeline factory."""

from __future__ import annotations

from typing import Any

from research_mas.config import AppConfig
from research_mas.llm.client import LLMClient
from research_mas.middleware.base import (
    GuardrailViolationError,
    Middleware,
    MiddlewareAction,
    MiddlewareDecision,
    MiddlewarePipeline,
)
from research_mas.middleware.guardrails import (
    GuardrailVerdict,
    HarmfulContentMiddleware,
    LLMGuardrailMiddleware,
    MemoryPoisoningGuardMiddleware,
    PIIRedactionMiddleware,
    PromptInjectionMiddleware,
    SSRFAndDomainGuardMiddleware,
    redact_pii,
)


def build_default_middleware_pipeline(
    config: AppConfig,
    *,
    tracer: Any = None,
    hitl: Any = None,
    llm: LLMClient | None = None,
    control: Any = None,
) -> MiddlewarePipeline:
    """Construct the configured MiddlewarePipeline from AppConfig.guardrails."""
    gcfg = config.guardrails
    if not gcfg.enabled:
        return MiddlewarePipeline([], tracer=tracer, hitl=hitl)

    middlewares: list[Middleware] = []
    if gcfg.enable_harmful_content_guard:
        middlewares.append(HarmfulContentMiddleware())
    if gcfg.enable_prompt_injection_guard:
        middlewares.append(
            PromptInjectionMiddleware(
                direct_action=gcfg.direct_injection_action,
                indirect_action=gcfg.injection_action,
            )
        )
    if gcfg.enable_pii_redaction:
        middlewares.append(PIIRedactionMiddleware())
    if gcfg.enable_ssrf_guard:
        middlewares.append(
            SSRFAndDomainGuardMiddleware(
                blocked_domains=gcfg.blocked_domains,
                allow_mock_local=config.use_mock,
            )
        )
    if gcfg.enable_memory_poison_guard:
        middlewares.append(MemoryPoisoningGuardMiddleware())
    if gcfg.enable_llm_classifier and llm is not None:
        middlewares.append(LLMGuardrailMiddleware(llm, control=control))

    return MiddlewarePipeline(middlewares, tracer=tracer, hitl=hitl)


__all__ = [
    "GuardrailVerdict",
    "GuardrailViolationError",
    "HarmfulContentMiddleware",
    "LLMGuardrailMiddleware",
    "MemoryPoisoningGuardMiddleware",
    "Middleware",
    "MiddlewareAction",
    "MiddlewareDecision",
    "MiddlewarePipeline",
    "PIIRedactionMiddleware",
    "PromptInjectionMiddleware",
    "SSRFAndDomainGuardMiddleware",
    "build_default_middleware_pipeline",
    "redact_pii",
]
