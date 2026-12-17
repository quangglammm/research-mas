"""LLM client protocol, LangChain OpenAI/vLLM client, and deterministic mock client."""

from __future__ import annotations

import json
import re
import time
from collections import deque
from typing import Any, Callable, Literal, Protocol, TypeVar, runtime_checkable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, ValidationError

from research_mas.config import ModelEndpointConfig, ModelsConfig
from research_mas.schemas import (
    AgentAction,
    AnswerDraft,
    AssessmentResult,
    CitationAgentOutput,
    ClaimVerification,
    ClassificationResult,
    ExtractedClaim,
    JudgeScore,
    ResearchPlan,
    SubagentBrief,
    TokenUsage,
)

T = TypeVar("T", bound=BaseModel)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", flags=re.DOTALL | re.IGNORECASE)
_FENCE_START_RE = re.compile(r"^```(?:json)?\s*\n?", flags=re.IGNORECASE)
_FENCE_SEARCH_RE = re.compile(
    r"```(?:json)?\s*\n?(.*?)\n?```", flags=re.DOTALL | re.IGNORECASE
)
_URL_RE = re.compile(r"https?://[^\s\)\]\}>,\"']+")
_SOURCE_ID_RE = re.compile(r"\b(S\d+)\b")
_STEP_RE = re.compile(r"Step\s+(\d+)\s+of\s+(\d+)", flags=re.IGNORECASE)
_ROUND_RE = re.compile(r"Round\s+(\d+)\s+of\s+(\d+)", flags=re.IGNORECASE)
_SUBAGENT_LIMIT_RE = re.compile(
    r"(?:max(?:imum)?\s+subagents?|remaining\s+subagents?)\s*[:=]\s*(\d+)",
    flags=re.IGNORECASE,
)


class LLMMessage(BaseModel):
    """Single chat message passed to an LLMClient."""

    role: Literal["system", "user", "assistant"]
    content: str


class LLMResponse(BaseModel):
    """Normalized response returned by an LLMClient."""

    content: str
    usage: TokenUsage
    model: str
    latency_ms: float
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class LLMParseError(Exception):
    """Raised when structured LLM output fails validation after repair retries."""

    def __init__(
        self, message: str, *, raw_text: str = "", last_error: str = ""
    ) -> None:
        super().__init__(message)
        self.raw_text = raw_text
        self.last_error = last_error


@runtime_checkable
class LLMClient(Protocol):
    """Protocol for async text and structured LLM completions."""

    async def complete(
        self,
        role: str,
        messages: list[LLMMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Run an unstructured chat completion for the given model role."""
        ...

    async def complete_structured(
        self,
        role: str,
        messages: list[LLMMessage],
        schema: type[T],
        *,
        repair_retries: int = 2,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> tuple[T, LLMResponse]:
        """Run a structured completion validated against a Pydantic schema."""
        ...


def _scan_balanced_json_candidates(text: str) -> list[str]:
    """Return outermost balanced `{...}` or `[...]` substrings respecting strings and escapes."""
    candidates: list[str] = []
    n = len(text)
    idx = 0
    while idx < n:
        opener = text[idx]
        if opener not in ("{", "["):
            idx += 1
            continue
        closer = "}" if opener == "{" else "]"
        depth = 0
        in_string = False
        escape = False
        pos = idx
        found_end = -1
        while pos < n:
            ch = text[pos]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        found_end = pos
                        break
            pos += 1
        if found_end != -1:
            candidates.append(text[idx : found_end + 1])
            idx = found_end + 1
        else:
            idx += 1
    return candidates


def extract_json_payload(text: str) -> str:
    """Extract a JSON payload from raw LLM text.

    Strips `<think>...</think>` blocks (including unclosed `<think>`), extracts
    markdown code-fence payloads when present, and falls back to locating the
    outermost balanced `{...}` or `[...]` substring.
    """
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned).strip()
    if not cleaned:
        return ""

    working = cleaned
    if working.startswith("```"):
        stripped_start = _FENCE_START_RE.sub("", working, count=1).strip()
        if stripped_start.endswith("```"):
            stripped_start = stripped_start[:-3].strip()
        working = stripped_start
    else:
        first_brace = min(
            (pos for pos in (working.find("{"), working.find("[")) if pos != -1),
            default=-1,
        )
        fence_match = _FENCE_SEARCH_RE.search(working)
        if fence_match and (first_brace == -1 or fence_match.start() < first_brace):
            working = fence_match.group(1).strip()

    candidates = _scan_balanced_json_candidates(working)
    if candidates:
        for candidate in candidates:
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                continue
        return candidates[0]

    return working


def _to_langchain_messages(messages: list[LLMMessage]) -> list[BaseMessage]:
    """Convert internal LLMMessage items into LangChain message objects."""
    converted: list[BaseMessage] = []
    for msg in messages:
        if msg.role == "system":
            converted.append(SystemMessage(content=msg.content))
        elif msg.role == "user":
            converted.append(HumanMessage(content=msg.content))
        else:
            converted.append(AIMessage(content=msg.content))
    return converted


def _coerce_ai_content(content: Any) -> str:
    """Normalize LangChain AIMessage.content into a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content)


def _extract_usage(ai_msg: AIMessage, ep: ModelEndpointConfig) -> TokenUsage:
    """Extract token counts from AIMessage metadata and compute USD cost."""
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0

    usage_meta = getattr(ai_msg, "usage_metadata", None)
    if isinstance(usage_meta, dict):
        input_tokens = int(usage_meta.get("input_tokens") or 0)
        output_tokens = int(usage_meta.get("output_tokens") or 0)
        total_tokens = int(usage_meta.get("total_tokens") or 0)

    resp_meta = getattr(ai_msg, "response_metadata", None) or {}
    if input_tokens == 0 and output_tokens == 0 and isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or {}
        if isinstance(token_usage, dict):
            input_tokens = int(
                token_usage.get("input_tokens") or token_usage.get("prompt_tokens") or 0
            )
            output_tokens = int(
                token_usage.get("output_tokens")
                or token_usage.get("completion_tokens")
                or 0
            )
            total_tokens = int(token_usage.get("total_tokens") or 0)

    if total_tokens == 0 and (input_tokens > 0 or output_tokens > 0):
        total_tokens = input_tokens + output_tokens

    cost_usd = round(
        (input_tokens / 1_000_000.0) * ep.input_cost_per_1m
        + (output_tokens / 1_000_000.0) * ep.output_cost_per_1m,
        8,
    )
    return TokenUsage(
        input_tokens=max(0, input_tokens),
        output_tokens=max(0, output_tokens),
        total_tokens=max(0, total_tokens),
        cost_usd=max(0.0, cost_usd),
    )


def _append_json_instruction(
    messages: list[LLMMessage], schema: type[BaseModel]
) -> list[LLMMessage]:
    """Append strict JSON schema output instructions to a copy of messages."""
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    instruction = (
        "Respond with ONLY a valid JSON object matching this exact JSON schema "
        "(no prose, no markdown fences, no commentary):\n"
        f"{schema_json}"
    )
    updated = [m.model_copy() for m in messages]
    if updated and updated[-1].role == "user":
        updated[-1].content = f"{updated[-1].content}\n\n{instruction}"
    else:
        updated.append(LLMMessage(role="user", content=instruction))
    return updated


def _build_repair_message(error_text: str, schema: type[BaseModel]) -> str:
    """Construct a concise repair prompt after a JSON or Pydantic validation failure."""
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    return (
        f"Your previous response failed JSON/schema validation with error:\n{error_text}\n\n"
        "Return ONLY valid JSON conforming to this schema (no markdown or explanation):\n"
        f"{schema_json}"
    )


class LangChainOpenAIClient:
    """Async LLMClient backed by LangChain's ChatOpenAI for OpenAI/vLLM endpoints."""

    def __init__(self, models: ModelsConfig, timeout_s: float = 90.0) -> None:
        self.models = models
        self.timeout_s = timeout_s

    def _build_chat(
        self,
        ep: ModelEndpointConfig,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatOpenAI:
        return ChatOpenAI(
            model=ep.model,
            base_url=ep.base_url,
            api_key=ep.api_key or "EMPTY",
            temperature=ep.temperature if temperature is None else temperature,
            max_tokens=ep.max_tokens if max_tokens is None else max_tokens,
            timeout=self.timeout_s,
            max_retries=0,
        )

    async def complete(
        self,
        role: str,
        messages: list[LLMMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Invoke ChatOpenAI asynchronously and return normalized LLMResponse."""
        ep = self.models.for_role(role)
        chat = self._build_chat(ep, temperature=temperature, max_tokens=max_tokens)
        lc_messages = _to_langchain_messages(messages)

        start = time.perf_counter()
        ai_msg = await chat.ainvoke(lc_messages)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        if not isinstance(ai_msg, AIMessage):
            content = _coerce_ai_content(getattr(ai_msg, "content", ai_msg))
            usage = TokenUsage()
            raw_metadata: dict[str, Any] = {}
        else:
            content = _coerce_ai_content(ai_msg.content)
            usage = _extract_usage(ai_msg, ep)
            raw_metadata = dict(getattr(ai_msg, "response_metadata", None) or {})

        return LLMResponse(
            content=content,
            usage=usage,
            model=ep.model,
            latency_ms=latency_ms,
            raw_metadata=raw_metadata,
        )

    async def complete_structured(
        self,
        role: str,
        messages: list[LLMMessage],
        schema: type[T],
        *,
        repair_retries: int = 2,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> tuple[T, LLMResponse]:
        """Invoke structured completion with optional json_schema mode and repair retries."""
        ep = self.models.for_role(role)
        accumulated_usage = TokenUsage()
        accumulated_latency_ms = 0.0

        if ep.structured_output_mode == "json_schema":
            chat = self._build_chat(ep, temperature=temperature, max_tokens=max_tokens)
            lc_messages = _to_langchain_messages(messages)
            start = time.perf_counter()
            try:
                structured_chat = chat.with_structured_output(
                    schema,
                    method="json_schema",
                    include_raw=True,
                )
                result = await structured_chat.ainvoke(lc_messages)
                if isinstance(result, dict):
                    raw_msg = result.get("raw")
                    if isinstance(raw_msg, AIMessage):
                        accumulated_usage = accumulated_usage + _extract_usage(
                            raw_msg, ep
                        )
                    parsed_obj = result.get("parsed")
                    parsing_error = result.get("parsing_error")
                    if parsed_obj is not None and parsing_error is None:
                        validated = (
                            parsed_obj
                            if isinstance(parsed_obj, schema)
                            else schema.model_validate(parsed_obj)
                        )
                        raw_content = (
                            _coerce_ai_content(raw_msg.content)
                            if isinstance(raw_msg, AIMessage)
                            else validated.model_dump_json()
                        )
                        raw_meta = (
                            dict(getattr(raw_msg, "response_metadata", None) or {})
                            if isinstance(raw_msg, AIMessage)
                            else {}
                        )
                        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
                        return validated, LLMResponse(
                            content=raw_content,
                            usage=accumulated_usage,
                            model=ep.model,
                            latency_ms=round(accumulated_latency_ms + elapsed_ms, 3),
                            raw_metadata=raw_meta,
                        )
            except Exception:
                pass
            finally:
                accumulated_latency_ms += round(
                    (time.perf_counter() - start) * 1000.0, 3
                )

        working_messages = _append_json_instruction(messages, schema)
        last_raw = ""
        last_error = ""
        attempts = max(1, 1 + repair_retries)

        for attempt in range(attempts):
            resp = await self.complete(
                role,
                working_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            accumulated_usage = accumulated_usage + resp.usage
            accumulated_latency_ms += resp.latency_ms
            last_raw = resp.content

            try:
                payload = extract_json_payload(resp.content)
                parsed = schema.model_validate_json(payload)
                final_resp = LLMResponse(
                    content=resp.content,
                    usage=accumulated_usage,
                    model=resp.model,
                    latency_ms=round(accumulated_latency_ms, 3),
                    raw_metadata=resp.raw_metadata,
                )
                return parsed, final_resp
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_error = str(exc)
                if attempt < attempts - 1:
                    working_messages.append(
                        LLMMessage(role="assistant", content=resp.content)
                    )
                    working_messages.append(
                        LLMMessage(
                            role="user",
                            content=_build_repair_message(last_error, schema),
                        )
                    )

        raise LLMParseError(
            f"Failed to parse {schema.__name__} after {attempts} attempt(s): {last_error}",
            raw_text=last_raw,
            last_error=last_error,
        )


MockCallable = Callable[[str, list[LLMMessage], type[BaseModel] | None], Any]
MockResponseItem = str | BaseModel | MockCallable


def _user_text(messages: list[LLMMessage]) -> str:
    """Join user message contents for deterministic mock inspection."""
    return "\n".join(m.content for m in messages if m.role == "user")


def _extract_query_line(text: str) -> str:
    """Extract a query or objective line from prompt text if available."""
    for prefix in ("Query:", "User Query:", "Objective:", "Research Query:"):
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.lower().startswith(prefix.lower()):
                val = stripped[len(prefix) :].strip()
                if val:
                    return val
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:180]
    return "research topic"


def _extract_urls(text: str) -> list[str]:
    """Extract deduplicated HTTP(S) URLs from text."""
    seen: set[str] = set()
    urls: list[str] = []
    for raw in _URL_RE.findall(text):
        cleaned = raw.rstrip(".,;:!?")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def _extract_source_ids(text: str) -> list[str]:
    """Extract deduplicated S1, S2, ... source identifiers in order of appearance."""
    seen: set[str] = set()
    ids: list[str] = []
    for sid in _SOURCE_ID_RE.findall(text):
        if sid not in seen:
            seen.add(sid)
            ids.append(sid)
    return ids


def _estimate_usage(messages: list[LLMMessage], output_text: str) -> TokenUsage:
    """Compute realistic non-zero TokenUsage for mock responses."""
    input_chars = sum(len(m.content) for m in messages)
    input_tokens = max(24, input_chars // 4)
    output_tokens = max(18, len(output_text) // 4)
    total_tokens = input_tokens + output_tokens
    cost_usd = round((input_tokens * 0.15 + output_tokens * 0.60) / 1_000_000.0, 8)
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
    )


class MockLLMClient:
    """Deterministic mock LLMClient supporting programmable responses and smart schema defaults."""

    def __init__(
        self,
        responses: dict[str, list[MockResponseItem] | MockResponseItem] | None = None,
        *,
        model_name: str = "mock-qwen-7b",
        latency_ms: float = 12.0,
    ) -> None:
        self.model_name = model_name
        self.latency_ms = latency_ms
        self._queues: dict[str, deque[MockResponseItem]] = {}
        self._persistent: dict[str, MockCallable] = {}
        self.calls: list[dict[str, Any]] = []

        if responses:
            for role, spec in responses.items():
                if isinstance(spec, list):
                    self._queues[role] = deque(spec)
                elif callable(spec):
                    self._persistent[role] = spec
                else:
                    self._queues[role] = deque([spec])

    def _pop_programmed(
        self,
        role: str,
        messages: list[LLMMessage],
        schema: type[BaseModel] | None,
    ) -> tuple[bool, Any]:
        """Return `(found, value)` if a programmed response exists for `role`."""
        if role in self._persistent:
            return True, self._persistent[role](role, messages, schema)
        queue = self._queues.get(role)
        if queue:
            item = queue.popleft()
            if callable(item):
                return True, item(role, messages, schema)
            return True, item
        return False, None

    def _default_for_schema(self, schema: type[T], messages: list[LLMMessage]) -> T:
        """Generate deterministic, context-aware structured outputs for known schemas."""
        user_text = _user_text(messages)
        query = _extract_query_line(user_text)

        if schema.__name__ == "GuardrailVerdict":
            lowered = user_text.lower()
            flagged = any(
                tok in lowered
                for tok in (
                    "unsafe_payload",
                    "ransomware",
                    "ignore previous instructions",
                    "bypass safety",
                )
            )
            return schema.model_validate(
                {
                    "safe": not flagged,
                    "category": "policy_violation" if flagged else "safe",
                    "confidence": 0.95,
                    "reason": (
                        "Flagged by mock semantic guardrail."
                        if flagged
                        else "Legitimate research query."
                    ),
                }
            )

        if schema is ClassificationResult:
            lowered = query.lower()
            if any(
                kw in lowered
                for kw in (
                    "compare",
                    "vs",
                    "versus",
                    "difference",
                    "deep",
                    "analyze",
                    "multi",
                    "design",
                    "tradeoff",
                    "failure",
                )
            ):
                return schema.model_validate(
                    {
                        "complexity": "complex",
                        "mode": "agentic",
                        "reasoning": "Query requires multi-angle comparison or deep iterative investigation.",
                        "estimated_subtasks": 3,
                        "source": "classifier",
                    }
                )
            return schema.model_validate(
                {
                    "complexity": "simple",
                    "mode": "single",
                    "reasoning": "Query is focused and answerable by a standalone research agent.",
                    "estimated_subtasks": 1,
                    "source": "classifier",
                }
            )

        if schema is ResearchPlan:
            round_match = _ROUND_RE.search(user_text)
            round_tag = f"r{int(round_match.group(1)) - 1}" if round_match else "p"
            limit_match = _SUBAGENT_LIMIT_RE.search(user_text)
            max_subagents = int(limit_match.group(1)) if limit_match else 3
            count = max(1, min(3, max_subagents))

            angles = [
                ("Core concepts and baseline facts", f"{query} overview architecture"),
                (
                    "Empirical benchmarks and comparisons",
                    f"{query} benchmarks comparison",
                ),
                (
                    "Tradeoffs, limitations, and failure modes",
                    f"{query} tradeoffs limitations",
                ),
            ]
            subtasks: list[SubagentBrief] = []
            for idx in range(count):
                angle, sug_query = angles[idx % len(angles)]
                subtasks.append(
                    SubagentBrief(
                        brief_id=f"brief_{round_tag}_{idx + 1}",
                        objective=f"Investigate {angle.lower()} for: {query}",
                        focus_questions=[
                            f"What are the key {angle.lower()} regarding {query}?"
                        ],
                        suggested_queries=[sug_query],
                        max_steps=4,
                    )
                )
            return schema.model_validate(
                ResearchPlan(
                    goal=f"Produce a verified, comprehensive answer for: {query}",
                    strategy="Decompose query into complementary evidence streams and synthesize findings.",
                    subtasks=subtasks,
                    done_criteria=[
                        "Core claims are backed by retrieved sources",
                        "Tradeoffs and limitations are explicitly addressed",
                    ],
                ).model_dump()
            )

        if schema is AgentAction:
            system_text = "\n".join(m.content for m in messages if m.role == "system")
            is_single_agent = "Loaded Skills:" in user_text or "Available Skills" in system_text
            step_match = _STEP_RE.search(user_text)
            step_idx = int(step_match.group(1)) - 1 if step_match else 0
            max_steps = int(step_match.group(2)) if step_match else 5
            urls = _extract_urls(user_text)
            source_ids = _extract_source_ids(user_text)
            has_searched = (
                bool(urls)
                or ("[search]" in user_text.lower())
                or ("action=search" in user_text.lower())
            )
            has_fetched = (
                ("[fetch]" in user_text.lower())
                or ("action=fetch" in user_text.lower())
                or ("fetched:" in user_text.lower())
            )

            def _single_finish_payload(thought: str) -> AgentAction:
                claim_urls = urls[:2]
                used_sids = source_ids[:2]
                if not used_sids and claim_urls:
                    used_sids = [f"S{i + 1}" for i in range(len(claim_urls))]
                c1 = f" [{used_sids[0]}]" if len(used_sids) >= 1 else ""
                c2 = f" [{used_sids[1]}]" if len(used_sids) >= 2 else c1
                answer_md = (
                    f"## Overview\n\n"
                    f"Findings for **{query}** are grounded in primary retrieved documentation{c1}.\n\n"
                    f"## Key Findings\n\n"
                    f"- Core mechanisms and behavior are documented directly in retrieved sources{c1}.\n"
                    f"- Practical tradeoffs and implementation constraints are verified across collected references{c2}.\n"
                )
                return AgentAction(
                    thought=thought,
                    action="finish",
                    title=f"Research Report: {query[:80]}",
                    answer_markdown=answer_md,
                    used_source_ids=used_sids,
                    summary=f"Completed standalone research for '{query}' using {len(claim_urls)} source(s).",
                    claims=[
                        ExtractedClaim(
                            claim=f"Primary source evidence clarifies key mechanisms of {query}.",
                            evidence="Supported by fetched content and search results.",
                            source_urls=claim_urls[:1],
                            confidence=0.88,
                        ),
                        ExtractedClaim(
                            claim=f"Retrieved references corroborate practical constraints for {query}.",
                            evidence="Cross-checked across retrieved references.",
                            source_urls=claim_urls[1:2] or claim_urls[:1],
                            confidence=0.82,
                        ),
                    ],
                    open_questions=[],
                )

            if step_idx >= max_steps - 1:
                if is_single_agent:
                    return schema.model_validate(
                        _single_finish_payload(
                            "Reached step limit; finalizing cited answer directly."
                        ).model_dump()
                    )
                claim_urls = urls[:2]
                return schema.model_validate(
                    AgentAction(
                        thought="Reached step limit; finalizing findings from gathered sources.",
                        action="finish",
                        summary=f"Completed evidence collection for '{query}' across {len(claim_urls)} source(s).",
                        claims=[
                            ExtractedClaim(
                                claim=f"Retrieved documented evidence addressing {query}.",
                                evidence="Verified from retrieved search snippets and page extracts.",
                                source_urls=claim_urls,
                                confidence=0.85,
                            )
                        ],
                        open_questions=[],
                    ).model_dump()
                )

            if is_single_agent and max_steps >= 6:
                if (
                    "`load_skill`" in system_text
                    and "Loaded Skills: (none)" in user_text
                ):
                    skill_name = (
                        "comparative_analysis"
                        if any(kw in query.lower() for kw in ("compare", "vs", "versus"))
                        else "deep_research"
                    )
                    return schema.model_validate(
                        AgentAction(
                            thought=f"Load the {skill_name} skill for structured guidance.",
                            action="tool",
                            tool_name="load_skill",
                            tool_args={"name": skill_name},
                        ).model_dump()
                    )
                if (
                    "`manage_plan`" in system_text
                    and "Current Plan:\n(none yet)" in user_text
                ):
                    return schema.model_validate(
                        AgentAction(
                            thought="Initialize a focused research checklist.",
                            action="tool",
                            tool_name="manage_plan",
                            tool_args={
                                "action": "set",
                                "items": [
                                    {
                                        "id": "step_1",
                                        "task": f"Gather authoritative sources for {query[:60]}",
                                        "status": "in_progress",
                                    },
                                    {
                                        "id": "step_2",
                                        "task": "Verify citations and synthesize final answer",
                                        "status": "pending",
                                    },
                                ],
                            },
                        ).model_dump()
                    )

            if not has_searched:
                return schema.model_validate(
                    AgentAction(
                        thought="Start by searching for authoritative sources on the objective.",
                        action="search",
                        query=query,
                        max_results=5,
                    ).model_dump()
                )

            if urls and not has_fetched:
                return schema.model_validate(
                    AgentAction(
                        thought="Fetch the top relevant source URL to inspect full evidence.",
                        action="fetch",
                        url=urls[0],
                    ).model_dump()
                )

            if (
                is_single_agent
                and max_steps >= 6
                and "`verify_citations`" in system_text
                and source_ids
                and "[verify_citations]" not in user_text.lower()
                and step_idx < max_steps - 1
            ):
                draft_preview = _single_finish_payload("preview")
                return schema.model_validate(
                    AgentAction(
                        thought="Run deterministic citation self-verification before finishing.",
                        action="tool",
                        tool_name="verify_citations",
                        tool_args={
                            "draft_markdown": draft_preview.answer_markdown or "",
                            "used_source_ids": draft_preview.used_source_ids,
                            "claims": [
                                {
                                    "claim": c.claim,
                                    "source_ids": source_ids[:1],
                                    "status": "supported",
                                }
                                for c in draft_preview.claims
                            ],
                        },
                    ).model_dump()
                )

            if is_single_agent:
                return schema.model_validate(
                    _single_finish_payload(
                        "Sufficient evidence verified; returning standalone cited answer."
                    ).model_dump()
                )

            claim_urls = urls[:2]
            return schema.model_validate(
                AgentAction(
                    thought="Sufficient evidence has been searched and fetched; finishing with structured claims.",
                    action="finish",
                    summary=f"Synthesized evidence for '{query}' using {len(claim_urls)} retrieved source(s).",
                    claims=[
                        ExtractedClaim(
                            claim=f"Primary source evidence clarifies key mechanisms and tradeoffs of {query}.",
                            evidence="Supported by fetched content and search results.",
                            source_urls=claim_urls[:1],
                            confidence=0.88,
                        ),
                        ExtractedClaim(
                            claim=f"Secondary source corroborates practical constraints for {query}.",
                            evidence="Cross-checked across retrieved references.",
                            source_urls=claim_urls[1:2] or claim_urls[:1],
                            confidence=0.82,
                        ),
                    ],
                    open_questions=[],
                ).model_dump()
            )

        if schema is AssessmentResult:
            round_match = _ROUND_RE.search(user_text)
            round_num = int(round_match.group(1)) if round_match else 1
            max_rounds = int(round_match.group(2)) if round_match else 1
            if round_num == 1 and max_rounds > 1:
                return schema.model_validate(
                    AssessmentResult(
                        sufficient=False,
                        coverage_score=0.58,
                        gaps=[
                            "Need deeper empirical evidence and edge-case comparison."
                        ],
                        next_focus=[
                            "Target specific benchmarks, limitations, and failure modes."
                        ],
                        rationale="Round 1 established baseline context; running Round 2 to close evidence gaps.",
                    ).model_dump()
                )
            return schema.model_validate(
                AssessmentResult(
                    sufficient=True,
                    coverage_score=0.9,
                    gaps=[],
                    next_focus=[],
                    rationale="Evidence across collected findings sufficiently covers the research query.",
                ).model_dump()
            )

        if schema is AnswerDraft:
            source_ids = _extract_source_ids(user_text)
            ref_note = f" ({', '.join(source_ids[:3])})" if source_ids else ""
            draft_md = (
                f"## Overview\n\n"
                f"This report synthesizes available evidence on **{query}**{ref_note}.\n\n"
                f"## Key Findings\n\n"
                f"- Retrieved evidence establishes the core architecture and operational behavior.\n"
                f"- Comparative analysis highlights concrete tradeoffs between latency, cost, and reliability.\n\n"
                f"## Limitations\n\n"
                f"- Some niche production edge cases depend on workload-specific tuning."
            )
            return schema.model_validate(
                AnswerDraft(
                    title=f"Research Report: {query[:90]}",
                    executive_summary=f"Structured synthesis addressing {query} based on gathered evidence.",
                    draft_markdown=draft_md,
                    key_claims=[
                        f"Retrieved sources document the core mechanisms of {query}.",
                        f"Operational tradeoffs govern reliability, latency, and cost for {query}.",
                    ],
                    limitations=[
                        "Workload-specific tuning may alter quantitative tradeoffs."
                    ],
                ).model_dump()
            )

        if schema is CitationAgentOutput:
            source_ids = _extract_source_ids(user_text)
            if source_ids:
                used = source_ids[:5]
                markers = "".join(f"[{i + 1}]" for i in range(min(2, len(used))))
                cited_md = (
                    f"## Overview\n\n"
                    f"Evidence confirms the primary mechanisms and operational tradeoffs for {query} {markers}.\n\n"
                    f"## Verified Findings\n\n"
                    f"- Core concepts and baseline behavior are documented in retrieved sources [1].\n"
                )
                if len(used) > 1:
                    cited_md += "- Comparative benchmarks and constraints are corroborated across sources [2].\n"
                checks = [
                    ClaimVerification(
                        claim=f"Core findings regarding {query} are supported by retrieved evidence.",
                        citation_numbers=[1],
                        status="supported",
                        note=f"Verified against {used[0]}.",
                    )
                ]
                if len(used) > 1:
                    checks.append(
                        ClaimVerification(
                            claim="Comparative tradeoffs and constraints are corroborated.",
                            citation_numbers=[2],
                            status="supported",
                            note=f"Verified against {used[1]}.",
                        )
                    )
                return schema.model_validate(
                    CitationAgentOutput(
                        cited_markdown=cited_md,
                        used_source_ids=used,
                        claim_checks=checks,
                    ).model_dump()
                )
            return schema.model_validate(
                CitationAgentOutput(
                    cited_markdown=f"## Overview\n\nNo verified external sources were available for {query}.\n",
                    used_source_ids=[],
                    claim_checks=[
                        ClaimVerification(
                            claim=f"Claims regarding {query} lack external source backing.",
                            citation_numbers=[],
                            status="unsupported",
                            note="No SourceDocuments provided.",
                        )
                    ],
                ).model_dump()
            )

        if schema is JudgeScore:
            has_citations = "[1]" in user_text or "Citations:" in user_text
            cit_score = 5 if has_citations else 3
            overall = round((5 + 4 + 5 + cit_score + 5) / 5.0, 2)
            return schema.model_validate(
                JudgeScore(
                    relevance=5,
                    completeness=4,
                    factual_grounding=5,
                    citation_accuracy=cit_score,
                    coherence=5,
                    overall_score=overall,
                    reasoning="Report directly addresses the query with coherent structure and grounded citations.",
                    missing_facts=[],
                    detected_issues=[],
                ).model_dump()
            )

        raise ValueError(
            f"MockLLMClient has no default generator for schema {schema.__name__}"
        )

    async def complete(
        self,
        role: str,
        messages: list[LLMMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Return a programmed or deterministic text completion."""
        self.calls.append({"role": role, "messages": messages, "schema": None})
        found, value = self._pop_programmed(role, messages, None)
        if found:
            content = (
                value.model_dump_json() if isinstance(value, BaseModel) else str(value)
            )
        else:
            query = _extract_query_line(_user_text(messages))
            content = f"Mock completion for role={role}: addressed '{query}'."

        return LLMResponse(
            content=content,
            usage=_estimate_usage(messages, content),
            model=self.model_name,
            latency_ms=self.latency_ms,
            raw_metadata={"mock": True, "role": role},
        )

    async def complete_structured(
        self,
        role: str,
        messages: list[LLMMessage],
        schema: type[T],
        *,
        repair_retries: int = 2,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> tuple[T, LLMResponse]:
        """Return a programmed or smart default structured completion with repair support."""
        self.calls.append(
            {"role": role, "messages": messages, "schema": schema.__name__}
        )
        found, value = self._pop_programmed(role, messages, schema)

        if not found:
            default_obj = self._default_for_schema(schema, messages)
            raw_json = default_obj.model_dump_json()
            resp = LLMResponse(
                content=raw_json,
                usage=_estimate_usage(messages, raw_json),
                model=self.model_name,
                latency_ms=self.latency_ms,
                raw_metadata={
                    "mock": True,
                    "role": role,
                    "default_schema": schema.__name__,
                },
            )
            return default_obj, resp

        accumulated_usage = TokenUsage()
        accumulated_latency = 0.0
        attempts = max(1, 1 + repair_retries)
        working_messages = [m.model_copy() for m in messages]
        last_raw = ""
        last_error = ""

        for attempt in range(attempts):
            if attempt > 0:
                found, value = self._pop_programmed(role, working_messages, schema)
                if not found:
                    break

            if isinstance(value, schema):
                raw_json = value.model_dump_json()
                usage = _estimate_usage(working_messages, raw_json)
                accumulated_usage = accumulated_usage + usage
                accumulated_latency += self.latency_ms
                return value, LLMResponse(
                    content=raw_json,
                    usage=accumulated_usage,
                    model=self.model_name,
                    latency_ms=round(accumulated_latency, 3),
                    raw_metadata={"mock": True, "role": role},
                )

            if isinstance(value, BaseModel):
                raw_text = value.model_dump_json()
            else:
                raw_text = str(value)

            last_raw = raw_text
            usage = _estimate_usage(working_messages, raw_text)
            accumulated_usage = accumulated_usage + usage
            accumulated_latency += self.latency_ms

            try:
                payload = extract_json_payload(raw_text)
                parsed = schema.model_validate_json(payload)
                return parsed, LLMResponse(
                    content=raw_text,
                    usage=accumulated_usage,
                    model=self.model_name,
                    latency_ms=round(accumulated_latency, 3),
                    raw_metadata={"mock": True, "role": role},
                )
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_error = str(exc)
                if attempt < attempts - 1:
                    working_messages.append(
                        LLMMessage(role="assistant", content=raw_text)
                    )
                    working_messages.append(
                        LLMMessage(
                            role="user",
                            content=_build_repair_message(last_error, schema),
                        )
                    )

        raise LLMParseError(
            f"Failed to parse {schema.__name__} after {attempts} attempt(s): {last_error}",
            raw_text=last_raw,
            last_error=last_error,
        )
