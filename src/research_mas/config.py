"""Application configuration models and environment loading."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from research_mas.schemas import HITLGateType


class ModelEndpointConfig(BaseModel):
    """Configuration for a single OpenAI-compatible / vLLM model tier."""

    model: str = "Qwen/Qwen2.5-7B-Instruct"
    base_url: str = "http://localhost:8000/v1"
    api_key: str = "EMPTY"
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=1)
    input_cost_per_1m: float = Field(default=0.0, ge=0.0)
    output_cost_per_1m: float = Field(default=0.0, ge=0.0)
    structured_output_mode: Literal["json_prompt", "json_schema"] = "json_prompt"


class ModelsConfig(BaseModel):
    """Role-keyed model endpoint configurations."""

    cheap: ModelEndpointConfig = Field(default_factory=ModelEndpointConfig)
    orchestrator: ModelEndpointConfig = Field(default_factory=ModelEndpointConfig)
    worker: ModelEndpointConfig = Field(default_factory=ModelEndpointConfig)
    synthesizer: ModelEndpointConfig = Field(
        default_factory=lambda: ModelEndpointConfig(max_tokens=6144)
    )
    citation: ModelEndpointConfig = Field(
        default_factory=lambda: ModelEndpointConfig(max_tokens=6144)
    )
    judge: ModelEndpointConfig = Field(default_factory=ModelEndpointConfig)

    def for_role(self, role: str) -> ModelEndpointConfig:
        """Return endpoint config for the given role name."""
        if role not in (
            "cheap",
            "orchestrator",
            "worker",
            "synthesizer",
            "citation",
            "judge",
        ):
            raise ValueError(f"Unknown model role: {role!r}")
        return getattr(self, role)


class ControlConfig(BaseModel):
    """Deterministic control-layer limits, timeouts, and retry settings."""

    max_total_tokens: int = Field(default=120_000, ge=1)
    max_cost_usd: float = Field(default=5.0, ge=0.0)
    max_concurrent_subagents: int = Field(default=4, ge=1)
    max_total_subagents: int = Field(default=12, ge=1)
    max_rounds: int = Field(default=3, ge=1)
    max_single_agent_steps: int = Field(default=10, ge=1)
    max_subagent_steps: int = Field(default=5, ge=1)
    llm_timeout_s: float = Field(default=90.0, gt=0.0)
    tool_timeout_s: float = Field(default=20.0, gt=0.0)
    subagent_timeout_s: float = Field(default=180.0, gt=0.0)
    run_timeout_s: float = Field(default=600.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0)
    retry_base_delay_s: float = Field(default=0.5, ge=0.0)
    json_repair_retries: int = Field(default=2, ge=0)


class StorageConfig(BaseModel):
    """Filesystem and SQLite persistence configuration."""

    data_dir: Path = Path("data")
    skills_dir: Path | None = None
    cache_ttl_seconds: int = Field(default=86_400, ge=1)
    fetch_max_chars: int = Field(default=12_000, ge=100)

    @property
    def cache_db_path(self) -> Path:
        return self.data_dir / "cache.db"

    @property
    def knowledge_db_path(self) -> Path:
        return self.data_dir / "knowledge.db"

    @property
    def checkpoints_dir(self) -> Path:
        return self.data_dir / "checkpoints"

    @property
    def traces_dir(self) -> Path:
        return self.data_dir / "traces"

    @property
    def evals_dir(self) -> Path:
        return self.data_dir / "evals"

    @property
    def global_kill_file(self) -> Path:
        return self.data_dir / "KILL"

    def ensure_dirs(self) -> None:
        """Ensure all artifact and persistence directories exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.evals_dir.mkdir(parents=True, exist_ok=True)


def _role_endpoint_from_env(
    role: str,
    default_model: str,
    default_base_url: str,
    default_api_key: str,
) -> ModelEndpointConfig:
    prefix = f"RESEARCH_MAS_{role.upper()}_"
    model = os.getenv(f"{prefix}MODEL", default_model)
    base_url = os.getenv(f"{prefix}BASE_URL", default_base_url)
    api_key = os.getenv(f"{prefix}API_KEY", default_api_key)
    temp_str = os.getenv(f"{prefix}TEMPERATURE")
    max_tok_str = os.getenv(f"{prefix}MAX_TOKENS")
    in_cost_str = os.getenv(f"{prefix}INPUT_COST")
    out_cost_str = os.getenv(f"{prefix}OUTPUT_COST")
    mode = os.getenv(f"{prefix}STRUCTURED_MODE", "json_prompt")
    if mode not in ("json_prompt", "json_schema"):
        mode = "json_prompt"

    return ModelEndpointConfig(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=float(temp_str)
        if temp_str is not None
        else (0.0 if role in ("cheap", "judge") else 0.2),
        max_tokens=int(max_tok_str)
        if max_tok_str is not None
        else (6144 if role in ("synthesizer", "citation") else 2048),
        input_cost_per_1m=float(in_cost_str) if in_cost_str is not None else 0.0,
        output_cost_per_1m=float(out_cost_str) if out_cost_str is not None else 0.0,
        structured_output_mode=mode,  # type: ignore[arg-type]
    )


class GuardrailConfig(BaseModel):
    """Configuration for deterministic and optional LLM guardrails."""

    enabled: bool = True
    enable_pii_redaction: bool = True
    enable_prompt_injection_guard: bool = True
    enable_harmful_content_guard: bool = True
    enable_ssrf_guard: bool = True
    enable_memory_poison_guard: bool = True
    enable_llm_classifier: bool = False
    blocked_domains: list[str] = Field(default_factory=list)
    injection_action: Literal["sanitize", "block", "escalate"] = "sanitize"
    direct_injection_action: Literal["block", "escalate"] = "block"


def _default_agent_tool_policies() -> dict[str, list[str]]:
    return {
        "single_agent": [
            "web_search",
            "web_fetch",
            "knowledge_search",
            "load_skill",
            "manage_plan",
            "scratchpad",
            "inspect_source",
            "verify_citations",
        ],
        "search_subagent": ["web_search", "web_fetch"],
        "memory_subagent": ["knowledge_search"],
        "classifier": [],
        "synthesizer": [],
        "citation": [],
    }


class ToolsConfig(BaseModel):
    """Role-keyed tool assignment policies for least-privilege ToolBelts."""

    agent_tool_policies: dict[str, list[str]] = Field(
        default_factory=_default_agent_tool_policies
    )


class HITLConfig(BaseModel):
    """Human-in-the-loop gate configuration (default OFF)."""

    enabled: bool = False
    mode: Literal["interactive", "checkpoint"] = "checkpoint"
    gates: list[HITLGateType] = Field(
        default_factory=lambda: [
            "plan_approval",
            "high_risk_tool",
            "guardrail_escalation",
        ]
    )
    budget_threshold_ratio: float = Field(default=0.75, ge=0.0, le=1.0)
    min_citation_coverage: float = Field(default=0.5, ge=0.0, le=1.0)
    on_timeout: Literal["abort", "auto_approve"] = "abort"
    timeout_s: float | None = None


class AppConfig(BaseModel):
    """Top-level application configuration."""

    models: ModelsConfig = Field(default_factory=ModelsConfig)
    control: ControlConfig = Field(default_factory=ControlConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    guardrails: GuardrailConfig = Field(default_factory=GuardrailConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    hitl: HITLConfig = Field(default_factory=HITLConfig)
    use_mock: bool = False

    @classmethod
    def from_env(
        cls,
        *,
        use_mock: bool | None = None,
        data_dir: Path | str | None = None,
        env_file: str | Path | None = None,
    ) -> "AppConfig":
        """Build configuration from environment variables and optional .env file."""
        if env_file is not None:
            load_dotenv(env_file, override=False)
        else:
            load_dotenv(override=False)

        base_url = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
        default_model = os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
        api_key = os.getenv("VLLM_API_KEY", "EMPTY")

        models = ModelsConfig(
            cheap=_role_endpoint_from_env("cheap", default_model, base_url, api_key),
            orchestrator=_role_endpoint_from_env(
                "orchestrator", default_model, base_url, api_key
            ),
            worker=_role_endpoint_from_env("worker", default_model, base_url, api_key),
            synthesizer=_role_endpoint_from_env(
                "synthesizer", default_model, base_url, api_key
            ),
            citation=_role_endpoint_from_env(
                "citation", default_model, base_url, api_key
            ),
            judge=_role_endpoint_from_env("judge", default_model, base_url, api_key),
        )

        control_kwargs: dict[str, int | float] = {}
        env_int_map = {
            "RESEARCH_MAS_MAX_TOKENS": "max_total_tokens",
            "RESEARCH_MAS_MAX_CONCURRENT_SUBAGENTS": "max_concurrent_subagents",
            "RESEARCH_MAS_MAX_SUBAGENTS": "max_total_subagents",
            "RESEARCH_MAS_MAX_ROUNDS": "max_rounds",
            "RESEARCH_MAS_MAX_SINGLE_STEPS": "max_single_agent_steps",
            "RESEARCH_MAS_MAX_SUBAGENT_STEPS": "max_subagent_steps",
            "RESEARCH_MAS_MAX_RETRIES": "max_retries",
        }
        for env_key, field_name in env_int_map.items():
            val = os.getenv(env_key)
            if val is not None:
                control_kwargs[field_name] = int(val)

        env_float_map = {
            "RESEARCH_MAS_MAX_COST_USD": "max_cost_usd",
            "RESEARCH_MAS_LLM_TIMEOUT_S": "llm_timeout_s",
            "RESEARCH_MAS_TOOL_TIMEOUT_S": "tool_timeout_s",
            "RESEARCH_MAS_SUBAGENT_TIMEOUT_S": "subagent_timeout_s",
            "RESEARCH_MAS_RUN_TIMEOUT_S": "run_timeout_s",
        }
        for env_key, field_name in env_float_map.items():
            val = os.getenv(env_key)
            if val is not None:
                control_kwargs[field_name] = float(val)

        resolved_dir = (
            Path(data_dir)
            if data_dir is not None
            else Path(os.getenv("RESEARCH_MAS_DATA_DIR", "data"))
        )
        skills_dir_env = os.getenv("RESEARCH_MAS_SKILLS_DIR")
        resolved_skills_dir = Path(skills_dir_env) if skills_dir_env else None
        resolved_mock = (
            use_mock
            if use_mock is not None
            else os.getenv("RESEARCH_MAS_USE_MOCK", "").lower() in ("1", "true", "yes")
        )

        guardrails_enabled_env = os.getenv("RESEARCH_MAS_GUARDRAILS_ENABLED")
        guardrails_llm_env = os.getenv("RESEARCH_MAS_GUARDRAILS_LLM_CLASSIFIER")
        guardrails_cfg = GuardrailConfig(
            enabled=(
                guardrails_enabled_env.lower() in ("1", "true", "yes")
                if guardrails_enabled_env is not None
                else True
            ),
            enable_llm_classifier=(
                guardrails_llm_env.lower() in ("1", "true", "yes")
                if guardrails_llm_env is not None
                else False
            ),
        )

        hitl_enabled_env = os.getenv("RESEARCH_MAS_HITL_ENABLED", "")
        hitl_mode_env = os.getenv("RESEARCH_MAS_HITL_MODE", "checkpoint")
        if hitl_mode_env not in ("interactive", "checkpoint"):
            hitl_mode_env = "checkpoint"
        hitl_gates_env = os.getenv("RESEARCH_MAS_HITL_GATES")
        hitl_kwargs: dict[str, object] = {
            "enabled": hitl_enabled_env.lower() in ("1", "true", "yes"),
            "mode": hitl_mode_env,
        }
        if hitl_gates_env is not None:
            parsed_gates = [
                g.strip() for g in hitl_gates_env.split(",") if g.strip()
            ]
            if parsed_gates:
                hitl_kwargs["gates"] = parsed_gates
        hitl_cfg = HITLConfig(**hitl_kwargs)  # type: ignore[arg-type]

        return cls(
            models=models,
            control=ControlConfig(**control_kwargs),
            storage=StorageConfig(data_dir=resolved_dir, skills_dir=resolved_skills_dir),
            guardrails=guardrails_cfg,
            tools=ToolsConfig(),
            hitl=hitl_cfg,
            use_mock=resolved_mock,
        )
