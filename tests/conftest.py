"""Shared pytest fixtures for research-mas tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from research_mas.config import AppConfig, ControlConfig, ModelsConfig, StorageConfig
from research_mas.control.controller import ControlLayer
from research_mas.llm.client import MockLLMClient
from research_mas.observability.tracer import TraceLogger
from research_mas.runner import ResearchSystem
from research_mas.tools.fetch import MockFetcher
from research_mas.tools.search import MockSearchBackend


@pytest.fixture
def temp_app_config(tmp_path: Path) -> AppConfig:
    """Return an isolated AppConfig pointing storage at pytest tmp_path."""
    storage = StorageConfig(data_dir=tmp_path / "data")
    storage.ensure_dirs()
    return AppConfig(
        models=ModelsConfig(),
        control=ControlConfig(
            max_total_tokens=100_000,
            max_cost_usd=5.0,
            max_concurrent_subagents=3,
            max_total_subagents=8,
            max_rounds=2,
            max_single_agent_steps=4,
            max_subagent_steps=4,
            retry_base_delay_s=0.01,
        ),
        storage=storage,
        use_mock=True,
    )


@pytest.fixture
def trace_logger(temp_app_config: AppConfig) -> TraceLogger:
    """Return a TraceLogger writing to the temp data directory."""
    return TraceLogger("test_run", temp_app_config.storage.traces_dir)


@pytest.fixture
def control_layer(
    temp_app_config: AppConfig, trace_logger: TraceLogger
) -> ControlLayer:
    """Return a ControlLayer wired to temp_app_config and trace_logger."""
    return ControlLayer(temp_app_config.control, trace_logger)


@pytest.fixture
def mock_system(temp_app_config: AppConfig) -> ResearchSystem:
    """Return an offline ResearchSystem using MockLLMClient and MockSearch/Fetch."""
    return ResearchSystem(
        temp_app_config,
        llm=MockLLMClient(),
        search_backend=MockSearchBackend(),
        fetch_backend=MockFetcher(),
    )
