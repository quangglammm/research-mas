"""Tests for FastAPI REST endpoints, SSE trace streaming, live HITL, and kill switch."""

from __future__ import annotations

import asyncio
import json

import httpx

from research_mas.api import RunManager, create_app
from research_mas.config import AppConfig
from research_mas.schemas import EvalReport


async def test_api_run_lifecycle_sse_skills_tools_and_knowledge(
    temp_app_config: AppConfig,
) -> None:
    """Verify POST /api/runs, SSE /events, GET /runs/{id}, /skills, /tools, and /knowledge."""
    cfg = temp_app_config.model_copy(deep=True)
    cfg.control.max_single_agent_steps = 10
    manager = RunManager(cfg)
    app = create_app(cfg, manager=manager)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["use_mock_default"] is True

        skills_resp = await client.get("/api/skills")
        assert skills_resp.status_code == 200
        skill_names = {s["name"] for s in skills_resp.json()}
        assert {"deep_research", "comparative_analysis", "citation_grounding", "fact_checking"} <= skill_names

        tools_resp = await client.get("/api/tools")
        assert tools_resp.status_code == 200
        tool_names = {t["name"] for t in tools_resp.json()["tools"]}
        assert {"web_search", "web_fetch", "load_skill", "manage_plan", "verify_citations"} <= tool_names

        create_resp = await client.post(
            "/api/runs",
            json={
                "query": "What is SQLite FTS5?",
                "mode": "single",
                "use_mock": True,
                "run_id": "run_api_single",
            },
        )
        assert create_resp.status_code == 200
        assert create_resp.json()["run_id"] == "run_api_single"

        # Wait for background run task to complete
        active = manager._active["run_api_single"]
        assert active.task is not None
        await active.task

        # Stream SSE events (replay after completion)
        sse_events: list[dict] = []
        async with client.stream("GET", "/api/runs/run_api_single/events") as stream:
            assert stream.status_code == 200
            async for line in stream.aiter_lines():
                if line.startswith("data: ") and not line.endswith('{"run_id": "run_api_single"}'):
                    sse_events.append(json.loads(line[6:]))
        assert len(sse_events) > 0
        assert any(e["event_type"] == "run_finished" for e in sse_events)

        detail_resp = await client.get("/api/runs/run_api_single")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["state"]["stage"] == "completed"
        assert detail["state"]["report"]["mode"] == "single"
        assert detail["state"]["report"]["citation_coverage"] > 0.0
        assert detail["trace_summary"]["total_events"] >= len(sse_events)

        runs_resp = await client.get("/api/runs")
        assert runs_resp.status_code == 200
        assert any(r["run_id"] == "run_api_single" for r in runs_resp.json())

        ks_resp = await client.get("/api/knowledge", params={"q": "SQLite"})
        assert ks_resp.status_code == 200
        assert ks_resp.json()["total_count"] >= 1


async def test_api_live_hitl_and_kill_switch(temp_app_config: AppConfig) -> None:
    """Verify live HITL approval via POST /hitl and live kill via POST /kill."""
    cfg = temp_app_config.model_copy(deep=True)
    cfg.control.max_rounds = 1
    manager = RunManager(cfg)
    app = create_app(cfg, manager=manager)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Live HITL approve
        await client.post(
            "/api/runs",
            json={
                "query": "Analyze multi-agent failure modes",
                "mode": "agentic",
                "use_mock": True,
                "hitl_enabled": True,
                "hitl_gates": ["plan_approval"],
                "run_id": "run_api_hitl",
            },
        )
        detail = None
        for _ in range(50):
            r = await client.get("/api/runs/run_api_hitl")
            if r.status_code == 200 and r.json()["pending_interrupts"]:
                detail = r.json()
                break
            await asyncio.sleep(0.02)
        assert detail is not None
        interrupt = detail["pending_interrupts"][0]
        assert interrupt["gate"] == "plan_approval"

        hitl_resp = await client.post(
            "/api/runs/run_api_hitl/hitl",
            json={
                "interrupt_id": interrupt["interrupt_id"],
                "decision": "approve",
                "feedback": "Looks solid",
            },
        )
        assert hitl_resp.status_code == 200
        assert hitl_resp.json()["resolved"] is True

        active = manager._active["run_api_hitl"]
        assert active.task is not None
        await active.task
        final_detail = (await client.get("/api/runs/run_api_hitl")).json()
        assert final_detail["state"]["stage"] == "completed"

        # 2. Live kill while awaiting HITL
        await client.post(
            "/api/runs",
            json={
                "query": "Analyze multi-agent failure modes",
                "mode": "agentic",
                "use_mock": True,
                "hitl_enabled": True,
                "hitl_gates": ["plan_approval"],
                "run_id": "run_api_kill",
            },
        )
        for _ in range(50):
            r = await client.get("/api/runs/run_api_kill")
            if r.status_code == 200 and r.json()["pending_interrupts"]:
                break
            await asyncio.sleep(0.02)

        kill_resp = await client.post(
            "/api/runs/run_api_kill/kill",
            json={"reason": "Aborted by UI user"},
        )
        assert kill_resp.status_code == 200
        assert kill_resp.json()["killed"] is True
        active_kill = manager._active["run_api_kill"]
        assert active_kill.task is not None
        await active_kill.task
        killed_detail = (await client.get("/api/runs/run_api_kill")).json()
        assert killed_detail["state"]["stage"] == "killed"


async def test_api_evals_endpoints(temp_app_config: AppConfig) -> None:
    """Verify GET /api/evals and GET /api/evals/{eval_id} serve saved EvalReports."""
    report = EvalReport(
        eval_id="eval_test_01",
        arms=["single", "agentic"],
        arm_summaries={"single": {"cases": 1, "completion_rate": 1.0}},
        failure_counts={},
    )
    (temp_app_config.storage.evals_dir / "eval_test_01.json").write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )
    app = create_app(temp_app_config)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        list_resp = await client.get("/api/evals")
        assert list_resp.status_code == 200
        assert len(list_resp.json()) == 1
        assert list_resp.json()[0]["eval_id"] == "eval_test_01"

        one_resp = await client.get("/api/evals/eval_test_01")
        assert one_resp.status_code == 200
        assert one_resp.json()["report"]["eval_id"] == "eval_test_01"
