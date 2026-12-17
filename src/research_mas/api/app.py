"""FastAPI application exposing REST and SSE endpoints for research-mas."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from research_mas.api.manager import RunManager
from research_mas.api.schemas import (
    CreateRunRequest,
    EvalDetailResponse,
    EvalListItem,
    HITLDecisionRequest,
    KillRunRequest,
    KnowledgeSearchResponse,
    ResumeRunRequest,
    RunDetailResponse,
    RunListItem,
    RunStartedResponse,
    SkillInfoResponse,
    ToolsCatalogResponse,
)
from research_mas.config import AppConfig
from research_mas.observability import TraceLogger


def create_app(
    config: AppConfig | None = None,
    *,
    manager: RunManager | None = None,
) -> FastAPI:
    """Create and configure the FastAPI app."""
    resolved_manager = manager or RunManager(config or AppConfig.from_env())
    application = FastAPI(
        title="research-mas API",
        version="0.1.0",
        description="Interactive research execution, live HITL, and trace observability API",
    )
    application.state.run_manager = resolved_manager

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "use_mock_default": resolved_manager.base_config.use_mock,
            "data_dir": str(resolved_manager.base_config.storage.data_dir),
        }

    @application.post("/api/runs", response_model=RunStartedResponse)
    async def create_run(req: CreateRunRequest) -> RunStartedResponse:
        active = await resolved_manager.start_run(req)
        return RunStartedResponse(
            run_id=active.run_id,
            status="started",
            query=active.query,
            mode=active.mode,
        )

    @application.get("/api/runs", response_model=list[RunListItem])
    async def list_runs() -> list[RunListItem]:
        return resolved_manager.list_runs()

    @application.get("/api/runs/{run_id}", response_model=RunDetailResponse)
    async def get_run(run_id: str) -> RunDetailResponse:
        try:
            return resolved_manager.get_run_detail(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.get("/api/runs/{run_id}/events")
    async def stream_run_events(run_id: str) -> StreamingResponse:
        bus = resolved_manager.get_event_bus(run_id)
        trace_path: Path = resolved_manager.base_config.storage.traces_dir / f"{run_id}.jsonl"

        if bus is None and not trace_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"No active stream or trace file found for run {run_id!r}",
            )

        async def _event_stream() -> AsyncIterator[str]:
            if bus is not None:
                async for event in bus.subscribe(replay=True):
                    yield f"data: {event.model_dump_json()}\n\n"
            elif trace_path.exists():
                for event in TraceLogger.load_trace(trace_path):
                    yield f"data: {event.model_dump_json()}\n\n"
            yield f"event: end\ndata: {json.dumps({'run_id': run_id})}\n\n"

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.post("/api/runs/{run_id}/hitl")
    async def submit_hitl(
        run_id: str, req: HITLDecisionRequest
    ) -> dict[str, Any]:
        try:
            return await resolved_manager.submit_hitl(run_id, req)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @application.post("/api/runs/{run_id}/resume", response_model=RunStartedResponse)
    async def resume_run(
        run_id: str, req: ResumeRunRequest
    ) -> RunStartedResponse:
        try:
            active = await resolved_manager.resume_run(run_id, req)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return RunStartedResponse(
            run_id=active.run_id,
            status="resumed",
            query=active.query,
            mode=active.mode,
        )

    @application.post("/api/runs/{run_id}/kill")
    async def kill_run(
        run_id: str, req: KillRunRequest | None = None
    ) -> dict[str, Any]:
        reason = req.reason if req is not None else "Killed via UI"
        return resolved_manager.kill_run(run_id, reason=reason)

    @application.get("/api/skills", response_model=list[SkillInfoResponse])
    async def list_skills() -> list[SkillInfoResponse]:
        return [
            SkillInfoResponse(
                name=s.name,
                description=s.description,
                instructions=s.instructions,
                tags=s.tags,
                path=s.path,
            )
            for s in resolved_manager.services.skill_registry.list_skills()
        ]

    @application.get("/api/tools", response_model=ToolsCatalogResponse)
    async def list_tools() -> ToolsCatalogResponse:
        return resolved_manager.get_tools_catalog()

    @application.get("/api/knowledge", response_model=KnowledgeSearchResponse)
    async def search_knowledge(
        q: str = Query(default=""),
        limit: int = Query(default=20, ge=1, le=100),
    ) -> KnowledgeSearchResponse:
        store = resolved_manager.services.knowledge_store
        await store.initialize()
        total = await store.count()
        entries = await store.search(q.strip() or "*", limit=limit) if q.strip() else []
        if not q.strip() and total > 0:
            entries = await store.list_recent(limit=limit) if hasattr(store, "list_recent") else []
        return KnowledgeSearchResponse(
            query=q,
            total_count=total,
            entries=entries,
        )

    @application.get("/api/evals", response_model=list[EvalListItem])
    async def list_evals() -> list[EvalListItem]:
        return [EvalListItem.model_validate(item) for item in resolved_manager.list_evals()]

    @application.get("/api/evals/{eval_id}", response_model=EvalDetailResponse)
    async def get_eval(eval_id: str) -> EvalDetailResponse:
        try:
            report = resolved_manager.get_eval(eval_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return EvalDetailResponse(report=report)

    return application


app = create_app()
