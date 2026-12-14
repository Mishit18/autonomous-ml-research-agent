"""FastAPI control plane for campaigns, comparisons, events, and artifacts."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path, PurePosixPath
from typing import Annotated, Any
from uuid import UUID, uuid4

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from experimentforge.agent.factory import OperationalRuntimeSettings, build_operational_runtime
from experimentforge.agent.graph import CampaignGraph
from experimentforge.agent.runtime import ResearchRuntime
from experimentforge.agent.state import CampaignState, GraphBudget
from experimentforge.research.comparison import (
    ComparisonResult,
    compare_results,
    result_from_mapping,
)


class ApiSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    campaign_database: Path = Path("artifacts/control/campaigns.db")
    artifact_root: Path = Path("artifacts")


class CampaignCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: Annotated[int, Field(gt=0)]
    objective: str = Field(min_length=10, max_length=500)
    budget: GraphBudget = Field(default_factory=GraphBudget)
    exceptional_action: bool = False


class ResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approve: bool = False
    approved_by: str | None = Field(default=None, min_length=3, max_length=200)


class ComparisonRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline: dict[str, Any]
    challenger: dict[str, Any]
    practical_threshold: float = Field(default=0.0, ge=0)
    bootstrap_samples: int = Field(default=2_000, ge=100, le=100_000)
    seed: int = Field(default=42, ge=0)


class ArtifactEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    bytes: int


def _safe_artifact(root: Path, relative: str) -> Path:
    parsed = PurePosixPath(relative)
    if parsed.is_absolute() or ".." in parsed.parts or not parsed.parts:
        raise HTTPException(status_code=400, detail="artifact path is unsafe")
    resolved_root = root.resolve()
    path = (resolved_root / Path(*parsed.parts)).resolve()
    if not path.is_relative_to(resolved_root):
        raise HTTPException(status_code=400, detail="artifact path escapes root")
    return path


def create_app(
    settings: ApiSettings | None = None, *, runtime: ResearchRuntime | None = None
) -> FastAPI:
    configured = settings or ApiSettings()
    app = FastAPI(title="ExperimentForge API", version="1.0.0")
    registry = CollectorRegistry()
    requests = Counter(
        "experimentforge_http_requests_total",
        "HTTP requests handled by the control plane.",
        ("method", "route", "status"),
        registry=registry,
    )
    latency = Histogram(
        "experimentforge_http_request_duration_seconds",
        "Control-plane HTTP request latency.",
        ("method", "route"),
        registry=registry,
    )
    in_progress = Gauge(
        "experimentforge_http_requests_in_progress",
        "Control-plane HTTP requests currently executing.",
        registry=registry,
    )

    @app.middleware("http")
    async def observe_request(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        started = time.perf_counter()
        in_progress.inc()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            trace_id = request.headers.get("x-trace-id", "")
            if not trace_id or len(trace_id) > 128:
                trace_id = str(uuid4())
            response.headers["x-trace-id"] = trace_id
            return response
        finally:
            route = request.scope.get("route")
            route_label = getattr(route, "path", "unmatched")
            requests.labels(request.method, route_label, str(status)).inc()
            latency.labels(request.method, route_label).observe(time.perf_counter() - started)
            in_progress.dec()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "experimentforge",
            "execution_mode": "operational" if runtime is not None else "semantic",
        }

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(registry), media_type="text/plain; version=0.0.4")

    @app.post("/campaigns", response_model=CampaignState, status_code=201)
    def create_campaign(request: CampaignCreate) -> CampaignState:
        initial = CampaignState(
            task_id=request.task_id,
            objective=request.objective,
            budget=request.budget,
            exceptional_action=request.exceptional_action,
            execution_mode="operational" if runtime is not None else "semantic",
        )
        with CampaignGraph(configured.campaign_database, runtime=runtime) as graph:
            return graph.start(initial)

    @app.get("/campaigns/{campaign_id}", response_model=CampaignState)
    def campaign_status(campaign_id: UUID) -> CampaignState:
        try:
            with CampaignGraph(configured.campaign_database, runtime=runtime) as graph:
                return graph.snapshot(campaign_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

    @app.post("/campaigns/{campaign_id}/resume", response_model=CampaignState)
    def resume_campaign(
        campaign_id: UUID,
        request: ResumeRequest,
    ) -> CampaignState:
        try:
            with CampaignGraph(configured.campaign_database, runtime=runtime) as graph:
                return graph.resume(
                    campaign_id, approve=request.approve, approved_by=request.approved_by
                )
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @app.post("/campaigns/{campaign_id}/cancel", response_model=CampaignState)
    def cancel_campaign(campaign_id: UUID) -> CampaignState:
        try:
            with CampaignGraph(configured.campaign_database, runtime=runtime) as graph:
                return graph.cancel(campaign_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @app.get("/campaigns/{campaign_id}/events")
    def campaign_events(campaign_id: UUID) -> StreamingResponse:
        try:
            with CampaignGraph(configured.campaign_database, runtime=runtime) as graph:
                state = graph.snapshot(campaign_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

        def stream() -> Iterator[str]:
            for event in state.audit_events:
                yield f"id: {event.sequence}\nevent: audit\ndata: {event.model_dump_json()}\n\n"
            yield f"event: status\ndata: {json.dumps({'status': state.status})}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.post("/comparisons", response_model=ComparisonResult)
    def compare(request: ComparisonRequest) -> ComparisonResult:
        try:
            return compare_results(
                result_from_mapping(request.baseline),
                result_from_mapping(request.challenger),
                practical_threshold=request.practical_threshold,
                bootstrap_samples=request.bootstrap_samples,
                seed=request.seed,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.get("/artifacts", response_model=list[ArtifactEntry])
    def list_artifacts(
        prefix: Annotated[str, Query()] = "",
        limit: Annotated[int, Query(ge=1, le=1_000)] = 200,
    ) -> list[ArtifactEntry]:
        root = configured.artifact_root.resolve()
        root.mkdir(parents=True, exist_ok=True)
        start = root if not prefix else _safe_artifact(root, prefix)
        if not start.exists() or not start.is_dir():
            raise HTTPException(status_code=404, detail="artifact directory not found")
        entries: list[ArtifactEntry] = []
        for item in sorted(start.rglob("*")):
            if item.is_file():
                entries.append(
                    ArtifactEntry(path=item.relative_to(root).as_posix(), bytes=item.stat().st_size)
                )
                if len(entries) == limit:
                    break
        return entries

    @app.get("/artifacts/{artifact_path:path}", response_class=FileResponse)
    def download_artifact(artifact_path: str) -> FileResponse:
        path = _safe_artifact(configured.artifact_root, artifact_path)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="artifact not found")
        return FileResponse(path, filename=path.name)

    return app


def create_app_from_environment() -> FastAPI:
    operational = OperationalRuntimeSettings()
    if not operational.enabled:
        return create_app()
    runtime = build_operational_runtime(operational)
    return create_app(
        ApiSettings(
            campaign_database=operational.artifact_root / "control/campaigns.db",
            artifact_root=operational.artifact_root,
        ),
        runtime=runtime,
    )


app = create_app_from_environment()


def main() -> None:
    host = os.getenv("EXPERIMENTFORGE_API_HOST", "127.0.0.1")
    port = int(os.getenv("EXPERIMENTFORGE_API_PORT", "8000"))
    uvicorn.run("experimentforge.api:app", host=host, port=port, reload=False)
