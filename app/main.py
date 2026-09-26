"""FastAPI service exposing the security gateway.

Run: ``uvicorn app.main:app --reload`` (or ``python scripts/setup.py`` first for data/models).
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import get_policy, get_settings
from app.gateway.approval import ApprovalError, ApprovalStatus
from app.gateway.factory import build_gateway
from app.gateway.gateway import SecurityGateway, default_analyzers
from app.mcp.schemas import GatewayResponse, ToolCallRequest
from app.mcp.tools import reset_sandbox
from app.security.anomaly_detector import get_anomaly_detector, reset_anomaly_detector
from app.security.prompt_injection import get_injection_detector, reset_injection_detector
from app.telemetry.metrics import metrics
from app.telemetry.traces import get_finished_spans


class ApprovalDecisionBody(BaseModel):
    reviewer: str | None = None
    note: str | None = None


class TrainJob(BaseModel):
    job_id: str
    model: str
    status: str = "running"
    started_at: float
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None


_jobs: dict[str, TrainJob] = {}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.gateway = build_gateway()
    yield


app = FastAPI(title="Adaptive MCP Security Gateway", version="1.0.0", lifespan=lifespan)

# Web console (dashboard/web): a static single-page app that only talks to the API routes below.
WEB_CONSOLE_DIR = Path(__file__).resolve().parent.parent / "dashboard" / "web"
if WEB_CONSOLE_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=WEB_CONSOLE_DIR, html=True), name="ui")


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse("/ui/")


def gw(request: Request) -> SecurityGateway:
    return request.app.state.gateway


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Malformed tool calls are rejected with a useful message; nothing is executed."""
    return JSONResponse(status_code=422, content={
        "decision": "BLOCK", "error": "malformed request",
        "details": [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()],
    })


@app.middleware("http")
async def limit_body(request: Request, call_next: Any) -> Any:
    limit = int(get_policy().limits["max_payload_bytes"]) * 2
    length = request.headers.get("content-length")
    if length and length.isdigit() and int(length) > limit:
        return JSONResponse(status_code=413, content={"decision": "BLOCK", "error": f"payload exceeds {limit} bytes"})
    return await call_next(request)


# --------------------------------------------------------------------------- core
@app.get("/health")
async def health(request: Request) -> dict[str, Any]:
    g = gw(request)
    return {
        "status": "ok",
        "detection_mode": g.settings.detection_mode,
        "tools": len(g.policy.tools),
        "agents": sorted(g.policy.agents),
        "models": {"prompt_injection": get_injection_detector().info(), "anomaly": get_anomaly_detector().info()},
    }


@app.post("/tool-call", response_model=GatewayResponse)
async def tool_call(request: Request, call: ToolCallRequest) -> GatewayResponse:
    return await gw(request).handle(call)


@app.post("/evaluate")
async def evaluate(request: Request, call: ToolCallRequest) -> dict[str, Any]:
    """Score a call without executing it or changing session state."""
    return await gw(request).evaluate(call)


@app.get("/events")
async def list_events(request: Request, limit: int = Query(100, ge=1, le=1000),
                      decision: str | None = None, agent_id: str | None = None) -> list[dict[str, Any]]:
    events = gw(request).store.list(limit=limit, decision=decision, agent_id=agent_id)
    return [e.model_dump(mode="json", exclude={"dimension_details"}) for e in events]


@app.get("/events/{event_id}")
async def get_event(request: Request, event_id: str) -> dict[str, Any]:
    event = gw(request).store.get(event_id)
    if event is None:
        raise HTTPException(404, f"event '{event_id}' not found")
    return event.model_dump(mode="json")


@app.get("/risk/explain/{event_id}")
async def explain(request: Request, event_id: str) -> dict[str, Any]:
    event = gw(request).store.get(event_id)
    if event is None:
        raise HTTPException(404, f"event '{event_id}' not found")
    policy = gw(request).policy
    return {
        "event_id": event_id,
        "final_score": event.composite_score,
        "decision": event.decision.value,
        "reasons": event.explanation.reasons,
        "formula": "composite = max((1-b)*sum(w_i*s_i)/sum(w) + b*max(s_i), override floors)",
        "peak_blend": policy.peak_blend,
        "weights": policy.weights,
        "thresholds": policy.thresholds,
        "weighted_score": event.explanation.weighted_score,
        "peak_score": event.explanation.peak_score,
        "overrides": event.explanation.overrides,
        "contributions": event.explanation.contributions,
        "top_dimensions": event.explanation.top_dimensions,
        "dimensions": {d: {"score": s.score, "method": s.method, "reasons": s.reasons, "details": s.details}
                       for d, s in event.dimension_details.items()},
    }


@app.get("/metrics")
async def get_metrics(request: Request) -> dict[str, Any]:
    snap = metrics.snapshot()
    snap["events_stored"] = gw(request).store.count()
    snap["pending_approvals"] = len(gw(request).approvals.list(ApprovalStatus.PENDING))
    snap["spans_recorded"] = len(get_finished_spans())
    return snap


# ---------------------------------------------------------------------- approvals
@app.get("/approvals")
async def list_approvals(request: Request, status: ApprovalStatus | None = None) -> list[dict[str, Any]]:
    return [a.model_dump(mode="json") for a in gw(request).approvals.list(status)]


async def _resolve(request: Request, approval_id: str, approve: bool, body: ApprovalDecisionBody) -> dict[str, Any]:
    try:
        item = await gw(request).resolve_approval(approval_id, approve, body.reviewer, body.note)
    except ApprovalError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    return item.model_dump(mode="json")


@app.post("/approvals/{approval_id}/approve")
async def approve(request: Request, approval_id: str,
                  body: ApprovalDecisionBody = Body(default_factory=ApprovalDecisionBody)) -> dict[str, Any]:
    return await _resolve(request, approval_id, True, body)


@app.post("/approvals/{approval_id}/deny")
async def deny(request: Request, approval_id: str,
               body: ApprovalDecisionBody = Body(default_factory=ApprovalDecisionBody)) -> dict[str, Any]:
    return await _resolve(request, approval_id, False, body)


# ------------------------------------------------------------------------ training
def _run_job(job: TrainJob, fn: Any, gateway: SecurityGateway) -> None:
    try:
        job.result = fn()
        job.status = "completed"
        reset_injection_detector()
        reset_anomaly_detector()
        gateway.analyzers = default_analyzers()   # pick up the freshly trained models
    except BaseException as exc:  # noqa: BLE001 — SystemExit from CLIs included
        job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
    job.finished_at = time.time()


def _start_job(request: Request, model: str, fn: Any) -> dict[str, Any]:
    if any(j.status == "running" and j.model == model for j in _jobs.values()):
        raise HTTPException(409, f"a {model} training job is already running")
    job = TrainJob(job_id=uuid.uuid4().hex, model=model, started_at=time.time())
    _jobs[job.job_id] = job
    threading.Thread(target=_run_job, args=(job, fn, gw(request)), daemon=True).start()
    return job.model_dump()


@app.post("/train/anomaly", status_code=202)
async def train_anomaly(request: Request, seed: int = 42, window: int = 10) -> dict[str, Any]:
    from training.train_anomaly_detector import train

    s = get_settings()
    return _start_job(request, "anomaly", lambda: train(
        s.datasets_dir / "processed" / "normal_train.jsonl", s.anomaly_model_file, window, seed, 200))


@app.post("/train/injection", status_code=202)
async def train_injection(request: Request, epochs: int = 2, max_train: int | None = None) -> dict[str, Any]:
    from training.train_prompt_classifier import train

    s = get_settings()
    d = s.datasets_dir / "processed"
    return _start_job(request, "injection", lambda: train(
        d / "injection_train.jsonl", d / "injection_val.jsonl", d / "injection_test.jsonl",
        s.injection_model_path, base_model=s.injection_base_model, epochs=epochs, max_train=max_train))


@app.get("/train/{job_id}")
async def train_status(job_id: str) -> dict[str, Any]:
    if job_id not in _jobs:
        raise HTTPException(404, "job not found")
    return _jobs[job_id].model_dump()


# ------------------------------------------------------------------ demo helpers
@app.get("/scenarios")
async def scenarios() -> list[dict[str, str]]:
    from scenarios import SCENARIOS

    return [{"name": n, "title": s.TITLE, "expected": s.EXPECTED} for n, s in SCENARIOS.items()]


@app.post("/scenarios/{name}")
async def run_scenario(request: Request, name: str) -> dict[str, Any]:
    from scenarios import SCENARIOS

    if name not in SCENARIOS:
        raise HTTPException(404, f"unknown scenario '{name}'")
    return await SCENARIOS[name].run(gw(request))


@app.post("/admin/reset")
async def reset(request: Request) -> dict[str, str]:
    """Clear events, approvals, sessions and metrics and re-seed the sandbox (demo convenience)."""
    g = gw(request)
    g.store.clear()
    g.approvals.clear()
    g.reset_sessions()
    metrics.reset()
    reset_sandbox()
    await asyncio.sleep(0)
    return {"status": "reset"}
