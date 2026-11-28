"""FastAPI service exposing the security gateway.

Run: ``uvicorn app.main:app --reload`` (or ``python scripts/setup.py`` first for data/models).

Every route declares the role it needs (see app/api/auth.py). In development (the default) the local
web console keeps working unchanged: unauthenticated loopback requests act as ``local-dev``.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import __version__
from app.api.auth import Authenticator, AuthError, Principal, client_address
from app.config import get_policy, get_settings
from app.gateway.approval import ApprovalError
from app.gateway.factory import build_gateway
from app.gateway.gateway import SecurityGateway, default_analyzers
from app.gateway.store import TABLES
from app.mcp.schemas import ApprovalStatus, GatewayResponse, ToolCallRequest
from app.mcp.tools import reset_sandbox
from app.security.anomaly_detector import get_anomaly_detector, reset_anomaly_detector
from app.security.prompt_injection import get_injection_detector, reset_injection_detector
from app.telemetry.logging import audit_logger
from app.telemetry.metrics import metrics
from app.telemetry.traces import get_finished_spans


class ApprovalDecisionBody(BaseModel):
    # Display label only. The approval is attributed to the authenticated principal; a client cannot
    # choose who "decided" it.
    reviewer: str | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=1000)
    # Optional binding: when supplied, the approval only proceeds if it belongs to this exact request.
    request_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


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
    settings = get_settings()
    app.state.gateway = build_gateway()
    # Fails closed on bad/missing production keys; key-file reloads and expiry warnings go to the audit log.
    app.state.auth = Authenticator(settings, policy=app.state.gateway.policy, audit=app.state.gateway.store.audit)
    audit_logger.info("api started", extra={"event": {
        "auth_mode": app.state.auth.mode, "keys": len(app.state.auth.keys),
        "policy_version": app.state.gateway.policy.policy_version,
        "state_backend": app.state.gateway.state.backend}})
    yield


app = FastAPI(title="Adaptive MCP Security Gateway", version=__version__, lifespan=lifespan)

# Web console (dashboard/web): a static single-page app that only talks to the API routes below.
WEB_CONSOLE_DIR = Path(__file__).resolve().parent.parent / "dashboard" / "web"
if WEB_CONSOLE_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=WEB_CONSOLE_DIR, html=True), name="ui")


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse("/ui/")


def gw(request: Request) -> SecurityGateway:
    return request.app.state.gateway


# --------------------------------------------------------------------- security layer
def _rate_limit(request: Request, group: str, key: str) -> None:
    spec = gw(request).policy.rate_limits.get(group)
    if not spec:
        return
    ok, retry = gw(request).state.take_token(f"{group}:{key}", spec["requests"], spec["per_seconds"], time.time())
    if not ok:
        metrics.record_security("rate_limited")
        metrics.record_security(f"rate_limited:{group}")
        raise HTTPException(429, f"rate limit exceeded for {group}; retry later",
                            headers={"Retry-After": str(max(1, int(retry + 0.999)))})


def _authenticate(request: Request) -> Principal:
    settings = get_settings()
    addr = client_address(request, settings.trust_forwarded_for)
    try:
        return request.app.state.auth.authenticate(request)
    except AuthError as exc:
        if exc.status_code == 403:
            # A valid identity without a mapped role (OIDC): an authorization failure, not a bad credential,
            # so it is not counted towards the per-address auth-failure throttle.
            metrics.record_security("authz_failure")
            gw(request).store.audit("authz_failure", principal=None, reason="no_role",
                                    path=request.url.path, method=request.method, client=addr)
            raise HTTPException(403, exc.reason) from exc
        metrics.record_security("auth_failure")
        # Repeated bad credentials from one address are throttled before they are even logged in full
        # (401 only: an identity-provider outage, 503, is not the client's fault).
        if exc.status_code == 401:
            _rate_limit(request, "auth_failures", addr)
        gw(request).store.audit("auth_failure", principal=None, reason=exc.reason,
                                path=request.url.path, method=request.method, client=addr)
        audit_logger.warning("authentication failed", extra={"event": {
            "reason": exc.reason, "path": request.url.path, "client": addr}})
        raise HTTPException(exc.status_code, exc.reason, headers={"WWW-Authenticate": "Bearer"}) from exc


def require(*roles: str, limit: str | None = None) -> Any:
    """Route dependency: authenticate, authorize (any of ``roles``), then apply rate limit ``limit``."""

    def dependency(request: Request) -> Principal:
        principal = _authenticate(request)
        if not principal.allows(*roles):
            metrics.record_security("authz_failure")
            gw(request).store.audit("authz_failure", principal=principal.name, role=principal.role,
                                    required=list(roles), path=request.url.path, method=request.method)
            audit_logger.warning("authorization failed", extra={"event": {
                "principal": principal.name, "role": principal.role, "required": list(roles),
                "path": request.url.path}})
            raise HTTPException(403, f"role '{principal.role}' may not {request.method} {request.url.path}")
        if limit:
            _rate_limit(request, limit, principal.name)
        request.state.principal = principal
        return principal

    return Depends(dependency)


VIEWER = ("viewer",)
OPERATOR = ("operator",)
ADMIN = ("admin",)
SUBMITTER = ("operator", "agent")


def _bind_agent(principal: Principal, call: ToolCallRequest) -> ToolCallRequest:
    """An agent key acts only as its own agent: identity comes from the credential, not the body."""
    if principal.role == "agent" and principal.agent_id:
        if call.agent_id is None:
            call = call.model_copy(update={"agent_id": principal.agent_id})
        elif call.agent_id != principal.agent_id:
            metrics.record_security("authz_failure")
            raise HTTPException(403, f"credential is bound to agent '{principal.agent_id}'")
    return call


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Malformed tool calls are rejected with a useful message; nothing is executed."""
    metrics.record_security("malformed_request")
    return JSONResponse(status_code=422, content={
        "decision": "BLOCK", "error": "malformed request",
        "details": [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()],
    })


class BodySizeLimitMiddleware:
    """Reject request bodies over the limit, including chunked bodies without Content-Length
    (counted while streaming, so an oversized body is never buffered in full)."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = int(get_policy().limits["max_payload_bytes"]) * 2
        headers = dict(scope.get("headers") or [])
        length = headers.get(b"content-length")
        if length is not None:
            if not length.isdigit() or int(length) > limit:
                await self._reject(send, limit)
                return
            await self.app(scope, receive, send)
            return
        if scope.get("method") in ("GET", "HEAD", "OPTIONS", "DELETE"):
            await self.app(scope, receive, send)
            return
        # No Content-Length (chunked): read at most `limit` bytes before the app sees anything.
        chunks: list[bytes] = []
        received = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":
                break
            received += len(message.get("body", b""))
            if received > limit:
                await self._reject(send, limit)
                return
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                break
        body, delivered = b"".join(chunks), False

        async def replay() -> dict:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)

    @staticmethod
    async def _reject(send: Any, limit: int) -> None:
        metrics.record_security("payload_too_large")
        body = JSONResponse(status_code=413, content={"decision": "BLOCK",
                                                       "error": f"payload exceeds {limit} bytes"}).body
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


app.add_middleware(BodySizeLimitMiddleware)


@app.middleware("http")
async def security_headers(request: Request, call_next: Any) -> Any:
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.url.path.startswith(("/events", "/risk", "/approvals", "/audit", "/metrics")):
        response.headers.setdefault("Cache-Control", "no-store")
    return response


# --------------------------------------------------------------------------- core
@app.get("/healthz", include_in_schema=False)
async def healthz() -> dict[str, str]:
    """Unauthenticated liveness probe (no details)."""
    return {"status": "ok"}


@app.get("/health")
async def health(request: Request, principal: Principal = require(*VIEWER)) -> dict[str, Any]:
    g = gw(request)
    return {
        "status": "ok",
        "detection_mode": g.settings.detection_mode,
        "tools": len(g.policy.tools),
        "agents": sorted(g.policy.agents),
        "models": {"prompt_injection": get_injection_detector().info(), "anomaly": get_anomaly_detector().info()},
        "policy_version": g.policy.policy_version,
        "environment": g.settings.env,
        "auth": request.app.state.auth.mode,
        "state_backend": g.state.backend,
        "principal": {"name": principal.name, "role": principal.role},
    }


@app.post("/tool-call", response_model=GatewayResponse)
async def tool_call(request: Request, call: ToolCallRequest,
                    principal: Principal = require(*SUBMITTER, limit="tool_call")) -> GatewayResponse:
    return await gw(request).handle(_bind_agent(principal, call), submitted_by=principal.name,
                                    submitter_ids=principal.identities)


@app.post("/evaluate")
async def evaluate(request: Request, call: ToolCallRequest,
                   principal: Principal = require(*SUBMITTER, limit="evaluate")) -> dict[str, Any]:
    """Score a call without executing it or changing session state."""
    return await gw(request).evaluate(_bind_agent(principal, call))


@app.get("/events")
async def list_events(request: Request, limit: int = Query(100, ge=1, le=1000),
                      decision: str | None = None, agent_id: str | None = None,
                      _: Principal = require(*VIEWER)) -> list[dict[str, Any]]:
    events = gw(request).store.list(limit=limit, decision=decision, agent_id=agent_id)
    return [e.model_dump(mode="json", exclude={"dimension_details"}) for e in events]


@app.get("/events/{event_id}")
async def get_event(request: Request, event_id: str, _: Principal = require(*VIEWER)) -> dict[str, Any]:
    event = gw(request).store.get(event_id)
    if event is None:
        raise HTTPException(404, f"event '{event_id}' not found")
    return event.model_dump(mode="json")


@app.get("/risk/explain/{event_id}")
async def explain(request: Request, event_id: str, _: Principal = require(*VIEWER)) -> dict[str, Any]:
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
        "policy_version": event.policy_version,
        "dimensions": {d: {"score": s.score, "method": s.method, "reasons": s.reasons, "details": s.details}
                       for d, s in event.dimension_details.items()},
    }


@app.get("/metrics")
async def get_metrics(request: Request, _: Principal = require(*VIEWER)) -> dict[str, Any]:
    g = gw(request)
    snap = metrics.snapshot()
    snap["events_stored"] = g.store.count()
    snap["pending_approvals"] = len(g.approvals.list(ApprovalStatus.PENDING))
    snap["spans_recorded"] = len(get_finished_spans())
    snap["audit_counts"] = g.store.audit_counts()
    snap["policy_version"] = g.policy.policy_version
    return snap


# ------------------------------------------------------------------- evaluation
@app.get("/evaluation/summary")
async def evaluation_summary(_: Principal = require(*VIEWER)) -> dict[str, Any]:
    """Detection rate / false-positive rate by attack category from the LAST script-generated evaluation
    (``python scripts/evaluate.py``). These need labelled data, so they are not live metrics."""
    import json as _json
    reports = get_settings().reports_dir
    core, ext = reports / "evaluation.json", reports / "evaluation_extended.json"
    if not core.exists():
        raise HTTPException(404, "no evaluation report; run python scripts/evaluate.py")
    data = _json.loads(core.read_text())
    out: dict[str, Any] = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(core.stat().st_mtime)),
                           "source": "reports/evaluation.json", "gateway": {}}
    for mode, g in data.get("gateway", {}).items():
        out["gateway"][mode] = {cat: {k: m.get(k) for k in ("detection_rate", "fpr", "precision", "f1")}
                                for cat, m in g.get("per_category", {}).items()}
        out["gateway"][mode]["_latency_ms"] = g.get("latency_ms")
    if ext.exists():
        e = _json.loads(ext.read_text())
        out["prompt_injection_generalisation"] = {
            name: {mode: {k: m.get(k) for k in ("recall", "fpr", "f1", "roc_auc")} for mode, m in per.items()}
            for name, per in e.get("generalisation", {}).get("results", {}).items()}
    return out


# ------------------------------------------------------------------------ audit
@app.get("/audit/log")
async def audit_log(request: Request, limit: int = Query(200, ge=1, le=2000), kind: str | None = None,
                    _: Principal = require(*VIEWER)) -> list[dict[str, Any]]:
    return gw(request).store.audit_log(limit=limit, kind=kind)


@app.get("/audit/verify")
async def audit_verify(request: Request, _: Principal = require(*VIEWER)) -> dict[str, Any]:
    return gw(request).store.verify_integrity()


@app.get("/audit/heads")
async def audit_heads(request: Request, at: str | None = None, _: Principal = require(*VIEWER)) -> dict[str, Any]:
    """Chain heads (epoch, rows, last hash per table) for off-box verification. ``at=table:rows,...`` adds the
    chain hash after the first ``rows`` rows of each named table."""
    store = gw(request).store
    out = store.heads()
    if at:
        wanted: dict[str, int] = {}
        for item in at.split(",")[:10]:
            table, sep, rows = item.partition(":")
            if not sep or table not in TABLES or not rows.isdigit():
                raise HTTPException(400, "at must be table:rows[,table:rows] with tables " + ", ".join(TABLES))
            wanted[table] = int(rows)
        out["at"] = {t: store.chain_at(t, n) for t, n in wanted.items()}
    return out


# ---------------------------------------------------------------------- approvals
@app.get("/approvals")
async def list_approvals(request: Request, status: ApprovalStatus | None = None,
                         _: Principal = require(*VIEWER)) -> list[dict[str, Any]]:
    return [a.model_dump(mode="json") for a in gw(request).approvals.list(status)]


async def _resolve(request: Request, approval_id: str, approve: bool, body: ApprovalDecisionBody,
                   principal: Principal) -> dict[str, Any]:
    ident = gw(request).policy.identity.get("oidc", {})
    if (request.app.state.auth.oidc is not None and ident.get("require_for_approvals", True)
            and principal.via != "oidc"):
        metrics.record_security("authz_failure")
        gw(request).store.audit("authz_failure", principal=principal.name, role=principal.role,
                                path=request.url.path, method=request.method, reason="approvals require OIDC")
        raise HTTPException(403, "approvals require a signed-in person (OIDC)")
    note = body.note
    if body.reviewer and body.reviewer != principal.name:
        note = f"[label: {body.reviewer}] {note or ''}".strip()
    try:
        item = await gw(request).resolve_approval(approval_id, approve, principal.name, note,
                                                  expected_request_hash=body.request_hash,
                                                  reviewer_ids=principal.identities)
    except ApprovalError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    return item.model_dump(mode="json")


@app.post("/approvals/{approval_id}/approve")
async def approve(request: Request, approval_id: str,
                  body: ApprovalDecisionBody = Body(default_factory=ApprovalDecisionBody),
                  principal: Principal = require(*OPERATOR, limit="approvals")) -> dict[str, Any]:
    return await _resolve(request, approval_id, True, body, principal)


@app.post("/approvals/{approval_id}/deny")
async def deny(request: Request, approval_id: str,
               body: ApprovalDecisionBody = Body(default_factory=ApprovalDecisionBody),
               principal: Principal = require(*OPERATOR, limit="approvals")) -> dict[str, Any]:
    return await _resolve(request, approval_id, False, body, principal)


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


def _start_job(request: Request, model: str, fn: Any, principal: Principal) -> dict[str, Any]:
    if any(j.status == "running" and j.model == model for j in _jobs.values()):
        raise HTTPException(409, f"a {model} training job is already running")
    job = TrainJob(job_id=uuid.uuid4().hex, model=model, started_at=time.time())
    _jobs[job.job_id] = job
    gw(request).store.audit("training_started", principal=principal.name, model=model, job_id=job.job_id)
    threading.Thread(target=_run_job, args=(job, fn, gw(request)), daemon=True).start()
    return job.model_dump()


@app.post("/train/anomaly", status_code=202)
async def train_anomaly(request: Request, seed: int = Query(42, ge=0, le=2**31 - 1),
                        window: int = Query(10, ge=2, le=100),
                        principal: Principal = require(*ADMIN, limit="train")) -> dict[str, Any]:
    from training.train_anomaly_detector import train

    s = get_settings()
    return _start_job(request, "anomaly", lambda: train(
        s.datasets_dir / "processed" / "normal_train.jsonl", s.anomaly_model_file, window, seed, 200), principal)


@app.post("/train/injection", status_code=202)
async def train_injection(request: Request, epochs: int = Query(2, ge=1, le=20),
                          max_train: int | None = Query(None, ge=1),
                          principal: Principal = require(*ADMIN, limit="train")) -> dict[str, Any]:
    from training.train_prompt_classifier import train

    s = get_settings()
    d = s.datasets_dir / "processed"
    return _start_job(request, "injection", lambda: train(
        d / "injection_train.jsonl", d / "injection_val.jsonl", d / "injection_test.jsonl",
        s.injection_classifier_path, base_model=s.injection_base_model, epochs=epochs, max_train=max_train),
        principal)


@app.get("/train/{job_id}")
async def train_status(job_id: str, _: Principal = require(*VIEWER)) -> dict[str, Any]:
    if job_id not in _jobs:
        raise HTTPException(404, "job not found")
    return _jobs[job_id].model_dump()


# ------------------------------------------------------------------ demo helpers
@app.get("/scenarios")
async def scenarios(_: Principal = require(*VIEWER)) -> list[dict[str, str]]:
    from scenarios import SCENARIOS

    return [{"name": n, "title": s.TITLE, "expected": s.EXPECTED} for n, s in SCENARIOS.items()]


@app.post("/scenarios/{name}")
async def run_scenario(request: Request, name: str,
                       _: Principal = require(*OPERATOR, limit="scenarios")) -> dict[str, Any]:
    from scenarios import SCENARIOS

    if name not in SCENARIOS:
        raise HTTPException(404, f"unknown scenario '{name}'")
    return await SCENARIOS[name].run(gw(request))


@app.post("/admin/reset")
async def reset(request: Request, principal: Principal = require(*ADMIN, limit="admin")) -> dict[str, str]:
    """Clear events, approvals, sessions and metrics and re-seed the sandbox (demo convenience)."""
    g = gw(request)
    g.store.clear()
    g.reset_sessions()          # clears the state store: sessions, approvals, duplicates, buckets
    metrics.reset()
    reset_sandbox()
    g.store.audit("admin_reset", principal=principal.name)
    await asyncio.sleep(0)
    return {"status": "reset"}
