"""The security gateway: validate → analyze (6 dimensions) → score → decide → execute/hold/block → audit.

Fail-closed rules:
  * malformed request, oversized payload, invalid tool name → BLOCK (nothing executed)
  * unknown tool / missing agent identity                  → permission score 1.0 + override → BLOCK
  * an analyzer raising or timing out                        → that dimension scores 1.0 (method "error")
  * ML model unavailable/corrupt                             → analyzer falls back to rules (never crashes)
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from typing import Any, Protocol

from opentelemetry.trace import Status, StatusCode

from app.config import Policy, Settings, get_policy
from app.gateway.approval import ApprovalManager, ApprovalRequest
from app.gateway.decision_engine import executes_immediately
from app.gateway.risk_scorer import score_risk
from app.gateway.store import EventStore
from app.mcp.schemas import (
    DIMENSIONS,
    Decision,
    DimensionScore,
    GatewayResponse,
    HistoryEntry,
    RiskExplanation,
    SecurityEvent,
    ToolCallRequest,
)
from app.security.anomaly_detector import AnomalyDetector, BehavioralAnomalyAnalyzer
from app.security.base import AnalysisContext, Analyzer, SessionState
from app.security.external_risk import ExternalRiskAnalyzer
from app.security.permissions import PermissionScopeAnalyzer
from app.security.pii_detector import DataSensitivityAnalyzer, get_detector
from app.security.prompt_injection import (
    PromptInjectionAnalyzer,
    PromptInjectionDetector,
    get_injection_detector,
)
from app.security.tool_risk import ToolRiskAnalyzer
from app.telemetry.logging import audit_logger, get_logger
from app.telemetry.metrics import metrics
from app.telemetry.traces import current_trace_id, get_tracer, span_attributes_for_scores

log = get_logger(__name__)
TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")

# Analyzer order matters: anomaly uses permission/DLP results; external uses DLP/injection.
ANALYZER_ORDER = ("tool_risk", "permission_scope", "data_sensitivity",
                  "prompt_injection", "behavioral_anomaly", "external_risk")


class ToolExecutor(Protocol):
    async def call(self, tool: str, arguments: dict[str, Any]) -> Any: ...


class ToolExecutionError(Exception):
    """Raised by executors when the tool itself fails."""


def default_analyzers(settings: Settings | None = None, policy: Policy | None = None) -> dict[str, Analyzer]:
    """The six analyzers. With ``settings``, the ML-capable ones get dedicated detectors in
    ``settings.detection_mode`` (used to run rule-only and ML gateways side by side);
    otherwise they share the process-wide cached detectors."""
    injection = anomaly = None
    if settings is not None:
        injection = PromptInjectionDetector(settings.detection_mode, settings.injection_model_path)
        anomaly = AnomalyDetector(settings.detection_mode, settings.anomaly_model_file, policy or get_policy())
    return {
        "tool_risk": ToolRiskAnalyzer(),
        "permission_scope": PermissionScopeAnalyzer(),
        "data_sensitivity": DataSensitivityAnalyzer(),
        "prompt_injection": PromptInjectionAnalyzer(injection),
        "behavioral_anomaly": BehavioralAnomalyAnalyzer(anomaly),
        "external_risk": ExternalRiskAnalyzer(),
    }


class SecurityGateway:
    def __init__(self, policy: Policy, settings: Settings, executor: ToolExecutor,
                 store: EventStore, approvals: ApprovalManager,
                 analyzers: dict[str, Analyzer] | None = None) -> None:
        self.policy = policy
        self.settings = settings
        self.executor = executor
        self.store = store
        self.approvals = approvals
        self.analyzers = analyzers or default_analyzers()
        self.sessions: dict[str, SessionState] = {}
        self._recent: dict[str, tuple[float, GatewayResponse]] = {}
        self._lock = asyncio.Lock()
        self.tracer = get_tracer("gateway")

    # ------------------------------------------------------------------ helpers
    def _session_key(self, req: ToolCallRequest) -> str:
        return req.context.session_id or f"agent:{req.agent_id or 'anonymous'}"

    def _validate(self, req: ToolCallRequest) -> str | None:
        if not TOOL_NAME_RE.match(req.tool or ""):
            return "invalid tool name"
        try:
            size = len(json.dumps(req.model_dump(mode="json")))
        except (TypeError, ValueError):
            return "request is not JSON-serialisable"
        if size > self.policy.limits["max_payload_bytes"]:
            return f"payload of {size} bytes exceeds limit of {int(self.policy.limits['max_payload_bytes'])}"
        if req.agent_id is not None and not re.match(r"^[A-Za-z0-9_.:-]{1,64}$", req.agent_id):
            return "invalid agent_id"
        return None

    def _check_duplicate(self, req: ToolCallRequest) -> GatewayResponse | None:
        now = time.time()
        window = self.policy.limits["duplicate_window_seconds"]
        for rid in [k for k, (t, _) in self._recent.items() if now - t > window]:
            self._recent.pop(rid, None)
        if req.request_id and req.request_id in self._recent:
            prev = self._recent[req.request_id][1]
            return prev.model_copy(update={
                "tool_result": None,
                "error": "duplicate request_id; original decision returned, tool not re-executed",
            })
        return None

    async def _run_analyzer(self, name: str, ctx: AnalysisContext) -> DimensionScore:
        timeout = self.policy.limits["analyzer_timeout_seconds"]
        analyzer = self.analyzers[name]
        start = time.perf_counter()
        try:
            result = await asyncio.wait_for(asyncio.to_thread(analyzer.analyze, ctx), timeout)
        except asyncio.TimeoutError:
            metrics.record_error(f"timeout:{name}")
            return DimensionScore(name=name, score=1.0, method="error",
                                  reasons=[f"{name} analyzer timed out after {timeout}s (fail closed)"],
                                  latency_ms=(time.perf_counter() - start) * 1000)
        except Exception as exc:  # noqa: BLE001 — any analyzer failure must fail closed
            log.exception("analyzer %s failed", name)
            metrics.record_error(f"analyzer:{name}")
            return DimensionScore(name=name, score=1.0, method="error",
                                  reasons=[f"{name} analyzer error: {type(exc).__name__} (fail closed)"],
                                  latency_ms=(time.perf_counter() - start) * 1000)
        if not result.latency_ms:
            result.latency_ms = (time.perf_counter() - start) * 1000
        return result

    def _scan_tool_output(self, result: Any, session: SessionState) -> dict[str, Any] | None:
        """Scan text returned by a tool for indirect prompt injection; taint the session if high."""
        text = json.dumps(result, default=str) if not isinstance(result, str) else result
        if not text.strip():
            return None
        detector = getattr(self.analyzers.get("prompt_injection"), "detector", None) or get_injection_detector()
        verdict = detector.score_text(text)
        if verdict["score"] >= self.policy.session["taint_threshold"]:
            session.injection_taint = max(session.injection_taint, verdict["score"])
        return {"score": round(verdict["score"], 4), "method": verdict["method"],
                "tainted": verdict["score"] >= self.policy.session["taint_threshold"]}

    def _blocked_response(self, req: ToolCallRequest, error: str) -> GatewayResponse:
        """Record and return a BLOCK for requests that fail validation before analysis."""
        expl = RiskExplanation(final_score=1.0, decision=Decision.BLOCK, weighted_score=1.0, peak_score=1.0,
                               overrides=["malformed_request"], reasons=[f"Rejected before analysis: {error}"])
        event = SecurityEvent(
            request_id=req.request_id or uuid.uuid4().hex, agent_id=req.agent_id, tool=req.tool[:64],
            session_id=req.context.session_id, parameters={"_redacted": "rejected request"},
            scores={d: 1.0 for d in DIMENSIONS}, composite_score=1.0, decision=Decision.BLOCK,
            explanation=expl, trace_id=current_trace_id(), detection_mode=self.settings.detection_mode,
        )
        self.store.add(event)
        metrics.record_error("validation")
        audit_logger.warning("request rejected", extra={"event": {"event_id": event.event_id, "error": error}})
        return GatewayResponse(decision=Decision.BLOCK, risk_score=1.0, event_id=event.event_id,
                               request_id=event.request_id, reasons=expl.reasons,
                               scores=event.scores, error=error)

    # --------------------------------------------------------------- main path
    async def _analyze(self, req: ToolCallRequest, session: SessionState
                       ) -> tuple[AnalysisContext, dict[str, DimensionScore], RiskExplanation]:
        ctx = AnalysisContext(
            request=req, policy=self.policy, tool_spec=self.policy.tools.get(req.tool),
            manifest=self.policy.agents.get(req.agent_id or ""), session=session,
        )
        for name in ANALYZER_ORDER:
            with self.tracer.start_as_current_span(f"analyzer.{name}") as aspan:
                ctx.prior[name] = await self._run_analyzer(name, ctx)
                aspan.set_attribute("risk.score", ctx.prior[name].score)
                aspan.set_attribute("analyzer.method", ctx.prior[name].method)
        scores = {d: ctx.prior[d] for d in DIMENSIONS}
        return ctx, scores, score_risk(scores, self.policy)

    async def evaluate(self, req: ToolCallRequest) -> dict[str, Any]:
        """Dry run: score a call against a copy of its session without executing, storing or learning."""
        error = self._validate(req)
        if error:
            return {"decision": Decision.BLOCK.value, "risk_score": 1.0, "error": error, "scores": {}, "reasons": [error]}
        live = self.sessions.get(self._session_key(req), SessionState())
        session = SessionState(history=list(live.history), injection_taint=live.injection_taint)
        _, scores, explanation = await self._analyze(req, session)
        return {
            "decision": explanation.decision.value,
            "risk_score": explanation.final_score,
            "scores": {d: round(s.score, 4) for d, s in scores.items()},
            "explanation": explanation.model_dump(mode="json"),
            "dimension_details": {d: s.model_dump(mode="json") for d, s in scores.items()},
        }

    async def handle(self, req: ToolCallRequest) -> GatewayResponse:
        t0 = time.perf_counter()
        with self.tracer.start_as_current_span("gateway.tool_call") as span:
            req = req.model_copy(deep=True)
            req.request_id = req.request_id or uuid.uuid4().hex
            span.set_attribute("request.id", req.request_id)
            span.set_attribute("agent.id", req.agent_id or "")
            span.set_attribute("tool.name", req.tool)

            error = self._validate(req)
            if error:
                span.set_status(Status(StatusCode.ERROR, error))
                return self._blocked_response(req, error)

            async with self._lock:   # serialise per-gateway so session history stays consistent
                dup = self._check_duplicate(req)
                if dup:
                    span.set_attribute("gateway.duplicate", True)
                    return dup
                response = await self._handle_locked(req, span, t0)
                self._recent[req.request_id] = (time.time(), response)
                return response

    async def _handle_locked(self, req: ToolCallRequest, span: Any, t0: float) -> GatewayResponse:
        session = self.sessions.setdefault(self._session_key(req), SessionState())
        ctx, scores, explanation = await self._analyze(req, session)
        decision = explanation.decision

        redacted = get_detector().redact_value(req.parameters)
        event = SecurityEvent(
            request_id=req.request_id or "", trace_id=current_trace_id(), agent_id=req.agent_id,
            session_id=req.context.session_id, tool=req.tool, parameters=redacted,
            scores={d: round(s.score, 4) for d, s in scores.items()}, dimension_details=scores,
            composite_score=explanation.final_score, decision=decision, explanation=explanation,
            detection_mode=self.settings.detection_mode,
        )

        tool_result: Any = None
        approval: ApprovalRequest | None = None
        reasons = list(explanation.reasons)
        if executes_immediately(decision):
            tool_result, event.tool_error = await self._execute(req)
            event.executed = event.tool_error is None
            if event.executed:
                scan = self._scan_tool_output(tool_result, session)
                if scan and scan["tainted"]:
                    reasons.append(f"Tool output contains possible prompt injection ({scan['score']:.2f}); "
                                   "session tainted — later calls will be scrutinised")
        elif decision == Decision.HUMAN_APPROVAL_REQUIRED:
            approval = self.approvals.create(event_id=event.event_id, request=req, redacted_params=redacted,
                                             risk_score=explanation.final_score, reasons=reasons)
            event.approval_id = approval.approval_id
            reasons.append(f"Held for human approval (id {approval.approval_id}, "
                           f"expires in {int(self.approvals.ttl)}s)")
        else:
            reasons.append("Blocked: tool was not executed")

        # Record behaviour (blocked attempts count too) and decay the taint signal.
        current = ctx.prior["behavioral_anomaly"].details.get("current_entry")
        session.history.append(HistoryEntry(**current) if current else HistoryEntry(
            tool=req.tool, category=ctx.tool_spec.category if ctx.tool_spec else "unknown"))
        session.history = session.history[-50:]
        session.injection_taint *= self.policy.session["taint_decay"]
        inj = scores["prompt_injection"].score
        if inj >= self.policy.session["taint_threshold"]:
            session.injection_taint = max(session.injection_taint, inj * self.policy.session["taint_decay"])

        event.latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        self.store.add(event)
        analyzer_latency = {d: s.latency_ms for d, s in scores.items()}
        metrics.record_call(req.agent_id, req.tool, decision.value, explanation.final_score,
                            event.latency_ms, analyzer_latency, event.executed)
        for k, v in span_attributes_for_scores(event.scores).items():
            span.set_attribute(k, v)
        span.set_attribute("risk.composite", explanation.final_score)
        span.set_attribute("gateway.decision", decision.value)
        span.set_attribute("gateway.latency_ms", event.latency_ms)
        span.set_attribute("model.latency_ms", scores["prompt_injection"].latency_ms
                           + scores["behavioral_anomaly"].latency_ms)
        level = audit_logger.info if decision in (Decision.ALLOW, Decision.ALLOW_AND_LOG) else audit_logger.warning
        if decision != Decision.ALLOW or self.settings.log_level == "DEBUG":
            level("tool call decision", extra={"event": {
                "event_id": event.event_id, "request_id": event.request_id, "agent_id": event.agent_id,
                "tool": event.tool, "scores": event.scores, "composite": event.composite_score,
                "decision": decision.value, "latency_ms": event.latency_ms, "parameters": redacted}})

        return GatewayResponse(
            decision=decision, risk_score=explanation.final_score, event_id=event.event_id,
            request_id=event.request_id, reasons=reasons, scores=event.scores,
            tool_result=tool_result, approval_id=approval.approval_id if approval else None,
            error=event.tool_error,
        )

    async def _execute(self, req: ToolCallRequest) -> tuple[Any, str | None]:
        with self.tracer.start_as_current_span("mcp.call_tool") as span:
            span.set_attribute("tool.name", req.tool)
            try:
                return await self.executor.call(req.tool, req.parameters), None
            except ToolExecutionError as exc:
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                metrics.record_error("tool")
                return None, str(exc)

    # ------------------------------------------------------------ approvals
    async def resolve_approval(self, approval_id: str, approve: bool, reviewer: str | None = None,
                               note: str | None = None) -> ApprovalRequest:
        """Approve (and execute) or deny a held call. Raises ApprovalError on 404/409/410."""
        item, raw = self.approvals.resolve(approval_id, approve, reviewer, note)
        event = self.store.get(item.event_id)
        scan: dict[str, Any] | None = None
        if raw is not None:
            result, err = await self._execute(raw)
            item.tool_result, item.tool_error = result, err
            if err is None:
                # Approved output is untrusted too: scan it and taint the originating session.
                async with self._lock:
                    session = self.sessions.setdefault(self._session_key(raw), SessionState())
                    scan = self._scan_tool_output(result, session)
            if event:
                event.executed = err is None
                event.tool_error = err
        if event:
            if scan and scan["tainted"]:
                event.explanation.reasons.append(
                    f"Approved tool output contains possible prompt injection ({scan['score']:.2f}); "
                    "session tainted")
            event.explanation.reasons.append(
                f"Human reviewer {'approved' if approve else 'denied'} the call"
                + (f" ({reviewer})" if reviewer else ""))
            self.store.update_body(event)
        audit_logger.warning("approval resolved", extra={"event": {
            "approval_id": approval_id, "status": item.status.value, "reviewer": reviewer}})
        return item

    def reset_sessions(self) -> None:
        self.sessions.clear()
        self._recent.clear()
