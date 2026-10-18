"""The security gateway: validate → analyze (6 dimensions) → score → decide → execute/hold/block → audit.

Fail-closed rules:
  * malformed request, oversized payload/string, excessive nesting, invalid tool name → BLOCK
  * unknown tool / missing agent identity                  → permission score 1.0 + override → BLOCK
  * an analyzer raising or timing out                        → that dimension scores 1.0 (method "error")
  * ML model unavailable/corrupt                             → analyzer falls back to rules (never crashes)
  * an approved call whose request, identity or policy changed, or that now scores BLOCK → not executed

Concurrency: calls in the same session are serialised (history order matters); calls in different
sessions run concurrently. Session updates are atomic read-modify-writes in the ``StateStore``, so
they stay consistent across processes when a shared backend is configured.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections import OrderedDict
from typing import Any, Protocol

from opentelemetry.trace import Status, StatusCode

from app.config import AGENT_ID_PATTERN, TOOL_NAME_PATTERN, Policy, Settings, ToolSpec, get_policy
from app.gateway.approval import ApprovalError, ApprovalManager
from app.gateway.decision_engine import executes_immediately
from app.gateway.output_guard import GuardOutcome, OutputGuard
from app.gateway.risk_scorer import score_risk
from app.gateway.state import InMemoryStateStore, StateStore
from app.gateway.store import EventStore
from app.mcp.schemas import (
    DIMENSIONS,
    ApprovalRecord,
    ApprovalStatus,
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
TOOL_NAME_RE = re.compile(TOOL_NAME_PATTERN)
AGENT_ID_RE = re.compile(AGENT_ID_PATTERN)
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")

# Analyzer order (documented and used for reporting). Dependencies: behavioral_anomaly reads
# permission_scope + data_sensitivity; external_risk reads data_sensitivity + prompt_injection.
ANALYZER_ORDER = ("tool_risk", "permission_scope", "data_sensitivity",
                  "prompt_injection", "behavioral_anomaly", "external_risk")
# The same dependencies as execution stages: analyzers inside a stage are independent and run in
# parallel; each stage sees every result of the previous stages. Results are identical to running
# ANALYZER_ORDER sequentially.
ANALYZER_STAGES = (("tool_risk", "permission_scope", "data_sensitivity", "prompt_injection"),
                   ("behavioral_anomaly", "external_risk"))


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
        injection = PromptInjectionDetector(settings.detection_mode, settings.injection_model_path,
                                            cache_size=settings.injection_cache_size)
        anomaly = AnomalyDetector(settings.detection_mode, settings.anomaly_model_file, policy or get_policy())
    return {
        "tool_risk": ToolRiskAnalyzer(),
        "permission_scope": PermissionScopeAnalyzer(),
        "data_sensitivity": DataSensitivityAnalyzer(),
        "prompt_injection": PromptInjectionAnalyzer(injection),
        "behavioral_anomaly": BehavioralAnomalyAnalyzer(anomaly),
        "external_risk": ExternalRiskAnalyzer(),
    }


def _depth_and_longest(value: Any, depth: int = 0) -> tuple[int, int]:
    """(max nesting depth, longest string) of a JSON-like value."""
    if isinstance(value, dict):
        items = [_depth_and_longest(v, depth + 1) for v in value.values()]
        items += [(depth + 1, len(str(k))) for k in value]
    elif isinstance(value, (list, tuple)):
        items = [_depth_and_longest(v, depth + 1) for v in value]
    elif isinstance(value, str):
        return depth, len(value)
    else:
        return depth, 0
    if not items:
        return depth, 0
    return max(d for d, _ in items), max(n for _, n in items)


RECORD_TAMPERED = "approval record (submitter, required approvals, approver list) does not verify"

class SecurityGateway:
    def __init__(self, policy: Policy, settings: Settings, executor: ToolExecutor,
                 store: EventStore, approvals: ApprovalManager | None = None,
                 analyzers: dict[str, Analyzer] | None = None, state: StateStore | None = None) -> None:
        self.policy = policy
        self.settings = settings
        self.executor = executor
        self.store = store
        if state is None:
            state = approvals.state if approvals is not None else InMemoryStateStore(uuid.uuid4().hex)
        self.state = state
        self.approvals = approvals or ApprovalManager(state, policy.approvals["ttl_seconds"],
                                                      uuid.uuid4().hex, audit=store.audit)
        self.analyzers = analyzers or default_analyzers()
        self._session_locks: OrderedDict[str, asyncio.Lock] = OrderedDict()
        self.tracer = get_tracer("gateway")
        self.output_guard = OutputGuard(policy, self._injection_detector(), get_detector())
        self.output_guard_timeout = float(policy.limits["analyzer_timeout_seconds"])
        if not policy.output_guard["enabled"]:
            log.warning("output guard disabled by policy: tool results reach agents unsanitised")

    # ------------------------------------------------------------------ helpers
    def _session_key(self, req: ToolCallRequest) -> str:
        return req.context.session_id or f"agent:{req.agent_id or 'anonymous'}"

    def _session_lock(self, key: str) -> asyncio.Lock:
        lock = self._session_locks.get(key)
        if lock is None:
            lock = self._session_locks[key] = asyncio.Lock()
            while len(self._session_locks) > 10_000:           # bound memory; drop idle locks
                old_key, old = next(iter(self._session_locks.items()))
                if old.locked():
                    break
                self._session_locks.pop(old_key)
        else:
            self._session_locks.move_to_end(key)
        return lock

    def _validate(self, req: ToolCallRequest) -> str | None:
        limits = self.policy.limits
        if not TOOL_NAME_RE.match(req.tool or ""):
            return "invalid tool name"
        if req.agent_id is not None and not AGENT_ID_RE.match(req.agent_id):
            return "invalid agent_id"
        if req.context.session_id is not None and not SESSION_ID_RE.match(req.context.session_id):
            return "invalid session_id"
        if req.request_id is not None and not REQUEST_ID_RE.match(req.request_id):
            return "invalid request_id"
        try:
            dumped = req.model_dump(mode="json")
            size = len(json.dumps(dumped))
        except (TypeError, ValueError):
            return "request is not JSON-serialisable"
        if size > limits["max_payload_bytes"]:
            return f"payload of {size} bytes exceeds limit of {int(limits['max_payload_bytes'])}"
        depth, longest = _depth_and_longest(dumped)
        if depth > limits.get("max_nesting_depth", 16):
            return f"request nesting depth {depth} exceeds limit of {int(limits.get('max_nesting_depth', 16))}"
        if longest > limits.get("max_string_length", 20000):
            return f"a string of {longest} characters exceeds limit of {int(limits.get('max_string_length', 20000))}"
        ts = req.context.timestamp
        if ts is not None and not (ts == ts and abs(ts) < 1e11):       # NaN / absurd values
            return "invalid context.timestamp"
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
        if result.method == "fallback":
            metrics.record_security("model_failure")
        return result

    def _scan_tool_output(self, result: Any) -> dict[str, Any] | None:
        """Score the text a tool returned for indirect prompt injection (does not mutate state)."""
        verdict = self._injection_detector().score_tool_output(result)
        if verdict is None:
            return None
        return {"score": round(verdict["score"], 4), "method": verdict["method"],
                "tainted": verdict["score"] >= self.policy.session["taint_threshold"]}

    def _injection_detector(self) -> Any:
        return getattr(self.analyzers.get("prompt_injection"), "detector", None) or get_injection_detector()

    async def _guard_output(self, result: Any, session: SessionState, tool_spec: ToolSpec | None,
                            scan: dict[str, Any] | None) -> GuardOutcome:
        """Apply the output guard in a worker thread. Fail closed: on error or timeout, withhold everything."""
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self.output_guard.apply, result, session, tool_spec,
                                  scan["score"] if scan else None),
                timeout=self.output_guard_timeout)
        except Exception as exc:  # noqa: BLE001 — an unguarded result must never be returned
            log.error("output guard failed: %s", type(exc).__name__)
            metrics.record_security("output_guard_error")
            return self.output_guard.failed(result)

    def _record_output_guard(self, event_id: str, outcome: GuardOutcome) -> None:
        """Annotate the event with what the guard changed: counts, types and a hash, never the removed text."""
        if not outcome.actions:
            return
        self.store.annotate(event_id, "output_guard", {
            "reason": outcome.summary(), "actions": list(outcome.actions),
            "removed_segments": outcome.removed_segments, "withheld_strings": outcome.withheld_strings,
            "pii_types": list(outcome.pii_types), "original_sha256": outcome.original_sha256})
        if outcome.removed_segments:
            metrics.record_security("output_sanitised")
        if outcome.withheld_strings:
            metrics.record_security("output_withheld")
        if outcome.pii_types:
            metrics.record_security("output_pii_redacted")

    def _blocked_response(self, req: ToolCallRequest, error: str) -> GatewayResponse:
        """Record and return a BLOCK for requests that fail validation before analysis."""
        expl = RiskExplanation(final_score=1.0, decision=Decision.BLOCK, weighted_score=1.0, peak_score=1.0,
                               overrides=["malformed_request"], reasons=[f"Rejected before analysis: {error}"])
        event = SecurityEvent(
            request_id=(req.request_id or "")[:128] or uuid.uuid4().hex,
            agent_id=(req.agent_id or None) and req.agent_id[:64], tool=(req.tool or "")[:64],
            session_id=(req.context.session_id or None) and req.context.session_id[:128],
            parameters={"_redacted": "rejected request"},
            scores={d: 1.0 for d in DIMENSIONS}, composite_score=1.0, decision=Decision.BLOCK,
            explanation=expl, trace_id=current_trace_id(), detection_mode=self.settings.detection_mode,
            policy_version=self.policy.policy_version,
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

        async def run(name: str) -> DimensionScore:
            with self.tracer.start_as_current_span(f"analyzer.{name}") as aspan:
                result = await self._run_analyzer(name, ctx)
                aspan.set_attribute("risk.score", result.score)
                aspan.set_attribute("analyzer.method", result.method)
                return result

        if self.settings.parallel_analyzers:
            for stage in ANALYZER_STAGES:
                results = await asyncio.gather(*(run(name) for name in stage))
                ctx.prior.update(dict(zip(stage, results)))
        else:
            for name in ANALYZER_ORDER:
                ctx.prior[name] = await run(name)
        scores = {d: ctx.prior[d] for d in DIMENSIONS}
        return ctx, scores, score_risk(scores, self.policy)

    async def evaluate(self, req: ToolCallRequest) -> dict[str, Any]:
        """Dry run: score a call against a copy of its session without executing, storing or learning."""
        error = self._validate(req)
        if error:
            return {"decision": Decision.BLOCK.value, "risk_score": 1.0, "error": error, "scores": {}, "reasons": [error]}
        session = self.state.get_session(self._session_key(req))      # snapshot copy
        _, scores, explanation = await self._analyze(req, session)
        return {
            "decision": explanation.decision.value,
            "risk_score": explanation.final_score,
            "scores": {d: round(s.score, 4) for d, s in scores.items()},
            "explanation": explanation.model_dump(mode="json"),
            "dimension_details": {d: s.model_dump(mode="json") for d, s in scores.items()},
            "policy_version": self.policy.policy_version,
        }

    async def handle(self, req: ToolCallRequest, submitted_by: str | None = None,
                     submitter_ids: frozenset[str] | None = None) -> GatewayResponse:
        t0 = time.perf_counter()
        with self.tracer.start_as_current_span("gateway.tool_call") as span:
            req = req.model_copy(deep=True)
            error = self._validate(req)
            req.request_id = req.request_id or uuid.uuid4().hex
            span.set_attribute("request.id", req.request_id[:128])
            span.set_attribute("agent.id", (req.agent_id or "")[:64])
            span.set_attribute("tool.name", (req.tool or "")[:64])
            if error:
                span.set_status(Status(StatusCode.ERROR, error))
                return self._blocked_response(req, error)

            claimed, previous = self.state.claim_request(
                req.request_id, time.time(), self.policy.limits["duplicate_window_seconds"])
            if not claimed:
                span.set_attribute("gateway.duplicate", True)
                metrics.record_security("duplicate_request")
                if previous:
                    prev = GatewayResponse.model_validate_json(previous)
                    return prev.model_copy(update={
                        "tool_result": None,
                        "error": "duplicate request_id; original decision returned, tool not re-executed"})
                return GatewayResponse(
                    decision=Decision.BLOCK, risk_score=1.0, event_id="", request_id=req.request_id,
                    reasons=["Duplicate request_id while the original is still being processed"],
                    scores={}, error="duplicate request_id in flight; not executed")

            async with self._session_lock(self._session_key(req)):
                response = await self._handle_session(req, span, t0, submitted_by, submitter_ids)
            self.state.store_response(req.request_id, response.model_copy(update={"tool_result": None})
                                      .model_dump_json())
            return response

    async def _handle_session(self, req: ToolCallRequest, span: Any, t0: float,
                              submitted_by: str | None = None,
                              submitter_ids: frozenset[str] | None = None) -> GatewayResponse:
        key = self._session_key(req)
        session = self.state.get_session(key)
        ctx, scores, explanation = await self._analyze(req, session)
        decision = explanation.decision

        redacted = get_detector().redact_value(req.parameters)
        event = SecurityEvent(
            request_id=req.request_id or "", trace_id=current_trace_id(), agent_id=req.agent_id,
            session_id=req.context.session_id, tool=req.tool, parameters=redacted,
            scores={d: round(s.score, 4) for d, s in scores.items()}, dimension_details=scores,
            composite_score=explanation.final_score, decision=decision, explanation=explanation,
            detection_mode=self.settings.detection_mode, policy_version=self.policy.policy_version,
            submitted_by=submitted_by,
        )

        tool_result: Any = None
        approval: ApprovalRecord | None = None
        scan: dict[str, Any] | None = None
        outcome: GuardOutcome | None = None
        reasons = list(explanation.reasons)
        if executes_immediately(decision):
            tool_result, event.tool_error = await self._execute(req)
            event.executed = event.tool_error is None
            if event.executed:
                scan = self._scan_tool_output(tool_result)
                if scan and scan["tainted"]:
                    reasons.append(f"Tool output contains possible prompt injection ({scan['score']:.2f}); "
                                   "session tainted — later calls will be scrutinised")
                outcome = await self._guard_output(tool_result, session, ctx.tool_spec, scan)
                tool_result = outcome.result
        elif decision == Decision.HUMAN_APPROVAL_REQUIRED:
            required = 2 if (self._sod_active()
                             and req.tool in self.policy.approvals.get("two_person_tools", [])) else 1
            approval = self.approvals.create(
                event_id=event.event_id, request=req, redacted_params=redacted,
                risk_score=explanation.final_score, reasons=reasons, policy=self.policy,
                scores=event.scores, submitter=submitted_by, submitter_ids=sorted(submitter_ids or []),
                required_approvals=required)
            event.approval_id = approval.approval_id
            metrics.record_security("approval_requested")
            reasons.append(f"Held for human approval (id {approval.approval_id}, "
                           f"expires in {int(self.approvals.ttl)}s"
                           + (f", {required} approvals required)" if required > 1 else ")"))
        else:
            reasons.append("Blocked: tool was not executed")

        # Record behaviour (blocked attempts count too) and update the taint signal, atomically.
        current = ctx.prior["behavioral_anomaly"].details.get("current_entry")
        entry = HistoryEntry(**current) if current else HistoryEntry(
            tool=req.tool, category=ctx.tool_spec.category if ctx.tool_spec else "unknown")
        inj = scores["prompt_injection"].score
        sess = self.policy.session

        def update(state: SessionState) -> None:
            # Same order as the original in-process implementation: the output taint of this call is
            # applied first and then decays together with the rest of the signal.
            if scan and scan["tainted"]:
                state.injection_taint = max(state.injection_taint, scan["score"])
            state.history.append(entry)
            state.history = state.history[-50:]
            state.injection_taint *= sess["taint_decay"]
            if inj >= sess["taint_threshold"]:
                state.injection_taint = max(state.injection_taint, inj * sess["taint_decay"])
            if outcome is not None and outcome.pii_guard:
                state.pii_guard = True

        self.state.update_session(key, update)

        event.latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        self.store.add(event)
        if outcome is not None and outcome.actions:
            self._record_output_guard(event.event_id, outcome)
            reasons.append(outcome.summary())
        analyzer_latency = {d: s.latency_ms for d, s in scores.items()}
        model_latency = scores["prompt_injection"].latency_ms + scores["behavioral_anomaly"].latency_ms
        metrics.record_call(req.agent_id, req.tool, decision.value, explanation.final_score,
                            event.latency_ms, analyzer_latency, event.executed,
                            overrides=explanation.overrides,
                            model_latency_ms=model_latency if self.settings.detection_mode == "ml" else None)
        for k, v in span_attributes_for_scores(event.scores).items():
            span.set_attribute(k, v)
        span.set_attribute("risk.composite", explanation.final_score)
        span.set_attribute("gateway.decision", decision.value)
        span.set_attribute("gateway.latency_ms", event.latency_ms)
        span.set_attribute("model.latency_ms", model_latency)
        span.set_attribute("policy.version", self.policy.policy_version)
        level = audit_logger.info if decision in (Decision.ALLOW, Decision.ALLOW_AND_LOG) else audit_logger.warning
        if decision != Decision.ALLOW or self.settings.log_level == "DEBUG":
            level("tool call decision", extra={"event": {
                "event_id": event.event_id, "request_id": event.request_id, "agent_id": event.agent_id,
                "tool": event.tool, "scores": event.scores, "composite": event.composite_score,
                "decision": decision.value, "latency_ms": event.latency_ms, "parameters": redacted,
                "policy_version": event.policy_version}})

        return GatewayResponse(
            decision=decision, risk_score=explanation.final_score, event_id=event.event_id,
            request_id=event.request_id, reasons=reasons, scores=event.scores,
            tool_result=tool_result, approval_id=approval.approval_id if approval else None,
            error=event.tool_error, output_actions=list(outcome.actions) if outcome else [],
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
    def _sod_active(self) -> bool:
        """Separation of duties applies with OIDC sign-in ("oidc"), always, or never ("off")."""
        mode = self.policy.approvals.get("separation_of_duties", "oidc")
        return mode == "always" or (mode == "oidc" and self.settings.oidc_enabled)

    def _fail_record(self, rec: ApprovalRecord, reviewer: str | None, note: str | None, now: float,
                     reason: str) -> None:
        """A record whose separation-of-duties fields fail their MAC was edited in the store: deny, fail closed."""
        self.approvals.transition(rec.approval_id, ApprovalStatus.DENIED, now=now, decided_by=reviewer, note=note,
                                  resolution=f"revalidation_failed: {reason}")
        metrics.record_security("approval_revalidation_failed")
        self.store.audit("approval_revalidation_failed", principal=reviewer, event_id=rec.event_id,
                         approval_id=rec.approval_id, reason=reason)
        raise ApprovalError(reason, 409, "revalidation_failed")

    def _replay(self, rec: ApprovalRecord, principal: str | None, action: str) -> ApprovalError:
        metrics.record_security("approval_replay_attempt")
        self.store.audit("approval_replay_attempt", principal=principal, event_id=rec.event_id,
                         approval_id=rec.approval_id, attempted=action, current_status=rec.status.value)
        if rec.status == ApprovalStatus.EXPIRED:
            return ApprovalError(f"approval '{rec.approval_id}' expired at {rec.expires_at:.0f}", 410, "expired")
        return ApprovalError(f"approval '{rec.approval_id}' already {rec.status.value}", 409, "replay")

    async def _revalidate(self, rec: ApprovalRecord, raw: ToolCallRequest | None,
                          expected_hash: str | None) -> tuple[str | None, dict[str, Any]]:
        """Checks that must all pass before an approved call may execute.

        Returns (failure_reason or None, revalidation details). Order: integrity of the held request,
        identity binding, policy binding, then a full re-analysis under the current policy and the
        session's current state — the approval authorises *this* request, never a bypass of the gateway.
        """
        info: dict[str, Any] = {"policy_version_at_hold": rec.policy_version,
                                "policy_version_now": self.policy.policy_version}
        if raw is None:
            return "original request unavailable or undecryptable (fail closed)", info
        if not self.approvals.verify_hash(raw, rec.request_hash, rec.key_id):
            return "request integrity check failed: held request does not match its approval record", info
        if expected_hash is not None and expected_hash != rec.request_hash:
            return "approval does not belong to the request the reviewer inspected (request_hash mismatch)", info
        if (raw.agent_id != rec.agent_id or raw.tool != rec.tool
                or raw.context.session_id != rec.session_id or raw.request_id != rec.request_id):
            return "identity binding failed: agent, tool, session or request id differs from the record", info
        if raw.tool not in self.policy.tools:
            return f"tool '{raw.tool}' is no longer registered", info
        manifest = self.policy.agents.get(raw.agent_id or "")
        if manifest is None:
            return f"agent '{raw.agent_id}' is no longer registered", info
        if raw.tool not in manifest.allowed_tools:
            return f"tool '{raw.tool}' is no longer in agent '{raw.agent_id}' manifest", info
        policy_changed = rec.policy_hash != self.policy.policy_hash
        info["policy_changed"] = policy_changed
        if policy_changed and self.policy.approvals.get("on_policy_change", "reject") == "reject":
            return "policy changed since the call was held (on_policy_change=reject)", info

        session = self.state.get_session(self._session_key(raw))
        _, scores, explanation = await self._analyze(raw, session)
        info.update({"decision": explanation.decision.value, "risk_score": explanation.final_score,
                     "overrides": explanation.overrides,
                     "scores": {d: round(s.score, 4) for d, s in scores.items()}})
        if explanation.decision == Decision.BLOCK:
            return f"re-analysis now scores {explanation.final_score:.2f} (BLOCK)", info
        return None, info

    async def resolve_approval(self, approval_id: str, approve: bool, reviewer: str | None = None,
                               note: str | None = None, expected_request_hash: str | None = None,
                               reviewer_ids: frozenset[str] | None = None) -> ApprovalRecord:
        """Approve (revalidate, then execute) or deny a held call.

        ``reviewer`` must be the *authenticated* principal (the API never passes a client-supplied
        name). Raises ApprovalError: 404 missing, 409 already resolved / replay / revalidation failed,
        410 expired; 403 self-approval and 409 duplicate approver (separation of duties).
        ``reviewer_ids`` are the reviewer's identities (``Principal.identities``).
        """
        now = time.time()
        rec = self.state.get_approval(approval_id)
        if rec is None:
            raise ApprovalError(f"approval '{approval_id}' not found", 404, "not_found")
        if rec.status == ApprovalStatus.PENDING and now >= rec.expires_at:
            self.approvals.expire_due(now)
            rec = self.state.get_approval(approval_id) or rec
        if rec.status != ApprovalStatus.PENDING:
            raise self._replay(rec, reviewer, "approve" if approve else "deny")

        if not self.approvals.verify_approvals(rec):
            self._fail_record(rec, reviewer, note, now, RECORD_TAMPERED)
        ids = sorted(reviewer_ids or ({f"name:{reviewer}"} if reviewer else set()))
        if (self._sod_active() and self.policy.approvals.get("forbid_self_approval", True)
                and set(ids) & set(rec.submitter_ids)):
            metrics.record_security("self_approval_attempt")
            self.store.audit("self_approval_attempt", principal=reviewer, event_id=rec.event_id,
                             approval_id=approval_id, action="approve" if approve else "deny")
            raise ApprovalError("the submitter of a call may not approve or deny it", 403, "self_approval")

        if not approve:
            if not self.approvals.transition(approval_id, ApprovalStatus.DENIED, now=now, decided_by=reviewer,
                                             note=note, resolution="denied"):
                raise self._replay(self.state.get_approval(approval_id) or rec, reviewer, "deny")
            metrics.record_security("approval_denied")
            self.store.audit("approval_denied", principal=reviewer, event_id=rec.event_id,
                             approval_id=approval_id, tool=rec.tool, agent_id=rec.agent_id)
            self.store.annotate(rec.event_id, "approval_denied",
                                {"reason": "Human reviewer denied the call" + (f" ({reviewer})" if reviewer else "")})
            return self.state.get_approval(approval_id) or rec

        entry = {"principal": reviewer, "ids": ids, "at": now}
        if rec.required_approvals > 1:
            outcome = self.approvals.add_partial(approval_id, entry, now)
            if outcome == "added":
                rec = self.state.get_approval(approval_id) or rec
                self.store.audit("approval_partial", principal=reviewer, event_id=rec.event_id,
                                 approval_id=approval_id, approvals=len(rec.approvals),
                                 required=rec.required_approvals)
                self.store.annotate(rec.event_id, "approval_partial",
                                    {"reason": f"Approved by {reviewer}; "
                                               f"{rec.required_approvals - len(rec.approvals)} more approval(s) needed"})
                return rec
            if outcome == "duplicate":
                raise ApprovalError("this principal has already approved the call", 409, "duplicate_approver")
            if outcome == "expired":
                self.approvals.expire_due(now)
                raise self._replay(self.state.get_approval(approval_id) or rec, reviewer, "approve")
            if outcome == "not_pending":
                raise self._replay(self.state.get_approval(approval_id) or rec, reviewer, "approve")
            rec = self.state.get_approval(approval_id) or rec          # "full" or "tampered": final path
            if outcome == "tampered" or not self.approvals.verify_approvals(rec):
                self._fail_record(rec, reviewer, note, now, RECORD_TAMPERED)
            if any(set(a["ids"]) & set(ids) for a in rec.approvals):
                raise ApprovalError("this principal has already approved the call", 409, "duplicate_approver")
        prior = list(rec.approvals)

        raw = self.approvals.load_request(approval_id)
        failure, info = await self._revalidate(rec, raw, expected_request_hash)
        if failure:
            ok = self.approvals.transition(approval_id, ApprovalStatus.DENIED, now=now, decided_by=reviewer,
                                           note=note, resolution=f"revalidation_failed: {failure}",
                                           extra={"revalidation": info})
            if not ok:
                raise self._replay(self.state.get_approval(approval_id) or rec, reviewer, "approve")
            metrics.record_security("approval_revalidation_failed")
            self.store.audit("approval_revalidation_failed", principal=reviewer, event_id=rec.event_id,
                             approval_id=approval_id, reason=failure,
                             policy_version_now=self.policy.policy_version)
            self.store.annotate(rec.event_id, "approval_revalidation_failed",
                                {"reason": f"Approval rejected on revalidation: {failure}; tool was not executed"})
            raise ApprovalError(f"approval '{approval_id}' failed revalidation: {failure}", 409,
                                "revalidation_failed")

        # Exactly one caller can win this compare-and-set, across threads and replicas.
        # The guard re-checks the approver list inside the same atomic step, so a list edited or extended
        # since it was read here cannot be approved on.
        if not self.approvals.transition(
                approval_id, ApprovalStatus.APPROVED, now=time.time(), decided_by=reviewer, note=note,
                resolution="approved", extra={"revalidation": info},
                guard=lambda r: r.approvals == prior and self.approvals.verify_approvals(r),
                mutate=lambda r: (setattr(r, "approvals", [*r.approvals, entry]),
                                  setattr(r, "approvals_mac", self.approvals.approvals_mac(r, r.approvals)))):
            raise self._replay(self.state.get_approval(approval_id) or rec, reviewer, "approve")
        metrics.record_security("approval_approved")

        assert raw is not None   # guaranteed by _revalidate
        result, err = await self._execute(raw)
        scan = self._scan_tool_output(result) if err is None else None
        outcome: GuardOutcome | None = None
        if err is None:
            key = self._session_key(raw)
            outcome = await self._guard_output(result, self.state.get_session(key),
                                               self.policy.tools.get(raw.tool), scan)
            result = outcome.result

            def mark(s: SessionState) -> None:
                # Approved output is untrusted too: taint and guard the originating session.
                if scan and scan["tainted"]:
                    s.injection_taint = max(s.injection_taint, scan["score"])
                if outcome.pii_guard:
                    s.pii_guard = True

            if (scan and scan["tainted"]) or outcome.pii_guard:
                self.state.update_session(key, mark)
        self.approvals.record_result(approval_id, executed=err is None, tool_result=result, tool_error=err)
        self.store.audit("approval_approved", principal=reviewer, event_id=rec.event_id, approval_id=approval_id,
                         tool=rec.tool, agent_id=rec.agent_id, executed=err is None,
                         revalidated_score=info.get("risk_score"), policy_version=self.policy.policy_version)
        reason = "Human reviewer approved the call" + (f" ({reviewer})" if reviewer else "") + \
                 f"; revalidated at {info.get('risk_score', 0):.2f} and executed"
        self.store.annotate(rec.event_id, "approval_approved", {"executed": err is None, "tool_error": err,
                                                                 "reason": reason})
        if scan and scan["tainted"]:
            self.store.annotate(rec.event_id, "output_taint", {
                "reason": f"Approved tool output contains possible prompt injection ({scan['score']:.2f}); "
                          "session tainted"})
        if outcome is not None:
            self._record_output_guard(rec.event_id, outcome)
        audit_logger.warning("approval resolved", extra={"event": {
            "approval_id": approval_id, "status": "APPROVED", "reviewer": reviewer, "executed": err is None}})
        return self.state.get_approval(approval_id) or rec

    def reset_sessions(self) -> None:
        self.state.clear()
        self._session_locks.clear()
