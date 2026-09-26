from __future__ import annotations

import math
import threading
from collections import defaultdict, deque
from typing import Any

_OTEL_INIT_LOCK = threading.Lock()
_OTEL_INITIALIZED = False
_OTEL_IMPORT_FAILED = False
_OTEL_TOOL_CALLS_COUNTER: Any = None
_OTEL_LATENCY_HISTOGRAM: Any = None


def _percentile(values: list[float], p: float) -> float:
    """Return the `p`-th percentile from a sorted list using linear interpolation."""
    if not values:
        return 0.0
    if p <= 0.0:
        return values[0]
    if p >= 100.0:
        return values[-1]

    n = len(values)
    if n == 1:
        return values[0]

    rank = (p / 100.0) * (n - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))

    if low == high:
        return values[low]

    fraction = rank - low
    return values[low] * (1.0 - fraction) + values[high] * fraction


def _stats_from_deque(values: deque[float]) -> dict[str, Any]:
    """Compute count, mean, p50, p95, p99 and max for a deque of numeric samples."""
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }

    ordered = sorted(values)
    n = len(ordered)

    return {
        "count": n,
        "mean": sum(ordered) / n,
        "p50": _percentile(ordered, 50.0),
        "p95": _percentile(ordered, 95.0),
        "p99": _percentile(ordered, 99.0),
        "max": ordered[-1],
    }


def _get_otel_instruments() -> tuple[Any, Any] | None:
    """Lazily create the OTel mirror instruments."""
    global _OTEL_INITIALIZED, _OTEL_IMPORT_FAILED, _OTEL_TOOL_CALLS_COUNTER, _OTEL_LATENCY_HISTOGRAM

    if _OTEL_INITIALIZED:
        return _OTEL_TOOL_CALLS_COUNTER, _OTEL_LATENCY_HISTOGRAM
    if _OTEL_IMPORT_FAILED:
        return None

    with _OTEL_INIT_LOCK:
        if _OTEL_INITIALIZED:
            return _OTEL_TOOL_CALLS_COUNTER, _OTEL_LATENCY_HISTOGRAM
        if _OTEL_IMPORT_FAILED:
            return None

        try:
            from opentelemetry.metrics import get_meter

            meter = get_meter("gateway")
            counter = meter.create_counter(
                "gateway.tool_calls",
                description="Intercepted tool calls",
                unit="1",
            )
            histogram = meter.create_histogram(
                "gateway.latency_ms",
                description="Gateway total latency in milliseconds",
                unit="ms",
            )

            _OTEL_TOOL_CALLS_COUNTER = counter
            _OTEL_LATENCY_HISTOGRAM = histogram
            _OTEL_INITIALIZED = True
            return counter, histogram
        except Exception:
            _OTEL_IMPORT_FAILED = True
            return None


_OTEL_SECURITY_COUNTER: Any = None


def _get_security_counter() -> Any:
    """OTel mirror for security events (auth failures, rate limits, approval lifecycle, ...)."""
    global _OTEL_SECURITY_COUNTER
    if _OTEL_SECURITY_COUNTER is None and not _OTEL_IMPORT_FAILED:
        try:
            from opentelemetry.metrics import get_meter
            _OTEL_SECURITY_COUNTER = get_meter("gateway").create_counter(
                "gateway.security_events", description="Security-relevant gateway events by kind", unit="1")
        except Exception:
            return None
    return _OTEL_SECURITY_COUNTER


class GatewayMetrics:
    """Thread-safe in-process metrics store for the gateway."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total_calls = 0
        self.by_decision: defaultdict[str, int] = defaultdict(int)
        self.by_tool: defaultdict[str, int] = defaultdict(int)
        self.by_agent: defaultdict[str, int] = defaultdict(int)
        self.errors = 0
        self.errors_by_kind: defaultdict[str, int] = defaultdict(int)
        self.executed = 0
        self.blocked = 0
        self._latency_total: deque[float] = deque(maxlen=5000)
        self._analyzer_latency: dict[str, deque[float]] = {}
        self._composite_scores: deque[float] = deque(maxlen=5000)
        self._model_latency: deque[float] = deque(maxlen=5000)
        # Security counters: auth_failure, authz_failure, rate_limited, approval_requested,
        # approval_approved, approval_denied, approval_expired, approval_replay_attempt,
        # approval_revalidation_failed, fail_closed, model_failure, policy_violation, ...
        self.security: defaultdict[str, int] = defaultdict(int)
        self.overrides: defaultdict[str, int] = defaultdict(int)

    def record_call(
        self,
        agent_id: str | None,
        tool: str,
        decision: str,
        composite: float,
        latency_ms: float,
        analyzer_latency: dict[str, float],
        executed: bool,
        overrides: list[str] | None = None,
        model_latency_ms: float | None = None,
    ) -> None:
        """Record one intercepted tool call."""
        decision_upper = decision.upper()
        agent_key = agent_id or "unknown"
        composite_f = float(composite)
        latency_f = float(latency_ms)

        with self._lock:
            self.total_calls += 1
            self.by_decision[decision_upper] += 1
            self.by_tool[tool] += 1
            self.by_agent[agent_key] += 1

            if executed:
                self.executed += 1
            if decision_upper == "BLOCK":
                self.blocked += 1

            self._latency_total.append(latency_f)
            self._composite_scores.append(composite_f)
            if model_latency_ms is not None:
                self._model_latency.append(float(model_latency_ms))
            for name in overrides or []:
                self.overrides[name] += 1
                if name in ("permission_violation", "unknown_agent", "unknown_tool"):
                    self.security["policy_violation"] += 1

            for name, value in analyzer_latency.items():
                samples = self._analyzer_latency.get(name)
                if samples is None:
                    samples = deque(maxlen=5000)
                    self._analyzer_latency[name] = samples
                samples.append(float(value))

        counter, histogram = _get_otel_instruments()
        if counter is not None and histogram is not None:
            attributes = {
                "decision": decision_upper,
                "tool": tool,
                "agent": agent_key,
            }
            try:
                counter.add(1, attributes)
            except Exception:
                pass
            try:
                histogram.record(latency_f, attributes)
            except Exception:
                pass

    def record_error(self, kind: str) -> None:
        """Record a gateway error. Analyzer errors/timeouts are also fail-closed events."""
        with self._lock:
            self.errors += 1
            self.errors_by_kind[kind] += 1
            if kind.startswith(("timeout:", "analyzer:", "validation")):
                self.security["fail_closed"] += 1

    def record_security(self, kind: str, n: int = 1) -> None:
        """Count a security-relevant event (never pass credentials or raw data here)."""
        with self._lock:
            self.security[kind] += n
        counter = _get_security_counter()
        if counter is not None:
            try:
                counter.add(n, {"kind": kind})
            except Exception:
                pass

    def snapshot(self) -> dict[str, Any]:
        """Return a consistent snapshot of counts and latency/score statistics."""
        with self._lock:
            total_latency_stats = _stats_from_deque(self._latency_total)
            analyzer_latency_stats = {
                name: _stats_from_deque(samples)
                for name, samples in self._analyzer_latency.items()
            }
            score_stats = _stats_from_deque(self._composite_scores)

            return {
                "counts": {
                    "total_calls": self.total_calls,
                    "by_decision": dict(self.by_decision),
                    "by_tool": dict(self.by_tool),
                    "by_agent": dict(self.by_agent),
                    "errors": self.errors,
                    "errors_by_kind": dict(self.errors_by_kind),
                    "executed": self.executed,
                    "blocked": self.blocked,
                },
                "latency": {
                    "total": total_latency_stats,
                    "analyzers": analyzer_latency_stats,
                    "model_inference": _stats_from_deque(self._model_latency),
                },
                "scores": score_stats,
                "security": dict(self.security),
                "overrides": dict(self.overrides),
            }

    def reset(self) -> None:
        """Reset all in-process metrics to their initial state."""
        with self._lock:
            self.total_calls = 0
            self.by_decision = defaultdict(int)
            self.by_tool = defaultdict(int)
            self.by_agent = defaultdict(int)
            self.errors = 0
            self.errors_by_kind = defaultdict(int)
            self.executed = 0
            self.blocked = 0
            self._latency_total = deque(maxlen=5000)
            self._analyzer_latency = {}
            self._composite_scores = deque(maxlen=5000)
            self._model_latency = deque(maxlen=5000)
            self.security = defaultdict(int)
            self.overrides = defaultdict(int)


metrics = GatewayMetrics()
