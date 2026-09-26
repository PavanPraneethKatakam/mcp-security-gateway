"""Builds a fully wired SecurityGateway (policy, analyzers, MCP executor, stores)."""

from __future__ import annotations

import secrets
from pathlib import Path

from app.config import Policy, Settings, get_policy, get_settings
from app.gateway.approval import ApprovalManager
from app.gateway.gateway import SecurityGateway, default_analyzers
from app.gateway.state import StateStore, build_state_store
from app.gateway.store import EventStore
from app.mcp.client import MCPToolExecutor
from app.mcp.server import build_tool_server
from app.telemetry.logging import configure_logging, get_logger
from app.telemetry.traces import setup_tracing

log = get_logger(__name__)
_DEV_SECRET = secrets.token_hex(32)   # per-process development secret (never used in production)


def approval_secret(settings: Settings) -> str:
    """The HMAC/encryption secret for approvals. Production requires an explicit, shared value."""
    if settings.approval_secret:
        if len(settings.approval_secret) < 32:
            raise RuntimeError("GATEWAY_APPROVAL_SECRET must be at least 32 characters")
        return settings.approval_secret
    if settings.is_production:
        raise RuntimeError("GATEWAY_APPROVAL_SECRET is required in production (shared by all replicas)")
    return _DEV_SECRET


def build_gateway(settings: Settings | None = None, policy: Policy | None = None,
                  events_db: Path | None = None, detection_mode: str | None = None,
                  state: StateStore | None = None) -> SecurityGateway:
    """Wire a gateway. ``detection_mode`` ("ml" | "rules") overrides the setting and gives this
    gateway its own detectors, so a rule-only and an ML gateway can run in one process.
    ``state`` defaults to the configured backend (GATEWAY_STATE_BACKEND)."""
    settings = settings or get_settings()
    policy = policy or get_policy()
    analyzers = None
    if detection_mode is not None:
        settings = settings.model_copy(update={"detection_mode": detection_mode})
        analyzers = default_analyzers(settings, policy)
    configure_logging(settings.log_level, settings.log_json)
    setup_tracing(otlp_endpoint=settings.otel_exporter_endpoint, console=settings.otel_console)
    secret = approval_secret(settings)
    store = EventStore(events_db or settings.data_dir / "audit_events.db")
    if state is None:
        # An explicit events_db (tests, evaluation) gets its own state next to it; the service uses
        # the configured backend.
        if events_db is not None and settings.state_backend == "sqlite":
            state = build_state_store("sqlite", events_db.with_name(events_db.stem + "-state.db"),
                                      secret, settings.is_production)
        else:
            state = build_state_store(settings.state_backend, settings.state_db_file, secret,
                                      settings.is_production, redis_url=settings.redis_url,
                                      redis_prefix=settings.redis_prefix)
    approvals = ApprovalManager(state, policy.approvals["ttl_seconds"], secret, audit=store.audit)
    executor = MCPToolExecutor(build_tool_server())
    gateway = SecurityGateway(policy, settings, executor, store, approvals, analyzers, state=state)
    for analyzer in gateway.analyzers.values():
        analyzer.warm_up()
    log.info("gateway ready", extra={"event": {"policy_version": policy.policy_version,
                                               "state_backend": state.backend,
                                               "detection_mode": settings.detection_mode}})
    return gateway
