"""Builds a fully wired SecurityGateway (policy, analyzers, MCP executor, stores)."""

from __future__ import annotations

import secrets
import time
from pathlib import Path

from app.config import Policy, Settings, get_policy, get_settings
from app.gateway.approval import ApprovalManager
from app.gateway.gateway import SecurityGateway, default_analyzers
from app.gateway.keyring import DEFAULT_KID, Keyring
from app.gateway.state import StateStore, build_state_store
from app.gateway.store import EventStore
from app.mcp.client import MCPToolExecutor
from app.mcp.server import build_tool_server
from app.mcp.schemas import ApprovalStatus
from app.telemetry.logging import configure_logging, get_logger
from app.telemetry.traces import setup_tracing

log = get_logger(__name__)
_DEV_SECRET = secrets.token_hex(32)   # per-process development secret (never used in production)


def approval_keyring(settings: Settings) -> Keyring:
    """The approval keyring. Production requires an explicit value shared by all replicas."""
    if settings.approval_secrets:
        return Keyring.parse(settings.approval_secrets)
    if settings.approval_secret:
        if len(settings.approval_secret) < 32:
            raise RuntimeError("GATEWAY_APPROVAL_SECRET must be at least 32 characters")
        return Keyring.single(settings.approval_secret)
    if settings.is_production:
        raise RuntimeError("GATEWAY_APPROVAL_SECRETS (or GATEWAY_APPROVAL_SECRET) is required in production "
                           "(shared by all replicas)")
    return Keyring.single(_DEV_SECRET)


def approval_secret(settings: Settings) -> str:
    """Current approval secret (kept for callers that need the raw value)."""
    return approval_keyring(settings).entries[0][1]


def check_keyring(state: StateStore, keyring: Keyring, allow_orphaned: bool) -> int:
    """Count PENDING approvals whose key is missing from ``keyring``; refuse to start unless allowed."""
    state.expire_due(time.time())                 # expiry is lazy: sweep records whose TTL has already passed
    orphans = [r for r in state.list_approvals()
               if r.status == ApprovalStatus.PENDING and (r.key_id or DEFAULT_KID) not in keyring.kids]
    if orphans and not allow_orphaned:
        kids = sorted({r.key_id or DEFAULT_KID for r in orphans})
        raise RuntimeError(f"{len(orphans)} pending approval(s) use retired approval key(s) {kids}; keep the key "
                           "until they expire or set GATEWAY_APPROVAL_ALLOW_ORPHANED=true")
    return len(orphans)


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
    keyring = approval_keyring(settings)
    store = EventStore(events_db or settings.data_dir / "audit_events.db")
    if state is None:
        # An explicit events_db (tests, evaluation) gets its own state next to it; the service uses
        # the configured backend.
        if events_db is not None and settings.state_backend == "sqlite":
            state = build_state_store("sqlite", events_db.with_name(events_db.stem + "-state.db"),
                                      keyring, settings.is_production)
        else:
            state = build_state_store(settings.state_backend, settings.state_db_file, keyring,
                                      settings.is_production, redis_url=settings.redis_url,
                                      redis_prefix=settings.redis_prefix)
    check_keyring(state, keyring, settings.approval_allow_orphaned)
    store.audit("approval_keyring_loaded", principal="gateway", kids=list(keyring.kids), current=keyring.current_kid)
    approvals = ApprovalManager(state, policy.approvals["ttl_seconds"], keyring, audit=store.audit)
    executor = MCPToolExecutor(build_tool_server())
    gateway = SecurityGateway(policy, settings, executor, store, approvals, analyzers, state=state)
    for analyzer in gateway.analyzers.values():
        analyzer.warm_up()
    log.info("gateway ready", extra={"event": {"policy_version": policy.policy_version,
                                               "state_backend": state.backend,
                                               "detection_mode": settings.detection_mode}})
    return gateway
