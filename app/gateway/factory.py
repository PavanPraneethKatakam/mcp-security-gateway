"""Builds a fully wired SecurityGateway (policy, analyzers, MCP executor, stores)."""

from __future__ import annotations

from pathlib import Path

from app.config import Policy, Settings, get_policy, get_settings
from app.gateway.approval import ApprovalManager
from app.gateway.gateway import SecurityGateway, default_analyzers
from app.gateway.store import EventStore
from app.mcp.client import MCPToolExecutor
from app.mcp.server import build_tool_server
from app.telemetry.logging import configure_logging
from app.telemetry.traces import setup_tracing


def build_gateway(settings: Settings | None = None, policy: Policy | None = None,
                  events_db: Path | None = None, detection_mode: str | None = None) -> SecurityGateway:
    """Wire a gateway. ``detection_mode`` ("ml" | "rules") overrides the setting and gives this
    gateway its own detectors, so a rule-only and an ML gateway can run in one process."""
    settings = settings or get_settings()
    policy = policy or get_policy()
    analyzers = None
    if detection_mode is not None:
        settings = settings.model_copy(update={"detection_mode": detection_mode})
        analyzers = default_analyzers(settings, policy)
    configure_logging(settings.log_level, settings.log_json)
    setup_tracing(otlp_endpoint=settings.otel_exporter_endpoint, console=settings.otel_console)
    store = EventStore(events_db or settings.data_dir / "audit_events.db")
    approvals = ApprovalManager(ttl_seconds=policy.approvals["ttl_seconds"])
    executor = MCPToolExecutor(build_tool_server())
    gateway = SecurityGateway(policy, settings, executor, store, approvals, analyzers)
    for analyzer in gateway.analyzers.values():
        analyzer.warm_up()
    return gateway
