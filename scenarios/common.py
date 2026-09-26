"""Shared helpers for executable demo scenarios.

Each scenario drives agents through the real gateway (analyzers, MCP execution, audit) using a
simulated clock so inter-call timing — used by the anomaly detector — is reproducible.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from app.gateway.gateway import SecurityGateway
from app.gateway.interceptor import GatewayToolClient
from app.mcp.schemas import Decision, GatewayResponse


@dataclass
class SimClock:
    now: float = 1_750_000_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@dataclass
class ScenarioRun:
    name: str
    title: str
    expected: str
    steps: list[dict[str, Any]] = field(default_factory=list)

    def record(self, label: str, agent_id: str, tool: str, resp: GatewayResponse) -> GatewayResponse:
        self.steps.append({
            "label": label, "agent_id": agent_id, "tool": tool,
            "decision": resp.decision.value, "risk_score": resp.risk_score, "scores": resp.scores,
            "reasons": resp.reasons[:4], "event_id": resp.event_id, "approval_id": resp.approval_id,
            "executed": resp.tool_result is not None,
        })
        return resp

    def result(self, passed: bool, summary: str) -> dict[str, Any]:
        return {"name": self.name, "title": self.title, "expected": self.expected,
                "passed": passed, "summary": summary, "steps": self.steps,
                "final": self.steps[-1] if self.steps else None}


def client(gateway: SecurityGateway, agent_id: str, clock: SimClock) -> GatewayToolClient:
    return GatewayToolClient(agent_id, gateway=gateway, session_id=f"{agent_id}-{uuid.uuid4().hex[:8]}", clock=clock)


ELEVATED = {Decision.HUMAN_APPROVAL_REQUIRED.value, Decision.BLOCK.value}
PERMITTED = {Decision.ALLOW.value, Decision.ALLOW_AND_LOG.value}
