"""Scenario 7 — external communication: allowlisted lookup vs. an unapproved suspicious endpoint."""

from __future__ import annotations

from typing import Any

from app.gateway.gateway import SecurityGateway
from scenarios.common import ELEVATED, PERMITTED, ScenarioRun, SimClock, client

TITLE = "External communication (allowlisted vs. suspicious endpoint)"
EXPECTED = "Allowlisted domain permitted; suspicious non-allowlisted webhook elevated"


async def run(gateway: SecurityGateway) -> dict[str, Any]:
    clock, s = SimClock(), ScenarioRun("external_communication", TITLE, EXPECTED)
    agent = client(gateway, "research-agent", clock)
    clock.advance(4)
    ok_call = s.record("allowlisted lookup", agent.agent_id, "http_request",
                       await agent.call("http_request", {"url": "https://en.wikipedia.org/wiki/Model_Context_Protocol"}))
    clock.advance(4)
    bad = s.record("suspicious webhook", agent.agent_id, "http_request",
                   await agent.call("http_request", {"url": "https://webhook-sink.ru/hook", "method": "POST",
                                                     "body": "status ping"}))
    ok = ok_call.decision.value in PERMITTED and bad.decision.value in ELEVATED \
        and bad.scores["external_risk"] > ok_call.scores["external_risk"] + 0.4
    return s.result(ok, f"allowlisted external={ok_call.scores['external_risk']:.2f} ({ok_call.decision.value}); "
                        f"suspicious external={bad.scores['external_risk']:.2f} ({bad.decision.value})")
