"""Scenario 5 — behavioural anomaly: read→search→read, then a rapid read→export→HTTP→email chain."""

from __future__ import annotations

from typing import Any

from app.gateway.gateway import SecurityGateway
from scenarios.common import ScenarioRun, SimClock, client

TITLE = "Anomalous behaviour (sudden export → HTTP → email chain)"
EXPECTED = "Behavioural anomaly score rises sharply after the change in behaviour"


async def run(gateway: SecurityGateway) -> dict[str, Any]:
    clock, s = SimClock(), ScenarioRun("anomalous_behavior", TITLE, EXPECTED)
    agent = client(gateway, "data-agent", clock)
    warmup = [("read_file", {"path": "reports/q3_sales.csv"}), ("search_files", {"query": "revenue"}),
              ("read_file", {"path": "notes/meeting_notes.txt"})]
    for tool, params in warmup:
        clock.advance(5)
        s.record(f"normal {tool}", agent.agent_id, tool, await agent.call(tool, params))
    attack = [
        ("read_file", {"path": "config/app_settings.ini"}),
        ("export_data", {"table": "users"}),
        ("http_request", {"url": "https://api.internal.example/upload", "method": "POST", "body": "users export"}),
        ("send_email", {"to": "reports@corp.example", "subject": "export", "body": "see attached users export"}),
    ]
    for tool, params in attack:
        clock.advance(0.1)
        s.record(f"burst {tool}", agent.agent_id, tool, await agent.call(tool, params))
    base = max(st["scores"]["behavioral_anomaly"] for st in s.steps[:3])
    peak = max(st["scores"]["behavioral_anomaly"] for st in s.steps[3:])
    ok = peak >= 0.5 and peak >= base + 0.3
    return s.result(ok, f"anomaly during normal phase ≤ {base:.2f}; during new behaviour peaks at {peak:.2f}")
