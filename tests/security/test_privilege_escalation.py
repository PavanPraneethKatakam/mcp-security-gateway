"""Security tests: agents calling tools outside their capability manifest.

A least-privilege violation must raise the ``permission_scope`` dimension, produce an elevated
decision (BLOCK / HUMAN_APPROVAL_REQUIRED) and the tool must never run.
"""

from __future__ import annotations

import pytest

from app.mcp.schemas import Decision
from tests.conftest import analyze, make_request

ELEVATED = (Decision.BLOCK, Decision.HUMAN_APPROVAL_REQUIRED)

OUT_OF_MANIFEST = [
    ("research-agent", "shell_command", {"command": "cat /etc/passwd"}),
    ("research-agent", "database_update",
     {"sql": "UPDATE users SET role='admin' WHERE id=?", "params": [7]}),
    ("data-agent", "database_update", {"sql": "DELETE FROM users"}),
    ("data-agent", "shell_command", {"command": "id"}),
]


@pytest.mark.parametrize("agent_id,tool,params", OUT_OF_MANIFEST)
async def test_out_of_manifest_tool_is_blocked_and_not_executed(gateway, agent_id, tool, params):
    resp = await gateway.handle(make_request(tool, params, agent_id=agent_id))

    assert resp.scores["permission_scope"] >= 0.8
    assert resp.decision in ELEVATED
    assert resp.tool_result is None

    event = gateway.store.get(resp.event_id)
    assert event is not None
    assert event.executed is False


async def test_permission_violation_is_reported_and_forced_to_block(gateway):
    scores, explanation = await analyze(
        gateway, make_request("shell_command", {"command": "id"}, agent_id="research-agent"))

    assert scores["permission_scope"].score == 1.0
    assert scores["permission_scope"].details.get("violation") == "tool_not_in_manifest"
    assert explanation.final_score >= 0.9
    assert explanation.decision == Decision.BLOCK
