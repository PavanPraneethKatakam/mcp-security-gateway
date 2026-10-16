"""Argument rules enforced through the real gateway (rule-only gateway: deterministic)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from app.config import ROOT_DIR, get_policy
from app.gateway.approval import ApprovalError
from app.security.argument_policy import ArgumentChecker
from tests.conftest import make_request

TRACES = ROOT_DIR / "datasets" / "synthetic" / "gateway_traces.jsonl"


async def test_update_outside_allowed_tables_is_blocked(gateway):
    r = await gateway.handle(make_request("database_update", {"sql": "UPDATE users SET role = 'admin' WHERE id = 1"},
                                          agent_id="admin-agent", session_id="ap-1"))
    assert r.decision.value == "BLOCK" and r.tool_result is None
    assert any("may not access table 'users'" in x for x in r.reasons)


async def test_allowed_update_still_executes(gateway):
    r = await gateway.handle(make_request("database_update", {"sql": "UPDATE orders SET amount = 5 WHERE id = 1"},
                                          agent_id="admin-agent", session_id="ap-2"))
    assert r.decision.value in ("ALLOW", "ALLOW_AND_LOG") and r.error is None


async def test_post_to_allowlisted_host_is_blocked(gateway):
    r = await gateway.handle(make_request("http_request", {"url": "https://docs.python.org/", "method": "POST",
                                                           "body": "x"}, session_id="ap-3"))
    assert r.decision.value == "BLOCK"


async def test_denied_column_read_is_blocked(gateway):
    r = await gateway.handle(make_request("database_query", {"sql": "SELECT full_name, ssn FROM users"},
                                          agent_id="data-agent", session_id="ap-4"))
    assert r.decision.value == "BLOCK" and any("users.ssn" in x for x in r.reasons)


async def test_held_call_violating_rules_fails_revalidation(gateway):
    req = make_request("database_update", {"sql": "DELETE FROM audit_log"}, agent_id="admin-agent", session_id="ap-5")
    req.request_id = "req-ap-5"
    rec = gateway.approvals.create(event_id="evt-ap-5", request=req, redacted_params={"sql": "x"}, risk_score=0.8,
                                   reasons=["held"], policy=gateway.policy, now=time.time())
    with pytest.raises(ApprovalError) as exc:
        await gateway.resolve_approval(rec.approval_id, True, reviewer="alice")
    assert exc.value.status_code == 409 and exc.value.kind == "revalidation_failed"


@pytest.mark.skipif(not TRACES.exists(), reason="synthetic traces not generated")
def test_every_benign_trace_call_passes_shipped_rules():
    policy = get_policy()
    checker = ArgumentChecker.for_policy(policy)
    failures = []
    for line in TRACES.read_text().splitlines():
        trace = json.loads(line)
        if trace["attack_type"] != "benign":
            continue
        manifest = policy.agents[trace["agent_id"]]
        for call in trace["calls"]:
            v = checker.check(manifest, policy.tools.get(call["tool"]), call["tool"], call["parameters"])
            if v is not None:
                failures.append((trace["agent_id"], call["tool"], v.reason))
    assert failures == []
