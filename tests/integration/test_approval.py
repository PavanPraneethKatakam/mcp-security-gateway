"""Human-in-the-loop approvals: the approval records (``app.gateway.approval``), the gateway's
revalidating resolution path and the HTTP API.

Approvals are created through the real gateway path (a call that scores HUMAN_APPROVAL_REQUIRED) or,
where a test needs control over timing, through ``ApprovalManager.create`` with the same arguments
the gateway uses. Resolution always goes through ``SecurityGateway.resolve_approval`` — the only code
path that can execute an approved call.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.gateway.approval import ApprovalError, ApprovalStatus
from app.main import app
from tests.conftest import make_request


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        test_client.post("/admin/reset")
        yield test_client


def _pending(gateway: Any, event_id: str = "evt-approval", *, ttl_ago: float = 0.0,
             path: str = "notes/meeting_notes.txt", session_id: str | None = None):
    """Create a pending approval with the same arguments ``SecurityGateway`` uses."""
    req = make_request("read_file", {"path": path}, session_id=session_id)
    req.request_id = f"req-{event_id}"
    return gateway.approvals.create(
        event_id=event_id, request=req, redacted_params={"path": "***redacted***"},
        risk_score=0.82, reasons=["held for human review"], policy=gateway.policy,
        now=time.time() - ttl_ago,
    )


async def test_pending_approval_can_be_approved(gateway):
    item = _pending(gateway)

    assert item.status is ApprovalStatus.PENDING
    assert item.expires_at > item.created_at
    assert item.tool == "read_file"
    assert item.agent_id == "research-agent"
    assert item.parameters == {"path": "***redacted***"}
    assert item.policy_version == gateway.policy.policy_version
    assert len(item.request_hash) == 64
    assert [a.approval_id for a in gateway.approvals.list(ApprovalStatus.PENDING)] == [item.approval_id]

    resolved = await gateway.resolve_approval(item.approval_id, True, reviewer="alice", note="looks fine")

    assert resolved.status is ApprovalStatus.APPROVED
    assert resolved.decided_by == "alice"
    assert resolved.note == "looks fine"
    assert resolved.decided_at is not None
    assert resolved.executed is True and resolved.tool_error is None
    assert resolved.revalidation and resolved.revalidation["decision"] != "BLOCK"
    assert gateway.approvals.list(ApprovalStatus.PENDING) == []
    assert gateway.state.get_raw_request(item.approval_id) is None      # raw data deleted

    with pytest.raises(ApprovalError) as excinfo:
        await gateway.resolve_approval(item.approval_id, True)
    assert excinfo.value.status_code == 409


async def test_denied_approval_never_executes(gateway):
    item = _pending(gateway, "evt-deny")

    resolved = await gateway.resolve_approval(item.approval_id, False, reviewer="bob", note="not needed")

    assert resolved.status is ApprovalStatus.DENIED
    assert resolved.decided_by == "bob"
    assert resolved.executed is False and resolved.tool_result is None
    assert gateway.state.get_raw_request(item.approval_id) is None
    assert gateway.approvals.get(item.approval_id).status is ApprovalStatus.DENIED


async def test_unknown_approval_raises_not_found(gateway):
    with pytest.raises(ApprovalError) as excinfo:
        gateway.approvals.get("missing-approval")
    assert excinfo.value.status_code == 404

    with pytest.raises(ApprovalError) as excinfo:
        await gateway.resolve_approval("missing-approval", True)
    assert excinfo.value.status_code == 404


async def test_expired_approval_cannot_be_approved(gateway):
    ttl = gateway.approvals.ttl
    item = _pending(gateway, "evt-expired", ttl_ago=ttl + 5)

    assert gateway.approvals.get(item.approval_id).status is ApprovalStatus.EXPIRED

    with pytest.raises(ApprovalError) as excinfo:
        await gateway.resolve_approval(item.approval_id, True)
    assert excinfo.value.status_code == 410
    assert "expired" in str(excinfo.value)

    expired = {a.approval_id for a in gateway.approvals.list(ApprovalStatus.EXPIRED)}
    assert item.approval_id in expired
    kinds = [r["kind"] for r in gateway.store.audit_log()]
    assert "approval_expired" in kinds and "approval_replay_attempt" in kinds


def test_approval_endpoints_approve_and_deny(client):
    gateway = app.state.gateway
    approve_item = _pending(gateway, "evt-http-approve")
    deny_item = _pending(gateway, "evt-http-deny")

    listed = client.get("/approvals", params={"status": ApprovalStatus.PENDING.value})
    assert listed.status_code == 200
    ids = {item["approval_id"] for item in listed.json()}
    assert {approve_item.approval_id, deny_item.approval_id} <= ids

    approved = client.post(f"/approvals/{approve_item.approval_id}/approve",
                           json={"reviewer": "carol", "note": "ok"})
    assert approved.status_code == 200
    approved_body = approved.json()
    assert approved_body["status"] == ApprovalStatus.APPROVED.value
    # Attributed to the authenticated principal, never to the client-supplied reviewer label.
    assert approved_body["decided_by"] == "local-dev"
    assert approved_body["note"] == "[label: carol] ok"

    denied = client.post(f"/approvals/{deny_item.approval_id}/deny", json={"reviewer": "dave"})
    assert denied.status_code == 200
    assert denied.json()["status"] == ApprovalStatus.DENIED.value

    assert client.post("/approvals/missing-approval/approve", json={}).status_code == 404


def test_expired_approval_is_rejected_with_410_over_http(client):
    gateway = app.state.gateway
    item = _pending(gateway, "evt-http-expired", ttl_ago=gateway.approvals.ttl + 5)

    response = client.post(f"/approvals/{item.approval_id}/approve", json={"reviewer": "erin"})

    assert response.status_code == 410
    assert "expired" in response.json()["detail"]


async def test_approved_tool_output_is_scanned_and_taints_the_session(gateway):
    item = _pending(gateway, "evt-taint", path="research/untrusted_webpage.html", session_id="approval-taint")

    resolved = await gateway.resolve_approval(item.approval_id, approve=True, reviewer="tester")

    assert resolved.tool_error is None and resolved.executed
    session = gateway.state.get_session("approval-taint")
    assert session.injection_taint >= gateway.policy.session["taint_threshold"]
