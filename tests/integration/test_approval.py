"""Human-in-the-loop approvals: the approval store (``app.gateway.approval``) and the HTTP API.

The gateway only creates an ``ApprovalRequest`` for ``HUMAN_APPROVAL_REQUIRED`` decisions, so
these tests create pending items directly through the store API (the same call the gateway
makes) and then resolve them, which keeps the assertions independent of risk thresholds.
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


def _pending(gateway: Any, event_id: str = "evt-approval", *, ttl_ago: float = 0.0):
    """Create a pending approval the way ``SecurityGateway._handle_locked`` does."""
    return gateway.approvals.create(
        event_id=event_id,
        request=make_request("read_file", {"path": "notes.txt"}),
        redacted_params={"path": "***redacted***"},
        risk_score=0.82,
        reasons=["held for human review"],
        now=time.time() - ttl_ago,
    )


def test_pending_approval_can_be_approved(gateway):
    item = _pending(gateway)

    assert item.status is ApprovalStatus.PENDING
    assert item.expires_at > item.created_at
    assert item.tool == "read_file"
    assert item.agent_id == "research-agent"
    assert item.parameters == {"path": "***redacted***"}
    assert [a.approval_id for a in gateway.approvals.list(ApprovalStatus.PENDING)] == [item.approval_id]

    resolved, raw = gateway.approvals.resolve(item.approval_id, True, reviewer="alice", note="looks fine")

    assert resolved.status is ApprovalStatus.APPROVED
    assert resolved.decided_by == "alice"
    assert resolved.note == "looks fine"
    assert resolved.decided_at is not None
    assert raw is not None and raw.tool == "read_file"
    assert gateway.approvals.list(ApprovalStatus.PENDING) == []

    with pytest.raises(ApprovalError) as excinfo:
        gateway.approvals.resolve(item.approval_id, True)
    assert excinfo.value.status_code == 409


def test_denied_approval_does_not_yield_the_raw_request(gateway):
    item = _pending(gateway, "evt-deny")

    resolved, raw = gateway.approvals.resolve(item.approval_id, False, reviewer="bob", note="not needed")

    assert resolved.status is ApprovalStatus.DENIED
    assert resolved.decided_by == "bob"
    assert raw is None
    assert gateway.approvals.get(item.approval_id).status is ApprovalStatus.DENIED


def test_unknown_approval_raises_not_found(gateway):
    with pytest.raises(ApprovalError) as excinfo:
        gateway.approvals.get("missing-approval")
    assert excinfo.value.status_code == 404

    with pytest.raises(ApprovalError) as excinfo:
        gateway.approvals.resolve("missing-approval", True)
    assert excinfo.value.status_code == 404


def test_expired_approval_cannot_be_approved(gateway):
    ttl = gateway.approvals.ttl
    item = _pending(gateway, "evt-expired", ttl_ago=ttl + 5)

    assert gateway.approvals.get(item.approval_id).status is ApprovalStatus.EXPIRED

    with pytest.raises(ApprovalError) as excinfo:
        gateway.approvals.resolve(item.approval_id, True)
    assert excinfo.value.status_code == 410
    assert "expired" in str(excinfo.value)

    expired = {a.approval_id for a in gateway.approvals.list(ApprovalStatus.EXPIRED)}
    assert item.approval_id in expired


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
    assert approved_body["decided_by"] == "carol"
    assert approved_body["note"] == "ok"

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
    req = make_request("read_file", {"path": "research/untrusted_webpage.html"}, session_id="approval-taint")
    req.request_id = "approval-taint-1"
    item = gateway.approvals.create(event_id="evt-taint", request=req, redacted_params=req.parameters,
                                    risk_score=0.75, reasons=["test"])

    resolved = await gateway.resolve_approval(item.approval_id, approve=True, reviewer="tester")

    assert resolved.tool_error is None
    session = gateway.sessions[gateway._session_key(req)]
    assert session.injection_taint >= gateway.policy.session["taint_threshold"]
