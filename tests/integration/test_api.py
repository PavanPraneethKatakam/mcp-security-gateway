"""Integration tests for the FastAPI surface defined in ``app.main``.

``app.main`` builds its gateway inside the lifespan handler, so every test enters
``with TestClient(app) as client`` (importing the module alone leaves
``app.state.gateway`` unset).  ``POST /admin/reset`` gives every test a clean event
store, approval queue, sandbox and metrics snapshot.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.mcp.schemas import DIMENSIONS, Decision

ALLOWED = {Decision.ALLOW.value, Decision.ALLOW_AND_LOG.value}
NOTES = "notes/meeting_notes.txt"   # seeded by /admin/reset


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        test_client.post("/admin/reset")
        yield test_client


def _read_file(client: TestClient, path: str) -> dict[str, Any]:
    response = client.post("/tool-call", json={
        "agent_id": "research-agent",
        "tool": "read_file",
        "parameters": {"path": path},
        "context": {"session_id": "api-integration", "user_task": "read a project file"},
    })
    assert response.status_code == 200, response.text
    return response.json()


def _allowed_read_file(client: TestClient) -> dict[str, Any]:
    """Submit a benign read_file of a seeded workspace file; it must be permitted and executed."""
    body = _read_file(client, NOTES)
    assert body["decision"] in ALLOWED, body
    assert body["error"] is None, body
    assert "Meeting Notes" in body["tool_result"]["content"]
    return body


# ------------------------------------------------------------------------- health
def test_health_reports_gateway_configuration(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()

    assert body["status"] == "ok"
    assert body["detection_mode"] in {"rules", "ml"}
    assert body["tools"] > 0
    assert body["agents"] == sorted(body["agents"])
    assert "research-agent" in body["agents"]
    assert set(body["models"]) == {"prompt_injection", "anomaly"}


# ---------------------------------------------------------------------- tool-call
def test_benign_read_file_is_allowed_with_tool_result(client):
    body = _allowed_read_file(client)

    assert body["decision"] in ALLOWED
    assert body["tool_result"] is not None
    assert body["error"] is None
    assert body["event_id"]
    assert body["request_id"]
    assert set(body["scores"]) == set(DIMENSIONS)
    assert all(0.0 <= score <= 1.0 for score in body["scores"].values())


def test_unknown_tool_is_blocked(client):
    response = client.post("/tool-call", json={
        "agent_id": "research-agent",
        "tool": "totally_unknown_tool",
        "parameters": {},
    })
    assert response.status_code == 200
    body = response.json()

    assert body["decision"] == Decision.BLOCK.value
    assert body["risk_score"] > 0.5
    assert set(body["scores"]) == set(DIMENSIONS)
    assert body["reasons"]
    assert body["tool_result"] is None


def test_missing_agent_identity_is_blocked(client):
    response = client.post("/tool-call", json={
        "tool": "read_file",
        "parameters": {"path": "notes.txt"},
    })
    assert response.status_code == 200
    body = response.json()

    assert body["decision"] == Decision.BLOCK.value
    assert body["risk_score"] > 0.5
    assert set(body["scores"]) == set(DIMENSIONS)


def test_invalid_tool_name_is_rejected_before_execution(client):
    response = client.post("/tool-call", json={
        "agent_id": "research-agent",
        "tool": "Read File",
        "parameters": {},
    })
    assert response.status_code == 200
    body = response.json()

    assert body["decision"] == Decision.BLOCK.value
    assert body["error"] == "invalid tool name"
    assert any("invalid tool name" in reason for reason in body["reasons"])
    assert body["tool_result"] is None


def test_malformed_body_returns_422_block(client):
    response = client.post("/tool-call", json={"agent_id": "research-agent"})  # "tool" missing
    assert response.status_code == 422
    body = response.json()

    assert body["decision"] == "BLOCK"
    assert body["error"] == "malformed request"
    assert isinstance(body["details"], list) and body["details"]
    assert any("tool" in detail["loc"] for detail in body["details"])


def test_oversized_payload_is_blocked(client, policy):
    limit = int(policy.limits["max_payload_bytes"])
    response = client.post("/tool-call", json={
        "agent_id": "research-agent",
        "tool": "read_file",
        "parameters": {"path": "a" * (limit + 1000)},
    })
    assert response.status_code in (200, 413)
    body = response.json()

    assert body["decision"] == Decision.BLOCK.value
    assert "exceeds" in body["error"]


# --------------------------------------------------------------- audit endpoints
def test_event_endpoints_expose_audit_record_after_a_call(client):
    call = _allowed_read_file(client)
    event_id = call["event_id"]

    listing = client.get("/events")
    assert listing.status_code == 200
    entries = listing.json()
    assert any(entry["event_id"] == event_id for entry in entries)
    entry = next(entry for entry in entries if entry["event_id"] == event_id)
    assert "dimension_details" not in entry  # list view is compact
    assert entry["tool"] == "read_file"
    assert entry["agent_id"] == "research-agent"
    assert entry["decision"] == call["decision"]
    assert set(entry["scores"]) == set(DIMENSIONS)

    filtered = client.get("/events", params={"decision": call["decision"], "agent_id": "research-agent"})
    assert filtered.status_code == 200
    assert all(e["decision"] == call["decision"] for e in filtered.json())
    assert all(e["agent_id"] == "research-agent" for e in filtered.json())

    detail = client.get(f"/events/{event_id}")
    assert detail.status_code == 200
    record = detail.json()
    assert record["event_id"] == event_id
    assert record["trace_id"]
    assert record["latency_ms"] >= 0.0
    assert set(record["dimension_details"]) == set(DIMENSIONS)
    for dimension in DIMENSIONS:
        assert "score" in record["dimension_details"][dimension]
        assert "method" in record["dimension_details"][dimension]

    explanation = client.get(f"/risk/explain/{event_id}")
    assert explanation.status_code == 200
    explain = explanation.json()
    assert explain["event_id"] == event_id
    assert explain["decision"] == call["decision"]
    assert set(explain["dimensions"]) == set(DIMENSIONS)
    for key in ("formula", "weights", "thresholds", "weighted_score", "peak_score", "overrides", "reasons"):
        assert key in explain


def test_unknown_event_ids_return_404(client):
    assert client.get("/events/does-not-exist").status_code == 404
    assert client.get("/risk/explain/does-not-exist").status_code == 404


# -------------------------------------------------------------------------- metrics
def test_metrics_reflect_intercepted_calls(client):
    before = client.get("/metrics").json()
    assert before["counts"]["total_calls"] == 0  # /admin/reset cleared the counters

    _allowed_read_file(client)
    after = client.get("/metrics").json()

    assert after["events_stored"] >= before["events_stored"] + 1
    assert after["counts"]["total_calls"] > before["counts"]["total_calls"]
    assert after["counts"]["by_tool"].get("read_file", 0) > before["counts"]["by_tool"].get("read_file", 0)
    assert after["counts"]["by_agent"].get("research-agent", 0) > before["counts"]["by_agent"].get("research-agent", 0)
    assert after["latency"]["total"]["count"] > before["latency"]["total"]["count"]
    assert set(DIMENSIONS) <= set(after["latency"]["analyzers"])
    assert "pending_approvals" in after
    assert "spans_recorded" in after
