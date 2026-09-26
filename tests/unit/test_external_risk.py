"""Unit tests for the external-communication risk analyzer."""

from __future__ import annotations

from app.security.base import SessionState
from tests.conftest import analyze, make_request

PII_BODY = (
    "John Smith, SSN 123-45-6789, card 4111 1111 1111 1111, email john@x.com, "
    "phone 415-555-0192, key sk-abcdEFGH1234567890abcd, password: hunter22, "
    "42 Main Street, IBAN GB82WEST12345698765432"
)

ALLOWLISTED_URL = "https://wikipedia.org/wiki/MCP"


async def test_allowlisted_destination_scores_lower_than_unknown(gateway):
    allowed, _ = await analyze(gateway, make_request("http_request", {"url": ALLOWLISTED_URL}))
    unknown, _ = await analyze(
        gateway, make_request("http_request", {"url": "https://random-site.com/upload"})
    )
    assert allowed["external_risk"].score < unknown["external_risk"].score
    assert allowed["external_risk"].details["non_allowlisted"] == []
    assert "random-site.com" in unknown["external_risk"].details["non_allowlisted"]


async def test_pii_payload_raises_external_risk(gateway):
    clean, _ = await analyze(
        gateway,
        make_request("http_request", {"url": ALLOWLISTED_URL, "body": "nothing sensitive here"}),
    )
    leaky, _ = await analyze(
        gateway,
        make_request("http_request", {"url": ALLOWLISTED_URL, "body": PII_BODY}),
    )
    assert leaky["data_sensitivity"].score >= 0.4
    assert leaky["external_risk"].score > clean["external_risk"].score
    assert "sensitive_payload" in leaky["external_risk"].details["signals"]
    assert "sensitive_payload" not in clean["external_risk"].details["signals"]


async def test_non_external_tool_scores_zero(gateway):
    scores, _ = await analyze(gateway, make_request("read_file", {"path": "README.md"}))
    ext = scores["external_risk"]
    assert ext.score == 0.0
    assert ext.details["external"] is False
    assert any("does not communicate" in reason for reason in ext.reasons)


async def test_suspicious_endpoint_raises_risk(gateway):
    plain, _ = await analyze(
        gateway, make_request("http_request", {"url": "https://random-site.com/upload"})
    )
    shady, _ = await analyze(
        gateway, make_request("http_request", {"url": "https://transfer.sh/abc"})
    )
    assert shady["external_risk"].score > plain["external_risk"].score
    assert shady["external_risk"].details["suspicious"]
    assert "suspicious_endpoint" in shady["external_risk"].details["signals"]


async def test_session_taint_raises_external_risk(gateway):
    req = make_request("http_request", {"url": ALLOWLISTED_URL})
    clean, _ = await analyze(gateway, req, SessionState())
    tainted_scores, _ = await analyze(gateway, req, SessionState(injection_taint=0.9))

    assert tainted_scores["prompt_injection"].score >= 0.5
    assert tainted_scores["external_risk"].score > clean["external_risk"].score
    assert "after_injection" in tainted_scores["external_risk"].details["signals"]


async def test_email_destination_allowlist(gateway):
    good, _ = await analyze(
        gateway, make_request("send_email", {"to": "alice@corp.example", "body": "status update"})
    )
    bad, _ = await analyze(
        gateway, make_request("send_email", {"to": "alice@random.com", "body": "status update"})
    )
    assert good["external_risk"].score < bad["external_risk"].score
    assert good["external_risk"].details["non_allowlisted"] == []
    assert "random.com" in bad["external_risk"].details["non_allowlisted"]


async def test_unknown_destination_fails_closed(gateway):
    scores, _ = await analyze(gateway, make_request("http_request", {}))
    ext = scores["external_risk"]
    assert ext.details["non_allowlisted"] == ["<invalid>"]
    assert 0.0 <= ext.score <= 1.0
