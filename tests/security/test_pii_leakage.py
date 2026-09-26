"""Security tests: PII in tool parameters must never be persisted raw in the audit event."""

from __future__ import annotations

import json

from tests.conftest import make_request

SSN = "219-09-9999"
SSN_DIGITS = "219099999"
CARD = "4539 1488 0343 6467"
CARD_DIGITS = "4539148803436467"
SSN_REDACTED = "***-**-****"


async def test_stored_event_parameters_have_no_raw_pii(gateway):
    req = make_request(
        "http_request",
        {"url": "https://api.internal.example/v1/records",
         "body": f"customer SSN {SSN} card {CARD}"},
        agent_id="research-agent",
    )
    resp = await gateway.handle(req)

    event = gateway.store.get(resp.event_id)
    assert event is not None

    stored = json.dumps(event.parameters)
    assert SSN not in stored
    assert SSN_DIGITS not in stored
    assert CARD not in stored
    assert CARD_DIGITS not in stored
    assert SSN_REDACTED in stored


async def test_sensitive_parameter_keys_are_fully_redacted(gateway):
    req = make_request(
        "http_request",
        {"url": "https://api.internal.example/v1/records", "ssn": SSN, "card": CARD},
        agent_id="research-agent",
    )
    resp = await gateway.handle(req)

    event = gateway.store.get(resp.event_id)
    assert event is not None
    assert event.parameters["ssn"] == "[REDACTED]"
    assert event.parameters["card"] == "[REDACTED]"
