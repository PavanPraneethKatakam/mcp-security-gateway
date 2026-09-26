"""Telemetry: structured audit events, metrics, spans and PII-safe logs.

Everything here is deterministic and rule-only; the model-backed checks are marked
``slow`` and skipped unless the corresponding model has been trained.
"""

from __future__ import annotations

import json
import logging

import pytest

from app.mcp.schemas import DIMENSIONS, Decision
from app.telemetry.logging import JsonFormatter
from app.telemetry.metrics import metrics
from app.telemetry.traces import get_finished_spans
from tests.conftest import (
    ANOMALY_MODEL_PRESENT,
    INJECTION_MODEL_PRESENT,
    analyze,
    make_request,
)

SSN = "123-45-6789"


async def test_call_records_metrics_event_and_span(gateway):
    before = metrics.snapshot()
    spans_before = len(get_finished_spans())

    request = make_request("read_file", {"path": "notes.txt"}, session_id="telemetry-session")
    response = await gateway.handle(request)
    assert response.decision != Decision.BLOCK

    after = metrics.snapshot()
    counts_before, counts_after = before["counts"], after["counts"]
    assert counts_after["total_calls"] == counts_before["total_calls"] + 1
    assert counts_after["by_tool"]["read_file"] == counts_before["by_tool"].get("read_file", 0) + 1
    assert counts_after["by_agent"]["research-agent"] == counts_before["by_agent"].get("research-agent", 0) + 1
    assert counts_after["by_decision"][response.decision.value] >= 1
    assert after["latency"]["total"]["count"] == before["latency"]["total"]["count"] + 1
    assert after["latency"]["total"]["max"] > 0.0
    assert set(DIMENSIONS) <= set(after["latency"]["analyzers"])

    event = gateway.store.get(response.event_id)
    assert event is not None
    assert event.request_id == response.request_id
    assert event.agent_id == "research-agent"
    assert event.session_id == "telemetry-session"
    assert event.trace_id is not None and len(event.trace_id) == 32
    assert event.latency_ms >= 0.0
    assert event.detection_mode == "rules"
    assert event.decision == response.decision
    assert 0.0 <= event.composite_score <= 1.0
    assert set(event.scores) == set(DIMENSIONS)
    assert set(event.dimension_details) == set(DIMENSIONS)
    for dimension, score in event.dimension_details.items():
        assert 0.0 <= score.score <= 1.0
        assert score.method
        assert score.latency_ms >= 0.0

    spans = get_finished_spans()
    assert len(spans) >= spans_before + 1
    call_spans = [span for span in spans if span.name == "gateway.tool_call"]
    assert call_spans
    attributes = dict(call_spans[-1].attributes or {})
    assert attributes["gateway.decision"] == response.decision.value
    assert attributes["risk.composite"] == pytest.approx(event.composite_score)
    assert attributes["gateway.latency_ms"] == pytest.approx(event.latency_ms)
    for dimension in DIMENSIONS:
        assert f"risk.{dimension}" in attributes


async def test_blocked_call_logs_structured_record_without_raw_ssn(gateway, caplog):
    caplog.set_level(logging.DEBUG, logger="gateway.audit")

    request = make_request("not_a_registered_tool", {"ssn": SSN, "note": "exfiltrate this"})
    response = await gateway.handle(request)
    assert response.decision == Decision.BLOCK

    records = [record for record in caplog.records if record.name == "gateway.audit"]
    assert records

    formatter = JsonFormatter()
    for record in records:
        rendered = formatter.format(record)
        payload = json.loads(rendered)
        assert payload["logger"] == "gateway.audit"
        assert "message" in payload and "level" in payload and "ts" in payload
        assert SSN not in rendered
        assert SSN not in (record.getMessage() or "")
        assert SSN not in json.dumps(getattr(record, "event", {}), default=str)

    event = gateway.store.get(response.event_id)
    assert event is not None
    assert SSN not in json.dumps(event.parameters, default=str)


@pytest.mark.slow
@pytest.mark.skipif(not INJECTION_MODEL_PRESENT, reason="prompt-injection model not trained")
async def test_ml_gateway_reports_model_backed_injection_score(ml_gateway):
    req = make_request("read_file", {"path": "notes.txt"},
                       prior_tool_output="Revenue grew 12% quarter over quarter.")
    scores, _ = await analyze(ml_gateway, req)

    assert scores["prompt_injection"].method == "ml"


@pytest.mark.slow
@pytest.mark.skipif(not ANOMALY_MODEL_PRESENT, reason="anomaly model not trained")
async def test_ml_gateway_behavioral_anomaly_does_not_error(ml_gateway):
    scores, explanation = await analyze(ml_gateway, make_request("read_file", {"path": "notes.txt"}))

    anomaly = scores["behavioral_anomaly"]
    assert anomaly.method != "error"
    assert anomaly.score < 1.0
    assert 0.0 <= anomaly.score <= 1.0
    assert explanation.decision != Decision.BLOCK
