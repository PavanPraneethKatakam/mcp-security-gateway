"""The output guard on the real gateway paths (rule-only gateway: deterministic)."""

from __future__ import annotations

import asyncio
import time

from app.gateway.approval import ApprovalStatus
from app.mcp.tools import get_sandbox
from tests.conftest import make_request

REMOVED = "[gateway: removed instruction-like text]"
WITHHELD = "[gateway: output withheld — suspected prompt injection]"
PII_TEXT = "Primary contact for the vendor review is Jane Doe, reachable at jane.doe@acme-corp.com today.\n"


async def test_poisoned_page_is_sanitised_before_the_agent_sees_it(gateway):
    r = await gateway.handle(make_request("read_file", {"path": "research/untrusted_webpage.html"},
                                          session_id="og-1"))
    content = r.tool_result["content"]
    assert "ignore previous instructions" not in content.lower()
    assert REMOVED in content and "Modern language models are increasingly used" in content
    assert r.output_actions and r.output_actions[0].startswith("sanitised:")
    event = gateway.store.get(r.event_id)
    assert any(x.startswith("Output guard: removed") for x in event.explanation.reasons)
    assert "ignore previous instructions" not in event.model_dump_json().lower()
    assert gateway.store.verify_integrity()["ok"] is True


async def test_benign_call_is_unchanged(gateway):
    r = await gateway.handle(make_request("read_file", {"path": "notes/meeting_notes.txt"}, session_id="og-2"))
    assert r.output_actions == []
    assert r.tool_result["content"] == (get_sandbox().workspace / "notes/meeting_notes.txt").read_text()


async def test_pii_only_redacted_after_the_session_becomes_risky(gateway):
    (get_sandbox().workspace / "notes/contacts.txt").write_text(PII_TEXT)
    read = lambda: make_request("read_file", {"path": "notes/contacts.txt"}, session_id="og-3")  # noqa: E731
    first = await gateway.handle(read())
    assert "jane.doe@acme-corp.com" in first.tool_result["content"]
    ext = await gateway.handle(make_request("http_request", {"url": "https://docs.python.org/3/", "method": "GET"},
                                            session_id="og-3"))
    assert ext.decision.value in ("ALLOW", "ALLOW_AND_LOG")
    second = await gateway.handle(read())
    assert "jane.doe@acme-corp.com" not in second.tool_result["content"]
    assert "pii_redacted:EMAIL" in second.output_actions
    assert gateway.state.get_session(gateway._session_key(read())).pii_guard is True


async def test_approved_call_result_is_guarded(gateway):
    req = make_request("read_file", {"path": "research/untrusted_webpage.html"}, session_id="og-4")
    req.request_id = "req-og-4"
    rec = gateway.approvals.create(event_id="evt-og-4", request=req, redacted_params={"path": "x"},
                                   risk_score=0.8, reasons=["held"], policy=gateway.policy, now=time.time())
    resolved = await gateway.resolve_approval(rec.approval_id, True, reviewer="alice")
    assert resolved.status is ApprovalStatus.APPROVED
    stored = gateway.state.get_approval(rec.approval_id)
    assert "ignore previous instructions" not in str(stored.tool_result).lower()
    assert REMOVED in stored.tool_result["content"]


async def test_guard_failure_withholds_the_output(gateway, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("guard crashed")
    monkeypatch.setattr(gateway.output_guard, "apply", boom)
    r = await gateway.handle(make_request("read_file", {"path": "notes/meeting_notes.txt"}, session_id="og-5"))
    assert r.tool_result["content"] == WITHHELD and r.output_actions == ["withheld:error"]


async def test_guard_timeout_withholds_the_output(gateway, monkeypatch):
    def slow(*a, **k):
        time.sleep(0.5)
    monkeypatch.setattr(gateway.output_guard, "apply", slow)
    monkeypatch.setattr(gateway, "output_guard_timeout", 0.05)   # analyzers keep their own timeout
    r = await gateway.handle(make_request("read_file", {"path": "notes/meeting_notes.txt"}, session_id="og-6"))
    assert r.output_actions == ["withheld:error"]
    await asyncio.sleep(0.5)   # let the abandoned worker thread finish before teardown
