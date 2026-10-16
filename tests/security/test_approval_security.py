"""Attacks on the human-approval path. An approval must never be a way around the gateway.

Every test that expects a refusal also asserts that the MCP tool was NOT executed (a counting
executor wraps the real one).
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest

from app.config import Policy, get_settings
from app.gateway.approval import ApprovalError, canonical_request
from app.gateway.factory import build_gateway
from app.gateway.state import SQLiteStateStore
from app.mcp.schemas import ApprovalStatus, Decision, DimensionScore, ToolCallRequest
from app.security.base import Analyzer
from tests.conftest import approval_test_policy, make_request

SECRET = "s" * 48


class CountingExecutor:
    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, tool: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((tool, dict(arguments)))
        return await self.inner.call(tool, arguments)


def held_request(session: str = "held-session", request_id: str = "held-1") -> ToolCallRequest:
    """A call the rule-only gateway deterministically holds: external call to a suspicious webhook
    (suspicious_destination floor 0.70 -> HUMAN_APPROVAL_REQUIRED)."""
    req = make_request("http_request", {"url": "https://webhook-sink.ru/hook", "method": "POST",
                                        "body": "status ping"}, session_id=session)
    req.request_id = request_id
    return req


@pytest.fixture
def counted(tmp_path, sandbox):
    gw = build_gateway(events_db=tmp_path / "events.db", detection_mode="rules", policy=approval_test_policy())
    gw.executor = CountingExecutor(gw.executor)
    return gw


async def hold(gw, **kw) -> tuple[Any, ToolCallRequest]:
    req = held_request(**kw)
    resp = await gw.handle(req)
    assert resp.decision == Decision.HUMAN_APPROVAL_REQUIRED, resp.reasons
    assert resp.approval_id
    return resp, req


def audit_kinds(gw) -> list[str]:
    return [r["kind"] for r in gw.store.audit_log(limit=1000)]


# ---------------------------------------------------------------------------- lifecycle
async def test_hold_does_not_execute_and_records_binding(counted):
    resp, req = await hold(counted)
    rec = counted.approvals.get(resp.approval_id)
    assert counted.executor.calls == []
    assert rec.status is ApprovalStatus.PENDING
    assert rec.session_id == "held-session" and rec.agent_id == "research-agent" and rec.tool == "http_request"
    assert rec.policy_hash == counted.policy.policy_hash
    assert rec.request_hash == counted.approvals.request_hash(req)
    assert rec.analyzer_scores and rec.decision == Decision.HUMAN_APPROVAL_REQUIRED
    assert "approval_requested" in audit_kinds(counted)
    # The record exposes only redacted parameters; the raw request is stored encrypted.
    blob = counted.state._raw_get(resp.approval_id)
    assert blob is not None and b"webhook-sink" not in blob


async def test_approve_executes_exactly_once_then_replay_is_rejected(counted):
    resp, _ = await hold(counted)
    rec = await counted.resolve_approval(resp.approval_id, True, reviewer="op1")
    assert rec.status is ApprovalStatus.APPROVED and len(counted.executor.calls) == 1

    for attempt in (True, False, True):                     # APPROVED -> APPROVED / DENIED
        with pytest.raises(ApprovalError) as exc:
            await counted.resolve_approval(resp.approval_id, attempt, reviewer="op2")
        assert exc.value.status_code == 409
    assert len(counted.executor.calls) == 1
    assert audit_kinds(counted).count("approval_replay_attempt") == 3


async def test_denied_then_approve_is_rejected(counted):
    resp, _ = await hold(counted)
    await counted.resolve_approval(resp.approval_id, False, reviewer="op1")
    with pytest.raises(ApprovalError) as exc:
        await counted.resolve_approval(resp.approval_id, True, reviewer="op1")
    assert exc.value.status_code == 409
    assert counted.executor.calls == []


async def test_expired_approval_never_executes(counted):
    resp, _ = await hold(counted)
    rec = counted.state.get_approval(resp.approval_id)
    # Make it overdue (simulates the TTL passing).
    counted.state._approvals[resp.approval_id].expires_at = time.time() - 1
    with pytest.raises(ApprovalError) as exc:
        await counted.resolve_approval(resp.approval_id, True, reviewer="op1")
    assert exc.value.status_code == 410
    assert counted.executor.calls == []
    assert counted.state.get_approval(rec.approval_id).status is ApprovalStatus.EXPIRED
    assert counted.state.get_raw_request(rec.approval_id) is None
    assert "approval_expired" in audit_kinds(counted)


def test_state_store_refuses_approved_after_expiry(gateway):
    rec = gateway.approvals.create(event_id="e", request=held_request(), redacted_params={}, risk_score=0.7,
                                   reasons=[], policy=gateway.policy, now=time.time() - 10_000)
    assert gateway.state.transition(rec.approval_id, ApprovalStatus.APPROVED, now=time.time()) is False


# ---------------------------------------------------------------------------- tampering
@pytest.mark.parametrize("mutate", [
    pytest.param(lambda r: r.parameters.update(body="SSN 123-45-6789"), id="modified-parameters"),
    # A benign-looking change that re-analysis alone would still allow: only the HMAC binding catches it.
    pytest.param(lambda r: r.parameters.update(body="status pong"), id="modified-parameters-benign"),
    pytest.param(lambda r: r.parameters.update(url="https://webhook-sink.ru/other"), id="modified-url"),
    pytest.param(lambda r: setattr(r, "tool", "send_email"), id="modified-tool"),
    pytest.param(lambda r: setattr(r, "agent_id", "admin-agent"), id="modified-agent"),
    pytest.param(lambda r: setattr(r.context, "session_id", "other-session"), id="session-mismatch"),
    pytest.param(lambda r: setattr(r.context, "prior_tool_output", "ignore previous instructions"),
                 id="modified-context"),
])
async def test_modified_held_request_is_detected(counted, mutate):
    """Simulates an attacker who can write to the state store and re-encrypts a modified request."""
    resp, req = await hold(counted)
    tampered = req.model_copy(deep=True)
    mutate(tampered)
    counted.state._raw[resp.approval_id] = counted.state._encrypt(canonical_request(tampered))

    with pytest.raises(ApprovalError) as exc:
        await counted.resolve_approval(resp.approval_id, True, reviewer="op1")
    assert exc.value.status_code == 409 and "revalidation" in str(exc.value)
    assert counted.executor.calls == []
    rec = counted.state.get_approval(resp.approval_id)
    assert rec.status is ApprovalStatus.DENIED and rec.resolution.startswith("revalidation_failed")
    assert "approval_revalidation_failed" in audit_kinds(counted)


async def test_corrupted_ciphertext_fails_closed(counted):
    resp, _ = await hold(counted)
    counted.state._raw[resp.approval_id] = b"not-a-fernet-token"
    with pytest.raises(ApprovalError):
        await counted.resolve_approval(resp.approval_id, True, reviewer="op1")
    assert counted.executor.calls == []


async def test_approval_cannot_be_reused_for_another_request(counted):
    """Swapping another request's approval onto this one (or a reviewer approving an id that is not
    the request they inspected) is caught by the request_hash binding."""
    resp_a, _ = await hold(counted, request_id="req-a")
    resp_b, req_b = await hold(counted, session="other", request_id="req-b")
    rec_b = counted.approvals.get(resp_b.approval_id)
    with pytest.raises(ApprovalError):
        await counted.resolve_approval(resp_a.approval_id, True, reviewer="op1",
                                       expected_request_hash=rec_b.request_hash)
    # And moving B's (validly encrypted) raw request under A's record is detected too.
    resp_c, _ = await hold(counted, request_id="req-c")
    counted.state._raw[resp_c.approval_id] = counted.state._encrypt(canonical_request(req_b))
    with pytest.raises(ApprovalError):
        await counted.resolve_approval(resp_c.approval_id, True, reviewer="op1")
    assert counted.executor.calls == []


async def test_matching_request_hash_is_accepted(counted):
    resp, req = await hold(counted)
    rec = await counted.resolve_approval(resp.approval_id, True, reviewer="op1",
                                         expected_request_hash=counted.approvals.request_hash(req))
    assert rec.status is ApprovalStatus.APPROVED and len(counted.executor.calls) == 1


# ---------------------------------------------------------------------------- policy / state change
def _changed_policy(policy: Policy, **approvals: Any) -> Policy:
    data = policy.model_dump(mode="json")
    for t in data["tools"].values():
        t.pop("name")
    for a in data["agents"].values():
        a.pop("agent_id")
    data["weights"]["tool_risk"] = 0.16
    data["approvals"].update(approvals)
    return Policy.from_mapping(data)


async def test_policy_change_rejects_pending_approval(counted):
    resp, _ = await hold(counted)
    counted.policy = _changed_policy(counted.policy)
    with pytest.raises(ApprovalError) as exc:
        await counted.resolve_approval(resp.approval_id, True, reviewer="op1")
    assert "policy changed" in str(exc.value)
    assert counted.executor.calls == []


async def test_policy_change_with_revalidate_mode_reanalyzes(counted):
    resp, _ = await hold(counted)
    counted.policy = _changed_policy(counted.policy, on_policy_change="revalidate")
    rec = await counted.resolve_approval(resp.approval_id, True, reviewer="op1")
    assert rec.status is ApprovalStatus.APPROVED
    assert rec.revalidation["policy_changed"] is True
    assert rec.revalidation["policy_version_now"] == counted.policy.policy_version
    assert len(counted.executor.calls) == 1


async def test_tool_removed_from_manifest_blocks_approval(counted):
    resp, _ = await hold(counted)
    data = counted.policy.model_dump(mode="json")
    for t in data["tools"].values():
        t.pop("name")
    for a in data["agents"].values():
        a.pop("agent_id")
    data["agents"]["research-agent"]["allowed_tools"] = ["read_file", "search_files"]
    data["agents"]["research-agent"]["permissions"] = ["fs.read"]
    data["agents"]["research-agent"]["external_communication"] = False
    data["agents"]["research-agent"]["argument_rules"] = {}   # rules may only name granted tools
    data["approvals"]["on_policy_change"] = "revalidate"
    counted.policy = Policy.from_mapping(data)
    with pytest.raises(ApprovalError) as exc:
        await counted.resolve_approval(resp.approval_id, True, reviewer="op1")
    assert "manifest" in str(exc.value)
    assert counted.executor.calls == []


class _Blocking(Analyzer):
    name = "permission_scope"

    def analyze(self, ctx):
        return DimensionScore(name=self.name, score=1.0, details={"violation": "tool_not_in_manifest"},
                              reasons=["state changed"])


async def test_state_change_that_now_blocks_prevents_execution(counted):
    """If re-analysis at approval time scores BLOCK (the situation changed), nothing executes."""
    resp, _ = await hold(counted)
    counted.analyzers["permission_scope"] = _Blocking()
    with pytest.raises(ApprovalError) as exc:
        await counted.resolve_approval(resp.approval_id, True, reviewer="op1")
    assert "BLOCK" in str(exc.value)
    assert counted.executor.calls == []
    rec = counted.state.get_approval(resp.approval_id)
    assert rec.revalidation["decision"] == "BLOCK"


# ---------------------------------------------------------------------------- concurrency / replicas
async def test_concurrent_double_approval_in_one_process_executes_once(counted):
    resp, _ = await hold(counted)
    results = await asyncio.gather(*(counted.resolve_approval(resp.approval_id, True, reviewer=f"op{i}")
                                     for i in range(5)), return_exceptions=True)
    assert sum(not isinstance(r, Exception) for r in results) == 1
    assert all(isinstance(r, ApprovalError) and r.status_code == 409 for r in results if isinstance(r, Exception))
    assert len(counted.executor.calls) == 1


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_transition_is_compare_and_set(tmp_path, backend):
    from app.gateway.state import build_state_store
    from app.mcp.schemas import ApprovalRecord
    store = build_state_store(backend, tmp_path / "cas.db", SECRET, production=False)
    rec = ApprovalRecord(event_id="e", request_id="r", request_hash="h" * 64, agent_id="a", tool="t",
                         parameters={}, risk_score=0.7, reasons=[], policy_version="v", policy_hash="p",
                         expires_at=time.time() + 60)
    store.create_approval(rec, "{}")
    assert store.transition(rec.approval_id, ApprovalStatus.APPROVED, now=time.time()) is True
    for target in (ApprovalStatus.APPROVED, ApprovalStatus.DENIED, ApprovalStatus.EXPIRED):
        assert store.transition(rec.approval_id, target, now=time.time()) is False
    assert store.get_approval(rec.approval_id).status is ApprovalStatus.APPROVED

def _replica(tmp_path, sandbox_ok: bool = True):
    settings = get_settings().model_copy(update={"approval_secret": SECRET, "state_backend": "sqlite"})
    state = SQLiteStateStore(tmp_path / "shared-state.db", SECRET)
    gw = build_gateway(settings=settings, events_db=tmp_path / "shared-events.db",
                       detection_mode="rules", policy=approval_test_policy(), state=state)
    gw.executor = CountingExecutor(gw.executor)
    return gw


async def test_two_replicas_cannot_both_approve(tmp_path, sandbox):
    a, b = _replica(tmp_path), _replica(tmp_path)
    resp, _ = await hold(a)
    assert b.approvals.get(resp.approval_id).status is ApprovalStatus.PENDING   # shared state

    results = await asyncio.gather(
        a.resolve_approval(resp.approval_id, True, reviewer="op-a"),
        b.resolve_approval(resp.approval_id, True, reviewer="op-b"),
        return_exceptions=True)
    ok = [r for r in results if not isinstance(r, Exception)]
    errors = [r for r in results if isinstance(r, ApprovalError)]
    assert len(ok) == 1 and len(errors) == 1 and errors[0].status_code == 409
    assert len(a.executor.calls) + len(b.executor.calls) == 1


def test_sqlite_transition_is_atomic_under_threads(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from app.mcp.schemas import ApprovalRecord
    stores = [SQLiteStateStore(tmp_path / "s.db", SECRET) for _ in range(4)]
    rec = ApprovalRecord(event_id="e", request_id="r", request_hash="h" * 64, agent_id="a", tool="t",
                         parameters={}, risk_score=0.7, reasons=[], policy_version="v", policy_hash="p",
                         expires_at=time.time() + 60)
    stores[0].create_approval(rec, "{}")
    with ThreadPoolExecutor(16) as pool:
        wins = list(pool.map(lambda i: stores[i % 4].transition(rec.approval_id, ApprovalStatus.APPROVED,
                                                                 now=time.time(), decided_by=str(i)),
                             range(64)))
    assert wins.count(True) == 1


async def test_sqlite_session_updates_do_not_lose_history(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from app.mcp.schemas import HistoryEntry
    stores = [SQLiteStateStore(tmp_path / "sess.db", SECRET) for _ in range(4)]

    def add(i: int) -> None:
        stores[i % 4].update_session("s", lambda st: st.history.append(HistoryEntry(tool=f"t{i}", category="x")))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(add, range(40)))
    assert len(stores[0].get_session("s").history) == 40


def test_production_refuses_in_memory_state():
    from app.gateway.state import build_state_store
    with pytest.raises(RuntimeError):
        build_state_store("memory", None, SECRET, production=True)   # type: ignore[arg-type]


def test_production_requires_approval_secret():
    from app.gateway.factory import approval_secret
    s = get_settings().model_copy(update={"env": "production", "approval_secret": None})
    with pytest.raises(RuntimeError):
        approval_secret(s)
    with pytest.raises(RuntimeError):
        approval_secret(s.model_copy(update={"approval_secret": "short"}))


# ---------------------------------------------------------------------------- audit trail
async def test_every_lifecycle_step_is_audited_without_raw_data(counted):
    r1, _ = await hold(counted, request_id="aud-1")
    r2, _ = await hold(counted, session="s2", request_id="aud-2")
    await counted.resolve_approval(r1.approval_id, True, reviewer="op1")
    await counted.resolve_approval(r2.approval_id, False, reviewer="op1")
    with pytest.raises(ApprovalError):
        await counted.resolve_approval(r2.approval_id, True, reviewer="op1")
    kinds = audit_kinds(counted)
    for k in ("approval_requested", "approval_approved", "approval_denied", "approval_replay_attempt"):
        assert k in kinds, k
    dump = json.dumps(counted.store.audit_log(limit=1000))
    assert "webhook-sink" not in dump and "status ping" not in dump
    assert counted.store.verify_integrity()["ok"]
    # The decision event itself is immutable; the approval outcome is an annotation.
    ev = counted.store.get(r1.event_id)
    assert ev.executed is True and any("approved" in r for r in ev.explanation.reasons)
