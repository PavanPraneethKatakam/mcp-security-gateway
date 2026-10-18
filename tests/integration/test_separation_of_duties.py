from __future__ import annotations

import asyncio

import pytest

from app.config import Policy
from app.gateway.approval import ApprovalError
from app.gateway.factory import build_gateway
from app.mcp.schemas import ApprovalStatus, Decision
from tests.conftest import approval_test_policy
from tests.security.test_approval_security import CountingExecutor, held_request

ALICE = frozenset({"sub:alice", "email:alice@example.com"})
BOB = frozenset({"sub:bob", "email:bob@example.com"})
CAROL = frozenset({"sub:carol"})


def sod_policy(mode: str = "always", two_person: tuple[str, ...] = ("http_request",)) -> Policy:
    data = approval_test_policy().model_dump(mode="json")
    for t in data["tools"].values():
        t.pop("name")
    for a in data["agents"].values():
        a.pop("agent_id")
    data["approvals"].update(separation_of_duties=mode, forbid_self_approval=True, two_person_tools=list(two_person))
    return Policy.from_mapping(data)


def make_gw(tmp_path, policy: Policy):
    gw = build_gateway(events_db=tmp_path / "events.db", detection_mode="rules", policy=policy)
    gw.executor = CountingExecutor(gw.executor)
    return gw


@pytest.fixture
def gw(tmp_path, sandbox):
    return make_gw(tmp_path, sod_policy())


async def held(gw, submitter_ids=ALICE) -> str:
    """Submit the call approval_test_policy() deterministically holds; return its approval id."""
    resp = await gw.handle(held_request(), submitted_by="alice@example.com", submitter_ids=submitter_ids)
    assert resp.decision == Decision.HUMAN_APPROVAL_REQUIRED, resp.reasons
    return resp.approval_id


async def test_self_approval_is_refused_and_audited(gw):
    aid = await held(gw)
    with pytest.raises(ApprovalError) as err:
        await gw.resolve_approval(aid, True, "alice@example.com", reviewer_ids=ALICE)
    assert err.value.status_code == 403 and err.value.kind == "self_approval"
    assert gw.state.get_approval(aid).status == ApprovalStatus.PENDING
    assert gw.store.audit_log(kind="self_approval_attempt")
    assert gw.executor.calls == []


async def test_agent_key_owner_cannot_approve_their_agents_call(gw):
    aid = await held(gw, submitter_ids=frozenset({"key:bot", "email:alice@example.com"}))
    with pytest.raises(ApprovalError):
        await gw.resolve_approval(aid, True, "alice@example.com", reviewer_ids=ALICE)


async def test_two_person_tool_needs_two_distinct_approvers(gw):
    aid = await held(gw)
    first = await gw.resolve_approval(aid, True, "bob@example.com", reviewer_ids=BOB)
    assert first.status == ApprovalStatus.PENDING and len(first.approvals) == 1
    assert gw.executor.calls == []                       # nothing runs on the first approval
    with pytest.raises(ApprovalError) as err:
        await gw.resolve_approval(aid, True, "bob@example.com", reviewer_ids=BOB)
    assert err.value.status_code == 409 and err.value.kind == "duplicate_approver"
    final = await gw.resolve_approval(aid, True, "carol", reviewer_ids=CAROL)
    assert final.status == ApprovalStatus.APPROVED and final.executed
    assert [a["principal"] for a in final.approvals] == ["bob@example.com", "carol"]
    assert len(gw.executor.calls) == 1


async def test_deny_after_first_approval_ends_it(gw):
    aid = await held(gw)
    await gw.resolve_approval(aid, True, "bob@example.com", reviewer_ids=BOB)
    denied = await gw.resolve_approval(aid, False, "carol", reviewer_ids=CAROL)
    assert denied.status == ApprovalStatus.DENIED and not denied.executed


async def test_expiry_between_approvals(gw):
    aid = await held(gw)
    await gw.resolve_approval(aid, True, "bob@example.com", reviewer_ids=BOB)
    gw.state.update_pending(aid, lambda r: setattr(r, "expires_at", 0) or True)
    with pytest.raises(ApprovalError) as err:
        await gw.resolve_approval(aid, True, "carol", reviewer_ids=CAROL)
    assert err.value.status_code == 410
    assert gw.state.get_approval(aid).status == ApprovalStatus.EXPIRED


async def test_tampered_approver_list_fails_closed(gw):
    aid = await held(gw)
    await gw.resolve_approval(aid, True, "bob@example.com", reviewer_ids=BOB)

    def forge(r):
        r.approvals[0]["principal"] = "mallory"
        return True

    gw.state.update_pending(aid, forge)
    with pytest.raises(ApprovalError):
        await gw.resolve_approval(aid, True, "carol", reviewer_ids=CAROL)
    rec = gw.state.get_approval(aid)
    assert rec.status == ApprovalStatus.DENIED and not rec.executed and "approver list" in (rec.resolution or "")


async def test_concurrent_first_approvals_by_different_people_execute_once(gw):
    aid = await held(gw)
    await asyncio.gather(gw.resolve_approval(aid, True, "bob", reviewer_ids=BOB),
                         gw.resolve_approval(aid, True, "carol", reviewer_ids=CAROL),
                         return_exceptions=True)
    rec = gw.state.get_approval(aid)
    assert rec.status == ApprovalStatus.APPROVED and rec.executed and len(gw.executor.calls) == 1
    assert sorted(x["principal"] for x in rec.approvals) == ["bob", "carol"]


async def test_one_person_tools_need_one_approval(tmp_path, sandbox):
    gw = make_gw(tmp_path, sod_policy(two_person=()))
    aid = await held(gw)
    rec = await gw.resolve_approval(aid, True, "bob", reviewer_ids=BOB)
    assert rec.status == ApprovalStatus.APPROVED and [a["principal"] for a in rec.approvals] == ["bob"]


async def test_rules_inactive_in_oidc_mode_without_oidc(tmp_path, sandbox):
    """The Basic-Auth production stack: one service key submits and approves - unchanged behaviour."""
    gw = make_gw(tmp_path, sod_policy(mode="oidc"))
    ids = frozenset({"key:console-operator"})
    aid = await held(gw, submitter_ids=ids)
    rec = await gw.resolve_approval(aid, True, "console-operator", reviewer_ids=ids)
    assert rec.status == ApprovalStatus.APPROVED


@pytest.mark.parametrize("field,value", [("required_approvals", 1), ("submitter_ids", [])])
async def test_tampered_record_fields_fail_closed(gw, field, value):
    """The required count and the submitter identities are covered by the record MAC like the approver list."""
    aid = await held(gw)
    gw.state.update_pending(aid, lambda r: setattr(r, field, value) or True)
    reviewer, ids = ("alice@example.com", ALICE) if field == "submitter_ids" else ("bob", BOB)
    with pytest.raises(ApprovalError):
        await gw.resolve_approval(aid, True, reviewer, reviewer_ids=ids)
    rec = gw.state.get_approval(aid)
    assert rec.status == ApprovalStatus.DENIED and not rec.executed and gw.executor.calls == []
