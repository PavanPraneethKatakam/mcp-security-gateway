"""Integration tests for RedisStateStore against a real ``redis-server``.

The backends are exercised through the public StateStore API; only the raw-request
ciphertext check reaches into the client (``store.r``) on purpose.
"""

from __future__ import annotations

import asyncio
import shutil
import socket
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from app.config import get_settings
from app.gateway.approval import ApprovalError
from app.gateway.factory import build_gateway
from app.gateway.state import RedisStateStore, build_state_store
from app.mcp.schemas import ApprovalRecord, ApprovalStatus, Decision, HistoryEntry
from tests.conftest import approval_test_policy, make_request

SECRET = "s" * 48


# --------------------------------------------------------------------------- infrastructure
@pytest.fixture(scope="module")
def redis_url():
    redis = pytest.importorskip("redis")
    if shutil.which("redis-server") is None:
        pytest.skip("redis-server not installed")

    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    finally:
        sock.close()

    proc = subprocess.Popen(
        ["redis-server", "--port", str(port), "--bind", "127.0.0.1", "--save", "", "--appendonly", "no"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        client = redis.Redis(host="127.0.0.1", port=port, socket_timeout=1.0)
        deadline = time.time() + 10
        while True:
            try:
                client.ping()
                break
            except Exception:
                if time.time() >= deadline:
                    pytest.skip("redis-server did not become ready in time")
                time.sleep(0.05)
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def make_store(redis_url: str, prefix: str) -> RedisStateStore:
    return RedisStateStore(redis_url, SECRET, prefix=prefix)


def _new_prefix() -> str:
    return "t" + uuid.uuid4().hex[:8]


@pytest.fixture
def store(redis_url):
    return make_store(redis_url, _new_prefix())


def _record(expires_in: float = 60) -> ApprovalRecord:
    return ApprovalRecord(event_id="e", request_id="r", request_hash="h" * 64, agent_id="a", tool="t",
                          parameters={}, risk_score=0.7, reasons=[], policy_version="v", policy_hash="p",
                          expires_at=time.time() + expires_in)


# ------------------------------------------------------------------ gateway test helpers
class CountingExecutor:
    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, tool: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((tool, dict(arguments)))
        return await self.inner.call(tool, arguments)


def held_request(session: str = "held-session", request_id: str = "held-1") -> Any:
    """A call the rule-only gateway deterministically holds: external call to a suspicious webhook."""
    req = make_request("http_request", {"url": "https://webhook-sink.ru/hook", "method": "POST",
                                        "body": "status ping"}, session_id=session)
    req.request_id = request_id
    return req


async def hold(gw, **kw) -> tuple[Any, Any]:
    req = held_request(**kw)
    resp = await gw.handle(req)
    assert resp.decision == Decision.HUMAN_APPROVAL_REQUIRED, resp.reasons
    assert resp.approval_id
    return resp, req


# ------------------------------------------------------------------------------- approvals
def test_compare_and_set_transition(store):
    rec = _record()
    store.create_approval(rec, "{}")
    now = time.time()

    assert store.transition(rec.approval_id, ApprovalStatus.APPROVED, now=now) is True
    for target in (ApprovalStatus.APPROVED, ApprovalStatus.DENIED, ApprovalStatus.EXPIRED):
        assert store.transition(rec.approval_id, target, now=now) is False
    assert store.get_approval(rec.approval_id).status is ApprovalStatus.APPROVED


def test_approved_refused_after_expiry(store):
    rec = _record(expires_in=-1)
    store.create_approval(rec, "{}")
    now = time.time()

    assert store.transition(rec.approval_id, ApprovalStatus.APPROVED, now=now) is False
    assert store.get_approval(rec.approval_id).status is ApprovalStatus.PENDING
    assert store.transition(rec.approval_id, ApprovalStatus.EXPIRED, now=now) is True
    assert store.get_approval(rec.approval_id).status is ApprovalStatus.EXPIRED


def test_transition_is_atomic_across_clients_and_threads(redis_url):
    prefix = _new_prefix()
    stores = [make_store(redis_url, prefix) for _ in range(4)]
    rec = _record()
    stores[0].create_approval(rec, "{}")

    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(
            lambda i: stores[i % 4].transition(rec.approval_id, ApprovalStatus.APPROVED,
                                               now=time.time(), decided_by=str(i)),
            range(64)))
    assert results.count(True) == 1
    assert stores[0].get_approval(rec.approval_id).status is ApprovalStatus.APPROVED


def test_create_approval_rejects_id_collision(store):
    rec = _record()
    store.create_approval(rec, "{}")
    with pytest.raises(ValueError):
        store.create_approval(rec, "{}")


def test_list_approvals_returns_all(store):
    recs = [_record() for _ in range(3)]
    for rec in recs:
        store.create_approval(rec, "{}")
    ids = {rec.approval_id for rec in store.list_approvals()}
    assert ids == {rec.approval_id for rec in recs}


def test_prefixes_isolate_gateways(redis_url):
    a = make_store(redis_url, _new_prefix())
    b = make_store(redis_url, _new_prefix())
    rec = _record()
    a.create_approval(rec, "{}")

    assert b.get_approval(rec.approval_id) is None
    assert b.list_approvals() == []


# ------------------------------------------------------------------------------- sessions
def test_concurrent_session_updates_do_not_lose_history(redis_url):
    prefix = _new_prefix()
    stores = [make_store(redis_url, prefix) for _ in range(4)]

    def add(i: int) -> None:
        stores[i % 4].update_session(
            "s", lambda st: st.history.append(HistoryEntry(tool=f"t{i}", category="x")))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(add, range(60)))

    expected_tools = {f"t{i}" for i in range(60)}
    for s in stores:
        history = s.get_session("s").history
        assert len(history) == 60
        assert {h.tool for h in history} == expected_tools


# --------------------------------------------------------------------------- raw requests
def test_raw_request_is_encrypted_and_tamper_fails_closed(store):
    rec = _record()
    store.create_approval(rec, '{"secret": "raw-value"}')

    key = store._k("raw", rec.approval_id)
    blob = store.r.get(key)
    assert blob is not None
    assert b"raw-value" not in blob
    assert store.get_raw_request(rec.approval_id) == '{"secret": "raw-value"}'

    store.r.set(key, b"garbage")
    assert store._raw_get(rec.approval_id) == b"garbage"
    assert store.get_raw_request(rec.approval_id) is None   # fail closed on tampered ciphertext

    store.delete_raw_request(rec.approval_id)
    assert store._raw_get(rec.approval_id) is None


# -------------------------------------------------------------------- duplicate requests
def test_claim_request_is_single_winner_and_expires(redis_url):
    prefix = _new_prefix()
    stores = [make_store(redis_url, prefix) for _ in range(4)]
    rid = "req-" + uuid.uuid4().hex[:8]
    now = time.time()

    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(lambda i: stores[i % 4].claim_request(rid, now, 60.0), range(16)))

    winners = [r for r in results if r[0]]
    assert len(winners) == 1
    assert winners[0] == (True, None)
    assert all(r == (False, None) for r in results if not r[0])

    assert stores[0].claim_request(rid, now, 60.0) == (False, None)
    stores[0].store_response(rid, '{"x":1}')
    assert stores[1].claim_request(rid, now, 60.0) == (False, '{"x":1}')

    other = "req-" + uuid.uuid4().hex[:8]
    assert stores[0].claim_request(other, time.time(), 0.2)[0] is True   # claimed
    assert stores[1].claim_request(other, time.time(), 0.2)[0] is False  # duplicate inside window
    time.sleep(0.4)
    assert stores[2].claim_request(other, time.time(), 0.2)[0] is True   # window expired


# ---------------------------------------------------------------------------- rate limits
def test_token_bucket_is_atomic_under_concurrency(redis_url):
    prefix = _new_prefix()
    stores = [make_store(redis_url, prefix) for _ in range(4)]
    now = time.time()

    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(lambda i: stores[i % 4].take_token("b", 10.0, 3600.0, now), range(40)))

    allowed = [r for r in results if r[0]]
    denied = [r for r in results if not r[0]]
    assert len(allowed) == 10
    assert len(denied) == 30
    assert all(retry > 0 for _, retry in denied)


def test_clear_keeps_rate_limit_buckets(store):
    now = time.time()
    allowed = 0
    for _ in range(10):
        if not store.take_token("b", 2.0, 3600.0, now)[0]:
            break
        allowed += 1
    assert allowed == 2

    store.update_session("s", lambda st: st.history.append(HistoryEntry(tool="t0", category="x")))
    store.create_approval(_record(), "{}")

    store.clear()

    assert store.get_session("s").history == []
    assert store.list_approvals() == []
    # buckets are security state: a reset must not reset the rate limit
    assert store.take_token("b", 2.0, 3600.0, now)[0] is False


# ------------------------------------------------------------------------ construction
def test_build_state_store_redis_requires_url_and_is_allowed_in_production(redis_url):
    with pytest.raises(RuntimeError):
        build_state_store("redis", None, SECRET, production=True)

    built = build_state_store("redis", None, SECRET, production=True, redis_url=redis_url)
    assert built.backend == "redis"
    assert built.shared is True


def test_unreachable_redis_fails_at_startup():
    with pytest.raises(Exception):
        RedisStateStore("redis://127.0.0.1:1/0", SECRET)


# --------------------------------------------------------------------- multi-replica e2e
async def test_two_gateway_replicas_on_redis_cannot_both_approve(redis_url, tmp_path, sandbox):
    prefix = _new_prefix()
    settings = get_settings().model_copy(update={"approval_secret": SECRET,
                                                 "state_backend": "redis",
                                                 "redis_url": redis_url})

    replicas: list[Any] = []
    counters: list[CountingExecutor] = []
    for i in range(2):
        gw = build_gateway(settings=settings, events_db=tmp_path / f"ev{i}.db",
                           detection_mode="rules", policy=approval_test_policy(),
                           state=RedisStateStore(redis_url, SECRET, prefix=prefix))
        counter = CountingExecutor(gw.executor)
        gw.executor = counter
        replicas.append(gw)
        counters.append(counter)
    a, b = replicas

    resp, _req = await hold(a)
    assert b.approvals.get(resp.approval_id).status is ApprovalStatus.PENDING  # shared state

    results = await asyncio.gather(
        a.resolve_approval(resp.approval_id, True, reviewer="op-a"),
        b.resolve_approval(resp.approval_id, True, reviewer="op-b"),
        return_exceptions=True)

    ok = [r for r in results if not isinstance(r, Exception)]
    errors = [r for r in results if isinstance(r, Exception)]
    assert len(ok) == 1
    assert len(errors) == 1
    assert isinstance(errors[0], ApprovalError)
    assert errors[0].status_code == 409
    assert len(a.executor.calls) + len(b.executor.calls) == 1


async def test_redis_session_state_is_shared_between_replicas(redis_url, tmp_path, sandbox):
    prefix = _new_prefix()
    settings = get_settings().model_copy(update={"approval_secret": SECRET,
                                                 "state_backend": "redis",
                                                 "redis_url": redis_url})

    def replica(i: int):
        return build_gateway(settings=settings, events_db=tmp_path / f"ev{i}.db",
                             detection_mode="rules",
                             state=RedisStateStore(redis_url, SECRET, prefix=prefix))

    a, b = replica(0), replica(1)

    await a.handle(make_request("read_file", {"path": "notes/meeting_notes.txt"},
                                session_id="shared-s"))

    keys = [k.decode() if isinstance(k, bytes) else k
            for k in a.state.r.scan_iter(match=a.state._k("session", "*"))]
    assert len(keys) == 1

    key_prefix = f"{prefix}:session:"
    assert keys[0].startswith(key_prefix)
    key_suffix = keys[0][len(key_prefix):]

    assert len(a.state.get_session(key_suffix).history) == 1
    assert len(b.state.get_session(key_suffix).history) == 1


def test_pii_guard_flag_persists_in_redis(store):
    store.update_session("pii-k", lambda s: setattr(s, "pii_guard", True))
    assert store.get_session("pii-k").pii_guard is True


async def test_two_person_final_approvals_across_replicas_execute_once(redis_url, tmp_path, sandbox):
    """Two-person tool on Redis: after one approval, two different people give the final approval at the
    same time on two replicas - exactly one wins, the tool runs once, the record names two approvers."""
    from tests.integration.test_separation_of_duties import ALICE, BOB, CAROL, sod_policy

    prefix = _new_prefix()
    settings = get_settings().model_copy(update={"approval_secret": SECRET, "state_backend": "redis",
                                                 "redis_url": redis_url})
    replicas = []
    for i in range(2):
        gw = build_gateway(settings=settings, events_db=tmp_path / f"sod{i}.db", detection_mode="rules",
                           policy=sod_policy(), state=RedisStateStore(redis_url, SECRET, prefix=prefix))
        gw.executor = CountingExecutor(gw.executor)
        replicas.append(gw)
    a, b = replicas
    resp = await a.handle(held_request(), submitted_by="alice", submitter_ids=ALICE)
    assert resp.decision == Decision.HUMAN_APPROVAL_REQUIRED, resp.reasons
    first = await a.resolve_approval(resp.approval_id, True, "bob", reviewer_ids=BOB)
    assert first.status is ApprovalStatus.PENDING

    def final(gw: Any, name: str, ids: frozenset[str]) -> Any:
        try:
            return asyncio.run(gw.resolve_approval(resp.approval_id, True, name, reviewer_ids=ids))
        except ApprovalError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda args: final(*args),
                                [(a, "carol", CAROL), (b, "dave", frozenset({"sub:dave"}))]))
    ok = [r for r in results if not isinstance(r, ApprovalError)]
    assert len(ok) == 1, results
    assert len(a.executor.calls) + len(b.executor.calls) == 1
    rec = a.state.get_approval(resp.approval_id)
    assert rec.status is ApprovalStatus.APPROVED and len(rec.approvals) == 2
