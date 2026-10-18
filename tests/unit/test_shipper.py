from __future__ import annotations

import json

import pytest

from app.gateway.store import TABLES, EventStore
from app.ops.objectstore import LocalObjectStore, StoreError
from app.ops.shipper import AuditShipper


class FlakyStore:
    """Wraps a store; fails the next ``fail`` calls of ``put``."""

    def __init__(self, inner: LocalObjectStore) -> None:
        self.inner, self.fail, self.puts = inner, 0, 0

    def put(self, name: str, data: bytes) -> None:
        if self.fail:
            self.fail -= 1
            raise StoreError("down")
        self.puts += 1
        self.inner.put(name, data)

    def get(self, name: str) -> bytes:
        return self.inner.get(name)

    def list(self, prefix: str) -> list[str]:
        return self.inner.list(prefix)


@pytest.fixture
def env(tmp_path):
    db = EventStore(tmp_path / "audit.db")
    store = LocalObjectStore(tmp_path / "remote")
    return db, store, tmp_path


def shipper(env, store=None, batch=500) -> AuditShipper:
    db, remote, tmp = env
    return AuditShipper(tmp / "audit.db", store or remote, tmp / "cursor.json", "vm1", batch=batch)


def audit(db: EventStore, n: int, start: int = 0) -> None:
    for i in range(start, start + n):
        db.audit("auth_failure", principal=f"p{i}", reason="x")


def shipped_rowids(store, epoch: str, table: str) -> list[int]:
    ids: list[int] = []
    for name in store.list(f"audit/{epoch}/{table}/"):
        ids += [json.loads(line)["rowid"] for line in store.get(name).decode().splitlines()]
    return ids


def test_ships_all_tables_in_order(env):
    db, store, _ = env
    audit(db, 7)
    db.annotate("e1", "output_taint", {"reason": "r"})
    s = shipper(env, batch=3)
    assert s.ship_once() == 8
    epoch = db.epoch
    assert json.loads(store.get(f"audit/{epoch}/EPOCH.json"))["epoch"] == epoch
    assert shipped_rowids(store, epoch, "audit_log") == list(range(1, 8))
    assert store.list(f"audit/{epoch}/audit_log/")[0] == f"audit/{epoch}/audit_log/000000000001-000000000003.jsonl"
    assert shipped_rowids(store, epoch, "event_annotations") == [1]
    row = json.loads(store.get(store.list(f"audit/{epoch}/audit_log/")[0]).decode().splitlines()[0])
    assert set(row) >= {"rowid", "seq", "ts", "kind", "principal", "data", "chain_hash"}
    assert s.ship_once() == 0


def test_restart_resumes_from_cursor(env):
    db, store, _ = env
    audit(db, 3)
    shipper(env).ship_once()
    audit(db, 2, start=3)
    fresh = shipper(env)
    assert fresh.ship_once() == 2
    assert shipped_rowids(store, db.epoch, "audit_log") == [1, 2, 3, 4, 5]


def test_outage_then_recovery_ships_backlog_once(env):
    db, store, _ = env
    flaky = FlakyStore(store)
    s = shipper(env, store=flaky)
    audit(db, 4)
    ts0 = db.rows_after("audit_log", 0, 1)[0]["ts"]
    flaky.fail = 3
    for _ in range(3):
        with pytest.raises(StoreError):
            s.ship_once()
    assert s.backlog_age(ts0 + 600) == pytest.approx(600, abs=1)
    audit(db, 2, start=4)
    assert s.ship_once() == 6
    assert shipped_rowids(store, db.epoch, "audit_log") == [1, 2, 3, 4, 5, 6]
    assert s.backlog_age(ts0 + 900) == 0


def test_crash_after_put_before_cursor_is_idempotent(env, monkeypatch):
    db, store, tmp = env
    audit(db, 3)
    s = shipper(env)
    monkeypatch.setattr(AuditShipper, "_save", lambda self: (_ for _ in ()).throw(OSError("crash")))
    with pytest.raises(OSError):
        s.ship_once()
    monkeypatch.undo()
    audit(db, 1, start=3)
    assert shipper(env).ship_once() >= 1
    ids = shipped_rowids(store, db.epoch, "audit_log")
    assert sorted(set(ids)) == [1, 2, 3, 4]          # no gap; an overlapping batch is allowed


def test_new_epoch_after_clear(env):
    db, store, _ = env
    audit(db, 3)
    s = shipper(env)
    s.ship_once()
    old = db.epoch
    db.clear()
    audit(db, 2)
    assert s.ship_once() == 2
    assert db.epoch != old
    assert json.loads(store.get(f"audit/{db.epoch}/EPOCH.json"))["epoch"] == db.epoch
    assert shipped_rowids(store, db.epoch, "audit_log") == [1, 2]
    assert shipped_rowids(store, old, "audit_log") == [1, 2, 3]


def test_anchor_only_when_changed_or_due(env):
    db, store, _ = env
    s = shipper(env)
    audit(db, 2)
    first = s.anchor_once(1000.0)
    assert first and first.startswith(f"anchors/{db.epoch}/")
    body = json.loads(store.get(first))
    assert body["epoch"] == db.epoch and body["instance"] == "vm1" and set(body["tables"]) == set(TABLES)
    assert body["tables"]["audit_log"]["rows"] == 2
    assert s.anchor_once(1010.0) is None                     # unchanged, not yet due
    audit(db, 1, start=2)
    assert s.anchor_once(1020.0) is not None                 # changed
    assert s.anchor_once(1020.0 + 299) is None
    assert s.anchor_once(1020.0 + 300) is not None           # due after 5 min


def test_reset_during_shipping_never_misfiles_rows(env, monkeypatch):
    """A reset (plus new traffic) landing between reading the epoch and reading rows must not file new-epoch rows
    under the old epoch."""
    db, store, tmp = env
    audit(db, 3)
    s = shipper(env)
    s.ship_once()
    old = db.epoch
    audit(db, 1, start=3)                                      # row 4 of the old epoch, not shipped yet
    gateway = EventStore(tmp / "audit.db")                     # the gateway's own connection
    original = EventStore.rows_after
    fired = []

    def interleave(self, table, rowid, limit):
        if self is s.db and table == "audit_log" and not fired:
            fired.append(1)
            gateway.clear()
            for i in range(6):
                gateway.audit("auth_failure", principal=f"new{i}", reason="x")
        return original(self, table, rowid, limit)

    monkeypatch.setattr(EventStore, "rows_after", interleave)
    s.ship_once()
    monkeypatch.undo()
    s.ship_once()
    from app.ops.verify import verify_offbox
    result = verify_offbox(store)
    assert fired and result.ok, result.problems
    assert shipped_rowids(store, old, "audit_log") == [1, 2, 3, 4]


def test_anchor_is_filed_under_the_epoch_of_its_heads(env, monkeypatch):
    db, store, tmp = env
    audit(db, 2)
    s = shipper(env)
    s.ship_once()
    gateway = EventStore(tmp / "audit.db")
    original = EventStore.heads

    def reset_first(self):
        if self is s.db:
            gateway.clear()
        return original(self)

    monkeypatch.setattr(EventStore, "heads", reset_first)
    name = s.anchor_once(1000.0)
    monkeypatch.undo()
    assert name.split("/")[1] == json.loads(store.get(name))["epoch"]
