from __future__ import annotations

import json
import os
import sqlite3

import pytest

from app.gateway.store import EventStore
from app.ops.objectstore import LocalObjectStore
from app.ops.shipper import AuditShipper
from app.ops.verify import verify_offbox


@pytest.fixture
def env(tmp_path):
    db = EventStore(tmp_path / "audit.db")
    remote = LocalObjectStore(tmp_path / "remote")
    ship = AuditShipper(tmp_path / "audit.db", remote, tmp_path / "cursor.json", "vm1", batch=2)
    for i in range(5):
        db.audit("auth_failure", principal=f"p{i}", reason="x")
    db.annotate("e1", "output_taint", {"reason": "r"})
    ship.ship_once()
    ship.anchor_once(1000.0)
    return db, remote, ship, tmp_path


def live(store: EventStore):
    def heads(at: str | None) -> dict:
        out = store.heads()
        if at:
            out["at"] = {t: store.chain_at(t, int(n)) for t, n in (i.split(":") for i in at.split(","))}
        return out
    return heads


def rewrite(remote: LocalObjectStore, name: str, transform) -> None:
    path = remote.root / name
    os.chmod(path, 0o644)
    path.write_bytes(transform(path.read_bytes()))


def first_audit_object(remote, epoch):
    return remote.list(f"audit/{epoch}/audit_log/")[0]


def test_clean_history_verifies(env):
    db, remote, _, _ = env
    result = verify_offbox(remote, live_heads=live(db))
    assert result.ok, result.problems
    assert result.epochs[db.epoch]["audit_log"] == 5 and result.epochs[db.epoch]["event_annotations"] == 1


def test_edited_shipped_row_is_detected(env):
    db, remote, _, _ = env
    name = first_audit_object(remote, db.epoch)
    rewrite(remote, name, lambda b: b.replace(b'"p1"', b'"mallory"'))
    result = verify_offbox(remote)
    assert not result.ok and any("audit_log" in p and "rowid 2" in p for p in result.problems)


def test_missing_batch_is_a_gap(env):
    db, remote, _, _ = env
    name = remote.list(f"audit/{db.epoch}/audit_log/")[1]
    os.chmod(remote.root / name, 0o644)
    (remote.root / name).unlink()
    result = verify_offbox(remote)
    assert not result.ok and any("gap" in p for p in result.problems)


def test_swapped_rows_are_detected(env):
    db, remote, _, _ = env
    name = first_audit_object(remote, db.epoch)

    def swap(b: bytes) -> bytes:
        a, c = [json.loads(x) for x in b.decode().splitlines()]
        a["rowid"], c["rowid"] = c["rowid"], a["rowid"]
        a["seq"], c["seq"] = c["seq"], a["seq"]
        return (json.dumps(c) + "\n" + json.dumps(a) + "\n").encode()

    rewrite(remote, name, swap)
    assert not verify_offbox(remote).ok


def test_conflicting_overlap_is_detected(env):
    db, remote, _, _ = env
    rows = [json.loads(x) for x in remote.get(first_audit_object(remote, db.epoch)).decode().splitlines()]
    rows[0]["principal"] = "mallory"
    remote.put(f"audit/{db.epoch}/audit_log/000000000001-000000000001.jsonl", (json.dumps(rows[0]) + "\n").encode())
    result = verify_offbox(remote)
    assert not result.ok and any("conflicting" in p for p in result.problems)


def test_fully_recomputed_chain_on_vm_is_detected(env):
    db, remote, _, tmp = env
    forged = EventStore(tmp / "forged.db")
    for i in range(5):
        forged.audit("auth_failure", principal="mallory" if i == 1 else f"p{i}", reason="x")
    forged.annotate("e1", "output_taint", {"reason": "r"})
    assert forged.verify_integrity()["ok"]                       # internally consistent forgery
    with sqlite3.connect(tmp / "forged.db") as c:
        c.execute("UPDATE meta SET value=? WHERE key='epoch'", (db.epoch,))
    result = verify_offbox(remote, live_heads=live(forged))
    assert not result.ok and any("live chain diverges" in p for p in result.problems)


def test_forged_anchor_is_detected(env):
    db, remote, _, _ = env
    body = json.loads(remote.get(remote.list(f"anchors/{db.epoch}/")[0]))
    body["tables"]["audit_log"]["chain_hash"] = "f" * 64
    remote.put(f"anchors/{db.epoch}/{2000 * 1000:015d}.json", json.dumps(body).encode())
    result = verify_offbox(remote)
    assert not result.ok and any("anchor" in p for p in result.problems)


def test_anchor_row_count_never_decreases(env):
    db, remote, _, _ = env
    body = json.loads(remote.get(remote.list(f"anchors/{db.epoch}/")[0]))
    body["tables"]["audit_log"].update(rows=3, chain_hash=db.chain_at("audit_log", 3))
    remote.put(f"anchors/{db.epoch}/{2000 * 1000:015d}.json", json.dumps(body).encode())
    result = verify_offbox(remote)
    assert not result.ok and any("decreased" in p for p in result.problems)


def test_two_epochs_verify(env):
    db, remote, ship, _ = env
    old = db.epoch
    db.clear()
    db.audit("admin_reset", principal="admin")
    ship.ship_once()
    ship.anchor_once(2000.0)
    result = verify_offbox(remote, live_heads=live(db))
    assert result.ok, result.problems
    assert set(result.epochs) == {old, db.epoch}


def test_live_epoch_not_yet_shipped_is_a_note_not_a_problem(env):
    db, remote, _, _ = env
    db.clear()
    result = verify_offbox(remote, live_heads=live(db))
    assert result.ok and any("not shipped yet" in n for n in result.notes)


def test_cli_exit_codes(env, capsys):
    from scripts.verify_offbox import main

    db, remote, _, _ = env
    assert main(["--store", f"file://{remote.root}"]) == 0
    assert "OK" in capsys.readouterr().out
    rewrite(remote, first_audit_object(remote, db.epoch), lambda b: b.replace(b'"p0"', b'"x"'))
    assert main(["--store", f"file://{remote.root}"]) == 1
    assert "PROBLEM" in capsys.readouterr().out


def test_live_epoch_is_reported(env):
    db, remote, _, _ = env
    assert verify_offbox(remote, live_heads=live(db)).live_epoch == db.epoch


def test_skip_epochs_reads_nothing_for_them(env):
    db, remote, ship, _ = env
    old = db.epoch
    db.clear()
    db.audit("admin_reset", principal="admin")
    ship.ship_once()
    reads: list[str] = []

    class Counting:
        def get(self, name):
            reads.append(name)
            return remote.get(name)

        def list(self, prefix):
            return remote.list(prefix)

    result = verify_offbox(Counting(), skip_epochs={old})
    assert result.ok and old not in result.epochs and not any(old in n for n in reads)


def test_closed_epoch_with_unshipped_anchor_rows_is_noted(env):
    db, remote, ship, _ = env
    old = db.epoch
    db.audit("auth_failure", principal="late", reason="x")      # anchored but never shipped, then reset
    ship.anchor_once(5000.0)
    db.clear()
    result = verify_offbox(remote, live_heads=live(db))
    assert result.ok and any(old in n and "never shipped" in n for n in result.notes)
