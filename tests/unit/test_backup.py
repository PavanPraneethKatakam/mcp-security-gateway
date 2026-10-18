from __future__ import annotations

import json
import os
import threading

import pytest

from app.gateway.store import EventStore
from app.ops.backup import BackupError, Manifest, RestoreError, last_success, restore, run_backup
from app.ops.objectstore import LocalObjectStore
from app.ops.shipper import AuditShipper


@pytest.fixture
def env(tmp_path):
    db = EventStore(tmp_path / "data" / "audit_events.db")
    for i in range(20):
        db.audit("auth_failure", principal=f"p{i}", reason="x")
    return db, LocalObjectStore(tmp_path / "backups"), tmp_path


def test_backup_restore_round_trip_verifies(env):
    db, store, tmp = env
    m = run_backup(tmp / "data" / "audit_events.db", store, now=1_760_000_000.0)
    assert isinstance(m, Manifest) and m.backup_id == "20251009T085320Z"
    assert store.list("backups/") == [f"backups/{m.backup_id}.manifest.json", f"backups/{m.backup_id}.tar.gz"]
    assert m.heads["tables"]["audit_log"]["rows"] == 20 and set(m.files) == {"audit_events.db"}
    assert last_success(store) == 1_760_000_000.0
    report = restore(store, m.backup_id, tmp / "restored")
    assert report["ok"], report["problems"]
    assert report["heads"] == db.heads()
    assert EventStore(tmp / "restored" / "audit_events.db").verify_integrity()["ok"]


def test_backup_during_concurrent_writes_verifies(env):
    db, store, tmp = env
    stop = threading.Event()

    def writer() -> None:
        i = 0
        while not stop.is_set():
            db.audit("rate_limited", principal=f"w{i}")
            i += 1

    t = threading.Thread(target=writer)
    t.start()
    try:
        manifests = [run_backup(tmp / "data" / "audit_events.db", store, now=1_760_000_000.0 + k) for k in range(3)]
    finally:
        stop.set()
        t.join()
    for k, m in enumerate(manifests):
        report = restore(store, m.backup_id, tmp / f"r{k}")
        assert report["ok"], report["problems"]


def test_corrupt_source_is_not_uploaded(env):
    db, store, tmp = env
    import sqlite3
    with sqlite3.connect(tmp / "data" / "audit_events.db") as c:      # bypass the store: edit a chained row
        c.execute("DROP TRIGGER audit_log_no_update")
        c.execute("UPDATE audit_log SET principal='mallory' WHERE seq=3")
    with pytest.raises(BackupError, match="integrity"):
        run_backup(tmp / "data" / "audit_events.db", store, now=1_760_000_000.0)
    assert store.list("backups/") == []


def test_manifest_mismatch_refused(env):
    db, store, tmp = env
    m = run_backup(tmp / "data" / "audit_events.db", store, now=1_760_000_000.0)
    path = store.root / f"backups/{m.backup_id}.tar.gz"
    os.chmod(path, 0o644)
    data = bytearray(path.read_bytes())
    data[-10] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(RestoreError, match="checksum"):
        restore(store, m.backup_id, tmp / "restored")


def test_restore_refuses_non_empty_target(env):
    db, store, tmp = env
    m = run_backup(tmp / "data" / "audit_events.db", store, now=1_760_000_000.0)
    (tmp / "busy").mkdir()
    (tmp / "busy" / "x").write_text("x")
    with pytest.raises(RestoreError, match="not empty"):
        restore(store, m.backup_id, tmp / "busy")


def test_restore_matches_offbox(env):
    db, store, tmp = env
    remote = LocalObjectStore(tmp / "audit")
    AuditShipper(tmp / "data" / "audit_events.db", remote, tmp / "cursor.json", "vm1").ship_once()
    m = run_backup(tmp / "data" / "audit_events.db", store, now=1_760_000_000.0)
    assert restore(store, m.backup_id, tmp / "r1", offbox=remote)["ok"]
    # an off-box copy that disagrees with the backup (here: shipped from a different history) is reported
    other = EventStore(tmp / "other.db")
    with __import__("sqlite3").connect(tmp / "other.db") as c:
        c.execute("UPDATE meta SET value=? WHERE key='epoch'", (db.epoch,))
    for i in range(20):
        other.audit("auth_failure", principal="z", reason="x")
    remote2 = LocalObjectStore(tmp / "audit2")
    AuditShipper(tmp / "other.db", remote2, tmp / "cursor2.json", "vm1").ship_once()
    report = restore(store, m.backup_id, tmp / "r2", offbox=remote2)
    assert not report["ok"] and any("off-box" in p for p in report["problems"])


def test_manifest_json_round_trip(env):
    db, store, tmp = env
    m = run_backup(tmp / "data" / "audit_events.db", store, now=1_760_000_000.0)
    again = Manifest.from_json(store.get(f"backups/{m.backup_id}.manifest.json"))
    assert again == m and json.loads(m.to_json())["gateway_version"]


def test_cli_backup_list_restore(env, capsys):
    from scripts.backup import main as backup_main
    from scripts.restore import main as restore_main

    db, store, tmp = env
    url = f"file://{store.root}"
    assert backup_main(["--store", url, "--db", str(tmp / "data" / "audit_events.db")]) == 0
    backup_id = capsys.readouterr().out.split()[1].rstrip(":")
    assert restore_main(["--store", url]) == 0 and backup_id in capsys.readouterr().out
    assert restore_main(["--store", url, "--id", backup_id, "--to", str(tmp / "cli-restore")]) == 0
    assert "OK" in capsys.readouterr().out
    assert backup_main(["--store", url, "--db", str(tmp / "missing" / "nope.db")]) == 1


def test_missing_source_is_an_error_not_an_empty_backup(tmp_path):
    store = LocalObjectStore(tmp_path / "b")
    (tmp_path / "data").mkdir()
    with pytest.raises(BackupError, match="not found"):
        run_backup(tmp_path / "data" / "audit_events.db", store, now=1_760_000_000.0)
    assert not (tmp_path / "data" / "audit_events.db").exists() and store.list("backups/") == []
