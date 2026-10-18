from __future__ import annotations

import time

import pytest

from app.gateway.store import EventStore
from app.ops.alerts import IncidentBook, Notice, Observation, Thresholds, observe_vm

T = Thresholds()


@pytest.fixture
def db(tmp_path):
    return EventStore(tmp_path / "audit.db")


def observe(db, now, *, cursor=None, production=True, backlog=0.0, last_backup=None, backup_error=None,
            running_since=None):
    cursor = cursor if cursor is not None else {"epoch": db.epoch, "seq": 0}
    return observe_vm(db.path, now, cursor=cursor, production=production, backlog_age=backlog,
                      last_backup=last_backup if last_backup is not None else now,
                      last_backup_error=backup_error,
                      running_since=running_since if running_since is not None else now, thresholds=T)


def keys(observations):
    return sorted(o.key for o in observations if o.active)


def test_auth_failure_burst_threshold(db):
    for _ in range(19):
        db.audit("auth_failure", principal=None, reason="bad", client="1.2.3.4")
    now = time.time()
    assert "auth_failure_burst" not in keys(observe(db, now))
    db.audit("auth_failure", principal=None, reason="bad", client="1.2.3.4")
    assert "auth_failure_burst" in keys(observe(db, now))
    assert "auth_failure_burst" not in keys(observe(db, now + T.auth_burst_window + 1))


@pytest.mark.parametrize("kind,key", [("approval_replay_attempt", "approval_replay"),
                                      ("approval_revalidation_failed", "revalidation_failed"),
                                      ("self_approval_attempt", "self_approval"),
                                      ("config_reload_failed", "config_reload_failed")])
def test_any_event_rules_fire_on_new_rows_only(db, kind, key):
    cursor = {"epoch": db.epoch, "seq": 0}
    assert key not in keys(observe(db, time.time(), cursor=cursor))
    db.audit(kind, principal="op", approval_id="a1", event_id="e1")
    assert key in keys(observe(db, time.time(), cursor=cursor))
    assert key not in keys(observe(db, time.time(), cursor=cursor))   # already seen in the previous evaluation


def test_credential_expiring_is_per_key(db):
    before = time.time()
    db.audit("credential_expiring", principal="gateway", key="bot-a", expires_at=1.0)
    db.audit("credential_expiring", principal="gateway", key="bot-b", expires_at=1.0)
    obs = [o for o in observe(db, time.time()) if o.key == "credential_expiring"]
    assert sorted(o.dedupe for o in obs) == ["bot-a", "bot-b"]


def test_audit_reset_only_in_production(db):
    before = time.time()
    db.audit("admin_reset", principal="admin")
    assert "audit_reset" in keys(observe(db, time.time(), production=True))
    assert "audit_reset" not in keys(observe(db, time.time(), production=False))


def test_audit_integrity(db):
    import sqlite3
    db.audit("auth_failure", principal="p", reason="x")
    assert "audit_integrity" not in keys(observe(db, time.time()))
    with sqlite3.connect(db.path) as c:
        c.execute("DROP TRIGGER audit_log_no_update")
        c.execute("UPDATE audit_log SET principal='mallory'")
    assert "audit_integrity" in keys(observe(db, time.time()))


def test_shipping_backlog(db):
    assert "shipping_backlog" not in keys(observe(db, time.time(), backlog=T.backlog_max))
    assert "shipping_backlog" in keys(observe(db, time.time(), backlog=T.backlog_max + 1))


def test_backup_failed_rules(db):
    now = time.time()
    assert "backup_failed" in keys(observe(db, now, backup_error="redis BGSAVE failed"))
    # no successful backup in 24 h, but the VM only started 30 min ago: not yet
    assert "backup_failed" not in keys(observe(db, now, last_backup=now - 3 * 86400, running_since=now - 1800))
    assert "backup_failed" in keys(observe(db, now, last_backup=now - 3 * 86400, running_since=now - 3601))
    assert "backup_failed" not in keys(observe(db, now, last_backup=now - 3600, running_since=now - 7200))


# ------------------------------------------------------------------ incidents


def obs(key="approval_replay", dedupe="", detail="replay of a1"):
    return Observation(key=key, active=True, detail=detail, dedupe=dedupe)


def send_all(book, notices, now):
    for n in notices:
        book.mark_sent(n, now)
    return [(n.kind, n.key) for n in notices]


def test_one_started_one_resolved(tmp_path):
    book = IncidentBook(tmp_path / "book.json")
    assert send_all(book, book.update([obs()], 0), 0) == [("started", "approval_replay")]
    assert send_all(book, book.update([], 60), 60) == []
    assert send_all(book, book.update([], T.resolve_after - 1), 0) == []           # quiet, but not long enough
    assert send_all(book, book.update([], T.resolve_after + 1), 0) == [("resolved", "approval_replay")]
    assert send_all(book, book.update([], T.resolve_after + 100), 0) == []


def test_no_repeat_while_active(tmp_path):
    book = IncidentBook(tmp_path / "book.json")
    send_all(book, book.update([obs()], 0), 0)
    for t in range(60, 3600, 60):
        assert send_all(book, book.update([obs()], t), t) == []


def test_reminder_after_24h(tmp_path):
    book = IncidentBook(tmp_path / "book.json")
    send_all(book, book.update([obs()], 0), 0)
    assert send_all(book, book.update([obs()], T.reminder_after - 60), 0) == []
    assert send_all(book, book.update([obs()], T.reminder_after + 1), T.reminder_after + 1) == [
        ("reminder", "approval_replay")]
    assert send_all(book, book.update([obs()], T.reminder_after + 120), 0) == []


def test_state_survives_restart(tmp_path):
    book = IncidentBook(tmp_path / "book.json")
    send_all(book, book.update([obs()], 0), 0)
    again = IncidentBook(tmp_path / "book.json")
    assert send_all(again, again.update([obs()], 60), 60) == []
    assert send_all(again, again.update([], T.resolve_after + 120), 0) == [("resolved", "approval_replay")]


def test_failed_send_is_retried_not_duplicated(tmp_path):
    book = IncidentBook(tmp_path / "book.json")
    first = book.update([obs()], 0)
    assert [n.kind for n in first] == ["started"]           # send fails: not marked
    retry = book.update([obs()], 60)
    assert [n.kind for n in retry] == ["started"]
    send_all(book, retry, 60)
    assert book.update([obs()], 120) == []


def test_unannounced_incident_is_kept_until_its_started_mail_goes_out(tmp_path):
    """SMTP down for longer than the quiet period: the security alert is still delivered, then resolved."""
    book = IncidentBook(tmp_path / "book.json")
    book.update([obs()], 0)                                   # started never sent (SMTP down)
    late = book.update([], T.resolve_after + 3600)            # quiet for an hour, SMTP back
    assert [n.kind for n in late] == ["started"] and "cleared" in late[0].detail
    send_all(book, late, T.resolve_after + 3600)
    assert send_all(book, book.update([], T.resolve_after + 3700), 0) == [("resolved", "approval_replay")]


def test_credential_expiring_once_per_key_per_day(tmp_path):
    book = IncidentBook(tmp_path / "book.json")
    a, b = obs("credential_expiring", "bot-a"), obs("credential_expiring", "bot-b")
    assert len(send_all(book, book.update([a, b], 0), 0)) == 2
    send_all(book, book.update([], T.resolve_after + 1), T.resolve_after + 1)          # resolved
    assert send_all(book, book.update([a], 3600), 3600) == []                        # same day: suppressed
    assert send_all(book, book.update([a], 86400 + 10), 86400 + 10) == [("started", "credential_expiring")]


def test_notice_detail_is_carried(tmp_path):
    book = IncidentBook(tmp_path / "book.json")
    (n,) = book.update([obs(detail="approval a1 replayed by op")], 0)
    assert isinstance(n, Notice) and n.detail == "approval a1 replayed by op"


def test_cursor_follows_a_new_epoch(db):
    cursor = {"epoch": db.epoch, "seq": 0}
    db.audit("approval_replay_attempt", principal="op")
    observe(db, time.time(), cursor=cursor)
    db.clear()
    db.audit("approval_replay_attempt", principal="op2")              # seq 1 again, in a new epoch
    assert "approval_replay" in keys(observe(db, time.time(), cursor=cursor))
    assert cursor == {"epoch": db.epoch, "seq": 1}


def test_start_cursor_looks_back_ten_minutes(db, monkeypatch):
    from app.ops.alerts import start_cursor

    now = time.time()
    db.audit("approval_replay_attempt", principal="old")             # an old row: must not alert at start
    import sqlite3
    with sqlite3.connect(db.path) as c:
        c.execute("DROP TRIGGER audit_log_no_update")
        c.execute("UPDATE audit_log SET ts = ?", (now - 3600,))
    db.audit("credential_expiring", principal="gateway", key="bot", expires_at=1.0)   # written at gateway start
    cursor = start_cursor(db.path, started_at=now, lookback=600)
    got = keys(observe(db, now + 5, cursor=cursor))
    assert "credential_expiring" in got and "approval_replay" not in got
