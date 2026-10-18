from __future__ import annotations

import pytest

from app.gateway.store import EventStore
from app.ops.mailer import MailError
from app.ops.objectstore import LocalObjectStore
from app.ops.settings import OpsSettings
from app.ops.sidecar import Sidecar

T0 = 1_800_000_000.0


class FakeMailer:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []
        self.fail = False

    def send(self, subject: str, body: str) -> None:
        if self.fail:
            raise MailError("down")
        self.sent.append((subject, body))


@pytest.fixture
def env(tmp_path):
    db = EventStore(tmp_path / "data" / "audit_events.db")
    settings = OpsSettings(db_path=tmp_path / "data" / "audit_events.db", state_dir=tmp_path / "state",
                           store_dir=f"file://{tmp_path / 'remote'}", production=True, instance="vm1",
                           redis_url=None)
    mailer = FakeMailer()
    return db, settings, mailer, tmp_path


def make(env, now=T0):
    db, settings, mailer, _ = env
    return Sidecar(settings, mailer=mailer, started_at=now)


def backups(tmp_path):
    return [n for n in LocalObjectStore(tmp_path / "remote" / "backups").list("backups/") if n.endswith(".json")]


def test_startup_backup_when_overdue(env):
    _, _, _, tmp = env
    make(env).tick(T0)
    assert len(backups(tmp)) == 1


def test_no_backup_when_recent(env):
    _, _, _, tmp = env
    make(env).tick(T0)
    again = make(env, now=T0 + 3600)                 # restart one hour later: last backup is recent
    again.tick(T0 + 3600)
    assert len(backups(tmp)) == 1


def test_daily_backup_while_running(env):
    _, _, _, tmp = env
    s = make(env)
    for t in range(0, 2 * 86400 + 60, 600):
        s.tick(T0 + t)
    assert len(backups(tmp)) == 3                    # at start, after 24 h, after 48 h


def test_shutdown_backup_only_if_older_than_1h(env):
    _, _, _, tmp = env
    s = make(env)
    s.tick(T0)
    s.shutdown(T0 + 1800)
    assert len(backups(tmp)) == 1
    s.shutdown(T0 + 3601)
    assert len(backups(tmp)) == 2


def test_ships_and_anchors_on_schedule(env):
    db, _, _, tmp = env
    s = make(env)
    db.audit("auth_failure", principal="p", reason="x")
    s.tick(T0)
    remote = LocalObjectStore(tmp / "remote" / "audit")
    assert remote.list(f"audit/{db.epoch}/audit_log/") and len(remote.list(f"anchors/{db.epoch}/")) == 1
    db.audit("auth_failure", principal="p", reason="y")
    s.tick(T0 + 10)                                  # ship interval (30 s) not reached
    assert len(remote.list(f"audit/{db.epoch}/audit_log/")) == 1
    s.tick(T0 + 31)
    assert len(remote.list(f"audit/{db.epoch}/audit_log/")) == 2
    assert len(remote.list(f"anchors/{db.epoch}/")) == 1     # anchors every 5 min
    s.tick(T0 + 301)
    assert len(remote.list(f"anchors/{db.epoch}/")) == 2


def test_alert_sent_once(env):
    db, _, mailer, _ = env
    import time
    real = time.time()
    s = make(env, now=real)
    s.tick(real)
    db.audit("approval_replay_attempt", principal="op", approval_id="a1", event_id="e1")
    for k in range(1, 6):
        s.tick(real + 60 * k)
    subjects = [m[0] for m in mailer.sent]
    assert subjects == ["[mcp-gateway] approval_replay started"]
    for k in range(6, 20):
        s.tick(real + 60 * k)
    assert [m[0] for m in mailer.sent] == ["[mcp-gateway] approval_replay started",
                                           "[mcp-gateway] approval_replay resolved"]


def test_mail_outage_is_retried(env):
    db, _, mailer, _ = env
    import time
    real = time.time()
    s = make(env, now=real)
    s.tick(real)
    db.audit("self_approval_attempt", principal="alice", approval_id="a2")
    mailer.fail = True
    s.tick(real + 60)
    mailer.fail = False
    s.tick(real + 120)
    assert [m[0] for m in mailer.sent] == ["[mcp-gateway] self_approval started"]


def test_store_outage_never_crashes_tick(env, monkeypatch):
    db, _, _, _ = env
    s = make(env)
    from app.ops.objectstore import StoreError

    def boom(*a, **k):
        raise StoreError("unreachable")

    monkeypatch.setattr(LocalObjectStore, "put", boom)
    db.audit("auth_failure", principal="p", reason="x")
    s.tick(T0)                                        # ship, anchor and backup all fail: no exception
    assert s.state["last_backup_error"]


def test_settings_require_a_store(tmp_path):
    with pytest.raises(ValueError, match="store"):
        OpsSettings(db_path=tmp_path / "a.db", state_dir=tmp_path / "s", store_dir=None,
                    audit_store_url=None, backup_store_url=None)
