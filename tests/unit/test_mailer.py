from __future__ import annotations

import smtplib
import time

import pytest

from app.gateway.store import EventStore
from app.ops.alerts import Notice, Thresholds, observe_vm
from app.ops.mailer import Mailer, MailError, format_notice


class FakeSMTP:
    instances: list["FakeSMTP"] = []

    def __init__(self, host, port, timeout=None):
        self.host, self.port, self.timeout, self.calls, self.messages = host, port, timeout, [], []
        FakeSMTP.instances.append(self)

    def starttls(self, context=None):
        self.calls.append("starttls")

    def login(self, user, password):
        self.calls.append(("login", user, password))

    def send_message(self, msg):
        self.calls.append("send")
        self.messages.append(msg)

    def quit(self):
        self.calls.append("quit")


class BrokenSMTP(FakeSMTP):
    def login(self, user, password):
        raise smtplib.SMTPAuthenticationError(535, b"bad credentials for app-password-123")


def test_send_uses_starttls_and_login():
    FakeSMTP.instances.clear()
    m = Mailer("smtp.gmail.com", 587, "me@gmail.com", "app-password-123", "owner@example.com", smtp_factory=FakeSMTP)
    m.send("[mcp-gateway] approval_replay started", "body")
    smtp = FakeSMTP.instances[-1]
    assert (smtp.host, smtp.port, smtp.timeout) == ("smtp.gmail.com", 587, 20)
    assert smtp.calls[:2] == ["starttls", ("login", "me@gmail.com", "app-password-123")] and smtp.calls[-1] == "quit"
    msg = smtp.messages[0]
    assert msg["To"] == "owner@example.com" and msg["From"] == "me@gmail.com"
    assert msg["Subject"] == "[mcp-gateway] approval_replay started"


def test_send_failure_hides_password():
    m = Mailer("smtp.gmail.com", 587, "me@gmail.com", "app-password-123", "owner@example.com", smtp_factory=BrokenSMTP)
    with pytest.raises(MailError) as err:
        m.send("s", "b")
    assert "app-password-123" not in str(err.value)


def test_format_notice_subject_and_body():
    subject, body = format_notice(Notice("started", "approval_replay", "approval a1 replayed by op"),
                                  "https://console.example/ui/")
    assert subject == "[mcp-gateway] approval_replay started"
    assert "approval a1 replayed by op" in body and "https://console.example/ui/" in body
    assert format_notice(Notice("resolved", "gateway_down", ""), None)[0] == "[mcp-gateway] gateway_down resolved"


def test_body_never_contains_secrets(tmp_path):
    db = EventStore(tmp_path / "audit.db")
    before = time.time()
    db.audit("approval_replay_attempt", principal="op", approval_id="a1", event_id="e1",
             attempted="approve", token="Bearer eyJsecret.token.value", parameters={"query": "SELECT ssn FROM x"})
    (o,) = [o for o in observe_vm(db.path, time.time(), cursor={"epoch": db.epoch, "seq": 0}, production=True,
                                  backlog_age=0,
                                  last_backup=time.time(), last_backup_error=None, running_since=time.time(),
                                  thresholds=Thresholds()) if o.key == "approval_replay"]
    _, body = format_notice(Notice("started", o.key, o.detail), None)
    assert "a1" in body and "op" in body
    assert "eyJsecret" not in body and "SELECT ssn" not in body
