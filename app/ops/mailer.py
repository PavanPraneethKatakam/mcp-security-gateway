"""E-mail delivery for alerts over SMTP with STARTTLS (e.g. Gmail with an app password)."""

from __future__ import annotations

import smtplib
import ssl
from collections.abc import Callable
from email.message import EmailMessage
from typing import Any

from app.ops.alerts import Notice

SUBJECT_PREFIX = "[mcp-gateway]"


class MailError(Exception):
    """Sending failed. Never carries the SMTP password."""


class Mailer:
    def __init__(self, host: str, port: int, user: str, password: str, to: str, sender: str | None = None,
                 smtp_factory: Callable[..., Any] = smtplib.SMTP) -> None:
        self.host, self.port, self.user, self._password = host, port, user, password
        self.to, self.sender, self._factory = to, sender or user, smtp_factory

    def send(self, subject: str, body: str) -> None:
        msg = EmailMessage()
        msg["From"], msg["To"], msg["Subject"] = self.sender, self.to, subject
        msg.set_content(body)
        try:
            smtp = self._factory(self.host, self.port, timeout=20)
            try:
                smtp.starttls(context=ssl.create_default_context())
                smtp.login(self.user, self._password)
                smtp.send_message(msg)
            finally:
                try:
                    smtp.quit()
                except (smtplib.SMTPException, OSError):
                    pass
        except (smtplib.SMTPException, OSError) as exc:
            raise MailError(f"sending to {self.host}:{self.port} failed: {type(exc).__name__}") from None


def format_notice(notice: Notice, console_url: str | None) -> tuple[str, str]:
    subject = f"{SUBJECT_PREFIX} {notice.key} {notice.kind}"
    if notice.dedupe:
        subject += f" ({notice.dedupe})"
    intro = {"started": "An incident started:", "resolved": "The incident has cleared (quiet for 10 minutes).",
             "reminder": "Reminder: this incident is still active after 24 hours:"}[notice.kind]
    lines = [intro, "", f"alert: {notice.key}"]
    if notice.detail:
        lines += ["", notice.detail]
    if console_url:
        lines += ["", f"console: {console_url}"]
    return subject, "\n".join(lines) + "\n"
