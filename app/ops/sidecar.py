"""The ops sidecar: ships the audit store off the VM, anchors chain heads, takes backups and e-mails alerts.

    python -m app.ops.sidecar                # run (container command in docker-compose.ops.yml)
    python -m app.ops.sidecar --test-email   # send one test e-mail and exit

The VM is usually stopped: backups run on start when the last success is older than 24 h, every 24 h while running,
and on a clean stop (SIGTERM) when the last one is older than 1 h. Nothing here is on the gateway's request path.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sqlite3
import sys
import time
from typing import Any

from app.ops.alerts import IncidentBook, Thresholds, observe_vm, start_cursor
from app.ops.backup import BackupError, run_backup
from app.ops.mailer import Mailer, MailError, format_notice
from app.ops.objectstore import StoreError, open_store
from app.ops.settings import OpsSettings
from app.ops.shipper import AuditShipper

log = logging.getLogger("mcpgw.ops")
TICK_SECONDS = 5.0


def build_mailer(settings: OpsSettings) -> Mailer | None:
    if not (settings.alert_to and settings.smtp_user and settings.smtp_password_file.is_file()):
        return None
    password = settings.smtp_password_file.read_text().strip()
    return Mailer(settings.smtp_host, settings.smtp_port, settings.smtp_user, password, settings.alert_to)


class Sidecar:
    def __init__(self, settings: OpsSettings, mailer: Any = None, started_at: float | None = None,
                 thresholds: Thresholds | None = None) -> None:
        self.s = settings
        self.started_at = time.time() if started_at is None else started_at
        self.t = thresholds or Thresholds()
        self.mailer = mailer
        audit_url, backup_url = settings.store_urls()
        self.audit_store, self.backup_store = open_store(audit_url), open_store(backup_url)
        settings.state_dir.mkdir(parents=True, exist_ok=True)
        self.shipper = AuditShipper(settings.db_path, self.audit_store, settings.state_dir / "cursor.json",
                                    settings.instance, anchor_every=settings.anchor_every)
        self.book = IncidentBook(settings.state_dir / "incidents.json", self.t)
        self._state_path = settings.state_dir / "sidecar.json"
        self.state: dict[str, Any] = self._load()
        if not self.state.get("alert_cursor"):
            self.state["alert_cursor"] = start_cursor(settings.db_path, self.started_at)
        self._last = {"ship": None, "anchor": None, "alert": None}

    def _load(self) -> dict[str, Any]:
        try:
            return {"last_backup": None, "last_backup_error": None, "last_attempt": None,
                    **json.loads(self._state_path.read_text())}
        except (OSError, ValueError):
            return {"last_backup": None, "last_backup_error": None, "last_attempt": None}

    def _save(self) -> None:
        tmp = self._state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        os.replace(tmp, self._state_path)

    def _persist(self) -> None:
        try:
            self._save()
        except OSError as exc:
            log.error("cannot write ops state (%s); schedules restart from scratch after a restart",
                      type(exc).__name__)

    def _due(self, what: str, now: float, every: float) -> bool:
        last = self._last[what]
        if last is None or now - last >= every:
            self._last[what] = now
            return True
        return False

    # ------------------------------------------------------------------ jobs
    def backup(self, now: float) -> None:
        self.state["last_attempt"] = now
        self._persist()
        try:
            run_backup(self.s.db_path, self.backup_store, now, self.s.redis_url,
                       self.s.redis_dump_dir if self.s.redis_url else None)
        except (BackupError, StoreError) as exc:
            self.state["last_backup_error"] = str(exc)[:300]
            log.warning("backup failed: %s", self.state["last_backup_error"])
        except Exception as exc:                     # noqa: BLE001 - Redis, SQLite, I/O: never kill the sidecar
            # Only the exception type: driver messages can contain connection URLs.
            self.state["last_backup_error"] = f"{type(exc).__name__}"
            log.warning("backup failed: %s", type(exc).__name__)
        else:
            self.state.update(last_backup=now, last_backup_error=None)
            log.info("backup done")
        self._persist()

    def _backup_due(self, now: float) -> bool:
        last, attempt = self.state["last_backup"], self.state["last_attempt"]
        if last is not None and now - last < self.s.backup_every:
            return False
        return attempt is None or self.state["last_backup_error"] is None or now - attempt >= self.s.backup_retry

    def alerts(self, now: float) -> None:
        observations = observe_vm(self.s.db_path, now, cursor=self.state["alert_cursor"], production=self.s.production,
                                  backlog_age=self.shipper.backlog_age(now), last_backup=self.state["last_backup"],
                                  last_backup_error=self.state["last_backup_error"], running_since=self.started_at,
                                  thresholds=self.t)
        for notice in self.book.update(observations, now):
            subject, body = format_notice(notice, self.s.console_url)
            if self.mailer is None:
                log.warning("alert (no mailer configured)", extra={"event": {"subject": subject}})
                continue
            try:
                self.mailer.send(subject, body)
            except MailError as exc:
                log.warning("alert e-mail failed; will retry", extra={"event": {"error": str(exc)}})
                continue
            self.book.mark_sent(notice, now)
        self._persist()

    def _job(self, name: str, fn: Any) -> bool:
        try:
            fn()
            return True
        except Exception as exc:                     # noqa: BLE001 - one failing job never stops the others
            log.warning("%s failed: %s", name, type(exc).__name__)
            return False

    def tick(self, now: float) -> None:
        """One scheduling pass; every job is isolated so one failure never stops the others."""
        if self._due("ship", now, self.s.ship_every):
            self._job("audit shipping", self.shipper.ship_once)
        prev_anchor = self._last["anchor"]
        if self._due("anchor", now, self.s.anchor_every):
            if not self._job("anchor", lambda: self.shipper.anchor_once(now)):
                self._last["anchor"] = prev_anchor
        if self._backup_due(now):
            self._job("backup", lambda: self.backup(now))
        prev = self._last["alert"]
        if self._due("alert", now, self.s.alert_every):
            if not self._job("alert evaluation", lambda: self.alerts(now)):
                self._last["alert"] = prev

    def shutdown(self, now: float) -> None:
        last = self.state["last_backup"]
        if last is None or now - last > self.s.shutdown_backup_if_older:
            self.backup(now)

    def run(self) -> None:
        stop = {"flag": False}
        signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
        signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
        log.info("ops sidecar started", extra={"event": {"instance": self.s.instance}})
        while not stop["flag"]:
            self.tick(time.time())
            for _ in range(int(TICK_SECONDS * 10)):
                if stop["flag"]:
                    break
                time.sleep(0.1)
        self.shutdown(time.time())
        log.info("ops sidecar stopped")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-email", action="store_true", help="send one test e-mail and exit")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = OpsSettings()
    mailer = build_mailer(settings)
    if args.test_email:
        if mailer is None:
            print("e-mail is not configured (OPS_ALERT_TO, OPS_SMTP_USER, OPS_SMTP_PASSWORD_FILE)")
            return 1
        try:
            mailer.send("[mcp-gateway] test e-mail", "Alerts from the MCP security gateway will arrive like this.\n")
        except MailError as exc:
            print(f"test e-mail FAILED: {exc}")
            return 1
        print("test e-mail sent")
        return 0
    Sidecar(settings, mailer=mailer).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
