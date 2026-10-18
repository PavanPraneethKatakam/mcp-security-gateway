"""Azure Function (timer, every 5 min): the outside watcher for the gateway VM (docs/operations.md).

App settings (never in the repository; set by deploy/azure/watcher-deploy.sh):
  WATCH_VM_ID            /subscriptions/.../resourceGroups/.../providers/Microsoft.Compute/virtualMachines/<name>
  WATCH_HEALTH_URL       https://api.<ip>.sslip.io/healthz
  WATCH_API_URL          https://api.<ip>.sslip.io            (live chain heads; optional with WATCH_API_KEY)
  WATCH_API_KEY          viewer API key for /audit/heads      (optional)
  WATCH_AUDIT_READ_URL   SAS URL of the audit container, read + list
  WATCH_STATE_URL        SAS URL of the watcher container, read + write + create (the VM has no access to it)
  WATCH_SMTP_HOST / WATCH_SMTP_PORT / WATCH_SMTP_USER / WATCH_SMTP_PASSWORD / WATCH_ALERT_TO / WATCH_CONSOLE_URL
The Function's system-assigned identity holds only the Reader role on the VM.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from pathlib import Path

import azure.functions as func
import httpx

from app.ops.alerts import IncidentBook
from app.ops.mailer import Mailer, MailError, format_notice
from app.ops.objectstore import open_store
from app.ops.verify import verify_offbox
from app.ops.watcher import StateBlob, parse_power, watch_once

app = func.FunctionApp()


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name, default) or default


def arm_token() -> str:
    r = httpx.get(os.environ["IDENTITY_ENDPOINT"], params={"resource": "https://management.azure.com/",
                                                           "api-version": "2019-08-01"},
                  headers={"X-IDENTITY-HEADER": os.environ["IDENTITY_HEADER"]}, timeout=10)
    r.raise_for_status()
    return r.json()["access_token"]


def power() -> tuple[str, float | None]:
    r = httpx.get(f"https://management.azure.com{os.environ['WATCH_VM_ID']}/instanceView",
                  params={"api-version": "2024-07-01"}, headers={"Authorization": f"Bearer {arm_token()}"},
                  timeout=15)
    r.raise_for_status()
    return parse_power(r.json())


def health() -> bool:
    try:
        return httpx.get(os.environ["WATCH_HEALTH_URL"], timeout=10).status_code == 200
    except httpx.HTTPError:
        return False


def verifier(state: dict):
    """Verify the off-box copy; epochs that verified once and are closed are immutable and not re-read."""
    store = open_store(os.environ["WATCH_AUDIT_READ_URL"])
    api, key = _env("WATCH_API_URL"), _env("WATCH_API_KEY")
    verified = set(state.get("verified_epochs", []))

    def live(at: str | None) -> dict:
        try:
            r = httpx.get(f"{api.rstrip('/')}/audit/heads", params={"at": at} if at else None,
                          headers={"Authorization": f"Bearer {key}"}, timeout=20)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"live heads: {type(exc).__name__}") from None
        if r.status_code != 200:
            raise RuntimeError(f"live heads: HTTP {r.status_code}")
        return r.json()

    def run():
        result = verify_offbox(store, live_heads=live if api and key else None, skip_epochs=verified)
        if result.ok and result.live_epoch:
            state["verified_epochs"] = sorted(verified | {e for e in result.epochs if e != result.live_epoch})
        return result

    return run


@app.timer_trigger(schedule="0 */5 * * * *", arg_name="timer", run_on_startup=False, use_monitor=False)
def watch(timer: func.TimerRequest) -> None:
    now = time.time()
    blob = StateBlob(os.environ["WATCH_STATE_URL"])
    state = blob.load()
    with tempfile.TemporaryDirectory() as tmp:
        book_path = Path(tmp) / "book.json"
        book_path.write_text(json.dumps(state.get("book", {})))
        book = IncidentBook(book_path)
        failures = state.setdefault("failures", {})
        try:
            notices = watch_once(now, power, health, verifier(state), book, failures)
            mailer = Mailer(_env("WATCH_SMTP_HOST", "smtp.gmail.com"), int(_env("WATCH_SMTP_PORT", "587")),
                            os.environ["WATCH_SMTP_USER"], os.environ["WATCH_SMTP_PASSWORD"],
                            os.environ["WATCH_ALERT_TO"])
            for notice in notices:
                subject, body = format_notice(notice, _env("WATCH_CONSOLE_URL"))
                try:
                    mailer.send(subject, body)
                except MailError as exc:
                    logging.warning("alert e-mail failed, retried next run: %s", exc)
                    continue
                book.mark_sent(notice, now)
        finally:
            # Always persist: a lost health counter would mean an outage is never reported.
            state.update(book=book.state, at=now)
            blob.save(state)
