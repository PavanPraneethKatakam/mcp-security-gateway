"""Alert rules evaluated on the VM, and the incident book that turns observations into e-mails.

Rules read the audit store directly (``audit_log`` rows by time) and never copy a row's ``data`` into an alert:
details carry only kinds, principals, ids, counts and client addresses. An incident sends one "started" e-mail,
a "reminder" after 24 h if still active, and one "resolved" e-mail after 10 quiet minutes.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.gateway.store import EventStore

# audit_log kind -> alert key for "any new row" rules
EVENT_RULES = {
    "approval_replay_attempt": "approval_replay",
    "approval_revalidation_failed": "revalidation_failed",
    "self_approval_attempt": "self_approval",
    "config_reload_failed": "config_reload_failed",
}
MAX_DETAIL_ROWS = 10


@dataclass(frozen=True)
class Thresholds:
    auth_burst_count: int = 20
    auth_burst_window: float = 300.0
    backlog_max: float = 900.0
    backup_max_age: float = 86400.0
    backup_running_grace: float = 3600.0
    resolve_after: float = 600.0
    reminder_after: float = 86400.0
    credential_repeat: float = 86400.0
    vm_left_running_after: float = 43200.0
    down_grace: float = 600.0
    down_failures: int = 2

    def reminder_for(self, key: str) -> float:
        return self.vm_left_running_after if key == "vm_left_running" else self.reminder_after


@dataclass(frozen=True)
class Observation:
    key: str
    active: bool
    detail: str
    dedupe: str = ""


@dataclass(frozen=True)
class Notice:
    kind: str            # started | resolved | reminder
    key: str
    detail: str
    dedupe: str = ""


def _rows(conn: sqlite3.Connection, kinds: list[str], after: float, column: str = "ts") -> list[dict[str, Any]]:
    marks = ",".join("?" * len(kinds))
    cur = conn.execute(f"SELECT ts, kind, principal, event_id, approval_id, data FROM audit_log "  # noqa: S608
                       f"WHERE kind IN ({marks}) AND {column} > ? ORDER BY seq", (*kinds, after))
    out = []
    for ts, kind, principal, event_id, approval_id, data in cur:
        try:
            parsed = json.loads(data)
        except ValueError:
            parsed = {}
        out.append({"ts": ts, "kind": kind, "principal": principal, "event_id": event_id,
                    "approval_id": approval_id, "data": parsed if isinstance(parsed, dict) else {}})
    return out


def _describe(rows: list[dict[str, Any]]) -> str:
    lines = [f"{len(rows)} x {rows[0]['kind']}"]
    for r in rows[:MAX_DETAIL_ROWS]:
        lines.append(f"- principal={r['principal'] or '-'} approval={r['approval_id'] or '-'} "
                     f"event={r['event_id'] or '-'}")
    if len(rows) > MAX_DETAIL_ROWS:
        lines.append(f"- ... and {len(rows) - MAX_DETAIL_ROWS} more (see the audit log)")
    return "\n".join(lines)


def _connect(db_path: Path) -> sqlite3.Connection:
    # Read-only intent, but not mode=ro: WAL readers need the -shm file. Autocommit; reads are wrapped in BEGIN.
    return sqlite3.connect(f"file:{db_path}?mode=rw", uri=True, timeout=10.0, isolation_level=None)


def _epoch(conn: sqlite3.Connection) -> str | None:
    try:
        row = conn.execute("SELECT value FROM meta WHERE key='epoch'").fetchone()
    except sqlite3.OperationalError:
        return None
    return row[0] if row else None


def start_cursor(db_path: Path, started_at: float, lookback: float = 600.0) -> dict[str, Any]:
    """Where event rules start on a sidecar with no saved cursor: rows from ``lookback`` seconds before start on
    (the gateway writes e.g. credential_expiring while it starts, before the sidecar is up)."""
    if not Path(db_path).is_file():
        return {"epoch": None, "seq": 0}
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN")
        epoch = _epoch(conn)
        row = conn.execute("SELECT COALESCE(MAX(seq), 0) FROM audit_log WHERE ts < ?",
                           (started_at - lookback,)).fetchone()
        conn.execute("COMMIT")
    finally:
        conn.close()
    return {"epoch": epoch, "seq": int(row[0])}


def observe_vm(db_path: Path, now: float, *, cursor: dict[str, Any], production: bool, backlog_age: float,
               last_backup: float | None, last_backup_error: str | None, running_since: float,
               thresholds: Thresholds) -> list[Observation]:
    """Active observations for every VM-side rule. ``cursor`` ({"epoch", "seq"}) marks the last audit row already
    evaluated by the event rules and is advanced in place; a new epoch (reset) starts again from its first row."""
    t = thresholds
    out: list[Observation] = []
    if not Path(db_path).is_file():
        return out
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN")                     # one consistent snapshot for every query below
        epoch = _epoch(conn)
        if cursor.get("epoch") != epoch:
            cursor.update(epoch=epoch, seq=0)
        burst = _rows(conn, ["auth_failure"], now - t.auth_burst_window)
        if len(burst) >= t.auth_burst_count:
            clients = Counter(str(r["data"].get("client", "?")) for r in burst).most_common(3)
            out.append(Observation("auth_failure_burst", True,
                                   f"{len(burst)} failed authentications in the last {int(t.auth_burst_window // 60)} "
                                   "min; top clients: " + ", ".join(f"{c} ({n})" for c, n in clients)))
        new = _rows(conn, [*EVENT_RULES, "credential_expiring", "admin_reset"], int(cursor.get("seq", 0)), "seq")
        last = conn.execute("SELECT COALESCE(MAX(seq), 0) FROM audit_log").fetchone()[0]
        conn.execute("COMMIT")
    finally:
        conn.close()
    cursor["seq"] = max(int(cursor.get("seq", 0)), int(last))
    for kind, key in EVENT_RULES.items():
        rows = [r for r in new if r["kind"] == kind]
        if rows:
            out.append(Observation(key, True, _describe(rows)))
    for r in (r for r in new if r["kind"] == "credential_expiring"):
        name = str(r["data"].get("key", "?"))
        out.append(Observation("credential_expiring", True,
                               f"API key {name} expires at {r['data'].get('expires_at')}", dedupe=name))
    resets = [r for r in new if r["kind"] == "admin_reset"]
    if production and resets:
        out.append(Observation("audit_reset", True, "audit store reset (new epoch)\n" + _describe(resets)))
    report = EventStore(Path(db_path)).verify_integrity()
    if not report["ok"]:
        bad = {name: tbl["first_bad"] for name, tbl in report["tables"].items() if not tbl["ok"]}
        out.append(Observation("audit_integrity", True, f"local hash chain does not verify; first bad rows: {bad}"))
    if backlog_age > t.backlog_max:
        out.append(Observation("shipping_backlog", True,
                               f"audit rows unshipped for {int(backlog_age // 60)} min (off-box store unreachable?)"))
    if last_backup_error:
        out.append(Observation("backup_failed", True, f"last backup failed: {last_backup_error}"))
    elif now - running_since >= t.backup_running_grace and (last_backup is None
                                                             or now - last_backup > t.backup_max_age):
        out.append(Observation("backup_failed", True, "no successful backup in the last 24 h of running time"))
    return out


class IncidentBook:
    """Persistent incidents keyed by ``key`` (+ ``dedupe``). Notices are returned until ``mark_sent``."""

    def __init__(self, path: Path, thresholds: Thresholds | None = None) -> None:
        self.path, self.t = Path(path), thresholds or Thresholds()
        try:
            self.state: dict[str, Any] = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.state = {}
        self.state.setdefault("incidents", {})
        self.state.setdefault("last_started", {})

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        os.replace(tmp, self.path)

    @staticmethod
    def _id(key: str, dedupe: str) -> str:
        return f"{key}|{dedupe}" if dedupe else key

    def update(self, observations: list[Observation], now: float) -> list[Notice]:
        incidents, last_started = self.state["incidents"], self.state["last_started"]
        for o in (o for o in observations if o.active):
            iid = self._id(o.key, o.dedupe)
            inc = incidents.get(iid)
            if inc is None:
                if o.key == "credential_expiring" and now - last_started.get(iid, -1e18) < self.t.credential_repeat:
                    continue
                incidents[iid] = {"key": o.key, "dedupe": o.dedupe, "detail": o.detail, "started_at": now,
                                  "last_seen": now, "notified": False, "reminded_at": None}
            else:
                inc.update(last_seen=now, detail=o.detail)
        notices: list[Notice] = []
        for iid, inc in list(incidents.items()):
            quiet = now - inc["last_seen"] > self.t.resolve_after
            if not inc["notified"]:
                # Kept until its "started" e-mail goes out, even after the condition cleared (an SMTP outage must
                # not lose a security alert); the resolution follows on the next evaluation.
                detail = inc["detail"] + ("\n\n(already cleared; this alert could not be sent earlier)" if quiet else "")
                notices.append(Notice("started", inc["key"], detail, inc["dedupe"]))
            elif quiet:
                notices.append(Notice("resolved", inc["key"], inc["detail"], inc["dedupe"]))
            elif now - (inc["reminded_at"] or inc["started_at"]) > self.t.reminder_for(inc["key"]):
                notices.append(Notice("reminder", inc["key"], inc["detail"], inc["dedupe"]))
        self._save()
        return notices

    def mark_sent(self, notice: Notice, now: float) -> None:
        iid = self._id(notice.key, notice.dedupe)
        inc = self.state["incidents"].get(iid)
        if inc is None:
            return
        if notice.kind == "started":
            inc["notified"] = True
            self.state["last_started"][iid] = now
        elif notice.kind == "resolved":
            del self.state["incidents"][iid]
        elif notice.kind == "reminder":
            inc["reminded_at"] = now
        self._save()

    def clear(self, key: str) -> None:
        """Treat ``key`` as no longer active right away (resolved at the next ``update`` if announced)."""
        for inc in self.state["incidents"].values():
            if inc["key"] == key:
                inc["last_seen"] = float("-inf")

    def active(self) -> list[str]:
        return sorted(self.state["incidents"])
