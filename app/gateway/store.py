"""SQLite-backed audit store. Append-only and hash-chained. Events are stored already redacted.

Three tables:

* ``events``            — one immutable row per gateway decision (INSERT only).
* ``event_annotations`` — append-only facts learned after the decision (e.g. a human approved the
                          call and it executed). Reads merge them into the event, so the API shape is
                          unchanged while the original decision record is never rewritten.
* ``audit_log``         — append-only security log: approval lifecycle, replay attempts,
                          revalidation failures, authentication/authorization failures, rate limits.

SQLite triggers reject UPDATE and DELETE on all three tables, so rows cannot be mutated by accident
(or by code paths that forget the rules). Each table carries a SHA-256 hash chain
(``chain_hash = sha256(prev_chain_hash || row_digest)``); ``verify_integrity`` recomputes it, so
tampering with the file outside the application is detectable. ``clear`` (demo reset) drops and
recreates the tables rather than deleting rows.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from app.mcp.schemas import SecurityEvent

GENESIS = "0" * 64

_TABLES = (
    "CREATE TABLE IF NOT EXISTS events ("
    " event_id TEXT PRIMARY KEY, request_id TEXT, ts REAL, agent_id TEXT, tool TEXT,"
    " decision TEXT, score REAL, body TEXT NOT NULL, chain_hash TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts)",
    "CREATE TABLE IF NOT EXISTS event_annotations ("
    " seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT NOT NULL, ts REAL NOT NULL,"
    " kind TEXT NOT NULL, data TEXT NOT NULL, chain_hash TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS idx_ann_event ON event_annotations(event_id)",
    "CREATE TABLE IF NOT EXISTS audit_log ("
    " seq INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, kind TEXT NOT NULL,"
    " principal TEXT, event_id TEXT, approval_id TEXT, data TEXT NOT NULL, chain_hash TEXT NOT NULL)",
)
_IMMUTABLE = ("events", "event_annotations", "audit_log")


def _digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


class EventStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=10.0,
                                     isolation_level=None)   # explicit transactions only
        self._conn.execute("PRAGMA busy_timeout=10000")
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._lock = threading.Lock()
        with self._lock:
            self._migrate_legacy()
            self._create()

    # ------------------------------------------------------------------ schema
    def _create(self) -> None:
        for stmt in _TABLES:
            self._conn.execute(stmt)
        for table in _IMMUTABLE:
            for op in ("UPDATE", "DELETE"):
                self._conn.execute(
                    f"CREATE TRIGGER IF NOT EXISTS {table}_no_{op.lower()} BEFORE {op} ON {table} "
                    f"BEGIN SELECT RAISE(ABORT, '{table} is append-only'); END")

    def _migrate_legacy(self) -> None:
        """Pre-hardening databases had a mutable ``events`` table without a hash chain."""
        cols = [r[1] for r in self._conn.execute("PRAGMA table_info(events)").fetchall()]
        if cols and "chain_hash" not in cols:
            rows = self._conn.execute("SELECT event_id, request_id, ts, agent_id, tool, decision, score, body "
                                      "FROM events ORDER BY ts").fetchall()
            self._conn.execute("ALTER TABLE events RENAME TO events_legacy")
            for stmt in _TABLES:
                self._conn.execute(stmt)
            prev = GENESIS
            for r in rows:
                prev = _digest(prev, r[0], hashlib.sha256(r[7].encode()).hexdigest())
                self._conn.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?)", (*r, prev))
            self._conn.execute("DROP TABLE events_legacy")

    def _append(self, table: str, sql: str, make_args: Any) -> None:
        """Read the chain head and insert in ONE ``BEGIN IMMEDIATE`` transaction, so concurrent
        writers (threads or other processes sharing the file) cannot fork the hash chain."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(sql, make_args(self._last_chain(table)))
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def _last_chain(self, table: str) -> str:
        order = "rowid"
        row = self._conn.execute(f"SELECT chain_hash FROM {table} ORDER BY {order} DESC LIMIT 1").fetchone()  # noqa: S608
        return row[0] if row else GENESIS

    # ------------------------------------------------------------------ events
    def add(self, event: SecurityEvent) -> None:
        """Insert a new decision record. Re-inserting an existing event_id is an error."""
        body = event.model_dump_json()
        body_hash = hashlib.sha256(body.encode()).hexdigest()
        self._append("events", "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?)", lambda head: (
            event.event_id, event.request_id, event.timestamp, event.agent_id, event.tool,
            event.decision.value, event.composite_score, body, _digest(head, event.event_id, body_hash)))

    def annotate(self, event_id: str, kind: str, data: dict[str, Any]) -> None:
        """Append a post-decision fact to an event (the event row itself is never rewritten).

        Supported keys in ``data``: ``executed`` (bool), ``tool_error`` (str|None), ``reason`` (str).
        """
        payload = json.dumps(data, sort_keys=True, default=str)
        self._append("event_annotations",
                     "INSERT INTO event_annotations(event_id, ts, kind, data, chain_hash) VALUES (?,?,?,?,?)",
                     lambda head: (event_id, time.time(), kind, payload, _digest(head, event_id, kind, payload)))

    def _merge(self, rows: list[tuple[str, str]]) -> list[SecurityEvent]:
        events = [SecurityEvent.model_validate_json(body) for _, body in rows]
        if not events:
            return events
        ids = [e.event_id for e in events]
        anns: dict[str, list[dict[str, Any]]] = {}
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            q = ",".join("?" * len(chunk))
            with self._lock:
                found = self._conn.execute(
                    f"SELECT event_id, data FROM event_annotations WHERE event_id IN ({q}) ORDER BY seq",  # noqa: S608
                    chunk).fetchall()
            for eid, data in found:
                anns.setdefault(eid, []).append(json.loads(data))
        for e in events:
            for a in anns.get(e.event_id, []):
                if "executed" in a:
                    e.executed = bool(a["executed"])
                if "tool_error" in a:
                    e.tool_error = a["tool_error"]
                if a.get("reason"):
                    e.explanation.reasons.append(str(a["reason"]))
        return events

    def get(self, event_id: str) -> SecurityEvent | None:
        with self._lock:
            row = self._conn.execute("SELECT event_id, body FROM events WHERE event_id=?", (event_id,)).fetchone()
        return self._merge([row])[0] if row else None

    def list(self, limit: int = 100, decision: str | None = None, agent_id: str | None = None) -> list[SecurityEvent]:
        sql, args = "SELECT event_id, body FROM events WHERE 1=1", []
        if decision:
            sql += " AND decision=?"
            args.append(decision)
        if agent_id:
            sql += " AND agent_id=?"
            args.append(agent_id)
        sql += " ORDER BY ts DESC, rowid DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return self._merge(rows)

    def count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]

    # --------------------------------------------------------------- audit log
    def audit(self, kind: str, *, principal: str | None = None, event_id: str | None = None,
              approval_id: str | None = None, **data: Any) -> None:
        """Append a security-relevant record. Callers must pass redacted data only."""
        payload = json.dumps(data, sort_keys=True, default=str)
        now = time.time()
        self._append("audit_log",
                     "INSERT INTO audit_log(ts, kind, principal, event_id, approval_id, data, chain_hash) "
                     "VALUES (?,?,?,?,?,?,?)",
                     lambda head: (now, kind, principal, event_id, approval_id, payload,
                                   _digest(head, kind, principal or "", event_id or "", approval_id or "",
                                           payload, repr(now))))

    def audit_log(self, limit: int = 200, kind: str | None = None) -> list[dict[str, Any]]:
        sql, args = "SELECT seq, ts, kind, principal, event_id, approval_id, data FROM audit_log", []
        if kind:
            sql += " WHERE kind=?"
            args.append(kind)
        sql += " ORDER BY seq DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [{"seq": r[0], "ts": r[1], "kind": r[2], "principal": r[3], "event_id": r[4],
                 "approval_id": r[5], "data": json.loads(r[6])} for r in rows]

    def audit_counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute("SELECT kind, COUNT(*) FROM audit_log GROUP BY kind").fetchall()
        return {k: n for k, n in rows}

    # --------------------------------------------------------------- integrity
    def verify_integrity(self) -> dict[str, Any]:
        """Recompute every hash chain. Returns {"ok": bool, "tables": {...}}."""
        report: dict[str, Any] = {}
        with self._lock:
            prev, bad, n = GENESIS, None, 0
            for eid, body, chain in self._conn.execute("SELECT event_id, body, chain_hash FROM events ORDER BY rowid"):
                prev = _digest(prev, eid, hashlib.sha256(body.encode()).hexdigest())
                n += 1
                if prev != chain and bad is None:
                    bad = eid
            report["events"] = {"rows": n, "ok": bad is None, "first_bad": bad}

            prev, bad, n = GENESIS, None, 0
            for seq, eid, kind, data, chain in self._conn.execute(
                    "SELECT seq, event_id, kind, data, chain_hash FROM event_annotations ORDER BY seq"):
                prev = _digest(prev, eid, kind, data)
                n += 1
                if prev != chain and bad is None:
                    bad = seq
            report["event_annotations"] = {"rows": n, "ok": bad is None, "first_bad": bad}

            prev, bad, n = GENESIS, None, 0
            for seq, ts, kind, principal, eid, aid, data, chain in self._conn.execute(
                    "SELECT seq, ts, kind, principal, event_id, approval_id, data, chain_hash "
                    "FROM audit_log ORDER BY seq"):
                prev = _digest(prev, kind, principal or "", eid or "", aid or "", data, repr(ts))
                n += 1
                if prev != chain and bad is None:
                    bad = seq
            report["audit_log"] = {"rows": n, "ok": bad is None, "first_bad": bad}
        return {"ok": all(t["ok"] for t in report.values()), "tables": report}

    # ------------------------------------------------------------------ admin
    def clear(self) -> None:
        """Demo reset: drop and recreate the append-only tables (rows are never deleted in place)."""
        with self._lock:
            for table in _IMMUTABLE:
                self._conn.execute(f"DROP TABLE IF EXISTS {table}")  # noqa: S608 — fixed names
            self._create()

    def export_jsonl(self, path: Path) -> int:
        events = self.list(limit=10**9)
        path.write_text("".join(json.dumps(e.model_dump(mode="json")) + "\n" for e in reversed(events)))
        return len(events)
