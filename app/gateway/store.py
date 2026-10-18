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
from collections.abc import Iterator
from contextlib import contextmanager
import uuid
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
TABLES = _IMMUTABLE
_META = "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"


def _digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def chain_step(table: str, prev: str, row: dict[str, Any]) -> str:
    """Next chain hash for ``row`` (a dict of the table's columns) after ``prev``. The single definition used by
    ``verify_integrity`` and by off-box verification of shipped rows."""
    if table == "events":
        return _digest(prev, row["event_id"], hashlib.sha256(row["body"].encode()).hexdigest())
    if table == "event_annotations":
        return _digest(prev, row["event_id"], row["kind"], row["data"])
    if table == "audit_log":
        return _digest(prev, row["kind"], row["principal"] or "", row["event_id"] or "", row["approval_id"] or "",
                       row["data"], repr(row["ts"]))
    raise ValueError(f"unknown audit table {table!r}")


class EventStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.path = db_path
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=10.0,
                                     isolation_level=None)   # explicit transactions only
        self._conn.execute("PRAGMA busy_timeout=10000")
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._lock = threading.RLock()        # re-entrant: read_snapshot() wraps the other readers
        with self._lock:
            self._migrate_legacy()
            self._create()

    # ------------------------------------------------------------------ schema
    def _create(self) -> None:
        for stmt in _TABLES:
            self._conn.execute(stmt)
        # Mutable metadata: the epoch identifies one continuous history; a demo reset starts a new one.
        self._conn.execute(_META)
        for key, value in (("epoch", uuid.uuid4().hex), ("epoch_started_at", repr(time.time()))):
            self._conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)", (key, value))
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
            for table in TABLES:
                prev, bad, n = GENESIS, None, 0
                for row in self._iter_rows(table, 0):
                    prev = chain_step(table, prev, row)
                    n += 1
                    if prev != row["chain_hash"] and bad is None:
                        bad = row["event_id"] if table == "events" else row["seq"]
                report[table] = {"rows": n, "ok": bad is None, "first_bad": bad}
        return {"ok": all(t["ok"] for t in report.values()), "tables": report}

    # ------------------------------------------------------------------ export / heads
    def _iter_rows(self, table: str, rowid: int, limit: int = -1) -> Any:
        if table not in TABLES:
            raise ValueError(f"unknown audit table {table!r}")
        cur = self._conn.execute(f"SELECT rowid AS _rowid_, * FROM {table} WHERE rowid > ? "  # noqa: S608
                                 "ORDER BY rowid LIMIT ?", (rowid, limit))
        names = ["rowid" if d[0] == "_rowid_" else d[0] for d in cur.description]
        for values in cur:
            yield dict(zip(names, values, strict=True))

    def rows_after(self, table: str, rowid: int, limit: int) -> list[dict[str, Any]]:
        """Rows with rowid > ``rowid`` in rowid order, all columns plus ``rowid`` (stored, redacted form)."""
        with self._lock:
            return list(self._iter_rows(table, rowid, limit))

    @contextmanager
    def read_snapshot(self) -> Iterator[None]:
        """One read transaction: every read inside sees the same database state, even while another process (the
        gateway, for the ops sidecar) appends or resets."""
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                yield
            finally:
                self._conn.execute("COMMIT")

    @property
    def epoch(self) -> str:
        with self._lock:
            return self._conn.execute("SELECT value FROM meta WHERE key='epoch'").fetchone()[0]

    def heads(self) -> dict[str, Any]:
        """Chain head of every table: row count, last rowid, last chain hash (GENESIS when empty)."""
        with self.read_snapshot():
            epoch = self._conn.execute("SELECT value FROM meta WHERE key='epoch'").fetchone()[0]
            tables = {}
            for table in TABLES:
                n, last = self._conn.execute(f"SELECT COUNT(*), COALESCE(MAX(rowid), 0) FROM {table}").fetchone()  # noqa: S608
                tables[table] = {"rows": n, "last_rowid": last, "chain_hash": self._last_chain(table)}
        return {"epoch": epoch, "tables": tables}

    def chain_at(self, table: str, rows: int) -> str | None:
        """Chain hash after the first ``rows`` rows (GENESIS for 0); None if the table has fewer rows."""
        if table not in TABLES:
            raise ValueError(f"unknown audit table {table!r}")
        if rows <= 0:
            return GENESIS
        with self._lock:
            row = self._conn.execute(f"SELECT chain_hash FROM {table} ORDER BY rowid LIMIT 1 OFFSET ?",  # noqa: S608
                                     (rows - 1,)).fetchone()
        return row[0] if row else None

    # ------------------------------------------------------------------ admin
    def clear(self) -> None:
        """Demo reset: drop and recreate the append-only tables (rows are never deleted in place)."""
        with self._lock:
            for table in _IMMUTABLE:
                self._conn.execute(f"DROP TABLE IF EXISTS {table}")  # noqa: S608 — fixed names
            self._create()
            for key, value in (("epoch", uuid.uuid4().hex), ("epoch_started_at", repr(time.time()))):
                self._conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))

    def export_jsonl(self, path: Path) -> int:
        events = self.list(limit=10**9)
        path.write_text("".join(json.dumps(e.model_dump(mode="json")) + "\n" for e in reversed(events)))
        return len(events)
