"""SQLite-backed audit event store (append-only). Events are stored already redacted."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from app.mcp.schemas import SecurityEvent


class EventStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS events ("
                " event_id TEXT PRIMARY KEY, request_id TEXT, ts REAL, agent_id TEXT, tool TEXT,"
                " decision TEXT, score REAL, body TEXT NOT NULL)"
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts)")
            self._conn.commit()

    def add(self, event: SecurityEvent) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO events VALUES (?,?,?,?,?,?,?,?)",
                (event.event_id, event.request_id, event.timestamp, event.agent_id, event.tool,
                 event.decision.value, event.composite_score, event.model_dump_json()),
            )
            self._conn.commit()

    def get(self, event_id: str) -> SecurityEvent | None:
        with self._lock:
            row = self._conn.execute("SELECT body FROM events WHERE event_id=?", (event_id,)).fetchone()
        return SecurityEvent.model_validate_json(row[0]) if row else None

    def list(self, limit: int = 100, decision: str | None = None, agent_id: str | None = None) -> list[SecurityEvent]:
        sql, args = "SELECT body FROM events WHERE 1=1", []
        if decision:
            sql += " AND decision=?"
            args.append(decision)
        if agent_id:
            sql += " AND agent_id=?"
            args.append(agent_id)
        sql += " ORDER BY ts DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [SecurityEvent.model_validate_json(r[0]) for r in rows]

    def update_body(self, event: SecurityEvent) -> None:
        self.add(event)

    def count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM events")
            self._conn.commit()

    def export_jsonl(self, path: Path) -> int:
        events = self.list(limit=10**9)
        path.write_text("".join(json.dumps(e.model_dump(mode="json")) + "\n" for e in reversed(events)))
        return len(events)
