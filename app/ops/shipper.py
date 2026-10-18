"""Audit shipper: copies every audit-store row off the VM and anchors the chain heads.

Runs in the ``ops`` sidecar against the gateway's SQLite file (its own connection, never on the request path).
Rows are shipped in rowid order as JSON lines, per epoch and table:

    audit/<epoch>/EPOCH.json
    audit/<epoch>/<table>/<first rowid:012d>-<last rowid:012d>.jsonl
    anchors/<epoch>/<unix ms:015d>.json          (heads(): rows, last rowid, chain hash per table)

The cursor (last shipped rowid per table) is saved only after a successful upload. A crash between upload and
cursor save re-ships an overlapping batch later; the verifier accepts overlaps whose rows are identical.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from app.gateway.store import TABLES, EventStore
from app.ops.objectstore import ObjectExists, ObjectStore

ANCHOR_EVERY = 300.0


class AuditShipper:
    def __init__(self, db_path: Path, store: ObjectStore, cursor_path: Path, instance: str, batch: int = 500,
                 anchor_every: float = ANCHOR_EVERY) -> None:
        self.db = EventStore(Path(db_path))
        self.store, self.cursor_path, self.instance = store, Path(cursor_path), instance
        self.batch, self.anchor_every = max(1, batch), anchor_every
        self.cursor: dict[str, Any] = self._load()

    # ------------------------------------------------------------------ cursor
    def _load(self) -> dict[str, Any]:
        try:
            data = json.loads(self.cursor_path.read_text())
            if isinstance(data, dict) and isinstance(data.get("tables"), dict):
                return data
        except (OSError, ValueError):
            pass
        return {"epoch": None, "tables": {t: 0 for t in TABLES}, "anchor": None}

    def _save(self) -> None:
        self.cursor_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cursor_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cursor))
        os.replace(tmp, self.cursor_path)

    def _put(self, name: str, data: bytes) -> None:
        try:
            self.store.put(name, data)
        except ObjectExists:
            pass                                          # already shipped (e.g. before a crash)

    def _sync_epoch(self) -> str:
        epoch = self.db.epoch
        if self.cursor.get("epoch") != epoch:
            marker = {"epoch": epoch, "instance": self.instance, "seen_at": time.time()}
            self._put(f"audit/{epoch}/EPOCH.json", json.dumps(marker).encode())
            self.cursor = {"epoch": epoch, "tables": {t: 0 for t in TABLES}, "anchor": None}
            self._save()
        return epoch

    # ------------------------------------------------------------------ shipping
    def ship_once(self) -> int:
        """Ship every row not yet shipped. Returns the number of rows shipped; store errors propagate.

        The epoch check and the row read share one snapshot, so a reset landing mid-run can never file rows of the
        new epoch under the old one; shipping then continues in the new epoch."""
        shipped = 0
        while True:
            epoch = self._sync_epoch()
            moved = False
            for table in TABLES:
                while True:
                    with self.db.read_snapshot():
                        if self.db.epoch != epoch:
                            moved = True
                            break
                        rows = self.db.rows_after(table, int(self.cursor["tables"].get(table, 0)), self.batch)
                    if not rows:
                        break
                    first, last = rows[0]["rowid"], rows[-1]["rowid"]
                    body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
                    self._put(f"audit/{epoch}/{table}/{first:012d}-{last:012d}.jsonl", body)
                    self.cursor["tables"][table] = last
                    self._save()
                    shipped += len(rows)
                if moved:
                    break
            if not moved:
                return shipped

    def backlog_age(self, now: float) -> float:
        """Seconds since the oldest row that has not been shipped (0 when caught up)."""
        same_epoch = self.cursor.get("epoch") == self.db.epoch
        oldest = None
        for table in TABLES:
            after = int(self.cursor["tables"].get(table, 0)) if same_epoch else 0
            rows = self.db.rows_after(table, after, 1)
            if rows:
                oldest = rows[0]["ts"] if oldest is None else min(oldest, rows[0]["ts"])
        return max(0.0, now - oldest) if oldest is not None else 0.0

    # ------------------------------------------------------------------ anchors
    def anchor_once(self, now: float) -> str | None:
        """Write the current chain heads when they changed or ``anchor_every`` seconds passed. The object is filed
        under the epoch read in the same snapshot as the heads."""
        heads = self.db.heads()
        epoch = heads["epoch"]
        if self.cursor.get("epoch") != epoch:
            self._sync_epoch()
        last = self.cursor.get("anchor")
        if last and last.get("heads") == heads and now - last.get("at", 0) < self.anchor_every:
            return None
        name = f"anchors/{epoch}/{int(now * 1000):015d}.json"
        self._put(name, json.dumps({**heads, "instance": self.instance, "at": now}, sort_keys=True).encode())
        self.cursor["anchor"] = {"heads": heads, "at": now}
        self._save()
        return name
