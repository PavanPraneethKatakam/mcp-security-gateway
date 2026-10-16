"""SQL access analysis by compilation.

To learn which tables, columns and operations a statement touches, the gateway does not parse SQL
itself: it compiles the statement with ``EXPLAIN`` against a schema-only, in-memory copy of the tool
database and records SQLite's authorizer callbacks. The engine that will run the statement is the one
that reads it, so the gateway and the database cannot disagree about what it means (no parser
differential). ``EXPLAIN`` compiles without executing, and the catalog holds no data.
Design: docs/superpowers/specs/2026-10-15-argument-policy-design.md §5.2
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

_OPERATIONS = {sqlite3.SQLITE_INSERT: "insert", sqlite3.SQLITE_UPDATE: "update", sqlite3.SQLITE_DELETE: "delete"}
# Everything else (ATTACH, DETACH, PRAGMA, CREATE_*, DROP_*, ALTER_TABLE, ANALYZE, REINDEX, TRANSACTION,
# SAVEPOINT, ...) is refused: argument rules only ever allow reading and writing rows.
_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                    sqlite3.SQLITE_RECURSIVE, *_OPERATIONS}
_INTERNAL_TABLES = ("sqlite_master", "sqlite_schema", "sqlite_sequence")


class SqlAnalysisError(ValueError):
    """The statement is not a single statement the catalog can compile, or it is not row access."""


@dataclass(frozen=True)
class SqlAccess:
    reads: frozenset[tuple[str, str]]
    writes: frozenset[tuple[str, str]]
    updated_columns: frozenset[tuple[str, str]]

    @property
    def tables(self) -> frozenset[str]:
        return frozenset({t for t, _ in self.reads} | {t for _, t in self.writes})


class SchemaCatalog:
    def __init__(self, ddl: str) -> None:
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.executescript(ddl)
        self._lock = threading.Lock()
        names = [r[0] for r in self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        self._columns = {n: [r[1] for r in self._conn.execute(f'PRAGMA table_info("{n}")')] for n in names}

    @classmethod
    def from_file(cls, path: Path) -> "SchemaCatalog":
        return cls(Path(path).read_text(encoding="utf-8"))

    def tables(self) -> list[str]:
        return [*self._columns, *_INTERNAL_TABLES]

    def columns(self, table: str) -> list[str]:
        return list(self._columns.get(table, []))

    def analyze(self, sql: str) -> SqlAccess:
        if not isinstance(sql, str) or not sql.strip():
            raise SqlAnalysisError("SQL statement missing or empty")
        body = sql.strip()
        if body.endswith(";"):
            body = body[:-1].rstrip()
        if body.split(None, 1)[0].lower() == "explain":
            raise SqlAnalysisError("EXPLAIN statements are not allowed")
        actions: list[tuple[int, str | None, str | None]] = []

        def authorizer(action: int, arg1: str | None, arg2: str | None, _db: str | None, _src: str | None) -> int:
            actions.append((action, arg1, arg2))
            return sqlite3.SQLITE_OK

        with self._lock:
            self._conn.set_authorizer(authorizer)
            try:
                self._conn.execute("EXPLAIN " + body)
            except sqlite3.ProgrammingError as exc:
                # Bindings are checked after compilation, so the authorizer has already run.
                if "binding" not in str(exc):
                    raise SqlAnalysisError(f"not a single SQL statement ({exc})") from None
            except sqlite3.Error as exc:
                raise SqlAnalysisError(f"statement does not compile against the schema ({exc})") from None
            finally:
                self._conn.set_authorizer(None)

        reads: set[tuple[str, str]] = set()
        writes: set[tuple[str, str]] = set()
        updated: set[tuple[str, str]] = set()
        for action, arg1, arg2 in actions:
            if action not in _ALLOWED_ACTIONS:
                raise SqlAnalysisError(f"statement type is not row access (authorizer action {action})")
            if action == sqlite3.SQLITE_READ:
                reads.add((str(arg1), arg2 or ""))
            elif action in _OPERATIONS:
                writes.add((_OPERATIONS[action], str(arg1)))
                if action == sqlite3.SQLITE_UPDATE:
                    updated.add((str(arg1), str(arg2)))
        # Positive evidence of row access is required: statements such as VACUUM or REINDEX compile without a
        # single authorizer callback, and anything that is not a SELECT/INSERT/UPDATE/DELETE is refused.
        if not any(a in (sqlite3.SQLITE_SELECT, *_OPERATIONS) for a, _, _ in actions):
            raise SqlAnalysisError("statement type is not row access (no SELECT, INSERT, UPDATE or DELETE)")
        return SqlAccess(frozenset(reads), frozenset(writes), frozenset(updated))
