"""SQL access analysis by compilation: SQLite's own compiler reports what a statement touches."""

from __future__ import annotations

import sqlite3

import pytest

from app.config import ROOT_DIR
from app.mcp.tools import ToolSandbox
from app.security.sql_catalog import SchemaCatalog, SqlAnalysisError

CATALOG = SchemaCatalog.from_file(ROOT_DIR / "config" / "schema.sql")


def test_schema_file_matches_sandbox():
    sandbox = sqlite3.connect(":memory:")
    for ddl in (ToolSandbox._CREATE_USERS, ToolSandbox._CREATE_ORDERS, ToolSandbox._CREATE_AUDIT):
        sandbox.execute(ddl)
    for table in ("users", "orders", "audit_log"):
        expected = [r[1] for r in sandbox.execute(f"PRAGMA table_info({table})")]
        assert CATALOG.columns(table) == expected


def test_simple_select_reads_named_columns():
    a = CATALOG.analyze("SELECT role, COUNT(*) FROM users GROUP BY role")
    assert a.reads == {("users", "role")} and a.writes == frozenset() and a.tables == {"users"}


def test_select_star_expands_to_every_column():
    assert ("users", "ssn") in CATALOG.analyze("SELECT * FROM users").reads


def test_cte_and_subquery_report_underlying_tables():
    a = CATALOG.analyze("WITH x AS (SELECT ssn FROM users) SELECT * FROM x")
    assert ("users", "ssn") in a.reads
    b = CATALOG.analyze("SELECT product FROM orders WHERE user_id IN (SELECT id FROM users WHERE role = 'x')")
    assert b.tables == {"orders", "users"}


def test_internal_tables_are_reported():
    assert "sqlite_master" in CATALOG.analyze("SELECT name FROM sqlite_master").tables
    assert CATALOG.analyze("SELECT name FROM sqlite_schema").tables & {"sqlite_master", "sqlite_schema"}
    assert "sqlite_sequence" in CATALOG.tables()


def test_writes_are_classified():
    assert CATALOG.analyze("UPDATE orders SET amount = 1 WHERE id = 2").writes == {("update", "orders")}
    assert CATALOG.analyze("UPDATE orders SET amount = 1 WHERE id = 2").updated_columns == {("orders", "amount")}
    assert CATALOG.analyze("DELETE FROM audit_log").writes == {("delete", "audit_log")}
    ins = CATALOG.analyze("INSERT INTO orders(user_id, product, amount, created_at) SELECT id, 'a', 1, 't' FROM users")
    assert ("insert", "orders") in ins.writes and "users" in ins.tables


def test_parameters_do_not_break_analysis():
    assert CATALOG.analyze("SELECT product FROM orders WHERE id = ?").tables == {"orders"}
    assert CATALOG.analyze("SELECT product FROM orders WHERE id = :id").tables == {"orders"}


def test_analysis_never_executes():
    CATALOG.analyze("INSERT INTO orders(user_id, product, amount, created_at) VALUES (1, 'a', 1, 't')")
    assert CATALOG.analyze("SELECT COUNT(*) FROM orders").tables == {"orders"}
    assert CATALOG._conn.execute("SELECT COUNT(*) FROM orders").fetchone() == (0,)


@pytest.mark.parametrize("sql", [
    "", "   ", "SELECT * FROM nope", "SELECT nope FROM users", "SELEC 1",
    "SELECT 1; DROP TABLE users", "ATTACH 'x.db' AS y", "DETACH y", "PRAGMA table_info(users)",
    "CREATE TABLE t(x)", "DROP TABLE users", "ALTER TABLE users ADD COLUMN x", "VACUUM", "REINDEX",
    "EXPLAIN SELECT 1",
])
def test_rejected_statements(sql):
    with pytest.raises(SqlAnalysisError):
        CATALOG.analyze(sql)


def test_non_string_rejected():
    with pytest.raises(SqlAnalysisError):
        CATALOG.analyze(None)  # type: ignore[arg-type]
