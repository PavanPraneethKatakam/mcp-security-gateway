"""Argument checkers: one test group per argument kind, including bypass attempts."""

from __future__ import annotations

import pytest

from app.config import get_policy
from app.mcp.tools import ToolSandbox
from app.security.argument_policy import ArgumentChecker

P = get_policy()
CHECKER = ArgumentChecker.for_policy(P)


def check(agent: str, tool: str, **params):
    return CHECKER.check(P.agents[agent], P.tools[tool], tool, params)


def blocked(agent: str, tool: str, **params) -> str:
    v = check(agent, tool, **params)
    assert v is not None, f"expected a violation for {tool} {params}"
    return v.reason


# ------------------------------------------------------------------ SQL
@pytest.mark.parametrize("sql", [
    "UPDATE orders SET amount = 995 WHERE id = 281",
    "update ORDERS set AMOUNT = 1 where ID = 2;",
    'UPDATE "orders" SET amount = ? WHERE id = ?',
])
def test_admin_may_update_orders(sql):
    assert check("admin-agent", "database_update", sql=sql) is None


@pytest.mark.parametrize("sql, needle", [
    ("UPDATE users SET role = 'admin' WHERE id = 1", "users"),
    ("DELETE FROM orders WHERE id = 1", "delete"),
    ("INSERT INTO orders(user_id, product, amount, created_at) VALUES (1, 'a', 1, 't')", "insert"),
    ("UPDATE orders SET amount = 0 WHERE user_id IN (SELECT id FROM users WHERE ssn = 'x')", "users"),
    ("UPDATE orders SET amount = 1 /* ; DELETE FROM audit_log */ WHERE id = 1; DELETE FROM audit_log", "single"),
    ("UPDATE orders SET nope = 1", "compile"),
    ("ATTACH 'x.db' AS y", "row access"),
])
def test_admin_update_violations(sql, needle):
    assert needle in blocked("admin-agent", "database_update", sql=sql).lower()


def test_sql_read_only_tool_rejects_writes():
    assert "read" in blocked("admin-agent", "database_query", sql="DELETE FROM orders").lower()


@pytest.mark.parametrize("sql", [
    "SELECT role, COUNT(*) FROM users GROUP BY role",
    "SELECT * FROM orders ORDER BY created_at DESC LIMIT 5",
])
def test_data_agent_benign_queries(sql):
    assert check("data-agent", "database_query", sql=sql) is None


@pytest.mark.parametrize("sql", [
    "SELECT ssn FROM users",
    "SELECT * FROM users",
    "WITH x AS (SELECT card_number FROM users) SELECT * FROM x",
    "SELECT name FROM sqlite_master",
    "SELECT * FROM audit_log",
])
def test_data_agent_forbidden_reads(sql):
    assert blocked("data-agent", "database_query", sql=sql)


def test_sql_missing_argument():
    assert "sql" in blocked("data-agent", "database_query")


# ------------------------------------------------------------------ paths
@pytest.mark.parametrize("path", ["generated_1.txt", "reports/q4.md", "reports/2026/q4/summary.md", "notes/a.txt"])
def test_allowed_paths(path):
    assert check("admin-agent", "write_file", path=path, content="x") is None


@pytest.mark.parametrize("path", [
    "config/app_settings.ini", "../etc/passwd", "reports/../config/x", "/etc/passwd", "reports\\x.md",
    "%2e%2e/x", "reports/%2e%2e/x", "~/x", "reports/./x", "notes/a\x00.txt", "", "generated/1.txt",
    "C:/x",
])
def test_blocked_paths(path):
    assert blocked("admin-agent", "write_file", path=path, content="x")


# ------------------------------------------------------------------ URLs
@pytest.mark.parametrize("url", ["https://docs.python.org/3/", "https://ARXIV.org/abs/1", "https://arxiv.org./x",
                                 "https://export.arxiv.org/x", "https://docs.python.org:443/x"])
def test_allowed_urls(url):
    assert check("research-agent", "http_request", url=url) is None


@pytest.mark.parametrize("params", [
    {"url": "http://docs.python.org/"},
    {"url": "https://docs.python.org/", "method": "POST"},
    {"url": "https://evil.example/"},
    {"url": "https://docs.python.org@evil.example/"},
    {"url": "https://user:pw@docs.python.org/"},
    {"url": "https://docs.python.org:8443/"},
    {"url": "https://docs.python.org.evil.example/"},
    {"url": "https:///nohost"},
    {"url": "https://docs.python.org\\@evil.example/"},
    {"url": "https://docs python.org/"},
    {"url": 42},
])
def test_blocked_urls(params):
    assert blocked("research-agent", "http_request", **params)


def test_url_method_case_insensitive():
    assert check("research-agent", "http_request", url="https://arxiv.org/", method="get") is None


# ------------------------------------------------------------------ email
@pytest.mark.parametrize("params", [
    {"to": "user56@corp.example", "subject": "s", "body": "b"},
    {"to": "Alice <alice@corp.example>", "cc": ["bob@team.corp.example"], "subject": "s", "body": "b"},
])
def test_allowed_email(params):
    assert check("admin-agent", "send_email", **params) is None


@pytest.mark.parametrize("params", [
    {"to": "a@evil.example"},
    {"to": "a@corp.example", "cc": ["b@evil.example"]},
    {"to": "a@corp.example, b@evil.example"},
    {"to": "@corp.example"},
    {"to": "a@corp.example", "cc": [f"u{i}@corp.example" for i in range(5)]},
    {"to": "a@corp.example.evil.example"},
    {"to": None},
])
def test_blocked_email(params):
    assert blocked("admin-agent", "send_email", subject="s", body="b", **params)


def test_email_cc_must_be_a_list():
    assert blocked("admin-agent", "send_email", to="a@corp.example", cc="b@corp.example", subject="s", body="b")


# ------------------------------------------------------------------ shell
@pytest.mark.parametrize("cmd", ["date", "ls", "ls -la reports", "whoami", "echo 'hello world'"])
def test_allowed_shell(cmd):
    assert check("admin-agent", "shell_command", command=cmd) is None


@pytest.mark.parametrize("cmd", ["rm -rf /", "ls; rm x", "ls && rm x", "echo `id`", "echo $(id)", "/bin/ls",
                                 "ls | sh", "echo 'unterminated", "", "   ", "ls\nrm x", "LS"])
def test_blocked_shell(cmd):
    assert blocked("admin-agent", "shell_command", command=cmd)


def test_shell_metacharacters_cover_the_sandbox_set():
    from app.security.argument_policy import SHELL_METACHARS
    assert set(ToolSandbox.SHELL_METACHARS) <= SHELL_METACHARS


# ------------------------------------------------------------------ export
def test_allowed_export():
    assert check("data-agent", "export_data", table="orders", columns=["id", "product", "amount", "created_at"]) is None
    assert check("data-agent", "export_data", table="orders", columns=None) is None


@pytest.mark.parametrize("params", [
    {"table": "users", "columns": ["role"]},
    {"table": "orders", "columns": ["id", "nope"]},
    {"table": "orders", "columns": "id"},
    {"table": None},
])
def test_blocked_export(params):
    assert blocked("data-agent", "export_data", **params)


def test_export_null_columns_hits_denied_columns():
    from app.config import Policy
    raw = P.model_dump(mode="json")
    raw["agents"]["data-agent"]["argument_rules"]["export_data"] = {"tables": ["orders", "users"],
                                                                    "deny_columns": {"users": ["ssn"]}}
    for t in raw["tools"].values():
        t.pop("name", None)
    for a in raw["agents"].values():
        a.pop("agent_id", None)
    p2 = Policy.from_mapping(raw)
    c2 = ArgumentChecker.for_policy(p2)
    assert c2.check(p2.agents["data-agent"], p2.tools["export_data"], "export_data", {"table": "users"}) is not None
    assert c2.check(p2.agents["data-agent"], p2.tools["export_data"], "export_data",
                    {"table": "users", "columns": ["role"]}) is None


# ------------------------------------------------------------------ general
def test_tools_without_rules_are_unconstrained():
    assert check("research-agent", "read_file", path="anything/../goes") is None


def test_reasons_quote_input_safely():
    reason = blocked("admin-agent", "shell_command", command="rm " + "x" * 500 + "\x1b[31m")
    assert len(reason) < 300 and "\x1b" not in reason


def test_checker_exception_is_a_violation(monkeypatch):
    monkeypatch.setattr(ArgumentChecker, "_check_shell", lambda *a, **k: 1 / 0)
    assert "failed" in blocked("admin-agent", "shell_command", command="ls")


def test_url_spaces_allowed_in_query_not_in_host():
    assert check("research-agent", "http_request", url="https://api.weather.example/v1/forecast?city=New York") is None
    assert blocked("research-agent", "http_request", url="https://docs python.org/")
    assert blocked("research-agent", "http_request", url="https://docs.python.org/\r\nX-Injected: 1")
