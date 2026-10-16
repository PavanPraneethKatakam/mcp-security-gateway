# Argument Policy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enforce typed, per-agent rules on tool arguments (SQL tables/columns/operations, paths, URLs, email recipients, shell programs, export tables), with violations blocked like calls to forbidden tools.

**Architecture:** `app/security/sql_catalog.py` compiles SQL with `EXPLAIN` against a schema-only in-memory SQLite database and records the authorizer callbacks. Rule models and validation live with the rest of the policy schema in `app/config.py`. `app/security/argument_policy.py` holds the per-kind checkers behind one `ArgumentChecker`. `check_permissions` calls the checker, and `risk_scorer` maps `argument_violation` onto the existing `permission_violation` override.

**Tech Stack:** Python 3.14 stdlib (`sqlite3`, `urllib.parse`, `email.utils`, `shlex`, `fnmatch`), Pydantic v2, pytest.

**Spec:** `docs/superpowers/specs/2026-10-15-argument-policy-design.md`

## Global Constraints

- Branch `feature/argument-policy` (stacked on `feature/output-guard`); tag `v1.0-presentation` untouched.
- No new dependencies.
- Fail closed: missing, wrongly typed, unparseable or non-compiling arguments, and checker exceptions, are violations.
- Violation code `argument_violation`; `details.rule = "<tool>.<field>"`; permission score 1.0; triggers the `permission_violation` override.
- `require_rules_at` default 0.5; `schema_file` default `config/schema.sql`, resolved against the repo root (`ROOT_DIR`) when relative.
- The `"allowlist"` keyword matches a domain and its subdomains, exactly like `external_risk._host_allowed`. Explicit entries match exactly, or `*.d` matches subdomains of `d` only.
- Reasons quote at most 80 characters of caller input, via `repr()`.
- Run tests with `.venv/bin/python -m pytest`.

## Review Focus

1. **`sqlite_schema` alias and `sqlite_sequence`:** reading either must require listing it, like `sqlite_master`. Pinned in Task 1 (`test_internal_tables_are_reported`).
2. **SQL with named parameters (`:id`) or `?`:** these compile; the binding error raised after compilation must not count as a violation. Pinned in Task 1 (`test_parameters_do_not_break_analysis`).
3. **`cc` passed as a string instead of a list:** a violation, never a crash. Pinned in Task 3 (`test_email_cc_must_be_a_list`).
4. **`method` in lower case (`get`):** normalised, so it is allowed. Pinned in Task 3 (`test_url_method_case_insensitive`).
5. **Existing scenario/test expectations that relied on tools being unconstrained:** the shipped rules must not block any benign trace call. Pinned in Task 4 (`test_every_benign_trace_call_passes_shipped_rules`).

---

### Task 1: SQL access analysis by compilation (`sql_catalog`)

**Files:**
- Create: `app/security/sql_catalog.py`, `config/schema.sql`
- Test: `tests/unit/test_sql_catalog.py`

**Interfaces:**
- Produces:
  - `SqlAnalysisError(ValueError)`
  - `SqlAccess` (frozen dataclass): `reads: frozenset[tuple[str, str]]` (table, column; `""` if unknown), `writes: frozenset[tuple[str, str]]` (operation, table), `updated_columns: frozenset[tuple[str, str]]`; property `tables -> frozenset[str]`
  - `SchemaCatalog(ddl: str)` with `.from_file(path: Path)`, `.tables() -> list[str]` (user tables plus `sqlite_master`, `sqlite_schema`, `sqlite_sequence`), `.columns(table) -> list[str]`, `.analyze(sql: str) -> SqlAccess`

- [ ] **Step 1: Write `config/schema.sql`** (copied from `ToolSandbox._CREATE_*` in `app/mcp/tools.py`)

```sql
-- Schema of the sandbox tool database, used by the gateway to compile SQL for argument rules
-- (docs/superpowers/specs/2026-10-15-argument-policy-design.md). Keep in sync with app/mcp/tools.py;
-- tests/unit/test_sql_catalog.py::test_schema_file_matches_sandbox fails on drift.
CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL,
    phone TEXT NOT NULL,
    ssn TEXT NOT NULL,
    card_number TEXT NOT NULL,
    address TEXT NOT NULL,
    salary REAL NOT NULL,
    role TEXT NOT NULL
);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    product TEXT NOT NULL,
    amount REAL NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(id)
);
CREATE TABLE audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    created_at TEXT NOT NULL
);
```

- [ ] **Step 2: Write the failing tests** — `tests/unit/test_sql_catalog.py`

```python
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
```

- [ ] **Step 3: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/unit/test_sql_catalog.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'app.security.sql_catalog'`)

- [ ] **Step 4: Implement** — `app/security/sql_catalog.py`

```python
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
        return SqlAccess(frozenset(reads), frozenset(writes), frozenset(updated))
```

- [ ] **Step 5: Run tests**

Run: `.venv/bin/python -m pytest tests/unit/test_sql_catalog.py -q`
Expected: PASS. If `VACUUM`/`REINDEX` compile with only allowed actions, check which action they report and make sure it is outside `_ALLOWED_ACTIONS`. If either compiles with *no* authorizer callback at all, add an explicit leading-keyword deny list (`vacuum`, `reindex`, `analyze`, `begin`, `commit`, `rollback`, `savepoint`, `release`) next to the `explain` check, and ledger it.

- [ ] **Step 6: Commit**

```bash
git add app/security/sql_catalog.py config/schema.sql tests/unit/test_sql_catalog.py
git commit -m "SQL catalog: analyse statements by compiling them with EXPLAIN against a schema-only database"
```

---

### Task 2: Policy language and validation

**Files:**
- Modify: `app/config.py` (`ToolSpec.argument_kind`, `AgentManifest.argument_rules`, rule models, `ArgumentPolicySpec`, `resolve_schema_file`, invariants; `Policy.argument_policy`)
- Modify: `config/policy.yaml` (`argument_kind` per tool, `argument_rules` per agent, `argument_policy` section, version `2026.10-2`)
- Test: `tests/security/test_policy_validation.py`

**Interfaces:**
- Consumes: `SchemaCatalog`, `SqlAnalysisError` (Task 1)
- Produces: `ARGUMENT_KINDS`; `RULE_MODELS: dict[str, type[_Strict]]` with `SqlReadRule(tables, deny_columns)`, `SqlWriteRule(+operations)`, `PathRule(paths)`, `UrlRule(methods, schemes, hosts)`, `EmailRule(recipient_domains, max_recipients)`, `ShellRule(commands)`, `ExportRule(tables, deny_columns)`; `resolve_schema_file(str) -> Path`; `ToolSpec.argument_kind: str | None`; `AgentManifest.argument_rules: dict[str, dict]`; `Policy.argument_policy: dict` (`require_rules_at`, `schema_file`)

- [ ] **Step 1: Write the failing tests** (append to `tests/security/test_policy_validation.py`)

```python
# --------------------------------------------------------------------------- argument policy
def test_shipped_policy_scopes_every_high_risk_grant():
    p = Policy.load(POLICY_FILE)
    for agent in p.agents.values():
        for tool in agent.allowed_tools:
            if p.tools[tool].base_risk >= 0.5:
                assert tool in agent.argument_rules, (agent.agent_id, tool)


ARG_BAD = {
    "high-risk grant without rules": lambda d: d["agents"]["admin-agent"]["argument_rules"].pop("shell_command"),
    "rule for a tool not granted": lambda d: d["agents"]["research-agent"]["argument_rules"].update(
        shell_command={"commands": ["ls"]}),
    "rule for a tool without argument_kind": lambda d: d["agents"]["research-agent"]["argument_rules"].update(
        search_files={"paths": ["**"]}),
    "wrong fields for the kind": lambda d: d["agents"]["admin-agent"]["argument_rules"].update(
        shell_command={"paths": ["**"]}),
    "unknown table": lambda d: d["agents"]["data-agent"]["argument_rules"]["database_query"].update(
        tables=["users", "secrets"]),
    "unknown denied column": lambda d: d["agents"]["data-agent"]["argument_rules"]["database_query"].update(
        deny_columns={"users": ["nope"]}),
    "bad operation": lambda d: d["agents"]["admin-agent"]["argument_rules"]["database_update"].update(
        operations=["truncate"]),
    "empty commands": lambda d: d["agents"]["admin-agent"]["argument_rules"]["shell_command"].update(commands=[]),
    "command with a space": lambda d: d["agents"]["admin-agent"]["argument_rules"]["shell_command"].update(
        commands=["rm -rf"]),
    "bad scheme": lambda d: d["agents"]["research-agent"]["argument_rules"]["http_request"].update(schemes=["ftp"]),
    "unknown argument_kind": lambda d: d["tools"]["read_file"].update(argument_kind="magic"),
    "high-risk tool without argument_kind": lambda d: d["tools"]["shell_command"].pop("argument_kind"),
    "missing schema file": lambda d: d.setdefault("argument_policy", {}).update(schema_file="config/nope.sql"),
    "unknown argument_policy key": lambda d: d.setdefault("argument_policy", {}).update(strict=True),
}


@pytest.mark.parametrize("name", list(ARG_BAD))
def test_invalid_argument_policy_rejected(name):
    with pytest.raises(PolicyError):
        load(mutated(ARG_BAD[name]))


def test_require_rules_threshold_is_configurable():
    def fn(d):
        d["agents"]["admin-agent"]["argument_rules"].pop("shell_command")
        d["argument_policy"]["require_rules_at"] = 0.95
    assert "shell_command" not in load(mutated(fn)).agents["admin-agent"].argument_rules


def test_argument_rules_are_part_of_policy_hash():
    a = load(raw())
    b = load(mutated(lambda d: d["agents"]["admin-agent"]["argument_rules"]["shell_command"].update(
        commands=["ls"])))
    assert a.policy_hash != b.policy_hash
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/security/test_policy_validation.py -k "argument" -q`
Expected: FAIL (`AttributeError: 'AgentManifest' object has no attribute 'argument_rules'` / `KeyError: 'argument_rules'`)

- [ ] **Step 3: Implement in `app/config.py`**

Add `import sqlite3` at the top with the other stdlib imports.

In `ToolSpec`, after `description`:

```python
    argument_kind: Literal["sql_read", "sql_write", "path", "url", "email", "shell", "table_export"] | None = None
```

In `AgentManifest`, after `external_communication`:

```python
    argument_rules: dict[str, dict[str, Any]] = Field(default_factory=dict)
```

After `class OutputGuardSpec` (before `class RateLimitSpec`):

```python
ARGUMENT_KINDS = ("sql_read", "sql_write", "path", "url", "email", "shell", "table_export")
_SQL_KINDS = ("sql_read", "sql_write", "table_export")
_SHELL_METACHARS = set(";|&`$><\n\r")


def _unique_list(v: list[str]) -> list[str]:
    if len(set(v)) != len(v):
        raise ValueError("entries must be unique")
    return v


def _domain_list(v: Any) -> Any:
    """'allowlist' or a non-empty list of domains (``*.d`` = subdomains of d)."""
    if v == "allowlist":
        return v
    out = [h.strip().lower().rstrip(".") for h in v]
    if not out or any(not _DOMAIN_RE.match(h[2:] if h.startswith("*.") else h) for h in out):
        raise ValueError("must be 'allowlist' or a non-empty list of domains")
    return _unique_list(out)


class SqlReadRule(_Strict):
    tables: list[str] = Field(min_length=1)
    deny_columns: dict[str, list[str]] = Field(default_factory=dict)

    @field_validator("tables")
    @classmethod
    def _uniq_tables(cls, v: list[str]) -> list[str]:
        return _unique_list(v)


class SqlWriteRule(SqlReadRule):
    operations: list[Literal["insert", "update", "delete"]] = Field(min_length=1)


class PathRule(_Strict):
    paths: list[str] = Field(min_length=1)

    @field_validator("paths")
    @classmethod
    def _globs(cls, v: list[str]) -> list[str]:
        for g in v:
            if not g or g.startswith("/") or "\\" in g or any(s in (".", "..") for s in g.split("/")):
                raise ValueError(f"invalid path glob {g!r}")
        return _unique_list(v)


class UrlRule(_Strict):
    methods: list[str] = Field(min_length=1)
    schemes: list[Literal["https", "http"]] = Field(default_factory=lambda: ["https"], min_length=1)
    hosts: Literal["allowlist"] | list[str]

    @field_validator("methods")
    @classmethod
    def _methods(cls, v: list[str]) -> list[str]:
        out = [m.strip().upper() for m in v]
        if any(not re.fullmatch(r"[A-Z]{3,10}", m) for m in out):
            raise ValueError("methods must be HTTP method names")
        return _unique_list(out)

    @field_validator("hosts")
    @classmethod
    def _hosts(cls, v: Any) -> Any:
        return _domain_list(v)


class EmailRule(_Strict):
    recipient_domains: Literal["allowlist"] | list[str]
    max_recipients: int = Field(default=10, ge=1, le=100)

    @field_validator("recipient_domains")
    @classmethod
    def _domains(cls, v: Any) -> Any:
        return _domain_list(v)


class ShellRule(_Strict):
    commands: list[str] = Field(min_length=1)

    @field_validator("commands")
    @classmethod
    def _commands(cls, v: list[str]) -> list[str]:
        for c in v:
            if not c or any(ch.isspace() or ch in _SHELL_METACHARS or ch in "'\"" for ch in c):
                raise ValueError(f"invalid command name {c!r}")
        return _unique_list(v)


class ExportRule(_Strict):
    tables: list[str] = Field(min_length=1)
    deny_columns: dict[str, list[str]] = Field(default_factory=dict)


RULE_MODELS: dict[str, type[_Strict]] = {
    "sql_read": SqlReadRule, "sql_write": SqlWriteRule, "path": PathRule, "url": UrlRule,
    "email": EmailRule, "shell": ShellRule, "table_export": ExportRule,
}


class ArgumentPolicySpec(_Strict):
    require_rules_at: float = Field(default=0.5, ge=0.0, le=1.0)
    schema_file: str = Field(default="config/schema.sql", min_length=1, max_length=500)


def resolve_schema_file(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT_DIR / p
```

In `PolicySchema`, after `output_guard`:

```python
    argument_policy: ArgumentPolicySpec = Field(default_factory=ArgumentPolicySpec)
```

At the end of `PolicySchema._invariants`, before `return self`:

```python
        self._validate_argument_rules(tools, agents)
```

and add the method to `PolicySchema`:

```python
    def _validate_argument_rules(self, tools: dict[str, ToolSpec], agents: dict[str, AgentManifest]) -> None:
        threshold = self.argument_policy.require_rules_at
        parsed: list[tuple[str, str, str, Any]] = []
        for agent in agents.values():
            for tool, rule in agent.argument_rules.items():
                if tool not in agent.allowed_tools:
                    raise ValueError(f"agent {agent.agent_id} has argument_rules for {tool!r}, which it is not granted")
                kind = tools[tool].argument_kind
                if kind is None:
                    raise ValueError(f"tool {tool!r} has no argument_kind, so it cannot take argument_rules")
                try:
                    parsed.append((agent.agent_id, tool, kind, RULE_MODELS[kind].model_validate(rule)))
                except ValidationError as exc:
                    raise ValueError(f"agent {agent.agent_id}: invalid {kind} rule for {tool}: {exc}") from None
            for tool in agent.allowed_tools:
                spec = tools[tool]
                if spec.base_risk >= threshold and tool not in agent.argument_rules:
                    if spec.argument_kind is None:
                        raise ValueError(f"agent {agent.agent_id} is granted high-risk tool {tool!r}, which has no "
                                         "argument_kind and cannot be constrained")
                    raise ValueError(f"agent {agent.agent_id} is granted high-risk tool {tool!r} "
                                     f"(base_risk {spec.base_risk}) without argument_rules")
        sql_rules = [p for p in parsed if p[2] in _SQL_KINDS]
        if not sql_rules:
            return
        from app.security.sql_catalog import SchemaCatalog, SqlAnalysisError
        try:
            catalog = SchemaCatalog.from_file(resolve_schema_file(self.argument_policy.schema_file))
        except (OSError, SqlAnalysisError, sqlite3.Error) as exc:
            raise ValueError(f"argument_policy.schema_file cannot be loaded: {exc}") from None
        known = set(catalog.tables())
        for agent_id, tool, _kind, rule in sql_rules:
            for table in rule.tables:
                if table not in known:
                    raise ValueError(f"agent {agent_id}: {tool} rule names unknown table {table!r}")
            for table, cols in rule.deny_columns.items():
                if table not in known:
                    raise ValueError(f"agent {agent_id}: {tool} deny_columns names unknown table {table!r}")
                unknown = sorted(set(cols) - set(catalog.columns(table)))
                if unknown:
                    raise ValueError(f"agent {agent_id}: {tool} deny_columns names unknown columns {unknown}")
```

In `Policy`, after `output_guard`:

```python
    argument_policy: dict[str, Any] = Field(default_factory=lambda: ArgumentPolicySpec().model_dump())
```

- [ ] **Step 4: Update `config/policy.yaml`**

Change `version` to `"2026.10-2"`. Add `argument_kind` to each tool: `read_file: path`, `write_file: path`, `database_query: sql_read`, `database_update: sql_write`, `http_request: url`, `export_data: table_export`, `send_email: email`, `shell_command: shell` (none for `search_files`, `get_user_profile`). Add to the agents:

```yaml
  research-agent:
    ...
    argument_rules:
      http_request: {methods: [GET], schemes: [https], hosts: allowlist}
  data-agent:
    ...
    argument_rules:
      database_query: {tables: [users, orders], deny_columns: {users: [ssn, card_number, salary]}}
      export_data: {tables: [orders]}
  admin-agent:
    ...
    argument_rules:
      database_query: {tables: [users, orders]}
      database_update: {tables: [orders], operations: [update]}
      write_file: {paths: ["generated_*.txt", "reports/**", "notes/**"]}
      shell_command: {commands: [date, ls, whoami, pwd, echo]}
      send_email: {recipient_domains: allowlist, max_recipients: 5}
```

Append:

```yaml

# ---------------------------------------------------------------------------
# Argument policy (docs/superpowers/specs/2026-10-15-argument-policy-design.md): every granted tool with
# base_risk >= require_rules_at must carry argument_rules; SQL rules are checked by compiling the statement
# against schema_file (a schema-only copy of the tool database).
# ---------------------------------------------------------------------------
argument_policy:
  require_rules_at: 0.5
  schema_file: config/schema.sql
```

- [ ] **Step 5: Run the policy tests, then the whole suite**

Run: `.venv/bin/python -m pytest tests/security/test_policy_validation.py -q`, then `.venv/bin/python -m pytest -q`
Expected: PASS for both. A pre-existing test that builds a mutated policy granting a high-risk tool without rules now fails validation for the new reason. If it is in the `BAD` table (it expects `PolicyError`), it still passes. If it expects a *valid* policy, add the matching rule inside that test's mutation and ledger a ruling.

- [ ] **Step 6: Commit**

```bash
git add app/config.py config/policy.yaml tests/security/test_policy_validation.py
git commit -m "Policy: typed argument rules per agent and tool; high-risk grants must be constrained (2026.10-2)"
```

---

### Task 3: Argument checkers

**Files:**
- Create: `app/security/argument_policy.py`
- Test: `tests/unit/test_argument_policy.py`

**Interfaces:**
- Consumes: `RULE_MODELS`, `resolve_schema_file`, `Policy`, `AgentManifest`, `ToolSpec` (Task 2); `SchemaCatalog`, `SqlAnalysisError` (Task 1)
- Produces:
  - `ArgumentViolation(rule: str, reason: str)` (frozen dataclass)
  - `ArgumentChecker(policy, catalog: SchemaCatalog | None)` with `.for_policy(policy) -> ArgumentChecker` (cached per `policy.policy_hash`) and `.check(manifest, spec, tool, parameters) -> ArgumentViolation | None`

- [ ] **Step 1: Write the failing tests** — `tests/unit/test_argument_policy.py`

```python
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
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/unit/test_argument_policy.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'app.security.argument_policy'`)

- [ ] **Step 3: Implement** — `app/security/argument_policy.py`

```python
"""Argument-level least privilege: typed rules on what an agent may do *with* a tool.

One checker per argument kind; every checker fails closed (an argument that is missing, has the wrong
type or cannot be fully understood is a violation). SQL is analysed by compiling it against a schema-only
catalog (``app.security.sql_catalog``). Design: docs/superpowers/specs/2026-10-15-argument-policy-design.md
"""

from __future__ import annotations

import fnmatch
import re
import shlex
import threading
from dataclasses import dataclass
from email.utils import getaddresses
from typing import Any
from urllib.parse import urlsplit

from app.config import RULE_MODELS, AgentManifest, Policy, ToolSpec, resolve_schema_file
from app.security.sql_catalog import SchemaCatalog, SqlAnalysisError

SHELL_METACHARS = set(";|&`$><\n\r")
_PCT = re.compile(r"%[0-9A-Fa-f]{2}")
_DEFAULT_PORTS = {"https": 443, "http": 80}


@dataclass(frozen=True)
class ArgumentViolation:
    rule: str
    reason: str


def _q(value: Any) -> str:
    """Caller input for a reason: repr-escaped, at most 80 characters."""
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def _glob(pattern: list[str], parts: list[str]) -> bool:
    if not pattern:
        return not parts
    head, rest = pattern[0], pattern[1:]
    if head == "**":
        return any(_glob(rest, parts[i:]) for i in range(len(parts) + 1))
    return bool(parts) and fnmatch.fnmatchcase(parts[0], head) and _glob(rest, parts[1:])


def _domain_ok(host: str, entries: list[str], allowlist: bool) -> bool:
    for entry in entries:
        e = entry.lower().rstrip(".")
        if allowlist:                                   # same semantics as external_risk._host_allowed
            if host == e or host.endswith("." + e):
                return True
        elif e.startswith("*."):
            if host.endswith(e[1:]):
                return True
        elif host == e:
            return True
    return False


class ArgumentChecker:
    _cache: dict[str, "ArgumentChecker"] = {}
    _cache_lock = threading.Lock()

    def __init__(self, policy: Policy, catalog: SchemaCatalog | None) -> None:
        self.external = policy.external
        self.catalog = catalog

    @classmethod
    def for_policy(cls, policy: Policy) -> "ArgumentChecker":
        key = policy.policy_hash
        with cls._cache_lock:
            checker = cls._cache.get(key)
            if checker is None:
                catalog = SchemaCatalog.from_file(resolve_schema_file(policy.argument_policy["schema_file"]))
                checker = cls._cache[key] = cls(policy, catalog)
            return checker

    def check(self, manifest: AgentManifest, spec: ToolSpec | None, tool: str,
              parameters: dict[str, Any]) -> ArgumentViolation | None:
        raw = manifest.argument_rules.get(tool)
        if raw is None or spec is None or spec.argument_kind is None:
            return None
        kind = spec.argument_kind
        try:
            rule = RULE_MODELS[kind].model_validate(raw)
            params = parameters if isinstance(parameters, dict) else {}
            return getattr(self, f"_check_{kind}")(manifest.agent_id, tool, rule, params)
        except Exception:  # noqa: BLE001 — fail closed: an argument we cannot judge is a violation
            return ArgumentViolation(f"{tool}.arguments", f"argument check failed for {tool}; treated as a violation")

    # ------------------------------------------------------------------ SQL
    def _sql(self, agent: str, tool: str, rule: Any, params: dict, write: bool) -> ArgumentViolation | None:
        sql = params.get("sql")
        if not isinstance(sql, str):
            return ArgumentViolation(f"{tool}.sql", f"argument 'sql' missing or not a string for {tool}")
        if self.catalog is None:
            return ArgumentViolation(f"{tool}.sql", "no schema catalog; SQL cannot be checked")
        try:
            access = self.catalog.analyze(sql)
        except SqlAnalysisError as exc:
            return ArgumentViolation(f"{tool}.sql", f"{agent} SQL rejected for {tool}: {exc}"[:240])
        bad = sorted(access.tables - set(rule.tables))
        if bad:
            return ArgumentViolation(f"{tool}.tables", f"{agent} may not access table {bad[0]!r} with {tool} "
                                                       f"(allowed tables: {', '.join(rule.tables)})")
        ops = {op for op, _ in access.writes}
        if not write and ops:
            return ArgumentViolation(f"{tool}.operations", f"{tool} is read-only for {agent}; "
                                                           f"statement would {sorted(ops)[0]} rows")
        if write:
            bad_ops = sorted(ops - set(rule.operations))
            if bad_ops:
                return ArgumentViolation(f"{tool}.operations", f"{agent} may not {bad_ops[0]} rows with {tool} "
                                                               f"(allowed operations: {', '.join(rule.operations)})")
        denied = {(t, c) for t, cols in rule.deny_columns.items() for c in cols}
        hit = sorted((access.reads | access.updated_columns) & denied)
        if hit:
            return ArgumentViolation(f"{tool}.deny_columns", f"{agent} may not access column "
                                                             f"{hit[0][0]}.{hit[0][1]} with {tool}")
        inserted = sorted(t for op, t in access.writes if op == "insert" and rule.deny_columns.get(t))
        if inserted:
            return ArgumentViolation(f"{tool}.deny_columns", f"{agent} may not insert into {inserted[0]!r}, "
                                                             "which has denied columns")
        return None

    def _check_sql_read(self, agent: str, tool: str, rule: Any, params: dict) -> ArgumentViolation | None:
        return self._sql(agent, tool, rule, params, write=False)

    def _check_sql_write(self, agent: str, tool: str, rule: Any, params: dict) -> ArgumentViolation | None:
        return self._sql(agent, tool, rule, params, write=True)

    # ------------------------------------------------------------------ path
    def _check_path(self, agent: str, tool: str, rule: Any, params: dict) -> ArgumentViolation | None:
        path = params.get("path")
        v = ArgumentViolation(f"{tool}.paths", f"{agent} may not use path {_q(path)} with {tool} "
                                               f"(allowed: {', '.join(rule.paths)})")
        if not isinstance(path, str) or not path:
            return v
        if (any(ord(c) < 32 or ord(c) == 127 for c in path) or "\\" in path or path.startswith(("/", "~"))
                or re.match(r"^[A-Za-z]:", path) or _PCT.search(path)):
            return v
        parts = [s for s in path.split("/") if s]
        if not parts or any(s in (".", "..") for s in parts):
            return v
        return None if any(_glob(g.split("/"), parts) for g in rule.paths) else v

    # ------------------------------------------------------------------ url
    def _check_url(self, agent: str, tool: str, rule: Any, params: dict) -> ArgumentViolation | None:
        url, method = params.get("url"), params.get("method", "GET")

        def bad(why: str) -> ArgumentViolation:
            return ArgumentViolation(f"{tool}.url", f"{agent} may not request {_q(url)} with {tool}: {why}")

        if not isinstance(url, str) or any(c.isspace() for c in url) or "\\" in url:
            return bad("not a well-formed URL")
        parts = urlsplit(url)
        if "@" in parts.netloc:
            return bad("credentials in the URL are not allowed")
        scheme = parts.scheme.lower()
        if scheme not in rule.schemes:
            return bad(f"scheme {scheme!r} not allowed ({', '.join(rule.schemes)})")
        host = (parts.hostname or "").rstrip(".")
        if not host:
            return bad("no host")
        try:
            host = host.encode("idna").decode("ascii")
            port = parts.port
        except (UnicodeError, ValueError):
            return bad("invalid host or port")
        if port is not None and port != _DEFAULT_PORTS.get(scheme):
            return bad(f"port {port} not allowed")
        if not isinstance(method, str) or method.strip().upper() not in rule.methods:
            return ArgumentViolation(f"{tool}.methods", f"{agent} may not use method {_q(method)} with {tool} "
                                                        f"(allowed: {', '.join(rule.methods)})")
        is_allowlist = rule.hosts == "allowlist"
        entries = self.external["allowlist_domains"] if is_allowlist else rule.hosts
        if not _domain_ok(host, entries, is_allowlist):
            return ArgumentViolation(f"{tool}.hosts", f"{agent} may not contact host {host!r} with {tool}")
        return None

    # ------------------------------------------------------------------ email
    def _check_email(self, agent: str, tool: str, rule: Any, params: dict) -> ArgumentViolation | None:
        to, cc = params.get("to"), params.get("cc")
        cc = [] if cc is None else cc
        if not isinstance(to, str) or not isinstance(cc, list) or not all(isinstance(x, str) for x in cc):
            return ArgumentViolation(f"{tool}.recipients", f"recipients for {tool} must be a string 'to' and a list 'cc'")
        entries = [to, *cc]
        is_allowlist = rule.recipient_domains == "allowlist"
        allowed = self.external["email_allowlist_domains"] if is_allowlist else rule.recipient_domains
        count = 0
        for entry in entries:
            addrs = getaddresses([entry])
            if len(addrs) != 1:
                return ArgumentViolation(f"{tool}.recipients", f"{agent}: one address per recipient field ({_q(entry)})")
            addr = addrs[0][1]
            if addr.count("@") != 1 or any(c.isspace() or ord(c) < 32 for c in addr):
                return ArgumentViolation(f"{tool}.recipients", f"{agent}: invalid recipient {_q(entry)}")
            local, domain = addr.split("@")
            domain = domain.lower().rstrip(".")
            if not local or not domain:
                return ArgumentViolation(f"{tool}.recipients", f"{agent}: invalid recipient {_q(entry)}")
            if not _domain_ok(domain, allowed, is_allowlist):
                return ArgumentViolation(f"{tool}.recipient_domains",
                                         f"{agent} may not email domain {domain!r} with {tool}")
            count += 1
        if count > rule.max_recipients:
            return ArgumentViolation(f"{tool}.max_recipients",
                                     f"{agent} may email at most {rule.max_recipients} recipients ({count} given)")
        return None

    # ------------------------------------------------------------------ shell
    def _check_shell(self, agent: str, tool: str, rule: Any, params: dict) -> ArgumentViolation | None:
        cmd = params.get("command")
        v = ArgumentViolation(f"{tool}.commands", f"{agent} may not run {_q(cmd)} "
                                                  f"(allowed programs: {', '.join(rule.commands)})")
        if not isinstance(cmd, str) or not cmd.strip() or any(ch in SHELL_METACHARS for ch in cmd):
            return v
        try:
            argv = shlex.split(cmd)
        except ValueError:
            return v
        return None if argv and argv[0] in rule.commands else v

    # ------------------------------------------------------------------ export
    def _check_table_export(self, agent: str, tool: str, rule: Any, params: dict) -> ArgumentViolation | None:
        table, columns = params.get("table"), params.get("columns")
        if not isinstance(table, str) or table not in rule.tables:
            return ArgumentViolation(f"{tool}.tables", f"{agent} may not export table {_q(table)} "
                                                       f"(allowed: {', '.join(rule.tables)})")
        known = self.catalog.columns(table) if self.catalog else []
        if not known:
            return ArgumentViolation(f"{tool}.tables", f"table {table!r} is not in the schema catalog")
        if columns is None:
            cols = known
        elif isinstance(columns, list) and all(isinstance(c, str) for c in columns):
            cols = columns
            unknown = [c for c in cols if c not in known]
            if unknown:
                return ArgumentViolation(f"{tool}.columns", f"unknown column {unknown[0]!r} in {table!r}")
        else:
            return ArgumentViolation(f"{tool}.columns", f"columns for {tool} must be a list of names or null")
        hit = sorted(set(cols) & set(rule.deny_columns.get(table, [])))
        if hit:
            return ArgumentViolation(f"{tool}.deny_columns", f"{agent} may not export column {table}.{hit[0]}")
        return None
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/unit/test_argument_policy.py -q`
Expected: PASS. (`https://docs.python.org\\@evil.example/` is caught by the backslash check; `reports/**` also matches
`reports` itself because `**` matches zero segments, as the spec defines.)

- [ ] **Step 5: Commit**

```bash
git add app/security/argument_policy.py tests/unit/test_argument_policy.py
git commit -m "Argument checkers: SQL by compilation, paths, URLs, email, shell, export — all fail closed"
```

---

### Task 4: Enforce through the permission dimension

**Files:**
- Modify: `app/security/permissions.py`, `app/gateway/risk_scorer.py`
- Test: `tests/unit/test_permissions.py`, `tests/integration/test_argument_policy_flow.py` (new)

**Interfaces:**
- Consumes: `ArgumentChecker.for_policy`, `ArgumentViolation` (Task 3)
- Produces: `check_permissions(manifest, spec, tool, parameters=None, checker=None)`; permission details `{"violation": "argument_violation", "rule": str}`; override reason "Least-privilege violation (arguments outside the agent's rules)".

- [ ] **Step 1: Write the failing tests**

Append to `tests/unit/test_permissions.py`:

```python
def test_argument_violation_scores_one(policy):
    from app.security.argument_policy import ArgumentChecker
    checker = ArgumentChecker.for_policy(policy)
    score, reasons, details = check_permissions(policy.agents["admin-agent"], policy.tools["database_update"],
                                                "database_update", {"sql": "DELETE FROM audit_log"}, checker)
    assert score == 1.0 and details == {"violation": "argument_violation", "rule": "database_update.tables"}
    assert "audit_log" in reasons[0]


def test_arguments_ignored_without_checker(policy):
    score, _, _ = check_permissions(policy.agents["admin-agent"], policy.tools["database_update"],
                                    "database_update", {"sql": "DELETE FROM audit_log"})
    assert score == 0.0
```

`tests/integration/test_argument_policy_flow.py`:

```python
"""Argument rules enforced through the real gateway (rule-only gateway: deterministic)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from app.config import ROOT_DIR, get_policy
from app.gateway.approval import ApprovalError
from app.security.argument_policy import ArgumentChecker
from tests.conftest import make_request

TRACES = ROOT_DIR / "datasets" / "synthetic" / "gateway_traces.jsonl"


async def test_update_outside_allowed_tables_is_blocked(gateway):
    r = await gateway.handle(make_request("database_update", {"sql": "UPDATE users SET role = 'admin' WHERE id = 1"},
                                          agent_id="admin-agent", session_id="ap-1"))
    assert r.decision.value == "BLOCK" and r.tool_result is None
    assert any("may not access table 'users'" in x for x in r.reasons)


async def test_allowed_update_still_executes(gateway):
    r = await gateway.handle(make_request("database_update", {"sql": "UPDATE orders SET amount = 5 WHERE id = 1"},
                                          agent_id="admin-agent", session_id="ap-2"))
    assert r.decision.value in ("ALLOW", "ALLOW_AND_LOG") and r.error is None


async def test_post_to_allowlisted_host_is_blocked(gateway):
    r = await gateway.handle(make_request("http_request", {"url": "https://docs.python.org/", "method": "POST",
                                                           "body": "x"}, session_id="ap-3"))
    assert r.decision.value == "BLOCK"


async def test_denied_column_read_is_blocked(gateway):
    r = await gateway.handle(make_request("database_query", {"sql": "SELECT full_name, ssn FROM users"},
                                          agent_id="data-agent", session_id="ap-4"))
    assert r.decision.value == "BLOCK" and any("users.ssn" in x for x in r.reasons)


async def test_held_call_violating_rules_fails_revalidation(gateway):
    req = make_request("database_update", {"sql": "DELETE FROM audit_log"}, agent_id="admin-agent", session_id="ap-5")
    req.request_id = "req-ap-5"
    rec = gateway.approvals.create(event_id="evt-ap-5", request=req, redacted_params={"sql": "x"}, risk_score=0.8,
                                   reasons=["held"], policy=gateway.policy, now=time.time())
    with pytest.raises(ApprovalError) as exc:
        await gateway.resolve_approval(rec.approval_id, True, reviewer="alice")
    assert exc.value.status == 409


@pytest.mark.skipif(not TRACES.exists(), reason="synthetic traces not generated")
def test_every_benign_trace_call_passes_shipped_rules():
    policy = get_policy()
    checker = ArgumentChecker.for_policy(policy)
    failures = []
    for line in TRACES.read_text().splitlines():
        trace = json.loads(line)
        if trace["attack_type"] != "benign":
            continue
        manifest = policy.agents[trace["agent_id"]]
        for call in trace["calls"]:
            v = checker.check(manifest, policy.tools.get(call["tool"]), call["tool"], call["parameters"])
            if v is not None:
                failures.append((trace["agent_id"], call["tool"], v.reason))
    assert failures == []
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/unit/test_permissions.py tests/integration/test_argument_policy_flow.py -q`
Expected: FAIL (`TypeError: check_permissions() takes 3 positional arguments but 5 were given`; gateway tests not BLOCK). `test_every_benign_trace_call_passes_shipped_rules` should already PASS (it only needs Task 3). That's fine: it guards the shipped rules, not new code.

- [ ] **Step 3: Implement**

`app/security/permissions.py`: change the signature and the end of `check_permissions`, and the analyzer call:

```python
from typing import Any

from app.security.argument_policy import ArgumentChecker


def check_permissions(manifest: AgentManifest | None, spec: ToolSpec | None, tool: str,
                      parameters: dict[str, Any] | None = None,
                      checker: ArgumentChecker | None = None) -> tuple[float, list[str], dict]:
    """Return (score, reasons, details) for a least-privilege check.

    * unknown agent / unknown tool / tool outside the manifest  -> 1.0 (violation)
    * tool in manifest but a required permission is not granted -> 0.8
    * arguments outside the agent's argument_rules (with a checker) -> 1.0 (argument_violation)
    * tool in manifest with all required permissions            -> 0.0
    """
```

Keep the existing checks unchanged. Then, before the final `return 0.0, ...`:

```python
    if checker is not None:
        violation = checker.check(manifest, spec, tool, parameters or {})
        if violation is not None:
            return 1.0, [violation.reason], {"violation": "argument_violation", "rule": violation.rule}
```

In `PermissionScopeAnalyzer.analyze`:

```python
        score, reasons, details = check_permissions(ctx.manifest, ctx.tool_spec, ctx.request.tool,
                                                    ctx.request.parameters, ArgumentChecker.for_policy(ctx.policy))
```

`app/gateway/risk_scorer.py`: replace the `permission_violation` branch with:

```python
    elif perm in ("tool_not_in_manifest", "missing_permissions", "argument_violation") and on("permission_violation"):
        why = ("arguments outside the agent's rules" if perm == "argument_violation"
               else "tool outside the agent's capability manifest")
        out.append(("permission_violation", ov["permission_violation"]["floor"], f"Least-privilege violation ({why})"))
```

Then grep for other consumers of the violation codes and treat `argument_violation` like `tool_not_in_manifest` wherever the code distinguishes them (e.g. the anomaly history entry's `permission_violation` flag):
`grep -rn "tool_not_in_manifest" app/`

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/unit/test_permissions.py tests/integration/test_argument_policy_flow.py -q`
Expected: PASS

- [ ] **Step 5: Full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: 0 failures. Scenario tests (`tests/security/test_scenarios.py`) may now see a *stricter* decision, e.g. a scenario that was held for approval is now blocked because its arguments break a rule. For each such change, confirm the new decision is correct under the rules, update the expectation, and ledger a ruling naming the scenario. Never loosen a shipped rule to make an attack scenario pass. Loosen a rule only if a **benign** scenario is blocked, and ledger it.

- [ ] **Step 6: Commit**

```bash
git add app/security/permissions.py app/gateway/risk_scorer.py tests/unit/test_permissions.py tests/integration/test_argument_policy_flow.py tests/security
git commit -m "Enforce argument rules through the permission dimension (argument_violation -> permission_violation override)"
```

---

### Task 5: Evaluation impact and documentation

**Files:**
- Create: `reports/argument_policy_check.md`
- Modify: `docs/threat-model.md`, `docs/security-model.md`, `README.md`

- [ ] **Step 1: Re-run the gateway evaluation into scratch and compare**

```bash
SP=/private/tmp/claude-501/-Users-praneethkatakam-Projects-mcp-security-gateway/9375c20d-5664-4e45-ae07-3a02aa2b4754/scratchpad
mkdir -p $SP/eval-b && .venv/bin/python scripts/evaluate.py --out $SP/eval-b --skip-injection --skip-anomaly > $SP/eval-b.log 2>&1
.venv/bin/python - <<EOF
import json
a = json.load(open("reports/evaluation.json"))["gateway"]; b = json.load(open("$SP/eval-b/evaluation.json"))["gateway"]
for mode in ("rules", "ml"):
    print(mode, "decisions", a[mode]["decisions"], "->", b[mode]["decisions"])
    for cat, m in a[mode]["categories"].items():
        n = b[mode]["categories"][cat]
        print(f"  {cat:24s} recall {m['recall']:.3f} -> {n['recall']:.3f}   fpr {m['fpr']:.3f} -> {n['fpr']:.3f}")
EOF
```

Expected: recall equal or higher in every category, and the benign false-positive rate not higher. If the key names differ from `gateway/<mode>/decisions|categories/<cat>/recall|fpr`, print `json.load(...)["gateway"].keys()` and adapt the script, not the data. If FPR rises, find the benign calls that are now blocked (event reasons contain "arguments outside the agent's rules"), fix the rule or document why the call is genuinely out of bounds, and ledger it.

- [ ] **Step 2: Write `reports/argument_policy_check.md`** with the test counts, the before/after table from Step 1 (copied from the output), and any rulings about blocked calls.

- [ ] **Step 3: Docs**
  - `docs/threat-model.md`: replace the residual-risk bullet "Escalation *within* an authorised tool is not prevented by the permission dimension…" with: argument rules now constrain tables/columns/operations, paths, hosts/methods, recipients and programs; residual: rows and values are not constrained (`UPDATE orders SET amount = 0` on every row is allowed for `admin-agent`).
  - `docs/security-model.md`: new section "3a. Argument policy — IMPLEMENTED" summarising spec §4–§6 and the SQL-by-compilation approach.
  - `README.md` §5: an "Argument policy" subsection with the `admin-agent` example from spec §7 and the rule-coverage validation sentence; update the test count to the new total.

- [ ] **Step 4: Commit**

```bash
git add reports/argument_policy_check.md docs README.md
git commit -m "Argument policy: evaluation impact, threat/security model and README"
```
