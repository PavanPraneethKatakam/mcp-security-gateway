# Argument-level policy (sub-project B) — design

Date: 2026-10-15 · Branch: `feature/argument-policy` (stacked on `feature/output-guard`) · Status: approved in
conversation, pending spec review

Production-readiness track: A output guard → **B argument-level policy** → C detection quality → D identity &
secrets → E operations.

## 1. Problem

Least privilege today is per tool: an agent's manifest lists `allowed_tools`, and `check_permissions` scores a
call 0.0 if the tool is listed and the permissions match. Once `admin-agent` may call `database_update`, the
permission dimension accepts `UPDATE users SET role='admin'` and `DELETE FROM audit_log` exactly like the intended
`UPDATE orders …`. The threat model records this gap: "escalation *within* an authorised tool is not prevented by
the permission dimension".

## 2. Goals and non-goals

Goals
- Typed, per-agent, per-tool rules on tool arguments, enforced deterministically (no ML).
- Exact semantics for SQL by using SQLite's own compiler, so the gateway and the database cannot disagree.
- Fail closed: an argument that cannot be fully understood is a violation.
- Policy validation makes it impossible to grant a high-risk tool without constraining it.

Non-goals
- Per-rule outcomes (block vs approval); a violation is a permission violation (§4.4).
- Row-level rules (`WHERE` predicates) and value-level rules (what is written).
- SQL dialects other than SQLite.
- Rate or volume quotas.

## 3. Decisions taken

| Question | Decision |
|---|---|
| Outcome of a violation | Same as calling a forbidden tool: it triggers the `permission_violation` override (block by default; the existing floor switches it to approval policy-wide). |
| Tools without rules | Allowed for low-risk tools; any granted tool with `base_risk ≥ 0.5` must have rules or the policy fails validation. |
| SQL analysis | Compile with `EXPLAIN` against a schema-only in-memory SQLite database and record the authorizer callbacks. |

## 4. Policy language

### 4.1 Tool argument kinds

`ToolSpec` gains `argument_kind`, one of `sql_read`, `sql_write`, `path`, `url`, `email`, `shell`,
`table_export`, or absent. Shipped registry:

| Tool | argument_kind | Argument(s) checked |
|---|---|---|
| `database_query` | `sql_read` | `sql` |
| `database_update` | `sql_write` | `sql` |
| `read_file`, `write_file` | `path` | `path` |
| `http_request` | `url` | `url`, `method` |
| `send_email` | `email` | `to`, `cc` |
| `shell_command` | `shell` | `command` |
| `export_data` | `table_export` | `table`, `columns` |
| `search_files`, `get_user_profile` | — | (not constrainable) |

### 4.2 Rules per kind

`AgentManifest` gains `argument_rules: {tool_name: rule}`. Each rule is a strict model selected by the tool's
kind (unknown keys rejected):

| Kind | Fields | Meaning |
|---|---|---|
| `sql_read` | `tables: [str]` (required), `deny_columns: {table: [col]}` | Every table read must be listed; no denied column may be read. |
| `sql_write` | `tables: [str]` (required), `operations: [insert\|update\|delete]` (required), `deny_columns` | Every table touched must be listed; every write action must be an allowed operation; no denied column read or written. |
| `path` | `paths: [glob]` (required) | The normalised path must match one glob. `*` matches within a segment, `**` matches any number of segments. |
| `url` | `methods: [str]` (required), `schemes: [str]` (default `[https]`), `hosts: [str] \| "allowlist"` (required) | Method, scheme and host must be allowed. `"allowlist"` means `external.allowlist_domains`. A host matches an entry exactly or, for an entry `*.example.org`, any subdomain. |
| `email` | `recipient_domains: [str] \| "allowlist"` (required), `max_recipients: int` (default 10) | Every `to`/`cc` domain must be allowed (`"allowlist"` = `external.email_allowlist_domains`); recipient count ≤ max. |
| `shell` | `commands: [str]` (required) | The program name must equal one entry exactly. |
| `table_export` | `tables: [str]` (required), `deny_columns` | Table listed; `columns: null` means all columns of the table. |

### 4.3 Validation (part of `PolicySchema._invariants`)

- `argument_rules` keys must be tools in that agent's `allowed_tools` and must have an `argument_kind`.
- Each rule must validate against its kind's model; table and column names must exist in the schema catalog
  (§5.2) when SQL or export rules exist.
- **Every granted tool with `base_risk ≥ argument_policy.require_rules_at` (default 0.5) must have a rule.** A
  granted high-risk tool with no `argument_kind` is also an error (it cannot be constrained).
- A new optional top-level section `argument_policy: {require_rules_at: 0.5, schema_file: config/schema.sql}`;
  both keys are covered by the policy hash.

### 4.4 Outcome

A violation makes the permission dimension score 1.0 with `details.violation = "argument_violation"`,
`details.rule = "<tool>.<field>"` and a precise reason, e.g. "admin-agent may not write table 'users' with
database_update (allowed tables: orders)". `risk_scorer` adds `argument_violation` to the violation codes that
trigger the `permission_violation` override, so the call is blocked under the shipped floor (0.90).

## 5. Checking each kind (`app/security/argument_policy.py`)

### 5.1 Common rules

- A missing or wrongly typed argument is a violation ("argument 'sql' missing or not a string").
- Any exception inside a checker is a violation (fail closed), never a crash.
- Reasons quote at most 80 characters of attacker-controlled input, with control characters escaped.

### 5.2 SQL (`sql_read`, `sql_write`)

- `SchemaCatalog` loads `argument_policy.schema_file` (default `config/schema.sql`, generated from the sandbox's
  `CREATE TABLE` statements) into a private in-memory SQLite connection at startup. If SQL or export rules exist
  and the schema cannot be loaded, the policy fails to load.
- To check a statement: reject anything that is not exactly one complete statement (`sqlite3.complete_statement`,
  no second statement after `;`), then run `EXPLAIN <sql>` on the catalog connection with an authorizer that
  records `(action, table, column)` and returns `SQLITE_OK`. Bound parameters are passed as `NULL`s. `EXPLAIN`
  compiles without executing, and the catalog holds no data.
- Statements that change the schema or attach databases (`ATTACH`, `DETACH`, `CREATE`, `DROP`, `ALTER`, `PRAGMA`
  with an argument, `VACUUM`, `REINDEX`) are violations for every kind.
- A compile error is a violation ("statement does not compile against the schema").
- Tables: every `SQLITE_READ`/`INSERT`/`UPDATE`/`DELETE` table, including `sqlite_master`/`sqlite_schema`, must
  be in `tables`. Operations: `SQLITE_INSERT`→insert, `SQLITE_UPDATE`→update, `SQLITE_DELETE`→delete; in
  `sql_read` any write is a violation. Columns: a `SQLITE_READ` or `SQLITE_UPDATE` on a denied column is a
  violation; `SELECT *` expands to per-column reads, so it is caught.
- The catalog connection is guarded by a lock (checks are sub-millisecond).

### 5.3 Path

Reject: empty, NUL or control characters, backslashes, a leading `/` or drive letter, `~`, any `..` or `.`
segment, percent-encoded sequences (`%2e`, `%2f` …). Then collapse duplicate slashes and match against the globs
segment by segment (`*` never crosses `/`; `**` matches zero or more segments). Matching is case-sensitive.

### 5.4 URL

`urllib.parse.urlsplit`; reject userinfo (`user@host`), empty host, and backslashes or whitespace in the URL.
The host is lower-cased and IDNA-encoded (a failure is a violation); a trailing dot is stripped. The scheme must be
in `schemes`. The method (default `GET`) is upper-cased and must be in `methods`. An explicit port is allowed only
if it is the scheme's default (443/80).

### 5.5 Email

Recipients = `to` plus every `cc`. Each is parsed with `email.utils.getaddresses`; exactly one address per entry,
`local@domain` with a non-empty local part, domain lower-cased; anything else is a violation. Domains must match
`recipient_domains` (exact or `*.` subdomain entries); the total count must be ≤ `max_recipients`.

### 5.6 Shell

Any character from the sandbox's metacharacter set (`; | & \` $ > < \n`) or a quote that `shlex` cannot close is a
violation. Otherwise `shlex.split`; the program (`argv[0]`) must equal an entry of `commands` exactly
(`/bin/ls` ≠ `ls`).

### 5.7 Table export

`table` must be in `tables`. `columns` is a list of column names (each must exist) or `null` (= all columns of the
table from the catalog); no listed column may be denied.

## 6. Integration

- `check_permissions(manifest, spec, tool, parameters, checker)` runs the argument check after the existing
  manifest and permission checks pass.
- `PermissionScopeAnalyzer` receives an `ArgumentChecker` (built once from the policy and catalog).
- `risk_scorer`: `argument_violation` triggers `permission_violation`.
- Approvals: revalidation re-runs the full analysis, so a held call can never be approved past a rule.
- Console and API: no changes needed (the reason appears in the permission signal and the event).

## 7. Shipped rules (derived from the benign synthetic workflows)

```yaml
research-agent:
  argument_rules:
    http_request: {methods: [GET], schemes: [https], hosts: allowlist}
data-agent:
  argument_rules:
    database_query: {tables: [users, orders], deny_columns: {users: [ssn, card_number, salary]}}
    export_data:    {tables: [orders], deny_columns: {}}
admin-agent:
  argument_rules:
    database_query:  {tables: [users, orders]}
    database_update: {tables: [orders], operations: [update]}
    write_file:      {paths: ["generated_*.txt", "reports/**", "notes/**"]}
    shell_command:   {commands: [date, ls, whoami, pwd, echo]}
    send_email:      {recipient_domains: allowlist, max_recipients: 5}
```

Every benign call in `datasets/synthetic/gateway_traces.jsonl` satisfies these rules (checked by a test).

## 8. Error handling summary

| Situation | Result |
|---|---|
| Argument missing, wrong type, unparseable, does not compile | Violation (blocked) |
| Checker raises | Violation (blocked), reason "argument check failed" |
| Schema file missing while SQL/export rules exist | Policy fails to load (gateway does not start) |
| High-risk tool granted without rule | Policy fails to load |

## 9. Testing

Unit (`tests/unit/test_argument_policy.py`), per kind, including bypass attempts:
- SQL: subquery and CTE reading a forbidden table; `JOIN`; comments hiding a second statement; `sqlite_master`;
  quoted and mixed-case identifiers; `SELECT *` on a denied column; `INSERT … SELECT` from a forbidden table;
  `DELETE` when only `update` is allowed; `ATTACH`; `PRAGMA`; non-compiling SQL; bound parameters.
- Path: `../`, `reports/../secrets`, `/etc/passwd`, `%2e%2e/`, backslashes, `~`, NUL, `**` and `*` semantics.
- URL: `user:pass@host`, uppercase and trailing-dot hosts, IDN host, non-default port, `http` vs `https`, POST.
- Email: display names, two addresses in one field, missing local part, cc over the cap, subdomain entries.
- Shell: `ls; rm`, backticks, `$(...)`, `/bin/ls`, unbalanced quotes, an allowed program with arguments.
- Export: `columns: null` with denied columns; unknown column.

Policy (`tests/security/test_policy_validation.py`): unknown tool in rules, rule on a tool not granted, wrong
fields for a kind, unknown table or column, high-risk grant without a rule, missing schema file.

Integration (`tests/integration/test_argument_policy_flow.py`): blocked through the gateway with the precise reason;
allowed calls still execute; a held call whose arguments violate a rule fails revalidation; every benign trace call
passes the shipped rules.

Regression: full suite green; the 1,000-trace evaluation re-run and the before/after recall, FPR and decision
counts reported in `reports/argument_policy_check.md`. **Decisions are expected to change** (more attacks
blocked); any benign trace that becomes blocked is investigated and explained, not hidden.

## 10. Documentation

- `docs/threat-model.md`: the "escalation within an authorised tool" residual risk is updated.
- `docs/security-model.md`: new "Argument policy — IMPLEMENTED" section.
- `README.md`: the policy language with an example, and the rule-coverage validation.

## 11. Known risks

- SQL semantics are exact only for SQLite; a different database needs its own catalog/compiler.
- `config/schema.sql` can drift from the tool database; a test compares it with the sandbox's `CREATE` statements.
- Rules constrain *which* tables/paths/hosts, not *which rows* or *what values*; `UPDATE orders SET amount = 0`
  on every row is still allowed for `admin-agent`.
