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
