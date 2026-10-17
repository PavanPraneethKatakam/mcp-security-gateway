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

        # Control characters (CR/LF smuggling) are refused anywhere; whitespace and backslashes only matter where
        # parsers can disagree about the host, so they are refused in the authority part, not in path or query.
        if not isinstance(url, str) or any(ord(c) < 32 or ord(c) == 127 for c in url):
            return bad("not a well-formed URL")
        parts = urlsplit(url)
        if any(c.isspace() or c == "\\" for c in parts.scheme + parts.netloc) or "\\" in url.split("?", 1)[0]:
            return bad("not a well-formed URL")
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
