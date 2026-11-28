"""Runtime configuration.

Two layers:
  * ``Settings`` — environment variables (prefix ``GATEWAY_``) for paths, modes and runtime knobs.
  * ``Policy``   — the security policy loaded from ``config/policy.yaml`` (tool registry,
    agent manifests, weights, thresholds, overrides, allowlists, limits, rate limits).

The policy is the gateway's security control plane, so it is validated strictly at load time
(``PolicySchema``): unknown keys, out-of-range values, inconsistent manifests, unsafe override
floors and duplicate YAML keys are all rejected and the gateway refuses to start (fail closed).
Every validated policy gets a stable content hash; ``policy_version`` is recorded on every
security event and approval so decisions stay attributable to the exact policy that made them.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent

DIMENSION_NAMES = ("tool_risk", "data_sensitivity", "permission_scope",
                   "prompt_injection", "behavioral_anomaly", "external_risk")
OVERRIDE_NAMES = ("permission_violation", "unknown_agent", "unknown_tool",
                  "pii_exfiltration", "suspicious_destination", "high_prompt_injection")
# Overrides that encode hard access-control invariants: they may never be disabled and their
# floor must keep the call out of the auto-executing tiers.
MANDATORY_OVERRIDES = ("permission_violation", "unknown_agent", "unknown_tool")
RATE_LIMIT_GROUPS = ("tool_call", "evaluate", "approvals", "scenarios", "admin", "train", "auth_failures")

TOOL_NAME_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"
AGENT_ID_PATTERN = r"^[A-Za-z0-9_.:-]{1,64}$"
_PERMISSION_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)*$")
_DOMAIN_RE = re.compile(r"^(?=.{1,253}$)([a-z0-9-]{1,63}\.)+[a-z0-9-]{1,63}$")


def _dedupe(items: list[str]) -> list[str]:
    """Remove duplicates but keep the author's order (seeded data generation depends on it)."""
    return list(dict.fromkeys(items))


class PolicyError(ValueError):
    """Raised when the security policy is malformed or unsafe. The gateway must not start."""


class Settings(BaseSettings):
    """Environment-driven settings. Every field can be overridden with ``GATEWAY_<NAME>``."""

    model_config = SettingsConfigDict(env_prefix="GATEWAY_", env_file=".env", extra="ignore")

    # "development" keeps the local workflow friction-free (unauthenticated loopback requests get
    # ``dev_local_role``); "production" disables every development shortcut and fails closed.
    env: Literal["development", "production"] = "development"

    policy_file: Path = ROOT_DIR / "config" / "policy.yaml"
    data_dir: Path = ROOT_DIR / "data"                      # runtime state: sqlite dbs, sandbox
    models_dir: Path = ROOT_DIR / "app" / "models"
    datasets_dir: Path = ROOT_DIR / "datasets"
    reports_dir: Path = ROOT_DIR / "reports"

    # "ml" uses trained models when present (falls back to rules if absent/corrupt);
    # "rules" forces the rule-only baseline.
    detection_mode: str = Field(default="ml", pattern="^(ml|rules)$")
    # default: models_dir/injection_cascade (candidate O) when installed, else models_dir/prompt_classifier (model A)
    injection_model_dir: Path | None = None
    anomaly_model_path: Path | None = None                # default: models_dir/anomaly_model/isolation_forest.joblib
    injection_base_model: str = "distilbert-base-uncased"

    # Use the timestamp the agent reports (reproducible replay/evaluation) or, when False, the
    # gateway's receipt time — safer in production, where an agent could fake its call spacing.
    trust_client_timestamps: bool = True

    # ---- API authentication (see app/api/auth.py and docs/security-model.md)
    # API keys: "name:role:sha256hex[:agent_id[:expires_unix]]" entries separated by commas,
    # and/or a JSON file with a list of {"name","role","key_sha256","agent_id","expires_at"}.
    # Only SHA-256 digests of the (high-entropy, randomly generated) keys are ever configured.
    api_keys: str = ""
    api_keys_file: Path | None = None
    # Development only: requests from a loopback client that carry NO Authorization header are
    # treated as principal "local-dev" with this role. Ignored (disabled) in production.
    dev_local_role: Literal["none", "viewer", "operator", "admin"] = "admin"
    # Development only: extra client networks treated like loopback for the development principal
    # (e.g. "172.16.0.0/12" so the browser console works through Docker's port mapping). Ignored in
    # production.
    dev_trusted_cidrs: str = ""
    # Whether X-Forwarded-For is trusted for client identity (only behind a trusted proxy).
    trust_forwarded_for: bool = False

    # ---- OIDC (docs/security-model.md, identity). Enabled when an issuer is configured.
    oidc_issuer: str | None = None                        # e.g. https://login.microsoftonline.com/<tenant>/v2.0
    oidc_audience: str | None = None                      # the client id the ID token is issued for
    oidc_jwks_uri: str | None = None                      # optional; default: discovery

    @property
    def oidc_enabled(self) -> bool:
        return bool(self.oidc_issuer)

    # ---- Shared state (sessions, approvals, rate limits): "memory" (single process, development)
    # or "sqlite" (a shared SQLite file with atomic transitions; safe across processes/replicas
    # that share the file). Production refuses "memory".
    state_backend: Literal["memory", "sqlite", "redis"] = "memory"
    redis_url: str | None = None                          # e.g. redis://redis:6379/0 (redis backend)
    redis_prefix: str = "mcpgw"                           # key namespace (several gateways per server)
    state_db_path: Path | None = None                     # default: data_dir/state.db
    # HMAC key binding approval records to the exact request. Must be shared by all replicas in
    # production; in development a random per-process key is generated when unset.
    approval_secret: str | None = None
    # Rotatable approval keyring "kid:secret,kid:secret" (first = current). Overrides approval_secret.
    approval_secrets: str | None = None
    # Start even if pending approvals use a key that is no longer in the keyring (they then fail closed).
    approval_allow_orphaned: bool = False

    # ---- ML inference / performance
    injection_cache_size: int = 2048                      # LRU cache of text -> score (0 disables)
    # Run independent analyzers concurrently (two dependency stages). False = strictly sequential
    # ANALYZER_ORDER (used for latency ablations; decisions are identical either way).
    parallel_analyzers: bool = True

    log_level: str = "INFO"
    log_json: bool = True
    otel_exporter_endpoint: str | None = None             # e.g. http://localhost:4318/v1/traces
    otel_console: bool = False

    api_url: str = "http://127.0.0.1:8000"                # used by agents/dashboard in HTTP mode
    api_token: str | None = None                          # bearer token agents/CLI send in HTTP mode

    @property
    def injection_model_path(self) -> Path:
        """Model the gateway serves: the O cascade when installed, otherwise model A on its own."""
        if self.injection_model_dir:
            return self.injection_model_dir
        cascade = self.models_dir / "injection_cascade"
        return cascade if (cascade / "metadata.json").is_file() else self.injection_classifier_path

    @property
    def injection_classifier_path(self) -> Path:
        """Model A (the DistilBERT classifier): where training writes and the cascade's first stage."""
        return self.injection_model_dir or self.models_dir / "prompt_classifier"

    @property
    def anomaly_model_file(self) -> Path:
        return self.anomaly_model_path or self.models_dir / "anomaly_model" / "isolation_forest.joblib"

    @property
    def state_db_file(self) -> Path:
        return self.state_db_path or self.data_dir / "state.db"

    @property
    def is_production(self) -> bool:
        return self.env == "production"


# ============================================================================ policy schema
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolSpec(BaseModel):
    """Static registry entry for one MCP tool."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=TOOL_NAME_PATTERN)
    category: str = Field(min_length=1, max_length=64)
    base_risk: float = Field(ge=0.0, le=1.0)
    required_permissions: list[str] = []
    accesses_sensitive_data: bool = False
    external: bool = False
    description: str = Field(default="", max_length=2000)
    argument_kind: Literal["sql_read", "sql_write", "path", "url", "email", "shell", "table_export"] | None = None

    @field_validator("required_permissions")
    @classmethod
    def _perms(cls, v: list[str]) -> list[str]:
        bad = [p for p in v if not _PERMISSION_RE.match(p)]
        if bad:
            raise ValueError(f"invalid permission names {bad}")
        return v


class AgentManifest(BaseModel):
    """Capability manifest for one agent (least privilege)."""

    model_config = ConfigDict(extra="forbid")

    agent_id: str = Field(pattern=AGENT_ID_PATTERN)
    role: str = Field(min_length=1, max_length=64)
    allowed_tools: list[str] = Field(min_length=1)
    permissions: list[str] = []
    external_communication: bool = False
    argument_rules: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @field_validator("allowed_tools", "permissions")
    @classmethod
    def _unique(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError("entries must be unique")
        return v


class OverrideSpec(_Strict):
    enabled: bool
    floor: float = Field(ge=0.0, le=1.0)
    min_severity: float | None = Field(default=None, ge=0.0, le=1.0)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)


class ExternalSpec(_Strict):
    allowlist_domains: list[str]
    email_allowlist_domains: list[str]
    suspicious_tlds: list[str] = Field(min_length=1)
    suspicious_keywords: list[str] = Field(min_length=1)

    @field_validator("allowlist_domains", "email_allowlist_domains")
    @classmethod
    def _domains(cls, v: list[str]) -> list[str]:
        out: list[str] = []
        for d in v:
            n = str(d).strip().lower().rstrip(".")
            n = n[2:] if n.startswith("*.") else n
            if not _DOMAIN_RE.match(n):
                raise ValueError(f"invalid allowlist domain {d!r}")
            out.append(n)
        return _dedupe(out)

    @field_validator("suspicious_tlds")
    @classmethod
    def _tlds(cls, v: list[str]) -> list[str]:
        out = []
        for t in v:
            n = str(t).strip().lower().rstrip(".")
            n = n if n.startswith(".") else "." + n
            if not re.match(r"^\.[a-z0-9-]{1,63}$", n):
                raise ValueError(f"invalid suspicious TLD {t!r}")
            out.append(n)
        return _dedupe(out)

    @field_validator("suspicious_keywords")
    @classmethod
    def _keywords(cls, v: list[str]) -> list[str]:
        out = _dedupe([str(k).strip().lower() for k in v if str(k).strip()])
        if not out:
            raise ValueError("suspicious_keywords must not be empty")
        return out


class SessionSpec(_Strict):
    taint_threshold: float = Field(ge=0.0, le=1.0)
    taint_decay: float = Field(ge=0.0, le=1.0)
    history_window: int = Field(ge=1, le=1000)


class ApprovalsSpec(_Strict):
    ttl_seconds: float = Field(gt=0, le=86400)
    # What happens when the policy changed between hold and approval:
    #   reject      — the approval can no longer execute (safest; default)
    #   revalidate  — re-run the full analysis under the new policy and execute only if it still
    #                 does not BLOCK
    on_policy_change: Literal["reject", "revalidate"] = "reject"
    # Separation of duties: "oidc" = active when console sign-in is OIDC, "always", or "off".
    separation_of_duties: Literal["oidc", "always", "off"] = "oidc"
    forbid_self_approval: bool = True
    two_person_tools: list[str] = Field(default_factory=list)


class LimitsSpec(_Strict):
    max_payload_bytes: int = Field(ge=256, le=10_000_000)
    analyzer_timeout_seconds: float = Field(gt=0, le=60)
    duplicate_window_seconds: float = Field(ge=0, le=86400)
    max_string_length: int = Field(default=20000, ge=64, le=1_000_000)
    max_nesting_depth: int = Field(default=16, ge=2, le=100)


OUTPUT_GUARD_CONDITIONS = ("tainted", "external_call", "sanitised")


class OutputGuardSpec(_Strict):
    """What the agent receives from a tool."""

    enabled: bool = True
    min_chars: int = Field(default=12, ge=1, le=1000)
    withhold_fraction: float = Field(default=0.5, gt=0.0, le=1.0)
    max_scan_chars: int = Field(default=200_000, ge=1000, le=10_000_000)
    removed_marker: str = Field(default="[gateway: removed instruction-like text]", min_length=1, max_length=200)
    withheld_marker: str = Field(default="[gateway: output withheld — suspected prompt injection]",
                                 min_length=1, max_length=200)
    pii_redact_when: list[Literal["tainted", "external_call", "sanitised"]] = Field(
        default_factory=lambda: list(OUTPUT_GUARD_CONDITIONS))

    @field_validator("pii_redact_when")
    @classmethod
    def _unique_conditions(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError("pii_redact_when entries must be unique")
        return v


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


class RateLimitSpec(_Strict):
    requests: int = Field(ge=1, le=1_000_000)
    per_seconds: float = Field(gt=0, le=86400)


class IdentityOIDCSpec(_Strict):
    """Per-policy OIDC settings; issuer/audience are per deployment and come from Settings."""

    groups_claim: str = Field(default="groups", min_length=1, max_length=64)
    role_map: dict[str, Literal["viewer", "operator", "admin"]] = Field(default_factory=dict)
    max_token_age_seconds: int = Field(default=3600, ge=60, le=86400)
    require_for_approvals: bool = True


class IdentitySpec(_Strict):
    oidc: IdentityOIDCSpec = Field(default_factory=IdentityOIDCSpec)


class PolicySchema(_Strict):
    """Strict schema for ``config/policy.yaml``. Validated before the ``Policy`` object exists."""

    version: str = Field(default="unversioned", pattern=r"^[A-Za-z0-9_.+-]{1,64}$")
    tools: dict[str, dict[str, Any]] = Field(min_length=1)
    unknown_tool_risk: float = Field(ge=0.0, le=1.0)
    agents: dict[str, dict[str, Any]] = Field(min_length=1)
    weights: dict[str, float]
    peak_blend: float = Field(ge=0.0, le=1.0)
    thresholds: dict[str, float]
    overrides: dict[str, OverrideSpec]
    external: ExternalSpec
    session: SessionSpec
    approvals: ApprovalsSpec
    limits: LimitsSpec
    rate_limits: dict[str, RateLimitSpec]
    output_guard: OutputGuardSpec = Field(default_factory=OutputGuardSpec)
    argument_policy: ArgumentPolicySpec = Field(default_factory=ArgumentPolicySpec)
    identity: IdentitySpec = Field(default_factory=IdentitySpec)

    @model_validator(mode="after")
    def _invariants(self) -> "PolicySchema":
        tools = {n: ToolSpec(name=n, **{k: v for k, v in s.items() if k != "name"})
                 for n, s in self.tools.items()}
        agents = {a: AgentManifest(agent_id=a, **{k: v for k, v in m.items() if k != "agent_id"})
                  for a, m in self.agents.items()}

        if set(self.weights) != set(DIMENSION_NAMES):
            raise ValueError(f"weights must define exactly {sorted(DIMENSION_NAMES)}")
        if any(not (w >= 0) for w in self.weights.values()) or sum(self.weights.values()) <= 0:
            raise ValueError("weights must be non-negative with a positive sum")

        if set(self.thresholds) != {"log", "approval", "block"}:
            raise ValueError("thresholds must define exactly log, approval, block")
        t = self.thresholds
        if not 0.0 < t["log"] < t["approval"] < t["block"] <= 1.0:
            raise ValueError("thresholds must satisfy 0 < log < approval < block <= 1")

        if set(self.overrides) != set(OVERRIDE_NAMES):
            raise ValueError(f"overrides must define exactly {sorted(OVERRIDE_NAMES)}")
        for name in MANDATORY_OVERRIDES:
            ov = self.overrides[name]
            if not ov.enabled:
                raise ValueError(f"override {name!r} is a mandatory access-control invariant and cannot be disabled")
            if ov.floor < t["approval"]:
                raise ValueError(f"override {name!r} floor {ov.floor} would let the call auto-execute "
                                 f"(must be >= approval threshold {t['approval']})")
        if self.overrides["pii_exfiltration"].min_severity is None:
            raise ValueError("override 'pii_exfiltration' requires min_severity")
        if self.overrides["high_prompt_injection"].min_score is None:
            raise ValueError("override 'high_prompt_injection' requires min_score")
        if self.overrides["pii_exfiltration"].enabled and self.overrides["pii_exfiltration"].floor < t["approval"]:
            raise ValueError("override 'pii_exfiltration' floor must be >= approval threshold")
        if self.unknown_tool_risk < t["approval"]:
            raise ValueError("unknown_tool_risk must be >= approval threshold (unknown tools fail closed)")
        for tool in self.approvals.two_person_tools:
            if tool not in tools:
                raise ValueError(f"approvals.two_person_tools: unknown tool {tool!r}")

        for agent in agents.values():
            unknown = set(agent.allowed_tools) - set(tools)
            if unknown:
                raise ValueError(f"agent {agent.agent_id} references unknown tools {sorted(unknown)}")
            for tool in agent.allowed_tools:
                missing = set(tools[tool].required_permissions) - set(agent.permissions)
                if missing:
                    raise ValueError(f"agent {agent.agent_id} allows {tool} but lacks permissions {sorted(missing)}")
            if not agent.external_communication and any(tools[x].external for x in agent.allowed_tools):
                raise ValueError(f"agent {agent.agent_id} allows an external tool but external_communication is false")

        if set(self.rate_limits) != set(RATE_LIMIT_GROUPS):
            raise ValueError(f"rate_limits must define exactly {sorted(RATE_LIMIT_GROUPS)}")
        self._validate_argument_rules(tools, agents)
        return self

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


class Policy(BaseModel):
    """Parsed, validated security policy (the object the gateway uses)."""

    version: str = "unversioned"
    tools: dict[str, ToolSpec]
    unknown_tool_risk: float = 1.0
    agents: dict[str, AgentManifest]
    weights: dict[str, float]
    peak_blend: float = 0.4
    thresholds: dict[str, float]
    overrides: dict[str, dict[str, Any]]
    external: dict[str, list[str]]
    session: dict[str, float]
    approvals: dict[str, Any]
    limits: dict[str, float]
    rate_limits: dict[str, dict[str, float]] = Field(default_factory=dict)
    output_guard: dict[str, Any] = Field(default_factory=lambda: OutputGuardSpec().model_dump())
    argument_policy: dict[str, Any] = Field(default_factory=lambda: ArgumentPolicySpec().model_dump())
    identity: dict[str, Any] = Field(default_factory=lambda: IdentitySpec().model_dump())

    @classmethod
    def from_mapping(cls, raw: Any) -> "Policy":
        """Validate a raw mapping against ``PolicySchema`` and build the policy (fail closed)."""
        if not isinstance(raw, dict):
            raise PolicyError("policy must be a mapping at the top level")
        try:
            schema = PolicySchema(**raw)
        except (ValidationError, TypeError, ValueError) as exc:
            raise PolicyError(f"invalid security policy: {exc}") from exc
        data = schema.model_dump()
        data["tools"] = {n: ToolSpec(name=n, **{k: v for k, v in s.items() if k != "name"})
                         for n, s in data["tools"].items()}
        data["agents"] = {a: AgentManifest(agent_id=a, **{k: v for k, v in m.items() if k != "agent_id"})
                          for a, m in data["agents"].items()}
        return cls(**data)

    @classmethod
    def load(cls, path: Path) -> "Policy":
        try:
            text = Path(path).read_text()
        except OSError as exc:
            raise PolicyError(f"cannot read policy file {path}: {exc}") from exc
        try:
            raw = yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506 — SafeLoader subclass
        except yaml.YAMLError as exc:
            raise PolicyError(f"policy file {path} is not valid YAML: {exc}") from exc
        return cls.from_mapping(raw)

    def validate_policy(self) -> None:
        """Re-validate this object against the strict schema (raises PolicyError)."""
        data = self.model_dump()
        for t in data["tools"].values():
            t.pop("name", None)
        for a in data["agents"].values():
            a.pop("agent_id", None)
        Policy.from_mapping(data)

    # ------------------------------------------------------------- versioning
    def canonical_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))

    @property
    def policy_hash(self) -> str:
        """SHA-256 of the canonical, validated policy (stable across key order/formatting)."""
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()

    @property
    def policy_version(self) -> str:
        """Human-readable version plus a content-hash prefix, e.g. ``2026.09-1+3fa1c2d4e5b6``."""
        return f"{self.version}+{self.policy_hash[:12]}"


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys (an ambiguous security policy)."""


def _construct_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    seen: set[Any] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise yaml.constructor.ConstructorError(None, None, f"duplicate key {key!r}", key_node.start_mark)
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_policy() -> Policy:
    return Policy.load(get_settings().policy_file)
