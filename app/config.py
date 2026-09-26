"""Runtime configuration.

Two layers:
  * ``Settings`` — environment variables (prefix ``GATEWAY_``) for paths, modes and runtime knobs.
  * ``Policy``   — the security policy loaded from ``config/policy.yaml`` (tool registry,
    agent manifests, weights, thresholds, overrides, allowlists).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Environment-driven settings. Every field can be overridden with ``GATEWAY_<NAME>``."""

    model_config = SettingsConfigDict(env_prefix="GATEWAY_", env_file=".env", extra="ignore")

    policy_file: Path = ROOT_DIR / "config" / "policy.yaml"
    data_dir: Path = ROOT_DIR / "data"                      # runtime state: sqlite dbs, sandbox
    models_dir: Path = ROOT_DIR / "app" / "models"
    datasets_dir: Path = ROOT_DIR / "datasets"
    reports_dir: Path = ROOT_DIR / "reports"

    # "ml" uses trained models when present (falls back to rules if absent/corrupt);
    # "rules" forces the rule-only baseline.
    detection_mode: str = Field(default="ml", pattern="^(ml|rules)$")
    injection_model_dir: Path | None = None               # default: models_dir/prompt_classifier
    anomaly_model_path: Path | None = None                # default: models_dir/anomaly_model/isolation_forest.joblib
    injection_base_model: str = "distilbert-base-uncased"

    # Use the timestamp the agent reports (reproducible replay/evaluation) or, when False, the
    # gateway's receipt time — safer in production, where an agent could fake its call spacing.
    trust_client_timestamps: bool = True

    log_level: str = "INFO"
    log_json: bool = True
    otel_exporter_endpoint: str | None = None             # e.g. http://localhost:4318/v1/traces
    otel_console: bool = False

    api_url: str = "http://127.0.0.1:8000"                # used by agents/dashboard in HTTP mode

    @property
    def injection_model_path(self) -> Path:
        return self.injection_model_dir or self.models_dir / "prompt_classifier"

    @property
    def anomaly_model_file(self) -> Path:
        return self.anomaly_model_path or self.models_dir / "anomaly_model" / "isolation_forest.joblib"


class ToolSpec(BaseModel):
    """Static registry entry for one MCP tool."""

    name: str
    category: str
    base_risk: float = Field(ge=0.0, le=1.0)
    required_permissions: list[str] = []
    accesses_sensitive_data: bool = False
    external: bool = False
    description: str = ""


class AgentManifest(BaseModel):
    """Capability manifest for one agent (least privilege)."""

    agent_id: str
    role: str
    allowed_tools: list[str]
    permissions: list[str] = []
    external_communication: bool = False


class Policy(BaseModel):
    """Parsed security policy."""

    tools: dict[str, ToolSpec]
    unknown_tool_risk: float = 1.0
    agents: dict[str, AgentManifest]
    weights: dict[str, float]
    peak_blend: float = 0.4
    thresholds: dict[str, float]
    overrides: dict[str, dict[str, Any]]
    external: dict[str, list[str]]
    session: dict[str, float]
    approvals: dict[str, float]
    limits: dict[str, float]

    @classmethod
    def load(cls, path: Path) -> "Policy":
        raw = yaml.safe_load(Path(path).read_text())
        raw["tools"] = {n: ToolSpec(name=n, **v) for n, v in raw["tools"].items()}
        raw["agents"] = {a: AgentManifest(agent_id=a, **v) for a, v in raw["agents"].items()}
        policy = cls(**raw)
        policy.validate_policy()
        return policy

    def validate_policy(self) -> None:
        """Reject inconsistent policies at startup (fail closed on bad config)."""
        dims = {"tool_risk", "data_sensitivity", "permission_scope",
                "prompt_injection", "behavioral_anomaly", "external_risk"}
        if set(self.weights) != dims:
            raise ValueError(f"weights must define exactly {sorted(dims)}")
        if any(w < 0 for w in self.weights.values()) or sum(self.weights.values()) <= 0:
            raise ValueError("weights must be non-negative with a positive sum")
        t = self.thresholds
        if not 0.0 < t["log"] < t["approval"] < t["block"] <= 1.0:
            raise ValueError("thresholds must satisfy 0 < log < approval < block <= 1")
        for agent in self.agents.values():
            unknown = set(agent.allowed_tools) - set(self.tools)
            if unknown:
                raise ValueError(f"agent {agent.agent_id} references unknown tools {sorted(unknown)}")


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_policy() -> Policy:
    return Policy.load(get_settings().policy_file)
