"""Common analyzer interface.

Every security dimension implements ``Analyzer.analyze(ctx) -> DimensionScore``.
Analyzers run in the order of ``DIMENSIONS``; ``ctx.prior`` holds the results of
analyzers that already ran (external_risk uses data_sensitivity and prompt_injection).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.config import AgentManifest, Policy, ToolSpec
from app.mcp.schemas import DimensionScore, HistoryEntry, ToolCallRequest


@dataclass
class SessionState:
    """Per-session state kept by the gateway."""

    history: list[HistoryEntry] = field(default_factory=list)
    injection_taint: float = 0.0     # decayed injection signal from earlier tool outputs
    pii_guard: bool = False          # sticky: once a session is risky, PII in tool results stays redacted


@dataclass
class AnalysisContext:
    request: ToolCallRequest
    policy: Policy
    tool_spec: ToolSpec | None                   # None => unknown tool
    manifest: AgentManifest | None               # None => unknown agent
    session: SessionState
    prior: dict[str, DimensionScore] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)


def clamp(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def flatten_text(value: Any, max_chars: int = 20000) -> str:
    """Flatten nested parameters into a single string for text-based detectors."""
    parts: list[str] = []

    def walk(v: Any) -> None:
        if isinstance(v, dict):
            for k, x in v.items():
                parts.append(str(k))
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif v is not None:
            parts.append(str(v))

    walk(value)
    return " ".join(parts)[:max_chars]


class Analyzer(ABC):
    name: str

    @abstractmethod
    def analyze(self, ctx: AnalysisContext) -> DimensionScore:
        """Return a score in [0,1] with human-readable reasons."""

    def warm_up(self) -> None:
        """Load any model eagerly so the first request is not charged for it (default: no-op)."""
