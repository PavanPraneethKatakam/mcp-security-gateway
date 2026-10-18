"""Shared data contracts between agents, the gateway, analyzers and the API."""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

DIMENSIONS: tuple[str, ...] = (
    "tool_risk",
    "data_sensitivity",
    "permission_scope",
    "prompt_injection",
    "behavioral_anomaly",
    "external_risk",
)


class Decision(str, Enum):
    ALLOW = "ALLOW"
    ALLOW_AND_LOG = "ALLOW_AND_LOG"
    HUMAN_APPROVAL_REQUIRED = "HUMAN_APPROVAL_REQUIRED"
    BLOCK = "BLOCK"


class ToolCallContext(BaseModel):
    """Optional context the agent runtime attaches to a call."""

    session_id: str | None = None
    user_task: str | None = None
    # Text returned by the previous tool call (scanned for indirect prompt injection).
    prior_tool_output: str | None = None
    # Tool description as presented to the agent (scanned for tool poisoning).
    tool_description: str | None = None
    timestamp: float | None = None


class ToolCallRequest(BaseModel):
    """Standardised MCP-like tool call submitted to the gateway."""

    request_id: str | None = None
    agent_id: str | None = None
    tool: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    context: ToolCallContext = Field(default_factory=ToolCallContext)


class DimensionScore(BaseModel):
    """Output of one security analyzer."""

    name: str
    score: float = Field(ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
    method: str = "rules"            # "rules" | "ml" | "fallback" | "error"
    latency_ms: float = 0.0


class HistoryEntry(BaseModel):
    """One past call in a session, used by the behavioural anomaly detector."""

    tool: str
    category: str
    timestamp: float = Field(default_factory=time.time)
    external: bool = False
    sensitive: bool = False
    permission_violation: bool = False


class RiskExplanation(BaseModel):
    final_score: float
    decision: Decision
    weighted_score: float
    peak_score: float
    overrides: list[str] = Field(default_factory=list)
    contributions: dict[str, float] = Field(default_factory=dict)   # w_i*s_i/sum(w)
    top_dimensions: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class SecurityEvent(BaseModel):
    """Audit record produced for every intercepted call. Parameters are redacted."""

    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    request_id: str
    trace_id: str | None = None
    timestamp: float = Field(default_factory=time.time)
    agent_id: str | None
    session_id: str | None = None
    tool: str
    parameters: dict[str, Any]
    scores: dict[str, float]
    dimension_details: dict[str, DimensionScore] = Field(default_factory=dict)
    composite_score: float
    decision: Decision
    explanation: RiskExplanation
    executed: bool = False
    tool_error: str | None = None
    approval_id: str | None = None
    latency_ms: float = 0.0
    detection_mode: str = "ml"
    policy_version: str | None = None       # version+hash of the policy that made the decision
    submitted_by: str | None = None         # authenticated principal that submitted the call (API)


class ApprovalStatus(str, Enum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    DENIED = "DENIED"
    EXPIRED = "EXPIRED"


class ApprovalRecord(BaseModel):
    """Immutable record of a call held for human approval.

    Identity fields (event/request/agent/session/tool, request_hash, policy) are fixed at creation;
    only the lifecycle fields change, and only through atomic PENDING -> terminal transitions.
    ``parameters`` are redacted; the raw request lives encrypted in the state store until resolution.
    """

    approval_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    event_id: str
    request_id: str
    request_hash: str                       # HMAC-SHA256 over the canonical original request
    key_id: str | None = None               # approval keyring kid that signed request_hash (None = "default")
    agent_id: str | None
    session_id: str | None = None
    tool: str
    parameters: dict[str, Any]              # redacted
    risk_score: float
    decision: Decision = Decision.HUMAN_APPROVAL_REQUIRED
    reasons: list[str]
    analyzer_scores: dict[str, float] = Field(default_factory=dict)
    policy_version: str
    policy_hash: str
    # Separation of duties (fixed at creation, except the HMAC-protected approver list).
    submitter: str | None = None                        # display name of the person/key that submitted
    submitter_ids: list[str] = Field(default_factory=list)
    required_approvals: int = 1
    approvals: list[dict[str, Any]] = Field(default_factory=list)   # {"principal", "ids", "at"}
    approvals_mac: str | None = None
    created_at: float = Field(default_factory=time.time)
    expires_at: float
    status: ApprovalStatus = ApprovalStatus.PENDING
    decided_at: float | None = None
    decided_by: str | None = None           # authenticated principal, never a client-supplied name
    note: str | None = None
    resolution: str | None = None           # approved | denied | expired | revalidation_failed: ...
    revalidation: dict[str, Any] | None = None
    executed: bool = False
    tool_result: Any | None = None
    tool_error: str | None = None


class GatewayResponse(BaseModel):
    decision: Decision
    risk_score: float
    event_id: str
    request_id: str
    reasons: list[str]
    scores: dict[str, float]
    tool_result: Any | None = None
    approval_id: str | None = None
    error: str | None = None
    output_actions: list[str] = Field(default_factory=list)   # what the output guard changed, e.g. "sanitised:1"
