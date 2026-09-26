"""Human-in-the-loop approval queue for HUMAN_APPROVAL_REQUIRED decisions.

Pending requests expose only redacted parameters. The raw request is held in memory only,
so it can be executed if a human approves it before expiry; it is never persisted or logged.
"""

from __future__ import annotations

import threading
import time
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from app.mcp.schemas import ToolCallRequest


class ApprovalStatus(str, Enum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    DENIED = "DENIED"
    EXPIRED = "EXPIRED"


class ApprovalRequest(BaseModel):
    approval_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    event_id: str
    request_id: str
    agent_id: str | None
    tool: str
    parameters: dict[str, Any]          # redacted
    risk_score: float
    reasons: list[str]
    created_at: float = Field(default_factory=time.time)
    expires_at: float
    status: ApprovalStatus = ApprovalStatus.PENDING
    decided_at: float | None = None
    decided_by: str | None = None
    note: str | None = None
    tool_result: Any | None = None
    tool_error: str | None = None


class ApprovalError(Exception):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class ApprovalManager:
    def __init__(self, ttl_seconds: float) -> None:
        self.ttl = ttl_seconds
        self._items: dict[str, ApprovalRequest] = {}
        self._raw: dict[str, ToolCallRequest] = {}
        self._lock = threading.Lock()

    def create(self, *, event_id: str, request: ToolCallRequest, redacted_params: dict[str, Any],
               risk_score: float, reasons: list[str], now: float | None = None) -> ApprovalRequest:
        now = time.time() if now is None else now
        item = ApprovalRequest(
            event_id=event_id, request_id=request.request_id or "", agent_id=request.agent_id,
            tool=request.tool, parameters=redacted_params, risk_score=risk_score, reasons=reasons,
            created_at=now, expires_at=now + self.ttl,
        )
        with self._lock:
            self._items[item.approval_id] = item
            self._raw[item.approval_id] = request
        return item

    def _expire(self, now: float) -> None:
        for aid, item in self._items.items():
            if item.status == ApprovalStatus.PENDING and now >= item.expires_at:
                item.status = ApprovalStatus.EXPIRED
                item.decided_at = now
                self._raw.pop(aid, None)

    def list(self, status: ApprovalStatus | None = None) -> list[ApprovalRequest]:
        with self._lock:
            self._expire(time.time())
            items = list(self._items.values())
        if status:
            items = [i for i in items if i.status == status]
        return sorted(items, key=lambda i: i.created_at, reverse=True)

    def get(self, approval_id: str) -> ApprovalRequest:
        with self._lock:
            self._expire(time.time())
            item = self._items.get(approval_id)
        if item is None:
            raise ApprovalError(f"approval '{approval_id}' not found", 404)
        return item

    def resolve(self, approval_id: str, approve: bool, reviewer: str | None = None,
                note: str | None = None) -> tuple[ApprovalRequest, ToolCallRequest | None]:
        """Mark a pending approval approved/denied. Returns the raw request when approved."""
        with self._lock:
            now = time.time()
            self._expire(now)
            item = self._items.get(approval_id)
            if item is None:
                raise ApprovalError(f"approval '{approval_id}' not found", 404)
            if item.status == ApprovalStatus.EXPIRED:
                raise ApprovalError(f"approval '{approval_id}' expired at {item.expires_at:.0f}", 410)
            if item.status != ApprovalStatus.PENDING:
                raise ApprovalError(f"approval '{approval_id}' already {item.status.value}", 409)
            item.status = ApprovalStatus.APPROVED if approve else ApprovalStatus.DENIED
            item.decided_at = now
            item.decided_by = reviewer
            item.note = note
            raw = self._raw.pop(approval_id, None)
        return item, (raw if approve else None)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._raw.clear()
