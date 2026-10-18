"""Human-in-the-loop approval queue for HUMAN_APPROVAL_REQUIRED decisions.

This module owns the approval *records*; it has no execution path of its own. Executing an approved
call is done only by ``SecurityGateway.resolve_approval``, which re-validates the request first
(see docs/approval-security.md). Guarantees provided here:

* **Binding** — each record carries ``request_hash`` = HMAC-SHA256(secret, canonical JSON of the
  full original request). The raw request is stored encrypted in the state store; at approval time
  it is decrypted, re-hashed and compared in constant time, so a modified request (parameters, tool,
  agent, session, context) — or a record swapped onto another request — is detected.
* **Atomic lifecycle** — PENDING -> APPROVED | DENIED | EXPIRED through compare-and-set transitions
  in the state store. A second approval, an approval after expiry or after denial, and concurrent
  approvals from several replicas can never all succeed; exactly one transition wins.
* **Redaction** — records expose only redacted parameters; raw data is deleted on resolution/expiry.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from collections.abc import Callable
from typing import Any

from app.config import Policy
from app.gateway.keyring import DEFAULT_KID, Keyring
from app.gateway.state import StateStore
from app.mcp.schemas import ApprovalRecord, ApprovalStatus, ToolCallRequest

__all__ = ["ApprovalError", "ApprovalManager", "ApprovalRecord", "ApprovalStatus", "canonical_request"]

AuditHook = Callable[..., None]


class ApprovalError(Exception):
    """Approval API error with the HTTP status it maps to (404 missing, 409 conflict, 410 expired)."""

    def __init__(self, message: str, status_code: int, kind: str = "error") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.kind = kind


def canonical_request(req: ToolCallRequest) -> str:
    """Deterministic serialisation of every field that defines what would be executed and why."""
    return json.dumps(req.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


class ApprovalManager:
    def __init__(self, state: StateStore, ttl_seconds: float, secret: "Keyring | str",
                 audit: AuditHook | None = None) -> None:
        self.state = state
        self.ttl = float(ttl_seconds)
        self.keyring = Keyring.coerce(secret)
        self._audit = audit or (lambda *a, **k: None)

    # ------------------------------------------------------------------ hashing
    def request_hash(self, req: ToolCallRequest, kid: str | None = None) -> str:
        key = self.keyring.hmac_key(kid or self.keyring.current_kid)
        if key is None:
            raise ApprovalError(f"approval key {kid!r} is not in the keyring", 409, "unknown_key")
        return hmac.new(key, canonical_request(req).encode(), hashlib.sha256).hexdigest()

    def verify_hash(self, req: ToolCallRequest, expected: str, kid: str | None = None) -> bool:
        key = self.keyring.hmac_key(kid or DEFAULT_KID)
        if key is None:
            return False                                 # retired key: fail closed
        actual = hmac.new(key, canonical_request(req).encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(actual, expected)

    # ------------------------------------------------------------------ create
    def create(self, *, event_id: str, request: ToolCallRequest, redacted_params: dict[str, Any],
               risk_score: float, reasons: list[str], policy: Policy,
               scores: dict[str, float] | None = None, now: float | None = None,
               submitter: str | None = None, submitter_ids: list[str] | None = None,
               required_approvals: int = 1) -> ApprovalRecord:
        now = time.time() if now is None else now
        record = ApprovalRecord(
            event_id=event_id, request_id=request.request_id or "", request_hash=self.request_hash(request),
            key_id=self.keyring.current_kid,
            agent_id=request.agent_id, session_id=request.context.session_id, tool=request.tool,
            parameters=redacted_params, risk_score=risk_score, reasons=list(reasons),
            analyzer_scores=dict(scores or {}), policy_version=policy.policy_version,
            policy_hash=policy.policy_hash, created_at=now, expires_at=now + self.ttl,
            submitter=submitter, submitter_ids=sorted(submitter_ids or []),
            required_approvals=max(1, int(required_approvals)),
        )
        record.approvals_mac = self.approvals_mac(record, [])
        self.state.create_approval(record, canonical_request(request))
        self._audit("approval_requested", event_id=event_id, approval_id=record.approval_id,
                    tool=record.tool, agent_id=record.agent_id, session_id=record.session_id,
                    risk_score=risk_score, policy_version=record.policy_version,
                    expires_at=record.expires_at, required_approvals=record.required_approvals)
        return record

    # ------------------------------------------------------------------ approver list
    def approvals_mac(self, rec: ApprovalRecord, approvals: list[dict[str, Any]]) -> str | None:
        """HMAC over the separation-of-duties fields (submitter identities, required count, approver list), bound
        to the record and its request: a store edit to any of them fails closed."""
        key = self.keyring.hmac_key(rec.key_id or DEFAULT_KID)
        if key is None:
            return None
        body = json.dumps([rec.approval_id, rec.request_hash, sorted(rec.submitter_ids), rec.required_approvals,
                           [[a["principal"], sorted(a["ids"]), a["at"]] for a in approvals]],
                          sort_keys=True, separators=(",", ":"))
        return hmac.new(key, body.encode(), hashlib.sha256).hexdigest()

    def verify_approvals(self, rec: ApprovalRecord) -> bool:
        if rec.approvals_mac is None:
            # Only a record created before records carried a key id (and a MAC) may lack one.
            return rec.key_id is None and not rec.approvals and not rec.submitter_ids and rec.required_approvals == 1
        try:
            expected = self.approvals_mac(rec, rec.approvals)
        except (KeyError, TypeError):
            return False                                  # malformed entry: fail closed
        return expected is not None and rec.approvals_mac is not None and hmac.compare_digest(expected, rec.approvals_mac)

    def add_partial(self, approval_id: str, entry: dict[str, Any], now: float) -> str:
        """Record one approval of a multi-approver record without resolving it (atomic).
        Returns "added" | "duplicate" | "full" | "not_pending" | "expired" | "tampered"."""
        outcome = "not_pending"

        def fn(rec: ApprovalRecord) -> bool:
            nonlocal outcome
            if now >= rec.expires_at:
                outcome = "expired"
                return False
            if not self.verify_approvals(rec):
                outcome = "tampered"
                return False
            if any(set(a["ids"]) & set(entry["ids"]) for a in rec.approvals):
                outcome = "duplicate"
                return False
            if len(rec.approvals) >= rec.required_approvals - 1:
                outcome = "full"
                return False
            rec.approvals = [*rec.approvals, entry]
            rec.approvals_mac = self.approvals_mac(rec, rec.approvals)
            outcome = "added"
            return True

        if not self.state.update_pending(approval_id, fn) and outcome == "added":
            outcome = "not_pending"           # a retried store transaction found the record resolved
        return outcome

    # ------------------------------------------------------------------ read
    def expire_due(self, now: float | None = None) -> list[ApprovalRecord]:
        expired = self.state.expire_due(time.time() if now is None else now)
        for rec in expired:
            self._audit("approval_expired", principal="gateway", event_id=rec.event_id,
                        approval_id=rec.approval_id, tool=rec.tool, agent_id=rec.agent_id)
        return expired

    def list(self, status: ApprovalStatus | None = None) -> list[ApprovalRecord]:
        self.expire_due()
        items = self.state.list_approvals()
        if status:
            items = [i for i in items if i.status == status]
        return sorted(items, key=lambda i: i.created_at, reverse=True)

    def get(self, approval_id: str) -> ApprovalRecord:
        self.expire_due()
        rec = self.state.get_approval(approval_id)
        if rec is None:
            raise ApprovalError(f"approval '{approval_id}' not found", 404, "not_found")
        return rec

    def load_request(self, approval_id: str) -> ToolCallRequest | None:
        raw = self.state.get_raw_request(approval_id)
        if raw is None:
            return None
        try:
            return ToolCallRequest.model_validate_json(raw)
        except ValueError:
            return None

    # ------------------------------------------------------------------ transitions
    def transition(self, approval_id: str, to_status: ApprovalStatus, *, now: float,
                   decided_by: str | None, note: str | None, resolution: str,
                   extra: dict[str, Any] | None = None, guard: Any = None, mutate: Any = None) -> bool:
        ok = self.state.transition(approval_id, to_status, now=now, decided_by=decided_by, note=note,
                                   resolution=resolution, extra=extra, guard=guard, mutate=mutate)
        if ok:
            self.state.delete_raw_request(approval_id)
        return ok

    def record_result(self, approval_id: str, **fields: Any) -> None:
        self.state.update_approval_result(approval_id, **fields)

    def clear(self) -> None:
        self.state.clear()
