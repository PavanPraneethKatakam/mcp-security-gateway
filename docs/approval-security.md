# Approval security

A call scored in the `HUMAN_APPROVAL_REQUIRED` band (`[0.70, 0.90)` with the shipped policy) is
**held**, not executed. This document describes how the hold/approve path is protected so that an
approval can never become a way around the gateway.

Status legend: **IMPLEMENTED** (in code, covered by tests) · **EVALUATED** (measured by a script) ·
**LIMITATION** (known gap, stated honestly).

## 1. Threats to the approval path

| Threat | Example | Control |
|---|---|---|
| Replay / double approval | an operator (or a script) approves the same id twice; two replicas approve concurrently | atomic compare-and-set `PENDING → APPROVED` in the state store; losers get 409 and an `approval_replay_attempt` audit record |
| Approval after expiry | approve a request that was held 20 minutes ago | lazy expiry transitions to `EXPIRED` (audited); `APPROVED` transition itself refuses `now >= expires_at` |
| Request mutation | the held request is modified between hold and approval (parameters, tool, agent, session, context) | HMAC-SHA256 `request_hash` over the canonical original request, recomputed and compared in constant time before execution |
| Approval reuse on another request | swap approval ids, or move another request's (validly encrypted) data under an approval record | the hash binds the record to exactly one request; an optional `request_hash` in the approve body binds the reviewer's decision to the request they inspected |
| Policy drift | the policy changed while the call waited (a tool was removed from a manifest, thresholds changed) | each record stores `policy_version` + `policy_hash`; `approvals.on_policy_change: reject` (default) refuses, `revalidate` re-analyses under the new policy |
| State change | the session became tainted, or the situation now warrants a BLOCK | the full six-analyzer analysis is re-run at approval time; a fresh `BLOCK` refuses execution |
| Identity spoofing of the reviewer | a client sends `"reviewer": "alice"` | `decided_by` is always the authenticated principal; the client label is kept only as a note |
| Leakage of the held data | raw parameters in logs, audit records or the API | records expose redacted parameters only; the raw request is encrypted at rest and deleted on resolution/expiry |

## 2. Lifecycle — IMPLEMENTED

```
                    ┌──────────► APPROVED  (revalidation passed, executed exactly once)
PENDING ────────────┼──────────► DENIED    (reviewer denied, or revalidation failed)
   (TTL 900 s)      └──────────► EXPIRED   (TTL elapsed; lazy, audited)
```

All three transitions are terminal. Every transition is a **compare-and-set** on `status = PENDING`
(`StateStore.transition`): in the SQLite backend it is an `UPDATE … WHERE approval_id = ? AND
status = 'PENDING'` inside `BEGIN IMMEDIATE`, so across threads, processes and replicas exactly one
caller can win. `APPROVED → APPROVED`, `DENIED → APPROVED`, `EXPIRED → APPROVED` and any other second
transition return `False` and surface as HTTP 409 (410 for expired).

## 3. The approval record — IMPLEMENTED

`ApprovalRecord` (`app/mcp/schemas.py`) carries:

| Field | Purpose |
|---|---|
| `approval_id`, `event_id`, `request_id` | attribution to the original decision event |
| `request_hash` | HMAC-SHA256(key, canonical JSON of the full `ToolCallRequest`) |
| `agent_id`, `session_id`, `tool` | identity binding, compared with the decrypted request |
| `risk_score`, `decision`, `reasons`, `analyzer_scores` | why it was held (redacted text only) |
| `policy_version`, `policy_hash` | the policy that made the decision |
| `created_at`, `expires_at`, `status` | lifecycle |
| `decided_at`, `decided_by`, `note`, `resolution` | who resolved it and how (`approved`, `denied`, `expired`, `revalidation_failed: …`) |
| `revalidation` | the re-analysis result at approval time (decision, score, overrides, per-dimension scores) |
| `executed`, `tool_result`, `tool_error` | outcome |

The raw request is stored separately in the state store, encrypted with Fernet (AES-128-CBC +
HMAC-SHA256) under a key derived from `GATEWAY_APPROVAL_SECRET`. Undecryptable or tampered ciphertext
is treated as missing (fail closed).

## 4. Approval-time checks (in order) — IMPLEMENTED

`SecurityGateway.resolve_approval` → `_revalidate` (`app/gateway/gateway.py`):

1. record exists (404) · status is `PENDING` (409 / 410, audited as a replay attempt) · not expired
2. decrypt the held request (missing / undecryptable → fail)
3. recompute the HMAC and compare in constant time with `request_hash` (any mutation → fail)
4. optional reviewer binding: `request_hash` in the approve body must equal the record's
5. identity binding: agent, tool, session and request id of the decrypted request equal the record
6. the tool is still registered; the agent still exists and the tool is still in its manifest
7. policy binding: `policy_hash` equals the current policy, or `on_policy_change: revalidate`
8. **full re-analysis** of the held request under the current policy and the session's current state
9. a fresh `BLOCK` refuses execution
10. atomic `PENDING → APPROVED`; only the winner executes, through the same MCP executor, once
11. the tool output is scanned for injection; if tainted, the originating session is tainted

Any failure transitions the record to `DENIED` with `resolution = "revalidation_failed: <reason>"`,
writes an `approval_revalidation_failed` audit record and an annotation on the decision event, and
returns 409. The tool is not executed.

## 5. Audit trail — IMPLEMENTED

Append-only, hash-chained `audit_log` records (`app/gateway/store.py`): `approval_requested`,
`approval_approved`, `approval_denied`, `approval_expired`, `approval_revalidation_failed`,
`approval_replay_attempt`. Records carry ids, tool, agent, principal and scores — never raw
parameters. The original decision event is never rewritten; approval outcomes are appended as
`event_annotations` and merged on read, so `GET /events` still shows `executed` and the reviewer
reason. `GET /audit/verify` recomputes all hash chains.

## 6. Tests — IMPLEMENTED

`tests/security/test_approval_security.py` and `tests/integration/test_approval.py` cover: execute
exactly once, replay after approve/deny/expiry, expired approval never executes, every mutation class
(parameters benign and malicious, URL, tool, agent, session, context), corrupted ciphertext, reuse on
another request, reviewer hash binding, policy change (reject and revalidate modes), manifest change,
state change that now blocks, concurrent double approval in one process, two replicas sharing a SQLite
state file, CAS unit tests for both backends, production refusing in-memory state and a missing
secret, and that the audit trail contains no raw data. Every refusal asserts the executor was never
called. The suite was mutation-checked: disabling the HMAC comparison or the CAS guard makes it fail.

## 7. Limitations

- **LIMITATION** — the raw request must be kept (encrypted) until resolution; an attacker with both the
  state file *and* `GATEWAY_APPROVAL_SECRET` can read held requests. Keep the secret out of the state
  volume (environment / secret manager).
- **LIMITATION** — re-analysis uses the session state *at approval time*; if the anomaly model's
  window moved on, the revalidated anomaly score can differ from the original (by design — it reflects
  the current situation). The original scores remain in the record and the event.
- **LIMITATION** — an operator can still approve a genuinely dangerous but non-BLOCK call; the human
  is the control for that band. Operators are authenticated and every decision is attributable.
- **LIMITATION** — the in-memory backend is single-process; production refuses it and requires
  `GATEWAY_STATE_BACKEND=sqlite` (processes on one host / shared volume) or `redis` (several hosts;
  the transition is a `WATCH`/`MULTI` compare-and-set, tested with two replicas racing on one approval).
