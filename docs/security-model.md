# Security model

How the gateway protects itself and its callers: identity, authorization, abuse limits, the policy
control plane, fail-closed behaviour, state and audit. The detection pipeline (six analyzers,
scoring, decisions) is described in `docs/architecture.md`; the human-approval path in
`docs/approval-security.md`; attacks and residual risk in `docs/threat-model.md`.

Status legend: **IMPLEMENTED** · **EVALUATED** · **LIMITATION**.

## 1. Environments — IMPLEMENTED

`GATEWAY_ENV` selects `development` (default) or `production`.

| Behaviour | development | production |
|---|---|---|
| Unauthenticated loopback requests | allowed as principal `local-dev` with `GATEWAY_DEV_LOCAL_ROLE` (default `admin`) so `python -m uvicorn app.main:app --reload` + the web console work unchanged | refused (401) |
| `GATEWAY_DEV_TRUSTED_CIDRS` | extra networks treated like loopback (e.g. Docker bridge) | ignored |
| API keys | optional | **required** — startup fails without at least one |
| `GATEWAY_APPROVAL_SECRET` | random per process if unset | **required**, ≥ 32 characters, shared by replicas |
| `GATEWAY_STATE_BACKEND=memory` | allowed | **refused** — use `sqlite` |

A request that carries an `Authorization` header is always verified; a wrong key never falls back
to the development principal. A request with `X-Forwarded-For` is never treated as local.

## 2. Authentication — IMPLEMENTED

- Bearer API keys: `Authorization: Bearer <key>`. Keys are random 256-bit tokens from
  `python scripts/create_api_key.py --name NAME --role ROLE [--agent-id ID] [--days N]`, printed once.
- The gateway stores **only SHA-256 digests** (`GATEWAY_API_KEYS=name:role:sha256[:agent_id[:expires_unix]]`
  and/or `GATEWAY_API_KEYS_FILE`, a JSON list). Plaintext keys in configuration are rejected at startup.
  A fast hash is appropriate for random high-entropy tokens; slow password hashing (bcrypt/argon2)
  is for low-entropy human passwords, which this API does not accept.
- Lookup compares digests with `hmac.compare_digest` and always scans every configured key.
- Optional expiry per key (`expired credentials` → 401).
- Malformed headers (wrong scheme, empty/oversized/illegal-character tokens, extra fields) → 401 with
  `WWW-Authenticate: Bearer`.
- Failures are counted (`security.auth_failure`), throttled per client address (`rate_limits.auth_failures`)
  and written to the audit log with the reason, path and client — **never the credential**.
- **Key lifecycle.** File entries may carry `owner` (an OIDC `sub` or e-mail: the person responsible) and
  `not_before` (overlap windows during rotation). `GATEWAY_API_KEYS_FILE` is re-read when it changes (checked at most
  every 5 s); a file that fails to parse keeps the previous keys (`config_reload_failed`, fail safe). Keys expiring
  within 14 days raise `credential_expiring`. Rotation: `scripts/rotate_secret.py`, `docs/operations-rotation.md`.
- **OIDC ID tokens** (`app/api/oidc.py`, enabled when `GATEWAY_OIDC_ISSUER` is set; audience
  `GATEWAY_OIDC_AUDIENCE`). A bearer token that is a JWT (three base64url segments, JSON header with `alg`, ≤ 8 KB)
  is verified as an ID token and **never retried as an API key**; API keys keep the 512-character limit.
  Only `RS256`, `ES256`, `PS256` (`none` and every `HS*` are rejected before a key is chosen, so no key
  confusion); `kid` required; keys from the provider's JWKS (discovery or `GATEWAY_OIDC_JWKS_URI`), cached; an
  unknown `kid` refreshes the set at most once per 60 s. Claims: `iss` exact, `aud` contains the client id,
  `exp`/`nbf`/`iat` with 60 s leeway, `sub` required, token age ≤ `identity.oidc.max_token_age_seconds`. JWKS
  outage: 503 with an empty cache (fail closed), cached keys keep working otherwise (PyJWT; no custom crypto).
  The `email` claim is used only when `email_verified` is `true` (many IdPs let users edit their e-mail); otherwise
  the person is identified and named by `sub`. Key `owner` values should therefore be `sub`s where the IdP does
  not assert verified e-mails (Entra ID sends no `email_verified`).

## 3. Authorization — IMPLEMENTED

Roles: `viewer < operator < admin` (hierarchical) and `agent` (separate).

| Route | viewer | operator | admin | agent |
|---|---|---|---|---|
| `GET /healthz`, `GET /ui/`, `GET /` | public | public | public | public |
| `GET /health /events /events/{id} /risk/explain/{id} /metrics /approvals /scenarios /audit/log /audit/verify /evaluation/summary /train/{job}` | ✓ | ✓ | ✓ | – |
| `POST /tool-call`, `POST /evaluate` | – | ✓ | ✓ | ✓ |
| `POST /approvals/{id}/approve`, `/deny`, `POST /scenarios/{name}` | – | ✓ | ✓ | – |
| `POST /admin/reset`, `POST /train/anomaly`, `POST /train/injection` | – | – | ✓ | – |

- **Agent identity comes from the credential.** An `agent` key bound to `agent_id` may only submit calls
  as that agent (403 otherwise); if the body omits `agent_id` it is filled from the key. Capabilities
  always come from `config/policy.yaml`, never from the request.
- **Attribution.** Every event records `submitted_by` (the authenticated principal); approvals record
  `decided_by` = the principal. Authorization failures are audited (`authz_failure`).
- **OIDC roles.** `identity.oidc.role_map` in `config/policy.yaml` maps IdP groups (claim
  `identity.oidc.groups_claim`) to `viewer`/`operator`/`admin`; the highest mapped role wins; a token with no mapped
  group is refused (403, audited `authz_failure` reason `no_role`, not counted as an authentication failure). OIDC
  can never grant `agent` (rejected by the policy schema). An OIDC principal is named by e-mail (or `sub`).
- **Identities** used for separation of duties: `sub:<sub>` and `email:<email>` for OIDC, `key:<name>` for an API
  key plus its `owner` (`email:`/`sub:`), `dev:local-dev` for the development principal.

## 3b. Separation of duties — IMPLEMENTED

`approvals.separation_of_duties` (`oidc` shipped: active when OIDC is configured; `always`; `off`).

- **No self-approval.** Each held call records its submitter identities. An approve *or deny* by a principal sharing
  any identity with the submitter — the same person, or the owner of the agent key that submitted it — is refused
  (403, `self_approval_attempt` audited, record unchanged).
- **Two-person tools.** `approvals.two_person_tools` (shipped: `shell_command`, `database_update`, `export_data`) need
  two distinct approvers: the first approval is recorded and the record stays PENDING (nothing executes); the same
  principal again → 409; a second, different principal → revalidation and execution; any deny ends the record;
  expiry applies to the whole record (an offline second approver means the call expires, never executes).
- **Approvals by people.** With OIDC configured and `identity.oidc.require_for_approvals: true`, approve/deny by a
  non-OIDC principal (an API key) → 403.
- **Atomicity.** Partial approvals use `StateStore.update_pending` and the final approval a guarded compare-and-set
  in the memory, SQLite and Redis backends: concurrent approvals from several replicas give exactly one APPROVED
  transition and never two entries for one principal (tested across two Redis-backed replicas).
- **Integrity.** The separation-of-duties fields are protected by `approvals_mac` = HMAC(approval key, approval id,
  request hash, submitter identities, required approvals, approvers), set at creation and on every approval; a
  record whose fields were edited in the state store fails closed on approve or deny (DENIED,
  `revalidation_failed`).
- With separation of duties inactive (the Basic-Auth stack, development) the flow is unchanged: one approval by any
  operator, and every record still lists its approver.

## 3c. Secret rotation — IMPLEMENTED

Runbook: `docs/operations-rotation.md`. Approval keyring `GATEWAY_APPROVAL_SECRETS="kid:secret,..."` (first =
current; records carry their `key_id`; old keys keep verifying and decrypting; startup refuses pending approvals
whose key was removed unless `GATEWAY_APPROVAL_ALLOW_ORPHANED=true`; `approval_keyring_loaded` audits kid names
only). `GATEWAY_APPROVAL_SECRET` still works as keyring entry `default`. API keys: new name + overlap + retire, hot
reload. Redis: ACL user `gateway` (no admin commands) with dual passwords set by the rotation-only user `ops`.
OIDC client secret: Docker secret file; cookie secret: rotating it signs everyone out once.

## 3a. Argument policy — IMPLEMENTED

Least privilege extends from *which tool* to *what the tool is used for*. Each tool in the registry declares an
`argument_kind` (`sql_read`, `sql_write`, `path`, `url`, `email`, `shell`, `table_export`), and each agent manifest
carries typed `argument_rules` per tool.

- **SQL by compilation.** The statement is compiled with `EXPLAIN` against a schema-only in-memory copy of the
  tool database (`config/schema.sql`); SQLite's authorizer reports every table, column and operation, including
  subqueries, CTEs, `SELECT *` and `sqlite_master`. Nothing executes. Anything that is not a single statement
  with row access (ATTACH, PRAGMA, DDL, VACUUM, …) or does not compile is a violation. The gateway and the
  database cannot disagree about what a statement means.
- **Other kinds:** normalised path globs (no `..`, absolute paths, backslashes or percent-encoding); URL scheme,
  method and IDNA host with no userinfo and only default ports; strictly parsed email recipients per domain with
  a recipient cap; shell program names after rejecting metacharacters; export table and denied columns.
- **Outcome:** a violation scores the permission dimension 1.0 (`argument_violation`) and triggers the
  `permission_violation` override (BLOCK under the shipped floor). Approval revalidation re-runs it.
- **Coverage is validated:** the policy fails to load if any agent is granted a tool with
  `base_risk ≥ argument_policy.require_rules_at` (0.5) without rules, if a rule names an ungranted tool, an
  unknown table or column, or if the schema file is missing.

**LIMITATION** — rows and values are not constrained, and SQL semantics are exact for SQLite only.

## 4. Rate limiting — IMPLEMENTED

Token buckets in the state store (`StateStore.take_token`), configured in `policy.yaml → rate_limits`,
keyed by principal (and by client address for `auth_failures`):

| Group | Routes | Shipped limit |
|---|---|---|
| `tool_call` | `POST /tool-call` | 600 / 60 s |
| `evaluate` | `POST /evaluate` | 600 / 60 s |
| `approvals` | approve / deny | 60 / 60 s |
| `scenarios` | `POST /scenarios/{name}` | 60 / 60 s |
| `admin` | `POST /admin/reset` | 10 / 60 s |
| `train` | `POST /train/*` | 3 / 300 s |
| `auth_failures` | any failed authentication | 20 / 60 s per client |

Exceeding a bucket returns **429** with `Retry-After`. Read endpoints (the console polls every 3 s)
are not rate-limited. `POST /admin/reset` does **not** reset rate-limit buckets — a reset must not
reset its own limit (a bug found and fixed by the test suite).

**LIMITATION** — with the in-memory backend buckets are per process; with SQLite they are shared by
every process using the same file.

## 5. Request limits and input validation — IMPLEMENTED

- Body size: `2 × limits.max_payload_bytes` enforced in ASGI middleware *before* parsing, including
  chunked bodies without `Content-Length` (read at most the limit, then 413).
- Per request (`SecurityGateway._validate`): tool name `^[a-z][a-z0-9_]{0,63}$`; agent, session and
  request ids from a safe character set; serialized size ≤ `max_payload_bytes`; nesting depth ≤
  `max_nesting_depth`; every string ≤ `max_string_length`; finite timestamps. Failure → `BLOCK`
  before analysis, recorded with parameters replaced by `{"_redacted": "rejected request"}`.
- Pydantic schema errors → 422 with `"decision": "BLOCK"`; nothing executes.
- Duplicate `request_id` within `duplicate_window_seconds` is claimed atomically in the state store:
  the original decision is returned without re-executing; a duplicate that arrives while the original
  is in flight gets `BLOCK` ("in flight; not executed").
- Response headers: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`, `Cache-Control: no-store` on data routes.

## 6. The policy is a control plane — IMPLEMENTED

`config/policy.yaml` is validated by `PolicySchema` (`app/config.py`) before the gateway exists:

- unknown keys anywhere, wrong types, NaN, out-of-range values → rejected
- exactly the six weight dimensions, non-negative, positive sum; `0 < log < approval < block ≤ 1`
- tools: valid names/permissions/categories, `base_risk ∈ [0,1]`
- manifests: only registered tools, unique entries, every allowed tool's `required_permissions` held,
  no external tool unless `external_communication: true`
- **safety invariants**: `permission_violation`, `unknown_agent`, `unknown_tool` overrides cannot be
  disabled and their floors (and `pii_exfiltration`'s) must be ≥ the approval threshold;
  `unknown_tool_risk` ≥ approval threshold
- allowlists normalised (lower-case, trailing dot, `*.` prefix, duplicates) with author order kept
- rate limits for exactly the defined groups; limits/timeouts in safe ranges
- YAML: safe loader only (no Python tags), **duplicate keys rejected**, top level must be a mapping

A malformed policy raises `PolicyError` and the API does not start (fail closed). The validated policy
has a stable `policy_hash` (SHA-256 of canonical JSON) and `policy_version` (`version+hash[:12]`),
recorded on every event, approval and `/health`.

## 7. Fail-closed summary — IMPLEMENTED

| Condition | Result |
|---|---|
| malformed / oversized / deeply nested request, invalid identifiers | BLOCK before analysis |
| unknown tool / unknown or missing agent / tool outside manifest | permission score 1.0 + override floor 0.90 → BLOCK |
| analyzer exception or timeout (`limits.analyzer_timeout_seconds`) | that dimension scores 1.0, method `error`, counted as `fail_closed` |
| ML model missing or corrupt | analyzer falls back to rules (`method: fallback`, counted as `model_failure`) |
| obfuscated or malformed destination URL | treated as suspicious → override floor 0.70 |
| approval whose request, identity or policy changed, or that now scores BLOCK | not executed |
| undecryptable held request | not executed |
| invalid policy / production without keys, secret or shared state | service does not start |

## 8. State — IMPLEMENTED

`StateStore` (`app/gateway/state.py`) holds sessions (history, injection taint), approvals and their
encrypted raw requests, duplicate-request claims and rate-limit buckets. Backends:
`InMemoryStateStore` (development, single process), `SQLiteStateStore` (WAL; every
read-modify-write in `BEGIN IMMEDIATE`; approval transitions are CAS updates; several processes on one
host) and `RedisStateStore` (several hosts; optimistic `WATCH`/`MULTI` transactions retried on conflict,
`SET NX PX` duplicate claims, key prefix per gateway; `GATEWAY_STATE_BACKEND=redis`, `GATEWAY_REDIS_URL`). Session updates are
atomic merges (append history entry, decay/raise taint), so concurrent calls from several processes
cannot lose history. Calls in one session are serialised within a process; different sessions run
concurrently.

**LIMITATION** — across processes, the anomaly analysis of two *simultaneous* calls in the same
session may each see the history before the other's entry (both entries are recorded).

## 7a. Injection-detection canonicalisation — IMPLEMENTED, EVALUATED

`canonicalise()` (`app/security/canonical.py`) runs on every text the injection detector scores (analyzer
channels and output-guard segments). Canonical text: default-ignorable characters (zero-width, bidi, tag block, variation selectors; Hangul fillers become spaces) and lone surrogates removed, NFKC, letter-spaced runs
joined, lookalike letters from non-Latin scripts mapped to ASCII inside words that also contain ASCII letters
(table from Unicode `confusables.txt` 15.1.0, 1,128 entries, never accented Latin). Variants: a de-leeted copy
(only when ≥ 2 word-sized mixed tokens) and decoded payloads — base64/base64url, hex, percent, HTML entities, `\u`
escapes, Unicode tag characters ("ASCII smuggling") — kept only if they decode to plausible UTF-8 text. All base64
payloads form one variant (likewise hex); percent/entity/`\u` decoding is one in-place variant charged by decoded span
length. Limits: depth ≤ 2, decoded size ≤ min(4 × input, 16 KB); a payload too large for the remaining budget is
skipped (recorded as `decode_limit`), never an error, and does not stop later payloads from being decoded. A model
error on one text falls back to rules for that text only. Scores are the
maximum over variants; obfuscation adds a 0.20 noisy-OR term only to an existing rule signal. Cost: 0.14 ms p95 per
text. Evidence: `reports/detection_quality_check.md`.

**LIMITATION** — text written entirely in a non-Latin script is not mapped, and obfuscations outside this set
(tab/NBSP letter spacing, other leetspeak alphabets) are only partly undone (see "Unseen obfuscations" in
`reports/evaluation_extended.md`).

## 8a. Output guard — IMPLEMENTED

`OutputGuard` (`app/gateway/output_guard.py`) runs after a tool executed and before its result is
returned, on direct calls and on approved calls.

- **Injection.** Natural-language strings in the result are split into exact, non-overlapping sentence
  segments and scored in one batch by the injection detector. Segments ≥ `session.taint_threshold` are
  replaced by `[gateway: removed instruction-like text]`; a string is withheld when more than
  `withhold_fraction` of it would be removed, when the result's text exceeds `max_scan_chars`, or when
  the whole output scores as injection but no segment does.
- **PII.** Once a session is risky (`pii_redact_when`: tainted, external call executed, output
  sanitised), results are passed through the DLP redactor. `SessionState.pii_guard` is sticky across
  all state backends.
- **Fail closed.** A guard error or timeout withholds every string (`withheld:error`, metric
  `output_guard_error`).
- **Audit.** The event gets an `output_guard` annotation with counts, PII types and the SHA-256 of the
  original result — never the removed text. Responses carry `output_actions`. Metrics:
  `output_sanitised`, `output_withheld`, `output_pii_redacted`.
- Decisions and risk scores are unaffected.

**LIMITATION** — the guard inherits the classifier's false positives: benign text that discusses
injection may have segments removed (visible through the marker).

## 9. Audit and telemetry — IMPLEMENTED

- `events` (one immutable row per decision), `event_annotations` (append-only facts learned later,
  merged on read) and `audit_log` (approval lifecycle, replay attempts, revalidation failures, auth and
  authz failures, resets, training) — SQLite triggers reject UPDATE/DELETE; each table is SHA-256
  hash-chained; `GET /audit/verify` recomputes the chains. Reset drops and recreates the tables and starts a new
  epoch.
- **Off-box copy** (`docs/operations.md`): the ops sidecar ships every row and the chain heads (`GET /audit/heads`)
  to create-only, time-based-immutable storage outside the VM; the outside watcher compares the live chain with it,
  so a rewrite on the VM — even one that recomputes the whole chain — is detected and e-mailed (`audit_integrity`).
- Metrics (`GET /metrics`): decision/tool/agent counts, total/analyzer/model-inference latency
  (mean/p50/p95/p99), `security` counters (`auth_failure`, `authz_failure`, `rate_limited[:group]`,
  `approval_*`, `approval_replay_attempt`, `fail_closed`, `model_failure`, `policy_violation`,
  `duplicate_request`, `payload_too_large`, `malformed_request`), override frequency, audit counts,
  policy version. Security counters are mirrored to the OpenTelemetry meter `gateway.security_events`.
- Detection rate / false-positive rate by category need labelled data; they are produced by
  `python scripts/evaluate.py` and exposed read-only at `GET /evaluation/summary`.
- Redaction: event parameters, decision logs and approval records are redacted by the DLP detector
  (including base64 / percent-encoded PII); credentials are never logged.

## 10. The web console under authentication

The console (`dashboard/web/index.html`) is frozen and sends no credentials. It works unchanged in
development (loopback, or `GATEWAY_DEV_TRUSTED_CIDRS` for Docker).

In production the console runs behind the proxy in `deploy/production/`, in one of two modes:

- **Basic-Auth stack** (TESTED, `docs/deployment.md` §6; what the Azure deployment runs): the operator logs in to the
  proxy (HTTP Basic Auth over TLS), the proxy injects the operator service key, and `/admin/*` and `/train/*` are
  refused on that listener. One shared operator identity (`console-operator`); separation of duties is inactive.
- **OIDC overlay** (CONFIGURED, NOT RUN END-TO-END — Docker was unavailable when it was written; unit, integration
  and API tests cover the gateway side with a mock IdP; `reports/identity_check.md`): `docker-compose.oidc.yml` adds
  oauth2-proxy (authorization code + PKCE) and Caddy `forward_auth`; the proxy strips any client-supplied
  `Authorization` header and passes the person's ID token, which the gateway verifies itself (§2). Every console
  action and approval is attributed to a person, and §3b applies.

The API itself never trusts the console or an identity header.
