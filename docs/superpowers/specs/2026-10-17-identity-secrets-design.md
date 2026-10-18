# Identity & secrets (sub-project D) — design

Date: 2026-10-17 · Branch: `feature/identity-secrets` (from `master` after A, B, C merged) · Status: design
approved in conversation, pending spec review

Production-readiness track: A output guard → B argument policy → C detection quality → **D identity & secrets** →
E operations.

## 1. Problem

- **One shared human identity.** The console sits behind Caddy HTTP Basic Auth with one operator login; Caddy then
  calls the gateway with a single operator service key. Every console action — including approvals — is attributed
  to `console-operator` (`docs/security-model.md` §10, LIMITATION).
- **No separation of duties.** Any operator may approve any held call, including one they caused, and one approval
  releases even the most dangerous tools.
- **No rotation.** `GATEWAY_APPROVAL_SECRET` (HMAC binding + Fernet encryption of pending requests), API-key
  digests, the Redis password and the Basic Auth password can only be changed by a restart that invalidates pending
  approvals; `docs/deployment.md` lists rotation as "not covered".

## 2. Goals and non-goals

Goals
- Every human signs in individually through any standards-compliant OIDC provider; every console action and every
  approval is attributed to a person (`sub` + e-mail).
- The gateway verifies identity cryptographically itself; it never trusts an identity header.
- No self-approval; two distinct approvers for policy-listed high-risk tools.
- Every secret can be rotated with an overlap window, without downtime and without invalidating pending approvals.
- Unchanged: the API-key flow for agents and automation, `v1.0-presentation`, the 1,000-trace evaluation numbers
  (D does not touch scoring).

Non-goals
- SCIM/user provisioning, MFA policy (the IdP's job), cloud key vaults, OIDC client-credentials for agents,
  approvals by e-mail/Slack, a login UI inside the gateway.

## 3. Decisions taken

| Question | Decision |
|---|---|
| Identity provider | Generic OIDC (discovery, authorization code + PKCE), tested against a mock IdP and Keycloak; setup documented for Microsoft Entra ID and Google. |
| Where login happens | oauth2-proxy behind Caddy does the browser flow; the gateway verifies the forwarded ID token (JWKS). |
| Approval rule | No self-approval; two distinct approvers for `approvals.two_person_tools`. |
| Rotation | Keyrings with overlap for the approval secret; hot-reloaded API-key file with `not_before`/expiry; Redis ACL dual passwords; secret files for the OIDC client secret. |

## 4. Identity

### 4.1 Token verification (`app/api/oidc.py`, new)

`OIDCVerifier(issuer, audience, jwks_uri | discovery, allowed_algs=("RS256","ES256","PS256"), leeway=60)`:
- A bearer token with three base64url segments whose header parses as JSON is treated as a JWT; anything else is
  an API key (existing path). A JWT is **never** retried as an API key.
- Header `alg` must be in `allowed_algs` (`none` and every `HS*` rejected); `kid` required.
- Keys come from the JWKS (via discovery `jwks_uri`), cached; an unknown `kid` triggers at most one refresh per 60 s
  (no amplification by forged `kid`s). JWKS fetch failure with an empty cache → 503 (fail closed); with a cache →
  the cached keys keep working.
- Claims: `iss` exact, `aud` contains the configured client id, `exp`/`nbf`/`iat` with ≤ 60 s leeway, `sub`
  required, token age ≤ `oidc.max_token_age_seconds` (default 3600).
- Library: `PyJWT[crypto]` (already-audited JOSE implementation; no custom crypto).

### 4.2 Roles

Issuer, audience and (optional) `jwks_uri` come from Settings (`GATEWAY_OIDC_ISSUER`, `GATEWAY_OIDC_AUDIENCE`,
`GATEWAY_OIDC_JWKS_URI`); OIDC is enabled iff `GATEWAY_OIDC_ISSUER` is set. Reason: issuer URLs are per deployment;
one `policy.yaml` serves every deployment.

Policy section `identity:` (strict model, unknown keys rejected) keeps the per-policy parts:

```yaml
identity:
  oidc:
    groups_claim: groups
    role_map: {gateway-admins: admin, gateway-operators: operator, gateway-viewers: viewer}
    max_token_age_seconds: 3600
    require_for_approvals: true    # approve/deny only by OIDC principals when OIDC is enabled
```

The highest mapped role wins; a token with no mapped group → 403 (`authz_failure`, reason `no_role`). OIDC
principals can never get the `agent` role.

### 4.3 Principal

`Principal` gains `subject: str | None`, `email: str | None`, `via: "api_key" | "oidc" | "dev_local"`.
`name` for OIDC principals is `email` or `sub`. Audit, `submitted_by` and approvals record `via:subject`
(e.g. `oidc:2f1c…`) plus the e-mail for display.

### 4.4 Deployment

OIDC is an opt-in overlay (`deploy/production/docker-compose.oidc.yml` + `Caddyfile.oidc`); the Basic-Auth stack
stays available unchanged (it is what the Azure/presentation deployment runs).

`deploy/production/`: an `oauth2-proxy` service (OIDC provider = configured issuer, PKCE, cookie secret from a
Docker secret, `--set-authorization-header`), Caddy `:8443` uses `forward_auth` to it and passes
`Authorization: Bearer <id_token>` to the gateway. The Basic Auth block and the injected operator service key are
removed from the console listener. `:9443` (API) unchanged. A `keycloak` profile in `docker-compose.prod.yml` with an
importable realm gives a reproducible end-to-end test.

## 5. Per-person approvals

### 5.1 Who submitted

- A call submitted with an OIDC token: the submitter is that person.
- A call submitted with an agent API key: the key may carry `owner` (an OIDC `sub` or e-mail, set in
  `GATEWAY_API_KEYS_FILE`); the owner is the submitter. Keys without an owner have no human submitter.
- `ApprovalRecord` gains `submitter: str | None` (fixed at creation) and `approvals`, a list of
  `{"principal", "ids", "at"}` dicts (`ids` = the approver's identities, used for duplicate detection).

### 5.2 Rules (policy section `approvals:`)

```yaml
approvals:
  ttl_seconds: 900                 # existing
  forbid_self_approval: true
  two_person_tools: [shell_command, database_update, export_data]
  separation_of_duties: oidc       # oidc | always | off
```

- `separation_of_duties`: the self-approval and two-person rules apply when OIDC is configured (`oidc`, shipped),
  always, or never. Self-approval compares identities: OIDC `sub:`/`email:`, key owner, and API-key name
  `key:<name>`. Reason: the Basic-Auth console uses one service key for submitting scenarios and approving, which
  the rules would otherwise lock out.

- An approve/deny by the submitter → 403, audited (`self_approval_attempt`); the record is unchanged.
- One-person tools: first approval → APPROVED (existing path).
- Two-person tools: the first approval is recorded and the record stays PENDING; a second approval by a *different*
  principal → APPROVED and execution. The same principal approving twice → 409. Any deny → DENIED. Expiry applies to
  the whole record.
- With OIDC disabled (development, tests, the presentation), API-key principals approve and count as distinct
  approvers by key name. With OIDC enabled and `identity.oidc.require_for_approvals: true`, approve/deny by a
  non-OIDC principal → 403.

### 5.3 Atomicity and integrity

- New `StateStore.add_approval(approval_id, entry, required, now) -> ApprovalRecord` implemented in the memory,
  SQLite and Redis backends as one compare-and-set: append only if PENDING, not expired, principal not already
  present; transition to APPROVED in the same step when `len(approvals) == required`. Concurrent approvals from
  several replicas therefore yield exactly one APPROVED transition and never two entries by one principal.
- `approvals_mac = HMAC(key, approval_id || request_hash || each approver)` is stored with the record and verified,
  with the request hash, before execution; a list edited in the state store fails closed (`revalidation_failed`).

## 6. Secret rotation

### 6.1 Approval keyring

- `GATEWAY_APPROVAL_SECRETS="kid1:secret1,kid0:secret0"` (first = current, each ≥ 32 chars, kids unique);
  `GATEWAY_APPROVAL_SECRET` keeps working as a single-entry keyring with kid `default`.
- Records and encrypted raw requests carry `kid`; verification and decryption use the record's key, new records the
  current key. Fernet uses `MultiFernet` for decryption.
- Removing a kid that pending records still use is refused at startup with the count (`--force` documented).
- `scripts/rotate_secret.py approval add|retire` prints the new env line (never logs secrets) and checks pending
  records per kid.

### 6.2 API keys

- `GATEWAY_API_KEYS_FILE` is re-read when its mtime/size changes (checked at most every 5 s on request); a parse
  error keeps the previous key set and raises `security.config_reload_failed` (fail safe, not open).
- Entries gain optional `not_before` (unix) alongside existing expiry → overlap windows.
- Metric `security.credential_expiring` and an audit event when a key expires within 14 days.

### 6.3 Redis and OIDC client secret

- Redis: ACL user `gateway` with two passwords during rotation (`ACL SETUSER gateway >new` then `<old`);
  `make_secrets.py` and the runbook implement the steps; the gateway reads `GATEWAY_REDIS_URL` from a secret file,
  re-read on connection failure. Rotation = ACL dual password + restart of the gateway container (single-VM stack;
  a rolling restart with several replicas avoids the blip). The gateway does not re-read the Redis URL at runtime.
- oauth2-proxy client secret and cookie secret: Docker secret files; rotation = replace file + restart oauth2-proxy
  only. oauth2-proxy cannot accept two cookie secrets at once, so rotating the cookie secret signs every user out
  once (documented); rotating the client secret is invisible to users if the IdP allows two active client secrets.

### 6.4 Audit

Every reload, rotation, retirement and refused retirement is an `audit_log` row (`secret_rotated`,
`secret_retired`, `config_reload_failed`) without secret material. Runbook: `docs/operations-rotation.md`.
The offline CLI cannot write to the audit log; the gateway audits `approval_keyring_loaded` (kids only) at
startup, `api_keys_reloaded` / `config_reload_failed` on reload and `credential_expiring`; the CLI prints the change
it made.

Policy version bumps to `2026.10-3` (new `identity` section and `approvals` fields).

## 7. Testing

- **Mock IdP fixture** (in-process: RSA/EC keys, JWKS, discovery, token minting): valid token; expired; not yet
  valid; wrong `iss`/`aud`; `alg: none`; `HS256` signed with the public key (key-confusion); unknown `kid` (one
  refresh, then 401); key rollover; missing `sub`; no mapped group (403); oversized/garbage tokens; JWKS outage with
  and without cache.
- **Approvals:** self-approval (person and agent-key owner) refused; two-person quorum; same approver twice; deny
  after first approval; expiry between approvals; concurrent approvals across the SQLite and Redis backends;
  tampered approver list fails closed.
- **Rotation:** records created under kid0 verify/decrypt after rotating to kid1; retiring kid0 refused while pending
  records use it; API-key file reload, parse error keeps old keys, `not_before` overlap; expiry warning.
- **Regression:** existing suite green; `scripts/evaluate.py --core-only` gateway decisions identical to C.
- **Deployment check:** `deploy/production/verify.py` extended for the OIDC listener (Keycloak profile), recorded in
  `reports/identity_check.md`.

## 8. Risks

- **Token in a header through the proxy.** Mitigated: TLS only, the gateway verifies the signature, the console
  listener strips any client-supplied `Authorization` header before `forward_auth`.
- **IdP outage locks out operators.** Cached JWKS keep working; API-key break-glass admin key documented (stored
  offline, audited on use).
- **Quorum deadlock** (one operator on duty for a two-person tool): the record expires and the agent sees DENIED;
  documented, by design.
- **Presentation.** Nothing on `v1.0-presentation`/`master` changes until this branch is merged; dev mode keeps OIDC
  disabled and the existing console flow.
