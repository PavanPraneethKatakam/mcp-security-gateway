# Identity & secrets (sub-project D) — evidence

Branch `feature/identity-secrets`.

## Tests

| | Result |
|---|---|
| Before D (master after C) | 703 passed, 3 xfailed |
| After D | **774 passed, 3 xfailed** (+71: keyring, API-key lifecycle, OIDC verifier with a mock IdP, OIDC authentication, separation of duties incl. two Redis-backed replicas, rotation CLI, final-review fixes) |

## Regression: evaluation decisions unchanged

`scripts/evaluate.py --skip-injection --skip-anomaly` on this branch, compared with `reports/evaluation.json` on
`master`: `gateway.{rules,ml}.{decisions, per_category, prevention, n_traces}` are **identical** (1,000 traces each).
D does not touch scoring; the policy version bump (`2026.10-3`) changes the policy hash only.

| Mode | ALLOW | ALLOW_AND_LOG | HUMAN_APPROVAL_REQUIRED | BLOCK |
|---|---|---|---|---|
| rules | 3008 | 478 | 0 | 1458 |
| ml | 1749 | 1554 | 183 | 1458 |

## Deployment checks

- **OIDC overlay — RUN 2026-10-18 (Docker on Colima, local): 12/12 checks passed** (`reports/identity_check_run.md`):
  roles from Keycloak groups, viewer cannot approve, forged signature 401, an operator API key cannot approve, alice's
  held call cannot be approved by alice, bob's approval executes it, console without a session redirects to
  `/oauth2/start`, `/admin/reset` refused on the console, a client-supplied bearer token is ignored, no token or test
  password in 157 lines of container logs.
- **Browser sign-in, scripted end to end — RUN 2026-10-18:** console → Keycloak login form → callback → console
  `/ui/` 200; `GET /health` through the console reports `alice@example.com`, role operator (the ID token reaches the
  gateway through Caddy `forward_auth`); `/admin/reset` refused while signed in; an extra client-supplied
  `Authorization` header is ignored (still alice).
- **Production stack after `make_secrets.py --upgrade` — RUN 2026-10-18: 33/33** (`reports/production_check_2026-10-18.md`).
  `verify.py`'s held-call scenario was updated: since the argument policy (B) the old webhook POST is blocked outright.
- **Redis ACL users and password rotation: verified against a local `redis-server` 8.10**, outside Docker: the
  `gateway` user runs every state-store operation (approvals, compare-and-set, sessions, duplicate claims, token
  buckets, clear); the default user is refused; `FLUSHALL` and `ACL` commands are refused for `gateway`; the runbook's
  dual-password sequence through the `ops` user works (both passwords valid during the swap, old refused after).
- `make_secrets.py --upgrade` and `--keycloak` were exercised on copies of the env file (keyring migration keeps the
  old secret as kid `default`; the realm file has no placeholders left).

## Final review

A fresh reviewer read the whole branch ("Ready to merge: with fixes"). Fixed, each with a test that failed first:
API-key changes now rewrite the key file in place (a replaced file never reached the Docker single-file secret mount,
so a retired key kept working until restart); the record MAC now also covers the submitter identities and the required
approval count; the startup keyring check ignores expired records; `rotate_secret.py --check` refuses a non-shared
state backend; an unverified `email` claim is no longer used; a wrongly typed key file is a `config_reload_failed`.
The OIDC Caddyfile was restructured into one ordered `route` (Caddy's directive sort would have deleted the ID token
and skipped the admin block) — reasoned from Caddy's documented order, not executed. Ten minor findings are deferred
(listed in the final hand-off).

## Rulings made during implementation

- Task 4: Ruling: _authenticate maps OIDC 403 (no mapped role) to authz_failure/no_role audit without auth-failure throttling, and throttles only 401 (an IdP-outage 503 is not counted) — spec §4.2 names authz_failure/no_role; plan said limit throttle to 401 — cost if wrong: a 503 storm is not rate-limited per address (still subject to route limits)
- Task 4: Ruling: test_identity_policy_is_strict passed at RED because 'identity' was an unknown key; it now passes because role_map rejects 'agent' and IdentityOIDCSpec is strict — cost if wrong: none (checked after implementation)
- Task 5: Ruling: add_partial maps a retried store transaction that ends not-PENDING to 'not_pending' (Redis _atomic re-runs fn) — prevents a stale 'added' — cost if wrong: none
- Task 5: Ruling: API SoD test swaps app.state.gateway.settings to OIDC-enabled settings as well as the Authenticator — _sod_active reads the gateway's settings, and in production both come from the same env — cost if wrong: test-only
- Task 5: Ruling: Redis two-person test and API tests were written after the implementation (plan order); the API one-person test was checked to FAIL with main.py reverted; the two-person API test exercises gateway logic and passes without main.py — cost if wrong: weaker evidence for those two tests
- Task 5: Ruling: the memory backend's transition/update_pending now work on a copy and swap it in (fn may decline after partial edits) — keeps a declined update from leaking — cost if wrong: none
- Task 6: Ruling: added Redis ACL user "ops" (REDIS_ADMIN_PASSWORD, ~* +@all, rotation only, never given to the gateway) — the plan's runbook had the gateway user run ACL SETUSER, which -@dangerous forbids (verified NOPERM on redis 8) — cost if wrong: one more secret to manage
- Task 6: Ruling: make_secrets.py --upgrade migrates an existing .env.production in place (GATEWAY_APPROVAL_SECRET -> keyring "default:<old>", adds REDIS_ADMIN_PASSWORD, writes users.acl) — plan wanted existing deployments to keep working, but make_secrets refuses an existing env without --force (which rotates everything) — cost if wrong: an operator must run --upgrade once before the new prod compose starts
- Task 6: Ruling: runbook drafted by DeepSeek, reviewed: redis-cli passwords moved to stdin (process list), temp files moved to git-ignored secrets/, API-key backup step added, cookie file renamed to Task 7's oauth2_cookie_secret; Redis rotation flow verified end-to-end on local redis-server — cost if wrong: docs only
- Task 7: Ruling: end-to-end OIDC check NOT RUN — Docker daemon not running (and caddy/keycloak/oauth2-proxy not installed locally); per plan Step 3 the overlay is reported as "configured, not run" — cost if wrong: overlay config errors surface only at first real run
- Task 7: Ruling: evaluate.py has no --core-only flag; regression run with --skip-injection --skip-anomaly (gateway traces only + generalisation extras) — cost if wrong: none (same gateway decisions compared)
- Task 7: Ruling: oauth2-proxy cookie secret via OAUTH2_PROXY_COOKIE_SECRET env (.env.production, mode 600), not a file — --cookie-secret-file is not documented for v7.6 and the image has no shell — cost if wrong: secret in env file instead of Docker secret
- Task 7: Ruling: --cookie-samesite=lax (plan: strict) — the IdP callback is a cross-site navigation that must carry oauth2-proxy's CSRF cookie — cost if wrong: weaker CSRF stance on session cookie (oauth2-proxy CSRF token still checked)
- Task 7: Ruling: added --cookie-refresh=10m, --upstream=static://202, and a Caddy handle_response 401 -> redirect to /oauth2/start (plan expected a redirect but its Caddyfile would return 401); scope configurable via OIDC_SCOPE (default without "groups", which Entra rejects); Keycloak groups come from a client mapper — cost if wrong: config-only, unverified until run
- Task 7: Ruling: Keycloak test IdP pinned to --hostname=http://keycloak:8081 so iss is identical for containers and host (browser needs /etc/hosts entry) — cost if wrong: test profile only
- Final: Ruling: Caddyfile.oidc fix is reasoned from Caddy's documented directive order, not executed — cost if wrong: console sign-in broken until first real run (fails closed)
