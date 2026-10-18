# Deployment

Status legend: **TESTED** (run in the development environment) · **NOT TESTED** · **LIMITATION**.

Three modes, kept separate:

| Mode | How | Auth | State | Client timestamps |
|---|---|---|---|---|
| Local research | `uvicorn app.main:app --reload` | loopback = dev admin | memory (or sqlite) | trusted |
| Docker / test | `docker compose up --build` | dev mode, Docker bridge trusted | Redis | trusted (scenario runner simulates time) |
| Production-style | `docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml ...` | HTTPS proxy + API keys | Redis with password | **not** trusted |

## 1. Local development (primary workflow) — TESTED

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # or the exact environment: pip install -r requirements.lock
python scripts/setup.py                    # sandbox, synthetic data (seed 42), Isolation Forest
python scripts/train.py --model injection  # optional, slow: DistilBERT classifier
uvicorn app.main:app --reload              # http://127.0.0.1:8000  → web console at /ui/
```

Defaults: `GATEWAY_ENV=development`, in-memory state, no API keys needed from the local browser
(loopback requests act as `local-dev`, role `admin`). Nothing about the development workflow requires
Docker.

Calling the API from a script in development works without a key from loopback. To exercise real
authentication locally:

```bash
python scripts/create_api_key.py --name me --role operator     # prints the key once + config entry
export GATEWAY_API_KEYS="me:operator:<sha256 printed above>"
export GATEWAY_DEV_LOCAL_ROLE=none                              # disable the dev principal
uvicorn app.main:app
curl -H "Authorization: Bearer <key>" http://127.0.0.1:8000/events
```

## 2. Production configuration — TESTED in the production-style Docker stack (§6); not deployed to real infrastructure

| Variable | Required | Notes |
|---|---|---|
| `GATEWAY_ENV=production` | yes | disables every development shortcut (no dev principal, no trusted CIDRs) |
| `GATEWAY_API_KEYS` / `GATEWAY_API_KEYS_FILE` | yes | SHA-256 digests only; `scripts/create_api_key.py` or `deploy/production/make_secrets.py` |
| `GATEWAY_APPROVAL_SECRET` | yes | ≥ 32 chars, identical on every replica, **not** stored on the state volume |
| `GATEWAY_STATE_BACKEND=redis` + `GATEWAY_REDIS_URL` | yes (or `sqlite` + `GATEWAY_STATE_DB_PATH` on one host) | memory is refused in production |
| `GATEWAY_REDIS_PREFIX` | optional | key namespace when several gateways share one Redis |
| `GATEWAY_TRUST_CLIENT_TIMESTAMPS=false` | yes | receipt time, so an agent cannot fake slow timing to evade burst detection |
| `GATEWAY_TRUST_FORWARDED_FOR=true` | only behind the proxy | client address for the auth-failure throttle |
| `GATEWAY_OTEL_EXPORTER_ENDPOINT` | optional | OTLP/HTTP collector |
| `GATEWAY_POLICY_FILE` | optional | validated at startup; a bad file stops the service |

Startup fails closed if keys, the secret or a shared state backend are missing, Redis is unreachable, or
the policy is invalid. The API does not terminate TLS itself; the proxy does (§6). The gateway sets no
CORS headers, so browsers refuse cross-origin calls; the console is same-origin behind the proxy.

**Agents (HTTP mode).** Give each agent runtime its own `agent` key bound to its identity
(`--role agent --agent-id research-agent`) and set `GATEWAY_API_TOKEN` in its environment;
`GatewayToolClient` sends it automatically. The Streamlit dashboard and `scripts/demo.py --api` also read
`GATEWAY_API_TOKEN`.

## 3. Multi-instance (shared state) — TESTED

| Backend | Scope | Evidence |
|---|---|---|
| `sqlite` | several processes on one host / volume | two gateway instances on one file; 16 threads × 4 connections race on one approval — exactly one wins |
| `redis` | several hosts | 15 integration tests against a real `redis-server` (`tests/integration/test_redis_state.py`): compare-and-set transitions (64 attempts, 4 clients, 16 threads → 1 winner), no lost session updates, atomic token buckets, single-winner `SET NX` request claims, encrypted held requests, prefix isolation, two gateway replicas racing to approve one request (one executes, one gets 409), shared session state between replicas. Mutation-checked: removing the `WATCH` guard fails 8 of them. |

Redis operations: every read-modify-write is an optimistic `WATCH`/`MULTI` transaction retried on
conflict; duplicate-request claims are `SET NX PX`; rate-limit buckets expire; `POST /admin/reset`
clears sessions/approvals/claims but keeps rate-limit buckets.

**LIMITATION** — the audit store (`data/audit_events.db`) is still a SQLite file per deployment volume.
Replicas on different hosts share state through Redis but each keeps its own audit hash chain.

## 4. Docker — TESTED (Docker Engine 29.5 / Compose 5.5 on Colima, macOS arm64)

```bash
docker compose up --build          # redis + gateway + streamlit; console http://127.0.0.1:8000/ui/
GATEWAY_PORT=8080 DASHBOARD_PORT=8502 docker compose up -d   # other host ports if 8000/8501 are taken
```

Verified on the built image (Python 3.11.16):

- the image builds from a clean context (`.dockerignore` keeps the venv, data, datasets, secrets and
  model binaries out); `scripts/setup.py` seeds the sandbox, generates the data and trains the
  Isolation Forest inside the build
- `/healthz` health check passes; `/health` reports ML mode, both models loaded, state backend `redis`
- gateway mediation: privilege escalation and PII exfiltration BLOCK; a suspicious webhook is held,
  approved once and executes; the replayed approval gets 409; `/audit/verify` ok; `/metrics`, `/events`,
  `/approvals` and the console respond
- attack scenarios: all pass with client timestamps trusted (as in the local workflow)
- the test suite inside the container: `docker compose run --rm --no-deps -e GATEWAY_STATE_BACKEND=memory
  gateway python -m pytest -q` → 423 passed, 17 skipped (15 Redis tests: no `redis-server` binary in the
  app image; 2 need the built benchmark data), 3 xfailed

Issues found by actually building and fixed: no `.dockerignore` (the whole venv and datasets were copied);
mounting all of `app/models` replaced the image's Isolation Forest with a host pickle from another
Python/scikit-learn version (now only the portable DistilBERT weights are mounted); a stale Docker
Desktop credential helper in `~/.docker/config.json` (local environment); `GATEWAY_TRUST_CLIENT_TIMESTAMPS=false`
in the test stack made the scenario runner's millisecond-spaced calls look like a machine-speed burst,
failing the `anomalous_behavior` scenario (now `true` in the test stack, `false` in production).

The image runs as an unprivileged user (uid 10001); state and audit data live on named volumes.

## 5. Continuous integration — TESTED on GitHub-hosted runners and locally with `act`

First GitHub run (private repository, x86-64 `ubuntu-latest`): **test** job 413 passed, 30 skipped (2 min 11 s); **docker** job passed ([run](https://github.com/PavanPraneethKatakam/mcp-security-gateway/actions/runs/36275234530)). Annotations only: `actions/checkout@v4` / `setup-python@v5` still target Node.js 20 (deprecated), and `ubuntu-latest` moves to Ubuntu 26 on 2026-10-19.

`.github/workflows/ci.yml`, two jobs, no secrets:

- **test** — Python 3.11, `redis-server` from apt, CPU-only torch + `requirements.txt`, byte-compile,
  policy validation, synthetic data + Isolation Forest (seed 42), `pytest -q -rs`, evaluation smoke test
  (`scripts/evaluate.py --limit 5 --core-only`). Model weights are not committed, so classifier tests skip
  and the gateway uses its rule fallback; the Redis tests run against the apt `redis-server`.
- **docker** — builds the image, waits for the container health check, sends a privilege-escalation call
  and requires BLOCK.

Executed locally with [`act`](https://github.com/nektos/act) 0.2.89 (`catthehacker/ubuntu:act-latest`, linux/arm64,
on Colima), which copies the repository respecting `.gitignore` — i.e. like a fresh clone:

```bash
act -j test   -P ubuntu-latest=catthehacker/ubuntu:act-latest --container-daemon-socket -
act -j docker -P ubuntu-latest=catthehacker/ubuntu:act-latest --container-daemon-socket unix:///var/run/docker.sock
```

Result: **test** job succeeded (413 passed, 30 skipped — all skips are "trained classifier not present" or
"benchmarks not built"); **docker** job succeeded. The first `act` run failed 9 tests: the tests decided
"model present" from the committed `config.json`, but the weights are git-ignored, so in a fresh clone the
ML tests ran against the rule fallback. Fixed (presence now means the weights exist); this would also have
failed on GitHub. Differences from GitHub-hosted runners that `act` does not reproduce: x86-64 architecture
(act ran arm64), the runner image, and the actions cache. The full ML training/evaluation is a separate
manual step (~40 minutes of GPU training per classifier).

## 6. Production-style stack — TESTED locally (HTTPS proxy, auth, Redis)

```bash
python deploy/production/make_secrets.py        # key digests + git-ignored secrets
docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml \
    --env-file deploy/production/.env.production up -d --build
```

- **Caddy** (`deploy/production/Caddyfile`) terminates TLS on two listeners (loopback by default;
  `PROXY_BIND=0.0.0.0` to expose). `tls internal` uses Caddy's local CA for testing — replace with a public
  hostname (ACME) or real certificates, and set `CONSOLE_SITE` / `API_SITE`.
  - `:8443` console — HTTP Basic Auth (bcrypt), then the proxy calls the gateway with the operator
    service key (the frozen console cannot send credentials). `/admin/*` and `/train/*` are refused (403),
    so the console's "Reset data" button returns an error in this mode by design.
  - `:9443` API — no proxy login; each client's own bearer key reaches the gateway. `/ui` is not served.
  - HSTS, CSP (console: `'self'` + Google Fonts; API: `default-src 'none'`), `nosniff`, `X-Frame-Options
    DENY`, `Referrer-Policy no-referrer`; 1 MB request-body limit; the `Authorization` and `Cookie`
    headers are deleted from access logs.
- The gateway runs in production mode without a published port, with `GATEWAY_TRUST_CLIENT_TIMESTAMPS=false`
  and API-key digests mounted as a Docker secret. Redis requires a password and has no published port.

Measured on this stack:

| Request | Result |
|---|---|
| console, no login / wrong password | 401 / 401 |
| console, login: `/ui/`, `/events`, `/evaluate`, scenario run | 200 |
| console, login: `/admin/reset`, `/train/anomaly` | 403 (proxy) |
| API, no key / invalid key | 401 / 401 |
| API, viewer: `GET /events` / `POST /tool-call` | 200 / 403 |
| API, agent key as its own agent / as another agent | 200 / 403 |
| API, agent key approving | 403 |
| API, viewer / admin `POST /admin/reset` | 403 / 200 |
| API listener `/ui/` | 404 |
| 2 MB body | 413 |
| agent call held → approved through the console → executed once, `decided_by=console-operator`; replay | 409 |
| `/audit/verify` | ok |
| credential values (keys, console password) found in any container log | 0 of 6 |

The console was loaded through the proxy in headless Chromium (Overview, Playground, Approvals, Audit log):
no browser console errors under the CSP.

**Not covered here:** a real public hostname/certificate (see §7), backups, and multi-host operation of the proxy.
Secret rotation: §8 and `docs/operations-rotation.md`. Per-person sign-in (OIDC): §9.

**Upgrading an existing deployment** to this version: run `python deploy/production/make_secrets.py --upgrade` once
before `up -d`. It keeps every secret, turns `GATEWAY_APPROVAL_SECRET` into the keyring entry `default` (pending
approvals keep verifying), adds the rotation-only Redis password and writes `secrets/users.acl`.

## 7. Public deployment (Azure for Students) — TESTED

One Ubuntu 24.04 VM (northcentralus, Standard_B2als_v2: 2 vCPU, 4 GB + 2 GB swap) runs the production-style stack
unchanged except for `deploy/azure/docker-compose.azure.yml`: real hostnames (`console.<ip>.sslip.io`,
`api.<ip>.sslip.io`), ports 80/443, and `CADDY_TLS_MODE=acme` (Caddy automatic HTTPS; no e-mail address registered).
SSH is allowed only from the owner's IP. Secrets were generated on the VM and never committed.

Result (`reports/azure_deployment_check.md`): **34/34 checks passed from the public internet with normal certificate
verification** (Let's Encrypt), including login/role/impersonation checks, admin routes refused on the console, body
limit, held → approved → executed once → replay 409, audit verification, security headers, both models loaded,
and no credential in the container logs. The console was loaded in headless Chromium with strict TLS: no errors.

Issues found only on a real Linux host (fixed): the key-digest file and the model weights were mode 600 and unreadable
by the container user (uid 10001) through bind mounts.

Operations and cost: see `deploy/azure/README.md` (≈ $40/month running 24/7 including disk and IP, ≈ $14/month deallocated;
paid from the $100 student credit). After `az vm deallocate` + `az vm start` the stack restarts by itself
(`restart: unless-stopped`; site back 57 s after start, 34/34 checks passed). Still not covered: backups, monitoring/alerting, multi-VM.
The VM runs the Basic-Auth stack; moving it to this version needs `make_secrets.py --upgrade` (§6). SSO (§9) is
configured but has not been deployed there.

## 8. Secret rotation — IMPLEMENTED (CLI and stores tested; runbook steps for Redis verified against a local redis-server)

`scripts/rotate_secret.py` (approval keyring add/retire with a pending-approval check; API-key add/retire with hot
reload) and the runbook `docs/operations-rotation.md` (approval keyring, API keys, Redis password, OIDC client and
cookie secrets, break-glass admin key). Secrets are never passed on the command line or printed.

## 9. OIDC console sign-in — CONFIGURED, NOT RUN END-TO-END (Docker unavailable when written)

Opt-in overlay: `deploy/production/docker-compose.oidc.yml` + `Caddyfile.oidc`. oauth2-proxy performs the browser
sign-in (authorization code + PKCE); Caddy `forward_auth` passes the person's ID token to the gateway, which verifies
it against the provider's JWKS. The Basic-Auth stack is unchanged when the overlay is not used.

```bash
python deploy/production/make_secrets.py --keycloak     # or --oidc for your own IdP
docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml \
  -f deploy/production/docker-compose.oidc.yml --profile keycloak \
  --env-file deploy/production/.env.production up -d --build
VERIFY_COMPOSE_EXTRA=deploy/production/docker-compose.oidc.yml python deploy/production/verify.py --oidc
```

The Keycloak profile is a **test** identity provider (realm `gateway`, users alice/bob = operators, vic = viewer,
passwords in `secrets/credentials.txt`; its client allows the password grant so `verify.py --oidc` can obtain
tokens — never do that for a production client). Its issuer is `http://keycloak:8081/realms/gateway`; for a browser
sign-in add `127.0.0.1 keycloak` to the host's `/etc/hosts`.

Your own provider: set `OIDC_ISSUER`, `OIDC_CLIENT_ID` in `.env.production`, put the client secret in
`deploy/production/secrets/oidc_client_secret` (`make_secrets.py --oidc` creates the cookie secret and the empty
file), register the redirect URL `https://<console host>/oauth2/callback`, and map groups in
`identity.oidc.role_map` (`config/policy.yaml`).

- **Microsoft Entra ID:** issuer `https://login.microsoftonline.com/<tenant-id>/v2.0`; client id = the app
  registration's Application ID; add a client secret; Token configuration → add the `groups` claim to the ID token
  (group object ids appear in the claim, so map those ids in `role_map`), or use app roles with
  `identity.oidc.groups_claim: roles`. Entra ID tokens carry no `email_verified`, so people are named by their
  `sub` (a pairwise id) and API-key `owner` values must be `sub`s.
- **Google:** issuer `https://accounts.google.com`; an OAuth client of type "Web application". Google ID tokens carry
  no groups claim: use a provider that does (or a broker such as Keycloak in front of Google) to map roles.

The console's ID token is refreshed by oauth2-proxy every 10 minutes (`--cookie-refresh`), which must stay shorter than
the provider's ID-token lifetime.

## 10. Operations: off-box audit, backups, e-mail alerts — IMPLEMENTED (tested locally; Azure parts configured, not run)

`deploy/production/docker-compose.ops.yml` adds the ops sidecar (off-box audit shipping and anchors, backups,
alert e-mail); `deploy/azure/storage-setup.sh` creates the storage account and `deploy/azure/watcher-deploy.sh`
the outside watcher (Azure Function, power-state aware: a stopped VM never alerts). Setup, alerts, restore and costs:
`docs/operations.md`. Evidence: `reports/operations_check.md` — a local end-to-end run (gateway + sidecar + local
store) passed; the Azure storage, the watcher and real e-mail delivery need the VM started and the owner's Gmail app
password, and have not been run yet.
