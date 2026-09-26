# Deployment

Status legend: **TESTED** (run in the development environment) · **NOT TESTED** · **LIMITATION**.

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

## 2. Production configuration — TESTED (settings) / NOT TESTED (real deployment)

The production code paths are exercised by the test suite (`tests/security/test_api_security.py`,
`test_approval_security.py`), but the project has not been deployed to a real production environment.

| Variable | Required | Notes |
|---|---|---|
| `GATEWAY_ENV=production` | yes | disables every development shortcut |
| `GATEWAY_API_KEYS` / `GATEWAY_API_KEYS_FILE` | yes | SHA-256 digests only; generate with `scripts/create_api_key.py` |
| `GATEWAY_APPROVAL_SECRET` | yes | ≥ 32 chars, identical on every replica, **not** stored on the state volume |
| `GATEWAY_STATE_BACKEND=sqlite`, `GATEWAY_STATE_DB_PATH` | yes | shared file for all replicas (same host or shared volume) |
| `GATEWAY_TRUST_CLIENT_TIMESTAMPS=false` | recommended | use receipt time, not agent-reported time |
| `GATEWAY_TRUST_FORWARDED_FOR=true` | only behind a trusted proxy | client address for the auth-failure throttle |
| `GATEWAY_OTEL_EXPORTER_ENDPOINT` | optional | OTLP/HTTP collector |
| `GATEWAY_POLICY_FILE` | optional | validated at startup; a bad file stops the service |

Startup fails closed if keys, the secret or a shared state backend are missing, or the policy is
invalid.

Run behind a TLS-terminating reverse proxy. The API does not implement TLS itself.

**The web console in production (LIMITATION).** The frozen console sends no credentials. Put it behind
a proxy that authenticates the operator (SSO) and injects `Authorization: Bearer <operator key>` for
`/events`, `/approvals`, … requests, or restrict it to development use.

**Agents (HTTP mode).** Give each agent runtime its own `agent` key bound to its identity
(`--role agent --agent-id research-agent`) and set `GATEWAY_API_TOKEN` in its environment;
`GatewayToolClient` sends it automatically. The Streamlit dashboard and `scripts/demo.py --api` also read
`GATEWAY_API_TOKEN`.

## 3. Multi-instance (shared state) — TESTED (multi-process on one host)

With `GATEWAY_STATE_BACKEND=sqlite` and a shared `GATEWAY_STATE_DB_PATH`, several gateway processes
share sessions, approvals, duplicate claims and rate-limit buckets. Tests run two gateway instances
(separate connections) on one state file and 16 threads × 4 connections racing on one approval —
exactly one transition wins. The audit store (`data/audit_events.db`) uses cross-process
`BEGIN IMMEDIATE` appends so its hash chains stay linear.

**LIMITATION** — SQLite over a network filesystem is not recommended (file locking). A Redis-backed
`StateStore` (atomic `SET NX` / Lua CAS) is the natural next step and fits the existing abstraction;
it is **not implemented**.

## 4. Docker — NOT TESTED

Docker was not available in the development environment, so the image has **never been built or run**
there. The files were reviewed and corrected:

- health checks use the unauthenticated liveness probe `GET /healthz` (`/health` requires a role)
- the container runs as an unprivileged user (`uid 10001`)
- state and audit data live on named volumes; the model directory is mounted read-only
- ports bind to the host's loopback (`127.0.0.1:8000`, `127.0.0.1:8501`)
- the stack runs in development mode with `GATEWAY_DEV_TRUSTED_CIDRS` covering Docker's bridge
  networks, so the frozen browser console (which reaches the API through the port mapping) keeps working
- the Streamlit container can pass `GATEWAY_DASHBOARD_TOKEN` when the gateway runs in production mode
- all sources compile under Python 3.11 (the image's interpreter); the pinned lock file is for 3.14 and
  is **not** used by the image

To try it where Docker is available:

```bash
docker compose up --build
# console: http://127.0.0.1:8000/ui/     streamlit: http://127.0.0.1:8501
```

Known risks to check on first build: dependency resolution for Python 3.11 (the ranges in
`requirements.txt`), the size of the CPU-only torch wheel, and that `scripts/setup.py` completes inside
the build (it generates data and trains the Isolation Forest).

## 5. Continuous integration

`.github/workflows/ci.yml` installs dependencies, generates the synthetic data, validates the policy,
runs the full test suite (model-dependent tests skip when models are absent — model binaries are not
committed), and runs a small evaluation smoke test (`scripts/evaluate.py --limit 5 --core-only`).
The full ML evaluation (training DistilBERT and the full evaluation) is a separate manual step because
training takes ~40 minutes on a laptop GPU.
