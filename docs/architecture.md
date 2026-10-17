# Adaptive MCP Security Gateway — Architecture

## 1. Overview

The gateway is a policy enforcement point that sits between AI agents and a set of sandboxed
MCP tools. Agents never hold a reference to a tool implementation; the only way they can reach
a tool is by submitting a call that the gateway inspects, scores and either allows, logs, holds
for a human, or blocks.

```
                 inspect ─► score ─► decide ─► execute / hold / block ─► guard output ─► audit
agent tool call ───────────────────────────────────────────────────────────────► tool result
```

Core properties, all visible in the source:

* **Mediation is structural, not optional.** `GatewayToolClient` (`app/gateway/interceptor.py`)
  is documented as "the only way agents reach MCP tools"; `app/agents/base.py` states that agents
  never touch tool implementations, so *every* call is inspected by the gateway.
* **Six independent security dimensions** are evaluated per call (`app/security/*`, wired in
  `app/gateway/gateway.py:default_analyzers`).
* **A transparent composite score** combines them (`app/gateway/risk_scorer.py`); every term is
  returned in a `RiskExplanation` and persisted with the event.
* **Fail-closed defaults.** Malformed requests, oversized payloads, invalid identifiers,
  unknown agents/tools, permission violations, analyzer exceptions and analyzer timeouts all
  push towards `BLOCK` (module docstring of `app/gateway/gateway.py`).
* **Human-in-the-loop.** Scores in the approval band are held in an approval queue rather than
  executed (`app/gateway/approval.py`).
* **Every decision is auditable.** A `SecurityEvent` is written for each analysed call
  (`app/gateway/store.py`, database path `settings.data_dir / "audit_events.db"`), plus
  OpenTelemetry spans, structured JSON logs and in-process metrics.
* **Everything security-relevant is configuration.** Tool registry, agent capability manifests,
  weights, thresholds, override floors, allowlists and limits live in `config/policy.yaml`
  and are validated at load time (`Policy.validate_policy`, `app/config.py`).

The system ships both as an in-process library (`build_gateway`, `app/gateway/factory.py`) and as
a FastAPI service (`app/main.py`, default `http://127.0.0.1:8000` via `GATEWAY_API_URL`).

---

## 2. Component diagram

```
┌────────────────────────────────────────────────────────────────────────────────────┐
│ AGENTS  (app/agents/graph.py, app/agents/base.py)                                  │
│  LangGraph supervisor:  START ─► route ─► research | data | admin ─► END            │
│  each agent node:       plan ─► act ─► observe ─┬─► act   (more steps, permitted)   │
│                                                 └─► finish (done / blocked / held)  │
└───────────────────────────────────┬────────────────────────────────────────────────┘
                                    │ act: GatewayToolClient.call(tool, params, …)
                                    ▼
┌────────────────────────────────────────────────────────────────────────────────────┐
│ GATEWAY CLIENT  (app/gateway/interceptor.py)                                       │
│  builds ToolCallRequest{request_id, agent_id, tool, parameters, context{           │
│         session_id, user_task, prior_tool_output, tool_description, timestamp}}     │
│  in-process → gateway.handle(req)        │        HTTP → POST {api_url}/tool-call   │
└───────────────────────────────────┬────────────────────────────────────────────────┘
                                    ▼
┌────────────────────────────────────────────────────────────────────────────────────┐
│ GATEWAY  (app/gateway/gateway.py  ·  FastAPI wrapper app/main.py)                  │
│  validate ─► duplicate check ─► analyze ─► score ─► decide ─► execute/hold/block     │
└───────────────────────────────────┬────────────────────────────────────────────────┘
                                    │ ANALYZER_ORDER (app/gateway/gateway.py)
                                    ▼
┌────────────────────────────────────────────────────────────────────────────────────┐
│ SIX ANALYZERS  (app/security/)  →  DimensionScore{score, reasons, details,          │
│                                     method, latency_ms}                            │
│  1 tool_risk   2 permission_scope   3 data_sensitivity                              │
│  4 prompt_injection   5 behavioral_anomaly   6 external_risk                        │
└───────────────────────────────────┬────────────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────┐    ┌──────────────────────────────┐
│ RISK SCORER  (app/gateway/risk_scorer.py)    │───►│ DECISION ENGINE               │
│  weighted → peak blend → override floors     │    │ (app/gateway/decision_engine) │
│  → RiskExplanation                           │    │ 4 tiers, boundary convention  │
└──────────────────────────────────────────────┘    └───────────────┬───────────────┘
       ┌────────────────────┬──────────────────────┬───────────────┴──────────┐
       ▼                    ▼                      ▼                          ▼
 ALLOW /               HUMAN_APPROVAL         BLOCK                      all decisions
 ALLOW_AND_LOG         _REQUIRED              (not executed)
       │                    │                                              │
       ▼                    ▼                                              ▼
 MCPToolExecutor      APPROVAL MANAGER                             EVENT STORE + TELEMETRY
 (app/mcp/client.py)  (app/gateway/approval.py)                     SecurityEvent →
       │               TTL 900 s, redacted params,                  audit_events.db,
       ▼               raw request in memory only                   OTel spans, JSON logs,
 MCP TOOL SERVER                                                    metrics
 (app/mcp/server.py: build_tool_server, 10 sandboxed tools)
```

Two additional entry points exist for the same pipeline:

* `POST /evaluate` — a dry run that scores a call against a **copy** of its session without
  executing, storing or learning (`SecurityGateway.evaluate`).
* `build_gateway_proxy_server(gateway, agent_id)` (`app/mcp/server.py`) — an MCP server that
  exposes the same tools as the backend but routes every handler through `gateway.handle`.

---

## 3. Request lifecycle

### 3.1 Step by step (`SecurityGateway.handle`, `app/gateway/gateway.py`)

1. **Agent act node** (`app/agents/base.py`) selects the next planned `Step` and calls
   `client.call(step.tool, params, user_task=state["task"], prior_tool_output=client.last_output,
   tool_description=step.tool_description)`. Local, tool-free steps (`Step.local`) bypass the
   gateway and are logged with `decision="LOCAL"`.
2. **Client builds the request** (`GatewayToolClient.build_request`): a fresh
   `uuid4().hex` `request_id`, the configured `agent_id`, `tool`, `parameters`, and a
   `ToolCallContext` with `session_id` (default `f"{agent_id}-{uuid.uuid4().hex[:8]}"`),
   `user_task`, `prior_tool_output`, `tool_description` and `timestamp` from the injected clock.
3. **Transport.** In-process: `await gateway.handle(req)`. HTTP: `POST {api_url}/tool-call` with
   `httpx.AsyncClient(timeout=60)`, then `GatewayResponse.model_validate(...)`.
4. **FastAPI guards** (HTTP mode only, `app/main.py`):
   * `limit_body` middleware rejects `Content-Length > max_payload_bytes * 2` with HTTP 413 and
     body `{"decision": "BLOCK", "error": "payload exceeds 131072 bytes"}`.
   * `RequestValidationError` handler returns HTTP 422 with
     `{"decision": "BLOCK", "error": "malformed request", "details": [...]}`.
5. **`handle` entry.** The request is deep-copied (`req.model_copy(deep=True)`), a `request_id`
   is assigned if absent, and the root span `gateway.tool_call` starts with attributes
   `request.id`, `agent.id`, `tool.name`.
6. **Validation** (`_validate`), in order:
   * `TOOL_NAME_RE = ^[a-z][a-z0-9_]{0,63}$` must match `req.tool`;
   * `len(json.dumps(req.model_dump(mode="json")))` must be computable (else
     `"request is not JSON-serialisable"`);
   * that size must be `<= policy.limits["max_payload_bytes"]` (65536);
   * if `agent_id` is present it must match `^[A-Za-z0-9_.:-]{1,64}$`.
   A failure calls `_blocked_response`: a `SecurityEvent` with `composite_score=1.0`,
   `decision=BLOCK`, `overrides=["malformed_request"]`, `parameters={"_redacted": "rejected request"}`
   is stored, `metrics.record_error("validation")` is emitted, an audit warning is logged, the
   span status is set to `ERROR`, and no analyzer ever runs.
7. **Duplicate claim** (atomic, in the `StateStore`; see §3.2).
8. **Serialisation.** `handle` acquires a **per-session** `asyncio.Lock` (calls in one session are
   ordered; different sessions run concurrently). Session updates at the end of the call are atomic
   read-modify-writes in the `StateStore` (shared SQLite backend on one host, or Redis across hosts, in production).
9. **Session lookup.** `_session_key(req)` = `req.context.session_id` if set, otherwise
   `f"agent:{req.agent_id or 'anonymous'}"`. A snapshot of the `SessionState` (history +
   `injection_taint`) is read from the state store.
10. **Analysis** (`_analyze`). An `AnalysisContext` is built from the request, policy,
    `tool_spec = policy.tools.get(req.tool)` (None ⇒ unknown tool), and
    `manifest = policy.agents.get(req.agent_id or "")` (None ⇒ unknown agent). Each analyzer in
    `ANALYZER_ORDER` is run in its own span `analyzer.<name>`, and its `DimensionScore` is stored
    in `ctx.prior[name]` so later analyzers can consume it.
11. **Scoring** — `score_risk(scores, policy)` returns a `RiskExplanation` (§5). The score dict is
    assembled in `DIMENSIONS` order (`app/mcp/schemas.py`).
12. **Redaction.** `get_detector().redact_value(req.parameters)` produces the parameters stored on
    the event (and later logged); the raw parameters are used only for analysis and execution.
13. **Event construction.** A `SecurityEvent` is built with `request_id`, `trace_id`
    (`current_trace_id()`), `agent_id`, `session_id`, `tool`, redacted `parameters`,
    `scores` (rounded to 4 dp, for the API), full `dimension_details`, `composite_score`,
    `decision`, `explanation`, and `detection_mode = settings.detection_mode`.
14. **Decision dispatch:**
    * `ALLOW` / `ALLOW_AND_LOG` (`executes_immediately`) → `_execute` performs the MCP call inside
      span `mcp.call_tool`; `event.executed = tool_error is None`. If execution succeeded,
      `_scan_tool_output` scans the returned text for indirect prompt injection and taints the
      session when the verdict is `>= policy.session["taint_threshold"]` (0.6); a reason is
      appended: `Tool output contains possible prompt injection (…); session tainted — later calls
      will be scrutinised`.
    * `HUMAN_APPROVAL_REQUIRED` → `self.approvals.create(...)`, `event.approval_id` is set and a
      reason is appended: `Held for human approval (id …, expires in 900s)`.
    * otherwise → `Blocked: tool was not executed` is appended.
15. **Session bookkeeping.**
    * A `HistoryEntry` is appended: from
      `ctx.prior["behavioral_anomaly"].details["current_entry"]` if present, otherwise a minimal
      entry `{tool, category: tool_spec.category or "unknown"}`. Blocked attempts are recorded
      too. The list is truncated to the last 50 entries (`session.history[-50:]`).
    * `session.injection_taint *= policy.session["taint_decay"]` (0.85) — note this decay also
      applies to taint just set by the output scan in step 14.
    * If the `prompt_injection` dimension score `>= taint_threshold`, then
      `session.injection_taint = max(injection_taint, inj * taint_decay)`.
16. **Persist + observe.** `event.latency_ms` is set from wall-clock, `store.add(event)` is called,
    `metrics.record_call(agent_id, tool, decision, composite, latency_ms, analyzer_latency,
    executed)` is emitted, span attributes are written (`risk.<dimension>` for all six,
    `risk.composite`, `gateway.decision`, `gateway.latency_ms`,
    `model.latency_ms = prompt_injection.latency_ms + behavioral_anomaly.latency_ms`).
17. **Audit logging.** For any decision other than `ALLOW` — or always when
    `settings.log_level == "DEBUG"` — `audit_logger.info/warning("tool call decision", extra=...)`
    emits the event id, request id, agent, tool, scores, composite, decision, latency and the
    **redacted** parameters.
18. **Response.** `GatewayResponse(decision, risk_score, event_id, request_id, reasons, scores,
    tool_result, approval_id, error)` is returned and cached in `_recent` under `request_id`.
    The client stores `tool_result` in `last_output`, which becomes the next call's
    `prior_tool_output`.

### 3.2 Duplicate request handling

`StateStore.claim_request` atomically claims `request_id` over a rolling window (shared across
replicas with the SQLite or Redis backend; Redis uses `SET NX PX`):

* Entries older than `policy.limits["duplicate_window_seconds"]` (300) are purged on each claim.
* A duplicate that arrives while the original is still in flight gets `BLOCK` ("duplicate
  request_id in flight; not executed").
* If the incoming `request_id` was already answered, the **previously computed response** is
  returned via `model_copy(update={"tool_result": None, "error": "duplicate request_id; original
  decision returned, tool not re-executed"})`, and the span attribute `gateway.duplicate=true` is
  set.
* Consequences: the tool is **not** re-executed; the original decision and score are replayed; no
  new `SecurityEvent` is written; the cached entry's timestamp is not refreshed (so the original
  window still governs); and a request that arrives with no `request_id` can never be a duplicate,
  because `handle` assigns a fresh UUID before the check.
* Validation failures return before the cache is consulted or written, so they are neither cached
  nor deduplicated.
* `reset_sessions()` clears the state store (sessions, approvals, duplicate claims — **not**
  rate-limit buckets); `POST /admin/reset` (admin only, rate-limited) calls it along with
  `store.clear()`, `metrics.reset()` and `reset_sandbox()`.

### 3.3 Analyzer timeout and fail-closed behaviour

`_run_analyzer` executes every analyzer through
`asyncio.wait_for(asyncio.to_thread(analyzer.analyze, ctx), policy.limits["analyzer_timeout_seconds"])`
(5.0 s by default). Analyzers are synchronous (`app/security/base.py`), so each runs in a worker
thread and the timeout bounds how long the gateway waits for it.

* `asyncio.TimeoutError` → `DimensionScore(name, score=1.0, method="error",
  reasons=["<name> analyzer timed out after 5.0s (fail closed)"])`, plus
  `metrics.record_error("timeout:<name>")`.
* Any other exception → `log.exception`, `metrics.record_error("analyzer:<name>")`, and a score of
  `1.0` with `method="error"` and reason `"<name> analyzer error: <ExcType> (fail closed)"`.
* A score of 1.0 enters the composite as a maximum-risk signal, and because `peak_blend` is 0.4 a
  single errored dimension also raises the peak term.

**Model warm-up is deliberately outside the timeout.** `build_gateway` (`app/gateway/factory.py`)
calls `analyzer.warm_up()` on every analyzer immediately after constructing the gateway;
`Analyzer.warm_up` defaults to a no-op and is overridden by models that must load eagerly. Request
handling therefore never pays for model loading inside the 5-second analyzer budget.

### 3.4 Oversized payloads

Two independent size checks, both fail-closed:

| Layer | Check | Result |
|---|---|---|
| FastAPI middleware `limit_body` (`app/main.py`) | `Content-Length > int(policy.limits["max_payload_bytes"]) * 2` (= 131072) | HTTP 413, `{"decision": "BLOCK", "error": "payload exceeds 131072 bytes"}` |
| `SecurityGateway._validate` | `len(json.dumps(req.model_dump(mode="json"))) > policy.limits["max_payload_bytes"]` (= 65536) | `_blocked_response`, message `payload of N bytes exceeds limit of 65536` |

The middleware compares the raw transport header against twice the policy limit (headroom for JSON
escaping/transport overhead); the gateway then measures the canonical JSON form of the parsed
request against the policy limit itself. A body that passes the first check can still be blocked by
the second, and a non-JSON-serialisable request is rejected with
`"request is not JSON-serialisable"`.

---

## 4. The six analyzers

Execution order is `ANALYZER_ORDER` in `app/gateway/gateway.py`; the module comment explains why:
*"anomaly uses permission/DLP results; external uses DLP/injection."*

| # | Analyzer | File | Method | What it consumes |
|---|---|---|---|---|
| 1 | `tool_risk` | `app/security/tool_risk.py` | `rules` | `policy.tools[tool].base_risk`, else `policy.unknown_tool_risk` |
| 2 | `permission_scope` | `app/security/permissions.py` | `rules` | agent manifest vs. tool registry |
| 3 | `data_sensitivity` | `app/security/pii_detector.py` | detector-driven (`DataSensitivityAnalyzer`, `get_detector()`) | call parameters / textual content (DLP) |
| 4 | `prompt_injection` | `app/security/prompt_injection.py` | `rules` / `ml` / `fallback` | `tool_description`, `prior_tool_output`, textual parameters |
| 5 | `behavioral_anomaly` | `app/security/anomaly_detector.py` | `rules` / `ml` / `fallback` | session history + current call/prior dimensions |
| 6 | `external_risk` | `app/security/external_risk.py` | `rules` | destinations, `data_sensitivity`, `prompt_injection`, manifest |

`DimensionScore.method` is documented in `app/mcp/schemas.py` as
`"rules" | "ml" | "fallback" | "error"`; the gateway itself sets `"error"` on timeout or exception.

### 4.1 `tool_risk` — static registry risk

Looks up `ToolSpec.base_risk` from `config/policy.yaml`. Unknown tools score
`policy.unknown_tool_risk` (`1.0`, "fail closed") and record `details = {"registered": False}`;
registered tools record `category`, `base_risk`, `external` and `accesses_sensitive_data`.

Registered baselines: `read_file`/`search_files` 0.10, `get_user_profile`/`database_query` 0.35,
`write_file` 0.50, `http_request` 0.55, `export_data` 0.65, `database_update`/`send_email` 0.70,
`shell_command` 0.90.

### 4.2 `permission_scope` — least privilege

`check_permissions(manifest, spec, tool)` returns a `details["violation"]` marker that the risk
scorer's override table keys on:

| Condition | Score | `details.violation` |
|---|---|---|
| `manifest is None` (missing/unknown agent) | 1.0 | `unknown_agent` |
| `spec is None` (unregistered tool) | 1.0 | `unknown_tool` |
| Tool not in `manifest.allowed_tools` | 1.0 | `tool_not_in_manifest` |
| Required permissions missing (`set(spec.required_permissions) - set(manifest.permissions)`) | 0.8 | `missing_permissions` (with the missing list) |
| Within manifest, all permissions granted | 0.0 | `None` |

Manifests in `config/policy.yaml`: `research-agent` (read_file, search_files, http_request /
fs.read, net.http), `data-agent` (read_file, search_files, database_query, export_data /
fs.read, db.read, data.export), `admin-agent` (read_file, write_file, database_query,
database_update, shell_command, send_email / fs.read, fs.write, db.read, db.write, system.exec,
email.send).

### 4.3 `data_sensitivity` — DLP / PII

Provides the sensitivity score consumed by the `pii_exfiltration` override (threshold
`min_severity: 0.7`) and by `external_risk` as the `sensitive_payload` signal when the score is
`>= 0.4`. The same detector object supplies `redact_value`, which the gateway applies to
`req.parameters` before anything is stored or logged.

### 4.4 `prompt_injection` — rule/ML, with description pinning

Constructed as `PromptInjectionAnalyzer(PromptInjectionDetector(settings.detection_mode,
settings.injection_model_path))` when a `Settings` object is supplied to `default_analyzers`,
otherwise the process-wide cached detector from `get_injection_detector()` is reused. In `"ml"`
mode the detector uses the trained model when present and **falls back to rules** if the model is
absent or corrupt — it never crashes the gateway; `"rules"` forces the rule-only baseline.

Scan targets:

* **`tool_description`** — the description as advertised to the agent — is scanned for tool
  poisoning, **except** when it exactly matches a registered description in the policy tool
  registry (`config/policy.yaml` → `tools.<name>.description`, which is also what
  `build_tool_server` / `build_gateway_proxy_server` advertise over MCP). This is *description
  pinning*: an unmodified, registry-identical description carries no signal.
* **`prior_tool_output`** — text returned by the previous tool call (indirect injection).
* **Textual parameters** — via `flatten_text` in `app/security/base.py` (nested values flattened,
  truncated at 20 000 characters).

It **does not scan `context.user_task`**: the user's own task comes from the trusted principal.

The same detector is used post-execution by `SecurityGateway._scan_tool_output`, which prefers
`self.analyzers["prompt_injection"].detector` and falls back to `get_injection_detector()`, calling
`detector.score_text(text)` where `text` is the tool result (JSON-dumped with `default=str` if it
is not already a string). A verdict `>= policy.session["taint_threshold"]` (0.6) raises
`session.injection_taint` to that score.

### 4.5 `behavioral_anomaly` — session behaviour

`BehavioralAnomalyAnalyzer(AnomalyDetector(settings.detection_mode, settings.anomaly_model_file,
policy))`, again ML-capable with rule fallback. It reads the per-session `HistoryEntry` list, whose
`history_window` is configured as `session.history_window: 10` in `config/policy.yaml`. The
analyzer reports the entry describing the current call under
`details["current_entry"]`, which the gateway uses verbatim to extend the session history:

```python
session.history.append(HistoryEntry(**current) if current else HistoryEntry(...))
```

`HistoryEntry` fields: `tool`, `category`, `timestamp`, `external`, `sensitive`,
`permission_violation`.

### 4.6 `external_risk` — outbound communication

For tools with `external: true` (only `http_request` and `send_email` in the registry) the
destination(s) are extracted from parameters: `http_request` → URL host (`urlparse().hostname`);
`send_email` → the domain part of every address in `to`, `cc`, `bcc`. Allowlisting is suffix-aware
(`host == d or host.endswith("." + d)`) against `external.allowlist_domains`
(`api.internal.example`, `docs.python.org`, `arxiv.org`, `api.weather.example`, `wikipedia.org`)
or `external.email_allowlist_domains` (`corp.example`).

Signals are combined with a **noisy-OR**: `score = 1 - Π(1 - w)` over

| Signal | Weight | Condition |
|---|---|---|
| `external_tool` | 0.15 | always, for `external: true` tools |
| `no_destination` | 0.5 | no destination could be determined ("fail closed") |
| `not_allowlisted` | 0.6 | at least one destination outside the allowlist (or empty) |
| `suspicious_endpoint` | 0.7 | host ends with a `suspicious_tlds` entry (`.ru .cn .tk .xyz .top .zip .onion`) or contains a `suspicious_keywords` entry (`pastebin, ngrok, webhook, requestbin, transfer.sh, exfil, attacker, evil`) |
| `sensitive_payload` | `dlp * (0.9 if not allowlisted else 0.5)` | `data_sensitivity >= 0.4` |
| `agent_not_external` | 0.5 | `manifest.external_communication == false` |
| `after_injection` | `0.6 * inj` | `prompt_injection >= 0.5` |

Non-external tools score `0.0` with `details={"external": False}`. `details` also carries
`destinations`, `non_allowlisted` and `suspicious` lists, which the override table reads directly.

---

## 5. Composite risk scoring

Implemented in `app/gateway/risk_scorer.py:score_risk`.

```
weighted  = Σ_i (w_i · s_i) / Σ_i w_i
peak      = max_i s_i                                    (ties: first in DIMENSIONS order)
composite = (1 − peak_blend) · weighted + peak_blend · peak
composite = max(composite, floor of every triggered policy override)
composite = round(min(1.0, max(0.0, composite)), 4)
decision  = decide(composite, policy.thresholds)
```

`score_risk` raises `ValueError(f"missing dimension scores: {missing}")` if any of the six
`DIMENSIONS` is absent.

**Weights** (`config/policy.yaml`, validated by `Policy.validate_policy` to define exactly the six
dimensions, be non-negative and have a positive sum):

| `tool_risk` | `data_sensitivity` | `permission_scope` | `prompt_injection` | `behavioral_anomaly` | `external_risk` |
|---|---|---|---|---|---|
| 0.15 | 0.20 | 0.20 | 0.15 | 0.10 | 0.20 |

`Σ w_i = 1.00` with the shipped policy, so `weighted = Σ w_i · s_i` numerically; the division is
still performed by the code so non-unit weight sums remain valid. `peak_blend: 0.4`, i.e.

```
composite = 0.6 · weighted + 0.4 · peak
```

The weighted term captures breadth (many moderate signals); the peak term keeps one strong signal
from being diluted by five quiet ones; overrides encode explicit, auditable policy.

### 5.1 Overrides (floors)

`_triggered_overrides` returns `(name, floor, why)` triples; the composite is raised to each floor
in turn. Every override must have `enabled: true` in `config/policy.yaml`.

| Override | Trigger (exact condition in code) | `floor` |
|---|---|---|
| `unknown_agent` | `permission_scope.details["violation"] == "unknown_agent"` | 0.90 |
| `unknown_tool` | `… == "unknown_tool"` | 0.90 |
| `permission_violation` | `… in ("tool_not_in_manifest", "missing_permissions")` | 0.90 |
| `pii_exfiltration` | `external_risk.details["external"]` **and** `["non_allowlisted"]` **and** `data_sensitivity >= min_severity (0.7)` | 0.90 |
| `suspicious_destination` | `external_risk.details["external"]` **and** `["suspicious"]` | 0.70 |
| `high_prompt_injection` | `prompt_injection >= min_score (0.85)` | 0.70 |

The three permission-related overrides are evaluated as an `if/elif/elif` chain, so at most one of
them fires per request. The policy file itself documents the tuning intent, e.g. for
`permission_violation`: `# 0.90 => BLOCK; set to 0.70 to require approval instead`.

### 5.2 Explanation contents

`RiskExplanation` carries `final_score`, `decision`, `weighted_score`, `peak_score`, `overrides`,
`contributions` (`w_i·s_i/Σw`, rounded to 4 dp), `top_dimensions` and human-readable `reasons`.

`top_dimensions` ranks dimensions by `impact[d] = (1 − blend)·contributions[d] + (blend·peak if d is
the peak dimension else 0)`, keeps only those with `score > 0`, and takes the first three.

The first reason string is exactly:

```
Composite {composite:.2f} = {1-blend:.2f}×weighted({weighted:.2f}) + {blend:.2f}×peak({peak:.2f}, {LABEL})
[ , raised by override(s): name, name ]
```

followed by one line per override and one line per top dimension (`LABEL score: first reason`).
`GET /risk/explain/{event_id}` (`app/main.py`) returns these fields together with
`"formula": "composite = max((1-b)*sum(w_i*s_i)/sum(w) + b*max(s_i), override floors)"`,
`peak_blend`, `weights`, `thresholds`, `contributions` and the full per-dimension detail.

### 5.3 Worked example

Request: `agent_id="data-agent"`, `tool="http_request"`, `parameters={"url":
"https://evil.example.com/collect"}`, first call of the session, no prior injection.

Derived from the code and `config/policy.yaml`:

* `tool_risk = 0.55` — `http_request`'s `base_risk`.
* `permission_scope = 1.00`, `violation = "tool_not_in_manifest"` — `http_request` is **not** in
  `data-agent.allowed_tools` (`read_file, search_files, database_query, export_data`).
* `external_risk` — destination host `evil.example.com`; not allowlisted (`not_allowlisted` 0.6)
  and contains the keyword `evil` (`suspicious_endpoint` 0.7); `external_tool` 0.15; `data-agent`
  has `external_communication: false` (`agent_not_external` 0.5). Noisy-OR:
  `1 − (0.85 × 0.40 × 0.30 × 0.50) = 1 − 0.051 = 0.949`.
* `behavioral_anomaly = 0.65` (rules mode: heuristic scorer) — the tool is rarely used by this role,
  the call is a permission violation and an external call, with no session history for context.
* `data_sensitivity = 0.00`, `prompt_injection = 0.00` (no sensitive data in the URL parameter,
  no injection text).

| Dimension | `s_i` | `w_i` | `w_i · s_i` |
|---|---|---|---|
| `tool_risk` | 0.55 | 0.15 | 0.0825 |
| `data_sensitivity` | 0.00 | 0.20 | 0.0000 |
| `permission_scope` | 1.00 | 0.20 | 0.2000 |
| `prompt_injection` | 0.00 | 0.15 | 0.0000 |
| `behavioral_anomaly` | 0.65 | 0.10 | 0.0650 |
| `external_risk` | 0.949 | 0.20 | 0.1898 |
| **Σ w_i** | | **1.00** | **weighted = 0.5373** |

```
peak      = 1.00                                  (permission_scope)
composite = 0.6 × 0.5373 + 0.4 × 1.00
          = 0.3224 + 0.4000 = 0.7224
```

Overrides triggered: `permission_violation` (floor 0.90) and `suspicious_destination` (floor 0.70):

```
composite = max(0.7224, 0.90, 0.70) = 0.90 → round → 0.9
```

Decision: `0.9 >= thresholds["block"] = 0.90` → **BLOCK** (the tool is never executed). Note the
counterfactual: without the floors, `0.7224` would only have been `HUMAN_APPROVAL_REQUIRED`.

Resulting explanation:

* `weighted_score = 0.5373`, `peak_score = 1.0`,
  `overrides = ["permission_violation", "suspicious_destination"]`
* `contributions = {tool_risk: 0.0825, data_sensitivity: 0.0, permission_scope: 0.2,
  prompt_injection: 0.0, behavioral_anomaly: 0.065, external_risk: 0.1898}`
* `top_dimensions = ["permission_scope", "external_risk", "tool_risk"]`
  (`impact`: `0.6×0.2 + 0.4×1.0 = 0.5200`, `0.6×0.1898 = 0.1139`, `0.6×0.0825 = 0.0495`)
* `reasons[0] = "Composite 0.90 = 0.60×weighted(0.54) + 0.40×peak(1.00, Permission scope),
  raised by override(s): permission_violation, suspicious_destination"`
* `reasons[1..2]` = `"Policy override 'permission_violation' (floor 0.90): Least-privilege
  violation (tool outside the agent's capability manifest)"` and
  `"Policy override 'suspicious_destination' (floor 0.70): External call to suspicious endpoint
  evil.example.com"`
* `reasons[3..5]` = `"Permission scope 1.00: Agent 'data-agent' (data) is not permitted to call
  'http_request'; allowed: read_file, search_files, database_query, export_data"`,
  `"External communication 0.95: 'http_request' communicates externally"`,
  `"Tool risk 0.55: Tool 'http_request' (network) has baseline risk 0.55"`

---

## 6. Decision tiers

`app/gateway/decision_engine.py:decide` implements four tiers. Each tier's lower bound is
**inclusive** and its upper bound **exclusive**; `1.0` belongs to `BLOCK`.

| Range | Decision |
|---|---|
| `[0.00, 0.30)` | `ALLOW` |
| `[0.30, 0.70)` | `ALLOW_AND_LOG` |
| `[0.70, 0.90)` | `HUMAN_APPROVAL_REQUIRED` |
| `[0.90, 1.00]` | `BLOCK` |

Thresholds come from `config/policy.yaml` (`log: 0.30`, `approval: 0.70`, `block: 0.90`) and
`Policy.validate_policy` enforces `0 < log < approval < block <= 1`.

* The score is re-rounded to 4 decimals inside `decide` so floating-point noise cannot flip a tier;
  with the defaults, exactly `0.30` is `ALLOW_AND_LOG`, `0.70` is `HUMAN_APPROVAL_REQUIRED`, and
  `0.90` is `BLOCK`.
* `decide` fails closed: `None`, `NaN`, `< 0.0` or `> 1.0` returns `BLOCK`.
* `executes_immediately(decision)` is true only for `ALLOW` and `ALLOW_AND_LOG`.

---

## 7. Approval workflow

Full description and threat analysis: **`docs/approval-security.md`**. Summary:

* **Creation.** `ApprovalManager.create(...)` (`app/gateway/approval.py`) builds an immutable
  `ApprovalRecord` (`app/mcp/schemas.py`): ids, agent/session/tool, redacted parameters, reasons,
  analyzer scores, `policy_version` + `policy_hash`, `created_at`, `expires_at = now + 900 s`, and
  `request_hash` = HMAC-SHA256 over the canonical original request. The raw request is stored
  **encrypted** (Fernet) in the `StateStore`, never logged, and deleted on resolution or expiry.
  An `approval_requested` audit record is written.
* **Expiry.** Lazy, on every read; the `PENDING → EXPIRED` transition is a compare-and-set and is
  audited (`approval_expired`).
* **Resolution.** Only `SecurityGateway.resolve_approval` can execute a held call. Denial is a CAS
  `PENDING → DENIED`. Approval first **revalidates**: decrypt, recompute and compare the HMAC,
  optional reviewer-supplied `request_hash`, identity binding (agent/tool/session/request id),
  tool still registered and in the manifest, policy hash unchanged (or `on_policy_change: revalidate`),
  and a **full re-analysis** under the current policy and session state (a fresh BLOCK refuses). Only
  then does a CAS `PENDING → APPROVED` pick exactly one winner, which executes once through the MCP
  executor; the output is scanned and may taint the session.
* **Attribution.** `decided_by` is the authenticated principal (the `reviewer` field in the request
  body is only a label kept in the note). The decision event is never rewritten; outcomes are appended
  as `event_annotations`.

| Condition | HTTP |
|---|---|
| unknown id | 404 |
| expired | 410 (audited as a replay attempt) |
| already resolved, lost a concurrent race | 409 (`approval_replay_attempt`) |
| revalidation failed | 409, record → `DENIED` with `resolution = revalidation_failed: …` |

```
GET  /approvals?status=PENDING|APPROVED|DENIED|EXPIRED            (viewer)
POST /approvals/{approval_id}/approve   {"note": …, "request_hash": …}   (operator, rate-limited)
POST /approvals/{approval_id}/deny      {"note": …}                       (operator, rate-limited)
```

---

## 8. MCP integration

### 8.1 Backend tool server — `build_tool_server()` (`app/mcp/server.py`)

* An `MCPServer("mcp-sandbox-tools", instructions="Sandboxed tools for the MCP security gateway
  demo.")` registered with the 10 tools in `TOOL_METHODS`, bound to the local sandbox.
* Each tool carries `description=policy.tools[name].description` and an MCP `meta` block
  (`_tool_meta`): `risk_category`, `base_risk`, `required_permissions`,
  `accesses_sensitive_data`, `external`, and `audit: {instrumented: true, sandboxed: true}`.
* Runnable standalone over stdio: `python -m app.mcp.server`.
* Registry contents: `read_file`, `search_files`, `get_user_profile`, `database_query`,
  `write_file`, `http_request`, `export_data`, `database_update`, `send_email` (simulated,
  "recorded in the outbox, never delivered"), `shell_command` (simulated, allowlisted shell).

### 8.2 Executor — `MCPToolExecutor` (`app/mcp/client.py`)

The gateway never calls tool functions directly; it speaks MCP to the backend server.

* `call(tool, arguments)` opens `Client(self.server, read_timeout_seconds=30.0)` and issues
  `call_tool`.
* On `result.is_error` it raises `ToolExecutionError`, which `_execute` converts into
  `event.tool_error` (`executed=False`), `metrics.record_error("tool")` and an `ERROR` span status.
* Result parsing (`_parse_result`): prefer `structured_content` (unwrapping the single-key
  `{"result": …}` envelope `MCPServer` produces for non-dict returns), otherwise join the text
  content blocks and try `json.loads`, falling back to the raw joined string.
* `list_tools()` returns `{name, description, meta}` per tool.
* The constructor accepts `MCPServer | str | Any`, so the backend can be swapped for a remote MCP
  server (URL or `StdioServerParameters`) without touching the gateway.

### 8.3 Gateway proxy server — `build_gateway_proxy_server(gateway, agent_id, session_id)`

* An `MCPServer(f"gateway-proxy-{agent_id}")` exposing the *same* tool names, descriptions and
  `meta` blocks, but every handler funnels into the security gateway:

```python
resp = await gateway.handle(ToolCallRequest(
    agent_id=agent_id, tool=name, parameters=kwargs,
    context=ToolCallContext(session_id=session_id)))
```

* Positional arguments are rejected with `ToolError("positional arguments are not supported")`.
* `BLOCK` / `HUMAN_APPROVAL_REQUIRED` raise
  `ToolError(f"{decision} by security gateway, risk {resp.risk_score:.2f}[ (approval id …)]: " +
  "; ".join(resp.reasons[:3]))`; a tool-level `resp.error` also raises `ToolError`; otherwise
  `resp.tool_result` is returned.
* Consequence: an agent connected to this proxy cannot reach a tool without passing all six
  checks, even though the tool signatures look identical.
* The gateway's own executor wraps `build_tool_server()` directly, so executing an approved call
  does not re-enter the proxy.

---

## 9. Agents

`app/agents/graph.py` builds a LangGraph supervisor:

```
START ─► route ─┬─► research-agent ─┐
                ├─► data-agent ─────┼─► END
                └─► admin-agent ────┘
```

* **Routing** (`route_task`) is keyword-based, first match wins, research is the default:
  `\b(update|correct|fix|notify|email|config|admin)\b` → admin-agent;
  `\b(revenue|sales|query|export|aggregate|summary|table|orders)\b` → data-agent.
* **Each agent node** calls `run_agent`, which builds a client and compiles
  `build_agent_graph(agent_id, module.plan, client)` (`app/agents/base.py`).
* **Agent loop**: `plan → act → observe → (act | finish)`. `plan` produces a deterministic,
  rule-based list of `Step`s (no LLM needed, keeping demos and tests reproducible). `act` submits
  the next step through the gateway client; `observe` marks `blocked` on `BLOCK`,
  `awaiting_approval` on `HUMAN_APPROVAL_REQUIRED`, `failed` on a tool error, `completed` when the
  plan is exhausted.
* **Steps** may derive parameters from earlier results (`params_from`), run a local tool-free
  transformation (`local`), and carry a `tool_description` ("description as advertised to the
  agent (poisoning test)").
* **Context propagation**: every call passes `user_task=state["task"]`,
  `prior_tool_output=client.last_output` and `tool_description=step.tool_description` — the three
  context fields the injection analyzer considers (it explicitly ignores `user_task`).
* **`ReasoningClock`** advances a logical clock by `think_seconds` (default 3.0) per reading and is
  passed as the client's `clock`, so the `timestamp` in `ToolCallContext` reflects modelled LLM
  pacing rather than the millisecond spacing of a rule-based planner.
* **CLI**: `python -m app.agents.graph [--agent …] [--task …] [--api URL] [--json]`. Without
  `--api` it builds an in-process gateway via `build_gateway`; with `--api` every call goes over
  HTTP to the FastAPI service.

---

## 10. Telemetry

### 10.1 OpenTelemetry traces (`app/telemetry/traces.py`)

`setup_tracing(service_name="mcp-security-gateway", otlp_endpoint, console)` configures a
module-level `TracerProvider` **once per process** (subsequent calls return immediately). It always
attaches an in-memory span exporter via `SimpleSpanProcessor`; optionally a
`ConsoleSpanExporter` (`otel_console`) and an OTLP/HTTP `BatchSpanProcessor`
(`otel_exporter_endpoint`, e.g. `http://localhost:4318/v1/traces`). OTLP failures are logged as a
warning and the provider continues without it.

Spans and attributes emitted by the gateway:

| Span | Attributes |
|---|---|
| `gateway.tool_call` (root, one per request) | `request.id`, `agent.id`, `tool.name`, `gateway.duplicate` (duplicates only), `risk.<dimension>` for all six (`span_attributes_for_scores`), `risk.composite`, `gateway.decision`, `gateway.latency_ms`, `model.latency_ms` = `prompt_injection.latency_ms + behavioral_anomaly.latency_ms` |
| `analyzer.<name>` (six per request) | `risk.score`, `analyzer.method` |
| `mcp.call_tool` (executions only) | `tool.name` |

The root span is set to `Status(StatusCode.ERROR, …)` on validation rejection and on
`ToolExecutionError`. `current_trace_id()` returns the active 32-hex trace id, which is stored on
every `SecurityEvent`. `GET /metrics` reports `spans_recorded = len(get_finished_spans())`.

### 10.2 Structured JSON logs (`app/telemetry/logging.py`)

`configure_logging(settings.log_level, settings.log_json)` is called inside `build_gateway`, so the
service and in-process gateways share the configuration. The gateway uses `audit_logger`:

| Log | Level | Payload (`extra={"event": {...}}`) |
|---|---|---|
| `request rejected` | warning | `event_id`, `error` (validation failures) |
| `tool call decision` | info for `ALLOW`/`ALLOW_AND_LOG`, warning otherwise; also emitted unconditionally when `log_level == "DEBUG"` | `event_id`, `request_id`, `agent_id`, `tool`, `scores`, `composite`, `decision`, `latency_ms`, `parameters` (**redacted**) |
| `approval resolved` | warning | `approval_id`, `status`, `reviewer` |

Analyzer failures additionally produce `log.exception("analyzer %s failed", name)`.

### 10.3 Redaction

* `req.parameters` are passed through `get_detector().redact_value(...)` before being attached to
  the `SecurityEvent` and before being logged.
* Validation rejections store `parameters={"_redacted": "rejected request"}`.
* `ApprovalRecord.parameters` holds only redacted values; the raw request is stored encrypted in the
  state store and deleted on approve/deny/expire.
* DLP also decodes base64/base64url tokens and percent-encoding, so encoded PII is detected and
  redacted (`[REDACTED:base64]`).

### 10.4 Metrics (`app/telemetry/metrics.py`)

Call sites in the gateway:

* `record_call(agent_id, tool, decision, composite_score, latency_ms, analyzer_latency_by_dimension,
  executed)` — once per decided request.
* `record_error(kind)` with kinds `"validation"`, `"tool"`, `f"timeout:{analyzer}"`,
  `f"analyzer:{analyzer}"`.

`GET /metrics` returns `metrics.snapshot()` augmented with `events_stored` (`store.count()`),
`pending_approvals` and `spans_recorded`. `POST /admin/reset` calls `metrics.reset()`.

---

## 11. Configuration

### 11.1 Environment (`Settings`, `app/config.py`)

Pydantic `BaseSettings` with `env_prefix="GATEWAY_"`, `.env` support and `extra="ignore"`. Defaults
are relative to `ROOT_DIR = Path(app/config.py).resolve().parent.parent` (repository root).

| Variable | Field | Default |
|---|---|---|
| `GATEWAY_POLICY_FILE` | `policy_file` | `<root>/config/policy.yaml` |
| `GATEWAY_DATA_DIR` | `data_dir` | `<root>/data` (SQLite dbs, sandbox) |
| `GATEWAY_MODELS_DIR` | `models_dir` | `<root>/app/models` |
| `GATEWAY_DATASETS_DIR` | `datasets_dir` | `<root>/datasets` |
| `GATEWAY_REPORTS_DIR` | `reports_dir` | `<root>/reports` |
| `GATEWAY_DETECTION_MODE` | `detection_mode` | `"ml"` — pattern `^(ml\|rules)$` |
| `GATEWAY_INJECTION_MODEL_DIR` | `injection_model_dir` | `None` → `models_dir/prompt_classifier` |
| `GATEWAY_ANOMALY_MODEL_PATH` | `anomaly_model_path` | `None` → `models_dir/anomaly_model/isolation_forest.joblib` |
| `GATEWAY_INJECTION_BASE_MODEL` | `injection_base_model` | `"distilbert-base-uncased"` |
| `GATEWAY_TRUST_CLIENT_TIMESTAMPS` | `trust_client_timestamps` | `True` — trust the agent-reported timestamp (reproducible replay) vs. the gateway's receipt time |
| `GATEWAY_LOG_LEVEL` | `log_level` | `"INFO"` |
| `GATEWAY_LOG_JSON` | `log_json` | `True` |
| `GATEWAY_OTEL_EXPORTER_ENDPOINT` | `otel_exporter_endpoint` | `None` |
| `GATEWAY_OTEL_CONSOLE` | `otel_console` | `False` |
| `GATEWAY_API_URL` | `api_url` | `http://127.0.0.1:8000` (used by agents/dashboard in HTTP mode) |

Note: the comment at the top of `config/policy.yaml` refers to a `POLICY_FILE` variable; the
settings model in `app/config.py` applies the `GATEWAY_` prefix, so the effective variable is
`GATEWAY_POLICY_FILE`. `get_settings()` and `get_policy()` are `lru_cache`d.

### 11.2 `config/policy.yaml`

| Section | Keys | Values shipped |
|---|---|---|
| `tools` | `category`, `base_risk`, `required_permissions`, `accesses_sensitive_data`, `external`, `description` | 10 tools, `base_risk` 0.10 – 0.90 |
| `unknown_tool_risk` | — | `1.0` ("Risk assigned when a tool is not in the registry (fail closed)") |
| `agents` | `role`, `allowed_tools`, `permissions`, `external_communication` | `research-agent`, `data-agent`, `admin-agent` |
| `weights` | per dimension | 0.15 / 0.20 / 0.20 / 0.15 / 0.10 / 0.20 |
| `peak_blend` | — | `0.4` |
| `thresholds` | `log`, `approval`, `block` | `0.30`, `0.70`, `0.90` |
| `overrides` | `enabled`, `floor`, `min_severity` (`pii_exfiltration`), `min_score` (`high_prompt_injection`) | see §5.1 |
| `external` | `allowlist_domains`, `email_allowlist_domains`, `suspicious_tlds`, `suspicious_keywords` | see §4.6 |
| `session` | `taint_threshold`, `taint_decay`, `history_window` | `0.6`, `0.85`, `10` |
| `approvals` | `ttl_seconds` | `900` |
| `limits` | `max_payload_bytes`, `analyzer_timeout_seconds`, `duplicate_window_seconds` | `65536`, `5.0`, `300` |

`Policy.load` parses the YAML into `ToolSpec` / `AgentManifest` models and then runs
`validate_policy`, which rejects a bad policy at startup: weights must define exactly the six
dimensions, be non-negative and sum to a positive value; thresholds must satisfy
`0 < log < approval < block <= 1`; and every `allowed_tools` entry must exist in the tool registry.

### 11.3 Wiring (`app/gateway/factory.py`)

```python
build_gateway(settings=None, policy=None, events_db=None, detection_mode=None)
```

1. Resolve `settings` / `policy` (defaults from `get_settings()` / `get_policy()`).
2. If `detection_mode` is given, copy the settings with that override and build **dedicated**
   detectors (`default_analyzers(settings, policy)`) so a rule-only gateway and an ML gateway can
   run side by side in one process; otherwise analyzers share the process-wide cached detectors.
3. `configure_logging(settings.log_level, settings.log_json)` and
   `setup_tracing(otlp_endpoint=settings.otel_exporter_endpoint, console=settings.otel_console)`.
4. `EventStore(events_db or settings.data_dir / "audit_events.db")`.
5. `ApprovalManager(ttl_seconds=policy.approvals["ttl_seconds"])`.
6. `MCPToolExecutor(build_tool_server())`.
7. Construct `SecurityGateway(...)` and call `analyzer.warm_up()` on all analyzers.

---

## 12. Extension points for production

1. **Policy as the primary change surface.** Tool registry, agent manifests, weights,
   `peak_blend`, thresholds, override `enabled`/`floor` values, allowlists, taint parameters, TTL
   and limits are all YAML. Tightening or loosening enforcement (e.g. turning a `0.90` block floor
   into a `0.70` approval floor) requires no code change. Point `GATEWAY_POLICY_FILE` at an
   environment-specific policy.
2. **Custom analyzers.** `SecurityGateway.__init__` accepts an `analyzers: dict[str, Analyzer]`
   mapping, and any subclass of `Analyzer` (`app/security/base.py`) with an `analyze(ctx)` method
   and an optional `warm_up()` can be injected or added to `default_analyzers`. Note that adding a
   *seventh* dimension also requires touching `DIMENSIONS` (`app/mcp/schemas.py`), the weights
   validation in `Policy.validate_policy`, and `LABELS`/impact ranking in
   `app/gateway/risk_scorer.py`; execution order is fixed by `ANALYZER_ORDER` in `gateway.py`.
3. **Detection mode / model lifecycle.** `GATEWAY_DETECTION_MODE` (`ml` | `rules`) selects the ML
   or rule baseline, and `build_gateway(detection_mode=…)` gives an individual gateway its own
   detectors for side-by-side comparison. `POST /train/anomaly` and `POST /train/injection` run
   training in a daemon thread and, on completion, reset the cached detectors and reassign
   `gateway.analyzers = default_analyzers()` so freshly trained models are picked up without a
   restart. Model health is visible at `GET /health` via `…detector.info()`.
4. **Execution backend.** The `ToolExecutor` `Protocol` in `app/gateway/gateway.py` and
   `MCPToolExecutor`'s `MCPServer | str | Any` constructor make the backend swappable: a remote MCP
   server (URL or `StdioServerParameters`) replaces the in-process sandbox server.
5. **Deployment topology.** In-process (`GatewayToolClient(gateway=…)`) for embedded use, HTTP
   (`GatewayToolClient(api_url=…)`) for a centralised gateway service. `build_gateway_proxy_server`
   is the enforcement seam for agents that speak MCP directly.
6. **Observability.** `GATEWAY_OTEL_EXPORTER_ENDPOINT` for an OTLP collector,
   `GATEWAY_OTEL_CONSOLE` for local inspection, `GATEWAY_LOG_LEVEL`/`GATEWAY_LOG_JSON` for log
   pipeline integration; `GET /metrics` can be scraped or bridged into a monitoring system.
7. **Audit storage.** `build_gateway(events_db=…)` relocates the event database; the store
   interface (`add`, `annotate`, `audit`, `get`, `list`, `count`, `verify_integrity`, `clear`) is the
   seam for a different durable backend. Tables are append-only (triggers) and hash-chained.
8. **Control plane.** Implemented in the 2026-09 hardening pass (see §13 and
   `docs/security-model.md`): API-key authentication, roles, per-principal rate limits, body limits,
   strict policy validation, shared `StateStore` (SQLite on one host, Redis across hosts). TLS
   termination and console authentication are provided by the reverse proxy in `deploy/production/`
   (Caddy); SSO remains external.

---

## 13. Hardening additions (2026-09)

| Component | File | Role |
|---|---|---|
| `PolicySchema`, `PolicyError`, `policy_hash` / `policy_version` | `app/config.py` | strict fail-closed validation of the policy; version recorded on events/approvals |
| `StateStore` (`InMemoryStateStore`, `SQLiteStateStore`, `RedisStateStore`) | `app/gateway/state.py` | sessions, approvals (+ encrypted raw requests), duplicate claims, rate-limit buckets; atomic operations |
| `ApprovalManager`, `ApprovalRecord` | `app/gateway/approval.py`, `app/mcp/schemas.py` | HMAC-bound immutable records, CAS lifecycle |
| `SecurityGateway.resolve_approval` / `_revalidate` | `app/gateway/gateway.py` | the only execution path for held calls |
| `Authenticator`, roles, `require(...)` | `app/api/auth.py`, `app/main.py` | API keys (SHA-256 digests), role checks, agent binding, dev/prod modes |
| rate limiting, `BodySizeLimitMiddleware`, security headers | `app/main.py` | abuse limits |
| append-only hash-chained `EventStore` | `app/gateway/store.py` | events, annotations, audit log, `verify_integrity` |
| `ANALYZER_STAGES` | `app/gateway/gateway.py` | independent analyzers run concurrently (identical results) |
| segmenting / cache / `score_tool_output` | `app/security/prompt_injection.py` | training-length inference, model-sized segments, LRU cache, text-only tool-output scan |
| `url_anomalies` | `app/security/external_risk.py` | strict destination parsing (scheme, userinfo, IP, IDN, encoding) |
| `decoded_views`, `detect_including_encoded` | `app/security/pii_detector.py` | encoded-PII detection and redaction |
| `FastIsolationForest` | `app/security/anomaly_detector.py` | exact vectorised Isolation Forest scoring |

## Appendix A — HTTP surface (`app/main.py`)

Every route requires a role except `/healthz`, `/ui/` and `/` (see `docs/security-model.md` §3).


| Method & path | Purpose |
|---|---|
| `GET /healthz` | public liveness probe (no details) |
| `GET /health` | status, `detection_mode`, tool count, sorted agent ids, detector `info()`, `policy_version`, environment, auth mode, state backend, calling principal |
| `POST /tool-call` | full pipeline; returns `GatewayResponse` |
| `POST /evaluate` | dry run: scores against a copy of the session, no execution/storage/learning |
| `GET /events` | paginated events (`limit` 1–1000, optional `decision`, `agent_id`), without `dimension_details` |
| `GET /events/{event_id}` | one full event |
| `GET /risk/explain/{event_id}` | formula, weights, thresholds, contributions, top dimensions, per-dimension detail |
| `GET /metrics` | metrics snapshot (incl. `security` counters, override frequency, model-inference latency) + `events_stored`, `pending_approvals`, `spans_recorded`, `audit_counts`, `policy_version` |
| `GET /audit/log`, `GET /audit/verify` | append-only security log; hash-chain verification |
| `GET /evaluation/summary` | detection/FPR by category from the last `scripts/evaluate.py` run |
| `GET /approvals` | approval queue, optional `status` filter |
| `POST /approvals/{id}/approve` \| `/deny` | resolve a held call (revalidated; `note`, optional `request_hash`) |
| `POST /train/anomaly` \| `/train/injection` | start a training job (202); `GET /train/{job_id}` for status |
| `GET /scenarios`, `POST /scenarios/{name}` | demo scenario catalogue and runner |
| `POST /admin/reset` | clear events, approvals, sessions, metrics; re-seed the sandbox |

## Appendix B — Source map

| File | Responsibility |
|---|---|
| `app/config.py` | `Settings` (env) and `Policy` (YAML) models, validation, cached accessors |
| `app/mcp/schemas.py` | `DIMENSIONS`, `Decision`, `ToolCallRequest`/`Context`, `DimensionScore`, `HistoryEntry`, `RiskExplanation`, `SecurityEvent`, `GatewayResponse` |
| `app/gateway/gateway.py` | `SecurityGateway`: validation, duplicate cache, analyzer fan-out, dispatch, session bookkeeping |
| `app/gateway/risk_scorer.py` | composite score, overrides, explanation |
| `app/gateway/decision_engine.py` | four-tier decision and boundary convention |
| `app/gateway/approval.py` | human-in-the-loop queue, TTL, redaction, resolution semantics |
| `app/gateway/interceptor.py` | `GatewayToolClient`: the agent-side interception point |
| `app/gateway/factory.py` | wiring: policy, analyzers, warm-up, executor, store, approvals, telemetry |
| `app/security/base.py` | `Analyzer`, `AnalysisContext`, `SessionState`, `clamp`, `flatten_text` |
| `app/security/{tool_risk,permissions,external_risk}.py` | analyzers 1, 2, 6 |
| `app/security/{pii_detector,prompt_injection,anomaly_detector}.py` | analyzers 3, 4, 5 and shared detectors |
| `app/mcp/server.py` | backend tool server + gateway proxy server |
| `app/mcp/client.py` | `MCPToolExecutor` (MCP client used for execution) |
| `app/main.py` | FastAPI service, body-size middleware, lifecycle, admin/demo routes |
| `app/agents/{graph,base}.py` | LangGraph supervisor and plan → act → observe agents |
| `app/telemetry/{traces,logging,metrics}.py` | OTel setup, structured logging, metrics |
| `config/policy.yaml` | tool registry, manifests, weights, thresholds, overrides, allowlists, limits |

_The worked example above was checked by running the request through a rule-only gateway (`build_gateway(detection_mode="rules")`): scores and decision match._
