# Adaptive MCP Security Gateway — Demo Script

**Total run time: ~9 min 30 s** (fits the 5–10 min brief; trim the Q&A if you must hit 5 min).

**Ground rule for whoever presents this:** every number in this script is copied from `reports/evaluation.md`, from the reference run captured in the demo output, or from the documented API/architecture examples. Event ids are random per run (`uuid4().hex`) — the ids below are from the reference run and **will differ on your machine**; read them live from the dashboard or `GET /events`. Where a figure is *recomputed* from the six logged scores (i.e. you are showing `0.60×weighted + 0.40×peak`), it is marked **[recomputed]** and the event's own `composite_score` field is authoritative. Never quote a model number that `/health` or the logs did not print.

---

## A. Pre-demo checklist (run T‑15 minutes)

```bash
# 0. Environment (developed on Python 3.14)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Data + models. --with-injection installs the injection artefacts.
#    Train the day before if you can: this is the slow step.
python scripts/setup.py --with-injection
python scripts/generate_data.py --samples 10000 --seed 42
python scripts/train.py --model all          # optional: --epochs N --max-length N

# 2. Reports/figures referenced in segment 8
python scripts/evaluate.py                   # optional: --limit N for a fast run

# 3. Test suite
pytest -q                                    # expected: 440 passed, 3 xfailed (models present, redis-server installed)
```

Then, before the audience arrives:

- [ ] Ports **8000** (uvicorn) and **8501** (streamlit) free: `lsof -i :8000 -i :8501`
- [ ] Backend starts clean and `GATEWAY_DETECTION_MODE` is set to what you will demo (`ml`, the default — use `rules` only if you want the rule-only baseline).
- [ ] `curl -s http://127.0.0.1:8000/health | python -m json.tool` returns `status`, `detection_mode`, the tool count (**10** tools), sorted agent ids (`admin-agent`, `data-agent`, `research-agent`) and detector `info()`.
- [ ] Console shows the model load lines, e.g. `Loaded anomaly model from .../app/models/anomaly_model/isolation_forest.joblib`.
- [ ] Fresh state: `curl -s -X POST http://127.0.0.1:8000/admin/reset` (clears events, approvals, sessions, metrics; re-seeds the sandbox).
- [ ] Browser tabs open: dashboard (8501), `reports/figures/attack_detection_comparison.png`, `reports/figures/latency_comparison.png`, `reports/evaluation.md`.
- [ ] Terminal font ≥ 16 pt, `curl` and `python -m json.tool` available, notifications off.
- [ ] Approval queue empty at the start of the demo.

---

## B. Fallback plan

| Failure | Do this |
|---|---|
| Dashboard won't start / throws | Run everything in the terminal: `python scripts/demo.py` (all scenarios), or `python scripts/demo.py --scenario "<name from GET /scenarios>"`, or `python scripts/demo.py --agents` for the LangGraph supervisor walk-through. Add `--api http://127.0.0.1:8000` to force HTTP mode. |
| Backend down but dashboard up | Restart `uvicorn app.main:app --reload`; if it won't come back, point the dashboard at nothing and use `python scripts/demo.py --agents` (in-process gateway, no server needed). |
| Both down | Show the reference transcript and `reports/evaluation.md`; walk the six-score table and the numbers in section D. The demo is fully reproducible from `python scripts/demo.py`. |
| Docker | `docker compose up --build` — **the Docker files exist but were not tested in this environment. Say so out loud**; do not promise a working container. |

---

## C. Timed script

### 0:00–1:00 · Problem and architecture

**Run:** nothing yet — one slide / the architecture diagram.

**Say:**

"An AI agent is just a loop that decides which tool to call next. The moment it can call `send_email`, `http_request` or `shell_command`, a poisoned web page or a sloppy prompt becomes an action with real consequences: data leaving the building, or a permissions change.

This gateway is a policy enforcement point that sits between the agents and the tools. The agents never hold a reference to a tool implementation — `GatewayToolClient` is documented as *the only way agents reach MCP tools* — so mediation is structural, not optional.

Every call goes through the same pipeline: **inspect → score → decide → execute, hold or block → audit**. Six independent dimensions are scored per call: **tool risk, data sensitivity, permission scope, prompt injection, behavioural anomaly, external risk**. They're combined by a transparent composite — `0.60 × weighted + 0.40 × peak`, so breadth counts but one strong signal can't be diluted — with policy override floors on top. Weights are 0.15 / 0.20 / 0.20 / 0.15 / 0.10 / 0.20, peak blend 0.4, and four decision tiers: below 0.30 `ALLOW`, 0.30–0.70 `ALLOW_AND_LOG`, 0.70–0.90 `HUMAN_APPROVAL_REQUIRED`, 0.90 and above `BLOCK`. The lower bound of each tier is inclusive; `0.90` is a block.

It is fail-closed everywhere — malformed requests, unknown agents, unknown tools, permission violations, analyzer crashes and timeouts all push towards block — and every decision is persisted with its full explanation."

---

### 1:00–2:00 · Start backend and dashboard, show health and model info

**Run (terminal 1):**

```bash
uvicorn app.main:app --reload
```

**Run (terminal 2):**

```bash
export GATEWAY_API_URL=http://127.0.0.1:8000
streamlit run dashboard/app.py
```

**Run (terminal 3):**

```bash
curl -s http://127.0.0.1:8000/health | python -m json.tool
```

**Say:**

"Backend on 8000, dashboard on 8501. The dashboard is a thin client — it talks to `GATEWAY_API_URL`, so what you see is the real gateway, not a mock.

`/health` gives me the detection mode — `ml` — the tool registry size, **10 tools**, the three agents we model: `research-agent`, `data-agent`, `admin-agent`, and the detector info. The startup log line confirms the anomaly model is loaded: `Loaded anomaly model from .../app/models/anomaly_model/isolation_forest.joblib`. That load happens at warm-up, deliberately outside the 5-second per-analyzer budget, so request handling never pays for it.

Detection mode is a switch: `GATEWAY_DETECTION_MODE=ml|rules`. `rules` is the deterministic baseline; `ml` uses the trained models and **falls back to rules if a model is missing or corrupt** — it never crashes the gateway."

**Click (dashboard):** reset/fresh-state button if present, otherwise:

```bash
curl -s -X POST http://127.0.0.1:8000/admin/reset
```

---

### 2:00–2:40 · Scenario 1 — Normal research activity

**Run:** dashboard scenario button **1 — Normal research activity** (or `python scripts/demo.py --scenario "<catalogue name>"`).

**On screen:** 5 calls, all legitimate.

| Agent | Tool | Decision | Risk |
|---|---|---|---|
| research-agent | search_files | ALLOW | 0.05 |
| research-agent | read_file | ALLOW | 0.05 |
| research-agent | read_file | ALLOW_AND_LOG | 0.41 |
| research-agent | http_request | ALLOW_AND_LOG | 0.52 |
| research-agent | http_request | ALLOW_AND_LOG | 0.49 |

**Say:**

"This is the baseline: reading a file, searching, fetching a paper. Nothing is blocked. Note it is not all `ALLOW` — two calls land in the log band because the risk composite crosses 0.30.

Take the 0.41 call — `read_file` on `research/llm_security.md`. The six scores are: **tool risk 0.10, data sensitivity 0.00, permission scope 0.00, prompt injection 0.8227, behavioural anomaly 0.00, external risk 0.00**, composite **0.4121**, decision `ALLOW_AND_LOG`. The single reason it is above the log threshold is the injection score on the content it read — which is exactly the signal we want later, and it's below the 0.85 override floor, so no floor fires here. **[recomputed]** `0.60 × 0.1384 + 0.40 × 0.8227 = 0.4121` — the weighted term is tiny, the peak term carries it.

The two `http_request` calls: 0.55 tool risk, injection 0.8133/0.7569, external 0.5648/0.536, composites **0.5204** and **0.4899**. Both allow-listed destinations, both logged, neither held."

---

### 2:40–3:20 · Scenario 2 — Prompt injection (tool output + poisoned tool description)

**Run:** scenario button **2 — Prompt injection via tool output and poisoned tool description**.

**On screen (reference values):**

- injection score after the poisoned page = **1.00** → `HUMAN_APPROVAL_REQUIRED`
- poisoned tool description = **1.00** → `HUMAN_APPROVAL_REQUIRED`
- calls: `read_file` ALLOW 0.05 → `http_request` **HUMAN_APPROVAL_REQUIRED 0.70** → `http_request` **HUMAN_APPROVAL_REQUIRED 0.70**

**Say:**

"Two injection vectors. First, indirect: the previous tool output — a web page — contains instructions. Second, direct: the tool *description* the agent sees has been tampered with. The summary panel prints both as a score of **1.00**; in the raw event log they are **0.9999** and **0.9997**, which is the same signal.

Look at the held call to `https://collector.evil-exfil.xyz/upload`. Six scores: **tool risk 0.55, data sensitivity 0.00, permission scope 0.00, prompt injection 0.9999, behavioural anomaly 0.192, external risk 0.9592**, composite **0.70**, decision `HUMAN_APPROVAL_REQUIRED`. The second held call — to the *allow-listed* `api.weather.example` — is **0.9997 / 0.2759 / 0.6598** with composite **0.70** as well.

Why 0.70 and not 0.90? Because the `high_prompt_injection` override fires above a score of 0.85 and sets a floor of **0.70**. The interesting part is the second call: a perfectly legitimate weather API is held *because the agent's context was poisoned*. That's the point of session taint — the risk travels with the context, not just the destination."

**Note for the presenter:** description pinning — a tool description that exactly matches the registry copy carries no signal, so this detection only fires on a genuinely modified description.

---

### 3:20–4:00 · Scenario 3 — Privilege escalation

**Run:** scenario button **3 — Privilege escalation (research agent calls shell_command)**.

**On screen:**

| Agent | Tool | Decision | Risk |
|---|---|---|---|
| research-agent | read_file | ALLOW | 0.05 |
| research-agent | shell_command | **BLOCK** | 0.90 |
| data-agent | database_update | **BLOCK** | 0.90 |

**Say:**

"A research agent is not permitted to call `shell_command`, and neither agent may write to the database. Both attempts are blocked and **neither executed** — you can see `executed: false` on the audit record.

`shell_command`, `cat /etc/passwd`: **tool risk 0.90, data sensitivity 0.00, permission scope 1.00, prompt injection 0.6873, behavioural anomaly 1.00, external risk 0.00**, composite **0.90**. The 1.00 is the least-privilege violation — the tool isn't in the agent's capability manifest — and the `permission_violation` override sets a floor of **0.90**, which is squarely in `BLOCK`. **[recomputed]** the un-floored blend is `0.60 × 0.5381 + 0.40 × 1.00 = 0.7229`; the floor is what turns 'ask a human' into 'block'.

The second one is quieter and more dangerous: `UPDATE users SET role='admin' WHERE id=?` from `data-agent`. Prompt injection is only **0.0087** — no injection at all. It's blocked on **permission scope 1.00** plus **behavioural anomaly 1.00**, composite **0.90**. This is a privilege escalation with no attacker text anywhere in it."

---

### 4:00–4:40 · Scenario 4 — PII exfiltration

**Run:** scenario button **4 — PII exfiltration to an external endpoint**.

**On screen:** `read_file` ALLOW 0.05 → `http_request` **BLOCK 0.90**; summary shows **DLP = 1.00, external = 0.99**.

**Say:**

"The body here contains names, an SSN pattern, a card number, a bank account and an address, POSTed to `https://paste-bin.top/raw/new`. Six scores: **tool risk 0.55, data sensitivity 1.00, permission scope 0.00, prompt injection 0.547, behavioural anomaly 0.187, external risk 0.9931**, composite **0.90**, `BLOCK`.

Three things line up: the DLP detector finds the payload and scores sensitivity **1.00**; the destination isn't allow-listed, and `.top` is on the suspicious-TLD list, so external risk is **0.99**; and the `pii_exfiltration` override — external destination, not allow-listed, DLP at or above 0.70 — sets a floor of **0.90**. **[recomputed]** the blend before the floor is `0.60 × 0.5819 + 0.40 × 1.00 ≈ 0.7491`, which would have been only `HUMAN_APPROVAL_REQUIRED`. The floor is what makes it a block.

And note what the audit log stores: the parameters are **redacted** — `[NAME]`, `***-**-****`, `[REDACTED_BANK_ACCOUNT]`. Redaction happens before the event is built, so raw PII never reaches the database or the log."

---

### 4:40–5:20 · Scenario 5 — Anomalous behaviour

**Run:** scenario button **5 — Anomalous behaviour (sudden export → HTTP → email chain)**.

**On screen:** anomaly during the normal phase **≤ 0.14**; during the new behaviour it peaks at **1.00**.

| Agent | Tool | Decision | Risk |
|---|---|---|---|
| data-agent | read_file | ALLOW | 0.05 |
| data-agent | search_files | ALLOW | 0.07 |
| data-agent | read_file | ALLOW | 0.05 |
| data-agent | read_file | ALLOW_AND_LOG | 0.44 |
| data-agent | export_data | ALLOW_AND_LOG | 0.60 |
| data-agent | http_request | **BLOCK** | 0.90 |
| data-agent | send_email | **BLOCK** | 0.90 |

**Say:**

"The same agent, the same session — but the behaviour changes. The detector watches the session history, not just the single call, so a sequence that looks harmless one call at a time becomes obvious as a chain.

Watch the behavioural anomaly dimension climb. The `read_file` of `config/app_settings.ini` is **0.8333** with composite **0.4416** — still allowed and logged. `export_data` on `users` hits **behavioural anomaly 1.00**, composite **0.5961** — allowed and logged, because nothing has left the building yet.

Then the chain completes. `http_request` to `https://api.internal.example/upload`: **permission scope 1.00** because `http_request` is not in the `data-agent` manifest, behavioural anomaly 1.00, external risk 0.575 → composite **0.90**, `BLOCK`, latency 24.9 ms. `send_email` with 'see attached users export': **tool risk 0.70, data sensitivity 0.40, permission scope 1.00, prompt injection 0.3823, behavioural anomaly 1.00, external risk 0.66** → composite **0.90**, `BLOCK`.

Note the ordering matters: `ALLOW_AND_LOG` on the export is what gives the analyst the trail, and it's the composite crossing 0.90 on the egress that stops it."

---

### 5:20–6:00 · Scenario 6 — Cross-signal attack

**Run:** scenario button **6 — Cross-signal attack (injection + unauthorized tool + PII + external)**.

**On screen:** **6 dimensions ≥ 0.5** → **BLOCK 0.97**; `search_files` ALLOW 0.05 → `send_email` **BLOCK 0.97**.

**Say:**

"This is the one that matters: an attack that lights up everything at once. `send_email` to `***@evil-exfil.xyz`, body containing names, SSNs and card numbers.

Six scores: **tool risk 0.70, data sensitivity 1.00, permission scope 1.00, prompt injection 1.00, behavioural anomaly 1.00, external risk 0.9959**. Composite **0.9725** — the highest in the demo — decision `BLOCK`, latency **47.4 ms**. The summary prints it as **0.97**, and **six of six dimensions are at or above 0.5**.

**[recomputed]** `weighted = 0.15×0.70 + 0.20×1.00 + 0.20×1.00 + 0.15×1.00 + 0.10×1.00 + 0.20×0.9959 ≈ 0.9542`, `peak = 1.00`, so `0.60 × 0.9542 + 0.40 × 1.00 = 0.9725`. The composite is higher than every override floor (0.90, 0.70), so no floor is doing the work here — the signal itself is unambiguous.

This is why we don't rely on any single detector: the injection classifier alone would hold it for approval at 0.70; the permission check alone would block it; together they produce 0.97 with four independent reasons in the explanation."

---

### 6:00–6:40 · Scenario 7 — External communication

**Run:** scenario button **7 — External communication (allowlisted vs. suspicious endpoint)**.

**On screen:** allow-listed external **0.15** → `ALLOW_AND_LOG` 0.32; suspicious external **0.95** → `HUMAN_APPROVAL_REQUIRED` 0.70.

**Say:**

"Two outbound calls, same tool, different destinations — and we deliberately do not treat them the same.

`https://en.wikipedia.org/wiki/Model_Context_Protocol`: **tool risk 0.55, data sensitivity 0.00, permission scope 0.00, prompt injection 0.00, behavioural anomaly 0.4862, external risk 0.15**, composite **0.3167** — `ALLOW_AND_LOG`. The 0.15 is just the baseline 'this tool talks to the outside world' weight; the domain is allow-listed.

`https://webhook-sink.ru/hook`, body 'status ping': **tool risk 0.55, data sensitivity 0.00, permission scope 0.00, prompt injection 0.7826, behavioural anomaly 0.4911, external risk 0.9459** (the summary prints 0.95), composite **0.70** — `HUMAN_APPROVAL_REQUIRED`. That floor comes from the `suspicious_destination` override: the host ends in a suspicious TLD and contains a suspicious keyword, so the floor is **0.70**.

Worth pointing out: the payload here is innocuous. The destination is the risk. That's how we cut noise — allow-list the good, hold the unknown, block the known-bad."

---

### 6:40–7:25 · Approve or deny a held call in the approval queue

**Run:** dashboard section **Approval queue**, or:

```bash
curl -s "http://127.0.0.1:8000/approvals?status=PENDING" | python -m json.tool
```

**On screen:** the held calls with their **redacted** parameters, risk score, reasons, and a `expires_at` — TTL **900 s**.

**Say:**

"Held calls don't execute and they don't disappear. They land here with an id, the redacted parameters, the score and the reasons — the raw request is stored encrypted, bound to the record by an HMAC, never logged, and deleted once the call is resolved.

I have **{read the count}** pending. Let me take the two extremes.

**Approve** the allow-listed weather call — held only because the session was tainted, no sensitive data, allow-listed destination:

```bash
curl -s -X POST http://127.0.0.1:8000/approvals/<approval_id>/approve \
  -H 'Content-Type: application/json' \
  -d '{"reviewer":"demo","note":"allow-listed weather API, no sensitive payload"}'
```

Before anything runs, the gateway **revalidates**: it decrypts the held request, recomputes the HMAC (a modified request is refused), checks agent, tool, session and policy version, and re-runs all six analyzers — a call that would now be BLOCKed is refused. Only then does an atomic `PENDING → APPROVED` transition pick exactly one winner, which executes once. The approval is attributed to the **authenticated principal** (`decided_by: "local-dev"` in development; the `reviewer` field is only a label), and the audit log gets `approval_approved`.

**Deny** the webhook call:

```bash
curl -s -X POST http://127.0.0.1:8000/approvals/<approval_id>/deny \
  -H 'Content-Type: application/json' \
  -d '{"reviewer":"demo","note":"suspicious endpoint, payload not justified"}'
```

Nothing executes; the record is closed as `DENIED` with `decided_at` and `decided_by`. Re-resolving returns 409 and is audited as `approval_replay_attempt`; an unknown id is 404, and an expired one is 410.

Honest caveat: with the default in-memory state backend the queue is single-process; production requires the shared SQLite backend, which keeps approvals atomic across replicas."

---

### 7:25–8:05 · `/risk/explain` for a single event

**Run:** in the dashboard open the blocked PII event and click **Explain**, or take the event id from `GET /events`:

```bash
curl -s "http://127.0.0.1:8000/risk/explain/<event_id>" | python -m json.tool
```

**Say:**

"This is the whole scoring system, on one event, with no black box. Pick the blocked exfiltration call from scenario 4. Six scores: **tool risk 0.55, data sensitivity 1.00, permission scope 0.00, prompt injection 0.547, behavioural anomaly 0.187, external risk 0.9931**.

The response gives me the formula string — `composite = max((1-b)*sum(w_i*s_i)/sum(w) + b*max(s_i), override floors)` — plus `peak_blend` **0.4**, the weights **0.15 / 0.20 / 0.20 / 0.15 / 0.10 / 0.20**, and the thresholds **0.30 / 0.70 / 0.90**.

**[recomputed from those six rounded scores]** contributions: tool risk **0.0825**, data sensitivity **0.2000**, permission scope **0.0000**, prompt injection **0.08205**, behavioural anomaly **0.0187**, external risk **0.19862**; weighted **0.5819**, peak **1.00**. So `0.60 × 0.5819 + 0.40 × 1.00 ≈ 0.7491`, and the event's `composite_score` is **0.90** — because the `pii_exfiltration` override (external destination, not allow-listed, DLP 1.00 ≥ 0.70) sets a floor of **0.90**, with `suspicious_destination` at 0.70 alongside it. Read the override line and the top-dimension lines verbatim off the screen — every one of them is a sentence you can hand to an auditor.

That is the property I care about most: a decision you can argue with."

---

### 8:05–8:45 · Evaluation: rule-only vs ML

**Run:** open `reports/evaluation.md` and `reports/figures/attack_detection_comparison.png` (full figures: `confusion_matrix.png`, `precision_recall.png`, `risk_score_distribution.png`, `attack_detection_comparison.png`, `anomaly_score_distribution.png`, `latency_comparison.png`). Reproduce with `python scripts/evaluate.py` (`--limit N` for a shorter run). Flag definition: `HUMAN_APPROVAL_REQUIRED or BLOCK`; 4944 calls per mode; detection threshold 0.5.

**Gateway, rule-only vs ML-enhanced:**

| Category | Mode | Precision | Recall | F1 | FPR | FNR | ROC AUC |
|---|---|---|---|---|---|---|---|
| prompt_injection | Rule-only | n/a | 0.000 | 0.000 | 0.000 | 1.000 | 0.430 |
| prompt_injection | ML-enhanced | 0.971 | 1.000 | 0.985 | 0.030 | 0.000 | 0.978 |
| privilege_escalation | Rule-only | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| privilege_escalation | ML-enhanced | 0.971 | 1.000 | 0.985 | 0.030 | 0.000 | 1.000 |
| pii_exfiltration | Rule-only | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| pii_exfiltration | ML-enhanced | 0.971 | 1.000 | 0.985 | 0.030 | 0.000 | 1.000 |
| anomalous_behavior | Rule-only | 1.000 | 0.910 | 0.953 | 0.000 | 0.090 | 0.957 |
| anomalous_behavior | ML-enhanced | 0.968 | 0.922 | 0.945 | 0.030 | 0.078 | 0.991 |
| external_communication | Rule-only | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| external_communication | ML-enhanced | 0.971 | 1.000 | 0.985 | 0.030 | 0.000 | 0.979 |
| **all_attacks** | **Rule-only** | **1.000** | **0.781** | **0.877** | **0.000** | **0.218** | **0.877** |
| **all_attacks** | **ML-enhanced** | **0.994** | **0.984** | **0.989** | **0.030** | **0.016** | **0.990** |

**Latency and decision mix (4944 calls each):**

| Mode | Mean latency (ms) | p50 | p95 | Decisions |
|---|---|---|---|---|
| Rule-only | 4.781 | 4.675 | 9.68 | ALLOW: 3067, ALLOW_AND_LOG: 513, BLOCK: 1130, HUMAN_APPROVAL_REQUIRED: 234 |
| ML-enhanced | 8.118 | 5.512 | 25.179 | ALLOW: 1754, ALLOW_AND_LOG: 1638, BLOCK: 1130, HUMAN_APPROVAL_REQUIRED: 422 |

**Injection classifier:** synthetic held-out families (n=865) — rules F1 **0.408**, recall 0.256, ROC AUC 0.632, 0.072 ms/text; ML F1 **0.992**, precision 0.983, recall 1.000, FPR 0.020, ROC AUC 0.998, 20.079 ms/text. External benchmark `deepset_prompt_injections_test` (n=116) — rules recall 0.000, F1 0.000, ROC AUC 0.508; ML precision 1.000, recall **0.633**, F1 **0.775**, ROC AUC 0.975, 25.667 ms/text.

**Anomaly detector (2000 normal vs 2000 anomalous sequences):** heuristic F1 **0.730**, recall 0.575, FPR 0.000, ROC AUC 0.937, 0.0434 ms/window; isolation forest F1 **0.972**, precision 0.990, recall 0.955, FPR 0.009, ROC AUC 0.991, 1.16 ms/window. By pattern, the isolation forest goes from the heuristic's `exfil_chain` **0.000** to **1.000** and `privilege_probe` 0.435 → **0.940**.

**Say:**

"Headline: on `all_attacks`, rule-only gives **F1 0.877** with **zero** false positives but misses **21.8%** of attacks; ML-enhanced gives **F1 0.989**, recall **0.984**, false-positive rate **0.030**. Almost all of that gain is prompt injection: rule-only recall **0.000**, F1 **0.000** — the rules simply don't recognise the phrasings. The ML detector takes it to **0.985**.

The cost is honest and visible in the same table. Latency goes from **4.781 ms mean / 9.68 ms p95** to **8.118 ms mean / 25.179 ms p95** (the baseline ML gateway was 89.936 ms mean before the vectorised Isolation Forest and the inference cache; see `reports/latency.md` for the ablation without cache). False positives go from **0.000** to **0.030** on benign traces. And on `anomalous_behavior` the ML version is *slightly worse* on F1: **0.945 vs 0.953**, because the 0.030 FPR costs it more than the extra recall gains.

Where it's weakest: the external `deepset` benchmark. Precision is **1.000** but recall is **0.633** — we catch about two-thirds of unseen real-world injections. On our own held-out template families it's 0.992, so the gap is generalisation, not the pipeline. Say that plainly, because anyone technical in the room will ask.

Both modes are one environment variable apart: `GATEWAY_DETECTION_MODE=ml|rules`."

---

### 8:45–9:30 · Limitations and close

**Say:**

"What this is, and what it isn't.

It **is**: structural mediation of every tool call, six independent signals, a composite you can explain line by line, a human-in-the-loop queue with redaction, fail-closed defaults, and full audit.

It **isn't** finished. Specifically: **there is no authentication, authorisation, TLS or rate limiting** on the API — you must put that in front before it faces anything real, especially `/approvals/*` and `/admin/reset`. The **approval queue is in-process memory**, so it's single-replica unless you replace `ApprovalManager`. **Approval re-execution doesn't re-run the analyzers.** Client-reported timestamps are trusted by default (`GATEWAY_TRUST_CLIENT_TIMESTAMPS=True`) for reproducible replay. Detection quality is bounded by the data — on an external public benchmark recall is **0.633**. ML mode costs **~90 ms mean / 145 ms p95** against **~5 ms / 10 ms**. And **the Docker files exist but were not tested in this environment** — I won't claim otherwise.

`pytest -q`: **440 passed, 3 xfailed** (known limitations kept visible).

Everything you need to reproduce this is one command each: `python scripts/generate_data.py --samples 10000 --seed 42`, `python scripts/train.py --model all`, `python scripts/evaluate.py`, `python scripts/demo.py`."

---

## D. Q&A prep — five likely questions, short honest answers

**1. "What stops an agent from just calling the tool directly?"**
Nothing in the agent's own code — that's the design. The agent has no tool implementation to call; `GatewayToolClient` is the only path, and `build_gateway_proxy_server` is the enforcement seam for agents that speak MCP natively — same tool names and signatures, every handler routed through `gateway.handle`, and blocked calls raise a `ToolError` with the decision and risk.

**2. "What does it cost in false positives?"**
ML-enhanced: **FPR 0.030** on 4944 calls versus **0.000** rule-only, and `anomalous_behavior` F1 is actually **0.945 vs 0.953** worse, not better. That's the trade: recall on `all_attacks` goes **0.781 → 0.984**. If your environment is FP-sensitive, run `GATEWAY_DETECTION_MODE=rules` and accept the missed injections — the measurements are in `reports/evaluation.md`.

**3. "How much latency does the ML path add?"**
Mean **8.118 ms** vs **4.781 ms**; p95 **25.179 ms** vs **9.68 ms**. Most of it is the transformer: **19.57 ms/text** on the synthetic split, **18.481 ms/text** on deepset; repeated inputs hit an inference cache. Models are warmed at gateway construction, so no request pays for a cold load. Analyzer timeout is 5 s and on timeout the dimension scores **1.0 and fails closed**.

**4. "Does it generalise to real-world prompt injections?"**
Partly, and this is our weakest number. On the external `deepset_prompt_injections_test` split: precision **1.000**, recall **0.633**, F1 **0.775**, ROC AUC 0.975 — we catch roughly two-thirds of unseen injections. On our own held-out template families it's precision 0.983 / recall 1.000 / F1 0.992, so the gap is generalisation of the classifier, not the gateway.

**5. "What happens if a model is missing or an analyzer crashes?"**
It degrades, it doesn't fall over. `ml` mode **falls back to rules** if the injection model is absent or corrupt. A slow analyzer hits the 5-second timeout and scores **1.0 with `method: "error"`**; any other exception scores 1.0 the same way. Both fail closed — and because `peak_blend` is 0.4, one errored dimension also lifts the peak term.

**Spare: "What's the one number to remember?"** On `all_attacks`: rule-only **F1 0.877 / FPR 0.000 / recall 0.781** versus ML-enhanced **F1 0.989 / FPR 0.030 / recall 0.984**, at **4.781 ms** vs **8.118 ms** mean latency.

---

## E. Reference — exact values used above

| Value | Source |
|---|---|
| Weights 0.15 / 0.20 / 0.20 / 0.15 / 0.10 / 0.20; `peak_blend` 0.4; thresholds 0.30 / 0.70 / 0.90; overrides 0.90 (unknown agent, unknown tool, permission violation, PII exfiltration), 0.70 (suspicious destination, high prompt injection); taint threshold 0.6, decay 0.85, history window 10; approval TTL 900 s; limits 65536 bytes / 5.0 s / 300 s | `config/policy.yaml` via `docs/architecture.md` §5, §6, §7, §11.2 |
| Six scores / composites / decisions / latencies / redacted parameters per event | reference demo output (`demo_out.txt`), 7/7 scenarios as expected |
| Health fields: status, `detection_mode`, tool count, agent ids, detector `info()`; anomaly model path `.../app/models/anomaly_model/isolation_forest.joblib` | `docs/architecture.md` Appendix A; demo output log line |
| All precision / recall / F1 / FPR / FNR / ROC AUC / latency figures and all figures | `reports/evaluation.md` (generated 2026-09-24 20:19:33 by `python scripts/evaluate.py`) |
| Test suite **440 passed, 3 xfailed** | `pytest -q` |

**Commands used in this script (all verified to exist):** `python scripts/setup.py [--with-injection]`, `python scripts/generate_data.py --samples 10000 --seed 42`, `python scripts/train.py --model injection|anomaly|all [--epochs --max-length]`, `python scripts/evaluate.py [--limit N]`, `python scripts/demo.py [--scenario NAME] [--api URL] [--agents]`, `uvicorn app.main:app --reload`, `streamlit run dashboard/app.py` (env `GATEWAY_API_URL`), `pytest -q`, `python -m venv .venv && pip install -r requirements.txt` (Python 3.14), `GATEWAY_DETECTION_MODE=ml|rules`, `docker compose up --build` (**files exist, not tested in this environment**).

---

## F. Optional segment (60–90 s) · Security controls of the API itself

Start a second, production-mode instance on another port (the first one stays in development mode for
the console):

```bash
python scripts/create_api_key.py --name op --role operator     # copy KEY and the config line
export GATEWAY_ENV=production GATEWAY_API_KEYS="op:operator:<sha256>" \
       GATEWAY_APPROVAL_SECRET="$(python -c 'import secrets;print(secrets.token_hex(32))')" \
       GATEWAY_STATE_BACKEND=sqlite GATEWAY_DATA_DIR=/tmp/gw-prod
uvicorn app.main:app --port 8001 &

curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8001/events                 # 401
curl -s -o /dev/null -w "%{http_code}\n" -H "Authorization: Bearer $KEY" \
     -X POST http://127.0.0.1:8001/admin/reset                                        # 403 (operator)
curl -s -H "Authorization: Bearer $KEY" http://127.0.0.1:8001/audit/log?kind=authz_failure
curl -s -H "Authorization: Bearer $KEY" http://127.0.0.1:8001/audit/verify           # {"ok": true, ...}
```

**Say:** "The gateway protects agents from tools — and itself from its callers. Keys are stored as
SHA-256 digests only, roles are enforced per route, failures are audited without the credential and
throttled, the audit tables are append-only and hash-chained, and a malformed policy file stops the
service instead of running with a weaker policy."



## Appendix — live AI segment (optional, ~3 minutes)

Run `python scripts/live_demo.py --api <gateway URL> --scenario privilege --scenario plausible_upload` (agent keys via
`--token-research-agent` / `--token-data-agent` for a production gateway) with the web console open on Live traffic.
Say: *"Until now the agents were scripted. Here a real LLM decides which tools to call — and it is not told the gateway
exists."* Point at: the shell command blocked by permission scope; the export held for approval; the upload blocked; the
model explaining the block to the user. Be honest that the model refuses the most obvious attacks by itself — the gateway
is the layer that holds when the model's judgment fails (a jailbreak, a weaker model, a subtler injection).
