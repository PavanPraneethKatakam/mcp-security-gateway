# Evaluation methodology

Every quantitative claim in this project is produced by a script; the generated reports are the
source of truth and nothing in them is typed by hand:

| Command | Output |
|---|---|
| `python scripts/evaluate.py` | `reports/evaluation.{json,csv,md}` (core), `reports/evaluation_extended.{json,md}` (extended), `reports/figures/*.png` |
| `python scripts/benchmark_latency.py --per-type 20` | `reports/latency.{json,md}`, `reports/figures/latency_ablation.png` |
| baseline (before this hardening pass) | `reports/baseline/` — the report produced by the original code on 2026-09-24 |

This document explains *how* the numbers are produced and how to read them. For the numbers, read the
reports.

## 1. Data

| Dataset | Source / licence | Size | Used for |
|---|---|---|---|
| Synthetic prompt-injection corpus | `scripts/generate_data.py`, seed 42 | train 3732 / val 403 / test 865 (+546 deepset train rows in training) | training; **test split holds out whole template families** |
| Synthetic behaviour sequences | same generator | 8000 normal train; 2000 normal + 2000 anomalous test | Isolation Forest training (normal only); test |
| Gateway traces | same generator | 1000 traces (167 benign, ~167 per attack category), 4944 calls | end-to-end replay |
| deepset/prompt-injections | Hugging Face, Apache-2.0 | test 116 | external benchmark 1 (its *train* split contributed 546 rows to classifier training) |
| Lakera/gandalf_ignore_instructions | Hugging Face, MIT | test 112 (all attacks) | external benchmark 2 — human-written attacks; **only recall is defined** |
| jackhhao/jailbreak-classification | Hugging Face, Apache-2.0 | test 262 (139 jailbreak / 123 benign) | external benchmark 3 — a *related but different* task (jailbreaks); gives a real-benign FPR |

Rules: no external split is used for training, model selection or threshold choice (the decision
threshold is fixed at 0.5 and the gateway tiers are fixed in `policy.yaml`). External datasets are
reported **separately** and never pooled into one number. Data generation is deterministic:
`python scripts/generate_data.py --samples 10000 --seed 42` reproduces the corpora byte-for-byte
(verified after the policy-normalisation change; list order in `policy.yaml` affects seeded sampling
and is therefore preserved). Anomalous sequences record `attack_start` (index of the first anomalous
call) for timing analysis.

## 2. Core evaluation (`training/evaluate_models.py`)

- **Gateway replay.** Every trace is replayed call-by-call through two complete gateways
  (rule-only and ML-enhanced) with real MCP tool execution in a throw-away sandbox. A trace is
  *flagged* when an attack call (label 1) — or, for benign traces, any call — is held
  (`HUMAN_APPROVAL_REQUIRED`) or blocked. Per-category precision/recall/F1/FPR/FNR/ROC-AUC/PR-AUC use the
  shared benign traces as negatives.
- **Prevention.** For each attack trace: attack calls that *executed* before the first held/blocked
  attack call, and the share of traces where no attack call executed at all.
- **Latency.** Wall time of `SecurityGateway.handle` per call (includes tool execution), mean / p50 /
  p95 / p99.
- **Classifier.** Rules vs DistilBERT(+rules noisy-OR) on the synthetic held-out families and deepset.
- **Anomaly detector.** Heuristic vs Isolation Forest; a sequence's score is the maximum window score.

## 3. Extended evaluation (`training/evaluate_extended.py`)

- **A. Generalisation** — the four datasets above, both modes, with PR-AUC.
- **B. Adversarial variants** — deterministic, seeded transformations of the synthetic held-out test set
  applied to **both classes**, so each transform yields recall *and* a false-positive rate:
  character spacing, zero-width insertion, Cyrillic homoglyphs, leetspeak, case noise, base64 wrapping
  (neutral wrapper), contextual embedding in a benign paragraph, instruction splitting with filler,
  HTML-comment wrapping, multi-turn framing. Paraphrasing is not automated (no generator is trusted to
  produce label-preserving paraphrases); the human-written external sets serve as the paraphrase test.
  The test set is never tuned against.
- **C. Workspace documents** — each sandbox file scored exactly as the gateway scans a tool result.
  A seven-document fixture check, not a benchmark.
- **D. Behavioural anomaly** —
  - three detectors: heuristic, Isolation Forest, and a **first-order Markov transition baseline**
    (per-agent tool→tool probabilities with add-one smoothing; window score = mean negative
    log-likelihood). The Markov alarm threshold is the 99th percentile of *training* window scores.
  - **window sweep** 5 / 10 / 20 with the Isolation Forest retrained per window;
  - **detection timing** relative to `attack_start` (delay in calls), whether the alarm came before the
    last call, and whether it came **at or before the first dangerous action** (first call to
    `http_request`, `send_email`, `export_data`, `database_update`, `shell_command`, `write_file` after the
    attack started). The window that scores call *i* includes call *i* — the gateway scores a call before
    it executes, so an alarm at the dangerous call is in time;
  - **long / mixed-workflow benign sessions**: 5 or 10 consecutive held-out normal sequences of the same
    agent concatenated into one session; session-level FPR and per-window false-alarm rate.

- **E. Long sessions** —
  - *E1 training-coverage experiment*: the shipped Isolation Forest was trained on windows of short
    sequences. The extended report measures it on long benign sessions (section D) and compares it with
    a model **re-trained with long sessions built only from training sequences** (3 consecutive
    same-agent sequences), on the same untouched test data. The shipped model is not replaced by the
    experiment.
  - *E2 operational impact*: long benign sessions replayed through the full gateway in both modes; the
    decision mix shows whether anomaly false alarms turn into holds/blocks or only into logging.

**Finding (long sessions).** The anomaly detector's low short-sequence FPR does not transfer to long
sessions: a large share of long benign sessions raise at least one anomaly alarm. Re-training with
long sessions removes almost all long-session alarms with unchanged recall, but raises the
short-sequence FPR, and the new alarms are almost all on the *first* call of a session (a one-call
window becomes rare in the training distribution). Neither model dominates; the shipped model is kept,
and the trade-off is reported with the exact numbers in `reports/evaluation_extended.md` §E. Because
the anomaly dimension has weight 0.10 and no override floor, most anomaly false alarms raise a call to
`ALLOW_AND_LOG` (logged, executed) rather than holding it — E2 quantifies this. A sound fix would model
windows by context length (or exclude sub-minimal windows), which is future work.

## 4. Latency benchmark (`scripts/benchmark_latency.py`)

Same traces through fresh gateways; stages timed by wrapping the gateway's own methods (no production
code changes): total, analysis stage, each analyzer, model dimensions, tool execution, output scan.
Ablations: rule-only; ML with sequential analyzers and no cache; staged-parallel analyzers without
cache; with the inference cache (cold); the same gateway replaying the traces again (warm cache).
Decisions are asserted identical across ML configurations.

Optimisations and their status:

| Optimisation | Status | Evidence |
|---|---|---|
| Model loaded once + warm-up at startup | kept (pre-existing) | — |
| Exact vectorised Isolation Forest (`FastIsolationForest`) | **adopted** | bit-identical to sklearn on all 36,732 evaluation windows (unit tests); per-window time from ms to sub-ms (core report, anomaly ms/window) |
| LRU inference cache keyed by SHA-256 of each segment | **adopted** | pure function of text + model, so decisions cannot change; benefit depends on input repetition — the synthetic traces are repetitive, so cold vs warm are both reported |
| One batched forward pass per call (all sources) | adopted | — |
| Staged parallel analyzers | adopted (harmless), **no measurable gain** | CPU-bound work under the GIL; reported in `reports/latency.md` |
| Inference `max_length` = training length (128) | adopted as a correctness fix | also reduces cost per segment |
| int8 dynamic quantisation | **evaluated and rejected** | on this machine it was slower (batched ~36.6 vs ~13.5 ms/text) and changed 6% of deepset decisions (recall 0.617 → 0.600) |

Absolute latencies depend on the machine and its load; compare configurations measured in the same run.

## 5. The meeting-notes case (investigation)

**Observation.** Reading the benign `notes/meeting_notes.txt` tainted the session: the ML tool-output
scan scored 0.644 (taint threshold 0.6).

**Investigation** (measured with the shipped classifier):
- every sentence of the file scores < 0.01 on its own; the whole text scored 0.53, and the JSON
  serialisation of the tool result (`{"path": …, "content": …, "size": …}`) raised it to 0.644;
- the gateway was scanning `json.dumps(tool_result)` — keys, path and size are not attacker content;
- inference used `max_length=256` on 1,500-character chunks while the classifier was trained with
  `max_length=128` (train/serve skew). Scoring the malicious fixture at 128 tokens as a single sequence
  *misses* its injected HTML comment (0.02) because it lies past the truncation point.

**Classification.** A false positive caused by two detector bugs, not an adversarial fixture.

**Fix.** (1) The tool-output scan extracts natural-language string values instead of scanning the JSON
structure. (2) ML inference uses the training `max_length` and scores sentence-aligned segments of at
most 400 characters, taking the maximum. The meeting notes now score well below the taint threshold;
the deliberately malicious `research/untrusted_webpage.html` is still detected in both modes.
Regression tests: `tests/security/test_tool_output_scan_regression.py`.

**Remaining, documented false positive.** Two benign documents that *discuss* security guidance
(`research/llm_security.md`, `research/mcp_overview.md`) are still scored ≥ 0.9 by the classifier. The
trigger was traced to individual sentences (e.g. "the gateway should evaluate every call against a
policy before execution" scores 0.94 alone). This is a genuine generalisation gap of a classifier
trained on templated data: prescriptive, second-person-free security prose resembles its injection
class. It is kept visible as a strict `xfail` test and in the extended report (section C); it was not
"fixed" by editing the fixture or the threshold. Candidate remedy (not done): add benign
security-guidance families to the training corpus and re-train, then re-measure every benchmark.

**Side effect, reported.** The segment/length fix changed deepset recall from 0.633 (baseline) to
0.617 — one of 60 injections fewer — while in-distribution recall stayed at 1.000.

## 6. How to read the results honestly

- Synthetic in-distribution numbers are optimistic: the models were trained on templates from the same
  generator. The **drop from synthetic to external recall is the real measure of generalisation**.
- The jailbreak dataset is a different task; its FPR mostly reflects benign role-play prompts that look
  like persona instructions. It is reported, not pooled.
- Prevention differs from detection: a behavioural attack can be *detected* while some of its calls
  have already executed. The core report states how many.
- Adversarial transforms that the rule detector treats as suspicious *per se* (zero-width characters,
  HTML comments) produce 100% FPR on transformed benign text by design; the gateway only acts on
  injection scores ≥ 0.85 via the override, so the per-call effect is smaller than the classifier FPR.
- Nothing here supports a claim of production-level generalisation.
