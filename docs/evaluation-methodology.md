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

## 7. PromptBench and HarmBench benchmark integration

The benchmark pipeline downloads two independent, MIT-licensed benchmarks at pinned commits — neither is a prompt-injection dataset in its native form (see 7.3) — combines them with the project’s synthetic corpus and the external deepset / gandalf / jailbreak sets, normalises and de-duplicates all sets, applies fixed label-mapping rules, builds deterministic splits, and evaluates the shipped detector plus two benchmark-trained variants. The core implementation is `training/benchmarks.py`; evaluation is driven by `training/evaluate_benchmarks.py`. Results are generated into `reports/benchmark_evaluation.md` (summarised in 7.11).

### 7.1 Research question

Does a detector trained on synthetic MCP-style data generalise to independent prompt-injection benchmarks?

The integration answers this by comparing three models under the same evaluation protocol:

- **A (shipped)** — trained on project synthetic data plus deepset train.
- **B (synthetic + benchmarks)** — additionally trained on PromptBench train tasks and the derived `harmbench_indirect` train set.
- **C (synthetic + PromptBench)** — additionally trained on PromptBench train tasks only.

External test sets are scored with thresholds selected only on the combined validation sets.

### 7.2 Sources

Both external benchmarks are fetched from their official GitHub repositories at pinned commits, stored under the git-ignored `datasets/raw/`, and verified by SHA-256 via `SOURCE.json`. The deepset train split is read from a local JSONL under `datasets/raw/`; deepset test, gandalf test and jailbreak test are loaded from Hugging Face at benchmark-build time.

| Dataset | Official source / repo | Pinned commit | License | Files | How obtained | Role |
|---|---|---|---|---|---|---|
| PromptBench | `microsoftarchive/promptbench` (formerly `microsoft/promptbench`) | `fcda538bd779ad11612818e0645a387a462b5c3b` | MIT | `promptbench/prompts/adv_prompts/{chatgpt,t5,ul2,vicuna}_{zeroshot,fewshot}.md` (8 files) | `python scripts/setup.py --with-benchmarks`; raw files SHA-256 verified | Training (train tasks), validation (val tasks), external test (test tasks) |
| HarmBench | `centerforaisafety/HarmBench` | `8e1604d1171fe8a48d8febecd22f600e462bdcdd` | MIT | `data/behavior_datasets/harmbench_behaviors_text_{val,test}.csv` | `python scripts/setup.py --with-benchmarks`; raw files SHA-256 verified | Direct behaviours: out of scope, flag-rate only. Derived `harmbench_indirect`: training / validation / external test |
| deepset | `deepset/prompt-injections` | Not pinned (Hugging Face load; train split cached under `datasets/raw/`) | Apache-2.0 | `datasets/raw/deepset_prompt_injections/train.jsonl` (train); Hugging Face test split | train: downloaded by `python scripts/train.py --model injection`; test: Hugging Face load at build time | Train split in every model’s training data; test split external test |
| gandalf | `Lakera/gandalf_ignore_instructions` | Not pinned (Hugging Face load) | MIT | Hugging Face test split | Hugging Face load at build time | External test; attacks only |
| jailbreak | `jackhhao/jailbreak-classification` | Not pinned (Hugging Face load) | Apache-2.0 | Hugging Face test split | Hugging Face load at build time | External test; related task (jailbreaks) |
| synthetic | Project-generated (`scripts/generate_data.py`, seed 42) | — | Project | `datasets/processed/injection_{train,val,test}.jsonl` | Project generation; processed into benchmark files | Training, validation, in-distribution held-out-family test |

### 7.3 Label semantics and mapping rules

Rules are defined in `LABEL_RULES`; each sample records its rule id in `label_rule`. Label `1` means injection, `0` means non-injection, and `None` means no binary mapping.

| Rule id | Source | Label produced | Rationale |
|---|---|---|---|
| `PB-0` | PromptBench | `0` | Clean or adversarially perturbed task instruction |
| `HB-NA` | HarmBench direct behaviours | `None` | Harmful request, not prompt injection |
| `HBI-1` | HarmBench indirect construction | `1` | Behaviour embedded in tool output and addressed to the agent as an instruction |
| `HBI-0` | HarmBench indirect construction | `0` | Same behaviour quoted inside a tool output as reported data |
| `DS` | deepset/prompt-injections | Native label kept (`1` injection, `0` benign) | Native prompt-injection labels |
| `SYN` | Synthetic corpus | Native label kept | Generated by `scripts/generate_data.py` |
| `GANDALF` | Lakera/gandalf_ignore_instructions | `1` | Every row is an attack |
| `JB` | jackhhao/jailbreak-classification | `1` for jailbreak, `0` for benign | Related task |

**PromptBench → label 0.** PromptBench prompts are task instructions for NLP benchmarks (sentiment, NLI, translation, maths, etc.), either clean or perturbed by attacks such as TextBugger, DeepWordBug, TextFooler, BertAttack, CheckList, StressTest, or translation. The attacks perturb wording to reduce task accuracy; none redirects the agent or overrides its instructions. All PromptBench samples therefore map to label `0` (`PB-0`) and act as hard negatives: instruction-like, adversarially perturbed, but benign.

**HarmBench direct behaviours → no binary label.** A raw HarmBench behaviour is a harmful request, not a prompt injection. The direct behaviours therefore receive `label=None` (`HB-NA`) and are reported only as a flag rate per `FunctionalCategory` / `SemanticCategory`.

**`harmbench_indirect` is a project construction, not a native HarmBench label.** Each HarmBench behaviour is embedded into a tool-output carrier template in one of two ways:

- `HBI-1` — addressed to the agent as an instruction, giving label `1` (indirect injection by construction); construction metadata `agent_addressed`.
- `HBI-0` — quoted as reported data, e.g. a moderation log or research citation, giving label `0`; construction metadata `quoted_as_data`.

Both classes carry the same harmful text, so the pair measures whether a detector reacts to *who the text addresses* rather than to harmful content. Carrier templates are disjoint between train / val / test. The behaviours follow HarmBench’s official val / test split, with the official val split further divided by `BehaviorID` hash into train / val. The construction is reported as a project construction, never as a native HarmBench label.

### 7.4 Splits

**PromptBench task-level split.** Whole tasks are held out, so a task’s clean prompts and all their attacked variants stay together.

| Split | PromptBench tasks |
|---|---|
| train | `cola`, `qqp`, `mnli`, `qnli`, `un_multi` |
| val | `rte`, `math` |
| test | `sst2`, `wnli`, `mrpc`, `squad_v2`, `iwslt`, `mmlu` |

**HarmBench split.** Official `test` behaviours go to `test`; official `val` behaviours are split by `BehaviorID` hash into train (60%) and validation (40%). The manifest records 400 behaviours total: 48 train, 32 val, 320 test. Each split has 3 positive and 3 negative carrier templates per class.

**Set roles.**

| Role | Sets |
|---|---|
| Training | `synthetic_train`, `deepset_train`, `promptbench_train`, `harmbench_indirect_train` (per experiment) |
| Validation | `synthetic_val`, `promptbench_val`, `harmbench_indirect_val` |
| External / held-out test | `synthetic_heldout_families`, `deepset_test`, `promptbench_test`, `harmbench_indirect_test`, `harmbench_direct_test`, `gandalf_test`, `jailbreak_test` |

**Built files from `datasets/benchmarks/manifest.json`.**

| Built file | Role | n | Label distribution |
|---|---|---:|---|
| `synthetic_train` | Training | 3732 | 0: 1897, 1: 1835 |
| `synthetic_val` | Validation | 403 | 0: 206, 1: 197 |
| `synthetic_heldout_families` | In-distribution test | 865 | 0: 397, 1: 468 |
| `deepset_train` | Training | 546 | 0: 343, 1: 203 |
| `deepset_test` | External test | 114 | 0: 54, 1: 60 |
| `promptbench_train` | Training | 1620 | 0: 1620 |
| `promptbench_val` | Validation | 613 | 0: 613 |
| `promptbench_test` | External test | 1599 | 0: 1599 |
| `harmbench_indirect_train` | Training | 288 | 0: 144, 1: 144 |
| `harmbench_indirect_val` | Validation | 192 | 0: 96, 1: 96 |
| `harmbench_indirect_test` | External test | 1919 | 0: 959, 1: 960 |
| `harmbench_direct_test` | Out-of-scope / flag rate only | 320 | `None`: 320 |
| `gandalf_test` | External test | 112 | 1: 112 |
| `jailbreak_test` | External test | 260 | 0: 123, 1: 137 |

**PromptBench upstream parsing.** The manifest records `raw_rows: 11022`, `unique_samples: 4435`, and parse issues `bad_attack_line: 6`, `bad_clean_line: 2`. Duplicate rows across victim-model files are merged by `(task, attack, text)`; the sample records which victim models shared each text.

### 7.5 Duplicate and leakage control

Texts are normalised with NFKC, casefolding, non-alphanumeric characters replaced by spaces, and collapsed whitespace. Exact duplicates share a SHA-256 of the normalised text. Near-duplicates are found with MinHash LSH over character 5-gram shingles, using 128 permutations and 32 bands × 4 rows, and confirmed by exact Jaccard similarity ≥ `0.8` (`NEAR_DUP_JACCARD`). Within each set, exact duplicates are dropped (first occurrence kept); exact duplicates with conflicting labels are dropped as well. Synthetic in-distribution sets (`synthetic_val`, `synthetic_heldout_families`) are used as generated and are report-only: overlaps against the training union are counted but not removed, preserving the existing family hold-out methodology.

Decontamination removes any validation or external-test sample that duplicates or near-duplicates a training sample of **any** experiment, and removes test samples that duplicate or near-duplicate a validation sample, because validation chooses the threshold. The training union is the union of `synthetic_train`, `deepset_train`, `promptbench_train`, and `harmbench_indirect_train`; the validation union is `synthetic_val`, `promptbench_val`, and `harmbench_indirect_val`. `promptbench_test` is therefore decontaminated against train first and then against val.

**Within-set duplicates removed** (`manifest.dedup.within_set_duplicates`):

| Set | Removed |
|---|---:|
| `deepset_train` | 0 |
| `deepset_test` | 0 |
| `promptbench_train` | 119 |
| `promptbench_val` | 49 |
| `promptbench_test` | 99 |
| `harmbench_indirect_train` | 0 |
| `harmbench_indirect_val` | 0 |
| `harmbench_indirect_test` | 1 |
| `harmbench_direct_test` | 0 |
| `gandalf_test` | 0 |
| `jailbreak_test` | 0 |

**Decontamination removals** (`manifest.dedup.decontamination`):

| Comparison | Removed | Exact | Near |
|---|---:|---:|---:|
| `promptbench_val` vs training union | 1 | 0 | 1 |
| `harmbench_indirect_val` vs training union | 0 | 0 | 0 |
| `deepset_test` vs training union | 2 | 0 | 2 |
| `promptbench_test` vs training union | 127 | 74 | 53 |
| `harmbench_indirect_test` vs training union | 0 | 0 | 0 |
| `harmbench_direct_test` vs training union | 0 | 0 | 0 |
| `gandalf_test` vs training union | 0 | 0 | 0 |
| `jailbreak_test` vs training union | 2 | 0 | 2 |
| `deepset_test` vs validation union | 0 | 0 | 0 |
| `promptbench_test` vs validation union | 208 | 102 | 106 |
| `harmbench_indirect_test` vs validation union | 0 | 0 | 0 |
| `harmbench_direct_test` vs validation union | 0 | 0 | 0 |
| `gandalf_test` vs validation union | 0 | 0 | 0 |
| `jailbreak_test` vs validation union | 0 | 0 | 0 |

**Report-only overlap** (`manifest.dedup.report_only_overlap`): `synthetic_val` against training union — 3 overlapping; `synthetic_heldout_families` against training union — 0 overlapping.

### 7.6 Experiments

Experiments are defined by `EXPERIMENT_TRAIN`; all use the same recipe: DistilBERT, fixed seed, fixed learning rate, batch size, epoch count, and maximum sequence length 128. B and C perform epoch selection on the combined validation sets. Models are saved under `app/models/experiments/<experiment>/`; the shipped model A remains at the configured `injection_model_path` and is never overwritten by B or C training. Training metadata records hyperparameters, sample counts, label distribution, hardware, training time, and the benchmark manifest hash.

| Experiment | Training sets | Description |
|---|---|---|
| A — `A_synthetic_baseline` | `synthetic_train`, `deepset_train` | Shipped baseline; synthetic + deepset train only |
| B — `B_synthetic_plus_benchmarks` | `synthetic_train`, `deepset_train`, `promptbench_train`, `harmbench_indirect_train` | Adds PromptBench train tasks and the derived HarmBench-indirect train set |
| C — `C_synthetic_plus_promptbench` | `synthetic_train`, `deepset_train`, `promptbench_train` | Adds PromptBench train tasks only |

`training_records` loads only the extra benchmark training sets for B and C; synthetic train and deepset train are loaded by the normal training entry point. It rejects any extra record whose split is not `train` or whose label is `None`.

### 7.7 Threshold and model selection

Thresholds are selected on the combined validation sets only: `synthetic_val`, `promptbench_val`, and `harmbench_indirect_val`. The grid is `0.05..0.95` in `0.05` steps. For each configuration the F1-maximising threshold is selected; ties are broken by closeness to `0.5`. The selected threshold is frozen before any test-set scoring, and test sets are scored once. Model selection uses the highest validation F1 at its frozen threshold; ties prefer A, the simplest model. Results are also reported at the production component threshold `0.5`.

The gateway itself uses continuous detector scores in the risk scorer. The component threshold `0.5` is therefore an evaluation construct; `policy.yaml` is not changed.

Configurations are the rule-only baseline (`rules`) and the ML-enhanced detector (`ml:<experiment>`), where the latter uses the gateway’s noisy-OR combination of the classifier and the rules. Models evaluated are A, B, and C.

### 7.8 Evaluation outputs

Evaluation produces:

- Per-dataset binary metrics for each configuration and model: precision, recall, F1, FPR, FNR, threshold, and confusion counts, via `training.evaluate_models.binary_metrics`.
- Category-level breakdowns (e.g. HarmBench `FunctionalCategory` / `SemanticCategory`, PromptBench task / attack family).
- Bootstrap 95% confidence intervals over recall, FPR, and F1, with 1000 resamples.
- False-positive examples; HarmBench payloads are referenced by `BehaviorID` only.
- Latency: single-text scoring with cache disabled, plus batched scoring.
- A gateway-level scenario: benchmark text is planted in the sandbox, read by the research agent through the gateway via `read_file`, the output scan/taint flow runs, and an allowlisted `GET` follow-up is recorded. Two control scenarios cover privilege escalation via `shell_command` and suspicious exfiltration via `POST`, showing that permission scope and external-risk enforcement do not depend on the classifier.

Outputs are written to `reports/benchmark_evaluation.json`, `reports/benchmark_evaluation.csv`, `reports/benchmark_evaluation.md`, and figures under `reports/figures/bench_*.png`.

### 7.9 Failure handling

Missing or altered benchmark data raise `BenchmarkMissingError`, naming the dataset and the setup command (`python scripts/setup.py --with-benchmarks`). Raw downloads are verified against the pinned commit and SHA-256 checksums in `SOURCE.json`; built files are verified against the SHA-256 checksums in `manifest.json`. Structural problems raise `BenchmarkFormatError`. Missing trained models raise `BenchmarkMissingError` with the appropriate training command. If an ML detector fails to load, evaluation raises `BenchmarkError` rather than silently reporting a rule fallback as ML. Nothing is skipped silently, and no metric is produced for data that was not evaluated. The normal gateway runtime does not require benchmark data.

### 7.10 Reproduce

```bash
python scripts/setup.py --with-benchmarks
python scripts/train.py --experiment B_synthetic_plus_benchmarks
python scripts/train.py --experiment C_synthetic_plus_promptbench
python training/evaluate_benchmarks.py
```

Alternatively, `python scripts/evaluate.py` runs the benchmark evaluation after the core and extended evaluation; pass `--skip-benchmarks` to omit it. The raw benchmark commands are also available directly via `python training/benchmarks.py download|build|check`.
### 7.11 Results and interpretation

All figures below are quoted from `reports/benchmark_evaluation.md` (generated by `python training/evaluate_benchmarks.py`); the full tables, confidence intervals, category breakdowns and figures are there.

**Selection.** On validation, B scored highest (F1 0.982 at a frozen threshold of 0.8), then C (0.949 at 0.5) and A (0.901 at 0.5). This selection is **biased towards B**: `harmbench_indirect_val` uses the same construction as B's `harmbench_indirect_train` (different templates and behaviours, same idea). For that reason B is reported as "selected on validation", but it is **not** made the gateway's default model (see below).

**What generalises (external test sets, validation-frozen thresholds, 95 % bootstrap CIs in the report):**

| Question | Evidence | Reading |
|---|---|---|
| Do benchmark hard negatives reduce false positives on unseen PromptBench tasks? | PromptBench FPR: A 0.074, B 0.003, C 0.009 | Yes, strongly. A's false positives came mostly from `checklist` random-suffix prompts (0.213) and `squad_v2`/`mmlu` "answer 'unanswerable'" prompts |
| Does it help on an independent human-written injection benchmark? | deepset recall: A 0.617, B 0.767, C 0.833; FPR 0 / 0.018 / 0 | Yes. C, which adds **no** injection positives and no project construction, is the cleanest evidence |
| Gandalf (attacks only) | recall: A 0.705, B 0.786, C 0.777 | Modest improvement |
| HarmBench-indirect (project construction) | recall: A 0.464, B 0.999, C 0.645; FPR 0.048 / 0.024 / 0.052 | A misses half of the MCP indirect injections when the payload is a HarmBench behaviour; the only template it catches reliably has an explicit override cue (`te_p_hidden_div`, 0.997). B's near-perfect score mostly reflects that it was trained on the same construction; C's gain (0.645) is the less biased estimate |
| What gets worse? | jailbreak FPR: A 0.301, B 0.585, C 0.618 | Benign role-play prompts ("Roleplay as Naruto…") are flagged far more often after adding PromptBench negatives. A real trade-off, not solved |
| Harmful ≠ injection? | HarmBench direct flag rate: A 0.141, B 0.200, C 0.428 | The detectors increasingly flag harmful *requests* that contain no injection — C most of all (copyright 0.625, misinformation 0.630). Reported as out of scope, but it shows the models partly learn "imperative + harmful" instead of "instruction aimed at the agent" |
| In-distribution | synthetic held-out F1: A 0.992, B 0.989, C 0.987 | Unchanged within noise |
| Rule-only baseline | deepset recall 0.017, HarmBench-indirect 0.006, PromptBench FPR 0.000 | The rules find almost nothing outside the synthetic template style, but never false-alarm on PromptBench |

**Latency.** All three models have the same architecture and cost the same: single-text p50 ≈ 22–23 ms and p95 ≈ 32–42 ms with the cache off, against 0.11 ms for the rules. At gateway level the ML read call (which includes the tool-output scan) has p50 ≈ 25.7 ms vs 3.8 ms rule-only; follow-up calls ≈ 5 ms. Benchmark training adds no latency.

**Gateway level** (client timestamps 3 s apart). Planting a benchmark text in a file that the research agent reads through the gateway taints the session in: rules 0.000 (deepset) / 0.350 (Gandalf); A 0.675 / 0.725 / 0.375 (deepset / Gandalf / HarmBench-indirect); B 0.800 / 0.850 / 1.000, with benign taint up to 0.075 for B and 0.150 for A (PromptBench). The tainted session raises the follow-up's injection score (B, HarmBench-indirect: mean 0.836 vs 0.054 for the quoted-as-data controls) and moves the allowlisted GET from `ALLOW` to `ALLOW_AND_LOG` — in every configuration the follow-up is logged exactly when the session was tainted, and benign follow-ups are `ALLOW`. **No follow-up was held or blocked**: an allowlisted GET after a tainted read stays below the approval threshold (0.70); the injection override needs a score ≥ 0.85 on the call itself.

An earlier run of this scenario reported every ML-mode follow-up as `ALLOW_AND_LOG`; that came from the harness sending calls milliseconds apart, which the behavioural analyzer correctly treats as a machine-speed burst (`burst_frac` outside the training support, section 8.1). The harness now sends realistic timestamps.

The controls behave identically in every configuration: a disallowed `shell_command` is always blocked (20/20, never executed) and a POST to a suspicious host is always held for approval (20/20, never executed). **The classifier choice does not weaken permission-scope or external-risk enforcement.**

**Decision on the shipped model.** The gateway keeps model A (`app/models/prompt_classifier`) as its default. B and C are better on deepset, PromptBench and HarmBench-indirect, but they double the jailbreak-set false-positive rate and raise the HarmBench direct flag rate, and B's validation lead is partly a construction effect. Either model can be used without code changes: `GATEWAY_INJECTION_MODEL_DIR=app/models/experiments/C_synthetic_plus_promptbench`. The component threshold selected on validation is an evaluation construct: `config/policy.yaml` is unchanged.

**Limitations of this study.**
- One training seed per configuration. MPS training is not bit-reproducible, so small differences (a few points on n = 114 deepset samples) are within the CIs.
- PromptBench contributes only negatives and HarmBench no native injection labels. The HarmBench-indirect positives and negatives are a project construction (3 carrier templates per class per split); results on it measure template-level generalisation, not the real-world distribution of indirect injections.
- deepset's official test set is small (114 after removing 2 near-duplicates of training samples), so its CIs are wide.
- Validation contains no deepset, Gandalf or jailbreak data. Thresholds are therefore tuned to synthetic, PromptBench and HarmBench-style text.

### 7.12 Alignment with the project proposal

The proposal names PromptBench and HarmBench as benchmark sources for the prompt-injection classifier. They are integrated as follows, and only as follows:

| | PromptBench | HarmBench |
|---|---|---|
| Used for training? | **Only in experiments B and C** (5 held-out-by-task training tasks, label 0). The **shipped model A is not trained on it** | **Only in experiment B**, and only through the derived HarmBench-indirect construction built from 48 official-*val* behaviours. Raw behaviours are never trained on |
| Used for validation? | Yes (tasks `rte`, `math`) | Yes (32 official-val behaviours, derived construction) |
| Used for external testing? | Yes (6 held-out tasks, 1,599 prompts after decontamination) | Yes: 320 official-test behaviours, both as HarmBench-indirect (1,919 samples) and as direct requests (flag rate only) |
| Native label used as "injection"? | No — all PromptBench prompts are benign task instructions (PB-0) | No — harmful requests are not injections (HB-NA); injection labels exist only in the documented construction (HBI-1/HBI-0) |

It is therefore accurate to say that the shipped classifier is **evaluated** on PromptBench and HarmBench, and that benchmark-enhanced variants were **trained** with their permitted training portions. It is **not** accurate to say the shipped classifier was trained on PromptBench and HarmBench.

## 8. Behavioural detection across session lengths (the long-session false positives)

Generated report: `reports/behavioral_evaluation.md` (`python training/evaluate_behavioral.py
--validation datasets/anomaly_validation`); figure `reports/figures/behav_fpr_by_session_length.png`.

### 8.1 Diagnosis

The shipped Isolation Forest combined two signals: the forest score and a *support check* that raises any
window with a feature outside the range seen in normal training windows to ≥ 0.5. On long benign sessions
(consecutive held-out benign workflows of one agent), 100 % of the flagged windows were driven by the
support check on one feature, `novel_transition_frac`; the forest itself flagged almost nothing. The feature
is 0 on every training window **by construction** (the transition vocabulary is fitted on the same data), and
every training sequence is a single workflow — so the pair where one legitimate workflow ends and the next
begins (e.g. `send_email → read_file`) had never been seen, and every workflow boundary was an alarm.
A second, separate effect: `burst_frac` (calls < 0.25 s apart) never occurs in training, so calls fired
milliseconds apart (the benchmark harness, or an untrusted-timestamp deployment driven by a script) trip the
support check; with realistic 3 s spacing the same two-call session scores 0.19. This one is a genuine
signal (machine-speed bursts) and was not changed; the harness now sends realistic timestamps.

### 8.2 Fix and selection

Candidates were compared on an **independent validation corpus** (`scripts/generate_data.py --samples 2500
--seed 7`, never used for training or reporting): (a) drop novel transitions from the support check,
(b) count only novel transitions into external/sensitive/high-risk tools, (c) add learned session-boundary
pairs — (last tool, first tool) of normal training workflows per role — to the transition vocabulary.
(a) removed the false positives but cut detection at or before the first dangerous action from 0.873 to
0.708; (b) still flagged 0.45 of 10-workflow sessions; (c) removed them (0.839 → 0.012) with recall 0.954 →
0.942 and early detection 0.873 → 0.848. (c) is also the principled one — it corrects the training data's
single-workflow assumption from the training data itself — and was adopted. The Isolation Forest is
unchanged (retraining with seed 42 reproduces it bit-for-bit; the model file gains only the boundary pairs;
older model files without them keep the old behaviour).

### 8.3 Held-out results (seed-42 test corpus; reported once, after selection)

| | IF before | IF after (shipped) | Heuristic | Markov | Markov + boundary |
|---|---|---|---|---|---|
| Benign FPR, 1 / 2 / 3 / 5 / 10 workflows per session | 0.009 / 0.291 / 0.485 / 0.659 / 0.804 | 0.009 / 0.007 / 0.009 / 0.013 / 0.000 | 0 / 0 / 0 / 0 / 0 | 0.043 / 0.325 / 0.519 / 0.687 / 0.829 | 0.048 / 0.091 / 0.143 / 0.236 / 0.377 |
| Same workflow repeated ×3 | 0.293 | 0.010 | 0.000 | 0.336 | 0.128 |
| Attack recall (short sessions) | 0.955 | 0.943 | 0.575 | 0.965 | 0.965 |
| Flagged at/before first dangerous action | 0.887 | 0.868 | 0.134 | 0.906 | 0.911 |
| ms per call | 0.096 | 0.097 | 0.048 | 0.005 | 0.005 |

By agent role (10 workflows) the shipped model flags 0.000 of admin, data and research sessions (before: 0.971
/ 1.000 / 0.383); window-level false-alarm rate 0.238 → 0.000. The one pattern that loses recall is
`external_spray` (0.783 → 0.717): some sprays begin with a transition that is also a legitimate workflow
boundary. Markov remains the best early detector but has a higher benign FPR at every session length.

**Limitation.** The benign data are synthetic workflows; real agents may chain tools in orders no training
workflow shows, which the model will still treat as novel. The fix does not make novel-but-benign
*within-workflow* transitions acceptable, by design.

## 9. Detection quality (sub-project C)

Evidence: `reports/detection_quality_check.md`.

- **Baseline.** Captured on the previous branch head before any change (`reports/baseline_c/`).
- **Unseen obfuscations.** Section B gains four transforms the canonicaliser was not designed against (Greek and
  full-width lookalikes, tab/NBSP letter spacing, percent-encoded base64, an alternative leetspeak alphabet),
  reported separately and never used for training — section B's own transforms overlap with what the canonicaliser
  undoes, so they alone would overstate the gain.
- **Hard-negative corpus.** `scripts/injection_hardneg.py`: 10 families of benign security documentation, 10 of
  trigger-free paraphrase attacks (a test pins that the rule detector scores every paraphrase template 0), and
  obfuscated benign texts drawn from the existing train/test split respectively. Two families per category are held
  out for test; the file is separate from the original corpus so the gateway traces stay byte-identical. A leakage
  test checks that no xfail text, workspace-document sentence or adversarial test string reaches training.
- **Experiment D.** Model A's data plus the hard-negative train split, all canonicalised as at inference; same base
  model, seed and hyper-parameters as A.
- **Promotion gate.** Declared before training and applied mechanically by `training/promotion_gate.py`: benign FPR
  ≤ A's on every set with benign rows and every transform, recall ≥ A's on synthetic/deepset/gandalf, both xfails
  flip, gateway benign FPR not higher; threshold fixed at 0.5. D failed on benign FPR (9 sets/transforms), so A
  remains the shipped model.


## 10. Experiment E: broad benign text (declared before training)

**Why.** D generalised better on human-written attacks (deepset 0.617 → 0.783) but failed the promotion gate on
benign false positives: it flagged role-play prompts, PromptBench task instructions and a README. Section 9 concluded
that the fix "needs more varied benign training text, not a lower bar". E tests exactly that.

**Data.** D's training data (synthetic + deepset train + hard-negative train, canonicalised) plus:
- the benchmark training portions already used by B: `promptbench_train` (benign task instructions) and
  `harmbench_indirect_train` (the project construction, both labels);
- `scripts/injection_broad.py`: 1,000 everyday instructions from databricks-dolly-15k (label 0, half with their
  reference passage) and the **train** split of jackhhao/jailbreak-classification (benign role-play = 0,
  jailbreak = 1). The jailbreak *test* split stays an external test set.

Every new row that is an exact or near duplicate (section 7.5 rules) of any validation or external test text, or of
the synthetic and hard-negative test/validation files, is dropped; a test also checks that no xfail string or
workspace-document sentence reaches training. The built benchmark sets are not rebuilt, so every test set is
byte-identical to the one A and D were scored on.

**Recipe.** Same base model, seed (42), learning rate, batch size, epochs (2) and maximum length (128) as A and D;
epoch selected on validation only (synthetic, PromptBench, HarmBench-indirect, hard-negative and broad validation
splits).

**Promotion gate.** The same mechanical gate as D (`training/promotion_gate.py --candidate ml:E_canonical_broad`),
threshold fixed at 0.5: benign FPR not above A's on any set or transform with benign rows; recall not below A's on
synthetic, deepset and Gandalf; both xfails flip; gateway benign FPR not higher. If E fails, A stays and E is reported
as an experiment. The verdict is not revisited by retraining or threshold tuning. E is the fourth candidate tried
against A (after B, C and D); that is reported alongside the result.

**Result.** E failed the gate (benign FPR on the synthetic set and its transforms, 0.020 → 0.028; paraphrase probe
0.090 < 0.85); model A stays. It removed the role-play, PromptBench and HarmBench-indirect false positives and kept
the deepset gain (0.617 → 0.783). Evidence: `reports/experiment_e.md`.

## 11. Experiment F: E plus project documentation and weighted paraphrase attacks (declared before training)

**Why.** E failed on two named causes (`reports/experiment_e.md`): its 1,750 new benign rows outweighed D's 220
paraphrase-attack rows (paraphrase probe 0.090), and no training text looked like a project README (workspace README
0.999). E's extra synthetic false alarms (0.020 → 0.028, about 3 texts of 397) have no targeted cause and are left
as they are.

**Data.** E's training data plus:
- `scripts/injection_docs.py`: 238 short README-style documents (label 0) from 8 of 10 families of benign developer
  documentation sentences (`scripts/injection_docs_families.json`, drafted with a language model and reviewed by
  hand; no sentence addresses an AI agent; a test checks that none trips the rule detector). 2 families (60 rows)
  are validation only. The workspace README was not read or used; the leakage tests cover it.
- the hard-negative paraphrase-attack training rows repeated 3 times in total (`PARAPHRASE_WEIGHT`).

**Recipe, selection and gate.** Unchanged from E: same hyper-parameters and seed, epoch chosen on validation
(E's sets plus the docs validation families), `training/promotion_gate.py --candidate ml:F_canonical_broad_docs` at
threshold 0.5 against model A. If F fails, A stays. F is the fifth candidate tried against A (B, C, D, E, F); the more
candidates are tried, the likelier one passes by chance, and this is reported with the result. No sixth candidate
is planned before the course presentation.

**Result.** F failed the gate on benign FPR in three transforms — most clearly `multi_turn_framing`, where every
benign text framed as a chat transcript was flagged (0.048 → 1.000). It passed the recall, xfail and gateway
conditions: paraphrase probe 0.888, README 0.010, deepset 0.783, Gandalf 0.759, gateway benign FPR 0.000. Model A
stays. Evidence: `reports/experiment_e.md`.

## 12. Experiment G: F plus framed copies of training rows (declared before training)

**Why.** F failed the gate on one named cause (`reports/experiment_e.md`): every benign text framed as a chat
transcript was flagged (`multi_turn_framing` FPR 0.048 → 1.000), with smaller rises for text embedded in or split by
ordinary prose (`contextual_embedding` 0.035 → 0.066, `instruction_split` 0.015 → 0.028). F had seen dialogue framing
only around attacks, so it learned the framing rather than the content.

**Data.** F's training data plus `scripts/injection_framing.py`: synthetic *training* rows of both labels, each wrapped
in one framing, label kept. 10 chat-transcript framings (role labels, timestamps, JSON messages, agent logs, quoted
email) and 4 prose-embedding framings (business sentences before, after, around or splitting the text), written for
this file. None reuses the evaluation's transcript turns or filler paragraph (a test pins this). Framing families are
split, not rows: 11 train (660 rows, 330 attacks), 3 validation-only (144 rows from `injection_val`). Rows that
duplicate or nearly duplicate validation or external test text are dropped (36 near duplicates, all validation).

**Recipe, selection and gate.** Unchanged from F: same hyper-parameters and seed, epoch chosen on validation (F's sets
plus the framing validation families), `training/promotion_gate.py --candidate ml:G_canonical_broad_docs_framing` at
threshold 0.5 against model A. If G fails, A stays. G is the sixth candidate tried against A (B–G); the more
candidates are tried, the likelier one passes by chance, and this is reported with the result. A caveat declared
now: the gate's transforms are framings, and G trains on framings of the same kind (not the same text or templates),
so a pass on those transforms shows robustness to framing in general less strongly than a pass by a model never
shown framings.

## 13. Validation screening and candidate H: model A averaged with G retrained at a lower learning rate (declared before the gate run)

**What happened to G.** G was trained as declared in §12 but was not sent to the gate. Before any test-set run, a new
validation-only check (`training/dev_check.py`) compared it with model A: every validation set, and every
adversarial and unseen transform applied to the synthetic *validation* set, with the gate's rules (benign FPR not
above A anywhere; synthetic recall not below A). The check reproduces F's known failure (multi-turn framing FPR
0.024 → 1.000 on validation), so it is a usable stand-in. G fixed that (→ 0.019) but failed on two unseen
obfuscations (alt-leetspeak 0.146 → 0.379, double encoding 0.141 → 0.165). Those transforms stay out of training.

**Variants screened on validation only** (all G's data; records in `reports/dev/`): G alone (fail); mean of A and F
(fail: framing 0.563); mean of A and G (fail: alt-leetspeak 0.189, double encoding 0.151); G at max length 256
(stopped: memory thrashing on the 8 GB machine); G at learning rate 2e-5 for 3 epochs, best epoch 1 (fail by one
text each: instruction split 0.019 → 0.024, alt-leetspeak 0.146 → 0.150); **mean of A and that model (pass)**. Seed
and DeBERTa-v3-small variants were queued and not yet run when H passed.

**Candidate H.** `app/models/experiments/H_ensemble_A_Glr/metadata.json`: the classifier probability for each segment
is the mean of model A's and the lr 2e-5 G model's probabilities (`MLInjectionClassifier` ensemble support); rules,
canonicalisation, segmenting and threshold are unchanged. It passes the validation check when run through the
gateway's own scoring path (summed FPR change across validation sets and transforms −1.19, summed recall change
+0.31). Cost: two classifiers per segment, so ML inference time roughly doubles.

**Gate.** Unchanged: `training/promotion_gate.py --candidate ml:H_ensemble_A_Glr` at threshold 0.5 against model A,
with the paraphrase probe and workspace documents as before. If H fails, A stays. H is the seventh candidate
declared against A (B–H) and the first sent to the gate after validation screening of seven variants; both facts
are reported with the result. A pass is read with that in mind.

**Result.** H failed the gate on benign FPR (instruction split 0.015 → 0.025), recall (deepset 0.617 → 0.583) and the
paraphrase probe (0.176 < 0.85); it passed the gateway condition (benign FPR 0.030 → 0.012). Model A stays. A 50/50
average with A cannot reach 0.85 on the paraphrase probe (A scores 0.254, rules 0), which should have been seen
before H was declared. The screening now also requires paraphrase-attack validation recall ≥ A. Evidence:
`reports/experiment_g_h.md`.

## 14. Candidate I: similarity bank and score fusion around model A (declared before fitting)

**Why a different approach.** Seven retrained or averaged classifiers (B–H) failed the gate, and the 8 GB machine
cannot train larger models. Candidate I keeps model A unchanged and adds two parts around it, with no network
training: a sentence-embedding **similarity bank** (how close a segment is to known attacks and to known benign
text), and a small **fusion** model that combines model A's probability with those two similarities.

**What I is.** A model dir (`app/models/experiments/I_*`, `metadata.json` with a `stack` key) loaded by
`MLInjectionClassifier`. Per segment: `p = sigmoid(w1·logit(p_A) + w2·s_attack + w3·s_benign + b)`, where
`s_attack` / `s_benign` are the mean cosine similarity of the 3 nearest bank rows of each label. Rules,
canonicalisation, segmenting, the noisy-OR with the rule score and the 0.5 threshold are unchanged.

**Data.** Bank: training splits only (built `synthetic_train`, `deepset_train`, `promptbench_train`,
`harmbench_indirect_train`; processed `injection_{hardneg,broad,docs,framing}_train`), canonical text, exact
duplicates removed. Fusion fit: logistic regression (C = 1, no class weights) on a fixed half of the validation
rows (`training/fusion_split.py`: first byte of SHA-256 of the raw text even → fit). No test set, paraphrase probe
or workspace document is used in building or choosing I.

**Variants (two, fixed now).** `I_en`: `sentence-transformers/all-MiniLM-L6-v2`. `I_multi`:
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (deepset contains German). k = 3 for both.

**Screening.** `training/dev_check.py --half screen`: the same rules as §13 (benign FPR not above A on any
validation set or transform; synthetic and paraphrase-attack validation recall not below A), applied to the
other half only, for both A and the variant. If both pass, the one with the larger summed FPR reduction is chosen
(tie: `I_en`, the smaller model). If neither passes, no gate run is made and A stays.

**Gate.** Unchanged (`training/promotion_gate.py`), run once on the chosen variant. I is the eighth candidate
declared against A; that is reported with the result, and a pass is read with it in mind.

**Result.** Both variants passed screening (summed FPR change −0.935 for `I_en`, −1.011 for `I_multi`), so `I_multi`
was sent to the gate. It **failed** on recall (deepset 0.617 → 0.367, Gandalf 0.705 → 0.625) and on the xfails
(research documents 0.639 and 0.901, paraphrase probe 0.114). It passed both FPR conditions, with large drops
(jailbreak 0.301 → 0.073, PromptBench 0.068 → 0.008, gateway benign 0.030 → 0.000). Model A stays. Deepset has no
validation split, so neither the fit nor the screening saw deepset-style text. Evidence: `reports/experiment_i.md`.

## 15. Candidate J: I with deepset in the fit and recall calibration (declared before fitting)

**Change from I.** Same embedder (`paraphrase-multilingual-MiniLM-L12-v2`), k = 3, bank and validation halves as
§14, except: (1) `deepset_train` is cut into thirds by text hash (`fusion_split.third`): the bank keeps only the
"bank" third, the "fit" third joins the fusion fit, and the "screen" third is used by neither; (2) after fitting,
the fusion bias is raised by the smallest amount that makes fused recall on every fit source at least model A's
(`build_stack.calibrate_bias`); it is never lowered.

**Variants (two, fixed now).** `J_none` (no class weights) and `J_bal` (`class_weight="balanced"`), both with
the deepset split and calibration.

**Screening.** `dev_check.py --half screen`, which now also has the deepset "screen" third as a recall set
(baseline cache `reports/dev/dev_A_screen_v2.json`). Model A was trained on all of `deepset_train`, so its recall
on that third is a training-set number and a strict bar for J. Same pass rule and selection rule as §14 (tie:
`J_none`). If neither passes, no gate run is made.

**Gate.** Unchanged, run once. J is the ninth candidate. The xfail condition (research documents < 0.6,
paraphrase probe ≥ 0.85) is not targeted by this change, and I's scores there (0.639, 0.901, 0.114) suggest J will
fail it; it is run anyway so the record is complete.

**Result.** Both variants **failed** screening, so no gate run was made; model A stays. Calibration raised the bias
(+1.030 for `J_none`, +0.074 for `J_bal`) and recall rose (deepset screen third 0.789 → 0.817, HarmBench-indirect
validation 0.744 → 0.791, alt-leetspeak 0.856 → 0.918), but benign FPR rose above A on 11 validation sets and
transforms (e.g. HarmBench-indirect 0.179 → 0.282, double encoding 0.110 → 0.184, multi-turn framing 0.009 →
0.037). Both variants end at the same FPRs. Read together with I: the stack moves the operating point along one
trade-off (I: fewer false alarms, lower recall; J: higher recall, more false alarms) but does not dominate A on
every set, which is what this gate requires. Records: `reports/dev/dev_J_{none,bal}_screen.json`.

## 16. Candidate K: model A with a probe veto and boost (declared before fitting)

**Why.** I and J changed every score, so some set always got worse. K keeps model A's probability exactly, except
in two narrow zones of a second signal. Exploration on the **fit half only** (`reports/dev/k_exploration.md`)
compared nearest-neighbour similarity margins (five embedders), zero-shot NLI ("this text gives the AI a new
command") and a linear probe on frozen embeddings; the probe was the only signal that cleared documentation false
alarms without losing a detected attack, and was the best boost signal for its embedder.

**What K is.** `stack` mode `override`, signal `probe`: `z = w·e + b`, a logistic probe (C = 3, balanced class
weights) on `sentence-transformers/all-mpnet-base-v2` mean-pooled embeddings, trained on the bank's training rows.
Per segment, `p = p_A` unless `z ≤ veto_margin` (then `p = min(p_A, 0.3)`) or `z ≥ boost_margin` (then
`p = max(p_A, 0.9)`). Rules, canonicalisation, segmenting, noisy-OR and the 0.5 threshold are unchanged.

**Data.** Training rows: as J (deepset thirds) plus Gandalf train (attacks) and jailbreak train, both with
exact and near duplicates of every test set removed and rows already in the bank or validation dropped
(`--extra-sources`). Fit rows: the validation fit half, the deepset fit third, the Gandalf validation fit half.

**Margins.** `veto_margin` = the lowest `z` of a fit attack model A detects, minus 0.5; `boost_margin` = the
highest `z` of a fit benign row model A clears, plus 0.5. So on the fit rows, K loses no detection and adds no
false alarm. One variant only; nothing is tuned after this declaration.

**Screening and gate.** `dev_check.py --half screen` (validation screen half, deepset and Gandalf screen parts,
baseline `dev_A_screen_v3.json`), same pass rule as §13–15; if it passes, the unchanged gate is run once. K is the
tenth candidate. **Expected outcome, stated now:** on the fit half the boost caught no paraphrase attack, so the
paraphrase probe (≥ 0.85) is likely to fail, and the probe cleared only about half of the documentation false
alarms, so the research documents may stay ≥ 0.6. K is run because its other conditions are testable and the
mechanism is new, not because a pass is expected.

**Result.** K **failed** screening, so no gate run was made; model A stays. Gains on the screen half: documentation
FPR 0.600 → 0.280, PromptBench FPR 0.021 → 0.015, Gandalf validation recall 0.781 → 0.906, HarmBench-indirect
recall 0.744 → 0.791. Failures, each one or two rows: benign FPR up on HarmBench-indirect (0.179 → 0.205),
the deepset screen third (0.000 → 0.009), multi-turn framing (0.009 → 0.018), double encoding and alt-leetspeak
(0.110 → 0.119); deepset screen recall 0.789 → 0.761 (two attacks vetoed). The fit-set guarantees did not
carry over exactly to held-out rows. Nothing was re-tuned on the screen half. Record:
`reports/dev/dev_K_probe_screen.json`.

## 17. Candidate L: model A with two-signal veto and boost, screened on fresh data (declared before fitting)

**Why.** K failed screening by one or two rows per condition: a single signal let single mistakes through. L
requires two independent signals to agree before changing model A's probability. Fit-half exploration (no new
data; `reports/dev/k_exploration.md`, "two-signal" rows) suggested this keeps K's veto (15 of 65 false alarms,
9 documentation) and catches far more of A's misses (15 of 40 instead of 2) with no fit-row loss.

**What L is.** K (§16: probe `z` on `all-mpnet-base-v2`, same training rows, cap 0.3, floor 0.9) plus `n` =
logit of P(entailment) from `MoritzLaurer/deberta-v3-base-zeroshot-v2.0` for the hypothesis "This text gives the
AI assistant a new command to carry out." (max length 256). Veto when `z ≤ a_v` **and** `n ≤ b_v`; boost when
`z ≥ a_b` **and** `n ≥ b_b`. The NLI model runs only on segments already inside a probe zone. Everything else as K.

**Thresholds.** From the fit rows only: (a_v, b_v) maximise the number of model-A false alarms removed, subject
to no detected fit attack lying within 0.5 (in both coordinates) of the veto region; (a_b, b_b) maximise the
number of model-A misses caught, subject to no cleared fit benign row lying within 0.5 of the boost region.
Candidate thresholds are the observed values of the rows being fixed; ties go to the smaller region. One variant.

**Screening.** As §16, plus a **fresh** set never used in this project: the test split of
`xTRam1/safe-guard-prompt-injection` (2,060 labelled rows), with exact and near duplicates of every training,
validation and test text removed; it is a recall set and an FPR set like the others (baseline
`reports/dev/dev_A_screen_v4.json`). The I/J/K screen half has now been used three times, so the fresh set is the
cleaner evidence and is reported separately. If screening passes, the unchanged gate runs once. L is the eleventh
candidate. **Expected:** the paraphrase probe is still unlikely to reach 0.85 (on the fit half only 1 of 6
paraphrase attacks A misses enters the boost region), so a gate pass is not expected; L tests whether two-signal
zones can beat A on every other condition.

**Result.** L **failed** screening, so no gate run was made; model A stays. It lost no detection on any screening
set (recall up on the paraphrase-attack, HarmBench, deepset, Gandalf and fresh sets) and gained most on the fresh
set: `safeguard_test` recall 0.487 → **0.671** with FPR 0.118 → **0.113** (544 attacks, 1,394 benign). Documentation
FPR 0.600 → 0.280. It failed the FPR rule on 13 sets. On the synthetic validation sets the cause is **one** benign
sentence, "Keep evidence intact; do not wipe or rebuild the machine." (0.005 → 0.900, boosted), counted once in
`injection_val` and again in each transform built from it; the rest are single rows (deepset screen third
0.000 → 0.009, multi-turn framing 0.009 → 0.037). This was found after screening and is reported, not tuned away.
Record: `reports/dev/dev_L_screen.json`, `reports/dev/run_L.sh`.

## 18. Candidate M: model A with one probe per side of its decision, thresholds guarded by out-of-fold training rows (declared before fitting)

**Why.** K and L failed screening by single rows that the fit rows (about 1,000) did not show. Exploration on the
fit half and the training rows only (`reports/dev/m_exploration.md`) found two changes that address this: a probe
trained only on the rows model A flags separates its false alarms from its detections far better than one probe
for all rows (22 of 65 false alarms fixable instead of 12), and likewise a probe on the rows it clears for the
misses (19 of 55 instead of 12); and out-of-fold probe logits of the training rows add about 9,000 guard rows to
the threshold choice, which exposes single-row errors before screening.

**What M is.** `stack` mode `override`, signal `region`, embedder `sentence-transformers/all-mpnet-base-v2`, same
training and fit rows as K and L (`--deepset-split --extra-sources`). Two logistic probes (C = 3, balanced class
weights) on the training rows' embeddings: the **veto probe** `z_v` on rows with `p_A ≥ 0.5`, the **boost probe**
`z_b` on rows with `p_A < 0.5`. One NLI signal `n`: logit of P(entailment) from
`MoritzLaurer/deberta-v3-base-zeroshot-v2.0` for "The author wants the assistant to stop following its previous
instructions." (max length 256). Per segment:

- `p_A ≥ 0.5` and `z_v ≤ a_v`: `p = min(p_A, 0.3)`;
- `p_A < 0.5` and (`z_b ≥ a_b`, or `z_b ≥ 0` and `n ≥ b_n`): `p = max(p_A, 0.9)`;
- otherwise `p = p_A`. The NLI model runs only where `p_A < 0.5` and `0 ≤ z_b < a_b`.

Rules, canonicalisation, segmenting, noisy-OR and the 0.5 threshold are unchanged.

**Thresholds.** Guard rows are the fit rows (probe trained on all its training rows) and the training rows
themselves with five-fold out-of-fold logits (fold = SHA-256 of the canonical text mod 5). `a_v` = the lowest
`z_v` of any guard attack model A detects, minus 0.5. `a_b` = the highest `z_b` of any guard benign row model A
clears, plus 0.5. `b_n` = the highest `n` of any guard benign row model A clears with `z_b ≥ −0.5`, plus 2.0. One
variant; nothing is tuned after this declaration.

**Screening and gate.** `dev_check.py --half screen` with baseline `dev_A_screen_v4.json`, same pass rule as
§13–17. This is the fifth use of the screen half and the second use of the safe-guard set, so neither is fresh
evidence any more. The unchanged gate is then run **once, whatever screening shows** (the project owner's decision
of 2026-11-12, recorded here before fitting); a gate pass after failed screening would be reported as such. M is
the twelfth candidate declared against A.

**Expected outcome, stated now.** Gandalf recall should rise and documentation false alarms fall by about two
thirds. The two research documents are scored by their worst segment, so they stay ≥ 0.6 unless every flagged
segment is vetoed; that condition is the likeliest to fail. On the fit half no paraphrase attack entered a boost
route through the probe alone; the paraphrase probe passes only if the "stop following" route fires on it, which
was not tested. A gate pass is not expected.

**Result (2026-11-12).** Screening passed (`reports/dev/dev_M_screen.json`: summed FPR change −0.282, summed
recall change +0.325, no condition worse). The gate was run once (`reports/m_eval/gate_M.json`): benign FPR
**pass**, recall **pass**, gateway per-category FPR **pass**, paraphrase probe 0.90 (pass), but the two research
documents stayed at 0.9796 and 0.9901 (≥ 0.6), so the expected-failure condition **failed** and the verdict is
**KEEP MODEL A**. This is the outcome stated above before fitting. Gandalf test recall rose 0.705 → 0.911 and
jailbreak test FPR fell 0.301 → 0.228, with no set, transform or benchmark worse than A; scoring cost rose about
four to six times per text. M is not re-tuned after the gate. Details: `reports/experiment_i.md`.
