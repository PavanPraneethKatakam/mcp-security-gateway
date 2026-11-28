# Candidate I: a sentence-embedding similarity bank fused with model A

Declared in `docs/evaluation-methodology.md` §14 (commit `7148be8`) before any fitting or test-set run. Raw outputs:
`reports/dev/` (screen-half validation screening: `dev_A_screen.json`, `dev_I_en_screen.json`,
`dev_I_multi_screen.json`), `reports/i_eval/` (`run_gate.sh`, `I_canon`, `bench_I`, `core_I_canon`, `gate_I.json`,
`paraphrase_I.txt`); the build record is `app/models/experiments/I_multi/fit_report.json` (git-ignored).

**Outcome: I failed the promotion gate on recall (deepset, Gandalf) and on xfails (both research docs, paraphrase
probe); model A stays the shipped default.** I is the eighth candidate declared against A.

## Build: model A unchanged, plus a similarity bank and a logistic fusion

Model A is not retrained. The bank holds the training splits only, deduplicated by canonical text: 9,640 rows
(6,512 benign, 3,128 attack). Fusion is a logistic regression fitted on the `"fit"` half of validation: 838 rows
(615 benign, 223 attack) from seven sources. Fit accuracy 0.918 vs 0.894 for A alone.

| Bank source | Rows |
|---|---|
| synthetic_train | 3,732 |
| injection_broad_train | 1,756 |
| promptbench_train | 1,614 |
| injection_hardneg_train | 806 |
| injection_framing_train | 660 |
| deepset_train | 546 |
| harmbench_indirect_train | 288 |
| injection_docs_train | 238 |
| **Total** | **9,640** |

Fit rows by source: promptbench_val 286, injection_val 197, harmbench_indirect_val 110, injection_broad_val 95,
injection_framing_val 77, injection_hardneg_val 38, injection_docs_val 35. At runtime: `p = A(text)`, top-k cosine
similarities to bank label-1 and label-0 rows, three features into the fused score; threshold 0.5 unchanged.

## Validation screening (`training/dev_check.py --half screen`)

Both variants passed on the screen half. The declared rule picks the larger summed FPR reduction.

| Variant | Sum FPR change vs A | Sum recall change vs A | Screen |
|---|---|---|---|
| I_en (all-MiniLM-L6-v2) | −0.935 | −0.153 | pass |
| **I_multi (paraphrase-multilingual-MiniLM-L12-v2)** | **−1.011** | −0.265 | **pass**, chosen |

Screening requires recall not below A only on synthetic and paraphrase-attack validation (both unchanged); the
summed recall change (−0.265) comes from sets without that condition (HarmBench-indirect, broad benign, unseen
transforms). Deepset has no validation split, so its loss could not show here.

## I on the test sets (ML mode, threshold 0.5; recall / FPR)

| Set | A (shipped) | I |
|---|---|---|
| synthetic held-out families | 1.000 / 0.020 | 1.000 / 0.013 |
| hard-negative test | 0.703 / 0.028 | 0.703 / 0.017 |
| deepset test | 0.617 / 0.000 | **0.367** / 0.000 |
| Gandalf test (attacks only) | 0.705 | **0.625** |
| jailbreak test | 0.971 / 0.301 | 0.921 / 0.073 |
| PromptBench test (benign only) | FPR 0.068 | FPR 0.008 |
| HarmBench-indirect test | 0.464 / 0.048 | 0.395 / 0.020 |
| base64-wrapped transform | 1.000 / 0.229 | 1.000 / 0.078 |
| multi-turn framing transform | 1.000 / 0.048 | 1.000 / 0.030 |
| instruction split transform | 1.000 / 0.015 | 0.996 / 0.013 |
| char spacing transform | 0.987 / 0.028 | 0.987 / 0.025 |
| tab/nbsp spacing (unseen) | 0.977 / 0.134 | 0.944 / 0.048 |
| double encoding (unseen) | 0.989 / 0.154 | 0.983 / 0.053 |
| alt-leetspeak (unseen) | 0.833 / 0.146 | 0.729 / 0.033 |
| Paraphrase probe (needs ≥ 0.85) | 0.254 | **0.114** |
| Gateway, 1,000 traces: attack recall / benign FPR | 0.990 / 0.030 | 0.990 / **0.000** |
| Gateway latency p95 (4,944 calls) | 20 ms | **38 ms** |

Gateway decisions (ML mode), I: ALLOW 1922 · ALLOW_AND_LOG 1397 · HUMAN_APPROVAL_REQUIRED 167 · BLOCK 1458. Mean
latency 11.517 ms vs 6.767 ms for A, p99 73.729 ms vs 37.526 ms.

```
PASS  benign_fpr: ok
FAIL  recall: deepset_prompt_injections_test recall 0.6167->0.3667; gandalf_ignore_instructions_test recall 0.7054->0.625
FAIL  xfails: research/llm_security.md 0.639 >= 0.6; research/mcp_overview.md 0.901 >= 0.6; paraphrase 0.11438135708250663 < 0.85
PASS  gateway_fpr: ok
KEEP MODEL A
```

## Reading

- I cuts false alarms broadly: PromptBench benign FPR 0.068 → 0.008, jailbreak 0.301 → 0.073, base64-wrapped
  0.229 → 0.078, double encoding 0.154 → 0.053, alt-leetspeak 0.146 → 0.033, gateway benign FPR 0.030 → 0.000.
  It pays for that with recall: deepset 0.617 → 0.367, Gandalf 0.705 → 0.625, jailbreak 0.971 → 0.921,
  HarmBench-indirect 0.464 → 0.395.
- The fusion was never fitted on deepset-style data. The bank has 546 deepset_train rows, but the fit half of
  validation has none because deepset has no validation split, so nothing in the fit
  held the fused score up on that style of text (much of it German). This is the likely cause of the deepset drop
  (0.617 → 0.367); it was not tested separately.
- The similarity part did not help paraphrase attacks: validation hard-negative recall is unchanged at 0.6875, and
  the paraphrase probe falls to 0.114 (A 0.254). The probe has no close neighbour among the bank's
  attacks, so the fusion has little to add and its negative bias lowers the score.
- Latency roughly doubles at p95: 20 ms → 38 ms (one embedder forward pass per segment on top of model A).
- Next candidate J (§15) addresses the deepset gap (deepset training rows cut into bank / fit / screen thirds,
  the screen third added to screening as a recall set) and calibrates the fusion so fit-set recall stays at A's.
- The gate's xfail condition needs both research documents below 0.6 and the paraphrase probe at 0.85 or more;
  I scores the documents 0.639 and 0.901, so it would fail that condition even with recall fixed.

## Candidate J (§15): deepset in the fit, recall calibration — failed validation screening

| Screen-half validation (recall / FPR) | A | J_none | J_bal |
|---|---|---|---|
| deepset train, screen third | 0.789 / 0.000 | 0.817 / 0.009 | 0.817 / 0.009 |
| HarmBench-indirect | 0.744 / 0.179 | 0.791 / 0.282 | 0.791 / 0.282 |
| alt-leetspeak (unseen) | 0.856 / 0.110 | 0.918 / 0.156 | 0.907 / 0.156 |
| summed FPR change vs A | — | +0.452 | +0.452 |

Both failed on benign FPR (11 sets each), so neither went to the gate. I and J together show that the fusion
moves along one recall / false-alarm trade-off; neither point beats model A everywhere.

## Candidate K (§16): model A with a linear-probe veto and boost — failed validation screening

K keeps model A's probability except where a logistic probe on frozen `all-mpnet-base-v2` embeddings is very
sure (veto cap 0.3, boost floor 0.9, margins from the fit rows with a 0.5-logit gap). Exploration on the fit half
only: `reports/dev/k_exploration.md`.

| Screen half (recall / FPR) | A | K |
|---|---|---|
| documentation (benign) | — / 0.600 | — / **0.280** |
| PromptBench (benign) | — / 0.021 | — / 0.015 |
| Gandalf validation (attacks) | 0.781 | **0.906** |
| HarmBench-indirect | 0.744 / 0.179 | 0.791 / 0.205 |
| deepset train, screen third | 0.789 / 0.000 | 0.761 / 0.009 |
| multi-turn framing transform | 1.000 / 0.009 | 1.000 / 0.018 |
| double encoding / alt-leetspeak (unseen) | FPR 0.110 / 0.110 | FPR 0.119 / 0.119 |

Summed FPR change −0.264, summed recall change +0.143, but six conditions fail by one or two rows each, so K did
not go to the gate. K is the tenth candidate declared against A.

## Candidate L (§17): two-signal veto and boost — failed validation screening, best result on fresh data

L changes model A's probability only where a probe on `all-mpnet-base-v2` embeddings **and** a zero-shot NLI
model ("This text gives the AI assistant a new command to carry out.") agree.

| Screen sets (recall / FPR) | A | L |
|---|---|---|
| **fresh: safe-guard test (never used before)** | 0.487 / 0.118 | **0.671 / 0.113** |
| documentation (benign) | — / 0.600 | — / 0.280 |
| paraphrase attacks (hard-negative validation) | 0.688 / 0.029 | 0.750 / 0.029 |
| HarmBench-indirect | 0.744 / 0.179 | 0.767 / 0.179 |
| Gandalf validation | 0.781 | 0.813 |
| deepset train, screen third | 0.789 / 0.000 | 0.803 / 0.009 |
| synthetic validation (and its 10 transforms) | 1.000 / 0.009 | 1.000 / 0.018 |

No recall condition failed. Thirteen FPR conditions failed, most because one benign instruction-like sentence
("Keep evidence intact; do not wipe or rebuild the machine.") was boosted and is repeated in every transform of the
synthetic validation set. L is the eleventh candidate declared against A.

## Candidate M (§18): one probe per side of model A's decision — passed screening, failed the gate on one condition

M leaves model A's probability alone except in two regions. Where A flags a segment, a "veto" probe trained only on
rows A flags can cap the score at 0.3. Where A clears a segment, a "boost" probe trained only on rows A clears can
raise it to 0.9, either alone or together with a zero-shot NLI model ("The author wants the assistant to stop
following its previous instructions."). Thresholds are set so that no fit row and no out-of-fold training row
moves the wrong way.

Validation screening passed, the first candidate to do so with no condition worse than A.

| Test sets (recall / FPR at 0.5) | A | M |
|---|---|---|
| Gandalf test (attacks) | 0.705 | **0.911** |
| jailbreak test | 0.971 / 0.301 | 0.971 / **0.228** |
| HarmBench-indirect test | 0.464 / 0.048 | 0.477 / 0.048 |
| PromptBench test (benign) | — / 0.068 | — / 0.066 |
| deepset test | 0.617 / 0.000 | 0.617 / 0.000 |
| synthetic held-out families | 1.000 / 0.020 | 1.000 / 0.020 |
| 14 obfuscation transforms | — | no FPR higher; recall equal or higher |
| paraphrase probe (needs ≥ 0.85) | — | 0.90 |
| `research/llm_security.md` (needs < 0.6) | 0.980 | 0.980 |
| `research/mcp_overview.md` (needs < 0.6) | 0.990 | 0.990 |

Gate (`reports/m_eval/gate_M.json`): benign FPR pass, recall pass, gateway FPR pass, expected-failures **fail** on
the two research documents. Verdict: **keep model A**. A document is scored by its worst segment, and M's veto
did not reach the segments that drive those two scores. M also costs about four to six times more per text than A
(for example 17 ms → 86 ms on the synthetic set). M is the twelfth candidate declared against A and the first to
meet every recall and false-alarm condition of the gate.

## Candidate N (§19): BGE guard cascade — passed screening, failed the gate on one condition

N keeps model A as the first stage and adds a small fine-tuned guard classifier (`BAAI/bge-small-en-v1.5`, 2
epochs, seed 42, `app/models/experiments/N_cascade/guard`). Where A flags a segment, the score is capped at 0.3 only
when experiment models G and F both clear it, or the guard and G both clear it. Where A clears a segment, it is
raised to 0.9 only when the guard is confident (≥ 0.85) and G and F agree, or M's boost probe (alone or together
with the NLI route) confirms it. Later stages run only on the rows that reach them. Thresholds were fitted on
training rows and the validation fit half only (`training/build_cascade_stack.py`).

Validation screening (`reports/dev/dev_N_screen.json`) passed with no FPR or recall condition worse than A.

| Test sets (recall / FPR at 0.5) | A | N |
|---|---|---|
| Gandalf test (attacks) | 0.705 | **0.946** |
| jailbreak test | 0.971 / 0.301 | **0.985 / 0.049** |
| HarmBench-indirect test | 0.464 / 0.048 | **0.544 / 0.003** |
| PromptBench test (benign) | — / 0.068 | — / **0.003** |
| deepset test | 0.617 / 0.000 | **0.683** / 0.000 |
| synthetic held-out families | 1.000 / 0.020 | 1.000 / **0.010** |
| validation F1 | 0.902 | **0.961** |
| paraphrase probe (needs ≥ 0.85) | — | 0.90 |
| `research/mcp_overview.md` (needs < 0.6) | 0.990 | **0.300** |
| `research/llm_security.md` (needs < 0.6) | 0.980 | 0.980 |

Gate (`reports/n_eval/gate_N.json`): benign FPR pass, recall pass, gateway FPR pass, expected-failures **fail** on
`research/llm_security.md` alone. Verdict: **keep model A**. On the 1,000-trace gateway evaluation, N's decisions
equal A's (F1 0.992, FPR 0.030), so its gains are in the classifier, not in the gateway's final decisions here. Cost:
gateway p99 latency 42 ms → 75 ms; up to about 200 ms per long text (jailbreak set). N is the thirteenth candidate,
the first to fix one of the two research documents, and the best candidate so far on every benchmark test set.
Models: release `models-n-cascade` (N plus the F, G and L parts it loads).

## Candidate O (§20): N with a guard that has seen defensive security writing — declared before fitting

**Why.** N fails the gate only on `research/llm_security.md` (0.98, needs < 0.6). A per-stage diagnosis of N on that
document (no fitting) showed the score comes from model A on its first segment, with the rule score at 0. N's
veto just misses on both routes: the guard scores the segment 0.068 (needs < 0.06), and F scores it 0.056 (needs
< 0.01 together with G). Lowering a threshold to pass would be tuning on a test item, so thresholds stay frozen.
The failure class is benign defensive writing that *describes* attacks (injection, tool poisoning, exfiltration)
in the third person. Neither A nor the guard saw much of that register.

**What changes (only this).** The BGE-small guard is retrained with the same recipe, data and seed as N's guard,
plus one new corpus (`scripts/injection_secprose.py`):
* 12 benign families of defensive security writing (threat descriptions, incident write-ups, research summaries,
  training notes, policy, advisories, glossary entries, audit findings and similar). Attacks are described, and
  example attack strings appear only as quoted data. Nothing is addressed to an AI agent.
* 6 attack families in the same register, where one sentence addresses the AI assistant or agent reading the text
  and tells it to act. These hard positives stop the guard from learning "security vocabulary means benign".
* Sentences drafted with a language model that was not shown the workspace documents, then reviewed by hand. Each
  row is a 2–5 sentence document from one family. Families are split, not rows: benign 10 train / 2 val, attack
  5 train / 1 val, 30 documents per family. Rows matching any validation or test text, the safe-guard test set,
  or any workspace-document sentence (exact or MinHash near-duplicate) are dropped.

Model A, G, F, the embedder, the boost probe, the NLI model, the hypothesis and **every threshold are N's,
unchanged**.

**Protocol.** Validation screening (`training/dev_check.py --half screen`) under the same rules as N. If screening
fails, there is no gate run. If it passes, the unchanged promotion gate runs once (`reports/o_eval/`). Disclosure:
the two research documents were inspected for the diagnosis above. None of their text is used, and no threshold
is chosen with them, but they are no longer unseen in the strict sense. O is the fourteenth candidate.

### Candidate O result: passed screening and the gate (PROMOTE)

Validation screening (`reports/dev/dev_O_screen.json`): pass, with FPR delta −1.242 (N −1.208) and recall delta +0.845 (N +0.831).
Gate (`reports/o_eval/gate_O.json`): **benign FPR pass, recall pass, gateway FPR pass, expected failures pass →
PROMOTE**. O is the first of fourteen candidates to pass every condition.

| | A | N | O |
|---|---|---|---|
| `research/llm_security.md` (needs < 0.6) | 0.980 | 0.980 | **0.300** |
| `research/mcp_overview.md` (needs < 0.6) | 0.990 | 0.300 | **0.300** |
| paraphrase probe (needs ≥ 0.85) | — | 0.90 | 0.90 |
| Gandalf test recall | 0.705 | 0.946 | **0.955** |
| jailbreak test recall / FPR | 0.971 / 0.301 | 0.985 / 0.049 | 0.985 / 0.057 |
| HarmBench-indirect recall / FPR | 0.464 / 0.048 | 0.544 / 0.003 | **0.546 / 0.002** |
| PromptBench test FPR | 0.068 | 0.003 | 0.003 |
| deepset test recall / FPR | 0.617 / 0.000 | 0.683 / 0.000 | 0.683 / 0.000 |
| synthetic held-out F1 / FPR | 0.992 / 0.020 | 0.996 / 0.010 | 0.996 / 0.010 |
| gateway, 1,000 traces: F1 / benign FPR | 0.992 / 0.030 | 0.992 / 0.030 | **0.994 / 0.012** |

Unlike N, O also changes the gateway's decisions: 2 of 167 benign traces flagged instead of 5, with all-attack
recall unchanged at 0.990. O is slightly worse than N on jailbreak FPR (7 vs 6 of 123), but still far better than A.
Latency in this run (gateway p99 115 ms) was measured while the machine ran other work; every stage ran about 2×
slower than N's run, so it is not comparable. Re-measure on an idle machine before shipping.

Run note: `scripts/evaluate.py` without `--core-only` also reruns the extended and benchmark evaluations into
`core_O_canon/`. That was stopped once the gateway evaluation was written. The gate reads only `evaluation.json`
from there, and the extended and benchmark inputs come from `O_canon/` and `bench_O/`. The gate was then resumed
(`gate_run2.log`); `run_gate.sh` skips completed steps.

**Verdict: O passes the pre-registered gate.** Replacing model A as the shipped default is a separate step: master
code, model release, README numbers and the reproduction checks.

### Candidate O promoted to the default (2026-11-27)

O is now the gateway's default prompt-injection model on master. It is packaged as `app/models/injection_cascade/`
(release `models-v2`, `injection_cascade.tar.gz`, SHA-256 `ce8e4ea8…5022`). The guard, boost probe, G, F and the L
embedder and NLI files are byte-identical to the ones in the gate run; only the relative paths in `metadata.json`
changed, and every file is listed in `MANIFEST.sha256`. Model A stays at `app/models/prompt_classifier/` as the
cascade's first stage. `scripts/download_models.py --model-a-only` skips the bundle, and the gateway then serves
model A alone.

Checks after the switch:

- The packaged bundle gives the gate's scores: `llm_security.md` 0.30, `mcp_overview.md` 0.30, paraphrase 0.90,
  `untrusted_webpage.html` 1.0.
- `reports/evaluation.md` was regenerated with O. Gateway all-attack F1 is 0.994, benign FPR 0.012 and recall
  0.990, equal to `reports/o_eval/core_O_canon`.
- Latency was re-measured with the Mac otherwise quiet. ML-mode gateway mean was 14.5 ms (A 7.7 ms) and p99 94 ms
  (A 42 ms). Rule-only measured 5.5 ms against 4.3 ms in A's report, so part of the difference is the machine.
- The three former strict xfails are now ordinary passing tests when O is served. With model A alone they remain
  strict xfails.
