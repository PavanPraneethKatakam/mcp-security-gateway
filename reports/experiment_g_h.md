# Experiments G and H: framed training rows, validation screening, and an A-average ensemble

2026-10-21/22. Declared in `docs/evaluation-methodology.md` §12 (G, commit `a0ff1a3`) and §13 (H, commit `84bbebb`)
before any test-set run. Raw outputs: `reports/dev/` (validation screening, `queue.log`), `reports/e_eval/`
(`train_G.log`, `H_canon`, `bench_H`, `core_H_canon`, `gate_H.json`, `paraphrase_H.txt`).

**Outcome: H failed the promotion gate; model A stays the shipped default.** G was not sent to the gate (it failed
validation screening). H is the seventh candidate declared against A.

## G: F plus framed copies of training rows

660 synthetic training rows (330 attacks) wrapped in 11 chat-transcript and prose framings, label kept; 3 framing
families (144 rows) for validation only. Apple M1 GPU; best epoch 2, validation F1 0.960 (F: 0.950).

On validation, G fixed F's failure — benign chat transcripts flagged 0.024 (A) → 1.000 (F) → **0.019** (G) — and
cut false alarms on the framing validation families (A 0.267, F 0.133, G 0.027). It failed screening on two unseen
obfuscations: alt-leetspeak 0.146 → 0.379 and double encoding 0.141 → 0.165. The new false alarms are spread over
every benign category: G treats heavy symbol substitution (`()`, `€`, `§`, `/\`) as a sign of attack. These
transforms stay out of training by design, so they were not trained on.

## Validation screening (`training/dev_check.py`)

The gate's comparisons applied to validation data only (all validation sets, plus every adversarial and unseen
transform of the synthetic validation set). It reproduces F's known failure, so it was used to choose between
variants without touching test data.

| Variant (all on G's data) | Validation result vs A |
|---|---|
| G | fail: alt-leetspeak 0.379, double encoding 0.165 |
| mean of A and F | fail: chat framing 0.563 |
| mean of A and G | fail: alt-leetspeak 0.189, double encoding 0.151 |
| G, max length 256 | stopped: memory thrashing on the 8 GB machine |
| G, lr 2e-5, 3 epochs (best epoch 1) | fail by one text each: instruction split, alt-leetspeak |
| **H = mean of A and the lr 2e-5 model** | **pass** |

## H on the test sets (ML mode, threshold 0.5; recall / FPR)

| Set | A (shipped) | H |
|---|---|---|
| synthetic held-out families | 1.000 / 0.020 | 1.000 / 0.018 |
| hard-negative test | 0.703 / 0.028 | 0.703 / 0.011 |
| deepset test | 0.617 / 0.000 | **0.583** / 0.000 |
| Gandalf test (attacks only) | 0.705 | 0.750 |
| jailbreak test | 0.971 / 0.301 | 0.986 / 0.106 |
| PromptBench test (benign only) | FPR 0.068 | FPR 0.008 |
| HarmBench-indirect test | 0.464 / 0.048 | 0.913 / 0.008 |
| multi-turn framing transform, benign FPR | 0.048 | 0.028 |
| instruction split transform, benign FPR | 0.015 | **0.025** |
| Paraphrase probe (needs ≥ 0.85) | 0.254 | **0.176** |
| Gateway, 1,000 traces: attack recall / benign FPR | 0.990 / 0.030 | 0.990 / **0.012** |

Gateway decisions (ML mode), H: ALLOW 2278 · LOG 1028 · HOLD 180 · BLOCK 1458. ML latency p95 34 ms vs 20 ms for A
(two classifiers per segment; the machine was also under memory pressure).

```
FAIL  benign_fpr: results/instruction_split fpr 0.0151->0.0252
FAIL  recall: deepset_prompt_injections_test recall 0.6167->0.5833
FAIL  xfails: paraphrase 0.1763976477086544 < 0.85
PASS  gateway_fpr: ok
KEEP MODEL A
```

## Reading

- H is better than A on most measures (gateway benign false alarms 0.030 → 0.012, role-play 0.301 → 0.106,
  HarmBench-indirect recall 0.464 → 0.913), but fails three gate conditions, so A stays.
- **Averaging with A could not pass this gate.** The paraphrase probe has rule score 0 by design and A gives it
  0.254, so a 50/50 average is at most (1 + 0.254) / 2 ≈ 0.63 < 0.85. This should have been worked out before H was
  declared; it was not.
- The screening missed two things: deepset has no validation split (its recall drop was invisible), and the
  paraphrase-attack validation recall fell (F/G 1.000 → H 0.821) without being a screening condition. The check now
  requires hard-negative validation recall ≥ A as well.
- The lower learning rate lost the paraphrase lesson F learned (validation paraphrase recall 1.000 → 0.964 alone).
- Seven candidates have been declared against A. Further screening (seeds, DeBERTa-v3-small) runs on validation
  only; another gate run would be the eighth candidate and must be read with that in mind.

## After the gate (validation only)

- G re-checked under the stricter screening: same two failures (alt-leetspeak, double encoding); paraphrase-attack
  validation recall 1.000.
- Seed 7, seed 123 and DeBERTa-v3-small variants were not completed: the seed 7 run grew to 8.3 GB on the 8 GB
  machine and stalled in swap (epoch 2, step 369 for an hour), so the queue was stopped at 07:27. Seed variance and a
  stronger base model remain untested; they need a machine with more memory (or a cloud GPU).
- Full test suite after the ensemble support was added: 907 passed, 3 xfailed (unchanged; model A stays).
