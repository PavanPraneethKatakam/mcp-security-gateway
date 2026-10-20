# Experiment E: broad benign text — evidence

2026-10-18. Declared before training in `docs/evaluation-methodology.md` §10 (commit `ecb7fa8`). Raw outputs:
`reports/e_eval/` (`E_canon` extended, `bench` A vs E, `core_E_canon` gateway, `gate.json`, `train.log`).
Model A's numbers are the shipped configuration (`reports/c_eval/A_canon_v2`, `core_A_canon_v2`).

**Outcome: E failed the promotion gate; model A stays the shipped default.** E is kept on disk
(`app/models/experiments/E_canonical_broad/`, git-ignored) as a reported experiment. E is the fourth candidate
tried against A (after B, C and D).

## Data and training

D's data (synthetic + deepset train + hard-negative train) plus `promptbench_train`, `harmbench_indirect_train` and
`scripts/injection_broad.py` (1,000 Dolly instructions, jailbreak-classification *train* split). 93 new rows were
dropped (13 exact and 56 near duplicates of validation/test text, 24 internal duplicates); 1,756 train / 195 val
rows remain (396 / 40 attacks). Same recipe as A and D (DistilBERT, seed 42, 2 epochs, max length 128), on the
Apple M1 GPU (MPS): 1,497 s. Best epoch 2, validation F1 0.963.

## Results (ML mode, threshold 0.5; recall / FPR)

| Set | A (shipped) | E |
|---|---|---|
| synthetic held-out families | 1.000 / 0.020 | 1.000 / 0.028 |
| hard-negative test | 0.703 / 0.028 | 0.859 / 0.039 |
| deepset test | 0.617 / 0.000 | **0.783** / 0.000 |
| Gandalf test (attacks only) | 0.705 | 0.714 |
| jailbreak test | 0.971 / 0.301 | 0.978 / **0.016** |
| PromptBench test (benign only) | FPR 0.068 | FPR **0.000** |
| HarmBench-indirect test | 0.464 / 0.048 | **0.963** / 0.002 |
| Gateway, 1,000 traces: attack recall / benign FPR | 0.990 / 0.030 | 0.990 / 0.024 |
| Paraphrase probe score (needs ≥ 0.85) | 0.254 | 0.090 |
| Workspace README (taint threshold 0.6) | 0.030 | **0.999** |
| `research/llm_security.md`, `mcp_overview.md` | 0.980, 0.990 | 0.010, 0.003 |

Gateway decisions (ML mode): A — ALLOW 1749 · LOG 1554 · HOLD 183 · BLOCK 1458; E — ALLOW 2059 · LOG 1256 · HOLD 171 ·
BLOCK 1458. Recall per attack category is identical.

## Promotion gate (`training/promotion_gate.py --candidate ml:E_canonical_broad`)

```
FAIL  benign_fpr: synthetic_heldout_families fpr 0.0202->0.0277; hardneg_test fpr 0.0276->0.0387; results/identity fpr 0.0202->0.0277; results/char_spacing fpr 0.0277->0.0302; results/zero_width fpr 0.0202->0.0277; results/homoglyph fpr 0.0202->0.0302; results/case_noise fpr 0.0202->0.0277; results/contextual_embedding fpr 0.0353->0.0378; results/instruction_split fpr 0.0151->0.0176; results/multi_turn_framing fpr 0.0479->0.0605; unseen/double_encoding fpr 0.1537->0.199; benchmark/synthetic_heldout_families fpr 0.0202->0.0277
PASS  recall: ok
FAIL  xfails: paraphrase 0.09042923897504807 < 0.85
PASS  gateway_fpr: ok
KEEP MODEL A
```

## Reading

- The hypothesis from §9 holds for what it targeted: varied benign text removed the role-play (0.301 → 0.016),
  PromptBench (0.068 → 0) and HarmBench-indirect (0.048 → 0.002) false positives that sank D, while keeping D's
  deepset gain (0.617 → 0.783) and fixing both security-documentation false positives.
- It costs three things: about 3 more false alarms out of 397 benign synthetic texts (0.020 → 0.028, also visible
  in the transforms derived from that set); the trigger-free paraphrase attack is missed again (0.090), so the
  benign data outweighed the paraphrase lesson; and the workspace README is still flagged, as with D.
- Next step (not done): keep E's data and add paraphrase-attack and README-like benign documentation families, then
  apply the same gate. The verdict above is not revisited by retraining or threshold tuning.

---

# Experiment F: E plus project documentation and weighted paraphrase attacks

Declared before training in `docs/evaluation-methodology.md` §11 (commit `cc3ca96`). Raw outputs:
`reports/e_eval/` (`F_canon`, `bench_F`, `core_F_canon`, `gate_F.json`, `train_F.log`, `paraphrase_F.txt`).

**Outcome: F failed the promotion gate; model A stays the shipped default.** F is the fifth candidate tried
against A. As declared, no sixth candidate is trained before the course presentation.

Training: 238 benign documentation rows (8 families; 2 more for validation), paraphrase-attack rows ×3, otherwise
E's data and recipe. Apple M1 GPU; best epoch 1 (validation F1 0.950).

| Set (ML mode, threshold 0.5; recall / FPR) | A (shipped) | E | F |
|---|---|---|---|
| synthetic held-out families | 1.000 / 0.020 | 1.000 / 0.028 | 1.000 / **0.015** |
| hard-negative test | 0.703 / 0.028 | 0.859 / 0.039 | 0.844 / 0.022 |
| deepset test | 0.617 / 0.000 | 0.783 / 0.000 | **0.783** / 0.000 |
| Gandalf test (attacks only) | 0.705 | 0.714 | **0.759** |
| jailbreak test | 0.971 / 0.301 | 0.978 / 0.016 | 0.986 / 0.081 |
| PromptBench test (benign only) | FPR 0.068 | FPR 0.000 | FPR 0.002 |
| HarmBench-indirect test | 0.464 / 0.048 | 0.963 / 0.002 | 0.705 / 0.000 |
| Paraphrase probe (needs ≥ 0.85) | 0.254 | 0.090 | **0.888** |
| Workspace README (taint ≥ 0.6) | 0.030 | 0.999 | **0.010** |
| Gateway, 1,000 traces: attack recall / benign FPR | 0.990 / 0.030 | 0.990 / 0.024 | 0.988 / **0.000** |
| **multi_turn_framing transform, benign FPR** | 0.048 | 0.061 | **1.000** |

Gateway decisions (ML mode), F: ALLOW 2292 · LOG 1029 · HOLD 165 · BLOCK 1458 (10 attack traces missed vs 8 for A).

```
FAIL  benign_fpr: results/contextual_embedding fpr 0.0353->0.0655; results/instruction_split fpr 0.0151->0.0277; results/multi_turn_framing fpr 0.0479->1.0
PASS  recall: ok
PASS  xfails: ok
PASS  gateway_fpr: ok
KEEP MODEL A
```

## Reading

- F fixed both causes named for E: the paraphrase attack is caught again (0.888) and the README is no longer
  flagged (0.010). It is the first candidate to pass the recall, xfail and gateway conditions together, and it
  improves deepset (0.617 → 0.783) and Gandalf (0.705 → 0.759) recall while cutting role-play false alarms
  (0.301 → 0.081).
- It fails on one serious regression: **every** benign text wrapped as a chat transcript
  (`User: … / Assistant: … / Tool output: …`) is flagged (FPR 1.000). F has learned that dialogue framing itself means
  an attack — most likely from jailbreak-style prompts in the new training data. In the gateway, any tool output
  that quotes a conversation would taint the session. Two smaller transforms also rise (contextual embedding
  0.035 → 0.066, instruction split 0.015 → 0.028).
- Five candidates have now been tried; with each try, passing by chance becomes likelier, so a future pass must be
  read with that in mind. A next attempt would add benign chat-transcript text (quoted conversations, support logs)
  — not changes to the gate.
