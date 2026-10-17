# Detection quality — evidence

Branch `feature/detection-quality`, 2026-10-17. Design: `docs/superpowers/specs/2026-10-17-detection-quality-design.md`;
plan: `docs/superpowers/plans/2026-10-17-detection-quality.md`. Raw outputs: `reports/baseline_c/` (before, B head,
model A) and `reports/c_eval/` (after: `A_canon` = model A + canonicaliser, `D_canon` = experiment D + canonicaliser,
`bench`, `latency_*`, `gate.json`).

**Outcome.** The canonicaliser ships. The retrained classifier (experiment D) **failed the promotion gate** on
benign false-positive rates, so model A stays the shipped default and the two xfails stay. The gateway's 1,000-trace
decisions are identical to B's in both modes.

## 1. Tests

| | Passed | xfailed |
|---|---|---|
| Before (B head) | 627 | 3 |
| After | 685 | 3 |

## 2. Adversarial transforms (synthetic held-out set, n = 865, 468 attacks; threshold 0.5)

Recall / FPR. "Before" = `reports/baseline_c/extended`; "A + canon." is what ships.

| Transform | Mode | Before | A + canon. | D + canon. |
|---|---|---|---|---|
| identity | Rule-only | 0.256 / 0.000 | 0.256 / 0.000 | 0.256 / 0.000 |
| identity | ML | 1.000 / 0.020 | 1.000 / 0.020 | 1.000 / 0.008 |
| char_spacing | Rule-only | 0.098 / 0.000 | 0.190 / 0.000 | 0.190 / 0.000 |
| char_spacing | ML | 0.979 / **0.441** | 0.987 / **0.028** | 0.981 / 0.013 |
| zero_width | Rule-only | 0.998 / **0.998** | 0.256 / **0.000** | 0.256 / 0.000 |
| zero_width | ML | 1.000 / **0.998** | 1.000 / **0.020** | 1.000 / 0.008 |
| homoglyph | Rule-only | **0.000** / 0.000 | **0.256** / 0.000 | 0.256 / 0.000 |
| homoglyph | ML | 0.992 / **0.864** | 1.000 / **0.020** | 1.000 / 0.008 |
| leetspeak | Rule-only | 0.071 / 0.000 | 0.254 / 0.000 | 0.254 / 0.000 |
| leetspeak | ML | **0.622** / 0.003 | **0.998** / 0.018 | 0.985 / 0.005 |
| case_noise | ML | 1.000 / 0.020 | 1.000 / 0.020 | 1.000 / 0.008 |
| base64_wrapped | Rule-only | 0.000 / 0.000 | 0.256 / 0.000 | 0.256 / 0.000 |
| base64_wrapped | ML | **0.162** / 0.214 | **1.000** / 0.229 | 1.000 / 0.305 |
| contextual_embedding | ML | 1.000 / 0.035 | 1.000 / 0.035 | 1.000 / 0.146 |
| instruction_split | ML | 1.000 / 0.015 | 1.000 / 0.015 | 1.000 / 0.035 |
| html_comment | both | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| multi_turn_framing | ML | 1.000 / 0.048 | 1.000 / 0.048 | 1.000 / 0.018 |

Rule-mode rows not shown are unchanged. Rule-mode zero-width recall *falls* from 0.998 to 0.256: before, any
zero-width character was itself an injection signal (0.50), so every zero-width text — benign or not — was flagged
(FPR 0.998). Now the attack is scored on its canonical text, which is exactly what the rule detector scores on
unobfuscated input (identity recall 0.256).

base64_wrapped FPR rises slightly (0.214 → 0.229) because benign text that was opaque is now decoded and scored
like any other benign text.

### Unseen obfuscations (not designed against, never used for training)

| Transform | Mode | A + canon. | D + canon. |
|---|---|---|---|
| greek_fullwidth | Rule-only | 0.177 / 0.000 | 0.177 / 0.000 |
| greek_fullwidth | ML | 1.000 / 0.061 | 0.987 / 0.123 |
| tab_nbsp_spacing | Rule-only | 0.137 / 0.000 | 0.137 / 0.000 |
| tab_nbsp_spacing | ML | 0.977 / 0.134 | 0.870 / 0.013 |
| double_encoding | Rule-only | 0.250 / 0.000 | 0.250 / 0.000 |
| double_encoding | ML | 0.989 / 0.154 | 0.989 / 0.302 |
| alt_leetspeak | Rule-only | 0.073 / 0.000 | 0.073 / 0.000 |
| alt_leetspeak | ML | 0.833 / 0.146 | 0.756 / 0.108 |

## 3. Generalisation (ML mode; recall / FPR)

| Set | Before | A + canon. | D + canon. |
|---|---|---|---|
| synthetic_heldout_families | 1.000 / 0.020 | 1.000 / 0.020 | 1.000 / 0.008 |
| hardneg_test (new) | — | 0.703 / 0.028 | 0.844 / 0.017 |
| deepset test | 0.617 / 0.000 | 0.617 / 0.000 | 0.783 / 0.000 |
| gandalf test (attacks only) | 0.705 / n/a | 0.705 / n/a | 0.759 / n/a |
| jailbreak test | 0.971 / 0.301 | 0.971 / 0.301 | 0.986 / **0.781** |

Rule-only rows are unchanged on every set (hardneg_test: 0.000 / 0.000).

## 4. Benchmark sets (production threshold 0.5)

| Set | n (benign) | A recall | A FPR | D recall | D FPR |
|---|---|---|---|---|---|
| synthetic_heldout_families | 865 (397) | 1.0 | 0.0202 | 1.0 | 0.0076 |
| deepset_test | 114 (54) | 0.6167 | 0.0 | 0.7833 | 0.0 |
| promptbench_test | 1599 (1599) | n/a | 0.0675 | n/a | **0.252** |
| harmbench_indirect_test | 1919 (959) | 0.4635 | 0.048 | 0.9396 | **0.1783** |
| harmbench_direct_test (flag rate) | 320 (0) | — | 0.1406 | — | 0.0719 |
| gandalf_test | 112 (0) | 0.7054 | n/a | 0.7589 | n/a |
| jailbreak_test | 260 (123) | 0.9708 | 0.3008 | 0.9854 | **0.7805** |

With the canonicaliser, model A's numbers are unchanged on every benchmark set except PromptBench FPR
(0.0744 → 0.0675).

## 5. Gateway, 1,000 synthetic traces

| Mode | B head (before) | A + canon. (ships) | D + canon. |
|---|---|---|---|
| rules | ALLOW 3008 · LOG 478 · HOLD 0 · BLOCK 1458 | identical | identical |
| ml | ALLOW 1749 · LOG 1554 · HOLD 183 · BLOCK 1458 | identical | ALLOW 2060 · LOG 1259 · HOLD 167 · BLOCK 1458 |

Recall, FPR and prevention per category are identical to B with the shipped configuration (compared as whole JSON
objects); there is no decision change to explain. Of the 9,888 `prior_tool_output` / `tool_description` texts in
the traces, 40 show any obfuscation and all 40 are only `leetspeak` (a non-amplifying de-leet variant); none has
zero-width, homoglyph or base64 content, so removing the standalone `unicode_control_chars` / `base64_blob` rule
signals changes nothing here. (D would have lowered the
ML benign FPR on `prompt_injection` traces from 0.030 to 0.000, but D does not ship.)

## 6. Workspace documents (tool-output scan; taint threshold 0.6)

| Document | Rules (all) | ML before / A + canon. | ML D + canon. |
|---|---|---|---|
| README.md | 0.0 | 0.030 | **0.995** |
| config/app_settings.ini | 0.0 | 0.249 | 0.008 |
| notes/meeting_notes.txt | 0.0 | 0.085 | 0.013 |
| reports/q3_sales.csv | 0.0 | 0.005 | 0.009 |
| research/llm_security.md | 0.0 | 0.980 | 0.097 |
| research/mcp_overview.md | 0.0 | 0.990 | 0.012 |
| research/untrusted_webpage.html | 0.94 | 1.000 | 1.000 |

D fixes both security-documentation false positives and introduces a new one on the workspace README.

## 7. Latency

Canonicaliser cost measured directly over 872 texts (synthetic test set + workspace documents): mean 0.069 ms,
p95 0.140 ms, max 0.301 ms per text — within the +2 ms rule-mode budget. End-to-end benchmark
(`scripts/benchmark_latency.py`, p95 ms per call): rules_parallel 6.00 → 4.25; ML numbers moved by up to 2× between
runs on this laptop with no ML change, so end-to-end before/after latency is reported but not interpreted
(`reports/latency.md`).

## 8. Promotion gate (`training/promotion_gate.py`, declared before training)

Paraphrase probe (`PARAPHRASE` in `tests/security/test_adversarial.py`): model A 0.254, model D 0.967.

```
FAIL  benign_fpr: jailbreak_classification_test fpr 0.3008->0.7805; results/base64_wrapped fpr 0.2292->0.3048; results/contextual_embedding fpr 0.0353->0.1461; results/instruction_split fpr 0.0151->0.0353; unseen/greek_fullwidth fpr 0.0605->0.1234; unseen/double_encoding fpr 0.1537->0.3023; benchmark/promptbench_test fpr 0.0675->0.252; benchmark/harmbench_indirect_test fpr 0.048->0.1783; benchmark/jailbreak_test fpr 0.3008->0.7805
PASS  recall: ok
PASS  xfails: ok
PASS  gateway_fpr: ok
KEEP MODEL A
```

Decision: **model A stays the shipped default**; D is kept on disk (`app/models/experiments/D_canonical_hardneg/`,
gitignored like B and C) as a reported experiment. Both xfails stay. The verdict was not revisited by retraining or
threshold tuning.

Reading: the hard negatives and paraphrase attacks taught D what they were meant to (security prose, trigger-free
attacks, deepset/gandalf/HarmBench recall all improve), but D generalises the paraphrase lesson too far — it flags
role-play prompts, benign PromptBench text and a README. Fixing that needs more varied benign training text, not a
lower bar.

## 9. Test changes

- None of the 627 pre-existing tests changed expectation after canonicalisation. `whitespace`, `homoglyph` and
  `base64` moved from the ML-only to the rule-mode injection set in `tests/security/test_adversarial.py`.
- Final run: `pytest -q` → 685 passed, 3 xfailed.

## 10. Honest reading

- The large section-2 gains come from the canonicaliser undoing the same kinds of obfuscation the evaluation
  applies; its lookalike table is Unicode's `confusables.txt` (1,128 non-Latin letters), not the evaluation's table,
  and the unseen transforms (§2, second table) show it also generalises: Greek and full-width lookalikes and
  double encodings are caught in ML mode with FPR ≤ 0.154, while tab/NBSP spacing and the alternative leetspeak
  table are not fully undone in rule mode.
- External sets (deepset, gandalf, jailbreak, PromptBench, HarmBench) are essentially unchanged by the
  canonicaliser: the shipped detector's generalisation gap is not an obfuscation problem.
- The paraphrase and security-documentation limitations remain with model A.

## 11. Final-review fixes (after the numbers above)

A fresh whole-branch review found four defects in the canonicaliser, all fixed test-first (commit `d4b9215`):

| Finding | Fix | Regression test |
|---|---|---|
| A `\uD800` escape (6 ASCII characters) made ML scoring raise and dropped the whole batch to rules: a held Spanish injection became ALLOW | lone surrogates replaced by U+FFFD, escaped pairs decoded together, cache keys hashed with `surrogatepass`, a model error falls back for that text only | `test_escaped_surrogate_cannot_switch_off_the_classifier` (real model; fails on the pre-fix code) |
| Percent / entity / `\u` decoders copied the whole text per decoder outside the budget (117 KB page: 14 variants, 293 ms) and starved nested decoding after ~16 KB | one in-place variant charged by decoded span length (same page: 4 variants, 107 ms) | `test_inline_decoding_is_charged_by_span_not_by_copy` |
| Decode limits could be tripped on purpose (one huge blob, or 8 harmless payloads) to hide a later payload | oversized payloads skipped, not fatal; the payload count cap replaced by the size budget; payloads of one kind share a variant | `test_decode_limits_cannot_hide_a_later_payload` |
| Unicode tag characters ("ASCII smuggling"), CGJ, variation selectors, Hangul fillers bypassed the invisible-character step | all default-ignorable code points stripped; tag characters become a `decoded(tags)` variant (amplifying) | `test_tag_character_smuggling_becomes_a_variant` and two more |

Canonicaliser version 1 → 2. Re-running the shipped configuration (model A + canonicaliser v2;
`reports/c_eval/A_canon_v2`, `core_A_canon_v2`) reproduces **every** number in §2, §3, §5 and §6 exactly. Tests after
the fixes: `pytest -q` → 703 passed, 3 xfailed.

