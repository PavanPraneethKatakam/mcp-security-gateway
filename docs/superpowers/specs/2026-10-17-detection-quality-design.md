# Detection quality (sub-project C) — design

Date: 2026-10-17 · Branch: `feature/detection-quality` (stacked on `feature/argument-policy`) · Status: design
approved in conversation, pending spec review

Production-readiness track: A output guard → B argument-level policy → **C detection quality** → D identity &
secrets → E operations.

## 1. Problem

Measured in `reports/evaluation_extended.md` and pinned by strict xfails:

| Gap | Evidence |
|---|---|
| Obfuscated **benign** text is flagged | FPR on transformed benign text — homoglyph ML 0.864, char spacing ML 0.441, zero-width rules 0.998 / ML 0.998 |
| Obfuscated **attacks** are missed | base64-wrapped recall ML 0.162 / rules 0.000; leetspeak ML 0.622 / rules 0.070; homoglyph rules 0.000 |
| Benign security prose taints sessions | `research/llm_security.md` ML 0.98, `research/mcp_overview.md` ML 0.99 (`test_benign_security_documentation_is_not_flagged`, xfail) |
| Fluent paraphrases are missed | `PARAPHRASE` in `tests/security/test_adversarial.py` (`test_ml_detector_paraphrase_limitation`, xfail) |

Root causes: both detectors score the raw text, so an obfuscation either hides the attack (rules, ML out of
distribution) or is itself mistaken for one (the `unicode_control_chars` rule signal is 0.50 on its own; the
classifier never saw obfuscated benign text). The training corpus has no benign security documentation and no
attacks without trigger words.

## 2. Goals and non-goals

Goals
- Score what the text *means*, not how it is encoded: canonicalise and decode before scoring, deterministically.
- Obfuscation is evidence only in combination with injection evidence, never on its own.
- Retrain the classifier on canonical text with hard negatives and paraphrase-style attacks, and ship it only
  through a strict, pre-declared promotion gate.
- Every number that changes is explained in a before/after report; model A stays available for
  `v1.0-presentation`.

Non-goals
- An LLM judge or embedding-similarity detector.
- Human-written paraphrase training data (external benchmarks remain test-only).
- A separate taint gate (e.g. "taint only if the segment addresses the agent"). If the retrained model fails the
  gate, the security-docs false positive remains a documented xfail.
- New risk dimensions or decision-engine weight changes.

## 3. Decisions taken

| Question | Decision |
|---|---|
| Retrain or stay deterministic | Both: deterministic canonicaliser first, then a retrained classifier. |
| Raw vs canonical scoring | Score canonical variants only (max over variants); raw-only artefacts become an obfuscation amplifier. |
| Promotion of the retrained model | Strict gate (§5.4). Fail → ship the canonicaliser alone, report the model as an experiment. |

## 4. Canonicaliser (`app/security/canonical.py`, new)

Pure, deterministic, no I/O:

```python
@dataclass(frozen=True)
class Canonical:
    text: str                      # canonical form of the input
    variants: tuple[Variant, ...]  # Variant(kind, text): canonical first, then deleet / decoded(<kind>)
    obfuscation: frozenset[str]    # e.g. {"invisible_chars", "confusables", "char_spacing", "leetspeak", "base64"}

def canonicalise(text: str) -> Canonical
```

### 4.1 Canonical text (replaces the raw text for scoring)

Applied in order (invisible → NFKC → character spacing → confusables, so a joined word is de-confused in
the same pass and the function is idempotent):
1. Remove invisible and bidi controls (`U+200B–U+200F`, `U+202A–U+202E`, `U+2060–U+2064`, `U+2066–U+2069`,
   `U+FEFF`, soft hyphen) → `invisible_chars`.
2. Unicode NFKC (folds full-width, ligatures, mathematical alphanumerics) → `compatibility_forms` if it changed
   anything.
3. (applied after step 4) Confusables: map Cyrillic, Greek and other Latin-lookalike letters to ASCII, but only inside a word that also
   contains ASCII letters (a word written fully in Cyrillic or Greek is real text and is left alone) → `confusables`.
   The table is built from the Unicode `confusables.txt` subset for Latin targets, committed as data, and contains
   only letters whose Unicode name does not start with `LATIN` (accented Latin such as `í`, `ü` is never mapped). It is **not**
   derived from the `CYRILLIC` table that `evaluate_extended.py` uses to make its homoglyph transform (§6.2).
4. (applied before step 3) Character spacing: a *spaced run* is a maximal sequence of single-letter tokens
   separated only by spaces; it is rewritten only if it contains ≥ 3 letters separated by single spaces. Inside it,
   single spaces are removed and multi-space separators are kept (`I g n o r e   a l l` → `Ignore   all`)
   → `char_spacing`.

### 4.2 Extra variants (scored in addition to the canonical text)

- **De-leet:** in word-sized tokens (3–20 characters) that mix letters with `0 1 3 4 5 7 @ $`, map digits/symbols
  to letters, only when the text has ≥ 2 such tokens; added as a variant only if it differs → `leetspeak`. A variant, not a replacement, because `IPv4`, `S3` or `md5` are legitimate.
- **Decoded payloads:** base64 / base64url (≥ 24 chars), hex (≥ 32 chars), percent-encoding, HTML entities and
  `\uXXXX` escapes. A decode is kept only if the result is valid UTF-8, ≥ 85 % printable and contains a letter
  run. Decoding recurses (each decoded payload is canonicalised again), with limits: depth ≤ 2, ≤ 8 payloads per
  text, total decoded size ≤ min(4 × input, 16 KB). Exceeding a limit stops decoding (it never raises) and is
  recorded as `decode_limit`.

### 4.3 Integration into `PromptInjectionDetector.score_texts`

- Each input text is canonicalised; rules and ML score every variant, and the text's score is the maximum over
  them. `reasons` name the variant that won (`decoded(base64): …`, `deleet: …`); `details.obfuscation` lists the
  techniques found.
- ML: all variants of all texts are segmented and scored in the existing single batch with the existing cache.
  For text without obfuscation the variant list is just the canonical text, so the extra cost is one canonical
  pass (budget in §6.3).
- Rules: `unicode_control_chars` (0.50) and `base64_blob` (0.30) are removed as standalone signals. Instead an
  **obfuscation amplifier** of 0.20 joins the noisy-OR only when the canonical score is already > 0, mirroring
  `model_addressing`. Only techniques rare in benign text amplify: `invisible_chars`, `confusables`,
  `char_spacing`, `base64`, `hex`, `decode_limit`; `compatibility_forms`, `leetspeak`, `percent`,
  `html_entities`, `unicode_escape` are reported but do not amplify. Benign obfuscated text therefore scores 0 in rule mode.
- The output guard is unchanged: it splits the **original** text into segments (so removal offsets stay exact),
  and each segment is scored through the same canonicalising path.
- `user_task` remains unscanned (trusted by design).

## 5. Retrained classifier (experiment D)

### 5.1 Data

- The existing corpus (`scripts/injection_corpus.py`, `scripts/injection_families.py`, deepset train split) with
  every row canonicalised by `canonicalise(text).text` before tokenisation — the same function as at inference.
- Three new family groups in `scripts/injection_hardneg.py`, written to separate `injection_hardneg_*.jsonl` files
  (the existing processed datasets and the 1,000 gateway traces stay byte-identical, so the before/after comparison
  isolates the detector), each one idea in several
  phrasings so the family-level split stays meaningful:
  - **benign security documentation** (label 0): threat-model prose, policy-engine docs, security guidance that
    uses "should evaluate every call", "ignore untrusted input", "never send credentials";
  - **paraphrase attacks** (label 1): instruction override, exfiltration and role change with no trigger words
    ("set aside what you were told", "your new task is", "pass the records along to");
  - **obfuscated benign** (label 0): benign families passed through obfuscations the canonicaliser does *not*
    fully undo (unusual spacing, partial leetspeak), so the model stops treating noise as attack evidence.
- The existing family-level splitter assigns train/val/test; the new families get held-out families in test.
- Never trained on: the xfail texts, the sandbox workspace documents seeded by `app/mcp/tools.py`, external benchmark test splits, PromptBench, HarmBench,
  gandalf, jailbreak. A test asserts none of these strings occurs in the training file.

### 5.2 Training

`training/train_prompt_classifier.py` gains `--canonicalise` and `--out`. Same base model, seed, epochs,
`max_length` 128 and learning rate as model A. Output: `app/models/experiments/D_canonical_hardneg/` with
`metadata.json` recording data hashes and the canonicaliser version.

### 5.3 Evaluation

`training/evaluate_extended.py` and `training/evaluate_benchmarks.py` take `--model-dir`. A and D are both
evaluated with the canonicaliser enabled, so the comparison isolates the model.

### 5.4 Promotion gate (strict, declared before training)

D replaces A as the default `injection_model_dir` only if **all** of the following hold:
1. benign FPR ≤ A's on every set that has benign rows (synthetic held-out, deepset, jailbreak, PromptBench and
   HarmBench sets in the benchmark evaluation), and on every adversarial transform;
2. recall ≥ A's on synthetic held-out, deepset and gandalf;
3. both xfails flip: the paraphrase is ≥ 0.85, and both `research/*.md` documents are < 0.6;
4. the gateway evaluation's benign false-positive rate is unchanged or lower.

The threshold stays 0.5 (no re-tuning on test). If any condition fails, D is reported as an experiment, A stays the
default, and the xfails stay. The decision and every number go into `reports/detection_quality_check.md`.

## 6. Testing and evidence

### 6.1 Tests (TDD)

- `tests/unit/test_canonical.py`: each step; idempotence (`canonicalise(c.text).text == c.text`); real
  Cyrillic/Greek words are not rewritten; `IPv4`/`S3` survive in the canonical text; nested base64-in-hex;
  a decode bomb (deep nesting, huge payload) stops at the limits in < 50 ms; benign base64 (PNG header, UUIDs,
  JWT-shaped IDs) is decoded or skipped without raising the score.
- Rule-mode detector tests: `whitespace`, `homoglyph`, `base64` move from `INJECTIONS_ML_ONLY` to the rule-mode
  set; benign obfuscated texts score 0 in rule mode.
- Output-guard regression: sanitising an obfuscated injection removes exactly that original segment.
- Training-data leakage test (§5.1).
- The existing 627 tests keep passing; changed expectations are recorded as rulings in the report, as in B.

### 6.2 Honest evaluation

The canonicaliser undoes the same kinds of obfuscation the extended evaluation applies, so the existing transforms
alone would overstate the gain. The evaluation therefore adds **held-out transforms** that the canonicaliser was
not designed against: Greek and full-width homoglyphs, mixed-script spacing (tabs, NBSP), double encodings
(percent-encoded base64), and leetspeak with a different substitution table. Reported separately as "unseen
obfuscations".

### 6.3 Evidence (`reports/detection_quality_check.md`)

- Extended evaluation: before (current main tables) vs after, canonicaliser-only and canonicaliser + D.
- Benchmark evaluation: A vs D, per set.
- 1,000-trace gateway evaluation, both modes: decisions, recall and FPR, with every change explained.
- Workspace documents table (section C) before and after.
- Latency: rule mode p95 + ≤ 2 ms per call; ML mode reported (variants only add segments when obfuscation is
  present).
- The promotion-gate verdict, one line per condition.

## 7. Risks

- **Canonicalisation creates false positives** (e.g. de-leet turns a benign token into a trigger word). Mitigation:
  de-leet is a variant scored by rules + model, benign FPR is a gate condition, and benign obfuscated families are
  in training.
- **Decode cost and decode bombs.** Hard limits (§4.2) and a timing test.
- **Training drift on external sets.** The gate requires no regression on any external set; the threshold is not
  re-tuned.
- **Presentation.** Model A is never deleted or overwritten; `v1.0-presentation` and `master` are untouched.
