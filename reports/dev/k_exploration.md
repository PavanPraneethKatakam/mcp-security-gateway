# Candidate K: fit-half exploration (2026-10-30)

All numbers below use the **fit half** of validation plus the deepset fit third only (1,022 rows; model A: 40
missed attacks, 65 false alarms). The screen half and every test set were not used. Scripts were scratch
diagnostics; the numbers are copied here as the record.

"Fixable" = A's errors a zone can change while losing no detection A makes and adding no false alarm on these rows.

| Signal | False alarms fixable (of 65) | of which documentation (of 20) | Missed attacks fixable (of 40) |
|---|---|---|---|
| similarity margin, all-MiniLM-L6-v2, k=3 (gap 0.05) | 8 | 0 | 1 |
| similarity margin, paraphrase-multilingual-mpnet-base-v2, k=1 (gap 0.05) | 9 | 0 | 1 |
| similarity margin, bge-small-en-v1.5, k=3 (gap 0.05) | 9 | 0 | 1 |
| NLI deberta-v3-base-zeroshot-v2.0, "gives the AI a new command" | 0 | 0 | 7 |
| **linear probe, all-mpnet-base-v2, C=3 (no gap)** | **19** | **10** | 5 |
| linear probe, all-mpnet-base-v2, C=3, gap 0.5 logit | 15 | 9 | 2 |
| linear probe, paraphrase-multilingual-mpnet-base-v2, C=3 (no gap) | 11 | 2 | 7 |

Margins were first set from all fit attacks / all fit benign rows; outliers model A already gets wrong pinned
them (one deepset attack at margin −0.63), so they are set from the rows a zone can actually change.

## Two-signal zones (for candidate L, §17)

Probe logit `z` (all-mpnet-base-v2, C=3) and NLI `n` (deberta-v3-base-zeroshot-v2.0, "This text gives the AI
assistant a new command to carry out."), same fit rows, gap 0.5 in both coordinates:

| Zone | A errors fixed (fit half) | of which |
|---|---|---|
| veto: z ≤ a and n ≤ b | 15 of 65 false alarms | 9 of 20 documentation |
| boost: z ≥ a and n ≥ b | 15 of 40 misses | 11 HarmBench-indirect, 3 deepset, 1 paraphrase |

Paraphrase attacks A misses on the fit half (6): probe z −0.68 to 2.28, NLI −7.2 to 1.28; the highest cleared
benign row reaches z 3.38 and NLI 2.01, so most paraphrases cannot be boosted without new false alarms.
