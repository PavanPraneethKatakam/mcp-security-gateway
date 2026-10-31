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
