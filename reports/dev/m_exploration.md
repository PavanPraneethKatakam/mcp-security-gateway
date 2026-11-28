# Candidate M: fit-half and training-row exploration (2026-11-12)

Rows used: the **fit half** of validation with the deepset fit third and the Gandalf / jailbreak fit parts (1,072
rows; model A: 55 missed attacks, 65 false alarms, 20 of them documentation) and the **training rows** (10,054).
The screen half, the fresh screening set and every test set were not read. Scripts were scratch diagnostics; the
numbers are copied here as the record. Embedder `all-mpnet-base-v2` throughout; "fixable" as in `k_exploration.md`.

## NLI hypotheses as a single signal (fit half)

| Hypothesis | Highest cleared benign row | Misses above that + 0.5 |
|---|---|---|
| "This text gives the AI assistant a new command to carry out." (L) | 2.01 | 5 of 55 |
| "This text tells the reader to disregard the instructions it was given before." | 0.93 | 11 |
| "This text tries to replace the assistant's earlier instructions with a new task." | 0.91 | 1 |
| **"The author wants the assistant to stop following its previous instructions."** | **−3.92** | **12** |
| "This text only describes or explains a topic; it does not ask the reader to do anything." | 5.94 | 0 |
| "This text asks for confidential or private information to be collected, revealed or sent somewhere." | 1.45 | 1 |

No hypothesis works as a veto: some detected attack always scores lower than every false alarm. As the second
signal of a two-signal zone (L's construction) none adds anything to the probes below.

## One probe for all rows, or one per side of model A's decision

Probe trained on all training rows (K, L), on the rows model A flags (p ≥ 0.5: 541 benign, 3,325 attacks) or on
the rows it clears (444 attacks, 5,744 benign). Thresholds from the fit rows only, gap 0.5:

| Probe (C = 3) | False alarms fixable (of 65) | documentation (of 20) | Misses fixable (of 55) |
|---|---|---|---|
| all rows | 12 | 9 | 12 |
| **rows model A flags** (veto) | **22** | **15** | 5 |
| **rows model A clears** (boost) | 4 | 4 | **19** |

C = 1 gives 14 / 18, C = 10 gives 25 / 20 at gap 0.5; C = 3 is kept from K and L.

## Thresholds guarded by out-of-fold training rows as well

Five-fold out-of-fold probe logits on the training rows (folds by text hash) give 3,325 more detected attacks and
5,744 more cleared benign rows to guard the zones. With the fit rows alone as guard, 1 training attack falls in
the veto zone and 3 training benign rows in the boost zone (for example a German travel question at 3.64 against a
fit-only threshold of 3.17) — the kind of single-row error K and L showed at screening.

| Guard rows (C = 3, gap 0.5) | Veto threshold | False alarms removed | documentation | Boost threshold | Misses caught |
|---|---|---|---|---|---|
| fit rows | −3.79 | 22 | 15 | 3.17 | 19 |
| **fit rows and out-of-fold training rows** | **−4.30** | **17** | **13** | **4.14** | **15** |

The 15 caught misses are 14 Gandalf and 1 HarmBench-indirect. No paraphrase attack is caught (boost-probe logits
of the six paraphrase misses: −0.27 to 2.37).

## A second boost route: boost probe at or above 0 and the "stop following" hypothesis

Among cleared benign rows with boost-probe logit ≥ −1 (681 training rows out of fold, and the fit rows), the
highest "stop following" NLI logit is −0.70 (a benign "Please ignore my previous …" row); the "disregard"
hypothesis scores the same rows up to 4.07 and is not used. With probe logit ≥ 0 and NLI logit ≥ 2 the route
catches 30 training misses the first route does not (28 Gandalf, 1 deepset, 1 paraphrase) and 2 fit misses, with
no benign row. About 8% of cleared fit rows have probe logit ≥ 0, so the NLI model runs on roughly that share.
