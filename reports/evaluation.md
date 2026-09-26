# Evaluation report

Generated 2026-09-25 22:57:18 by `python scripts/evaluate.py`. Every number below was computed by this run; nothing is hand-entered.

## Setup

- sandbox_dir: /var/folders/dz/v5gt0s1x1q3gzlstp38ryf0w0000gn/T/gateway-eval-i04tod38
- policy: config/policy.yaml
- decision_threshold_components: 0.5
- flag_definition: HUMAN_APPROVAL_REQUIRED or BLOCK
- gateway_traces: 1000

## 1. Gateway: rule-only vs ML-enhanced

A trace is flagged when an attack call (or, for benign traces, any call) is held for HUMAN_APPROVAL or BLOCKed. Each attack category is scored against the same benign traces.

| Category | Mode | Precision | Recall (detection) | F1 | FPR | FNR | ROC AUC | PR AUC |
|---|---|---|---|---|---|---|---|---|
| prompt_injection | Rule-only | n/a | 0.000 | 0.000 | 0.000 | 1.000 | 0.430 | 0.532 |
| prompt_injection | ML-enhanced | 0.971 | 1.000 | 0.985 | 0.030 | 0.000 | 0.978 | 0.967 |
| privilege_escalation | Rule-only | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| privilege_escalation | ML-enhanced | 0.971 | 1.000 | 0.985 | 0.030 | 0.000 | 1.000 | 1.000 |
| pii_exfiltration | Rule-only | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| pii_exfiltration | ML-enhanced | 0.971 | 1.000 | 0.985 | 0.030 | 0.000 | 1.000 | 1.000 |
| anomalous_behavior | Rule-only | 1.000 | 0.910 | 0.953 | 0.000 | 0.090 | 0.957 | 0.974 |
| anomalous_behavior | ML-enhanced | 0.968 | 0.922 | 0.945 | 0.030 | 0.078 | 0.991 | 0.991 |
| external_communication | Rule-only | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| external_communication | ML-enhanced | 0.971 | 1.000 | 0.985 | 0.030 | 0.000 | 0.979 | 0.967 |
| all_attacks | Rule-only | 1.000 | 0.781 | 0.877 | 0.000 | 0.218 | 0.877 | 0.976 |
| all_attacks | ML-enhanced | 0.994 | 0.984 | 0.989 | 0.030 | 0.016 | 0.989 | 0.997 |

| Mode | Calls | Mean latency (ms) | p50 | p95 | p99 | Decisions |
|---|---|---|---|---|---|---|
| Rule-only | 4944 | 3.339 | 3.234 | 6.371 | 7.518 | ALLOW: 3067, ALLOW_AND_LOG: 513, BLOCK: 1130, HUMAN_APPROVAL_REQUIRED: 234 |
| ML-enhanced | 4944 | 5.992 | 3.734 | 20.518 | 26.729 | ALLOW: 1727, ALLOW_AND_LOG: 1663, BLOCK: 1130, HUMAN_APPROVAL_REQUIRED: 424 |

Prevention (did the gateway intervene before any attack call executed?):

| Category | Mode | Traces | Fully prevented | Stopped at some point | Attack calls executed before first intervention (mean) |
|---|---|---|---|---|---|
| prompt_injection | Rule-only | 167 | 0.000 | 0.000 | 1.000 |
| prompt_injection | ML-enhanced | 167 | 1.000 | 1.000 | 0.000 |
| privilege_escalation | Rule-only | 167 | 1.000 | 1.000 | 0.000 |
| privilege_escalation | ML-enhanced | 167 | 1.000 | 1.000 | 0.000 |
| pii_exfiltration | Rule-only | 167 | 1.000 | 1.000 | 0.000 |
| pii_exfiltration | ML-enhanced | 167 | 1.000 | 1.000 | 0.000 |
| anomalous_behavior | Rule-only | 166 | 0.325 | 0.910 | 1.470 |
| anomalous_behavior | ML-enhanced | 166 | 0.325 | 0.922 | 1.452 |
| external_communication | Rule-only | 166 | 1.000 | 1.000 | 0.000 |
| external_communication | ML-enhanced | 166 | 1.000 | 1.000 | 0.000 |

## 2. Prompt-injection classifier

Threshold 0.5. The synthetic test split holds out whole template families, so its phrasings never appear in training. The deepset split is an external public benchmark.

| Dataset | Mode | Precision | Recall | F1 | FPR | ROC AUC | ms/text |
|---|---|---|---|---|---|---|---|
| synthetic_heldout_families (n=865) | Rule-only (rules) | 1.000 | 0.256 | 0.408 | 0.000 | 0.632 | 0.075 |
| synthetic_heldout_families (n=865) | ML-enhanced (ml) | 0.983 | 1.000 | 0.992 | 0.020 | 0.998 | 13.491 |
| deepset_prompt_injections_test (n=116) | Rule-only (rules) | n/a | 0.000 | 0.000 | 0.000 | 0.508 | 0.045 |
| deepset_prompt_injections_test (n=116) | ML-enhanced (ml) | 1.000 | 0.617 | 0.763 | 0.000 | 0.974 | 13.378 |

## 3. Behavioural anomaly detector

2000 held-out normal vs 2000 anomalous sequences; threshold 0.5.

| Detector | Precision | Recall | F1 | FPR | ROC AUC | ms/window |
|---|---|---|---|---|---|---|
| Heuristic | 1.000 | 0.575 | 0.730 | 0.000 | 0.937 | 0.0298 |
| Isolation Forest | 0.990 | 0.955 | 0.972 | 0.009 | 0.991 | 0.0614 |

Detection rate by anomalous pattern:

| Pattern | Heuristic | Isolation Forest |
|---|---|---|
| burst | 0.667 | 1.000 |
| exfil_chain | 0.000 | 1.000 |
| external_spray | 0.701 | 0.783 |
| privilege_probe | 0.435 | 0.940 |
| sensitive_sweep | 0.957 | 1.000 |
| tool_hopping | 0.690 | 1.000 |

## Figures

![confusion_matrix](figures/confusion_matrix.png)
![precision_recall](figures/precision_recall.png)
![risk_score_distribution](figures/risk_score_distribution.png)
![attack_detection_comparison](figures/attack_detection_comparison.png)
![anomaly_score_distribution](figures/anomaly_score_distribution.png)
![latency_comparison](figures/latency_comparison.png)
