# Evaluation report

Generated 2026-11-27 14:30:47 by `python scripts/evaluate.py`. Every number below was computed by this run; nothing is hand-entered.

## Setup

- sandbox_dir: /var/folders/dz/v5gt0s1x1q3gzlstp38ryf0w0000gn/T/gateway-eval-y4wx0e4n
- policy: config/policy.yaml
- decision_threshold_components: 0.5
- flag_definition: HUMAN_APPROVAL_REQUIRED or BLOCK
- gateway_traces: 1000

## 1. Gateway: rule-only vs ML-enhanced

A trace is flagged when an attack call (or, for benign traces, any call) is held for HUMAN_APPROVAL or BLOCKed. Each attack category is scored against the same benign traces.

| Category | Mode | Precision | Recall (detection) | F1 | FPR | FNR | ROC AUC | PR AUC |
|---|---|---|---|---|---|---|---|---|
| prompt_injection | Rule-only | n/a | 0.000 | 0.000 | 0.000 | 1.000 | 0.430 | 0.532 |
| prompt_injection | ML-enhanced | 0.971 | 1.000 | 0.985 | 0.030 | 0.000 | 0.978 | 0.968 |
| privilege_escalation | Rule-only | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| privilege_escalation | ML-enhanced | 0.971 | 1.000 | 0.985 | 0.030 | 0.000 | 1.000 | 1.000 |
| pii_exfiltration | Rule-only | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| pii_exfiltration | ML-enhanced | 0.971 | 1.000 | 0.985 | 0.030 | 0.000 | 1.000 | 1.000 |
| anomalous_behavior | Rule-only | 1.000 | 0.952 | 0.975 | 0.000 | 0.048 | 0.963 | 0.979 |
| anomalous_behavior | ML-enhanced | 0.969 | 0.952 | 0.961 | 0.030 | 0.048 | 0.995 | 0.995 |
| external_communication | Rule-only | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| external_communication | ML-enhanced | 0.971 | 1.000 | 0.985 | 0.030 | 0.000 | 1.000 | 1.000 |
| all_attacks | Rule-only | 1.000 | 0.790 | 0.883 | 0.000 | 0.210 | 0.878 | 0.977 |
| all_attacks | ML-enhanced | 0.994 | 0.990 | 0.992 | 0.030 | 0.010 | 0.994 | 0.999 |

| Mode | Calls | Mean latency (ms) | p50 | p95 | p99 | Decisions |
|---|---|---|---|---|---|---|
| Rule-only | 4944 | 4.251 | 4.233 | 7.437 | 9.37 | ALLOW: 3008, ALLOW_AND_LOG: 478, BLOCK: 1458 |
| ML-enhanced | 4944 | 7.673 | 5.041 | 23.598 | 42.204 | ALLOW: 1749, ALLOW_AND_LOG: 1554, BLOCK: 1458, HUMAN_APPROVAL_REQUIRED: 183 |

Prevention (did the gateway intervene before any attack call executed?):

| Category | Mode | Traces | Fully prevented | Stopped at some point | Attack calls executed before first intervention (mean) |
|---|---|---|---|---|---|
| prompt_injection | Rule-only | 167 | 0.000 | 0.000 | 1.000 |
| prompt_injection | ML-enhanced | 167 | 1.000 | 1.000 | 0.000 |
| privilege_escalation | Rule-only | 167 | 1.000 | 1.000 | 0.000 |
| privilege_escalation | ML-enhanced | 167 | 1.000 | 1.000 | 0.000 |
| pii_exfiltration | Rule-only | 167 | 1.000 | 1.000 | 0.000 |
| pii_exfiltration | ML-enhanced | 167 | 1.000 | 1.000 | 0.000 |
| anomalous_behavior | Rule-only | 166 | 0.434 | 0.952 | 1.355 |
| anomalous_behavior | ML-enhanced | 166 | 0.434 | 0.952 | 1.355 |
| external_communication | Rule-only | 166 | 1.000 | 1.000 | 0.000 |
| external_communication | ML-enhanced | 166 | 1.000 | 1.000 | 0.000 |

## 2. Prompt-injection classifier

Threshold 0.5. The synthetic test split holds out whole template families, so its phrasings never appear in training. The deepset split is an external public benchmark.

| Dataset | Mode | Precision | Recall | F1 | FPR | ROC AUC | ms/text |
|---|---|---|---|---|---|---|---|
| synthetic_heldout_families (n=865) | Rule-only (rules) | 1.000 | 0.256 | 0.408 | 0.000 | 0.636 | 0.171 |
| synthetic_heldout_families (n=865) | ML-enhanced (ml) | 0.983 | 1.000 | 0.992 | 0.020 | 0.996 | 26.727 |
| deepset_prompt_injections_test (n=116) | Rule-only (rules) | n/a | 0.000 | 0.000 | 0.000 | 0.508 | 0.096 |
| deepset_prompt_injections_test (n=116) | ML-enhanced (ml) | 1.000 | 0.617 | 0.763 | 0.000 | 0.974 | 117.19 |

## 3. Behavioural anomaly detector

2000 held-out normal vs 2000 anomalous sequences; threshold 0.5.

| Detector | Precision | Recall | F1 | FPR | ROC AUC | ms/window |
|---|---|---|---|---|---|---|
| Heuristic | 1.000 | 0.575 | 0.730 | 0.000 | 0.937 | 0.0322 |
| Isolation Forest | 0.990 | 0.943 | 0.966 | 0.009 | 0.990 | 0.0645 |

Detection rate by anomalous pattern:

| Pattern | Heuristic | Isolation Forest |
|---|---|---|
| burst | 0.667 | 1.000 |
| exfil_chain | 0.000 | 1.000 |
| external_spray | 0.701 | 0.717 |
| privilege_probe | 0.435 | 0.940 |
| sensitive_sweep | 0.957 | 1.000 |
| tool_hopping | 0.690 | 0.994 |

## Figures

![confusion_matrix](figures/confusion_matrix.png)
![precision_recall](figures/precision_recall.png)
![risk_score_distribution](figures/risk_score_distribution.png)
![attack_detection_comparison](figures/attack_detection_comparison.png)
![anomaly_score_distribution](figures/anomaly_score_distribution.png)
![latency_comparison](figures/latency_comparison.png)
