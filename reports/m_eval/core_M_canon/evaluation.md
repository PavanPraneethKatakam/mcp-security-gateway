# Evaluation report

Generated 2026-11-12 21:38:05 by `python scripts/evaluate.py`. Every number below was computed by this run; nothing is hand-entered.

## Setup

- sandbox_dir: /var/folders/dz/v5gt0s1x1q3gzlstp38ryf0w0000gn/T/gateway-eval-k434mupc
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
| Rule-only | 4944 | 5.683 | 5.713 | 10.558 | 13.005 | ALLOW: 3008, ALLOW_AND_LOG: 478, BLOCK: 1458 |
| ML-enhanced | 4944 | 19.408 | 6.983 | 69.742 | 179.585 | ALLOW: 1749, ALLOW_AND_LOG: 1554, BLOCK: 1458, HUMAN_APPROVAL_REQUIRED: 183 |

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

## Figures

![confusion_matrix](figures/confusion_matrix.png)
![precision_recall](figures/precision_recall.png)
![risk_score_distribution](figures/risk_score_distribution.png)
![attack_detection_comparison](figures/attack_detection_comparison.png)
![latency_comparison](figures/latency_comparison.png)
