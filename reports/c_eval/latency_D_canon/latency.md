# Latency benchmark

Generated 2026-10-17 16:29:29 by `python scripts/benchmark_latency.py`. 60 traces, 291 calls per configuration; single machine, CPU inference; absolute numbers vary with load.

Decisions identical across ML configurations: **True**. Inference cache: {'hits': 3470, 'misses': 188}.

| Configuration | Stage | Mean (ms) | p50 | p95 | p99 |
|---|---|---|---|---|---|
| rules_parallel | total | 3.172 | 3.619 | 4.553 | 4.879 |
| rules_parallel | analysis | 0.854 | 0.836 | 1.016 | 1.191 |
| rules_parallel | model | 0.137 | 0.128 | 0.184 | 0.372 |
| rules_parallel | prompt_injection | 0.071 | 0.058 | 0.104 | 0.298 |
| rules_parallel | behavioral_anomaly | 0.066 | 0.066 | 0.079 | 0.094 |
| rules_parallel | tool | 1.862 | 1.708 | 2.424 | 2.797 |
| rules_parallel | output_scan | 0.195 | 0.132 | 0.484 | 0.561 |
| ml_sequential_nocache | total | 51.107 | 24.117 | 116.28 | 149.666 |
| ml_sequential_nocache | analysis | 18.525 | 17.792 | 22.339 | 34.019 |
| ml_sequential_nocache | model | 17.374 | 16.638 | 21.093 | 32.884 |
| ml_sequential_nocache | prompt_injection | 17.054 | 16.32 | 20.785 | 32.573 |
| ml_sequential_nocache | behavioral_anomaly | 0.32 | 0.313 | 0.36 | 0.767 |
| ml_sequential_nocache | tool | 2.551 | 2.41 | 3.317 | 3.789 |
| ml_sequential_nocache | output_scan | 19.402 | 18.931 | 54.666 | 59.681 |
| ml_parallel_nocache | total | 51.255 | 23.831 | 115.978 | 149.623 |
| ml_parallel_nocache | analysis | 18.366 | 17.579 | 21.478 | 31.675 |
| ml_parallel_nocache | model | 17.485 | 16.722 | 20.539 | 30.811 |
| ml_parallel_nocache | prompt_injection | 17.02 | 16.243 | 20.082 | 30.385 |
| ml_parallel_nocache | behavioral_anomaly | 0.465 | 0.467 | 0.576 | 0.646 |
| ml_parallel_nocache | tool | 2.618 | 2.445 | 3.527 | 3.993 |
| ml_parallel_nocache | output_scan | 19.485 | 18.553 | 55.807 | 58.369 |
| ml_parallel_cache | total | 9.777 | 4.837 | 40.045 | 69.59 |
| ml_parallel_cache | analysis | 4.186 | 1.335 | 17.416 | 25.221 |
| ml_parallel_cache | model | 3.366 | 0.5 | 16.707 | 24.477 |
| ml_parallel_cache | prompt_injection | 2.957 | 0.08 | 16.211 | 23.924 |
| ml_parallel_cache | behavioral_anomaly | 0.408 | 0.411 | 0.522 | 0.563 |
| ml_parallel_cache | tool | 2.951 | 2.034 | 2.963 | 3.992 |
| ml_parallel_cache | output_scan | 2.041 | 0.212 | 18.152 | 31.645 |
| ml_parallel_cache_warm | total | 3.808 | 4.308 | 5.319 | 5.783 |
| ml_parallel_cache_warm | analysis | 1.29 | 1.273 | 1.507 | 1.643 |
| ml_parallel_cache_warm | model | 0.473 | 0.472 | 0.58 | 0.789 |
| ml_parallel_cache_warm | prompt_injection | 0.088 | 0.074 | 0.128 | 0.351 |
| ml_parallel_cache_warm | behavioral_anomaly | 0.386 | 0.389 | 0.475 | 0.521 |
| ml_parallel_cache_warm | tool | 2.022 | 1.862 | 2.758 | 3.101 |
| ml_parallel_cache_warm | output_scan | 0.235 | 0.179 | 0.584 | 0.63 |

Per-analyzer latency (ml_parallel_cache):

| Analyzer | Mean | p95 |
|---|---|---|
| tool_risk | 0.003 | 0.003 |
| permission_scope | 0.201 | 0.608 |
| data_sensitivity | 0.062 | 0.146 |
| prompt_injection | 2.957 | 16.211 |
| behavioral_anomaly | 0.408 | 0.522 |
| external_risk | 0.007 | 0.037 |
