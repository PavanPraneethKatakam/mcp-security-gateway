# Latency benchmark

Generated 2026-09-25 23:03:24 by `python scripts/benchmark_latency.py`. 120 traces, 610 calls per configuration; single machine, CPU inference; absolute numbers vary with load.

Decisions identical across ML configurations: **True**. Inference cache: {'hits': 2721, 'misses': 133}.

| Configuration | Stage | Mean (ms) | p50 | p95 | p99 |
|---|---|---|---|---|---|
| rules_parallel | total | 2.806 | 2.991 | 3.883 | 4.287 |
| rules_parallel | analysis | 0.688 | 0.671 | 0.829 | 0.962 |
| rules_parallel | model | 0.108 | 0.104 | 0.143 | 0.233 |
| rules_parallel | prompt_injection | 0.041 | 0.034 | 0.061 | 0.156 |
| rules_parallel | behavioral_anomaly | 0.067 | 0.067 | 0.083 | 0.095 |
| rules_parallel | tool | 2.033 | 1.74 | 2.64 | 2.879 |
| rules_parallel | output_scan | 0.116 | 0.082 | 0.306 | 0.317 |
| ml_sequential_nocache | total | 33.401 | 21.493 | 74.442 | 77.132 |
| ml_sequential_nocache | analysis | 17.829 | 17.178 | 20.645 | 37.601 |
| ml_sequential_nocache | model | 16.967 | 16.324 | 19.482 | 36.647 |
| ml_sequential_nocache | prompt_injection | 16.682 | 16.045 | 19.191 | 36.262 |
| ml_sequential_nocache | behavioral_anomaly | 0.285 | 0.283 | 0.317 | 0.347 |
| ml_sequential_nocache | tool | 2.697 | 2.193 | 3.058 | 3.394 |
| ml_sequential_nocache | output_scan | 18.599 | 17.993 | 55.128 | 56.804 |
| ml_parallel_nocache | total | 33.078 | 21.929 | 74.537 | 78.691 |
| ml_parallel_nocache | analysis | 17.767 | 17.14 | 20.266 | 33.477 |
| ml_parallel_nocache | model | 17.045 | 16.439 | 19.459 | 32.778 |
| ml_parallel_nocache | prompt_injection | 16.618 | 16.018 | 18.907 | 32.264 |
| ml_parallel_nocache | behavioral_anomaly | 0.427 | 0.417 | 0.519 | 0.607 |
| ml_parallel_nocache | tool | 2.317 | 2.152 | 2.966 | 3.357 |
| ml_parallel_nocache | output_scan | 18.594 | 18.064 | 55.962 | 58.175 |
| ml_parallel_cache | total | 6.449 | 3.531 | 21.879 | 35.577 |
| ml_parallel_cache | analysis | 3.374 | 1.028 | 16.99 | 22.608 |
| ml_parallel_cache | model | 2.741 | 0.408 | 16.201 | 21.952 |
| ml_parallel_cache | prompt_injection | 2.388 | 0.047 | 15.779 | 21.507 |
| ml_parallel_cache | behavioral_anomaly | 0.354 | 0.355 | 0.463 | 0.512 |
| ml_parallel_cache | tool | 2.428 | 1.928 | 2.793 | 3.123 |
| ml_parallel_cache | output_scan | 1.136 | 0.108 | 0.358 | 21.801 |
| ml_parallel_cache_warm | total | 3.029 | 3.364 | 4.356 | 4.837 |
| ml_parallel_cache_warm | analysis | 0.927 | 0.913 | 1.086 | 1.152 |
| ml_parallel_cache_warm | model | 0.358 | 0.355 | 0.442 | 0.51 |
| ml_parallel_cache_warm | prompt_injection | 0.054 | 0.047 | 0.077 | 0.185 |
| ml_parallel_cache_warm | behavioral_anomaly | 0.304 | 0.305 | 0.371 | 0.399 |
| ml_parallel_cache_warm | tool | 2.008 | 1.852 | 2.859 | 3.183 |
| ml_parallel_cache_warm | output_scan | 0.137 | 0.105 | 0.345 | 0.382 |

Per-analyzer latency (ml_parallel_cache):

| Analyzer | Mean | p95 |
|---|---|---|
| tool_risk | 0.003 | 0.003 |
| permission_scope | 0.003 | 0.004 |
| data_sensitivity | 0.059 | 0.13 |
| prompt_injection | 2.388 | 15.779 |
| behavioral_anomaly | 0.354 | 0.463 |
| external_risk | 0.007 | 0.038 |
