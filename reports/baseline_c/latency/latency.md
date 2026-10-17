# Latency benchmark

Generated 2026-10-17 15:37:13 by `python scripts/benchmark_latency.py`. 60 traces, 291 calls per configuration; single machine, CPU inference; absolute numbers vary with load.

Decisions identical across ML configurations: **True**. Inference cache: {'hits': 3435, 'misses': 177}.

| Configuration | Stage | Mean (ms) | p50 | p95 | p99 |
|---|---|---|---|---|---|
| rules_parallel | total | 4.455 | 5.107 | 6.001 | 6.954 |
| rules_parallel | analysis | 1.196 | 1.173 | 1.42 | 1.509 |
| rules_parallel | model | 0.157 | 0.15 | 0.208 | 0.302 |
| rules_parallel | prompt_injection | 0.059 | 0.049 | 0.09 | 0.199 |
| rules_parallel | behavioral_anomaly | 0.099 | 0.099 | 0.118 | 0.132 |
| rules_parallel | tool | 2.746 | 2.541 | 3.533 | 3.942 |
| rules_parallel | output_scan | 0.175 | 0.13 | 0.484 | 0.488 |
| ml_sequential_nocache | total | 84.529 | 47.06 | 235.807 | 395.049 |
| ml_sequential_nocache | analysis | 28.703 | 22.473 | 51.211 | 93.275 |
| ml_sequential_nocache | model | 26.671 | 20.907 | 47.369 | 88.916 |
| ml_sequential_nocache | prompt_injection | 26.136 | 20.507 | 46.831 | 88.092 |
| ml_sequential_nocache | behavioral_anomaly | 0.535 | 0.431 | 0.979 | 1.37 |
| ml_sequential_nocache | tool | 4.415 | 3.807 | 7.998 | 13.934 |
| ml_sequential_nocache | output_scan | 32.805 | 26.855 | 100.476 | 173.322 |
| ml_parallel_nocache | total | 75.932 | 39.354 | 191.709 | 295.93 |
| ml_parallel_nocache | analysis | 25.281 | 23.692 | 38.061 | 59.749 |
| ml_parallel_nocache | model | 23.918 | 22.058 | 35.92 | 57.866 |
| ml_parallel_nocache | prompt_injection | 23.193 | 21.501 | 34.937 | 57.059 |
| ml_parallel_nocache | behavioral_anomaly | 0.725 | 0.656 | 1.107 | 1.51 |
| ml_parallel_nocache | tool | 4.166 | 3.856 | 6.927 | 9.312 |
| ml_parallel_nocache | output_scan | 28.909 | 26.519 | 73.493 | 116.1 |
| ml_parallel_cache | total | 13.865 | 7.018 | 53.688 | 90.141 |
| ml_parallel_cache | analysis | 5.634 | 1.862 | 23.15 | 34.702 |
| ml_parallel_cache | model | 4.388 | 0.631 | 21.826 | 33.428 |
| ml_parallel_cache | prompt_injection | 3.825 | 0.081 | 21.277 | 32.92 |
| ml_parallel_cache | behavioral_anomaly | 0.563 | 0.534 | 0.709 | 1.401 |
| ml_parallel_cache | tool | 5.179 | 3.192 | 4.811 | 15.115 |
| ml_parallel_cache | output_scan | 2.331 | 0.218 | 22.807 | 36.43 |
| ml_parallel_cache_warm | total | 5.933 | 6.386 | 9.358 | 11.495 |
| ml_parallel_cache_warm | analysis | 1.827 | 1.738 | 2.542 | 3.231 |
| ml_parallel_cache_warm | model | 0.621 | 0.594 | 0.848 | 1.13 |
| ml_parallel_cache_warm | prompt_injection | 0.088 | 0.076 | 0.139 | 0.309 |
| ml_parallel_cache_warm | behavioral_anomaly | 0.532 | 0.513 | 0.709 | 0.944 |
| ml_parallel_cache_warm | tool | 3.459 | 3.15 | 4.938 | 7.045 |
| ml_parallel_cache_warm | output_scan | 0.23 | 0.171 | 0.568 | 0.731 |

Per-analyzer latency (ml_parallel_cache):

| Analyzer | Mean | p95 |
|---|---|---|
| tool_risk | 0.005 | 0.007 |
| permission_scope | 0.312 | 0.764 |
| data_sensitivity | 0.096 | 0.206 |
| prompt_injection | 3.825 | 21.277 |
| behavioral_anomaly | 0.563 | 0.709 |
| external_risk | 0.013 | 0.057 |
