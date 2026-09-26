# Latency benchmark

Generated 2026-09-25 22:45:49 by `python scripts/benchmark_latency.py`. 120 traces, 610 calls per configuration; single machine, CPU inference; absolute numbers vary with load.

Decisions identical across ML configurations: **True**. Inference cache: {'hits': 2721, 'misses': 133}.

| Configuration | Stage | Mean (ms) | p50 | p95 | p99 |
|---|---|---|---|---|---|
| rules_parallel | total | 2.81 | 3.007 | 3.857 | 4.216 |
| rules_parallel | analysis | 0.684 | 0.668 | 0.821 | 0.954 |
| rules_parallel | model | 0.109 | 0.104 | 0.145 | 0.233 |
| rules_parallel | prompt_injection | 0.042 | 0.035 | 0.061 | 0.161 |
| rules_parallel | behavioral_anomaly | 0.067 | 0.067 | 0.084 | 0.104 |
| rules_parallel | tool | 2.033 | 1.797 | 2.657 | 2.889 |
| rules_parallel | output_scan | 0.116 | 0.084 | 0.305 | 0.316 |
| ml_sequential_nocache | total | 33.882 | 22.144 | 74.434 | 80.43 |
| ml_sequential_nocache | analysis | 18.06 | 17.373 | 21.188 | 36.905 |
| ml_sequential_nocache | model | 17.19 | 16.522 | 20.156 | 36.022 |
| ml_sequential_nocache | prompt_injection | 16.9 | 16.241 | 19.822 | 35.715 |
| ml_sequential_nocache | behavioral_anomaly | 0.289 | 0.285 | 0.33 | 0.415 |
| ml_sequential_nocache | tool | 2.741 | 2.241 | 3.064 | 4.132 |
| ml_sequential_nocache | output_scan | 18.89 | 18.188 | 54.985 | 59.472 |
| ml_parallel_nocache | total | 32.917 | 21.329 | 74.008 | 77.3 |
| ml_parallel_nocache | analysis | 17.683 | 17.06 | 19.93 | 33.805 |
| ml_parallel_nocache | model | 16.964 | 16.343 | 19.093 | 32.997 |
| ml_parallel_nocache | prompt_injection | 16.54 | 15.931 | 18.739 | 32.682 |
| ml_parallel_nocache | behavioral_anomaly | 0.424 | 0.416 | 0.525 | 0.614 |
| ml_parallel_nocache | tool | 2.329 | 2.174 | 2.987 | 3.337 |
| ml_parallel_nocache | output_scan | 18.482 | 17.962 | 55.659 | 57.025 |
| ml_parallel_cache | total | 6.539 | 3.527 | 21.863 | 35.56 |
| ml_parallel_cache | analysis | 3.36 | 1.009 | 16.869 | 22.795 |
| ml_parallel_cache | model | 2.738 | 0.402 | 16.133 | 22.127 |
| ml_parallel_cache | prompt_injection | 2.387 | 0.047 | 15.717 | 21.671 |
| ml_parallel_cache | behavioral_anomaly | 0.35 | 0.35 | 0.461 | 0.518 |
| ml_parallel_cache | tool | 2.57 | 1.918 | 2.841 | 3.36 |
| ml_parallel_cache | output_scan | 1.137 | 0.109 | 0.359 | 21.502 |
| ml_parallel_cache_warm | total | 2.98 | 3.306 | 4.315 | 5.141 |
| ml_parallel_cache_warm | analysis | 0.902 | 0.892 | 1.049 | 1.128 |
| ml_parallel_cache_warm | model | 0.348 | 0.348 | 0.426 | 0.493 |
| ml_parallel_cache_warm | prompt_injection | 0.053 | 0.047 | 0.075 | 0.181 |
| ml_parallel_cache_warm | behavioral_anomaly | 0.294 | 0.298 | 0.353 | 0.384 |
| ml_parallel_cache_warm | tool | 1.985 | 1.791 | 2.845 | 3.237 |
| ml_parallel_cache_warm | output_scan | 0.136 | 0.103 | 0.344 | 0.352 |

Per-analyzer latency (ml_parallel_cache):

| Analyzer | Mean | p95 |
|---|---|---|
| tool_risk | 0.003 | 0.003 |
| permission_scope | 0.003 | 0.004 |
| data_sensitivity | 0.057 | 0.125 |
| prompt_injection | 2.387 | 15.717 |
| behavioral_anomaly | 0.35 | 0.461 |
| external_risk | 0.007 | 0.035 |
