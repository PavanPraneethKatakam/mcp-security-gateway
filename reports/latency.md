# Latency benchmark

Generated 2026-09-26 16:55:10 by `python scripts/benchmark_latency.py`. 120 traces, 610 calls per configuration; single machine, CPU inference; absolute numbers vary with load.

Decisions identical across ML configurations: **True**. Inference cache: {'hits': 2721, 'misses': 133}.

| Configuration | Stage | Mean (ms) | p50 | p95 | p99 |
|---|---|---|---|---|---|
| rules_parallel | total | 4.142 | 4.457 | 5.763 | 6.398 |
| rules_parallel | analysis | 1.003 | 0.982 | 1.213 | 1.355 |
| rules_parallel | model | 0.161 | 0.153 | 0.203 | 0.343 |
| rules_parallel | prompt_injection | 0.062 | 0.051 | 0.089 | 0.238 |
| rules_parallel | behavioral_anomaly | 0.099 | 0.1 | 0.118 | 0.133 |
| rules_parallel | tool | 2.949 | 2.544 | 3.943 | 4.13 |
| rules_parallel | output_scan | 0.185 | 0.13 | 0.485 | 0.499 |
| ml_sequential_nocache | total | 40.74 | 26.68 | 91.694 | 94.121 |
| ml_sequential_nocache | analysis | 20.85 | 19.857 | 24.454 | 41.742 |
| ml_sequential_nocache | model | 19.647 | 18.669 | 22.955 | 40.562 |
| ml_sequential_nocache | prompt_injection | 19.254 | 18.278 | 22.573 | 40.178 |
| ml_sequential_nocache | behavioral_anomaly | 0.393 | 0.395 | 0.428 | 0.441 |
| ml_sequential_nocache | tool | 3.724 | 3.083 | 4.321 | 4.926 |
| ml_sequential_nocache | output_scan | 23.253 | 22.511 | 68.409 | 70.525 |
| ml_parallel_nocache | total | 40.275 | 26.635 | 91.004 | 94.22 |
| ml_parallel_nocache | analysis | 20.772 | 19.625 | 24.165 | 42.153 |
| ml_parallel_nocache | model | 19.849 | 18.753 | 23.156 | 41.25 |
| ml_parallel_nocache | prompt_injection | 19.3 | 18.176 | 22.622 | 40.699 |
| ml_parallel_nocache | behavioral_anomaly | 0.549 | 0.538 | 0.679 | 0.716 |
| ml_parallel_nocache | tool | 3.305 | 3.058 | 4.271 | 4.73 |
| ml_parallel_nocache | output_scan | 23.11 | 22.256 | 68.517 | 69.611 |
| ml_parallel_cache | total | 8.488 | 5.19 | 27.542 | 44.28 |
| ml_parallel_cache | analysis | 4.175 | 1.404 | 19.404 | 29.111 |
| ml_parallel_cache | model | 3.283 | 0.532 | 18.293 | 28.043 |
| ml_parallel_cache | prompt_injection | 2.818 | 0.069 | 17.773 | 27.531 |
| ml_parallel_cache | behavioral_anomaly | 0.465 | 0.455 | 0.583 | 0.637 |
| ml_parallel_cache | tool | 3.427 | 2.753 | 4.149 | 5.031 |
| ml_parallel_cache | output_scan | 1.448 | 0.168 | 0.562 | 26.488 |
| ml_parallel_cache_warm | total | 4.428 | 4.944 | 6.268 | 6.723 |
| ml_parallel_cache_warm | analysis | 1.348 | 1.328 | 1.581 | 1.661 |
| ml_parallel_cache_warm | model | 0.515 | 0.509 | 0.61 | 0.715 |
| ml_parallel_cache_warm | prompt_injection | 0.079 | 0.067 | 0.112 | 0.273 |
| ml_parallel_cache_warm | behavioral_anomaly | 0.436 | 0.434 | 0.502 | 0.523 |
| ml_parallel_cache_warm | tool | 2.91 | 2.618 | 4.135 | 4.414 |
| ml_parallel_cache_warm | output_scan | 0.214 | 0.161 | 0.548 | 0.563 |

Per-analyzer latency (ml_parallel_cache):

| Analyzer | Mean | p95 |
|---|---|---|
| tool_risk | 0.004 | 0.004 |
| permission_scope | 0.005 | 0.015 |
| data_sensitivity | 0.087 | 0.203 |
| prompt_injection | 2.818 | 17.773 |
| behavioral_anomaly | 0.465 | 0.583 |
| external_risk | 0.01 | 0.053 |
