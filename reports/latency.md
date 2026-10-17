# Latency benchmark

Generated 2026-10-17 16:28:45 by `python scripts/benchmark_latency.py`. 60 traces, 291 calls per configuration; single machine, CPU inference; absolute numbers vary with load.

Decisions identical across ML configurations: **True**. Inference cache: {'hits': 3470, 'misses': 188}.

| Configuration | Stage | Mean (ms) | p50 | p95 | p99 |
|---|---|---|---|---|---|
| rules_parallel | total | 3.097 | 3.548 | 4.248 | 4.83 |
| rules_parallel | analysis | 0.841 | 0.82 | 1.013 | 1.145 |
| rules_parallel | model | 0.134 | 0.122 | 0.175 | 0.345 |
| rules_parallel | prompt_injection | 0.071 | 0.058 | 0.107 | 0.283 |
| rules_parallel | behavioral_anomaly | 0.063 | 0.064 | 0.074 | 0.082 |
| rules_parallel | tool | 1.806 | 1.674 | 2.288 | 2.611 |
| rules_parallel | output_scan | 0.192 | 0.133 | 0.483 | 0.56 |
| ml_sequential_nocache | total | 47.664 | 21.656 | 105.432 | 136.466 |
| ml_sequential_nocache | analysis | 17.399 | 16.689 | 20.18 | 36.77 |
| ml_sequential_nocache | model | 16.37 | 15.685 | 19.006 | 35.739 |
| ml_sequential_nocache | prompt_injection | 16.075 | 15.393 | 18.704 | 35.426 |
| ml_sequential_nocache | behavioral_anomaly | 0.295 | 0.284 | 0.323 | 0.619 |
| ml_sequential_nocache | tool | 2.329 | 2.249 | 3.02 | 3.482 |
| ml_sequential_nocache | output_scan | 18.063 | 17.666 | 52.213 | 52.796 |
| ml_parallel_nocache | total | 49.688 | 22.884 | 110.989 | 146.69 |
| ml_parallel_nocache | analysis | 17.839 | 17.165 | 20.536 | 30.812 |
| ml_parallel_nocache | model | 17.02 | 16.29 | 19.687 | 30.06 |
| ml_parallel_nocache | prompt_injection | 16.59 | 15.883 | 19.263 | 29.681 |
| ml_parallel_nocache | behavioral_anomaly | 0.43 | 0.425 | 0.558 | 0.59 |
| ml_parallel_nocache | tool | 2.568 | 2.403 | 3.357 | 3.878 |
| ml_parallel_nocache | output_scan | 18.916 | 18.728 | 53.841 | 56.885 |
| ml_parallel_cache | total | 10.2 | 5.008 | 40.639 | 70.931 |
| ml_parallel_cache | analysis | 4.256 | 1.327 | 17.929 | 25.901 |
| ml_parallel_cache | model | 3.379 | 0.438 | 17.099 | 25.04 |
| ml_parallel_cache | prompt_injection | 3.019 | 0.084 | 16.614 | 24.561 |
| ml_parallel_cache | behavioral_anomaly | 0.361 | 0.346 | 0.492 | 0.58 |
| ml_parallel_cache | tool | 3.274 | 2.134 | 3.349 | 4.166 |
| ml_parallel_cache | output_scan | 2.087 | 0.224 | 18.449 | 32.809 |
| ml_parallel_cache_warm | total | 3.853 | 4.402 | 5.425 | 5.935 |
| ml_parallel_cache_warm | analysis | 1.259 | 1.236 | 1.467 | 1.566 |
| ml_parallel_cache_warm | model | 0.415 | 0.401 | 0.531 | 0.715 |
| ml_parallel_cache_warm | prompt_injection | 0.09 | 0.076 | 0.129 | 0.337 |
| ml_parallel_cache_warm | behavioral_anomaly | 0.325 | 0.316 | 0.42 | 0.466 |
| ml_parallel_cache_warm | tool | 2.085 | 1.91 | 2.911 | 3.276 |
| ml_parallel_cache_warm | output_scan | 0.239 | 0.183 | 0.586 | 0.637 |

Per-analyzer latency (ml_parallel_cache):

| Analyzer | Mean | p95 |
|---|---|---|
| tool_risk | 0.003 | 0.004 |
| permission_scope | 0.204 | 0.542 |
| data_sensitivity | 0.064 | 0.152 |
| prompt_injection | 3.019 | 16.614 |
| behavioral_anomaly | 0.361 | 0.492 |
| external_risk | 0.007 | 0.038 |
