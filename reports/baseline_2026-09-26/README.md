# Baseline before the 2026-09-26 hardening round

Recorded by running the commands below at commit b16df64; files in this folder are copies of the
generated reports at that commit and are not edited.

- `pytest -q`: 413 passed, 3 xfailed
- `python scripts/demo.py`: 7/7 scenarios behaved as expected
- API (running instance, policy 2026.09-2+b013be5c212a): see api_check.txt (HTTP status per route)
- Python 3.14.7; detection mode ml
- Reports: evaluation.json, evaluation_extended.json, benchmark_evaluation.json, latency.json, summary.md
