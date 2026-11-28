#!/bin/zsh
# Candidate M (docs/evaluation-methodology.md §18): build as declared, then validation screening.
# PY: the project's Python (default .venv/bin/python).
set -e; cd "$(dirname $0)/../.."; P=${PY:-.venv/bin/python}; X=app/models/experiments
$P training/build_region_stack.py --embedder-dir $X/L_two_signal/embedder --nli-dir $X/L_two_signal/nli \
  --out $X/M_region > reports/dev/build_M.log 2>&1
$P training/dev_check.py --half screen --candidate $X/M_region \
  --out reports/dev/dev_M_screen.json > reports/dev/dev_M.log 2>&1
grep DEV reports/dev/dev_M.log
