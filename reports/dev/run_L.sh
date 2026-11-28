#!/bin/zsh
# Candidate L (docs/evaluation-methodology.md §17): build as declared, then validation screening.
set -e; cd "$(dirname $0)/../.."
.venv/bin/python training/build_stack.py --embedder sentence-transformers/all-mpnet-base-v2 --mode override \
  --signal probe+nli --probe-c 3.0 --zone-gap 0.5 --veto-cap 0.3 --boost-floor 0.9 --deepset-split --extra-sources \
  --out app/models/experiments/L_two_signal > reports/dev/build_L.log 2>&1
.venv/bin/python training/dev_check.py --half screen --candidate app/models/experiments/L_two_signal \
  --out reports/dev/dev_L_screen.json > reports/dev/dev_L.log 2>&1
grep DEV reports/dev/dev_L.log
