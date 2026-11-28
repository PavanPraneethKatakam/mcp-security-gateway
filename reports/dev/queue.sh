#!/bin/bash
# Overnight queue: validation-only screening of training variants (no test data).
cd /Users/praneethkatakam/Projects/mcp-security-gateway
X=app/models/experiments; G=G_canonical_broad_docs_framing; L=reports/dev/queue.log
dev() { echo "== $1 $(date +%H:%M)" >> $L; .venv/bin/python training/dev_check.py --candidate "${@:2}" --out reports/dev/dev_$1.json 2>/dev/null | grep "^DEV" >> $L; }
tr() { echo "-- train $1 $(date +%H:%M)" >> $L; "${@:2}" > reports/dev/train_$1.log 2>&1 || echo "TRAIN FAILED $1" >> $L; grep "val {" reports/dev/train_$1.log | tail -1 | cut -c1-200 >> $L; }
while pgrep -f "experiment $G" >/dev/null; do sleep 30; done
dev G $X/$G
dev ens_A_F app/models/prompt_classifier $X/F_canonical_broad_docs
dev ens_A_G app/models/prompt_classifier $X/$G
tr len256 .venv/bin/python scripts/train.py --experiment $G --no-download --max-length 256 --variant len256
dev len256 $X/${G}__len256
tr lr2e5_e3 .venv/bin/python scripts/train.py --experiment $G --no-download --lr 2e-5 --epochs 3 --variant lr2e5_e3
dev lr2e5_e3 $X/${G}__lr2e5_e3
tr deberta env GATEWAY_INJECTION_BASE_MODEL=microsoft/deberta-v3-small .venv/bin/python scripts/train.py --experiment $G --no-download --lr 3e-5 --variant deberta
dev deberta $X/${G}__deberta
echo "QUEUE DONE $(date +%H:%M)" >> $L
