#!/bin/bash
cd /Users/praneethkatakam/Projects/mcp-security-gateway
X=app/models/experiments; G=G_canonical_broad_docs_framing; L=reports/dev/queue.log
dev() { echo "== $1 $(date +%H:%M)" >> $L; .venv/bin/python training/dev_check.py --candidate "${@:2}" --out reports/dev/dev_$1.json 2>/dev/null | grep "^DEV" >> $L; }
tr() { echo "-- train $1 $(date +%H:%M)" >> $L; "${@:2}" > reports/dev/train_$1.log 2>&1 || echo "TRAIN FAILED $1" >> $L; grep "val {" reports/dev/train_$1.log | tail -1 | cut -c1-200 >> $L; }
T=".venv/bin/python scripts/train.py --experiment $G --no-download"
echo "-- queue3 $(date +%H:%M): dev check now also requires hardneg_val (paraphrase) recall >= A" >> $L
dev G_recheck $X/$G
for s in 7 123; do tr seed$s $T --seed $s --variant seed$s; dev seed$s $X/${G}__seed$s; done
tr deberta env GATEWAY_INJECTION_BASE_MODEL=microsoft/deberta-v3-small $T --lr 3e-5 --batch-size 8 --variant deberta
dev deberta $X/${G}__deberta
echo "QUEUE DONE $(date +%H:%M)" >> $L
