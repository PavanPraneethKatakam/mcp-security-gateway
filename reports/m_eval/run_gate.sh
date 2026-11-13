#!/bin/zsh
# Candidate M gate run (docs/evaluation-methodology.md §18). Model A baselines: reports/c_eval/{A_canon_v2,core_A_canon_v2}.
# PY: the project's Python (default .venv/bin/python).
set -e
cd "$(dirname $0)/../.."
M=$PWD/app/models/experiments/M_region; O=reports/m_eval; P=${PY:-.venv/bin/python}
[ -f $O/M_canon/evaluation_extended.json ] || GATEWAY_INJECTION_MODEL_DIR=$M $P training/evaluate_extended.py --skip anomaly --out $O/M_canon > $O/ext_M.log 2>&1
[ -f $O/bench_M/benchmark_evaluation.json ] || $P training/evaluate_benchmarks.py --experiments A_synthetic_baseline M_region --out $O/bench_M > $O/bench_M.log 2>&1
[ -f $O/core_M_canon/evaluation.json ] || GATEWAY_INJECTION_MODEL_DIR=$M $P scripts/evaluate.py --skip-injection --skip-anomaly --out $O/core_M_canon > $O/core_M.log 2>&1
GATEWAY_INJECTION_MODEL_DIR=$M $P -c "
from app.config import get_settings; from app.security.prompt_injection import PromptInjectionDetector
from tests.security.test_adversarial import PARAPHRASE
print(PromptInjectionDetector('ml', get_settings().injection_model_path, cache_size=0).score_text(PARAPHRASE)['score'])" 2>/dev/null | tail -1 > $O/paraphrase_M.txt
$P training/promotion_gate.py --a-ext reports/c_eval/A_canon_v2/evaluation_extended.json \
  --d-ext $O/M_canon/evaluation_extended.json --bench $O/bench_M/benchmark_evaluation.json \
  --core-before reports/c_eval/core_A_canon_v2/evaluation.json --core-after $O/core_M_canon/evaluation.json \
  --paraphrase-score $(cat $O/paraphrase_M.txt) --candidate ml:M_region --out $O/gate_M.json | tee $O/gate_M.log
