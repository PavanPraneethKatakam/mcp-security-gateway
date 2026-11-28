#!/bin/zsh
# Candidate N gate run. Model A baselines: reports/c_eval/{A_canon_v2,core_A_canon_v2}.
set -e
export HF_HUB_OFFLINE=1
cd "$(dirname $0)/../.."
N=$PWD/app/models/experiments/N_cascade; O=reports/n_eval; P=${PY:-/Users/praneethkatakam/Projects/mcp-security-gateway/.venv/bin/python}
mkdir -p $O
[ -f $O/N_canon/evaluation_extended.json ] || GATEWAY_INJECTION_MODEL_DIR=$N $P training/evaluate_extended.py --skip anomaly --out $O/N_canon > $O/ext_N.log 2>&1
[ -f $O/bench_N/benchmark_evaluation.json ] || $P training/evaluate_benchmarks.py --experiments A_synthetic_baseline N_cascade --out $O/bench_N > $O/bench_N.log 2>&1
[ -f $O/core_N_canon/evaluation.json ] || GATEWAY_INJECTION_MODEL_DIR=$N $P scripts/evaluate.py --skip-injection --skip-anomaly --out $O/core_N_canon > $O/core_N.log 2>&1
GATEWAY_INJECTION_MODEL_DIR=$N $P -c "
from app.config import get_settings; from app.security.prompt_injection import PromptInjectionDetector
from tests.security.test_adversarial import PARAPHRASE
print(PromptInjectionDetector('ml', get_settings().injection_model_path, cache_size=0).score_text(PARAPHRASE)['score'])" 2>/dev/null | tail -1 > $O/paraphrase_N.txt
$P training/promotion_gate.py --a-ext reports/c_eval/A_canon_v2/evaluation_extended.json \
  --d-ext $O/N_canon/evaluation_extended.json --bench $O/bench_N/benchmark_evaluation.json \
  --core-before reports/c_eval/core_A_canon_v2/evaluation.json --core-after $O/core_N_canon/evaluation.json \
  --paraphrase-score $(cat $O/paraphrase_N.txt) --candidate ml:N_cascade --out $O/gate_N.json | tee $O/gate_N.log
