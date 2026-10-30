#!/bin/zsh
# Candidate I gate run (docs/evaluation-methodology.md §14). Model A baselines: reports/c_eval/{A_canon_v2,core_A_canon_v2}.
set -e
cd "$(dirname $0)/../.."
I=$PWD/app/models/experiments/I_multi; O=reports/i_eval; P=.venv/bin/python
[ -f $O/I_canon/evaluation_extended.json ] || GATEWAY_INJECTION_MODEL_DIR=$I $P training/evaluate_extended.py --skip anomaly --out $O/I_canon > $O/ext_I.log 2>&1
[ -f $O/bench_I/benchmark_evaluation.json ] || $P training/evaluate_benchmarks.py --experiments A_synthetic_baseline I_multi --out $O/bench_I > $O/bench_I.log 2>&1
GATEWAY_INJECTION_MODEL_DIR=$I $P scripts/evaluate.py --skip-injection --skip-anomaly --out $O/core_I_canon > $O/core_I.log 2>&1
GATEWAY_INJECTION_MODEL_DIR=$I $P -c "
from app.config import get_settings; from app.security.prompt_injection import PromptInjectionDetector
from tests.security.test_adversarial import PARAPHRASE
print(PromptInjectionDetector('ml', get_settings().injection_model_path, cache_size=0).score_text(PARAPHRASE)['score'])" 2>/dev/null | tail -1 > $O/paraphrase_I.txt
$P training/promotion_gate.py --a-ext reports/c_eval/A_canon_v2/evaluation_extended.json \
  --d-ext $O/I_canon/evaluation_extended.json --bench $O/bench_I/benchmark_evaluation.json \
  --core-before reports/c_eval/core_A_canon_v2/evaluation.json --core-after $O/core_I_canon/evaluation.json \
  --paraphrase-score $(cat $O/paraphrase_I.txt) --candidate ml:I_multi --out $O/gate_I.json | tee $O/gate_I.log
