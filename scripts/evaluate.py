"""Run the full evaluation and write reports/.

    python scripts/evaluate.py                 # everything: core + extended evaluation
    python scripts/evaluate.py --limit 20      # quick run
    python scripts/evaluate.py --core-only     # only training/evaluate_models.py (rule-only vs ML gateway)
    python scripts/evaluate.py --skip-benchmarks   # core + extended, without the PromptBench/HarmBench step

Core (training/evaluate_models.py): reports/evaluation.{json,csv,md} + figures.
Extended (training/evaluate_extended.py): reports/evaluation_extended.{json,md} + figures/ext_*.png.
Benchmarks (training/evaluate_benchmarks.py): reports/benchmark_evaluation.{json,csv,md} + figures/bench_*.png.
  Needs `python scripts/setup.py --with-benchmarks` and the experiment models; if they are missing this step
  fails with a message naming what is missing (the core and extended reports are already written).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.evaluate_models import main  # noqa: E402  (sets an isolated sandbox dir on import)

if __name__ == "__main__":
    argv = sys.argv[1:]
    core_only = "--core-only" in argv
    skip_benchmarks = "--skip-benchmarks" in argv
    argv = [a for a in argv if a not in ("--core-only", "--skip-benchmarks")]
    main(argv)
    if not core_only:
        from training.evaluate_extended import main as extended_main

        passthrough = []
        for flag in ("--out", "--limit"):
            if flag in argv:
                i = argv.index(flag)
                passthrough += [flag, argv[i + 1]]
        extended_main(passthrough)
        if not skip_benchmarks:
            from training.benchmarks import BenchmarkError
            from training.evaluate_benchmarks import main as bench_main

            try:
                bench_main(passthrough)
            except BenchmarkError as exc:
                sys.exit(f"[bench] benchmark evaluation NOT run: {exc}")
