"""Reproduce the project end to end from a fresh clone (run after ``python -m pip install -r requirements.txt``).

    python scripts/reproduce.py            # models -> data -> 7 attack scenarios -> tests -> evaluation
    python scripts/reproduce.py --quick    # skip the evaluation (about 2 minutes in total)
    python scripts/reproduce.py --train    # train both models from scratch instead of downloading them

Steps:
  1. models     download the trained models from the GitHub release (SHA-256 checked), or train them (--train)
  2. data       regenerate the synthetic corpora and hard negatives (seed 42, deterministic)
  3. scenarios  run the seven attack scenarios through the real gateway (expect 7/7)
  4. tests      python -m pytest -q
  5. evaluate   core + extended evaluation -> reports/evaluation*.md (the benchmark part needs experiment
                models B and C, see README section 9, so it is skipped here)

Stops at the first failing step.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def step(name: str, *cmd: str) -> None:
    print(f"\n=== {name}: {' '.join(cmd)}", flush=True)
    start = time.monotonic()
    result = subprocess.run([sys.executable, *cmd], cwd=ROOT)
    took = time.monotonic() - start
    if result.returncode != 0:
        sys.exit(f"\n=== {name} FAILED (exit {result.returncode}) after {took:.0f}s")
    print(f"=== {name} ok ({took:.0f}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="skip the evaluation")
    parser.add_argument("--train", action="store_true", help="train the models instead of downloading them")
    args = parser.parse_args()

    if not args.train:
        step("models", "scripts/download_models.py")
    step("data", "scripts/generate_data.py", "--samples", "10000", "--seed", "42")
    step("data", "scripts/build_hardneg.py")
    if args.train:
        step("models", "scripts/train.py", "--model", "all", "--seed", "42")
    step("scenarios", "scripts/demo.py")
    step("tests", "-m", "pytest", "-q")
    if not args.quick:
        step("evaluate", "scripts/evaluate.py", "--skip-benchmarks")
        print("\nReports: reports/evaluation.md, reports/evaluation_extended.md, reports/figures/")
    print("\nAll steps passed. Start the gateway with: python -m uvicorn app.main:app   then open http://127.0.0.1:8000/")


if __name__ == "__main__":
    main()
