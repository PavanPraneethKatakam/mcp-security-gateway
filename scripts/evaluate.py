"""Run the full evaluation (rule-only vs ML-enhanced) and write reports/evaluation.{json,csv,md} + figures.

    python scripts/evaluate.py            # full run
    python scripts/evaluate.py --limit 20 # quick run
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.evaluate_models import main  # noqa: E402  (sets an isolated sandbox dir on import)

if __name__ == "__main__":
    main()
