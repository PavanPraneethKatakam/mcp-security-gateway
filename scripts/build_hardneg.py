from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.injection_hardneg import PROCESSED, build  # noqa: E402

if __name__ == "__main__":
    for split, rows in build(42).items():
        path = PROCESSED / f"injection_hardneg_{split}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{path.name}: {len(rows)} rows, labels {sorted({r['label'] for r in rows})}")
