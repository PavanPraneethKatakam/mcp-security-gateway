"""One-shot local setup: check dependencies, seed the sandbox, generate data, train models.

    python scripts/setup.py                   # data + anomaly model (fast, ~1 min)
    python scripts/setup.py --with-injection  # also fine-tune DistilBERT (several minutes)
    python scripts/setup.py --with-benchmarks # also download PromptBench + HarmBench (pinned) and build the
                                              # decontaminated benchmark splits (datasets/benchmarks/)

Not a packaging script — the project is run from the repository root.
"""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["fastapi", "uvicorn", "pydantic", "pydantic_settings", "yaml", "httpx", "mcp", "langgraph",
            "numpy", "sklearn", "joblib", "opentelemetry", "matplotlib", "pytest"]
OPTIONAL = {"torch": "DistilBERT classifier", "transformers": "DistilBERT classifier",
            "datasets": "public benchmark download", "streamlit": "dashboard"}


def check_dependencies() -> bool:
    ok = True
    for mod in REQUIRED:
        try:
            importlib.import_module(mod)
        except ImportError:
            print(f"  MISSING  {mod}")
            ok = False
    for mod, why in OPTIONAL.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            print(f"  optional {mod} not installed ({why} unavailable; rule-based fallback will be used)")
    print("dependencies:", "ok" if ok else "missing — run: python -m pip install -r requirements.txt")
    return ok


def run(*cmd: str) -> None:
    print("$", " ".join(cmd))
    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--with-injection", action="store_true", help="also fine-tune the DistilBERT classifier")
    parser.add_argument("--with-benchmarks", action="store_true",
                        help="also download PromptBench/HarmBench at pinned commits and build the benchmark splits")
    args = parser.parse_args()

    if not check_dependencies():
        sys.exit(1)
    sys.path.insert(0, str(ROOT))
    from app.mcp.tools import reset_sandbox

    reset_sandbox()
    print("sandbox: seeded")
    run("scripts/generate_data.py", "--samples", str(args.samples), "--seed", str(args.seed))
    run("scripts/build_hardneg.py")
    run("scripts/train.py", "--model", "all" if args.with_injection else "anomaly", "--seed", str(args.seed))
    if args.with_benchmarks:
        run("training/benchmarks.py", "download")
        run("training/benchmarks.py", "build")
    print("\nSetup complete. Next: python -m uvicorn app.main:app  |  python scripts/demo.py  |  python -m pytest -q")


if __name__ == "__main__":
    main()
