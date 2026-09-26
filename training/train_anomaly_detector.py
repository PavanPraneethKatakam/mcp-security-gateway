from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_policy  # noqa: E402
from app.security.anomaly_detector import train_anomaly_model  # noqa: E402


def train(
    train_path: Path,
    output_path: Path,
    window: int,
    seed: int,
    n_estimators: int,
) -> dict:
    """Train an anomaly detector from a normal JSONL dataset.

    Args:
        train_path: Path to JSONL file with dataset records.
        output_path: Path where the joblib model will be saved.
        window: Behavioral look-back window size.
        seed: Random seed for IsolationForest.
        n_estimators: Number of trees for IsolationForest.

    Returns:
        Training metadata dictionary.
    """
    if not train_path.exists():
        raise SystemExit("Run scripts/generate_data.py first")

    records = []
    with train_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            # Keep only normal records (label == 0)
            if rec.get("label") == 0:
                records.append(rec)

    policy = get_policy()
    metadata = train_anomaly_model(
        sequences=records,
        policy=policy,
        output_path=output_path,
        window=window,
        seed=seed,
        n_estimators=n_estimators,
    )

    metadata_path = output_path.with_suffix(".metadata.json")
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"Trained anomaly model with {metadata['n_sequences']} sequences "
        f"and {metadata['n_windows']} windows in {metadata['training_seconds']:.2f}s; "
        f"saved to {output_path}"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the behavioral anomaly model.")
    parser.add_argument(
        "--train",
        default=ROOT / "datasets" / "processed" / "normal_train.jsonl",
        type=Path,
        help="Path to normal JSONL training file",
    )
    parser.add_argument(
        "--output",
        default=ROOT / "app" / "models" / "anomaly_model" / "isolation_forest.joblib",
        type=Path,
        help="Output path for the trained joblib model",
    )
    parser.add_argument("--window", type=int, default=10, help="Behavioral window size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=200,
        help="Number of trees for IsolationForest",
    )
    args = parser.parse_args()

    train(
        train_path=args.train,
        output_path=args.output,
        window=args.window,
        seed=args.seed,
        n_estimators=args.n_estimators,
    )


if __name__ == "__main__":
    main()
