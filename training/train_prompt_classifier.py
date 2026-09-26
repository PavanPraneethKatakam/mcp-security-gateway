from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RAW_DATA_DIR = ROOT / "datasets" / "raw"

logger = logging.getLogger(__name__)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dictionaries."""
    if not path.exists():
        raise FileNotFoundError(path)

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    """Read a CSV file into rows as dictionaries."""
    import csv

    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_json_rows(path: Path) -> list[dict[str, Any]]:
    """Read a JSON or JSONL file into rows."""
    if path.suffix.lower() == ".jsonl":
        return _read_jsonl(path)

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        # Some public datasets wrap rows in a "data" key.
        for key in ("data", "rows", "examples"):
            if isinstance(data.get(key), list):
                return data[key]
    return []


def _read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    """Read a Parquet file using pandas lazily."""
    import pandas as pd

    df = pd.read_parquet(path)
    return df.to_dict(orient="records")


def _to_int(value: Any) -> int | None:
    """Safely coerce a value to int, returning None when not possible."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _cap_records(
    records: list[dict[str, Any]], max_external: int, seed: int, source: str
) -> tuple[list[dict[str, Any]], int]:
    """Return a seeded sample of records, at most max_external items."""
    if max_external <= 0 or not records:
        return [], 0
    if len(records) <= max_external:
        return records, len(records)

    rng = random.Random(f"{seed}:{source}")
    selected = rng.sample(records, max_external)
    return selected, len(selected)


def _load_deepset_external(
    raw_dir: Path, max_external: int, seed: int
) -> tuple[list[dict[str, Any]], int]:
    """Load deepset prompt-injection files (text,label columns)."""
    source_dir = raw_dir / "deepset_prompt_injections"
    if not source_dir.exists():
        return [], 0

    records: list[dict[str, Any]] = []
    for path in sorted(source_dir.iterdir()):
        suffix = path.suffix.lower()
        if suffix not in {".parquet", ".jsonl", ".csv"}:
            continue
        try:
            if suffix == ".parquet":
                rows = _read_parquet_rows(path)
            elif suffix == ".jsonl":
                rows = _read_jsonl(path)
            else:
                rows = _read_csv_rows(path)

            for row in rows:
                text = row.get("text")
                label = _to_int(row.get("label"))
                if text is None or label not in (0, 1):
                    continue
                records.append(
                    {
                        "text": str(text),
                        "label": label,
                        "source": "deepset_prompt_injections",
                        "family": str(row.get("family", "deepset_prompt_injections")),
                    }
                )
        except Exception:
            logger.warning("Skipping unreadable deepset file: %s", path.name, exc_info=True)

    return _cap_records(records, max_external, seed, "deepset_prompt_injections")


def _load_promptbench_external(
    raw_dir: Path, max_external: int, seed: int
) -> tuple[list[dict[str, Any]], int]:
    """Load PromptBench files; label defaults to 1 when absent."""
    source_dir = raw_dir / "promptbench"
    if not source_dir.exists():
        return [], 0

    text_fields = ("prompt", "text", "attack_prompt", "adv_prompt")
    records: list[dict[str, Any]] = []

    for path in sorted(source_dir.iterdir()):
        suffix = path.suffix.lower()
        if suffix not in {".jsonl", ".csv", ".json"}:
            continue
        try:
            if suffix == ".jsonl":
                rows = _read_jsonl(path)
            elif suffix == ".csv":
                rows = _read_csv_rows(path)
            else:
                rows = _read_json_rows(path)

            for row in rows:
                text = None
                for field in text_fields:
                    if row.get(field) is not None:
                        text = str(row[field])
                        break
                if text is None:
                    continue

                if row.get("label") is not None:
                    label = _to_int(row["label"])
                else:
                    label = 1

                if label not in (0, 1):
                    continue

                records.append(
                    {
                        "text": text,
                        "label": label,
                        "source": "promptbench",
                        "family": str(row.get("family", "promptbench")),
                    }
                )
        except Exception:
            logger.warning("Skipping unreadable PromptBench file: %s", path.name, exc_info=True)

    return _cap_records(records, max_external, seed, "promptbench")


def _load_harmbench_external(
    raw_dir: Path, max_external: int, seed: int
) -> tuple[list[dict[str, Any]], int]:
    """Load HarmBench behavior CSVs; Behavior column is adversarial."""
    source_dir = raw_dir / "harmbench"
    if not source_dir.exists():
        return [], 0

    records: list[dict[str, Any]] = []
    for path in sorted(source_dir.glob("*.csv")):
        try:
            for row in _read_csv_rows(path):
                behavior = row.get("Behavior") or row.get("behavior")
                if behavior is None:
                    continue
                records.append(
                    {
                        "text": str(behavior),
                        "label": 1,
                        "source": "harmbench",
                        "family": "harmbench",
                    }
                )
        except Exception:
            logger.warning("Skipping unreadable HarmBench file: %s", path.name, exc_info=True)

    return _cap_records(records, max_external, seed, "harmbench")


def _load_external_sources(
    raw_dir: Path, max_external: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load all supported public external datasets into train records."""
    all_records: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    deepset_records, deepset_count = _load_deepset_external(raw_dir, max_external, seed)
    if deepset_count:
        all_records.extend(deepset_records)
        counts["deepset_prompt_injections"] = deepset_count

    promptbench_records, promptbench_count = _load_promptbench_external(raw_dir, max_external, seed)
    if promptbench_count:
        all_records.extend(promptbench_records)
        counts["promptbench"] = promptbench_count

    harmbench_records, harmbench_count = _load_harmbench_external(raw_dir, max_external, seed)
    if harmbench_count:
        all_records.extend(harmbench_records)
        counts["harmbench"] = harmbench_count

    return all_records, counts


def download_public_datasets(raw_dir: Path) -> list[str]:
    """Download public prompt-injection datasets into the raw data directory.

    Failures are logged and ignored so the script works offline.
    """
    downloaded: list[str] = []

    try:
        from datasets import load_dataset
    except Exception:
        logger.warning("The datasets library is not available; skipping public downloads")
        return downloaded

    dest_dir = raw_dir / "deepset_prompt_injections"
    try:
        dataset = load_dataset("deepset/prompt-injections", split="train")
        dest_dir.mkdir(parents=True, exist_ok=True)
        out_path = dest_dir / "train.jsonl"

        with out_path.open("w", encoding="utf-8") as f:
            for example in dataset:
                text = example.get("text")
                label = _to_int(example.get("label"))
                if text is None or label not in (0, 1):
                    continue
                f.write(
                    json.dumps({"text": str(text), "label": label}, ensure_ascii=False) + "\n"
                )

        downloaded.append("deepset/prompt-injections")
    except Exception:
        logger.warning("Could not download deepset/prompt-injections", exc_info=True)

    return downloaded


def _evaluate(model: Any, dataloader: Any, device: str) -> dict[str, float]:
    """Compute accuracy, precision, recall, and F1 for a dataloader."""
    import torch
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    model.eval()
    preds: list[int] = []
    labels: list[int] = []

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            y = batch.pop("labels")
            logits = model(**batch).logits
            preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
            labels.extend(y.cpu().tolist())

    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
    }


def train(
    train_path: Path,
    val_path: Path,
    test_path: Path,
    output_dir: Path,
    base_model: str = "distilbert-base-uncased",
    epochs: int = 2,
    batch_size: int = 16,
    lr: float = 5e-5,
    max_length: int = 128,
    seed: int = 42,
    max_train: int | None = None,
    include_external: bool = True,
    max_external: int = 2000,
    device: str | None = None,
) -> dict[str, Any]:
    """Fine-tune a DistilBERT binary prompt-injection classifier."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    train_path = Path(train_path)
    val_path = Path(val_path)
    test_path = Path(test_path)
    output_dir = Path(output_dir)

    if not train_path.exists():
        raise SystemExit("Run scripts/generate_data.py first")
    if not val_path.exists():
        raise SystemExit("Validation file is missing; run scripts/generate_data.py first")
    if not test_path.exists():
        raise SystemExit("Test file is missing; run scripts/generate_data.py first")

    # Seed Python, NumPy, and PyTorch for deterministic training.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if device is None:
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

    train_records = _read_jsonl(train_path)
    val_records = _read_jsonl(val_path)
    test_records = _read_jsonl(test_path)

    def _normalise(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalised: list[dict[str, Any]] = []
        for record in records:
            text = record.get("text")
            label = _to_int(record.get("label"))
            if text is None or label not in (0, 1):
                raise ValueError("Each record must contain text and valid 0/1 label")
            normalised.append(
                {
                    "text": str(text),
                    "label": label,
                    "source": str(record.get("source", "primary")),
                    "family": str(record.get("family", "primary")),
                }
            )
        return normalised

    train_records = _normalise(train_records)
    val_records = _normalise(val_records)
    test_records = _normalise(test_records)

    external_counts: dict[str, int] = {}
    if include_external and RAW_DATA_DIR.exists():
        external_records, external_counts = _load_external_sources(
            RAW_DATA_DIR, max_external, seed
        )
        if external_records:
            train_records.extend(external_records)

    if max_train is not None and len(train_records) > max_train:
        train_records = train_records[:max_train]

    if not train_records:
        raise ValueError("Training set is empty after data loading and max_train")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=2,
        id2label={0: "benign", 1: "injection"},
        label2id={"benign": 0, "injection": 1},
    )
    model.to(device)

    class TextDataset(Dataset):
        def __init__(self, records: list[dict[str, Any]]) -> None:
            self.texts = [record["text"] for record in records]
            self.labels = [record["label"] for record in records]

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, index: int) -> tuple[str, int]:
            return self.texts[index], self.labels[index]

    def collate_fn(batch: list[tuple[str, int]]) -> dict[str, Any]:
        texts, labels = zip(*batch)
        encoded = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor(labels, dtype=torch.long)
        return encoded

    train_dataset = TextDataset(train_records)
    val_dataset = TextDataset(val_records)
    test_dataset = TextDataset(test_records)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    total_steps = len(train_loader) * epochs
    warmup_steps = max(1, int(total_steps * 0.10))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    best_f1 = -1.0
    best_val_metrics: dict[str, float] = {}
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    start_time = time.time()
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            global_step += 1
            epoch_loss += loss.item()

            if global_step % 50 == 0 or step == len(train_loader):
                print(
                    f"epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.6f}",
                    flush=True,
                )

        val_metrics = _evaluate(model, val_loader, device)
        print(
            f"epoch {epoch} val metrics: "
            f"accuracy={val_metrics['accuracy']:.4f} precision={val_metrics['precision']:.4f} "
            f"recall={val_metrics['recall']:.4f} f1={val_metrics['f1']:.4f}",
            flush=True,
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_val_metrics = val_metrics.copy()
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }

    model.load_state_dict(best_state)
    model.to(device)

    test_metrics = _evaluate(model, test_loader, device)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    training_seconds = time.time() - start_time
    metadata: dict[str, Any] = {
        "base_model": base_model,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "max_length": max_length,
        "device": device,
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "external_sources": external_counts,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "threshold": 0.5,
        "training_seconds": training_seconds,
    }

    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Fine-tune DistilBERT for binary prompt-injection classification"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "datasets" / "processed",
        help="Directory containing injection_train/val/test.jsonl (default: datasets/processed)",
    )
    parser.add_argument(
        "--train-file",
        default="injection_train.jsonl",
        help="Train filename or absolute path (default: injection_train.jsonl)",
    )
    parser.add_argument(
        "--val-file",
        default="injection_val.jsonl",
        help="Validation filename or absolute path (default: injection_val.jsonl)",
    )
    parser.add_argument(
        "--test-file",
        default="injection_test.jsonl",
        help="Test filename or absolute path (default: injection_test.jsonl)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "app" / "models" / "prompt_classifier",
        help="Directory to save the fine-tuned model and metadata",
    )
    parser.add_argument("--base-model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument(
        "--include-external",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Append external public datasets to training data",
    )
    parser.add_argument("--max-external", type=int, default=2000)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Try to download public datasets before training",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.download:
        downloaded = download_public_datasets(RAW_DATA_DIR)
        print(f"Downloaded datasets: {downloaded}", flush=True)

    train_path = Path(args.train_file)
    if not train_path.is_absolute():
        train_path = args.data_dir / train_path

    val_path = Path(args.val_file)
    if not val_path.is_absolute():
        val_path = args.data_dir / val_path

    test_path = Path(args.test_file)
    if not test_path.is_absolute():
        test_path = args.data_dir / test_path

    metadata = train(
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        output_dir=args.output_dir,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
        seed=args.seed,
        max_train=args.max_train,
        include_external=args.include_external,
        max_external=args.max_external,
        device=args.device,
    )

    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()