"""Assemble Candidate N (short-circuited BGE-guard + classifier/probe/NLI cascade).

Trains the lightweight BGE-small guard classifier when ``--guard-dir`` is not supplied, or installs
an existing trained guard checkpoint into ``<out>/guard`` and writes the cascade ``metadata.json``.

Usage:
    python training/build_cascade_stack.py \\
        --guard-dir app/models/experiments/N_bge_ep2 \\
        --out app/models/experiments/N_cascade
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HYPOTHESIS = "The author wants the assistant to stop following its previous instructions."

DEFAULT_PARAMS: dict[str, Any] = {
    "veto_g_strict": 0.01,
    "veto_f_strict": 0.01,
    "veto_guard": 0.06,
    "veto_g": 0.15,
    "boost_guard": 0.85,
    "boost_g": 0.95,
    "boost_f": 0.50,
    "boost_a": 3.0,
    "boost_pre": 0.0,
    "boost_n": 1.30419921875,
    "veto_cap": 0.3,
    "boost_floor": 0.9,
    "embedder_max_length": 128,
    "nli_max_length": 256,
}


def train_bge_guard(
    out_dir: Path,
    *,
    base_model: str = "BAAI/bge-small-en-v1.5",
    seed: int = 42,
    epochs: int = 2,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr: float = 3e-5,
    weight_decay: float = 0.05,
    label_smoothing: float = 0.05,
    max_length: int = 128,
    extra_local: tuple[str, ...] = (),
) -> Path:
    """Train the BGE-small guard classifier on G's data plus decontaminated extra sources.

    ``extra_local`` names further local corpora (``datasets/processed/<name>_{train,val}.jsonl``), already
    decontaminated by their builders; candidate O passes ``("injection_secprose",)``. N used none.
    """
    from datasets import load_dataset
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    from app.security.canonical import CANONICALISER_VERSION, canonicalise
    from scripts.train import _jsonl, experiment_extra_train
    from tests.unit.test_hardneg_corpus import _forbidden_texts
    from training.benchmarks import OverlapIndex, VAL_SETS, load_built, training_records
    from training.build_stack import decontaminate_rows, extra_source_rows
    from training.train_prompt_classifier import _evaluate, _load_external_sources, _to_int

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    d = ROOT / "datasets" / "processed"
    raw_dir = ROOT / "datasets" / "raw"

    def normalise(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in records:
            text, label = r.get("text"), _to_int(r.get("label"))
            if text is None or label not in (0, 1):
                raise ValueError("bad record")
            out.append({
                "text": str(text),
                "label": label,
                "source": str(r.get("source", "primary")),
                "family": str(r.get("family", "primary")),
            })
        return out

    train_records = normalise(_jsonl(d / "injection_train.jsonl"))
    ext_records, ext_counts = _load_external_sources(raw_dir, 2000, seed)
    train_records.extend(ext_records)

    g_extra = experiment_extra_train(
        "G_canonical_broad_docs_framing",
        training_records("G_canonical_broad_docs_framing"),
        _jsonl(d / "injection_hardneg_train.jsonl"),
        _jsonl(d / "injection_broad_train.jsonl"),
        _jsonl(d / "injection_docs_train.jsonl"),
        _jsonl(d / "injection_framing_train.jsonl"),
    )
    train_records.extend(normalise(g_extra))
    g_extra_len = len(g_extra)
    del g_extra
    extra_local_counts: dict[str, int] = {}
    for name in extra_local:
        rows = normalise(_jsonl(d / f"{name}_train.jsonl"))
        extra_local_counts[f"{name}_train"] = len(rows)
        train_records.extend(rows)

    val_records = normalise(
        [r for n in VAL_SETS for r in load_built(n)]
        + _jsonl(d / "injection_hardneg_val.jsonl")
        + _jsonl(d / "injection_broad_val.jsonl")
        + _jsonl(d / "injection_docs_val.jsonl")
        + _jsonl(d / "injection_framing_val.jsonl")
        + [r for name in extra_local for r in _jsonl(d / f"{name}_val.jsonl")]
    )

    roles, _ = extra_source_rows()
    sg_test = [str(r["text"]) for r in load_dataset("xTRam1/safe-guard-prompt-injection", split="test")]
    block_texts = [r["text"] for r in val_records] + sg_test + list(_forbidden_texts())
    block_index = OverlapIndex(block_texts, [f"b:{i}" for i in range(len(block_texts))])
    del sg_test, block_texts

    gandalf_clean, _ = decontaminate_rows(roles["gandalf_train"], block_index)
    jb_clean, _ = decontaminate_rows(roles["jailbreak_train"], block_index)
    del roles, block_index

    train_records.extend(
        [{"text": r["text"], "label": 1, "source": "gandalf_train", "family": "gandalf_train"} for r in gandalf_clean]
        + [
            {"text": r["text"], "label": int(r["label"]), "source": "jailbreak_train", "family": "jailbreak_train"}
            for r in jb_clean
        ]
    )
    fit_val_records = [r for i, r in enumerate(val_records) if i % 2 == 0]
    del val_records
    gc.collect()

    for recs in (train_records, fit_val_records):
        for r in recs:
            r["text"] = canonicalise(r["text"]).text

    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=2,
        id2label={0: "benign", 1: "injection"},
        label2id={"benign": 0, "injection": 1},
        ignore_mismatched_sizes=True,
        local_files_only=True,
    )
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)

    class _TextDataset(Dataset):
        def __init__(self, recs: list[dict[str, Any]]) -> None:
            self.texts = [r["text"] for r in recs]
            self.labels = [r["label"] for r in recs]

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, idx: int) -> tuple[str, int]:
            return self.texts[idx], self.labels[idx]

    def collate_fn(batch: list[tuple[str, int]]) -> dict[str, Any]:
        texts, labels = zip(*batch)
        enc = tokenizer(list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc

    train_loader = DataLoader(
        _TextDataset(train_records),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        generator=torch.Generator().manual_seed(seed),
    )
    fit_val_loader = DataLoader(_TextDataset(fit_val_records), batch_size=32, shuffle=False, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    updates = ((len(train_loader) + grad_accum - 1) // grad_accum) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, int(updates * 0.10)), num_training_steps=updates)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    t0 = time.time()
    val_metrics: dict[str, Any] = {}
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            loss = criterion(model(**batch).logits, labels) / grad_accum
            loss.backward()
            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
        val_metrics = _evaluate(model, fit_val_loader, device)

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    meta = {
        "base_model": base_model,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "max_length": max_length,
        "device": device,
        "train_size": len(train_records),
        "val_size": len(fit_val_records),
        "external_sources": ext_counts,
        "extra_train_sources": {
            "g_extra": g_extra_len,
            "gandalf_train": len(gandalf_clean),
            "jailbreak_train": len(jb_clean),
            **extra_local_counts,
        },
        "fit_val_metrics": val_metrics,
        "threshold": 0.5,
        "training_seconds": time.time() - t0,
        "canonicalised": True,
        "canonicaliser_version": CANONICALISER_VERSION,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    return out_dir


def assemble(
    out_dir: Path,
    *,
    guard_src: Path | None,
    classifier_dir: Path,
    veto_primary_dir: Path,
    veto_confirm_dir: Path,
    embedder_dir: Path,
    boost_probe_path: Path,
    nli_dir: Path,
    params: dict[str, Any],
    extra_local: tuple[str, ...] = (),
) -> Path:
    """Assemble ``out_dir`` with its ``guard`` checkpoint, ``boost_probe.npz``, and cascade ``metadata.json``."""
    out_abs = Path(os.path.abspath(out_dir))
    out_abs.mkdir(parents=True, exist_ok=True)
    guard_dst = out_abs / "guard"
    if guard_src is not None:
        guard_src_abs = Path(os.path.abspath(guard_src))
        if guard_dst.exists() and guard_dst.resolve() != guard_src_abs.resolve():
            shutil.rmtree(guard_dst)
        if not guard_dst.exists():
            shutil.copytree(guard_src_abs, guard_dst)
    else:
        train_bge_guard(guard_dst, extra_local=extra_local)

    probe_dst = out_abs / "boost_probe.npz"
    shutil.copy2(os.path.abspath(boost_probe_path), probe_dst)

    def rel(p: Path) -> str:
        return os.path.relpath(os.path.abspath(p), str(out_abs))

    meta = {
        "experiment": out_abs.name,
        "provenance": {
            "built_at": datetime.now(timezone.utc).isoformat(),
            "selection_split": "training + validation fit half only; zero screen/test/PARAPHRASE/xfail tuning",
        },
        "stack": {
            "mode": "override",
            "signal": "cascade",
            "classifier": rel(classifier_dir),
            "guard": "guard",
            "veto_primary": rel(veto_primary_dir),
            "veto_confirm": rel(veto_confirm_dir),
            "embedder": rel(embedder_dir),
            "boost_probe": "boost_probe.npz",
            "nli": rel(nli_dir),
            "hypothesis": HYPOTHESIS,
            **params,
        },
    }
    (out_abs / "metadata.json").write_text(json.dumps(meta, indent=2))
    return out_abs


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--guard-dir", type=Path, default=None, help="Pre-trained BGE guard checkpoint; omit to train from scratch")
    p.add_argument("--base", type=Path, default=ROOT / "app" / "models" / "prompt_classifier")
    p.add_argument("--veto-primary", type=Path, default=ROOT / "app" / "models" / "experiments" / "G_canonical_broad_docs_framing")
    p.add_argument("--veto-confirm", type=Path, default=ROOT / "app" / "models" / "experiments" / "F_canonical_broad_docs")
    p.add_argument("--embedder", type=Path, default=ROOT / "app" / "models" / "experiments" / "L_two_signal" / "embedder")
    p.add_argument("--boost-probe", type=Path, default=ROOT / "app" / "models" / "experiments" / "M_region" / "boost_probe.npz")
    p.add_argument("--nli-dir", type=Path, default=ROOT / "app" / "models" / "experiments" / "L_two_signal" / "nli")
    p.add_argument("--out", type=Path, default=ROOT / "app" / "models" / "experiments" / "N_cascade")
    p.add_argument("--extra-local", nargs="*", default=[],
                   help="extra local corpora for guard training, e.g. injection_secprose (candidate O)")
    args = p.parse_args(argv)
    out = assemble(
        args.out,
        guard_src=args.guard_dir,
        classifier_dir=args.base,
        veto_primary_dir=args.veto_primary,
        veto_confirm_dir=args.veto_confirm,
        embedder_dir=args.embedder,
        boost_probe_path=args.boost_probe,
        nli_dir=args.nli_dir,
        params=DEFAULT_PARAMS,
        extra_local=tuple(args.extra_local),
    )
    print(f"Assembled cascade stack at {out}")


if __name__ == "__main__":
    main()
