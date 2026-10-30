"""Build candidate I: a sentence-embedding similarity bank fused with model A's score by logistic regression.

    python training/build_stack.py --embedder sentence-transformers/all-MiniLM-L6-v2 --k 3 \\
        --out app/models/experiments/I_similarity_fusion

The bank uses training splits only; the fusion is fitted on the "fit" half of validation (training/fusion_split.py).
The "screen" half and every test file are never read.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.fusion_split import filter_half  # noqa: E402

PROCESSED = ROOT / "datasets" / "processed"
BANK_BUILT = ("synthetic_train", "deepset_train", "promptbench_train", "harmbench_indirect_train")
BANK_LOCAL = ("injection_hardneg_train", "injection_broad_train", "injection_docs_train", "injection_framing_train")
FIT_LOCAL = ("injection_val", "injection_hardneg_val", "injection_broad_val", "injection_docs_val",
             "injection_framing_val")
FIT_BUILT = ("promptbench_val", "harmbench_indirect_val")
BATCH = 32


def _log(msg: str) -> None:
    print(f"[stack] {msg}", flush=True)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _canon(text: str) -> str:
    from app.security.canonical import canonicalise

    return canonicalise(text).variants[0].text


def _check_name(name: str, suffix: str) -> None:
    if not name.endswith(suffix):
        raise ValueError(f"{name!r} is not a {suffix.lstrip('_')} set")


def load_bank_rows(processed: Path = PROCESSED, loader=None) -> tuple[list[str], list[int], dict[str, int]]:
    """Canonical texts and labels of the training splits, deduplicated by exact canonical text."""
    if loader is None:
        from training.benchmarks import load_built as loader
    texts: list[str] = []
    labels: list[int] = []
    seen: set[str] = set()
    counts: dict[str, int] = {}
    sources = [(n, loader(n)) for n in BANK_BUILT] + [(n, _jsonl(processed / f"{n}.jsonl")) for n in BANK_LOCAL]
    for name, rows in sources:
        _check_name(name, "_train")
        n = 0
        for r in rows:
            if r.get("split", "train") != "train":
                raise ValueError(f"{name}: non-train row (split={r['split']!r})")
            if r.get("label") is None:
                continue
            c = _canon(r["text"])
            if c in seen:
                continue
            seen.add(c)
            texts.append(c)
            labels.append(int(r["label"]))
            n += 1
        counts[name] = n
    return texts, labels, counts


def load_fit_rows(processed: Path = PROCESSED, loader=None) -> tuple[list[str], list[int], dict[str, int]]:
    """Canonical texts and labels of the "fit" half of validation."""
    if loader is None:
        from training.benchmarks import load_built as loader
    texts: list[str] = []
    labels: list[int] = []
    counts: dict[str, int] = {}
    sources = [(n, _jsonl(processed / f"{n}.jsonl")) for n in FIT_LOCAL] + [(n, loader(n)) for n in FIT_BUILT]
    for name, rows in sources:
        _check_name(name, "_val")
        for r in rows:
            if r.get("split", "val") not in ("val",):
                raise ValueError(f"{name}: non-validation row (split={r['split']!r})")
        kept = [r for r in filter_half(rows, "fit") if r.get("label") is not None]
        texts += [_canon(r["text"]) for r in kept]
        labels += [int(r["label"]) for r in kept]
        counts[name] = len(kept)
    return texts, labels, counts


def _embed_all(embedder, texts: list[str]) -> np.ndarray:
    parts = []
    for i in range(0, len(texts), BATCH):
        parts.append(np.asarray(embedder.embed(texts[i:i + BATCH]), dtype=np.float32))
        if (i // BATCH) % 50 == 0:
            _log(f"embedded {min(i + BATCH, len(texts))}/{len(texts)}")
    return np.concatenate(parts) if parts else np.zeros((0, 0), dtype=np.float32)


def build(out: Path, embedder_id: str, k: int, base: Path, *, embedder=None, classifier=None,
          processed: Path = PROCESSED, loader=None) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression

    from app.security.similarity import SentenceEmbedder, SimilarityBank, fusion_features

    out.mkdir(parents=True, exist_ok=True)
    emb_dir = out / "embedder"
    if embedder is None:
        from transformers import AutoModel, AutoTokenizer

        _log(f"downloading embedder {embedder_id}")
        AutoTokenizer.from_pretrained(embedder_id).save_pretrained(emb_dir)
        AutoModel.from_pretrained(embedder_id).save_pretrained(emb_dir)
        embedder = SentenceEmbedder(emb_dir)
        embedder.load()
    if classifier is None:
        from app.security.prompt_injection import MLInjectionClassifier

        classifier = MLInjectionClassifier(base)
        if not classifier.load():
            raise RuntimeError(f"base classifier unavailable: {classifier.load_error}")

    b_texts, b_labels, b_counts = load_bank_rows(processed, loader)
    _log(f"bank rows: {len(b_texts)} {b_counts}")
    bank = SimilarityBank(_embed_all(embedder, b_texts), np.asarray(b_labels, dtype=np.int8))
    bank.save(out / "bank.npz")

    f_texts, f_labels, f_counts = load_fit_rows(processed, loader)
    _log(f"fit rows: {len(f_texts)} {f_counts}")
    p_ml: list[float] = []
    for i in range(0, len(f_texts), BATCH):
        p_ml += list(classifier.predict_proba(f_texts[i:i + BATCH]))
    sims = bank.features(_embed_all(embedder, f_texts), k)
    feats = fusion_features(p_ml, sims)
    y = np.asarray(f_labels)
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(feats, y)
    weights = [float(w) for w in lr.coef_[0]]
    bias = float(lr.intercept_[0])
    acc = float((lr.predict(feats) == y).mean())
    base_acc = float(((np.asarray(p_ml) >= 0.5) == y).mean())
    _log(f"fit accuracy {acc:.4f} (model A alone {base_acc:.4f}) weights={weights} bias={bias:.4f}")

    rel = _relpath(Path(base), out)
    meta = {
        "experiment": out.name,
        "embedder_id": embedder_id,
        "bank_sources": b_counts,
        "fit_sources": f_counts,
        "note": "Bank from training splits only; fusion fitted on the fit half of validation "
                "(training/fusion_split.py). Screen half and test sets unused.",
        "stack": {"classifier": rel, "embedder": "embedder", "bank": "bank.npz", "k": k,
                  "weights": weights, "bias": bias, "embedder_max_length": 128},
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    report = {
        "bank_rows": len(b_texts), "bank_per_source": b_counts,
        "bank_per_label": {str(c): int(sum(1 for v in b_labels if v == c)) for c in (0, 1)},
        "fit_rows": len(f_texts), "fit_per_source": f_counts,
        "fit_per_label": {str(c): int(sum(1 for v in f_labels if v == c)) for c in (0, 1)},
        "fit_accuracy": round(acc, 4), "model_a_fit_accuracy": round(base_acc, 4),
        "coefficients": weights, "intercept": bias, "k": k,
    }
    (out / "fit_report.json").write_text(json.dumps(report, indent=2))
    _log(f"wrote {out}")
    return meta


def _relpath(target: Path, start: Path) -> str:
    return os.path.relpath(Path(target).resolve(), Path(start).resolve())


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--embedder", required=True, help="Hugging Face model id of the sentence embedder")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path, default=ROOT / "app" / "models" / "prompt_classifier")
    a = p.parse_args(argv)
    build(a.out, a.embedder, a.k, a.base)


if __name__ == "__main__":
    main()
