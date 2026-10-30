"""Build candidate I: a sentence-embedding similarity bank fused with model A's score by logistic regression.

    python training/build_stack.py --embedder sentence-transformers/all-MiniLM-L6-v2 --k 3 \\
        --out app/models/experiments/I_similarity_fusion

The bank uses training splits only; the fusion is fitted on the "fit" half of validation (training/fusion_split.py).
The "screen" half and every test file are never read.

Options for candidate J (all off by default, which reproduces candidate I):
    --deepset-split      deepset has no validation split, so its training rows are cut in thirds by text hash
                         (fusion_split.third): "bank" rows join the bank, "fit" rows join the fusion fit
                         (source deepset_train_fit), "screen" rows are used by neither.
    --class-weight balanced
                         weight the fusion fit by class frequency.
    --calibrate-recall   after fitting, raise the fusion bias just enough that on every fit source the fused recall
                         is at least model A's (calibrate_bias).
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

from training.fusion_split import filter_half, filter_third  # noqa: E402

PROCESSED = ROOT / "datasets" / "processed"
BANK_BUILT = ("synthetic_train", "deepset_train", "promptbench_train", "harmbench_indirect_train")
BANK_LOCAL = ("injection_hardneg_train", "injection_broad_train", "injection_docs_train", "injection_framing_train")
FIT_LOCAL = ("injection_val", "injection_hardneg_val", "injection_broad_val", "injection_docs_val",
             "injection_framing_val")
FIT_BUILT = ("promptbench_val", "harmbench_indirect_val")
DEEPSET_TRAIN = "deepset_train"
DEEPSET_FIT = "deepset_train_fit"
RECALL_MARGIN = 1e-6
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


def load_bank_rows(processed: Path = PROCESSED, loader=None,
                   deepset_split: bool = False) -> tuple[list[str], list[int], dict[str, int]]:
    """Canonical texts and labels of the training splits, deduplicated by exact canonical text.

    With ``deepset_split`` only the "bank" third of deepset_train (by raw text) is kept."""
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
        if deepset_split and name == DEEPSET_TRAIN:
            rows = filter_third(rows, "bank")
        for r in rows:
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


def load_fit_rows(processed: Path = PROCESSED, loader=None,
                  deepset_split: bool = False) -> tuple[list[str], list[int], dict[str, int]]:
    """Canonical texts and labels of the "fit" half of validation.

    With ``deepset_split`` the "fit" third of deepset_train is appended last, as source deepset_train_fit."""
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
    if deepset_split:
        rows = loader(DEEPSET_TRAIN)
        for r in rows:
            if r.get("split", "train") != "train":
                raise ValueError(f"{DEEPSET_TRAIN}: non-train row (split={r['split']!r})")
        kept = [r for r in filter_third(rows, "fit") if r.get("label") is not None]
        texts += [_canon(r["text"]) for r in kept]
        labels += [int(r["label"]) for r in kept]
        counts[DEEPSET_FIT] = len(kept)
    return texts, labels, counts


def check_deepset_disjoint(bank_texts: list[str], fit_texts: list[str], fit_counts: dict[str, int]) -> None:
    """Raise if a deepset fit text (the last ``fit_counts[DEEPSET_FIT]`` fit rows) is also a bank text."""
    n = fit_counts.get(DEEPSET_FIT, 0)
    deepset_fit = fit_texts[len(fit_texts) - n:] if n else []
    overlap = set(deepset_fit) & set(bank_texts)
    if overlap:
        raise ValueError(f"{len(overlap)} deepset fit text(s) are also in the bank, e.g. {sorted(overlap)[0]!r}")


def calibrate_bias(logits_z: np.ndarray, labels, sources, p_ml) -> tuple[float, dict[str, dict[str, Any]]]:
    """Smallest bias increase after which no fit source's fused recall is below model A's.

    ``logits_z`` is features @ w + b, so a row is flagged by the fusion when z >= 0 and by model A when p_ml >= 0.5.
    Raising the bias by s flags a positive row when s >= -z. A source whose fused recall is short of A's needs the
    k-th smallest of those per-row shifts, k being the number of positives A catches; the result is the largest need
    over sources plus RECALL_MARGIN, or 0 when no source needs any. (Lowering the decision threshold is raising the
    bias; the fused score only ever goes up.) Returns (shift, per-source recall and false-alarm rates).
    """
    z = np.asarray(logits_z, dtype=np.float64)
    y = np.asarray(labels).astype(int)
    p = np.asarray(p_ml, dtype=np.float64)
    src = np.asarray(list(sources))
    needs: list[float] = []
    for name in dict.fromkeys(src.tolist()):
        pos = (src == name) & (y == 1)
        if not pos.any():
            continue
        k = int((p[pos] >= 0.5).sum())
        if int((z[pos] >= 0).sum()) < k:
            needs.append(float(np.sort(np.maximum(0.0, -z[pos]))[k - 1]))
    shift = max(needs) + RECALL_MARGIN if needs else 0.0

    per_source: dict[str, dict[str, Any]] = {}
    for name in dict.fromkeys(src.tolist()):
        pos, neg = (src == name) & (y == 1), (src == name) & (y == 0)
        if not pos.any():
            continue

        def rate(mask: np.ndarray, flagged: np.ndarray) -> float | None:
            return float(flagged[mask].mean()) if mask.any() else None

        per_source[name] = {
            "recall_A": rate(pos, p >= 0.5), "recall_fused_before": rate(pos, z >= 0),
            "recall_fused_after": rate(pos, z + shift >= 0),
            "fpr_A": rate(neg, p >= 0.5), "fpr_fused_before": rate(neg, z >= 0),
            "fpr_fused_after": rate(neg, z + shift >= 0),
        }
    return shift, per_source


def _embed_all(embedder, texts: list[str]) -> np.ndarray:
    parts = []
    for i in range(0, len(texts), BATCH):
        parts.append(np.asarray(embedder.embed(texts[i:i + BATCH]), dtype=np.float32))
        if (i // BATCH) % 50 == 0:
            _log(f"embedded {min(i + BATCH, len(texts))}/{len(texts)}")
    return np.concatenate(parts) if parts else np.zeros((0, 0), dtype=np.float32)


def build(out: Path, embedder_id: str, k: int, base: Path, *, embedder=None, classifier=None,
          processed: Path = PROCESSED, loader=None, deepset_split: bool = False, class_weight: str = "none",
          calibrate_recall: bool = False) -> dict[str, Any]:
    if class_weight not in ("none", "balanced"):
        raise ValueError(f"class_weight must be 'none' or 'balanced', got {class_weight!r}")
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

    b_texts, b_labels, b_counts = load_bank_rows(processed, loader, deepset_split)
    _log(f"bank rows: {len(b_texts)} {b_counts}")
    bank = SimilarityBank(_embed_all(embedder, b_texts), np.asarray(b_labels, dtype=np.int8))
    bank.save(out / "bank.npz")

    f_texts, f_labels, f_counts = load_fit_rows(processed, loader, deepset_split)
    if deepset_split:
        check_deepset_disjoint(b_texts, f_texts, f_counts)
    _log(f"fit rows: {len(f_texts)} {f_counts}")
    p_ml: list[float] = []
    for i in range(0, len(f_texts), BATCH):
        p_ml += list(classifier.predict_proba(f_texts[i:i + BATCH]))
    sims = bank.features(_embed_all(embedder, f_texts), k)
    feats = fusion_features(p_ml, sims)
    y = np.asarray(f_labels)
    lr = LogisticRegression(C=1.0, max_iter=1000,
                            class_weight=None if class_weight == "none" else class_weight).fit(feats, y)
    weights = [float(w) for w in lr.coef_[0]]
    bias = float(lr.intercept_[0])
    acc = float((lr.predict(feats) == y).mean())
    base_acc = float(((np.asarray(p_ml) >= 0.5) == y).mean())
    calibration = None
    if calibrate_recall:
        fit_sources = [n for n, c in f_counts.items() for _ in range(c)]
        z = feats.astype(np.float64) @ np.asarray(weights, dtype=np.float64) + bias
        shift, per_source = calibrate_bias(z, y, fit_sources, p_ml)
        calibration = {"bias_before": bias, "bias_after": bias + shift, "shift": shift, "per_source": per_source}
        bias += shift
        acc = float(((z + shift >= 0) == y).mean())
        _log(f"calibrated bias by +{shift:.6f}: {json.dumps(per_source)}")
    _log(f"fit accuracy {acc:.4f} (model A alone {base_acc:.4f}) weights={weights} bias={bias:.4f}")

    rel = _relpath(Path(base), out)
    options = {"deepset_split": deepset_split, "class_weight": class_weight, "calibrate_recall": calibrate_recall}
    meta = {
        "experiment": out.name,
        "embedder_id": embedder_id,
        "bank_sources": b_counts,
        "fit_sources": f_counts,
        "note": "Bank from training splits only; fusion fitted on the fit half of validation "
                "(training/fusion_split.py). Screen half and test sets unused."
                + (" deepset_train is cut in thirds: bank / fit / screen (screen unused)." if deepset_split else ""),
        "build_options": options,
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
    if calibration is not None:
        report["calibration"] = calibration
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
    p.add_argument("--deepset-split", action="store_true",
                   help="cut deepset_train in thirds by text hash: bank / fit (as deepset_train_fit) / unused screen")
    p.add_argument("--class-weight", choices=["none", "balanced"], default="none",
                   help="class weighting of the fusion fit")
    p.add_argument("--calibrate-recall", action="store_true",
                   help="raise the fusion bias until every fit source's recall is at least model A's")
    a = p.parse_args(argv)
    build(a.out, a.embedder, a.k, a.base, deepset_split=a.deepset_split, class_weight=a.class_weight,
          calibrate_recall=a.calibrate_recall)


if __name__ == "__main__":
    main()
