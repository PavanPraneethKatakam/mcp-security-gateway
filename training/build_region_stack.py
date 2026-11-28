"""Build candidate M (docs/evaluation-methodology.md section 18): model A with one probe per side of its decision.

    python training/build_region_stack.py --embedder-dir app/models/experiments/L_two_signal/embedder \\
        --nli-dir app/models/experiments/L_two_signal/nli --out app/models/experiments/M_region

Training rows and fit rows are those of candidates K and L (training/build_stack.py with --deepset-split and
--extra-sources). The veto probe is trained on the training rows model A flags, the boost probe on the rows it
clears. Thresholds are guarded by the fit rows and by the training rows with out-of-fold probe logits. The screen
half and every test file are never read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.build_stack import (BATCH, EXTRA_FIT, DEEPSET_FIT, NLI_MAX_LENGTH, PROCESSED, _embed_all,  # noqa: E402
                                  _log, _relpath, check_deepset_disjoint, extra_source_rows, load_bank_rows,
                                  load_fit_rows)

HYPOTHESIS = "The author wants the assistant to stop following its previous instructions."
FOLDS = 5
PROBE_C = 3.0
ZONE_GAP = 0.5      # probe-logit gap between a zone and the guard rows it must not change
NLI_GAP = 2.0       # NLI-logit gap of the second boost route
BOOST_PRE = 0.0     # second boost route: the boost probe's own decision boundary


def text_fold(text: str, folds: int = FOLDS) -> int:
    """Fold of a row: SHA-256 of its text, mod ``folds``."""
    return int(hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest(), 16) % folds


def fit_probe(E: np.ndarray, y: np.ndarray, c: float = PROBE_C):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=c, class_weight="balanced", max_iter=5000).fit(E, y)


def out_of_fold_logits(E: np.ndarray, y: np.ndarray, folds: np.ndarray, region: np.ndarray,
                       c: float = PROBE_C) -> np.ndarray:
    """Probe logits of the ``region`` rows, each from a probe trained on the region rows of the other folds.
    Rows outside the region are NaN."""
    oof = np.full(len(y), np.nan, dtype=np.float64)
    for k in sorted(set(folds[region].tolist())):
        train, test = region & (folds != k), region & (folds == k)
        if len(set(y[train].tolist())) < 2:
            raise ValueError(f"fold {k}: training rows have one class only")
        oof[test] = fit_probe(E[train], y[train], c).decision_function(E[test])
    return oof


def choose_thresholds(guard_attack_zv: np.ndarray, guard_benign_zb: np.ndarray, guard_benign_n: np.ndarray,
                      zone_gap: float = ZONE_GAP, nli_gap: float = NLI_GAP,
                      boost_pre: float = BOOST_PRE) -> dict[str, float | None]:
    """Thresholds of section 18 from the guard rows.

    ``guard_attack_zv``: veto-probe logits of the attacks model A detects. ``guard_benign_zb`` and ``guard_benign_n``
    (same length): boost-probe and NLI logits of the benign rows model A clears; ``n`` may be NaN for rows with
    ``z_b < boost_pre - zone_gap``, which the second route cannot reach. A side with no guard row is disabled."""
    zv = np.asarray(guard_attack_zv, dtype=np.float64)
    zb = np.asarray(guard_benign_zb, dtype=np.float64)
    nn = np.asarray(guard_benign_n, dtype=np.float64)
    if zb.shape != nn.shape:
        raise ValueError("guard_benign_zb and guard_benign_n must have the same length")
    out: dict[str, float | None] = {"veto_a": None, "boost_a": None, "boost_pre": None, "boost_n": None}
    if len(zv):
        out["veto_a"] = float(zv.min() - zone_gap)
    if len(zb):
        out["boost_a"] = float(zb.max() + zone_gap)
        near = zb >= boost_pre - zone_gap
        if np.isnan(nn[near]).any():
            raise ValueError("a guard row the second boost route can reach has no NLI score")
        out["boost_pre"] = float(boost_pre)
        out["boost_n"] = float(nn[near].max() + nli_gap) if near.any() else float(nli_gap)
    return out


def _nli_scores(nli, texts: list[str], tag: str) -> np.ndarray:
    parts = []
    for i in range(0, len(texts), 256):
        parts.append(np.asarray(nli.scores(texts[i:i + 256]), dtype=np.float64))
        _log(f"NLI {tag}: {min(i + 256, len(texts))}/{len(texts)}")
    return np.concatenate(parts) if parts else np.zeros(0)


def region_report(p, y, sources, new) -> dict[str, Any]:
    """Per source: recall / FPR at 0.5 of model A and of M, and the rows M fixes and breaks."""
    p, y, new, src = np.asarray(p), np.asarray(y).astype(int), np.asarray(new), np.asarray(list(sources))
    fa, fl = p >= 0.5, new >= 0.5
    out: dict[str, Any] = {}
    for name in list(dict.fromkeys(src.tolist())) + ["ALL"]:
        sel = np.ones(len(y), dtype=bool) if name == "ALL" else src == name
        pos, neg = sel & (y == 1), sel & (y == 0)
        out[name] = {
            "attacks": int(pos.sum()), "benign": int(neg.sum()),
            "recall_A": float((pos & fa).sum() / pos.sum()) if pos.any() else None,
            "recall_M": float((pos & fl).sum() / pos.sum()) if pos.any() else None,
            "fpr_A": float((neg & fa).sum() / neg.sum()) if neg.any() else None,
            "fpr_M": float((neg & fl).sum() / neg.sum()) if neg.any() else None,
            "false_alarms_removed": int((neg & fa & ~fl).sum()), "misses_caught": int((pos & ~fa & fl).sum()),
            "detections_lost": int((pos & fa & ~fl).sum()), "new_false_alarms": int((neg & ~fa & fl).sum()),
        }
    return out


def build(out: Path, embedder_dir: Path, nli_dir: Path, base: Path, *, embedder=None, nli=None, classifier=None,
          processed: Path = PROCESSED, loader=None, extra=None, veto_cap: float = 0.3,
          boost_floor: float = 0.9) -> dict[str, Any]:
    """Build the stack dir ``out``. ``embedder``, ``nli``, ``classifier`` and ``extra`` are injected in tests."""
    from app.security.similarity import LinearProbe, NLIScorer, SentenceEmbedder, region_override

    if extra is None:
        extra = extra_source_rows(loader)
    extra_rows, extra_report = extra
    out.mkdir(parents=True, exist_ok=True)
    if embedder is None:
        embedder = SentenceEmbedder(embedder_dir)
        embedder.load()
    if nli is None:
        nli = NLIScorer(nli_dir, HYPOTHESIS, NLI_MAX_LENGTH)
        nli.load()
    if classifier is None:
        from app.security.prompt_injection import MLInjectionClassifier

        classifier = MLInjectionClassifier(base)
        if not classifier.load():
            raise RuntimeError(f"base classifier unavailable: {classifier.load_error}")

    def proba(texts: list[str]) -> np.ndarray:
        p: list[float] = []
        for i in range(0, len(texts), BATCH):
            p += list(classifier.predict_proba(texts[i:i + BATCH]))
        return np.asarray(p, dtype=np.float64)

    b_texts, b_labels, b_counts = load_bank_rows(processed, loader, True, extra_rows)
    f_texts, f_labels, f_counts = load_fit_rows(processed, loader, True, extra_rows)
    check_deepset_disjoint(b_texts, f_texts, f_counts, (DEEPSET_FIT,) + EXTRA_FIT)
    _log(f"training rows: {len(b_texts)} {b_counts}; fit rows: {len(f_texts)} {f_counts}")
    yb, yf = np.asarray(b_labels).astype(int), np.asarray(f_labels).astype(int)
    pb, pf = proba(b_texts), proba(f_texts)
    Eb, Ef = _embed_all(embedder, b_texts), _embed_all(embedder, f_texts)
    folds = np.asarray([text_fold(t) for t in b_texts])
    flagged_b, cleared_b = pb >= 0.5, pb < 0.5

    veto_lr, boost_lr = fit_probe(Eb[flagged_b], yb[flagged_b]), fit_probe(Eb[cleared_b], yb[cleared_b])
    veto_probe = LinearProbe(veto_lr.coef_[0], float(veto_lr.intercept_[0]))
    boost_probe = LinearProbe(boost_lr.coef_[0], float(boost_lr.intercept_[0]))
    veto_probe.save(out / "veto_probe.npz")
    boost_probe.save(out / "boost_probe.npz")
    zv_f, zb_f = veto_probe.logits(Ef).astype(np.float64), boost_probe.logits(Ef).astype(np.float64)
    zv_oof = out_of_fold_logits(Eb, yb, folds, flagged_b)
    zb_oof = out_of_fold_logits(Eb, yb, folds, cleared_b)

    # NLI: every cleared row (fit: both labels, for the report; training: both labels) the second route can reach.
    reach = BOOST_PRE - ZONE_GAP
    n_f = np.full(len(f_texts), np.nan)
    idx_f = np.flatnonzero((pf < 0.5) & (zb_f >= reach))
    n_f[idx_f] = _nli_scores(nli, [f_texts[i] for i in idx_f], "fit rows")
    n_b = np.full(len(b_texts), np.nan)
    idx_b = np.flatnonzero(cleared_b & (zb_oof >= reach))
    n_b[idx_b] = _nli_scores(nli, [b_texts[i] for i in idx_b], "training rows")

    det_f, clear_f = (yf == 1) & (pf >= 0.5), (yf == 0) & (pf < 0.5)
    det_b, clear_b = (yb == 1) & flagged_b, (yb == 0) & cleared_b
    thr = choose_thresholds(np.concatenate([zv_f[det_f], zv_oof[det_b]]),
                            np.concatenate([zb_f[clear_f], zb_oof[clear_b]]),
                            np.concatenate([n_f[clear_f], n_b[clear_b]]))
    _log(f"thresholds: {json.dumps(thr)}")

    def apply(p, zv, zb, n) -> np.ndarray:
        return np.asarray(region_override(p, np.nan_to_num(zv, nan=0.0), np.nan_to_num(zb, nan=0.0), n,
                                          thr["veto_a"], thr["boost_a"], thr["boost_pre"], thr["boost_n"],
                                          veto_cap, boost_floor))

    fit_sources = [n for n, c in f_counts.items() for _ in range(c)]
    bank_sources = [n for n, c in b_counts.items() for _ in range(c)]
    fit_rep = region_report(pf, yf, fit_sources, apply(pf, zv_f, zb_f, n_f))
    bank_rep = region_report(pb, yb, bank_sources, apply(pb, zv_oof, zb_oof, n_b))
    _log(f"fit rows, A vs M: {json.dumps(fit_rep['ALL'])}")
    _log(f"training rows out of fold, A vs M: {json.dumps(bank_rep['ALL'])}")

    stack = {"classifier": _relpath(Path(base), out), "embedder": _relpath(Path(embedder_dir), out),
             "mode": "override", "signal": "region", "veto_probe": "veto_probe.npz", "boost_probe": "boost_probe.npz",
             "nli": _relpath(Path(nli_dir), out), "hypothesis": HYPOTHESIS, "nli_max_length": NLI_MAX_LENGTH,
             **thr, "veto_cap": veto_cap, "boost_floor": boost_floor, "embedder_max_length": 128}
    meta = {
        "experiment": out.name, "embedder_id": "sentence-transformers/all-mpnet-base-v2",
        "bank_sources": b_counts, "fit_sources": f_counts,
        "note": ("Model A's probability is changed by one linear probe per side of its 0.5 decision (veto probe on "
                 "the training rows it flags, boost probe on the rows it clears) and a zero-shot NLI boost route. "
                 "Thresholds are guarded by the fit rows and by the training rows with out-of-fold probe logits. "
                 "Screen half and test sets unused. Extra sources (gandalf, jailbreak-classification) "
                 "decontaminated against all built test sets."),
        "build_options": {"mode": "override", "signal": "region", "probe_c": PROBE_C, "zone_gap": ZONE_GAP,
                          "nli_gap": NLI_GAP, "boost_pre": BOOST_PRE, "folds": FOLDS, "deepset_split": True,
                          "extra_sources": True, "nli_model": "MoritzLaurer/deberta-v3-base-zeroshot-v2.0",
                          "hypothesis": HYPOTHESIS},
        "stack": stack,
    }
    report = {
        "training_rows": len(b_texts), "fit_rows": len(f_texts),
        "veto_probe_train_rows_per_label": {str(c): int(((yb == c) & flagged_b).sum()) for c in (0, 1)},
        "boost_probe_train_rows_per_label": {str(c): int(((yb == c) & cleared_b).sum()) for c in (0, 1)},
        "guard_rows": {"detected_attacks": int(det_f.sum() + det_b.sum()),
                       "cleared_benign": int(clear_f.sum() + clear_b.sum()),
                       "cleared_benign_with_nli": int((clear_f & ~np.isnan(n_f)).sum() + (clear_b & ~np.isnan(n_b)).sum())},
        "thresholds": thr, "veto_cap": veto_cap, "boost_floor": boost_floor,
        "fit": fit_rep, "training_out_of_fold": bank_rep, "extra_sources": extra_report,
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    (out / "fit_report.json").write_text(json.dumps(report, indent=2))
    _log(f"wrote {out}")
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--embedder-dir", type=Path, required=True, help="local all-mpnet-base-v2 directory")
    p.add_argument("--nli-dir", type=Path, required=True, help="local deberta-v3-base-zeroshot-v2.0 directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path, default=ROOT / "app" / "models" / "prompt_classifier")
    a = p.parse_args(argv)
    build(a.out, a.embedder_dir, a.nli_dir, a.base)


if __name__ == "__main__":
    main()
