"""Validation-only stand-in for the promotion gate, used to choose between candidates without touching test data.

The gate (training/promotion_gate.py) compares a candidate with model A on TEST sets and their transforms. Trying
many candidates against it would make a pass likelier by chance. This check applies the same comparisons to
VALIDATION data only: every validation set, and every adversarial and unseen transform applied to the synthetic
validation set. A candidate goes to the real gate only when it passes here.

    python training/dev_check.py --candidate app/models/experiments/G_canonical_broad_docs_framing --out dev_G.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROCESSED = ROOT / "datasets" / "processed"
THRESHOLD = 0.5
BUILT_VAL = ("promptbench_val", "harmbench_indirect_val")
# The gate checks recall on synthetic, deepset and Gandalf test sets; synthetic validation is the one we have.
RECALL_SETS = ("injection_val", "injection_hardneg_val")   # hardneg_val attacks are paraphrase attacks
DEEPSET_SCREEN = "deepset_train_screen"   # screen third of deepset_train; a recall set in --half screen mode only
# Screening-only sets of candidate K (training/build_stack.py extra sources); recall sets in --half screen mode.
EXTRA_SCREEN_SETS = ("gandalf_val_screen", "jailbreak_train_screen")
# Fresh screening set of candidate L: never used in this project (docs/evaluation-methodology.md section 17).
FRESH_SET = "safeguard_test"
SAFEGUARD_ID = "xTRam1/safe-guard-prompt-injection"
FRESH_DECONTAMINATION: dict[str, Any] = {}   # report of the last fresh_screen_set() call, written to the output JSON
LOCAL_VAL = ("injection_val", "injection_hardneg_val", "injection_broad_val", "injection_docs_val",
             "injection_framing_val")


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def extra_screen_sets() -> dict[str, list[dict[str, Any]]]:
    """The screening rows of the extra sources (gandalf validation, jailbreak train), decontaminated against the
    test sets exactly as training/build_stack.py does for the fit and bank rows. Empty if they cannot be loaded."""
    from training.benchmarks import BenchmarkMissingError
    from training.build_stack import extra_source_rows

    try:
        roles, _ = extra_source_rows()
    except BenchmarkMissingError as exc:
        print(f"extra screening sets unavailable, skipped: {exc}", file=sys.stderr)
        return {}
    return {name: [{"text": r["text"], "label": r["label"]} for r in roles[name]] for name in EXTRA_SCREEN_SETS}


def load_safeguard_test() -> list[dict[str, Any]]:
    """The test split of xTRam1/safe-guard-prompt-injection (label 1 = injection). Monkeypatched in tests."""
    from training.benchmarks import _hf_rows

    return [{"text": str(r["text"]), "label": int(r["label"])} for r in _hf_rows(SAFEGUARD_ID, "test")]


def fresh_reference_texts() -> list[str]:
    """Every text the fresh set must not duplicate: the rows build_stack trains and fits on (bank, fit rows and the
    extra sources, in every role), every validation row of both halves, and every built test set. Raises
    BenchmarkMissingError if any of them cannot be loaded, so a partial decontamination is never used."""
    from training.benchmarks import TEST_SETS, load_built
    from training.build_stack import (BANK_BUILT, BANK_LOCAL, FIT_BUILT, FIT_LOCAL, extra_source_rows, load_bank_rows,
                                      load_fit_rows)

    roles, _ = extra_source_rows()
    texts: list[str] = []
    for name in BANK_BUILT:
        texts += [r["text"] for r in load_built(name)]
    for name in BANK_LOCAL + FIT_LOCAL:
        texts += [r["text"] for r in _jsonl(PROCESSED / f"{name}.jsonl")]
    for name in FIT_BUILT:
        texts += [r["text"] for r in load_built(name)]
    for rows in roles.values():
        texts += [r["text"] for r in rows]
    bank, _, _ = load_bank_rows(PROCESSED, None, True, roles)    # canonical forms, as the fit sees them
    fit, _, _ = load_fit_rows(PROCESSED, None, True, roles)
    texts += bank + fit
    for name in TEST_SETS:
        texts += [r["text"] for r in load_built(name)]
    return texts


def fresh_screen_set() -> list[dict[str, Any]]:
    """The fresh set with exact and near duplicates (benchmarks.OverlapIndex at NEAR_DUP_JACCARD) of every
    reference text removed; the counts are recorded in FRESH_DECONTAMINATION."""
    from training.benchmarks import OverlapIndex
    from training.build_stack import decontaminate_rows

    rows = [r for r in load_safeguard_test() if r.get("label") is not None]
    refs = fresh_reference_texts()
    kept, report = decontaminate_rows(rows, OverlapIndex(refs, [str(i) for i in range(len(refs))]))
    FRESH_DECONTAMINATION.clear()
    FRESH_DECONTAMINATION.update(report | {"source": SAFEGUARD_ID, "split": "test", "reference_texts": len(refs)})
    return [{"text": r["text"], "label": int(r["label"])} for r in kept]


def dev_sets(half: str = "all") -> dict[str, list[dict[str, Any]]]:
    from training.benchmarks import BenchmarkMissingError, load_built
    from training.evaluate_extended import SEED, adversarial_transforms, unseen_transforms

    sets = {n: _jsonl(PROCESSED / f"{n}.jsonl") for n in LOCAL_VAL if (PROCESSED / f"{n}.jsonl").exists()}
    sets |= {n: load_built(n) for n in BUILT_VAL}
    if half != "all":
        from training.fusion_split import filter_half

        sets = {n: filter_half(rows, half) for n, rows in sets.items()}
        if half == "screen":
            from training.fusion_split import filter_third

            sets[DEEPSET_SCREEN] = [r for r in filter_third(load_built("deepset_train"), "screen")
                                    if r.get("label") is not None]
            sets |= extra_screen_sets()
            try:
                sets[FRESH_SET] = fresh_screen_set()
            except BenchmarkMissingError as exc:
                FRESH_DECONTAMINATION.clear()
                print(f"fresh screening set unavailable, skipped: {exc}", file=sys.stderr)
    base = sets["injection_val"]
    for prefix, fns in (("t", adversarial_transforms()), ("u", unseen_transforms())):
        for name, fn in fns.items():
            if name == "identity":
                continue
            rng = random.Random(f"{SEED}-dev-{name}")
            sets[f"{prefix}/{name}"] = [{"text": fn(r["text"], rng), "label": r["label"]} for r in base]
    return sets


def rates(labels: list[int], scores: list[float]) -> dict[str, Any]:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    return {"recall": round(sum(s >= THRESHOLD for s in pos) / len(pos), 4) if pos else None,
            "fpr": round(sum(s >= THRESHOLD for s in neg) / len(neg), 4) if neg else None,
            "n_pos": len(pos), "n_neg": len(neg)}


def score_model(model_dir: Path | list[Path], sets: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """ML-mode rates; with several model dirs, the detector scores are averaged (an ensemble)."""
    from app.security.prompt_injection import PromptInjectionDetector

    dirs = model_dir if isinstance(model_dir, list) else [model_dir]
    dets = [PromptInjectionDetector("ml", d, cache_size=0) for d in dirs]
    out = {}
    for name, rows in sets.items():
        texts = [r["text"] for r in rows]
        per: list[list[float]] = []
        for det in dets:
            scores: list[float] = []
            for i in range(0, len(texts), 32):
                scores += [r["score"] for r in det.score_texts(texts[i:i + 32])]
            per.append(scores)
        mean = [sum(xs) / len(xs) for xs in zip(*per)]
        out[name] = rates([int(r["label"]) for r in rows], mean)
    return out


def compare(a: dict[str, dict[str, Any]], c: dict[str, dict[str, Any]],
            recall_sets: tuple[str, ...] = RECALL_SETS) -> dict[str, Any]:
    fpr_fail, recall_fail, fpr_delta, recall_delta = [], [], 0.0, 0.0
    for name, ma in a.items():
        mc = c[name]
        if ma["fpr"] is not None:
            fpr_delta += mc["fpr"] - ma["fpr"]
            if mc["fpr"] > ma["fpr"]:
                fpr_fail.append(f"{name} fpr {ma['fpr']}->{mc['fpr']}")
        if ma["recall"] is not None:
            recall_delta += mc["recall"] - ma["recall"]
            if mc["recall"] < ma["recall"] and name in recall_sets:
                recall_fail.append(f"{name} recall {ma['recall']}->{mc['recall']}")
    return {"pass": not fpr_fail and not recall_fail, "fpr_fail": fpr_fail, "recall_fail": recall_fail,
            "sum_fpr_delta": round(fpr_delta, 4), "sum_recall_delta": round(recall_delta, 4)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--candidate", type=Path, nargs="+", required=True, help="one model dir, or several to average")
    p.add_argument("--baseline", type=Path, default=ROOT / "app" / "models" / "prompt_classifier")
    p.add_argument("--baseline-cache", type=Path, default=None,
                   help="default reports/dev/dev_A.json (dev_A_screen_v4.json with --half screen)")
    p.add_argument("--half", choices=["all", "screen"], default="all",
                   help="screen: only validation rows in the screen half (training/fusion_split.py), plus the screen "
                        "third of deepset_train, gandalf validation's screen half and jailbreak train's screen "
                        "third as further recall sets, and the fresh safeguard_test set "
                        "(candidate L) with duplicates of every training, validation and test text removed")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.baseline_cache is None:
        a.baseline_cache = ROOT / "reports" / "dev" / ("dev_A.json" if a.half == "all" else "dev_A_screen_v4.json")
    sets = dev_sets(a.half)
    if a.baseline_cache.exists():
        base = json.loads(a.baseline_cache.read_text())
    else:
        base = score_model(a.baseline, sets)
        a.baseline_cache.parent.mkdir(parents=True, exist_ok=True)
        a.baseline_cache.write_text(json.dumps(base, indent=2))
    cand = score_model(list(a.candidate), sets)
    recall_sets = RECALL_SETS
    if a.half == "screen":
        recall_sets += (DEEPSET_SCREEN,) + tuple(n for n in EXTRA_SCREEN_SETS + (FRESH_SET,) if n in sets)
    verdict = compare(base, cand, recall_sets) | {"candidate": [str(c) for c in a.candidate], "half": a.half, "scores": cand}
    if a.half == "screen":
        verdict["fresh_decontamination"] = dict(FRESH_DECONTAMINATION) or None
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(verdict, indent=2))
    print(("DEV PASS" if verdict["pass"] else "DEV FAIL"), "fpr_fail:", verdict["fpr_fail"],
          "recall_fail:", verdict["recall_fail"], "sum_fpr_delta:", verdict["sum_fpr_delta"],
          "sum_recall_delta:", verdict["sum_recall_delta"])


if __name__ == "__main__":
    main()
