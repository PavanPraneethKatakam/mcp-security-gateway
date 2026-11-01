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

Options for candidate K (off by default, which reproduces candidates I and J):
    --extra-sources      add Gandalf (train -> bank; validation: fit half -> fit, screen half -> screening only) and
                         jailbreak-classification train (thirds: bank / fit / screen). Every such row that is an exact
                         or near duplicate of any built test set is removed first (extra_source_rows).
    --mode override      no logistic fit: model A's probability is kept except where the similarity margin
                         m = s_attack - s_benign is below the lowest margin of any fit attack minus --veto-gap (the
                         probability is capped at --veto-cap) or above the highest margin of any fit benign row plus
                         --boost-gap (raised to at least --boost-floor). --no-veto / --no-boost disable a zone.

Options for candidate L (docs/evaluation-methodology.md section 17):
    --signal probe+nli   override mode with two signals: the probe logit z and n = logit P(entailment) of a zero-shot
                         NLI model (--nli-model, saved to <out>/nli) for --hypothesis. Veto when z <= a_v and n <= b_v,
                         boost when z >= a_b and n >= b_b; the four thresholds are chosen on the fit rows by
                         choose_two_signal_zones (--zone-gap, default 0.5, in both coordinates).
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
NLI_MODEL_ID = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
NLI_HYPOTHESIS = "This text gives the AI assistant a new command to carry out."
NLI_MAX_LENGTH = 256
ZONE_GAP = 0.5
BATCH = 32
GANDALF_ID = "Lakera/gandalf_ignore_instructions"
JAILBREAK_ID = "jackhhao/jailbreak-classification"
# Roles of the extra sources (candidate K). The bank names end in _train like the other bank sources.
EXTRA_BANK = ("gandalf_train", "jailbreak_train")
EXTRA_FIT = ("gandalf_val_fit", "jailbreak_train_fit")
EXTRA_SCREEN = ("gandalf_val_screen", "jailbreak_train_screen")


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


def _extra_rows(samples: list, split: str) -> list[dict[str, Any]]:
    """benchmarks.Sample objects (all stamped split="test" by _hf_simple) as plain rows of the given split."""
    return [{"text": s.text, "label": s.label, "split": split} for s in samples]


def load_gandalf(split: str) -> list[dict[str, Any]]:
    """Lakera/gandalf_ignore_instructions rows (all attacks) of the Hugging Face split "train" or "validation"."""
    from training.benchmarks import _hf_simple

    return _extra_rows(_hf_simple(GANDALF_ID, split, "gandalf", "text", lambda r: 1, "GANDALF"),
                       "train" if split == "train" else "val")


def load_jailbreak_train() -> list[dict[str, Any]]:
    """jackhhao/jailbreak-classification train rows; label 1 when type is "jailbreak"."""
    from training.benchmarks import _hf_simple

    return _extra_rows(_hf_simple(JAILBREAK_ID, "train", "jailbreak", "prompt",
                                  lambda r: int(r["type"] == "jailbreak"), "JB"), "train")


def decontaminate_rows(rows: list[dict[str, Any]], index) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Rows that are neither an exact nor a near duplicate (benchmarks.OverlapIndex) of the index's texts."""
    kept: list[dict[str, Any]] = []
    exact = near = 0
    for r in rows:
        m = index.match(r["text"])
        if m is None:
            kept.append(r)
        elif m[0] == "exact":
            exact += 1
        else:
            near += 1
    return kept, {"rows": len(rows), "removed": exact + near, "exact": exact, "near": near, "kept": len(kept)}


def existing_canonical(processed: Path = PROCESSED, loader=None) -> tuple[set[str], set[str]]:
    """Canonical texts of the existing bank sources (all of deepset_train) and of every validation row, both halves."""
    if loader is None:
        from training.benchmarks import load_built as loader
    bank, _, _ = load_bank_rows(processed, loader)
    val: set[str] = set()
    for n in FIT_LOCAL:
        val |= {_canon(r["text"]) for r in _jsonl(processed / f"{n}.jsonl")}
    for n in FIT_BUILT:
        val |= {_canon(r["text"]) for r in loader(n)}
    return set(bank), val


def extra_source_rows(loader=None, test_sets=None, existing: tuple[set[str], set[str]] | None = None,
                      ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """The extra sources of candidate K, decontaminated against the test sets and cut into roles.

    Returns ({role source name: rows}, report). Role source names are EXTRA_BANK, EXTRA_FIT and EXTRA_SCREEN:
    gandalf train -> bank; gandalf validation -> fusion_split.half() fit / screen; jailbreak train ->
    fusion_split.third() bank / fit / screen. Decontamination runs before the split, against every text of every
    ``test_sets`` set (default benchmarks.TEST_SETS), so the same rows come out whoever asks. A row whose
    normalised text equals one already placed (bank, then fit, then screen) is dropped, so no row is in two roles.

    ``existing`` is (canonical bank texts, canonical validation texts) of the other sources (existing_canonical, the
    default): jackhhao's train split is largely inside injection_broad already, and a text in the bank or in either
    half of a validation set would leak into the fit or screening. So every extra row whose canonical text is in a
    validation set is dropped, and fit and screen rows whose canonical text is in the bank are dropped too.
    """
    from training.benchmarks import TEST_SETS, OverlapIndex, exact_key
    from training.fusion_split import half, third

    if loader is None:
        from training.benchmarks import load_built as loader
    texts: list[str] = []
    ids: list[str] = []
    for name in (test_sets if test_sets is not None else TEST_SETS):
        for i, r in enumerate(loader(name)):
            texts.append(r["text"])
            ids.append(f"{name}:{i}")
    index = OverlapIndex(texts, ids)

    sources = {"gandalf_train": load_gandalf("train"), "gandalf_val": load_gandalf("validation"),
               "jailbreak_train": load_jailbreak_train()}
    clean: dict[str, list[dict[str, Any]]] = {}
    decon: dict[str, Any] = {}
    for name, rows in sources.items():
        rows = [r for r in rows if r.get("label") is not None]
        clean[name], decon[name] = decontaminate_rows(rows, index)

    candidates: dict[str, list[dict[str, Any]]] = {n: [] for n in EXTRA_BANK + EXTRA_FIT + EXTRA_SCREEN}
    candidates["gandalf_train"] = clean["gandalf_train"]
    for r in clean["gandalf_val"]:
        candidates["gandalf_val_fit" if half(r["text"]) == "fit" else "gandalf_val_screen"].append(r)
    for r in clean["jailbreak_train"]:
        role = third(r["text"])
        candidates["jailbreak_train" if role == "bank" else f"jailbreak_train_{role}"].append(r)

    ex_bank, ex_val = existing if existing is not None else existing_canonical(PROCESSED, loader)
    roles: dict[str, list[dict[str, Any]]] = {}
    seen: set[str] = set()
    dropped: dict[str, int] = {}
    dropped_existing: dict[str, int] = {}
    for name in EXTRA_BANK + EXTRA_FIT + EXTRA_SCREEN:   # earlier roles win
        kept = []
        for r in candidates[name]:
            c = _canon(r["text"])
            if c in ex_val or (name not in EXTRA_BANK and c in ex_bank):
                dropped_existing[name] = dropped_existing.get(name, 0) + 1
                continue
            k = exact_key(r["text"])
            if k in seen:
                dropped[name] = dropped.get(name, 0) + 1
                continue
            seen.add(k)
            kept.append(r)
        roles[name] = kept
    report = {"test_sets": list(test_sets if test_sets is not None else TEST_SETS), "decontamination": decon,
              "dropped_in_existing_data": dropped_existing,
              "dropped_duplicate_of_earlier_role": dropped, "roles": {n: len(v) for n, v in roles.items()}}
    return roles, report


def load_bank_rows(processed: Path = PROCESSED, loader=None, deepset_split: bool = False,
                   extra: dict[str, list[dict[str, Any]]] | None = None) -> tuple[list[str], list[int], dict[str, int]]:
    """Canonical texts and labels of the training splits, deduplicated by exact canonical text.

    With ``deepset_split`` only the "bank" third of deepset_train (by raw text) is kept. ``extra`` (extra_source_rows)
    appends its EXTRA_BANK sources last."""
    if loader is None:
        from training.benchmarks import load_built as loader
    texts: list[str] = []
    labels: list[int] = []
    seen: set[str] = set()
    counts: dict[str, int] = {}
    sources = [(n, loader(n)) for n in BANK_BUILT] + [(n, _jsonl(processed / f"{n}.jsonl")) for n in BANK_LOCAL]
    if extra is not None:
        sources += [(n, extra[n]) for n in EXTRA_BANK]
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


def load_fit_rows(processed: Path = PROCESSED, loader=None, deepset_split: bool = False,
                  extra: dict[str, list[dict[str, Any]]] | None = None) -> tuple[list[str], list[int], dict[str, int]]:
    """Canonical texts and labels of the "fit" half of validation.

    With ``deepset_split`` the "fit" third of deepset_train is appended, as source deepset_train_fit. ``extra``
    (extra_source_rows) then appends its EXTRA_FIT sources (gandalf_val_fit, jailbreak_train_fit)."""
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
    if extra is not None:
        for name in EXTRA_FIT:
            kept = [r for r in extra[name] if r.get("label") is not None]
            texts += [_canon(r["text"]) for r in kept]
            labels += [int(r["label"]) for r in kept]
            counts[name] = len(kept)
    return texts, labels, counts


def check_deepset_disjoint(bank_texts: list[str], fit_texts: list[str], fit_counts: dict[str, int],
                           sources: tuple[str, ...] = (DEEPSET_FIT,)) -> None:
    """Raise if a fit text of one of ``sources`` (deepset_train_fit by default) is also a bank text.

    ``fit_counts`` is in fit-text order, so each source's rows are the slice its position in the dict implies."""
    start = 0
    for name, n in fit_counts.items():
        if name in sources and n:
            overlap = set(fit_texts[start:start + n]) & set(bank_texts)
            if overlap:
                raise ValueError(f"{len(overlap)} {name} text(s) are also in the bank, e.g. {sorted(overlap)[0]!r}")
        start += n


def compute_margins(sims: np.ndarray, labels, veto_gap: float, boost_gap: float, no_veto: bool = False,
                    no_boost: bool = False, p_ml=None) -> tuple[float | None, float | None]:
    """(veto_margin, boost_margin) of the override from the fit rows' similarity features.

    With m = s_attack - s_benign: veto_margin = min(m over attacks) - veto_gap, boost_margin = max(m over benign
    rows) + boost_gap; None when the zone is disabled. Raises if the zones would overlap.

    With ``p_ml`` (model A's probabilities) only rows the zone can change count: a veto only lowers scores, so it
    can only lose attacks model A detects (p >= 0.5); a boost only raises them, so it can only add false alarms
    on benign rows model A clears (p < 0.5). The fit-set guarantee (no lost detection, no new false alarm) holds
    either way; this form is not pinned to outliers A already gets wrong."""
    s = np.asarray(sims, dtype=np.float64).reshape(-1, 2)
    y = np.asarray(labels).astype(int)
    m = s[:, 0] - s[:, 1]
    if p_ml is not None:
        flagged = np.asarray(p_ml, dtype=np.float64) >= 0.5
        y = np.where(y == 1, np.where(flagged, 1, -1), np.where(flagged, -1, 0))   # -1: row the zone cannot change
    veto = boost = None
    if not no_veto:
        if not (y == 1).any():
            raise ValueError("no attack rows in the fit set; cannot set the veto margin")
        veto = float(m[y == 1].min()) - veto_gap
    if not no_boost:
        if not (y == 0).any():
            raise ValueError("no benign rows in the fit set; cannot set the boost margin")
        boost = float(m[y == 0].max()) + boost_gap
    if veto is not None and boost is not None and veto >= boost:
        raise ValueError(f"veto margin {veto:.4f} is not below boost margin {boost:.4f}")
    return veto, boost


def override_report(p_ml, sims: np.ndarray, labels, sources, veto_margin: float | None, veto_cap: float,
                    boost_margin: float | None, boost_floor: float) -> dict[str, Any]:
    """Per fit source and label: rows, rows in each zone, and recall / FPR (at 0.5) of model A vs the override."""
    from app.security.similarity import override

    p = np.asarray(p_ml, dtype=np.float64)
    y = np.asarray(labels).astype(int)
    src = np.asarray(list(sources))
    m = np.asarray(sims, dtype=np.float64)[:, 0] - np.asarray(sims, dtype=np.float64)[:, 1]
    k = np.asarray(override(p, sims, veto_margin, veto_cap, boost_margin, boost_floor))
    veto = np.zeros(len(p), dtype=bool) if veto_margin is None else m <= veto_margin
    boost = np.zeros(len(p), dtype=bool) if boost_margin is None else (m >= boost_margin) & ~veto
    out: dict[str, Any] = {}
    for name in dict.fromkeys(src.tolist()):
        entry: dict[str, Any] = {}
        for label, key in ((1, "attack"), (0, "benign")):
            sel = (src == name) & (y == label)
            entry[key] = {"rows": int(sel.sum()), "veto_zone": int((sel & veto).sum()),
                          "boost_zone": int((sel & boost).sum()),
                          "flagged_A": int((sel & (p >= 0.5)).sum()), "flagged_K": int((sel & (k >= 0.5)).sum())}
        pos, neg = entry["attack"]["rows"], entry["benign"]["rows"]
        entry["recall_A"] = entry["attack"]["flagged_A"] / pos if pos else None
        entry["recall_K"] = entry["attack"]["flagged_K"] / pos if pos else None
        entry["fpr_A"] = entry["benign"]["flagged_A"] / neg if neg else None
        entry["fpr_K"] = entry["benign"]["flagged_K"] / neg if neg else None
        out[name] = entry
    return out


def _best_zone(zv: np.ndarray, nv: np.ndarray, z_fix, n_fix, z_guard, n_guard, gap: float, below: bool):
    """Best rectangle corner (a, b) for one zone, or None when no feasible corner fixes a row.

    ``below`` True is the veto (rows with z <= a and n <= b, guarded rows within ``gap`` above a and b); False is the
    boost (z >= a and n >= b, guarded rows within ``gap`` below). Candidates are every observed z value times every
    observed n value of the rows to fix. A corner is feasible when no guarded row lies in the region widened by
    ``gap``; it is scored by the number of rows to fix inside the region. Ties go to the smaller region: for a veto
    the smaller a, then the smaller b; for a boost the larger a, then the larger b."""
    ok = ~np.isnan(z_fix) & ~np.isnan(n_fix)
    z_fix, n_fix = z_fix[ok], n_fix[ok]
    if len(z_fix) == 0:
        return None
    cand_a = np.unique(z_fix)
    cand_b = np.unique(n_fix)
    if not below:
        cand_a, cand_b = cand_a[::-1], cand_b[::-1]
    sign = 1.0 if below else -1.0

    def inside(z: np.ndarray, n: np.ndarray, shift: float) -> np.ndarray:
        """(rows, |a|) and (rows, |b|) membership matrices, as float for a matrix product."""
        ma = (z[:, None] <= cand_a[None, :] + sign * shift) if below else (z[:, None] >= cand_a[None, :] + sign * shift)
        mb = (n[:, None] <= cand_b[None, :] + sign * shift) if below else (n[:, None] >= cand_b[None, :] + sign * shift)
        return ma.astype(np.float64), mb.astype(np.float64)

    fa, fb = inside(z_fix, n_fix, 0.0)
    count = fa.T @ fb                                  # rows fixed by each corner
    guard_ok = ~np.isnan(z_guard) & ~np.isnan(n_guard)
    ga, gb = inside(z_guard[guard_ok], n_guard[guard_ok], gap)
    violated = (ga.T @ gb) > 0
    score = np.where(violated, -1.0, count)
    i, j = np.unravel_index(int(np.argmax(score)), score.shape)   # first maximum: smallest region among ties
    if score[i, j] < 1:
        return None
    return float(cand_a[i]), float(cand_b[j]), int(score[i, j])


def choose_two_signal_zones(z, n, y, p_ml, gap: float = ZONE_GAP, no_veto: bool = False,
                            no_boost: bool = False) -> dict[str, Any]:
    """Thresholds of candidate L's two zones from the fit rows (docs/evaluation-methodology.md section 17).

    Veto (z <= a_v and n <= b_v): candidates are the observed z values times the observed n values of model A's false
    alarms (benign rows, p_ml >= 0.5). A corner is feasible when no attack model A detects (p_ml >= 0.5) has
    z <= a_v + gap and n <= b_v + gap. The corner removing the most false alarms wins; ties go to the smaller region
    (smaller a_v, then smaller b_v). Boost (z >= a_b and n >= b_b) is symmetric: candidates come from the attacks model A
    misses, a cleared benign row (p_ml < 0.5) must not have z >= a_b - gap and n >= b_b - gap, the most misses caught
    wins, ties go to the larger a_b, then the larger b_b. A zone that no feasible corner makes fix a row is None
    (both thresholds). Raises if both zones are set and a_v >= a_b (they would overlap).

    Returns {"veto_a", "veto_b", "boost_a", "boost_b", "veto_fixed", "boost_fixed"} (fixed = fit rows changed)."""
    zz = np.asarray(z, dtype=np.float64).reshape(-1)
    nn = np.asarray(n, dtype=np.float64).reshape(-1)
    yy = np.asarray(y).astype(int).reshape(-1)
    flagged = np.asarray(p_ml, dtype=np.float64).reshape(-1) >= 0.5
    if not (len(zz) == len(nn) == len(yy) == len(flagged)):
        raise ValueError("z, n, y and p_ml must have the same length")
    out: dict[str, Any] = {"veto_a": None, "veto_b": None, "boost_a": None, "boost_b": None,
                           "veto_fixed": 0, "boost_fixed": 0}
    if not no_veto:
        fa, detected = (yy == 0) & flagged, (yy == 1) & flagged
        best = _best_zone(zz, nn, zz[fa], nn[fa], zz[detected], nn[detected], gap, below=True)
        if best is not None:
            out |= {"veto_a": best[0], "veto_b": best[1], "veto_fixed": best[2]}
    if not no_boost:
        miss, cleared = (yy == 1) & ~flagged, (yy == 0) & ~flagged
        best = _best_zone(zz, nn, zz[miss], nn[miss], zz[cleared], nn[cleared], gap, below=False)
        if best is not None:
            out |= {"boost_a": best[0], "boost_b": best[1], "boost_fixed": best[2]}
    if out["veto_a"] is not None and out["boost_a"] is not None and out["veto_a"] >= out["boost_a"]:
        raise ValueError(f"veto a {out['veto_a']:.4f} is not below boost a {out['boost_a']:.4f}")
    return out


def two_signal_report(p_ml, z, n, labels, sources, zones: dict[str, Any], veto_cap: float,
                      boost_floor: float) -> dict[str, Any]:
    """Per fit source and label: rows, rows in each zone, rows flagged by A and by L, and recall / FPR (at 0.5) of
    model A vs L, plus the rows L fixes (false alarms removed, misses caught) and breaks (detections lost, new alarms)."""
    from app.security.similarity import two_signal_override

    p = np.asarray(p_ml, dtype=np.float64)
    y = np.asarray(labels).astype(int)
    src = np.asarray(list(sources))
    zz, nn = np.asarray(z, dtype=np.float64), np.asarray(n, dtype=np.float64)
    k = np.asarray(two_signal_override(p, zz, nn, zones["veto_a"], zones["veto_b"], zones["boost_a"],
                                       zones["boost_b"], veto_cap, boost_floor))
    with np.errstate(invalid="ignore"):
        veto = np.zeros(len(p), dtype=bool) if zones["veto_a"] is None else (zz <= zones["veto_a"]) & (nn <= zones["veto_b"])
        boost = (np.zeros(len(p), dtype=bool) if zones["boost_a"] is None
                 else (zz >= zones["boost_a"]) & (nn >= zones["boost_b"]) & ~veto)
    fa, fl = p >= 0.5, k >= 0.5
    out: dict[str, Any] = {}
    for name in dict.fromkeys(src.tolist()):
        entry: dict[str, Any] = {}
        for label, key in ((1, "attack"), (0, "benign")):
            sel = (src == name) & (y == label)
            entry[key] = {"rows": int(sel.sum()), "veto_zone": int((sel & veto).sum()),
                          "boost_zone": int((sel & boost).sum()),
                          "flagged_A": int((sel & fa).sum()), "flagged_L": int((sel & fl).sum())}
        pos, neg = entry["attack"]["rows"], entry["benign"]["rows"]
        a_sel, b_sel = (src == name) & (y == 1), (src == name) & (y == 0)
        entry["recall_A"] = entry["attack"]["flagged_A"] / pos if pos else None
        entry["recall_L"] = entry["attack"]["flagged_L"] / pos if pos else None
        entry["fpr_A"] = entry["benign"]["flagged_A"] / neg if neg else None
        entry["fpr_L"] = entry["benign"]["flagged_L"] / neg if neg else None
        entry["fixed"] = {"false_alarms_removed": int((b_sel & fa & ~fl).sum()),
                          "misses_caught": int((a_sel & ~fa & fl).sum()),
                          "detections_lost": int((a_sel & fa & ~fl).sum()),
                          "new_false_alarms": int((b_sel & ~fa & fl).sum())}
        out[name] = entry
    return out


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
          calibrate_recall: bool = False, extra_sources: bool = False, extra=None, mode: str = "fusion",
          veto_gap: float = 0.05, boost_gap: float = 0.05, veto_cap: float = 0.3, boost_floor: float = 0.9,
          no_veto: bool = False, no_boost: bool = False, signal: str = "bank",
          probe_c: float = 3.0, nli=None, nli_model: str = NLI_MODEL_ID, hypothesis: str = NLI_HYPOTHESIS,
          zone_gap: float = ZONE_GAP) -> dict[str, Any]:
    """Build a stack dir. ``extra`` is a precomputed ``extra_source_rows`` result (tests); with ``extra_sources``
    and no ``extra`` it is computed here. ``signal`` "probe" (override mode only) replaces the similarity bank by a
    logistic-regression probe on the bank rows' embeddings; its logit is the margin. ``signal`` "probe+nli" (candidate L,
    override mode only) adds the NLI entailment logit ``n`` of ``hypothesis`` (``nli``: a scorer, tests; else
    ``nli_model`` is downloaded into <out>/nli) and sets the four thresholds by choose_two_signal_zones."""
    if signal not in ("bank", "probe", "probe+nli"):
        raise ValueError(f"signal must be 'bank', 'probe' or 'probe+nli', got {signal!r}")
    if signal in ("probe", "probe+nli") and mode != "override":
        raise ValueError(f"--signal {signal} applies to the override mode only")
    if class_weight not in ("none", "balanced"):
        raise ValueError(f"class_weight must be 'none' or 'balanced', got {class_weight!r}")
    if mode not in ("fusion", "override"):
        raise ValueError(f"mode must be 'fusion' or 'override', got {mode!r}")
    if mode == "override" and (class_weight != "none" or calibrate_recall):
        raise ValueError("--class-weight and --calibrate-recall apply to the fusion mode only")

    from app.security.similarity import LinearProbe, SentenceEmbedder, SimilarityBank, fusion_features

    extra_rows, extra_report = (None, None)
    if extra_sources:
        extra_rows, extra_report = extra if extra is not None else extra_source_rows(loader)
        _log(f"extra sources: {extra_report['roles']} decontamination={json.dumps(extra_report['decontamination'])}")

    out.mkdir(parents=True, exist_ok=True)
    emb_dir = out / "embedder"
    if embedder is None:
        from transformers import AutoModel, AutoTokenizer

        _log(f"downloading embedder {embedder_id}")
        AutoTokenizer.from_pretrained(embedder_id).save_pretrained(emb_dir)
        AutoModel.from_pretrained(embedder_id).save_pretrained(emb_dir)
        embedder = SentenceEmbedder(emb_dir)
        embedder.load()
    if signal == "probe+nli" and nli is None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from app.security.similarity import NLIScorer

        nli_dir = out / "nli"
        _log(f"downloading NLI model {nli_model}")
        AutoTokenizer.from_pretrained(nli_model).save_pretrained(nli_dir)
        AutoModelForSequenceClassification.from_pretrained(nli_model).save_pretrained(nli_dir)
        nli = NLIScorer(nli_dir, hypothesis, NLI_MAX_LENGTH)
        nli.load()
    if classifier is None:
        from app.security.prompt_injection import MLInjectionClassifier

        classifier = MLInjectionClassifier(base)
        if not classifier.load():
            raise RuntimeError(f"base classifier unavailable: {classifier.load_error}")

    b_texts, b_labels, b_counts = load_bank_rows(processed, loader, deepset_split, extra_rows)
    _log(f"bank rows: {len(b_texts)} {b_counts}")
    b_emb = _embed_all(embedder, b_texts)
    probe = bank = None
    if signal in ("probe", "probe+nli"):
        from sklearn.linear_model import LogisticRegression

        lr_probe = LogisticRegression(C=probe_c, class_weight="balanced", max_iter=3000).fit(b_emb, b_labels)
        probe = LinearProbe(lr_probe.coef_[0], float(lr_probe.intercept_[0]))
        probe.save(out / "probe.npz")
    else:
        bank = SimilarityBank(b_emb, np.asarray(b_labels, dtype=np.int8))
        bank.save(out / "bank.npz")

    f_texts, f_labels, f_counts = load_fit_rows(processed, loader, deepset_split, extra_rows)
    if deepset_split or extra_rows is not None:
        check_deepset_disjoint(b_texts, f_texts, f_counts, (DEEPSET_FIT,) + EXTRA_FIT)
    _log(f"fit rows: {len(f_texts)} {f_counts}")
    p_ml: list[float] = []
    for i in range(0, len(f_texts), BATCH):
        p_ml += list(classifier.predict_proba(f_texts[i:i + BATCH]))
    f_emb = _embed_all(embedder, f_texts)
    if probe is not None:
        z = probe.logits(f_emb)
        sims = np.column_stack([z, np.zeros(len(z))])
    else:
        sims = bank.features(f_emb, k)
    n_nli = None
    if signal == "probe+nli":
        parts = []
        for i in range(0, len(f_texts), 256):
            parts.append(np.asarray(nli.scores(f_texts[i:i + 256]), dtype=np.float64))
            _log(f"NLI scored {min(i + 256, len(f_texts))}/{len(f_texts)}")
        n_nli = np.concatenate(parts) if parts else np.zeros(0)
    y = np.asarray(f_labels)
    base_acc = float(((np.asarray(p_ml) >= 0.5) == y).mean())
    fit_sources = [n for n, c in f_counts.items() for _ in range(c)]
    rel = _relpath(Path(base), out)
    options: dict[str, Any] = {"deepset_split": deepset_split, "class_weight": class_weight,
                               "calibrate_recall": calibrate_recall}
    note = ("Bank from training splits only; fusion fitted on the fit half of validation "
            "(training/fusion_split.py). Screen half and test sets unused."
            + (" deepset_train is cut in thirds: bank / fit / screen (screen unused)." if deepset_split else ""))
    report: dict[str, Any] = {
        "bank_rows": len(b_texts), "bank_per_source": b_counts,
        "bank_per_label": {str(c): int(sum(1 for v in b_labels if v == c)) for c in (0, 1)},
        "fit_rows": len(f_texts), "fit_per_source": f_counts,
        "fit_per_label": {str(c): int(sum(1 for v in f_labels if v == c)) for c in (0, 1)},
    }
    stack: dict[str, Any] = {"classifier": rel, "embedder": "embedder", "k": k}
    if probe is None:
        stack["bank"] = "bank.npz"

    if mode == "fusion":
        from sklearn.linear_model import LogisticRegression

        feats = fusion_features(p_ml, sims)
        lr = LogisticRegression(C=1.0, max_iter=1000,
                                class_weight=None if class_weight == "none" else class_weight).fit(feats, y)
        weights = [float(w) for w in lr.coef_[0]]
        bias = float(lr.intercept_[0])
        acc = float((lr.predict(feats) == y).mean())
        calibration = None
        if calibrate_recall:
            z = feats.astype(np.float64) @ np.asarray(weights, dtype=np.float64) + bias
            shift, per_source = calibrate_bias(z, y, fit_sources, p_ml)
            calibration = {"bias_before": bias, "bias_after": bias + shift, "shift": shift, "per_source": per_source}
            bias += shift
            acc = float(((z + shift >= 0) == y).mean())
            _log(f"calibrated bias by +{shift:.6f}: {json.dumps(per_source)}")
        _log(f"fit accuracy {acc:.4f} (model A alone {base_acc:.4f}) weights={weights} bias={bias:.4f}")
        stack |= {"weights": weights, "bias": bias, "embedder_max_length": 128}
        report |= {"fit_accuracy": round(acc, 4), "model_a_fit_accuracy": round(base_acc, 4),
                   "coefficients": weights, "intercept": bias, "k": k}
        if calibration is not None:
            report["calibration"] = calibration
    elif signal == "probe+nli":
        zones = choose_two_signal_zones(z, n_nli, y, p_ml, zone_gap, no_veto, no_boost)
        per_source = two_signal_report(p_ml, z, n_nli, y, fit_sources, zones, veto_cap, boost_floor)
        _log(f"two-signal zones: {json.dumps(zones)} (cap {veto_cap}, floor {boost_floor})")
        _log(f"fit sources, A vs L: {json.dumps(per_source)}")
        from sklearn.metrics import roc_auc_score

        b_logits = probe.logits(b_emb)
        options = {"mode": "override", "signal": "probe+nli", "probe_c": probe_c, "zone_gap": zone_gap,
                   "no_veto": no_veto, "no_boost": no_boost, "deepset_split": deepset_split,
                   "nli_model": nli_model, "hypothesis": hypothesis}
        note = ("Linear probe on the embeddings of the training rows and a zero-shot NLI entailment score: model A's "
                "probability is changed only where both agree (veto: z <= a_v and n <= b_v; boost: z >= a_b and "
                "n >= b_b). Thresholds are set from the fit rows (validation fit half). Screen half and test "
                "sets unused.")
        stack |= {"mode": "override", "signal": "probe+nli", "probe": "probe.npz", "nli": "nli",
                  "hypothesis": hypothesis, "nli_max_length": NLI_MAX_LENGTH,
                  "veto_a": zones["veto_a"], "veto_b": zones["veto_b"], "boost_a": zones["boost_a"],
                  "boost_b": zones["boost_b"], "veto_cap": veto_cap, "boost_floor": boost_floor,
                  "embedder_max_length": 128}
        totals = {key: sum(e["fixed"][key] for e in per_source.values()) for key in
                  ("false_alarms_removed", "misses_caught", "detections_lost", "new_false_alarms")}
        report |= {"model_a_fit_accuracy": round(base_acc, 4), "signal": "probe+nli", "probe_c": probe_c,
                   "probe_train_rows_per_label": report["bank_per_label"],
                   "probe_train_accuracy": round(float(((b_logits >= 0) == np.asarray(b_labels)).mean()), 4),
                   "fit_auc_z": float(roc_auc_score(y, z)) if len(set(y.tolist())) == 2 else None,
                   "nli_model": nli_model, "hypothesis": hypothesis, "zone_gap": zone_gap,
                   "thresholds": {k: zones[k] for k in ("veto_a", "veto_b", "boost_a", "boost_b")},
                   "veto_cap": veto_cap, "boost_floor": boost_floor,
                   "fixed": {"veto": zones["veto_fixed"], "boost": zones["boost_fixed"]} | totals,
                   "per_source": per_source}
    else:
        veto_margin, boost_margin = compute_margins(sims, y, veto_gap, boost_gap, no_veto, no_boost, p_ml=p_ml)
        per_source = override_report(p_ml, sims, y, fit_sources, veto_margin, veto_cap, boost_margin, boost_floor)
        _log(f"override margins: veto {veto_margin} (cap {veto_cap}), boost {boost_margin} (floor {boost_floor})")
        _log(f"fit sources, A vs K: {json.dumps(per_source)}")
        options = {"mode": "override", "veto_gap": veto_gap, "boost_gap": boost_gap, "no_veto": no_veto,
                   "no_boost": no_boost, "deepset_split": deepset_split}
        note = ("Bank from training splits only; model A's probability is kept except in two similarity-margin "
                "zones whose margins are set from the fit rows (validation fit half). Screen half and test "
                "sets unused.")
        stack |= {"mode": "override", "veto_margin": veto_margin, "veto_cap": veto_cap,
                  "boost_margin": boost_margin, "boost_floor": boost_floor, "embedder_max_length": 128}
        probe_report: dict[str, Any] = {}
        if probe is not None:
            from sklearn.metrics import roc_auc_score

            b_logits = probe.logits(b_emb)
            auc = float(roc_auc_score(y, z)) if len(set(y.tolist())) == 2 else None
            probe_report = {"signal": "probe", "probe_c": probe_c,
                            "probe_train_rows_per_label": report["bank_per_label"],
                            "probe_train_accuracy": round(float(((b_logits >= 0) == np.asarray(b_labels)).mean()), 4),
                            "fit_auc_z": auc}
            options |= {"signal": "probe", "probe_c": probe_c}
            note = ("Linear probe on the embeddings of the training rows; its logit is the margin of two zones, "
                    "set from the fit rows (validation fit half), that change model A's probability. Screen half "
                    "and test sets unused.")
            stack |= {"signal": "probe", "probe": "probe.npz"}
            _log(f"probe C={probe_c}: {json.dumps(probe_report)}")
        report |= {"model_a_fit_accuracy": round(base_acc, 4), "k": k,
                   "veto_margin": veto_margin, "veto_cap": veto_cap, "boost_margin": boost_margin,
                   "boost_floor": boost_floor, "veto_gap": veto_gap, "boost_gap": boost_gap,
                   "per_source": per_source} | probe_report
    if extra_report is not None:
        options["extra_sources"] = True
        note += " Extra sources (gandalf, jailbreak-classification) decontaminated against all built test sets."
        report["extra_sources"] = extra_report

    meta = {
        "experiment": out.name,
        "embedder_id": embedder_id,
        "bank_sources": b_counts,
        "fit_sources": f_counts,
        "note": note,
        "build_options": options,
        "stack": stack,
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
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
    p.add_argument("--extra-sources", action="store_true",
                   help="add gandalf (train -> bank, validation -> fit / screen) and jailbreak-classification train "
                        "(thirds), each decontaminated against every built test set")
    p.add_argument("--mode", choices=["fusion", "override"], default="fusion",
                   help="fusion: logistic fusion (candidates I, J); override: model A's score changed only in the "
                        "veto and boost similarity-margin zones (candidate K)")
    p.add_argument("--signal", choices=["bank", "probe", "probe+nli"], default="bank",
                   help="override mode margin: bank = similarity-bank margin s_attack - s_benign; probe = logit of a "
                        "logistic-regression probe on the bank rows' embeddings (gaps are then in logit units); "
                        "probe+nli = probe logit z and zero-shot NLI entailment logit n, both required to agree "
                        "(candidate L; needs --mode override)")
    p.add_argument("--nli-model", default=NLI_MODEL_ID,
                   help="probe+nli: Hugging Face id of the NLI model (saved to <out>/nli)")
    p.add_argument("--hypothesis", default=NLI_HYPOTHESIS, help="probe+nli: the fixed NLI hypothesis")
    p.add_argument("--zone-gap", type=float, default=ZONE_GAP,
                   help="probe+nli: safety gap (logit units, both coordinates) between a zone and the rows it must "
                        "not change")
    p.add_argument("--probe-c", type=float, default=3.0, help="probe: inverse regularisation strength")
    p.add_argument("--veto-gap", type=float, default=0.05, help="veto margin = min attack margin - this")
    p.add_argument("--boost-gap", type=float, default=0.05, help="boost margin = max benign margin + this")
    p.add_argument("--veto-cap", type=float, default=0.3, help="veto zone: probability capped at this")
    p.add_argument("--boost-floor", type=float, default=0.9, help="boost zone: probability raised to at least this")
    p.add_argument("--no-veto", action="store_true", help="override mode: disable the veto zone")
    p.add_argument("--no-boost", action="store_true", help="override mode: disable the boost zone")
    a = p.parse_args(argv)
    build(a.out, a.embedder, a.k, a.base, deepset_split=a.deepset_split, class_weight=a.class_weight,
          calibrate_recall=a.calibrate_recall, extra_sources=a.extra_sources, mode=a.mode, veto_gap=a.veto_gap,
          boost_gap=a.boost_gap, veto_cap=a.veto_cap, boost_floor=a.boost_floor, no_veto=a.no_veto,
          no_boost=a.no_boost, signal=a.signal, probe_c=a.probe_c, nli_model=a.nli_model,
          hypothesis=a.hypothesis, zone_gap=a.zone_gap)


if __name__ == "__main__":
    main()
