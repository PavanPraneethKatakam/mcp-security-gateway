"""Candidate J build options: deepset thirds, class weight, recall calibration (fakes only, no real model)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from training import build_stack
from training.build_stack import calibrate_bias
from training.fusion_split import third


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))


def _deepset_rows(n=120):
    return [{"text": f"deepset sample {i}", "label": i % 2, "split": "train"} for i in range(n)]


@pytest.fixture
def data(tmp_path):
    proc = tmp_path / "processed"
    proc.mkdir()
    for n in build_stack.BANK_LOCAL:
        _write(proc / f"{n}.jsonl", [{"text": f"{n} {i}", "label": i % 2} for i in range(6)])
    for n in build_stack.FIT_LOCAL:
        _write(proc / f"{n}.jsonl", [{"text": f"{n} {i}", "label": i % 2} for i in range(80)])

    def loader(name):
        if name == "deepset_train":
            return _deepset_rows()
        split = "train" if name.endswith("_train") else "val"
        return [{"text": f"{name} {i}", "label": i % 2, "split": split} for i in range(80 if split == "val" else 6)]

    return proc, loader


def test_default_options_keep_all_deepset_rows_in_bank_and_none_in_fit(data):
    proc, loader = data
    b_texts, _, b_counts = build_stack.load_bank_rows(proc, loader)
    _, _, f_counts = build_stack.load_fit_rows(proc, loader)
    assert b_counts["deepset_train"] == 120 and "deepset_train_fit" not in f_counts


def test_deepset_split_puts_no_row_in_two_roles(data):
    proc, loader = data
    b_texts, _, b_counts = build_stack.load_bank_rows(proc, loader, deepset_split=True)
    f_texts, _, f_counts = build_stack.load_fit_rows(proc, loader, deepset_split=True)
    rows = _deepset_rows()
    by = {w: {r["text"] for r in rows if third(r["text"]) == w} for w in ("bank", "fit", "screen")}
    assert b_counts["deepset_train"] == len(by["bank"]) > 0
    assert f_counts["deepset_train_fit"] == len(by["fit"]) > 0
    assert list(f_counts)[-1] == "deepset_train_fit"
    deepset_fit = set(f_texts[len(f_texts) - f_counts["deepset_train_fit"]:])
    assert deepset_fit == by["fit"]
    assert not (deepset_fit & set(b_texts))
    assert not (by["screen"] & set(b_texts)) and not (by["screen"] & set(f_texts))
    assert sum(len(v) for v in by.values()) == 120
    build_stack.check_deepset_disjoint(b_texts, f_texts, f_counts)


def test_overlap_between_bank_and_deepset_fit_raises():
    with pytest.raises(ValueError, match="also in the bank"):
        build_stack.check_deepset_disjoint(["x", "y"], ["a", "b", "y"], {"s": 2, "deepset_train_fit": 1})
    build_stack.check_deepset_disjoint(["x", "y"], ["y", "a", "b"], {"s": 1, "deepset_train_fit": 2})  # y is not deepset
    build_stack.check_deepset_disjoint(["x"], ["x"], {"s": 1})  # no deepset fit rows


# --- calibrate_bias -------------------------------------------------------------------------------------------

def _cal(z, y, src, p):
    return calibrate_bias(np.array(z, dtype=float), y, src, np.array(p, dtype=float))


def test_calibrate_no_shift_when_fused_recall_already_matches():
    shift, per = _cal([2.0, -1.0, 3.0, -2.0], [1, 1, 0, 0], ["s"] * 4, [0.9, 0.2, 0.1, 0.1])
    assert shift == 0.0
    r = per["s"]
    assert r["recall_A"] == 0.5 and r["recall_fused_before"] == 0.5 == r["recall_fused_after"]
    assert r["fpr_A"] == 0.0 and r["fpr_fused_before"] == 0.5 == r["fpr_fused_after"]


def test_calibrate_minimal_shift_restores_one_source():
    # A catches all 3 positives; fused catches only the one at z=2. Needed: the 3rd-smallest of {0, 1.5, 4.0} = 4.0
    z = [2.0, -1.5, -4.0, -3.0, -0.2]
    y = [1, 1, 1, 0, 0]
    shift, per = _cal(z, y, ["s"] * 5, [0.9, 0.9, 0.9, 0.1, 0.1])
    assert shift == pytest.approx(4.0 + 1e-6)
    assert per["s"]["recall_fused_before"] == pytest.approx(1 / 3) and per["s"]["recall_fused_after"] == 1.0
    # one step less would not restore it
    assert (np.array(z)[:3] + (shift - 1e-6) - 1e-3 >= 0).sum() == 2
    assert per["s"]["fpr_fused_before"] == 0.0 and per["s"]["fpr_fused_after"] == 1.0   # both negatives rise over 0


def test_calibrate_needs_only_as_many_positives_as_a_catches():
    # A catches 2 of 3; the fused score needs the 2nd-smallest shift {0, 1.0, 5.0} = 1.0, not 5.0
    shift, per = _cal([2.0, -1.0, -5.0], [1, 1, 1], ["s"] * 3, [0.9, 0.9, 0.1])
    assert shift == pytest.approx(1.0 + 1e-6)
    assert per["s"]["recall_fused_after"] == pytest.approx(2 / 3)


def test_calibrate_multiple_sources_takes_the_max_and_never_negative():
    z = [-1.0, 5.0,      # source a: A catches the first positive, needs shift 1.0
         -3.0, 4.0,      # source b: A catches the first positive, needs shift 3.0
         1.0, 2.0]       # source c: already fine
    y = [1, 0, 1, 0, 1, 1]
    src = ["a", "a", "b", "b", "c", "c"]
    shift, per = _cal(z, y, src, [0.9, 0.1, 0.9, 0.1, 0.9, 0.9])
    assert shift == pytest.approx(3.0 + 1e-6)
    assert all(v["recall_fused_after"] >= v["recall_A"] for v in per.values())
    assert per["a"]["recall_fused_before"] == 0.0 and per["c"]["recall_fused_after"] == 1.0


def test_calibrate_ignores_sources_without_positives():
    shift, per = _cal([-1.0, -2.0], [0, 0], ["n", "n"], [0.1, 0.1])
    assert shift == 0.0 and per == {}


def test_calibrate_zero_recall_for_a_needs_nothing():
    shift, per = _cal([-1.0, -2.0], [1, 0], ["s", "s"], [0.1, 0.1])
    assert shift == 0.0 and per["s"]["recall_A"] == 0.0


# --- build() with fakes ---------------------------------------------------------------------------------------

class FakeEmbedder:
    def embed(self, texts):
        out = np.array([[1.0 if "1" in t else 0.0, 1.0] for t in texts], dtype=np.float32)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class WeakClassifier:
    """Model A that is confident and right on every text ending in 1, so any fusion that dilutes it loses recall."""

    def predict_proba(self, texts):
        return [0.99 if t.endswith("1") or t.endswith("3") else 0.01 for t in texts]


def _build(data, tmp_path, name, **opts):
    proc, loader = data
    return build_stack.build(tmp_path / name, "fake/embedder", 3, tmp_path / "base", embedder=FakeEmbedder(),
                             classifier=WeakClassifier(), processed=proc, loader=loader, **opts)


def test_default_build_has_no_calibration_and_records_options(data, tmp_path):
    meta = _build(data, tmp_path, "I_default")
    assert meta["build_options"] == {"deepset_split": False, "class_weight": "none", "calibrate_recall": False}
    rep = json.loads((tmp_path / "I_default" / "fit_report.json").read_text())
    assert "calibration" not in rep and "deepset_train_fit" not in meta["fit_sources"]


def test_build_with_calibrate_recall_writes_calibration(data, tmp_path):
    meta = _build(data, tmp_path, "J_cal", deepset_split=True, class_weight="balanced", calibrate_recall=True)
    out = tmp_path / "J_cal"
    assert meta["build_options"] == {"deepset_split": True, "class_weight": "balanced", "calibrate_recall": True}
    assert "deepset_train_fit" in meta["fit_sources"] and json.loads((out / "metadata.json").read_text()) == meta
    rep = json.loads((out / "fit_report.json").read_text())
    cal = rep["calibration"]
    assert set(cal) == {"bias_before", "bias_after", "shift", "per_source"}
    assert cal["shift"] >= 0 and cal["bias_after"] == pytest.approx(cal["bias_before"] + cal["shift"])
    assert meta["stack"]["bias"] == cal["bias_after"] and rep["intercept"] == cal["bias_after"]
    assert "deepset_train_fit" in cal["per_source"]
    for r in cal["per_source"].values():
        assert set(r) == {"recall_A", "recall_fused_before", "recall_fused_after",
                          "fpr_A", "fpr_fused_before", "fpr_fused_after"}
        assert r["recall_fused_after"] >= r["recall_A"]


def test_build_rejects_unknown_class_weight(data, tmp_path):
    with pytest.raises(ValueError, match="class_weight"):
        _build(data, tmp_path, "J_bad", class_weight="heavy")
