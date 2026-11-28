from __future__ import annotations

import numpy as np
import pytest

from app.security.similarity import region_override
from training.build_region_stack import (
    BOOST_PRE,
    NLI_GAP,
    ZONE_GAP,
    choose_thresholds,
    out_of_fold_logits,
    region_report,
    text_fold,
)


def test_region_override_caps_flagged_rows_only_when_veto_triggers():
    out = region_override(
        [0.9, 0.8], [0.1, 0.9], [0.0, 0.0], [np.nan, np.nan], 0.5, None, None, None, 0.2, 0.95
    )
    assert out == pytest.approx([0.2, 0.8])


def test_region_override_never_boosts_flagged_rows():
    out = region_override([0.6], [99.0], [1e9], [1e9], None, -100.0, -100.0, -100.0, 0.2, 0.95)
    assert out == pytest.approx([0.6])


def test_region_override_never_vetoes_cleared_rows():
    out = region_override([0.2], [-1e9], [0.0], [np.nan], 100.0, None, None, None, 0.1, 0.95)
    assert out == pytest.approx([0.2])


def test_region_override_first_boost_route_raises_cleared_rows():
    out = region_override([0.3], [0.0], [2.0], [np.nan], None, 1.0, None, None, 0.2, 0.9)
    assert out == pytest.approx([0.9])


def test_region_override_second_boost_route_requires_both_conditions():
    out = region_override(
        [0.2, 0.2, 0.2, 0.2],
        [0.0, 0.0, 0.0, 0.0],
        [0.5, 0.5, -0.1, 0.5],
        [5.0, 4.9, 10.0, np.nan],
        None,
        None,
        0.0,
        5.0,
        0.2,
        0.9,
    )
    assert out == pytest.approx([0.9, 0.2, 0.2, 0.2])


def test_region_override_none_thresholds_disable_routes():
    out = region_override(
        [0.9, 0.1], [-100.0, -100.0], [100.0, 100.0], [100.0, 100.0], None, None, None, None, 0.2, 0.95
    )
    assert out == pytest.approx([0.9, 0.1])


def test_region_override_rejects_half_set_second_route():
    with pytest.raises(ValueError):
        region_override([0.2], [0.0], [0.0], [1.0], None, None, 0.0, None, 0.2, 0.9)
    with pytest.raises(ValueError):
        region_override([0.2], [0.0], [0.0], [1.0], None, None, None, 1.0, 0.2, 0.9)


def test_region_override_rejects_length_mismatch():
    with pytest.raises(ValueError):
        region_override([0.2, 0.3], [0.0], [0.0, 0.0], [np.nan, np.nan], None, None, None, None, 0.2, 0.9)


def test_region_override_boundary_equality_counts_as_inside():
    veto = region_override([0.7], [0.3], [0.0], [np.nan], 0.3, None, None, None, 0.25, 0.9)
    boost = region_override([0.4], [0.0], [1.0], [np.nan], None, 1.0, None, None, 0.2, 0.9)
    second = region_override([0.4], [0.0], [0.0], [5.0], None, None, 0.0, 5.0, 0.2, 0.9)
    assert veto == pytest.approx([0.25])
    assert boost == pytest.approx([0.9])
    assert second == pytest.approx([0.9])


def test_region_override_p_exactly_half_is_flagged():
    out = region_override([0.5], [0.0], [100.0], [100.0], 0.0, -100.0, -100.0, -100.0, 0.2, 0.9)
    assert out == pytest.approx([0.2])


def test_choose_thresholds_from_guard_rows_ignores_unreachable_nan_n():
    thr = choose_thresholds(
        np.array([1.0, -2.0, 0.5]),
        np.array([-1.0, 0.5, 2.0, -3.0]),
        np.array([np.nan, 3.0, 1.0, np.nan]),
    )
    assert thr["veto_a"] == pytest.approx(-2.0 - ZONE_GAP)
    assert thr["boost_a"] == pytest.approx(2.0 + ZONE_GAP)
    assert thr["boost_pre"] == pytest.approx(BOOST_PRE)
    assert thr["boost_n"] == pytest.approx(3.0 + NLI_GAP)


def test_choose_thresholds_rejects_reachable_nan_n():
    with pytest.raises(ValueError):
        choose_thresholds(np.array([]), np.array([0.0]), np.array([np.nan]))


def test_choose_thresholds_empty_attack_guard_disables_veto():
    thr = choose_thresholds(np.array([]), np.array([0.5]), np.array([3.0]))
    assert thr["veto_a"] is None
    assert thr["boost_a"] == pytest.approx(0.5 + ZONE_GAP)
    assert thr["boost_n"] == pytest.approx(3.0 + NLI_GAP)


def test_choose_thresholds_empty_benign_guard_disables_boost():
    thr = choose_thresholds(np.array([1.0, 2.0]), np.array([]), np.array([]))
    assert thr["veto_a"] == pytest.approx(1.0 - ZONE_GAP)
    assert thr["boost_a"] is None
    assert thr["boost_pre"] is None
    assert thr["boost_n"] is None


def test_choose_thresholds_no_reachable_row_uses_nli_gap():
    thr = choose_thresholds(np.array([]), np.array([-10.0, -2.0]), np.array([np.nan, np.nan]))
    assert thr["boost_a"] == pytest.approx(-2.0 + ZONE_GAP)
    assert thr["boost_pre"] == pytest.approx(BOOST_PRE)
    assert thr["boost_n"] == pytest.approx(NLI_GAP)


def test_choose_thresholds_rejects_mismatched_benign_lengths():
    with pytest.raises(ValueError):
        choose_thresholds(np.array([]), np.array([0.0, 1.0]), np.array([1.0]))


def test_text_fold_deterministic_in_range_and_varies():
    texts = [f"text-{i}" for i in range(20)]
    folds = [text_fold(t) for t in texts]
    assert folds == [text_fold(t) for t in texts]
    assert all(0 <= f < 5 for f in folds)
    assert len(set(folds)) > 1
    assert all(0 <= text_fold(t, 3) < 3 for t in texts)


def test_out_of_fold_logits_masks_outside_region_and_separates_labels():
    rng = np.random.default_rng(0)
    E = rng.normal(size=(200, 8))
    y = (E[:, 0] > 0).astype(int)
    folds = np.arange(200) % 5
    region = np.ones(200, dtype=bool)
    region[-20:] = False

    oof = out_of_fold_logits(E, y, folds, region)

    assert np.isnan(oof[~region]).all()
    assert np.isfinite(oof[region]).all()
    agree = (oof[region] > 0) == (y[region] == 1)
    assert agree.mean() > 0.9


def test_out_of_fold_logits_rejects_single_class_training_fold():
    rng = np.random.default_rng(0)
    E = rng.normal(size=(50, 8))
    folds = np.arange(50) % 5
    y = np.ones(50, dtype=int)
    y[folds == 0] = 0
    region = np.ones(50, dtype=bool)

    with pytest.raises(ValueError, match="one class"):
        out_of_fold_logits(E, y, folds, region)


def test_region_report_counts_fixes_and_breaks_by_source():
    p = np.array([0.9, 0.1, 0.9, 0.1])
    y = np.array([0, 1, 1, 0])
    new = np.array([0.1, 0.9, 0.1, 0.9])
    sources = ["s1", "s1", "s2", "s2"]

    report = region_report(p, y, sources, new)

    assert report["s1"]["false_alarms_removed"] == 1
    assert report["s1"]["misses_caught"] == 1
    assert report["s1"]["detections_lost"] == 0
    assert report["s1"]["new_false_alarms"] == 0
    assert report["s2"]["false_alarms_removed"] == 0
    assert report["s2"]["misses_caught"] == 0
    assert report["s2"]["detections_lost"] == 1
    assert report["s2"]["new_false_alarms"] == 1
    assert report["ALL"]["false_alarms_removed"] == 1
    assert report["ALL"]["misses_caught"] == 1
    assert report["ALL"]["detections_lost"] == 1
    assert report["ALL"]["new_false_alarms"] == 1