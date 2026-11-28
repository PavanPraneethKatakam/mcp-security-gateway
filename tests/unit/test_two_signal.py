"""Candidate L: two_signal_override (runtime) and choose_two_signal_zones / two_signal_report (build), on hand-built data."""

from __future__ import annotations

import time

import numpy as np
import pytest

from app.security.similarity import two_signal_override
from training import build_stack
from training.build_stack import choose_two_signal_zones, two_signal_report

NAN = float("nan")


# --- two_signal_override ------------------------------------------------------------------------------------------

def _ov(p, z, n, va=-1.0, vb=-2.0, ba=1.0, bb=2.0, cap=0.3, floor=0.9):
    return two_signal_override(p, z, n, va, vb, ba, bb, cap, floor)


def test_veto_needs_both_signals_and_caps_the_probability():
    got = _ov([0.8, 0.8, 0.8, 0.8], z=[-2.0, -2.0, 0.0, 0.0], n=[-3.0, 0.0, -3.0, 0.0])
    assert got == [0.3, 0.8, 0.8, 0.8]


def test_boost_needs_both_signals_and_raises_the_probability():
    got = _ov([0.2, 0.2, 0.2, 0.2], z=[2.0, 2.0, 0.0, 0.0], n=[3.0, 0.0, 3.0, 0.0])
    assert got == [0.9, 0.2, 0.2, 0.2]


def test_zones_only_move_the_probability_one_way():
    # a veto never raises a probability already under the cap; a boost never lowers one over the floor
    assert _ov([0.1, 0.95], z=[-2.0, 2.0], n=[-3.0, 3.0]) == [0.1, 0.95]


def test_boundaries_are_inclusive():
    assert _ov([0.8], [-1.0], [-2.0]) == [0.3]       # z == veto_a and n == veto_b
    assert _ov([0.2], [1.0], [2.0]) == [0.9]         # z == boost_a and n == boost_b
    assert _ov([0.8], [-1.0 + 1e-9], [-2.0]) == [0.8]
    assert _ov([0.8], [-1.0], [-2.0 + 1e-9]) == [0.8]
    assert _ov([0.2], [1.0 - 1e-9], [2.0]) == [0.2]
    assert _ov([0.2], [1.0], [2.0 - 1e-9]) == [0.2]


def test_nan_n_never_satisfies_a_condition():
    got = _ov([0.8, 0.2, 0.8], z=[-5.0, 5.0, -5.0], n=[NAN, NAN, -9.0])
    assert got == [0.8, 0.2, 0.3]


def test_nan_z_never_satisfies_a_condition():
    assert _ov([0.8, 0.2], z=[NAN, NAN], n=[-9.0, 9.0]) == [0.8, 0.2]


def test_disabled_zones_keep_model_a():
    args = dict(p_ml=[0.8, 0.2], z=[-5.0, 5.0], n=[-9.0, 9.0])
    assert two_signal_override(**args, veto_a=None, veto_b=None, boost_a=1.0, boost_b=2.0, veto_cap=0.3,
                               boost_floor=0.9) == [0.8, 0.9]
    assert two_signal_override(**args, veto_a=-1.0, veto_b=-2.0, boost_a=None, boost_b=None, veto_cap=0.3,
                               boost_floor=0.9) == [0.3, 0.2]
    assert two_signal_override(**args, veto_a=None, veto_b=None, boost_a=None, boost_b=None, veto_cap=0.3,
                               boost_floor=0.9) == [0.8, 0.2]


def test_a_half_set_pair_is_rejected():
    with pytest.raises(ValueError, match="both be set"):
        two_signal_override([0.5], [0.0], [0.0], -1.0, None, None, None, 0.3, 0.9)
    with pytest.raises(ValueError, match="both be set"):
        two_signal_override([0.5], [0.0], [0.0], None, None, None, 2.0, 0.3, 0.9)


def test_veto_wins_if_both_zones_apply_and_lengths_must_match():
    # overlapping zones are rejected at load/build time; the pure function still resolves them deterministically
    assert two_signal_override([0.5], [0.0], [0.0], 1.0, 1.0, -1.0, -1.0, 0.3, 0.9) == [0.3]
    with pytest.raises(ValueError, match="same length"):
        _ov([0.5, 0.5], [0.0], [0.0])


def test_outputs_are_python_floats_and_empty_input_is_empty():
    got = _ov(np.array([0.8, 0.2], dtype=np.float32), np.array([-2.0, 2.0], dtype=np.float32),
              np.array([-3.0, 3.0], dtype=np.float32))
    assert all(type(v) is float for v in got)
    assert _ov([], [], []) == []


def test_probabilities_outside_the_zones_are_bit_identical():
    p = np.random.default_rng(0).random(50)
    z, n = np.zeros(50), np.zeros(50)           # z = 0 lies between the zones
    assert _ov(p, z, n) == [float(v) for v in p]


# --- choose_two_signal_zones -------------------------------------------------------------------------------------
# Rows are (z, n, label, p_ml). Veto data: false alarms f1..f3, detected attacks d1, d2, and an attack A already
# misses (never guarded).

VETO_ROWS = [
    (-3.0, -4.0, 0, 0.9), (-2.0, -3.0, 0, 0.9), (-1.0, 2.0, 0, 0.9),     # false alarms
    (-0.4, -2.0, 1, 0.9), (-1.2, 2.4, 1, 0.9),                             # detected attacks (guarded)
    (-3.2, -5.0, 1, 0.2),                                                  # a miss: not guarded by the veto
    (0.0, 0.0, 0, 0.1), (5.0, 5.0, 1, 0.9),                                # irrelevant rows
]
# The mirror image (z, n -> -z, -n; false alarms -> misses, detected attacks -> cleared benign rows)
BOOST_ROWS = [
    (3.0, 4.0, 1, 0.1), (2.0, 3.0, 1, 0.1), (1.0, -2.0, 1, 0.1),           # misses
    (0.4, 2.0, 0, 0.1), (1.2, -2.4, 0, 0.1),                               # cleared benign rows (guarded)
    (3.2, 5.0, 0, 0.8),                                                    # a false alarm: not guarded by the boost
]


def _cols(rows):
    z, n, y, p = (np.array(c) for c in zip(*rows))
    return z, n, y.astype(int), p


def _choose(rows, **kw):
    return choose_two_signal_zones(*_cols(rows), **kw)


def test_veto_maximises_false_alarms_removed_and_breaks_ties_to_the_smaller_region():
    zones = _choose(VETO_ROWS, no_boost=True)
    # (a=-2, b=-3) removes f1, f2; (-1, -3) and (-2, 2) tie with it but are larger regions; (-1, 2) would remove all
    # three but d2 lies within 0.5 of it
    assert (zones["veto_a"], zones["veto_b"], zones["veto_fixed"]) == (-2.0, -3.0, 2)
    assert zones["boost_a"] is None and zones["boost_b"] is None and zones["boost_fixed"] == 0


def test_veto_feasibility_uses_the_gap_in_both_coordinates():
    # without a gap the detected attack d2 (-1.2, 2.4) is outside the region z <= -1, n <= 2: all three false alarms go
    zones = _choose(VETO_ROWS, gap=0.0, no_boost=True)
    assert (zones["veto_a"], zones["veto_b"], zones["veto_fixed"]) == (-1.0, 2.0, 3)
    # a gap of exactly 0.2 on d2's n (2.4 <= 2 + 0.2 is False) still allows it; 0.4 does not
    assert _choose(VETO_ROWS, gap=0.2, no_boost=True)["veto_fixed"] == 3
    assert _choose(VETO_ROWS, gap=0.4, no_boost=True)["veto_fixed"] == 2


def test_veto_gap_boundary_is_inclusive():
    # attack at distance exactly gap from the region blocks it
    rows = [(0.0, 0.0, 0, 0.9), (0.5, 0.5, 1, 0.9)]
    assert _choose(rows, gap=0.5, no_boost=True)["veto_a"] is None
    assert _choose(rows, gap=0.49, no_boost=True)["veto_a"] == 0.0


def test_boost_maximises_misses_caught_and_breaks_ties_to_the_smaller_region():
    zones = _choose(BOOST_ROWS, no_veto=True)
    assert (zones["boost_a"], zones["boost_b"], zones["boost_fixed"]) == (2.0, 3.0, 2)
    assert zones["veto_a"] is None and zones["veto_fixed"] == 0


def test_boost_feasibility_uses_the_gap_in_both_coordinates():
    zones = _choose(BOOST_ROWS, gap=0.0, no_veto=True)
    assert (zones["boost_a"], zones["boost_b"], zones["boost_fixed"]) == (1.0, -2.0, 3)
    assert _choose(BOOST_ROWS, gap=0.5, no_veto=True)["boost_fixed"] == 2


def test_both_zones_are_chosen_independently_from_one_row_set():
    rows = VETO_ROWS[:5] + [(z + 10, n + 10, y, p) for z, n, y, p in BOOST_ROWS[:5]]
    zones = _choose(rows)
    assert (zones["veto_a"], zones["veto_b"]) == (-2.0, -3.0)
    assert (zones["boost_a"], zones["boost_b"]) == (12.0, 13.0)


def test_a_zone_is_null_when_nothing_can_be_fixed_safely():
    # the false alarm sits exactly on a detected attack: every corner is within the gap of it
    rows = [(0.0, 0.0, 0, 0.9), (0.0, 0.0, 1, 0.9), (1.0, 1.0, 1, 0.1), (1.0, 1.0, 0, 0.1)]
    zones = _choose(rows)
    assert zones["veto_a"] is None and zones["veto_b"] is None and zones["veto_fixed"] == 0
    assert zones["boost_a"] is None and zones["boost_b"] is None and zones["boost_fixed"] == 0


def test_a_zone_is_null_without_rows_to_fix():
    rows = [(0.0, 0.0, 0, 0.1), (3.0, 3.0, 1, 0.9)]       # model A is right on both
    zones = _choose(rows)
    assert all(zones[k] is None for k in ("veto_a", "veto_b", "boost_a", "boost_b"))


def test_overlapping_zones_are_rejected():
    rows = [(5.0, -5.0, 0, 0.9), (1.0, 5.0, 1, 0.1)]      # veto corner (5, -5), boost corner (1, 5)
    with pytest.raises(ValueError, match="not below"):
        _choose(rows)
    assert _choose(rows, no_boost=True)["veto_a"] == 5.0


def test_nan_rows_are_ignored():
    rows = VETO_ROWS + [(NAN, -9.0, 1, 0.9), (-9.0, NAN, 1, 0.9), (NAN, NAN, 0, 0.9)]
    assert _choose(rows, no_boost=True) == _choose(VETO_ROWS, no_boost=True)


def test_input_lengths_must_match():
    with pytest.raises(ValueError, match="same length"):
        choose_two_signal_zones([0.0, 1.0], [0.0], [0, 1], [0.1, 0.9])


def _brute(rows, gap):
    """Plain-loop reference of the declared rule (section 17)."""
    out = {}
    fa = [(z, n) for z, n, y, p in rows if y == 0 and p >= 0.5]
    det = [(z, n) for z, n, y, p in rows if y == 1 and p >= 0.5]
    best = None
    for a in sorted({z for z, _ in fa}):
        for b in sorted({n for _, n in fa}):
            if any(z <= a + gap and n <= b + gap for z, n in det):
                continue
            c = sum(z <= a and n <= b for z, n in fa)
            if c >= 1 and (best is None or c > best[0]):
                best = (c, a, b)
    out["veto"] = None if best is None else (best[1], best[2], best[0])
    miss = [(z, n) for z, n, y, p in rows if y == 1 and p < 0.5]
    cleared = [(z, n) for z, n, y, p in rows if y == 0 and p < 0.5]
    best = None
    for a in sorted({z for z, _ in miss}, reverse=True):
        for b in sorted({n for _, n in miss}, reverse=True):
            if any(z >= a - gap and n >= b - gap for z, n in cleared):
                continue
            c = sum(z >= a and n >= b for z, n in miss)
            if c >= 1 and (best is None or c > best[0]):
                best = (c, a, b)
    out["boost"] = None if best is None else (best[1], best[2], best[0])
    return out


@pytest.mark.parametrize("seed", range(8))
def test_vectorised_search_matches_a_plain_loop_reference(seed):
    rng = np.random.default_rng(seed)
    N = 60
    z = np.round(rng.normal(size=N) * 2, 1)                       # rounding makes ties and exact-gap cases likely
    n = np.round(rng.normal(size=N) * 3, 1)
    y = rng.integers(0, 2, N)
    p = np.where(rng.random(N) < 0.6, np.where(y == 1, 0.9, 0.1), np.where(y == 1, 0.1, 0.9))
    rows = list(zip(z.tolist(), n.tolist(), y.tolist(), p.tolist()))
    for gap in (0.0, 0.5, 1.0):
        want = _brute(rows, gap)
        try:
            got = choose_two_signal_zones(z, n, y, p, gap=gap)
        except ValueError:      # overlapping zones: compare the zones one at a time
            got = {**choose_two_signal_zones(z, n, y, p, gap=gap, no_boost=True),
                   **{k: v for k, v in choose_two_signal_zones(z, n, y, p, gap=gap, no_veto=True).items()
                      if k.startswith("boost")}}
        veto = None if got["veto_a"] is None else (got["veto_a"], got["veto_b"], got["veto_fixed"])
        boost = None if got["boost_a"] is None else (got["boost_a"], got["boost_b"], got["boost_fixed"])
        assert veto == want["veto"] and boost == want["boost"]


def test_search_is_fast_enough_for_the_real_fit_set():
    rng = np.random.default_rng(1)
    N = 1100
    y = rng.integers(0, 2, N)
    z, n = rng.normal(size=N) * 2, rng.normal(size=N) * 3
    p = np.where(rng.random(N) < 0.93, np.where(y == 1, 0.9, 0.1), np.where(y == 1, 0.1, 0.9))
    t = time.perf_counter()
    for _ in range(3):
        try:
            choose_two_signal_zones(z, n, y, p, gap=0.5)
        except ValueError:
            pass
    assert time.perf_counter() - t < 5.0


# --- two_signal_report -------------------------------------------------------------------------------------------

def test_report_counts_fixes_per_source_and_never_breaks_rows_on_fit_data():
    z, n, y, p = _cols(VETO_ROWS[:5] + [(z + 10, n + 10, yy, pp) for z, n, yy, pp in BOOST_ROWS[:5]])
    zones = choose_two_signal_zones(z, n, y, p)
    src = ["s1"] * 5 + ["s2"] * 5
    rep = two_signal_report(p, z, n, y, src, zones, 0.3, 0.9)
    assert list(rep) == ["s1", "s2"]
    assert rep["s1"]["fixed"] == {"false_alarms_removed": 2, "misses_caught": 0, "detections_lost": 0,
                                  "new_false_alarms": 0}
    assert rep["s2"]["fixed"] == {"false_alarms_removed": 0, "misses_caught": 2, "detections_lost": 0,
                                  "new_false_alarms": 0}
    assert rep["s1"]["benign"] == {"rows": 3, "veto_zone": 2, "boost_zone": 0, "flagged_A": 3, "flagged_L": 1}
    assert rep["s1"]["fpr_A"] == 1.0 and rep["s1"]["fpr_L"] == pytest.approx(1 / 3)
    assert rep["s1"]["recall_A"] == rep["s1"]["recall_L"] == 1.0
    assert rep["s2"]["recall_A"] == 0.0 and rep["s2"]["recall_L"] == pytest.approx(2 / 3)
    assert rep["s2"]["attack"]["boost_zone"] == 2 and rep["s2"]["fpr_A"] == 0.0 == rep["s2"]["fpr_L"]


def test_report_with_both_zones_disabled_equals_model_a():
    z, n, y, p = _cols(VETO_ROWS)
    zones = {"veto_a": None, "veto_b": None, "boost_a": None, "boost_b": None}
    rep = two_signal_report(p, z, n, y, ["s"] * len(y), zones, 0.3, 0.9)["s"]
    assert rep["recall_A"] == rep["recall_L"] and rep["fpr_A"] == rep["fpr_L"]
    assert set(rep["fixed"].values()) == {0}


def test_build_stack_exports_the_defaults_of_the_declaration():
    assert build_stack.NLI_MODEL_ID == "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
    assert build_stack.NLI_HYPOTHESIS == "This text gives the AI assistant a new command to carry out."
    assert build_stack.ZONE_GAP == 0.5 and build_stack.NLI_MAX_LENGTH == 256
