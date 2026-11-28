from __future__ import annotations

import numpy as np
import pytest

from app.security.similarity import override


def _sims(*pairs: tuple[float, float]) -> np.ndarray:
    return np.array(pairs, dtype=np.float32)


def test_rows_strictly_between_margins_keep_probability_exactly() -> None:
    p_ml = [0.42, 0.17]
    sims = _sims((0.75, 0.5), (0.625, 0.5))  # m = 0.25, 0.125
    result = override(
        p_ml,
        sims,
        veto_margin=0.0,
        veto_cap=0.3,
        boost_margin=0.5,
        boost_floor=0.8,
    )
    assert result == p_ml


def test_veto_lowers_high_probability_to_cap_but_does_not_raise_low_probability() -> None:
    p_ml = [0.9, 0.1]
    sims = _sims((0.5, 0.5), (0.25, 0.25))  # both m = 0.0
    result = override(
        p_ml,
        sims,
        veto_margin=0.25,
        veto_cap=0.3,
        boost_margin=None,
        boost_floor=0.8,
    )
    assert result == [0.3, 0.1]


def test_boost_raises_low_probability_to_floor_but_does_not_lower_high_probability() -> None:
    p_ml = [0.2, 0.97]
    sims = _sims((0.75, 0.25), (0.875, 0.125))  # m = 0.5, 0.75
    result = override(
        p_ml,
        sims,
        veto_margin=None,
        veto_cap=0.3,
        boost_margin=0.25,
        boost_floor=0.8,
    )
    assert result == [0.8, 0.97]


@pytest.mark.parametrize(
    ("sims_row", "p", "veto_margin", "boost_margin", "expected"),
    [
        ((0.75, 0.5), 0.9, 0.25, None, 0.3),   # m == veto_margin
        ((0.75, 0.25), 0.2, None, 0.5, 0.8),   # m == boost_margin
    ],
)
def test_boundary_equality_triggers_override(
    sims_row: tuple[float, float],
    p: float,
    veto_margin: float | None,
    boost_margin: float | None,
    expected: float,
) -> None:
    result = override(
        [p],
        _sims(sims_row),
        veto_margin=veto_margin,
        veto_cap=0.3,
        boost_margin=boost_margin,
        boost_floor=0.8,
    )
    assert result == [expected]


def test_veto_margin_none_disables_veto() -> None:
    sims = _sims((0.5, 0.5))  # m = 0.0
    result = override(
        [0.9],
        sims,
        veto_margin=None,
        veto_cap=0.3,
        boost_margin=None,
        boost_floor=0.8,
    )
    assert result == [0.9]


def test_boost_margin_none_disables_boost() -> None:
    sims = _sims((0.75, 0.25))  # m = 0.5
    result = override(
        [0.1],
        sims,
        veto_margin=None,
        veto_cap=0.3,
        boost_margin=None,
        boost_floor=0.8,
    )
    assert result == [0.1]


def test_both_margins_none_returns_p_ml_unchanged() -> None:
    p_ml = [0.2, 0.8, 0.5]
    sims = _sims((0.0, 1.0), (1.0, 0.0), (0.5, 0.5))
    result = override(
        p_ml,
        sims,
        veto_margin=None,
        veto_cap=0.3,
        boost_margin=None,
        boost_floor=0.8,
    )
    assert result == p_ml


def test_empty_input_returns_empty_list() -> None:
    sims = np.empty((0, 2), dtype=np.float32)
    result = override(
        [],
        sims,
        veto_margin=0.0,
        veto_cap=0.3,
        boost_margin=0.5,
        boost_floor=0.8,
    )
    assert result == []


def test_output_length_and_plain_float_types() -> None:
    p_ml = (0.1, 0.9, 0.5)
    sims = _sims((0.5, 0.5), (0.0, 1.0), (0.75, 0.25))
    result = override(
        p_ml,
        sims,
        veto_margin=0.0,
        veto_cap=0.3,
        boost_margin=0.5,
        boost_floor=0.8,
    )
    assert len(result) == len(p_ml)
    assert all(type(x) is float for x in result)