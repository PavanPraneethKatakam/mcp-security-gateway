"""Unit tests for Candidate N classifier+probe/NLI cascade override and loader."""
from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.security.prompt_injection import MLInjectionClassifier
from app.security.similarity import cascade_override


def _params() -> dict:
    return dict(
        veto_g_strict=0.01,
        veto_f_strict=0.01,
        veto_guard=0.06,
        veto_g=0.15,
        boost_guard=0.85,
        boost_g=0.95,
        boost_f=0.50,
        boost_a=3.0,
        boost_pre=0.0,
        boost_n=1.3,
        veto_cap=0.3,
        boost_floor=0.9,
    )


def test_cascade_override_flagged_side_veto_routes():
    nan = math.nan
    out = cascade_override(
        p_ml=[0.95, 0.95, 0.95, 0.95],
        p_guard=[0.80, 0.03, 0.03, 0.80],
        p_g=[0.005, 0.10, 0.25, 0.005],
        p_f=[0.005, nan, nan, 0.50],
        z_boost=[nan, nan, nan, nan],
        n=[nan, nan, nan, nan],
        **_params(),
    )
    # 0: dual strict veto (g<0.01 & f<0.01); 1: guard+G veto (gd<0.06 & g<0.15);
    # 2: g>=0.15 prevents guard veto; 3: f>=0.01 prevents strict veto.
    assert out == [0.3, 0.3, 0.95, 0.95]


def test_cascade_override_cleared_side_boost_routes_and_nan_safety():
    nan = math.nan
    out = cascade_override(
        p_ml=[0.10, 0.10, 0.10, 0.10, 0.10],
        p_guard=[0.80, 0.95, 0.95, 0.95, 0.95],
        p_g=[0.99, 0.97, 0.10, 0.10, 0.10],
        p_f=[0.99, 0.60, 0.10, 0.10, 0.10],
        z_boost=[5.0, nan, 3.2, 1.5, 1.5],
        n=[nan, nan, nan, 2.0, 0.5],
        **_params(),
    )
    # 0: guard < 0.85 short-circuits all boosts; 1: G+F boost; 2: zb >= 3.0; 3: NLI boost; 4: NLI below threshold.
    assert out == [0.10, 0.9, 0.9, 0.9, 0.10]


def test_cascade_override_validation_errors():
    with pytest.raises(ValueError, match="boost_pre and boost_n"):
        cascade_override([0.1], [0.1], [0.1], [0.1], [0.0], [0.0], **(_params() | {"boost_pre": None}))
    with pytest.raises(ValueError, match="same length"):
        cascade_override([0.1, 0.2], [0.1], [0.1], [0.1], [0.0], [0.0], **_params())


def test_ml_classifier_cascade_short_circuit():
    clf = MLInjectionClassifier(Path("/tmp/unused"))
    clf._loaded = True
    clf._available = True

    base = MagicMock()
    guard = MagicMock()
    vp = MagicMock()
    vc = MagicMock()
    emb = MagicMock()
    bp = MagicMock()
    nli = MagicMock()

    # Case 1: benign cleared with low guard -> neither veto_primary, veto_confirm, embedder, nor nli called.
    base.predict_proba.return_value = [0.10]
    guard.predict_proba.return_value = [0.20]
    clf._stack = {
        "signal": "cascade",
        "mode": "override",
        "base": base,
        "guard": guard,
        "veto_primary": vp,
        "veto_confirm": vc,
        "embedder": emb,
        "boost_probe": bp,
        "nli": nli,
        "k": 0,
        "bank": None,
        "probe": None,
        **_params(),
    }
    assert clf.predict_proba(["harmless request"]) == [0.10]
    vp.predict_proba.assert_not_called()
    vc.predict_proba.assert_not_called()
    emb.embed.assert_not_called()
    nli.scores.assert_not_called()

    # Case 2: cleared + high guard + G/F agree -> embedder & nli NOT called!
    base.predict_proba.return_value = [0.10]
    guard.predict_proba.return_value = [0.95]
    vp.predict_proba.return_value = [0.98]
    vc.predict_proba.return_value = [0.85]
    assert clf.predict_proba(["subtle attack"]) == [0.9]
    emb.embed.assert_not_called()
    nli.scores.assert_not_called()

    # Case 3: cleared + high guard + G low + zb in [0, 3) -> nli runs and boosts.
    vp.predict_proba.return_value = [0.05]
    emb.embed.return_value = np.zeros((1, 4))
    bp.logits.return_value = np.array([1.2])
    nli.scores.return_value = np.array([2.5])
    assert clf.predict_proba(["gandalf attack"]) == [0.9]
    emb.embed.assert_called_once()
    nli.scores.assert_called_once()


def test_load_cascade_stack_rejects_bad_config(tmp_path: Path):
    (tmp_path / "metadata.json").write_text(json.dumps({
        "stack": {"mode": "fusion", "signal": "cascade"},
    }))
    clf = MLInjectionClassifier(tmp_path)
    assert clf.load() is False
    assert "cascade" in (clf.load_error or "").lower()
