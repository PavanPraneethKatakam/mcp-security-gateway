from __future__ import annotations

import math

import numpy as np
import pytest

from app.security.similarity import SimilarityBank, fuse, fusion_features


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

# Unit vectors at known angles with the label the runtime bank would give them.
# cos(0)=1, cos(60)=0.5, cos(90)=0, cos(120)=-0.5, cos(180)=-1, cos(150)=-0.8660
_ANGLE_LABELS = (
    (0.0, 1),
    (60.0, 1),
    (90.0, 1),
    (120.0, 1),
    (180.0, 0),
    (150.0, 0),
)


def _unit(angle_degrees: float) -> np.ndarray:
    """2-D unit vector at ``angle_degrees`` as float32."""
    rad = math.radians(angle_degrees)
    return np.array([math.cos(rad), math.sin(rad)], dtype=np.float32)


def _build_bank() -> SimilarityBank:
    embeddings = np.stack([_unit(a) for a, _ in _ANGLE_LABELS]).astype(np.float32)
    labels = np.array([label for _, label in _ANGLE_LABELS], dtype=np.int8)
    return SimilarityBank(embeddings, labels)


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


# ---------------------------------------------------------------------------
# SimilarityBank constructor
# ---------------------------------------------------------------------------


def test_constructor_accepts_contract_dtypes_and_answers_queries():
    embeddings = np.stack([_unit(0.0), _unit(180.0)]).astype(np.float32)
    labels = np.array([1, 0], dtype=np.int8)

    bank = SimilarityBank(embeddings, labels)

    out = bank.features(_unit(0.0).reshape(1, 2), 1)
    assert out.shape == (1, 2)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[0, 0], 1.0, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(out[0, 1], -1.0, rtol=0.0, atol=1e-6)


# ---------------------------------------------------------------------------
# SimilarityBank.features: top-k means
# ---------------------------------------------------------------------------


def test_features_top1_and_top2_means_on_known_angles():
    bank = _build_bank()
    query = _unit(0.0).reshape(1, 2)

    # Label-1 sims: [1.0, 0.5, 0.0, -0.5]; label-0 sims: [-1.0, -0.8660]
    f1 = bank.features(query, 1)
    assert f1.shape == (1, 2)
    assert f1.dtype == np.float32
    np.testing.assert_allclose(f1[0, 0], 1.0, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(f1[0, 1], math.cos(math.radians(150.0)), rtol=0.0, atol=1e-6)

    f2 = bank.features(query, 2)
    assert f2.shape == (1, 2)
    assert f2.dtype == np.float32
    np.testing.assert_allclose(f2[0, 0], (1.0 + 0.5) / 2.0, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(
        f2[0, 1],
        (-1.0 + math.cos(math.radians(150.0))) / 2.0,
        rtol=0.0,
        atol=1e-6,
    )


def test_features_k_larger_than_label_rows_is_capped():
    bank = _build_bank()
    query = _unit(0.0).reshape(1, 2)

    # Label 1 has 4 rows, label 0 has 2 rows: k=10 must average all of them.
    out = bank.features(query, 10)

    np.testing.assert_allclose(
        out[0, 0], (1.0 + 0.5 + 0.0 - 0.5) / 4.0, rtol=0.0, atol=1e-6
    )
    np.testing.assert_allclose(
        out[0, 1],
        (-1.0 + math.cos(math.radians(150.0))) / 2.0,
        rtol=0.0,
        atol=1e-6,
    )


def test_features_label_without_rows_gives_zero():
    embeddings = np.stack([_unit(0.0), _unit(60.0)]).astype(np.float32)
    labels = np.array([1, 1], dtype=np.int8)
    bank = SimilarityBank(embeddings, labels)

    out = bank.features(_unit(0.0).reshape(1, 2), 1)

    assert out.shape == (1, 2)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[0, 0], 1.0, rtol=0.0, atol=1e-6)
    assert float(out[0, 1]) == 0.0


def test_features_shape_and_dtype_for_multiple_queries():
    bank = _build_bank()
    queries = np.stack([_unit(0.0), _unit(90.0), _unit(200.0)]).astype(np.float32)

    out = bank.features(queries, 2)

    assert out.shape == (3, 2)
    assert out.dtype == np.float32


# ---------------------------------------------------------------------------
# SimilarityBank.save / load
# ---------------------------------------------------------------------------


def test_save_load_round_trip(tmp_path):
    bank = _build_bank()
    path = tmp_path / "bank.npz"

    bank.save(path)
    assert path.exists()

    # embeddings are persisted as float16
    with np.load(path, allow_pickle=False) as stored:
        assert stored["embeddings"].dtype == np.float16
        assert stored["embeddings"].shape == bank.embeddings.shape
        assert stored["labels"].shape == bank.labels.shape

    reloaded = SimilarityBank.load(path)

    assert reloaded.embeddings.shape == bank.embeddings.shape
    assert reloaded.embeddings.dtype == np.float32
    assert reloaded.labels.shape == bank.labels.shape
    assert np.issubdtype(reloaded.labels.dtype, np.integer)
    np.testing.assert_array_equal(reloaded.labels, bank.labels)

    # float16 has ~3 decimal digits of precision
    np.testing.assert_allclose(reloaded.embeddings, bank.embeddings, rtol=0.0, atol=1e-3)

    query = _unit(0.0).reshape(1, 2)
    np.testing.assert_allclose(
        reloaded.features(query, 3), bank.features(query, 3), rtol=0.0, atol=1e-3
    )


def test_load_uses_allow_pickle_false(tmp_path):
    path = tmp_path / "evil.npz"
    np.savez(
        path,
        embeddings=np.array([{"not": "a float"}], dtype=object),
        labels=np.array([0], dtype=np.int8),
    )

    with pytest.raises(ValueError):
        SimilarityBank.load(path)


# ---------------------------------------------------------------------------
# fusion_features
# ---------------------------------------------------------------------------


def test_fusion_features_clips_probabilities_to_logit_bounds():
    p = [0.0, 1.0]
    sims = np.array([[0.25, -0.5], [0.75, 0.125]], dtype=np.float32)

    out = fusion_features(p, sims)

    lo = _logit(1e-4)
    hi = _logit(1.0 - 1e-4)
    np.testing.assert_allclose(out[0, 0], lo, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out[1, 0], hi, rtol=1e-5, atol=1e-5)


def test_fusion_features_shape_dtype_and_passthrough():
    p = [0.1, 0.9, 0.5]
    sims = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float32)

    out = fusion_features(p, sims)

    assert out.shape == (3, 3)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out[:, 1], sims[:, 0])
    np.testing.assert_array_equal(out[:, 2], sims[:, 1])
    np.testing.assert_allclose(
        out[:, 0], np.array([_logit(v) for v in p], dtype=np.float32), rtol=1e-5
    )


# ---------------------------------------------------------------------------
# fuse
# ---------------------------------------------------------------------------


def test_fuse_matches_hand_computed_sigmoid():
    features = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    weights = [0.5, -0.25, 0.75]
    bias = 0.1

    out = fuse(features, weights, bias)

    assert isinstance(out, list)
    assert len(out) == 2
    for value in out:
        assert isinstance(value, float)
        assert not isinstance(value, np.floating)

    z0 = 0.5 * 1.0 + (-0.25) * 2.0 + 0.75 * 3.0 + 0.1  # 2.35
    z1 = 0.5 * 0.0 + (-0.25) * 0.0 + 0.75 * 0.0 + 0.1  # 0.1
    expected = [1.0 / (1.0 + math.exp(-z0)), 1.0 / (1.0 + math.exp(-z1))]

    assert out[0] == pytest.approx(expected[0], rel=1e-6, abs=1e-7)
    assert out[1] == pytest.approx(expected[1], rel=1e-6, abs=1e-7)
