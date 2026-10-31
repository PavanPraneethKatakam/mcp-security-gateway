from __future__ import annotations

import numpy as np
import pytest

from app.security.similarity import LinearProbe


def test_logits_matches_hand_computed_values_and_dtype_shape():
    probe = LinearProbe(np.array([2.0, -1.0], dtype=np.float32), 0.5)
    E = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [-1.0, 0.5],
        ],
        dtype=np.float32,
    )

    out = probe.logits(E)
    expected = np.array([0.5, 2.5, -2.0], dtype=np.float32)

    np.testing.assert_allclose(out, expected, atol=1e-6, rtol=0)
    assert out.dtype == np.float32
    assert out.shape == (3,)


def test_zero_rows_give_exactly_bias():
    probe = LinearProbe(np.array([1.5, -3.0], dtype=np.float32), 0.25)
    E = np.zeros((2, 2), dtype=np.float32)

    out = probe.logits(E)
    expected = np.full((2,), np.float32(probe.bias), dtype=np.float32)

    np.testing.assert_array_equal(out, expected)
    assert np.all(out == np.float32(probe.bias))


def test_save_load_round_trip(tmp_path):
    weights = np.array([1.0, -2.0, 0.5], dtype=np.float32)
    probe = LinearProbe(weights, 0.25)
    path = tmp_path / "probe.npz"

    probe.save(path)
    loaded = LinearProbe.load(path)

    assert loaded.weights.dtype == np.float32
    np.testing.assert_array_equal(loaded.weights, probe.weights)
    assert loaded.bias == probe.bias

    E = np.array(
        [
            [1.0, 2.0, 3.0],
            [-1.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(loaded.logits(E), probe.logits(E))


def test_save_writes_exactly_expected_keys_and_float32_dtypes(tmp_path):
    probe = LinearProbe(np.array([1.0, -2.0], dtype=np.float32), 0.125)
    path = tmp_path / "probe.npz"

    probe.save(path)

    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {"weights", "bias"}
        assert data["weights"].dtype == np.float32
        assert data["bias"].dtype == np.float32
        assert data["bias"].shape == (1,)


def test_load_rejects_object_array_weights(tmp_path):
    path = tmp_path / "object_weights.npz"
    np.savez(
        path,
        weights=np.array([1.0], dtype=object),
        bias=np.array([0.0], dtype=np.float32),
    )

    with pytest.raises(ValueError):
        LinearProbe.load(path)