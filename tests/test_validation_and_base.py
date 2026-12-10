"""Tests for input validation, immutability, unsorted handling, and base classes."""

import numpy as np
import pytest

from smoothkit import (
    SavitzkyGolay,
    SmoothingResult,
    WhittakerSmoother,
    savgol,
)
from smoothkit._validation import build_difference_matrix, check_uniform_spacing, validate_1d_xy


def test_validate_1d_immutability_and_unsorted():
    x = np.array([3.0, 1.0, 2.0, 0.0])
    y = np.array([9.0, 1.0, 4.0, 0.0])
    x_copy, y_copy = x.copy(), y.copy()

    val = validate_1d_xy(x, y, sort_x=True)
    assert np.array_equal(x, x_copy)
    assert np.array_equal(y, y_copy)
    assert np.array_equal(val.x, [0.0, 1.0, 2.0, 3.0])
    assert np.array_equal(val.y[val.inv_order], y)


def test_validate_1d_errors():
    with pytest.raises(ValueError, match="Length mismatch"):
        validate_1d_xy([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="finite"):
        validate_1d_xy([1.0, np.nan], [1.0, 2.0])
    with pytest.raises(ValueError, match="non-negative"):
        validate_1d_xy([1.0, 2.0], [1.0, 2.0], weights=[-1.0, 1.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_1d_xy([0.0, 1.0, 1.0], [1.0, 2.0, 3.0], require_strictly_increasing=True)
    with pytest.raises(ValueError, match="allow_nan=False"):
        validate_1d_xy([0.0, 1.0], [1.0, np.nan], allow_nan=False)


def test_build_difference_matrix_nonuniform_nullspace():
    x = np.array([0.0, 0.2, 0.7, 1.5, 2.1, 3.8, 4.0])
    D2 = build_difference_matrix(x.size, order=2, x=x)
    # Any linear function a + b*x must be in the null space of D2
    y_lin = 2.5 - 1.7 * x
    assert np.allclose(D2 @ y_lin, 0.0, atol=1e-12)

    D3 = build_difference_matrix(x.size, order=3, x=x)
    y_quad = 1.0 - 2.0 * x + 0.5 * x ** 2
    assert np.allclose(D3 @ y_quad, 0.0, atol=1e-11)


def test_estimator_params_and_confidence_band():
    est = SavitzkyGolay(window_length=9, polyorder=2)
    params = est.get_params()
    assert params["window_length"] == 9
    assert params["polyorder"] == 2
    est.set_params(window_length=13)
    assert est.window_length == 13

    with pytest.raises(ValueError, match="Invalid parameter"):
        est.set_params(nonexistent=1)
    with pytest.raises(RuntimeError, match="not fitted"):
        WhittakerSmoother().predict([1.0])

    x = np.linspace(0, 5, 50)
    y = np.sin(x) + 0.05 * np.cos(20 * x)
    res = savgol(x, y, window_length=11, polyorder=3, return_result=True)
    assert isinstance(res, SmoothingResult)
    lo, hi = res.confidence_band(alpha=0.05)
    assert np.all(hi >= res.y_smooth)
    assert np.all(res.y_smooth >= lo)


def test_unsorted_roundtrip_savgol():
    rng = np.random.default_rng(5)
    x = rng.permutation(np.linspace(0.0, 4.0, 40))
    y = 2.0 * x ** 2 - 3.0 * x + 1.0
    y_hat = savgol(x, y, window_length=7, polyorder=2)
    assert np.allclose(y_hat, y, atol=1e-10)
    is_uni, _ = check_uniform_spacing(x)
    assert not is_uni
