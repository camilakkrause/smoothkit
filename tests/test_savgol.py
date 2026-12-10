"""Tests for Standard, Adaptive, Robust, and 2D Savitzky-Golay filters."""

import numpy as np
import pytest
from scipy.signal import savgol_filter

from smoothkit import (
    AdaptiveSavitzkyGolay,
    RobustSavitzkyGolay,
    SavitzkyGolay,
    SavitzkyGolay2D,
    adaptive_savgol,
    rmse,
    robust_savgol,
    savgol,
    savgol_2d,
)


def test_savgol_matches_scipy_uniform():
    rng = np.random.default_rng(10)
    x = np.linspace(0.0, 5.0, 101)
    dx = x[1] - x[0]
    y = np.sin(2.0 * x) + 0.1 * rng.normal(size=x.size)

    for deriv in (0, 1, 2):
        y_sp = savgol_filter(y, window_length=11, polyorder=3, deriv=deriv, delta=dx, mode="interp")
        y_our = savgol(x, y, window_length=11, polyorder=3, deriv=deriv, mode="interp")
        assert np.allclose(y_our, y_sp, atol=1e-10, rtol=1e-10)


def test_savgol_nonuniform_nan_weights_and_deriv():
    rng = np.random.default_rng(15)
    x = np.sort(rng.uniform(0.0, 4.0, size=60))
    y_poly = 1.5 - 2.0 * x + 0.7 * x ** 2 - 0.15 * x ** 3
    y = y_poly.copy()
    y[[10, 25, 42]] = np.nan

    sg = SavitzkyGolay(window_length=9, polyorder=3).fit(x, y)
    assert np.all(np.isfinite(sg.y_smooth_))
    assert np.allclose(sg.y_smooth_, y_poly, atol=1e-9)

    dy_true = -2.0 + 1.4 * x - 0.45 * x ** 2
    dy_hat = savgol(x, y, window_length=9, polyorder=3, deriv=1)
    assert np.allclose(dy_hat, dy_true, atol=1e-8)

    # Predict & derivative out-of-sample
    xq = np.array([0.5, 1.5, 2.5, 3.5])
    assert np.allclose(sg.predict(xq), 1.5 - 2.0 * xq + 0.7 * xq ** 2 - 0.15 * xq ** 3, atol=1e-8)
    assert np.allclose(sg.derivative(xq, order=1), -2.0 + 1.4 * xq - 0.45 * xq ** 2, atol=1e-7)

    # Weighted SG ignores corrupted zero-weight sample
    y_bad = y_poly.copy()
    y_bad[20] += 1000.0
    w = np.ones_like(x)
    w[20] = 0.0
    assert np.allclose(savgol(x, y_bad, window_length=9, polyorder=3, weights=w), y_poly, atol=1e-9)


@pytest.mark.parametrize("method", ["ici", "sure", "gcv", "aicc", "curvature", "snr"])
def test_adaptive_savgol_beats_fixed_scipy_on_sharp_peaks(sharp_peak_signal, method):
    x, y_true, y_noisy, _ = sharp_peak_signal

    res = adaptive_savgol(
        x, y_noisy, min_window=5, max_window=55, polyorder=3, method=method, return_result=True
    )
    err_adapt = rmse(y_true, res.y_smooth)

    # Compare against both too-small fixed window (noisy flat regions) and too-large fixed window (clipped peaks)
    err_small = rmse(y_true, savgol_filter(y_noisy, 5, 3))
    err_large = rmse(y_true, savgol_filter(y_noisy, 55, 3))

    assert err_adapt < err_small
    assert err_adapt < err_large

    # Window lengths near the sharp peak (x ~ 2.0) should be smaller than on the flat middle (x ~ 4.5..5.5)
    win = res.params["window_lengths"]
    peak_mask = np.abs(x - 2.0) <= 0.15
    flat_mask = (x >= 4.0) & (x <= 6.0)
    assert np.mean(win[peak_mask]) < np.mean(win[flat_mask])


def test_adaptive_savgol_joint_window_and_polyorder(sharp_peak_signal):
    x, y_true, y_noisy, _ = sharp_peak_signal
    sg = AdaptiveSavitzkyGolay(
        min_window=5, max_window=51, polyorder=(2, 3, 4), method="ici", adaptation="local"
    ).fit(x, y_noisy)
    assert rmse(y_true, sg.y_smooth_) < rmse(y_true, savgol_filter(y_noisy, 15, 3))
    chosen_p = sg.result_.params["polyorders"]
    assert set(np.unique(chosen_p)).issubset({2, 3, 4})


def test_adaptive_savgol_global_nonuniform_deriv_and_robust(nonuniform_signal):
    x, y_true, y_noisy, _ = nonuniform_signal
    # Global adaptation
    y_glob = adaptive_savgol(x, y_noisy, min_window=5, max_window=41, method="gcv", adaptation="global")
    assert rmse(y_true, y_glob) < rmse(y_true, y_noisy) * 0.6

    # Adaptive first derivative on clean noisy-free chirp/sine
    dy_true = 1.5 * np.cos(1.5 * x) + 0.3
    dy_est = adaptive_savgol(x, y_noisy, min_window=7, max_window=35, polyorder=3, deriv=1, method="ici")
    assert rmse(dy_true, dy_est) < 0.35

    # Robust flag inside adaptive SG
    y_corrupt = y_noisy.copy()
    y_corrupt[[20, 90, 140]] += 25.0
    y_rob = adaptive_savgol(x, y_corrupt, min_window=5, max_window=35, method="ici", robust=True)
    assert rmse(y_true, y_rob) < 0.15


def test_robust_savgol_rejects_spike_outliers():
    rng = np.random.default_rng(21)
    x = np.linspace(0, 6, 150)
    y_true = np.sin(x) + 0.5 * np.cos(0.5 * x)
    y = y_true + rng.normal(0, 0.04, size=x.size)
    outlier_idx = np.array([15, 40, 65, 90, 110, 135])
    y[outlier_idx] += np.array([8.0, -10.0, 12.0, -9.0, 11.0, -8.5])

    y_std = savgol(x, y, window_length=15, polyorder=3)
    y_rob = robust_savgol(x, y, window_length=15, polyorder=3, loss="tukey")
    assert rmse(y_true, y_rob) < 0.15 * rmse(y_true, y_std)

    # Adaptive + Robust combined
    res = RobustSavitzkyGolay(loss="huber", adaptive=True, adaptive_kwargs={"max_window": 35}).fit(x, y).result_
    assert rmse(y_true, res.y_smooth) < 0.15 * rmse(y_true, y_std)


def test_savgol_2d_exact_polynomial_and_partials(surface_2d):
    x = np.linspace(-1.0, 1.0, 21)
    y = np.linspace(-1.0, 1.0, 19)
    X, Y = np.meshgrid(x, y)
    Z = 1.0 + 2.0 * X - 3.0 * Y + 0.5 * X ** 2 - 1.2 * X * Y + 0.8 * Y ** 2

    Z_sm = savgol_2d(Z, x=x, y=y, window_size=5, polyorder=2, deriv=(0, 0))
    assert np.allclose(Z_sm, Z, atol=1e-10)

    dZ_dx = savgol_2d(Z, x=x, y=y, window_size=5, polyorder=2, deriv=(0, 1))
    assert np.allclose(dZ_dx, 2.0 + 1.0 * X - 1.2 * Y, atol=1e-9)

    dZ_dy = savgol_2d(Z, x=x, y=y, window_size=5, polyorder=2, deriv=(1, 0))
    assert np.allclose(dZ_dy, -3.0 - 1.2 * X + 1.6 * Y, atol=1e-9)

    d2Z_dxdy = savgol_2d(Z, x=x, y=y, window_size=5, polyorder=2, deriv=(1, 1))
    assert np.allclose(d2Z_dxdy, -1.2, atol=1e-9)

    # Circular support & NaN hole + adaptive 2D on noisy surface
    xg, yg, Z_true, Z_noisy = surface_2d
    Z_hole = Z_noisy.copy()
    Z_hole[14:17, 15:18] = np.nan
    Z_rec = SavitzkyGolay2D(window_size=7, polyorder=2, support="circle").smooth(Z_hole, x=xg, y=yg)
    assert np.all(np.isfinite(Z_rec))
    assert rmse(Z_true, Z_rec) < rmse(Z_true, Z_noisy)

    Z_adp = savgol_2d(Z_noisy, x=xg, y=yg, adaptive=True, min_window=5, max_window=11, polyorder=2)
    assert rmse(Z_true, Z_adp) < rmse(Z_true, Z_noisy)
