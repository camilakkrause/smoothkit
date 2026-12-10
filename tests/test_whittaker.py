"""Tests for Whittaker-Eilers, AsymmetricWhittaker, and WhittakerSmoother2D."""

import numpy as np
from scipy import sparse

from smoothkit import (
    AsymmetricWhittaker,
    WhittakerSmoother,
    WhittakerSmoother2D,
    asymmetric_whittaker,
    rmse,
    whittaker_2d,
    whittaker_smooth,
)
from smoothkit._validation import build_difference_matrix
from smoothkit.smoothers.whittaker import _whittaker_solve_1d


def test_whittaker_banded_and_takahashi_exact_vs_dense():
    rng = np.random.default_rng(1)
    n = 60
    y = np.sin(np.linspace(0, 4, n)) + 0.1 * rng.normal(size=n)
    w = rng.uniform(0.3, 2.0, size=n)
    lam = 150.0
    order = 2

    D = build_difference_matrix(n, order=order)
    P = (D.T @ D).tocsc()
    z_band, edf_band, diag_inv = _whittaker_solve_1d(y, w, P, order, lam, compute_hat_diag=True)

    A_dense = np.diag(w) + lam * P.toarray()
    z_dense = np.linalg.solve(A_dense, w * y)
    A_inv = np.linalg.inv(A_dense)
    edf_dense = float(np.sum(w * np.diag(A_inv)))

    assert np.allclose(z_band, z_dense, atol=1e-10)
    assert np.allclose(diag_inv, np.diag(A_inv), atol=1e-10)
    assert abs(edf_band - edf_dense) < 1e-10


def test_whittaker_nonuniform_linear_and_auto_criteria(nonuniform_signal):
    x = np.array([0.0, 0.1, 0.4, 1.2, 1.9, 3.0, 4.5, 5.0])
    y_lin = 3.0 - 2.2 * x
    z = whittaker_smooth(x, y_lin, lam=1e4, order=2)
    assert np.allclose(z, y_lin, atol=1e-9)

    xn, y_true, y_noisy, _ = nonuniform_signal
    y_gap = y_noisy.copy()
    y_gap[60:75] = np.nan

    for crit in ("gcv", "vcurve", "aicc"):
        ws = WhittakerSmoother(lam=crit, order=2).fit(xn, y_gap)
        assert np.all(np.isfinite(ws.y_smooth_))
        assert rmse(y_true, ws.y_smooth_) < rmse(y_true, y_noisy)


def test_asymmetric_whittaker_baseline_and_quantile():
    x = np.linspace(0, 10, 300)
    baseline_true = 1.5 + 0.2 * x + 0.4 * np.sin(0.4 * x)
    peaks = 5.0 * np.exp(-((x - 3.0) / 0.25) ** 2) + 7.0 * np.exp(-((x - 7.0) / 0.3) ** 2)
    y = baseline_true + peaks

    b_asls = asymmetric_whittaker(x, y, lam=1e5, p=0.005, method="asls")
    b_air = AsymmetricWhittaker(lam=1e3, method="airpls").smooth(x, y)

    assert rmse(baseline_true, b_asls) < 0.25
    assert rmse(baseline_true, b_air) < 0.30

    # Quantile smoothing: median should sit near middle of symmetric noise
    rng = np.random.default_rng(33)
    y_n = baseline_true + rng.normal(0, 0.3, size=x.size)
    q10 = asymmetric_whittaker(x, y_n, lam=1e3, p=0.1, method="quantile")
    q90 = asymmetric_whittaker(x, y_n, lam=1e3, p=0.9, method="quantile")
    assert np.mean(q90 > q10) > 0.95


def test_whittaker_2d_smooth_and_inpaint(surface_2d):
    x, y, Z_true, Z_noisy = surface_2d
    Z_hole = Z_noisy.copy()
    Z_hole[10:15, 12:17] = np.nan

    Z_out = whittaker_2d(Z_hole, x=x, y=y, lam=5.0, order=2)
    assert np.all(np.isfinite(Z_out))
    assert rmse(Z_true, Z_out) < rmse(Z_true, Z_noisy)
