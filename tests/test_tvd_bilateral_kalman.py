"""Tests for Total Variation Denoising (Condat KKT + ADMM), Bilateral, NLM, and Kalman/RTS."""

import numpy as np

from smoothkit import (
    BilateralFilter,
    KalmanSmoother,
    NonLocalMeans1D,
    TotalVariationDenoiser,
    bilateral_filter,
    condat_tvd_1d,
    kalman_smooth,
    nlm_filter,
    rmse,
    tv_denoise,
)


def _check_tvd_kkt(y: np.ndarray, x: np.ndarray, lam: float, atol: float = 1e-8) -> None:
    """Verify exact KKT optimality conditions for 1D TVD."""
    n = y.size
    if n <= 1:
        assert np.allclose(x, y, atol=atol)
        return
    # Dual variable s_k = (1/lam) * sum_{j=0}^k (x_j - y_j)  (Wait: x_j - y_j = lam*(s_j - s_{j-1}))
    s = np.cumsum(x - y)[:-1] / lam
    assert abs(np.sum(x - y)) < 1e-9
    assert np.all(np.abs(s) <= 1.0 + atol)
    dx = np.diff(x)
    pos = dx > 1e-7
    neg = dx < -1e-7
    if np.any(pos):
        assert np.allclose(s[pos], 1.0, atol=1e-7)
    if np.any(neg):
        assert np.allclose(s[neg], -1.0, atol=1e-7)


def test_condat_tvd_exact_kkt_conditions():
    rng = np.random.default_rng(101)
    for n in (1, 2, 3, 5, 25, 100):
        for lam in (0.1, 0.5, 2.0, 10.0):
            y = rng.normal(0.0, 3.0, size=n)
            x = condat_tvd_1d(y, lam=lam)
            _check_tvd_kkt(y, x, lam)


def test_tvd_step_and_higher_order_admm(step_signal):
    x, y_true, y_noisy, _ = step_signal
    y_tv = tv_denoise(y_noisy, lam="auto", order=1)
    assert rmse(y_true, y_tv) < rmse(y_true, y_noisy) * 0.5

    # ADMM matches Condat closely for order=1
    y_c = tv_denoise(y_noisy, lam=0.8, order=1, method="condat")
    y_a = tv_denoise(y_noisy, lam=0.8, order=1, method="admm", max_iter=2000, tol=1e-7)
    assert np.allclose(y_c, y_a, atol=1e-3)

    # Order=2 L1 trend filtering on piecewise-linear triangle wave
    rng = np.random.default_rng(12)
    xt = np.linspace(0, 4, 160)
    yt_true = 2.0 * np.abs(xt - 2.0)
    yt_noisy = yt_true + rng.normal(0, 0.08, size=xt.size)
    yt_hat = TotalVariationDenoiser(lam=1.5, order=2).smooth(xt, yt_noisy)
    assert rmse(yt_true, yt_hat) < rmse(yt_true, yt_noisy) * 0.5


def test_bilateral_and_nlm_preserve_edges(step_signal):
    x, y_true, y_noisy, _ = step_signal
    y_bil = bilateral_filter(x, y_noisy, sigma_spatial=4.0, n_iter=2)
    y_nlm = nlm_filter(x, y_noisy, patch_radius=3, search_radius=15)

    assert rmse(y_true, y_bil) < rmse(y_true, y_noisy) * 0.65
    assert rmse(y_true, y_nlm) < rmse(y_true, y_noisy) * 0.65
    # Verify sharp jump around index 100 stays steep (not blurred like wide Gaussian)
    assert (y_bil[97] - y_bil[103]) > 3.5
    assert (y_nlm[97] - y_nlm[103]) > 3.5


def test_kalman_rts_nonuniform_gaps_and_derivatives(nonuniform_signal):
    x, y_true, y_noisy, _ = nonuniform_signal
    y_gap = y_noisy.copy()
    y_gap[70:85] = np.nan

    ks = KalmanSmoother(order=2, optimize_noise=True).fit(x, y_gap)
    assert np.all(np.isfinite(ks.y_smooth_))
    assert rmse(y_true, ks.y_smooth_) < rmse(y_true, y_noisy) * 0.7

    # Posterior uncertainty should be larger inside the NaN gap than at observed neighbors
    assert np.mean(ks.result_.std_err[73:82]) > np.mean(ks.result_.std_err[40:60])

    # State velocity / derivative estimate
    dy_true = 1.5 * np.cos(1.5 * x) + 0.3
    dy_est = ks.derivative(x, order=1)
    assert rmse(dy_true, dy_est) < 0.35

    # Order 3 smoother
    y_k3 = kalman_smooth(x, y_noisy, order=3)
    assert rmse(y_true, y_k3) < rmse(y_true, y_noisy) * 0.7
