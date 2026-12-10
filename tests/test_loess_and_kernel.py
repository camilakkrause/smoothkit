"""Tests for 1D/N-D LOESS and Kernel/Local Polynomial smoothers."""

import numpy as np

from smoothkit import (
    LOESS,
    KernelSmoother,
    kernel_smooth,
    loess,
    rmse,
)


def test_loess_1d_robust_and_predict():
    rng = np.random.default_rng(77)
    x = np.linspace(0, 2 * np.pi, 120)
    y_true = np.sin(x)
    y = y_true + rng.normal(0, 0.08, size=x.size)
    y[[20, 60, 100]] += np.array([5.0, -6.0, 5.5])

    est = LOESS(frac=0.2, degree=2, robust_iters=4).fit(x, y)
    assert rmse(y_true, est.y_smooth_) < 0.08

    lo, hi = est.confidence_interval(alpha=0.05)
    assert np.all(hi >= est.y_smooth_) and np.all(est.y_smooth_ >= lo)

    xq = np.linspace(0.2, 6.0, 25)
    assert rmse(np.sin(xq), est.predict(xq)) < 0.08
    assert rmse(np.cos(xq), est.derivative(xq, order=1)) < 0.20


def test_loess_2d_scattered():
    rng = np.random.default_rng(88)
    X = rng.uniform(-2.0, 2.0, size=(250, 2))
    z_true = np.exp(-(X[:, 0] ** 2 + X[:, 1] ** 2)) + 0.3 * X[:, 0]
    z_noisy = z_true + rng.normal(0, 0.08, size=250)

    est = LOESS(frac=0.2, degree=2, robust_iters=1).fit(X, z_noisy)
    assert rmse(z_true, est.y_smooth_) < rmse(z_true, z_noisy) * 0.6

    Xq = np.array([[0.0, 0.0], [0.5, -0.5]])
    z_q_true = np.exp(-(Xq[:, 0] ** 2 + Xq[:, 1] ** 2)) + 0.3 * Xq[:, 0]
    assert np.allclose(est.predict(Xq), z_q_true, atol=0.1)


def test_kernel_smoother_bandwidth_selection_and_boundary():
    rng = np.random.default_rng(55)
    x = np.linspace(0.0, 5.0, 100)
    y_lin = 2.0 + 1.5 * x

    # Local linear (degree=1) has zero boundary bias on linear functions
    y_ll = kernel_smooth(x, y_lin, bandwidth=0.5, degree=1, kernel="epanechnikov")
    assert np.allclose(y_ll, y_lin, atol=1e-10)

    y_true = np.sin(2.0 * x) + 0.2 * x
    y_noisy = y_true + rng.normal(0, 0.1, size=x.size)

    for bw in ("loocv", "gcv"):
        ks = KernelSmoother(bandwidth=bw, degree=1, kernel="gaussian").fit(x, y_noisy)
        assert rmse(y_true, ks.y_smooth_) < rmse(y_true, y_noisy) * 0.65

    for bw in ("silverman", "scott"):
        ks = KernelSmoother(bandwidth=bw, degree=1, kernel="gaussian").fit(x, y_noisy)
        assert np.all(np.isfinite(ks.y_smooth_))

    # Adaptive k-NN bandwidth
    y_adp = kernel_smooth(x, y_noisy, bandwidth="loocv", degree=1, adaptive_knn=12)
    assert rmse(y_true, y_adp) < rmse(y_true, y_noisy) * 0.65

    # Prediction & derivative
    ks2 = KernelSmoother(bandwidth="loocv", degree=2, kernel="tricube").fit(x, y_noisy)
    assert rmse(2.0 * np.cos(2.0 * x) + 0.2, ks2.derivative(x, order=1)) < 0.35
