"""Tests for Scattered N-D interpolators (Kriging, MLS, Polyharmonic) and GapFiller."""

import numpy as np

from smoothkit import (
    GapFiller,
    KrigingInterpolator,
    MovingLeastSquares,
    PolyharmonicSpline,
    fill_gaps,
    kriging_interp,
    mls_interp,
    polyharmonic_interp,
    rmse,
)


def test_kriging_1d_and_2d_with_uncertainty():
    # 1D exact interpolation + std zero at nodes, larger between nodes
    x = np.linspace(0.0, 5.0, 12)
    y = np.sin(x)
    krig = KrigingInterpolator(kernel="matern52", nugget=1e-10, trend="constant").fit(x, y)
    mean_nodes, std_nodes = krig.predict(x, return_std=True)
    assert np.allclose(mean_nodes, y, atol=1e-6)
    assert np.all(std_nodes < 1e-3)

    xq = np.linspace(0.0, 5.0, 60)
    mean_q, std_q = krig.predict(xq, return_std=True)
    assert rmse(np.sin(xq), mean_q) < 0.02
    assert np.max(std_q) > np.max(std_nodes)

    # Noisy regression mode with optimize_nugget=True
    rng = np.random.default_rng(14)
    x_n = np.linspace(0.0, 6.0, 80)
    y_true = np.cos(x_n) + 0.2 * x_n
    y_n = y_true + rng.normal(0, 0.12, size=x_n.size)
    krig_s = KrigingInterpolator(kernel="rbf", optimize_nugget=True, trend="linear").fit(x_n, y_n)
    assert rmse(y_true, krig_s.predict(x_n)) < rmse(y_true, y_n) * 0.55

    # 2D scattered Universal Kriging
    X2 = rng.uniform(-2.0, 2.0, size=(60, 2))
    z2 = 1.0 + 0.5 * X2[:, 0] - 0.3 * X2[:, 1] + np.exp(-(X2[:, 0] ** 2 + X2[:, 1] ** 2))
    Xq2 = np.array([[0.0, 0.0], [0.5, 0.5], [-0.5, 0.2]])
    zq_true = 1.0 + 0.5 * Xq2[:, 0] - 0.3 * Xq2[:, 1] + np.exp(-(Xq2[:, 0] ** 2 + Xq2[:, 1] ** 2))
    zq_pred = kriging_interp(X2, z2, Xq2, kernel="matern52", trend="linear")
    assert np.allclose(zq_pred, zq_true, atol=0.1)


def test_moving_least_squares_and_polyharmonic_polynomial_reproduction():
    rng = np.random.default_rng(29)
    X = rng.uniform(-2.0, 2.0, size=(80, 2))
    poly2 = lambda P: 1.0 + 2.0 * P[:, 0] - 1.5 * P[:, 1] + 0.7 * P[:, 0] ** 2 - 0.4 * P[:, 0] * P[:, 1] + 0.3 * P[:, 1] ** 2
    z = poly2(X)
    Xq = rng.uniform(-1.5, 1.5, size=(20, 2))

    # MLS degree=2 reproduces quadratic polynomials to machine precision
    mls = MovingLeastSquares(degree=2, k_neighbors=18, kernel="wendland").fit(X, z)
    assert np.allclose(mls(Xq), poly2(Xq), atol=1e-10)
    assert np.allclose(mls_interp(X, z, Xq, degree=2), poly2(Xq), atol=1e-10)

    # Polyharmonic Thin-Plate Spline (order=2) interpolates nodes & reproduces linear polynomials
    poly1 = lambda P: 2.0 - 1.3 * P[:, 0] + 0.8 * P[:, 1]
    z1 = poly1(X)
    tps = PolyharmonicSpline(order=2).fit(X, z1)
    assert np.allclose(tps(X), z1, atol=1e-10)
    assert np.allclose(tps(Xq), poly1(Xq), atol=1e-10)

    # Order 3 reproduces quadratics
    phs3 = polyharmonic_interp(X, z, Xq, order=3)
    assert np.allclose(phs3, poly2(Xq), atol=1e-9)


def test_gap_filler_all_methods_and_spectral_advantage():
    x = np.linspace(0.0, 12.0, 240)
    y_true = np.sin(2.5 * x) + 0.6 * np.cos(5.0 * x) + 1.0
    y_gap = y_true.copy()
    gap_slice = slice(90, 120)  # 30-point oscillatory gap (~1.5 periods)
    y_gap[gap_slice] = np.nan
    valid = np.isfinite(y_gap)

    # Smooth methods keep all finite observations untouched
    for m in ("whittaker", "steffen", "kalman", "burg", "ssa"):
        filled = fill_gaps(x, y_gap, method=m)
        assert np.all(np.isfinite(filled))
        assert np.allclose(filled[valid], y_gap[valid], atol=1e-13)

    # Spectral methods (burg & ssa) accurately reconstruct missing oscillatory cycles,
    # dramatically outperforming monotonic/spline interpolation across a multi-cycle gap
    err_steffen = rmse(y_true[gap_slice], fill_gaps(x, y_gap, method="steffen")[gap_slice])
    err_burg = rmse(y_true[gap_slice], fill_gaps(x, y_gap, method="burg", ar_order=20)[gap_slice])
    err_ssa = rmse(y_true[gap_slice], GapFiller(method="ssa", window_length=50, rank=5).fit_transform(x, y_gap)[gap_slice])

    assert err_burg < err_steffen * 0.25
    assert err_ssa < err_steffen * 0.25
