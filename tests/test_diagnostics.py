"""Tests for diagnostics, noise estimation, selection criteria, CV, and bootstrap."""

import numpy as np

from smoothkit import (
    AdaptiveSavitzkyGolay,
    SavitzkyGolay,
    WhittakerSmoother,
    aicc_score,
    bootstrap_confidence_band,
    compare_smoothers,
    cross_validate,
    durbin_watson,
    estimate_noise,
    gcv_score,
    lcurve_corner,
    mae,
    r2_score,
    residual_diagnostics,
    rmse,
    roughness,
    snr_db,
    sure_score,
    vcurve_select,
)


def test_noise_estimators_uniform_and_nonuniform():
    rng = np.random.default_rng(314)
    sigma_true = 0.12

    # Signal with strong linear + smooth trend
    x = np.linspace(0, 10, 500)
    y = 3.0 * x + np.sin(x) + rng.normal(0.0, sigma_true, size=x.size)
    for m in ("auto", "diff1", "diff2", "gsjs", "gsjs_rms", "rice", "wavelet"):
        est = estimate_noise(y, x=x, method=m)
        assert 0.8 * sigma_true < est < 1.25 * sigma_true

    # Non-uniform x with strong slope: GSJS ('diff2') stays unbiased
    xn = np.sort(rng.uniform(0, 10, 500))
    yn = 5.0 * xn + rng.normal(0.0, sigma_true, size=xn.size)
    est_nu = estimate_noise(yn, x=xn, method="diff2")
    assert 0.8 * sigma_true < est_nu < 1.25 * sigma_true


def test_selection_criteria_metrics_and_cross_validate(sharp_peak_signal):
    x, y_true, y_noisy, sigma = sharp_peak_signal

    assert gcv_score(y_noisy, y_true, edf=10.0) < gcv_score(y_noisy, y_true, edf=390.0)
    assert np.isinf(gcv_score(y_noisy, y_true, edf=401.0))
    assert np.isinf(aicc_score(y_noisy, y_true, edf=400.0))
    assert np.isfinite(sure_score(y_noisy, y_true, edf=20.0, sigma=sigma))

    lams = np.geomspace(1e-2, 1e6, 20)
    fids = 1.0 + lams ** 0.5
    rghs = 1.0 / (1.0 + lams ** 0.5)
    lam_v, idx_v = vcurve_select(lams, fids, rghs)
    assert lam_v > 0 and 0 <= idx_v < lams.size
    idx_l = lcurve_corner(fids, rghs)
    assert 0 < idx_l < lams.size - 1

    assert r2_score(y_true, y_true) == 1.0
    assert mae(y_true, y_true) == 0.0
    assert snr_db(y_true, y_noisy) > 5.0
    assert roughness(2.0 * x + 1.0, x=x, order=2) < 1e-10
    assert 1.5 < durbin_watson(y_noisy - y_true) < 2.5

    cv_res = cross_validate(
        SavitzkyGolay,
        x[:80],
        y_noisy[:80],
        {"window_length": [5, 11, 21], "polyorder": [2, 3]},
        cv=4,
    )
    assert "window_length" in cv_res["best_params"]
    assert len(cv_res["results"]) == 6


def test_compare_smoothers_diagnostics_and_bootstrap(sharp_peak_signal):
    x, y_true, y_noisy, _ = sharp_peak_signal
    report = compare_smoothers(
        x,
        y_noisy,
        {
            "FixedSG_11": SavitzkyGolay(window_length=11, polyorder=3),
            "AdaptiveSG_ICI": AdaptiveSavitzkyGolay(min_window=5, max_window=55, method="ici"),
            "Whittaker_GCV": WhittakerSmoother(lam="gcv"),
        },
        y_true=y_true,
    )
    assert len(report) == 3
    assert report[0]["true_rmse"] <= report[1]["true_rmse"] <= report[2]["true_rmse"]

    diag = residual_diagnostics(y_noisy, y_true, x=x, edf=25.0)
    assert "durbin_watson" in diag and "gcv" in diag and "aicc" in diag

    y_hat, lo, hi = bootstrap_confidence_band(
        WhittakerSmoother(lam="gcv"), x[:100], y_noisy[:100], n_boot=30, method="wild", random_state=7
    )
    assert y_hat.shape == (100,)
    assert np.all(hi >= lo)
