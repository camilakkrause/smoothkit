"""Tests for P-splines (with shape constraints) and Pure NumPy/SciPy Wavelets."""

import numpy as np
import pytest

from smoothkit import (
    PSplineSmoother,
    WaveletDenoiser,
    dwt_1d,
    idwt_1d,
    iswt_1d,
    pspline_smooth,
    rmse,
    swt_1d,
    wavelet_denoise,
)
from smoothkit.smoothers.wavelet import _WAVELET_FILTERS


def test_pspline_gcv_derivatives_and_monotone_nonnegative():
    rng = np.random.default_rng(66)
    x = np.linspace(0.0, 5.0, 120)
    y_mono_true = np.log1p(np.exp(2.0 * (x - 2.0)))  # strictly positive & increasing
    y_noisy = y_mono_true + rng.normal(0, 0.25, size=x.size)

    ps = PSplineSmoother(n_knots=20, lam="gcv").fit(x, y_noisy)
    assert rmse(y_mono_true, ps.y_smooth_) < rmse(y_mono_true, y_noisy) * 0.5
    assert np.all(np.isfinite(ps.derivative(x, order=1)))

    # Enforce monotone increasing + non-negative
    y_const = pspline_smooth(x, y_noisy, n_knots=20, lam=10.0, monotone="increasing", non_negative=True)
    assert np.all(np.diff(y_const) >= -1e-9)
    assert np.all(y_const >= -1e-9)

    # Monotone decreasing
    y_dec = pspline_smooth(x, -y_noisy, n_knots=20, lam=10.0, monotone="decreasing")
    assert np.all(np.diff(y_dec) <= 1e-9)


@pytest.mark.parametrize("wname", sorted(_WAVELET_FILTERS.keys()))
def test_wavelet_perfect_reconstruction_all_families(wname):
    rng = np.random.default_rng(3)
    for n in (64, 95):  # both power-of-two and arbitrary odd length
        y = rng.normal(size=n) + np.linspace(0, 2, n)
        coeffs_dwt, orig_len = dwt_1d(y, wavelet=wname, level=3)
        y_rec_dwt = idwt_1d(coeffs_dwt, wavelet=wname, orig_len=orig_len)
        assert np.allclose(y, y_rec_dwt, atol=1e-10)

        coeffs_swt, slice_info = swt_1d(y, wavelet=wname, level=3)
        y_rec_swt = iswt_1d(coeffs_swt, wavelet=wname, slice_info=slice_info)
        assert np.allclose(y, y_rec_swt, atol=1e-10)


@pytest.mark.parametrize("rule", ["bayes", "visu", "sure", "minimax"])
@pytest.mark.parametrize("mode", ["soft", "hard", "garrote"])
def test_wavelet_denoising_rules_and_modes(rule, mode):
    rng = np.random.default_rng(202)
    x = np.linspace(0, 1, 256)
    # Smooth + localized chirp
    y_true = np.sin(2 * np.pi * 2 * x) + 1.5 * np.exp(-((x - 0.6) / 0.05) ** 2)
    y_noisy = y_true + rng.normal(0, 0.2, size=x.size)

    y_swt = wavelet_denoise(y_noisy, wavelet="sym4", transform="swt", threshold_rule=rule, threshold_mode=mode)
    assert rmse(y_true, y_swt) < rmse(y_true, y_noisy) * 0.55

    y_dwt = WaveletDenoiser(wavelet="db4", transform="dwt", threshold_rule=rule, threshold_mode=mode).smooth(y_noisy)
    assert rmse(y_true, y_dwt) < rmse(y_true, y_noisy) * 0.7
