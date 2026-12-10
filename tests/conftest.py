"""Deterministic benchmark fixtures for smoothkit test suite."""

import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


@pytest.fixture
def sharp_peak_signal():
    """Signal combining narrow Gaussian peaks with broad flat noisy regions."""
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 10.0, 401)
    y_true = (
        2.5 * np.exp(-((x - 2.0) / 0.10) ** 2)
        + 1.8 * np.exp(-((x - 7.5) / 0.14) ** 2)
        + 0.2 * np.sin(0.5 * x)
    )
    sigma = 0.08
    y_noisy = y_true + rng.normal(0.0, sigma, size=x.size)
    return x, y_true, y_noisy, sigma


@pytest.fixture
def nonuniform_signal():
    """Non-uniformly sampled smooth signal with noise."""
    rng = np.random.default_rng(7)
    x = np.sort(rng.uniform(0.0, 6.0, size=180))
    y_true = np.sin(1.5 * x) + 0.3 * x
    sigma = 0.06
    y_noisy = y_true + rng.normal(0.0, sigma, size=x.size)
    return x, y_true, y_noisy, sigma


@pytest.fixture
def step_signal():
    """Piecewise-constant signal for edge-preserving smoothers."""
    rng = np.random.default_rng(99)
    n = 200
    x = np.arange(n, dtype=np.float64)
    y_true = np.zeros(n, dtype=np.float64)
    y_true[40:100] = 3.0
    y_true[100:150] = -1.5
    y_true[150:] = 2.0
    sigma = 0.15
    y_noisy = y_true + rng.normal(0.0, sigma, size=n)
    return x, y_true, y_noisy, sigma


@pytest.fixture
def surface_2d():
    """2D smooth surface on a regular grid with noise."""
    rng = np.random.default_rng(11)
    x = np.linspace(-2.0, 2.0, 35)
    y = np.linspace(-1.5, 1.5, 31)
    X, Y = np.meshgrid(x, y)
    Z_true = np.sin(1.5 * X) * np.cos(1.2 * Y) + 0.2 * (X ** 2 - Y ** 2)
    Z_noisy = Z_true + rng.normal(0.0, 0.07, size=Z_true.shape)
    return x, y, Z_true, Z_noisy
