"""Noise level estimation utilities for 1D and N-D signals."""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np

_PHI_INV_75 = 0.6744897501960817  # stats.norm.ppf(0.75)


def _mad(arr: np.ndarray) -> float:
    med = float(np.median(arr))
    return float(np.median(np.abs(arr - med)))


def estimate_noise(
    y,
    x: Optional[np.ndarray] = None,
    method: Literal["auto", "diff1", "mad", "diff2", "gsjs", "gsjs_rms", "rice", "wavelet"] = "auto",
) -> float:
    """Estimate additive white noise standard deviation `sigma` from a noisy signal.

    Parameters
    ----------
    y : array-like
        1D (or N-D, flattened along last axis for `'diff1'`) noisy observations.
    x : array-like, optional
        Optional 1D sample coordinates (supports non-uniform spacing for `'diff2'`/`'gsjs'`).
    method : str, default='auto'
        - `'auto'`: `'diff2'` if at least 4 valid points, else `'diff1'`.
        - `'diff1'` / `'mad'`: robust MAD of first differences.
        - `'diff2'` / `'gsjs'`: Gasser-Sroka-Jennen-Steinmetz (1986) robust second-order
          pseudo-residuals (unbiased on linear trends, exact on non-uniform `x`).
        - `'gsjs_rms'`: RMS version of GSJS pseudo-residuals.
        - `'rice'`: Rice (1979) first-difference RMS estimator.
        - `'wavelet'`: Donoho-Johnstone finest-scale Haar MAD estimator.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim > 1:
        y_arr = y_arr.ravel()

    valid = np.isfinite(y_arr)
    if x is not None:
        x_arr = np.asarray(x, dtype=np.float64).ravel()
        if x_arr.size != y_arr.size:
            raise ValueError(f"Length mismatch: len(x)={x_arr.size} != len(y)={y_arr.size}.")
        valid = valid & np.isfinite(x_arr)
        xv = x_arr[valid]
        yv = y_arr[valid]
        if xv.size > 1 and np.any(np.diff(xv) < 0):
            order = np.argsort(xv, kind="mergesort")
            xv = xv[order]
            yv = yv[order]
    else:
        yv = y_arr[valid]
        xv = np.arange(yv.size, dtype=np.float64)

    n = yv.size
    if n < 2:
        return 0.0

    m = method.lower()
    if m == "auto":
        m = "diff2" if n >= 4 else "diff1"

    if m in ("diff1", "mad"):
        dy = np.diff(yv)
        return float(_mad(dy) / (_PHI_INV_75 * np.sqrt(2.0)))

    if m == "rice":
        dy = np.diff(yv)
        return float(np.sqrt(0.5 * np.mean(dy * dy)))

    if m == "wavelet":
        pairs = (n // 2) * 2
        if pairs < 4:
            dy = np.diff(yv)
            return float(_mad(dy) / (_PHI_INV_75 * np.sqrt(2.0)))
        detail = (yv[1:pairs:2] - yv[0:pairs:2]) / np.sqrt(2.0)
        return float(_mad(detail) / _PHI_INV_75)

    if m in ("diff2", "gsjs", "gsjs_rms"):
        if n < 3:
            dy = np.diff(yv)
            return float(_mad(dy) / (_PHI_INV_75 * np.sqrt(2.0)))
        dx_total = xv[2:] - xv[:-2]
        # Guard against duplicate x coordinates
        safe_dx = np.where(dx_total > 0, dx_total, 1.0)
        a = np.where(dx_total > 0, (xv[2:] - xv[1:-1]) / safe_dx, 0.5)
        b = np.where(dx_total > 0, (xv[1:-1] - xv[:-2]) / safe_dx, 0.5)
        denom = np.sqrt(a * a + b * b + 1.0)
        pseudo = (a * yv[:-2] + b * yv[2:] - yv[1:-1]) / denom
        if m == "gsjs_rms":
            return float(np.sqrt(np.mean(pseudo * pseudo)))
        return float(_mad(pseudo) / _PHI_INV_75)

    raise ValueError(
        f"Unknown noise estimation method {method!r}. "
        "Choose from 'auto', 'diff1', 'mad', 'diff2', 'gsjs', 'gsjs_rms', 'rice', 'wavelet'."
    )
