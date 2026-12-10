"""Error metrics, residual diagnostics, and smoother benchmarking utilities."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np

from .._validation import build_difference_matrix
from .noise import estimate_noise
from .selection import aicc_score, gcv_score


def _common_finite(a, b):
    aa = np.asarray(a, dtype=np.float64).ravel()
    bb = np.asarray(b, dtype=np.float64).ravel()
    if aa.shape != bb.shape:
        raise ValueError(f"Shape mismatch: {aa.shape} vs {bb.shape}.")
    mask = np.isfinite(aa) & np.isfinite(bb)
    return aa[mask], bb[mask]


def rmse(y_true, y_pred) -> float:
    """Root mean squared error on common finite entries."""
    a, b = _common_finite(y_true, y_pred)
    if a.size == 0:
        return float(np.nan)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(y_true, y_pred) -> float:
    """Mean absolute error on common finite entries."""
    a, b = _common_finite(y_true, y_pred)
    if a.size == 0:
        return float(np.nan)
    return float(np.mean(np.abs(a - b)))


def r2_score(y_true, y_pred) -> float:
    """Coefficient of determination R^2 on common finite entries."""
    a, b = _common_finite(y_true, y_pred)
    if a.size == 0:
        return float(np.nan)
    ss_res = float(np.sum((a - b) ** 2))
    ss_tot = float(np.sum((a - np.mean(a)) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return float(1.0 - ss_res / ss_tot)


def snr_db(y_true, y_est) -> float:
    """Signal-to-noise ratio in decibels: `10 * log10(||y_true||^2 / ||y_true - y_est||^2)`."""
    a, b = _common_finite(y_true, y_est)
    if a.size == 0:
        return float(np.nan)
    sig_pow = float(np.sum(a * a))
    err_pow = float(np.sum((a - b) ** 2))
    if err_pow <= 1e-300:
        return float(np.inf)
    if sig_pow <= 1e-300:
        return float(-np.inf)
    return float(10.0 * np.log10(sig_pow / err_pow))


def roughness(y, x=None, order: int = 2) -> float:
    """Discrete roughness penalty `||D_order y||_2^2`."""
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    valid = np.isfinite(y_arr)
    yv = y_arr[valid]
    if yv.size <= order:
        return 0.0
    if x is not None:
        xv = np.asarray(x, dtype=np.float64).ravel()[valid]
        if xv.size > 1 and np.any(np.diff(xv) < 0):
            s_idx = np.argsort(xv, kind="mergesort")
            xv = xv[s_idx]
            yv = yv[s_idx]
    else:
        xv = None
    D = build_difference_matrix(yv.size, order=order, x=xv, normalize=True)
    d = D @ yv
    return float(np.sum(d * d))


def durbin_watson(residuals) -> float:
    """Durbin-Watson statistic for lag-1 autocorrelation in residuals (2.0 = white noise)."""
    r = np.asarray(residuals, dtype=np.float64).ravel()
    r = r[np.isfinite(r)]
    if r.size < 2:
        return float(np.nan)
    denom = float(np.sum(r * r))
    if denom <= 1e-300:
        return 2.0
    num = float(np.sum(np.diff(r) ** 2))
    return float(num / denom)


def residual_diagnostics(
    y,
    y_smooth,
    x=None,
    edf: Optional[float] = None,
) -> Dict[str, float]:
    """Compute a comprehensive dictionary of residual and goodness-of-fit diagnostics."""
    y_a = np.asarray(y, dtype=np.float64).ravel()
    ys_a = np.asarray(y_smooth, dtype=np.float64).ravel()
    mask = np.isfinite(y_a) & np.isfinite(ys_a)
    res = y_a[mask] - ys_a[mask]

    lag1 = float(np.nan)
    if res.size >= 3:
        r0 = res[:-1] - np.mean(res[:-1])
        r1 = res[1:] - np.mean(res[1:])
        denom = float(np.sqrt(np.sum(r0 * r0) * np.sum(r1 * r1)))
        lag1 = float(np.sum(r0 * r1) / denom) if denom > 1e-300 else 0.0

    out: Dict[str, float] = {
        "rmse": rmse(y_a, ys_a),
        "mae": mae(y_a, ys_a),
        "residual_std": float(np.std(res, ddof=1)) if res.size > 1 else 0.0,
        "estimated_noise": estimate_noise(y_a, x=x),
        "durbin_watson": durbin_watson(res),
        "lag1_autocorr": lag1,
        "roughness": roughness(ys_a, x=x, order=2),
    }
    if edf is not None:
        out["edf"] = float(edf)
        out["gcv"] = gcv_score(y_a, ys_a, edf)
        out["aicc"] = aicc_score(y_a, ys_a, edf)
    return out


def compare_smoothers(
    x,
    y,
    smoothers: Dict[str, Any],
    *,
    y_true=None,
) -> List[Dict[str, Any]]:
    """Benchmark a dictionary of `{name: smoother_instance}` on `(x, y)`.

    Returns a list of result dicts sorted by `true_rmse` (if `y_true` is provided)
    or by `gcv` / `rmse`.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    yt_arr = np.asarray(y_true, dtype=np.float64) if y_true is not None else None

    rows: List[Dict[str, Any]] = []
    for name, smoother in smoothers.items():
        t0 = time.perf_counter()
        smoother.fit(x_arr, y_arr)
        elapsed = time.perf_counter() - t0
        res_obj = smoother.result_
        diag = residual_diagnostics(y_arr, res_obj.y_smooth, x=x_arr, edf=res_obj.edf)
        entry: Dict[str, Any] = {
            "name": name,
            "elapsed_sec": elapsed,
            **diag,
        }
        if yt_arr is not None:
            entry["true_rmse"] = rmse(yt_arr, res_obj.y_smooth)
            entry["true_mae"] = mae(yt_arr, res_obj.y_smooth)
            diff = np.abs(yt_arr - res_obj.y_smooth)
            fin_diff = diff[np.isfinite(diff)]
            entry["true_max_error"] = float(np.max(fin_diff)) if fin_diff.size else float(np.nan)
            entry["true_snr_db"] = snr_db(yt_arr, res_obj.y_smooth)
        rows.append(entry)

    if yt_arr is not None:
        rows.sort(key=lambda r: r["true_rmse"])
    else:
        rows.sort(key=lambda r: r.get("gcv", r["rmse"]))
    return rows
