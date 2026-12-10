"""Missing-data gap filling methods (Whittaker, Steffen, Kalman, Burg AR, and Iterative SSA)."""

from __future__ import annotations

from typing import Literal, Optional, Union

import numpy as np

from .._validation import validate_1d_xy
from ..base import BaseEstimator
from ..smoothers.kalman import KalmanSmoother
from ..smoothers.whittaker import WhittakerSmoother
from .monotone import SteffenInterpolator


def _burg_ar_coeffs(seg: np.ndarray, order: int) -> np.ndarray:
    """Estimate stable AR(p) coefficients `[1, a_1, ..., a_p]` via Burg's algorithm."""
    n = seg.size
    p = min(order, max(0, n - 2))
    if p <= 0:
        return np.array([1.0], dtype=np.float64)

    ef = seg[1:].astype(np.float64).copy()
    eb = seg[:-1].astype(np.float64).copy()
    a = np.array([1.0], dtype=np.float64)

    for _ in range(p):
        denom = float(np.sum(ef * ef) + np.sum(eb * eb))
        if denom <= 1e-30:
            break
        k_m = -2.0 * float(np.sum(ef * eb)) / denom
        k_m = float(np.clip(k_m, -0.9999, 0.9999))
        a = np.r_[a, 0.0] + k_m * np.r_[0.0, a[::-1]]
        ef_new = ef[1:] + k_m * eb[1:]
        eb_new = eb[:-1] + k_m * ef[:-1]
        ef, eb = ef_new, eb_new
        if ef.size == 0:
            break
    return a


def _ar_forecast(history: np.ndarray, a: np.ndarray, steps: int) -> np.ndarray:
    """Forecast `steps` future samples from zero-mean `history` using AR coefficients `a`."""
    p = a.size - 1
    if p <= 0:
        return np.full(steps, float(history[-1]) if history.size else 0.0, dtype=np.float64)
    buf = np.empty(history.size + steps, dtype=np.float64)
    buf[: history.size] = history
    ar_tail = a[1:]
    for t in range(history.size, history.size + steps):
        buf[t] = -float(ar_tail @ buf[t - p : t][::-1])
    return buf[history.size :]


def _fill_burg(y: np.ndarray, valid: np.ndarray, ar_order: int = 16) -> np.ndarray:
    """Bidirectional Burg AR gap filling with raised-cosine blending."""
    n = y.size
    out = y.copy()
    if np.all(valid):
        return out

    global_mean = float(np.mean(y[valid]))
    # Find contiguous NaN runs
    missing = ~valid
    idx = 0
    while idx < n:
        if not missing[idx]:
            idx += 1
            continue
        start = idx
        while idx < n and missing[idx]:
            idx += 1
        end = idx  # gap is [start, end)
        gap_len = end - start

        # Left contiguous valid segment ending at start
        left_start = start
        while left_start > 0 and valid[left_start - 1]:
            left_start -= 1
        left_seg = y[left_start:start]

        # Right contiguous valid segment starting at end
        right_end = end
        while right_end < n and valid[right_end]:
            right_end += 1
        right_seg = y[end:right_end]

        fwd = None
        if left_seg.size >= 4:
            mu_l = float(np.mean(left_seg))
            a_l = _burg_ar_coeffs(left_seg - mu_l, min(ar_order, left_seg.size // 2))
            fwd = _ar_forecast(left_seg - mu_l, a_l, gap_len) + mu_l

        bwd = None
        if right_seg.size >= 4:
            rev = right_seg[::-1]
            mu_r = float(np.mean(rev))
            a_r = _burg_ar_coeffs(rev - mu_r, min(ar_order, rev.size // 2))
            bwd = (_ar_forecast(rev - mu_r, a_r, gap_len) + mu_r)[::-1]

        if fwd is not None and bwd is not None:
            t = np.arange(1, gap_len + 1, dtype=np.float64) / float(gap_len + 1)
            w_fwd = 0.5 * (1.0 + np.cos(np.pi * t))
            out[start:end] = w_fwd * fwd + (1.0 - w_fwd) * bwd
        elif fwd is not None:
            out[start:end] = fwd
        elif bwd is not None:
            out[start:end] = bwd
        else:
            # Linear interpolation fallback if adjacent valid runs are tiny (< 4 samples)
            obs_idx = np.flatnonzero(valid)
            out[start:end] = np.interp(np.arange(start, end), obs_idx, y[obs_idx]) if obs_idx.size else global_mean

    return out


def _hankelize(X: np.ndarray) -> np.ndarray:
    """Anti-diagonal averaging of `(L, K)` trajectory matrix back to 1D length `L + K - 1`."""
    L, K = X.shape
    n = L + K - 1
    out = np.zeros(n, dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)
    for row in range(L):
        out[row : row + K] += X[row]
        counts[row : row + K] += 1.0
    return out / counts


def _fill_ssa(
    y: np.ndarray,
    valid: np.ndarray,
    *,
    window_length: Optional[int] = None,
    rank: Optional[int] = None,
    max_iter: int = 80,
    tol: float = 1e-5,
) -> np.ndarray:
    """Iterative Singular Spectrum Analysis (SSA) gap filling."""
    n = y.size
    if np.all(valid):
        return y.copy()
    if n < 4:
        obs_idx = np.flatnonzero(valid)
        out = y.copy()
        out[~valid] = np.interp(np.flatnonzero(~valid), obs_idx, y[obs_idx])
        return out

    L = int(window_length) if window_length is not None else min(max(4, n // 3), max(8, n // 2))
    L = max(2, min(L, n - 1))
    K = n - L + 1

    obs_idx = np.flatnonzero(valid)
    mu = float(np.mean(y[obs_idx]))
    y_obs_c = y[obs_idx] - mu
    y_scale = max(float(np.std(y_obs_c)), 1e-12)

    # Start with linear interpolation of centered observations
    y_curr = np.interp(np.arange(n, dtype=np.float64), obs_idx.astype(np.float64), y_obs_c)
    y_curr[obs_idx] = y_obs_c

    r_use = int(rank) if rank is not None else min(6, max(1, min(L, K) // 3))
    r_use = max(1, min(r_use, min(L, K)))

    row_idx = np.arange(L)[:, None] + np.arange(K)[None, :]
    missing = ~valid

    for _ in range(max_iter):
        X = y_curr[row_idx]
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        X_rec = (U[:, :r_use] * s[:r_use]) @ Vt[:r_use, :]
        y_rec = _hankelize(X_rec)

        diff = float(np.max(np.abs(y_rec[missing] - y_curr[missing]))) / y_scale
        y_curr[missing] = y_rec[missing]
        y_curr[obs_idx] = y_obs_c
        if diff < tol:
            break

    out = y.copy()
    out[missing] = y_curr[missing] + mu
    return out


class GapFiller(BaseEstimator):
    """Missing-data (`NaN`) gap filler preserving all finite observed samples.

    Parameters
    ----------
    method : {'whittaker', 'steffen', 'kalman', 'burg', 'ssa'}, default='whittaker'
        Gap-filling backend:
        - `'whittaker'`: Whittaker-Eilers penalized spline across gaps (`lam='gcv'` or float).
        - `'steffen'`: Strictly monotonic Steffen cubic interpolation across gaps.
        - `'kalman'`: State-space RTS smoother across gaps (also estimates gap uncertainty).
        - `'burg'`: Bidirectional Burg AR spectral forecasting + raised-cosine blend.
        - `'ssa'`: Iterative Singular Spectrum Analysis (excellent for oscillatory/multi-sine gaps).
    lam : float or 'gcv', default='gcv'
        Penalty for `'whittaker'`.
    order : int, default=2
        Difference/state order for `'whittaker'` or `'kalman'`.
    ar_order : int, default=16
        AR model order for `'burg'`.
    window_length : int, optional
        Embedding window length `L` for `'ssa'`.
    rank : int, optional
        Number of leading singular components for `'ssa'`.
    """

    def __init__(
        self,
        method: Literal["whittaker", "steffen", "kalman", "burg", "ssa"] = "whittaker",
        lam: Union[float, str] = "gcv",
        order: int = 2,
        ar_order: int = 16,
        window_length: Optional[int] = None,
        rank: Optional[int] = None,
    ) -> None:
        self.method = method
        self.lam = lam
        self.order = order
        self.ar_order = ar_order
        self.window_length = window_length
        self.rank = rank

    def fit(self, x_or_y, y=None):
        """Fit and fill `NaN` gaps in `y`, returning `self`."""
        self.fit_transform(x_or_y, y)
        return self

    def fit_transform(self, x_or_y, y=None) -> np.ndarray:
        """Fill `NaN` gaps in `y` and return the completed 1D array."""
        val = validate_1d_xy(x_or_y, y, allow_nan=True, sort_x=True, min_points=1)
        x = val.x
        y_s = val.y
        valid = val.valid_mask
        missing = ~valid

        if not np.any(missing):
            out_s = y_s.copy()
            std_err_s = np.zeros_like(y_s)
        else:
            m = self.method.lower()
            out_s = y_s.copy()
            std_err_s = None

            if m == "whittaker":
                ws = WhittakerSmoother(lam=self.lam, order=self.order).fit(x, y_s)
                out_s[missing] = ws.y_smooth_[missing]
                std_err_s = ws.result_.std_err
            elif m == "steffen":
                xv, yv = x[valid], y_s[valid]
                if xv.size == 1:
                    out_s[missing] = yv[0]
                else:
                    st = SteffenInterpolator(extrapolate="linear").fit(xv, yv)
                    out_s[missing] = st.predict(x[missing])
            elif m == "kalman":
                ks = KalmanSmoother(order=min(max(self.order, 1), 3)).fit(x, y_s)
                out_s[missing] = ks.y_smooth_[missing]
                std_err_s = ks.result_.std_err
            elif m == "burg":
                out_s = _fill_burg(y_s, valid, ar_order=self.ar_order)
            elif m == "ssa":
                out_s = _fill_ssa(y_s, valid, window_length=self.window_length, rank=self.rank)
            else:
                raise ValueError(
                    f"Unknown gap-filling method {self.method!r}. "
                    "Choose from 'whittaker', 'steffen', 'kalman', 'burg', 'ssa'."
                )

            if std_err_s is not None:
                std_err_s = np.where(valid, 0.0, std_err_s)

        if val.inv_order is not None:
            self.x_ = x[val.inv_order]
            self.y_filled_ = out_s[val.inv_order]
            self.std_err_ = std_err_s[val.inv_order] if std_err_s is not None else None
        else:
            self.x_ = x
            self.y_filled_ = out_s
            self.std_err_ = std_err_s
        return self.y_filled_.copy()


def fill_gaps(
    x_or_y,
    y=None,
    *,
    method: Literal["whittaker", "steffen", "kalman", "burg", "ssa"] = "whittaker",
    lam: Union[float, str] = "gcv",
    order: int = 2,
    ar_order: int = 16,
    window_length: Optional[int] = None,
    rank: Optional[int] = None,
) -> np.ndarray:
    """Fill missing (`NaN`) gaps in a 1D signal while preserving finite observations."""
    return GapFiller(
        method=method,
        lam=lam,
        order=order,
        ar_order=ar_order,
        window_length=window_length,
        rank=rank,
    ).fit_transform(x_or_y, y)
