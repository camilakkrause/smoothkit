"""Bandlimited spectral and kernel-based uniform interpolators (Windowed Sinc & Lanczos)."""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np

from .._validation import check_uniform_spacing, validate_1d_xy
from ..base import BaseInterpolator


def _window_taper(u: np.ndarray, window: str, kaiser_beta: float) -> np.ndarray:
    """Evaluate symmetric window on normalized support `u in [-1, 1]`."""
    w = window.lower()
    inside = np.abs(u) <= 1.0
    t = np.clip(u, -1.0, 1.0)
    if w == "none":
        return np.where(inside, 1.0, 0.0)
    if w == "hann":
        return np.where(inside, 0.5 * (1.0 + np.cos(np.pi * t)), 0.0)
    if w == "hamming":
        return np.where(inside, 0.54 + 0.46 * np.cos(np.pi * t), 0.0)
    if w == "blackman":
        return np.where(inside, 0.42 + 0.5 * np.cos(np.pi * t) + 0.08 * np.cos(2.0 * np.pi * t), 0.0)
    if w == "kaiser":
        arg = kaiser_beta * np.sqrt(np.maximum(1.0 - t * t, 0.0))
        return np.where(inside, np.i0(arg) / np.i0(kaiser_beta), 0.0)
    raise ValueError(
        f"Unknown window {window!r}. Choose from 'none', 'hann', 'hamming', 'blackman', 'kaiser'."
    )


class SincInterpolator(BaseInterpolator):
    """Windowed Shannon-Whittaker Sinc interpolator for uniformly sampled bandlimited signals.

    Parameters
    ----------
    window : {'blackman', 'hann', 'hamming', 'kaiser', 'none'}, default='blackman'
        Taper window applied to the sinc kernel (used when `radius` is finite or `window != 'none'`).
    radius : int, optional
        Truncation half-width in grid steps. If None and `window == 'none'`, uses full-array sinc.
        If None and `window != 'none'`, defaults to `min(n - 1, 16)`.
    kaiser_beta : float, default=8.0
        Shape parameter when `window='kaiser'`.
    normalize : bool, default=True
        Normalizes weights to form a partition of unity (eliminates DC ripple).
    """

    def __init__(
        self,
        window: Literal["none", "hann", "hamming", "blackman", "kaiser"] = "blackman",
        radius: Optional[int] = None,
        kaiser_beta: float = 8.0,
        normalize: bool = True,
    ) -> None:
        self.window = window
        self.radius = radius
        self.kaiser_beta = kaiser_beta
        self.normalize = normalize

    def _fit(self, x, y, **kwargs) -> None:
        val = validate_1d_xy(x, y, allow_nan=False, require_strictly_increasing=True, sort_x=True, min_points=2)
        is_uni, dx = check_uniform_spacing(val.x, rtol=1e-4)
        if not is_uni:
            raise ValueError("SincInterpolator requires uniformly spaced `x` coordinates.")
        self.x_ = val.x
        self.y_ = val.y
        self.dx_ = dx
        self._is_fitted = True

    def _predict(self, x_new) -> np.ndarray:
        xq = np.asarray(x_new, dtype=np.float64)
        scalar = xq.ndim == 0
        pts = np.atleast_1d(xq).ravel()

        u = (pts[:, None] - self.x_[None, :]) / self.dx_
        w_vals = np.sinc(u)  # np.sinc(t) = sin(pi*t)/(pi*t)

        win_name = self.window.lower()
        if win_name != "none" or self.radius is not None:
            rad = float(self.radius) if self.radius is not None else float(min(self.x_.size - 1, 16))
            w_vals = w_vals * _window_taper(u / max(rad, 1e-12), win_name, self.kaiser_beta)

        if self.normalize:
            denom = np.sum(w_vals, axis=1)
            safe = np.abs(denom) > 1e-12
            out = np.zeros(pts.size, dtype=np.float64)
            out[safe] = (w_vals[safe] @ self.y_) / denom[safe]
        else:
            out = w_vals @ self.y_

        return out[0] if scalar else out.reshape(xq.shape)


class LanczosInterpolator(BaseInterpolator):
    """Lanczos resampling interpolator (`sinc(u) * sinc(u / a)` for `|u| < a`).

    Parameters
    ----------
    a : int, default=3
        Lanczos kernel lobe parameter (`2*a` taps, typically `2` or `3`).
    normalize : bool, default=True
        Enforces exact constant reproduction via partition-of-unity normalization.
    boundary : {'reflect', 'clamp', 'zero'}, default='reflect'
        Signal boundary extension for kernel taps extending past endpoints.
    """

    def __init__(
        self,
        a: int = 3,
        normalize: bool = True,
        boundary: Literal["reflect", "clamp", "zero"] = "reflect",
    ) -> None:
        self.a = a
        self.normalize = normalize
        self.boundary = boundary

    def _fit(self, x, y, **kwargs) -> None:
        if self.a < 1:
            raise ValueError("`a` must be >= 1.")
        if self.boundary not in ("reflect", "clamp", "zero"):
            raise ValueError("`boundary` must be 'reflect', 'clamp', or 'zero'.")
        val = validate_1d_xy(x, y, allow_nan=False, require_strictly_increasing=True, sort_x=True, min_points=2)
        is_uni, dx = check_uniform_spacing(val.x, rtol=1e-4)
        if not is_uni:
            raise ValueError("LanczosInterpolator requires uniformly spaced `x` coordinates.")
        self.x_ = val.x
        self.y_ = val.y
        self.dx_ = dx
        self._is_fitted = True

    def _sample_padded(self, idx: np.ndarray) -> np.ndarray:
        n = self.y_.size
        if self.boundary == "clamp":
            return self.y_[np.clip(idx, 0, n - 1)]
        if self.boundary == "zero":
            valid = (idx >= 0) & (idx < n)
            out = np.zeros(idx.shape, dtype=np.float64)
            out[valid] = self.y_[idx[valid]]
            return out
        # 'reflect'
        period = 2 * n - 2
        if period <= 0:
            return self.y_[np.zeros_like(idx)]
        m = np.mod(idx, period)
        m = np.where(m >= n, period - m, m)
        return self.y_[m]

    def _predict(self, x_new) -> np.ndarray:
        xq = np.asarray(x_new, dtype=np.float64)
        scalar = xq.ndim == 0
        pts = np.atleast_1d(xq).ravel()

        t = (pts - self.x_[0]) / self.dx_
        i0 = np.floor(t).astype(np.int64)
        offsets = np.arange(-self.a + 1, self.a + 1, dtype=np.int64)
        nbr_idx = i0[:, None] + offsets[None, :]
        u = t[:, None] - nbr_idx.astype(np.float64)

        mask = np.abs(u) < float(self.a)
        w = np.where(mask, np.sinc(u) * np.sinc(u / float(self.a)), 0.0)
        y_nbr = self._sample_padded(nbr_idx)

        if self.normalize:
            denom = np.sum(w, axis=1)
            safe = np.abs(denom) > 1e-12
            out = np.zeros(pts.size, dtype=np.float64)
            out[safe] = np.sum(w[safe] * y_nbr[safe], axis=1) / denom[safe]
        else:
            out = np.sum(w * y_nbr, axis=1)

        return out[0] if scalar else out.reshape(xq.shape)


def sinc_interp(
    x,
    y,
    x_new,
    *,
    window: Literal["none", "hann", "hamming", "blackman", "kaiser"] = "blackman",
    radius: Optional[int] = None,
    kaiser_beta: float = 8.0,
    normalize: bool = True,
) -> np.ndarray:
    """Evaluate windowed Sinc interpolation on uniformly sampled data."""
    return SincInterpolator(
        window=window, radius=radius, kaiser_beta=kaiser_beta, normalize=normalize
    ).fit(x, y).predict(x_new)


def lanczos_interp(
    x,
    y,
    x_new,
    *,
    a: int = 3,
    normalize: bool = True,
    boundary: Literal["reflect", "clamp", "zero"] = "reflect",
) -> np.ndarray:
    """Evaluate Lanczos resampling interpolation on uniformly sampled data."""
    return LanczosInterpolator(a=a, normalize=normalize, boundary=boundary).fit(x, y).predict(x_new)
