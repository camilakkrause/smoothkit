"""Shape-preserving and monotone 1D interpolators (Steffen, Fritsch-Carlson, Modified Akima)."""

from __future__ import annotations

from typing import Literal, Optional, Tuple, Union

import numpy as np
from scipy.interpolate import PPoly

from .._validation import validate_1d_xy
from ..base import BaseInterpolator


def _hermite_to_ppoly(
    x: np.ndarray,
    y: np.ndarray,
    d_out: np.ndarray,
    d_in: Optional[np.ndarray] = None,
    *,
    extrapolate: Union[bool, Literal["clamp", "linear", "nan", "raise"]] = "clamp",
) -> PPoly:
    """Construct a `PPoly` from nodes `(x, y)` and outgoing/incoming slopes."""
    if d_in is None:
        d_in = d_out
    h = np.diff(x)
    s = np.diff(y) / h
    d0 = d_out[:-1]
    d1 = d_in[1:]

    c0 = y[:-1]
    c1 = d0
    c2 = (3.0 * s - 2.0 * d0 - d1) / h
    c3 = (d0 + d1 - 2.0 * s) / (h * h)
    c = np.vstack([c3, c2, c1, c0])
    pp_extrap = True if extrapolate is True else False
    return PPoly(c, x, extrapolate=pp_extrap)


def _eval_ppoly_extrap(
    pp: PPoly,
    x_nodes: np.ndarray,
    y_nodes: np.ndarray,
    d_out: np.ndarray,
    d_in: np.ndarray,
    x_new,
    extrapolate: Union[bool, Literal["clamp", "linear", "nan", "raise"]],
    deriv_order: int = 0,
) -> np.ndarray:
    xq = np.asarray(x_new, dtype=np.float64)
    scalar = xq.ndim == 0
    pts = np.atleast_1d(xq).astype(np.float64)
    x_min, x_max = float(x_nodes[0]), float(x_nodes[-1])
    out_bounds = (pts < x_min) | (pts > x_max)

    if extrapolate == "raise" and np.any(out_bounds):
        raise ValueError("Query points fall outside interpolation domain with extrapolate='raise'.")

    if deriv_order == 0:
        out = pp(pts)
    else:
        out = pp.derivative(deriv_order)(pts)

    if np.any(out_bounds):
        lo = pts < x_min
        hi = pts > x_max
        if extrapolate == "clamp":
            if deriv_order == 0:
                out[lo] = y_nodes[0]
                out[hi] = y_nodes[-1]
            else:
                out[out_bounds] = 0.0
        elif extrapolate == "linear":
            if deriv_order == 0:
                out[lo] = y_nodes[0] + d_out[0] * (pts[lo] - x_min)
                out[hi] = y_nodes[-1] + d_in[-1] * (pts[hi] - x_max)
            elif deriv_order == 1:
                out[lo] = d_out[0]
                out[hi] = d_in[-1]
            else:
                out[out_bounds] = 0.0
        elif extrapolate == "nan" or extrapolate is False:
            out[out_bounds] = np.nan

    return out[0] if scalar else out.reshape(xq.shape)


def _steffen_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = x.size
    if n == 2:
        s = (y[1] - y[0]) / (x[1] - x[0])
        return np.array([s, s], dtype=np.float64)

    h = np.diff(x)
    s = np.diff(y) / h
    d = np.zeros(n, dtype=np.float64)

    for i in range(1, n - 1):
        if s[i - 1] * s[i] <= 0.0:
            d[i] = 0.0
        else:
            p_i = (s[i - 1] * h[i] + s[i] * h[i - 1]) / (h[i - 1] + h[i])
            bound = 2.0 * min(abs(s[i - 1]), abs(s[i]))
            d[i] = np.sign(s[i]) * min(abs(p_i), bound)

    # Left endpoint
    p0 = s[0] * (1.0 + h[0] / (h[0] + h[1])) - s[1] * (h[0] / (h[0] + h[1]))
    if p0 * s[0] <= 0.0:
        d[0] = 0.0
    elif abs(p0) > 2.0 * abs(s[0]):
        d[0] = 2.0 * s[0]
    else:
        d[0] = p0

    # Right endpoint
    pn = s[-1] * (1.0 + h[-1] / (h[-1] + h[-2])) - s[-2] * (h[-1] / (h[-1] + h[-2]))
    if pn * s[-1] <= 0.0:
        d[-1] = 0.0
    elif abs(pn) > 2.0 * abs(s[-1]):
        d[-1] = 2.0 * s[-1]
    else:
        d[-1] = pn

    return d


def _fritsch_carlson_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = x.size
    h = np.diff(x)
    s = np.diff(y) / h
    if n == 2:
        return np.array([s[0], s[0]], dtype=np.float64)

    d = np.zeros(n, dtype=np.float64)
    for i in range(1, n - 1):
        if s[i - 1] * s[i] > 0.0:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            d[i] = (w1 + w2) / (w1 / s[i - 1] + w2 / s[i])

    # One-sided endpoints with monotonicity bound
    d[0] = ((2.0 * h[0] + h[1]) * s[0] - h[0] * s[1]) / (h[0] + h[1])
    if np.sign(d[0]) != np.sign(s[0]):
        d[0] = 0.0
    elif np.sign(s[0]) != np.sign(s[1]) and abs(d[0]) > 3.0 * abs(s[0]):
        d[0] = 3.0 * s[0]

    d[-1] = ((2.0 * h[-1] + h[-2]) * s[-1] - h[-1] * s[-2]) / (h[-1] + h[-2])
    if np.sign(d[-1]) != np.sign(s[-1]):
        d[-1] = 0.0
    elif np.sign(s[-1]) != np.sign(s[-2]) and abs(d[-1]) > 3.0 * abs(s[-1]):
        d[-1] = 3.0 * s[-1]

    # Fritsch-Carlson circle projection: alpha^2 + beta^2 <= 9
    for i in range(n - 1):
        if abs(s[i]) <= 1e-30:
            d[i] = 0.0
            d[i + 1] = 0.0
        else:
            alpha = d[i] / s[i]
            beta = d[i + 1] / s[i]
            rad2 = alpha * alpha + beta * beta
            if rad2 > 9.0:
                tau = 3.0 / np.sqrt(rad2)
                d[i] = tau * alpha * s[i]
                d[i + 1] = tau * beta * s[i]

    return d


def _makima_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = x.size
    h = np.diff(x)
    s = np.diff(y) / h
    if n == 2:
        return np.array([s[0], s[0]], dtype=np.float64)
    if n == 3:
        d1 = (s[0] * h[1] + s[1] * h[0]) / (h[0] + h[1])
        return np.array([s[0], d1, s[1]], dtype=np.float64)

    # Extrapolate 2 virtual secant slopes on each end (Akima 1970)
    m = np.empty(n + 3, dtype=np.float64)
    m[2:-2] = s
    m[1] = 2.0 * s[0] - s[1]
    m[0] = 2.0 * m[1] - s[0]
    m[-2] = 2.0 * s[-1] - s[-2]
    m[-1] = 2.0 * m[-2] - s[-1]

    d = np.empty(n, dtype=np.float64)
    for i in range(n):
        # Secants around node i are m[i], m[i+1], m[i+2], m[i+3]
        w1 = abs(m[i + 3] - m[i + 2]) + 0.5 * abs(m[i + 3] + m[i + 2])
        w2 = abs(m[i + 1] - m[i]) + 0.5 * abs(m[i + 1] + m[i])
        denom = w1 + w2
        if denom <= 1e-30:
            d[i] = 0.5 * (m[i + 1] + m[i + 2])
        else:
            d[i] = (w1 * m[i + 1] + w2 * m[i + 2]) / denom
    return d


class _BaseHermiteInterpolator(BaseInterpolator):
    def __init__(
        self,
        extrapolate: Union[bool, Literal["clamp", "linear", "nan", "raise"]] = "clamp",
    ) -> None:
        self.extrapolate = extrapolate

    def _compute_slopes(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _fit(self, x, y, **kwargs) -> None:
        val = validate_1d_xy(x, y, allow_nan=False, require_strictly_increasing=True, sort_x=True, min_points=2)
        self.x_ = val.x
        self.y_ = val.y
        self.slopes_ = self._compute_slopes(self.x_, self.y_)
        self.ppoly_ = _hermite_to_ppoly(self.x_, self.y_, self.slopes_, extrapolate=self.extrapolate)
        self._is_fitted = True

    def _predict(self, x_new) -> np.ndarray:
        return _eval_ppoly_extrap(
            self.ppoly_, self.x_, self.y_, self.slopes_, self.slopes_, x_new, self.extrapolate, deriv_order=0
        )

    def _derivative(self, x_new, order: int = 1) -> np.ndarray:
        return _eval_ppoly_extrap(
            self.ppoly_, self.x_, self.y_, self.slopes_, self.slopes_, x_new, self.extrapolate, deriv_order=order
        )

    def _integrate(self, a: float, b: float) -> float:
        lo_b, hi_b = min(a, b), max(a, b)
        if self.extrapolate is True or (lo_b >= self.x_[0] and hi_b <= self.x_[-1]):
            return float(self.ppoly_.integrate(a, b))
        return super()._integrate(a, b)


class SteffenInterpolator(_BaseHermiteInterpolator):
    """Steffen (1990) strictly monotonic $C^1$ piecewise cubic interpolator (zero overshoot)."""

    def _compute_slopes(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return _steffen_slopes(x, y)


class FritschCarlsonInterpolator(_BaseHermiteInterpolator):
    """Fritsch-Carlson (1980) monotone piecewise cubic Hermite interpolator."""

    def _compute_slopes(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return _fritsch_carlson_slopes(x, y)


class ModifiedAkimaInterpolator(_BaseHermiteInterpolator):
    """Modified Akima (`makima`) $C^1$ cubic interpolator suppressing flat-region overshoot."""

    def _compute_slopes(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return _makima_slopes(x, y)


def steffen_interp(
    x,
    y,
    x_new,
    *,
    extrapolate: Union[bool, Literal["clamp", "linear", "nan", "raise"]] = "clamp",
) -> np.ndarray:
    """Evaluate Steffen strictly monotonic cubic interpolation at `x_new`."""
    return SteffenInterpolator(extrapolate=extrapolate).fit(x, y).predict(x_new)


def fritsch_carlson_interp(
    x,
    y,
    x_new,
    *,
    extrapolate: Union[bool, Literal["clamp", "linear", "nan", "raise"]] = "clamp",
) -> np.ndarray:
    """Evaluate Fritsch-Carlson monotone cubic interpolation at `x_new`."""
    return FritschCarlsonInterpolator(extrapolate=extrapolate).fit(x, y).predict(x_new)


def makima_interp(
    x,
    y,
    x_new,
    *,
    extrapolate: Union[bool, Literal["clamp", "linear", "nan", "raise"]] = "clamp",
) -> np.ndarray:
    """Evaluate Modified Akima (`makima`) interpolation at `x_new`."""
    return ModifiedAkimaInterpolator(extrapolate=extrapolate).fit(x, y).predict(x_new)
