"""Catmull-Rom, Kochanek-Bartels (TCB), and $C^2$ Exponential Tension Splines."""

from __future__ import annotations

from typing import Literal, Optional, Tuple, Union

import numpy as np
from scipy.linalg import solve_banded

from .._validation import validate_1d_xy
from ..base import BaseInterpolator
from .monotone import _eval_ppoly_extrap, _hermite_to_ppoly


class CatmullRomInterpolator(BaseInterpolator):
    """Catmull-Rom spline interpolator (uniform, centripetal, or chordal; 1D or parametric ND).

    Parameters
    ----------
    alpha : float, default=0.5
        Parameterization exponent: `0.0` (uniform), `0.5` (centripetal, avoids cusps),
        `1.0` (chordal).
    extrapolate : bool or {'clamp', 'linear', 'nan', 'raise'}, default='clamp'
        Boundary handling for out-of-domain queries.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        extrapolate: Union[bool, Literal["clamp", "linear", "nan", "raise"]] = "clamp",
    ) -> None:
        self.alpha = alpha
        self.extrapolate = extrapolate

    def fit(self, x, y=None, **kwargs):
        """Fit Catmull-Rom spline to 1D `(x, y)` or parametric ND curve `y` (`y=None`)."""
        self._fit(x, y, **kwargs)
        return self

    def _fit(self, x, y=None, **kwargs) -> None:
        if y is None:
            pts = np.asarray(x, dtype=np.float64)
            if pts.ndim == 1:
                # 1D y with implicit x = 0..n-1
                self._is_parametric_ = False
                self._fit_1d(np.arange(pts.size, dtype=np.float64), pts)
                return
            if pts.ndim != 2 or pts.shape[0] < 2:
                raise ValueError("Parametric Catmull-Rom expects 2D array of shape (n >= 2, d).")
            self._is_parametric_ = True
            diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            dt = np.maximum(diffs, 1e-12) ** self.alpha
            t = np.concatenate([[0.0], np.cumsum(dt)])
            t /= max(t[-1], 1e-12)
            self.t_ = t
            self.pts_ = pts.copy()
            self.ppolys_ = []
            for col in range(pts.shape[1]):
                slopes = self._catmull_slopes(t, pts[:, col])
                self.ppolys_.append(_hermite_to_ppoly(t, pts[:, col], slopes, extrapolate=self.extrapolate))
            self._is_fitted = True
            return

        y_arr = np.asarray(y, dtype=np.float64)
        if y_arr.ndim == 2:
            self._is_parametric_ = True
            t_arr = np.asarray(x, dtype=np.float64)
            if t_arr.ndim != 1 or t_arr.size != y_arr.shape[0] or np.any(np.diff(t_arr) <= 0):
                raise ValueError("Parametric parameter `x` must be strictly increasing 1D array.")
            self.t_ = t_arr.copy()
            self.pts_ = y_arr.copy()
            self.ppolys_ = [
                _hermite_to_ppoly(self.t_, y_arr[:, c], self._catmull_slopes(self.t_, y_arr[:, c]), extrapolate=self.extrapolate)
                for c in range(y_arr.shape[1])
            ]
            self._is_fitted = True
            return

        self._is_parametric_ = False
        val = validate_1d_xy(x, y, allow_nan=False, require_strictly_increasing=True, sort_x=True, min_points=2)
        self._fit_1d(val.x, val.y)

    def _catmull_slopes(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        n = x.size
        h = np.diff(x)
        s = np.diff(y) / h
        if n == 2:
            return np.array([s[0], s[0]], dtype=np.float64)
        d = np.empty(n, dtype=np.float64)
        w = h ** self.alpha
        for i in range(1, n - 1):
            denom = w[i - 1] + w[i]
            d[i] = (w[i] * s[i - 1] + w[i - 1] * s[i]) / denom
        # Endpoints via quadratic extrapolation of slopes
        d[0] = s[0] - (w[0] / (w[0] + w[1])) * (s[1] - s[0])
        d[-1] = s[-1] + (w[-1] / (w[-1] + w[-2])) * (s[-1] - s[-2])
        return d

    def _fit_1d(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x_ = x
        self.y_ = y
        self.slopes_ = self._catmull_slopes(x, y)
        self.ppoly_ = _hermite_to_ppoly(x, y, self.slopes_, extrapolate=self.extrapolate)
        self._is_fitted = True

    def _predict(self, x_new) -> np.ndarray:
        if self._is_parametric_:
            tq = np.atleast_1d(np.asarray(x_new, dtype=np.float64))
            cols = [pp(np.clip(tq, self.t_[0], self.t_[-1])) for pp in self.ppolys_]
            return np.column_stack(cols)
        return _eval_ppoly_extrap(
            self.ppoly_, self.x_, self.y_, self.slopes_, self.slopes_, x_new, self.extrapolate, deriv_order=0
        )

    def _derivative(self, x_new, order: int = 1) -> np.ndarray:
        if self._is_parametric_:
            tq = np.atleast_1d(np.asarray(x_new, dtype=np.float64))
            cols = [pp.derivative(order)(np.clip(tq, self.t_[0], self.t_[-1])) for pp in self.ppolys_]
            return np.column_stack(cols)
        return _eval_ppoly_extrap(
            self.ppoly_, self.x_, self.y_, self.slopes_, self.slopes_, x_new, self.extrapolate, deriv_order=order
        )

    def _integrate(self, a: float, b: float) -> float:
        if self._is_parametric_:
            raise NotImplementedError("Definite integral is defined for 1D splines only.")
        lo_b, hi_b = min(a, b), max(a, b)
        if self.extrapolate is True or (lo_b >= self.x_[0] and hi_b <= self.x_[-1]):
            return float(self.ppoly_.integrate(a, b))
        return super()._integrate(a, b)


class KochanekBartelsInterpolator(BaseInterpolator):
    """Kochanek-Bartels (TCB) spline with Tension, Continuity, and Bias controls.

    Parameters
    ----------
    tension : float, default=0.0
        Controls tangent magnitude (`+1` shrinks knot tangents toward zero for tight stops;
        `-1` loosens curves).
    continuity : float, default=0.0
        Controls corner sharpness (`0` = $C^1$ smooth; negative creates sharp corners).
    bias : float, default=0.0
        Controls overshoot direction (`+1` overshoots forward, `-1` undershoots).
    extrapolate : bool or {'clamp', 'linear', 'nan', 'raise'}, default='clamp'
        Boundary extrapolation mode.
    """

    def __init__(
        self,
        tension: float = 0.0,
        continuity: float = 0.0,
        bias: float = 0.0,
        extrapolate: Union[bool, Literal["clamp", "linear", "nan", "raise"]] = "clamp",
    ) -> None:
        self.tension = tension
        self.continuity = continuity
        self.bias = bias
        self.extrapolate = extrapolate

    def _fit(self, x, y, **kwargs) -> None:
        val = validate_1d_xy(x, y, allow_nan=False, require_strictly_increasing=True, sort_x=True, min_points=2)
        xv = val.x
        yv = val.y
        n = xv.size
        h = np.diff(xv)
        s = np.diff(yv) / h

        if n == 2:
            d_out = np.array([s[0], s[0]], dtype=np.float64)
            d_in = d_out.copy()
        else:
            t, c, b = self.tension, self.continuity, self.bias
            d_out = np.empty(n, dtype=np.float64)
            d_in = np.empty(n, dtype=np.float64)
            for i in range(1, n - 1):
                d_out[i] = 0.5 * (
                    (1.0 - t) * (1.0 + b) * (1.0 - c) * s[i - 1]
                    + (1.0 - t) * (1.0 - b) * (1.0 + c) * s[i]
                )
                d_in[i] = 0.5 * (
                    (1.0 - t) * (1.0 + b) * (1.0 + c) * s[i - 1]
                    + (1.0 - t) * (1.0 - b) * (1.0 - c) * s[i]
                )

            d_out[0] = (1.0 - t) * s[0]
            d_in[0] = d_out[0]
            d_in[-1] = (1.0 - t) * s[-1]
            d_out[-1] = d_in[-1]

        self.x_ = xv
        self.y_ = yv
        self.d_out_ = d_out
        self.d_in_ = d_in
        self.ppoly_ = _hermite_to_ppoly(xv, yv, d_out, d_in, extrapolate=self.extrapolate)
        self._is_fitted = True

    def _predict(self, x_new) -> np.ndarray:
        return _eval_ppoly_extrap(
            self.ppoly_, self.x_, self.y_, self.d_out_, self.d_in_, x_new, self.extrapolate, deriv_order=0
        )

    def _derivative(self, x_new, order: int = 1) -> np.ndarray:
        return _eval_ppoly_extrap(
            self.ppoly_, self.x_, self.y_, self.d_out_, self.d_in_, x_new, self.extrapolate, deriv_order=order
        )

    def _integrate(self, a: float, b: float) -> float:
        lo_b, hi_b = min(a, b), max(a, b)
        if self.extrapolate is True or (lo_b >= self.x_[0] and hi_b <= self.x_[-1]):
            return float(self.ppoly_.integrate(a, b))
        return super()._integrate(a, b)


# --- Overflow- and cancellation-safe helpers for C2 Exponential Tension Splines ---

def _alpha_beta_tau(tau: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute `alpha(tau) = coth(tau)/tau - 1/tau^2` and `beta(tau) = 1/tau^2 - 1/(tau*sinh(tau))`."""
    alpha = np.empty_like(tau)
    beta = np.empty_like(tau)

    small = tau < 1e-2
    mid = (~small) & (tau <= 40.0)
    large = tau > 40.0

    if np.any(small):
        t2 = tau[small] ** 2
        t4 = t2 * t2
        alpha[small] = 1.0 / 3.0 - t2 / 45.0 + 2.0 * t4 / 945.0
        beta[small] = 1.0 / 6.0 - 7.0 * t2 / 360.0 + 31.0 * t4 / 15120.0

    if np.any(mid):
        tm = tau[mid]
        sh = np.sinh(tm)
        ch = np.cosh(tm)
        alpha[mid] = ch / (tm * sh) - 1.0 / (tm * tm)
        beta[mid] = 1.0 / (tm * tm) - 1.0 / (tm * sh)

    if np.any(large):
        tl = tau[large]
        e2 = np.exp(-2.0 * tl)
        coth_l = (1.0 + e2) / (1.0 - e2)
        alpha[large] = coth_l / tl - 1.0 / (tl * tl)
        beta[large] = 1.0 / (tl * tl) - 2.0 * np.exp(-tl) / (tl * (1.0 - e2))

    return alpha, beta


def _phi_eval(h: float, tau: float, t: np.ndarray, deriv: int = 0) -> np.ndarray:
    """Evaluate `(sinh(tau*t)/sinh(tau) - t) / sigma^2` and its derivatives w.r.t. `u = h * t`."""
    if deriv == 0:
        if tau < 1e-2:
            t2 = tau * tau
            return (h * h) * (t * (t * t - 1.0) / 6.0 + t2 * t * (t * t - 1.0) * (3.0 * t * t - 7.0) / 360.0)
        if tau <= 40.0:
            ratio = np.sinh(tau * t) / np.sinh(tau)
        else:
            ratio = np.exp(-tau * (1.0 - t)) * (1.0 - np.exp(-2.0 * tau * t)) / (1.0 - np.exp(-2.0 * tau))
        return (h * h / (tau * tau)) * (ratio - t)

    if deriv == 1:
        if tau < 1e-2:
            t2 = tau * tau
            return h * ((3.0 * t * t - 1.0) / 6.0 + t2 * (15.0 * (t ** 4) - 30.0 * t * t + 7.0) / 360.0)
        if tau <= 40.0:
            ratio = np.cosh(tau * t) / (tau * np.sinh(tau))
        else:
            ratio = np.exp(-tau * (1.0 - t)) * (1.0 + np.exp(-2.0 * tau * t)) / (tau * (1.0 - np.exp(-2.0 * tau)))
        return h * (ratio - 1.0 / (tau * tau))

    # deriv == 2: simply sinh(tau * t) / sinh(tau)
    if tau < 1e-2:
        t2 = tau * tau
        return t + t2 * t * (t * t - 1.0) / 6.0
    if tau <= 40.0:
        return np.sinh(tau * t) / np.sinh(tau)
    return np.exp(-tau * (1.0 - t)) * (1.0 - np.exp(-2.0 * tau * t)) / (1.0 - np.exp(-2.0 * tau))


def _phi_antideriv(h: float, tau: float, t: np.ndarray) -> np.ndarray:
    """Antiderivative of `_phi_eval(h, tau, t, deriv=0)` w.r.t. `u = h * t`."""
    if tau < 1e-2:
        t2 = tau * tau
        # Integrate h^2 [ (t^3 - t)/6 + tau^2 (3 t^5 - 10 t^3 + 7 t)/360 ] * h dt
        poly = (0.25 * t ** 4 - 0.5 * t * t) / 6.0 + t2 * (0.5 * t ** 6 - 2.5 * t ** 4 + 3.5 * t * t) / 360.0
        return (h ** 3) * poly
    if tau <= 40.0:
        term1 = np.cosh(tau * t) / (tau ** 3 * np.sinh(tau))
    else:
        term1 = np.exp(-tau * (1.0 - t)) * (1.0 + np.exp(-2.0 * tau * t)) / ((tau ** 3) * (1.0 - np.exp(-2.0 * tau)))
    term2 = (t * t) / (2.0 * tau * tau)
    return (h ** 3) * (term1 - term2)


class TensionSplineInterpolator(BaseInterpolator):
    """Exact $C^2$ Schweikert-Cline exponential tension spline interpolator.

    As `tension -> 0`, reduces smoothly to the natural/clamped $C^2$ cubic spline.
    As `tension -> infinity`, approaches piecewise linear without oscillations or overflow.

    Parameters
    ----------
    tension : float, default=1.0
        Non-negative tension factor `sigma >= 0`.
    bc_type : {'natural', 'clamped'}, default='natural'
        Endpoint boundary condition (`S''(x_0) = S''(x_n) = 0` or given 1st derivatives).
    bc_values : (float, float), optional
        First derivative slopes `(d_left, d_right)` when `bc_type='clamped'`.
    extrapolate : bool or {'linear', 'clamp', 'nan', 'raise'}, default='linear'
        Out-of-bounds query handling.
    """

    def __init__(
        self,
        tension: float = 1.0,
        bc_type: Literal["natural", "clamped"] = "natural",
        bc_values: Optional[Tuple[float, float]] = None,
        extrapolate: Union[bool, Literal["linear", "clamp", "nan", "raise"]] = "linear",
    ) -> None:
        self.tension = tension
        self.bc_type = bc_type
        self.bc_values = bc_values
        self.extrapolate = extrapolate

    def _fit(self, x, y, **kwargs) -> None:
        if self.tension < 0:
            raise ValueError("`tension` must be non-negative.")
        if self.bc_type not in ("natural", "clamped"):
            raise ValueError("`bc_type` must be 'natural' or 'clamped'.")

        val = validate_1d_xy(x, y, allow_nan=False, require_strictly_increasing=True, sort_x=True, min_points=2)
        xv = val.x
        yv = val.y
        n = xv.size
        h = np.diff(xv)
        s = np.diff(yv) / h
        sigma = float(self.tension)
        tau = sigma * h
        alpha, beta = _alpha_beta_tau(tau)

        # Solve tridiagonal system for z = S''(x_i)
        if n == 2 and self.bc_type == "natural":
            z = np.zeros(2, dtype=np.float64)
        else:
            ab = np.zeros((3, n), dtype=np.float64)
            rhs = np.zeros(n, dtype=np.float64)

            if self.bc_type == "natural":
                ab[1, 0] = 1.0
                ab[1, -1] = 1.0
                rhs[0] = 0.0
                rhs[-1] = 0.0
            else:
                if self.bc_values is None:
                    d_left, d_right = float(s[0]), float(s[-1])
                else:
                    d_left, d_right = float(self.bc_values[0]), float(self.bc_values[1])
                ab[1, 0] = h[0] * alpha[0]
                ab[0, 1] = h[0] * beta[0]
                rhs[0] = s[0] - d_left
                ab[2, -2] = h[-1] * beta[-1]
                ab[1, -1] = h[-1] * alpha[-1]
                rhs[-1] = d_right - s[-1]

            if n > 2:
                idx = np.arange(1, n - 1)
                ab[2, idx - 1] = h[idx - 1] * beta[idx - 1]
                ab[1, idx] = h[idx - 1] * alpha[idx - 1] + h[idx] * alpha[idx]
                ab[0, idx + 1] = h[idx] * beta[idx]
                rhs[idx] = s[idx] - s[idx - 1]

            z = solve_banded((1, 1), ab, rhs)

        self.x_ = xv
        self.y_ = yv
        self.h_ = h
        self.tau_ = tau
        self.z_ = z
        self._d0_ = self._eval_raw(np.array([xv[0]]), deriv=1)[0]
        self._dn_ = self._eval_raw(np.array([xv[-1]]), deriv=1)[0]
        self._is_fitted = True

    def _eval_raw(self, pts: np.ndarray, deriv: int = 0) -> np.ndarray:
        n = self.x_.size
        idx = np.searchsorted(self.x_, pts, side="right") - 1
        idx = np.clip(idx, 0, n - 2)
        out = np.empty(pts.size, dtype=np.float64)

        for seg in np.unique(idx):
            mask = idx == seg
            h_i = float(self.h_[seg])
            tau_i = float(self.tau_[seg])
            t = (pts[mask] - self.x_[seg]) / h_i
            z0 = float(self.z_[seg])
            z1 = float(self.z_[seg + 1])
            y0 = float(self.y_[seg])
            y1 = float(self.y_[seg + 1])

            if deriv == 0:
                p0 = _phi_eval(h_i, tau_i, 1.0 - t, deriv=0)
                p1 = _phi_eval(h_i, tau_i, t, deriv=0)
                out[mask] = y0 * (1.0 - t) + y1 * t + z0 * p0 + z1 * p1
            elif deriv == 1:
                p0 = -_phi_eval(h_i, tau_i, 1.0 - t, deriv=1)
                p1 = _phi_eval(h_i, tau_i, t, deriv=1)
                out[mask] = (y1 - y0) / h_i + z0 * p0 + z1 * p1
            elif deriv == 2:
                p0 = _phi_eval(h_i, tau_i, 1.0 - t, deriv=2)
                p1 = _phi_eval(h_i, tau_i, t, deriv=2)
                out[mask] = z0 * p0 + z1 * p1
            else:
                raise NotImplementedError("TensionSplineInterpolator analytical derivatives support orders 0, 1, 2.")
        return out

    def _predict(self, x_new) -> np.ndarray:
        xq = np.asarray(x_new, dtype=np.float64)
        scalar = xq.ndim == 0
        pts = np.atleast_1d(xq).ravel()
        x_min, x_max = float(self.x_[0]), float(self.x_[-1])
        out_b = (pts < x_min) | (pts > x_max)
        if self.extrapolate == "raise" and np.any(out_b):
            raise ValueError("Query points fall outside domain with extrapolate='raise'.")

        if self.extrapolate is True:
            out = self._eval_raw(pts, deriv=0)
        else:
            out = self._eval_raw(np.clip(pts, x_min, x_max), deriv=0)
            if np.any(out_b):
                lo = pts < x_min
                hi = pts > x_max
                if self.extrapolate == "linear":
                    out[lo] = self.y_[0] + self._d0_ * (pts[lo] - x_min)
                    out[hi] = self.y_[-1] + self._dn_ * (pts[hi] - x_max)
                elif self.extrapolate == "clamp":
                    out[lo] = self.y_[0]
                    out[hi] = self.y_[-1]
                elif self.extrapolate == "nan" or self.extrapolate is False:
                    out[out_b] = np.nan

        return out[0] if scalar else out.reshape(xq.shape)

    def _derivative(self, x_new, order: int = 1) -> np.ndarray:
        if order > 2:
            return super()._derivative(x_new, order=order)
        xq = np.asarray(x_new, dtype=np.float64)
        scalar = xq.ndim == 0
        pts = np.atleast_1d(xq).ravel()
        x_min, x_max = float(self.x_[0]), float(self.x_[-1])
        out_b = (pts < x_min) | (pts > x_max)
        if self.extrapolate == "raise" and np.any(out_b):
            raise ValueError("Query points fall outside domain with extrapolate='raise'.")
        if self.extrapolate is True:
            out = self._eval_raw(pts, deriv=order)
        else:
            out = self._eval_raw(np.clip(pts, x_min, x_max), deriv=order)
            if np.any(out_b):
                if self.extrapolate == "linear":
                    if order == 1:
                        out[pts < x_min] = self._d0_
                        out[pts > x_max] = self._dn_
                    else:
                        out[out_b] = 0.0
                elif self.extrapolate == "clamp":
                    out[out_b] = 0.0
                elif self.extrapolate == "nan" or self.extrapolate is False:
                    out[out_b] = np.nan
        return out[0] if scalar else out.reshape(xq.shape)

    def _integrate(self, a: float, b: float) -> float:
        if a == b:
            return 0.0
        sign = 1.0
        if a > b:
            a, b = b, a
            sign = -1.0
        if a < self.x_[0] or b > self.x_[-1]:
            return sign * super()._integrate(a, b)
        total = 0.0
        for seg in range(self.x_.size - 1):
            x0, x1 = float(self.x_[seg]), float(self.x_[seg + 1])
            lo, hi = max(a, x0), min(b, x1)
            if hi <= lo:
                continue
            h_i = float(self.h_[seg])
            tau_i = float(self.tau_[seg])
            t1, t2 = (lo - x0) / h_i, (hi - x0) / h_i
            y0, y1 = float(self.y_[seg]), float(self.y_[seg + 1])
            z0, z1 = float(self.z_[seg]), float(self.z_[seg + 1])

            lin = h_i * (y0 * ((1.0 - t1) ** 2 - (1.0 - t2) ** 2) * 0.5 + y1 * (t2 * t2 - t1 * t1) * 0.5)
            # Antiderivative of phi(1-t) w.r.t. u is -_phi_antideriv(1-t)
            a0 = -(_phi_antideriv(h_i, tau_i, np.array([1.0 - t2]))[0] - _phi_antideriv(h_i, tau_i, np.array([1.0 - t1]))[0])
            a1 = _phi_antideriv(h_i, tau_i, np.array([t2]))[0] - _phi_antideriv(h_i, tau_i, np.array([t1]))[0]
            total += lin + z0 * a0 + z1 * a1
        return sign * float(total)


def catmull_rom_interp(
    x,
    y,
    x_new,
    *,
    alpha: float = 0.5,
    extrapolate: Union[bool, Literal["clamp", "linear", "nan", "raise"]] = "clamp",
) -> np.ndarray:
    """Evaluate Catmull-Rom spline interpolation at `x_new`."""
    return CatmullRomInterpolator(alpha=alpha, extrapolate=extrapolate).fit(x, y).predict(x_new)


def kochanek_bartels_interp(
    x,
    y,
    x_new,
    *,
    tension: float = 0.0,
    continuity: float = 0.0,
    bias: float = 0.0,
    extrapolate: Union[bool, Literal["clamp", "linear", "nan", "raise"]] = "clamp",
) -> np.ndarray:
    """Evaluate Kochanek-Bartels (TCB) spline interpolation at `x_new`."""
    return KochanekBartelsInterpolator(
        tension=tension, continuity=continuity, bias=bias, extrapolate=extrapolate
    ).fit(x, y).predict(x_new)


def tension_spline_interp(
    x,
    y,
    x_new,
    *,
    tension: float = 1.0,
    bc_type: Literal["natural", "clamped"] = "natural",
    bc_values: Optional[Tuple[float, float]] = None,
    extrapolate: Union[bool, Literal["linear", "clamp", "nan", "raise"]] = "linear",
) -> np.ndarray:
    """Evaluate $C^2$ exponential tension spline interpolation at `x_new`."""
    return TensionSplineInterpolator(
        tension=tension, bc_type=bc_type, bc_values=bc_values, extrapolate=extrapolate
    ).fit(x, y).predict(x_new)
