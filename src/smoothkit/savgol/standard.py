"""Standard and non-uniform Savitzky-Golay smoother."""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from ..base import BaseSmoother, SmoothingResult
from ..diagnostics.noise import estimate_noise
from ._core import apply_savgol_1d, local_poly_fit


class SavitzkyGolay(BaseSmoother):
    """Savitzky-Golay smoother supporting non-uniform grids, NaNs, weights, and kernels.

    Parameters
    ----------
    window_length : int, default=11
        Number of points in the local polynomial window (odd for uniform convolution).
    polyorder : int, default=3
        Degree of the local polynomial fit.
    deriv : int, default=0
        Derivative order to compute (`0` for smoothed signal).
    mode : {'interp', 'mirror', 'nearest', 'constant', 'wrap'}, default='interp'
        Boundary handling mode on uniform complete grids.
    kernel : {'uniform', 'tricube', 'epanechnikov', 'biweight', 'gaussian'}, default='uniform'
        Local distance weighting kernel inside each window.
    window_radius : float, optional
        Optional physical window half-width in `x` units (overrides `window_length`
        when points fall inside `[x0 - window_radius, x0 + window_radius]`).
    cval : float, default=0.0
        Fill value when `mode='constant'`.
    """

    def __init__(
        self,
        window_length: int = 11,
        polyorder: int = 3,
        deriv: int = 0,
        mode: str = "interp",
        kernel: str = "uniform",
        window_radius: Optional[float] = None,
        cval: float = 0.0,
    ) -> None:
        self.window_length = window_length
        self.polyorder = polyorder
        self.deriv = deriv
        self.mode = mode
        self.kernel = kernel
        self.window_radius = window_radius
        self.cval = cval

    def _fit(self, x_or_y, y=None, *, weights=None) -> SmoothingResult:
        val = self._validate_1d(x_or_y, y, weights=weights, sort_x=True)
        self._weights_sorted_ = val.weights
        self._valid_mask_sorted_ = val.valid_mask
        self._inv_order_ = val.inv_order

        y_smooth_s, lev_s, vf_s = apply_savgol_1d(
            val.x,
            val.y,
            self.window_length,
            self.polyorder,
            deriv=self.deriv,
            mode=self.mode,
            cval=self.cval,
            kernel=self.kernel,
            weights=val.weights,
            window_radius=self.window_radius,
            valid_mask=val.valid_mask,
        )

        sigma = estimate_noise(val.y, x=val.x)
        std_err_s = sigma * np.sqrt(np.maximum(vf_s, 0.0))
        edf = float(np.sum(lev_s)) if self.deriv == 0 else None

        self._x_sorted_ = val.x
        self._y_sorted_ = val.y

        if val.inv_order is not None:
            x_out = val.x[val.inv_order]
            y_orig = val.y[val.inv_order]
            y_smooth = y_smooth_s[val.inv_order]
            std_err = std_err_s[val.inv_order]
        else:
            x_out = val.x
            y_orig = val.y
            y_smooth = y_smooth_s
            std_err = std_err_s

        self._raw_y_ = y_orig
        residuals = y_orig - y_smooth if self.deriv == 0 else np.full_like(y_orig, np.nan)

        return SmoothingResult(
            y_smooth=y_smooth,
            x=x_out,
            residuals=residuals,
            std_err=std_err,
            edf=edf,
            sigma=sigma,
            params={
                "window_length": self.window_length,
                "polyorder": self.polyorder,
                "deriv": self.deriv,
                "kernel": self.kernel,
            },
        )

    def _predict_or_deriv(self, x_new: np.ndarray, deriv_order: int) -> np.ndarray:
        valid_pos = np.flatnonzero(self._valid_mask_sorted_ & (self._weights_sorted_ > 0))
        if valid_pos.size == 0:
            return np.full(x_new.shape, np.nan, dtype=np.float64)
        xv = self._x_sorted_[valid_pos]
        yv = self._y_sorted_[valid_pos]
        wv = self._weights_sorted_[valid_pos]
        m = xv.size
        k = min(m, max(self.window_length, self.polyorder + 1))

        out = np.empty(x_new.size, dtype=np.float64)
        for idx, x0 in enumerate(x_new.ravel()):
            if self.window_radius is not None:
                lo = int(np.searchsorted(xv, x0 - self.window_radius, side="left"))
                hi = int(np.searchsorted(xv, x0 + self.window_radius, side="right"))
                if hi - lo < self.polyorder + 2:
                    dists = np.abs(xv - x0)
                    sel = np.argpartition(dists, min(k - 1, m - 1))[:k]
                    val, _, _ = local_poly_fit(
                        xv[sel], yv[sel], float(x0), self.polyorder,
                        w_loc=wv[sel], deriv=deriv_order, kernel=self.kernel
                    )
                else:
                    val, _, _ = local_poly_fit(
                        xv[lo:hi], yv[lo:hi], float(x0), self.polyorder,
                        w_loc=wv[lo:hi], deriv=deriv_order, kernel=self.kernel,
                        radius=self.window_radius,
                    )
            else:
                # Sorted two-pointer neighborhood
                pos = int(np.searchsorted(xv, x0, side="left"))
                lo = max(0, pos - k)
                hi = min(m, pos + k)
                x_cand = xv[lo:hi]
                if x_cand.size > k:
                    sel = np.argpartition(np.abs(x_cand - x0), k - 1)[:k]
                    x_loc = x_cand[sel]
                    y_loc = yv[lo:hi][sel]
                    w_loc = wv[lo:hi][sel]
                else:
                    x_loc = x_cand
                    y_loc = yv[lo:hi]
                    w_loc = wv[lo:hi]
                val, _, _ = local_poly_fit(
                    x_loc, y_loc, float(x0), self.polyorder,
                    w_loc=w_loc, deriv=deriv_order, kernel=self.kernel,
                )
            out[idx] = val
        return out.reshape(x_new.shape)

    def _predict(self, x_new: np.ndarray) -> np.ndarray:
        return self._predict_or_deriv(x_new, deriv_order=self.deriv)

    def _derivative(self, x_new: np.ndarray, order: int = 1) -> np.ndarray:
        return self._predict_or_deriv(x_new, deriv_order=order)


def savgol(
    x_or_y,
    y=None,
    *,
    window_length: int = 11,
    polyorder: int = 3,
    deriv: int = 0,
    mode: str = "interp",
    kernel: str = "uniform",
    window_radius: Optional[float] = None,
    cval: float = 0.0,
    weights=None,
    return_result: bool = False,
) -> Union[np.ndarray, SmoothingResult]:
    """Apply Savitzky-Golay smoothing or differentiation.

    Supports `savgol(y, ...)` and `savgol(x, y, ...)` with non-uniform `x`,
    NaN handling, sample weights, and local kernels.
    """
    est = SavitzkyGolay(
        window_length=window_length,
        polyorder=polyorder,
        deriv=deriv,
        mode=mode,
        kernel=kernel,
        window_radius=window_radius,
        cval=cval,
    ).fit(x_or_y, y, weights=weights)
    return est.result_ if return_result else est.y_smooth_
