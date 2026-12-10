"""Outlier-resistant IRLS Savitzky-Golay filter."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional, Union

import numpy as np
from scipy.ndimage import median_filter

from ..base import BaseSmoother, SmoothingResult
from ..diagnostics.noise import estimate_noise
from ._core import apply_savgol_1d
from .adaptive import AdaptiveSavitzkyGolay

_DEFAULT_TUNING = {
    "tukey": 4.685,
    "huber": 1.345,
    "cauchy": 2.385,
    "welsch": 2.985,
}


def _m_weights(r: np.ndarray, scale: float, loss: str, c: float) -> np.ndarray:
    u = np.abs(r) / (c * scale)
    l = loss.lower()
    if l == "tukey":
        return np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
    if l == "huber":
        return np.where(u <= 1.0, 1.0, 1.0 / np.maximum(u, 1e-12))
    if l == "cauchy":
        return 1.0 / (1.0 + u * u)
    if l == "welsch":
        return np.exp(-(u * u))
    raise ValueError(f"Unknown robust loss {loss!r}. Choose from {tuple(_DEFAULT_TUNING)}.")


class RobustSavitzkyGolay(BaseSmoother):
    """Outlier-resistant Savitzky-Golay filter via Iteratively Reweighted Least Squares (IRLS).

    Parameters
    ----------
    window_length : int, default=11
        Window length when `adaptive=False`.
    polyorder : int, default=3
        Polynomial order when `adaptive=False`.
    loss : {'tukey', 'huber', 'cauchy', 'welsch'}, default='tukey'
        M-estimator loss function for down-weighting outliers.
    c : float, optional
        Tuning constant (defaults to standard 95% efficiency constant for `loss`).
    max_iter : int, default=10
        Maximum IRLS iterations.
    tol : float, default=1e-4
        Convergence tolerance on relative change of the fitted signal.
    deriv : int, default=0
        Derivative order to compute after robust weights converge.
    mode : str, default='interp'
        Boundary handling mode.
    kernel : str, default='uniform'
        Spatial kernel inside local windows.
    adaptive : bool, default=False
        If True, uses `AdaptiveSavitzkyGolay` at each IRLS step (or final fit).
    adaptive_kwargs : dict, optional
        Extra keyword arguments forwarded to `AdaptiveSavitzkyGolay` when `adaptive=True`.
    """

    def __init__(
        self,
        window_length: int = 11,
        polyorder: int = 3,
        loss: Literal["tukey", "huber", "cauchy", "welsch"] = "tukey",
        c: Optional[float] = None,
        max_iter: int = 10,
        tol: float = 1e-4,
        deriv: int = 0,
        mode: str = "interp",
        kernel: str = "uniform",
        adaptive: bool = False,
        adaptive_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.window_length = window_length
        self.polyorder = polyorder
        self.loss = loss
        self.c = c
        self.max_iter = max_iter
        self.tol = tol
        self.deriv = deriv
        self.mode = mode
        self.kernel = kernel
        self.adaptive = adaptive
        self.adaptive_kwargs = adaptive_kwargs

    def _fit(self, x_or_y, y=None, *, weights=None) -> SmoothingResult:
        val = self._validate_1d(x_or_y, y, weights=weights, sort_x=True)
        x = val.x
        y_s = val.y
        base_w = val.weights
        valid = val.valid_mask
        n = x.size

        loss_l = self.loss.lower()
        if loss_l not in _DEFAULT_TUNING:
            raise ValueError(f"Unknown loss {self.loss!r}. Choose from {tuple(_DEFAULT_TUNING)}.")
        c_val = float(self.c) if self.c is not None else _DEFAULT_TUNING[loss_l]

        # Robust initial residual scale from a short running median so massive single spikes
        # do not corrupt iteration 0
        y_filled = np.where(valid, y_s, np.nanmedian(y_s[valid]))
        med_size = max(3, min(7, n if n % 2 == 1 else max(1, n - 1)))
        y_prev = median_filter(y_filled, size=med_size, mode="nearest")
        rob_w = np.ones(n, dtype=np.float64)
        rob_w[~valid] = 0.0

        y_scale = max(float(np.std(y_s[valid])), 1e-12)
        n_iter = 0
        lev_s = np.zeros(n, dtype=np.float64)
        vf_s = np.zeros(n, dtype=np.float64)

        for it in range(self.max_iter):
            n_iter = it + 1
            res = y_s - y_prev
            res_v = res[valid]
            med_r = float(np.median(res_v))
            mad = float(np.median(np.abs(res_v - med_r)))
            scale = max(1.4826 * mad, 1e-12)
            # On clean noiseless polynomial segments, avoid collapsing scale to zero
            if scale < 1e-10 * y_scale:
                scale = max(estimate_noise(y_s, x=x), 1e-10 * y_scale)

            rob_w = _m_weights(res - med_r, scale, loss_l, c_val)
            rob_w[~valid] = 0.0
            # Guard against zeroing out too many points
            if int(np.sum(rob_w > 1e-8)) < min(int(np.sum(valid)), self.polyorder + 2):
                rob_w = _m_weights(res - med_r, scale, "huber", 1.345)
                rob_w[~valid] = 0.0

            w_comb = base_w * rob_w
            y_curr, lev_s, vf_s = apply_savgol_1d(
                x, y_s, self.window_length, self.polyorder, deriv=0,
                mode=self.mode, kernel=self.kernel, weights=w_comb, valid_mask=valid
            )
            diff = float(np.max(np.abs(y_curr[valid] - y_prev[valid]))) / y_scale
            y_prev = y_curr
            if it > 0 and diff < self.tol:
                break

        w_final = base_w * rob_w
        if self.adaptive:
            kw = dict(self.adaptive_kwargs or {})
            kw.setdefault("deriv", self.deriv)
            kw.setdefault("mode", self.mode)
            kw.setdefault("kernel", self.kernel)
            adp = AdaptiveSavitzkyGolay(**kw).fit(x, y_s, weights=w_final)
            y_smooth_s = adp.y_smooth_
            std_err_s = adp.result_.std_err
            edf = adp.result_.edf
            sigma = adp.result_.sigma
        else:
            if self.deriv == 0:
                y_smooth_s = y_prev
            else:
                y_smooth_s, lev_s, vf_s = apply_savgol_1d(
                    x, y_s, self.window_length, self.polyorder, deriv=self.deriv,
                    mode=self.mode, kernel=self.kernel, weights=w_final, valid_mask=valid
                )
            sigma = estimate_noise(y_s, x=x)
            std_err_s = sigma * np.sqrt(np.maximum(vf_s, 0.0))
            edf = float(np.sum(lev_s)) if self.deriv == 0 else None

        if val.inv_order is not None:
            x_out = x[val.inv_order]
            y_orig = y_s[val.inv_order]
            y_smooth = y_smooth_s[val.inv_order]
            std_err = std_err_s[val.inv_order] if std_err_s is not None else None
            rob_w_out = rob_w[val.inv_order]
        else:
            x_out = x
            y_orig = y_s
            y_smooth = y_smooth_s
            std_err = std_err_s
            rob_w_out = rob_w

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
                "loss": self.loss,
                "deriv": self.deriv,
            },
            metadata={
                "robust_weights": rob_w_out,
                "n_iter": n_iter,
            },
        )


def robust_savgol(
    x_or_y,
    y=None,
    *,
    window_length: int = 11,
    polyorder: int = 3,
    loss: Literal["tukey", "huber", "cauchy", "welsch"] = "tukey",
    c: Optional[float] = None,
    max_iter: int = 10,
    tol: float = 1e-4,
    deriv: int = 0,
    mode: str = "interp",
    kernel: str = "uniform",
    adaptive: bool = False,
    adaptive_kwargs: Optional[Dict[str, Any]] = None,
    weights=None,
    return_result: bool = False,
) -> Union[np.ndarray, SmoothingResult]:
    """Apply outlier-resistant IRLS Savitzky-Golay smoothing or differentiation."""
    est = RobustSavitzkyGolay(
        window_length=window_length,
        polyorder=polyorder,
        loss=loss,
        c=c,
        max_iter=max_iter,
        tol=tol,
        deriv=deriv,
        mode=mode,
        kernel=kernel,
        adaptive=adaptive,
        adaptive_kwargs=adaptive_kwargs,
    ).fit(x_or_y, y, weights=weights)
    return est.result_ if return_result else est.y_smooth_
