"""Bootstrap confidence band estimation for any 1D smoother."""

from __future__ import annotations

from typing import Literal, Optional, Tuple

import numpy as np

from ..base import BaseSmoother


def bootstrap_confidence_band(
    smoother: BaseSmoother,
    x,
    y=None,
    *,
    n_boot: int = 200,
    alpha: float = 0.05,
    method: Literal["wild", "residual"] = "wild",
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(y_smooth, lower, upper)` pointwise bootstrap confidence bands.

    Parameters
    ----------
    smoother : BaseSmoother
        Unfitted or fitted smoother instance (cloned via `get_params()`).
    x, y : array-like
        Input data (`x` can be `y` when `y is None`).
    n_boot : int, default=200
        Number of bootstrap resamples.
    alpha : float, default=0.05
        Significance level for `(1 - alpha)` pointwise intervals.
    method : {'wild', 'residual'}, default='wild'
        - `'wild'`: Rademacher wild bootstrap (`v in {-1, +1}`), robust to heteroscedasticity.
        - `'residual'`: resampled centered residuals.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"`alpha` must be in (0, 1), got {alpha}.")
    if n_boot < 2:
        raise ValueError(f"`n_boot` must be >= 2, got {n_boot}.")
    if method not in ("wild", "residual"):
        raise ValueError(f"Unknown bootstrap method {method!r}. Use 'wild' or 'residual'.")

    rng = np.random.default_rng(random_state)
    base_clone = smoother.__class__(**smoother.get_params(deep=False))

    if y is None:
        y_arr = np.asarray(x, dtype=np.float64).copy()
        x_arr = np.arange(y_arr.size, dtype=np.float64)
    else:
        x_arr = np.asarray(x, dtype=np.float64).copy()
        y_arr = np.asarray(y, dtype=np.float64).copy()

    base_clone.fit(x_arr, y_arr)
    y_hat = base_clone.y_smooth_.copy()
    valid = np.isfinite(y_arr) & np.isfinite(y_hat)
    residuals = y_arr - y_hat

    valid_res = residuals[valid]
    centered_res = valid_res - np.mean(valid_res)

    boot_preds = np.empty((n_boot, y_hat.size), dtype=np.float64)
    for b in range(n_boot):
        y_boot = y_hat.copy()
        if method == "wild":
            signs = rng.choice([-1.0, 1.0], size=int(np.sum(valid)))
            y_boot[valid] = y_hat[valid] + residuals[valid] * signs
        else:
            drawn = rng.choice(centered_res, size=int(np.sum(valid)), replace=True)
            y_boot[valid] = y_hat[valid] + drawn
        y_boot[~valid] = np.nan

        b_est = smoother.__class__(**smoother.get_params(deep=False))
        b_est.fit(x_arr, y_boot)
        boot_preds[b] = b_est.y_smooth_

    lower = np.nanpercentile(boot_preds, 100.0 * (alpha / 2.0), axis=0)
    upper = np.nanpercentile(boot_preds, 100.0 * (1.0 - alpha / 2.0), axis=0)
    return y_hat, lower, upper
