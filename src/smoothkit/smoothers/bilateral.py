"""Edge-preserving Bilateral and Non-Local Means (NLM) 1D filters."""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .._validation import check_uniform_spacing
from ..base import BaseSmoother, SmoothingResult
from ..diagnostics.noise import estimate_noise


class BilateralFilter(BaseSmoother):
    """Edge-preserving 1D Bilateral filter supporting uniform, non-uniform, and NaN data.

    Parameters
    ----------
    sigma_spatial : float, default=3.0
        Spatial Gaussian standard deviation in `x` units.
    sigma_range : float, optional
        Intensity/range Gaussian standard deviation. Auto-estimated from noise if None.
    window_radius : int, optional
        Half-window radius in sample indices (defaults to `ceil(3 * sigma_spatial / dx)`).
    n_iter : int, default=1
        Number of iterative bilateral passes.
    """

    def __init__(
        self,
        sigma_spatial: float = 3.0,
        sigma_range: Optional[float] = None,
        window_radius: Optional[int] = None,
        n_iter: int = 1,
    ) -> None:
        self.sigma_spatial = sigma_spatial
        self.sigma_range = sigma_range
        self.window_radius = window_radius
        self.n_iter = n_iter

    def _fit(self, x_or_y, y=None, *, weights=None) -> SmoothingResult:
        if self.sigma_spatial <= 0:
            raise ValueError("`sigma_spatial` must be > 0.")
        if self.n_iter < 1:
            raise ValueError("`n_iter` must be >= 1.")

        val = self._validate_1d(x_or_y, y, weights=weights, sort_x=True)
        x = val.x
        y_s = val.y
        valid = val.valid_mask
        w_base = np.where(valid, val.weights, 0.0)
        n = x.size

        sigma_noise = estimate_noise(y_s, x=x)
        if self.sigma_range is not None:
            sig_r = float(self.sigma_range)
            if sig_r <= 0.0:
                raise ValueError("`sigma_range` must be > 0.")
        elif sigma_noise > 1e-12:
            sig_r = 2.0 * sigma_noise
        else:
            sig_r = max(0.2 * float(np.std(y_s[valid])), 1e-12)

        _, med_dx = check_uniform_spacing(x)
        med_dx = max(med_dx, 1e-12)
        rad_idx = (
            int(self.window_radius)
            if self.window_radius is not None
            else max(1, int(np.ceil(3.0 * self.sigma_spatial / med_dx)))
        )

        inv_2ss2 = 0.5 / (self.sigma_spatial ** 2)
        inv_2sr2 = 0.5 / (sig_r ** 2)

        # Initialize missing points by linear interpolation for range comparison,
        # while keeping w_base=0 at missing locations
        idx_all = np.arange(n, dtype=np.float64)
        y_curr = np.interp(idx_all, idx_all[valid], y_s[valid]) if not np.all(valid) else y_s.copy()

        for _ in range(self.n_iter):
            y_next = np.empty(n, dtype=np.float64)
            for i in range(n):
                lo = max(0, i - rad_idx)
                hi = min(n, i + rad_idx + 1)
                # Expand slightly for non-uniform grids if points fall within 3*sigma_spatial
                while lo > 0 and (x[i] - x[lo - 1]) <= 3.0 * self.sigma_spatial:
                    lo -= 1
                while hi < n and (x[hi] - x[i]) <= 3.0 * self.sigma_spatial:
                    hi += 1

                dx = x[lo:hi] - x[i]
                dr = y_curr[lo:hi] - y_curr[i]
                kw = w_base[lo:hi] * np.exp(-(dx * dx) * inv_2ss2 - (dr * dr) * inv_2sr2)
                w_sum = float(np.sum(kw))
                if w_sum > 1e-30:
                    y_next[i] = float((kw @ y_curr[lo:hi]) / w_sum)
                else:
                    y_next[i] = y_curr[i]
            y_curr = y_next

        if val.inv_order is not None:
            x_out = x[val.inv_order]
            y_orig = y_s[val.inv_order]
            y_smooth = y_curr[val.inv_order]
        else:
            x_out = x
            y_orig = y_s
            y_smooth = y_curr

        self._raw_y_ = y_orig
        return SmoothingResult(
            y_smooth=y_smooth,
            x=x_out,
            residuals=y_orig - y_smooth,
            sigma=sigma_noise,
            params={
                "sigma_spatial": self.sigma_spatial,
                "sigma_range": sig_r,
                "n_iter": self.n_iter,
            },
        )


class NonLocalMeans1D(BaseSmoother):
    """1D Non-Local Means (NLM) patch-similarity denoiser.

    Parameters
    ----------
    patch_radius : int, default=3
        Half-width of comparison patches (patch size `2 * patch_radius + 1`).
    search_radius : int, default=15
        Half-width of search window around each sample.
    h : float, optional
        Filtering decay parameter. Defaults to `max(1.2 * sigma_noise, 1e-12)`.
    """

    def __init__(
        self,
        patch_radius: int = 3,
        search_radius: int = 15,
        h: Optional[float] = None,
    ) -> None:
        self.patch_radius = patch_radius
        self.search_radius = search_radius
        self.h = h

    def _fit(self, x_or_y, y=None, *, weights=None) -> SmoothingResult:
        if self.patch_radius < 0:
            raise ValueError("`patch_radius` must be >= 0.")
        if self.search_radius < 1:
            raise ValueError("`search_radius` must be >= 1.")

        val = self._validate_1d(x_or_y, y, weights=weights, sort_x=True)
        x = val.x
        y_s = val.y
        valid = val.valid_mask
        n = x.size

        sigma_noise = estimate_noise(y_s, x=x)
        if self.h is not None:
            h_val = float(self.h)
            if h_val <= 0.0:
                raise ValueError("`h` must be > 0.")
        elif sigma_noise > 1e-12:
            h_val = 1.2 * sigma_noise
        else:
            h_val = max(0.15 * float(np.std(y_s[valid])), 1e-12)

        idx_all = np.arange(n, dtype=np.float64)
        y_clean = np.interp(idx_all, idx_all[valid], y_s[valid]) if not np.all(valid) else y_s.copy()

        pr = min(self.patch_radius, max(0, n - 1))
        patch_len = 2 * pr + 1
        y_pad = np.pad(y_clean, pr, mode="reflect")
        patches = sliding_window_view(y_pad, patch_len)  # shape (n, patch_len)

        h2 = max(h_val * h_val * patch_len, 1e-24)
        sr = self.search_radius

        y_out = np.empty(n, dtype=np.float64)
        for i in range(n):
            lo = max(0, i - sr)
            hi = min(n, i + sr + 1)
            diff = patches[lo:hi] - patches[i][None, :]
            d2 = np.sum(diff * diff, axis=1)
            w_loc = np.exp(-d2 / h2)
            # Down-weight exact self-match slightly to standard NLM max-non-self weight
            self_pos = i - lo
            if w_loc.size > 1:
                w_loc[self_pos] = max(float(np.max(np.delete(w_loc, self_pos))), 1e-6)
            w_sum = float(np.sum(w_loc))
            y_out[i] = float((w_loc @ y_clean[lo:hi]) / w_sum)

        if val.inv_order is not None:
            x_out = x[val.inv_order]
            y_orig = y_s[val.inv_order]
            y_smooth = y_out[val.inv_order]
        else:
            x_out = x
            y_orig = y_s
            y_smooth = y_out

        self._raw_y_ = y_orig
        return SmoothingResult(
            y_smooth=y_smooth,
            x=x_out,
            residuals=y_orig - y_smooth,
            sigma=sigma_noise,
            params={"patch_radius": self.patch_radius, "search_radius": self.search_radius, "h": h_val},
        )


def bilateral_filter(
    x_or_y,
    y=None,
    *,
    sigma_spatial: float = 3.0,
    sigma_range: Optional[float] = None,
    window_radius: Optional[int] = None,
    n_iter: int = 1,
    weights=None,
    return_result: bool = False,
) -> Union[np.ndarray, SmoothingResult]:
    """Apply edge-preserving 1D Bilateral smoothing."""
    est = BilateralFilter(
        sigma_spatial=sigma_spatial,
        sigma_range=sigma_range,
        window_radius=window_radius,
        n_iter=n_iter,
    ).fit(x_or_y, y, weights=weights)
    return est.result_ if return_result else est.y_smooth_


def nlm_filter(
    x_or_y,
    y=None,
    *,
    patch_radius: int = 3,
    search_radius: int = 15,
    h: Optional[float] = None,
    weights=None,
    return_result: bool = False,
) -> Union[np.ndarray, SmoothingResult]:
    """Apply 1D Non-Local Means patch-based denoising."""
    est = NonLocalMeans1D(
        patch_radius=patch_radius,
        search_radius=search_radius,
        h=h,
    ).fit(x_or_y, y, weights=weights)
    return est.result_ if return_result else est.y_smooth_
