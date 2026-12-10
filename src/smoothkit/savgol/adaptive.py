"""Adaptive Savitzky-Golay filter with pointwise or global window and order selection."""

from __future__ import annotations

from collections.abc import Sequence as AbcSequence
from typing import List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..base import BaseSmoother, SmoothingResult
from ..diagnostics.noise import estimate_noise
from ..diagnostics.selection import aicc_score, gcv_score
from ._core import apply_savgol_1d


def _build_window_grid(
    min_w: int,
    max_w: int,
    step: int,
    grid_mode: str = "auto",
) -> np.ndarray:
    """Generate sorted odd candidate window lengths in `[min_w, max_w]`."""
    min_odd = min_w if min_w % 2 == 1 else min_w + 1
    max_odd = max_w if max_w % 2 == 1 else max_w - 1
    if max_odd < min_odd:
        return np.array([min_odd], dtype=np.int64)

    step_even = max(2, step if step % 2 == 0 else step + 1)
    n_arith = (max_odd - min_odd) // step_even + 1
    if grid_mode == "arithmetic" or (grid_mode == "auto" and n_arith <= 25):
        return np.arange(min_odd, max_odd + 1, step_even, dtype=np.int64)

    # Geometric / log-spaced unique odd integers
    raw = np.geomspace(min_odd, max_odd, num=25)
    odds = np.unique((np.round((raw - 1.0) / 2.0) * 2 + 1).astype(np.int64))
    odds = odds[(odds >= min_odd) & (odds <= max_odd)]
    if odds.size == 0 or odds[0] != min_odd:
        odds = np.unique(np.concatenate(([min_odd], odds)))
    if odds[-1] != max_odd:
        odds = np.unique(np.concatenate((odds, [max_odd])))
    return odds


def _local_smooth_1d(arr: np.ndarray, sigma_pts: float) -> np.ndarray:
    """Smooth a 1D diagnostic curve cleanly over finite points."""
    if arr.size < 3 or sigma_pts <= 0.3:
        return arr.copy()
    valid = np.isfinite(arr)
    if not np.all(valid):
        # Fill NaNs linearly for smoothing, then restore
        idx = np.arange(arr.size, dtype=np.float64)
        if np.any(valid):
            filled = np.interp(idx, idx[valid], arr[valid])
        else:
            return arr.copy()
        out = gaussian_filter1d(filled, sigma=sigma_pts, mode="nearest")
        return np.where(valid, out, np.nan)
    return gaussian_filter1d(arr, sigma=sigma_pts, mode="nearest")


def _tukey_robust_weights(residuals: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    res_v = residuals[valid_mask]
    if res_v.size < 3:
        return np.ones_like(residuals)
    med = float(np.median(res_v))
    mad = float(np.median(np.abs(res_v - med)))
    scale = max(1.4826 * mad, 1e-12)
    u = np.abs(residuals - med) / (4.685 * scale)
    w = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
    w[~valid_mask] = 0.0
    return w


class AdaptiveSavitzkyGolay(BaseSmoother):
    """Adaptive Savitzky-Golay filter with automatic local or global window & order selection.

    Supports six adaptation criteria:
    - `'ici'`: Katkovnik / Lepski Intersection of Confidence Intervals (pointwise)
    - `'sure'`: Krishnan-Seelamantula Stein's Unbiased Risk Estimate (local or global)
    - `'gcv'`: Generalized Cross-Validation (local or global)
    - `'aicc'`: Corrected Akaike Information Criterion (local or global)
    - `'curvature'`: Fan-Gijbels plug-in asymptotic curvature window sizing
    - `'snr'`: Local signal-to-noise ratio window sizing

    Parameters
    ----------
    min_window : int, default=5
        Minimum odd candidate window length.
    max_window : int, optional
        Maximum odd candidate window length. Auto-scaled from signal length if None.
    window_step : int, default=2
        Step between candidate odd windows (used when grid is arithmetic).
    window_grid : {'auto', 'arithmetic', 'geometric'}, default='auto'
        Candidate window grid spacing strategy.
    polyorder : int or sequence of int, default=3
        Polynomial order(s) to evaluate. Passing a sequence (e.g. `(2, 3, 4)`)
        jointly adapts both window length and polynomial degree.
    method : {'ici', 'sure', 'gcv', 'aicc', 'curvature', 'snr'}, default='ici'
        Adaptation criterion.
    adaptation : {'local', 'global'}, default='local'
        Whether to select a per-point adaptive window or a single optimal global window.
    gamma : float, default=1.6
        Confidence interval multiplier for `'ici'` (larger = smoother / wider windows).
    deriv : int, default=0
        Derivative order (`0` for smoothing).
    kernel : {'uniform', 'tricube', 'epanechnikov', 'biweight', 'gaussian'}, default='uniform'
        Kernel weighting inside each local polynomial window.
    mode : {'interp', 'mirror', 'nearest', 'constant', 'wrap'}, default='interp'
        Boundary handling mode on uniform grids.
    sigma : float, optional
        Known noise standard deviation. Auto-estimated if None.
    smooth_windows : bool, default=True
        If True, smoothly regularizes pointwise window transitions to avoid staircase artifacts.
    robust : bool, default=False
        If True, runs a quick Tukey biweight pilot down-weighting before adaptation.
    """

    def __init__(
        self,
        min_window: int = 5,
        max_window: Optional[int] = None,
        window_step: int = 2,
        window_grid: Literal["auto", "arithmetic", "geometric"] = "auto",
        polyorder: Union[int, Sequence[int]] = 3,
        method: Literal["ici", "sure", "gcv", "aicc", "curvature", "snr"] = "ici",
        adaptation: Literal["local", "global"] = "local",
        gamma: float = 1.6,
        deriv: int = 0,
        kernel: str = "uniform",
        mode: str = "interp",
        sigma: Optional[float] = None,
        smooth_windows: bool = True,
        robust: bool = False,
    ) -> None:
        self.min_window = min_window
        self.max_window = max_window
        self.window_step = window_step
        self.window_grid = window_grid
        self.polyorder = polyorder
        self.method = method
        self.adaptation = adaptation
        self.gamma = gamma
        self.deriv = deriv
        self.kernel = kernel
        self.mode = mode
        self.sigma = sigma
        self.smooth_windows = smooth_windows
        self.robust = robust

    def _fit(self, x_or_y, y=None, *, weights=None) -> SmoothingResult:
        val = self._validate_1d(x_or_y, y, weights=weights, sort_x=True)
        x = val.x
        y_s = val.y
        w_eff = val.weights.copy()
        valid = val.valid_mask
        n = x.size
        n_valid = int(np.sum(valid))

        if isinstance(self.polyorder, (int, np.integer)):
            polyorders = [int(self.polyorder)]
        elif isinstance(self.polyorder, AbcSequence) and not isinstance(self.polyorder, (str, bytes)):
            polyorders = sorted({int(p) for p in self.polyorder})
        else:
            raise ValueError(f"Invalid `polyorder` {self.polyorder!r}.")

        if any(p < 0 for p in polyorders):
            raise ValueError("All polynomial orders must be >= 0.")

        min_p = min(polyorders)
        min_w = max(int(self.min_window), min_p + 2)
        if min_w % 2 == 0:
            min_w += 1
        min_w = min(min_w, max(1, n_valid if n_valid % 2 == 1 else n_valid - 1))

        if self.max_window is None:
            auto_cap = min(101, max(31, (n_valid // 3) | 1))
            max_w = min(n_valid if n_valid % 2 == 1 else max(1, n_valid - 1), auto_cap)
            max_w = max(max_w, min_w)
        else:
            max_w = int(self.max_window)
            if max_w % 2 == 0:
                max_w -= 1
            max_w = max(min_w, min(max_w, max(1, n_valid)))

        if self.robust and n_valid >= 7:
            pilot_w = min(max(7, (min_w + 4) | 1), max_w)
            pilot_p = min(min_p, pilot_w - 1)
            y_pil, _, _ = apply_savgol_1d(
                x, y_s, pilot_w, pilot_p, deriv=0, mode=self.mode,
                kernel="uniform", weights=w_eff, valid_mask=valid
            )
            rob_w = _tukey_robust_weights(y_s - y_pil, valid)
            # Keep at least small weight if nearly everything flagged
            if np.sum(rob_w > 0) >= max(min_p + 2, n_valid // 2):
                w_eff = w_eff * rob_w

        # Noise level estimation (on valid points)
        if self.sigma is not None:
            sigma_hat = float(self.sigma)
        else:
            sigma_hat = estimate_noise(y_s, x=x)

        windows = _build_window_grid(min_w, max_w, self.window_step, grid_mode=self.window_grid)
        method = self.method.lower()
        if method not in ("ici", "sure", "gcv", "aicc", "curvature", "snr"):
            raise ValueError(
                f"Unknown adaptive method {self.method!r}. "
                "Choose from 'ici', 'sure', 'gcv', 'aicc', 'curvature', 'snr'."
            )

        if method in ("curvature", "snr") and self.adaptation == "local":
            y_out, w_chosen, p_chosen, lev_out, vf_out = self._fit_plug_in(
                x, y_s, w_eff, valid, windows, polyorders, sigma_hat, method
            )
        else:
            y_out, w_chosen, p_chosen, lev_out, vf_out = self._fit_grid_criterion(
                x, y_s, w_eff, valid, windows, polyorders, sigma_hat, method
            )

        std_err_s = sigma_hat * np.sqrt(np.maximum(vf_out, 0.0))
        edf = float(np.sum(lev_out)) if self.deriv == 0 else None

        if val.inv_order is not None:
            x_res = x[val.inv_order]
            y_orig = y_s[val.inv_order]
            y_smooth = y_out[val.inv_order]
            std_err = std_err_s[val.inv_order]
            w_chosen_out = w_chosen[val.inv_order]
            p_chosen_out = p_chosen[val.inv_order]
        else:
            x_res = x
            y_orig = y_s
            y_smooth = y_out
            std_err = std_err_s
            w_chosen_out = w_chosen
            p_chosen_out = p_chosen

        self._raw_y_ = y_orig
        residuals = y_orig - y_smooth if self.deriv == 0 else np.full_like(y_orig, np.nan)

        return SmoothingResult(
            y_smooth=y_smooth,
            x=x_res,
            residuals=residuals,
            std_err=std_err,
            edf=edf,
            sigma=sigma_hat,
            params={
                "window_lengths": w_chosen_out,
                "polyorders": p_chosen_out,
                "method": self.method,
                "adaptation": self.adaptation,
                "deriv": self.deriv,
            },
            metadata={
                "candidate_windows": windows,
                "candidate_polyorders": np.array(polyorders, dtype=np.int64),
            },
        )

    def _fit_grid_criterion(
        self,
        x: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        valid: np.ndarray,
        windows: np.ndarray,
        polyorders: List[int],
        sigma_hat: float,
        method: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = x.size
        s2 = sigma_hat * sigma_hat

        # Precompute candidates per polyorder
        # Store: dict[p] -> list of (w_len, y_cand, lev_cand, vf_cand, y0_cand, lev0_cand)
        candidates_by_p = {}
        for p in polyorders:
            cands = []
            for w_len in windows:
                if w_len <= p:
                    continue
                y_c, lev_c, vf_c = apply_savgol_1d(
                    x, y, int(w_len), p, deriv=self.deriv, mode=self.mode,
                    kernel=self.kernel, weights=weights, valid_mask=valid
                )
                if self.deriv > 0:
                    y0_c, lev0_c, _ = apply_savgol_1d(
                        x, y, int(w_len), p, deriv=0, mode=self.mode,
                        kernel=self.kernel, weights=weights, valid_mask=valid
                    )
                else:
                    y0_c, lev0_c = y_c, lev_c
                cands.append((int(w_len), y_c, lev_c, vf_c, y0_c, lev0_c))
            if cands:
                candidates_by_p[p] = cands

        if not candidates_by_p:
            # Degenerate tiny input fallback
            p0 = min(polyorders[0], max(0, n - 1))
            w0 = int(windows[0])
            yc, levc, vfc = apply_savgol_1d(
                x, y, w0, p0, deriv=self.deriv, mode=self.mode,
                kernel=self.kernel, weights=weights, valid_mask=valid
            )
            return yc, np.full(n, w0, dtype=np.int64), np.full(n, p0, dtype=np.int64), levc, vfc

        # Global adaptation path
        if self.adaptation == "global":
            best_score = np.inf
            best_tuple = None
            for p, cands in candidates_by_p.items():
                for w_len, yc, levc, vfc, y0c, lev0c in cands:
                    edf_0 = float(np.sum(lev0c[valid]))
                    if method == "gcv":
                        score = gcv_score(y[valid], y0c[valid], edf_0)
                    elif method == "aicc":
                        score = aicc_score(y[valid], y0c[valid], edf_0)
                    else:
                        # 'sure' or 'ici' with global adaptation -> minimize global SURE
                        diff = y[valid] - y0c[valid]
                        score = float(np.mean(diff * diff)) + (2.0 * s2 / max(1, int(np.sum(valid)))) * edf_0 - s2
                    if score < best_score:
                        best_score = score
                        best_tuple = (w_len, p, yc, levc, vfc)
            w_b, p_b, y_b, lev_b, vf_b = best_tuple
            return (
                y_b.copy(),
                np.full(n, w_b, dtype=np.int64),
                np.full(n, p_b, dtype=np.int64),
                lev_b.copy(),
                vf_b.copy(),
            )

        # Local adaptation path
        if method == "ici":
            per_p_results = []
            for p, cands in candidates_by_p.items():
                k_count = len(cands)
                ys = np.stack([c[1] for c in cands], axis=0)
                levs = np.stack([c[2] for c in cands], axis=0)
                vfs = np.stack([c[3] for c in cands], axis=0)
                y0s = np.stack([c[4] for c in cands], axis=0)
                lev0s = np.stack([c[5] for c in cands], axis=0)
                ws = np.array([c[0] for c in cands], dtype=np.int64)

                # Sort candidates by decreasing variance (increasing window size)
                if sigma_hat <= 1e-14:
                    k_star = np.zeros(n, dtype=np.int64)
                else:
                    se0 = sigma_hat * np.sqrt(np.maximum(vfs[0], 0.0))
                    L = ys[0] - self.gamma * se0
                    U = ys[0] + self.gamma * se0
                    k_star = np.zeros(n, dtype=np.int64)
                    active = np.ones(n, dtype=bool)
                    for k in range(1, k_count):
                        sek = sigma_hat * np.sqrt(np.maximum(vfs[k], 0.0))
                        L_new = np.maximum(L, ys[k] - self.gamma * sek)
                        U_new = np.minimum(U, ys[k] + self.gamma * sek)
                        keep = active & (L_new <= U_new)
                        L = np.where(keep, L_new, L)
                        U = np.where(keep, U_new, U)
                        k_star = np.where(keep, k, k_star)
                        active = keep
                        if not np.any(active):
                            break

                y_sel, lev_sel, vf_sel, w_sel = self._gather_and_blend(
                    ys, levs, vfs, ws, k_star
                )
                # Also compute local SURE on signal for comparing across polyorders
                idx_n = np.arange(n)
                y0_sel = y0s[k_star, idx_n]
                lev0_sel = lev0s[k_star, idx_n]
                pt_sure = np.where(valid, (y - y0_sel) ** 2 + 2.0 * s2 * lev0_sel - s2, 0.0)
                loc_risk = _local_smooth_1d(pt_sure, sigma_pts=3.0)
                per_p_results.append((p, y_sel, lev_sel, vf_sel, w_sel, loc_risk))

            if len(per_p_results) == 1:
                p, y_sel, lev_sel, vf_sel, w_sel, _ = per_p_results[0]
                return y_sel, w_sel, np.full(n, p, dtype=np.int64), lev_sel, vf_sel

            # Select best polyorder per point via smoothed local SURE
            risks = np.stack([r[5] for r in per_p_results], axis=0)
            best_p_idx = np.argmin(risks, axis=0)
            idx_n = np.arange(n)
            y_out = np.stack([r[1] for r in per_p_results], axis=0)[best_p_idx, idx_n]
            lev_out = np.stack([r[2] for r in per_p_results], axis=0)[best_p_idx, idx_n]
            vf_out = np.stack([r[3] for r in per_p_results], axis=0)[best_p_idx, idx_n]
            w_out = np.stack([r[4] for r in per_p_results], axis=0)[best_p_idx, idx_n]
            p_arr = np.array([r[0] for r in per_p_results], dtype=np.int64)[best_p_idx]
            return y_out, w_out, p_arr, lev_out, vf_out

        # Local 'sure', 'gcv', or 'aicc'
        # Flatten all (p, w_len) candidates and score each locally
        all_cands = []
        for p, cands in candidates_by_p.items():
            for w_len, yc, levc, vfc, y0c, lev0c in cands:
                all_cands.append((w_len, p, yc, levc, vfc, y0c, lev0c))

        m_tot = len(all_cands)
        ys = np.stack([c[2] for c in all_cands], axis=0)
        levs = np.stack([c[3] for c in all_cands], axis=0)
        vfs = np.stack([c[4] for c in all_cands], axis=0)
        ws = np.array([c[0] for c in all_cands], dtype=np.int64)
        ps = np.array([c[1] for c in all_cands], dtype=np.int64)

        scores = np.empty((m_tot, n), dtype=np.float64)
        for j, (w_len, p, yc, levc, vfc, y0c, lev0c) in enumerate(all_cands):
            sq_err = np.where(valid, (y - y0c) ** 2, np.nan)
            smooth_sigma = max(2.5, 0.4 * w_len)
            if method == "sure":
                pt_sure = sq_err + 2.0 * s2 * lev0c - s2
                scores[j] = _local_smooth_1d(pt_sure, sigma_pts=smooth_sigma)
            elif method == "gcv":
                loc_mse = _local_smooth_1d(sq_err, sigma_pts=smooth_sigma)
                denom = np.maximum(1.0 - lev0c, 1e-4)
                scores[j] = loc_mse / (denom * denom)
            else:  # 'aicc'
                loc_mse = np.maximum(_local_smooth_1d(sq_err, sigma_pts=smooth_sigma), 1e-300)
                n_eff = max(float(w_len), 5.0)
                edf_loc = lev0c * n_eff
                denom = np.maximum(n_eff - edf_loc - 2.0, 0.5)
                scores[j] = np.log(loc_mse) + 1.0 + 2.0 * (edf_loc + 1.0) / denom

        best_j = np.argmin(scores, axis=0)
        # If single polyorder, allow smooth blending along the window index
        if len(candidates_by_p) == 1:
            y_out, lev_out, vf_out, w_out = self._gather_and_blend(
                ys, levs, vfs, ws, best_j
            )
            return y_out, w_out, np.full(n, ps[0], dtype=np.int64), lev_out, vf_out

        idx_n = np.arange(n)
        return (
            ys[best_j, idx_n],
            ws[best_j],
            ps[best_j],
            levs[best_j, idx_n],
            vfs[best_j, idx_n],
        )

    def _gather_and_blend(
        self,
        ys: np.ndarray,
        levs: np.ndarray,
        vfs: np.ndarray,
        ws: np.ndarray,
        k_star: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        k_count, n = ys.shape
        idx_n = np.arange(n)
        if not self.smooth_windows or k_count <= 1 or n < 5:
            return (
                ys[k_star, idx_n],
                levs[k_star, idx_n],
                vfs[k_star, idx_n],
                ws[k_star],
            )
        k_smooth = gaussian_filter1d(k_star.astype(np.float64), sigma=1.5, mode="nearest")
        k_smooth = np.clip(k_smooth, 0.0, float(k_count - 1))
        k_lo = np.floor(k_smooth).astype(np.int64)
        k_hi = np.minimum(k_lo + 1, k_count - 1)
        alpha = k_smooth - k_lo
        k_round = np.round(k_smooth).astype(np.int64)

        y_out = (1.0 - alpha) * ys[k_lo, idx_n] + alpha * ys[k_hi, idx_n]
        lev_out = (1.0 - alpha) * levs[k_lo, idx_n] + alpha * levs[k_hi, idx_n]
        vf_out = (1.0 - alpha) * vfs[k_lo, idx_n] + alpha * vfs[k_hi, idx_n]
        w_out = ws[k_round]
        return y_out, lev_out, vf_out, w_out

    def _fit_plug_in(
        self,
        x: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        valid: np.ndarray,
        windows: np.ndarray,
        polyorders: List[int],
        sigma_hat: float,
        method: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = x.size
        p = polyorders[0]
        min_w = int(windows[0])
        max_w = int(windows[-1])
        pilot_w = int(windows[len(windows) // 2])
        pilot_w = max(pilot_w, p + 3)
        if pilot_w % 2 == 0:
            pilot_w += 1
        pilot_w = min(pilot_w, max(min_w, max_w))

        if method == "curvature":
            q = min(4, p + (2 if p % 2 == 0 else 1))
            q_w = max(pilot_w, q + 3)
            if q_w % 2 == 0:
                q_w += 1
            q_w = min(q_w, max(1, int(np.sum(valid)) if int(np.sum(valid)) % 2 == 1 else int(np.sum(valid)) - 1))
            y_q, _, _ = apply_savgol_1d(
                x, y, q_w, min(q, q_w - 1), deriv=min(q, q_w - 1), mode=self.mode,
                kernel="uniform", weights=weights, valid_mask=valid
            )
            curv = _local_smooth_1d(np.abs(y_q), sigma_pts=3.0)
            s2 = max(sigma_hat * sigma_hat, 1e-24)
            eps = 1e-12 * (np.nanmedian(curv) ** 2 + 1e-12)
            raw_h = (s2 / (curv * curv + eps)) ** (1.0 / (2.0 * q + 1.0))
            med_h = max(float(np.nanmedian(raw_h)), 1e-12)
            mid_w = np.sqrt(float(min_w) * float(max_w))
            w_float = np.clip(mid_w * (raw_h / med_h), float(min_w), float(max_w))
        else:  # 'snr'
            y_pil, _, _ = apply_savgol_1d(
                x, y, pilot_w, min(p, pilot_w - 1), deriv=0, mode=self.mode,
                kernel="uniform", weights=weights, valid_mask=valid
            )
            # Local signal variation via smoothed pilot derivative / local variance
            loc_var = _local_smooth_1d(np.where(valid, (y - _local_smooth_1d(y_pil, 3.0)) ** 2, np.nan), sigma_pts=max(3.0, pilot_w / 2.0))
            # Also capture local slope/curvature energy from smoothed pilot
            dy = np.gradient(np.nan_to_num(y_pil, nan=0.0))
            sig_energy = _local_smooth_1d(dy * dy, sigma_pts=max(2.0, pilot_w / 3.0))
            s2 = max(sigma_hat * sigma_hat, 1e-18)
            v_sig = np.maximum(loc_var - s2, 0.0) + 2.0 * sig_energy
            snr = v_sig / s2
            w_float = float(min_w) + (float(max_w) - float(min_w)) / (1.0 + snr)

        w_chosen = (np.round((w_float - 1.0) / 2.0) * 2 + 1).astype(np.int64)
        w_chosen = np.clip(w_chosen, min_w, max_w)
        # Ensure odd
        w_chosen = np.where(w_chosen % 2 == 0, w_chosen + 1, w_chosen)

        y_out = np.empty(n, dtype=np.float64)
        lev_out = np.empty(n, dtype=np.float64)
        vf_out = np.empty(n, dtype=np.float64)

        for w_val in np.unique(w_chosen):
            mask = w_chosen == w_val
            yc, levc, vfc = apply_savgol_1d(
                x, y, int(w_val), min(p, int(w_val) - 1), deriv=self.deriv, mode=self.mode,
                kernel=self.kernel, weights=weights, valid_mask=valid
            )
            y_out[mask] = yc[mask]
            lev_out[mask] = levc[mask]
            vf_out[mask] = vfc[mask]

        return y_out, w_chosen, np.full(n, p, dtype=np.int64), lev_out, vf_out


def adaptive_savgol(
    x_or_y,
    y=None,
    *,
    min_window: int = 5,
    max_window: Optional[int] = None,
    window_step: int = 2,
    window_grid: Literal["auto", "arithmetic", "geometric"] = "auto",
    polyorder: Union[int, Sequence[int]] = 3,
    method: Literal["ici", "sure", "gcv", "aicc", "curvature", "snr"] = "ici",
    adaptation: Literal["local", "global"] = "local",
    gamma: float = 1.6,
    deriv: int = 0,
    kernel: str = "uniform",
    mode: str = "interp",
    sigma: Optional[float] = None,
    smooth_windows: bool = True,
    robust: bool = False,
    weights=None,
    return_result: bool = False,
) -> Union[np.ndarray, SmoothingResult]:
    """Apply Adaptive Savitzky-Golay smoothing or differentiation."""
    est = AdaptiveSavitzkyGolay(
        min_window=min_window,
        max_window=max_window,
        window_step=window_step,
        window_grid=window_grid,
        polyorder=polyorder,
        method=method,
        adaptation=adaptation,
        gamma=gamma,
        deriv=deriv,
        kernel=kernel,
        mode=mode,
        sigma=sigma,
        smooth_windows=smooth_windows,
        robust=robust,
    ).fit(x_or_y, y, weights=weights)
    return est.result_ if return_result else est.y_smooth_
