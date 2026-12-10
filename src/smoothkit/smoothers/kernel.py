"""Local polynomial / kernel regression smoother with automatic bandwidth selection."""

from __future__ import annotations

import math
from typing import Literal, Optional, Tuple, Union

import numpy as np
from scipy import optimize

from ..base import BaseSmoother, SmoothingResult
from ..diagnostics.noise import estimate_noise
from ..diagnostics.selection import gcv_score


def _eval_kernel(u: np.ndarray, kernel: str) -> np.ndarray:
    au = np.abs(u)
    k = kernel.lower()
    if k == "gaussian":
        return np.exp(-0.5 * u * u)
    if k == "epanechnikov":
        return np.where(au <= 1.0, 0.75 * (1.0 - au * au), 0.0)
    if k == "biweight":
        return np.where(au <= 1.0, (1.0 - au * au) ** 2, 0.0)
    if k == "triweight":
        return np.where(au <= 1.0, (1.0 - au * au) ** 3, 0.0)
    if k == "tricube":
        return np.where(au <= 1.0, (1.0 - au ** 3) ** 3, 0.0)
    if k == "cosine":
        return np.where(au <= 1.0, np.cos(0.5 * np.pi * au), 0.0)
    if k == "uniform":
        return np.where(au <= 1.0, 0.5, 0.0)
    raise ValueError(
        f"Unknown kernel {kernel!r}. Choose from 'gaussian', 'epanechnikov', "
        "'biweight', 'triweight', 'tricube', 'cosine', 'uniform'."
    )


def _local_poly_kernel_eval(
    xv: np.ndarray,
    yv: np.ndarray,
    wv: np.ndarray,
    x_eval: np.ndarray,
    h_vec: np.ndarray,
    degree: int,
    kernel: str,
    deriv: int = 0,
    eval_is_train: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate local polynomial regression at `x_eval` with bandwidths `h_vec`."""
    m_eval = x_eval.size
    y_hat = np.empty(m_eval, dtype=np.float64)
    leverages = np.zeros(m_eval, dtype=np.float64)
    var_factors = np.empty(m_eval, dtype=np.float64)

    for i in range(m_eval):
        x0 = x_eval[i]
        h = max(float(h_vec[i]), 1e-12)
        dx = xv - x0
        u = dx / h
        kw = _eval_kernel(u, kernel) * wv

        # Guarantee sufficient active support on sparse spots with compact kernels
        if int(np.count_nonzero(kw > 1e-15)) <= degree:
            k_min = min(xv.size, degree + 2)
            dist_k = np.partition(np.abs(dx), k_min - 1)[k_min - 1]
            h = max(h, float(dist_k) * 1.1)
            u = dx / h
            kw = _eval_kernel(u, kernel) * wv

        active = kw > 1e-15
        if not np.any(active):
            y_hat[i] = float(np.mean(yv))
            var_factors[i] = 1.0 / max(1, yv.size)
            continue

        dx_a = dx[active]
        u_a = dx_a / h
        y_a = yv[active]
        kw_a = kw[active]

        if degree == 0:
            w_sum = float(np.sum(kw_a))
            c = kw_a / w_sum
            if deriv == 0:
                y_hat[i] = float(c @ y_a)
                var_factors[i] = float(np.sum(c * c))
                if eval_is_train and active[i]:
                    pos = int(np.sum(active[:i]))
                    leverages[i] = float(c[pos])
            else:
                y_hat[i] = 0.0
                var_factors[i] = 0.0
            continue

        sqrt_w = np.sqrt(kw_a)
        p_eff = min(degree, max(0, y_a.size - 1))
        if deriv > p_eff:
            y_hat[i] = 0.0
            var_factors[i] = 0.0
            continue

        V = np.vander(u_a, N=p_eff + 1, increasing=True)
        A = V * sqrt_w[:, None]
        pinv_A = np.linalg.pinv(A, rcond=1e-12)
        c = pinv_A[deriv] * sqrt_w * (math.factorial(deriv) / (h ** deriv))
        y_hat[i] = float(c @ y_a)
        var_factors[i] = float(np.sum(c * c))
        if deriv == 0 and eval_is_train and active[i]:
            pos = int(np.sum(active[:i]))
            leverages[i] = float(c[pos])

    return y_hat, leverages, var_factors


class KernelSmoother(BaseSmoother):
    """Kernel and local polynomial regression smoother with automatic bandwidth selection.

    Parameters
    ----------
    bandwidth : float or {'loocv', 'cv', 'gcv', 'silverman', 'scott'}, default='loocv'
        Smoothing bandwidth `h` in `x` units or automatic selection method.
    degree : {0, 1, 2, 3}, default=1
        Local polynomial degree (`0`=Nadaraya-Watson, `1`=Local Linear, `2`=Local Quadratic).
    kernel : str, default='gaussian'
        Kernel function (`'gaussian'`, `'epanechnikov'`, `'biweight'`, `'triweight'`,
        `'tricube'`, `'cosine'`, `'uniform'`).
    adaptive_knn : int, optional
        If set, uses variable bandwidth equal to the distance to the `adaptive_knn`-th
        nearest neighbor (scaled when `bandwidth` is also given or auto-selected).
    """

    def __init__(
        self,
        bandwidth: Union[float, Literal["loocv", "cv", "gcv", "silverman", "scott"]] = "loocv",
        degree: int = 1,
        kernel: str = "gaussian",
        adaptive_knn: Optional[int] = None,
    ) -> None:
        self.bandwidth = bandwidth
        self.degree = degree
        self.kernel = kernel
        self.adaptive_knn = adaptive_knn

    def _fit(self, x_or_y, y=None, *, weights=None) -> SmoothingResult:
        if self.degree < 0 or self.degree > 3:
            raise ValueError(f"`degree` must be in {{0, 1, 2, 3}}, got {self.degree}.")

        val = self._validate_1d(x_or_y, y, weights=weights, sort_x=True)
        x = val.x
        y_s = val.y
        valid = val.valid_mask
        w = val.weights
        valid_pos = np.flatnonzero(valid & (w > 0))
        m = valid_pos.size
        if m == 0:
            raise ValueError("At least one finite data point with positive weight is required.")

        xv = x[valid_pos]
        yv = y_s[valid_pos]
        wv = w[valid_pos]

        x_span = max(float(xv[-1] - xv[0]), 1e-12) if m > 1 else 1.0
        med_dx = float(np.median(np.diff(xv))) if m > 1 else 1.0

        # Compute baseline knn radii if adaptive_knn is enabled
        if self.adaptive_knn is not None:
            k_nn = min(m, max(self.degree + 2, int(self.adaptive_knn)))
            knn_radii = np.empty(m, dtype=np.float64)
            for i in range(m):
                dists = np.abs(xv - xv[i])
                knn_radii[i] = max(float(np.partition(dists, k_nn - 1)[k_nn - 1]), 1e-12)
            med_rad = max(float(np.median(knn_radii)), 1e-12)
            knn_factor = knn_radii / med_rad
            self._k_nn_ = k_nn
            self._med_rad_ = med_rad
        else:
            knn_factor = np.ones(m, dtype=np.float64)
            self._k_nn_ = None
            self._med_rad_ = 1.0

        if isinstance(self.bandwidth, str):
            bmode = self.bandwidth.lower()
            if bmode in ("silverman", "scott"):
                std_x = max(float(np.std(xv)), 1e-12)
                iqr_x = float(np.percentile(xv, 75) - np.percentile(xv, 25))
                scale_x = min(std_x, iqr_x / 1.34) if iqr_x > 0 else std_x
                if bmode == "silverman":
                    h_opt = 0.9 * scale_x * (m ** (-0.2))
                else:
                    h_opt = 1.06 * std_x * (m ** (-0.2))
                h_opt = max(h_opt, 1.5 * med_dx)
            elif bmode in ("loocv", "cv", "gcv"):
                h_min = max((self.degree + 1.5) * med_dx, 1e-3 * x_span)
                h_max = max(0.5 * x_span, 3.0 * h_min)
                h_grid = np.geomspace(h_min, h_max, 25)

                def _score_h(h_val: float) -> float:
                    yh_v, lev_v, _ = _local_poly_kernel_eval(
                        xv, yv, wv, xv, h_val * knn_factor, self.degree, self.kernel,
                        deriv=0, eval_is_train=True
                    )
                    if bmode == "gcv":
                        return gcv_score(yv, yh_v, float(np.sum(lev_v)), weights=wv)
                    # Closed-form LOOCV residual for linear smoothers
                    denom = np.maximum(1.0 - lev_v, 1e-4)
                    loo_res = (yv - yh_v) / denom
                    return float(np.mean(wv * loo_res * loo_res))

                scores = np.array([_score_h(float(hv)) for hv in h_grid])
                best_i = int(np.argmin(scores))
                lo_h = np.log(h_grid[max(0, best_i - 1)])
                hi_h = np.log(h_grid[min(h_grid.size - 1, best_i + 1)])
                if hi_h > lo_h:
                    res_opt = optimize.minimize_scalar(
                        lambda lh: _score_h(float(np.exp(lh))),
                        bounds=(lo_h, hi_h),
                        method="bounded",
                        options={"xatol": 1e-2, "maxiter": 12},
                    )
                    h_opt = float(np.exp(res_opt.x))
                else:
                    h_opt = float(h_grid[best_i])
            else:
                raise ValueError(
                    f"Unknown bandwidth option {self.bandwidth!r}. "
                    "Pass a float or 'loocv', 'cv', 'gcv', 'silverman', 'scott'."
                )
        else:
            h_opt = float(self.bandwidth)
            if h_opt <= 0:
                raise ValueError("`bandwidth` must be strictly positive.")

        self._xv_ = xv
        self._yv_ = yv
        self._wv_ = wv
        self._h_opt_ = h_opt

        # Evaluate at all x (including NaN positions)
        h_all = self._bandwidths_for(x)
        y_smooth_s, lev_s, vf_s = _local_poly_kernel_eval(
            xv, yv, wv, x, h_all, self.degree, self.kernel, deriv=0, eval_is_train=False
        )
        # Recompute leverages accurately at valid indices
        _, lev_v, _ = _local_poly_kernel_eval(
            xv, yv, wv, xv, h_opt * knn_factor, self.degree, self.kernel, deriv=0, eval_is_train=True
        )
        lev_s[valid_pos] = lev_v

        sigma = estimate_noise(y_s, x=x)
        std_err_s = sigma * np.sqrt(np.maximum(vf_s, 0.0))
        edf = float(np.sum(lev_v))

        if val.inv_order is not None:
            x_out = x[val.inv_order]
            y_orig = y_s[val.inv_order]
            y_smooth = y_smooth_s[val.inv_order]
            std_err = std_err_s[val.inv_order]
        else:
            x_out = x
            y_orig = y_s
            y_smooth = y_smooth_s
            std_err = std_err_s

        self._raw_y_ = y_orig
        return SmoothingResult(
            y_smooth=y_smooth,
            x=x_out,
            residuals=y_orig - y_smooth,
            std_err=std_err,
            edf=edf,
            sigma=sigma,
            params={"bandwidth": h_opt, "degree": self.degree, "kernel": self.kernel},
        )

    def _bandwidths_for(self, x_eval: np.ndarray) -> np.ndarray:
        pts = x_eval.ravel()
        if self._k_nn_ is None:
            return np.full(pts.size, self._h_opt_, dtype=np.float64)
        h_out = np.empty(pts.size, dtype=np.float64)
        for i in range(pts.size):
            r_i = float(np.partition(np.abs(self._xv_ - pts[i]), self._k_nn_ - 1)[self._k_nn_ - 1])
            h_out[i] = self._h_opt_ * max(r_i / self._med_rad_, 1e-3)
        return h_out

    def _predict(self, x_new: np.ndarray) -> np.ndarray:
        h_vec = self._bandwidths_for(x_new)
        vals, _, _ = _local_poly_kernel_eval(
            self._xv_, self._yv_, self._wv_, x_new.ravel(), h_vec, self.degree, self.kernel, deriv=0
        )
        return vals.reshape(x_new.shape)

    def _derivative(self, x_new: np.ndarray, order: int = 1) -> np.ndarray:
        if order <= self.degree:
            h_vec = self._bandwidths_for(x_new)
            vals, _, _ = _local_poly_kernel_eval(
                self._xv_, self._yv_, self._wv_, x_new.ravel(), h_vec, self.degree, self.kernel, deriv=order
            )
            return vals.reshape(x_new.shape)
        return super()._derivative(x_new, order=order)


def kernel_smooth(
    x_or_y,
    y=None,
    *,
    bandwidth: Union[float, Literal["loocv", "cv", "gcv", "silverman", "scott"]] = "loocv",
    degree: int = 1,
    kernel: str = "gaussian",
    adaptive_knn: Optional[int] = None,
    weights=None,
    return_result: bool = False,
) -> Union[np.ndarray, SmoothingResult]:
    """Apply local polynomial / kernel regression smoothing."""
    est = KernelSmoother(
        bandwidth=bandwidth,
        degree=degree,
        kernel=kernel,
        adaptive_knn=adaptive_knn,
    ).fit(x_or_y, y, weights=weights)
    return est.result_ if return_result else est.y_smooth_
