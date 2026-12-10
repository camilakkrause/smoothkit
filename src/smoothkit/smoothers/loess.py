"""1D and N-D LOESS / LOWESS local polynomial regression smoother."""

from __future__ import annotations

from typing import Literal, Optional, Tuple, Union

import numpy as np
from scipy.spatial import cKDTree

from .._validation import validate_nd_xy
from ..base import BaseSmoother, SmoothingResult
from ..diagnostics.noise import estimate_noise
from ..savgol._core import kernel_weights


def _nd_poly_basis(U: np.ndarray, degree: int) -> np.ndarray:
    """Build local polynomial design matrix for centered, scaled `(k, d)` coordinates `U`."""
    k, d = U.shape
    cols = [np.ones(k, dtype=np.float64)]
    if degree >= 1:
        for j in range(d):
            cols.append(U[:, j])
    if degree >= 2:
        for j in range(d):
            cols.append(U[:, j] ** 2)
            for l in range(j + 1, d):
                cols.append(U[:, j] * U[:, l])
    return np.column_stack(cols)


def _loess_eval_point(
    X_loc: np.ndarray,
    y_loc: np.ndarray,
    w_loc: np.ndarray,
    x0: np.ndarray,
    degree: int,
    kernel: str,
    self_local_idx: Optional[int] = None,
) -> Tuple[float, float, float, Optional[float]]:
    """Solve single local polynomial fit at `x0` and return `(val, lev, vf, deriv1)`."""
    diff = X_loc - x0[None, :]
    dists = np.linalg.norm(diff, axis=1)
    h = max(float(np.max(dists)) * 1.0001, 1e-12)
    kw = kernel_weights(dists / h, kernel=kernel)
    w_eff = kw * w_loc
    sqrt_w = np.sqrt(np.maximum(w_eff, 0.0))

    U = diff / h
    V = _nd_poly_basis(U, degree=degree)
    if V.shape[0] <= V.shape[1]:
        # Fallback if neighborhood is too small for requested degree
        deg_eff = 1 if (degree == 2 and V.shape[0] > X_loc.shape[1] + 1) else 0
        V = _nd_poly_basis(U, degree=deg_eff)
    else:
        deg_eff = degree

    A = V * sqrt_w[:, None]
    pinv_A = np.linalg.pinv(A, rcond=1e-12)
    c0 = pinv_A[0] * sqrt_w
    val = float(c0 @ y_loc)
    vf = float(np.sum(c0 * c0))
    lev = float(c0[self_local_idx]) if self_local_idx is not None else 0.0

    deriv1 = None
    if X_loc.shape[1] == 1 and deg_eff >= 1:
        c1 = (pinv_A[1] * sqrt_w) / h
        deriv1 = float(c1 @ y_loc)

    return val, lev, vf, deriv1


class LOESS(BaseSmoother):
    """Locally Estimated Scatterplot Smoothing (LOESS) for 1D and N-D scattered data.

    Parameters
    ----------
    frac : float, default=0.25
        Fraction of valid points in `(0, 1]` used in each local neighborhood.
    degree : {0, 1, 2}, default=1
        Degree of local polynomial fit.
    kernel : {'tricube', 'epanechnikov', 'biweight', 'gaussian', 'uniform'}, default='tricube'
        Distance kernel weighting function.
    robust_iters : int, default=3
        Number of Cleveland Tukey-bisquare robustness reweighting iterations (`0` = non-robust).
    scale_features : bool, default=True
        Standardizes N-D feature axes before computing neighbor distances.
    """

    def __init__(
        self,
        frac: float = 0.25,
        degree: int = 1,
        kernel: Literal["tricube", "epanechnikov", "biweight", "gaussian", "uniform"] = "tricube",
        robust_iters: int = 3,
        scale_features: bool = True,
    ) -> None:
        self.frac = frac
        self.degree = degree
        self.kernel = kernel
        self.robust_iters = robust_iters
        self.scale_features = scale_features

    def fit(self, x, y=None, *, weights=None):
        """Fit LOESS to 1D `(y)` / `(x, y)` or N-D `(X, y)` data."""
        return super().fit(x, y, weights=weights)

    def _fit(self, x_or_y, y=None, *, weights=None) -> SmoothingResult:
        if not (0.0 < self.frac <= 1.0):
            raise ValueError(f"`frac` must be in (0, 1], got {self.frac}.")
        if self.degree not in (0, 1, 2):
            raise ValueError(f"`degree` must be 0, 1, or 2, got {self.degree}.")

        if y is None:
            y_raw = np.asarray(x_or_y, dtype=np.float64).copy()
            if y_raw.ndim != 1:
                raise ValueError("Single-argument `fit(y)` requires 1D array `y`.")
            x_raw = np.arange(y_raw.size, dtype=np.float64)
            was_1d = True
        else:
            x_in = np.asarray(x_or_y, dtype=np.float64)
            was_1d = x_in.ndim == 1
            x_raw = x_in
            y_raw = y

        X, y_arr, w_arr, valid = validate_nd_xy(x_raw, y_raw, weights=weights, allow_nan=True, min_points=1)
        n, d = X.shape

        if self.scale_features:
            mean = np.mean(X, axis=0)
            std = np.std(X, axis=0)
            std = np.where(std > 1e-12, std, 1.0)
        else:
            mean = np.zeros(d, dtype=np.float64)
            std = np.ones(d, dtype=np.float64)

        X_scaled = (X - mean) / std
        valid_idx = np.flatnonzero(valid & (w_arr > 0))
        m = valid_idx.size
        if m == 0:
            raise ValueError("At least one finite data point with positive weight is required.")
        X_v = X_scaled[valid_idx]
        y_v = y_arr[valid_idx]
        w_v = w_arr[valid_idx]

        n_terms = 1 if self.degree == 0 else (1 + d if self.degree == 1 else 1 + 2 * d + d * (d - 1) // 2)
        k = min(m, max(n_terms + 1, int(np.ceil(self.frac * m))))

        tree = cKDTree(X_v)
        _, nn_indices = tree.query(X_scaled, k=k)
        if k == 1:
            nn_indices = nn_indices[:, np.newaxis]

        orig_to_valid = np.full(n, -1, dtype=np.int64)
        orig_to_valid[valid_idx] = np.arange(m, dtype=np.int64)

        rob_w_v = np.ones(m, dtype=np.float64)
        y_hat = np.empty(n, dtype=np.float64)
        leverages = np.zeros(n, dtype=np.float64)
        var_factors = np.empty(n, dtype=np.float64)

        for it in range(self.robust_iters + 1):
            w_tot_v = w_v * rob_w_v
            for i in range(n):
                nbrs = nn_indices[i]
                v_i = orig_to_valid[i]
                self_pos = None
                if v_i >= 0:
                    matches = np.flatnonzero(nbrs == v_i)
                    if matches.size > 0:
                        self_pos = int(matches[0])
                val, lev, vf, _ = _loess_eval_point(
                    X_v[nbrs], y_v[nbrs], w_tot_v[nbrs], X_scaled[i],
                    self.degree, self.kernel, self_local_idx=self_pos
                )
                y_hat[i] = val
                leverages[i] = lev
                var_factors[i] = vf

            if it < self.robust_iters and m >= 4:
                res_v = np.abs(y_v - y_hat[valid_idx])
                med6 = max(6.0 * float(np.median(res_v)), 1e-12)
                u = res_v / med6
                new_rob = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
                if np.count_nonzero(new_rob > 1e-8) >= n_terms + 1:
                    rob_w_v = new_rob

        self._tree_ = tree
        self._X_v_ = X_v
        self._y_v_ = y_v
        self._w_tot_v_ = w_v * rob_w_v
        self._mean_ = mean
        self._std_ = std
        self._k_ = k
        self._was_1d_ = was_1d
        self._raw_y_ = y_arr

        edf = float(np.sum(leverages[valid]))
        if was_1d:
            sigma = estimate_noise(y_arr, x=X[:, 0])
        else:
            res_v = y_v - y_hat[valid_idx]
            dof = max(float(m) - edf, 1.0)
            sigma = float(np.sqrt(np.sum(res_v * res_v) / dof))
        std_err = sigma * np.sqrt(np.maximum(var_factors, 0.0))

        x_out = X[:, 0].copy() if was_1d else X.copy()
        return SmoothingResult(
            y_smooth=y_hat,
            x=x_out,
            residuals=y_arr - y_hat,
            std_err=std_err,
            edf=edf,
            sigma=sigma,
            params={"frac": self.frac, "degree": self.degree, "kernel": self.kernel},
            metadata={"robust_weights": rob_w_v},
        )

    def _predict_nd(self, x_new: np.ndarray, want_deriv: bool = False) -> np.ndarray:
        xq = np.asarray(x_new, dtype=np.float64)
        if self._X_v_.shape[1] == 1:
            Xq = xq.ravel()[:, np.newaxis]
            out_shape = xq.shape
        elif xq.ndim == 1:
            Xq = xq[np.newaxis, :]
            out_shape = (1,)
        else:
            Xq = xq
            out_shape = (xq.shape[0],)
        Xq_s = (Xq - self._mean_) / self._std_
        _, nn_idx = self._tree_.query(Xq_s, k=self._k_)
        if self._k_ == 1:
            nn_idx = nn_idx[:, np.newaxis]

        out = np.empty(Xq_s.shape[0], dtype=np.float64)
        for i in range(Xq_s.shape[0]):
            nbrs = nn_idx[i]
            val, _, _, d1 = _loess_eval_point(
                self._X_v_[nbrs], self._y_v_[nbrs], self._w_tot_v_[nbrs],
                Xq_s[i], self.degree, self.kernel
            )
            if want_deriv:
                if d1 is None:
                    raise ValueError("1D derivative requires `degree >= 1` and 1D `x`.")
                out[i] = d1 / float(self._std_[0])
            else:
                out[i] = val
        return out.reshape(out_shape)

    def _predict(self, x_new: np.ndarray) -> np.ndarray:
        return self._predict_nd(x_new, want_deriv=False)

    def _derivative(self, x_new: np.ndarray, order: int = 1) -> np.ndarray:
        if order == 1 and self._X_v_.shape[1] == 1 and self.degree >= 1:
            return self._predict_nd(x_new, want_deriv=True)
        return super()._derivative(x_new, order=order)


def loess(
    x_or_y,
    y=None,
    *,
    frac: float = 0.25,
    degree: int = 1,
    kernel: Literal["tricube", "epanechnikov", "biweight", "gaussian", "uniform"] = "tricube",
    robust_iters: int = 3,
    scale_features: bool = True,
    weights=None,
    return_result: bool = False,
) -> Union[np.ndarray, SmoothingResult]:
    """Apply 1D or N-D LOESS / LOWESS smoothing."""
    est = LOESS(
        frac=frac,
        degree=degree,
        kernel=kernel,
        robust_iters=robust_iters,
        scale_features=scale_features,
    ).fit(x_or_y, y, weights=weights)
    return est.result_ if return_result else est.y_smooth_
