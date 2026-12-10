"""Scattered 1D and N-D interpolators: Kriging/GP, Moving Least Squares, and Polyharmonic Splines."""

from __future__ import annotations

from typing import Literal, Optional, Tuple, Union

import numpy as np
from scipy import linalg, optimize
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .._validation import validate_nd_xy
from ..base import BaseInterpolator


def _poly_design_nd(X: np.ndarray, degree: int) -> np.ndarray:
    """Build polynomial design matrix up to `degree` (0, 1, or 2) for `(n, d)` array `X`."""
    n, d = X.shape
    cols = [np.ones(n, dtype=np.float64)]
    if degree >= 1:
        for j in range(d):
            cols.append(X[:, j])
    if degree >= 2:
        for j in range(d):
            cols.append(X[:, j] ** 2)
            for l in range(j + 1, d):
                cols.append(X[:, j] * X[:, l])
    return np.column_stack(cols)


def _eval_gp_kernel(
    r: np.ndarray,
    kernel: str,
    alpha_rq: float = 1.0,
) -> np.ndarray:
    """Evaluate isotropic correlation kernel `k(r)` for scaled distance matrix `r = ||x - x'|| / ell`."""
    k = kernel.lower()
    if k == "rbf":
        return np.exp(-0.5 * r * r)
    if k == "matern12":
        return np.exp(-r)
    if k == "matern32":
        s3 = np.sqrt(3.0) * r
        return (1.0 + s3) * np.exp(-s3)
    if k == "matern52":
        s5 = np.sqrt(5.0) * r
        return (1.0 + s5 + (5.0 / 3.0) * r * r) * np.exp(-s5)
    if k == "rational_quadratic":
        return (1.0 + (r * r) / (2.0 * alpha_rq)) ** (-alpha_rq)
    if k == "cubic":
        # Compactly supported Wendland/cubic correlation
        u = np.clip(r, 0.0, 1.0)
        return np.where(r <= 1.0, 1.0 - 3.0 * u * u + 2.0 * (u ** 3), 0.0)
    raise ValueError(
        f"Unknown kernel {kernel!r}. Choose from 'rbf', 'matern12', 'matern32', "
        "'matern52', 'rational_quadratic', 'cubic'."
    )


class KrigingInterpolator(BaseInterpolator):
    """Ordinary, Simple, and Universal Kriging / Gaussian Process interpolator (1D & N-D).

    Supports REML/LML hyperparameter optimization for `length_scale` and optional `nugget`,
    exact predictive standard deviations via `predict(x_new, return_std=True)`, and 1D derivatives.

    Parameters
    ----------
    kernel : {'matern52', 'matern32', 'matern12', 'rbf', 'rational_quadratic', 'cubic'}, default='matern52'
        Spatial correlation kernel.
    length_scale : float or array-like, optional
        Correlation length scale(s) in input units. Auto-estimated if `optimize=True`.
    signal_variance : float, optional
        Prior variance `sigma_f^2`. Estimated analytically via concentrated REML if None.
    nugget : float, default=1e-10
        Relative observation noise / jitter ratio (`nugget * signal_variance` added to diagonal).
    trend : {'zero', 'constant', 'linear', 'quadratic'}, default='constant'
        Mean trend model (`'zero'`=Simple, `'constant'`=Ordinary, `'linear'`/`'quadratic'`=Universal).
    optimize : bool, default=True
        If True, optimizes `length_scale` (and `nugget` if `optimize_nugget=True`) by REML/LML.
    optimize_nugget : bool, default=False
        If True, jointly tunes the noise-to-signal ratio `nugget` (for noisy regression/smoothing).
    alpha_rq : float, default=1.0
        Shape parameter for `'rational_quadratic'` kernel.
    """

    def __init__(
        self,
        kernel: Literal["rbf", "matern12", "matern32", "matern52", "rational_quadratic", "cubic"] = "matern52",
        length_scale: Optional[Union[float, np.ndarray]] = None,
        signal_variance: Optional[float] = None,
        nugget: float = 1e-10,
        trend: Literal["zero", "constant", "linear", "quadratic"] = "constant",
        optimize: bool = True,
        optimize_nugget: bool = False,
        alpha_rq: float = 1.0,
    ) -> None:
        self.kernel = kernel
        self.length_scale = length_scale
        self.signal_variance = signal_variance
        self.nugget = nugget
        self.trend = trend
        self.optimize = optimize
        self.optimize_nugget = optimize_nugget
        self.alpha_rq = alpha_rq

    def _trend_degree(self) -> int:
        t = self.trend.lower()
        if t == "zero":
            return -1
        if t == "constant":
            return 0
        if t == "linear":
            return 1
        if t == "quadratic":
            return 2
        raise ValueError(f"Unknown trend {self.trend!r}. Use 'zero', 'constant', 'linear', or 'quadratic'.")

    def _build_trend(self, X_s: np.ndarray) -> Optional[np.ndarray]:
        deg = self._trend_degree()
        if deg < 0:
            return None
        return _poly_design_nd(X_s, degree=deg)

    def _reml_eval(
        self,
        X_s: np.ndarray,
        y: np.ndarray,
        F: Optional[np.ndarray],
        ell: np.ndarray,
        eta: float,
    ) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Evaluate negative concentrated REML/LML and return GLS state."""
        n = X_s.shape[0]
        r_mat = cdist(X_s / ell[None, :], X_s / ell[None, :], metric="euclidean")
        R = _eval_gp_kernel(r_mat, self.kernel, self.alpha_rq)
        R[np.diag_indices(n)] += max(eta, 1e-12)

        try:
            L, lower = linalg.cho_factor(R, lower=True, check_finite=False)
        except linalg.LinAlgError:
            return 1e30, 1.0, np.eye(n), np.zeros(n), np.zeros(0), None, None

        logdet_R = 2.0 * float(np.sum(np.log(np.diag(L))))
        alpha_y = linalg.cho_solve((L, lower), y, check_finite=False)

        if F is None:
            quad = float(y @ alpha_y)
            sf2 = float(self.signal_variance) if self.signal_variance is not None else max(quad / float(n), 1e-18)
            nll = 0.5 * (n * np.log(sf2) + logdet_R + quad / sf2)
            return nll, sf2, L, alpha_y, np.zeros(0), None, None

        p = F.shape[1]
        Rinv_F = linalg.cho_solve((L, lower), F, check_finite=False)
        FtRinvF = F.T @ Rinv_F + 1e-12 * np.eye(p)
        try:
            L_F, lower_F = linalg.cho_factor(FtRinvF, lower=True, check_finite=False)
        except linalg.LinAlgError:
            return 1e30, 1.0, L, alpha_y, np.zeros(p), None, None

        logdet_F = 2.0 * float(np.sum(np.log(np.diag(L_F))))
        beta = linalg.cho_solve((L_F, lower_F), F.T @ alpha_y, check_finite=False)
        res = y - F @ beta
        alpha_r = linalg.cho_solve((L, lower), res, check_finite=False)
        quad = float(res @ alpha_r)
        dof = max(n - p, 1)
        sf2 = float(self.signal_variance) if self.signal_variance is not None else max(quad / float(dof), 1e-18)
        nll = 0.5 * (dof * np.log(sf2) + logdet_R + logdet_F + quad / sf2)
        return nll, sf2, L, alpha_r, beta, (L_F, lower_F), Rinv_F

    def _fit(self, x, y, **kwargs) -> None:
        X, y_arr, _, valid = validate_nd_xy(x, y, allow_nan=True, min_points=2)
        X_v = X[valid]
        y_v = y_arr[valid]
        n, d = X_v.shape

        self._was_1d_ = np.asarray(x).ndim == 1
        self._x_mean_ = np.mean(X_v, axis=0)
        x_std = np.std(X_v, axis=0)
        self._x_std_ = np.where(x_std > 1e-12, x_std, 1.0)
        X_s = (X_v - self._x_mean_) / self._x_std_

        F = self._build_trend(X_s)
        if F is not None and F.shape[1] >= n:
            F = _poly_design_nd(X_s, degree=0)

        if self.length_scale is None:
            ell_init = np.ones(d, dtype=np.float64) * 0.5
        else:
            ls = np.asarray(self.length_scale, dtype=np.float64)
            if ls.ndim == 0:
                ell_init = np.full(d, float(ls), dtype=np.float64) / self._x_std_
            else:
                ell_init = ls / self._x_std_
            ell_init = np.maximum(ell_init, 1e-4)

        eta_init = max(float(self.nugget), 1e-12)
        ell_opt = ell_init.copy()
        eta_opt = eta_init

        if self.optimize and (self.length_scale is None or self.optimize_nugget):
            if self.length_scale is None and self.optimize_nugget:
                x0 = np.array([np.log(float(np.mean(ell_init))), np.log(max(eta_init, 1e-4))])
                bounds = [(-4.0, 4.0), (np.log(1e-8), np.log(10.0))]

                def _obj(p):
                    ell_p = np.full(d, np.exp(p[0]))
                    return self._reml_eval(X_s, y_v, F, ell_p, float(np.exp(p[1])))[0]

                res_opt = optimize.minimize(_obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 50})
                ell_opt = np.full(d, float(np.exp(res_opt.x[0])))
                eta_opt = float(np.exp(res_opt.x[1]))
            elif self.optimize_nugget:
                # Preserve user's length_scale (including anisotropic arrays) and optimize nugget only
                res_opt = optimize.minimize_scalar(
                    lambda ln_eta: self._reml_eval(X_s, y_v, F, ell_opt, float(np.exp(ln_eta)))[0],
                    bounds=(np.log(1e-8), np.log(10.0)),
                    method="bounded",
                    options={"maxiter": 35},
                )
                eta_opt = float(np.exp(res_opt.x))
            else:
                res_opt = optimize.minimize_scalar(
                    lambda le: self._reml_eval(X_s, y_v, F, np.full(d, float(np.exp(le))), eta_init)[0],
                    bounds=(-4.0, 4.0),
                    method="bounded",
                    options={"maxiter": 35},
                )
                ell_opt = np.full(d, float(np.exp(res_opt.x)))

        _, sf2, L, alpha_r, beta, F_chol, Rinv_F = self._reml_eval(X_s, y_v, F, ell_opt, eta_opt)

        self._X_s_ = X_s
        self._y_v_ = y_v
        self._F_ = F
        self._ell_ = ell_opt
        self._eta_ = eta_opt
        self._sf2_ = sf2
        self._L_ = L
        self._alpha_r_ = alpha_r
        self._beta_ = beta
        self._F_chol_ = F_chol
        self._Rinv_F_ = Rinv_F
        self.length_scale_ = ell_opt * self._x_std_
        self.signal_variance_ = sf2
        self.noise_variance_ = eta_opt * sf2
        self._is_fitted = True

    def _to_std_coords(self, x_new) -> Tuple[np.ndarray, Tuple[int, ...], bool]:
        xq = np.asarray(x_new, dtype=np.float64)
        scalar = xq.ndim == 0
        if xq.ndim == 0:
            X_q = np.array([[float(xq)]], dtype=np.float64)
            orig_shape: Tuple[int, ...] = ()
        elif xq.ndim == 1:
            if self._X_s_.shape[1] == 1:
                X_q = xq[:, np.newaxis]
                orig_shape = xq.shape
            else:
                X_q = xq[np.newaxis, :]
                orig_shape = (1,)
        else:
            X_q = xq
            orig_shape = (xq.shape[0],)
        return (X_q - self._x_mean_) / self._x_std_, orig_shape, scalar

    def predict(self, x_new, return_std: bool = False):
        """Predict Kriging mean (and optionally posterior standard deviation)."""
        self._check_is_fitted()
        Xq_s, orig_shape, scalar = self._to_std_coords(x_new)
        r_mat = cdist(Xq_s / self._ell_[None, :], self._X_s_ / self._ell_[None, :], metric="euclidean")
        K_star = _eval_gp_kernel(r_mat, self.kernel, self.alpha_rq)

        mean = K_star @ self._alpha_r_
        if self._F_ is not None:
            Fq = self._build_trend(Xq_s)
            if Fq.shape[1] != self._F_.shape[1]:
                Fq = _poly_design_nd(Xq_s, degree=0)
            mean = mean + Fq @ self._beta_
        else:
            Fq = None

        mean_out = mean[0] if scalar else mean.reshape(orig_shape)
        if not return_std:
            return mean_out

        # Predictive variance: sf2 * (1 - k_*^T R^{-1} k_* + u^T (F^T R^{-1} F)^{-1} u)
        v = linalg.solve_triangular(self._L_, K_star.T, lower=True, check_finite=False)
        var = 1.0 - np.sum(v * v, axis=0)
        if self._F_ is not None and self._F_chol_ is not None:
            # u^T = Fq - K_star @ R^{-1} F = Fq - K_star @ Rinv_F
            U = (Fq - K_star @ self._Rinv_F_).T
            Z = linalg.cho_solve(self._F_chol_, U, check_finite=False)
            var = var + np.sum(U * Z, axis=0)

        std = np.sqrt(np.maximum(self._sf2_ * var, 0.0))
        std_out = std[0] if scalar else std.reshape(orig_shape)
        return mean_out, std_out

    def _predict(self, x_new) -> np.ndarray:
        return self.predict(x_new, return_std=False)

    def __call__(self, x_new, return_std: bool = False):
        """Evaluate Kriging mean (and optionally predictive standard deviation)."""
        return self.predict(x_new, return_std=return_std)

    def _derivative(self, x_new, order: int = 1) -> np.ndarray:
        if self._X_s_.shape[1] != 1:
            raise NotImplementedError("KrigingInterpolator.derivative is supported for 1D inputs only.")
        return super()._derivative(x_new, order=order)

    def _integrate(self, a: float, b: float) -> float:
        if self._X_s_.shape[1] != 1:
            raise NotImplementedError("KrigingInterpolator.integrate is supported for 1D inputs only.")
        return super()._integrate(a, b)


class MovingLeastSquares(BaseInterpolator):
    """Moving Least Squares (MLS) scattered data interpolator/approximator (1D & N-D).

    Reproduces polynomials up to `degree` exactly over scattered point clouds.

    Parameters
    ----------
    degree : {0, 1, 2}, default=2
        Local polynomial reproduction degree.
    radius : float, optional
        Support radius for compact kernels (`'wendland'`, `'tricube'`). Auto-adapted from
        `k_neighbors` if None.
    k_neighbors : int, optional
        Number of nearest neighbors when `radius is None` (defaults to `max(2*n_terms, 8)`).
    kernel : {'wendland', 'gaussian', 'tricube', 'shepard'}, default='wendland'
        Distance weighting function.
    eps : float, default=1e-12
        Regularization epsilon for Shepard / singularity avoidance.
    """

    def __init__(
        self,
        degree: int = 2,
        radius: Optional[float] = None,
        k_neighbors: Optional[int] = None,
        kernel: Literal["wendland", "gaussian", "tricube", "shepard"] = "wendland",
        eps: float = 1e-12,
    ) -> None:
        self.degree = degree
        self.radius = radius
        self.k_neighbors = k_neighbors
        self.kernel = kernel
        self.eps = eps

    def _fit(self, x, y, **kwargs) -> None:
        if self.degree not in (0, 1, 2):
            raise ValueError("`degree` must be 0, 1, or 2.")
        if self.k_neighbors is not None and self.k_neighbors < 1:
            raise ValueError("`k_neighbors` must be >= 1.")
        if self.radius is not None and self.radius <= 0:
            raise ValueError("`radius` must be > 0.")
        X, y_arr, _, valid = validate_nd_xy(x, y, allow_nan=True, min_points=1)
        X_v = X[valid]
        y_v = y_arr[valid]
        n, d = X_v.shape

        self._X_v_ = X_v
        self._y_v_ = y_v
        self._d_ = d
        self._tree_ = cKDTree(X_v)
        n_terms = 1 if self.degree == 0 else (1 + d if self.degree == 1 else 1 + 2 * d + d * (d - 1) // 2)
        self._k_ = min(n, self.k_neighbors if self.k_neighbors is not None else max(2 * n_terms, 8))
        self._is_fitted = True

    def _mls_weight(self, dist: np.ndarray, h: float) -> np.ndarray:
        u = dist / max(h, 1e-12)
        k = self.kernel.lower()
        if k == "wendland":
            t = np.clip(u, 0.0, 1.0)
            return ((1.0 - t) ** 4) * (4.0 * t + 1.0)
        if k == "tricube":
            t = np.clip(u, 0.0, 1.0)
            return (1.0 - t ** 3) ** 3
        if k == "gaussian":
            return np.exp(-0.5 * (2.5 * u) ** 2)
        if k == "shepard":
            return 1.0 / (dist * dist + self.eps)
        raise ValueError(f"Unknown kernel {self.kernel!r}. Use 'wendland', 'gaussian', 'tricube', or 'shepard'.")

    def _predict(self, x_new) -> np.ndarray:
        xq = np.asarray(x_new, dtype=np.float64)
        scalar = xq.ndim == 0
        if xq.ndim == 0:
            Xq = np.array([[float(xq)]], dtype=np.float64)
            orig_shape: Tuple[int, ...] = ()
        elif xq.ndim == 1 and self._d_ == 1:
            Xq = xq[:, np.newaxis]
            orig_shape = xq.shape
        elif xq.ndim == 1:
            Xq = xq[np.newaxis, :]
            orig_shape = (1,)
        else:
            Xq = xq
            orig_shape = (xq.shape[0],)

        out = np.empty(Xq.shape[0], dtype=np.float64)
        for i in range(Xq.shape[0]):
            x0 = Xq[i]
            if self.radius is not None:
                idx = np.array(self._tree_.query_ball_point(x0, self.radius), dtype=np.int64)
                if idx.size < self._k_:
                    dists, idx = self._tree_.query(x0, k=self._k_)
                    idx = np.atleast_1d(idx)
                    dists = np.atleast_1d(dists)
                    h = max(float(np.max(dists)) * 1.0001, 1e-12)
                else:
                    dists = np.linalg.norm(self._X_v_[idx] - x0[None, :], axis=1)
                    h = float(self.radius) * 1.0001
            else:
                dists, idx = self._tree_.query(x0, k=self._k_)
                idx = np.atleast_1d(idx)
                dists = np.atleast_1d(dists)
                h = max(float(np.max(dists)) * 1.0001, 1e-12)

            if np.min(dists) <= 1e-14:
                out[i] = float(self._y_v_[idx[int(np.argmin(dists))]])
                continue

            w = self._mls_weight(dists, h)
            sqrt_w = np.sqrt(np.maximum(w, 0.0))
            U = (self._X_v_[idx] - x0[None, :]) / h
            V = _poly_design_nd(U, degree=self.degree)
            if V.shape[0] < V.shape[1]:
                V = _poly_design_nd(U, degree=min(1, self.degree))
            A = V * sqrt_w[:, None]
            b = self._y_v_[idx] * sqrt_w
            coeffs, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
            out[i] = float(coeffs[0])

        return out[0] if scalar else out.reshape(orig_shape)

    def _derivative(self, x_new, order: int = 1) -> np.ndarray:
        if self._d_ != 1:
            raise NotImplementedError("MovingLeastSquares.derivative is supported for 1D inputs only.")
        return super()._derivative(x_new, order=order)

    def _integrate(self, a: float, b: float) -> float:
        if self._d_ != 1:
            raise NotImplementedError("MovingLeastSquares.integrate is supported for 1D inputs only.")
        return super()._integrate(a, b)


class PolyharmonicSpline(BaseInterpolator):
    """Polyharmonic Radial Basis Function (RBF) spline with polynomial augmentation (1D & N-D).

    Uses kernels `phi(r) = r^k` (odd `k`) or `r^k log(r)` (even `k`, including `k=2` Thin-Plate Spline)
    augmented with an exact polynomial tail for conditional positive definiteness.

    Parameters
    ----------
    order : {1, 2, 3, 4}, default=2
        Polyharmonic order (`1`=$r$, `2`=$r^2\\ln r$ thin-plate spline, `3`=$r^3$, `4`=$r^4\\ln r$).
    smoothing : float, default=0.0
        Non-negative ridge smoothing parameter added to the RBF diagonal (`0.0` = exact interpolation).
    """

    def __init__(self, order: Literal[1, 2, 3, 4] = 2, smoothing: float = 0.0) -> None:
        self.order = order
        self.smoothing = smoothing

    @staticmethod
    def _phi(r: np.ndarray, order: int) -> np.ndarray:
        if order == 1:
            return r
        if order == 2:
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(r > 0.0, (r * r) * np.log(np.maximum(r, 1e-300)), 0.0)
        if order == 3:
            return r ** 3
        if order == 4:
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(r > 0.0, (r ** 4) * np.log(np.maximum(r, 1e-300)), 0.0)
        raise ValueError(f"`order` must be 1, 2, 3, or 4, got {order}.")

    def _fit(self, x, y, **kwargs) -> None:
        if self.order not in (1, 2, 3, 4):
            raise ValueError(f"`order` must be 1, 2, 3, or 4, got {self.order}.")
        if self.smoothing < 0:
            raise ValueError("`smoothing` must be >= 0.")

        X, y_arr, _, valid = validate_nd_xy(x, y, allow_nan=True, min_points=1)
        X_v = X[valid]
        y_v = y_arr[valid]
        n, d = X_v.shape

        self._x_mean_ = np.mean(X_v, axis=0)
        x_std = np.std(X_v, axis=0)
        self._x_std_ = np.where(x_std > 1e-12, x_std, 1.0)
        X_s = (X_v - self._x_mean_) / self._x_std_

        poly_deg = 1 if self.order <= 2 else 2
        P = _poly_design_nd(X_s, degree=poly_deg)
        if P.shape[1] >= n:
            poly_deg = 0 if n <= d else 1
            P = _poly_design_nd(X_s, degree=poly_deg)
        m = P.shape[1]

        r_mat = cdist(X_s, X_s, metric="euclidean")
        K = self._phi(r_mat, self.order)
        if self.smoothing > 0.0:
            K[np.diag_indices(n)] += float(self.smoothing)

        # Saddle-point augmented linear system: [[K, P], [P^T, 0]] [w, c] = [y, 0]
        M = np.zeros((n + m, n + m), dtype=np.float64)
        M[:n, :n] = K
        M[:n, n:] = P
        M[n:, :n] = P.T
        rhs = np.zeros(n + m, dtype=np.float64)
        rhs[:n] = y_v

        try:
            sol = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            sol, _, _, _ = np.linalg.lstsq(M, rhs, rcond=None)

        self._X_s_ = X_s
        self._d_ = d
        self._poly_deg_ = poly_deg
        self._w_ = sol[:n]
        self._c_ = sol[n:]
        self._is_fitted = True

    def _predict(self, x_new) -> np.ndarray:
        xq = np.asarray(x_new, dtype=np.float64)
        scalar = xq.ndim == 0
        if xq.ndim == 0:
            Xq = np.array([[float(xq)]], dtype=np.float64)
            orig_shape: Tuple[int, ...] = ()
        elif xq.ndim == 1 and self._d_ == 1:
            Xq = xq[:, np.newaxis]
            orig_shape = xq.shape
        elif xq.ndim == 1:
            Xq = xq[np.newaxis, :]
            orig_shape = (1,)
        else:
            Xq = xq
            orig_shape = (xq.shape[0],)

        Xq_s = (Xq - self._x_mean_) / self._x_std_
        r_mat = cdist(Xq_s, self._X_s_, metric="euclidean")
        K_star = self._phi(r_mat, self.order)
        P_star = _poly_design_nd(Xq_s, degree=self._poly_deg_)
        vals = K_star @ self._w_ + P_star @ self._c_
        return vals[0] if scalar else vals.reshape(orig_shape)

    def _derivative(self, x_new, order: int = 1) -> np.ndarray:
        if self._d_ != 1:
            raise NotImplementedError("PolyharmonicSpline.derivative is supported for 1D inputs only.")
        return super()._derivative(x_new, order=order)

    def _integrate(self, a: float, b: float) -> float:
        if self._d_ != 1:
            raise NotImplementedError("PolyharmonicSpline.integrate is supported for 1D inputs only.")
        return super()._integrate(a, b)


def kriging_interp(
    x,
    y,
    x_new,
    *,
    kernel: Literal["rbf", "matern12", "matern32", "matern52", "rational_quadratic", "cubic"] = "matern52",
    length_scale: Optional[Union[float, np.ndarray]] = None,
    nugget: float = 1e-10,
    trend: Literal["zero", "constant", "linear", "quadratic"] = "constant",
    optimize: bool = True,
    optimize_nugget: bool = False,
    return_std: bool = False,
):
    """Evaluate Kriging / Gaussian Process interpolation at `x_new`."""
    return KrigingInterpolator(
        kernel=kernel,
        length_scale=length_scale,
        nugget=nugget,
        trend=trend,
        optimize=optimize,
        optimize_nugget=optimize_nugget,
    ).fit(x, y).predict(x_new, return_std=return_std)


def mls_interp(
    x,
    y,
    x_new,
    *,
    degree: int = 2,
    radius: Optional[float] = None,
    k_neighbors: Optional[int] = None,
    kernel: Literal["wendland", "gaussian", "tricube", "shepard"] = "wendland",
) -> np.ndarray:
    """Evaluate Moving Least Squares scattered interpolation at `x_new`."""
    return MovingLeastSquares(
        degree=degree, radius=radius, k_neighbors=k_neighbors, kernel=kernel
    ).fit(x, y).predict(x_new)


def polyharmonic_interp(
    x,
    y,
    x_new,
    *,
    order: Literal[1, 2, 3, 4] = 2,
    smoothing: float = 0.0,
) -> np.ndarray:
    """Evaluate Polyharmonic RBF spline interpolation at `x_new`."""
    return PolyharmonicSpline(order=order, smoothing=smoothing).fit(x, y).predict(x_new)
