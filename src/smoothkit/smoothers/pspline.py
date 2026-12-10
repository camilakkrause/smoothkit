"""Penalized B-spline (P-spline) smoother with GCV/AICc and shape constraints."""

from __future__ import annotations

from typing import Literal, Optional, Tuple, Union

import numpy as np
from scipy import optimize
from scipy.interpolate import BSpline

from ..base import BaseSmoother, SmoothingResult
from ..diagnostics.noise import estimate_noise
from ..diagnostics.selection import aicc_score, gcv_score


def _bspline_basis(x: np.ndarray, knots: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate dense B-spline basis matrix `(n, n_basis)` cleanly at all `x`."""
    x_clamped = np.clip(x, knots[degree], knots[-degree - 1])
    return BSpline.design_matrix(x_clamped, knots, degree).toarray()


class PSplineSmoother(BaseSmoother):
    """Eilers-Marx P-spline smoother with optional monotonicity & non-negativity constraints.

    Parameters
    ----------
    n_knots : int, default=25
        Number of interior/interval knots across `[min(x), max(x)]`.
    degree : int, default=3
        B-spline polynomial degree.
    diff_order : int, default=2
        Penalty difference order on spline coefficients.
    lam : float or {'gcv', 'aicc'}, default='gcv'
        Smoothing penalty or automatic selection criterion.
    monotone : {'increasing', 'decreasing'} or None, default=None
        Optional monotonicity constraint enforced via SLSQP QP on B-spline coefficients.
    non_negative : bool, default=False
        If True, constrains fitted B-spline coefficients to be `>= 0`.
    """

    def __init__(
        self,
        n_knots: int = 25,
        degree: int = 3,
        diff_order: int = 2,
        lam: Union[float, Literal["gcv", "aicc"]] = "gcv",
        monotone: Optional[Literal["increasing", "decreasing"]] = None,
        non_negative: bool = False,
    ) -> None:
        self.n_knots = n_knots
        self.degree = degree
        self.diff_order = diff_order
        self.lam = lam
        self.monotone = monotone
        self.non_negative = non_negative

    def _fit(self, x_or_y, y=None, *, weights=None) -> SmoothingResult:
        if self.degree < 0:
            raise ValueError("`degree` must be >= 0.")
        if self.n_knots < 2:
            raise ValueError("`n_knots` must be >= 2.")
        if self.diff_order < 0:
            raise ValueError("`diff_order` must be >= 0.")
        if self.monotone not in (None, "increasing", "decreasing"):
            raise ValueError("`monotone` must be None, 'increasing', or 'decreasing'.")

        val = self._validate_1d(x_or_y, y, weights=weights, sort_x=True)
        x = val.x
        y_s = val.y
        valid = val.valid_mask
        w = np.where(valid, val.weights, 0.0)
        if int(np.sum(valid & (w > 0.0))) < 1:
            raise ValueError("At least one finite data point with positive weight is required.")
        y_clean = np.where(valid, y_s, 0.0)

        x_min = float(x[0])
        x_max = float(x[-1])
        if x_max <= x_min:
            x_max = x_min + 1.0

        inner = np.linspace(x_min, x_max, self.n_knots)
        knots = np.concatenate([
            np.repeat(x_min, self.degree),
            inner,
            np.repeat(x_max, self.degree),
        ])
        B = _bspline_basis(x, knots, self.degree)
        k_basis = B.shape[1]

        D = np.eye(k_basis, dtype=np.float64)
        for _ in range(min(self.diff_order, max(0, k_basis - 1))):
            D = np.diff(D, axis=0)
        P = D.T @ D

        Bv = B[valid]
        wv = w[valid]
        yv = y_clean[valid]
        BtWB = Bv.T @ (wv[:, None] * Bv)
        BtWy = Bv.T @ (wv * yv)

        def _solve_unconstrained(lam_val: float) -> Tuple[np.ndarray, float, np.ndarray]:
            M = BtWB + float(lam_val) * P + 1e-12 * np.eye(k_basis)
            M_inv = np.linalg.pinv(M, rcond=1e-12)
            alpha = M_inv @ BtWy
            edf_val = float(np.clip(np.trace(M_inv @ BtWB), 0.0, float(yv.size)))
            return alpha, edf_val, M_inv

        if isinstance(self.lam, str):
            crit = self.lam.lower()
            if crit not in ("gcv", "aicc"):
                raise ValueError(f"Unknown `lam` criterion {self.lam!r}. Use a float, 'gcv', or 'aicc'.")
            lams = np.geomspace(1e-4, 1e6, 35)
            scores = np.empty(lams.size, dtype=np.float64)
            for i, li in enumerate(lams):
                a_i, edf_i, _ = _solve_unconstrained(float(li))
                yh_i = Bv @ a_i
                scores[i] = gcv_score(yv, yh_i, edf_i, weights=wv) if crit == "gcv" else aicc_score(yv, yh_i, edf_i, weights=wv)
            best_idx = int(np.argmin(scores))
            lo_l = np.log10(lams[max(0, best_idx - 1)])
            hi_l = np.log10(lams[min(lams.size - 1, best_idx + 1)])
            if hi_l > lo_l:
                def _obj(log10_l: float) -> float:
                    a_t, edf_t, _ = _solve_unconstrained(10.0 ** log10_l)
                    yh_t = Bv @ a_t
                    return gcv_score(yv, yh_t, edf_t, weights=wv) if crit == "gcv" else aicc_score(yv, yh_t, edf_t, weights=wv)
                opt = optimize.minimize_scalar(_obj, bounds=(lo_l, hi_l), method="bounded", options={"xatol": 1e-3, "maxiter": 15})
                lam_opt = float(10.0 ** opt.x)
            else:
                lam_opt = float(lams[best_idx])
        else:
            lam_opt = float(self.lam)
            if lam_opt < 0:
                raise ValueError("`lam` must be non-negative.")

        alpha, edf, M_inv = _solve_unconstrained(lam_opt)

        if self.monotone is not None or self.non_negative:
            M = BtWB + lam_opt * P
            constraints = []
            if self.monotone == "increasing":
                D1 = np.diff(np.eye(k_basis), axis=0)
                constraints.append({"type": "ineq", "fun": lambda a, D1=D1: D1 @ a, "jac": lambda a, D1=D1: D1})
                # Project initial guess via isotonic cumulative max
                alpha = np.maximum.accumulate(alpha)
            elif self.monotone == "decreasing":
                D1 = -np.diff(np.eye(k_basis), axis=0)
                constraints.append({"type": "ineq", "fun": lambda a, D1=D1: D1 @ a, "jac": lambda a, D1=D1: D1})
                alpha = -np.maximum.accumulate(-alpha)
            if self.non_negative:
                I_k = np.eye(k_basis)
                constraints.append({"type": "ineq", "fun": lambda a: a, "jac": lambda a, I_k=I_k: I_k})
                alpha = np.maximum(alpha, 0.0)

            res_qp = optimize.minimize(
                lambda a: 0.5 * float(a @ M @ a) - float(BtWy @ a),
                alpha,
                jac=lambda a: M @ a - BtWy,
                method="SLSQP",
                constraints=constraints,
                options={"ftol": 1e-10, "maxiter": 300},
            )
            alpha = res_qp.x

        spline = BSpline(knots, alpha, self.degree, extrapolate=True)
        self._spline_ = spline
        y_smooth_s = B @ alpha

        sigma = estimate_noise(y_s, x=x)
        dof_scale = max(float(yv.size) - edf, 1.0)
        res_v = yv - Bv @ alpha
        s_res = float(np.sqrt(np.sum(wv * res_v * res_v) / dof_scale))
        s_use = s_res if s_res > 0 else sigma
        cov_alpha = (s_use ** 2) * M_inv
        var_y = np.sum((B @ cov_alpha) * B, axis=1)
        std_err_s = np.sqrt(np.maximum(var_y, 0.0))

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
            params={
                "n_knots": self.n_knots,
                "degree": self.degree,
                "diff_order": self.diff_order,
                "lam": lam_opt,
                "monotone": self.monotone,
                "non_negative": self.non_negative,
            },
            metadata={"coefficients": alpha, "knots": knots},
        )

    def _predict(self, x_new: np.ndarray) -> np.ndarray:
        return np.asarray(self._spline_(x_new), dtype=np.float64)

    def _derivative(self, x_new: np.ndarray, order: int = 1) -> np.ndarray:
        return np.asarray(self._spline_.derivative(order)(x_new), dtype=np.float64)


def pspline_smooth(
    x_or_y,
    y=None,
    *,
    n_knots: int = 25,
    degree: int = 3,
    diff_order: int = 2,
    lam: Union[float, Literal["gcv", "aicc"]] = "gcv",
    monotone: Optional[Literal["increasing", "decreasing"]] = None,
    non_negative: bool = False,
    weights=None,
    return_result: bool = False,
) -> Union[np.ndarray, SmoothingResult]:
    """Apply P-spline smoothing with optional monotonicity/non-negativity constraints."""
    est = PSplineSmoother(
        n_knots=n_knots,
        degree=degree,
        diff_order=diff_order,
        lam=lam,
        monotone=monotone,
        non_negative=non_negative,
    ).fit(x_or_y, y, weights=weights)
    return est.result_ if return_result else est.y_smooth_
