"""Total Variation Denoising (O(n) Condat 1D TVD and ADMM higher-order L1 trend filtering)."""

from __future__ import annotations

from typing import Literal, Optional, Union

import numpy as np
from scipy import sparse
from scipy.linalg import cho_solve_banded, cholesky_banded

from .._validation import build_difference_matrix
from ..base import BaseSmoother, SmoothingResult
from ..diagnostics.noise import estimate_noise
from .whittaker import _csc_to_upper_banded


def condat_tvd_1d(y: np.ndarray, lam: float) -> np.ndarray:
    """Exact O(n) 1D Total Variation Denoising via Condat's (2013) direct algorithm.

    Solves: `argmin_x 0.5 * ||y - x||_2^2 + lam * sum_k |x_{k+1} - x_k|`.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    n = y_arr.size
    if n <= 1 or lam <= 0.0:
        return y_arr.copy()

    x = np.empty(n, dtype=np.float64)
    k = 0
    k0 = 0
    vmin = float(y_arr[0] - lam)
    vmax = float(y_arr[0] + lam)
    umin = -lam
    umax = lam
    k_minus = 0
    k_plus = 0

    while True:
        if k == n - 1:
            # Terminal check: enforce u_{n-1}(v) = 0
            if umin > 0.0:
                x[k0 : k_minus + 1] = vmin
                k = k_minus + 1
                k0 = k
                k_minus = k
                k_plus = k
                vmin = float(y_arr[k])
                vmax = float(y_arr[k] + 2.0 * lam)
                umin = -lam
                umax = lam
                continue
            if umax < 0.0:
                x[k0 : k_plus + 1] = vmax
                k = k_plus + 1
                k0 = k
                k_minus = k
                k_plus = k
                vmin = float(y_arr[k] - 2.0 * lam)
                vmax = float(y_arr[k])
                umin = -lam
                umax = lam
                continue
            v_end = vmin + (-umin) / float(n - k0)
            x[k0:n] = v_end
            break

        k_next = k + 1
        y_next = float(y_arr[k_next])
        umin = umin + (vmin - y_next)
        umax = umax + (vmax - y_next)

        if umin > lam:
            # Jump down after k_minus
            x[k0 : k_minus + 1] = vmin
            k = k_minus + 1
            k0 = k
            k_minus = k
            k_plus = k
            vmin = float(y_arr[k])
            vmax = float(y_arr[k] + 2.0 * lam)
            umin = -lam
            umax = lam
            continue

        if umax < -lam:
            # Jump up after k_plus
            x[k0 : k_plus + 1] = vmax
            k = k_plus + 1
            k0 = k
            k_minus = k
            k_plus = k
            vmin = float(y_arr[k] - 2.0 * lam)
            vmax = float(y_arr[k])
            umin = -lam
            umax = lam
            continue

        k = k_next
        seg_len = float(k - k0 + 1)
        if umin < -lam:
            vmin = vmin + (-lam - umin) / seg_len
            umin = -lam
            k_minus = k
        if umax > lam:
            vmax = vmax + (lam - umax) / seg_len
            umax = lam
            k_plus = k

    return x


def _soft_threshold(v: np.ndarray, thresh: float) -> np.ndarray:
    return np.sign(v) * np.maximum(np.abs(v) - thresh, 0.0)


def _admm_tvd(
    y_clean: np.ndarray,
    w: np.ndarray,
    D: sparse.csc_matrix,
    bw: int,
    lam: float,
    rho: Optional[float],
    max_iter: int,
    tol: float,
) -> np.ndarray:
    """ADMM solver for `0.5 * sum w_i (y_i - x_i)^2 + lam * ||D x||_1`."""
    n = y_clean.size
    if n <= bw or lam <= 0.0:
        return y_clean.copy()

    rho_val = float(rho) if rho is not None else max(float(lam), 1.0)
    P = (D.T @ D).tocsc()
    A = (sparse.diags(w, 0, format="csc") + rho_val * P).tocsc()
    ab = _csc_to_upper_banded(A, bw)
    try:
        U = cholesky_banded(ab, lower=False)
    except np.linalg.LinAlgError:
        ab[bw, :] += 1e-12 * max(1.0, float(np.max(ab[bw, :])))
        U = cholesky_banded(ab, lower=False)

    wy = w * y_clean
    x = y_clean.copy()
    z = D @ x
    u = np.zeros_like(z)
    Dt = D.T.tocsc()
    thresh = lam / rho_val
    m = z.size

    for _ in range(max_iter):
        rhs = wy + rho_val * (Dt @ (z - u))
        x = cho_solve_banded((U, False), rhs)
        Dx = D @ x
        z_new = _soft_threshold(Dx + u, thresh)
        r_norm = float(np.linalg.norm(Dx - z_new))
        s_norm = float(np.linalg.norm(rho_val * (Dt @ (z_new - z))))
        z = z_new
        u = u + (Dx - z)

        eps_pri = np.sqrt(m) * tol + tol * max(float(np.linalg.norm(Dx)), float(np.linalg.norm(z)))
        eps_dual = np.sqrt(n) * tol + tol * float(np.linalg.norm(rho_val * (Dt @ u)))
        if r_norm <= eps_pri and s_norm <= eps_dual:
            break

    return x


class TotalVariationDenoiser(BaseSmoother):
    """Total Variation Denoising (1D TVD and higher-order L1 trend filtering).

    Solves `argmin_x 0.5 * sum w_i (y_i - x_i)^2 + lam * ||D_order x||_1`.

    Parameters
    ----------
    lam : float or 'auto', default=1.0
        L1 penalty weight (or `'auto'` heuristic scaled by noise and `sqrt(log(n))`).
    order : int, default=1
        Difference order (`1` = piecewise-constant TVD, `2` = piecewise-linear L1 trend filtering).
    method : {'auto', 'condat', 'admm'}, default='auto'
        Solver backend. `'auto'` uses exact $O(n)$ Condat (2013) for unweighted complete `order=1`
        and banded-Cholesky ADMM otherwise.
    rho : float, optional
        ADMM augmented Lagrangian parameter.
    max_iter : int, default=1000
        Maximum ADMM iterations.
    tol : float, default=1e-6
        ADMM primal/dual stopping tolerance.
    """

    def __init__(
        self,
        lam: Union[float, Literal["auto"]] = 1.0,
        order: int = 1,
        method: Literal["auto", "condat", "admm"] = "auto",
        rho: Optional[float] = None,
        max_iter: int = 1000,
        tol: float = 1e-6,
    ) -> None:
        self.lam = lam
        self.order = order
        self.method = method
        self.rho = rho
        self.max_iter = max_iter
        self.tol = tol

    def _fit(self, x_or_y, y=None, *, weights=None) -> SmoothingResult:
        val = self._validate_1d(x_or_y, y, weights=weights, sort_x=True)
        x = val.x
        y_s = val.y
        valid = val.valid_mask
        w = np.where(valid, val.weights, 0.0)
        y_clean = np.where(valid, y_s, 0.0)
        n = x.size

        sigma = estimate_noise(y_s, x=x)
        if isinstance(self.lam, str):
            if self.lam.lower() != "auto":
                raise ValueError(f"Unknown `lam` {self.lam!r}. Pass a float or 'auto'.")
            base_s = max(sigma, 1e-12 * max(float(np.std(y_s[valid])), 1.0))
            if self.order == 1:
                lam_val = 0.6 * base_s * np.sqrt(max(np.log(max(n, 2)), 1.0))
            else:
                lam_val = 1.5 * base_s * (max(np.log(max(n, 2)), 1.0) ** (self.order * 0.5))
        else:
            lam_val = float(self.lam)
            if lam_val < 0:
                raise ValueError("`lam` must be non-negative.")

        all_valid = bool(np.all(valid))
        unit_weights = bool(np.allclose(w, 1.0))
        m_choice = self.method.lower()
        if m_choice not in ("auto", "condat", "admm"):
            raise ValueError(f"Unknown method {self.method!r}. Use 'auto', 'condat', or 'admm'.")

        if self.order == 1 and all_valid and unit_weights and m_choice in ("auto", "condat"):
            # 1D TVD penalty ||D_1 x||_1 = sum |x_{k+1} - x_k| is independent of x spacing
            y_hat_s = condat_tvd_1d(y_clean, lam_val)
            solver_used = "condat"
        else:
            D = build_difference_matrix(n, order=self.order, x=x if self.order > 1 else None, normalize=True)
            y_hat_s = _admm_tvd(
                y_clean, w, D, self.order, lam_val, self.rho, self.max_iter, self.tol
            )
            solver_used = "admm"

        # Effective degrees of freedom for L1 trend filtering (Tibshirani & Taylor 2012):
        # number of active knots + order (number of constant/linear segments)
        if n > self.order:
            D_eval = build_difference_matrix(n, order=self.order, x=x if self.order > 1 else None, normalize=True)
            d_vals = D_eval @ y_hat_s
            scale_d = max(float(np.std(y_s[valid])), 1.0) * 1e-6
            edf = float(min(n, int(np.sum(np.abs(d_vals) > scale_d)) + self.order))
        else:
            edf = float(n)

        if val.inv_order is not None:
            x_out = x[val.inv_order]
            y_orig = y_s[val.inv_order]
            y_smooth = y_hat_s[val.inv_order]
        else:
            x_out = x
            y_orig = y_s
            y_smooth = y_hat_s

        self._raw_y_ = y_orig
        return SmoothingResult(
            y_smooth=y_smooth,
            x=x_out,
            residuals=y_orig - y_smooth,
            edf=edf,
            sigma=sigma,
            params={"lam": lam_val, "order": self.order},
            metadata={"solver": solver_used},
        )


def tv_denoise(
    x_or_y,
    y=None,
    *,
    lam: Union[float, Literal["auto"]] = 1.0,
    order: int = 1,
    method: Literal["auto", "condat", "admm"] = "auto",
    rho: Optional[float] = None,
    max_iter: int = 1000,
    tol: float = 1e-6,
    weights=None,
    return_result: bool = False,
) -> Union[np.ndarray, SmoothingResult]:
    """Apply 1D Total Variation Denoising or L1 Trend Filtering."""
    est = TotalVariationDenoiser(
        lam=lam, order=order, method=method, rho=rho, max_iter=max_iter, tol=tol
    ).fit(x_or_y, y, weights=weights)
    return est.result_ if return_result else est.y_smooth_
