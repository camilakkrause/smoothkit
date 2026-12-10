"""Whittaker-Eilers penalized least squares smoothers (1D, Asymmetric, and 2D)."""

from __future__ import annotations

from typing import Literal, Optional, Tuple, Union

import numpy as np
from scipy import optimize, sparse
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.sparse.linalg import spsolve

from .._validation import (
    build_difference_matrix,
    validate_2d_grid,
)
from ..base import BaseSmoother, SmoothingResult
from ..diagnostics.noise import estimate_noise
from ..diagnostics.selection import aicc_score, gcv_score, vcurve_select


def _csc_to_upper_banded(A_csc: sparse.csc_matrix, bw: int) -> np.ndarray:
    """Convert symmetric SPD CSC matrix with half-bandwidth `bw` to upper banded `(bw + 1, n)`."""
    n = A_csc.shape[0]
    ab = np.zeros((bw + 1, n), dtype=np.float64)
    A_coo = A_csc.tocoo()
    mask = A_coo.row <= A_coo.col
    rows = A_coo.row[mask]
    cols = A_coo.col[mask]
    vals = A_coo.data[mask]
    offsets = cols - rows
    keep = offsets <= bw
    ab[bw - offsets[keep], cols[keep]] = vals[keep]
    return ab


def _takahashi_diag_upper(U_banded: np.ndarray, bw: int) -> np.ndarray:
    """Compute exact diagonal of `(U^T U)^{-1}` via Takahashi's banded recursion."""
    n = U_banded.shape[1]
    # Z_band[offset, i] stores (A^{-1})_{i, i + offset} for 0 <= offset <= bw
    Z_band = np.zeros((bw + 1, n), dtype=np.float64)

    for i in range(n - 1, -1, -1):
        u_ii = U_banded[bw, i]
        max_k = min(bw, n - 1 - i)
        # Off-diagonal entries j = i + offset for offset = max_k .. 1
        for offset in range(max_k, 0, -1):
            j = i + offset
            acc = 0.0
            for m_off in range(1, max_k + 1):
                m = i + m_off
                u_im = U_banded[bw - m_off, m]
                if m <= j:
                    z_mj = Z_band[j - m, m]
                else:
                    z_mj = Z_band[m - j, j]
                acc += u_im * z_mj
            Z_band[offset, i] = -acc / u_ii

        # Diagonal entry Z_{i, i}
        acc_diag = 0.0
        for m_off in range(1, max_k + 1):
            m = i + m_off
            u_im = U_banded[bw - m_off, m]
            acc_diag += u_im * Z_band[m_off, i]
        Z_band[0, i] = (1.0 / u_ii - acc_diag) / u_ii

    return Z_band[0]


def _whittaker_solve_1d(
    y_clean: np.ndarray,
    w: np.ndarray,
    P: sparse.csc_matrix,
    bw: int,
    lam: float,
    *,
    compute_hat_diag: bool = True,
) -> Tuple[np.ndarray, float, Optional[np.ndarray]]:
    """Solve `(diag(w) + lam * P) z = w * y` and return `(z, edf, diag_inv)`."""
    n = y_clean.size
    W_mat = sparse.diags(w, 0, shape=(n, n), format="csc")
    A = (W_mat + float(lam) * P).tocsc()
    ab = _csc_to_upper_banded(A, bw)
    try:
        U = cholesky_banded(ab, lower=False)
    except np.linalg.LinAlgError:
        # Tiny jitter for numerical stability on near-zero weights / extreme lam
        ab[bw, :] += 1e-12 * max(1.0, float(np.max(ab[bw, :])))
        U = cholesky_banded(ab, lower=False)

    rhs = w * y_clean
    z = cho_solve_banded((U, False), rhs)

    if not compute_hat_diag:
        return z, float(np.nan), None

    if n <= 2500:
        diag_inv = _takahashi_diag_upper(U, bw)
        hat_diag = w * diag_inv
        edf = float(np.clip(np.sum(hat_diag), 0.0, float(np.sum(w > 0))))
        return z, edf, diag_inv

    # Fast Hutchinson trace estimator for very large n
    rng = np.random.default_rng(0)
    n_probes = 32
    V = rng.choice([-1.0, 1.0], size=(n, n_probes))
    WV = w[:, None] * V
    sol = cho_solve_banded((U, False), WV)
    edf = float(np.clip(np.mean(np.sum(V * sol, axis=0)), 0.0, float(np.sum(w > 0))))
    return z, edf, None


class WhittakerSmoother(BaseSmoother):
    """Whittaker-Eilers penalized least squares smoother (uniform & non-uniform 1D).

    Minimizes `sum(w_i * (y_i - z_i)^2) + lam * ||D_order z||_2^2`,
    automatically handling `NaN` gaps (weight `0`) and automatic `lam` selection.

    Parameters
    ----------
    lam : float or {'gcv', 'vcurve', 'aicc'}, default='gcv'
        Smoothing penalty or automatic selection criterion.
    order : int, default=2
        Difference penalty order (`1`, `2`, or `3` typical).
    lam_grid : (float, float, int), default=(1e-2, 1e8, 41)
        Log-space search range `(min_lam, max_lam, num_points)` for auto-selection.
    """

    def __init__(
        self,
        lam: Union[float, Literal["gcv", "vcurve", "aicc"]] = "gcv",
        order: int = 2,
        lam_grid: Tuple[float, float, int] = (1e-2, 1e8, 41),
    ) -> None:
        self.lam = lam
        self.order = order
        self.lam_grid = lam_grid

    def _fit(self, x_or_y, y=None, *, weights=None) -> SmoothingResult:
        val = self._validate_1d(x_or_y, y, weights=weights, sort_x=True)
        x = val.x
        y_s = val.y
        valid = val.valid_mask
        w = np.where(valid, val.weights, 0.0)
        y_clean = np.where(valid, y_s, 0.0)
        n = x.size

        if n <= self.order:
            if val.inv_order is not None:
                x_out = x[val.inv_order]
                y_orig = y_s[val.inv_order]
            else:
                x_out = x
                y_orig = y_s
            z_out = y_orig.copy()
            self._raw_y_ = y_orig
            return SmoothingResult(
                y_smooth=z_out, x=x_out, residuals=np.zeros_like(z_out),
                edf=float(np.sum(valid)), sigma=0.0, params={"lam": 0.0, "order": self.order},
            )

        D = build_difference_matrix(n, order=self.order, x=x, normalize=True)
        P = (D.T @ D).tocsc()
        bw = self.order
        n_valid = int(np.sum(valid & (w > 0)))

        if isinstance(self.lam, str):
            crit = self.lam.lower()
            if crit not in ("gcv", "vcurve", "aicc"):
                raise ValueError(
                    f"Unknown `lam` criterion {self.lam!r}. Use a float or 'gcv', 'vcurve', 'aicc'."
                )
            lam_min, lam_max, n_grid = self.lam_grid
            lams = np.geomspace(float(lam_min), float(lam_max), int(n_grid))
            fids = np.empty(lams.size, dtype=np.float64)
            rghs = np.empty(lams.size, dtype=np.float64)
            scores = np.empty(lams.size, dtype=np.float64)

            for i, lam_i in enumerate(lams):
                z_i, edf_i, _ = _whittaker_solve_1d(y_clean, w, P, bw, float(lam_i), compute_hat_diag=(crit != "vcurve"))
                diff = y_clean[valid] - z_i[valid]
                fids[i] = float(np.sum(w[valid] * diff * diff))
                dz = D @ z_i
                rghs[i] = float(np.sum(dz * dz))
                if crit == "gcv":
                    scores[i] = gcv_score(y_clean[valid], z_i[valid], edf_i, weights=w[valid])
                elif crit == "aicc":
                    scores[i] = aicc_score(y_clean[valid], z_i[valid], edf_i, weights=w[valid])

            if crit == "vcurve":
                lam_opt, _ = vcurve_select(lams, fids, rghs)
            else:
                best_idx = int(np.argmin(scores))
                lo_l = np.log10(lams[max(0, best_idx - 1)])
                hi_l = np.log10(lams[min(lams.size - 1, best_idx + 1)])
                if hi_l > lo_l:
                    def _obj(log10_l: float) -> float:
                        z_t, edf_t, _ = _whittaker_solve_1d(
                            y_clean, w, P, bw, 10.0 ** log10_l, compute_hat_diag=True
                        )
                        if crit == "gcv":
                            return gcv_score(y_clean[valid], z_t[valid], edf_t, weights=w[valid])
                        return aicc_score(y_clean[valid], z_t[valid], edf_t, weights=w[valid])

                    opt = optimize.minimize_scalar(_obj, bounds=(lo_l, hi_l), method="bounded", options={"xatol": 1e-3, "maxiter": 15})
                    lam_opt = float(10.0 ** opt.x)
                else:
                    lam_opt = float(lams[best_idx])
        else:
            lam_opt = float(self.lam)
            if lam_opt < 0:
                raise ValueError("`lam` must be non-negative.")

        z_s, edf, diag_inv = _whittaker_solve_1d(y_clean, w, P, bw, lam_opt, compute_hat_diag=True)
        res_v = y_clean[valid] - z_s[valid]
        sigma = estimate_noise(y_s, x=x)
        if diag_inv is not None:
            # Posterior standard error: sigma * sqrt(diag_inv)
            dof_scale = max(float(n_valid) - edf, 1.0)
            s_res = float(np.sqrt(np.sum(w[valid] * res_v * res_v) / dof_scale))
            s_use = s_res if s_res > 0 else sigma
            std_err_s = s_use * np.sqrt(np.maximum(diag_inv, 0.0))
        else:
            std_err_s = None

        if val.inv_order is not None:
            x_out = x[val.inv_order]
            y_orig = y_s[val.inv_order]
            z_out = z_s[val.inv_order]
            std_err = std_err_s[val.inv_order] if std_err_s is not None else None
        else:
            x_out = x
            y_orig = y_s
            z_out = z_s
            std_err = std_err_s

        self._raw_y_ = y_orig
        return SmoothingResult(
            y_smooth=z_out,
            x=x_out,
            residuals=y_orig - z_out,
            std_err=std_err,
            edf=edf,
            sigma=sigma,
            params={"lam": lam_opt, "order": self.order},
        )


class AsymmetricWhittaker(BaseSmoother):
    """Asymmetric Whittaker smoother for baseline correction and quantile smoothing.

    Supports:
    - `'asls'`: Asymmetric Least Squares (Eilers & Boelens 2005)
    - `'airpls'`: Adaptive Iteratively Reweighted Penalized Least Squares (Zhang et al. 2010)
    - `'quantile'`: IRLS quantile smoothing for arbitrary quantile `p in (0, 1)`
    """

    def __init__(
        self,
        lam: float = 1e5,
        order: int = 2,
        p: float = 0.01,
        method: Literal["asls", "airpls", "quantile"] = "asls",
        max_iter: int = 50,
        tol: float = 1e-5,
    ) -> None:
        self.lam = lam
        self.order = order
        self.p = p
        self.method = method
        self.max_iter = max_iter
        self.tol = tol

    def _fit(self, x_or_y, y=None, *, weights=None) -> SmoothingResult:
        if not (0.0 < self.p < 1.0):
            raise ValueError(f"`p` must be in (0, 1), got {self.p}.")
        val = self._validate_1d(x_or_y, y, weights=weights, sort_x=True)
        x = val.x
        y_s = val.y
        valid = val.valid_mask
        base_w = np.where(valid, val.weights, 0.0)
        y_clean = np.where(valid, y_s, 0.0)
        n = x.size

        if n <= self.order:
            if val.inv_order is not None:
                x_out = x[val.inv_order]
                y_orig = y_s[val.inv_order]
            else:
                x_out = x
                y_orig = y_s
            z_out = y_orig.copy()
            self._raw_y_ = y_orig
            return SmoothingResult(
                y_smooth=z_out, x=x_out, residuals=np.zeros_like(z_out),
                edf=float(np.sum(valid)),
                params={"lam": self.lam, "order": self.order, "p": self.p, "method": self.method},
                metadata={"n_iter": 0},
            )

        D = build_difference_matrix(n, order=self.order, x=x, normalize=True)
        P = (D.T @ D).tocsc()
        bw = self.order

        m = self.method.lower()
        if m not in ("asls", "airpls", "quantile"):
            raise ValueError(f"Unknown method {self.method!r}. Use 'asls', 'airpls', or 'quantile'.")

        w = base_w.copy()
        z_s = y_clean.copy()
        y_scale = max(float(np.std(y_s[valid])), 1e-12)
        eps = 1e-6 * y_scale
        n_iter = 0

        for it in range(1, self.max_iter + 1):
            n_iter = it
            z_new, edf, _ = _whittaker_solve_1d(y_clean, w, P, bw, float(self.lam), compute_hat_diag=(it == self.max_iter))
            d = y_clean - z_new
            if m == "asls":
                w_asym = np.where(d > 0, self.p, 1.0 - self.p)
            elif m == "quantile":
                w_asym = np.where(d > 0, self.p, 1.0 - self.p) / np.maximum(np.abs(d), eps)
            else:  # 'airpls'
                neg = d < 0
                dssn = float(np.sum(np.abs(d[valid & neg])))
                y_l1 = max(float(np.sum(np.abs(y_clean[valid]))), 1e-12)
                if dssn < 0.001 * y_l1:
                    z_s = z_new
                    break
                w_asym = np.zeros(n, dtype=np.float64)
                w_asym[valid & neg] = np.exp(np.clip(it * np.abs(d[valid & neg]) / dssn, -50.0, 50.0))

            w_next = base_w * w_asym
            rel_diff = float(np.max(np.abs(z_new[valid] - z_s[valid]))) / y_scale
            z_s = z_new
            w = w_next
            if it > 1 and rel_diff < self.tol:
                break

        z_s, edf, _ = _whittaker_solve_1d(y_clean, w, P, bw, float(self.lam), compute_hat_diag=True)
        if val.inv_order is not None:
            x_out = x[val.inv_order]
            y_orig = y_s[val.inv_order]
            z_out = z_s[val.inv_order]
        else:
            x_out = x
            y_orig = y_s
            z_out = z_s

        self._raw_y_ = y_orig
        return SmoothingResult(
            y_smooth=z_out,
            x=x_out,
            residuals=y_orig - z_out,
            edf=edf,
            params={"lam": self.lam, "order": self.order, "p": self.p, "method": self.method},
            metadata={"n_iter": n_iter},
        )


class WhittakerSmoother2D(BaseSmoother):
    """2D Whittaker-Eilers penalized smoother with Kronecker sparse solve and NaN inpainting."""

    def __init__(
        self,
        lam: Union[float, Tuple[float, float]] = 10.0,
        order: Union[int, Tuple[int, int]] = 2,
    ) -> None:
        self.lam = lam
        self.order = order

    def fit(self, z, *, x=None, y=None, weights=None):
        """Fit 2D Whittaker smoother on 2D array `z`."""
        result = self._fit(z, x=x, y=y, weights=weights)
        self.result_ = result
        self.x_ = result.x
        self.y_smooth_ = result.y_smooth
        self.y_ = self._raw_y_
        return self

    def smooth(self, z, *, x=None, y=None, weights=None) -> np.ndarray:
        """Fit and return smoothed 2D array."""
        self.fit(z, x=x, y=y, weights=weights)
        return self.y_smooth_.copy()

    def _fit(self, z, *, x=None, y=None, weights=None) -> SmoothingResult:
        z_arr, x_arr, y_arr, w_arr, valid = validate_2d_grid(z, x=x, y=y, weights=weights)
        self._raw_y_ = z_arr.copy()
        ny, nx = z_arr.shape

        if isinstance(self.lam, (int, float, np.floating)):
            lam_y = lam_x = float(self.lam)
        else:
            lam_y, lam_x = float(self.lam[0]), float(self.lam[1])

        if isinstance(self.order, (int, np.integer)):
            ord_y = ord_x = int(self.order)
        else:
            ord_y, ord_x = int(self.order[0]), int(self.order[1])

        Dy = build_difference_matrix(ny, order=ord_y, x=y_arr, normalize=True)
        Dx = build_difference_matrix(nx, order=ord_x, x=x_arr, normalize=True)
        Py = (Dy.T @ Dy).tocsc()
        Px = (Dx.T @ Dx).tocsc()

        # Row-major flattening: index (r, c) -> r * nx + c
        # Penalty along y (rows): Py kron I_nx; Penalty along x (cols): I_ny kron Px
        P_2d = lam_y * sparse.kron(Py, sparse.eye(nx, format="csc"), format="csc") + lam_x * sparse.kron(
            sparse.eye(ny, format="csc"), Px, format="csc"
        )
        w_vec = np.where(valid, w_arr, 0.0).ravel()
        z_clean = np.where(valid, z_arr, 0.0).ravel()
        A = (sparse.diags(w_vec, 0, format="csc") + P_2d).tocsc()
        sol = spsolve(A, w_vec * z_clean).reshape(ny, nx)

        return SmoothingResult(
            y_smooth=sol,
            x=x_arr,
            residuals=z_arr - sol,
            params={"lam": (lam_y, lam_x), "order": (ord_y, ord_x)},
            metadata={"y_axis": y_arr},
        )


def whittaker_smooth(
    x_or_y,
    y=None,
    *,
    lam: Union[float, Literal["gcv", "vcurve", "aicc"]] = "gcv",
    order: int = 2,
    lam_grid: Tuple[float, float, int] = (1e-2, 1e8, 41),
    weights=None,
    return_result: bool = False,
) -> Union[np.ndarray, SmoothingResult]:
    """Apply 1D Whittaker-Eilers penalized smoothing."""
    est = WhittakerSmoother(lam=lam, order=order, lam_grid=lam_grid).fit(x_or_y, y, weights=weights)
    return est.result_ if return_result else est.y_smooth_


def asymmetric_whittaker(
    x_or_y,
    y=None,
    *,
    lam: float = 1e5,
    order: int = 2,
    p: float = 0.01,
    method: Literal["asls", "airpls", "quantile"] = "asls",
    max_iter: int = 50,
    tol: float = 1e-5,
    weights=None,
    return_result: bool = False,
) -> Union[np.ndarray, SmoothingResult]:
    """Apply Asymmetric Whittaker smoothing (AsLS, airPLS, or quantile smoothing)."""
    est = AsymmetricWhittaker(
        lam=lam, order=order, p=p, method=method, max_iter=max_iter, tol=tol
    ).fit(x_or_y, y, weights=weights)
    return est.result_ if return_result else est.y_smooth_


def whittaker_2d(
    z,
    *,
    x=None,
    y=None,
    lam: Union[float, Tuple[float, float]] = 10.0,
    order: Union[int, Tuple[int, int]] = 2,
    weights=None,
    return_result: bool = False,
) -> Union[np.ndarray, SmoothingResult]:
    """Apply 2D Whittaker-Eilers surface smoothing."""
    est = WhittakerSmoother2D(lam=lam, order=order).fit(z, x=x, y=y, weights=weights)
    return est.result_ if return_result else est.y_smooth_
