"""Barycentric rational interpolators: Floater-Hormann and AAA (Nakatsukasa-Sete-Trefethen)."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
from scipy import linalg

from .._validation import validate_1d_xy
from ..base import BaseInterpolator


def _barycentric_eval(
    z_nodes: np.ndarray,
    f_nodes: np.ndarray,
    weights: np.ndarray,
    x_new,
    *,
    extrapolate: bool = True,
    x_bounds: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    xq = np.asarray(x_new, dtype=np.float64)
    scalar = xq.ndim == 0
    pts = np.atleast_1d(xq).ravel()
    m = pts.size

    if z_nodes.size == 1:
        out = np.full(m, f_nodes[0], dtype=np.float64)
    else:
        diff = pts[:, None] - z_nodes[None, :]
        exact = diff == 0.0
        has_exact = np.any(exact, axis=1)

        with np.errstate(divide="ignore", invalid="ignore"):
            inv_diff = np.where(exact, 0.0, 1.0 / diff)
        num = inv_diff @ (weights * f_nodes)
        den = inv_diff @ weights
        out = np.empty(m, dtype=np.float64)
        out[~has_exact] = num[~has_exact] / den[~has_exact]
        if np.any(has_exact):
            exact_cols = np.argmax(exact[has_exact], axis=1)
            out[has_exact] = f_nodes[exact_cols]

    if not extrapolate and x_bounds is not None:
        out[(pts < x_bounds[0]) | (pts > x_bounds[1])] = np.nan

    return out[0] if scalar else out.reshape(xq.shape)


def _barycentric_deriv(
    z_nodes: np.ndarray,
    f_nodes: np.ndarray,
    weights: np.ndarray,
    x_new,
    order: int = 1,
) -> np.ndarray:
    """Analytical 1st and 2nd derivatives of a barycentric rational interpolant."""
    if order not in (1, 2):
        raise NotImplementedError("Analytical barycentric derivative supports `order` 1 or 2.")

    xq = np.asarray(x_new, dtype=np.float64)
    scalar = xq.ndim == 0
    pts = np.atleast_1d(xq).ravel()
    m = pts.size

    if z_nodes.size <= 1:
        out = np.zeros(m, dtype=np.float64)
        return out[0] if scalar else out.reshape(xq.shape)

    r_vals = np.atleast_1d(_barycentric_eval(z_nodes, f_nodes, weights, pts, extrapolate=True))
    out = np.empty(m, dtype=np.float64)

    for i, x0 in enumerate(pts):
        diff = x0 - z_nodes
        tol_node = 1e-11 * max(1.0, abs(float(x0)))
        exact_idx = np.flatnonzero(np.abs(diff) <= tol_node)
        if exact_idx.size > 0:
            j = int(exact_idx[0])
            mask = np.ones(z_nodes.size, dtype=bool)
            mask[j] = False
            dx_jk = z_nodes[j] - z_nodes[mask]
            r1 = -float(np.sum(weights[mask] * (f_nodes[j] - f_nodes[mask]) / dx_jk) / weights[j])
            if order == 1:
                out[i] = r1
            else:
                r2 = 2.0 * float(
                    np.sum(weights[mask] * ((f_nodes[j] - f_nodes[mask]) / (dx_jk * dx_jk) - r1 / dx_jk))
                    / weights[j]
                )
                out[i] = r2
        else:
            inv_d = 1.0 / diff
            inv_d2 = inv_d * inv_d
            den = float(np.sum(weights * inv_d))
            r1 = float(np.sum(weights * (r_vals[i] - f_nodes) * inv_d2) / den)
            if order == 1:
                out[i] = r1
            else:
                r2 = 2.0 * float(
                    np.sum(weights * inv_d2 * ((f_nodes - r_vals[i]) * inv_d + r1)) / den
                )
                out[i] = r2

    return out[0] if scalar else out.reshape(xq.shape)


class FloaterHormannInterpolator(BaseInterpolator):
    """Floater-Hormann (2007) pole-free barycentric rational interpolator.

    Blending degree `order=d` achieves $O(h^{d+1})$ convergence with no poles
    on arbitrary node distributions (immune to the Runge phenomenon).

    Parameters
    ----------
    order : int, default=3
        Blending polynomial degree `d >= 0` (clamped to `n - 1`).
    extrapolate : bool, default=True
        Whether to extrapolate outside `[min(x), max(x)]` or return NaN.
    """

    def __init__(self, order: int = 3, extrapolate: bool = True) -> None:
        self.order = order
        self.extrapolate = extrapolate

    def _fit(self, x, y, **kwargs) -> None:
        if self.order < 0:
            raise ValueError("`order` must be >= 0.")
        val = validate_1d_xy(x, y, allow_nan=False, require_strictly_increasing=True, sort_x=True, min_points=1)
        xv = val.x
        yv = val.y
        n = xv.size
        d = min(int(self.order), n - 1)

        weights = np.zeros(n, dtype=np.float64)
        for k in range(n):
            i_min = max(0, k - d)
            i_max = min(k, n - 1 - d)
            acc = 0.0
            for i in range(i_min, i_max + 1):
                prod = 1.0
                for j in range(i, i + d + 1):
                    if j != k:
                        prod /= abs(xv[k] - xv[j])
                acc += prod
            weights[k] = ((-1.0) ** (k - d)) * acc

        self.x_ = xv
        self.y_ = yv
        self.weights_ = weights
        self.effective_order_ = d
        self._is_fitted = True

    def _predict(self, x_new) -> np.ndarray:
        return _barycentric_eval(
            self.x_, self.y_, self.weights_, x_new,
            extrapolate=self.extrapolate, x_bounds=(float(self.x_[0]), float(self.x_[-1]))
        )

    def _derivative(self, x_new, order: int = 1) -> np.ndarray:
        if order in (1, 2):
            return _barycentric_deriv(self.x_, self.y_, self.weights_, x_new, order=order)
        return super()._derivative(x_new, order=order)


class AAAInterpolator(BaseInterpolator):
    """AAA (Adaptive Antoulas-Anderson) rational approximation (Nakatsukasa et al. 2018).

    Greedily selects barycentric support points and solves SVD on the Loewner matrix,
    with optional Froissart doublet cleanup and exact pole/residue/zero extraction.

    Parameters
    ----------
    tol : float, default=1e-13
        Relative approximation tolerance.
    max_terms : int, default=100
        Maximum number of barycentric support points.
    cleanup : bool, default=True
        If True, removes spurious Froissart doublets (poles with residue `< cleanup_tol`).
    cleanup_tol : float, default=1e-13
        Residue threshold for Froissart doublet removal.
    """

    def __init__(
        self,
        tol: float = 1e-13,
        max_terms: int = 100,
        cleanup: bool = True,
        cleanup_tol: float = 1e-13,
    ) -> None:
        self.tol = tol
        self.max_terms = max_terms
        self.cleanup = cleanup
        self.cleanup_tol = cleanup_tol

    def _fit(self, x, y, **kwargs) -> None:
        if self.max_terms < 1:
            raise ValueError("`max_terms` must be >= 1.")
        if self.tol < 0:
            raise ValueError("`tol` must be >= 0.")
        val = validate_1d_xy(x, y, allow_nan=False, require_strictly_increasing=False, sort_x=True, min_points=1)
        Z = val.x
        F = val.y
        n = Z.size

        # Deduplicate identical x values keeping first
        _, uniq_idx = np.unique(Z, return_index=True)
        Z = Z[uniq_idx]
        F = F[uniq_idx]
        n = Z.size

        f_scale = max(float(np.max(np.abs(F))), 1.0)
        if np.allclose(F, F[0], rtol=0.0, atol=self.tol * f_scale):
            self.support_points_ = Z[:1].copy()
            self.support_values_ = F[:1].copy()
            self.weights_ = np.array([1.0], dtype=np.float64)
            self._x_bounds_ = (float(Z[0]), float(Z[-1]))
            self._is_fitted = True
            return

        M_max = min(int(self.max_terms), n)
        J = np.ones(n, dtype=bool)
        z_supp = []
        f_supp = []
        R = np.full(n, float(np.mean(F)), dtype=np.float64)
        w = np.array([1.0], dtype=np.float64)

        for _ in range(M_max):
            # Greedy selection of point with largest residual
            j = int(np.argmax(np.abs(F - R)))
            if not J[j]:
                break
            J[j] = False
            z_supp.append(float(Z[j]))
            f_supp.append(float(F[j]))

            rem_idx = np.flatnonzero(J)
            if rem_idx.size == 0:
                # All nodes are support points: use pole-free alternating weights (exact linear for m=2)
                m_s = len(z_supp)
                if m_s == 2:
                    w = np.array([1.0, -1.0], dtype=np.float64) / np.sqrt(2.0)
                elif m_s > 2:
                    fh = FloaterHormannInterpolator(order=min(3, m_s - 1)).fit(
                        np.array(z_supp, dtype=np.float64), np.array(f_supp, dtype=np.float64)
                    )
                    z_supp = fh.x_.tolist()
                    f_supp = fh.y_.tolist()
                    w = fh.weights_ / max(float(np.linalg.norm(fh.weights_)), 1e-12)
                break

            z_s_arr = np.array(z_supp, dtype=np.float64)
            f_s_arr = np.array(f_supp, dtype=np.float64)
            Z_rem = Z[rem_idx]
            F_rem = F[rem_idx]

            C = 1.0 / (Z_rem[:, None] - z_s_arr[None, :])
            A = F_rem[:, None] * C - C * f_s_arr[None, :]

            _, _, Vt = np.linalg.svd(A, full_matrices=False)
            w = Vt[-1, :]

            N_rem = C @ (w * f_s_arr)
            D_rem = C @ w
            R = F.copy()
            with np.errstate(divide="ignore", invalid="ignore"):
                R[rem_idx] = N_rem / D_rem

            err = float(np.max(np.abs(F_rem - R[rem_idx])))
            if err <= self.tol * f_scale:
                break

        z_s_arr = np.array(z_supp, dtype=np.float64)
        f_s_arr = np.array(f_supp, dtype=np.float64)

        if self.cleanup and z_s_arr.size >= 2:
            z_s_arr, f_s_arr, w = self._cleanup_doublets(Z, F, z_s_arr, f_s_arr, w, f_scale)

        self.support_points_ = z_s_arr
        self.support_values_ = f_s_arr
        self.weights_ = w
        self._x_bounds_ = (float(Z[0]), float(Z[-1]))
        self._is_fitted = True

    def _compute_poles_residues(
        self, z_s: np.ndarray, f_s: np.ndarray, w: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        m = z_s.size
        if m <= 1:
            return np.array([], dtype=np.complex128), np.array([], dtype=np.complex128)
        B = np.eye(m + 1, dtype=np.float64)
        B[0, 0] = 0.0
        E = np.zeros((m + 1, m + 1), dtype=np.float64)
        E[0, 1:] = w
        E[1:, 0] = 1.0
        E[1:, 1:] = np.diag(z_s)
        eigvals = linalg.eigvals(E, B)
        poles = eigvals[np.isfinite(eigvals)]

        residues = np.empty(poles.size, dtype=np.complex128)
        for idx, p in enumerate(poles):
            diff = p - z_s
            if np.any(np.abs(diff) < 1e-14):
                residues[idx] = 0.0
            else:
                inv_d = 1.0 / diff
                num = np.sum(w * f_s * inv_d)
                d_prime = -np.sum(w * inv_d * inv_d)
                residues[idx] = num / d_prime if abs(d_prime) > 1e-300 else 0.0
        return poles, residues

    def _cleanup_doublets(
        self,
        Z: np.ndarray,
        F: np.ndarray,
        z_s: np.ndarray,
        f_s: np.ndarray,
        w: np.ndarray,
        f_scale: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        for _ in range(5):
            poles, residues = self._compute_poles_residues(z_s, f_s, w)
            bad = np.abs(residues) < self.cleanup_tol * f_scale
            if not np.any(bad) or z_s.size <= 2:
                break
            bad_poles = poles[bad]
            remove_idx = set()
            for bp in bad_poles:
                nearest = int(np.argmin(np.abs(z_s - bp)))
                remove_idx.add(nearest)
            keep_mask = np.ones(z_s.size, dtype=bool)
            for idx in remove_idx:
                keep_mask[idx] = False
            if int(np.sum(keep_mask)) < 1:
                break
            z_s = z_s[keep_mask]
            f_s = f_s[keep_mask]

            # Refit Loewner weights on remaining points
            is_supp = np.isin(Z, z_s)
            rem = ~is_supp
            if not np.any(rem):
                break
            C = 1.0 / (Z[rem][:, None] - z_s[None, :])
            A = F[rem][:, None] * C - C * f_s[None, :]
            _, _, Vt = np.linalg.svd(A, full_matrices=False)
            w = Vt[-1, :]
        return z_s, f_s, w

    def poles(self) -> np.ndarray:
        """Return complex poles of the fitted AAA rational approximant."""
        self._check_is_fitted()
        p, _ = self._compute_poles_residues(self.support_points_, self.support_values_, self.weights_)
        return p

    def residues(self) -> np.ndarray:
        """Return complex residues corresponding to `.poles()`."""
        self._check_is_fitted()
        _, r = self._compute_poles_residues(self.support_points_, self.support_values_, self.weights_)
        return r

    def zeros(self) -> np.ndarray:
        """Return complex zeros of the fitted AAA rational approximant."""
        self._check_is_fitted()
        m = self.support_points_.size
        if m <= 1:
            return np.array([], dtype=np.complex128)
        B = np.eye(m + 1, dtype=np.float64)
        B[0, 0] = 0.0
        E = np.zeros((m + 1, m + 1), dtype=np.float64)
        E[0, 1:] = self.weights_ * self.support_values_
        E[1:, 0] = 1.0
        E[1:, 1:] = np.diag(self.support_points_)
        eigvals = linalg.eigvals(E, B)
        return eigvals[np.isfinite(eigvals)]

    def _predict(self, x_new) -> np.ndarray:
        return _barycentric_eval(
            self.support_points_, self.support_values_, self.weights_, x_new, extrapolate=True
        )

    def _derivative(self, x_new, order: int = 1) -> np.ndarray:
        if order in (1, 2):
            return _barycentric_deriv(self.support_points_, self.support_values_, self.weights_, x_new, order=order)
        return super()._derivative(x_new, order=order)


def floater_hormann_interp(
    x,
    y,
    x_new,
    *,
    order: int = 3,
    extrapolate: bool = True,
) -> np.ndarray:
    """Evaluate Floater-Hormann pole-free barycentric rational interpolation."""
    return FloaterHormannInterpolator(order=order, extrapolate=extrapolate).fit(x, y).predict(x_new)


def aaa_interp(
    x,
    y,
    x_new,
    *,
    tol: float = 1e-13,
    max_terms: int = 100,
    cleanup: bool = True,
    cleanup_tol: float = 1e-13,
) -> np.ndarray:
    """Evaluate AAA rational interpolation/approximation at `x_new`."""
    return AAAInterpolator(
        tol=tol, max_terms=max_terms, cleanup=cleanup, cleanup_tol=cleanup_tol
    ).fit(x, y).predict(x_new)
