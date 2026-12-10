"""2D Savitzky-Golay smoothing and partial differentiation (standard and adaptive)."""

from __future__ import annotations

import math
from typing import Literal, Optional, Tuple, Union

import numpy as np
from scipy.ndimage import convolve

from .._validation import check_uniform_spacing, validate_2d_grid
from ..base import BaseSmoother, SmoothingResult


def _bivariate_monomials(polyorder: int):
    """Return list of `(jy, ix)` exponent pairs with `jy + ix <= polyorder`."""
    pairs = []
    for total in range(polyorder + 1):
        for jy in range(total + 1):
            ix = total - jy
            pairs.append((jy, ix))
    return pairs


def _solve_2d_local_poly(
    dy_loc: np.ndarray,
    dx_loc: np.ndarray,
    z_loc: np.ndarray,
    w_loc: np.ndarray,
    polyorder: int,
    deriv: Tuple[int, int],
) -> Tuple[float, float]:
    """Fit 2D bivariate polynomial around `(0, 0)` and return `(value, var_factor)`."""
    der_y, der_x = deriv
    m = z_loc.size
    if m == 0:
        return float(np.nan), float(np.nan)

    p_eff = polyorder
    while p_eff >= 0 and (p_eff + 1) * (p_eff + 2) // 2 > m:
        p_eff -= 1
    if der_y + der_x > p_eff:
        return 0.0, 0.0

    hy = max(float(np.max(np.abs(dy_loc))), 1e-12)
    hx = max(float(np.max(np.abs(dx_loc))), 1e-12)
    uy = dy_loc / hy
    ux = dx_loc / hx

    pairs = _bivariate_monomials(p_eff)
    target_idx = pairs.index((der_y, der_x))
    V = np.column_stack([(uy ** jy) * (ux ** ix) for jy, ix in pairs])
    sqrt_w = np.sqrt(np.maximum(w_loc, 0.0))
    A = V * sqrt_w[:, None]

    pinv_A = np.linalg.pinv(A, rcond=1e-12)
    scale = (math.factorial(der_y) / (hy ** der_y)) * (math.factorial(der_x) / (hx ** der_x))
    c = pinv_A[target_idx] * sqrt_w * scale
    return float(c @ z_loc), float(np.sum(c * c))


def _savgol_2d_kernel(
    wy: int,
    wx: int,
    polyorder: int,
    deriv: Tuple[int, int],
    dy_step: float,
    dx_step: float,
    support: str,
) -> np.ndarray:
    """Compute centered 2D Savitzky-Golay FIR kernel."""
    hy = wy // 2
    hx = wx // 2
    yy, xx = np.mgrid[-hy : hy + 1, -hx : hx + 1]
    if support == "circle":
        ry = max(hy, 1)
        rx = max(hx, 1)
        mask = ((yy / ry) ** 2 + (xx / rx) ** 2) <= 1.0 + 1e-12
    else:
        mask = np.ones((wy, wx), dtype=bool)

    dy_loc = yy[mask].astype(np.float64) * dy_step
    dx_loc = xx[mask].astype(np.float64) * dx_step
    scale_y = max(float(np.max(np.abs(dy_loc))), 1e-12)
    scale_x = max(float(np.max(np.abs(dx_loc))), 1e-12)
    uy = dy_loc / scale_y
    ux = dx_loc / scale_x

    pairs = _bivariate_monomials(polyorder)
    der_y, der_x = deriv
    if der_y + der_x > polyorder:
        return np.zeros((wy, wx), dtype=np.float64)
    target_idx = pairs.index((der_y, der_x))
    V = np.column_stack([(uy ** jy) * (ux ** ix) for jy, ix in pairs])
    c_flat = np.linalg.pinv(V, rcond=1e-12)[target_idx]
    c_flat *= (math.factorial(der_y) / (scale_y ** der_y)) * (math.factorial(der_x) / (scale_x ** der_x))

    kern = np.zeros((wy, wx), dtype=np.float64)
    kern[mask] = c_flat
    return kern


def _estimate_2d_noise(z: np.ndarray) -> float:
    """Estimate white noise std on a 2D array using 2D Laplacian MAD."""
    if z.shape[0] < 3 or z.shape[1] < 3:
        return 0.0
    lap = (
        z[:-2, 1:-1]
        + z[2:, 1:-1]
        + z[1:-1, :-2]
        + z[1:-1, 2:]
        - 4.0 * z[1:-1, 1:-1]
    )
    valid = lap[np.isfinite(lap)]
    if valid.size == 0:
        return 0.0
    med = float(np.median(valid))
    mad = float(np.median(np.abs(valid - med)))
    # Var(Laplacian) = 20 * sigma^2
    return float(mad / (0.6744897501960817 * np.sqrt(20.0)))


def _apply_2d_single(
    z: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    valid: np.ndarray,
    wy: int,
    wx: int,
    polyorder: int,
    deriv: Tuple[int, int],
    support: str,
    mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    ny, nx = z.shape
    hy, hx = wy // 2, wx // 2
    uni_x, dx_step = check_uniform_spacing(x)
    uni_y, dy_step = check_uniform_spacing(y)
    has_custom_w = not np.allclose(weights, 1.0)
    all_valid = bool(np.all(valid))

    if uni_x and uni_y and all_valid and not has_custom_w and wy <= ny and wx <= nx:
        kern = _savgol_2d_kernel(wy, wx, polyorder, deriv, dy_step, dx_step, support)
        vf_center = float(np.sum(kern * kern))
        if mode == "interp":
            out = convolve(z, kern[::-1, ::-1], mode="nearest")
            vf = np.full((ny, nx), vf_center, dtype=np.float64)
            # Exact local polynomial at boundary strips
            ry_grid = np.arange(ny)
            rx_grid = np.arange(nx)
            border_y = np.concatenate([ry_grid[:hy], ry_grid[max(hy, ny - hy):]])
            border_x = np.concatenate([rx_grid[:hx], rx_grid[max(hx, nx - hx):]])
            # Update rows in border_y across all cols, and cols in border_x across interior rows
            coords = set()
            for r in border_y:
                for c in range(nx):
                    coords.add((int(r), int(c)))
            for r in range(hy, max(hy, ny - hy)):
                for c in border_x:
                    coords.add((int(r), int(c)))
            for r, c in coords:
                r0 = max(0, min(ny - wy, r - hy))
                c0 = max(0, min(nx - wx, c - hx))
                r1, c1 = r0 + wy, c0 + wx
                yy, xx = np.mgrid[r0:r1, c0:c1]
                if support == "circle":
                    mask = (((yy - r) / max(hy, 1)) ** 2 + ((xx - c) / max(hx, 1)) ** 2) <= 1.0 + 1e-12
                    if int(np.sum(mask)) < (polyorder + 1) * (polyorder + 2) // 2:
                        mask = np.ones((wy, wx), dtype=bool)
                else:
                    mask = np.ones((wy, wx), dtype=bool)
                dy_loc = (y[yy[mask]] - y[r]).astype(np.float64)
                dx_loc = (x[xx[mask]] - x[c]).astype(np.float64)
                val, v_f = _solve_2d_local_poly(
                    dy_loc, dx_loc, z[yy[mask], xx[mask]], np.ones(dy_loc.size), polyorder, deriv
                )
                out[r, c] = val
                vf[r, c] = v_f
            return out, vf

        nd_mode = {"nearest": "nearest", "reflect": "reflect", "mirror": "mirror"}.get(mode)
        if nd_mode is None:
            raise ValueError(f"Unknown 2D mode {mode!r}. Choose from 'interp', 'nearest', 'reflect', 'mirror'.")
        out = convolve(z, kern[::-1, ::-1], mode=nd_mode)
        vf = np.full((ny, nx), vf_center, dtype=np.float64)
        return out, vf

    # General 2D path (NaNs, custom weights, non-uniform grid, or small array)
    out = np.empty((ny, nx), dtype=np.float64)
    vf = np.empty((ny, nx), dtype=np.float64)
    min_terms = (polyorder + 1) * (polyorder + 2) // 2

    for r in range(ny):
        for c in range(nx):
            r0 = max(0, min(max(0, ny - wy), r - hy))
            r1 = min(ny, r0 + wy)
            c0 = max(0, min(max(0, nx - wx), c - hx))
            c1 = min(nx, c0 + wx)

            yy, xx = np.mgrid[r0:r1, c0:c1]
            sub_valid = valid[r0:r1, c0:c1] & (weights[r0:r1, c0:c1] > 0)
            if support == "circle":
                circ = (((yy - r) / max(hy, 1)) ** 2 + ((xx - c) / max(hx, 1)) ** 2) <= 1.0 + 1e-12
                m_mask = sub_valid & circ
                if int(np.sum(m_mask)) < min_terms:
                    m_mask = sub_valid
            else:
                m_mask = sub_valid

            # Expand window once if too few valid points (e.g. inside NaN hole)
            if int(np.sum(m_mask)) < min_terms:
                er0 = max(0, r - wy)
                er1 = min(ny, r + wy + 1)
                ec0 = max(0, c - wx)
                ec1 = min(nx, c + wx + 1)
                yy, xx = np.mgrid[er0:er1, ec0:ec1]
                m_mask = valid[er0:er1, ec0:ec1] & (weights[er0:er1, ec0:ec1] > 0)

            dy_loc = (y[yy[m_mask]] - y[r]).astype(np.float64)
            dx_loc = (x[xx[m_mask]] - x[c]).astype(np.float64)
            z_loc = z[yy[m_mask], xx[m_mask]]
            w_loc = weights[yy[m_mask], xx[m_mask]]
            val, v_f = _solve_2d_local_poly(dy_loc, dx_loc, z_loc, w_loc, polyorder, deriv)
            out[r, c] = val
            vf[r, c] = v_f

    return out, vf


class SavitzkyGolay2D(BaseSmoother):
    """2D Savitzky-Golay surface smoother and partial-derivative estimator.

    Parameters
    ----------
    window_size : int or (int, int), default=7
        Odd window size `(wy, wx)`.
    polyorder : int, default=3
        Total bivariate polynomial degree (`i + j <= polyorder`).
    deriv : (int, int), default=(0, 0)
        Partial derivative orders `(deriv_y, deriv_x)`.
    support : {'rectangle', 'circle'}, default='rectangle'
        Shape of the local neighborhood.
    mode : {'interp', 'nearest', 'reflect', 'mirror'}, default='interp'
        Boundary handling mode.
    adaptive : bool, default=False
        If True, uses 2D ICI pointwise window adaptation between `min_window` and `max_window`.
    min_window : int, default=5
        Minimum odd square window size when `adaptive=True`.
    max_window : int, default=15
        Maximum odd square window size when `adaptive=True`.
    gamma : float, default=2.5
        ICI confidence multiplier when `adaptive=True`.
    """

    def __init__(
        self,
        window_size: Union[int, Tuple[int, int]] = 7,
        polyorder: int = 3,
        deriv: Tuple[int, int] = (0, 0),
        support: Literal["rectangle", "circle"] = "rectangle",
        mode: str = "interp",
        adaptive: bool = False,
        min_window: int = 5,
        max_window: int = 15,
        gamma: float = 2.5,
    ) -> None:
        self.window_size = window_size
        self.polyorder = polyorder
        self.deriv = deriv
        self.support = support
        self.mode = mode
        self.adaptive = adaptive
        self.min_window = min_window
        self.max_window = max_window
        self.gamma = gamma

    def fit(self, z, *, x=None, y=None, weights=None):
        """Fit 2D Savitzky-Golay filter on 2D array `z`."""
        result = self._fit(z, x=x, y=y, weights=weights)
        self.result_ = result
        self.x_ = result.x
        self.y_smooth_ = result.y_smooth
        self.y_ = self._raw_y_
        return self

    def smooth(self, z, *, x=None, y=None, weights=None) -> np.ndarray:
        """Fit and return smoothed 2D surface."""
        self.fit(z, x=x, y=y, weights=weights)
        return self.y_smooth_.copy()

    def _fit(self, z, *, x=None, y=None, weights=None) -> SmoothingResult:
        if self.polyorder < 0:
            raise ValueError(f"`polyorder` must be >= 0, got {self.polyorder}.")
        if len(self.deriv) != 2 or self.deriv[0] < 0 or self.deriv[1] < 0:
            raise ValueError(f"`deriv` must be a pair of non-negative ints, got {self.deriv!r}.")

        z_arr, x_arr, y_arr, w_arr, valid = validate_2d_grid(z, x=x, y=y, weights=weights)
        self._raw_y_ = z_arr.copy()
        sigma = _estimate_2d_noise(z_arr)

        if not self.adaptive:
            if isinstance(self.window_size, int):
                wy = wx = self.window_size
            else:
                wy, wx = int(self.window_size[0]), int(self.window_size[1])
            if wy % 2 == 0 or wx % 2 == 0 or wy < 1 or wx < 1:
                raise ValueError(f"`window_size` must be positive odd ints, got {self.window_size!r}.")
            out, vf = _apply_2d_single(
                z_arr, x_arr, y_arr, w_arr, valid, wy, wx,
                self.polyorder, self.deriv, self.support, self.mode
            )
            w_map = np.full(z_arr.shape, wy, dtype=np.int64)
        else:
            min_dim = min(z_arr.shape[0], z_arr.shape[1])
            max_dim_odd = min_dim if min_dim % 2 == 1 else max(1, min_dim - 1)
            min_w = max(self.min_window if self.min_window % 2 == 1 else self.min_window + 1, self.polyorder + 2)
            if min_w % 2 == 0:
                min_w += 1
            min_w = min(min_w, max_dim_odd)
            max_w = max(min_w, self.max_window if self.max_window % 2 == 1 else self.max_window - 1)
            max_w = max(min_w, min(max_w, max_dim_odd))
            cand_ws = list(range(min_w, max_w + 1, 2)) or [min_w]

            outs, vfs = [], []
            for w in cand_ws:
                o, v = _apply_2d_single(
                    z_arr, x_arr, y_arr, w_arr, valid, w, w,
                    self.polyorder, self.deriv, self.support, self.mode
                )
                outs.append(o)
                vfs.append(v)

            if sigma <= 1e-14 or len(cand_ws) == 1:
                out, vf = outs[0], vfs[0]
                w_map = np.full(z_arr.shape, cand_ws[0], dtype=np.int64)
            else:
                se0 = sigma * np.sqrt(np.maximum(vfs[0], 0.0))
                L = outs[0] - self.gamma * se0
                U = outs[0] + self.gamma * se0
                k_star = np.zeros(z_arr.shape, dtype=np.int64)
                active = np.ones(z_arr.shape, dtype=bool)
                for k in range(1, len(cand_ws)):
                    sek = sigma * np.sqrt(np.maximum(vfs[k], 0.0))
                    L_n = np.maximum(L, outs[k] - self.gamma * sek)
                    U_n = np.minimum(U, outs[k] + self.gamma * sek)
                    keep = active & (L_n <= U_n)
                    L = np.where(keep, L_n, L)
                    U = np.where(keep, U_n, U)
                    k_star = np.where(keep, k, k_star)
                    active = keep
                    if not np.any(active):
                        break
                rr, cc = np.indices(z_arr.shape)
                out = np.stack(outs, axis=0)[k_star, rr, cc]
                vf = np.stack(vfs, axis=0)[k_star, rr, cc]
                w_map = np.array(cand_ws, dtype=np.int64)[k_star]

        std_err = sigma * np.sqrt(np.maximum(vf, 0.0))
        residuals = z_arr - out if self.deriv == (0, 0) else np.full_like(z_arr, np.nan)
        return SmoothingResult(
            y_smooth=out,
            x=x_arr,
            residuals=residuals,
            std_err=std_err,
            sigma=sigma,
            params={
                "window_size": w_map if self.adaptive else self.window_size,
                "polyorder": self.polyorder,
                "deriv": self.deriv,
                "support": self.support,
            },
            metadata={"y_axis": y_arr},
        )


def savgol_2d(
    z,
    *,
    x=None,
    y=None,
    window_size: Union[int, Tuple[int, int]] = 7,
    polyorder: int = 3,
    deriv: Tuple[int, int] = (0, 0),
    support: Literal["rectangle", "circle"] = "rectangle",
    mode: str = "interp",
    adaptive: bool = False,
    min_window: int = 5,
    max_window: int = 15,
    gamma: float = 2.5,
    weights=None,
    return_result: bool = False,
) -> Union[np.ndarray, SmoothingResult]:
    """Apply 2D Savitzky-Golay smoothing or partial differentiation."""
    est = SavitzkyGolay2D(
        window_size=window_size,
        polyorder=polyorder,
        deriv=deriv,
        support=support,
        mode=mode,
        adaptive=adaptive,
        min_window=min_window,
        max_window=max_window,
        gamma=gamma,
    ).fit(z, x=x, y=y, weights=weights)
    return est.result_ if return_result else est.y_smooth_
