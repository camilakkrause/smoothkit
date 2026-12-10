"""Low-level weighted, non-uniform, and uniform Savitzky-Golay computational kernels."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import convolve1d

from .._validation import check_uniform_spacing

VALID_KERNELS = ("uniform", "tricube", "epanechnikov", "biweight", "gaussian")


def kernel_weights(u: np.ndarray, kernel: str = "uniform") -> np.ndarray:
    """Evaluate kernel weights for normalized distances `u` in `[-1, 1]`."""
    au = np.abs(u)
    k = kernel.lower()
    if k == "uniform":
        return np.where(au <= 1.0 + 1e-12, 1.0, 0.0)
    if k == "tricube":
        t = np.clip(au, 0.0, 1.0)
        return (1.0 - t ** 3) ** 3
    if k == "epanechnikov":
        t = np.clip(au, 0.0, 1.0)
        return 1.0 - t * t
    if k == "biweight":
        t = np.clip(au, 0.0, 1.0)
        return (1.0 - t * t) ** 2
    if k == "gaussian":
        return np.exp(-0.5 * (2.5 * au) ** 2)
    raise ValueError(
        f"Unknown kernel {kernel!r}. Choose from {VALID_KERNELS}."
    )


def savgol_coeffs_uniform(
    window_length: int,
    polyorder: int,
    *,
    deriv: int = 0,
    delta: float = 1.0,
    pos: Optional[int] = None,
    kernel: str = "uniform",
) -> np.ndarray:
    """Compute Savitzky-Golay FIR dot-product coefficients for a uniform grid.

    The returned 1D array `c` satisfies `c @ y_window == d^deriv y / dx^deriv`
    evaluated at index `pos` inside the window.
    """
    if window_length < 1:
        raise ValueError("`window_length` must be >= 1.")
    if polyorder < 0 or polyorder >= window_length:
        raise ValueError(
            f"`polyorder` must satisfy 0 <= polyorder < window_length ({window_length}), got {polyorder}."
        )
    if deriv < 0:
        raise ValueError(f"`deriv` must be >= 0, got {deriv}.")
    if deriv > polyorder:
        return np.zeros(window_length, dtype=np.float64)

    if pos is None:
        if window_length % 2 == 0:
            raise ValueError("`pos` must be specified when `window_length` is even.")
        pos = window_length // 2
    if not (0 <= pos < window_length):
        raise ValueError(f"`pos` must be in [0, {window_length - 1}], got {pos}.")

    idx = np.arange(window_length, dtype=np.float64) - float(pos)
    scale = float(max(pos, window_length - 1 - pos, 1))
    # Slight scale margin ensures compact kernels keep non-zero weight on endpoints
    u_kern = idx / (scale * 1.0001)
    kw = kernel_weights(u_kern, kernel=kernel)
    sqrt_w = np.sqrt(np.maximum(kw, 0.0))

    u = idx / scale
    V = np.vander(u, N=polyorder + 1, increasing=True)
    A = V * sqrt_w[:, None]
    pinv_A = np.linalg.pinv(A)
    row = pinv_A[deriv] * sqrt_w
    factor = math.factorial(deriv) / ((scale * float(delta)) ** deriv)
    return row * factor


def local_poly_fit(
    x_loc: np.ndarray,
    y_loc: np.ndarray,
    x0: float,
    polyorder: int,
    *,
    w_loc: Optional[np.ndarray] = None,
    deriv: int = 0,
    kernel: str = "uniform",
    radius: Optional[float] = None,
    center_index: Optional[int] = None,
) -> Tuple[float, float, float]:
    """Fit a weighted local polynomial around `x0`.

    Returns
    -------
    value : float
        Estimated signal or `deriv`-th derivative at `x0`.
    leverage : float
        Hat matrix diagonal `H_ii` when `deriv == 0` and `center_index` is provided, else `0.0`.
    var_factor : float
        Sum of squared linear filter weights `sum(c_j^2)` (`Var = sigma^2 * var_factor`).
    """
    m = x_loc.size
    if m == 0:
        return float(np.nan), 0.0, float(np.nan)

    p_eff = min(polyorder, max(0, m - 1))
    if deriv > p_eff:
        return 0.0, 0.0, 0.0

    dx = x_loc - float(x0)
    max_abs = float(np.max(np.abs(dx)))
    if radius is not None and radius > 0:
        h_kern = float(radius) * 1.0001
    else:
        h_kern = max(max_abs * 1.0001, 1e-12)
    h_poly = max(max_abs, 1e-12)

    kw = kernel_weights(dx / h_kern, kernel=kernel)
    if w_loc is not None:
        w_eff = kw * w_loc
    else:
        w_eff = kw

    if np.count_nonzero(w_eff > 1e-15) <= p_eff:
        # Reduce degree if effective non-zero weight support is smaller than p_eff + 1
        nz = int(np.count_nonzero(w_eff > 1e-15))
        if nz == 0:
            w_eff = np.ones(m, dtype=np.float64)
            nz = m
        p_eff = min(p_eff, max(0, nz - 1))
        if deriv > p_eff:
            return 0.0, 0.0, 0.0

    sqrt_w = np.sqrt(np.maximum(w_eff, 0.0))
    u = dx / h_poly
    V = np.vander(u, N=p_eff + 1, increasing=True)
    A = V * sqrt_w[:, None]

    # Solve via SVD pseudoinverse for exact linear weights `c`
    pinv_A = np.linalg.pinv(A, rcond=1e-12)
    c = pinv_A[deriv] * sqrt_w * (math.factorial(deriv) / (h_poly ** deriv))

    val = float(c @ y_loc)
    var_factor = float(np.sum(c * c))
    leverage = float(c[center_index]) if (deriv == 0 and center_index is not None) else 0.0
    return val, leverage, var_factor


def _k_nearest_slice(xv: np.ndarray, x0: float, k: int) -> Tuple[int, int]:
    """Return `[lo, hi)` slice of the `k` nearest points to `x0` in sorted array `xv`."""
    n = xv.size
    if k >= n:
        return 0, n
    pos = int(np.searchsorted(xv, x0, side="left"))
    lo = pos - 1
    hi = pos
    count = 0
    while count < k:
        if lo < 0:
            hi += k - count
            break
        if hi >= n:
            lo -= k - count
            break
        if (x0 - xv[lo]) <= (xv[hi] - x0):
            lo -= 1
        else:
            hi += 1
        count += 1
    return lo + 1, hi


def apply_savgol_1d(
    x: np.ndarray,
    y: np.ndarray,
    window_length: int,
    polyorder: int,
    *,
    deriv: int = 0,
    mode: str = "interp",
    cval: float = 0.0,
    kernel: str = "uniform",
    weights: Optional[np.ndarray] = None,
    window_radius: Optional[float] = None,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply 1D Savitzky-Golay filter supporting uniform, non-uniform, NaN, and weighted data.

    `x` must be sorted in non-decreasing order.
    Returns `(y_smooth, leverages, var_factors)`.
    """
    n = y.size
    if valid_mask is None:
        valid_mask = np.isfinite(y)
    if weights is None:
        weights_arr = np.ones(n, dtype=np.float64)
        has_custom_weights = False
    else:
        weights_arr = weights
        has_custom_weights = not np.allclose(weights_arr, 1.0)

    all_valid = bool(np.all(valid_mask))
    is_uni, dx = check_uniform_spacing(x)

    if window_length < 1:
        raise ValueError("`window_length` must be >= 1.")
    if polyorder < 0:
        raise ValueError("`polyorder` must be >= 0.")

    # Fast vectorized path for uniform, complete, unweighted grid without radius override
    if (
        is_uni
        and all_valid
        and not has_custom_weights
        and window_radius is None
        and window_length % 2 == 1
        and window_length <= n
        and polyorder < window_length
    ):
        half = window_length // 2
        c_center = savgol_coeffs_uniform(
            window_length, polyorder, deriv=deriv, delta=dx, pos=half, kernel=kernel
        )
        vf_center = float(np.sum(c_center * c_center))
        lev_center = float(c_center[half]) if deriv == 0 else 0.0

        y_smooth = np.empty(n, dtype=np.float64)
        leverages = np.full(n, lev_center, dtype=np.float64)
        var_factors = np.full(n, vf_center, dtype=np.float64)

        if mode == "interp":
            if n >= window_length:
                y_smooth[half : n - half] = np.convolve(y, c_center[::-1], mode="valid")
            # Left boundary: positions 0 .. half - 1
            for pos in range(half):
                c_b = savgol_coeffs_uniform(
                    window_length, polyorder, deriv=deriv, delta=dx, pos=pos, kernel=kernel
                )
                y_smooth[pos] = float(c_b @ y[:window_length])
                leverages[pos] = float(c_b[pos]) if deriv == 0 else 0.0
                var_factors[pos] = float(np.sum(c_b * c_b))
            # Right boundary: positions n - half .. n - 1
            for k_off in range(half):
                pos = window_length - half + k_off
                idx = n - half + k_off
                c_b = savgol_coeffs_uniform(
                    window_length, polyorder, deriv=deriv, delta=dx, pos=pos, kernel=kernel
                )
                y_smooth[idx] = float(c_b @ y[n - window_length :])
                leverages[idx] = float(c_b[pos]) if deriv == 0 else 0.0
                var_factors[idx] = float(np.sum(c_b * c_b))
            return y_smooth, leverages, var_factors

        nd_mode = {"mirror": "mirror", "nearest": "nearest", "constant": "constant", "wrap": "wrap"}.get(
            mode
        )
        if nd_mode is None:
            raise ValueError(
                f"Unknown mode {mode!r}. Choose from 'interp', 'mirror', 'nearest', 'constant', 'wrap'."
            )
        y_smooth = convolve1d(y, c_center[::-1], mode=nd_mode, cval=cval)
        return y_smooth, leverages, var_factors

    # General path: non-uniform x, NaNs, custom weights, window_radius, or window_length > n
    valid_pos = np.flatnonzero(valid_mask & (weights_arr > 0))
    if valid_pos.size == 0:
        return (
            np.full(n, np.nan, dtype=np.float64),
            np.zeros(n, dtype=np.float64),
            np.full(n, np.nan, dtype=np.float64),
        )

    xv = x[valid_pos]
    yv = y[valid_pos]
    wv = weights_arr[valid_pos]
    m_valid = xv.size

    # Map original index i -> index in valid_pos (or -1 if invalid)
    orig_to_valid = np.full(n, -1, dtype=np.int64)
    orig_to_valid[valid_pos] = np.arange(m_valid, dtype=np.int64)

    y_smooth = np.empty(n, dtype=np.float64)
    leverages = np.zeros(n, dtype=np.float64)
    var_factors = np.empty(n, dtype=np.float64)

    min_k = min(m_valid, max(polyorder + 1, 1))
    target_k = min(m_valid, max(window_length, min_k))

    for i in range(n):
        x0 = float(x[i])
        if window_radius is not None:
            lo = int(np.searchsorted(xv, x0 - window_radius, side="left"))
            hi = int(np.searchsorted(xv, x0 + window_radius, side="right"))
            if hi - lo < min_k:
                lo, hi = _k_nearest_slice(xv, x0, min(m_valid, max(min_k, polyorder + 2)))
                rad = None
            else:
                rad = float(window_radius)
        else:
            lo, hi = _k_nearest_slice(xv, x0, target_k)
            rad = None

        v_idx = orig_to_valid[i]
        center_idx = int(v_idx - lo) if (v_idx >= lo and v_idx < hi) else None

        val, lev, vf = local_poly_fit(
            xv[lo:hi],
            yv[lo:hi],
            x0,
            polyorder,
            w_loc=wv[lo:hi],
            deriv=deriv,
            kernel=kernel,
            radius=rad,
            center_index=center_idx,
        )
        y_smooth[i] = val
        leverages[i] = lev
        var_factors[i] = vf

    return y_smooth, leverages, var_factors
