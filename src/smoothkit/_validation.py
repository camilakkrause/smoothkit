"""Shared input validation and numerical grid utilities for smoothkit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy import sparse


@dataclass
class Validated1D:
    """Container for validated 1D coordinates, values, and weights."""

    x: np.ndarray
    y: np.ndarray
    weights: np.ndarray
    valid_mask: np.ndarray
    sort_order: Optional[np.ndarray]
    inv_order: Optional[np.ndarray]
    was_x_provided: bool


def validate_1d_xy(
    x_or_y,
    y=None,
    *,
    weights=None,
    allow_nan: bool = True,
    require_strictly_increasing: bool = False,
    sort_x: bool = False,
    min_points: int = 1,
) -> Validated1D:
    """Validate 1D input data supporting both `func(y)` and `func(x, y)` forms.

    Parameters
    ----------
    x_or_y : array-like
        Either the 1D signal `y` (when `y is None`) or the 1D coordinate array `x`.
    y : array-like or None
        Optional 1D signal values corresponding to `x_or_y`.
    weights : array-like or None
        Optional non-negative sample weights.
    allow_nan : bool, default=True
        Whether NaN/Inf values in `y` are permitted (marked False in `valid_mask`).
    require_strictly_increasing : bool, default=False
        If True, duplicate `x` values are rejected.
    sort_x : bool, default=False
        If True and `x` is unsorted, sorts `(x, y, weights)` by `x` and provides
        `inv_order` to restore the caller's ordering.
    min_points : int, default=1
        Minimum number of finite valid data points required.
    """
    if y is None:
        was_x_provided = False
        y_arr = np.asarray(x_or_y, dtype=np.float64)
        if y_arr.ndim != 1:
            raise ValueError(f"Expected 1D array for y, got shape {y_arr.shape}.")
        x_arr = np.arange(y_arr.size, dtype=np.float64)
    else:
        was_x_provided = True
        x_arr = np.asarray(x_or_y, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if x_arr.ndim != 1 or y_arr.ndim != 1:
            raise ValueError(
                f"Expected 1D arrays for x and y, got shapes {x_arr.shape} and {y_arr.shape}."
            )
        if x_arr.size != y_arr.size:
            raise ValueError(
                f"Length mismatch: len(x)={x_arr.size} != len(y)={y_arr.size}."
            )

    x_arr = x_arr.copy()
    y_arr = y_arr.copy()

    if not np.all(np.isfinite(x_arr)):
        raise ValueError("Coordinate array `x` must contain only finite values.")

    if weights is None:
        w_arr = np.ones(y_arr.size, dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64).copy()
        if w_arr.ndim != 1 or w_arr.size != y_arr.size:
            raise ValueError(
                f"Expected 1D weights of length {y_arr.size}, got shape {w_arr.shape}."
            )
        if not np.all(np.isfinite(w_arr)):
            raise ValueError("`weights` must contain only finite values.")
        if np.any(w_arr < 0):
            raise ValueError("`weights` must be non-negative.")

    valid_mask = np.isfinite(y_arr)
    if not allow_nan and not np.all(valid_mask):
        raise ValueError("Input `y` contains NaN or Inf values where allow_nan=False.")

    if int(np.sum(valid_mask)) < min_points:
        raise ValueError(
            f"At least {min_points} finite data point(s) required, got {int(np.sum(valid_mask))}."
        )

    sort_order: Optional[np.ndarray] = None
    inv_order: Optional[np.ndarray] = None

    if x_arr.size > 1:
        diffs = np.diff(x_arr)
        is_sorted = bool(np.all(diffs >= 0))
        if not is_sorted:
            if sort_x:
                sort_order = np.argsort(x_arr, kind="mergesort")
                inv_order = np.empty_like(sort_order)
                inv_order[sort_order] = np.arange(sort_order.size)
                x_arr = x_arr[sort_order]
                y_arr = y_arr[sort_order]
                w_arr = w_arr[sort_order]
                valid_mask = valid_mask[sort_order]
                diffs = np.diff(x_arr)
            elif require_strictly_increasing:
                raise ValueError("`x` must be strictly increasing.")
        if require_strictly_increasing and np.any(diffs <= 0):
            raise ValueError("`x` must be strictly increasing with no duplicate values.")

    return Validated1D(
        x=x_arr,
        y=y_arr,
        weights=w_arr,
        valid_mask=valid_mask,
        sort_order=sort_order,
        inv_order=inv_order,
        was_x_provided=was_x_provided,
    )


def validate_nd_xy(
    x,
    y,
    *,
    weights=None,
    allow_nan: bool = True,
    min_points: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate 1D or N-D scattered coordinates `X` (n, d) and values `y` (n,)."""
    x_arr = np.asarray(x, dtype=np.float64).copy()
    if x_arr.ndim == 1:
        x_arr = x_arr[:, np.newaxis]
    elif x_arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array for X, got shape {x_arr.shape}.")

    y_arr = np.asarray(y, dtype=np.float64).copy()
    if y_arr.ndim != 1:
        raise ValueError(f"Expected 1D array for y, got shape {y_arr.shape}.")
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"Sample count mismatch: X has {x_arr.shape[0]} rows, y has {y_arr.shape[0]}."
        )
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("Coordinate array `X` must contain only finite values.")

    if weights is None:
        w_arr = np.ones(y_arr.size, dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64).copy()
        if w_arr.ndim != 1 or w_arr.size != y_arr.size:
            raise ValueError(
                f"Expected 1D weights of length {y_arr.size}, got shape {w_arr.shape}."
            )
        if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0):
            raise ValueError("`weights` must be finite and non-negative.")

    valid_mask = np.isfinite(y_arr)
    if not allow_nan and not np.all(valid_mask):
        raise ValueError("Input `y` contains NaN or Inf values where allow_nan=False.")
    if int(np.sum(valid_mask)) < min_points:
        raise ValueError(
            f"At least {min_points} finite data point(s) required, got {int(np.sum(valid_mask))}."
        )

    return x_arr, y_arr, w_arr, valid_mask


def validate_2d_grid(
    z,
    x=None,
    y=None,
    *,
    weights=None,
    allow_nan: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate 2D grid data `z` of shape `(ny, nx)` with optional 1D axes `x`, `y`."""
    z_arr = np.asarray(z, dtype=np.float64).copy()
    if z_arr.ndim != 2:
        raise ValueError(f"Expected 2D array for z, got shape {z_arr.shape}.")
    ny, nx = z_arr.shape

    if x is None:
        x_arr = np.arange(nx, dtype=np.float64)
    else:
        x_arr = np.asarray(x, dtype=np.float64).copy()
        if x_arr.ndim != 1 or x_arr.size != nx:
            raise ValueError(f"Expected 1D x of length {nx}, got shape {x_arr.shape}.")
        if not np.all(np.isfinite(x_arr)) or (nx > 1 and np.any(np.diff(x_arr) <= 0)):
            raise ValueError("Grid axis `x` must be finite and strictly increasing.")

    if y is None:
        y_arr = np.arange(ny, dtype=np.float64)
    else:
        y_arr = np.asarray(y, dtype=np.float64).copy()
        if y_arr.ndim != 1 or y_arr.size != ny:
            raise ValueError(f"Expected 1D y of length {ny}, got shape {y_arr.shape}.")
        if not np.all(np.isfinite(y_arr)) or (ny > 1 and np.any(np.diff(y_arr) <= 0)):
            raise ValueError("Grid axis `y` must be finite and strictly increasing.")

    if weights is None:
        w_arr = np.ones((ny, nx), dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64).copy()
        if w_arr.shape != (ny, nx):
            raise ValueError(f"Expected weights of shape {(ny, nx)}, got {w_arr.shape}.")
        if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0):
            raise ValueError("`weights` must be finite and non-negative.")

    valid_mask = np.isfinite(z_arr)
    if not allow_nan and not np.all(valid_mask):
        raise ValueError("2D input `z` contains NaN or Inf values.")

    return z_arr, x_arr, y_arr, w_arr, valid_mask


def check_uniform_spacing(x: np.ndarray, rtol: float = 1e-6) -> Tuple[bool, float]:
    """Check whether 1D coordinate array `x` is uniformly spaced.

    Returns
    -------
    is_uniform : bool
    median_dx : float
    """
    if x.size <= 1:
        return True, 1.0
    diffs = np.diff(x)
    med = float(np.median(diffs))
    if med <= 0:
        return False, med
    if x.size == 2:
        return True, med
    is_uni = bool(np.allclose(diffs, med, rtol=rtol, atol=1e-12 * max(1.0, abs(med))))
    return is_uni, med


def build_difference_matrix(
    n: int,
    order: int = 2,
    x: Optional[np.ndarray] = None,
    *,
    normalize: bool = True,
) -> sparse.csc_matrix:
    """Build sparse `(n - order, n)` difference matrix `D_d`.

    When `x` is None or uniformly spaced, returns the standard finite-difference
    matrix of order `order`. When `x` is non-uniform, constructs the exact
    divided-difference matrix so polynomials of degree `< order` are in its
    null space.
    """
    if order < 0:
        raise ValueError(f"`order` must be non-negative, got {order}.")
    if order == 0:
        return sparse.eye(n, format="csc", dtype=np.float64)
    if order >= n:
        return sparse.csc_matrix((0, n), dtype=np.float64)

    if x is not None:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.size != n:
            raise ValueError(f"Expected x of length {n}, got {x_arr.size}.")
        is_uni, med_dx = check_uniform_spacing(x_arr)
    else:
        x_arr = None
        is_uni, med_dx = True, 1.0

    if x_arr is None or is_uni:
        D = sparse.eye(n, format="csc", dtype=np.float64)
        for _ in range(order):
            m = D.shape[0] - 1
            D1 = sparse.diags([-1.0, 1.0], [0, 1], shape=(m, m + 1), format="csc")
            D = D1 @ D
        if x_arr is not None and not normalize and med_dx > 0:
            D = D / (med_dx ** order)
        return D.tocsc()

    # Non-uniform exact divided-difference matrix.
    # Normalizing x by median spacing keeps penalty scale consistent with uniform grids.
    x_scaled = (x_arr - x_arr[0]) / max(med_dx, 1e-12) if normalize else x_arr

    D = sparse.eye(n, format="csc", dtype=np.float64)
    for k in range(1, order + 1):
        m = n - k
        dx_k = x_scaled[k:] - x_scaled[:-k]
        if np.any(dx_k <= 0):
            raise ValueError("`x` must be strictly increasing to build difference matrix.")
        scale = k / dx_k
        D1 = sparse.diags([-1.0, 1.0], [0, 1], shape=(m, m + 1), format="csc")
        D = sparse.diags(scale, 0, format="csc") @ (D1 @ D)
    return D.tocsc()
