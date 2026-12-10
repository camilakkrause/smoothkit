"""Model selection criteria and cross-validation helpers."""

from __future__ import annotations

from itertools import product
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, Union

import numpy as np


def _wrss_and_n(
    y: np.ndarray,
    y_hat: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[float, int]:
    y_a = np.asarray(y, dtype=np.float64)
    yh_a = np.asarray(y_hat, dtype=np.float64)
    mask = np.isfinite(y_a) & np.isfinite(yh_a)
    if weights is not None:
        w_a = np.asarray(weights, dtype=np.float64)
        mask = mask & np.isfinite(w_a) & (w_a > 0)
        n = int(np.sum(mask))
        if n == 0:
            return 0.0, 0
        diff = y_a[mask] - yh_a[mask]
        wrss = float(np.sum(w_a[mask] * diff * diff))
        return wrss, n
    n = int(np.sum(mask))
    if n == 0:
        return 0.0, 0
    diff = y_a[mask] - yh_a[mask]
    return float(np.sum(diff * diff)), n


def gcv_score(
    y: np.ndarray,
    y_hat: np.ndarray,
    edf: float,
    weights: Optional[np.ndarray] = None,
) -> float:
    """Compute Generalized Cross-Validation (GCV) score (lower is better)."""
    wrss, n = _wrss_and_n(y, y_hat, weights)
    if n == 0 or edf >= n - 1e-6:
        return float(np.inf)
    denom = 1.0 - float(edf) / float(n)
    return float((wrss / float(n)) / (denom * denom))


def aicc_score(
    y: np.ndarray,
    y_hat: np.ndarray,
    edf: float,
    weights: Optional[np.ndarray] = None,
) -> float:
    """Compute corrected Akaike Information Criterion (Hurvich, Simonoff & Tsai 1998)."""
    wrss, n = _wrss_and_n(y, y_hat, weights)
    if n <= 2 or edf >= n - 2.0:
        return float(np.inf)
    mse = max(wrss / float(n), 1e-300)
    return float(np.log(mse) + 1.0 + 2.0 * (float(edf) + 1.0) / (float(n) - float(edf) - 2.0))


def sure_score(
    y: np.ndarray,
    y_hat: np.ndarray,
    edf: float,
    sigma: float,
) -> float:
    """Compute Stein's Unbiased Risk Estimate (SURE) for homoscedastic Gaussian noise."""
    wrss, n = _wrss_and_n(y, y_hat, weights=None)
    if n == 0:
        return float(np.inf)
    s2 = float(sigma) ** 2
    return float(wrss / float(n) + (2.0 * s2 / float(n)) * float(edf) - s2)


def vcurve_select(
    lambdas: Sequence[float],
    fidelities: Sequence[float],
    roughnesses: Sequence[float],
) -> Tuple[float, int]:
    """Select regularization parameter via Eilers' V-curve criterion.

    Minimizes the step distance in `(log(fidelity), log(roughness))` space and
    returns `(best_lambda, best_index)`.
    """
    lam = np.asarray(lambdas, dtype=np.float64)
    fid = np.asarray(fidelities, dtype=np.float64)
    rgh = np.asarray(roughnesses, dtype=np.float64)
    if lam.size < 2:
        return float(lam[0]), 0

    log_f = np.log(np.maximum(fid, 1e-300))
    log_r = np.log(np.maximum(rgh, 1e-300))
    df = np.diff(log_f)
    dr = np.diff(log_r)
    step_len = np.sqrt(df * df + dr * dr)
    idx_seg = int(np.argmin(step_len))
    best_lam = float(np.sqrt(lam[idx_seg] * lam[idx_seg + 1]))
    return best_lam, idx_seg


def lcurve_corner(
    fidelities: Sequence[float],
    roughnesses: Sequence[float],
) -> int:
    """Find the L-curve corner index via discrete Menger curvature in log-log space."""
    fid = np.asarray(fidelities, dtype=np.float64)
    rgh = np.asarray(roughnesses, dtype=np.float64)
    n = fid.size
    if n < 3:
        return 0

    x = np.log(np.maximum(fid, 1e-300))
    y = np.log(np.maximum(rgh, 1e-300))

    best_idx = 1
    best_curv = -np.inf
    for i in range(1, n - 1):
        # Triangle (x[i-1], y[i-1]), (x[i], y[i]), (x[i+1], y[i+1])
        ax, ay = x[i] - x[i - 1], y[i] - y[i - 1]
        bx, by = x[i + 1] - x[i], y[i + 1] - y[i]
        cx, cy = x[i + 1] - x[i - 1], y[i + 1] - y[i - 1]
        la = np.hypot(ax, ay)
        lb = np.hypot(bx, by)
        lc = np.hypot(cx, cy)
        denom = la * lb * lc
        if denom <= 1e-30:
            continue
        # Signed area * 2 = cross(a, b)
        cross = ax * by - ay * bx
        curv = 2.0 * abs(cross) / denom
        if curv > best_curv:
            best_curv = curv
            best_idx = i
    return best_idx


def cross_validate(
    estimator_cls: Type[Any],
    x: np.ndarray,
    y: np.ndarray,
    param_grid: Dict[str, Sequence[Any]],
    *,
    cv: Union[int, str] = 5,
    metric: str = "rmse",
    random_state: Optional[int] = 42,
) -> Dict[str, Any]:
    """Grid-search cross-validation for any smoothkit estimator with `fit`/`predict`.

    Parameters
    ----------
    estimator_cls : class
        Estimator class accepting keyword parameters and exposing `.fit(x, y)` and `.predict(x_test)`.
    x, y : array-like
        1D coordinates and values (NaN points are excluded from evaluation folds).
    param_grid : dict
        Mapping of parameter names to candidate value sequences.
    cv : int or 'loo', default=5
        Number of folds or `'loo'` for leave-one-out cross-validation.
    metric : {'rmse', 'mae'}, default='rmse'
        Validation error metric (minimized).
    """
    if metric not in ("rmse", "mae"):
        raise ValueError(f"Unknown metric {metric!r}. Choose 'rmse' or 'mae'.")
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    valid_idx = np.flatnonzero(np.isfinite(x_arr) & np.isfinite(y_arr))
    n = valid_idx.size
    if n < 3:
        raise ValueError("At least 3 finite points are required for cross-validation.")

    rng = np.random.default_rng(random_state)
    perm = valid_idx.copy()
    if cv == "loo":
        folds = [np.array([idx]) for idx in perm]
    elif isinstance(cv, int) and cv >= 2:
        rng.shuffle(perm)
        folds = np.array_split(perm, min(cv, n))
    else:
        raise ValueError(f"`cv` must be an integer >= 2 or 'loo', got {cv!r}.")

    keys = list(param_grid.keys())
    combos = list(product(*(param_grid[k] for k in keys)))
    if not combos:
        raise ValueError("`param_grid` produced no parameter combinations.")

    results: List[Dict[str, Any]] = []
    best_score = np.inf
    best_params: Dict[str, Any] = {}

    for values in combos:
        params = dict(zip(keys, values))
        fold_errors: List[float] = []
        for test_idx in folds:
            train_mask = np.ones(x_arr.size, dtype=bool)
            train_mask[test_idx] = False
            train_idx = valid_idx[train_mask[valid_idx]]
            train_idx = np.sort(train_idx)
            est = estimator_cls(**params)
            try:
                est.fit(x_arr[train_idx], y_arr[train_idx])
                preds = np.asarray(est.predict(x_arr[test_idx]), dtype=np.float64)
                err = y_arr[test_idx] - preds
                finite_err = err[np.isfinite(err)]
                if finite_err.size == 0:
                    fold_errors.append(np.inf)
                elif metric == "mae":
                    fold_errors.append(float(np.mean(np.abs(finite_err))))
                else:
                    fold_errors.append(float(np.sqrt(np.mean(finite_err * finite_err))))
            except Exception:
                fold_errors.append(np.inf)

        mean_score = float(np.mean(fold_errors))
        results.append({"params": params, "score": mean_score, "fold_scores": fold_errors})
        if mean_score < best_score:
            best_score = mean_score
            best_params = params

    return {
        "best_params": best_params,
        "best_score": best_score,
        "results": results,
    }
