"""Core base classes and result containers for smoothkit."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import inspect
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import integrate, stats

from ._validation import validate_1d_xy


@dataclass
class SmoothingResult:
    """Rich output container returned by smoothers when `return_result=True`."""

    y_smooth: np.ndarray
    x: np.ndarray
    residuals: np.ndarray
    std_err: Optional[np.ndarray] = None
    edf: Optional[float] = None
    sigma: Optional[float] = None
    params: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def confidence_band(self, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(lower, upper)` pointwise `(1 - alpha)` confidence bands."""
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"`alpha` must be in (0, 1), got {alpha}.")
        if self.std_err is None:
            raise ValueError(
                "Standard errors (`std_err`) are not available for this smoother result."
            )
        z = float(stats.norm.ppf(1.0 - alpha / 2.0))
        half_width = z * self.std_err
        return self.y_smooth - half_width, self.y_smooth + half_width


class BaseEstimator:
    """Scikit-learn-compatible parameter inspection mixin."""

    @classmethod
    def _get_param_names(cls):
        init = getattr(cls.__init__, "deprecated_original", cls.__init__)
        if init is object.__init__:
            return []
        sig = inspect.signature(init)
        return sorted(
            p.name
            for p in sig.parameters.values()
            if p.name != "self" and p.kind != p.VAR_KEYWORD
        )

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """Return constructor parameters as a dictionary."""
        out: Dict[str, Any] = {}
        for key in self._get_param_names():
            value = getattr(self, key)
            if deep and hasattr(value, "get_params") and not isinstance(value, type):
                deep_items = value.get_params().items()
                out.update((f"{key}__{k}", val) for k, val in deep_items)
            out[key] = value
        return out

    def set_params(self, **params: Any):
        """Set constructor parameters and return `self`."""
        if not params:
            return self
        valid_params = self.get_params(deep=False)
        for key, value in params.items():
            if "__" in key:
                prefix, subkey = key.split("__", 1)
                if prefix not in valid_params:
                    raise ValueError(f"Invalid parameter {key!r} for {self.__class__.__name__}.")
                sub = valid_params[prefix]
                sub.set_params(**{subkey: value})
            else:
                if key not in valid_params:
                    raise ValueError(f"Invalid parameter {key!r} for {self.__class__.__name__}.")
                setattr(self, key, value)
        return self

    def __repr__(self) -> str:
        params = self.get_params(deep=False)
        args = ", ".join(f"{k}={v!r}" for k, v in params.items())
        return f"{self.__class__.__name__}({args})"


class BaseSmoother(BaseEstimator, ABC):
    """Abstract base class for all smoothers in smoothkit."""

    def fit(self, x_or_y, y=None, *, weights=None):
        """Fit the smoother to data and return `self`."""
        result = self._fit(x_or_y, y, weights=weights)
        self.result_ = result
        self.x_ = result.x
        self.y_smooth_ = result.y_smooth
        if hasattr(self, "_raw_y_"):
            self.y_ = self._raw_y_
        return self

    @abstractmethod
    def _fit(self, x_or_y, y=None, *, weights=None) -> SmoothingResult:
        """Subclasses compute smoothing and return a `SmoothingResult`."""

    def smooth(self, x_or_y, y=None, *, weights=None) -> np.ndarray:
        """Fit the smoother and return the smoothed array."""
        self.fit(x_or_y, y, weights=weights)
        return self.y_smooth_.copy()

    def _check_is_fitted(self) -> None:
        if not hasattr(self, "result_"):
            raise RuntimeError(
                f"{self.__class__.__name__} instance is not fitted yet. Call `fit` first."
            )

    def predict(self, x_new) -> np.ndarray:
        """Evaluate the fitted smooth curve at new locations `x_new`."""
        self._check_is_fitted()
        x_q = np.asarray(x_new, dtype=np.float64)
        scalar_input = x_q.ndim == 0
        out = self._predict(np.atleast_1d(x_q))
        return out[0] if scalar_input and out.ndim == 1 else out

    def _unique_sorted_1d(self) -> Tuple[np.ndarray, np.ndarray]:
        valid = np.isfinite(self.y_smooth_)
        xv = self.x_[valid]
        yv = self.y_smooth_[valid]
        if xv.size <= 1:
            return xv, yv
        order = np.argsort(xv, kind="mergesort")
        xv = xv[order]
        yv = yv[order]
        if np.all(np.diff(xv) > 0):
            return xv, yv
        uniq_x, inv, counts = np.unique(xv, return_inverse=True, return_counts=True)
        sums = np.zeros(uniq_x.size, dtype=np.float64)
        np.add.at(sums, inv, yv)
        return uniq_x, sums / counts

    def _predict(self, x_new: np.ndarray) -> np.ndarray:
        """Default 1D prediction fallback using Steffen cubic interpolation."""
        from .interpolators.monotone import SteffenInterpolator

        if self.x_.ndim != 1 or self.y_smooth_.ndim != 1:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not support out-of-sample `predict` for non-1D data."
            )
        xv, yv = self._unique_sorted_1d()
        if xv.size == 0:
            return np.full(x_new.shape, np.nan, dtype=np.float64)
        if xv.size == 1:
            return np.full(x_new.shape, yv[0], dtype=np.float64)
        interp = SteffenInterpolator(extrapolate="linear").fit(xv, yv)
        return interp.predict(x_new)

    def derivative(self, x_new=None, order: int = 1) -> np.ndarray:
        """Evaluate the derivative of the fitted curve."""
        self._check_is_fitted()
        if order < 1:
            raise ValueError(f"`order` must be >= 1, got {order}.")
        if x_new is None:
            return self._derivative(self.x_, order=order)
        x_q = np.asarray(x_new, dtype=np.float64)
        scalar_input = x_q.ndim == 0
        out = self._derivative(np.atleast_1d(x_q), order=order)
        return out[0] if scalar_input and out.ndim == 1 else out

    def _derivative(self, x_new: np.ndarray, order: int = 1) -> np.ndarray:
        """Default 1D derivative fallback on the smoothed curve."""
        from .interpolators.monotone import SteffenInterpolator

        if self.x_.ndim != 1 or self.y_smooth_.ndim != 1:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not support `derivative` for non-1D data."
            )
        xv, yv = self._unique_sorted_1d()
        if xv.size < 2:
            return np.zeros(x_new.shape, dtype=np.float64)
        interp = SteffenInterpolator(extrapolate="linear").fit(xv, yv)
        return interp.derivative(x_new, order=order)

    def confidence_interval(self, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(lower, upper)` pointwise `(1 - alpha)` confidence bands."""
        self._check_is_fitted()
        return self.result_.confidence_band(alpha=alpha)

    def _validate_1d(self, x_or_y, y=None, *, weights=None, sort_x: bool = True):
        val = validate_1d_xy(x_or_y, y, weights=weights, allow_nan=True, sort_x=sort_x, min_points=1)
        self._raw_y_ = val.y.copy()
        return val


class BaseInterpolator(BaseEstimator, ABC):
    """Abstract base class for all interpolators in smoothkit."""

    def fit(self, x, y, **kwargs):
        """Fit the interpolator on `(x, y)` and return `self`."""
        self._fit(x, y, **kwargs)
        return self

    @abstractmethod
    def _fit(self, x, y, **kwargs) -> None:
        """Subclasses store fitted interpolator state."""

    def _check_is_fitted(self) -> None:
        if not getattr(self, "_is_fitted", False):
            raise RuntimeError(
                f"{self.__class__.__name__} instance is not fitted yet. Call `fit` first."
            )

    def predict(self, x_new) -> np.ndarray:
        """Evaluate the interpolator at `x_new`."""
        self._check_is_fitted()
        return self._predict(x_new)

    @abstractmethod
    def _predict(self, x_new) -> np.ndarray:
        """Evaluate fitted interpolator at `x_new`."""

    def __call__(self, x_new) -> np.ndarray:
        """Alias for `predict(x_new)`."""
        return self.predict(x_new)

    def derivative(self, x_new, order: int = 1) -> np.ndarray:
        """Evaluate the `order`-th derivative at `x_new`."""
        self._check_is_fitted()
        if order < 0:
            raise ValueError(f"`order` must be >= 0, got {order}.")
        if order == 0:
            return self.predict(x_new)
        return self._derivative(x_new, order=order)

    def _derivative(self, x_new, order: int = 1) -> np.ndarray:
        """Numerical central-difference derivative fallback for 1D interpolators."""
        xq = np.asarray(x_new, dtype=np.float64)
        scalar = xq.ndim == 0
        pts = np.atleast_1d(xq).astype(np.float64)
        h = 1e-5 * np.maximum(1.0, np.abs(pts))
        if order == 1:
            res = (self._predict(pts + h) - self._predict(pts - h)) / (2.0 * h)
        elif order == 2:
            res = (
                self._predict(pts + h) - 2.0 * self._predict(pts) + self._predict(pts - h)
            ) / (h ** 2)
        else:
            raise NotImplementedError(
                f"Analytical derivative of order {order} not implemented for {self.__class__.__name__}."
            )
        return res[0] if scalar else res

    def integrate(self, a: float, b: float) -> float:
        """Compute definite integral from `a` to `b`."""
        self._check_is_fitted()
        return self._integrate(float(a), float(b))

    def _integrate(self, a: float, b: float) -> float:
        """Numerical quadrature fallback for 1D definite integration."""
        if a == b:
            return 0.0
        sign = 1.0
        if a > b:
            a, b = b, a
            sign = -1.0
        val, _ = integrate.quad(lambda t: float(self._predict(np.array([t]))[0]), a, b, limit=100)
        return sign * float(val)
