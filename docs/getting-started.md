# Getting Started & Core Conventions

## Installation

Install `smoothkit` in editable mode from the repository root (requires Python `>= 3.10`, `numpy >= 1.23`, and `scipy >= 1.10`):

```bash
pip install -e .
```

Run the test suite with:

```bash
pytest -v
```

---

## API Conventions

### 1. Single-Array vs. Coordinate-Value Calls
All 1D smoothers and `GapFiller` support both `func(y)` (where `x = np.arange(len(y), dtype=float)`) and `func(x, y)`:

```python
import numpy as np
import smoothkit as sk

y = np.sin(np.linspace(0, 2 * np.pi, 100)) + 0.05 * np.random.default_rng(0).normal(size=100)
x = np.linspace(0, 2 * np.pi, 100)

y_s1 = sk.whittaker_smooth(y, lam="gcv")
y_s2 = sk.whittaker_smooth(x, y, lam="gcv")
assert y_s1.shape == y.shape and y_s2.shape == y.shape
```

### 2. Functional API vs. Estimator Classes
- **Functional API**: returns `y_smooth` as a `np.ndarray`, or a `SmoothingResult` when `return_result=True`.
- **Estimator API**: inherits from `BaseSmoother` or `BaseInterpolator`, supporting scikit-learn-style `get_params()`, `set_params()`, `fit()`, `smooth()`, `predict()`, `derivative()`, and `confidence_interval()`.

```python
res = sk.adaptive_savgol(x, y, method="ici", return_result=True)
print(f"Estimated noise sigma={res.sigma:.4f}, EDF={res.edf:.2f}")
lo, hi = res.confidence_band(alpha=0.05)

est = sk.AdaptiveSavitzkyGolay(min_window=5, max_window=41, method="sure")
est.set_params(gamma=1.8)
est.fit(x, y)
x_fine = np.linspace(0.5, 5.5, 50)
y_fine = est.predict(x_fine)
dy_fine = est.derivative(x_fine, order=1)
```

### 3. Unsorted Coordinates, Sample Weights, and `NaN`s
1D smoothers never mutate your input arrays. If `x` is unsorted, smoothers automatically sort internally and restore your original input order on output. Missing values (`np.nan`) and zero-weight entries are skipped during local polynomial fits or penalized solves:

```python
rng = np.random.default_rng(1)
x_unsorted = rng.permutation(np.linspace(0.0, 5.0, 80))
y_poly = 2.0 - 1.5 * x_unsorted + 0.4 * x_unsorted ** 2
y_with_nan = y_poly.copy()
y_with_nan[[5, 17, 42]] = np.nan

weights = np.ones_like(x_unsorted)
weights[10] = 0.0
y_with_nan[10] = 999.0  # ignored via zero weight

y_clean = sk.savgol(x_unsorted, y_with_nan, window_length=9, polyorder=2, weights=weights)
assert np.allclose(y_clean, y_poly, atol=1e-9)
```

### 4. Exact Node Interpolation vs. Regression
Interpolators in `smoothkit.interpolators` require finite `y` (except `KrigingInterpolator`, `MovingLeastSquares`, `PolyharmonicSpline`, and `GapFiller`, which skip `NaN`s) and support vectorized array or scalar queries, `.derivative(x_new, order=...)`, and `.integrate(a, b)`:

```python
xs = np.linspace(0.0, 3.0, 10)
ys = np.exp(xs)
steffen = sk.SteffenInterpolator().fit(xs, ys)
val_scalar = steffen(1.25)
vals_arr = steffen(np.array([0.5, 1.5, 2.5]))
integral = steffen.integrate(0.0, 3.0)
```
