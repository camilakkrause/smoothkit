# Advanced Interpolators & Gap Filling (`smoothkit.interpolators`)

All 1D interpolators inherit from [`BaseInterpolator`](../api/reference.md#baseinterpolator) and expose `.fit(x, y)`, `.predict(x_new)`, `__call__(x_new)`, `.derivative(x_new, order=...)`, and `.integrate(a, b)`, alongside direct functional wrappers.

---

## 1. Shape-Preserving & Monotone Interpolators (`monotone`)

- **`SteffenInterpolator` / `steffen_interp`**: Steffen (1990) strictly monotonic $C^1$ piecewise cubic interpolation. Guarantees **zero overshoot** beyond neighboring data values and preserves monotonicity on every interval.
- **`FritschCarlsonInterpolator` / `fritsch_carlson_interp`**: Fritsch-Carlson (1980) monotone cubic Hermite spline with harmonic-mean interior slopes and $\alpha^2 + \beta^2 \le 9$ circle projection.
- **`ModifiedAkimaInterpolator` / `makima_interp`**: Modified Akima (`makima`) $C^1$ cubic interpolation suppressing overshoot in flat regions.

All three accept `extrapolate` in `{True, False, 'clamp', 'linear', 'nan', 'raise'}`:

```python
import numpy as np
import smoothkit as sk

x = np.array([0.0, 1.0, 2.0, 2.5, 3.0, 4.0])
y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
xq = np.linspace(0.0, 4.0, 100)

y_st = sk.steffen_interp(x, y, xq)
y_fc = sk.fritsch_carlson_interp(x, y, xq)
y_mk = sk.makima_interp(x, y, xq)

assert np.all(np.diff(y_st) >= -1e-14)
assert np.all((y_st >= -1e-14) & (y_st <= 1.0 + 1e-14))
```

---

## 2. Barycentric Rational Interpolators (`rational`)

- **`FloaterHormannInterpolator` / `floater_hormann_interp`**: Floater-Hormann (2007) pole-free barycentric rational interpolation of blending degree `order` ($O(h^{d+1})$ convergence). Unlike high-degree polynomial interpolation, it is **immune to the Runge phenomenon** on equispaced nodes and provides exact analytical 1st and 2nd derivatives.
- **`AAAInterpolator` / `aaa_interp`**: Nakatsukasa-Sète-Trefethen (2018) Adaptive Antoulas-Anderson rational approximation via greedy support selection and Loewner SVD, with optional Froissart doublet cleanup (`cleanup=True`) and exact `.poles()`, `.residues()`, and `.zeros()` extraction.

```python
x_eq = np.linspace(-1.0, 1.0, 21)
runge = 1.0 / (1.0 + 25.0 * x_eq ** 2)
xq_eq = np.linspace(-0.95, 0.95, 100)

fh = sk.FloaterHormannInterpolator(order=4).fit(x_eq, runge)
aaa = sk.AAAInterpolator(tol=1e-12).fit(x_eq, runge)
print("AAA poles:", np.round(aaa.poles(), 4))
```

---

## 3. Parametric & $C^2$ Tension Splines (`splines`)

- **`CatmullRomInterpolator` / `catmull_rom_interp`**: Catmull-Rom splines parameterized by `alpha` (`0.0` uniform, `0.5` centripetal, `1.0` chordal). Supports both 1D functions `fit(x, y)` and parametric N-D curves `fit(pts)`.
- **`KochanekBartelsInterpolator` / `kochanek_bartels_interp`**: TCB splines with `tension`, `continuity`, and `bias` parameters.
- **`TensionSplineInterpolator` / `tension_spline_interp`**: Exact $C^2$ Schweikert-Cline exponential tension spline (`bc_type='natural'` or `'clamped'`), numerically overflow- and cancellation-safe across all $\tau = \sigma h \in [0, \infty)$: approaches natural cubic splines as `tension -> 0` and piecewise linear as `tension -> infinity`.

```python
ts = sk.TensionSplineInterpolator(tension=5.0, bc_type="natural").fit(x_eq, runge)
val = ts(0.25)
d2 = ts.derivative(0.25, order=2)
area = ts.integrate(-0.5, 0.5)

pts_2d = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0], [4.0, 3.0]])
cr_curve = sk.CatmullRomInterpolator(alpha=0.5).fit(pts_2d)(np.linspace(0.0, 1.0, 50))
```

---

## 4. Spectral & Resampling Interpolators (`spectral`)

For **uniformly spaced** bandlimited signals:
- **`SincInterpolator` / `sinc_interp`**: Windowed Shannon-Whittaker sinc (`'blackman'`, `'hann'`, `'hamming'`, `'kaiser'`, `'none'`) with optional partition-of-unity `normalize=True`.
- **`LanczosInterpolator` / `lanczos_interp`**: Fast $2a$-tap Lanczos kernel (`a=3` default) with `'reflect'`, `'clamp'`, or `'zero'` boundary extension.

```python
t = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
sig = np.sin(2.0 * t) + 0.5 * np.cos(3.0 * t)
tq = np.linspace(1.0, 5.0, 60)
sig_lanc = sk.lanczos_interp(t, sig, tq, a=3)
```

---

## 5. Scattered 1D & N-D Interpolators (`scattered`)

- **`KrigingInterpolator` / `kriging_interp`**: Simple (`trend='zero'`), Ordinary (`trend='constant'`), and Universal (`trend='linear'` or `'quadratic'`) Kriging / Gaussian Process regression with `'rbf'`, `'matern12'`, `'matern32'`, `'matern52'`, `'rational_quadratic'`, and `'cubic'` kernels, REML/LML optimization, optional noisy regression (`optimize_nugget=True`), and predictive uncertainty `predict(x_new, return_std=True)`.
- **`MovingLeastSquares` / `mls_interp`**: Scattered polynomial reproduction up to `degree=2` using `cKDTree` neighborhoods and `'wendland'`, `'tricube'`, `'gaussian'`, or `'shepard'` weights.
- **`PolyharmonicSpline` / `polyharmonic_interp`**: Polyharmonic RBFs ($r$, $r^2\ln r$ Thin-Plate Spline, $r^3$, $r^4\ln r$) with polynomial augmentation and optional `smoothing`.

```python
rng = np.random.default_rng(12)
X = rng.uniform(-2.0, 2.0, size=(50, 2))
z = np.sin(X[:, 0]) * np.cos(X[:, 1])
Xq = np.array([[0.0, 0.0], [0.5, -0.5]])

krig = sk.KrigingInterpolator(kernel="matern52", trend="constant").fit(X, z)
mean, std = krig.predict(Xq, return_std=True)
z_tps = sk.polyharmonic_interp(X, z, Xq, order=2)
```

---

## 6. Missing-Data Gap Filling (`gapfill`)

`GapFiller` / `fill_gaps` preserves all finite observed entries untouched and reconstructs missing (`np.nan`) intervals using one of five backends:
- `'whittaker'`: Whittaker-Eilers spline across gaps (`lam='gcv'` or float).
- `'steffen'`: Strictly monotonic Steffen cubic across gaps.
- `'kalman'`: State-space RTS smoother across gaps (also exposes gap `std_err_`).
- `'burg'`: Bidirectional Burg AR spectral forecasting with raised-cosine blending.
- `'ssa'`: Iterative Singular Spectrum Analysis (ideal for oscillatory / multi-frequency gaps).

```python
t_full = np.linspace(0.0, 12.0, 200)
y_osc = np.sin(2.5 * t_full) + 0.5 * np.cos(5.0 * t_full)
y_gapped = y_osc.copy()
y_gapped[80:105] = np.nan

y_burg = sk.fill_gaps(t_full, y_gapped, method="burg", ar_order=16)
y_ssa = sk.GapFiller(method="ssa", window_length=45, rank=4).fit_transform(t_full, y_gapped)
```
