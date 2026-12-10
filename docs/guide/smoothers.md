# Modern Smoothers & Denoisers (`smoothkit.smoothers`)

All 1D smoothers share the `BaseSmoother` interface (`.fit()`, `.smooth()`, `.predict()`, `.derivative()`, `.confidence_interval()`, `get_params()`, `set_params()`), handle unsorted `x`, `NaN`s, and sample `weights`, and return `SmoothingResult` when `return_result=True`.

---

## 1. Whittaker-Eilers Penalized Smoothing (`whittaker`)

Solves the penalized least-squares objective:
$$\min_z \sum_{i=1}^n w_i (y_i - z_i)^2 + \lambda \|D_d z\|_2^2$$
where $D_d$ is the $d$-th order finite-difference matrix (or exact Newton divided-difference matrix on non-uniform `x`). `NaN` positions automatically receive weight $w_i = 0$ and are smoothly interpolated.

- **`WhittakerSmoother` / `whittaker_smooth`**: uses $O(n d^2)$ banded Cholesky (`cholesky_banded`) and exact Takahashi banded inverse recursion ($n \le 2500$, Hutchinson trace beyond) to compute exact effective degrees of freedom (`edf`) and posterior standard errors. Automatically selects `lam` via `'gcv'`, `'vcurve'` (Eilers V-curve), or `'aicc'`.
- **`AsymmetricWhittaker` / `asymmetric_whittaker`**: asymmetric reweighting for baseline extraction (`'asls'`, `'airpls'`) or arbitrary quantile curves (`'quantile'`, `p in (0, 1)`).
- **`WhittakerSmoother2D` / `whittaker_2d`**: Kronecker sparse 2D smoothing and `NaN` hole inpainting.

```python
import numpy as np
import smoothkit as sk

x = np.linspace(0.0, 10.0, 200)
rng = np.random.default_rng(3)
y_true = np.sin(x) + 0.1 * x
y = y_true + rng.normal(0.0, 0.08, size=x.size)
y[80:92] = np.nan  # filled smoothly by Whittaker

y_w = sk.whittaker_smooth(x, y, lam="gcv", order=2)
y_v = sk.whittaker_smooth(x, y, lam="vcurve", order=2)

# Baseline under positive peaks
peaks = 4.0 * np.exp(-((x - 4.0) / 0.3) ** 2)
baseline = sk.asymmetric_whittaker(x, y_true + peaks, lam=1e4, p=0.01, method="asls")
```

---

## 2. LOESS / LOWESS (`loess`)

`LOESS` fits weighted local polynomials of degree `0`, `1`, or `2` over the `frac` fraction of nearest neighbors (`cKDTree`), followed by `robust_iters` Cleveland Tukey-bisquare iterations. Supports **both 1D and N-D** scattered inputs (with automatic feature standardization via `scale_features=True`).

```python
y_loess = sk.loess(x, y, frac=0.2, degree=2, kernel="tricube", robust_iters=3)

# 2D scattered regression
X2 = rng.uniform(-1.0, 1.0, size=(150, 2))
z2 = np.exp(-(X2[:, 0] ** 2 + X2[:, 1] ** 2)) + rng.normal(0.0, 0.05, size=150)
loess_2d = sk.LOESS(frac=0.25, degree=2).fit(X2, z2)
z_pred = loess_2d.predict(np.array([[0.0, 0.0], [0.5, -0.5]]))
```

---

## 3. Kernel & Local Polynomial Regression (`kernel`)

`KernelSmoother` / `kernel_smooth` fits local polynomials of degree `0` (Nadaraya-Watson), `1` (Local Linear, zero boundary bias on linear trends), `2` (Local Quadratic), or `3` with kernels `'gaussian'`, `'epanechnikov'`, `'biweight'`, `'triweight'`, `'tricube'`, `'cosine'`, or `'uniform'`.

- Automatic bandwidth selection via `'loocv'` (closed-form hat-matrix leave-one-out), `'gcv'`, `'silverman'`, or `'scott'`.
- Variable local bandwidth via `adaptive_knn=k`.

```python
ks = sk.KernelSmoother(bandwidth="loocv", degree=1, kernel="epanechnikov").fit(x, y)
y_k = ks.y_smooth_
dy_k = ks.derivative(np.array([1.0, 3.0]), order=1)
```

---

## 4. Total Variation Denoising & L1 Trend Filtering (`tvd`)

Solves $\min_x \frac{1}{2} \sum_i w_i (y_i - x_i)^2 + \lambda \|D_d x\|_1$:
- `order=1` *(default)* recovers **piecewise-constant** step signals via Condat's (2013) exact $O(n)$ direct algorithm (`condat_tvd_1d`) when complete and unweighted, or banded-Cholesky ADMM otherwise.
- `order=2` performs **L1 trend filtering** for piecewise-linear ramps with sharp kinks.
- `lam='auto'` scales regularization automatically from `estimate_noise(y) * sqrt(log(n))`.

```python
step = np.r_[np.zeros(50), np.full(50, 3.0), np.full(50, -1.0)]
step_noisy = step + rng.normal(0.0, 0.2, size=step.size)
step_tv = sk.tv_denoise(step_noisy, lam="auto", order=1)
```

---

## 5. Edge-Preserving Bilateral & Non-Local Means (`bilateral`)

- **`BilateralFilter` / `bilateral_filter`**: weights neighbors by both spatial distance ($\sigma_{\text{spatial}}$) and value similarity ($\sigma_{\text{range}}$), preserving sharp edges on uniform or non-uniform `x`.
- **`NonLocalMeans1D` / `nlm_filter`**: compares sliding patches of half-width `patch_radius` across `search_radius`, excelling on repetitive/oscillatory textures with edges.

```python
y_bil = sk.bilateral_filter(step_noisy, sigma_spatial=4.0, n_iter=2)
y_nlm = sk.nlm_filter(step_noisy, patch_radius=3, search_radius=15)
```

---

## 6. Continuous-Time Kalman / RTS Smoother (`kalman`)

Models the signal as an order-`d` integrated Wiener process (`order=1` local level, `2` local linear trend, `3` integrated acceleration) over exact irregular step lengths $\Delta t_k = x_{k+1} - x_k$:
- Missing (`NaN`) points skip the measurement update while propagating state covariance smoothly.
- `optimize_noise=True` tunes `process_noise` and `measurement_noise` via Gaussian innovations MLE.
- Exposes calibrated posterior standard deviations (`std_err`), exact `.predict(x_new)` via joint RTS interpolation, and smoothed derivative states `.derivative(x_new, order)`.

```python
ks_rts = sk.KalmanSmoother(order=2, optimize_noise=True).fit(x, y)
lo, hi = ks_rts.confidence_interval(alpha=0.05)
```

---

## 7. Penalized B-Splines with Shape Constraints (`pspline`)

`PSplineSmoother` / `pspline_smooth` combines equidistant B-splines (`n_knots`, `degree`) with a difference penalty (`lam='gcv'` or `'aicc'` or float) and optional linear constraints enforced via SLSQP:
- `monotone='increasing'` or `'decreasing'`
- `non_negative=True`

```python
y_mono = 0.5 * x + rng.normal(0.0, 0.3, size=x.size)
y_fit_mono = sk.pspline_smooth(x, y_mono, n_knots=20, lam="gcv", monotone="increasing")
assert np.all(np.diff(y_fit_mono) >= -1e-9)
```

---

## 8. Pure NumPy/SciPy Wavelet Denoising (`wavelet`)

Implements exact orthonormal filter banks (`'haar'`, `'db2'`–`'db8'`, `'sym2'`–`'sym8'`, `'coif1'`–`'coif3'`) with both decimated **DWT** (`dwt_1d`/`idwt_1d`) and translation-invariant undecimated **SWT** (`swt_1d`/`iswt_1d`), supporting `'bayes'`, `'visu'`, `'sure'`, and `'minimax'` thresholds with `'soft'`, `'hard'`, or `'garrote'` shrinkage:

```python
y_wav = sk.wavelet_denoise(
    np.nan_to_num(y, nan=0.0), wavelet="sym4", transform="swt",
    threshold_rule="bayes", threshold_mode="soft",
)
```
