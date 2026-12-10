# Complete API Reference

This reference documents all 89 public symbols exported at the top level of `smoothkit` (as well as their submodules).

---

## Core & Base Containers (`smoothkit.base`)

### `SmoothingResult`
Dataclass returned by smoothers when `return_result=True` and stored at `estimator.result_`.
- **Fields**:
  - `y_smooth: np.ndarray` — smoothed signal or derivative array.
  - `x: np.ndarray` — coordinates (restored to caller ordering if unsorted).
  - `residuals: np.ndarray` — `y - y_smooth` (or `NaN`s when `deriv > 0`).
  - `std_err: Optional[np.ndarray] = None` — pointwise standard errors.
  - `edf: Optional[float] = None` — effective degrees of freedom ($\operatorname{tr}(H)$).
  - `sigma: Optional[float] = None` — estimated or supplied noise standard deviation.
  - `params: Dict[str, Any]` — fitted/selected hyperparameters (e.g., `window_lengths`, `polyorders`, `lam`).
  - `metadata: Dict[str, Any]` — auxiliary diagnostics (e.g., `robust_weights`, `n_iter`, `thresholds`, `states`).
- **Methods**:
  - `confidence_band(alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]` — pointwise `(lower, upper)` normal-quantile bands.

### `BaseEstimator`
Scikit-learn-compatible parameter inspection mixin.
- `get_params(deep: bool = True) -> dict`
- `set_params(**params) -> self`

### `BaseSmoother(BaseEstimator, ABC)`
- `fit(x_or_y, y=None, *, weights=None) -> self`
- `smooth(x_or_y, y=None, *, weights=None) -> np.ndarray`
- `predict(x_new) -> np.ndarray`
- `derivative(x_new=None, order: int = 1) -> np.ndarray`
- `confidence_interval(alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]`
- **Fitted attributes**: `x_`, `y_`, `y_smooth_`, `result_`.

### `BaseInterpolator(BaseEstimator, ABC)`
- `fit(x, y, **kwargs) -> self`
- `predict(x_new) -> np.ndarray` / `__call__(x_new) -> np.ndarray`
- `derivative(x_new, order: int = 1) -> np.ndarray`
- `integrate(a: float, b: float) -> float`

---

## Savitzky-Golay Suite (`smoothkit.savgol`)

| Class / Function | Key Parameters & Defaults |
|---|---|
| `SavitzkyGolay` / `savgol` | `window_length=11, polyorder=3, deriv=0, mode='interp', kernel='uniform', window_radius=None, cval=0.0` (+ `weights=None, return_result=False` on `savgol`) |
| `AdaptiveSavitzkyGolay` / `adaptive_savgol` | `min_window=5, max_window=None, window_step=2, window_grid='auto', polyorder=3, method='ici', adaptation='local', gamma=1.6, deriv=0, kernel='uniform', mode='interp', sigma=None, smooth_windows=True, robust=False` |
| `RobustSavitzkyGolay` / `robust_savgol` | `window_length=11, polyorder=3, loss='tukey', c=None, max_iter=10, tol=1e-4, deriv=0, mode='interp', kernel='uniform', adaptive=False, adaptive_kwargs=None` |
| `SavitzkyGolay2D` / `savgol_2d` | `window_size=7, polyorder=3, deriv=(0, 0), support='rectangle', mode='interp', adaptive=False, min_window=5, max_window=15, gamma=2.5` (`.fit(z, *, x=None, y=None, weights=None)`) |

---

## Modern Smoothers (`smoothkit.smoothers`)

| Class / Function | Key Parameters & Defaults |
|---|---|
| `WhittakerSmoother` / `whittaker_smooth` | `lam='gcv', order=2, lam_grid=(1e-2, 1e8, 41)` |
| `AsymmetricWhittaker` / `asymmetric_whittaker` | `lam=1e5, order=2, p=0.01, method='asls', max_iter=50, tol=1e-5` |
| `WhittakerSmoother2D` / `whittaker_2d` | `lam=10.0, order=2` (accepts scalar or `(y, x)` tuples; `.fit(z, *, x=None, y=None, weights=None)`) |
| `LOESS` / `loess` | `frac=0.25, degree=1, kernel='tricube', robust_iters=3, scale_features=True` (1D & N-D) |
| `KernelSmoother` / `kernel_smooth` | `bandwidth='loocv', degree=1, kernel='gaussian', adaptive_knn=None` |
| `TotalVariationDenoiser` / `tv_denoise` | `lam=1.0, order=1, method='auto', rho=None, max_iter=1000, tol=1e-6` |
| `condat_tvd_1d(y, lam)` | Direct $O(n)$ 1D total variation denoiser |
| `BilateralFilter` / `bilateral_filter` | `sigma_spatial=3.0, sigma_range=None, window_radius=None, n_iter=1` |
| `NonLocalMeans1D` / `nlm_filter` | `patch_radius=3, search_radius=15, h=None` |
| `KalmanSmoother` / `kalman_smooth` | `order=2, process_noise=None, measurement_noise=None, optimize_noise=True` |
| `PSplineSmoother` / `pspline_smooth` | `n_knots=25, degree=3, diff_order=2, lam='gcv', monotone=None, non_negative=False` |
| `WaveletDenoiser` / `wavelet_denoise` | `wavelet='sym4', level=None, transform='swt', threshold_rule='bayes', threshold_mode='soft', sigma=None` |
| `dwt_1d` / `idwt_1d` | `(y, wavelet='sym4', level=None)` / `(coeffs, wavelet='sym4', orig_len=None)` |
| `swt_1d` / `iswt_1d` | `(y, wavelet='sym4', level=None)` / `(coeffs, wavelet='sym4', slice_info=None)` |

---

## Advanced Interpolators (`smoothkit.interpolators`)

| Class / Function | Key Parameters & Defaults | Extra Methods |
|---|---|---|
| `SteffenInterpolator` / `steffen_interp` | `extrapolate='clamp'` | `derivative`, `integrate` |
| `FritschCarlsonInterpolator` / `fritsch_carlson_interp` | `extrapolate='clamp'` | `derivative`, `integrate` |
| `ModifiedAkimaInterpolator` / `makima_interp` | `extrapolate='clamp'` | `derivative`, `integrate` |
| `FloaterHormannInterpolator` / `floater_hormann_interp` | `order=3, extrapolate=True` | analytical 1st/2nd `derivative` |
| `AAAInterpolator` / `aaa_interp` | `tol=1e-13, max_terms=100, cleanup=True, cleanup_tol=1e-13` | `poles()`, `residues()`, `zeros()`, `derivative` |
| `CatmullRomInterpolator` / `catmull_rom_interp` | `alpha=0.5, extrapolate='clamp'` | 1D & parametric N-D |
| `KochanekBartelsInterpolator` / `kochanek_bartels_interp` | `tension=0.0, continuity=0.0, bias=0.0, extrapolate='clamp'` | `derivative`, `integrate` |
| `TensionSplineInterpolator` / `tension_spline_interp` | `tension=1.0, bc_type='natural', bc_values=None, extrapolate='linear'` | analytical `derivative`, `integrate` |
| `SincInterpolator` / `sinc_interp` | `window='blackman', radius=None, kaiser_beta=8.0, normalize=True` | uniform `x` |
| `LanczosInterpolator` / `lanczos_interp` | `a=3, normalize=True, boundary='reflect'` | uniform `x` |
| `KrigingInterpolator` / `kriging_interp` | `kernel='matern52', length_scale=None, signal_variance=None, nugget=1e-10, trend='constant', optimize=True, optimize_nugget=False, alpha_rq=1.0` | `predict(x_new, return_std=...)` |
| `MovingLeastSquares` / `mls_interp` | `degree=2, radius=None, k_neighbors=None, kernel='wendland', eps=1e-12` | 1D & N-D scattered |
| `PolyharmonicSpline` / `polyharmonic_interp` | `order=2, smoothing=0.0` | 1D & N-D scattered |
| `GapFiller` / `fill_gaps` | `method='whittaker', lam='gcv', order=2, ar_order=16, window_length=None, rank=None` | `fit`, `fit_transform` |

---

## Diagnostics (`smoothkit.diagnostics`)

- `estimate_noise(y, x=None, method='auto') -> float`
- `gcv_score(y, y_hat, edf, weights=None) -> float`
- `aicc_score(y, y_hat, edf, weights=None) -> float`
- `sure_score(y, y_hat, edf, sigma) -> float`
- `vcurve_select(lambdas, fidelities, roughnesses) -> tuple[float, int]`
- `lcurve_corner(fidelities, roughnesses) -> int`
- `cross_validate(estimator_cls, x, y, param_grid, *, cv=5, metric='rmse', random_state=42) -> dict`
- `rmse(y_true, y_pred) -> float`
- `mae(y_true, y_pred) -> float`
- `r2_score(y_true, y_pred) -> float`
- `snr_db(y_true, y_est) -> float`
- `roughness(y, x=None, order=2) -> float`
- `durbin_watson(residuals) -> float`
- `residual_diagnostics(y, y_smooth, x=None, edf=None) -> dict[str, float]`
- `compare_smoothers(x, y, smoothers, *, y_true=None) -> list[dict]`
- `bootstrap_confidence_band(smoother, x, y=None, *, n_boot=200, alpha=0.05, method='wild', random_state=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]`

```python
import smoothkit as sk
assert len(sk.__all__) == 89
```
