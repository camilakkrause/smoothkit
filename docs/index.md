# smoothkit Documentation

**`smoothkit`** is a comprehensive Python library for **data smoothing, denoising, and interpolation** designed to fill the gaps left by `numpy` and `scipy`. It pairs clean, SciPy-style functional helpers with scikit-learn-style estimator classes (`fit`, `smooth`, `predict`, `derivative`, `get_params`, `set_params`, `confidence_interval`).

---

## Design Principles

1. **Dual API**: Every algorithm is exposed both as a stateless convenience function (e.g. `adaptive_savgol(...)`, `whittaker_smooth(...)`, `steffen_interp(...)`) and as a stateful estimator class (`AdaptiveSavitzkyGolay`, `WhittakerSmoother`, `SteffenInterpolator`).
2. **Non-Uniform, Weighted & `NaN`-Safe by Default**: 1D smoothers accept either `func(y)` or `func(x, y)` (sorted or unsorted), respect non-negative `weights`, and handle `NaN`/`Inf` gaps cleanly without mutating caller arrays.
3. **Rich Diagnostics (`return_result=True`)**: Passing `return_result=True` to any smoother function (or reading `.result_` on any fitted estimator) returns a [`SmoothingResult`](api/reference.md#smoothingresult) with `y_smooth`, `x`, `residuals`, `std_err`, `edf`, `sigma`, `params`, `metadata`, and `.confidence_band(alpha)`.
4. **Zero Heavy Dependencies**: Built strictly on `numpy >= 1.23` and `scipy >= 1.10`.

```python
import numpy as np
import smoothkit as sk

x = np.linspace(0.0, 6.0, 120)
y = np.sin(x) + 0.05 * np.random.default_rng(0).normal(size=x.size)
y_hat = sk.adaptive_savgol(x, y, method="ici")
assert y_hat.shape == y.shape
```

---

## Which Method Should I Choose?

### Smoothing & Denoising

| Scenario | Recommended Tool | Why |
|---|---|---|
| Signal with **sharp peaks + flat noisy regions** | `AdaptiveSavitzkyGolay` (`adaptive_savgol`) | Pointwise ICI/SURE/GCV window adaptation keeps narrow peaks sharp and smooths flat regions aggressively |
| Standard polynomial smoothing on **non-uniform `x`**, `NaN`s, or weights | `SavitzkyGolay` (`savgol`) | Exact weighted local polynomial regression; matches `scipy.signal.savgol_filter` on uniform grids |
| Signal with **gross spikes / impulse outliers** | `RobustSavitzkyGolay` (`robust_savgol`) or `LOESS` | IRLS Tukey/Huber weights ignore corrupted points |
| **Fast general-purpose 1D smoothing** with automatic regularization | `WhittakerSmoother` (`whittaker_smooth`) | $O(n)$ banded Cholesky + exact Takahashi trace GCV/V-curve/AICc; fills `NaN`s natively |
| **Chromatography / spectroscopy baseline** under positive peaks | `AsymmetricWhittaker` (`asymmetric_whittaker`) | `asls`, `airpls`, and `quantile` asymmetric penalties track the lower envelope |
| **Piecewise-constant jumps** (step edges) | `TotalVariationDenoiser` (`tv_denoise`, `order=1`) or `BilateralFilter` | Exact $O(n)$ Condat TVD preserves step edges without ringing |
| **Piecewise-linear ramps with sharp kinks** | `TotalVariationDenoiser` (`order=2`) | Banded-Cholesky ADMM L1 trend filtering |
| **State-space time series** with irregular intervals, missing chunks & velocity/acceleration | `KalmanSmoother` (`kalman_smooth`) | Continuous-time integrated Wiener filter + RTS smoother with MLE noise tuning & gap uncertainty |
| **Monotonic or non-negative smooth curves** | `PSplineSmoother` (`monotone='increasing'`, `non_negative=True`) | Penalized B-splines with exact linear shape constraints |
| **Multi-scale chirps / transient bursts** | `WaveletDenoiser` (`wavelet_denoise`, `transform='swt'`) | Translation-invariant undecimated SWT with BayesShrink/SureShrink/VisuShrink |
| **2D gridded surfaces & images** | `SavitzkyGolay2D` or `WhittakerSmoother2D` | Exact 2D partial derivatives, adaptive 2D ICI, and Kronecker 2D NaN inpainting |
| **Scattered N-D noisy observations** | `LOESS` or `KrigingInterpolator(optimize_nugget=True)` | Local polynomial regression or GP regression in arbitrary dimensions |

### Interpolation & Gap Filling

| Scenario | Recommended Tool | Why |
|---|---|---|
| **Monotonic / step-like curves** with zero overshoot | `SteffenInterpolator` (`steffen_interp`) or `FritschCarlsonInterpolator` | Strictly preserves monotonicity on every interval |
| **Smooth curves without flat-region ringing** | `ModifiedAkimaInterpolator` (`makima_interp`) | Suppresses classic Akima & cubic-spline overshoot near flat regions |
| **Smooth analytic curves on equispaced nodes** (immune to Runge) | `FloaterHormannInterpolator` (`floater_hormann_interp`) | Pole-free barycentric rational interpolation with $O(h^{d+1})$ accuracy |
| **Rational functions, meromorphic signals, or pole finding** | `AAAInterpolator` (`aaa_interp`) | Adaptive Loewner SVD with Froissart doublet cleanup and `.poles()`/`.residues()`/`.zeros()` |
| **Tightness / corner / overshoot artistic control** | `KochanekBartelsInterpolator` or `CatmullRomInterpolator` | TCB parameters or centripetal/chordal 1D & parametric N-D curves |
| **Tunable stiffness between cubic spline and piecewise linear** | `TensionSplineInterpolator` (`tension_spline_interp`) | Overflow-safe $C^2$ exponential tension spline |
| **Bandlimited uniformly sampled signals** | `SincInterpolator` or `LanczosInterpolator` | Windowed sinc (`blackman`, `kaiser`, etc.) and fast $2a$-tap Lanczos |
| **Scattered N-D interpolation with uncertainty** | `KrigingInterpolator` (`kriging_interp`) | REML/LML GP with `return_std=True` |
| **Polynomial-exact scattered N-D or thin-plate splines** | `MovingLeastSquares` or `PolyharmonicSpline` | Exact degree-$p$ reproduction and $r^2 \ln r$ thin-plate splines |
| **Filling oscillatory `NaN` gaps** | `GapFiller` (`method='burg'` or `'ssa'`) | Spectral AR forecasting and iterative SSA reconstruct missing periodic cycles |

---

## Navigation

- [Getting Started & API Conventions](getting-started.md)
- [Savitzky-Golay Suite Guide](guide/savitzky-golay.md)
- [Modern Smoothers Guide](guide/smoothers.md)
- [Advanced Interpolators & Gap Filling Guide](guide/interpolators.md)
- [Diagnostics & Auto-Tuning Guide](guide/diagnostics.md)
- [Complete API Reference](api/reference.md)
