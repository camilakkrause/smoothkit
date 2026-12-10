# smoothkit

**smoothkit** is a comprehensive Python library for **data smoothing, denoising, and interpolation** that goes substantially beyond `numpy` and `scipy`. It offers both **SciPy-style functional APIs** and **scikit-learn-style estimator classes** (`fit`, `smooth`, `predict`, `derivative`, `get_params`, `set_params`) built strictly on `numpy` and `scipy`.

---

## Why `smoothkit`? (Comparison vs. NumPy / SciPy)

| Capability | `numpy` / `scipy` | `smoothkit` |
|---|---|---|
| **Savitzky-Golay** | Fixed uniform window (`scipy.signal.savgol_filter`) | **Adaptive** (`ICI`, `SURE`, `GCV`, `AICc`, `Curvature`, `SNR`), adaptive `(window, polyorder)`, **non-uniform `x`**, **NaN-aware**, **weighted**, **IRLS robust**, **2D rectangular/circular/adaptive** |
| **Penalized Smoothing** | Manual spline `splrep` | **Whittaker-Eilers** (O(n) banded Cholesky + GCV / V-curve / AICc), **Asymmetric baseline** (`AsLS`, `airPLS`, `quantile`), **2D Whittaker**, **P-splines** with monotonicity & non-negativity constraints |
| **Local Regression & Kernels** | Not in NumPy/SciPy | **1D & N-D LOESS** with robust iterations & confidence bands, **Kernel/Local-Polynomial Smoother** with LOOCV/GCV/Silverman/Scott & adaptive k-NN bandwidth |
| **Edge-Preserving & Time Series** | Basic median/Gaussian | **Total Variation Denoising** (O(n) exact Condat 1D + ADMM higher-order L1 trend filtering), **Bilateral** & **Non-Local Means 1D**, **Continuous-time Kalman/RTS** smoother with MLE noise tuning |
| **Wavelets** | Removed (`scipy.signal.cwt` deprecated) | Pure NumPy/SciPy **DWT & Undecimated SWT** (`haar`, `db2..db8`, `sym2..sym8`, `coif1..coif3`) with VisuShrink, SureShrink, BayesShrink, Minimax (`soft`, `hard`, `garrote`) |
| **Shape-Preserving & Rational Interp** | `PchipInterpolator`, `Akima1DInterpolator` | **Steffen** (strictly monotonic, zero overshoot), **Fritsch-Carlson**, **Modified Akima (`makima`)**, **Floater-Hormann** pole-free barycentric, **AAA** rational approximation with Froissart cleanup & pole/residue extraction |
| **Parametric, Tension & Spectral** | `CubicSpline` | **Catmull-Rom** (uniform/centripetal/chordal, 1D & ND), **Kochanek-Bartels (TCB)**, **C² Exponential Tension Splines**, **Windowed Sinc**, **Lanczos** |
| **Scattered N-D & Gap Filling** | `RBFInterpolator`, `griddata` | **Ordinary & Universal Kriging / GP** with REML/LML optimization & posterior std, **Moving Least Squares (MLS)**, **Polyharmonic Splines**, **GapFiller** (`whittaker`, `steffen`, `kalman`, `burg` AR, `ssa`) |
| **Auto-Tuning & Diagnostics** | Manual | **Noise estimators** (Gasser-Sroka-Jennen-Steinmetz, MAD, Rice, Wavelet), **GCV/AICc/SURE/V-curve/L-curve**, **Cross-validation**, **Residual diagnostics**, **Bootstrap confidence bands**, **Smoother comparison** |

---

## Installation

```bash
pip install smoothkit
```

With Matplotlib for running the example scripts:

```bash
pip install "smoothkit[examples]"
```

For local development and running the test suite:

```bash
pip install -e ".[dev]"
```

---

## Quickstart

### 1. Adaptive & Robust Savitzky-Golay
```python
import numpy as np
from smoothkit import AdaptiveSavitzkyGolay, adaptive_savgol, robust_savgol

rng = np.random.default_rng(42)
x = np.linspace(0, 10, 400)
y_true = np.exp(-((x - 3.0) / 0.15) ** 2) + 0.3 * np.sin(0.8 * x)
y = y_true + rng.normal(0, 0.08, size=x.size)

# Functional API: narrows window on the sharp peak, widens on smooth regions
y_hat = adaptive_savgol(x, y, min_window=5, max_window=61, polyorder=(2, 3, 4), method="ici")

# Estimator API with full diagnostics and confidence bands
sg = AdaptiveSavitzkyGolay(min_window=5, max_window=61, method="sure").fit(x, y)
lower, upper = sg.confidence_interval(alpha=0.05)
chosen_windows = sg.result_.params["window_lengths"]

# Outlier-resistant IRLS Savitzky-Golay
y_spikes = y.copy()
y_spikes[[50, 150, 280]] += 10.0
y_clean = robust_savgol(x, y_spikes, window_length=15, polyorder=3, loss="tukey")
```

### 2. Whittaker-Eilers, LOESS, TVD, Wavelets & Kalman
```python
from smoothkit import (
    whittaker_smooth, asymmetric_whittaker, loess, tv_denoise,
    wavelet_denoise, kalman_smooth, pspline_smooth
)

y_whit = whittaker_smooth(x, y, lam="gcv", order=2)
baseline = asymmetric_whittaker(x, y, lam=1e5, p=0.01, method="asls")
y_loess = loess(x, y, frac=0.15, degree=2)
y_tv = tv_denoise(y, lam="auto", order=1)
y_wav = wavelet_denoise(y, wavelet="sym4", transform="swt", threshold_rule="bayes")
y_kal = kalman_smooth(x, y, order=2)
y_ps = pspline_smooth(x, y, n_knots=30, monotone=None)
```

### 3. Advanced Interpolators & Gap Filling
```python
from smoothkit import (
    steffen_interp, aaa_interp, tension_spline_interp,
    KrigingInterpolator, fill_gaps
)

# Strictly monotonic cubic interpolation (zero overshoot)
y_steffen = steffen_interp(x[::10], y_true[::10], x)

# Rational AAA approximation
aaa = aaa_interp(x[::8], 1.0 / (1.0 + 25 * (x[::8] - 5.0) ** 2), x)

# Exponential tension spline
y_tens = tension_spline_interp(x[::10], y_true[::10], x, tension=5.0)

# Kriging with predictive uncertainty
krig = KrigingInterpolator(kernel="matern52", optimize_nugget=True).fit(x, y)
mean, std = krig.predict(x, return_std=True)

# Spectral / SSA gap filling
y_gapped = y_true.copy()
y_gapped[100:130] = np.nan
y_filled = fill_gaps(y_gapped, method="ssa")
```

### 4. Diagnostics & Benchmarking
```python
from smoothkit import estimate_noise, compare_smoothers, bootstrap_confidence_band, AdaptiveSavitzkyGolay, WhittakerSmoother

sigma_hat = estimate_noise(y, x)
report = compare_smoothers(
    x, y,
    {"AdaptiveSG": AdaptiveSavitzkyGolay(), "Whittaker": WhittakerSmoother()},
    y_true=y_true,
)
y_fit, lo, hi = bootstrap_confidence_band(AdaptiveSavitzkyGolay(), x, y, n_boot=100)
```

---

## Visual Comparison Example

Run [examples/savgol_comparison.py](examples/savgol_comparison.py) to compare `smoothkit.savgol` against `smoothkit.adaptive_savgol` (`SURE`, `ICI`, `GCV`) on a representative experimental spectrum and regenerate `examples/savgol_comparison.png`:

```bash
python examples/savgol_comparison.py
```

*(Once published to GitHub, you can embed the plot directly for both GitHub and PyPI using its `https://raw.githubusercontent.com/camilakkrause/smoothkit/main/examples/savgol_comparison.png` URL.)*

---

## Documentation

- [Documentation Home & Method Selection Guide](docs/index.md)
- [Getting Started & API Conventions](docs/getting-started.md)
- [Savitzky-Golay Suite (Standard, Adaptive, Robust & 2D)](docs/guide/savitzky-golay.md)
- [Modern Smoothers Guide (Whittaker, LOESS, Kernel, TVD, Bilateral, Kalman, P-Splines, Wavelets)](docs/guide/smoothers.md)
- [Advanced Interpolators & Gap Filling Guide](docs/guide/interpolators.md)
- [Auto-Tuning, Noise Estimation & Diagnostics Guide](docs/guide/diagnostics.md)
- [Complete API Reference](docs/api/reference.md)

