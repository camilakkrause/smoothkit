# Auto-Tuning, Noise Estimation & Diagnostics (`smoothkit.diagnostics`)

`smoothkit.diagnostics` provides standalone tools for estimating unknown noise variance, scoring models with analytical criteria or cross-validation, computing residual diagnostics, benchmarking competing smoothers, and constructing bootstrap confidence bands.

---

## 1. Noise Level Estimation (`estimate_noise`)

`estimate_noise(y, x=None, method='auto')` estimates the additive white-noise standard deviation $\hat{\sigma}$ directly from noisy data:

- **`'diff2'` / `'gsjs'`** *(selected by `'auto'` when $n \ge 4$)*: Gasser-Sroka-Jennen-Steinmetz (1986) normalized second-order pseudo-residuals—**unbiased on linear trends**, **exact on non-uniform `x`**, and robust to isolated outliers via MAD.
- **`'gsjs_rms'`**: RMS variant of GSJS pseudo-residuals.
- **`'diff1'` / `'mad'`**: MAD of first differences scaled by $1 / (\Phi^{-1}(0.75)\sqrt{2})$.
- **`'rice'`**: Rice (1979) first-difference RMS estimator.
- **`'wavelet'`**: Donoho-Johnstone finest-scale Haar detail MAD estimator.

```python
import numpy as np
import smoothkit as sk

rng = np.random.default_rng(1)
x = np.sort(rng.uniform(0.0, 10.0, 300))
y_true = 4.0 * x + np.sin(x)
y_noisy = y_true + rng.normal(0.0, 0.15, size=x.size)

sigma_gsjs = sk.estimate_noise(y_noisy, x=x, method="gsjs")
print(f"Estimated noise: {sigma_gsjs:.4f} (true 0.1500)")
```

---

## 2. Selection Criteria & Cross-Validation

- **`gcv_score(y, y_hat, edf, weights=None)`**: Generalized Cross-Validation $\frac{\text{WRSS}/n}{(1 - \text{edf}/n)^2}$.
- **`aicc_score(y, y_hat, edf, weights=None)`**: Hurvich-Simonoff-Tsai corrected AIC.
- **`sure_score(y, y_hat, edf, sigma)`**: Stein's Unbiased Risk Estimate for known $\sigma$.
- **`vcurve_select(lambdas, fidelities, roughnesses)`**: Eilers V-curve minimum step distance in $(\log \text{fidelity}, \log \text{roughness})$ space.
- **`lcurve_corner(fidelities, roughnesses)`**: Discrete Menger curvature corner on the log-log L-curve.
- **`cross_validate(estimator_cls, x, y, param_grid, cv=5, metric='rmse')`**: K-fold or leave-one-out (`cv='loo'`) grid search for any `smoothkit` smoother or interpolator.

```python
cv_out = sk.cross_validate(
    sk.SavitzkyGolay,
    x[:80],
    y_noisy[:80],
    {"window_length": [7, 13, 21], "polyorder": [2, 3]},
    cv=4,
)
print("Best SG params:", cv_out["best_params"], "CV RMSE:", round(cv_out["best_score"], 4))
```

---

## 3. Metrics, Residual Diagnostics & Benchmarking

- Error & signal metrics (all `NaN`-safe on common finite entries): `rmse`, `mae`, `r2_score`, `snr_db`.
- Regularity & autocorrelation: `roughness(y, x=None, order=2)` ($\|D_d y\|_2^2$), `durbin_watson(residuals)` ($\approx 2.0$ for white-noise residuals; $< 1.5$ indicates under-smoothing / remaining structure).
- **`residual_diagnostics(y, y_smooth, x=None, edf=None)`**: returns `rmse`, `mae`, `residual_std`, `estimated_noise`, `durbin_watson`, `lag1_autocorr`, `roughness`, plus `edf`, `gcv`, `aicc` if `edf` is provided.
- **`compare_smoothers(x, y, smoothers, y_true=None)`**: fits a dictionary of named smoothers, times each one, computes all diagnostics (plus `true_rmse`, `true_mae`, `true_max_error`, `true_snr_db` when `y_true` is supplied), and returns rows sorted by best performance.

```python
report = sk.compare_smoothers(
    x,
    y_noisy,
    {
        "FixedSG": sk.SavitzkyGolay(window_length=15, polyorder=3),
        "AdaptiveSG": sk.AdaptiveSavitzkyGolay(method="ici"),
        "Whittaker": sk.WhittakerSmoother(lam="gcv"),
    },
    y_true=y_true,
)
for row in report:
    print(row["name"], "RMSE:", round(row["true_rmse"], 4), "DW:", round(row["durbin_watson"], 2))
```

---

## 4. Analytical & Bootstrap Confidence Bands

Every smoother that computes hat leverages or posterior variance exposes analytical bands via `smoother.confidence_interval(alpha=0.05)` (or `result.confidence_band(alpha=0.05)`).

For nonlinear or iterative smoothers—or heteroscedastic errors—use `bootstrap_confidence_band(smoother, x, y, n_boot=200, alpha=0.05, method='wild')`:
- `'wild'`: Rademacher wild bootstrap ($v_i \in \{-1, +1\}$), preserving heteroscedasticity.
- `'residual'`: resampled centered residuals.

```python
y_hat, lo, hi = sk.bootstrap_confidence_band(
    sk.WhittakerSmoother(lam="gcv"), x[:100], y_noisy[:100], n_boot=30, method="wild", random_state=42
)
assert np.all(hi >= lo)
```
