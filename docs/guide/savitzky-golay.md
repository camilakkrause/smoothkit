# Savitzky-Golay Filter Suite (`smoothkit.savgol`)

Unlike `scipy.signal.savgol_filter`—which only supports fixed odd integer windows on uniform, complete, unweighted 1D arrays—`smoothkit.savgol` provides **non-uniform**, **weighted**, **NaN-aware**, **adaptive**, **outlier-resistant**, and **2D** Savitzky-Golay filtering.

---

## 1. Standard & Non-Uniform Savitzky-Golay (`SavitzkyGolay` / `savgol`)

Fits a local weighted polynomial of degree `polyorder` around each point $x_i$:
- On **uniform, complete, unweighted** grids, `savgol` takes a fast vectorized FIR convolution path matching `scipy.signal.savgol_filter` to machine precision (including exact boundary polynomials when `mode='interp'`).
- On **non-uniform `x`**, **`NaN` gaps**, **custom `weights`**, or **physical `window_radius`**, `savgol` automatically uses sorted $k$-nearest or radius neighborhoods with exact weighted SVD local polynomial fits, computing exact hat leverages $H_{ii}$ and pointwise variance factors $\sum_j c_j^2$.

```python
import numpy as np
import smoothkit as sk

rng = np.random.default_rng(10)
x = np.sort(rng.uniform(0.0, 5.0, 80))
y = np.sin(2.0 * x) + 0.05 * rng.normal(size=x.size)
y[[12, 35, 60]] = np.nan

sg = sk.SavitzkyGolay(window_length=11, polyorder=3, kernel="tricube").fit(x, y)
y_smooth = sg.y_smooth_
dy_dx = sk.savgol(x, y, window_length=11, polyorder=3, deriv=1, kernel="tricube")
y_radius = sk.savgol(x, y, window_radius=0.45, polyorder=2)
```

---

## 2. Adaptive Savitzky-Golay (`AdaptiveSavitzkyGolay` / `adaptive_savgol`)

A fixed window faces a fundamental bias-variance tradeoff: a narrow window leaves noise on flat regions, while a wide window clips narrow peaks. `AdaptiveSavitzkyGolay` resolves this by selecting the optimal window length (and optionally polynomial order) automatically.

### Adaptation Criteria (`method=...`)

| `method` | Mechanism | Best For |
|---|---|---|
| `'ici'` *(default)* | **Katkovnik / Lepski Intersection of Confidence Intervals**: sweeps candidate windows $W_0 < W_1 < \dots$ (decreasing variance $\sigma \sqrt{v_k(i)}$) and picks the largest window whose confidence interval $[\hat{y}_k - \Gamma \text{SE}_k, \hat{y}_k + \Gamma \text{SE}_k]$ still intersects all smaller windows. | Sharp peaks + flat baselines; works directly on derivatives (`deriv > 0`) too! |
| `'sure'` | **Krishnan-Seelamantula Stein's Unbiased Risk Estimate**: minimizes locally smoothed pointwise SURE $(\hat{y}_k - y)^2 + 2\hat{\sigma}^2 h_k - \hat{\sigma}^2$. | Optimal MSE tuning across smooth & peaked features |
| `'gcv'` | **Generalized Cross-Validation**: minimizes local or global $\text{MSE} / (1 - h_k)^2$. | When noise level $\sigma$ is unknown or heteroscedastic |
| `'aicc'` | **Corrected AIC**: Hurvich-Simonoff-Tsai criterion guarding against undersmoothing on small windows. | Short or medium signals |
| `'curvature'` | **Fan-Gijbels Plug-in**: estimates higher-order pilot derivative $y^{(q)}$ and sets $W^*(i) \propto (\hat{\sigma}^2 / (|y^{(q)}(i)|^2 + \epsilon))^{1/(2q+1)}$. | Smoothly varying frequency chirps |
| `'snr'` | **Local SNR Scaling**: maps local signal-to-noise ratio monotonically between `min_window` and `max_window`. | Fast intuitive adaptation |

### Joint Adaptive Window + Polynomial Order
Pass a sequence of degrees such as `polyorder=(2, 3, 4)` to let `AdaptiveSavitzkyGolay` pick both the best local window **and** the best local polynomial degree at every point:

```python
x = np.linspace(0.0, 10.0, 401)
y_true = 2.5 * np.exp(-((x - 2.0) / 0.10) ** 2) + 0.2 * np.sin(0.5 * x)
y_noisy = y_true + np.random.default_rng(42).normal(0.0, 0.08, size=x.size)

res = sk.adaptive_savgol(
    x, y_noisy,
    min_window=5,
    max_window=55,
    polyorder=(2, 3, 4),
    method="ici",
    gamma=1.6,
    smooth_windows=True,
    return_result=True,
)
print("Mean window near peak:", np.mean(res.params["window_lengths"][np.abs(x - 2.0) < 0.15]))
print("Mean window on flat:", np.mean(res.params["window_lengths"][(x > 4.0) & (x < 6.0)]))
```

### Tuning Tips
- **`gamma`** (for `'ici'`, default `1.6`): decrease toward `1.2` if peaks are slightly clipped; increase toward `2.2`–`2.5` for extra-smooth baselines.
- **`smooth_windows=True`** *(default)*: blends adjacent candidate estimates smoothly to eliminate staircase transitions where window size changes.
- **`adaptation='global'`**: selects one single best `(window_length, polyorder)` across the entire signal via global SURE, GCV, or AICc.
- **`robust=True`**: runs a quick Tukey biweight outlier rejection pass before window adaptation.

---

## 3. Outlier-Resistant Savitzky-Golay (`RobustSavitzkyGolay` / `robust_savgol`)

Standard least squares fails badly when data contains spikes or glitches. `RobustSavitzkyGolay` initializes residuals against a short running median (so massive isolated spikes do not corrupt iteration 0) and runs Iteratively Reweighted Least Squares (IRLS) with M-estimator losses:
- `'tukey'` *(default, $c=4.685$)*: completely zeroes extreme outliers (`|r| > c * s`).
- `'huber'` *($c=1.345$)*: convex $L_1$-tail down-weighting.
- `'cauchy'` *($c=2.385$)* and `'welsch'` *($c=2.985$)*.

Combine `adaptive=True` with `RobustSavitzkyGolay` to simultaneously reject spikes and adapt window widths:

```python
y_spikes = y_noisy.copy()
y_spikes[[50, 150, 280]] += 12.0

y_rob = sk.robust_savgol(x, y_spikes, window_length=9, polyorder=3, loss="tukey")
y_rob_adapt = sk.robust_savgol(
    x, y_spikes, loss="huber", adaptive=True, adaptive_kwargs={"min_window": 5, "max_window": 45}
)
assert sk.rmse(y_true, y_rob) < 0.12 and sk.rmse(y_true, y_rob_adapt) < 0.12
```

---

## 4. 2D Savitzky-Golay (`SavitzkyGolay2D` / `savgol_2d`)

Fits total-degree bivariate polynomials $\sum_{i+j \le p} c_{ij} u^i v^j$ over rectangular or circular windows, supporting exact partial derivatives `deriv=(dy, dx)`, `NaN` holes, custom weights, non-uniform `(x, y)` axes, and pointwise 2D adaptive ICI (`adaptive=True`):

```python
gx = np.linspace(-2.0, 2.0, 31)
gy = np.linspace(-1.5, 1.5, 25)
X, Y = np.meshgrid(gx, gy)
Z = np.sin(X) * np.cos(Y) + 0.05 * np.random.default_rng(7).normal(size=X.shape)

Z_smooth = sk.savgol_2d(Z, x=gx, y=gy, window_size=7, polyorder=3, support="circle")
dZ_dx = sk.savgol_2d(Z, x=gx, y=gy, window_size=7, polyorder=3, deriv=(0, 1))
Z_adapt = sk.savgol_2d(Z, x=gx, y=gy, polyorder=2, adaptive=True, min_window=5, max_window=11)
```
