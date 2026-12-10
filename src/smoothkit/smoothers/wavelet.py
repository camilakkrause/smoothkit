"""Pure NumPy/SciPy Wavelet Transforms (DWT, SWT) and Wavelet Denoising."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Tuple, Union

import numpy as np

from ..base import BaseSmoother, SmoothingResult
from ..diagnostics.noise import estimate_noise

# Orthonormal scaling (lowpass decomposition) filter banks (sum = sqrt(2), ||h||_2 = 1)
_WAVELET_FILTERS: Dict[str, np.ndarray] = {
    "haar": np.array([1.0, 1.0], dtype=np.float64) / np.sqrt(2.0),
    "db2": np.array([
        0.4829629131445341, 0.8365163037378079,
        0.2241438680420134, -0.1294095225512604,
    ], dtype=np.float64),
    "db3": np.array([
        0.3326705529500826, 0.8068915093110925, 0.4598775021184915,
        -0.1350110200102546, -0.0854412738820267, 0.0352262918857096,
    ], dtype=np.float64),
    "db4": np.array([
        0.2303778133088965, 0.7148465705529157, 0.6308807679298589,
        -0.0279837694168599, -0.1870348117190931, 0.0308413818355607,
        0.0328830116668852, -0.0105974017850690,
    ], dtype=np.float64),
    "db6": np.array([
        0.1115407433501095, 0.4946238903984533, 0.7511339080210959,
        0.3152503517091982, -0.2262646939654400, -0.1297668675672625,
        0.0975016055873225, 0.0275228655303053, -0.0315820393174862,
        0.0005538422011614, 0.0047772575109455, -0.0010773010853085,
    ], dtype=np.float64),
    "db8": np.array([
        0.0544158422431049, 0.3128715909143031, 0.6756307362972904,
        0.5853546836541907, -0.0158291052563816, -0.2840155429615709,
        0.0004724845739124, 0.1287474266204837, -0.0173693010018083,
        -0.0440882539307952, 0.0139810279173995, 0.0087460940474061,
        -0.0048703529934518, -0.0003917403733770, 0.0006754494064506,
        -0.0001174767841248,
    ], dtype=np.float64),
    "sym4": np.array([
        -0.0757657147892733, -0.0296355276459985, 0.4976186676320154,
        0.8037387518059161, 0.2978577956052774, -0.0992195435768472,
        -0.0126039672620378, 0.0322231006040427,
    ], dtype=np.float64),
    "sym6": np.array([
        0.0154041093270274, 0.0034907120842175, -0.1179901111481906,
        -0.0483117425856330, 0.4910559419267466, 0.7876411410301940,
        0.3379294217276218, -0.0726375227864625, -0.0210602925123006,
        0.0447249017706658, 0.0017677118642428, -0.0078007083250341,
    ], dtype=np.float64),
    "sym8": np.array([
        -0.0033824159510061, -0.0005421323317911, 0.0316950878114930,
        0.0076074873249176, -0.1432942383508097, -0.0612733590676585,
        0.4813596512583722, 0.7771857517005235, 0.3644418948353314,
        -0.0519458381077090, -0.0272190299170560, 0.0491371796736075,
        0.0038087520138906, -0.0149522583370482, -0.0003029205147214,
        0.0018899503327595,
    ], dtype=np.float64),
    "coif1": np.array([
        -0.0156557281354645, -0.0727326195128539, 0.3848648468642029,
        0.8525720202122554, 0.3378976624578093, -0.0727326195128539,
    ], dtype=np.float64),
    "coif2": np.array([
        -0.0007205494453645, -0.0018232088707030, 0.0056114348193944,
        0.0236801719463341, -0.0594344186464569, -0.0764885990783113,
        0.4170051844216925, 0.8127236354496061, 0.3861100668229922,
        -0.0673725547219630, -0.0414649367819592, 0.0163873364635221,
    ], dtype=np.float64),
    "coif3": np.array([
        -0.0000345997731973, -0.0000709833025064, 0.0004662169598204,
        0.0011175187708306, -0.0025745176881368, -0.0090079761367306,
        0.0158805448636695, 0.0345550275732977, -0.0823019271062998,
        -0.0717998216191548, 0.4284834763773700, 0.7937772226260872,
        0.4051769024091182, -0.0611233900029726, -0.0657719112814694,
        0.0234526961420772, 0.0077825964256727, -0.0037935128643808,
    ], dtype=np.float64),
}
_WAVELET_FILTERS["db1"] = _WAVELET_FILTERS["haar"]
_WAVELET_FILTERS["sym2"] = _WAVELET_FILTERS["db2"]


def get_wavelet_filters(wavelet: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return orthonormal `(h0_lowpass, h1_highpass)` filter pair for `wavelet`."""
    key = wavelet.lower()
    if key not in _WAVELET_FILTERS:
        raise ValueError(
            f"Unknown wavelet {wavelet!r}. Available: {sorted(_WAVELET_FILTERS)}."
        )
    h0 = _WAVELET_FILTERS[key]
    m = h0.size
    signs = np.array([(-1.0) ** k for k in range(m)], dtype=np.float64)
    h1 = signs * h0[::-1]
    return h0, h1


def dwt_1d(
    y: np.ndarray,
    wavelet: str = "sym4",
    level: Optional[int] = None,
) -> Tuple[List[np.ndarray], int]:
    """Orthogonal periodized 1D Discrete Wavelet Transform (with symmetric edge padding).

    Returns `(coeffs, orig_len)` where `coeffs = [cA_L, cD_L, ..., cD_1]`.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    orig_len = y_arr.size
    h0, h1 = get_wavelet_filters(wavelet)
    if orig_len < 2:
        return [y_arr.copy()], orig_len

    max_lvl = max(1, int(np.floor(np.log2(orig_len))))
    lvl = min(max_lvl, level) if level is not None else min(max_lvl, 6)
    lvl = max(1, lvl)

    mult = 2 ** lvl
    # Pad symmetrically to a multiple of 2^lvl so edges stay smooth and transform is exact
    rem = orig_len % mult
    pad_right = (mult - rem) if rem != 0 else 0
    if pad_right > 0:
        y_pad = np.pad(y_arr, (0, pad_right), mode="symmetric" if orig_len >= pad_right else "edge")
    else:
        y_pad = y_arr.copy()

    details: List[np.ndarray] = []
    a = y_pad
    m = h0.size
    for _ in range(lvl):
        a_next = np.zeros(a.size // 2, dtype=np.float64)
        d_next = np.zeros(a.size // 2, dtype=np.float64)
        for k in range(m):
            shifted = np.roll(a, -k)[::2]
            a_next += h0[k] * shifted
            d_next += h1[k] * shifted
        details.append(d_next)
        a = a_next

    coeffs = [a] + details[::-1]
    return coeffs, orig_len


def idwt_1d(
    coeffs: List[np.ndarray],
    wavelet: str = "sym4",
    orig_len: Optional[int] = None,
) -> np.ndarray:
    """Inverse 1D Discrete Wavelet Transform matching `dwt_1d`."""
    if len(coeffs) == 1:
        out = coeffs[0].copy()
        return out[:orig_len] if orig_len is not None else out

    h0, h1 = get_wavelet_filters(wavelet)
    m = h0.size
    a = coeffs[0].copy()
    for d in coeffs[1:]:
        n_cur = a.size * 2
        a_up = np.zeros(n_cur, dtype=np.float64)
        d_up = np.zeros(n_cur, dtype=np.float64)
        a_up[::2] = a
        d_up[::2] = d
        a_prev = np.zeros(n_cur, dtype=np.float64)
        for k in range(m):
            a_prev += h0[k] * np.roll(a_up, k) + h1[k] * np.roll(d_up, k)
        a = a_prev

    return a[:orig_len] if orig_len is not None else a


def swt_1d(
    y: np.ndarray,
    wavelet: str = "sym4",
    level: Optional[int] = None,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Tuple[int, int]]:
    """Undecimated Stationary Wavelet Transform (a trous algorithm).

    Returns `(coeffs, slice_info)` where `coeffs` is a list of `(cA_j, cD_j)` from
    level `1` (finest) to `level` (coarsest). At every level, `Var(cD_j) == sigma^2`
    for white noise of std `sigma`.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    orig_len = y_arr.size
    h0, h1 = get_wavelet_filters(wavelet)
    if orig_len < 2:
        return [(y_arr.copy(), np.zeros_like(y_arr))], (0, orig_len)

    max_lvl = max(1, int(np.floor(np.log2(orig_len))))
    lvl = min(max_lvl, level) if level is not None else min(max_lvl, 5)
    lvl = max(1, lvl)

    mult = 2 ** lvl
    # Pad symmetrically on both sides to absorb edge wrap cleanly and make length divisible by 2^lvl
    edge_pad = min(orig_len, h0.size * 2)
    n_target = int(np.ceil((orig_len + 2 * edge_pad) / mult) * mult)
    pad_left = edge_pad
    pad_right = n_target - orig_len - pad_left
    y_pad = np.pad(y_arr, (pad_left, pad_right), mode="reflect")

    m = h0.size
    a = y_pad
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for j in range(lvl):
        step = 1 << j
        a_next = np.zeros_like(a)
        d_next = np.zeros_like(a)
        for k in range(m):
            shifted = np.roll(a, -k * step)
            a_next += h0[k] * shifted
            d_next += h1[k] * shifted
        out.append((a_next, d_next))
        a = a_next

    return out, (pad_left, orig_len)


def iswt_1d(
    coeffs: List[Tuple[np.ndarray, np.ndarray]],
    wavelet: str = "sym4",
    slice_info: Optional[Union[int, Tuple[int, int]]] = None,
) -> np.ndarray:
    """Inverse Stationary Wavelet Transform matching `swt_1d`."""
    if len(coeffs) == 1 and coeffs[0][0].size < 2:
        return coeffs[0][0].copy()
    h0, h1 = get_wavelet_filters(wavelet)
    m = h0.size
    lvl = len(coeffs)

    a = coeffs[-1][0].copy()
    for j in range(lvl - 1, -1, -1):
        _, d_j = coeffs[j]
        step = 1 << j
        a_prev = np.zeros_like(a)
        for k in range(m):
            a_prev += h0[k] * np.roll(a, k * step) + h1[k] * np.roll(d_j, k * step)
        a = 0.5 * a_prev

    if isinstance(slice_info, tuple):
        pad_left, orig_len = slice_info
        return a[pad_left : pad_left + orig_len]
    if isinstance(slice_info, int):
        return a[:slice_info]
    return a


def _apply_threshold(d: np.ndarray, thresh: float, mode: str) -> np.ndarray:
    if thresh <= 0.0:
        return d.copy()
    m = mode.lower()
    if m == "soft":
        return np.sign(d) * np.maximum(np.abs(d) - thresh, 0.0)
    if m == "hard":
        return np.where(np.abs(d) > thresh, d, 0.0)
    if m == "garrote":
        abs_d = np.abs(d)
        return np.where(abs_d > thresh, d - (thresh * thresh) / np.where(abs_d > 0, d, 1.0), 0.0)
    raise ValueError(f"Unknown threshold mode {mode!r}. Use 'soft', 'hard', or 'garrote'.")


def _sure_threshold(d: np.ndarray, sigma: float) -> float:
    """Donoho-Johnstone Stein's Unbiased Risk Estimate (Rigrsure) threshold."""
    n = d.size
    if n < 2 or sigma <= 1e-14:
        return 0.0
    z2 = np.sort((d / sigma) ** 2)
    # SURE risk for threshold sqrt(z2[k])
    idx = np.arange(n, dtype=np.float64)
    cumsum = np.cumsum(z2)
    risks = (float(n) - 2.0 * (idx + 1.0) + cumsum + (float(n) - 1.0 - idx) * z2) / float(n)
    best_t = float(np.sqrt(z2[int(np.argmin(risks))]))
    # Hybrid safeguard against sparse signals
    univ = float(np.sqrt(2.0 * np.log(n)))
    energy = float(np.sum(z2) - n) / float(n)
    crit = (np.log2(n) ** 1.5) / np.sqrt(n)
    if energy <= crit:
        return sigma * univ
    return sigma * min(best_t, univ)


def _minimax_threshold(n: int, sigma: float) -> float:
    """Donoho-Johnstone minimax threshold approximation."""
    if n <= 32:
        return 0.0
    t = 0.3936 + 0.1829 * np.log2(n)
    return float(sigma * t)


def _compute_threshold(
    d: np.ndarray,
    sigma: float,
    rule: Union[str, float],
    n_signal: int,
) -> float:
    if not isinstance(rule, str):
        return float(rule)
    r = rule.lower()
    if sigma <= 1e-14:
        return 0.0
    if r == "visu":
        return float(sigma * np.sqrt(2.0 * np.log(max(n_signal, 2))))
    if r == "bayes":
        var_y = float(np.mean(d * d))
        var_x = max(var_y - sigma * sigma, 0.0)
        if var_x <= 1e-16:
            return float(sigma * np.sqrt(2.0 * np.log(max(n_signal, 2))))
        return float((sigma * sigma) / np.sqrt(var_x))
    if r == "sure":
        return _sure_threshold(d, sigma)
    if r == "minimax":
        return _minimax_threshold(n_signal, sigma)
    raise ValueError(
        f"Unknown threshold_rule {rule!r}. Use a float or 'visu', 'sure', 'bayes', 'minimax'."
    )


class WaveletDenoiser(BaseSmoother):
    """Wavelet shrinkage denoiser using pure NumPy/SciPy DWT or Undecimated SWT.

    Parameters
    ----------
    wavelet : str, default='sym4'
        Orthonormal wavelet family (`'haar'`, `'db2'`..`'db8'`, `'sym2'`..`'sym8'`,
        `'coif1'`..`'coif3'`).
    level : int, optional
        Decomposition depth (auto-selected if None).
    transform : {'swt', 'dwt'}, default='swt'
        `'swt'` (translation-invariant undecimated transform, usually lower RMSE) or `'dwt'`.
    threshold_rule : {'bayes', 'visu', 'sure', 'minimax'} or float, default='bayes'
        Threshold selection rule or explicit threshold value.
    threshold_mode : {'soft', 'hard', 'garrote'}, default='soft'
        Shrinkage function applied to detail coefficients.
    sigma : float, optional
        Known noise standard deviation (auto-estimated via finest detail MAD if None).
    """

    def __init__(
        self,
        wavelet: str = "sym4",
        level: Optional[int] = None,
        transform: Literal["swt", "dwt"] = "swt",
        threshold_rule: Union[Literal["bayes", "visu", "sure", "minimax"], float] = "bayes",
        threshold_mode: Literal["soft", "hard", "garrote"] = "soft",
        sigma: Optional[float] = None,
    ) -> None:
        self.wavelet = wavelet
        self.level = level
        self.transform = transform
        self.threshold_rule = threshold_rule
        self.threshold_mode = threshold_mode
        self.sigma = sigma

    def _fit(self, x_or_y, y=None, *, weights=None) -> SmoothingResult:
        val = self._validate_1d(x_or_y, y, weights=weights, sort_x=True)
        x = val.x
        y_s = val.y
        valid = val.valid_mask
        n = x.size

        idx_all = np.arange(n, dtype=np.float64)
        y_clean = np.interp(idx_all, idx_all[valid], y_s[valid]) if not np.all(valid) else y_s.copy()

        tr = self.transform.lower()
        if tr not in ("swt", "dwt"):
            raise ValueError(f"Unknown transform {self.transform!r}. Use 'swt' or 'dwt'.")

        if n < 2:
            y_smooth_s = y_clean.copy()
            sigma_hat = 0.0
            thresholds = []
        elif tr == "dwt":
            coeffs, orig_len = dwt_1d(y_clean, wavelet=self.wavelet, level=self.level)
            d1 = coeffs[-1]
            if self.sigma is not None:
                sigma_hat = float(self.sigma)
            else:
                med = float(np.median(d1))
                sigma_hat = float(np.median(np.abs(d1 - med)) / 0.6744897501960817)
                if sigma_hat <= 0.0:
                    sigma_hat = estimate_noise(y_s, x=x)

            thresholds = []
            shrunk = [coeffs[0]]
            for d_j in coeffs[1:]:
                t_j = _compute_threshold(d_j, sigma_hat, self.threshold_rule, n)
                thresholds.append(t_j)
                shrunk.append(_apply_threshold(d_j, t_j, self.threshold_mode))
            y_smooth_s = idwt_1d(shrunk, wavelet=self.wavelet, orig_len=orig_len)
        else:
            coeffs_swt, slice_info = swt_1d(y_clean, wavelet=self.wavelet, level=self.level)
            d1 = coeffs_swt[0][1]
            if self.sigma is not None:
                sigma_hat = float(self.sigma)
            else:
                med = float(np.median(d1))
                sigma_hat = float(np.median(np.abs(d1 - med)) / 0.6744897501960817)
                if sigma_hat <= 0.0:
                    sigma_hat = estimate_noise(y_s, x=x)

            thresholds = []
            shrunk_swt = []
            for a_j, d_j in coeffs_swt:
                t_j = _compute_threshold(d_j, sigma_hat, self.threshold_rule, n)
                thresholds.append(t_j)
                shrunk_swt.append((a_j, _apply_threshold(d_j, t_j, self.threshold_mode)))
            y_smooth_s = iswt_1d(shrunk_swt, wavelet=self.wavelet, slice_info=slice_info)

        if val.inv_order is not None:
            x_out = x[val.inv_order]
            y_orig = y_s[val.inv_order]
            y_smooth = y_smooth_s[val.inv_order]
        else:
            x_out = x
            y_orig = y_s
            y_smooth = y_smooth_s

        self._raw_y_ = y_orig
        return SmoothingResult(
            y_smooth=y_smooth,
            x=x_out,
            residuals=y_orig - y_smooth,
            sigma=sigma_hat,
            params={
                "wavelet": self.wavelet,
                "level": self.level,
                "transform": self.transform,
                "threshold_rule": self.threshold_rule,
                "threshold_mode": self.threshold_mode,
            },
            metadata={"thresholds": thresholds},
        )


def wavelet_denoise(
    x_or_y,
    y=None,
    *,
    wavelet: str = "sym4",
    level: Optional[int] = None,
    transform: Literal["swt", "dwt"] = "swt",
    threshold_rule: Union[Literal["bayes", "visu", "sure", "minimax"], float] = "bayes",
    threshold_mode: Literal["soft", "hard", "garrote"] = "soft",
    sigma: Optional[float] = None,
    weights=None,
    return_result: bool = False,
) -> Union[np.ndarray, SmoothingResult]:
    """Apply Wavelet shrinkage denoising."""
    est = WaveletDenoiser(
        wavelet=wavelet,
        level=level,
        transform=transform,
        threshold_rule=threshold_rule,
        threshold_mode=threshold_mode,
        sigma=sigma,
    ).fit(x_or_y, y, weights=weights)
    return est.result_ if return_result else est.y_smooth_
