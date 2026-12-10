"""Visual comparison between Standard and Adaptive Savitzky-Golay filters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

import smoothkit as sk


def build_experimental_spectrum(seed: int = 42):
    """Generate a representative spectroscopy-like curve (baseline + sharp doublet + sharp peak + broad band)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(200.0, 1800.0, 601)
    baseline = (
        0.25
        + 0.18 * np.exp(-((x - 500.0) / 550.0) ** 2)
        + 0.06 * np.sin((x - 200.0) / 300.0)
    )
    peak1 = 2.40 * np.exp(-((x - 520.0) / 14.0) ** 2)
    peak2 = 1.95 * np.exp(-((x - 562.0) / 13.0) ** 2)
    peak3 = 3.10 * np.exp(-((x - 1040.0) / 11.0) ** 2)
    peak4 = 1.35 * np.exp(-((x - 1420.0) / 95.0) ** 2) + 0.45 * np.exp(
        -((x - 1510.0) / 38.0) ** 2
    )
    y_true = baseline + peak1 + peak2 + peak3 + peak4
    sigma = 0.085
    y_noisy = y_true + rng.normal(0.0, sigma, size=x.size)
    return x, y_true, y_noisy, sigma


def compute_metrics(x: np.ndarray, y_true: np.ndarray, y_est: np.ndarray) -> dict:
    peak_mask = ((x >= 475.0) & (x <= 605.0)) | ((x >= 1005.0) & (x <= 1075.0))
    base_mask = (
        ((x >= 200.0) & (x <= 450.0))
        | ((x >= 630.0) & (x <= 980.0))
        | ((x >= 1100.0) & (x <= 1250.0))
    )
    sharp_win = (x >= 1020.0) & (x <= 1060.0)
    return {
        "rmse_all": round(float(sk.rmse(y_true, y_est)), 4),
        "rmse_peak": round(float(sk.rmse(y_true[peak_mask], y_est[peak_mask])), 4),
        "rmse_base": round(float(sk.rmse(y_true[base_mask], y_est[base_mask])), 4),
        "sharp_peak_err": round(
            float(abs(np.max(y_est[sharp_win]) - np.max(y_true[sharp_win]))), 4
        ),
        "snr_db": round(float(sk.snr_db(y_true, y_est)), 2),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare Standard and Adaptive Savitzky-Golay filters on a synthetic spectrum."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "savgol_comparison.png",
        help="Output path for the comparison figure PNG.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path to export curve data and metrics as JSON.",
    )
    args = parser.parse_args(argv)

    x, y_true, y_noisy, sigma = build_experimental_spectrum()

    std_windows = (7, 15, 35)
    std_results = {}
    for w in std_windows:
        y_s = sk.savgol(x, y_noisy, window_length=w, polyorder=3)
        std_results[str(w)] = {
            "y": y_s,
            "metrics": compute_metrics(x, y_true, y_s),
        }

    adapt_methods = ("sure", "ici", "gcv")
    adapt_results = {}
    for m in adapt_methods:
        res = sk.adaptive_savgol(
            x,
            y_noisy,
            min_window=5,
            max_window=55,
            polyorder=3,
            method=m,
            return_result=True,
        )
        lo, hi = res.confidence_band(alpha=0.05)
        adapt_results[m] = {
            "y": res.y_smooth,
            "lo": lo,
            "hi": hi,
            "windows": res.params["window_lengths"],
            "metrics": compute_metrics(x, y_true, res.y_smooth),
        }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "x": np.round(x, 2).tolist(),
            "y_true": np.round(y_true, 4).tolist(),
            "y_noisy": np.round(y_noisy, 4).tolist(),
            "sigma": sigma,
            "raw_metrics": compute_metrics(x, y_true, y_noisy),
            "standard": {
                k: {
                    "y": np.round(v["y"], 4).tolist(),
                    "metrics": v["metrics"],
                }
                for k, v in std_results.items()
            },
            "adaptive": {
                k: {
                    "y": np.round(v["y"], 4).tolist(),
                    "lo": np.round(v["lo"], 4).tolist(),
                    "hi": np.round(v["hi"], 4).tolist(),
                    "windows": v["windows"].astype(int).tolist(),
                    "metrics": v["metrics"],
                }
                for k, v in adapt_results.items()
            },
        }
        args.json_out.write_text(json.dumps(payload), encoding="utf-8")

    # --- Render high-DPI 4-panel Matplotlib comparison figure ---
    fig = plt.figure(figsize=(13.5, 12.2), dpi=300, facecolor="white")
    gs = GridSpec(4, 2, figure=fig, height_ratios=[1.30, 1.10, 0.90, 0.44], hspace=0.58, wspace=0.20)

    c_noisy = "#94a3b8"
    c_true = "#0f172a"
    c_w7 = "#f59e0b"
    c_w15 = "#8b5cf6"
    c_w35 = "#ef4444"
    c_sure = "#0284c7"
    c_ici = "#10b981"

    # Panel 1: Full Experimental Spectrum
    ax_full = fig.add_subplot(gs[0, :])
    ax_full.scatter(x, y_noisy, s=7, color=c_noisy, alpha=0.45, label="Noisy experimental data ($\\sigma=0.085$)", zorder=1)
    ax_full.plot(x, y_true, "--", color=c_true, lw=1.4, label="Ground truth spectrum", zorder=3)
    ax_full.plot(x, std_results["7"]["y"], color=c_w7, lw=1.1, alpha=0.85, label="Standard SG ($W=7$, noisy baseline)", zorder=2)
    ax_full.plot(x, std_results["35"]["y"], color=c_w35, lw=1.5, alpha=0.9, label="Standard SG ($W=35$, clipped peaks)", zorder=4)
    ax_full.fill_between(x, adapt_results["sure"]["lo"], adapt_results["sure"]["hi"], color=c_sure, alpha=0.15, label="Adaptive SG (SURE) 95% CI")
    ax_full.plot(x, adapt_results["sure"]["y"], color=c_sure, lw=2.0, label="Adaptive SG (SURE, $W \\in [5, 55]$)", zorder=5)
    ax_full.axvspan(470, 610, color="#fef3c7", alpha=0.35, zorder=0)
    ax_full.axvspan(650, 960, color="#e0f2fe", alpha=0.35, zorder=0)
    ax_full.set_title("Standard vs. Adaptive Savitzky-Golay on a Representative Experimental Spectrum", fontsize=13, fontweight="bold", pad=10)
    ax_full.set_ylabel("Intensity (a.u.)", fontsize=10.5)
    ax_full.set_xlim(200, 1800)
    ax_full.grid(True, linestyle=":", alpha=0.45)
    ax_full.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True, framealpha=0.92)

    # Panel 2: Zoom on Sharp Doublet (470 - 610 cm^-1)
    ax_dbl = fig.add_subplot(gs[1, 0])
    m_dbl = (x >= 470) & (x <= 610)
    ax_dbl.scatter(x[m_dbl], y_noisy[m_dbl], s=14, color=c_noisy, alpha=0.5, label="Noisy raw")
    ax_dbl.plot(x[m_dbl], y_true[m_dbl], "--", color=c_true, lw=1.5, label="Ground truth")
    ax_dbl.plot(x[m_dbl], std_results["15"]["y"][m_dbl], color=c_w15, lw=1.4, label="Std SG ($W=15$)")
    ax_dbl.plot(x[m_dbl], std_results["35"]["y"][m_dbl], color=c_w35, lw=1.6, label="Std SG ($W=35$)")
    ax_dbl.plot(x[m_dbl], adapt_results["sure"]["y"][m_dbl], color=c_sure, lw=2.1, label="Adaptive SG (SURE)")
    ax_dbl.set_title("Zoom: Sharp Doublet (470–610 cm$^{-1}$) — Peak Preservation", fontsize=11, fontweight="bold")
    ax_dbl.set_ylabel("Intensity (a.u.)", fontsize=10)
    ax_dbl.set_xlabel("Wavenumber (cm$^{-1}$)", fontsize=10)
    ax_dbl.grid(True, linestyle=":", alpha=0.45)
    ax_dbl.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel 3: Zoom on Smooth Baseline (650 - 960 cm^-1)
    ax_base = fig.add_subplot(gs[1, 1])
    m_base = (x >= 650) & (x <= 960)
    ax_base.scatter(x[m_base], y_noisy[m_base], s=14, color=c_noisy, alpha=0.5, label="Noisy raw")
    ax_base.plot(x[m_base], y_true[m_base], "--", color=c_true, lw=1.5, label="Ground truth")
    ax_base.plot(x[m_base], std_results["7"]["y"][m_base], color=c_w7, lw=1.3, label="Std SG ($W=7$)")
    ax_base.plot(x[m_base], std_results["35"]["y"][m_base], color=c_w35, lw=1.4, label="Std SG ($W=35$)")
    ax_base.plot(x[m_base], adapt_results["sure"]["y"][m_base], color=c_sure, lw=2.1, label="Adaptive SG (SURE)")
    ax_base.set_title("Zoom: Baseline Region (650–960 cm$^{-1}$) — Noise Suppression", fontsize=11, fontweight="bold")
    ax_base.set_xlabel("Wavenumber (cm$^{-1}$)", fontsize=10)
    ax_base.grid(True, linestyle=":", alpha=0.45)
    ax_base.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel 4: Adapted Local Window Length W*(x)
    ax_win = fig.add_subplot(gs[2, :])
    ax_win.fill_between(x, 0, adapt_results["sure"]["windows"], color=c_sure, alpha=0.16)
    ax_win.plot(x, adapt_results["sure"]["windows"], color=c_sure, lw=1.8, label="Adaptive $W^*(x)$ — SURE")
    ax_win.plot(x, adapt_results["ici"]["windows"], color=c_ici, lw=1.4, alpha=0.9, label="Adaptive $W^*(x)$ — ICI")
    ax_win.axhline(7, color=c_w7, ls="--", lw=1.2, label="Fixed Std SG $W=7$")
    ax_win.axhline(35, color=c_w35, ls=":", lw=1.3, label="Fixed Std SG $W=35$")
    ax_win.set_title("Pointwise Adapted Window Length $W^*(x)$: Narrow on Peaks, Wide on Baseline", fontsize=11, fontweight="bold", pad=28)
    ax_win.set_xlabel("Wavenumber (cm$^{-1}$)", fontsize=10.5)
    ax_win.set_ylabel("Window $W$", fontsize=10.5)
    ax_win.set_xlim(200, 1800)
    ax_win.set_ylim(0, 62)
    ax_win.grid(True, linestyle=":", alpha=0.45)
    ax_win.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=8.5, frameon=True)

    # Panel 5: Dedicated Quantitative Comparison Table (zero overlap)
    ax_tbl = fig.add_subplot(gs[3, :])
    ax_tbl.axis("off")
    col_labels = ["Filter", "Overall RMSE", "Peak RMSE", "Baseline RMSE", "Peak Height Err (1040 cm⁻¹)", "SNR (dB)"]
    rows_tbl = [
        ["Raw noisy (σ=0.085)", *[f"{compute_metrics(x, y_true, y_noisy)[k]:.4f}" if k != "snr_db" else f"{compute_metrics(x, y_true, y_noisy)[k]:.2f}" for k in ("rmse_all", "rmse_peak", "rmse_base", "sharp_peak_err", "snr_db")]],
        ["Standard SG (W=7)", *[f"{std_results['7']['metrics'][k]:.4f}" if k != "snr_db" else f"{std_results['7']['metrics'][k]:.2f}" for k in ("rmse_all", "rmse_peak", "rmse_base", "sharp_peak_err", "snr_db")]],
        ["Standard SG (W=15)", *[f"{std_results['15']['metrics'][k]:.4f}" if k != "snr_db" else f"{std_results['15']['metrics'][k]:.2f}" for k in ("rmse_all", "rmse_peak", "rmse_base", "sharp_peak_err", "snr_db")]],
        ["Standard SG (W=35)", *[f"{std_results['35']['metrics'][k]:.4f}" if k != "snr_db" else f"{std_results['35']['metrics'][k]:.2f}" for k in ("rmse_all", "rmse_peak", "rmse_base", "sharp_peak_err", "snr_db")]],
        ["Adaptive SG (SURE)", *[f"{adapt_results['sure']['metrics'][k]:.4f}" if k != "snr_db" else f"{adapt_results['sure']['metrics'][k]:.2f}" for k in ("rmse_all", "rmse_peak", "rmse_base", "sharp_peak_err", "snr_db")]],
        ["Adaptive SG (ICI)", *[f"{adapt_results['ici']['metrics'][k]:.4f}" if k != "snr_db" else f"{adapt_results['ici']['metrics'][k]:.2f}" for k in ("rmse_all", "rmse_peak", "rmse_base", "sharp_peak_err", "snr_db")]],
    ]
    tbl = ax_tbl.table(
        cellText=rows_tbl,
        colLabels=col_labels,
        colWidths=[0.20, 0.14, 0.13, 0.15, 0.25, 0.13],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.6)
    tbl.scale(1.0, 1.32)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#e2e8f0")
            cell.set_text_props(weight="bold", color="#0f172a")
        elif r == 5:
            cell.set_facecolor("#e0f2fe")
            cell.set_text_props(weight="bold", color="#0369a1")
        elif r == 6:
            cell.set_facecolor("#ecfdf5")
            cell.set_text_props(color="#047857")
        else:
            cell.set_facecolor("#ffffff")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    if args.json_out is not None:
        print(f"Saved {args.out} and {args.json_out}")
    else:
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
