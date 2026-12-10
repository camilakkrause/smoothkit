"""Diagnostics, noise estimation, selection criteria, and uncertainty quantification."""

from .metrics import (
    compare_smoothers,
    durbin_watson,
    mae,
    r2_score,
    residual_diagnostics,
    rmse,
    roughness,
    snr_db,
)
from .noise import estimate_noise
from .selection import (
    aicc_score,
    cross_validate,
    gcv_score,
    lcurve_corner,
    sure_score,
    vcurve_select,
)
from .uncertainty import bootstrap_confidence_band

__all__ = [
    "estimate_noise",
    "gcv_score",
    "aicc_score",
    "sure_score",
    "vcurve_select",
    "lcurve_corner",
    "cross_validate",
    "rmse",
    "mae",
    "r2_score",
    "snr_db",
    "roughness",
    "durbin_watson",
    "residual_diagnostics",
    "compare_smoothers",
    "bootstrap_confidence_band",
]
