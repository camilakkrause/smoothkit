"""Savitzky-Golay smoothing and differentiation suite."""

from .adaptive import AdaptiveSavitzkyGolay, adaptive_savgol
from .nd import SavitzkyGolay2D, savgol_2d
from .robust import RobustSavitzkyGolay, robust_savgol
from .standard import SavitzkyGolay, savgol

__all__ = [
    "SavitzkyGolay",
    "savgol",
    "AdaptiveSavitzkyGolay",
    "adaptive_savgol",
    "RobustSavitzkyGolay",
    "robust_savgol",
    "SavitzkyGolay2D",
    "savgol_2d",
]
