"""Modern smoothing and denoising algorithms."""

from .bilateral import BilateralFilter, NonLocalMeans1D, bilateral_filter, nlm_filter
from .kalman import KalmanSmoother, kalman_smooth
from .kernel import KernelSmoother, kernel_smooth
from .loess import LOESS, loess
from .pspline import PSplineSmoother, pspline_smooth
from .tvd import TotalVariationDenoiser, condat_tvd_1d, tv_denoise
from .wavelet import WaveletDenoiser, dwt_1d, idwt_1d, iswt_1d, swt_1d, wavelet_denoise
from .whittaker import (
    AsymmetricWhittaker,
    WhittakerSmoother,
    WhittakerSmoother2D,
    asymmetric_whittaker,
    whittaker_2d,
    whittaker_smooth,
)

__all__ = [
    "WhittakerSmoother",
    "AsymmetricWhittaker",
    "WhittakerSmoother2D",
    "whittaker_smooth",
    "asymmetric_whittaker",
    "whittaker_2d",
    "LOESS",
    "loess",
    "KernelSmoother",
    "kernel_smooth",
    "TotalVariationDenoiser",
    "condat_tvd_1d",
    "tv_denoise",
    "BilateralFilter",
    "NonLocalMeans1D",
    "bilateral_filter",
    "nlm_filter",
    "KalmanSmoother",
    "kalman_smooth",
    "PSplineSmoother",
    "pspline_smooth",
    "WaveletDenoiser",
    "wavelet_denoise",
    "dwt_1d",
    "idwt_1d",
    "swt_1d",
    "iswt_1d",
]
