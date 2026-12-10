"""Advanced 1D, N-D, spectral, rational, and gap-filling interpolators."""

from .gapfill import GapFiller, fill_gaps
from .monotone import (
    FritschCarlsonInterpolator,
    ModifiedAkimaInterpolator,
    SteffenInterpolator,
    fritsch_carlson_interp,
    makima_interp,
    steffen_interp,
)
from .rational import (
    AAAInterpolator,
    FloaterHormannInterpolator,
    aaa_interp,
    floater_hormann_interp,
)
from .scattered import (
    KrigingInterpolator,
    MovingLeastSquares,
    PolyharmonicSpline,
    kriging_interp,
    mls_interp,
    polyharmonic_interp,
)
from .spectral import LanczosInterpolator, SincInterpolator, lanczos_interp, sinc_interp
from .splines import (
    CatmullRomInterpolator,
    KochanekBartelsInterpolator,
    TensionSplineInterpolator,
    catmull_rom_interp,
    kochanek_bartels_interp,
    tension_spline_interp,
)

__all__ = [
    "SteffenInterpolator",
    "FritschCarlsonInterpolator",
    "ModifiedAkimaInterpolator",
    "steffen_interp",
    "fritsch_carlson_interp",
    "makima_interp",
    "FloaterHormannInterpolator",
    "AAAInterpolator",
    "floater_hormann_interp",
    "aaa_interp",
    "CatmullRomInterpolator",
    "KochanekBartelsInterpolator",
    "TensionSplineInterpolator",
    "catmull_rom_interp",
    "kochanek_bartels_interp",
    "tension_spline_interp",
    "SincInterpolator",
    "LanczosInterpolator",
    "sinc_interp",
    "lanczos_interp",
    "KrigingInterpolator",
    "MovingLeastSquares",
    "PolyharmonicSpline",
    "kriging_interp",
    "mls_interp",
    "polyharmonic_interp",
    "GapFiller",
    "fill_gaps",
]
