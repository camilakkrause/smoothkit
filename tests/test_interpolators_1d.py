"""Tests for all 1D interpolators: Monotone, Rational, Parametric/Tension, Spectral."""

import numpy as np
from scipy import integrate
from scipy.interpolate import CubicSpline

from smoothkit import (
    AAAInterpolator,
    CatmullRomInterpolator,
    FloaterHormannInterpolator,
    FritschCarlsonInterpolator,
    KochanekBartelsInterpolator,
    LanczosInterpolator,
    ModifiedAkimaInterpolator,
    SincInterpolator,
    SteffenInterpolator,
    TensionSplineInterpolator,
    aaa_interp,
    catmull_rom_interp,
    floater_hormann_interp,
    fritsch_carlson_interp,
    kochanek_bartels_interp,
    lanczos_interp,
    makima_interp,
    sinc_interp,
    steffen_interp,
    tension_spline_interp,
)


def test_monotone_interpolators_no_overshoot_and_exact_calculus():
    # Step-like monotone dataset that causes classic CubicSpline to overshoot
    x = np.array([0.0, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0])
    y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    xq = np.linspace(0.0, 5.0, 500)

    for cls in (SteffenInterpolator, FritschCarlsonInterpolator):
        itp = cls().fit(x, y)
        assert np.allclose(itp(x), y, atol=1e-13)
        vals = itp(xq)
        assert np.all(vals >= -1e-14) and np.all(vals <= 1.0 + 1e-14)
        assert np.all(np.diff(vals) >= -1e-13)

    # Check exact derivative & integral on smooth monotone curve
    xs = np.linspace(0.0, 3.0, 15)
    ys = np.exp(xs)
    st = SteffenInterpolator().fit(xs, ys)
    h = 1e-6
    x_test = np.array([0.5, 1.2, 2.4])
    fd = (st(x_test + h) - st(x_test - h)) / (2 * h)
    assert np.allclose(st.derivative(x_test, order=1), fd, atol=1e-6)
    q_val, _ = integrate.quad(lambda t: float(st(t)), 0.4, 2.6)
    assert abs(st.integrate(0.4, 2.6) - q_val) < 1e-8

    # makima exact nodes & smaller overshoot than CubicSpline
    mk = ModifiedAkimaInterpolator().fit(x, y)
    assert np.allclose(mk(x), y, atol=1e-13)
    assert np.max(np.abs(makima_interp(x, y, xq))) <= 1.15
    assert np.allclose(steffen_interp(xs, ys, xs), ys)
    assert np.allclose(fritsch_carlson_interp(xs, ys, xs), ys)


def test_floater_hormann_beats_runge_phenomenon():
    # Equispaced nodes on Runge function (where high-degree polynomial diverges violently)
    x = np.linspace(-1.0, 1.0, 21)
    runge = lambda t: 1.0 / (1.0 + 25.0 * t * t)
    y = runge(x)
    xq = np.linspace(-0.98, 0.98, 200)

    fh = FloaterHormannInterpolator(order=4).fit(x, y)
    assert np.allclose(fh(x), y, atol=1e-13)
    assert np.max(np.abs(fh(xq) - runge(xq))) < 2e-2
    assert np.max(np.abs(floater_hormann_interp(x, y, xq, order=5) - runge(xq))) < 2e-2

    # Exact 1st & 2nd derivatives match finite differences
    h = 1e-5
    xt = np.array([-0.4, 0.0, 0.55])
    fd1 = (fh(xt + h) - fh(xt - h)) / (2 * h)
    fd2 = (fh(xt + h) - 2 * fh(xt) + fh(xt - h)) / (h * h)
    assert np.allclose(fh.derivative(xt, order=1), fd1, atol=1e-6)
    assert np.allclose(fh.derivative(xt, order=2), fd2, atol=1e-4)


def test_aaa_rational_accuracy_and_poles():
    # Exact rational function with complex conjugate poles at +/- 0.2j
    x = np.linspace(-1.0, 1.0, 60)
    f = lambda t: (1.0 + 0.5 * t) / (t * t + 0.04)
    y = f(x)

    aaa = AAAInterpolator(tol=1e-12).fit(x, y)
    xq = np.linspace(-1.0, 1.0, 200)
    assert np.max(np.abs(aaa(xq) - f(xq))) < 1e-10
    assert np.max(np.abs(aaa_interp(x, y, xq) - f(xq))) < 1e-10

    poles = aaa.poles()
    # Should recover +/- 0.2j accurately
    dist_to_pole = np.min(np.abs(poles - 0.2j))
    assert dist_to_pole < 1e-8
    assert aaa.residues().size == poles.size
    assert aaa.zeros().size >= 1

    # Constant function handling
    aaa_c = AAAInterpolator().fit(x, np.full_like(x, 3.14))
    assert np.allclose(aaa_c(xq), 3.14, atol=1e-13)


def test_catmull_rom_and_kochanek_bartels():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = np.array([0.0, 2.0, 0.5, 2.5, 1.0])
    xq = np.linspace(0.0, 4.0, 100)

    cr = CatmullRomInterpolator(alpha=0.0).fit(x, y)
    kb0 = KochanekBartelsInterpolator(tension=0.0, continuity=0.0, bias=0.0).fit(x, y)
    assert np.allclose(cr(x), y, atol=1e-13)
    assert np.allclose(kb0(x), y, atol=1e-13)
    # Interior intervals [1, 3] match Catmull-Rom alpha=0 when T=C=B=0
    x_mid = np.linspace(1.0, 3.0, 50)
    assert np.allclose(cr(x_mid), kb0(x_mid), atol=1e-12)

    # High tension=1 clamps knot tangents to zero
    kb_tight = KochanekBartelsInterpolator(tension=1.0).fit(x, y)
    assert np.allclose(kb_tight.derivative(x, order=1), 0.0, atol=1e-12)
    # Tighter tension produces smaller excursion than negative tension
    y_loose = kochanek_bartels_interp(x, y, xq, tension=-0.8)
    assert np.ptp(kb_tight(xq)) <= np.ptp(y_loose)

    # Parametric 2D curve
    pts = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0], [4.0, 3.0]])
    cr_2d = CatmullRomInterpolator(alpha=0.5).fit(pts)
    curve = cr_2d(np.linspace(0.0, 1.0, 41))
    assert curve.shape == (41, 2)
    assert np.allclose(curve[0], pts[0]) and np.allclose(curve[-1], pts[-1])

    _ = catmull_rom_interp(x, y, xq, alpha=0.5)


def test_tension_spline_limits_c2_and_calculus():
    x = np.array([0.0, 0.7, 1.8, 3.0, 4.2, 5.0])
    y = np.sin(x) + 0.2 * x
    xq = np.linspace(0.0, 5.0, 150)

    # As tension -> 0, matches natural CubicSpline
    ts_zero = TensionSplineInterpolator(tension=1e-5, bc_type="natural").fit(x, y)
    cs = CubicSpline(x, y, bc_type="natural")
    assert np.allclose(ts_zero(xq), cs(xq), atol=1e-6)

    # Large tension stays finite (zero overflow!) and approaches piecewise linear
    ts_high = TensionSplineInterpolator(tension=500.0).fit(x, y)
    y_high = ts_high(xq)
    assert np.all(np.isfinite(y_high))
    assert np.max(np.abs(y_high - np.interp(xq, x, y))) < 1e-2

    # C2 continuity across interior knots & exact derivatives/integral
    ts_mid = TensionSplineInterpolator(tension=3.0).fit(x, y)
    eps = 1e-7
    for k in x[1:-1]:
        assert abs(ts_mid.derivative(k - eps, order=1) - ts_mid.derivative(k + eps, order=1)) < 1e-5
        assert abs(ts_mid.derivative(k - eps, order=2) - ts_mid.derivative(k + eps, order=2)) < 1e-4

    q_val, _ = integrate.quad(lambda t: float(ts_mid(t)), 0.3, 4.5)
    assert abs(ts_mid.integrate(0.3, 4.5) - q_val) < 1e-8
    assert np.allclose(tension_spline_interp(x, y, x, tension=2.0), y, atol=1e-12)


def test_spectral_sinc_and_lanczos():
    x = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    f = lambda t: np.sin(2.0 * t) + 0.5 * np.cos(3.0 * t)
    y = f(x)
    xq = np.linspace(1.2, 4.8, 80)

    y_sinc = sinc_interp(x, y, xq, window="kaiser", radius=16, kaiser_beta=6.0)
    assert np.max(np.abs(y_sinc - f(xq))) < 5e-3

    # Lanczos preserves constant signals exactly with normalize=True
    assert np.allclose(lanczos_interp(x, np.full_like(x, 7.25), xq, a=3), 7.25, atol=1e-13)
    y_lanc = LanczosInterpolator(a=3).fit(x, y).predict(xq)
    assert np.max(np.abs(y_lanc - f(xq))) < 2e-2
    assert np.allclose(SincInterpolator().fit(x, y)(x), y, atol=1e-12)
