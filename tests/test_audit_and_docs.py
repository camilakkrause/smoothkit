"""Verification tests for code audit fixes, type hints, and executable documentation."""

from __future__ import annotations

import inspect
from pathlib import Path
import re
import typing
import warnings

import numpy as np
import pytest

import smoothkit
from smoothkit import (
    AAAInterpolator,
    AsymmetricWhittaker,
    CatmullRomInterpolator,
    GapFiller,
    KernelSmoother,
    KochanekBartelsInterpolator,
    KrigingInterpolator,
    LOESS,
    MovingLeastSquares,
    PolyharmonicSpline,
    SavitzkyGolay,
    SavitzkyGolay2D,
    SteffenInterpolator,
    TensionSplineInterpolator,
    WhittakerSmoother,
    WhittakerSmoother2D,
    condat_tvd_1d,
    cross_validate,
    roughness,
    swt_1d,
    iswt_1d,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DOC_FILES = [REPO_ROOT / "README.md"] + sorted((REPO_ROOT / "docs").rglob("*.md"))


def test_all_public_type_hints_resolve():
    for name in smoothkit.__all__:
        obj = getattr(smoothkit, name)
        if inspect.isfunction(obj):
            hints = typing.get_type_hints(obj)
            assert isinstance(hints, dict)
        elif inspect.isclass(obj):
            hints = typing.get_type_hints(obj.__init__)
            assert isinstance(hints, dict)


def test_audit_base_duplicate_x_predict_and_deriv():
    from smoothkit import AdaptiveSavitzkyGolay

    x = np.array([0.0, 0.5, 1.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    y = 2.0 * x + 1.0
    adp = AdaptiveSavitzkyGolay(min_window=5, max_window=7, polyorder=2).fit(x, y)
    assert np.allclose(adp.predict([0.5, 1.5, 2.5]), [2.0, 4.0, 6.0], atol=1e-6)
    assert np.allclose(adp.derivative([0.5, 1.5, 2.5], order=1), 2.0, atol=1e-5)


def test_audit_savgol2d_even_shape_and_y_attr():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(10, 10))
    sg2 = SavitzkyGolay2D(polyorder=2, adaptive=True, min_window=5, max_window=15).fit(Z)
    assert sg2.y_smooth_.shape == (10, 10)
    assert np.array_equal(sg2.y_, Z)
    assert np.max(sg2.result_.params["window_size"]) <= 9

    with pytest.raises(ValueError, match="polyorder"):
        SavitzkyGolay2D(polyorder=-1).fit(Z)
    with pytest.raises(ValueError, match="deriv"):
        SavitzkyGolay2D(deriv=(-1, 0)).fit(Z)


def test_audit_whittaker_tiny_inputs_and_2d_y_attr():
    x = np.array([2.0, 0.0])
    y = np.array([5.0, 1.0])
    ws = WhittakerSmoother(order=2).fit(x, y)
    assert np.array_equal(ws.y_, y)
    assert np.array_equal(ws.y_smooth_, y)

    aw = AsymmetricWhittaker(order=2).fit(x, y)
    assert np.array_equal(aw.y_, y)
    assert np.array_equal(aw.y_smooth_, y)

    Z = np.ones((6, 6))
    w2 = WhittakerSmoother2D().fit(Z)
    assert np.array_equal(w2.y_, Z)


def test_audit_loess_and_kernel_edge_cases():
    x = np.linspace(0.0, 5.0, 30)
    y = np.sin(x)
    est_l = LOESS(frac=0.3, degree=1).fit(x, y)
    assert hasattr(est_l, "y_")
    grid_q = np.array([[0.5, 1.5], [2.5, 3.5]])
    assert est_l.predict(grid_q).shape == (2, 2)

    with pytest.raises(ValueError, match="positive weight"):
        LOESS().fit(x, y, weights=np.zeros_like(x))
    with pytest.raises(ValueError, match="positive weight"):
        KernelSmoother().fit(x, y, weights=np.zeros_like(x))

    # adaptive_knn works in predict and derivative
    ks = KernelSmoother(bandwidth=0.5, degree=1, adaptive_knn=6).fit(x, y)
    assert np.all(np.isfinite(ks.predict(np.array([1.2, 2.7]))))
    assert np.all(np.isfinite(ks.derivative(np.array([1.2, 2.7]), order=1)))


def test_audit_condat_list_and_swt_tiny():
    out = condat_tvd_1d([1.0, 2.0, 1.5, 4.0], lam=0.3)
    assert isinstance(out, np.ndarray) and out.shape == (4,)

    for n in (1, 2, 3, 5):
        arr = np.arange(n, dtype=np.float64) + 0.5
        c, info = swt_1d(arr, wavelet="haar", level=2)
        rec = iswt_1d(c, wavelet="haar", slice_info=info)
        assert np.allclose(rec, arr, atol=1e-11)


def test_audit_reversed_integration_bounds():
    x = np.linspace(0.0, 3.0, 12)
    y = np.sin(x) + 0.3 * x
    for itp in (
        SteffenInterpolator().fit(x, y),
        CatmullRomInterpolator().fit(x, y),
        KochanekBartelsInterpolator().fit(x, y),
        TensionSplineInterpolator(tension=2.0).fit(x, y),
    ):
        fwd = itp.integrate(0.4, 2.3)
        rev = itp.integrate(2.3, 0.4)
        assert abs(fwd + rev) < 1e-12


def test_audit_aaa_no_warnings_and_kriging_nd_errors():
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        aaa = AAAInterpolator().fit([0.0, 1.0], [1.0, 3.0])
        assert np.allclose(aaa([0.0, 0.5, 1.0]), [1.0, 2.0, 3.0], atol=1e-12)
    assert not any(issubclass(w.category, RuntimeWarning) for w in rec)

    # Anisotropic length_scale preserved with optimize_nugget=True
    rng = np.random.default_rng(7)
    X2 = rng.uniform(-1.0, 1.0, size=(25, 2))
    z2 = np.sin(X2[:, 0]) + 0.1 * X2[:, 1]
    krig = KrigingInterpolator(
        length_scale=np.array([0.8, 2.5]), optimize_nugget=True
    ).fit(X2, z2)
    assert abs(krig.length_scale_[0] / krig.length_scale_[1] - 0.8 / 2.5) < 1e-8
    m, s = krig(np.array([[0.0, 0.0]]), return_std=True)
    assert m.shape == (1,) and s.shape == (1,)

    for nd_itp in (
        krig,
        MovingLeastSquares().fit(X2, z2),
        PolyharmonicSpline().fit(X2, z2),
    ):
        with pytest.raises(NotImplementedError):
            nd_itp.derivative(np.array([[0.0, 0.0]]))
        with pytest.raises(NotImplementedError):
            nd_itp.integrate(0.0, 1.0)


def test_audit_gapfiller_fit_cv_nans_and_roughness_unsorted():
    y = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
    gf = GapFiller(method="ssa").fit(y)
    assert np.all(np.isfinite(gf.y_filled_))

    # cross_validate works on interpolator with NaNs present in y
    x = np.linspace(0.0, 4.0, 20)
    yc = np.sin(x)
    yc[5] = np.nan
    cv = cross_validate(SteffenInterpolator, x, yc, {"extrapolate": ["clamp", "linear"]}, cv=3)
    assert np.isfinite(cv["best_score"])

    with pytest.raises(ValueError, match="Unknown metric"):
        cross_validate(SavitzkyGolay, x, np.sin(x), {"window_length": [5]}, metric="bad")

    # roughness sorts unsorted x cleanly
    xp = np.array([3.0, 0.0, 2.0, 1.0, 4.0])
    assert roughness(2.0 * xp + 1.0, x=xp, order=2) < 1e-12


@pytest.mark.parametrize("doc_path", DOC_FILES, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_documentation_python_blocks_execute(doc_path):
    text = doc_path.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\s*\n(.*?)```", text, flags=re.DOTALL)
    assert len(blocks) >= 1, f"Expected Python examples in {doc_path}"

    ns: dict = {}
    for idx, code in enumerate(blocks):
        try:
            exec(compile(code, f"{doc_path.name}#block{idx + 1}", "exec"), ns)
        except Exception as exc:
            pytest.fail(f"Doc block {idx + 1} in {doc_path} failed: {exc}\n\n{code}")
