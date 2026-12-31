"""`LinearTie`, a parameter tied to a weighted sum of others, wherever ties are read.

The oracle is the sum written out here; the engine's own tied values come from core's
expressions, so the fit test compares two implementations.
"""

import ast
import json

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.identifiability import _rates, lint_model
from spectrafit.fitting.types import FitResult
from spectrafit.fitting.vertex import undefined_vertices
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearTerm,
    LinearTie,
    LorentzianPeak,
    OffsetTie,
    ParameterSpec,
    QuadraticBackground,
    RatioTie,
    apply_ties,
    ordered_ties,
    parameter_names,
    qualified,
    tie_slopes,
)
from spectrafit.model.templates.techniques import ALPHA_IRON_SEXTET
from spectrafit.report.longhand.emit import _value_of
from spectrafit.report.longhand.program import _values

_HELD = ParameterSpec(value=0.0, vary=False)


def _peak(name: str, center: ParameterSpec) -> LorentzianPeak:
    return LorentzianPeak(
        id=name,
        amplitude=ParameterSpec(value=100.0),
        center=center,
        sigma=ParameterSpec(value=0.5, min=0.01),
    )


_A = _peak("a", ParameterSpec(value=-4.0))
_B = _peak("b", ParameterSpec(value=4.0))
_C = _peak("c", _HELD)


def _tie(first: float, second: float, offset: float = 0.0) -> LinearTie:
    return LinearTie(
        target=_C.ref.center,
        offset=offset,
        terms=(
            LinearTerm(source=_A.ref.center, factor=first),
            LinearTerm(source=_B.ref.center, factor=second),
        ),
    )


@settings(max_examples=25, deadline=None)
@given(
    first=st.floats(0.2, 0.8),
    offset=st.floats(-0.5, 0.5),
    seed=st.integers(0, 2**31 - 1),
)
def test_a_fit_holds_the_sum_and_core_and_python_agree(
    first: float, offset: float, seed: int
) -> None:
    second = 1.0 - first
    model = FitModel(components=(_A, _B, _C), ties=(_tie(first, second, offset),))
    x = np.linspace(-10.0, 10.0, 201)
    centers = (-4.1, 4.2, offset + first * -4.1 + second * 4.2)
    y = sum(100.0 / (1.0 + ((x - center) / 0.5) ** 2) for center in centers)
    y = y + np.random.default_rng(seed).normal(0.0, 1.0, x.size)
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(1.0,) * x.size,
        axis_unit="mm/s",
        value_unit="counts",
    )
    outcome = CoreEngine().solve(FitRequest(model=model, data=data))
    values = {p.name: p.value for p in outcome.parameters}
    a, b, c = (values[qualified(peak, "center")] for peak in (_A, _B, _C))
    assert c == pytest.approx(offset + first * a + second * b, rel=1e-14, abs=1e-14)
    assert c == pytest.approx(centers[2], abs=0.1)
    assert apply_ties(model, values) == pytest.approx(values, rel=1e-15, abs=1e-15)


def test_it_is_evaluated_after_the_ties_it_reads() -> None:
    moved = _B.model_copy(update={"center": _HELD})
    late = _tie(0.5, 0.5)
    early = OffsetTie(target=moved.ref.center, source=_A.ref.center, delta=8.0)
    model = FitModel(components=(_A, moved, _C), ties=(late, early))
    assert ordered_ties(model) == (early, late)
    values = dict.fromkeys(parameter_names(model), 1.0)
    assert apply_ties(model, values)[qualified(_C, "center")] == 5.0


@settings(max_examples=25, deadline=None)
@given(first=st.floats(-3.0, 3.0), second=st.floats(-3.0, 3.0), chained=st.booleans())
def test_its_slopes_are_those_of_apply_ties(first: float, second: float, *, chained: bool) -> None:
    """The slope by one free centre is the difference quotient, also through a tied source."""
    moved = _B.model_copy(update={"center": _HELD}) if chained else _B
    chain = (OffsetTie(target=moved.ref.center, source=_A.ref.center, delta=8.0),)
    model = FitModel(
        components=(_A, moved, _C),
        ties=(_tie(first, second, 0.1), *(chain if chained else ())),
    )
    source, target = qualified(_A, "center"), qualified(_C, "center")
    start = apply_ties(model, dict.fromkeys(parameter_names(model), 1.0))
    after = apply_ties(model, {**start, source: 2.0})
    slope = tie_slopes(model, start, source).get(target, 0.0)
    assert slope == pytest.approx(after[target] - start[target], abs=1e-13)


def test_it_survives_json_and_is_told_apart_by_its_kind() -> None:
    model = FitModel(components=(_A, _B, _C), ties=(_tie(0.25, 0.75, 0.1),))
    assert FitModel.model_validate_json(model.model_dump_json()) == model
    (body,) = json.loads(model.model_dump_json())["ties"]
    assert body["kind"] == "linear"
    assert [term["factor"] for term in body["terms"]] == [0.25, 0.75]


def test_a_repeated_source_no_source_and_a_cycle_are_refused() -> None:
    term = LinearTerm(source=_A.ref.center, factor=1.0)
    with pytest.raises(ValidationError, match="reads each source once"):
        LinearTie(target=_C.ref.center, terms=(term, term))
    with pytest.raises(ValidationError, match="at least 1 item"):
        LinearTie(target=_C.ref.center, terms=())
    own = LinearTerm(source=_C.ref.sigma, factor=1.0)
    with pytest.raises(ValidationError, match="reads its own component"):
        FitModel(components=(_A, _C), ties=(LinearTie(target=_C.ref.center, terms=(term, own)),))
    held = _A.model_copy(update={"sigma": _HELD})
    back = RatioTie(target=held.ref.sigma, source=_C.ref.sigma, factor=1.0)
    forward = LinearTie(target=_C.ref.center, terms=(term,))
    with pytest.raises(ValidationError, match="cycle between components"):
        FitModel(components=(held, _C), ties=(forward, back))


def test_the_lint_follows_every_term() -> None:
    """The rate of the target is the factor; a free centre off the axis is seen through it."""
    model = FitModel(components=(_A, _B, _C), ties=(_tie(0.25, -2.0, 0.1),))
    start = dict.fromkeys(parameter_names(model), 1.0)
    assert _rates(model, start, qualified(_A, "center"))[qualified(_C, "center")] == 0.25
    assert _rates(model, start, qualified(_B, "center"))[qualified(_C, "center")] == -2.0
    fixed = ParameterSpec(value=1.0, vary=False)
    far = GaussianPeak(id="far", amplitude=fixed, center=ParameterSpec(value=500.0), sigma=fixed)
    here = GaussianPeak(id="here", amplitude=fixed, center=fixed, sigma=fixed)
    tie = LinearTie(
        target=here.ref.center,
        offset=-499.0,
        terms=(LinearTerm(source=far.ref.center, factor=1.0),),
    )
    axis = np.linspace(-10.0, 10.0, 101).tolist()
    assert lint_model(FitModel(components=(far, here)), axis).findings != ()
    assert lint_model(FitModel(components=(far, here), ties=(tie,)), axis).findings == ()


def _bowl_on_a_line(tie: RatioTie | LinearTie, level: ConstantBackground) -> FitResult:
    """Fit flat data with a bowl whose curvature follows a constant near zero.

    Returns:
        FitResult: The fit.
    """
    bowl = QuadraticBackground(
        id="bowl",
        amplitude=ParameterSpec(value=0.0, vary=False),
        center=ParameterSpec(value=0.3),
        offset=ParameterSpec(value=2.0),
    )
    x = np.linspace(-3.0, 3.0, 61)
    y = 2.0 + 1e-3 * (x - 0.3) ** 2
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(1.0,) * x.size,
        axis_unit="eV",
        value_unit="counts",
    )
    return fit_spectrum(
        FitRequest(model=FitModel(components=(level, bowl), ties=(tie,)), data=data)
    )


def test_the_vertex_check_follows_one_term_like_a_ratio() -> None:
    level = ConstantBackground(id="level", c=ParameterSpec(value=1e-3))
    bowl_amplitude = QuadraticBackground(
        id="bowl", amplitude=_HELD, center=_HELD, offset=_HELD
    ).ref.amplitude
    ratio = _bowl_on_a_line(RatioTie(target=bowl_amplitude, source=level.ref.c, factor=-2.0), level)
    linear = _bowl_on_a_line(
        LinearTie(target=bowl_amplitude, terms=(LinearTerm(source=level.ref.c, factor=-2.0),)),
        level,
    )
    assert undefined_vertices(ratio.uncertainty, ratio.request.model) != ()
    assert undefined_vertices(linear.uncertainty, linear.request.model) == undefined_vertices(
        ratio.uncertainty, ratio.request.model
    )


def test_the_vertex_check_ignores_a_term_that_never_varies() -> None:
    """A constant zero added to the sum changes neither the curvature nor its error."""
    level = ConstantBackground(id="level", c=ParameterSpec(value=1e-3))
    extra = ConstantBackground(id="extra", c=ParameterSpec(value=0.0, vary=False))
    bowl = QuadraticBackground(
        id="bowl",
        amplitude=_HELD,
        center=ParameterSpec(value=0.3),
        offset=ParameterSpec(value=2.0),
    )
    one = LinearTerm(source=level.ref.c, factor=-2.0)
    data = _bowl_on_a_line(LinearTie(target=bowl.ref.amplitude, terms=(one,)), level).request.data
    vertices = []
    for terms in ((one,), (LinearTerm(source=extra.ref.c, factor=1.0), one)):
        tie = LinearTie(target=bowl.ref.amplitude, terms=terms)
        model = FitModel(components=(level, extra, bowl), ties=(tie,))
        fit = fit_spectrum(FitRequest(model=model, data=data))
        vertices.append(undefined_vertices(fit.uncertainty, model))
    assert vertices[0] != ()
    assert vertices[1] == vertices[0]
    both = FitModel(
        components=(level, extra.model_copy(update={"c": ParameterSpec(value=0.0)}), bowl),
        ties=(LinearTie(target=bowl.ref.amplitude, terms=terms),),
    )
    assert undefined_vertices(fit.uncertainty, both) == ()  # needs a covariance


def test_the_standalone_longhand_writes_the_sum_out() -> None:
    """The written expression, run as code, gives the sum of the free values."""
    model = FitModel(components=(_A, _B, _C), ties=(_tie(0.25, -2.0, 0.1),))
    values = _values(model)
    position = list(parameter_names(model)).index(qualified(_C, "center"))
    code = ast.unparse(_value_of(position, values))
    # p holds the free parameters in model order: centres of a and b are p[1] and p[4]
    free = np.arange(10.0, 20.0).tolist()
    written = eval(code, {"p": free})  # noqa: S307  # code written one line above
    assert written == 0.1 + 0.25 * free[1] + -2.0 * free[4]


def test_the_shipped_sextet_has_a_standalone_form() -> None:
    values = _values(ALPHA_IRON_SEXTET.model)
    assert len(values) == len(parameter_names(ALPHA_IRON_SEXTET.model))
