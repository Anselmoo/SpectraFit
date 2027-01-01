"""Typed ties on `FitModel.ties` and their lowering to core expressions.

The closed tie set (offset, ratio, area ratio) lowers to spectrafit-core 0.1.3
``Parameter.expr`` strings in `spectrafit.fitting._core`,
and the same arithmetic runs in `apply_ties` because core's `evaluate` does not apply ties.
A model without ties keeps its serialized bytes, so no stored fit changes.
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from spectrafit.assess.profile import _fixed_model  # the rebuild under test
from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting._core import (
    _MODEL_TYPES,
    CoreEngine,
    require_known_names,
    tie_expressions,
    to_graph,
)
from spectrafit.fitting.seed import SetStart, apply_patches
from spectrafit.model.background import BackgroundVariant, BackgroundVariants, variant_models
from spectrafit.model.components import (
    ArctanStep,
    AreaRatioTie,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LorentzianPeak,
    OffsetTie,
    ParameterSpec,
    ParamRef,
    RatioTie,
    UnknownParameterError,
    apply_ties,
    component_by_id,
    get,
    ordered_ties,
    parameter_names,
    parameter_specs,
    qualified,
    tie_terms,
)
from spectrafit.synthetic.scenarios import _with_value  # the rebuild under test
from spectrafit.synthetic.template import peak_height, peak_part, with_values

_FREE = ParameterSpec(value=1.0)
_HELD = ParameterSpec(value=1.0, vary=False)


def _peak(component_id: str, spec: ParameterSpec = _FREE) -> GaussianPeak:
    return GaussianPeak(id=component_id, amplitude=spec, center=spec, sigma=spec)


def _name(model: FitModel, ref: ParamRef) -> str:
    return qualified(component_by_id(model, ref.id), ref.param)


_MAJOR = GaussianPeak(
    id="major",
    amplitude=ParameterSpec(value=80.0, min=0.0),
    center=ParameterSpec(value=458.4),
    sigma=ParameterSpec(value=1.0, min=0.1),
)
_MINOR = _peak("minor", _HELD)
_BG = ConstantBackground(id="bg", c=ParameterSpec(value=1.0))


def _doublet_ties(
    delta: float = 5.7, ratio: float = 0.5
) -> tuple[OffsetTie, RatioTie, AreaRatioTie]:
    return (
        OffsetTie(target=_MINOR.ref.center, source=_MAJOR.ref.center, delta=delta),
        RatioTie(target=_MINOR.ref.sigma, source=_MAJOR.ref.sigma, factor=1.0),
        AreaRatioTie(target_component="minor", source_component="major", factor=ratio),
    )


def _doublet(delta: float = 5.7, ratio: float = 0.5) -> FitModel:
    return FitModel(components=(_BG, _MAJOR, _MINOR), ties=_doublet_ties(delta, ratio))


def _gauss(x: np.ndarray, amplitude: float, center: float, sigma: float) -> np.ndarray:
    return amplitude * np.exp(-((x - center) ** 2) / (2.0 * sigma * sigma))


def _data(seed: int, delta: float = 5.7, ratio: float = 0.5) -> FitData:
    x = np.linspace(450.0, 472.0, 441)
    rng = np.random.default_rng(seed)
    y = 5.0 + _gauss(x, 100.0, 458.8, 0.8) + _gauss(x, 100.0 * ratio, 458.8 + delta, 0.8)
    return FitData(
        x=tuple(x), y=tuple(y + rng.normal(0.0, 1.0, x.size)), axis_unit="1", value_unit="1"
    )


def test_a_model_without_ties_keeps_its_serialized_bytes() -> None:
    model = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=2.0)),))
    assert model.model_dump_json() == (
        '{"components":[{"kind":"constant","id":"bg",'
        '"c":{"value":2.0,"min":null,"max":null,"vary":true}}]}'
    )
    assert model.ties == ()


def test_a_model_with_ties_round_trips_through_json() -> None:
    model = _doublet()
    assert '"ties"' in model.model_dump_json()
    assert FitModel.model_validate_json(model.model_dump_json()) == model


def test_a_tied_target_must_not_vary() -> None:
    free_minor = _peak("minor")
    tie = OffsetTie(target=free_minor.ref.center, source=_MAJOR.ref.center, delta=1.0)
    with pytest.raises(ValidationError, match="needs vary=False"):
        FitModel(components=(_MAJOR, free_minor), ties=(tie,))


@pytest.mark.parametrize(
    ("tie", "message"),
    [
        (
            OffsetTie(
                target=ParamRef(kind="gaussian", id="ghost", param="center"),
                source=_MAJOR.ref.center,
                delta=1.0,
            ),
            "does not have",
        ),
        (
            OffsetTie(
                target=ParamRef(kind="lorentzian", id="minor", param="center"),
                source=_MAJOR.ref.center,
                delta=1.0,
            ),
            "but it is gaussian",
        ),
        (
            OffsetTie(
                target=ParamRef(kind="gaussian", id="minor", param="width"),
                source=_MAJOR.ref.center,
                delta=1.0,
            ),
            "does not have",
        ),
        (
            RatioTie(target=_MINOR.ref.center, source=_MINOR.ref.sigma, factor=1.0),
            "reads its own component",
        ),
    ],
)
def test_a_tie_must_name_parameters_of_other_components(
    tie: OffsetTie | RatioTie, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        FitModel(components=(_MAJOR, _MINOR), ties=(tie,))


def test_a_parameter_is_tied_at_most_once() -> None:
    first = OffsetTie(target=_MINOR.ref.center, source=_MAJOR.ref.center, delta=1.0)
    second = RatioTie(target=_MINOR.ref.center, source=_MAJOR.ref.center, factor=1.0)
    with pytest.raises(ValidationError, match="tied twice"):
        FitModel(components=(_MAJOR, _MINOR), ties=(first, second))


def test_ties_must_not_form_a_cycle_between_components() -> None:
    a, b = _peak("a", _HELD), _peak("b", _HELD)
    ties = (
        OffsetTie(target=b.ref.center, source=a.ref.center, delta=1.0),
        RatioTie(target=a.ref.sigma, source=b.ref.sigma, factor=1.0),
    )
    with pytest.raises(ValidationError, match="cycle between components"):
        FitModel(components=(a, b), ties=ties)


def test_an_area_tie_needs_two_peaks_of_one_area_kind() -> None:
    lorentz = LorentzianPeak(id="minor", amplitude=_HELD, center=_HELD, sigma=_HELD)
    step = ArctanStep(id="minor", amplitude=_HELD, center=_HELD, sigma=_HELD)
    tie = AreaRatioTie(target_component="minor", source_component="major", factor=0.5)
    with pytest.raises(ValidationError, match="two peaks of one kind"):
        FitModel(components=(_MAJOR, lorentz), ties=(tie,))
    with pytest.raises(ValidationError, match="arctan_step"):
        FitModel(components=(_MAJOR, step), ties=(tie,))


def test_an_area_tie_needs_a_width_that_is_fixed_or_tied() -> None:
    minor = GaussianPeak(id="minor", amplitude=_HELD, center=_HELD, sigma=_FREE)
    tie = AreaRatioTie(target_component="minor", source_component="major", factor=0.5)
    with pytest.raises(ValidationError, match="fixed or tied"):
        FitModel(components=(_MAJOR, minor), ties=(tie,))
    assert FitModel(components=(_MAJOR, _MINOR), ties=(tie,)).ties == (tie,)


def test_an_area_tie_factor_is_positive() -> None:
    with pytest.raises(ValidationError):
        AreaRatioTie(target_component="minor", source_component="major", factor=0.0)


def test_the_terms_of_an_area_tie_to_a_component_the_model_lacks_name_it() -> None:
    ghost = AreaRatioTie(target_component="ghost", source_component="major", factor=0.5)
    with pytest.raises(
        ValueError, match="an area tie names 'ghost', which the model does not have"
    ):
        tie_terms(_doublet(), ghost)


def test_ties_lower_to_core_expressions_over_existing_kernels() -> None:
    model = _doublet()
    major, minor = _MAJOR.ref, _MINOR.ref
    assert tie_expressions(model) == {
        _name(model, minor.center): f"{_name(model, major.center)} + 5.7",
        _name(model, minor.sigma): f"1.0 * {_name(model, major.sigma)}",
        _name(model, minor.amplitude): (
            f"0.5 * {_name(model, major.amplitude)} * {_name(model, major.sigma)}"
            f" / (1.0 * {_name(model, major.sigma)})"
        ),
    }
    graph = to_graph(model)
    assert {component.kind for component in model.components} <= set(_MODEL_TYPES)
    assert {node.model_type for node in graph.nodes} <= set(_MODEL_TYPES.values())
    assert len(graph.nodes) == len(model.components)
    assert not graph.expr_edges


def test_an_area_tie_writes_a_fixed_width_as_its_value() -> None:
    minor = GaussianPeak(
        id="minor", amplitude=_HELD, center=_HELD, sigma=ParameterSpec(value=1.25, vary=False)
    )
    tie = AreaRatioTie(target_component="minor", source_component="major", factor=0.5)
    model = FitModel(components=(_MAJOR, minor), ties=(tie,))
    major = _MAJOR.ref
    assert tie_expressions(model) == {
        _name(model, minor.ref.amplitude): (
            f"0.5 * {_name(model, major.amplitude)} * {_name(model, major.sigma)} / 1.25"
        )
    }


def test_a_model_without_ties_lowers_to_the_graph_it_had() -> None:
    model = FitModel(components=(_BG, _MAJOR))
    graph = to_graph(model)
    assert all(p.expr is None for node in graph.nodes for p in node.parameters.values())


def test_ties_are_ordered_after_the_ties_they_read() -> None:
    a, b, c = _peak("a"), _peak("b", _HELD), _peak("c", _HELD)
    late = OffsetTie(target=c.ref.center, source=b.ref.center, delta=1.0)
    early = OffsetTie(target=b.ref.center, source=a.ref.center, delta=2.0)
    model = FitModel(components=(a, b, c), ties=(late, early))
    assert ordered_ties(model) == (early, late)
    values = dict.fromkeys(parameter_names(model), 0.0)
    assert apply_ties(model, values)[_name(model, c.ref.center)] == 3.0


@settings(deadline=None, max_examples=25)
@given(
    delta=st.floats(2.0, 9.0),
    ratio=st.floats(0.2, 1.0),
    seed=st.integers(0, 2**31 - 1),
)
def test_a_tied_fit_holds_the_ties_exactly(delta: float, ratio: float, seed: int) -> None:
    model = _doublet(delta, ratio)
    outcome = CoreEngine().solve(FitRequest(model=model, data=_data(seed, delta, ratio)))
    values = {cell.name: cell.value for cell in outcome.parameters}
    major, minor = _MAJOR.ref, _MINOR.ref

    def v(ref: ParamRef) -> float:
        return values[_name(model, ref)]

    area_ratio = (v(minor.amplitude) * v(minor.sigma)) / (v(major.amplitude) * v(major.sigma))
    assert area_ratio == pytest.approx(ratio, rel=1e-12)
    assert v(minor.center) - v(major.center) == pytest.approx(delta, abs=1e-12)
    assert v(minor.sigma) == v(major.sigma)
    # The Python arithmetic gives core's tied values.
    assert apply_ties(model, values) == pytest.approx(values, rel=1e-15, abs=0.0)


@pytest.mark.parametrize("kind", [GaussianPeak, LorentzianPeak])
def test_apply_ties_gives_core_values_for_an_area_tie_at_unequal_widths(
    kind: type[GaussianPeak | LorentzianPeak],
) -> None:
    major = kind(
        id="major",
        amplitude=ParameterSpec(value=80.0, min=0.0),
        center=ParameterSpec(value=458.4),
        sigma=ParameterSpec(value=1.0, min=0.1),
    )
    minor = kind(
        id="minor",
        amplitude=_HELD,
        center=_HELD,
        sigma=ParameterSpec(value=1.25, vary=False),
    )
    ties = (
        OffsetTie(target=minor.ref.center, source=major.ref.center, delta=5.7),
        AreaRatioTie(target_component="minor", source_component="major", factor=0.5),
    )
    model = FitModel(components=(_BG, major, minor), ties=ties)
    outcome = CoreEngine().solve(FitRequest(model=model, data=_data(seed=11)))
    assert outcome.success
    values = {cell.name: cell.value for cell in outcome.parameters}
    assert values[_name(model, minor.ref.sigma)] == 1.25
    assert apply_ties(model, values) == pytest.approx(values, rel=1e-15, abs=0.0)
    area = 0.5 * values[_name(model, major.ref.amplitude)] * values[_name(model, major.ref.sigma)]
    assert values[_name(model, minor.ref.amplitude)] == pytest.approx(area / 1.25, rel=1e-12)


def test_a_tied_fit_counts_only_the_free_parameters() -> None:
    model = _doublet()
    data = _data(seed=1)
    outcome = CoreEngine().solve(FitRequest(model=model, data=data))
    assert outcome.dof == len(data.x) - 4
    assert outcome.covariance is not None
    held = {_name(model, ref) for ref in (_MINOR.ref.center, _MINOR.ref.sigma)}
    assert held.isdisjoint(outcome.covariance.names)
    assert all(not cell.vary for cell in outcome.parameters if cell.name.startswith("minor"))


def test_a_tied_fit_passes_the_stationarity_check() -> None:
    result = fit_spectrum(FitRequest(model=_doublet(), data=_data(seed=2)))
    assert result.outcome.success
    assert result.stationarity.passed
    assert not result.warnings


def test_evaluate_of_a_tied_model_needs_a_value_for_every_parameter() -> None:
    """A tied model is evaluated from complete values: a missing free one is named."""
    model = _doublet()
    missing = _name(model, _BG.ref.c)
    values = dict.fromkeys(parameter_names(model), 1.0)
    del values[missing]
    with pytest.raises(UnknownParameterError) as raised:
        CoreEngine().evaluate(model, _data(seed=0), values)
    assert str(raised.value) == (
        f"the caller gave no value for '{missing}'. "
        "Next step: give a value for every parameter of the model."
    )


def test_a_complete_check_reads_the_names_once() -> None:
    """``complete`` takes any iterable of names, a one-shot iterator too."""
    model = _doublet()
    names = parameter_names(model)
    require_known_names(model, iter(names), complete=True)
    with pytest.raises(UnknownParameterError) as raised:
        require_known_names(model, iter(names[1:]), complete=True)
    assert str(raised.value).startswith(f"the caller gave no value for '{names[0]}'. ")


def test_evaluate_applies_the_ties_before_core() -> None:
    model = _doublet()
    data = _data(seed=0)
    values = dict.fromkeys(parameter_names(model), 1.0)
    values |= {_name(model, _MAJOR.ref.center): 458.8, _name(model, _MAJOR.ref.amplitude): 90.0}
    stale = values | {_name(model, _MINOR.ref.amplitude): -7.0}
    engine = CoreEngine()
    resolved = apply_ties(model, values)
    assert np.array_equal(
        engine.evaluate(model, data, stale), engine.evaluate(model, data, resolved)
    )
    peak = _name(model, _MINOR.ref.center)
    assert resolved[peak] == pytest.approx(458.8 + 5.7)


def test_the_tied_fit_agrees_with_a_hand_written_scipy_doublet() -> None:
    """Oracle: scipy least squares on the doublet written with four free parameters."""
    from scipy.optimize import least_squares  # noqa: PLC0415  # dev-only oracle

    data = _data(seed=7)
    x, y = np.asarray(data.x), np.asarray(data.y)

    def residual(p: np.ndarray) -> np.ndarray:
        c, amplitude, center, sigma = p
        doublet = _gauss(x, amplitude, center, sigma) + _gauss(
            x, 0.5 * amplitude, center + 5.7, sigma
        )
        return c + doublet - y

    oracle = least_squares(residual, x0=[1.0, 80.0, 458.4, 1.0], xtol=1e-15, ftol=1e-15, gtol=1e-15)
    model = _doublet()
    outcome = CoreEngine().solve(FitRequest(model=model, data=data))
    values = {cell.name: cell.value for cell in outcome.parameters}
    refs = (_BG.ref.c, _MAJOR.ref.amplitude, _MAJOR.ref.center, _MAJOR.ref.sigma)
    ours = [values[_name(model, ref)] for ref in refs]
    assert ours == pytest.approx(list(oracle.x), rel=1e-6)
    assert outcome.rss == pytest.approx(float(np.sum(oracle.fun**2)), rel=1e-9)


def test_model_rebuilds_keep_the_ties() -> None:
    model = _doublet()
    fixed = _fixed_model(model, _name(model, _MAJOR.ref.sigma), 0.8, {})
    assert fixed.ties == model.ties
    patched = apply_patches(
        model,
        (SetStart(component="major", parameter="center", spec=ParameterSpec(value=458.0)),),
    )
    assert patched.ties == model.ties
    variants = tuple(
        BackgroundVariant(
            name=f"constant_{k}",
            components=(ConstantBackground(id="bg2", c=ParameterSpec(value=float(k))),),
        )
        for k in range(2)
    )
    design = BackgroundVariants(base=model, variants=variants)
    assert all(m.ties == model.ties for m in variant_models(design))
    held = get(fixed, "major", GaussianPeak).sigma
    assert (held.value, held.vary) == (0.8, False)
    center = _name(model, _MAJOR.ref.center)
    moved = with_values(model, {center: 459.0})
    assert moved.ties == model.ties
    assert get(moved, "major", GaussianPeak).center.value == 459.0
    assert _with_value(model, center, 459.0).ties == model.ties


def test_the_peak_part_keeps_only_the_ties_among_its_peaks() -> None:
    model = _doublet()
    assert peak_part(model).ties == model.ties
    assert [c.id for c in peak_part(model).components] == ["major", "minor"]
    to_background = RatioTie(
        target=ParamRef(kind="gaussian", id="major", param="amplitude"),
        source=ParamRef(kind="constant", id="bg", param="c"),
        factor=2.0,
    )
    mixed = FitModel(
        components=(_BG, _MAJOR.model_copy(update={"amplitude": _HELD}), _MINOR),
        ties=(to_background, _doublet_ties()[0]),
    )
    assert peak_part(mixed).ties == (_doublet_ties()[0],)


def test_the_peak_height_reads_a_tied_peak_at_its_tied_value() -> None:
    model = _doublet(ratio=1.0)
    x = np.linspace(450.0, 472.0, 441)
    values = {name: spec.value for name, spec in parameter_specs(model)}
    resolved = with_values(model, apply_ties(model, values))
    assert peak_height(model, x, CoreEngine()) == peak_height(resolved, x, CoreEngine())
