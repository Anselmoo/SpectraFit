"""Background as a typed component, variants as a nuisance factor, static subtraction.

The static-subtraction flag is tested here as a typed value made from a `DeclaredSubtraction`;
its path into the report (the report step) is tested in `tests/test_report_build.py`.
"""

import logging
import math
import pickle
from collections.abc import Mapping, Sequence
from typing import assert_type, override

import numpy as np
import pytest
import spectrafit_core
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.batch_fixtures import is_drop_one_refit

from spectrafit.fitting import run as run_module
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.derived import DERIVED_QUANTITIES
from spectrafit.fitting.engine import Engine, Vector
from spectrafit.fitting.run import (
    BackgroundVariantFit,
    VariantFit,
    _tested_components,
    fit_background_variants,
)
from spectrafit.fitting.types import (
    EngineInfo,
    EngineOutcome,
    FitData,
    FitError,
    FitRequest,
    LmSettings,
    TrfSettings,
)
from spectrafit.fitting.values import values_of
from spectrafit.model.background import (
    BackgroundVariant,
    BackgroundVariants,
    DeclaredSubtraction,
    ExcludedVariant,
    QuantitySpread,
    SpreadError,
    StaticSubtraction,
    static_subtraction_flag,
    variant_models,
    variant_spread,
)
from spectrafit.model.catalogue import kernel_catalogue
from spectrafit.model.components import (
    ArctanStep,
    ConstantBackground,
    ErfcStep,
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    QuadraticBackground,
    free_parameter_names,
    get,
    parameter_names,
    qualified,
)
from spectrafit.synthetic import TemplateFitError, case_spec, generate, peak_height

TRUE_AMPLITUDE = 5.0
TRUE_CENTER = 0.3


def _peak() -> GaussianPeak:
    return GaussianPeak(
        id="g1",
        amplitude=ParameterSpec(value=4.0, min=0.0),
        center=ParameterSpec(value=0.0),
        sigma=ParameterSpec(value=1.0, min=0.05),
    )


def _variants() -> BackgroundVariants:
    return BackgroundVariants(
        base=FitModel(components=(_peak(),)),
        variants=(
            BackgroundVariant(
                name="constant",
                components=(ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),),
            ),
            BackgroundVariant(
                name="linear",
                components=(
                    LinearBackground(
                        id="bg",
                        slope=ParameterSpec(value=0.0),
                        intercept=ParameterSpec(value=0.0),
                    ),
                ),
            ),
        ),
    )


def _data(seed: int = 7) -> FitData:
    """A Gaussian on a sloped background with seeded noise.

    Args:
        seed (int): Seed of the noise generator.

    Returns:
        FitData: 201 points on [-10, 10].
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(-10.0, 10.0, 201)
    peak = TRUE_AMPLITUDE * np.exp(-0.5 * ((x - TRUE_CENTER) / 1.2) ** 2)
    y = peak + 0.05 * x + 1.0 + rng.normal(0.0, 0.02, x.size)
    return FitData(x=tuple(x.tolist()), y=tuple(y.tolist()), axis_unit="1", value_unit="1")


# ---------------------------------------------------------------- the constant component


def test_constant_background_uses_cores_parameter_name_and_role() -> None:
    node = spectrafit_core.constant("bg", c=1.0)
    assert set(node.parameters) == {"c"}
    model = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=1.0)),))
    assert parameter_names(model) == ("bg.c",)
    assert ConstantBackground.ROLE == "background"
    assert ConstantBackground.AMPLITUDE is None
    assert ConstantBackground.SHAPE == ()


def test_constant_background_evaluates_to_its_level_through_core() -> None:
    model = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=2.5)),))
    data = FitData(x=(0.0, 1.0, 2.0), y=(0.0, 0.0, 0.0), axis_unit="1", value_unit="1")
    values = CoreEngine().evaluate(model, data, {"bg.c": 2.5})
    assert values.tolist() == [2.5, 2.5, 2.5]


def test_model_with_constant_background_round_trips_through_json() -> None:
    model = FitModel(components=(_peak(), ConstantBackground(id="bg", c=ParameterSpec(value=1.0))))
    assert FitModel.model_validate_json(model.model_dump_json()) == model


# ---------------------------------------------------------------- the variant design


def test_variant_models_keep_the_peaks_and_swap_the_background() -> None:
    models = variant_models(_variants())
    assert len(models) == 2
    assert [parameter_names(m) for m in models] == [
        ("g1.amplitude", "g1.center", "g1.sigma", "bg.c"),
        ("g1.amplitude", "g1.center", "g1.sigma", "bg.slope", "bg.intercept"),
    ]
    assert all(m.components[0] == _peak() for m in models)


def test_base_background_is_replaced_not_kept() -> None:
    base = FitModel(
        components=(
            _peak(),
            LinearBackground(
                id="old", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
            ),
        )
    )
    design = BackgroundVariants(base=base, variants=_variants().variants)
    for model in variant_models(design):
        assert "old.slope" not in parameter_names(model)


def test_a_design_needs_at_least_two_variants() -> None:
    with pytest.raises(ValidationError):
        BackgroundVariants(base=FitModel(components=(_peak(),)), variants=_variants().variants[:1])


def test_a_design_needs_a_peak() -> None:
    background = ConstantBackground(id="bg", c=ParameterSpec(value=0.0))
    with pytest.raises(ValidationError, match="peak"):
        BackgroundVariants(base=FitModel(components=(background,)), variants=_variants().variants)


def test_variant_names_must_be_unique() -> None:
    first = _variants().variants[0]
    with pytest.raises(ValidationError, match="duplicate variant names"):
        BackgroundVariants(base=FitModel(components=(_peak(),)), variants=(first, first))


def test_a_variant_id_clashing_with_a_peak_is_refused_when_the_design_is_built() -> None:
    clash = BackgroundVariant(
        name="clash", components=(ConstantBackground(id="g1", c=ParameterSpec(value=0.0)),)
    )
    with pytest.raises(ValidationError, match="duplicate component ids"):
        BackgroundVariants(
            base=FitModel(components=(_peak(),)), variants=(_variants().variants[0], clash)
        )


def test_a_variant_cannot_hold_a_peak() -> None:
    with pytest.raises(ValidationError):
        BackgroundVariant.model_validate({"name": "bad", "components": [_peak().model_dump()]})


def test_design_round_trips_through_json() -> None:
    design = _variants()
    assert BackgroundVariants.model_validate_json(design.model_dump_json()) == design


def _edge(kind: type[ArctanStep | ErfcStep]) -> ArctanStep | ErfcStep:
    """Build an edge of the given kind with id ``edge``.

    Args:
        kind (type[ArctanStep | ErfcStep]): The edge class.

    Returns:
        ArctanStep | ErfcStep: The edge.
    """
    return kind(
        id="edge",
        amplitude=ParameterSpec(value=10.0),
        center=ParameterSpec(value=2.0),
        sigma=ParameterSpec(value=1.0, min=0.1),
    )


@given(
    edge_kind=st.sampled_from([ArctanStep, ErfcStep]),
    order=st.permutations(range(3)),
    count=st.integers(min_value=2, max_value=4),
)
def test_an_edge_has_its_own_role_and_every_background_variant_keeps_it(
    edge_kind: type[ArctanStep | ErfcStep], order: Sequence[int], count: int
) -> None:
    """An edge reports role ``edge``; every variant keeps it with the peaks; it is not a peak.

    The base holds a peak, an edge and a background in any order. Every variant model is the
    base without its background, in base order, followed by the variant's background; the
    expected list is built by class, not by role. A base with an edge and no peak is refused.

    Args:
        edge_kind (type[ArctanStep | ErfcStep]): The edge class.
        order (Sequence[int]): The order of peak, edge and background in the base.
        count (int): The number of variants.
    """
    roles = {entry.kind: entry.role for entry in kernel_catalogue()}
    assert (roles["arctan_step"], roles["erfc_step"]) == ("edge", "edge")
    old = LinearBackground(
        id="old", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
    )
    pool = (_peak(), _edge(edge_kind), old)
    base = tuple(pool[i] for i in order)
    variants = tuple(
        BackgroundVariant(
            name=f"v{i}", components=(ConstantBackground(id="bg", c=ParameterSpec(value=i)),)
        )
        for i in range(count)
    )
    design = BackgroundVariants(base=FitModel(components=base), variants=variants)
    kept = tuple(c for c in base if not isinstance(c, LinearBackground))
    assert [m.components for m in variant_models(design)] == [
        (*kept, *variant.components) for variant in variants
    ]
    with pytest.raises(ValidationError, match="peak"):
        BackgroundVariants(base=FitModel(components=(_edge(edge_kind), old)), variants=variants)


def test_the_peak_height_of_the_e1_truth_is_the_pre_peak_alone() -> None:
    """``H`` of the E1 truth is ``max |pre|`` on its axis; without a peak it is undefined.

    The expected height is the Gaussian of the ``pre`` component evaluated by numpy; the
    arctangent edge of E1 (amplitude 100) would raise it above 60 if it counted.
    """
    spec = case_spec("E1", 0)
    x = np.asarray(generate(spec).axis)
    pre = get(spec.model, "pre", GaussianPeak)
    expected = np.abs(
        pre.amplitude.value * np.exp(-0.5 * ((x - pre.center.value) / pre.sigma.value) ** 2)
    ).max()
    assert peak_height(spec.model, x, CoreEngine()) == pytest.approx(expected, rel=1e-12)
    no_peak = FitModel(components=tuple(c for c in spec.model.components if c.id != "pre"))
    with pytest.raises(TemplateFitError):
        peak_height(no_peak, x, CoreEngine())


# ---------------------------------------------------------------- the spread of derived quantities


def _fit_variants() -> BackgroundVariantFit:
    return fit_background_variants(_variants(), _data())


def test_a_background_variant_design_reports_the_spread_of_each_derived_quantity() -> None:
    fit = _fit_variants()
    cells = [values_of(v.result, _peak()) for v in fit.variants]
    values = {
        qualified(_peak(), "amplitude"): [c.amplitude.value for c in cells],
        qualified(_peak(), "center"): [c.center.value for c in cells],
    }
    spreads = [s for s in fit.spreads if s.name in values]

    assert [s.name for s in spreads] == list(values)
    for spread in spreads:
        per_variant = values[spread.name]
        assert spread.n_variants == 2
        assert spread.min == min(per_variant)
        assert spread.max == max(per_variant)
        assert spread.min <= spread.mean <= spread.max
        assert spread.mean == pytest.approx(sum(per_variant) / 2)
        # K = 2, sample SD (ddof = 1): |a - b| / sqrt(2)
        assert spread.sd == pytest.approx(abs(per_variant[0] - per_variant[1]) / math.sqrt(2))
        assert spread.sd > 0.0  # the two backgrounds really give different numbers
    # the linear variant has the true background form: it recovers the truth within 3 SE
    for fitted, truth in ((cells[1].amplitude, TRUE_AMPLITUDE), (cells[1].center, TRUE_CENTER)):
        assert fitted.engine_sigma is not None
        assert abs(fitted.value - truth) <= 3.0 * fitted.engine_sigma


def test_the_fit_is_seeded_and_repeatable() -> None:
    first = _fit_variants()
    second = _fit_variants()
    assert [v.result.outcome.parameters for v in first.variants] == [
        v.result.outcome.parameters for v in second.variants
    ]


def test_the_background_parameters_vary_in_the_joint_fit() -> None:
    for model in variant_models(_variants()):
        free = free_parameter_names(model)
        assert any(name.startswith("bg.") for name in free)


class _RecordingEngine:
    """The core engine that records every model it solves; optionally overrides the verdict.

    The drop-one refits are recorded apart in ``refits`` and solved by core unchanged.
    """

    def __init__(self, *, success: bool = True, message: str | None = None) -> None:
        self.models: list[FitModel] = []
        self.refits: list[FitModel] = []
        self._core = CoreEngine()
        self._success = success
        self._message = message

    @property
    def info(self) -> EngineInfo:
        return self._core.info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        return self._core.evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        if is_drop_one_refit(request):
            self.refits.append(request.model)
            return self._core.solve(request)
        self.models.append(request.model)
        outcome = self._core.solve(request)
        update: dict[str, bool | str] = {"success": self._success}
        if self._message is not None:
            update["message"] = self._message
        return outcome.model_copy(update=update)


def test_the_library_reports_one_spread_per_peak_parameter_in_model_order() -> None:
    fit = fit_background_variants(_variants(), _data())
    assert [v.name for v in fit.variants] == ["constant", "linear"]
    # the same peaks in every variant: no background parameter is a derived quantity
    assert [s.name for s in fit.spreads] == [
        *(qualified(_peak(), name) for name in ("amplitude", "center", "sigma")),
        *(f"{_peak().id}.{quantity}" for quantity in DERIVED_QUANTITIES),
    ]
    assert all(s.n_variants == 2 for s in fit.spreads)


def test_the_spreads_keep_the_edge_parameters_every_variant_shares() -> None:
    # Every variant keeps the edge, so its parameters are one quantity across the variants.
    rng = np.random.default_rng(11)
    x = np.linspace(-10.0, 10.0, 201)
    peak = TRUE_AMPLITUDE * np.exp(-0.5 * ((x - TRUE_CENTER) / 1.2) ** 2)
    step = 10.0 * (0.5 + np.arctan((x - 2.0) / 1.0) / np.pi)
    y = peak + step + 0.05 * x + 1.0 + rng.normal(0.0, 0.02, x.size)
    edge = _edge(ArctanStep)
    design = BackgroundVariants(
        base=FitModel(components=(_peak(), edge)), variants=_variants().variants
    )
    fit = fit_background_variants(
        design, FitData(x=tuple(x.tolist()), y=tuple(y.tolist()), axis_unit="1", value_unit="1")
    )
    assert [s.name for s in fit.spreads] == [
        *(qualified(_peak(), name) for name in ("amplitude", "center", "sigma")),
        *(qualified(edge, name) for name in ("amplitude", "center", "sigma")),
        *(f"{_peak().id}.{quantity}" for quantity in DERIVED_QUANTITIES),
    ]
    assert all(s.n_variants == 2 for s in fit.spreads)


def test_the_spreads_are_variant_spread_of_the_per_variant_values_bit_for_bit() -> None:
    fit = fit_background_variants(_variants(), _data())
    cells = [
        {
            **{p.name: p.value for p in v.result.outcome.parameters},
            **{d.name: d.value for d in v.result.derived},
        }
        for v in fit.variants
    ]
    values = {
        s.name: [value for cell in cells if (value := cell[s.name]) is not None]
        for s in fit.spreads
    }
    assert all(len(row) == len(fit.variants) for row in values.values())
    assert fit.spreads == variant_spread(values)


def test_every_variant_is_fitted_by_fit_spectrum_with_its_own_check() -> None:
    fit = fit_background_variants(_variants(), _data())
    assert [v.result.request.model for v in fit.variants] == list(variant_models(_variants()))
    assert all(v.result.request.data == _data() for v in fit.variants)
    assert all(v.result.stationarity.passed for v in fit.variants)
    assert all(v.result.outcome.success for v in fit.variants)


def test_clean_fits_give_no_warning() -> None:
    assert fit_background_variants(_variants(), _data()).warnings == ()


LOOSE = TrfSettings(convergence_tolerance=0.1)
"""Stops the solver 0.13 to 2 SE from the optimum: success=False, and both checks fail."""


def test_fewer_than_two_stationary_variants_raise_fit_error_naming_them() -> None:
    with pytest.raises(FitError, match="only 0 of 2 background variants") as caught:
        fit_background_variants(_variants(), _data(), settings=LOOSE)
    assert "constant, linear" in str(caught.value)
    assert "Next step" in str(caught.value)


def test_no_variant_can_be_named_to_stay_in_the_spread() -> None:
    """In 2.0.0a1 ``named_by`` is not accepted, so no variant is kept unsound."""
    background = (ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),)
    named = {"name": "constant", "components": background, "named_by": "ref-1"}
    with pytest.raises(ValidationError) as refused_variant:
        BackgroundVariant.model_validate(named)
    kept = {"variant": "constant", "kept": True, "named_by": "ref-1"}
    with pytest.raises(ValidationError) as refused_entry:
        ExcludedVariant.model_validate(kept)
    assert [(e["type"], e["loc"]) for e in refused_variant.value.errors()] == [
        ("extra_forbidden", ("named_by",))
    ]
    assert [(e["type"], e["loc"]) for e in refused_entry.value.errors()] == [
        ("extra_forbidden", ("kept",)),
        ("extra_forbidden", ("named_by",)),
    ]


def test_an_engine_that_claims_no_convergence_is_warned_about_even_when_the_check_passes() -> None:
    engine = _RecordingEngine(success=False, message="gave up")
    fit = fit_background_variants(_variants(), _data(), engine=engine)
    assert all(v.result.stationarity.passed for v in fit.variants)
    assert [(w.kind, w.variant) for w in fit.warnings] == [
        ("variant_not_converged", "constant"),
        ("variant_not_converged", "linear"),
    ]
    assert all("gave up" in w.message and w.variant in w.message for w in fit.warnings)
    # a stationary endpoint is not called untrustworthy, only unconfirmed
    assert all("passes the stationarity check" in w.message for w in fit.warnings)
    assert not any("cannot be trusted" in w.message for w in fit.warnings)
    assert len(fit.spreads) == 6
    assert all(s.n_variants == 2 and s.excluded == () for s in fit.spreads)


def test_a_variant_that_fails_both_ways_gets_one_warning_naming_both_causes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Both variants fail, so the fit refuses; each warning is logged first."""
    engine = _RecordingEngine(success=False, message="gave up")
    with (
        caplog.at_level(logging.INFO, logger="spectrafit.fitting.run"),
        pytest.raises(FitError, match="only 0 of 2 background variants"),
    ):
        fit_background_variants(_variants(), _data(), engine=engine, tau=1e-300)
    for name in ("constant", "linear"):
        logged = [r.getMessage() for r in caplog.records if f"variant {name}:" in r.getMessage()]
        assert len(logged) == 1
        assert "is not at rest: chi-squared can still fall" in logged[0]
        assert "no success" in logged[0]
        assert "gave up" in logged[0]
        assert "left out of the spread" in logged[0]


def test_an_injected_engine_is_used_for_every_variant() -> None:
    engine = _RecordingEngine()
    spy: Engine = engine
    fit = fit_background_variants(_variants(), _data(), engine=spy)
    assert engine.models == list(variant_models(_variants()))
    tested = sum(len(_tested_components(m)) for m in variant_models(_variants()))
    assert len(engine.refits) == tested
    assert {v.result.outcome.engine for v in fit.variants} == {CoreEngine().info}


def test_a_variant_that_cannot_be_checked_raises_fit_error_naming_it() -> None:
    four = FitData(x=(0.0, 1.0, 2.0, 3.0), y=(0.5, 1.0, 0.7, 0.5), axis_unit="1", value_unit="1")
    with pytest.raises(FitError, match="background variant constant") as caught:
        fit_background_variants(_variants(), four, engine=_RecordingEngine())
    assert "Next step" in str(caught.value)


def test_an_invalid_engine_result_raises_fit_error_naming_the_variant() -> None:
    class _InvalidEngine(_RecordingEngine):
        @override
        def solve(self, request: FitRequest) -> EngineOutcome:
            LmSettings(iteration_limit=-1)  # an engine-side contract breach
            return super().solve(request)

    with pytest.raises(FitError, match="background variant constant: the engine") as caught:
        fit_background_variants(_variants(), _data(), engine=_InvalidEngine())
    assert isinstance(caught.value.__cause__, ValidationError)


def test_a_non_finite_peak_value_is_refused_by_the_check_naming_the_variant() -> None:
    class _NanEngine(_RecordingEngine):
        @override
        def solve(self, request: FitRequest) -> EngineOutcome:
            outcome = super().solve(request)
            bad = tuple(
                p.model_copy(update={"value": math.nan})
                if p.name == qualified(_peak(), "center")
                else p
                for p in outcome.parameters
            )
            return outcome.model_copy(update={"parameters": bad})

    with pytest.raises(FitError, match="background variant constant"):
        fit_background_variants(_variants(), _data(), engine=_NanEngine())


def test_the_variant_fit_is_frozen_and_round_trips_through_json() -> None:
    fit = fit_background_variants(_variants(), _data())
    assert BackgroundVariantFit.model_validate_json(fit.model_dump_json()) == fit
    with pytest.raises(ValidationError):
        fit.model_copy().__setattr__("spreads", ())


def test_spread_of_one_quantity_by_hand() -> None:
    (spread,) = variant_spread({"a": [1.0, 2.0, 6.0]})
    assert spread == QuantitySpread(
        name="a", n_variants=3, mean=3.0, min=1.0, max=6.0, sd=math.sqrt(7.0)
    )


@pytest.mark.parametrize(
    "values",
    [
        {},
        {"a": [1.0]},
        {"a": []},
        {"a": [1.0, 2.0], "b": [1.0, 2.0, 3.0]},
        {"a": [1.0, math.nan]},
        {"a": [1.0, math.inf]},
        {"": [1.0, 2.0]},
    ],
)
def test_spread_refuses_input_it_cannot_summarise(values: Mapping[str, Sequence[float]]) -> None:
    with pytest.raises(SpreadError, match="Next step"):
        variant_spread(values)


def test_spread_messages_name_the_problem_and_the_next_step() -> None:
    cases: list[tuple[Mapping[str, Sequence[float]], str]] = [
        ({}, "No quantity was given. Next step: pass at least one quantity with its values."),
        (
            {"a": [1.0, 2.0], "b": [1.0]},
            (
                "The quantities have different numbers of variants. "
                "Next step: give every quantity one value per variant."
            ),
        ),
        (
            {"a": [1.0]},
            (
                "A spread needs at least 2 variants, got 1. "
                "Next step: fit at least two background variants."
            ),
        ),
        ({"": [1.0, 2.0]}, "A quantity name is empty. Next step: name every quantity."),
        (
            {"a": [1.0, math.nan]},
            (
                "A value of a is not finite. "
                "Next step: refit the variant whose value is missing or not finite."
            ),
        ),
    ]
    for values, expected in cases:
        with pytest.raises(SpreadError) as caught:
            variant_spread(values)
        assert str(caught.value) == expected


def test_spread_error_pickles() -> None:
    error = SpreadError("p", "n")
    copy = pickle.loads(pickle.dumps(error))  # noqa: S301  # our own bytes
    assert str(copy) == str(error)


_VALUES = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)
_SEQUENCES = st.lists(_VALUES, min_size=2, max_size=8)


@given(values=_SEQUENCES)
def test_spread_is_bounded_by_the_extremes(values: list[float]) -> None:
    (spread,) = variant_spread({"q": values})
    assert spread.min == min(values)
    assert spread.max == max(values)
    assert spread.min <= spread.mean <= spread.max
    assert spread.sd >= 0.0
    assert spread.n_variants == len(values)


@given(values=_SEQUENCES, data=st.data())
def test_spread_does_not_depend_on_the_order_of_the_variants(
    values: list[float], data: st.DataObject
) -> None:
    shuffled = data.draw(st.permutations(values))
    assert variant_spread({"q": values}) == variant_spread({"q": shuffled})


@given(values=_SEQUENCES, shift=st.floats(min_value=-1e3, max_value=1e3))
def test_a_common_shift_moves_the_mean_and_keeps_the_sd(values: list[float], shift: float) -> None:
    (base,) = variant_spread({"q": values})
    (moved,) = variant_spread({"q": [v + shift for v in values]})
    assert moved.sd == pytest.approx(base.sd, abs=1e-6)
    assert moved.mean == pytest.approx(base.mean + shift, abs=1e-6)


@given(values=_SEQUENCES, scale=st.floats(min_value=-100.0, max_value=100.0))
def test_a_common_scale_scales_the_sd_by_its_magnitude(values: list[float], scale: float) -> None:
    (base,) = variant_spread({"q": values})
    (scaled,) = variant_spread({"q": [v * scale for v in values]})
    assert scaled.sd == pytest.approx(abs(scale) * base.sd, rel=1e-9, abs=1e-6)


@given(value=_VALUES, count=st.integers(min_value=2, max_value=8))
def test_identical_variants_have_no_spread(value: float, count: int) -> None:
    (spread,) = variant_spread({"q": [value] * count})
    assert spread.sd == 0.0
    assert spread.min == spread.mean == spread.max == value


def test_each_quantity_is_summarised_on_its_own() -> None:
    first, second = variant_spread({"a": [1.0, 3.0], "b": [10.0, 10.0]})
    assert (first.name, first.mean, first.sd > 0) == ("a", 2.0, True)
    assert (second.name, second.mean, second.sd) == ("b", 10.0, 0.0)


# ---------------------------------------------------------------- static subtraction is flagged


SNIP = DeclaredSubtraction(method="snip", program="Athena", version="0.9.26")
"""A declared SNIP subtraction done in another program."""


def test_a_static_subtraction_produces_a_flag() -> None:
    model = FitModel(components=(_peak(),))
    flag = static_subtraction_flag(model, SNIP)
    assert isinstance(flag, StaticSubtraction)
    assert flag.flag == "static_background_subtraction"
    assert flag.method == "snip"
    assert flag.fitted_background == ()
    assert "snip" in flag.message
    assert "Athena" in flag.message
    assert "0.9.26" in flag.message
    assert flag.model_dump()["flag"] == "static_background_subtraction"


def test_the_flag_message_says_what_is_still_fitted() -> None:
    peak = _peak()
    constant = ConstantBackground(id="bg1", c=ParameterSpec(value=0.0))
    linear = LinearBackground(
        id="bg2", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
    )
    none = static_subtraction_flag(FitModel(components=(peak,)), SNIP)
    assert none is not None
    assert none.message == (
        "The background was subtracted statically by snip in Athena 0.9.26 before the fit; "
        "no background is fitted jointly with the peaks"
    )
    both = static_subtraction_flag(FitModel(components=(peak, constant, linear)), SNIP)
    assert both is not None
    assert both.fitted_background == ("bg1", "bg2")
    assert both.message == (
        "The background was subtracted statically by snip in Athena 0.9.26 before the fit; "
        "a residual background is still fitted (bg1, bg2)"
    )


@pytest.mark.parametrize("edge_kind", [ArctanStep, ErfcStep])
def test_the_flag_counts_a_fitted_edge_as_baseline_still_fitted(
    edge_kind: type[ArctanStep | ErfcStep],
) -> None:
    # The edge belongs to the baseline: a peak + edge fit after a static subtraction
    # still fits part of the baseline, so "no background is fitted jointly" would be false.
    flag = static_subtraction_flag(FitModel(components=(_peak(), _edge(edge_kind))), SNIP)
    assert flag is not None
    assert flag.fitted_background == ("edge",)
    assert flag.message == (
        "The background was subtracted statically by snip in Athena 0.9.26 before the fit; "
        "a residual background is still fitted (edge)"
    )


def test_no_static_subtraction_gives_no_flag() -> None:
    model = FitModel(components=(_peak(), ConstantBackground(id="bg", c=ParameterSpec(value=0.0))))
    assert static_subtraction_flag(model, None) is None


def test_the_flag_names_a_background_that_is_still_fitted() -> None:
    model = FitModel(components=(_peak(), ConstantBackground(id="bg", c=ParameterSpec(value=0.0))))
    declared = DeclaredSubtraction(method="airpls", program="pybaselines", version="1.1.0")
    flag = static_subtraction_flag(model, declared)
    assert flag is not None
    assert flag.method == "airpls"
    assert flag.fitted_background == ("bg",)


def test_the_flag_has_no_other_literal() -> None:
    with pytest.raises(ValidationError):
        StaticSubtraction.model_validate({"flag": "other", "method": "x", "message": "m"})


@pytest.mark.parametrize("field", ["program", "version"])
def test_an_empty_program_or_version_is_refused(field: str) -> None:
    given_fields = {"method": "snip", "program": "Athena", "version": "1", field: ""}
    with pytest.raises(ValidationError, match=field):
        DeclaredSubtraction.model_validate(given_fields)


@pytest.mark.parametrize("method", ["", "SNIP", "spline", "subtract_background"])
def test_a_method_outside_the_closed_list_is_refused(method: str) -> None:
    with pytest.raises(ValidationError, match="method"):
        DeclaredSubtraction.model_validate({"method": method, "program": "p", "version": "1"})


def test_a_declaration_is_hashable_and_takes_no_other_field() -> None:
    same = DeclaredSubtraction(method="snip", program="Athena", version="0.9.26")
    assert {SNIP: 1}[same] == 1
    with pytest.raises(ValidationError, match="extra"):
        DeclaredSubtraction.model_validate(
            {"method": "snip", "program": "p", "version": "1", "parameters": "x"}
        )


@pytest.mark.parametrize(
    "method",
    [
        "linear",
        "polynomial",
        "shirley",
        "tougaard",
        "asls",
        "airpls",
        "arpls",
        "modpoly",
        "snip",
        "rolling_ball",
    ],
)
def test_every_listed_method_is_declared_and_named_in_the_flag(method: str) -> None:
    declared = DeclaredSubtraction.model_validate(
        {"method": method, "program": "prog", "version": "2"}
    )
    flag = static_subtraction_flag(FitModel(components=(_peak(),)), declared)
    assert flag is not None
    assert flag.method == method
    assert f"by {method} in prog 2 before the fit" in flag.message


def test_public_types() -> None:
    assert_type(variant_models(_variants()), tuple[FitModel, ...])
    assert_type(variant_spread({"a": [1.0, 2.0]}), tuple[QuantitySpread, ...])
    assert_type(
        static_subtraction_flag(FitModel(components=(_peak(),)), SNIP), StaticSubtraction | None
    )


def _two_linear(peak: GaussianPeak) -> BackgroundVariants:
    """Two linear variants that differ only in start values, so both end stationary.

    Args:
        peak (GaussianPeak): The peak of the base model.

    Returns:
        BackgroundVariants: The design.
    """
    return BackgroundVariants(
        base=FitModel(components=(peak,)),
        variants=(
            BackgroundVariant(
                name="far",
                components=(
                    LinearBackground(
                        id="bg", slope=ParameterSpec(value=0.1), intercept=ParameterSpec(value=0.5)
                    ),
                ),
            ),
            BackgroundVariant(
                name="near",
                components=(
                    LinearBackground(
                        id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
                    ),
                ),
            ),
        ),
    )


def _dip_data() -> FitData:
    """A dip on a sloped background: a peak with amplitude >= 0 ends at its bound.

    The dip (depth 0.5, 25 noise sigmas) makes the unconstrained amplitude negative, so the bound 0
    is active at the fit's minimum. Core cuts bound-crossing steps, so a peak started at amplitude 1
    does not reach that bound; the test starts it on 0.

    Returns:
        FitData: Seeded data with sigma.
    """
    x = np.linspace(-5.0, 5.0, 201)
    noise = np.random.default_rng(7).normal(0.0, 0.02, x.size)
    y = 1.0 + 0.05 * x - 0.5 * np.exp(-0.5 * x**2) + noise
    return FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(0.02,) * x.size,
        axis_unit="1",
        value_unit="1",
    )


def test_a_peak_absorbed_at_its_bound_marks_the_spreads_it_cannot_determine() -> None:
    peak = GaussianPeak(
        id="g1",
        amplitude=ParameterSpec(value=0.0, min=0.0),
        center=ParameterSpec(value=0.0),
        sigma=ParameterSpec(value=1.0, min=0.05),
    )
    fit = fit_background_variants(_two_linear(peak), _dip_data())
    assert all(v.result.stationarity.passed for v in fit.variants)
    spreads = {s.name: s for s in fit.spreads}
    both = ("far", "near")
    assert spreads[qualified(peak, "amplitude")].at_bound == both
    assert spreads[qualified(peak, "amplitude")].undetermined == ()
    for shape in ("center", "sigma"):
        assert spreads[qualified(peak, shape)].undetermined == both
        assert spreads[qualified(peak, shape)].at_bound == ()
    assert all(s.fixed == () and s.excluded == () for s in fit.spreads)


def test_a_fixed_peak_parameter_marks_its_spread_as_fixed() -> None:
    peak = _peak().model_copy(update={"center": ParameterSpec(value=TRUE_CENTER, vary=False)})
    fit = fit_background_variants(_two_linear(peak), _data())
    spreads = {s.name: s for s in fit.spreads}
    centre = spreads[qualified(peak, "center")]
    assert (centre.sd, centre.min, centre.max) == (0.0, TRUE_CENTER, TRUE_CENTER)
    assert centre.fixed == ("far", "near")
    assert all(s.fixed == () for name, s in spreads.items() if name != centre.name)


def test_a_duplicated_cell_raises_fit_error_naming_the_variant() -> None:
    """A duplicated cell breaks the T0 contract of `FitResult`; the FitError names the variant."""

    class _DuplicatingEngine(_RecordingEngine):
        @override
        def solve(self, request: FitRequest) -> EngineOutcome:
            outcome = super().solve(request)
            (centre,) = [p for p in outcome.parameters if p.name == qualified(_peak(), "center")]
            return outcome.model_copy(update={"parameters": (*outcome.parameters, centre)})

    with pytest.raises(
        FitError, match="background variant constant: the engine returned a result"
    ) as caught:
        fit_background_variants(_variants(), _data(), engine=_DuplicatingEngine())
    cause = caught.value.__cause__
    assert isinstance(cause, ValidationError)
    assert "the uncertainty must name the parameters of the outcome" in str(cause)


def test_a_missing_cell_raises_fit_error_naming_the_variant_and_the_parameter() -> None:
    """The stationarity check refuses an endpoint that does not name every model parameter."""
    centre = qualified(_peak(), "center")

    class _DroppingEngine(_RecordingEngine):
        @override
        def solve(self, request: FitRequest) -> EngineOutcome:
            outcome = super().solve(request)
            kept = tuple(p for p in outcome.parameters if p.name != centre)
            return outcome.model_copy(update={"parameters": kept})

    with pytest.raises(
        FitError, match="background variant constant: the stationarity check"
    ) as caught:
        fit_background_variants(_variants(), _data(), engine=_DroppingEngine())
    assert f"missing ['{centre}']" in str(caught.value)


def test_a_variant_fit_without_a_peak_cell_raises_a_fit_error_naming_the_variant() -> None:
    """A cell the contracts should guarantee is still refused by name, never by StopIteration."""
    fit = _fit_variants().variants[0]
    centre = qualified(_peak(), "center")
    outcome = fit.result.outcome.model_copy(
        update={"parameters": tuple(p for p in fit.result.outcome.parameters if p.name != centre)}
    )
    broken = VariantFit.model_construct(
        name=fit.name, result=fit.result.model_copy(update={"outcome": outcome})
    )
    with pytest.raises(FitError, match=f"background variant {fit.name}: .* {centre}"):
        run_module._cell(broken, centre)  # noqa: SLF001  # the guard is private by design


def test_a_derived_quantity_one_variant_lacks_has_no_spread() -> None:
    """A height, area or FWHM joins the spreads only when every counted variant has it.

    A variant whose engine derived nothing (or whose value is not finite) leaves those
    quantities out; the parameters keep their spreads.
    """
    fit = fit_background_variants(_variants(), _data())
    first, second = fit.variants
    bare = VariantFit(name=second.name, result=second.result.model_copy(update={"derived": ()}))

    values = run_module._derived_values([first, bare])  # noqa: SLF001  # the rule under test

    assert values == {}
    assert run_module._derived_values([first, second]) == {  # noqa: SLF001  # the same rule
        d.name: [d.value, e.value]
        for d, e in zip(first.result.derived, second.result.derived, strict=True)
    }


def test_a_derived_spread_carries_the_marks_of_the_parameters_it_depends_on() -> None:
    """Three variants, the width at its lower bound of 1.2 in the linear one.

    The area and FWHM depend on the width, so their spreads mark the linear variant at a
    bound, as the width's spread does; the height depends on the amplitude only and carries no
    mark. The quadratic variant ends non-stationary and is left out of every spread.
    """
    peak = GaussianPeak(
        id="g1",
        amplitude=ParameterSpec(value=4.0, min=0.0),
        center=ParameterSpec(value=0.0),
        sigma=ParameterSpec(value=1.5, min=1.2),
    )
    design = BackgroundVariants(
        base=FitModel(components=(peak,)),
        variants=(
            *_variants().variants,
            BackgroundVariant(
                name="quadratic",
                components=(
                    QuadraticBackground(
                        id="bg",
                        amplitude=ParameterSpec(value=0.0),
                        center=ParameterSpec(value=0.0),
                        offset=ParameterSpec(value=0.0),
                    ),
                ),
            ),
        ),
    )
    fit = fit_background_variants(design, _data())
    spreads = {spread.name: spread for spread in fit.spreads}
    width = spreads[qualified(peak, "sigma")]

    assert width.at_bound == ("linear",)
    assert spreads["g1.area"].at_bound == width.at_bound
    assert spreads["g1.fwhm"].at_bound == width.at_bound
    assert spreads["g1.height"].at_bound == ()
    assert all(spreads[f"g1.{q}"].excluded == width.excluded for q in DERIVED_QUANTITIES)
    assert [e.variant for e in width.excluded] == ["quadratic"]
    assert all(spreads[f"g1.{q}"].fixed == () for q in DERIVED_QUANTITIES)
