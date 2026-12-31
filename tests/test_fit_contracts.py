"""Contracts of the fit seam: Engine port, request/result models, core adapter.

These tests pin the types the rest of the fit code builds against. They test shapes and invariants
only; numbers (recovery, stationarity) are tested in other files.
"""

import math
from typing import assert_type

import numpy as np
import pytest
import spectrafit_core
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.uncertainty_fixtures import uncertainty_for

from spectrafit.fitting import (
    Engine,
    EngineInfo,
    EngineOutcome,
    FitData,
    FitRequest,
    FitResult,
    FittedParameter,
    StationarityCheck,
    StationarityWarning,
)
from spectrafit.fitting._core import CoreEngine, to_graph, weighted_rss
from spectrafit.fitting.sigma_policy import parameter_sigmas
from spectrafit.model.components import (
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    free_parameter_names,
    parameter_names,
    parameter_specs,
)
from spectrafit.project.uncertainty import Covariance


def _model() -> FitModel:
    """Gaussian on a linear background, amplitude bounded below by 0.

    Returns:
        FitModel: Two components.
    """
    return FitModel(
        components=(
            GaussianPeak(
                id="g1",
                amplitude=ParameterSpec(value=1.0, min=0.0),
                center=ParameterSpec(value=0.0),
                sigma=ParameterSpec(value=1.0, min=0.01),
            ),
            LinearBackground(
                id="bg",
                slope=ParameterSpec(value=0.0),
                intercept=ParameterSpec(value=0.0, vary=False),
            ),
        )
    )


def _data() -> FitData:
    """Noise-free Gaussian (height 1.5) on a sloped background.

    Returns:
        FitData: 101 points.
    """
    x = np.linspace(-5.0, 5.0, 101)
    y = 1.5 * np.exp(-0.5 * (x - 0.3) ** 2 / 0.8**2) + 0.1 * x
    return FitData(x=tuple(x.tolist()), y=tuple(y.tolist()), axis_unit="1", value_unit="1")


def _check(*, passed: bool) -> StationarityCheck:
    """A check block that passes or fails.

    Args:
        passed (bool): Whether the predicted decrease is within tau.

    Returns:
        StationarityCheck: A minimal consistent block.
    """
    predicted = 1e-6 if passed else 0.5
    return StationarityCheck(
        chi2=1.0,
        dof=10,
        decrease_kind="delta_chi2",
        predicted_decrease=predicted,
        gn_rel=predicted,
        realised_decrease=predicted / 2,
        tau=1e-3,
        passed=passed,
    )


def test_core_engine_satisfies_the_engine_port() -> None:
    engine: Engine = CoreEngine()
    assert_type(engine.info, EngineInfo)
    assert engine.info.name == "spectrafit-core"


def test_engine_outcome_types_of_the_core_adapter() -> None:
    outcome = CoreEngine().solve(FitRequest(model=_model(), data=_data()))
    assert_type(outcome, EngineOutcome)
    assert [p.name for p in outcome.parameters] == list(parameter_names(_model()))
    assert outcome.dof == 101 - len(free_parameter_names(_model()))
    assert outcome.covariance is not None
    assert set(outcome.covariance.names) <= set(parameter_names(_model()))


def test_parameter_names_are_qualified_in_model_order() -> None:
    assert parameter_names(_model()) == (
        "g1.amplitude",
        "g1.center",
        "g1.sigma",
        "bg.slope",
        "bg.intercept",
    )
    assert free_parameter_names(_model()) == ("g1.amplitude", "g1.center", "g1.sigma", "bg.slope")


def test_component_roles_are_declared() -> None:
    assert GaussianPeak.ROLE == "peak"
    assert GaussianPeak.AMPLITUDE == "amplitude"
    assert GaussianPeak.SHAPE == ("center", "sigma")
    assert LinearBackground.ROLE == "background"
    assert LinearBackground.AMPLITUDE is None


def test_model_round_trips_through_json_with_its_discriminator() -> None:
    model = _model()
    assert FitModel.model_validate_json(model.model_dump_json()) == model


def test_duplicate_component_ids_are_refused() -> None:
    p = ParameterSpec(value=0.0)
    with pytest.raises(ValidationError, match="duplicate component ids"):
        FitModel(
            components=(
                LinearBackground(id="bg", slope=p, intercept=p),
                LinearBackground(id="bg", slope=p, intercept=p),
            )
        )


@given(
    st.floats(-1e6, 1e6),
    st.floats(-1e6, 1e6),
    st.floats(-1e6, 1e6),
)
def test_parameter_spec_accepts_exactly_values_inside_its_bounds(
    value: float, a: float, b: float
) -> None:
    low, high = min(a, b), max(a, b)
    inside = low < high and low <= value <= high
    if inside:
        assert ParameterSpec(value=value, min=low, max=high).value == value
    else:
        with pytest.raises(ValidationError):
            ParameterSpec(value=value, min=low, max=high)


@given(st.integers(2, 20), st.integers(2, 20))
def test_fit_data_refuses_unequal_lengths(n_x: int, n_y: int) -> None:
    x = tuple(float(i) for i in range(n_x))
    y = tuple(float(i) for i in range(n_y))
    if n_x == n_y:
        assert FitData(x=x, y=y, axis_unit="1", value_unit="1").x == x
    else:
        with pytest.raises(ValidationError):
            FitData(x=x, y=y, axis_unit="1", value_unit="1")


def test_fit_data_refuses_non_positive_sigma() -> None:
    with pytest.raises(ValidationError, match="sigma must be finite and positive"):
        FitData(x=(0.0, 1.0), y=(0.0, 1.0), sigma=(1.0, 0.0), axis_unit="1", value_unit="1")


def test_covariance_must_be_square_with_non_negative_diagonal() -> None:
    assert Covariance(names=("a", "b"), matrix=((1.0, None), (None, 2.0))).names == ("a", "b")
    with pytest.raises(ValidationError, match="must be 2 x 2"):
        Covariance(names=("a", "b"), matrix=((1.0,),))
    with pytest.raises(ValidationError, match="diagonal entry 0 is negative"):
        Covariance(names=("a",), matrix=((-1.0,),))
    with pytest.raises(ValidationError, match="not finite"):
        Covariance(names=("a",), matrix=((math.inf,),))


def test_stationarity_check_passed_must_match_tau() -> None:
    with pytest.raises(ValidationError, match="passed must equal"):
        StationarityCheck(
            chi2=1.0,
            dof=1,
            decrease_kind="delta_chi2",
            predicted_decrease=1.0,
            gn_rel=1.0,
            realised_decrease=0.0,
            tau=1e-3,
            passed=True,
        )


def test_stationarity_check_held_and_excluded_are_disjoint() -> None:
    with pytest.raises(ValidationError, match="held and excluded overlap"):
        StationarityCheck(
            chi2=1.0,
            dof=1,
            decrease_kind="delta_chi2",
            predicted_decrease=0.0,
            gn_rel=0.0,
            realised_decrease=0.0,
            tau=1e-3,
            passed=True,
            held=("g1.center",),
            excluded=("g1.center",),
        )


def _outcome(*, success: bool) -> EngineOutcome:
    """An engine outcome with a given verdict.

    Args:
        success (bool): The engine's verdict.

    Returns:
        EngineOutcome: Minimal outcome.
    """
    return EngineOutcome(
        engine=EngineInfo(name="stub", version="0"),
        success=success,
        message="stub",
        parameters=tuple(
            FittedParameter(name=name, value=spec.value, vary=spec.vary)
            for name, spec in parameter_specs(_model())
        ),
        rss=0.0,
        dof=1,
        n_iterations=0,
    )


@pytest.mark.parametrize("success", [True, False])
@pytest.mark.parametrize("passed", [True, False])
def test_result_carries_both_verdicts_side_by_side(*, success: bool, passed: bool) -> None:
    warnings = (
        ()
        if passed
        else (
            StationarityWarning(
                predicted_decrease=0.5, realised_decrease=0.25, tau=1e-3, message="m"
            ),
        )
    )
    request = FitRequest(model=_model(), data=_data())
    outcome = _outcome(success=success)
    result = FitResult(
        request=request,
        outcome=outcome,
        stationarity=_check(passed=passed),
        warnings=warnings,
        uncertainty=uncertainty_for(request, outcome),
        sigmas=parameter_sigmas(outcome, uncertainty_for(request, outcome)),
    )
    assert result.outcome.success is success
    assert result.stationarity.passed is passed


def test_a_failed_check_needs_exactly_one_warning() -> None:
    request = FitRequest(model=_model(), data=_data())
    outcome = _outcome(success=True)
    uncertainty = uncertainty_for(request, outcome)
    with pytest.raises(ValidationError, match="exactly one warning"):
        FitResult(
            request=request,
            outcome=outcome,
            stationarity=_check(passed=False),
            uncertainty=uncertainty,
            sigmas=parameter_sigmas(outcome, uncertainty),
        )


@pytest.mark.parametrize("success", [True, False])
def test_core_adapter_passes_core_verdict_through_unchanged(
    monkeypatch: pytest.MonkeyPatch, *, success: bool
) -> None:
    def fake_fit(
        graph: spectrafit_core.FitGraph,
        data: spectrafit_core.MeasurementData,
        options: spectrafit_core.FitOptions,
    ) -> spectrafit_core.FitResult:
        del data, options
        values = {
            f"{node.id}.{name}": spectrafit_core.ParameterResult(value=p.value, vary=p.vary)
            for node in graph.nodes
            for name, p in node.parameters.items()
        }
        return spectrafit_core.FitResult(
            parameters=values, success=success, message="core says so", n_iter=2
        )

    monkeypatch.setattr(spectrafit_core, "fit", fake_fit)
    outcome = CoreEngine().solve(FitRequest(model=_model(), data=_data()))
    assert outcome.success is success
    assert outcome.message == "core says so"
    assert outcome.n_iterations == 2


def test_core_graph_keeps_bounds_and_vary() -> None:
    graph = to_graph(_model())
    amplitude = graph.nodes[0].parameters["amplitude"]
    assert amplitude.min == 0.0
    assert amplitude.max == math.inf
    assert graph.nodes[1].parameters["intercept"].vary is False


def test_weighted_rss_divides_by_sigma() -> None:
    data = FitData(x=(0.0, 1.0), y=(2.0, 2.0), sigma=(2.0, 1.0), axis_unit="1", value_unit="1")
    assert weighted_rss(data, np.zeros(2)) == pytest.approx(1.0 + 4.0)
