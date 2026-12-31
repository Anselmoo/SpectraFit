"""`fit_spectrum`, the entry point of the fit unit.

The result carries the engine's verdict unchanged and the stationarity check beside it; a
stub engine that claims success at its start values shows both verdicts disagreeing. The
check's two impossible inputs raise `FitError`.
"""

import logging
import subprocess
import sys
from collections.abc import Mapping
from typing import assert_type, override

import numpy as np
import pytest
import spectrafit_core
from tests.oracle.engine_scipy import ScipyEngine

from spectrafit.errors import SpectraFitError
from spectrafit.fitting import (
    CorrelatedResidualsWarning,
    Engine,
    EngineInfo,
    EngineOutcome,
    FitData,
    FitError,
    FitRequest,
    FitResult,
    FittedParameter,
    StationarityWarning,
    Vector,
    fit_spectrum,
    modelled_result,
)
from spectrafit.fitting._core import CoreEngine, weighted_rss
from spectrafit.fitting.sigma_policy import parameter_sigmas
from spectrafit.model.components import (
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    free_parameter_names,
    get,
    parameter_specs,
    qualified,
)
from spectrafit.project import OperationRef
from spectrafit.project.conditions import Condition

X = np.linspace(-5.0, 5.0, 101)
TRUE_SIGMA = 0.7


def _model(sigma_min: float | None = 0.05) -> FitModel:
    """Gaussian on a free constant level, slope fixed.

    Args:
        sigma_min (float | None): Lower bound of the width; None leaves it unbounded.

    Returns:
        FitModel: Two components.
    """
    return FitModel(
        components=(
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=1.0, min=0.0),
                center=ParameterSpec(value=0.2),
                sigma=ParameterSpec(value=1.0, min=sigma_min),
            ),
            LinearBackground(
                id="bg",
                slope=ParameterSpec(value=0.0, vary=False),
                intercept=ParameterSpec(value=0.0),
            ),
        )
    )


_PEAK = get(_model(), "g", GaussianPeak)
_LINE = get(_model(), "bg", LinearBackground)
AMPLITUDE, CENTER, SIGMA = (qualified(_PEAK, name) for name in ("amplitude", "center", "sigma"))
SLOPE, INTERCEPT = (qualified(_LINE, name) for name in ("slope", "intercept"))


def _data(*, with_sigma: bool = True) -> FitData:
    """Noise-free Gaussian (height 2, width 0.7) on a level of 0.5.

    Args:
        with_sigma (bool): Attach sigma = 0.01 at every point.

    Returns:
        FitData: 101 points.
    """
    y = 2.0 * np.exp(-0.5 * (X / TRUE_SIGMA) ** 2) + 0.5
    sigma = tuple(np.full_like(X, 0.01)) if with_sigma else None
    return FitData(x=tuple(X), y=tuple(y), sigma=sigma, axis_unit="1", value_unit="1")


class StartEngine:
    """Stub engine: says success at the start values, as core 0.1.2 can at a stall.

    Attributes:
        values (Mapping[str, float] | None): Endpoint to report instead of the start values.
    """

    def __init__(self, values: Mapping[str, float] | None = None) -> None:
        """Keep an optional endpoint.

        Args:
            values (Mapping[str, float] | None): Endpoint; None reports the start values.
        """
        self.values = values

    @property
    def info(self) -> EngineInfo:
        """Stub name.

        Returns:
            EngineInfo: ``start-stub``.
        """
        return EngineInfo(name="start-stub", version="0")

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate with spectrafit-core.

        Args:
            model (FitModel): The model.
            data (FitData): The abscissa.
            values (Mapping[str, float]): Every parameter.

        Returns:
            Vector: The model at ``data.x``.
        """
        return CoreEngine().evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        """Return the start values (or the given endpoint) with ``success=True``.

        Args:
            request (FitRequest): Model and data.

        Returns:
            EngineOutcome: A claimed success.
        """
        specs = parameter_specs(request.model)
        end = {n: s.value for n, s in specs} if self.values is None else dict(self.values)
        model_values = self.evaluate(request.model, request.data, end)
        return EngineOutcome(
            engine=self.info,
            success=True,
            message="claimed",
            parameters=tuple(FittedParameter(name=n, value=end[n], vary=s.vary) for n, s in specs),
            rss=weighted_rss(request.data, model_values),
            dof=len(request.data.x) - len(free_parameter_names(request.model)),
            n_iterations=0,
        )


def test_fit_spectrum_returns_a_typed_result_from_core() -> None:
    result = fit_spectrum(FitRequest(model=_model(), data=_data()))
    assert_type(result, FitResult)
    assert result.outcome.engine.name == "spectrafit-core"
    assert result.outcome.success
    assert result.stationarity.passed
    assert result.warnings == ()
    values = {p.name: p.value for p in result.outcome.parameters}
    assert values[SIGMA] == pytest.approx(TRUE_SIGMA, rel=1e-8)
    assert result.outcome.covariance is not None


def test_an_injected_engine_is_used() -> None:
    engine: Engine = ScipyEngine()
    result = fit_spectrum(FitRequest(model=_model(), data=_data()), engine=engine)
    assert result.outcome.engine.name == engine.info.name
    assert result.stationarity.passed


def test_engine_success_and_a_failed_check_stand_side_by_side(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    with caplog.at_level(logging.INFO, logger="spectrafit.fitting.run"):
        result = fit_spectrum(FitRequest(model=_model(), data=_data()), engine=StartEngine())
    assert result.outcome.success is True
    assert result.outcome.message == "claimed"
    assert result.stationarity.passed is False
    # the engine never fitted, so its residuals still hold the peak and are correlated too
    warning, correlated = result.warnings
    assert isinstance(warning, StationarityWarning)
    assert isinstance(correlated, CorrelatedResidualsWarning)
    assert warning.predicted_decrease == result.stationarity.predicted_decrease
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.INFO] == [
        f"non-stationary endpoint: {result.warnings[0].message}"
    ]
    assert capsys.readouterr() == ("", "")


def test_tau_is_passed_to_the_check() -> None:
    request = FitRequest(model=_model(), data=_data())
    loose = fit_spectrum(request, engine=StartEngine(), tau=1e12)
    assert loose.stationarity.tau == 1e12
    assert loose.stationarity.passed
    assert [w.kind for w in loose.warnings] == ["correlated_residuals"]


def test_no_sigma_and_no_dof_is_refused_before_the_engine_runs() -> None:
    four = FitData(x=(0.0, 1.0, 2.0, 3.0), y=(0.5, 1.0, 0.7, 0.5), axis_unit="1", value_unit="1")
    with pytest.raises(FitError, match="4 points for 4 free parameters") as caught:
        fit_spectrum(FitRequest(model=_model(), data=four), engine=_ExplodingEngine())
    assert isinstance(caught.value, SpectraFitError)
    assert isinstance(caught.value, ValueError)
    assert caught.value.problem == (
        "4 points for 4 free parameters without sigma: the noise scale RSS / dof is "
        "undefined, so the endpoint cannot be checked"
    )
    assert caught.value.next_step == "give sigma, add points or fix parameters"


def test_sigma_with_no_dof_still_fits() -> None:
    """With sigma the check is in chi2 units and needs no dof."""
    four = FitData(
        x=(0.0, 1.0, 2.0, 3.0),
        y=(0.5, 1.0, 0.7, 0.5),
        sigma=(0.1,) * 4,
        axis_unit="1",
        value_unit="1",
    )
    result = fit_spectrum(FitRequest(model=_model(), data=four), engine=StartEngine())
    assert result.stationarity.dof == 0
    assert result.stationarity.decrease_kind == "delta_chi2"


def test_one_point_more_than_free_parameters_runs_without_sigma() -> None:
    five = FitData(
        x=(0.0, 1.0, 2.0, 3.0, 4.0), y=(0.5, 1.0, 0.7, 0.5, 0.5), axis_unit="1", value_unit="1"
    )
    result = fit_spectrum(FitRequest(model=_model(), data=five), engine=StartEngine())
    assert result.stationarity.dof == 1


def test_a_non_finite_model_at_a_difference_step_raises_fit_error() -> None:
    """The model is finite at the endpoint but not one step away: the check cannot run."""
    request = FitRequest(model=_model(), data=_data())
    with pytest.raises(FitError, match="cannot run at the engine's endpoint") as caught:
        fit_spectrum(request, engine=_NanAwayEngine())
    assert isinstance(caught.value.__cause__, ValueError)
    assert "Next step: bound the parameters" in str(caught.value)
    # client-safe: a count, never the parameter values
    assert "not finite at 101 of 101 points" in str(caught.value)
    assert str(TRUE_SIGMA) not in str(caught.value)


def test_core_adapter_refuses_a_non_finite_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Core returns width 0 with no lower bound: the Gaussian is 0/0 at its centre."""

    def fake_fit(
        graph: spectrafit_core.FitGraph,
        data: spectrafit_core.MeasurementData,
        options: spectrafit_core.FitOptions,
    ) -> spectrafit_core.FitResult:
        del data, options
        end = {AMPLITUDE: 1.0, CENTER: 0.0, SIGMA: 0.0, SLOPE: 0.0}
        values = {
            f"{node.id}.{name}": spectrafit_core.ParameterResult(
                value=end.get(f"{node.id}.{name}", p.value), vary=p.vary
            )
            for node in graph.nodes
            for name, p in node.parameters.items()
        }
        return spectrafit_core.FitResult(parameters=values, success=True, message="ok", n_iter=1)

    monkeypatch.setattr(spectrafit_core, "fit", fake_fit)
    request = FitRequest(model=_model(sigma_min=None), data=_data())
    with pytest.raises(FitError, match=r"not finite \(core: success=True, 'ok'\)"):
        fit_spectrum(request)


class _ExplodingEngine(StartEngine):
    """An engine that must not be called."""

    @override
    def solve(self, request: FitRequest) -> EngineOutcome:
        """Fail the test.

        Args:
            request (FitRequest): Ignored.

        Raises:
            AssertionError: Always.
        """
        del request
        msg = "the engine ran"
        raise AssertionError(msg)


class _NanAwayEngine(StartEngine):
    """Reports the true optimum; its model is NaN anywhere the centre is not exactly 0."""

    def __init__(self) -> None:
        """Report the true parameters."""
        super().__init__(
            {
                AMPLITUDE: 2.0,
                CENTER: 0.0,
                SIGMA: TRUE_SIGMA,
                SLOPE: 0.0,
                INTERCEPT: 0.5,
            }
        )

    @override
    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate with core, NaN away from centre 0.

        Args:
            model (FitModel): The model.
            data (FitData): The abscissa.
            values (Mapping[str, float]): Every parameter.

        Returns:
            Vector: The model, or NaN everywhere when ``g.center != 0``.
        """
        out = super().evaluate(model, data, values)
        return out if values[CENTER] == 0.0 else np.full_like(out, np.nan)


def test_importing_the_fit_unit_does_not_load_spectrafit_core() -> None:
    """Core loads only when `fit_spectrum` runs without an engine."""
    code = (
        "import sys, spectrafit.fitting\nsys.exit(1 if 'spectrafit_core' in sys.modules else 0)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], check=False)  # noqa: S603  # fixed argv
    assert result.returncode == 0


def test_a_missing_unit_names_at_most_three_parameters() -> None:
    result = fit_spectrum(FitRequest(model=_model(), data=_data()))
    operation = OperationRef(name="fit_spectrum", digest="sha256:" + "0" * 64)
    with pytest.raises(
        FitError, match=r"no unit for 5 parameters: g\.amplitude, g\.center, g\.sigma \(\+2 more\)"
    ):
        modelled_result(
            result,
            parents=("sha256:" + "1" * 64,),
            operation=operation,
            units={},
            parent_conditions=((),),
        )


def test_the_engine_verdict_is_logged_at_debug(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG, logger="spectrafit.fitting.run"):
        fit_spectrum(FitRequest(model=_model(), data=_data()), engine=StartEngine())
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert debug == ["engine start-stub 0: success=True, 0 iterations"]


def _operation() -> OperationRef:
    return OperationRef(name="fit_spectrum", digest="sha256:" + "0" * 64)


def test_exactly_three_missing_units_are_all_named_without_a_count() -> None:
    result = fit_spectrum(FitRequest(model=_model(), data=_data()))
    units = {SLOPE: "", INTERCEPT: ""}
    with pytest.raises(FitError) as caught:
        modelled_result(
            result,
            parents=("sha256:" + "1" * 64,),
            operation=_operation(),
            units=units,
            parent_conditions=((),),
        )
    assert caught.value.problem == "no unit for 3 parameters: g.amplitude, g.center, g.sigma"
    assert caught.value.next_step == 'give a unit for every parameter, "1" for a dimensionless one'


def test_sigma_is_stored_only_for_a_varied_parameter_with_a_standard_error() -> None:
    result = fit_spectrum(FitRequest(model=_model(), data=_data()))
    first, second, *rest = result.outcome.parameters
    assert first.engine_sigma is not None
    parameters = (
        first.model_copy(update={"vary": False}),  # fixed, though a stderr is present
        second.model_copy(update={"engine_sigma": None}),  # varied, no stderr
        *rest,
    )
    outcome = result.outcome.model_copy(update={"parameters": parameters})
    changed = result.model_copy(
        update={"outcome": outcome, "sigmas": parameter_sigmas(outcome, result.uncertainty)}
    )
    stored = modelled_result(
        changed, parents=("sha256:" + "1" * 64,), operation=_operation(), parent_conditions=((),)
    ).parameters
    assert (stored[0].sigma, stored[0].sigma_method) == (None, None)
    assert (stored[1].sigma, stored[1].sigma_method) == (None, None)
    assert (stored[2].sigma, stored[2].sigma_method) == (rest[0].engine_sigma, "engine_covariance")


def test_conditions_with_sigma_are_stored_unchanged_and_in_order() -> None:
    """A parent's condition with its sigma passes into the stored result as given."""
    result = fit_spectrum(FitRequest(model=_model(), data=_data()))
    conditions = (
        Condition(name="temperature", value=295.0, sigma=0.5, unit="K"),
        Condition(name="potential", value=-0.25, sigma=None, unit="V"),
    )
    stored = modelled_result(
        result,
        parents=("sha256:" + "1" * 64,),
        operation=_operation(),
        parent_conditions=(conditions,),
    )
    assert stored.conditions == conditions
    assert [c.name for c in stored.conditions] == ["temperature", "potential"]
    assert stored.conditions[0].sigma == 0.5


def test_no_conditions_store_none() -> None:
    """Without conditions the stored result has none, so its content is what it was."""
    result = fit_spectrum(FitRequest(model=_model(), data=_data()))
    stored = modelled_result(
        result, parents=("sha256:" + "1" * 64,), operation=_operation(), parent_conditions=((),)
    )
    assert stored.conditions == ()
