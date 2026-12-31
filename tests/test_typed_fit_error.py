"""A degenerate fit is caught by its typed error; a broken model or engine is not.

The stationarity check raises `FitError` for a model that is not finite where it evaluates it
and for data without sigma and with no degrees of freedom. T0, the explicit-scaling covariance
and the profile catch only that error: a wrong output shape or a pydantic `ValidationError`
(itself a `ValueError`) is a programming error and propagates instead of reading as a
``model_not_finite`` result or a failed refit.
"""

from collections.abc import Mapping
from typing import Final

import numpy as np
import pytest
import spectrafit_core
from pydantic import ValidationError
from spectrafit_core import FitGraph, FitOptions, MeasurementData
from tests.test_profile_likelihood import _line_fit

from spectrafit.assess import profile_likelihood, t0_covariance
from spectrafit.fitting import FitData, FitError, FitRequest
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.linearisation import linearise
from spectrafit.fitting.stationarity import stationarity_from
from spectrafit.fitting.t0 import t0_uncertainty
from spectrafit.fitting.types import EngineInfo, EngineOutcome
from spectrafit.model.components import ConstantBackground, FitModel, ParameterSpec, qualified
from spectrafit.project.uncertainty import NoCovariance

_BG: Final = ConstantBackground(id="bg", c=ParameterSpec(value=2.0))
_B2: Final = ConstantBackground(id="b2", c=ParameterSpec(value=1.0))
_MODEL: Final = FitModel(components=(_BG,))
_DATA: Final = FitData(
    x=(0.0, 1.0, 2.0), y=(1.0, 2.0, 3.0), sigma=(1.0, 1.0, 1.0), axis_unit="1", value_unit="1"
)
_NAME: Final = qualified(_BG, "c")
_OTHER: Final = qualified(_B2, "c")


def _validation_error() -> ValidationError:
    try:
        ParameterSpec.model_validate({"value": "not a number"})
    except ValidationError as error:
        return error
    raise AssertionError


def _wrong_shape(values: Mapping[str, float]) -> Vector:
    return np.full(2, values[_NAME])


def _invalid(_values: Mapping[str, float]) -> Vector:
    raise _validation_error()


def test_a_model_that_is_not_finite_raises_the_typed_fit_error() -> None:
    with pytest.raises(FitError, match="not finite"):
        linearise(lambda _v: np.full(3, np.nan), _MODEL, _DATA, {_NAME: 2.0})


def test_no_dof_without_sigma_raises_the_typed_fit_error() -> None:
    model = FitModel(components=(_BG, _B2))
    data = FitData(x=(0.0, 1.0), y=(1.0, 2.0), axis_unit="1", value_unit="1")
    values = {_NAME: 2.0, _OTHER: 1.0}
    lin = linearise(lambda v: np.full(2, v[_NAME] * v[_OTHER]), model, data, values)
    with pytest.raises(FitError, match="dof"):
        stationarity_from(lin)


def test_an_overflowing_residual_raises_the_typed_fit_error() -> None:
    data = FitData(
        x=(0.0, 1.0, 2.0),
        y=(1e200, 1e200, 1e200),
        sigma=(1e-3, 1e-3, 1e-3),
        axis_unit="1",
        value_unit="1",
    )
    with np.errstate(over="ignore"), pytest.raises(FitError, match="not finite"):
        stationarity_from(linearise(lambda v: np.full(3, v[_NAME]), _MODEL, data, {_NAME: 2.0}))


def test_t0_still_reports_a_model_that_is_not_finite() -> None:
    result = t0_uncertainty(lambda _v: np.full(3, np.nan), _MODEL, _DATA, {_NAME: 2.0})
    assert result.covariance == NoCovariance(reason="model_not_finite")


def test_t0_propagates_a_wrong_output_shape() -> None:
    with pytest.raises(ValueError, match="shape") as caught:
        t0_uncertainty(_wrong_shape, _MODEL, _DATA, {_NAME: 2.0})
    assert not isinstance(caught.value, FitError)


def test_t0_propagates_a_validation_error_of_the_model() -> None:
    with pytest.raises(ValidationError):
        t0_uncertainty(_invalid, _MODEL, _DATA, {_NAME: 2.0})


class _Broken:
    """An engine that solves with spectrafit-core and evaluates by raising a ValidationError."""

    def __init__(self, *, solve_raises: bool = False) -> None:
        self.inner = CoreEngine()
        self.solve_raises = solve_raises

    @property
    def info(self) -> EngineInfo:
        return self.inner.info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        if self.solve_raises:
            return self.inner.evaluate(model, data, values)
        raise _validation_error()

    def solve(self, request: FitRequest) -> EngineOutcome:
        if self.solve_raises:
            raise _validation_error()
        return self.inner.solve(request)


def test_the_explicit_covariance_propagates_a_validation_error_of_the_engine() -> None:
    fit, _ = _line_fit()
    with pytest.raises(ValidationError):
        t0_covariance(fit, scaling="scaled", engine=_Broken())


def test_the_profile_propagates_a_validation_error_of_the_engine_evaluate() -> None:
    fit, _ = _line_fit()
    with pytest.raises(ValidationError):
        profile_likelihood(fit, engine=_Broken())


def test_the_profile_propagates_a_validation_error_of_the_engine_solve() -> None:
    fit, _ = _line_fit()
    with pytest.raises(ValidationError):
        profile_likelihood(fit, engine=_Broken(solve_raises=True))


def _nan_core(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every core fit end at a non-finite value, the way core reports it.

    Core's Rust engine writes NaN as JSON ``null``, and core validates that JSON into its own
    `FitResult`: a ``null`` value is a `ValidationError` there, raised from `spectrafit_core.fit`.
    """
    real_fit = spectrafit_core.fit

    def diverge(graph: FitGraph, data: MeasurementData, options: FitOptions) -> object:
        reply = real_fit(graph, data, options).model_dump(mode="json")
        for parameter in reply["parameters"].values():
            parameter["value"] = None
        return spectrafit_core.FitResult.model_validate(reply)

    monkeypatch.setattr(spectrafit_core, "fit", diverge)


def test_a_non_finite_value_from_core_is_the_typed_fit_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit, _ = _line_fit()
    _nan_core(monkeypatch)
    with pytest.raises(FitError, match="could not fit"):
        CoreEngine().solve(fit.request)


def test_the_profile_flags_a_refit_that_core_ends_at_a_non_finite_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit, _ = _line_fit()
    _nan_core(monkeypatch)
    result = profile_likelihood(fit)
    assert "profile_refit_failed" in result.verdict.reasons
