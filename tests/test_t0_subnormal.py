"""T0 at endpoints whose difference column overflows.

A peak whose centre and width are subnormal has a feature scale as small, so the difference step
is subnormal too and the change of the model divided by it is infinite. The Gauss-Newton step of
the stationarity check has no solution from such a column (``numpy.linalg.lstsq`` raises), so T0
leaves the check out and names the typed reason it has for a Jacobian that is not finite.
"""

import math
from collections.abc import Callable, Mapping
from typing import override

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.uncertainty_fixtures import outcome_at, result_at

from spectrafit.assess import t0_covariance
from spectrafit.assess.profile import _stationary
from spectrafit.fitting import FitData, FitError, FitRequest
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.difference_steps import THETA_FLOOR
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.linearisation import TAU_DEFAULT, linearise
from spectrafit.fitting.stationarity import stationarity_from
from spectrafit.fitting.t0 import t0_uncertainty
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    parameter_specs,
    qualified,
)
from spectrafit.project.uncertainty import (
    CovarianceScaling,
    NoCovariance,
    NoSigma,
    UncertaintyResult,
)

pytestmark = []

FOUND = 2.2250738585e-311
"""Centre and width of the example Hypothesis found; the smallest normal number is 2.2e-308."""

X = np.linspace(0.0, 10.0, 9)
Y = 1.7 * X + np.sin(X)

type _Model = Callable[[Mapping[str, float]], Vector]


def _data(*, with_sigma: bool = True) -> FitData:
    """Return nine points that no peak at the origin describes.

    Args:
        with_sigma (bool): Give sigma 1 at every point.

    Returns:
        FitData: The data.
    """
    sigma = tuple(np.ones_like(X)) if with_sigma else None
    return FitData(x=tuple(X), y=tuple(Y), sigma=sigma, axis_unit="1", value_unit="1")


def _peak(center: float, width: float) -> FitModel:
    """Return a Gaussian of amplitude 1 on a constant, every parameter free and unbounded.

    Args:
        center (float): The centre.
        width (float): The width.

    Returns:
        FitModel: The model, with the endpoint as its start values.
    """
    return FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=1.0)),
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=1.0),
                center=ParameterSpec(value=center),
                sigma=ParameterSpec(value=width),
            ),
        )
    )


def _curve(model: FitModel) -> _Model:
    """Return the evaluation of `_peak` in plain NumPy.

    Args:
        model (FitModel): The model.

    Returns:
        _Model: Constant plus Gaussian at `X`.
    """
    names = [name for name, _ in parameter_specs(model)]

    def evaluate(values: Mapping[str, float]) -> Vector:
        constant, amplitude, center, width = (values[name] for name in names)
        z = (X - center) / width
        return constant + amplitude * np.exp(-0.5 * z * z)

    return evaluate


class _NumpyEngine(CoreEngine):
    """The core engine with `_curve` as its model, so that a subnormal peak keeps its shape."""

    @override
    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        del data
        return _curve(model)(values)


def _t0(
    center: float,
    width: float,
    *,
    with_sigma: bool = True,
    scaling: CovarianceScaling | None = None,
) -> UncertaintyResult:
    """Return the T0 result of `_peak` at its own start values.

    Args:
        center (float): The centre.
        width (float): The width.
        with_sigma (bool): Give sigma 1 at every point.
        scaling (CovarianceScaling | None): As in `t0_uncertainty`.

    Returns:
        UncertaintyResult: The T0 result.
    """
    model = _peak(center, width)
    values = {name: spec.value for name, spec in parameter_specs(model)}
    data = _data(with_sigma=with_sigma)
    return t0_uncertainty(_curve(model), model, data, values, scaling=scaling)


@pytest.mark.parametrize("scaling", [None, "absolute", "scaled"])
@pytest.mark.parametrize("with_sigma", [True, False])
@pytest.mark.parametrize(
    ("center", "width"), [(FOUND, FOUND), (-FOUND, FOUND), (FOUND, -FOUND), (-FOUND, -FOUND)]
)
def test_a_subnormal_peak_has_no_covariance_and_says_why(
    center: float, width: float, *, with_sigma: bool, scaling: CovarianceScaling | None
) -> None:
    result = _t0(center, width, with_sigma=with_sigma, scaling=scaling)
    assert result.covariance == NoCovariance(reason="model_not_finite")
    assert {p.sigma for p in result.parameters} == {NoSigma(reason="model_not_finite")}
    assert {"no_covariance", "stationarity_not_checked"} <= set(result.verdict.reasons)
    assert "non_stationary_endpoint" not in result.verdict.reasons
    assert result.verdict.status == "not_defensible"


def test_a_small_peak_with_a_finite_column_is_still_checked() -> None:
    # 1e-308 is subnormal too, but its column is 6e307: the solver has an answer, as before
    result = _t0(1e-308, 1e-308)
    assert result.covariance == NoCovariance(reason="rank_deficient")
    assert "non_stationary_endpoint" in result.verdict.reasons


@settings(max_examples=200, deadline=None)
@given(
    exponents=st.tuples(st.integers(-324, -290), st.integers(-324, -290)),
    signs=st.tuples(st.sampled_from((-1.0, 1.0)), st.sampled_from((-1.0, 1.0))),
    with_sigma=st.booleans(),
)
def test_t0_never_raises_around_the_smallest_numbers(
    exponents: tuple[int, int], signs: tuple[float, float], *, with_sigma: bool
) -> None:
    center, width = (sign * 5.0 * 10.0**k for sign, k in zip(signs, exponents, strict=True))
    result = _t0(center, width or math.ulp(0.0), with_sigma=with_sigma)
    assert result.method == "t0_covariance"
    assert all(math.isfinite(p.estimate) for p in result.parameters)


def _constant(value: float) -> tuple[FitModel, str]:
    """Return a model of one constant and the qualified name of its parameter.

    Args:
        value (float): The start value.

    Returns:
        tuple[FitModel, str]: The model and the name.
    """
    component = ConstantBackground(id="bg", c=ParameterSpec(value=value))
    return FitModel(components=(component,)), qualified(component, "c")


@pytest.mark.parametrize(
    ("value", "slope", "checked"),
    [(8.0, 1e307, True), (32.0, 1e307, False), (-32.0, 1e307, False), (0.0, 1e307, True)],
)
def test_the_check_is_left_out_where_the_scaled_column_overflows(
    value: float, slope: float, *, checked: bool
) -> None:
    # the check scales the column by max(|value|, THETA_FLOOR): finite times finite can overflow
    model, name = _constant(value)

    def evaluate(values: Mapping[str, float]) -> Vector:
        return np.full(X.size, slope * (values[name] - value))

    with np.errstate(all="ignore"):
        lin = linearise(evaluate, model, _data(), {name: value})
    column = lin.jacobian_array()
    assert np.isfinite(column).all()
    with np.errstate(all="ignore"):
        assert bool(np.isfinite(column * max(abs(value), THETA_FLOOR)).all()) is checked
    result = t0_uncertainty(evaluate, model, _data(), {name: value})
    assert ("stationarity_not_checked" in result.verdict.reasons) is not checked


def test_an_infinite_column_the_check_does_not_step_leaves_the_check_in() -> None:
    # an absent peak's amplitude is held at 0, so its infinite column never reaches the solver
    background = ConstantBackground(id="bg", c=ParameterSpec(value=float(np.mean(Y))))
    peak = GaussianPeak(
        id="g",
        amplitude=ParameterSpec(value=0.0, min=0.0),
        center=ParameterSpec(value=5.0),
        sigma=ParameterSpec(value=1.0),
    )
    model = FitModel(components=(background, peak))
    constant, amplitude = qualified(background, "c"), qualified(peak, "amplitude")

    def evaluate(values: Mapping[str, float]) -> Vector:
        return np.full(X.size, values[constant] + (1e307 if values[amplitude] > 0.0 else 0.0))

    values = {name: spec.value for name, spec in parameter_specs(model)}
    data = _data()
    with np.errstate(all="ignore"):
        lin = linearise(evaluate, model, data, values)
        check = stationarity_from(lin)
    assert not np.isfinite(lin.jacobian_array()).all()
    assert check.held == (amplitude,)
    result = t0_uncertainty(evaluate, model, data, values)
    assert "stationarity_not_checked" not in result.verdict.reasons


def test_an_error_of_the_model_itself_is_not_swallowed() -> None:
    # the check evaluates the model once more, at its trial step: that call is not T0's to hide
    model, name = _constant(1.0)
    calls: list[float] = []

    def evaluate(values: Mapping[str, float]) -> Vector:
        calls.append(values[name])
        if len(calls) > 3:
            message = "singular inside the model"
            raise np.linalg.LinAlgError(message)
        return np.full(X.size, values[name])

    with pytest.raises(np.linalg.LinAlgError, match="inside the model"):
        t0_uncertainty(evaluate, model, _data(), {name: 1.0})
    assert len(calls) == 4


def test_the_check_names_a_step_without_a_solution_as_a_fit_error() -> None:
    model = _peak(FOUND, FOUND)
    values = {name: spec.value for name, spec in parameter_specs(model)}
    with np.errstate(all="ignore"):
        lin = linearise(_curve(model), model, _data(), values)
        with pytest.raises(FitError, match=r"step has no solution .*rescale the data") as caught:
            stationarity_from(lin)
    assert isinstance(caught.value.__cause__, np.linalg.LinAlgError)


def test_a_profile_refit_whose_check_cannot_run_counts_as_failed() -> None:
    model, data = _peak(FOUND, FOUND), _data()
    values = {name: spec.value for name, spec in parameter_specs(model)}
    request = FitRequest(model=model, data=data)
    with np.errstate(all="ignore"):
        found = _stationary(_NumpyEngine(), request, outcome_at(request, values), TAU_DEFAULT)
    assert found is None


@pytest.mark.parametrize("scaling", ["absolute", "scaled"])
def test_the_public_door_gives_the_same_reason(scaling: CovarianceScaling) -> None:
    model = _peak(FOUND, FOUND)
    values = {name: spec.value for name, spec in parameter_specs(model)}
    fit = result_at(FitRequest(model=model, data=_data()), values)
    for result in (fit.uncertainty, t0_covariance(fit, scaling=scaling)):
        assert result.covariance == NoCovariance(reason="model_not_finite")
