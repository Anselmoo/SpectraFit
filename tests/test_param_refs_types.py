"""Static types of the typed parameter views: checked by ty, run as plain calls.

A line that ty must reject carries a `ty: ignore[<rule>]`; under the locked ty an ignore that
suppresses nothing is itself an error (`unused-ignore-comment`), so each line checks that the
type error is really reported. Each is also run, to show the runtime agrees.
"""

from typing import assert_type

import pytest
from tests.model_results import (
    four_kind_model,
    four_kinds,
    result_for,
    six_kind_model,
    six_kinds,
)

from spectrafit.fitting import FittedParameter, values_of
from spectrafit.model.components import (
    ConstantBackground,
    ConstantParams,
    GaussianPeak,
    LinearBackground,
    LinearParams,
    ParamRef,
    PeakParams,
    QuadraticBackground,
    QuadraticParams,
    get,
)

pre1, lor, bg, c0 = four_kinds()
model = four_kind_model()
result = result_for(model)
step, quad = six_kinds()[4:]
six_model = six_kind_model()
six_result = result_for(six_model)


def test_values_of_has_the_type_of_the_component_view() -> None:
    assert_type(values_of(result, pre1).center, FittedParameter)
    assert_type(values_of(result, lor), PeakParams[FittedParameter])
    assert_type(values_of(result, lor).sigma, FittedParameter)
    assert_type(values_of(result, bg), LinearParams[FittedParameter])
    assert_type(values_of(result, bg).slope, FittedParameter)
    assert_type(values_of(result, c0), ConstantParams[FittedParameter])
    assert_type(values_of(result, c0).c, FittedParameter)


def test_ref_and_get_have_the_types_of_the_component() -> None:
    assert_type(pre1.ref, PeakParams[ParamRef])
    assert_type(pre1.ref.center, ParamRef)
    assert_type(bg.ref.intercept, ParamRef)
    assert_type(c0.ref, ConstantParams[ParamRef])
    assert_type(get(model, "bg", LinearBackground), LinearBackground)
    assert_type(get(model, "c0", ConstantBackground), ConstantBackground)
    assert_type(get(model, "pre1", GaussianPeak).ref.sigma, ParamRef)


def test_a_parameter_the_view_lacks_is_a_type_error() -> None:
    with pytest.raises(AttributeError):
        _ = values_of(result, pre1).slope  # ty: ignore[missing-attribute]  # a peak has no slope
    with pytest.raises(AttributeError):
        _ = values_of(result, bg).center  # ty: ignore[missing-attribute]  # a background has no center
    with pytest.raises(AttributeError):
        _ = pre1.ref.intercept  # ty: ignore[missing-attribute]  # a peak has no intercept


def test_arithmetic_on_a_ref_is_a_type_error() -> None:
    with pytest.raises(TypeError):
        _ = pre1.ref.center + 1  # ty: ignore[unsupported-operator]  # a ref has no operators


def test_values_of_the_edge_and_the_parabola_have_the_type_of_their_view() -> None:
    assert_type(values_of(six_result, step), PeakParams[FittedParameter])
    assert_type(values_of(six_result, step).center, FittedParameter)
    assert_type(values_of(six_result, quad), QuadraticParams[FittedParameter])
    assert_type(values_of(six_result, quad).offset, FittedParameter)
    assert_type(step.ref.sigma, ParamRef)
    assert_type(quad.ref, QuadraticParams[ParamRef])
    assert_type(get(six_model, "q", QuadraticBackground).ref.amplitude, ParamRef)


def test_a_parameter_the_edge_or_parabola_view_lacks_is_a_type_error() -> None:
    with pytest.raises(AttributeError):
        _ = values_of(six_result, step).offset  # ty: ignore[missing-attribute]  # an edge has no offset
    with pytest.raises(AttributeError):
        _ = values_of(six_result, quad).sigma  # ty: ignore[missing-attribute]  # a parabola has no sigma
    with pytest.raises(AttributeError):
        _ = quad.ref.slope  # ty: ignore[missing-attribute]  # a parabola has no slope
