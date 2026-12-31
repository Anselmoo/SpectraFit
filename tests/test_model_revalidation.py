"""A `model_copy(update=...)` does not smuggle an invalid value into a model.

`model_copy` skips validation, so ``GaussianPeak(...).model_copy(update={"center": 2.0})`` holds
a bare float. Pydantic reads `revalidate_instances` from the class of the instance being
validated, so the parameter spec, each component class, the fit model and the fit request all
revalidate instances: the invalid copy is rejected where it enters the next model up, not at
the fit.
"""

import pytest
from pydantic import ValidationError
from tests.model_results import four_kind_model, four_kinds, result_for
from tests.test_fit_spectrum import StartEngine

from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    LorentzianPeak,
    ParameterSpec,
    parameter_names,
)

PRE1, LOR, BG, C0 = four_kinds()
DATA = FitData(x=(0.0, 1.0, 2.0), y=(1.0, 2.0, 3.0), axis_unit="1", value_unit="1")


def test_a_component_copied_with_a_bare_float_is_rejected_in_a_model() -> None:
    bad = PRE1.model_copy(update={"center": 2.0})
    with pytest.raises(ValidationError):
        FitModel(components=(bad,))


@pytest.mark.parametrize(
    "bad",
    [
        LOR.model_copy(update={"sigma": "wide"}),
        BG.model_copy(update={"slope": None}),
        C0.model_copy(update={"c": 1.0}),
        PRE1.model_copy(update={"id": "not an id"}),
    ],
    ids=["lorentzian-string", "linear-none", "constant-float", "gaussian-bad-id"],
)
def test_every_component_class_rejects_an_invalid_copy(
    bad: GaussianPeak | LorentzianPeak | LinearBackground | ConstantBackground,
) -> None:
    with pytest.raises(ValidationError):
        FitModel(components=(bad,))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "x"], ids=["nan", "inf", "string"])
def test_a_spec_copied_with_an_invalid_value_is_rejected_in_a_component(
    value: float | str,
) -> None:
    bad = ParameterSpec(value=1.0).model_copy(update={"value": value})
    with pytest.raises(ValidationError):
        GaussianPeak(id="g", amplitude=bad, center=ParameterSpec(value=1.0), sigma=bad)


def test_a_spec_copied_outside_its_bounds_is_rejected_in_a_component() -> None:
    bounded = ParameterSpec(value=1.0, min=0.0, max=2.0)
    bad = bounded.model_copy(update={"value": 5.0})
    with pytest.raises(ValidationError):
        ConstantBackground(id="c", c=bad)


def test_a_model_copied_with_invalid_components_is_rejected_in_a_request() -> None:
    model = four_kind_model()
    bad = PRE1.model_copy(update={"center": 2.0})
    copied = model.model_copy(update={"components": (bad,)})
    with pytest.raises(ValidationError):
        FitRequest(model=copied, data=DATA)


def test_a_model_copied_with_duplicate_ids_is_rejected_in_a_request() -> None:
    copied = four_kind_model().model_copy(update={"components": (PRE1, PRE1)})
    with pytest.raises(ValidationError):
        FitRequest(model=copied, data=DATA)


def test_a_valid_copy_passes_and_compares_equal() -> None:
    moved = PRE1.model_copy(update={"center": ParameterSpec(value=2.0)})
    model = FitModel(components=(moved, LOR, BG, C0))
    rebuilt = FitModel(
        components=(
            GaussianPeak(
                id="pre1",
                amplitude=PRE1.amplitude,
                center=ParameterSpec(value=2.0),
                sigma=PRE1.sigma,
            ),
            LOR,
            BG,
            C0,
        )
    )
    assert model == rebuilt
    assert FitRequest(model=model, data=DATA) == FitRequest(model=rebuilt, data=DATA)
    assert model.components[0] == moved


def test_a_valid_model_copy_passes_and_compares_equal() -> None:
    model = four_kind_model()
    copied = model.model_copy(update={"components": (BG, C0)})
    assert FitRequest(model=copied, data=DATA).model == FitModel(components=(BG, C0))


def _copied_request() -> FitRequest:
    bad = PRE1.model_copy(update={"center": 2.0})
    copied = four_kind_model().model_copy(update={"components": (bad, LOR, BG, C0)})
    return FitRequest(model=four_kind_model(), data=DATA).model_copy(update={"model": copied})


def test_a_request_copied_with_an_invalid_model_is_rejected_in_a_result() -> None:
    req = _copied_request()
    good = result_for(four_kind_model())
    with pytest.raises(ValidationError):
        FitResult(
            request=req,
            outcome=good.outcome,
            stationarity=good.stationarity,
            uncertainty=good.uncertainty,
            sigmas=good.sigmas,
        )


def test_a_fit_of_a_copied_request_fails_in_the_engine_not_at_the_request() -> None:
    # The documented limit: `fit_spectrum` takes the request as given and does not revalidate
    # it. A model_copy that put a bare float into the model leaves the parameter out of the
    # model's parameters, and the engine, not the request, refuses the model with a builtin
    # ValueError. Revalidation catches it only where the request enters a FitResult.
    req = _copied_request()
    assert "pre1.center" not in parameter_names(req.model)
    points = tuple(float(i) for i in range(20))
    long = req.model_copy(
        update={
            "data": FitData(
                x=points,
                y=tuple(1.0 for _ in points),
                sigma=tuple(1.0 for _ in points),
                axis_unit="1",
                value_unit="1",
            )
        }
    )
    with pytest.raises(ValueError, match="missing required parameter 'center'") as caught:
        fit_spectrum(long, engine=StartEngine())
    assert not isinstance(caught.value, ValidationError)
