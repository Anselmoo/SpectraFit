"""The warning of a start value near a bound says that it was made before the fit."""

from spectrafit.fitting import (
    FitData,
    FitRequest,
    IdentifiabilityWarning,
    fit_spectrum,
    modelled_result,
)
from spectrafit.model.components import ConstantBackground, FitModel, ParameterSpec, qualified
from spectrafit.project.identities import result_digest
from spectrafit.project.tiers import OperationRef


def test_a_start_near_a_bound_is_told_as_a_prediction_and_is_not_stored() -> None:
    """The level starts at its bound and ends far from it, so only the prediction stands.

    The stored form holds no warning, so a result stored with other words keeps its digest.
    """
    low = ConstantBackground(id="bg", c=ParameterSpec(value=0.0, min=0.0))
    data = FitData(
        x=(0.0, 1.0, 2.0), y=(4.9, 5.1, 5.0), sigma=(0.1,) * 3, axis_unit="eV", value_unit="counts"
    )
    result = fit_spectrum(FitRequest(model=FitModel(components=(low,)), data=data))
    (told,) = result.shown_warnings
    assert told.kind == "likely_at_bound"
    assert told.message.startswith(f"Before the fit: {qualified(low, 'c')} starts within ")
    assert "for an assumed signal-to-noise ratio of 100" in told.message
    assert told.message.endswith("told by the warning parameter_at_bound")
    assert "parameter_at_bound" not in {w.kind for w in result.warnings}

    (finding,) = result.warnings
    assert isinstance(finding, IdentifiabilityWarning)
    old = finding.model_copy(update={"message": "words of an earlier version"})
    earlier = result.model_copy(update={"warnings": (old,)})
    digest = "sha256:" + "0" * 64
    now, then = (
        modelled_result(
            fit,
            parents=(digest,),
            operation=OperationRef(name="fit", digest=digest),
            parent_conditions=((),),
        )
        for fit in (result, earlier)
    )
    assert result_digest(now) == result_digest(then)
    assert "before the fit" not in now.model_dump_json().lower()
