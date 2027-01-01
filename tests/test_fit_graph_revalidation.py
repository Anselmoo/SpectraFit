"""A `model_copy` of a FitResult-graph model is checked where it enters its parent.

`model_copy(update=...)` skips field validation, and Pydantic reads `revalidate_instances`
from the class of the instance being validated, not from the parent. The
models tested here, of `spectrafit.fitting.types` and `spectrafit.project.uncertainty`,
therefore set it themselves: a copy holding an invalid
value is refused where it enters the parent model, with the error at the copied field.
"""

import math

import pytest
from pydantic import BaseModel, ValidationError
from tests.model_results import four_kind_model, result_for

from spectrafit.fitting.types import (
    ActiveBound,
    DifferenceRule,
    EngineInfo,
    EngineOutcome,
    FitRequest,
    FitResult,
    StationarityCheck,
    StationarityWarning,
    TrfSettings,
)
from spectrafit.project.uncertainty import (
    CHI2_1_95,
    Covariance,
    Interval,
    NoCovariance,
    NoSigma,
    ParameterUncertainty,
    ProfileDiagnostics,
    ProfileTrace,
    Sigma,
    T0Diagnostics,
    UncertaintyResult,
)

GOOD = result_for(four_kind_model())
NAME = GOOD.outcome.parameters[1].name


def _fields(instance: BaseModel) -> dict[str, object]:
    """Return the fields of a model instance by name.

    Args:
        instance (BaseModel): The instance to take apart.

    Returns:
        dict[str, object]: Field name to value.
    """
    return {name: getattr(instance, name) for name in type(instance).model_fields}


def _check() -> StationarityCheck:
    """Return the good result's stationarity check.

    Returns:
        StationarityCheck: The check.
    """
    return GOOD.stationarity


def _warning() -> StationarityWarning:
    """Return a valid non-stationarity warning.

    Returns:
        StationarityWarning: The warning.
    """
    return StationarityWarning(
        predicted_decrease=2.0, realised_decrease=1.0, tau=1.0, message="not stationary"
    )


def _refused_at(
    parent: type[BaseModel], base: BaseModel, field: str, value: object
) -> tuple[str | int, ...]:
    """Validate ``parent`` built from ``base`` with ``field`` set to ``value``; return the error.

    Args:
        parent (type[BaseModel]): The model the copy enters.
        base (BaseModel): A valid instance of ``parent`` whose fields are reused.
        field (str): The field that receives ``value``.
        value (object): The copied (unvalidated) instance, or a tuple holding it.

    Returns:
        tuple[str | int, ...]: The location of the first error.
    """
    with pytest.raises(ValidationError) as caught:
        parent.model_validate({**_fields(base), field: value})
    return tuple(caught.value.errors()[0]["loc"])


def test_a_settings_copy_with_a_nan_tolerance_is_refused_in_a_request() -> None:
    bad = TrfSettings().model_copy(update={"convergence_tolerance": math.nan})
    loc = _refused_at(FitRequest, GOOD.request, "settings", bad)
    assert loc == ("settings", "trf", "convergence_tolerance")


def test_an_engine_info_copy_with_an_empty_name_is_refused_in_an_outcome() -> None:
    bad = GOOD.outcome.engine.model_copy(update={"name": ""})
    loc = _refused_at(EngineOutcome, GOOD.outcome, "engine", bad)
    assert loc == ("engine", "name")


@pytest.mark.parametrize("field", ["chi2", "predicted_decrease", "gn_rel", "tau"])
def test_a_check_copy_with_a_nan_is_refused_in_a_result(field: str) -> None:
    bad = _check().model_copy(update={field: math.nan})
    loc = _refused_at(FitResult, GOOD, "stationarity", bad)
    assert loc == ("stationarity", field)


def test_a_check_copy_whose_verdict_contradicts_it_is_refused_in_a_result() -> None:
    check = _check()
    bad = check.model_copy(update={"passed": not check.passed})
    with pytest.raises(ValidationError, match="passed must equal"):
        FitResult.model_validate({**_fields(GOOD), "stationarity": bad})


def test_an_active_bound_copy_with_an_unknown_side_is_refused_in_a_check() -> None:
    bad = ActiveBound(name=NAME, side="lower").model_copy(update={"side": "middle"})
    loc = _refused_at(StationarityCheck, _check(), "active", (bad,))
    assert loc == ("active", 0, "side")


@pytest.mark.parametrize("step", [-1.0, math.nan, math.inf])
def test_a_rule_copy_with_an_invalid_step_is_refused_in_a_check(step: float) -> None:
    rule = DifferenceRule(name=NAME, kind="central", step=1e-6)
    bad = rule.model_copy(update={"step": step})
    loc = _refused_at(StationarityCheck, _check(), "rules", (bad,))
    assert loc == ("rules", 0, "step")


@pytest.mark.parametrize(("field", "value"), [("tau", math.nan), ("message", "")])
def test_a_warning_copy_with_an_invalid_field_is_refused_in_a_result(
    field: str, value: object
) -> None:
    bad = _warning().model_copy(update={field: value})
    loc = _refused_at(FitResult, GOOD, "warnings", (bad,))
    assert loc == ("warnings", 0, "stationarity", field)


def test_valid_copies_still_enter_their_parents() -> None:
    check = _check()
    rule = DifferenceRule(name=NAME, kind="central", step=1e-6)
    copied = StationarityCheck.model_validate(
        {**_fields(check), "rules": (rule.model_copy(),), "active": ()}
    )
    assert copied.rules == (rule,)
    request = FitRequest.model_validate(
        {**_fields(GOOD.request), "settings": GOOD.request.settings.model_copy()}
    )
    assert request == GOOD.request
    result = FitResult.model_validate(
        {**_fields(GOOD), "stationarity": check.model_copy(), "outcome": GOOD.outcome}
    )
    assert result.stationarity == check
    outcome = EngineOutcome.model_validate(
        {**_fields(GOOD.outcome), "engine": EngineInfo(name="stub", version="0").model_copy()}
    )
    assert outcome.engine.name == "stub"


def _parameter() -> ParameterUncertainty:
    """Return the first parameter entry of the good result's uncertainty.

    Returns:
        ParameterUncertainty: The entry.
    """
    return GOOD.uncertainty.parameters[0]


def _t0() -> T0Diagnostics:
    """Return the good result's T0 diagnostics.

    Returns:
        T0Diagnostics: The diagnostics.

    Raises:
        TypeError: If the good result does not carry T0 diagnostics.
    """
    diagnostics = GOOD.uncertainty.diagnostics
    if not isinstance(diagnostics, T0Diagnostics):
        raise TypeError(type(diagnostics).__name__)
    return diagnostics


def _trace() -> ProfileTrace:
    """Return a valid two-point profile trace.

    Returns:
        ProfileTrace: The trace.
    """
    return ProfileTrace(name=NAME, values=(0.0, 1.0), delta_chi2=(0.0, 1.0))


def _profile() -> ProfileDiagnostics:
    """Return valid profile diagnostics with one trace.

    Returns:
        ProfileDiagnostics: The diagnostics.
    """
    return ProfileDiagnostics(
        scaling="absolute",
        quantile="normal",
        dof=1,
        max_threshold=CHI2_1_95,
        traces=(_trace(),),
        n_refits=0,
        n_failed_refits=0,
    )


def _uncertainty_cases() -> dict[str, tuple[type[BaseModel], BaseModel, str, object, str]]:
    """Name each uncertainty model's case: parent, valid parent, field, bad copy, bad field.

    Returns:
        dict[str, tuple[type[BaseModel], BaseModel, str, object, str]]: Case name to the parent
            class, a valid parent instance, the parent field, the copy (or a tuple holding it)
            and the copied field the error must name.
    """
    covariance = Covariance(names=(NAME,), matrix=((1.0,),))
    sigma = Sigma(value=1.0, method="t0_covariance_absolute")
    interval = Interval(level=0.68, lower=0.0, upper=1.0)
    return {
        "Covariance": (
            T0Diagnostics,
            _t0(),
            "sandwich",
            covariance.model_copy(update={"names": ()}),
            "names",
        ),
        "NoCovariance": (
            T0Diagnostics,
            _t0(),
            "sandwich",
            NoCovariance(reason="rank_deficient").model_copy(update={"reason": "bogus"}),
            "reason",
        ),
        "Sigma": (
            ParameterUncertainty,
            _parameter(),
            "sigma",
            sigma.model_copy(update={"value": math.nan}),
            "value",
        ),
        "NoSigma": (
            ParameterUncertainty,
            _parameter(),
            "sigma",
            NoSigma(reason="rank_deficient").model_copy(update={"reason": "bogus"}),
            "reason",
        ),
        "Interval": (
            ParameterUncertainty,
            _parameter(),
            "intervals",
            (interval.model_copy(update={"level": 2.0}),),
            "level",
        ),
        "ParameterUncertainty": (
            UncertaintyResult,
            GOOD.uncertainty,
            "parameters",
            (_parameter().model_copy(update={"estimate": math.inf}),),
            "estimate",
        ),
        "Verdict": (
            UncertaintyResult,
            GOOD.uncertainty,
            "verdict",
            GOOD.uncertainty.verdict.model_copy(update={"status": "bogus"}),
            "status",
        ),
        "T0Diagnostics": (
            UncertaintyResult,
            GOOD.uncertainty,
            "diagnostics",
            _t0().model_copy(update={"rcond": math.nan}),
            "rcond",
        ),
        "ProfileTrace": (
            ProfileDiagnostics,
            _profile(),
            "traces",
            (_trace().model_copy(update={"values": ()}),),
            "values",
        ),
        "ProfileDiagnostics": (
            UncertaintyResult,
            GOOD.uncertainty,
            "diagnostics",
            _profile().model_copy(update={"n_refits": -1}),
            "n_refits",
        ),
        "UncertaintyResult": (
            FitResult,
            GOOD,
            "uncertainty",
            GOOD.uncertainty.model_copy(update={"method": "bogus"}),
            "method",
        ),
    }


@pytest.mark.parametrize("case", sorted(_uncertainty_cases()))
def test_an_uncertainty_copy_with_an_invalid_field_is_refused_in_its_parent(case: str) -> None:
    parent, base, field, bad, bad_field = _uncertainty_cases()[case]
    loc = _refused_at(parent, base, field, bad)
    assert loc[0] == field
    assert loc[-1] == bad_field


def test_valid_uncertainty_copies_still_enter_their_parents() -> None:
    result = FitResult.model_validate(
        {**_fields(GOOD), "uncertainty": GOOD.uncertainty.model_copy()}
    )
    assert result.uncertainty == GOOD.uncertainty
    profile = ProfileDiagnostics.model_validate(
        {**_fields(_profile()), "traces": (_trace().model_copy(),)}
    )
    assert profile.traces == (_trace(),)
