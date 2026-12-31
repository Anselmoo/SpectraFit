"""A `model_copy` does not smuggle an invalid value into a fit result.

`model_copy(update=...)` skips field validation, and Pydantic reads `revalidate_instances` from
the class of the instance being validated. So the fitted cell, the engine outcome, the data and
the result each revalidate instances: a hand-made ``cell.model_copy(update={"value": nan})`` is
rejected where it enters the outcome, and an outcome copied with such a cell is rejected where
it enters the result, so `values_of` never returns a NaN the engine did not produce. NaN in
``y`` and ``sigma`` at a masked point stays legal.

The stored sigma policy (`FitResult.sigmas`) is decided from the outcome and T0 when the fit
runs; a result decides it again on validation and refuses a stored one that differs, naming the
first parameter, so a copy or a hand-edited JSON with a changed standard error never shows a
stale sigma, and every container of a result refuses such a copy. A structural scan keeps
`src` free of copies that could make one.
"""

import ast
import functools
import importlib
import json
import math
import pkgutil
import re
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, ValidationError
from tests.engine_errors import UnprovenErrors, stopped_early
from tests.model_results import four_kind_model, four_kinds, result_for
from tests.oracle.synthetic import bounded_set_b, width_at_bound

import spectrafit
from spectrafit.fitting import FitData, FitRequest, fit_spectrum, values_of
from spectrafit.fitting.joint import fit_joint
from spectrafit.fitting.run import VariantFit, modelled_result
from spectrafit.fitting.sigma_policy import parameter_sigmas
from spectrafit.fitting.types import (
    SIGMA_POLICY_UNDECIDABLE,
    EngineOutcome,
    FitResult,
    JointFitResult,
    JointInput,
    JointRequest,
)
from spectrafit.model.components import FittedParameter, GaussianPeak, get, qualified
from spectrafit.project.hashing import content_hash
from spectrafit.project.tiers import ModelledResult, OperationRef
from spectrafit.project.uncertainty import Sigma
from spectrafit.report.build import build_report
from spectrafit.synthetic.gate_cases import CaseName, Scaling, case_request

PRE1 = four_kinds()[0]
GOOD = result_for(four_kind_model())
DATA = FitData(x=(0.0, 1.0, 2.0), y=(1.0, 2.0, 3.0), axis_unit="1", value_unit="1")


def _outcome_fields(outcome: EngineOutcome) -> dict[str, object]:
    """Return the fields of an outcome by name, to rebuild it through its constructor.

    Args:
        outcome (EngineOutcome): The outcome to take apart.

    Returns:
        dict[str, object]: Field name to value.
    """
    return {name: getattr(outcome, name) for name in EngineOutcome.model_fields}


def _with_cell(cell: FittedParameter) -> tuple[FittedParameter, ...]:
    """Return the good outcome's cells with ``pre1.center`` replaced by ``cell``.

    Args:
        cell (FittedParameter): The replacement cell.

    Returns:
        tuple[FittedParameter, ...]: The cells in model order.
    """
    cells = GOOD.outcome.parameters
    return (cells[0], cell, *cells[2:])


def _center_copy(update: dict[str, object]) -> FittedParameter:
    """Return the ``pre1.center`` cell copied with ``update``, unvalidated.

    Args:
        update (dict[str, object]): Fields to overwrite.

    Returns:
        FittedParameter: The copy.
    """
    return GOOD.outcome.parameters[1].model_copy(update=update)


@pytest.mark.parametrize(
    "update",
    [
        {"value": float("nan")},
        {"value": float("inf")},
        {"value": float("-inf")},
        {"engine_sigma": -1.0},
        {"engine_sigma": float("nan")},
        {"name": ""},
    ],
    ids=["nan", "inf", "-inf", "negative-sigma", "nan-sigma", "empty-name"],
)
def test_a_cell_copied_with_an_invalid_field_is_rejected_in_an_outcome(
    update: dict[str, object],
) -> None:
    bad = _center_copy(update)
    with pytest.raises(ValidationError):
        EngineOutcome.model_validate(
            {**_outcome_fields(GOOD.outcome), "parameters": _with_cell(bad)}
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_cell_built_with_a_non_finite_value_is_rejected(value: float) -> None:
    with pytest.raises(ValidationError):
        FittedParameter(name=GOOD.outcome.parameters[1].name, value=value)


def test_an_outcome_copied_with_a_nan_cell_is_rejected_in_a_result() -> None:
    bad = _center_copy({"value": float("nan")})
    outcome = GOOD.outcome.model_copy(update={"parameters": _with_cell(bad)})
    with pytest.raises(ValidationError):
        FitResult(
            request=GOOD.request,
            outcome=outcome,
            stationarity=GOOD.stationarity,
            uncertainty=GOOD.uncertainty,
            sigmas=GOOD.sigmas,
        )


def _result_by(route: str, outcome: EngineOutcome) -> FitResult:
    """Build the good result with ``outcome`` by one of the three public routes.

    Args:
        route (str): ``init`` (constructor), ``validate-dict`` (`model_validate` of fields) or
            ``validate-copy`` (`model_validate` of a `model_copy` of the good result).
        outcome (EngineOutcome): The outcome to put in.

    Returns:
        FitResult: The result, if the route accepts the outcome.
    """
    if route == "init":
        return FitResult(
            request=GOOD.request,
            outcome=outcome,
            stationarity=GOOD.stationarity,
            uncertainty=GOOD.uncertainty,
            sigmas=GOOD.sigmas,
        )
    if route == "validate-dict":
        return FitResult.model_validate(
            {
                "request": GOOD.request,
                "outcome": outcome,
                "stationarity": GOOD.stationarity,
                "uncertainty": GOOD.uncertainty,
                "sigmas": GOOD.sigmas,
            }
        )
    return FitResult.model_validate(GOOD.model_copy(update={"outcome": outcome}))


@pytest.mark.parametrize("route", ["init", "validate-dict", "validate-copy"])
def test_values_of_never_reads_a_hand_made_nan(route: str) -> None:
    assert values_of(GOOD, PRE1).center == GOOD.outcome.parameters[1]
    bad = _center_copy({"value": float("nan")})
    outcome = GOOD.outcome.model_copy(update={"parameters": _with_cell(bad)})
    with pytest.raises(ValidationError) as caught:
        _result_by(route, outcome)
    assert [e["loc"] for e in caught.value.errors()] == [("outcome", "parameters", 1, "value")]


@pytest.mark.parametrize(
    "update",
    [{"rss": float("nan")}, {"rss": -1.0}, {"n_iterations": -1}, {"parameters": ()}],
    ids=["nan-rss", "negative-rss", "negative-iterations", "no-cells"],
)
def test_an_outcome_copied_with_an_invalid_field_is_rejected_in_a_result(
    update: dict[str, object],
) -> None:
    outcome = GOOD.outcome.model_copy(update=update)
    with pytest.raises(ValidationError):
        FitResult(
            request=GOOD.request,
            outcome=outcome,
            stationarity=GOOD.stationarity,
            uncertainty=GOOD.uncertainty,
            sigmas=GOOD.sigmas,
        )


def test_a_result_copied_with_an_invalid_outcome_is_rejected_on_validation() -> None:
    outcome = GOOD.outcome.model_copy(update={"rss": float("nan")})
    with pytest.raises(ValidationError):
        FitResult.model_validate(GOOD.model_copy(update={"outcome": outcome}))


@pytest.mark.parametrize(
    "update",
    [{"x": ("a", "b", "c")}, {"masked": (-1,)}, {"sigma": ("s", "s", "s")}],
    ids=["string-x", "negative-mask-index", "string-sigma"],
)
def test_data_copied_with_an_invalid_field_is_rejected_in_a_request(
    update: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        FitRequest(model=four_kind_model(), data=DATA.model_copy(update=update))


def test_data_copied_with_a_negative_mask_index_is_rejected_in_a_result() -> None:
    data = GOOD.request.data.model_copy(update={"masked": (-1,)})
    request = GOOD.request.model_copy(update={"data": data})
    with pytest.raises(ValidationError):
        FitResult(
            request=request,
            outcome=GOOD.outcome,
            stationarity=GOOD.stationarity,
            uncertainty=GOOD.uncertainty,
            sigmas=GOOD.sigmas,
        )


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"y": (1.0, float("nan"), 3.0)}, "x and y must be finite"),
        ({"y": (1.0, 2.0)}, "x has 3 points but y has 2"),
        ({"sigma": (1.0, 0.0, 1.0)}, "sigma must be finite and positive"),
        ({"sigma": (1.0, -1.0, 1.0)}, "sigma must be finite and positive"),
        (
            {"y": (1.0, float("nan"), 3.0), "sigma": (1.0, 0.0, 1.0), "masked": (1,)},
            "sigma at a masked point must be NaN or finite and positive",
        ),
        (
            {"y": (1.0, float("nan"), 3.0), "sigma": (1.0, -1.0, 1.0), "masked": (1,)},
            "sigma at a masked point must be NaN or finite and positive",
        ),
    ],
    ids=[
        "unmasked-nan-y",
        "length-mismatch",
        "unmasked-zero-sigma",
        "unmasked-negative-sigma",
        "masked-zero-sigma",
        "masked-negative-sigma",
    ],
)
def test_data_copied_with_an_invalid_value_is_rejected_in_a_result(
    update: dict[str, object], message: str
) -> None:
    data = GOOD.request.data.model_copy(update={"sigma": (1.0, 1.0, 1.0), **update})
    request = GOOD.request.model_copy(update={"data": data})
    with pytest.raises(ValidationError, match=message) as caught:
        FitResult(
            request=request,
            outcome=GOOD.outcome,
            stationarity=GOOD.stationarity,
            uncertainty=GOOD.uncertainty,
            sigmas=GOOD.sigmas,
        )
    assert [e["loc"] for e in caught.value.errors()] == [("request", "data")]


def test_data_copied_with_a_list_enters_a_request_as_a_tuple() -> None:
    copied = DATA.model_copy(update={"x": [0.0, 1.0, 2.0]})
    request = FitRequest(model=four_kind_model(), data=copied)
    assert request.data.x == (0.0, 1.0, 2.0)
    assert isinstance(request.data.x, tuple)


def test_data_copied_with_nan_at_a_masked_point_still_enters_a_request() -> None:
    nan = float("nan")
    copied = DATA.model_copy(
        update={"y": (1.0, nan, 3.0), "sigma": (1.0, nan, 1.0), "masked": (1,)}
    )
    data = FitRequest(model=four_kind_model(), data=copied).data
    assert data.masked == (1,)
    assert math.isnan(data.y[1])
    assert data.sigma is not None
    assert math.isnan(data.sigma[1])


def test_valid_copies_pass_and_compare_equal() -> None:
    cell = _center_copy({"value": 2.5})
    outcome = GOOD.outcome.model_copy(update={"parameters": _with_cell(cell)})
    result = FitResult(
        request=GOOD.request,
        outcome=outcome,
        stationarity=GOOD.stationarity,
        uncertainty=GOOD.uncertainty,
        sigmas=parameter_sigmas(outcome, GOOD.uncertainty),
    )
    rebuilt = EngineOutcome.model_validate(
        {
            **_outcome_fields(GOOD.outcome),
            "parameters": _with_cell(
                FittedParameter(
                    name=GOOD.outcome.parameters[1].name, value=2.5, engine_sigma=0.1, vary=True
                )
            ),
        }
    )
    assert result.outcome == rebuilt
    assert values_of(result, PRE1).center.value == 2.5
    assert FitResult.model_validate(result) == result


@pytest.mark.parametrize("cls", [FittedParameter, EngineOutcome, FitData, FitResult])
def test_the_lane_classes_revalidate_instances(cls: type[BaseModel]) -> None:
    assert cls.model_config.get("revalidate_instances") == "always"


@given(st.floats(allow_nan=True, allow_infinity=True))
def test_a_copied_cell_enters_an_outcome_iff_its_value_is_finite(value: float) -> None:
    fields = {
        **_outcome_fields(GOOD.outcome),
        "parameters": _with_cell(_center_copy({"value": value})),
    }
    if math.isfinite(value):
        outcome = EngineOutcome.model_validate(fields)
        assert outcome.parameters[1].value == value
    else:
        with pytest.raises(ValidationError):
            EngineOutcome.model_validate(fields)


@functools.cache
def _gate_fit(case: CaseName, replicate: int, scaling: Scaling) -> FitResult:
    """Fit one replicate of a coverage-gate case on the pinned core, once per session.

    Args:
        case (CaseName): The gate case.
        replicate (int): The replicate.
        scaling (Scaling): ``absolute`` (with the true sigma) or ``scaled`` (without).

    Returns:
        FitResult: The fit.
    """
    return fit_spectrum(case_request(case, replicate, scaling))


@functools.cache
def _held_fit(scaling: Scaling) -> FitResult:
    """Fit set B seed 45, whose absent third peak ends with its amplitude held at 0, once.

    The sigma policy of this fit withholds ``g3.amplitude`` (``at_bound``), marks the sigmas
    of its partners ``conditional_on`` it and shows the rest from the engine covariance, and
    the stationarity check holds the amplitude too.

    Args:
        scaling (Scaling): ``absolute`` (with the true sigma) or ``scaled`` (without).

    Returns:
        FitResult: The fit.
    """
    case = bounded_set_b(45)
    data = case.data
    if scaling == "scaled":
        data = FitData(
            x=data.x, y=data.y, sigma=None, axis_unit=data.axis_unit, value_unit=data.value_unit
        )
    return fit_spectrum(FitRequest(model=case.model, data=data))


_REAL_FITS: dict[str, Callable[[], FitResult]] = {
    "B-45-scaled": lambda: _held_fit("scaled"),
    "B-45-absolute": lambda: _held_fit("absolute"),
    "D1-45-absolute": lambda: fit_spectrum(stopped_early(45, "absolute")),
    "D1-107-absolute": lambda: _gate_fit("D1", 107, "absolute"),
}
"""Real fits: a held amplitude in both scalings, and D1 replicates 45 (no covariance) and 107."""

_POLICY_FITS: dict[str, Callable[[], FitResult]] = {
    **_REAL_FITS,
    "D1-45-absolute": lambda: fit_spectrum(
        stopped_early(45, "absolute"), engine=UnprovenErrors(0.4)
    ),
}
"""`_REAL_FITS`, with errors stated at D1 replicate 45, where core gives none to change."""


def test_the_held_fit_withholds_its_amplitude_at_the_bound_and_marks_its_partners() -> None:
    """The premise of every test on `_held_fit`: a held parameter, marks and shown sigmas."""
    for scaling in ("scaled", "absolute"):
        result = _held_fit(scaling)
        amplitude = qualified(get(result.request.model, "g3", GaussianPeak), "amplitude")
        decided = {entry.name: entry for entry in result.sigmas.parameters}
        assert decided[amplitude].sigma_withheld == "at_bound", scaling
        assert any(entry.conditional_on for entry in decided.values()), scaling
        assert any(isinstance(entry.sigma, Sigma) for entry in decided.values()), scaling
        assert amplitude in result.stationarity.held, scaling


def _shown_name(result: FitResult) -> str:
    """Return the first parameter of a fit that shows a sigma, so a sigma edit changes it.

    Args:
        result (FitResult): The fit.

    Returns:
        str: Its qualified name.
    """
    return next(e.name for e in result.sigmas.parameters if isinstance(e.sigma, Sigma))


def _with_stderr(result: FitResult, name: str, stderr: float) -> FitResult:
    """Copy a fit with another stderr for one parameter, keeping its stored sigmas.

    Args:
        result (FitResult): The fit.
        name (str): The parameter to edit.
        stderr (float): Its new standard error.

    Returns:
        FitResult: The unvalidated copy.
    """
    parameters = tuple(
        p.model_copy(update={"engine_sigma": stderr}) if p.name == name else p
        for p in result.outcome.parameters
    )
    outcome = result.outcome.model_copy(update={"parameters": parameters})
    return result.model_copy(update={"outcome": outcome})


def _stale(result: FitResult) -> tuple[FitResult, str]:
    """Copy a fit with the stderr of its first shown parameter doubled, keeping its sigmas.

    Args:
        result (FitResult): The fit.

    Returns:
        tuple[FitResult, str]: The unvalidated copy and the name of the edited parameter.
    """
    name = _shown_name(result)
    stderr = next(p.engine_sigma for p in result.outcome.parameters if p.name == name)
    assert stderr is not None
    return _with_stderr(result, name, 2.0 * stderr), name


def _stale_at(name: str) -> str:
    """Return the pattern of the error that names the first stale parameter.

    Args:
        name (str): The qualified parameter name.

    Returns:
        str: A regular expression for `pytest.raises`.
    """
    return f"sigmas differ from the sigma policy at {re.escape(name)}"


def test_a_result_copied_with_a_changed_stderr_and_stale_sigmas_is_refused() -> None:
    stale, name = _stale(_held_fit("scaled"))
    with pytest.raises(ValidationError, match=_stale_at(name)):
        FitResult.model_validate(stale)


def _shown_stderr() -> float:
    """Return the stderr of the first shown parameter of the absolute held fit.

    Returns:
        float: The engine's standard error, which the policy shows unscaled (factor 1).
    """
    result = _held_fit("absolute")
    shown = result.sigmas.of(_shown_name(result)).shown
    assert shown is not None
    return shown


@given(
    st.deferred(lambda: st.just(_shown_stderr()))
    | st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False)
)
def test_a_copied_stderr_validates_iff_it_is_the_one_the_policy_was_decided_from(
    stderr: float,
) -> None:
    result = _held_fit("absolute")
    assert result.sigmas.factor == 1.0
    name = _shown_name(result)
    copy = _with_stderr(result, name, stderr)
    if stderr == result.sigmas.of(name).shown:
        assert FitResult.model_validate(copy) == result
    else:
        with pytest.raises(ValidationError, match=_stale_at(name)):
            FitResult.model_validate(copy)


def test_a_stale_result_is_refused_where_it_enters_a_container() -> None:
    stale, name = _stale(_held_fit("scaled"))
    with pytest.raises(ValidationError, match=f"at {re.escape(name)}"):
        VariantFit(name="v", result=stale)


def test_a_result_with_a_policy_of_another_factor_is_refused() -> None:
    result = _held_fit("absolute")
    factor = result.sigmas.factor
    assert factor is not None
    stale = result.model_copy(
        update={"sigmas": result.sigmas.model_copy(update={"factor": 2.0 * factor})}
    )
    with pytest.raises(ValidationError, match="factor or held"):
        FitResult.model_validate(stale)


@pytest.mark.parametrize("case", sorted(_REAL_FITS))
def test_a_real_fit_round_trips_through_json(case: str) -> None:
    result = _REAL_FITS[case]()
    again = FitResult.model_validate_json(result.model_dump_json())
    assert again.sigmas == result.sigmas
    assert again == result


@pytest.mark.parametrize("case", sorted(_POLICY_FITS))
def test_a_json_with_a_changed_stderr_reads_with_the_policy_of_that_stderr(
    case: str,
) -> None:
    """The policy is a function of outcome and T0: read from a file it is decided again.

    Where a shown sigma comes from the engine covariance, doubling that parameter's stored
    stderr changes the sigmas read back. Where engine and T0 hold different parameters, every
    shown sigma is T0's, and doubling every engine stderr changes nothing. Which path a
    gate replicate takes can differ by platform on the same core (D1 replicate 107 ends with
    ``b.sigma`` on its bound on linux, not on darwin), so the test checks the rule of the path
    the fit took.
    """
    result = _POLICY_FITS[case]()
    engine = [
        e.name
        for e in result.sigmas.parameters
        if isinstance(e.sigma, Sigma) and e.sigma.method == "engine_covariance"
    ]
    data = json.loads(result.model_dump_json())
    for parameter in data["outcome"]["parameters"]:
        if (parameter["name"] in engine[:1] or not engine) and parameter[
            "engine_sigma"
        ] is not None:
            parameter["engine_sigma"] *= 2.0
    again = FitResult.model_validate_json(json.dumps(data))
    assert again.sigmas == parameter_sigmas(again.outcome, again.uncertainty)
    if engine:
        assert again.sigmas != result.sigmas
    else:
        assert any(isinstance(e.sigma, Sigma) for e in result.sigmas.parameters)
        assert again.sigmas == result.sigmas


@pytest.mark.parametrize("case", sorted(_REAL_FITS))
def test_a_result_written_before_the_sigma_policy_reads_with_the_policy_decided_again(
    case: str,
) -> None:
    result = _REAL_FITS[case]()
    data = json.loads(result.model_dump_json())
    del data["sigmas"]
    again = FitResult.model_validate_json(json.dumps(data))
    assert again.sigmas == result.sigmas
    assert again == result


def test_a_result_without_sigmas_and_with_a_broken_outcome_names_the_missing_input() -> None:
    result = _held_fit("absolute")
    data = json.loads(result.model_dump_json())
    del data["sigmas"]
    data["outcome"]["parameters"][0]["value"] = "not a number"
    with pytest.raises(ValidationError) as caught:
        FitResult.model_validate_json(json.dumps(data))
    (error,) = caught.value.errors()
    assert error["type"] == SIGMA_POLICY_UNDECIDABLE
    assert "cannot be decided again: outcome does not validate" in error["msg"]


@pytest.mark.parametrize("change", ["conditional_on", "value", "factor"])
def test_a_result_written_under_another_sigma_policy_reads_with_the_current_one(
    change: str,
) -> None:
    result = _held_fit("scaled")
    data = json.loads(result.model_dump_json())
    sigmas = data["sigmas"]
    if change == "factor":
        sigmas["factor"] *= 2.0
    for entry in sigmas["parameters"]:
        if change == "conditional_on" and entry["conditional_on"]:
            entry["conditional_on"] = []
        if change == "value" and "value" in entry["sigma"]:
            entry["sigma"]["value"] *= 2.0
    assert data["sigmas"] != json.loads(result.model_dump_json())["sigmas"]
    assert FitResult.model_validate_json(json.dumps(data)) == result
    assert FitResult.model_validate(data) == result


def test_the_report_decides_the_policy_of_a_stale_copy_again() -> None:
    result = _held_fit("scaled")
    outcome = result.outcome.model_copy(update={"covariance_dof": None})
    stale = result.model_copy(update={"outcome": outcome})
    rows = {row.name: row for row in build_report(stale, title="stale").parameters}
    decided = parameter_sigmas(outcome, result.uncertainty)
    for entry in decided.parameters:
        assert (rows[entry.name].sigma, rows[entry.name].sigma_method) == (
            entry.shown,
            entry.method,
        )


_PARENT = "sha256:" + "1" * 64
_OPERATION = OperationRef(name="fit", digest="sha256:" + "0" * 64)


def _with_stored(result: FitResult, stored: ModelledResult) -> dict[str, object]:
    """Return the fields of a fit result with a stored result and its content id set.

    Args:
        result (FitResult): The fit.
        stored (ModelledResult): The stored result to carry.

    Returns:
        dict[str, object]: The mapping a `FitResult` validates from.
    """
    fields = {name: getattr(result, name) for name in FitResult.model_fields}
    return fields | {"result": stored, "result_id": content_hash(stored)}


def _matching(other: ModelledResult, result: FitResult) -> ModelledResult:
    """Return another fit's stored result with the sigmas of the parameters both fits share.

    Args:
        other (ModelledResult): The stored result of another fit.
        result (FitResult): The fit whose policy the shared parameters take.

    Returns:
        ModelledResult: The stored result, the shared parameters' sigma, reason and mark set
            as ``result``'s policy shows them.
    """
    body = other.model_dump()
    decided = {entry.name: entry for entry in result.sigmas.parameters}
    for parameter in body["parameters"]:
        entry = decided.get(parameter["name"])
        if entry is not None:
            parameter["sigma"] = entry.shown
            parameter["sigma_method"] = entry.method
            parameter["sigma_withheld"] = (
                None if entry.sigma_withheld == "fixed" else entry.sigma_withheld
            )
            parameter["conditional_on"] = entry.conditional_on
    return ModelledResult.model_validate(body)


def test_a_stored_result_whose_sigmas_the_policy_shows_is_kept() -> None:
    result = _held_fit("scaled")
    stored = modelled_result(
        result, parents=(_PARENT,), operation=_OPERATION, parent_conditions=((),)
    )
    assert FitResult.model_validate(_with_stored(result, stored)).result == stored
    width = width_at_bound(0)
    other = modelled_result(
        fit_spectrum(FitRequest(model=width.model, data=width.data)),
        parents=(_PARENT,),
        operation=_OPERATION,
        parent_conditions=((),),
    )
    names = {p.name for p in result.outcome.parameters}
    assert names & {p.name for p in other.parameters}, "the background is shared"
    stranger = next(p.name for p in other.parameters if p.name not in names)
    with pytest.raises(ValidationError, match=f"names {re.escape(stranger)}, which the fit"):
        FitResult.model_validate(_with_stored(result, _matching(other, result)))


@pytest.mark.parametrize("change", ["sigma", "withheld", "conditional_on", "method"])
def test_a_stored_result_whose_sigmas_the_policy_does_not_show_is_refused(change: str) -> None:
    result = _held_fit("scaled")
    stored = modelled_result(
        result, parents=(_PARENT,), operation=_OPERATION, parent_conditions=((),)
    )
    body = stored.model_dump()
    if change == "sigma":
        shown = next(p for p in body["parameters"] if p["sigma"] is not None)
        shown["sigma"] *= 2.0
        name = shown["name"]
    elif change == "withheld":
        withheld = next(p for p in body["parameters"] if p["sigma_withheld"] is not None)
        withheld["sigma_withheld"] = None
        name = withheld["name"]
    elif change == "conditional_on":
        marked = next(p for p in body["parameters"] if p["conditional_on"])
        marked["conditional_on"] = ()
        name = marked["name"]
    else:
        shown = next(p for p in body["parameters"] if p["sigma"] is not None)
        assert shown["sigma_method"] == "engine_covariance"
        shown["sigma_method"] = "t0_covariance_scaled"
        name = shown["name"]
    edited = ModelledResult.model_validate(body)
    with pytest.raises(
        ValidationError, match=f"stored result shows another sigma at {re.escape(name)}"
    ):
        FitResult.model_validate(_with_stored(result, edited))


def test_a_copy_without_the_rebuilt_policy_fails_loudly() -> None:
    """The copies the fixtures make rebuild the policy; without it validation refuses them."""
    result = _held_fit("scaled")
    outcome = result.outcome.model_copy(update={"covariance_dof": None})
    stale = result.model_copy(update={"outcome": outcome})
    with pytest.raises(ValidationError, match=_stale_at(_shown_name(result))):
        FitResult.model_validate(stale)
    rebuilt = result.model_copy(
        update={"outcome": outcome, "sigmas": parameter_sigmas(outcome, result.uncertainty)}
    )
    assert FitResult.model_validate(rebuilt) == rebuilt


_FIT_SEAM_KEYS: Final[frozenset[str]] = frozenset({"outcome", "uncertainty", "request", "sigmas"})
"""The fields of a `FitResult` its sigma policy is decided from, or the policy itself."""

_OPAQUE_COPIES: Final[frozenset[str]] = frozenset(
    {
        "spectrafit/assess/profile.py::_fixed_model",
        "spectrafit/fitting/joint.py::_flat_problem",
        "spectrafit/fitting/joint.py::_shifted_model",
        "spectrafit/fitting/run.py::_at_endpoint",
        "spectrafit/fitting/seed.py::_set_start",
        "spectrafit/fitting/start_check.py::_with_starts",
        "spectrafit/model/components.py::with_width_floors",
        "spectrafit/model/ir/nodes.py::_validated_copy",
        "spectrafit/modules/mossbauer_sites.py::_at_half_width",
        "spectrafit/reading/hdf5.py::data_explain",
        "spectrafit/reading/nexus.py::_walk",
        "spectrafit/synthetic/gate_cases.py::_start_model",
        "spectrafit/synthetic/scenarios.py::_with_value",
        "spectrafit/synthetic/template.py::with_values",
    }
)
"""Copies whose ``update`` is not a dict literal, so the scan cannot read its keys. Each copies a
model component, an IR node or a file explanation, never a fit result (reviewed by hand).
Shrink-only: an entry that no longer matches fails, a new one fails until reviewed."""


class _CopySite(BaseModel):
    """One ``model_copy`` or ``model_construct`` call the scan reports.

    Attributes:
        where (str): ``<path below src>::<enclosing function>``.
        line (int): Line of the call.
        keys (frozenset[str] | None): The keys of a literal ``update``; None where it is not a
            dict literal of string keys.
        constructs (bool): Whether the call is a ``FitResult.model_construct``.
    """

    model_config = ConfigDict(frozen=True)

    where: str
    line: int
    keys: frozenset[str] | None
    constructs: bool = False


def _update_keys(call: ast.Call) -> frozenset[str] | None:
    """Return the string keys of the ``update`` dict literal of a copy call.

    Args:
        call (ast.Call): A ``model_copy`` call.

    Returns:
        frozenset[str] | None: Empty without ``update``; None for anything but a dict literal of
            string constants (a name, a comprehension, a ``**`` spread).
    """
    update = next((k.value for k in call.keywords if k.arg == "update"), None)
    if update is None:
        return frozenset()
    if not isinstance(update, ast.Dict):
        return None
    keys = [k.value if isinstance(k, ast.Constant) else None for k in update.keys]
    if not all(isinstance(k, str) for k in keys):
        return None
    return frozenset(str(k) for k in keys)


def _copy_sites(source: str, path: str) -> list[_CopySite]:
    """Find every ``model_copy`` call and every ``FitResult.model_construct`` in one module.

    Args:
        source (str): The module source.
        path (str): Its path below ``src``, for the report.

    Returns:
        list[_CopySite]: The calls, in source order.
    """
    sites: list[_CopySite] = []

    def visit(node: ast.AST, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            inner = function
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                inner = child.name
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                attribute = child.func
                where = f"{path}::{function}"
                if attribute.attr == "model_copy":
                    sites.append(
                        _CopySite(where=where, line=child.lineno, keys=_update_keys(child))
                    )
                if (
                    attribute.attr == "model_construct"
                    and isinstance(attribute.value, ast.Name)
                    and attribute.value.id == "FitResult"
                ):
                    sites.append(
                        _CopySite(where=where, line=child.lineno, keys=None, constructs=True)
                    )
            visit(child, inner)

    visit(ast.parse(source), "<module>")
    return sites


def _violations(sites: list[_CopySite]) -> tuple[list[str], set[str]]:
    """Return the sites that may put a stale sigma policy into a fit result.

    Args:
        sites (list[_CopySite]): The scanned calls.

    Returns:
        tuple[list[str], set[str]]: The violations (a literal update touching a fit-seam key, a
            ``FitResult.model_construct``, an opaque update not on `_OPAQUE_COPIES`), and the
            opaque sites found.
    """
    found: list[str] = []
    opaque: set[str] = set()
    for site in sites:
        if site.constructs:
            found.append(f"{site.where}:{site.line} FitResult.model_construct")
        elif site.keys is None:
            opaque.add(site.where)
            if site.where not in _OPAQUE_COPIES:
                found.append(f"{site.where}:{site.line} model_copy with an unreadable update")
        elif site.keys & _FIT_SEAM_KEYS:
            touched = ", ".join(sorted(site.keys & _FIT_SEAM_KEYS))
            found.append(f"{site.where}:{site.line} model_copy updates {touched}")
    return found, opaque


_PLANTED = """
def stale(result, outcome, changes):
    a = result.model_copy(update={"sigmas": None})
    b = result.model_copy(update={"outcome": outcome, "result_id": None})
    c = result.model_copy(update=changes)
    d = FitResult.model_construct(outcome=outcome)
    return result.model_copy(update={"result": None, "result_id": None})
"""


@pytest.mark.structural
def test_the_copy_scan_finds_planted_stale_copies() -> None:
    found, opaque = _violations(_copy_sites(_PLANTED, "planted.py"))
    assert found == [
        "planted.py::stale:3 model_copy updates sigmas",
        "planted.py::stale:4 model_copy updates outcome",
        "planted.py::stale:5 model_copy with an unreadable update",
        "planted.py::stale:6 FitResult.model_construct",
    ]
    assert opaque == {"planted.py::stale"}


@pytest.mark.structural
def test_no_src_copy_can_put_a_stale_sigma_policy_into_a_fit_result() -> None:
    root = Path(spectrafit.__file__).parent.parent
    sites = [
        site
        for path in sorted(root.joinpath("spectrafit").rglob("*.py"))
        for site in _copy_sites(path.read_text(encoding="utf-8"), path.relative_to(root).as_posix())
    ]
    found, opaque = _violations(sites)
    assert found == []
    assert opaque == _OPAQUE_COPIES


def _fields_with(result: type[BaseModel]) -> list[tuple[type[BaseModel], str]]:
    """Return every Pydantic field in `spectrafit` whose annotation holds a kind of fit result.

    Args:
        result (type[BaseModel]): `FitResult` or `JointFitResult`.

    Returns:
        list[tuple[type[BaseModel], str]]: The model class and the field name.
    """
    fields: list[tuple[type[BaseModel], str]] = []
    for info in pkgutil.walk_packages(spectrafit.__path__, "spectrafit."):
        module = importlib.import_module(info.name)
        for value in vars(module).values():
            if (
                isinstance(value, type)
                and issubclass(value, BaseModel)
                and value.__module__ == module.__name__
            ):
                fields.extend(
                    (value, name)
                    for name, field in value.model_fields.items()
                    if re.search(rf"\b{result.__name__}\b", repr(field.annotation))
                )
    return fields


@pytest.mark.structural
def test_every_container_of_a_fit_result_refuses_a_stale_one() -> None:
    """Each container is validated with only the stale result: its error must be among them."""
    stale, name = _stale(_held_fit("scaled"))
    fields = _fields_with(FitResult)
    assert {f"{owner.__module__}.{owner.__qualname__}" for owner, _ in fields} >= {
        "spectrafit.fitting._shard.ShardRow",
        "spectrafit.fitting.batch.BatchRow",
        "spectrafit.fitting.design.DesignRow",
        "spectrafit.fitting.run.VariantFit",
    }
    for owner, field in fields:
        with pytest.raises(ValidationError, match=f"at {re.escape(name)}") as caught:
            owner.model_validate({field: stale})
        assert any(error["loc"][:1] == (field,) for error in caught.value.errors()), owner


@pytest.mark.structural
def test_every_container_of_a_joint_fit_refuses_a_stale_one() -> None:
    held = _held_fit("scaled")
    spectra = tuple(
        JointInput(signal="sha256:" + digit * 64, data=held.request.data) for digit in "ab"
    )
    joint = fit_joint(JointRequest(spectra=spectra, model=held.request.model))
    name = next(p.name for p in joint.outcome.parameters if p.engine_sigma is not None)
    parameters = tuple(
        p.model_copy(update={"engine_sigma": 2.0 * p.engine_sigma})
        if p.name == name and p.engine_sigma is not None
        else p
        for p in joint.outcome.parameters
    )
    stale = joint.model_copy(
        update={"outcome": joint.outcome.model_copy(update={"parameters": parameters})}
    )
    fields = _fields_with(JointFitResult)
    assert "spectrafit.modules.stacked.StackedFit" in {
        f"{owner.__module__}.{owner.__qualname__}" for owner, _ in fields
    }
    for owner, field in fields:
        with pytest.raises(ValidationError, match="sigmas differ from the sigma policy") as caught:
            owner.model_validate({field: stale})
        assert any(error["loc"][:1] == (field,) for error in caught.value.errors()), owner
