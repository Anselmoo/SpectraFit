"""The sigma policy of a fit: which parameter sigma every door shows, withholds or marks.

`parameter_sigmas` decides once per fit, and `FitResult.sigmas` stores the decision: the
engine's reason to withhold comes first, then T0's ``rank_deficient``, then the factor that
puts the engine's error on T0's scale; a shown sigma is conditional on every parameter the
engine or T0 holds at a bound but its own. The cases are coverage-gate replicates (D1 45, 107
and 431, G3 140 with its shoulder pressed onto its bound, `_case`) and copies of their engine
outcome with other held or withheld sets; the models that carry the policy (`ParameterSigma`,
`ParameterSigmas`, the stored `ParameterValue`, the report and batch rows) refuse a mark or a
reason that contradicts it.
"""

import csv
import functools
import io

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.engine_errors import UnprovenErrors, stopped_early

from spectrafit.fitting import FitRequest, FitResult, fit_spectrum
from spectrafit.fitting.batch import (
    BatchItem,
    ParameterRow,
    read_results_csv,
    results_csv,
    run_batch,
)
from spectrafit.fitting.derived import derived_quantities, noise_factor
from spectrafit.fitting.sigma_policy import parameter_sigmas, parameter_text, stored_parameter
from spectrafit.fitting.types import (
    ActiveBound,
    EngineOutcome,
    MissingSigma,
    ParameterSigma,
    ParameterSigmas,
)
from spectrafit.model.components import FitModel, GaussianPeak, qualified
from spectrafit.notebook._render import fit_view
from spectrafit.project.tiers import ParameterValue
from spectrafit.project.uncertainty import (
    NoSigma,
    NoSigmaReason,
    PolicySigmaMethod,
    ProfileDiagnostics,
    Sigma,
    SigmaMethod,
    T0Diagnostics,
)
from spectrafit.report.build import build_report
from spectrafit.report.model import ParameterRow as ReportRow
from spectrafit.report.tables import parameters_csv
from spectrafit.synthetic.gate_cases import CaseName, Scaling, case_request

_SCALINGS: tuple[Scaling, ...] = ("absolute", "scaled")
_SHOWN = Sigma(value=0.5, method="engine_covariance")


def _named(model: FitModel, component_id: str, parameter: str) -> str:
    """Return the qualified name of one parameter of a model, built by `qualified`.

    Args:
        model (FitModel): The model.
        component_id (str): The component id.
        parameter (str): The parameter of that component.

    Returns:
        str: The qualified name.
    """
    (component,) = (c for c in model.components if c.id == component_id)
    return qualified(component, parameter)


_D1 = case_request("D1", 0, "absolute").model
_G3 = case_request("G3", 0, "absolute").model
A_AMPLITUDE, A_CENTER = _named(_D1, "a", "amplitude"), _named(_D1, "a", "center")
B_AMPLITUDE, B_WIDTH = _named(_D1, "b", "amplitude"), _named(_D1, "b", "sigma")
SHOULDER_AMPLITUDE = _named(_G3, "shoulder", "amplitude")
SHOULDER_CENTER = _named(_G3, "shoulder", "center")
MAIN_CENTER, MAIN_WIDTH = _named(_G3, "main", "center"), _named(_G3, "main", "sigma")
BESIDE_SHOULDER = (
    _named(_G3, "bg", "c"),
    _named(_G3, "main", "amplitude"),
    MAIN_CENTER,
    MAIN_WIDTH,
)
"""The parameters of G3 that keep a sigma beside the absent shoulder."""


_DIP = 10.0
"""Depth of the dip pressing G3's shoulder onto its bound: 20 times the noise sigma 0.5."""


def _case(case: CaseName, replicate: int, scaling: Scaling) -> FitRequest:
    """Return the request of one gate replicate; for G3, its shoulder pressed onto its bound.

    Core cuts bound-crossing steps, so no G3 replicate in 0..499 ends with the shoulder on a bound.
    The G3 request therefore starts the shoulder amplitude on its lower bound 0 and subtracts a
    Gaussian dip of depth `_DIP` at the shoulder's start centre and width from the data: engine and
    T0 then both hold ``shoulder.amplitude`` alone, the engine withholds the shoulder centre and
    width as ``rank_deficient`` and T0 excludes them, under either scaling, for replicates 0 and 140
    and under a relative jitter of 1e-15 to 1e-13 of the data (30 draws each). Other cases are the
    gate request unchanged.

    Args:
        case (CaseName): The gate case.
        replicate (int): The replicate.
        scaling (Scaling): ``absolute`` (with the true sigma) or ``scaled`` (without).

    Returns:
        FitRequest: The request.
    """
    request = case_request(case, replicate, scaling)
    if case != "G3":
        return request
    (shoulder,) = (c for c in request.model.components if c.id == "shoulder")
    assert isinstance(shoulder, GaussianPeak)
    x = np.asarray(request.data.x)
    dip = _DIP * np.exp(-0.5 * ((x - shoulder.center.value) / shoulder.sigma.value) ** 2)
    pressed = shoulder.model_copy(
        update={"amplitude": shoulder.amplitude.model_copy(update={"value": 0.0})}
    )
    model = request.model.model_copy(
        update={
            "components": tuple(
                pressed if c.id == "shoulder" else c for c in request.model.components
            )
        }
    )
    y = tuple((np.asarray(request.data.y) - dip).tolist())
    data = request.data.model_copy(update={"y": y})
    return request.model_copy(update={"model": model, "data": data})


@functools.cache
def _fit(case: CaseName, replicate: int, scaling: Scaling) -> FitResult:
    """Fit one replicate of `_case` on the pinned core, once per session.

    Args:
        case (CaseName): The gate case.
        replicate (int): The replicate.
        scaling (Scaling): ``absolute`` (with the true sigma) or ``scaled`` (without).

    Returns:
        FitResult: The fit.
    """
    return fit_spectrum(_case(case, replicate, scaling))


def _stderr(outcome: EngineOutcome, name: str) -> float | None:
    """Return the engine's standard error of one parameter.

    Args:
        outcome (EngineOutcome): The engine's outcome.
        name (str): The parameter name.

    Returns:
        float | None: The engine's number, None where it gives none.
    """
    return next(p.engine_sigma for p in outcome.parameters if p.name == name)


def test_the_engine_reason_comes_before_t0s() -> None:
    """D1 45 ends away from a minimum: core has no covariance, whatever rank T0 finds there.

    Where an engine states an error for the centre all the same, T0's reason withholds it.
    """
    request = stopped_early(45, "absolute")
    core = fit_spectrum(request)
    assert core.sigmas.of(A_AMPLITUDE).sigma_withheld == "rank_deficient"
    assert core.sigmas.of(A_CENTER).sigma_withheld == "no_covariance"
    result = fit_spectrum(request, engine=UnprovenErrors(0.4))
    assert result.sigmas.of(A_AMPLITUDE).sigma_withheld == "rank_deficient"
    assert result.sigmas.of(A_CENTER).sigma_withheld == "rank_deficient"
    assert result.outcome.sigma_reason(A_CENTER) is None
    g3 = _fit("G3", 140, "absolute")
    t0 = {p.name: p.sigma for p in g3.uncertainty.parameters}
    assert t0[SHOULDER_CENTER] == NoSigma(reason="excluded")
    assert g3.sigmas.of(SHOULDER_CENTER).sigma_withheld == "rank_deficient"
    assert g3.sigmas.of(SHOULDER_AMPLITUDE).sigma_withheld == "at_bound"


def test_a_sigma_beside_a_parameter_the_engine_holds_carries_its_mark() -> None:
    result = _fit("D1", 431, "absolute")
    entry = result.sigmas.of(B_AMPLITUDE)
    assert entry.conditional_on == (B_WIDTH,)
    assert entry.shown == _stderr(result.outcome, B_AMPLITUDE)
    assert result.sigmas.of(B_WIDTH) == ParameterSigma(
        name=B_WIDTH, sigma=NoSigma(reason="at_bound")
    )


@pytest.mark.parametrize("scaling", _SCALINGS)
def test_a_sigma_beside_an_absent_shoulder_is_marked_and_on_t0s_scale(scaling: Scaling) -> None:
    result = _fit("G3", 140, scaling)
    factor = noise_factor(result.outcome, result.uncertainty)
    assert factor is not None
    assert result.sigmas.factor == factor
    assert (scaling == "absolute") == (factor == 1.0)
    assert result.sigmas.held == (SHOULDER_AMPLITUDE,)
    for name in BESIDE_SHOULDER:
        stderr = _stderr(result.outcome, name)
        assert stderr is not None
        entry = result.sigmas.of(name)
        assert entry.sigma == Sigma(value=stderr * factor, method="engine_covariance")
        assert entry.conditional_on == (SHOULDER_AMPLITUDE,)
    sigma_rows = [d for d in result.derived if isinstance(d.sigma, Sigma)]
    assert sigma_rows
    assert all(d.conditional_on == (SHOULDER_AMPLITUDE,) for d in sigma_rows)


def _engine_not_holding(result: FitResult) -> EngineOutcome:
    """Return the outcome of a fit as an engine that puts nothing on a bound would give it.

    The parameters the engine held keep no standard error, now without a reason.

    Args:
        result (FitResult): The fit.

    Returns:
        EngineOutcome: The outcome without ``at_bound`` and without the ``at_bound`` reasons.
    """
    outcome = result.outcome
    return outcome.model_copy(
        update={
            "at_bound": (),
            "missing_sigma": tuple(m for m in outcome.missing_sigma if m.reason != "at_bound"),
            "warnings": tuple(w for w in outcome.warnings if w.kind != "parameter_at_bound"),
        }
    )


def test_a_parameter_only_t0_holds_marks_the_parameter_sigmas_not_the_derived_ones() -> None:
    """A parameter row shows T0's labelled sigma with T0's marks; a derived row none.

    T0 holds the shoulder amplitude, the engine nothing: the held sets differ, so the engine's
    error is never shown. Each row beside the shoulder shows T0's own sigma, labelled
    ``t0_covariance_absolute``, conditional on T0's held set; the derived quantities have no
    factor and stay ``not_estimated``, so none of them carries a mark.
    """
    result = _fit("G3", 140, "absolute")
    outcome = _engine_not_holding(result)
    policy = parameter_sigmas(outcome, result.uncertainty)
    assert policy.held == (SHOULDER_AMPLITUDE,)
    assert policy.factor is None
    t0 = {p.name: p.sigma for p in result.uncertainty.parameters}
    for name in BESIDE_SHOULDER:
        sigma = t0[name]
        assert isinstance(sigma, Sigma)
        assert sigma.method == "t0_covariance_absolute"
        assert policy.of(name).sigma == sigma
        assert policy.of(name).conditional_on == (SHOULDER_AMPLITUDE,)
    assert policy.of(SHOULDER_AMPLITUDE).sigma_withheld == "no_covariance"
    data = result.request.data
    derived = derived_quantities(
        result.request.model,
        outcome,
        result.uncertainty,
        sigmas=policy,
        axis_unit=data.axis_unit,
        value_unit=data.value_unit,
    )
    beside = [d for d in derived if d.component == "main"]
    assert beside
    assert all(d.sigma == NoSigma(reason="not_estimated") for d in beside)
    assert all(d.conditional_on == () for d in derived)
    withheld = [d for d in derived if d.component == "shoulder"]
    assert withheld
    assert all(isinstance(d.sigma, NoSigma) for d in withheld)


def test_a_derived_sigma_follows_the_policys_withheld_dependency_and_factor() -> None:
    result = _fit("G3", 140, "scaled")
    factor = result.sigmas.factor
    assert factor is not None
    data = result.request.data
    unidentified = result.sigmas.model_copy(
        update={
            "parameters": tuple(
                ParameterSigma(name=e.name, sigma=NoSigma(reason="near_fold"))
                if e.name == MAIN_WIDTH
                else e
                for e in result.sigmas.parameters
            )
        }
    )
    derived = {
        d.name: d
        for d in derived_quantities(
            result.request.model,
            result.outcome,
            result.uncertainty,
            sigmas=unidentified,
            axis_unit=data.axis_unit,
            value_unit=data.value_unit,
        )
    }
    assert derived["main.fwhm"].sigma == NoSigma(reason="near_fold")
    height = result.outcome.derived_entry("main", "height")
    assert height is not None
    assert height.engine_sigma is not None
    assert derived["main.height"].sigma == Sigma(
        value=height.engine_sigma * factor, method="engine_covariance"
    )


def test_a_sigma_is_never_conditional_on_its_own_parameter() -> None:
    """A held parameter's shown sigma names every held parameter but itself.

    The engine holds only the main centre, T0 the main centre and the shoulder amplitude (a
    copy of T0's diagnostics): the held sets differ, so the rows show T0's own sigma, labelled
    ``t0_covariance_absolute``, conditional on T0's held set without the row's own parameter.
    """
    result = _fit("G3", 140, "absolute")
    outcome = _engine_not_holding(result)
    diagnostics = result.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    both = tuple(sorted((MAIN_CENTER, SHOULDER_AMPLITUDE)))
    uncertainty = result.uncertainty.model_copy(
        update={"diagnostics": diagnostics.model_copy(update={"at_bound": both})}
    )
    t0 = {p.name: p.sigma for p in result.uncertainty.parameters}
    own = t0[MAIN_CENTER]
    assert isinstance(own, Sigma)
    assert own.method == "t0_covariance_absolute"
    at_center = (ActiveBound(name=MAIN_CENTER, side="lower"),)
    policy = parameter_sigmas(outcome.model_copy(update={"at_bound": at_center}), uncertainty)
    assert policy.held == tuple(sorted((MAIN_CENTER, SHOULDER_AMPLITUDE)))
    assert policy.of(MAIN_CENTER).sigma == own
    assert policy.of(MAIN_CENTER).conditional_on == (SHOULDER_AMPLITUDE,)
    assert policy.of(MAIN_WIDTH).conditional_on == tuple(sorted((MAIN_CENTER, SHOULDER_AMPLITUDE)))


def test_a_fit_whose_scales_cannot_be_matched_shows_t0s_sigma_with_t0s_method() -> None:
    result = _fit("G3", 140, "scaled")
    bare = result.outcome.model_copy(update={"covariance_dof": None})
    policy = parameter_sigmas(bare, result.uncertainty)
    assert policy.factor is None
    t0 = {p.name: p.sigma for p in result.uncertainty.parameters}
    for name in BESIDE_SHOULDER:
        entry = policy.of(name)
        sigma = t0[name]
        assert isinstance(sigma, Sigma)
        assert sigma.method == "t0_covariance_scaled"
        assert entry.sigma == sigma
        assert (entry.method, entry.sigma_withheld) == ("t0_covariance_scaled", None)
        assert entry.conditional_on == tuple(n for n in _t0_held(result) if n != name)
    assert policy.of(SHOULDER_CENTER).sigma == NoSigma(reason="rank_deficient")
    assert policy.of(SHOULDER_CENTER).method is None


def _t0_held(result: FitResult) -> tuple[str, ...]:
    """Return the parameters T0 holds at a bound, sorted.

    Args:
        result (FitResult): The fit.

    Returns:
        tuple[str, ...]: T0's ``at_bound``; empty without T0 diagnostics.
    """
    diagnostics = result.uncertainty.diagnostics
    return tuple(sorted(diagnostics.at_bound)) if isinstance(diagnostics, T0Diagnostics) else ()


def _unmatched(result: FitResult) -> EngineOutcome:
    """Return the outcome of a fit without its covariance degrees of freedom (factor None).

    Args:
        result (FitResult): The fit.

    Returns:
        EngineOutcome: The copy.
    """
    return result.outcome.model_copy(update={"covariance_dof": None})


def test_t0s_own_sigma_is_not_marked_with_a_parameter_only_the_engine_holds() -> None:
    """T0's own sigma is marked by T0's held set alone, on inputs set explicitly.

    Every input of the checked entry is constructed: the engine holds ``b.sigma`` and gives
    ``b.amplitude`` a standard error, T0 holds ``a.center`` and not ``b.sigma`` and gives
    ``b.amplitude`` its own sigma. What a real D1 107 fit holds, and what T0 gives it, differs
    by platform (T0 holds ``b.sigma`` on Linux, not on darwin), so the rule is
    tested on a copy that fixes them, not on the fit's own values.
    """
    result = _fit("D1", 107, "scaled")
    diagnostics = result.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    own = Sigma(value=0.25, method="t0_covariance_scaled")
    t0 = tuple(
        p.model_copy(update={"sigma": own}) if p.name == B_AMPLITUDE else p
        for p in result.uncertainty.parameters
    )
    uncertainty = result.uncertainty.model_copy(
        update={
            "parameters": t0,
            "diagnostics": diagnostics.model_copy(update={"at_bound": (A_CENTER,)}),
        }
    )
    outcome = _with_stderr(result, B_AMPLITUDE, 0.5).model_copy(
        update={
            "covariance_dof": None,
            "at_bound": (ActiveBound(name=B_WIDTH, side="lower"),),
        }
    )
    policy = parameter_sigmas(outcome, uncertainty)
    assert policy.factor is None
    assert policy.held == tuple(sorted((A_CENTER, B_WIDTH)))
    entry = policy.of(B_AMPLITUDE)
    assert (entry.sigma, entry.conditional_on) == (own, (A_CENTER,))


def test_an_unmatched_scale_judges_the_zero_floor_on_t0s_sigma_not_the_engines() -> None:
    result = _fit("G3", 140, "scaled")
    zero = _with_stderr(result, MAIN_CENTER, 0.0)
    unmatched = zero.model_copy(update={"covariance_dof": None})
    t0 = {p.name: p.sigma for p in result.uncertainty.parameters}
    shown = parameter_sigmas(unmatched, result.uncertainty).of(MAIN_CENTER)
    assert isinstance(t0[MAIN_CENTER], Sigma)
    assert shown.sigma == t0[MAIN_CENTER]
    tiny = tuple(
        p.model_copy(update={"sigma": Sigma(value=1e-300, method="t0_covariance_scaled")})
        if p.name == MAIN_CENTER
        else p
        for p in result.uncertainty.parameters
    )
    uncertainty = result.uncertainty.model_copy(update={"parameters": tiny})
    withheld = parameter_sigmas(_unmatched(result), uncertainty).of(MAIN_CENTER)
    assert withheld.sigma == NoSigma(reason="zero_sigma")


def test_without_t0_diagnostics_an_unmatched_scale_shows_no_sigma() -> None:
    result = _fit("G3", 140, "absolute")
    profile = ProfileDiagnostics(
        scaling="absolute",
        quantile="normal",
        dof=1,
        max_threshold=9.0,
        traces=(),
        n_refits=0,
        n_failed_refits=0,
    )
    policy = parameter_sigmas(
        result.outcome, result.uncertainty.model_copy(update={"diagnostics": profile})
    )
    assert policy.factor is None
    for name in BESIDE_SHOULDER:
        assert policy.of(name).sigma == NoSigma(reason="not_estimated")


def _with_stderr(
    result: FitResult, name: str, stderr: float, value: float | None = None
) -> EngineOutcome:
    """Return the outcome of a fit with one parameter's standard error, and value, replaced.

    Args:
        result (FitResult): The fit.
        name (str): The parameter.
        stderr (float): Its new standard error.
        value (float | None): Its new value; None keeps the fitted one.

    Returns:
        EngineOutcome: The copy.
    """
    update: dict[str, float] = {"engine_sigma": stderr}
    if value is not None:
        update["value"] = value
    cells = tuple(
        p.model_copy(update=update) if p.name == name else p for p in result.outcome.parameters
    )
    return result.outcome.model_copy(update={"parameters": cells})


@pytest.mark.parametrize("stderr", [0.0, 1e-300, 5e-324, 1e-14], ids=str)
def test_an_error_below_the_resolution_of_its_value_is_withheld_as_zero_sigma(
    stderr: float,
) -> None:
    result = _fit("G3", 140, "absolute")
    policy = parameter_sigmas(_with_stderr(result, MAIN_CENTER, stderr), result.uncertainty)
    center = policy.of(MAIN_CENTER)
    assert (center.sigma, center.shown, center.sigma_withheld, center.conditional_on) == (
        NoSigma(reason="zero_sigma"),
        None,
        "zero_sigma",
        (),
    )


@pytest.mark.parametrize(("value", "stderr"), [(7112.0, 1e-9), (1e-6, 1e-20)])
def test_a_tiny_but_real_error_is_shown(value: float, stderr: float) -> None:
    result = _fit("G3", 140, "absolute")
    outcome = _with_stderr(result, MAIN_CENTER, stderr, value)
    center = parameter_sigmas(outcome, result.uncertainty).of(MAIN_CENTER)
    assert center.sigma == Sigma(value=stderr, method="engine_covariance")


def test_at_a_value_of_exactly_zero_only_the_normal_float_floor_withholds() -> None:
    """The known limit of `is_zero_error`: without a scale at value 0, 1e-300 is shown."""
    result = _fit("G3", 140, "absolute")
    shown = parameter_sigmas(_with_stderr(result, MAIN_CENTER, 1e-300, 0.0), result.uncertainty)
    assert shown.of(MAIN_CENTER).sigma == Sigma(value=1e-300, method="engine_covariance")
    floor = parameter_sigmas(_with_stderr(result, MAIN_CENTER, 5e-324, 0.0), result.uncertainty)
    assert floor.of(MAIN_CENTER).sigma_withheld == "zero_sigma"


def test_a_parameter_t0_does_not_list_shows_none() -> None:
    result = _fit("G3", 140, "absolute")
    listed = tuple(p for p in result.uncertainty.parameters if p.name != MAIN_WIDTH)
    policy = parameter_sigmas(
        result.outcome, result.uncertainty.model_copy(update={"parameters": listed})
    )
    assert policy.of(MAIN_WIDTH).sigma == NoSigma(reason="not_estimated")


@pytest.mark.parametrize("method", ["profile_likelihood"])
def test_a_policy_entry_refuses_a_sigma_method_no_policy_rule_gives(method: SigmaMethod) -> None:
    with pytest.raises(ValidationError, match=method):
        ParameterSigma(name="p1", sigma=Sigma(value=0.5, method=method))


@pytest.mark.parametrize("method", ["t0_covariance_absolute", "t0_covariance_scaled"])
def test_a_policy_entry_names_t0s_method_of_either_scaling(method: PolicySigmaMethod) -> None:
    """T0's own sigma is shown labelled under absolute scaling as under scaled."""
    entry = ParameterSigma(name="p1", sigma=Sigma(value=0.5, method=method))
    assert (entry.shown, entry.method, entry.sigma_withheld) == (0.5, method, None)


def test_a_fixed_parameter_is_stored_without_a_reason_and_a_withheld_one_with_it() -> None:
    result = _fit("G3", 140, "absolute")
    parameter = next(p for p in result.outcome.parameters if p.name == SHOULDER_CENTER)
    fixed = ParameterSigma(name=SHOULDER_CENTER, sigma=NoSigma(reason="fixed"))
    assert stored_parameter(parameter, fixed, "eV") == ParameterValue(
        name=SHOULDER_CENTER, value=parameter.value, unit="eV"
    )
    withheld = stored_parameter(parameter, result.sigmas.of(SHOULDER_CENTER), "eV")
    assert (withheld.sigma, withheld.sigma_withheld) == (None, "rank_deficient")
    marked = stored_parameter(parameter, result.sigmas.of(MAIN_CENTER), "eV")
    assert marked.sigma_method == "engine_covariance"
    assert marked.conditional_on == (SHOULDER_AMPLITUDE,)


def test_the_text_shows_the_unit_the_reason_and_the_mark() -> None:
    marked = ParameterSigma(name="p1", sigma=_SHOWN, conditional_on=("p2", "p3"))
    assert parameter_text(3.5, marked, "1") == "3.50 ± 0.50 (conditional on p2, p3)"
    assert parameter_text(3.5, marked, "") == "3.50 ± 0.50 (conditional on p2, p3)"
    withheld = ParameterSigma(name="p1", sigma=NoSigma(reason="rank_deficient"))
    assert parameter_text(3.5, withheld, "eV") == "3.5 eV (σ not available: rank_deficient)"


def test_the_report_sheet_carries_the_reason_and_the_mark_of_the_policy() -> None:
    result = _fit("G3", 140, "absolute")
    text = parameters_csv(build_report(result, title="sheet"))
    rows = {row["name"]: row for row in csv.DictReader(io.StringIO(text, newline=""))}
    assert rows[MAIN_CENTER]["conditional_on"] == SHOULDER_AMPLITUDE
    assert rows[MAIN_CENTER]["sigma_withheld"] == ""
    assert rows[SHOULDER_CENTER]["sigma_withheld"] == "rank_deficient"
    assert rows[SHOULDER_CENTER]["conditional_on"] == ""


def test_the_batch_csv_round_trips_the_reason_and_the_mark() -> None:
    request = _case("G3", 140, "absolute")
    table = run_batch((BatchItem(label="g3", data=request.data),), request.model)
    rows = table.parameter_rows()
    by_name = {row.name: row for row in rows}
    assert by_name[MAIN_CENTER].conditional_on == (SHOULDER_AMPLITUDE,)
    assert by_name[SHOULDER_CENTER].sigma_withheld == "rank_deficient"
    assert read_results_csv(results_csv(table)) == rows


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"sigma": NoSigma(reason="at_bound"), "conditional_on": ("p2",)}, "conditional on"),
        ({"sigma": _SHOWN, "conditional_on": ("p3", "p2")}, "sort them"),
        ({"sigma": _SHOWN, "conditional_on": ("p2", "p2")}, "sort them"),
        ({"sigma": _SHOWN, "conditional_on": ("p1",)}, "itself"),
    ],
    ids=["mark-on-no-sigma", "unsorted", "repeated", "self"],
)
def test_a_policy_entry_refuses_a_mark_that_contradicts_it(
    fields: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        ParameterSigma.model_validate({"name": "p1", **fields})


def test_the_policy_refuses_an_unsorted_held_set_a_repeat_and_a_wrong_mark() -> None:
    one = ParameterSigma(name="p1", sigma=_SHOWN, conditional_on=("p2",))
    two = ParameterSigma(name="p2", sigma=NoSigma(reason="at_bound"))
    assert ParameterSigmas(factor=1.0, held=("p2",), parameters=(one, two)).of("p2") == two
    with pytest.raises(KeyError):
        ParameterSigmas(factor=1.0, held=("p2",), parameters=(one, two)).of("p3")
    with pytest.raises(ValidationError, match="sort them"):
        ParameterSigmas(factor=1.0, held=("p2", "p1"), parameters=(one, two))
    with pytest.raises(ValidationError, match="more than once"):
        ParameterSigmas(factor=1.0, held=("p2",), parameters=(one, one))
    with pytest.raises(ValidationError, match="must be conditional on"):
        ParameterSigmas(factor=1.0, held=("p2", "p3"), parameters=(one, two))
    with pytest.raises(ValidationError):
        ParameterSigmas(factor=0.0, parameters=(two,))
    t0 = Sigma(value=0.5, method="t0_covariance_scaled")
    unmarked = ParameterSigma(name="p1", sigma=t0)
    assert ParameterSigmas(factor=None, held=("p2",), parameters=(unmarked, two)).of("p1") == (
        unmarked
    )
    outside = ParameterSigma(name="p1", sigma=t0, conditional_on=("p3",))
    with pytest.raises(ValidationError, match="outside"):
        ParameterSigmas(factor=None, held=("p2",), parameters=(outside, two))


def test_a_result_refuses_a_policy_of_other_parameters_or_order() -> None:
    result = _fit("G3", 140, "absolute")
    swapped = result.sigmas.model_copy(
        update={"parameters": tuple(reversed(result.sigmas.parameters))}
    )
    with pytest.raises(ValidationError, match="in its order"):
        FitResult.model_validate(result.model_copy(update={"sigmas": swapped}))
    assert FitResult.model_validate({**dict(result), "sigmas": swapped}) == result


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"sigma": 0.5, "sigma_withheld": "rank_deficient"}, "a reason it has none"),
        ({"conditional_on": ("p2",)}, "conditional on nothing"),
        ({"sigma": 0.5, "conditional_on": ("p3", "p2")}, "sort them"),
        ({"sigma": 0.5, "conditional_on": ("p1",)}, "itself"),
    ],
    ids=["reason-with-sigma", "mark-without-sigma", "unsorted", "self"],
)
def test_a_stored_parameter_refuses_a_reason_or_mark_that_contradicts_its_sigma(
    fields: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        ParameterValue.model_validate({"name": "p1", "value": 1.0, "unit": "1", **fields})


def test_the_report_and_batch_rows_refuse_a_mark_or_reason_beside_the_wrong_sigma() -> None:
    report = {"name": "p1", "value": 1.0, "vary": True, "unit": "1", "text": "1"}
    with pytest.raises(ValidationError, match="conditional on nothing"):
        ReportRow.model_validate({**report, "conditional_on": ("p2",)})
    with pytest.raises(ValidationError, match="a sigma and a reason it has none"):
        ReportRow.model_validate({**report, "sigma": 0.5, "sigma_withheld": "zero_sigma"})
    withheld = ReportRow.model_validate({**report, "sigma_withheld": "zero_sigma"})
    assert withheld.model_dump_json().count("sigma_withheld") == 1
    assert ReportRow.model_validate(report).model_dump_json().count("sigma_withheld") == 0
    with pytest.raises(ValidationError, match="sort them"):
        ReportRow.model_validate({**report, "sigma": 0.5, "conditional_on": ("p3", "p2")})
    batch = {
        "index": 0,
        "label": "s0",
        "run_id": "A" * 26,
        "status": "ok",
        "name": "p1",
        "value": 1.0,
        "vary": True,
    }
    shown = {"sigma": 0.5, "sigma_method": "engine_covariance"}
    with pytest.raises(ValidationError, match="no reason to withhold"):
        ParameterRow.model_validate({**batch, **shown, "sigma_withheld": "rank_deficient"})
    with pytest.raises(ValidationError, match="conditional on nothing"):
        ParameterRow.model_validate({**batch, "conditional_on": ("p2",)})
    marked = ParameterRow.model_validate({**batch, **shown, "conditional_on": ("p2",)})
    assert marked.model_dump_json().count("sigma_withheld") == 0
    assert ParameterRow.model_validate({**batch}).model_dump_json().count("conditional_on") == 0


_REASONS: tuple[NoSigmaReason, ...] = ("rank_deficient", "not_estimated", "no_covariance")


@settings(max_examples=60, deadline=None)
@given(
    withheld=st.dictionaries(st.sampled_from(BESIDE_SHOULDER), st.sampled_from(_REASONS)),
    held=st.sets(st.sampled_from(BESIDE_SHOULDER)),
)
def test_the_policy_withholds_the_engines_reasons_first_and_marks_only_shown_sigmas(
    withheld: dict[str, NoSigmaReason], held: set[str]
) -> None:
    """The engine's reasons win, and a shown engine sigma names every held parameter but its own.

    The engine keeps its hold on the shoulder amplitude and adds ``held``; T0's diagnostics are
    a copy holding the same set, so the held sets agree and the engine's sigma is shown
    (it is shown only then).
    """
    result = _fit("G3", 140, "absolute")
    base = result.outcome
    diagnostics = result.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    shoulder = tuple(b for b in base.at_bound if b.name == SHOULDER_AMPLITUDE)
    assert shoulder
    bounds = (*shoulder, *(ActiveBound(name=n, side="lower") for n in held))
    uncertainty = result.uncertainty.model_copy(
        update={
            "diagnostics": diagnostics.model_copy(
                update={"at_bound": tuple(sorted(b.name for b in bounds))}
            )
        }
    )
    parameters = tuple(
        p.model_copy(update={"engine_sigma": None}) if p.name in withheld else p
        for p in base.parameters
    )
    reasons = tuple(
        MissingSigma(name=p.name, reason=withheld[p.name])
        for p in base.parameters
        if p.name in withheld
    )
    outcome = base.model_copy(
        update={
            "parameters": parameters,
            "missing_sigma": (*base.missing_sigma, *reasons),
            "at_bound": tuple(sorted(bounds, key=lambda b: b.name)),
        }
    )
    policy = parameter_sigmas(EngineOutcome.model_validate(outcome), uncertainty)
    marks = tuple(sorted(held | {SHOULDER_AMPLITUDE}))
    assert policy.held == marks
    for name, reason in withheld.items():
        assert policy.of(name).sigma == NoSigma(reason=reason)
    for parameter in outcome.parameters:
        entry = policy.of(parameter.name)
        if isinstance(entry.sigma, Sigma):
            assert parameter.engine_sigma is not None
            assert entry.sigma.value == parameter.engine_sigma
            assert entry.conditional_on == tuple(m for m in marks if m != parameter.name)
        else:
            assert entry.conditional_on == ()


def test_a_dependency_t0_holds_withholds_the_derived_quantity_though_its_row_shows_a_sigma() -> (
    None
):
    """A derived value gets no sigma when T0 itself gives a dependency of it none."""
    result = _fit("G3", 140, "absolute")
    held = tuple(
        p.model_copy(update={"sigma": NoSigma(reason="at_bound"), "conditional_on": ()})
        if p.name == MAIN_WIDTH
        else p
        for p in result.uncertainty.parameters
    )
    uncertainty = result.uncertainty.model_copy(update={"parameters": held})
    assert isinstance(result.sigmas.of(MAIN_WIDTH).sigma, Sigma)
    data = result.request.data
    derived = {
        d.name: d
        for d in derived_quantities(
            result.request.model,
            result.outcome,
            uncertainty,
            sigmas=result.sigmas,
            axis_unit=data.axis_unit,
            value_unit=data.value_unit,
        )
    }
    assert derived["main.fwhm"].sigma == NoSigma(reason="at_bound")
    assert derived["main.area"].sigma == NoSigma(reason="at_bound")
    assert isinstance(derived["main.height"].sigma, Sigma)


def test_the_notebook_header_counts_the_shown_sigmas() -> None:
    result = _fit("D1", 431, "absolute")
    shown = sum(isinstance(e.sigma, Sigma) for e in result.sigmas.parameters)
    total = len(result.outcome.parameters)
    rows = {row.label: row.text for row in fit_view(result).rows}
    assert shown == total - 1
    assert rows["parameters"] == f"{total}, \u03c3 by engine_covariance for {shown}"
    none = result.sigmas.model_copy(
        update={
            "held": (),
            "parameters": tuple(
                ParameterSigma(name=e.name, sigma=NoSigma(reason="not_estimated"))
                for e in result.sigmas.parameters
            ),
        }
    )
    bare = {
        row.label: row.text for row in fit_view(result.model_copy(update={"sigmas": none})).rows
    }
    assert bare["parameters"] == f"{total}, no \u03c3"


def test_without_t0_diagnostics_only_the_engines_held_set_marks() -> None:
    result = _fit("D1", 431, "absolute")
    profile = ProfileDiagnostics(
        scaling="absolute",
        quantile="normal",
        dof=1,
        max_threshold=9.0,
        traces=(),
        n_refits=0,
        n_failed_refits=0,
    )
    uncertainty = result.uncertainty.model_copy(update={"diagnostics": profile})
    policy = parameter_sigmas(result.outcome, uncertainty)
    assert policy.held == (B_WIDTH,)
    assert policy.factor is None
    g3 = _fit("G3", 140, "absolute")
    t0_only = parameter_sigmas(
        _engine_not_holding(g3), g3.uncertainty.model_copy(update={"diagnostics": profile})
    )
    assert t0_only.held == ()
