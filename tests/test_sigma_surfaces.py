"""Every door shows a parameter's sigma, its withheld reason and its mark alike.

Five surfaces show a fit's parameter sigmas to a reader: the report rows, the batch rows, the
stored `ModelledResult`, the JSON the MCP door returns and the notebook view. For every varied
parameter each shows the same number, or withholds it for the same reason, and carries the
same ``conditional_on`` mark (the sixth surface, the derived-quantity gate, is checked in
`tests/test_sigma_policy.py`). The tests read only what each surface shows, so they run
against any version of the code.

The cases are coverage-gate replicates where two surfaces could easily disagree: D1 replicate 16 (a
runaway endpoint that T0 calls rank deficient and core gives no error; `UnprovenErrors` stands for
an engine that gives a huge one and names none), 45 (core names both amplitudes unidentified), 63
(T0 rank deficient on a clean peak's partners), 107, 176 (the engine holds ``b.sigma`` at its bound)
and the G3 model fitted to replicate 8 drawn without its shoulder (the shoulder amplitude held at
zero, its shape unidentified), each weighted (absolute scaling) and unweighted (scaled).
"""

import functools
import json
import math
import re
from collections.abc import Callable

import pytest
from pydantic import BaseModel, Field, ValidationError
from tests.engine_errors import UnprovenErrors, stopped_early

from spectrafit.assess import LiteratureComparison, PublishedValue, compare_with_literature
from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum, modelled_result
from spectrafit.fitting._shard import _verdict
from spectrafit.fitting.batch import BatchRow, ResultsTable, _parameter_rows_of
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.joint_step import Joint
from spectrafit.fitting.map_fit import MapFitReport
from spectrafit.fitting.sigma_policy import parameter_sigmas
from spectrafit.fitting.types import EngineOutcome, JointFitResult
from spectrafit.model.components import FitModel, GaussianPeak, ParamRef, get, qualified
from spectrafit.model.templates.library import ValueSource
from spectrafit.model.templates.ti_2p import TI_2P_OXIDE
from spectrafit.notebook._render import fit_view
from spectrafit.project.identities import new_run_id
from spectrafit.project.tiers import OperationRef
from spectrafit.project.uncertainty import Sigma, T0Diagnostics
from spectrafit.report.build import build_report
from spectrafit.report.model import Report
from spectrafit.steps import Step
from spectrafit.synthetic import generate
from spectrafit.synthetic.gate_cases import CaseName, Scaling, case_request, case_spec

type Shown = tuple[float | None, str | None, tuple[str, ...]]
"""What a surface shows for one parameter: the number, the reason it withholds one, the marks."""

_ABSENT_SHOULDER_REPLICATE = 8
"""The G3 replicate whose shoulder-free draw ends with the shoulder amplitude on its bound 0."""
_SCALINGS: tuple[Scaling, ...] = ("absolute", "scaled")
_REASON = re.compile(r"not available: (\w+)")
_PARENT = "sha256:" + "1" * 64
_OPERATION = OperationRef(name="fit", digest="sha256:" + "0" * 64)


@functools.cache
def _fit(case: CaseName, replicate: int, scaling: Scaling) -> FitResult:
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
def _absent_shoulder(scaling: Scaling) -> FitResult:
    """Fit the G3 model, shoulder included, to a G3 replicate drawn without its shoulder.

    The data are the replicate's seeded draw with the shoulder amplitude set to 0 in the
    truth; the start, bounds and settings are the replicate's own. The fit holds
    ``shoulder.amplitude`` at its bound 0, which leaves ``shoulder.center`` and
    ``shoulder.sigma`` unidentified (``rank_deficient``) and marks the sigmas of ``bg.c`` and
    ``main.*`` conditional on the held amplitude. Without sigma the engine's and T0's scales
    differ slightly, so the policy's factor is neither 1 nor None.

    Args:
        scaling (Scaling): ``absolute`` (with the true sigma) or ``scaled`` (without).

    Returns:
        FitResult: The fit.
    """
    spec = case_spec("G3", _ABSENT_SHOULDER_REPLICATE)
    shoulder = get(spec.model, "shoulder", GaussianPeak)
    absent = shoulder.model_copy(
        update={"amplitude": shoulder.amplitude.model_copy(update={"value": 0.0})}
    )
    truth = FitModel(
        components=tuple(absent if c.id == "shoulder" else c for c in spec.model.components),
        ties=spec.model.ties,
    )
    signal = generate(spec.model_copy(update={"model": truth}))
    request = case_request("G3", _ABSENT_SHOULDER_REPLICATE, scaling)
    data = FitData(
        x=signal.axis,
        y=signal.values,
        sigma=signal.sigma if scaling == "absolute" else None,
        axis_unit="1",
        value_unit="1",
    )
    return fit_spectrum(FitRequest(model=request.model, data=data, settings=request.settings))


def _unproven(scaling: Scaling) -> FitResult:
    """Fit D1 replicate 16 with an engine that states an error at its runaway end point.

    Args:
        scaling (Scaling): ``absolute`` (with the true sigma) or ``scaled`` (without).

    Returns:
        FitResult: The fit.
    """
    return fit_spectrum(stopped_early(16, scaling), engine=UnprovenErrors(6e8))


def _stopped_early(replicate: int, scaling: Scaling) -> FitResult:
    """Fit a D1 replicate where it ends above a minimum (`stopped_early`).

    Args:
        replicate (int): The replicate.
        scaling (Scaling): ``absolute`` (with the true sigma) or ``scaled`` (without).

    Returns:
        FitResult: The fit.
    """
    return fit_spectrum(stopped_early(replicate, scaling))


_CASES: dict[str, Callable[[Scaling], FitResult]] = {
    "D1-16-unproven-errors": _unproven,
    "D1-16": functools.partial(_stopped_early, 16),
    "D1-45": functools.partial(_stopped_early, 45),
    "D1-63": functools.partial(_fit, "D1", 63),
    "D1-107": functools.partial(_fit, "D1", 107),
    "D1-176": functools.partial(_fit, "D1", 176),
    "G3-8-without-shoulder": _absent_shoulder,
}
"""The fits every surface must show alike, by test id."""


@pytest.mark.parametrize("scaling", _SCALINGS)
def test_the_shoulder_free_draw_holds_the_shoulder_amplitude_at_zero(scaling: Scaling) -> None:
    """The premise of the absent-shoulder tests: the engine holds the amplitude, nothing else."""
    result = _absent_shoulder(scaling)
    amplitude = _q(result, "shoulder", "amplitude")
    assert [b.name for b in result.outcome.at_bound] == [amplitude]
    assert result.sigmas.of(amplitude).sigma_withheld == "at_bound"
    assert result.sigmas.of(_q(result, "shoulder", "center")).sigma_withheld == "rank_deficient"


def _varied(result: FitResult) -> tuple[str, ...]:
    """Return the names of the parameters a fit varied, model order.

    Args:
        result (FitResult): The fit.

    Returns:
        tuple[str, ...]: The names.
    """
    return tuple(p.name for p in result.outcome.parameters if p.vary)


def _report(result: FitResult) -> dict[str, Shown]:
    """Read what the report rows show.

    Args:
        result (FitResult): The fit.

    Returns:
        dict[str, Shown]: By parameter name; the reason is read from the row's text.
    """
    shown: dict[str, Shown] = {}
    for row in build_report(result, title="policy").parameters:
        found = _REASON.search(row.text)
        reason = found.group(1) if found and row.sigma is None else None
        marks = tuple(row.model_dump().get("conditional_on", ()))
        shown[row.name] = (row.sigma, reason, marks)
    return shown


def _batch(result: FitResult) -> dict[str, Shown]:
    """Read what the batch parameter rows of a table row with this result show.

    Args:
        result (FitResult): The fit.

    Returns:
        dict[str, Shown]: By parameter name.
    """
    status, reason = _verdict(result)
    row = BatchRow(
        index=0,
        label="s0",
        run_id=new_run_id(),
        status=status,
        reason=reason,
        result=result,
        tau=result.stationarity.tau,
    )
    shown: dict[str, Shown] = {}
    for parameter in _parameter_rows_of(row):
        dumped = parameter.model_dump()
        assert parameter.name is not None
        marks = tuple(dumped.get("conditional_on", ()))
        shown[parameter.name] = (parameter.sigma, dumped.get("sigma_withheld"), marks)
    return shown


def _stored(result: FitResult) -> dict[str, Shown]:
    """Read what the stored `ModelledResult` of the fit carries.

    Args:
        result (FitResult): The fit.

    Returns:
        dict[str, Shown]: By parameter name.
    """
    stored = modelled_result(
        result, parents=(_PARENT,), operation=_OPERATION, parent_conditions=((),)
    )
    shown: dict[str, Shown] = {}
    for parameter in stored.parameters:
        dumped = parameter.model_dump()
        marks = tuple(dumped.get("conditional_on", ()))
        shown[parameter.name] = (parameter.sigma, dumped.get("sigma_withheld"), marks)
    return shown


def _mcp_json(result: FitResult) -> dict[str, Shown]:
    """Read the parameter sigmas from the JSON the MCP door returns for the fit.

    Args:
        result (FitResult): The fit.

    Returns:
        dict[str, Shown]: By parameter name, from the ``sigmas`` block of the JSON.
    """
    data = json.loads(result.model_dump_json())
    shown: dict[str, Shown] = {}
    for entry in data.get("sigmas", {}).get("parameters", []):
        sigma = entry["sigma"]
        number = sigma.get("value")
        reason = sigma.get("reason")
        shown[entry["name"]] = (number, reason, tuple(entry.get("conditional_on", ())))
    return shown


def _notebook_texts(result: FitResult) -> dict[str, str]:
    """Read the text the notebook view of the fit shows for each parameter.

    Args:
        result (FitResult): The fit.

    Returns:
        dict[str, str]: By parameter name.
    """
    names = {p.name for p in result.outcome.parameters}
    return {row.label: row.text for row in fit_view(result).rows if row.label in names}


@pytest.mark.parametrize("scaling", _SCALINGS)
@pytest.mark.parametrize("case", list(_CASES))
def test_every_surface_shows_the_same_sigma_reason_and_mark(case: str, scaling: Scaling) -> None:
    result = _CASES[case](scaling)
    report, batch, stored, mcp = (
        _report(result),
        _batch(result),
        _stored(result),
        _mcp_json(result),
    )
    report_texts = {
        r.name: r.text if r.robust_text is None else f"{r.text}; robust (HC0): {r.robust_text}"
        for r in build_report(result, title="policy").parameters
    }
    notebook = _notebook_texts(result)
    for name in _varied(result):
        assert batch[name] == report[name], ("batch", name)
        assert stored[name] == report[name], ("stored", name)
        assert mcp.get(name) == report[name], ("mcp json", name)
        text, column, depends = notebook[name].partition("; dependency: ")
        assert text == report_texts[name], ("notebook", name)
        assert column, ("notebook", name)
        reason = report[name][1]
        if reason is None and result.outcome.covariance is None:
            reason = "no_covariance"  # an error alone, as the engine of the first case states it
        if reason is None:
            assert 0.0 <= float(depends) < 1.0, name
        else:
            assert depends == f"not available ({reason})", name


def _stderr(result: FitResult, name: str) -> float | None:
    """Return the engine's standard error of one parameter.

    Args:
        result (FitResult): The fit.
        name (str): The parameter name.

    Returns:
        float | None: The engine's number, None where it gives none.
    """
    return next(p.engine_sigma for p in result.outcome.parameters if p.name == name)


def _q(result: FitResult, component_id: str, parameter: str) -> str:
    """Return the qualified name of one parameter of the fitted model, built by `qualified`.

    Args:
        result (FitResult): The fit.
        component_id (str): The component id.
        parameter (str): The parameter of that component.

    Returns:
        str: The qualified name.
    """
    (component,) = (c for c in result.request.model.components if c.id == component_id)
    return qualified(component, parameter)


@pytest.mark.parametrize("scaling", _SCALINGS)
def test_an_engine_error_t0_calls_rank_deficient_reaches_no_surface(scaling: Scaling) -> None:
    result = _unproven(scaling)
    withheld: Shown = (None, "rank_deficient", ())
    for component_id, parameter in (("a", "amplitude"), ("a", "center"), ("b", "amplitude")):
        name = _q(result, component_id, parameter)
        stderr = _stderr(result, name)
        assert stderr is not None
        assert stderr > 100.0
        assert result.outcome.sigma_reason(name) is None
        assert _report(result)[name] == withheld
        assert _batch(result)[name] == withheld
        assert _stored(result)[name] == withheld
        assert _mcp_json(result).get(name) == withheld
        assert "rank_deficient" in _notebook_texts(result)[name]


@pytest.mark.parametrize("scaling", _SCALINGS)
def test_a_parameter_only_the_engine_holds_shows_t0s_labelled_sigma_everywhere(
    scaling: Scaling,
) -> None:
    """The engine holds the width, T0 does not, so no door shows the engine's sigma.

    The held sets differ, so the scales cannot be matched (`noise_factor` None): every surface
    shows T0's own sigma of the amplitude, labelled with T0's method (``t0_covariance_scaled``
    or ``t0_covariance_absolute``) and conditional only on T0's held set, here empty, so the
    engine's held width marks it nowhere.
    """
    result = _fit("D1", 176, scaling)
    width, amplitude = _q(result, "b", "sigma"), _q(result, "b", "amplitude")
    assert [b.name for b in result.outcome.at_bound] == [width]
    diagnostics = result.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    assert diagnostics.at_bound == ()
    stderr = _stderr(result, amplitude)
    assert stderr is not None
    own = next(p.sigma for p in result.uncertainty.parameters if p.name == amplitude)
    assert isinstance(own, Sigma)
    assert own.method == f"t0_covariance_{scaling}"
    assert own.value != stderr
    assert result.sigmas.of(amplitude).sigma == own
    shown: Shown = (own.value, None, ())
    assert _report(result)[amplitude] == shown
    assert _batch(result)[amplitude] == shown
    assert _stored(result)[amplitude] == shown
    assert _mcp_json(result).get(amplitude) == shown
    assert _method(result)[amplitude] == (own.method,) * 4
    assert "conditional on" not in _notebook_texts(result)[amplitude]
    assert _report(result)[width] == (None, "at_bound", ())


def test_a_sigma_beside_an_absent_shoulder_is_marked_everywhere() -> None:
    result = _absent_shoulder("absolute")
    shoulder = _q(result, "shoulder", "amplitude")
    beside = (
        _q(result, "bg", "c"),
        *(_q(result, "main", p) for p in ("amplitude", "center", "sigma")),
    )
    for name in beside:
        marked: Shown = (_stderr(result, name), None, (shoulder,))
        assert _report(result)[name] == marked
        assert _batch(result)[name] == marked
        assert _stored(result)[name] == marked
        assert _mcp_json(result).get(name) == marked
        assert f"(conditional on {shoulder})" in _notebook_texts(result)[name]


def _method(result: FitResult) -> dict[str, tuple[str | None, ...]]:
    """Read the sigma method each structured surface names, per parameter.

    Args:
        result (FitResult): The fit.

    Returns:
        dict[str, tuple[str | None, ...]]: By parameter name: the method of the report row, the
            batch row, the stored parameter and the MCP JSON, in that order.
    """
    report = {row.name: row.sigma_method for row in build_report(result, title="m").parameters}
    status, reason = _verdict(result)
    row = BatchRow(
        index=0,
        label="s0",
        run_id=new_run_id(),
        status=status,
        reason=reason,
        result=result,
        tau=result.stationarity.tau,
    )
    batch = {p.name: p.sigma_method for p in _parameter_rows_of(row)}
    stored = {
        p.name: p.sigma_method
        for p in modelled_result(
            result, parents=(_PARENT,), operation=_OPERATION, parent_conditions=((),)
        ).parameters
    }
    data = json.loads(result.model_dump_json())
    mcp = {e["name"]: e["sigma"].get("method") for e in data["sigmas"]["parameters"]}
    return {name: (report[name], batch[name], stored[name], mcp[name]) for name in report}


def _withheld_fields(result: FitResult) -> dict[str, tuple[str | None, ...]]:
    """Read the withheld reason each structured surface stores in a field, per parameter.

    Args:
        result (FitResult): The fit.

    Returns:
        dict[str, tuple[str | None, ...]]: By parameter name: the report row's, the batch
            row's and the stored parameter's reason field.
    """
    report = {
        row.name: row.model_dump().get("sigma_withheld")
        for row in build_report(result, title="w").parameters
    }
    batch = _batch(result)
    stored = _stored(result)
    return {name: (report[name], batch[name][1], stored[name][1]) for name in report}


def _refit(result: FitResult, outcome: EngineOutcome) -> FitResult:
    """Return a validated fit result with another engine outcome and its sigma policy.

    Args:
        result (FitResult): The fit.
        outcome (EngineOutcome): The outcome to put in its place.

    Returns:
        FitResult: The result, validated, with the policy decided from the new outcome.
    """
    update = {"outcome": outcome, "sigmas": parameter_sigmas(outcome, result.uncertainty)}
    return FitResult.model_validate(result.model_copy(update=update))


def _zero_error_fit(stderr: float) -> tuple[FitResult, str]:
    """Return the absolute absent-shoulder fit with one shown engine error replaced.

    Args:
        stderr (float): The engine's new standard error of the main peak's centre.

    Returns:
        tuple[FitResult, str]: The fit, and the name of the changed parameter.
    """
    result = _absent_shoulder("absolute")
    name = _q(result, "main", "center")
    cells = tuple(
        p.model_copy(update={"engine_sigma": stderr}) if p.name == name else p
        for p in result.outcome.parameters
    )
    return _refit(result, result.outcome.model_copy(update={"parameters": cells})), name


@pytest.mark.parametrize("stderr", [0.0, 1e-300], ids=str)
def test_a_zero_error_is_withheld_as_zero_sigma_on_every_surface(stderr: float) -> None:
    result, name = _zero_error_fit(stderr)
    withheld: Shown = (None, "zero_sigma", ())
    assert _report(result)[name] == withheld
    assert _batch(result)[name] == withheld
    assert _stored(result)[name] == withheld
    assert _mcp_json(result).get(name) == withheld
    assert _withheld_fields(result)[name] == ("zero_sigma",) * 3
    assert _method(result)[name] == (None,) * 4
    assert "zero_sigma" in _notebook_texts(result)[name]


def _unmatched_fit() -> FitResult:
    """Return the scaled absent-shoulder fit whose engine degrees of freedom are unknown.

    Returns:
        FitResult: The fit, whose engine and T0 scales cannot be matched (factor None).
    """
    result = _absent_shoulder("scaled")
    return _refit(result, result.outcome.model_copy(update={"covariance_dof": None}))


def test_an_unmatched_scale_shows_t0s_sigma_and_method_on_every_surface() -> None:
    result = _unmatched_fit()
    assert result.sigmas.factor is None
    t0 = {p.name: p.sigma for p in result.uncertainty.parameters}
    shoulder = _q(result, "shoulder", "amplitude")
    for name in (_q(result, "main", p) for p in ("amplitude", "center", "sigma")):
        sigma = t0[name]
        assert isinstance(sigma, Sigma)
        shown: Shown = (sigma.value, None, (shoulder,))
        assert _report(result)[name] == shown
        assert _batch(result)[name] == shown
        assert _stored(result)[name] == shown
        assert _mcp_json(result).get(name) == shown
        assert _method(result)[name] == ("t0_covariance_scaled",) * 4
    rank_deficient = _q(result, "shoulder", "center")
    assert _stored(result)[rank_deficient] == (None, "rank_deficient", ())
    assert _batch(result)[rank_deficient] == (None, "rank_deficient", ())
    assert _mcp_json(result).get(rank_deficient) == (None, "rank_deficient", ())
    assert _report(result)[rank_deficient] == (None, "rank_deficient", ())


@pytest.mark.parametrize("result_of", [_unmatched_fit, lambda: _zero_error_fit(0.0)[0]])
def test_every_surface_agrees_on_an_unmatched_scale_and_a_zero_error(
    result_of: Callable[[], FitResult],
) -> None:
    result = result_of()
    report, batch, stored, mcp = (
        _report(result),
        _batch(result),
        _stored(result),
        _mcp_json(result),
    )
    for name in _varied(result):
        assert batch[name] == report[name], ("batch", name)
        assert stored[name] == report[name], ("stored", name)
        assert mcp.get(name) == report[name], ("mcp json", name)
        methods = _method(result)[name]
        assert len(set(methods)) == 1, ("method", name, methods)


def _published(result: FitResult, component_id: str, parameter: str) -> PublishedValue:
    """Return a published value with a published sigma for one parameter of a fit's model.

    Args:
        result (FitResult): The fit.
        component_id (str): The component id.
        parameter (str): The parameter of that component.

    Returns:
        PublishedValue: Value 1.0 with sigma 0.1, from a test source.
    """
    (component,) = (c for c in result.request.model.components if c.id == component_id)
    ref = ParamRef(kind=component.kind, id=component_id, param=parameter)
    return PublishedValue(
        parameter=ref, value=1.0, sigma=0.1, source=ValueSource(citation="test value")
    )


@pytest.mark.parametrize("scaling", _SCALINGS)
def test_the_literature_comparison_withholds_an_error_t0_calls_rank_deficient(
    scaling: Scaling,
) -> None:
    result = _unproven(scaling)
    name = _q(result, "a", "amplitude")
    stderr = _stderr(result, name)
    assert stderr is not None
    assert stderr > 100.0
    (row,) = compare_with_literature(
        result, (_published(result, "a", "amplitude"),), template=TI_2P_OXIDE
    ).rows
    assert (row.ours_sigma, row.combined_sigma, row.z) == (None, None, None)
    assert row.z_withheld == "own_sigma_withheld"
    assert (row.ours_sigma_withheld, row.ours_method, row.conditional_on) == (
        "rank_deficient",
        None,
        (),
    )


def test_the_literature_comparison_shows_a_conditional_sigma_but_judges_no_z() -> None:
    result = _absent_shoulder("scaled")
    factor = result.sigmas.factor
    assert factor is not None
    assert factor != 1.0
    name = _q(result, "main", "center")
    decided = result.sigmas.of(name)
    assert decided.shown is not None
    (row,) = compare_with_literature(
        result, (_published(result, "main", "center"),), template=TI_2P_OXIDE
    ).rows
    assert row.ours_sigma == decided.shown
    assert row.ours_sigma != _stderr(result, name)
    assert (row.ours_sigma_withheld, row.ours_method) == (None, "engine_covariance")
    assert row.conditional_on == (_q(result, "shoulder", "amplitude"),)
    assert (row.combined_sigma, row.z, row.z_withheld) == (None, None, "conditional")


def test_the_literature_comparison_combines_an_unconditional_sigma() -> None:
    result = _fit("D1", 0, "scaled")
    assert result.sigmas.held == ()
    name = _q(result, "a", "center")
    shown = result.sigmas.of(name).shown
    assert shown is not None
    (row,) = compare_with_literature(
        result, (_published(result, "a", "center"),), template=TI_2P_OXIDE
    ).rows
    assert row.ours_sigma == shown
    assert row.combined_sigma == math.hypot(shown, 0.1)
    assert row.z == row.difference / math.hypot(shown, 0.1)
    assert (row.conditional_on, row.z_withheld) == ((), None)
    unpublished = _published(result, "a", "center").model_copy(update={"sigma": None})
    (bare,) = compare_with_literature(result, (unpublished,), template=TI_2P_OXIDE).rows
    assert (bare.combined_sigma, bare.z, bare.z_withheld) == (None, None, "no_published_sigma")


def test_a_parameter_only_t0_holds_shows_no_engine_sigma_and_judges_no_z() -> None:
    """T0 holds the shoulder amplitude, the engine does not, so its sigma is withheld.

    With held sets that differ the scales cannot be matched and the policy gives T0's own entry for
    the shoulder, T0's reason ``at_bound``; the literature row has no own sigma, no method, is not
    marked ``held_by_t0`` (it shows no sigma) and gives no z (``own_sigma_withheld``).
    """
    result = _absent_shoulder("absolute")
    shoulder = _q(result, "shoulder", "amplitude")
    outcome = result.outcome
    cells = tuple(
        p.model_copy(update={"engine_sigma": 0.5}) if p.name == shoulder else p
        for p in outcome.parameters
    )
    freed = outcome.model_copy(
        update={
            "at_bound": (),
            "parameters": cells,
            "missing_sigma": tuple(m for m in outcome.missing_sigma if m.name != shoulder),
            "warnings": tuple(w for w in outcome.warnings if w.kind != "parameter_at_bound"),
        }
    )
    fields = {name: getattr(result, name) for name in FitResult.model_fields}
    warnings = tuple(w for w in result.warnings if w.kind != "parameter_at_bound")
    held = FitResult.model_validate(fields | {"outcome": freed, "warnings": warnings})
    diagnostics = held.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    assert tuple(diagnostics.at_bound) == (shoulder,)
    assert held.outcome.at_bound == ()
    decided = held.sigmas.of(shoulder)
    assert (decided.shown, decided.sigma_withheld) == (None, "at_bound")
    assert decided.conditional_on == ()
    (row,) = compare_with_literature(
        held, (_published(held, "shoulder", "amplitude"),), template=TI_2P_OXIDE
    ).rows
    assert (row.ours_sigma, row.ours_method, row.ours_sigma_withheld) == (None, None, "at_bound")
    assert row.held_by_t0 is False
    assert (row.combined_sigma, row.z, row.z_withheld) == (None, None, "own_sigma_withheld")


@pytest.mark.parametrize(
    "model",
    [FitResult, JointFitResult, ResultsTable, MapFitReport, Report, LiteratureComparison],
    ids=lambda model: model.__name__,
)
def test_no_result_calls_a_standard_error_by_another_word(model: type[BaseModel]) -> None:
    """The JSON of a result says ``sigma`` and ``sigma_withheld``, as the tables do.

    A schema lists every key of a model and of all it holds, so none can be missed. The keys of the
    engine end in `spectrafit.fitting._core`.
    """
    schema = model.model_json_schema(mode="serialization")
    keys = {
        name
        for found in (schema, *schema.get("$defs", {}).values())
        for name in found.get("properties", {})
    }
    assert any(name.endswith("sigma") for name in keys)
    assert not {name for name in keys if "stderr" in name or name == "withheld"}


class _Field(BaseModel):
    """What a schema says of one field.

    Attributes:
        description (str | None): Its text.
    """

    description: str | None = None


class _Definition(BaseModel):
    """One model of a schema.

    Attributes:
        properties (dict[str, _Field]): Its fields by name; empty for an enum.
    """

    properties: dict[str, _Field] = {}


class _Schema(BaseModel):
    """The models of a JSON schema.

    Attributes:
        definitions (dict[str, _Definition]): The models by name.
    """

    definitions: dict[str, _Definition] = Field(alias="$defs")


@pytest.mark.parametrize("result", [FitResult, JointFitResult])
def test_the_raw_error_of_the_engine_has_a_name_of_its_own(result: type[BaseModel]) -> None:
    """``sigma`` is the error to report; the one of the engine is ``engine_sigma``."""
    schema = _Schema.model_validate(result.model_json_schema(mode="serialization"))
    for name, place in (("FittedParameter", "`sigmas`"), ("EngineDerived", "`derived`")):
        fields = schema.definitions[name].properties
        assert "sigma" not in fields
        text = fields["engine_sigma"].description
        assert text is not None
        assert text.startswith("The raw standard error of the engine, not the one to report.")
        assert place in text


class _EngineValue(BaseModel):
    """An entry of the outcome in the JSON of a fit, read by its keys.

    Attributes:
        engine_sigma (float | None): The error under its own name; the key must be there.
    """

    engine_sigma: float | None


class _OutcomeJson(BaseModel):
    """The two lists of the outcome that hold a number of the engine.

    Attributes:
        parameters (tuple[_EngineValue, ...]): The fitted parameters.
        derived (tuple[_EngineValue, ...]): The derived quantities.
    """

    parameters: tuple[_EngineValue, ...]
    derived: tuple[_EngineValue, ...]


class _FitJson(BaseModel):
    """The JSON of a fit, as far as these tests read it.

    Attributes:
        outcome (_OutcomeJson): What the engine returned.
    """

    outcome: _OutcomeJson


def test_the_json_of_a_fit_holds_the_raw_error_under_its_own_name_only() -> None:
    """Without a sigma of the data the two differ, so a swap of the names would show."""
    result = _absent_shoulder("scaled")
    written = _FitJson.model_validate_json(result.model_dump_json()).outcome
    raw = [p.engine_sigma for p in result.outcome.parameters]
    assert [p.engine_sigma for p in written.parameters] == raw
    assert [d.engine_sigma for d in written.derived] == [
        d.engine_sigma for d in result.outcome.derived
    ]
    pairs = [
        (p.engine_sigma, result.sigmas.of(p.name).shown)
        for p in result.outcome.parameters
        if p.engine_sigma is not None
    ]
    assert any(shown is not None and shown != own for own, shown in pairs)
    stored = modelled_result(
        result, parents=(_PARENT,), operation=_OPERATION, parent_conditions=((),)
    )
    assert "engine_sigma" not in stored.model_dump_json()
    assert [p.sigma for p in stored.parameters] == [e.shown for e in result.sigmas.parameters]


@pytest.mark.parametrize("place", ["parameters", "derived"])
def test_the_json_of_a_fit_with_the_older_name_is_refused(place: str) -> None:
    """Both names side by side would be read as two numbers, so the older one is no alias."""
    text = _fit("D1", 63, "absolute").model_dump_json()
    head, found, tail = text.partition(f'"{place}":[')
    assert found
    older = head + found + tail.replace('"engine_sigma":', '"sigma":', 1)
    with pytest.raises(ValidationError, match=rf"outcome\.{place}\.0\.sigma"):
        FitResult.model_validate_json(older)


@pytest.mark.parametrize("step", [Fit, Joint])
def test_the_tools_that_fit_tell_an_agent_which_error_to_report(step: type[Step]) -> None:
    """The output schema of a tool carries no texts, so its description says it."""
    assert "Report the errors in `sigmas` and `derived`" in step.summary
    assert "`engine_sigma` inside `outcome` is the raw one" in step.summary
