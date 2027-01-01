"""The one report builder every door calls, and the report's content digest.

`build_report` turns a `FitResult` into a `Report`: parameter values are copied bit for bit and
sigmas, the reasons there are none and the conditional marks are the fit's sigma policy
(`FitResult.sigmas`, the engine's standard errors on T0's degrees of freedom, bit for bit
where the factor is 1, as with sigma given, or T0's own where the two scales cannot be
matched), and the human text of each is made by
`format_value` and `render` and nowhere else. `content_digest` identifies the
content of a report apart from the door that started it.
"""

import hashlib
import re
from collections.abc import Mapping
from importlib import metadata
from typing import Final

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from spectrafit.assess.audit import (
    ConsistencyAudit,
    StaleAuditError,
    audit_consistency,
    project_records,
    single_request_audit,
    state_digest,
)
from spectrafit.assess.lenses.filter_response import FilterResponse
from spectrafit.assess.lenses.residuals import (
    DEFAULT_THRESHOLDS,
    DiagnosticThresholds,
    residual_diagnostics,
)
from spectrafit.errors import describe, shorten
from spectrafit.fitting.dependency import dependency_text, parameter_dependencies
from spectrafit.fitting.derived import derived_text
from spectrafit.fitting.engine import Engine
from spectrafit.fitting.engine_words import engine_text
from spectrafit.fitting.sigma_policy import parameter_text, robust_text, tied_parameters
from spectrafit.fitting.stationarity import unseen_shapes
from spectrafit.fitting.types import BoundSide, FitResult, JointFitResult
from spectrafit.model.background import StaticSubtraction
from spectrafit.model.components import parse_qualified
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import NUMERICS_EPOCH, ContentHash
from spectrafit.project.metadata import Note
from spectrafit.project.session import ProjectSession
from spectrafit.report.model import (
    REDUCED_CHI2_UNAVAILABLE,
    ConditionRow,
    DerivedRow,
    Door,
    DoorMetadata,
    FitStatistics,
    ParameterRow,
    Provenance,
    Report,
    ReportError,
    ReportWarning,
    ValidationStudy,
    condition_identity,
)
from spectrafit.report.numbers import (
    NoSigma,
    NotGiven,
    StatedSigma,
    format_value,
    render,
)
from spectrafit.report.validation import method_validation, validation_warnings
from spectrafit.schema.canonical import canonical_json
from spectrafit.show.spec import FigureSpec

DISTRIBUTION = "spectrafit"
"""Name of the installed distribution that holds SpectraFit."""

_JSON: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)
_HASH: Final = re.compile(r"^sha256:[0-9a-f]{64}$")


def package_version(name: str) -> str:
    """Return the installed version of a distribution.

    Args:
        name (str): The distribution name.

    Returns:
        str: Its version text.

    Raises:
        ReportError: If the distribution is not installed.
    """
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError as error:
        problem = f"the distribution {shorten(name)} is not installed"
        raise ReportError(problem, "install the package, then build the report again") from error


def _json_value(model: BaseModel, *, exclude: frozenset[str] = frozenset()) -> JsonValue:
    """Return a model as JSON values; a NaN at a masked point becomes null.

    Args:
        model (BaseModel): The model.
        exclude (frozenset[str]): Top-level fields to leave out.

    Returns:
        JsonValue: The model's JSON form.
    """
    return _JSON.validate_json(model.model_dump_json(exclude=set(exclude)))


def _digest(model: BaseModel, *, exclude: frozenset[str] = frozenset()) -> str:
    """Hash the canonical JSON of a model.

    Args:
        model (BaseModel): The model.
        exclude (frozenset[str]): Top-level fields to leave out.

    Returns:
        str: sha256 as 64 hex characters.
    """
    return hashlib.sha256(canonical_json(_json_value(model, exclude=exclude))).hexdigest()


def content_digest(report: Report) -> str:
    """Identify the content of a report; the door is the one field left out.

    Args:
        report (Report): The report.

    Returns:
        str: sha256 hex of the canonical JSON of the report without ``door``; equal for
            every door, different when any other content changes.
    """
    return _digest(report, exclude=frozenset({"door"}))


def _one_line(text: str) -> str:
    """Collapse the white space of free text so that it stands on one line.

    Args:
        text (str): The text.

    Returns:
        str: The words of ``text`` joined by single blanks.
    """
    return " ".join(text.split())


def _rows(result: FitResult, units: Mapping[str, str]) -> tuple[ParameterRow, ...]:
    """Return the parameter rows in model order, each as the fit's sigma policy decides it.

    The sigma, the reason there is none, the conditional mark and the robust error are read from
    `FitResult.sigmas`, the one rule every door follows; the report decides none of
    them itself. How strongly the parameter depends on the others is that of
    `parameter_dependencies`, with the text the other doors show.

    Args:
        result (FitResult): The fit result.
        units (Mapping[str, str]): Unit by qualified parameter name; a name it lacks (only a
            hand-built result names a parameter its model does not have) shows none.

    Returns:
        tuple[ParameterRow, ...]: One row per parameter.
    """
    sides: dict[str, BoundSide] = {bound.name: bound.side for bound in result.stationarity.active}
    tied = tied_parameters(result)
    rows: list[ParameterRow] = []
    for parameter, depends in zip(
        result.outcome.parameters, parameter_dependencies(result), strict=True
    ):
        unit, follows = units.get(parameter.name, ""), tied.get(parameter.name)
        decided = result.sigmas.of(parameter.name)
        withheld = decided.sigma_withheld
        rows.append(
            ParameterRow(
                name=parameter.name,
                value=parameter.value,
                sigma=decided.shown,
                sigma_method=decided.method,
                sigma_withheld=None if withheld == "fixed" else withheld,
                vary=parameter.vary,
                unit=unit,
                at_bound=sides.get(parameter.name),
                conditional_on=decided.conditional_on,
                text=parameter_text(parameter.value, decided, unit, tied_to=follows),
                robust=decided.robust,
                robust_text=robust_text(parameter.value, decided.robust, unit, tied_to=follows),
                dependency=depends.dependency,
                dependency_withheld=depends.dependency_withheld,
                dependency_text=dependency_text(depends, tied_to=follows),
            )
        )
    return tuple(rows)


def _derived_rows(result: FitResult) -> tuple[DerivedRow, ...]:
    """Return one row per derived quantity of a fit, in the result's order.

    Args:
        result (FitResult): The fit result.

    Returns:
        tuple[DerivedRow, ...]: The rows; empty for a model without a peak the engine derives
            quantities for.
    """
    return tuple(
        DerivedRow(
            name=quantity.name,
            quantity=quantity.quantity,
            value=quantity.value,
            sigma=quantity.sigma,
            unit=quantity.unit,
            conditional_on=quantity.conditional_on,
            confirmed_by=quantity.confirmed_by,
            text=derived_text(quantity),
        )
        for quantity in result.derived
    )


def _condition_uncertainty(condition: Condition) -> StatedSigma | NotGiven | NoSigma:
    """Return the sigma of a condition, or the typed reason there is none.

    Args:
        condition (Condition): The condition.

    Returns:
        StatedSigma | NotGiven | NoSigma: `StatedSigma` for a positive sigma (a condition's sigma
            has no method), `NotGiven` for none, `NoSigma` with ``zero_sigma`` for zero.
    """
    if condition.sigma is None:
        return NotGiven()
    if condition.sigma == 0.0:
        return NoSigma(reason="zero_sigma")
    return StatedSigma(value=condition.sigma)


def _condition_rows(
    conditions: tuple[Condition, ...], result_hash: str
) -> tuple[ConditionRow, ...]:
    """Return the condition rows in the given order, numbers copied bit for bit.

    Args:
        conditions (tuple[Condition, ...]): The conditions of the fitted signal.
        result_hash (str): Content hash of the stored result; the provenance of every row.

    Returns:
        tuple[ConditionRow, ...]: One row per condition.
    """
    return tuple(
        ConditionRow(
            name=condition.name,
            value=condition.value,
            sigma=condition.sigma,
            unit=condition.unit,
            provenance=result_hash,
            text=render(
                format_value(
                    condition.value, _condition_uncertainty(condition), unit=condition.unit or None
                ),
                "plusminus",
            ),
        )
        for condition in conditions
    )


def _dropped_names(names: tuple[str, ...], conditions: tuple[Condition, ...]) -> tuple[str, ...]:
    """Return the dropped condition names without repeats, refusing a name that is also a row.

    Args:
        names (tuple[str, ...]): The names of the conditions a Merge moved to metadata.
        conditions (tuple[Condition, ...]): The conditions the table shows.

    Returns:
        tuple[str, ...]: The names in the given order; a name that is the same under
            `condition_identity` as an earlier one is left out.

    Raises:
        ReportError: If a name is empty, or is the same condition as one in the table.
    """
    shown = {condition_identity(condition.name) for condition in conditions}
    seen: set[str] = set()
    kept: list[str] = []
    for name in names:
        identity = condition_identity(name)
        if not name.strip():
            problem = "a dropped condition has an empty name"
            raise ReportError(problem, "list only the condition names a Merge moved to metadata")
        if identity in shown:
            problem = f"the condition {shorten(name)} is both in the table and dropped"
            raise ReportError(
                problem, "drop a condition from conditions or from dropped_conditions"
            )
        if identity not in seen:
            seen.add(identity)
            kept.append(name)
    return tuple(kept)


def _dropped(names: tuple[str, ...]) -> tuple[ReportWarning, ...]:
    """Return one warning per condition a Merge moved out of the conditions table.

    Args:
        names (tuple[str, ...]): The names of the dropped conditions.

    Returns:
        tuple[ReportWarning, ...]: Warnings of kind ``condition_dropped``, in the given order.
    """
    return tuple(
        ReportWarning(
            kind="condition_dropped",
            message=(
                f"the condition {_one_line(name)} differs between the merged scans "
                "and is not in the conditions table"
            ),
        )
        for name in names
    )


def _flagged(static_subtraction: StaticSubtraction | None) -> tuple[ReportWarning, ...]:
    """Return the report warning of a static background subtraction, if there was one.

    Args:
        static_subtraction (StaticSubtraction | None): The flag, or None.

    Returns:
        tuple[ReportWarning, ...]: One warning of kind ``static_background_subtraction``, or
            none.
    """
    if static_subtraction is None:
        return ()
    message = _one_line(static_subtraction.message)
    return (ReportWarning(kind=static_subtraction.flag, message=message),)


def _statistics(result: FitResult) -> FitStatistics:
    """Return the fit-wide numbers of a result.

    Args:
        result (FitResult): The fit result.

    Returns:
        FitStatistics: The statistics; ``n_points`` counts the unmasked points.
    """
    outcome, check = result.outcome, result.stationarity
    data = result.request.data
    return FitStatistics(
        n_points=len(data.x) - len(data.masked),
        n_varied=sum(parameter.vary for parameter in outcome.parameters),
        dof=outcome.dof,
        rss=outcome.rss,
        chi2=check.chi2,
        reduced_chi2=(
            check.chi2 / outcome.dof
            if check.chi2 is not None and data.sigma is not None and outcome.dof > 0
            else None
        ),
        deviance=check.deviance,
        success=outcome.success,
        message=_one_line(engine_text(result)),
        n_iterations=outcome.n_iterations,
        n_evaluations=outcome.n_evaluations,
        engine_name=outcome.engine.name,
        engine_version=outcome.engine.version,
        stationarity_passed=check.passed,
        predicted_decrease=check.predicted_decrease,
        tau=check.tau,
        unseen=unseen_shapes(check),
    )


def _unavailable(result: FitResult) -> tuple[ReportWarning, ...]:
    """Return the warning that names why ``reduced_chi2`` is ``null``.

    ``chi2 / dof`` is not a number when ``dof`` is not positive, a Poisson fit has no chi2, and
    without errors of the data the chi2 is the plain sum of squares, which says nothing per ``dof``,
    so the report writes ``null`` and says why, in the report JSON and in every other
    rendering of the warnings.

    Args:
        result (FitResult): The fit result.

    Returns:
        tuple[ReportWarning, ...]: One warning when it is ``null``, else none.
    """
    dof = result.outcome.dof
    if result.stationarity.chi2 is None:
        message = "a Poisson fit has no chi2: its goodness of fit is the deviance"
        return (ReportWarning(kind=REDUCED_CHI2_UNAVAILABLE, message=message),)
    if dof > 0 and result.request.data.sigma is None:
        message = (
            "the data came without errors, so there is no reduced chi2: rss is the plain sum of "
            "squares, and it alone does not say how good the fit is"
        )
        return (ReportWarning(kind=REDUCED_CHI2_UNAVAILABLE, message=message),)
    if dof > 0:
        return ()
    message = f"the reduced chi2 is not defined: the fit has {dof} degrees of freedom"
    return (ReportWarning(kind=REDUCED_CHI2_UNAVAILABLE, message=message),)


def report_warnings(result: FitResult | JointFitResult) -> tuple[ReportWarning, ...]:
    """Return the warnings a fit shows the user, as report warnings.

    They are its ``shown_warnings``: ``engine_not_converged`` first for an engine that did
    not succeed, then the result's warnings, then every T0 verdict reason not named yet with
    the plain sentence of `reason_message`. `spectrafit.synthetic.gate` reads the same tuple, so a
    reason that is computed but not shown can never count as a warning.

    Args:
        result (FitResult | JointFitResult): The fit result.

    Returns:
        tuple[ReportWarning, ...]: One per shown warning, in order.
    """
    return tuple(ReportWarning(kind=w.kind, message=w.message) for w in result.shown_warnings)


def _fresh_audit(project: ProjectSession | None, runs: tuple[ContentHash, ...]) -> ConsistencyAudit:
    """Run the audit a report carries, and refuse it unless it judged the current state.

    The state digest is computed here from the records, apart from the audit, so an audit that
    a render path skipped or kept from an earlier state cannot pass.

    Args:
        project (ProjectSession | None): The bound project; None for a single request.
        runs (tuple[ContentHash, ...]): The runs to audit, in run order.

    Returns:
        ConsistencyAudit: The audit of the runs, or the ``single_request`` audit.

    Raises:
        ReportError: If runs are given without a project.
        StaleAuditError: If the audit's state digest is not that of the current state.
    """
    if project is None:
        if runs:
            problem = "runs to audit are given without a project"
            raise ReportError(problem, "pass the bound project with the runs, or no runs")
        return single_request_audit()
    records, _ = project_records(project, runs)
    current = state_digest(records)
    audit = audit_consistency(project, runs)
    if audit.state_digest != current:
        problem = "the audit does not carry the state digest of the runs it was asked for"
        raise StaleAuditError(problem, "build the report through build_report, which audits")
    return audit


def build_report(  # noqa: PLR0913  # one keyword per input of the one report builder
    result: FitResult,
    *,
    title: str,
    units: Mapping[str, str] | None = None,
    door: Door = "library",
    conditions: tuple[Condition, ...] = (),
    result_hash: str | None = None,
    dropped_conditions: tuple[str, ...] = (),
    static_subtraction: StaticSubtraction | None = None,
    notes: tuple[Note, ...] = (),
    engine: Engine | None = None,
    thresholds: DiagnosticThresholds = DEFAULT_THRESHOLDS,
    filters: tuple[FilterResponse, ...] = (),
    project: ProjectSession | None = None,
    runs: tuple[ContentHash, ...] = (),
    figures: tuple[FigureSpec, ...] = (),
    validation: ValidationStudy | None = None,
) -> Report:
    """Build the report of a fit; the one builder of every door.

    Args:
        result (FitResult): The fit result.
        title (str): Title of the report; white space is collapsed to single blanks.
        units (Mapping[str, str] | None): Unit by qualified parameter name, checked against
            the units the fit derives (`FitResult.parameter_units`); None, or a
            parameter left out, takes the derived unit.
        door (Door): The door that started the analysis.
        conditions (tuple[Condition, ...]): The measurement conditions of the fitted signal;
            values and sigmas are copied bit for bit, in the given order.
        result_hash (str | None): ``content_hash`` of the stored result the conditions come
            from; the provenance of every condition row. Required with conditions, and never
            replaced by the request digest.
        dropped_conditions (tuple[str, ...]): Names of conditions a Merge moved to metadata
            because the merged scans disagree; each one is a warning.
        static_subtraction (StaticSubtraction | None): The flag of a background subtracted
            statically before the fit (`static_subtraction_flag`); it becomes the report's last
            warning. None when nothing was subtracted.
        notes (tuple[Note, ...]): The notes attached to the signal at read time
            (``signal.metadata.notes``); copied unchanged, text included, in the given order.
            None by default.
        engine (Engine | None): Evaluates the model for the residual diagnostics; None uses
            spectrafit-core.
        thresholds (DiagnosticThresholds): The versioned levels of the residual flags; a new
            version re-evaluates the same stored fit and never changes it.
        filters (tuple[FilterResponse, ...]): The |H(f)| sections of the fit's recipe
            (`filter_responses` of its lineage), shown in step order; none by
            default.
        project (ProjectSession | None): The bound project; the build audits ``runs`` in it
            first. None builds the report of one request, with the empty
            ``single_request`` audit.
        runs (tuple[ContentHash, ...]): Stored fit results of the project to audit, in run
            order; only with a project.
        figures (tuple[FigureSpec, ...]): Resolved figures of the fit, e.g.
            ``(fit_figure(result),)``, kept in the given order; `write_bundle` writes each as a
            PDF and a PNG. None by default, so the report keeps its bytes and content digest.
        validation (ValidationStudy | None): The calibration and recovery measurements of a
            method validation; the report then carries its `method_validation`.
            None by default.

    Returns:
        Report: Parameters in model order with values copied bit for bit and the sigmas,
            reasons and marks of the fit's sigma policy (`FitResult.sigmas`); the conditions as
            given; the warnings of the
            result, then one per dropped condition, then the static-subtraction flag, then that
            of an approximate LOD sigma; the
            residual diagnostics of the fit; the filter responses as given; the audit; the
            figures as given; the provenance of the request and the installed versions.

    Raises:
        ReportError: If the result is not consistent (a copy edited past its validators; its
            sigma policy alone is decided again from its outcome and T0),
            if ``units`` gives another unit than the derived one or names a parameter of the
            model that the result does not have, if the distribution is
            not installed, if a condition name repeats, if there are conditions and no valid
            ``result_hash``, if a text cannot be shown on one line, or if runs are given
            without a project, or if a validation study gives no defined recovery.
        QualifiedNameError: If a name in ``units`` is not ``<component id>.<parameter>``.
        UnknownComponentError: If it names a component the model does not have.
        UnknownParameterError: If it names a parameter its component does not have.
        CalibrationError: If a validation study gives no rising line with residual scatter.
        StaleAuditError: If the audit does not carry the state digest of the runs.
    """  # noqa: DOC502  # raised by parse_qualified, _fresh_audit and method_validation
    try:
        result = FitResult.model_validate(
            {name: getattr(result, name) for name in FitResult.model_fields}
        )
    except ValidationError as error:
        problem = f"the fit result is not consistent: {describe(error)}"
        raise ReportError(
            problem, "build the report from the result fit_spectrum returned"
        ) from error
    given = {} if units is None else dict(units)
    known = {parameter.name for parameter in result.outcome.parameters}
    unknown = sorted(set(given) - known)
    if unknown:
        parse_qualified(result.request.model, unknown[0])
        problem = f"a unit is given for the unknown parameter {shorten(unknown[0])}"
        raise ReportError(problem, "name only parameters of the fit in units")
    derived = result.parameter_units
    differing = sorted(
        name for name, unit in given.items() if name in derived and derived[name] != unit
    )
    if differing:
        name = differing[0]
        problem = (
            f"the unit {shorten(given[name])} of {shorten(name)} differs from "
            f"{shorten(derived[name])}, the unit the fit's data and model derive"
        )
        raise ReportError(problem, "leave the units out, or give the data their true units")
    if conditions and (result_hash is None or _HASH.fullmatch(result_hash) is None):
        problem = "the conditions have no valid result hash"
        raise ReportError(
            problem, "pass result_hash=content_hash(stored result) with the conditions"
        )
    dropped = _dropped_names(dropped_conditions, conditions)
    audit = _fresh_audit(project, runs)
    validated = None if validation is None else method_validation(validation)
    try:
        return Report(
            title=_one_line(title),
            parameters=_rows(result, {**given, **derived}),
            derived=_derived_rows(result),
            conditions=_condition_rows(conditions, result_hash or ""),
            notes=notes,
            statistics=_statistics(result),
            warnings=(
                report_warnings(result)
                + _unavailable(result)
                + _dropped(dropped)
                + _flagged(static_subtraction)
                + validation_warnings(validated)
            ),
            residual_diagnostics=residual_diagnostics(result, engine=engine, thresholds=thresholds),
            filter_responses=filters,
            validation=validated,
            audit=audit,
            figures=figures,
            provenance=Provenance(
                request_digest=_digest(result.request),
                engine_name=result.outcome.engine.name,
                engine_version=result.outcome.engine.version,
                spectrafit_version=package_version(DISTRIBUTION),
                epoch=NUMERICS_EPOCH,
            ),
            door=DoorMetadata(door=door),
        )
    except ValidationError as error:
        problem = f"the result cannot be shown in a report: {describe(error)}"
        raise ReportError(problem, "give names, units and titles on one line") from error
