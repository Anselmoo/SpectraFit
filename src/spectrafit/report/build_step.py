"""The report builder as a step: every door reaches `build_report` through it.

`ReportBuild` names what it reports in exactly one of three ways: a whole `FitRequest` inline,
which needs no open project; a stored signal (``source``) with a model; or a fit result of the
project (``target``). The field names are those of the other steps: `Fit` reads a ``source`` and
`CloseReport` a ``target``. The step only composes library functions, so the CLI, the notebook
facade and the MCP tool give one report content for one request.

A result keeps no residuals, so a report of one fits its signal again with the model and the
settings its recorded step holds, and is refused unless that fit makes the same result. A report
of a stored id therefore never shows other numbers than the project holds.
"""

from collections.abc import Mapping
from typing import ClassVar, Final, Self, override

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectrafit.fitting import (
    FitRequest,
    FitResult,
    FitSettings,
    fit_signal,
    fit_spectrum,
)
from spectrafit.fitting.fit_step import Fit, read_fit_input
from spectrafit.fitting.start_check import check_starts
from spectrafit.fitting.types import BETTER_START_FOUND
from spectrafit.model.background import static_subtraction_flag
from spectrafit.model.components import FitModel
from spectrafit.prep.units import DIMENSIONLESS
from spectrafit.project.commit_step import find_candidate, hold_inputs
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import ContentHash, SourceRef
from spectrafit.project.metadata import Note
from spectrafit.project.recipe import LineageError
from spectrafit.project.session import ProjectBindingError, ProjectSession
from spectrafit.project.tiers import ModelledResult, PreparedSignal, RawSignal
from spectrafit.report.build import build_report
from spectrafit.report.model import (
    FittedLine,
    FittedWith,
    Report,
    ReportError,
    ReportWarning,
    ValidationStudy,
)
from spectrafit.report.verify import VerificationRefusedError, _same_fit, profiled_names
from spectrafit.show.build import FigureBuildError
from spectrafit.show.builders import fit_figure
from spectrafit.show.result_step import refit_of_stored
from spectrafit.show.validate import FigureRuleError, check
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, register_step
from spectrafit.steps.files import PlotLeftOutWarning

PROFILE_NOT_SHOWN: Final = "profile_intervals_not_shown"
"""Kind of the warning that a stored result holds intervals its report does not show."""

_FIND_IDS: Final = "find_documents lists the ids of the project"


class ParameterUnit(BaseModel):
    """The unit of one fitted parameter in the report.

    Attributes:
        name (str): The qualified parameter name, e.g. ``g_center``.
        unit (str): Its unit text, e.g. ``eV``; empty for a number without unit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    unit: str


class _Reported(BaseModel):
    """A fit with what a stored signal adds to its report.

    Attributes:
        fit (FitResult): The fit.
        conditions (tuple[Condition, ...]): The measurement conditions of the result.
        result_id (ContentHash | None): The id of the result; None for an inline request.
        notes (tuple[Note, ...]): The notes the signal was read with.
        files (tuple[str, ...]): The data files the signal was made from.
        profiled (tuple[str, ...]): The parameters the stored result holds profile-likelihood
            intervals of, which a report has no place for.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    fit: FitResult
    conditions: tuple[Condition, ...] = ()
    result_id: ContentHash | None = None
    notes: tuple[Note, ...] = ()
    files: tuple[str, ...] = ()
    profiled: tuple[str, ...] = ()


def _profile_warning(found: _Reported) -> tuple[ReportWarning, ...]:
    """Say that the stored profile-likelihood intervals of a result are not in its report.

    Args:
        found (_Reported): What is reported.

    Returns:
        tuple[ReportWarning, ...]: One warning, or none for a result without a profile.
    """
    if not found.profiled:
        return ()
    message = (
        f"the stored result {found.result_id} also holds profile-likelihood intervals of "
        f"{', '.join(found.profiled)}; this report does not show them"
    )
    return (ReportWarning(kind=PROFILE_NOT_SHOWN, message=message),)


def _with_other_starts(report: Report, fit: FitResult) -> Report:
    """Repeat the reported fit from other start values and say in the report what came of it.

    Args:
        report (Report): The report.
        fit (FitResult): The fit it shows.

    Returns:
        Report: The report with one line on the repeats, and a last warning for a better start.
    """
    check = check_starts(fit)
    found = (
        ()
        if check.better is None
        else (ReportWarning(kind=BETTER_START_FOUND, message=check.better.text),)
    )
    return report.with_other_starts(check.text, found)


def _bound(fetch: FetchDocument | None) -> ProjectSession:
    """Give the bound project a report by id reads from.

    Args:
        fetch (FetchDocument | None): The bound session's fetch.

    Returns:
        ProjectSession: The session.

    Raises:
        ProjectBindingError: If no bound session's fetch was passed.
    """
    session = getattr(fetch, "__self__", None)
    if not isinstance(session, ProjectSession):
        problem = "a report of a stored signal or result needs the project that holds it"
        raise ProjectBindingError(problem, "bind the project, or give the numbers as request")
    return session


def _files(session: ProjectSession, signal: RawSignal | PreparedSignal) -> tuple[str, ...]:
    """Name the data files a signal was made from.

    Args:
        session (ProjectSession): The bound project.
        signal (RawSignal | PreparedSignal): The fitted signal.

    Returns:
        tuple[str, ...]: Each path in the project once, in the order of the parents.
    """
    if isinstance(signal, RawSignal):
        return (signal.source.path,)
    parents = (session.fetch(parent) for parent in signal.parents)
    found = (
        path
        for parent in parents
        if isinstance(parent, RawSignal | PreparedSignal)
        for path in _files(session, parent)
    )
    return tuple(dict.fromkeys(found))


def _shown(name: str) -> str:
    """Write a file name on one line.

    Args:
        name (str): The name; a file system may allow line breaks and blanks at its ends.

    Returns:
        str: The name, or its quoted form with escapes where a report could not show it.
    """
    return name if name.isprintable() and name == name.strip() else repr(name)


def _of_signal(
    session: ProjectSession, source: str, model: FitModel, settings: FitSettings | None, door: Door
) -> _Reported:
    """Fit a stored signal as the step `Fit` does.

    Args:
        session (ProjectSession): The bound project.
        source (str): The content id of the signal.
        model (FitModel): The model with its start values.
        settings (FitSettings | None): The solver settings; None for the defaults of `Fit`.
        door (Door): The door that called; passed on to a step that is run again.

    Returns:
        _Reported: The fit, the id its result would be stored under, and the signal's conditions
            and notes.

    Raises:
        ReportError: The project has no document with this id, or it is no signal.
    """
    step = Fit(source=source, model=model)
    if settings is not None:
        step = Fit(source=source, model=model, settings=settings)
    hold_inputs(session, step, door=door)
    if source not in session.workspace.documents and not session.store.contains(source):
        problem = f"the project has no signal {source}"
        raise ReportError(problem, _FIND_IDS)
    signal = session.fetch(source)
    if not isinstance(signal, RawSignal | PreparedSignal):
        problem = f"{source} is a {type(signal).DOC_TYPE}, not a signal"
        raise ReportError(problem, "give the id of a fit result as target, without a model")
    fit = step.run(session.fetch, door=door)
    conditions = () if fit.result is None else fit.result.conditions
    return _Reported(
        fit=fit,
        conditions=conditions,
        result_id=fit.result_id,
        notes=signal.metadata.notes,
        files=tuple(map(_shown, _files(session, signal))),
    )


def _recorded_fit(session: ProjectSession, target: str, door: Door) -> tuple[ModelledResult, Fit]:
    """Find a fit result and the step that made it.

    Args:
        session (ProjectSession): The bound project.
        target (str): The content id of the result.
        door (Door): The door that called; passed on to a step that is run again.

    Returns:
        tuple[ModelledResult, Fit]: The result and its step, whose signal the session can read.

    Raises:
        ReportError: The project has no document with this id, it is a joint fit, or it is not the
            result of a fit of one signal whose step the project keeps.
    """
    try:
        candidate = find_candidate(session, target, door=door)
    except LineageError as error:
        problem = f"the project has no result {target}: {error.problem}"
        raise ReportError(problem, _FIND_IDS) from error
    document = candidate.document
    if isinstance(document, RawSignal | PreparedSignal):
        problem = f"{target} is a signal, not a fit result"
        raise ReportError(problem, "give the id of a signal as source, with a model")
    if not isinstance(document, ModelledResult):
        problem = f"{target} is a {type(document).DOC_TYPE}, not a fit result"
        raise ReportError(problem, "give the result_id of a fit")
    if len(document.parents) > 1:
        problem = f"{target} is a joint fit, and there is no report of a joint fit yet"
        next_step = (
            "read it with sf show result --target RESULT_ID and draw it with stacked_figure of "
            "spectrafit.show.builders"
        )
        raise ReportError(problem, next_step)
    step = candidate.workspace.step(document.operation.digest)
    if not isinstance(step, Fit):
        problem = f"{target} is not the result of a fit of one signal with a recorded step"
        raise ReportError(problem, "report a result of the step fit, or give source and model")
    hold_inputs(session, step, door=door)
    return document, step


def _of_result(session: ProjectSession, target: str, door: Door) -> _Reported:
    """Repeat the recorded fit of a result and require that it makes the same result.

    Args:
        session (ProjectSession): The bound project.
        target (str): The content id of the result.
        door (Door): The door that called; passed on to a step that is run again.

    Returns:
        _Reported: The fit, with the conditions and the id of the result as the project holds them.

    Raises:
        ReportError: The fit does not make the result again.
    """
    stored, step = _recorded_fit(session, target, door)
    signal = read_fit_input(step, step.source, session.fetch)
    with refit_of_stored(session, target):
        fit = fit_signal(signal, step.model, step.settings)
    try:
        _same_fit(fit, stored, signal)
    except VerificationRefusedError as error:
        next_step = "run the fit again and report the new result"
        raise ReportError(error.problem, next_step) from error
    return _Reported(
        fit=fit,
        conditions=stored.conditions,
        result_id=target,
        notes=signal.metadata.notes,
        files=tuple(map(_shown, _files(session, signal))),
        profiled=profiled_names(stored) or (),
    )


def _report_of(
    found: _Reported,
    *,
    title: str,
    door: Door,
    units: Mapping[str, str] | None = None,
    validation: ValidationStudy | None = None,
) -> Report:
    """Build the report of a fit with everything its signal and its stored result add.

    Args:
        found (_Reported): The fit, its conditions, id and notes.
        title (str): Title of the report.
        door (Door): The door that called; it goes into the report's door metadata.
        units (Mapping[str, str] | None): Unit by parameter name; None for the derived ones.
        validation (ValidationStudy | None): Measurements of a method validation.

    Returns:
        Report: The report, with the static-subtraction flag of the data, a warning that names
            stored profile-likelihood intervals, and what came of the repeats from other starts.
    """
    request = found.fit.request
    report = build_report(
        found.fit,
        title=title,
        units=units,
        door=door,
        conditions=found.conditions,
        result_hash=found.result_id if found.conditions else None,
        static_subtraction=static_subtraction_flag(request.model, request.data.static_subtraction),
        notes=found.notes,
        validation=validation,
    )
    extra = _profile_warning(found)
    if extra:
        report = report.model_copy(update={"warnings": report.warnings + extra})
    if found.files:
        components = tuple(
            FittedLine(id=component.id, kind=component.kind)
            for component in request.model.components
        )
        fitted = FittedWith(files=found.files, components=components)
        report = report.model_copy(update={"fitted": fitted})
    return _with_other_starts(report, found.fit)


_UNNAMED: Final = "signal"
"""What the plot calls values without a name of their own."""


def _as_written(text: str) -> str:
    r"""Keep a name of the data as it is written: two dollar signs would set it as mathematics.

    Args:
        text (str): The name of a column or a unit; a file may hold any text there.

    Returns:
        str: The name with each dollar sign as ``\$``, which the plot shows as a dollar sign.
    """
    return text.replace("$", r"\$")


def _stated(unit: str) -> str:
    """Give the unit of an axis: an empty one says dimensionless, and the name stands alone.

    Args:
        unit (str): The unit the signal states.

    Returns:
        str: The unit, empty for a dimensionless one.
    """
    return "" if unit == DIMENSIONLESS else _as_written(unit)


def report_with_plot(
    session: ProjectSession, target: str, *, title: str, value_label: str | None, door: Door
) -> tuple[Report, PlotLeftOutWarning | None]:
    """Build the report of a fit result with the plot of the fit in it.

    A plot that breaks a figure rule never costs the user the report: it is left out, and the
    report says so among its warnings.

    Args:
        session (ProjectSession): The bound project.
        target (str): The content id of the result.
        title (str): Title of the report.
        value_label (str | None): What the values of the signal are called; None, or a name that
            only repeats their unit, is shown as ``signal``.
        door (Door): The door that called.

    Returns:
        tuple[Report, PlotLeftOutWarning | None]: The report of `ReportBuild` for this target,
            with one figure, and why it has none. The units of the axes are those of the fitted
            signal; no signal stores a name of its axis, so that one is called ``x``.
    """
    found = _of_result(session, target, door)
    data = found.fit.request.data
    unnamed = value_label is None or value_label == data.value_unit
    report = _report_of(found, title=title, door=door)
    try:
        figure = fit_figure(
            found.fit,
            x_unit=_stated(data.axis_unit),
            y_label=_UNNAMED if unnamed else _as_written(value_label),
            y_unit=_stated(data.value_unit),
        )
        check(figure)
    except (FigureRuleError, FigureBuildError) as error:
        left_out = _left_out(error)
        told = ReportWarning(kind=left_out.kind, message=left_out.message)
        return report.model_copy(update={"warnings": (*report.warnings, told)}), left_out
    return report.model_copy(update={"figures": (figure,)}), None


def _left_out(error: FigureRuleError | FigureBuildError) -> PlotLeftOutWarning:
    """Say why a report has no plot.

    Args:
        error (FigureRuleError | FigureBuildError): The refusal of the figure.

    Returns:
        PlotLeftOutWarning: The broken rules, or ``not-drawable`` for a figure that cannot be
            laid out, and the sentence for the reader.
    """
    if isinstance(error, FigureBuildError):
        return PlotLeftOutWarning(
            rules=("not-drawable",),
            message="this report has no plot, because the figure cannot be drawn; the numbers are "
            f"complete. {error.problem}",
        )
    reasons = "; ".join(f"{finding.rule}: {finding.message}" for finding in error.findings)
    return PlotLeftOutWarning(
        rules=tuple(dict.fromkeys(finding.rule for finding in error.findings)),
        message="this report has no plot, because the figure would break a rule that keeps "
        f"figures readable; the numbers are complete. {reasons}",
    )


@register_step
class ReportBuild(Step):
    """Build the report of a fit; a view, it writes nothing.

    Give exactly one of ``request``, ``source`` and ``target``.

    Attributes:
        request (FitRequest | None): Model, data and solver settings of the fit, with the numbers
            themselves.
        source (SourceRef | None): Content id of a stored signal, or its label in the project; it
            is fitted with ``model``.
        target (ContentHash | None): Content id of a fit result, the ``result_id`` of a fit. Its
            recorded model and settings are used again.
        model (FitModel | None): The model with its start values; only and always with ``source``.
        settings (FitSettings | None): Solver settings, only with ``source``; the defaults if not
            given.
        title (str): Title of the report; white space is collapsed to single blanks.
        units (tuple[ParameterUnit, ...]): Unit per parameter; each name at most once.
        validation (ValidationStudy | None): Calibration and recovery measurements; the report
            then has a method validation section. None by default.
    """

    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "build_report"
    summary: ClassVar[str] = (
        "Build the report of a fit: values, sigmas, statistics, warnings and provenance, the same "
        "content from every door. Give one of: target, the id of a fit result; source, "
        "the id of a stored signal, with a model; or request, with the numbers themselves."
    )
    output_model: ClassVar[type[BaseModel]] = Report
    effect: ClassVar[Effect] = "view"

    request: FitRequest | None = None
    source: SourceRef | None = None
    target: ContentHash | None = None
    model: FitModel | None = None
    settings: FitSettings | None = None
    title: str
    units: tuple[ParameterUnit, ...] = ()
    validation: ValidationStudy | None = None

    @model_validator(mode="after")
    def _one_unit_per_parameter(self) -> Self:
        names = [entry.name for entry in self.units]
        if len(set(names)) != len(names):
            message = "units must name each parameter at most once"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _one_way(self) -> Self:
        """Require exactly one way to name the fit, and a model exactly with a signal.

        Returns:
            Self: The step, unchanged.

        Raises:
            ValueError: None or several of ``request``, ``source`` and ``target`` are given, a
                ``source`` has no ``model``, or a ``model`` or ``settings`` stands beside another
                way.
        """
        ways = [name for name in ("request", "source", "target") if getattr(self, name) is not None]
        if len(ways) != 1:
            given = " and ".join(ways) or "none"
            message = f"give exactly one of request, source and target; given: {given}"
            raise ValueError(message)
        if self.source is not None and self.model is None:
            message = "source is a signal to fit, so it needs a model"
            raise ValueError(message)
        if self.source is None and (self.model is not None or self.settings is not None):
            message = f"model and settings go with source only; {ways[0]} holds its own"
            raise ValueError(message)
        return self

    def _fitted(self, fetch: FetchDocument | None, door: Door) -> _Reported:
        if self.source is not None and self.model is not None:
            return _of_signal(_bound(fetch), self.source, self.model, self.settings, door)
        if self.target is not None:
            return _of_result(_bound(fetch), self.target, door)
        if self.request is None:
            message = "a report names no fit"
            raise TypeError(message)
        return _Reported(fit=fit_spectrum(self.request))

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> Report:
        """Fit, and build the report of the fit, recording the door that asked.

        A static subtraction declared on the fitted data becomes the report's static-subtraction
        flag. The report of a stored signal or result also has its conditions
        and notes, and a warning that names stored profile-likelihood intervals, which no
        report shows. The fit is repeated from other start values each time a report is built,
        for a stored result too: the report says in one line what came of it, and has a last
        warning for a clearly better start. A `FitError` of a new fit and a `ReportError` of
        `build_report` pass through unchanged.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; unused for a ``request``.
            door (Door): The door that started the step; it goes into the report's door
                metadata, the one field the content digest leaves out.

        Returns:
            Report: The report of the fit.
        """
        return _report_of(
            self._fitted(fetch, door),
            title=self.title,
            door=door,
            units={entry.name: entry.unit for entry in self.units},
            validation=self.validation,
        )
