"""The views of every step output and of the five top-level result types.

A fit shows what a user reads off it first: whether the engine converged and the endpoint is
stationary, the verdict on its uncertainties, each parameter as ``value ± sigma unit`` (or the
reason there is no sigma), and every warning; no view shows an id or a hash. An
uncertainty result shows its method, verdict and parameters; a batch its items and their status;
a report its own notebook rendering; a figure the SVG it renders; an HDF5 explanation its size,
NXdata signals and tree, without the file's content hash. Every other step output gets
`field_view`, a bounded walk over its fields. Importing this module registers all of them; a new
step output without a line in `FIELD_VIEW_TYPES` or its own view has none, and a test
names it.
"""

import datetime as dt
import enum
import importlib
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import PurePath
from typing import Final

import numpy as np
from pydantic import BaseModel

from spectrafit.assess.audit import ConsistencyAudit
from spectrafit.assess.profile import fit_profile_notes
from spectrafit.fitting.autocorrelation import untested_text
from spectrafit.fitting.background_level import levels_beside
from spectrafit.fitting.batch import BatchRow, ResultsTable
from spectrafit.fitting.dependency import (
    dependency_text,
    parameter_dependencies,
    with_dependency,
)
from spectrafit.fitting.derived import derived_text
from spectrafit.fitting.engine_words import reworded
from spectrafit.fitting.seed import SeedProposal
from spectrafit.fitting.sigma_policy import (
    ROBUST_NOTE,
    parameter_text,
    robust_error,
    robust_text,
    tied_parameters,
    with_robust,
)
from spectrafit.fitting.start_check import SINGLE_FITS_ONLY, start_check_text
from spectrafit.fitting.stationarity import unseen_shapes
from spectrafit.fitting.stationarity_text import unseen_text
from spectrafit.fitting.types import (
    BETTER_START_FOUND,
    ROBUST_LABEL,
    DerivedQuantity,
    EngineWarning,
    FitResult,
    FitWarning,
    JointFitResult,
    PlateauWarning,
    UnseenShape,
)
from spectrafit.model.components import FitModel
from spectrafit.model.expression_check import ExpressionReport
from spectrafit.notebook.views import (
    HIDDEN,
    PLAIN_LINES,
    Row,
    View,
    hide_ids,
    is_identifier,
    number_text,
    register_view,
)
from spectrafit.prep.base import PrepPreview, ReportedPreview
from spectrafit.prep.units import DIMENSIONLESS
from spectrafit.project.agent_actions import ActionPlan, RejectPlan
from spectrafit.project.claim_ledger import ClaimLedger, ClaimVerdict, RegisteredClaim
from spectrafit.project.collection_steps import Collection, ProjectCollections
from spectrafit.project.commit_step import CommitCandidate
from spectrafit.project.dataset_revisions import DatasetRevisions
from spectrafit.project.document_index import DocumentSearch
from spectrafit.project.operations import ReadSignals
from spectrafit.project.proposals import DiscardPlan, ProposalPlan
from spectrafit.project.replay_step import ReplayPlan
from spectrafit.project.snapshots import Snapshot
from spectrafit.project.staleness import RunStates, Supersession
from spectrafit.project.uncertainty import (
    ParameterUncertainty,
    Sigma,
    Uncertainty,
    UncertaintyResult,
    Verdict,
)
from spectrafit.project.undo import UndoPlan
from spectrafit.project.watch import PollResult
from spectrafit.reading.nexus import Hdf5Explain, Hdf5Node, NexusSignal
from spectrafit.report.longhand.export import LonghandText
from spectrafit.report.model import Report
from spectrafit.report.numbers import format_value, render
from spectrafit.show.mpl import render as draw
from spectrafit.show.result_step import StoredFit
from spectrafit.show.spec import FigureSpec
from spectrafit.steps import TextView, VerdictView
from spectrafit.steps.files import FileContents
from spectrafit.synthetic.spec import SyntheticSignal

__all__ = [
    "FIELD_VIEW_TYPES",
    "MAX_ROWS",
    "field_view",
    "figure_view",
    "fit_view",
    "hdf5_explain_view",
    "report_view",
    "results_table_view",
    "uncertainty_view",
]

MAX_ROWS: Final = 40
"""Most rows a view shows; a last row counts the rest."""

_MAX_DEPTH: Final = 2
_BOUNDED_ROWS: Final = PLAIN_LINES - 1
"""Rows of a result view: with its title they fill `PLAIN_LINES` lines."""
_INLINE_VALUES: Final = 6
_INLINE_MODELS: Final = 3
_TEXT_LENGTH: Final = 80
_GENERATED_NAME: Final = re.compile(
    r"\A(?P<stem>(?:[^/]*/)*(?:verify|longhand)-)[0-9a-f]{12}(?P<suffix>\.(?:py|ipynb))\Z"
)

FIELD_VIEW_TYPES: Final[tuple[type[BaseModel], ...]] = (
    ReadSignals,
    CommitCandidate,
    DatasetRevisions,
    Collection,
    ProjectCollections,
    Snapshot,
    DocumentSearch,
    PrepPreview,
    ReportedPreview,
    SeedProposal,
    FitModel,
    ExpressionReport,
    ConsistencyAudit,
    LonghandText,
    TextView,
    ProposalPlan,
    DiscardPlan,
    ActionPlan,
    RejectPlan,
    UndoPlan,
    Supersession,
    RunStates,
    ReplayPlan,
    RegisteredClaim,
    ClaimVerdict,
    SyntheticSignal,
    VerdictView,
)
"""The step outputs shown by `field_view`; each parametrisation of `ReportedPreview` too."""


def _capped(
    rows: list[Row], kept: list[Row] | None = None, limit: int = MAX_ROWS
) -> tuple[Row, ...]:
    """Keep at most ``limit`` rows; a cut row then counts what was left out.

    The ``kept`` rows (the warnings) are never cut: they follow the shortened
    ``rows``, so a long parameter list cannot hide a warning.

    Args:
        rows (list[Row]): The rows that may be shortened.
        kept (list[Row] | None): Rows always shown after them; None for none.
        limit (int): Most rows shown; a view with a line limit leaves one line for its title.

    Returns:
        tuple[Row, ...]: The rows shown.
    """
    tail = kept or []
    room = max(limit - len(tail), 1)
    if len(rows) <= room:
        return (*rows, *tail)
    hidden = len(rows) - room + 1
    return (*rows[: room - 1], Row(label="", text=f"… {hidden} more rows"), *tail)


def _short(text: str) -> str:
    """Shorten a text to its first line and `_TEXT_LENGTH` characters, marking a cut.

    Ids are hidden first: a cut through an id would leave a part that no later step knows.

    Args:
        text (str): The text.

    Returns:
        str: The text, or its start and ``…``.
    """
    shown = hide_ids(text)
    first = shown.split("\n", 1)[0]
    if first == shown and len(shown) <= _TEXT_LENGTH:
        return shown
    return first[: _TEXT_LENGTH - 1] + "…"


def _shown_text(value: str) -> str:
    """Write a text field: an id hidden whole, a generated file name without its digest tail.

    A field holding exactly one id (`is_identifier`, e.g. a ``ContentHash``) shows `HIDDEN`.
    A file name SpectraFit made from a content id, ``verify-<12 hex>`` or
    ``longhand-<12 hex>`` with ``.py`` or ``.ipynb``, optionally under a folder, shows the
    tail as `HIDDEN`: the 12 hex digits are the start of a digest (``_NAME_TAIL`` and
    ``_STEM_TAIL``), not a name. Every other text, a user's file name with a hex run among
    them, is shown as given, shortened by `_short`.

    Args:
        value (str): The field value.

    Returns:
        str: The text.
    """
    if is_identifier(value):
        return HIDDEN
    return _short(_GENERATED_NAME.sub(rf"\g<stem>{HIDDEN}\g<suffix>", value))


def _number_like(value: object) -> str | None:
    """Write None, a truth value or a number; numbers go through `number_text`.

    Args:
        value (object): A field value.

    Returns:
        str | None: The text; None for any other value.
    """
    text: str | None = None
    match value:
        case None:
            text = "none"
        case bool():
            text = "yes" if value else "no"
        case int():
            text = str(value)
        case float():
            text = number_text(value)
        case _:
            pass
    return text


def _scalar(value: object) -> str | None:
    """Write a value that fits on one line, or say that it does not.

    Args:
        value (object): A field value.

    Returns:
        str | None: The text; None for a model, a collection or an array.
    """
    text = _number_like(value)
    match value:
        case enum.Enum():
            text = _short(str(value.value))
        case str():
            text = _shown_text(value)
        case bytes():
            text = f"{len(value)} bytes"
        case PurePath() | dt.date() | dt.time():
            text = str(value)
        case _:
            pass
    return text


def _sequence_rows(label: str, values: tuple[object, ...] | list[object], depth: int) -> list[Row]:
    """Show a tuple or list: short scalar runs inline, a few models in full, the rest counted.

    Args:
        label (str): The field name.
        values (tuple[object, ...] | list[object]): The items.
        depth (int): The depth of the field's row.

    Returns:
        list[Row]: The field's row and, for a few models, theirs.
    """
    if not values:
        return [Row(label=label, text="none", depth=depth)]
    texts = [_scalar(value) for value in values]
    if all(text is not None for text in texts):
        shown = ", ".join(text for text in texts if text is not None)
        if len(values) <= _INLINE_VALUES and len(shown) <= _TEXT_LENGTH:
            return [Row(label=label, text=shown, depth=depth)]
        return [Row(label=label, text=f"{len(values)} values", depth=depth)]
    models = [value for value in values if isinstance(value, BaseModel)]
    if len(models) != len(values):
        return [Row(label=label, text=f"{len(values)} items", depth=depth)]
    names = sorted({type(model).__name__ for model in models})
    head = Row(label=label, text=f"{len(models)} \u00d7 {', '.join(names)}", depth=depth)
    rows: list[Row] = [head]
    if len(models) <= _INLINE_MODELS and depth < _MAX_DEPTH:
        for position, model in enumerate(models, start=1):
            rows += _value_rows(f"#{position}", model, depth + 1)
    return rows


def _counted(value: object) -> str:
    """Write a value that is no scalar, model or sequence by its size or its type name.

    Args:
        value (object): A field value.

    Returns:
        str: ``<n> values`` for an array, ``<n> entries`` for a mapping, else the type name.
    """
    if isinstance(value, np.ndarray):
        return f"{value.size} values"
    if isinstance(value, Mapping):
        return f"{len(value)} entries"
    return type(value).__name__


def _value_rows(label: str, value: object, depth: int) -> list[Row]:
    """Show one field: a scalar inline, a model by its fields down to depth 2, the rest counted.

    Args:
        label (str): The field name.
        value (object): The field value.
        depth (int): The depth of the field's row.

    Returns:
        list[Row]: The field's row and those of a nested model or a few listed models.
    """
    text = _scalar(value)
    rows: list[Row] = []
    if text is not None:
        rows.append(Row(label=label, text=text, depth=depth))
    elif isinstance(value, BaseModel):
        rows.append(Row(label=label, text=type(value).__name__, depth=depth))
        if depth < _MAX_DEPTH:
            rows += _model_rows(value, depth + 1)
    elif isinstance(value, tuple | list):
        rows += _sequence_rows(label, value, depth)
    else:
        rows.append(Row(label=label, text=_counted(value), depth=depth))
    return rows


def _model_rows(model: BaseModel, depth: int) -> list[Row]:
    """Show every declared field of a model, in declaration order.

    Args:
        model (BaseModel): The model.
        depth (int): The depth of its fields' rows.

    Returns:
        list[Row]: The rows of all fields.
    """
    rows: list[Row] = []
    for name in type(model).model_fields:
        rows += _value_rows(name, getattr(model, name), depth)
    return rows


def field_view(model: BaseModel) -> View:
    """Show any model by its fields: the view of a step output without a view of its own.

    A scalar is one row; numbers go through `number_text`. A nested model shows its fields
    down to depth 2, a run of at most six scalars is shown inline, at most three models in
    full, and anything longer by its count; at most `MAX_ROWS` rows are shown.

    Args:
        model (BaseModel): The model.

    Returns:
        View: Its type name as title and one row per field.
    """
    return View(title=type(model).__name__, rows=_capped(_model_rows(model, 0)))


def read_signals_view(read: ReadSignals) -> View:
    """Show what a read stored by its fields, then its warnings, which are never cut or shortened.

    Args:
        read (ReadSignals): The signals of one file and, if the type was detected and the file
            could be another format, the warning that says so, and the one on an axis
            that looks like the wrong column.

    Returns:
        View: One row per field but the warnings; then ``warnings`` with its count and one row
            per warning, its kind and whole message.
    """
    rows: list[Row] = []
    for name in type(read).model_fields:
        if name not in {"warnings", "axis_warnings"}:
            rows += _value_rows(name, getattr(read, name), 0)
    told = (*read.warnings, *read.axis_warnings)
    kept = [Row(label="warnings", text=str(len(told)) if told else "none")]
    kept += [Row(label=w.kind, text=w.message, depth=1) for w in told]
    return View(title=type(read).__name__, rows=_capped(rows, kept), keep=len(kept))


def file_contents_view(planned: FileContents) -> View:
    """Show the files a step wrote by their fields, then its warnings, which are never cut.

    Args:
        planned (FileContents): The files and the warnings: the places of a snapshot whose text
            holds an absolute path, or why a report has no plot.

    Returns:
        View: The file rows, as in `field_view`; each path names its folder already. With a
            warning, then ``warnings`` with its count and one row per warning, its kind and whole
            message.
    """
    rows = _value_rows("files", planned.files, 0)
    if not planned.warnings:
        return View(title=type(planned).__name__, rows=_capped(rows))
    kept = [Row(label="warnings", text=str(len(planned.warnings)))]
    kept += [Row(label=w.kind, text=w.message, depth=1) for w in planned.warnings]
    return View(title=type(planned).__name__, rows=_capped(rows, kept), keep=len(kept))


def poll_result_view(poll: PollResult) -> View:
    """Show what one poll of a watched folder decided, without the files' hashes.

    Args:
        poll (PollResult): The poll.

    Returns:
        View: The number of files as title and one row per file: the action and its reason.
    """
    rows = [Row(label=d.path, text=f"{d.action}: {d.reason}") for d in poll.decisions]
    return View(title=f"Folder poll: {len(rows)} files", rows=_capped(rows))


def _parameter_text(parameter: ParameterUncertainty, unit: str | None) -> str:
    """Write a parameter as ``value ± sigma unit``, or with the reason there is no sigma.

    Args:
        parameter (ParameterUncertainty): The parameter.
        unit (str | None): Its unit; None, empty or the dimensionless ``"1"`` show none, as in
            the report.

    Returns:
        str: The text of `format_value` in the ``plusminus`` style, and the parameters the
            sigma is conditional on, if any.
    """
    shown = None if unit in {None, "", DIMENSIONLESS} else unit
    text = render(format_value(parameter.estimate, parameter.sigma, unit=shown), "plusminus")
    if parameter.conditional_on:
        text += f" (conditional on {', '.join(parameter.conditional_on)})"
    return text


def _verdict_text(verdict: Verdict) -> str:
    """Write a verdict as its status and, if any, its reasons.

    Args:
        verdict (Verdict): The verdict.

    Returns:
        str: E.g. ``defensible`` or ``flagged: rank_deficient``.
    """
    if not verdict.reasons:
        return verdict.status
    return f"{verdict.status}: {', '.join(verdict.reasons)}"


def _parameter_rows(result: UncertaintyResult, units: Mapping[str, str]) -> list[Row]:
    """Show the parameters of an uncertainty result, one row each below a header row.

    Args:
        result (UncertaintyResult): The result.
        units (Mapping[str, str]): The unit of each parameter; a missing one has none.

    Returns:
        list[Row]: The header row and one row per parameter.
    """
    rows = [Row(label="parameters", text=f"{len(result.parameters)}, \u03c3 by {result.method}")]
    robust = {p.name: robust_error(p.name, p.estimate, p.sigma, result) for p in result.parameters}
    rows += [
        Row(
            label=p.name,
            text=with_robust(
                _parameter_text(p, units.get(p.name)),
                robust_text(p.estimate, robust[p.name], units.get(p.name, "")),
            ),
            depth=1,
        )
        for p in result.parameters
    ]
    return rows + _robust_note(shown=any(entry is not None for entry in robust.values()))


def _robust_note(*, shown: bool) -> list[Row]:
    """Say once below the parameters what their robust errors do not repair.

    Args:
        shown (bool): Whether the parameters carry a robust error.

    Returns:
        list[Row]: One row; empty for data with a sigma.
    """
    return [Row(label=ROBUST_LABEL, text=ROBUST_NOTE, depth=1)] if shown else []


def _marked(text: str, conditional_on: tuple[str, ...]) -> str:
    """Append the parameters a sigma is conditional on to the text of a derived quantity.

    Args:
        text (str): The quantity's text, its value with sigma or with the reason there is none.
        conditional_on (tuple[str, ...]): The parameters held at a bound; empty for none.

    Returns:
        str: The text, then ``(conditional on ...)`` if the sigma is conditional.
    """
    if not conditional_on:
        return text
    return f"{text} (conditional on {', '.join(conditional_on)})"


def _derived_text(quantity: DerivedQuantity) -> str:
    """Write a derived quantity with `derived_text` and the parameters its sigma is conditional on.

    Args:
        quantity (DerivedQuantity): The quantity.

    Returns:
        str: The text, then ``(conditional on ...)`` if the sigma is conditional.
    """
    return _marked(derived_text(quantity), quantity.conditional_on)


def _sigma_label(sigmas: Iterable[Uncertainty]) -> str:
    """Name the methods of the shown sigmas and how many each gave, for a header row.

    The label comes from each `Sigma`'s own ``method``, so a profile-likelihood or T0 sigma is
    never called the engine's; methods are listed in name order, so the text is stable.

    Args:
        sigmas (Iterable[Uncertainty]): The sigma or reason of each entry below the header.

    Returns:
        str: The Greek sigma, ``by``, then ``<method> for <count>`` per method joined by
            ``, ``; ``no`` and the Greek sigma when no entry has a sigma.
    """
    counts = Counter(sigma.method for sigma in sigmas if isinstance(sigma, Sigma))
    if not counts:
        return "no \u03c3"
    return "\u03c3 by " + ", ".join(f"{name} for {n}" for name, n in sorted(counts.items()))


def _derived_block(entries: Sequence[tuple[str, Uncertainty, str]]) -> list[Row]:
    """Show derived quantities, one row each below a header row counting their sigmas by method.

    The one block the fit view and the report view share, so both state the same count and
    show each quantity's reason or mark the same way.

    Args:
        entries (Sequence[tuple[str, Uncertainty, str]]): Name, sigma and shown text of each
            quantity, in order.

    Returns:
        list[Row]: The header row and one row per quantity; empty without quantities.
    """
    if not entries:
        return []
    method = _sigma_label(sigma for _, sigma, _ in entries)
    rows = [Row(label="derived", text=f"{len(entries)}, {method}")]
    rows += [Row(label=name, text=text, depth=1) for name, _, text in entries]
    return rows


def _derived_rows(result: FitResult | JointFitResult) -> list[Row]:
    """Show the height, area and FWHM of the peaks of a fit (`_derived_block`).

    Args:
        result (FitResult | JointFitResult): The fit.

    Returns:
        list[Row]: The header row and one row per quantity; empty without derived quantities.
    """
    return _derived_block([(d.name, d.sigma, _derived_text(d)) for d in result.derived])


def _report_derived_rows(report: Report) -> list[Row]:
    """Show the derived quantities of a report with the report's own texts (`_derived_block`).

    Args:
        report (Report): The report.

    Returns:
        list[Row]: The header row and one row per derived row of the report; empty without.
    """
    entries = [(r.name, r.sigma, _marked(r.text, r.conditional_on)) for r in report.derived]
    return _derived_block(entries)


def _fit_parameter_rows(result: FitResult | JointFitResult) -> list[Row]:
    """Show the parameters of a fit as its sigma policy decides them, below a header row.

    The text is `parameter_text`, the one the report shows: the sigma the fit's policy shows
    (`FitResult.sigmas`), the reason where it shows none (for a tied parameter what it
    follows), and the conditional mark; then the labelled robust error for data without a sigma,
    and how strongly the parameter depends on the others. After the intercept of a linear background
    stands its level at the middle of the data (`levels_beside`).

    Args:
        result (FitResult | JointFitResult): The fit.

    Returns:
        list[Row]: The header row, one row per parameter, model order, and one per level.
    """
    units, tied = result.parameter_units, tied_parameters(result)
    method = _sigma_label(entry.sigma for entry in result.sigmas.parameters)
    rows = [Row(label="parameters", text=f"{len(result.outcome.parameters)}, {method}")]
    levels = levels_beside(result)
    for p, entry in zip(result.outcome.parameters, parameter_dependencies(result), strict=True):
        decided, unit, follows = result.sigmas.of(p.name), units.get(p.name, ""), tied.get(p.name)
        text = with_robust(
            parameter_text(p.value, decided, unit, tied_to=follows),
            robust_text(p.value, decided.robust, unit, tied_to=follows),
        )
        depends = dependency_text(entry, tied_to=follows)
        rows.append(Row(label=p.name, text=with_dependency(text, depends), depth=1))
        rows += [Row(label=label, text=level, depth=1) for label, level in levels.get(p.name, [])]
    shown = any(entry.robust is not None for entry in result.sigmas.parameters)
    return [*rows, *_robust_note(shown=shown)]


def claim_ledger_view(ledger: ClaimLedger) -> View:
    """Show the claim ledger as the CLI does, the negative result of each losing claim included.

    Args:
        ledger (ClaimLedger): The ledger.

    Returns:
        View: One row per line of `ClaimLedger.lines`, then the warnings, which are never cut.
    """
    rows = [
        Row(label="", text=line.strip(), depth=1 if line.startswith(" ") else 0)
        for line in ledger.lines()
    ]
    kept = [Row(label="warning", text=line) for line in ledger.warnings()]
    return View(title="ClaimLedger", rows=_capped(rows, kept))


def stored_fit_view(shown: StoredFit) -> View:
    """Show a stored result: which one it is, then the view of the fit that makes it.

    Args:
        shown (StoredFit): The stored result.

    Returns:
        View: The lines of `StoredFit.lines`, then the rows of the fit's own view. A model read
            from JSON holds no fit and says so.
    """
    head = tuple(Row(label="", text=_short(line)) for line in shown.lines())
    if shown.fit is None:
        missing = Row(label="fit", text="not part of the JSON; read the result with sf.result")
        return View(title="StoredFit", rows=(*head, missing))
    inner = (
        joint_fit_view(shown.fit) if isinstance(shown.fit, JointFitResult) else fit_view(shown.fit)
    )
    return inner.model_copy(update={"title": "StoredFit", "rows": (*head, *inner.rows)})


def _goodness_row(chi2: float | None, deviance: float | None) -> Row:
    """Write the goodness of a fit: its chi-square, or the deviance of a Poisson fit.

    Args:
        chi2 (float | None): The chi-square.
        deviance (float | None): The deviance, given where there is no chi-square.

    Returns:
        Row: One row.
    """
    if chi2 is not None or deviance is None:
        return Row(label="χ²", text="not available" if chi2 is None else number_text(chi2))
    return Row(label="deviance", text=number_text(deviance))


def _at_rest_row(unseen: tuple[UnseenShape, ...], names: list[str], *, passed: bool) -> Row:
    """Say whether a fit ended at rest, and which shape parameters were not checked.

    Args:
        unseen (tuple[UnseenShape, ...]): The shapes the data do not see.
        names (list[str]): The qualified parameters of the fit.
        passed (bool): Whether the stationarity check passed.

    Returns:
        Row: ``yes`` or ``no``, then the sentences of `unseen_text`, if any.
    """
    told = unseen_text(unseen, names)
    verdict = "yes" if passed else "no"
    return Row(label="at rest here", text=f"{verdict}. {told}" if told else verdict)


def _fit_head(result: FitResult | JointFitResult) -> list[Row]:
    """Show how a fit ended: engine, convergence, stationarity, goodness and verdict.

    Args:
        result (FitResult | JointFitResult): The fit.

    Returns:
        list[Row]: Six rows. The convergence of a fit that stopped on a plateau is not
            confirmed, also where the engine reports success.
    """
    outcome, check = result.outcome, result.stationarity
    plateau = any(isinstance(warning, PlateauWarning) for warning in result.warnings)
    unsure = "not confirmed" if plateau else "yes"
    converged = unsure if outcome.success else "no"
    told = reworded(result)
    return [
        Row(label="engine", text=_short(f"{outcome.engine.name} {outcome.engine.version}")),
        Row(
            label="converged",
            text=f"{converged}: {'stopped on a plateau, ' if plateau else ''}"
            f"{_short(outcome.message) if told is None else hide_ids(told)}",
        ),
        _at_rest_row(
            unseen_shapes(check), [rule.name for rule in check.rules], passed=check.passed
        ),
        _goodness_row(check.chi2, check.deviance),
        Row(label="dof", text=str(outcome.dof)),
        Row(label="verdict", text=_verdict_text(result.uncertainty.verdict)),
    ]


def _warning_rows(warnings: Iterable[FitWarning]) -> list[Row]:
    """Show the warnings a fit result holds.

    Args:
        warnings (Iterable[FitWarning]): The warnings.

    Returns:
        list[Row]: One row per warning, in order.
    """
    return [
        Row(label=w.kind, text=w.text if isinstance(w, EngineWarning) else w.message, depth=1)
        for w in warnings
    ]


def joint_fit_view(result: JointFitResult) -> View:
    """Show a joint fit as `fit_view` shows a single one, with one row for each spectrum.

    A spectrum is named by its place, the ``s<place>`` its own parameters carry. The T0
    reasons are in the verdict's row.

    Args:
        result (JointFitResult): The fit.

    Returns:
        View: The fit's rows; a spectrum whose residuals were not tested says so.
    """
    noise = result.noise_model
    rows = _fit_head(result)
    if noise is not None:
        rows.append(Row(label="noise model", text=noise))
    rows.append(Row(label="spectra", text=str(len(result.spectra))))
    kept: list[Row] = []
    for place, spectrum in enumerate(result.spectra):
        level = spectrum.noise_level
        text = f"{spectrum.n_points} points, RSS {number_text(spectrum.rss)}"
        own = "" if level is None else f", noise {number_text(level)}"
        rows.append(Row(label=f"s{place}", text=text + own, depth=1))
        untested = untested_text(spectrum.residual_correlation)
        if untested is not None:
            kept.append(Row(label=f"residual correlation s{place}", text=untested))
    rows += [*_fit_parameter_rows(result), *_derived_rows(result)]
    kept += _other_starts_rows(start_check_text(result))
    warnings = [*_warning_rows(result.warnings), *_width_rows(result)]
    kept += [Row(label="warnings", text=str(len(warnings)) if warnings else "none"), *warnings]
    return View(title="JointFitResult", rows=_capped(rows, kept))


def _other_starts_rows(told: str | None) -> list[Row]:
    return [] if told is None else [Row(label="other starts", text=told)]


def _width_rows(result: FitResult | JointFitResult) -> list[Row]:
    """Give the rows on widths at or below zero and on a better start, not in ``warnings``.

    Args:
        result (FitResult | JointFitResult): The fit.

    Returns:
        list[Row]: The ``nonpositive_width`` and the ``better_start_found`` of
            ``shown_warnings``; none without one.
    """
    return [
        Row(label=w.kind, text=w.message, depth=1)
        for w in result.shown_warnings
        if w.kind in {"nonpositive_width", BETTER_START_FOUND}
    ]


def fit_view(result: FitResult) -> View:
    """Show a fit: convergence, stationarity, verdict, parameters and derived quantities, warnings.

    A fit whose residuals were not tested for correlation says so: without the row a
    skipped test would look like one that found nothing. The warnings are the result's own
    and the ``nonpositive_width`` and ``better_start_found`` of `FitResult.shown_warnings`; the
    T0 reasons shown there too are in the verdict's row.

    Args:
        result (FitResult): The fit.

    Returns:
        View: The fit's rows; never its ``result_id``, which is no text for a reader.
    """
    rows = [*_fit_head(result), *_fit_parameter_rows(result), *_derived_rows(result)]
    notes = fit_profile_notes(result)
    untested = untested_text(result.residual_correlation)
    kept = [Row(label="profile intervals", text="")] if notes.intervals else []
    kept += [Row(label=name, text=text, depth=1) for name, text in notes.intervals]
    kept += [] if untested is None else [Row(label="residual correlation", text=untested)]
    kept += _other_starts_rows(start_check_text(result))
    warnings = [*_warning_rows(result.warnings), *_width_rows(result)]
    kept += [Row(label="warnings", text=str(len(warnings)) if warnings else "none"), *warnings]
    if notes.next_step is not None:
        kept.append(Row(label="next", text=notes.next_step))
    return View(
        title="FitResult",
        rows=_capped(rows, kept, limit=_BOUNDED_ROWS),
        keep=len(kept),
        bounded=True,
    )


def uncertainty_view(result: UncertaintyResult) -> View:
    """Show an uncertainty result: its method, its verdict and each parameter with sigma.

    Args:
        result (UncertaintyResult): The result.

    Returns:
        View: The rows, parameters without units (the result carries none).
    """
    rows = [Row(label="verdict", text=_verdict_text(result.verdict))]
    rows += _parameter_rows(result, {})
    return View(title="UncertaintyResult", rows=_capped(rows, limit=_BOUNDED_ROWS), bounded=True)


def _item_rows(row: BatchRow) -> list[Row]:
    """Show one item of a batch: status, reason and stationarity check, then derived quantities.

    Args:
        row (BatchRow): The item's row.

    Returns:
        list[Row]: The item's row, then one row per derived quantity of its result, with the
            text the fit view shows (`_derived_text`); none without a result.
    """
    text = row.status if row.reason is None else f"{row.status}: {_short(row.reason)}"
    rows = [Row(label=row.label, text=f"{text}; {row.at_rest_text()}")]
    if row.result is not None:
        rows += [Row(label=d.name, text=_derived_text(d), depth=1) for d in row.result.derived]
    return rows


def results_table_view(table: ResultsTable) -> View:
    """Show a batch: how many items, how many of each status, each item and its derived numbers.

    Args:
        table (ResultsTable): The batch.

    Returns:
        View: The number of items, one row per status count, that no fit of a series is repeated
            from other start values, then per item its status with its reason, if any, and
            the height, area and FWHM of its peaks below it (`_item_rows`).
    """
    counts: dict[str, int] = {}
    for row in table.rows:
        counts[row.status] = counts.get(row.status, 0) + 1
    rows = [Row(label="items", text=str(len(table.rows)))]
    rows += [
        Row(label=status, text=str(count), depth=1) for status, count in sorted(counts.items())
    ]
    rows += _other_starts_rows(SINGLE_FITS_ONLY)
    rows += [item for row in table.rows for item in _item_rows(row)]
    return View(title="ResultsTable", rows=_capped(rows, limit=_BOUNDED_ROWS), bounded=True)


def report_view(report: Report) -> View:
    """Show a report: parameters, derived quantities and conditions as written, fit, warnings.

    The parameter and condition texts are the report's own, made by `format_value` when it was
    built; the statistics shown here go through `number_text`.

    Args:
        report (Report): The report.

    Returns:
        View: The report's title and its rows.
    """
    statistics = report.statistics
    rows = [Row(label="parameters", text=str(len(report.parameters)))]
    rows += [Row(label=row.name, text=row.line, depth=1) for row in report.parameters]
    rows += _robust_note(shown=any(row.robust is not None for row in report.parameters))
    rows += _report_derived_rows(report)
    if report.conditions:
        rows.append(Row(label="conditions", text=str(len(report.conditions))))
        rows += [Row(label=row.name, text=row.text, depth=1) for row in report.conditions]
    rows += [
        Row(
            label="converged",
            text=f"{'yes' if statistics.success else 'no'}: {_short(statistics.message)}",
        ),
        _at_rest_row(
            statistics.unseen,
            [row.name for row in report.parameters if row.vary],
            passed=statistics.stationarity_passed,
        ),
        Row(label="sum of squares", text=number_text(statistics.rss))
        if statistics.without_errors()
        else _goodness_row(statistics.chi2, statistics.deviance),
        Row(label="dof", text=str(statistics.dof)),
        Row(label="residual flags", text=", ".join(report.residual_diagnostics.flags) or "none"),
    ]
    kept = _other_starts_rows(report.other_starts)
    kept += [Row(label="warnings", text=str(len(report.warnings)) if report.warnings else "none")]
    kept += [Row(label=w.kind, text=w.message, depth=1) for w in report.warnings]
    return View(
        title=f"Report: {report.title}",
        rows=_capped(rows, kept, limit=_BOUNDED_ROWS),
        keep=len(kept),
        bounded=True,
    )


def _widget_rows() -> tuple[Row, ...]:
    """Say why the interactive figure widget cannot be had, if it cannot.

    Returns:
        tuple[Row, ...]: One row with the reason when anywidget cannot be imported; else none.
    """
    try:
        importlib.import_module("spectrafit.show.widget")
    except ImportError as error:
        reason = f"not available, the static figure is shown: anywidget does not import ({error})"
        return (Row(label="widget", text=reason),)
    return ()


def figure_view(spec: FigureSpec) -> View:
    """Show a figure: the SVG the matplotlib renderer draws, and its size and panels as text.

    Args:
        spec (FigureSpec): The figure.

    Returns:
        View: The figure's description as title, its size and panel count, and its SVG; where
            the widget does not import, one row says so.
    """
    size = f"{number_text(spec.width_mm, 'mm')} \u00d7 {number_text(spec.height_mm, 'mm')}"
    rows = (
        Row(label="size", text=size),
        Row(label="panels", text=str(len(spec.panels))),
        Row(label="target", text=f"{spec.target_id} {spec.target_version}"),
        *_widget_rows(),
    )
    svg = draw(spec, "svg").decode("utf-8")
    return View(title=f"Figure: {spec.description}", rows=rows, svg=svg, bounded=True)


def _shape_text(shape: tuple[int, ...]) -> str:
    """Write a shape as its extents joined by a multiplication sign, or ``scalar`` for none.

    Args:
        shape (tuple[int, ...]): The shape.

    Returns:
        str: The text: the extents of a 4-by-3 array with the sign between them.
    """
    return " \u00d7 ".join(str(extent) for extent in shape) if shape else "scalar"


def _signal_rows(signal: NexusSignal) -> list[Row]:
    """Show one NXdata signal: its dataset, shape and dtype, then the axis of each dimension.

    Args:
        signal (NexusSignal): The signal.

    Returns:
        list[Row]: The signal row and its axes row; a dimension without an axis shows ``none``.
    """
    axes = ", ".join("none" if axis is None else axis for axis in signal.axes)
    return [
        Row(label="signal", text=f"{signal.signal} {_shape_text(signal.shape)} {signal.dtype}"),
        Row(label="axes", text=axes or "none", depth=1),
    ]


def _node_text(node: Hdf5Node) -> str:
    """Describe one node on a line: its kind and what it holds or points to.

    Args:
        node (Hdf5Node): The node.

    Returns:
        str: The kind, then the NX_class, shape, dtype, compression, link target, first path
            and preview where the node has them.
    """
    parts: list[str] = [node.kind]
    if node.nx_class is not None:
        parts.append(node.nx_class)
    if node.shape is not None:
        parts.append(_shape_text(node.shape))
    if node.dtype is not None:
        parts.append(node.dtype)
    if node.compression is not None:
        parts.append(node.compression)
    if node.target is not None:
        parts.append(f"\u2192 {node.target}")
    if node.same_as is not None:
        parts.append(f"same as {node.same_as}")
    if node.preview is not None:
        parts.append(f"[{', '.join(node.preview)}]")
    return _short(" ".join(parts))


def _node_rows(node: Hdf5Node) -> list[Row]:
    """Show one node by its path, then each attribute one level deeper.

    Args:
        node (Hdf5Node): The node.

    Returns:
        list[Row]: The node row and one row per attribute.
    """
    rows = [Row(label=node.path, text=_node_text(node))]
    rows += [Row(label=item.name, text=_short(item.value), depth=1) for item in node.attributes]
    return rows


def hdf5_explain_view(explained: Hdf5Explain) -> View:
    """Show an HDF5 or NeXus file: its size, its NXdata signals, then its tree.

    The content hash of the file is for the store, so it is not shown; every text
    read from the file is shown as text and escaped by the HTML layout.

    Args:
        explained (Hdf5Explain): What `data_explain` found.

    Returns:
        View: The node and signal counts as title, the size, one block per signal and one row
            per node with its attributes below it.
    """
    rows = [Row(label="size", text=f"{explained.n_bytes} bytes")]
    for signal in explained.signals:
        rows += _signal_rows(signal)
    for node in explained.nodes:
        rows += _node_rows(node)
    title = f"HDF5 file: {len(explained.nodes)} nodes, {len(explained.signals)} NXdata signals"
    return View(title=title, rows=_capped(rows))


def _register() -> None:
    """Register the views of this module."""
    for model_type in FIELD_VIEW_TYPES:
        register_view(model_type, field_view)
    register_view(ReadSignals, read_signals_view)
    register_view(FileContents, file_contents_view)
    register_view(PollResult, poll_result_view)
    register_view(ClaimLedger, claim_ledger_view)
    register_view(FitResult, fit_view)
    register_view(JointFitResult, joint_fit_view)
    register_view(StoredFit, stored_fit_view)
    register_view(UncertaintyResult, uncertainty_view)
    register_view(ResultsTable, results_table_view)
    register_view(Report, report_view)
    register_view(FigureSpec, figure_view)
    register_view(Hdf5Explain, hdf5_explain_view)


_register()
