"""Render a report in four formats that carry the same facts.

Markdown, HTML, notebook and JSON are laid out from one list of tables, so they differ only in
presentation. A fitted value shows only `ParameterRow.text`; the renderers never format a
fitted float. Statistics floats show ``repr`` (full precision, no second rounding rule), ints
and flags show ``str``, and a missing number shows ``not available``. The JSON rendering is the
oracle: it keeps every number at full precision and reads back to an equal `Report`. There is
no LaTeX renderer in 2.0.

The figures of a report stand below its title. HTML and the notebook hold the pictures themselves;
Markdown links to the files that `write_bundle` puts beside it (`figure_file`). A report without
figures has no such section.
"""

import base64
import html
import re
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.assess.audit import ConsistencyAudit
from spectrafit.assess.lenses.filter_response import FilterResponse
from spectrafit.assess.lenses.residuals import ResidualDiagnostics
from spectrafit.fitting.sigma_policy import ROBUST_NOTE
from spectrafit.fitting.types import ROBUST_LABEL
from spectrafit.report._style import document_css, fragment_css
from spectrafit.report.model import MethodValidation, Report
from spectrafit.report.numbers import split_unit
from spectrafit.schema.strict_json import strict_json
from spectrafit.show.spec import FigureSpec

type ReportFormat = Literal["markdown", "html", "notebook", "json"]
"""The formats a report renders to."""

type Scalar = str | int | float | bool | None
"""A statistics or provenance value as the model holds it."""

NOT_AVAILABLE: Final = "not available"
"""What a human rendering shows for a missing number."""

_DEPENDENCY: Final = "dependency"
_NO_BOUND: Final = "none"
_NO_FLAGS: Final = "none"
_NO_METHOD: Final = "none"
_RECOVERY_SIGMA: Final = "scatter of the replicates only, without the uncertainty of the line"
_MARKDOWN_SPECIAL: Final = "\\`*[]<>|&#~$"
_MARKDOWN_ESCAPES: Final = {ord(c): "\\" + c for c in _MARKDOWN_SPECIAL}
_EDGE_UNDERSCORE: Final = re.compile(r"(?<![^\W_])_|_(?![^\W_])")
_REPORT_CLASS: Final = "sf-report"
_FIGURES: Final = "Figures"
"""Heading of the section with the pictures."""

_LEADS: Final = MappingProxyType(
    {
        "Warnings": "Read these before you use the numbers below.",
        "Data and model": "The data files, and the line shape of each component of the model.",
        "Parameters": (
            "Each parameter of the model with its standard error, or the reason why it has none."
        ),
        "Derived quantities": "Quantities that are calculated from the parameters.",
        "Conditions": "The conditions of the measurement that are stored with the data.",
        "Notes": "The notes that are stored with the data, word for word.",
        "Statistics": "How well the model describes the data, and how the fit ended.",
        "Residual diagnostics": (
            "Whether the residuals, data minus model, look like noise: tests of their "
            "distribution and of their correlation along the axis."
        ),
        "Residual Q-Q": (
            "The residuals in order of size beside what a normal distribution gives; equal "
            "columns mean normally distributed residuals."
        ),
        "Filter response": "A filter that was applied to the data before the fit.",
        "Filter magnitude": (
            "How much of each frequency the filter lets through: 1 is all of it, 0 is nothing."
        ),
        "Method validation": "What the validation of the method rests on.",
        "Validation characteristics": "The results of the validation of the method.",
        "Consistency audit": (
            "Whether the fits that are compared were made in the same way; a single fit has "
            "nothing to compare."
        ),
        "Method breaks": "Where two fits that are compared were made in a different way.",
        "Audit notes": "What the audit could not judge fully.",
        "Provenance": "The fit this report is about, and the versions of the programs.",
        "Metadata": "The version of the report format, and where the report was asked for.",
    }
)
"""One sentence for the reader above each table, by the heading without the number of a step."""


class _Table(BaseModel):
    """One table of the report: the same cells in every format.

    Attributes:
        title (str): Section heading.
        columns (tuple[str, ...]): Column names.
        rows (tuple[tuple[str, ...], ...]): Cell text, one tuple per row.
        empty (str): Sentence shown instead of the table when there are no rows.
        texts (tuple[tuple[str, str], ...]): Free text shown instead of a table: a label and a
            text that keeps its line breaks, one pair per entry (the notes).
        numeric (tuple[int, ...]): Indices of the columns that hold numbers; the HTML renderings
            mark their cells ``num`` (right-aligned, tabular digits). The cell text is unchanged.
        badges (tuple[int, ...]): Indices of the columns whose body cells are status labels; the
            HTML renderings wrap their text in a ``sf-badge`` span. The cell text is unchanged.
        note (str): One sentence below the table; empty for none.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    empty: str = ""
    texts: tuple[tuple[str, str], ...] = ()
    numeric: tuple[int, ...] = ()
    badges: tuple[int, ...] = ()
    note: str = ""


class _Empty(BaseModel):
    """An empty JSON object, the notebook's metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")


def _no_attachments(attachments: Mapping[str, Mapping[str, str]]) -> bool:
    """Tell whether a cell has no attachments, so its JSON leaves the key out.

    Args:
        attachments (Mapping[str, Mapping[str, str]]): The attachments of a cell.

    Returns:
        bool: True for none.
    """
    return not attachments


class _Cell(BaseModel):
    """A markdown cell of a notebook (nbformat 4).

    Attributes:
        cell_type (Literal['markdown']): The cell type.
        metadata (_Empty): No cell metadata.
        attachments (dict[str, dict[str, str]]): Base64 text by file name and media type, for the
            ``attachment:`` links of the text; left out of the JSON where there are none.
        source (tuple[str, ...]): The cell text, one string per line, line ends kept.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cell_type: Literal["markdown"] = "markdown"
    metadata: _Empty = _Empty()
    attachments: dict[str, dict[str, str]] = Field(default={}, exclude_if=_no_attachments)
    source: tuple[str, ...]


class _Notebook(BaseModel):
    """A Jupyter notebook of markdown cells; minor version 4 needs no cell ids.

    Attributes:
        nbformat (Literal[4]): Major version.
        nbformat_minor (Literal[4]): Minor version.
        metadata (_Empty): No notebook metadata.
        cells (tuple[_Cell, ...]): The cells.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    nbformat: Literal[4] = 4
    nbformat_minor: Literal[4] = 4
    metadata: _Empty = _Empty()
    cells: tuple[_Cell, ...]


def _scalar(value: Scalar) -> str:
    """Write a statistics or provenance value; the one rule of every human rendering.

    Args:
        value (Scalar): A float, an int, a flag, text or None.

    Returns:
        str: ``repr`` of a float, ``str`` of anything else, ``not available`` for None.
    """
    if value is None:
        return NOT_AVAILABLE
    return repr(value) if isinstance(value, float) else str(value)


def _fields(model: BaseModel, unset: frozenset[str] = frozenset()) -> tuple[tuple[str, str], ...]:
    """List the fields of a model as name and text, in model order.

    Args:
        model (BaseModel): A statistics or provenance model.
        unset (frozenset[str]): Fields to leave out.

    Returns:
        tuple[tuple[str, str], ...]: One pair per field.
    """
    return tuple((name, _scalar(value)) for name, value in model if name not in unset)


def residual_rows(section: ResidualDiagnostics) -> tuple[tuple[str, str], ...]:
    """List the residual section as field and text, the same rows in every human rendering.

    Args:
        section (ResidualDiagnostics): The section.

    Returns:
        tuple[tuple[str, str], ...]: Status, reason, scaling, points, the statistics (``not
            available`` where there are none), the Q-Q deviation, the threshold set and the
            flags (``none`` when no flag is raised).
    """
    normality, late = section.normality, section.autocorrelation
    levels = section.thresholds
    values: tuple[tuple[str, Scalar], ...] = (
        ("status", section.status),
        ("reason", section.reason),
        ("normalised", section.normalised),
        ("n_points", section.n_points),
        ("normality_test", "jarque_bera"),
        ("normality_statistic", None if normality is None else normality.statistic),
        ("normality_p_value", None if normality is None else normality.p_value),
        ("skewness", None if normality is None else normality.skewness),
        ("excess_kurtosis", None if normality is None else normality.excess_kurtosis),
        ("autocorrelation_test", "ljung_box"),
        ("autocorrelation_lags", None if late is None else late.lags),
        ("autocorrelation_lag1", None if late is None else late.lag1),
        ("autocorrelation_statistic", None if late is None else late.statistic),
        ("autocorrelation_p_value", None if late is None else late.p_value),
        ("qq_max_deviation", section.qq_max_deviation),
        ("thresholds_version", levels.version),
        ("normality_alpha", levels.normality_alpha),
        ("autocorrelation_alpha", levels.autocorrelation_alpha),
        ("max_lags", levels.max_lags),
        ("thresholds_status", levels.status),
        ("flags", ", ".join(section.flags) or _NO_FLAGS),
    )
    return tuple((name, _scalar(value)) for name, value in values)


def _residual_tables(section: ResidualDiagnostics) -> tuple[_Table, ...]:
    """Lay out the residual section: its fields, then its Q-Q pairs as a table.

    Args:
        section (ResidualDiagnostics): The section.

    Returns:
        tuple[_Table, ...]: ``Residual diagnostics`` and ``Residual Q-Q``; the Q-Q table shows a
            sentence instead of rows when the section is not available.
    """
    return (
        _Table(
            title="Residual diagnostics", columns=("field", "value"), rows=residual_rows(section)
        ),
        _Table(
            title="Residual Q-Q",
            columns=("theoretical", "sample"),
            rows=tuple((_scalar(pair.theoretical), _scalar(pair.sample)) for pair in section.qq),
            numeric=(0, 1),
            empty="No Q-Q pairs: the residuals are not available.",
        ),
    )


def filter_rows(section: FilterResponse) -> tuple[tuple[str, str], ...]:
    """List a filter response's description as field and text, the same in every rendering.

    Args:
        section (FilterResponse): The section.

    Returns:
        tuple[tuple[str, str], ...]: Step, filter, form, coefficient count, phase, scope, grid
            points, axis step and frequency unit.
    """
    response = section.response
    count = len(response.sections) if response.form == "sos" else len(response.b)
    values: tuple[tuple[str, Scalar], ...] = (
        ("step_kind", section.step_kind),
        ("method", section.method),
        ("form", response.form),
        ("coefficients", count),
        ("zero_phase", section.zero_phase),
        ("interior_only", section.interior_only),
        ("points", len(section.magnitude)),
        ("step", section.step),
        ("frequency_unit", section.frequency_unit.render()),
    )
    return tuple((name, _scalar(value)) for name, value in values)


def magnitude_rows(section: FilterResponse) -> tuple[tuple[str, str, str], ...]:
    """List a filter response's grid: cycles per sample, axis frequency and ``|H|``.

    Args:
        section (FilterResponse): The section.

    Returns:
        tuple[tuple[str, str, str], ...]: One row per grid point, floats as ``repr``; the axis
            frequency is ``not available`` without an axis step.
    """
    frequency: tuple[float | None, ...] = section.frequency or (None,) * len(section.magnitude)
    return tuple(
        (_scalar(cycles), _scalar(f), _scalar(gain))
        for cycles, f, gain in zip(
            section.cycles_per_sample, frequency, section.magnitude, strict=True
        )
    )


def _filter_tables(sections: tuple[FilterResponse, ...]) -> tuple[_Table, ...]:
    """Lay out the filter responses: per step its description, then its magnitudes.

    Args:
        sections (tuple[FilterResponse, ...]): The sections, possibly none.

    Returns:
        tuple[_Table, ...]: Two tables per section; none for a recipe without a filter.
    """
    tables: list[_Table] = []
    for section in sections:
        tables.append(
            _Table(
                title=f"Filter response, step {section.position}",
                columns=("field", "value"),
                rows=filter_rows(section),
            )
        )
        tables.append(
            _Table(
                title=f"Filter magnitude, step {section.position}",
                columns=("cycles_per_sample", "frequency", "magnitude"),
                rows=magnitude_rows(section),
                numeric=(0, 1, 2),
            )
        )
    return tuple(tables)


def validation_rows(section: MethodValidation) -> tuple[tuple[str, str], ...]:
    """List what a method validation rests on as field and text, the same in every rendering.

    Args:
        section (MethodValidation): The section.

    Returns:
        tuple[tuple[str, str], ...]: Guideline, the preset, definition and constants of LOD and
            LOQ, the counts of the study, and what the sigma of a recovery leaves out.
    """
    limits, study = section.limits, section.study
    values: tuple[tuple[str, Scalar], ...] = (
        ("guideline", section.guideline),
        ("limit_preset", limits.preset),
        ("limit_definition", limits.definition),
        ("k_detection", limits.k_detection),
        ("k_quantification", limits.k_quantification),
        ("alpha", limits.alpha),
        ("beta", limits.beta),
        ("error_rates", limits.error_rates),
        ("calibration_points", len(study.concentrations)),
        ("dof", section.dof),
        ("slope_rsd", section.slope_rsd),
        ("recovery_replicates", ", ".join(str(len(level.responses)) for level in study.recovery)),
        ("recovery_sigma", _RECOVERY_SIGMA),
    )
    return tuple((name, _scalar(value)) for name, value in values)


def _validation_tables(section: MethodValidation | None) -> tuple[_Table, ...]:
    """Lay out the method validation: what it rests on, then one row per characteristic.

    Args:
        section (MethodValidation | None): The section, if the report has one.

    Returns:
        tuple[_Table, ...]: ``Method validation`` and ``Validation characteristics``, or none.
    """
    if section is None:
        return ()
    return (
        _Table(
            title="Method validation", columns=("field", "value"), rows=validation_rows(section)
        ),
        _Table(
            title="Validation characteristics",
            columns=("name", "value", "unit", "sigma method"),
            rows=tuple(
                (row.name, *split_unit(row.text, row.unit), row.sigma_method or _NO_METHOD)
                for row in section.rows
            ),
            numeric=(1,),
        ),
    )


def audit_rows(audit: ConsistencyAudit) -> tuple[tuple[str, str], ...]:
    """List the audit's summary as field and text, the same in every rendering.

    Args:
        audit (ConsistencyAudit): The audit.

    Returns:
        tuple[tuple[str, str], ...]: Version, scope, run count, state digest, kinds, breaks.
    """
    values: tuple[tuple[str, Scalar], ...] = (
        ("version", audit.version),
        ("scope", audit.scope),
        ("runs", len(audit.runs)),
        ("state_digest", audit.state_digest),
        ("kinds", ", ".join(audit.kinds)),
        ("breaks", len(audit.breaks)),
    )
    return tuple((name, _scalar(value)) for name, value in values)


def break_rows(audit: ConsistencyAudit) -> tuple[tuple[str, str, str, str, str], ...]:
    """List the audit's method breaks.

    Args:
        audit (ConsistencyAudit): The audit.

    Returns:
        tuple[tuple[str, str, str, str, str], ...]: Kind, the run before, the run after, its
            position and the groupings crossed (``none`` when none).
    """
    return tuple(
        (
            found.kind,
            found.before,
            found.after,
            str(found.position),
            ", ".join(found.crosses) or _NO_FLAGS,
        )
        for found in audit.breaks
    )


def note_rows(audit: ConsistencyAudit) -> tuple[tuple[str, str, str], ...]:
    """List the audit's notes.

    Args:
        audit (ConsistencyAudit): The audit.

    Returns:
        tuple[tuple[str, str, str], ...]: Kind, the break kind or grouping concerned (``none``
            for neither), and the runs, comma separated.
    """
    return tuple(
        (note.kind, note.break_kind or note.grouping or _NO_FLAGS, ", ".join(note.runs))
        for note in audit.notes
    )


def _audit_tables(audit: ConsistencyAudit) -> tuple[_Table, ...]:
    """Lay out the audit: its summary, its breaks, and its notes when it has some.

    Args:
        audit (ConsistencyAudit): The audit.

    Returns:
        tuple[_Table, ...]: ``Consistency audit``, ``Method breaks`` and ``Audit notes``.
    """
    notes = (
        (_Table(title="Audit notes", columns=("kind", "concerns", "runs"), rows=note_rows(audit)),)
        if audit.notes
        else ()
    )
    return (
        _Table(title="Consistency audit", columns=("field", "value"), rows=audit_rows(audit)),
        _Table(
            title="Method breaks",
            columns=("kind", "before", "after", "position", "crosses"),
            rows=break_rows(audit),
            empty="No method breaks.",
        ),
        *notes,
    )


def _derived_tables(report: Report) -> tuple[_Table, ...]:
    """Lay out the derived quantities of a report as one table, or none without any.

    Args:
        report (Report): The report.

    Returns:
        tuple[_Table, ...]: The ``Derived quantities`` table: name, the text of value and sigma
            (a `NoSigma` shows its reason there), their unit and the parameters a sigma is
            conditional on.
    """
    if not report.derived:
        return ()
    return (
        _Table(
            title="Derived quantities",
            columns=("name", "value", "unit", "conditional on"),
            rows=tuple(
                (
                    row.name,
                    *split_unit(row.text, row.unit),
                    ", ".join(row.conditional_on) or _NO_BOUND,
                )
                for row in report.derived
            ),
            numeric=(1,),
        ),
    )


def _beside(text: str | None, unit: str, column: str) -> str:
    """Write the error beside a value whose unit stands in a column of its own.

    Args:
        text (str | None): The text of the error, with its unit; None for none.
        unit (str): The unit of the row, before any SI prefix.
        column (str): The unit as the column shows it.

    Returns:
        str: The text without the unit; with it where it has another prefix than the column.
    """
    if text is None:
        return NOT_AVAILABLE
    bare, shown = split_unit(text, unit)
    return bare if shown == column else text


def _parameter_table(report: Report) -> _Table:
    """Lay out the parameters, with the robust error and the dependency where the rows carry one.

    Args:
        report (Report): The report.

    Returns:
        _Table: Name, value, how strongly the parameter depends on the others, unit and bound; for
            a fit of data without a sigma the labelled robust (HC0) error follows the value, and
            the note says what it does not repair. A report without dependencies has no such
            column.
    """
    robust = any(row.robust is not None for row in report.parameters)
    depends = any(row.dependency_text is not None for row in report.parameters)
    beside = (*((ROBUST_LABEL,) if robust else ()), *((_DEPENDENCY,) if depends else ()))
    return _Table(
        title="Parameters",
        columns=("name", "value", *beside, "unit", "at bound"),
        rows=tuple(
            (
                row.name,
                text,
                *((_beside(row.robust_text, row.unit, shown),) if robust else ()),
                *((row.dependency_text or NOT_AVAILABLE,) if depends else ()),
                shown,
                row.at_bound or _NO_BOUND,
            )
            for row in report.parameters
            for text, shown in (split_unit(row.text, row.unit),)
        ),
        numeric=tuple(range(1, 2 + len(beside))),
        note=ROBUST_NOTE if robust else "",
    )


def _fitted_tables(report: Report) -> tuple[_Table, ...]:
    """Lay out which data were fitted with which line shapes.

    Args:
        report (Report): The report.

    Returns:
        tuple[_Table, ...]: ``Data and model``, or none for a report that does not say it.
    """
    if (fitted := report.fitted) is None:
        return ()
    rows = (
        *(("data file", name) for name in fitted.files),
        *((component.id, component.kind) for component in fitted.components),
    )
    return (_Table(title="Data and model", columns=("name", "file or line shape"), rows=rows),)


def _lead(table: _Table) -> str:
    return _LEADS[table.title.partition(",")[0]]


def _tables(report: Report) -> tuple[_Table, ...]:
    """Lay out a report as tables.

    Args:
        report (Report): The report.

    Returns:
        tuple[_Table, ...]: Warnings, data and model (only when the report says it), parameters,
            derived quantities, conditions and notes (each of the last three only when there are
            some),
            statistics, residual diagnostics and their Q-Q pairs, the filter responses
            (only when there are some), the method validation (only when there is one), the
            consistency audit, provenance and metadata.
    """
    conditions = (
        (
            _Table(
                title="Conditions",
                columns=("name", "text"),
                rows=tuple((row.name, row.text) for row in report.conditions),
            ),
        )
        if report.conditions
        else ()
    )
    notes = (
        (
            _Table(
                title="Notes",
                columns=(),
                rows=(),
                texts=tuple(
                    (f"Note {number} ({note.source})", note.text)
                    for number, note in enumerate(report.notes, start=1)
                ),
            ),
        )
        if report.notes
        else ()
    )
    return (
        _Table(
            title="Warnings",
            columns=("kind", "message"),
            rows=tuple((warning.kind, warning.message) for warning in report.warnings),
            empty="No warnings.",
            badges=(0,),
        ),
        *_fitted_tables(report),
        _parameter_table(report),
        *_derived_tables(report),
        *conditions,
        *notes,
        _Table(
            title="Statistics",
            columns=("field", "value"),
            rows=(
                *_fields(report.statistics, report.statistics.unset()),
                ("at_rest_here", report.at_rest()),
                *(() if report.other_starts is None else (("other_starts", report.other_starts),)),
            ),
        ),
        *_residual_tables(report.residual_diagnostics),
        *_filter_tables(report.filter_responses),
        *_validation_tables(report.validation),
        *_audit_tables(report.audit),
        _Table(
            title="Provenance",
            columns=("field", "value"),
            rows=_fields(report.provenance),
        ),
        _Table(
            title="Metadata",
            columns=("field", "value"),
            rows=(("format_version", str(report.format_version)), ("door", report.door.door)),
        ),
    )


def _escape_markdown(text: str) -> str:
    """Put a backslash before each character that markdown could read as syntax.

    An underscore between two letters or digits is no emphasis in markdown and stays as typed.

    Args:
        text (str): Plain text.

    Returns:
        str: Text that markdown shows as typed.
    """
    return _EDGE_UNDERSCORE.sub(r"\\_", text.translate(_MARKDOWN_ESCAPES))


def _markdown_row(cells: tuple[str, ...]) -> str:
    """Write one table row.

    Args:
        cells (tuple[str, ...]): Plain cell text.

    Returns:
        str: ``| a | b |`` with the text escaped.
    """
    return "| " + " | ".join(_escape_markdown(cell) for cell in cells) + " |"


def _markdown_quote(texts: tuple[tuple[str, str], ...]) -> str:
    """Write free texts as one block quote: a label line, then the text with its line breaks.

    Args:
        texts (tuple[tuple[str, str], ...]): Label and text of each entry.

    Returns:
        str: Every line starts with ``>``, so a blank line of a text keeps the block whole;
            one empty quoted line separates two entries.
    """
    entries = [
        [_escape_markdown(label), *(_escape_markdown(line) for line in text.split("\n"))]
        for label, text in texts
    ]
    lines = [line for entry in entries for line in (*entry, "")][:-1]
    return "\n".join(f"> {line}" if line else ">" for line in lines)


def figure_file(number: int, suffix: Literal["pdf", "png"]) -> str:
    """Name the file of a figure in a report bundle.

    Args:
        number (int): The place of the figure in ``Report.figures``, from 1.
        suffix (Literal['pdf', 'png']): The format.

    Returns:
        str: Such as ``figure-1.png``.
    """
    return f"figure-{number}.{suffix}"


def _said(spec: FigureSpec) -> str:
    # on one line, since a blank line ends a markdown image
    return " ".join(spec.description.split())


def _pictures(
    report: Report, given: tuple[bytes, ...] | None, kind: Literal["png", "svg"]
) -> tuple[tuple[FigureSpec, str], ...]:
    """Pair each figure of a report with its picture as base64 text.

    Args:
        report (Report): The report.
        given (tuple[bytes, ...] | None): The picture of each figure, where the caller has them;
            None draws them here.
        kind (Literal['png', 'svg']): The format to draw.

    Returns:
        tuple[tuple[FigureSpec, str], ...]: One pair per figure, in the report's order.
    """
    if given is None:
        from spectrafit.show.mpl import render  # noqa: PLC0415  # matplotlib only for a report with a figure

        given = tuple(render(spec, kind) for spec in report.figures)
    texts = (base64.b64encode(data).decode("ascii") for data in given)
    return tuple(zip(report.figures, texts, strict=True))


def _figure_block(report: Report, prefix: str = "") -> str:
    """Write the pictures of a report as one markdown block.

    Args:
        report (Report): A report with a figure.
        prefix (str): What stands before each file name, such as ``attachment:``.

    Returns:
        str: The heading, then per figure an image whose text is the figure's description.
    """
    images = (
        f"![{_escape_markdown(_said(spec))}]({prefix}{figure_file(number, 'png')})"
        for number, spec in enumerate(report.figures, start=1)
    )
    return "\n\n".join((f"## {_FIGURES}", *images))


def _title_block(report: Report) -> str:
    return f"# {_escape_markdown(report.title)}"


def _table_blocks(report: Report) -> tuple[str, ...]:
    """Write the tables of a report as markdown blocks, one per table.

    Args:
        report (Report): The report.

    Returns:
        tuple[str, ...]: The blocks, without the blank lines between them.
    """
    blocks: list[str] = []
    for table in _tables(report):
        if table.texts:
            texts = _markdown_quote(table.texts)
            blocks.append(f"## {table.title}\n\n{_lead(table)}\n\n{texts}")
            continue
        if not table.rows:
            blocks.append(f"## {table.title}\n\n{table.empty}")
            continue
        lines = [
            _markdown_row(table.columns),
            "| " + " | ".join("---" for _ in table.columns) + " |",
        ]
        lines.extend(_markdown_row(row) for row in table.rows)
        if table.note:
            lines += ["", _escape_markdown(table.note)]
        blocks.append(f"## {table.title}\n\n{_lead(table)}\n\n" + "\n".join(lines))
    return tuple(blocks)


def render_markdown(report: Report) -> str:
    """Render a report as Markdown.

    Args:
        report (Report): The report.

    Returns:
        str: A title, a link to the picture of each figure and one table per section; special
            characters are backslash-escaped.
    """
    figures = (_figure_block(report),) if report.figures else ()
    return "\n\n".join((_title_block(report), *figures, *_table_blocks(report))) + "\n"


def _html_row(
    tag: str, cells: tuple[str, ...], numeric: tuple[int, ...] = (), badges: tuple[int, ...] = ()
) -> str:
    """Write one table row.

    Args:
        tag (str): ``th`` or ``td``.
        cells (tuple[str, ...]): Plain cell text.
        numeric (tuple[int, ...]): Indices of the cells that hold numbers; they get ``class="num"``.
        badges (tuple[int, ...]): Indices of the cells whose text is a status label; it is wrapped
            in ``<span class="sf-badge">``.

    Returns:
        str: The row, every cell through `html.escape`.
    """
    parts: list[str] = []
    for i, cell in enumerate(cells):
        text = html.escape(cell)
        if i in badges:
            text = f'<span class="sf-badge">{text}</span>'
        parts.append(f"<{tag}{' class="num"' if i in numeric else ''}>{text}</{tag}>")
    return f"<tr>{''.join(parts)}</tr>"


def _html_section(table: _Table) -> list[str]:
    """Write one table of a report as a titled ``section`` element.

    Args:
        table (_Table): The table.

    Returns:
        list[str]: A ``section`` marked with ``data-section`` (the lowercased title), holding the
            ``h2`` heading and the table, the texts or the empty sentence; all text escaped.
    """
    marker = html.escape(table.title.lower(), quote=True)
    parts = [f'<section data-section="{marker}">', f"<h2>{html.escape(table.title)}</h2>"]
    if table.texts or table.rows:
        parts.append(f"<p>{html.escape(_lead(table))}</p>")
    if table.texts:
        parts.extend(
            f"<p><b>{html.escape(label)}</b></p>\n<pre>{html.escape(text)}</pre>"
            for label, text in table.texts
        )
    elif not table.rows:
        parts.append(f"<p>{html.escape(table.empty)}</p>")
    else:
        parts.append("<table>")
        parts.append(f"<thead>{_html_row('th', table.columns, table.numeric)}</thead>")
        body = "".join(_html_row("td", row, table.numeric, table.badges) for row in table.rows)
        parts.append(f"<tbody>{body}</tbody>")
        parts.append("</table>")
        if table.note:
            parts.append(f"<p>{html.escape(table.note)}</p>")
    parts.append("</section>")
    return parts


def _html_figures(pictures: tuple[tuple[FigureSpec, str], ...]) -> list[str]:
    """Write the pictures of a report as a titled ``section`` element.

    Args:
        pictures (tuple[tuple[FigureSpec, str], ...]): Each figure with its SVG as base64 text;
            lines and letters stay sharp at any width.

    Returns:
        list[str]: One ``figure`` per picture, held in the page as a data URI and as wide as the
            text.
    """
    parts = [f'<section data-section="{_FIGURES.lower()}">', f"<h2>{_FIGURES}</h2>"]
    for spec, data in pictures:
        said = html.escape(_said(spec), quote=True)
        parts.append(
            f'<figure style="margin:0"><img alt="{said}" style="display:block;width:100%" '
            f'src="data:image/svg+xml;base64,{data}"><figcaption>{said}</figcaption></figure>'
        )
    parts.append("</section>")
    return parts


def _html_sections(report: Report) -> list[str]:
    """Write the title and every section of a report as HTML elements, without a document.

    Args:
        report (Report): The report.

    Returns:
        list[str]: The ``h1`` title, the pictures, then per table a ``section`` with its ``h2``
            heading and its table, texts or empty sentence; all text goes through `html.escape`.
    """
    parts = [f"<h1>{html.escape(report.title)}</h1>"]
    if report.figures:
        parts.extend(_html_figures(_pictures(report, None, "svg")))
    for table in _tables(report):
        parts.extend(_html_section(table))
    return parts


def render_html(report: Report) -> str:
    """Render a report as one HTML file with no external resources; its pictures are in it.

    Args:
        report (Report): The report.

    Returns:
        str: A complete document; all text goes through `html.escape` and the style sheet
            (`document_css`: light by default, dark and print variants) is inline.
    """
    title = html.escape(report.title)
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        '<head><meta charset="utf-8">',
        f"<title>{title}</title>",
        f"<style>\n{document_css()}\n</style></head>",
        "<body>",
        *_html_sections(report),
        "</body>",
        "</html>",
    ]
    return "\n".join(parts) + "\n"


def _html_fragment(report: Report) -> str:
    """Render a report as an HTML fragment to embed in a page, such as a Jupyter output cell.

    The sections of `render_html` inside one ``div`` with a ``style`` element before it; every
    selector of that style starts with ``.sf-report`` (`fragment_css`), so the embedding page is
    never restyled.

    Args:
        report (Report): The report.

    Returns:
        str: The ``style`` element, then the ``div`` holding the ``h1`` title and the sections, one
            element per line; all text escaped.
    """
    body = "\n".join(_html_sections(report))
    return f'<style>\n{fragment_css()}\n</style>\n<div class="{_REPORT_CLASS}">\n{body}\n</div>\n'


def _markdown_cell(block: str, attachments: dict[str, dict[str, str]] | None = None) -> _Cell:
    return _Cell(attachments=attachments or {}, source=tuple(block.splitlines(keepends=True)))


def _figure_cells(report: Report, pictures: tuple[bytes, ...] | None) -> tuple[_Cell, ...]:
    """Write the pictures of a report as a notebook cell that holds them as attachments.

    Args:
        report (Report): The report.
        pictures (tuple[bytes, ...] | None): The PNG of each figure; None draws them.

    Returns:
        tuple[_Cell, ...]: One cell, or none for a report without a figure.
    """
    if not report.figures:
        return ()
    attached = {
        figure_file(number, "png"): {"image/png": data}
        for number, (_, data) in enumerate(_pictures(report, pictures, "png"), start=1)
    }
    return (_markdown_cell(_figure_block(report, "attachment:"), attached),)


def render_notebook(report: Report, pictures: tuple[bytes, ...] | None = None) -> str:
    """Render a report as a Jupyter notebook of markdown cells (nbformat 4.4).

    Args:
        report (Report): The report.
        pictures (tuple[bytes, ...] | None): The PNG of each figure of the report, in order, where
            the caller has them already; None draws them.

    Returns:
        str: Notebook JSON; the first cell holds the title, the next one the pictures, if there
            are any, and each later cell one table.
    """
    cells = (
        _markdown_cell(_title_block(report)),
        *_figure_cells(report, pictures),
        *(_markdown_cell(block) for block in _table_blocks(report)),
    )
    return _Notebook(cells=cells).model_dump_json(indent=1) + "\n"


def render_json(report: Report) -> str:
    """Render a report as JSON: the oracle, every number at full precision.

    Args:
        report (Report): The report.

    Returns:
        str: JSON that `Report.model_validate_json` reads back to an equal report; a
            non-finite number is ``null``, never a token; `strict_json` refuses a
            model that would write one.
    """
    return strict_json(report, indent=2) + "\n"


RENDERERS: Final[Mapping[ReportFormat, Callable[[Report], str]]] = {
    "markdown": render_markdown,
    "html": render_html,
    "notebook": render_notebook,
    "json": render_json,
}
"""The renderer of each format; there is no LaTeX renderer in 2.0."""
