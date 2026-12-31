"""Tables of a report: CSV text and an Excel workbook.

Machine output: every number is written as the float it is, never as formatted text.
In CSV a float is the ``repr`` of the float, which reads back to the same float;
in the workbook it is a numeric cell with that same text. A missing number is an empty cell, and
both outputs are built from the same `Sheet`, so they hold the same rows.

The workbook is written with the standard library only (``zipfile`` and XML text): no
spreadsheet package is a dependency. Every byte depends on the report alone, so the file can
sit under a checksum: stored members (no compressor whose output differs between zlib builds),
a fixed time stamp, a fixed creating system and file mode, and a fixed member order.

The workbook's look comes from the tokens of the SpectraFit style: the header row of
each sheet is bold (``weight-semibold``) in ``text-primary`` on a ``surface-page`` fill above a
``border-strong`` rule, every cell is set in the first family of ``font-mono`` as the HTML report
tables are, and only the light theme is used, since a spreadsheet has no dark mode. A number
format only changes what a spreadsheet shows, never the stored value: an integer shows as ``0``
and a float with six significant digits (``0.00000E+00``), the digits `format_value` shows for a
value without sigma; the style has no number-format token.
"""

import csv
import io
import math
import re
import zipfile
from collections.abc import Sequence
from typing import Final
from xml.sax.saxutils import escape

from pydantic import BaseModel, ConfigDict

from spectrafit._design_tokens import (
    BORDER_STRONG,
    FONT_MONO,
    SURFACE_PAGE,
    TEXT_PRIMARY,
    WEIGHT_SEMIBOLD,
    Token,
)
from spectrafit.errors import shorten
from spectrafit.fitting.sigma_policy import ROBUST_NOTE
from spectrafit.fitting.types import ROBUST_LABEL
from spectrafit.project.csv_export import CONDITIONAL_SEPARATOR, CSV_COLUMNS
from spectrafit.project.uncertainty import NoSigma
from spectrafit.report.model import DerivedRow, Report, ReportError

PARAMETERS_COLUMNS: Final = (*CSV_COLUMNS, "dependency", "dependency_withheld")
"""Columns of the parameter table, in order: those of the project CSV export, then how strongly a
parameter depends on the others, or why there is no number. A stored result, which the project
export writes, does not hold the last two."""

STATISTICS_COLUMNS: Final = ("section", "key", "value")
"""Columns of the statistics & metadata table, in order."""

PARAMETERS_SHEET: Final = "parameters"
STATISTICS_SHEET: Final = "statistics"
"""Names of the two worksheets of a report workbook."""

_MAX_TEXT: Final = 32767
"""Longest text a spreadsheet cell holds."""

_MAX_ROWS: Final = 1_048_576
_MAX_COLUMNS: Final = 16_384
_MAX_EXACT_INT: Final = 2**53
"""Largest magnitude from which a spreadsheet keeps every integer exactly (it reads doubles)."""

_MAX_SHEET_NAME: Final = 31
_SHEET_NAME_FORBIDDEN: Final = re.compile(r"[\[\]:*?/\\\x00-\x1f]")
_SHEET_NAME_RESERVED: Final = "history"
_XML_FORBIDDEN: Final = re.compile("[^\t\n\r\x20-퟿-�\U00010000-\U0010ffff]")
"""Characters XML 1.0 cannot carry, as escapes or otherwise."""

_ESCAPE_RUN: Final = re.compile(r"_(?=x[0-9A-Fa-f]{4}_)")
"""``_x0041_``: a spreadsheet program reads this run as the character it names, so a text that
holds one is written with the first underscore escaped."""

_DECLARATION: Final = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
_MAIN: Final = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_DOCUMENT: Final = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PACKAGE: Final = "http://schemas.openxmlformats.org/package/2006/relationships"
_TYPES: Final = "http://schemas.openxmlformats.org/package/2006/content-types"
_SHEET_TYPE: Final = "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"
_BOOK_TYPE: Final = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"
_RELS_TYPE: Final = "application/vnd.openxmlformats-package.relationships+xml"
_STYLES_TYPE: Final = "application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"
_XML_SUFFIX: Final = ".xml"
_ZIP_TIME: Final = (1980, 1, 1, 0, 0, 0)
_ZIP_UNIX: Final = 3
_ZIP_MODE: Final = 0o600 << 16

_BOLD_FROM: Final = 600
"""CSS font weight from which a spreadsheet font is bold."""

_FLOAT_FORMAT: Final = 164
"""``numFmtId`` of the float format ``0.00000E+00``; ids below 164 are built in."""

_INT_FORMAT: Final = 1
"""Built-in ``numFmtId`` of the integer format ``0``."""

_STYLE_HEADER: Final = 1
_STYLE_FLOAT: Final = 2
_STYLE_INT: Final = 3
"""Indices into ``cellXfs`` of `_styles`; index 0 is every other cell."""

type Cell = str | int | float | bool | None

_NO_DEPENDENCY: Final[tuple[Cell, ...]] = (None, None)
"""The two last cells of a row that is no parameter."""


class Sheet(BaseModel):
    r"""One table: a name, a header and rows of typed cells.

    Attributes:
        name (str): Worksheet name; 1 to 31 characters, none of ``[ ] : * ? / \``, no quote at
            either end, and not ``History``, so every spreadsheet program opens it.
        header (tuple[str, ...]): Column names.
        rows (tuple[tuple[Cell, ...], ...]): One tuple per row; ``None`` and the empty string
            are an empty cell.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    header: tuple[str, ...]
    rows: tuple[tuple[Cell, ...], ...]


def _cell(value: Cell) -> str:
    """Write a cell as CSV text: ``repr`` of a float, ``str`` of anything else, empty for None.

    Args:
        value (Cell): The value.

    Returns:
        str: The cell text.
    """
    if value is None:
        return ""
    return repr(value) if isinstance(value, float) else str(value)


def _write(header: Sequence[str], rows: Sequence[tuple[str, ...]]) -> str:
    """Write a header and rows as CSV text with newline line ends.

    Args:
        header (Sequence[str]): Column names.
        rows (Sequence[tuple[str, ...]]): The rows.

    Returns:
        str: The CSV text, quoted where a cell needs it.
    """
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def _csv(sheet: Sheet) -> str:
    """Write a sheet as CSV text.

    Args:
        sheet (Sheet): The table.

    Returns:
        str: The header and one line per row, quoted where a cell needs it.
    """
    return _write(sheet.header, [tuple(_cell(value) for value in row) for row in sheet.rows])


def _derived_cells(row: DerivedRow, digest: str) -> tuple[Cell, ...]:
    """Give the cells of one derived quantity in the columns of the parameter table.

    Args:
        row (DerivedRow): The report's row of the quantity.
        digest (str): The request digest, its provenance.

    Returns:
        tuple[Cell, ...]: Record ``derived``; the `Sigma` and its method, or an empty sigma and
            the `NoSigma` reason in ``sigma_withheld``; an empty value where none was derived; no
            dependency, which only a parameter has.
    """
    sigma = row.sigma
    marks = CONDITIONAL_SEPARATOR.join(row.conditional_on) or None
    head: tuple[Cell, ...] = ("derived", row.name, row.value)
    if isinstance(sigma, NoSigma):
        return (*head, None, None, row.unit, digest, sigma.reason, marks, *_NO_DEPENDENCY)
    return (*head, sigma.value, sigma.method, row.unit, digest, None, marks, *_NO_DEPENDENCY)


def parameters_sheet(report: Report) -> Sheet:
    """Build the parameters in long format, with the columns `PARAMETERS_COLUMNS`.

    Args:
        report (Report): The report.

    Returns:
        Sheet: One row per parameter with record ``parameter``, then one per derived quantity
            with record ``derived`` (`_derived_cells`), then one per condition
            with record ``condition`` and no sigma method; value and sigma are floats, the
            provenance column holds the request digest for a parameter or a derived quantity
            and the stored result's content hash for a condition; the withheld reason and the
            conditional mark (joined by `CONDITIONAL_SEPARATOR`) are empty where there is none.
            The dependency is the shown number, or empty with its reason beside it; both cells are
            empty for a row that is no parameter and in a report without dependencies.
    """
    digest = report.provenance.request_digest
    rows: tuple[tuple[Cell, ...], ...] = tuple(
        (
            "parameter",
            row.name,
            row.value,
            row.sigma,
            row.sigma_method,
            row.unit,
            digest,
            row.sigma_withheld,
            CONDITIONAL_SEPARATOR.join(row.conditional_on) or None,
            row.dependency,
            row.dependency_withheld,
        )
        for row in report.parameters
    )
    rows += tuple(_derived_cells(row, digest) for row in report.derived)
    rows += tuple(
        (
            "condition",
            row.name,
            row.value,
            row.sigma,
            None,
            row.unit,
            row.provenance,
            None,
            None,
            *_NO_DEPENDENCY,
        )
        for row in report.conditions
    )
    return Sheet(name=PARAMETERS_SHEET, header=PARAMETERS_COLUMNS, rows=rows)


def _robust_rows(report: Report) -> list[tuple[Cell, ...]]:
    """Give the robust standard errors in the columns section, key, value.

    The parameter sheet has no column for the robust errors, so they stand here, under their label.

    Args:
        report (Report): The report.

    Returns:
        list[tuple[Cell, ...]]: One row per parameter that carries one, with the number or the
            reason there is none, then the note; empty for data with a sigma.
    """
    rows: list[tuple[Cell, ...]] = [
        (ROBUST_LABEL, row.name, row.robust.value or row.robust.sigma_withheld)
        for row in report.parameters
        if row.robust is not None
    ]
    return [*rows, (ROBUST_LABEL, "note", ROBUST_NOTE)] if rows else []


def statistics_sheet(report: Report) -> Sheet:
    """Build the statistics and metadata report in the columns section, key, value.

    Args:
        report (Report): The report.

    Returns:
        Sheet: One row per statistics field, one for the label of the stationarity check
            (`Report.at_rest`), one for the repeats from other start values if there were any
            (`Report.other_starts`), one per provenance field, then the title, format version and
            door, then the robust errors of a fit of data without a sigma
            (`_robust_rows`), then one row per warning.
    """
    rows: list[tuple[Cell, ...]] = [
        ("statistics", name, value)
        for name, value in report.statistics
        if name not in report.statistics.unset()
    ]
    rows.append(("statistics", "at_rest_here", report.at_rest()))
    if report.other_starts is not None:
        rows.append(("statistics", "other_starts", report.other_starts))
    rows.extend(("provenance", name, value) for name, value in report.provenance)
    rows.extend(
        [
            ("report", "title", report.title),
            ("report", "format_version", report.format_version),
            ("report", "door", report.door.door),
        ]
    )
    rows.extend(_robust_rows(report))
    rows.extend(("warning", warning.kind, warning.message) for warning in report.warnings)
    return Sheet(name=STATISTICS_SHEET, header=STATISTICS_COLUMNS, rows=tuple(rows))


def parameters_csv(report: Report) -> str:
    """Write the parameters in long format, with the columns `PARAMETERS_COLUMNS`.

    Args:
        report (Report): The report.

    Returns:
        str: One row per parameter with record ``parameter``, then one per derived quantity
            with record ``derived``, then one per condition with record ``condition``; value
            and sigma are ``repr`` of the floats; the provenance column holds the request
            digest for a parameter or a derived quantity and the stored result's content hash
            for a condition.
    """
    return _csv(parameters_sheet(report))


def statistics_csv(report: Report) -> str:
    """Write the statistics and metadata report in the columns section, key, value.

    Args:
        report (Report): The report.

    Returns:
        str: One row per statistics field and per provenance field, then the title, format
            version and door, then one row per warning; floats are ``repr``.
    """
    return _csv(statistics_sheet(report))


def _sheet_file(number: int) -> str:
    """Name the package file of a worksheet.

    Args:
        number (int): The sheet number, counted from 1.

    Returns:
        str: The file name below ``xl/worksheets/``.
    """
    return f"sheet{number}{_XML_SUFFIX}"


def _letters(index: int) -> str:
    """Name a zero-based column the way a spreadsheet does: A, B, ... Z, AA, AB, ...

    Args:
        index (int): The column, counted from 0.

    Returns:
        str: The column letters.
    """
    letters = ""
    number = index + 1
    while number:
        number, remainder = divmod(number - 1, 26)
        letters = chr(ord("A") + remainder) + letters
    return letters


def _checked(value: str) -> str:
    """Require text that a spreadsheet cell and XML 1.0 can hold.

    Args:
        value (str): The text.

    Returns:
        str: The unchanged text.

    Raises:
        ReportError: If the text has a character XML 1.0 cannot carry, or is longer than a
            spreadsheet cell holds.
    """
    if _XML_FORBIDDEN.search(value) or len(value) > _MAX_TEXT:
        problem = f"the text {shorten(value)} cannot be stored in a spreadsheet cell"
        raise ReportError(problem, "remove control characters and keep it under 32768 characters")
    return value


def _text(value: str) -> str:
    """Escape text for an XML attribute value, such as a sheet name.

    A run such as ``_x0041_`` is written with its first underscore escaped, as in `_content`.

    Args:
        value (str): The text.

    Returns:
        str: The text with ``&``, ``<``, ``>`` and ``"`` escaped.

    Raises:
        ReportError: As `_checked`.
    """  # noqa: DOC502  # raised by _checked
    return escape(_ESCAPE_RUN.sub("_x005F_", _checked(value)), {'"': "&quot;"})


def _content(value: str) -> str:
    """Escape text for the content of an inline string cell, so it reads back unchanged.

    A run such as ``_x0041_`` would be read as the character it names, and a carriage return
    would become a line feed; both are written as escape runs.

    Args:
        value (str): The text.

    Returns:
        str: The text for an XML element.

    Raises:
        ReportError: As `_checked`.
    """  # noqa: DOC502  # raised by _checked
    escaped = _ESCAPE_RUN.sub("_x005F_", _checked(value))
    return escape(escaped.replace("\r", "_x000D_"))


def _argb(token: Token) -> str:
    """Give the light value of a solid ``#rrggbb`` token as an opaque spreadsheet colour.

    Args:
        token (Token): A token whose light value is ``#rrggbb``.

    Returns:
        str: ``FFRRGGBB``.

    Examples:
        >>> _argb(SURFACE_PAGE)
        'FFF2F2F7'
    """
    return "FF" + token.value("light").removeprefix("#").upper()


def _font(*, bold: bool) -> str:
    """Write one font of the styles part: the first ``font-mono`` family in ``text-primary``.

    Args:
        bold (bool): True for the header font.

    Returns:
        str: The ``font`` element.
    """
    family = FONT_MONO.split(",", 1)[0].strip("'")
    weight = "<b/>" if bold else ""
    return f'<font>{weight}<color rgb="{_argb(TEXT_PRIMARY)}"/><name val="{family}"/></font>'


def _styles() -> str:
    """Write the styles part of the workbook from the style tokens.

    The fills at index 0 and 1 are the two a spreadsheet program reserves; the header fill is
    index 2. The ``cellXfs`` order is fixed by `_STYLE_HEADER`, `_STYLE_FLOAT` and `_STYLE_INT`.

    Returns:
        str: The ``xl/styles.xml`` part.
    """
    header_font = _font(bold=int(WEIGHT_SEMIBOLD) >= _BOLD_FROM)
    page = _argb(SURFACE_PAGE)
    rule = f'<bottom style="thin"><color rgb="{_argb(BORDER_STRONG)}"/></bottom>'
    xfs = (
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0"'
        ' applyFont="1" applyFill="1" applyBorder="1"/>'
        f'<xf numFmtId="{_FLOAT_FORMAT}" fontId="0" fillId="0" borderId="0" xfId="0"'
        ' applyNumberFormat="1"/>'
        f'<xf numFmtId="{_INT_FORMAT}" fontId="0" fillId="0" borderId="0" xfId="0"'
        ' applyNumberFormat="1"/>'
    )
    return (
        f'{_DECLARATION}<styleSheet xmlns="{_MAIN}">'
        f'<numFmts count="1"><numFmt numFmtId="{_FLOAT_FORMAT}" formatCode="0.00000E+00"/>'
        "</numFmts>"
        f'<fonts count="2">{_font(bold=False)}{header_font}</fonts>'
        '<fills count="3"><fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        f'<fill><patternFill patternType="solid"><fgColor rgb="{page}"/></patternFill></fill>'
        "</fills>"
        f'<borders count="2"><border/><border>{rule}</border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>'
        "</cellStyleXfs>"
        f'<cellXfs count="4">{xfs}</cellXfs>'
        "</styleSheet>"
    )


def _xml_cell(reference: str, value: Cell, *, header: bool = False) -> str:
    """Write one cell of a worksheet.

    A bool is a boolean cell and an integer or finite float a numeric cell (a float with its
    ``repr``). Text, a float that is not finite and an integer a spreadsheet would round are
    inline text, so the file holds every number as given and none makes it unreadable. A
    spreadsheet program may still round on its own: Excel shows ``-0.0`` and denormal numbers
    as 0. A header cell takes the header style; a numeric cell takes the integer or float number
    format; every other cell has no style of its own.

    Args:
        reference (str): The cell reference such as ``C2``.
        value (Cell): A non-empty cell value.
        header (bool): True for a cell of the header row.

    Returns:
        str: The ``c`` element.
    """
    head = f' s="{_STYLE_HEADER}"' if header else ""
    if isinstance(value, bool):
        return f'<c r="{reference}"{head} t="b"><v>{int(value)}</v></c>'
    if isinstance(value, int) and abs(value) <= _MAX_EXACT_INT:
        style = head or f' s="{_STYLE_INT}"'
        return f'<c r="{reference}"{style}><v>{value}</v></c>'
    if isinstance(value, float) and math.isfinite(value):
        style = head or f' s="{_STYLE_FLOAT}"'
        return f'<c r="{reference}"{style}><v>{value!r}</v></c>'
    text = _content(value if isinstance(value, str) else _cell(value))
    return f'<c r="{reference}"{head} t="inlineStr"><is><t xml:space="preserve">{text}</t></is></c>'


def _worksheet(sheet: Sheet) -> str:
    """Write the XML of one worksheet: the header row, then the rows.

    Args:
        sheet (Sheet): The table.

    Returns:
        str: The worksheet part.

    Raises:
        ReportError: If the table has more rows or columns than a spreadsheet holds, or a cell
            holds text that cannot be stored.
    """
    width = max((len(row) for row in sheet.rows), default=0)
    if len(sheet.rows) + 1 > _MAX_ROWS or max(width, len(sheet.header)) > _MAX_COLUMNS:
        problem = f"the table {shorten(sheet.name)} is larger than a spreadsheet holds"
        raise ReportError(problem, "export the CSV tables instead")
    lines: list[str] = []
    for number, row in enumerate((sheet.header, *sheet.rows), start=1):
        cells = "".join(
            _xml_cell(f"{_letters(column)}{number}", value, header=number == 1)
            for column, value in enumerate(row)
            if value is not None and value != ""
        )
        lines.append(f'<row r="{number}">{cells}</row>')
    body = "".join(lines)
    return f'{_DECLARATION}<worksheet xmlns="{_MAIN}"><sheetData>{body}</sheetData></worksheet>'


def _check_names(sheets: Sequence[Sheet]) -> None:
    """Refuse a sheet name a spreadsheet program would reject or merge.

    Args:
        sheets (Sequence[Sheet]): The tables.

    Raises:
        ReportError: If a name is empty or over 31 characters, has a forbidden or control
            character, starts or ends with a quote, is ``History`` in any case, or repeats
            another name in any case.
    """
    seen: set[str] = set()
    for sheet in sheets:
        name = sheet.name
        if (
            not 0 < len(name) <= _MAX_SHEET_NAME
            or _SHEET_NAME_FORBIDDEN.search(name)
            or name.startswith("'")
            or name.endswith("'")
            or name.lower() == _SHEET_NAME_RESERVED
            or name.lower() in seen
        ):
            problem = f"the sheet name {shorten(name)} is not a valid spreadsheet name"
            raise ReportError(
                problem, "use 1 to 31 characters without [ ] : * ? / \\ or controls, and unique"
            )
        seen.add(name.lower())


def xlsx_workbook(sheets: Sequence[Sheet]) -> bytes:
    """Write tables as an Excel workbook (``.xlsx``), one worksheet each.

    Args:
        sheets (Sequence[Sheet]): The tables, in sheet order.

    Returns:
        bytes: The workbook; the same sheets always give the same bytes.

    Raises:
        ReportError: If a sheet name, a cell text or a table size is one a spreadsheet cannot
            hold.
    """  # noqa: DOC502  # raised by _check_names and _worksheet
    _check_names(sheets)
    numbered = list(enumerate(sheets, start=1))
    default_rels = f'<Default Extension="rels" ContentType="{_RELS_TYPE}"/>'
    default_xml = '<Default Extension="xml" ContentType="application/xml"/>'
    workbook_type = f'<Override PartName="/xl/workbook.xml" ContentType="{_BOOK_TYPE}"/>'
    styles_type = f'<Override PartName="/xl/styles.xml" ContentType="{_STYLES_TYPE}"/>'
    sheet_types = "".join(
        f'<Override PartName="/xl/worksheets/{_sheet_file(n)}" ContentType="{_SHEET_TYPE}"/>'
        for n, _ in numbered
    )
    listed = "".join(
        f'<sheet name="{_text(sheet.name)}" sheetId="{n}" r:id="rId{n}"/>' for n, sheet in numbered
    )
    sheets_xml = f"<sheets>{listed}</sheets>"
    workbook_open = f'<workbook xmlns="{_MAIN}" xmlns:r="{_DOCUMENT}">'
    sheet_links = "".join(
        (
            f'<Relationship Id="rId{n}" Type="{_DOCUMENT}/worksheet"'
            f' Target="worksheets/{_sheet_file(n)}"/>'
        )
        for n, _ in numbered
    )
    styles_link = (
        f'<Relationship Id="rId{len(numbered) + 1}" Type="{_DOCUMENT}/styles" Target="styles.xml"/>'
    )
    root_link = (
        f'<Relationship Id="rId1" Type="{_DOCUMENT}/officeDocument" Target="xl/workbook.xml"/>'
    )
    parts = [
        (
            "[Content_Types].xml",
            (
                f'{_DECLARATION}<Types xmlns="{_TYPES}">{default_rels}{default_xml}'
                f"{workbook_type}{styles_type}{sheet_types}</Types>"
            ),
        ),
        (
            "_rels/.rels",
            f'{_DECLARATION}<Relationships xmlns="{_PACKAGE}">{root_link}</Relationships>',
        ),
        (
            "xl/workbook.xml",
            f"{_DECLARATION}{workbook_open}{sheets_xml}</workbook>",
        ),
        (
            "xl/_rels/workbook.xml.rels",
            (
                f'{_DECLARATION}<Relationships xmlns="{_PACKAGE}">{sheet_links}{styles_link}'
                "</Relationships>"
            ),
        ),
        ("xl/styles.xml", _styles()),
        *((f"xl/worksheets/{_sheet_file(n)}", _worksheet(sheet)) for n, sheet in numbered),
    ]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as package:
        for name, text in parts:
            info = zipfile.ZipInfo(name, date_time=_ZIP_TIME)
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = _ZIP_UNIX
            info.external_attr = _ZIP_MODE
            package.writestr(info, text.encode("utf-8"))
    return buffer.getvalue()


def report_xlsx(report: Report) -> bytes:
    """Write the parameters and the statistics & metadata of a report as an Excel workbook.

    Args:
        report (Report): The report.

    Returns:
        bytes: A workbook with the sheets ``parameters`` and ``statistics``, the rows of
            `parameters_csv` and `statistics_csv`; numbers are numeric cells with the same
            floats the CSV tables read back to.

    Raises:
        ReportError: If a text of the report cannot be stored in a spreadsheet cell.
    """  # noqa: DOC502  # raised by xlsx_workbook
    return xlsx_workbook((parameters_sheet(report), statistics_sheet(report)))
