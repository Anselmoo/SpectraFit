"""The report workbook takes its header and number styling from the design tokens.

The header row of each worksheet of ``report.xlsx`` takes its font colour, fill and weight from
`spectrafit._design_tokens`, and every numeric cell carries a number format. The workbook is read
back with the standard library: each cell's ``s`` attribute is resolved through ``cellXfs`` of
``xl/styles.xml`` to its font, fill and number format, so a colour that only appears somewhere in
the styles part proves nothing. No spreadsheet package is a dependency of the repository.
"""

import io
import math
import zipfile
from xml.etree import ElementTree as ET

import pytest
from pydantic import BaseModel, ConfigDict
from tests.report_fit import UNITS, gaussian_fit

from spectrafit._design_tokens import SURFACE_PAGE, TEXT_PRIMARY, WEIGHT_SEMIBOLD, Token
from spectrafit.report.build import build_report
from spectrafit.report.model import Report
from spectrafit.report.tables import Cell, Sheet, report_xlsx, xlsx_workbook

MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PACKAGE_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
GENERAL = 0
"""The built-in number format ``General``: no format of its own."""
BOLD_FROM = 600
"""CSS weight from which a spreadsheet font is bold."""


class Style(BaseModel):
    """The resolved style of one cell.

    Attributes:
        bold (bool): The font is bold.
        colour (str | None): The font colour as ``AARRGGBB``, None when the font names none.
        fill (str | None): The solid fill colour as ``AARRGGBB``, None without a solid fill.
        number_format (int): The ``numFmtId`` of the cell; 0 is ``General``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    bold: bool
    colour: str | None
    fill: str | None
    number_format: int


UNSTYLED = Style(bold=False, colour=None, fill=None, number_format=GENERAL)


class ReadCell(BaseModel):
    """One cell read back from a worksheet.

    Attributes:
        kind (str): The ``t`` attribute, ``n`` when absent.
        value (str): The text of the ``v`` element, empty for an inline string.
        style (Style): The resolved style.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    value: str
    style: Style


def _argb(token: Token) -> str:
    """Give the light value of a solid ``#rrggbb`` token as an opaque ``AARRGGBB`` colour.

    Args:
        token (Token): The token.

    Returns:
        str: ``FF`` and the upper-case hex digits.
    """
    light = token.value("light")
    assert light.startswith("#")
    assert len(light) == len("#rrggbb")
    return "FF" + light[1:].upper()


def _parse(data: bytes) -> ET.Element:
    """Parse XML that the unit under test wrote.

    Args:
        data (bytes): The XML part.

    Returns:
        ET.Element: The root element.
    """
    return ET.fromstring(data)  # noqa: S314  # the bytes come from the unit under test


def _styles(package: zipfile.ZipFile) -> list[Style]:
    """Resolve every ``cellXfs`` entry of the workbook; none without a styles part.

    Args:
        package (zipfile.ZipFile): The open workbook.

    Returns:
        list[Style]: One style per ``xf`` index.
    """
    if "xl/styles.xml" not in package.namelist():
        return []
    root = _parse(package.read("xl/styles.xml"))
    fonts = list(root.iter(f"{MAIN}font"))
    fills = list(root.iter(f"{MAIN}fill"))
    cell_xfs = root.find(f"{MAIN}cellXfs")
    assert cell_xfs is not None
    styles: list[Style] = []
    for xf in cell_xfs.iter(f"{MAIN}xf"):
        font = fonts[int(xf.get("fontId", "0"))]
        colour = font.find(f"{MAIN}color")
        pattern = fills[int(xf.get("fillId", "0"))].find(f"{MAIN}patternFill")
        solid = pattern is not None and pattern.get("patternType") == "solid"
        foreground = pattern.find(f"{MAIN}fgColor") if pattern is not None else None
        styles.append(
            Style(
                bold=font.find(f"{MAIN}b") is not None,
                colour=None if colour is None else colour.get("rgb"),
                fill=foreground.get("rgb") if solid and foreground is not None else None,
                number_format=int(xf.get("numFmtId", "0")),
            )
        )
    return styles


def _read(data: bytes) -> dict[str, list[list[ReadCell]]]:
    """Read every cell of a workbook with its resolved style.

    Args:
        data (bytes): The workbook.

    Returns:
        dict[str, list[list[ReadCell]]]: Sheet name -> rows -> cells in column order.
    """
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        styles = _styles(package)
        workbook = _parse(package.read("xl/workbook.xml"))
        relations = _parse(package.read("xl/_rels/workbook.xml.rels"))
        targets = {
            rel.get("Id"): rel.get("Target") for rel in relations.iter(f"{PACKAGE_REL}Relationship")
        }
        sheets: dict[str, list[list[ReadCell]]] = {}
        for sheet in workbook.iter(f"{MAIN}sheet"):
            root = _parse(package.read(f"xl/{targets[sheet.get(f'{REL}id')]}"))
            sheets[sheet.get("name", "")] = [
                [
                    ReadCell(
                        kind=cell.get("t", "n"),
                        value=cell.findtext(f"{MAIN}v") or "",
                        style=styles[int(cell.get("s", "0"))] if styles else UNSTYLED,
                    )
                    for cell in row.iter(f"{MAIN}c")
                ]
                for row in root.iter(f"{MAIN}row")
            ]
    return sheets


@pytest.fixture(scope="module")
def report() -> Report:
    return build_report(gaussian_fit(), title="Gaussian, on a line", units=UNITS)


def _header_style() -> Style:
    """Give the header style the tokens ask for.

    Returns:
        Style: Bold from ``weight-semibold``, ``text-primary`` on ``surface-page``, ``General``.
    """
    return Style(
        bold=int(WEIGHT_SEMIBOLD) >= BOLD_FROM,
        colour=_argb(TEXT_PRIMARY),
        fill=_argb(SURFACE_PAGE),
        number_format=GENERAL,
    )


def test_the_report_header_rows_take_colour_fill_and_weight_from_the_tokens(
    report: Report,
) -> None:
    sheets = _read(report_xlsx(report))
    assert list(sheets) == ["parameters", "statistics"]
    for rows in sheets.values():
        header = rows[0]
        assert header
        assert {cell.style for cell in header} == {_header_style()}
        assert all(cell.style.fill is None for row in rows[1:] for cell in row)
        assert all(not cell.style.bold for row in rows[1:] for cell in row)


def test_every_numeric_report_cell_carries_a_number_format(report: Report) -> None:
    sheets = _read(report_xlsx(report))
    numeric = [
        cell for rows in sheets.values() for row in rows[1:] for cell in row if cell.kind == "n"
    ]
    assert numeric
    assert all(cell.style.number_format != GENERAL for cell in numeric)
    others = [
        cell for rows in sheets.values() for row in rows[1:] for cell in row if cell.kind != "n"
    ]
    assert all(cell.style.number_format == GENERAL for cell in others)


CELL_KINDS = [
    pytest.param(2.5, "n", "number", id="finite float"),
    pytest.param(-0.0, "n", "number", id="negative zero"),
    pytest.param(1e-300, "n", "number", id="tiny float"),
    pytest.param(81, "n", "number", id="int"),
    pytest.param(2**53, "n", "number", id="largest exact int"),
    pytest.param(2**53 + 1, "inlineStr", "none", id="int beyond 2**53 is text"),
    pytest.param(float("nan"), "inlineStr", "none", id="nan is text"),
    pytest.param(float("inf"), "inlineStr", "none", id="inf is text"),
    pytest.param(True, "b", "none", id="bool"),
    pytest.param("word", "inlineStr", "none", id="text"),
]
"""Decision table: one row per cell kind; only a numeric cell carries a number format."""


@pytest.mark.parametrize(("value", "kind", "number_format"), CELL_KINDS)
def test_only_numeric_cells_carry_a_number_format_and_keep_their_value(
    value: Cell, kind: str, number_format: str
) -> None:
    sheet = Sheet(name="t", header=("a",), rows=((value,),))
    header, (cell,) = _read(xlsx_workbook((sheet,)))["t"]
    assert [item.style for item in header] == [_header_style()]
    assert cell.kind == kind
    assert (cell.style.number_format != GENERAL) is (number_format == "number")
    if isinstance(value, float) and math.isfinite(value):
        assert cell.value == repr(value)


def test_an_int_and_a_float_have_different_number_formats() -> None:
    sheet = Sheet(name="t", header=("a", "b"), rows=((81, 2.5),))
    _, (whole, real) = _read(xlsx_workbook((sheet,)))["t"]
    assert whole.style.number_format != real.style.number_format
