"""The CSV tables of a report read back to the same numbers."""

import csv
import hashlib
import io
import re
import zipfile
from xml.etree import ElementTree as ET

import pytest
from tests.report_fit import UNITS, gaussian_fit, hand_built, pinned_report

from spectrafit.fitting.types import FitResult
from spectrafit.model.components import FittedParameter
from spectrafit.project.conditions import Condition
from spectrafit.project.csv_export import CSV_COLUMNS
from spectrafit.project.uncertainty import NoSigma, Sigma
from spectrafit.report.build import build_report
from spectrafit.report.model import Report, ReportError
from spectrafit.report.tables import (
    PARAMETERS_COLUMNS,
    STATISTICS_COLUMNS,
    Sheet,
    parameters_csv,
    report_xlsx,
    statistics_csv,
    xlsx_workbook,
)

RESULT_HASH = "sha256:" + "ab" * 32
MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PACKAGE_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"

type Cell = tuple[str, str]
"""Type attribute (``n`` when absent) and text of one cell of a sheet."""


@pytest.fixture(scope="module")
def fit() -> FitResult:
    return gaussian_fit()


@pytest.fixture(scope="module")
def report(fit: FitResult) -> Report:
    return build_report(fit, title="Gaussian, on a line", units=UNITS)


def _read(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text, newline="")))


def test_both_tables_exist_for_every_report_and_the_formatter_is_not_used(report: Report) -> None:
    edge = build_report(
        hand_built((FittedParameter(name="a.b", value=1.0, engine_sigma=None, vary=False),)),
        title="x",
    )
    for subject in (report, edge):
        assert parameters_csv(subject).startswith(",".join(PARAMETERS_COLUMNS) + "\n")
        assert statistics_csv(subject).startswith(",".join(STATISTICS_COLUMNS) + "\n")
        assert "±" not in parameters_csv(subject)
        assert "±" not in statistics_csv(subject)


def test_the_parameters_read_back_to_identical_floats(fit: FitResult, report: Report) -> None:
    rows = [row for row in _read(parameters_csv(report)) if row["record"] == "parameter"]
    assert len(rows) == len(fit.outcome.parameters)
    for row, cell in zip(rows, fit.outcome.parameters, strict=True):
        assert row["record"] == "parameter"
        assert row["name"] == cell.name
        assert float(row["value"]) == cell.value
        assert row["value"] == repr(cell.value)
        assert cell.engine_sigma is not None
        assert float(row["sigma"]) == cell.engine_sigma
        assert row["sigma_method"] == "engine_covariance"
        assert row["unit"] == UNITS[cell.name]
        assert row["provenance"] == report.provenance.request_digest


def test_the_parameter_table_begins_with_the_columns_of_the_project_export() -> None:
    assert (*CSV_COLUMNS, "dependency", "dependency_withheld") == PARAMETERS_COLUMNS


def test_a_missing_sigma_is_an_empty_cell() -> None:
    cells = (
        FittedParameter(name="a.fixed", value=1.5, engine_sigma=None, vary=False),
        FittedParameter(name="a.zero", value=2.5, engine_sigma=0.0, vary=True),
    )
    rows = _read(parameters_csv(build_report(hand_built(cells), title="t")))
    assert (rows[0]["sigma"], rows[0]["sigma_method"], rows[0]["sigma_withheld"]) == ("", "", "")
    assert (rows[1]["sigma"], rows[1]["sigma_method"], rows[1]["sigma_withheld"]) == (
        "",
        "",
        "zero_sigma",
    )


def test_the_statistics_table_has_a_row_per_field_and_floats_read_back(
    fit: FitResult, report: Report
) -> None:
    rows = _read(statistics_csv(report))
    by_key = {(row["section"], row["key"]): row["value"] for row in rows}
    assert len(by_key) == len(rows)
    for name, _ in report.statistics:
        shown = name not in {"deviance", "unseen"}  # a least-squares fit
        assert (("statistics", name) in by_key) is shown
    assert by_key["statistics", "at_rest_here"] == report.at_rest()
    for name, _ in report.provenance:
        assert ("provenance", name) in by_key
    assert float(by_key["statistics", "rss"]) == fit.outcome.rss
    assert float(by_key["statistics", "chi2"]) == fit.stationarity.chi2
    assert float(by_key["statistics", "tau"]) == fit.stationarity.tau
    assert by_key["statistics", "n_points"] == "81"
    assert by_key["provenance", "request_digest"] == report.provenance.request_digest
    assert by_key["report", "title"] == "Gaussian, on a line"
    assert by_key["report", "door"] == "library"


def test_a_missing_number_and_a_warning_in_the_statistics_table() -> None:
    cells = (FittedParameter(name="a.b", value=1.0, engine_sigma=0.5, vary=True),)
    rows = _read(statistics_csv(build_report(hand_built(cells, passed=False, dof=0), title="t")))
    by_key = {(row["section"], row["key"]): row["value"] for row in rows}
    assert by_key["statistics", "reduced_chi2"] == ""
    assert by_key["statistics", "stationarity_passed"] == "False"
    assert by_key["warning", "non_stationary_endpoint"] == "the endpoint is not stationary"


def _column(reference: str) -> int:
    """Return the zero-based column of a reference such as ``AB12``."""
    letters = re.fullmatch(r"([A-Z]+)[0-9]+", reference)
    assert letters is not None
    index = 0
    for letter in letters[1]:
        index = index * 26 + ord(letter) - ord("A") + 1
    return index - 1


def _unescape(text: str) -> str:
    """Read ``_xHHHH_`` runs the way a spreadsheet program does.

    Args:
        text (str): The text of an inline string.

    Returns:
        str: The text with each run replaced by the character it names.
    """
    return re.sub(r"_x([0-9A-Fa-f]{4})_", lambda found: chr(int(found[1], 16)), text)


def _parse(data: bytes) -> ET.Element:
    """Parse XML that the unit under test wrote.

    Args:
        data (bytes): The XML part.

    Returns:
        ET.Element: The root element.
    """
    return ET.fromstring(data)  # noqa: S314  # the bytes come from the unit under test


def _read_xlsx(data: bytes) -> dict[str, list[dict[int, Cell]]]:
    """Read a workbook with the standard library only.

    Args:
        data (bytes): The workbook.

    Returns:
        dict[str, list[dict[int, Cell]]]: Sheet name -> rows of column -> cell.
    """
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        workbook = _parse(package.read("xl/workbook.xml"))
        relations = _parse(package.read("xl/_rels/workbook.xml.rels"))
        targets = {
            rel.get("Id"): rel.get("Target") for rel in relations.iter(f"{PACKAGE_REL}Relationship")
        }
        sheets: dict[str, list[dict[int, Cell]]] = {}
        for sheet in workbook.iter(f"{MAIN}sheet"):
            target = targets[sheet.get(f"{REL}id")]
            root = _parse(package.read(f"xl/{target}"))
            rows: list[dict[int, Cell]] = []
            for row in root.iter(f"{MAIN}row"):
                cells: dict[int, Cell] = {}
                for cell in row.iter(f"{MAIN}c"):
                    kind = cell.get("t", "n")
                    text = (
                        _unescape("".join(t.text or "" for t in cell.iter(f"{MAIN}t")))
                        if kind == "inlineStr"
                        else (cell.findtext(f"{MAIN}v") or "")
                    )
                    cells[_column(cell.get("r", ""))] = (kind, text)
                rows.append(cells)
            sheets[sheet.get("name", "")] = rows
    return sheets


def test_the_workbook_has_the_two_tables_as_sheets_with_the_same_numbers(
    fit: FitResult, report: Report
) -> None:
    sheets = _read_xlsx(report_xlsx(report))
    assert list(sheets) == ["parameters", "statistics"]
    for name, text in (
        ("parameters", parameters_csv(report)),
        ("statistics", statistics_csv(report)),
    ):
        table = list(csv.reader(io.StringIO(text, newline="")))
        rows = sheets[name]
        assert len(rows) == len(table)
        for csv_row, cells in zip(table, rows, strict=True):
            for column, csv_cell in enumerate(csv_row):
                if csv_cell == "":
                    assert column not in cells
                else:
                    kind, shown = cells[column]
                    assert shown == (
                        {"True": "1", "False": "0"}[csv_cell] if kind == "b" else csv_cell
                    )
            assert set(cells) <= set(range(len(csv_row)))
    values = sheets["parameters"][1 : 1 + len(fit.outcome.parameters)]
    for cells, cell in zip(values, fit.outcome.parameters, strict=True):
        assert cells[2][0] == "n"
        assert float(cells[2][1]) == cell.value
        assert cell.engine_sigma is not None
        assert cells[3][0] == "n"
        assert float(cells[3][1]) == cell.engine_sigma
        assert cells[1] == ("inlineStr", cell.name)
    by_key = {(row[0][1], row[1][1]): row[2] for row in sheets["statistics"][1:] if 2 in row}
    assert by_key["statistics", "rss"] == ("n", repr(fit.outcome.rss))
    assert by_key["statistics", "stationarity_passed"][0] == "b"
    assert by_key["statistics", "n_points"] == ("n", "81")
    assert by_key["report", "title"] == ("inlineStr", "Gaussian, on a line")


def test_the_workbook_bytes_depend_on_the_report_only(report: Report) -> None:
    data = report_xlsx(report)
    assert report_xlsx(report) == data
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        infos = package.infolist()
        assert infos[0].filename == "[Content_Types].xml"
        assert {info.date_time for info in infos} == {(1980, 1, 1, 0, 0, 0)}
        assert {info.compress_type for info in infos} == {zipfile.ZIP_STORED}
        assert {info.create_system for info in infos} == {3}
        assert {info.external_attr for info in infos} == {0o600 << 16}
        assert package.testzip() is None


def test_a_workbook_cell_keeps_its_type_and_what_a_spreadsheet_cannot_hold_is_refused() -> None:
    sheet = Sheet(
        name="t",
        header=("a", "b", "c", "d", "e", "f", "g"),
        rows=((1, 2.5, True, False, None, 'x <&> "y"', float("nan")),),
    )
    cells = _read_xlsx(xlsx_workbook((sheet,)))["t"][1]
    assert cells == {
        0: ("n", "1"),
        1: ("n", "2.5"),
        2: ("b", "1"),
        3: ("b", "0"),
        5: ("inlineStr", 'x <&> "y"'),
        6: ("inlineStr", "nan"),
    }
    assert _read_xlsx(
        xlsx_workbook((Sheet(name="t", header=("a",), rows=((-0.0,), (float("-inf"),))),))
    )["t"][1:] == [{0: ("n", "-0.0")}, {0: ("inlineStr", "-inf")}]
    exact = _read_xlsx(
        xlsx_workbook((Sheet(name="t", header=("a",), rows=((2**53,), (-(2**53),), (2**53 + 1,))),))
    )["t"][1:]
    assert exact == [
        {0: ("n", str(2**53))},
        {0: ("n", str(-(2**53)))},
        {0: ("inlineStr", str(2**53 + 1))},
    ]
    for bad in ("a\x00b", "a\ufffeb", "x" * 32768):
        with pytest.raises(ReportError, match=r"Next step: "):
            xlsx_workbook((Sheet(name="t", header=("a",), rows=((bad,),)),))


def test_a_wide_table_uses_spreadsheet_column_letters() -> None:
    width = 30
    sheet = Sheet(name="wide", header=tuple(f"c{i}" for i in range(width)), rows=())
    cells = _read_xlsx(xlsx_workbook((sheet,)))["wide"][0]
    assert [cells[i][1] for i in range(width)] == [f"c{i}" for i in range(width)]
    with zipfile.ZipFile(io.BytesIO(xlsx_workbook((sheet,)))) as package:
        text = package.read("xl/worksheets/sheet1.xml").decode("utf-8")
    assert all(f'r="{ref}1"' in text for ref in ("Z", "AA", "AD"))


def test_a_sheet_name_a_spreadsheet_refuses_is_refused() -> None:
    for name in ("", "a" * 32, "a/b", "[x]", "x:y", "'x", "x'", "History", "q*", "q?", "q\\"):
        with pytest.raises(ReportError, match=r"Next step: "):
            xlsx_workbook((Sheet(name=name, header=("a",), rows=()),))
    twin = (Sheet(name="Same", header=("a",), rows=()), Sheet(name="SAME", header=("a",), rows=()))
    with pytest.raises(ReportError, match=r"Next step: "):
        xlsx_workbook(twin)
    assert list(_read_xlsx(xlsx_workbook((Sheet(name="a" * 31, header=("a",), rows=()),)))) == [
        "a" * 31
    ]


def test_a_table_larger_than_a_spreadsheet_is_refused() -> None:
    columns = Sheet(name="t", header=tuple("c" for _ in range(16385)), rows=())
    with pytest.raises(ReportError, match=r"Next step: "):
        xlsx_workbook((columns,))
    wide = Sheet(name="t", header=("a",), rows=((1,) * 16385,))
    with pytest.raises(ReportError, match=r"Next step: "):
        xlsx_workbook((wide,))
    assert (
        len(_read_xlsx(xlsx_workbook((Sheet(name="t", header=("a",) * 16384, rows=()),)))["t"]) == 1
    )
    rows = Sheet(name="t", header=("a",), rows=((1,),) * 1_048_576)
    with pytest.raises(ReportError, match=r"Next step: "):
        xlsx_workbook((rows,))


def test_the_parameters_table_ends_with_one_condition_row_each(fit: FitResult) -> None:
    conditions = (
        Condition(name="temperature", value=295.15, sigma=0.5, unit="K"),
        Condition(name="pressure", value=1e5, sigma=None, unit="Pa"),
    )
    report = build_report(
        fit, title="t", units=UNITS, conditions=conditions, result_hash=RESULT_HASH
    )
    rows = _read(parameters_csv(report))
    assert len(rows) == len(fit.outcome.parameters) + len(fit.derived) + 2
    digest = RESULT_HASH
    assert digest not in {
        report.provenance.request_digest,
        "sha256:" + report.provenance.request_digest,
    }
    assert [row["record"] for row in rows[-2:]] == ["condition", "condition"]
    assert list(rows[-2].values()) == [
        "condition",
        "temperature",
        "295.15",
        "0.5",
        "",
        "K",
        digest,
        "",
        "",
        "",
        "",
    ]
    assert list(rows[-1].values()) == [
        "condition",
        "pressure",
        "100000.0",
        "",
        "",
        "Pa",
        digest,
        "",
        "",
        "",
        "",
    ]
    sheet = _read_xlsx(report_xlsx(report))["parameters"]
    assert sheet[-2][2] == ("n", "295.15")
    assert sheet[-1][1] == ("inlineStr", "pressure")
    assert 3 not in sheet[-1]


def test_parameters_csv_and_workbook_list_each_derived_quantity_with_sigma_or_a_reason(
    fit: FitResult,
) -> None:
    """Height, area and FWHM follow the parameters as rows of record ``derived``.

    A row with a `Sigma` carries it at full precision with its method; one with a `NoSigma`
    an empty sigma and the reason in ``sigma_withheld``; one without a value an empty value
    and the reason. The workbook holds the same rows, numbers as numeric cells. Conditions
    still close the table.
    """
    height, area, fwhm = fit.derived
    edited = fit.model_copy(
        update={
            "derived": (
                height.model_copy(update={"value": None, "sigma": NoSigma(reason="not_estimated")}),
                area.model_copy(update={"sigma": NoSigma(reason="at_bound")}),
                fwhm,
            )
        }
    )
    condition = Condition(name="temperature", value=295.15, sigma=0.5, unit="K")
    report = build_report(
        edited, title="t", units=UNITS, conditions=(condition,), result_hash=RESULT_HASH
    )
    rows = _read(parameters_csv(report))
    n = len(fit.outcome.parameters)
    assert [row["record"] for row in rows] == ["parameter"] * n + ["derived"] * 3 + ["condition"]
    derived = rows[n : n + 3]
    digest = report.provenance.request_digest
    assert [row["name"] for row in derived] == [height.name, area.name, fwhm.name]
    assert [row["unit"] for row in derived] == [height.unit, area.unit, fwhm.unit]
    assert {row["provenance"] for row in derived} == {digest}
    assert (derived[0]["value"], derived[0]["sigma"], derived[0]["sigma_withheld"]) == (
        "",
        "",
        "not_estimated",
    )
    assert area.value is not None
    assert (derived[1]["value"], derived[1]["sigma"], derived[1]["sigma_withheld"]) == (
        repr(area.value),
        "",
        "at_bound",
    )
    assert isinstance(fwhm.sigma, Sigma)
    assert fwhm.value is not None
    assert (derived[2]["value"], derived[2]["sigma"], derived[2]["sigma_method"]) == (
        repr(fwhm.value),
        repr(fwhm.sigma.value),
        fwhm.sigma.method,
    )
    assert derived[2]["sigma_withheld"] == ""
    assert derived[2]["conditional_on"] == ";".join(fwhm.conditional_on)
    sheet = _read_xlsx(report_xlsx(report))["parameters"]
    assert sheet[1 + n][0] == ("inlineStr", "derived")
    assert 2 not in sheet[1 + n]
    assert sheet[2 + n][2] == ("n", repr(area.value))
    assert sheet[3 + n][3] == ("n", repr(fwhm.sigma.value))


BOOK_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"
STYLES_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"
SHEET_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"
RELS_TYPE = "application/vnd.openxmlformats-package.relationships+xml"
DECLARATION = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
DOCUMENT = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def test_the_package_parts_declare_what_a_spreadsheet_program_looks_for(report: Report) -> None:
    with zipfile.ZipFile(io.BytesIO(report_xlsx(report))) as package:
        names = package.namelist()
        assert names == [
            "[Content_Types].xml",
            "_rels/.rels",
            "xl/workbook.xml",
            "xl/_rels/workbook.xml.rels",
            "xl/styles.xml",
            "xl/worksheets/sheet1.xml",
            "xl/worksheets/sheet2.xml",
        ]
        parts = {name: package.read(name).decode("utf-8") for name in names}
    assert all(text.startswith(DECLARATION) for text in parts.values())
    types = _parse(parts["[Content_Types].xml"].encode("utf-8"))
    ns = "{http://schemas.openxmlformats.org/package/2006/content-types}"
    assert types.tag == f"{ns}Types"
    defaults = {e.get("Extension"): e.get("ContentType") for e in types.iter(f"{ns}Default")}
    assert defaults == {"rels": RELS_TYPE, "xml": "application/xml"}
    overrides = {e.get("PartName"): e.get("ContentType") for e in types.iter(f"{ns}Override")}
    assert overrides == {
        "/xl/workbook.xml": BOOK_TYPE,
        "/xl/styles.xml": STYLES_TYPE,
        "/xl/worksheets/sheet1.xml": SHEET_TYPE,
        "/xl/worksheets/sheet2.xml": SHEET_TYPE,
    }
    root = _parse(parts["_rels/.rels"].encode("utf-8"))
    links = [(e.get("Type"), e.get("Target")) for e in root.iter(f"{PACKAGE_REL}Relationship")]
    assert links == [(f"{DOCUMENT}/officeDocument", "xl/workbook.xml")]
    book = _parse(parts["xl/_rels/workbook.xml.rels"].encode("utf-8"))
    links = [
        (e.get("Id"), e.get("Type"), e.get("Target"))
        for e in book.iter(f"{PACKAGE_REL}Relationship")
    ]
    assert links == [
        ("rId1", f"{DOCUMENT}/worksheet", "worksheets/sheet1.xml"),
        ("rId2", f"{DOCUMENT}/worksheet", "worksheets/sheet2.xml"),
        ("rId3", f"{DOCUMENT}/styles", "styles.xml"),
    ]
    assert f'xmlns="{MAIN[1:-1]}"' in parts["xl/workbook.xml"]
    assert f'xmlns:r="{DOCUMENT}"' in parts["xl/workbook.xml"]
    assert 'sheetId="2" r:id="rId2"' in parts["xl/workbook.xml"]
    assert 'xml:space="preserve"' in parts["xl/worksheets/sheet1.xml"]


def test_text_reads_back_unchanged_in_a_spreadsheet_program() -> None:
    texts = (
        " lead and trail ",
        "_x0041_",
        "_x005F_x0041_",
        "a\rb",
        "a\r\nb",
        "_x",
        "_x00G1_x",
        "=1+1",
    )
    sheet = Sheet(name="t", header=("a",), rows=tuple((text,) for text in texts))
    rows = _read_xlsx(xlsx_workbook((sheet,)))["t"][1:]
    assert [row[0] for row in rows] == [("inlineStr", text) for text in texts]
    with zipfile.ZipFile(io.BytesIO(xlsx_workbook((sheet,)))) as package:
        raw = package.read("xl/worksheets/sheet1.xml").decode("utf-8")
    assert '<t xml:space="preserve">_x005F_x0041_</t>' in raw
    assert '<t xml:space="preserve">a_x000D_b</t>' in raw
    assert "\r" not in raw


def test_a_text_of_the_longest_size_is_kept_and_the_refusals_say_why() -> None:
    longest = "x" * 32767
    sheet = Sheet(name="t", header=("a",), rows=((longest,),))
    assert _read_xlsx(xlsx_workbook((sheet,)))["t"][1][0] == ("inlineStr", longest)
    cell = (
        r"the text .* cannot be stored in a spreadsheet cell\. "
        r"Next step: remove control characters and keep it under 32768 characters\."
    )
    for bad in ("x" * 32768, "a\x00b", "a\ufffeb"):
        with pytest.raises(ReportError, match=cell):
            xlsx_workbook((Sheet(name="t", header=("a",), rows=((bad,),)),))
    name = r"the sheet name .* is not a valid spreadsheet name\. Next step: use 1 to 31 characters"
    for bad in ("a\nb", "a\tb", "a\rb", "a\x00", ""):
        with pytest.raises(ReportError, match=name):
            xlsx_workbook((Sheet(name=bad, header=("a",), rows=()),))


PINNED_WORKBOOK_SHA256 = "81d860c1d3a4a6ea50572b658637e0e9c7ac282e565bca1f4cb0c617d8fb2ba2"


def test_the_workbook_of_the_pinned_report_has_these_exact_bytes() -> None:
    assert hashlib.sha256(report_xlsx(pinned_report())).hexdigest() == PINNED_WORKBOOK_SHA256


def test_a_sheet_name_with_an_escape_run_is_written_escaped() -> None:
    data = xlsx_workbook((Sheet(name="_x0041_a", header=("a",), rows=()),))
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        workbook = package.read("xl/workbook.xml").decode("utf-8")
    assert 'name="_x005F_x0041_a"' in workbook
    assert list(_read_xlsx(data)) == ["_x005F_x0041_a"]
