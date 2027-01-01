"""The parameter table of a report shows how strongly each parameter depends on the others.

It is the number, or the reason there is none, that the other doors show for the same fit, in every
format of the report and in its table files. A report written before the column existed is read,
rendered and checked without it: two renderings of such a report are kept as files.
"""

import asyncio
import csv
import hashlib
import io
import json
import re
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Final
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from fastmcp import Client
from pydantic import ValidationError
from tests.report_facts import (
    Facts,
    expected_facts,
    facts_from_html,
    facts_from_markdown,
    facts_from_notebook,
)
from tests.report_fit import hand_built, pinned_report

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum
from spectrafit.fitting.dependency import dependency_text, parameter_dependencies
from spectrafit.fitting.sigma_policy import tied_parameters
from spectrafit.mcp import build_server
from spectrafit.model.components import (
    FitModel,
    FittedParameter,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    ParamRef,
    RatioTie,
    qualified,
)
from spectrafit.notebook import mime_bundle
from spectrafit.report.build import build_report, content_digest
from spectrafit.report.bundle import CHECKSUMS_NAME, verify_bundle, write_bundle
from spectrafit.report.model import ParameterRow, Report
from spectrafit.report.renderers import render_html, render_json, render_markdown, render_notebook
from spectrafit.report.tables import parameters_csv, report_xlsx, statistics_csv

GOLDEN: Final = Path(__file__).parent / "golden" / "report"
OLD_JSON: Final = GOLDEN / "without_dependency.json.golden"
OLD_MARKDOWN: Final = GOLDEN / "without_dependency.md.golden"
OLD_DIGEST: Final = "423be5b346121f19f9a22a5cff281cbccd095883c3c0f8c49575784957b3e1a7"
"""`content_digest` of the stored report, worked out by the version that had no such column."""
AXIS: Final = np.linspace(-8.0, 8.0, 81)
SHEET: Final = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
KEYS: Final = ("dependency", "dependency_withheld", "dependency_text")
PEAKS: Final = ("p2", "p1", "p0")
"""Names whose alphabetical order is not the order of the fit."""


def _html_facts(text: str) -> Facts:
    return facts_from_html(text)[0]


def _request() -> FitRequest:
    """Build three close peaks: one free, one of fixed width, one whose height follows the first.

    Returns:
        FitRequest: A request whose fit shows numbers, ``fixed`` and ``tied``.
    """
    peaks = [
        GaussianPeak(
            id=PEAKS[place],
            amplitude=ParameterSpec(value=1.05 if place < 2 else 1.0, vary=place < 2),
            center=ParameterSpec(value=1.05 * centre),
            sigma=ParameterSpec(value=1.0, min=0.05, vary=place != 1),
        )
        for place, centre in enumerate((-1.5, 0.0, 2.0))
    ]
    first, last = (
        ParamRef(kind="gaussian", id=name, param="amplitude") for name in (PEAKS[0], PEAKS[2])
    )
    clean = sum(np.exp(-0.5 * (AXIS - centre) ** 2) for centre in (-1.5, 0.0, 2.0))
    y = clean + np.random.default_rng(3).normal(0.0, 1e-3, AXIS.size)
    return FitRequest(
        model=FitModel(
            components=tuple(peaks), ties=(RatioTie(target=last, source=first, factor=1.0),)
        ),
        data=FitData(
            x=tuple(AXIS.tolist()),
            y=tuple(y.tolist()),
            sigma=(1e-3,) * AXIS.size,
            axis_unit="eV",
            value_unit="counts",
        ),
    )


@pytest.fixture(scope="module")
def fit() -> FitResult:
    return fit_spectrum(_request())


@pytest.fixture(scope="module")
def report(fit: FitResult) -> Report:
    return build_report(fit, title="Three peaks")


def _texts(fit: FitResult) -> dict[str, str]:
    """Give the text the other doors show for each parameter of a fit.

    Args:
        fit (FitResult): The fit.

    Returns:
        dict[str, str]: The text by parameter name, in the order of the fit.
    """
    tied = tied_parameters(fit)
    return {
        entry.name: dependency_text(entry, tied_to=tied.get(entry.name))
        for entry in parameter_dependencies(fit)
    }


def test_each_row_holds_the_number_or_the_reason_of_its_own_parameter(
    fit: FitResult, report: Report
) -> None:
    found = parameter_dependencies(fit)
    assert [(row.name, row.dependency, row.dependency_withheld) for row in report.parameters] == [
        (entry.name, entry.dependency, entry.dependency_withheld) for entry in found
    ]
    assert {row.name: row.dependency_text for row in report.parameters} == _texts(fit)
    peaks = fit.request.model.components
    shown = {row.name: row for row in report.parameters}
    assert shown[qualified(peaks[1], "sigma")].dependency_text == "not available (fixed)"
    tied = shown[qualified(peaks[2], "amplitude")]
    assert tied.dependency_text == f"not available (tied to {qualified(peaks[0], 'amplitude')})"
    numbers = [row.dependency for row in report.parameters if row.dependency is not None]
    assert len(set(numbers)) == len(numbers) == 7  # no two alike, so a swapped row is seen


def test_the_rows_keep_the_order_of_the_fit(fit: FitResult, report: Report) -> None:
    names = [row.name for row in report.parameters]
    assert names == [
        f"{peak}.{part}" for peak in PEAKS for part in ("amplitude", "center", "sigma")
    ]
    assert names != sorted(names)
    assert names == [entry.name for entry in parameter_dependencies(fit)]


def test_a_dependency_too_close_to_one_is_named_as_not_resolved() -> None:
    """Far from zero, slope and intercept of the background can hardly be told apart."""
    x = 5e6 + np.linspace(-8.0, 8.0, 161)
    clean = 2.0 * np.exp(-0.5 * (x - 5e6) ** 2) + 1.0 + 1e-8 * x
    y = clean + np.random.default_rng(5).normal(0.0, 0.01, x.size)
    peak = GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=2.0),
        center=ParameterSpec(value=5e6),
        sigma=ParameterSpec(value=1.0, min=0.05),
    )
    level = LinearBackground(
        id="bg", slope=ParameterSpec(value=1e-8), intercept=ParameterSpec(value=1.0)
    )
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(0.01,) * x.size,
        axis_unit="eV",
        value_unit="counts",
    )
    request = FitRequest(model=FitModel(components=(peak, level)), data=data)
    rows = build_report(fit_spectrum(request), title="t").parameters
    assert all(row.sigma is not None for row in rows)
    assert {row.dependency_withheld for row in rows} == {"not_resolved"}
    assert {row.dependency_text for row in rows} == {"not available (not_resolved)"}


def test_a_reason_with_the_text_of_a_number_is_refused(report: Report) -> None:
    row = next(row for row in report.parameters if row.dependency_withheld is not None)
    with pytest.raises(ValidationError, match="does not show its dependency"):
        ParameterRow.model_validate(row.model_dump() | {"dependency_text": "0.99"})


def test_a_fit_without_a_covariance_says_so_in_the_report() -> None:
    cells = (
        FittedParameter(name="a.free", value=2.0, engine_sigma=0.5, vary=True),
        FittedParameter(name="a.zero", value=2.5, engine_sigma=0.0, vary=True),
    )
    rows = build_report(hand_built(cells), title="t").parameters
    assert [(row.dependency, row.dependency_withheld) for row in rows] == [
        (None, "no_covariance"),
        (None, "zero_sigma"),
    ]
    assert [row.dependency_text for row in rows] == [
        "not available (no_covariance)",
        "not available (zero_sigma)",
    ]


@pytest.mark.parametrize(
    ("render", "read"),
    [
        (render_markdown, facts_from_markdown),
        (render_html, _html_facts),
        (render_notebook, facts_from_notebook),
    ],
    ids=["markdown", "html", "notebook"],
)
def test_the_parameter_table_has_the_column_in_every_format(
    fit: FitResult, report: Report, render: Callable[[Report], str], read: Callable[[str], Facts]
) -> None:
    facts = read(render(report))
    for place, (name, text) in enumerate(_texts(fit).items()):
        assert facts[f"Parameters/{place}/name"] == name
        assert facts[f"Parameters/{place}/dependency"] == text
    assert facts == expected_facts(report)


def test_the_html_sets_the_column_as_numbers_also_beside_a_robust_error() -> None:
    request = _request()
    bare = request.model_copy(update={"data": request.data.model_copy(update={"sigma": None})})
    for given, columns in ((request, 5), (bare, 6)):
        page = render_html(build_report(fit_spectrum(given), title="t"))
        table = page.split("<h2>Parameters</h2>", 1)[1]
        head = table.split("<thead>", 1)[1].split("</thead>", 1)[0]
        assert head.count("<th") - head.count("<thead") == columns
        assert '<th class="num">dependency</th>' in head
        assert "<th>unit</th>" in head


def test_the_json_holds_the_number_or_the_reason_and_the_text(report: Report) -> None:
    rows = json.loads(render_json(report))["parameters"]
    for row, written in zip(report.parameters, rows, strict=True):
        given = {key: getattr(row, key) for key in KEYS if getattr(row, key) is not None}
        assert {key: written[key] for key in KEYS if key in written} == given
        assert len(given) == 2
    assert Report.model_validate_json(render_json(report)) == report


def _workbook_rows(data: bytes) -> list[dict[str, str]]:
    """Read the parameter sheet of a workbook.

    Args:
        data (bytes): The workbook.

    Returns:
        list[dict[str, str]]: The text of each cell by its column letters, one entry per row.
    """
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        root = ET.fromstring(package.read("xl/worksheets/sheet1.xml"))  # noqa: S314  # the bytes come from the unit under test
    return [
        {cell.get("r", "").rstrip("0123456789"): "".join(cell.itertext()) for cell in row}
        for row in root.iter(f"{SHEET}row")
    ]


def test_the_table_files_have_the_number_and_the_reason(
    fit: FitResult, report: Report, tmp_path: Path
) -> None:
    bundle = write_bundle(report, tmp_path / "out")
    text = (bundle.directory / "parameters.csv").read_text(encoding="utf-8")
    assert text == parameters_csv(report)
    rows = list(csv.DictReader(io.StringIO(text, newline="")))
    head = text.splitlines()[0]
    assert head.endswith(",sigma_withheld,conditional_on,dependency,dependency_withheld")
    found = parameter_dependencies(fit)
    cells = [
        ("" if e.dependency is None else repr(e.dependency), e.dependency_withheld or "")
        for e in found
    ]
    assert [(r["dependency"], r["dependency_withheld"]) for r in rows[: len(found)]] == cells
    assert {(r["dependency"], r["dependency_withheld"]) for r in rows[len(found) :]} == {("", "")}
    sheet = _workbook_rows((bundle.directory / "report.xlsx").read_bytes())
    assert (sheet[0]["J"], sheet[0]["K"]) == ("dependency", "dependency_withheld")
    assert [(r.get("J", ""), r.get("K", "")) for r in sheet[1 : 1 + len(found)]] == cells
    assert verify_bundle(bundle.directory) == ()


def test_the_command_line_the_notebook_and_an_agent_show_the_report_as_the_fit(
    fit: FitResult, report: Report, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    given = _request().model_dump(mode="json")
    path = tmp_path / "request.json"
    path.write_text(json.dumps(given), encoding="utf-8")
    call = ["report", "build-report", "--title", "Three peaks", "--request", f"@{path}"]
    assert run_cli(app, call) == codes.OK
    plain = capsys.readouterr().out
    view = mime_bundle(report)
    assert view is not None
    for shown in (plain, re.sub(r"\n +\(", " (", view.plain)):  # the view breaks a long line
        lines = [line for line in shown.splitlines() if "; dependency: " in line]
        assert [line.split("; dependency: ")[1].strip() for line in lines] == [
            *_texts(fit).values()
        ]
        assert all(name in line for name, line in zip(_texts(fit), lines, strict=True))

    async def built() -> Report:
        async with Client(build_server()) as client:
            step = {"request": given, "title": "Three peaks"}
            answer = await client.call_tool("report_build_report", {"step": step})
        return Report.model_validate(answer.structured_content)

    assert run_cli(app, [*call, "--json"]) == codes.OK
    from_cli = Report.model_validate_json(capsys.readouterr().out)
    for door in (from_cli, asyncio.run(built()), sf.build_report(request=_request(), title="x")):
        assert door.parameters == report.parameters


def _changed(row: ParameterRow, **change: str | float | None) -> dict[str, object]:
    return {**row.model_dump(), **change}


def test_a_row_needs_one_of_number_and_reason_with_its_text(report: Report) -> None:
    number = next(row for row in report.parameters if row.dependency is not None)
    reason = next(row for row in report.parameters if row.dependency is None)
    for bad, message in (
        (_changed(number, dependency_withheld="not_resolved"), "a number or a reason"),
        (_changed(number, dependency=None), "a number or a reason"),
        (_changed(number, dependency_text=None), "a number or a reason"),
        (_changed(reason, dependency_text=None), "a number or a reason"),
        (_changed(number, dependency=1.0), "less than 1"),
        (_changed(number, dependency=-0.1), "greater than or equal to 0"),
        (
            _changed(reason, dependency=0.5, dependency_withheld=None),
            "shows no error, so it has no dependency",
        ),
        (_changed(number, dependency_text="0.123"), "does not show its dependency"),
    ):
        with pytest.raises(ValidationError, match=message):
            ParameterRow.model_validate(bad)


def test_a_report_has_the_column_for_every_parameter_or_for_none(report: Report) -> None:
    first, *others = report.parameters
    bare = first.model_copy(update=dict.fromkeys(KEYS))
    with pytest.raises(ValidationError, match="every parameter or none"):
        Report.model_validate({**report.model_dump(), "parameters": (bare, *others)})


def test_a_report_stored_before_the_column_reads_and_verifies_as_before(tmp_path: Path) -> None:
    stored = OLD_JSON.read_text(encoding="utf-8")
    old = Report.model_validate_json(stored)
    assert all(row.dependency_text is None for row in old.parameters)
    assert render_json(old) == stored
    assert render_markdown(old) == OLD_MARKDOWN.read_text(encoding="utf-8")
    assert content_digest(old) == OLD_DIGEST
    (tmp_path / "report.json").write_text(stored, encoding="utf-8")
    listed = hashlib.sha256(stored.encode()).hexdigest()
    (tmp_path / CHECKSUMS_NAME).write_text(f"{listed}  report.json\n", encoding="utf-8")
    assert verify_bundle(tmp_path) == ()
    (row, _) = csv.DictReader(io.StringIO(parameters_csv(old), newline=""))
    assert (row["dependency"], row["dependency_withheld"]) == ("", "")
    view = mime_bundle(old)
    assert view is not None
    assert "dependency" not in view.plain


def test_only_the_parameter_rows_of_a_new_report_differ_from_an_old_one() -> None:
    old = Report.model_validate_json(OLD_JSON.read_text(encoding="utf-8"))
    new = pinned_report()
    assert content_digest(new) != content_digest(old)
    bare = tuple(row.model_copy(update=dict.fromkeys(KEYS)) for row in new.parameters)
    assert new.model_copy(update={"parameters": bare}) == old
    assert statistics_csv(new) == statistics_csv(old)
    assert report_xlsx(new) != report_xlsx(old)
