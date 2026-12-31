"""One report builder for every door: the same golden request gives one content digest.

The golden analysis is the seeded Gaussian on a line of `tests/report_fit.py`, sent whole and
inline (no project). The CLI leg runs the real `sf` application on the request as an ``@file``
and parses the report from standard output only; the notebook leg calls the facade
`sf.build_report`; the MCP leg calls the generated view tool `report_build_report` through the
in-memory client in both protocol modes, under the server's strict input validation. Each report
records its own door, and the content digest leaves the door out.
"""

import asyncio
import json
from pathlib import Path
from typing import ClassVar, Literal, assert_type, override

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, ValidationError
from tests.report_fit import UNITS, gaussian_request

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.errors import SpectraFitError
from spectrafit.fitting import FitData, FitRequest
from spectrafit.mcp import build_server
from spectrafit.model.background import DeclaredSubtraction
from spectrafit.model.components import (
    QualifiedNameError,
    UnknownComponentError,
    UnknownParameterError,
    parse_qualified,
)
from spectrafit.report.build import content_digest
from spectrafit.report.build_step import ParameterUnit, ReportBuild
from spectrafit.report.model import Report
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, run_step

TITLE = "Gaussian on a line"
UNIT_ENTRIES = tuple(ParameterUnit(name=name, unit=unit) for name, unit in UNITS.items())


def _units_json() -> str:
    return json.dumps([entry.model_dump() for entry in UNIT_ENTRIES])


@pytest.fixture(scope="module")
def request_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("golden") / "request.json"
    path.write_text(gaussian_request().model_dump_json(), encoding="utf-8")
    return path


def _from_cli(capsys: pytest.CaptureFixture[str], request_file: Path, title: str) -> Report:
    args = [
        "report",
        "build-report",
        "--request",
        f"@{request_file}",
        "--title",
        title,
        "--units",
        _units_json(),
        "--json",
    ]
    code = run_cli(app, args)
    captured = capsys.readouterr()
    assert (code, captured.err) == (codes.OK, "")
    return Report.model_validate_json(captured.out)


def _from_notebook(request: FitRequest) -> Report:
    report = sf.build_report(request=request, title=TITLE, units=UNIT_ENTRIES)
    assert_type(report, Report)
    return report


def _from_mcp(mode: Literal["legacy", "auto"], request: FitRequest) -> Report:
    step = {
        "request": json.loads(request.model_dump_json()),
        "title": TITLE,
        "units": json.loads(_units_json()),
    }

    async def call() -> Report:
        async with Client(build_server(), mode=mode) as client:
            result = await client.call_tool("report_build_report", {"step": step})
            return Report.model_validate(result.structured_content)

    return asyncio.run(call())


@pytest.mark.parametrize("mode", ["legacy", "auto"])
def test_cli_notebook_and_mcp_give_three_reports_with_one_content_digest(
    capsys: pytest.CaptureFixture[str], request_file: Path, mode: Literal["legacy", "auto"]
) -> None:
    reports = [
        _from_cli(capsys, request_file, TITLE),
        _from_notebook(gaussian_request()),
        _from_mcp(mode, gaussian_request()),
    ]
    library = ReportBuild(request=gaussian_request(), title=TITLE, units=UNIT_ENTRIES).run()
    assert [report.door.door for report in reports] == ["cli", "notebook", "mcp"]
    assert library.door.door == "library"
    assert len({content_digest(report) for report in [*reports, library]}) == 1
    assert len({report.model_dump_json() for report in reports}) == 3


DECLARED = DeclaredSubtraction(method="asls", program="pybaselines", version="1.1.0")
"""A static subtraction the golden data are declared to have passed."""


def _declared_request() -> FitRequest:
    """Return the golden request whose data declare a static subtraction.

    Returns:
        FitRequest: `gaussian_request` with `DECLARED` on its data; the model still fits the
            line ``bg``.
    """
    golden = gaussian_request()
    data = FitData(
        x=golden.data.x,
        y=golden.data.y,
        sigma=golden.data.sigma,
        static_subtraction=DECLARED,
        axis_unit=golden.data.axis_unit,
        value_unit=golden.data.value_unit,
    )
    return FitRequest(model=golden.model, data=data, settings=golden.settings)


@pytest.mark.parametrize("mode", ["legacy", "auto"])
def test_a_declared_subtraction_gives_one_flag_through_every_door(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, mode: Literal["legacy", "auto"]
) -> None:
    """The declaration crosses the JSON of the CLI and MCP doors and gives the same one flag."""
    declared_file = tmp_path / "declared.json"
    declared_file.write_text(_declared_request().model_dump_json(), encoding="utf-8")
    reports = [
        _from_cli(capsys, declared_file, TITLE),
        _from_notebook(_declared_request()),
        _from_mcp(mode, _declared_request()),
    ]
    flags = [
        tuple(w for w in report.warnings if w.kind == "static_background_subtraction")
        for report in reports
    ]
    assert [len(found) for found in flags] == [1, 1, 1]
    assert len(set(flags)) == 1
    message = flags[0][0].message
    assert message == (
        "The background was subtracted statically by asls in pybaselines 1.1.0 before the fit; "
        "a residual background is still fitted (bg)"
    )
    assert len({content_digest(report) for report in reports}) == 1
    plain = _from_notebook(gaussian_request())
    assert content_digest(plain) != content_digest(reports[1])
    assert reports[1].warnings[:-1] == plain.warnings


def test_another_title_gives_another_digest(
    capsys: pytest.CaptureFixture[str], request_file: Path
) -> None:
    first = _from_cli(capsys, request_file, TITLE)
    other = _from_cli(capsys, request_file, "Another title")
    assert content_digest(first) != content_digest(other)


@pytest.mark.parametrize("mode", ["legacy", "auto"])
@pytest.mark.parametrize(
    ("parts", "error"),
    [
        (("ghost", "center"), UnknownComponentError),
        ((None, "ghost"), UnknownParameterError),
        (("ghost",), QualifiedNameError),
    ],
    ids=["component", "parameter", "malformed"],
)
def test_the_report_step_refuses_an_unknown_name_at_the_mcp_and_json_doors(
    capsys: pytest.CaptureFixture[str],
    request_file: Path,
    mode: Literal["legacy", "auto"],
    parts: tuple[str | None, ...],
    error: type[SpectraFitError],
) -> None:
    """``units`` of `build_report` is the one input of a registered step with a qualified name.

    The CLI takes it as JSON and MCP as tool input; both give the typed error's own text, the
    CLI with exit 65. No TOML input takes such a name, so there is no TOML case.
    """
    model = gaussian_request().model
    name = ".".join(part or model.components[0].id for part in parts)
    with pytest.raises(error) as refused:
        parse_qualified(model, name)
    text = str(refused.value)
    units = json.dumps([{"name": name, "unit": "eV"}])
    args = ["report", "build-report", "--request", f"@{request_file}"]
    code = run_cli(app, [*args, "--title", TITLE, "--units", units, "--json"])
    captured = capsys.readouterr()
    assert (code, captured.out, captured.err) == (codes.DATA, "", f"{text}\n")
    step = {
        "request": json.loads(gaussian_request().model_dump_json()),
        "title": TITLE,
        "units": json.loads(units),
    }

    async def call() -> None:
        async with Client(build_server(), mode=mode) as client:
            await client.call_tool("report_build_report", {"step": step})

    with pytest.raises(ToolError) as raised:
        asyncio.run(call())
    assert str(raised.value) == text


def test_the_step_builds_the_report_of_the_fit_with_the_units() -> None:
    report = run_step(
        ReportBuild(request=gaussian_request(), title=" Gaussian\non a line ", units=UNIT_ENTRIES),
        Report,
        None,
        door="cli",
    )
    assert report.title == TITLE
    assert report.door.door == "cli"
    assert {row.name: row.unit for row in report.parameters} == UNITS


def test_the_step_without_units_takes_the_derived_units() -> None:
    report = ReportBuild(request=gaussian_request(), title=TITLE).run(door="mcp")
    assert report.door.door == "mcp"
    assert {row.name: row.unit for row in report.parameters} == UNITS


def test_a_unit_named_twice_is_refused() -> None:
    entry = UNIT_ENTRIES[0]
    with pytest.raises(ValidationError, match="each parameter at most once"):
        ReportBuild(request=gaussian_request(), title=TITLE, units=(entry, entry))


def test_the_step_is_a_registered_view_of_the_report_unit() -> None:
    assert (ReportBuild.unit, ReportBuild.kind, ReportBuild.view_only) == (
        "report",
        "build_report",
        True,
    )
    assert ReportBuild.output_model is Report


class _DoorSeen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    door: Door


class _Echo(Step):
    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "echo_door"
    summary: ClassVar[str] = "Return the door that ran the step."
    output_model: ClassVar[type[BaseModel]] = _DoorSeen
    effect: ClassVar[Effect] = "view"

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _DoorSeen:
        return _DoorSeen(door=door)


@pytest.mark.parametrize("mode", ["legacy", "auto"])
def test_the_mcp_view_tool_injects_its_door(mode: Literal["legacy", "auto"]) -> None:
    async def call() -> _DoorSeen:
        async with Client(build_server(steps=[_Echo]), mode=mode) as client:
            result = await client.call_tool("report_echo_door", {"step": {}})
            return _DoorSeen.model_validate(result.structured_content)

    assert asyncio.run(call()).door == "mcp"


@pytest.mark.parametrize("mode", ["legacy", "auto"])
def test_every_door_carries_the_same_derived_quantities(
    capsys: pytest.CaptureFixture[str], request_file: Path, mode: Literal["legacy", "auto"]
) -> None:
    """CLI, notebook and MCP reports hold one set of derived rows, each with sigma or reason.

    The doors have no logic of their own: the height, area and FWHM of the golden peak
    reach all three unchanged, value, typed sigma and text.
    """
    reports = [
        _from_cli(capsys, request_file, TITLE),
        _from_notebook(gaussian_request()),
        _from_mcp(mode, gaussian_request()),
    ]
    rows = [report.derived for report in reports]
    assert [row.quantity for row in rows[0]] == ["height", "area", "fwhm"]
    assert rows[1] == rows[0]
    assert rows[2] == rows[0]
