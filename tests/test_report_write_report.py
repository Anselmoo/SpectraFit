"""`sf report write-report`: the report folder of a stored fit, with its plot, at every door."""

import asyncio
import html
import json
import os
import shlex
import shutil
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, assert_type

import numpy as np
import pytest
from fastmcp import Client
from fastmcp.client.elicitation import ElicitResult
from pydantic import JsonValue
from tests.agent_proposals import file_tool_proposal
from tests.step_examples import StepExample

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.errors import SpectraFitError
from spectrafit.mcp import build_server
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    qualified,
)
from spectrafit.notebook._render import file_contents_view
from spectrafit.prep.mask import Ranges, XRange
from spectrafit.prep.smooth import MovingAverage
from spectrafit.project.annotation_export import notices_heard
from spectrafit.project.annotations import Annotation
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.labels import labelled_signals
from spectrafit.project.operations import DryRun, commit_step, consent_text, plan_step_writes
from spectrafit.project.paths import ProjectPathError
from spectrafit.project.session import ProjectBindingError, ProjectSession, open_project
from spectrafit.project.tiers import ModelledResult
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.report.build import content_digest
from spectrafit.report.bundle import verify_bundle
from spectrafit.report.model import Report, ReportError
from spectrafit.report.write_step import WriteReport
from spectrafit.show.result_step import StoredResultError
from spectrafit.show.spec import FigureSpec, Line, Points
from spectrafit.steps.files import FileContents, PlotLeftOutWarning
from spectrafit.steps.paths import PathPolicy, ProjectPath

DOOR_EXAMPLE: Final = StepExample(step={"target": "@fit"}, chains=False)
"""The call the door tests make of `report_write_report`."""

FILES: Final = (
    "annotations.jsonl",
    "checksums.sha256",
    "environment.lock",
    "figure-1.pdf",
    "figure-1.png",
    "parameters.csv",
    "provenance.json",
    "report.html",
    "report.ipynb",
    "report.json",
    "report.md",
    "report.xlsx",
    "statistics.csv",
)
PEAK: Final = GaussianPeak(
    id="p",
    amplitude=ParameterSpec(value=300.0),
    center=ParameterSpec(value=705.0),
    sigma=ParameterSpec(value=1.0),
)
LEVEL: Final = ConstantBackground(id="bg", c=ParameterSpec(value=0.0))
MODEL: Final = FitModel(components=(PEAK, LEVEL))


def _csv(folder: Path, name: str, column: str, seed: int) -> None:
    x = np.linspace(700.0, 710.0, 81)
    y = 20.0 + 400.0 * np.exp(-0.5 * ((x - 705.2) / 0.9) ** 2)
    y += np.random.default_rng(seed).normal(0.0, 3.0, x.size)
    rows = np.column_stack([x, y])
    np.savetxt(folder / name, rows, delimiter=",", header=f"energy,{column}", comments="")


def _source(project: ProjectSession, name: str, unit: str) -> str:
    table = TableFormat(delimiter=",", header_rows=1)
    options = ColumnsOptions(axis_unit="eV", value_unit=unit, table=table)
    path = ProjectPath.model_validate(name)
    return sf.read(path=path, options=options, project=project).content_ids[0]


def _stored(project: ProjectSession, source: str) -> str:
    result = sf.fit(source=source, model=MODEL, project=project).result_id
    assert result is not None
    sf.commit(target=result, project=project)
    return result


@pytest.fixture(scope="module")
def filled(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Fill a project with two stored fits: ``mu`` of one.csv, then ``counts`` of two.csv.

    Returns:
        Path: The project folder; a test works on a copy.
    """
    root = tmp_path_factory.mktemp("filled")
    _csv(root, "one.csv", "mu", 1)
    _csv(root, "two.csv", "counts", 2)
    sf.init_project(str(root))
    project = sf.open_project(str(root))
    _stored(project, _source(project, "one.csv", "1"))
    _stored(project, _source(project, "two.csv", "counts"))
    return root


@pytest.fixture
def project(filled: Path, tmp_path: Path) -> ProjectSession:
    root = tmp_path / "project"
    shutil.copytree(filled, root)
    return sf.open_project(root)


def _report(project: ProjectSession, folder: str = "report") -> Report:
    text = (project.project.root / folder / "report.json").read_text(encoding="utf-8")
    return Report.model_validate_json(text)


def _axes(report: Report) -> list[tuple[str, str | None]]:
    (figure,) = report.figures
    return [(axis.label, axis.unit) for axis in (figure.panels[0].x, figure.panels[0].y)]


def _names(root: Path) -> set[str]:
    return {path.name for path in root.iterdir()}


def test_the_newest_stored_fit_becomes_a_whole_folder_with_its_plot(
    project: ProjectSession,
) -> None:
    written = sf.write_report(project=project)
    assert_type(written, FileContents)
    folder = project.project.root / "report"
    assert sorted(path.name for path in folder.iterdir()) == sorted(FILES)
    assert [file.path for file in written.files if not file.path.startswith("report/")] == []
    assert {file.path: file.data for file in written.files} == {
        f"report/{path.name}": path.read_bytes() for path in folder.iterdir()
    }
    assert verify_bundle(folder) == ()
    report = _report(project)
    assert report.title == "Fit of 'counts' from two.csv"
    assert _axes(report) == [("x", "eV"), ("signal", "counts")]
    line = project.operations.entries()[-1]
    assert (line.kind, len(line.files)) == ("write_report", len(FILES))


def test_the_answer_names_the_files_and_prints_no_bytes(project: ProjectSession) -> None:
    shown = repr(sf.write_report(project=project))
    assert "report/report.html" in shown
    assert "DOCTYPE" not in shown


def test_the_folder_says_once_what_came_of_other_starts(project: ProjectSession) -> None:
    """The start lies on the small line; the large one gives the better fit."""
    root = project.project.root
    sf.write_report(folder="right", project=project)
    assert [w.kind for w in _report(project, "right").warnings] == ["reduced_chi2_unavailable"]
    for name in ("report.md", "report.html", "report.ipynb", "statistics.csv"):
        text = (root / "right" / name).read_text(encoding="utf-8")
        assert text.count("8 other starts found nothing clearly better") == 1, name

    x = np.linspace(0.0, 100.0, 201)
    y = 0.1 + _gauss(x, 1.0, 40.0, 1.5) + _gauss(x, 0.3, 48.0, 1.5)
    y += np.random.default_rng(0).normal(0.0, 0.02, x.size)
    rows = np.column_stack([x, y])
    np.savetxt(root / "far.csv", rows, delimiter=",", header="energy,far", comments="")
    peak = GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=0.5),
        center=ParameterSpec(value=48.0),
        sigma=ParameterSpec(value=1.5),
    )
    model = FitModel(components=(peak, LEVEL))
    fit = sf.fit(source=_source(project, "far.csv", "1"), model=model, project=project)
    assert fit.result_id is not None
    sf.commit(target=fit.result_id, project=project)
    sf.write_report(folder="wrong", project=project)
    kinds = [warning.kind for warning in _report(project, "wrong").warnings]
    assert kinds.count("better_start_found") == 1
    for name in ("report.md", "report.html"):
        text = (root / "wrong" / name).read_text(encoding="utf-8")
        assert text.count("another start gives a clearly better fit") == 1, name


def test_a_name_takes_another_fit_and_the_plot_calls_the_values_by_their_label(
    project: ProjectSession,
) -> None:
    sf.write_report(target="mu", title="  Edge 1 ", folder="edge", project=project)
    report = _report(project, "edge")
    assert report.title == "Edge 1"
    assert _axes(report) == [("x", "eV"), ("mu", "")]
    assert not (project.project.root / "report").exists()


def test_the_values_of_a_prepared_signal_do_not_take_the_name_of_the_column(
    project: ProjectSession,
) -> None:
    (raw,) = (signal for signal in labelled_signals(project) if signal.label == "mu")
    method = MovingAverage(window=3)
    smoothed = sf.smooth(source=raw.content_id, method=method, project=project)
    _stored(project, smoothed.content_id)
    sf.write_report(project=project)
    report = _report(project)
    assert report.title == "Fit of 'mu' from one.csv"
    assert _axes(report)[1] == ("signal", "")


def _gauss(x: np.ndarray, height: float, center: float, sigma: float) -> np.ndarray:
    return height * np.exp(-0.5 * ((x - center) / sigma) ** 2)


@pytest.mark.parametrize("masked", [False, True])
def test_the_plot_shows_the_data_and_the_stored_numbers(
    project: ProjectSession, *, masked: bool
) -> None:
    """Points, model, components and residuals against the file and the stored parameters."""
    root = project.project.root
    x, y = np.loadtxt(root / "two.csv", delimiter=",", skiprows=1).T
    kept = np.ones(x.size, dtype=bool)
    if masked:
        kept = ~((x >= 701.0) & (x <= 702.0))
        (raw,) = (signal for signal in labelled_signals(project) if signal.label == "counts")
        window = Ranges(ranges=(XRange(lo=701.0, hi=702.0),))
        cut = sf.mask(source=raw.content_id, methods=(window,), reason="glitch", project=project)
        _stored(project, cut.content_id)
    sf.write_report(project=project)
    shown = sf.result(project=project)
    stored = project.fetch(shown.content_id)
    assert isinstance(stored, ModelledResult)
    value = {parameter.name: parameter.value for parameter in stored.parameters}
    height, center, width = (value[qualified(PEAK, n)] for n in ("amplitude", "center", "sigma"))
    peak = _gauss(x, height, center, width)
    level = np.full(x.size, value[qualified(LEVEL, "c")])
    (figure,) = _report(project).figures
    points, model, *components = (
        layer for layer in figure.panels[0].layers if isinstance(layer, Points | Line)
    )
    residuals = figure.panels[1].layers[0]
    assert isinstance(points, Points)
    assert isinstance(residuals, Points)
    assert [layer.label for layer in (points, model, *components)] == ["data", "model", "p", "bg"]
    np.testing.assert_array_equal((points.x, points.y), (x[kept], y[kept]))
    for layer, want in zip((model, *components), (peak + level, peak, level), strict=True):
        np.testing.assert_array_equal(layer.x, x)
        np.testing.assert_allclose(layer.y, want, rtol=1e-12)
    np.testing.assert_array_equal(residuals.x, x[kept])
    np.testing.assert_allclose(residuals.y, (y - peak - level)[kept], rtol=1e-9, atol=1e-10)
    count = int((~kept).sum())
    said = f"Fit of {x.size - count} points{f', {count} masked points left out' if masked else ''}:"
    assert figure.description.startswith(said)
    assert bool(count) == masked


def test_the_plot_of_a_window_shows_the_window_and_not_the_whole_file(
    project: ProjectSession,
) -> None:
    (raw,) = (signal for signal in labelled_signals(project) if signal.label == "counts")
    x = np.loadtxt(project.project.root / "two.csv", delimiter=",", skiprows=1)[:, 0]
    low, high = float(x[len(x) // 4]), float(x[-len(x) // 4])
    window = Ranges(ranges=(XRange(lo=low, hi=high),), where="outside")
    cut = sf.mask(source=raw.content_id, methods=(window,), reason="window", project=project)
    _stored(project, cut.content_id)
    sf.write_report(project=project)
    (figure,) = _report(project).figures
    inside = x[(x >= low) & (x <= high)]
    assert 2 < inside.size < x.size
    lines = [layer for layer in figure.panels[0].layers if isinstance(layer, Line)]
    assert len(lines) == 3
    for line in lines:
        np.testing.assert_array_equal(line.x, inside)
    assert x[0] < figure.panels[0].x.lo < low
    assert high < figure.panels[0].x.hi < x[-1]


STACK: Final = FitModel(
    components=tuple(
        ConstantBackground(id=f"c{k}", c=ParameterSpec(value=8.0, vary=k == 0)) for k in range(13)
    )
)
"""Thirteen equal lines on top of each other: no name can tell one of them."""


async def _over_mcp(root: Path, step: dict[str, JsonValue]) -> tuple[JsonValue, JsonValue]:
    """Ask the plan and the commit tool.

    Args:
        root (Path): The project folder.
        step (dict[str, JsonValue]): The step.

    Returns:
        tuple[JsonValue, JsonValue]: The answer of each.
    """
    session = open_project(root, policy=PathPolicy.STRICT)
    file_tool_proposal(session, "report_write_report", step)
    gate = ApprovalGate(agent_commits=True)
    async with Client(build_server(project=session, gate=gate)) as client:
        plan = await client.call_tool("report_write_report", {"step": step})
        dry = await client.call_tool("report_write_report_commit", {"step": step})
        assert dry.structured_content is not None
        token = dry.structured_content["confirm_token"]
        done = await client.call_tool(
            "report_write_report_commit", {"step": step, "confirm_token": token}
        )
    return json.dumps(plan.structured_content), json.dumps(done.structured_content)


def test_a_plot_that_breaks_a_figure_rule_is_left_out_and_every_door_says_why(
    project: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    root = project.project.root
    (raw,) = (signal for signal in labelled_signals(project) if signal.label == "counts")
    fit = sf.fit(source=raw.content_id, model=STACK, project=project)
    assert fit.result_id is not None
    sf.commit(target=fit.result_id, project=project)
    written = sf.write_report(project=project)
    (warning,) = written.warnings
    assert isinstance(warning, PlotLeftOutWarning)
    assert warning.rules == ("colour-alone",)
    assert warning.message.startswith("this report has no plot, because ")
    assert "nothing but colour tells them apart" in warning.message
    folder = root / "report"
    assert {path.name for path in folder.iterdir()} == set(FILES) - {"figure-1.pdf", "figure-1.png"}
    assert verify_bundle(folder) == ()
    report = _report(project)
    assert report.figures == ()
    assert len(report.parameters) == len(STACK.components)
    assert (report.warnings[-1].kind, report.warnings[-1].message) == (
        "plot_left_out",
        warning.message,
    )
    assert html.escape(warning.message) in (folder / "report.html").read_text(encoding="utf-8")
    assert "this report has no plot" in (folder / "report.md").read_text(encoding="utf-8")
    assert "this report has no plot" in (folder / "report.ipynb").read_text(encoding="utf-8")
    assert warning.message in str(file_contents_view(written).rows)
    args = ["report", "write-report", "--folder", "cli", "--project", str(root)]
    for sure in ("--dry-run", "--yes"):
        assert run_cli(app, [*args, sure]) == codes.OK
        assert f"plot_left_out: {warning.message}" in capsys.readouterr().out
    step = WriteReport(folder="asked")
    dry = commit_step(step, approval=DryRun(), project=project, gate=None, door="cli")
    question = consent_text(dry, WriteReport.summary, blob=None)
    told = (
        "Warning (plot_left_out): the report has no plot, because of the figure rule colour-alone."
    )
    assert question.splitlines().count(told) == 1
    for answer in asyncio.run(_over_mcp(root, {"folder": "mcp"})):
        assert "this report has no plot, because " in str(answer)
    assert (root / "mcp" / "report.html").is_file()


async def _refused_over_mcp(root: Path) -> list[str]:
    """Ask for a report as an agent whose person says no, then with a made-up token.

    Args:
        root (Path): The project folder.

    Returns:
        list[str]: The questions the person was asked.
    """
    asked: list[str] = []

    async def decline(
        message: str, response_type: type | None, params: object, context: object
    ) -> ElicitResult[JsonValue]:
        del response_type, params, context
        asked.append(message)
        return ElicitResult(action="decline")

    session = open_project(root, policy=PathPolicy.STRICT)
    step: dict[str, JsonValue] = {"folder": "mcp"}
    file_tool_proposal(session, "report_write_report", step)
    server = build_server(project=session, gate=ApprovalGate())
    async with Client(server, mode="legacy", elicitation_handler=decline) as client:
        dry = await client.call_tool("report_write_report_commit", {"step": step})
        forged = await client.call_tool(
            "report_write_report_commit",
            {"step": step, "confirm_token": "forged"},
            raise_on_error=False,
        )
    assert dry.structured_content is not None
    assert dry.structured_content["confirm_token"] is None
    assert forged.is_error
    return asked


def test_an_agent_writes_no_report_when_the_person_declines(
    project: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    root = project.project.root
    logged = len(project.operations.entries())
    (question,) = asyncio.run(_refused_over_mcp(root))
    said = capsys.readouterr()
    assert said.out == ""
    assert said.err.count("Error calling tool") <= 1  # the server's own line on the made-up token
    assert "mcp" in question
    assert not (root / "mcp").exists()
    (filed,) = project.operations.entries()[logged:]
    assert (filed.kind, filed.files) == ("propose_action", ())


def test_a_plot_that_cannot_be_drawn_costs_no_report(project: ProjectSession) -> None:
    (raw,) = (signal for signal in labelled_signals(project) if signal.label == "counts")
    model = FitModel(
        components=tuple(
            ConstantBackground(id=f"{'long_name_' * 6}{k}", c=ParameterSpec(value=8.0, vary=k == 0))
            for k in range(3)
        )
    )
    fit = sf.fit(source=raw.content_id, model=model, project=project)
    assert fit.result_id is not None
    sf.commit(target=fit.result_id, project=project)
    (warning,) = sf.write_report(project=project).warnings
    assert isinstance(warning, PlotLeftOutWarning)
    assert warning.rules == ("not-drawable",)
    assert warning.message.startswith("this report has no plot, because the figure cannot be drawn")
    folder = project.project.root / "report"
    assert verify_bundle(folder) == ()
    assert warning.message in (folder / "report.md").read_text(encoding="utf-8")


def test_only_a_refusal_of_the_figure_is_taken_for_a_plot_left_out(
    project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: object, **_labels: object) -> FigureSpec:
        message = "another fault"
        raise RuntimeError(message)

    monkeypatch.setattr("spectrafit.report.build_step.fit_figure", broken)
    with pytest.raises(RuntimeError, match="another fault"):
        sf.write_report(project=project)
    assert not (project.project.root / "report").exists()


@pytest.mark.parametrize(("size", "taken"), [(200, True), (201, False), (4000, False)])
def test_a_folder_name_is_refused_from_201_bytes_on(
    project: ProjectSession, size: int, *, taken: bool
) -> None:
    name = "é" * (size // 2) + "x" * (size % 2)
    if taken:
        sf.write_report(folder=name, project=project)
        assert verify_bundle(project.project.root / name) == ()
        return
    with pytest.raises(SpectraFitError, match=f"at most 200 bytes, this one has {size}"):
        sf.write_report(folder=name, project=project)


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="root may write everywhere, and Windows has no such modes",
)
@pytest.mark.parametrize(("folder", "mode"), [("", 0o555), ("report", 0o555), ("report", 0o000)])
def test_a_folder_without_write_permission_is_a_clear_refusal(
    project: ProjectSession, capsys: pytest.CaptureFixture[str], folder: str, mode: int
) -> None:
    root = project.project.root
    if folder:
        (root / folder).mkdir()
    before = {path.name for path in root.iterdir()}
    logged = len(project.operations.entries())
    (root / folder).chmod(mode)
    try:
        code = run_cli(app, ["report", "write-report", "--project", str(root), "--yes"])
        told = capsys.readouterr().err
    finally:
        (root / folder).chmod(0o755)
    assert "cannot be written, because this user has no permission to write there" in told
    assert "change the permissions of the folder" in told
    assert code == run_cli(
        app, ["report", "write-report", "--project", str(root), "--folder", "a/b"]
    )
    assert {path.name for path in root.iterdir()} == before
    assert len(project.operations.entries()) == logged


@pytest.mark.parametrize("column", [r"$\notacommand$", "$a$ and $b$"])
def test_a_column_name_with_dollar_signs_is_shown_and_not_set_as_mathematics(
    project: ProjectSession, column: str
) -> None:
    _csv(project.project.root, "three.csv", column, 3)
    _stored(project, _source(project, "three.csv", "$"))
    sf.write_report(project=project)
    report = _report(project)
    assert report.title == f"Fit of '{column}' from three.csv"
    shown = column.replace("$", r"\$")
    assert _axes(report)[1] == (shown, r"\$")


def test_the_command_line_writes_the_same_report_and_lists_the_files(
    project: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    root = project.project.root
    sf.write_report(folder="notebook", project=project)
    args = ["report", "write-report", "--folder", "cli/", "--project", str(root)]
    assert run_cli(app, [*args, "--dry-run"]) == codes.OK
    assert "files it would write" in capsys.readouterr().out
    assert not (root / "cli").exists()
    assert run_cli(app, [*args, "--yes"]) == codes.OK
    out = capsys.readouterr().out
    assert "files written" in out
    page = shlex.quote(str(root / "cli" / "report.html"))
    script = f"sf project session-export --project {root} > session.sh"
    assert out.splitlines()[-2:] == [
        f"next: open {page} in a browser",
        f"the committed steps as a script: {script}",
    ]
    assert [name for name in FILES if f"  cli/{name} (" not in out] == []
    reports = [_report(project, folder) for folder in ("notebook", "cli")]
    assert [report.door.door for report in reports] == ["notebook", "cli"]
    assert len({content_digest(report) for report in reports}) == 1


def test_an_empty_folder_is_filled(project: ProjectSession) -> None:
    folder = project.project.root / "report"
    folder.mkdir()
    sf.write_report(project=project)
    assert verify_bundle(folder) == ()


def _with_a_file(root: Path) -> str:
    (root / "report").mkdir()
    (root / "report" / "mine.txt").write_text("mine", encoding="utf-8")
    return "report"


def _a_link(root: Path) -> str:
    (root / "elsewhere").mkdir()
    (root / "report").symlink_to(root / "elsewhere")
    return "report"


@pytest.mark.parametrize(
    ("make", "problem", "advice"),
    [
        (_with_a_file, "report already exists and is not an empty folder", "such as report-2"),
        (lambda _root: "two.csv", "two.csv already exists and is not an empty", "move two.csv"),
        (_a_link, "the folder report is a symbolic link", "one new folder name"),
        *(
            (lambda _root, name=name: name, "keeps files of its own", "one new folder name")
            for name in (
                "claims",
                "datasets",
                "external",
                "longhand",
                "Procedures",
                "verification",
            )
        ),
        (lambda _root: ".spectrafit", "or it is hidden", "one new folder name"),
        (lambda _root: "a/b", "no folder directly below", "one new folder name"),
        (lambda _root: "../out", "'..'", "one new folder name"),
        (lambda root: str(root / "abs"), "not absolute", "one new folder name"),
        (lambda _root: "/", "is empty", "one new folder name"),
    ],
)
def test_a_folder_that_cannot_be_taken_is_refused_and_nothing_is_written(
    project: ProjectSession, make: Callable[[Path], str], problem: str, advice: str
) -> None:
    root = project.project.root
    folder = make(root)
    before, logged = sorted(root.rglob("*")), len(project.operations.entries())
    with pytest.raises(ProjectPathError) as refused:
        sf.write_report(folder=folder, project=project)
    assert problem in refused.value.problem
    assert advice in refused.value.next_step
    assert sorted(root.rglob("*")) == before
    assert len(project.operations.entries()) == logged


def test_a_fit_that_is_not_stored_is_no_report_and_the_message_names_the_commit(
    tmp_path: Path,
) -> None:
    _csv(tmp_path, "one.csv", "mu", 1)
    sf.init_project(tmp_path)
    project = sf.open_project(tmp_path)
    sf.fit(source=_source(project, "one.csv", "1"), model=MODEL, project=project)
    with pytest.raises(StoredResultError) as refused:
        sf.write_report(project=project)
    assert "the project has no stored result" in refused.value.problem
    assert "sf project commit --target <result_id>" in refused.value.next_step
    assert not (tmp_path / "report").exists()


def test_a_joint_fit_is_refused_with_the_way_to_draw_it(project: ProjectSession) -> None:
    names = ("three.csv", "four.csv")
    for seed, name in enumerate(names, start=3):
        _csv(project.project.root, name, name.removesuffix(".csv"), seed)
    joint = sf.joint(
        sources=tuple(_source(project, name, "1") for name in names),
        model=MODEL,
        shared=(qualified(PEAK, "sigma"),),
        project=project,
    )
    assert joint.result_id is not None
    sf.commit(target=joint.result_id, project=project)
    with pytest.raises(ReportError) as refused:
        sf.write_report(project=project)
    assert "no report of a joint fit" in refused.value.problem
    assert "stacked_figure" in refused.value.next_step


def test_without_a_project_the_step_says_what_it_needs() -> None:
    with pytest.raises(ProjectBindingError) as refused:
        WriteReport().run()
    assert "none is bound" in refused.value.problem
    with pytest.raises(SpectraFitError, match="no project is bound"):
        sf.write_report()


def test_the_notes_that_go_out_are_told_once_by_the_commit_and_not_by_the_plan(
    project: ProjectSession,
) -> None:
    target = sf.result(project=project).content_id
    project.annotations.append(
        Annotation(target=target, author="morgan", created=datetime.now(UTC), text="second scan")
    )
    with notices_heard() as heard:
        plan_step_writes(WriteReport(), project=project, door="library")
        assert heard == []
        sf.write_report(project=project)
    assert len(heard) == 1
    log = (project.project.root / "report" / "annotations.jsonl").read_bytes()
    assert log == project.annotations.path.read_bytes()
    assert json.loads(log)["doc_type"] == "annotation"
