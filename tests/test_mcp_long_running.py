"""A background run in detail: how it ends, what it leaves, what a server allows.

A planted step, made for the test, breaks, ends without a word, answers with too much or outlives
its server, and two registered steps are flagged, so that the real worker runs them and their output
can be compared with that of the blocking view.
"""

import asyncio
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from mcp_types import ImageContent, TextResourceContents
from pydantic import JsonValue, TypeAdapter
from tests.agent_proposals import file_tool_proposal
from tests.mcp_long_step import GO_ON, STARTED, TICKS, LongStep, OtherLongStep
from tests.mcp_runs import PLANTED, answer, ended, is_still, planted_command, started, until
from tests.prep_signals import raw
from tests.test_mcp_typed_schemas import untyped_nodes

from spectrafit.fitting.fit_step import Fit
from spectrafit.mcp import _run_worker, _runs, build_server
from spectrafit.mcp._generator import generate_tools, step_tool_names
from spectrafit.mcp._runs import (
    ERROR_FILE,
    MAX_ENDED,
    MAX_RUNNING,
    OUTPUT_FILE,
    REQUEST_FILE,
    RunRequest,
    launch,
)
from spectrafit.model.components import FitModel, GaussianPeak, ParameterSpec
from spectrafit.prep.time import ShiftT0
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.operations import run_view_step
from spectrafit.project.session import (
    PathOutsideProjectError,
    ProjectSession,
    init_project,
    open_project,
)
from spectrafit.reading.read_step import Read
from spectrafit.steps.paths import PathPolicy

LONG_STEPS: Final = (LongStep, OtherLongStep)
X: Final = np.linspace(0.0, 10.0, 60)


class ShiftLong(ShiftT0):
    """The registered shift, flagged; the real worker finds the registered one by its kind."""

    long_running = True


class FitLong(Fit):
    """The registered fit, flagged."""

    long_running = True


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def planted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_runs, "_command", planted_command)


@pytest.fixture
def refusals_unlogged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep FastMCP's own log line about a refused call off the terminal of the test."""
    monkeypatch.setattr(logging.getLogger("fastmcp.server.server"), "disabled", True)


@pytest.fixture
def session(tmp_path: Path) -> ProjectSession:
    root = tmp_path / "project"
    root.mkdir()
    init_project(root)
    return open_project(root, policy=PathPolicy.STRICT)


def _stored(session: ProjectSession) -> str:
    y = 5.0 * np.exp(-((X - 4.0) ** 2) / 2.0) + 0.01 * np.sin(40.0 * X)
    return session.store.put(raw(X, y, np.full(60, 0.1), axis_unit="ps", value_unit="mOD"))


def _model() -> JsonValue:
    peak = GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=4.0),
        center=ParameterSpec(value=4.2),
        sigma=ParameterSpec(value=1.1),
    )
    return TypeAdapter[JsonValue](JsonValue).validate_json(
        FitModel(components=(peak,)).model_dump_json()
    )


def test_a_flagged_step_keeps_the_commit_that_writes_and_names_its_start() -> None:
    tools = {t.name: t for t in generate_tools(LONG_STEPS, project=None, gate=ApprovalGate())}
    assert step_tool_names(LongStep) == ("fit_planted_batch_start", "fit_planted_batch_commit")
    assert step_tool_names(OtherLongStep) == ("fit_planted_design_start",)
    assert f"{PLANTED} describes the fields" in tools["fit_planted_batch_commit"].description
    assert [name for name, tool in tools.items() if not tool.read_only] == [
        "fit_planted_batch_commit",
        "run_cancel",
    ]


@pytest.mark.anyio
async def test_the_tools_of_a_run_are_typed_and_describe_the_outputs() -> None:
    server = build_server(steps=(LongStep, OtherLongStep, ShiftLong), output_schemas=True)
    async with Client(server) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
    for name in (PLANTED, "run_status", "run_cancel"):
        assert untyped_nodes(tools[name].input_schema) == []
        assert untyped_nodes(tools[name].output_schema) == []
    assert {"LongOut", "PrepPreview"} <= tools["run_status"].output_schema["$defs"].keys()


@pytest.mark.anyio
@pytest.mark.usefixtures("planted")
@pytest.mark.parametrize(
    ("ending", "error"),
    [
        ("break", "the step stopped with an unexpected RuntimeError"),
        ("exit", "the process of the run ended with code 7 and no result"),
    ],
)
async def test_a_run_that_breaks_says_so_and_not_what_a_client_must_not_read(
    ending: str, error: str, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    async with Client(build_server(steps=LONG_STEPS)) as client:
        run_id = await started(client, tmp_path, ending=ending)
        (tmp_path / GO_ON).touch()
        failed = await ended(client, run_id)
        assert (failed["state"], failed["error"], failed["output"]) == ("failed", error, None)
        again = await answer(client, "run_cancel", {"run_id": run_id})
    assert again["state"] == "failed"  # an ended run stays as it ended
    logged = capfd.readouterr()
    assert logged.out == ""
    assert ("a secret of" in logged.err) is (ending == "break")  # the server log has the reason


@pytest.mark.anyio
@pytest.mark.usefixtures("planted", "refusals_unlogged")
async def test_a_server_runs_four_at_a_time_and_keeps_the_last_ended_ones(tmp_path: Path) -> None:
    """The fifth start is refused until one is stopped; of five ended runs the first is gone."""
    folders = [tmp_path / str(number) for number in range(MAX_RUNNING + 1)]
    for folder in folders:
        folder.mkdir()
    async with Client(build_server(steps=LONG_STEPS)) as client:
        runs = [await started(client, folder) for folder in folders[:MAX_RUNNING]]
        with pytest.raises(ToolError, match=f"{MAX_RUNNING} runs are running"):
            await client.call_tool(PLANTED, {"step": {"folder": str(folders[-1])}})
        assert not (folders[-1] / STARTED).exists()
        for run_id in runs:
            await client.call_tool("run_cancel", {"run_id": run_id})
        for _ in range(2):  # the start that finds one ended run too many drops the oldest
            assert (await answer(client, "run_status", {"run_id": runs[0]}))["state"] == "cancelled"
            fifth = await started(client, folders[-1])
            await client.call_tool("run_cancel", {"run_id": fifth})
        last = await started(client, folders[-1])
        with pytest.raises(ToolError, match="this server holds no run"):
            await client.call_tool("run_status", {"run_id": runs[0]})
        with pytest.raises(ToolError, match="this server holds no run") as caught:
            await client.call_tool("run_cancel", {"run_id": "x" * 10_000})
        await client.call_tool("run_cancel", {"run_id": last})
    assert len(str(caught.value)) < 200
    assert MAX_ENDED == 4


@pytest.mark.anyio
@pytest.mark.usefixtures("planted")
async def test_a_large_output_of_a_run_is_paged_like_that_of_a_view(tmp_path: Path) -> None:
    async with Client(build_server(steps=LONG_STEPS)) as client:
        (tmp_path / GO_ON).touch()
        run_id = await started(client, tmp_path, count=40_000)
        found = await ended(client, run_id)
        assert found["n_points"] == 40_000
        (page,) = await client.read_resource(str(found["uri"]).replace("{page}", "0"))
    assert str(found["uri"]).startswith("spectrafit://run/result/")
    assert isinstance(page, TextResourceContents)
    assert '"/state":"finished"' in page.text


def test_a_run_ends_when_its_server_does(tmp_path: Path) -> None:
    """The process reads the end of its standard input, which the end of the server causes."""
    folder, work = tmp_path / "run", tmp_path / "work"
    folder.mkdir()
    work.mkdir()
    step = LongStep(folder=work)
    request = RunRequest(kind=step.kind, parameters=step.model_dump(mode="json"), project=None)
    (folder / REQUEST_FILE).write_text(request.model_dump_json(), encoding="utf-8")
    process = launch(planted_command(folder))
    asyncio.run(until((work / TICKS).exists))
    assert process.stdin is not None
    process.stdin.close()
    assert process.wait(timeout=30) != 0
    assert asyncio.run(is_still(work / TICKS))
    assert not folder.exists()


@pytest.mark.anyio
async def test_the_real_worker_gives_the_result_of_the_blocking_view(
    session: ProjectSession,
) -> None:
    """A fit and a shift: the same output, the image, and the documents later tools can use."""
    source = _stored(session)
    fit: dict[str, JsonValue] = {"source": source, "model": _model()}
    shift: dict[str, JsonValue] = {"source": source, "shift_ps": 0.5}
    async with Client(build_server(steps=(Fit, ShiftT0), project=session)) as client:
        expected_fit = await answer(client, "fit_fit", {"step": fit})
        expected_shift = await answer(client, "prep_shift_t0", {"step": shift})
    session = open_project(session.project.root, policy=PathPolicy.STRICT)
    async with Client(build_server(steps=(FitLong, ShiftLong), project=session)) as client:
        begun = await answer(client, "fit_fit_start", {"step": fit})
        fitted = await ended(client, begun["run_id"])
        assert (fitted["state"], fitted["error"]) == ("finished", None)
        assert fitted["output"] == expected_fit
        begun = await answer(client, "prep_shift_t0_start", {"step": shift})
        shifted = await ended(client, begun["run_id"])
        assert shifted["output"] == expected_shift
        shown = await client.call_tool("run_status", {"run_id": begun["run_id"]})
        assert [type(block) for block in shown.content if isinstance(block, ImageContent)]
    assert {expected_fit["result_id"], expected_shift["content_id"]} <= (
        session.workspace.documents.keys()
    )


@pytest.mark.anyio
@pytest.mark.usefixtures("refusals_unlogged")
async def test_an_input_only_the_session_holds_is_refused_until_its_step_is_committed(
    session: ProjectSession,
) -> None:
    """The process of a run cannot read the session; the log of the project it can."""
    source = _stored(session)
    steps = (ShiftT0, FitLong)
    gate = ApprovalGate(agent_commits=True)
    async with Client(build_server(steps=steps, project=session, gate=gate)) as client:
        shift: dict[str, JsonValue] = {"source": source, "shift_ps": 0.5}
        shifted = (await answer(client, "prep_shift_t0", {"step": shift}))["content_id"]
        fit: dict[str, JsonValue] = {"source": shifted, "model": _model()}
        with pytest.raises(ToolError, match="commit the step that makes it, then start this one"):
            await client.call_tool("fit_fit_start", {"step": fit})
        file_tool_proposal(session, "prep_shift_t0", shift)
        dry = await answer(client, "prep_shift_t0_commit", {"step": shift})
        token = dry["confirm_token"]
        await answer(client, "prep_shift_t0_commit", {"step": shift, "confirm_token": token})
        begun = await answer(client, "fit_fit_start", {"step": fit})
        assert (await ended(client, begun["run_id"]))["state"] == "finished"


@pytest.mark.anyio
@pytest.mark.usefixtures("refusals_unlogged")
async def test_a_refusal_of_the_library_reaches_the_client_with_its_next_step(
    session: ProjectSession,
) -> None:
    """The error of a run is the text the blocking view would have given."""
    fit: dict[str, JsonValue] = {"source": "sha256:" + "0" * 64, "model": _model()}
    async with Client(build_server(steps=(Fit,), project=session)) as client:
        with pytest.raises(ToolError) as caught:
            await client.call_tool("fit_fit", {"step": fit})
    async with Client(build_server(steps=(FitLong,), project=session)) as client:
        begun = await answer(client, "fit_fit_start", {"step": fit})
        failed = await ended(client, begun["run_id"])
    assert (failed["state"], failed["error"]) == ("failed", str(caught.value))


@pytest.mark.anyio
@pytest.mark.usefixtures("refusals_unlogged")
async def test_a_process_that_cannot_be_started_is_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folders: list[Path] = []

    def absent(folder: Path) -> tuple[str, ...]:
        folders.append(folder)
        return (str(tmp_path / "absent"),)

    monkeypatch.setattr(_runs, "_command", absent)
    async with Client(build_server(steps=LONG_STEPS)) as client:
        with pytest.raises(ToolError, match="the process of the run cannot be started"):
            await client.call_tool(PLANTED, {"step": {"folder": str(tmp_path)}})
    (folder,) = folders
    assert not await asyncio.to_thread(os.path.lexists, folder)


def _requested(
    folder: Path, kind: str, parameters: dict[str, JsonValue], root: Path | None
) -> Path:
    """Write the request of a run into an own folder, run the worker on it here, give the folder.

    Returns:
        Path: The folder of the run.
    """
    folder.mkdir()
    request = RunRequest(kind=kind, parameters=parameters, project=root)
    (folder / REQUEST_FILE).write_text(request.model_dump_json(), encoding="utf-8")
    _run_worker.run_request(folder)
    return folder


def test_the_worker_leaves_exactly_the_output_of_the_view(
    session: ProjectSession, tmp_path: Path
) -> None:
    """The step runs on the bound project; only the output file is left beside the request."""
    shift: dict[str, JsonValue] = {"source": _stored(session), "shift_ps": 0.5}
    root = session.project.root
    folder = _requested(tmp_path / "run", ShiftT0.kind, shift, root)
    assert sorted(path.name for path in folder.iterdir()) == sorted((REQUEST_FILE, OUTPUT_FILE))
    step = ShiftT0.model_validate(shift)
    expected = run_view_step(step, ShiftT0.output_model, project=session, door="mcp")
    written = (folder / OUTPUT_FILE).read_text(encoding="utf-8")
    assert ShiftT0.output_model.model_validate_json(written) == expected


def test_the_worker_binds_its_project_as_strictly_as_the_server(
    session: ProjectSession, tmp_path: Path
) -> None:
    """An absolute path, which the MCP door refuses, is refused in the run too, in words."""
    table = session.project.root / "t.csv"
    table.write_text("x,a\n0,1\n1,2\n", encoding="utf-8")
    parameters: dict[str, JsonValue] = {
        "path": str(table),
        "options": {"axis_unit": "eV", "value_unit": "1"},
    }
    folder = _requested(tmp_path / "run", "read", parameters, session.project.root)
    assert not (folder / OUTPUT_FILE).exists()
    with pytest.raises(PathOutsideProjectError) as refused:
        run_view_step(
            Read.model_validate(parameters),
            Read.output_model,
            project=session,
            door="mcp",
        )
    assert (folder / ERROR_FILE).read_text(encoding="utf-8") == str(refused.value)


def test_an_unexpected_failure_of_a_run_tells_the_client_its_class_and_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A message may hold a path or a value of the user: the file has the class, stderr the rest."""

    def broken(*_: object) -> None:
        private = "value 42 of data/of-a-user.csv"
        raise KeyError(private)

    monkeypatch.setattr(_run_worker, "_view_handler", broken)
    parameters: dict[str, JsonValue] = {"source": "sha256:" + "0" * 64, "shift_ps": 0.5}
    folder = _requested(tmp_path / "run", ShiftT0.kind, parameters, None)
    assert (folder / ERROR_FILE).read_text(encoding="utf-8") == (
        "the step stopped with an unexpected KeyError"
    )
    assert "KeyError" in capsys.readouterr().err
    assert not (folder / OUTPUT_FILE).exists()


def test_the_worker_writes_utf8_whatever_the_locale_of_the_server(tmp_path: Path) -> None:
    """A unit with a micro sign arrives unchanged on a system whose locale is plain C."""
    target = tmp_path / "output.json"
    code = (
        "import sys; from pathlib import Path\n"
        "from spectrafit.mcp._run_worker import _write\n"
        "_write(Path(sys.argv[1]), '\\u00b5eV')\n"
    )
    env = os.environ | {"LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    command = [sys.executable, "-c", code, str(target)]
    subprocess.run(command, env=env, check=True, timeout=120)  # noqa: S603  # own interpreter
    assert target.read_bytes() == "µeV".encode()
