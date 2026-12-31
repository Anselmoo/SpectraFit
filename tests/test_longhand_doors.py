"""One Longhand handler for the three doors.

The view step `LonghandExport` is what the CLI command, the notebook function and the MCP tool
are generated from. One target exported by ``sf report export-longhand``,
``spectrafit.export_longhand`` and the ``report_export_longhand`` MCP tool is the same bytes:
one sha256. An agent session that only calls MCP tools reads a file, regrids and
fits it, commits both results and exports them to scripts that reproduce their ResultDigest.
The library runner (`run_view_step`) resolves the step's paths under the
session's policy: under the MCP policy (`STRICT`) an outside input is refused before anything
is read.
"""

import json
import typing
from pathlib import Path

import numpy as np
import pytest
from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport
from pydantic import JsonValue, TypeAdapter, ValidationError
from tests.agent_proposals import file_tool_proposal
from tests.longhand_project import (
    MODEL,
    OPTIONS,
    Project,
    export,
    make_project,
    run_code,
    run_file,
    save,
    table,
)

import spectrafit
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.cli._manifest import MANIFEST
from spectrafit.mcp import build_server
from spectrafit.mcp._generator import generate_tools
from spectrafit.prep.mask import Ranges, XRange
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.hashing import content_hash
from spectrafit.project.identities import result_digest
from spectrafit.project.operations import run_view_step
from spectrafit.project.registry import REGISTRY
from spectrafit.project.session import (
    PROJECT_ENV,
    PathOutsideProjectError,
    ProjectSession,
    init_project,
    open_project,
    resolve_step_paths,
)
from spectrafit.project.tiers import ModelledResult, PreparedSignal, RawSignal, SourceFile
from spectrafit.report.longhand.export import LonghandText
from spectrafit.report.longhand.program import LonghandRefusedError
from spectrafit.report.longhand.step import LonghandExport, LonghandSource
from spectrafit.report.model import ReportError
from spectrafit.steps import Door, registered_steps
from spectrafit.steps.paths import PathPolicy, ProjectPath

DOORS: tuple[Door, ...] = ("library", "cli", "notebook", "mcp")


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Project:
    return make_project(tmp_path_factory.mktemp("doors"))


def _step(project: Project, *, fit: bool = True, path: str = "data/fe_k.dat") -> LonghandExport:
    stored = project.fit_prepared
    return LonghandExport(
        target=content_hash(stored.stored) if fit else content_hash(project.prepared),
        sources=(LonghandSource(path=ProjectPath.model_validate(path), options=OPTIONS),),
        model=stored.result.request.model if fit else None,
        settings=stored.result.request.settings,
    )


def test_every_door_has_its_generated_entry_point() -> None:
    assert LonghandExport in registered_steps()
    assert callable(spectrafit.export_longhand)
    assert any(entry.kind == "export_longhand" and entry.view_only for entry in MANIFEST)
    tools = generate_tools([LonghandExport], project=None, gate=ApprovalGate())
    assert [tool.name for tool in tools] == ["report_export_longhand"]
    assert tools[0].read_only


@pytest.mark.parametrize("policy", [PathPolicy.LOCATE, PathPolicy.STRICT])
def test_every_door_value_gives_the_same_bytes_as_the_library_handler(
    project: Project, policy: PathPolicy
) -> None:
    session = open_project(project.root, policy=policy)
    step = _step(project)
    viewed = run_view_step(step, LonghandText, project=session, door="library")
    resolved = resolve_step_paths(step, project=session)
    texts = {resolved.run(session.fetch, door=door) for door in DOORS}
    library = export(
        project, content_hash(project.fit_prepared.stored), fit=project.fit_prepared.result
    )
    assert texts == {viewed} == {library}
    assert len({text.sha256 for text in texts}) == 1
    assert set(DOORS) == set(typing.get_args(Door.__value__))


def test_an_mcp_session_exports_a_committed_target_that_reproduces_its_digest(
    project: Project,
) -> None:
    session = open_project(project.root, policy=PathPolicy.STRICT)
    made = run_view_step(_step(project, fit=False), LonghandText, project=session, door="library")
    finished = run_file(save(project, made))
    assert finished.returncode == 0, finished.stderr
    assert result_digest(project.prepared) in finished.stdout


def test_an_mcp_session_refuses_an_outside_input(tmp_path: Path) -> None:
    project = make_project(tmp_path, outside=True)
    session = open_project(project.root, policy=PathPolicy.STRICT)
    step = _step(project, path=str(project.sources[0].file))
    with pytest.raises(PathOutsideProjectError):
        run_view_step(step, LonghandText, project=session, door="library")


def test_a_wrong_ledger_path_or_a_model_for_a_signal_is_refused(project: Project) -> None:
    session = open_project(project.root, policy=PathPolicy.LOCATE)
    for given in ("data/fe_k.dat", "nested/.spectrafit/runs.jsonl"):
        with pytest.raises(ValidationError, match="bound project's run ledger"):
            LonghandExport.model_validate(
                {
                    "target": content_hash(project.prepared),
                    "sources": [
                        {
                            "path": "data/fe_k.dat",
                            "options": {"axis_unit": "eV", "value_unit": "a.u."},
                        }
                    ],
                    "ledger": given,
                }
            )
    model = project.fit_prepared.result.request.model
    signal = LonghandExport(
        target=content_hash(project.prepared),
        sources=(
            LonghandSource(path=ProjectPath.model_validate("data/fe_k.dat"), options=OPTIONS),
        ),
        model=model,
    )
    with pytest.raises(LonghandRefusedError, match="not a fit result"):
        run_view_step(signal, LonghandText, project=session, door="library")


JOINT_REFUSED = (
    "a joint fit cannot be exported as longhand. Next step: write its steps as Python calls with "
    "sf recipe export --target RESULT_ID --to python."
)


def _joint(folder: Path, *, commit: bool) -> tuple[ProjectSession, str]:
    """Fit two stored spectra together in a project of its own.

    Args:
        folder (Path): An empty folder for the project.
        commit (bool): Commit the result.

    Returns:
        tuple[ProjectSession, str]: The project and the content id of the result.
    """
    init_project(folder)
    session = open_project(folder, policy=PathPolicy.LOCATE)
    rng = np.random.default_rng(5)
    axis = np.linspace(7100.0, 7120.0, 61)
    (peak, line) = MODEL.components
    ids: list[str] = []
    for place, height in enumerate((2.0, 3.0)):
        name = f"run{place}.csv"
        folder.joinpath(name).write_text("only its name is used\n", encoding="utf-8")
        curve = height * np.exp(-0.5 * ((axis - 7110.0) / 1.5) ** 2) + 0.4
        signal = RawSignal(
            axis=axis,
            values=curve + rng.normal(0.0, 0.02, axis.size),
            axis_unit="eV",
            value_unit="a.u.",
            source=SourceFile(path=name, sha256="sha256:" + f"{place}" * 64),
        )
        ids.append(session.store.put(signal))
    assert (peak.kind, line.kind) == ("gaussian", "linear")
    result = spectrafit.joint(
        sources=tuple(ids), model=MODEL, shared=(f"{peak.id}.sigma",), project=session
    )
    assert result.result_id is not None
    if commit:
        spectrafit.commit(target=result.result_id, project=session)
    else:
        session.runs.path.touch()  # a project that has a ledger, without this result
    return session, result.result_id


@pytest.mark.parametrize("commit", [True, False], ids=["committed", "not-committed"])
@pytest.mark.parametrize("with_model", [True, False], ids=["with-model", "without-model"])
def test_a_joint_fit_gets_one_answer_with_and_without_its_model(
    tmp_path: Path, *, commit: bool, with_model: bool
) -> None:
    session, target = _joint(tmp_path, commit=commit)
    step = LonghandExport(
        target=target,
        sources=(LonghandSource(path=ProjectPath.model_validate("run0.csv"), options=OPTIONS),),
        model=MODEL if with_model else None,
    )
    with pytest.raises(LonghandRefusedError) as refused:
        run_view_step(step, LonghandText, project=session, door="library")
    assert str(refused.value) == JOINT_REFUSED


def test_the_recipe_the_refusal_names_repeats_the_joint_fit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session, target = _joint(tmp_path, commit=True)
    args = ["recipe", "export", "--target", target, "--to", "python", "--project", str(tmp_path)]
    assert run_cli(app, args) == codes.OK
    script = capsys.readouterr().out
    finished = run_code(script + "\nprint(joint.result_id)\n", session.project.root)
    assert finished.returncode == 0, finished.stderr
    assert finished.stdout.strip().endswith(target)


def test_a_report_of_a_joint_fit_says_what_there_is_instead(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session, target = _joint(tmp_path, commit=True)
    with pytest.raises(ReportError) as refused:
        spectrafit.build_report(target=target, title="t", project=session)
    assert str(refused.value) == (
        f"{target} is a joint fit, and there is no report of a joint fit yet. Next step: read it "
        "with sf show result --target RESULT_ID and draw it with stacked_figure of "
        "spectrafit.show.builders."
    )
    args = ["show", "result", "--target", target, "--project", str(tmp_path)]
    assert run_cli(app, args) == codes.OK
    assert "joint fit" in capsys.readouterr().out


def test_an_uncommitted_signal_is_sent_to_the_call_a_user_has(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    project.ledger.path.unlink()
    prepared = content_hash(project.prepared)
    with pytest.raises(LonghandRefusedError) as signal:
        export(project, prepared)
    assert str(signal.value) == (
        "the prepared signal is kept in the project, but not committed. Next step: commit it "
        f"first: sf project commit --target {prepared}, or sf.commit with this target in Python; "
        "then repeat this call."
    )
    fitted = project.fit_prepared
    with pytest.raises(LonghandRefusedError) as fit:
        export(project, content_hash(fitted.stored), fit=fitted.result)
    assert str(fit.value) == (
        "the fit is committed, but the prepared signal it was fitted to is not. Next step: commit "
        f"it first: sf project commit --target {prepared}, or sf.commit with this target in "
        "Python; then repeat this call."
    )


def test_the_command_the_refusal_names_opens_the_way_to_the_notebook(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The way of a user: read, cut a window, fit, commit the fit, export."""
    init_project(tmp_path)
    session = open_project(tmp_path, policy=PathPolicy.LOCATE)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "fe_k.dat").write_bytes(table())
    raw = spectrafit.read(
        path=ProjectPath.model_validate("data/fe_k.dat"), options=OPTIONS, project=session
    ).content_ids[0]
    window = Ranges(ranges=(XRange(lo=7105.0, hi=7135.0),), where="outside")
    cut = spectrafit.mask(source=raw, methods=(window,), reason="window", project=session)
    fit = spectrafit.fit(source=cut.content_id, model=MODEL, project=session)
    assert fit.result_id is not None
    spectrafit.commit(target=fit.result_id, project=session)
    step = _export_step(fit.result_id, fit=True) | {"form": "notebook"}
    options = [
        part
        for key, value in step.items()
        for part in (f"--{key}", value if isinstance(value, str) else json.dumps(value))
    ]
    args = ["report", "export-longhand", *options, "--project", str(tmp_path)]
    assert run_cli(app, args) == codes.DATA
    told = capsys.readouterr().err
    command = told.partition("commit it first: sf ")[2].partition(",")[0].split()
    assert command == ["project", "commit", "--target", cut.content_id]
    assert run_cli(app, [*command, "--project", str(tmp_path), "--yes"]) == codes.OK
    capsys.readouterr()
    cells = json.loads(_cli_text(tmp_path, step, capsys).text)["cells"]
    assert "code" in {cell["cell_type"] for cell in cells}


type Arguments = dict[str, JsonValue]
"""The ``step`` argument of an MCP tool."""

_JSON: TypeAdapter[Arguments] = TypeAdapter(Arguments)
SOURCES: list[JsonValue] = [
    {"path": "data/fe_k.dat", "options": _JSON.validate_json(OPTIONS.model_dump_json())}
]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _export_step(target: str, *, fit: bool) -> Arguments:
    """Give the step input of an export as a door takes it.

    Args:
        target (str): Content id of the target.
        fit (bool): The target is a fit result, so the model is given.

    Returns:
        Arguments: The step input.
    """
    step: Arguments = {"target": target, "sources": SOURCES}
    if fit:
        step["model"] = _JSON.validate_json(MODEL.model_dump_json())
    return step


def _cli_text(root: Path, step: Arguments, capsys: pytest.CaptureFixture[str]) -> LonghandText:
    """Export through ``sf report export-longhand``.

    Args:
        root (Path): The project folder.
        step (Arguments): The step input.
        capsys (pytest.CaptureFixture[str]): Reads the JSON output.

    Returns:
        LonghandText: What the command printed.
    """
    options = [
        part
        for key, value in step.items()
        for part in (f"--{key}", value if isinstance(value, str) else json.dumps(value))
    ]
    code = run_cli(app, ["report", "export-longhand", *options, "--project", str(root), "--json"])
    captured = capsys.readouterr()
    assert code == codes.OK, captured.err
    return LonghandText.model_validate_json(captured.out)


async def _mcp_text(session: ProjectSession, step: Arguments) -> LonghandText:
    """Export through the ``report_export_longhand`` MCP tool of a bound server.

    Args:
        session (ProjectSession): The project the server is bound to.
        step (Arguments): The step input.

    Returns:
        LonghandText: The structured content of the call.
    """
    async with Client(build_server(project=session)) as client:
        made = await client.call_tool("report_export_longhand", {"step": step})
    return LonghandText.model_validate_json(json.dumps(made.structured_content))


@pytest.mark.anyio
@pytest.mark.parametrize("target_kind", ["prepared", "fit"])
async def test_the_three_doors_export_one_target_to_the_same_bytes(
    target_kind: str,
    project: Project,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)
    fit = target_kind == "fit"
    target = content_hash(project.fit_prepared.stored if fit else project.prepared)
    step = _export_step(target, fit=fit)
    built = LonghandExport.model_validate_json(json.dumps(step))
    from_cli = _cli_text(project.root, step, capsys)
    from_notebook = spectrafit.export_longhand(
        target=built.target,
        sources=built.sources,
        model=built.model,
        project=open_project(project.root, policy=PathPolicy.LOCATE),
    )
    from_mcp = await _mcp_text(open_project(project.root, policy=PathPolicy.STRICT), step)
    texts = (from_cli, from_notebook, from_mcp)
    assert len({text.sha256 for text in texts}) == 1, texts
    assert len({text.text for text in texts}) == 1


async def _agent_commit(
    client: Client[FastMCPTransport], session: ProjectSession, tool: str, step: Arguments
) -> None:
    """Commit a step as an agent does: the proposal, the dry run, then the confirm token.

    Args:
        client (Client): A client of the bound server.
        session (ProjectSession): The project, where the approved proposal is filed.
        tool (str): The commit tool.
        step (Arguments): The step input.
    """
    file_tool_proposal(session, tool, step)
    dry = await client.call_tool(tool, {"step": step})
    assert dry.structured_content is not None
    token = dry.structured_content["confirm_token"]
    await client.call_tool(tool, {"step": step, "confirm_token": token})


@pytest.mark.anyio
async def test_an_agent_session_over_mcp_exports_its_targets_to_scripts_that_reproduce_them(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    (root / "data").mkdir(parents=True)
    init_project(root)
    (root / "data" / "fe_k.dat").write_bytes(table())
    session = open_project(root, policy=PathPolicy.STRICT)
    read: Arguments = {
        "path": "data/fe_k.dat",
        "options": {"axis_unit": "eV", "value_unit": "a.u."},
    }
    async with Client(
        build_server(project=session, gate=ApprovalGate(agent_commits=True))
    ) as client:
        await _agent_commit(client, session, "read_read_commit", read)
        seen = await client.call_tool("read_read", {"step": read})
        assert seen.structured_content is not None
        regrid: Arguments = {
            "source": seen.structured_content["documents"][0],
            "method": "linear",
            "target": {"kind": "uniform", "start": 7105.0, "stop": 7135.0, "step": 0.25},
        }
        view = await client.call_tool("prep_regrid", {"step": regrid})
        assert view.structured_content is not None
        prepared_id = str(view.structured_content["content_id"])
        await _agent_commit(client, session, "prep_regrid_commit", regrid)
        await _agent_commit(client, session, "project_commit_commit", {"target": prepared_id})
        fit: Arguments = {
            "source": prepared_id,
            "model": _JSON.validate_json(MODEL.model_dump_json()),
        }
        await _agent_commit(client, session, "fit_fit_commit", fit)
        (fit_id,) = (e.result_ids[-1] for e in session.operations.entries() if e.kind == "fit")
        await _agent_commit(client, session, "project_commit_commit", {"target": fit_id})
        exports: list[tuple[type[PreparedSignal | ModelledResult], str, LonghandText]] = []
        for doc_type, target in ((PreparedSignal, prepared_id), (ModelledResult, fit_id)):
            step = _export_step(target, fit=doc_type is ModelledResult)
            made = await client.call_tool("report_export_longhand", {"step": step})
            text = LonghandText.model_validate_json(json.dumps(made.structured_content))
            exports.append((doc_type, target, text))
    for doc_type, target, text in exports:
        script = root / "longhand" / text.file_name
        script.parent.mkdir(exist_ok=True)
        script.write_text(text.text, encoding="utf-8")
        finished = run_file(script)
        assert finished.returncode == 0, finished.stderr
        stored = session.store.get(doc_type, target, REGISTRY).document
        assert result_digest(stored) in finished.stdout
