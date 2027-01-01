"""The MCP door bound to one project: views never write, commits persist.

`build_server(project=...)` passes the session to every generated tool; `serve()` binds from
`--project`, else `SPECTRAFIT_PROJECT`, else none, and a failed binding goes to stderr with the
setup code 78, never to stdout (the protocol channel).
"""

import hashlib
import importlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path
from typing import ClassVar, Final, Literal, override

import numpy as np
import pytest
from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport
from fastmcp.exceptions import ToolError
from mcp_types import Tool
from pydantic import BaseModel, JsonValue
from tests.agent_proposals import committed, file_proposal, file_tool_proposal
from tests.longhand_project import OPTIONS, make_project
from tests.prep_signals import raw
from tests.report_fit import UNITS, gaussian_request
from tests.step_examples import examples_of_new_kinds, filled
from tests.test_seed_step_door import X, spectrum, template, with_masked_spike

import spectrafit as sf
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.seed import propose
from spectrafit.mcp import _adapter, build_server, serve
from spectrafit.model.components import ConstantBackground, FitModel, ParameterSpec
from spectrafit.model.expression_check import ExpressionCheckStep
from spectrafit.prep.smooth import GaussianKernel, Smooth
from spectrafit.project import operations
from spectrafit.project.approval import ApprovalGate, HumanApproval
from spectrafit.project.claim_ledger import FalsificationRule, NewClaim
from spectrafit.project.hashing import content_hash
from spectrafit.project.identities import new_run_id
from spectrafit.project.ledger import RunEntry
from spectrafit.project.operations import commit_step
from spectrafit.project.proposals import ProposeCode
from spectrafit.project.recipe import document_of
from spectrafit.project.session import (
    ProjectBindingError,
    ProjectSession,
    init_project,
    open_project,
)
from spectrafit.project.staleness import Supersede
from spectrafit.project.tiers import RawSignal
from spectrafit.steps import Door, FetchDocument, Step, Unit
from spectrafit.steps.paths import PathPolicy, ProjectPath
from spectrafit.synthetic.spec import AxisGrid, GaussianNoise, SyntheticSpec

pytestmark = [pytest.mark.anyio]

type Mode = Literal["legacy", "auto"]
SETUP: Final = 78


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(params=["legacy", "auto"])
def mode(request: pytest.FixtureRequest) -> Mode:
    return "legacy" if request.param == "legacy" else "auto"


def _scan(seed: int) -> RawSignal:
    values = np.random.default_rng(seed).normal(0.0, 1.0, 40)
    return raw(np.arange(40.0), values, np.ones(40))


def _kinetic() -> RawSignal:
    axis, values = np.array([-1.0, 0.0, 0.5, 2.0]), np.array([0.0, 0.1, 0.8, 0.4])
    return raw(axis, values, np.ones(4), axis_unit="ps")


def _proposed(project: ProjectSession, code: str) -> str:
    step = ProposeCode(code=code, missing_kind="probe_reader")
    approval = HumanApproval(preview_digest=None)
    commit_step(step, approval=approval, project=project, gate=None, door="library")
    return hashlib.sha256(code.encode()).hexdigest()


def _checked(project: ProjectSession) -> int:
    step = ExpressionCheckStep(expression="undone")
    approval = HumanApproval(preview_digest=None)
    done = commit_step(step, approval=approval, project=project, gate=None, door="library")
    assert done.operation_id is not None
    return done.operation_id


def _hdf5_file(root: Path) -> str:
    h5py = importlib.import_module("h5py")

    (root / "data").mkdir(exist_ok=True)
    with h5py.File(root / "data" / "scan.h5", "w") as handle:
        handle.create_dataset("signal", data=[1.0, 2.0, 3.0])
    return "data/scan.h5"


def _stale_run(project: ProjectSession) -> str:
    """Smooth a spare signal, then record that another one takes the signal's place.

    Returns:
        str: The content id of the smoothed signal, which is stale now.
    """
    old, new = project.store.put(_scan(3)), project.store.put(_scan(4))
    step = Smooth(source=old, method=GaussianKernel(sigma_points=1.5))
    run = content_hash(document_of(step.run(project.fetch)))
    project.operations.append(origin="human", step=step, result_ids=(run,))
    project.operations.append(origin="human", step=Supersede(old=old, new=new))
    return run


def _claims(project: ProjectSession, source: str) -> dict[str, JsonValue]:
    """Register two claims about a spectrum and store one fit for each.

    Returns:
        dict[str, JsonValue]: The input of the selection between them.
    """
    level = FitModel(components=(ConstantBackground(id="c", c=ParameterSpec(value=1.0)),))
    rule = FalsificationRule(criterion="aic", margin=10.0)
    runs: list[JsonValue] = []
    for name, model in (("peak", template()), ("flat", level)):
        step = Fit(source=source, model=model)
        made = document_of(step.run(project.fetch))
        target = content_hash(made)
        project.store.put(made)
        project.runs.append(RunEntry(run_id=new_run_id(), status="stored", content_id=target))
        runs.append(target)
        claim = NewClaim(name=name, statement="s", falsification=rule, scope=(source,))
        project.operations.append(origin="human", step=claim)
    return {"claims": ["peak", "flat"], "runs": runs}


def _shown(project: ProjectSession, source: str) -> str:
    """Fit a signal and commit the result, so that the step that made it is kept.

    Returns:
        str: The content id of the stored result.
    """
    fitted = sf.fit(source=source, model=template(), project=project)
    assert fitted.result_id is not None
    return sf.commit(target=fitted.result_id, project=project).target


def _view_inputs(project: ProjectSession) -> dict[str, dict[str, JsonValue]]:
    """Give the fixture input of every registered view tool, as its own door test uses it.

    A prepare kind without an input here gets the example of its own test module (`StepExample`).

    Args:
        project (ProjectSession): The project whose store gets the input signals.

    Returns:
        dict[str, dict[str, JsonValue]]: The step input of each view tool, by tool name.
    """
    first, second = project.store.put(_scan(1)), project.store.put(_scan(2))
    kinetic = project.store.put(_kinetic())
    spiked = project.store.put(with_masked_spike())
    # a fit commit replays its input's lineage before it stores: fit a raw signal
    measured = project.store.put(raw(X, spectrum()))
    patches = propose(X, spectrum(), template=template()).patches
    model = json.loads(template().model_dump_json())
    # the longhand project shares the bound root: a data file, a committed run and its fit
    fitted = make_project(project.project.root.parent).fit_prepared
    fit = content_hash(fitted.stored)
    smooth = Smooth(source=first, method=GaussianKernel(sigma_points=1.5))
    workspace, smoothed = project.workspace.run(smooth)
    project.replace_workspace(workspace)
    prepared = content_hash(document_of(smoothed))
    project.operations.append(origin="human", step=smooth, result_ids=(prepared,))
    core = version("spectrafit-core")
    (project.project.root / "uv.lock").write_text(
        f'version = 1\n[[package]]\nname = "spectrafit-core"\nversion = "{core}"\n'
    )
    stale = _stale_run(project)
    claims = _claims(project, measured)
    sf.new_collection(name="held", members=(first,), project=project)
    sf.snapshot(name="taken", revisions=(first,), project=project)
    sample, iron = (
        project.store.put(raw(np.linspace(-5.0, 5.0, 20), np.full(20, level), axis_unit="mm/s"))
        for level in (1.0, 2.0)
    )
    inputs: dict[str, dict[str, JsonValue]] = {
        "prep_calibrate_velocity": {
            "source": sample,
            "reference": iron,
            "calibration": {
                "reference": iron,
                "gain": 1.02,
                "offset": 0.05,
                "gain_sigma": 1e-3,
                "offset_sigma": 2e-3,
                "correlation": 0.0,
                "resolved_lines": 6,
            },
        },
        "project_new_collection": {"name": "pair", "members": [first, second]},
        "project_move_member": {"collection": "held", "member": first, "to": prepared},
        "project_list_collections": {},
        "show_result": {"target": _shown(project, measured)},
        "report_write_report": {"target": _shown(project, measured)},
        "project_snapshot": {"name": "pair", "revisions": [first, second]},
        "project_show_snapshot": {"name": "taken"},
        "project_find_documents": {"doc_type": "raw_signal"},
        "prep_combine": {
            "source": first,
            "other": second,
            "operation": "difference",
            "ratio_floor": 1e-6,
        },
        "prep_derivative": {"source": first, "method": {"method": "central_difference"}},
        "prep_despike": {"source": spiked, "method": {"method": "hampel", "window_x": 0.5}},
        "assess_audit_consistency": {"runs": [fit, first]},
        "report_close_report": {
            "target": fit,
            "sources": [
                {"path": "data/fe_k.dat", "options": json.loads(OPTIONS.model_dump_json())}
            ],
            "model": json.loads(fitted.result.request.model.model_dump_json()),
            "settings": json.loads(fitted.result.request.settings.model_dump_json()),
        },
        "report_export_longhand": {
            "target": fit,
            "sources": [
                {"path": "data/fe_k.dat", "options": json.loads(OPTIONS.model_dump_json())}
            ],
            "model": json.loads(fitted.result.request.model.model_dump_json()),
            "settings": json.loads(fitted.result.request.settings.model_dump_json()),
        },
        "prep_mask": {
            "source": first,
            "methods": [{"method": "value_range", "hi": 1.0}],
            "reason": "clip",
        },
        "prep_smooth": {"source": first, "method": {"method": "gaussian", "sigma_points": 1.5}},
        "prep_regrid": {
            "source": first,
            "method": "bin_mean",
            "target": {"kind": "factor", "factor": [4]},
        },
        "prep_merge": {"sources": [first, second], "weighting": "equal"},
        "prep_shift_t0": {"source": kinetic, "shift_ps": 0.5},
        "fit_seed_peaks": {"source": spiked, "template": model},
        "fit_fit": {"source": measured, "model": model},
        "fit_joint": {"sources": [measured], "model": model},
        "read_explain_hdf5": {"path": _hdf5_file(project.project.root)},
        "read_read": {
            "path": "data/fe_k.dat",
            "options": json.loads(OPTIONS.model_dump_json()),
        },
        "fit_apply_patch": {
            "template": model,
            "patches": [json.loads(patch.model_dump_json()) for patch in patches],
        },
        "model_expression_check": {"expression": "a*x + b"},
        "project_propose_code": {"code": "x = 1\n", "missing_kind": "probe_reader"},
        "project_discard_proposal": {"proposal_id": _proposed(project, "kept = 1\n")},
        "project_propose_action": {
            "action": "expression_check",
            "parameters_json": '{"expression": "never"}',
            "rationale": "why",
            "predicted_outcome": "what",
        },
        "project_reject_action": {
            "proposal_id": file_proposal(project, ExpressionCheckStep(expression="unwanted"))
        },
        "project_session_export": {},
        "project_supersede": {"old": project.store.put(_scan(5)), "new": second},
        "project_run_states": {},
        "project_new_claim": {
            "name": "new",
            "statement": "one line",
            "falsification": {"criterion": "bic", "margin": 10.0},
            "scope": [first],
        },
        "project_select_claim": claims,
        "project_list_claims": {},
        "project_replay": {"target": stale, "replaces": [stale]},
        "project_undo": {"operation_id": _checked(project)},
        "project_recipe_show": {"target": prepared},
        "project_watch_poll_once": {"folder": ".", "pattern": "*.csv"},
        "project_dataset_revisions": {"source": prepared},
        "project_commit": {"target": prepared},
        "project_recipe_export": {"target": prepared, "to": "python"},
        "report_build_report": {
            "request": json.loads(gaussian_request().model_dump_json()),
            "title": "Gaussian on a line",
            "units": [{"name": name, "unit": unit} for name, unit in UNITS.items()],
        },
        "report_simulate": {"spec": json.loads(_synthetic_spec().model_dump_json())},
        "report_synthetic_scenario": {"name": "G1", "replicate": 0},
        "report_save_synthetic": {
            "name": "flat",
            "spec": json.loads(_synthetic_spec().model_dump_json()),
        },
        "report_verify": {"names": []},
    }
    ids = {"a": first, "b": second, "k": kinetic, "sample": sample, "iron": iron}
    written = {name.removeprefix("prep_") for name in inputs if name.startswith("prep_")}
    for kind, example in examples_of_new_kinds(written).items():
        inputs[f"prep_{kind}"] = {key: filled(value, ids) for key, value in example.step.items()}
    return inputs


def _synthetic_spec() -> SyntheticSpec:
    return SyntheticSpec(
        axis=AxisGrid(lo=0.0, hi=1.0, n=5, unit="eV"),
        model=FitModel(components=(ConstantBackground(id="c", c=ParameterSpec(value=2.0)),)),
        noise=GaussianNoise(sigma=0.1),
        seed=7,
        value_unit="a.u.",
    )


def _is_commit(tool: Tool) -> bool:
    """Tell a commit tool by its role, not its name: ``project_commit`` is a view.

    Returns:
        bool: True for a tool that is not read-only.
    """
    return tool.annotations is not None and tool.annotations.read_only_hint is False


def _state(root: Path) -> dict[str, str]:
    # every entry below the root, so a view that writes into an output folder is caught too
    return {
        path.relative_to(root).as_posix(): (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "folder"
        )
        for path in sorted(root.rglob("*"))
    }


def test_the_state_hash_sees_a_file_in_an_output_folder(mcp_project: ProjectSession) -> None:
    root = mcp_project.project.root
    before = _state(root)
    (root / "procedures").mkdir(exist_ok=True)
    (root / "procedures" / "probe.py").write_text("x = 1\n")
    assert _state(root) != before


async def test_each_generated_view_tool_leaves_the_store_byte_identical(
    mode: Mode, mcp_project: ProjectSession
) -> None:
    inputs = _view_inputs(mcp_project)
    async with Client(build_server(project=mcp_project), mode=mode) as client:
        views = {
            tool.name
            for tool in await client.list_tools()
            if tool.annotations is not None and tool.annotations.read_only_hint
        }
        assert views == set(inputs), "every view tool needs a fixture input"
        for name in sorted(views):
            before = _state(mcp_project.project.root)
            result = await client.call_tool(name, {"step": inputs[name]})
            assert result.structured_content is not None
            assert _state(mcp_project.project.root) == before, name


async def test_a_bound_commit_persists_one_operation_with_origin_agent(
    mode: Mode, mcp_project: ProjectSession
) -> None:
    arguments: dict[str, JsonValue] = {"step": {"expression": "x"}}
    file_tool_proposal(mcp_project, "model_expression_check_commit", arguments["step"])
    async with Client(
        build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True)), mode=mode
    ) as client:
        dry = await client.call_tool("model_expression_check_commit", arguments)
        assert dry.structured_content is not None
        token = dry.structured_content["confirm_token"]
        await client.call_tool(
            "model_expression_check_commit", {**arguments, "confirm_token": token}
        )
    lines = (mcp_project.project.root / ".spectrafit" / "operations.jsonl").read_text()
    (proposal, entry) = [json.loads(line) for line in lines.splitlines()]
    assert (proposal["kind"], entry["proposal_id"]) == ("propose_action", 1)
    assert (entry["origin"], entry["kind"], entry["operation_id"]) == (
        "agent",
        "expression_check",
        2,
    )


async def test_an_unbound_server_issues_no_token_and_refuses_a_token(mode: Mode) -> None:
    gate = ApprovalGate(agent_commits=True)
    arguments: dict[str, JsonValue] = {"step": {"expression": "x"}}
    async with Client(build_server(gate=gate), mode=mode) as client:
        dry = await client.call_tool("model_expression_check_commit", arguments)
        assert dry.structured_content is not None
        assert dry.structured_content["confirm_token"] is None
        assert dry.structured_content["reason"] == "unbound"
        assert "--project" in str(dry.structured_content["next_step"])
        with pytest.raises(ToolError, match="no project is bound"):
            await client.call_tool(
                "model_expression_check_commit", {**arguments, "confirm_token": "t"}
            )
    assert gate.pending_count == 0


async def test_a_broken_lineage_at_mcp_issues_no_token_and_writes_nothing(
    mode: Mode, mcp_project: ProjectSession
) -> None:
    gate = ApprovalGate(agent_commits=True)
    raw_only = mcp_project.store.put(_scan(3))
    arguments: dict[str, JsonValue] = {"step": {"target": raw_only}}
    before = _state(mcp_project.project.root)
    async with Client(build_server(project=mcp_project, gate=gate), mode=mode) as client:
        with pytest.raises(ToolError, match="lineage"):
            await client.call_tool("project_commit", arguments)
        with pytest.raises(ToolError, match="lineage"):
            await client.call_tool("project_commit_commit", arguments)
    assert gate.pending_count == 0
    assert _state(mcp_project.project.root) == before
    assert mcp_project.runs.entries() == ()
    assert mcp_project.operations.entries() == ()


def test_serve_binds_the_project_of_the_option(
    monkeypatch: pytest.MonkeyPatch, mcp_project: ProjectSession
) -> None:
    bound: list[ProjectSession | None] = []

    def capture(
        *,
        project: ProjectSession | None,
        gate: ApprovalGate,
        units: frozenset[Unit] | None,
        output_schemas: bool,
    ) -> _NoRun:
        assert not gate.agent_commits
        assert not output_schemas
        assert units is None
        bound.append(project)
        return _NoRun()

    monkeypatch.setattr(_adapter, "build_server", capture)
    serve(["--project", str(mcp_project.project.root)])
    (session,) = bound
    assert session is not None
    assert session.project.root == mcp_project.project.root
    assert session.policy == "strict"


def test_serve_binds_the_project_of_the_variable(
    monkeypatch: pytest.MonkeyPatch, mcp_project: ProjectSession
) -> None:
    bound: list[ProjectSession | None] = []

    def capture(
        *,
        project: ProjectSession | None,
        gate: ApprovalGate,
        units: frozenset[Unit] | None,
        output_schemas: bool,
    ) -> _NoRun:
        assert not gate.agent_commits
        assert not output_schemas
        assert units is None
        bound.append(project)
        return _NoRun()

    monkeypatch.setattr(_adapter, "build_server", capture)
    monkeypatch.setenv("SPECTRAFIT_PROJECT", str(mcp_project.project.root))
    serve([])
    (session,) = bound
    assert session is not None
    assert session.project.root == mcp_project.project.root


@pytest.mark.parametrize(
    ("argv", "variable", "problem"),
    [
        ([], "", "SPECTRAFIT_PROJECT is set but empty"),
        ([], "relative/folder", "SPECTRAFIT_PROJECT is a relative path"),
        (["--unknown"], None, "the server takes only --project <folder>"),
        (["--project"], None, "the server takes only --project <folder>"),
        (["--project", "/no/such/folder/for/spectrafit"], None, "check the --project value"),
    ],
)
def test_a_failed_binding_goes_to_stderr_and_exits_78(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    variable: str | None,
    problem: str,
) -> None:
    if variable is None:
        monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)
    else:
        monkeypatch.setenv("SPECTRAFIT_PROJECT", variable)
    monkeypatch.setattr("fastmcp.FastMCP.run", lambda _self: pytest.fail("must not serve"))
    with pytest.raises(SystemExit) as stopped:
        serve(argv)
    assert stopped.value.code == SETUP
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("spectrafit mcp: ")
    assert problem in captured.err


def _refused(capsys: pytest.CaptureFixture[str], argv: list[str]) -> str:
    with pytest.raises(SystemExit) as stopped:
        serve(argv)
    assert stopped.value.code == SETUP
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("spectrafit mcp: ")
    assert captured.err.count("\n") == 1, captured.err
    return captured.err


def test_a_folder_that_is_no_project_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)
    assert "it is not a project" in _refused(capsys, ["--project", str(tmp_path)])


def test_an_empty_project_option_is_refused_inside_a_project(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mcp_project: ProjectSession,
) -> None:
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)
    monkeypatch.chdir(mcp_project.project.root)
    monkeypatch.setattr("fastmcp.FastMCP.run", lambda _self: pytest.fail("must not serve"))
    assert "--project is empty" in _refused(capsys, ["--project", ""])


@pytest.mark.parametrize(
    "error",
    [PermissionError(13, "Permission denied"), OSError(5, "Input/output error\nsecond line")],
)
def test_an_os_error_while_binding_exits_78_with_one_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mcp_project: ProjectSession,
    error: OSError,
) -> None:
    def failing(*_args: object, **_kwargs: object) -> ProjectSession:
        raise error

    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)
    monkeypatch.setattr(_adapter, "open_project", failing)
    text = _refused(capsys, ["--project", str(mcp_project.project.root)])
    assert "cannot be read" in text
    monkeypatch.setattr(_adapter, "binding_root", failing)
    assert "cannot be read" in _refused(capsys, ["--project", "relative"])


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="root reads a folder of mode 000, and Windows has no such modes",
)
def test_an_unreadable_state_folder_exits_78(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mcp_project: ProjectSession,
) -> None:
    state = mcp_project.project.root / ".spectrafit"
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)
    state.chmod(0)
    try:
        _refused(capsys, ["--project", str(mcp_project.project.root)])
    finally:
        state.chmod(0o755)


def test_the_server_refuses_a_session_that_is_not_strict(tmp_path: Path) -> None:
    root = tmp_path / "loose"
    root.mkdir()
    init_project(root)
    with pytest.raises(ProjectBindingError, match="STRICT"):
        build_server(project=open_project(root, policy=PathPolicy.LOCATE))


async def test_a_token_of_one_project_is_refused_at_another(tmp_path: Path) -> None:
    sessions = []
    for name in ("a", "b"):
        root = tmp_path / name
        root.mkdir()
        init_project(root)
        sessions.append(open_project(root, policy=PathPolicy.STRICT))
    first, second = sessions
    for session in sessions:
        file_tool_proposal(session, "model_expression_check_commit", {"expression": "x"})
    gate = ApprovalGate(agent_commits=True)
    arguments: dict[str, JsonValue] = {"step": {"expression": "x"}}
    async with Client(build_server(project=first, gate=gate), mode="legacy") as client:
        token = await _token(client, "model_expression_check_commit", arguments["step"])
    async with Client(build_server(project=second, gate=gate), mode="legacy") as client:
        with pytest.raises(ToolError, match="different plan"):
            await client.call_tool(
                "model_expression_check_commit", {**arguments, "confirm_token": token}
            )
    assert committed(second) == ()
    assert committed(first) == ()


class _NoRun:
    def run(self, **_: bool) -> None:
        return None


async def _token(
    client: Client[FastMCPTransport],
    name: str,
    step: JsonValue,
    project: ProjectSession | None = None,
) -> str:
    if project is not None:
        file_tool_proposal(project, name, step)
    dry = await client.call_tool(name, {"step": step})
    assert dry.structured_content is not None
    token = dry.structured_content["confirm_token"]
    assert isinstance(token, str), name
    return token


async def test_every_live_commit_tool_refuses_unknown_used_expired_and_other_plan_tokens(
    mcp_project: ProjectSession,
) -> None:
    now = [0.0]
    gate = ApprovalGate(agent_commits=True, ttl_seconds=5.0, clock=lambda: now[0])
    inputs = _view_inputs(mcp_project)
    async with Client(build_server(project=mcp_project, gate=gate), mode="legacy") as client:
        commits = sorted(tool.name for tool in await client.list_tools() if _is_commit(tool))
        assert commits
        for name in commits:
            step = inputs[name.removesuffix("_commit")]
            recorded = name in {"project_propose_action_commit", "project_reject_action_commit"}
            proposed = None if recorded else mcp_project
            if proposed is not None:
                file_tool_proposal(proposed, name, step)
            with pytest.raises(ToolError, match="unknown or already used"):
                await client.call_tool(name, {"step": step, "confirm_token": "unknown"})
            other = await _token(
                client, "model_expression_check_commit", {"expression": "q"}, mcp_project
            )
            if name != "model_expression_check_commit":
                with pytest.raises(ToolError, match="for a different plan"):
                    await client.call_tool(name, {"step": step, "confirm_token": other})
            late = await _token(client, name, step, proposed)
            now[0] += 6.0
            with pytest.raises(ToolError, match="expired"):
                await client.call_tool(name, {"step": step, "confirm_token": late})
            token = await _token(client, name, step, proposed)
            await client.call_tool(name, {"step": step, "confirm_token": token})
            with pytest.raises(ToolError, match="unknown or already used"):
                await client.call_tool(name, {"step": step, "confirm_token": token})


async def test_every_commit_tool_takes_exactly_the_step_and_the_token(
    mcp_project: ProjectSession,
) -> None:
    async with Client(
        build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True)), mode="legacy"
    ) as client:
        tools = await client.list_tools()
    commits = [tool for tool in tools if _is_commit(tool)]
    assert commits
    for tool in commits:
        assert set(tool.input_schema["properties"]) == {"step", "confirm_token"}, tool.name
        assert tool.input_schema.get("required") == ["step"], tool.name


_ORDER: list[str] = []


class _SpyOut(BaseModel):
    text: str


class _Spy(Step):
    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "spy_order"
    summary: ClassVar[str] = "Record when it runs."
    output_model: ClassVar[type[BaseModel]] = _SpyOut

    source: ProjectPath

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _SpyOut:
        _ORDER.append(f"run:{door}")
        return _SpyOut(text=self.source.path.read_text())


async def test_every_generated_handler_resolves_the_paths_before_the_step_runs(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    (mcp_project.project.root / "raw").mkdir()
    (mcp_project.project.root / "raw" / "s.txt").write_text("inside")
    real = operations.resolve_step_paths

    def recorded(step: Step, *, project: ProjectSession | None) -> Step:
        _ORDER.append("resolve")
        return real(step, project=project)

    monkeypatch.setattr(operations, "resolve_step_paths", recorded)
    step: dict[str, JsonValue] = {"source": "raw/s.txt"}
    file_proposal(mcp_project, _Spy.model_validate(step))
    _ORDER.clear()
    gate = ApprovalGate(agent_commits=True)
    server = build_server(steps=(_Spy,), project=mcp_project, gate=gate)
    async with Client(server, mode="legacy") as client:
        view = await client.call_tool("report_spy_order", {"step": step})
        assert view.structured_content == {"text": "inside"}
        assert _ORDER == ["resolve", "run:mcp"]
        _ORDER.clear()
        token = await _token(client, "report_spy_order_commit", step)
        assert _ORDER == ["resolve"]
        _ORDER.clear()
        await client.call_tool("report_spy_order_commit", {"step": step, "confirm_token": token})
        assert _ORDER == ["resolve", "run:mcp"]
        with pytest.raises(ToolError):
            await client.call_tool("report_spy_order", {"step": {"source": "/etc/hostname"}})
    assert _ORDER == ["resolve", "run:mcp", "resolve"]
