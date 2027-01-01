"""Every agent commit at the MCP door accepts one stored proposal.

The session tests drive the server through the in-memory MCP client, as an agent does; the
expected digests are taken from the operation log by this file's own reading of the JSON lines,
or are sha256 values computed here from the documented plan preimage.
"""

import ast
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast

import numpy as np
import pytest
from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport
from fastmcp.exceptions import ToolError
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError
from tests.agent_proposals import committed, file_proposal
from tests.test_cli_read_then_fit import MODEL, OPTIONS
from tests.test_mcp_mapping import (
    APPROVAL_TARGET,
    COMMIT_TARGET,
    CONSENT_TARGET,
    _called_functions,
    _problems,
)

import spectrafit
import spectrafit as sf
from spectrafit.cli import app, run_cli
from spectrafit.errors import LogError, SpecError
from spectrafit.fitting import FitResult
from spectrafit.fitting.seed_step import ApplyPatch
from spectrafit.mcp import build_server
from spectrafit.mcp._generator import generate_tools
from spectrafit.model.components import ConstantBackground, FitModel, ParameterSpec
from spectrafit.model.expression_check import ExpressionCheckStep
from spectrafit.prep.mask import Mask, NonFinite
from spectrafit.prep.smooth import MovingAverage, Smooth
from spectrafit.project import commit, operation_log
from spectrafit.project.agent_actions import (
    MAX_PROPOSAL_TEXT,
    ActionProposalError,
    Proposal,
    ProposalRequiredError,
    ProposeAction,
    RejectAction,
    needs_proposal,
    stored_proposals,
)
from spectrafit.project.approval import (
    ApprovalDeniedError,
    ApprovalGate,
    DryRun,
    HumanApproval,
    Reason,
    TokenApproval,
)
from spectrafit.project.commit_step import ProjectCommit
from spectrafit.project.hashing import NUMERICS_EPOCH, content_hash, plan_hash
from spectrafit.project.operation_log import Operation, operation_of
from spectrafit.project.operations import CommitOutcome, commit_after_consent, commit_step
from spectrafit.project.proposals import ProposeCode
from spectrafit.project.recipe import LineageError, Recipe, document_of
from spectrafit.project.replay import ReplayFailure, ReplayReport
from spectrafit.project.session import (
    PathOutsideProjectError,
    ProjectBindingError,
    ProjectSession,
    open_project,
)
from spectrafit.project.session_export import (
    INLINE_LIMIT,
    SessionExport,
    SessionExportError,
    session_script,
)
from spectrafit.project.store import ObjectStore
from spectrafit.reading.read_step import Read
from spectrafit.report.synthetic_steps import SaveSynthetic
from spectrafit.steps import Step, registered_steps
from spectrafit.steps.options import MAX_TEXT_BYTES
from spectrafit.steps.paths import PathPolicy, ProjectPath
from spectrafit.synthetic.spec import AxisGrid, GaussianNoise, SyntheticSpec

if TYPE_CHECKING:
    from collections.abc import Callable


PROPOSE: Final = "project_propose_action_commit"
REJECT: Final = "project_reject_action_commit"
CHECK: Final = "model_expression_check_commit"
SRC: Final = Path(spectrafit.__file__).resolve().parent

type Arguments = dict[str, JsonValue]


class _Agent:
    """An MCP client that commits the way an agent does: dry run, then the token it got."""

    def __init__(self, client: Client[FastMCPTransport]) -> None:
        self.client = client

    async def call(self, tool: str, step: Arguments, token: str | None = None) -> Arguments:
        arguments: Arguments = {"step": step}
        if token is not None:
            arguments["confirm_token"] = token
        result = await self.client.call_tool(tool, arguments)
        assert result.structured_content is not None
        return dict(result.structured_content)

    async def commit(self, tool: str, step: Arguments) -> Arguments:
        dry = await self.call(tool, step)
        token = dry["confirm_token"]
        assert isinstance(token, str), dry
        return await self.call(tool, step, token)

    async def propose(self, tool: str, step: Arguments) -> int:
        filed = await self.commit(
            PROPOSE,
            {
                "action": tool.partition("_")[2].removesuffix("_commit"),
                "parameters_json": json.dumps(step),
                "rationale": "the next step of the analysis",
                "predicted_outcome": "the step succeeds",
            },
        )
        proposal_id = filed["operation_id"]
        assert isinstance(proposal_id, int)
        return proposal_id

    async def act(self, tool: str, step: Arguments) -> int:
        """Propose a step, then commit it; give the operation id of the commit.

        Returns:
            int: The operation id of the commit.
        """
        proposal_id = await self.propose(tool, step)
        done = await self.commit(tool, step)
        assert done["proposal_id"] == proposal_id
        assert isinstance(done["operation_id"], int)
        return done["operation_id"]


def _lines(project: ProjectSession) -> list[Arguments]:
    """Read the operation log as plain JSON, without the library's reader.

    Returns:
        list[Arguments]: One object per line.
    """
    path = project.project.root / ".spectrafit" / "operations.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _files(project: ProjectSession) -> dict[str, str]:
    """Hash every file of the project but the operation log and its lock.

    Returns:
        dict[str, str]: The sha256 by relative path.
    """
    root = project.project.root
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "operations.jsonl"
    }


def _digest(kind: str, parameters: str) -> str:
    """The operation digest, written out here.

    Returns:
        str: ``sha256:`` and the hex digest of the preimage.
    """
    preimage = f"spectrafit/plan/v1\n{kind}\n{NUMERICS_EPOCH}\n{parameters}"
    return "sha256:" + hashlib.sha256(preimage.encode()).hexdigest()


def test_an_agent_commit_without_a_proposal_is_refused(mcp_project: ProjectSession) -> None:
    gate = ApprovalGate(agent_commits=True)
    other = ExpressionCheckStep(expression="b")
    file_proposal(mcp_project, other)

    async def session() -> None:
        async with Client(build_server(project=mcp_project, gate=gate)) as client:
            agent = _Agent(client)
            step: Arguments = {"expression": "a*x"}
            dry = await agent.call(CHECK, step)
            assert dry["status"] == "dry_run"
            assert (dry["confirm_token"], dry["reason"]) == (None, "no_proposal")
            assert PROPOSE in str(dry["next_step"])
            # a token of the right plan, as if the gate had issued it without a proposal
            forged = gate.issue(str(dry["plan_hash"]), scope=mcp_project.project.root.as_posix())
            # and a real token, of another proposed plan
            lent = str((await agent.call(CHECK, {"expression": "b"}))["confirm_token"])
            for token in (forged.value, lent, "made-up"):
                with pytest.raises(ToolError, match="no open proposal is stored") as refused:
                    await agent.call(CHECK, step, token)
                assert PROPOSE in str(refused.value)
                assert len(_lines(mcp_project)) == 1
            assert gate.pending_count == 0  # both real tokens are spent by the refusal
            # the same step with a proposal goes through, and its Operation names the proposal
            proposal_id = await agent.propose(CHECK, step)
            done = await agent.commit(CHECK, step)
            operation, stored = _last(mcp_project), _lines(mcp_project)[proposal_id - 1]
            assert operation["operation_id"] == done["operation_id"] == len(_lines(mcp_project))
            assert operation["proposal_id"] == stored["operation_id"] == proposal_id
            record = json.loads(str(stored["parameters_json"]))
            assert operation["plan_hash"] == record["input_digest"] == dry["plan_hash"]

    asyncio.run(session())
    before = _lines(mcp_project)
    token = gate.issue(plan_hash(ExpressionCheckStep(expression="c"))).value
    with pytest.raises(ProposalRequiredError) as refused:
        commit_step(
            ExpressionCheckStep(expression="c"),
            approval=TokenApproval(value=token),
            project=mcp_project,
            gate=gate,
            door="mcp",
        )
    assert refused.value.kind == "expression_check"
    assert _lines(mcp_project) == before


def test_every_commit_tool_but_the_two_of_the_record_needs_a_proposal(
    mcp_project: ProjectSession,
) -> None:
    """The refusal sits before the step runs, so a step with empty fields reaches it."""
    writing = [cls for cls in registered_steps() if not cls.view_only]
    gated = {cls.kind for cls in writing if needs_proposal(cls)}
    assert {cls.kind for cls in writing} - gated == {"propose_action", "reject_action"}
    assert {"fit", "commit", "read", "propose_code", "discard_proposal", "close_report"} <= gated
    step = ProposeCode(code="x = 1\n", missing_kind="probe_reader")
    with pytest.raises(ProposalRequiredError):
        commit_step(
            step,
            approval=TokenApproval(value="t"),
            project=mcp_project,
            gate=ApprovalGate(),
            door="mcp",
        )
    assert _lines(mcp_project) == []


def test_the_operation_names_its_proposal(mcp_project: ProjectSession) -> None:
    async def session() -> tuple[int, int]:
        async with Client(
            build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True))
        ) as client:
            agent = _Agent(client)
            await agent.propose(CHECK, {"expression": "unrelated"})
            proposal_id = await agent.propose(CHECK, {"expression": "a*x + b"})
            done = await agent.commit(CHECK, {"expression": "a*x + b"})
            assert done["proposal_id"] == proposal_id
            assert isinstance(done["operation_id"], int)
            return proposal_id, done["operation_id"]

    proposal_id, operation_id = asyncio.run(session())
    lines = _lines(mcp_project)
    assert (proposal_id, operation_id, len(lines)) == (2, 3, 3)
    operation, stored = lines[operation_id - 1], lines[proposal_id - 1]
    record = json.loads(str(stored["parameters_json"]))
    assert operation["origin"] == "agent"
    assert operation["proposal_id"] == stored["operation_id"] == proposal_id
    expected = _digest("expression_check", '{"expression":"a*x + b"}')
    assert operation["plan_hash"] == record["input_digest"] == expected
    assert record == {
        "action": "expression_check",
        "input_digest": expected,
        "parameters_json": '{"expression":"a*x + b"}',
        "predicted_outcome": "the step succeeds",
        "rationale": "the next step of the analysis",
    }
    states = [found.state for found in stored_proposals(mcp_project.operations.entries())]
    assert states == ["open", "accepted"]


def _accepting_calls(source: str) -> dict[str, int]:
    """Count the calls of a module that hand a `proposal_id` to an act, a line or an append.

    Args:
        source (str): The module's text.

    Returns:
        dict[str, int]: The number of such calls by the called name.
    """
    takes = {"_Act", "Operation", "operation_of", "append", "append_files"}
    found: Counter[str] = Counter()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            called = node.func
            name = called.attr if isinstance(called, ast.Attribute) else getattr(called, "id", "")
            if name in takes and any(
                keyword.arg in {"proposal_id", None} for keyword in node.keywords
            ):
                found[name] += 1
    return dict(found)


@pytest.mark.structural
def test_accepting_a_proposal_is_one_act_of_commit_step_and_no_second_path(
    monkeypatch: pytest.MonkeyPatch, mcp_project: ProjectSession
) -> None:
    """Each writing step's commit tool accepts its proposal through `commit_step` alone.

    The mapping is read as in `tests/test_mcp_mapping.py`: the function the adapter registers is
    called and may reach only `approval_from_token` and `commit_step`, or `commit_after_consent`
    at a client that can be asked. No other tool accepts a proposal. Beside the token only a
    person's approval that names the proposal does (``sf project accept-action``), and one place
    in the library builds the accepting act of both.
    """
    steps = {cls.kind: cls for cls in registered_steps() if not cls.view_only}
    tools = generate_tools(registered_steps(), project=None, gate=ApprovalGate(agent_commits=True))
    commits = {tool.name: tool for tool in tools if not tool.read_only}
    assert len(commits) == len(steps)
    # views reach `run_view_step` or `plan_step_writes` only, so none of them accepts
    assert _problems(monkeypatch, registered_steps(), tools) == []
    assert not [name for name in commits if "accept" in name]
    for name, tool in commits.items():
        step_cls = steps[name.partition("_")[2].removesuffix("_commit")]
        assert _called_functions(monkeypatch, tool, step_cls) == [APPROVAL_TARGET, COMMIT_TARGET]
        asked = _called_functions(monkeypatch, tool, step_cls, elicit=True)
        assert asked == [CONSENT_TARGET]
    monkeypatch.undo()

    builders = {
        path.relative_to(SRC).as_posix(): calls
        for path in sorted(SRC.rglob("*.py"))
        if (calls := _accepting_calls(path.read_text(encoding="utf-8")))
    }
    assert builders == {
        # `_accepting`, called by `commit_step`, builds the one accepting act; the rest pass it on
        "project/operations.py": {"_Act": 1, "append": 3, "append_files": 1},
        "project/proposals.py": {"append": 2},
        "project/operation_log.py": {"Operation": 1, "operation_of": 2},
    }
    assert _accepting_calls("log.append(step=s, proposal_id=3)") == {"append": 1}
    assert _accepting_calls("log.append(step=s, **facts)") == {"append": 1}

    step = ExpressionCheckStep(expression="x")
    proposal_id = file_proposal(mcp_project, step)
    human = commit_step(
        step,
        approval=HumanApproval(preview_digest=None),
        project=mcp_project,
        gate=None,
        door="library",
    )
    assert human.proposal_id is None
    assert _state(mcp_project, proposal_id) == "open"
    gate = ApprovalGate(agent_commits=True)
    token = _mcp(step, mcp_project, gate).confirm_token
    assert _state(mcp_project, proposal_id) == "open"  # a dry run with a token accepts nothing
    assert _mcp(step, mcp_project, gate, token).proposal_id == proposal_id
    assert _state(mcp_project, proposal_id) == "accepted"

    unwanted = ExpressionCheckStep(expression="y")
    rejected = file_proposal(mcp_project, unwanted)
    lines, files = _lines(mcp_project), _files(mcp_project)
    _human(RejectAction(proposal_id=rejected), mcp_project)
    assert _lines(mcp_project)[:-1] == lines
    assert (_last(mcp_project)["kind"], _last(mcp_project)["result_ids"]) == ("reject_action", [])
    assert _state(mcp_project, rejected) == "rejected"
    assert _files(mcp_project) == files
    assert mcp_project.runs.entries() == ()
    assert _mcp(unwanted, mcp_project, gate).reason == "no_proposal"


def _mcp(
    step: Step, project: ProjectSession, gate: ApprovalGate, token: str | None = None
) -> CommitOutcome:
    approval = DryRun() if token is None else TokenApproval(value=token)
    return commit_step(step, approval=approval, project=project, gate=gate, door="mcp")


def _state(project: ProjectSession, proposal_id: int) -> str:
    (found,) = [
        stored.state
        for stored in stored_proposals(project.operations.entries())
        if stored.proposal_id == proposal_id
    ]
    return found


def test_reject_records_and_stores_nothing(mcp_project: ProjectSession) -> None:
    """A proposed fit is rejected while its confirm token is already out."""
    root = mcp_project.project.root
    _write_csv(root / "a.csv", 7)

    async def session() -> None:
        async with Client(
            build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True))
        ) as client:
            agent = _Agent(client)
            await agent.act("read_read_commit", READ_A)
            source = _documents(_last(mcp_project), "read", mcp_project)
            fit: Arguments = {"source": source, "model": _json(MODEL)}
            proposal_id = await agent.propose("fit_fit_commit", fit)
            token = str((await agent.call("fit_fit_commit", fit))["confirm_token"])
            before, files = _lines(mcp_project), _files(mcp_project)
            held = dict(mcp_project.workspace.documents)
            done = await agent.commit(REJECT, {"proposal_id": proposal_id})
            assert done["proposal_id"] is None
            after = _lines(mcp_project)
            assert len(after) == len(before) + 1
            assert after[:-1] == before
            assert after[-1]["kind"] == "reject_action"
            assert after[-1]["parameters_json"] == f'{{"proposal_id":{proposal_id}}}'
            assert after[-1]["result_ids"] == []
            with pytest.raises(ToolError, match="no open proposal is stored"):
                await agent.call("fit_fit_commit", fit, token)
            assert (await agent.call("fit_fit_commit", fit))["reason"] == "no_proposal"
            with pytest.raises(ToolError, match=f"no open proposal {proposal_id}"):
                await agent.call(REJECT, {"proposal_id": proposal_id})
            assert _lines(mcp_project) == after
            assert _files(mcp_project) == files
            assert dict(mcp_project.workspace.documents) == held

    asyncio.run(session())
    assert mcp_project.runs.entries() == ()


def _json(model: BaseModel) -> JsonValue:
    return JSON.validate_json(model.model_dump_json())


JSON: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)


def test_a_rejected_commit_of_a_result_stores_no_result(mcp_project: ProjectSession) -> None:
    """The token of a `project_commit` is out when its proposal is rejected; no replay runs."""
    _write_csv(mcp_project.project.root / "a.csv", 7)

    async def session() -> None:
        async with Client(
            build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True))
        ) as client:
            agent = _Agent(client)
            await agent.act("read_read_commit", READ_A)
            source = _documents(_last(mcp_project), "read", mcp_project)
            await agent.act("fit_fit_commit", {"source": source, "model": _json(MODEL)})
            step: Arguments = {"target": _documents(_last(mcp_project), "fit", mcp_project)}
            proposal_id = await agent.propose("project_commit_commit", step)
            token = str((await agent.call("project_commit_commit", step))["confirm_token"])
            files = _files(mcp_project)
            await agent.commit(REJECT, {"proposal_id": proposal_id})
            with pytest.raises(ToolError, match="no open proposal is stored"):
                await agent.call("project_commit_commit", step, token)
            assert _files(mcp_project) == files

    asyncio.run(session())
    assert mcp_project.runs.entries() == ()


READ_A: Final[Arguments] = {"path": "a.csv", "options": _json(OPTIONS)}
READ_B: Final[Arguments] = {**READ_A, "path": "b.csv"}


def _write_csv(path: Path, seed: int) -> None:
    x = np.linspace(7100.0, 7120.0, 201)
    y = 5.0 * np.exp(-0.5 * ((x - 7110.0) / 1.2) ** 2) + 0.3
    y = y + np.random.default_rng(seed).normal(0.0, 0.05, x.size)
    lines = ["energy,intensity", *(f"{a:.3f},{b:.6f}" for a, b in zip(x, y, strict=True))]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _last(project: ProjectSession) -> Arguments:
    return _lines(project)[-1]


def _documents(line: Arguments, kind: str, project: ProjectSession) -> str:
    """Give the content id the last operation made.

    Returns:
        str: The content id.
    """
    assert line["kind"] == kind
    if kind == "read":
        return list(project.workspace.documents)[-1]
    made = line["result_ids"]
    assert isinstance(made, list)
    return str(made[-1])


async def _ten_steps(agent: _Agent, project: ProjectSession) -> None:
    """Ten accepted proposals (2 reads, a mask, a smoothing, 3 fits, 3 commits), one rejected."""
    model = _json(MODEL)
    await agent.act("read_read_commit", READ_A)
    first = _documents(_last(project), "read", project)
    await agent.act("read_read_commit", READ_B)
    second = _documents(_last(project), "read", project)
    mask: Arguments = {
        "source": first,
        "methods": [{"method": "ranges", "ranges": [{"lo": 7100.0, "hi": 7101.0}]}],
        "reason": 'the operator\'s note: "edge glitch" & $HOME `id`',
    }
    await agent.act("prep_mask_commit", mask)
    masked = _documents(_last(project), "mask", project)
    smooth: Arguments = {"source": second, "method": {"method": "moving_average", "window": 5}}
    unwanted = await agent.propose("prep_smooth_commit", {**smooth, "method": WIDE})
    await agent.commit(REJECT, {"proposal_id": unwanted})
    await agent.act("prep_smooth_commit", smooth)
    for source in (first, second, masked):
        await agent.act("fit_fit_commit", {"source": source, "model": model})
        fitted = _documents(_last(project), "fit", project)
        await agent.act("project_commit_commit", {"target": fitted})


WIDE: Final[JsonValue] = {"method": "moving_average", "window": 51}

SHIM: Final = """\
#!{python}
import sys


class NoAgent:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {{"fastmcp", "mcp", "mcp_types"}} or name.startswith(
            "spectrafit.mcp"
        ):
            raise ImportError(f"{{name}} belongs to the MCP door")


sys.meta_path.insert(0, NoAgent())
from spectrafit.cli import main

sys.exit(main())
"""
"""The ``sf`` of the replay: the CLI in a process that cannot import any MCP module."""


def _replayed(
    script: str, project: ProjectSession, scratch: Path, name: str = "copy of the project"
) -> ProjectSession:
    """Run an exported script in fresh processes on a copy that holds the raw files only.

    Returns:
        ProjectSession: The replayed project.
    """
    bin_folder, copy = scratch / "bin", scratch / name
    bin_folder.mkdir()
    shutil.copytree(project.project.root, copy, ignore=shutil.ignore_patterns(".spectrafit"))
    shim = bin_folder / "sf"
    shim.write_text(SHIM.format(python=sys.executable), encoding="utf-8")
    shim.chmod(0o755)
    (scratch / "session.sh").write_text(script, encoding="utf-8")
    kept = {k: v for k, v in os.environ.items() if not k.startswith(("SPECTRAFIT", "MCP"))}
    done = subprocess.run(  # noqa: S603  the script this test exported
        ["/bin/sh", str(scratch / "session.sh"), name],
        check=False,
        capture_output=True,
        text=True,
        cwd=scratch,
        env={**kept, "PATH": f"{bin_folder}{os.pathsep}{os.environ['PATH']}"},
    )
    assert done.returncode == 0, done.stderr
    return open_project(copy, policy=PathPolicy.STRICT)


def test_a_session_replays_by_cli_without_an_agent(
    mcp_project: ProjectSession, tmp_path: Path
) -> None:
    _write_csv(mcp_project.project.root / "a.csv", 7)
    _write_csv(mcp_project.project.root / "b.csv", 8)

    async def session() -> str:
        async with Client(
            build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True))
        ) as client:
            await _ten_steps(_Agent(client), mcp_project)
            exported = await client.call_tool("project_session_export", {"step": {}})
            assert exported.structured_content is not None
            return str(exported.structured_content["text"])

    script = asyncio.run(session())
    accepted = [line for line in _lines(mcp_project) if line["proposal_id"] is not None]
    assert len(accepted) == 10
    assert all(line["origin"] == "agent" for line in accepted)
    assert "propose" not in script.replace(", proposal ", "")
    assert "reject" not in script

    again = _replayed(script, mcp_project, tmp_path)

    lines = _lines(again)
    assert [line["kind"] for line in lines] == [line["kind"] for line in accepted]
    assert [line["plan_hash"] for line in lines] == [line["plan_hash"] for line in accepted]
    assert {line["origin"] for line in lines} == {"human"}
    assert {line["proposal_id"] for line in lines} == {None}
    expected = _run_digests(mcp_project)
    assert len(set(expected)) == len(expected) == 3
    assert all(digest.startswith("sha256:") for digest in expected)
    assert _run_digests(again) == expected


def _run_digests(project: ProjectSession) -> list[str]:
    """Read the result digest of every stored run as text, in ledger order.

    Returns:
        list[str]: The digests.
    """
    path = project.project.root / ".spectrafit" / "runs.jsonl"
    runs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert {run["status"] for run in runs} == {"stored"}
    return [str(run["result_digest"]) for run in runs]


def test_a_human_rejects_an_agents_proposal_at_the_cli(
    mcp_project: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    proposal_id = file_proposal(mcp_project, ExpressionCheckStep(expression="x"))
    root = str(mcp_project.project.root)
    args = ["project", "reject-action", "--proposal-id", str(proposal_id), "--project", root]
    assert run_cli(app, [*args, "--yes"]) == 0
    assert _state(mcp_project, proposal_id) == "rejected"
    assert _lines(mcp_project)[-1]["origin"] == "human"
    assert run_cli(app, [*args, "--yes"]) != 0
    assert f"no open proposal {proposal_id}" in capsys.readouterr().err


def test_a_token_accepts_only_the_proposal_it_was_issued_for(mcp_project: ProjectSession) -> None:
    gate, step = ApprovalGate(agent_commits=True), ExpressionCheckStep(expression="x")
    first = file_proposal(mcp_project, step)
    token = _mcp(step, mcp_project, gate).confirm_token
    _human(RejectAction(proposal_id=first), mcp_project)
    second = file_proposal(mcp_project, step)
    with pytest.raises(ApprovalDeniedError) as refused:
        _mcp(step, mcp_project, gate, token)
    assert refused.value.reason is Reason.PLAN_MISMATCH
    assert [_state(mcp_project, first), _state(mcp_project, second)] == ["rejected", "open"]


def test_an_accepted_proposal_is_used_up(mcp_project: ProjectSession) -> None:
    gate, step = ApprovalGate(agent_commits=True), ExpressionCheckStep(expression="x")
    file_proposal(mcp_project, step)
    tokens = [_mcp(step, mcp_project, gate).confirm_token for _ in range(2)]
    assert _mcp(step, mcp_project, gate, tokens[0]).status == "committed"
    with pytest.raises(ProposalRequiredError):
        _mcp(step, mcp_project, gate, tokens[1])
    assert len(_lines(mcp_project)) == 2


def test_a_proposal_closed_while_the_step_runs_is_refused_under_the_log_lock(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process rejects the proposal after the first check and before the append."""
    gate, step = ApprovalGate(agent_commits=True), ExpressionCheckStep(expression="x")
    proposal_id = file_proposal(mcp_project, step)
    token = _mcp(step, mcp_project, gate).confirm_token
    run = ExpressionCheckStep.run

    def rejected_meanwhile(self: ExpressionCheckStep, *args: object, **kwargs: object) -> object:
        mcp_project.operations.append(origin="human", step=RejectAction(proposal_id=proposal_id))
        return cast("Callable[..., object]", run)(self, *args, **kwargs)

    monkeypatch.setattr(ExpressionCheckStep, "run", rejected_meanwhile)
    with pytest.raises(ProposalRequiredError):
        _mcp(step, mcp_project, gate, token)
    assert [line["kind"] for line in _lines(mcp_project)] == ["propose_action", "reject_action"]


def test_a_commit_rejected_during_its_replay_stores_no_result(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process rejects the `project_commit` while its fresh replay runs."""
    _write_csv(mcp_project.project.root / "a.csv", 7)
    read = sf.read(path=ProjectPath.model_validate("a.csv"), options=OPTIONS, project=mcp_project)
    fitted = sf.fit(source=read.content_ids[0], model=MODEL, project=mcp_project)
    assert fitted.result_id is not None
    step, gate = ProjectCommit(target=fitted.result_id), ApprovalGate(agent_commits=True)
    proposal_id = file_proposal(mcp_project, step)
    token = _mcp(step, mcp_project, gate).confirm_token
    files, replay = _files(mcp_project), commit.replay_fresh

    def rejected_meanwhile(recipe: Recipe, store: ObjectStore) -> ReplayReport | ReplayFailure:
        report = replay(recipe, store)
        _human(RejectAction(proposal_id=proposal_id), mcp_project)
        return report

    monkeypatch.setattr(commit, "replay_fresh", rejected_meanwhile)
    with pytest.raises(ProposalRequiredError):
        _mcp(step, mcp_project, gate, token)
    assert _files(mcp_project) == files
    assert mcp_project.runs.entries() == ()


@pytest.mark.parametrize("kind", ["read", "propose_code", "save_synthetic"])
def test_the_loser_of_two_commits_of_one_proposal_removes_nothing(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """The other server accepts the proposal just before this one takes the log's lock."""
    _write_csv(mcp_project.project.root / "a.csv", 7)
    step = {
        "read": Read(path=ProjectPath.model_validate("a.csv"), options=OPTIONS),
        "propose_code": ProposeCode(code="x = 1\n", missing_kind="probe_reader"),
        "save_synthetic": SaveSynthetic(name="flat", spec=SPEC),
    }[kind]
    file_proposal(mcp_project, step)
    gates = ApprovalGate(agent_commits=True), ApprovalGate(agent_commits=True)
    tokens = [_mcp(step, mcp_project, gate).confirm_token for gate in gates]
    other = open_project(mcp_project.project.root, policy=PathPolicy.STRICT)
    check, winners = operation_log.check_ledger_path, list[CommitOutcome]()

    def other_first(path: Path, name: str) -> None:
        if not winners:
            monkeypatch.setattr(operation_log, "check_ledger_path", check)
            winners.append(_mcp(step, other, gates[1], tokens[1]))
        check(path, name)

    monkeypatch.setattr(operation_log, "check_ledger_path", other_first)
    with pytest.raises(ProposalRequiredError):
        _mcp(step, mcp_project, gates[0], tokens[0])
    assert [line.kind for line in committed(mcp_project)] == [kind]
    kept = _files(mcp_project).keys() - {"a.csv"}
    prefix = {
        "read": ".spectrafit/store/",
        "propose_code": ".spectrafit/proposals/",
        "save_synthetic": "verification/synthetic/",
    }[kind]
    assert any(name.startswith(prefix) for name in kept), kept


SPEC: Final = SyntheticSpec(
    axis=AxisGrid(lo=0.0, hi=1.0, n=5, unit="eV"),
    model=FitModel(components=(ConstantBackground(id="c", c=ParameterSpec(value=2.0)),)),
    noise=GaussianNoise(sigma=0.1),
    seed=7,
    value_unit="a.u.",
)


def test_the_user_is_asked_only_about_a_proposed_step_and_told_which(
    mcp_project: ProjectSession,
) -> None:
    step, asked = ExpressionCheckStep(expression="x"), list[str]()

    async def yes(question: str) -> bool:
        asked.append(question)
        return True

    async def dry() -> CommitOutcome:
        return await commit_after_consent(
            step, ask=yes, project=mcp_project, gate=ApprovalGate(agent_commits=True)
        )

    assert asyncio.run(dry()).reason == "no_proposal"
    assert asked == []
    proposal_id = file_proposal(mcp_project, step)
    granted = asyncio.run(dry())
    assert granted.confirm_token is not None
    assert granted.proposal_id == proposal_id
    assert len(asked) == 1
    assert f"accepts the agent's proposal {proposal_id}." in asked[0]


def test_a_proposal_closed_during_the_question_gives_no_token(
    mcp_project: ProjectSession,
) -> None:
    step, gate = ExpressionCheckStep(expression="x"), ApprovalGate(agent_commits=True)
    proposal_id = file_proposal(mcp_project, step)

    async def yes_but_late(_question: str) -> bool:
        _human(RejectAction(proposal_id=proposal_id), mcp_project)
        return True

    dry = asyncio.run(commit_after_consent(step, ask=yes_but_late, project=mcp_project, gate=gate))
    assert (dry.confirm_token, dry.reason) == (None, "no_proposal")
    assert gate.pending_count == 0


def test_the_token_of_a_proposal_is_spent_before_its_path_is_checked(
    mcp_project: ProjectSession,
) -> None:
    """The redeem comes first, so a refused path never leaves a usable token."""
    _write_csv(mcp_project.project.root / "a.csv", 7)
    gate = ApprovalGate(agent_commits=True)
    step = _propose("read", json.dumps(READ_A))
    token = _mcp(step, mcp_project, gate).confirm_token
    (mcp_project.project.root / "a.csv").unlink()
    (mcp_project.project.root / "a.csv").symlink_to("/etc/hostname")
    with pytest.raises(PathOutsideProjectError):
        _mcp(step, mcp_project, gate, token)
    assert gate.pending_count == 0
    assert _lines(mcp_project) == []


def test_a_previewed_result_of_an_old_log_can_still_be_committed(
    mcp_project: ProjectSession,
) -> None:
    """A line of format 2 names no results, so nothing says the held document is unrecorded."""
    _write_csv(mcp_project.project.root / "a.csv", 7)
    read = sf.read(path=ProjectPath.model_validate("a.csv"), options=OPTIONS, project=mcp_project)
    fitted = sf.fit(source=read.content_ids[0], model=MODEL, project=mcp_project)
    assert fitted.result_id is not None
    old = [{**line, "format": 2, "result_ids": []} for line in _lines(mcp_project)]
    log = mcp_project.project.root / ".spectrafit" / "operations.jsonl"
    log.write_text("".join(json.dumps(line) + "\n" for line in old), encoding="utf-8")
    step, gate = ProjectCommit(target=fitted.result_id), ApprovalGate(agent_commits=True)
    file_proposal(mcp_project, step)
    token = _mcp(step, mcp_project, gate).confirm_token
    assert _mcp(step, mcp_project, gate, token).status == "committed"


@pytest.mark.parametrize("text", ["left\x00right", "x" * (MAX_TEXT_BYTES + 1)])
def test_a_text_no_command_can_carry_is_not_proposed(
    mcp_project: ProjectSession, text: str
) -> None:
    """The CLI must be able to repeat an agent's step, and one argument has a size and no NUL."""
    step = {"source": "sha256:" + "0" * 64, "methods": [{"method": "nonfinite"}], "reason": text}
    with pytest.raises(ActionProposalError, match="reason"):
        _human(_propose("mask", json.dumps(step)), mcp_project)
    _human(_propose("mask", json.dumps({**step, "reason": "x" * MAX_TEXT_BYTES})), mcp_project)
    assert len(_lines(mcp_project)) == 1


def _human(step: Step, project: ProjectSession) -> CommitOutcome:
    return commit_step(
        step,
        approval=HumanApproval(preview_digest=None),
        project=project,
        gate=None,
        door="library",
    )


def _propose(action: str, parameters: str) -> ProposeAction:
    return ProposeAction(
        action=action, parameters_json=parameters, rationale="why", predicted_outcome="what"
    )


def test_a_plan_has_at_most_one_open_proposal(mcp_project: ProjectSession) -> None:
    step = _propose("expression_check", '{"expression": "x"}')
    _human(step, mcp_project)
    with pytest.raises(ActionProposalError, match="proposal 1 of the same step is still open"):
        _human(step.model_copy(update={"rationale": "another reason"}), mcp_project)
    _human(RejectAction(proposal_id=1), mcp_project)
    assert _human(step, mcp_project).operation_id == 3


@pytest.mark.parametrize("proposal_id", [1, 2, 4])
def test_only_the_id_of_an_open_proposal_is_rejected(
    mcp_project: ProjectSession, proposal_id: int
) -> None:
    """Lines: 1 a plain step, 2 a rejected proposal, 3 its rejection; 4 does not exist."""
    _human(ExpressionCheckStep(expression="x"), mcp_project)
    file_proposal(mcp_project, ExpressionCheckStep(expression="y"))
    _human(RejectAction(proposal_id=2), mcp_project)
    with pytest.raises(ActionProposalError, match=f"no open proposal {proposal_id}"):
        _human(RejectAction(proposal_id=proposal_id), mcp_project)
    assert len(_lines(mcp_project)) == 3


@pytest.mark.parametrize(
    ("action", "problem"),
    [
        ("no_such_step", "no step of kind 'no_such_step'"),
        ("recipe_show", "the step recipe_show is not proposed"),
        ("propose_action", "the step propose_action is not proposed"),
        ("reject_action", "the step reject_action is not proposed"),
    ],
)
def test_only_a_writing_step_is_proposed(action: str, problem: str) -> None:
    with pytest.raises(ActionProposalError, match=problem):
        _propose(action, "{}").run()


@pytest.mark.parametrize("parameters", ["[]", "{", '{"expression": 1}', '{"surprise": "x"}'])
def test_parameters_that_are_not_the_steps_are_refused(parameters: str) -> None:
    with pytest.raises(SpecError):
        _propose("expression_check", parameters).run()


@pytest.mark.parametrize(
    ("text", "valid"),
    [("", False), (" \n", False), ("x", True)]
    + [("x" * (MAX_PROPOSAL_TEXT + n), n <= 0) for n in (-1, 0, 1)],
)
@pytest.mark.parametrize("field", ["rationale", "predicted_outcome"])
def test_a_rationale_and_a_prediction_are_never_blank(
    field: str, text: str, *, valid: bool
) -> None:
    texts = {"rationale": "why", "predicted_outcome": "what", field: text}
    body = {"action": "expression_check", "parameters_json": '{"expression": "x"}', **texts}
    if valid:
        assert ProposeAction.model_validate(body)
        return
    with pytest.raises(ValidationError):
        ProposeAction.model_validate(body)


def test_a_proposed_label_and_its_commit_have_one_digest(mcp_project: ProjectSession) -> None:
    """A source named by its label is resolved in the proposal as it is in the commit."""
    _write_csv(mcp_project.project.root / "a.csv", 7)

    async def session() -> None:
        async with Client(
            build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True))
        ) as client:
            agent = _Agent(client)
            await agent.act("read_read_commit", READ_A)
            fit: Arguments = {"source": "intensity", "model": _json(MODEL)}
            await agent.act("fit_fit_commit", fit)

    asyncio.run(session())
    record = json.loads(str(_lines(mcp_project)[2]["parameters_json"]))
    assert "intensity" not in record["parameters_json"]
    assert _lines(mcp_project)[3]["plan_hash"] == record["input_digest"]


def test_a_commit_on_an_unrecorded_preview_is_refused(mcp_project: ProjectSession) -> None:
    """`prep_smooth` keeps its signal in the session; a fit of it would trace to no proposal."""
    _write_csv(mcp_project.project.root / "a.csv", 7)

    async def session() -> None:
        async with Client(
            build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True))
        ) as client:
            agent = _Agent(client)
            await agent.act("read_read_commit", READ_A)
            source = _documents(_last(mcp_project), "read", mcp_project)
            smooth: Arguments = {"source": source, "method": WIDE}
            shown = await agent.call("prep_smooth", smooth)
            fit: Arguments = {"source": shown["content_id"], "model": _json(MODEL)}
            await agent.propose("fit_fit_commit", fit)
            with pytest.raises(ToolError, match="a preview that no operation records"):
                await agent.call("fit_fit_commit", fit)
            await agent.act("prep_smooth_commit", smooth)
            assert (await agent.commit("fit_fit_commit", fit))["status"] == "committed"

    asyncio.run(session())


def test_a_path_outside_the_project_is_refused_at_the_proposal(
    mcp_project: ProjectSession,
) -> None:
    async def session() -> None:
        async with Client(
            build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True))
        ) as client:
            with pytest.raises(ToolError, match="not a portable project-relative path"):
                await _Agent(client).propose("read_read_commit", {**READ_A, "path": "../a.csv"})

    asyncio.run(session())
    assert _lines(mcp_project) == []


def test_the_proposal_of_agent_code_never_holds_the_code(mcp_project: ProjectSession) -> None:
    code = "secret_marker = 1\n"

    async def session() -> None:
        async with Client(
            build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True))
        ) as client:
            step: Arguments = {"code": code, "missing_kind": "probe_reader"}
            await _Agent(client).act("project_propose_code_commit", step)

    asyncio.run(session())
    log = (mcp_project.project.root / ".spectrafit" / "operations.jsonl").read_text("utf-8")
    assert "secret_marker" not in log
    assert hashlib.sha256(code.encode()).hexdigest() in log
    script = session_script(mcp_project.operations.entries())
    assert "# operation 2 (propose_code) is left out: agent code" in script
    assert "sf project propose-code" not in script


type State = Literal["open", "accepted", "rejected"]


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(st.sampled_from(["propose", "accept", "reject"]), st.integers(1, 12))))
def test_the_states_of_a_log_match_a_naive_model(events: list[tuple[str, int]]) -> None:
    """A plain dict of states, kept event by event, is the model."""
    entries: list[Operation] = []
    model: dict[int, State] = {}
    for event, named in events:
        position = len(entries) + 1
        step = ExpressionCheckStep(expression=f"a{position}")
        if event == "propose":
            record = Proposal(
                action=step.kind,
                parameters_json="{}",
                input_digest=plan_hash(step),
                rationale="why",
                predicted_outcome="what",
            )
            entries.append(operation_of(record, operation_id=position, origin="agent"))
            model[position] = "open"
        elif model.get(named) == "open" and event == "accept":
            entries.append(
                operation_of(step, operation_id=position, origin="agent", proposal_id=named)
            )
            model[named] = "accepted"
        elif model.get(named) == "open":
            reject = RejectAction(proposal_id=named)
            entries.append(operation_of(reject, operation_id=position, origin="human"))
            model[named] = "rejected"
    found = {stored.proposal_id: stored.state for stored in stored_proposals(tuple(entries))}
    assert found == model


def test_the_cli_fits_a_signal_an_earlier_command_prepared(
    mcp_project: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each session below is fresh, as each ``sf`` command is: read, smooth, smooth, fit."""
    root = mcp_project.project.root
    _write_csv(root / "a.csv", 7)
    source = sf.read(path=ProjectPath.model_validate("a.csv"), options=OPTIONS, project=mcp_project)
    made = source.content_ids[0]
    for window in (3, 5):
        session = open_project(root, policy=PathPolicy.LOCATE)
        smoothed = sf.smooth(source=made, method=MovingAverage(window=window), project=session)
        made = smoothed.content_id
    args = ["fit", "fit", "--source", made, "--model", MODEL.model_dump_json()]
    assert run_cli(app, [*args, "--project", str(root), "--yes", "--json"]) == 0
    shown = FitResult.model_validate_json(capsys.readouterr().out)
    assert shown.result_id is not None
    held = sf.fit(source=made, model=MODEL, project=session)
    assert shown.result_id == held.result_id


def test_a_chain_longer_than_the_recursion_limit_is_rebuilt(mcp_project: ProjectSession) -> None:
    """400 smoothings, each recorded by its own line; the last input is asked for at once."""
    _write_csv(mcp_project.project.root / "a.csv", 7)
    read = sf.read(path=ProjectPath.model_validate("a.csv"), options=OPTIONS, project=mcp_project)
    made, lines, workspace = read.content_ids[0], list[str](), mcp_project.workspace
    for number in range(400):
        step = Smooth(source=made, method=MovingAverage(window=3))
        workspace, output = workspace.run(step)
        made = content_hash(document_of(output))
        line = operation_of(step, operation_id=number + 2, origin="human", result_ids=(made,))
        lines.append(line.model_dump_json() + "\n")
    with mcp_project.operations.path.open("a", encoding="utf-8") as log:
        log.writelines(lines)
    fresh = open_project(mcp_project.project.root, policy=PathPolicy.LOCATE)
    sf.smooth(source=made, method=MovingAverage(window=3), project=fresh)
    assert made in fresh.workspace.documents


def test_a_log_whose_lines_name_each_other_is_refused_not_followed(
    mcp_project: ProjectSession,
) -> None:
    ids = ["sha256:" + digit * 64 for digit in "ab"]
    for made, source in (ids, ids[::-1]):
        step = Smooth(source=source, method=MovingAverage(window=3))
        mcp_project.operations.append(origin="human", step=step, result_ids=(made,))
    with pytest.raises(LineageError):
        sf.smooth(source=ids[0], method=MovingAverage(window=3), project=mcp_project)


@pytest.mark.parametrize("extra", [-1, 0, 1])
def test_only_a_value_over_the_limit_goes_through_a_file(extra: int) -> None:
    def line(id_length: int) -> Operation:
        background = ConstantBackground(id="b" * id_length, c=ParameterSpec(value=0.0))
        step = ApplyPatch(template=FitModel(components=(background,)), patches=())
        return operation_of(step, operation_id=1, origin="human")

    frame = len(_template(line(1))) - 1
    long = line(INLINE_LIMIT - frame + extra)
    assert len(_template(long)) == INLINE_LIMIT + extra
    script = session_script((long,))
    assert ("--template=@" in script) == (extra > 0)
    assert ("<<'SPECTRAFIT_JSON'" in script) == (extra > 0)
    assert script.count(_template(long)) == 1


def _template(line: Operation) -> str:
    """Cut the JSON text of the template out of a recorded line.

    Returns:
        str: The value as recorded.
    """
    return line.parameters_json.removeprefix('{"patches":[],"template":').removesuffix("}")


def test_a_step_with_long_parameters_replays(mcp_project: ProjectSession, tmp_path: Path) -> None:
    background = ConstantBackground(id="bg", c=ParameterSpec(value=0.0))
    parts = tuple(background.model_copy(update={"id": f"bg{n}"}) for n in range(400))
    step = ApplyPatch(template=FitModel(components=parts), patches=())
    _human(step, mcp_project)
    script = session_script(mcp_project.operations.entries())
    assert "--template=@" in script
    again = _replayed(script, mcp_project, tmp_path)
    (line,), (before,) = _lines(again), _lines(mcp_project)
    assert line["parameters_json"] == before["parameters_json"]
    assert line["result_ids"] == before["result_ids"]


@pytest.mark.parametrize("value", ["x", "x" * (INLINE_LIMIT + 1)])
def test_a_parameter_the_step_does_not_have_never_reaches_the_script(value: str) -> None:
    line = operation_of(ExpressionCheckStep(expression="x"), operation_id=1, origin="human")
    planted = line.model_copy(
        update={"parameters_json": json.dumps({"expression": "x", "reason; touch pwned": [value]})}
    )
    with pytest.raises(LogError, match="line 1"):
        session_script((planted,))


def test_a_text_no_command_can_carry_is_refused_by_the_export(
    mcp_project: ProjectSession,
) -> None:
    """A human's step may hold such a text; the export names the line instead of changing it."""
    step = Mask(source="sha256:" + "0" * 64, methods=(NonFinite(),), reason="left\x00right")
    mcp_project.operations.append(origin="human", step=step)
    with pytest.raises(SessionExportError, match="operation 1 "):
        session_script(mcp_project.operations.entries())


def test_a_folder_named_like_an_option_is_replayed(
    mcp_project: ProjectSession, tmp_path: Path
) -> None:
    _human(ExpressionCheckStep(expression="-x"), mcp_project)
    script = session_script(mcp_project.operations.entries())
    again = _replayed(script, mcp_project, tmp_path, "-replay")
    assert _lines(again)[0]["parameters_json"] == '{"expression":"-x"}'


def test_the_export_needs_a_bound_project() -> None:
    with pytest.raises(ProjectBindingError):
        SessionExport().run()


def _refused(action: str) -> ActionProposalError:
    with pytest.raises(ActionProposalError) as caught:
        _propose(action, "{}").run()
    return caught.value


def test_an_unknown_kind_is_answered_with_the_kinds_that_can_be_proposed() -> None:
    error = _refused("nonesuch")
    listed = error.next_step.removeprefix("name one of these kinds: ").split(", ")
    assert listed == sorted(set(listed))
    assert {"commit", "joint", "fit", "smooth"} <= set(listed)
    assert not {"recipe_show", "propose_action", "reject_action", "watch_tick"} & set(listed)
    for kind in listed:
        # a listed kind is found; only its missing parameters can still refuse it
        try:
            _propose(kind, "{}").run()
        except SpecError:
            continue
    assert len(str(error)) < 2_000


@pytest.mark.parametrize(
    ("word", "kind"),
    [("fit_joint", "joint"), ("project_commit", "commit"), ("fit_joint_commit", "joint")],
)
def test_a_tool_name_is_answered_with_its_kind(word: str, kind: str) -> None:
    error = _refused(word)
    assert error.problem == f"no step of kind '{word}' is installed"
    assert error.next_step == f"'{word}' is a tool name; name its kind, '{kind}'"


def test_the_tool_name_of_a_step_that_is_not_proposed_names_no_kind_to_pass() -> None:
    error = _refused("project_propose_action")
    assert error.next_step.startswith("name one of these kinds: ")
