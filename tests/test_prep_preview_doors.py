"""The preview doors give one step: CLI, notebook and MCP choose the same setting.

The CLI has no `--preview`: every writing step has the generated ``--dry-run`` (preview, write
nothing) and ``--yes`` (accept, non-interactive). Per registered prepare kind, each door starts
in its own fresh project on the same raw signals: the CLI previews with ``--dry-run`` (nothing
written), then accepts with ``--yes``; the notebook calls ``sf.<kind>``; the MCP server serves
the view tool, then the commit tool with its confirm token. The step each door made must have one
operation digest (`plan_hash`) and one list of node digests, and the committed step must replay
in a fresh process to the same bytes. The MCP view tool also returns a PNG preview of the step,
and no operation is in the project before the commit.
"""

import base64
import json
import struct
from pathlib import Path

import pytest
from fastmcp import Client
from mcp_types import ImageContent
from pydantic import JsonValue
from tests.agent_proposals import file_proposal
from tests.test_recipe_doors import (
    CASES,
    NOTEBOOK,
    REGISTERED,
    _fill_json,  # the one place that writes an MCP argument from a case
    _fresh_project,  # the same project and raw signals as in that module
    _node_digests_of,  # the same step list and digests as in that module
)

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.mcp import build_server
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.hashing import content_hash, plan_hash
from spectrafit.project.identities import result_digest
from spectrafit.project.recipe import Lineage, lineage_of, step_class
from spectrafit.project.registry import REGISTRY
from spectrafit.project.replay import ReplayReport, replay_fresh
from spectrafit.project.session import PROJECT_ENV, ProjectSession, open_project
from spectrafit.project.tiers import PreparedSignal
from spectrafit.steps import Step
from spectrafit.steps.paths import PathPolicy

pytestmark = pytest.mark.anyio

type Ids = dict[str, str]
type Made = tuple[str, str, tuple[str, ...]]
"""What a door made: the content id, the operation digest and the node digests of its list."""


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


def _step_input(kind: str, ids: Ids) -> dict[str, JsonValue]:
    """Give the step input of a kind with the ``@name`` ids replaced by content ids.

    Args:
        kind (str): The prepare kind.
        ids (Ids): The raw signals by name.

    Returns:
        dict[str, JsonValue]: The step input, as the MCP tool takes it.
    """
    filled = _fill_json(CASES[kind].mcp, ids)
    assert isinstance(filled, dict)
    return filled


def _step_of(kind: str, ids: Ids) -> Step:
    """Build the step of a kind from its case, as the TOML reader does.

    Args:
        kind (str): The prepare kind.
        ids (Ids): The raw signals by name.

    Returns:
        Step: The validated step.
    """
    return step_class(kind).model_validate(_step_input(kind, ids))


def _cli_arguments(kind: str, mcp: dict[str, JsonValue], root: Path) -> list[str]:
    """Write a case as the options of ``sf prepare <kind>``: text bare, anything else as JSON.

    Args:
        kind (str): The prepare kind.
        mcp (dict[str, JsonValue]): The case's step input with its ids filled in.
        root (Path): The project folder.

    Returns:
        list[str]: The arguments after ``sf``, without ``--dry-run`` or ``--yes``.
    """
    options = [
        part
        for key, value in mcp.items()
        for part in (
            f"--{key.replace('_', '-')}",
            value if isinstance(value, str) else json.dumps(value),
        )
    ]
    return ["prepare", kind.replace("_", "-"), *options, "--project", str(root)]


def _cli(base: Path, kind: str, capsys: pytest.CaptureFixture[str]) -> tuple[Path, Ids, str]:
    """Run a kind through the CLI: ``--dry-run`` writes nothing, ``--yes`` accepts.

    Args:
        base (Path): The test's folder.
        kind (str): The prepare kind.
        capsys (pytest.CaptureFixture[str]): Reads the porcelain output.

    Returns:
        tuple[Path, Ids, str]: The project folder, the raw signals and the id the step made.
    """
    session, ids = _fresh_project(base, "cli")
    root = session.project.root
    arguments = _cli_arguments(kind, _step_input(kind, ids), root)
    assert run_cli(app, [*arguments, "--dry-run", "--json"]) == codes.OK
    previewed = str(json.loads(capsys.readouterr().out)["content_id"])
    assert open_project(root, policy=PathPolicy.STRICT).operations.entries() == ()
    assert run_cli(app, [*arguments, "--yes", "--json"]) == codes.OK
    committed = str(json.loads(capsys.readouterr().out)["content_id"])
    assert committed == previewed
    return root, ids, committed


async def _mcp(base: Path, kind: str) -> tuple[ProjectSession, Ids, str]:
    """Run a kind through the MCP tools: the view, the dry run with its token, the commit.

    Args:
        base (Path): The test's folder.
        kind (str): The prepare kind.

    Returns:
        tuple[ProjectSession, Ids, str]: The session, the raw signals and the id the step made.
    """
    session, ids = _fresh_project(base, "mcp")
    arguments = {"step": _step_input(kind, ids)}
    async with Client(
        build_server(project=session, gate=ApprovalGate(agent_commits=True))
    ) as client:
        view = await client.call_tool(f"prep_{kind}", arguments)
        assert view.structured_content is not None
        assert session.operations.entries() == ()
        file_proposal(session, _step_of(kind, ids))
        dry = await client.call_tool(f"prep_{kind}_commit", arguments)
        assert dry.structured_content is not None
        token = dry.structured_content["confirm_token"]
        await client.call_tool(f"prep_{kind}_commit", {**arguments, "confirm_token": token})
    assert dry.structured_content["plan_hash"] == plan_hash(_step_of(kind, ids))
    return session, ids, str(view.structured_content["content_id"])


def _after(root: Path, ids: Ids, content_id: str) -> Made:
    """Commit the made result in a new session and read what its lineage says.

    The new session has none of the old one's documents: the commit rebuilds the result from
    the recorded step, replays it in a fresh process and stores it only if the bytes match.

    Args:
        root (Path): The project folder.
        ids (Ids): The raw signals by name.
        content_id (str): The id the step made, as its preview said.

    Returns:
        Made: The stored result's id, its operation digest and its node digests.
    """
    session = open_project(root, policy=PathPolicy.STRICT)
    sf.commit(target=content_id, project=session)
    (run,) = session.runs.entries()
    assert run.status == "stored"
    stored = session.store.get(PreparedSignal, content_id, REGISTRY).document
    assert content_hash(stored) == content_id
    return content_id, stored.operation.digest, _node_digests_of(session, ids, stored)


@pytest.mark.parametrize("kind", REGISTERED)
async def test_every_door_yields_the_same_step(
    kind: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli_root, cli_ids, cli_id = _cli(tmp_path, kind, capsys)
    notebook, notebook_ids = _fresh_project(tmp_path, "notebook")
    NOTEBOOK[kind](notebook_ids, notebook)
    (notebook_id,) = (
        entry.result_ids[-1] for entry in notebook.operations.entries() if entry.kind == kind
    )
    mcp, mcp_ids, mcp_id = await _mcp(tmp_path, kind)
    made = {
        "cli": _after(cli_root, cli_ids, cli_id),
        "notebook": _after(notebook.project.root, notebook_ids, notebook_id),
        "mcp": _after(mcp.project.root, mcp_ids, mcp_id),
    }
    assert len({made[door][0] for door in made}) == 1, made
    assert len({made[door][1] for door in made}) == 1, made
    assert len({made[door][2] for door in made}) == 1, made
    assert len(made["cli"][2]) >= 1


@pytest.mark.parametrize("kind", REGISTERED)
def test_a_committed_step_replays_in_a_fresh_process_bit_for_bit(kind: str, tmp_path: Path) -> None:
    session, ids = _fresh_project(tmp_path, "replay")
    prepared = NOTEBOOK[kind](ids, session)
    lineage = lineage_of(prepared, session.workspace)
    assert isinstance(lineage, Lineage)
    report = replay_fresh(lineage.recipe, session.store)
    assert isinstance(report, ReplayReport)
    assert report.step_outputs[-1] == content_hash(prepared)
    assert report.result_digest == result_digest(prepared)
    sf.commit(target=content_hash(prepared), project=session)
    stored = session.store.get(PreparedSignal, content_hash(prepared), REGISTRY).document
    assert stored.values.tobytes() == prepared.values.tobytes()
    assert stored.axis.tobytes() == prepared.axis.tobytes()


@pytest.mark.parametrize("kind", REGISTERED)
async def test_the_mcp_preview_is_a_png_and_adds_no_operation_before_the_commit(
    kind: str, tmp_path: Path
) -> None:
    session, ids = _fresh_project(tmp_path, "preview")
    arguments = {"step": _step_input(kind, ids)}
    async with Client(
        build_server(project=session, gate=ApprovalGate(agent_commits=True))
    ) as client:
        view = await client.call_tool(f"prep_{kind}", arguments)
        (image,) = (block for block in view.content if isinstance(block, ImageContent))
        png = base64.b64decode(image.data)
        assert image.mime_type == "image/png"
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        width, height = struct.unpack(">II", png[16:24])
        assert width > 0
        assert height > 0
        assert session.operations.entries() == ()
        file_proposal(session, _step_of(kind, ids))
        dry = await client.call_tool(f"prep_{kind}_commit", arguments)
        assert dry.structured_content is not None
        assert [e.kind for e in session.operations.entries() if e.kind == kind] == []
        token = dry.structured_content["confirm_token"]
        await client.call_tool(f"prep_{kind}_commit", {**arguments, "confirm_token": token})
    assert [e.kind for e in session.operations.entries() if e.kind == kind] == [kind]
