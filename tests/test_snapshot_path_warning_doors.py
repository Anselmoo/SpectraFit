"""The command line and MCP doors warn about an absolute path in a snapshot's text.

The other half is in `tests/test_snapshot_path_warning.py`: the definition, the places and the
byte identity of the files.
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pytest
from fastmcp import Client
from pydantic import JsonValue, TypeAdapter
from tests.agent_proposals import file_tool_proposal
from tests.test_snapshot_path_warning import PLANTED, _annotate, _project, _signal

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.mcp import build_server
from spectrafit.mcp._bounds import ResultCache, bound
from spectrafit.project.approval import ApprovalGate, DryRun
from spectrafit.project.metadata import Metadata, Note
from spectrafit.project.operations import commit_step, consent_text
from spectrafit.project.session import open_project
from spectrafit.project.snapshots import TakeSnapshot
from spectrafit.steps.files import MAX_PLANNED_PLACES, PathInTextWarning
from spectrafit.steps.paths import PathPolicy

if TYPE_CHECKING:
    from spectrafit.project.session import ProjectSession


_OBJECT: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])


def _noted(folder: Path) -> tuple[Path, "ProjectSession", tuple[str, ...]]:
    """Make a project whose one signal holds a note with the planted path.

    Returns:
        tuple[Path, ProjectSession, tuple[str, ...]]: Its root, a session and the content id.
    """
    metadata = Metadata(notes=(Note(text=f"raw data in {PLANTED} of someone", source="user"),))
    root, ids = _project(folder, _signal(0, metadata))
    return root, open_project(root, policy=PathPolicy.STRICT), ids


def _says_the_place_and_no_text(shown: str) -> None:
    assert "absolute_path_in_text" in shown
    assert "revisions.jsonl" in shown
    for text in ("crystal", "probe-alpha", "someone", "raw data"):
        assert text not in shown


def _frozen(root: Path) -> bytes:
    return (root / "verification" / "snapshots" / "s" / "revisions.jsonl").read_bytes()


@pytest.mark.parametrize("flags", [["--dry-run"], ["--yes"], ["--yes", "--json"]])
def test_the_command_line_takes_the_snapshot_and_shows_the_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flags: list[str]
) -> None:
    root, _, ids = _noted(tmp_path)
    args = [
        "project",
        "snapshot",
        "--project",
        str(root),
        "--name",
        "s",
        "--revisions",
        json.dumps(ids),
    ]
    assert run_cli(app, [*args, *flags]) == codes.OK
    captured = capsys.readouterr()
    _says_the_place_and_no_text(captured.out)
    assert "crystal" not in captured.err
    if "--dry-run" in flags:
        assert not (root / "verification").exists()
    else:
        assert PLANTED.encode() in _frozen(root)


@pytest.mark.anyio
async def test_the_mcp_tools_take_the_snapshot_and_answer_with_the_warning(tmp_path: Path) -> None:
    root, session, ids = _noted(tmp_path)
    step = _OBJECT.validate_json(TakeSnapshot(name="s", revisions=ids).model_dump_json())
    file_tool_proposal(session, "project_snapshot_commit", step)
    gate = ApprovalGate(agent_commits=True)
    async with Client(build_server(project=session, gate=gate)) as client:
        view = await client.call_tool("project_snapshot", {"step": step})
        dry = await client.call_tool("project_snapshot_commit", {"step": step})
        assert dry.structured_content is not None
        again = {"step": step, "confirm_token": dry.structured_content["confirm_token"]}
        done = await client.call_tool("project_snapshot_commit", again)
    assert done.structured_content is not None
    assert done.structured_content["status"] == "committed"
    for answer in (view, dry, done):
        _says_the_place_and_no_text(json.dumps(answer.structured_content))
    assert PLANTED.encode() in _frozen(root)


def test_the_question_before_a_commit_shows_the_warning_and_no_field_name(tmp_path: Path) -> None:
    _, session, ids = _noted(tmp_path)
    step = TakeSnapshot(name="s", revisions=ids)
    dry = commit_step(step, approval=DryRun(), project=session, gate=None, door="cli")
    question = consent_text(dry, TakeSnapshot.summary, blob=None)
    assert "Warning (absolute_path_in_text): 1 field(s)" in question
    _says_the_place_and_no_text(question)
    assert "metadata" not in question


def test_the_question_names_at_most_twenty_lines(tmp_path: Path) -> None:
    signals = tuple(
        _signal(i, Metadata(notes=(Note(text=PLANTED, source="user"),))) for i in range(23)
    )
    root, ids = _project(tmp_path, *signals)
    step = TakeSnapshot(name="s", revisions=ids)
    session = sf.open_project(root)
    dry = commit_step(step, approval=DryRun(), project=session, gate=None, door="cli")
    question = consent_text(dry, TakeSnapshot.summary, blob=None)
    assert "revisions.jsonl line 20 and 3 more)" in question
    assert "line 21" not in question


@pytest.mark.anyio
async def test_a_snapshot_with_many_places_keeps_its_warning_and_its_token(tmp_path: Path) -> None:
    """The places must not push the answer over the inline budget of a tool."""
    notes = tuple(Note(text=f"{PLANTED}{i}", source="user") for i in range(200))
    root, ids = _project(tmp_path, _signal(0, Metadata(notes=notes)))
    session = open_project(root, policy=PathPolicy.STRICT)
    step = _OBJECT.validate_json(TakeSnapshot(name="s", revisions=ids).model_dump_json())
    file_tool_proposal(session, "project_snapshot_commit", step)
    gate = ApprovalGate(agent_commits=True)
    async with Client(build_server(project=session, gate=gate)) as client:
        dry = await client.call_tool("project_snapshot_commit", {"step": step})
    assert dry.structured_content is not None
    assert dry.structured_content["confirm_token"]
    (warning,) = dry.structured_content["planned"]["path_warnings"]
    assert warning["count"] == 200
    assert len(warning["places"]) == MAX_PLANNED_PLACES
    assert warning["message"].endswith("; and 150 more, not listed here")
    (whole,) = sf.snapshot(name="s", revisions=ids, project=session).warnings
    assert isinstance(whole, PathInTextWarning)
    assert len(whole.places) == 200


def test_a_summary_of_a_large_answer_still_lists_the_warning() -> None:
    entry: JsonValue = {"kind": "absolute_path_in_text", "message": "1 place"}
    tree: dict[str, JsonValue] = {
        "planned": {"warnings": [], "path_warnings": [entry]},
        "long": ["x" * 200] * 600,
    }
    summary = bound(tree, [], cache=ResultCache(), uri_prefix="project")
    assert summary is not None
    assert [w.kind for w in summary.warnings] == ["absolute_path_in_text"]


def test_the_warning_is_no_part_of_what_an_approval_binds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, session, ids = _noted(tmp_path)
    step = TakeSnapshot(name="s", revisions=ids)
    warned = commit_step(step, approval=DryRun(), project=session, gate=None, door="cli").planned
    monkeypatch.setattr("spectrafit.project.snapshots._path_warnings", lambda *_: ())
    silent = commit_step(step, approval=DryRun(), project=session, gate=None, door="cli").planned
    assert warned is not None
    assert silent is not None
    assert warned.path_warnings
    assert "path_warnings" not in silent.model_dump(mode="json")
    assert warned.preview_digest == silent.preview_digest


def test_many_places_of_one_line_hide_no_other_line_and_no_file(tmp_path: Path) -> None:
    # 60 on the first line, 1 on the second, and the text and the reason of the annotation
    notes = tuple(Note(text=f"{PLANTED}{i}", source="user") for i in range(60))
    one = Metadata(notes=(Note(text=PLANTED, source="user"),))
    root, ids = _project(tmp_path, _signal(0, Metadata(notes=notes)), _signal(1, one))
    _annotate(root, ids[0], f"see {PLANTED}")
    session = sf.open_project(root)
    step = TakeSnapshot(name="s", revisions=ids)
    dry = commit_step(step, approval=DryRun(), project=session, gate=None, door="cli")
    assert dry.planned is not None
    (warning,) = dry.planned.path_warnings
    assert (warning.count, len(warning.places)) == (63, MAX_PLANNED_PLACES)
    assert "annotations.jsonl line 1" in warning.message
    question = consent_text(dry, TakeSnapshot.summary, blob=None)
    assert (
        "63 field(s) of user-written text hold an absolute path (revisions.jsonl line 1, "
        "revisions.jsonl line 2, annotations.jsonl line 1; not every place is listed)"
    ) in question
