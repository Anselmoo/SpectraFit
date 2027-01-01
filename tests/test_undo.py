"""Every command records the working copy it found, and an undo puts it back.

The working copy is ``datasets/*.toml`` and ``claims/*.toml``. The oracle is the file system read
by `hashlib` and the operation log read as plain JSON, never the library's own reader. No command
of 2.0 writes a working file yet, so `_command` edits the files itself while the step of the
command runs: the state an undo must bring back is then the one before the command started, and a
snapshot taken after the step would fail.
"""

import asyncio
import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import ClassVar, Final, override

import pytest
from fastmcp import Client
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, rule
from pydantic import BaseModel
from tests.test_mcp_binding import _view_inputs
from tests.test_mcp_proposal import _Agent

import spectrafit as sf
from spectrafit.cli import _adapter, app, run_cli
from spectrafit.errors import LogError
from spectrafit.mcp import build_server
from spectrafit.model.expression_check import ExpressionCheckStep
from spectrafit.project import operations, promote, undo, working_copy
from spectrafit.project.agent_actions import RECORD_KINDS, RejectAction
from spectrafit.project.approval import ApprovalGate, DryRun, HumanApproval
from spectrafit.project.operations import CommitOutcome, commit_step, consent_text, run_view_step
from spectrafit.project.promote import _write_promoted, promote_preview
from spectrafit.project.proposals import ProposeCode
from spectrafit.project.session import (
    ProjectBindingError,
    ProjectSession,
    init_project,
    open_project,
)
from spectrafit.project.session_export import session_script
from spectrafit.project.undo import Undo, UndoPlan
from spectrafit.project.working_copy import WorkingCopyError
from spectrafit.steps import Door, FetchDocument, Step, Unit, registered_steps
from spectrafit.steps.paths import PathPolicy

type Files = dict[str, bytes]

AWKWARD: Final[Files] = {
    "datasets/crlf.toml": b"\xef\xbb\xbfname = 'a'\r\n# caf\xc3\xa9 \r\n",
    "datasets/no-newline.toml": b"x = 1",
    "datasets/empty.toml": b"",
    "claims/not-utf-8.toml": b"\xff\x00\xfe = broken",
}
"""Bytes that any text round trip changes: CRLF, a BOM, no last newline, none at all, no UTF-8."""


def _state(root: Path) -> dict[str, str]:
    """Hash the working copy with the standard library alone.

    Returns:
        dict[str, str]: The SHA-256 of each file by its path.
    """
    return {
        f"{folder}/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in ("datasets", "claims")
        for path in sorted((root / folder).glob("*.toml"))
    }


def _set(root: Path, files: Mapping[str, bytes]) -> None:
    """Make the working copy hold exactly these files."""
    for path in _state(root):
        (root / path).unlink()
    for path, data in files.items():
        (root / path).parent.mkdir(exist_ok=True)
        (root / path).write_bytes(data)


def _lines(project: ProjectSession) -> list[dict[str, object]]:
    path = project.project.root / ".spectrafit" / "operations.jsonl"
    return [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []


def _recorded(line: Mapping[str, object]) -> dict[str, str]:
    """Read the working copy of one raw log line, and check the kept size of each file.

    Returns:
        dict[str, str]: The bare SHA-256 of each file by its path.
    """
    files = line["working_copy"]
    assert isinstance(files, list)
    return {file["path"]: file["sha256"].removeprefix("sha256:") for file in files}


def _commit(project: ProjectSession, step: Step) -> CommitOutcome:
    return commit_step(
        step,
        approval=HumanApproval(preview_digest=None),
        project=project,
        gate=None,
        door="library",
    )


def _check(text: str) -> ExpressionCheckStep:
    return ExpressionCheckStep(expression=text)


@pytest.fixture
def editing(monkeypatch: pytest.MonkeyPatch) -> Callable[[Callable[[], None] | None], None]:
    """Edit the working copy while the next step, or the next promote, runs.

    Returns:
        Callable[[Callable[[], None] | None], None]: Sets the edit; None ends it.
    """
    edit: list[Callable[[], None]] = []
    real_run, real_preview = operations.run_step, promote.promote_preview

    def run[O: BaseModel](
        step: Step, output: type[O], fetch: FetchDocument | None, *, door: Door = "library"
    ) -> O:
        made = real_run(step, output, fetch, door=door)
        for change in edit:
            change()
        return made

    def preview(project: ProjectSession, proposal_id: str, stem: str) -> promote.PromotePreview:
        made = real_preview(project, proposal_id, stem)
        for change in edit:
            change()
        return made

    monkeypatch.setattr(operations, "run_step", run)
    monkeypatch.setattr(promote, "promote_preview", preview)

    def use(change: Callable[[], None] | None) -> None:
        edit[:] = [] if change is None else [change]

    return use


def test_an_undo_of_every_mutating_command_restores_the_files_byte_for_byte(
    mcp_project: ProjectSession, editing: Callable[[Callable[[], None] | None], None]
) -> None:
    """Every registered writing step and the promote, each on its own awkward working copy.

    While the command runs, each file is changed or deleted and one is added. Its one line of the
    log records exactly the state before it, and its undo brings exactly that state back. The undo
    is a mutating command too: undoing it brings back what it had found, and one during which a
    file changes records nothing, so no line holds a state from after its start.
    """
    project, root = mcp_project, mcp_project.project.root
    inputs = _view_inputs(project)
    by_kind = {name.partition("_")[2]: step for name, step in inputs.items()}
    writing = {cls.kind: cls for cls in registered_steps() if cls.effect != "view"}
    assert len(writing) >= 20
    assert {"fit", "read", "commit", "save_synthetic", "propose_code", "undo"} <= set(writing)
    code = "kept = 2\n"
    _commit(project, ProposeCode(code=code, missing_kind="probe_reader"))
    shown = promote_preview(project, hashlib.sha256(code.encode()).hexdigest(), "fit_helper")

    def promoted() -> None:
        _write_promoted(project, shown, door="cli")

    commands: dict[str, Callable[[], object]] = {"promote_code": promoted}
    for kind, cls in writing.items():
        if kind != "undo":
            step = cls.model_validate_json(json.dumps(by_kind[kind]))
            commands[kind] = lambda step=step: _commit(project, step)

    for number, (kind, command) in enumerate(commands.items()):
        before = {path: data + b"#%d" % number for path, data in AWKWARD.items()}
        before["datasets/empty.toml"] = b""
        changed = {
            "datasets/crlf.toml": b"changed by %d" % number,
            "datasets/no-newline.toml": before["datasets/no-newline.toml"],
            "claims/added.toml": b"added by %d" % number,
        }
        _set(root, before)
        expected, length = _state(root), len(_lines(project))
        editing(lambda changed=changed: _set(root, changed))
        command()
        editing(None)
        after = _state(root)
        assert after != expected, kind

        lines = _lines(project)
        assert len(lines) == length + 1, kind
        assert lines[-1]["kind"] == kind
        assert _recorded(lines[-1]) == expected, kind

        named = length + 1 if kind in RECORD_KINDS else None
        editing(lambda: _set(root, {"datasets/crlf.toml": b"typed during the undo"}))
        with pytest.raises(WorkingCopyError, match="changed while the undo ran"):
            _commit(project, Undo(operation_id=named))
        editing(None)
        assert len(_lines(project)) == length + 1, kind
        _set(root, changed)
        undone = _commit(project, Undo(operation_id=named))
        assert _state(root) == expected, kind
        lines = _lines(project)
        assert len(lines) == length + 2, kind
        assert _recorded(lines[-1]) == after, kind
        assert json.loads(str(lines[-1]["parameters_json"])) == {"operation_id": length + 1}

        _commit(project, Undo(operation_id=undone.operation_id))
        assert _state(root) == after, kind
    assert set(commands) | {"undo"} == {*writing, "promote_code"}


@pytest.mark.parametrize("door", ["library", "notebook", "cli", "mcp"])
def test_two_undos_after_two_commands_restore_the_state_before_both(
    mcp_project: ProjectSession, door: str
) -> None:
    root = mcp_project.project.root

    def call(step: Step, kind: str, arguments: dict[str, str]) -> None:
        if door == "library":
            _commit(mcp_project, step)
        elif door == "notebook" and arguments:
            sf.expression_check(expression=arguments["expression"], project=mcp_project)
        elif door == "notebook":
            sf.undo(project=mcp_project)
        elif door == "cli":
            unit = "project" if kind == "undo" else "model"
            options = [f"--{name}={value}" for name, value in arguments.items()]
            command = [unit, kind.replace("_", "-"), *options, f"--project={root}", "--yes"]
            assert run_cli(app, command) == 0
        else:
            tool = ("project_" if kind == "undo" else "model_") + kind + "_commit"

            async def act() -> None:
                gate = ApprovalGate(agent_commits=True)
                async with Client(build_server(project=mcp_project, gate=gate)) as client:
                    await _Agent(client).act(tool, dict(arguments))

            asyncio.run(act())

    states = []
    for number in (1, 2):
        texts = {path: data + b"#%d" % number for path, data in AWKWARD.items()}
        _set(root, {**texts, f"claims/{number}.toml": b"c", f"datasets/{number}.toml": b"d"})
        states.append(_state(root))
        call(_check(f"a{number}"), "expression_check", {"expression": f"a{number}"})
    _set(root, {"datasets/last.toml": b"after both"})
    call(Undo(), "undo", {})
    assert _state(root) == states[1]
    call(Undo(), "undo", {})
    assert _state(root) == states[0]
    kinds = [line["kind"] for line in _lines(mcp_project) if line["kind"] != "propose_action"]
    assert kinds == ["expression_check", "expression_check", "undo", "undo"]


class _Never(BaseModel):
    ok: bool


class _Broken(Step):
    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "planted_broken"
    summary: ClassVar[str] = "Fail."
    output_model: ClassVar[type[BaseModel]] = _Never

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Never:
        problem = "planted"
        raise LogError(problem, "nothing")


def test_a_view_a_dry_run_and_a_failed_command_record_nothing(mcp_project: ProjectSession) -> None:
    root = mcp_project.project.root
    _set(root, AWKWARD)
    _commit(mcp_project, _check("a"))
    _set(root, {"datasets/x.toml": b"new"})
    state, length = _state(root), len(_lines(mcp_project))
    kept = sorted((root / ".spectrafit" / "working-copy").iterdir())
    plan = run_view_step(Undo(), UndoPlan, project=mcp_project, door="library")
    dry = commit_step(Undo(), approval=DryRun(), project=mcp_project, gate=None, door="library")
    with pytest.raises(LogError, match="planted"):
        _commit(mcp_project, _Broken())
    assert plan == UndoPlan(
        operation_id=1,
        undone="expression_check",
        written=tuple(sorted(AWKWARD)),
        removed=("datasets/x.toml",),
    )
    assert dry.status == "dry_run"
    asked = consent_text(dry, Undo.summary, blob=Undo.blob)
    assert "overwrites and removes files" in asked
    assert "keeps a copy of datasets/*.toml and claims/*.toml as they are now" in asked
    assert (_state(root), len(_lines(mcp_project))) == (state, length)
    assert sorted((root / ".spectrafit" / "working-copy").iterdir()) == kept


def test_a_project_without_the_two_folders_records_an_empty_working_copy(
    mcp_project: ProjectSession,
) -> None:
    root = mcp_project.project.root
    _commit(mcp_project, _check("a"))
    assert _lines(mcp_project)[0]["working_copy"] == []
    assert not (root / ".spectrafit" / "working-copy").exists()
    _set(root, {"claims/new.toml": b"1"})
    _commit(mcp_project, Undo())
    assert _state(root) == {}


def test_an_undo_leaves_every_other_file_alone(mcp_project: ProjectSession) -> None:
    """Only a ``*.toml`` directly in the two folders counts; an equal file is not rewritten."""
    root = mcp_project.project.root
    _set(root, {"datasets/same.toml": b"same", "datasets/mode.toml": b"old"})
    others = ["spectrafit.toml", "datasets/notes.md", "datasets/sub/deep.toml", "raw/a.toml"]
    _commit(mcp_project, _check("a"))
    for other in others:
        (root / other).parent.mkdir(exist_ok=True)
        (root / other).write_bytes(b"mine")
    (root / "datasets" / "folder.toml").mkdir()
    (root / "datasets" / "mode.toml").write_bytes(b"new")
    (root / "datasets" / "mode.toml").chmod(0o600)
    inode = (root / "datasets" / "same.toml").stat().st_ino
    _commit(mcp_project, Undo())
    assert [(root / other).read_bytes() for other in others] == [b"mine"] * 4
    assert (root / "datasets" / "folder.toml").is_dir()
    assert (root / "datasets" / "same.toml").stat().st_ino == inode
    assert (root / "datasets" / "mode.toml").read_bytes() == b"old"
    assert stat.S_IMODE((root / "datasets" / "mode.toml").stat().st_mode) == 0o600
    assert [path.name for path in root.rglob("*.tmp")] == []


def test_a_deleted_folder_comes_back(mcp_project: ProjectSession) -> None:
    root = mcp_project.project.root
    _set(root, {"datasets/a.toml": b"a"})
    _commit(mcp_project, _check("a"))
    (root / "datasets" / "a.toml").unlink()
    (root / "datasets").rmdir()
    _commit(mcp_project, Undo())
    assert (root / "datasets" / "a.toml").read_bytes() == b"a"


@pytest.mark.parametrize("link", ["file", "dangling", "folder", "fifo"])
def test_a_command_refuses_a_working_file_it_could_not_put_back(
    mcp_project: ProjectSession, tmp_path: Path, link: str
) -> None:
    root, outside = mcp_project.project.root, tmp_path / "outside"
    outside.mkdir()
    (outside / "a.toml").write_bytes(b"not mine")
    if link == "folder":
        (root / "datasets").symlink_to(outside)
    else:
        (root / "datasets").mkdir()
        name = root / "datasets" / "a.toml"
        if link == "fifo":
            os.mkfifo(name)
        else:
            name.symlink_to(outside / ("a.toml" if link == "file" else "gone.toml"))
    with pytest.raises(WorkingCopyError, match="symbolic link"):
        _commit(mcp_project, _check("a"))
    assert _lines(mcp_project) == []
    assert (outside / "a.toml").read_bytes() == b"not mine"


def test_a_linked_data_folder_without_a_toml_file_stops_no_command(
    mcp_project: ProjectSession, tmp_path: Path
) -> None:
    (tmp_path / "scans").mkdir()
    (tmp_path / "scans" / "scan.dat").write_bytes(b"1 2")
    (mcp_project.project.root / "datasets").symlink_to(tmp_path / "scans")
    _commit(mcp_project, _check("a"))
    assert _lines(mcp_project)[0]["working_copy"] == []


@pytest.mark.parametrize("name", [b"a\\b.toml", b"caf\xe9.toml"])
def test_a_file_name_the_log_cannot_hold_is_refused(
    mcp_project: ProjectSession, name: bytes
) -> None:
    folder = mcp_project.project.root / "datasets"
    folder.mkdir()
    (folder / os.fsdecode(name)).write_bytes(b"1")
    with pytest.raises(WorkingCopyError, match="not portable"):
        _commit(mcp_project, _check("a"))


@pytest.mark.parametrize("damage", ["changed", "missing", "linked folder"])
def test_damaged_kept_bytes_stop_an_undo_before_it_changes_a_file(
    mcp_project: ProjectSession, tmp_path: Path, damage: str
) -> None:
    root = mcp_project.project.root
    _set(root, {"claims/a.toml": b"a", "datasets/b.toml": b"b"})
    _commit(mcp_project, _check("a"))
    kept = root / ".spectrafit" / "working-copy"
    blob = kept / f"{hashlib.sha256(b'b').hexdigest()}.toml"
    _set(root, {"claims/a.toml": b"changed"})
    if damage == "changed":
        blob.write_bytes(b"B")
    elif damage == "missing":
        blob.unlink()
    else:
        kept.rename(tmp_path / "elsewhere")
        kept.symlink_to(tmp_path / "elsewhere")
    state = _state(root)
    with pytest.raises(WorkingCopyError, match=r"kept copy of datasets/b\.toml|symbolic link"):
        _commit(mcp_project, Undo())
    assert _state(root) == state
    assert len(_lines(mcp_project)) == 1


def test_a_linked_folder_of_kept_bytes_is_refused_though_there_is_nothing_to_keep(
    mcp_project: ProjectSession, tmp_path: Path
) -> None:
    root = mcp_project.project.root
    _set(root, {"datasets/b.toml": b"b"})
    _commit(mcp_project, _check("a"))
    _set(root, {})
    kept = root / ".spectrafit" / "working-copy"
    kept.rename(tmp_path / "elsewhere")
    kept.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(WorkingCopyError, match="symbolic link"):
        _commit(mcp_project, Undo())
    assert _state(root) == {}


def test_a_command_that_cannot_keep_every_file_keeps_none(mcp_project: ProjectSession) -> None:
    root = mcp_project.project.root
    kept = root / ".spectrafit" / "working-copy"
    blocked = kept / f"{hashlib.sha256(b'b').hexdigest()}.toml"
    blocked.mkdir(parents=True)
    _set(root, {"claims/a.toml": b"a", "datasets/b.toml": b"b"})
    with pytest.raises(WorkingCopyError, match="cannot be kept"):
        _commit(mcp_project, _check("a"))
    assert list(kept.iterdir()) == [blocked]
    assert _lines(mcp_project) == []


def test_a_damaged_kept_file_is_renewed_by_the_next_command(mcp_project: ProjectSession) -> None:
    root = mcp_project.project.root
    _set(root, {"claims/a.toml": b"a"})
    _commit(mcp_project, _check("a"))
    (blob,) = (root / ".spectrafit" / "working-copy").iterdir()
    blob.write_bytes(b"torn")
    _commit(mcp_project, _check("b"))
    assert blob.read_bytes() == b"a"


@pytest.mark.parametrize("failing", ["second write", "log line"])
def test_an_undo_that_fails_puts_the_files_back_it_found(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    root = mcp_project.project.root
    _set(root, {"claims/a.toml": b"a", "datasets/b.toml": b"b"})
    _commit(mcp_project, _check("a"))
    _set(root, {"claims/a.toml": b"A", "datasets/c.toml": b"c"})
    state = _state(root)
    if failing == "log line":

        def no_line(*_: object, **__: object) -> str:
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(operations.Operation, "model_dump_json", no_line)
        expected: type[Exception] = OSError
    else:
        real, calls = working_copy._replace, []

        def second_fails(target: Path, data: bytes) -> None:
            if target.parent.name != "working-copy":
                calls.append(target)
                if len(calls) == 2:
                    raise OSError(28, "No space left on device")
            real(target, data)

        monkeypatch.setattr(working_copy, "_replace", second_fails)
        expected = WorkingCopyError
    with pytest.raises(expected, match="No space left"):
        _commit(mcp_project, Undo())
    assert _state(root) == state
    assert len(_lines(mcp_project)) == 1


def test_a_folder_in_the_way_of_a_file_stops_an_undo_before_it_changes_a_file(
    mcp_project: ProjectSession,
) -> None:
    root = mcp_project.project.root
    _set(root, {"datasets/a.toml": b"a"})
    _commit(mcp_project, _check("a"))
    _set(root, {"datasets/new.toml": b"new"})
    (root / "datasets" / "a.toml").mkdir()
    with pytest.raises(WorkingCopyError, match=r"datasets/a\.toml is a folder"):
        _commit(mcp_project, Undo())
    assert (root / "datasets" / "new.toml").read_bytes() == b"new"
    assert len(_lines(mcp_project)) == 1


@pytest.mark.parametrize("edited", ["written", "removed", "recreated"])
def test_a_file_saved_after_the_last_check_is_kept(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch, edited: str
) -> None:
    """The save comes while the undo keeps the files it found, the longest step before it writes."""
    root = mcp_project.project.root
    _set(root, {"claims/a.toml": b"a", "datasets/b.toml": b"b"})
    _commit(mcp_project, _check("a"))
    _set(root, {"claims/a.toml": b"A", "datasets/c.toml": b"c"})
    names = {"written": "claims/a", "removed": "datasets/c", "recreated": "datasets/b"}
    saved = root / f"{names[edited]}.toml"
    real = undo.keep_working_copy

    def slow(found: working_copy.WorkingCopy) -> None:
        real(found)
        saved.write_bytes(b"typed just now")

    monkeypatch.setattr(undo, "keep_working_copy", slow)
    expected = {"claims/a.toml": b"A", "datasets/c.toml": b"c"}
    expected[f"{names[edited]}.toml"] = b"typed just now"
    with pytest.raises(WorkingCopyError, match="changed while the undo ran"):
        _commit(mcp_project, Undo())
    assert _state(root) == _hashes(expected)
    assert len(_lines(mcp_project)) == 1


def test_an_undo_whose_line_was_written_keeps_its_files_when_the_sync_fails(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The line is readable, so the files must be those it says: log and files never disagree."""
    root = mcp_project.project.root
    _set(root, {"datasets/a.toml": b"a"})
    _commit(mcp_project, _check("a"))
    _set(root, {"datasets/a.toml": b"b"})
    real, log = os.fsync, mcp_project.operations.path.stat().st_ino

    def failing(descriptor: int) -> None:
        if os.fstat(descriptor).st_ino == log:
            raise OSError(5, "Input/output error")
        real(descriptor)

    monkeypatch.setattr(os, "fsync", failing)
    with pytest.raises(OSError, match="Input/output"):
        _commit(mcp_project, Undo())
    assert [line["kind"] for line in _lines(mcp_project)] == ["expression_check", "undo"]
    assert (root / "datasets" / "a.toml").read_bytes() == b"a"


def test_of_two_undos_at_the_same_time_only_one_undoes_the_newest_command(
    mcp_project: ProjectSession, editing: Callable[[Callable[[], None] | None], None]
) -> None:
    """The other undo runs after this one chose its command and before this one is recorded.

    The second command leaves the files as they are, so the bytes alone show no difference.
    """
    root = mcp_project.project.root
    _set(root, {"datasets/a.toml": b"A"})
    _commit(mcp_project, _check("a"))
    _set(root, {"datasets/a.toml": b"B"})
    _commit(mcp_project, _check("b"))

    def other() -> None:
        editing(None)
        _commit(open_project(root, policy=PathPolicy.STRICT), Undo())

    editing(other)
    with pytest.raises(WorkingCopyError, match="another command was recorded"):
        _commit(mcp_project, Undo())
    _commit(mcp_project, Undo())
    assert (root / "datasets" / "a.toml").read_bytes() == b"A"


def test_the_cli_undoes_the_command_it_showed_or_nothing(
    mcp_project: ProjectSession,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Another process commits while the question is open."""
    root = mcp_project.project.root
    _set(root, {"datasets/a.toml": b"A"})
    _commit(mcp_project, _check("a"))

    def meanwhile(*_: object, **__: object) -> None:
        _commit(mcp_project, _check("b"))

    monkeypatch.setattr(_adapter, "_approve", meanwhile)
    code = run_cli(app, ["project", "undo", "--json", f"--project={root}"])
    assert code == 65
    assert "another command was recorded" in capsys.readouterr().err
    assert [line["kind"] for line in _lines(mcp_project)] == ["expression_check"] * 2


def test_a_log_whose_lines_lost_their_position_is_not_undone(mcp_project: ProjectSession) -> None:
    for text in ("a", "b"):
        _commit(mcp_project, _check(text))
    first, second = _lines(mcp_project)
    path = mcp_project.operations.path
    path.write_text(
        "".join(json.dumps({**line, "operation_id": 1}) + "\n" for line in (first, second))
    )
    with pytest.raises(LogError, match="line 2 is numbered 1"):
        _commit(mcp_project, Undo())


def test_the_longest_file_name_comes_back(mcp_project: ProjectSession) -> None:
    root = mcp_project.project.root
    name = f"datasets/{'x' * 250}.toml"
    _set(root, {name: b"a"})
    _commit(mcp_project, _check("a"))
    _set(root, {})
    _commit(mcp_project, Undo())
    assert (root / name).read_bytes() == b"a"


def test_an_edit_made_while_the_undo_runs_is_never_overwritten(
    mcp_project: ProjectSession, editing: Callable[[Callable[[], None] | None], None]
) -> None:
    root = mcp_project.project.root
    _set(root, {"datasets/a.toml": b"a"})
    _commit(mcp_project, _check("a"))
    editing(lambda: _set(root, {"datasets/a.toml": b"typed just now"}))
    with pytest.raises(WorkingCopyError, match="changed while the undo ran"):
        _commit(mcp_project, Undo())
    assert (root / "datasets" / "a.toml").read_bytes() == b"typed just now"
    assert len(_lines(mcp_project)) == 1


def test_there_is_nothing_to_undo_once_every_command_is_undone(
    mcp_project: ProjectSession,
) -> None:
    with pytest.raises(WorkingCopyError, match="no command to undo"):
        _commit(mcp_project, Undo())
    _commit(mcp_project, _check("a"))
    _commit(mcp_project, Undo())
    with pytest.raises(WorkingCopyError, match="no command to undo"):
        _commit(mcp_project, Undo())
    with pytest.raises(WorkingCopyError, match="holds no operation 3"):
        _commit(mcp_project, Undo(operation_id=3))
    assert len(_lines(mcp_project)) == 2


def test_a_command_recorded_before_the_working_copy_was_is_not_undone(
    mcp_project: ProjectSession,
) -> None:
    """The newest command decides: skipping it would bring back an older state unasked."""
    root, path = mcp_project.project.root, mcp_project.operations.path
    _set(root, {"datasets/a.toml": b"a"})
    _commit(mcp_project, _check("a"))
    _commit(mcp_project, _check("b"))
    first, second = path.read_text().splitlines()
    old = json.loads(second)
    del old["working_copy"]
    path.write_text(first + "\n" + json.dumps({**old, "format": 5}) + "\n")
    with pytest.raises(WorkingCopyError, match="operation 2 was recorded without"):
        _commit(mcp_project, Undo())
    _commit(mcp_project, Undo(operation_id=1))


@pytest.mark.parametrize(
    "path",
    [
        "../../.bashrc.toml",
        "datasets/../../a.toml",
        "datasets/sub/a.toml",
        "datasets\\..\\a.toml",
        "/datasets/a.toml",
        "procedures/a.toml",
        "datasets/a.py",
    ],
)
def test_a_log_that_names_a_file_outside_the_working_copy_is_refused(
    mcp_project: ProjectSession, path: str
) -> None:
    """A log can come from someone else, and an undo writes to the paths it names."""
    _set(mcp_project.project.root, {"datasets/a.toml": b"a"})
    _commit(mcp_project, _check("a"))
    line = _lines(mcp_project)[0]
    recorded = line["working_copy"]
    assert isinstance(recorded, list)
    (file,) = recorded
    for files in ([{**file, "path": path}], [file, file]):
        mcp_project.operations.path.write_text(json.dumps({**line, "working_copy": files}) + "\n")
        with pytest.raises(LogError, match="line 1 is not a valid entry"):
            _commit(mcp_project, Undo())


@pytest.mark.parametrize("named", ["2", "7", "null", '"x"'])
def test_an_undo_line_that_names_no_earlier_command_is_refused(
    mcp_project: ProjectSession, named: str
) -> None:
    _commit(mcp_project, _check("a"))
    _commit(mcp_project, Undo())
    first, second = _lines(mcp_project)
    second["parameters_json"] = f'{{"operation_id":{named}}}'
    path = mcp_project.operations.path
    path.write_text("".join(json.dumps(line) + "\n" for line in (first, second)))
    with pytest.raises(LogError, match="line 2 holds no valid undo"):
        _commit(mcp_project, Undo())


def test_an_undo_needs_a_bound_project() -> None:
    with pytest.raises(ProjectBindingError, match="bound project"):
        sf.undo()


def test_the_session_script_leaves_an_undo_out_and_says_so(mcp_project: ProjectSession) -> None:
    _commit(mcp_project, _check("a"))
    _commit(mcp_project, Undo())
    script = session_script(mcp_project.operations.entries())
    assert "# operation 2 (undo) is left out" in script
    assert "sf project undo" not in script


def test_a_rejected_proposal_is_passed_over_by_an_undo(mcp_project: ProjectSession) -> None:
    root = mcp_project.project.root
    _set(root, {"datasets/a.toml": b"a"})
    _commit(mcp_project, _check("a"))
    _set(root, {"datasets/a.toml": b"b"})

    async def propose() -> int:
        async with Client(build_server(project=mcp_project)) as client:
            return await _Agent(client).propose(
                "model_expression_check_commit", {"expression": "c"}
            )

    _commit(mcp_project, RejectAction(proposal_id=asyncio.run(propose())))
    _commit(mcp_project, Undo())
    assert (root / "datasets" / "a.toml").read_bytes() == b"a"


def _hashes(files: Files) -> dict[str, str]:
    return {path: hashlib.sha256(data).hexdigest() for path, data in files.items()}


class UndoMachine(RuleBasedStateMachine):
    """Random edits, commands and undos against a naive model that keeps whole copies.

    The model holds, per line, the files and the list of commands in effect before it.
    """

    def __init__(self) -> None:
        """Start with an empty folder and an empty model."""
        super().__init__()
        self.root = Path(tempfile.mkdtemp())
        self.before: list[tuple[Files, list[int]]] = []
        self.effective: list[int] = []
        self.now: Files = {}

    @initialize()
    def start(self) -> None:
        """Open a fresh project."""
        init_project(self.root)
        self.session = open_project(self.root, policy=PathPolicy.STRICT)

    @rule(
        name=st.sampled_from(("datasets/a.toml", "datasets/b.toml", "claims/a.toml")),
        data=st.none() | st.binary(max_size=4),
    )
    def edit(self, name: str, data: bytes | None) -> None:
        """Write or delete one file by hand."""
        self.now = {path: kept for path, kept in self.now.items() if path != name}
        if data is not None:
            self.now[name] = data
        _set(self.root, self.now)

    def note(self) -> None:
        """Keep what the next line finds."""
        self.before.append((self.now, list(self.effective)))

    @rule()
    def command(self) -> None:
        """Commit a step."""
        self.note()
        self.effective.append(len(self.before))
        _commit(self.session, _check("a"))
        self.compare()

    @rule(index=st.none() | st.integers(0, 30))
    def undo(self, index: int | None) -> None:
        """Undo the newest command in effect, or any recorded line."""
        if not self.before or (index is None and not self.effective):
            return
        line = self.effective[-1] if index is None else index % len(self.before) + 1
        self.note()
        files, effective = self.before[line - 1]
        _commit(self.session, Undo(operation_id=None if index is None else line))
        self.now, self.effective = files, list(effective)
        self.compare()

    def compare(self) -> None:
        """The files on disk are the model's, and each line records what it found."""
        assert _state(self.root) == _hashes(self.now)
        recorded = [_recorded(line) for line in _lines(self.session)]
        assert recorded == [_hashes(files) for files, _ in self.before]

    @override
    def teardown(self) -> None:
        shutil.rmtree(self.root)


TestUndoMachine = UndoMachine.TestCase
TestUndoMachine.settings = settings(max_examples=25, stateful_step_count=12, deadline=None)
