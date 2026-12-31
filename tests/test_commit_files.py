"""The library runner's commit path: approvals, origin, the `files` effect.

A commit whose recomputed `preview_digest` differs from the approved one is refused with
`PlanChangedError` and writes nothing. This is shown on a planted `files` step, since no `files`
step is registered besides the code store.
"""

import ast
import hashlib
import os
from pathlib import Path
from typing import ClassVar, Final, override

import pytest
from pydantic import BaseModel
from tests.agent_proposals import committed, file_proposal

import spectrafit
from spectrafit.errors import LogError
from spectrafit.project.approval import (
    ApprovalDeniedError,
    ApprovalGate,
    DryRun,
    HumanApproval,
    TokenApproval,
    approval_from_token,
)
from spectrafit.project.operations import (
    CommitOutcome,
    PlanChangedError,
    commit_step,
    declined,
    grant_token,
    plan_step_writes,
)
from spectrafit.project.paths import ProjectPathError
from spectrafit.project.session import ProjectBindingError, ProjectSession
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit
from spectrafit.steps.files import FileContent, FileContents
from spectrafit.steps.paths import ProjectPath

SRC: Final = Path(spectrafit.__file__).resolve().parent


class _Note(Step):
    """Plans one file whose bytes are the bytes of a source file in the project."""

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "planted_note"
    summary: ClassVar[str] = "Copy a note into the verification folder."
    output_model: ClassVar[type[BaseModel]] = FileContents
    effect: ClassVar[Effect] = "files"

    source: ProjectPath
    target: str = "verification/note.txt"

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> FileContents:
        return FileContents(
            files=(FileContent(path=self.target, data=self.source.path.read_bytes()),)
        )


class _Stray(_Note):
    """Takes a folder of its own and plans its file beside it."""

    kind: ClassVar[str] = "planted_stray"

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> FileContents:
        return super().run(fetch, door=door).model_copy(update={"own_folder": "mine"})


class _Echo(BaseModel):
    text: str


class _Operation(Step):
    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "planted_operation"
    summary: ClassVar[str] = "An operation."
    output_model: ClassVar[type[BaseModel]] = _Echo

    text: str = "x"

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Echo:
        return _Echo(text=self.text)


def _note(project: ProjectSession, text: str = "first", **fields: str) -> _Note:
    (project.project.root / "raw").mkdir(exist_ok=True)
    (project.project.root / "raw" / "n.txt").write_text(text)
    return _Note.model_validate({"source": "raw/n.txt", **fields})


def _files_below(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def _mcp(
    step: Step, project: ProjectSession | None, gate: ApprovalGate, token: str | None = None
) -> CommitOutcome:
    if token is None and project is not None:
        file_proposal(project, step)
    return commit_step(
        step, approval=approval_from_token(token), project=project, gate=gate, door="mcp"
    )


def test_the_files_view_plans_and_writes_nothing(mcp_project: ProjectSession) -> None:
    step = _note(mcp_project)
    before = _files_below(mcp_project.project.root)
    planned = plan_step_writes(step, project=mcp_project, door="mcp")
    assert _files_below(mcp_project.project.root) == before
    (only,) = planned.files
    assert (only.path, only.size) == ("verification/note.txt", 5)
    assert only.sha256 == "sha256:" + hashlib.sha256(b"first").hexdigest()
    assert planned.folders == ("verification",)
    assert planned.preview_digest.startswith("sha256:")


def test_a_files_commit_writes_the_planned_bytes_and_one_operation(
    mcp_project: ProjectSession,
) -> None:
    gate = ApprovalGate(agent_commits=True)
    step = _note(mcp_project)
    dry = _mcp(step, mcp_project, gate)
    assert dry.planned is not None
    assert not (mcp_project.project.root / "verification").exists()
    done = _mcp(step, mcp_project, gate, dry.confirm_token)
    assert done.status == "committed"
    assert done.planned == dry.planned
    assert (mcp_project.project.root / "verification" / "note.txt").read_bytes() == b"first"
    (entry,) = committed(mcp_project)
    assert (entry.origin, entry.kind, entry.plan_hash) == ("agent", "planted_note", dry.plan_hash)


@pytest.mark.parametrize("target", ["verification/note.txt", "other/note.txt"])
def test_a_step_with_a_folder_of_its_own_writes_nowhere_else(
    mcp_project: ProjectSession, target: str
) -> None:
    source = _note(mcp_project).source
    with pytest.raises(ProjectPathError, match="not inside one of the folders mine"):
        plan_step_writes(_Stray(source=source, target=target), project=mcp_project, door="mcp")
    inside = _Stray(source=source, target="mine/note.txt")
    planned = plan_step_writes(inside, project=mcp_project, door="mcp")
    assert planned.folders == ("mine",)


def test_a_commit_whose_plan_changed_after_the_dry_run_is_refused_and_writes_nothing(
    mcp_project: ProjectSession,
) -> None:
    gate = ApprovalGate(agent_commits=True)
    step = _note(mcp_project)
    dry = _mcp(step, mcp_project, gate)
    (mcp_project.project.root / "raw" / "n.txt").write_text("changed")
    before = _files_below(mcp_project.project.root)
    with pytest.raises(PlanChangedError) as refused:
        _mcp(step, mcp_project, gate, dry.confirm_token)
    assert refused.value.next_step == "run the dry run again and approve the new plan"
    assert _files_below(mcp_project.project.root) == before
    assert committed(mcp_project) == ()
    assert gate.pending_count == 0  # the token was spent by the attempt


def test_a_human_commit_with_another_digest_is_refused(mcp_project: ProjectSession) -> None:
    step = _note(mcp_project)
    wrong = "sha256:" + "0" * 64
    with pytest.raises(PlanChangedError):
        commit_step(
            step,
            approval=HumanApproval(preview_digest=wrong),
            project=mcp_project,
            gate=None,
            door="cli",
        )
    assert not (mcp_project.project.root / "verification").exists()
    planned = plan_step_writes(step, project=mcp_project, door="cli")
    done = commit_step(
        step,
        approval=HumanApproval(preview_digest=planned.preview_digest),
        project=mcp_project,
        gate=None,
        door="cli",
    )
    assert done.operation_id == 1
    assert committed(mcp_project)[0].origin == "human"


def test_a_cli_files_commit_without_the_preview_digest_is_refused(
    mcp_project: ProjectSession,
) -> None:
    step = _note(mcp_project)
    with pytest.raises(ApprovalDeniedError) as refused:
        commit_step(
            step,
            approval=HumanApproval(preview_digest=None),
            project=mcp_project,
            gate=None,
            door="cli",
        )
    assert refused.value.reason == "preview_missing"
    done = commit_step(
        step,
        approval=HumanApproval(preview_digest=None),
        project=mcp_project,
        gate=None,
        door="notebook",
    )
    assert done.status == "committed"


def test_an_operation_commit_refuses_a_preview_digest(mcp_project: ProjectSession) -> None:
    with pytest.raises(PlanChangedError):
        commit_step(
            _Operation(),
            approval=HumanApproval(preview_digest="sha256:" + "1" * 64),
            project=mcp_project,
            gate=None,
            door="library",
        )
    assert committed(mcp_project) == ()


@pytest.mark.parametrize(
    ("target", "problem"),
    [
        ("notes/a.txt", "is not inside one of the folders"),
        ("verification", "is not inside one of the folders"),
        ("procedures/x.py", "below procedures/"),
        (".spectrafit/store/x", "is not inside one of the folders"),
        ("verification/../x.txt", "segment"),
        ("/abs/x.txt", "must be project-relative"),
    ],
)
def test_a_planned_path_outside_the_output_folders_is_refused(
    mcp_project: ProjectSession, target: str, problem: str
) -> None:
    step = _note(mcp_project, target=target)
    with pytest.raises(ProjectPathError, match=problem):
        plan_step_writes(step, project=mcp_project, door="mcp")


@pytest.mark.parametrize("target", ["procedures/x.py", "procedures/sub/x.py", "PROCEDURES/x.py"])
def test_no_files_step_plans_a_file_below_procedures_at_dry_run_or_commit(
    mcp_project: ProjectSession, target: str
) -> None:
    step = _note(mcp_project, target=target)
    file_proposal(mcp_project, step)
    before = _files_below(mcp_project.project.root)
    with pytest.raises(ProjectPathError):
        _mcp(step, mcp_project, ApprovalGate())
    doors: tuple[Door, ...] = ("notebook", "library")
    for door in doors:
        with pytest.raises(ProjectPathError):
            commit_step(
                step,
                approval=HumanApproval(preview_digest=None),
                project=mcp_project,
                gate=None,
                door=door,
            )
    assert _files_below(mcp_project.project.root) == before
    assert not (mcp_project.project.root / "procedures").exists()
    assert committed(mcp_project) == ()


def test_an_existing_file_is_never_overwritten(mcp_project: ProjectSession) -> None:
    (mcp_project.project.root / "verification").mkdir()
    (mcp_project.project.root / "verification" / "note.txt").write_text("keep")
    with pytest.raises(ProjectPathError, match="already exists"):
        plan_step_writes(_note(mcp_project), project=mcp_project, door="mcp")
    assert (mcp_project.project.root / "verification" / "note.txt").read_text() == "keep"


def test_a_file_that_appears_after_the_dry_run_is_not_overwritten(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = ApprovalGate(agent_commits=True)
    step = _note(mcp_project)
    (mcp_project.project.root / "verification").mkdir()
    dry = _mcp(step, mcp_project, gate)
    real = os.path.lexists

    def late(path: object) -> bool:  # the plan sees no file; the create meets one
        target = mcp_project.project.root / "verification" / "note.txt"
        if Path(str(path)) == target:
            target.write_text("racer")
            return False
        return real(str(path))

    monkeypatch.setattr(os.path, "lexists", late)
    with pytest.raises(ProjectPathError, match="appeared after the dry run"):
        _mcp(step, mcp_project, gate, dry.confirm_token)
    assert (mcp_project.project.root / "verification" / "note.txt").read_text() == "racer"
    assert committed(mcp_project) == ()


def test_a_linked_output_folder_is_refused(mcp_project: ProjectSession, tmp_path: Path) -> None:
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (mcp_project.project.root / "verification").symlink_to(outside)
    with pytest.raises(ProjectPathError, match="symbolic link"):
        plan_step_writes(_note(mcp_project), project=mcp_project, door="mcp")
    assert list(outside.iterdir()) == []


def test_a_failed_operation_append_removes_the_written_files(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = ApprovalGate(agent_commits=True)
    step = _note(mcp_project)
    dry = _mcp(step, mcp_project, gate)

    def broken(*_: object, **__: object) -> object:
        problem = "the log is broken"
        raise LogError(problem, "repair it")

    monkeypatch.setattr(type(mcp_project.operations), "append_files", broken)
    with pytest.raises(LogError):
        _mcp(step, mcp_project, gate, dry.confirm_token)
    assert not (mcp_project.project.root / "verification").exists()


class _CheckedNote(_Note):
    """A note whose post-write check records what it saw and refuses on request."""

    kind: ClassVar[str] = "planted_checked_note"
    seen: ClassVar[list[tuple[tuple[Path, bytes], ...]]] = []

    refuse: bool = False

    @override
    def check_written(self, paths: tuple[Path, ...]) -> None:
        type(self).seen.append(tuple((path, path.read_bytes()) for path in paths))
        if self.refuse:
            problem = "the written file does not verify"
            raise LogError(problem, "fix the file")


def test_a_refused_post_write_check_leaves_no_file_folder_or_operation(
    mcp_project: ProjectSession,
) -> None:
    """A check that refuses after the write undoes it, and no Operation is appended."""
    gate = ApprovalGate(agent_commits=True)
    step = _CheckedNote.model_validate({"source": "raw/n.txt", "refuse": True})
    _note(mcp_project)
    dry = _mcp(step, mcp_project, gate)
    before = _files_below(mcp_project.project.root)
    with pytest.raises(LogError, match="does not verify"):
        _mcp(step, mcp_project, gate, dry.confirm_token)
    assert _files_below(mcp_project.project.root) == before
    assert not (mcp_project.project.root / "verification").exists()
    assert committed(mcp_project) == ()


def test_the_post_write_check_sees_the_written_files_once_and_never_at_dry_run(
    mcp_project: ProjectSession,
) -> None:
    """The check runs in the commit only, on the files as written, before the log."""
    _CheckedNote.seen.clear()
    gate = ApprovalGate(agent_commits=True)
    step = _CheckedNote.model_validate({"source": "raw/n.txt"})
    _note(mcp_project)
    dry = _mcp(step, mcp_project, gate)
    plan_step_writes(step, project=mcp_project, door="mcp")
    assert _CheckedNote.seen == []
    done = _mcp(step, mcp_project, gate, dry.confirm_token)
    assert done.status == "committed"
    written = mcp_project.project.root / "verification" / "note.txt"
    assert _CheckedNote.seen == [((written, b"first"),)]
    (entry,) = committed(mcp_project)
    assert entry.kind == "planted_checked_note"


def test_the_default_post_write_check_accepts_anything(tmp_path: Path) -> None:
    """A step that does not override the check accepts every written file."""
    assert _Operation().check_written((tmp_path / "absent",)) is None


def test_unbound_a_files_step_refuses_its_view_and_its_dry_run() -> None:
    step = _Note.model_validate({"source": "raw/n.txt"})
    with pytest.raises(ProjectBindingError):
        plan_step_writes(step, project=None, door="mcp")
    with pytest.raises(ProjectBindingError):
        _mcp(step, None, ApprovalGate())


def test_unbound_an_operation_dry_run_issues_no_token() -> None:
    gate = ApprovalGate(agent_commits=True)
    dry = _mcp(_Operation(), None, gate)
    assert (dry.status, dry.confirm_token, dry.reason) == ("dry_run", None, "unbound")
    assert gate.pending_count == 0


def test_unbound_a_token_commit_is_refused_before_the_token_is_touched(
    mcp_project: ProjectSession,
) -> None:
    gate = ApprovalGate(agent_commits=True)
    token = _mcp(_Operation(), mcp_project, gate).confirm_token
    with pytest.raises(ProjectBindingError):
        _mcp(_Operation(), None, gate, token)
    assert gate.pending_count == 1
    assert _mcp(_Operation(), mcp_project, gate, token).status == "committed"


def test_unbound_a_human_commit_is_refused() -> None:
    with pytest.raises(ProjectBindingError):
        commit_step(
            _Operation(),
            approval=HumanApproval(preview_digest=None),
            project=None,
            gate=None,
            door="library",
        )


@pytest.mark.parametrize(
    ("approval", "gate", "door"),
    [
        (TokenApproval(value="t"), None, "mcp"),
        (TokenApproval(value="t"), ApprovalGate(), "cli"),
        (HumanApproval(preview_digest=None), None, "mcp"),
    ],
)
def test_an_approval_that_does_not_fit_the_door_is_a_wiring_fault(
    mcp_project: ProjectSession,
    approval: TokenApproval | HumanApproval,
    gate: ApprovalGate | None,
    door: Door,
) -> None:
    with pytest.raises(TypeError):
        commit_step(_Operation(), approval=approval, project=mcp_project, gate=gate, door=door)
    assert committed(mcp_project) == ()


def test_a_dry_run_without_a_gate_issues_no_token(mcp_project: ProjectSession) -> None:
    dry = commit_step(_Operation(), approval=DryRun(), project=mcp_project, gate=None, door="cli")
    assert (dry.confirm_token, dry.reason) == (None, None)


def test_a_deferred_dry_run_gets_its_token_only_by_grant(mcp_project: ProjectSession) -> None:
    gate = ApprovalGate(agent_commits=True)
    step = _note(mcp_project)
    file_proposal(mcp_project, step)
    dry = commit_step(
        step, approval=DryRun(defer_token=True), project=mcp_project, gate=gate, door="mcp"
    )
    assert (dry.confirm_token, dry.reason) == (None, "awaiting_consent")
    assert gate.pending_count == 0
    granted = grant_token(dry, gate=gate, project=mcp_project)
    assert granted.confirm_token is not None
    assert granted.reason is None
    with pytest.raises(ValueError) as again:  # noqa: PT011  # the whole message is compared
        grant_token(granted, gate=gate, project=mcp_project)
    assert str(again.value) == "a token is granted only for a dry run that awaits consent"
    refused = declined(dry)
    assert (refused.confirm_token, refused.reason) == (None, "declined")
    with pytest.raises(ValueError, match="awaits consent"):
        declined(refused)
    with pytest.raises(ValueError, match="awaits consent"):
        grant_token(refused, gate=gate, project=mcp_project)
    done = _mcp(step, mcp_project, gate, granted.confirm_token)
    assert done.status == "committed"


def _names_in(folder: Path) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for path in folder.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        names |= {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
        found[path.name] = names
    return found


@pytest.mark.structural
def test_the_mcp_door_never_names_a_human_approval() -> None:
    offenders = [name for name, names in _names_in(SRC / "mcp").items() if "HumanApproval" in names]
    assert offenders == []


@pytest.mark.structural
def test_the_mcp_generator_never_runs_a_step_itself() -> None:
    tree = ast.parse((SRC / "mcp" / "_generator.py").read_text(encoding="utf-8"))
    calls = [
        node.func
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "run")
            or (isinstance(node.func, ast.Name) and node.func.id == "run_step")
        )
    ]
    assert calls == []
