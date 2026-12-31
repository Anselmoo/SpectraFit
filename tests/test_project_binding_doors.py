"""The CLI and the notebook bind a project and run steps on its stored signals.

Every test goes through a real door: the `sf` application through `run_cli` (the exit codes of
the one table) and the `spectrafit` facade. The project is a temporary folder made by the door's
own init; the stored signals are put into its object store with the project API, as a reader
would. A prepare step is an `operation`: bound, it runs and appends one Operation of origin
``human`` after a yes (``--yes`` off a terminal); ``--dry-run`` runs it and writes nothing; a
missing or uninitialised project is a setup error (78).
"""

import hashlib
import io
import shlex
from pathlib import Path
from typing import ClassVar, override

import numpy as np
import pytest
from pydantic import BaseModel
from tests.prep_signals import raw

import spectrafit as sf
from spectrafit import _facade
from spectrafit.cli import _adapter, app, run_cli
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli._adapter import build_cli
from spectrafit.cli._commands import command_entry
from spectrafit.fitting.seed import SeedProposal
from spectrafit.prep.base import NoDocumentSourceError, ReportedPreview
from spectrafit.prep.smooth import GaussianKernel, SmoothReport
from spectrafit.project import RawSignal
from spectrafit.project.paths import ProjectRoot
from spectrafit.project.session import (
    PROJECT_ENV,
    ProjectBindingError,
    ProjectSession,
    init_project,
    open_project,
)
from spectrafit.steps import _REGISTRY, Door, Effect, FetchDocument, Step, Unit
from spectrafit.steps.files import FileContent, FileContents
from spectrafit.steps.paths import PathPolicy
from tools.gen_doors import GenerationError, render_facade

SMOOTH = '{"method": "gaussian", "sigma_points": 1.5}'
KERNEL = GaussianKernel(sigma_points=1.5)


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    folder = tmp_path / "project"
    folder.mkdir()
    return folder


def _signal() -> RawSignal:
    axis = np.arange(100.0)
    values = 5.0 + 80.0 * np.exp(-0.5 * ((axis - 30.0) / 3.0) ** 2)
    values += 50.0 * np.exp(-0.5 * ((axis - 70.0) / 3.0) ** 2)
    return raw(axis, values, np.ones(100))


def _stored(root: Path) -> str:
    """Init the project and put one raw signal into its store with the project API.

    Args:
        root (Path): The project folder.

    Returns:
        str: The content id of the stored signal.
    """
    init_project(root)
    return open_project(root, policy=PathPolicy.LOCATE).store.put(_signal())


def _snapshot(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "folder"
        )
        for path in sorted(root.rglob("*"))
    }


def _operations(root: Path) -> list[tuple[str, str]]:
    log = open_project(root, policy=PathPolicy.LOCATE).operations
    return [(entry.kind, entry.origin) for entry in log.entries()]


def _cli(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = run_cli(app, list(args))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _smooth(source: str, *extra: str) -> list[str]:
    return ["prepare", "smooth", "--source", source, "--method", SMOOTH, *extra]


def test_sf_project_init_makes_a_project_the_cli_can_bind(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _cli(capsys, "project", "init", str(root))
    assert (code, err) == (codes.OK, "")
    assert (root / ".spectrafit" / "store").is_dir()
    done, where, following = out.splitlines()
    assert done == f"initialised the project {root.resolve()}"
    assert "the hidden folder .spectrafit" in where
    assert "copy that folder along" in where
    assert following.startswith("next: sf read read ")
    code, out, _ = _cli(capsys, "project", "show", "--project", str(root))
    assert code == codes.OK
    assert out == f"project {root.resolve()} (from --project)\n"


def test_the_command_project_init_names_reads_a_file_and_init_makes_no_other_folder(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = _cli(capsys, "project", "init", str(root))
    assert code == codes.OK
    assert [path.name for path in root.iterdir()] == [".spectrafit"]
    (root / "scan 1.csv").write_text("energy,counts\n700,10\n701,14\n702,11\n", encoding="utf-8")
    typed = out.splitlines()[-1].removeprefix("next: ").replace("<file>", "'scan 1.csv'")
    code, out, err = _cli(capsys, *shlex.split(typed)[1:], "--yes")
    assert (code, err) == (codes.OK, "")
    assert "next: sf fit fit --source counts" in out


def test_sf_project_show_names_the_variable_or_no_binding(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _cli(capsys, "project", "show") == (codes.OK, "no project is bound\n", "")
    init_project(root)
    monkeypatch.setenv(PROJECT_ENV, str(root))
    code, out, _ = _cli(capsys, "project", "show")
    assert (code, out) == (codes.OK, f"project {root.resolve()} (from {PROJECT_ENV})\n")


def test_a_prepare_step_on_a_stored_signal_commits_from_the_cli_with_yes(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _stored(root)
    code, out, err = _cli(capsys, *_smooth(source, "--project", str(root), "--yes", "--json"))
    assert (code, err) == (codes.OK, "")
    preview = ReportedPreview[SmoothReport].model_validate_json(out)
    assert preview.signal.operation.name == "smooth"
    assert _operations(root) == [("smooth", "human")]


def test_the_porcelain_line_names_the_committed_operation(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _stored(root)
    code, out, _ = _cli(capsys, *_smooth(source, "--project", str(root), "--yes"))
    assert code == codes.OK
    assert out == (
        "prepare smooth: committed (ReportedPreview[SmoothReport]) as operation 1; "
        "add --json for the output\n"
        "width (FWHM) of the equivalent Gaussian: 3.532 points, 3.532 eV\n"
        "smoothed: 1 run of points; shorter than the kernel: 0\n"
    )


def test_the_cli_binds_from_the_variable(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _stored(root)
    monkeypatch.setenv(PROJECT_ENV, str(root))
    code, _, err = _cli(capsys, *_smooth(source, "--yes"))
    assert (code, err) == (codes.OK, "")
    assert _operations(root) == [("smooth", "human")]


def test_dry_run_runs_the_step_and_writes_nothing(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _stored(root)
    before = _snapshot(root)
    code, out, err = _cli(capsys, *_smooth(source, "--project", str(root), "--dry-run", "--json"))
    assert (code, err) == (codes.OK, "")
    assert ReportedPreview[SmoothReport].model_validate_json(out).signal.operation.name == "smooth"
    assert _snapshot(root) == before


def test_without_yes_off_a_terminal_the_commit_is_refused_and_nothing_is_written(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _stored(root)
    before = _snapshot(root)
    code, out, err = _cli(capsys, *_smooth(source, "--project", str(root)))
    assert code == codes.NOT_PERMITTED
    assert out == ""
    assert "--yes" in err
    assert _snapshot(root) == before


@pytest.mark.parametrize(("answer", "expected"), [("y\n", 1), ("n\n", 0), ("\n", 0)])
def test_on_a_terminal_the_commit_asks_first(
    root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
    expected: int,
) -> None:
    source = _stored(root)
    monkeypatch.setattr(_adapter, "_on_terminal", lambda: True)
    monkeypatch.setattr("sys.stdin", io.StringIO(answer))
    code, _, err = _cli(capsys, *_smooth(source, "--project", str(root)))
    assert code == (codes.OK if expected else codes.ABORTED)
    assert "Approve the commit of smooth" in err
    assert len(_operations(root)) == expected


def test_a_view_step_reads_the_bound_store_from_the_cli(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _stored(root)
    args = ["fit", "seed-peaks", "--source", source, "--project", str(root), "--json"]
    code, out, err = _cli(capsys, *args)
    assert (code, err) == (codes.OK, "")
    assert len(SeedProposal.model_validate_json(out).peaks.peaks) == 2
    assert _operations(root) == []


def test_a_folder_that_is_no_project_is_a_setup_error(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _cli(capsys, *_smooth("sha256:" + "ab" * 32, "--project", str(root)))
    assert (code, out) == (codes.SETUP, "")
    assert "sf project init" in err
    assert not (root / ".spectrafit").exists()


@pytest.mark.parametrize("value", ["", "missing"], ids=["empty", "missing"])
def test_an_empty_or_missing_project_folder_is_a_setup_error(
    root: Path, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    given = value if value == "" else str(root / value)
    code, out, _ = _cli(capsys, *_smooth("sha256:" + "ab" * 32, "--project", given))
    assert (code, out) == (codes.SETUP, "")


def test_unbound_a_stored_signal_cannot_be_read(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _stored(root)
    code, out, err = _cli(capsys, *_smooth(source))
    assert (code, out) == (codes.SETUP, "")
    assert "no project is open" in err


def test_unbound_a_commit_with_yes_is_a_setup_error(capsys: pytest.CaptureFixture[str]) -> None:
    args = ["model", "expression-check", "--expression", "a + b"]
    assert _cli(capsys, *args)[0] == codes.OK
    code, out, err = _cli(capsys, *args, "--yes")
    assert (code, out) == (codes.SETUP, "")
    assert "no project is bound" in err


def test_sf_init_project_and_open_project_bind_the_notebook(root: Path) -> None:
    made = sf.init_project(root)
    assert made == ProjectRoot(root=root.resolve())
    session = sf.open_project(root)
    assert isinstance(session, ProjectSession)
    assert session.policy is PathPolicy.LOCATE


def test_a_prepare_step_on_a_stored_signal_commits_from_the_notebook(root: Path) -> None:
    source = _stored(root)
    session = sf.open_project(root)
    preview = sf.smooth(source=source, method=KERNEL, project=session)
    assert preview.signal.operation.name == "smooth"
    assert _operations(root) == [("smooth", "human")]


def test_a_view_step_reads_the_bound_store_from_the_notebook(root: Path) -> None:
    source = _stored(root)
    proposal = sf.seed_peaks(source=source, project=sf.open_project(root))
    assert len(proposal.peaks.peaks) == 2
    assert _operations(root) == []


def test_unbound_the_notebook_reads_no_stored_signal(root: Path) -> None:
    source = _stored(root)
    with pytest.raises(NoDocumentSourceError):
        sf.smooth(source=source, method=KERNEL)
    assert _operations(root) == []


def test_the_notebook_refuses_a_folder_that_is_no_project(root: Path) -> None:
    with pytest.raises(ProjectBindingError, match="sf project init"):
        sf.open_project(root)


class _Echo(BaseModel):
    text: str
    door: Door


class _Note(Step):
    """A planted `files` step: plans one file under ``verification/``."""

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "planted_binding_note"
    summary: ClassVar[str] = "Plan one note."
    output_model: ClassVar[type[BaseModel]] = FileContents
    effect: ClassVar[Effect] = "files"

    text: str = "note"

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> FileContents:
        data = self.text.encode()
        return FileContents(files=(FileContent(path="verification/note.txt", data=data),))


class _View(Step):
    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "planted_binding_view"
    summary: ClassVar[str] = "Echo."
    output_model: ClassVar[type[BaseModel]] = _Echo
    effect: ClassVar[Effect] = "view"

    text: str = "x"

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Echo:
        return _Echo(text=self.text, door=door)


def _planted(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = run_cli(build_cli([_Note, _View]), ["project", *args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_a_files_step_writes_its_planned_file_from_the_cli(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    init_project(root)
    before = _snapshot(root)
    code, out, _ = _planted(capsys, "planted-binding-note", "--project", str(root), "--dry-run")
    assert code == codes.OK
    assert out == (
        "project planted-binding-note: dry run (CommitOutcome), nothing was stored; "
        "add --json for the output\n"
        "files it would write\n"
        "  verification/note.txt (4 bytes)\n"
    )
    assert _snapshot(root) == before
    code, _, err = _planted(capsys, "planted-binding-note", "--project", str(root), "--yes")
    assert (code, err) == (codes.OK, "")
    assert (root / "verification" / "note.txt").read_text() == "note"
    assert _operations(root) == [("planted_binding_note", "human")]


def test_a_files_step_needs_a_project_already_at_its_dry_run(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, _, err = _planted(capsys, "planted-binding-note", "--dry-run")
    assert code == codes.SETUP
    assert "no project is bound" in err


def test_a_view_command_takes_no_commit_flags(capsys: pytest.CaptureFixture[str]) -> None:
    assert _planted(capsys, "planted-binding-view", "--json")[:2] == (
        codes.OK,
        '{"text":"x","door":"cli"}\n',
    )
    code, _, _ = _planted(capsys, "planted-binding-view", "--yes")
    assert code == codes.USAGE


def test_a_files_step_writes_its_planned_file_from_the_notebook(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(_REGISTRY, _Note.kind, _Note)
    init_project(root)
    contents = sf.planted_binding_note(text="hi", project=sf.open_project(root))
    assert isinstance(contents, FileContents)
    assert contents.files[0].data == b"hi"
    assert (root / "verification" / "note.txt").read_text() == "hi"
    with pytest.raises(ProjectBindingError):
        sf.planted_binding_note(text="hi")


def test_a_run_time_view_takes_the_project_keyword(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(_REGISTRY, _View.kind, _View)
    init_project(root)
    seen = sf.planted_binding_view(project=sf.open_project(root))
    assert seen == _Echo(text="x", door="notebook")


@pytest.mark.parametrize("field", ["project", "dry_run", "yes"])
def test_a_step_field_cannot_take_a_door_collaborator_flag(field: str) -> None:
    planted = type(
        "_Clash",
        (_View,),
        {"__annotations__": {field: str}, field: "x", "kind": f"clash_{field}"},
    )
    with pytest.raises(ValueError, match="door option"):
        command_entry(planted)


def test_the_facade_refuses_a_step_field_named_project() -> None:
    planted = type(
        "_Clash",
        (_View,),
        {"__annotations__": {"project": str}, "project": "x", "kind": "clash_facade"},
    )
    with pytest.raises(GenerationError, match="project"):
        render_facade([planted])


def test_the_facade_lists_the_two_lifecycle_functions() -> None:
    assert {"open_project", "init_project"} <= set(sf.__all__)
    assert {"open_project", "init_project"} <= set(_facade.__all__)
    assert sf.open_project is _facade.open_project


class _Keyboard(io.StringIO):
    """Standard input that says it is a terminal."""

    @override
    def isatty(self) -> bool:
        return True


def test_a_terminal_on_standard_input_is_asked_even_with_output_to_a_file(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _stored(root)
    monkeypatch.setattr("sys.stdin", _Keyboard("yes\n"))
    code, out, err = _cli(capsys, *_smooth(source, "--project", str(root), "--json"))
    assert code == codes.OK
    assert "Approve the commit of smooth" in err
    assert ReportedPreview[SmoothReport].model_validate_json(out).signal.operation.name == "smooth"
    assert _operations(root) == [("smooth", "human")]
