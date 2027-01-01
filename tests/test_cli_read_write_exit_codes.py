"""The `sf` exit codes tell a read failure from a write failure.

`LogError`, `ReplayArtefactError` and `ReportError` keep 65 for bad or damaged content they
read. Their write-side subclasses `LogWriteError`, `ReplayArtefactWriteError` and
`ReportWriteError` exit 74, an I/O error of the store or of an output. The log pair runs through
the real `sf` application on a project folder. No registered step writes a report bundle or a
replay artefact, so a planted step calls the real writer or reader of each.
"""

from pathlib import Path
from typing import ClassVar, override

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict
from tests.prep_signals import raw
from tests.replay_chain import build_chain, read_entry
from tests.report_fit import UNITS, gaussian_fit

from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, build_cli, run_cli
from spectrafit.errors import LogError, LogWriteError
from spectrafit.project import session
from spectrafit.project.replay_artefact import (
    ReplayArtefactError,
    ReplayArtefactWriteError,
    export_replay_artefact,
    load_step_list,
)
from spectrafit.project.session import (
    OPERATIONS_FILE,
    PROJECT_ENV,
    init_project,
    open_project,
)
from spectrafit.report.build import build_report
from spectrafit.report.bundle import verify_bundle, write_bundle
from spectrafit.report.model import ReportError, ReportWriteError
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit
from spectrafit.steps.paths import PathPolicy

SMOOTH = '{"method": "gaussian", "sigma_points": 1.5}'


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def stored(tmp_path: Path) -> tuple[Path, str]:
    """Make a project with one stored raw signal.

    Args:
        tmp_path (Path): The test folder.

    Returns:
        tuple[Path, str]: The project folder and the content id of the stored signal.
    """
    folder = tmp_path / "project"
    folder.mkdir()
    init_project(folder)
    axis = np.arange(100.0)
    values = 5.0 + 80.0 * np.exp(-0.5 * ((axis - 30.0) / 3.0) ** 2)
    content_id = open_project(folder, policy=PathPolicy.LOCATE).store.put(
        raw(axis, values, np.ones(100))
    )
    return folder, content_id


def _smooth(capsys: pytest.CaptureFixture[str], folder: Path, source: str) -> tuple[int, str]:
    args = ["prepare", "smooth", "--source", source, "--method", SMOOTH]
    code = run_cli(app, [*args, "--project", str(folder), "--yes"])
    return code, capsys.readouterr().err


def test_a_commit_that_cannot_append_to_the_operation_log_exits_with_the_io_error(
    stored: tuple[Path, str], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The log becomes a link after the project was opened: the append refuses it itself."""
    folder, source = stored
    elsewhere = folder / "elsewhere.jsonl"
    elsewhere.write_bytes(b"")
    (folder / ".spectrafit" / OPERATIONS_FILE).symlink_to(elsewhere)
    monkeypatch.setattr(session, "_require_no_links", lambda _: None)
    code, err = _smooth(capsys, folder, source)
    assert (code, err) == (
        codes.IO_ERROR,
        (
            f"operation log {OPERATIONS_FILE} is a symbolic link. "
            "Next step: replace the link with the ledger file itself.\n"
        ),
    )
    assert elsewhere.read_bytes() == b""


def test_a_project_with_a_linked_operation_log_is_not_opened_and_nothing_leaves_it(
    stored: tuple[Path, str], capsys: pytest.CaptureFixture[str]
) -> None:
    folder, source = stored
    elsewhere = folder / "elsewhere.jsonl"
    elsewhere.write_bytes(b"")
    (folder / ".spectrafit" / OPERATIONS_FILE).symlink_to(elsewhere)
    code, err = _smooth(capsys, folder, source)
    assert (code, err) == (
        codes.SETUP,
        (
            f"'.spectrafit/{OPERATIONS_FILE}' is a symbolic link. "
            "Next step: replace the link with what it leads to, or remove it.\n"
        ),
    )
    assert elsewhere.read_bytes() == b""


def test_a_commit_that_reads_a_damaged_operation_line_exits_with_bad_data(
    stored: tuple[Path, str], capsys: pytest.CaptureFixture[str]
) -> None:
    folder, _ = stored
    (folder / ".spectrafit" / OPERATIONS_FILE).write_bytes(b"this is not an entry\n")
    args = ["project", "discard-proposal", "--proposal-id", "a" * 64]
    code = run_cli(app, [*args, "--project", str(folder), "--yes"])
    assert code == codes.DATA
    assert capsys.readouterr().err.startswith("operation log line 1 is not a valid entry. ")


class _Done(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    door: Door


class _Planted(Step):
    """A planted step: one real call of a reader or a writer on the folder given."""

    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "planted"
    summary: ClassVar[str] = "Call the real function on the folder."
    output_model: ClassVar[type[BaseModel]] = _Done
    effect: ClassVar[Effect] = "view"

    folder: str

    def _call(self, folder: Path) -> None:
        raise NotImplementedError

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Done:
        self._call(Path(self.folder))
        return _Done(door=door)


class _WriteBundle(_Planted):
    kind: ClassVar[str] = "write_bundle"

    @override
    def _call(self, folder: Path) -> None:
        write_bundle(build_report(gaussian_fit(), title="t", units=UNITS), folder)


class _VerifyBundle(_Planted):
    kind: ClassVar[str] = "verify_bundle"

    @override
    def _call(self, folder: Path) -> None:
        verify_bundle(folder)


class _ExportArtefact(_Planted):
    kind: ClassVar[str] = "export_artefact"

    @override
    def _call(self, folder: Path) -> None:
        chain = build_chain(folder)
        export_replay_artefact(
            chain.lineage,
            chain.raw,
            manifest=chain.manifest,
            catalog=chain.catalog,
            data_root=chain.data_root,
            reader=read_entry,
            freeze_dir=folder / "no-such-freeze-directory",
        )


class _LoadStepList(_Planted):
    kind: ClassVar[str] = "load_step_list"

    @override
    def _call(self, folder: Path) -> None:
        load_step_list(b"this is not a step list")


@pytest.mark.parametrize(
    ("step", "occupied", "expected"),
    [
        (_WriteBundle, True, codes.IO_ERROR),
        (_VerifyBundle, False, codes.DATA),
        (_ExportArtefact, False, codes.IO_ERROR),
        (_LoadStepList, False, codes.DATA),
    ],
    ids=["report-write", "report-read", "artefact-write", "artefact-read"],
)
def test_a_report_or_artefact_failure_exits_by_its_side(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    step: type[_Planted],
    *,
    occupied: bool,
    expected: int,
) -> None:
    if occupied:
        (tmp_path / "occupied.txt").write_text("x")
    code = run_cli(
        build_cli([step]), ["report", step.kind.replace("_", "-"), "--folder", str(tmp_path)]
    )
    assert code == expected
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("write_class", "read_class"),
    [
        (LogWriteError, LogError),
        (ReplayArtefactWriteError, ReplayArtefactError),
        (ReportWriteError, ReportError),
    ],
    ids=["log", "replay-artefact", "report"],
)
def test_each_write_class_sits_beside_its_read_class_with_its_own_code(
    write_class: type[Exception], read_class: type[Exception]
) -> None:
    assert not issubclass(write_class, read_class)
    assert not issubclass(read_class, write_class)
    assert codes.exit_code_of_class(write_class) == codes.IO_ERROR
    assert codes.exit_code_of_class(read_class) == codes.DATA
