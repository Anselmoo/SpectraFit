"""The read door stores raw signals at its commit and nothing else.

The `read` Step is a store-writing `files` Step: its dry run plans content ids and writes
nothing; its commit puts the signals into the object store, then appends one Operation; a
failed append removes the objects the commit created and keeps those stored before.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from tests.timeresolved_fixtures import AXIS, DELAYS, VALUES, hdf5_frame

from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.project import store as store_module
from spectrafit.project.approval import DryRun, HumanApproval
from spectrafit.project.hashing import content_hash
from spectrafit.project.operation_log import OperationLog
from spectrafit.project.operations import (
    CommitOutcome,
    ReadSignals,
    commit_step,
    planned_documents,
    run_view_step,
)
from spectrafit.project.registry import REGISTRY
from spectrafit.project.session import (
    PROJECT_ENV,
    PathOutsideProjectError,
    ProjectBindingError,
    ProjectSession,
    init_project,
    open_project,
    resolve_step_paths,
)
from spectrafit.project.store import StoreError
from spectrafit.project.tiers import RawSignal
from spectrafit.reading import read_step
from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import ColumnsOptions, TableFormat, TableTooLargeError
from spectrafit.reading.long import NonRectangularGridError
from spectrafit.reading.read_step import Coordinate, Read
from spectrafit.steps.paths import PathPolicy, ProjectPath

OPTIONS = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
)


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project with ``two.csv``: one axis column and two value columns.

    Returns:
        Path: The initialised project folder.
    """
    folder = tmp_path / "project"
    folder.mkdir()
    axis = np.linspace(0.0, 10.0, 11)
    rows = [f"{x:.1f},{2.0 * x:.1f},{3.0 + x:.1f}" for x in axis]
    (folder / "two.csv").write_text("x,a,b\n" + "\n".join(rows) + "\n", encoding="utf-8")
    init_project(folder)
    return folder


class _AppendRefusedError(OSError):
    """The operation log refuses the append, as a full disk would."""


def _step() -> Read:
    return Read.model_validate({"path": "two.csv", "options": OPTIONS})


def _objects(root: Path) -> list[Path]:
    return sorted((root / ".spectrafit" / "store").rglob("*.json"))


def test_the_dry_run_plans_one_id_per_signal_and_writes_nothing(root: Path) -> None:
    session = open_project(root, policy=PathPolicy.LOCATE)
    dry = commit_step(_step(), approval=DryRun(), project=session, gate=None, door="cli")
    assert dry.planned is not None
    assert len(dry.planned.documents) == 2
    assert (dry.planned.files, dry.planned.folders) == ((), ())
    assert _objects(root) == []
    assert list(session.operations.entries()) == []


def test_the_commit_stores_the_planned_signals_and_appends_one_operation(root: Path) -> None:
    session = open_project(root, policy=PathPolicy.LOCATE)
    dry = commit_step(_step(), approval=DryRun(), project=session, gate=None, door="cli")
    assert dry.planned is not None
    approval = HumanApproval(preview_digest=dry.planned.preview_digest)
    done = commit_step(_step(), approval=approval, project=session, gate=None, door="cli")
    assert done.status == "committed"
    assert all(session.store.contains(content_id) for content_id in dry.planned.documents)
    assert [(op.kind, op.origin) for op in session.operations.entries()] == [("read", "human")]


def test_a_failed_append_removes_the_objects_the_commit_created(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = open_project(root, policy=PathPolicy.LOCATE)
    view = run_view_step(_step(), ReadSignals, project=session, door="library")
    kept_before = session.store.put(view.signals[0])

    def refuse(*_: object, **__: object) -> None:
        raise _AppendRefusedError

    monkeypatch.setattr(OperationLog, "append", refuse)
    with pytest.raises(_AppendRefusedError):
        commit_step(
            _step(),
            approval=HumanApproval(preview_digest=None),
            project=session,
            gate=None,
            door="notebook",
        )
    assert session.store.contains(kept_before)
    assert not session.store.contains(view.content_ids[1])


def test_a_failed_append_keeps_an_object_another_commit_stored_meanwhile(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another commit stores the same signals and is recorded while this one writes its first."""
    session, other = (open_project(root, policy=PathPolicy.LOCATE) for _ in range(2))
    real_write = store_module.write_new_file

    def refuse(*_: object, **__: object) -> None:
        raise _AppendRefusedError

    def write_then_let_the_other_commit(path: Path, data: bytes) -> None:
        real_write(path, data)
        monkeypatch.setattr(store_module, "write_new_file", real_write)
        assert _commit_again(other).status == "committed"
        monkeypatch.setattr(OperationLog, "append", refuse)

    monkeypatch.setattr(store_module, "write_new_file", write_then_let_the_other_commit)
    with pytest.raises(_AppendRefusedError):
        _commit_again(session)
    assert len(list(other.operations.entries())) == 1
    view = run_view_step(_step(), ReadSignals, project=other, door="library")
    read = [other.store.get(RawSignal, name, REGISTRY).document for name in view.content_ids]
    assert read == list(view.signals)


@pytest.mark.skipif(sys.platform == "win32", reason="directories cannot be fsynced on Windows")
def test_an_object_whose_folder_cannot_be_flushed_is_removed_with_the_refused_commit(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = open_project(root, policy=PathPolicy.LOCATE)

    def refuse(_directory: Path) -> None:
        raise _AppendRefusedError

    monkeypatch.setattr(store_module, "_fsync_directory", refuse)
    with pytest.raises(_AppendRefusedError):
        _commit_again(session)
    assert _objects(root) == []


def _relabelled(path: Path, version: str) -> bytes:
    """Write a stored raw signal as an earlier version of its MODEL would have labelled it.

    Returns:
        bytes: The bytes now stored.
    """
    current = f'"schema_version":"{RawSignal.SCHEMA_VERSION}"'.encode()
    raw = path.read_bytes()
    assert raw.count(current) == 1
    path.write_bytes(raw.replace(current, f'"schema_version":"{version}"'.encode()))
    return path.read_bytes()


def _commit_again(session: ProjectSession) -> CommitOutcome:
    approval = HumanApproval(preview_digest=None)
    return commit_step(_step(), approval=approval, project=session, gate=None, door="notebook")


def test_a_read_over_signals_stored_by_an_older_version_commits_and_keeps_them(
    root: Path,
) -> None:
    session = open_project(root, policy=PathPolicy.LOCATE)
    view = run_view_step(_step(), ReadSignals, project=session, door="library")
    for signal in view.signals:
        session.store.put(signal)
    before = {path: _relabelled(path, "1-0-0") for path in _objects(root)}
    assert len(before) == 2
    assert _commit_again(session).status == "committed"
    assert {path: path.read_bytes() for path in _objects(root)} == before
    read = [session.store.get(RawSignal, name, REGISTRY).document for name in view.content_ids]
    assert read == list(view.signals)


def test_a_read_over_a_damaged_stored_signal_is_refused_and_records_nothing(root: Path) -> None:
    session = open_project(root, policy=PathPolicy.LOCATE)
    view = run_view_step(_step(), ReadSignals, project=session, door="library")
    damaged = session.store.object_path(session.store.put(view.signals[1]))
    damaged.write_bytes(damaged.read_bytes() + b" ")
    with pytest.raises(StoreError, match="already exists with different bytes"):
        _commit_again(session)
    assert _objects(root) == [damaged]  # the first signal's new object is removed again
    assert list(session.operations.entries()) == []


def test_unbound_the_read_is_refused_before_it_reads() -> None:
    with pytest.raises(ProjectBindingError):
        run_view_step(_step(), ReadSignals, project=None, door="library")


def test_unbound_the_cli_read_is_a_setup_error(capsys: pytest.CaptureFixture[str]) -> None:
    options = OPTIONS.model_dump_json()
    code = run_cli(app, ["read", "read", "--path", "two.csv", "--options", options, "--yes"])
    assert code == codes.SETUP
    assert "project" in capsys.readouterr().err


def test_a_file_over_the_byte_cap_is_refused_by_the_reader(root: Path) -> None:
    small = OPTIONS.model_copy(
        update={"table": TableFormat(delimiter=",", header_rows=1, max_bytes=16)}
    )
    step = Read.model_validate({"path": "two.csv", "options": small})
    session = open_project(root, policy=PathPolicy.LOCATE)
    with pytest.raises(TableTooLargeError):
        run_view_step(step, ReadSignals, project=session, door="library")


def test_the_planned_ids_are_the_store_ids_once_each(root: Path) -> None:
    session = open_project(root, policy=PathPolicy.LOCATE)
    view = run_view_step(_step(), ReadSignals, project=session, door="library")
    twice = ReadSignals(
        content_ids=(*view.content_ids, view.content_ids[0]),
        signals=(*view.signals, view.signals[0]),
    )
    planned = planned_documents(twice)
    assert planned.documents == tuple(map(content_hash, view.signals))
    assert planned.preview_digest == planned_documents(view).preview_digest


def test_a_strict_read_refuses_a_link_swapped_in_after_the_path_was_admitted(
    root: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside.csv"
    outside.write_text("x,a\n0,1\n1,2\n", encoding="utf-8")
    step = Read(path=ProjectPath.model_validate("two.csv"), options=OPTIONS)
    admitted = resolve_step_paths(step, project=open_project(root, policy=PathPolicy.STRICT))
    (root / "two.csv").unlink()
    (root / "two.csv").symlink_to(outside)
    with pytest.raises(PathOutsideProjectError):
        admitted.run()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on this platform")
def test_a_read_refuses_a_named_pipe_swapped_in_without_waiting_for_a_writer(root: Path) -> None:
    step = Read(path=ProjectPath.model_validate("two.csv"), options=OPTIONS)
    admitted = resolve_step_paths(step, project=open_project(root, policy=PathPolicy.LOCATE))
    (root / "two.csv").unlink()
    os.mkfifo(root / "two.csv")
    with pytest.raises(PathOutsideProjectError):
        admitted.run()


_DELAY = Coordinate(name="delay", unit="ps")


def test_a_long_table_is_read_with_the_table_format_it_was_given() -> None:
    """Delimiter and decimal comma reach the long reader; x, y and z are the first three columns."""
    raw = b"x;y;z\n1,5;2,0;10,0\n2,5;2,0;11,0\n1,5;3,0;12,0\n2,5;3,0;13,0\n"
    options = ColumnsOptions(
        table=TableFormat(delimiter=";", decimal=",", header_rows=1),
        axis_unit="nm",
        value_unit="mOD",
    )
    read = read_step._read_matrix(raw, "data/map.csv", "long", options, _DELAY)  # noqa: SLF001  # one reader
    assert [signal.axis.tolist() for signal in read.signals] == [[1.5, 2.5], [1.5, 2.5]]
    assert [signal.values.tolist() for signal in read.signals] == [[10.0, 11.0], [12.0, 13.0]]
    conditions = [signal.conditions[0] for signal in read.signals]
    assert [(c.name, c.value, c.unit) for c in conditions] == [
        ("delay", 2.0, "ps"),
        ("delay", 3.0, "ps"),
    ]


@pytest.mark.parametrize(
    "table",
    [TableFormat(max_signals=1), TableFormat(max_rows=2), TableFormat(max_bytes=100)],
    ids=["signals", "rows", "bytes"],
)
def test_the_caps_of_the_options_bound_a_kimopack_hdf5_read(table: TableFormat) -> None:
    """A cap the caller lowered refuses the file; it is not replaced by the default."""
    options = ColumnsOptions(table=table, axis_unit="nm", value_unit="mOD")
    raw = hdf5_frame(AXIS, DELAYS, VALUES)
    with pytest.raises(TableTooLargeError):
        read_step._read_matrix(raw, "data/p.hdf5", "kimopack_hdf5", options, _DELAY)  # noqa: SLF001  # one reader


def test_a_unit_no_matrix_reader_accepts_is_named_in_the_refusal() -> None:
    """The reader says which field was refused and what to correct."""
    options = ColumnsOptions(axis_unit=" nm", value_unit="mOD")
    with pytest.raises(ReadError, match="skultrafast file") as refused:
        read_step._read_matrix(b"", "data/m.txt", "skultrafast", options, _DELAY)  # noqa: SLF001  # one reader
    assert "axis_unit" in refused.value.problem
    assert "correct the units" in refused.value.next_step


def test_options_a_matrix_reader_would_ignore_are_all_named() -> None:
    """The refusal lists each unused option and how to read the file as a table instead."""
    options = ColumnsOptions(
        value_indices=(1,), sigma_indices=(2,), axis_unit="nm", value_unit="mOD"
    )
    with pytest.raises(ReadError) as refused:
        read_step._refuse_unused("skultrafast", options)  # noqa: SLF001  # one rule
    assert "sigma_indices, value_indices" in refused.value.problem
    assert 'file_type "columns"' in refused.value.next_step


def test_a_long_table_with_a_hole_names_the_point_by_its_columns() -> None:
    """The message gives the position as ``x`` and the coordinate, so the row can be found."""
    raw = b"x,y,z\n1,2,10\n4,2,11\n1,3,12\n"
    options = ColumnsOptions(
        table=TableFormat(delimiter=",", header_rows=1), axis_unit="nm", value_unit="mOD"
    )
    with pytest.raises(NonRectangularGridError) as refused:
        read_step._read_matrix(raw, "data/map.csv", "long", options, _DELAY)  # noqa: SLF001  # one reader
    assert "x=4.0, delay=3.0" in refused.value.problem
