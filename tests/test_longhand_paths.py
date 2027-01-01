"""Paths and hashes of a Longhand export, and the Longhand file writer.

A merged signal of one scan inside the project and one outside references the inside file relative
to the project root and the outside file by its absolute path, with the copy offer returned; the
file runs and reproduces the digest. One changed byte of an input stops the file before anything is
read, with exit code 3 and the file named. A redacted export, the Longhand side of a snapshot or
crate, refuses while an input is outside and holds no absolute path once the copy is accepted. A
snapshot of the same project holds none either: no string of it starts like one, and no file holds
the project, home, environment or working folder anywhere. Text a user wrote is taken unchanged and
warned about where it holds an absolute path (`tests/test_snapshot_path_warning.py`). The writer
puts the text into the ``longhand`` folder, never over a file and never through a link.
"""

import importlib.metadata
import json
import re
import sys
import tomllib
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from tests.longhand_project import (
    OPTIONS,
    Project,
    export,
    make_project,
    run_file,
    save,
    table,
)

import spectrafit as sf
from spectrafit.prep.merge import Merge
from spectrafit.project.annotations import Annotation
from spectrafit.project.commit import commit_result
from spectrafit.project.hashing import content_hash
from spectrafit.project.identities import result_digest
from spectrafit.project.ledger import RunLedger
from spectrafit.project.paths import ProjectRoot, file_sha256
from spectrafit.project.recipe import document_of
from spectrafit.project.snapshots import SNAPSHOT_FILES, SnapshotError, read_snapshot
from spectrafit.project.tiers import PreparedSignal
from spectrafit.reading import read_columns
from spectrafit.report.longhand.export import (
    LonghandText,
    export_longhand,
    file_name_of,
    write_longhand,
)
from spectrafit.report.longhand.program import LonghandRefusedError
from spectrafit.report.verify import EXIT_ERROR, EXIT_INPUT_CHANGED, ColumnsSource

_NOTE_TIME: Final = datetime(2026, 1, 1, tzinfo=UTC)


class Merged:
    """A project whose committed signal merges one scan inside and one outside."""

    def __init__(self, tmp_path: Path) -> None:
        """Build it.

        Args:
            tmp_path (Path): A fresh folder.
        """
        self.base: Project = make_project(tmp_path)
        self.outside_file = tmp_path / "second.dat"
        self.outside_file.write_bytes(table(seed=7))
        second = read_columns(
            self.outside_file.read_bytes(), path="second.dat", options=OPTIONS
        ).signals[0]
        store = self.base.workspace.store
        assert store is not None
        store.put(second)
        workspace = self.base.workspace.with_document(second)
        step = Merge(sources=(content_hash(self.base.raw), content_hash(second)), weighting="equal")
        workspace, output = workspace.run(step)
        merged = document_of(output)
        assert isinstance(merged, PreparedSignal)
        assert commit_result(merged, workspace, self.base.ledger).stored
        self.workspace = workspace
        self.merged = merged
        self.sources = (
            *self.base.sources,
            ColumnsSource(file=self.outside_file, options=OPTIONS),
        )

    def export(self, *, redacted: bool = False) -> LonghandText:
        """Export the merged signal (api, script).

        Args:
            redacted (bool): A redacted export.

        Returns:
            LonghandText: The export.
        """
        return export_longhand(
            content_hash(self.merged),
            flavour="api",
            form="script",
            project=self.base.project,
            workspace=self.workspace,
            ledger=self.base.ledger,
            sources=self.sources,
            redacted=redacted,
        )


def test_an_inside_input_is_relative_and_an_outside_input_absolute(tmp_path: Path) -> None:
    merged = Merged(tmp_path)
    made = merged.export()
    assert "PROJECT_ROOT.joinpath('data', 'fe_k.dat')" in made.text
    assert "Path(" + repr(str(merged.outside_file.resolve())) + ")" in made.text
    assert str(merged.base.root) not in made.text
    assert len(made.outside) == 1
    assert made.outside[0].absolute == str(merged.outside_file.resolve())
    assert made.outside[0].offer.target
    finished = run_file(save(merged.base, made))
    assert finished.returncode == 0, finished.stderr
    assert result_digest(merged.merged) in finished.stdout


def test_the_export_keeps_running_after_the_project_folder_moves(tmp_path: Path) -> None:
    project = make_project(tmp_path / "first")
    made = export(project, content_hash(project.prepared))
    save(project, made)
    moved = tmp_path / "moved"
    project.root.rename(moved)
    finished = run_file(moved / "longhand" / made.file_name)
    assert finished.returncode == 0, finished.stderr


def test_one_changed_byte_stops_the_file_before_any_read(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    made = export(
        project, content_hash(project.fit_prepared.stored), fit=project.fit_prepared.result
    )
    path = save(project, made)
    data_file = project.root / "data" / "fe_k.dat"
    raw = bytearray(data_file.read_bytes())
    raw[-2] = ord("9") if raw[-2] != ord("9") else ord("8")
    data_file.write_bytes(bytes(raw))
    finished = run_file(path)
    assert finished.returncode == EXIT_INPUT_CHANGED
    assert str(data_file) in finished.stderr
    assert "another sha256" in finished.stderr
    assert "nothing was read" in finished.stderr
    assert finished.stdout == ""


def test_a_missing_input_stops_the_file_and_names_it(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    path = save(project, export(project, content_hash(project.raw)))
    data_file = project.root / "data" / "fe_k.dat"
    data_file.unlink()
    finished = run_file(path)
    assert finished.returncode == EXIT_INPUT_CHANGED
    assert str(data_file) in finished.stderr
    assert "is missing" in finished.stderr


def test_an_inside_input_that_now_leaves_the_project_is_refused_before_any_read(
    tmp_path: Path,
) -> None:
    project = make_project(tmp_path)
    path = save(project, export(project, content_hash(project.raw)))
    data_file = project.root / "data" / "fe_k.dat"
    elsewhere = tmp_path / "moved.dat"
    data_file.rename(elsewhere)
    Path(data_file).symlink_to(elsewhere)
    finished = run_file(path)
    assert finished.returncode == EXIT_ERROR
    assert "resolves outside the project" in finished.stderr


CORE: Final = importlib.metadata.version("spectrafit-core")
LOCK: Final = f'version = 1\n\n[[package]]\nname = "spectrafit-core"\nversion = "{CORE}"\n'
"""The smallest lockfile of this environment."""


def _texts(value: object) -> Iterator[str]:
    """Walk a parsed JSON or TOML value.

    Yields:
        str: Every string in it, keys included.
    """
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _texts(key)
            yield from _texts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _texts(item)


def _snapshot_texts(folder: Path) -> list[str]:
    """Read every string of the five files of a snapshot.

    Returns:
        list[str]: The strings of the JSON and TOML files and the names in the checksum list.
    """
    lines = (folder / "revisions.jsonl").read_text(encoding="utf-8").splitlines()
    sums = (folder / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    parsed: list[object] = [
        json.loads((folder / "snapshot.json").read_bytes()),
        json.loads((folder / "provenance.json").read_bytes()),
        tomllib.loads((folder / "uv.lock").read_text(encoding="utf-8")),
        [json.loads(line) for line in lines],
        [line.split("  ", 1)[1] for line in sums],
    ]
    return list(_texts(parsed))


def _is_absolute(text: str) -> bool:
    return re.match(r"/|[A-Za-z]:[\\/]|\\\\|file:", text) is not None


def test_a_snapshot_of_an_outside_input_holds_no_absolute_path(tmp_path: Path) -> None:
    merged = Merged(tmp_path)
    fits = (merged.base.fit_prepared.stored, merged.base.fit_raw.stored)
    documents = (merged.base.raw, merged.merged, *fits)
    ids = (*merged.merged.parents, *(content_hash(doc) for doc in documents[1:]))
    (merged.base.root / "uv.lock").write_text(LOCK, encoding="utf-8")
    session = sf.open_project(merged.base.root)
    sf.snapshot(name="given", revisions=ids, project=session)
    folder = merged.base.root / "verification" / "snapshots" / "given"
    texts = _snapshot_texts(folder)
    assert {"second.dat", "data/fe_k.dat", "uv.lock"} <= set(texts)
    assert [text for text in texts if _is_absolute(text)] == []
    for path in folder.iterdir():
        assert str(tmp_path).encode() not in path.read_bytes()


def test_no_file_of_a_snapshot_holds_a_place_of_this_machine_anywhere(tmp_path: Path) -> None:
    """The paths SpectraFit could write, searched for in the bytes, not only at a string's start.

    The project, the outside input, the home folder, the environment and the working folder are
    planted or known places. The annotation log is one of the files; its text here names none.
    What a user writes into metadata or a note stays as written and is warned about
    (`tests/test_snapshot_path_warning.py`).
    """
    merged = Merged(tmp_path)
    (merged.base.root / "uv.lock").write_text(LOCK, encoding="utf-8")
    session = sf.open_project(merged.base.root)
    note = Annotation(
        target=content_hash(merged.merged), author="a", created=_NOTE_TIME, text="merged by hand"
    )
    session.annotations.append(note)
    ids = (*merged.merged.parents, content_hash(merged.merged))
    sf.snapshot(name="given", revisions=ids, project=session)
    folder = merged.base.root / "verification" / "snapshots" / "given"
    files = {path.name: path.read_bytes() for path in folder.iterdir()}
    assert set(files) == set(SNAPSHOT_FILES)
    places = {
        "project and outside input": tmp_path,
        "home folder": Path.home(),
        "environment": Path(sys.prefix),
        "working folder": Path.cwd(),
    }
    found = [
        (name, label)
        for name, data in files.items()
        for label, place in places.items()
        if str(place).encode() in data
    ]
    assert found == []


@pytest.mark.parametrize(
    ("source", "refused"),
    [
        ('{ path = "/srv/packages/wheels/a.whl" }', True),
        ('{ registry = "file:///srv/packages/wheels" }', True),
        ('{ git = "git+file:///srv/packages/a" }', True),
        ("{ directory = 'C:\\Users\\me\\a' }", True),
        ("{ directory = '\\\\server\\share\\a' }", True),
        ('{ path = "wheels/a.whl" }', False),
        ('{ editable = "." }', False),
        ('{ registry = "https://pypi.org/simple" }', False),
    ],
)
def test_a_lockfile_that_names_a_place_on_this_machine_is_not_frozen(
    source: str, tmp_path: Path, *, refused: bool
) -> None:
    project = make_project(tmp_path)
    lock = LOCK + f'\n[[package]]\nname = "a"\nversion = "1"\nsource = {source}\n'
    (project.root / "uv.lock").write_text(lock, encoding="utf-8")
    session = sf.open_project(project.root)
    revisions = (content_hash(project.raw),)
    if not refused:
        sf.snapshot(name="s", revisions=revisions, project=session)
        assert read_snapshot(session, "s").manifest.name == "s"
        return
    with pytest.raises(SnapshotError, match="names 1 absolute paths of this machine") as caught:
        sf.snapshot(name="s", revisions=revisions, project=session)
    assert "packages/" not in str(caught.value)
    assert "server" not in str(caught.value)
    assert not (project.root / "verification").exists()


def test_a_redacted_export_refuses_an_outside_input(tmp_path: Path) -> None:
    merged = Merged(tmp_path)
    with pytest.raises(LonghandRefusedError, match="redacted export"):
        merged.export(redacted=True)


def test_a_redacted_export_with_the_copy_accepted_holds_no_absolute_path(tmp_path: Path) -> None:
    project = make_project(tmp_path, outside=True)
    target = content_hash(project.fit_prepared.stored)
    with pytest.raises(LonghandRefusedError, match="redacted export"):
        export(project, target, fit=project.fit_prepared.result, redacted=True)
    assert not (project.root / "external").exists() or not any(
        (project.root).rglob("elsewhere.dat")
    )
    made = export_longhand(
        target,
        flavour="api",
        form="script",
        project=project.project,
        workspace=project.workspace,
        ledger=project.ledger,
        sources=project.sources,
        fit=project.fit_prepared.result,
        redacted=True,
        copy_outside=True,
    )
    assert made.outside == ()
    assert str(tmp_path) not in made.text
    assert "Path('/" not in made.text
    finished = run_file(save(project, made))
    assert finished.returncode == 0, finished.stderr


def test_a_refused_redacted_export_removes_the_copies_it_made(tmp_path: Path) -> None:
    project = make_project(tmp_path, outside=True)
    before = sorted(path.relative_to(project.root) for path in project.root.rglob("*"))
    with pytest.raises(LonghandRefusedError, match="no NumPy rendition"):
        export_longhand(
            content_hash(project.fit_prepared.stored),
            flavour="standalone",
            form="script",
            project=project.project,
            workspace=project.workspace,
            ledger=project.ledger,
            sources=project.sources,
            fit=project.fit_prepared.result,
            redacted=True,
            copy_outside=True,
        )
    after = sorted(path.relative_to(project.root) for path in project.root.rglob("*"))
    assert after == before


def test_the_writer_puts_the_file_into_the_longhand_folder(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    made = export(project, content_hash(project.raw))
    written = write_longhand(made, project=project.project)
    assert written.relative == "longhand/" + made.file_name
    assert written.sha256 == made.sha256 == file_sha256(project.root / written.relative)
    with pytest.raises(LonghandRefusedError, match="already exists"):
        write_longhand(made, project=project.project)


def test_the_writer_refuses_a_linked_longhand_folder(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    target = tmp_path / "elsewhere"
    target.mkdir()
    (project.root / "longhand").symlink_to(target, target_is_directory=True)
    with pytest.raises(LonghandRefusedError, match="symbolic link"):
        write_longhand(export(project, content_hash(project.raw)), project=project.project)
    assert list(target.iterdir()) == []


def test_the_writer_removes_the_folder_it_made_when_the_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import spectrafit.report.longhand.export as export_module  # noqa: PLC0415  # patched here

    project = make_project(tmp_path)
    made = export(project, content_hash(project.raw))

    def appeared(path: Path, _data: bytes) -> None:
        raise FileExistsError(path)

    monkeypatch.setattr(export_module, "write_new_file", appeared)
    with pytest.raises(LonghandRefusedError, match="appeared while writing"):
        write_longhand(made, project=project.project)
    assert not (project.root / "longhand").exists()

    def broken(_path: Path, _data: bytes) -> None:
        message = "disk full"
        raise OSError(message)

    monkeypatch.setattr(export_module, "write_new_file", broken)
    with pytest.raises(OSError, match="disk full"):
        write_longhand(made, project=project.project)
    assert not (project.root / "longhand").exists()


@pytest.mark.parametrize("name", ["a b", "../x", "", "x.py", "é"])
def test_a_name_that_is_not_a_plain_stem_is_refused(name: str) -> None:
    with pytest.raises(LonghandRefusedError, match="plain stem"):
        file_name_of("sha256:" + "a" * 64, "script", name)
    assert file_name_of("sha256:" + "a" * 64, "notebook", None) == "longhand-aaaaaaaaaaaa.ipynb"


def test_a_foreign_ledger_and_an_uncommitted_signal_are_refused(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    foreign = RunLedger(path=tmp_path / "runs.jsonl")
    with pytest.raises(LonghandRefusedError, match="not the ledger of this project"):
        export_longhand(
            content_hash(project.raw),
            flavour="api",
            form="script",
            project=project.project,
            workspace=project.workspace,
            ledger=foreign,
            sources=project.sources,
        )
    empty = RunLedger(path=project.root / ".spectrafit" / "other.jsonl")
    with pytest.raises(LonghandRefusedError, match="commit it first: sf project commit --target"):
        export_longhand(
            content_hash(project.prepared),
            flavour="api",
            form="script",
            project=project.project,
            workspace=project.workspace,
            ledger=empty,
            sources=project.sources,
        )


def test_a_root_without_a_given_file_is_refused(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    other = tmp_path / "other.dat"
    other.write_bytes(table(seed=3))
    with pytest.raises(LonghandRefusedError, match="no given file reads to the raw signal"):
        export_longhand(
            content_hash(project.prepared),
            flavour="api",
            form="script",
            project=ProjectRoot(root=project.root),
            workspace=project.workspace,
            ledger=project.ledger,
            sources=(ColumnsSource(file=other, options=OPTIONS),),
        )
    assert np.isfinite(project.raw.values).all()


def test_an_export_of_outside_inputs_only_runs_and_returns_the_offer(tmp_path: Path) -> None:
    project = make_project(tmp_path, outside=True)
    made = export(project, content_hash(project.fit_raw.stored), fit=project.fit_raw.result)
    assert "PROJECT_ROOT.joinpath" not in made.text
    assert len(made.outside) == 1
    finished = run_file(save(project, made))
    assert finished.returncode == 0, finished.stderr


def test_the_writer_writes_beside_an_earlier_file(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    first = write_longhand(export(project, content_hash(project.raw)), project=project.project)
    second = write_longhand(
        export(project, content_hash(project.prepared)), project=project.project
    )
    assert first.relative != second.relative
    assert (project.root / second.relative).read_text(encoding="utf-8").startswith("# %%")
