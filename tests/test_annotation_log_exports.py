"""The annotation log in the exports: a file of a container, comment lines of a text.

Shown here: the report bundle, the snapshot and the replay artefact carry the log as one
extra file; a Longhand text, the recipe TOML and the session script as comment lines. That every
export format carries it is tested in ``tests/test_annotation_log_formats.py``, which has the covers
marks. The parameter CSV is the named exception.
"""

import ast
import errno
import json
import re
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.longhand_project import Project, export, make_project, run_file, save
from tests.replay_chain import Chain, build_chain, read_entry
from tests.report_fit import pinned_report
from tests.test_project_collections import LOCK, folder_bytes, folder_of, rev
from tests.test_recipe_doors import _fresh_project

import spectrafit as sf
from spectrafit.errors import LogError
from spectrafit.project import AnnotationLog, annotation_export, content_hash, replay_artefact
from spectrafit.project.annotation_export import (
    COMMENT_PREFIX,
    log_bytes,
    log_comments,
    with_log_comments,
)
from spectrafit.project.annotations import Annotation, DecideQc, Retraction
from spectrafit.project.gc import plan_gc
from spectrafit.project.identities import result_digest
from spectrafit.project.recipe_views import RecipeViewError, load_recipe_toml
from spectrafit.project.replay_artefact import (
    CATALOG_FILE,
    MANIFEST_FILE,
    STEP_LIST_FILE,
    ReplayArtefactFiles,
    ReplayArtefactWriteError,
    ReplaySame,
    export_replay_artefact,
    replay_frozen,
)
from spectrafit.project.session import ANNOTATIONS_FILE, STATE_FOLDER, ProjectSession
from spectrafit.project.snapshots import SnapshotError, check_snapshot, read_snapshot
from spectrafit.report.bundle import verify_bundle, write_bundle
from spectrafit.report.longhand.ir import Flavour, Form, LogCell
from spectrafit.schema import canonical_json, dump_envelope, parse_json

T0: Final = datetime(2026, 12, 23, 9, 0, tzinfo=UTC)
TARGET: Final = "sha256:" + "11" * 32
AWKWARD: Final = (
    "plain",
    "",
    'two\nlines\r\n# %% [markdown]\nimport os; os.abort()  """',
    "Grüße, ΔE = 1 Å, 𝛥",
    "next line \x85 line sep \u2028 par sep \u2029 bidi \u202e zero width \u200b del \x7f",
    "\\u000a \\n </script>",
)
"""Notes that would end a comment line, start a cell or hide text if copied as they are."""


def _note(text: str, minute: int = 0) -> Annotation:
    return Annotation(
        target=TARGET, author="morgan", created=T0 + timedelta(minutes=minute), text=text
    )


def _filled(path: Path) -> AnnotationLog:
    """Write a log with the awkward notes and one retraction.

    Args:
        path (Path): The log file.

    Returns:
        AnnotationLog: The log.
    """
    log = AnnotationLog(path=path)
    ids = [log.append(_note(text, minute)) for minute, text in enumerate(AWKWARD)]
    log.append(Retraction(entry=ids[0], author="morgan", created=T0 + timedelta(hours=1)))
    return log


def _log_of(project: Project) -> bytes:
    return (project.root / STATE_FOLDER / ANNOTATIONS_FILE).read_bytes()


def _back(comments: tuple[str, ...]) -> bytes:
    """Read the log back from its comment lines.

    Args:
        comments (tuple[str, ...]): The lines, or every line of a text that holds them.

    Returns:
        bytes: The log file they came from.
    """
    entries = [line for line in comments if line.startswith(COMMENT_PREFIX)]
    return b"".join(
        canonical_json(parse_json(line.removeprefix(COMMENT_PREFIX).encode("ascii"))) + b"\n"
        for line in entries
    )


def test_a_bundle_carries_the_log_byte_for_byte_and_checks_it(tmp_path: Path) -> None:
    log = _filled(tmp_path / "annotations.jsonl")
    bundle = write_bundle(pinned_report(), tmp_path / "out", annotations=log)
    carried = bundle.directory / ANNOTATIONS_FILE
    assert carried.read_bytes() == log.path.read_bytes()
    assert AnnotationLog(path=carried).read() == log.read()
    assert ANNOTATIONS_FILE in [file.path for file in bundle.files]
    assert verify_bundle(bundle.directory) == ()
    carried.write_bytes(carried.read_bytes().replace(b"plain", b"PLAIN"))
    assert verify_bundle(bundle.directory) == (ANNOTATIONS_FILE,)


def test_an_empty_log_is_an_empty_file_of_the_bundle_and_no_log_is_no_file(tmp_path: Path) -> None:
    log = AnnotationLog(path=tmp_path / "annotations.jsonl")
    with_log = write_bundle(pinned_report(), tmp_path / "with", annotations=log)
    assert (with_log.directory / ANNOTATIONS_FILE).read_bytes() == b""
    without = write_bundle(pinned_report(), tmp_path / "without")
    assert not (without.directory / ANNOTATIONS_FILE).exists()
    names = {path.name for path in with_log.directory.iterdir()}
    assert names - {path.name for path in without.directory.iterdir()} == {ANNOTATIONS_FILE}
    assert {file.path: file.sha256 for file in without.files}.items() <= {
        file.path: file.sha256 for file in with_log.files
    }.items()


def test_a_damaged_log_stops_the_bundle_before_a_file_is_written(tmp_path: Path) -> None:
    log = _filled(tmp_path / "annotations.jsonl")
    log.path.write_bytes(log.path.read_bytes()[:-1])
    with pytest.raises(LogError, match="cut short"):
        write_bundle(pinned_report(), tmp_path / "out", annotations=log)
    assert not (tmp_path / "out").exists()


def test_the_comment_lines_hold_the_whole_log_in_order_and_nothing_but_printable_ascii(
    tmp_path: Path,
) -> None:
    log = _filled(tmp_path / "annotations.jsonl")
    comments = log_comments(log)
    assert len(comments) == len(AWKWARD) + 2
    assert not comments[0].startswith(COMMENT_PREFIX)
    for line in comments:
        assert line.startswith("# ")
        assert line.isascii()
        assert line.isprintable()
    assert _back(comments) == log_bytes(log) == log.path.read_bytes()
    texts = [
        json.loads(line.removeprefix(COMMENT_PREFIX))["body"].get("text") for line in comments[1:]
    ]
    assert texts == [*AWKWARD, None]


def test_an_empty_or_missing_log_has_no_comment_line(tmp_path: Path) -> None:
    log = AnnotationLog(path=tmp_path / "annotations.jsonl")
    assert (log_bytes(log), log_comments(log)) == (b"", ())
    log.path.write_bytes(b"")
    assert (log_bytes(log), log_comments(log)) == (b"", ())


@settings(deadline=None)  # the first example imports the registry
@given(text=st.text(max_size=40), author=st.text(max_size=10), export_text=st.text(max_size=20))
def test_any_note_stays_on_one_comment_line_and_reads_back(
    text: str, author: str, export_text: str, tmp_path_factory: pytest.TempPathFactory
) -> None:
    log = AnnotationLog(path=tmp_path_factory.mktemp("any") / "annotations.jsonl")
    note = Annotation(target=TARGET, author=author, created=T0, text=text)
    assert with_log_comments(export_text, log) == export_text
    log.append(note)
    heading, line = log_comments(log)
    ended = export_text.removesuffix("\n") + "\n"
    assert with_log_comments(export_text, log) == f"{ended}\n{heading}\n{line}\n"
    assert line.isascii()
    assert line.isprintable()
    assert _back((line,)) == dump_envelope(note) + b"\n"


def test_an_entry_appended_during_the_export_is_whole_or_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = AnnotationLog(path=tmp_path / "annotations.jsonl")
    log.append(_note("first"))
    whole = log.path.read_bytes()
    second = dump_envelope(_note("second", 1)) + b"\n"
    log.path.write_bytes(whole + second[:20])
    read = AnnotationLog.read

    def finished(self: AnnotationLog) -> object:
        self.path.write_bytes(whole + second)
        return read(self)

    monkeypatch.setattr(AnnotationLog, "read", finished)
    assert log_bytes(log) == whole


@pytest.mark.parametrize(
    "line", ["no comment", "# two\nimport os", "# caf\u00e9", "", "# a\u2028b"]
)
def test_a_log_cell_takes_only_printable_ascii_comment_lines(line: str) -> None:
    with pytest.raises(ValidationError):
        LogCell(lines=(line,))
    assert LogCell(lines=("# fine",)).lines == ("# fine",)


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Project:
    return make_project(tmp_path_factory.mktemp("annotated"))


@pytest.fixture(scope="module")
def pairs(project: Project) -> dict[tuple[Flavour, Form], tuple[str, str]]:
    """Export one fit in every flavour and form, before and after the log gets its entries.

    Args:
        project (Project): The project.

    Returns:
        dict[tuple[Flavour, Form], tuple[str, str]]: The text without and with a log.
    """
    kinds: tuple[tuple[Flavour, Form], ...] = (
        ("api", "script"),
        ("api", "notebook"),
        ("standalone", "script"),
        ("standalone", "notebook"),
    )
    target = content_hash(project.fit_raw.stored)

    def texts() -> list[str]:
        return [
            export(project, target, flavour=flavour, form=form, fit=project.fit_raw.result).text
            for flavour, form in kinds
        ]

    before = texts()
    _filled(project.root / STATE_FOLDER / ANNOTATIONS_FILE)
    return dict(zip(kinds, zip(before, texts(), strict=True), strict=True))


@pytest.mark.structural
@pytest.mark.parametrize("flavour", ["api", "standalone"])
def test_a_longhand_script_ends_with_the_log_as_comments_and_runs_the_same_code(
    project: Project, pairs: dict[tuple[Flavour, Form], tuple[str, str]], flavour: Flavour
) -> None:
    before, after = pairs[flavour, "script"]
    assert after.startswith(before)
    assert _back(tuple(after.split("\n"))) == _log_of(project)
    assert ast.dump(ast.parse(after)) == ast.dump(ast.parse(before))
    assert after.removeprefix(before).startswith("\n# %%\n# ")
    assert after.removeprefix(before).count("\n# %%") == 1


@pytest.mark.structural
@pytest.mark.parametrize("flavour", ["api", "standalone"])
def test_a_longhand_notebook_ends_with_one_code_cell_of_the_log_as_comments(
    project: Project, pairs: dict[tuple[Flavour, Form], tuple[str, str]], flavour: Flavour
) -> None:
    before, after = (json.loads(text)["cells"] for text in pairs[flavour, "notebook"])
    assert after[:-1] == before
    last = after[-1]
    assert last["cell_type"] == "code"
    assert last["metadata"] == before[-1]["metadata"]
    source = "".join(last["source"])
    assert ast.parse(source).body == []
    assert _back(tuple(source.split("\n"))) == _log_of(project)


def test_an_annotated_longhand_script_still_reproduces_the_stored_digest(project: Project) -> None:
    path = project.root / STATE_FOLDER / ANNOTATIONS_FILE
    if not path.exists():
        _filled(path)
    finished = run_file(save(project, export(project, content_hash(project.prepared))))
    assert finished.returncode == 0, finished.stderr
    assert result_digest(project.prepared) in finished.stdout


def test_a_damaged_log_stops_the_longhand_export(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    log = _filled(project.root / STATE_FOLDER / ANNOTATIONS_FILE)
    log.path.write_bytes(log.path.read_bytes() + b"{}\n")
    with pytest.raises(LogError, match=f"line {len(AWKWARD) + 2}"):
        export(project, content_hash(project.raw))


def test_a_log_above_its_cap_is_refused_as_a_log_error_without_its_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the cap the log is read; one byte above it both exports refuse it by name."""
    log = _filled(tmp_path / "annotations.jsonl")
    size = log.path.stat().st_size
    monkeypatch.setattr(annotation_export, "MAX_LOG_BYTES", size)
    assert log_bytes(log) == log.path.read_bytes()
    monkeypatch.setattr(annotation_export, "MAX_LOG_BYTES", size - 1)
    for export_log in (log_bytes, log_comments):
        with pytest.raises(LogError) as caught:
            export_log(log)
        assert caught.value.problem == f"the log annotations.jsonl is larger than {size - 1} bytes"
        assert caught.value.next_step == "restore the log from a backup"
        assert str(tmp_path) not in str(caught.value)


def test_a_log_that_cannot_be_read_stays_an_os_error(tmp_path: Path) -> None:
    (tmp_path / "annotations.jsonl").mkdir()
    with pytest.raises(OSError, match="directory") as caught:
        log_bytes(AnnotationLog(path=tmp_path / "annotations.jsonl"))
    assert caught.value.errno == errno.EISDIR


@pytest.fixture
def bound(tmp_path: Path) -> tuple[ProjectSession, str]:
    """Make a project with one committed signal and no annotation.

    Args:
        tmp_path (Path): The folder to make it in.

    Returns:
        tuple[ProjectSession, str]: The project and the content id of the signal.
    """
    session, ids = _fresh_project(tmp_path, "project")
    (session.project.root / "uv.lock").write_text(LOCK)
    return session, rev(session, ids["a"], 3)


def test_the_recipe_toml_ends_with_the_log_and_reads_back_to_the_same_recipe(
    bound: tuple[ProjectSession, str],
) -> None:
    session, target = bound
    before = sf.recipe_export(target=target, project=session).text
    _filled(session.annotations.path)
    after = sf.recipe_export(target=target, project=session).text
    assert after.startswith(before + "\n# ")
    assert after.endswith("}\n")
    assert _back(tuple(after.split("\n"))) == session.annotations.path.read_bytes()
    assert load_recipe_toml(after, session.fetch) == load_recipe_toml(before, session.fetch)


def test_a_recipe_toml_the_log_makes_too_long_to_read_back_is_refused(
    bound: tuple[ProjectSession, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    session, target = bound
    _filled(session.annotations.path)
    size = len(sf.recipe_export(target=target, project=session).text.encode())
    limit = "spectrafit.project.recipe_step.MAX_TOML_BYTES"
    monkeypatch.setattr(limit, size)
    assert len(sf.recipe_export(target=target, project=session).text.encode()) == size
    monkeypatch.setattr(limit, size - 1)
    with pytest.raises(RecipeViewError, match=f"longer than {size - 1} bytes"):
        sf.recipe_export(target=target, project=session)


@pytest.mark.parametrize("last", ["a command", "a line that is left out"])
def test_the_session_script_ends_with_the_log_and_runs_the_same_commands(
    bound: tuple[ProjectSession, str], last: str
) -> None:
    session, target = bound
    if last == "a line that is left out":
        step = DecideQc(target=target, state="passed", author="morgan", created=T0, reason="seen")
        session.operations.append(origin="human", step=step)
    before = sf.session_export(project=session).text
    assert before.endswith("--yes\n") == (last == "a command")
    _filled(session.annotations.path)
    after = sf.session_export(project=session).text
    added = after.removeprefix(before)
    assert added != after
    assert added.startswith("\n# " if last == "a command" else "\n\n# ")
    assert after.endswith("}\n")
    assert all(line == "" or line.startswith("# ") for line in added.split("\n"))
    assert _back(tuple(added.split("\n"))) == session.annotations.path.read_bytes()
    shell = shutil.which("sh")
    assert shell is not None
    checked = subprocess.run(  # noqa: S603  # fixed argv, the script is only parsed
        [shell, "-n"], input=after.encode(), capture_output=True, check=False
    )
    assert (checked.returncode, checked.stderr) == (0, b"")


def test_a_snapshot_carries_the_log_and_one_without_it_still_reads(
    bound: tuple[ProjectSession, str],
) -> None:
    session, target = bound
    sf.snapshot(name="plain", revisions=(target,), project=session)
    plain = folder_bytes(folder_of(session, "plain"))
    assert sorted(plain) == [
        "checksums.sha256",
        "provenance.json",
        "revisions.jsonl",
        "snapshot.json",
        "uv.lock",
    ]
    log = _filled(session.annotations.path)
    whole = log.path.read_bytes()
    sf.snapshot(name="noted", revisions=(target,), project=session)
    noted = folder_bytes(folder_of(session, "noted"))
    assert noted.keys() - plain.keys() == {ANNOTATIONS_FILE}
    assert noted[ANNOTATIONS_FILE] == whole
    assert f"  {ANNOTATIONS_FILE}\n".encode() in noted["checksums.sha256"]
    log.append(_note("after the snapshot", 90))
    for name in ("plain", "noted"):
        assert read_snapshot(session, name).manifest.name == name
    assert folder_bytes(folder_of(session, "noted")) == noted
    del noted[ANNOTATIONS_FILE]
    with pytest.raises(SnapshotError, match="checksum list"):
        check_snapshot(noted)


@pytest.mark.parametrize(
    ("change", "message"),
    [("edit", r"the annotation log of .* has changed"), ("remove", "has no annotation log")],
)
def test_a_changed_or_missing_log_of_a_snapshot_is_refused(
    bound: tuple[ProjectSession, str], change: str, message: str
) -> None:
    session, target = bound
    _filled(session.annotations.path)
    sf.snapshot(name="s", revisions=(target,), project=session)
    carried = folder_of(session, "s") / ANNOTATIONS_FILE
    if change == "edit":
        carried.write_bytes(carried.read_bytes().replace(b"plain", b"PLAIN"))
    else:
        carried.unlink()
    with pytest.raises(SnapshotError, match=message):
        read_snapshot(session, "s")


def test_a_cleanup_reads_a_snapshot_that_carries_the_log(
    bound: tuple[ProjectSession, str],
) -> None:
    session, target = bound
    _filled(session.annotations.path)
    sf.snapshot(name="s", revisions=(target,), project=session)
    held = sf.show_snapshot(name="s", project=session).manifest.revisions[0].content_id
    assert held in plan_gc(session, annotations=()).roots


@pytest.fixture
def chain(tmp_path: Path) -> Chain:
    return build_chain(tmp_path)


def _freeze(chain: Chain, annotations: AnnotationLog | None = None) -> ReplayArtefactFiles:
    return export_replay_artefact(
        chain.lineage,
        chain.raw,
        manifest=chain.manifest,
        catalog=chain.catalog,
        data_root=chain.data_root,
        reader=read_entry,
        freeze_dir=chain.freeze,
        annotations=annotations,
    )


def _emptied(chain: Chain) -> dict[str, bytes]:
    """Take the files out of the freeze directory.

    Args:
        chain (Chain): The chain that was frozen.

    Returns:
        dict[str, bytes]: Their bytes by name.
    """
    files = folder_bytes(chain.freeze)
    for name in files:
        (chain.freeze / name).unlink()
    return files


def test_the_replay_artefact_carries_the_log_and_replays_the_same(
    chain: Chain, tmp_path: Path
) -> None:
    log = AnnotationLog(path=tmp_path / "notes" / "annotations.jsonl")
    assert _freeze(chain).annotations is None
    without = _emptied(chain)
    assert sorted(without) == sorted([MANIFEST_FILE, CATALOG_FILE, STEP_LIST_FILE])
    assert _freeze(chain, log).annotations is None
    assert _emptied(chain) == without
    _filled(log.path)
    written = _freeze(chain, log)
    assert written.annotations == chain.freeze / ANNOTATIONS_FILE
    assert folder_bytes(chain.freeze) == {**without, ANNOTATIONS_FILE: log.path.read_bytes()}
    verdict = replay_frozen(chain.freeze, data_root=chain.data_root, reader=read_entry)
    assert isinstance(verdict, ReplaySame)


def test_the_replay_artefact_never_writes_over_a_log_nor_beside_a_foreign_one(
    chain: Chain, tmp_path: Path
) -> None:
    """An empty log is refused beside an old file too: it would pass for the log of this freeze."""
    planted = chain.freeze / ANNOTATIONS_FILE
    planted.write_bytes(b"mine")
    empty = AnnotationLog(path=tmp_path / "empty.jsonl")
    for log in (empty, _filled(tmp_path / "full.jsonl")):
        with pytest.raises(ReplayArtefactWriteError, match=r"annotations\.jsonl already exists"):
            _freeze(chain, log)
        assert folder_bytes(chain.freeze) == {ANNOTATIONS_FILE: b"mine"}
    assert _freeze(chain).annotations is None
    assert planted.read_bytes() == b"mine"


def test_a_log_that_cannot_be_written_leaves_no_part_of_the_replay_artefact(
    chain: Chain, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = replay_artefact.write_new_file

    def failing(path: Path, data: bytes) -> None:
        if path.name == ANNOTATIONS_FILE:
            raise OSError(errno.ENOSPC, "No space left on device")
        real(path, data)

    monkeypatch.setattr(replay_artefact, "write_new_file", failing)
    problem = "annotations.jsonl could not be written (No space left on device)"
    with pytest.raises(ReplayArtefactWriteError, match=re.escape(problem)):
        _freeze(chain, _filled(tmp_path / "log.jsonl"))
    assert folder_bytes(chain.freeze) == {}


def test_a_damaged_log_stops_each_export_and_leaves_nothing(
    bound: tuple[ProjectSession, str], chain: Chain
) -> None:
    session, target = bound
    log = _filled(session.annotations.path)
    log.path.write_bytes(log.path.read_bytes()[:-1])
    with pytest.raises(LogError, match="cut short"):
        sf.recipe_export(target=target, project=session)
    with pytest.raises(LogError, match="cut short"):
        sf.session_export(project=session)
    with pytest.raises(LogError, match="cut short"):
        sf.snapshot(name="s", revisions=(target,), project=session)
    assert not folder_of(session, "s").exists()
    with pytest.raises(LogError, match="cut short"):
        _freeze(chain, log)
    assert folder_bytes(chain.freeze) == {}
