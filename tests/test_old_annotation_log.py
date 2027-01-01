"""A log that cannot be read whole takes no entry, and init names the lines that stop it.

A project of an older version may hold ``qc_decision`` lines in its annotation log. No version reads
that type now: the line is refused and never migrated, so `AnnotationLog.append` refuses too and
`init_project` names the file and the line. Nothing in the log is rewritten.
"""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import pytest

from spectrafit.errors import LogError
from spectrafit.project.annotations import Annotation, AnnotationLog, Retraction
from spectrafit.project.gc import plan_gc
from spectrafit.project.session import (
    ANNOTATIONS_FILE,
    MANIFEST,
    STATE_FOLDER,
    ProjectBindingError,
    init_project,
    open_project,
)
from spectrafit.schema import dump_envelope
from spectrafit.steps.paths import PathPolicy

_TARGET: Final = "sha256:" + "11" * 32
_NOTE: Final = Annotation(
    target=_TARGET, author="a", created=datetime(2026, 11, 9, tzinfo=UTC), text="odd"
)
_LATER: Final = _NOTE.model_copy(update={"text": "later"})
_NOTE_LINE: Final = dump_envelope(_NOTE)


def _line(doc_type: str = "qc_decision", version: str = "1-0-0", **body: str) -> bytes:
    values = {"author": "a", "created": "2026-11-09T10:00:00Z", "target": _TARGET, **body}
    line = {"body": values, "doc_type": doc_type, "schema_version": version}
    return json.dumps(line, sort_keys=True, separators=(",", ":")).encode()


_QC: Final = _line(state="failed", reason="glitch")


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        (_QC, "a QC decision is no log entry"),
        (b"{", "line 2"),
        (b"", "line 2"),
        (b" " + dump_envelope(_LATER), "not canonical"),
        (_line("signal"), "is not a log entry type"),
        (_line("annotation", "1-9-0", text="x"), "newer"),
    ],
    ids=["qc-decision", "no-json", "empty", "not-canonical", "other-type", "newer-revision"],
)
def test_a_log_that_cannot_be_read_takes_no_entry(
    tmp_path: Path, line: bytes, problem: str
) -> None:
    log = AnnotationLog(path=tmp_path / "log.jsonl")
    damaged = _NOTE_LINE + b"\n" + line + b"\n"
    log.path.write_bytes(damaged)
    for entry in (_LATER, _NOTE):
        with pytest.raises(LogError, match=problem) as refused:
            log.append(entry)
        assert "line 2" in refused.value.problem
    assert log.path.read_bytes() == damaged


def test_a_log_that_reads_takes_a_note_and_its_retraction(tmp_path: Path) -> None:
    log = AnnotationLog(path=tmp_path / "log.jsonl")
    first = log.append(_NOTE)
    log.append(Retraction(entry=first, author="a", created=_NOTE.created))
    log.append(_LATER)
    assert [logged.line for logged in log.read()] == [1, 2, 3]


def _alpha(root: Path, *lines: bytes) -> Path:
    """Make a project without a manifest, as an older version left it, with an annotation log.

    Args:
        root (Path): The project folder.
        *lines (bytes): The lines of the log.

    Returns:
        Path: The log.
    """
    init_project(root)
    (root / STATE_FOLDER / MANIFEST).unlink()
    log = root / STATE_FOLDER / ANNOTATIONS_FILE
    log.write_bytes(b"".join(line + b"\n" for line in lines))
    return log


def test_init_names_the_file_and_every_line_of_an_old_qc_decision(tmp_path: Path) -> None:
    log = _alpha(tmp_path, _NOTE_LINE, _QC, dump_envelope(_LATER), _QC)
    before = log.read_bytes()
    with pytest.raises(ProjectBindingError) as refused:
        init_project(tmp_path)
    assert f"{STATE_FOLDER}/{ANNOTATIONS_FILE}" in refused.value.problem
    assert "lines 2, 4" in refused.value.problem
    assert "converted" in refused.value.problem
    assert "DecideQc" in refused.value.next_step
    assert log.read_bytes() == before


def test_the_project_is_converted_and_its_next_step_leads_out(tmp_path: Path) -> None:
    """The decision is recorded in the converted project, then the line goes by hand."""
    log = _alpha(tmp_path, _NOTE_LINE, _QC)
    for _ in range(2):  # init says it again until the log is repaired
        with pytest.raises(ProjectBindingError, match="line 2 "):
            init_project(tmp_path)
    session = open_project(tmp_path, policy=PathPolicy.STRICT)
    with pytest.raises(LogError, match=r"line 2: .*DecideQc, keep a copy .* remove line 2 from it"):
        session.annotations.read()
    log.write_bytes(_NOTE_LINE + b"\n")
    init_project(tmp_path)
    session.annotations.append(_LATER)
    assert len(session.annotations.read()) == 2
    plan_gc(session, annotations=())


@pytest.mark.parametrize(
    "lines",
    [
        (),
        (_NOTE_LINE,),
        (dump_envelope(_NOTE.model_copy(update={"text": '"doc_type":"qc_decision"'})),),
        (b'{"doc_type":"qc_decision"',),
    ],
    ids=["empty", "note", "note-that-quotes-the-type", "damaged"],
)
def test_init_is_silent_about_any_other_log(tmp_path: Path, lines: tuple[bytes, ...]) -> None:
    log = _alpha(tmp_path, *lines)
    before = log.read_bytes()
    init_project(tmp_path)
    open_project(tmp_path, policy=PathPolicy.STRICT)
    assert log.read_bytes() == before


@pytest.mark.parametrize("make", [Path.unlink, lambda path: path.write_bytes(_NOTE_LINE)])
def test_init_passes_without_a_log_and_with_one_that_was_cut_short(
    tmp_path: Path, make: Callable[[Path], object]
) -> None:
    make(_alpha(tmp_path, _NOTE_LINE))
    init_project(tmp_path)
