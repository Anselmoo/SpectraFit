"""Append-only annotation and QC log: contract, QC state, staleness, damage reporting."""

import json
import os
import stat
import unicodedata
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from spectrafit.errors import SpectraFitError
from spectrafit.project import REGISTRY, ObjectStore, RawSignal, SourceFile, content_hash
from spectrafit.project import annotations as annotations_module
from spectrafit.project.annotations import (
    REASON_MISSING,
    Annotation,
    AnnotationKind,
    AnnotationLog,
    DecideQc,
    LogEntry,
    LogError,
    QcState,
    Retraction,
    WithdrawQc,
    annotations_for,
    qc_state,
    stale_annotations,
)
from spectrafit.project.approval import ApprovalGate, DryRun, HumanApproval, TokenApproval
from spectrafit.project.hashing import content_hash_of_body
from spectrafit.project.operation_log import Operation, OperationLog, operation_of
from spectrafit.project.operations import commit_step
from spectrafit.project.session import ProjectSession
from spectrafit.project.session_export import session_script
from spectrafit.project.tiers import (
    DerivedTable,
    ModelledResult,
    OperationRef,
    ParameterValue,
    PreparedSignal,
    ResultRow,
)
from spectrafit.project.undo import newest_in_effect
from spectrafit.schema import canonical_json, dump_envelope, parse_json, read_stored

T0 = datetime(2026, 11, 9, 10, 0, tzinfo=UTC)
TARGET = "sha256:" + "11" * 32
OTHER = "sha256:" + "22" * 32


def _note(text: str = "peak looks odd", *, target: str = TARGET, minute: int = 0) -> Annotation:
    return Annotation(
        target=target, author="morgan", created=T0 + timedelta(minutes=minute), text=text
    )


def _qc(state: QcState, *, target: str = TARGET, minute: int = 0) -> DecideQc:
    return DecideQc(
        target=target,
        state=state,
        author="morgan",
        created=T0 + timedelta(minutes=minute),
        reason=f"marked {state}",
    )


def _retract(entry: str, minute: int = 0) -> Retraction:
    return Retraction(entry=entry, author="morgan", created=T0 + timedelta(minutes=minute))


def _log(tmp_path: Path) -> AnnotationLog:
    return AnnotationLog(path=tmp_path / "log" / "annotations.jsonl")


def _operations(tmp_path: Path) -> OperationLog:
    return OperationLog(path=tmp_path / "operations.jsonl")


def _record(log: OperationLog, *steps: DecideQc | WithdrawQc) -> tuple[Operation, ...]:
    """Append QC steps to an operation log.

    Returns:
        tuple[Operation, ...]: Every line of the log afterwards.
    """
    for step in steps:
        log.append(origin="human", step=step)
    return log.entries()


def _withdraw(operation_id: int, minute: int = 0) -> WithdrawQc:
    return WithdrawQc(
        operation_id=operation_id, author="morgan", created=T0 + timedelta(minutes=minute)
    )


def test_append_returns_the_content_hash_and_writes_one_canonical_line(tmp_path: Path) -> None:
    log = _log(tmp_path)
    note = _note()
    entry_id = log.append(note)
    assert entry_id == content_hash(note)
    assert log.path.read_bytes() == dump_envelope(note) + b"\n"


def test_append_creates_parent_directories_and_keeps_earlier_bytes(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.append(_note("one"))
    before = log.path.read_bytes()
    log.append(_note("two"))
    after = log.path.read_bytes()
    assert after.startswith(before)
    assert after.count(b"\n") == 2


def test_read_returns_entries_in_order_with_one_based_lines(tmp_path: Path) -> None:
    log = _log(tmp_path)
    first = _note("one")
    second = _note("two", minute=1)
    ids = [log.append(first), log.append(second)]
    entries = log.read()
    assert [entry.id for entry in entries] == ids
    assert [entry.line for entry in entries] == [1, 2]
    assert entries[0].entry == first
    assert entries[1].entry == second
    assert isinstance(entries[0], LogEntry)


def test_read_of_empty_or_missing_file_is_empty(tmp_path: Path) -> None:
    log = _log(tmp_path)
    assert log.read() == ()
    log.path.parent.mkdir(parents=True)
    log.path.write_bytes(b"")
    assert log.read() == ()


def test_duplicate_append_raises_and_leaves_the_file_alone(tmp_path: Path) -> None:
    log = _log(tmp_path)
    note = _note()
    log.append(note)
    log.append(_note("another"))
    before = log.path.read_bytes()
    with pytest.raises(LogError, match="already in the log"):
        log.append(note)
    assert log.path.read_bytes() == before


def test_append_refuses_a_torn_log_and_leaves_it_unchanged(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.append(_note("one"))
    log.append(_note("two"))
    torn = log.path.read_bytes()[:-10]
    log.path.write_bytes(torn)
    with pytest.raises(LogError, match="does not end in a newline"):
        log.append(_note("three"))
    assert log.path.read_bytes() == torn


def test_retraction_must_name_an_annotation_in_the_log(tmp_path: Path) -> None:
    log = _log(tmp_path)
    note_id = log.append(_note())
    retraction_id = log.append(_retract(note_id))
    before = log.path.read_bytes()
    with pytest.raises(LogError, match="names no annotation"):
        log.append(_retract(OTHER))
    with pytest.raises(LogError, match="names no annotation"):
        log.append(_retract(retraction_id, minute=2))
    assert log.path.read_bytes() == before


def test_retraction_on_a_fresh_log_raises(tmp_path: Path) -> None:
    with pytest.raises(LogError, match="names no annotation"):
        _log(tmp_path).append(_retract(OTHER))


def test_retraction_check_reports_damage_in_the_existing_log(tmp_path: Path) -> None:
    log = _log(tmp_path)
    note_id = log.append(_note())
    with log.path.open("ab") as handle:
        handle.write(b"{}\n")
    with pytest.raises(LogError, match="line 2"):
        log.append(_retract(note_id))


def _appending_notes_changes_no_hash(tmp_path: Path, notes: int) -> None:
    """Append `notes` notes, record three QC decisions and check that the target is untouched.

    Args:
        tmp_path: The directory of the store and the log.
        notes: How many notes to append before the QC decisions.
    """
    store = ObjectStore(root=tmp_path / "store")
    doc = RawSignal(
        axis=[1.0, 2.0, 3.0],
        values=[0.1, 0.25, 0.5],
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="raw/a.dat", sha256="sha256:" + "11" * 32),
    )
    doc_id = store.put(doc)
    path = tmp_path / "store" / "objects" / doc_id[7:9] / f"{doc_id[7:]}.json"
    bytes_before = path.read_bytes()
    mtime_before = path.stat().st_mtime_ns
    hash_before = content_hash(doc)
    log = AnnotationLog(path=tmp_path / "annotations.jsonl")
    for index in range(notes):
        log.append(_note(f"note {index}", target=doc_id, minute=index))
    operations = _operations(tmp_path)
    states: tuple[QcState, ...] = ("passed", "failed", "superseded")
    assert qc_state(operations.entries(), doc_id) == "unchecked"
    for index, state in enumerate(states):
        lines = _record(operations, _qc(state, target=doc_id, minute=index))
        assert qc_state(lines, doc_id) == state
        assert content_hash(doc) == hash_before
        assert path.read_bytes() == bytes_before
    assert len(log.read()) == notes
    assert len(operations.entries()) == len(states)
    assert path.read_bytes() == bytes_before
    assert path.stat().st_mtime_ns == mtime_before
    assert content_hash(doc) == hash_before == doc_id
    assert content_hash(store.get(RawSignal, doc_id, REGISTRY).document) == doc_id


def test_fifty_annotations_change_no_hash(tmp_path: Path) -> None:
    _appending_notes_changes_no_hash(tmp_path, 50)


def _every_tier() -> tuple[RawSignal | PreparedSignal | ModelledResult | DerivedTable, ...]:
    parent = "sha256:" + "00" * 32
    operation = OperationRef(name="smooth", digest=parent)
    raw = RawSignal(
        axis=[1.0, 2.0],
        values=[3.0, 4.0],
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="raw/a.dat", sha256=TARGET),
    )
    prepared = PreparedSignal(
        parents=(parent,),
        axis=[1.0, 2.0],
        values=[3.0, 4.0],
        axis_unit="eV",
        value_unit="a.u.",
        operation=operation,
    )
    modelled = ModelledResult(
        parents=(parent,),
        parameters=(ParameterValue(name="center", value=7112.0, sigma=None, unit="eV"),),
        operation=operation,
    )
    derived = DerivedTable(
        parents=(parent,),
        rows=(
            ResultRow(
                quantity="edge", value=7112.0, sigma=0.05, unit="eV", status="ok", provenance=parent
            ),
        ),
        operation=operation,
    )
    return (raw, prepared, modelled, derived)


@pytest.mark.parametrize("doc", _every_tier(), ids=["L0", "L1", "L2", "L3"])
def test_changing_the_qc_state_keeps_the_content_hash_of_every_tier(
    tmp_path: Path, doc: RawSignal | PreparedSignal | ModelledResult | DerivedTable
) -> None:
    store = ObjectStore(root=tmp_path / "store")
    revision = store.put(doc)
    path = tmp_path / "store" / "objects" / revision[7:9] / f"{revision[7:]}.json"
    bytes_before = path.read_bytes()
    log = _operations(tmp_path)
    assert qc_state(log.entries(), revision) == "unchecked"
    states: tuple[QcState, ...] = ("passed", "failed", "superseded", "passed")
    for index, state in enumerate(states):
        assert qc_state(_record(log, _qc(state, target=revision, minute=index)), revision) == state
        assert path.read_bytes() == bytes_before
        assert content_hash(store.get(type(doc), revision, REGISTRY).document) == revision


def test_qc_state_is_unchecked_without_entries() -> None:
    assert qc_state((), TARGET) == "unchecked"


def test_qc_state_follows_the_latest_decision_for_the_target(tmp_path: Path) -> None:
    log = _operations(tmp_path)
    lines = _record(log, _qc("passed"), _qc("failed", target=OTHER, minute=1))
    assert qc_state(lines, TARGET) == "passed"
    lines = _record(log, _qc("superseded", minute=2))
    assert qc_state(lines, TARGET) == "superseded"
    assert qc_state(lines, OTHER) == "failed"


def test_qc_state_falls_back_after_a_withdrawal(tmp_path: Path) -> None:
    log = _operations(tmp_path)
    assert qc_state(_record(log, _qc("passed"), _qc("failed", minute=1)), TARGET) == "failed"
    assert qc_state(_record(log, _withdraw(2, minute=2)), TARGET) == "passed"
    assert qc_state(_record(log, _withdraw(1, minute=3)), TARGET) == "unchecked"


def test_annotations_for_skips_retracted_and_other_targets(tmp_path: Path) -> None:
    log = _log(tmp_path)
    first = _note("first")
    second = _note("second", minute=1)
    gone = _note("gone", minute=2)
    log.append(first)
    log.append(_note("elsewhere", target=OTHER))
    log.append(second)
    gone_id = log.append(gone)
    log.append(_retract(gone_id))
    assert annotations_for(log.read(), TARGET) == (first, second)
    assert annotations_for((), TARGET) == ()


def test_stale_annotations_are_those_whose_target_left_the_live_set(tmp_path: Path) -> None:
    log = _log(tmp_path)
    live_note = _note("live")
    stale_note = _note("stale", target=OTHER)
    retracted = _note("retracted stale", target=OTHER, minute=1)
    log.append(live_note)
    log.append(stale_note)
    retracted_id = log.append(retracted)
    log.append(_retract(retracted_id))
    entries = log.read()
    assert stale_annotations(entries, frozenset({TARGET})) == (stale_note,)
    assert stale_annotations(entries, frozenset({TARGET, OTHER})) == ()
    assert stale_annotations(entries, frozenset()) == (live_note, stale_note)


def test_composed_and_decomposed_text_stay_two_distinct_byte_preserved_entries(
    tmp_path: Path,
) -> None:
    composed = unicodedata.normalize("NFC", "café")
    decomposed = unicodedata.normalize("NFD", "café")
    assert composed != decomposed
    log = _log(tmp_path)
    first = log.append(_note(composed))
    second = log.append(_note(decomposed))
    assert first != second
    entries = log.read()
    texts = [entry.entry.text for entry in entries if isinstance(entry.entry, Annotation)]
    assert texts == [composed, decomposed]
    assert texts[0].encode() != texts[1].encode()
    assert "café".encode() in log.path.read_bytes()


def test_naive_datetime_is_rejected() -> None:
    with pytest.raises(ValidationError, match="timezone"):
        Annotation(target=TARGET, author="a", created=datetime(2026, 11, 9, 10, 0), text="t")  # noqa: DTZ001
    with pytest.raises(ValidationError, match="timezone"):
        Retraction(entry=TARGET, author="a", created=datetime(2026, 11, 9, 10, 0))  # noqa: DTZ001


def test_non_utc_offset_round_trips_byte_identically(tmp_path: Path) -> None:
    log = _log(tmp_path)
    plus = datetime(2026, 11, 9, 10, 0, 0, 123456, tzinfo=timezone(timedelta(hours=2)))
    minus = datetime(2026, 11, 9, 10, 0, tzinfo=timezone(timedelta(hours=-5, minutes=-30)))
    notes = [
        Annotation(target=TARGET, author="a", created=plus, text="t"),
        Annotation(target=TARGET, author="a", created=minus, text="t"),
    ]
    for note in notes:
        log.append(note)
    lines = log.path.read_bytes().splitlines()
    assert b'"created":"2026-11-09T10:00:00.123456+02:00"' in lines[0]
    assert b'"created":"2026-11-09T10:00:00-05:30"' in lines[1]
    entries = log.read()
    for entry, note, line in zip(entries, notes, lines, strict=True):
        assert entry.entry == note
        assert dump_envelope(note) == line
        assert entry.entry.created.utcoffset() == note.created.utcoffset()


def test_same_instant_in_two_offsets_gives_two_ids() -> None:
    utc = Annotation(target=TARGET, author="a", created=T0, text="t")
    plus = Annotation(
        target=TARGET,
        author="a",
        created=T0.astimezone(timezone(timedelta(hours=2))),
        text="t",
    )
    assert utc.created == plus.created
    assert content_hash(utc) != content_hash(plus)


def test_log_models_are_frozen(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.append(_note())
    with pytest.raises(ValidationError):
        log.path = tmp_path / "other"  # ty: ignore[invalid-assignment]
    with pytest.raises(ValidationError):
        log.read()[0].line = 5  # ty: ignore[invalid-assignment]


def test_log_path_is_made_absolute(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    log = AnnotationLog(path=Path("a.jsonl"))
    assert log.path == tmp_path / "a.jsonl"


def test_append_writes_through_a_short_write_loop_and_fsyncs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    real_write = os.write
    real_fsync = os.fsync
    chunks: list[int] = []
    synced: list[int] = []

    def one_byte(descriptor: int, data: bytes | memoryview) -> int:
        chunks.append(1)
        return real_write(descriptor, bytes(data[:1]))

    def record(descriptor: int) -> None:
        synced.append(descriptor)
        real_fsync(descriptor)

    monkeypatch.setattr(annotations_module.os, "write", one_byte)
    monkeypatch.setattr(annotations_module.os, "fsync", record)
    log = _log(tmp_path)
    note = _note()
    log.append(note)
    assert log.path.read_bytes() == dump_envelope(note) + b"\n"
    assert len(chunks) == len(dump_envelope(note)) + 1
    assert len(synced) == 1


# --- damage reporting --------------------------------------------------------------------


def _three(tmp_path: Path) -> tuple[AnnotationLog, list[bytes]]:
    log = _log(tmp_path)
    for index in range(3):
        log.append(_note(f"note {index}", minute=index))
    return log, log.path.read_bytes().split(b"\n")[:3]


def test_truncated_line_reported(tmp_path: Path) -> None:
    log, lines = _three(tmp_path)
    log.path.write_bytes(b"\n".join([lines[0], lines[1], lines[2][:-7]]))
    with pytest.raises(LogError, match="line 3") as info:
        log.read()
    assert "newline" in str(info.value)


def test_truncated_line_with_newline_reported_with_cause(tmp_path: Path) -> None:
    log, lines = _three(tmp_path)
    log.path.write_bytes(b"\n".join([lines[0], lines[1][:-7], lines[2], b""]))
    with pytest.raises(LogError, match="line 2") as info:
        log.read()
    assert isinstance(info.value.__cause__, ValueError)


def test_empty_middle_line_reported(tmp_path: Path) -> None:
    log, lines = _three(tmp_path)
    log.path.write_bytes(b"\n".join([lines[0], b"", lines[2], b""]))
    with pytest.raises(LogError, match="line 2") as info:
        log.read()
    assert info.value.__cause__ is not None


def test_bad_utf8_line_reported(tmp_path: Path) -> None:
    log, lines = _three(tmp_path)
    log.path.write_bytes(b"\n".join([lines[0], lines[1], b"\xff\xfe", b""]))
    with pytest.raises(LogError, match="line 3"):
        log.read()


def test_non_canonical_line_reported(tmp_path: Path) -> None:
    log, lines = _three(tmp_path)
    envelope = parse_json(lines[1])
    pretty = canonical_json(envelope).replace(b'{"body":', b'{ "body":', 1)
    log.path.write_bytes(b"\n".join([lines[0], pretty, lines[2], b""]))
    with pytest.raises(LogError, match=r"line 2.*canonical"):
        log.read()


def test_not_an_envelope_line_reported(tmp_path: Path) -> None:
    log, lines = _three(tmp_path)
    log.path.write_bytes(b"\n".join([lines[0], b"[1]", lines[2], b""]))
    with pytest.raises(LogError, match=r"line 2.*envelope") as info:
        log.read()
    assert info.value.__cause__ is not None


def test_unknown_doc_type_line_reported(tmp_path: Path) -> None:
    log, lines = _three(tmp_path)
    foreign = dump_envelope(
        RawSignal(
            axis=[1.0, 2.0],
            values=[1.0, 2.0],
            axis_unit="eV",
            value_unit="a.u.",
            source=SourceFile(path="raw/a.dat", sha256=TARGET),
        )
    )
    log.path.write_bytes(b"\n".join([lines[0], lines[1], foreign, b""]))
    with pytest.raises(LogError, match=r"line 3.*raw_signal"):
        log.read()


def test_invalid_body_line_reported_with_cause(tmp_path: Path) -> None:
    log, lines = _three(tmp_path)
    envelope = parse_json(lines[0])
    assert isinstance(envelope, dict)
    body = envelope["body"]
    assert isinstance(body, dict)
    body["target"] = "not-a-hash"
    log.path.write_bytes(b"\n".join([canonical_json(envelope), lines[1], lines[2], b""]))
    with pytest.raises(LogError, match="line 1") as info:
        log.read()
    assert info.value.__cause__ is not None


def test_future_addition_line_is_read_and_unknown_keys_are_dropped(tmp_path: Path) -> None:
    log, lines = _three(tmp_path)
    envelope = parse_json(lines[0])
    assert isinstance(envelope, dict)
    body = envelope["body"]
    assert isinstance(body, dict)
    body["extra_flag"] = True
    envelope["schema_version"] = "1-0-2"
    newer = canonical_json(envelope)
    log.path.write_bytes(b"\n".join([newer, lines[1], lines[2], b""]))
    entries = log.read()
    assert entries[0].entry == _note("note 0", minute=0)
    assert entries[0].id == content_hash_of_body("annotation", 1, body)
    assert entries[0].id != content_hash(entries[0].entry)
    stored = read_stored(Annotation, newer, REGISTRY, entries[0].id)
    assert stored.extensions == {"/extra_flag": True}


def test_future_revision_line_is_refused_with_its_line_number(tmp_path: Path) -> None:
    # a newer REVISION may change how known fields are read, so the log does not guess
    log, lines = _three(tmp_path)
    envelope = parse_json(lines[1])
    assert isinstance(envelope, dict)
    envelope["schema_version"] = "1-1-0"
    log.path.write_bytes(b"\n".join([lines[0], canonical_json(envelope), lines[2], b""]))
    with pytest.raises(LogError, match="line 2") as info:
        log.read()
    assert "the stored REVISION is newer" in str(info.value)


# --- mutation-only cases ----------------------------------------------


def test_torn_log_message_is_exact(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.append(_note("one"))
    log.path.write_bytes(log.path.read_bytes()[:-10])
    with pytest.raises(LogError) as caught:
        log.append(_note("two"))
    assert str(caught.value) == (
        "annotations.jsonl: the log does not end in a newline, an earlier append was cut "
        "short. Next step: repair the last line of the log before reading or adding to it."
    )


def test_append_creates_every_missing_parent_directory(tmp_path: Path) -> None:
    log = AnnotationLog(path=tmp_path / "one" / "two" / "annotations.jsonl")
    note = _note()
    log.append(note)
    assert log.path.read_bytes() == dump_envelope(note) + b"\n"


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_new_log_file_honours_the_umask_with_mode_0666(tmp_path: Path) -> None:
    old = os.umask(0o022)
    try:
        log = _log(tmp_path)
        log.append(_note())
    finally:
        os.umask(old)
    assert stat.S_IMODE(log.path.stat().st_mode) == 0o644


def test_non_canonical_line_cause_is_exact(tmp_path: Path) -> None:
    log, lines = _three(tmp_path)
    envelope = parse_json(lines[1])
    pretty = canonical_json(envelope).replace(b'{"body":', b'{ "body":', 1)
    log.path.write_bytes(b"\n".join([lines[0], pretty, lines[2], b""]))
    with pytest.raises(LogError) as info:
        log.read()
    assert str(info.value) == (
        "annotations.jsonl: line 2: not canonical: the bytes differ from the RFC 8785 form. "
        "Next step: repair line 2 of the log, or restore the log from a backup."
    )


def _of_kind(kind: AnnotationKind, reason: str | None = None) -> Annotation:
    return Annotation(
        target=TARGET, author="morgan", created=T0, text="two sites", kind=kind, reason=reason
    )


@pytest.mark.parametrize(
    ("kind", "reason"),
    [("note", None), ("note", "seen twice"), ("not_pursued", "one site fits as well")]
    + [(kind, None) for kind in ("lab.wave_note", "my-lab.wave", "a.b")],
)
def test_every_annotation_kind_is_stored_and_read_back(
    tmp_path: Path, kind: AnnotationKind, reason: str | None
) -> None:
    log = _log(tmp_path)
    note = _of_kind(kind, reason)
    log.append(note)
    (read,) = log.read()
    assert read.entry == note
    assert (b'"kind":"%b"' % kind.encode() in log.path.read_bytes()) == (kind != "note")


@pytest.mark.parametrize(
    "kind",
    ["", "not_persued", "Note", "lab", ".wave", "lab.", "lab.a.b", "Lab.wave", "a." + "b" * 63],
)
def test_a_kind_that_is_neither_ours_nor_a_plugins_is_refused(kind: str) -> None:
    with pytest.raises(ValidationError, match="kind"):
        _of_kind(kind, "why")


def test_a_plugin_kind_has_at_most_64_characters() -> None:
    assert _of_kind("a." + "b" * 62).kind == "a." + "b" * 62


@pytest.mark.parametrize("reason", [None, "", " ", "\n\t"])
def test_not_pursued_without_a_reason_is_refused(tmp_path: Path, reason: str | None) -> None:
    """By the model, and by the log for a copy, which skips the checks of the model."""
    with pytest.raises(ValidationError) as caught:
        _of_kind("not_pursued", reason)
    assert [error["type"] for error in caught.value.errors()] == [REASON_MISSING]

    log = _log(tmp_path)
    unchecked = _of_kind("not_pursued", "why").model_copy(update={"reason": reason})
    with pytest.raises(LogError, match="a not_pursued annotation needs a reason"):
        log.append(unchecked)
    assert not log.path.exists()


@pytest.mark.parametrize("kind", ["note", "lab.wave"])
def test_a_blank_reason_is_refused_for_every_kind(kind: AnnotationKind) -> None:
    with pytest.raises(ValidationError, match="needs a reason"):
        _of_kind(kind, " ")


def test_a_stored_not_pursued_line_without_its_reason_is_refused(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.append(_of_kind("not_pursued", "why"))
    log.path.write_bytes(log.path.read_bytes().replace(b'"reason":"why",', b""))
    with pytest.raises(LogError, match=r"line 1.*needs a reason"):
        log.read()


def test_a_plain_note_keeps_its_id_and_an_older_line_reads_as_a_note(tmp_path: Path) -> None:
    """The two fields are optional, so a note written before them has the same content id."""
    log = _log(tmp_path)
    note_id = log.append(_note())
    log.path.write_bytes(log.path.read_bytes().replace(b'"1-0-1"', b'"1-0-0"'))
    (read,) = log.read()
    assert (read.id, read.entry) == (note_id, _note())
    assert isinstance(read.entry, Annotation)
    assert (read.entry.kind, read.entry.reason) == ("note", None)


@pytest.mark.structural
def test_append_is_the_only_public_method_that_writes_the_log() -> None:
    """A method that rewrites or deletes entries fails here before it has a caller."""
    public = {
        name
        for name, member in vars(AnnotationLog).items()
        if callable(member) and not name.startswith("_")
    }
    assert public == {"append", "read"}


def test_no_entry_is_rewritten_or_deleted_and_a_withdrawal_is_a_new_entry(tmp_path: Path) -> None:
    """Every way the log offers to touch an entry again is refused or adds a line.

    An entry given back unchanged, in another text or as the entry read from the log never
    replaces the line that is there.
    """
    log = _log(tmp_path)
    note = _note()
    note_id = log.append(note)
    before = log.path.read_bytes()
    with pytest.raises(LogError, match="already in the log"):
        log.append(log.read()[0].entry)
    assert log.path.read_bytes() == before

    changed = note.model_copy(update={"text": "changed"})
    log.append(changed)
    log.append(_retract(note_id))
    after = log.path.read_bytes()
    assert after.startswith(before)
    assert after.count(b"\n") == 3
    assert log.read()[0].entry == note
    assert annotations_for(log.read(), TARGET) == (changed,)


def _stored_signal(project: ProjectSession) -> str:
    return project.store.put(_every_tier()[0])


def _commit(project: ProjectSession, step: DecideQc | WithdrawQc) -> int:
    outcome = commit_step(
        step,
        approval=HumanApproval(preview_digest=None),
        project=project,
        gate=None,
        door="library",
    )
    assert outcome.operation_id is not None
    return outcome.operation_id


def test_a_qc_decision_is_committed_as_an_operation_and_never_as_a_note(
    mcp_project: ProjectSession,
) -> None:
    revision = _stored_signal(mcp_project)
    stored = mcp_project.store.object_path(revision).read_bytes()
    decision = _qc("failed", target=revision)
    assert _commit(mcp_project, decision) == 1
    (line,) = mcp_project.operations.entries()
    assert (line.kind, line.origin, line.result_ids) == ("decide_qc", "human", ())
    assert DecideQc.model_validate_json(line.parameters_json) == decision
    assert not mcp_project.annotations.path.exists()
    assert qc_state(mcp_project.operations.entries(), revision) == "failed"

    before = mcp_project.operations.path.read_bytes()
    assert _commit(mcp_project, _withdraw(1)) == 2
    assert mcp_project.operations.path.read_bytes().startswith(before)
    assert qc_state(mcp_project.operations.entries(), revision) == "unchecked"
    assert mcp_project.store.object_path(revision).read_bytes() == stored


def test_the_annotation_log_neither_takes_nor_reads_a_qc_decision(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.append(_note())
    body = {
        "author": "a",
        "created": "2026-11-09T10:00:00Z",
        "reason": "glitch",
        "state": "failed",
        "target": TARGET,
    }
    old = {"body": body, "doc_type": "qc_decision", "schema_version": "1-0-0"}
    with log.path.open("ab") as handle:
        handle.write(json.dumps(old, sort_keys=True, separators=(",", ":")).encode() + b"\n")
    with pytest.raises(LogError, match="line 2: a QC decision is no log entry but an Operation"):
        log.read()


@pytest.mark.parametrize("named", [1, 2, 4, 9])
def test_only_a_decision_in_force_can_be_withdrawn(mcp_project: ProjectSession, named: int) -> None:
    """The log: 1 decision (withdrawn by 2), 3 decision in force; 4 and 9 do not exist."""
    revision = _stored_signal(mcp_project)
    _commit(mcp_project, _qc("failed", target=revision))
    _commit(mcp_project, _withdraw(1))
    _commit(mcp_project, _qc("passed", target=revision))
    before = mcp_project.operations.path.read_bytes()
    with pytest.raises(LogError, match=f"operation {named} is no QC decision in force"):
        _commit(mcp_project, _withdraw(named))
    assert mcp_project.operations.path.read_bytes() == before
    assert _commit(mcp_project, _withdraw(3)) == 4


def test_a_decision_on_an_unknown_revision_is_not_recorded(mcp_project: ProjectSession) -> None:
    with pytest.raises(SpectraFitError):
        _commit(mcp_project, _qc("passed", target=OTHER))
    assert mcp_project.operations.entries() == ()


@pytest.mark.parametrize("withdraws", [False, True])
def test_an_agent_records_no_qc_decision(mcp_project: ProjectSession, *, withdraws: bool) -> None:
    """The steps need no proposal, so a token would otherwise be enough at MCP."""
    decision = _qc("passed", target=_stored_signal(mcp_project))
    _commit(mcp_project, decision)
    step = _withdraw(1) if withdraws else decision
    gate = ApprovalGate(agent_commits=True)
    dry = commit_step(step, approval=DryRun(), project=mcp_project, gate=gate, door="mcp")
    assert dry.confirm_token is not None
    token = TokenApproval(value=dry.confirm_token)
    with pytest.raises(LogError, match="made by a person"):
        commit_step(step, approval=token, project=mcp_project, gate=gate, door="mcp")
    assert len(mcp_project.operations.entries()) == 1


def test_a_damaged_qc_line_gives_no_state(tmp_path: Path) -> None:
    (line,) = _record(_operations(tmp_path), _qc("failed"))
    damaged = line.model_copy(update={"parameters_json": "{}"})
    with pytest.raises(LogError, match="line 1 holds no valid decide_qc"):
        qc_state((damaged,), TARGET)


def test_the_session_script_names_the_qc_lines_it_leaves_out(tmp_path: Path) -> None:
    script = session_script(_record(_operations(tmp_path), _qc("failed"), _withdraw(1)))
    assert "# operation 1 (decide_qc) is left out" in script
    assert "# operation 2 (withdraw_qc) is left out" in script


def test_an_undo_passes_over_a_qc_decision(mcp_project: ProjectSession) -> None:
    _commit(mcp_project, _qc("passed", target=_stored_signal(mcp_project)))
    assert newest_in_effect(mcp_project.operations.entries()) is None


type _Move = tuple[QcState | None, int]
"""A decision with its state, or None: withdraw one of the decisions in force; and a pick."""


@given(
    moves=st.lists(
        st.tuples(
            st.sampled_from([None, "unchecked", "passed", "failed", "superseded"]),
            st.integers(min_value=0, max_value=20),
        ),
        max_size=12,
    )
)
def test_the_qc_state_is_the_last_decision_in_force(moves: list[_Move]) -> None:
    """Against a naive model: a list of the decisions, from which a withdrawal takes one out."""
    targets = (TARGET, OTHER)
    in_force: list[tuple[int, str, QcState]] = []
    lines: list[Operation] = []
    for state, pick in moves:
        position = len(lines) + 1
        if state is not None:
            target = targets[pick % 2]
            step: DecideQc | WithdrawQc = _qc(state, target=target)
            in_force.append((position, target, state))
        elif in_force:
            step = _withdraw(in_force.pop(pick % len(in_force))[0])
        else:
            continue
        lines.append(operation_of(step, operation_id=position, origin="human"))
    for target in targets:
        states = [state for _, decided, state in in_force if decided == target]
        assert qc_state(lines, target) == (states[-1] if states else "unchecked")


def test_withdrawing_a_decision_that_is_not_in_force_changes_nothing(tmp_path: Path) -> None:
    """A second withdrawal, or one of a line that is no decision, leaves the state as it is."""
    lines = _record(_operations(tmp_path), _qc("failed"), _withdraw(7), _withdraw(7, minute=1))
    assert qc_state(lines, TARGET) == "failed"


def test_refused_qc_steps_say_how_to_go_on(mcp_project: ProjectSession, tmp_path: Path) -> None:
    decision = _qc("passed", target=_stored_signal(mcp_project))
    gate = ApprovalGate(agent_commits=True)
    dry = commit_step(decision, approval=DryRun(), project=mcp_project, gate=gate, door="mcp")
    assert dry.confirm_token is not None
    token = TokenApproval(value=dry.confirm_token)
    with pytest.raises(LogError) as agent:
        commit_step(decision, approval=token, project=mcp_project, gate=gate, door="mcp")
    (line,) = _record(_operations(tmp_path), _qc("failed"))
    with pytest.raises(LogError) as damaged:
        qc_state((line.model_copy(update={"parameters_json": "{}"}),), TARGET)

    assert (agent.value.problem, agent.value.next_step) == (
        "a QC decision is made by a person",
        "ask the user to record it",
    )
    assert damaged.value.next_step == "restore the log from version control"
