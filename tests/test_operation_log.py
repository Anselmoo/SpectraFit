"""The operation log of a bound project is a JSON Lines file."""

import json
import logging
import os
import stat
from pathlib import Path
from typing import ClassVar, Final, Literal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ValidationError

from spectrafit.errors import LogError, LogWriteError
from spectrafit.project import operations
from spectrafit.project.hashing import plan_hash
from spectrafit.project.identities import new_run_id
from spectrafit.project.operation_log import (
    OPERATION_LOG_FORMAT,
    Operation,
    OperationLog,
    operation_of,
    recording_question,
)
from spectrafit.schema import canonical_json
from spectrafit.steps import Step, Unit
from spectrafit.steps.files import PlannedFile


class _Out(BaseModel):
    value: int


class _Scale(Step):
    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "scale_for_log"
    summary: ClassVar[str] = "A test step."
    output_model: ClassVar[type[BaseModel]] = _Out

    factor: int = 2


@pytest.fixture
def log(tmp_path: Path) -> OperationLog:
    folder = tmp_path / ".spectrafit"
    folder.mkdir()
    return OperationLog(path=folder / "operations.jsonl")


def test_an_operation_records_the_step_as_given() -> None:
    step = _Scale(factor=3)
    run_id = new_run_id()
    entry = operation_of(step, operation_id=4, origin="human", run_id=run_id)
    assert entry == Operation(
        operation_id=4,
        origin="human",
        kind="scale_for_log",
        plan_hash=plan_hash(step),
        parameters_json=canonical_json({"factor": 3}).decode(),
        run_id=run_id,
    )
    assert entry.format == OPERATION_LOG_FORMAT == 7
    assert (entry.author, entry.door, entry.result_ids) == (None, None, ())
    assert entry.records_results


def test_a_format_1_line_still_reads(tmp_path: Path) -> None:
    log = OperationLog(path=tmp_path / "operations.jsonl")
    old = (
        b'{"format":1,"operation_id":1,"origin":"human","kind":"k","plan_hash":"sha256:'
        + b"0" * 64
        + b'","parameters_json":"{}","run_id":null}\n'
    )
    log.path.write_bytes(old)
    (entry,) = log.entries()
    assert (entry.format, entry.author, entry.door, entry.result_ids) == (1, None, None, ())
    assert not entry.records_results


def test_an_operation_without_a_run_has_none() -> None:
    assert operation_of(_Scale(), operation_id=1, origin="agent").run_id is None


def test_an_operation_id_starts_at_one() -> None:
    with pytest.raises(ValidationError):
        operation_of(_Scale(), operation_id=0, origin="agent")


def test_the_log_writes_one_line_per_operation_with_its_position(log: OperationLog) -> None:
    first = log.append(origin="agent", step=_Scale())
    second = log.append(origin="human", step=_Scale(factor=5))
    assert (first.operation_id, second.operation_id) == (1, 2)
    assert log.entries() == (first, second)
    lines = log.path.read_bytes().splitlines()
    assert [json.loads(line)["format"] for line in lines] == [7, 7]
    assert json.loads(lines[1]) == second.model_dump(mode="json")


def test_a_missing_log_has_no_entries(log: OperationLog) -> None:
    assert log.entries() == ()


def test_the_run_id_of_a_project_commit_is_kept(log: OperationLog) -> None:
    run_id = new_run_id()
    entry = log.append(origin="human", step=_Scale(), run_id=run_id)
    assert entry.run_id == run_id
    assert log.entries()[0].run_id == run_id


def test_a_torn_last_line_is_cut_and_its_position_reused(log: OperationLog) -> None:
    log.append(origin="agent", step=_Scale())
    with log.path.open("ab") as handle:
        handle.write(b'{"format":1,"operation_id":2,"ori')
    assert len(log.entries()) == 1
    entry = log.append(origin="agent", step=_Scale())
    assert entry.operation_id == 2
    assert [e.operation_id for e in log.entries()] == [1, 2]


def test_the_log_tells_whether_its_last_line_is_torn(log: OperationLog) -> None:
    assert not log.has_torn_last_line()
    log.append(origin="agent", step=_Scale())
    assert not log.has_torn_last_line()
    log.path.write_bytes(log.path.read_bytes().rstrip(b"\n"))
    assert not log.has_torn_last_line()
    with log.path.open("ab") as handle:
        handle.write(b'\n{"format":1,"operation_id":2,"ori')
    assert log.has_torn_last_line()


def test_a_whole_last_line_without_newline_counts(log: OperationLog) -> None:
    first = log.append(origin="agent", step=_Scale())
    log.path.write_bytes(log.path.read_bytes().rstrip(b"\n"))
    assert log.entries() == (first,)
    assert log.append(origin="agent", step=_Scale()).operation_id == 2


def test_a_bad_whole_line_names_its_number(log: OperationLog) -> None:
    log.append(origin="agent", step=_Scale())
    with log.path.open("ab") as handle:
        handle.write(b"{not json}\n")
    with pytest.raises(LogError) as caught:
        log.entries()
    assert str(caught.value) == (
        "operation log line 2 is not a valid entry. "
        "Next step: restore the log from version control."
    )


def test_a_planted_link_is_never_followed(log: OperationLog, tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.jsonl"
    target.write_bytes(b"")
    log.path.symlink_to(target)
    with pytest.raises(LogWriteError, match=r"operation log operations\.jsonl is a symbolic link"):
        log.append(origin="agent", step=_Scale())
    assert target.read_bytes() == b""


def test_a_hard_linked_log_is_refused(log: OperationLog, tmp_path: Path) -> None:
    log.append(origin="agent", step=_Scale())
    os.link(log.path, tmp_path / "copy.jsonl")
    with pytest.raises(LogWriteError, match="is not a plain file of its own"):
        log.append(origin="agent", step=_Scale())


def test_a_linked_folder_is_refused(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / ".spectrafit").symlink_to(real)
    log = OperationLog(path=tmp_path / ".spectrafit" / "operations.jsonl")
    with pytest.raises(
        LogWriteError, match=r"the folder of operation log operations\.jsonl is a symb"
    ):
        log.append(origin="agent", step=_Scale())
    assert list(real.iterdir()) == []


def test_no_in_memory_log_is_left_and_the_runner_names_the_same_operation() -> None:
    assert not hasattr(operations, "OperationLog")
    assert operations.Operation is Operation


@given(factors=st.lists(st.integers(min_value=-5, max_value=5), max_size=12))
@settings(deadline=None, max_examples=30)
def test_ids_are_the_positions_one_to_n_and_read_back_in_order(
    tmp_path_factory: pytest.TempPathFactory, factors: list[int]
) -> None:
    folder = tmp_path_factory.mktemp("ops") / ".spectrafit"
    folder.mkdir()
    log = OperationLog(path=folder / "operations.jsonl")
    written = [log.append(origin="agent", step=_Scale(factor=f)) for f in factors]
    assert [entry.operation_id for entry in written] == list(range(1, len(factors) + 1))
    assert log.entries() == tuple(written)
    assert OperationLog(path=log.path).entries() == tuple(written)


def test_the_log_file_is_created_with_mode_666_less_the_umask(log: OperationLog) -> None:
    old = os.umask(0o022)
    try:
        log.append(origin="agent", step=_Scale())
    finally:
        os.umask(old)
    assert stat.S_IMODE(log.path.stat().st_mode) == 0o644


def test_the_torn_tail_warnings_name_the_operation_log(
    log: OperationLog, caplog: pytest.LogCaptureFixture
) -> None:
    log.append(origin="agent", step=_Scale())
    with log.path.open("ab") as handle:
        handle.write(b'{"torn')
    with caplog.at_level(logging.WARNING):
        log.entries()
        log.append(origin="agent", step=_Scale())
    assert [record.getMessage() for record in caplog.records] == [
        "operation log operations.jsonl: left out a torn last line",
        "operation log operations.jsonl: cut off a torn last line",
    ]


@pytest.mark.parametrize(
    "line",
    [
        b'{"format":1,"operation_id":1,"origin":"human","kind":"promote_code","plan_hash":"sha256:'
        + b"0" * 64
        + b'","parameters_json":"{}","run_id":null,"author":"agent","door":"notebook"}',
        b'{"format":2,"operation_id":1,"origin":"human","kind":"mask","plan_hash":"sha256:'
        + b"0" * 64
        + b'","parameters_json":"{}","run_id":null,"author":"agent","door":"cli"}',
        b'{"format":2,"operation_id":1,"origin":"human","kind":"promote_code","plan_hash":"sha256:'
        + b"0" * 64
        + b'","parameters_json":"{}","run_id":null,"author":null,"door":null}',
    ],
)
def test_author_and_door_belong_only_to_a_promote_line_of_format_2_or_later(
    tmp_path: Path, line: bytes
) -> None:
    log = OperationLog(path=tmp_path / "operations.jsonl")
    log.path.write_bytes(line + b"\n")
    with pytest.raises(LogError, match="line 1 is not a valid entry"):
        log.entries()


RESULT: Final = "sha256:" + "ab" * 32
OTHER_RESULT: Final = "sha256:" + "cd" * 32
_FORMAT_2_LINE: Final = (
    b'{"format":2,"operation_id":1,"origin":"human","kind":"fit","plan_hash":"sha256:'
    + b"0" * 64
    + b'","parameters_json":"{}","run_id":null,"author":null,"door":null}'
)


def test_an_operation_records_the_content_ids_its_step_made(log: OperationLog) -> None:
    entry = log.append(origin="human", step=_Scale(), result_ids=(RESULT, OTHER_RESULT))
    assert entry.result_ids == (RESULT, OTHER_RESULT)
    assert log.entries() == (entry,)
    (line,) = log.path.read_bytes().splitlines()
    assert json.loads(line)["result_ids"] == [RESULT, OTHER_RESULT]


def test_a_format_2_line_reads_unchanged_and_records_no_result_ids(tmp_path: Path) -> None:
    log = OperationLog(path=tmp_path / "operations.jsonl")
    log.path.write_bytes(_FORMAT_2_LINE + b"\n")
    (entry,) = log.entries()
    assert (entry.format, entry.result_ids, entry.records_results) == (2, (), False)


@pytest.mark.parametrize("old", [1, 2])
def test_result_ids_belong_only_to_a_format_3_line(tmp_path: Path, old: int) -> None:
    log = OperationLog(path=tmp_path / "operations.jsonl")
    line = _FORMAT_2_LINE.replace(b'"format":2', f'"format":{old}'.encode())
    log.path.write_bytes(line[:-1] + f',"result_ids":["{RESULT}"]}}'.encode() + b"\n")
    with pytest.raises(LogError, match="line 1 is not a valid entry"):
        log.entries()


def test_a_result_id_that_is_no_content_id_is_refused() -> None:
    with pytest.raises(ValidationError):
        operation_of(_Scale(), operation_id=1, origin="human", result_ids=("sha256:short",))


def test_a_format_3_promote_line_keeps_its_author_and_door() -> None:
    line = Operation(
        format=3,
        operation_id=1,
        origin="human",
        kind="promote_code",
        plan_hash="sha256:" + "0" * 64,
        parameters_json="{}",
        author="agent",
        door="cli",
    )
    assert (line.format, line.author, line.door) == (3, "agent", "cli")


_CONTENT_IDS: Final = st.text(alphabet="0123456789abcdef", min_size=64, max_size=64).map(
    lambda digits: "sha256:" + digits
)


@given(ids=st.lists(_CONTENT_IDS, max_size=6, unique=True))
@settings(deadline=None, max_examples=30)
def test_recorded_result_ids_read_back_as_written(
    tmp_path_factory: pytest.TempPathFactory, ids: list[str]
) -> None:
    folder = tmp_path_factory.mktemp("ids") / ".spectrafit"
    folder.mkdir()
    log = OperationLog(path=folder / "operations.jsonl")
    written = log.append(origin="human", step=_Scale(), result_ids=tuple(ids))
    (entry,) = log.entries()
    assert entry == written
    assert entry.result_ids == tuple(ids)
    assert entry.records_results


@given(ids=st.lists(_CONTENT_IDS, min_size=1, max_size=6), old=st.sampled_from([1, 2]))
@settings(deadline=None, max_examples=30)
def test_any_result_ids_on_a_line_before_format_3_are_refused(
    ids: list[str], old: Literal[1, 2]
) -> None:
    with pytest.raises(ValidationError, match="result_ids belong to a line of format 3"):
        Operation(
            format=old,
            operation_id=1,
            origin="human",
            kind="fit",
            plan_hash="sha256:" + "0" * 64,
            parameters_json="{}",
            result_ids=tuple(ids),
        )


_FILE: Final = PlannedFile(path="verification/x.json", size=2, sha256="sha256:" + "a" * 64)


def test_a_files_line_records_each_written_file_and_reads_it_back(log: OperationLog) -> None:
    written = log.append_files(origin="human", step=_Scale(), files=(_FILE,))
    (entry,) = log.entries()
    assert entry == written
    assert (entry.format, entry.files, entry.result_ids) == (7, (_FILE,), ())
    assert log.append(origin="human", step=_Scale()).files == ()


@pytest.mark.parametrize("old", [1, 2, 3])
def test_files_on_a_line_before_format_4_are_refused(old: Literal[1, 2, 3]) -> None:
    with pytest.raises(ValidationError, match="files belong to a line of format 4"):
        Operation(
            format=old,
            operation_id=1,
            origin="human",
            kind="save_synthetic",
            plan_hash="sha256:" + "0" * 64,
            parameters_json="{}",
            files=(_FILE,),
        )


@pytest.mark.parametrize(
    ("format_", "origin", "operation_id", "valid"),
    [
        (5, "agent", 3, True),
        (5, "agent", 2, False),  # a line cannot accept itself
        (5, "agent", 1, False),
        (4, "agent", 3, False),
        (5, "human", 3, False),
        (6, "human", 3, False),
        (7, "human", 3, True),  # a person accepts it at a terminal
        (7, "human", 2, False),
        (7, "agent", 3, True),
    ],
)
def test_only_an_agent_line_of_format_5_or_any_line_of_format_7_names_an_earlier_proposal(
    format_: Literal[4, 5, 6, 7],
    origin: Literal["agent", "human"],
    operation_id: int,
    *,
    valid: bool,
) -> None:
    """The line accepts proposal 2; on both sides of its own position."""

    def line() -> Operation:
        return Operation(
            format=format_,
            operation_id=operation_id,
            origin=origin,
            kind="fit",
            plan_hash="sha256:" + "0" * 64,
            parameters_json="{}",
            proposal_id=2,
        )

    if valid:
        assert line().proposal_id == 2
        return
    with pytest.raises(ValidationError, match="proposal_id belongs to an agent line of format 5"):
        line()


def test_a_line_without_the_proposal_field_still_reads(log: OperationLog) -> None:
    log.append(origin="agent", step=_Scale())
    old = {**json.loads(log.path.read_bytes()), "format": 4}
    del old["proposal_id"]
    log.path.write_text(json.dumps(old) + "\n")
    (entry,) = log.entries()
    assert (entry.format, entry.proposal_id) == (4, None)


@pytest.mark.parametrize("asked", [True, False, None])
def test_a_line_says_whether_a_user_was_asked(log: OperationLog, *, asked: bool | None) -> None:
    with recording_question(asked):
        log.append(origin="agent", step=_Scale())
        log.append_files(origin="agent", step=_Scale(), files=(_FILE,))
    log.append(origin="human", step=_Scale())
    assert [line.user_asked for line in log.entries()] == [asked, asked, None]


def test_the_question_of_a_failed_commit_does_not_reach_the_next_line(log: OperationLog) -> None:
    failure = "the commit fails"
    with pytest.raises(RuntimeError), recording_question(user_asked=True):
        raise RuntimeError(failure)
    assert log.append(origin="agent", step=_Scale()).user_asked is None


@pytest.mark.parametrize("asked", [True, False])
def test_a_line_before_format_7_says_nothing_about_a_question(
    log: OperationLog, *, asked: bool
) -> None:
    log.append(origin="agent", step=_Scale())
    line = {**json.loads(log.path.read_bytes()), "format": 6}
    with pytest.raises(ValidationError, match="user_asked belongs to a line of format 7"):
        Operation.model_validate({**line, "user_asked": asked})
    del line["user_asked"]
    log.path.write_text(json.dumps(line) + "\n")
    (entry,) = log.entries()
    assert (entry.format, entry.user_asked) == (6, None)


def _line_with_a_working_copy(format_: Literal[5, 6], files: tuple[PlannedFile, ...]) -> Operation:
    return Operation(
        format=format_,
        operation_id=1,
        origin="human",
        kind="fit",
        plan_hash="sha256:" + "0" * 64,
        parameters_json="{}",
        working_copy=files,
    )


def test_only_a_line_of_format_6_records_a_working_copy(log: OperationLog) -> None:
    """An empty working copy is a record too, but not on a line of format 5."""
    file = PlannedFile(path="datasets/a.toml", size=1, sha256="sha256:" + "a" * 64)
    assert _line_with_a_working_copy(6, (file,)).found_files == (file,)
    assert _line_with_a_working_copy(6, ()).found_files == ()
    assert _line_with_a_working_copy(5, ()).found_files is None
    with pytest.raises(ValidationError, match="working_copy belongs to a line of format 6"):
        _line_with_a_working_copy(5, (file,))
    log.append(origin="human", step=_Scale())
    old = {**json.loads(log.path.read_bytes()), "format": 5}
    del old["working_copy"]
    log.path.write_text(json.dumps(old) + "\n")
    (entry,) = log.entries()
    assert (entry.format, entry.found_files) == (5, None)


@given(digests=st.lists(_CONTENT_IDS, max_size=4), sizes=st.integers(0, 2**40))
@settings(deadline=None, max_examples=30)
def test_recorded_files_read_back_as_written(
    tmp_path_factory: pytest.TempPathFactory, digests: list[str], sizes: int
) -> None:
    folder = tmp_path_factory.mktemp("files") / ".spectrafit"
    folder.mkdir()
    log = OperationLog(path=folder / "operations.jsonl")
    files = tuple(
        PlannedFile(path=f"verification/f{index}.json", size=sizes, sha256=digest)
        for index, digest in enumerate(digests)
    )
    written = log.append_files(origin="human", step=_Scale(), files=files)
    (entry,) = log.entries()
    assert entry == written
    assert entry.files == files


@pytest.mark.parametrize("tail", [b'{"format":4,"operation_id":3,"ori', b""])
def test_operation_ids_keep_their_positions_after_a_torn_or_unended_last_line(
    log: OperationLog, tail: bytes
) -> None:
    log.append(origin="human", step=_Scale())
    log.append(origin="human", step=_Scale(factor=2))
    data = log.path.read_bytes()
    log.path.write_bytes(data + tail if tail else data.rstrip(b"\n"))
    log.append(origin="human", step=_Scale(factor=3))
    log.append_files(origin="human", step=_Scale(factor=4), files=(_FILE,))
    entries = log.entries()
    assert len(entries) == 4
    assert [entry.operation_id for entry in entries] == [1, 2, 3, 4]
