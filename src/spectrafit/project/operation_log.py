"""The operation log of a bound project: one JSON line per committed Operation.

The file is ``operations.jsonl`` in the ``.spectrafit`` folder below the project root. It
follows the run ledger's rules: one line per Operation with
``format`` 1, appended under the exclusive kernel lock with ``O_NOFOLLOW`` and
``O_CLOEXEC``, a torn last line ended or cut under that lock, and no folder created by the
append. `operation_id` is the 1-based position of the Operation in the file, counted under
the lock as the number of whole entries plus one, so two writers never get the same id.

A line also records the content ids of the documents its step made
(`result_ids`), so a commit in another process finds the one line that made its
target instead of re-running every recorded step.

The line of a `files` step that wrote files records each file's path, size and
SHA-256 (`files`), so a later check finds a written file missing, swapped or
changed against the log, not against the file itself.

The line of an agent's commit names the stored proposal it accepts
(`proposal_id`).

The line of a command records the working copy the command found
(`working_copy`): path, size and SHA-256 of each ``datasets/*.toml`` and
``claims/*.toml``, taken before the command ran. The append keeps the bytes before it writes the
line, so `spectrafit.project.undo` can put them back.

A line says whether a user was asked before the commit (`user_asked`),
so a commit an agent made alone is seen in the log, and the line of a person who accepts an
agent's proposal at a terminal names that proposal too (`proposal_id`).

Lines of an older format still read; they lack some of these fields.
"""

import contextlib
import os
from collections.abc import Callable, Generator, Iterable
from contextvars import ContextVar
from pathlib import Path
from typing import ClassVar, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from spectrafit.errors import LogError
from spectrafit.project.hashing import ContentHash, plan_hash
from spectrafit.project.identities import RunId
from spectrafit.project.ledger import (
    LEDGER_OPEN_FLAGS,
    append_locked,
    check_ledger_path,
    has_torn_last_line,
    read_lines,
)
from spectrafit.project.working_copy import (
    WorkingCopy,
    check_manifest,
    keep_working_copy,
)
from spectrafit.schema import canonical_json
from spectrafit.steps import Step
from spectrafit.steps.files import PlannedFile

type Origin = Literal["agent", "human"]
"""Who asked for a commit: the door it came through, not a person."""

type Author = Literal["agent"]
"""Who wrote promoted code: always the agent, set by SpectraFit, never by a client."""

type ApprovingDoor = Literal["cli", "notebook"]
"""The human door that approved a promote."""

OPERATION_LOG_FORMAT: Final = 7
"""Format of an operation-log line; a change of the line layout bumps it. Lines of formats 1 to 6
still read."""

_PROMOTE_FORMAT: Final = 2
"""First format that records the author and door of a promote."""

_RESULTS_FORMAT: Final = 3
"""First format that records the content ids a step made."""

_FILES_FORMAT: Final = 4
"""First format that records the files a `files` step wrote."""

_PROPOSAL_FORMAT: Final = 5
"""First format that names the proposal an agent's commit accepts."""

_WORKING_COPY_FORMAT: Final = 6
"""First format that records the working copy a command found."""

_QUESTION_FORMAT: Final = 7
"""First format that says whether a user was asked, and that names the proposal a person accepts."""

RECORD_KINDS: Final = frozenset(
    {"propose_action", "reject_action", "watch_tick", "decide_qc", "withdraw_qc"}
)
"""The kinds whose lines record a proposal, its rejection, a watch poll, a QC decision or its
withdrawal, no analysis step. An undo without an operation id passes over them."""

_KIND: Final = "operation log"
_PROMOTE_KIND: Final = "promote_code"

type LogCheck = Callable[[tuple["Operation", ...]], None]
"""A check of an append against the whole log, run under the append lock; it raises to refuse."""

_USER_ASKED: Final[ContextVar[bool | None]] = ContextVar("spectrafit_user_asked", default=None)
"""What the lines of the running commit say about the question; set by `recording_question`."""


@contextlib.contextmanager
def recording_question(user_asked: bool | None) -> Generator[None]:  # noqa: FBT001 -- the one fact
    """Make every line appended inside the block say whether a user was asked.

    The commit knows the answer and the line is written several calls below it, some of them in
    modules that know nothing of approvals, so the fact travels with the context of the commit.

    Args:
        user_asked (bool | None): True after a user's yes, False if nobody was asked, None if the
            caller does not say.

    Yields:
        None: The block of the commit.
    """
    token = _USER_ASKED.set(user_asked)
    try:
        yield
    finally:
        _USER_ASKED.reset(token)


class Operation(BaseModel):
    """One committed operation.

    Attributes:
        format (Literal[1, 2, 3, 4, 5, 6, 7]): The line format; `OPERATION_LOG_FORMAT` is written.
        operation_id (int): 1-based position in the log.
        origin (Origin): Who asked for the commit.
        kind (str): Step kind.
        plan_hash (str): Operation digest of the committed step (`plan_hash`).
        parameters_json (str): RFC 8785 canonical JSON of the step parameters with their
            defaults: the tail of the digest preimage, after the domain, kind and epoch lines.
        run_id (RunId | None): The `RunEntry` of a `ProjectCommit`; None for
            every other step.
        author (Author | None): `agent` for a promote; None for every other step.
        door (ApprovingDoor | None): The door that approved a promote; None otherwise.
        result_ids (tuple[ContentHash, ...]): Content ids of the documents the step made, in
            the order its output holds them, each once; for a replay the rebuilt run
            of each run it names, in that order. Empty for a step that made none and
            for every line of format 1 or 2, which did not record them.
        files (tuple[PlannedFile, ...]): Path, size and SHA-256 of each file a `files` step
            wrote, in write order; empty for every other step and for every line
            of format 1 to 3, which did not record them.
        proposal_id (int | None): The `operation_id` of the stored `Proposal` this commit accepts:
            an agent's commit, or from format 7 that of a person who accepts it.
            None for a person's own commit, for the line of a proposal or a rejection itself, and
            for every line of format 1 to 4.
        working_copy (tuple[PlannedFile, ...] | None): Path, size and SHA-256 of each file of the
            working copy before the command ran, by path; empty if there was none.
            None for every line of format 1 to 5 and for an append that is no command.
        user_asked (bool | None): Whether a user was asked and said yes before this commit: at
            the client of an agent (elicitation) or at a terminal. False if nobody was asked: a
            command with ``--yes``, a record that a person decides on later, or an agent's commit
            at a server that allows it. None if the caller did not say (notebook, library) and for
            every line of format 1 to 6. It is a record, no authentication.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    format: Literal[1, 2, 3, 4, 5, 6, 7] = OPERATION_LOG_FORMAT
    operation_id: int = Field(ge=1)
    origin: Origin
    kind: str
    plan_hash: str
    parameters_json: str
    run_id: RunId | None = None
    author: Author | None = None
    door: ApprovingDoor | None = None
    result_ids: tuple[ContentHash, ...] = ()
    files: tuple[PlannedFile, ...] = ()
    proposal_id: int | None = Field(default=None, ge=1)
    working_copy: tuple[PlannedFile, ...] | None = None
    user_asked: bool | None = None

    @property
    def records_results(self) -> bool:
        """Whether the line records the content ids its step made (format 3 or later).

        A line that records them and lists none made no document; a line of format 1 or 2
        says nothing about what its step made.

        Returns:
            bool: True from format 3 on.
        """
        return self.format >= _RESULTS_FORMAT

    @property
    def found_files(self) -> tuple[PlannedFile, ...] | None:
        """The working copy the command found, if the line says so (format 6 or later).

        An empty tuple says that the project had no working file, so an undo removes every one
        that is there now; a line of an older format never says that.

        Returns:
            tuple[PlannedFile, ...] | None: `working_copy`; None for a line of format 1 to 5.
        """
        return self.working_copy if self.format >= _WORKING_COPY_FORMAT else None

    @model_validator(mode="after")
    def _format_facts(self) -> Self:
        """Refuse fields that the line's format does not have.

        Returns:
            Self: The line, unchanged.

        Raises:
            ValueError: `author` and `door` outside a promote line of format 2 or later,
                `result_ids` on a line of format 1 or 2, `files` on a line of format 1 to 3, or
                `proposal_id` on a line of format 1 to 4, of a human before format 7, or that
                names no earlier line, or `working_copy` on a line of format 1 to 5 or with a
                file that is not part of it, or `user_asked` on a line of format 1 to 6.
        """
        promote = self.format >= _PROMOTE_FORMAT and self.kind == _PROMOTE_KIND
        if (self.author is not None, self.door is not None) != (promote, promote):
            message = (
                "author and door belong to a promote line of format 2 or later, and only there"
            )
            raise ValueError(message)
        if self.result_ids and not self.records_results:
            message = "result_ids belong to a line of format 3 or later"
            raise ValueError(message)
        if self.files and self.format < _FILES_FORMAT:
            message = "files belong to a line of format 4 or later"
            raise ValueError(message)
        if self.proposal_id is not None and (
            self.format < _PROPOSAL_FORMAT
            or (self.origin != "agent" and self.format < _QUESTION_FORMAT)
            or self.proposal_id >= self.operation_id
        ):
            message = (
                "proposal_id belongs to an agent line of format 5 or any line of format 7 and "
                "names an earlier line"
            )
            raise ValueError(message)
        files = () if self.working_copy is None else self.working_copy
        if files and self.format < _WORKING_COPY_FORMAT:
            message = "working_copy belongs to a line of format 6 or later"
            raise ValueError(message)
        if self.user_asked is not None and self.format < _QUESTION_FORMAT:
            message = "user_asked belongs to a line of format 7 or later"
            raise ValueError(message)
        check_manifest(files)
        return self


def operation_of(  # noqa: PLR0913 -- the facts of one line, all keyword-only
    step: Step,
    *,
    operation_id: int,
    origin: Origin,
    run_id: RunId | None = None,
    author: Author | None = None,
    door: ApprovingDoor | None = None,
    result_ids: tuple[ContentHash, ...] = (),
    files: tuple[PlannedFile, ...] = (),
    proposal_id: int | None = None,
    working_copy: tuple[PlannedFile, ...] | None = None,
    user_asked: bool | None = None,
) -> Operation:
    """Build the Operation that records one committed step.

    Args:
        step (Step): The committed step, as given (never its resolved copy).
        operation_id (int): Its 1-based position in the log.
        origin (Origin): Who asked for the commit.
        run_id (RunId | None): The run of a `ProjectCommit`; None otherwise.
        author (Author | None): `agent` for a promote.
        door (ApprovingDoor | None): The approving door of a promote.
        result_ids (tuple[ContentHash, ...]): Content ids of the documents the step made.
        files (tuple[PlannedFile, ...]): The files a `files` step wrote.
        proposal_id (int | None): The proposal the commit accepts.
        working_copy (tuple[PlannedFile, ...] | None): The working copy the command found.
        user_asked (bool | None): Whether a user was asked; None if the caller does not say.

    Returns:
        Operation: The entry.
    """
    return Operation(
        author=author,
        door=door,
        result_ids=result_ids,
        files=files,
        proposal_id=proposal_id,
        working_copy=working_copy,
        user_asked=user_asked,
        operation_id=operation_id,
        origin=origin,
        kind=step.kind,
        plan_hash=plan_hash(step),
        parameters_json=canonical_json(step.recorded_parameters()).decode(),
        run_id=run_id,
    )


class OperationLog(BaseModel):
    """An append-only JSON Lines file of `Operation`, ``.spectrafit/operations.jsonl``.

    Attributes:
        path (Path): The log file; created on the first append, in a folder that must exist.
        working_copy (WorkingCopy | None): The working copy the running command found, set by
            `recording`; None for an append that is no command, whose line then records none.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    path: Path
    working_copy: WorkingCopy | None = None

    def append(  # noqa: PLR0913 -- the facts of one line, all keyword-only
        self,
        *,
        origin: Origin,
        step: Step,
        run_id: RunId | None = None,
        door: ApprovingDoor | None = None,
        result_ids: tuple[ContentHash, ...] = (),
        proposal_id: int | None = None,
        check: LogCheck | None = None,
    ) -> Operation:
        """Write one operation durably at the end of the file, under the append lock.

        The rules and errors are those of `append_locked`: `LogWriteError` for a missing or
        linked folder or a file that is a link or not a plain file of its own,
        `LedgerBusyError` when another process holds the lock past the timeout; nothing is
        written then.

        Args:
            origin (Origin): Who asked for the commit.
            step (Step): The committed step.
            run_id (RunId | None): The run of a `ProjectCommit`; None otherwise.
            door (ApprovingDoor | None): The approving door of a promote, whose author is
                then always the agent; None for every other step.
            result_ids (tuple[ContentHash, ...]): Content ids of the documents the step made.
            proposal_id (int | None): The proposal the commit accepts.
            check (LogCheck | None): Sees the log as it stands under the append lock and raises
                to refuse the append, so two processes never both accept one proposal.

        Returns:
            Operation: The written entry, with the next position as its id.
        """
        return self._append_line(
            lambda operation_id: operation_of(
                step,
                operation_id=operation_id,
                origin=origin,
                run_id=run_id,
                author=None if door is None else "agent",
                door=door,
                result_ids=result_ids,
                proposal_id=proposal_id,
                working_copy=self._found(),
                user_asked=_USER_ASKED.get(),
            ),
            check,
        )

    def append_files(
        self,
        *,
        origin: Origin,
        step: Step,
        files: tuple[PlannedFile, ...],
        proposal_id: int | None = None,
        check: LogCheck | None = None,
    ) -> Operation:
        """Write the operation of a `files` step with the files it wrote.

        The rules and errors are those of `append`.

        Args:
            origin (Origin): Who asked for the commit.
            step (Step): The committed step.
            files (tuple[PlannedFile, ...]): Path, size and SHA-256 of each written file.
            proposal_id (int | None): The proposal the commit accepts.
            check (LogCheck | None): Sees the log as it stands under the append lock and raises
                to refuse the append, so two processes never both accept one proposal.

        Returns:
            Operation: The written entry, with the next position as its id.
        """
        return self._append_line(
            lambda operation_id: operation_of(
                step,
                operation_id=operation_id,
                origin=origin,
                files=files,
                proposal_id=proposal_id,
                working_copy=self._found(),
                user_asked=_USER_ASKED.get(),
            ),
            check,
        )

    def recording(self, working_copy: WorkingCopy | None) -> Self:
        """Give the same log for the lines of one command, which found this working copy.

        Each append through it keeps the bytes first and names the files in its line.

        Args:
            working_copy (WorkingCopy | None): The files before the command ran; None for a
                writer that took none.

        Returns:
            Self: The log with `working_copy` set.
        """
        return self.model_copy(update={"working_copy": working_copy})

    def _found(self) -> tuple[PlannedFile, ...] | None:
        return None if self.working_copy is None else self.working_copy.manifest()

    def _append_line(self, build: Callable[[int], Operation], check: LogCheck | None) -> Operation:
        """Append the operation `build` makes for the next position, under the append lock.

        Args:
            build (Callable[[int], Operation]): Makes the entry from its operation id.
            check (LogCheck | None): Refuses the append from the lines before it.

        Returns:
            Operation: The written entry.
        """
        written: list[Operation] = []

        def line_of(kept: bytes) -> bytes:
            if check is not None:
                check(_operations_of(kept.splitlines()))
            if self.working_copy is not None:
                keep_working_copy(self.working_copy)
            entry = build(kept.count(b"\n") + 1)
            written.append(entry)
            return entry.model_dump_json().encode()

        check_ledger_path(self.path, _KIND)
        descriptor = os.open(self.path, LEDGER_OPEN_FLAGS, 0o666)
        append_locked(descriptor, self.path, _KIND, line_of, _is_operation)
        return written[0]

    def has_torn_last_line(self) -> bool:
        """Tell whether the last line is torn, the line `entries` leaves out with a warning.

        Returns:
            bool: True if the file ends in a line without its newline that is no operation.
        """
        return has_torn_last_line(self.path, _is_operation)

    def entries(self) -> tuple[Operation, ...]:
        """Read every operation in write order, without a lock.

        Returns:
            tuple[Operation, ...]: The operations; empty if the file does not exist yet.
        """
        return _operations_of(read_lines(self.path, _KIND, _is_operation))


def write_before_append(check: LogCheck | None, write: Callable[[], None]) -> LogCheck | None:
    """Order the durable writes of a commit and the append of its Operation.

    An agent's commit has a ``check`` and must store nothing when it is refused, also when
    another process closes or accepts its proposal at the same moment: its writes then run
    under the append lock, after the check and right before the line. A commit without a check
    writes at once, before the lock is taken.

    Args:
        check (LogCheck | None): The rule of the append.
        write (Callable[[], None]): Makes the durable writes; it appends to no operation log.

    Returns:
        LogCheck | None: The check to pass to the append; None when the writes are done.
    """
    if check is None:
        write()
        return None

    def check_and_write(entries: tuple[Operation, ...]) -> None:
        check(entries)
        write()

    return check_and_write


def _operations_of(lines: Iterable[bytes]) -> tuple[Operation, ...]:
    """Parse the whole lines of an operation log.

    Args:
        lines (Iterable[bytes]): The lines without their newlines, in file order.

    Returns:
        tuple[Operation, ...]: One operation per line.

    Raises:
        LogError: If a line is not a valid operation.
    """
    operations: list[Operation] = []
    for number, line in enumerate(lines, start=1):
        try:
            operations.append(Operation.model_validate_json(line))
        except ValidationError as error:
            problem = f"operation log line {number} is not a valid entry"
            raise LogError(problem, "restore the log from version control") from error
    return tuple(operations)


def _is_operation(line: bytes) -> bool:
    """Tell whether one line is a valid operation.

    Args:
        line (bytes): The line without its newline.

    Returns:
        bool: True if the line validates as an `Operation`.
    """
    try:
        Operation.model_validate_json(line)
    except ValidationError:
        return False
    return True
