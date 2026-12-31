"""Undo a command: put the working copy back as it was before it ran.

Every line of the operation log records the working copy its command found
(`spectrafit.project.working_copy`), so an undo restores the state before any recorded command,
byte for byte. Nothing else is taken back: the operation log, the run ledger, stored objects and
files a command wrote elsewhere stay, because project history is append-only.

An undo is a command too. Its own line records the working copy it found, so an edit made
since the last command is kept, and undoing the undo by its operation id (``undo 7``) brings
that state back.

Without an operation id an undo takes the newest command that is still in effect: after two
commands, two undos restore the state before both. An undo puts the list of commands in
effect back together with the files: it is the list that stood before the command it names. The
lines that propose or reject an agent action only prepare a command and are passed over; named
by their id they can be undone like any other.
"""

from collections.abc import Generator
from contextlib import contextmanager
from typing import ClassVar, Final, override

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

from spectrafit.errors import LogError, SpectraFitError
from spectrafit.project.operation_log import RECORD_KINDS, LogCheck, Operation
from spectrafit.project.session import ProjectBindingError, ProjectSession
from spectrafit.project.working_copy import (
    WorkingCopy,
    WorkingCopyError,
    WorkingFile,
    change_to,
    keep_working_copy,
    put_back,
    recorded_files,
    restore_working_copy,
)
from spectrafit.steps import Blob, Door, FetchDocument, Step, Unit, register_step

_LIST: Final = "name the operation id of a command in the operation log"


class UndoPlan(BaseModel):
    """What an undo changes in the working copy.

    Attributes:
        operation_id (int): The command that is undone.
        undone (str): Its step kind.
        written (tuple[str, ...]): The files that get their earlier bytes back.
        removed (tuple[str, ...]): The files that did not exist before the command.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    operation_id: int
    undone: str
    written: tuple[str, ...]
    removed: tuple[str, ...]


@register_step
class Undo(Step):
    """Put ``datasets/*.toml`` and ``claims/*.toml`` back as they were before a command.

    Attributes:
        unit (ClassVar[Unit]): Project.
        kind (ClassVar[str]): ``undo``.
        summary (ClassVar[str]): The tool description.
        output_model (ClassVar[type[BaseModel]]): `UndoPlan`.
        blob (ClassVar[Blob | None]): `restore`: the commit also rewrites the working copy.
        operation_id (int | None): The command to undo; None is the newest one in effect, and
            the recorded step always names it.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "undo"
    summary: ClassVar[str] = (
        "Undo a command: put datasets/*.toml and claims/*.toml back byte for byte as they were "
        "before it ran. Without an operation id it is the newest command not undone yet. "
        "Stored results and the log stay; an undo can be undone by its own operation id."
    )
    output_model: ClassVar[type[BaseModel]] = UndoPlan
    blob: ClassVar[Blob | None] = "restore"

    operation_id: int | None = Field(
        default=None, ge=1, description="The operation id of the command to undo."
    )
    _newest: bool = PrivateAttr(default=False)

    def naming(self, operation_id: int) -> "Undo":
        """Name the command an undo without an id means; only `named_undo` calls it.

        Args:
            operation_id (int): The newest command in effect.

        Returns:
            'Undo': The undo of that command, which its commit refuses once it is not the newest.
        """
        named = Undo(operation_id=operation_id)
        named._newest = True
        return named

    def meant_newest(self) -> bool:
        """Tell whether the user asked for the newest command, not for this id.

        Returns:
            bool: True for a value that `naming` made.
        """
        return self._newest

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> UndoPlan:
        """Say what the undo would change; write nothing.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the plan is the same from every door.

        Returns:
            UndoPlan: The command and the files that change.

        Raises:
            ProjectBindingError: No project is bound.
        """
        del door
        session = getattr(fetch, "__self__", None)
        if not isinstance(session, ProjectSession):
            problem = "only a command of a bound project can be undone"
            raise ProjectBindingError(problem, "pass --project, or open a project")
        line = _line_to_undo(session.operations.entries(), self.operation_id)
        change = change_to(session.take_working_copy(), _state_before(session, line))
        return UndoPlan(
            operation_id=line.operation_id,
            undone=line.kind,
            written=tuple(file.path for file in change.written),
            removed=change.removed,
        )


def named_undo(step: Undo, project: ProjectSession) -> Undo:
    """Give the undo with the command it means, so its plan hash and its line name it.

    Args:
        step (Undo): The undo as given.
        project (ProjectSession): The bound project.

    Returns:
        Undo: The step with an operation id.
    """
    line = _line_to_undo(project.operations.entries(), step.operation_id)
    return step if step.operation_id is not None else step.naming(line.operation_id)


def _undone_by(entry: Operation) -> int:
    """Read which command an undo line names.

    Args:
        entry (Operation): A line of kind ``undo``.

    Returns:
        int: The operation id.

    Raises:
        LogError: The line names no earlier command.
    """
    try:
        named = Undo.model_validate_json(entry.parameters_json).operation_id
    except ValidationError:
        named = None
    if named is None or named >= entry.operation_id:
        problem = f"operation log line {entry.operation_id} holds no valid undo"
        raise LogError(problem, "restore the log from version control")
    return named


def newest_in_effect(entries: tuple[Operation, ...]) -> int | None:
    """Find the newest command that no undo took back.

    Args:
        entries (tuple[Operation, ...]): The lines of the operation log.

    Returns:
        int | None: Its operation id; None if every command is undone or there is none.

    Raises:
        LogError: A line is not numbered by its position, as in a log joined from two.
    """
    below: list[int | None] = []
    newest: int | None = None
    for position, entry in enumerate(entries, start=1):
        if entry.operation_id != position:
            problem = f"operation log line {position} is numbered {entry.operation_id}"
            raise LogError(problem, "restore the log from version control")
        below.append(newest)
        if entry.kind == Undo.kind:
            newest = below[_undone_by(entry) - 1]
        elif entry.kind not in RECORD_KINDS:
            newest = position
    return newest


def _line_to_undo(entries: tuple[Operation, ...], operation_id: int | None) -> Operation:
    """Find the line of the command to undo.

    Args:
        entries (tuple[Operation, ...]): The lines of the operation log.
        operation_id (int | None): The command as given; None is the newest one in effect.

    Returns:
        Operation: Its line.

    Raises:
        WorkingCopyError: There is no command to undo, or none of that id.
    """
    newest = newest_in_effect(entries)
    wanted = newest if operation_id is None else operation_id
    if wanted is None:
        problem = "there is no command to undo"
        raise WorkingCopyError(problem, _LIST)
    if wanted > len(entries):
        problem = f"the operation log holds no operation {wanted}"
        raise WorkingCopyError(problem, _LIST)
    return entries[wanted - 1]


def _state_before(project: ProjectSession, line: Operation) -> tuple[WorkingFile, ...]:
    if line.found_files is None:
        problem = f"operation {line.operation_id} was recorded without its working copy"
        raise WorkingCopyError(problem, "undo a command of a later operation id")
    return recorded_files(project.working_copy_blobs, line.found_files)


@contextmanager
def restoring(
    project: ProjectSession, step: Undo, found: WorkingCopy, rule: LogCheck | None
) -> Generator[LogCheck]:
    """Restore the working copy inside the append that records the undo.

    The append runs the yielded check under its lock: the rule first, then the files the undo
    found are kept, then the recorded ones are put back; the line follows. If the append fails
    and left no readable line, the files the undo found are put back.

    Args:
        project (ProjectSession): The bound project.
        step (Undo): The undo.
        found (WorkingCopy): The working copy before the undo.
        rule (LogCheck | None): Refuses the append from the lines before it.

    Yields:
        LogCheck: The check to pass to the append.
    """
    wanted = _state_before(project, _line_to_undo(project.operations.entries(), step.operation_id))
    position: int | None = None

    def restore(entries: tuple[Operation, ...]) -> None:
        nonlocal position
        if rule is not None:
            rule(entries)
        if step.meant_newest() and newest_in_effect(entries) != step.operation_id:
            problem = "another command was recorded while the undo ran"
            raise WorkingCopyError(problem, "run the undo again")
        if project.take_working_copy() != found:
            problem = "a file of the working copy changed while the undo ran"
            raise WorkingCopyError(problem, "run the undo again")
        keep_working_copy(found)
        restore_working_copy(project.project, found, wanted)
        position = len(entries)

    try:
        yield restore
    except BaseException as error:
        if position is not None and not _is_recorded(project, step, position):
            put_back(project.project, found, wanted, error)
        raise


def _is_recorded(project: ProjectSession, step: Undo, position: int) -> bool:
    """Tell whether a failed append left its whole line in the log, as a failed sync does.

    Args:
        project (ProjectSession): The bound project.
        step (Undo): The undo.
        position (int): How many lines the log held before it.

    Returns:
        bool: True if readers see the undo, so its files must stay as it says.
    """
    try:
        added = project.operations.entries()[position:]
    except (SpectraFitError, OSError):
        return False
    return bool(added) and added[0].kind == step.kind and _undone_by(added[0]) == step.operation_id
