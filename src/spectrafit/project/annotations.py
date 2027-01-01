r"""The append-only annotation log and the QC decisions.

The log is one file of canonical-JSON envelopes, one per line, each ended by ``\n``. An
entry is content-addressed like any other document: its id is `content_hash`. Entries
anchor to revision ids but are never part of them, so appending to the log changes no
revision hash. Nothing is ever rewritten: a note is withdrawn by a later `Retraction`.

A QC decision is no note. It is an Operation: `DecideQc` and `WithdrawQc` are
committed with `spectrafit.project.operations.commit_step`, so each is one line of the operation
log. A withdrawal is a line of its own, and `qc_state` computes the QC state of a revision from
those lines (it is not a field of any tier). No door has a command or a tool for the two
steps: they are committed from the library, by a person.

Not locked: two processes appending the same entry at the same moment can both pass the
duplicate check, and the file then holds that line twice.
"""

import errno
import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, ClassVar, Final, Literal, Self, override

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from spectrafit.errors import LogError, SchemaError, describe, shorten
from spectrafit.project.hashing import ContentHash, content_hash, content_hash_of_body
from spectrafit.schema import (
    Document,
    SchemaVer,
    dump_envelope,
    read_stored,
)
from spectrafit.schema.document import reinterprets
from spectrafit.schema.io import MAX_LOG_BYTES, read_capped, read_envelope
from spectrafit.steps import Door, FetchDocument, Step, Unit

if TYPE_CHECKING:
    from spectrafit.project.operation_log import LogCheck, Operation

type QcState = Literal["unchecked", "passed", "failed", "superseded"]

type PluginAnnotationKind = Annotated[
    str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]*\.[a-z][a-z0-9_]*$", max_length=64)
]
"""An annotation kind of a plugin, ``<plugin>.<name>``: the dot keeps it apart from every kind
SpectraFit defines, now or later, so a misspelt kind of SpectraFit is refused."""

type AnnotationKind = Literal["note", "not_pursued"] | PluginAnnotationKind
"""What an annotation says: a plain note, an analysis that was considered and not pursued,
or a kind of a plugin."""

REASON_MISSING: Final = "annotation_reason_missing"
"""The error type of an annotation without the reason it needs."""

_V1: SchemaVer = SchemaVer.parse("1-0-0")
_V1_KIND: SchemaVer = SchemaVer.parse("1-0-1")
_DECIDE: Final = "decide_qc"
_WITHDRAW: Final = "withdraw_qc"
_QC_DECISION: Final = "qc_decision"
"""The type under which an older format kept a QC decision, in the annotation log."""
_SHOWN: Final = 10
"""Most line numbers one message lists."""
_O_BINARY: Final = getattr(os, "O_BINARY", 0)
_NEWLINE: Final = b"\n"
_REPAIR_LAST: Final = "repair the last line of the log before reading or adding to it"

__all__ = [
    "Annotation",
    "AnnotationKind",
    "AnnotationLog",
    "DecideQc",
    "LogEntry",
    "LogError",
    "PluginAnnotationKind",
    "QcState",
    "QcStatus",
    "Retraction",
    "WithdrawQc",
    "WithdrawnQc",
    "annotations_for",
    "old_decision_problem",
    "qc_check",
    "qc_state",
    "stale_annotations",
]


class Annotation(Document):
    """A note on a revision.

    Attributes:
        target (ContentHash): Id of the revision the note is about.
        author (str): Who wrote it.
        created (AwareDatetime): When; timezone-aware, the offset is kept as written.
        text (str): The note, stored byte for byte with no Unicode normalisation.
        kind (AnnotationKind): What it says: ``note``, ``not_pursued`` or ``<plugin>.<name>``.
        reason (str | None): Why. A ``not_pursued`` annotation needs one; every other kind may
            have one. It is never blank.
    """

    DOC_TYPE: ClassVar[str] = "annotation"
    SCHEMA_VERSION: ClassVar[SchemaVer] = _V1_KIND

    target: ContentHash
    author: str
    created: AwareDatetime
    text: str
    kind: AnnotationKind = Field(default="note", json_schema_extra=reinterprets())
    reason: str | None = Field(default=None, json_schema_extra=reinterprets())

    @model_validator(mode="after")
    def _has_its_reason(self) -> Self:
        """Refuse a blank reason, and a ``not_pursued`` annotation without one.

        Returns:
            Self: The annotation, unchanged.

        Raises:
            PydanticCustomError: Of type `REASON_MISSING`.
        """
        missing = self.kind == "not_pursued" if self.reason is None else not self.reason.strip()
        if missing:
            raise PydanticCustomError(
                REASON_MISSING, "a {kind} annotation needs a reason", {"kind": self.kind}
            )
        return self


class Retraction(Document):
    """Withdraws an earlier annotation; the withdrawn entry stays in the log.

    Attributes:
        entry (ContentHash): Id of the annotation withdrawn.
        author (str): Who withdrew it.
        created (AwareDatetime): When; timezone-aware, the offset is kept as written.
    """

    DOC_TYPE: ClassVar[str] = "retraction"
    SCHEMA_VERSION: ClassVar[SchemaVer] = _V1

    entry: ContentHash
    author: str
    created: AwareDatetime


class LogEntry(BaseModel):
    """One log line read back.

    The entry is a plain union of the two document classes, told apart by their type;
    a stored line is routed by its ``doc_type`` before it is validated.

    Attributes:
        id (str): Content id of the entry, computed from the stored bytes.
        line (int): 1-based line number in the file.
        entry (Annotation | Retraction): The entry as this code's schema
            reads it; unknown keys of a newer addition are not carried; a newer
            revision is refused.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    id: str
    line: int = Field(ge=1)
    entry: Annotation | Retraction


class AnnotationLog(BaseModel):
    """Append-only file of annotations and retractions.

    Attributes:
        path (Path): The log file; created with its parent directories on the first
            `append`. A missing file reads as an empty log.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    path: Path

    @field_validator("path")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        """Pin the log to one file, whatever the working directory does later.

        Args:
            value (Path): The path as given.

        Returns:
            Path: The path made absolute; symbolic links are not resolved.
        """
        return value.absolute()

    def append(self, entry: Annotation | Retraction) -> str:
        r"""Add one entry at the end; nothing already in the file is touched.

        The whole log is read first, and a log that cannot be read takes no entry.
        The line is `dump_envelope` of the entry plus ``\n``. A duplicate is found by
        comparing that line with the raw lines in the file; a retraction is checked against the
        entries the log holds. The line is written whole with ``O_APPEND`` and fsynced.

        Args:
            entry (Annotation | Retraction): The entry to add.

        Returns:
            str: Its content id.

        Raises:
            LogError: If the log could not read the entry back (a copy changed past its checks,
                or a type that is no log entry), `read` refuses the log as it is, the file is
                non-empty and does not end in a newline (a crash in the middle of an earlier
                append), it would grow beyond `MAX_LOG_BYTES`, the same entry is already in the
                log, or a retraction names no annotation of the log. The file is left as it was.
            SchemaError: If the body holds a non-finite float or an integer outside plus
                or minus (2^53 - 1).
            OSError: If the file system refuses the write.
        """  # noqa: DOC502  # SchemaError by dump_envelope, OSError by the file system
        entry_id = content_hash(entry)
        line = dump_envelope(entry) + _NEWLINE
        _require_readable(line[:-1])
        existing = self._existing()
        if existing and not existing.endswith(_NEWLINE):
            problem = (
                f"{self.path.name}: the log does not end in a newline, an earlier append "
                "was cut short"
            )
            raise LogError(problem, _REPAIR_LAST)
        entries = self._entries(existing)
        if len(existing) + len(line) > MAX_LOG_BYTES:
            problem = f"the log {self.path.name} would be larger than {MAX_LOG_BYTES} bytes"
            raise LogError(problem, "continue in a new project; this one stays readable")
        if line[:-1] in existing.split(_NEWLINE):
            problem = f"entry {entry_id} is already in the log {self.path.name}"
            raise LogError(problem, "leave the entry out; the log already holds it")
        if isinstance(entry, Retraction):
            _require_retractable(entry, entries)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | _O_BINARY, 0o666)
        try:
            pending = memoryview(line)
            while pending:
                pending = pending[os.write(descriptor, pending) :]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return entry_id

    def read(self) -> tuple[LogEntry, ...]:
        """Read and validate the whole log.

        Each line must be canonical JSON of an envelope whose ``doc_type`` is one of
        the two log types, and must validate under that type; its id is recomputed from
        the stored ``doc_type``, MODEL and body.

        Returns:
            tuple[LogEntry, ...]: The entries in file order; empty for an empty or
                missing file.

        Raises:
            LogError: If the file is larger than `MAX_LOG_BYTES`, does not end in a
                newline, or a line is not valid
                UTF-8 JSON, not an envelope, not in canonical bytes, of another
                doc_type or invalid under its type; the message names the 1-based line
                number and the cause is chained.
            OSError: If the file exists but cannot be read.
        """  # noqa: DOC502  # OSError comes from the file system
        return self._entries(self._existing())

    def _entries(self, data: bytes) -> tuple[LogEntry, ...]:
        """Validate the bytes of the whole log.

        Args:
            data (bytes): What the file holds.

        Returns:
            tuple[LogEntry, ...]: The entries in file order.

        Raises:
            LogError: As `read`.
        """
        if not data:
            return ()
        lines = data.split(_NEWLINE)
        last = lines.pop()
        if last:
            problem = (
                f"{self.path.name}: line {len(lines) + 1} is cut short, it has no "
                "terminating newline"
            )
            raise LogError(problem, _REPAIR_LAST)
        entries: list[LogEntry] = []
        for number, raw in enumerate(lines, start=1):
            try:
                entries.append(_read_line(raw, number))
            except ValueError as error:  # SchemaError and ValidationError are ValueErrors
                old_decision = isinstance(error, LogError)
                what = error.problem if old_decision else describe(error)
                problem = f"{self.path.name}: line {number}: {what}"
                next_step = (
                    error.next_step
                    if old_decision
                    else f"repair line {number} of the log, or restore the log from a backup"
                )
                raise LogError(problem, next_step) from error
        return tuple(entries)

    def _existing(self) -> bytes:
        try:
            return read_capped(self.path, MAX_LOG_BYTES)
        except FileNotFoundError:
            return b""
        except OSError as error:
            if error.errno != errno.EFBIG:
                raise
            problem = f"the log {self.path.name} is {describe(error)}"
            raise LogError(problem, "restore the log from a backup") from error


def _require_retractable(retraction: Retraction, entries: Sequence[LogEntry]) -> None:
    for logged in entries:
        if logged.id == retraction.entry and isinstance(logged.entry, Annotation):
            return
    problem = f"retraction names no annotation in the log: {retraction.entry}"
    next_step = "retract the id of an annotation of this log"
    raise LogError(problem, next_step)


def _again(lines: str) -> str:
    """Say how a QC decision gets out of the annotation log without being lost.

    Args:
        lines (str): The lines, such as ``line 2``.

    Returns:
        str: The next step; the log is only ever changed by hand.
    """
    return (
        f"record the decision again with DecideQc, keep a copy of the log, then remove {lines} "
        "from it"
    )


def old_decision_problem(log: AnnotationLog) -> tuple[str, str] | None:
    """Say which lines of a log hold a QC decision of an older format.

    Such a line is never migrated or rewritten, and it stops every reader of the log. Other damage
    is not looked for.

    Args:
        log (AnnotationLog): The log; it may be missing.

    Returns:
        tuple[str, str] | None: The problem and the next step; None without such a line.

    Raises:
        LogError: If the file is larger than `MAX_LOG_BYTES`.
        OSError: If the file exists but cannot be read.
    """  # noqa: DOC502  # raised by AnnotationLog._existing
    numbers = [
        str(number)
        for number, raw in enumerate(log._existing().split(_NEWLINE), start=1)  # noqa: SLF001  # its own module
        if _is_old_decision(raw)
    ]
    if not numbers:
        return None
    shown = ", ".join(numbers[:_SHOWN]) + (", ..." if len(numbers) > _SHOWN else "")
    lines = f"line{'s' if len(numbers) > 1 else ''} {shown}"
    holds = "hold QC decisions" if len(numbers) > 1 else "holds a QC decision"
    problem = f"{lines} {holds} in an older format, so the log cannot be read"
    return problem, _again(lines)


def _is_old_decision(raw: bytes) -> bool:
    if _QC_DECISION.encode() not in raw:
        return False
    try:
        _read_line(raw, 1)
    except ValueError as error:
        return isinstance(error, LogError)
    return False


def _require_readable(line: bytes) -> None:
    """Refuse a line before it is written if `AnnotationLog.read` would refuse it afterwards.

    Args:
        line (bytes): The new line without its newline.

    Raises:
        LogError: If it does not read as a log entry.
    """
    try:
        _read_line(line, 1)
    except ValueError as error:
        problem = f"the entry is no valid log entry: {describe(error)}"
        raise LogError(problem, "correct the entry, then add it again") from error


def _read_line(raw: bytes, number: int) -> LogEntry:
    """Validate one log line.

    Args:
        raw (bytes): The line without its newline.
        number (int): Its 1-based line number.

    Returns:
        LogEntry: The entry.

    Raises:
        LogError: If the line is a QC decision of an older format; it is a
            `ValueError` too, with a next step of its own.
        ValueError: If the line is not an envelope of canonical bytes, names a doc_type
            outside the log types, or fails validation (`SchemaError` is a `ValueError`
            too).
    """
    from spectrafit.project.registry import REGISTRY  # noqa: PLC0415  # registry imports this module

    try:
        envelope = read_envelope(raw)
    except SchemaError as error:
        cause = error.__cause__ or error
        what = "not a document envelope: " if isinstance(cause, ValidationError) else ""
        message = f"{what}{describe(cause)}"
        raise ValueError(message) from error
    if envelope.canonical() != raw:
        message = "not canonical: the bytes differ from the RFC 8785 form"
        raise ValueError(message)
    content_id = content_hash_of_body(
        envelope.doc_type, SchemaVer.parse(envelope.schema_version).model, envelope.body
    )
    match envelope.doc_type:
        case Annotation.DOC_TYPE:
            document: Annotation | Retraction = read_stored(
                Annotation, raw, REGISTRY, content_id
            ).document
        case Retraction.DOC_TYPE:
            document = read_stored(Retraction, raw, REGISTRY, content_id).document
        case doc_type if doc_type == _QC_DECISION:
            message = "a QC decision is no log entry but an Operation: commit it with DecideQc"
            raise LogError(message, _again(f"line {number}"))
        case _:
            message = f"doc_type {shorten(envelope.doc_type)} is not a log entry type"
            raise ValueError(message)
    return LogEntry(id=content_id, line=number, entry=document)


def _retracted(entries: Sequence[LogEntry]) -> frozenset[str]:
    return frozenset(
        logged.entry.entry for logged in entries if isinstance(logged.entry, Retraction)
    )


class QcStatus(BaseModel):
    """What a QC decision sets.

    Attributes:
        target (ContentHash): Id of the revision decided on.
        state (QcState): Its QC state once the decision is recorded.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    target: ContentHash
    state: QcState


class WithdrawnQc(BaseModel):
    """Which QC decision a withdrawal takes back.

    Attributes:
        operation_id (int): The Operation of the decision; it stays in the log.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    operation_id: int


def _by_a_person(door: Door) -> None:
    """Refuse a QC step an agent asked for: an agent's commit needs a proposal, and QC has none.

    Args:
        door (Door): The door that started the step.

    Raises:
        LogError: The door is MCP.
    """
    if door == "mcp":
        problem = "a QC decision is made by a person"
        raise LogError(problem, "ask the user to record it")


class DecideQc(Step):
    """Set the QC state of a revision; the latest decision not withdrawn counts.

    Attributes:
        unit (ClassVar[Unit]): Project.
        kind (ClassVar[str]): ``decide_qc``.
        summary (ClassVar[str]): The step's description.
        output_model (ClassVar[type[BaseModel]]): `QcStatus`.
        target (ContentHash): Id of the revision decided on: a document of the project.
        state (QcState): The state it is set to.
        author (str): Who decided.
        created (AwareDatetime): When; timezone-aware, the offset is kept as written.
        reason (str): Why, stored byte for byte.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = _DECIDE
    summary: ClassVar[str] = "Set the QC state of a revision of the bound project, with a reason."
    output_model: ClassVar[type[BaseModel]] = QcStatus

    target: ContentHash
    state: QcState
    author: str
    created: AwareDatetime
    reason: str

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> QcStatus:
        """Check that the project has the revision; it is read and never changed.

        Args:
            fetch (FetchDocument | None): Reads the revision from the bound project.
            door (Door): The door that called.

        Returns:
            QcStatus: The revision and its new state.

        Raises:
            LogError: No project is bound, or an agent asked.
        """
        _by_a_person(door)
        if fetch is None:
            problem = "a QC decision needs a bound project"
            raise LogError(problem, "open the project first")
        fetch(self.target)
        return QcStatus(target=self.target, state=self.state)


class WithdrawQc(Step):
    """Take a QC decision back; its line stays, and the decision before it counts again.

    Attributes:
        unit (ClassVar[Unit]): Project.
        kind (ClassVar[str]): ``withdraw_qc``.
        summary (ClassVar[str]): The step's description.
        output_model (ClassVar[type[BaseModel]]): `WithdrawnQc`.
        operation_id (int): The Operation of the decision. The commit refuses one that is no QC
            decision or is withdrawn already (`qc_check`).
        author (str): Who withdrew it.
        created (AwareDatetime): When; timezone-aware, the offset is kept as written.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = _WITHDRAW
    summary: ClassVar[str] = "Withdraw a recorded QC decision; the decision before it counts again."
    output_model: ClassVar[type[BaseModel]] = WithdrawnQc

    operation_id: int = Field(ge=1)
    author: str
    created: AwareDatetime

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> WithdrawnQc:
        """Name the decision; whether it can be withdrawn is checked against the log.

        Args:
            fetch (FetchDocument | None): Unused.
            door (Door): The door that called.

        Returns:
            WithdrawnQc: The withdrawn decision.
        """
        del fetch
        _by_a_person(door)
        return WithdrawnQc(operation_id=self.operation_id)


def _recorded[S: Step](step_cls: type[S], line: "Operation") -> S:
    """Read the QC step a line of the operation log records.

    Args:
        step_cls (type[S]): `DecideQc` or `WithdrawQc`.
        line ('Operation'): The line.

    Returns:
        S: The step.

    Raises:
        LogError: The line's parameters are not those of the step.
    """
    try:
        return step_cls.model_validate_json(line.parameters_json)
    except ValidationError as error:
        problem = f"operation log line {line.operation_id} holds no valid {line.kind}"
        raise LogError(problem, "restore the log from version control") from error


def _live_decisions(lines: Sequence["Operation"]) -> dict[int, DecideQc]:
    """Collect the QC decisions that no later line withdrew.

    Args:
        lines (Sequence['Operation']): The operation log.

    Returns:
        dict[int, DecideQc]: The decisions by operation id, in log order.
    """
    live: dict[int, DecideQc] = {}
    for line in lines:
        if line.kind == _DECIDE:
            live[line.operation_id] = _recorded(DecideQc, line)
        elif line.kind == _WITHDRAW:
            live.pop(_recorded(WithdrawQc, line).operation_id, None)
    return live


def qc_state(lines: Sequence["Operation"], target: str) -> QcState:
    """Compute the QC state of a revision from the operation log (never a stored field).

    A damaged QC line is refused with a `LogError`, since the state would be a guess.

    Args:
        lines (Sequence['Operation']): The log as `OperationLog.entries` returned it.
        target (str): Revision id.

    Returns:
        QcState: The state of the latest QC decision on ``target`` that is not withdrawn, in
            log order; ``unchecked`` if there is none.
    """
    state: QcState = "unchecked"
    for decision in _live_decisions(lines).values():
        if decision.target == target:
            state = decision.state
    return state


def qc_check(step: Step, rule: "LogCheck | None") -> "LogCheck | None":
    """Add to the rule of an append that a withdrawal must name a decision still in force.

    The check also runs under the append lock, so of two processes that withdraw one decision at
    the same moment the later one is refused.

    Args:
        step (Step): The step to commit.
        rule ('LogCheck | None'): The rule the append has already.

    Returns:
        'LogCheck | None': Both rules for a `WithdrawQc`; the given one for every other step.
    """
    if not isinstance(step, WithdrawQc):
        return rule

    def check(entries: tuple["Operation", ...]) -> None:
        if rule is not None:
            rule(entries)
        if step.operation_id not in _live_decisions(entries):
            problem = f"operation {step.operation_id} is no QC decision in force"
            raise LogError(problem, "name the operation id of a decision that is not withdrawn")

    return check


def annotations_for(entries: Sequence[LogEntry], target: str) -> tuple[Annotation, ...]:
    """Collect the live annotations of one revision.

    Args:
        entries (Sequence[LogEntry]): The log as `AnnotationLog.read` returned it.
        target (str): Revision id.

    Returns:
        tuple[Annotation, ...]: Annotations on ``target`` that are not retracted, in log
            order.
    """
    retracted = _retracted(entries)
    return tuple(
        logged.entry
        for logged in entries
        if isinstance(logged.entry, Annotation)
        and logged.entry.target == target
        and logged.id not in retracted
    )


def stale_annotations(entries: Sequence[LogEntry], live: frozenset[str]) -> tuple[Annotation, ...]:
    """Find annotations whose revision is no longer current (staleness is computed).

    Args:
        entries (Sequence[LogEntry]): The log as `AnnotationLog.read` returned it.
        live (frozenset[str]): Revision ids that are still current.

    Returns:
        tuple[Annotation, ...]: Annotations not retracted whose target is not in
            ``live``, in log order.
    """
    retracted = _retracted(entries)
    return tuple(
        logged.entry
        for logged in entries
        if isinstance(logged.entry, Annotation)
        and logged.entry.target not in live
        and logged.id not in retracted
    )
