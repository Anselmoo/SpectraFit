"""The revisions of a dataset: what they are, who made them, and their original bytes.

A dataset is one or more raw signals and everything the prepare steps made from them. Each of
these signals is one revision, a `DatasetRev`: its content id is computed from its bytes, so it is
neither counted nor assigned, and a change never touches the revisions
that exist. A change is a prepare step committed at any door; the operation log records the id
of the signal it made, and `dataset_revisions` reads the listing from that log. A
preview is recorded nowhere and is no revision; neither is a note, a QC decision or a
fit result. The same step run again gives the same id, so it adds no revision.

A prepared signal is kept in the store only once `sf.commit` replayed it.
`read_revision` gives the stored bytes of a kept revision and rebuilds any other one from its
recorded step, accepted only if the rebuilt bytes hash to the id.

The listing itself checks no bytes: it takes a raw signal by its stored type, so a raw signal of a
million points costs no more than a small one, and a damaged one is refused when it is read.
"""

import re
from collections.abc import Iterable, Mapping
from typing import ClassVar, Final, override

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError

from spectrafit.errors import LogError, SchemaError, StoreError
from spectrafit.project.commit_step import find_candidate
from spectrafit.project.hashing import ContentHash, SourceRef
from spectrafit.project.operation_log import Operation
from spectrafit.project.recipe import LineageError, input_fields
from spectrafit.project.registry import REGISTRY
from spectrafit.project.session import ProjectBindingError, ProjectSession
from spectrafit.project.staleness import REPLAY_KIND
from spectrafit.project.tiers import PreparedSignal, RawSignal
from spectrafit.schema import Document, dump_envelope
from spectrafit.steps import (
    Door,
    Effect,
    FetchDocument,
    Step,
    Unit,
    register_step,
    registered_steps,
)

_PARAMETERS: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])
_READ: Final = "read"
"""The operation of a raw signal: L0 is a spectrum as read from its file, and has no parent."""
_CONTENT_ID: Final = re.compile(r"sha256:[0-9a-f]{64}")
_RESTORE: Final = "restore the log from version control"
_MAKES_SIGNALS: Final = frozenset({"prepare", "read"})
"""The units whose steps make signals; a replay re-runs any step, so it may make one too."""
_MAYBE_SIGNAL: Final = frozenset({RawSignal.DOC_TYPE, PreparedSignal.DOC_TYPE, None})
"""What `ObjectStore.stored_type` says of a signal; None is a missing or a damaged object."""


class DatasetRev(BaseModel):
    """One revision of a dataset.

    Attributes:
        content_id (ContentHash): Its id, the hash of its stored bytes; a step takes it as a
            ``source``.
        parents (tuple[ContentHash, ...]): The revisions it was made from, in the order the
            step names them: one for most steps, several for a merge or a combination, none for
            a raw signal. A parent from another dataset is named here but not listed with it.
        operation (str): The kind of the step that made it; ``read`` for a raw signal.
        plan_hash (ContentHash | None): The digest of that step with all its parameters, the
            one its line in the operation log holds; None for a raw signal, whose source file
            and not a step identifies it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    parents: tuple[ContentHash, ...]
    operation: str
    plan_hash: ContentHash | None


class DatasetRevisions(BaseModel):
    """The revisions of one dataset.

    Attributes:
        revisions (tuple[DatasetRev, ...]): The raw signals first, then every signal made from
            them, each once: those only the store knows, then those of the log in the order the
            steps were first committed.
        unread_lines (tuple[int, ...]): The ``operation_id`` of each log line that may have
            made a revision of this dataset which is not listed. Either it names a listed
            revision but does not say what it made of it (a step no installed package provides,
            or a line without ids); committing the step again records
            it. Or it leads back to a signal that neither the log nor the store holds, such as
            a preview or the product of a deleted line, so its dataset is unknown and every
            listing names it; committing the step that makes that signal resolves it. A line
            of another kind, such as a fit or a commit, makes no revision, but is named the
            same way when an input it names is such a signal. Empty
            means that every line of the log is accounted for; a line deleted from the log is
            seen only through the later lines that use what it made.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    revisions: tuple[DatasetRev, ...] = Field(min_length=1)
    unread_lines: tuple[int, ...] = ()


def _named_ids(value: JsonValue) -> tuple[str, ...]:
    values = value if isinstance(value, list) else [value]
    return tuple(item for item in values if isinstance(item, str))


def _given(line: Operation) -> dict[str, JsonValue]:
    """Read the parameters of a line, without validating its step.

    Args:
        line (Operation): The line.

    Returns:
        dict[str, JsonValue]: The parameters by name.

    Raises:
        LogError: The parameters are no JSON object.
    """
    try:
        return _PARAMETERS.validate_json(line.parameters_json)
    except ValidationError as error:
        raise LogError(_no_valid(line), _RESTORE) from error


def _no_valid(line: Operation) -> str:
    return f"operation log line {line.operation_id} holds no valid {line.kind}"


def _inputs_of(line: Operation, step_cls: type[Step]) -> frozenset[str]:
    """Read the ids a recorded step of another unit than prepare names as its inputs.

    Its own results are left out: a fit records the id of a result it may never have stored.

    Args:
        line (Operation): The line.
        step_cls (type[Step]): The class of its kind.

    Returns:
        frozenset[str]: The ids under the class's input fields, such as the ``source`` of a fit
            or the ``target`` of a commit.

    Raises:
        LogError: The parameters are no JSON object, or name an input that is no content id.
    """
    given = _given(line)
    named = frozenset(i for name in input_fields(step_cls) for i in _named_ids(given.get(name)))
    if not all(_CONTENT_ID.fullmatch(i) for i in named):
        raise LogError(_no_valid(line), _RESTORE)
    return named


def _made_by(line: Operation, step_cls: type[Step]) -> tuple[DatasetRev, ...]:
    """Read the revisions a recorded prepare step made, without validating the step.

    The other parameters may no longer validate in this release; the ids still say what the
    revision was made from.

    Args:
        line (Operation): The line.
        step_cls (type[Step]): The class of its kind.

    Returns:
        tuple[DatasetRev, ...]: One revision per id the line records; empty if it records none,
            or names no input under the class's input fields.

    Raises:
        LogError: An id in the line is none; also raised by `_given`.
    """
    given = _given(line)
    try:
        parents = tuple(i for name in input_fields(step_cls) for i in _named_ids(given.get(name)))
        if not parents:
            return ()
        return tuple(
            DatasetRev(
                content_id=made, parents=parents, operation=line.kind, plan_hash=line.plan_hash
            )
            for made in line.result_ids
        )
    except ValidationError as error:
        raise LogError(_no_valid(line), _RESTORE) from error


class _Log(BaseModel):
    """What the operation log says about datasets.

    Attributes:
        made (dict[str, DatasetRev]): The revision of each recorded prepared signal, by id, in
            the order of the line that first made it.
        line_of (dict[str, int]): The ``operation_id`` of that line, by the same id; also of the
            replay that rebuilt a document.
        unread (tuple[tuple[int, frozenset[str]], ...]): The lines that may have made a
            revision but do not say, without those whose step another line records with its
            ids: each ``operation_id``, which a damaged log may hold twice, with every content
            id in the line's parameters.
        rebuilt (tuple[str, ...]): The documents replays rebuilt, in log order; each is stored
            and names its own parents and operation.
        used (tuple[tuple[int, frozenset[str]], ...]): The lines of a known step of another unit
            than prepare, such as a fit or a commit: each ``operation_id`` with the ids the step
            names as its inputs, less those a line records as the result of a step that makes no
            signal, such as a fit, whether it is stored or not. They make no revision, but may be
            all that names a stored one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    made: dict[str, DatasetRev]
    line_of: dict[str, int]
    unread: tuple[tuple[int, frozenset[str]], ...]
    rebuilt: tuple[str, ...]
    used: tuple[tuple[int, frozenset[str]], ...]

    def named(self) -> set[str]:
        """Collect the ids the lines name without saying how they were made.

        Returns:
            set[str]: The parents of the recorded revisions, the ids in the unread lines, the
                rebuilt documents and the inputs of the used lines.
        """
        found = {parent for revision in self.made.values() for parent in revision.parents}
        lines = (*self.unread, *self.used)
        return found.union(self.rebuilt, *(ids for _, ids in lines))


def _read_log(entries: Iterable[Operation]) -> _Log:
    """Sort the lines of the log into revisions and lines that cannot be read.

    A line that records no document made none, and only a step of the prepare unit makes a
    prepared signal. Of the lines of a known step of another unit, such as reads, fits,
    proposals and commits, only the inputs are kept: a stored signal only they name is still a
    revision.

    Args:
        entries (Iterable[Operation]): The log, in write order.

    Returns:
        _Log: The revisions and the unread lines.
    """
    kinds = {step_cls.kind: step_cls for step_cls in registered_steps()}
    made: dict[str, DatasetRev] = {}
    line_of: dict[str, int] = {}
    unread: list[Operation] = []
    rebuilt: list[str] = []
    used: list[tuple[int, frozenset[str]]] = []
    results: set[str] = set()
    for line in entries:
        step_cls = kinds.get(line.kind)
        if line.kind == REPLAY_KIND:
            rebuilt.extend(line.result_ids)
            line_of.update({i: line.operation_id for i in line.result_ids if i not in line_of})
        if step_cls is not None and step_cls.unit != "prepare":
            used.append((line.operation_id, _inputs_of(line, step_cls)))
            if step_cls.unit not in _MAKES_SIGNALS and line.kind != REPLAY_KIND:
                results.update(line.result_ids)
            continue
        if line.records_results and not line.result_ids:
            continue
        revisions = () if step_cls is None else _made_by(line, step_cls)
        if not revisions:
            unread.append(line)
        for revision in revisions:
            made.setdefault(revision.content_id, revision)
            line_of.setdefault(revision.content_id, line.operation_id)
    told = {revision.plan_hash for revision in made.values()}
    untold = tuple(
        (line.operation_id, frozenset(_CONTENT_ID.findall(line.parameters_json)))
        for line in unread
        if line.plan_hash not in told
    )
    return _Log(
        made=made,
        line_of=line_of,
        unread=untold,
        rebuilt=tuple(dict.fromkeys(rebuilt)),
        used=tuple((number, ids - results) for number, ids in used),
    )


def _stored_revision(project: ProjectSession, content_id: str) -> DatasetRev:
    """Read a revision no line of the log made from its stored signal.

    A raw signal is known by its stored type alone; its body is not read.

    Args:
        project (ProjectSession): The bound project.
        content_id (str): Its id.

    Returns:
        DatasetRev: The revision as the signal itself names its parents and operation.

    Raises:
        LineageError: The id is neither recorded nor stored, or is stored and no signal.
        StoreError: The stored object is damaged.
        SchemaError: This release cannot read the stored object.
    """  # noqa: DOC502  # the last two are raised by the store
    if not project.store.contains(content_id):
        problem = f"{content_id} is no revision: no prepare step records it and it is not stored"
        next_step = (
            "commit the step that makes it (for a raw signal: read its file again), then list "
            "the revisions"
        )
        raise LineageError(problem, next_step)
    is_raw = project.store.stored_type(content_id) == RawSignal.DOC_TYPE
    document = None if is_raw else project.store.fetch(content_id, REGISTRY)
    signal = None if document is None else _require_signal(content_id, document)
    if signal is None or isinstance(signal, RawSignal):
        return DatasetRev(content_id=content_id, parents=(), operation=_READ, plan_hash=None)
    return DatasetRev(
        content_id=content_id,
        parents=signal.parents,
        operation=signal.operation.name,
        plan_hash=signal.operation.digest,
    )


def _require_signal(content_id: str, document: Document) -> RawSignal | PreparedSignal:
    if isinstance(document, RawSignal | PreparedSignal):
        return document
    problem = f"{content_id} is a {type(document).DOC_TYPE}, not a revision of a dataset"
    raise LineageError(problem, "name a raw or a prepared signal")


def _ancestry(
    project: ProjectSession, content_id: str, made: Mapping[str, DatasetRev]
) -> dict[str, DatasetRev]:
    """Follow the parents of a revision back to its raw signals.

    Args:
        project (ProjectSession): The bound project.
        content_id (str): The revision to start from.
        made (Mapping[str, DatasetRev]): The revisions the log records.

    Returns:
        dict[str, DatasetRev]: Each revision on the way, the given one included, by id.
    """
    found: dict[str, DatasetRev] = {}
    waiting = [content_id]
    while waiting:
        current = waiting.pop()
        if current in found:
            continue
        revision = made.get(current) or _stored_revision(project, current)
        found[current] = revision
        waiting.extend(reversed(revision.parents))
    return found


def _unrecorded(project: ProjectSession, log: _Log) -> tuple[dict[str, DatasetRev], set[str]]:
    """Look up in the store what the log names as an input but no line of it made.

    Args:
        project (ProjectSession): The bound project.
        log (_Log): The log.

    Returns:
        tuple[dict[str, DatasetRev], set[str]]: The stored revisions, with the stored ones they
            come from; and the lost ids, which are not stored or cannot be read. A stored
            document that is no signal, such as a fit result, is neither.
    """
    stored: dict[str, DatasetRev] = {}
    lost: set[str] = set()
    waiting = sorted(log.named())
    while waiting:
        current = waiting.pop()
        if current in log.made or current in stored or current in lost:
            continue
        if project.store.stored_type(current) not in _MAYBE_SIGNAL:
            continue
        try:
            stored[current] = _stored_revision(project, current)
        except (LineageError, SchemaError, StoreError):
            lost.add(current)
        else:
            waiting.extend(stored[current].parents)
    return stored, lost


def _with_descendants(starts: Iterable[str], known: Mapping[str, DatasetRev]) -> set[str]:
    """Add to some ids every revision made from them, directly or through others.

    Args:
        starts (Iterable[str]): The ids to start from.
        known (Mapping[str, DatasetRev]): The known revisions, by id.

    Returns:
        set[str]: The ids with those of their descendants.
    """
    family = set(starts)
    grown = True
    while grown:  # a log is in parent-first order, so the second pass only confirms the first
        before = len(family)
        family.update(i for i, r in known.items() if not family.isdisjoint(r.parents))
        grown = len(family) > before
    return family


def dataset_revisions(project: ProjectSession, content_id: str) -> DatasetRevisions:
    """List the revisions of the dataset a revision belongs to, from the operation log.

    Any revision names its dataset: the listing holds the raw signals the named one comes from
    and everything made from them, so a merge lists the changes of each raw signal it joins.
    Nothing is re-run and nothing is written. A prepared signal that library code put into the
    store itself has no line in the log; it is listed if a line of the log or the named revision
    leads back to it.

    Args:
        project (ProjectSession): The bound project.
        content_id (str): The content id of any revision of the dataset.

    Returns:
        DatasetRevisions: The revisions, and the log lines that could not be read.

    Raises:
        LineageError: The id names no revision, or its parents lead to no raw signal.
        StoreError: A stored signal the named revision comes from is damaged.
    """  # noqa: DOC502  # StoreError is raised by the store
    log = _read_log(project.operations.entries())
    ancestry = _ancestry(project, content_id, log.made)
    listed = {i: revision for i, revision in ancestry.items() if not revision.parents}
    if not listed:
        problem = f"the parents recorded for {content_id} lead to no raw signal"
        raise LineageError(problem, "restore the operation log from version control")
    stored, lost = _unrecorded(project, log)
    unlogged = {i: revision for i, revision in ancestry.items() if i not in log.made}
    found = {**stored, **unlogged, **log.made}
    place = {i: number for number, i in enumerate(log.rebuilt)}
    in_log = sorted(found, key=lambda i: (log.line_of.get(i, 0), place.get(i, 0)))
    known = {i: found[i] for i in in_log}
    family = _with_descendants(listed, known)
    listed.update({i: revision for i, revision in known.items() if i in family})
    unplaced = _with_descendants(lost, known)
    unread = {log.line_of[i] for i in unplaced if i in log.line_of}
    unread.update(line for line, ids in log.unread if ids & (family | unplaced))
    unread.update(line for line, ids in log.used if ids & unplaced)
    return DatasetRevisions(revisions=tuple(listed.values()), unread_lines=tuple(sorted(unread)))


def read_revision(project: ProjectSession, content_id: str) -> bytes:
    """Give the original bytes of a revision: its canonical JSON envelope.

    A stored revision is read and checked against its id. Any other one is rebuilt by
    re-running the step the log records for it, and its inputs first; the content id is the
    hash of the rebuilt body, so bytes that differ are refused, never returned.

    Args:
        project (ProjectSession): The bound project.
        content_id (str): The revision's content id.

    Returns:
        bytes: The envelope; hashing its document type, MODEL and body gives ``content_id``.

    Raises:
        LineageError: The id names no signal, or its recorded step no longer makes it.
        StoreError: The stored object is damaged.
    """  # noqa: DOC502  # raised by the store, the rebuild and _require_signal
    if project.store.contains(content_id):
        _require_signal(content_id, project.store.fetch(content_id, REGISTRY))
        return project.store.envelope(content_id)
    found = find_candidate(project, content_id, door="library")
    return dump_envelope(_require_signal(content_id, found.document))


@register_step
class ListDatasetRevisions(Step):
    """List the revisions of a dataset; a view, it writes nothing.

    Attributes:
        source (SourceRef): The content id of any revision of the dataset, or the label of its
            raw signal.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "dataset_revisions"
    summary: ClassVar[str] = (
        "List the revisions of a dataset of the bound project: each with its content id, the "
        "revisions it was made from and the operation that made it. A committed prepare step "
        "adds one; notes and QC decisions add none."
    )
    output_model: ClassVar[type[BaseModel]] = DatasetRevisions
    effect: ClassVar[Effect] = "view"

    source: SourceRef

    @override
    def run(
        self, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> DatasetRevisions:
        """Read the listing from the operation log of the bound project.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the listing is the same from every door.

        Returns:
            DatasetRevisions: The revisions of the dataset of ``source``.

        Raises:
            ProjectBindingError: If no bound session's fetch was passed.
        """
        session = getattr(fetch, "__self__", None)
        if not isinstance(session, ProjectSession):
            problem = "the revisions of a dataset are listed only from a bound project"
            raise ProjectBindingError(problem, "bind the project of the dataset and call it again")
        return dataset_revisions(session, self.source)
