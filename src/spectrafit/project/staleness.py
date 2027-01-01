"""Which runs are stale, numerics-behind or only seed-drifted.

Documents never change (their id is the hash of their bytes), so an input changes only when another
document takes its place. `Supersede` records that in the operation log, and so does a replay for
each run it rebuilds. The newest line wins: a document that takes a place is itself the newest one
from then on, so the same step with the two ids swapped takes a replacement back. A document that
takes its own place is just put back in use.

Everything else is computed, never stored. Let $S$ be the superseded documents. A document is

- ``stale`` if one of its inputs is in $S$ or is itself stale, through any number of steps;
- ``numerics-behind`` if it is not stale and it, or a document it was made from, was made at an
  older `NUMERICS_EPOCH`: this version may calculate another number from the same inputs;
- ``seed-drifted`` if it is neither and a run it took its start values from (``seeded_from``)
  is in $S$, stale or seed-drifted, or one of its inputs is seed-drifted;
- ``current`` otherwise.

A numerics-behind result stays as it is: stored, readable and evidence of the version that made
it. Start values are no evidence. So both states are shown and block nothing. A stale input does
block: a run made from it would be stale from its first moment, so `birth_check` refuses the
commit of such a step and of such a result with `StaleAtBirth`.
"""

import graphlib
from collections.abc import Iterable, Mapping
from typing import ClassVar, Final, Literal, Self, override

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
)

from spectrafit.errors import LogError, SpectraFitError
from spectrafit.project.commit_step import ProjectCommit, makes_documents
from spectrafit.project.document_index import bound_session
from spectrafit.project.hashing import ContentHash, known_epochs, recorded_plan_hash
from spectrafit.project.operation_log import LogCheck, Operation
from spectrafit.project.recipe import LineageError, input_fields, input_ids
from spectrafit.project.registry import REGISTRY
from spectrafit.project.session import ProjectSession
from spectrafit.project.tiers import DerivedTable, ModelledResult, PreparedSignal, RawSignal
from spectrafit.schema import Document
from spectrafit.steps import (
    Door,
    Effect,
    FetchDocument,
    Step,
    Unit,
    register_step,
    registered_steps,
)

REPLAY_KIND: Final = "replay"
"""The kind of the step that rebuilds a stale closure (`spectrafit.project.replay_step`)."""

SEED_FIELD: Final = "seeded_from"
"""The field of a step that names the run its start values came from; never an input."""

_PARAMETERS: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])
_RESTORE: Final = "restore the log from version control"
_MAKE: Final = "commit the step that makes it, then try again"

type RunState = Literal["current", "stale", "numerics-behind", "seed-drifted"]
"""What changed since a run was made: its inputs, the calculation or only its start values."""


class StaleAtBirth(SpectraFitError):  # noqa: N818  # the name says what is wrong
    """A run would be stale from its first moment, because one of its inputs already is."""


class Origin(BaseModel):
    """What a document was made from.

    Attributes:
        parents (tuple[ContentHash, ...]): Its inputs; none for a raw signal.
        seed (ContentHash | None): The run its start values came from.
        epoch (int | None): The numerics epoch its step ran at; None for a document made from no
            other one, whose numbers no step calculated, and where nothing tells the epoch.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    parents: tuple[ContentHash, ...] = ()
    seed: ContentHash | None = None
    epoch: int | None = None

    def seeds(self) -> tuple[ContentHash, ...]:
        """Give the seed as a tuple, as the parents are.

        Returns:
            tuple[ContentHash, ...]: The seed, or nothing.
        """
        return () if self.seed is None else (self.seed,)


def _undescribed(description: str | None) -> bool:
    return description is None


class StateOfRun(BaseModel):
    """The state of one run, or of any other document of the project.

    Attributes:
        content_id (ContentHash): The document.
        state (RunState): Its state.
        because (tuple[ContentHash, ...]): The replaced documents it was made from if it is stale,
            the ones of an older numerics epoch, itself among them, if it is numerics-behind, the
            changed runs it was seeded from if it is seed-drifted; empty if it is current.
        superseded_by (ContentHash | None): The document that took its place, if one did.
        description (str | None): What was said about it when it was stored, the newest such text
            (`descriptions_in`); None, and left out of the JSON, if nothing was said.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    state: RunState
    because: tuple[ContentHash, ...] = ()
    superseded_by: ContentHash | None = None
    description: str | None = Field(default=None, exclude_if=_undescribed)


class RunStates(BaseModel):
    """The states of some runs.

    Attributes:
        runs (tuple[StateOfRun, ...]): One entry per run, in the order they were stored.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    runs: tuple[StateOfRun, ...]


def states_of(
    origins: Mapping[str, Origin], successors: Mapping[str, str]
) -> dict[str, StateOfRun]:
    """Compute the state of every document of a lineage graph.

    Args:
        origins (Mapping[str, Origin]): The documents, with every input and seed they name.
        successors (Mapping[str, str]): The superseded documents, each with its successor.

    Returns:
        dict[str, StateOfRun]: The states, by content id.
    """
    stale: dict[str, tuple[str, ...]] = {}
    behind: dict[str, tuple[str, ...]] = {}
    drifted: dict[str, tuple[str, ...]] = {}
    now = known_epochs()[-1]
    states: dict[str, StateOfRun] = {}
    made_from = {i: (*o.parents, *o.seeds()) for i, o in origins.items()}
    for node in in_order(made_from):
        origin = origins[node]
        replaced: list[str] = []
        older: list[str] = []
        seeds: list[str] = []
        for parent in origin.parents:
            if parent in successors:
                replaced.append(parent)
            replaced += stale[parent]
            older += behind[parent]
            seeds += drifted[parent]
        seeds += (s for s in origin.seeds() if s in successors or stale[s] or drifted[s])
        if origin.epoch is not None and origin.epoch < now:
            older.append(node)
        stale[node] = tuple(dict.fromkeys(replaced))
        behind[node] = tuple(dict.fromkeys(older))
        drifted[node] = tuple(dict.fromkeys(seeds))
        states[node] = StateOfRun(
            content_id=node,
            state=_state_of(stale=stale[node], behind=behind[node], drifted=drifted[node]),
            because=stale[node] or behind[node] or drifted[node],
            superseded_by=successors.get(node),
        )
    return states


def _state_of(
    *, stale: tuple[str, ...], behind: tuple[str, ...], drifted: tuple[str, ...]
) -> RunState:
    """Name the state by the weightiest reason: what must be redone comes before what may be.

    Args:
        stale (tuple[str, ...]): The replaced documents it was made from.
        behind (tuple[str, ...]): The documents of an older numerics epoch it rests on.
        drifted (tuple[str, ...]): The changed runs it was seeded from.

    Returns:
        RunState: The state.
    """
    if stale:
        return "stale"
    if behind:
        return "numerics-behind"
    return "seed-drifted" if drifted else "current"


def in_order(needs: Mapping[str, Iterable[str]]) -> tuple[str, ...]:
    """Put the nodes of a graph in an order in which each comes after the ones it needs.

    Args:
        needs (Mapping[str, Iterable[str]]): What each node needs.

    Returns:
        tuple[str, ...]: Every node once.

    Raises:
        LogError: Nodes need each other in a circle, which no sequence of commits can record.

    Examples:
        >>> in_order({"fit": ["mask"], "mask": ["raw"], "raw": []})
        ('raw', 'mask', 'fit')
    """
    try:
        return tuple(graphlib.TopologicalSorter(needs).static_order())
    except graphlib.CycleError as error:
        problem = "the operation log names documents that were made from each other"
        raise LogError(problem, _RESTORE) from error


def superseded(successors: Mapping[str, str], old: str, new: str) -> dict[str, str]:
    """Put a document in the place of another one.

    Args:
        successors (Mapping[str, str]): The replacements so far.
        old (str): The document that is replaced; ``new`` itself to put it back in use.
        new (str): The document that is the newest one from now on.

    Returns:
        dict[str, str]: The replacements afterwards; following them never runs in a circle,
            because ``new`` has no successor.

    Examples:
        >>> first = superseded({}, "a", "b")
        >>> superseded(first, "b", "a")
        {'b': 'a'}
        >>> superseded(first, "a", "a")
        {}
    """
    after = {**successors, old: new}
    after.pop(new, None)
    return after


_PARAMETERS: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])
_REPLACED: Final[TypeAdapter[tuple[ContentHash, ...]]] = TypeAdapter(tuple[ContentHash, ...])
"""The old runs a recorded replay rebuilt, in the order of the line's results."""


def _recorded[S: Step](step_cls: type[S], line: Operation) -> S:
    """Read the step a line of the log records.

    Args:
        step_cls (type[S]): The class of its kind.
        line (Operation): The line.

    Returns:
        S: The step.

    Raises:
        LogError: The line's parameters are not those of the step.
    """
    try:
        return step_cls.model_validate_json(line.parameters_json)
    except ValidationError as error:
        problem = f"operation log line {line.operation_id} holds no valid {line.kind}"
        raise LogError(problem, _RESTORE) from error


def successors_in(entries: Iterable[Operation]) -> dict[str, str]:
    """Read which documents took the place of others, from the operation log.

    Args:
        entries (Iterable[Operation]): The lines of the log, in write order.

    Returns:
        dict[str, str]: The successor of each superseded document.

    Raises:
        LogError: A line of a supersession or a replay does not say what it replaced.
    """
    found: dict[str, str] = {}
    for line in entries:
        try:
            if line.kind == Supersede.kind:
                step = _recorded(Supersede, line)
                found = superseded(found, step.old, step.new)
            elif line.kind == REPLAY_KIND:
                recorded = _PARAMETERS.validate_json(line.parameters_json)
                old = _REPLACED.validate_python(recorded.get("replaces"))
                for before, after in zip(old, line.result_ids, strict=True):
                    found = superseded(found, before, after)
        except ValueError as error:
            problem = f"operation log line {line.operation_id} holds no valid {line.kind}"
            raise LogError(problem, _RESTORE) from error
    return found


def descriptions_in(project: ProjectSession, entries: Iterable[Operation]) -> dict[str, str]:
    """Read what was said about the stored results, from the operation log.

    A line cannot be changed, so storing a result again with another description is how one is
    corrected: the newest description counts. Storing it again without one takes none away.
    A line whose run the ledger does not hold describes nothing: which result it stored is unknown.
    A damaged line of a stored result is a `LogError` (`_recorded`).

    Args:
        project (ProjectSession): The bound project, whose run ledger names the result a line
            stored.
        entries (Iterable[Operation]): The lines of the log, in write order.

    Returns:
        dict[str, str]: The newest description of each result that has one, by content id.
    """
    results: dict[str | None, str | None] = {
        entry.run_id: entry.content_id for entry in project.runs.entries() if entry.stored
    }
    found: dict[str, str] = {}
    for line in entries:
        if line.kind != ProjectCommit.kind:
            continue
        step = _recorded(ProjectCommit, line)
        if step.description is not None:
            content_id = results.get(line.run_id)
            if content_id is not None:
                found[content_id] = step.description
    return found


class Lineages(BaseModel):
    """The lineage of some documents of a project, and what was replaced since.

    Attributes:
        origins (dict[str, Origin]): Each document and everything it leads to: its inputs, its
            seed and its successor, and theirs.
        successors (dict[str, str]): The successor of each superseded document of the project.
        untraced (tuple[str, ...]): The documents nobody knows the inputs of: neither stored nor
            made by a recorded step. They count as made from nothing.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    origins: dict[str, Origin]
    successors: dict[str, str]
    untraced: tuple[str, ...]

    def traced(self) -> Self:
        """Require that every state is certain.

        Returns:
            Self: The same lineage.

        Raises:
            LineageError: The lineage leads to a document nobody knows the inputs of, so a
                replaced document may hide behind it.
        """
        if self.untraced:
            problem = f"{self.untraced[0]} is neither stored nor made by a recorded step"
            raise LineageError(problem, _MAKE)
        return self

    def state(self, content_id: str) -> StateOfRun:
        """Give the state of one of the documents.

        Args:
            content_id (str): Its id.

        Returns:
            StateOfRun: Its state.
        """
        return states_of(self.origins, self.successors)[content_id]

    def newest(self, content_id: str) -> str:
        """Follow the successors of a document to the one nothing replaced.

        Args:
            content_id (str): Its id.

        Returns:
            str: The newest document in its place; the document itself if nothing replaced it.
        """
        while content_id in self.successors:
            content_id = self.successors[content_id]
        return content_id

    def stale_closure(self, content_id: str) -> tuple[str, ...]:
        """List what must be rebuilt so that a document rests on current inputs only.

        The walk goes upstream: from a superseded document to its successor, from any other one to
        its inputs. A seed is no input, so it is neither followed nor rebuilt.

        Args:
            content_id (str): The document.

        Returns:
            tuple[str, ...]: The stale documents, inputs before what was made from them, the
                newest one in the place of ``content_id`` last; empty if that one is not stale.
        """
        needs: dict[str, tuple[str, ...]] = {}
        waiting = [content_id]
        while waiting:
            node = waiting.pop()
            if node not in needs:
                successor = self.successors.get(node)
                needs[node] = self.origins[node].parents if successor is None else (successor,)
                waiting += needs[node]
        states = states_of(self.origins, self.successors)
        return tuple(
            node
            for node in in_order(needs)
            if node not in self.successors and states[node].state == "stale"
        )


def _recorded_epoch(line: Operation) -> int | None:
    """Find the numerics epoch a line of the log was written at, from its digest.

    Args:
        line (Operation): The line; its digest covers its kind, its parameters and the epoch.

    Returns:
        int | None: The epoch; None if the digest fits none this version knows, as for a line of a
            later version.
    """
    epochs = reversed(known_epochs())
    written = (line.kind, line.parameters_json)
    return next((e for e in epochs if recorded_plan_hash(*written, e) == line.plan_hash), None)


def _recorded_origin(line: Operation, step_cls: type[Step]) -> Origin:
    """Read what a recorded step made its document from, without validating the step.

    Args:
        line (Operation): The line.
        step_cls (type[Step]): The class of its kind.

    Returns:
        Origin: The ids in the step's input fields, its seed and, for a step with inputs, its epoch.

    Raises:
        LogError: The line's parameters are no JSON object, or name no content ids there.
    """
    try:
        given = _PARAMETERS.validate_json(line.parameters_json)
        parents: list[JsonValue] = []
        for name, many in input_fields(step_cls).items():
            value = given.get(name)
            parents += value if many and isinstance(value, list) else [value]
        epoch = _recorded_epoch(line) if parents else None
        return Origin.model_validate(
            {"parents": parents, "seed": given.get(SEED_FIELD), "epoch": epoch}
        )
    except ValidationError as error:
        problem = f"operation log line {line.operation_id} holds no valid {line.kind}"
        raise LogError(problem, _RESTORE) from error


def _document_origin(project: ProjectSession, content_id: str) -> Origin | None:
    """Read what a document that no line of the log made was made from.

    Args:
        project (ProjectSession): The bound project.
        content_id (str): Its id.

    Returns:
        Origin | None: Its parents, and the seed and the epoch of the step that made it, as the
            session or the store holds them; None if neither holds the document.
    """
    held = project.workspace.documents.get(content_id)
    if held is None and not project.store.contains(content_id):
        return None
    if held is None and project.store.stored_type(content_id) == RawSignal.DOC_TYPE:
        return Origin()
    document = project.store.fetch(content_id, REGISTRY) if held is None else held
    if not isinstance(document, PreparedSignal | ModelledResult | DerivedTable):
        return Origin()
    return _origin_by_step(project, document)


def _origin_by_step(
    project: ProjectSession, document: PreparedSignal | ModelledResult | DerivedTable
) -> Origin:
    """Read what a document was made from and by the step it names.

    The kept step is read as written, never as a present step: one of an older epoch, which this
    version does not run, still tells its seed.

    Args:
        project (ProjectSession): The bound project.
        document (PreparedSignal | ModelledResult | DerivedTable): The document.

    Returns:
        Origin: Its parents, and the seed and the epoch as far as the step is held or kept.
    """
    workspace, digest = project.workspace, document.operation.digest
    epoch = workspace.epoch_of(document)
    held = workspace.steps.get(digest)
    if held is not None:
        seed = getattr(held, SEED_FIELD, None)
        return Origin(parents=document.parents, seed=seed, epoch=epoch)
    kept = None if workspace.plans is None else workspace.plans.kept(digest)
    seed = None if kept is None else kept.parameters.get(SEED_FIELD)
    return Origin.model_validate({"parents": document.parents, "seed": seed, "epoch": epoch})


def makers_in(entries: Iterable[Operation]) -> dict[str, Operation]:
    """Find the line that made each recorded document; a replay is no step of its own.

    Args:
        entries (Iterable[Operation]): The lines of the log, in write order.

    Returns:
        dict[str, Operation]: The newest line of each document, by content id.
    """
    return {made: line for line in entries if line.kind != REPLAY_KIND for made in line.result_ids}


def lineages(
    project: ProjectSession, content_ids: Iterable[str], entries: tuple[Operation, ...]
) -> Lineages:
    """Read the lineage of some documents from the operation log, the session and the store.

    Args:
        project (ProjectSession): The bound project.
        content_ids (Iterable[str]): The documents.
        entries (tuple[Operation, ...]): The lines of the operation log.

    Returns:
        Lineages: Their lineage, and every replacement the log records.
    """
    kinds = {step_cls.kind: step_cls for step_cls in registered_steps()}
    makers = makers_in(entries)
    successors = successors_in(entries)
    origins: dict[str, Origin] = {}
    untraced: list[str] = []
    waiting = list(content_ids)
    while waiting:
        node = waiting.pop()
        if node in origins:
            continue
        line = makers.get(node)
        step_cls = None if line is None else kinds.get(line.kind)
        if line is None or step_cls is None:
            origin = _document_origin(project, node)
        else:
            origin = _recorded_origin(line, step_cls)
        if origin is None:
            untraced.append(node)
            origin = Origin()
        origins[node] = origin
        waiting += (*origin.parents, *origin.seeds())
        if node in successors:
            waiting.append(successors[node])
    return Lineages(origins=origins, successors=successors, untraced=tuple(untraced))


def birth_check(project: ProjectSession, step: Step, rule: LogCheck | None) -> LogCheck | None:
    """Add to the rule of a commit that what it makes must not be stale from the start.

    The check runs before the step and again under the append lock, so an input another process
    superseded meanwhile is refused too. A project whose log records no replacement has no stale
    document, so only the seed of a step is looked up there.

    Args:
        project (ProjectSession): The bound project.
        step (Step): The step to commit, its labels resolved.
        rule (LogCheck | None): The rule the commit has already.

    Returns:
        LogCheck | None: Both rules for a step that makes a document, for the commit of a result
            and for a `Supersede`; the given one for every other step.
    """
    seed = _seed_of(project, step)
    makes = type(step).effect == "operation" and makes_documents(type(step))
    if not (makes or isinstance(step, ProjectCommit | Supersede)):
        return rule

    def check(entries: tuple[Operation, ...]) -> None:
        if rule is not None:
            rule(entries)
        if seed is not None:
            _require_known(project, (seed,), entries)
        if isinstance(step, Supersede):
            _check_supersession(project, step, entries)
        elif successors_in(entries):
            _check_inputs(project, step, entries)

    return check


def _seed_of(project: ProjectSession, step: Step) -> ContentHash | None:
    """Name the run a step, or the preview a commit stores, took its start values from.

    Args:
        project (ProjectSession): The bound project.
        step (Step): The step.

    Returns:
        ContentHash | None: The run; None for none, and for a result that is not held in the
            session, whose seed was looked up when its step was recorded.
    """
    maker: Step | None = step
    if isinstance(step, ProjectCommit):
        held = project.workspace.documents.get(step.target)
        fitted = isinstance(held, ModelledResult)
        maker = project.workspace.steps.get(held.operation.digest) if fitted else None
    seed = getattr(maker, SEED_FIELD, None)
    return seed if isinstance(seed, str) else None


def _check_inputs(project: ProjectSession, step: Step, entries: tuple[Operation, ...]) -> None:
    """Refuse a step with a replaced or a stale input, or the commit of a stale result.

    A document nobody knows the inputs of does not stop the work that needs it: its own id is
    looked up among the replaced ones, and what it was made from cannot be told.

    Args:
        project (ProjectSession): The bound project.
        step (Step): The step.
        entries (tuple[Operation, ...]): The lines of the operation log.

    Raises:
        StaleAtBirth: What the step makes or stores would be stale.
    """
    ids = input_ids(step)
    found = lineages(project, ids, entries)
    for content_id in ids:
        given = found.state(content_id)
        if given.state == "stale":
            causes = ", ".join(given.because)
            problem = f"{content_id} is stale: it was made from {causes}, which was superseded"
            raise StaleAtBirth(problem, f"replay it: sf project replay --target {content_id}")
        if given.superseded_by is not None and not isinstance(step, ProjectCommit):
            problem = f"the input {content_id} was superseded, so the result would be stale"
            raise StaleAtBirth(problem, f"use {found.newest(content_id)} instead")


def _require_known(
    project: ProjectSession, content_ids: Iterable[str], entries: tuple[Operation, ...]
) -> None:
    """Refuse a document that another process could not look up, such as a preview.

    Args:
        project (ProjectSession): The bound project.
        content_ids (Iterable[str]): The documents.
        entries (tuple[Operation, ...]): The lines of the operation log.

    Raises:
        LineageError: One of them is neither stored nor made by a recorded step.
    """
    makers = makers_in(entries)
    for content_id in content_ids:
        if content_id not in makers and not project.store.contains(content_id):
            problem = f"{content_id} is neither stored nor made by a recorded step"
            raise LineageError(problem, _MAKE)


def _check_supersession(
    project: ProjectSession, step: "Supersede", entries: tuple[Operation, ...]
) -> None:
    """Refuse a replacement that is stale itself; both documents must be known to the project.

    Args:
        project (ProjectSession): The bound project.
        step ('Supersede'): The replacement.
        entries (tuple[Operation, ...]): The lines of the operation log.

    Raises:
        LineageError: A document is put back in use that nothing took the place of.
        StaleAtBirth: The new document would be stale: one of its inputs was replaced, also by this
            very step, as when it was made from the old document.
    """
    _require_known(project, (step.old, step.new), entries)
    found = lineages(project, (step.old, step.new), entries)
    if step.old == step.new and step.new not in found.successors:
        problem = f"nothing took the place of {step.new}"
        raise LineageError(problem, "name the document it replaces as old")
    after = superseded(found.successors, step.old, step.new)
    if states_of(found.origins, after)[step.new].state == "stale":
        problem = f"{step.new} would be stale itself: it was made from a superseded document"
        hint = (
            "name a document made from current inputs only, or one document twice to use it again"
        )
        raise StaleAtBirth(problem, hint)


class Supersession(BaseModel):
    """What a `Supersede` records.

    Attributes:
        old (ContentHash): The document that is replaced.
        new (ContentHash): The document in its place; the same one if it is put back in use.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    old: ContentHash
    new: ContentHash


@register_step
class Supersede(Step):
    """Record that a document takes the place of another one, so runs made from it are stale.

    Attributes:
        old (ContentHash): The document that is no longer the one to use.
        new (ContentHash): The document to use instead, of the same kind: both signals, or both
            fit results. It must not be made from ``old``. The same id twice puts a replaced
            document back in use.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "supersede"
    summary: ClassVar[str] = (
        "Record that one document of the bound project takes the place of another, such as a "
        "corrected file or mask. Every run made from the old one is stale from then on, and replay "
        "rebuilds it; nothing is deleted. The same id twice puts a replaced document back in use."
    )
    output_model: ClassVar[type[BaseModel]] = Supersession
    effect: ClassVar[Effect] = "operation"

    old: ContentHash
    new: ContentHash

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> Supersession:
        """Check that the new document can stand where the old one stood; write nothing.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the answer is the same from every door.

        Returns:
            Supersession: The replacement.

        Raises:
            LineageError: The two are of different kinds.
        """
        project = bound_session(fetch, "a document is superseded")
        old, new = _kind_of(project.fetch(self.old)), _kind_of(project.fetch(self.new))
        if old != new:
            problem = f"{self.old} is a {old} and {self.new} is a {new}"
            raise LineageError(problem, "supersede a signal by a signal and a result by a result")
        return Supersession(old=self.old, new=self.new)


def _kind_of(document: Document) -> str:
    if isinstance(document, RawSignal | PreparedSignal):
        return "signal"
    return type(document).DOC_TYPE


@register_step
class ShowRunStates(Step):
    """Show which runs are current, stale, numerics-behind or seed-drifted; it writes nothing.

    Each run comes with its description, if it was stored with one.

    Attributes:
        target (ContentHash | None): One document; None shows every run the project stored.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "run_states"
    summary: ClassVar[str] = (
        "Show which stored runs of the bound project are current, stale, numerics-behind or "
        "seed-drifted, and why. Stale: an input was superseded, so replay the run. "
        "Numerics-behind: an older calculation made it; it stays valid, and its steps run again "
        "give the numbers of this version. Seed-drifted: only the run its start values came from "
        "changed, which needs nothing."
    )
    output_model: ClassVar[type[BaseModel]] = RunStates
    effect: ClassVar[Effect] = "view"

    target: ContentHash | None = Field(
        default=None, description="One document; left out, every stored run."
    )

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> RunStates:
        """Compute the states from the operation log of the bound project.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the states are the same from every door.

        Returns:
            RunStates: The states.
        """
        project = bound_session(fetch, "runs have a state")
        wanted = (self.target,) if self.target is not None else stored_runs(project)
        entries = project.operations.entries()
        found = lineages(project, wanted, entries).traced()
        states = states_of(found.origins, found.successors)
        described = descriptions_in(project, entries)
        return RunStates(
            runs=tuple(
                states[content_id].model_copy(update={"description": described.get(content_id)})
                for content_id in wanted
            )
        )


def stored_runs(project: ProjectSession) -> tuple[ContentHash, ...]:
    """List the results the run ledger says were stored, in that order, each once.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        tuple[ContentHash, ...]: Their content ids.
    """
    ids = (entry.content_id for entry in project.runs.entries() if entry.stored)
    return tuple(dict.fromkeys(content_id for content_id in ids if content_id is not None))
