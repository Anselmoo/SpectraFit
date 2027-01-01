"""The commit door: `sf.commit`, ``sf project commit`` and the MCP commit tools.

`ProjectCommit` names a result of the bound project by content id. Its `run` finds the
candidate and plans the content ids on its lineage; it writes nothing and replays nothing.
Its commit, in the library runner, calls `commit_result`, which replays the lineage in a fresh
process and stores the result only if the bytes match; that is the one path to
`commit_result`.

The candidate is the document the bound session holds under that id (the notebook and the MCP
server keep what they made). A process that did not make it, such as a CLI command
after ``sf fit fit``, rebuilds it: each `operation` line of the log records the content
ids its step made (`Operation.result_ids`, format 3), so the commit re-runs only the line that
recorded the target, rebuilt from its kind and parameters, checked against its recorded plan
hash and re-run against the inputs the session holds or the store keeps; its output must hold a
document with the target's id. An id no line records is refused at once, with no re-run. Lines
without result ids say nothing about what they made, so for a target no line records they, and only
they, are walked newest first. No re-run that makes the target is a refusal before anything is
written.

Every line the rebuild visits but does not take becomes a `SkippedLine` with its reason
(unknown kind, not an operation step, makes no document, parameters no longer valid, plan hash
differs, input not held, same step as a newer line, re-run raised, id differs); each is logged
at INFO and the refusal, a `LineageError`, names them in its text and carries them in
`skipped`, so a newer line whose re-run raises never hides an older target. Only lines whose
step can hold a document, whose inputs are held and whose plan hash was not re-run already are
re-run. Whatever the candidate came from, it must hash to the
requested id; the store's read check is not relied on, with one exception: a stored document of
an older MODEL that the store migrated on read keeps the id it was stored under and
can no longer hash to it, so its id is the one the store verified against the stored bytes
before the migration.

The rebuild follows a chain of steps: `hold_inputs` re-runs the recorded lines that made a step's
inputs, oldest first, so a fit of a masked signal runs and commits although each command is its own
process. Only an input whose id a line records is rebuilt.
"""

import contextlib
import logging
from types import UnionType
from typing import Annotated, ClassVar, Final, Union, get_args, get_origin, override

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    WithJsonSchema,
)
from pydantic.config import JsonDict

from spectrafit.errors import SchemaError, SpectraFitError
from spectrafit.project.conditions import one_clean_line
from spectrafit.project.hashing import ContentHash, content_hash, plan_hash
from spectrafit.project.identities import Digest
from spectrafit.project.operation_log import Operation
from spectrafit.project.recipe import (
    BrokenLineage,
    Lineage,
    LineageError,
    SkippedLine,
    SkipReason,
    Workspace,
    held_documents,
    input_ids,
    lineage_of,
    step_class,
)
from spectrafit.project.registry import REGISTRY
from spectrafit.project.session import ProjectBindingError, ProjectSession, resolve_step_paths
from spectrafit.schema import Document, canonical_json, parse_json
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, register_step, run_step

_LOG = logging.getLogger(__name__)

_RERUN_ERRORS: Final = (SpectraFitError, ValueError, ArithmeticError, OSError)
"""What a re-run may raise and still be skipped: the library's own refusals, numeric and
validation failures (`FitError`, `numpy.linalg.LinAlgError` and `ValidationError` are
`ValueError`) and file errors; a fault of another class still stops the commit."""

_SHOWN_SKIPS: Final = 20
"""Most skipped lines a refusal names one by one; every skip is logged."""

_NEVER_RE_RUN: Final[frozenset[SkipReason]] = frozenset({"not_an_operation", "makes_no_document"})
"""Skips of a step the walk never re-runs; a refusal counts them instead of naming each."""

MAX_DESCRIPTION: Final = 200
"""Most characters of the description of a stored result."""


def _described(text: str) -> str:
    """Trim the description of a result and require one line of visible characters.

    Args:
        text (str): The text as given.

    Returns:
        str: The text without outer white space.

    Raises:
        ValueError: Nothing is left, more than `MAX_DESCRIPTION` characters are, or one of them
            is a line break, a control character or one that is not shown (`one_clean_line`).
    """
    words = text.strip()
    if not words:
        message = "the description is empty; leave it out, or give one line of text"
        raise ValueError(message)
    if len(words) > MAX_DESCRIPTION:
        message = (
            f"the description has {len(words)} characters, and at most {MAX_DESCRIPTION} are "
            "allowed"
        )
        raise ValueError(message)
    if not one_clean_line(words):
        message = (
            "the description must be one line of visible characters, without line breaks, "
            "control characters or hidden characters"
        )
        raise ValueError(message)
    return words


def _undescribed(description: str | None) -> bool:
    return description is None


def _without_default(schema: JsonDict) -> None:
    """Drop the default None from the schema of an optional text, which allows a text only.

    Args:
        schema (JsonDict): The schema of the field; changed in place.
    """
    schema.pop("default", None)


type Description = Annotated[str, AfterValidator(_described)]
"""What a user says about a stored result: one trimmed line of 1 to `MAX_DESCRIPTION`
characters."""


class Candidate(BaseModel):
    """The document a commit replays and the workspace that resolves its lineage.

    Attributes:
        content_id (ContentHash): The id the commit names. It is the document's content hash,
            except for a stored document migrated from an older MODEL, which keeps the id the
            store verified.
        document (Document): The candidate result.
        workspace (Workspace): The session's workspace; for a rebuilt candidate it also holds
            the re-run step and the documents it made, for a migrated one the document under
            its content hash at this code's schema.
        rebuilt (bool): Whether the candidate was rebuilt by re-running a recorded step.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    document: Document
    workspace: Workspace
    rebuilt: bool


class CommitCandidate(BaseModel):
    """What `ProjectCommit.run` returns: the result to store and the ids on its lineage.

    The candidate itself travels as a private attribute, so it is in no schema and no dump;
    only `plan_commit` sets it, and the library runner reads it with `candidate`.

    Attributes:
        target (ContentHash): Content id of the result, as the commit names it; for a stored
            document migrated from an older version, the id it was stored under.
        documents (tuple[ContentHash, ...]): The content ids the commit stores: the raw
            signals of the lineage, then each step output in step order, the result last
            (under this code's schema, so a migrated result ends in its new id); only the
            target when the lineage is broken.
        spec_key (Digest | None): The SpecKey of the lineage's recipe; None when broken.
        broken (str | None): Why the lineage cannot be followed; the commit then records a
            `broken_lineage` run and stores nothing.
        rebuilt (bool): Whether the result was rebuilt by re-running its recorded step.
        _candidate (Candidate | None): The candidate the plan was made from; set only by
            `carrying`, in no schema and no dump.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    target: ContentHash
    documents: tuple[ContentHash, ...] = Field(min_length=1)
    spec_key: Digest | None = None
    broken: str | None = None
    rebuilt: bool

    _candidate: Candidate | None = PrivateAttr(default=None)

    def carrying(self, candidate: Candidate) -> "CommitCandidate":
        """Attach the candidate this plan was made from; only `plan_commit` calls it.

        Args:
            candidate (Candidate): What `find_candidate` found.

        Returns:
            'CommitCandidate': This plan, now carrying the candidate.
        """
        self._candidate = candidate
        return self

    def candidate(self) -> Candidate:
        """Give the candidate `ProjectCommit.run` found.

        Returns:
            Candidate: The document and the workspace that resolves its lineage.

        Raises:
            TypeError: The value was not made by `ProjectCommit.run` (a wiring fault).
        """
        if self._candidate is None:
            message = "a CommitCandidate carries its candidate only when ProjectCommit made it"
            raise TypeError(message)
        return self._candidate


def _session_of(fetch: FetchDocument | None) -> ProjectSession:
    """Name the bound session whose fetch the runner passed.

    Args:
        fetch (FetchDocument | None): The bound session's fetch.

    Returns:
        ProjectSession: The session.

    Raises:
        ProjectBindingError: No bound session's fetch was passed.
    """
    session = getattr(fetch, "__self__", None)
    if not isinstance(session, ProjectSession):
        problem = "a result is committed only into a bound project"
        raise ProjectBindingError(problem, "bind the project of the result and call it again")
    return session


def _held(session: ProjectSession, target: str) -> Candidate | None:
    """Take the target the session holds or the store keeps, checked against its id.

    A document the session made must hash to the target, and so must a stored document that no
    migration step changed. A document of an older version, of this MODEL or the one before, was
    verified by the store against its stored bytes before its steps ran; it keeps that id
    and enters the workspace under its content hash at this code's schema, which its
    lineage and the replay use. A document that hashes to another id is refused by `_candidate`
    with `LineageError`.

    Args:
        session (ProjectSession): The bound session.
        target (str): The content id the commit names.

    Returns:
        Candidate | None: The candidate; None if neither the session nor the store has it.
    """
    workspace = session.workspace
    held = workspace.documents.get(target)
    if held is not None:
        return _candidate(held, target, workspace, rebuilt=False)
    if not session.store.contains(target):
        return None
    stored = session.store.get_any(target, REGISTRY)
    if stored.content_id == target and stored.migrated:
        document = stored.document
        kept = workspace.with_document(document)
        return Candidate(content_id=target, document=document, workspace=kept, rebuilt=False)
    return _candidate(stored.document, target, workspace, rebuilt=False)


def _skip(operation: Operation, reason: SkipReason, why: str) -> SkippedLine:
    return SkippedLine(
        operation_id=operation.operation_id, kind=operation.kind, reason=reason, why=why
    )


def _holds_document(annotation: object) -> bool:
    """Tell whether a field annotation is a document type or a union with one.

    Args:
        annotation (object): The field's annotation.

    Returns:
        bool: True for a `Document` subclass, or a union naming one.
    """
    if isinstance(annotation, type) and issubclass(annotation, Document):
        return True
    if get_origin(annotation) in {Union, UnionType}:
        return any(_holds_document(member) for member in get_args(annotation))
    return False


def makes_documents(step_cls: type[Step]) -> bool:
    """Tell whether a step's output can hold a document, judged from its output model alone.

    The test is static: the output model is a `Document`, or one of its fields is annotated
    with one, which is where `held_documents` looks. A step that fails it can never make the
    target, so the rebuild does not re-run it.

    Args:
        step_cls (type[Step]): The step class.

    Returns:
        bool: True if a run of the step can hand a document to `held_documents`.
    """
    output = step_cls.output_model
    return issubclass(output, Document) or any(
        _holds_document(field.annotation) for field in output.model_fields.values()
    )


def rebuilt_step(operation: Operation) -> Step | SkippedLine:
    """Rebuild a recorded step that can make documents, or say why the line is skipped.

    Args:
        operation (Operation): One line of the operation log.

    Returns:
        Step | SkippedLine: The step as recorded; a skip for a kind that is not installed, a
            step that is no plain `operation`, an output that holds no document, parameters
            this version no longer accepts, or a plan hash that differs from the recorded one
            (`_plan_hash_skip` names the cause).
    """
    try:
        step_cls = step_class(operation.kind)
    except LineageError:
        return _skip(operation, "unknown_kind", "unknown kind, no installed step has it")
    if step_cls.effect != "operation" or step_cls.blob is not None:
        return _skip(operation, "not_an_operation", "not an operation step, never re-run")
    if not makes_documents(step_cls):
        return _skip(operation, "makes_no_document", "makes no document, never re-run")
    try:
        read = step_cls.model_validate_json(operation.parameters_json)
        step = read.as_recorded(parse_json(operation.parameters_json.encode())) or read
        digest = plan_hash(step)
    except (ValidationError, SchemaError) as error:
        why = f"parameters no longer valid: {error.__class__.__name__}"
        return _skip(operation, "parameters_invalid", why)
    if digest != operation.plan_hash:
        return _plan_hash_skip(operation, step, digest)
    return step


def _plan_hash_skip(operation: Operation, step: Step, digest: str) -> SkippedLine:
    """Say why a recorded line's plan hash differs from the one this release computes.

    The line stores the parameters but not the numerics epoch they were hashed under, so the
    cause is narrowed from the parameters: if the recorded step, read back under this code,
    dumps to the same canonical JSON the line recorded, the parameter tail of the preimage is
    unchanged, so the head differs: the numerics epoch changed between releases, or the line's
    hash was altered. The text names both, since the comparison cannot tell them apart;
    otherwise a parameter or a default changed since the line was written.

    Args:
        operation (Operation): The recorded line.
        step (Step): The step rebuilt from the line's parameters under this code.
        digest (str): The plan hash this release computes for ``step``.

    Returns:
        SkippedLine: ``plan_hash_head`` when the recorded parameters are unchanged, so the
            hash head differs (an epoch change or an altered line), ``plan_hash_differs``
            otherwise.
    """
    head = f"plan hash differs: recorded {operation.plan_hash}, this release computes {digest}"
    parameters = canonical_json(step.recorded_parameters()).decode()
    if parameters == operation.parameters_json:
        why = (
            f"{head}; the recorded parameters are unchanged, so the hash head differs: "
            "the numerics epoch changed since the line was written, or the line was altered"
        )
        return _skip(operation, "plan_hash_head", why)
    why = f"{head} (a parameter or a default changed since the line was written)"
    return _skip(operation, "plan_hash_differs", why)


def _inputs_held(session: ProjectSession, step: Step) -> bool:
    workspace = session.workspace
    return all(
        content_id in workspace.documents or session.store.contains(content_id)
        for content_id in input_ids(step)
    )


def _candidate(
    document: Document, target: str, workspace: Workspace, *, rebuilt: bool
) -> Candidate:
    """Take a document as the candidate only if it hashes to the id the commit names.

    Every candidate comes through here except a stored document migrated from an older MODEL
    (`_held`): the document the session holds, the document the store keeps at this code's
    MODEL, and the document a re-run made. Neither the store's read check nor the key a
    document is held under is relied on.

    Args:
        document (Document): The document found.
        target (str): The content id the commit names.
        workspace (Workspace): The workspace that resolves its lineage.
        rebuilt (bool): Whether a re-run made it.

    Returns:
        Candidate: The candidate.

    Raises:
        LineageError: The document hashes to another id; nothing was written.
    """
    actual = content_hash(document)
    if actual != target:
        problem = (
            f"the document held under {target} hashes to {actual}, so it is not the result "
            "asked for (a stored object was changed, or the session holds another document "
            "under that id); nothing was stored"
        )
        next_step = "restore the object from a backup, or run the step that makes it again"
        raise LineageError(problem, next_step)
    return Candidate(content_id=target, document=document, workspace=workspace, rebuilt=rebuilt)


class _Walk(BaseModel):
    """The state of one newest-first walk over the operation log, rebuilt after each line.

    The walk holds no session: `_take` gets the session and the door as arguments and returns
    the next walk, so the model stays frozen and every field is a plain value.

    Attributes:
        target (str): The content id the commit names.
        follow (bool): Whether a line's missing inputs are rebuilt first; `hold_inputs` turns it
            off for the lines it already takes in order.
        seen (tuple[tuple[str, int], ...]): The plan hash of each step re-run so far, with its
            line, in the order the walk met them.
        skipped (tuple[SkippedLine, ...]): The lines skipped so far, newest first.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    target: str
    follow: bool = True
    seen: tuple[tuple[str, int], ...] = ()
    skipped: tuple[SkippedLine, ...] = ()

    def first_line(self, plan_hash: str) -> int | None:
        """Give the line that first re-ran a step of this plan hash.

        Args:
            plan_hash (str): The step's plan hash.

        Returns:
            int | None: The line's id; None if no line of this plan hash was re-run.
        """
        return next((line for digest, line in self.seen if digest == plan_hash), None)

    def skips(self) -> str:
        """Name each skipped line, the newest first, for the text of a refusal.

        Lines of a step that is never re-run (not an operation step, or one that makes no
        document) are only counted with their kinds, so a log full of reads and commits does
        not push the reason of a fit line out of the shown `_SHOWN_SKIPS`.

        Returns:
            str: The skips joined by semicolons; empty if no line was visited.
        """
        never = [line for line in self.skipped if line.reason in _NEVER_RE_RUN]
        named = [line for line in self.skipped if line.reason not in _NEVER_RE_RUN]
        texts = [line.text() for line in named[:_SHOWN_SKIPS]]
        hidden = len(named) - len(texts)
        if hidden:
            texts.append(f"{hidden} older lines skipped too, see the log")
        if never:
            kinds = ", ".join(sorted({line.kind for line in never}))
            texts.append(f"lines never re-run: {len(never)} ({kinds})")
        return "; ".join(texts)


def _take(
    walk: _Walk, operation: Operation, session: ProjectSession, door: Door
) -> Candidate | _Walk:
    """Re-run one line if it can make the target; log and record the skip otherwise.

    Args:
        walk (_Walk): The walk so far.
        operation (Operation): The line.
        session (ProjectSession): The bound session.
        door (Door): The door that called; passed on to a re-run step.

    Returns:
        Candidate | _Walk: The candidate if this line re-runs to the target; else the next
            walk, with the skip appended and the line's plan hash seen if it was re-run.
    """
    found, walked = _rerun(walk, operation, session, door)
    if isinstance(found, SkippedLine):
        _LOG.info("commit of %s: skipped %s", walk.target, found.text())
        return walked.model_copy(update={"skipped": (*walked.skipped, found)})
    _LOG.info(
        "commit of %s: rebuilt by re-running line %d (%s)",
        walk.target,
        operation.operation_id,
        operation.kind,
    )
    return found


def _rerun(
    walk: _Walk, operation: Operation, session: ProjectSession, door: Door
) -> tuple[Candidate | SkippedLine, _Walk]:
    """Re-run one line and take its output if it holds the target.

    A step whose plan hash an earlier, newer line already re-ran is not re-run: the plan
    hash covers every parameter and input, so the run would make the same documents. A plan
    hash is seen once the line's step is rebuilt and its inputs are held, whether its re-run
    then raises, makes another id or makes the target.

    Args:
        walk (_Walk): The walk so far.
        operation (Operation): The line.
        session (ProjectSession): The bound session.
        door (Door): The door that called; passed on to a re-run step.

    Returns:
        tuple[Candidate | SkippedLine, _Walk]: The candidate, or why the line gives none; and
            the walk with this line's plan hash seen where it was re-run.
    """
    step = rebuilt_step(operation)
    if isinstance(step, SkippedLine):
        return step, walk
    if walk.follow:
        with contextlib.suppress(LineageError):
            hold_inputs(session, step, door=door)
    if not _inputs_held(session, step):
        return _skip(operation, "input_not_held", "input not held in the session or store"), walk
    first = walk.first_line(operation.plan_hash)
    if first is not None:
        return _skip(operation, "same_step", f"same step as line {first}, not re-run"), walk
    seen = (*walk.seen, (operation.plan_hash, operation.operation_id))
    walked = walk.model_copy(update={"seen": seen})
    return _rerun_output(operation, step, session, door, walk.target), walked


def _rerun_output(
    operation: Operation, step: Step, session: ProjectSession, door: Door, target: str
) -> Candidate | SkippedLine:
    """Run a rebuilt step and take the document of its output that hashes to the target.

    Args:
        operation (Operation): The line the step was rebuilt from.
        step (Step): The rebuilt step.
        session (ProjectSession): The bound session.
        door (Door): The door that called; passed on to the step.
        target (str): The content id the commit names.

    Returns:
        Candidate | SkippedLine: The candidate; or a skip if the run raised or made other ids.
    """
    try:
        resolved = resolve_step_paths(step, project=session)
        output = run_step(resolved, type(step).output_model, session.fetch, door=door)
    except _RERUN_ERRORS as error:
        return _skip(operation, "re_run_raised", f"re-run raised {type(error).__name__}: {error}")
    made = held_documents(output)
    for document in made:
        if content_hash(document) == target:
            workspace = session.workspace.with_step(step, made)
            return _candidate(document, target, workspace, rebuilt=True)
    ids = ", ".join(content_hash(document) for document in made)
    return _skip(operation, "id_differs", f"id differs, the re-run made {ids}")


def _missing_inputs(session: ProjectSession, step: Step) -> list[str]:
    """List the inputs of a step that neither the session nor the store holds.

    Args:
        session (ProjectSession): The bound session.
        step (Step): The step.

    Returns:
        list[str]: The content ids, in field order.
    """
    held, store = session.workspace.documents, session.store
    return [i for i in input_ids(step) if i not in held and not store.contains(i)]


def hold_inputs(session: ProjectSession, step: Step, *, door: Door) -> None:
    """Rebuild the inputs of a step that another process made and the log records.

    Each input that neither the session nor the store holds, but whose id a line of the log
    records, is rebuilt with `find_candidate`, which raises `LineageError` when the line no
    longer makes it, and kept in the session with the step that made it. The inputs of those
    lines come first, found by a walk that visits each id once, so neither a long chain nor a
    log whose lines name each other can exhaust the stack. An input no line records is left to
    the step, which refuses it.

    Args:
        session (ProjectSession): The bound session; its workspace gains the rebuilt documents.
        step (Step): The step about to run.
        door (Door): The door that called; passed on to a re-run step.
    """
    missing = _missing_inputs(session, step)
    if not missing:
        return
    lines = {made: line for line in session.operations.entries() for made in line.result_ids}
    order: list[str] = []
    seen: set[str] = set()
    waiting = [(content_id, False) for content_id in reversed(missing)]
    while waiting:
        content_id, inputs_done = waiting.pop()
        if inputs_done:
            order.append(content_id)
        elif content_id in lines and content_id not in seen:
            seen.add(content_id)
            waiting.append((content_id, True))
            maker = rebuilt_step(lines[content_id])
            if isinstance(maker, Step):
                waiting += [(made, False) for made in reversed(_missing_inputs(session, maker))]
    for content_id in order:
        found = find_candidate(session, content_id, door=door, follow=False)
        session.replace_workspace(found.workspace)


def find_candidate(
    session: ProjectSession,
    target: str,
    *,
    door: Door,
    follow: bool = True,
) -> Candidate:
    """Find the result to commit: held by the session, else rebuilt from the log.

    Every line the rebuild does not take is logged at INFO with its reason (silent unless the
    caller configures logging) and named in the refusal when no line makes the target. A line
    whose re-run raises is one such skip, so a newer failing step never hides an older one. A
    held document that hashes to another id is refused by `_candidate` with `LineageError`.

    Args:
        session (ProjectSession): The bound session.
        target (str): The result's content id.
        door (Door): The door that called; passed on to a re-run step.
        follow (bool): Whether the missing inputs of a line are rebuilt first.

    Returns:
        Candidate: The document, the workspace that resolves it and whether it was rebuilt.

    Raises:
        LineageError: Neither the session holds the result nor does a recorded step
            re-run to it; it carries the skipped lines; nothing was written.
    """
    held = _held(session, target)
    if held is not None:
        return held
    entries = session.operations.entries()
    recording = tuple(operation for operation in entries if target in operation.result_ids)
    unrecorded = tuple(operation for operation in entries if not operation.records_results)
    walk = _Walk(target=target, follow=follow)
    for operation in reversed(recording or unrecorded):
        found = _take(walk, operation, session, door)
        if isinstance(found, Candidate):
            return found
        walk = found
    raise LineageError(
        _refusal(walk, recorded=bool(recording), logged=len(entries)),
        "run the step that makes it again, then commit in that session; a fit is committed by its "
        "result_id, not by the content_id of a summary",
        skipped=walk.skipped,
    )


def _refusal(walk: _Walk, *, recorded: bool, logged: int) -> str:
    """Write the problem of a refusal: no line recorded the target, or none re-ran to it.

    Args:
        walk (_Walk): The finished walk, with the lines it skipped.
        recorded (bool): Whether a line records the target among the ids its step made.
        logged (int): How many lines the operation log holds.

    Returns:
        str: The problem text of the refusal; nothing was written.
    """
    skips = walk.skips()
    target = walk.target
    if recorded:
        return (
            f"no recorded step re-runs to {target}: the session does not hold it and the line "
            f"that recorded it no longer makes it ({skips}); nothing was stored"
        )
    if skips:
        found = f"no line records it, and no line without result ids re-runs to it ({skips})"
    elif logged:
        found = f"none of the {logged} lines of the operation log records it"
    else:
        found = "the operation log records no step"
    return f"no recorded step made {target}: {found}; nothing was stored"


def _walk(candidate: Candidate) -> Lineage | BrokenLineage:
    try:
        return lineage_of(candidate.document, candidate.workspace)
    except LineageError as error:
        return BrokenLineage(content_id=content_hash(candidate.document), reason=error.problem)


def broken_at(candidate: Candidate) -> ContentHash | None:
    """Name the document at which the lineage of a candidate stops.

    Args:
        candidate (Candidate): What `find_candidate` found.

    Returns:
        ContentHash | None: Its content id; None when the lineage is whole.
    """
    found = _walk(candidate)
    return found.content_id if isinstance(found, BrokenLineage) else None


def plan_commit(candidate: Candidate) -> CommitCandidate:
    """Plan the content ids a commit of the candidate stores, from its lineage.

    Args:
        candidate (Candidate): What `find_candidate` found.

    Returns:
        CommitCandidate: The plan, carrying the candidate for the runner.
    """
    target = candidate.content_id
    found = _walk(candidate)
    if isinstance(found, BrokenLineage):
        plan = CommitCandidate(
            target=target, documents=(target,), broken=found.reason, rebuilt=candidate.rebuilt
        )
    else:
        roots = tuple(root.content_id for root in found.recipe.roots)
        plan = CommitCandidate(
            target=target,
            documents=tuple(dict.fromkeys((*roots, *found.step_outputs))),
            spec_key=found.recipe.spec_key(),
            rebuilt=candidate.rebuilt,
        )
    return plan.carrying(candidate)


@register_step
class ProjectCommit(Step):
    """Store a result of the bound project once it replays in a fresh process.

    Attributes:
        unit (ClassVar[Unit]): Project.
        kind (ClassVar[str]): ``commit``.
        summary (ClassVar[str]): The tool description.
        output_model (ClassVar[type[BaseModel]]): `CommitCandidate`.
        effect (ClassVar[Effect]): `files`: the commit writes into the object store and the
            run ledger, then one Operation that names the run.
        target (ContentHash): Content id of the result, such as the ``result_id`` of a fit.
        description (Description | None): One line of the user's words about the result, kept with
            this step in the operation log and nowhere else, so the result, its id and its digests
            do not depend on it. None, the default, is left out of the record, which is then the
            record of a step that had no such field. Its schema is that of a text, so every door
            takes it as one.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "commit"
    summary: ClassVar[str] = (
        "Store a result of the bound project by its content id, only if it replays from its "
        "stored raw signals in a fresh process. A result made in another process is rebuilt by "
        "re-running its recorded step."
    )
    output_model: ClassVar[type[BaseModel]] = CommitCandidate
    effect: ClassVar[Effect] = "files"

    target: ContentHash
    description: Annotated[Description | None, WithJsonSchema({"type": "string"})] = Field(
        default=None,
        exclude_if=_undescribed,
        json_schema_extra=_without_default,
        description=(
            f"One line about the result, at most {MAX_DESCRIPTION} characters. It cannot be "
            "changed later and goes along when the project is shared."
        ),
    )

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> CommitCandidate:
        """Find the result and plan the content ids its commit stores; write nothing.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): The door that called; passed on to a re-run step.

        Returns:
            CommitCandidate: The plan, carrying the candidate for the runner.
        """
        return plan_commit(find_candidate(_session_of(fetch), self.target, door=door))
