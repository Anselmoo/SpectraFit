"""Store a result only if it replays from its lineage in a fresh process.

`commit_result` is the library function behind the ``sf.commit`` door (`ProjectCommit`);
the library runner is its one caller. It walks the candidate's lineage
back to raw signals, stores those raw signals (the fresh process reads them from the store),
replays the recipe in a new Python process
and stores the candidate, its intermediate documents and their steps only if the new
process makes the same bytes at every step. Otherwise no step output is stored and the run
ledger records why: broken lineage (an array edited outside a step, a step nobody kept or a
kept step that can no longer be read) or not reproducible.

Replay starts at the stored raw signal, not at the raw file: the store is the
trust root. A raw signal that was not in the store before the commit cannot be told
from an edited copy, because a raw signal does not record how its file was read; the entry
then carries the flag ``raw_not_stored_when_read``, and so does every later entry that
uses it.
"""

from collections import Counter
from collections.abc import Callable
from typing import Final

from pydantic import BaseModel, ConfigDict

from spectrafit.errors import SpectraFitError
from spectrafit.project.hashing import content_hash, plan_hash
from spectrafit.project.identities import RunId, new_run_id, result_digest
from spectrafit.project.ledger import RunEntry, RunFlag, RunLedger, RunStatus
from spectrafit.project.recipe import (
    BrokenLineage,
    Lineage,
    LineageError,
    PlanStore,
    Workspace,
    documents_on_path,
    lineage_of,
)
from spectrafit.project.refs import RefStore, head_name, verdict_name
from spectrafit.project.replay import ReplayFailure, ReplayReport, replay_fresh
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import (
    DerivedTable,
    ModelledResult,
    PreparedSignal,
    RawSignal,
    check_subtraction_copy,
)
from spectrafit.schema import Document

MERGE_KIND: Final = "merge"
"""The operation name of the merge step (`spectrafit.prep.merge.Merge.kind`)."""

_OLD_NAMES: Final = (
    "this fit was recorded with other names for its solver options, so it cannot be replayed "
    "byte for byte; fit again to commit it"
)


class CommitSetupError(SpectraFitError, ValueError):
    """The workspace has no object store or no plan store to commit into."""


class _Targets(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    store: ObjectStore
    plans: PlanStore


def _targets(workspace: Workspace) -> _Targets:
    if workspace.store is None or workspace.plans is None:
        problem = "the workspace has no object store or no plan store"
        raise CommitSetupError(problem, "open the project before committing")
    return _Targets(store=workspace.store, plans=workspace.plans)


def _step_name(lineage: Lineage, index: int) -> str:
    """Give the effective name a step of a lineage has where no list stores one.

    Args:
        lineage (Lineage): The lineage.
        index (int): The step's position.

    Returns:
        str: The kind if it occurs once, else the kind and its count up to this step.
    """
    kinds = [step.kind for step in lineage.recipe.steps]
    kind = kinds[index]
    if Counter(kinds)[kind] == 1:
        return kind
    return f"{kind}_{kinds[: index + 1].count(kind)}"


_MISMATCH: Final = "the fresh replay made a different result"
"""How the reason of a replay that does not give the session's object starts."""


def broken_lineage(entry: RunEntry) -> bool:
    """Tell whether a run was refused because its lineage does not make the object.

    True for a lineage that cannot be walked (status ``broken_lineage``) and for one whose
    replay ran and made another result, such as after an array edited with NumPy between two
    steps. False for a stored run and for a replay process that failed, which says nothing
    about the lineage.

    Args:
        entry (RunEntry): The ledger entry of the attempt.

    Returns:
        bool: True if a refusal of this entry is to be called `BrokenLineage`.
    """
    if entry.status == "broken_lineage":
        return True
    return entry.status == "not_reproducible" and str(entry.reason).startswith(_MISMATCH)


def _mismatch(lineage: Lineage, replayed: tuple[str, ...]) -> str:
    for index, (held, made) in enumerate(zip(lineage.step_outputs, replayed, strict=True)):
        if held != made:
            name = _step_name(lineage, index)
            return (
                f"{_MISMATCH} at step {index + 1} ({name}); "
                "the session's object was not made by its recorded steps"
            )
    return _MISMATCH


def _raw_flags(
    lineage: Lineage, workspace: Workspace, store: ObjectStore, ledger: RunLedger
) -> tuple[RunFlag, ...]:
    flagged_before = {flag.content_id for entry in ledger.entries() for flag in entry.flags}
    flags: list[RunFlag] = []
    for root in lineage.recipe.roots:
        if store.contains(root.content_id) and root.content_id not in flagged_before:
            continue
        raw = workspace.fetch(root.content_id)
        source = raw.source.path if isinstance(raw, RawSignal) else "an unknown file"
        message = (
            f"the raw signal from {source} was not stored when it was read, so it cannot "
            "be told from an edited copy; store raw signals when they are read"
        )
        flags.append(
            RunFlag(code="raw_not_stored_when_read", content_id=root.content_id, message=message)
        )
    return tuple(flags)


def _made_under_old_names(doc: Document, workspace: Workspace) -> bool:
    """Tell whether a fit result names its step by a digest over the old solver option names.

    `PlanStore.get` reads such a step under the present names, so a replay gives its result
    another operation digest and cannot repeat the stored bytes.

    Args:
        doc (Document): The candidate; only a `ModelledResult` comes from a step with a solver.
        workspace (Workspace): Resolves the step.

    Returns:
        bool: True if the step it resolves to has another digest than the one it names.
    """
    if not isinstance(doc, ModelledResult):
        return False
    step = workspace.step(doc.operation.digest)
    return step is not None and plan_hash(step) != doc.operation.digest


def _walk(doc: Document, workspace: Workspace) -> Lineage | BrokenLineage:
    """Walk the lineage, reading a refused one (an unreadable kept step) as broken lineage.

    Args:
        doc (Document): The candidate result.
        workspace (Workspace): Resolves its lineage.

    Returns:
        Lineage | BrokenLineage: The lineage; or, where `lineage_of` raised `LineageError`
            (for example a kept plan that no longer matches its digest after a
            ``NUMERICS_EPOCH`` bump), the candidate's own content id and the error's problem.
    """
    try:
        found = lineage_of(doc, workspace)
    except LineageError as error:
        return BrokenLineage(content_id=content_hash(doc), reason=error.problem)
    if isinstance(found, Lineage) and _made_under_old_names(doc, workspace):
        return BrokenLineage(content_id=content_hash(doc), reason=_OLD_NAMES)
    return found


def _replayed(
    lineage: Lineage, workspace: Workspace, store: ObjectStore
) -> ReplayReport | ReplayFailure:
    """Replay a lineage in a fresh process, with its recorded ids only where they are needed.

    They are needed when a step output before the result was stored by an older version whose
    body a migration changed: its children name it by the stored id, and the replay must feed
    them the document that id now reads as.

    Args:
        lineage (Lineage): The lineage.
        workspace (Workspace): Resolves its documents.
        store (ObjectStore): The store the fresh process reads.

    Returns:
        ReplayReport | ReplayFailure: What `replay_fresh` gives.
    """
    between = lineage.step_outputs[:-1]
    if all(content_hash(workspace.fetch(output)) == output for output in between):
        return replay_fresh(lineage.recipe, store)
    return replay_fresh(lineage.recipe, store, recorded=lineage.step_outputs)


def _check_copies(doc: Document, workspace: Workspace) -> None:
    """Refuse a fit result whose copy of the static subtraction its parents do not declare.

    `check_subtraction_copy` raises `SubtractionMismatchError` when a parent signal declares
    another static subtraction than the result's copy. A joint fit has one copy per
    spectrum, and each is compared with its own signal.

    Args:
        doc (Document): The candidate; only a `ModelledResult` holds a copy.
        workspace (Workspace): Resolves its parents.
    """
    if not isinstance(doc, ModelledResult):
        return
    parents = tuple(workspace.fetch(parent) for parent in doc.parents)
    signals = tuple(parent for parent in parents if isinstance(parent, RawSignal | PreparedSignal))
    if not doc.spectra:
        check_subtraction_copy(doc.static_subtraction, signals)
        return
    for signal, spectrum in zip(signals, doc.spectra, strict=True):
        check_subtraction_copy(spectrum.static_subtraction, (signal,))


def _is_merge(made: Document) -> bool:
    """Tell whether a document is the output of a merge.

    Args:
        made (Document): A step output.

    Returns:
        bool: True for a prepared signal made by the ``merge`` step.
    """
    return isinstance(made, PreparedSignal) and made.operation.name == MERGE_KIND


def _keep_verdicts(lineage: Lineage, workspace: Workspace, refs: RefStore) -> None:
    """Give every merge output of a stored lineage its verdict ref.

    Written after the ``stored`` ledger entry, the commit point: a crash before it leaves no
    ref for a result that was never committed, and committing the same result again restores one
    that was lost. The ref follows the id the output is stored under, also for an output an older
    version stored.

    Args:
        lineage (Lineage): The stored lineage.
        workspace (Workspace): Resolves its documents.
        refs (RefStore): The project's refs.
    """
    for recorded, made in zip(
        lineage.step_outputs, documents_on_path(lineage, workspace), strict=True
    ):
        if _is_merge(made):
            refs.set(verdict_name(recorded), recorded)


def _store_path(lineage: Lineage, workspace: Workspace, targets: _Targets) -> None:
    """Store every step output of a replayed lineage and the step that made it.

    A document that now hashes to another id than its recorded one was read from the store
    through a migration. It is stored under that id already and is not written again. Every
    output stored before is renewed first, so a cleanup that runs meanwhile leaves it alone.

    Args:
        lineage (Lineage): The lineage.
        workspace (Workspace): Resolves its documents and steps.
        targets (_Targets): The stores.

    Raises:
        LineageError: If a cleanup removed such an older document meanwhile.
    """
    for recorded, made in zip(
        lineage.step_outputs, documents_on_path(lineage, workspace), strict=True
    ):
        if isinstance(made, PreparedSignal | ModelledResult | DerivedTable):
            step = workspace.step(made.operation.digest)
            if step is not None:
                targets.plans.put(step)
        held = targets.store.renew(recorded)
        if content_hash(made) == recorded:
            targets.store.put(made)
        elif not held:
            problem = f"the store no longer holds {recorded}, an input of the result"
            raise LineageError(problem, "run the steps that make it again")


def _upstream_entry(content_id: str, workspace: Workspace, flags: tuple[RunFlag, ...]) -> RunEntry:
    """Make the ledger entry of a run the result was made from, once its bytes were replayed.

    Args:
        content_id (str): The run.
        workspace (Workspace): Resolves its lineage.
        flags (tuple[RunFlag, ...]): The flags of the whole result.

    Returns:
        RunEntry: The entry, with the flags of the run's own raw signals.

    Raises:
        LineageError: The run has no lineage of its own (a wiring fault).
    """
    document = workspace.fetch(content_id)
    lineage = lineage_of(document, workspace)
    if isinstance(lineage, BrokenLineage):
        raise LineageError(lineage.reason, "run the steps that make it again")
    roots = {root.content_id for root in lineage.recipe.roots}
    return RunEntry(
        run_id=new_run_id(),
        status="stored",
        spec_key=lineage.recipe.spec_key(),
        result_digest=result_digest(document),
        content_id=content_id,
        flags=tuple(flag for flag in flags if flag.content_id in roots),
    )


def _record(ledger: RunLedger, stored: RunEntry, upstream: tuple[RunEntry, ...]) -> None:
    """Write the ``stored`` entry of a result, with those of its upstream runs in the same write.

    Args:
        ledger (RunLedger): The run ledger.
        stored (RunEntry): The entry of the result.
        upstream (tuple[RunEntry, ...]): The entries before it; empty for a plain commit.
    """
    if upstream:
        ledger.append_together((*upstream, stored))
    else:
        ledger.append(stored)


type Storing = Callable[[RunId, Callable[[], None]], None]
"""Run the writes that store a result, under whatever must hold while they run."""


def commit_result(
    doc: Document,
    workspace: Workspace,
    ledger: RunLedger,
    *,
    storing: Storing | None = None,
    upstream: tuple[str, ...] = (),
) -> RunEntry:
    """Replay a result in a fresh process and store it only if the bytes match.

    A fit result whose copy of the static subtraction disagrees with its lineage is refused
    with `SubtractionMismatchError` before anything is stored or replayed.

    Args:
        doc (Document): The candidate result.
        workspace (Workspace): Resolves its lineage; holds the store and the plan store.
        ledger (RunLedger): Receives one entry for this attempt.
        storing (Storing | None): Gets the run's id and the writes of a replayed result (its
            documents, its steps and the ``stored`` entry) and runs them, or raises so that
            nothing of the result is stored; None runs them at once.
        upstream (tuple[str, ...]): Documents on the lineage that are runs of their own, inputs
            first: each one gets a ``stored`` entry before the result's, all in one write.

    Returns:
        RunEntry: The ledger entry. ``entry.stored`` says whether the result was stored;
            the raw signals the replay reads are stored in either case. ``entry.flags``
            names raw signals that were not stored when they were read. A step output an
            older version stored stays under its stored id and is not written again.
    """
    targets = _targets(workspace)
    workspace = workspace.with_document(doc)
    run_id = new_run_id()
    found = _walk(doc, workspace)
    if isinstance(found, BrokenLineage):
        return ledger.append(
            RunEntry(
                run_id=run_id,
                status="broken_lineage",
                result_digest=result_digest(doc),
                content_id=found.content_id,
                reason=found.reason,
            )
        )
    _check_copies(doc, workspace)
    recipe = found.recipe
    flags = _raw_flags(found, workspace, targets.store, ledger)
    for root in recipe.roots:
        if not targets.store.renew(root.content_id):
            targets.store.put(workspace.fetch(root.content_id))
    answer = result_digest(doc)
    spec = recipe.spec_key()

    def entry(status: RunStatus, reason: str | None = None) -> RunEntry:
        # Built by the constructor, so a reason or status that breaks RunEntry is refused
        # before the append-only ledger is written.
        return RunEntry(
            run_id=run_id,
            status=status,
            spec_key=spec,
            result_digest=answer,
            content_id=found.step_outputs[-1],
            reason=reason,
            flags=flags,
        )

    report = _replayed(found, workspace, targets.store)
    if isinstance(report, ReplayFailure):
        return ledger.append(entry("not_reproducible", report.reason))
    if report.step_outputs != found.step_outputs or report.result_digest != answer:
        return ledger.append(entry("not_reproducible", _mismatch(found, report.step_outputs)))
    stored = entry("stored")

    def store() -> None:
        _store_path(found, workspace, targets)
        _record(ledger, stored, tuple(_upstream_entry(run, workspace, flags) for run in upstream))
        if workspace.refs is not None:
            _keep_verdicts(found, workspace, workspace.refs)

    if storing is None:
        store()
    else:
        storing(run_id, store)
    return stored


def commit_into(name: str, doc: Document, workspace: Workspace, ledger: RunLedger) -> RunEntry:
    """Commit a result as `commit_result` does and, once it is stored, point a named ref at it.

    The name is checked before anything is replayed. A result that is not stored moves no ref.

    Args:
        name (str): The name; ``heads/<name>`` points at the stored result afterwards.
        doc (Document): The candidate result.
        workspace (Workspace): As for `commit_result`; it must hold the project's refs.
        ledger (RunLedger): Receives one entry for this attempt.

    Returns:
        RunEntry: The ledger entry, as `commit_result` returns it.

    Raises:
        CommitSetupError: If the workspace has no refs.
        StoreError: If the name is not a valid ref leaf.
    """  # noqa: DOC502  # StoreError is raised by head_name
    if workspace.refs is None:
        problem = "a name for the result needs the workspace's refs"
        raise CommitSetupError(problem, "commit through an open project")
    head = head_name(name)
    entry = commit_result(doc, workspace, ledger)
    if entry.stored and entry.content_id is not None:
        workspace.refs.set(head, entry.content_id)
    return entry
