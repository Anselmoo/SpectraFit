"""Garbage collection of the object store: list first, delete only what the list names.

An object is kept if it is reachable from a root. The roots are the content ids that the records of
the project name (`spectrafit.project.gc_roots`), the ``verdict/`` refs of merges among them. From a
root the walk follows ``origin.of``: every content id the stored envelope of a kept object names,
which covers ``parents``, a row's ``provenance`` and a note's ``origin`` and any field another unit
adds. A kept step is an object too: a document names the step that made it, and the step names its
inputs. A step that nothing names is deleted like any other object. The scan reads the verified
envelope bytes, so it keeps more than a typed walk would, never less.

An object written by an older version can hash to another id once it is read, because a migration
changed its body. The file stays under its stored id, and a record may name either id. The walk
therefore also follows what the migrated document names, and an object no root reaches by its
stored id is kept if a root names the id it reads as. A raw signal is kept as well if a recorded
read names its file, because that line does not record the ids of the signals, and a document if
a recorded step made it.

`plan_gc` deletes nothing; it returns the `GcPlan` that lists what `collect` would remove and what
it keeps. `collect` plans again and removes only what both plans list. Both refuse, with nothing
deleted, whenever something they must read cannot be read: a record, an object, a part of the
store that is cut off, or an object that a ref, a ``stored`` run or a kept document names and the
store no longer holds. An unreachable object younger than ``grace_seconds`` is kept and listed as
``too_young``: a commit writes its objects before its log line and its ref, and it renews the time
of an object that was stored already, as does every step that names one. A collection that runs in
between therefore never takes a document that is about to be named, as long as the step ends within
the grace period less `RENEW_SECONDS` of `spectrafit.project.operations`. `collect` refuses a grace
period below `MIN_GRACE_SECONDS`, unless the caller says that nothing else works on the project.
"""

import math
import os
import re
import stat
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.errors import StoreError
from spectrafit.project.annotations import AnnotationLog
from spectrafit.project.gc_roots import ProjectRoots, ids_in, project_roots, value_ids
from spectrafit.project.hashing import content_hash
from spectrafit.project.operations import RENEW_SECONDS
from spectrafit.project.paths import StoredStep
from spectrafit.project.registry import REGISTRY
from spectrafit.project.session import ProjectSession
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import RawSignal
from spectrafit.schema import Document, canonical_json, dump_envelope
from spectrafit.schema.io import read_envelope

DEFAULT_GRACE_SECONDS: Final = 3600.0
"""How old an unreachable object must be before a collection may remove it."""

MIN_GRACE_SECONDS: Final = 2 * RENEW_SECONDS
"""Shortest grace period of a cleanup beside other work: a commit has `RENEW_SECONDS` to write."""

_SHARD: Final = re.compile(r"[0-9a-f]{2}")
_OBJECT: Final = re.compile(r"([0-9a-f]{64})\.json")
_ACCESS: Final = "check the object store and its permissions; nothing was deleted"
_RESTORE: Final = "restore the project from a backup; nothing was deleted"

__all__ = ["DEFAULT_GRACE_SECONDS", "MIN_GRACE_SECONDS", "GcPlan", "collect", "plan_gc"]


class GcPlan(BaseModel):
    """What a collection keeps and what it would delete.

    Attributes:
        roots (tuple[str, ...]): Content ids the walk started from, sorted, each once.
        keep (tuple[str, ...]): Stored objects reachable from a root, sorted.
        delete (tuple[str, ...]): Stored objects no root reaches that are old enough, sorted.
        too_young (tuple[str, ...]): Unreachable objects kept for now because they are
            younger than the grace period, sorted.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    roots: tuple[str, ...] = ()
    keep: tuple[str, ...] = ()
    delete: tuple[str, ...] = ()
    too_young: tuple[str, ...] = Field(default=())


class _Object(BaseModel):
    """What one stored object says about others.

    Attributes:
        view_id (str): The id of the document as this version reads it; the stored id unless a
            migration changed the body.
        names (frozenset[str]): Every content id its stored bytes and the read document hold.
        parents (frozenset[str]): The documents it was made from.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    view_id: str
    names: frozenset[str]
    parents: frozenset[str]


class _Reach(BaseModel):
    """The state of a walk.

    Attributes:
        named (frozenset[str]): Every id seen so far, stored or not.
        kept (frozenset[str]): The stored objects among them.
        known (frozenset[str]): The ids those objects read as.
        parents (frozenset[str]): The parents those objects name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    named: frozenset[str] = frozenset()
    kept: frozenset[str] = frozenset()
    known: frozenset[str] = frozenset()
    parents: frozenset[str] = frozenset()


def _is_dangling(path: Path) -> bool:
    return path.is_symlink() and not path.exists()


def _is_stored(store: ObjectStore, content_id: str) -> bool:
    """Tell whether an object is stored; refuse to answer where nobody can tell.

    Args:
        store (ObjectStore): The store.
        content_id (str): The id.

    Returns:
        bool: True if its file is there; False if the store is whole at that place and has none.

    Raises:
        StoreError: If the file or a folder above it is a link that leads nowhere, is no file or
            folder, or may not be looked at.
    """
    path = store.object_path(content_id)
    problem = f"the store cannot tell whether it holds {content_id}"
    try:
        regular = stat.S_ISREG(path.stat().st_mode)
    except FileNotFoundError:
        above = (path, path.parent, path.parent.parent, store.root)
        if any(_is_dangling(place) for place in above):
            raise StoreError(problem, _ACCESS) from None
        return False
    except OSError as error:
        raise StoreError(problem, _ACCESS) from error
    if not regular:
        raise StoreError(problem, _ACCESS)
    return True


def _objects(store: ObjectStore) -> frozenset[str]:
    """List every stored object, also one behind a linked shard, which `ObjectStore.ids` skips.

    Such an object is never deleted, but it may be the one a record names by the id it reads as.

    Args:
        store (ObjectStore): The store.

    Returns:
        frozenset[str]: The ids.

    Raises:
        StoreError: If the objects folder is a link, whose objects may belong to another project,
            or it or a shard of it cannot be listed.
    """
    objects = store.root / "objects"
    if not os.path.lexists(objects):
        return frozenset()
    if objects.is_symlink():
        problem = "the objects folder of the object store is a link"
        raise StoreError(problem, "replace the link with the folder; nothing was deleted")
    found: set[str] = set()
    try:
        for shard in objects.iterdir():
            if _SHARD.fullmatch(shard.name) is not None:
                names = (_OBJECT.fullmatch(path.name) for path in shard.iterdir())
                found.update(f"sha256:{name[1]}" for name in names if name is not None)
    except OSError as error:
        problem = "a folder of the object store cannot be listed, so what it names is unknown"
        raise StoreError(problem, _ACCESS) from error
    return frozenset(found)


def _parents_of(document: Document) -> frozenset[str]:
    return frozenset(getattr(document, "parents", ()))


def _object(store: ObjectStore, content_id: str) -> _Object:
    """Read a stored object as it was written and as this version sees it.

    An object that is damaged, or of a type or version this code cannot read, raises
    `StoreError` or `SchemaError`. A step is asked for its ids alone, also those inside JSON that
    a parameter holds as text, since its kind may come from a plugin that is not installed.

    Args:
        store (ObjectStore): The store.
        content_id (str): Its stored id.

    Returns:
        _Object: What it names.
    """
    envelope = store.envelope(content_id)
    if store.stored_type(content_id) == StoredStep.DOC_TYPE:
        named = value_ids(read_envelope(envelope).body)
        return _Object(view_id=content_id, names=frozenset(named), parents=frozenset())
    names = ids_in(envelope)
    read = store.get_any(content_id, REGISTRY)
    view_id = content_id
    if read.migrated:
        names |= ids_in(dump_envelope(read.document))
        view_id = content_hash(read.document)
    return _Object(view_id=view_id, names=frozenset(names), parents=_parents_of(read.document))


def _walk(store: ObjectStore, start: Iterable[str], reach: _Reach) -> _Reach:
    """Follow ``origin.of`` from some ids over the stored objects, kept steps among them.

    Args:
        store (ObjectStore): The store.
        start (Iterable[str]): The ids to start from; one that names nothing kept ends there.
        reach (_Reach): What an earlier walk reached; it is not walked again.

    Returns:
        _Reach: Everything reached by now.
    """
    named, kept = set(reach.named), set(reach.kept)
    known, parents = set(reach.known), set(reach.parents)
    pending = list(start)
    while pending:
        current = pending.pop()
        if current in named:
            continue
        named.add(current)
        if _is_stored(store, current):
            found = _object(store, current)
            kept.add(current)
            known.add(found.view_id)
            parents |= found.parents
            pending.extend(found.names)
    return _Reach(
        named=frozenset(named),
        kept=frozenset(kept),
        known=frozenset(known),
        parents=frozenset(parents),
    )


def _was_read(store: ObjectStore, content_id: str, files: frozenset[str]) -> bool:
    """Tell whether a stored object is a raw signal of a file that a recorded read names.

    The stored bytes are asked, since a migration may rename the source file of a signal.

    Args:
        store (ObjectStore): The store.
        content_id (str): The object.
        files (frozenset[str]): The files, as the reads name them.

    Returns:
        bool: True if one of the files is the path in the envelope of a raw signal.
    """
    if store.stored_type(content_id) != RawSignal.DOC_TYPE:
        return False
    envelope = store.envelope(content_id)
    return any(b'"path":' + canonical_json(file) in envelope for file in files)


def _reachable(
    project: ProjectSession,
    records: ProjectRoots,
    roots: frozenset[str],
) -> _Reach:
    """Walk from the roots, and again from every object that is in use under another name.

    That is an object a root names by the id it reads as, a raw signal whose file a recorded read
    names, and a document that names a recorded step as the one that made it.

    Each object the first walk leaves out is read once for that id, so one that cannot be read
    refuses the collection instead of being deleted unseen.

    Args:
        project (ProjectSession): The bound project.
        records (ProjectRoots): What the records of the project name.
        roots (frozenset[str]): The ids to start from: those of the records and of the caller.

    Returns:
        _Reach: Everything the roots reach.
    """
    store = project.store
    reach = _walk(store, roots, _Reach())
    others = {i: _object(store, i) for i in sorted(_objects(store) - reach.kept)}
    made = (
        content_id
        for content_id, found in others.items()
        if found.names & records.steps or _was_read(store, content_id, records.read_files)
    )
    reach = _walk(store, made, reach)
    views = {content_id: found.view_id for content_id, found in others.items()}
    while late := {i for i, view in views.items() if view in reach.named and i not in reach.kept}:
        reach = _walk(store, late, reach)
    return reach


def _require_whole(reach: _Reach, stored: frozenset[str]) -> None:
    """Refuse a store that lost an object, because what the lost one named is unknown.

    Args:
        reach (_Reach): What the walk reached.
        stored (frozenset[str]): The ids a ref or the run ledger says are stored.

    Raises:
        StoreError: If one of them, or a parent of a kept object, is not in the store.
    """
    lost = sorted((stored | reach.parents) - reach.kept - reach.known)
    if lost:
        problem = f"{lost[0]} is needed and the store no longer holds it, so its inputs are unknown"
        raise StoreError(problem, _RESTORE)


def _age(store: ObjectStore, content_id: str, clock: float) -> float:
    try:
        return clock - store.object_path(content_id).stat().st_mtime
    except FileNotFoundError:  # another cleanup removed it; `ObjectStore.delete` finds nothing
        return math.inf


def plan_gc(
    project: ProjectSession,
    *,
    annotations: tuple[AnnotationLog, ...],
    extra_roots: Iterable[str] = (),
    grace_seconds: float = DEFAULT_GRACE_SECONDS,
    now: float | None = None,
) -> GcPlan:
    """List what a collection keeps and what it would delete; nothing is deleted.

    Args:
        project (ProjectSession): The bound project.
        annotations (tuple[AnnotationLog, ...]): The annotation logs of the project that are no
            ``*.jsonl`` files of its folder; those are found. No default, because a project has
            no fixed place for such a log and one left out loses what only it names.
        extra_roots (Iterable[str]): More ids to keep.
        grace_seconds (float): An unreachable object whose file is younger than this stays; 0
            lists every unreachable object for deletion. Not negative. `collect` takes less than
            `MIN_GRACE_SECONDS` only with ``exclusive``.
        now (float | None): The time to measure age against, in seconds since the epoch; None
            reads the clock.

    Returns:
        GcPlan: The plan.

    Raises:
        StoreError: If ``grace_seconds`` is negative, or something the walk must read is damaged,
            missing or of a kind this version does not know. The readers of the records raise
            other `SpectraFitError` types for the same reasons; nothing is deleted then.
    """
    if not grace_seconds >= 0:
        problem = "the grace period is negative or no number"
        raise StoreError(problem, "give 0 or more seconds")
    clock = time.time() if now is None else now
    candidates = project.store.ids()
    records = project_roots(project, annotations)
    roots = records.named.union(extra_roots)
    reach = _reachable(project, records, roots)
    _require_whole(reach, records.stored)
    delete: list[str] = []
    young: list[str] = []
    for content_id in candidates:
        if content_id not in reach.kept:
            old = _age(project.store, content_id, clock) >= grace_seconds
            (delete if old else young).append(content_id)
    return GcPlan(
        roots=tuple(sorted(roots)),
        keep=tuple(sorted(reach.kept)),
        delete=tuple(delete),
        too_young=tuple(young),
    )


def collect(  # noqa: PLR0913  # what the plan was made with, and the word that nothing else runs
    project: ProjectSession,
    plan: GcPlan,
    *,
    annotations: tuple[AnnotationLog, ...],
    extra_roots: Iterable[str] = (),
    grace_seconds: float = DEFAULT_GRACE_SECONDS,
    exclusive: bool = False,
) -> tuple[str, ...]:
    """Delete the objects of a plan that no root has reached since the plan was made.

    The project is planned again first: an object the plan lists that a record names by now
    stays, and so does one that a commit renewed. No object outside the plan is touched, and a
    refusal of `plan_gc` leaves every object in place.

    Args:
        project (ProjectSession): The project the plan was made for.
        plan (GcPlan): The plan, as `plan_gc` returned it.
        annotations (tuple[AnnotationLog, ...]): As for `plan_gc`.
        extra_roots (Iterable[str]): As for `plan_gc`.
        grace_seconds (float): As for `plan_gc`. A step that names a stored document renews its
            file time once it is older than `RENEW_SECONDS`, so a shorter period can delete what
            a commit is about to name.
        exclusive (bool): True if no other process and no open notebook works on the project;
            then ``grace_seconds`` may be below `MIN_GRACE_SECONDS`, down to 0.

    Returns:
        tuple[str, ...]: The ids whose files were removed, in plan order.

    Raises:
        StoreError: If ``grace_seconds`` is below `MIN_GRACE_SECONDS` without ``exclusive``;
            nothing is deleted then.
    """
    if not (exclusive or grace_seconds >= MIN_GRACE_SECONDS):
        problem = f"a grace period of {grace_seconds:g} s can delete what a running commit needs"
        raise StoreError(
            problem,
            f"give {MIN_GRACE_SECONDS:g} s or more, or exclusive=True if nothing else works on "
            "the project",
        )
    clock = time.time()
    fresh = plan_gc(
        project,
        annotations=annotations,
        extra_roots=extra_roots,
        grace_seconds=grace_seconds,
        now=clock,
    )
    still = set(fresh.delete)
    return tuple(
        content_id
        for content_id in plan.delete
        if content_id in still
        and project.store.delete(content_id, older_than=clock - grace_seconds)
    )
