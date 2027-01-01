"""The project index: which documents the store holds, findable without reading them.

The index is one file, ``.spectrafit/cache/index.json``, derived from the object store alone,
so deleting it loses nothing. It keeps one `DocumentRecord` per stored object and, per
object file, its size and times as the file system gives them. A commit that stores documents
renews it (`refresh_index`).

A search never trusts an old index. It first lists the object files; if any file was added,
removed or touched since the index was written, or the index is missing or damaged, the search
reads the changed objects again and answers from the result. So the answer is always the one a
scan over every stored document gives, and it says which state it found the index in. A search
is a view and writes nothing, not even the renewed index.

The store keeps the steps too. The index has a record of each, so none is read twice,
but a step is no document: no search lists it, not even as unreadable once the index knows it.

An object that cannot be read (its bytes do not hash to its id) has no record: its id is listed
as unreadable with every search, because nobody can say whether it would have matched, and each
search or renewal that meets it logs a warning. So is an
object the store can no longer reach because something else stands in the place of its file or
folder: a link that leads nowhere, such as into a drive that is not mounted, a folder in place of
the file, or a file in place of the folder; a link that leads nowhere in place of the store's own
folder cuts off every object. The index keeps what it knew of such an object, so a
commit meanwhile does not drop it; a missing file or folder is a removed object. Of a folder cut
off this way only the objects the index knew can be named. A folder of the store that cannot be
listed refuses the search, because nobody can say which documents it hides, and the index file is
then left as it is. A file changed in place without a new size, modification time or change time
is not noticed here (on Windows, which keeps no change time, size and modification time decide);
the store refuses it when it is read.
"""

import hashlib
import logging
import re
import stat
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import ClassVar, Final, Literal, override

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError

from spectrafit.errors import KEPT, SpecError, SpecProblem, StoreError, describe
from spectrafit.project.hashing import ContentHash
from spectrafit.project.paths import StoredStep, is_real_folder
from spectrafit.project.registry import REGISTRY, STORED_TYPES
from spectrafit.project.session import (
    CACHE_FOLDER,
    STATE_FOLDER,
    ProjectBindingError,
    ProjectSession,
)
from spectrafit.project.store import ObjectStore, temporary_beside, write_new_file
from spectrafit.schema.io import MAX_LOG_BYTES, read_capped, read_envelope
from spectrafit.steps import Door, Effect, FetchDocument, Step, StepName, Unit, register_step

INDEX_FILE: Final = "index.json"
"""The index below the cache folder."""

_OBJECT_FILE: Final = re.compile(r"([0-9a-f]{64})\.json")
_SHARD: Final = re.compile(r"[0-9a-f]{2}")
"""The name of a folder the store keeps objects in: the first two digits of their ids."""
_ACCESS: Final = "give yourself read access to the object store, then search again"
_LOG: Final = logging.getLogger(__name__)

type IndexState = Literal["current", "stale", "missing", "damaged"]
"""How a search found the index file; unless it was current, the answer came from the store."""


class DocumentRecord(BaseModel):
    """What the index knows of one stored document, taken from its stored bytes.

    Attributes:
        content_id (ContentHash): Its id.
        doc_type (str): Its document type, such as ``raw_signal``.
        parents (tuple[ContentHash, ...]): The documents it was made from; none for a raw signal.
        operation (str | None): The kind of the step that made it; None if it names none.
        plan_hash (ContentHash | None): The digest of that step with its parameters.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    doc_type: str
    parents: tuple[ContentHash, ...] = ()
    operation: str | None = None
    plan_hash: ContentHash | None = None


class DocumentSearch(BaseModel):
    """The stored documents that match a search.

    Attributes:
        documents (tuple[DocumentRecord, ...]): The matches, sorted by content id.
        unreadable (tuple[ContentHash, ...]): Every stored object that cannot be read, sorted,
            with every object the store can no longer reach: whether one of them matches is
            unknown.
        index (IndexState): The state the index file was in.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    documents: tuple[DocumentRecord, ...]
    unreadable: tuple[ContentHash, ...]
    index: IndexState


class _FileFacts(BaseModel):
    """The facts of an object file that change when it is written again.

    Attributes:
        size (int): Its size in bytes.
        mtime_ns (int): Its modification time.
        ctime_ns (int): Its change time, which on POSIX no program can set back; on Windows its
            creation time.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    size: int
    mtime_ns: int
    ctime_ns: int


class _Entry(BaseModel):
    """One object file and its record.

    Attributes:
        content_id (ContentHash): The id the file is named by.
        facts (_FileFacts): The facts of the file, taken before it was read.
        record (DocumentRecord | None): None for an object that cannot be read.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    facts: _FileFacts
    record: DocumentRecord | None


class _Index(BaseModel):
    """The index file.

    Attributes:
        format (Literal[1]): The file format.
        sha256 (str): The digest of ``entries``, so a damaged file is not believed.
        entries (tuple[_Entry, ...]): One per object file, sorted by content id.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    format: Literal[1]
    sha256: str
    entries: tuple[_Entry, ...]


class _Listing(BaseModel):
    """What a listing of the object store found.

    Attributes:
        files (dict[str, _FileFacts]): The facts of each object file, by content id, sorted.
        cut_off (frozenset[str]): The ids of object files that are there but are no regular
            file, such as a link that leads nowhere or a folder.
        cut_off_shards (frozenset[str]): The names of the folders that are there but are no
            folder, such as a file or a link that leads nowhere; ``objects`` if that is true of
            the folder of all objects or of a folder above it, such as the store's own folder.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    files: dict[str, _FileFacts]
    cut_off: frozenset[str]
    cut_off_shards: frozenset[str]

    def unreachable(self, content_id: str) -> bool:
        """Tell whether the store can no longer reach an object.

        Args:
            content_id (str): Its id.

        Returns:
            bool: True if its file or one of its folders is there in another form.
        """
        shards = {"objects", content_id[7:9]}
        return content_id in self.cut_off or not self.cut_off_shards.isdisjoint(shards)


_OBJECT: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])
_PARENTS: Final[TypeAdapter[tuple[ContentHash, ...]]] = TypeAdapter(tuple[ContentHash, ...])
_NAME: Final[TypeAdapter[str]] = TypeAdapter(str)
_DIGEST: Final[TypeAdapter[ContentHash]] = TypeAdapter(ContentHash)
_ENTRIES: Final[TypeAdapter[tuple[_Entry, ...]]] = TypeAdapter(tuple[_Entry, ...])


def record_of(content_id: str, envelope: bytes) -> DocumentRecord:
    """Read the record of a document from its verified stored bytes.

    The bytes are read as they are stored, without a migration and whether or not this release
    knows the document type. Only the fields the record needs are read, so a field that a newer
    release added does not matter.

    Args:
        content_id (str): Its id.
        envelope (bytes): Its canonical envelope, already checked against the id.

    Returns:
        DocumentRecord: The record.

    Raises:
        SchemaError: The bytes are no envelope, which bytes checked against the id never are.
        StoreError: The body names its parents or its operation in a form this code cannot read.
    """  # noqa: DOC502  # SchemaError raised by read_envelope
    read = read_envelope(envelope)
    try:
        made_by = read.body.get("operation")
        step = None if made_by is None else _OBJECT.validate_python(made_by)
        return DocumentRecord(
            content_id=content_id,
            doc_type=read.doc_type,
            parents=_PARENTS.validate_python(read.body.get("parents", ())),
            operation=None if step is None else _NAME.validate_python(step.get("name")),
            plan_hash=None if step is None else _DIGEST.validate_python(step.get("digest")),
        )
    except ValidationError as error:
        problem = f"object {content_id} names its parents or operation in an unknown form"
        raise StoreError(problem, "read it with the version that wrote it") from error


def _cannot_read(folder: Path, error: OSError) -> str:
    return f"the object folder {folder.name} cannot be read ({describe(error)})"


def _is_there(path: Path) -> bool:
    """Tell whether a name is taken in its folder, whatever it is and wherever it leads.

    Args:
        path (Path): The path.

    Returns:
        bool: False only if there is nothing of that name.

    Raises:
        StoreError: Its folder cannot be looked into.
    """
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    except OSError as error:
        raise StoreError(_cannot_read(path.parent, error), _ACCESS) from error
    return True


def _cut_off_above(path: Path) -> bool:
    """Tell whether a name is missing because a folder above it is there in another form.

    The nearest folder above it that is there decides: a link that leads nowhere, such as into a
    drive that is not mounted, cuts the name off; a real folder, or a link to one, means the name
    is simply not there. A folder above it that cannot be looked into is refused as by
    `_is_there`.

    Args:
        path (Path): A path that is not there.

    Returns:
        bool: True if the nearest folder above it that is there is no folder.
    """
    above = next(folder for folder in path.parents if _is_there(folder))
    return not above.is_dir()


def _names_in(folder: Path) -> list[str] | None:
    """List a folder of the store.

    Args:
        folder (Path): The folder.

    Returns:
        list[str] | None: The names in it, sorted; none if there is no such folder; None if
            something else stands in its place or in the place of a folder above it, such as a
            file or a link that leads nowhere.

    Raises:
        StoreError: The folder is there and cannot be listed, so it may hide documents.
    """
    try:
        return sorted(path.name for path in folder.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return None if _is_there(folder) or _cut_off_above(folder) else []
    except OSError as error:
        raise StoreError(_cannot_read(folder, error), _ACCESS) from error


def _object_files(store: ObjectStore) -> _Listing:
    """List the object files of a store, without reading them.

    Args:
        store (ObjectStore): The store.

    Returns:
        _Listing: The facts of each file under its own name, and what stands in the place of a
            file or folder of objects in another form; a temporary file or a file in the wrong
            folder is no object, and a name that is not an object's no folder of objects.

    Raises:
        StoreError: A folder that can hold objects cannot be listed, or not entered.
    """  # noqa: DOC502  # raised by _names_in and _facts_of
    found: dict[str, _FileFacts] = {}
    cut_off: set[str] = set()
    objects = store.root / "objects"
    shards = _names_in(objects)
    cut_off_shards = {"objects"} if shards is None else set[str]()
    for shard in filter(_SHARD.fullmatch, shards or []):
        folder = objects / shard
        names = _names_in(folder)
        if names is None:
            cut_off_shards.add(shard)
        for file_name in names or []:
            name = _OBJECT_FILE.fullmatch(file_name)
            if name is None or name[1][:2] != shard:
                continue
            facts = _facts_of(folder / file_name)
            if isinstance(facts, _FileFacts):
                found[f"sha256:{name[1]}"] = facts
            elif facts:
                cut_off.add(f"sha256:{name[1]}")
    return _Listing(
        files=found, cut_off=frozenset(cut_off), cut_off_shards=frozenset(cut_off_shards)
    )


def _facts_of(path: Path) -> _FileFacts | bool:
    """Take the facts of an object file.

    Args:
        path (Path): The file.

    Returns:
        _FileFacts | bool: Its facts if it is a regular file; True if something else has its
            name, such as a folder or a link that leads nowhere; False if nothing has, because
            it was removed since its folder was listed.

    Raises:
        StoreError: The file cannot be looked at.
    """
    try:
        facts = path.stat()
    except FileNotFoundError:
        return _is_there(path)
    except OSError as error:
        raise StoreError(_cannot_read(path.parent, error), _ACCESS) from error
    if not stat.S_ISREG(facts.st_mode):
        return True
    return _FileFacts(size=facts.st_size, mtime_ns=facts.st_mtime_ns, ctime_ns=facts.st_ctime_ns)


def _read_entry(store: ObjectStore, content_id: str, facts: _FileFacts) -> _Entry:
    try:
        record = record_of(content_id, store.envelope(content_id))
    except StoreError as error:
        _LOG.warning("the index holds no record of an object: %s", error, extra=KEPT)
        record = None
    return _Entry(content_id=content_id, facts=facts, record=record)


def _digest(entries: tuple[_Entry, ...]) -> str:
    return hashlib.sha256(_ENTRIES.dump_json(entries)).hexdigest()


def _load(project: ProjectSession) -> _Index | None:
    """Read the index file.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        _Index | None: The index; None if the file is damaged, of another format, larger than
            `MAX_LOG_BYTES` or no regular file, such as a link or a named pipe, which is never
            opened.

    Raises:
        FileNotFoundError: There is no index file.
    """  # noqa: DOC502  # raised by lstat
    path = project.project.root / STATE_FOLDER / CACHE_FOLDER / INDEX_FILE
    if not stat.S_ISREG(path.lstat().st_mode):
        return None
    try:
        index = _Index.model_validate_json(read_capped(path, MAX_LOG_BYTES))
    except (OSError, ValidationError):
        return None
    return index if index.sha256 == _digest(index.entries) else None


class _Store(BaseModel):
    """The entries of the store as it is now.

    Attributes:
        entries (tuple[_Entry, ...]): One per object file, and the entry the index held of each
            object the store can no longer reach, sorted by content id.
        unreachable (frozenset[str]): The ids of the objects the store can no longer reach: of
            every object file in another form, and of every object the index knew in a folder in
            another form.
        state (IndexState): The state of the index file before.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    entries: tuple[_Entry, ...]
    unreachable: frozenset[str]
    state: IndexState


def _current(project: ProjectSession) -> _Store:
    """Give the entries of the store as it is now, reading only what the index does not know.

    An object the index could not read is read again each time: it may have been out of reach for
    a moment only. An object the index knew and the store can no longer reach keeps its entry.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        _Store: The entries, the objects out of reach and the state of the index file before.

    Raises:
        StoreError: As `_object_files`.
    """  # noqa: DOC502  # raised by _object_files
    listing = _object_files(project.store)
    held: dict[str, _Entry] = {}
    state: IndexState = "damaged"
    try:
        index = _load(project)
    except FileNotFoundError:
        index, state = None, "missing"
    if index is not None:
        held = {entry.content_id: entry for entry in index.entries}
    read = {
        content_id: held[content_id]
        if content_id in held
        and held[content_id].record is not None
        and held[content_id].facts == facts
        else _read_entry(project.store, content_id, facts)
        for content_id, facts in listing.files.items()
    }
    kept = {i: entry for i, entry in held.items() if listing.unreachable(i) and i not in read}
    entries = tuple(entry for _, entry in sorted({**read, **kept}.items()))
    if index is not None:
        state = "current" if index.entries == entries else "stale"
    return _Store(entries=entries, unreachable=frozenset({*kept, *listing.cut_off}), state=state)


def records_with_inputs(
    project: ProjectSession, content_ids: Iterable[str]
) -> dict[str, DocumentRecord | None]:
    """Give the records of some documents and of everything they were made from.

    Only these objects are looked at. One the index knows and whose file did not change is not
    read; any other one is read and checked against its id. Nothing is logged: the caller says
    what a missing record means.

    Args:
        project (ProjectSession): The bound project.
        content_ids (Iterable[str]): The documents.

    Returns:
        dict[str, DocumentRecord | None]: The record by content id; None for an object that is
            missing, out of reach or damaged, whose inputs are then unknown.
    """
    try:
        index = _load(project)
    except OSError:
        index = None
    held = {} if index is None else {entry.content_id: entry for entry in index.entries}
    records: dict[str, DocumentRecord | None] = {}
    waiting = list(content_ids)
    while waiting:
        content_id = waiting.pop()
        if content_id not in records:
            record = _record_now(project.store, content_id, held.get(content_id))
            records[content_id] = record
            waiting += () if record is None else record.parents
    return records


def _record_now(store: ObjectStore, content_id: str, held: _Entry | None) -> DocumentRecord | None:
    """Give the record of one object as its file is now.

    Args:
        store (ObjectStore): The store.
        content_id (str): Its id.
        held (_Entry | None): What the index holds of it.

    Returns:
        DocumentRecord | None: The record of the index if the file did not change since, else the
            one of the checked bytes; None for an object that cannot be read.
    """
    try:
        facts = _facts_of(store.object_path(content_id))
        if held is not None and held.record is not None and held.facts == facts:
            return held.record
        return record_of(content_id, store.envelope(content_id))
    except StoreError:
        return None


def refresh_index(project: ProjectSession) -> None:
    """Renew the index file after documents were stored; objects it knows are not read again.

    The file is replaced in one step, so a reader sees the old or the new index. The commit is
    done before this runs: an index that cannot be written, or a store that cannot be listed in
    full, is logged as a warning and nothing is undone, because the next search notices that the
    index is old or is refused itself.

    Args:
        project (ProjectSession): The bound project.
    """
    relative = PurePosixPath(STATE_FOLDER, CACHE_FOLDER)
    path = project.project.root / relative / INDEX_FILE
    temporary = temporary_beside(path)
    try:
        found = _current(project)
        if found.state == "current":
            return
        if not is_real_folder(project.project, relative):
            _LOG.warning("the index was not written: the cache folder is a symbolic link")
            return
        index = _Index(format=1, sha256=_digest(found.entries), entries=found.entries)
        try:
            write_new_file(temporary, index.model_dump_json().encode())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    except OSError as error:
        _LOG.warning("the index was not written: %s", error)
    except StoreError as error:
        _LOG.warning("the index was not written: %s", error, extra=KEPT)


def _known_type(doc_type: str | None) -> None:
    """Refuse a document type that no stored object can have, which would match nothing.

    Args:
        doc_type (str | None): The type searched for; None searches every type.

    Raises:
        SpecError: It is no type a project stores; the listed ones are the document types.
    """
    if doc_type is None or doc_type in {model.DOC_TYPE for model in STORED_TYPES.types()}:
        return
    known = ", ".join(sorted(model.DOC_TYPE for model in REGISTRY.types()))
    problem = SpecProblem(
        path="doc_type",
        expected=f"must be one of {known}",
        suggestion="use one of the listed values",
    )
    raise SpecError((problem,))


def find_documents(
    project: ProjectSession,
    *,
    doc_type: str | None = None,
    parent: str | None = None,
    operation: str | None = None,
) -> DocumentSearch:
    """Find the stored documents that match every given condition; with none, all of them.

    A kept step is no document, so it never matches, also not by its type.

    Args:
        project (ProjectSession): The bound project.
        doc_type (str | None): The document type, such as ``modelled_result``.
        parent (str | None): The content id of a document they were made from directly.
        operation (str | None): The kind of the step that made them, such as ``smooth``.

    Returns:
        DocumentSearch: The matches, the objects that cannot be read and the state of the index.

    Raises:
        StoreError: A folder of the store cannot be listed, so documents may be missing.
    """  # noqa: DOC502  # raised by _object_files
    found = _current(project)
    steps = {
        entry.content_id
        for entry in found.entries
        if entry.record is not None and entry.record.doc_type == StoredStep.DOC_TYPE
    }
    hidden = found.unreachable | steps
    records = (
        entry.record
        for entry in found.entries
        if entry.record is not None and entry.content_id not in hidden
    )
    unreadable = {entry.content_id for entry in found.entries if entry.record is None}
    return DocumentSearch(
        documents=tuple(
            record
            for record in records
            if (doc_type is None or record.doc_type == doc_type)
            and (parent is None or parent in record.parents)
            and (operation is None or record.operation == operation)
        ),
        unreadable=tuple(sorted((unreadable | found.unreachable) - steps)),
        index=found.state,
    )


@register_step
class FindDocuments(Step):
    """Find stored documents by type, parent or operation; a view, it writes nothing.

    Attributes:
        doc_type (StepName | None): Only documents of this type, such as ``modelled_result``.
        parent (ContentHash | None): Only documents made directly from this one.
        operation (StepName | None): Only documents made by a step of this kind.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "find_documents"
    summary: ClassVar[str] = (
        "Find the stored documents of the bound project by document type, parent or the "
        "operation that made them; without a condition, list all."
    )
    output_model: ClassVar[type[BaseModel]] = DocumentSearch
    effect: ClassVar[Effect] = "view"

    doc_type: StepName | None = None
    parent: ContentHash | None = None
    operation: StepName | None = None

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> DocumentSearch:
        """Search the bound project.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the answer is the same from every door.

        Returns:
            DocumentSearch: The matches.

        Raises:
            SpecError: ``doc_type`` is no document type of a project.
        """  # noqa: DOC502  # raised by _known_type
        _known_type(self.doc_type)
        return find_documents(
            bound_session(fetch, "documents are found"),
            doc_type=self.doc_type,
            parent=self.parent,
            operation=self.operation,
        )


def bound_session(fetch: FetchDocument | None, what: str) -> ProjectSession:
    """Give the project a step was run in.

    Args:
        fetch (FetchDocument | None): What the runner passed to the step.
        what (str): What needs the project, for the message, such as ``documents are found``.

    Returns:
        ProjectSession: The bound project.

    Raises:
        ProjectBindingError: If no bound session's fetch was passed.
    """
    session = getattr(fetch, "__self__", None)
    if not isinstance(session, ProjectSession):
        problem = f"{what} only in a bound project"
        raise ProjectBindingError(problem, "bind the project and call it again")
    return session
