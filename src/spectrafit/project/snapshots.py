"""Snapshots: named documents frozen with their provenance record and lockfile.

A snapshot is the folder ``verification/snapshots/<name>/``, written once and never overwritten:

- ``snapshot.json``: the manifest, with the content id and the SHA-256 of the bytes of each frozen
  document and the SHA-256 of the two records below;
- ``revisions.jsonl``: the frozen documents, one canonical envelope per line, byte for byte as
  the store keeps them;
- ``provenance.json``: the software that took the snapshot and how each document was made;
- ``uv.lock``: the bytes of the lockfile that software was installed from;
- ``annotations.jsonl``: the whole annotation log of the project, byte for byte; only
  where the project had an annotation. A snapshot without the file reads as before;
- ``checksums.sha256``: the list ``sha256sum -c`` reads, as in a report bundle.

The documents are copied, so nothing that happens to the project later, not even the loss of
its store, changes the snapshot. The operation log keeps the SHA-256 of every file written;
`read_snapshot` accepts only those bytes, so an edited, swapped or missing file is refused.

No snapshot exists without its provenance record and its lockfile. The lockfile must
be one `uv` wrote and must pin the installed spectrafit-core, because a lockfile of another
environment would name software that did not make the numbers. Where it also pins one of the
other packages the provenance record names, the installed version must be among the pins.

A snapshot is made to be given away, so SpectraFit writes no absolute path into any of its files.
`SourceFile` refuses one. The lockfile can hold a path, where a package comes from a local folder
or file; it is kept byte for byte, so such a one is refused, not edited. A snapshot that holds such
a path still reads. The text a user or a file put into metadata or a note is part of the content id
and is
never changed: where it holds an absolute path the snapshot is taken as it is and the output warns,
naming the places.

A text holds an absolute path when it holds the project root or the home folder as a whole name,
or when a word of it starts with ``/``, ``file:``, a drive letter or two backslashes and at least
two segments follow. A word starts at the start of the text, after white space, a quote, an
opening bracket, ``=``, ``,``, ``;`` or ``|``. So ``/min`` in a unit is no path, and neither is a
URL of another scheme or a relative path. The names of a dataset and an axis inside an HDF5 file,
which the reader records, name no place on a machine and are not searched. A text is searched,
never repeated: a place is a field, and a key that itself holds a path is named by its position.
"""

import hashlib
import importlib.metadata
import os
import platform
import re
import stat
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path, PurePath, PurePosixPath
from typing import Annotated, ClassVar, Final, Literal, Self, override

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from spectrafit.errors import SpectraFitError
from spectrafit.project.annotation_export import log_bytes, tell_of_notes
from spectrafit.project.collection_steps import (
    MAX_MEMBERS,
    CollectionName,
    project_collections,
    require_distinct,
    require_known,
)
from spectrafit.project.commit_step import find_candidate
from spectrafit.project.document_index import DocumentRecord, bound_session, record_of
from spectrafit.project.hashing import NUMERICS_EPOCH, ContentHash, content_hash_of_body
from spectrafit.project.identities import Digest
from spectrafit.project.metadata import DISAGREEMENT_SUFFIX
from spectrafit.project.operation_log import Operation
from spectrafit.project.paths import is_real_folder
from spectrafit.project.session import ANNOTATIONS_FILE, ProjectSession
from spectrafit.project.store import StoreError, check_envelope
from spectrafit.project.tiers import PreparedSignal, RawSignal
from spectrafit.project.watch import open_unlinked
from spectrafit.schema import SchemaVer, dump_envelope
from spectrafit.schema.io import (
    MAX_OBJECT_BYTES,
    MAX_TOML_BYTES,
    checked_toml,
    read_capped,
    read_envelope,
)
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, register_step
from spectrafit.steps.files import (
    FileContent,
    FileContents,
    PathInTextWarning,
    TextPlace,
    path_warning,
)
from spectrafit.steps.paths import ProjectPath

SNAPSHOT_FOLDER: Final = "verification/snapshots"
"""The project folder that holds one folder per snapshot."""

MANIFEST_FILE: Final = "snapshot.json"
REVISIONS_FILE: Final = "revisions.jsonl"
PROVENANCE_FILE: Final = "provenance.json"
LOCKFILE: Final = "uv.lock"
CHECKSUMS_FILE: Final = "checksums.sha256"

_ROLES: Final[Mapping[str, str]] = {
    MANIFEST_FILE: "manifest",
    REVISIONS_FILE: "frozen documents",
    PROVENANCE_FILE: "provenance record",
    LOCKFILE: "lockfile",
    CHECKSUMS_FILE: "checksum list",
}
"""The files every snapshot has and what each one is, for messages."""

_OPTIONAL_ROLES: Final[Mapping[str, str]] = {ANNOTATIONS_FILE: "annotation log"}
"""The files a snapshot may have; the checksum list and the operation log tell if one is gone."""

SNAPSHOT_FILES: Final = (*_ROLES, *_OPTIONAL_ROLES)
"""Every file name a snapshot can hold."""

_CORE: Final = "spectrafit-core"
_RESTORE: Final = "restore the snapshot folder from a backup, or take a new snapshot"
_ABSOLUTE: Final = re.compile(r"(?:[a-z+]+\+)?file:|/|\\\\|[A-Za-z]:[\\/]")
"""How a string starts that names a place on one machine: a file URL or an absolute path."""
_LOCK_NEXT: Final = "give the uv.lock file this environment was installed from as lockfile"


class SnapshotError(SpectraFitError, ValueError):
    """A snapshot cannot be taken, does not exist, or is not the one that was taken."""


class FrozenRevision(BaseModel):
    """One document of a snapshot.

    Attributes:
        content_id (ContentHash): Its content id.
        sha256 (Digest): The SHA-256 of its frozen bytes, the whole stored envelope. The content
            id leaves out the schema revision the envelope names; this digest does not.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    sha256: Digest


class SnapshotProvenance(BaseModel):
    """What a snapshot was taken with, and how its documents were made.

    Attributes:
        format (Literal[1]): The file format.
        python (str): The Python version.
        platform (str): The platform string of `platform.platform`.
        spectrafit (str): The installed SpectraFit version.
        spectrafit_core (str): The installed spectrafit-core version.
        numpy (str): The installed NumPy version.
        pydantic (str): The installed pydantic version.
        epoch (int): `NUMERICS_EPOCH` of that SpectraFit, under the name the report uses.
        documents (tuple[DocumentRecord, ...]): Type, parents and operation of each frozen
            document, in snapshot order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    format: Literal[1]
    python: str = Field(min_length=1)
    platform: str = Field(min_length=1)
    spectrafit: str = Field(min_length=1)
    spectrafit_core: str = Field(min_length=1)
    numpy: str = Field(min_length=1)
    pydantic: str = Field(min_length=1)
    epoch: int = Field(ge=1)
    documents: tuple[DocumentRecord, ...] = Field(min_length=1)


class SnapshotManifest(BaseModel):
    """The manifest of a snapshot; without a provenance record or a lockfile there is none.

    Attributes:
        format (Literal[1]): The file format.
        name (CollectionName): The snapshot's name.
        collection (CollectionName | None): The collection it froze; None for a list of ids.
        revisions (tuple[FrozenRevision, ...]): The documents, in the order they were named.
        provenance_sha256 (Digest): The SHA-256 of ``provenance.json``.
        lockfile_sha256 (Digest): The SHA-256 of ``uv.lock``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    format: Literal[1]
    name: CollectionName
    collection: CollectionName | None
    revisions: tuple[FrozenRevision, ...] = Field(min_length=1, max_length=MAX_MEMBERS)
    provenance_sha256: Digest
    lockfile_sha256: Digest


class Snapshot(BaseModel):
    """A snapshot that was read back and checked.

    Attributes:
        manifest (SnapshotManifest): What it froze.
        provenance (SnapshotProvenance): Its provenance record.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest: SnapshotManifest
    provenance: SnapshotProvenance


_TABLE: Final[TypeAdapter[dict[str, object]]] = TypeAdapter(dict[str, object])
_PACKAGES: Final[TypeAdapter[tuple[dict[str, object], ...]]] = TypeAdapter(
    tuple[dict[str, object], ...]
)
_FORMAT: Final[TypeAdapter[int]] = TypeAdapter(Annotated[int, Field(ge=1)])
_TEXT: Final[TypeAdapter[str]] = TypeAdapter(str)
_VERSION: Final[TypeAdapter[str | None]] = TypeAdapter(str | None)
"""The fields of a uv lockfile that the check reads; it leaves the others alone."""


_SEGMENT: Final = r"""[^/\\\s"'`)\]}>,;]"""
"""How a second segment starts: no separator, white space or closing punctuation."""

_STARTS: Final = re.compile(
    rf"""(?<![^\s"'`(\[{{<=,;|\u201c\u2018\u00ab\u201e])
    (?: /+[^/\s]+/+{_SEGMENT}
      | (?:[A-Za-z+]+\+)?(?i:file):[/\\]*[^/\\\s]{{1,1024}}[/\\]+{_SEGMENT}
      | [A-Za-z]:[\\/]+[^/\\\s]+[\\/]+{_SEGMENT}
      | \\\\+[^\\\s]+\\+{_SEGMENT}
    )""",
    re.VERBOSE,
)
"""A word that starts like an absolute path and has two segments.

The first segment behind ``file:`` ends after 1024 characters, more than a file name can
have. Without an end the time grows with the square of the text for ``,file:`` repeated."""

_HDF5_NAMES: Final = frozenset({"hdf5_dataset", "hdf5_axis"})
"""The metadata items in which the HDF5 reader records a name inside the file."""


def _names(text: str, place: str) -> bool:
    r"""Tell whether a text holds a folder as a whole name.

    Args:
        text (str): The text.
        place (str): The folder; a bare root (``/``, ``C:\``) or an empty one is never held.

    Returns:
        bool: Whether it is in the text and no letter, digit, ``-`` or suffix goes on after it.
    """
    if len(PurePath(place).parts) < 2:  # noqa: PLR2004  # a root alone is one part
        return False
    return any(
        re.search(re.escape(form) + r"(?![\w-]|\.\w)", text) is not None
        for form in {place, PurePath(place).as_posix()}
    )


def holds_absolute_path(text: str, places: Sequence[str]) -> bool:
    """Tell whether a free text holds an absolute path.

    Args:
        text (str): The text.
        places (Sequence[str]): The folders that count wherever they stand: the project root
            and the home folder.

    Returns:
        bool: Whether it does.
    """
    return _STARTS.search(text) is not None or any(_names(text, place) for place in places)


def _is_hdf5_name(table: dict[str, JsonValue]) -> bool:
    """Tell whether a table is a metadata item that records a name inside an HDF5 file.

    Args:
        table (dict[str, JsonValue]): A table of a document body.

    Returns:
        bool: Whether the reader wrote it, or a merge of such items.
    """
    key = table.get("key")
    return (
        table.get("source") == "reader_derived"
        and isinstance(key, str)
        and key.removesuffix(DISAGREEMENT_SUFFIX) in _HDF5_NAMES
    )


def places_in(value: JsonValue, places: Sequence[str], field: str = "") -> Iterator[str]:
    """Name every field below a JSON value whose text holds an absolute path.

    Args:
        value (JsonValue): A document body, or a value of it.
        places (Sequence[str]): As `holds_absolute_path`.
        field (str): The name of ``value`` itself; empty for the body.

    Yields:
        str: A field such as ``metadata.notes[0].text``, in the order of the body. A key that
            holds a path is ``<key n>``, its position in its table.
    """
    if isinstance(value, str):
        if holds_absolute_path(value, places):
            yield field
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from places_in(item, places, f"{field}[{index}]")
    elif isinstance(value, dict):
        hdf5 = _is_hdf5_name(value)
        for position, (key, item) in enumerate(value.items(), start=1):
            private = holds_absolute_path(key, places)
            name = f"<key {position}>" if private else key
            inner = f"{field}.{name}" if field else name
            if private:
                yield inner
            if not (hdf5 and key == "value"):
                yield from places_in(item, places, inner)


def _sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _installed(distribution: str) -> str:
    """Read the version of an installed distribution.

    Args:
        distribution (str): Its name.

    Returns:
        str: The version.

    Raises:
        SnapshotError: It is not installed, so there is no provenance record to write.
    """
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        problem = f"the provenance record cannot name the version of {distribution}"
        raise SnapshotError(problem, f"install {distribution} as a package, then retry") from None


def _provenance(documents: tuple[DocumentRecord, ...]) -> SnapshotProvenance:
    return SnapshotProvenance(
        format=1,
        python=platform.python_version(),
        platform=platform.platform(),
        spectrafit=_installed("spectrafit"),
        spectrafit_core=_installed(_CORE),
        numpy=_installed("numpy"),
        pydantic=_installed("pydantic"),
        epoch=NUMERICS_EPOCH,
        documents=documents,
    )


def _strings(value: object) -> Iterator[str]:
    """Give every string value of a parsed TOML table, at any depth.

    Args:
        value (object): The table, an array or a value of it.

    Yields:
        str: A string value; keys are left out.
    """
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _require_no_local_path(lockfile: bytes) -> None:
    """Refuse a lockfile that names a place on this machine.

    Args:
        lockfile (bytes): Its bytes, already read as a lockfile by `_pins`.

    Raises:
        SnapshotError: A value of it is an absolute path or a file URL. The message does not
            repeat it.
    """
    found = sum(
        _ABSOLUTE.match(text) is not None
        for text in _strings(tomllib.loads(checked_toml(lockfile.decode("utf-8"))))
    )
    if found:
        problem = f"the lockfile names {found} absolute paths of this machine"
        next_step = "give the packages it takes from local files a relative path, then run uv lock"
        raise SnapshotError(problem, next_step)


def _pins(lockfile: bytes) -> dict[str, set[str | None]]:
    """Read which versions a lockfile pins.

    Args:
        lockfile (bytes): Its bytes.

    Returns:
        dict[str, set[str | None]]: The versions by package; None stands for an entry without
            one, and a package can have several, one per platform.

    Raises:
        SnapshotError: The bytes are no lockfile that `uv` wrote.
    """
    if len(lockfile) > MAX_TOML_BYTES:
        problem = f"the lockfile is larger than {MAX_TOML_BYTES} bytes"
        raise SnapshotError(problem, _LOCK_NEXT)
    problem = "the lockfile is no uv.lock file with at least one package"
    pins: dict[str, set[str | None]] = {}
    try:
        lock = _TABLE.validate_python(tomllib.loads(checked_toml(lockfile.decode("utf-8"))))
        _FORMAT.validate_python(lock.get("version"))
        for package in _PACKAGES.validate_python(lock.get("package")):
            name = _TEXT.validate_python(package.get("name"))
            pins.setdefault(name, set()).add(_VERSION.validate_python(package.get("version")))
    except (ValueError, RecursionError):
        raise SnapshotError(problem, _LOCK_NEXT) from None
    if not pins:
        raise SnapshotError(problem, _LOCK_NEXT)
    return pins


def _require_lockfile(lockfile: bytes, provenance: SnapshotProvenance) -> None:
    """Refuse a lockfile that is none, or that belongs to another environment.

    Args:
        lockfile (bytes): Its bytes.
        provenance (SnapshotProvenance): The record that names the installed versions.

    Raises:
        SnapshotError: The lockfile does not pin exactly the spectrafit-core version, or pins
            only other versions of another package the record names.
    """
    pins = _pins(lockfile)
    core = pins.get(_CORE, set())
    if core != {provenance.spectrafit_core}:
        raise SnapshotError(_wrong_pins(_CORE, core, provenance.spectrafit_core), _LOCK_NEXT)
    others = {
        "spectrafit": provenance.spectrafit,
        "numpy": provenance.numpy,
        "pydantic": provenance.pydantic,
    }
    for name, installed in others.items():
        pinned = pins.get(name, {None})
        if not pinned & {installed, None}:
            raise SnapshotError(_wrong_pins(name, pinned, installed), _LOCK_NEXT)


def _wrong_pins(name: str, pins: set[str | None], installed: str) -> str:
    found = ", ".join(sorted(str(pin) for pin in pins)) or "nothing"
    return f"the lockfile pins {found} for {name} and {installed} is installed"


def _envelope(project: ProjectSession, content_id: str, door: Door) -> bytes:
    """Give the bytes to freeze for a document.

    Args:
        project (ProjectSession): The bound project.
        content_id (str): Its id.
        door (Door): The door that called; passed on to a re-run step.

    Returns:
        bytes: The stored envelope; for a signal that only the operation log records, the
            envelope of the signal its step makes again, which hashes to the same id.

    Raises:
        SnapshotError: It is a result that is not stored: only a commit shows that it replays.
    """
    if project.store.contains(content_id):
        return project.store.envelope(content_id)
    document = find_candidate(project, content_id, door=door).document
    if not isinstance(document, RawSignal | PreparedSignal):
        problem = f"{content_id} is a {type(document).DOC_TYPE} that is not stored"
        raise SnapshotError(problem, "commit it with sf.commit, then take the snapshot")
    return dump_envelope(document)


def _checksums(files: Mapping[str, bytes]) -> bytes:
    """Write the list ``sha256sum -c`` reads.

    Args:
        files (Mapping[str, bytes]): The bytes of each file, by name.

    Returns:
        bytes: One line per file, sorted by name.
    """
    lines = (f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(files))
    return "".join(lines).encode()


def _planned_files(
    name: str,
    collection: str | None,
    frozen: Mapping[str, bytes],
    lockfile: bytes,
    annotations: bytes,
) -> dict[str, bytes]:
    """Write the files of a snapshot in memory.

    Args:
        name (str): The snapshot's name.
        collection (str | None): The collection it froze.
        frozen (Mapping[str, bytes]): The envelope of each document, by content id, in order.
        lockfile (bytes): The bytes of the lockfile.
        annotations (bytes): The bytes of the annotation log; no file is made of an empty one.

    Returns:
        dict[str, bytes]: The bytes of each file, by name.

    Raises:
        SnapshotError: The documents are too large to be read back, or the lockfile is not the one
            of this environment or names a local place.
    """
    provenance = _provenance(tuple(record_of(i, envelope) for i, envelope in frozen.items()))
    _require_lockfile(lockfile, provenance)
    _require_no_local_path(lockfile)
    provenance_bytes = (provenance.model_dump_json(indent=2) + "\n").encode()
    manifest = SnapshotManifest(
        format=1,
        name=name,
        collection=collection,
        revisions=tuple(
            FrozenRevision(content_id=i, sha256=_sha256(envelope)) for i, envelope in frozen.items()
        ),
        provenance_sha256=_sha256(provenance_bytes),
        lockfile_sha256=_sha256(lockfile),
    )
    files = {
        MANIFEST_FILE: (manifest.model_dump_json(indent=2) + "\n").encode(),
        REVISIONS_FILE: b"".join(envelope + b"\n" for envelope in frozen.values()),
        PROVENANCE_FILE: provenance_bytes,
        LOCKFILE: lockfile,
    }
    if annotations:
        files[ANNOTATIONS_FILE] = annotations
    if len(files[REVISIONS_FILE]) > MAX_OBJECT_BYTES:
        problem = f"the documents of the snapshot take more than {MAX_OBJECT_BYTES} bytes"
        raise SnapshotError(problem, "take several snapshots of fewer documents")
    return {**files, CHECKSUMS_FILE: _checksums(files)}


def _text_places(files: Mapping[str, bytes], places: tuple[str, ...]) -> Iterator[TextPlace]:
    """Search the two files of a snapshot that hold what a user wrote.

    Args:
        files (Mapping[str, bytes]): The planned files, by name.
        places (tuple[str, ...]): The project root and the home folder.

    Yields:
        TextPlace: Each field whose text holds an absolute path.
    """
    searched: tuple[Literal["revisions.jsonl", "annotations.jsonl"], ...] = (
        "revisions.jsonl",
        "annotations.jsonl",
    )
    for name in searched:
        for number, line in enumerate(files.get(name, b"").splitlines(), start=1):
            read = read_envelope(line)
            fields = tuple(places_in(read.body, places))
            if not fields:
                continue
            model = SchemaVer.parse(read.schema_version).model
            document = content_hash_of_body(read.doc_type, model, read.body)
            for field in fields:
                yield TextPlace(
                    file=name, line=number, doc_type=read.doc_type, document=document, field=field
                )


def _path_warnings(files: Mapping[str, bytes], root: Path) -> tuple[PathInTextWarning, ...]:
    """Warn about the user-written text of a snapshot that holds an absolute path.

    Args:
        files (Mapping[str, bytes]): The planned files, by name; they are only read.
        root (Path): The project root.

    Returns:
        tuple[PathInTextWarning, ...]: One warning with every place; empty where there is none.
    """
    home = os.path.expanduser("~")  # noqa: PTH111  # Path.home raises without a home folder
    found = tuple(_text_places(files, (str(root), home)))
    if not found:
        return ()
    return (path_warning(found),)


def _frozen_bytes(manifest: SnapshotManifest, revisions: bytes) -> dict[str, bytes]:
    """Take the frozen documents apart and check each one.

    Args:
        manifest (SnapshotManifest): The manifest.
        revisions (bytes): The content of ``revisions.jsonl``.

    Returns:
        dict[str, bytes]: The envelope of each document, by content id, in snapshot order.

    Raises:
        SnapshotError: A document is missing or added, or its bytes are not the frozen ones.
    """
    *lines, tail = revisions.split(b"\n")
    if tail or len(lines) != len(manifest.revisions):
        problem = f"{REVISIONS_FILE} does not hold the {len(manifest.revisions)} frozen documents"
        raise SnapshotError(problem, _RESTORE)
    frozen: dict[str, bytes] = {}
    for revision, line in zip(manifest.revisions, lines, strict=True):
        try:
            check_envelope(line, revision.content_id)
        except StoreError as error:
            raise SnapshotError(error.problem, _RESTORE) from error
        if _sha256(line) != revision.sha256:
            problem = f"the frozen bytes of {revision.content_id} have changed"
            raise SnapshotError(problem, _RESTORE)
        frozen[revision.content_id] = line
    return frozen


def check_snapshot(files: Mapping[str, bytes]) -> tuple[Snapshot, dict[str, bytes]]:
    """Read the files of a snapshot and refuse any that do not belong together.

    Args:
        files (Mapping[str, bytes]): The bytes of each file, by name.

    Returns:
        tuple[Snapshot, dict[str, bytes]]: The snapshot, and the frozen envelope of each
            document by content id.

    Raises:
        SnapshotError: A file is missing, the provenance record and the lockfile among them; a
            file is malformed; or a digest does not fit.
    """
    for name, role in _ROLES.items():
        if name not in files:
            problem = f"the snapshot has no {role} ({name})"
            raise SnapshotError(problem, _RESTORE)
    try:
        manifest = SnapshotManifest.model_validate_json(files[MANIFEST_FILE])
        provenance = SnapshotProvenance.model_validate_json(files[PROVENANCE_FILE])
    except ValidationError:
        problem = "the manifest or the provenance record of the snapshot is malformed"
        raise SnapshotError(problem, _RESTORE) from None
    listed = {name: data for name, data in files.items() if name != CHECKSUMS_FILE}
    digests = {
        PROVENANCE_FILE: manifest.provenance_sha256,
        LOCKFILE: manifest.lockfile_sha256,
        CHECKSUMS_FILE: _sha256(_checksums(listed)),
    }
    for name, digest in digests.items():
        if _sha256(files[name]) != digest:
            problem = f"the {_ROLES[name]} of the snapshot ({name}) is not the one it was made with"
            raise SnapshotError(problem, _RESTORE)
    _require_lockfile(files[LOCKFILE], provenance)
    frozen = _frozen_bytes(manifest, files[REVISIONS_FILE])
    if provenance.documents != tuple(record_of(i, data) for i, data in frozen.items()):
        problem = "the provenance record does not describe the frozen documents"
        raise SnapshotError(problem, _RESTORE)
    return Snapshot(manifest=manifest, provenance=provenance), frozen


def _line_of(project: ProjectSession, name: str) -> Operation | None:
    """Find the line of the operation log that took a snapshot.

    A name is used once, also after its folder was lost, so it never stands for other documents.

    Args:
        project (ProjectSession): The bound project.
        name (str): The snapshot's name.

    Returns:
        Operation | None: The line; None if the project took no snapshot of this name.
    """
    folder = f"{SNAPSHOT_FOLDER}/{name}/"
    for line in project.operations.entries():
        if line.kind == TakeSnapshot.kind and any(f.path.startswith(folder) for f in line.files):
            return line
    return None


def _file_bytes(path: Path) -> bytes | None:
    """Read a file of a snapshot, never through a link.

    Args:
        path (Path): The file.

    Returns:
        bytes | None: Its bytes; None if there is no regular file of that name, or it is a link.

    Raises:
        SnapshotError: The file is larger than `MAX_OBJECT_BYTES`.
    """
    try:
        # a system without O_NOFOLLOW would open a link, so the name is looked at first
        if not stat.S_ISREG(path.lstat().st_mode):
            return None
        with open_unlinked(path) as handle:
            size = os.fstat(handle.fileno()).st_size
            data = b"" if size > MAX_OBJECT_BYTES else handle.read(MAX_OBJECT_BYTES + 1)
    except OSError:
        return None
    if max(size, len(data)) > MAX_OBJECT_BYTES:
        problem = f"the file {path.name} of the snapshot is larger than {MAX_OBJECT_BYTES} bytes"
        raise SnapshotError(problem, _RESTORE)
    return data


def _read(project: ProjectSession, name: str) -> tuple[Snapshot, dict[str, bytes]]:
    line = _line_of(project, name)
    if line is None:
        problem = f"the project took no snapshot {name!r}"
        raise SnapshotError(problem, "check the name below verification/snapshots")
    files: dict[str, bytes] = {}
    for written in line.files:
        relative = PurePosixPath(written.path)
        role = {**_ROLES, **_OPTIONAL_ROLES}.get(relative.name, "file")
        real = is_real_folder(project.project, relative.parent)
        data = _file_bytes(project.project.root / relative) if real else None
        if data is None:
            problem = f"the snapshot {name!r} has no {role} any more ({relative.name})"
            raise SnapshotError(problem, _RESTORE)
        if _sha256(data) != written.sha256:
            problem = f"the {role} of the snapshot {name!r} ({relative.name}) has changed"
            raise SnapshotError(problem, _RESTORE)
        files[relative.name] = data
    return check_snapshot(files)


def read_snapshot(project: ProjectSession, name: str) -> Snapshot:
    """Read a snapshot back and check every byte of it.

    Args:
        project (ProjectSession): The bound project.
        name (str): The snapshot's name.

    Returns:
        Snapshot: What it froze, with its provenance record.

    Raises:
        SnapshotError: There is no such snapshot, or one of its files is missing or is not the
            one the operation log recorded.
    """  # noqa: DOC502  # raised by _read
    return _read(project, name)[0]


def read_frozen(project: ProjectSession, name: str, content_id: str) -> bytes:
    """Give the bytes of a document as a snapshot froze them.

    Args:
        project (ProjectSession): The bound project.
        name (str): The snapshot's name.
        content_id (str): The document's content id.

    Returns:
        bytes: Its canonical envelope.

    Raises:
        SnapshotError: As `read_snapshot`, or the snapshot does not hold the document.
    """
    frozen = _read(project, name)[1]
    if content_id not in frozen:
        problem = f"the snapshot {name!r} does not hold {content_id}"
        raise SnapshotError(problem, "name one of its documents")
    return frozen[content_id]


@register_step
class TakeSnapshot(Step):
    """Freeze documents with their provenance record and the lockfile of the environment.

    Attributes:
        name (CollectionName): The snapshot's name; the folder
            ``verification/snapshots/<name>/`` is never overwritten, and a name is used once.
        collection (CollectionName | None): The collection to freeze as it is now.
        revisions (tuple[ContentHash, ...]): The content ids to freeze instead.
        lockfile (ProjectPath): The ``uv.lock`` file this environment was installed from; by
            default the one at the project root.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "snapshot"
    summary: ClassVar[str] = (
        "Freeze a collection or a list of documents into verification/snapshots/<name>/ with "
        "their bytes, the provenance record, the uv.lock file and checksums."
    )
    output_model: ClassVar[type[BaseModel]] = FileContents
    effect: ClassVar[Effect] = "files"

    name: CollectionName
    collection: CollectionName | None = None
    revisions: tuple[ContentHash, ...] = Field(default=(), max_length=MAX_MEMBERS)
    lockfile: ProjectPath = ProjectPath.model_validate(LOCKFILE)

    @field_validator("revisions")
    @classmethod
    def _distinct(cls, revisions: tuple[str, ...]) -> tuple[str, ...]:
        return require_distinct(revisions)

    @model_validator(mode="after")
    def _one_source(self) -> Self:
        """Refuse a snapshot of nothing, or of two things.

        Returns:
            Self: The unchanged step.

        Raises:
            ValueError: Both ``collection`` and ``revisions`` are given, or neither.
        """
        if (self.collection is None) == (not self.revisions):
            message = "give either a collection or the content ids to freeze"
            raise ValueError(message)
        return self

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> FileContents:
        """Plan the files of the snapshot; nothing is written.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): The door that called; passed on to a step that is re-run.

        Returns:
            FileContents: The five files, and the annotation log if it has an entry; with a
                warning where a user-written text in them holds an absolute path.

        Raises:
            SnapshotError: The name is taken, the lockfile cannot be read or is not the one of
                this environment, the provenance record cannot be made, or a result is not stored.
            LogError: The annotation log of the project is damaged.
        """  # noqa: DOC502  # LogError by log_bytes
        project = bound_session(fetch, "a snapshot is taken")
        if _line_of(project, self.name) is not None:
            problem = f"the project already took a snapshot {self.name!r}"
            raise SnapshotError(problem, "choose another name")
        ids = self.revisions
        if self.collection is not None:
            ids = project_collections(project).named(self.collection).members
        require_known(project, ids)
        try:
            lockfile = read_capped(self.lockfile.path, MAX_TOML_BYTES)
        except OSError:
            problem = f"the lockfile {self.lockfile.given} cannot be read"
            raise SnapshotError(problem, _LOCK_NEXT) from None
        frozen = {content_id: _envelope(project, content_id, door) for content_id in ids}
        annotations = log_bytes(project.annotations)
        files = _planned_files(self.name, self.collection, frozen, lockfile, annotations)
        return FileContents(
            files=tuple(
                FileContent(path=f"{SNAPSHOT_FOLDER}/{self.name}/{name}", data=data)
                for name, data in files.items()
            ),
            warnings=_path_warnings(files, project.project.root),
        )

    @override
    def check_written(self, paths: tuple[Path, ...]) -> None:
        """Read the written files back, then tell of the notes that go out with them.

        A commit never leaves a snapshot that does not read.

        Args:
            paths (tuple[Path, ...]): The written files.
        """
        written = {path.name: read_capped(path, MAX_OBJECT_BYTES) for path in paths}
        check_snapshot(written)
        tell_of_notes(written.get(ANNOTATIONS_FILE, b"").decode())


@register_step
class ShowSnapshot(Step):
    """Read a snapshot back and check every byte of it; a view, it writes nothing.

    Attributes:
        name (CollectionName): The snapshot's name.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "show_snapshot"
    summary: ClassVar[str] = (
        "Show the documents and the provenance record of a snapshot after checking that every "
        "file of it is the one that was written."
    )
    output_model: ClassVar[type[BaseModel]] = Snapshot
    effect: ClassVar[Effect] = "view"

    name: CollectionName

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> Snapshot:
        """Check and read the snapshot in the bound project.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the snapshot is the same from every door.

        Returns:
            Snapshot: The snapshot.
        """
        return read_snapshot(bound_session(fetch, "a snapshot is read"), self.name)
