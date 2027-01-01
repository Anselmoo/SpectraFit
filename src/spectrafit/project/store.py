"""Write-once, content-addressed object store.

An object is one stored envelope under ``<root>/objects/<first 2 hex>/<64 hex>.json``, named by its
content id. A kept step (`spectrafit.project.paths.StoredStep`) is an object like any other; its id
is its operation digest (`object_id`). The store never overwrites: an id names one set of bytes for
good. `ObjectStore.get` verifies the stored bytes against the requested id before it validates
anything, so a flipped bit, a truncated file or a file under the wrong name is reported as damage,
not as a schema problem.

An id covers the document type, the MODEL and the body, not REVISION or ADDITION, so
one file serves every version of a MODEL that writes the same body. The version label is the one
of the first writer; `ObjectStore.put` says when a later version may rely on that file.
"""

import contextlib
import errno
import os
import re
import secrets
import sys
from pathlib import Path
from typing import ClassVar, Final

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from spectrafit.errors import SchemaError, StoreError, describe, shorten
from spectrafit.project.hashing import content_hash, content_hash_of_body, known_under
from spectrafit.project.identities import Digest, result_digest_of_body
from spectrafit.project.paths import StoredStep
from spectrafit.project.registry import REGISTRY
from spectrafit.schema import (
    Document,
    Registry,
    SchemaVer,
    Stored,
    dump_envelope,
    read_stored,
)
from spectrafit.schema.canonical import canonical_bytes
from spectrafit.schema.io import MAX_OBJECT_BYTES, open_stored, read_capped, read_envelope

_ID: Final = re.compile(r"sha256:([0-9a-f]{64})")
_TYPE_AT_END: Final = re.compile(
    rb',"doc_type":"([a-z0-9_]+)","schema_version":"[0-9]+-[0-9]+-[0-9]+"\}\Z'
)
"""The end of a canonical envelope: its keys are sorted, so the body comes before the type."""
_END_BYTES: Final = 256
"""How much of an object `ObjectStore.stored_type` reads; a document type is a short name."""
_FSYNC_DIRECTORIES: Final = sys.platform != "win32"
"""Windows cannot open a directory to fsync it; elsewhere the rename is made durable."""
_O_BINARY: Final = getattr(os, "O_BINARY", 0)
_RESTORE: Final = "restore the object from a backup; the store never repairs or overwrites objects"
_NO_HARD_LINKS: Final = frozenset(
    {errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL}
)
"""What `os.link` reports on a file system without hard links (exFAT, FAT32, some shares)."""
_PERMISSIONS: Final = (
    "check that the object is a regular file and that you may read and write the object store"
)

__all__ = ["ObjectStore", "StoreError"]


def object_id(doc: Document) -> str:
    """Return the id the store keeps a document under.

    Args:
        doc (Document): The document.

    Returns:
        str: The operation digest of a kept step, the content hash of every other document.
    """
    return doc.digest() if isinstance(doc, StoredStep) else content_hash(doc)


class ObjectStore(BaseModel):
    """Write-once store of documents by content id.

    `put` writes documents built in memory. A `Stored` that carries extensions cannot be
    written here; that would need its own writer. `contains` only looks for the file;
    `get` is the verifying read.

    Attributes:
        root (Path): Directory holding ``objects/``; created on the first `put`.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    root: Path

    @field_validator("root")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        """Pin the store to one directory, whatever the working directory does later.

        Args:
            value (Path): The root as given.

        Returns:
            Path: The root made absolute; symbolic links are not resolved.
        """
        return value.absolute()

    def put(
        self,
        doc: Document,
        registry: Registry = REGISTRY,
        *,
        created: list[Path] | None = None,
    ) -> str:
        """Write a document; an object already stored for it is left untouched.

        The bytes are `dump_envelope` of the document and the id is its `object_id`.
        They are written to a uniquely named temporary file in the target directory,
        flushed and fsynced, linked to the final name with `os.link`, and then the
        directory is fsynced where the platform allows it; a new shard directory also
        gets its entry in ``objects/`` fsynced, and a new ``objects/`` its entry in the
        root. The temporary file is removed on any failure, including an interrupt.
        No reader ever sees a partial file. The link fails if the name is taken, so of
        several writers the first one's file stays, and every other one checks it as it
        would check an object stored long before. On a file system without hard links the
        name is checked once more and the file renamed; there, a writer that finishes
        between these two calls is still overwritten.

        An object stored by another version of the same MODEL holds the same body under
        another version label. It is kept as it is if reading it with ``registry`` gives
        ``doc``. It is refused if the migrations make another document of it: the file
        cannot hold both, and a new label would give the older document a new meaning.

        A directory fsync that fails raises `OSError` after the object is in place; a
        retry is then a no-op.

        Args:
            doc (Document): The document to store.
            registry (Registry): Registry holding the type of ``doc`` and its migration
                chain, the one later reads use; asked only if another version of the
                document is stored.
            created (list[Path] | None): Gets the object's file appended if this call put
                it there, also if the call fails after that; a caller that undoes its work
                removes exactly these files.

        Returns:
            str: Its content id, ``sha256:`` plus 64 hex digits.

        Raises:
            StoreError: If the envelope is larger than `MAX_OBJECT_BYTES`, which no read
                accepts, or if an object with the same id is damaged or cannot be read for the
                comparison, or was stored by another version of the type and does not read
                as ``doc``; the message then names both versions.
            SchemaError: If the body holds a non-finite float or an integer outside plus
                or minus (2^53 - 1).
            OSError: If the file system refuses a write.
            Exception: Whatever a migration raises that `read_stored` does not translate.
        """  # noqa: DOC502  # raised by helpers and the file system
        content_id = object_id(doc)
        data = dump_envelope(doc)
        if len(data) > MAX_OBJECT_BYTES:
            problem = f"the document takes {len(data)} bytes, more than {MAX_OBJECT_BYTES}"
            raise StoreError(problem, "store it as several smaller documents")
        path = self._path(content_id)
        if path.exists() or not self._publish(path, data, created):
            self._require_readable_as(doc, path, data, content_id, registry)
        return content_id

    def renew(self, content_id: str) -> bool:
        """Set the file time of a stored object to now, so a cleanup takes it for a young one.

        A writer that is about to name an object calls it before it relies on the file: `put`
        leaves an object that is stored already as old as it was (`spectrafit.project.gc`). The
        bytes are left alone. A file whose time this user may not set keeps it.

        Args:
            content_id (str): ``sha256:`` plus 64 lowercase hex digits.

        Returns:
            bool: True if an object is stored under the id.

        Raises:
            StoreError: If the id is malformed.
        """  # noqa: DOC502  # raised by _path
        path = self._path(content_id)
        try:
            os.utime(path)
        except FileNotFoundError:
            return False
        except OSError:
            return path.exists()
        return True

    def get[D: Document](self, model: type[D], content_id: str, registry: Registry) -> Stored[D]:
        """Read an object, verifying its bytes against ``content_id`` before validating.

        The id is recomputed from the stored ``doc_type``, the stored MODEL and the raw
        stored body, also when the stored MODEL is the previous one and the read
        migrates; the migrated document keeps the stored id.

        Args:
            model (type[D]): The document type expected; must be registered.
            content_id (str): ``sha256:`` plus 64 lowercase hex digits.
            registry (Registry): Registry holding ``model`` and its migration.

        Returns:
            Stored[D]: The document with its content id, stored version and extensions.

        Raises:
            StoreError: If the id is malformed, no such object exists, the file cannot
                be read, is not an envelope in canonical bytes, or does not hash to
                ``content_id``.
            SchemaError: If the verified bytes do not read under ``model`` (wrong type,
                version outside the migration window, invalid body).
        """  # noqa: DOC502  # SchemaError is raised by read_stored
        return read_stored(model, self._read_verified(content_id), registry, content_id)

    def get_any(self, content_id: str, registry: Registry) -> Stored[Document]:
        """Read an object whose document type the caller does not know, verifying it first.

        The stored ``doc_type`` picks the registered model; the read is then the same as
        `get` with that model.

        Args:
            content_id (str): ``sha256:`` plus 64 lowercase hex digits.
            registry (Registry): Registry holding the stored document type.

        Returns:
            Stored[Document]: The document with its content id, stored version and
                extensions.

        Raises:
            StoreError: As `get`, for a malformed id, a missing, unreadable or damaged object.
            SchemaError: If the stored document type is not registered, or as `get`.
        """  # noqa: DOC502  # StoreError by _read_verified, SchemaError also by read_stored
        raw = self._read_verified(content_id)
        doc_type = read_envelope(raw).doc_type
        try:
            model = registry.model_for(doc_type)
        except KeyError as error:
            problem = f"object {content_id} is a {shorten(doc_type)}, a type this code cannot read"
            raise SchemaError(problem, "read it with a version that knows this type") from error
        return read_stored(model, raw, registry, content_id)

    def fetch(self, content_id: str, registry: Registry) -> Document:
        """Read an object as a lineage uses it: the document, known by its stored id.

        Args:
            content_id (str): ``sha256:`` plus 64 lowercase hex digits.
            registry (Registry): Registry holding the stored document type.

        Returns:
            Document: The document at this code's schema. Where a migration changed its body,
                `spectrafit.project.hashing.stored_id` still gives ``content_id``. A document
                of a newer version, read without the fields this code does not know, gets no
                such name: what is missing may matter, so a step that names it is refused.

        Raises:
            StoreError: As `get_any`.
            SchemaError: As `get_any`.
        """  # noqa: DOC502  # raised by get_any
        read = self.get_any(content_id, registry)
        return known_under(read.document, content_id) if read.migrated else read.document

    def envelope(self, content_id: str) -> bytes:
        """Give the bytes an object is stored as, checked against its id, before any migration.

        Args:
            content_id (str): ``sha256:`` plus 64 lowercase hex digits.

        Returns:
            bytes: The canonical JSON envelope, as `put` wrote it.

        Raises:
            StoreError: As `get`, for a malformed id, a missing, unreadable or damaged object.
        """  # noqa: DOC502  # raised by _read_verified
        return self._read_verified(content_id)

    def stored_answer(self, content_id: str) -> Digest:
        """Give the ResultDigest of the body as it is stored, before any migration.

        A recipe written when the object was stored names this answer.

        Args:
            content_id (str): ``sha256:`` plus 64 lowercase hex digits.

        Returns:
            Digest: The ResultDigest of the verified stored body.

        Raises:
            StoreError: As `get`, for a malformed id, a missing, unreadable or damaged object.
        """  # noqa: DOC502  # raised by _read_verified
        envelope = read_envelope(self._read_verified(content_id))
        return result_digest_of_body(envelope.doc_type, envelope.body)

    def contains(self, content_id: str) -> bool:
        """Report whether an object is stored under an id; the bytes are not verified.

        Args:
            content_id (str): ``sha256:`` plus 64 lowercase hex digits.

        Returns:
            bool: True if a file exists under the id.

        Raises:
            StoreError: If the id is malformed.
        """  # noqa: DOC502  # raised by _path
        return self._path(content_id).is_file()

    def ids(self) -> tuple[str, ...]:
        """List the content ids of every object file, sorted; no bytes are read or verified.

        Only files named ``objects/<first 2 hex>/<64 hex>.json`` count: a temporary file of a
        write in progress, a stray file, a folder of another name or a shard that is a symbolic
        link is not an object.

        Returns:
            tuple[str, ...]: The ids; empty if the store has no objects folder yet.
        """
        found: list[str] = []
        for shard in sorted((self.root / "objects").glob("??")):
            if shard.is_symlink() or not shard.is_dir():
                continue
            found.extend(
                f"sha256:{path.stem}"
                for path in sorted(shard.glob("*.json"))
                if path.is_file()
                and not path.is_symlink()
                and path.stem[:2] == shard.name
                and _ID.fullmatch(f"sha256:{path.stem}") is not None
            )
        return tuple(found)

    def delete(self, content_id: str, *, older_than: float | None = None) -> bool:
        """Remove one object file; the one place the store gives up its write-once rule.

        Only `spectrafit.project.gc` calls it, with an id its plan lists. The file is moved aside
        first and its time read then, so a commit that renewed it (`renew`) gets it back, and one
        that comes later finds nothing and writes its own. An empty shard folder is left in place.

        Args:
            content_id (str): ``sha256:`` plus 64 lowercase hex digits.
            older_than (float | None): Keep a file with a later time, in seconds since the epoch;
                None removes it whatever its time.

        Returns:
            bool: True if a file was removed, False if there was none or it was kept.

        Raises:
            StoreError: If the id is malformed.
            OSError: If the file system refuses.
        """  # noqa: DOC502  # raised by _path and unlink
        path = self._path(content_id)
        aside = temporary_beside(path)
        try:
            path.rename(aside)
        except FileNotFoundError:
            return False
        kept = older_than is not None and aside.stat().st_mtime > older_than
        if kept:
            _place(aside, path)
        aside.unlink(missing_ok=True)
        return not kept

    def stored_type(self, content_id: str) -> str | None:
        """Give the document type of an object from the end of its file, without its body.

        Like `contains` it verifies no bytes, and it takes the same time for every size.

        Args:
            content_id (str): ``sha256:`` plus 64 lowercase hex digits.

        Returns:
            str | None: The type name; None if no object is stored, it cannot be opened, or
                its end is not that of a canonical envelope.

        Raises:
            StoreError: If the id is malformed.
        """  # noqa: DOC502  # raised by _path
        try:
            with open_stored(self._path(content_id)) as handle:
                size = handle.seek(0, os.SEEK_END)
                handle.seek(max(0, size - _END_BYTES))
                found = _TYPE_AT_END.search(handle.read())
        except OSError:
            return None
        return None if found is None else found.expand(rb"\1").decode()

    def _read_verified(self, content_id: str) -> bytes:
        """Read the bytes stored under an id and check they hash to it.

        Returns:
            bytes: The canonical envelope bytes.

        Raises:
            StoreError: If the id is malformed, no such object exists, the file cannot be
                read, or its bytes are not a canonical envelope that hashes to the id.
        """
        path = self._path(content_id)
        try:
            raw = read_capped(path, MAX_OBJECT_BYTES)
        except FileNotFoundError as error:
            problem = f"no object {content_id} in the object store"
            raise StoreError(problem, "check the id, or put the object first") from error
        except OSError as error:
            problem = f"object {content_id} cannot be read ({describe(error)})"
            raise StoreError(problem, _PERMISSIONS) from error
        check_envelope(raw, content_id)
        return raw

    def object_path(self, content_id: str) -> Path:
        """Return the file an object is kept in, whether or not it exists.

        Args:
            content_id (str): The id.

        Returns:
            Path: The object's file below the store root.

        Raises:
            StoreError: If the id is not ``sha256:`` and 64 lowercase hex digits.
        """  # noqa: DOC502  # raised by _path
        return self._path(content_id)

    def _path(self, content_id: str) -> Path:
        if _ID.fullmatch(content_id) is None:
            problem = (
                f"not a content id (sha256: plus 64 lowercase hex digits): {shorten(content_id)}"
            )
            raise StoreError(problem, "pass sha256: followed by 64 lowercase hex digits")
        digest = content_id.removeprefix("sha256:")
        return self.root / "objects" / digest[:2] / f"{digest}.json"

    def _publish(self, path: Path, data: bytes, created: list[Path] | None) -> bool:
        """Write an object durably under its name, unless another writer took the name.

        Args:
            path (Path): The object's file.
            data (bytes): Its bytes.
            created (list[Path] | None): Gets ``path`` as soon as the file is in place.

        Returns:
            bool: True if this call put the file there, False if one was there already.
        """
        directories = (path.parent, *self._make_directories(path))
        temporary = temporary_beside(path)
        try:
            write_new_file(temporary, data)
            placed = _place(temporary, path)
            if placed and created is not None:
                created.append(path)
        finally:
            with contextlib.suppress(FileNotFoundError):
                temporary.unlink()
        if _FSYNC_DIRECTORIES:
            for directory in directories:
                _fsync_directory(directory)
        return placed

    def _make_directories(self, path: Path) -> list[Path]:
        """Create the missing directories above an object.

        Returns:
            list[Path]: The existing parents whose directory entry changed, nearest
                first: they need an fsync once the object is in place.
        """
        created: list[Path] = []
        for directory in (path.parent, path.parent.parent, self.root):
            if directory.exists():
                break
            created.append(directory.parent)
        path.parent.mkdir(parents=True, exist_ok=True)
        return created

    @staticmethod
    def _require_readable_as(
        doc: Document, path: Path, data: bytes, content_id: str, registry: Registry
    ) -> None:
        """Refuse a stored object that does not stand for the document being put.

        Bytes that hash to the id hold the document type, MODEL and body of ``doc``, so they
        can differ from ``data`` only in the REVISION and ADDITION of the version label.

        Args:
            doc (Document): The document being put.
            path (Path): The existing file.
            data (bytes): The envelope `put` would write for ``doc``.
            content_id (str): The id both share.
            registry (Registry): Registry holding the type of ``doc`` and its chain.

        Raises:
            StoreError: If the file cannot be read, is damaged, or does not read as ``doc``.
        """
        try:
            stored = read_capped(path, MAX_OBJECT_BYTES)
        except OSError as error:
            problem = f"object {content_id} exists but cannot be read ({describe(error)})"
            raise StoreError(problem, _PERMISSIONS) from error
        if stored == data:
            return
        if not _hashes_to(stored, content_id):
            problem = f"object {content_id} already exists with different bytes"
            raise StoreError(problem, _RESTORE)
        _require_same_after_migration(doc, stored, data, content_id, registry)


def _require_same_after_migration(
    doc: Document, stored: bytes, data: bytes, content_id: str, registry: Registry
) -> None:
    """Refuse an object of another version whose migrated form is not the document.

    Both envelopes are read and the two documents compared with their defaults
    (`_written_out`), so a migration that writes a default out still gives the same document,
    and one that writes 0 for a default of False does not.

    Args:
        doc (Document): The document being put.
        stored (bytes): The stored envelope, verified against ``content_id``.
        data (bytes): The envelope of ``doc``.
        content_id (str): The id both share.
        registry (Registry): Registry holding the type of ``doc`` and its chain.

    Raises:
        StoreError: If the stored object cannot be read at the version of ``doc``, or reads as
            another document; the message names both versions.
    """
    model = type(doc)
    label = read_envelope(stored).schema_version
    held = f"object {content_id} is stored as {model.DOC_TYPE} {label}"
    try:
        migrated = read_stored(model, stored, registry, content_id).document
        own = read_stored(model, data, registry, content_id).document
        same = _written_out(migrated) == _written_out(own)
    except SchemaError as error:
        problem = f"{held} and cannot be read at {model.SCHEMA_VERSION}: {error.problem}"
        raise StoreError(problem, error.next_step) from error
    if not same:
        problem = (
            f"{held}, and migrating it to {model.SCHEMA_VERSION} gives another document than "
            "the one to store"
        )
        next_step = (
            f"store this document in a new project, and report that {model.DOC_TYPE} needs a "
            "new MODEL"
        )
        raise StoreError(problem, next_step)


def _written_out(doc: Document) -> tuple[bytes, bytes]:
    """Write a document in the two forms that together tell it from another one.

    The envelope leaves out a field that equals its default, and Python holds 0 equal to
    False. The full form shows such a field, but has null for a non-finite default, which the
    envelope tells from None.

    Args:
        doc (Document): The document.

    Returns:
        tuple[bytes, bytes]: The envelope, and the canonical JSON of every field.
    """
    full = doc.model_dump_json(by_alias=True).encode()
    return dump_envelope(doc), canonical_bytes(full)


def _hash_of_canonical_envelope(raw: bytes, content_id: str) -> str:
    """Check the stored bytes are canonical, then recompute the id from the body (`object_id`).

    Returns:
        str: The id the stored doc_type, MODEL and body hash to.

    Raises:
        StoreError: If the bytes are not an envelope of exactly doc_type, schema_version
            and an object body, are not the canonical JSON of that envelope (whitespace,
            key order or number form differ), the version is malformed or the body cannot
            be hashed; the cause is chained where there is one.
    """
    try:
        envelope = read_envelope(raw)
        canonical = envelope.canonical()
    except SchemaError as error:
        why = describe(error.__cause__ or error)
        problem = f"object {content_id} is damaged: not a document envelope: {why}"
        raise StoreError(problem, _RESTORE) from error
    if canonical != raw:
        problem = f"object {content_id} is not canonical: its bytes differ from the RFC 8785 form"
        raise StoreError(problem, _RESTORE)
    try:
        model = SchemaVer.parse(envelope.schema_version).model
        if envelope.doc_type == StoredStep.DOC_TYPE:
            return StoredStep.model_validate(envelope.body).digest()
        return content_hash_of_body(envelope.doc_type, model, envelope.body)
    except (SchemaError, ValidationError) as error:
        problem = f"object {content_id} is damaged: {describe(error)}"
        raise StoreError(problem, _RESTORE) from error


def check_envelope(raw: bytes, content_id: str) -> None:
    """Check that bytes are the canonical envelope of the document an id names.

    Args:
        raw (bytes): The bytes, from the store or from a copy of an object.
        content_id (str): The id they must hash to.

    Raises:
        StoreError: If they are not a canonical envelope, or hash to another id.
    """
    actual = _hash_of_canonical_envelope(raw, content_id)
    if actual != content_id:
        problem = f"object {content_id} is damaged: its stored bytes hash to {actual}"
        raise StoreError(problem, _RESTORE)


def _hashes_to(raw: bytes, content_id: str) -> bool:
    """Report whether stored bytes are a canonical envelope that hashes to an id.

    Args:
        raw (bytes): The stored bytes.
        content_id (str): The id they are stored under.

    Returns:
        bool: False for damage of any kind.
    """
    try:
        return _hash_of_canonical_envelope(raw, content_id) == content_id
    except StoreError:
        return False


def _place(temporary: Path, path: Path) -> bool:
    """Give a finished temporary file its final name, unless the name is taken.

    Args:
        temporary (Path): The finished file.
        path (Path): The final name, in the same folder.

    Returns:
        bool: False if something is at ``path`` already; it is left as it is.

    Raises:
        OSError: If the file system refuses, other than for lack of hard links.
    """
    try:
        os.link(temporary, path)
    except FileExistsError:
        return False
    except OSError as error:
        if error.errno not in _NO_HARD_LINKS:
            raise
        if os.path.lexists(path):
            return False
        temporary.replace(path)
    return True


def temporary_beside(path: Path) -> Path:
    """Name a hidden temporary file beside ``path`` that no one can predict.

    Args:
        path (Path): The final file.

    Returns:
        Path: ``.<stem>.<16 random hex digits>.tmp`` in the same folder.
    """
    return path.with_name(f".{path.stem}.{secrets.token_hex(8)}.tmp")


def write_new_file(path: Path, data: bytes, *, mode: int = 0o666) -> None:
    """Create a file that must not exist yet, write the bytes and fsync them.

    The exclusive create never follows a symbolic link at ``path``: a link planted there,
    even a dangling one, makes the call fail instead of writing through it. The file is created
    with ``mode`` less the process umask, so the umask can narrow the mode but never widen it.
    If the bytes cannot be written, on a full disk for example, the file this call created is
    removed again, so no half-written file stays under the name.

    Args:
        path (Path): The new file; use an unpredictable name beside the final one.
        data (bytes): The bytes.
        mode (int): The permission bits the file is created with; ``0o600`` for a file only its
            owner may read or write.

    Raises:
        FileExistsError: If anything, a symbolic link included, is already at ``path``.
    """  # noqa: DOC502  # raised by os.open
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY, mode)
    try:
        handle = os.fdopen(descriptor, "wb")
    except BaseException:
        os.close(descriptor)  # fdopen did not take ownership
        path.unlink(missing_ok=True)
        raise
    try:
        with handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)  # the exclusive create made it, so it is ours
        raise


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
