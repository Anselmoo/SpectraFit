"""Read and write paths of stored documents: strict input, tolerant stored reads.

The stored form of every document is the envelope ``{"doc_type", "schema_version", "body"}``
in RFC 8785 canonical JSON. Two read paths exist:

- `load_input` (TOML, MCP, user JSON) rejects every unknown field.
- `read_stored` reads what a store holds. A body written by a newer ADDITION of the same
  MODEL and REVISION may hold keys this code does not know, at any depth; they are moved
  into ``extensions``, keyed by RFC 6901 JSON pointer, and `dump_envelope` writes them
  back in place, so the stored bytes round-trip. A body of a newer REVISION is refused:
  a REVISION may change how fields this code knows must be read, so dropping
  its new keys could misread them. A body of an older version runs through the type's
  migration chain, one step per version step up to this code's version, and is then
  validated strictly. A type without a chain reads an older body of its own
  MODEL unchanged, and a version older than the chain's start enters the chain there.
  Two or more MODELs behind is refused.

All validation runs in Pydantic's strict JSON mode: the data are JSON, so a list fills a
tuple and an integer fills a float, but a string never fills a number.
"""

import copy
import errno
import itertools
import os
import re
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import BinaryIO, ClassVar, Final, cast

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError
from pydantic_core import ErrorDetails

from spectrafit.errors import (
    SchemaError,
    SpectraFitError,
    describe,
    location,
    raised_in_validation,
    shorten,
)
from spectrafit.schema.canonical import canonical_json, parse_json
from spectrafit.schema.document import Document, MigrationChain, MigrationStep, Registry
from spectrafit.schema.version import SchemaVer

type _Token = str | int

_NO_EXTENSIONS: Final[Mapping[str, JsonValue]] = MappingProxyType({})
_BAD_ESCAPE: Final = re.compile(r"~(?![01])")
_ARRAY_INDEX: Final = re.compile(r"0|[1-9][0-9]*")
_CONTENT_ID: Final = re.compile(r"sha256:[0-9a-f]{64}")

_CHECK_BYTES: Final = "check that the bytes are a stored SpectraFit document of this type"
_CHECK_SCHEMA: Final = "check the document against the schema of its doc_type"
_UPDATE: Final = "update SpectraFit to read it"
_WRITER: Final = (
    "check which writer stored the document; SpectraFit reads only bodies in its own canonical form"
)
MAX_OBJECT_BYTES: Final = 2**30
"""Most bytes of one stored object, shard or snapshot file that is read or stored: 1 GiB, room for
a signal of 2^23 points, the row ceiling of the table readers, with axis, values and sigma."""
MAX_LOG_BYTES: Final = 2**28
"""Most bytes of a log, index, plan or action file that is read or grows: 256 MiB."""
MAX_TOML_BYTES: Final = 2**22
"""Most bytes of a TOML file or text that is parsed: 4 MiB. It does not bound the time and memory
of ``tomllib``, which grow with the square of the parts of a dotted key; `checked_toml` does."""
MAX_TOML_KEY_PARTS: Final = 16
"""Most parts of one dotted TOML key. SpectraFit's own files need five; a 4 MiB
text of keys and headers of this many parts still takes up to about 20 s and 1.8 GiB, against
2 s with short keys."""
_TOML_PART: Final = r"""(?:[A-Za-z0-9_-]++|"(?:[^"\\\n]++|\\.)*+"?|'[^'\n]*+'?)"""
_TOML_TOKEN: Final = re.compile(
    r"""#[^\n]*+|"{3}(?:[^"\\]++|\\.|"{1,2}(?!"))*+"{0,5}|'{3}(?:[^']++|'{1,2}(?!'))*+'{0,5}|"""
    rf"{_TOML_PART}(?P<more>(?:[ \t]*+\.[ \t]*+{_TOML_PART})*+)",
    re.DOTALL,
)
"""A comment, a multi-line string, or parts joined by dots: a key, a number or a one-line string.
An unclosed string runs to the end of its line, so the search stays linear on any text."""
_TOML_JOINT: Final = re.compile(rf"[ \t]*+\.[ \t]*+{_TOML_PART}", re.DOTALL)
_EXTENSIONS: Final = "pass the extensions exactly as read_stored returned them"

__all__ = [
    "MAX_LOG_BYTES",
    "MAX_OBJECT_BYTES",
    "MAX_TOML_BYTES",
    "MAX_TOML_KEY_PARTS",
    "Envelope",
    "SchemaError",
    "Stored",
    "checked_toml",
    "dump_body",
    "dump_envelope",
    "load_input",
    "open_stored",
    "read_capped",
    "read_envelope",
    "read_stored",
]


def open_stored(path: Path) -> BinaryIO:
    """Open a file for reading bytes, without ever waiting for another program.

    Opening a named pipe waits until somebody writes to it, so one pipe in a project would stop
    the program, and with it a whole server. A device is opened: `read_capped` limits it.

    Args:
        path (Path): The file; a link is followed.

    Returns:
        BinaryIO: The open file; the caller closes it.

    Raises:
        OSError: The file cannot be opened, or is a named pipe; the latter has ``errno.EINVAL``.
    """
    handle = open(path, "rb", opener=_open_at_once)  # noqa: SIM115  # Path.open takes no opener; the caller closes it
    if stat.S_ISFIFO(os.fstat(handle.fileno()).st_mode):
        handle.close()
        raise OSError(errno.EINVAL, "a named pipe, not a file", str(path))
    return handle


def _open_at_once(path: str, flags: int) -> int:
    # the opener of `open_stored`: O_NONBLOCK does not exist on Windows, where no such pipe does
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0))


def read_capped(path: Path, limit: int) -> bytes:
    """Read a file whole, unless it is larger than the reader accepts.

    A larger regular file is refused by its size, before a byte is read. A file whose size says
    nothing, such as a device, is read up to one byte beyond the limit.

    Args:
        path (Path): The file.
        limit (int): Most bytes the reader accepts.

    Returns:
        bytes: The content.

    Raises:
        OSError: The file cannot be opened or read, is a named pipe (`open_stored`) or a terminal
            without input (``errno.EAGAIN``), or is larger than ``limit``; the last has
            ``errno.EFBIG`` and a text that names the limit.
    """
    with open_stored(path) as handle:
        size = os.fstat(handle.fileno()).st_size
        data = b"" if size > limit else _read_now(handle, size + 1, path)
        if len(data) > size:
            data += _read_now(handle, limit + 1 - len(data), path)
    if max(size, len(data)) > limit:
        raise OSError(errno.EFBIG, f"larger than {limit} bytes", str(path))
    return data


def _read_now(handle: BinaryIO, count: int, path: Path) -> bytes:
    # a terminal opened by `open_stored` gives None, not bytes, when nothing was typed
    data: bytes | None = handle.read(count)
    if data is None:
        raise OSError(errno.EAGAIN, "a device that gives no data, not a file", str(path))
    return data


def checked_toml(text: str) -> str:
    """Return a TOML text unchanged, unless one of its dotted keys is too long to parse safely.

    Every ``tomllib.loads`` of the package takes its text from here: ``tomllib``
    keeps each prefix of a dotted key, so 64 KiB of ``a.a.a`` need more than 3 GiB. Dots inside
    strings, comments and numbers join no key parts and do not count. The text is not checked to be
    TOML; up to its first syntax error the keys found here are those the parser would build.

    Args:
        text (str): The text about to be parsed.

    Returns:
        str: The same text.

    Raises:
        ValueError: If a key, a table header or a key of an inline table has more than
            `MAX_TOML_KEY_PARTS` parts.

    Examples:
        >>> checked_toml("a.b = 1.5")
        'a.b = 1.5'
    """
    if text.count(".") < MAX_TOML_KEY_PARTS:
        return text
    for token in _TOML_TOKEN.finditer(text):
        joints = _TOML_JOINT.finditer(token["more"] or "")
        if next(itertools.islice(joints, MAX_TOML_KEY_PARTS - 1, None), None) is not None:
            message = f"a dotted key has more than {MAX_TOML_KEY_PARTS} parts"
            raise ValueError(message)
    return text


class Stored[D: Document](BaseModel):
    """A document read from the store, with what is needed to write it back unchanged.

    Attributes:
        content_id (str): Identity of the stored body, ``sha256:`` plus 64 hex digits;
            carried from the store, never recomputed after a migration.
        stored_version (SchemaVer): Version the body was written under; pass it to
            `dump_envelope` to write a document that was not migrated back unchanged.
        migrated (bool): Whether a migration step ran. A migrated document is written at
            the code version, never under ``stored_version``: the label would be wrong and
            the next read would run the steps a second time. `dump_envelope` refuses it.
        document (D): The validated document at this code's schema.
        extensions (dict[str, JsonValue]): Body keys a newer ADDITION wrote and this code
            does not know, keyed by RFC 6901 JSON pointer into the body.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    content_id: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    stored_version: SchemaVer
    migrated: bool
    document: D
    extensions: dict[str, JsonValue]


class Envelope(BaseModel):
    """The three keys of a stored document and nothing else, before its type is known.

    Attributes:
        doc_type (str): Document type name.
        schema_version (str): Version the body was written under, ``MODEL-REVISION-ADDITION``.
        body (dict[str, JsonValue]): The body as parsed JSON values.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    doc_type: str
    schema_version: str
    body: dict[str, JsonValue]

    def canonical(self) -> bytes:
        """Write the envelope in the one form a store or a log may hold.

        Returns:
            bytes: Its RFC 8785 bytes; bytes read from a file must equal them.

        Raises:
            SchemaError: If the body holds what `canonical_json` cannot write.
        """  # noqa: DOC502  # raised by canonical_json
        return canonical_json(
            {
                "doc_type": self.doc_type,
                "schema_version": self.schema_version,
                "body": self.body,
            }
        )


def dump_body(doc: Document) -> dict[str, JsonValue]:
    """Return the stored body of a document: JSON values, defaults left out.

    Leaving defaults out keeps every existing body, and so its content id, unchanged
    when an ADDITION adds an optional field.

    Args:
        doc (Document): The document to dump.

    Returns:
        dict[str, JsonValue]: The body as JSON values, by alias, without default values.
    """
    # mode="json" yields only JSON types, so the cast is exact.
    return cast(
        "dict[str, JsonValue]",
        doc.model_dump(mode="json", exclude_defaults=True, by_alias=True),
    )


def dump_envelope(
    doc: Document,
    extensions: Mapping[str, JsonValue] = _NO_EXTENSIONS,
    version: SchemaVer | None = None,
    registry: Registry | None = None,
) -> bytes:
    """Write a document as the canonical bytes of its stored envelope.

    Args:
        doc (Document): The document to write.
        extensions (Mapping[str, JsonValue]): Unknown body keys by RFC 6901 pointer, as
            read into `Stored.extensions`; each is put back at its place in the body. A
            missing object on the way is recreated (its known content was a default);
            a hand-built pointer through a field that is None therefore yields a body no
            reader accepts.
        version (SchemaVer | None): Only for writing a read document back unchanged:
            pass `Stored.stored_version`, and only if `Stored.migrated` is False.
            Defaults to the type's SCHEMA_VERSION.
        registry (Registry | None): The registry the document was read with; needed when
            ``version`` is older than SCHEMA_VERSION, because only its migration chain tells
            whether a reader would migrate the written body again. Another registry without
            that chain cannot tell.

    Returns:
        bytes: RFC 8785 canonical JSON of ``{"doc_type", "schema_version", "body"}``.

    Raises:
        SchemaError: If ``version`` has another MODEL than the type, or is older than
            SCHEMA_VERSION and no registry holding the type is given or a migration step is
            registered or missing between the two; an extension
            pointer is malformed, nests inside another one, does not name a new key of
            an object, or names a key the body already has, or the body holds a
            non-finite float or an integer outside plus or minus (2^53 - 1).
    """
    model = type(doc)
    written = model.SCHEMA_VERSION if version is None else version
    if written.model != model.SCHEMA_VERSION.model:
        problem = (
            f"{model.DOC_TYPE}: cannot write code version {model.SCHEMA_VERSION} "
            f"as {written}, another MODEL"
        )
        next_step = "pass the stored_version of a document of this MODEL, or no version"
        raise SchemaError(problem, next_step)
    if written < model.SCHEMA_VERSION:
        _require_unmigrated(model, written, registry)
    body = dump_body(doc)
    _merge_extensions(body, extensions)
    return canonical_json(
        {"doc_type": model.DOC_TYPE, "schema_version": str(written), "body": body}
    )


def load_input[D: Document](model: type[D], data: Mapping[str, JsonValue]) -> D:
    """Validate user input (TOML, MCP, user JSON) strictly; unknown fields are rejected.

    Args:
        model (type[D]): The document type to build.
        data (Mapping[str, JsonValue]): The input as JSON values.

    Returns:
        D: The validated document.

    Raises:
        SchemaError: If a field is unknown, missing or of the wrong type, or the data
            hold a non-finite float or an integer outside plus or minus (2^53 - 1).
        SpectraFitError: If a validator of the document raised its own error and that is the
            only error, such as `QualifiedNameError`: it is raised unchanged, as at the CLI and
            MCP doors.
    """  # noqa: DOC502  # the first is raised by _validate_or_raise
    context = f"{model.DOC_TYPE} input for code version {model.SCHEMA_VERSION}"
    try:
        return _validate_or_raise(model, data, context)
    except SchemaError as error:
        cause = error.__cause__
        own = (
            raised_in_validation(cause, SpectraFitError)
            if isinstance(cause, ValidationError)
            else None
        )
        if own is None:
            raise
        raise own from cause


def read_stored[D: Document](
    model: type[D], raw: bytes, registry: Registry, content_id: str
) -> Stored[D]:
    """Read a stored envelope into a document of this code's schema.

    The stored version decides the path. Same MODEL, newer ADDITION of the same REVISION:
    unknown body keys at any depth go to ``extensions``. Same MODEL, newer REVISION: refused,
    because the new REVISION may change how known fields are read; this also
    refuses a document whose only change was a tightened bound. Same version: strict.
    Older version, same or previous MODEL: the registered steps run in order up to the code
    version, then strict validation, no extensions; a missing step is refused by name, never
    skipped. A version older than the chain's start, of the same MODEL as the start, enters
    the chain at the start. A type without a chain reads an older version of its MODEL
    strictly, as it is.
    A MODEL before the previous one is refused, also when steps from it are registered; a newer
    MODEL needs newer code. On every read without a migration, writing the result back must
    reproduce the stored body exactly. The content id is carried, not verified (the store does
    that).

    Accepted limit of the tolerant read: an unknown key below an object key whose name
    also appears as a string value beside it (``{"label": "center", "center": {...}}``)
    is refused, because that key may be a union tag; this holds with or without a union.

    Args:
        model (type[D]): The document type expected; must be the one registered.
        raw (bytes): The stored envelope bytes.
        registry (Registry): Registry holding ``model`` and its migration chain.
        content_id (str): Identity of the stored body, from the store.

    Returns:
        Stored[D]: The document with its content id, stored version and extensions.

    Raises:
        SchemaError: If ``content_id`` is not ``sha256:`` plus 64 lowercase hex digits,
            the bytes are not JSON or not an envelope, the doc_type differs from the
            model's, the model is not the registered one, the version is malformed or
            outside the migration window, the stored REVISION is newer than this code's,
            a migration step on the way is missing or fails, the body is invalid (a string
            holding a lone surrogate included), or it would not round-trip.
        Exception: Whatever a migration raises other than LookupError, TypeError or
            ValueError propagates unchanged.
    """  # noqa: DOC502  # Exception propagates from the migration
    if _CONTENT_ID.fullmatch(content_id) is None:
        problem = f"not a content id (sha256: plus 64 lowercase hex digits): {shorten(content_id)}"
        raise SchemaError(problem, "pass sha256: followed by 64 lowercase hex digits")
    envelope = read_envelope(raw)
    if envelope.doc_type != model.DOC_TYPE:
        problem = (
            f"stored doc_type {shorten(envelope.doc_type)} does not match the requested "
            f"{shorten(model.DOC_TYPE)} ({model.__name__})"
        )
        raise SchemaError(problem, _CHECK_BYTES)
    _require_registered(model, registry)
    code = model.SCHEMA_VERSION
    try:
        stored = SchemaVer.parse(envelope.schema_version)
    except SchemaError as error:
        problem = f"{model.DOC_TYPE}: stored version is malformed (code {code}): {error.problem}"
        raise SchemaError(problem, _CHECK_BYTES) from error
    context = f"{model.DOC_TYPE} stored at {stored}, read by code at {code}"
    if stored.model > code.model:
        problem = f"{context}: the stored MODEL is newer"
        raise SchemaError(problem, _UPDATE)
    if stored.model < code.model - 1:
        problem = f"{context}: more than one MODEL behind"
        next_step = (
            f"this version reads nothing before MODEL {code.model - 1}; "
            "open it with an older SpectraFit version"
        )
        raise SchemaError(problem, next_step)
    path = _migration_path(registry.migration_chain(model.DOC_TYPE), stored, code, context)
    if path:
        document = _validate_or_raise(model, _migrate(envelope.body, path, context), context)
        extensions: dict[str, JsonValue] = {}
    else:
        if stored.revision > code.revision:
            problem = f"{context}: the stored REVISION is newer, so it may be read differently"
            next_step = (
                "open it with the SpectraFit version that wrote it, or replay it from its inputs"
            )
            raise SchemaError(problem, next_step)
        document, extensions = _read_same_model(
            model, envelope.body, context, tolerant=stored > code
        )
        _require_round_trip(document, extensions, envelope.body, context)
    return Stored(
        content_id=content_id,
        stored_version=stored,
        migrated=bool(path),
        document=document,
        extensions=extensions,
    )


# ---------------------------------------------------------------- reading


def read_envelope(raw: bytes) -> Envelope:
    """Read the bytes of a machine document into its envelope, the body not yet validated.

    This is the one place where the JSON of a stored document is parsed: the object
    store, the annotation log, the project manifest and the replay step list all call it.

    Args:
        raw (bytes): The bytes, as a store, a log or a bundle holds them.

    Returns:
        Envelope: Type, version and body.

    Raises:
        SchemaError: If the bytes are not JSON or not an envelope of exactly these three keys.
    """
    try:
        value = parse_json(raw)
    except SchemaError as error:
        problem = f"stored bytes are not valid JSON: {error.problem}"
        raise SchemaError(problem, _CHECK_BYTES) from error
    try:
        return Envelope.model_validate(value)
    except ValidationError as error:
        problem = (
            "stored JSON is not a document envelope {doc_type, schema_version, body}: "
            f"{describe(error)}"
        )
        raise SchemaError(problem, _CHECK_BYTES) from error


def _require_registered(model: type[Document], registry: Registry) -> None:
    try:
        registered = registry.model_for(model.DOC_TYPE)
    except KeyError:
        registered = None
    if registered is not model:
        problem = (
            f"{model.__name__} is not registered as {shorten(model.DOC_TYPE)} in this registry"
        )
        raise SchemaError(problem, "register the model in the registry you pass")


def _migration_path(
    chain: MigrationChain | None, stored: SchemaVer, code: SchemaVer, context: str
) -> tuple[MigrationStep, ...]:
    """Pick the steps that lead from the stored version to the code version, in order.

    From the chain's start on, every version needs a complete path. An older version of the
    start's MODEL has no migrations and enters the chain at the start. Whether its body would have
    validated at the start version cannot be checked without that version's class. By definition of
    ADDITION it does if it was valid at its own version and the REVISION is the same; otherwise only
    the steps and the final validation refuse it.

    Args:
        chain (MigrationChain | None): The type's chain, steps oldest first.
        stored (SchemaVer): Version of the stored body, at most one MODEL behind.
        code (SchemaVer): The type's SCHEMA_VERSION.
        context (str): Document type and both versions, for the message.

    Returns:
        tuple[MigrationStep, ...]: The steps to run; empty if the stored version is not
            older, the type has no chain and the MODEL is the same, or the chain starts at
            the code version.

    Raises:
        SchemaError: If the type has no chain and the MODEL is older, or no step leaves a
            version on the way; the message names that version and the next one the chain
            knows, or the code version. More than one step may be missing between the two.
    """
    if stored >= code or (chain is None and stored.model == code.model):
        return ()
    if chain is None:
        problem = f"{context}: no migration from MODEL {stored.model} is registered"
        raise SchemaError(problem, "register the migration chain with the model")
    leaving = {step.source: step for step in chain.steps}
    position = max(stored, chain.start) if stored.model == chain.start.model else stored
    path: list[MigrationStep] = []
    while position < code:
        step = leaving.get(position)
        if step is None:
            known = (version for version in (chain.start, *leaving) if version > position)
            problem = (
                f"{context}: no migration step leaves {position} on the way to "
                f"{min(known, default=code)}"
            )
            next_step = "register every missing version step with the model"
            raise SchemaError(problem, next_step)
        path.append(step)
        position = step.target
    return tuple(path)


def _migrate(
    body: dict[str, JsonValue], path: Sequence[MigrationStep], context: str
) -> dict[str, JsonValue]:
    """Run the steps of a path on a body, each on the result of the one before.

    Args:
        body (dict[str, JsonValue]): The stored body.
        path (Sequence[MigrationStep]): The steps, oldest first.
        context (str): Document type and both versions, for the message.

    Returns:
        dict[str, JsonValue]: The body at the last step's target version.

    Raises:
        SchemaError: If a step raises LookupError, TypeError or ValueError; the message
            names the step.
    """
    for step in path:
        try:
            body = step.migrate(body)
        except (LookupError, TypeError, ValueError) as error:
            problem = (
                f"{context}: migration step from {step.source} to {step.target} failed with "
                f"{type(error).__name__}: {describe(error)}"
            )
            next_step = "fix the registered migration; the stored document is unchanged"
            raise SchemaError(problem, next_step) from error
    return body


def _validate[D: Document](model: type[D], body: Mapping[str, JsonValue]) -> D:
    # Strict JSON mode: lists fill tuples and integers fill floats, as JSON demands.
    return model.model_validate_json(canonical_json(dict(body)), strict=True)


def _validate_or_raise[D: Document](
    model: type[D], body: Mapping[str, JsonValue], context: str
) -> D:
    try:
        return _validate(model, body)
    except ValueError as error:  # ValidationError, or a value canonical JSON cannot hold
        raise _refusal(context, error) from error


def _refusal(context: str, error: ValueError) -> SchemaError:
    """Say why a body was refused, with the next step of the validator if it gave one.

    Args:
        context (str): The type and the versions of the document.
        error (ValueError): What the validation raised.

    Returns:
        SchemaError: The error to raise. If a validator raised its own `SpectraFitError` and that
            is the only error, the next step is the one of that error.
    """
    if isinstance(error, ValidationError):
        own = raised_in_validation(error, SpectraFitError)
        if own is not None:
            place = location(error.errors()[0]["loc"])
            return SchemaError(f"{context}: {place}: {own.problem}", own.next_step)
    return SchemaError(f"{context}: {describe(error)}", _CHECK_SCHEMA)


def _only_unknown_keys(errors: Sequence[ErrorDetails]) -> list[ErrorDetails]:
    """Return the unknown keys if they alone can be the reason why a body was refused.

    Pydantic leaves an item with an unknown key out of its list and then finds the list too short.
    So an error of an object or list around an unknown key does not count here: the body without
    the unknown keys is validated again, and a real error shows up then. Any other error is real.

    Args:
        errors (Sequence[ErrorDetails]): What the validation of the whole body reported.

    Returns:
        list[ErrorDetails]: The ``extra_forbidden`` errors; empty if there is another real one.
    """
    unknown = [detail for detail in errors if detail["type"] == "extra_forbidden"]
    around = {detail["loc"][:depth] for detail in unknown for depth in range(len(detail["loc"]))}
    others = (detail["loc"] for detail in errors if detail["type"] != "extra_forbidden")
    return unknown if around.issuperset(others) else []


def _read_same_model[D: Document](
    model: type[D], body: dict[str, JsonValue], context: str, *, tolerant: bool
) -> tuple[D, dict[str, JsonValue]]:
    try:
        return _validate(model, body), {}
    except ValidationError as error:
        unknown_keys = _only_unknown_keys(error.errors()) if tolerant else []
        if not unknown_keys:
            raise _refusal(context, error) from error
        stripped = copy.deepcopy(body)  # the parsed body is kept for the round-trip check
        unknown = _locate_unknown_keys(stripped, unknown_keys, context)
    except SchemaError as error:  # a value canonical JSON cannot hold, e.g. a lone surrogate
        problem = f"{context}: {error.problem}"
        raise SchemaError(problem, _CHECK_SCHEMA) from error
    extensions = {pointer: parent.pop(key) for pointer, parent, key in unknown}
    return _validate_or_raise(model, stripped, context), extensions


def _locate_unknown_keys(
    body: dict[str, JsonValue], errors: Sequence[ErrorDetails], context: str
) -> list[tuple[str, dict[str, JsonValue], str]]:
    """Find the object holding each ``extra_forbidden`` key, walking the body by location.

    A location also holds segments that are not in the body: the tag of a union member.
    They are skipped. Nothing is moved, and SchemaError is raised, if one object is reached
    through two different member tags (a plain union guessing the member), a segment is a
    key that also appears as a string value beside it (it may be a tag), or two locations
    give the same pointer. Every lookup is checked first, so the walk itself raises no
    KeyError or IndexError.

    Returns:
        list[tuple[str, dict[str, JsonValue], str]]: Per unknown key its JSON pointer,
            the object holding it and the key.

    Raises:
        SchemaError: If a location does not end at a key of an object in the body, or
            the keys sit under a non-discriminated union, a segment may be a key or a
            tag, or two locations give the same pointer.
    """
    found: list[tuple[str, dict[str, JsonValue], str]] = []
    tags: dict[str, set[_Token]] = {}
    for detail in errors:
        loc = detail["loc"]
        node: JsonValue = body
        path: list[_Token] = []
        *parents, key = loc
        for segment in parents:
            if isinstance(node, dict) and isinstance(segment, str) and segment in node:
                if segment in {value for value in node.values() if isinstance(value, str)}:
                    problem = (
                        f"{context}: cannot locate unknown key at {location(loc)}: "
                        f"{shorten(segment)} is a key here and may also be the tag of a union "
                        "member"
                    )
                    raise SchemaError(problem, _UPDATE)
                node = node[segment]
            elif isinstance(node, list) and isinstance(segment, int) and segment < len(node):
                node = node[segment]
            else:
                tags.setdefault(_pointer(path), set()).add(segment)
                continue
            path.append(segment)
        if not (isinstance(node, dict) and isinstance(key, str) and key in node):
            problem = f"{context}: cannot locate unknown key at {location(loc)}"
            raise SchemaError(problem, _UPDATE)
        found.append((_pointer([*path, key]), node, key))
    ambiguous = sorted(pointer for pointer, seen in tags.items() if len(seen) > 1)
    if ambiguous:
        problem = (
            f"{context}: unknown keys under a non-discriminated union at {ambiguous} "
            "cannot be attributed to one member"
        )
        raise SchemaError(problem, _UPDATE)
    pointers = [pointer for pointer, _, _ in found]
    twice = sorted({pointer for pointer in pointers if pointers.count(pointer) > 1})
    if twice:
        problem = f"{context}: cannot locate unknown keys; {twice} found more than once"
        raise SchemaError(problem, _UPDATE)
    return found


def _require_round_trip(
    document: Document,
    extensions: Mapping[str, JsonValue],
    body: dict[str, JsonValue],
    context: str,
) -> None:
    written = dump_body(document)
    _merge_extensions(written, extensions)
    try:
        rewritten = canonical_json(written)
    except SchemaError as error:  # e.g. an integer beyond 2^53 - 1 that another writer stored
        problem = f"{context}: the document cannot be written back: {error.problem}"
        raise SchemaError(problem, _WRITER) from error
    if rewritten != canonical_json(body):
        problem = (
            f"{context}: the stored body does not round-trip. Possible causes: a default "
            "written out, a value its writer did not write in this code's canonical form "
            "(another or a non-canonical writer), or an unknown key this code cannot put "
            "back (inside a default-valued array)"
        )
        raise SchemaError(problem, _WRITER)


def _pointer(path: Sequence[_Token]) -> str:
    return "".join("/" + str(token).replace("~", "~0").replace("/", "~1") for token in path)


# ---------------------------------------------------------------- writing


def _require_unmigrated(
    model: type[Document], written: SchemaVer, registry: Registry | None
) -> None:
    """Refuse an older version label under which a reader would migrate the body.

    The document is at the code version, so the label is right only if no migration lies
    between the two: otherwise the next read would run the steps on a body that has them.

    Args:
        model (type[Document]): The type of the document.
        written (SchemaVer): The label, of the same MODEL and older than SCHEMA_VERSION.
        registry (Registry | None): Registry holding the type and its chain.

    Raises:
        SchemaError: If no registry is given, it does not hold the type, or a step between
            the two versions is registered or missing.
    """
    code = model.SCHEMA_VERSION
    context = f"{model.DOC_TYPE} at code version {code} cannot be written as {written}"
    if registry is None:
        problem = f"{context} without the registry that holds its migrations"
        raise SchemaError(problem, "pass the registry the document was read with, or no version")
    _require_registered(model, registry)
    if _migration_path(registry.migration_chain(model.DOC_TYPE), written, code, context):
        problem = f"{context}: the next read would migrate the body a second time"
        raise SchemaError(problem, "write a migrated document without a version")


def _tokens(pointer: str) -> tuple[str, ...]:
    if not pointer.startswith("/") or _BAD_ESCAPE.search(pointer):
        problem = f"extension key {shorten(pointer)} is not an RFC 6901 JSON pointer into the body"
        raise SchemaError(problem, _EXTENSIONS)
    return tuple(token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/"))


def _merge_extensions(body: dict[str, JsonValue], extensions: Mapping[str, JsonValue]) -> None:
    parsed = sorted((_tokens(pointer), pointer) for pointer in extensions)
    for (outer, outer_pointer), (inner, inner_pointer) in itertools.pairwise(parsed):
        if inner[: len(outer)] == outer:
            problem = (
                f"extension {shorten(inner_pointer)} lies inside extension {shorten(outer_pointer)}"
            )
            raise SchemaError(problem, _EXTENSIONS)
    for tokens, pointer in parsed:
        _place(body, tokens, extensions[pointer], pointer)


def _place(
    body: dict[str, JsonValue], tokens: tuple[str, ...], value: JsonValue, pointer: str
) -> None:
    node: JsonValue = body
    for token in tokens[:-1]:
        if isinstance(node, dict):
            # A missing object held only defaults, so dump_body left it out.
            node = node.setdefault(token, {})
        elif isinstance(node, list) and _ARRAY_INDEX.fullmatch(token) and int(token) < len(node):
            node = node[int(token)]
        else:
            problem = (
                f"extension {shorten(pointer)}: no object or array element at {shorten(token)}"
            )
            raise SchemaError(problem, _EXTENSIONS)
    if not isinstance(node, dict):
        problem = f"extension {shorten(pointer)} must name a key of an object"
        raise SchemaError(problem, _EXTENSIONS)
    if tokens[-1] in node:
        problem = f"extension {shorten(pointer)} names a key the document already writes"
        raise SchemaError(problem, _EXTENSIONS)
    node[tokens[-1]] = value
