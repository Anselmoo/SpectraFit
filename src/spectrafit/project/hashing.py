"""Content hash of a stored document and digest of a step.

The two are separate identities: a content id hashes a stored body without its defaults
under its document type and MODEL; an operation digest hashes a step's parameters with
every default under its kind and `NUMERICS_EPOCH`.
"""

import hashlib
import re
from collections.abc import Iterable, Mapping
from typing import Annotated, Final

from pydantic import JsonValue, StringConstraints

from spectrafit.schema import Document, StoredName, canonical_json, dump_body
from spectrafit.steps import Step

type ContentHash = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
"""``sha256:`` plus 64 lowercase hex digits."""

LABEL: Final = re.compile(r"[^:]{1,128}")
"""What a label is: 1 to 128 characters without a colon; `fullmatch` it. Never a hash."""

type SourceRef = Annotated[
    str, StringConstraints(pattern=rf"^(sha256:[0-9a-f]{{64}}|{LABEL.pattern})$")
]
"""A stored signal named by its content id or by its label; the runner resolves a label.

A label is 1 to 128 characters without a colon, so a mistyped hash is never read as one."""

_DOMAIN: Final = b"spectrafit/content/v1\n"
_PLAN_DOMAIN: Final = b"spectrafit/plan/v1\n"

NUMERICS_EPOCH: Final[int] = 6
"""Epoch of SpectraFit's numerics; part of every operation digest.

Bump it when a result changes beyond its tolerance class: a smoother, a deglitch, an
interpolation or a NumPy or Rust move that changes the numbers. Every step digest changes
with it by design.
"""


def content_hash_of_body(doc_type: str, model: int, body: Mapping[str, JsonValue]) -> str:
    """Hash a document body, for verifying stored bodies without building the model.

    The preimage is the domain tag, the document type, the MODEL and the RFC 8785 body,
    each followed by a newline except the body. REVISION and ADDITION are not part of it,
    so an optional field added later leaves every existing hash unchanged.

    Args:
        doc_type (str): Document type name.
        model (int): MODEL number of the schema the body is written under.
        body (Mapping[str, JsonValue]): The body as JSON values, defaults left out.

    Returns:
        str: ``sha256:`` plus the hex digest.

    Raises:
        ValueError: If ``model`` is negative (a programming error).
        SchemaError: If the body holds a non-finite float or an integer outside plus or
            minus (2^53 - 1).
    """  # noqa: DOC502  # SchemaError is raised by canonical_json
    if model < 0:
        message = f"model must not be negative, got {model}"
        raise ValueError(message)
    preimage = (
        _DOMAIN
        + doc_type.encode("utf-8")
        + b"\n"
        + str(model).encode("utf-8")
        + b"\n"
        + canonical_json(dict(body))
    )
    return "sha256:" + hashlib.sha256(preimage).hexdigest()


def content_hash(doc: Document) -> str:
    """Hash a document as it would be stored.

    Args:
        doc (Document): The document; its type supplies DOC_TYPE and MODEL.

    Returns:
        str: ``sha256:`` plus the hex digest, see `content_hash_of_body`.

    Raises:
        SchemaError: If the body holds a non-finite float or an integer outside plus or
            minus (2^53 - 1).
    """  # noqa: DOC502  # raised by canonical_json
    model = type(doc)
    return content_hash_of_body(model.DOC_TYPE, model.SCHEMA_VERSION.model, dump_body(doc))


def known_under[D: Document](doc: D, stored_id: str) -> D:
    """Give a document read from a store the id it is stored under.

    The id is not checked here, where no store is at hand. Each caller has checked it:
    `ObjectStore.fetch` against the stored bytes, a replay against the store or against the
    names its plan records.

    Args:
        doc (D): The document at this code's schema.
        stored_id (str): The id its stored bytes hash to, or the id a lineage names it by.

    Returns:
        D: ``doc`` itself if it hashes to that id, else a copy `stored_id` knows by it.
    """
    view_id = content_hash(doc)
    if view_id == stored_id:
        return doc
    return doc.with_stored_name(StoredName(stored_id=stored_id, view_id=view_id))


def stored_id(doc: Document) -> str:
    """Name a document as the project does: by the id it is stored under.

    A migration step that changes the body leaves the stored id in place, so parents, steps and
    ledger lines still find the document. Use `content_hash` for the id of the body in hand.

    Args:
        doc (Document): The document, as a store read or a step gave it.

    Returns:
        str: The stored id `known_under` gave it, as long as the body is the one read; the
            content hash for every other document, an edited copy included.
    """
    view_id = content_hash(doc)
    name = doc.stored_name
    return name.stored_id if name is not None and name.view_id == view_id else view_id


def is_known_by(doc: Document, content_id: str) -> bool:
    """Tell whether an id names a document: the id of its body, or the one it is stored under.

    Args:
        doc (Document): The document.
        content_id (str): The id a step or a lineage uses.

    Returns:
        bool: True for the content hash and for `stored_id`, which differ after a migration.
    """
    return content_id in {content_hash(doc), stored_id(doc)}


def names_of(documents: Iterable[Document]) -> tuple[StoredName, ...]:
    """List the ids a lineage names its documents by, where a migration changed any of them.

    Args:
        documents (Iterable[Document]): The documents, as a store read gave them.

    Returns:
        tuple[StoredName, ...]: One entry per document, in order; empty when every document
            hashes to its stored id, so nothing has to be recorded.
    """
    names = tuple(
        StoredName(stored_id=stored_id(doc), view_id=content_hash(doc)) for doc in documents
    )
    return names if any(name.stored_id != name.view_id for name in names) else ()


def plan_preimage(step: Step) -> bytes:
    """Build the bytes the operation digest of a step is taken over.

    The preimage is ``spectrafit/plan/v1``, a newline, the step kind in UTF-8, a newline,
    `NUMERICS_EPOCH` as a decimal integer in ASCII, a newline, and the RFC 8785 canonical
    JSON of the step's parameters as JSON values (`canonical_json`). The JSON holds
    every field by its name with its default and None values included, the ``step``
    discriminator too; no newline follows it. No package or core version enters it. A step read
    from a record keeps the parameters of the record (`Step.recorded_parameters`), so an
    optional field the step gained since leaves its digest as it was.

    Args:
        step (Step): The step.

    Returns:
        bytes: The preimage.

    Raises:
        SchemaError: A parameter holds an integer outside plus or minus (2^53 - 1), which
            RFC 8785 cannot write.
    """  # noqa: DOC502  # SchemaError is raised by canonical_json
    return _preimage_of(step.kind, NUMERICS_EPOCH, canonical_json(step.recorded_parameters()))


def _preimage_of(kind: str, epoch: int, parameters: bytes) -> bytes:
    """Join the domain, a kind, a numerics epoch and canonical parameters into a preimage.

    Args:
        kind (str): The step kind.
        epoch (int): The numerics epoch, `NUMERICS_EPOCH` for a step of this release.
        parameters (bytes): The RFC 8785 canonical JSON of the step's parameters.

    Returns:
        bytes: The preimage `plan_preimage` describes.
    """
    return _PLAN_DOMAIN + kind.encode() + b"\n" + str(epoch).encode() + b"\n" + parameters


def known_epochs() -> tuple[int, ...]:
    """List every numerics epoch a release has used, oldest first.

    The epoch is a counter that started at 1 and grows by one per bump, so the epochs up
    to `NUMERICS_EPOCH` are exactly the ones an earlier release can have written a line under.

    Returns:
        tuple[int, ...]: 1 to `NUMERICS_EPOCH`.

    Examples:
        >>> known_epochs()[0], known_epochs()[-1] == NUMERICS_EPOCH
        (1, True)
    """
    return tuple(range(1, NUMERICS_EPOCH + 1))


def plan_hash(step: Step) -> str:
    """Return the operation digest of a step, the value `OperationRef.digest` stores.

    Args:
        step (Step): The step.

    Returns:
        str: ``sha256:`` plus the lowercase hex SHA-256 of `plan_preimage`.

    Raises:
        SchemaError: A parameter holds an integer outside plus or minus (2^53 - 1).
    """  # noqa: DOC502  # raised by canonical_json through plan_preimage
    return "sha256:" + hashlib.sha256(plan_preimage(step)).hexdigest()


def recorded_plan_hash(kind: str, parameters_json: str, epoch: int | None = None) -> str:
    """Return the operation digest of a recorded line from its kind and parameters as written.

    An operation-log line keeps its parameters as the tail of the preimage, so its digest is
    taken without reading the step back: a line whose kind no installed step has can still
    be checked. Under the numerics epoch of the line's release it equals the ``plan_hash``
    the line records unless the kind, the parameters or the hash was altered.

    Args:
        kind (str): The line's kind.
        parameters_json (str): The line's parameters, as written.
        epoch (int | None): The numerics epoch to hash under; None for `NUMERICS_EPOCH`.

    Returns:
        str: ``sha256:`` plus the lowercase hex SHA-256 of the preimage.

    Examples:
        >>> from spectrafit.report.synthetic_steps import Verify
        >>> step = Verify()
        >>> recorded = canonical_json(step.model_dump(mode="json")).decode()
        >>> recorded_plan_hash(step.kind, recorded) == plan_hash(step)
        True
    """
    used = NUMERICS_EPOCH if epoch is None else epoch
    preimage = _preimage_of(kind, used, parameters_json.encode())
    return "sha256:" + hashlib.sha256(preimage).hexdigest()
