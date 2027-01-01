"""The three identities of a run: RunId, SpecKey and ResultDigest.

`RunId` names one execution and is new every time. `SpecKey` names what was asked for: the
fully elaborated recipe and `NUMERICS_EPOCH`, never the package version, the platform or
the executor. `ResultDigest` names the answer: the document type and its canonical body,
without MODEL. The rule that goes
with it: a change of meaning must also change the body (a new field name, a new value),
never MODEL alone, so two bodies with the same digest mean the same answer.

Every value of the body counts, words too: a fit that calls a parameter ``tied`` has another
digest than one that calls it ``fixed``, as results of an older schema version do.
"""

import hashlib
import secrets
import time
from collections.abc import Mapping
from typing import Annotated, Final

from pydantic import JsonValue, StringConstraints

from spectrafit.project.hashing import NUMERICS_EPOCH
from spectrafit.schema import Document, canonical_json, dump_body

_CROCKFORD: Final[str] = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_SPEC_DOMAIN: Final[bytes] = b"spectrafit/spec/v1\n"
_RESULT_DOMAIN: Final[bytes] = b"spectrafit/result/v1\n"
_TIME_BITS: Final[int] = 48
_RANDOM_BITS: Final[int] = 80

type RunId = Annotated[str, StringConstraints(pattern=r"^[0-9A-HJKMNP-TV-Z]{26}$")]
"""A ULID: 48 bits of milliseconds since the epoch and 80 random bits, Crockford base32."""

type Digest = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
"""``sha256:`` followed by 64 lowercase hex digits."""


def new_run_id(now_ms: int | None = None) -> RunId:
    """Make a new run id.

    Args:
        now_ms (int | None): Milliseconds since the Unix epoch; None reads the clock.

    Returns:
        RunId: 26 Crockford base32 characters; ids made later sort later.

    Raises:
        ValueError: If ``now_ms`` is negative or does not fit in 48 bits.
    """
    millis = time.time_ns() // 1_000_000 if now_ms is None else now_ms
    if not 0 <= millis < 1 << _TIME_BITS:
        message = f"now_ms must fit in {_TIME_BITS} bits, got {millis}"
        raise ValueError(message)
    number = millis << _RANDOM_BITS | secrets.randbits(_RANDOM_BITS)
    characters = [_CROCKFORD[number >> shift & 31] for shift in range(125, -1, -5)]
    return "".join(characters)


def spec_key(spec: JsonValue) -> Digest:
    """Hash a fully elaborated spec with the numerics epoch.

    The preimage is ``spectrafit/spec/v1``, `NUMERICS_EPOCH` in decimal ASCII and the RFC
    8785 canonical JSON of the spec, joined by newlines. No package version enters it.

    Args:
        spec (JsonValue): The spec, every default written out.

    Returns:
        Digest: The SpecKey.
    """
    preimage = _SPEC_DOMAIN + str(NUMERICS_EPOCH).encode() + b"\n" + canonical_json(spec)
    return "sha256:" + hashlib.sha256(preimage).hexdigest()


def result_digest(doc: Document) -> Digest:
    """Hash a document as an answer: its type and canonical body, without MODEL.

    Args:
        doc (Document): The document.

    Returns:
        Digest: The ResultDigest; unlike the content id it does not change with MODEL.
    """
    return result_digest_of_body(type(doc).DOC_TYPE, dump_body(doc))


def result_digest_of_body(doc_type: str, body: Mapping[str, JsonValue]) -> Digest:
    """Hash a document body as an answer, for a stored body without building its model.

    Args:
        doc_type (str): Document type name.
        body (Mapping[str, JsonValue]): The body as JSON values, defaults left out.

    Returns:
        Digest: The ResultDigest.
    """
    preimage = _RESULT_DOMAIN + doc_type.encode("utf-8") + b"\n" + canonical_json(dict(body))
    return "sha256:" + hashlib.sha256(preimage).hexdigest()
