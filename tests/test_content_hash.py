"""Content hash of stored documents: preimage, anchor and stability."""

import hashlib
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pytest

from spectrafit.project.hashing import content_hash, content_hash_of_body
from spectrafit.project.tiers import RawSignal, SourceFile
from spectrafit.schema import Document, SchemaVer, canonical_json, dump_body

pytestmark = []

if TYPE_CHECKING:
    from pydantic import JsonValue

SOURCE = SourceFile(path="raw/fe_kedge.dat", sha256="sha256:" + "11" * 32)


def _signal(values: list[float] | None = None) -> RawSignal:
    return RawSignal(
        axis=[7000.0, 7001.0, 7002.5],
        values=[0.1, 0.25, 0.5] if values is None else values,
        axis_unit="eV",
        value_unit="a.u.",
        source=SOURCE,
    )


# Computed once from a preimage written out by hand, not by this package, and frozen:
# a change means every stored id changes.
RAW_SIGNAL_DIGEST = "sha256:d9c956f28990dec9367e91fc79b998a5ceddd2826e7d9694888fb22f78b314ac"


def test_anchor_digest_of_a_fixed_raw_signal() -> None:
    assert content_hash(_signal()) == RAW_SIGNAL_DIGEST


def test_preimage_is_domain_doc_type_model_and_canonical_body() -> None:
    body: dict[str, JsonValue] = {"a": 1, "b": [1.5, 2]}
    preimage = b"spectrafit/content/v1\nthing\n3\n" + canonical_json(body)
    expected = "sha256:" + hashlib.sha256(preimage).hexdigest()
    assert content_hash_of_body("thing", 3, body) == expected


def test_doc_type_and_model_are_part_of_the_hash() -> None:
    body: dict[str, JsonValue] = {"a": 1}
    base = content_hash_of_body("thing", 1, body)
    assert content_hash_of_body("other", 1, body) != base
    assert content_hash_of_body("thing", 2, body) != base


def test_content_hash_delegates_with_model_of_the_type() -> None:
    signal = _signal()
    expected = content_hash_of_body("raw_signal", 1, dump_body(signal))
    assert content_hash(signal) == expected


def test_one_last_bit_changes_the_hash() -> None:
    bumped = float(np.nextafter(0.5, 1.0))
    assert content_hash(_signal([0.1, 0.25, bumped])) != content_hash(_signal())


class _A(Document):
    """A thing at code version 1-0-0."""

    DOC_TYPE: ClassVar[str] = "thing"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-0")

    x: float


class _A2(Document):
    """The thing at 1-1-0, which only added an optional field."""

    DOC_TYPE: ClassVar[str] = "thing"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-1-0")

    x: float
    label: str | None = None


def test_hash_stable_across_addition() -> None:
    assert content_hash(_A(x=2.5)) == content_hash(_A2(x=2.5))


def test_hash_changes_when_the_addition_is_used() -> None:
    assert content_hash(_A2(x=2.5, label="n")) != content_hash(_A(x=2.5))


def test_hash_changes_across_model() -> None:
    class _B(Document):
        """The thing at MODEL 2."""

        DOC_TYPE: ClassVar[str] = "thing"
        SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("2-0-0")

        x: float

    assert content_hash(_B(x=2.5)) != content_hash(_A(x=2.5))


def test_rejects_a_negative_model() -> None:
    with pytest.raises(ValueError, match="model"):
        content_hash_of_body("thing", -1, {})


def test_model_zero_is_hashed_not_refused() -> None:
    # the guard refuses only negative models; 0 is the boundary and is accepted.
    body: dict[str, JsonValue] = {"a": 1}
    preimage = b"spectrafit/content/v1\nthing\n0\n" + canonical_json(body)
    assert (
        content_hash_of_body("thing", 0, body) == "sha256:" + hashlib.sha256(preimage).hexdigest()
    )


def test_negative_model_message_names_the_value() -> None:
    with pytest.raises(ValueError, match="model must not be negative") as caught:
        content_hash_of_body("thing", -1, {})
    assert str(caught.value) == "model must not be negative, got -1"
