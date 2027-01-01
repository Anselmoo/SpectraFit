"""Document envelope, registry, strict input and tolerant stored reads.

Every model here is a throwaway type of this module, registered in its own `Registry()`;
the real document types and their golden fixtures belong to `spectrafit.project`.
"""

import itertools
from collections.abc import Callable
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal

import pydantic
import pytest
import typing_extensions
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError
from pydantic_core import ErrorDetails

from spectrafit.schema import (
    ChangeKind,
    Document,
    Migration,
    MigrationChain,
    MigrationStep,
    Registry,
    SchemaError,
    SchemaVer,
    Stored,
    canonical_json,
    dump_body,
    dump_envelope,
    load_input,
    parse_json,
    read_stored,
)
from spectrafit.schema.io import _locate_unknown_keys

GOLDEN = Path(__file__).parent / "golden" / "schema"
CONTENT_ID = "sha256:" + "ab" * 32
U = ". Next step: update SpectraFit to read it."


# ---------------------------------------------------------------- throwaway types


class Peak(Document):
    """A peak at code version 1-0-0."""

    DOC_TYPE: ClassVar[str] = "peak"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-0")

    center: float
    width: float = 1.0


class PeakV1_2(Document):  # noqa: N801  # the version is part of the name
    """The same peak at code version 1-2-0, which only added `label`."""

    DOC_TYPE: ClassVar[str] = "peak"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-2-0")

    center: float
    width: float = 1.0
    label: str = ""


class PeakV1_4(Document):  # noqa: N801
    """The peak at code version 1-4-0."""

    DOC_TYPE: ClassVar[str] = "peak"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-4-0")

    center: float


class PeakV2(Document):
    """The peak at code version 2-0-0; MODEL 1 spelled the field `centre`."""

    DOC_TYPE: ClassVar[str] = "peak"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("2-0-0")

    center: float


class PeakV3(Document):
    """The peak at code version 3-0-0."""

    DOC_TYPE: ClassVar[str] = "peak"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("3-0-0")

    center: float


class _Part(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Row(_Part):
    """One table row."""

    x: float
    label: str = ""


class Options(_Part):
    """Options whose default value is excluded from the stored body."""

    scale: float = 1.0


class Gauss(_Part):
    """Discriminated union member; a tag must not have a default, or dump_body drops it."""

    kind: Literal["gauss"]
    width: float


class Lorentz(_Part):
    """Discriminated union member."""

    kind: Literal["lorentz"]
    width: float


class Narrow(_Part):
    """Member of a plain (non-discriminated) union."""

    w: float


class Wide(_Part):
    """Member of a plain union; a superset of `Narrow`."""

    w: float
    z: float


class Clash(_Part):
    """A union member with a field named like its own tag."""

    kind: Literal["clash"]
    clash: Row


class Other(_Part):
    """The second member of the clashing union."""

    kind: Literal["other"]


class Clashing(Document):
    """A discriminated union whose tag is also a key of the member."""

    DOC_TYPE: ClassVar[str] = "clashing"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-0")

    item: Annotated[Clash | Other, Field(discriminator="kind")]


class Point(_Part):
    """A nested point."""

    q: float


class Labelled(Document):
    """A string field whose value can equal another key."""

    DOC_TYPE: ClassVar[str] = "labelled"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-0")

    label: str
    center: Point


class Table(Document):
    """A table with nested models, a discriminated union and a plain union."""

    DOC_TYPE: ClassVar[str] = "table"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-0")

    rows: tuple[Row, ...]
    by_name: dict[str, Row] = Field(default_factory=dict)
    options: Options = Options()
    shape: Annotated[Gauss | Lorentz, Field(discriminator="kind")] | None = None
    either: Narrow | Wide | None = None


class Holder(Document):
    """A document whose default is a non-empty tuple of rows."""

    DOC_TYPE: ClassVar[str] = "holder"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-0")

    rows: tuple[Row, ...] = (Row(x=1.0),)


class Counter(Document):
    """A document with an integer field."""

    DOC_TYPE: ClassVar[str] = "counter"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-0")

    count: int


class Base(Document):
    """An intermediate base without DOC_TYPE or SCHEMA_VERSION."""


def _registry(*models: type[Document]) -> Registry:
    registry = Registry()
    for model in models:
        registry.register(model)
    return registry


def _step(source: str, target: str, migrate: Migration) -> MigrationStep:
    return MigrationStep(
        source=SchemaVer.parse(source), target=SchemaVer.parse(target), migrate=migrate
    )


def _migrating(
    model: type[Document], *steps: MigrationStep, start: SchemaVer | None = None
) -> Registry:
    first = min(step.source for step in steps) if start is None else start
    registry = Registry()
    registry.register(model, chain=MigrationChain(start=first, steps=steps))
    return registry


def _raw(doc_type: str, version: str, body: JsonValue) -> bytes:
    return canonical_json({"doc_type": doc_type, "schema_version": version, "body": body})


def _round_trip[D: Document](stored: Stored[D]) -> bytes:
    registry = _registry(type(stored.document))
    return dump_envelope(stored.document, stored.extensions, stored.stored_version, registry)


# ---------------------------------------------------------------- golden fixtures


def _golden_files() -> list[Path]:
    return sorted(GOLDEN.glob("*.json"))


def test_golden_fixtures_exist() -> None:
    assert [path.stem for path in _golden_files()] == ["peak", "table"]


@pytest.mark.parametrize("path", _golden_files(), ids=lambda path: path.stem)
def test_golden_round_trip(path: Path) -> None:
    raw = path.read_bytes()
    assert not raw.endswith(b"\n")
    registry = _registry(Peak, Table)
    envelope = parse_json(raw)
    assert isinstance(envelope, dict)
    doc_type = envelope["doc_type"]
    assert isinstance(doc_type, str)
    stored = read_stored(registry.model_for(doc_type), raw, registry, CONTENT_ID)
    assert stored.extensions == {}
    assert dump_envelope(stored.document, stored.extensions) == raw


# ---------------------------------------------------------------- tolerant stored reads


def test_nested_unknown_key() -> None:
    raw = _raw("table", "1-0-1", {"rows": [{"x": 1.0, "note": "n"}]})
    stored = read_stored(Table, raw, _registry(Table), CONTENT_ID)
    assert stored.extensions == {"/rows/0/note": "n"}
    assert stored.document.rows == (Row(x=1.0),)
    assert _round_trip(stored) == raw


def test_nested_unknown_key_pointer_is_escaped() -> None:
    raw = _raw("table", "1-0-1", {"rows": [{"x": 2.5}, {"x": 1.0, "a/b~c": [1, 2]}]})
    stored = read_stored(Table, raw, _registry(Table), CONTENT_ID)
    assert stored.extensions == {"/rows/1/a~1b~0c": [1, 2]}
    assert _round_trip(stored) == raw


def test_newer_addition_keeps_unknown_field() -> None:
    raw = _raw("peak", "1-0-3", {"center": 1.0, "note": "x"})
    stored = read_stored(Peak, raw, _registry(Peak), CONTENT_ID)
    # Keys are RFC 6901 pointers, so a top-level key is "/note".
    assert stored.extensions == {"/note": "x"}
    assert stored.stored_version == SchemaVer.parse("1-0-3")
    assert stored.content_id == CONTENT_ID
    assert _round_trip(stored) == raw


def test_newer_revision_is_refused_not_read_without_its_new_field() -> None:
    # a 1-0-0 reader that dropped `masked` would read the masked points as valid
    raw = _raw("peak", "1-1-0", {"center": 1.0, "masked": [0]})
    with pytest.raises(SchemaError, match="the stored REVISION is newer") as caught:
        read_stored(Peak, raw, _registry(Peak), CONTENT_ID)
    message = str(caught.value)
    assert "peak stored at 1-1-0, read by code at 1-0-0" in message
    assert "open it with the SpectraFit version that wrote it" in message
    assert "replay it from its inputs" in message


def test_newer_revision_is_refused_even_without_unknown_keys() -> None:
    # a tightened bound is also a REVISION; the reader cannot tell it from a reinterpretation
    raw = _raw("peak", "1-1-0", {"center": 1.0})
    with pytest.raises(SchemaError, match="the stored REVISION is newer"):
        read_stored(Peak, raw, _registry(Peak), CONTENT_ID)


def test_newer_revision_is_refused_above_a_nonzero_code_revision() -> None:
    raw = _raw("peak", "1-3-0", {"center": 1.0, "label": "x"})
    with pytest.raises(SchemaError, match="the stored REVISION is newer"):
        read_stored(PeakV1_2, raw, _registry(PeakV1_2), CONTENT_ID)


def test_newer_addition_of_the_same_revision_is_still_read_tolerantly() -> None:
    raw = _raw("peak", "1-2-1", {"center": 1.0, "label": "x", "note": "kept"})
    stored = read_stored(PeakV1_2, raw, _registry(PeakV1_2), CONTENT_ID)
    assert stored.extensions == {"/note": "kept"}
    assert _round_trip(stored) == raw


def test_older_revision_is_read_by_newer_code() -> None:
    raw = _raw("peak", "1-0-4", {"center": 1.0})
    stored = read_stored(PeakV1_2, raw, _registry(PeakV1_2), CONTENT_ID)
    assert stored.extensions == {}
    assert stored.stored_version == SchemaVer.parse("1-0-4")


def test_unknown_keys_in_dict_values_and_discriminated_union() -> None:
    body: JsonValue = {
        "rows": [],
        "by_name": {"k": {"x": 3.0, "extra": True}},
        "shape": {"kind": "lorentz", "width": 0.5, "eta": 0.3},
    }
    raw = _raw("table", "1-0-2", body)
    stored = read_stored(Table, raw, _registry(Table), CONTENT_ID)
    assert stored.extensions == {"/by_name/k/extra": True, "/shape/eta": 0.3}
    assert stored.document.shape == Lorentz(kind="lorentz", width=0.5)
    assert _round_trip(stored) == raw


def test_unknown_key_inside_a_default_object_is_written_back() -> None:
    # Without the unknown key `options` equals its default, so dump_body omits it; the
    # write-back recreates the object that holds the extension.
    raw = _raw("table", "1-0-1", {"rows": [], "options": {"mode": "fast"}})
    stored = read_stored(Table, raw, _registry(Table), CONTENT_ID)
    assert stored.extensions == {"/options/mode": "fast"}
    assert stored.document.options == Options()
    assert _round_trip(stored) == raw


def test_unknown_key_inside_a_default_array_is_refused() -> None:
    raw = _raw("holder", "1-0-1", {"rows": [{"x": 1.0, "note": "n"}]})
    with pytest.raises(SchemaError, match="does not round-trip"):
        read_stored(Holder, raw, _registry(Holder), CONTENT_ID)


def test_unknown_key_under_plain_union_with_other_errors_is_refused() -> None:
    raw = _raw("table", "1-0-1", {"rows": [], "either": {"w": 1.0, "q": 3.0}})
    with pytest.raises(SchemaError) as caught:
        read_stored(Table, raw, _registry(Table), CONTENT_ID)
    assert str(caught.value) == (
        "table stored at 1-0-1, read by code at 1-0-0: either.Narrow.q: Extra inputs are not "
        "permitted; either.Wide.z: Field required; either.Wide.q: Extra inputs are not "
        "permitted. Next step: check the document against the schema of its doc_type."
    )


def test_unknown_key_under_plain_union_with_only_extra_errors_is_refused() -> None:
    # Narrow reports z and q as unknown, Wide reports q: stripping both would read the
    # document as Narrow and move a known field of Wide into extensions.
    raw = _raw("table", "1-0-1", {"rows": [], "either": {"w": 1.0, "z": 2.0, "q": 3.0}})
    with pytest.raises(SchemaError, match="union"):
        read_stored(Table, raw, _registry(Table), CONTENT_ID)


def test_a_known_field_with_a_wrong_value_is_never_an_unknown_key_of_the_other_member() -> None:
    # Only Narrow calls z unknown; taking it out would hide that Wide knows it and refuses it.
    raw = _raw("table", "1-0-1", {"rows": [], "either": {"w": 1.0, "z": "wide"}})
    with pytest.raises(SchemaError, match=r"either\.Wide\.z"):
        read_stored(Table, raw, _registry(Table), CONTENT_ID)


def test_plain_union_without_unknown_keys_reads() -> None:
    raw = _raw("table", "1-0-0", {"either": {"w": 1.0, "z": 2.0}, "rows": []})
    stored = read_stored(Table, raw, _registry(Table), CONTENT_ID)
    assert stored.document.either == Wide(w=1.0, z=2.0)
    assert _round_trip(stored) == raw


@pytest.mark.parametrize(
    "item",
    [
        # Only the outer q is unknown: its location ("item", "clash", "q") reads like the
        # path /item/clash/q, but "clash" is the union tag.
        pytest.param({"kind": "clash", "clash": {"x": 1.0}, "q": 1}, id="outer-only"),
        # Both q are given: inner and outer q would both resolve to /item/clash/q and the
        # outer q would be popped from the inner object.
        pytest.param({"kind": "clash", "clash": {"x": 1.0, "q": 1}, "q": 2}, id="both"),
    ],
)
def test_union_tag_equal_to_a_key_is_refused_never_misattributed(item: JsonValue) -> None:
    raw = _raw("clashing", "1-0-1", {"item": item})
    with pytest.raises(SchemaError, match="cannot locate"):
        read_stored(Clashing, raw, _registry(Clashing), CONTENT_ID)


def test_key_equal_to_a_sibling_string_is_refused_without_a_union() -> None:
    # Accepted limit: "center" is a key and also the string value of "label", so the walk
    # cannot rule out a union tag and refuses, although Labelled has no union.
    body: JsonValue = {"label": "center", "center": {"q": 1.0, "zz": 5}}
    with pytest.raises(SchemaError, match="cannot locate"):
        read_stored(Labelled, _raw("labelled", "1-0-1", body), _registry(Labelled), CONTENT_ID)


def _extra(*loc: str | int) -> ErrorDetails:
    return {"type": "extra_forbidden", "loc": loc, "msg": "Extra inputs not permitted", "input": 1}


@pytest.mark.parametrize(
    "errors",
    [
        pytest.param([_extra("rows", 0, "note"), _extra("rows", 0, "note")], id="same-pointer"),
        pytest.param([_extra("rows", 5, "note")], id="index-out-of-range"),
        pytest.param([_extra("missing", "q")], id="missing-key"),
        pytest.param([_extra("rows", 0, "x", "q")], id="through-a-number"),
    ],
)
def test_unknown_key_walk_raises_schema_error_only(errors: list[ErrorDetails]) -> None:
    body: dict[str, JsonValue] = {"rows": [{"x": 1.0, "note": "n"}]}
    with pytest.raises(SchemaError, match="cannot locate"):
        _locate_unknown_keys(body, errors, "table")


def test_newer_version_with_invalid_known_field_is_refused() -> None:
    raw = _raw("peak", "1-0-1", {"center": "1.0", "note": "x"})
    with pytest.raises(SchemaError, match="center"):
        read_stored(Peak, raw, _registry(Peak), CONTENT_ID)


# ---------------------------------------------------------------- same-MODEL strict reads


def test_same_version_unknown_key_is_refused() -> None:
    raw = _raw("peak", "1-0-0", {"center": 1.0, "note": "x"})
    with pytest.raises(SchemaError, match="note"):
        read_stored(Peak, raw, _registry(Peak), CONTENT_ID)


def test_older_same_model_unknown_key_is_refused() -> None:
    raw = _raw("peak", "1-0-0", {"center": 1.0, "note": "x"})
    with pytest.raises(SchemaError, match="note"):
        read_stored(PeakV1_2, raw, _registry(PeakV1_2), CONTENT_ID)


def test_older_same_model_reads_and_keeps_its_version() -> None:
    raw = _raw("peak", "1-0-0", {"center": 1.0, "width": 2.0})
    stored = read_stored(PeakV1_2, raw, _registry(PeakV1_2), CONTENT_ID)
    assert stored.document == PeakV1_2(center=1.0, width=2.0)
    assert stored.stored_version == SchemaVer.parse("1-0-0")
    assert _round_trip(stored) == raw


def test_whole_valued_float_stored_as_integer_reads_back() -> None:
    raw = _raw("peak", "1-0-0", {"center": 7000})
    assert raw == b'{"body":{"center":7000},"doc_type":"peak","schema_version":"1-0-0"}'
    stored = read_stored(Peak, raw, _registry(Peak), CONTENT_ID)
    assert stored.document.center == 7000.0
    assert isinstance(stored.document.center, float)
    assert _round_trip(stored) == raw


def test_body_not_in_written_form_is_refused() -> None:
    # A default written out explicitly is valid, but writing it back would drop it.
    raw = _raw("peak", "1-0-0", {"center": 1.0, "width": 1.0})
    with pytest.raises(SchemaError, match="does not round-trip"):
        read_stored(Peak, raw, _registry(Peak), CONTENT_ID)


def test_integer_beyond_the_safe_range_is_refused() -> None:
    # Never written by dump_envelope; another writer could. parse_json reads it as a float.
    raw = b'{"body":{"count":100000000000000000000},"doc_type":"counter","schema_version":"1-0-0"}'
    with pytest.raises(SchemaError, match="cannot be written back"):
        read_stored(Counter, raw, _registry(Counter), CONTENT_ID)


def test_overflowing_number_literal_is_a_schema_error() -> None:
    # read as inf, 1e999 would let the writer's ValueError escape.
    raw = b'{"body":{"center":1e999},"doc_type":"peak","schema_version":"1-0-0"}'
    with pytest.raises(SchemaError, match=r"not valid JSON.*overflows a double"):
        read_stored(Peak, raw, _registry(Peak), CONTENT_ID)


@pytest.mark.parametrize("version", [b"1-0-0", b"1-0-1"])
@pytest.mark.parametrize("body", [b'{"center":1.0,"x":"\\ud800"}', b'{"center":1.0,"\\ud800":1}'])
def test_lone_surrogate_in_a_stored_body_is_a_schema_error(version: bytes, body: bytes) -> None:
    # parse_json reads the escape \ud800 as a lone surrogate, which no canonical
    # form can hold; the writer's ValueError (or UnicodeEncodeError, for a key) escaped.
    raw = b'{"body":' + body + b',"doc_type":"peak","schema_version":"' + version + b'"}'
    assert isinstance(parse_json(raw), dict)  # the input does parse: the failure is later
    with pytest.raises(SchemaError, match=r"peak stored at 1-0-[01], read by code at 1-0-0"):
        read_stored(Peak, raw, _registry(Peak), CONTENT_ID)


def test_wrong_value_type_is_refused() -> None:
    raw = _raw("peak", "1-0-0", {"center": "1.0"})
    with pytest.raises(SchemaError, match=r"peak.*1-0-0"):
        read_stored(Peak, raw, _registry(Peak), CONTENT_ID)


# ---------------------------------------------------------------- migration window


def test_newer_model_refused() -> None:
    raw = _raw("peak", "2-0-0", {"center": 1.0})
    with pytest.raises(SchemaError, match="2-0-0") as caught:
        read_stored(PeakV1_4, raw, _registry(PeakV1_4), CONTENT_ID)
    assert "1-4-0" in str(caught.value)


def _rename_centre(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    renamed = dict(body)
    renamed["center"] = renamed.pop("centre")
    return renamed


def test_previous_model_migrated() -> None:
    raw = _raw("peak", "1-2-0", {"centre": 1.0})
    registry = _migrating(PeakV2, _step("1-2-0", "2-0-0", _rename_centre))
    stored = read_stored(PeakV2, raw, registry, CONTENT_ID)
    assert stored.document.center == 1.0
    assert stored.content_id == CONTENT_ID
    assert stored.stored_version == SchemaVer.parse("1-2-0")
    assert stored.extensions == {}


def test_previous_model_unknown_key_is_refused_after_migration() -> None:
    raw = _raw("peak", "1-3-0", {"centre": 1.0, "note": "x"})
    registry = _migrating(PeakV2, _step("1-3-0", "2-0-0", _rename_centre))
    with pytest.raises(SchemaError, match="note"):
        read_stored(PeakV2, raw, registry, CONTENT_ID)


def test_previous_model_without_migration_is_refused() -> None:
    raw = _raw("peak", "1-0-0", {"centre": 1.0})
    with pytest.raises(SchemaError, match="no migration") as caught:
        read_stored(PeakV2, raw, _registry(PeakV2), CONTENT_ID)
    assert "1-0-0" in str(caught.value)
    assert "2-0-0" in str(caught.value)


def test_migration_producing_non_json_is_refused() -> None:
    def broken(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return {**body, "center": float("nan")}

    raw = _raw("peak", "1-0-0", {"centre": 1.0})
    registry = _migrating(PeakV2, _step("1-0-0", "2-0-0", broken))
    with pytest.raises(SchemaError, match="peak"):
        read_stored(PeakV2, raw, registry, CONTENT_ID)


def test_failing_migration_is_a_schema_error() -> None:
    raw = _raw("peak", "1-0-0", {})
    registry = _migrating(PeakV2, _step("1-0-0", "2-0-0", _rename_centre))
    with pytest.raises(SchemaError, match="migration") as caught:
        read_stored(PeakV2, raw, registry, CONTENT_ID)
    assert "1-0-0" in str(caught.value)
    assert "2-0-0" in str(caught.value)
    assert isinstance(caught.value.__cause__, KeyError)


class _Trace(Document):
    """A type that records which steps ran, in order; `_trace_at` gives it a version."""

    DOC_TYPE: ClassVar[str] = "trace"

    ran: tuple[int, ...]


def _trace_at(version: SchemaVer) -> type[_Trace]:
    class Trace(_Trace):
        """The trace type at one code version."""

        SCHEMA_VERSION: ClassVar[SchemaVer] = version

    return Trace


def _mark(number: int) -> Migration:
    """A migration that appends its number to `ran`, so order and repetition are visible.

    Returns:
        Migration: The migration.
    """

    def migrate(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
        ran = body["ran"]
        assert isinstance(ran, list)
        return {**body, "ran": [*ran, number]}

    return migrate


def _history(versions: list[str]) -> tuple[MigrationStep, ...]:
    return tuple(
        _step(source, target, _mark(number))
        for number, (source, target) in enumerate(itertools.pairwise(versions))
    )


def test_migration_chain_runs_two_revision_steps_within_a_model() -> None:
    steps = _history(["1-0-0", "1-1-0", "1-2-0"])
    model = _trace_at(SchemaVer.parse("1-2-0"))
    # registered newest first: the registry sorts them
    registry = _migrating(model, *reversed(steps))
    assert registry.migration_chain("trace") == MigrationChain(start=steps[0].source, steps=steps)
    stored = read_stored(model, _raw("trace", "1-0-0", {"ran": []}), registry, CONTENT_ID)
    assert stored.document.ran == (0, 1)
    assert stored.migrated
    assert stored.content_id == CONTENT_ID
    assert stored.stored_version == SchemaVer.parse("1-0-0")
    assert stored.extensions == {}


_ACROSS = ["1-0-0", "1-0-1", "1-1-0", "2-0-0", "2-0-1"]


@pytest.mark.parametrize("start", range(len(_ACROSS)))
def test_migration_chain_crosses_a_model_boundary_from_every_version(start: int) -> None:
    model = _trace_at(SchemaVer.parse(_ACROSS[-1]))
    raw = _raw("trace", _ACROSS[start], {"ran": []})
    stored = read_stored(model, raw, _migrating(model, *_history(_ACROSS)), CONTENT_ID)
    assert stored.document.ran == tuple(range(start, len(_ACROSS) - 1))
    assert stored.migrated == (start < len(_ACROSS) - 1)


def _unreached(_body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    pytest.fail("no step may run when the path is incomplete")


@pytest.mark.parametrize(
    ("stored", "start", "steps", "missing"),
    [
        pytest.param(
            "1-0-0",
            "1-0-0",
            [("1-0-0", "1-1-0"), ("1-2-0", "1-3-0")],
            "1-1-0 on the way to 1-2-0",
            id="middle",
        ),
        pytest.param(
            "1-1-0", "1-1-0", [("1-2-0", "1-3-0")], "1-1-0 on the way to 1-2-0", id="first"
        ),
        pytest.param(
            "1-0-0",
            "1-1-0",
            [("1-2-0", "1-3-0")],
            "1-1-0 on the way to 1-2-0",
            id="first-for-a-version-before-the-start",
        ),
        pytest.param("1-1-0", "1-1-0", [], "1-1-0 on the way to 1-3-0", id="all"),
        pytest.param(
            "1-0-0", "1-0-0", [("1-0-0", "1-1-0")], "1-1-0 on the way to 1-3-0", id="last"
        ),
        pytest.param(
            "1-2-0",
            "1-0-0",
            [("1-0-0", "1-1-0")],
            "1-2-0 on the way to 1-3-0",
            id="stored-past-all",
        ),
        pytest.param(
            "1-0-1",
            "1-0-0",
            [("1-0-0", "1-1-0"), ("1-1-0", "1-2-0"), ("1-2-0", "1-3-0")],
            "1-0-1 on the way to 1-1-0",
            id="stored-inside-a-step",
        ),
    ],
)
def test_migration_chain_with_a_missing_step_is_refused_by_name(
    stored: str, start: str, steps: list[tuple[str, str]], missing: str
) -> None:
    model = _trace_at(SchemaVer.parse("1-3-0"))
    registry = _migrating(
        model,
        *(_step(*versions, _unreached) for versions in steps),
        start=SchemaVer.parse(start),
    )
    with pytest.raises(SchemaError) as caught:
        read_stored(model, _raw("trace", stored, {"ran": []}), registry, CONTENT_ID)
    assert str(caught.value) == (
        f"trace stored at {stored}, read by code at 1-3-0: no migration step leaves "
        f"{missing}. Next step: register every missing version step with the model."
    )


def test_migration_chain_without_the_model_step_is_refused_by_name() -> None:
    model = _trace_at(SchemaVer.parse("2-0-1"))
    registry = _migrating(model, _step("2-0-0", "2-0-1", _unreached))
    with pytest.raises(SchemaError, match="no migration step leaves 1-4-0 on the way to 2-0-0"):
        read_stored(model, _raw("trace", "1-4-0", {"ran": []}), registry, CONTENT_ID)


def test_migration_chain_failing_step_is_named_and_the_document_stays_readable(
    tmp_path: Path,
) -> None:
    def mutate_then_fail(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
        assert body["ran"] == [0]
        body["ran"] = "damaged"
        message = "no such unit"
        raise ValueError(message)

    def three_steps(second: Migration) -> Registry:
        return _migrating(
            model,
            _step("1-0-0", "1-1-0", _mark(0)),
            _step("1-1-0", "1-2-0", second),
            _step("1-2-0", "1-3-0", _mark(2)),
        )

    model = _trace_at(SchemaVer.parse("1-3-0"))
    raw = _raw("trace", "1-0-0", {"ran": []})
    path = tmp_path / "stored.json"
    path.write_bytes(raw)
    with pytest.raises(SchemaError) as caught:
        read_stored(model, path.read_bytes(), three_steps(mutate_then_fail), CONTENT_ID)
    assert str(caught.value) == (
        "trace stored at 1-0-0, read by code at 1-3-0: migration step from 1-1-0 to 1-2-0 failed "
        "with ValueError: no such unit. Next step: fix the registered migration; the stored "
        "document is unchanged."
    )
    assert isinstance(caught.value.__cause__, ValueError)
    assert path.read_bytes() == raw
    repaired = read_stored(model, path.read_bytes(), three_steps(_mark(1)), CONTENT_ID)
    assert repaired.document.ran == (0, 1, 2)


@pytest.mark.parametrize("version", ["1-0-0", "1-0-9", "1-1-0", "1-1-1", "1-1-2"])
def test_migration_chain_is_entered_at_its_start_by_an_older_version_of_the_model(
    version: str,
) -> None:
    """Versions before the start shipped without migrations and stay readable.

    The boundary cases are one REVISION and one ADDITION below the start, the start itself and
    the version after it, which skips the first step.
    """
    model = _trace_at(SchemaVer.parse("2-0-0"))
    registry = _migrating(
        model,
        _step("1-1-1", "1-1-2", _mark(0)),
        _step("1-1-2", "2-0-0", _mark(1)),
        start=SchemaVer.parse("1-1-1"),
    )
    stored = read_stored(model, _raw("trace", version, {"ran": []}), registry, CONTENT_ID)
    assert stored.document.ran == ((1,) if version == "1-1-2" else (0, 1))
    assert stored.migrated
    assert stored.stored_version == SchemaVer.parse(version)


def test_migration_chain_reads_no_less_alpha_data_after_the_first_step() -> None:
    """The same stored bytes read without a chain and after the type's first step."""
    raw = _raw("trace", "1-0-0", {"ran": [7]})
    model = _trace_at(SchemaVer.parse("1-1-1"))
    assert read_stored(model, raw, _registry(model), CONTENT_ID).document.ran == (7,)
    registry = _migrating(model, _step("1-1-0", "1-1-1", _mark(0)))
    assert read_stored(model, raw, registry, CONTENT_ID).document.ran == (7, 0)


def test_migration_chain_still_refuses_an_invalid_older_body_after_its_steps() -> None:
    model = _trace_at(SchemaVer.parse("1-1-1"))
    registry = _migrating(model, _step("1-1-0", "1-1-1", _mark(0)))
    raw = _raw("trace", "1-0-0", {"ran": ["seven"]})
    with pytest.raises(SchemaError, match="valid integer"):
        read_stored(model, raw, registry, CONTENT_ID)


def test_migration_chain_that_starts_at_the_code_version_changes_no_read() -> None:
    """A start without steps: older versions read as they are."""
    model = _trace_at(SchemaVer.parse("1-1-0"))
    registry = _migrating(model, start=model.SCHEMA_VERSION)
    raw = _raw("trace", "1-0-0", {"ran": [7]})
    stored = read_stored(model, raw, registry, CONTENT_ID)
    assert (stored.migrated, stored.document.ran) == (False, (7,))
    version = stored.stored_version
    assert dump_envelope(stored.document, version=version, registry=registry) == raw


@pytest.mark.parametrize("version", ["1-0-0", "1-1-0", "1-1-1"])
def test_migration_chain_refuses_an_old_label_on_a_migrated_body(version: str) -> None:
    """Under an old label the next read would run the steps a second time."""
    model = _trace_at(SchemaVer.parse("1-2-0"))
    registry = _migrating(
        model,
        _step("1-1-0", "1-1-1", _mark(0)),
        _step("1-1-1", "1-2-0", _mark(1)),
    )
    migrated = read_stored(model, _raw("trace", version, {"ran": []}), registry, CONTENT_ID)
    with pytest.raises(SchemaError) as caught:
        dump_envelope(migrated.document, version=migrated.stored_version, registry=registry)
    assert str(caught.value) == (
        f"trace at code version 1-2-0 cannot be written as {version}: the next read would migrate "
        "the body a second time. Next step: write a migrated document without a version."
    )
    again = read_stored(model, dump_envelope(migrated.document), registry, CONTENT_ID)
    assert (again.document, again.migrated) == (migrated.document, False)


def test_migration_chain_decides_on_an_old_label_only_with_the_registry() -> None:
    document = Peak(center=1.5)
    newer = PeakV1_2(center=1.5)
    old = Peak.SCHEMA_VERSION
    assert dump_envelope(document, version=old) == dump_envelope(document)
    with pytest.raises(SchemaError) as caught:
        dump_envelope(newer, version=old)
    assert str(caught.value) == (
        "peak at code version 1-2-0 cannot be written as 1-0-0 without the registry that holds "
        "its migrations. Next step: pass the registry the document was read with, or no version."
    )
    with pytest.raises(SchemaError, match="not registered"):
        dump_envelope(newer, version=old, registry=_registry(Table))
    raw = dump_envelope(newer, version=old, registry=_registry(PeakV1_2))
    assert raw == _raw("peak", "1-0-0", {"center": 1.5})


@pytest.mark.parametrize("version", ["1-0-0", "1-0-7", "1-1-0", "1-2-0"])
def test_migration_chain_is_not_needed_before_the_first_step_of_a_type(version: str) -> None:
    """Without any step an older ADDITION or REVISION reads as it is stored."""
    model = _trace_at(SchemaVer.parse("1-2-0"))
    raw = _raw("trace", version, {"ran": [7]})
    registry = _registry(model)
    stored = read_stored(model, raw, registry, CONTENT_ID)
    assert stored.document.ran == (7,)
    assert not stored.migrated
    assert dump_envelope(stored.document, {}, stored.stored_version, registry) == raw


@pytest.mark.parametrize(
    ("version", "problem"),
    [("1-1-1", None), ("1-2-0", "stored REVISION is newer"), ("2-0-0", "stored MODEL is newer")],
)
def test_migration_chain_never_runs_on_a_document_newer_than_the_code(
    version: str, problem: str | None
) -> None:
    model = _trace_at(SchemaVer.parse("1-1-0"))
    registry = _migrating(model, _step("1-0-0", "1-1-0", _unreached))
    raw = _raw("trace", version, {"ran": [], "note": "kept"})
    if problem is None:
        stored = read_stored(model, raw, registry, CONTENT_ID)
        assert (stored.migrated, stored.extensions) == (False, {"/note": "kept"})
        # a newer ADDITION needs no registry to be written back
        assert dump_envelope(stored.document, stored.extensions, stored.stored_version) == raw
        return
    with pytest.raises(SchemaError, match=problem):
        read_stored(model, raw, registry, CONTENT_ID)


def test_migration_chain_never_spans_two_models_even_when_complete() -> None:
    versions = ["1-0-0", "2-0-0", "3-0-0"]
    model = _trace_at(SchemaVer.parse("3-0-0"))
    registry = _migrating(model, *_history(versions))
    with pytest.raises(SchemaError, match="this version reads nothing before MODEL 2"):
        read_stored(model, _raw("trace", "1-0-0", {"ran": []}), registry, CONTENT_ID)
    stored = read_stored(model, _raw("trace", "2-0-0", {"ran": []}), registry, CONTENT_ID)
    assert stored.document.ran == (1,)


_TRACE: Final = "trace: migration step from "


@pytest.mark.parametrize(
    ("steps", "text"),
    [
        pytest.param(
            [("1-0-0", "1-0-1"), ("1-0-0", "1-0-1")],
            f"{_TRACE}1-0-0 to 1-0-1 is registered twice",
            id="duplicate",
        ),
        pytest.param(
            [("1-1-0", "1-0-0")],
            f"{_TRACE}1-1-0 to 1-0-0 does not lead to a newer version",
            id="backwards",
        ),
        pytest.param(
            [("1-1-0", "1-1-0")],
            f"{_TRACE}1-1-0 to 1-1-0 does not lead to a newer version",
            id="onto-itself",
        ),
        pytest.param(
            [("1-0-0", "1-0-2")],
            f"{_TRACE}1-0-0 to 1-0-2 skips a version; the next one of that kind is 1-0-1",
            id="skips-an-addition",
        ),
        pytest.param(
            [("1-0-0", "1-1-1")],
            f"{_TRACE}1-0-0 to 1-1-1 skips a version; the next one of that kind is 1-1-0",
            id="skips-into-a-revision",
        ),
        pytest.param(
            [("1-2-0", "1-2-1")],
            f"{_TRACE}1-2-0 to 1-2-1 leads past the code version 1-2-0",
            id="past-the-code",
        ),
        pytest.param(
            [("1-0-0", "1-1-0"), ("1-0-0", "1-0-1")],
            "trace: ambiguous migration path, the steps 1-0-0 to 1-0-1 and 1-0-0 to 1-1-0 overlap",
            id="two-steps-leave-one-version",
        ),
        pytest.param(
            [("1-0-1", "1-1-0"), ("1-0-0", "1-1-0")],
            "trace: ambiguous migration path, the steps 1-0-0 to 1-1-0 and 1-0-1 to 1-1-0 overlap",
            id="two-steps-reach-one-version",
        ),
    ],
)
def test_migration_chain_registration_refuses_steps(
    steps: list[tuple[str, str]], text: str
) -> None:
    model = _trace_at(SchemaVer.parse("1-2-0"))
    registry = Registry()
    with pytest.raises(ValueError, match="migration") as caught:
        registry.register(
            model,
            chain=MigrationChain(
                start=SchemaVer.parse("1-0-0"),
                steps=tuple(_step(*versions, _unreached) for versions in steps),
            ),
        )
    assert str(caught.value) == text
    assert registry.types() == ()


@pytest.mark.parametrize(
    ("start", "text"),
    [
        ("1-2-1", "trace: migration chain starts at 1-2-1, past code version 1-2-0"),
        ("1-1-1", f"{_TRACE}1-1-0 to 1-2-0 lies before the start of the chain, 1-1-1"),
    ],
)
def test_migration_chain_registration_refuses_a_start(start: str, text: str) -> None:
    model = _trace_at(SchemaVer.parse("1-2-0"))
    step = _step("1-1-0", "1-2-0", _unreached)
    with pytest.raises(ValueError, match="start") as caught:
        _migrating(model, step, start=SchemaVer.parse(start))
    assert str(caught.value) == text


def test_migration_chain_needs_a_start_as_soon_as_it_has_a_step() -> None:
    with pytest.raises(ValidationError, match="start"):
        MigrationChain(steps=(_step("1-0-0", "1-0-1", _unreached),))  # ty: ignore[missing-argument]  # the refusal under test


@given(
    before=st.lists(st.sampled_from(["ADDITION", "REVISION"]), max_size=4),
    crossing=st.lists(st.just("MODEL"), max_size=1),
    after=st.lists(st.sampled_from(["ADDITION", "REVISION"]), max_size=4),
    data=st.data(),
)
def test_migration_chain_equals_the_steps_one_by_one(
    before: list[ChangeKind],
    crossing: list[ChangeKind],
    after: list[ChangeKind],
    data: st.DataObject,
) -> None:
    """Reading at once equals reading and rewriting at every version in between.

    The naive side is a chain of releases, each of which knows only the step into its own
    version and writes what it read for the next one. The chain starts at any version; a
    stored version of the same MODEL before it behaves as the start version.
    """
    kinds: list[ChangeKind] = [*before, *crossing, *after]
    versions = [SchemaVer.parse("1-0-0")]
    for kind in kinds:
        versions.append(versions[-1].bump(kind))
    steps = _history([str(version) for version in versions])
    start = data.draw(st.integers(0, len(steps)), label="start")
    same_model = [n for n, version in enumerate(versions) if version.model >= versions[start].model]
    stored = data.draw(st.sampled_from(same_model), label="stored")

    newest = _trace_at(versions[-1])
    registry = _migrating(newest, *steps[start:], start=versions[start])
    stored_raw = _raw("trace", str(versions[stored]), {"ran": []})
    at_once = read_stored(newest, stored_raw, registry, CONTENT_ID)

    entered = max(start, stored)
    raw = _raw("trace", str(versions[entered]), {"ran": []})
    for step in steps[entered:]:
        release = _trace_at(step.target)
        raw = dump_envelope(
            read_stored(release, raw, _migrating(release, step), CONTENT_ID).document
        )
    assert dump_envelope(at_once.document) == raw
    assert at_once.document.ran == tuple(range(entered, len(steps)))


def test_two_models_back_needs_converter() -> None:
    raw = _raw("peak", "1-0-0", {"center": 1.0})
    with pytest.raises(SchemaError, match="open it with an older SpectraFit version") as caught:
        read_stored(PeakV3, raw, _registry(PeakV3), CONTENT_ID)
    assert "1-0-0" in str(caught.value)
    assert "3-0-0" in str(caught.value)


# ---------------------------------------------------------------- envelope checks


def test_doc_type_mismatch_rejected() -> None:
    raw = _raw("table", "1-0-0", {"rows": []})
    with pytest.raises(SchemaError, match="table") as caught:
        read_stored(Peak, raw, _registry(Peak, Table), CONTENT_ID)
    assert "peak" in str(caught.value)


def test_unregistered_model_is_refused() -> None:
    raw = _raw("peak", "1-0-0", {"center": 1.0})
    with pytest.raises(SchemaError, match="not registered"):
        read_stored(Peak, raw, _registry(Table), CONTENT_ID)


def test_model_other_than_the_registered_one_is_refused() -> None:
    raw = _raw("peak", "1-0-0", {"center": 1.0})
    with pytest.raises(SchemaError, match="not registered"):
        read_stored(Peak, raw, _registry(PeakV1_2), CONTENT_ID)


@pytest.mark.parametrize(
    "raw",
    [
        b"[1, 2]",
        b'{"doc_type": "peak", "schema_version": "1-0-0"}',
        b'{"doc_type": "peak", "schema_version": "1-0-0", "body": {}, "extensions": {}}',
        b'{"doc_type": "peak", "schema_version": "1-0-0", "body": [1]}',
        b'{"doc_type": 1, "schema_version": "1-0-0", "body": {}}',
    ],
)
def test_malformed_envelope_is_refused(raw: bytes) -> None:
    with pytest.raises(SchemaError, match="envelope"):
        read_stored(Peak, raw, _registry(Peak), CONTENT_ID)


def test_invalid_json_is_refused() -> None:
    with pytest.raises(SchemaError, match="JSON"):
        read_stored(Peak, b'{"body": NaN}', _registry(Peak), CONTENT_ID)


def test_malformed_version_is_refused() -> None:
    raw = _raw("peak", "1.0.0", {"center": 1.0})
    with pytest.raises(SchemaError, match=r"peak.*1\.0\.0"):
        read_stored(Peak, raw, _registry(Peak), CONTENT_ID)


@pytest.mark.parametrize(
    "content_id", ["md5:1234", "", CONTENT_ID + "\n", CONTENT_ID.upper(), CONTENT_ID[:-1]]
)
def test_stored_requires_a_sha256_content_id(content_id: str) -> None:
    raw = _raw("peak", "1-0-0", {"center": 1.0})
    with pytest.raises(SchemaError) as caught:
        read_stored(Peak, raw, _registry(Peak), content_id)
    assert str(caught.value) == (
        f"not a content id (sha256: plus 64 lowercase hex digits): {content_id!r}. "
        "Next step: pass sha256: followed by 64 lowercase hex digits."
    )


def test_the_content_id_is_checked_before_the_bytes() -> None:
    with pytest.raises(SchemaError, match="not a content id"):
        read_stored(Peak, b"not json", _registry(Peak), "not-an-id")


# ---------------------------------------------------------------- strict input


def test_input_rejects_unknown_field() -> None:
    with pytest.raises(SchemaError, match="centre"):
        load_input(Peak, {"center": 1.0, "centre": 2.0})


def test_input_accepts_json_shaped_data() -> None:
    table = load_input(
        Table,
        {
            "rows": [{"x": 1, "label": "Fe K\N{GREEK SMALL LETTER ALPHA}"}],
            "shape": {"kind": "gauss", "width": 2},
        },
    )
    assert table.rows == (Row(x=1.0, label="Fe K\N{GREEK SMALL LETTER ALPHA}"),)
    assert table.shape == Gauss(kind="gauss", width=2.0)


def test_input_nested_past_the_interpreter_limit_is_a_schema_error() -> None:
    # 3000 levels pass parse_json; the writer inside load_input then hit
    # RecursionError instead of the documented SchemaError.
    deep = parse_json(b'{"center":1.0,"extra":' + b"[" * 3000 + b"0" + b"]" * 3000 + b"}")
    assert isinstance(deep, dict)
    with pytest.raises(SchemaError, match="nested too deeply"):
        load_input(Peak, deep)


@pytest.mark.parametrize(
    "data",
    [{"center": "1.0"}, {"center": float("nan")}, {"center": float("inf")}, {"center": 2**53}],
)
def test_input_is_strict(data: dict[str, JsonValue]) -> None:
    with pytest.raises(SchemaError, match="peak"):
        load_input(Peak, data)


# ---------------------------------------------------------------- writing


def test_dump_body_excludes_defaults() -> None:
    assert dump_body(Peak(center=1.5)) == {"center": 1.5}
    assert dump_body(Peak(center=1.5, width=2.0)) == {"center": 1.5, "width": 2.0}


def test_dump_envelope_is_canonical() -> None:
    assert dump_envelope(Peak(center=1.5)) == (
        b'{"body":{"center":1.5},"doc_type":"peak","schema_version":"1-0-0"}'
    )


def test_dump_envelope_writes_the_given_version() -> None:
    raw = dump_envelope(Peak(center=1.5), version=SchemaVer.parse("1-0-7"))
    assert raw == b'{"body":{"center":1.5},"doc_type":"peak","schema_version":"1-0-7"}'


def test_dump_envelope_refuses_another_model() -> None:
    with pytest.raises(SchemaError, match="2-0-0"):
        dump_envelope(Peak(center=1.5), version=SchemaVer.parse("2-0-0"))


def test_extension_key_collision_raises() -> None:
    with pytest.raises(SchemaError, match="/center"):
        dump_envelope(Peak(center=1.5), {"/center": 2.0})
    table = Table(rows=(Row(x=1.0),))
    with pytest.raises(SchemaError, match="/rows/0/x"):
        dump_envelope(table, {"/rows/0/x": 2.0})


def test_extension_pointers_must_not_nest() -> None:
    with pytest.raises(SchemaError, match="/meta"):
        dump_envelope(Peak(center=1.5), {"/meta": {}, "/meta/a": 1})


@pytest.mark.parametrize(
    "pointer",
    [
        "",  # the whole body is not a key
        "note",  # no leading slash
        "/a~2b",  # invalid escape
        "/a~",  # dangling escape
        "/rows/0/x/y",  # descends into a number
        "/rows/x/note",  # array index is not a number
        "/rows/01/note",  # leading zero
        "/rows/1/note",  # index out of range
        "/rows/-/note",  # append marker
        "/rows/0",  # names an array element, not an object key
    ],
)
def test_extension_pointer_must_name_a_new_object_key(pointer: str) -> None:
    table = Table(rows=(Row(x=1.0),))
    with pytest.raises(SchemaError, match="extension"):
        dump_envelope(table, {pointer: 1})


def test_extension_into_an_existing_array_element() -> None:
    table = Table(rows=(Row(x=1.0), Row(x=2.0)))
    raw = dump_envelope(table, {"/rows/1/note": "n", "/": 0})
    assert raw == _raw("table", "1-0-0", {"": 0, "rows": [{"x": 1.0}, {"x": 2.0, "note": "n"}]})


_keys = st.text(min_size=1, max_size=6).filter(lambda key: key not in {"center", "width"})


@given(extra=st.dictionaries(_keys, st.integers(-5, 5) | st.text(max_size=4), max_size=4))
def test_newer_top_level_keys_round_trip(extra: dict[str, int | str]) -> None:
    raw = _raw("peak", "1-0-2", {"center": 1.25, **extra})
    stored = read_stored(Peak, raw, _registry(Peak), CONTENT_ID)
    assert len(stored.extensions) == len(extra)
    assert _round_trip(stored) == raw


# ---------------------------------------------------------------- registry


_CENTRE_CHAIN = MigrationChain(
    start=SchemaVer.parse("1-2-0"), steps=(_step("1-2-0", "2-0-0", _rename_centre),)
)


def test_registry_lists_types_sorted_and_finds_migrations() -> None:
    registry = Registry()
    registry.register(Table)
    registry.register(PeakV2, chain=_CENTRE_CHAIN)
    assert registry.types() == (PeakV2, Table)
    assert registry.model_for("table") is Table
    assert registry.migration("peak", 1) is _rename_centre
    assert registry.migration("peak", 2) is None
    assert registry.migration("table", 0) is None


def test_registry_refuses_duplicate_doc_type() -> None:
    registry = _registry(Peak)
    with pytest.raises(ValueError, match="peak"):
        registry.register(PeakV1_2)


def test_registry_refuses_migration_into_model_one() -> None:
    with pytest.raises(ValueError, match="past the code version 1-0-0"):
        _migrating(Peak, _step("1-0-0", "2-0-0", _rename_centre))


def test_registry_refuses_type_without_class_variables() -> None:
    with pytest.raises(ValueError, match="DOC_TYPE"):
        Registry().register(Base)


def test_registry_refuses_malformed_doc_type() -> None:
    class Bad(Document):
        """Upper-case doc_type."""

        DOC_TYPE: ClassVar[str] = "Bad-Type"
        SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-0")

    with pytest.raises(ValueError, match="Bad-Type"):
        Registry().register(Bad)


def test_registry_unknown_doc_type_raises() -> None:
    with pytest.raises(KeyError, match="nothing"):
        Registry().model_for("nothing")


def test_documents_are_frozen_and_forbid_extras() -> None:
    peak = Peak(center=1.0)
    with pytest.raises(ValidationError):
        peak.center = 2.0  # ty: ignore[invalid-assignment]
    with pytest.raises(ValidationError):
        Peak.model_validate({"center": 1.0, "extra": 1})


# ---------------------------------------------------------------- definition-time checks


class Lax(BaseModel):
    """A nested model that is neither frozen nor forbids extras."""

    v: float


class LaxExtra(BaseModel):
    """Frozen, but ignores unknown keys."""

    model_config = ConfigDict(frozen=True)

    v: float


class Deep(_Part):
    """Compliant model three levels down."""

    rows: dict[str, tuple[Row, ...]]
    pick: Annotated[Gauss | Lorentz, Field(discriminator="kind")] | None = None


class Middle(_Part):
    """Compliant, holds Deep in several containers and itself recursively."""

    deep: list[Deep]
    pair: tuple[Deep, Row] | None = None
    children: tuple["Middle", ...] = ()


type Rows = tuple[Row, ...]
type Rec = tuple[Rec, ...] | None
JV = typing_extensions.TypeAliasType("JV", "int | list[JV]")  # noqa: UP040  # the class JsonValue uses
type LaxAlias = tuple[Lax, ...]
type SetAlias = dict[str, frozenset[str]]
LaxExtAlias = typing_extensions.TypeAliasType("LaxExtAlias", list[Lax] | None)  # noqa: UP040


@pytest.mark.parametrize(
    "annotation",
    [
        pytest.param(Rec, id="recursive-pep695-alias"),
        pytest.param(JV, id="quoted-self-reference"),
        pytest.param(JsonValue, id="json-value"),
        pytest.param(dict[str, JsonValue], id="dict-of-json-value"),
    ],
)
def test_recursive_aliases_terminate_and_pass(annotation: object) -> None:
    model = type(
        "Aliased",
        (Document,),
        {"__annotations__": {"field_a": annotation}, "__module__": __name__},
    )
    assert "field_a" in model.model_fields


@pytest.mark.parametrize(
    ("annotation", "named"),
    [
        pytest.param(LaxAlias, "Lax", id="alias-of-lax-model"),
        pytest.param(SetAlias, "set", id="alias-of-frozenset"),
        pytest.param(LaxExtAlias, "Lax", id="typing-extensions-alias"),
    ],
)
def test_alias_body_is_still_checked(annotation: object, named: str) -> None:
    with pytest.raises(TypeError, match=named):
        type(
            "Unsafe",
            (Document,),
            {"__annotations__": {"field_b": annotation}, "__module__": __name__},
        )


def test_compliant_deep_nesting_is_accepted() -> None:
    class Nested(Document):
        """Every nested model is frozen and forbids extras."""

        DOC_TYPE: ClassVar[str] = "nested"
        SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-0")

        middle: Middle
        by_key: dict[str, Middle | None] = Field(default_factory=dict)
        alias: Rows = ()
        mode: Literal["a", "b"] = "a"

    assert Nested(middle=Middle(deep=[])).mode == "a"


@pytest.mark.parametrize(
    ("annotation", "named"),
    [
        pytest.param(Lax, "Lax", id="plain-nested-model"),
        pytest.param(LaxExtra, "LaxExtra", id="frozen-without-forbid"),
        pytest.param(Lax | None, "Lax", id="optional-lax"),
        pytest.param(tuple[Row, Lax], "Lax", id="fixed-tuple"),
        pytest.param(dict[str, list[Lax]], "Lax", id="dict-of-list"),
        pytest.param(Annotated[Lax, Field(title="t")], "Lax", id="annotated"),
        pytest.param(frozenset[str], "set", id="frozenset"),
        pytest.param(tuple[frozenset[str], ...], "set", id="tuple-of-frozenset"),
        pytest.param(set[int] | None, "set", id="optional-set"),
        pytest.param(AbstractSet[int], "set", id="abc-set"),
        pytest.param(dict[frozenset[str], int], "set", id="set-as-dict-key"),
    ],
)
def test_unsafe_field_types_fail_at_class_definition(annotation: object, named: str) -> None:
    with pytest.raises(TypeError, match=named) as caught:
        type(
            "Unsafe",
            (Document,),
            {"__annotations__": {"field_x": annotation}, "__module__": __name__},
        )
    assert "field_x" in str(caught.value)


def test_unsafe_type_deep_inside_a_nested_model_is_named() -> None:
    class Holds(_Part):
        """Compliant itself, but holds a lax model."""

        inner: Lax

    with pytest.raises(TypeError, match=r"field_y.*Holds\.inner.*Lax"):

        class Doc(Document):
            """Holds a lax model two levels down."""

            field_y: tuple[Holds, ...]


def test_document_itself_must_stay_strict() -> None:
    with pytest.raises(TypeError, match="Loose"):

        class Loose(Document):
            """Overrides the configuration."""

            model_config = ConfigDict(extra="allow")


def test_unresolved_annotation_fails_at_class_definition() -> None:
    with pytest.raises(TypeError, match="unresolved"):

        class Early(Document):
            """References a model that does not exist yet."""

            later: "DefinedLater"  # noqa: F821  # ty: ignore[unresolved-reference]  # deliberately undefined


# ---------------------------------------------------------------- messages and boundaries
# Mutation-only cases. Error messages are part of the contract, so each
# test pins the full text; a partial `match` would also accept a mangled message.


class Aliased(Document):
    """A document whose field is stored under an alias."""

    DOC_TYPE: ClassVar[str] = "aliased"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-0")

    center: float = Field(alias="centre")


class Guarded(Document):
    """A document whose cross-field check runs only after every field validated."""

    DOC_TYPE: ClassVar[str] = "guarded"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-0")

    width: float

    @pydantic.model_validator(mode="after")
    def _positive(self) -> "Guarded":
        if self.width <= 0:
            message = "width must be positive"
            raise ValueError(message)
        return self


def test_dump_body_writes_field_aliases() -> None:
    document = Aliased.model_validate({"centre": 1.5})
    assert dump_body(document) == {"centre": 1.5}
    assert dump_envelope(document) == _raw("aliased", "1-0-0", {"centre": 1.5})


def test_model_two_back_message_names_the_target_model() -> None:
    raw = _raw("peak", "1-0-0", {"center": 1.0})
    with pytest.raises(SchemaError) as caught:
        read_stored(PeakV3, raw, _registry(PeakV3), CONTENT_ID)
    assert str(caught.value) == (
        "peak stored at 1-0-0, read by code at 3-0-0: more than one MODEL behind. "
        "Next step: this version reads nothing before MODEL 2; "
        "open it with an older SpectraFit version."
    )


def test_round_trip_failure_message_names_the_context_and_causes() -> None:
    raw = _raw("peak", "1-0-0", {"center": 1.0, "width": 1.0})
    with pytest.raises(SchemaError) as caught:
        read_stored(Peak, raw, _registry(Peak), CONTENT_ID)
    assert str(caught.value) == (
        "peak stored at 1-0-0, read by code at 1-0-0: the stored body does not round-trip. "
        "Possible causes: a default written out, a value its writer did not write in this "
        "code's canonical form (another or a non-canonical writer), or an unknown key this "
        "code cannot put back (inside a default-valued array). Next step: check which "
        "writer stored the document; SpectraFit reads only bodies in its own canonical form."
    )


def test_unknown_key_that_cannot_be_located_names_the_context_and_location() -> None:
    item: JsonValue = {"kind": "clash", "clash": {"x": 1.0}, "q": 1}
    raw = _raw("clashing", "1-0-1", {"item": item})
    with pytest.raises(SchemaError) as caught:
        read_stored(Clashing, raw, _registry(Clashing), CONTENT_ID)
    assert str(caught.value) == (
        "clashing stored at 1-0-1, read by code at 1-0-0: "
        "cannot locate unknown key at item.clash.q: 'clash' is a key here and "
        f"may also be the tag of a union member{U}"
    )


def test_invalid_body_after_the_unknown_keys_are_set_aside_names_the_context() -> None:
    # The after-validator runs only once every field validated, so the first validation
    # reports just the unknown key and the failure appears on the second one.
    raw = _raw("guarded", "1-0-1", {"width": -1.0, "note": "x"})
    with pytest.raises(SchemaError) as caught:
        read_stored(Guarded, raw, _registry(Guarded), CONTENT_ID)
    assert str(caught.value) == (
        "guarded stored at 1-0-1, read by code at 1-0-0: value: Value error, width must be "
        "positive. Next step: check the document against the schema of its doc_type."
    )


def test_key_that_is_also_a_sibling_string_names_the_segment_and_location() -> None:
    body: JsonValue = {"label": "center", "center": {"q": 1.0, "zz": 5}}
    raw = _raw("labelled", "1-0-1", body)
    with pytest.raises(SchemaError) as caught:
        read_stored(Labelled, raw, _registry(Labelled), CONTENT_ID)
    assert str(caught.value) == (
        "labelled stored at 1-0-1, read by code at 1-0-0: "
        "cannot locate unknown key at center.zz: 'center' is a key here and may also "
        f"be the tag of a union member{U}"
    )


def test_list_index_equal_to_the_length_is_not_an_element() -> None:
    body: dict[str, JsonValue] = {"rows": [{"x": 1.0, "note": "n"}]}
    with pytest.raises(SchemaError, match="cannot locate unknown key") as caught:
        _locate_unknown_keys(body, [_extra("rows", 1, "note")], "table")
    assert str(caught.value) == f"table: cannot locate unknown key at rows.1.note{U}"


def test_a_tag_segment_does_not_end_the_walk() -> None:
    body: dict[str, JsonValue] = {"a": {"b": {"x": 1}}}
    found = _locate_unknown_keys(body, [_extra("a", "tag", "b", "x")], "ctx")
    assert found == [("/a/b/x", {"x": 1}, "x")]


def test_tags_under_different_objects_are_not_ambiguous() -> None:
    body: dict[str, JsonValue] = {"a": {"x": 1}, "b": {"y": 2}}
    errors = [_extra("a", "tag_a", "x"), _extra("b", "tag_b", "y")]
    found = _locate_unknown_keys(body, errors, "ctx")
    assert [(pointer, key) for pointer, _, key in found] == [("/a/x", "x"), ("/b/y", "y")]


def test_two_tags_under_one_object_are_ambiguous_and_named() -> None:
    body: dict[str, JsonValue] = {"a": {"x": 1, "y": 2}}
    errors = [_extra("a", "tag_one", "x"), _extra("a", "tag_two", "y")]
    with pytest.raises(SchemaError) as caught:
        _locate_unknown_keys(body, errors, "ctx")
    assert str(caught.value) == (
        "ctx: unknown keys under a non-discriminated union at ['/a'] "
        f"cannot be attributed to one member{U}"
    )


def test_loose_document_config_message_shows_the_actual_values() -> None:
    with pytest.raises(TypeError) as caught:

        class LooseConfig(Document):
            """Overrides both settings."""

            model_config = ConfigDict(frozen=False, extra="allow")

    assert str(caught.value) == (
        "LooseConfig: model LooseConfig must set frozen=True and extra='forbid' "
        "(has frozen=False, extra='allow')"
    )


def test_set_inside_an_alias_is_named_with_the_field_path() -> None:
    with pytest.raises(TypeError) as caught:
        type(
            "SetHolder",
            (Document,),
            {"__annotations__": {"field_b": SetAlias}, "__module__": __name__},
        )
    assert str(caught.value) == (
        "SetHolder -> SetHolder.field_b: frozenset[str] is a set; its order is not stable "
        "across processes, so use a sorted tuple"
    )


def test_annotated_metadata_is_not_checked_as_a_type() -> None:
    # Only the first argument of Annotated is a type; a set class as metadata is no field type.
    model = type(
        "WithMetadata",
        (Document,),
        {
            "__annotations__": {"field_c": tuple[Annotated[int, frozenset], ...]},
            "__module__": __name__,
        },
    )
    assert "field_c" in model.model_fields


def test_registry_refuses_a_non_string_doc_type_with_a_valid_version() -> None:
    wrong = type("WrongDocType", (), {"DOC_TYPE": 5, "SCHEMA_VERSION": SchemaVer.parse("1-0-0")})
    with pytest.raises(ValueError, match="must set DOC_TYPE") as caught:
        Registry().register(wrong)  # ty: ignore[invalid-argument-type]
    assert (
        str(caught.value) == "WrongDocType must set DOC_TYPE (str) and SCHEMA_VERSION (SchemaVer)"
    )


def test_registry_refuses_a_non_schemaver_version_with_a_valid_doc_type() -> None:
    wrong = type("WrongVersion", (), {"DOC_TYPE": "peak", "SCHEMA_VERSION": "1-0-0"})
    with pytest.raises(ValueError, match="must set DOC_TYPE") as caught:
        Registry().register(wrong)  # ty: ignore[invalid-argument-type]
    assert (
        str(caught.value) == "WrongVersion must set DOC_TYPE (str) and SCHEMA_VERSION (SchemaVer)"
    )


def test_registry_duplicate_message_names_the_registered_class() -> None:
    registry = _registry(Peak)
    with pytest.raises(ValueError, match="already registered") as caught:
        registry.register(PeakV1_2)
    assert str(caught.value) == "DOC_TYPE 'peak' is already registered by Peak"


# ---------------------------------------------------------------- exact messages
# Each SchemaError is "<problem>. Next step: <next step>."; the whole text is asserted so a
# mutated problem or next step is caught.

BYTES = "Next step: check that the bytes are a stored SpectraFit document of this type."
SCHEMA = "Next step: check the document against the schema of its doc_type."
WRITER = (
    "Next step: check which writer stored the document; SpectraFit reads only bodies in its "
    "own canonical form."
)
EXTENSIONS = "Next step: pass the extensions exactly as read_stored returned them."


def _read(model: type[Document], raw: bytes, registry: Registry) -> Callable[[], object]:
    return lambda: read_stored(model, raw, registry, CONTENT_ID)


def _dump(doc: Document, extensions: dict[str, JsonValue]) -> Callable[[], object]:
    return lambda: dump_envelope(doc, extensions)


_TABLE = Table(rows=(Row(x=1.0),))
_MESSAGES: list[tuple[str, Callable[[], object], str]] = [
    (
        "newer-model",
        _read(PeakV1_4, _raw("peak", "2-0-0", {"center": 1.0}), _registry(PeakV1_4)),
        f"peak stored at 2-0-0, read by code at 1-4-0: the stored MODEL is newer{U}",
    ),
    (
        "no-migration",
        _read(PeakV2, _raw("peak", "1-0-0", {"centre": 1.0}), _registry(PeakV2)),
        (
            "peak stored at 1-0-0, read by code at 2-0-0: no migration from MODEL 1 is registered. "
            "Next step: register the migration chain with the model."
        ),
    ),
    (
        "migration-failed",
        _read(
            PeakV2,
            _raw("peak", "1-0-0", {}),
            _migrating(PeakV2, _step("1-0-0", "2-0-0", _rename_centre)),
        ),
        (
            "peak stored at 1-0-0, read by code at 2-0-0: migration step from 1-0-0 to 2-0-0 "
            "failed with KeyError: 'centre'. Next step: fix the registered migration; the stored "
            "document is unchanged."
        ),
    ),
    (
        "doc-type",
        _read(Peak, _raw("table", "1-0-0", {"rows": []}), _registry(Peak, Table)),
        f"stored doc_type 'table' does not match the requested 'peak' (Peak). {BYTES}",
    ),
    (
        "unregistered",
        _read(Peak, _raw("peak", "1-0-0", {"center": 1.0}), _registry(Table)),
        (
            "Peak is not registered as 'peak' in this registry. "
            "Next step: register the model in the registry you pass."
        ),
    ),
    (
        "not-an-envelope",
        _read(Peak, b"[1, 2]", _registry(Peak)),
        (
            "stored JSON is not a document envelope {doc_type, schema_version, body}: value: Input "
            f"should be a valid dictionary or instance of Envelope. {BYTES}"
        ),
    ),
    (
        "not-json",
        _read(Peak, b'{"body": NaN}', _registry(Peak)),
        (
            "stored bytes are not valid JSON: NaN is not JSON and never appears in a stored "
            f"document. {BYTES}"
        ),
    ),
    (
        "malformed-version",
        _read(Peak, _raw("peak", "1.0.0", {"center": 1.0}), _registry(Peak)),
        (
            "peak: stored version is malformed (code 1-0-0): not a SchemaVer (expected "
            f"MODEL-REVISION-ADDITION, e.g. 1-0-0): '1.0.0'. {BYTES}"
        ),
    ),
    (
        "lone-surrogate",
        _read(
            Peak,
            b'{"body":{"center":1.0,"x":"\\ud800"},"doc_type":"peak","schema_version":"1-0-1"}',
            _registry(Peak),
        ),
        (
            "peak stored at 1-0-1, read by code at 1-0-0: value cannot be written as canonical "
            f"JSON: input contains non-UTF-8 codepoints. {SCHEMA}"
        ),
    ),
    (
        "written-back",
        _read(
            Counter,
            b'{"body":{"count":100000000000000000000},"doc_type":"counter",'
            b'"schema_version":"1-0-0"}',
            _registry(Counter),
        ),
        (
            "counter stored at 1-0-0, read by code at 1-0-0: the document cannot be written back: "
            "value cannot be written as canonical JSON: 100000000000000000000 exceeds safe integer "
            f"domain for JSON floats. {WRITER}"
        ),
    ),
    (
        "another-model",
        lambda: dump_envelope(Peak(center=1.5), version=SchemaVer.parse("2-0-0")),
        (
            "peak: cannot write code version 1-0-0 as 2-0-0, another MODEL. "
            "Next step: pass the stored_version of a document of this MODEL, or no version."
        ),
    ),
    (
        "pointer",
        _dump(_TABLE, {"note": 1}),
        f"extension key 'note' is not an RFC 6901 JSON pointer into the body. {EXTENSIONS}",
    ),
    (
        "nested",
        _dump(Peak(center=1.5), {"/meta": {}, "/meta/a": 1}),
        f"extension '/meta/a' lies inside extension '/meta'. {EXTENSIONS}",
    ),
    (
        "no-element",
        _dump(_TABLE, {"/rows/1/note": 1}),
        f"extension '/rows/1/note': no object or array element at '1'. {EXTENSIONS}",
    ),
    (
        "not-an-object",
        _dump(_TABLE, {"/rows/0": 1}),
        f"extension '/rows/0' must name a key of an object. {EXTENSIONS}",
    ),
    (
        "collision",
        _dump(Peak(center=1.5), {"/center": 2.0}),
        f"extension '/center' names a key the document already writes. {EXTENSIONS}",
    ),
]


@pytest.mark.parametrize(
    ("call", "text"),
    [(call, text) for _, call, text in _MESSAGES],
    ids=[name for name, _, _ in _MESSAGES],
)
def test_schema_error_messages_are_exact(call: Callable[[], object], text: str) -> None:
    with pytest.raises(SchemaError) as caught:
        call()
    assert str(caught.value) == text
