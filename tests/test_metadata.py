"""Typed metadata and notes of a signal."""

import typing
from collections.abc import Mapping
from typing import Annotated, Final, Literal, TypeAliasType, get_args, get_origin

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ValidationError

from spectrafit.errors import SchemaError, raised_in_validation
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import content_hash
from spectrafit.project.metadata import (
    DEFINITION_KEYS,
    MAX_NOTE_LENGTH,
    RESERVED_KEYS,
    Metadata,
    MetaItem,
    MetaScalar,
    Note,
)
from spectrafit.project.registry import REGISTRY
from spectrafit.project.tiers import RawSignal, SourceFile
from spectrafit.schema import dump_envelope, read_stored

H1 = "sha256:" + "11" * 32
T_295K = MetaItem(key="temperature", value=295, unit="K", source="file_header")

_DEFINITION_WORDS = (
    "cut_definition",
    "map_definition",
    "read_definition",
    "reduction_definition",
)

KEYS = st.from_regex(r"[a-z][a-z0-9_]{0,15}", fullmatch=True).filter(
    lambda key: key not in RESERVED_KEYS | DEFINITION_KEYS
)
SCALARS = st.one_of(
    st.text(max_size=20),
    st.integers(-(2**53 - 1), 2**53 - 1),
    st.floats(min_value=-(2.0**53 - 1), max_value=2.0**53 - 1),
    st.booleans(),
)


@st.composite
def meta_items(draw: st.DrawFn) -> MetaItem:
    return MetaItem(
        key=draw(KEYS),
        value=draw(SCALARS),
        unit=draw(st.none() | st.text(min_size=1, max_size=4)),
        source=draw(st.sampled_from(["file_header", "file_note", "reader_derived", "logbook"])),
    )


# --- MetaItem ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["temperature", "t_0", "x1", "temperature[*]", "a"])
def test_keys_are_lower_snake_with_an_optional_disagreement_suffix(key: str) -> None:
    assert MetaItem(key=key, value=1, source="user").key == key


@pytest.mark.parametrize(
    "key",
    ["", "Temperature", "1a", "_a", "a-b", "a b", "a[*][*]", "a[]", "[*]", "tempé", "a\n"],
)
def test_malformed_keys_are_refused(key: str) -> None:
    with pytest.raises(ValidationError, match="String should match pattern"):
        MetaItem(key=key, value=1, source="user")


@pytest.mark.parametrize("key", sorted(RESERVED_KEYS))
def test_the_engine_keys_cannot_be_set(key: str) -> None:
    with pytest.raises(ValidationError, match=f"key '{key}' is reserved for the engine"):
        MetaItem(key=key, value="9", source="user")
    with pytest.raises(ValidationError, match="is reserved for the engine"):
        MetaItem(key=f"{key}[*]", value="9", source="user")


def test_the_reserved_keys_name_what_the_engine_writes() -> None:
    assert {"spectrafit_version", "run_id", "schema_version"} <= RESERVED_KEYS


@pytest.mark.parametrize("key", _DEFINITION_WORDS)
@pytest.mark.parametrize("suffix", ["", "[*]"])
def test_a_definition_is_written_by_an_operation_and_by_nobody_else(key: str, suffix: str) -> None:
    for source in ("file_header", "file_note", "logbook", "user"):
        with pytest.raises(ValidationError, match=f"key '{key}.*' holds a definition"):
            MetaItem(key=f"{key}{suffix}", value="{}", source=source)
    assert MetaItem(key=f"{key}{suffix}", value="{}", source="reader_derived").value == "{}"


def test_the_definition_keys_are_these_four_words() -> None:
    """Stored projects hold them, so none can be renamed or left out after 2.1.0b1."""
    assert sorted(DEFINITION_KEYS) == list(_DEFINITION_WORDS)


@pytest.mark.parametrize("key", _DEFINITION_WORDS)
@pytest.mark.parametrize(
    ("value", "one", "several"),
    [
        ("{}", True, True),
        ('{"of a later version":[1,{"b":null}]}', True, True),
        ('{"a":1}, {"a":2}', False, True),
        ("", False, False),
        ("not json", False, False),
        ("null", False, False),
        ("[]", False, False),
        ("3", False, False),
        ('{"a":1}, 3', False, False),
        ('{"a":NaN}', False, False),
        ("[" * 100_000, False, False),
        (3, False, False),
        (True, False, False),
    ],
)
def test_a_definition_is_the_text_of_a_json_object(
    key: str, value: MetaScalar, *, one: bool, several: bool
) -> None:
    """Under ``[*]`` the definitions of the merged signals stand side by side."""
    for full, valid in ((key, one), (f"{key}[*]", several)):
        if valid:
            assert MetaItem(key=full, value=value, source="reader_derived").value == value
            continue
        with pytest.raises(ValidationError, match="is not the text of a JSON object"):
            MetaItem(key=full, value=value, source="reader_derived")


@pytest.mark.parametrize("key", _DEFINITION_WORDS)
@pytest.mark.parametrize("suffix", ["", "[*]"])
def test_a_definition_has_no_unit(key: str, suffix: str) -> None:
    with pytest.raises(ValidationError) as caught:
        MetaItem(key=f"{key}{suffix}", value="{}", unit="eV", source="reader_derived")
    error = raised_in_validation(caught.value, SchemaError)
    assert str(error) == (
        f"key '{key}{suffix}' holds a definition, which has no unit. "
        "Next step: leave the unit out; the units stand inside the definition."
    )


def test_any_other_key_takes_any_value() -> None:
    item = MetaItem(key="definition", value="not json", source="reader_derived")
    assert item.value == "not json"


@pytest.mark.parametrize("value", ["Fe-S", "", 3, -7, 2.5, True, False])
def test_the_value_is_one_string_number_or_boolean(value: str | float | bool) -> None:  # noqa: FBT001
    item = MetaItem(key="k", value=value, source="user")
    assert item.value == value
    assert type(item.value) is type(value)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_a_float_value_must_be_finite(value: float) -> None:
    with pytest.raises(ValidationError, match=r"a float value must be finite"):
        MetaItem(key="k", value=value, source="user")


@pytest.mark.parametrize("value", [2**53, -(2**53), 10**30])
def test_an_integer_value_must_be_exact_in_canonical_json(value: int) -> None:
    with pytest.raises(
        ValidationError, match=r"an integer value must be within plus or minus 9007199254740991"
    ):
        MetaItem(key="k", value=value, source="user")
    assert MetaItem(key="k", value=2**53 - 1, source="user").value == 2**53 - 1


@pytest.mark.parametrize(
    "value",
    [pytest.param(2.0**53, id="2.0**53"), pytest.param(-(2.0**53), id="-(2.0**53)"), 1e20],
)
def test_a_float_value_is_bounded_like_an_integer(value: float) -> None:
    # Canonical JSON writes 1e20 as digits, which would read back as a too large integer.
    with pytest.raises(
        ValidationError, match=r"a float value must be within plus or minus 9007199254740991"
    ):
        MetaItem(key="k", value=value, source="user")
    assert MetaItem(key="k", value=float(2**53 - 1), source="user").value == 2**53 - 1


@pytest.mark.parametrize("value", [None, [1], {"a": 1}, b"x"])
def test_other_value_types_are_refused(value: object) -> None:
    with pytest.raises(ValidationError):
        MetaItem.model_validate({"key": "k", "value": value, "source": "user"})


def test_negative_zero_is_written_as_zero() -> None:
    assert str(MetaItem(key="k", value=-0.0, source="user").value) == "0.0"


def test_the_source_is_one_of_five() -> None:
    for source in ("file_header", "file_note", "reader_derived", "logbook", "user"):
        assert MetaItem(key="k", value=1, source=source).source == source
    with pytest.raises(ValidationError):
        MetaItem.model_validate({"key": "k", "value": 1, "source": "agent"})


def test_an_empty_unit_is_refused_and_none_is_the_default() -> None:
    with pytest.raises(ValidationError, match="a unit must not be empty; leave it out instead"):
        MetaItem(key="k", value=1, unit="", source="user")
    assert MetaItem(key="k", value=1, source="user").unit is None


def test_an_item_is_frozen_and_forbids_extra_keys() -> None:
    with pytest.raises(ValidationError):
        T_295K.value = 1  # ty: ignore[invalid-assignment]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        MetaItem.model_validate({"key": "k", "value": 1, "source": "user", "colour": "red"})


# --- Note -------------------------------------------------------------------------------


def test_a_note_has_text_a_source_and_an_optional_origin() -> None:
    note = Note(text="beam dump at scan 3", source="file_note")
    assert note.origin is None
    assert Note(text="x", source="agent", origin=H1).origin == H1


def test_note_length_is_one_to_twenty_thousand_characters() -> None:
    assert Note(text="x" * MAX_NOTE_LENGTH, source="user").text == "x" * MAX_NOTE_LENGTH
    assert MAX_NOTE_LENGTH == 20_000
    with pytest.raises(ValidationError, match="at most 20000 characters"):
        Note(text="x" * (MAX_NOTE_LENGTH + 1), source="user")
    with pytest.raises(ValidationError, match="at least 1 character"):
        Note(text="", source="user")


def test_a_note_must_be_valid_unicode() -> None:
    with pytest.raises(ValidationError, match="unable to parse raw data as a unicode string"):
        Note(text="a\ud800b", source="user")
    assert Note(text="Fe K-α — µ", source="user").text == "Fe K-α — µ"


def test_a_note_origin_is_a_content_hash_and_the_source_is_closed() -> None:
    with pytest.raises(ValidationError):
        Note(text="x", source="user", origin="not-a-hash")
    with pytest.raises(ValidationError):
        Note.model_validate({"text": "x", "source": "reader"})


# --- Metadata ---------------------------------------------------------------------------


def test_duplicate_keys_are_rejected() -> None:
    with pytest.raises(ValidationError, match=r"duplicate metadata keys: \['temperature'\]"):
        Metadata(items=(T_295K, T_295K))


def test_unsorted_items_are_rejected_and_of_sorts_them() -> None:
    a = MetaItem(key="a", value=1, source="user")
    b = MetaItem(key="b", value=2, source="user")
    with pytest.raises(ValidationError, match="metadata items must be sorted by key"):
        Metadata(items=(b, a))
    assert Metadata.of(items=(b, a)).items == (a, b)


def test_a_key_and_its_disagreement_form_cannot_both_be_present() -> None:
    plain = MetaItem(key="temperature", value=1, source="user")
    flagged = MetaItem(key="temperature[*]", value="1, 2", source="reader_derived")
    with pytest.raises(ValidationError, match=r"keys present with and without \[\*\]"):
        Metadata.of(items=(plain, flagged))


def test_get_returns_the_item_or_none() -> None:
    meta = Metadata.of(items=(T_295K,))
    assert meta.get("temperature") == T_295K
    assert meta.get("pressure") is None
    assert Metadata().get("temperature") is None


def test_a_user_cannot_override_the_engine_provenance() -> None:
    item = {"key": "spectrafit_version", "value": "9", "source": "user"}
    with pytest.raises(ValidationError, match="is reserved for the engine"):
        Metadata.model_validate({"items": [item]})


@given(items=st.lists(meta_items(), unique_by=lambda item: item.key, max_size=20))
def test_metadata_round_trips_through_json(items: list[MetaItem]) -> None:
    keys = {item.key for item in items}
    kept = [item for item in items if f"{item.key}[*]" not in keys]
    meta = Metadata.of(items=tuple(kept))
    assert Metadata.model_validate_json(meta.model_dump_json(), strict=True) == meta


@given(items=st.lists(meta_items(), unique_by=lambda item: item.key, max_size=8))
def test_metadata_inside_a_stored_signal_keeps_its_id(items: list[MetaItem]) -> None:
    meta = Metadata.of(items=tuple(items))
    signal = RawSignal(
        axis=[1.0, 2.0],
        values=[3.0, 4.0],
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="raw/a.dat", sha256=H1),
        metadata=meta,
    )
    raw = dump_envelope(signal)
    stored = read_stored(RawSignal, raw, REGISTRY, content_hash(signal))
    assert dump_envelope(stored.document, stored.extensions, stored.stored_version) == raw
    assert content_hash(stored.document) == content_hash(signal)


def test_the_stored_form_writes_keys_in_canonical_order() -> None:
    meta = Metadata.of(
        items=(
            MetaItem(key="sample", value="Fe-S", source="file_header"),
            T_295K,
        ),
        notes=(Note(text="n", source="user"),),
    )
    assert meta.model_dump_json() == (
        '{"items":[{"key":"sample","value":"Fe-S","unit":null,"source":"file_header"},'
        '{"key":"temperature","value":295,"unit":"K","source":"file_header"}],'
        '"notes":[{"text":"n","source":"user","origin":null}]}'
    )


PUBLIC_TYPES: Final = (Metadata, MetaItem, Note, Condition)


def _untyped_parts(annotation: object, seen: set[type[BaseModel]]) -> list[str]:
    """Name every `Any` and every str-keyed mapping inside an annotation, at any depth.

    Type aliases are expanded, `Annotated` is read through to its type, `Literal` values are
    not types, and a model is searched field by field once.

    Args:
        annotation (object): A field annotation as pydantic stores it.
        seen (set[type[BaseModel]]): The models already searched; the walk adds to it.

    Returns:
        list[str]: ``"Any"`` or ``"mapping"`` once per occurrence, prefixed by the model and
            field for those found in a model.
    """
    if annotation is typing.Any:
        return ["Any"]
    if isinstance(annotation, TypeAliasType):
        return _untyped_parts(annotation.__value__, seen)
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        if annotation in seen:
            return []
        seen.add(annotation)
        return [
            f"{annotation.__name__}.{name}: {part}"
            for name, field in annotation.model_fields.items()
            for part in _untyped_parts(field.annotation, seen)
        ]
    origin = get_origin(annotation)
    if origin is Literal:
        return []
    args = get_args(annotation)[:1] if origin is Annotated else get_args(annotation)
    found = [part for arg in args for part in _untyped_parts(arg, seen)]
    mapping = origin if origin is not None else annotation
    if isinstance(mapping, type) and issubclass(mapping, Mapping):
        found.append("mapping")
    return found


def test_the_public_metadata_types_hold_no_any_and_no_str_keyed_dict() -> None:
    seen: set[type[BaseModel]] = set()
    found = [part for model in PUBLIC_TYPES for part in _untyped_parts(model, seen)]
    assert found == []
    assert set(PUBLIC_TYPES) <= seen


def test_the_untyped_walk_sees_any_and_mappings_at_any_depth() -> None:
    assert _untyped_parts(typing.Any, set()) == ["Any"]
    assert _untyped_parts(list[tuple[typing.Any, ...]], set()) == ["Any"]
    assert _untyped_parts(dict[str, int], set()) == ["mapping"]
    assert _untyped_parts(Mapping[str, int] | None, set()) == ["mapping"]
    assert _untyped_parts(dict, set()) == ["mapping"]
    assert _untyped_parts(Annotated[tuple[dict[str, int], ...], "meta"], set()) == ["mapping"]
    assert _untyped_parts(Literal["any"], set()) == []
    assert _untyped_parts(tuple[MetaItem, ...], set()) == []


def test_the_untyped_walk_expands_aliases_and_nested_models() -> None:
    type Table = dict[str, int]

    class Inner(BaseModel):
        table: Table

    class Outer(BaseModel):
        inner: tuple[Inner, ...]

    assert _untyped_parts(Outer, set()) == ["Outer.inner: Inner.table: mapping"]
