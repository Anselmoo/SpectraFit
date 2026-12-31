"""FrozenArray and the L0 to L3 tier documents."""

import copy
import json
import pickle
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, ValidationError

from spectrafit.project import arrays as arrays_module
from spectrafit.project.arrays import (
    FrozenArray,
    NullableArray,
    serialise_optional,
    serialise_optional_finite,
)
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import content_hash, content_hash_of_body
from spectrafit.project.metadata import Metadata, MetaItem, Note
from spectrafit.project.registry import REGISTRY
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import (
    DerivedTable,
    ModelledResult,
    OperationRef,
    ParameterValue,
    PreparedSignal,
    RawSignal,
    ResultRow,
    SourceFile,
    SubtractionRecord,
)
from spectrafit.schema import (
    Document,
    SchemaError,
    dump_body,
    dump_envelope,
    load_input,
    read_stored,
)
from spectrafit.schema.document import body_field, model_field, reinterprets

H0 = "sha256:" + "00" * 32
H1 = "sha256:" + "11" * 32
GOLDEN = Path(__file__).parent / "golden" / "project"
SOURCE = SourceFile(path="raw/a.dat", sha256=H1)
OPERATION = OperationRef(name="smooth", digest=H0)


class _Holder(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    data: FrozenArray


class _Nullable(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    data: NullableArray


def _raw(**changes: object) -> RawSignal:
    fields: dict[str, object] = {
        "axis": [1.0, 2.0, 3.0],
        "values": [4.0, 5.0, 6.0],
        "axis_unit": "eV",
        "value_unit": "a.u.",
        "source": SOURCE,
    }
    fields.update(changes)
    return RawSignal.model_validate(fields)


def _roundtrip(doc: Document) -> Document:
    raw = dump_envelope(doc)
    model = type(doc)
    stored = read_stored(model, raw, REGISTRY, content_hash(doc))
    assert dump_envelope(stored.document, stored.extensions, stored.stored_version, REGISTRY) == raw
    return stored.document


# ---------------------------------------------------------------- FrozenArray


def test_array_is_a_read_only_contiguous_float64_copy() -> None:
    source = np.arange(10, dtype=np.int32)[::2]
    data = _Holder(data=source).data
    assert data.dtype == np.float64
    assert data.flags.c_contiguous
    assert data.flags.writeable is False
    source[0] = 99
    assert data[0] == 0.0
    with pytest.raises(ValueError, match="read-only"):
        data[0] = 1.0


@pytest.mark.parametrize("value", [[1, 2.5, 3], (1.0, 2.0), np.array([1.0, 2.0])])
def test_array_accepts_lists_tuples_and_arrays(value: object) -> None:
    assert _Holder.model_validate({"data": value}).data.dtype == np.float64


def test_array_from_integers_of_a_json_read() -> None:
    data = _Holder.model_validate_json('{"data": [7000, 7001, 7002.5]}', strict=True).data
    assert data.tolist() == [7000.0, 7001.0, 7002.5]


def test_array_from_integers_beyond_int64() -> None:
    data = _Holder.model_validate_json('{"data": [100000000000000000000, 1]}', strict=True).data
    assert data.tolist() == [1e20, 1.0]


@pytest.mark.parametrize(
    "value",
    [
        "1.0",
        5.0,
        [[1.0, 2.0]],
        np.zeros((2, 2)),
        [True, 1.0],
        ["1.0", "2.0"],
        [None],
        {"a": 1.0},
        np.array(["a"]),
        np.array([1 + 1j]),
        np.array([True]),
        [10**400],
    ],
)
def test_array_rejects_other_shapes_and_kinds(value: object) -> None:
    with pytest.raises(ValidationError):
        _Holder.model_validate({"data": value})


@pytest.mark.parametrize(("bad", "name"), [(np.nan, "nan"), (np.inf, "inf"), (-np.inf, "-inf")])
def test_array_rejects_non_finite_naming_the_index(bad: float, name: str) -> None:
    with pytest.raises(ValidationError, match=rf"non-finite value {name} at index 2"):
        _Holder(data=np.array([1.0, 2.0, bad, 4.0]))


def test_array_serialises_to_floats_and_has_a_json_schema() -> None:
    holder = _Holder(data=[1.0, 2.5])
    assert json.loads(holder.model_dump_json()) == {"data": [1.0, 2.5]}
    schema = _Holder.model_json_schema()["properties"]["data"]
    assert schema == {"type": "array", "items": {"type": "number"}, "title": "Data"}


def test_array_cannot_be_made_writeable() -> None:
    data = _Holder(data=[1.0, 2.0]).data
    with pytest.raises(ValueError, match="WRITEABLE"):
        data.flags.writeable = True


def test_array_from_longdouble_becomes_float64() -> None:
    data = _Holder(data=np.array([1.5, 2.5], dtype=np.longdouble)).data
    assert data.dtype == np.float64
    assert all(type(item) is float for item in data.tolist())


def test_array_normalises_negative_zero() -> None:
    data = _Holder(data=[-0.0, 1.0]).data
    assert not np.signbit(data[0])


def test_array_accepts_numpy_scalars_in_lists() -> None:
    items = [np.int8(1), np.float32(2.5), np.uint64(3), 4, 5.5]
    assert _Holder(data=items).data.tolist() == [1.0, 2.5, 3.0, 4.0, 5.5]


@pytest.mark.parametrize(
    "value",
    [
        [np.True_, 1.0],
        np.ma.masked_array([1.0, 2.0], mask=[False, False]),
        np.ma.masked_array([1.0, 2.0], mask=[False, True]),
        np.ma.masked_array([1, 2]),
    ],
)
def test_array_rejects_bool_scalars_and_masked_arrays(value: object) -> None:
    with pytest.raises(ValidationError):
        _Holder.model_validate({"data": value})


def test_typing_alias_is_an_ndarray() -> None:
    annotated: npt.NDArray[np.float64] = _Holder(data=[1.0]).data
    assert isinstance(annotated, np.ndarray)


# ---------------------------------------------------------------- tiers


def test_raw_signal_is_frozen_and_arrays_read_only() -> None:
    signal = _raw()
    assert RawSignal.TIER == "L0"
    assert signal.axis.flags.writeable is False
    with pytest.raises(ValidationError):
        signal.axis_unit = "keV"  # ty: ignore[invalid-assignment]


def test_raw_signal_rejects_non_finite() -> None:
    with pytest.raises(ValidationError, match="index 1"):
        _raw(values=[1.0, np.nan, 3.0])


def test_signal_rejects_length_mismatch_and_short_signals() -> None:
    with pytest.raises(ValidationError, match="same length"):
        _raw(values=[1.0, 2.0])
    with pytest.raises(ValidationError, match="at least 2 points"):
        _raw(axis=[1.0], values=[1.0])


REJECTED_PATHS = [
    "/abs/a.dat",
    "../a.dat",
    "a/../b.dat",
    "a//b",
    "a/",
    "./a",
    "",
    "a\\b",
    "C:/a",
    "C:foo",
    "a/b:stream",
    "a\x00b",
    "a\nb",
    "a\tb",
    "a/ ",
    " a",
    "a/b.",
    "a/\u00a0",
    "\u202ea",
    "a\u200bb",
    "a\ue000b",
    "a\u2028b",
    "a\u2044b",
    "a\u2215b",
    "a\u29f8b",
    "a\uff0fb",
    "~/x",
    "con.txt",
    "CON",
    "a/Aux.tar.gz",
    "nul",
    "com1.dat",
    "x/LPT9.txt",
    "e\u0301.dat",
    "a\ud800b",
    "a\u0378b",
]
ACCEPTED_PATHS = [
    "data/scan_001.xdi",
    "\u00e9.dat",
    "a/b.c.d",
    "raw/2014/a b.dat",
    "~x/y",
    "console.txt",
    "com10.dat",
    "a/.hidden",
]


@pytest.mark.parametrize("path", REJECTED_PATHS)
def test_source_path_rejects_unsafe_paths(path: str) -> None:
    with pytest.raises(ValidationError):
        SourceFile(path=path, sha256=H1)


def test_source_path_names_the_nfc_form() -> None:
    with pytest.raises(ValidationError, match=r"NFC form is 'caf\u00e9\.dat'"):
        SourceFile(path="cafe\u0301.dat", sha256=H1)


@pytest.mark.parametrize("path", ACCEPTED_PATHS)
def test_source_path_accepts_portable_paths(path: str) -> None:
    assert SourceFile(path=path, sha256=H1).path == path


def test_hash_fields_must_be_sha256() -> None:
    with pytest.raises(ValidationError):
        SourceFile(path="a", sha256="md5:" + "0" * 32)
    with pytest.raises(ValidationError):
        OperationRef(name="x", digest="sha256:ABC")


def test_parent_rules_by_tier() -> None:
    with pytest.raises(ValidationError, match="at most 0"):
        _raw(parents=(H0,))
    base = {
        "axis": [1.0, 2.0],
        "values": [1.0, 2.0],
        "axis_unit": "eV",
        "value_unit": "a.u.",
        "operation": OPERATION,
    }
    with pytest.raises(ValidationError):
        PreparedSignal.model_validate(base)
    with pytest.raises(ValidationError, match="at least 1"):
        PreparedSignal.model_validate({**base, "parents": ()})
    assert PreparedSignal.model_validate({**base, "parents": (H0,)}).parents == (H0,)


def test_parent_rules_are_in_the_json_schema() -> None:
    raw = RawSignal.model_json_schema()
    assert raw["properties"]["parents"]["maxItems"] == 0
    assert "parents" not in raw["required"]
    prepared = PreparedSignal.model_json_schema()
    assert prepared["properties"]["parents"]["minItems"] == 1
    assert "parents" in prepared["required"]


def test_duplicate_parents_are_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate parents"):
        DerivedTable(parents=(H0, H1, H0), rows=(), operation=OPERATION)
    assert DerivedTable(parents=(H1, H0), rows=(), operation=OPERATION).parents == (H1, H0)


def test_tier_constants() -> None:
    assert [m.TIER for m in (RawSignal, PreparedSignal, ModelledResult, DerivedTable)] == [
        "L0",
        "L1",
        "L2",
        "L3",
    ]


def test_parameter_names_are_unique() -> None:
    first = ParameterValue(name="center", value=1.0, unit="eV")
    with pytest.raises(ValidationError, match="duplicate"):
        ModelledResult(parents=(H0,), parameters=(first, first), operation=OPERATION)
    with pytest.raises(ValidationError):
        ModelledResult(parents=(H0,), parameters=(), operation=OPERATION)


def test_sigma_is_non_negative_and_values_finite() -> None:
    with pytest.raises(ValidationError):
        ParameterValue(name="c", value=1.0, sigma=-0.1, unit="eV")
    with pytest.raises(ValidationError):
        ParameterValue(name="c", value=float("nan"), unit="eV")
    with pytest.raises(ValidationError):
        ResultRow(
            quantity="q", value=1.0, sigma=float("inf"), unit="eV", status="ok", provenance=H0
        )


def test_scalars_normalise_negative_zero() -> None:
    parameter = ParameterValue(name="c", value=-0.0, sigma=-0.0, unit="eV")
    row = ResultRow(quantity="q", value=-0.0, sigma=-0.0, unit="eV", status="ok", provenance=H0)
    for number in (parameter.value, parameter.sigma, row.value, row.sigma):
        assert number is not None
        assert not np.signbit(number)
    assert ParameterValue(name="c", value=1.0, unit="eV").sigma is None


def test_result_row_status_is_closed() -> None:
    with pytest.raises(ValidationError):
        ResultRow.model_validate(
            {"quantity": "q", "value": 1.0, "unit": "", "status": "maybe", "provenance": H0}
        )


def test_documents_compare_and_hash_by_content() -> None:
    assert _raw() == _raw()
    assert hash(_raw()) == hash(_raw())
    assert hash(_raw()) != hash(_raw(values=[4.0, 5.0, 7.0]))
    assert _raw() != _raw(values=[4.0, 5.0, 7.0])
    assert _raw() != "not a document"
    assert len({_raw(), _raw()}) == 1


def _copies[D: RawSignal | PreparedSignal](doc: D) -> list[D]:
    return [
        doc,
        pickle.loads(pickle.dumps(doc)),  # noqa: S301  # our own document, in-process
        copy.deepcopy(doc),
        copy.copy(doc),
        doc.model_copy(deep=True),
        doc.model_copy(update={"axis_unit": "keV"}),
    ]


def test_arrays_stay_frozen_across_copies() -> None:
    original = _raw()
    for doc in _copies(original):
        assert isinstance(doc, RawSignal)
        for array in (doc.axis, doc.values):
            assert array.flags.writeable is False
            with pytest.raises(ValueError, match="WRITEABLE"):
                array.flags.writeable = True
    for doc in _copies(original)[1:3] + _copies(original)[4:5]:
        assert doc == original
        assert doc.axis is not original.axis


def test_pickle_revalidates_and_keeps_the_tier() -> None:
    prepared = PreparedSignal(
        parents=(H0,),
        axis=[1.0, 2.0],
        values=[3.0, 4.0],
        axis_unit="eV",
        value_unit="a.u.",
        operation=OPERATION,
    )
    restored = pickle.loads(pickle.dumps(prepared))  # noqa: S301
    assert restored == prepared
    assert restored.axis.flags.writeable is False
    copied = copy.deepcopy(prepared)
    assert isinstance(copied, PreparedSignal)
    assert copied == prepared
    assert copied.axis is not prepared.axis
    assert copied.axis.flags.writeable is False
    assert hash(copied) == hash(prepared)


def test_lineage_survives_passing_the_object_between_cells(tmp_path: Path) -> None:
    """Parents, operation and content id travel with the object, not with a cell.

    A cell hands the object on by reference, by copy, by pickle (a worker or a restarted
    kernel) or through the store; each keeps the lineage and the content id.
    """
    prepared = PreparedSignal(
        parents=(H1,),
        axis=[1.0, 2.0, 3.0],
        values=[3.0, 4.0, 5.0],
        axis_unit="eV",
        value_unit="a.u.",
        operation=OPERATION,
    )
    store = ObjectStore(root=tmp_path / "store")
    content_id = store.put(prepared)
    # the last copy of `_copies` changes a unit on purpose, so it is left out
    handed_on = (
        *_copies(prepared)[:-1],
        store.get(PreparedSignal, content_id, REGISTRY).document,
    )
    for received in handed_on:
        assert isinstance(received, PreparedSignal)
        assert received.parents == (H1,)
        assert received.operation == OPERATION
        assert content_hash(received) == content_id


def test_unknown_input_field_is_rejected() -> None:
    with pytest.raises(SchemaError) as caught:
        load_input(
            RawSignal,
            {
                "axis": [1.0, 2.0],
                "values": [1.0, 2.0],
                "axis_unit": "eV",
                "value_unit": "a.u.",
                "source": {"path": "a", "sha256": H1},
                "colour": "red",
            },
        )
    assert str(caught.value) == (
        f"raw_signal input for code version {RawSignal.SCHEMA_VERSION}: colour: "
        "Extra inputs are not permitted. "
        "Next step: check the document against the schema of its doc_type."
    )


def test_every_tier_round_trips_through_the_store() -> None:
    derived = DerivedTable(
        parents=(H0,),
        rows=(
            ResultRow(
                quantity="edge", value=7112.0, sigma=0.05, unit="eV", status="ok", provenance=H0
            ),
        ),
        operation=OPERATION,
    )
    modelled = ModelledResult(
        parents=(H0,),
        parameters=(ParameterValue(name="center", value=7112.0, sigma=None, unit="eV"),),
        operation=OPERATION,
    )
    prepared = PreparedSignal(
        parents=(H0,),
        axis=[1.0, 2.0],
        values=[3.0, 4.0],
        axis_unit="eV",
        value_unit="a.u.",
        operation=OPERATION,
    )
    for doc in (_raw(), prepared, modelled, derived):
        assert _roundtrip(doc) == doc


def test_whole_valued_floats_round_trip_byte_identically() -> None:
    signal = _raw(axis=[7000.0, 7001.0, 7002.5])
    raw = dump_envelope(signal)
    assert b"[7000,7001,7002.5]" in raw
    stored = read_stored(RawSignal, raw, REGISTRY, content_hash(signal))
    assert stored.document.axis.tolist() == [7000.0, 7001.0, 7002.5]
    assert dump_envelope(stored.document) == raw


@given(
    st.lists(
        st.floats(allow_nan=False, allow_infinity=False, min_value=-1e300, max_value=1e300),
        min_size=2,
        max_size=40,
    )
)
def test_any_finite_axis_round_trips_bit_identically(values: list[float]) -> None:
    signal = _raw(axis=values, values=values)
    raw = dump_envelope(signal)
    stored = read_stored(RawSignal, raw, REGISTRY, content_hash(signal))
    assert dump_envelope(stored.document, stored.extensions, stored.stored_version, REGISTRY) == raw
    assert content_hash(stored.document) == content_hash(signal)
    assert stored.document.axis.tobytes() == signal.axis.tobytes()


# ---------------------------------------------------------------- mutation-only cases
# Refusal messages are part of the contract, so each is pinned in full
# (a partial `match` would also accept a mangled text).


def _array_error(value: object) -> str:
    with pytest.raises(ValidationError) as caught:
        _Holder.model_validate({"data": value})
    return caught.value.errors()[0]["msg"]


def _path_error(path: str) -> str:
    with pytest.raises(ValidationError) as caught:
        SourceFile(path=path, sha256=H1)
    return caught.value.errors()[0]["msg"]


def test_masked_array_message() -> None:
    assert _array_error(np.ma.masked_array([1.0, 2.0])) == (
        "Value error, masked arrays are not accepted; fill or drop the masked values first"
    )


def test_complex_array_message_names_the_dtype() -> None:
    assert _array_error(np.array([1 + 1j])) == (
        "Value error, expected an array of real numbers, got dtype complex128"
    )


def test_non_number_item_message_names_index_and_type() -> None:
    assert _array_error([1.0, "x"]) == "Value error, expected a number at index 1, got str"
    assert _array_error([1.0, 2.0, None]) == (
        "Value error, expected a number at index 2, got NoneType"
    )


def test_non_sequence_message_names_the_type() -> None:
    expected = "Value error, expected a list of numbers or a NumPy array, got "
    assert _array_error("1.0") == expected + "str"
    assert _array_error(5.0) == expected + "float"


def test_wrong_dimension_message_names_the_count() -> None:
    assert _array_error(np.zeros((2, 2))) == (
        "Value error, expected a one-dimensional array, got 2 dimensions"
    )
    assert _array_error(np.array(1.0)) == (
        "Value error, expected a one-dimensional array, got 0 dimensions"
    )


def test_overflow_message_carries_the_numpy_reason() -> None:
    message = _array_error([10**400])
    assert message.startswith("Value error, a number is too large for float64: ")
    assert message != "Value error, a number is too large for float64: "


def test_as_float64_never_returns_its_input() -> None:
    # Even for a float64 array that needs no conversion: the contract is a fresh copy.
    source = np.array([1.0, 2.0])
    copied = arrays_module._as_float64(source)  # noqa: SLF001
    assert copied is not source
    assert not np.shares_memory(copied, source)
    assert copied.flags.c_contiguous


def test_empty_segment_dot_and_dotdot_messages() -> None:
    assert _path_error("a//b") == "Value error, path 'a//b': segment '' is empty, '.' or '..'"
    assert _path_error("a/./b") == "Value error, path 'a/./b': segment '.' is empty, '.' or '..'"
    assert _path_error("a/../b") == (
        "Value error, path 'a/../b': segment '..' is empty, '.' or '..'"
    )


def test_segment_whitespace_dot_and_device_name_messages() -> None:
    assert _path_error("a/ b") == (
        "Value error, path 'a/ b': segment ' b' has leading or trailing whitespace"
    )
    assert _path_error("a/b.") == "Value error, path 'a/b.': segment 'b.' ends in a dot"
    assert _path_error("a/con.txt") == (
        "Value error, path 'a/con.txt': segment 'con.txt' is a reserved Windows device name"
    )


def test_path_level_messages() -> None:
    assert _path_error("/abs/a.dat") == (
        "Value error, path '/abs/a.dat' must be project-relative, not absolute"
    )
    assert _path_error("a:b") == "Value error, path 'a:b' contains ':' (U+003A), not allowed"
    assert _path_error("a\u0007b") == (
        "Value error, path 'a\\x07b' contains '\\x07' (U+0007), not allowed"
    )
    assert _path_error("~/x") == "Value error, path '~/x' must not start with '~' (home directory)"
    assert _path_error("cafe\u0301.dat") == (
        "Value error, path 'cafe\u0301.dat' is not Unicode NFC; the NFC form is 'caf\u00e9.dat'"
    )


def test_a_huge_path_is_echoed_bounded() -> None:
    path = "a" * 10_000 + ":"
    assert _path_error(path) == (
        "Value error, path '" + "a" * 79 + "\u2026 (10001 characters) contains ':' (U+003A), "
        "not allowed"
    )


# ---------------------------------------------------------------- nullable arrays


def test_nullable_array_reads_null_and_nan_as_nan_and_writes_null() -> None:
    held = _Nullable.model_validate_json('{"data": [1, null, 2.5]}', strict=True)
    assert np.isnan(held.data).tolist() == [False, True, False]
    assert held.data.flags.writeable is False
    assert _Nullable(data=np.array([1.0, np.nan])).model_dump(mode="json") == {"data": [1.0, None]}
    assert _Nullable(data=[None, 3]).data.dtype == np.float64


@pytest.mark.parametrize(("bad", "name"), [(np.inf, "inf"), (-np.inf, "-inf")])
def test_nullable_array_refuses_infinity_naming_the_index(bad: float, name: str) -> None:
    with pytest.raises(
        ValidationError, match=rf"infinite value {name} at index 1; mask the point instead"
    ):
        _Nullable(data=np.array([1.0, bad, np.nan]))


@pytest.mark.parametrize("value", [["a"], [True], [[None]], "x", [1.0, None, "2"]])
def test_nullable_array_refuses_other_items(value: object) -> None:
    with pytest.raises(ValidationError):
        _Nullable.model_validate({"data": value})


def test_nullable_array_keeps_frozen_array_strict() -> None:
    with pytest.raises(ValidationError, match="expected a number at index 1, got NoneType"):
        _Holder.model_validate({"data": [1.0, None]})
    with pytest.raises(ValidationError, match="non-finite value nan at index 0"):
        _Holder(data=np.array([np.nan]))


def test_nullable_array_json_schema_is_a_type_list_not_a_union() -> None:
    schema = _Nullable.model_json_schema()["properties"]["data"]
    assert schema["items"] == {"type": ["number", "null"]}
    assert "anyOf" not in schema


def test_the_stored_raw_sigma_schema_admits_no_null_point() -> None:
    # The model refuses a null sigma point, so the schema on disk must refuse it too.
    stored = RawSignal.model_json_schema(mode="serialization")
    ref = stored["properties"]["sigma"]["anyOf"][0]["$ref"].rsplit("/", 1)[-1]
    assert stored["$defs"][ref]["items"] == {"type": "number"}


def test_an_optional_array_is_left_out_when_none_and_written_when_set() -> None:
    # exclude_defaults compares a field with its default, which an array cannot answer.
    bare = _prepared().model_dump(mode="json", exclude_defaults=True)
    assert "sigma" not in bare
    assert "birge" not in bare
    full = _prepared(sigma=[1.0, 2.0, 3.0], n_contrib=(2, 2, 2), birge=[1.0, 1.5, 0.5]).model_dump(
        mode="json", exclude_defaults=True
    )
    assert full["sigma"] == [1.0, 2.0, 3.0]
    assert full["birge"] == [1.0, 1.5, 0.5]


@given(
    st.lists(
        st.one_of(st.none(), st.floats(allow_nan=True, allow_infinity=False, width=64)),
        min_size=1,
        max_size=30,
    )
)
def test_nullable_array_round_trips_through_json_bit_for_bit(items: list[float | None]) -> None:
    held = _Nullable(data=items)
    again = _Nullable.model_validate_json(held.model_dump_json(), strict=True)
    assert np.array_equal(again.data, held.data, equal_nan=True)


# ---------------------------------------------------------------- sigma, mask, metadata


def _prepared(**changes: object) -> PreparedSignal:
    fields: dict[str, object] = {
        "parents": (H0,),
        "axis": [1.0, 2.0, 3.0],
        "values": [4.0, 5.0, 6.0],
        "axis_unit": "eV",
        "value_unit": "a.u.",
        "operation": OPERATION,
    }
    fields.update(changes)
    return PreparedSignal.model_validate(fields)


META = Metadata.of(
    items=(
        MetaItem(key="sample", value="Fe-S", source="file_header"),
        MetaItem(key="temperature[*]", value="295.0, 300.0", unit="K", source="reader_derived"),
    ),
    notes=(Note(text="beam dump at scan 3", source="file_note", origin=H1),),
)
FULL_PREPARED = (
    b'{"body":{"axis":[1,2,3,4],"axis_unit":"eV","birge":[1.5,null,0.5,null],'
    b'"conditions":[{"name":"temperature","sigma":0.5,"unit":"K","value":295}],'
    b'"masked":[1],"metadata":{"items":[{"key":"sample","source":"file_header","value":"Fe-S"},'
    b'{"key":"temperature[*]","source":"reader_derived","unit":"K","value":"295.0, 300.0"}],'
    b'"notes":[{"origin":"sha256:' + b"11" * 32 + b'","source":"file_note",'
    b'"text":"beam dump at scan 3"}]},"n_contrib":[2,0,2,1],'
    b'"operation":{"digest":"sha256:' + b"00" * 32 + b'","name":"merge"},'
    b'"parents":["sha256:' + b"00" * 32 + b'","sha256:' + b"11" * 32 + b'"],'
    b'"sigma":[0.5,null,0.5,0.25],"value_unit":"a.u.","values":[4,null,6,7]},'
    b'"doc_type":"prepared_signal","schema_version":"1-2-0"}'
)
FULL_PREPARED_ID = "sha256:c0c1f882d796b018f60c56cceefed5e6f9e96db704eef76c8a82be156bc08151"
# the same signal with the correlated-sigma flag: one more key, between sigma and value_unit
FULL_PREPARED_CORRELATED = FULL_PREPARED.replace(
    b'"sigma":[0.5,null,0.5,0.25],', b'"sigma":[0.5,null,0.5,0.25],"sigma_correlated":true,'
)
FULL_PREPARED_CORRELATED_ID = (
    "sha256:ec5d92d809d8cfb66a87d5fd0ebc51b50adaff1a2ee0529a43d1f58a625ab7b2"
)
FULL_RAW = (
    b'{"body":{"axis":[1,2,3],"axis_unit":"eV","metadata":{"items":[{"key":"sample",'
    b'"source":"file_header","value":"Fe-S"},{"key":"temperature[*]","source":"reader_derived",'
    b'"unit":"K","value":"295.0, 300.0"}],"notes":[{"origin":"sha256:' + b"11" * 32 + b'",'
    b'"source":"file_note","text":"beam dump at scan 3"}]},"sigma":[0.5,0.5,0.25],'
    b'"source":{"path":"raw/a.dat","sha256":"sha256:' + b"11" * 32 + b'"},'
    b'"value_unit":"a.u.","values":[4,5,6]},"doc_type":"raw_signal","schema_version":"1-1-0"}'
)
FULL_RAW_ID = "sha256:a2de9d5456b45f5923061a1be5b79297821ca6525c653eab52da6d4239dd9363"


def _full_prepared() -> PreparedSignal:
    return PreparedSignal(
        parents=(H0, H1),
        axis=[1.0, 2.0, 3.0, 4.0],
        values=[4.0, None, 6.0, 7.0],
        axis_unit="eV",
        value_unit="a.u.",
        operation=OperationRef(name="merge", digest=H0),
        sigma=[0.5, None, 0.5, 0.25],
        masked=(1,),
        n_contrib=(2, 0, 2, 1),
        birge=[1.5, None, 0.5, None],
        conditions=(Condition(name="temperature", value=295.0, sigma=0.5, unit="K"),),
        metadata=META,
    )


def test_a_full_field_prepared_signal_has_a_pinned_envelope_and_id() -> None:
    signal = _full_prepared()
    assert dump_envelope(signal) == FULL_PREPARED
    assert content_hash(signal) == FULL_PREPARED_ID
    assert _roundtrip(signal) == signal


def test_the_correlated_sigma_flag_is_stored_only_when_true_and_old_ids_stay() -> None:
    signal = _full_prepared().model_copy(update={"sigma_correlated": True})
    assert dump_envelope(signal) == FULL_PREPARED_CORRELATED
    assert content_hash(signal) == FULL_PREPARED_CORRELATED_ID
    assert FULL_PREPARED_CORRELATED_ID != FULL_PREPARED_ID
    assert _roundtrip(signal) == signal
    assert b"sigma_correlated" not in dump_envelope(_full_prepared())


def test_a_full_field_raw_signal_has_a_pinned_envelope_and_id() -> None:
    signal = _raw(sigma=[0.5, 0.5, 0.25], metadata=META)
    assert dump_envelope(signal) == FULL_RAW
    assert content_hash(signal) == FULL_RAW_ID
    assert _roundtrip(signal) == signal


def test_a_declared_static_subtraction_is_raw_content_and_absent_when_undeclared() -> None:
    """The declaration joins the raw body and id; none leaves bytes and id as before."""
    declaration = SubtractionRecord(method="shirley", program="Quillfit", version="2.3")
    signal = _raw(sigma=[0.5, 0.5, 0.25], metadata=META)
    declared = signal.model_copy(update={"static_subtraction": declaration})
    envelope = dump_envelope(declared)
    assert b'"static_subtraction":{"method":"shirley","program":"Quillfit","version":"2.3"}' in (
        envelope
    )
    assert content_hash(declared) != FULL_RAW_ID
    assert _roundtrip(declared) == declared
    assert b"static_subtraction" not in dump_envelope(signal)
    with pytest.raises(ValidationError):
        SubtractionRecord.model_validate({"method": "by_hand", "program": "x", "version": "1"})
    with pytest.raises(ValidationError):
        SubtractionRecord(method="snip", program="", version="1")


def test_schema_versions_of_the_signal_fields() -> None:
    # mask and n_contrib change how existing fields are read, so they are a REVISION
    # and a unit that may no longer be empty is a tighter bound, a REVISION too
    assert str(RawSignal.SCHEMA_VERSION) == "1-1-0"
    assert str(PreparedSignal.SCHEMA_VERSION) == "1-2-0"


def test_the_fields_that_change_how_values_are_read_declare_it_in_the_schema() -> None:
    properties = PreparedSignal.model_json_schema()["properties"]
    marked = {
        name: schema["x-reinterprets"]
        for name, schema in properties.items()
        if "x-reinterprets" in schema
    }
    assert marked == {
        "masked": ["/properties/body/properties/values", "/properties/body/properties/sigma"],
        "n_contrib": ["/properties/body/properties/values", "/properties/body/properties/sigma"],
        "sigma_correlated": ["/properties/body/properties/sigma"],
    }
    named = {pointer.rpartition("/")[2] for names in marked.values() for pointer in names}
    assert named <= set(properties)


def test_the_reinterprets_marker_is_the_x_reinterprets_key_with_the_pointers_in_order() -> None:
    assert reinterprets(body_field("values"), model_field("Point", "sigma")) == {
        "x-reinterprets": ["/properties/body/properties/values", "/$defs/Point/properties/sigma"]
    }
    assert reinterprets() == {"x-reinterprets": []}


@pytest.mark.parametrize("doc_type", ["raw_signal", "prepared_signal"])
def test_a_stored_body_without_the_new_fields_keeps_its_id_and_reads(doc_type: str) -> None:
    raw = (GOLDEN / f"{doc_type}.json").read_bytes()
    model = REGISTRY.model_for(doc_type)
    old_body = json.loads(raw)["body"]
    content_id = content_hash_of_body(doc_type, model.SCHEMA_VERSION.model, old_body)
    stored = read_stored(model, raw, REGISTRY, content_id)
    assert str(stored.stored_version) == "1-0-0"
    assert content_hash(stored.document) == content_id
    assert dump_body(stored.document) == old_body
    document = stored.document
    assert isinstance(document, RawSignal | PreparedSignal)
    assert document.sigma is None
    assert document.metadata == Metadata()
    if isinstance(document, PreparedSignal):
        assert (document.masked, document.n_contrib, document.birge) == ((), (), None)


def test_defaults_are_left_out_of_the_stored_body() -> None:
    plain = json.loads(dump_envelope(_prepared()))["body"]
    assert set(plain) == {"axis", "axis_unit", "operation", "parents", "value_unit", "values"}
    raw = json.loads(dump_envelope(_raw()))["body"]
    assert set(raw) == {"axis", "axis_unit", "source", "value_unit", "values"}


# --- raw sigma


def test_raw_sigma_is_a_positive_finite_array_of_the_same_length() -> None:
    sigma = _raw(sigma=[0.1, 0.2, 0.3]).sigma
    assert sigma is not None
    assert sigma.tolist() == [0.1, 0.2, 0.3]
    with pytest.raises(ValidationError, match=r"sigma must be positive, got 0.0 at index 1"):
        _raw(sigma=[0.1, 0.0, 0.3])
    with pytest.raises(ValidationError, match=r"sigma must be positive, got -1.0 at index 0"):
        _raw(sigma=[-1.0, 0.2, 0.3])
    with pytest.raises(ValidationError, match="sigma must have one entry per point, got 2 for 3"):
        _raw(sigma=[0.1, 0.2])
    with pytest.raises(ValidationError, match="non-finite value nan at index 2"):
        _raw(sigma=[0.1, 0.2, float("nan")])


def test_raw_sigma_is_frozen_and_survives_copies() -> None:
    signal = _raw(sigma=[0.1, 0.2, 0.3])
    for doc in (pickle.loads(pickle.dumps(signal)), copy.deepcopy(signal)):  # noqa: S301
        assert doc == signal
        assert doc.sigma is not None
        assert doc.sigma.flags.writeable is False


# --- prepared values, sigma and mask


def test_a_masked_point_may_have_no_value_and_no_sigma() -> None:
    signal = _prepared(values=[4.0, None, 6.0], sigma=[1.0, None, 1.0], masked=(1,))
    assert np.isnan(signal.values[1])
    assert signal.masked == (1,)
    assert _roundtrip(signal) == signal
    assert content_hash(signal) == content_hash(copy.deepcopy(signal))


def test_null_outside_the_mask_is_refused() -> None:
    with pytest.raises(ValidationError, match=r"values is null at unmasked index 1"):
        _prepared(values=[4.0, None, 6.0])
    with pytest.raises(ValidationError, match=r"values is null at unmasked index 0"):
        _prepared(values=[None, None, 6.0], masked=(1,))
    with pytest.raises(ValidationError, match=r"sigma is null at unmasked index 2"):
        _prepared(sigma=[1.0, 1.0, None])


def test_infinity_in_a_prepared_signal_is_refused_even_when_masked() -> None:
    with pytest.raises(ValidationError, match="infinite value inf at index 1"):
        _prepared(values=[4.0, float("inf"), 6.0], masked=(1,))
    with pytest.raises(ValidationError, match="infinite value -inf at index 1"):
        _prepared(sigma=[1.0, -float("inf"), 1.0], masked=(1,))


def test_prepared_sigma_is_positive_and_one_per_point() -> None:
    with pytest.raises(ValidationError, match=r"sigma must be positive, got 0.0 at index 1"):
        _prepared(sigma=[1.0, 0.0, 1.0], masked=(1,))
    with pytest.raises(ValidationError, match="sigma must have one entry per point, got 2 for 3"):
        _prepared(sigma=[1.0, 1.0])


@pytest.mark.parametrize(
    ("masked", "message"),
    [
        ((2, 1), "masked must be ascending and without repeats"),
        ((1, 1), "masked must be ascending and without repeats"),
        ((3,), "masked index 3 is out of range for 3 points"),
        ((-1,), "greater than or equal to 0"),
    ],
)
def test_a_bad_masked_tuple_is_refused(masked: tuple[int, ...], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _prepared(masked=masked)


def test_masked_points_keep_their_values() -> None:
    signal = _prepared(masked=(0, 2))
    assert signal.values.tolist() == [4.0, 5.0, 6.0]


# --- contributions and Birge ratio


def test_zero_contributions_need_a_mask() -> None:
    with pytest.raises(ValidationError, match="n_contrib is 0 at unmasked index 1; mask the point"):
        _prepared(n_contrib=(1, 0, 1))
    assert _prepared(n_contrib=(1, 0, 1), masked=(1,)).n_contrib == (1, 0, 1)


def test_n_contrib_is_empty_or_one_per_point_and_not_negative() -> None:
    with pytest.raises(
        ValidationError,
        match=(
            r"Value error, n_contrib must be empty or have one entry per point, "
            r"got 2 for 3 points \["
        ),
    ):
        _prepared(n_contrib=(1, 1))
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        _prepared(n_contrib=(1, -1, 1))


def test_birge_needs_n_contrib_and_is_null_below_two_contributions() -> None:
    with pytest.raises(
        ValidationError, match=r"Value error, birge is only stored together with n_contrib \["
    ):
        _prepared(birge=[None, None, None])
    with pytest.raises(ValidationError, match="birge must have one entry per point, got 2 for 3"):
        _prepared(n_contrib=(2, 2, 2), birge=[1.0, 1.0])
    with pytest.raises(ValidationError, match="where fewer than 2 scans contributed, at index 2"):
        _prepared(n_contrib=(2, 2, 1), birge=[1.0, 1.0, 1.0])
    with pytest.raises(ValidationError, match="birge must not be negative, at index 1"):
        _prepared(n_contrib=(2, 2, 2), birge=[1.0, -1.0, 1.0])
    ok = _prepared(n_contrib=(2, 2, 1), birge=[1.0, 0.0, None])
    assert ok.birge is not None
    assert np.isnan(ok.birge[2])


# --- conditions and metadata


def test_conditions_and_metadata_are_stored_with_a_signal() -> None:
    cond = Condition(name="temperature", value=295.0, sigma=0.5, unit="K")
    assert _prepared(conditions=(cond,), metadata=META).conditions == (cond,)
    with pytest.raises(ValidationError, match="duplicate condition names"):
        _prepared(conditions=(cond, cond))
    assert _raw(metadata=META).metadata == META


def test_metadata_makes_signals_differ_and_changes_the_id() -> None:
    assert _raw(metadata=META) != _raw()
    assert content_hash(_raw(metadata=META)) != content_hash(_raw())
    note_only = Metadata(notes=(Note(text="x", source="user"),))
    assert content_hash(_raw(metadata=note_only)) != content_hash(_raw(metadata=META))


def test_copies_of_a_signal_with_nulls_and_new_fields_stay_equal() -> None:
    signal = _full_prepared()
    for doc in (pickle.loads(pickle.dumps(signal)), copy.deepcopy(signal)):  # noqa: S301
        assert doc == signal
        assert hash(doc) == hash(signal)
        assert doc.values.flags.writeable is False
        assert doc.sigma is not None
        assert doc.sigma.flags.writeable is False


def test_the_array_models_table_has_not_grown() -> None:
    # Arrays stay top level in the two signal tiers; no other model holds one.
    for model in (Metadata, MetaItem, Note, OperationRef):
        assert model.model_config.get("arbitrary_types_allowed") is not True


def test_a_nullable_array_normalises_negative_zero() -> None:
    held = _Nullable(data=[-0.0, 1.0, np.nan])
    assert not np.signbit(held.data[0])


def test_serialise_optional_gives_none_for_no_array() -> None:
    assert serialise_optional(None) is None
    assert serialise_optional(np.array([1.0, np.nan])) == [1.0, None]
    assert serialise_optional_finite(None) is None
    assert serialise_optional_finite(np.array([1.0, 2.5])) == [1.0, 2.5]


def test_the_sigma_fields_of_a_parameter_name_the_fields_they_reread() -> None:
    """An older reader must know that a later field changes what value and sigma mean."""
    properties = ParameterValue.model_json_schema()["properties"]
    declared = {
        name: body["x-reinterprets"]
        for name, body in properties.items()
        if "x-reinterprets" in body
    }
    value = "/$defs/ParameterValue/properties/value"
    sigma = "/$defs/ParameterValue/properties/sigma"
    assert declared == {
        "sigma_withheld": [sigma],
        "conditional_on": [sigma],
        "prior": [value, sigma],
    }
