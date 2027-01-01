"""Canonical JSON: RFC 8785 vectors, domain errors and the writer/reader round trip."""

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import JsonValue

from spectrafit.schema import SchemaError, canonical_json, parse_json

_SAFE = 2**53 - 1

_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-_SAFE, max_value=_SAFE),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(),
)
_json_values: st.SearchStrategy[JsonValue] = st.recursive(
    _scalars,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(st.text(), children, max_size=4),
    ),
    max_leaves=12,
)


def test_keys_are_sorted_and_output_is_utf8_without_whitespace() -> None:
    micro = "\u00b5"  # MICRO SIGN, two bytes in UTF-8
    assert canonical_json({"b": 1, "a": [1.5, micro]}) == f'{{"a":[1.5,"{micro}"],"b":1}}'.encode()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1e-7, b"1e-7"),
        (1e21, b"1e+21"),
        (-0.0, b"0"),
        (333333333.3333333, b"333333333.3333333"),
    ],
)
def test_number_vectors_of_rfc_8785_section_3_2_2_3(value: float, expected: bytes) -> None:
    assert canonical_json(value) == expected


WRITE_NEXT = (
    "Next step: write only finite floats, integers within plus or minus (2^53 - 1) and "
    "valid Unicode."
)
READ_NEXT = "Next step: pass UTF-8 JSON with unique keys and finite numbers."


def test_integers_outside_the_double_safe_range_raise() -> None:
    with pytest.raises(SchemaError, match=str(2**53)):
        canonical_json(2**53)
    with pytest.raises(SchemaError, match=str(-(2**53))) as caught:
        canonical_json(-(2**53))
    assert str(caught.value) == (
        "value cannot be written as canonical JSON: -9007199254740992 exceeds safe integer "
        f"domain for JSON floats. {WRITE_NEXT}"
    )
    assert canonical_json(2**53 - 1) == b"9007199254740991"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_raise(value: float) -> None:
    with pytest.raises(SchemaError, match="not representable") as caught:
        canonical_json(value)
    assert str(caught.value) == (
        f"value cannot be written as canonical JSON: {value} is not representable in JCS. "
        f"{WRITE_NEXT}"
    )


@pytest.mark.parametrize(
    ("value", "cause"),
    [
        ({"a": "\ud800"}, "input contains non-UTF-8 codepoints"),
        (
            {"\ud800": 1},
            (
                "'utf-16-be' codec can't encode character '\\ud800' in position 0: "
                "surrogates not allowed"
            ),
        ),
    ],
)
def test_a_lone_surrogate_in_a_value_or_a_key_cannot_be_written(
    value: JsonValue, cause: str
) -> None:
    with pytest.raises(SchemaError) as caught:
        canonical_json(value)
    assert isinstance(caught.value.__cause__, ValueError)
    assert str(caught.value) == f"value cannot be written as canonical JSON: {cause}. {WRITE_NEXT}"


def test_parse_json_reads_large_whole_floats_back_as_floats() -> None:
    parsed = parse_json(canonical_json(1e20))
    assert parsed == 1e20
    assert isinstance(parsed, float)


def test_parse_json_keeps_safe_integers_as_int() -> None:
    parsed = parse_json(b"9007199254740991")
    assert parsed == 2**53 - 1
    assert isinstance(parsed, int)
    negative = parse_json(b"-9007199254740991")
    assert negative == -(2**53 - 1)
    assert isinstance(negative, int)


def test_parse_json_turns_unsafe_integers_into_floats() -> None:
    parsed = parse_json(b"9007199254740992")
    assert parsed == 2.0**53
    assert isinstance(parsed, float)


def test_parse_json_reads_whole_valued_floats_back_as_int() -> None:
    parsed = parse_json(canonical_json(7000.0))
    assert parsed == 7000
    assert isinstance(parsed, int)


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (b"[NaN]", "NaN"),
        (b"[Infinity]", "Infinity"),
        (b"[-Infinity]", "-Infinity"),
        (b'{"a":1,"a":2}', "'a'"),
        (b'{"x":{"k":1,"k":1}}', "'k'"),
        ("[1]".encode("utf-16"), "utf-8"),
        ("[1]".encode("utf-32"), "utf-8"),
        (b"[1,", "Expecting"),
    ],
)
def test_parse_json_fails_early_on_input_a_stored_document_never_holds(
    data: bytes, match: str
) -> None:
    with pytest.raises(SchemaError, match=match) as caught:
        parse_json(data)
    assert str(caught.value).endswith(f". {READ_NEXT}")
    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize(
    ("data", "problem"),
    [
        (b"[NaN]", "NaN is not JSON and never appears in a stored document"),
        (b'{"a":1,"a":2}', "duplicate key 'a' in stored JSON object"),
        (b"[1,", "Expecting value: line 1 column 4 (char 3)"),
        (b"\xff", "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte"),
    ],
)
def test_parse_json_messages_are_exact(data: bytes, problem: str) -> None:
    with pytest.raises(SchemaError) as caught:
        parse_json(data)
    assert str(caught.value) == f"{problem}. {READ_NEXT}"


def test_parse_json_reads_ordinary_json_like_json_loads() -> None:
    text = b'{"a": [1, 2.5, "x", null, true], "b": {"c": -3}}'
    assert parse_json(text) == json.loads(text)


@given(_json_values)
def test_round_trip_through_canonical_form(value: JsonValue) -> None:
    encoded = canonical_json(value)
    decoded = parse_json(encoded)
    assert decoded == value
    assert canonical_json(decoded) == encoded


def test_parse_json_reports_deep_nesting_as_value_error() -> None:
    with pytest.raises(SchemaError, match="nested too deeply") as caught:
        parse_json(b"[" * 100_000)
    assert isinstance(caught.value.__cause__, RecursionError)


def test_deep_nesting_message_is_exact() -> None:
    # the message is part of the contract; `match` would accept a mangled text.
    with pytest.raises(ValueError, match="nested too deeply") as caught:
        parse_json(b"[" * 100_000)
    assert str(caught.value) == "JSON nested too deeply. Next step: nest the value less deeply."


@pytest.mark.parametrize(
    "data",
    [
        b"1e999",
        b"-1e999",
        b"[1e999]",
        b'{"a":-1e999}',
        b"1" + b"0" * 400,
        b"-1" + b"0" * 400,
        b"1.7976931348623159e308",
    ],
)
def test_parse_json_rejects_number_literals_that_overflow_a_double(data: bytes) -> None:
    # json.loads turns these into inf, which no stored document may hold.
    with pytest.raises(SchemaError, match="overflows a double") as caught:
        parse_json(data)
    assert str(caught.value) == (
        "number literal overflows a double. "
        "Next step: pass UTF-8 JSON with unique keys and finite numbers."
    )


def test_parse_json_keeps_the_largest_double_and_reads_underflow_as_zero() -> None:
    assert parse_json(b"1.7976931348623157e308") == 1.7976931348623157e308
    assert parse_json(b"[1e-400]") == [0.0]


def test_canonical_json_reports_deep_nesting_as_value_error() -> None:
    # the writer recurses, so a value nested past the interpreter limit must not
    # escape as RecursionError: the docstring promises ValueError.
    value: JsonValue = []
    for _ in range(10_000):
        value = [value]
    with pytest.raises(SchemaError, match="nested too deeply") as caught:
        canonical_json(value)
    assert isinstance(caught.value.__cause__, RecursionError)
    assert str(caught.value) == (
        "value is nested too deeply to write as canonical JSON. "
        "Next step: nest the value less deeply."
    )
