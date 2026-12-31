"""The memo of the canonical JSON writer changes no byte (`tests.canonical_memo`)."""

import math
import struct

import pytest
import rfc8785
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import JsonValue
from tests import canonical_memo
from tests.canonical_memo import KEPT, LARGE_BYTES, CanonicalMemo, write_canonical

DOUBLES = LARGE_BYTES // 9 + 1
"""List items that make a value large: a double takes 9 bytes, its type and its value."""


class _Counted:
    """The real writer, with the number of its calls."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, value: JsonValue) -> bytes:
        self.calls += 1
        return rfc8785.dumps(value)


def _large(first: JsonValue) -> JsonValue:
    return {"values": [first, *([0.5] * DOUBLES)]}


def test_an_equal_large_value_is_written_once_with_the_bytes_of_the_real_writer() -> None:
    real = _Counted()
    memo = CanonicalMemo(real)
    assert memo(_large(0.25)) == memo(_large(0.25)) == rfc8785.dumps(_large(0.25))
    assert real.calls == 1


@pytest.mark.parametrize(
    ("one", "other"),
    [
        (0.25, math.nextafter(0.25, 1.0)),
        (0.25, math.nextafter(0.25, 0.0)),
        (1, True),
        (1, "1"),
        (0, None),
        ([1, 2], [2, 1]),
        ({"a": 1}, {"b": 1}),
    ],
    ids=["next-up", "next-down", "bool", "text", "null", "order", "key"],
)
def test_a_value_that_differs_anywhere_gets_its_own_text(one: JsonValue, other: JsonValue) -> None:
    memo = CanonicalMemo(rfc8785.dumps)
    assert memo(_large(one)) == rfc8785.dumps(_large(one))
    assert memo(_large(other)) == rfc8785.dumps(_large(other))
    assert memo(_large(one)) != memo(_large(other))


def test_a_difference_in_the_last_number_alone_gets_its_own_text() -> None:
    memo = CanonicalMemo(rfc8785.dumps)
    one, other = [0.5] * DOUBLES, [*([0.5] * (DOUBLES - 1)), math.nextafter(0.5, 1.0)]
    assert memo([*one]) == rfc8785.dumps([*one])
    assert memo([*other]) == rfc8785.dumps([*other])
    assert memo([*one]) != memo([*other])


@pytest.mark.parametrize(("items", "calls"), [(-1, 2), (0, 1), (1, 1)])
def test_only_a_value_from_the_limit_on_is_kept(items: int, calls: int) -> None:
    """A text of ``LARGE_BYTES - 5`` characters has exactly the limit: a type byte, 4 of length."""
    real = _Counted()
    memo = CanonicalMemo(real)
    value = "x" * (LARGE_BYTES - 5 + items)
    assert memo(value) == memo(value) == rfc8785.dumps(value)
    assert real.calls == calls


def test_the_value_used_longest_ago_goes_first() -> None:
    real = _Counted()
    memo = CanonicalMemo(real)
    for number in range(KEPT):
        memo(_large(number))
    memo(_large(0))
    assert real.calls == KEPT
    memo(_large(KEPT))
    memo(_large(0))
    assert real.calls == KEPT + 1
    memo(_large(1))
    assert real.calls == KEPT + 2


@pytest.mark.parametrize("bad", [math.nan, math.inf, 2**53, "\ud800"])
def test_a_value_the_writer_refuses_is_refused_every_time(bad: JsonValue) -> None:
    memo = CanonicalMemo(rfc8785.dumps)
    for _ in range(2):
        with pytest.raises(ValueError, match=r"."):
            memo(_large(bad))


FINITE = st.floats(allow_nan=False, allow_infinity=False)
SAFE = st.integers(-(2**53) + 1, 2**53 - 1)
LEAVES = st.none() | st.booleans() | SAFE | FINITE | st.text(st.characters(codec="utf-8"))
VALUES = st.recursive(
    LEAVES,
    lambda inner: st.lists(inner) | st.dictionaries(st.text(st.characters(codec="utf-8")), inner),
    max_leaves=12,
)


@pytest.mark.parametrize("shared", [False, True])
def test_a_list_inside_two_objects_is_written_once_with_parts(*, shared: bool) -> None:
    """An envelope and its body: the object around the list is written, the list is not again."""
    real = _Counted()
    memo = CanonicalMemo(real, parts=shared)
    body: JsonValue = {"b": [0.5] * DOUBLES, "a": "x"}
    around: JsonValue = {"type": "raw", "body": body, "more": [1, {"z": [0.5] * DOUBLES}]}
    assert memo(body) == rfc8785.dumps(body)
    assert memo(around) == rfc8785.dumps(around)
    lists, objects = 1, 2
    assert real.calls == (lists + objects if shared else objects)


@pytest.mark.parametrize(
    ("one", "other"),
    [(0.25, math.nextafter(0.25, 1.0)), (1, True), (1, "1"), ([1, 2], [2, 1]), (0, None)],
    ids=["next-up", "bool", "text", "order", "null"],
)
def test_a_list_that_differs_anywhere_gets_its_own_text(one: JsonValue, other: JsonValue) -> None:
    memo = CanonicalMemo(rfc8785.dumps, parts=True)
    for first in (one, other, one):
        assert memo(_large(first)) == rfc8785.dumps(_large(first))


@pytest.mark.parametrize("bad", [math.nan, 2**53, "\ud800"])
@pytest.mark.parametrize("inside", [True, False])
def test_with_parts_the_error_is_the_one_of_the_real_writer(
    bad: JsonValue, *, inside: bool
) -> None:
    value = _large(bad) if inside else {"bad": bad, "values": [0.5] * DOUBLES}
    with pytest.raises(ValueError, match=r".") as real:
        rfc8785.dumps(value)
    memo = CanonicalMemo(rfc8785.dumps, parts=True)
    for _ in range(2):
        with pytest.raises(type(real.value)) as caught:
            memo(value)
        assert str(caught.value) == str(real.value)


@settings(max_examples=200)
@given(values=st.lists(VALUES, min_size=1, max_size=6), parts=st.booleans())
def test_a_run_of_calls_gives_the_bytes_of_the_real_writer(
    values: list[JsonValue], *, parts: bool
) -> None:
    """The naive model is the writer itself; every value counts as large here."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(canonical_memo, "LARGE_BYTES", 0)
        memo = CanonicalMemo(rfc8785.dumps, parts=parts)
        nested: JsonValue = {"a": values}
        for value in [*values, *values, nested]:
            assert memo(value) == rfc8785.dumps(value)


def test_the_binary_form_holds_the_eight_bytes_of_a_double() -> None:
    form = canonical_memo.marshal.dumps(0.1, 2)
    assert form[1:] == struct.pack("<d", 0.1)


@pytest.mark.parametrize("depth", [10, 600])
def test_a_deeply_nested_value_has_the_text_of_the_real_writer(depth: int) -> None:
    """The real writer follows more levels than the compiled one, which then leaves it the value."""
    value: JsonValue = [0.5]
    for _ in range(depth):
        value = {"k": value}
    assert write_canonical(value) == rfc8785.dumps(value)


@settings(max_examples=300)
@given(value=VALUES | st.lists(FINITE | SAFE, min_size=1))
def test_the_compiled_writer_gives_the_bytes_of_the_real_one(value: JsonValue) -> None:
    assert write_canonical(value) == rfc8785.dumps(value)


@given(bits=st.lists(st.integers(0, 2**64 - 1), min_size=1, max_size=50))
def test_the_compiled_writer_agrees_on_doubles_of_every_size(bits: list[int]) -> None:
    """Hypothesis likes round numbers; here every pattern of 64 bits is as likely."""
    doubles = struct.unpack(f"<{len(bits)}d", struct.pack(f"<{len(bits)}Q", *bits))
    values: list[JsonValue] = [v for v in doubles if math.isfinite(v)]
    assert write_canonical(values) == rfc8785.dumps(values)


@pytest.mark.parametrize(
    "edge",
    [1e-7, 1e-6, 1e-5, 1e-4, 1e15, 1e16, 1e17, 1e21, pytest.param(2.0**53, id="2**53"), 5e-324],
)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_the_compiled_writer_agrees_where_the_form_of_a_number_changes(
    edge: float, sign: float
) -> None:
    """The limit and the doubles beside it, alone, first, last and next to zeros."""
    near = [sign * v for v in (math.nextafter(edge, 0.0), edge, math.nextafter(edge, math.inf))]
    values: list[JsonValue] = [*near, 0.0, -0.0, -0.0, 1, *near]
    trees: list[JsonValue] = [values, [near[1]], [-0.0], {"b": values, "a": [values, "x"]}]
    for value in trees:
        assert write_canonical(value) == rfc8785.dumps(value)


@pytest.mark.parametrize(
    "bad", [math.nan, math.inf, -math.inf, 2**53, -(2**53), "\ud800", {"\ud800": 1}]
)
def test_the_compiled_writer_refuses_what_the_real_one_refuses(bad: JsonValue) -> None:
    trees: list[JsonValue] = [[bad], [0.5, bad], {"v": [0.5, bad]}]
    for value in trees:
        with pytest.raises(ValueError, match=r".") as real:
            rfc8785.dumps(value)
        with pytest.raises(type(real.value)) as ours:
            write_canonical(value)
        assert str(ours.value) == str(real.value)
    assert write_canonical([2**53 - 1, 1.5]) == b"[9007199254740991,1.5]"
