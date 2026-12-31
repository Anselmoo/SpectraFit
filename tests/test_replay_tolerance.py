"""The tolerance walk of a replay on another platform class, value by value.

On a platform class other than the freeze's the final output is never `same`: its numbers are
compared with the frozen body within `RTOL`, relative to the number or, where a document type has an
absolute term, to the size of its data, with keys, lengths, strings, booleans, null and
integers exact. These tests pin each rule on small bodies and the arithmetic of the
ratio to the bound, then the final comparison of a real replay.
"""

import math
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import JsonValue
from tests.replay_chain import Chain, build_chain, read_entry

from spectrafit.project import platform as platform_module
from spectrafit.project.platform import RTOL, relative_offence
from spectrafit.project.registry import REGISTRY
from spectrafit.project.replay_artefact import (
    STEP_LIST_FILE,
    CrossClassDetail,
    _absolute_scales,
    _compare_final,
    _leaf_ratio,
    _number_ratio,
    _pairs,
    _within_tolerance,
    export_replay_artefact,
    load_step_list,
)
from spectrafit.project.tiers import PreparedSignal

OTHER: Final = "another-platform-class"


def _scaled(ratio: float, base: float = 1.0) -> float:
    """A float that differs from ``base`` by ``ratio`` times the bound.

    Returns:
        float: ``base`` moved by ``ratio * RTOL * base``.
    """
    return base + ratio * RTOL * base


@pytest.fixture
def chain(tmp_path: Path) -> Chain:
    """The synthetic chain with its artefact frozen by the exporter.

    Returns:
        Chain: The data; their freeze directory holds the three parts.
    """
    built = build_chain(tmp_path)
    export_replay_artefact(
        built.lineage,
        built.raw,
        manifest=built.manifest,
        catalog=built.catalog,
        data_root=built.data_root,
        reader=read_entry,
        freeze_dir=built.freeze,
    )
    return built


def test_equal_numbers_are_at_ratio_zero() -> None:
    assert _number_ratio(1.0, 1.0) == 0.0
    assert _number_ratio(0.0, 0.0) == 0.0


def test_the_ratio_is_the_difference_over_the_relative_bound() -> None:
    assert _number_ratio(1.0, _scaled(0.5)) == pytest.approx(0.5, rel=1e-3)
    assert _number_ratio(_scaled(0.25, 1e6), 1e6) == pytest.approx(0.25, rel=1e-3)
    assert _number_ratio(-1.0, -_scaled(0.5)) == pytest.approx(0.5, rel=1e-3)


def test_a_number_beyond_the_bound_has_no_ratio() -> None:
    assert _number_ratio(1.0, _scaled(2.0)) is None
    assert _number_ratio(_scaled(2.0), 1.0) is None


def test_a_number_that_should_be_zero_but_is_not_fails() -> None:
    assert _number_ratio(0.0, 1e-300) is None
    assert _number_ratio(1e-300, 0.0) is None
    assert _number_ratio(5e-324, 1e-323) is None


def test_a_difference_exactly_at_the_bound_passes_with_ratio_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform_module, "RTOL", 0.5)
    assert _number_ratio(1.0, 2.0) == 1.0
    assert _number_ratio(1.0, 2.5) is None


@pytest.mark.parametrize(
    ("frozen", "replayed", "ratio"),
    [
        (True, True, 0.0),
        (False, False, 0.0),
        (True, False, None),
        (True, 1, None),
        (1, True, None),
        (False, 0, None),
        (0.0, False, None),
    ],
)
def test_a_boolean_matches_only_an_equal_boolean(
    frozen: JsonValue, replayed: JsonValue, ratio: float | None
) -> None:
    assert _leaf_ratio(frozen, replayed) == ratio


def test_an_integer_below_1e12_is_exact_under_the_relative_bound() -> None:
    assert _leaf_ratio(10**11, 10**11 + 1) is None
    assert _leaf_ratio(10**13, 10**13 + 1) == pytest.approx(0.1, rel=1e-3)


def test_an_integer_matches_only_an_equal_integer_below_the_bound() -> None:
    assert _leaf_ratio(7, 7) == 0.0
    assert _leaf_ratio(7, 8) is None
    assert _leaf_ratio(3, 4) is None
    assert _leaf_ratio(10**12, 10**12 + 2) is None


def test_a_float_against_an_integer_or_a_float_is_within_the_bound() -> None:
    assert _leaf_ratio(1, 1.0000000000005) == pytest.approx(0.5, rel=1e-3)
    assert _leaf_ratio(2, 2.0) == 0.0
    assert _leaf_ratio(1, 1.0 + 0.5 * RTOL) == pytest.approx(0.5, rel=1e-3)
    assert _leaf_ratio(1.0, 1.0 + 0.5 * RTOL) == pytest.approx(0.5, rel=1e-3)
    assert _leaf_ratio(1.0, 1.5) is None
    assert _leaf_ratio(3, 3.5) is None


def test_text_and_null_match_only_themselves() -> None:
    assert _leaf_ratio("a", "a") == 0.0
    assert _leaf_ratio("a", "b") is None
    assert _leaf_ratio(None, None) == 0.0
    assert _leaf_ratio(None, "a") is None
    assert _leaf_ratio("a", None) is None
    assert _leaf_ratio(1.0, "x") is None
    assert _leaf_ratio("x", 1.0) is None
    assert _leaf_ratio(None, 0) is None


def test_pairs_of_objects_are_in_sorted_key_order_with_escaped_pointers() -> None:
    frozen: JsonValue = {"b": 1, "a~b/c": 2}
    assert _pairs("/p", frozen, {"a~b/c": 3, "b": 4}) == [
        ("/p/a~0b~1c", 2, 3),
        ("/p/b", 1, 4),
    ]


def test_pairs_of_objects_need_the_same_keys() -> None:
    assert _pairs("", {"a": 1}, {"b": 1}) is None
    assert _pairs("", {"a": 1}, {"a": 1, "b": 2}) is None


def test_pairs_of_lists_are_by_position_and_need_the_same_length() -> None:
    assert _pairs("/x", [1, 2], [3, 4]) == [("/x/0", 1, 3), ("/x/1", 2, 4)]
    assert _pairs("", [], []) == []
    assert _pairs("", [1], [1, 2]) is None
    assert _pairs("", [1, 2], [1]) is None


def test_pairs_of_other_shapes_are_none() -> None:
    assert _pairs("", {"a": 1}, [1]) is None
    assert _pairs("", [1], {"a": 1}) is None
    assert _pairs("", {"a": 1}, 5) is None
    assert _pairs("", 5, {"a": 1}) is None
    assert _pairs("", [1], 5) is None
    assert _pairs("", 5, [1]) is None
    assert _pairs("", 5, 5) is None


def test_a_walk_of_equal_bodies_is_at_ratio_zero() -> None:
    body: JsonValue = {"a": [1.0, 2.5, {"b": "x", "c": None, "d": True}], "e": 3}
    walk = _within_tolerance(body, body)
    assert walk.worst == 0.0
    assert walk.failed_at is None


def test_a_walk_reports_the_largest_ratio_it_saw() -> None:
    frozen: JsonValue = {"v": [1.0, 1.0, 1.0]}
    replayed: JsonValue = {"v": [_scaled(0.25), 1.0, _scaled(0.75)]}
    walk = _within_tolerance(frozen, replayed)
    assert walk.failed_at is None
    assert walk.worst == pytest.approx(0.75, rel=1e-3)
    assert _within_tolerance(frozen, {"v": [_scaled(0.5), 1.0, 1.0]}).worst == pytest.approx(
        0.5, rel=1e-3
    )


def test_a_walk_stops_at_the_first_failure_in_document_order() -> None:
    frozen: JsonValue = {"b": [1.0, 1.0], "a": [1.0, 1.0, 1.0]}
    replayed: JsonValue = {"b": [2.0, 2.0], "a": [1.0, 2.0, 2.0]}
    assert _within_tolerance(frozen, replayed).failed_at == "/a/1"


@pytest.mark.parametrize(
    ("frozen", "replayed", "pointer"),
    [
        ({"a": 1}, {"b": 1}, ""),
        ({"a": [1, 2]}, {"a": [1]}, "/a"),
        ({"a": {"b": 1}}, {"a": [1]}, "/a"),
        ({"a": {"b": 1}}, {"a": 5}, "/a"),
        ({"a": 5}, {"a": {"b": 1}}, "/a"),
        ({"a": [1.0, True]}, {"a": [1.0, 1]}, "/a/1"),
        ({"a": [1.0, None]}, {"a": [1.0, 0.0]}, "/a/1"),
        ({"a": "x"}, {"a": "y"}, "/a"),
        ({"a": 4}, {"a": 5}, "/a"),
        ({"a": 1.0}, {"a": 1.5}, "/a"),
    ],
    ids=[
        "keys",
        "length",
        "object-against-list",
        "object-against-number",
        "number-against-object",
        "boolean-against-integer",
        "null-against-number",
        "text",
        "integer",
        "float-beyond-the-bound",
    ],
)
def test_a_walk_names_the_first_structure_or_value_that_fails(
    frozen: JsonValue, replayed: JsonValue, pointer: str
) -> None:
    assert _within_tolerance(frozen, replayed).failed_at == pointer


def test_a_final_difference_on_the_freeze_class_has_no_tolerance_and_no_ratio(
    chain: Chain,
) -> None:
    step_list = load_step_list((chain.freeze / STEP_LIST_FILE).read_bytes())
    expected = step_list.expected
    assert expected is not None
    other = ("1" if expected.steps[-1][0] == "0" else "0") + expected.steps[-1][1:]
    changed = expected.model_copy(update={"steps": (*expected.steps[:-1], other)})
    outcome = _compare_final(step_list, changed, chain.outputs[-1], expected.platform_class)
    assert outcome.mismatch is not None
    assert outcome.mismatch.frozen == other
    assert outcome.mismatch.index == len(step_list.steps) - 1
    assert outcome.cross_class is None
    assert outcome.worst_ratio == 0.0


def test_a_final_of_another_document_type_differs_at_the_whole_document(chain: Chain) -> None:
    step_list = load_step_list((chain.freeze / STEP_LIST_FILE).read_bytes())
    expected = step_list.expected
    assert expected is not None
    other = ("1" if expected.steps[-1][0] == "0" else "0") + expected.steps[-1][1:]
    changed = expected.model_copy(
        update={"steps": (*expected.steps[:-1], other), "final_doc_type": "raw_signal"}
    )
    outcome = _compare_final(step_list, changed, chain.outputs[-1], OTHER)
    assert outcome.mismatch is not None
    assert outcome.cross_class == CrossClassDetail(
        frozen_class=expected.platform_class, now_class=OTHER, pointer=""
    )
    assert outcome.worst_ratio == 0.0


GRID: Final = [
    (0.0, -0.0),
    (1.0, 1.0),
    (-3.5, -3.5),
    (1.0, math.nextafter(1.0, 2.0)),
    (1.0, 1.0 + 0.5 * RTOL),
    (1.0, 1.0 + 0.999 * RTOL),
    (1.0, 1.0 + 1.001 * RTOL),
    (1.0, 1.0 + 2 * RTOL),
    (1e300, 1e300 * (1 + 0.5 * RTOL)),
    (1e300, 1e300 * (1 + 2 * RTOL)),
    (2.5e-312, 2.5e-312 * (1 + 0.5 * RTOL)),
    (2.5e-312, 2.5e-312 * (1 + 2 * RTOL)),
    (5e-324, 1e-323),
    (1e-323, 1e-323),
    (0.0, 1e-300),
    (-1.0, 1.0),
    (1e16, 1e16 + 2.0),
    (123456789.0, 123456789.0 * (1 + 0.5 * RTOL)),
]
GRID_IDS: Final = (
    "0.0 vs -0.0",
    "1.0 vs 1.0",
    "-3.5 vs -3.5",
    "1.0 vs next float",
    "1.0 vs +0.5 rtol",
    "1.0 vs +0.999 rtol",
    "1.0 vs +1.001 rtol",
    "1.0 vs +2 rtol",
    "1e300 vs +0.5 rtol",
    "1e300 vs +2 rtol",
    "2.5e-312 vs +0.5 rtol",
    "2.5e-312 vs +2 rtol",
    "5e-324 vs 1e-323",
    "1e-323 vs 1e-323",
    "0.0 vs 1e-300",
    "-1.0 vs 1.0",
    "1e16 vs 1e16+2",
    "123456789.0 vs +0.5 rtol",
)


@pytest.mark.parametrize(("a", "b"), GRID, ids=GRID_IDS)
def test_the_replay_decision_is_the_decision_of_the_golden_tool(a: float, b: float) -> None:
    offence = relative_offence(a, b)
    ratio = _leaf_ratio(a, b)
    assert (ratio is not None) == (offence <= 1.0)
    if ratio is not None:
        assert ratio == offence
    assert (_leaf_ratio(b, a) is not None) == (offence <= 1.0)


def test_the_offence_of_equal_pairs_is_zero_including_infinities_and_signed_zeros() -> None:
    assert relative_offence(0.0, -0.0) == 0.0
    assert relative_offence(math.inf, math.inf) == 0.0
    assert relative_offence(-math.inf, -math.inf) == 0.0
    assert relative_offence(math.nan, math.nan) == 0.0


def test_the_offence_is_infinite_for_an_infinity_a_nan_or_an_underflowed_bound() -> None:
    assert relative_offence(math.inf, 1.0) == math.inf
    assert relative_offence(1.0, -math.inf) == math.inf
    assert relative_offence(math.inf, -math.inf) == math.inf
    assert relative_offence(math.nan, 1.0) == math.inf
    assert relative_offence(1.0, math.nan) == math.inf
    assert relative_offence(5e-324, 1e-323) == math.inf


def test_the_offence_is_the_difference_over_the_relative_bound() -> None:
    assert relative_offence(1.0, 1.0 + 0.5 * RTOL) == pytest.approx(0.5, rel=1e-3)
    assert relative_offence(1.0 + 0.5 * RTOL, 1.0) == pytest.approx(0.5, rel=1e-3)
    assert relative_offence(-2.0, -2.0 * (1 + 3 * RTOL)) == pytest.approx(3.0, rel=1e-3)
    assert relative_offence(0.0, 1e-300) == pytest.approx(1e12, rel=1e-3)


SIGNAL: Final = "prepared_signal"
_sizes = st.floats(min_value=0.0, max_value=1e300)
_numbers = st.floats(min_value=-1e300, max_value=1e300)


@given(a=_numbers, b=_numbers, scale=_sizes, more=_sizes)
def test_a_larger_scale_never_makes_an_offence_worse(
    a: float, b: float, scale: float, more: float
) -> None:
    low, high = sorted((scale, more))
    assert relative_offence(a, b, high) <= relative_offence(a, b, low) <= relative_offence(a, b)
    assert relative_offence(a, b, scale) == relative_offence(b, a, scale)


@given(a=_numbers, b=_numbers)
def test_a_scale_up_to_the_larger_number_changes_nothing(a: float, b: float) -> None:
    larger = max(abs(a), abs(b))
    assert relative_offence(a, b, larger) == relative_offence(a, b)


def test_a_scale_does_not_excuse_an_infinity_or_a_nan() -> None:
    assert relative_offence(math.inf, 1.0, 1e300) == math.inf
    assert relative_offence(math.nan, 1.0, 1e300) == math.inf


@pytest.mark.parametrize(
    ("moved", "ratio"),
    [
        (0.0, 0.0),
        (math.nextafter(RTOL * 8.0, 0.0), 1.0),
        (RTOL * 8.0, 1.0),
        (math.nextafter(RTOL * 8.0, 1.0), None),
    ],
    ids=["equal", "one-ulp-below", "at-the-bound", "one-ulp-above"],
)
def test_a_point_at_zero_may_move_by_the_bound_of_the_largest_point(
    moved: float, ratio: float | None
) -> None:
    """The largest frozen point is 8, so the point at 0 may move by ``8 * RTOL`` and no more."""
    frozen: JsonValue = {"axis": [1.0, 2.0, 3.0], "values": [0.0, 8.0, -3.0]}
    replayed: JsonValue = {"axis": [1.0, 2.0, 3.0], "values": [moved, 8.0, -3.0]}
    walk = _within_tolerance(frozen, replayed, SIGNAL)
    assert walk.failed_at == (None if ratio is not None else "/values/0")
    assert walk.worst == pytest.approx(ratio or 0.0, rel=1e-12)
    if moved:
        assert _within_tolerance(frozen, replayed).failed_at == "/values/0"


def test_an_axis_that_crosses_zero_has_its_own_scale() -> None:
    frozen: JsonValue = {"axis": [-4.0, 0.0, 4.0], "values": [1e9, 1e9, 1e9]}
    near: JsonValue = {"axis": [-4.0, 2.0 * RTOL, 4.0], "values": [1e9, 1e9, 1e9]}
    far: JsonValue = {"axis": [-4.0, 5.0 * RTOL, 4.0], "values": [1e9, 1e9, 1e9]}
    assert _within_tolerance(frozen, near, SIGNAL).worst == pytest.approx(0.5)
    assert _within_tolerance(frozen, far, SIGNAL).failed_at == "/axis/1"


def test_a_masked_spike_and_a_null_do_not_widen_the_bound() -> None:
    frozen: JsonValue = {"axis": [1.0, 2.0, 3.0], "values": [0.0, 1e9, 2.0], "masked": [1]}
    moved: JsonValue = {"axis": [1.0, 2.0, 3.0], "values": [1e-9, 1e9, 2.0], "masked": [1]}
    assert _absolute_scales(SIGNAL, frozen) == {"/axis": 3.0, "/values": 2.0}
    assert _within_tolerance(frozen, moved, SIGNAL).failed_at == "/values/0"
    holes: JsonValue = {"axis": [1.0, 2.0], "values": [None, -5.0], "masked": [0]}
    assert _absolute_scales(SIGNAL, holes)["/values"] == 5.0
    assert _within_tolerance(holes, holes, SIGNAL).failed_at is None


def test_each_row_of_a_map_has_its_own_scale() -> None:
    """A dark row beside a bright one is not compared with the counts of the bright one."""
    axis: JsonValue = [-1.0, 0.0, 1.0]
    dark: JsonValue = [0.0, 1e9, 2.0]
    frozen: JsonValue = {"axis": axis, "values": [dark, [0.0, 1e9, 2.0]], "masked": [[1], []]}
    assert _absolute_scales("signal_map", frozen) == {
        "/axis": 1.0,
        "/values/0": 2.0,
        "/values/1": 1e9,
    }
    moved: JsonValue = [1e-9, 1e9, 2.0]
    first: JsonValue = {**frozen, "values": [moved, dark]}
    second: JsonValue = {**frozen, "values": [dark, moved]}
    assert _within_tolerance(frozen, first, "signal_map").failed_at == "/values/0/0"
    assert _within_tolerance(frozen, second, "signal_map").failed_at is None
    bare: JsonValue = {"axis": axis, "values": [dark, dark]}
    assert _absolute_scales("signal_map", bare)["/values/0"] == 1e9


@pytest.mark.parametrize("values", [[0.0, 0.0], [], [None, None]], ids=["zeros", "empty", "nulls"])
def test_an_array_without_a_size_stays_relative(values: list[JsonValue]) -> None:
    assert _absolute_scales(SIGNAL, {"axis": [1.0], "values": values})["/values"] == 0.0
    assert _within_tolerance({"values": [0.0]}, {"values": [1e-300]}, SIGNAL).failed_at == (
        "/values/0"
    )


def test_sigma_counts_and_the_mask_keep_the_relative_bound() -> None:
    frozen: JsonValue = {"values": [1e15], "sigma": [1.0], "n_contrib": [3], "masked": [0]}
    for field, value in (("sigma", 1.5), ("n_contrib", 4), ("masked", 1)):
        moved: JsonValue = {**frozen, field: [value]}
        assert _within_tolerance(frozen, moved, SIGNAL).failed_at == f"/{field}/0"


@pytest.mark.parametrize(
    ("doc_type", "field"), [("modelled_result", "parameters"), ("derived_table", "rows")]
)
def test_a_value_may_move_by_the_bound_of_its_own_uncertainty(doc_type: str, field: str) -> None:
    """A shift of 0 with sigma 2 moves by up to ``2 * RTOL``; one without a sigma stays exact."""
    entry: dict[str, JsonValue] = {"value": 0.0, "sigma": 2.0}
    frozen: JsonValue = {field: [{"value": 0.0}, entry]}
    assert _absolute_scales(doc_type, frozen) == {f"/{field}/1/value": 2.0}
    near: JsonValue = {field: [{"value": 0.0}, {**entry, "value": RTOL}]}
    far: JsonValue = {field: [{"value": 0.0}, {**entry, "value": 2.5 * RTOL}]}
    bare: JsonValue = {field: [{"value": RTOL}, entry]}
    assert _within_tolerance(frozen, near, doc_type).worst == pytest.approx(0.5)
    assert _within_tolerance(frozen, far, doc_type).failed_at == f"/{field}/1/value"
    assert _within_tolerance(frozen, bare, doc_type).failed_at == f"/{field}/0/value"


def test_every_type_a_step_can_make_has_a_rule_for_the_absolute_term() -> None:
    """A new tier document that names its operation needs a rule before it can be frozen."""
    body: JsonValue = {
        "values": [1.0],
        "parameters": [{"value": 0.0, "sigma": 1.0}],
        "rows": [{"value": 0.0, "sigma": 1.0}],
    }
    made = {model.DOC_TYPE for model in REGISTRY.types() if "operation" in model.model_fields}
    assert made == {
        model.DOC_TYPE for model in REGISTRY.types() if _absolute_scales(model.DOC_TYPE, body)
    }
    assert _absolute_scales("raw_signal", body) == {}
    assert _absolute_scales(SIGNAL, None) == {}


def test_a_final_output_that_crosses_zero_is_within_tolerance_on_another_class(
    chain: Chain,
) -> None:
    """The replay verdict uses the term: a frozen zero beside points of size s moves by s * RTOL."""
    step_list = load_step_list((chain.freeze / STEP_LIST_FILE).read_bytes())
    expected = step_list.expected
    assert expected is not None
    values = expected.final_body["values"]
    assert isinstance(values, list)
    numbers = [value for value in values if isinstance(value, int | float)]
    scale = max(abs(number) for number in numbers)
    document = chain.outputs[-1]
    assert isinstance(document, PreparedSignal)
    replayed = document.values.copy()
    replayed[0] = 0.5 * RTOL * scale
    replayed.flags.writeable = False
    body = {**expected.final_body, "values": [0.0, *values[1:]]}
    frozen = expected.model_copy(
        update={"final_body": body, "steps": (*expected.steps[:-1], "0" * 64)}
    )
    outcome = _compare_final(
        step_list, frozen, document.model_copy(update={"values": replayed}), OTHER
    )
    assert outcome.mismatch is None
    assert outcome.worst_ratio == pytest.approx(0.5, rel=1e-3)
