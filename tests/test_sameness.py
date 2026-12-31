"""Sameness of two signals by named aspects."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from spectrafit.prep.smooth import MovingAverage, Smooth
from spectrafit.project import (
    Condition,
    Metadata,
    MetaItem,
    Note,
    OperationRef,
    PreparedSignal,
    RawSignal,
    SourceFile,
    content_hash,
    hashing,
)
from spectrafit.project.recipe import LineageError, PlanStore, Workspace, document_of
from spectrafit.project.registry import REGISTRY
from spectrafit.project.sameness import (
    ALL_ASPECTS,
    AspectDiff,
    MixedEpochsError,
    SamenessCheck,
    Tolerance,
    assert_signal_equal,
    compare_signals,
    compare_stored,
)
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import DerivedTable
from spectrafit.schema import dump_envelope, read_stored

H0 = "sha256:" + "00" * 32
H1 = "sha256:" + "22" * 32
SOURCE = SourceFile(path="raw/a.dat", sha256="sha256:" + "11" * 32)


def _raw(
    values: list[float] | None = None,
    *,
    axis_unit: str = "eV",
    metadata: Metadata | None = None,
    conditions: tuple[Condition, ...] = (),
) -> RawSignal:
    data = values if values is not None else [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    return RawSignal(
        axis=[float(i) for i in range(len(data))],
        values=data,
        axis_unit=axis_unit,
        value_unit="a.u.",
        source=SOURCE,
        metadata=metadata if metadata is not None else Metadata(),
        conditions=conditions,
    )


def _prepared(
    values: Sequence[float | None],
    *,
    masked: tuple[int, ...] = (),
    sigma: list[float | None] | None = None,
    n_contrib: tuple[int, ...] = (),
    birge: list[float | None] | None = None,
) -> PreparedSignal:
    return PreparedSignal(
        parents=(H0,),
        axis=[float(i) for i in range(len(values))],
        values=values,
        axis_unit="eV",
        value_unit="a.u.",
        operation=OperationRef(name="smooth", digest=H0),
        masked=masked,
        sigma=sigma,
        n_contrib=n_contrib,
        birge=birge,
    )


def _aspects(check: SamenessCheck) -> list[str]:
    return [diff.aspect for diff in check.diffs]


# --- the basic checks ---------------------------------------------------------------------


def test_only_units_differ() -> None:
    left = _raw()
    check = compare_signals(left, _raw(axis_unit="keV"))
    assert _aspects(check) == ["units"]
    assert check.diffs[0] == AspectDiff(
        aspect="units", field="axis_unit", left="'eV'", right="'keV'"
    )
    assert not check.same


def test_all_failing_aspects_are_reported() -> None:
    left = _prepared([1.0, 2.0, 3.0, 4.0])
    right = _prepared([1.0, 2.0, 99.0, 4.0], masked=(3,)).model_copy(update={"axis_unit": "keV"})
    check = compare_signals(left, right)
    assert {diff.aspect for diff in check.diffs} == {"units", "mask", "values"}
    assert _aspects(check) == ["values", "units", "mask"]


def test_a_shape_mismatch_short_circuits_the_element_aspects() -> None:
    check = compare_signals(_raw([0.0] * 5), _raw([0.0] * 6))
    assert _aspects(check) == ["shape"]
    assert check.diffs[0] == AspectDiff(aspect="shape", field="shape", left="5", right="6")
    assert check.not_compared == ("axis", "values", "sigma", "mask")


def test_a_shape_mismatch_still_reports_units_and_metadata() -> None:
    check = compare_signals(_raw([0.0] * 5), _raw([0.0] * 6, axis_unit="keV"))
    assert _aspects(check) == ["shape", "units"]


def test_a_null_at_the_same_position_is_equal() -> None:  # NaN shortcut
    left = _prepared([1.0, None, 3.0], masked=(1,))
    right = _prepared([1.0, None, 3.0], masked=(1,))
    assert compare_signals(left, right).same
    assert compare_signals(left, right, tolerance=Tolerance(kind="rtol", rtol=1e-6)).same


def test_a_null_against_a_value_differs() -> None:
    left = _prepared([1.0, None, 3.0], masked=(1,))
    right = _prepared([1.0, 2.0, 3.0], masked=(1,))
    check = compare_signals(left, right)
    assert _aspects(check) == ["values"]
    assert check.diffs[0].field == "values[1]"
    assert (check.diffs[0].left, check.diffs[0].right) == ("null", "2.0")


def test_the_assert_message_names_every_failing_aspect_and_field() -> None:
    left = _prepared([1.0, 2.0, 3.0, 4.0])
    right = _prepared([1.0, 2.0, 99.0, 4.0], masked=(3,)).model_copy(update={"axis_unit": "keV"})
    with pytest.raises(AssertionError, match=r"units.*mask") as caught:
        assert_signal_equal(left, right)
    assert str(caught.value) == (
        f"signals differ in 3 aspects (values, units, mask): {content_hash(left)} vs "
        f"{content_hash(right)}\n"
        "  values: values[2]: 3.0 != 99.0\n"
        "  units: axis_unit: 'eV' != 'keV'\n"
        "  mask: masked: [] != [3]"
    )


def test_the_assert_message_says_which_aspects_were_not_compared() -> None:
    with pytest.raises(AssertionError) as caught:
        assert_signal_equal(_raw([0.0] * 5), _raw([0.0] * 6))
    assert str(caught.value).endswith(
        "  shape: shape: 5 != 6\nnot compared because the shapes differ: axis, values, sigma, mask"
    )
    assert str(caught.value).startswith("signals differ in 1 aspect (shape): ")


def test_equal_signals_pass_the_assert_silently() -> None:
    assert_signal_equal(_raw(), _raw())


# --- values and tolerance -----------------------------------------------------------------


def test_bitwise_is_exact_and_rtol_is_not() -> None:
    left = _raw([0.1 + 0.2, 1.0, 2.0])
    right = _raw([0.3, 1.0, 2.0])
    assert _aspects(compare_signals(left, right)) == ["values"]
    assert compare_signals(left, right, tolerance=Tolerance(kind="rtol", rtol=1e-12)).same
    assert compare_signals(left, right, tolerance=Tolerance(kind="rtol", atol=1e-12)).same
    assert not compare_signals(left, right, tolerance=Tolerance(kind="rtol", rtol=1e-17)).same


def test_a_difference_reports_the_first_index_and_the_count() -> None:
    left = _raw([1.0, 2.0, 3.0, 4.0])
    right = _raw([1.0, 9.0, 3.0, 8.0])
    diff = compare_signals(left, right).diffs[0]
    assert (diff.aspect, diff.field, diff.left, diff.right, diff.count) == (
        "values",
        "values[1]",
        "2.0",
        "9.0",
        2,
    )


def test_an_axis_difference_is_its_own_aspect() -> None:
    left = _raw()
    right = left.model_copy(update={"axis": left.axis + 0.5})
    check = compare_signals(left, right)
    assert _aspects(check) == ["axis"]
    assert check.diffs[0].field == "axis[0]"
    assert check.diffs[0].count == 6


def test_tolerance_is_validated() -> None:
    assert Tolerance().kind == "bitwise"
    with pytest.raises(ValidationError, match="a bitwise tolerance has no rtol or atol"):
        Tolerance(kind="bitwise", rtol=1e-6)
    with pytest.raises(ValidationError, match="a bitwise tolerance has no rtol or atol"):
        Tolerance(kind="bitwise", atol=1e-6)
    with pytest.raises(ValidationError):
        Tolerance(kind="rtol", rtol=-1.0)
    with pytest.raises(ValidationError):
        Tolerance(kind="rtol", atol=float("nan"))


# --- sigma, mask, contributions -------------------------------------------------------------


def test_sigma_present_on_one_side_only_is_a_difference() -> None:
    plain = _prepared([1.0, 2.0, 3.0])
    with_sigma = _prepared([1.0, 2.0, 3.0], sigma=[1.0, 1.0, 1.0])
    check = compare_signals(plain, with_sigma)
    assert check.diffs == (
        AspectDiff(aspect="sigma", field="sigma", left="absent", right="present"),
    )
    assert compare_signals(with_sigma, plain).diffs[0].left == "present"


def test_sigma_values_are_compared_element_wise() -> None:
    left = _prepared([1.0, 2.0, 3.0], sigma=[1.0, 1.0, 1.0])
    right = _prepared([1.0, 2.0, 3.0], sigma=[1.0, 1.5, 1.0])
    diff = compare_signals(left, right).diffs[0]
    assert (diff.aspect, diff.field, diff.left, diff.right) == ("sigma", "sigma[1]", "1.0", "1.5")


def test_the_birge_ratio_belongs_to_the_sigma_aspect() -> None:
    kwargs = {"n_contrib": (2, 2, 1)}
    left = _prepared([1.0, 2.0, 3.0], birge=[1.0, 1.0, None], **kwargs)  # ty: ignore[invalid-argument-type]
    right = _prepared([1.0, 2.0, 3.0], birge=[1.0, 1.4, None], **kwargs)  # ty: ignore[invalid-argument-type]
    diff = compare_signals(left, right).diffs[0]
    assert (diff.aspect, diff.field) == ("sigma", "birge[1]")


def test_the_contribution_counts_belong_to_the_mask_aspect() -> None:
    left = _prepared([1.0, 2.0, 3.0], n_contrib=(2, 2, 1))
    right = _prepared([1.0, 2.0, 3.0], n_contrib=(2, 3, 1))
    diff = compare_signals(left, right).diffs[0]
    assert (diff.aspect, diff.field, diff.left, diff.right) == ("mask", "n_contrib[1]", "2", "3")
    assert compare_signals(_prepared([1.0, 2.0, 3.0]), left).diffs[0].field == "n_contrib"


def test_the_mask_lists_the_differing_indices_with_a_cap() -> None:
    left = _prepared([float(i) for i in range(30)], masked=tuple(range(20)))
    right = _prepared([float(i) for i in range(30)])
    diff = compare_signals(left, right).diffs[0]
    assert diff.field == "masked"
    assert diff.left == "[0, 1, 2, 3, 4, 5, ... (20 in all)]"
    assert diff.right == "[]"
    assert diff.count == 20


def test_a_raw_signal_has_an_empty_mask_and_no_sigma() -> None:
    raw = _raw([1.0, 2.0, 3.0])
    prepared = _prepared([1.0, 2.0, 3.0])
    assert compare_signals(raw, prepared).same


# --- metadata -------------------------------------------------------------------------------


def _meta(*items: MetaItem, notes: tuple[Note, ...] = ()) -> Metadata:
    return Metadata.of(items=items, notes=notes)


T295 = MetaItem(key="temperature", value=295, unit="K", source="file_header")


def test_a_missing_and_a_differing_metadata_item_are_reported_by_key() -> None:
    left = _raw(metadata=_meta(T295, MetaItem(key="sample", value="A", source="user")))
    right = _raw(
        metadata=_meta(
            MetaItem(key="temperature", value=300, unit="K", source="file_header"),
            MetaItem(key="operator", value="x", source="user"),
        )
    )
    check = compare_signals(left, right)
    assert [(d.aspect, d.field, d.left, d.right) for d in check.diffs] == [
        ("metadata", "metadata.operator", "absent", "'x'"),
        ("metadata", "metadata.sample", "'A'", "absent"),
        ("metadata", "metadata.temperature", "295 K", "300 K"),
    ]


def test_a_differing_unit_or_source_of_an_item_is_a_difference() -> None:
    base = _raw(metadata=_meta(T295))
    other_unit = _raw(
        metadata=_meta(MetaItem(key="temperature", value=295, unit="degC", source="file_header"))
    )
    other_source = _raw(
        metadata=_meta(MetaItem(key="temperature", value=295, unit="K", source="user"))
    )
    assert compare_signals(base, other_unit).diffs[0].left == "295 K"
    assert compare_signals(base, other_unit).diffs[0].right == "295 degC"
    assert compare_signals(base, other_source).diffs[0].left == "295 K (file_header)"
    assert compare_signals(base, other_source).diffs[0].right == "295 K (user)"


def test_notes_and_conditions_are_metadata_too() -> None:
    first = Note(text="beam dump", source="file_note")
    left = _raw(
        metadata=_meta(notes=(first,)), conditions=(Condition(name="T", value=1.0, unit="K"),)
    )
    right = _raw(
        metadata=_meta(notes=(Note(text="beam dump!", source="file_note"),)),
        conditions=(Condition(name="T", value=1.0, sigma=0.5, unit="K"),),
    )
    check = compare_signals(left, right)
    assert [(d.field, d.left, d.right) for d in check.diffs] == [
        ("metadata.notes[0]", "'beam dump'", "'beam dump!'"),
        ("conditions.T", "1.0 K", "1.0 +- 0.5 K"),
    ]
    assert compare_signals(left, _raw(metadata=_meta())).diffs[0].field == "metadata.notes"


def test_a_note_present_on_one_side_only_is_counted() -> None:
    note = Note(text="x", source="user")
    left = _raw(metadata=_meta(notes=(note,)))
    right = _raw(metadata=_meta(notes=(note, note)))
    diff = compare_signals(left, right).diffs[0]
    assert (diff.field, diff.left, diff.right) == ("metadata.notes", "1 note", "2 notes")


def test_a_whole_float_item_does_not_differ_after_a_store_round_trip() -> None:
    item = MetaItem(key="temperature", value=295.0, unit="K", source="file_header")
    signal = _raw(metadata=_meta(item))
    stored = read_stored(RawSignal, dump_envelope(signal), REGISTRY, content_hash(signal))
    assert compare_signals(signal, stored.document).same


# --- aspects, ids, model -----------------------------------------------------------------


def test_only_the_requested_aspects_are_compared_and_shape_always_is() -> None:
    left, right = _raw(), _raw(axis_unit="keV")
    assert compare_signals(left, right, aspects=("values",)).same
    check = compare_signals(left, right, aspects=("values",))
    assert check.aspects == ("shape", "values")
    assert compare_signals(left, right, aspects=("units",)).aspects == ("shape", "units")
    short = compare_signals(_raw([0.0] * 5), _raw([0.0] * 6), aspects=("values",))
    assert _aspects(short) == ["shape"]
    assert short.not_compared == ("values",)


def test_aspects_come_back_in_the_canonical_order_without_repeats() -> None:
    check = compare_signals(_raw(), _raw(), aspects=("mask", "units", "mask", "axis"))
    assert check.aspects == ("shape", "axis", "units", "mask")
    assert compare_signals(_raw(), _raw()).aspects == ALL_ASPECTS


def test_all_aspects_are_the_documented_seven_in_order() -> None:
    assert ALL_ASPECTS == ("shape", "axis", "values", "units", "sigma", "mask", "metadata")


def test_the_check_names_both_content_ids_and_derives_same() -> None:
    left, right = _raw(), _raw([9.0] * 6)
    check = compare_signals(left, right)
    assert (check.left, check.right) == (content_hash(left), content_hash(right))
    assert check.tolerance == Tolerance()
    assert "same" not in check.model_dump()
    assert compare_signals(left, left).same


def test_the_check_and_its_parts_are_frozen_and_forbid_extra_keys() -> None:
    check = compare_signals(_raw(), _raw())
    with pytest.raises(ValidationError):
        check.left = H0  # ty: ignore[invalid-assignment]
    with pytest.raises(ValidationError):
        Tolerance.model_validate({"kind": "bitwise", "colour": "red"})
    with pytest.raises(ValidationError):
        AspectDiff.model_validate({"aspect": "colour", "field": "x", "left": "a", "right": "b"})


def test_a_diff_never_carries_a_whole_array() -> None:
    left = _raw([0.0] * 100_000)
    right = _raw([1.0] * 100_000)
    diff = compare_signals(left, right).diffs[0]
    assert diff.count == 100_000
    assert len(diff.left) < 40
    assert len(diff.right) < 40


# --- properties --------------------------------------------------------------------------


FINITE = st.floats(-1e6, 1e6)


@given(st.lists(FINITE, min_size=2, max_size=40))
def test_a_signal_is_the_same_as_itself_and_as_its_copy(values: list[float]) -> None:
    signal = _raw(values)
    assert compare_signals(signal, signal).same
    assert compare_signals(signal, signal.model_copy(deep=True)).same


@given(st.lists(FINITE, min_size=2, max_size=40), st.data())
def test_changing_one_value_is_found_at_that_index(
    values: list[float], data: st.DataObject
) -> None:
    index = data.draw(st.integers(0, len(values) - 1))
    changed = list(values)
    changed[index] = values[index] + 1.0
    if changed[index] == values[index]:
        return
    check = compare_signals(_raw(values), _raw(changed))
    assert _aspects(check) == ["values"]
    assert check.diffs[0].field == f"values[{index}]"
    assert check.diffs[0].count == 1


@given(st.lists(FINITE, min_size=2, max_size=20), st.lists(FINITE, min_size=2, max_size=20))
def test_sameness_is_symmetric(first: list[float], second: list[float]) -> None:
    left, right = _raw(first), _raw(second)
    assert compare_signals(left, right).same == compare_signals(right, left).same
    assert [d.field for d in compare_signals(left, right).diffs] == [
        d.field for d in compare_signals(right, left).diffs
    ]


def test_notes_with_the_same_text_name_their_source_and_origin() -> None:
    origin = "sha256:" + "ab" * 32
    left = _raw(metadata=_meta(notes=(Note(text="same", source="user"),)))
    right = _raw(metadata=_meta(notes=(Note(text="same", source="agent", origin=origin),)))
    diff = compare_signals(left, right).diffs[0]
    assert (diff.field, diff.left, diff.right) == (
        "metadata.notes[0]",
        "'same' (user)",
        f"'same' (agent, {origin})",
    )


def test_a_long_note_is_echoed_bounded() -> None:
    left = _raw(metadata=_meta(notes=(Note(text="a" * 5000, source="user"),)))
    right = _raw(metadata=_meta(notes=(Note(text="b" * 5000, source="user"),)))
    diff = compare_signals(left, right).diffs[0]
    assert len(diff.left) < 80
    assert diff.left.startswith("'aaaa")


def test_a_condition_without_a_unit_is_written_bare() -> None:
    left = _raw(conditions=(Condition(name="n", value=3.0, unit=""),))
    diff = compare_signals(left, _raw()).diffs[0]
    assert (diff.field, diff.left, diff.right) == ("conditions.n", "3.0", "absent")


def test_note_counts_use_the_singular_for_one() -> None:
    note = Note(text="x", source="user")
    zero_to_three = compare_signals(_raw(), _raw(metadata=_meta(notes=(note, note, note)))).diffs[0]
    assert (zero_to_three.left, zero_to_three.right) == ("0 notes", "3 notes")


@pytest.mark.parametrize(
    ("count", "text"), [(6, "[0, 1, 2, 3, 4, 5]"), (7, "[0, 1, 2, 3, 4, 5, ... (7 in all)]")]
)
def test_a_mask_difference_names_six_indices_and_counts_the_rest(count: int, text: str) -> None:
    values = [float(i) for i in range(10)]
    diff = compare_signals(_prepared(values, masked=tuple(range(count))), _prepared(values)).diffs[
        0
    ]
    assert diff.left == text


def test_a_difference_count_over_one_is_reported_in_the_message() -> None:
    left = _raw([1.0, 2.0, 3.0])
    right = _raw([9.0, 9.0, 3.0])
    with pytest.raises(AssertionError) as caught:
        assert_signal_equal(left, right)
    assert "  values: values[0]: 1.0 != 9.0 (2 differ)" in str(caught.value)


def test_the_value_unit_is_its_own_field() -> None:
    left = _raw()
    right = left.model_copy(update={"value_unit": "counts"})
    assert compare_signals(left, right).diffs == (
        AspectDiff(aspect="units", field="value_unit", left="'a.u.'", right="'counts'"),
    )


def test_a_missing_sigma_is_named_from_either_side() -> None:
    plain = _prepared([1.0, 2.0, 3.0])
    with_sigma = _prepared([1.0, 2.0, 3.0], sigma=[1.0, 1.0, 1.0])
    assert compare_signals(with_sigma, plain).diffs == (
        AspectDiff(aspect="sigma", field="sigma", left="present", right="absent"),
    )
    assert compare_signals(plain, with_sigma).diffs == (
        AspectDiff(aspect="sigma", field="sigma", left="absent", right="present"),
    )


def test_missing_contributions_are_named_from_either_side() -> None:
    plain = _prepared([1.0, 2.0, 3.0])
    counted = _prepared([1.0, 2.0, 3.0], n_contrib=(1, 1, 1))
    assert compare_signals(counted, plain).diffs == (
        AspectDiff(aspect="mask", field="n_contrib", left="present", right="absent"),
    )
    assert compare_signals(plain, counted).diffs == (
        AspectDiff(aspect="mask", field="n_contrib", left="absent", right="present"),
    )


def test_contribution_differences_are_counted() -> None:
    left = _prepared([1.0, 2.0, 3.0, 4.0], n_contrib=(1, 2, 3, 4))
    right = _prepared([1.0, 2.0, 3.0, 4.0], n_contrib=(1, 9, 3, 8))
    assert compare_signals(left, right).diffs == (
        AspectDiff(aspect="mask", field="n_contrib[1]", left="2", right="9", count=2),
    )


def test_a_later_metadata_key_is_found_after_an_equal_one() -> None:
    left = _raw(metadata=_meta(MetaItem(key="a", value=1, source="user"), T295))
    right = _raw(
        metadata=_meta(
            MetaItem(key="a", value=1, source="user"),
            MetaItem(key="temperature", value=300, unit="K", source="file_header"),
        )
    )
    assert [d.field for d in compare_signals(left, right).diffs] == ["metadata.temperature"]


def test_note_counts_name_one_note_on_either_side() -> None:
    note = Note(text="x", source="user")
    with_one = _raw(metadata=_meta(notes=(note,)))
    plain = _raw()
    assert compare_signals(plain, with_one).diffs == (
        AspectDiff(aspect="metadata", field="metadata.notes", left="0 notes", right="1 note"),
    )
    assert compare_signals(with_one, plain).diffs[0].left == "1 note"


def test_a_later_note_is_found_after_an_equal_one() -> None:
    first = Note(text="same", source="user")
    left = _raw(metadata=_meta(notes=(first, Note(text="b", source="user"))))
    right = _raw(metadata=_meta(notes=(first, Note(text="c", source="user"))))
    assert [d.field for d in compare_signals(left, right).diffs] == ["metadata.notes[1]"]


def test_the_assert_honours_aspects_and_tolerance() -> None:
    left = _raw([1.0, 2.0, 3.0])
    shifted = _raw([1.0, 2.0, 3.0 + 1e-12], axis_unit="keV")
    assert_signal_equal(
        left, shifted, aspects=("values",), tolerance=Tolerance(kind="rtol", rtol=1e-9)
    )
    with pytest.raises(AssertionError, match="values"):
        assert_signal_equal(left, shifted, aspects=("values",))
    with pytest.raises(AssertionError, match="units"):
        assert_signal_equal(
            left, shifted, aspects=("units",), tolerance=Tolerance(kind="rtol", rtol=1e-9)
        )


def test_the_bitwise_tolerance_is_exact_equality() -> None:
    assert not compare_signals(_raw([1.0, 2.0]), _raw([1.0, np.nextafter(2.0, 3.0)])).same
    assert compare_signals(_raw([1.0, 0.0]), _raw([1.0, -0.0])).same


@pytest.mark.parametrize(
    ("epochs", "refused"),
    [
        ((4, 5), True),
        ((5, 4), True),
        ((5, 5), False),
        ((None, 5), False),
        ((5, None), False),
        ((None, None), False),
    ],
)
def test_a_check_of_two_known_epochs_is_refused(
    epochs: tuple[int | None, int | None], *, refused: bool
) -> None:
    signal = _raw()
    if not refused:
        assert compare_signals(signal, signal, epochs=epochs).same
        return
    with pytest.raises(
        MixedEpochsError, match=f"epoch {epochs[0]} and the right one at {epochs[1]}"
    ):
        compare_signals(signal, signal, epochs=epochs)


def test_two_stored_results_of_different_epochs_are_not_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ObjectStore(root=tmp_path)
    raw = _raw([1.0, 3.0, 2.0, 5.0, 4.0, 6.0])
    source = store.put(raw)
    workspace = Workspace(store=store, plans=PlanStore(root=tmp_path))

    def smoothed(window: int) -> str:
        step = Smooth(source=source, method=MovingAverage(window=window))
        PlanStore(root=tmp_path).put(step)
        return store.put(document_of(workspace.run(step)[1]))

    old, other = smoothed(3), smoothed(5)
    assert _aspects(compare_stored(old, other, workspace)) == ["values"]
    monkeypatch.setattr(hashing, "NUMERICS_EPOCH", hashing.NUMERICS_EPOCH + 1)
    new = smoothed(3)
    assert old != new
    for pair in ((old, new), (new, old)):
        with pytest.raises(MixedEpochsError) as raised:
            compare_stored(*pair, workspace)
        assert raised.value.problem.endswith(
            "so a difference between them may come from the calculation alone"
        )
        assert raised.value.next_step == (
            "run the steps of the older one again with this version, then compare"
        )
    assert compare_stored(old, old, workspace).same
    assert "values" in _aspects(compare_stored(source, old, workspace))


def test_only_signals_have_aspects_to_compare(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    table = DerivedTable.model_construct(operation=OperationRef(name="t", digest=H0))
    workspace = Workspace(store=store, documents={H0: table})
    signal = store.put(_raw())
    with pytest.raises(LineageError, match="derived_table is no signal"):
        compare_stored(signal, H0, workspace)


@pytest.mark.parametrize(
    ("left", "right", "epochs", "expected"),
    [
        ("raw", "raw", (None, None), "not needed"),
        ("raw", "one", (None, 5), "not needed"),
        ("one", "raw", (5, None), "not needed"),
        ("one", "one", (None, None), "same"),
        ("one", "two", (5, 5), "same"),
        ("one", "two", (5, None), "unknown"),
        ("one", "two", (None, 5), "unknown"),
        ("one", "two", (None, None), "unknown"),
    ],
)
def test_a_check_says_what_it_knows_of_the_epochs(
    left: str, right: str, epochs: tuple[int | None, int | None], expected: str
) -> None:
    one = _prepared([1.0, 2.0])
    two = one.model_copy(update={"operation": OperationRef(name="smooth", digest=H1)})
    signals = {"raw": _raw([1.0, 2.0]), "one": one, "two": two}
    check = compare_signals(signals[left], signals[right], epochs=epochs)
    assert check.epoch_check == expected


def test_the_message_of_a_difference_names_unknown_epochs() -> None:
    one = _prepared([1.0, 2.0])
    two = _prepared([1.0, 3.0]).model_copy(
        update={"operation": OperationRef(name="smooth", digest=H1)}
    )
    with pytest.raises(AssertionError, match="numerics epochs of the two results are not known"):
        assert_signal_equal(one, two)
    with pytest.raises(AssertionError) as known:
        assert_signal_equal(one, two, epochs=(5, 5))
    assert "numerics epochs" not in str(known.value)


def test_stored_signals_are_compared_with_the_asked_aspects_tolerance_and_epochs(
    tmp_path: Path,
) -> None:
    """The comparison by id takes what the caller asked for and knows the epochs of the steps."""
    store = ObjectStore(root=tmp_path)
    source = store.put(_raw([1.0, 3.0, 2.0, 5.0, 4.0, 6.0]))
    workspace = Workspace(store=store, plans=PlanStore(root=tmp_path))

    def smoothed(window: int) -> str:
        step = Smooth(source=source, method=MovingAverage(window=window))
        PlanStore(root=tmp_path).put(step)
        return store.put(document_of(workspace.run(step)[1]))

    old, other = smoothed(3), smoothed(5)
    assert compare_stored(old, other, workspace).epoch_check == "same"
    assert compare_stored(old, other, workspace, aspects=("units",)).same
    loose = Tolerance(kind="rtol", atol=100.0)
    assert compare_stored(old, other, workspace, tolerance=loose).same


def test_a_refused_comparison_says_what_to_do(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    table = DerivedTable.model_construct(operation=OperationRef(name="t", digest=H0))
    workspace = Workspace(store=store, documents={H0: table})
    with pytest.raises(LineageError) as raised:
        compare_stored(store.put(_raw()), H0, workspace)
    assert raised.value.next_step == "name two signals"
