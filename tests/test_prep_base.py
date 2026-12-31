"""The prep pump: lineage, units, conditions, metadata and mask carried once."""

import ast
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel

import spectrafit.prep
from spectrafit.prep.base import (
    NoDocumentSourceError,
    PrepInputError,
    PrepPreview,
    SignalDocument,
    masked_of,
    merge_annotations,
    merged_signal,
    n_contrib_of,
    prepared_signal,
    preview_many,
    read_signal,
)
from spectrafit.prep.merge import Merge, merge_signals
from spectrafit.prep.time import ShiftT0, shift_t0
from spectrafit.project import OperationRef, PreparedSignal, RawSignal, SourceFile, content_hash
from spectrafit.project.annotations import Annotation
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import plan_hash
from spectrafit.project.metadata import Metadata, MetaItem, Note
from spectrafit.project.tiers import (
    SubtractionMismatchError,
    SubtractionRecord,
    check_subtraction_copy,
    declared_subtraction_of,
)
from spectrafit.steps import FetchDocument

SOURCE = SourceFile(path="raw/a.dat", sha256="sha256:" + "22" * 32)
ZERO = "sha256:" + "00" * 32
STEP = ShiftT0(source=ZERO, shift_ps=0.0)
STEP_OPERATION = OperationRef(name="shift_t0", digest=ZERO)


def _meta(*items: MetaItem, notes: tuple[Note, ...] = ()) -> Metadata:
    return Metadata.of(items=items, notes=notes)


def _item(key: str, value: str | float, unit: str | None = None) -> MetaItem:
    return MetaItem(key=key, value=value, unit=unit, source="file_header")


def _raw(
    *,
    values: tuple[float, ...] = (1.0, 2.0, 3.0),
    metadata: Metadata | None = None,
    conditions: tuple[Condition, ...] = (),
    axis_unit: str = "eV",
    value_unit: str = "a.u.",
) -> RawSignal:
    return RawSignal(
        axis=list(range(len(values))),
        values=list(values),
        axis_unit=axis_unit,
        value_unit=value_unit,
        source=SOURCE,
        conditions=conditions,
        metadata=metadata if metadata is not None else Metadata(),
    )


def _fetch(*signals: SignalDocument | Annotation) -> FetchDocument:
    table: dict[str, BaseModel] = {content_hash(signal): signal for signal in signals}
    return table.__getitem__


# --- one input --------------------------------------------------------------------------


def test_a_one_input_step_carries_units_conditions_and_metadata() -> None:
    cond = Condition(name="temperature", value=295.0, sigma=0.5, unit="K")
    meta = _meta(_item("sample", "Fe-S"), notes=(Note(text="beam dump", source="file_note"),))
    signal = _raw(metadata=meta, conditions=(cond,), axis_unit="keV", value_unit="counts")
    out = prepared_signal(
        STEP, content_hash(signal), signal, signal.axis + 1.0, signal.values, sigma=None
    )
    assert out.parents == (content_hash(signal),)
    assert (out.axis_unit, out.value_unit) == ("keV", "counts")
    assert out.conditions == (cond,)
    assert out.metadata == meta
    assert out.operation.name == "shift_t0"
    assert out.operation.digest == plan_hash(STEP)


def test_sigma_is_given_explicitly_never_copied_behind_the_steps_back() -> None:
    signal = _raw().model_copy(update={"sigma": np.array([0.1, 0.2, 0.3])})
    source = content_hash(signal)
    without = prepared_signal(STEP, source, signal, signal.axis, signal.values, sigma=None)
    assert without.sigma is None
    kept = prepared_signal(STEP, source, signal, signal.axis, signal.values, sigma=signal.sigma)
    assert kept.sigma is not None
    assert kept.sigma.tolist() == [0.1, 0.2, 0.3]


def test_the_mask_and_the_contributions_are_carried_when_the_points_are_the_same() -> None:
    prepared = PreparedSignal(
        parents=(ZERO,),
        axis=[0.0, 1.0, 2.0],
        values=[1.0, None, 3.0],
        axis_unit="eV",
        value_unit="a.u.",
        operation=STEP_OPERATION,
        masked=(1,),
        n_contrib=(2, 0, 2),
        birge=[1.0, None, 2.0],
    )
    out = prepared_signal(
        STEP, content_hash(prepared), prepared, prepared.axis, prepared.values, sigma=None
    )
    assert out.masked == (1,)
    assert out.n_contrib == (2, 0, 2)
    assert out.birge is not None
    assert np.isnan(out.birge[1])
    assert out.values.tolist()[0] == 1.0
    assert masked_of(prepared) == (1,)
    assert n_contrib_of(prepared) == (2, 0, 2)


def test_a_changed_point_count_drops_the_mask_unless_it_is_given() -> None:
    prepared = PreparedSignal(
        parents=(ZERO,),
        axis=[0.0, 1.0, 2.0],
        values=[1.0, 2.0, 3.0],
        axis_unit="eV",
        value_unit="a.u.",
        operation=STEP_OPERATION,
        masked=(1,),
        n_contrib=(2, 0, 2),
    )
    source = content_hash(prepared)
    shorter = prepared_signal(
        STEP, source, prepared, np.array([0.0, 2.0]), np.array([1.0, 3.0]), sigma=None
    )
    assert (shorter.masked, shorter.n_contrib, shorter.birge) == ((), (), None)
    given = prepared_signal(
        STEP,
        source,
        prepared,
        np.array([0.0, 2.0]),
        np.array([1.0, 3.0]),
        sigma=None,
        masked=(0,),
    )
    assert given.masked == (0,)


def test_a_raw_signal_has_no_mask_to_carry() -> None:
    signal = _raw()
    assert masked_of(signal) == ()
    assert n_contrib_of(signal) == ()
    out = prepared_signal(
        STEP, content_hash(signal), signal, signal.axis, signal.values, sigma=None
    )
    assert (out.masked, out.n_contrib, out.birge) == ((), (), None)


def test_a_one_input_step_refuses_a_signal_its_source_does_not_name() -> None:
    signal = _raw()
    with pytest.raises(PrepInputError) as error:
        prepared_signal(STEP, ZERO, signal, signal.axis, signal.values, sigma=None)
    assert str(error.value) == (
        f"shift_t0 was given {content_hash(signal)}, but its source is {ZERO}. "
        "Next step: apply the step to the signal its source names."
    )


# --- fan-in -----------------------------------------------------------------------------


def _merge(*signals: RawSignal) -> PreparedSignal:
    sources = tuple(content_hash(signal) for signal in signals)
    return merged_signal(
        STEP,
        sources,
        signals,
        signals[0].axis,
        signals[0].values,
        sigma=None,
    )


def test_a_fan_in_step_has_its_sources_as_parents_in_order() -> None:
    first, second, third = _raw(values=(1.0, 2.0, 3.0)), _raw(values=(4.0, 5.0, 6.0)), _raw()
    third = _raw(values=(7.0, 8.0, 9.0))
    out = _merge(second, first, third)
    assert out.parents == (content_hash(second), content_hash(first), content_hash(third))
    assert out.operation.name == "shift_t0"
    assert _merge(first, second).parents != _merge(second, first).parents


SHIRLEY = SubtractionRecord(method="shirley", program="Quillfit", version="2.3")
TOUGAARD = SubtractionRecord(method="tougaard", program="QUASES", version="7.0")


def _declared(values: tuple[float, ...], declaration: SubtractionRecord | None) -> RawSignal:
    return _raw(values=values).model_copy(update={"static_subtraction": declaration})


def test_a_one_input_step_carries_the_declared_static_subtraction() -> None:
    signal = _declared((1.0, 2.0, 3.0), SHIRLEY)
    out = prepared_signal(
        STEP, content_hash(signal), signal, signal.axis, signal.values, sigma=None
    )
    assert out.static_subtraction == SHIRLEY
    assert declared_subtraction_of(out) == SHIRLEY
    again = prepared_signal(STEP, content_hash(out), out, out.axis, out.values, sigma=None)
    assert again.static_subtraction == SHIRLEY


@given(st.lists(st.sampled_from([None, SHIRLEY, TOUGAARD]), min_size=2, max_size=4))
def test_a_fan_in_step_keeps_one_shared_declaration_and_refuses_any_other(
    declarations: list[SubtractionRecord | None],
) -> None:
    """A merge never drops a declaration nor claims one source's for all."""
    signals = tuple(
        _declared((float(i), float(i) + 1.0, float(i) + 2.0), declaration)
        for i, declaration in enumerate(declarations)
    )
    if all(declaration == declarations[0] for declaration in declarations):
        assert _merge(*signals).static_subtraction == declarations[0]
    else:
        with pytest.raises(
            SubtractionMismatchError, match="declared static subtraction"
        ) as refused:
            _merge(*signals)
        assert "(source 1)" in refused.value.problem


def test_a_copy_that_its_parents_do_not_declare_is_refused() -> None:
    declared = _declared((1.0, 2.0, 3.0), SHIRLEY)
    check_subtraction_copy(SHIRLEY, (declared,))
    check_subtraction_copy(None, (_raw(),))
    with pytest.raises(SubtractionMismatchError, match=r"\(none\) disagrees .* declares shirley"):
        check_subtraction_copy(None, (declared,))
    with pytest.raises(
        SubtractionMismatchError, match=r"tougaard by 'QUASES' '7.0'\) .* declares none"
    ):
        check_subtraction_copy(TOUGAARD, (_raw(),))
    with pytest.raises(SubtractionMismatchError):
        check_subtraction_copy(SHIRLEY, (declared, _raw(values=(4.0, 5.0, 6.0))))


def test_a_fan_in_step_passes_the_point_fields_through() -> None:
    first, second = _raw(values=(1.0, 2.0, 3.0)), _raw(values=(4.0, 5.0, 6.0))
    sources = (content_hash(first), content_hash(second))
    out = merged_signal(
        STEP,
        sources,
        (first, second),
        first.axis,
        np.array([1.0, np.nan, 3.0]),
        sigma=np.array([1.0, np.nan, 1.0]),
        masked=(1,),
        n_contrib=(2, 0, 2),
        birge=np.array([1.0, np.nan, 1.0]),
    )
    assert (out.masked, out.n_contrib) == ((1,), (2, 0, 2))
    assert out.sigma is not None
    assert out.birge is not None


def test_a_fan_in_step_refuses_one_source_and_repeated_sources() -> None:
    signal = _raw()
    source = content_hash(signal)
    with pytest.raises(PrepInputError) as few:
        merged_signal(STEP, (source,), (signal,), signal.axis, signal.values, sigma=None)
    assert str(few.value) == (
        "shift_t0 needs at least 2 sources, got 1. Next step: name 2 or more different signals."
    )
    with pytest.raises(PrepInputError) as twice:
        merged_signal(
            STEP, (source, source), (signal, signal), signal.axis, signal.values, sigma=None
        )
    assert str(twice.value) == (
        f"shift_t0 names the same source more than once: {source}. "
        "Next step: name each signal once."
    )


def test_a_fan_in_step_checks_every_source_hash_in_order() -> None:
    first, second = _raw(values=(1.0, 2.0, 3.0)), _raw(values=(4.0, 5.0, 6.0))
    a, b = content_hash(first), content_hash(second)
    with pytest.raises(PrepInputError) as error:
        merged_signal(STEP, (a, b), (first, first), first.axis, first.values, sigma=None)
    assert str(error.value) == (
        f"shift_t0 was given {a}, but its source 1 is {b}. "
        "Next step: apply the step to the signal its source names."
    )
    with pytest.raises(PrepInputError, match="has 2 sources but was given 1 signals"):
        merged_signal(STEP, (a, b), (first,), first.axis, first.values, sigma=None)


@pytest.mark.parametrize(
    ("kind", "axis_unit", "value_unit", "listing"),
    [
        ("axis", "keV", "a.u.", "'eV' (source 0), 'keV' (source 1)"),
        ("value", "eV", "counts", "'a.u.' (source 0), 'counts' (source 1)"),
    ],
)
def test_a_fan_in_step_refuses_disagreeing_units(
    kind: str, axis_unit: str, value_unit: str, listing: str
) -> None:
    first = _raw(values=(1.0, 2.0, 3.0))
    second = _raw(values=(4.0, 5.0, 6.0), axis_unit=axis_unit, value_unit=value_unit)
    with pytest.raises(PrepInputError) as error:
        _merge(first, second)
    assert str(error.value) == (
        f"shift_t0 sources disagree on the {kind} unit: {listing}. "
        f"Next step: convert the signals to one {kind} unit first."
    )


def test_a_one_input_step_can_name_the_unit_of_its_output() -> None:
    signal = _raw(value_unit="counts")
    source = content_hash(signal)
    named = prepared_signal(
        STEP, source, signal, signal.axis, signal.values, sigma=None, value_unit="counts/eV"
    )
    assert named.value_unit == "counts/eV"
    kept = prepared_signal(STEP, source, signal, signal.axis, signal.values, sigma=None)
    assert kept.value_unit == "counts"


def test_a_named_output_unit_replaces_only_the_value_unit_agreement_of_a_fan_in_step() -> None:
    first = _raw(values=(1.0, 2.0, 3.0), value_unit="counts")
    second = _raw(values=(4.0, 5.0, 6.0), value_unit="volts")
    sources = (content_hash(first), content_hash(second))
    out = merged_signal(
        STEP, sources, (first, second), first.axis, first.values, sigma=None, value_unit="-"
    )
    assert (out.axis_unit, out.value_unit) == ("eV", "-")
    other_axis = _raw(values=(4.0, 5.0, 6.0), axis_unit="keV", value_unit="volts")
    with pytest.raises(PrepInputError, match="disagree on the axis unit"):
        merged_signal(
            STEP,
            (sources[0], content_hash(other_axis)),
            (first, other_axis),
            first.axis,
            first.values,
            sigma=None,
            value_unit="-",
        )


# --- metadata propagation, once for every fan-in step ------------------------------------


def test_merge_keeps_agreeing_keys_and_flags_disagreeing_ones() -> None:
    a = _raw(
        values=(1.0, 2.0, 3.0), metadata=_meta(_item("sample", "A"), _item("temperature", 295))
    )
    b = _raw(
        values=(4.0, 5.0, 6.0), metadata=_meta(_item("sample", "A"), _item("temperature", 300))
    )
    merged = _merge(a, b).metadata
    assert merged.get("sample") == _item("sample", "A")
    assert merged.get("temperature") is None
    flagged = merged.get("temperature[*]")
    assert flagged is not None
    assert flagged.value == "295, 300"
    assert flagged.source == "reader_derived"
    assert [item.key for item in merged.items] == ["sample", "temperature[*]"]


def test_a_key_that_only_some_sources_have_is_flagged_not_kept() -> None:
    a = _raw(values=(1.0, 2.0, 3.0), metadata=_meta(_item("operator", "x")))
    b = _raw(values=(4.0, 5.0, 6.0))
    merged = _merge(a, b).metadata
    assert merged.get("operator") is None
    flagged = merged.get("operator[*]")
    assert flagged is not None
    assert flagged.value == "x"


def test_a_shared_unit_is_kept_on_the_flag_and_differing_units_drop_it() -> None:
    a = _raw(values=(1.0, 2.0, 3.0), metadata=_meta(_item("temperature", 295, "K")))
    b = _raw(values=(4.0, 5.0, 6.0), metadata=_meta(_item("temperature", 300, "K")))
    c = _raw(values=(7.0, 8.0, 9.0), metadata=_meta(_item("temperature", 27, "degC")))
    assert _merge(a, b).metadata.get("temperature[*]") == MetaItem(
        key="temperature[*]", value="295, 300", unit="K", source="reader_derived"
    )
    assert _merge(a, b, c).metadata.get("temperature[*]") == MetaItem(
        key="temperature[*]", value="295, 300, 27", unit=None, source="reader_derived"
    )


def test_the_same_value_with_a_different_unit_is_a_disagreement() -> None:
    a = _raw(values=(1.0, 2.0, 3.0), metadata=_meta(_item("temperature", 295, "K")))
    b = _raw(values=(4.0, 5.0, 6.0), metadata=_meta(_item("temperature", 295, "degC")))
    assert _merge(a, b).metadata.get("temperature") is None
    assert _merge(a, b).metadata.get("temperature[*]") is not None


def test_a_whole_float_and_the_same_integer_agree_but_a_boolean_does_not() -> None:
    one = _raw(values=(1.0, 2.0, 3.0), metadata=_meta(_item("flag", 1)))
    same = _raw(values=(4.0, 5.0, 6.0), metadata=_meta(_item("flag", 1.0)))
    boolean = _raw(
        values=(7.0, 8.0, 9.0),
        metadata=_meta(MetaItem(key="flag", value=True, source="file_header")),
    )
    assert _merge(one, same).metadata.get("flag") is not None
    flagged = _merge(one, boolean).metadata.get("flag[*]")
    assert flagged is not None
    assert flagged.value == "1, true"


def test_disagreement_listings_write_strings_numbers_and_booleans() -> None:
    a = _raw(
        values=(1.0, 2.0, 3.0),
        metadata=_meta(
            _item("a", "text"),
            _item("b", 2.5),
            MetaItem(key="c", value=False, source="user"),
        ),
    )
    b = _raw(
        values=(4.0, 5.0, 6.0),
        metadata=_meta(
            _item("a", "more"), _item("b", 3), MetaItem(key="c", value=True, source="user")
        ),
    )
    merged = _merge(a, b).metadata
    assert [(item.key, item.value) for item in merged.items] == [
        ("a[*]", "text, more"),
        ("b[*]", "2.5, 3"),
        ("c[*]", "false, true"),
    ]


def test_an_earlier_disagreement_flag_and_a_plain_key_do_not_clash() -> None:
    flagged = _raw(
        values=(1.0, 2.0, 3.0),
        metadata=_meta(MetaItem(key="temperature[*]", value="1, 2", source="reader_derived")),
    )
    plain = _raw(values=(4.0, 5.0, 6.0), metadata=_meta(_item("temperature", 3)))
    merged = _merge(flagged, plain).metadata
    assert [(item.key, item.value) for item in merged.items] == [("temperature[*]", "1, 2, 3")]


def test_notes_are_concatenated_in_source_order_tagged_with_their_source() -> None:
    a = _raw(
        values=(1.0, 2.0, 3.0),
        metadata=_meta(
            notes=(Note(text="one", source="file_note"), Note(text="two", source="user"))
        ),
    )
    older = "sha256:" + "ee" * 32
    b = _raw(
        values=(4.0, 5.0, 6.0),
        metadata=_meta(notes=(Note(text="three", source="agent", origin=older),)),
    )
    notes = _merge(a, b).metadata.notes
    assert [(n.text, n.source, n.origin) for n in notes] == [
        ("one", "file_note", content_hash(a)),
        ("two", "user", content_hash(a)),
        ("three", "agent", older),
    ]


def test_agreeing_conditions_are_kept_and_disagreeing_ones_move_to_metadata() -> None:
    kelvin = Condition(name="temperature", value=295.0, sigma=0.5, unit="K")
    hot = Condition(name="temperature", value=300.0, sigma=0.5, unit="K")
    pressure = Condition(name="pressure", value=1.0, unit="bar")
    a = _raw(values=(1.0, 2.0, 3.0), conditions=(kelvin, pressure))
    b = _raw(values=(4.0, 5.0, 6.0), conditions=(hot, pressure))
    out = _merge(a, b)
    assert out.conditions == (pressure,)
    flagged = out.metadata.get("temperature[*]")
    assert flagged == MetaItem(
        key="temperature[*]",
        value="295.0 +- 0.5, 300.0 +- 0.5",
        unit="K",
        source="reader_derived",
    )


def test_a_condition_only_some_sources_have_is_listed_not_kept() -> None:
    a = _raw(values=(1.0, 2.0, 3.0), conditions=(Condition(name="potential", value=0.1, unit="V"),))
    b = _raw(values=(4.0, 5.0, 6.0))
    out = _merge(a, b)
    assert out.conditions == ()
    assert out.metadata.get("potential[*]") is not None


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("Temperature (K)", "temperature_k"),
        ("2theta", "c_2theta"),
        ("  Beam  Energy ", "beam_energy"),
    ],
)
def test_a_condition_name_becomes_a_lower_snake_key(name: str, key: str) -> None:
    a = _raw(values=(1.0, 2.0, 3.0), conditions=(Condition(name=name, value=1.0, unit="u"),))
    b = _raw(values=(4.0, 5.0, 6.0), conditions=(Condition(name=name, value=2.0, unit="u"),))
    assert _merge(a, b).metadata.get(f"{key}[*]") is not None


@pytest.mark.parametrize(
    ("name", "message"),
    [
        (
            "\u03bc\u03bb",
            (
                "condition '\u03bc\u03bb' has no ASCII letter or digit to make a metadata "
                "key from. Next step: rename the condition with letters or digits."
            ),
        ),
        (
            "run_id",
            (
                "condition 'run_id' would make the reserved metadata key 'run_id'. "
                "Next step: rename the condition."
            ),
        ),
        (
            "Map definition",
            (
                "condition 'Map definition' would make the reserved metadata key "
                "'map_definition'. Next step: rename the condition."
            ),
        ),
    ],
)
def test_an_unusable_condition_name_is_refused(name: str, message: str) -> None:
    a = _raw(values=(1.0, 2.0, 3.0), conditions=(Condition(name=name, value=1.0, unit="u"),))
    b = _raw(values=(4.0, 5.0, 6.0), conditions=(Condition(name=name, value=2.0, unit="u"),))
    with pytest.raises(PrepInputError) as error:
        _merge(a, b)
    assert str(error.value) == message


def test_a_condition_and_a_metadata_key_cannot_make_the_same_flag() -> None:
    a = _raw(
        values=(1.0, 2.0, 3.0),
        metadata=_meta(_item("temperature", 1)),
        conditions=(Condition(name="temperature", value=1.0, unit="K"),),
    )
    b = _raw(
        values=(4.0, 5.0, 6.0),
        metadata=_meta(_item("temperature", 2)),
        conditions=(Condition(name="temperature", value=2.0, unit="K"),),
    )
    with pytest.raises(PrepInputError) as error:
        _merge(a, b)
    assert str(error.value) == (
        "condition 'temperature' and a metadata key both make the key 'temperature[*]'. "
        "Next step: rename the condition or the metadata key."
    )


@given(
    st.lists(
        st.tuples(
            st.sampled_from(["alpha", "beta", "gamma", "delta"]),
            st.one_of(st.integers(-5, 5), st.sampled_from(["x", "y"])),
        ),
        unique_by=lambda pair: pair[0],
        max_size=4,
    ),
    st.integers(2, 4),
)
def test_merging_copies_of_one_signal_keeps_all_its_metadata(
    pairs: list[tuple[str, int | str]], copies: int
) -> None:
    meta = Metadata.of(items=tuple(_item(key, value) for key, value in pairs))
    signals = tuple(_raw(values=(float(n), 2.0, 3.0), metadata=meta) for n in range(copies))
    conditions, merged = merge_annotations([content_hash(s) for s in signals], signals)
    assert conditions == ()
    assert merged == meta


# --- preview ----------------------------------------------------------------------------


def test_the_multi_source_preview_reads_every_source_in_order() -> None:
    first, second = _raw(values=(1.0, 2.0, 3.0)), _raw(values=(4.0, 5.0, 6.0))
    sources = (content_hash(first), content_hash(second))
    seen: list[tuple[SignalDocument, ...]] = []

    def apply(signals: tuple[SignalDocument, ...]) -> PreparedSignal:
        seen.append(signals)
        return merged_signal(STEP, sources, signals, signals[0].axis, signals[0].values, sigma=None)

    preview = preview_many(STEP, sources, _fetch(first, second), apply)
    assert isinstance(preview, PrepPreview)
    assert seen == [(first, second)]
    assert preview.content_id == content_hash(preview.signal)
    assert preview.signal.parents == sources


def test_the_multi_source_preview_needs_a_project_and_signals() -> None:
    first = _raw()
    sources = (content_hash(first), ZERO)

    def apply(signals: tuple[SignalDocument, ...]) -> PreparedSignal:  # pragma: no cover
        raise AssertionError(signals)

    with pytest.raises(NoDocumentSourceError, match="no project is open"):
        preview_many(STEP, sources, None, apply)
    note = Annotation.model_validate(
        {"target": ZERO, "author": "a", "created": "2026-11-14T00:00:00Z", "text": "t"}
    )
    with pytest.raises(PrepInputError) as error:
        preview_many(STEP, (ZERO,), _fetch_as(note, ZERO), apply)
    assert str(error.value) == (
        f"{ZERO} is not a signal, so shift_t0 cannot prepare it. "
        "Next step: pass the content id of a raw or prepared signal."
    )


def test_read_signal_returns_the_stored_signal() -> None:
    signal = _raw()
    assert read_signal(STEP, content_hash(signal), _fetch(signal)) == signal


def _fetch_as(document: BaseModel, content_id: str) -> FetchDocument:
    table: dict[str, BaseModel] = {content_id: document}
    return table.__getitem__


def test_shift_t0_goes_through_the_pump_and_keeps_everything_but_the_axis() -> None:
    cond = Condition(name="temperature", value=295.0, unit="K")
    meta = _meta(_item("sample", "Fe-S"))
    signal = _raw(metadata=meta, conditions=(cond,), axis_unit="ps").model_copy(
        update={"sigma": np.array([0.1, 0.2, 0.3])}
    )
    out = shift_t0(ShiftT0(source=content_hash(signal), shift_ps=2.0), signal)
    assert out.axis.tolist() == [2.0, 3.0, 4.0]
    assert out.sigma is not None
    assert out.sigma.tolist() == [0.1, 0.2, 0.3]
    assert (out.conditions, out.metadata) == ((cond,), meta)


def test_a_kept_metadata_key_and_a_disagreeing_condition_cannot_share_a_name() -> None:
    meta = _meta(_item("temperature", 295))
    a = _raw(
        values=(1.0, 2.0, 3.0),
        metadata=meta,
        conditions=(Condition(name="temperature", value=1.0, unit="K"),),
    )
    b = _raw(
        values=(4.0, 5.0, 6.0),
        metadata=meta,
        conditions=(Condition(name="temperature", value=2.0, unit="K"),),
    )
    with pytest.raises(PrepInputError) as error:
        _merge(a, b)
    assert str(error.value) == (
        "condition 'temperature' would make the key 'temperature[*]', which clashes with "
        "the metadata key 'temperature'. Next step: rename the condition or the metadata key."
    )


def _carrying_signal() -> PreparedSignal:
    return PreparedSignal(
        parents=(ZERO,),
        axis=[0.0, 1.0, 2.0],
        values=[1.0, None, 3.0],
        axis_unit="eV",
        value_unit="a.u.",
        operation=STEP_OPERATION,
        masked=(1,),
        n_contrib=(2, 0, 3),
        birge=[1.0, None, 2.0],
    )


def test_a_changed_point_count_drops_every_per_point_field() -> None:
    prepared = _carrying_signal()
    out = prepared_signal(
        STEP,
        content_hash(prepared),
        prepared,
        np.array([0.0, 2.0]),
        np.array([1.0, 3.0]),
        sigma=None,
    )
    assert (out.masked, out.n_contrib, out.birge) == ((), (), None)


def test_given_per_point_fields_replace_the_carried_ones() -> None:
    prepared = _carrying_signal()
    out = prepared_signal(
        STEP,
        content_hash(prepared),
        prepared,
        prepared.axis,
        prepared.values,
        sigma=None,
        masked=(0, 1),
        n_contrib=(5, 0, 6),
        birge=np.array([3.0, np.nan, 4.0]),
    )
    assert out.masked == (0, 1)
    assert out.n_contrib == (5, 0, 6)
    assert out.birge is not None
    assert out.birge[[0, 2]].tolist() == [3.0, 4.0]


def test_a_fan_in_step_refuses_as_many_sources_as_it_has_no_signals_for() -> None:
    first, second = _raw(values=(1.0, 2.0, 3.0)), _raw(values=(4.0, 5.0, 6.0))
    a, b = content_hash(first), content_hash(second)
    with pytest.raises(PrepInputError) as error:
        merged_signal(STEP, (a, b), (first,), first.axis, first.values, sigma=None)
    assert str(error.value) == (
        "shift_t0 has 2 sources but was given 1 signals. Next step: pass one signal per source."
    )


def test_the_output_units_are_the_units_of_the_sources() -> None:
    first = _raw(values=(1.0, 2.0, 3.0), axis_unit="keV", value_unit="counts")
    second = _raw(values=(4.0, 5.0, 6.0), axis_unit="keV", value_unit="counts")
    out = _merge(first, second)
    assert (out.axis_unit, out.value_unit) == ("keV", "counts")


def test_a_condition_without_sigma_is_listed_by_its_value_alone() -> None:
    a = _raw(values=(1.0, 2.0, 3.0), conditions=(Condition(name="angle", value=10.0, unit="deg"),))
    b = _raw(values=(4.0, 5.0, 6.0), conditions=(Condition(name="angle", value=20.0, unit="deg"),))
    flagged = _merge(a, b).metadata.get("angle[*]")
    assert flagged is not None
    assert flagged.value == "10.0, 20.0"


def test_a_disagreeing_condition_does_not_hide_a_later_agreeing_one() -> None:
    agree = Condition(name="zeta", value=1.0, unit="u")
    a = _raw(
        values=(1.0, 2.0, 3.0),
        conditions=(agree, Condition(name="angle", value=10.0, unit="deg")),
    )
    b = _raw(
        values=(4.0, 5.0, 6.0),
        conditions=(agree, Condition(name="angle", value=20.0, unit="deg")),
    )
    out = _merge(a, b)
    assert out.conditions == (agree,)
    assert out.metadata.get("angle[*]") is not None


def test_an_agreeing_condition_first_does_not_hide_a_later_disagreeing_one() -> None:
    agree = Condition(name="alpha", value=1.0, unit="u")
    a = _raw(
        values=(1.0, 2.0, 3.0),
        conditions=(agree, Condition(name="beta", value=10.0, unit="deg")),
    )
    b = _raw(
        values=(4.0, 5.0, 6.0),
        conditions=(agree, Condition(name="beta", value=20.0, unit="deg")),
    )
    out = _merge(a, b)
    assert out.conditions == (agree,)
    assert out.metadata.get("beta[*]") is not None


def test_merging_annotations_needs_one_source_per_signal() -> None:
    one, two = _raw(values=(1.0, 2.0, 3.0)), _raw(values=(4.0, 5.0, 6.0))
    with pytest.raises(ValueError, match="zip"):
        merge_annotations((content_hash(one),), (one, two))


def test_moved_points_carry_nothing_per_point_even_when_the_count_is_the_same() -> None:
    prepared = PreparedSignal(
        parents=(ZERO,),
        axis=[0.0, 1.0, 2.0],
        values=[1.0, None, 3.0],
        axis_unit="eV",
        value_unit="a.u.",
        operation=STEP_OPERATION,
        masked=(1,),
        n_contrib=(2, 0, 2),
        birge=[1.0, None, 2.0],
    )
    out = prepared_signal(
        STEP,
        content_hash(prepared),
        prepared,
        prepared.axis + 0.5,
        np.array([1.0, 2.0, 3.0]),
        sigma=None,
        moved=True,
    )
    assert (out.masked, out.n_contrib, out.birge) == ((), (), None)


PREP: Final = Path(spectrafit.prep.__file__).parent
PUMP: Final = "base.py"
METADATA_NAMES: Final = frozenset(
    {
        "Metadata",
        "MetaItem",
        "Note",
        "merge_annotations",
        "_common_unit",
        "_condition_key",
        "_condition_text",
        "_same_value",
        "_scalar_text",
    }
)


def _metadata_calls(source: str) -> list[str]:
    """Name every call that constructs or merges metadata, as ``Name`` or ``Name.attr``.

    Args:
        source (str): Python source text.

    Returns:
        list[str]: One entry per call whose callee is a name in `METADATA_NAMES` or an
            attribute of one (``Metadata.of``), in walk order.
    """
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        callee = node.func
        if isinstance(callee, ast.Name) and callee.id in METADATA_NAMES:
            found.append(callee.id)
        elif (
            isinstance(callee, ast.Attribute)
            and isinstance(callee.value, ast.Name)
            and callee.value.id in METADATA_NAMES
        ):
            found.append(ast.unparse(callee))
    return found


def test_metadata_is_merged_only_in_the_prep_pump() -> None:
    modules = {path.name: path.read_text(encoding="utf-8") for path in PREP.glob("*.py")}
    assert PUMP in modules
    assert len(modules) > 1
    assert _metadata_calls(modules[PUMP]) != []
    outside = {
        name: calls
        for name, text in modules.items()
        if name != PUMP and (calls := _metadata_calls(text))
    }
    assert outside == {}


def test_the_metadata_scan_sees_a_planted_merge() -> None:
    planted = (
        "def step(a, b):\n"
        "    note = Note(text='x', source='user')\n"
        "    kept = MetaItem(key='k', value=1, source='user')\n"
        "    return Metadata.of(items=(kept,), notes=(note,)), merge_annotations([], [])\n"
    )
    assert sorted(_metadata_calls(planted)) == sorted(
        ["Note", "MetaItem", "Metadata.of", "merge_annotations"]
    )
    assert _metadata_calls("def step(signal):\n    return signal.metadata.get('k')\n") == []


def test_the_merge_step_gets_its_metadata_from_the_pump() -> None:
    a = _raw(values=(1.0, 2.0, 3.0), metadata=_meta(_item("sample", "A"), _item("t", 1)))
    b = _raw(values=(4.0, 5.0, 6.0), metadata=_meta(_item("sample", "A"), _item("t", 2)))
    step = Merge(sources=(content_hash(a), content_hash(b)), weighting="equal")
    merged, _ = merge_signals(step, (a, b))
    assert merged.metadata == _merge(a, b).metadata
    assert [item.key for item in merged.metadata.items] == ["sample", "t[*]"]
