"""Metamorphic relations for canonical JSON, content hashes, arrays, the log and SchemaVer.

Where the exact output is not known, a relation between two outputs is. Each
relation below is a Hypothesis test over generated inputs. A relation already pinned by a
test elsewhere is named in the third column instead of being repeated.

| module                       | relation                                                                                   | test |
|------------------------------|--------------------------------------------------------------------------------------------|------|
| schema.canonical             | output does not depend on dict insertion order, at any depth                               | test_canonical_ignores_key_order |
| schema.canonical             | output does not depend on the formatting of the parsed text                                | test_canonical_ignores_input_formatting |
| schema.canonical             | canonical bytes re-parse and re-canonicalise to themselves                                 | test_canonical_is_idempotent |
| schema.canonical             | a list or object wrapper embeds the inner bytes unchanged                                  | test_wrapping_embeds_the_inner_bytes |
| schema.canonical             | any finite JSON value writes and reads back                                                | test_canonical_json.py::test_round_trip_through_canonical_form |
| project.hashing              | the id does not depend on body key order                                                   | test_hash_ignores_body_key_order |
| project.hashing              | the id is `sha256:` plus 64 lowercase hex digits                                           | test_hash_has_the_documented_form |
| project.hashing              | another doc_type or another MODEL changes the id (same body)                               | test_hash_depends_on_doc_type_and_model |
| project.hashing              | a REVISION or ADDITION bump keeps the id, a MODEL bump or another doc_type changes it      | test_hash_follows_the_model_only |
| project.hashing              | a one-bit change of the body changes the id                                                | test_content_hash.py::test_one_last_bit_changes_the_hash |
| project.arrays, tiers        | copy.copy, copy.deepcopy and pickle keep equality, id and read-only arrays                 | test_copies_keep_equality_id_and_frozen_arrays |
| project.arrays, tiers        | flipping the sign of a zero keeps the id                                                   | test_the_sign_of_zero_never_changes_the_id |
| project.arrays               | freeze is idempotent                                                                       | test_freeze_is_idempotent |
| project.arrays, tiers        | changing one element to a different finite value changes the id                            | test_changing_one_element_changes_the_id |
| project.arrays               | negative zero is stored as zero                                                            | test_tiers.py::test_array_normalises_negative_zero |
| project.tiers                | pickle revalidates and keeps the tier                                                      | test_tiers.py::test_pickle_revalidates_and_keeps_the_tier |
| fitting (`fit_spectrum`)     | the fitted centre follows a shift of the x axis, within 1e-6 of the FWHM                    | test_the_fitted_centre_follows_a_shift_of_the_axis |
| fitting.area_ratio           | A/B times B/A is 1, and both have one relative error                                       | test_area_ratio.py::test_turning_the_ratio_around_keeps_its_relative_error |
| project.uncertainty          | rescaling one parameter's row and column (a unit change) leaves every correlation unchanged | test_correlation.py::test_rescaling_one_quantity_leaves_the_correlation_unchanged |
| project.uncertainty          | corr(a, b) == corr(b, a), within [-1, 1], and 1 for a quantity with itself                  | test_correlation.py::test_correlation_of_a_psd_matrix_is_symmetric_and_within_one |
| model.background             | the spread over variants ignores the order of the variants; a shift keeps the SD; a scale c scales it by abs(c) | test_background.py::test_spread_does_not_depend_on_the_order_of_the_variants |
| project.annotations          | entries for other targets and plain notes never change a target's QC state                 | test_foreign_entries_and_plain_notes_leave_the_qc_state_alone |
| project.annotations          | interleaving unrelated entries leaves QC state and notes of a target unchanged             | test_interleaving_unrelated_entries_changes_nothing |
| project.annotations          | retracting the live decision and issuing the same state again restores the QC state        | test_retract_and_reissue_restores_the_qc_state |
| project.annotations          | stale annotations are the live annotations whose target is not current                     | test_stale_annotations_are_the_live_notes_off_the_current_set |
| schema.version               | parse(str(v)) == v                                                                         | test_version_text_round_trips |
| schema.version               | v < v.bump(k) for MODEL, REVISION and ADDITION; bump("NONE") is v itself (documented)     | test_a_bump_moves_the_version_up |
| schema.version               | v.kind_to(v.bump(k)) == k, also for NONE                                                   | test_kind_to_names_the_bump |
| schema.version               | the order is the (MODEL, REVISION, ADDITION) tuple order                                   | test_order_is_the_tuple_order |
| schema.version               | kind_to raises ValueError exactly when the newer version is older                          | test_kind_to_raises_exactly_for_an_older_version |
| schema.version               | ordering is a total order consistent with equality                                         | test_schema_version.py::test_ordering_compares_model_then_revision_then_addition |
| schema.document (hash)       | an added optional field keeps the id; a MODEL bump changes it                              | test_content_hash.py::test_hash_stable_across_addition, ::test_hash_changes_across_model |

Two relations hold only in a weaker form, for a documented reason:

- `v < v.bump("NONE")` is false, because NONE returns the version itself; the test checks
  `v <= v.bump(k)` for every kind and the strict order for the other three.
- A float of 2^53 or more is written as plain digits and read back as a float, and a
  whole-valued float below that limit is read back as an int (see `parse_json`); the
  formatting and idempotence relations compare canonical bytes, never Python values.
"""  # noqa: E501  # the relation table is wide on purpose

import copy
import json
import math
import pickle
import random
import re
from datetime import UTC, datetime, timedelta
from typing import ClassVar, Final, Literal

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as npst
from pydantic import JsonValue

from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LorentzianPeak,
    ParameterSpec,
    qualified,
)
from spectrafit.project import (
    Annotation,
    LogEntry,
    QcState,
    RawSignal,
    Retraction,
    SourceFile,
    annotations_for,
    content_hash,
    content_hash_of_body,
    qc_state,
    stale_annotations,
)
from spectrafit.project.annotations import DecideQc, WithdrawQc
from spectrafit.project.arrays import freeze
from spectrafit.project.operation_log import Operation, operation_of
from spectrafit.schema import (
    CHANGE_ORDER,
    ChangeKind,
    SchemaVer,
    canonical_json,
    dump_body,
    parse_json,
)

_SAFE = 2**53 - 1
_ID = re.compile(r"sha256:[0-9a-f]{64}")

# ---------------------------------------------------------------- strategies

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
_json_objects = st.dictionaries(st.text(), _json_values, max_size=6)
_doc_types = st.from_regex(r"[a-z][a-z0-9_]{0,12}", fullmatch=True)
"""Names of the shape `Registry.register` accepts; the preimage separates fields by newline."""
_finite = st.floats(allow_nan=False, allow_infinity=False, min_value=-1e300, max_value=1e300)
_WINDOWS_DEVICES = frozenset(
    {"CON", "PRN", "AUX", "NUL"} | {f"{port}{n}" for port in ("COM", "LPT") for n in range(10)}
)


def _portable_stem(stem: str) -> bool:
    """Tell whether a file stem is allowed in a source path.

    Args:
        stem (str): A drawn file stem without extension.

    Returns:
        bool: False for a reserved Windows device name in any case, which `SourceFile` rejects.
    """
    return stem.upper() not in _WINDOWS_DEVICES


_stems = st.from_regex(r"[a-z0-9]{1,8}", fullmatch=True).filter(_portable_stem)
"""File stems for `SourceFile` paths; the reserved Windows device names are left out."""


def _shuffled(value: JsonValue, rng: random.Random) -> JsonValue:
    """Rebuild a JSON value with every object's keys inserted in another order.

    Returns:
        JsonValue: An equal value; list order is kept, dict order is not.
    """
    if isinstance(value, dict):
        items = [(key, _shuffled(item, rng)) for key, item in value.items()]
        rng.shuffle(items)
        return dict(items)
    if isinstance(value, list):
        return [_shuffled(item, rng) for item in value]
    return value


@st.composite
def _signal_fields(draw: st.DrawFn) -> dict[str, object]:
    size = draw(st.integers(min_value=2, max_value=8))
    values = st.lists(_finite, min_size=size, max_size=size)
    name = draw(_stems)
    digest = draw(st.binary(min_size=32, max_size=32)).hex()
    return {
        "axis": draw(values),
        "values": draw(values),
        "axis_unit": draw(st.sampled_from(["eV", "keV", "nm"])),
        "value_unit": draw(st.sampled_from(["a.u.", "counts"])),
        "source": SourceFile(path=f"raw/{name}.dat", sha256=f"sha256:{digest}"),
    }


_signals = _signal_fields().map(RawSignal.model_validate)


@pytest.mark.parametrize("stem", ["con", "PRN", "Aux", "nul", "com0", "com1", "LPT0", "lpt9"])
def test_the_stem_strategy_leaves_out_reserved_device_names(stem: str) -> None:
    assert not _portable_stem(stem)
    with pytest.raises(ValueError, match="reserved Windows device name"):
        SourceFile(path=f"raw/{stem}.dat", sha256=f"sha256:{'0' * 64}")


@pytest.mark.parametrize("stem", ["con1", "com10", "lpt10", "nul2", "a"])
def test_the_stem_strategy_keeps_stems_that_only_look_reserved(stem: str) -> None:
    assert _portable_stem(stem)
    assert SourceFile(path=f"raw/{stem}.dat", sha256=f"sha256:{'0' * 64}").path == f"raw/{stem}.dat"


# ---------------------------------------------------------------- canonical JSON


@given(value=_json_objects, rng=st.randoms(use_true_random=False))
def test_canonical_ignores_key_order(value: JsonValue, rng: random.Random) -> None:
    assert canonical_json(_shuffled(value, rng)) == canonical_json(value)


@given(
    value=_json_values,
    indent=st.one_of(st.none(), st.integers(min_value=0, max_value=4), st.just("\t")),
    separators=st.sampled_from([(",", ":"), (", ", ": "), (" , ", " : "), (",\t", ":\n")]),
    ensure_ascii=st.booleans(),
    sort_keys=st.booleans(),
)
def test_canonical_ignores_input_formatting(
    value: JsonValue,
    indent: int | str | None,
    separators: tuple[str, str],
    ensure_ascii: bool,  # noqa: FBT001  # a Hypothesis argument
    sort_keys: bool,  # noqa: FBT001  # a Hypothesis argument
) -> None:
    text = json.dumps(
        value,
        indent=indent,
        separators=separators,
        ensure_ascii=ensure_ascii,
        sort_keys=sort_keys,
    )
    assert canonical_json(parse_json(text.encode("utf-8"))) == canonical_json(value)


@given(value=_json_values)
def test_canonical_is_idempotent(value: JsonValue) -> None:
    once = canonical_json(value)
    assert canonical_json(parse_json(once)) == once


@given(value=_json_values, key=st.text())
def test_wrapping_embeds_the_inner_bytes(value: JsonValue, key: str) -> None:
    inner = canonical_json(value)
    assert canonical_json([value]) == b"[" + inner + b"]"
    assert canonical_json({key: value}) == b"{" + canonical_json(key) + b":" + inner + b"}"


# ---------------------------------------------------------------- hashing


@given(
    doc_type=_doc_types,
    model=st.integers(min_value=0, max_value=9),
    body=_json_objects,
    rng=st.randoms(use_true_random=False),
)
def test_hash_ignores_body_key_order(
    doc_type: str, model: int, body: dict[str, JsonValue], rng: random.Random
) -> None:
    shuffled = _shuffled(body, rng)
    assert isinstance(shuffled, dict)
    assert content_hash_of_body(doc_type, model, shuffled) == content_hash_of_body(
        doc_type, model, body
    )


@given(doc_type=_doc_types, model=st.integers(min_value=0, max_value=9), body=_json_objects)
def test_hash_has_the_documented_form(
    doc_type: str, model: int, body: dict[str, JsonValue]
) -> None:
    assert _ID.fullmatch(content_hash_of_body(doc_type, model, body))


@given(
    first=_doc_types,
    second=_doc_types,
    model=st.integers(min_value=0, max_value=9),
    other_model=st.integers(min_value=0, max_value=9),
    body=_json_objects,
)
def test_hash_depends_on_doc_type_and_model(
    first: str, second: str, model: int, other_model: int, body: dict[str, JsonValue]
) -> None:
    assume(first != second)
    assume(model != other_model)
    base = content_hash_of_body(first, model, body)
    assert content_hash_of_body(second, model, body) != base
    assert content_hash_of_body(first, other_model, body) != base


class _Revised(RawSignal):
    """The raw signal after a REVISION."""

    SCHEMA_VERSION: ClassVar[SchemaVer] = RawSignal.SCHEMA_VERSION.bump("REVISION")


class _Added(RawSignal):
    """The raw signal after an ADDITION."""

    SCHEMA_VERSION: ClassVar[SchemaVer] = RawSignal.SCHEMA_VERSION.bump("ADDITION")


class _Remodelled(RawSignal):
    """The raw signal after a MODEL change."""

    SCHEMA_VERSION: ClassVar[SchemaVer] = RawSignal.SCHEMA_VERSION.bump("MODEL")


class _Renamed(RawSignal):
    """The raw signal under another document type."""

    DOC_TYPE: ClassVar[str] = "renamed_signal"


@given(signal=_signals)
def test_hash_follows_the_model_only(signal: RawSignal) -> None:
    base = content_hash(signal)
    body = dump_body(signal)
    assert content_hash(_Revised.model_validate(body)) == base
    assert content_hash(_Added.model_validate(body)) == base
    assert content_hash(_Remodelled.model_validate(body)) != base
    assert content_hash(_Renamed.model_validate(body)) != base


# ---------------------------------------------------------------- arrays and tiers


@given(signal=_signals)
def test_copies_keep_equality_id_and_frozen_arrays(signal: RawSignal) -> None:
    base = content_hash(signal)
    # The pickle is our own, made a line earlier: no untrusted data is loaded.
    unpickled = pickle.loads(pickle.dumps(signal))  # noqa: S301
    for clone in (copy.copy(signal), copy.deepcopy(signal), unpickled):
        assert clone == signal
        assert content_hash(clone) == base
        for array in (clone.axis, clone.values):
            assert array.flags.writeable is False


@given(signal=_signals, size=st.integers(min_value=2, max_value=8), data=st.data())
def test_the_sign_of_zero_never_changes_the_id(
    signal: RawSignal, size: int, data: st.DataObject
) -> None:
    column = st.lists(st.one_of(st.just(0.0), _finite), min_size=size, max_size=size)
    mask = st.lists(st.booleans(), min_size=size, max_size=size)
    axis, values = data.draw(column), data.draw(column)
    negative_zero = math.copysign(0.0, -1.0)

    def flipped(items: list[float], flips: list[bool]) -> list[float]:
        return [
            negative_zero if item == 0.0 and flip else item
            for item, flip in zip(items, flips, strict=True)
        ]

    fields = dump_body(signal)
    plain = RawSignal.model_validate({**fields, "axis": axis, "values": values})
    negated = RawSignal.model_validate(
        {
            **fields,
            "axis": flipped(axis, data.draw(mask)),
            "values": flipped(values, data.draw(mask)),
        }
    )
    assert content_hash(negated) == content_hash(plain)
    assert negated.axis.tobytes() == plain.axis.tobytes()
    assert negated.values.tobytes() == plain.values.tobytes()


@given(
    array=npst.arrays(dtype=np.float64, shape=st.integers(min_value=0, max_value=20)),
)
def test_freeze_is_idempotent(array: npt.NDArray[np.float64]) -> None:
    once = freeze(array)
    twice = freeze(once)
    assert twice.tobytes() == once.tobytes()
    assert once.flags.writeable is False
    assert twice.flags.writeable is False


@given(
    signal=_signals,
    data=st.data(),
)
def test_changing_one_element_changes_the_id(signal: RawSignal, data: st.DataObject) -> None:
    field: Literal["axis", "values"] = data.draw(st.sampled_from(["axis", "values"]))
    column = list(getattr(signal, field))
    index = data.draw(st.integers(min_value=0, max_value=len(column) - 1))
    replacement = data.draw(_finite)
    # Distinct doubles have distinct shortest forms, so an exact inequality (zeros compared
    # as stored, both as 0.0) is all that is needed for the ids to differ.
    assume(replacement + 0.0 != column[index] + 0.0)
    column[index] = replacement
    changed = RawSignal.model_validate({**dump_body(signal), field: column})
    assert content_hash(changed) != content_hash(signal)


# ---------------------------------------------------------------- annotation log

_TARGETS = ("sha256:" + "11" * 32, "sha256:" + "22" * 32, "sha256:" + "33" * 32)
_STATES: tuple[QcState, ...] = ("unchecked", "passed", "failed", "superseded")
_FIRST = _TARGETS[0]
_OTHERS = _TARGETS[1:]
_MINUTES = 24 * 60

_KINDS: tuple[Literal["note", "qc"], ...] = ("note", "qc")

type _Event = tuple[Literal["note", "qc"], int, QcState]
type _Entry = Annotation | DecideQc | Retraction | WithdrawQc

_event = st.tuples(
    st.sampled_from(_KINDS),
    st.integers(min_value=0, max_value=5),
    st.sampled_from(_STATES),
)
_events = st.lists(_event, max_size=8)


def _created(minute: int) -> datetime:
    return datetime(2026, 11, 9, tzinfo=UTC) + timedelta(minutes=minute % _MINUTES)


def _build(
    events: list[_Event], targets: tuple[str, ...], start: int
) -> list[Annotation | DecideQc]:
    """Turn events into distinct entries; the minute makes each one unique.

    Returns:
        list[Annotation | DecideQc]: One entry per event, in order.
    """
    built: list[Annotation | DecideQc] = []
    for offset, (kind, which, state) in enumerate(events):
        target = targets[which % len(targets)]
        minute = start + offset
        created = _created(minute)
        if kind == "note":
            built.append(
                Annotation.model_validate(
                    {"target": target, "author": "a", "created": created, "text": f"note {minute}"}
                )
            )
        else:
            built.append(
                DecideQc.model_validate(
                    {
                        "target": target,
                        "state": state,
                        "author": "a",
                        "created": created,
                        "reason": f"reason {minute}",
                    }
                )
            )
    return built


def _key(decision: DecideQc) -> int:
    """Name a decision before it has an operation id, by the minute that makes it unique.

    Returns:
        int: 1 for the first minute of the day.
    """
    return 1 + 60 * decision.created.hour + decision.created.minute


def _taken_back(entry: Annotation | DecideQc, minute: int) -> Retraction | WithdrawQc:
    """Withdraw an entry.

    Returns:
        Retraction | WithdrawQc: The withdrawal. A decision is named by its `_key`, which
            `_operations` replaces with its operation id: that is known only in the finished log.
    """
    facts: dict[str, object] = {"author": "a", "created": _created(minute)}
    if isinstance(entry, Annotation):
        return Retraction.model_validate({"entry": content_hash(entry), **facts})
    return WithdrawQc.model_validate({"operation_id": _key(entry), **facts})


def _retractions(
    entries: list[Annotation | DecideQc], picks: list[int], start: int
) -> list[Retraction | WithdrawQc]:
    chosen = sorted({pick % len(entries) for pick in picks}) if entries else []
    return [_taken_back(entries[pick], start + n) for n, pick in enumerate(chosen)]


def _as_log(entries: list[_Entry]) -> list[LogEntry]:
    notes = [entry for entry in entries if isinstance(entry, Annotation | Retraction)]
    return [
        LogEntry(id=content_hash(entry), line=line, entry=entry)
        for line, entry in enumerate(notes, start=1)
    ]


def _operations(entries: list[_Entry]) -> tuple[Operation, ...]:
    """Record the QC steps among the entries as the operation log would.

    The log refuses a withdrawal that stands before its decision, so such a one is left out.

    Returns:
        tuple[Operation, ...]: One line per decision and per withdrawal, in order.
    """
    lines: list[Operation] = []
    ids: dict[int, int] = {}
    for entry in entries:
        step: DecideQc | WithdrawQc
        if isinstance(entry, DecideQc):
            step = entry
            ids[_key(entry)] = len(lines) + 1
        elif isinstance(entry, WithdrawQc) and entry.operation_id in ids:
            step = entry.model_copy(update={"operation_id": ids[entry.operation_id]})
        else:
            continue
        lines.append(operation_of(step, operation_id=len(lines) + 1, origin="human"))
    return tuple(lines)


@st.composite
def _sequence(draw: st.DrawFn, targets: tuple[str, ...], start: int) -> list[_Entry]:
    """Draw entries on the given targets followed by retractions of some of them.

    Returns:
        list[_Entry]: Entries in log order.
    """
    events: list[_Event] = draw(_events)
    entries = _build(events, targets, start)
    picks = draw(st.lists(st.integers(min_value=0, max_value=7), max_size=4))
    return [*entries, *_retractions(entries, picks, start + len(entries))]


@st.composite
def _sequence_with_live_decision(draw: st.DrawFn) -> list[_Entry]:
    """Draw a log on all targets that holds at least one unretracted QC decision on `_FIRST`.

    One drawn position is overwritten with a QC decision on `_FIRST` and is never retracted;
    every other entry, including later decisions on `_FIRST`, may still be retracted. The
    precondition is built in, not filtered for.

    Returns:
        list[_Entry]: Entries in log order.
    """
    events: list[_Event] = draw(st.lists(_event, min_size=1, max_size=8))
    kept = draw(st.integers(min_value=0, max_value=len(events) - 1))
    events[kept] = ("qc", _TARGETS.index(_FIRST), draw(st.sampled_from(_STATES)))
    entries = _build(events, _TARGETS, 0)
    picks = draw(st.lists(st.integers(min_value=0, max_value=7), max_size=4))
    picks = [pick for pick in picks if pick % len(entries) != kept]
    return [*entries, *_retractions(entries, picks, len(entries))]


@given(
    base=_sequence(_TARGETS, 0),
    foreign_events=_events,
    note_count=st.integers(min_value=0, max_value=3),
)
def test_foreign_entries_and_plain_notes_leave_the_qc_state_alone(
    base: list[_Entry], foreign_events: list[_Event], note_count: int
) -> None:
    before = [*base]
    foreign = _build(foreign_events, _OTHERS, 100)
    notes = _build([("note", 0, "unchecked")] * note_count, (_FIRST,), 200)
    after = [*base, *foreign, *notes]
    assert qc_state(_operations(after), _FIRST) == qc_state(_operations(before), _FIRST)
    assert annotations_for(_as_log(after), _FIRST) == (
        *annotations_for(_as_log(before), _FIRST),
        *notes,
    )


@given(
    own=_sequence((_FIRST,), 0),
    other=_sequence(_OTHERS, 100),
    data=st.data(),
)
def test_interleaving_unrelated_entries_changes_nothing(
    own: list[_Entry], other: list[_Entry], data: st.DataObject
) -> None:
    merged = list(own)
    for entry in other:
        merged.insert(data.draw(st.integers(min_value=0, max_value=len(merged))), entry)
    alone, mixed = _as_log(own), _as_log(merged)
    assert qc_state(_operations(merged), _FIRST) == qc_state(_operations(own), _FIRST)
    assert annotations_for(mixed, _FIRST) == annotations_for(alone, _FIRST)


@given(entries=_sequence_with_live_decision())
def test_retract_and_reissue_restores_the_qc_state(entries: list[_Entry]) -> None:
    withdrawn = {entry.operation_id for entry in entries if isinstance(entry, WithdrawQc)}
    live = [
        entry
        for entry in entries
        if isinstance(entry, DecideQc) and entry.target == _FIRST and _key(entry) not in withdrawn
    ]
    assert live, "the strategy plants a decision on _FIRST that is not withdrawn"
    latest = live[-1]
    state = qc_state(_operations(entries), _FIRST)
    assert state == latest.state
    withdrawal = _taken_back(latest, 500)
    reissued = latest.model_copy(update={"created": _created(501), "reason": "again"})
    assert qc_state(_operations([*entries, withdrawal, reissued]), _FIRST) == state
    # without the re-issue the decision is gone and the state is whatever came before it
    before = live[-2].state if len(live) > 1 else "unchecked"
    assert qc_state(_operations([*entries, withdrawal]), _FIRST) == before


@given(entries=_sequence(_TARGETS, 0), current=st.sets(st.sampled_from(_TARGETS)))
def test_stale_annotations_are_the_live_notes_off_the_current_set(
    entries: list[_Entry], current: set[str]
) -> None:
    log = _as_log(entries)
    live = frozenset(current)
    everything = stale_annotations(log, frozenset())
    assert stale_annotations(log, live) == tuple(
        note for note in everything if note.target not in live
    )
    assert stale_annotations(log, frozenset(_TARGETS)) == ()
    by_target = [note for target in _TARGETS for note in annotations_for(log, target)]
    assert sorted(note.text for note in everything) == sorted(note.text for note in by_target)


# ---------------------------------------------------------------- SchemaVer

_versions = st.builds(
    SchemaVer,
    model=st.integers(min_value=1, max_value=4),
    revision=st.integers(min_value=0, max_value=4),
    addition=st.integers(min_value=0, max_value=4),
)
_kinds = st.sampled_from(CHANGE_ORDER)


@given(
    version=st.builds(
        SchemaVer,
        model=st.integers(min_value=1, max_value=10**6),
        revision=st.integers(min_value=0, max_value=10**6),
        addition=st.integers(min_value=0, max_value=10**6),
    )
)
def test_version_text_round_trips(version: SchemaVer) -> None:
    assert SchemaVer.parse(str(version)) == version


@given(version=_versions, kind=_kinds)
def test_a_bump_moves_the_version_up(version: SchemaVer, kind: ChangeKind) -> None:
    bumped = version.bump(kind)
    assert version <= bumped
    if kind == "NONE":
        assert bumped == version
    else:
        assert version < bumped


@given(version=_versions, kind=_kinds)
def test_kind_to_names_the_bump(version: SchemaVer, kind: ChangeKind) -> None:
    assert version.kind_to(version.bump(kind)) == kind


@given(first=_versions, second=_versions)
def test_order_is_the_tuple_order(first: SchemaVer, second: SchemaVer) -> None:
    one = (first.model, first.revision, first.addition)
    two = (second.model, second.revision, second.addition)
    assert (first < second) == (one < two)
    assert (first <= second) == (one <= two)
    assert (first > second) == (one > two)
    assert (first >= second) == (one >= two)
    assert (first == second) == (one == two)


@given(older=_versions, newer=_versions)
def test_kind_to_raises_exactly_for_an_older_version(older: SchemaVer, newer: SchemaVer) -> None:
    if newer < older:
        with pytest.raises(ValueError, match="is older than"):
            older.kind_to(newer)
    else:
        assert older.kind_to(newer) in CHANGE_ORDER


type _PeakKind = type[GaussianPeak | LorentzianPeak]

#: Full width at half maximum per unit of ``sigma``, which is the half width of a Lorentzian.
_FWHM_PER_SIGMA: Final[dict[_PeakKind, float]] = {
    GaussianPeak: 2.0 * math.sqrt(2.0 * math.log(2.0)),
    LorentzianPeak: 2.0,
}
_SHIFT_CENTER: Final = 0.7
_SHIFT_SIGMA: Final = 1.5
_SHIFT_LIMIT: Final = 1e-6
"""The largest allowed gap in units of the FWHM."""


def _fitted_center(kind: _PeakKind, y: npt.NDArray[np.float64], shift: float) -> float:
    """Fit a peak on a constant to ``y`` on an axis moved by ``shift`` and return its centre.

    Args:
        kind (_PeakKind): The line shape.
        y (npt.NDArray[np.float64]): The values; the same whatever the shift.
        shift (float): What is added to every axis point and to the start centre.

    Returns:
        float: The fitted centre.
    """
    peak = kind(
        id="p",
        amplitude=ParameterSpec(value=40.0),
        center=ParameterSpec(value=_SHIFT_CENTER + 0.4 + shift),
        sigma=ParameterSpec(value=1.2 * _SHIFT_SIGMA, min=0.0),
    )
    background = ConstantBackground(id="bg", c=ParameterSpec(value=0.0))
    x = np.linspace(-10.0, 10.0, y.size) + shift
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(0.5,) * y.size,
        axis_unit="eV",
        value_unit="1",
    )
    result = fit_spectrum(FitRequest(model=FitModel(components=(peak, background)), data=data))
    assert result.outcome.success
    return next(p.value for p in result.outcome.parameters if p.name == qualified(peak, "center"))


@settings(deadline=None)
@given(
    kind=st.sampled_from([GaussianPeak, LorentzianPeak]),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
    shift=st.floats(min_value=-1e4, max_value=1e4),
)
def test_the_fitted_centre_follows_a_shift_of_the_axis(
    kind: _PeakKind, seed: int, shift: float
) -> None:
    r"""Moving the axis and the start by :math:`\Delta` moves the fitted centre by :math:`\Delta`.

    Both fits see the same noisy values, so they differ only by the rounding of the axis:
    at :math:`|x| \le 10^4` that is at most :math:`2^{-40} \approx 10^{-12}` per point, about
    :math:`3 \cdot 10^{-13}` of the smaller FWHM (3.0). The limit of :math:`10^{-6}` lies six
    orders above it, so it is feasible at every shift drawn here.
    """
    u = (np.linspace(-10.0, 10.0, 101) - _SHIFT_CENTER) / _SHIFT_SIGMA
    curve = np.exp(-0.5 * u**2) if kind is GaussianPeak else 1.0 / (1.0 + u**2)
    y = 50.0 * curve + 3.0 + 0.5 * np.random.default_rng(seed).standard_normal(u.size)
    moved, still = _fitted_center(kind, y, shift), _fitted_center(kind, y, 0.0)
    fwhm = _FWHM_PER_SIGMA[kind] * _SHIFT_SIGMA
    assert abs(moved - shift - still) <= _SHIFT_LIMIT * fwhm
