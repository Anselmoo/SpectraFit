"""Long-format results and `orient` with an exact inverse.

"Bit for bit" compares every float as its IEEE-754 binary64 pattern (`struct.pack("<d")`), rows
in order, so a NaN sigma (also one with a payload) and ``-0.0`` count as equal only to
themselves. Model `==` is never used on tables: NaN would make equal tables unequal.
"""

import itertools
import os
import struct
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import timedelta
from types import SimpleNamespace
from typing import ClassVar, Final, cast, get_args, override

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, ValidationError

from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import build_cli, run_cli
from spectrafit.fitting import ItemStatus
from spectrafit.project.conditions import Condition
from spectrafit.project.uncertainty import NoSigmaReason, SigmaMethod
from spectrafit.report import orient as orient_module
from spectrafit.report.orient import (
    AXES,
    MAX_FACE_CELLS,
    Axis,
    Engine,
    Face,
    Lattice,
    Levels,
    LongRow,
    LongTable,
    OrientError,
    OrientSpec,
    PyarrowExtraMissingError,
    WideTable,
    inverse_spec,
    orient,
    pivot,
    unpivot,
)
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit

RUN: Final = "01JD0000000000000000000000"
RUNS: Final = (RUN, "01JD0000000000000000000001", "01JDZZZZZZZZZZZZZZZZZZZZZZ")
NAN_PAYLOAD: Final = struct.unpack("<d", struct.pack("<Q", 0x7FF8_0000_0000_1234))[0]
STATUSES: Final = frozenset(get_args(ItemStatus.__value__))
METHODS: Final[tuple[SigmaMethod, ...]] = ("t0_covariance_scaled", "profile_likelihood")
PROPERTY: Final = settings(max_examples=150, deadline=timedelta(seconds=5))

type Bits = tuple[Bits, ...] | bytes | str | int | None
"""A value with every float replaced by its binary64 bytes."""


def _bits(value: object) -> Bits:
    """Make a value comparable bit for bit.

    Args:
        value (object): A dumped model value.

    Returns:
        Bits: The value with each float as its ``<d`` bytes and each mapping as sorted pairs.
    """
    if isinstance(value, float):
        return struct.pack("<d", value)
    if isinstance(value, Mapping):
        return tuple((str(key), _bits(item)) for key, item in sorted(value.items()))
    if isinstance(value, Sequence) and not isinstance(value, str):
        return tuple(_bits(item) for item in value)
    assert value is None or isinstance(value, str | int)
    return value


@contextmanager
def _refused(message: str) -> Generator[None]:
    """Expect a refusal: a value error with exactly this message, else one at this field.

    Args:
        message (str): The whole message of a value error, or the field of any other error.

    Yields:
        None: The block that must be refused.
    """
    with pytest.raises(ValidationError) as info:
        yield
    first = info.value.errors()[0]
    if first["type"] == "value_error":
        assert first["msg"] == f"Value error, {message}"
    else:
        assert message in {str(part) for part in first["loc"]}


def _same_bits(left: BaseModel, right: BaseModel) -> bool:
    return type(left) is type(right) and _bits(left.model_dump()) == _bits(right.model_dump())


def _row(
    item: str, quantity: str, method: SigmaMethod, value: float, /, **fields: object
) -> LongRow:
    payload = {"sigma": 0.01, "unit": "eV", "status": "ok", "provenance_id": RUN, **fields}
    return LongRow.model_validate(
        {"item": item, "quantity": quantity, "sigma_method": method, "value": value, **payload}
    )


def _failed(item: str, status: ItemStatus = "failed") -> LongRow:
    return LongRow(item=item, unit="", status=status, reason="no convergence", provenance_id=RUN)


def _wide_specs() -> list[OrientSpec]:
    """List every wide spec: each order of the axes, cut once into rows and cols.

    Returns:
        list[OrientSpec]: Specs, some of them equal.
    """
    return [
        OrientSpec(face="wide", rows=order[:cut], cols=order[cut:])
        for order in itertools.permutations(AXES)
        for cut in range(len(AXES) + 1)
    ]


WIDE_SPECS: Final = _wide_specs()
ALL_SPECS: Final = [unpivot(), *WIDE_SPECS]


def _lattice() -> LongTable:
    """3 datasets x 4 parameters x 2 sigma methods, 1 NaN sigma, 1 empty group (``ds3``/``eta``).

    Also one ``-0.0`` sigma, one NaN with a payload as a value, one no-sigma reason, a warning
    and a condition; the empty group is a declared (item, quantity) with no row.

    Returns:
        LongTable: 22 rows on 3 x 4 x 2 declared levels.
    """
    items = ("ds1", "ds2", "ds3")
    quantities = ("amplitude", "center", "sigma", "eta")
    levels = Levels(items=items, quantities=quantities, sigma_methods=METHODS)
    temperature = (Condition(name="temperature", value=295.0, sigma=0.5, unit="K"),)
    rows: list[LongRow] = []
    for i, item in enumerate(items):
        for j, quantity in enumerate(quantities):
            if (item, quantity) == ("ds3", "eta"):
                continue
            for k, method in enumerate(METHODS):
                value = 1.0 + i + 0.25 * j + 1e-17 * k
                fields: dict[str, object] = {"conditions": temperature}
                if (i, j, k) == (0, 1, 1):
                    fields["sigma"] = float("nan")
                if (i, j, k) == (1, 2, 0):
                    fields["sigma"] = -0.0
                if (i, j, k) == (1, 3, 1):
                    fields |= {"sigma": None, "no_sigma": "profile_not_closed"}
                if (i, j, k) == (2, 0, 0):
                    value = NAN_PAYLOAD
                if i == 2:
                    fields |= {"status": "warning", "reason": "not stationary"}
                rows.append(_row(item, quantity, method, value, **fields))
    return LongTable(levels=levels, rows=tuple(rows))


LATTICE: Final = _lattice()


@pytest.mark.parametrize("spec", ALL_SPECS, ids=str)
def test_orient_then_the_inverse_spec_gives_the_lattice_back_bit_for_bit(spec: OrientSpec) -> None:
    face = orient(LATTICE, spec)
    back = orient(face, inverse_spec(LATTICE))
    assert isinstance(back, LongTable)
    assert len(back.rows) == 3 * 4 * 2 - 2
    assert _same_bits(back, LATTICE)
    nan_sigma, negative_zero = back.rows[3].sigma, back.rows[12].sigma
    assert nan_sigma is not None
    assert negative_zero is not None
    assert struct.pack("<d", nan_sigma) == struct.pack("<d", float("nan"))
    assert struct.pack("<d", negative_zero) == struct.pack("<d", -0.0)


def test_the_empty_group_is_an_empty_row_of_the_face_and_stays_a_level() -> None:
    face = orient(LATTICE, pivot(("item", "quantity")))
    assert isinstance(face, WideTable)
    assert face.row_keys == tuple(
        itertools.product(LATTICE.levels.items, LATTICE.levels.quantities)
    )
    assert face.col_keys == tuple((method,) for method in METHODS)
    empty = face.row_keys.index(("ds3", "eta"))
    assert face.cells[empty] == (None, None)
    assert sum(cell is None for line in face.cells for cell in line) == 2
    back = orient(face, unpivot())
    assert isinstance(back, LongTable)
    assert back.levels.quantities[-1] == "eta"
    assert not any(row.item == "ds3" and row.quantity == "eta" for row in back.rows)


def test_a_face_cell_is_the_row_at_its_key() -> None:
    face = orient(LATTICE, pivot(("item",)))
    assert isinstance(face, WideTable)
    assert len(face.cells) == 3
    assert all(len(line) == 8 for line in face.cells)
    cell = face.cells[1][2 * 2 + 1]
    assert cell is not None
    assert (cell.item, cell.quantity, cell.sigma_method) == ("ds2", "sigma", "profile_likelihood")
    assert face.cells[2][3 * 2 :] == (None, None)


def test_the_bit_compare_tells_nan_payloads_and_signed_zeros_apart() -> None:
    plain = _row("a", "q", "profile_likelihood", 1.0, sigma=float("nan"))
    payload = _row("a", "q", "profile_likelihood", 1.0, sigma=NAN_PAYLOAD)
    assert _same_bits(plain, plain.model_validate(plain.model_dump()))
    assert not _same_bits(plain, payload)
    assert not _same_bits(
        _row("a", "q", "profile_likelihood", 0.0), _row("a", "q", "profile_likelihood", -0.0)
    )
    assert not _same_bits(plain, Levels(items=(), quantities=(), sigma_methods=()))


_ITEMS: Final = ("ds1", "ds2", "ds3", "ds4")
_QUANTITIES: Final = ("amplitude", "center", "fwhm", "eta")
_SIGMA_METHODS: Final = get_args(SigmaMethod.__value__)
_NO_SIGMA: Final = get_args(NoSigmaReason.__value__)
_SPECIAL: Final = (float("nan"), NAN_PAYLOAD, -float("nan"), -0.0, 0.0, float("inf"), 5e-324)

_values = st.one_of(st.floats(allow_nan=True, allow_infinity=True), st.sampled_from(_SPECIAL))
_sigmas = st.one_of(
    st.floats(min_value=0.0, allow_infinity=True),
    st.sampled_from((float("nan"), NAN_PAYLOAD, -0.0, 0.0, float("inf"))),
)


@st.composite
def _result_rows(draw: st.DrawFn, item: str, quantity: str, method: SigmaMethod) -> LongRow:
    status = draw(st.sampled_from(("ok", "warning")))
    with_sigma = draw(st.booleans())
    return LongRow(
        item=item,
        quantity=quantity,
        sigma_method=method,
        value=draw(_values),
        sigma=draw(_sigmas) if with_sigma else None,
        no_sigma=None if with_sigma else draw(st.sampled_from(_NO_SIGMA)),
        unit=draw(st.sampled_from(("", "eV", "a.u."))),
        status=status,
        reason=None if status == "ok" else "stationarity",
        provenance_id=draw(st.sampled_from(RUNS)),
        conditions=draw(st.sampled_from(((), (Condition(name="T", value=10.0, unit="K"),)))),
    )


@st.composite
def _tables(draw: st.DrawFn) -> LongTable:
    """Draw a small lattice: any levels, any subset of keys, result-less items, empty groups.

    Args:
        draw (st.DrawFn): Hypothesis' draw.

    Returns:
        LongTable: At most 4 x 4 x 4 keys.
    """
    levels = Levels(
        items=tuple(draw(st.lists(st.sampled_from(_ITEMS), unique=True, max_size=4))),
        quantities=tuple(draw(st.lists(st.sampled_from(_QUANTITIES), unique=True, max_size=4))),
        sigma_methods=tuple(
            draw(st.lists(st.sampled_from(_SIGMA_METHODS), unique=True, max_size=4))
        ),
    )
    rows: list[LongRow] = []
    for item in levels.items:
        if draw(st.integers(0, 4)) == 0:
            status = draw(st.sampled_from(("failed", "cancelled", "lost")))
            rows.append(_failed(item, status))
            continue
        for quantity, method in itertools.product(levels.quantities, levels.sigma_methods):
            if draw(st.booleans()):
                rows.append(draw(_result_rows(item, quantity, method)))
    return LongTable(levels=levels, rows=tuple(rows))


_specs = st.sampled_from(ALL_SPECS)


@PROPERTY
@given(table=_tables(), spec=_specs)
def test_any_lattice_comes_back_bit_for_bit_from_any_face(
    table: LongTable, spec: OrientSpec
) -> None:
    back = orient(orient(table, spec), inverse_spec(table))
    assert _same_bits(back, table)


@PROPERTY
@given(table=_tables(), first=_specs, second=_specs)
def test_a_face_turned_into_another_face_comes_back_bit_for_bit(
    table: LongTable, first: OrientSpec, second: OrientSpec
) -> None:
    face = orient(table, first)
    back = orient(orient(face, second), inverse_spec(face))
    assert _same_bits(back, face)
    assert _same_bits(orient(face, unpivot()), table)


@PROPERTY
@given(table=_tables(), spec=st.sampled_from(WIDE_SPECS))
def test_a_face_has_one_cell_per_key_and_keeps_every_row(
    table: LongTable, spec: OrientSpec
) -> None:
    face = orient(table, spec)
    assert isinstance(face, WideTable)
    assert len(face.cells) == len(face.row_keys)
    with_result = [row for row in table.rows if row.has_result]
    cells = [cell for line in face.cells for cell in line if cell is not None]
    assert len(cells) == len(with_result)
    assert all(any(cell is row for row in with_result) for cell in cells)
    assert face.without_result == tuple(row for row in table.rows if not row.has_result)


def test_every_row_has_value_sigma_or_reason_unit_status_and_provenance() -> None:
    table = LongTable(
        levels=LATTICE.levels,
        rows=(*LATTICE.rows[:16], _failed("ds3", "lost")),
    )
    for row in (*LATTICE.rows, *table.rows):
        assert row.status in STATUSES
        assert row.provenance_id in RUNS
        assert isinstance(row.unit, str)
        if row.has_result:
            assert row.value is not None
            assert (row.sigma is None) != (row.no_sigma is None)
        else:
            assert (row.value, row.sigma, row.no_sigma, row.quantity) == (None, None, None, None)
            assert row.reason == "no convergence"
    assert sorted(STATUSES) == ["cancelled", "failed", "lost", "ok", "warning"]


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"value": None}, "a row of status ok has a quantity, a sigma method and a value"),
        ({"quantity": None}, "a row of status ok has a quantity, a sigma method and a value"),
        ({"sigma_method": None}, "a row of status ok has a quantity, a sigma method and a value"),
        (
            {"status": "warning", "reason": "w", "value": None},
            "a row of status warning has a quantity, a sigma method and a value",
        ),
        (
            {"no_sigma": "fixed"},
            "a row with a result has a sigma or a no-sigma reason, exactly one",
        ),
        ({"sigma": None}, "a row with a result has a sigma or a no-sigma reason, exactly one"),
        ({"sigma": -1e-300}, "a sigma is not negative"),
        ({"sigma": -float("inf")}, "a sigma is not negative"),
        ({"reason": "why"}, "a row of status ok has no reason"),
        ({"status": "warning"}, "a row of status warning has a reason"),
        (
            {"status": "failed", "reason": "boom"},
            "a row of status failed has no quantity, sigma method, value or sigma",
        ),
        ({"status": "unknown"}, "status"),
        ({"provenance_id": "run-1"}, "provenance_id"),
        ({"item": ""}, "item"),
        ({"quantity": ""}, "quantity"),
        ({"unit": None}, "unit"),
        (
            {"unit": " eV"},
            "text must be one line, without control or format characters or outer white space",
        ),
        ({"extra": 1}, "extra"),
    ],
)
def test_a_row_against_its_status_is_refused(fields: dict[str, object], match: str) -> None:
    with _refused(match):
        _row("ds1", "center", "profile_likelihood", 1.0, **fields)


@pytest.mark.parametrize("status", ["failed", "cancelled", "lost"])
@pytest.mark.parametrize(
    "fields",
    [
        {"value": 1.0},
        {"sigma": 0.1},
        {"no_sigma": "fixed"},
        {"quantity": "center"},
        {"sigma_method": "profile_likelihood"},
    ],
)
def test_a_row_without_result_carries_no_number(status: str, fields: dict[str, object]) -> None:
    payload = {"item": "ds1", "unit": "", "status": status, "reason": "x", "provenance_id": RUN}
    with _refused(f"a row of status {status} has no quantity, sigma method, value or sigma"):
        LongRow.model_validate({**payload, **fields})


def test_a_row_without_a_unit_is_refused_and_an_empty_unit_is_one() -> None:
    payload = {"item": "ds1", "status": "lost", "reason": "x", "provenance_id": RUN}
    with _refused("unit"):
        LongRow.model_validate(payload)
    assert LongRow.model_validate({**payload, "unit": ""}).unit == ""


@pytest.mark.parametrize("status", ["failed", "cancelled", "lost"])
def test_a_row_without_result_has_the_items_reason(status: ItemStatus) -> None:
    with _refused(f"a row of status {status} has a reason"):
        LongRow(item="ds1", unit="", status=status, provenance_id=RUN)
    assert not _failed("ds1", status).has_result


def test_a_row_reads_its_coordinates() -> None:
    row = LATTICE.rows[0]
    assert [row.coordinate(axis) for axis in AXES] == ["ds1", "amplitude", METHODS[0]]
    assert [_failed("x").coordinate(axis) for axis in AXES] == ["x", None, None]


@pytest.mark.parametrize("axes", list(itertools.permutations(AXES)), ids=str)
def test_the_coordinate_getter_reads_what_coordinate_reads(axes: tuple[Axis, ...]) -> None:
    """The engines and the grid check read coordinates by field name; it is `coordinate`'s."""
    read = orient_module._coordinates(axes)  # noqa: SLF001  # pins the cast's invariant
    for row in (*LATTICE.rows, _failed("x")):
        assert read(row) == tuple(row.coordinate(axis) for axis in axes)


_ONCE: Final = "a key (item, quantity, sigma method) is given once"
_ALONE: Final = "an item without a result has one row and no other"
_ORDER: Final = "the rows are in table order: by item, quantity and sigma method"
_LEVELS: Final = Levels(items=("a", "b"), quantities=("q", "r"), sigma_methods=METHODS)


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        ((_row("c", "q", METHODS[0], 1.0),), "a row's item is one of the declared levels"),
        ((_row("a", "s", METHODS[0], 1.0),), "a row's quantity is one of the declared levels"),
        (
            (_row("a", "q", "engine_covariance", 1.0),),
            "a row's sigma_method is one of the declared levels",
        ),
        ((_row("a", "q", METHODS[0], 1.0), _row("a", "q", METHODS[0], 2.0)), _ONCE),
        ((_failed("a"), _failed("a")), _ONCE),
        ((_failed("a"), _row("a", "q", METHODS[0], 1.0)), _ALONE),
        ((_row("a", "q", METHODS[0], 1.0), _failed("a")), _ALONE),
        ((_row("b", "q", METHODS[0], 1.0), _row("a", "q", METHODS[0], 1.0)), _ORDER),
        ((_row("a", "r", METHODS[0], 1.0), _row("a", "q", METHODS[0], 1.0)), _ORDER),
        ((_row("a", "q", METHODS[1], 1.0), _row("a", "q", METHODS[0], 1.0)), _ORDER),
        ((_failed("b"), _failed("a")), _ORDER),
    ],
)
def test_a_table_off_its_levels_or_out_of_order_is_refused(
    rows: tuple[LongRow, ...], match: str
) -> None:
    with _refused(match):
        LongTable(levels=_LEVELS, rows=rows)


def test_a_table_in_order_is_taken_and_an_empty_table_is_one() -> None:
    rows = (_failed("a"), _row("b", "q", METHODS[1], 1.0), _row("b", "r", METHODS[0], 1.0))
    assert LongTable(levels=_LEVELS, rows=rows).rows == rows
    assert LongTable(levels=_LEVELS, rows=()).rows == ()


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"items": ("a", "a")}, "the item levels are unique"),
        ({"quantities": ("q", "q")}, "the quantity levels are unique"),
        ({"sigma_methods": (METHODS[0], METHODS[0])}, "the sigma_method levels are unique"),
        ({"items": ("",)}, "the item levels hold no empty name"),
        ({"quantities": ("",)}, "the quantity levels hold no empty name"),
    ],
)
def test_levels_given_twice_or_empty_are_refused(fields: dict[str, object], match: str) -> None:
    payload = {"items": ("a",), "quantities": ("q",), "sigma_methods": (), **fields}
    with _refused(match):
        Levels.model_validate(payload)


def test_levels_name_their_keys_with_empty_groups() -> None:
    assert _LEVELS.keys(("quantity", "item")) == (("q", "a"), ("q", "b"), ("r", "a"), ("r", "b"))
    assert _LEVELS.keys(()) == ((),)
    assert _LEVELS.of("sigma_method") == METHODS


def test_levels_count_their_keys_without_building_them() -> None:
    assert _LEVELS.count(("quantity", "item")) == len(_LEVELS.keys(("quantity", "item"))) == 4
    assert _LEVELS.count(()) == 1
    assert _LEVELS.count(AXES) == 8


_OVER_CAP: Final = f"a wide face holds at most {MAX_FACE_CELLS} cells"


def _over_cap_levels() -> Levels:
    """Levels whose wide face is twice the cap: 2**11 items x 2**10 quantities x 2 methods.

    Returns:
        Levels: 3 074 names whose product is 2**22 cells.
    """
    return Levels(
        items=tuple(f"i{n}" for n in range(2**11)),
        quantities=tuple(f"q{n}" for n in range(2**10)),
        sigma_methods=METHODS,
    )


@pytest.mark.parametrize("engine", get_args(Engine.__value__))
def test_a_face_above_the_cell_cap_is_refused_before_it_is_built(engine: Engine) -> None:
    levels = _over_cap_levels()
    assert levels.count(AXES) == 2 * MAX_FACE_CELLS == 2**22
    table = LongTable(levels=levels, rows=())
    tracemalloc.start()
    try:
        with pytest.raises(OrientError) as raised:
            orient(table, pivot(("item",)), engine=engine)
        with _refused(_OVER_CAP):
            WideTable.model_validate({"levels": levels, "spec": pivot(("item",)), "cells": ()})
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert str(raised.value) == (
        f"{_OVER_CAP}. Next step: orient a part of the lattice, or keep the long table."
    )
    assert peak < 2**20
    assert orient(table, unpivot()) is table


def test_a_face_at_the_cell_cap_is_built_and_one_cell_more_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = LongTable(levels=_LEVELS, rows=(_row("b", "q", METHODS[0], 1.0),))
    monkeypatch.setattr(orient_module, "MAX_FACE_CELLS", 8)
    face = orient(table, pivot(("item",)))
    assert isinstance(face, WideTable)
    assert WideTable.model_validate(dict(face)) == face
    monkeypatch.setattr(orient_module, "MAX_FACE_CELLS", 7)
    with pytest.raises(OrientError):
        orient(table, pivot(("item",)))
    with _refused(_OVER_CAP):
        WideTable.model_validate(dict(face))


_WIDE: Final = "a wide table has a wide spec without levels; it holds the levels itself"
_GRID: Final = "the grid has one line per row key and one cell per column key"
_KEY: Final = "a cell sits at the key of its own coordinates"


def _face(**fields: object) -> dict[str, object]:
    table = LongTable(levels=_LEVELS, rows=(_failed("a"), _row("b", "q", METHODS[0], 1.0)))
    face = orient(table, pivot(("item",)))
    assert isinstance(face, WideTable)
    return {**dict(face), **fields}


def test_rows_without_a_result_out_of_item_order_are_refused() -> None:
    face = orient(LongTable(levels=_LEVELS, rows=(_failed("a"), _failed("b"))), pivot(AXES))
    assert isinstance(face, WideTable)
    assert face.cells == ((None,),) * 8
    with _refused("the rows without a result are in item order"):
        WideTable.model_validate({**dict(face), "without_result": (_failed("b"), _failed("a"))})


def test_a_valid_face_is_taken() -> None:
    face = WideTable.model_validate(_face())
    assert face.row_keys == (("a",), ("b",))
    assert face.col_keys[:2] == (("q", METHODS[0]), ("q", METHODS[1]))
    assert face.cells[0] == (None,) * 4


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"spec": unpivot()}, _WIDE),
        ({"spec": pivot(("item",))}, None),
        (
            {"spec": inverse_spec(orient(LongTable(levels=_LEVELS, rows=()), pivot(("item",))))},
            _WIDE,
        ),
        ({"cells": ((None,) * 4,)}, _GRID),
        ({"cells": ((None,) * 4, (None,) * 3)}, _GRID),
        ({"cells": ((None,) * 4, (None, _row("b", "q", METHODS[0], 1.0), None, None))}, _KEY),
        ({"cells": ((_row("b", "q", METHODS[0], 1.0), None, None, None), (None,) * 4)}, _KEY),
        (
            {"without_result": (_row("a", "q", METHODS[0], 1.0),)},
            "only rows without a result sit outside the grid",
        ),
        ({"without_result": (_failed("b"),)}, "the rows of the face do not make a long table"),
    ],
)
def test_a_face_off_its_keys_is_refused(fields: dict[str, object], match: str | None) -> None:
    if match is None:
        assert WideTable.model_validate(_face(**fields)).spec == pivot(("item",))
        return
    with _refused(match):
        WideTable.model_validate(_face(**fields))


@pytest.mark.parametrize(
    "without_result",
    [(_failed("c"),), (_failed("a"), _failed("a"))],
    ids=["off the item levels", "an item twice"],
)
def test_rows_without_a_result_off_the_levels_or_twice_are_refused(
    without_result: tuple[LongRow, ...],
) -> None:
    with _refused("the rows of the face do not make a long table"):
        WideTable.model_validate(_face(without_result=without_result))


@pytest.mark.parametrize("spec", ALL_SPECS, ids=str)
def test_a_spec_round_trips_through_json_to_an_equal_spec(spec: OrientSpec) -> None:
    text = spec.model_dump_json()
    back = OrientSpec.model_validate_json(text)
    assert back == spec
    assert hash(back) == hash(spec)
    assert back.model_dump_json() == text
    assert "." not in text


@pytest.mark.parametrize("lattice", [LATTICE, *(orient(LATTICE, spec) for spec in WIDE_SPECS)])
def test_the_inverse_spec_round_trips_through_json(lattice: Lattice) -> None:
    spec = inverse_spec(lattice)
    assert OrientSpec.model_validate_json(spec.model_dump_json()) == spec


@pytest.mark.parametrize("rows", [(), ("item",), ("quantity", "item"), AXES])
def test_a_convenience_verb_returns_a_spec_never_a_table(rows: tuple[Axis, ...]) -> None:
    for spec in (pivot(rows), unpivot()):
        assert type(spec) is OrientSpec
        assert not isinstance(spec, LongTable | WideTable)
    wide = pivot(rows)
    assert wide.face == "wide"
    assert wide.rows == rows
    assert wide.cols == tuple(axis for axis in AXES if axis not in rows)
    assert unpivot() == OrientSpec(face="long")


_EACH: Final = "a wide spec puts each of item, quantity, sigma_method on rows or cols, once"


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"face": "long", "rows": ("item",)}, "a long spec names no axes"),
        ({"face": "long", "cols": ("quantity",)}, "a long spec names no axes"),
        ({"face": "wide", "rows": ("item",)}, _EACH),
        ({"face": "wide", "rows": AXES, "cols": ("item",)}, _EACH),
        (
            {
                "face": "long",
                "levels": {"items": ("a", "a"), "quantities": (), "sigma_methods": ()},
            },
            "the item levels are unique",
        ),
        ({"face": "pivot"}, "face"),
        ({"face": "wide", "rows": ("temperature",)}, "rows"),
    ],
)
def test_a_spec_that_cannot_be_inverted_is_refused(fields: dict[str, object], match: str) -> None:
    with _refused(match):
        OrientSpec.model_validate(fields)


def test_orient_to_long_returns_the_long_table_itself() -> None:
    assert orient(LATTICE, unpivot()) is LATTICE
    assert orient(LATTICE, inverse_spec(LATTICE)) is LATTICE


@pytest.mark.parametrize("spec", WIDE_SPECS, ids=str)
def test_the_inverse_spec_names_the_levels_and_so_the_empty_group(spec: OrientSpec) -> None:
    face = orient(LATTICE, spec)
    assert isinstance(face, WideTable)
    assert face.spec == spec
    assert inverse_spec(LATTICE) == OrientSpec(face="long", levels=LATTICE.levels)
    assert inverse_spec(face) == OrientSpec(
        face="wide", rows=spec.rows, cols=spec.cols, levels=LATTICE.levels
    )
    named = inverse_spec(face).levels
    assert named is not None
    assert ("ds3", "eta") in named.keys(("item", "quantity"))
    assert not any((row.item, row.quantity) == ("ds3", "eta") for row in LATTICE.rows)


@pytest.mark.parametrize("spec", [unpivot(), pivot(("item",))], ids=str)
def test_a_spec_for_other_levels_is_refused(spec: OrientSpec) -> None:
    other = OrientSpec.model_validate({**dict(spec), "levels": _LEVELS})
    with pytest.raises(OrientError) as info:
        orient(LATTICE, other)
    assert str(info.value) == (
        "the spec is for other levels than the lattice's. "
        "Next step: orient the lattice the spec came from, or drop its levels."
    )
    face = orient(LATTICE, pivot(("quantity",)))
    with pytest.raises(OrientError):
        orient(face, other)


@pytest.fixture(scope="module")
def pyarrow_loaded() -> None:
    """Import pyarrow once, outside any example's deadline, or skip without the extra."""
    pytest.importorskip("pyarrow")


@pytest.mark.usefixtures("pyarrow_loaded")
@PROPERTY
@given(table=_tables(), spec=st.sampled_from(WIDE_SPECS))
def test_the_pyarrow_engine_gives_the_reference_face_bit_for_bit(
    table: LongTable, spec: OrientSpec
) -> None:
    reference = orient(table, spec)
    arrow = orient(table, spec, engine="pyarrow")
    assert _same_bits(arrow, reference)
    assert isinstance(arrow, WideTable)
    assert isinstance(reference, WideTable)
    pairs = zip(itertools.chain(*arrow.cells), itertools.chain(*reference.cells), strict=True)
    assert all(left is right for left, right in pairs)
    assert _same_bits(orient(arrow, inverse_spec(table), engine="pyarrow"), table)


def test_the_pyarrow_engine_places_the_lattice_like_the_reference() -> None:
    pytest.importorskip("pyarrow")
    for spec in WIDE_SPECS:
        assert _same_bits(orient(LATTICE, spec, engine="pyarrow"), orient(LATTICE, spec))


def test_the_pyarrow_engine_without_the_extra_names_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    with pytest.raises(PyarrowExtraMissingError) as raised:
        orient(LATTICE, pivot(("item",)), engine="pyarrow")
    assert isinstance(raised.value, ImportError)
    assert str(raised.value) == (
        "the pyarrow engine of orient needs pyarrow, which the optional extra provides. "
        "Next step: pip install 'spectrafit[pyarrow]'."
    )
    assert orient(LATTICE, unpivot(), engine="pyarrow") is LATTICE


class _Oriented(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    face: Face


class _OrientWithPyarrow(Step):
    """A planted step that orients the lattice with the pyarrow engine, as a door would."""

    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "orient_planted"
    summary: ClassVar[str] = "Orient the test lattice with the pyarrow engine."
    output_model: ClassVar[type[BaseModel]] = _Oriented
    effect: ClassVar[Effect] = "view"

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Oriented:
        face = orient(LATTICE, pivot(("item",)), engine="pyarrow")
        return _Oriented(face="wide" if isinstance(face, WideTable) else "long")


def test_the_command_line_exits_unavailable_and_names_the_extra_without_pyarrow(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    command = ["report", "orient-planted"]
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    code = run_cli(build_cli([_OrientWithPyarrow]), command)
    captured = capsys.readouterr()
    assert (code, captured.out) == (codes.UNAVAILABLE, "")
    assert code == 69
    assert captured.err == (
        "the pyarrow engine of orient needs pyarrow, which the optional extra provides. "
        "Next step: pip install 'spectrafit[pyarrow]'.\n"
    )
    assert codes.exit_code_of_class(OrientError) == codes.DATA


@pytest.mark.usefixtures("pyarrow_loaded")
def test_the_command_line_orients_with_pyarrow_when_the_extra_is_there(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run_cli(build_cli([_OrientWithPyarrow]), ["report", "orient-planted"]) == codes.OK
    assert capsys.readouterr().err == ""


BENCH_ITEMS: Final = 10_000
BENCH_QUANTITIES: Final = 20
BENCH_ROWS: Final = BENCH_ITEMS * BENCH_QUANTITIES
BENCH_RUNS: Final = 5
MAX_SECONDS_PER_ROW: Final = 4e-6


def _bench_lattice() -> LongTable:
    """The large lattice: 10 000 items x 20 quantities x 1 sigma method, all ``ok``.

    Returns:
        LongTable: 200 000 long rows in table order.
    """
    items = tuple(f"ds{n}" for n in range(BENCH_ITEMS))
    quantities = tuple(f"q{n}" for n in range(BENCH_QUANTITIES))
    method: SigmaMethod = "t0_covariance_scaled"
    levels = Levels(items=items, quantities=quantities, sigma_methods=(method,))
    rows = tuple(
        LongRow(
            item=item,
            quantity=quantity,
            sigma_method=method,
            value=1.0,
            sigma=0.1,
            unit="eV",
            status="ok",
            provenance_id=RUN,
        )
        for item in items
        for quantity in quantities
    )
    return LongTable(levels=levels, rows=rows)


def _best_seconds(lattice: LongTable, engine: Engine) -> float:
    """Time ``orient`` to the item face: one warm-up, then the best of `BENCH_RUNS` runs.

    Args:
        lattice (LongTable): The lattice to orient.
        engine (Engine): The engine to time.

    Returns:
        float: The shortest wall time of one run, in seconds.
    """
    spec = pivot(("item",))
    face = orient(lattice, spec, engine=engine)
    assert isinstance(face, WideTable)
    times: list[float] = []
    for _ in range(BENCH_RUNS):
        start = time.perf_counter()
        orient(lattice, spec, engine=engine)
        times.append(time.perf_counter() - start)
    return min(times)


class _BenchTimes(BaseModel):
    """The best times of the benchmark child, in seconds per lattice."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pyarrow: float
    reference: float


_BENCH_CHILD: Final = """
import sys
assert sys.gettrace() is None, "the benchmark child is traced"
assert sys.monitoring.get_tool(sys.monitoring.COVERAGE_ID) is None, "the child is monitored"
from tests.test_orient import _BenchTimes, _bench_lattice, _best_seconds
lattice = _bench_lattice()
times = _BenchTimes(
    pyarrow=_best_seconds(lattice, "pyarrow"), reference=_best_seconds(lattice, "reference")
)
sys.stdout.write(times.model_dump_json())
"""


@pytest.mark.filterwarnings("ignore:record_property is incompatible with junit_family")
@pytest.mark.usefixtures("pyarrow_loaded")
def test_the_pyarrow_engine_orients_a_long_row_in_at_most_four_microseconds(
    request: pytest.FixtureRequest, record_property: Callable[[str, object], None]
) -> None:
    """The pyarrow engine takes at most 4 us per long row; reference reported only.

    The timing runs in a fresh process without coverage: tracing roughly triples both times
    (measured 5.2-5.8 us per row under ``--cov``, 2.1 us without), and ``no_cover`` does not
    stop it under xdist. The child asserts it is untraced; this test adds no coverage. Both
    times are test properties; ``record_property`` warns under the default ``xunit2`` JUnit
    family, which ``filterwarnings = error`` would turn into a failure.
    """
    coverage_env = ("COVERAGE_PROCESS_START", "COVERAGE_PROCESS_CONFIG", "COV_CORE_")
    env = {key: value for key, value in os.environ.items() if not key.startswith(coverage_env)}
    done = subprocess.run(  # noqa: S603  # fixed argv, the interpreter running the tests
        [sys.executable, "-c", _BENCH_CHILD],
        check=False,
        capture_output=True,
        cwd=request.config.rootpath,
        env=env,
    )
    assert done.returncode == 0, done.stderr.decode()
    times = _BenchTimes.model_validate_json(done.stdout)
    arrow = times.pyarrow / BENCH_ROWS
    reference = times.reference / BENCH_ROWS
    record_property("pyarrow_us_per_row", round(arrow * 1e6, 3))
    record_property("reference_us_per_row", round(reference * 1e6, 3))
    assert arrow <= MAX_SECONDS_PER_ROW, f"{arrow * 1e6:.2f} us per long row"


def test_importing_spectrafit_and_orient_does_not_import_pyarrow() -> None:
    """The base install works: pyarrow is imported only inside the engine.

    A fresh process imports ``spectrafit`` and ``spectrafit.report.orient`` and finds no
    ``pyarrow`` in ``sys.modules``; the locked dev environment has pyarrow, so a top-level
    import anywhere on that path fails this test.
    """
    code = (
        "import sys, spectrafit, spectrafit.report.orient; sys.exit(int('pyarrow' in sys.modules))"
    )
    done = subprocess.run(  # noqa: S603  # fixed argv, the interpreter running the tests
        [sys.executable, "-I", "-c", code], check=False, capture_output=True
    )
    assert done.returncode == 0, done.stderr.decode()


def _untyped(value: object) -> object:
    return value


def test_a_value_off_a_closed_set_reaches_assert_never_and_is_named() -> None:
    # An untyped caller can hand over a value outside a Literal or the Lattice union; each
    # match is exhaustive and its assert_never names the value it was given.
    bogus = _untyped("bogus")
    status, face, axis = cast("ItemStatus", bogus), cast("Face", bogus), cast("Axis", bogus)
    spec, lattice = (
        cast("OrientSpec", _untyped(SimpleNamespace(face="bogus", levels=None))),
        cast("Lattice", bogus),
    )
    calls = (
        lambda: orient_module._needs_reason(status),  # noqa: SLF001  # the guard is private by design
        lambda: orient_module._check_face_axes(face, ()),  # noqa: SLF001  # the guard is private by design
        lambda: LATTICE.rows[0].coordinate(axis),
        lambda: _LEVELS.of(axis),
        lambda: orient(LATTICE, spec),
        lambda: orient(lattice, unpivot()),
        lambda: inverse_spec(lattice),
        lambda: orient(LATTICE, pivot(("item",)), engine=cast("Engine", bogus)),
    )
    for call in calls:
        with pytest.raises(AssertionError, match="'bogus'"):
            call()
