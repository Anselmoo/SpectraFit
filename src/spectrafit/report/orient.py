"""Long-format results and the one op that turns them into faces.

A `LongTable` is the lattice: its declared `Levels` (items, quantities, sigma methods) and one
`LongRow` per value with sigma, unit, status and provenance id (one row per item, quantity and
sigma method). A wide table is a view of it, never a second source: `orient(lattice,
spec)` turns a long or a wide table into the face its `OrientSpec` names, and
`orient(orient(table, spec), inverse_spec(table))` gives back ``table`` row for row and bit for
bit. A group with no rows stays in the declared levels, so a face keeps an empty row or column
for it and the round trip keeps it as well.

Rows of status ``ok`` and ``warning`` carry a value and either a sigma or a `NoSigmaReason`; rows
of ``failed``, ``cancelled`` and ``lost`` have no quantity, value or sigma, only the item's
reason (one row per item, as `spectrafit.fitting.batch.ParameterRow`). Numbers are kept as given: a
NaN sigma and a ``-0.0`` stay what they are in memory; the stored form is the work of the L3 table.

The engine can be chosen: `orient`
pivots with a pure-Python reference by default, or with pyarrow from the optional extra
``spectrafit[pyarrow]`` or polars from ``spectrafit[polars]`` (each imported only when asked
for; `PyarrowExtraMissingError` and `PolarsExtraMissingError` name their extra when it is
missing); all three give the same face.
The convenience verbs `pivot` and `unpivot` only build an `OrientSpec`; they never touch a table.
A wide face is capped at `MAX_FACE_CELLS` cells (`OrientError` above it).
"""

import itertools
import math
import operator
from collections.abc import Callable, Sequence
from typing import Final, Literal, Self, assert_never, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectrafit.errors import SpectraFitError
from spectrafit.fitting import ItemStatus
from spectrafit.project.conditions import Condition
from spectrafit.project.identities import RunId
from spectrafit.project.uncertainty import NoSigmaReason, SigmaMethod
from spectrafit.report.model import Line


class OrientError(SpectraFitError, ValueError):
    """A spec cannot orient a lattice: it was made for other levels."""


class PyarrowExtraMissingError(SpectraFitError, ImportError):
    """The optional ``pyarrow`` extra is not installed, so the pyarrow engine cannot run."""


class PolarsExtraMissingError(SpectraFitError, ImportError):
    """The optional ``polars`` extra is not installed, so the polars engine cannot run."""


type Engine = Literal["reference", "pyarrow", "polars"]
"""Which engine pivots: the pure-Python reference, pyarrow or polars; same results."""

type Axis = Literal["item", "quantity", "sigma_method"]
"""A coordinate of a long row that a face can put on its rows or its columns."""

type Face = Literal["long", "wide"]
"""The shape `orient` returns: the long table itself, or a grid of rows by columns."""

AXES: Final[tuple[Axis, ...]] = ("item", "quantity", "sigma_method")
"""Every axis, in the order of the long table's rows."""

MAX_FACE_CELLS: Final = 2**21
"""Cap on the cells of a wide face, the product of every axis's level count: 2**21, as
`spectrafit.reading.columns.MAX_TABLE_ROWS`. A face is refused above it before any grid or key is
built, so a few declared levels never allocate a product of them."""

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")
_NO_REASON: Final = "a row of status ok has no reason"


def _needs_reason(status: ItemStatus) -> bool:
    """Tell whether a row of a status carries the item's reason.

    Args:
        status (ItemStatus): The row's status.

    Returns:
        bool: False for ``ok``, True for every other status.
    """
    match status:
        case "ok":
            return False
        case "warning" | "failed" | "cancelled" | "lost":
            return True
        case _:
            assert_never(status)


class LongRow(BaseModel):
    """One value of the lattice with its sigma, unit, status and provenance.

    Attributes:
        item (Line): The dataset or batch item the value belongs to.
        quantity (Line | None): The fitted quantity; None exactly for a row without a result.
        sigma_method (SigmaMethod | None): How ``sigma`` was obtained or tried; None exactly for
            a row without a result.
        value (float | None): The value as computed; None exactly for a row without a result.
        sigma (float | None): The sigma as computed; a NaN, ``0.0`` and ``-0.0`` are kept as
            they are, only a negative sigma is refused.
        no_sigma (NoSigmaReason | None): Why there is no sigma; exactly one of ``sigma`` and
            ``no_sigma`` for a row with a result, neither for a row without one.
        unit (Line): Unit of value and sigma; required, empty for a dimensionless value or no
            result.
        status (ItemStatus): ``ok``, ``warning``, ``failed``, ``cancelled`` or ``lost``.
        reason (Line | None): The item's reason; None exactly for ``ok``.
        provenance_id (RunId): The run the value comes from.
        conditions (tuple[Condition, ...]): Measurement conditions as extra typed coordinates.

    Examples:
        >>> row = LongRow(
        ...     item="ds1",
        ...     quantity="center",
        ...     sigma_method="t0_covariance_scaled",
        ...     value=7113.2,
        ...     sigma=0.02,
        ...     unit="eV",
        ...     status="ok",
        ...     provenance_id="01JD0000000000000000000000",
        ... )
        >>> row.has_result
        True
    """

    model_config = _FROZEN

    item: Line = Field(min_length=1)
    quantity: Line | None = Field(default=None, min_length=1)
    sigma_method: SigmaMethod | None = None
    value: float | None = None
    sigma: float | None = None
    no_sigma: NoSigmaReason | None = None
    unit: Line
    status: ItemStatus
    reason: Line | None = Field(default=None, min_length=1)
    provenance_id: RunId
    conditions: tuple[Condition, ...] = ()

    @property
    def has_result(self) -> bool:
        """Tell whether the row carries a value.

        Returns:
            bool: True for ``ok`` and ``warning``.
        """
        return self.status in {"ok", "warning"}

    @model_validator(mode="after")
    def _check_row(self) -> Self:
        """Require the fields the status calls for.

        Returns:
            Self: The unchanged row.

        Raises:
            ValueError: A field is set or missing against the status, a row with a result has
                both or neither of sigma and a no-sigma reason, or the sigma is negative.
        """
        needs_reason = _needs_reason(self.status)
        if (self.reason is not None) != needs_reason:
            message = f"a row of status {self.status} has a reason" if needs_reason else _NO_REASON
            raise ValueError(message)
        if self.has_result:
            if self.quantity is None or self.sigma_method is None or self.value is None:
                message = (
                    f"a row of status {self.status} has a quantity, a sigma method and a value"
                )
                raise ValueError(message)
            if (self.sigma is None) == (self.no_sigma is None):
                message = "a row with a result has a sigma or a no-sigma reason, exactly one"
                raise ValueError(message)
        elif not (
            self.quantity is None
            and self.sigma_method is None
            and self.value is None
            and self.sigma is None
            and self.no_sigma is None
        ):
            message = f"a row of status {self.status} has no quantity, sigma method, value or sigma"
            raise ValueError(message)
        if self.sigma is not None and self.sigma < 0:
            message = "a sigma is not negative"
            raise ValueError(message)
        return self

    def coordinate(self, axis: Axis) -> str | None:
        """Read the row's coordinate on one axis.

        Args:
            axis (Axis): The axis.

        Returns:
            str | None: The coordinate; None on ``quantity`` and ``sigma_method`` for a row
                without a result.
        """
        match axis:
            case "item":
                return self.item
            case "quantity":
                return self.quantity
            case "sigma_method":
                return self.sigma_method
            case _:
                assert_never(axis)


def _unique(name: str, values: tuple[str, ...]) -> tuple[str, ...]:
    """Require that no level is given twice.

    Args:
        name (str): The axis, for the message.
        values (tuple[str, ...]): Its levels.

    Returns:
        tuple[str, ...]: The unchanged levels.

    Raises:
        ValueError: A level appears twice.
    """
    if len(set(values)) != len(values):
        message = f"the {name} levels are unique"
        raise ValueError(message)
    return values


class Levels(BaseModel):
    """The declared axes of a lattice; a level with no rows is an empty group, and is kept.

    Attributes:
        items (tuple[Line, ...]): The items, in table order.
        quantities (tuple[Line, ...]): The quantities, in table order.
        sigma_methods (tuple[SigmaMethod, ...]): The sigma methods, in table order.
    """

    model_config = _FROZEN

    items: tuple[Line, ...]
    quantities: tuple[Line, ...]
    sigma_methods: tuple[SigmaMethod, ...]

    @model_validator(mode="after")
    def _check_levels(self) -> Self:
        """Require unique, non-empty levels on every axis.

        Returns:
            Self: The unchanged levels.

        Raises:
            ValueError: A level is empty or given twice.
        """
        for axis in AXES:
            values = self.of(axis)
            if "" in values:
                message = f"the {axis} levels hold no empty name"
                raise ValueError(message)
            _unique(axis, values)
        return self

    def of(self, axis: Axis) -> tuple[str, ...]:
        """Read the levels of one axis.

        Args:
            axis (Axis): The axis.

        Returns:
            tuple[str, ...]: Its levels in table order.
        """
        match axis:
            case "item":
                return self.items
            case "quantity":
                return self.quantities
            case "sigma_method":
                return self.sigma_methods
            case _:
                assert_never(axis)

    def count(self, axes: tuple[Axis, ...]) -> int:
        """Count the keys of some axes without building them.

        Args:
            axes (tuple[Axis, ...]): The axes.

        Returns:
            int: The product of their level counts; 1 when ``axes`` is empty.
        """
        return math.prod(len(self.of(axis)) for axis in axes)

    def keys(self, axes: tuple[Axis, ...]) -> tuple[tuple[str, ...], ...]:
        """List every key of some axes: the product of their levels, empty groups included.

        Args:
            axes (tuple[Axis, ...]): The axes, outermost first.

        Returns:
            tuple[tuple[str, ...], ...]: One key per combination, in table order; one empty key
                when ``axes`` is empty.
        """
        return tuple(itertools.product(*(self.of(axis) for axis in axes)))


type Positions = tuple[dict[str, int], dict[str, int], dict[str, int]]
"""The position of each level on its axis, in `AXES` order; built once per validation or pivot."""


def _positions(levels: Levels) -> Positions:
    """Map every level to its position on its axis, so a row is placed in constant time.

    Args:
        levels (Levels): The declared levels.

    Returns:
        Positions: Per axis in `AXES` order, level to position.
    """
    items, quantities, methods = (
        {level: position for position, level in enumerate(levels.of(axis))} for axis in AXES
    )
    return items, quantities, methods


def _order(positions: Positions, row: LongRow) -> tuple[int, ...]:
    """Place a row in table order: by item, then quantity, then sigma method.

    A row without a result has only its item; it is its item's only row. A coordinate that is
    set and is not a level raises the lookup's `KeyError` (`_off_levels` names its axis).

    Args:
        positions (Positions): The level positions of the declared levels (`_positions`).
        row (LongRow): A row.

    Returns:
        tuple[int, ...]: The level positions of its coordinates that are set.
    """
    items, quantities, methods = positions
    key = [items[row.item]]
    if row.quantity is not None:
        key.append(quantities[row.quantity])
    if row.sigma_method is not None:
        key.append(methods[row.sigma_method])
    return tuple(key)


def _off_levels(positions: Positions, row: LongRow) -> str:
    """Name the first axis on which a row's coordinate is set and is not a level.

    Args:
        positions (Positions): The level positions of the declared levels (`_positions`).
        row (LongRow): A row that `_order` could not place.

    Returns:
        str: The refusal, naming the axis.
    """
    axis = next(
        axis
        for axis, found in zip(AXES, positions, strict=True)
        if (coordinate := row.coordinate(axis)) is not None and coordinate not in found
    )
    return f"a row's {axis} is one of the declared levels"


def _coordinates(axes: tuple[Axis, ...]) -> Callable[[LongRow], tuple[str | None, ...]]:
    """Read a row's coordinates on several axes at once, as `LongRow.coordinate` reads one.

    An axis is named as the `LongRow` field that `LongRow.coordinate` returns for it, so the
    getter reads the same values in C instead of one method call per axis; the cast states
    that invariant, which `tests/test_orient.py` pins against `LongRow.coordinate`.

    Args:
        axes (tuple[Axis, ...]): Two or more axes; a wide spec's rows then cols are all three.

    Returns:
        Callable[[LongRow], tuple[str | None, ...]]: The row's coordinates in ``axes`` order.
    """
    getter = operator.attrgetter(*axes)
    return cast("Callable[[LongRow], tuple[str | None, ...]]", getter)


type Grid = tuple[tuple[LongRow | None, ...], ...]
"""The cells of a face: one line per row key, one cell per column key."""


def _lines(flat: Sequence[LongRow | None], lines: int, width: int) -> Grid:
    """Cut the cells of a face, in row-key then column-key order, into its lines.

    Args:
        flat (Sequence[LongRow | None]): ``lines * width`` cells.
        lines (int): The number of row keys.
        width (int): The number of column keys; 0 gives ``lines`` empty lines.

    Returns:
        Grid: One line of ``width`` cells per row key.
    """
    return tuple(tuple(flat[line * width : (line + 1) * width]) for line in range(lines))


class LongTable(BaseModel):
    """The canonical long table: declared levels and one row per value, in table order.

    Attributes:
        levels (Levels): The lattice's axes; every row's coordinates are levels.
        rows (tuple[LongRow, ...]): The rows, ordered by item, quantity and sigma method; a
            key is given once, and an item without a result has that one row and no other.
    """

    model_config = _FROZEN

    levels: Levels
    rows: tuple[LongRow, ...]

    @model_validator(mode="after")
    def _check_rows(self) -> Self:
        """Require rows on the declared levels, each key once, in table order.

        Returns:
            Self: The unchanged table.

        Raises:
            ValueError: A coordinate is not a level, a key repeats, an item without a result
                has other rows, or the rows are out of order.
        """
        positions = _positions(self.levels)
        keys: list[tuple[int, ...]] = []
        without: set[str] = set()
        for row in self.rows:
            try:
                keys.append(_order(positions, row))
            except KeyError:
                raise ValueError(_off_levels(positions, row)) from None
            if not row.has_result:
                without.add(row.item)
        if len(set(keys)) != len(keys):
            message = "a key (item, quantity, sigma method) is given once"
            raise ValueError(message)
        if without and sum(row.item in without for row in self.rows) != len(without):
            message = "an item without a result has one row and no other"
            raise ValueError(message)
        if keys != sorted(keys):
            message = "the rows are in table order: by item, quantity and sigma method"
            raise ValueError(message)
        return self


class OrientSpec(BaseModel):
    """What `orient` makes: serialisable, hashable, and free of numbers.

    Attributes:
        face (Face): ``long``, or ``wide`` for a grid.
        rows (tuple[Axis, ...]): Axes on the grid's rows, outermost first; empty for ``long``.
        cols (tuple[Axis, ...]): Axes on the grid's columns, outermost first; empty for
            ``long``. A ``wide`` spec puts every axis on its rows or its columns, once.
        levels (Levels | None): The declared levels the spec is for, empty groups included;
            None for any lattice. `inverse_spec` fills them, and `orient` refuses a spec
            whose levels are not the lattice's.

    Examples:
        >>> OrientSpec(face="wide", rows=("item",), cols=("quantity", "sigma_method")).face
        'wide'
    """

    model_config = _FROZEN

    face: Face
    rows: tuple[Axis, ...] = ()
    cols: tuple[Axis, ...] = ()
    levels: Levels | None = None

    @model_validator(mode="after")
    def _check_axes(self) -> Self:
        """Require no axes for ``long`` and each axis once for ``wide`` (`_check_face_axes`).

        Returns:
            Self: The unchanged spec.
        """
        _check_face_axes(self.face, (*self.rows, *self.cols))
        return self


def _over_face_cap(levels: Levels) -> bool:
    """Tell whether a wide face of some levels would hold more than `MAX_FACE_CELLS` cells.

    Args:
        levels (Levels): The declared levels.

    Returns:
        bool: True above the cap; every wide face of the levels has the same cell count.
    """
    return levels.count(AXES) > MAX_FACE_CELLS


_OVER_CAP: Final = f"a wide face holds at most {MAX_FACE_CELLS} cells"


def _check_face_axes(face: Face, axes: tuple[Axis, ...]) -> None:
    """Require no axes for a long face and each axis once for a wide one.

    Args:
        face (Face): The face.
        axes (tuple[Axis, ...]): The axes on its rows, then on its columns.

    Raises:
        ValueError: A long face names an axis, or a wide one misses or repeats one.
    """
    match face:
        case "long":
            if axes:
                message = "a long spec names no axes"
                raise ValueError(message)
        case "wide":
            if sorted(axes) != sorted(AXES):
                message = f"a wide spec puts each of {', '.join(AXES)} on rows or cols, once"
                raise ValueError(message)
        case _:
            assert_never(face)


class WideTable(BaseModel):
    """A face of a lattice: a grid of cells, one per key of the row and column axes.

    Attributes:
        levels (Levels): The lattice's levels; they give the grid's keys.
        spec (OrientSpec): The ``wide`` spec that made the grid.
        cells (tuple[tuple[LongRow | None, ...], ...]): One line per key of ``spec.rows``, one
            cell per key of ``spec.cols``; None for an empty cell.
        without_result (tuple[LongRow, ...]): The rows without a result, in item order.
    """

    model_config = _FROZEN

    levels: Levels
    spec: OrientSpec
    cells: tuple[tuple[LongRow | None, ...], ...]
    without_result: tuple[LongRow, ...] = ()

    @property
    def row_keys(self) -> tuple[tuple[str, ...], ...]:
        """The keys of the grid's lines.

        Returns:
            tuple[tuple[str, ...], ...]: One key per line, on the axes of ``spec.rows``.
        """
        return self.levels.keys(self.spec.rows)

    @property
    def col_keys(self) -> tuple[tuple[str, ...], ...]:
        """The keys of the grid's columns.

        Returns:
            tuple[tuple[str, ...], ...]: One key per column, on the axes of ``spec.cols``.
        """
        return self.levels.keys(self.spec.cols)

    @model_validator(mode="after")
    def _check_grid(self) -> Self:
        """Require a wide spec, a grid of the keys' shape and each cell at its own key.

        Returns:
            Self: The unchanged face.

        Raises:
            ValueError: The spec is not wide or names levels, the levels give more than
                `MAX_FACE_CELLS` cells, the grid has the wrong shape, a cell sits at another key,
                a row with a result sits outside the grid, the rows do not make a `LongTable`, or
                the rows without a result are out of item order.
        """
        if self.spec.face != "wide" or self.spec.levels is not None:
            message = "a wide table has a wide spec without levels; it holds the levels itself"
            raise ValueError(message)
        if _over_face_cap(self.levels):
            raise ValueError(_OVER_CAP)
        lines, width = self.levels.count(self.spec.rows), self.levels.count(self.spec.cols)
        if len(self.cells) != lines or any(len(line) != width for line in self.cells):
            message = "the grid has one line per row key and one cell per column key"
            raise ValueError(message)
        axes = (*self.spec.rows, *self.spec.cols)
        coordinates = _coordinates(axes)
        cells = itertools.chain.from_iterable(self.cells)
        for cell, key in zip(cells, self.levels.keys(axes), strict=True):
            if cell is not None and coordinates(cell) != key:
                message = "a cell sits at the key of its own coordinates"
                raise ValueError(message)
        if any(row.has_result for row in self.without_result):
            message = "only rows without a result sit outside the grid"
            raise ValueError(message)
        if self.without_result:
            self._check_without_result()
        return self

    def _check_without_result(self) -> None:
        """Require rows without a result that make a long table with the cells, in item order.

        The cells already sit each at its own key, so they are on the levels, give each key
        once and are rows with a result; what is left of the `LongTable` rules is on the rows
        without one: each item is a level, given once, and has no cell.

        Raises:
            ValueError: The rows do not make a `LongTable`, or are out of item order.
        """
        items = _positions(self.levels)[0]
        found = [items.get(row.item) for row in self.without_result]
        places = [place for place in found if place is not None]
        alone = {row.item for row in self.without_result}
        cells = itertools.chain.from_iterable(self.cells)
        if (
            len(places) != len(found)
            or len(alone) != len(places)
            or any(cell.item in alone for cell in cells if cell is not None)
        ):
            message = "the rows of the face do not make a long table"
            raise ValueError(message)
        if places != sorted(places):
            message = "the rows without a result are in item order"
            raise ValueError(message)


type Lattice = LongTable | WideTable
"""What `orient` takes and returns: the long table or one of its faces."""


def _to_long(lattice: Lattice) -> LongTable:
    """Turn a table back into the long table.

    Args:
        lattice (Lattice): A long table or a face.

    Returns:
        LongTable: The long table; a long table is returned as it is.
    """
    match lattice:
        case LongTable():
            return lattice
        case WideTable():
            rows = [cell for line in lattice.cells for cell in line if cell is not None]
            rows.extend(lattice.without_result)
            positions = _positions(lattice.levels)
            rows.sort(key=lambda row: _order(positions, row))
            return LongTable(levels=lattice.levels, rows=tuple(rows))
        case _:
            assert_never(lattice)


def _reference_grid(levels: Levels, rows: Sequence[LongRow], spec: OrientSpec) -> Grid:
    """Place the rows with a result on the grid of a wide spec, in pure Python.

    Args:
        levels (Levels): The long table's levels.
        rows (Sequence[LongRow]): The long table's rows with a result.
        spec (OrientSpec): A wide spec.

    Returns:
        Grid: The cells; a key with no row is an empty cell.
    """
    axes = (*spec.rows, *spec.cols)
    coordinates = _coordinates(axes)
    by_key = {coordinates(row): row for row in rows}
    flat = [by_key.get(key) for key in levels.keys(axes)]
    return _lines(flat, levels.count(spec.rows), levels.count(spec.cols))


def _pyarrow_grid(levels: Levels, rows: Sequence[LongRow], spec: OrientSpec) -> Grid:
    """Place the rows with a result on the grid of a wide spec, with pyarrow compute.

    Each axis becomes a string column; `index_in` against the axis levels gives each row its
    level position, and the positions of the row axes, then of the column axes, fold into the
    row's index in the face's cells (checked arithmetic, though `MAX_FACE_CELLS` keeps it far
    from overflow). Every coordinate of a `LongTable` row is a level, so no position is null.
    Only coordinates go through Arrow: the cells are the rows themselves, so no value or
    sigma is converted.

    Args:
        levels (Levels): The long table's levels.
        rows (Sequence[LongRow]): The long table's rows with a result.
        spec (OrientSpec): A wide spec.

    Returns:
        Grid: The same cells as `_reference_grid`.

    Raises:
        PyarrowExtraMissingError: If ``pyarrow`` is not installed.
    """
    try:
        import pyarrow as pa  # noqa: PLC0415  # optional extra, see the module docstring
        import pyarrow.compute as pc  # noqa: PLC0415  # optional extra, see the module docstring
    except ImportError as error:
        problem = "the pyarrow engine of orient needs pyarrow, which the optional extra provides"
        raise PyarrowExtraMissingError(problem, "pip install 'spectrafit[pyarrow]'") from error
    flat_index = pa.repeat(pa.scalar(0, pa.int64()), len(rows))
    for axis in (*spec.rows, *spec.cols):
        names = levels.of(axis)
        column = pa.array(list(map(operator.attrgetter(axis), rows)), pa.string())
        options = pc.SetLookupOptions(value_set=pa.array(names, pa.string()))
        found = pc.call_function("index_in", [column], options)
        scaled = pc.call_function("multiply_checked", [flat_index, pa.scalar(len(names))])
        flat_index = pc.call_function("add_checked", [scaled, found])
    lines, width = levels.count(spec.rows), levels.count(spec.cols)
    flat: list[LongRow | None] = [None] * (lines * width)
    for index, row in zip(flat_index.to_pylist(), rows, strict=True):
        flat[index] = row
    return _lines(flat, lines, width)


def _polars_grid(levels: Levels, rows: Sequence[LongRow], spec: OrientSpec) -> Grid:
    """Place the rows with a result on the grid of a wide spec, with polars.

    Each axis becomes a string column; `replace_strict` against the axis levels gives each row
    its level position, and the positions fold into the row's index in the face's cells as in
    `_pyarrow_grid`. Only coordinates go through polars: the cells are the rows themselves.

    Args:
        levels (Levels): The long table's levels.
        rows (Sequence[LongRow]): The long table's rows with a result.
        spec (OrientSpec): A wide spec.

    Returns:
        Grid: The same cells as `_reference_grid`.

    Raises:
        PolarsExtraMissingError: If ``polars`` is not installed.
    """
    try:
        import polars as pl  # noqa: PLC0415  # optional extra, see the module docstring
    except ImportError as error:
        problem = "the polars engine of orient needs polars, which the optional extra provides"
        raise PolarsExtraMissingError(problem, "pip install 'spectrafit[polars]'") from error
    flat_index = pl.Series(values=[0] * len(rows), dtype=pl.Int64)
    for axis in (*spec.rows, *spec.cols):
        names = levels.of(axis)
        values = list(map(operator.attrgetter(axis), rows))
        column = pl.DataFrame({"level": values}, schema={"level": pl.String})
        # an expression: on Python 3.15 the same method of a polars Series returns None
        place = pl.col("level").replace_strict(names, range(len(names)), return_dtype=pl.Int64)
        # without levels the place has the type of the names, so the cast stands outside
        flat_index = flat_index * len(names) + column.select(place).to_series().cast(pl.Int64)
    lines, width = levels.count(spec.rows), levels.count(spec.cols)
    flat: list[LongRow | None] = [None] * (lines * width)
    for index, row in zip(flat_index.to_list(), rows, strict=True):
        flat[index] = row
    return _lines(flat, lines, width)


def _to_wide(table: LongTable, spec: OrientSpec, engine: Engine) -> WideTable:
    """Pivot the long table into the face of a wide spec.

    Args:
        table (LongTable): The long table.
        spec (OrientSpec): A wide spec.
        engine (Engine): Which engine places the cells.

    Returns:
        WideTable: The face; its spec without levels.

    Raises:
        OrientError: The face would hold more than `MAX_FACE_CELLS` cells.
    """
    if _over_face_cap(table.levels):
        raise OrientError(_OVER_CAP, "orient a part of the lattice, or keep the long table")
    with_result: list[LongRow] = []
    without_result: list[LongRow] = []
    for row in table.rows:
        (with_result if row.has_result else without_result).append(row)
    match engine:
        case "reference":
            cells = _reference_grid(table.levels, with_result, spec)
        case "pyarrow":
            cells = _pyarrow_grid(table.levels, with_result, spec)
        case "polars":
            cells = _polars_grid(table.levels, with_result, spec)
        case _:
            assert_never(engine)
    return WideTable(
        levels=table.levels,
        spec=OrientSpec(face="wide", rows=spec.rows, cols=spec.cols),
        cells=cells,
        without_result=tuple(without_result),
    )


def orient(lattice: Lattice, spec: OrientSpec, *, engine: Engine = "reference") -> Lattice:
    """Turn a long table or a face into the face a spec names; the one table op.

    Args:
        lattice (Lattice): The long table or any face of it.
        spec (OrientSpec): The face to make.
        engine (Engine): ``reference`` (pure Python), ``pyarrow`` or ``polars`` (the optional
            extras ``spectrafit[pyarrow]`` and ``spectrafit[polars]``; `PyarrowExtraMissingError`
            or `PolarsExtraMissingError` if it is not installed); all give the same face.

    Returns:
        Lattice: A `LongTable` for a ``long`` spec, else a `WideTable`; values, sigmas and
            every other field are the same objects, so no number moves.

    Raises:
        OrientError: The spec names levels that are not the lattice's, or a wide face would
            hold more than `MAX_FACE_CELLS` cells.
    """
    table = _to_long(lattice)
    if spec.levels is not None and spec.levels != table.levels:
        problem = "the spec is for other levels than the lattice's"
        raise OrientError(problem, "orient the lattice the spec came from, or drop its levels")
    match spec.face:
        case "long":
            return table
        case "wide":
            return _to_wide(table, spec, engine)
        case _:
            assert_never(spec.face)


def inverse_spec(lattice: Lattice) -> OrientSpec:
    """Name the spec that turns any face of a table back into that table.

    Args:
        lattice (Lattice): The table to come back to.

    Returns:
        OrientSpec: The face of ``lattice`` with its levels, so an empty group is named in it;
            ``orient(orient(lattice, spec), inverse_spec(lattice))`` equals ``lattice`` for
            every spec.
    """
    match lattice:
        case LongTable():
            return OrientSpec(face="long", levels=lattice.levels)
        case WideTable():
            spec = lattice.spec
            return OrientSpec(face="wide", rows=spec.rows, cols=spec.cols, levels=lattice.levels)
        case _:
            assert_never(lattice)


def pivot(rows: tuple[Axis, ...]) -> OrientSpec:
    """Build the wide spec with some axes on the rows and the rest on the columns.

    Args:
        rows (tuple[Axis, ...]): Axes on the rows, outermost first.

    Returns:
        OrientSpec: A ``wide`` spec; the other axes go on the columns in table order.

    Examples:
        >>> pivot(("item",)).cols
        ('quantity', 'sigma_method')
    """
    return OrientSpec(face="wide", rows=rows, cols=tuple(axis for axis in AXES if axis not in rows))


def unpivot() -> OrientSpec:
    """Build the spec of the long table.

    Returns:
        OrientSpec: The ``long`` spec.
    """
    return OrientSpec(face="long")
