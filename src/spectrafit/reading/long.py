"""Long-format XYZ tables and the rectangular grids they make.

A long table has one row per point of a two-dimensional map: ``x``, ``y`` and ``z``, in any
order (a RIXS map of incident energy, energy transfer and intensity is stored like this).
`from_long` turns it into a `Grid2D` and `to_long` back, so ``from_long(to_long(g)) == g``
and any permutation of the rows of a table gives the same grid. Every ``(x, y)`` pair must
occur exactly once; a missing or repeated point is a `NonRectangularGridError` that names it.

A grid costs one array per ``y`` value and `Grid2D.cuts` one signal per ``x`` or ``y`` value, so
`read_long` refuses more than ``TableFormat.max_signals`` distinct ``x`` or ``y`` values with a
`TableTooLargeError` before the grid is built.
"""

from typing import Literal, Self, override

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from spectrafit.errors import SpectraFitError, describe
from spectrafit.project import Condition, FrozenArray, RawSignal, SourceFile
from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import (
    MAX_TABLE_SIGNALS,
    TableFormat,
    TableTooLargeError,
    cap_refusal,
    check_table_size,
    parse_numbers,
    resolve_table,
    source_of,
)


class NonRectangularGridError(SpectraFitError, ValueError):
    """The points of a long table are not every ``(x, y)`` pair exactly once.

    A sibling of `ReadError`, not a subclass, so the error tree stays one level deep below
    `SpectraFitError`; a door that reads long tables catches both.

    The problem names the first offending point in sorted y-major order, with its coordinates.
    """


def _same(first: tuple[FrozenArray, ...], second: tuple[FrozenArray, ...]) -> bool:
    """Compare two tuples of arrays by value.

    Args:
        first (tuple[FrozenArray, ...]): The arrays of one model.
        second (tuple[FrozenArray, ...]): The arrays of the other.

    Returns:
        bool: True if both have the same number of arrays and each pair is equal.
    """
    return len(first) == len(second) and all(map(np.array_equal, first, second))


class LongTable(BaseModel):
    """The rows of a long-format table, one entry per row.

    Attributes:
        x (FrozenArray): The first coordinate of each row, at least one row.
        y (FrozenArray): The second coordinate, as long as ``x``.
        z (FrozenArray): The value, as long as ``x``.
        x_name (str): What ``x`` is, e.g. ``"incident_energy"``; not empty.
        y_name (str): What ``y`` is; not empty.
        x_unit (str): Unit of ``x``; not empty, ``"1"`` for a dimensionless one.
        y_unit (str): Unit of ``y``, by the same rule.
        z_unit (str): Unit of ``z``, by the same rule.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    x: FrozenArray
    y: FrozenArray
    z: FrozenArray
    x_name: str = Field(min_length=1)
    y_name: str = Field(min_length=1)
    x_unit: str = Field(min_length=1)
    y_unit: str = Field(min_length=1)
    z_unit: str = Field(min_length=1)

    @model_validator(mode="after")
    def _equal_lengths(self) -> Self:
        """Require one ``y`` and one ``z`` per ``x``.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If the lengths differ or there is no row.
        """
        sizes = (self.x.size, self.y.size, self.z.size)
        if len(set(sizes)) != 1 or sizes[0] == 0:
            message = f"x, y and z need the same number of rows, at least one; got {sizes}"
            raise ValueError(message)
        return self

    @override
    def __hash__(self) -> int:
        """Hash the bytes of the arrays and the text fields.

        Returns:
            int: A hash equal for equal tables.
        """
        return hash(
            (
                self.x.tobytes(),
                self.y.tobytes(),
                self.z.tobytes(),
                (self.x_name, self.y_name, self.x_unit, self.y_unit, self.z_unit),
            )
        )

    @override
    def __eq__(self, other: object) -> bool:
        """Compare by value, arrays element by element.

        Args:
            other (object): The object to compare with.

        Returns:
            bool: True if ``other`` is a `LongTable` with equal arrays, names and units.
        """
        return (
            isinstance(other, LongTable)
            and _same((self.x, self.y, self.z), (other.x, other.y, other.z))
            and self.model_dump(exclude={"x", "y", "z"})
            == other.model_dump(exclude={"x", "y", "z"})
        )


class Grid2D(BaseModel):
    """A rectangular map: ``z`` on every point of the product of two strictly rising axes.

    Attributes:
        x (FrozenArray): The x values, strictly increasing, at least two.
        y (FrozenArray): The y values, strictly increasing, at least one.
        z (tuple[FrozenArray, ...]): One row per ``y`` value, each with one entry per ``x``.
        x_name (str): What ``x`` is; not empty.
        y_name (str): What ``y`` is; not empty.
        x_unit (str): Unit of ``x``; not empty, ``"1"`` for a dimensionless one.
        y_unit (str): Unit of ``y``, by the same rule.
        z_unit (str): Unit of ``z``, by the same rule.
        source (SourceFile): The file the map was read from.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    x: FrozenArray
    y: FrozenArray
    z: tuple[FrozenArray, ...]
    x_name: str = Field(min_length=1)
    y_name: str = Field(min_length=1)
    x_unit: str = Field(min_length=1)
    y_unit: str = Field(min_length=1)
    z_unit: str = Field(min_length=1)
    source: SourceFile

    @model_validator(mode="after")
    def _rectangular(self) -> Self:
        """Require rising axes and a ``z`` of exactly ``len(y)`` rows of ``len(x)`` entries.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If ``x`` has fewer than two or ``y`` fewer than one value, an axis is
                not strictly increasing, or ``z`` has the wrong shape.
        """
        if self.x.size < 2 or self.y.size < 1:  # noqa: PLR2004  # a grid needs two x values
            message = (
                f"a grid needs at least 2 x and 1 y values, got {self.x.size} and {self.y.size}"
            )
            raise ValueError(message)
        for name, axis in (("x", self.x), ("y", self.y)):
            if not np.all(axis[1:] > axis[:-1]):
                message = f"{name} must be strictly increasing"
                raise ValueError(message)
        if len(self.z) != self.y.size or any(row.size != self.x.size for row in self.z):
            message = f"z must have {self.y.size} rows of {self.x.size} values"
            raise ValueError(message)
        return self

    @override
    def __hash__(self) -> int:
        """Hash the bytes of the arrays, the text fields and the source hash.

        Returns:
            int: A hash equal for equal grids.
        """
        return hash(
            (
                self.x.tobytes(),
                self.y.tobytes(),
                tuple(row.tobytes() for row in self.z),
                (self.x_name, self.y_name, self.x_unit, self.y_unit, self.z_unit),
                self.source.sha256,
            )
        )

    @override
    def __eq__(self, other: object) -> bool:
        """Compare by value, arrays element by element.

        Args:
            other (object): The object to compare with.

        Returns:
            bool: True if ``other`` is a `Grid2D` with equal arrays, names, units and source.
        """
        return (
            isinstance(other, Grid2D)
            and _same((self.x, self.y, *self.z), (other.x, other.y, *other.z))
            and self.model_dump(exclude={"x", "y", "z"})
            == other.model_dump(exclude={"x", "y", "z"})
        )

    def cuts(self, along: Literal["x", "y"] = "x") -> tuple[RawSignal, ...]:
        """Cut the map into spectra, each at one value of the other coordinate.

        Args:
            along (Literal['x', 'y']): The axis of the spectra. ``"x"`` gives one signal per
                ``y`` value with ``x`` as axis; ``"y"`` one per ``x`` value with ``y`` as axis.

        Returns:
            tuple[RawSignal, ...]: The signals, in rising order of the other coordinate, each
                with that coordinate as a `Condition`.

        Raises:
            ReadError: If the axis of the spectra has fewer than two points.
        """
        if along == "x":
            axis, units, other = self.x, self.x_unit, self.y
            lines = [np.asarray(row) for row in self.z]
            names = (self.y_name, self.y_unit)
        else:
            axis, units, other = self.y, self.y_unit, self.x
            lines = [np.array([row[j] for row in self.z]) for j in range(self.x.size)]
            names = (self.x_name, self.x_unit)
        try:
            return tuple(
                RawSignal(
                    axis=axis,
                    values=values,
                    axis_unit=units,
                    value_unit=self.z_unit,
                    source=self.source,
                    conditions=(Condition(name=names[0], value=float(at), unit=names[1]),),
                )
                for values, at in zip(lines, other, strict=True)
            )
        except ValidationError as error:
            problem = f"the map does not cut into valid signals: {describe(error)}"
            raise ReadError(problem, "cut along the other axis") from None


def _first_problem(keys: npt.NDArray[np.int64], size: int) -> int | None:
    """Find the first grid position that does not occur exactly once.

    Args:
        keys (npt.NDArray[np.int64]): The y-major position ``iy * nx + ix`` of every row.
        size (int): The number of grid positions ``nx * ny``.

    Returns:
        int | None: The position, or None if the keys are every position once.
    """
    ordered = np.sort(keys)
    bad = np.flatnonzero(ordered != np.arange(ordered.size))
    if bad.size:
        return int(min(ordered[bad[0]], bad[0]))
    return None if ordered.size == size else ordered.size


def _check_distinct(counts: tuple[int, int], table: LongTable, max_signals: int) -> None:
    """Refuse more distinct ``x`` or ``y`` values than ``max_signals``, ``x`` first.

    Args:
        counts (tuple[int, int]): The number of distinct ``x`` and ``y`` values.
        table (LongTable): The table, for the names of ``x`` and ``y``.
        max_signals (int): The cap.

    Raises:
        TableTooLargeError: If either count is over ``max_signals``.
    """
    for axis, count, name in (("x", counts[0], table.x_name), ("y", counts[1], table.y_name)):
        if count > max_signals:
            head = f"the table has {count} distinct {axis} values ({name})"
            problem, step = cap_refusal(head, "max_signals", max_signals)
            raise TableTooLargeError(problem, step)


def from_long(
    table: LongTable, *, source: SourceFile, max_signals: int = MAX_TABLE_SIGNALS
) -> Grid2D:
    """Make the rectangular grid of a long table.

    Args:
        table (LongTable): The rows, in any order.
        source (SourceFile): The file the table came from.
        max_signals (int): The largest accepted number of distinct ``x`` and of distinct ``y``
            values, checked before the grid is built; `MAX_TABLE_SIGNALS` by default.

    Returns:
        Grid2D: The grid on the sorted distinct ``x`` and ``y`` values.

    More distinct ``x`` or ``y`` values than ``max_signals`` are a `TableTooLargeError`, checked
    before the shape, so it wins over the grid error.

    Raises:
        NonRectangularGridError: If a point of the product of the ``x`` and ``y`` values is
            missing or occurs more than once; the problem names the first one in sorted
            y-major order with its coordinates.
        ReadError: If the grid is not valid, e.g. only one distinct ``x``.
    """
    xs, ix = np.unique(table.x, return_inverse=True)
    ys, iy = np.unique(table.y, return_inverse=True)
    _check_distinct((xs.size, ys.size), table, max_signals)
    keys = iy.astype(np.int64) * xs.size + ix.astype(np.int64)
    bad = _first_problem(keys, xs.size * ys.size)
    if bad is not None:
        row, column = divmod(bad, xs.size)
        count = int(np.count_nonzero(keys == bad))
        point = f"{table.x_name}={float(xs[column])!r}, {table.y_name}={float(ys[row])!r}"
        what = "is missing" if count == 0 else f"occurs {count} times"
        problem = f"the table is not a rectangular grid: point ({point}) {what}"
        raise NonRectangularGridError(problem, "give every x and y pair exactly once")
    z = table.z[np.argsort(keys)].reshape(ys.size, xs.size)
    try:
        return Grid2D(
            x=xs,
            y=ys,
            z=tuple(z),
            x_name=table.x_name,
            y_name=table.y_name,
            x_unit=table.x_unit,
            y_unit=table.y_unit,
            z_unit=table.z_unit,
            source=source,
        )
    except ValidationError as error:
        problem = f"the table does not make a valid grid: {describe(error)}"
        raise ReadError(problem, "check the x and y columns") from None


def to_long(grid: Grid2D) -> LongTable:
    """Write a grid as a long table, y-major: ``y`` rises slowest, ``x`` fastest.

    Args:
        grid (Grid2D): The grid.

    Returns:
        LongTable: One row per grid point; ``from_long`` of it, with the grid's source, equals
            the grid.
    """
    return LongTable(
        x=np.tile(grid.x, grid.y.size),
        y=np.repeat(grid.y, grid.x.size),
        z=np.concatenate(grid.z),
        x_name=grid.x_name,
        y_name=grid.y_name,
        x_unit=grid.x_unit,
        y_unit=grid.y_unit,
        z_unit=grid.z_unit,
    )


class LongOptions(BaseModel):
    """Which columns of a text file are x, y and z, and what they are.

    Attributes:
        table (TableFormat): How the text is cut into numbers.
        x_index (int): The column of ``x``, from 0.
        y_index (int): The column of ``y``.
        z_index (int): The column of ``z``; the three indices are distinct.
        x_name (str): What ``x`` is, e.g. ``"incident_energy"``; not empty.
        y_name (str): What ``y`` is; not empty.
        x_unit (str): Unit of ``x``; not empty, ``"1"`` for a dimensionless one.
        y_unit (str): Unit of ``y``, by the same rule.
        z_unit (str): Unit of ``z``, by the same rule.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    table: TableFormat = TableFormat()
    x_index: int = Field(ge=0)
    y_index: int = Field(ge=0)
    z_index: int = Field(ge=0)
    x_name: str = Field(min_length=1)
    y_name: str = Field(min_length=1)
    x_unit: str = Field(min_length=1)
    y_unit: str = Field(min_length=1)
    z_unit: str = Field(min_length=1)

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        """Require three different columns.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If two indices are equal.
        """
        if len({self.x_index, self.y_index, self.z_index}) != 3:  # noqa: PLR2004  # three columns
            message = "x_index, y_index and z_index must be distinct"
            raise ValueError(message)
        return self


def read_long(raw: bytes, *, path: str, options: LongOptions) -> Grid2D:
    """Read a three-column text table as a grid.

    A table that is not every ``(x, y)`` pair exactly once is a `NonRectangularGridError`. The
    delimiter ``"auto"`` is resolved from the path as `resolve_table` says.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path recorded as the grid's source; its suffix decides
            the delimiter ``"auto"``.
        options (LongOptions): Format, columns, names and units.

    Returns:
        Grid2D: The grid.

    A file beyond a cap of ``options.table`` is a `TableTooLargeError` (see `parse_numbers`); the
    byte cap is checked before the file is hashed, and more distinct ``x`` or ``y`` values than
    ``max_signals`` are refused before the grid is built (see `from_long`).

    Raises:
        ReadError: If the file cannot be parsed (see `parse_numbers`), a column index is out of
            range, or the path is not portable.
    """
    check_table_size(raw, options.table)
    source = source_of(raw, path)
    columns = parse_numbers(raw, resolve_table(raw, path, options.table))
    width = columns.shape[1]
    for index in (options.x_index, options.y_index, options.z_index):
        if index >= width:
            problem = f"column {index} is out of range: the table has {width} columns"
            raise ReadError(problem, "correct the column indices in the options")
    return from_long(
        LongTable(
            x=columns[:, options.x_index],
            y=columns[:, options.y_index],
            z=columns[:, options.z_index],
            x_name=options.x_name,
            y_name=options.y_name,
            x_unit=options.x_unit,
            y_unit=options.y_unit,
            z_unit=options.z_unit,
        ),
        source=source,
        max_signals=options.table.max_signals,
    )
