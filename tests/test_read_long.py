"""Long-format XYZ tables: grid, round trip, cuts and the non-rectangular error."""

import ast
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import assume, find, given
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.read_fixtures import refusal, render

import spectrafit
from spectrafit.errors import SpectraFitError
from spectrafit.project import SourceFile
from spectrafit.reading._files import ReadError, file_hash
from spectrafit.reading.columns import MAX_TABLE_SIGNALS, TableFormat, TableTooLargeError
from spectrafit.reading.long import (
    Grid2D,
    LongOptions,
    LongTable,
    NonRectangularGridError,
    from_long,
    read_long,
    to_long,
)

_PATH = "maps/rixs.txt"
_SOURCE = SourceFile(path=_PATH, sha256="sha256:" + "ab" * 32)
_OPTIONS = LongOptions(
    x_index=0,
    y_index=1,
    z_index=2,
    x_name="incident_energy",
    y_name="energy_transfer",
    x_unit="eV",
    y_unit="eV",
    z_unit="counts",
)


def rixs_truth() -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], list[list[float]]]:
    """Build a 7 x 5 two-dimensional Gaussian map, the z of each y as a row.

    Returns:
        tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], list[list[float]]]: x, y, z rows.
    """
    x = np.linspace(7110.0, 7116.0, 7)
    y = np.linspace(-2.0, 6.0, 5)
    rows = [np.exp(-0.5 * (((x - 7113.0) / 1.2) ** 2 + ((v - 2.0) / 1.8) ** 2)).tolist() for v in y]
    return x, y, rows


def grid_of(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64], z: list[list[float]]) -> Grid2D:
    """Build the expected grid of the truth directly.

    Returns:
        Grid2D: The grid with the test source.
    """
    return Grid2D(
        x=x,
        y=y,
        z=tuple(np.array(row) for row in z),
        x_name=_OPTIONS.x_name,
        y_name=_OPTIONS.y_name,
        x_unit="eV",
        y_unit="eV",
        z_unit="counts",
        source=_SOURCE,
    )


def points(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.float64], z: list[list[float]]
) -> list[list[float]]:
    """List the rows of the long table in y-major order.

    Returns:
        list[list[float]]: One ``[x, y, z]`` row per grid point.
    """
    return [[a, b, z[j][i]] for j, b in enumerate(y.tolist()) for i, a in enumerate(x.tolist())]


def test_shuffled_three_column_table_round_trips_to_the_same_grid() -> None:
    x, y, z = rixs_truth()
    rows = points(x, y, z)
    order = np.random.default_rng(7).permutation(len(rows))
    raw = render([rows[i] for i in order], head="# incident energy, transfer, counts\n")
    grid = read_long(raw, path=_PATH, options=_OPTIONS)
    expected = grid_of(x, y, z).model_copy(update={"source": grid.source})
    assert grid == expected
    assert grid.source.sha256 == file_hash(raw)
    assert from_long(to_long(grid), source=grid.source) == grid
    assert np.array_equal(grid.x, x)
    assert np.array_equal(grid.y, y)
    assert all(np.array_equal(a, b) for a, b in zip(grid.z, z, strict=True))


def test_a_missing_grid_point_raises_and_names_it() -> None:
    x, y, z = rixs_truth()
    rows = points(x, y, z)
    lost = rows.pop(12)
    with pytest.raises(NonRectangularGridError) as caught:
        read_long(render(rows), path=_PATH, options=_OPTIONS)
    assert f"incident_energy={lost[0]!r}" in caught.value.problem
    assert f"energy_transfer={lost[1]!r}" in caught.value.problem
    assert "missing" in caught.value.problem


def test_the_first_of_two_missing_points_in_y_major_order_is_named() -> None:
    x, y, z = rixs_truth()
    rows = points(x, y, z)
    first, second = rows[20], rows[8]
    kept = [row for row in rows if row not in (first, second)]
    with pytest.raises(NonRectangularGridError) as caught:
        read_long(render(kept), path=_PATH, options=_OPTIONS)
    assert f"energy_transfer={second[1]!r}" in caught.value.problem
    assert f"incident_energy={second[0]!r}" in caught.value.problem


def test_a_repeated_point_raises_and_names_it() -> None:
    x, y, z = rixs_truth()
    rows = points(x, y, z)
    rows.append(rows[3])
    with pytest.raises(NonRectangularGridError) as caught:
        read_long(render(rows), path=_PATH, options=_OPTIONS)
    assert f"incident_energy={rows[3][0]!r}" in caught.value.problem
    assert "2 times" in caught.value.problem


def test_a_repeat_that_keeps_the_row_count_is_found_too() -> None:
    x, y, z = rixs_truth()
    rows = points(x, y, z)
    rows[5] = rows[4]
    with pytest.raises(NonRectangularGridError) as caught:
        read_long(render(rows), path=_PATH, options=_OPTIONS)
    assert f"incident_energy={rows[4][0]!r}" in caught.value.problem
    assert "occurs 2 times" in caught.value.problem


def test_non_rectangular_error_is_a_value_error_without_a_path() -> None:
    x, y, z = rixs_truth()
    with pytest.raises(NonRectangularGridError) as caught:
        read_long(render(points(x, y, z)[1:]), path=_PATH, options=_OPTIONS)
    assert isinstance(caught.value, SpectraFitError)
    assert isinstance(caught.value, ValueError)
    assert "maps/" not in str(caught.value)


def test_columns_other_than_the_first_three_can_be_chosen() -> None:
    x, y, z = rixs_truth()
    rows = [[0.0, c, a, b] for a, b, c in points(x, y, z)]
    options = _OPTIONS.model_copy(update={"x_index": 2, "y_index": 3, "z_index": 1})
    grid = read_long(render(rows), path=_PATH, options=options)
    assert np.array_equal(grid.x, x)
    assert np.array_equal(grid.y, y)


def test_a_column_out_of_range_is_a_read_error() -> None:
    x, y, z = rixs_truth()
    options = _OPTIONS.model_copy(update={"z_index": 9})
    with pytest.raises(ReadError, match="out of range"):
        read_long(render(points(x, y, z)), path=_PATH, options=options)


def test_a_single_x_value_is_not_a_grid() -> None:
    with pytest.raises(ReadError, match="valid grid"):
        read_long(render([[1.0, 1.0, 5.0], [1.0, 2.0, 6.0]]), path=_PATH, options=_OPTIONS)


def test_many_distinct_coordinates_do_not_allocate_the_product() -> None:
    """Over the default signal cap the size refusal comes first; raised, the grid check runs.

    At the default cap 20 000 distinct x values are refused; with the cap raised, the grid
    check still finds the missing points without the 20 000 by 20 000 product.
    """
    rows = [[float(i), float(i), 1.0] for i in range(20_000)]
    with pytest.raises(TableTooLargeError, match="20000 distinct x values"):
        read_long(render(rows), path=_PATH, options=_OPTIONS)
    raised = _OPTIONS.model_copy(update={"table": TableFormat(max_signals=20_000)})
    with pytest.raises(NonRectangularGridError):
        read_long(render(rows), path=_PATH, options=raised)


def test_cuts_along_x_give_one_signal_per_y() -> None:
    x, y, z = rixs_truth()
    signals = grid_of(x, y, z).cuts()
    assert len(signals) == 5
    for signal, value, row in zip(signals, y, z, strict=True):
        assert np.array_equal(signal.axis, x)
        assert np.array_equal(signal.values, row)
        assert [(c.name, c.value, c.unit) for c in signal.conditions] == [
            ("energy_transfer", value, "eV")
        ]
        assert (signal.axis_unit, signal.value_unit) == ("eV", "counts")


def test_cuts_along_y_give_one_signal_per_x() -> None:
    x, y, z = rixs_truth()
    signals = grid_of(x, y, z).cuts(along="y")
    assert len(signals) == 7
    assert np.array_equal(signals[2].axis, y)
    assert np.array_equal(signals[2].values, [row[2] for row in z])
    assert signals[2].conditions[0].name == "incident_energy"
    assert signals[2].conditions[0].value == x[2]


def test_cuts_along_y_need_two_y_values() -> None:
    grid = grid_of(np.array([1.0, 2.0]), np.array([5.0]), [[3.0, 4.0]])
    assert len(grid.cuts()) == 1
    with pytest.raises(ReadError, match="valid signals"):
        grid.cuts(along="y")


def test_grid_equality_is_by_value() -> None:
    x, y, z = rixs_truth()
    first, second = grid_of(x, y, z), grid_of(x, y, z)
    assert first == second
    assert hash(first) == hash(second)
    assert first != first.model_copy(update={"z_unit": "cps"})
    other = [list(row) for row in z]
    other[0][0] += 1e-9
    assert first != grid_of(x, y, other)


@pytest.mark.parametrize(
    "grid_fields",
    [
        {"x": np.array([2.0, 1.0])},
        {"x": np.array([1.0])},
        {"y": np.array([1.0, 1.0])},
        {"z": (np.array([1.0, 2.0, 3.0]),) * 5},
        {"z": (np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),) * 4},
    ],
)
def test_malformed_grids_are_refused(grid_fields: dict[str, object]) -> None:
    x, y, z = rixs_truth()
    fields = grid_of(x, y, z).model_dump() | grid_fields
    with pytest.raises(ValidationError):
        Grid2D.model_validate(fields)


def test_long_table_needs_equal_lengths() -> None:
    with pytest.raises(ValidationError):
        LongTable(
            x=np.zeros(3),
            y=np.zeros(2),
            z=np.zeros(3),
            x_name="a",
            y_name="b",
            x_unit="1",
            y_unit="1",
            z_unit="1",
        )


def test_long_options_need_three_different_columns() -> None:
    with pytest.raises(ValidationError):
        LongOptions.model_validate(_OPTIONS.model_dump() | {"y_index": 0})


@given(
    nx=st.integers(2, 6),
    ny=st.integers(1, 6),
    data=st.data(),
)
def test_any_permutation_of_the_rows_gives_the_same_grid(
    nx: int, ny: int, data: st.DataObject
) -> None:
    finite = st.floats(allow_nan=False, allow_infinity=False, width=64)
    x = np.arange(nx, dtype=np.float64) * 0.5 - 1.0
    y = np.arange(ny, dtype=np.float64) * 2.0 + 3.0
    z = [data.draw(st.lists(finite, min_size=nx, max_size=nx)) for _ in range(ny)]
    rows = points(x, y, z)
    order = data.draw(st.permutations(range(len(rows))))
    shuffled = LongTable(
        x=np.array([rows[i][0] for i in order]),
        y=np.array([rows[i][1] for i in order]),
        z=np.array([rows[i][2] for i in order]),
        x_name="x",
        y_name="y",
        x_unit="1",
        y_unit="1",
        z_unit="1",
    )
    expected = from_long(
        LongTable(
            x=np.array([r[0] for r in rows]),
            y=np.array([r[1] for r in rows]),
            z=np.array([r[2] for r in rows]),
            x_name="x",
            y_name="y",
            x_unit="1",
            y_unit="1",
            z_unit="1",
        ),
        source=_SOURCE,
    )
    grid = from_long(shuffled, source=_SOURCE)
    assert grid == expected
    assert from_long(to_long(grid), source=_SOURCE) == grid
    assert to_long(grid).x.tolist() == [r[0] for r in rows]


def test_long_table_equality_and_hash_are_by_value() -> None:
    x, y, z = rixs_truth()
    first, second = to_long(grid_of(x, y, z)), to_long(grid_of(x, y, z))
    assert first == second
    assert hash(first) == hash(second)
    assert first != second.model_copy(update={"x_name": "other"})
    assert first != "not a table"


_ONCE = "give every x and y pair exactly once"


def test_the_last_missing_grid_point_is_named_with_its_exact_message() -> None:
    x, y, z = rixs_truth()
    rows = points(x, y, z)[:-1]
    assert refusal(lambda: read_long(render(rows), path=_PATH, options=_OPTIONS)) == (
        (
            "the table is not a rectangular grid: point "
            f"(incident_energy={float(x[-1])!r}, energy_transfer={float(y[-1])!r}) is missing"
        ),
        _ONCE,
    )


def test_a_missing_point_in_the_middle_has_the_exact_message() -> None:
    x, y, z = rixs_truth()
    rows = points(x, y, z)
    lost = rows.pop(12)
    assert refusal(lambda: read_long(render(rows), path=_PATH, options=_OPTIONS)) == (
        (
            "the table is not a rectangular grid: point "
            f"(incident_energy={lost[0]!r}, energy_transfer={lost[1]!r}) is missing"
        ),
        _ONCE,
    )


def test_a_point_that_occurs_twice_has_the_exact_message() -> None:
    x, y, z = rixs_truth()
    rows = points(x, y, z)
    rows.append(rows[3])
    assert refusal(lambda: read_long(render(rows), path=_PATH, options=_OPTIONS)) == (
        (
            "the table is not a rectangular grid: point "
            f"(incident_energy={rows[3][0]!r}, energy_transfer={rows[3][1]!r}) occurs 2 times"
        ),
        _ONCE,
    )


def test_a_column_out_of_range_names_it_and_the_fix() -> None:
    x, y, z = rixs_truth()
    options = _OPTIONS.model_copy(update={"z_index": 9})
    assert refusal(lambda: read_long(render(points(x, y, z)), path=_PATH, options=options)) == (
        "column 9 is out of range: the table has 3 columns",
        "correct the column indices in the options",
    )


def test_a_single_x_value_names_its_cause_and_the_columns_to_check() -> None:
    raw = render([[1.0, 1.0, 5.0], [1.0, 2.0, 6.0]])
    assert refusal(lambda: read_long(raw, path=_PATH, options=_OPTIONS)) == (
        (
            "the table does not make a valid grid: "
            "value: Value error, a grid needs at least 2 x and 1 y values, got 1 and 2"
        ),
        "check the x and y columns",
    )


def test_a_cut_that_is_not_a_signal_names_its_cause_and_the_other_cut() -> None:
    grid = grid_of(np.array([1.0, 2.0]), np.array([5.0]), [[3.0, 4.0]])
    assert refusal(lambda: grid.cuts(along="y")) == (
        (
            "the map does not cut into valid signals: "
            "value: Value error, a signal needs at least 2 points, got 1"
        ),
        "cut along the other axis",
    )


def test_read_long_uses_the_caps_of_its_options() -> None:
    """The long reader passes the caps of its table options to `parse_table`."""
    raw = render([[1.0, 5.0, 0.1], [2.0, 5.0, 0.2], [1.0, 6.0, 0.3], [2.0, 6.0, 0.4]])

    def capped(**caps: int) -> LongOptions:
        return _OPTIONS.model_copy(update={"table": TableFormat.model_validate(caps)})

    grid = read_long(raw, path=_PATH, options=capped(max_bytes=len(raw), max_rows=4))
    assert (len(grid.x), len(grid.y)) == (2, 2)
    with pytest.raises(TableTooLargeError, match=f"over max_bytes={len(raw) - 1} "):
        read_long(raw, path=_PATH, options=capped(max_bytes=len(raw) - 1))
    with pytest.raises(TableTooLargeError, match="has 4 numeric rows, over max_rows=3 "):
        read_long(raw, path=_PATH, options=capped(max_rows=3))


@pytest.mark.parametrize(
    ("field", "bad"), [("max_bytes", 256 * 2**20 + 1), ("max_rows", 0), ("max_rows", 2**23 + 1)]
)
def test_long_options_refuse_a_cap_out_of_bounds(field: str, bad: int) -> None:
    fields = _OPTIONS.model_dump() | {"table": {field: bad}}
    with pytest.raises(ValidationError, match=field):
        LongOptions.model_validate(fields)


_TOO_MANY_SIGNALS_STEP = "raise max_signals in the table options (at most 65536) or split the file"


def signal_capped(max_signals: int) -> LongOptions:
    """Give the long options with a signal cap on their table.

    Returns:
        LongOptions: The options.
    """
    return _OPTIONS.model_copy(update={"table": TableFormat(max_signals=max_signals)})


def full_grid(nx: int, ny: int) -> bytes:
    """Write every point of an ``nx`` by ``ny`` grid as a long table.

    Returns:
        bytes: One ``x y z`` line per point.
    """
    return render([[float(i), float(j), float(i * ny + j)] for j in range(ny) for i in range(nx)])


@pytest.mark.parametrize(("nx", "ny"), [(3, 2), (2, 3), (3, 3)])
def test_a_grid_at_the_signal_cap_is_read(nx: int, ny: int) -> None:
    """``max_signals`` distinct x and y values are accepted exactly."""
    grid = read_long(full_grid(nx, ny), path=_PATH, options=signal_capped(3))
    assert (grid.x.size, grid.y.size) == (nx, ny)


@pytest.mark.parametrize(
    ("nx", "ny", "problem"),
    [
        (4, 2, "the table has 4 distinct x values (incident_energy), over max_signals=3"),
        (2, 4, "the table has 4 distinct y values (energy_transfer), over max_signals=3"),
        (4, 4, "the table has 4 distinct x values (incident_energy), over max_signals=3"),
    ],
)
def test_a_grid_over_the_signal_cap_is_refused(nx: int, ny: int, problem: str) -> None:
    """One distinct value more than ``max_signals`` on either axis is refused."""
    assert refusal(lambda: read_long(full_grid(nx, ny), path=_PATH, options=signal_capped(3))) == (
        f"{problem} (option `max_signals`)",
        _TOO_MANY_SIGNALS_STEP,
    )


def test_the_signal_cap_is_checked_before_the_grid_is_built() -> None:
    """An over-cap table that is not rectangular is refused for its size, not its shape."""
    raw = render([[1.0, 5.0, 0.1], [2.0, 5.0, 0.2], [3.0, 5.0, 0.3], [4.0, 6.0, 0.4]])
    with pytest.raises(TableTooLargeError, match="4 distinct x values"):
        read_long(raw, path=_PATH, options=signal_capped(3))
    with pytest.raises(NonRectangularGridError):
        read_long(raw, path=_PATH, options=signal_capped(4))


def test_from_long_takes_the_signal_cap_as_a_keyword() -> None:
    """`from_long` refuses before the grid at its keyword cap, `MAX_TABLE_SIGNALS` by default."""
    table = to_long(grid_of(np.array([1.0, 2.0, 3.0]), np.array([5.0]), [[1.0, 2.0, 3.0]]))
    assert from_long(table, source=_SOURCE).x.size == 3
    assert from_long(table, source=_SOURCE, max_signals=3).x.size == 3
    with pytest.raises(TableTooLargeError, match="3 distinct x values"):
        from_long(table, source=_SOURCE, max_signals=2)


def test_from_long_applies_the_default_signal_cap() -> None:
    """Called directly, `from_long` is capped at `MAX_TABLE_SIGNALS` like `read_long`."""
    n = MAX_TABLE_SIGNALS + 1
    axis = np.arange(n, dtype=np.float64)
    table = LongTable(
        x=axis, y=np.ones(n), z=axis, x_name="e", y_name="t", x_unit="eV", y_unit="eV", z_unit="c"
    )
    assert refusal(lambda: from_long(table, source=_SOURCE))[0] == (
        f"the table has {n} distinct x values (e), over max_signals={MAX_TABLE_SIGNALS} "
        "(option `max_signals`)"
    )
    assert from_long(table, source=_SOURCE, max_signals=n).x.size == n


def test_the_default_signal_cap_applies_to_long_tables() -> None:
    at = "".join(f"{i}.5 1 2\n" for i in range(MAX_TABLE_SIGNALS)).encode()
    assert read_long(at, path=_PATH, options=_OPTIONS).x.size == MAX_TABLE_SIGNALS
    over = "".join(f"{i}.5 1 2\n" for i in range(MAX_TABLE_SIGNALS + 1)).encode()
    assert refusal(lambda: read_long(over, path=_PATH, options=_OPTIONS)) == (
        (
            f"the table has {MAX_TABLE_SIGNALS + 1} distinct x values (incident_energy), "
            f"over max_signals={MAX_TABLE_SIGNALS} (option `max_signals`)"
        ),
        _TOO_MANY_SIGNALS_STEP,
    )


def test_the_width_of_a_long_table_is_not_a_signal_count() -> None:
    """A long table has three used columns; extra columns are not signals."""
    raw = render([[1.0, 5.0, 0.1, 9.0, 9.0], [2.0, 5.0, 0.2, 9.0, 9.0]])
    grid = read_long(raw, path=_PATH, options=signal_capped(2))
    assert grid.x.size == 2


_FINITE: Final = st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False)


@st.composite
def _distinct_points(draw: st.DrawFn) -> list[tuple[float, float]]:
    """Draw points at their own x and their own y: ``n`` of the ``n * n`` grid points.

    Returns:
        list[tuple[float, float]]: Two to thirty ``(x, y)`` points; no two share an x or a y.
    """
    xs = draw(st.lists(_FINITE, min_size=2, max_size=30, unique=True))
    ys = draw(st.lists(_FINITE, min_size=len(xs), max_size=len(xs), unique=True))
    return list(zip(xs, ys, strict=True))


@st.composite
def _shared_points(draw: st.DrawFn) -> list[tuple[float, float]]:
    """Draw points from a few x and y values, so that points share coordinates.

    Returns:
        list[tuple[float, float]]: Two to thirty ``(x, y)`` points of a small grid, any of them
            possibly the same point twice.
    """
    xs = draw(st.lists(_FINITE, min_size=1, max_size=5, unique=True))
    ys = draw(st.lists(_FINITE, min_size=1, max_size=5, unique=True))
    point = st.tuples(st.sampled_from(xs), st.sampled_from(ys))
    return draw(st.lists(point, min_size=2, max_size=30))


def _is_grid(points: list[tuple[float, float]]) -> bool:
    """Tell whether points are every point of the grid they span, each exactly once.

    Returns:
        bool: True for a complete grid without a repeated point.
    """
    nx = len({x for x, _ in points})
    ny = len({y for _, y in points})
    return len(set(points)) == len(points) == nx * ny


@st.composite
def _scattered(draw: st.DrawFn) -> list[list[float]]:
    """Draw a scattered XYZ table: points that are not each point of a grid exactly once.

    The points are either all at their own x and y, or share x and y values with gaps in
    the grid they span; either kind may repeat one of its points.

    Returns:
        list[list[float]]: ``[x, y, z]`` rows that are not a complete grid.
    """
    points = draw(_distinct_points() | _shared_points())
    if draw(st.booleans()):
        points.append(draw(st.sampled_from(points)))
    assume(not _is_grid(points))
    zs = draw(st.lists(_FINITE, min_size=len(points), max_size=len(points)))
    return [[x, y, z] for (x, y), z in zip(points, zs, strict=True)]


def test_the_scattered_tables_include_shared_coordinates_and_repeats() -> None:
    """The strategy reaches the cases a strategy of distinct points alone would miss."""
    assert not _is_grid([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
    assert not _is_grid([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 1.0)])
    assert _is_grid([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)])
    find(_scattered(), lambda rows: len({row[0] for row in rows}) < len(rows) > 2)
    find(_scattered(), lambda rows: len({(row[0], row[1]) for row in rows}) < len(rows))


@given(rows=_scattered())
def test_scattered_xyz_never_becomes_a_grid(rows: list[list[float]]) -> None:
    """Scattered points are refused, never gridded, from text and from arrays alike."""
    columns = np.array(rows, dtype=np.float64)
    table = LongTable(
        x=columns[:, 0],
        y=columns[:, 1],
        z=columns[:, 2],
        x_name="x",
        y_name="y",
        x_unit="eV",
        y_unit="eV",
        z_unit="counts",
    )
    with pytest.raises(NonRectangularGridError):
        from_long(table, source=_SOURCE)
    with pytest.raises(NonRectangularGridError):
        read_long(render(rows), path=_PATH, options=_OPTIONS)


_SCATTERED_TO_GRID: Final = frozenset(
    {
        "griddata",
        "LinearNDInterpolator",
        "NearestNDInterpolator",
        "CloughTocher2DInterpolator",
        "RBFInterpolator",
        "Rbf",
        "interp2d",
        "bisplrep",
        "SmoothBivariateSpline",
        "LSQBivariateSpline",
        "LinearTriInterpolator",
        "CubicTriInterpolator",
        "histogram2d",
        "histogramdd",
        "binned_statistic_2d",
        "binned_statistic_dd",
        "pivot",
        "pivot_table",
    }
)
"""The names of functions that turn scattered XYZ points into values on a grid."""

_DISPLAY: Final = "show"
"""The package of `spectrafit` where gridding scattered points for display is allowed."""


def _names(node: ast.AST) -> list[str]:
    """Give the names a node can reach a function by.

    A name, an attribute, the names of an import, or a string constant (``getattr(m, "x")``,
    ``importlib`` paths); a dotted name counts by its last part.

    Returns:
        list[str]: The names, empty for any other node.
    """
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            names = [name]
        case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
            names = [alias.name for alias in aliases]
        case ast.Constant(value=str(text)):
            names = [text]
        case _:
            names = []
    return [name.rsplit(".", 1)[-1] for name in names]


def _gridding_uses(path: Path, root: Path) -> list[str]:
    """Find the names of scattered-to-grid functions in one module.

    Args:
        path (Path): The module.
        root (Path): The package root, for the reported path.

    Returns:
        list[str]: ``"<path>:<line> <name>"`` per name found.
    """
    return [
        f"{path.relative_to(root).as_posix()}:{getattr(node, 'lineno', 0)} {name}"
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        for name in _names(node)
        if name in _SCATTERED_TO_GRID
    ]


def _fit_side_gridding(root: Path) -> list[str]:
    """Find scattered-to-grid functions anywhere in a package except its display package.

    Args:
        root (Path): The package directory.

    Returns:
        list[str]: Every use outside ``root / "show"``.
    """
    return [
        use
        for path in sorted(root.rglob("*.py"))
        if path.relative_to(root).parts[0] != _DISPLAY
        for use in _gridding_uses(path, root)
    ]


def test_no_scattered_point_gridding_outside_the_display_package() -> None:
    """Griddata and its kin are display-only: nothing that feeds a fit grids scattered points."""
    assert _fit_side_gridding(Path(spectrafit.__file__).parent) == []


_PLANTED: Final = (
    "from scipy.interpolate import griddata",
    "import scipy.interpolate\nz = scipy.interpolate.griddata(p, v, g)",
    "from scipy import interpolate as i\nf = i.RBFInterpolator(p, v)",
    "f = LinearNDInterpolator(p, v)",
    "import numpy as np\nh, ex, ey = np.histogram2d(x, y, bins=8, weights=z)",
    "from numpy import histogramdd",
    "import scipy.interpolate as si\nf = getattr(si, 'griddata')",
    "import importlib\nf = importlib.import_module('scipy.interpolate').__dict__['griddata']",
    "from scipy.stats import binned_statistic_2d",
    "grid = frame.pivot_table(index='y', columns='x', values='z')",
    "grid = frame.pivot(index='y', columns='x', values='z')",
    "from matplotlib.tri import LinearTriInterpolator",
)
"""Ways a module can grid scattered points; the scan must see each."""


@pytest.mark.parametrize("line", _PLANTED)
def test_the_scan_finds_gridding_outside_the_display_package(tmp_path: Path, line: str) -> None:
    (tmp_path / "prep").mkdir()
    (tmp_path / "prep" / "planted.py").write_text(line + "\n")
    (tmp_path / _DISPLAY).mkdir()
    (tmp_path / _DISPLAY / "allowed.py").write_text(line + "\n")
    found = _fit_side_gridding(tmp_path)
    assert found
    assert all(use.startswith("prep/planted.py:") for use in found)


def test_the_scan_fails_on_a_planted_module_in_a_copy_of_the_package(tmp_path: Path) -> None:
    """Positive control: the check of the real package, run on a copy with one module added."""
    package = Path(spectrafit.__file__).parent
    copy = tmp_path / "spectrafit"
    for path in package.rglob("*.py"):
        target = copy / path.relative_to(package)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    assert _fit_side_gridding(copy) == []
    (copy / "reading" / "planted.py").write_text(
        "import numpy as np\n\n\ndef grid(x, y, z):\n    return np.histogram2d(x, y, weights=z)\n"
    )
    assert _fit_side_gridding(copy) == ["reading/planted.py:5 histogram2d"]


def test_a_grid_over_the_whole_range_of_a_float_is_read() -> None:
    raw = b"".join(
        b"%s %s 1\n" % (x, y) for y in (b"-1.7e308", b"1.7e308") for x in (b"-1.7e308", b"1.7e308")
    )
    grid = read_long(raw, path=_PATH, options=_OPTIONS)
    assert grid.x.tolist() == [-1.7e308, 1.7e308]
    with pytest.raises(ValidationError, match="strictly increasing"):
        Grid2D.model_validate({**dict(grid), "x": grid.x[::-1]})
