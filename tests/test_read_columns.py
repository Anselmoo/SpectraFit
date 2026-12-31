"""Columns reader: delimited tables into signals, bit-exact.

The truth is built with NumPy, rendered to text by the test-local `render` with ``repr(float)``
(which round-trips) and read back; every comparison is exact equality, not a tolerance.
"""

import tomllib
import tracemalloc
from pathlib import Path
from typing import Final, Literal

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.read_fixtures import columns_options, gaussian, refusal, render, same

import spectrafit as sf
from spectrafit.errors import SpectraFitError
from spectrafit.project.operations import ReadSignals
from spectrafit.project.session import ProjectSession
from spectrafit.reading import columns
from spectrafit.reading._files import ReadError, file_hash
from spectrafit.reading.columns import (
    MAX_TABLE_BYTES,
    MAX_TABLE_BYTES_CEILING,
    MAX_TABLE_ROWS,
    MAX_TABLE_ROWS_CEILING,
    MAX_TABLE_SIGNALS,
    MAX_TABLE_SIGNALS_CEILING,
    ColumnsOptions,
    TableFormat,
    TableTooLargeError,
    _cell_count,
    _cells,
    _number,
    _plain_count,
    parse_table,
    read_columns,
)
from spectrafit.reading.read_step import Coordinate
from spectrafit.steps.paths import ProjectPath

type Truth = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]

_PATH = "data/spectrum.txt"


@pytest.fixture(name="truth")
def _truth() -> Truth:
    axis = np.linspace(7100.0, 7130.0, 61)
    return axis, gaussian(axis, 7112.5, 1.7) + 0.01, 0.5 * gaussian(axis, 7120.0, 2.3)


@pytest.mark.parametrize(
    ("delimiter", "decimal"),
    [(d, m) for d in ("whitespace", ",", ";", "\t") for m in (".", ",") if (d, m) != (",", ",")],
)
def test_columns_round_trip_exactly(delimiter: str, decimal: str, truth: Truth) -> None:
    axis, first, second = truth
    head = "# Fe K-edge, synthetic\n\n  # indented comment\nenergy intensity\n"
    raw = render(
        zip(axis, first, second, strict=True),
        delimiter=delimiter,
        decimal=decimal,
        head=head,
    )
    result = read_columns(
        raw,
        path=_PATH,
        options=columns_options(delimiter=delimiter, decimal=decimal, header_rows=1),
    )
    assert len(result.signals) == 2
    assert same(result.signals[0], axis, first)
    assert same(result.signals[1], axis, second)
    assert result.signals[0].source.sha256 == file_hash(raw)
    assert result.signals[0].source.path == _PATH
    assert result.signals[0].conditions == ()


def test_value_and_sigma_columns(truth: Truth) -> None:
    axis, first, second = truth
    sigma = 0.01 + 0.0 * axis
    table = list(
        zip(
            axis.tolist(),
            first.tolist(),
            sigma.tolist(),
            second.tolist(),
            (2 * sigma).tolist(),
            strict=True,
        )
    )
    result = read_columns(
        render(table),
        path=_PATH,
        options=columns_options(value_indices=(1, 3), sigma_indices=(2, 4)),
    )
    assert same(result.signals[1], axis, second)
    assert result.signals[1].sigma is not None
    assert np.array_equal(result.signals[1].sigma, 2 * sigma)
    assert result.signals[0].sigma is not None
    assert np.array_equal(result.signals[0].sigma, sigma)


def test_rows_orientation_reads_one_signal_per_row(truth: Truth) -> None:
    axis, first, second = truth
    result = read_columns(
        render([list(axis), list(first), list(second)]),
        path=_PATH,
        options=columns_options(orientation="rows"),
    )
    assert all(
        same(signal, axis, v) for signal, v in zip(result.signals, (first, second), strict=True)
    )
    assert len(result.signals) == 2
    assert np.array_equal(result.signals[0].axis, result.signals[1].axis)


def test_fifty_row_transient_matrix_reads_as_fifty_signals_on_one_axis() -> None:
    wavelengths = np.linspace(400.0, 700.0, 40)
    delays = np.concatenate([np.linspace(-1.0, 0.0, 10), np.geomspace(0.1, 1000.0, 40)])
    band_a, band_b = gaussian(wavelengths, 480.0, 25.0), gaussian(wavelengths, 610.0, 40.0)
    matrix = np.array(
        [
            0.8 * np.exp(-max(t, 0.0) / 2.0) * band_a - 0.3 * np.exp(-max(t, 0.0) / 90.0) * band_b
            for t in delays
        ]
    )
    corner = 123.456
    rows = [[corner, *wavelengths]] + [[t, *line] for t, line in zip(delays, matrix, strict=True)]
    options = columns_options(
        orientation="rows",
        delimiter=";",
        decimal=",",
        label_index=0,
        label_name="delay",
        label_unit="ps",
        axis_unit="nm",
        value_unit="mOD",
    )
    result = read_columns(
        render(rows, delimiter=";", decimal=",", head="# transient absorption\n"),
        path=_PATH,
        options=options,
    )
    assert len(result.signals) == 50
    for signal, delay, line in zip(result.signals, delays, matrix, strict=True):
        assert same(signal, wavelengths, line)
        assert [(c.name, c.value, c.unit) for c in signal.conditions] == [("delay", delay, "ps")]
        assert signal.axis_unit == "nm"
        assert signal.value_unit == "mOD"
    assert all(np.array_equal(s.axis, result.signals[0].axis) for s in result.signals)


def test_label_row_in_columns_orientation() -> None:
    axis = np.arange(5.0)
    rows = [[0.0, 10.0, 20.0], *[[a, a + 1.0, a + 2.0] for a in axis]]
    options = columns_options(label_index=0, label_name="temperature", label_unit="K")
    result = read_columns(render(rows), path=_PATH, options=options)
    assert [s.conditions[0].value for s in result.signals] == [10.0, 20.0]
    assert np.array_equal(result.signals[0].axis, axis)


def test_parse_table_returns_the_numbers_exactly() -> None:
    table = parse_table(b"\xef\xbb\xbf1e-05 -2.5\n+3. .5e+2\n", TableFormat())
    assert table == ((1e-05, -2.5), (3.0, 50.0))


@pytest.mark.parametrize(
    ("raw", "line"),
    [
        (b"1 2\n3\n", 2),
        (b"# c\n1 2\n3 x\n", 3),
        (b"1 2\n3 nan\n", 2),
        (b"1 2\n3 inf\n", 2),
        (b"1 2\n3 1e999\n", 2),
        (b"1 2\n3 1_0\n", 2),
        (b"1 2\n3 \xd9\xa1\n", 2),
        (b"1 2\n3 0x10\n", 2),
        (b"1 2\n3 1,5\n", 2),
        (b"1 2\n\n\n3 \xff\n", 4),
    ],
)
def test_bad_table_text_names_the_line(raw: bytes, line: int) -> None:
    with pytest.raises(ReadError, match=rf"line {line}\b"):
        parse_table(raw, TableFormat())


def test_decimal_comma_refuses_a_point_cell() -> None:
    with pytest.raises(ReadError, match=r"line 1"):
        parse_table(b"1,5 2.5\n", TableFormat(decimal=","))


def test_empty_cells_do_not_shift_columns() -> None:
    with pytest.raises(ReadError, match=r"line 1"):
        parse_table(b"\t1\t2\n", TableFormat(delimiter="\t"))


def test_file_without_numbers_is_refused() -> None:
    with pytest.raises(ReadError, match="no numeric rows"):
        parse_table(b"# only a comment\n\n", TableFormat())


@pytest.mark.parametrize(
    "fields",
    [
        {"axis_index": 5},
        {"value_indices": (7,)},
        {"value_indices": (1,), "sigma_indices": (9,)},
        {"label_index": 9, "label_name": "t", "label_unit": "s"},
    ],
)
def test_index_out_of_range_is_a_read_error(fields: dict[str, object]) -> None:
    with pytest.raises(ReadError, match="out of range"):
        read_columns(
            render([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
            path=_PATH,
            options=columns_options(**fields),
        )


def test_one_point_is_not_a_signal() -> None:
    with pytest.raises(ReadError, match="valid signal"):
        read_columns(render([[1.0, 2.0]]), path=_PATH, options=columns_options())


def test_non_positive_sigma_is_a_read_error() -> None:
    raw = render([[1.0, 2.0, 0.0], [2.0, 3.0, 0.1]])
    with pytest.raises(ReadError, match="sigma"):
        read_columns(
            raw, path=_PATH, options=columns_options(value_indices=(1,), sigma_indices=(2,))
        )


@pytest.mark.parametrize("path", ["/srv/private/secret/data.txt", "../up.txt", "", "a\\b.txt"])
def test_bad_path_is_refused_without_echoing_it(path: str) -> None:
    with pytest.raises(ReadError) as caught:
        read_columns(render([[1.0, 2.0], [2.0, 3.0]]), path=path, options=columns_options())
    assert "/srv" not in str(caught.value)
    assert "secret" not in str(caught.value)


def test_errors_carry_no_path_and_are_value_errors() -> None:
    with pytest.raises(ValueError, match="line 1") as caught:
        read_columns(b"abc\n", path=_PATH, options=columns_options())
    assert "data/" not in str(caught.value)


@pytest.mark.parametrize(
    "fields",
    [
        {"delimiter": ",", "decimal": ","},
        {"label_index": 0},
        {"label_index": 0, "label_name": "t"},
        {"sigma_indices": (1,)},
        {"value_indices": (1, 2), "sigma_indices": (3,)},
        {"value_indices": (0,)},
        {"value_indices": (1, 1)},
        {"axis_unit": ""},
        {"comment_prefix": ""},
        {"comment_prefix": "#####"},
        {"header_rows": -1},
        {"axis_index": -1},
        {"unknown": 1},
    ],
)
def test_inconsistent_options_are_refused(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        columns_options(**fields)


def test_options_fill_from_a_toml_table() -> None:
    text = """
orientation = "rows"
axis_index = 0
value_indices = [1, 2]
sigma_indices = [3, 4]
label_index = 0
label_name = "delay"
label_unit = "ps"
axis_unit = "nm"
value_unit = "mOD"

[table]
delimiter = ";"
decimal = ","
comment_prefix = "%"
header_rows = 2
"""
    options = ColumnsOptions.model_validate(tomllib.loads(text))
    assert options.value_indices == (1, 2)
    assert options.table.delimiter == ";"


@given(
    values=st.lists(
        st.tuples(
            st.floats(allow_nan=False, allow_infinity=False, width=64),
            st.floats(allow_nan=False, allow_infinity=False, width=64),
        ),
        min_size=2,
        max_size=30,
    ),
    delimiter=st.sampled_from(["whitespace", ",", ";", "\t"]),
    decimal=st.sampled_from([".", ","]),
)
def test_random_finite_floats_round_trip(
    values: list[tuple[float, float]], delimiter: str, decimal: str
) -> None:
    if decimal == "," and delimiter == ",":
        decimal = "."
    raw = render([list(pair) for pair in values], delimiter=delimiter, decimal=decimal)
    result = read_columns(
        raw, path=_PATH, options=columns_options(delimiter=delimiter, decimal=decimal)
    )
    assert same(
        result.signals[0],
        np.array([a for a, _ in values]),
        np.array([b for _, b in values]),
    )


def test_a_table_with_only_an_axis_has_no_signal() -> None:
    with pytest.raises(ReadError, match="no value column"):
        read_columns(render([[1.0], [2.0], [3.0]]), path=_PATH, options=columns_options())


def test_a_megabyte_of_digits_before_a_bad_character_is_refused_quickly() -> None:
    with pytest.raises(ReadError, match="line 1"):
        parse_table(b"1 " + b"0" * 1_000_000 + b"x\n", TableFormat())


_NOT_A_NUMBER_STEP = "check the table.delimiter, table.decimal and table.header_rows options"


def test_a_cell_that_is_not_a_number_says_what_to_check() -> None:
    assert refusal(lambda: parse_table(b"1 2\n3 x\n", TableFormat())) == (
        "line 2: cell 'x' is not a number",
        _NOT_A_NUMBER_STEP,
    )


def test_an_overflowing_cell_says_what_to_do() -> None:
    assert refusal(lambda: parse_table(b"1 2\n3 1e999\n", TableFormat())) == (
        "line 2: cell '1e999' is too large for float64",
        "remove or replace the value",
    )


@pytest.mark.parametrize(
    ("length", "shown"),
    [(1, "x"), (39, "x" * 39), (40, "x" * 40), (41, "x" * 40 + "..."), (100, "x" * 40 + "...")],
)
def test_a_long_cell_is_cut_at_forty_characters_in_the_message(length: int, shown: str) -> None:
    problem, _ = refusal(lambda: parse_table(b"x" * length + b"\n", TableFormat()))
    assert problem == f"line 1: cell {shown!r} is not a number"


def test_the_line_of_a_bad_byte_counts_a_newline_at_the_start_of_the_file() -> None:
    assert refusal(lambda: parse_table(b"\n\xff\n", TableFormat())) == (
        "line 2: the file is not UTF-8 text",
        "save the file as UTF-8",
    )


@pytest.mark.parametrize("header_rows", [1, 2, 3, 4])
def test_exactly_header_rows_lines_are_skipped(header_rows: int) -> None:
    head = b"".join(b"title line %d\n" % n for n in range(header_rows))
    assert parse_table(head + b"1 2\n3 4\n", TableFormat(header_rows=header_rows)) == (
        (1.0, 2.0),
        (3.0, 4.0),
    )


def test_a_header_line_after_the_skipped_ones_is_a_number_error() -> None:
    problem, _ = refusal(lambda: parse_table(b"t\nu\nv\n1 2\n", TableFormat(header_rows=2)))
    assert problem == "line 3: cell 'v' is not a number"


def test_a_cell_is_not_stripped_of_letters_at_the_line_end() -> None:
    problem, _ = refusal(lambda: parse_table(b"1;2X\n", TableFormat(delimiter=";")))
    assert problem == "line 1: cell '2X' is not a number"


def test_a_row_of_another_length_says_how_to_fix_it() -> None:
    assert refusal(lambda: parse_table(b"1 2\n3\n", TableFormat())) == (
        "line 2: 1 cells, but the first row has 2",
        "make every row the same length or skip the line",
    )


def test_a_file_without_rows_says_what_to_check() -> None:
    assert refusal(lambda: parse_table(b"# note\n\n", TableFormat())) == (
        "the file has no numeric rows",
        "check table.header_rows and table.comment_prefix",
    )


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"axis_index": 5}, "axis_index 5 is out of range: the table has 2 of them"),
        ({"value_indices": (7,)}, "value index 7 is out of range: the table has 2 of them"),
        (
            {"value_indices": (1,), "sigma_indices": (9,)},
            "sigma index 9 is out of range: the table has 2 of them",
        ),
        (
            {"label_index": 9, "label_name": "t", "label_unit": "s"},
            "label_index 9 is out of range",
        ),
    ],
)
def test_an_index_out_of_range_names_the_option_and_the_fix(
    fields: dict[str, object], problem: str
) -> None:
    raw = render([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    assert refusal(lambda: read_columns(raw, path=_PATH, options=columns_options(**fields))) == (
        problem,
        "correct the index in the options",
    )


def test_a_table_with_only_an_axis_says_what_to_check() -> None:
    raw = render([[1.0], [2.0], [3.0]])
    assert refusal(lambda: read_columns(raw, path=_PATH, options=columns_options())) == (
        "the table has no value column besides the axis",
        "check axis_index and value_indices",
    )


def test_a_bad_path_says_what_a_path_must_be() -> None:
    raw = render([[1.0, 2.0], [2.0, 3.0]])
    assert refusal(lambda: read_columns(raw, path="../up.txt", options=columns_options())) == (
        "the path is not a portable project-relative path",
        "give a relative path inside the project",
    )


def test_an_invalid_signal_names_its_cause_and_the_indices_to_check() -> None:
    raw = render([[1.0, 2.0]])
    assert refusal(lambda: read_columns(raw, path=_PATH, options=columns_options())) == (
        (
            "the table does not make a valid signal: "
            "value: Value error, a signal needs at least 2 points, got 1"
        ),
        "check the axis, value and sigma indices",
    )


def test_a_non_positive_sigma_names_its_cause() -> None:
    raw = render([[1.0, 2.0, 0.0], [2.0, 3.0, 0.1]])
    options = columns_options(value_indices=(1,), sigma_indices=(2,))
    problem, _ = refusal(lambda: read_columns(raw, path=_PATH, options=options))
    assert problem == (
        "the table does not make a valid signal: "
        "value: Value error, sigma must be positive, got 0.0 at index 0"
    )


def test_a_label_with_an_empty_unit_keeps_the_empty_unit() -> None:
    rows = [[0.0, 10.0], [1.0, 11.0], [2.0, 12.0]]
    options = columns_options(label_index=0, label_name="cycle", label_unit="")
    (signal,) = read_columns(render(rows), path=_PATH, options=options).signals
    assert [(c.name, c.value, c.unit) for c in signal.conditions] == [("cycle", 10.0, "")]


def test_the_label_index_is_checked_against_the_rows_not_the_columns() -> None:
    options = columns_options(label_index=2, label_name="cycle", label_unit="")
    last_row = render([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    (signal,) = read_columns(last_row, path=_PATH, options=options).signals
    assert [(c.name, c.value, c.unit) for c in signal.conditions] == [("cycle", 6.0, "")]
    assert same(signal, np.array([1.0, 3.0]), np.array([2.0, 4.0]))
    wide = render([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert refusal(lambda: read_columns(wide, path=_PATH, options=options)) == (
        "label_index 2 is out of range",
        "correct the index in the options",
    )


_TOO_LARGE_ROWS_STEP = "raise max_rows in the table options (at most 8388608) or split the file"
_TOO_LARGE_BYTES_STEP = "raise max_bytes in the table options (at most 268435456) or split the file"


def capped(**caps: int) -> ColumnsOptions:
    """Build default columns options whose table carries the given caps.

    Returns:
        ColumnsOptions: The validated options.
    """
    return ColumnsOptions.model_validate({"axis_unit": "eV", "value_unit": "a.u.", "table": caps})


def test_the_default_caps_and_ceilings_are_the_decided_ones() -> None:
    """64 MiB and 2**21 rows by default, 256 MiB and 2**23 rows at most."""
    assert (MAX_TABLE_BYTES, MAX_TABLE_ROWS) == (64 * 1024 * 1024, 2**21)
    assert (MAX_TABLE_BYTES_CEILING, MAX_TABLE_ROWS_CEILING) == (256 * 2**20, 2**23)
    assert (TableFormat().max_bytes, TableFormat().max_rows) == (MAX_TABLE_BYTES, MAX_TABLE_ROWS)


def test_the_default_signal_cap_and_ceiling_are_the_decided_ones() -> None:
    """2**12 signals by default, 2**16 at most."""
    assert (MAX_TABLE_SIGNALS, MAX_TABLE_SIGNALS_CEILING) == (2**12, 2**16)
    assert TableFormat().max_signals == MAX_TABLE_SIGNALS


def test_a_table_of_exactly_max_bytes_is_read() -> None:
    raw = b"1 2\n3 4\n"
    assert parse_table(raw, TableFormat(max_bytes=len(raw))) == ((1.0, 2.0), (3.0, 4.0))


def test_one_byte_over_max_bytes_is_refused_before_decoding() -> None:
    raw = b"1 2\n3 4\n\xff"
    assert refusal(lambda: parse_table(raw, TableFormat(max_bytes=len(raw) - 1))) == (
        f"the file has {len(raw)} bytes, over max_bytes={len(raw) - 1} (option `max_bytes`)",
        _TOO_LARGE_BYTES_STEP,
    )


def test_a_table_of_exactly_max_rows_is_read() -> None:
    raw = b"# head\n1 2\n\n3 4\n5 6\n"
    assert len(parse_table(raw, TableFormat(max_rows=3))) == 3


def test_rows_over_max_rows_are_refused_with_the_full_count() -> None:
    """The message gives the number of numeric rows in the file, not just the cap plus one."""
    raw = b"# head\n1 2\n\n3 4\n5 6\n7 x\n# note\n\n8 9\n"
    assert refusal(lambda: parse_table(raw, TableFormat(max_rows=3))) == (
        "the table has 5 numeric rows, over max_rows=3 (option `max_rows`)",
        _TOO_LARGE_ROWS_STEP,
    )


def test_one_row_cap_reads_exactly_one_row() -> None:
    assert parse_table(b"1 2\n", TableFormat(max_rows=1)) == ((1.0, 2.0),)
    problem, _ = refusal(lambda: parse_table(b"1 2\n3 4\n", TableFormat(max_rows=1)))
    assert problem == "the table has 2 numeric rows, over max_rows=1 (option `max_rows`)"


def test_comment_blank_and_header_lines_do_not_count_as_rows() -> None:
    raw = b"# a\n\n  \ntitle\n1 2\n"
    assert parse_table(raw, TableFormat(header_rows=1, max_rows=1)) == ((1.0, 2.0),)


def test_the_size_error_is_a_sibling_of_the_read_error() -> None:
    """One level below `SpectraFitError` like `NonRectangularGridError`."""
    assert TableTooLargeError.__bases__ == (SpectraFitError, ValueError)
    assert not issubclass(TableTooLargeError, ReadError)


def test_the_default_byte_cap_applies() -> None:
    """At the default cap the bytes are parsed; one byte more is refused unread."""
    with pytest.raises(ReadError, match="no numeric rows"):
        parse_table(b"#" * MAX_TABLE_BYTES, TableFormat())
    with pytest.raises(TableTooLargeError, match=f"over max_bytes={MAX_TABLE_BYTES} "):
        parse_table(b"#" * (MAX_TABLE_BYTES + 1), TableFormat())


def test_the_default_row_cap_applies() -> None:
    raw = b"0\n" * (MAX_TABLE_ROWS + 1)
    message = (
        f"the table has {MAX_TABLE_ROWS + 1} numeric rows, over max_rows={MAX_TABLE_ROWS} "
        "(option `max_rows`)"
    )
    assert refusal(lambda: parse_table(raw, TableFormat())) == (message, _TOO_LARGE_ROWS_STEP)


def test_read_columns_refuses_an_oversized_file_before_hashing_it() -> None:
    """The size check runs first, so an attacker-sized input costs no hash pass."""
    raw = b"#" * (MAX_TABLE_BYTES + 1)
    with pytest.raises(TableTooLargeError):
        read_columns(raw, path="/not/portable", options=columns_options())


def test_read_columns_uses_the_caps_of_its_options() -> None:
    raw = b"1 2\n3 4\n5 6\n"
    exact = capped(max_bytes=len(raw), max_rows=3)
    assert len(read_columns(raw, path=_PATH, options=exact).signals[0].axis) == 3
    with pytest.raises(TableTooLargeError, match=f"over max_bytes={len(raw) - 1} "):
        read_columns(raw, path=_PATH, options=capped(max_bytes=len(raw) - 1))
    with pytest.raises(TableTooLargeError, match="has 3 numeric rows, over max_rows=2 "):
        read_columns(raw, path=_PATH, options=capped(max_rows=2))


@pytest.mark.parametrize("field", ["max_bytes", "max_rows", "max_signals"])
def test_options_can_raise_a_cap_up_to_its_ceiling(field: str) -> None:
    """Options (TOML, MCP) may set a cap, but never above the hard ceiling or below one."""
    ceiling = {
        "max_bytes": MAX_TABLE_BYTES_CEILING,
        "max_rows": MAX_TABLE_ROWS_CEILING,
        "max_signals": MAX_TABLE_SIGNALS_CEILING,
    }[field]
    assert getattr(TableFormat.model_validate({field: ceiling}), field) == ceiling
    assert getattr(capped(**{field: 1}).table, field) == 1
    for bad in (ceiling + 1, 0, -1):
        with pytest.raises(ValidationError, match=field):
            TableFormat.model_validate({field: bad})
        with pytest.raises(ValidationError, match=field):
            capped(**{field: bad})


_TOO_MANY_SIGNALS_STEP = "raise max_signals in the table options (at most 65536) or split the file"


@pytest.mark.parametrize(
    ("raw", "delimiter", "rows"),
    [
        (b"1 2\r3 4\r5 6\r", "whitespace", ((1.0, 2.0), (3.0, 4.0), (5.0, 6.0))),
        (b"1 2\r\n3 4\r\n5 6\r\n", "whitespace", ((1.0, 2.0), (3.0, 4.0), (5.0, 6.0))),
        (b"1 2\r\n3 4\r5 6\n", "whitespace", ((1.0, 2.0), (3.0, 4.0), (5.0, 6.0))),
        (b"1,2\r3,4\r5,6", ",", ((1.0, 2.0), (3.0, 4.0), (5.0, 6.0))),
        (b"1;2\r\n\r\n3;4\r5;6\r\n", ";", ((1.0, 2.0), (3.0, 4.0), (5.0, 6.0))),
    ],
)
def test_a_line_ends_at_lf_crlf_or_a_lone_cr(
    raw: bytes, delimiter: Literal["whitespace", ",", ";"], rows: tuple[tuple[float, ...], ...]
) -> None:
    """CR-only files are read row by row, so the row cap sees every row."""
    assert parse_table(raw, TableFormat(delimiter=delimiter)) == rows
    assert parse_table(raw, TableFormat(delimiter=delimiter, max_rows=3)) == rows
    assert refusal(lambda: parse_table(raw, TableFormat(delimiter=delimiter, max_rows=1))) == (
        "the table has 3 numeric rows, over max_rows=1 (option `max_rows`)",
        _TOO_LARGE_ROWS_STEP,
    )


@pytest.mark.parametrize(
    ("raw", "delimiter", "rows"),
    [
        (b"# note\x0c9 9\n1 2\n3 4\n", "whitespace", ((1.0, 2.0), (3.0, 4.0))),
        ("1,2\u0085,3\n".encode(), ",", ((1.0, 2.0, 3.0),)),
        (b"1,2\x0c,3\n", ",", ((1.0, 2.0, 3.0),)),
        ("1 2\u2028 3\x0b4\x1c5\n".encode(), "whitespace", ((1.0, 2.0, 3.0, 4.0, 5.0),)),
        (
            "1 2\u2029\x1d3\x1e4\n6 7 8 9\n".encode(),
            "whitespace",
            ((1.0, 2.0, 3.0, 4.0), (6.0, 7.0, 8.0, 9.0)),
        ),
    ],
)
def test_other_line_breaks_of_splitlines_keep_their_meaning(
    raw: bytes, delimiter: Literal["whitespace", ","], rows: tuple[tuple[float, ...], ...]
) -> None:
    """VT, FF, FS to RS, NEL and the Unicode line separators end no line."""
    assert parse_table(raw, TableFormat(delimiter=delimiter, max_rows=len(rows))) == rows


def test_a_raw_nel_byte_is_still_not_utf8() -> None:
    """The lone byte 0x85 is still not UTF-8 text."""
    assert refusal(lambda: parse_table(b"1,2\x85,3\n", TableFormat(delimiter=","))) == (
        "line 1: the file is not UTF-8 text",
        "save the file as UTF-8",
    )


@pytest.mark.parametrize(
    ("raw", "problem"),
    [
        (b"1 2\r3 x\r", "line 2: cell 'x' is not a number"),
        (b"1 2\r\n3 x\r\n", "line 2: cell 'x' is not a number"),
        (b"1 2\r\r3 4\r5\r", "line 4: 1 cells, but the first row has 2"),
        (b"1 2\r3 4\r\xff\n", "line 3: the file is not UTF-8 text"),
        (b"1 2\r\n\xff", "line 2: the file is not UTF-8 text"),
        (b"1 2\r\n\r\xff", "line 3: the file is not UTF-8 text"),
    ],
)
def test_line_numbers_count_the_same_three_endings(raw: bytes, problem: str) -> None:
    """A reported line number counts LF, CRLF and a lone CR, CRLF as one."""
    assert refusal(lambda: parse_table(raw, TableFormat()))[0] == problem


_LINE_TEXT = st.text(
    alphabet=st.sampled_from(
        [
            "1",
            "x",
            " ",
            ",",
            ";",
            "\t",
            "\x0b",
            "\x0c",
            "\x1c",
            "\x1f",
            "\x85",
            "\xa0",
            "\u2028",
            "\u3000",
        ]
    ),
    max_size=30,
)


@given(line=_LINE_TEXT, delimiter=st.sampled_from(["whitespace", ",", ";", "\t"]))
def test_the_cell_count_agrees_with_the_split(
    line: str, delimiter: Literal["whitespace", ",", ";", "\t"]
) -> None:
    """The signal count from the separators is exactly the number of cells the row splits into."""
    table = TableFormat(delimiter=delimiter)
    assert _cell_count(line, table) == len(_cells(line, table))


def wide(width: int, *, rows: int = 2, delimiter: str = " ") -> bytes:
    """Write a table of ``rows`` rows of ``width`` cells, the first cell the axis.

    Returns:
        bytes: The text, one line per row.
    """
    line = delimiter.join(str(float(i + 1)) for i in range(width))
    return ("\n".join(line.replace("1.0", f"{r}.5", 1) for r in range(rows)) + "\n").encode()


def test_columns_at_the_signal_cap_are_read() -> None:
    """A first row of exactly ``max_signals`` cells is read."""
    read = read_columns(wide(3), path=_PATH, options=capped(max_signals=3))
    assert len(read.signals) == 2


@pytest.mark.parametrize("value_indices", [None, (1,)])
def test_columns_over_the_signal_cap_are_refused(value_indices: tuple[int, ...] | None) -> None:
    """Every cell counts, axis and unselected ones included."""
    options = ColumnsOptions.model_validate(
        {
            "axis_unit": "eV",
            "value_unit": "a.u.",
            "value_indices": value_indices,
            "table": {"max_signals": 3},
        }
    )
    assert refusal(lambda: read_columns(wide(4), path=_PATH, options=options)) == (
        "the first row has 4 cells, over max_signals=3 (option `max_signals`)",
        _TOO_MANY_SIGNALS_STEP,
    )


def test_the_width_is_counted_before_the_cells_are_converted() -> None:
    """A too-wide first row of non-numbers is a size refusal, not a cell error."""
    raw = b"# head\n\na b c d\n1 2 3 4\n"
    problem, _ = refusal(
        lambda: parse_table(raw, TableFormat(max_signals=3), orientation="columns")
    )
    assert problem == "the first row has 4 cells, over max_signals=3 (option `max_signals`)"


def test_header_rows_are_not_the_first_numeric_row() -> None:
    """The width is taken from the first row that is parsed, after the header lines."""
    raw = b"h1 h2 h3 h4 h5\n1 2\n3 4\n"
    table = TableFormat(header_rows=1, max_signals=2)
    assert parse_table(raw, table, orientation="columns") == ((1.0, 2.0), (3.0, 4.0))


@pytest.mark.parametrize("delimiter", [",", ";", "\t"])
def test_a_delimited_row_counts_its_separators(delimiter: Literal[",", ";", "\t"]) -> None:
    """With a character delimiter the width is the number of separators plus one."""
    raw = wide(4, delimiter=delimiter)
    at = TableFormat(delimiter=delimiter, max_signals=4)
    assert len(parse_table(raw, at, orientation="columns")[0]) == 4
    over = TableFormat(delimiter=delimiter, max_signals=3)
    assert refusal(lambda: parse_table(raw, over, orientation="columns"))[0] == (
        "the first row has 4 cells, over max_signals=3 (option `max_signals`)"
    )


def test_the_default_signal_cap_applies_to_columns() -> None:
    at = b" ".join([b"1"] * MAX_TABLE_SIGNALS) + b"\n"
    assert len(parse_table(at, TableFormat(), orientation="columns")[0]) == MAX_TABLE_SIGNALS
    over = b" ".join([b"1"] * (MAX_TABLE_SIGNALS + 1)) + b"\n"
    assert refusal(lambda: parse_table(over, TableFormat(), orientation="columns")) == (
        (
            f"the first row has {MAX_TABLE_SIGNALS + 1} cells, "
            f"over max_signals={MAX_TABLE_SIGNALS} (option `max_signals`)"
        ),
        _TOO_MANY_SIGNALS_STEP,
    )


def test_without_an_orientation_the_width_is_not_capped() -> None:
    """`parse_table` alone (the long reader) counts no signals; only the orientation does."""
    assert len(parse_table(wide(5), TableFormat(max_signals=2))[0]) == 5


def rows_options(**caps: int) -> ColumnsOptions:
    """Build row-oriented columns options whose table carries the given caps.

    Returns:
        ColumnsOptions: The validated options.
    """
    return ColumnsOptions.model_validate(
        {"axis_unit": "eV", "value_unit": "a.u.", "orientation": "rows", "table": caps}
    )


def test_rows_at_the_signal_cap_are_read_and_one_more_is_refused() -> None:
    """In rows orientation every numeric row is a signal, the axis row included."""
    options = rows_options(max_signals=3)
    assert len(read_columns(wide(10, rows=3), path=_PATH, options=options).signals) == 2
    assert refusal(lambda: read_columns(wide(10, rows=4), path=_PATH, options=options)) == (
        "the table has 4 numeric rows, over max_signals=3 (option `max_signals`)",
        _TOO_MANY_SIGNALS_STEP,
    )


def test_in_rows_orientation_the_smaller_cap_is_named() -> None:
    """The effective row cap is the smaller of the two; a tie names ``max_rows``."""
    smaller_rows = rows_options(max_rows=2, max_signals=5)
    assert len(read_columns(wide(4, rows=2), path=_PATH, options=smaller_rows).signals) == 1
    assert refusal(lambda: read_columns(wide(4, rows=3), path=_PATH, options=smaller_rows)) == (
        "the table has 3 numeric rows, over max_rows=2 (option `max_rows`)",
        _TOO_LARGE_ROWS_STEP,
    )
    tie = rows_options(max_rows=3, max_signals=3)
    assert refusal(lambda: read_columns(wide(4, rows=4), path=_PATH, options=tie))[0] == (
        "the table has 4 numeric rows, over max_rows=3 (option `max_rows`)"
    )


def test_the_default_signal_cap_applies_to_rows() -> None:
    at = b"1 2\n" * MAX_TABLE_SIGNALS
    assert len(parse_table(at, TableFormat(), orientation="rows")) == MAX_TABLE_SIGNALS
    over = b"1 2\n" * (MAX_TABLE_SIGNALS + 1)
    assert refusal(lambda: parse_table(over, TableFormat(), orientation="rows")) == (
        (
            f"the table has {MAX_TABLE_SIGNALS + 1} numeric rows, "
            f"over max_signals={MAX_TABLE_SIGNALS} (option `max_signals`)"
        ),
        _TOO_MANY_SIGNALS_STEP,
    )


def test_cr_only_rows_meet_the_signal_cap_in_rows_orientation() -> None:
    """Each CR-ended row is a signal, so ``max_signals`` counts them."""
    raw = b"1 2\r3 4\r5 6\r"
    assert parse_table(raw, TableFormat(max_signals=3), orientation="rows") == (
        (1.0, 2.0),
        (3.0, 4.0),
        (5.0, 6.0),
    )
    assert refusal(lambda: parse_table(raw, TableFormat(max_signals=2), orientation="rows")) == (
        "the table has 3 numeric rows, over max_signals=2 (option `max_signals`)",
        _TOO_MANY_SIGNALS_STEP,
    )


def test_a_wide_later_row_is_ragged_before_it_is_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """In columns orientation a later row is counted against the first before it is split."""
    raw = b"1 2\n" + b" ".join([b"7"] * 50) + b"\n"
    split: list[str] = []

    def spy(line: str, options: TableFormat) -> list[str]:
        split.append(line)
        return _cells(line, options)

    monkeypatch.setattr(columns, "_cells", spy)
    assert refusal(lambda: parse_table(raw, TableFormat(), orientation="columns")) == (
        "line 2: 50 cells, but the first row has 2",
        "make every row the same length or skip the line",
    )
    assert split == ["1 2"]


def test_the_columns_orientation_does_not_cap_rows_by_signals() -> None:
    """In columns orientation rows are points, so only ``max_rows`` bounds them."""
    raw = b"1 2\n" * 5
    assert len(parse_table(raw, TableFormat(max_signals=2), orientation="columns")) == 5


_MEMORY_BOUND = 27.5
"""The reversal threshold of peak memory per input byte."""


def test_rows_of_one_character_cells_stay_within_the_memory_bound() -> None:
    """A row of 1-character cells costs no Python object per cell.

    Traced Python and NumPy allocations of a rows read of two 512 KiB lines of ``0,0,...``
    stay below 27.5 bytes per input byte; a float per cell measured 35, the row-wise
    conversion 19.
    """
    line = b",".join([b"0"] * 2**18)
    raw = line + b"\n" + line + b"\n"
    options = columns_options(orientation="rows", delimiter=",")
    tracemalloc.start()
    try:
        read = read_columns(raw, path=_PATH, options=options)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(read.signals) == 1
    assert read.signals[0].values.size == 2**18
    assert peak / len(raw) < _MEMORY_BOUND


_ROW_CELLS = st.sampled_from(
    [
        "0",
        "-0",
        "5.",
        ".5",
        "+5",
        "1e308",
        "1.7976931348623157e308",
        "4.9e-324",
        "2.4703282292062328e-324",
        "1e-400",
        "123456789012345678901234567890.123456789012345678901234567890",
        "1e999",
        "-1e999",
        "nan",
        "inf",
        "1_0",
        "0x10",
        "١",
        "1.2.3",
        "1e",
        "e5",
        "+",
        "",
        "1.5",
        "2,5",
    ]
)
_ROW_PADS = st.sampled_from(["", " ", "  ", "\t", "\xa0", "\x0b"])


@st.composite
def _row_tables(draw: st.DrawFn) -> tuple[str, TableFormat]:
    """Draw a small table of numbers, near-numbers and odd blanks, with its format.

    Returns:
        tuple[str, TableFormat]: The text and the format it is read with.
    """
    delimiter, decimal = draw(
        st.sampled_from(
            [
                ("whitespace", "."),
                ("whitespace", ","),
                (",", "."),
                (";", "."),
                (";", ","),
                ("\t", "."),
                ("\t", ","),
            ]
        )
    )
    separator = {"whitespace": " ", ",": ",", ";": ";", "\t": "\t"}[delimiter]
    lines = []
    for _ in range(draw(st.integers(1, 4))):
        cells = draw(st.lists(st.tuples(_ROW_PADS, _ROW_CELLS, _ROW_PADS), min_size=1, max_size=5))
        lines.append(separator.join(left + cell + right for left, cell, right in cells))
    table = TableFormat.model_validate({"delimiter": delimiter, "decimal": decimal})
    return "\n".join(lines) + "\n", table


def _outcome(raw: bytes, table: TableFormat, orientation: Literal["rows"] | None) -> object:
    """Parse a table and give its rows as float bit patterns, or the refusal it raises.

    Returns:
        object: A tuple of rows of ``int`` bit patterns, or the ``(problem, next_step)`` pair.
    """
    try:
        rows = parse_table(raw, table, orientation=orientation)
    except SpectraFitError as error:
        return error.problem, error.next_step
    return tuple(tuple(int(np.float64(v).view(np.uint64)) for v in row) for row in rows)


@given(drawn=_row_tables())
def test_rows_are_converted_like_the_cell_by_cell_reference(
    drawn: tuple[str, TableFormat],
) -> None:
    """The row-wise conversion agrees with the per-cell path bit for bit.

    The orientation None reads cell by cell; ``"rows"`` converts a whole row with NumPy and
    falls back to the cells for anything unusual, so both give the same numbers or the same
    refusal, for every delimiter and decimal mark.
    """
    text, table = drawn
    raw = text.encode()
    assert _outcome(raw, table, "rows") == _outcome(raw, table, None)


_PLAIN_ROWS: Final[
    tuple[tuple[Literal["whitespace", ",", ";", "\t"], Literal[".", ","], str], ...]
] = (
    ("whitespace", ".", " 1.5 \t -2e3  +.5 "),
    ("whitespace", ",", "1,5\t2,25"),
    (",", ".", " 1.5 , 2 ,3 "),
    (";", ".", "1.5; 2 ;3"),
    (";", ",", "1,5 ; 2,25"),
    ("\t", ".", "1.5\t 2 \t3"),
    ("\t", ",", "1,5\t2,25"),
)
"""A plain row per delimiter and decimal mark, with blanks around its cells."""


@pytest.mark.parametrize(("delimiter", "decimal", "line"), _PLAIN_ROWS)
def test_a_plain_row_is_converted_without_a_call_per_cell(
    monkeypatch: pytest.MonkeyPatch,
    delimiter: Literal["whitespace", ",", ";", "\t"],
    decimal: Literal[".", ","],
    line: str,
) -> None:
    """In rows orientation a plain row never reaches the cell-by-cell conversion."""
    table = TableFormat(delimiter=delimiter, decimal=decimal)
    raw = (line + "\n").encode()
    expected = parse_table(raw, table)
    calls: list[str] = []

    def spy(cell: str, mark: str, number: int) -> float:
        calls.append(cell)
        return _number(cell, mark, number)

    monkeypatch.setattr(columns, "_number", spy)
    assert parse_table(raw, table, orientation="rows") == expected
    assert calls == []
    assert parse_table(b"1\x0b2\n", TableFormat(), orientation="rows") == ((1.0, 2.0),)
    assert calls == ["1", "2"]


_PLAIN_TOKENS = st.lists(
    st.tuples(
        st.sampled_from(["0", "-1.5", "+.5", "5.", "2e-3", "1E+300"]),
        st.text(alphabet=" \t", min_size=1, max_size=4),
    ),
    min_size=1,
    max_size=12,
)


@given(
    tokens=_PLAIN_TOKENS,
    delimiter=st.sampled_from(["whitespace", ",", ";", "\t"]),
    edges=st.tuples(st.sampled_from(["", " ", "\t "]), st.sampled_from(["", " ", " \t"])),
)
def test_the_plain_count_agrees_with_the_cell_count(
    tokens: list[tuple[str, str]],
    delimiter: Literal["whitespace", ",", ";", "\t"],
    edges: tuple[str, str],
) -> None:
    """The cells of a stripped plain row, counted from its bytes, are the cells of the line."""
    table = TableFormat(delimiter=delimiter)
    if delimiter == "whitespace":
        body = "".join(cell + blank for cell, blank in tokens).rstrip(" \t")
    else:
        body = delimiter.join(f" {cell} " for cell, _ in tokens)
    line = edges[0] + body + edges[1]
    if delimiter == "\t":
        line = line.strip(" \t")
    assert _plain_count(line.strip(" \t"), table) == _cell_count(line, table)


@pytest.mark.parametrize(
    ("raw", "problem"),
    [
        (b"1,2\n3,1e999\n", "line 2: cell '1e999' is too large for float64"),
        (b"1,2\n3,-1e999,x\n", "line 2: 3 cells, but the first row has 2"),
        (b"1,2\n3, x\n", "line 2: cell 'x' is not a number"),
        (b"1,2\n3,nan\n", "line 2: cell 'nan' is not a number"),
        (b"1,2\n3,\xd9\xa1\n", "line 2: cell '١' is not a number"),
        (b"1,2\n3,\n", "line 2: cell '' is not a number"),
    ],
)
def test_rows_keep_every_refusal(raw: bytes, problem: str) -> None:
    """The row-wise conversion refuses what the cells refuse, with the same words."""
    table = TableFormat(delimiter=",")
    assert refusal(lambda: parse_table(raw, table, orientation="rows"))[0] == problem


@pytest.mark.parametrize(
    ("raw", "line"),
    [
        (b"\xef\xbb\xbf1 2\r\n\xff", 2),
        (b"1 2\r\n\xff", 2),
        (b"\xef\xbb\xbf\xff", 1),
        (b"\xef\xbb\xbf1 2\n3 4\r\r\xff", 4),
    ],
)
def test_a_byte_order_mark_does_not_shift_the_line_number(raw: bytes, line: int) -> None:
    """The line of the first bad byte counts from the start of the text after the mark."""
    assert refusal(lambda: parse_table(raw, TableFormat()))[0] == (
        f"line {line}: the file is not UTF-8 text"
    )


_TABLE: Final = "0 1 2\n10 5 6\n11 7 8\n12 9 9\n"
"""A label row and three points of two spectra."""

_GOOD: Final = {
    "axis_unit": "eV",
    "value_unit": "a.u.",
    "label_index": 0,
    "label_name": "temperature",
    "label_unit": "K",
}


@pytest.fixture(name="project")
def _project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ProjectSession:
    monkeypatch.setenv("SPECTRAFIT_HOME", str(tmp_path / "home"))
    root = tmp_path / "project"
    root.mkdir()
    (root / "series.dat").write_text(_TABLE)
    (root / "map.dat").write_text("1 0 5\n2 0 6\n1 1 7\n2 1 8\n")
    sf.init_project(root)
    return sf.open_project(root)


def _read(project: ProjectSession, options: dict[str, str | int]) -> ReadSignals:
    path = ProjectPath.model_validate("series.dat")
    return sf.read(path=path, options=ColumnsOptions.model_validate(options), project=project)


@pytest.mark.parametrize("field", ["axis_unit", "value_unit", "label_name", "label_unit"])
@pytest.mark.parametrize("start", ["=", "+", "-", "@", "\t", "\r"])
def test_a_name_or_unit_that_starts_like_a_formula_is_refused(
    project: ProjectSession, field: str, start: str
) -> None:
    text = f"{start}1+1"
    with pytest.raises(ReadError) as caught:
        _read(project, {**_GOOD, field: text})
    assert repr(text) in str(caught.value)
    assert "a spreadsheet would run it as a formula" in str(caught.value)


@pytest.mark.parametrize("field", ["name", "unit"])
def test_a_coordinate_that_starts_like_a_formula_is_refused(
    project: ProjectSession, field: str
) -> None:
    coordinate = Coordinate.model_validate({"name": "delay", "unit": "ps", field: "@K"})
    with pytest.raises(ReadError, match="formula"):
        sf.read(
            path=ProjectPath.model_validate("map.dat"),
            options=ColumnsOptions(axis_unit="eV", value_unit="a.u."),
            file_type="long",
            coordinate=coordinate,
            project=project,
        )


def test_a_formula_character_inside_a_name_or_unit_is_read(project: ProjectSession) -> None:
    options = {
        **_GOOD,
        "axis_unit": "cm^-1",
        "value_unit": "a.u.=1",
        "label_name": "T@sample",
        "label_unit": " -K",
    }
    signal = _read(project, options).signals[0]
    assert (signal.axis_unit, signal.value_unit) == ("cm^-1", "a.u.=1")
    assert (signal.conditions[0].name, signal.conditions[0].unit) == ("T@sample", " -K")


@settings(
    max_examples=200, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(text=st.text(alphabet="=+-@\t\r aK1^.'", min_size=1, max_size=6))
def test_a_unit_is_refused_exactly_when_it_starts_like_a_formula(
    project: ProjectSession, text: str
) -> None:
    options = {**_GOOD, "label_unit": text}
    if text[0] in {"=", "+", "-", "@", "\t", "\r"}:
        with pytest.raises(ReadError, match="formula"):
            _read(project, options)
    else:
        assert _read(project, options).signals[0].conditions[0].unit == text
