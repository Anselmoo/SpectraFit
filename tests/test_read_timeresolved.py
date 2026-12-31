"""Time-resolved adapters: KiMoPack `.SIA` and skultrafast text, bit-exact.

The truth is built with NumPy and written to bytes by the test-local fixtures (``repr(float)``);
every comparison is exact equality. The packages themselves are not needed and not imported;
`tests/test_read_no_import.py` proves that.
"""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st
from tests.read_fixtures import refusal
from tests.timeresolved_fixtures import (
    AXIS,
    DELAYS,
    UNITS,
    VALUES,
    Style,
    matrix_text,
)

from spectrafit.reading import (
    MatrixLimits,
    TimeResolvedOptions,
    file_hash,
    read_kimopack_sia,
    read_skultrafast,
)
from spectrafit.reading.columns import ColumnsRead, TableFormat, TableTooLargeError
from spectrafit.reading.timeresolved import MatrixUnits, blank_corner

_PATH = "data/ta.SIA"
_OPTIONS = TimeResolvedOptions(units=UNITS)


def _check(
    read: ColumnsRead,
    raw: bytes,
    axis: npt.NDArray[np.float64] = AXIS,
    delays: npt.NDArray[np.float64] = DELAYS,
    values: npt.NDArray[np.float64] = VALUES,
) -> None:
    """Assert that a read is the truth, exactly, with units, delay conditions and source."""
    assert len(read.signals) == len(delays)
    for signal, delay, row in zip(read.signals, delays, values, strict=True):
        assert np.array_equal(signal.axis, axis)
        assert np.array_equal(signal.values, row)
        assert (signal.axis_unit, signal.value_unit) == ("nm", "mOD")
        (condition,) = signal.conditions
        assert (condition.name, condition.value, condition.unit) == ("delay", float(delay), "ps")
        assert signal.source.sha256 == file_hash(raw)
        assert signal.source.path == _PATH
        assert signal.sigma is None


@pytest.mark.parametrize("corner", ["0", "", "Delay", "12.5", "t/wl", "ps \\ nm"])
def test_sia_reads_one_signal_per_delay_whatever_the_corner_holds(corner: str) -> None:
    raw = matrix_text(AXIS, DELAYS, VALUES, Style(corner=corner))
    _check(read_kimopack_sia(raw, path=_PATH, options=_OPTIONS), raw)


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_sia_line_ends_comments_and_byte_order_mark(newline: str) -> None:
    body = matrix_text(
        AXIS, DELAYS, VALUES, Style(corner="x", newline=newline, head=f"# KiMoPack{newline}")
    )
    raw = b"\xef\xbb\xbf" + body
    _check(read_kimopack_sia(raw, path=_PATH, options=_OPTIONS), raw)


def test_sia_header_rows_and_decimal_comma() -> None:
    raw = matrix_text(
        AXIS, DELAYS, VALUES, Style(corner="Delay", decimal=",", head="title line\n\n")
    )
    options = TimeResolvedOptions(units=UNITS, decimal=",", header_rows=1)
    _check(read_kimopack_sia(raw, path=_PATH, options=options), raw)


def test_sia_transposed_has_the_delays_across() -> None:
    raw = matrix_text(AXIS, DELAYS, VALUES, Style(corner="nm", transpose=True))
    options = TimeResolvedOptions(units=UNITS, transpose=True)
    _check(read_kimopack_sia(raw, path=_PATH, options=options), raw)


def test_sia_names_the_delay_condition_as_asked() -> None:
    units = MatrixUnits(axis_unit="nm", delay_unit="ns", value_unit="a.u.", delay_name="pump_probe")
    raw = matrix_text(AXIS, DELAYS, VALUES)
    signal = read_kimopack_sia(raw, path=_PATH, options=TimeResolvedOptions(units=units)).signals[0]
    assert (signal.conditions[0].name, signal.conditions[0].unit) == ("pump_probe", "ns")
    assert (signal.axis_unit, signal.value_unit) == ("nm", "a.u.")


@pytest.mark.parametrize("corner", ["0", "", "Delay", "12.5"])
def test_skultrafast_reads_blank_separated_matrix(corner: str) -> None:
    raw = matrix_text(AXIS, DELAYS, VALUES, Style(corner=corner or "0", separator="  "))
    _check(read_skultrafast(raw, path=_PATH, options=_OPTIONS), raw)


def test_skultrafast_savetxt_form_and_transpose(tmp_path: Path) -> None:
    matrix = np.zeros((DELAYS.size + 1, AXIS.size + 1))
    matrix[0, 1:], matrix[1:, 0], matrix[1:, 1:] = AXIS, DELAYS, VALUES
    written = tmp_path / "ta.txt"
    np.savetxt(written, matrix)
    raw = written.read_bytes()
    _check(read_skultrafast(raw, path=_PATH, options=_OPTIONS), raw)
    np.savetxt(written, matrix.T)
    flipped = written.read_bytes()
    options = TimeResolvedOptions(units=UNITS, transpose=True)
    _check(read_skultrafast(flipped, path=_PATH, options=options), flipped)


@given(
    axis=st.lists(st.floats(-1e9, 1e9), min_size=2, max_size=5, unique=True),
    delays=st.lists(st.floats(-1e9, 1e9), min_size=1, max_size=4, unique=True),
    data=st.data(),
    corner=st.sampled_from(["", "0", "label"]),
    transpose=st.booleans(),
)
def test_text_round_trip_is_exact_for_any_matrix(
    *, axis: list[float], delays: list[float], data: st.DataObject, corner: str, transpose: bool
) -> None:
    values = np.array([[data.draw(st.floats(-1e300, 1e300)) for _ in axis] for _ in delays])
    truth = (np.array(sorted(axis)), np.array(delays), values)
    raw = matrix_text(*truth, Style(corner=corner, transpose=transpose))
    options = TimeResolvedOptions(units=UNITS, transpose=transpose)
    _check(read_kimopack_sia(raw, path=_PATH, options=options), raw, *truth)
    flat = matrix_text(*truth, Style(corner=corner or "0", separator=" ", transpose=transpose))
    _check(read_skultrafast(flat, path=_PATH, options=options), flat, *truth)


@pytest.mark.parametrize(
    ("raw", "text"),
    [
        (b"\t1\t2\n0\t1\t2\n1\t1\n", "line 3: 2 cells, but the first row has 3"),
        (b"\t1\t2\n0\t1\tx\n", "line 2: cell 'x' is not a number"),
        (b"\t1\t2\n0\t1\tnan\n", "is not a number"),
        (b"\t1\t2\n", "0 delays and 2 axis points"),
        (b"\t1\n0\t5\n", "1 delays and 1 axis points"),
        (b"", "no numeric rows"),
        (b"# only a comment\n", "no numeric rows"),
        (b"\t1\t2\n0\t\xff\t2\n", "line 2: the file is not UTF-8 text"),
    ],
)
def test_sia_refuses_what_is_not_a_delay_matrix(raw: bytes, text: str) -> None:
    problem, _ = refusal(lambda: read_kimopack_sia(raw, path=_PATH, options=_OPTIONS))
    assert text in problem


def test_sia_refuses_a_path_that_is_not_portable() -> None:
    raw = matrix_text(AXIS, DELAYS, VALUES)
    problem, _ = refusal(lambda: read_kimopack_sia(raw, path="/etc/ta.SIA", options=_OPTIONS))
    assert "not a portable project-relative path" in problem


@pytest.mark.parametrize("bad", [" ps", "ps ", "p\ns", "p\x00s"])
def test_units_and_names_must_be_one_clean_line(bad: str) -> None:
    for field in ("axis_unit", "delay_unit", "value_unit", "delay_name"):
        fields = {"axis_unit": "nm", "delay_unit": "ps", "value_unit": "mOD", field: bad}
        with pytest.raises(ValueError, match="one printable line"):
            MatrixUnits(**fields)


def test_options_refuse_empty_units_and_caps_beyond_the_ceiling() -> None:
    with pytest.raises(ValueError, match="at least 1 character"):
        MatrixUnits(axis_unit="", delay_unit="ps", value_unit="mOD")
    with pytest.raises(ValueError, match="less than or equal"):
        MatrixLimits(max_signals=2**17)
    with pytest.raises(ValueError, match="Extra inputs"):
        TimeResolvedOptions.model_validate({"units": UNITS.model_dump(), "delimiter": ","})


def test_sia_byte_cap_is_checked_first_and_named() -> None:
    raw = matrix_text(AXIS, DELAYS, VALUES)
    options = TimeResolvedOptions(units=UNITS, limits=MatrixLimits(max_bytes=len(raw) - 1))
    problem, step = refusal(lambda: read_kimopack_sia(raw, path="/not/portable", options=options))
    assert f"the file has {len(raw)} bytes, over max_bytes={len(raw) - 1}" in problem
    assert "at most 268435456" in step
    exact = TimeResolvedOptions(units=UNITS, limits=MatrixLimits(max_bytes=len(raw)))
    assert len(read_kimopack_sia(raw, path=_PATH, options=exact).signals) == DELAYS.size


@pytest.mark.parametrize(
    ("limits", "transpose", "option", "actual"),
    [
        (MatrixLimits(max_signals=DELAYS.size), False, "max_signals", DELAYS.size + 1),
        (MatrixLimits(max_rows=DELAYS.size), False, "max_rows", DELAYS.size + 1),
        (MatrixLimits(max_signals=DELAYS.size), True, "max_signals", DELAYS.size + 1),
    ],
)
def test_sia_signal_and_row_caps_count_before_converting(
    *, limits: MatrixLimits, transpose: bool, option: str, actual: int
) -> None:
    raw = matrix_text(AXIS, DELAYS, VALUES, Style(transpose=transpose))
    options = TimeResolvedOptions(units=UNITS, limits=limits, transpose=transpose)
    with pytest.raises(TableTooLargeError) as caught:
        read_kimopack_sia(raw, path=_PATH, options=options)
    assert f"option `{option}`" in caught.value.problem
    assert f"{actual}" in caught.value.problem
    allowed = DELAYS.size + 1
    ok = TimeResolvedOptions(
        units=UNITS, transpose=transpose, limits=MatrixLimits(max_signals=allowed, max_rows=allowed)
    )
    assert len(read_kimopack_sia(raw, path=_PATH, options=ok).signals) == DELAYS.size


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (b"Delay\t1\t2\n0\t5\t6\n", b"0\t1\t2\n0\t5\t6\n"),
        (b"# c\n\n\t1\t2\n0\t5\t6\n", b"# c\n\n0\t1\t2\n0\t5\t6\n"),
        (b"\xef\xbb\xbf# c\nA\t1\t2\n", b"\xef\xbb\xbf# c\n0\t1\t2\n"),
        (b"title\nA\t1\t2\nB\t1\t2\n", b"title\n0\t1\t2\nB\t1\t2\n"),
        (b"A\t1\r\nB\r", b"0\t1\r\nB\r"),
        (b"single", b"single"),
        (b"# only\n", b"# only\n"),
        (b"", b""),
    ],
)
def test_blank_corner_changes_the_first_cell_of_the_first_numeric_line_only(
    raw: bytes, expected: bytes
) -> None:
    header = 1 if raw.startswith(b"title") else 0
    table = TableFormat(delimiter="\t", header_rows=header)
    assert blank_corner(raw, table) == expected


def test_blank_corner_with_blank_delimiter_replaces_the_first_token() -> None:
    table = TableFormat(delimiter="whitespace")
    assert blank_corner(b"  t/wl  1 2\n0 5 6\n", table) == b"0  1 2\n0 5 6\n"


@pytest.mark.parametrize("raw", [b"\x89HDF\r\n\x1a\n" + bytes(64), b"\x89HDF\r\n\x1a\n\xff\x00"])
def test_the_hdf5_project_file_of_kimopack_is_not_text_and_refused_as_such(raw: bytes) -> None:
    problem, step = refusal(lambda: read_kimopack_sia(raw, path=_PATH, options=_OPTIONS))
    assert problem == "line 1: the file is not UTF-8 text"
    assert "UTF-8" in step
