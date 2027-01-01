"""Reduced detector spectra in two text layouts, on synthetic files.

No file of an instrument is included: every file here is written by the test with invented
numbers.
"""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from tests.read_fixtures import refusal

from spectrafit.project.conditions import Condition
from spectrafit.project.metadata import COUNTS_DECLARATION
from spectrafit.reading import ReadError, TableFormat, TableTooLargeError, file_hash
from spectrafit.reading.columns import ColumnsRead
from spectrafit.reading.detector_spectrum import (
    INCIDENT_ENERGY,
    DataBlockOptions,
    DetectorSpectrumOptions,
    PixelCountsOptions,
    read_detector_spectrum,
)

ENERGY = Condition(name=INCIDENT_ENERGY, value=123.5, sigma=0.05, unit="eV")
ROWS = "1,90.5,0.1,0.2,7,0\n2,90.0,0.1,0.2,25,0\n3,89.5,0.1,0.2,9,0\n"


def block(rows: str = ROWS, *, end: str = "</DATA>\n</PSF>\n", newline: str = "\n") -> bytes:
    """Write a tagged text with one data block that opens on line 6.

    Returns:
        bytes: The file.
    """
    head = "<PSF>\n<HEADER>\nanything, 1, 2\n</HEADER>\n<DATA_DIM>3,6</DATA_DIM>\n<DATA>\n"
    return (head + rows + end).replace("\n", newline).encode()


def read(raw: bytes, options: DetectorSpectrumOptions, path: str = "raw/a.txt") -> ColumnsRead:
    """Read at the test path.

    Returns:
        ColumnsRead: The one signal.
    """
    return read_detector_spectrum(raw, path=path, options=options)


def test_two_columns_are_pixel_and_counts() -> None:
    """The axis stays in pixels; conditions, hash and the noise declaration go into the signal."""
    raw = b"# made up\n0 4\n1 0\n2 9\n"
    options = PixelCountsOptions(noise="counts", conditions=(ENERGY,))
    (signal,) = read(raw, options).signals
    assert (signal.axis_unit, signal.value_unit) == ("pixel", "counts")
    assert signal.axis.tolist() == [0.0, 1.0, 2.0]
    assert signal.values.tolist() == [4.0, 0.0, 9.0]
    assert signal.sigma is not None
    assert signal.sigma.tolist() == [2.0, 1.0, 3.0]
    assert signal.conditions == (ENERGY,)
    assert signal.metadata.items == (COUNTS_DECLARATION,)
    assert signal.source.sha256 == file_hash(raw)


def test_without_a_declaration_there_is_no_sigma() -> None:
    """Nothing is guessed about the noise."""
    (signal,) = read(b"0 4.5\n1 -1\n", PixelCountsOptions()).signals
    assert signal.sigma is None
    assert signal.metadata.items == ()


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("end", ["</DATA>\n</PSF>\n", "</DATA>"])
def test_the_block_gives_energy_and_counts(newline: str, end: str) -> None:
    """Second and last but one column; the first data row is read and other blocks are ignored."""
    raw = block(end=end, newline=newline)
    (signal,) = read(raw, DataBlockOptions(noise="counts")).signals
    assert signal.axis.tolist() == [90.5, 90.0, 89.5]
    assert signal.values.tolist() == [7.0, 25.0, 9.0]
    assert signal.axis_unit == "eV"
    assert signal.source.sha256 == file_hash(raw)


def test_other_blocks_may_hold_any_bytes() -> None:
    """A header that is not UTF-8 does not matter, a block that is not does."""
    raw = block().replace(b"anything", b"20 \xb0C")
    assert read(raw, DataBlockOptions()).signals[0].values.size == 3
    broken = block().replace(b"25", b"2\xb0")
    assert "line 8" in refusal(lambda: read(broken, DataBlockOptions()))[0]


def test_a_block_in_white_space_with_a_heading() -> None:
    """Delimiter, heading and columns are options."""
    raw = block("pixel energy counts\n1 5.0 3\n2 6.0 4\n")
    table = TableFormat(delimiter="whitespace", header_rows=1)
    options = DataBlockOptions(table=table, axis_index=0, axis_unit="pixel", value_index=2)
    (signal,) = read(raw, options).signals
    assert (signal.axis.tolist(), signal.values.tolist()) == ([1.0, 2.0], [3.0, 4.0])
    assert "line 7" in refusal(lambda: read(raw, DataBlockOptions()))[0]


@pytest.mark.parametrize(
    ("raw", "words"),
    [
        (b"1,2\n", "0 lines <DATA>"),
        (block(ROWS + "<DATA>\n"), "2 lines <DATA>"),
        (block(end=""), "block <DATA> of line 6 is not closed"),
        (block(end="</PSF>\n"), "is not closed"),
        (b"</DATA>\n" + block(end=""), "is not closed"),
        (block(""), "no"),
        (block("1,2,3,4,x,6\n"), "line 7"),
        (block("1,2,3,4,5,6\n1,2,3\n"), "line 8"),
        (block("1,2,3,4,5,6\n"), "valid signal"),
        (block("1,2,3,4,5,6\n1,2,3,4,5,6\n"), "repeats or turns at point 2 (2.0)"),
        (block("1,2,3,4,5,6\n1,3,3,4,5,6\n1,2.5,3,4,5,6\n"), "turns at point 3 (2.5)"),
    ],
)
def test_a_damaged_block_is_refused(raw: bytes, words: str) -> None:
    """The message names the line of the file or the point."""
    with pytest.raises(ReadError) as caught:
        read(raw, DataBlockOptions())
    assert words in caught.value.problem


@pytest.mark.parametrize(("index", "accepted"), [(-6, True), (-7, False), (5, True), (6, False)])
def test_a_column_outside_the_block_is_refused(index: int, *, accepted: bool) -> None:
    """Six columns: -6 to 5."""
    options = DataBlockOptions(value_index=index)
    if accepted:
        assert read(block(), options).signals[0].values.size == 3
    else:
        assert "value_index" in refusal(lambda: read(block(), options))[0]


@pytest.mark.parametrize("index", [1, -5])
def test_one_column_cannot_be_axis_and_values(index: int) -> None:
    """Also when one of the two counts from the end."""
    problem, _ = refusal(lambda: read(block(), DataBlockOptions(value_index=index)))
    assert "same column" in problem


@pytest.mark.parametrize(("row", "width"), [("1\n2\n", 1), ("1 2 3\n2 3 4\n", 3)])
def test_a_table_of_another_width_is_no_pixel_spectrum(row: str, width: int) -> None:
    """Exactly two columns, so a scan table is not read as a spectrum by mistake."""
    problem, step = refusal(lambda: read(row.encode(), PixelCountsOptions()))
    assert f"{width} columns" in problem
    assert "read_columns" in step


@pytest.mark.parametrize("value", ["-1", "1.5"])
def test_values_declared_as_counts_must_be_counts(value: str) -> None:
    """A negative or fractional value is refused, never weighted."""
    raw = f"0 1\n1 {value}\n".encode()
    assert "not raw counts" in refusal(lambda: read(raw, PixelCountsOptions(noise="counts")))[0]


def test_the_byte_cap_comes_first() -> None:
    """A file over the cap is refused before it is searched; at the cap it is read."""
    raw = block()
    exact = TableFormat(delimiter=",", max_bytes=len(raw))
    assert read(raw, DataBlockOptions(table=exact)).signals[0].values.size == 3
    under = TableFormat(delimiter=",", max_bytes=len(raw) - 1)
    with pytest.raises(TableTooLargeError):
        read(raw, DataBlockOptions(table=under))


def test_the_path_must_be_portable_and_condition_names_unique() -> None:
    """Both are errors of the reader, with a next step."""
    assert "path" in refusal(lambda: read(b"0 1\n1 2\n", PixelCountsOptions(), "/etc/a"))[0]
    twice = PixelCountsOptions(conditions=(ENERGY, ENERGY))
    assert "valid signal" in refusal(lambda: read(b"0 1\n1 2\n", twice))[0]


@given(
    values=st.lists(
        st.floats(min_value=-1e12, max_value=1e12, allow_nan=False), min_size=2, max_size=20
    ),
    falling=st.booleans(),
)
def test_both_layouts_give_back_what_was_written(values: list[float], *, falling: bool) -> None:
    """Bit by bit, in file order, for a rising and a falling axis."""
    axis = np.arange(len(values), dtype=np.float64) * (-0.5 if falling else 0.5)
    pairs = list(zip(axis.tolist(), values, strict=True))
    table = "".join(f"{a!r} {v!r}\n" for a, v in pairs).encode()
    tagged = block("".join(f"0,{a!r},1,2,{v!r},3\n" for a, v in pairs))
    for raw, options in ((table, PixelCountsOptions()), (tagged, DataBlockOptions())):
        (signal,) = read(raw, options).signals
        assert signal.axis.tolist() == axis.tolist()
        assert signal.values.tolist() == values


def test_an_axis_over_the_whole_range_of_a_float_is_read_and_a_turn_still_refused() -> None:
    (signal,) = read(b"-1.7e308 1\n0 2\n1.7e308 3\n", PixelCountsOptions()).signals
    assert signal.axis.tolist() == [-1.7e308, 0.0, 1.7e308]
    for turn in (b"-1.7e308 1\n1.7e308 2\n-1.7e308 3\n", b"5 1\n5 2\n1.7e308 3\n-1.7e308 4\n"):
        assert "repeats or turns" in refusal(lambda raw=turn: read(raw, PixelCountsOptions()))[0]
