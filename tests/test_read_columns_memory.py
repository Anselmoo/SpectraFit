"""Peak memory of the columns reader and the bits it must keep.

`GOLDEN` pins the content hash of every signal read from a fixed set of tables; the hashes were
taken before the memory work, so a change of a parsed float, an axis or a condition shows up as
a different hash. `test_the_peak_memory_stays_within_the_pinned_factor` pins the peak of
traced Python and NumPy allocations per input byte for the shapes that cost most.
"""

import tracemalloc
from collections.abc import Callable
from typing import Final

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from tests.read_fixtures import columns_options, render

from spectrafit.project import content_hash
from spectrafit.reading.columns import _LINE_END, ColumnsOptions, _iter_lines, read_columns

_PATH: Final = "reference/table.txt"

_COLUMNS_TEXT: Final = (
    b"\xef\xbb\xbf# reference table\r\n"
    b"energy  counts  sigma\n"
    b"\n"
    b"7100.0  0.0  0.5\n"
    b"7100.5\t-0  1e-300\n"
    b"# a comment between rows\n"
    b"7101.25  4.9e-324  2.5E+2\n"
    b"+7102  .5  5.\n"
    b"7103.125  123456789.123456789  0.1\n"
)
_COMMA_TEXT: Final = b"1,5;2,25;0,5\n2,5;3,75;0,5\r\n3,75;-0,0;0,25\n4;1e3;1\n"
_ROWS_TEXT: Final = (
    b"0,1.5,2.5,3.5,4.5\n"
    b"10,0.1,0.2,0.30000000000000004,-0\n"
    b"20,1,2,3,4\t\n"
    b"30,1e-320,.25,+7,9007199254740993\n"
)
_CR_TEXT: Final = b"1 2 3\r4 5 6\r7 8.5 9\r10 11 12.25\r"

CASES: Final[tuple[tuple[bytes, ColumnsOptions], ...]] = (
    (
        _COLUMNS_TEXT,
        columns_options(header_rows=1, value_indices=(1,), sigma_indices=(2,)),
    ),
    (_COMMA_TEXT, columns_options(delimiter=";", decimal=",")),
    (
        _ROWS_TEXT,
        columns_options(
            orientation="rows",
            delimiter=",",
            axis_index=0,
            label_index=0,
            label_name="delay",
            label_unit="ps",
        ),
    ),
    (_CR_TEXT, columns_options()),
    *(
        (
            _COMMA_TEXT,
            columns_options(
                delimiter=";", decimal=",", label_index=row, label_name="delay", label_unit="ps"
            ),
        )
        for row in (0, 1, 3)
    ),
    *(
        (
            _ROWS_TEXT,
            columns_options(
                orientation="rows",
                delimiter=",",
                axis_index=0,
                label_index=column,
                label_name="delay",
                label_unit="ps",
            ),
        )
        for column in (2, 4)
    ),
)
"""The reference tables and options: both orientations, a plain and a cell-by-cell row, ``-0``,
a decimal comma, a byte order mark, a header, comments, a sigma, CRLF and CR-only line ends, and
a label in the first, a middle and the last row (columns) or column (rows) of the table."""

GOLDEN: Final[tuple[tuple[str, ...], ...]] = (
    ("sha256:42481a4eb8683d59d1dd4745c624a818516a72a82210ccf64058e7bde050a698",),
    (
        "sha256:9a2d6394d5c763f9d8fa9072f272d63cdd25036a7efe9411a5939c542c307876",
        "sha256:93e667e7026a71e434d5c1657414879d02fa48928ff4aa592f5c5077cfe3570b",
    ),
    (
        "sha256:b9e1b3c66c0be8f340d1f6789b5a54beff7a847e5f6c66d9c4841d427605ad7e",
        "sha256:c1a907d0bd27f35c84e37b66aba6e9f8f9904cc756ab5b2f6f3393bec0f884b2",
        "sha256:5862d813bcbee1a69fc7f703a11ec80c305ee140d56d7035c73ca89171ed76c8",
    ),
    (
        "sha256:e379b9207786c8eadf42ff479c242ae0897109b27aa6ce86a04031103bacec4a",
        "sha256:2dcd6613405f95a5a0f53542e0debd8ee9468e43a049ac76194f52de07c42ff6",
    ),
    (
        "sha256:62abdb8c47883ea9dea13be670bef025e00d4b6047dbfcbf7e6af45851379ad4",
        "sha256:20a1e75a816b743b918a1cade085d8df8135b0a62ff6076db128210a246296ac",
    ),
    (
        "sha256:b0f55a5d8ea1d05346c04d245e36c69cabc295c7574a6e60ea5858c8cec1fd7a",
        "sha256:00a573fea8349c1e5a4dbc19d50ad18a7dab12d8678c47ef7d9a646bca394951",
    ),
    (
        "sha256:584b0a5fb8c22955a48be26e275ff5e80c3c61c06671298cecc9850b25de0c67",
        "sha256:c1df429b244684ff4fd1e63e50ab558d55f68c29f7a10ccaf5d25fbe05442fd4",
    ),
    (
        "sha256:88690bf301de8b80c7488d2aa619dd83e61587803838029602a7f22ff8b90853",
        "sha256:116877f89704e22b2a2a728c6dffcce132f7269973fdf0830cb08be8ec2c3c19",
        "sha256:3d15becf16e4dc8fdb31285c8503cf332403cef1366bf884563755a672098c1f",
    ),
    (
        "sha256:c39047dd0b8e0708a24bb6f70f44838450f8eb5c9819a449821ad2fc975d7706",
        "sha256:19ce453b02123cbb2fc556449bb0f2aa8c75f806c0b0d08207acbf1dfb6c9bb1",
        "sha256:65863f5fa24037e96b75b161ee29aac954987a41e6c2181ba70b63932930f300",
    ),
)
"""The content hashes of the signals of each case of `CASES`, in order."""


def _hashes(raw: bytes, options: ColumnsOptions) -> tuple[str, ...]:
    """Read a table and give the content hash of each of its signals.

    Args:
        raw (bytes): The file's bytes.
        options (ColumnsOptions): The reader options.

    Returns:
        tuple[str, ...]: One content hash per signal, in order.
    """
    read = read_columns(raw, path=_PATH, options=options)
    return tuple(content_hash(signal) for signal in read.signals)


def test_the_reference_tables_keep_their_content_hashes() -> None:
    """Every signal of the reference tables has the content hash it had before lazy reading."""
    assert tuple(_hashes(raw, options) for raw, options in CASES) == GOLDEN


type _Shape = Callable[[], tuple[bytes, ColumnsOptions]]
"""Builds the bytes of a table and the options that read it."""


def _rows_of_one_character_cells() -> tuple[bytes, ColumnsOptions]:
    """Make two rows of 2**18 cells ``0`` (1 MiB), the dearest shape per byte of cells.

    Returns:
        tuple[bytes, ColumnsOptions]: The text and ``orientation="rows"`` options.
    """
    line = b",".join([b"0"] * 2**18)
    return line + b"\n" + line + b"\n", columns_options(orientation="rows", delimiter=",")


def _many_short_lines() -> tuple[bytes, ColumnsOptions]:
    """Make 2**15 lines ``0 0`` (128 KiB), which cost a Python string each before lazy reading.

    Returns:
        tuple[bytes, ColumnsOptions]: The text and ``orientation="columns"`` options.
    """
    return b"0 0\n" * 2**15, columns_options()


def _many_comment_lines() -> tuple[bytes, ColumnsOptions]:
    """Make 2**17 comment lines ``##`` and two numeric rows (384 KiB); no cell is read.

    Returns:
        tuple[bytes, ColumnsOptions]: The text and ``orientation="columns"`` options.
    """
    return b"##\n" * 2**17 + b"1 2\n3 4\n", columns_options()


def _a_spectrum_with_sigma() -> tuple[bytes, ColumnsOptions]:
    """Make a table of 2**13 points with an axis, a value and a sigma column (about 0.35 MiB).

    Returns:
        tuple[bytes, ColumnsOptions]: The text and ``orientation="columns"`` options.
    """
    rng = np.random.default_rng(66)
    points = 2**13
    axis = np.linspace(7100.0, 7200.0, points).tolist()
    values = rng.random(points).tolist()
    sigma = (rng.random(points) + 1.0).tolist()
    rows = zip(axis, values, sigma, strict=True)
    return render(rows), columns_options(value_indices=(1,), sigma_indices=(2,))


def _labelled_rows() -> tuple[bytes, ColumnsOptions]:
    """Make the rows of `_rows_of_one_character_cells` with the first cell of each as a label.

    Returns:
        tuple[bytes, ColumnsOptions]: The text and ``orientation="rows"`` options with a label.
    """
    raw, _ = _rows_of_one_character_cells()
    options = columns_options(
        orientation="rows",
        delimiter=",",
        label_index=0,
        label_name="delay",
        label_unit="ps",
    )
    return raw, options


def _many_columns() -> tuple[bytes, ColumnsOptions]:
    """Make 512 rows of 256 cells ``0`` (256 KiB): 255 signals, each with its own axis.

    Returns:
        tuple[bytes, ColumnsOptions]: The text and ``orientation="columns"`` options.
    """
    return (b" ".join([b"0"] * 256) + b"\n") * 512, columns_options()


_SHAPES: Final[dict[str, _Shape]] = {
    "rows of 1-character cells": _rows_of_one_character_cells,
    "many short lines": _many_short_lines,
    "many comment lines": _many_comment_lines,
    "a spectrum with sigma": _a_spectrum_with_sigma,
    "labelled rows": _labelled_rows,
    "many columns": _many_columns,
}
"""The shapes whose peak memory is pinned."""

PINNED: Final[dict[str, float]] = {
    "rows of 1-character cells": 10.25,
    "many short lines": 10.1,
    "many comment lines": 1.01,
    "a spectrum with sigma": 1.44,
    "labelled rows": 10.25,
    "many columns": 13.55,
}
"""Peak bytes of traced allocations per input byte of `read_columns`, as measured.

The floor of a read is the table (8 bytes a cell) plus the signals it returns (8 bytes a cell and an
axis per signal), which is what ``many columns`` still costs.
"""

MARGIN: Final = 1.3
"""A shape may exceed its pinned factor by this much before the test fails."""


def peak_factor(raw: bytes, options: ColumnsOptions) -> float:
    """Measure the peak of traced Python and NumPy allocations per input byte of a read.

    An untraced read comes first so that lazy imports and compiled patterns are not counted.
    The bytes exist before tracing starts, so they are not counted either.

    Args:
        raw (bytes): The file's bytes.
        options (ColumnsOptions): The reader options.

    Returns:
        float: The peak in bytes divided by ``len(raw)``.
    """
    read_columns(raw, path=_PATH, options=options)
    tracemalloc.start()
    try:
        read_columns(raw, path=_PATH, options=options)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / len(raw)


@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_the_peak_memory_stays_within_the_pinned_factor(shape: str) -> None:
    """A read costs at most the pinned bytes of memory per input byte."""
    raw, options = _SHAPES[shape]()
    assert peak_factor(raw, options) <= PINNED[shape] * MARGIN


_LINE_TEXT: Final = st.text(alphabet="a1 \r\n\x0b\x0c\x1c\x85\u2028\u2029", max_size=40)


@given(text=_LINE_TEXT)
def test_lines_are_cut_at_the_same_places_as_by_the_regular_expression(text: str) -> None:
    """Lazy lines equal the list `_LINE_END.split` gave: only LF, CRLF and CR end a line."""
    assert list(_iter_lines(text)) == _LINE_END.split(text)
