"""Fuzz the columns, long and two detector readers: a result or a documented error.

The documented errors are `ReadError`, `TableTooLargeError` (an input beyond a cap) and, for
long tables, `NonRectangularGridError`.

The inputs are arbitrary bytes, and text tables built from a pool of cells that are numbers,
near-numbers (``nan``, ``1e999``, an empty cell, a lone sign, Arabic-Indic digits) and
delimiters, so ragged rows, bad cells and non-rectangular grids are reached quickly. The
Hypothesis generators carry the ``fuzz`` marker (`poe fuzz`); the fixed inputs at the end keep
running in the main gate.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.fuzz_inputs import edited, isolated, seed_files, seed_id, seeds
from tests.read_fixtures import columns_options

from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import (
    MAX_TABLE_BYTES,
    ColumnsOptions,
    TableFormat,
    TableTooLargeError,
    read_columns,
)
from spectrafit.reading.detector_map import DetectorTableOptions, read_detector_map
from spectrafit.reading.detector_spectrum import (
    DataBlockOptions,
    DetectorSpectrumOptions,
    PixelCountsOptions,
    read_detector_spectrum,
)
from spectrafit.reading.long import LongOptions, NonRectangularGridError, read_long

pytestmark = []
fuzz = pytest.mark.fuzz

_FUZZ: Final = settings(deadline=None)
_PATH: Final = "data/fuzz.txt"

_COLUMN_OPTIONS: Final[tuple[ColumnsOptions, ...]] = (
    columns_options(),
    columns_options(delimiter=",", header_rows=1),
    columns_options(delimiter=";", decimal=",", value_indices=(1,), sigma_indices=(2,)),
    columns_options(value_indices=(1, 3)),
    columns_options(orientation="rows"),
    columns_options(
        orientation="rows",
        delimiter="\t",
        label_index=0,
        label_name="delay",
        label_unit="ps",
    ),
    columns_options(label_index=1, label_name="temperature", label_unit="K", comment_prefix="%"),
)
_LONG_OPTIONS: Final[tuple[LongOptions, ...]] = tuple(
    LongOptions(
        table=TableFormat(delimiter=delimiter, decimal=decimal),
        x_index=0,
        y_index=1,
        z_index=2,
        x_name="x",
        y_name="y",
        x_unit="eV",
        y_unit="eV",
        z_unit="counts",
    )
    for delimiter, decimal in (("whitespace", "."), (",", "."), (";", ","), ("\t", "."))
)

_DETECTOR_OPTIONS: Final[tuple[DetectorTableOptions, ...]] = (
    DetectorTableOptions(
        incident_column="Energy",
        incident_unit="keV",
        step_column="Step",
        calibration=(7000.0, 1.0),
        noise="counts",
    ),
    DetectorTableOptions(
        incident_column="Step",
        step_column="Energy",
        flux_column="I0",
        calibration=(7000.0, -1.0, 0.001),
        incomplete="average",
        table=TableFormat(delimiter=",", header_rows=1),
    ),
)

_SPECTRUM_OPTIONS: Final[tuple[DetectorSpectrumOptions, ...]] = (
    PixelCountsOptions(),
    PixelCountsOptions(table=TableFormat(delimiter=","), noise="counts"),
    DataBlockOptions(axis_index=0, value_index=-1, noise="counts"),
    DataBlockOptions(table=TableFormat(delimiter=";", decimal=",", header_rows=1)),
)

_CELLS: Final = st.one_of(
    st.floats(allow_nan=False, allow_infinity=False).map(repr),
    st.sampled_from(
        ["", "-", "+", ".", "nan", "inf", "1e999", "-1e999", "1_0", "0x1", "١", "1,5", "1.5"]
    ),
    st.integers(-5, 5).map(str),
)
_SEPARATORS: Final = st.sampled_from([" ", "  ", ",", ";", "\t"])
_LINES: Final = st.lists(
    st.one_of(
        st.lists(_CELLS, min_size=0, max_size=5).flatmap(
            lambda cells: _SEPARATORS.map(lambda separator: separator.join(cells))
        ),
        st.sampled_from(["# comment", "% comment", "", "   "]),
    ),
    max_size=40,
)
_TABLES: Final = _LINES.map(lambda lines: "\n".join(lines).encode())


def _refusal(read: Callable[[], object]) -> str:
    """Run a reader and give the text of its `ReadError`.

    Returns:
        str: The error message, or an empty string if the reader returned.
    """
    try:
        read()
    except (ReadError, TableTooLargeError, NonRectangularGridError) as error:
        return str(error)
    return ""


@isolated
def _check_columns(data: bytes) -> None:
    for options in _COLUMN_OPTIONS:
        assert _PATH not in _refusal(
            lambda options=options: read_columns(data, path=_PATH, options=options)
        )


@isolated
def _check_long(data: bytes) -> None:
    for options in _LONG_OPTIONS:
        assert _PATH not in _refusal(
            lambda options=options: read_long(data, path=_PATH, options=options)
        )


@isolated
def _check_detector(data: bytes) -> None:
    for options in _DETECTOR_OPTIONS:
        for raw in (data, b"#Energy Step\n" + data, b"Energy,Step,I0\n" + data):
            assert _PATH not in _refusal(
                lambda options=options, raw=raw: read_detector_map(raw, path=_PATH, options=options)
            )


@isolated
def _check_spectrum(data: bytes) -> None:
    for options in _SPECTRUM_OPTIONS:
        for raw in (data, b"<DATA>\n" + data + b"\n</DATA>\n"):
            assert _PATH not in _refusal(
                lambda options=options, raw=raw: read_detector_spectrum(
                    raw, path=_PATH, options=options
                )
            )


_CHECKS: Final[dict[str, Callable[[bytes], None]]] = {
    "read_detector_map": _check_detector,
    "read_detector_spectrum": _check_spectrum,
    "read_columns": _check_columns,
    "read_long": _check_long,
}


@fuzz
@pytest.mark.parametrize("reader", sorted(_CHECKS))
@_FUZZ
@given(data=st.binary(max_size=2048))
def test_raw_bytes(reader: str, data: bytes) -> None:
    _CHECKS[reader](data)


@fuzz
@pytest.mark.parametrize("reader", sorted(_CHECKS))
@_FUZZ
@example(data=b"0.0\n0.0")
@example(data=b"1 1\n5 2\n2 3\n6 4\n")
@given(data=_TABLES)
def test_text_tables(reader: str, data: bytes) -> None:
    _CHECKS[reader](data)


_SEED_READERS: Final = {
    "columns": "read_columns",
    "detector_map": "read_detector_map",
    "detector_spectrum": "read_detector_spectrum",
    "long": "read_long",
}
"""Seed folder to the reader that reads such files."""
_SEEDS: Final = {reader: seeds(folder) for folder, reader in _SEED_READERS.items()}


@fuzz
@pytest.mark.parametrize("reader", sorted(_CHECKS))
@_FUZZ
@given(draw=st.data())
def test_mutated_seed(reader: str, draw: st.DataObject) -> None:
    _CHECKS[reader](draw.draw(edited(_SEEDS[reader])))


@fuzz
@pytest.mark.parametrize("path", seed_files(*_SEED_READERS), ids=seed_id)
def test_seed_replays_in_poe_fuzz(path: Path) -> None:
    _CHECKS[_SEED_READERS[path.parent.name]](path.read_bytes())


@fuzz
@pytest.mark.parametrize("reader", sorted(_CHECKS))
@_FUZZ
@given(text=st.text(max_size=200))
def test_unicode_text(reader: str, text: str) -> None:
    _CHECKS[reader](text.encode("utf-8", errors="surrogatepass"))


@pytest.mark.parametrize("reader", sorted(_CHECKS))
@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\xff\xfe1 2\n",
        b"\xef\xbb\xbf1 2\n3 4\n",
        b"1 2\n" * 3000,
        b"1,2,3\n1,2,3\n1,2,4\n",
        b"1e999 1\n2 2\n",
        b"\x00\x00\x00",
        b"0\n",
        b"1 2\n3 4\n",
        b"1 1 1\n" + b"1 1 1\n",
    ],
)
def test_fixed_inputs(reader: str, data: bytes) -> None:
    _CHECKS[reader](data)


@fuzz
@pytest.mark.parametrize("reader", sorted(_CHECKS))
def test_oversized_inputs(reader: str) -> None:
    many_rows = b"1.5 2.5 3.5\n" * 100_000
    one_line = b" ".join([b"1.5"] * 250_000) + b"\n"
    one_cell = b"1" + b"0" * 1_000_000 + b" 2 3\n"
    bad_cell = b"1 " + b"0" * 1_000_000 + b"x 3\n"
    for data in (many_rows, one_line, one_cell, bad_cell):
        _CHECKS[reader](data)


@fuzz
@pytest.mark.parametrize("reader", sorted(_CHECKS))
@_FUZZ
@given(cut=st.integers(0, 200))
def test_truncated_table(reader: str, cut: int) -> None:
    table = b"# header\n" + b"".join(b"%d.25,%d.5e+2,%d.125\n" % (i, i, i) for i in range(12))
    _CHECKS[reader](table[:cut])


@pytest.mark.parametrize("reader", sorted(_CHECKS))
def test_an_input_beyond_the_byte_cap_is_refused_as_too_large(reader: str) -> None:
    """An attacker-sized input is the documented `TableTooLargeError`, refused before parsing.

    The options of the fuzz set keep the default byte cap, so this pins the default in force.
    """
    data = b"1.5 2.5 3.5\n" * (MAX_TABLE_BYTES // 12 + 1)
    assert len(data) > MAX_TABLE_BYTES
    _CHECKS[reader](data)
    reads: dict[str, Callable[[], object]] = {
        "read_columns": lambda: read_columns(data, path=_PATH, options=_COLUMN_OPTIONS[0]),
        "read_detector_map": lambda: read_detector_map(
            data, path=_PATH, options=_DETECTOR_OPTIONS[0]
        ),
        "read_detector_spectrum": lambda: read_detector_spectrum(
            data, path=_PATH, options=_SPECTRUM_OPTIONS[0]
        ),
        "read_long": lambda: read_long(data, path=_PATH, options=_LONG_OPTIONS[0]),
    }
    with pytest.raises(TableTooLargeError):
        reads[reader]()
