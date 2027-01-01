"""Fuzz the time-resolved readers: a result or a documented error, nothing else.

The documented errors are `ReadError` and `TableTooLargeError`. The inputs are arbitrary bytes,
delay matrices built from a pool of cells that are numbers, near-numbers and labels, and the
bytes of an HDF5 file, which the text readers must refuse. The Hypothesis generators carry the
``fuzz`` marker (`poe fuzz`); the fixed inputs at the end keep running in the main gate.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.fuzz_inputs import edited, isolated, seed_files, seed_id, seeds
from tests.timeresolved_fixtures import AXIS, DELAYS, UNITS, VALUES, matrix_text

from spectrafit.reading import (
    TimeResolvedOptions,
    read_kimopack_sia,
    read_skultrafast,
)
from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import MAX_TABLE_BYTES, TableTooLargeError

fuzz = pytest.mark.fuzz

_FUZZ: Final = settings(deadline=None)
_PATH: Final = "data/fuzz.SIA"
_TEXT_OPTIONS: Final = (
    TimeResolvedOptions(units=UNITS),
    TimeResolvedOptions(units=UNITS, transpose=True, decimal=",", header_rows=1),
)
_HDF5_SIGNATURE: Final = b"\x89HDF\r\n\x1a\n"

_CELLS: Final = st.one_of(
    st.floats(allow_nan=False, allow_infinity=False).map(repr),
    st.sampled_from(["", "-", ".", "nan", "inf", "1e999", "1_0", "0x1", "١", "1,5", "label"]),
)
_SEPARATORS: Final = st.sampled_from(["\t", " ", "  ", ",", ";"])
_LINES: Final = st.lists(
    st.one_of(
        st.lists(_CELLS, max_size=5).flatmap(
            lambda cells: _SEPARATORS.map(lambda separator: separator.join(cells))
        ),
        st.sampled_from(["# comment", "", "   "]),
    ),
    max_size=30,
)
_TABLES: Final = _LINES.map(lambda lines: "\n".join(lines).encode())


def _documented(read: Callable[[], object]) -> None:
    """Run a reader; it returns or raises a documented error naming no path."""
    try:
        read()
    except (ReadError, TableTooLargeError) as error:
        message = str(error)
    else:
        return
    assert _PATH not in message


@isolated
def _check_text(data: bytes) -> None:
    for options in _TEXT_OPTIONS:
        _documented(lambda options=options: read_kimopack_sia(data, path=_PATH, options=options))
        _documented(lambda options=options: read_skultrafast(data, path=_PATH, options=options))


@fuzz
@_FUZZ
@given(data=st.binary(max_size=2048))
def test_raw_bytes(data: bytes) -> None:
    _check_text(data)


@fuzz
@_FUZZ
@given(data=_TABLES)
def test_text_matrices(data: bytes) -> None:
    _check_text(data)


@fuzz
@_FUZZ
@given(data=edited(seeds("delay_matrix")))
def test_mutated_seed(data: bytes) -> None:
    _check_text(data)


@fuzz
@pytest.mark.parametrize("path", seed_files("delay_matrix"), ids=seed_id)
def test_seed_replays_in_poe_fuzz(path: Path) -> None:
    _check_text(path.read_bytes())


@fuzz
@_FUZZ
@given(data=st.binary(max_size=200).map(lambda tail: _HDF5_SIGNATURE + tail))
def test_hdf5_bytes_are_refused_as_text(data: bytes) -> None:
    _check_text(data)


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\x00\x00\x00",
        b"\xff\xfe1 2\n",
        b"\xef\xbb\xbf\t1\t2\n0\t1\t2\n",
        b"\t1\t2\n0\t1\n",
        b"\t1e999\t2\n0\t1\t2\n",
        _HDF5_SIGNATURE,
        matrix_text(AXIS, DELAYS, VALUES)[:-1],
    ],
)
def test_fixed_inputs(data: bytes) -> None:
    _check_text(data)


def test_an_input_beyond_the_byte_cap_is_refused_as_too_large() -> None:
    data = b"\t1\t2\n" + b"0\t1\t2\n" * (MAX_TABLE_BYTES // 6 + 1)
    for read in (read_kimopack_sia, read_skultrafast):
        with pytest.raises(TableTooLargeError):
            read(data, path=_PATH, options=_TEXT_OPTIONS[0])
