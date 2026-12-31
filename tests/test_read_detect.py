"""Format detection from the first 64 KiB, by content alone.

The synthetic files are written here, not by the readers. Decision table of the scoring; each
row is a parametrised case of `test_every_listed_format_is_detected`, `test_a_tie_is_refused...`
or `test_no_match_is_refused...`:

| file                                | readers that accept it              | result       |
|-------------------------------------|-------------------------------------|----------------------|
| numbers, 2 columns, any delimiter   | columns                             | columns              |
| numbers, comma/semicolon, 3+ cols   | columns                             | columns              |
| numbers, tab/blank, 3+ cols, 2 rows | columns, skultrafast (sia for tabs) | columns, also matrix |
| 3 columns, a full grid, any blanks  | columns, long, skultrafast          | long (a clear sign)  |
| constant second column              | columns, long                       | columns, also long   |
| the same past 64 KiB                | columns, long (the rest may differ) | columns, also long   |
| tab matrix, blank corner            | kimopack_sia                        | kimopack_sia         |
| tab matrix, text corner             | kimopack_sia, skultrafast           | refused              |
| blank matrix, text corner           | skultrafast                         | skultrafast          |
| any matrix, numeric corner          | columns, a matrix reader            | columns, also matrix |
| head cut: 3+ cols, distinct pairs   | columns, long (and matrix readers)  | columns, also long   |
| HDF5, pandas names                  | hdf5 (2), kimopack_hdf5 (3)         | kimopack_hdf5        |
| HDF5, NeXus names                   | hdf5 (3)                            | hdf5                 |
| HDF5, pandas and NeXus names        | hdf5 (3), kimopack_hdf5 (3)         | refused              |
| anything else                       | none                                | refused              |

"Accepts" is the reader's own condition, taken from the readers (see `spectrafit.reading.detect`),
and the detection properties check it against the real readers on generated files of every
format: a file is detected as its own format, or as ``columns`` naming its own format in ``also``,
or refused; and ``columns`` with an empty ``also`` is accepted by no other reader.

The doors: `sf.read`, ``sf read read`` and the MCP tool run the same step; the refusals of a tie
and of no match are asserted through each of them, and so is a given type. The warning of a table
that could be another format is shown by each door, and ``file_type="columns"`` silences it.
"""

import html
import inspect
import io
import json
import os
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, override

import h5py
import numpy as np
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from pydantic import JsonValue, TypeAdapter
from tests.agent_proposals import file_tool_proposal
from tests.timeresolved_fixtures import AXIS, DELAYS, VALUES, Style, hdf5_frame, matrix_text

import spectrafit as sf
from spectrafit import reading
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.errors import SpectraFitError
from spectrafit.mcp import build_server
from spectrafit.notebook import mime_bundle
from spectrafit.project.approval import ApprovalGate, DryRun
from spectrafit.project.hashing import content_hash, plan_hash, recorded_plan_hash
from spectrafit.project.operations import commit_step, consent_text, planned_documents
from spectrafit.project.session import (
    PROJECT_ENV,
    ProjectSession,
    init_project,
    open_project,
    resolve_step_paths,
)
from spectrafit.reading import read_step
from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import (
    ColumnsOptions,
    TableFormat,
    TableTooLargeError,
    read_columns,
)
from spectrafit.reading.detect import (
    HEAD_BYTES,
    READERS,
    DetectedFormat,
    FormatNotDetectedError,
    detect_format,
)
from spectrafit.reading.kimopack import read_kimopack_sia
from spectrafit.reading.long import LongOptions, NonRectangularGridError, read_long
from spectrafit.reading.read_step import Coordinate, FileType, Read
from spectrafit.reading.skultrafast import read_skultrafast
from spectrafit.reading.timeresolved import MatrixUnits, TimeResolvedOptions
from spectrafit.schema import canonical_json
from spectrafit.steps.paths import PathPolicy, ProjectPath

if TYPE_CHECKING:
    from _typeshed import WriteableBuffer

LISTED: Final = frozenset(
    {"columns", "long", "kimopack_sia", "kimopack_hdf5", "skultrafast", "hdf5"}
)
"""The shipped formats, written out here, not read from `READERS`."""

SUFFIXES: Final = ("", ".csv", ".dat", ".h5", ".SIA", ".txt", ".pdf")


def _delimited(delimiter: str) -> bytes:
    rows = [f"{0.5 * i}{delimiter}{2.0 * i + 1}{delimiter}{3.0**i}" for i in range(6)]
    return ("energy" + delimiter + "a" + delimiter + "b\n" + "\n".join(rows) + "\n").encode()


def _long(separator: str = " ") -> bytes:
    rows = [
        separator.join((str(x), str(y), str(x * 10 + y)))
        for x in (1.0, 2.0, 3.0)
        for y in (5.0, 6.0, 7.0, 8.0)
    ]
    return ("\n".join(rows) + "\n").encode()


def _skultrafast() -> bytes:
    return matrix_text(AXIS, DELAYS, VALUES, Style(corner="wl/nm", separator=" "))


def _sia(corner: str = "") -> bytes:
    return matrix_text(AXIS, DELAYS, VALUES, Style(corner=corner, separator="\t"))


def _savetxt() -> bytes:
    matrix = np.vstack([np.concatenate([[0.0], AXIS]), np.column_stack([DELAYS, VALUES])])
    out = io.StringIO()
    np.savetxt(out, matrix)
    return out.getvalue().encode()


def _nexus() -> bytes:
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        entry = file.create_group("entry")
        entry.attrs["NX_class"] = "NXentry"
        data = entry.create_group("data")
        data.attrs["NX_class"] = "NXdata"
        data.create_dataset("counts", data=np.arange(6.0))
    return buffer.getvalue()


def _plain_hdf5() -> bytes:
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.create_dataset("values", data=np.arange(6.0))
    return buffer.getvalue()


def _both_names() -> bytes:
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.attrs["NX_class"] = "NXroot"
        group = file.create_group("ds")
        group.attrs["pandas_type"] = "frame"
        for name in ("axis0", "axis1", "block0_items", "block0_values"):
            group.create_dataset(name, data=np.arange(6.0))
    return buffer.getvalue()


LISTED_FILES: Final[tuple[tuple[str, Callable[[], bytes], str, str | None], ...]] = (
    ("columns-comma", lambda: _delimited(","), "columns", ","),
    ("columns-semicolon", lambda: _delimited(";"), "columns", ";"),
    ("columns-tab", lambda: _delimited("\t"), "columns", "\t"),
    ("columns-blanks", lambda: _delimited(" "), "columns", "whitespace"),
    ("long", lambda: _long(","), "long", ","),
    ("kimopack-sia", _sia, "kimopack_sia", "\t"),
    ("skultrafast", _skultrafast, "skultrafast", "whitespace"),
    ("kimopack-hdf5", lambda: hdf5_frame(AXIS, DELAYS, VALUES), "kimopack_hdf5", None),
    ("nexus", _nexus, "hdf5", None),
    ("plain-hdf5", _plain_hdf5, "hdf5", None),
)


class _Counting(io.BytesIO):
    """A file object that counts every byte handed out by any read path and refuses a seek."""

    def __init__(self, raw: bytes) -> None:
        super().__init__(raw)
        self.handed_out = 0

    @override
    def read(self, size: int | None = -1) -> bytes:
        data = super().read(size)
        self.handed_out += len(data)
        return data

    @override
    def read1(self, size: int | None = -1) -> bytes:
        data = super().read1(-1 if size is None else size)
        self.handed_out += len(data)
        return data

    @override
    def readinto(self, buffer: "WriteableBuffer", /) -> int:
        count = super().readinto(buffer)
        self.handed_out += count
        return count

    @override
    def readline(self, size: int | None = -1) -> bytes:
        data = super().readline(size)
        self.handed_out += len(data)
        return data

    @override
    def seek(self, offset: int, whence: int = 0, /) -> int:
        message = "detection must not seek"
        raise AssertionError(message)


def _detect(raw: bytes) -> DetectedFormat:
    return detect_format(io.BytesIO(raw))


TEXT_CORNER_TABS: Final = matrix_text(AXIS, DELAYS, VALUES, Style(corner="wl/nm", separator="\t"))
"""A matrix of tabs with a text corner: both matrix readers fit it and no table reader does."""


def _refusal(raw: bytes) -> FormatNotDetectedError:
    with pytest.raises(FormatNotDetectedError) as caught:
        detect_format(io.BytesIO(raw))
    return caught.value


def test_the_registry_holds_every_listed_format_with_a_real_reader() -> None:
    """A build that registers fewer readers than the fixed list fails."""
    assert set(READERS) >= LISTED
    assert set(READERS) == LISTED
    assert len(set(READERS.values())) == len(READERS)
    for name in READERS:
        assert callable(getattr(reading, READERS[name])), name


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("case", LISTED_FILES, ids=[c[0] for c in LISTED_FILES])
def test_every_listed_format_is_detected(
    tmp_path: Path, case: tuple[str, Callable[[], bytes], str, str | None], suffix: str
) -> None:
    """Each synthetic file is detected as its format with no extension, and with a wrong one."""
    label, build, expected, delimiter = case
    path = tmp_path / f"file-{label}{suffix}"
    path.write_bytes(build())
    with path.open("rb") as handle:
        found = detect_format(handle)
    assert found.format == expected
    assert found.delimiter == delimiter


@pytest.mark.structural
def test_the_detector_takes_no_path() -> None:
    """The extension cannot play a part: the only input is the stream."""
    assert list(inspect.signature(detect_format).parameters) == ["file"]


def test_every_listed_format_is_covered_by_a_listed_file() -> None:
    assert {expected for _, _, expected, _ in LISTED_FILES} == LISTED


TIES: Final[tuple[tuple[str, Callable[[], bytes], set[str]], ...]] = (
    (
        "tab-matrix-text-corner",
        lambda: matrix_text(AXIS, DELAYS, VALUES, Style(corner="wl/nm", separator="\t")),
        {"kimopack_sia", "skultrafast"},
    ),
    ("hdf5-both-names", _both_names, {"hdf5", "kimopack_hdf5"}),
)

NONE: Final[tuple[tuple[str, bytes], ...]] = (
    ("empty", b""),
    ("one-column", b"1.0\n2.0\n3.0\n"),
    ("only-text", b"hello world\nsecond line\n"),
    ("ragged", b"1 2\n3 4 5\n"),
    ("text-after-numbers", b"1 2\n3 4\nx y\n"),
    ("pdf", b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<< >>\nendobj\n"),
    ("hdf4", b"\x0e\x03\x13\x01" + bytes(200)),
    ("nul-byte", b"1 2\n3\x004\n"),
    ("comments-past-the-head", b"# a comment line\n" * 5000 + b"1 2\n3 4\n"),
    ("not-utf8", b"1 2\n\xff\xfe 4\n"),
    ("nan-cells", b"2 3\n1 nan\n"),
    ("overflow-cell", b"2 3\n1 1e999\n"),
)


@pytest.mark.parametrize(("label", "build", "tied"), TIES)
def test_a_tie_is_refused_naming_the_tied_formats(
    label: str, build: Callable[[], bytes], tied: set[str]
) -> None:
    """Equal best scores give a typed refusal whose candidates are exactly the tied formats."""
    error = _refusal(build())
    assert set(error.candidates) == tied, label
    for name in tied:
        assert name in str(error)
    assert isinstance(error, SpectraFitError)


@pytest.mark.parametrize(("label", "raw"), NONE)
def test_no_match_is_refused_naming_every_format(label: str, raw: bytes) -> None:
    """A file that fits no format is refused; the message lists the formats that exist."""
    error = _refusal(raw)
    assert error.candidates == (), label
    for name in LISTED:
        assert name in str(error)


def test_the_refusal_survives_pickling() -> None:
    error = _refusal(TEXT_CORNER_TABS)
    again = pickle.loads(pickle.dumps(error))  # noqa: S301  # our own error
    assert again.candidates == error.candidates
    assert str(again) == str(error)


def _columns_of_size(size: int) -> bytes:
    rows = (size - 2) // 8
    tail = size - 8 * rows
    return b"1.0 2.0\n" * rows + b"#" + b"x" * (tail - 2) + b"\n"


@pytest.mark.parametrize(
    ("size", "read"),
    [
        (0 + 26, 26),
        (HEAD_BYTES - 1, HEAD_BYTES - 1),
        (HEAD_BYTES, HEAD_BYTES),
        (HEAD_BYTES + 1, HEAD_BYTES),
        (1024 * 1024, HEAD_BYTES),
    ],
)
def test_at_most_64_kib_are_read_through_every_read_path(size: int, read: int) -> None:
    """The bytes handed out by the wrapped file are min(size, 65536), and the answer is right."""
    raw = _columns_of_size(size)
    assert len(raw) == size
    spy = _Counting(raw)
    found = detect_format(spy)
    assert spy.handed_out == read
    assert found.examined == read
    assert found.format == "columns"
    assert HEAD_BYTES == 65536


@pytest.mark.parametrize("case", LISTED_FILES, ids=[c[0] for c in LISTED_FILES])
def test_the_synthetic_fixtures_read_their_whole_file_under_the_cap(
    case: tuple[str, Callable[[], bytes], str, str | None],
) -> None:
    """Recorded run: every file of `LISTED_FILES` is read whole, one read call, below the cap."""
    label, build, _, _ = case
    raw = build()
    spy = _Counting(raw)
    detect_format(spy)
    assert spy.handed_out == len(raw) < HEAD_BYTES, label


def test_a_head_cut_inside_a_line_still_detects_the_file() -> None:
    """The partial last line of the head is dropped, not read as a short row."""
    axis = np.linspace(400.0, 500.0, 30)
    delays = np.linspace(-1.0, 100.0, 600)
    raw = matrix_text(axis, delays, np.ones((600, 30)), Style(corner="", separator="\t"))
    assert len(raw) > HEAD_BYTES
    assert raw[HEAD_BYTES - 1 : HEAD_BYTES] not in (b"\n", b"\r")
    assert _detect(raw).format == "kimopack_sia"


@given(tail=st.binary(max_size=2000))
@settings(max_examples=30)
def test_bytes_past_the_head_change_nothing(tail: bytes) -> None:
    """Appending anything after the first 64 KiB gives the same answer."""
    raw = _columns_of_size(HEAD_BYTES + 5)
    assert _detect(raw + tail) == _detect(raw)


@given(
    delimiter=st.sampled_from([",", ";", "\t", " "]),
    xs=st.lists(
        st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=8,
        unique=True,
    ),
    extra=st.integers(0, 1),
)
def test_generated_number_tables_are_columns_with_their_delimiter(
    delimiter: str, xs: list[float], extra: int
) -> None:
    """Round trip: a table of distinct x is columns, wherever no matrix reader or map fits it.

    Two columns always; three only with commas or semicolons, which no matrix reader accepts.
    """
    width = 2 + (extra if delimiter in ",;" else 0)
    assume(len({x + 0.5 for x in xs}) == len(xs))
    rows = [delimiter.join([repr(x), *(repr(x + 0.5 + k) for k in range(width - 1))]) for x in xs]
    found = _detect(("\n".join(rows) + "\n").encode())
    assert found.format == "columns"
    assert found.also == ()
    assert found.delimiter == ("whitespace" if delimiter == " " else delimiter)


@given(raw=st.binary(max_size=3000))
def test_any_bytes_give_a_format_or_a_typed_refusal(raw: bytes) -> None:
    """Nothing but a `DetectedFormat` or a `FormatNotDetectedError` ever comes out."""
    try:
        found = _detect(raw)
    except FormatNotDetectedError:
        return
    assert found.format in LISTED


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (b"\xef\xbb\xbf1 2\n3 4\n", "columns"),
        (b"# note\n\n1 2\r\n3 4\r\n", "columns"),
        (b"1 2\r5 6\r", "columns"),
        (b"x\ty\n1\t2\n3\t4\n", "columns"),
        (b"# a\x00b\n1 2\n3 4\n", "columns"),
        (b"\x00,y\n1,2\n3,4\n", "columns"),
    ],
)
def test_bom_comments_blank_lines_and_line_ends(raw: bytes, expected: str) -> None:
    assert _detect(raw).format == expected


def _grid(
    xs: list[float], ys: list[float], *, swap: bool = False, drop: int = 0, separator: str = ","
) -> bytes:
    pairs = [(x, y) for x in xs for y in ys]
    if swap:
        pairs = [(y, x) for x in xs for y in ys]
    pairs = pairs[: len(pairs) - drop]
    return ("\n".join(f"{a}{separator}{b}{separator}{a + b}" for a, b in pairs) + "\n").encode()


def _commas(raw: bytes) -> bytes:
    return raw.replace(b" ", b",")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (_grid([1.0, 2.0, 3.0], [5.0, 6.0]), "long"),
        (_grid([1.0, 2.0, 3.0], [5.0, 6.0, 7.0], drop=1), "columns"),
        (_grid([1.0, 2.0], [5.0, 6.0], swap=True), "long"),
        (_grid([1.0], [5.0, 6.0, 7.0]), "columns"),
        (_grid([1.0, 2.0, 3.0], [5.0]), ("columns", {"long"})),
        (_commas(b"1 5 6\n1 6 7\n2 6 8\n2 5 9\n"), "long"),
        (_commas(b"1 5 15\n2 6 26\n2 5 25\n1 6 16\n"), "long"),
        (_commas(b"1 5 15\n2 6 26\n2 5 25\n1 5 16\n"), "columns"),
        (_commas(b"1 5 15\n2 6 26\n2 5 25\n"), "columns"),
        (_commas(b"1 5 6\n1 6 7\n2 5 8\n3 5 9\n"), "columns"),
        (_commas(b"1 5 6\n1 6 7\n1 7 8\n2 5 9\n2 6 1\n2 7 2\n1 5 3\n"), "columns"),
        (_commas(b"1 5 6\n1 6 7\n2 5 8\n2 6 9\n2 7 1\n"), "columns"),
        (_commas(b"1 5 6\n1 5 7\n2 5 8\n2 5 9\n"), "columns"),
    ],
)
def test_the_long_table_rule_at_its_edges(raw: bytes, expected: str | tuple[str, set[str]]) -> None:
    """A complete grid of two or more x and y is a map; a gap, a repeat or one y is not.

    One y value (a constant second column) is a table and a map at once: columns, also long.
    """
    if isinstance(expected, str):
        assert _outcome(raw) == expected
    else:
        assert _outcome(raw) == (expected[0], frozenset(expected[1]))


@pytest.mark.parametrize("separator", [" ", "\t", ",", ";"])
def test_a_complete_grid_is_a_map_in_blanks_and_tabs_too(separator: str) -> None:
    """A clear sign wins over `columns`, and over the matrix readers that accept the lines too."""
    raw = _grid([1.0, 2.0, 3.0], [5.0, 6.0], separator=separator)
    found = _detect(raw)
    assert (found.format, found.also) == ("long", ())


_USER_BLOCK_BODY = b"\x89HDF\r\n\x1a\n"


@pytest.mark.parametrize(
    ("offset", "found"),
    [
        *((offset, True) for offset in (0, 512, 1024, 2048, 32768)),
        *((offset, False) for offset in (1, 256, 511, 513, 768, 1536, HEAD_BYTES)),
    ],
)
def test_the_hdf5_signature_counts_only_at_a_user_block_offset(*, offset: int, found: bool) -> None:
    """HDF5 allows its signature at 0 and at 512 doubled any number of times, nowhere else."""
    raw = b"\xfe" * offset + _USER_BLOCK_BODY
    if found:
        assert _detect(raw).format == "hdf5"
    else:
        assert _refusal(raw).candidates == ()


def test_a_real_hdf5_file_with_a_user_block_is_detected() -> None:
    buffer = io.BytesIO()
    with h5py.File(buffer, "w", userblock_size=1024) as file:
        file.create_dataset("values", data=np.arange(6.0))
    raw = buffer.getvalue()
    assert raw[:8] != _USER_BLOCK_BODY
    assert _detect(raw).format == "hdf5"


PANDAS: Final = (b"pandas_type", b"axis0", b"axis1", b"block0_items", b"block0_values")


@pytest.mark.parametrize("missing", PANDAS)
def test_a_frame_needs_every_name_of_the_pandas_layout(missing: bytes) -> None:
    """A plain file may use one of the words, or four, for something of its own."""
    assert _detect(_USER_BLOCK_BODY + b" ".join(PANDAS)).format == "kimopack_hdf5"
    some = b" ".join(name for name in PANDAS if name != missing)
    assert (_detect(_USER_BLOCK_BODY + some).format, _detect(_USER_BLOCK_BODY + some).score) == (
        "hdf5",
        2,
    )


type Outcome = str | tuple[str, frozenset[str]] | frozenset[str]


def _outcome(raw: bytes) -> Outcome:
    """Give the detected format, ``columns`` with its ``also``, or the formats a refusal names.

    Returns:
        Outcome: The format; ``(format, also)`` if ``also`` is not empty; or the candidates of
            the refusal (empty if none).
    """
    try:
        found = _detect(raw)
    except FormatNotDetectedError as refusal:
        return frozenset(refusal.candidates)
    return (found.format, frozenset(found.also)) if found.also else found.format


def _columns_also(*also: str) -> tuple[str, frozenset[str]]:
    """Write the outcome of a table that other readers would accept too.

    Returns:
        tuple[str, frozenset[str]]: ``columns`` and the other formats.
    """
    return ("columns", frozenset(also))


def _matrix_of(lines: list[str], separator: str = "\t") -> bytes:
    return ("\n".join(separator.join(line.split()) for line in lines) + "\n").encode()


def _saved(rows: list[list[float]]) -> bytes:
    out = io.StringIO()
    np.savetxt(out, rows)
    return out.getvalue().encode()


def test_digits_the_parser_refuses_are_no_numbers() -> None:
    assert _refusal("\u0661 \u0662\n\u0663 \u0664\n".encode()).candidates == ()


BLANK: Final = _columns_also("skultrafast")
"""A table of blanks that `read_skultrafast` reads as well."""

TABS: Final = _columns_also("kimopack_sia", "skultrafast")
"""A table of tabs that both matrix readers read as well."""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param(b"\t1\t2\t3\n1\t5\t5\t5\n2\t5\t5\t5\n", "kimopack_sia", id="blank-corner"),
        pytest.param(b"\t3\t1\t2\n9\t5\t5\t5\n2\t5\t5\t5\n", "kimopack_sia", id="axis-unordered"),
        pytest.param(b"\t1\t1\t1\n2\t5\t5\t5\n2\t5\t5\t5\n", "kimopack_sia", id="all-repeated"),
        pytest.param(b"\t1\t2\t3\n3\t5\t5\t5\n1\t5\t5\t5\n", "kimopack_sia", id="delays-unordered"),
        pytest.param(b"\t400\t410\n-1\t5\t5\n", "kimopack_sia", id="two-points-one-delay"),
        pytest.param(_matrix_of(["c 1 2 3", "1 5 5 5", "2 5 5 5"], " "), "skultrafast", id="label"),
        pytest.param(_matrix_of(["c 3 2 1", "9 5 5 5", "8 5 5 5"], " "), "skultrafast", id="down"),
        pytest.param(_matrix_of(["c 1 3 2", "1 5 5 5", "2 5 5 5"], " "), "skultrafast", id="axis"),
        pytest.param(_matrix_of(["c 1 2 3", "1 5 5 5", "1 5 5 5"], " "), "skultrafast", id="same"),
        pytest.param(_matrix_of(["c 1 2 3", "3 5 5 5", "1 5 5 5"], " "), "skultrafast", id="unord"),
        pytest.param(_matrix_of(["c 1 2", "1 5 5", "2 5 5"], " "), "skultrafast", id="two-points"),
        pytest.param(_matrix_of(["c 1 2 3", "1 5 5 5"], " "), "skultrafast", id="one-delay"),
        pytest.param(_matrix_of(["c 1 2", "1 5 5"], " "), "skultrafast", id="smallest"),
    ],
)
def test_a_matrix_no_table_reads_is_detected_whatever_its_axis_and_delays(
    raw: bytes, expected: str
) -> None:
    """A blank or text first cell is no table: only a matrix reader accepts the file.

    The readers ask for no order, so none is asked here: unordered or repeated axis points and
    delays, two probe points, one delay.
    """
    assert _outcome(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param(
            _matrix_of(["c 1 2 3", "1 5 5 5", "2 5 5 5"]),
            frozenset({"kimopack_sia", "skultrafast"}),
            id="label-over-tabs",
        ),
        pytest.param(_matrix_of(["7100 1 2 3", "7101 5 5 5", "7102 5 5 5"]), TABS, id="spectrum"),
        pytest.param(_matrix_of(["7100 1 2 3", "7101 5 5 5"], " "), BLANK, id="spectrum-blanks"),
        pytest.param(_matrix_of(["-1e-300 1 2 3", "1 5 5 5", "2 5 5 5"], " "), BLANK, id="tiny"),
        pytest.param(_saved([[0, 400, 410], [-1, 1, 2], [2, 3, 4]]), BLANK, id="savetxt-zero"),
        pytest.param(_saved([[0, 400, 410, 420, 430], [-1, 1, 2, 3, 4]]), BLANK, id="savetxt-wide"),
        pytest.param(
            _saved([[7100, 1, 2], [7101, 5, 5], [7102, 5, 5]]), BLANK, id="savetxt-in-order"
        ),
        pytest.param(b"0 1 0.1\n1 2 0.1\n2 3 0.1\n", BLANK, id="three-columns"),
        pytest.param(b"c 1 2 3\n", frozenset(), id="one-line-whole"),
        pytest.param(b"7100 1 2 3\n", frozenset(), id="one-row"),
        pytest.param(b"7100\t1\t2\t3\n", frozenset(), id="one-row-tabs"),
    ],
)
def test_a_numeric_table_of_blanks_or_tabs_is_columns_naming_the_matrix_readers(
    raw: bytes, expected: Outcome
) -> None:
    """Three or more columns in two or more lines of numbers fit `columns` and a matrix reader.

    A corner is replaced by 0 whatever it holds, so these tables are matrices to the readers.
    The table is the ordinary case: `columns` wins and names the matrix readers in
    ``also``; only a text corner over tabs, which no table reads, stays refused.
    """
    assert _outcome(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(b"0 400\n-1 1\n2 3\n", id="two-columns-blanks"),
        pytest.param(b"7100\t1\n7101\t2\n", id="two-columns-tabs"),
        pytest.param(b"\t400\n-1\t5\n2\t5\n", id="one-probe-point"),
        pytest.param(b"7100.1,1,2\n7101.2,5,5\n7102.3,5,5\n", id="commas"),
        pytest.param(b"7100.1;1;2;3\n7101.2;5;5;4\n", id="semicolons"),
        pytest.param(b"energy a b\n1 5 5\n2 5 5\n", id="text-header-blanks"),
        pytest.param(b"energy\ta\tb\n1\t5\t5\n2\t5\t5\n", id="text-header-tabs"),
    ],
)
def test_a_table_no_matrix_reader_accepts_stays_columns(raw: bytes) -> None:
    """The ordinary tables that remain detected: a second reader must accept the whole file."""
    assert _outcome(raw) == "columns"


def _wide_savetxt(points: int, delays: int = 50, corner: float = 0.0) -> bytes:
    """Write a delay matrix of wide lines as skultrafast does.

    Returns:
        bytes: The corner and an axis from 400 to 700, then delays from -1 to 10.
    """
    values = np.random.default_rng(0).normal(size=(delays, points))
    body = np.column_stack([np.linspace(-1.0, 10.0, delays), values])
    out = io.StringIO()
    np.savetxt(out, np.vstack([np.r_[corner, np.linspace(400.0, 700.0, points)], body]))
    return out.getvalue().encode()


def _complete_lines(raw: bytes) -> int:
    return raw[:HEAD_BYTES].count(b"\n")


@pytest.mark.parametrize("corner", [0.0, 99.0])
@pytest.mark.parametrize(
    ("points", "complete"),
    [(800, 3), (1024, 2), (1280, 2), (1309, 1), (1340, 1), (2048, 1), (2620, 1)],
)
def test_a_wide_savetxt_matrix_is_columns_naming_the_other_readers(
    points: int, complete: int, corner: float
) -> None:
    """A numeric corner leaves the file a table too, whether the head shows 3, 2 or 1 line."""
    raw = _wide_savetxt(points, corner=corner)
    assert _complete_lines(raw) == complete
    assert _outcome(raw) == _columns_also("long", "skultrafast")


def test_a_head_that_shows_no_complete_line_names_nothing() -> None:
    """A first line longer than the head holds no line to read: no format fits."""
    raw = _wide_savetxt(2700)
    assert _complete_lines(raw) == 0
    assert _refusal(raw).candidates == ()


def _wide_sia(points: int, corner: str) -> bytes:
    values = np.random.default_rng(0).normal(size=(20, points))
    axis = np.linspace(400.0, 700.0, points).round(2)
    style = Style(corner=corner, separator="\t")
    return matrix_text(axis, np.linspace(-1.0, 10.0, 20), values, style)


def test_a_wide_sia_file_is_known_by_its_blank_corner_with_two_lines_in_the_head() -> None:
    """With blanks as separators the blank corner swallows an axis value, so line 2 is longer."""
    raw = _wide_sia(2048, "")
    assert _complete_lines(raw) == 2
    assert _detect(raw).format == "kimopack_sia"


def test_a_wide_sia_file_with_one_line_in_the_head_is_not_told_from_a_blank_matrix() -> None:
    """One line of tabs is also one line of blanks: only a second line shows its width."""
    raw = _wide_sia(4000, "")
    assert _complete_lines(raw) == 1
    assert _outcome(raw) == frozenset({"kimopack_sia", "skultrafast"})


@pytest.mark.parametrize("corner", ["0", "7100"])
def test_a_wide_tab_matrix_with_a_numeric_corner_is_columns_naming_the_matrix_readers(
    corner: str,
) -> None:
    raw = _wide_sia(2048, corner)
    assert _complete_lines(raw) == 2
    assert _outcome(raw) == _columns_also("long", "kimopack_sia", "skultrafast")


def test_a_wide_tab_matrix_with_a_text_corner_is_read_by_both_matrix_readers() -> None:
    """No table reads a text first line, but skultrafast splits at tabs too."""
    raw = _wide_sia(2048, "delay/nm")
    assert _outcome(raw) == frozenset({"kimopack_sia", "skultrafast"})


def test_a_wide_table_of_one_line_longer_than_the_head_cannot_be_told_from_a_matrix() -> None:
    table = np.random.default_rng(1).normal(size=(20, 1500))
    out = io.StringIO()
    np.savetxt(out, table)
    raw = out.getvalue().encode()
    assert _complete_lines(raw) == 1
    assert _outcome(raw) == _columns_also("long", "skultrafast")


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([[0, 400, 410, 420, 430], [-1, 1, 2, 3, 4]], id="four-points-one-delay"),
        pytest.param([[0, 400, 410, 420], [-1, 1, 2, 3]], id="three-points-one-delay"),
        pytest.param([[0, 400, 410], [-1, 1, 2]], id="two-points-one-delay"),
        pytest.param([[0, 400, 410], [1, 1, 2], [2, 3, 4]], id="two-points-corner-in-order"),
    ],
)
def test_a_small_savetxt_matrix_is_columns_naming_the_matrix_reader(
    rows: list[list[float]],
) -> None:
    """The reader takes one delay and two points, so `columns` must not win unwarned."""
    assert _outcome(_saved(rows)) == BLANK


def _map(inner: int, outer: int, *, swap: bool = False, separator: str = " ") -> bytes:
    """Write a full XYZ grid, the inner loop first in each line unless ``swap``.

    Returns:
        bytes: ``inner * outer`` lines of three numbers.
    """
    points = [(x + 7000.0, 0.5 * y) for y in range(outer) for x in range(inner)]
    lines = [
        separator.join((f"{b:.4f}", f"{a:.4f}", f"{a + b:.6e}\n"))
        if swap
        else separator.join((f"{a:.4f}", f"{b:.4f}", f"{a + b:.6e}\n"))
        for a, b in points
    ]
    return "".join(lines).encode()


@pytest.mark.parametrize("swap", [False, True])
def test_a_map_longer_than_the_head_is_columns_naming_long_and_a_short_one_long(
    *, swap: bool
) -> None:
    """The head shows no complete grid; a map and a table with a constant column look alike."""
    for inner in (3000, 2000):
        raw = _map(inner, 4, swap=swap, separator=",")
        assert _outcome(raw) == _columns_also("long")
    assert _detect(_map(100, 4, swap=swap, separator=",")).format == "long"


def test_a_shuffled_map_longer_than_the_head_is_columns_naming_long() -> None:
    """Both coordinates repeat and no pair does: a map whose grid the head cannot complete."""
    lines = _map(200, 100, separator=",").splitlines(keepends=True)
    order = np.random.default_rng(2).permutation(len(lines))
    raw = b"".join(lines[i] for i in order)
    assert len(raw) > HEAD_BYTES
    assert _outcome(raw) == _columns_also("long")


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        pytest.param("{n}.5,{m},0.125", _columns_also("long"), id="few-y-values"),
        pytest.param("{m},{m},0.125", "columns", id="repeated-pairs"),
        pytest.param("{h},{n},0.125", "columns", id="over-the-row-ceiling"),
    ],
)
def test_a_table_of_three_columns_beyond_the_head_is_a_map_only_within_the_ceilings(
    line: str, expected: Outcome
) -> None:
    """A repeated pair rules a map out; so do more pairs than 2**23 rows could hold.

    The head holds about 5 900 lines of ``0,0,0.125``: 2 950 x and 5 900 y give 17 million
    pairs, beyond the ceiling of the readers; 2 950 x and 7 y values do not.
    """
    raw = "".join(line.format(n=n, m=n % 7, h=n // 2) + "\n" for n in range(9000)).encode()
    assert len(raw) > HEAD_BYTES
    assert _outcome(raw) == expected


def test_a_table_with_a_constant_column_longer_than_the_head_names_a_possible_map() -> None:
    """The second column holds one value, so ``n_y`` is 1: any x could continue it."""
    raw = "".join(f"{n},1,0.125\n" for n in range(9000)).encode()
    assert _outcome(raw) == _columns_also("long")


def _spectrum(width: int, lines: int = 9000) -> bytes:
    """Write a table of three comma-separated columns of different values, ``width`` bytes a line.

    Returns:
        bytes: Lines of one length: an axis, and two columns that repeat no value.
    """
    return b"".join(
        b"%0*d,%0*d,%0*d\n"
        % ((width - 3) // 3, n, (width - 3) // 3, (n * 7919) % 100003, (width - 3) // 3, n)
        for n in range(lines)
    )


@pytest.mark.parametrize(
    ("width", "expected"),
    [
        (15, "columns"),
        (21, "columns"),
        (24, _columns_also("long")),
        (33, _columns_also("long")),
    ],
)
def test_the_cut_rule_a_spectrum_of_wide_lines_is_columns_with_a_possible_map_named(
    width: int, expected: Outcome
) -> None:
    """Rows in the head with ``n_x * n_y > 2**23`` cannot be a map: lines under about 23 bytes.

    The same table written with more digits shows fewer rows in the head, and then a grid of
    2**23 rows could still continue it: the table is read, and the map is named in ``also``.
    """
    raw = _spectrum(width)
    assert len(raw) > HEAD_BYTES
    assert _outcome(raw) == expected


@given(points=st.integers(2, 2700), delays=st.integers(1, 6))
@settings(max_examples=40, deadline=None)
def test_no_savetxt_matrix_of_any_size_is_called_a_table_unwarned(points: int, delays: int) -> None:
    """Invariant: a savetxt matrix (corner 0) is columns naming skultrafast, or refused.

    It is refused only when the head shows no complete line; it is never ``columns`` alone.
    """
    outcome = _outcome(_wide_savetxt(points, delays))
    assert outcome == frozenset() or (
        isinstance(outcome, tuple) and outcome[0] == "columns" and "skultrafast" in outcome[1]
    )


@given(inner=st.integers(2, 4000), outer=st.integers(2, 4), swap=st.booleans())
@settings(max_examples=40, deadline=None)
def test_no_map_of_any_size_is_called_a_table_unwarned(
    *, inner: int, outer: int, swap: bool
) -> None:
    """Invariant: a full grid in commas is a map, or columns naming long; in either loop order."""
    found = _outcome(_map(inner, outer, swap=swap, separator=","))
    assert found == "long" or (
        isinstance(found, tuple) and found[0] == "columns" and "long" in found[1]
    )


@pytest.mark.parametrize(
    ("raw", "readers", "expected"),
    [
        pytest.param(
            b"x\xc2\xa0y 1 2\n0 3 4\n1 5 6\n", {"skultrafast"}, "skultrafast", id="nbsp-in-a-corner"
        ),
        pytest.param(
            b"x\xc2\xa0y\t1\t2\n0\t3\t4\n",
            {"kimopack_sia", "skultrafast"},
            frozenset({"kimopack_sia", "skultrafast"}),
            id="nbsp-in-a-tab-corner",
        ),
        pytest.param(
            b"0 1 2\n1\t1\t4\n",
            {"columns", "long", "skultrafast"},
            _columns_also("long", "skultrafast"),
            id="blanks-then-a-tab",
        ),
        pytest.param(
            b"\xc2\xa0#\n0 1 2\n1\t3\t4\n", {"columns"}, "columns", id="nbsp-comment-first"
        ),
        pytest.param(
            b"0\xc2\xa01 2\n1\t1\t3\n2\t1\t4\n",
            {"columns", "long"},
            _columns_also("long"),
            id="tabs-under-a-blank-line-hide-no-map-reader",
        ),
        pytest.param(
            b"0\xc2\xa00 2\n1\t0\t3\n0\t1\t4\n1\t1\t5\n",
            {"columns", "long"},
            "long",
            id="a-complete-grid-in-mixed-separators",
        ),
    ],
)
def test_the_detector_reads_the_corner_and_the_lines_as_the_readers_do(
    raw: bytes, readers: set[str], expected: Outcome
) -> None:
    """Unicode blanks and mixed separators, read as each reader reads them.

    The corner is cut by bytes (ASCII blanks only) and the lines by text; a tab before a blank
    trial must not hide the blank-separated table.
    """
    accepted = {
        name
        for name in ("columns", "long", "kimopack_sia", "skultrafast")
        if any(_reads(raw, name, separator) for separator in (" ", "\t"))
    }
    assert accepted == readers
    assert _outcome(raw) == expected


def test_a_full_grid_in_a_head_cut_before_the_end_is_not_yet_a_map() -> None:
    """Shuffled, a grid shows no nested loop; the lines after the head may add a pair twice."""
    grid = b"1,5,0\n2,6,0\n2,5,0\n1,6,0\n3,5,0\n3,6,0\n"
    assert _detect(grid).format == "long"
    padded = grid + b"# comment\n" * 7000
    assert len(padded) > HEAD_BYTES
    assert _outcome(padded) == _columns_also("long")


def test_nested_loops_in_a_head_cut_before_the_end_are_not_yet_a_map() -> None:
    """The head shows a grid in nested loops, the file ends by repeating a pair: no map reader."""
    head = b"x,y,z\r\n0,0,1\r\n0,1,1\r\n1,0,1\r\n1,1,1\r\n"
    raw = head + b"#" + b" " * (HEAD_BYTES - len(head)) + b"\r\n0,0,4\r\n"
    assert _outcome(raw) == _columns_also("long")
    assert _outcome(head) == "long"


def test_a_complete_file_with_one_y_value_is_columns_naming_long() -> None:
    """A head that holds the whole file has seen every run; one y is a grid for `read_long`."""
    raw = _map(2000, 1, separator=",")
    assert len(raw) < HEAD_BYTES
    assert _outcome(raw) == _columns_also("long")


UNITS: Final = ColumnsOptions(axis_unit="nm", value_unit="mOD")
"""Options that state the units and say nothing about the file."""

DELAY: Final = Coordinate(name="delay", unit="ps")

TIE: Final = matrix_text(AXIS, DELAYS, VALUES, Style(corner="0", separator=" "))
"""A blank-separated matrix of plain numbers: columns and skultrafast fit it equally."""

_OBJECT: Final = TypeAdapter(dict[str, JsonValue])


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ProjectSession:
    """An empty project, bound by nothing but the argument of each door.

    Returns:
        ProjectSession: Its session.
    """
    monkeypatch.delenv(PROJECT_ENV, raising=False)
    root = tmp_path / "project"
    root.mkdir()
    init_project(root)
    return open_project(root, policy=PathPolicy.STRICT)


def _put(session: ProjectSession, name: str, raw: bytes) -> None:
    (session.project.root / name).write_bytes(raw)


def _step(
    session: ProjectSession,
    name: str,
    options: ColumnsOptions = UNITS,
    file_type: FileType = "auto",
    coordinate: Coordinate | None = None,
) -> Read:
    step = Read(
        path=ProjectPath.model_validate(name),
        options=options,
        file_type=file_type,
        coordinate=coordinate,
    )
    return resolve_step_paths(step, project=session)


def _cli_args(session: ProjectSession, name: str) -> list[str]:
    return [
        *("read", "read", "--project", str(session.project.root), "--path", name),
        *("--options", UNITS.model_dump_json(), "--yes"),
    ]


def _nothing_is_stored(session: ProjectSession) -> bool:
    store = session.project.root / ".spectrafit" / "store"
    return not list(store.rglob("*.json")) and not list(session.operations.entries())


DOOR_REFUSALS: Final = (
    pytest.param(TEXT_CORNER_TABS, ("kimopack_sia", "skultrafast"), id="tie"),
    pytest.param(b"hello world\nsecond line\n", tuple(sorted(LISTED)), id="no-match"),
)


@pytest.mark.parametrize(("raw", "named"), DOOR_REFUSALS)
def test_sf_read_refuses_an_unclear_file_naming_the_candidates(
    session: ProjectSession, raw: bytes, named: tuple[str, ...]
) -> None:
    _put(session, "data.dat", raw)
    with pytest.raises(FormatNotDetectedError) as caught:
        sf.read(path=ProjectPath.model_validate("data.dat"), options=UNITS, project=session)
    assert [name for name in named if name not in str(caught.value)] == []
    assert _nothing_is_stored(session)


@pytest.mark.parametrize(("raw", "named"), DOOR_REFUSALS)
def test_the_command_line_refuses_an_unclear_file_naming_the_candidates(
    session: ProjectSession,
    capsys: pytest.CaptureFixture[str],
    raw: bytes,
    named: tuple[str, ...],
) -> None:
    _put(session, "data.dat", raw)
    assert run_cli(app, _cli_args(session, "data.dat")) == codes.DATA
    err = capsys.readouterr().err
    assert [name for name in named if name not in err] == []
    assert _nothing_is_stored(session)


@pytest.mark.parametrize(("raw", "named"), DOOR_REFUSALS)
@pytest.mark.anyio
async def test_the_mcp_tool_refuses_an_unclear_file_naming_the_candidates(
    session: ProjectSession, raw: bytes, named: tuple[str, ...]
) -> None:
    _put(session, "data.dat", raw)
    step = _OBJECT.validate_json(_step(session, "data.dat").model_dump_json())
    file_tool_proposal(session, "read_read_commit", step)
    async with Client(build_server(project=session)) as client:
        with pytest.raises(ToolError) as caught:
            await client.call_tool("read_read_commit", {"step": step})
    assert [name for name in named if name not in str(caught.value)] == []
    assert not list((session.project.root / ".spectrafit" / "store").rglob("*.json"))


@pytest.mark.anyio
async def test_a_given_type_reads_the_unclear_file_the_same_through_every_door(
    session: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each given type wins over the tie; the three doors plan the same content ids."""
    _put(session, "data.dat", TIE)
    path = ProjectPath.model_validate("data.dat")
    as_columns = sf.read(path=path, options=UNITS, file_type="columns", project=session)
    assert len(as_columns.signals) == AXIS.size
    given = sf.read(
        path=path, options=UNITS, file_type="skultrafast", coordinate=DELAY, project=session
    )
    assert len(given.signals) == DELAYS.size
    args = [*_cli_args(session, "data.dat"), "--file-type", "skultrafast"]
    args += ["--coordinate", DELAY.model_dump_json(), "--json"]
    assert run_cli(app, args) == codes.OK
    planned = json.loads(capsys.readouterr().out)["planned"]["documents"]
    assert tuple(planned) == given.content_ids
    read = _step(session, "data.dat", file_type="skultrafast", coordinate=DELAY)
    step = _OBJECT.validate_json(read.model_dump_json())
    file_tool_proposal(session, "read_read_commit", step)
    async with Client(build_server(project=session)) as client:
        dry = await client.call_tool("read_read_commit", {"step": step})
    assert dry.structured_content is not None
    assert tuple(dry.structured_content["planned"]["documents"]) == given.content_ids


async def _planned_by_every_door(
    session: ProjectSession, capsys: pytest.CaptureFixture[str], name: str, options: ColumnsOptions
) -> list[tuple[str, ...]]:
    """Read a file through `sf.read`, the command line and the MCP tool, with no file type.

    Returns:
        list[tuple[str, ...]]: The content ids each door answers with.
    """
    path = ProjectPath.model_validate(name)
    library = sf.read(path=path, options=options, project=session).content_ids
    args = ["read", "read", "--project", str(session.project.root), "--path", name]
    args += ["--options", options.model_dump_json(), "--yes", "--json"]
    assert run_cli(app, args) == codes.OK
    command = json.loads(capsys.readouterr().out)["planned"]["documents"]
    step = _OBJECT.validate_json(_step(session, name, options).model_dump_json())
    file_tool_proposal(session, "read_read_commit", step)
    async with Client(
        build_server(project=session, gate=ApprovalGate(agent_commits=True))
    ) as client:
        dry = await client.call_tool("read_read_commit", {"step": step})
        content = dry.structured_content
        assert content is not None
        again = {"step": step, "confirm_token": content["confirm_token"]}
        done = await client.call_tool("read_read_commit", again)
    assert done.structured_content is not None
    assert done.structured_content["status"] == "committed"
    return [library, tuple(command), tuple(content["planned"]["documents"])]


@pytest.mark.anyio
async def test_every_door_detects_a_clear_file_without_a_type(
    session: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = b"1 2\n3 4\n"
    _put(session, "data", raw)
    signals = read_columns(raw, path="data", options=UNITS).signals
    ids = await _planned_by_every_door(session, capsys, "data", UNITS)
    assert ids == [tuple(map(content_hash, signals))] * 3


@pytest.mark.anyio
async def test_no_door_detects_when_the_table_format_is_given(
    session: ProjectSession, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(_file: io.BytesIO) -> DetectedFormat:
        message = "a given table format must not be detected"
        raise AssertionError(message)

    monkeypatch.setattr(read_step, "detect_format", never)
    _put(session, "data.dat", TIE)
    options = _given(delimiter="whitespace")
    signals = read_columns(TIE, path="data.dat", options=options).signals
    ids = await _planned_by_every_door(session, capsys, "data.dat", options)
    assert ids == [tuple(map(content_hash, signals))] * 3


def test_the_read_step_refuses_an_unclear_file_after_its_first_64_kib(
    session: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A spy on the opened file counts what the whole step reads before the refusal."""
    _put(session, "big.dat", b"x\n" * (512 * 1024))
    step = _step(session, "big.dat")
    spies: list[_Counting] = []

    def spy(handle: int, _mode: str) -> _Counting:
        with open(handle, "rb", closefd=False) as file:  # a descriptor, no path
            spies.append(_Counting(file.read()))
        return spies[-1]

    monkeypatch.setattr(read_step.os, "fdopen", spy)
    monkeypatch.setattr(_Counting, "fileno", lambda _self: os.open(step.path.path, os.O_RDONLY))
    with pytest.raises(FormatNotDetectedError):
        step.run()
    assert [each.handed_out for each in spies] == [HEAD_BYTES]


@pytest.mark.parametrize(
    ("build", "named"),
    [
        pytest.param(lambda: _wide_savetxt(1024), "skultrafast", id="wide-matrix"),
        pytest.param(lambda: _wide_savetxt(4, delays=1), "skultrafast", id="one-delay"),
        pytest.param(lambda: _map(3000, 4), "long", id="map-of-long-runs"),
    ],
)
def test_sf_read_names_what_a_head_that_shows_too_little_could_be(
    session: ProjectSession, build: Callable[[], bytes], named: FileType
) -> None:
    """The table is read with a warning naming the matrix or the map; the type given reads it."""
    _put(session, "data.dat", build())
    path = ProjectPath.model_validate("data.dat")
    detected = sf.read(path=path, options=UNITS, project=session)
    assert [w.kind for w in detected.warnings] == ["could_be_another_format"]
    assert named in detected.warnings[0].also
    read = _step(session, "data.dat", file_type=named, coordinate=DELAY).run()
    assert len(read.signals) == {"skultrafast": build().count(b"\n") - 1, "long": 4}[named]


def test_a_file_longer_than_the_head_is_read_whole(session: ProjectSession) -> None:
    raw = b"".join(b"%d 1\n" % n for n in range(20000))
    assert len(raw) > 2 * HEAD_BYTES
    _put(session, "a.dat", raw)
    (signal,) = _step(session, "a.dat").run().signals
    assert signal.axis.tolist() == list(range(20000))


@pytest.mark.parametrize(
    ("name", "build"),
    [
        ("kimopack_sia", _sia),
        ("skultrafast", _skultrafast),
        ("kimopack_hdf5", lambda: hdf5_frame(AXIS, DELAYS, VALUES)),
    ],
)
def test_a_detected_matrix_is_read_as_one_signal_per_delay(
    session: ProjectSession, name: FileType, build: Callable[[], bytes]
) -> None:
    """Detected and given read the same, and both hold the numbers the file was written from."""
    _put(session, "data.csv", build())
    detected = _step(session, "data.csv", coordinate=DELAY).run()
    given = _step(session, "data.csv", file_type=name, coordinate=DELAY).run()
    assert detected.content_ids == given.content_ids
    assert [s.conditions[0].value for s in detected.signals] == DELAYS.tolist()
    assert {(s.conditions[0].name, s.conditions[0].unit) for s in detected.signals} == {
        ("delay", "ps")
    }
    assert {(s.axis_unit, s.value_unit) for s in detected.signals} == {("nm", "mOD")}
    for signal, row in zip(detected.signals, VALUES, strict=True):
        assert np.array_equal(signal.axis, AXIS)
        assert np.array_equal(signal.values, row)


def test_a_detected_long_table_is_read_as_one_signal_per_y(session: ProjectSession) -> None:
    _put(session, "map.csv", _long(","))
    read = _step(session, "map.csv", coordinate=Coordinate(name="transfer", unit="eV")).run()
    assert [s.conditions[0].value for s in read.signals] == [5.0, 6.0, 7.0, 8.0]
    for signal, y in zip(read.signals, (5.0, 6.0, 7.0, 8.0), strict=True):
        assert signal.axis.tolist() == [1.0, 2.0, 3.0]
        assert signal.values.tolist() == [10.0 + y, 20.0 + y, 30.0 + y]


def _given(**table: JsonValue) -> ColumnsOptions:
    return ColumnsOptions(axis_unit="nm", value_unit="mOD", table=TableFormat.model_validate(table))


@pytest.mark.parametrize(
    "options",
    [
        _given(delimiter="whitespace"),
        _given(comment_prefix="%"),
        _given(header_rows=1),
        UNITS.model_copy(update={"orientation": "rows"}),
        UNITS.model_copy(update={"axis_index": 1}),
        UNITS.model_copy(update={"value_indices": (1,)}),
        UNITS.model_copy(update={"value_indices": (1,), "sigma_indices": (2,)}),
        UNITS.model_copy(
            update={"label_index": 0, "label_name": "delay", "label_unit": "ps"},
        ),
    ],
)
def test_a_given_table_format_is_used_without_detection(
    session: ProjectSession, options: ColumnsOptions
) -> None:
    """Every option that says how a table is written reads the tied file as `read_columns` does."""
    _put(session, "data.dat", TIE)
    expected = read_columns(TIE, path="data.dat", options=options)
    assert _step(session, "data.dat", options).run().signals == expected.signals


def test_a_given_decimal_mark_is_used_without_detection(session: ProjectSession) -> None:
    raw = b"1,5 2,5\n2,5 3,5\n"
    _put(session, "data.dat", raw)
    (signal,) = _step(session, "data.dat", _given(decimal=",")).run().signals
    assert signal.axis.tolist() == [1.5, 2.5]


@pytest.mark.parametrize("cap", ["max_bytes", "max_rows", "max_signals"])
def test_a_cap_is_no_table_format(session: ProjectSession, cap: str) -> None:
    _put(session, "data.dat", TEXT_CORNER_TABS)
    with pytest.raises(FormatNotDetectedError):
        _step(session, "data.dat", _given(**{cap: 4000})).run()


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("a.csv", b"e,a\n1.0,2.0\n2.0,3.0\n"),
        ("a.csv", b"1.0 2.0\n2.0 3.0\n"),
        ("a.dat", b"# note\n1.0 2.0\n2.0 3.0\n"),
    ],
)
def test_a_table_of_columns_reads_as_before_detection(
    session: ProjectSession, name: str, raw: bytes
) -> None:
    _put(session, name, raw)
    expected = read_columns(raw, path=name, options=UNITS)
    read = _step(session, name).run()
    assert read.content_ids == tuple(map(content_hash, expected.signals))
    assert (read.labels, read.columns) == (expected.labels, expected.columns)


def test_the_delimiter_stays_with_the_rule_of_the_table_options(session: ProjectSession) -> None:
    """Commas in a ``.txt``: detected as columns, then refused by the parse as ever."""
    _put(session, "a.txt", b"1.0,2.0\n2.0,3.0\n")
    with pytest.raises(ReadError, match=r"line 1: cell '1\.0,2\.0' is not a number"):
        _step(session, "a.txt").run()


STORED: Final = (
    (
        "whitespace",
        "sha256:7d3eb5cc236826a6b20370cfb0061cd678095346f6df5ebe30a6a7f6525e8b3c",
    ),
    ("auto", "sha256:787584fcaa7efa33d526cfb95e1b7b420f3f3fa259f05e637c26f2b1a49cba45"),
)
"""Plan hashes of steps without ``file_type`` and ``coordinate``."""


@pytest.mark.parametrize(("delimiter", "recorded"), STORED)
def test_a_stored_read_step_keeps_its_parameters_hash_and_ids(
    session: ProjectSession, delimiter: str, recorded: str
) -> None:
    stored = (
        '{"path":"a.dat","options":{"table":{"delimiter":"' + delimiter + '","decimal":".",'
        '"comment_prefix":"#","header_rows":0,"max_bytes":67108864,"max_rows":2097152,'
        '"max_signals":4096},"orientation":"columns","axis_index":0,"value_indices":null,'
        '"sigma_indices":null,"label_index":null,"label_name":null,"label_unit":null,'
        '"axis_unit":"eV","value_unit":"1"}}'
    )
    step = Read.model_validate_json(stored)
    assert step.model_dump_json() == stored
    parameters = canonical_json(step.model_dump(mode="json")).decode()
    assert recorded_plan_hash("read", parameters, 3) == recorded, "recorded under epoch 3"
    assert plan_hash(step) == recorded_plan_hash("read", parameters)
    raw = b"1.0 2.0\n2.0 3.0\n"
    _put(session, "a.dat", raw)
    expected = read_columns(raw, path="a.dat", options=step.options).signals
    assert resolve_step_paths(step, project=session).run().content_ids == tuple(
        map(content_hash, expected)
    )


def test_a_given_type_and_coordinate_survive_storing_the_step(session: ProjectSession) -> None:
    _put(session, "a.dat", _long())
    step = _step(session, "a.dat", file_type="long", coordinate=DELAY)
    again = Read.model_validate_json(step.model_dump_json())
    assert (again.file_type, again.coordinate) == ("long", DELAY)
    assert plan_hash(again) != plan_hash(_step(session, "a.dat", coordinate=DELAY))


def _read_error(step: Read) -> ReadError:
    with pytest.raises(ReadError) as caught:
        step.run()
    return caught.value


def test_a_detected_matrix_without_its_coordinate_is_refused(session: ProjectSession) -> None:
    _put(session, "a.SIA", _sia())
    error = _read_error(_step(session, "a.SIA"))
    assert "kimopack_sia" in error.problem
    assert "coordinate" in error.next_step


def test_a_coordinate_for_a_table_of_columns_is_refused(session: ProjectSession) -> None:
    _put(session, "a.dat", b"1.0 2.0\n2.0 3.0\n")
    assert "no coordinate" in _read_error(_step(session, "a.dat", coordinate=DELAY)).problem


def test_a_general_hdf5_file_is_refused_naming_the_explain_step(session: ProjectSession) -> None:
    _put(session, "a.csv", _nexus())
    error = _read_error(_step(session, "a.csv"))
    assert "hdf5" in error.problem
    assert "explain_hdf5" in error.next_step


@pytest.mark.parametrize(
    ("file_type", "options", "named"),
    [
        ("skultrafast", UNITS.model_copy(update={"orientation": "rows"}), "orientation"),
        ("skultrafast", _given(comment_prefix="%"), "table.comment_prefix"),
        ("kimopack_hdf5", _given(header_rows=1), "table.header_rows"),
        ("long", UNITS.model_copy(update={"axis_index": 2}), "axis_index"),
    ],
)
def test_an_option_the_reader_of_a_given_type_would_ignore_is_refused(
    session: ProjectSession, file_type: FileType, options: ColumnsOptions, named: str
) -> None:
    _put(session, "a.dat", TIE)
    step = _step(session, "a.dat", options, file_type, DELAY)
    assert named in _read_error(step).problem


def test_a_given_matrix_type_uses_its_decimal_mark_and_header_rows(
    session: ProjectSession,
) -> None:
    style = Style(corner="0", separator=" ", decimal=",", head="a title line\n")
    _put(session, "a.dat", matrix_text(AXIS, DELAYS, VALUES, style))
    options = _given(decimal=",", header_rows=1)
    read = _step(session, "a.dat", options, "skultrafast", DELAY).run()
    assert np.array_equal(read.signals[0].axis, AXIS)


@pytest.mark.parametrize(
    ("file_type", "delimiter", "separator"),
    [("kimopack_sia", "\t", "\t"), ("skultrafast", "whitespace", " ")],
)
def test_a_given_delimiter_that_is_the_types_own_is_accepted(
    session: ProjectSession, file_type: FileType, delimiter: str, separator: str
) -> None:
    _put(session, "a.dat", matrix_text(AXIS, DELAYS, VALUES, Style(separator=separator)))
    read = _step(session, "a.dat", _given(delimiter=delimiter), file_type, DELAY).run()
    assert len(read.signals) == DELAYS.size
    other = _step(session, "a.dat", _given(delimiter=";"), file_type, DELAY)
    assert "table.delimiter" in _read_error(other).problem


def test_a_coordinate_that_is_no_clean_line_is_refused(session: ProjectSession) -> None:
    _put(session, "a.SIA", _sia())
    bad = Coordinate(name="delay\n", unit="ps")
    assert "kimopack_sia" in _read_error(_step(session, "a.SIA", coordinate=bad)).problem


@pytest.mark.parametrize("over", [0, 1])
def test_the_byte_cap_wins_over_detection(session: ProjectSession, over: int) -> None:
    raw = b"1.0 2.0\n2.0 3.0\n"
    _put(session, "a.dat", raw)
    step = _step(session, "a.dat", _given(max_bytes=len(raw) - over))
    if over:
        with pytest.raises(TableTooLargeError):
            step.run()
    else:
        assert len(step.run().signals) == 1


@pytest.mark.parametrize("cap", ["max_bytes", "max_rows", "max_signals"])
def test_the_caps_reach_the_matrix_reader(session: ProjectSession, cap: str) -> None:
    """Six lines with the axis line: a cap of five is over for rows and signals, bytes anyway."""
    _put(session, "a.SIA", _sia())
    with pytest.raises(TableTooLargeError, match=cap):
        _step(session, "a.SIA", _given(**{cap: 5}), coordinate=DELAY).run()


AMBIGUOUS: Final = b"7100.0 0.01 0.02\n7101.0 0.02 0.03\n7102.0 0.03 0.05\n"
"""A headerless table of three columns in blanks: `read_skultrafast` accepts it as a matrix too."""

WARNING_KIND: Final = "could_be_another_format"


def _the_warning_names(text: str, formats: tuple[str, ...] = ("skultrafast",)) -> bool:
    """Tell whether a door's text names the other formats and how to give the type.

    Args:
        text (str): What a door shows.
        formats (tuple[str, ...]): The formats it must name.

    Returns:
        bool: True if all formats, ``file_type`` and the silencing sentence appear.
    """
    return (
        all(name in text for name in formats)
        and "file_type" in text
        and 'file_type="columns" confirms the table and silences this warning' in text
    )


def test_the_warning_of_a_detected_table_names_the_other_readings_and_how_to_give_the_type(
    session: ProjectSession,
) -> None:
    """The typed warning is on the read result; nothing else about the read changes."""
    _put(session, "data.dat", AMBIGUOUS)
    path = ProjectPath.model_validate("data.dat")
    detected = sf.read(path=path, options=UNITS, project=session)
    (warning,) = detected.warnings
    assert warning.kind == WARNING_KIND
    assert warning.also == ("skultrafast",)
    assert "data.dat" in warning.message
    assert _the_warning_names(warning.message)
    with pytest.raises(ValueError, match="frozen"):
        warning.message = "changed"  # ty: ignore[invalid-assignment]  the model is frozen


def test_the_notebook_result_shows_the_warning_whole(session: ProjectSession) -> None:
    _put(session, "data.dat", AMBIGUOUS)
    read = sf.read(path=ProjectPath.model_validate("data.dat"), options=UNITS, project=session)
    bundle = mime_bundle(read)
    assert bundle is not None
    assert read.warnings[0].message in bundle.plain
    assert _the_warning_names(bundle.plain)
    assert _the_warning_names(html.unescape(bundle.html))


def test_the_notebook_result_of_a_clear_file_shows_no_warning(session: ProjectSession) -> None:
    _put(session, "data.dat", b"1 2\n3 4\n")
    read = sf.read(path=ProjectPath.model_validate("data.dat"), options=UNITS, project=session)
    bundle = mime_bundle(read)
    assert bundle is not None
    assert read.warnings == ()
    assert WARNING_KIND not in bundle.plain
    assert "warnings:" in bundle.plain


@pytest.mark.parametrize("flags", [["--dry-run"], ["--yes"]], ids=["dry-run", "committed"])
def test_the_command_line_shows_the_warning_without_json_in_a_dry_run_and_after_a_commit(
    session: ProjectSession, capsys: pytest.CaptureFixture[str], flags: list[str]
) -> None:
    _put(session, "data.dat", AMBIGUOUS)
    args = [
        *("read", "read", "--project", str(session.project.root), "--path", "data.dat"),
        *("--options", UNITS.model_dump_json(), *flags),
    ]
    assert run_cli(app, args) == codes.OK
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert "warnings" in lines
    shown = [line for line in lines if line.startswith(f"  {WARNING_KIND}: ")]
    assert len(shown) == 1
    assert _the_warning_names(shown[0])
    assert ("committed" in out) == (flags == ["--yes"])


def test_the_command_line_json_carries_the_warning_in_the_plan(
    session: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    _put(session, "data.dat", AMBIGUOUS)
    assert run_cli(app, [*_cli_args(session, "data.dat"), "--json"]) == codes.OK
    (warning,) = json.loads(capsys.readouterr().out)["planned"]["warnings"]
    assert (warning["kind"], warning["also"]) == (WARNING_KIND, ["skultrafast"])


@pytest.mark.anyio
async def test_the_mcp_tool_answers_with_the_warning_in_the_view_and_the_commit(
    session: ProjectSession,
) -> None:
    _put(session, "data.dat", AMBIGUOUS)
    step = _OBJECT.validate_json(_step(session, "data.dat").model_dump_json())
    file_tool_proposal(session, "read_read_commit", step)
    async with Client(
        build_server(project=session, gate=ApprovalGate(agent_commits=True))
    ) as client:
        view = await client.call_tool("read_read", {"step": step})
        dry = await client.call_tool("read_read_commit", {"step": step})
        assert dry.structured_content is not None
        again = {"step": step, "confirm_token": dry.structured_content["confirm_token"]}
        done = await client.call_tool("read_read_commit", again)
    assert view.structured_content is not None
    assert done.structured_content is not None
    for planned in (
        view.structured_content,
        dry.structured_content["planned"],
        done.structured_content["planned"],
    ):
        (warning,) = planned["warnings"]
        assert (warning["kind"], warning["also"]) == (WARNING_KIND, ["skultrafast"])
        assert _the_warning_names(warning["message"])
    assert done.structured_content["status"] == "committed"


def test_the_question_before_a_commit_shows_the_warning(session: ProjectSession) -> None:
    """The approval a user answers on a terminal, or an MCP client is asked, holds the warning."""
    _put(session, "data.dat", AMBIGUOUS)
    _put(session, "clear.dat", b"1 2\n3 4\n")
    ask = {}
    for name in ("data.dat", "clear.dat"):
        dry = commit_step(
            _step(session, name), approval=DryRun(), project=session, gate=None, door="cli"
        )
        ask[name] = consent_text(dry, Read.summary, blob=None)
    assert (
        "Warning (could_be_another_format): the file could also be skultrafast;" in ask["data.dat"]
    )
    assert 'file_type="columns" confirms the table' in ask["data.dat"]
    assert "data.dat" not in ask["data.dat"]
    assert "Warning" not in ask["clear.dat"]


GIVEN_COLUMNS: Final = (
    pytest.param(UNITS, "columns", id="file-type-columns"),
    pytest.param(_given(delimiter="whitespace"), "auto", id="table-format"),
)
LAYOUT_GIVEN: Final = pytest.param(
    UNITS.model_copy(update={"value_indices": (1,)}), "auto", id="layout"
)
"""Ways to say that the file is a table: each reads the ambiguous file without a warning."""


@pytest.mark.parametrize(("options", "file_type"), GIVEN_COLUMNS)
def test_giving_the_table_silences_the_warning_and_changes_no_content_id(
    session: ProjectSession, options: ColumnsOptions, file_type: FileType
) -> None:
    """The same bytes give the same content ids and the same plan digest, with or without it."""
    _put(session, "data.dat", AMBIGUOUS)
    detected = _step(session, "data.dat").run()
    given = _step(session, "data.dat", options, file_type).run()
    assert detected.warnings != ()
    assert given.warnings == ()
    assert given.content_ids == detected.content_ids
    assert given.signals == detected.signals
    assert planned_documents(given).preview_digest == planned_documents(detected).preview_digest


@pytest.mark.parametrize(("options", "file_type"), [*GIVEN_COLUMNS, LAYOUT_GIVEN])
@pytest.mark.anyio
async def test_no_door_warns_when_the_table_is_given(
    session: ProjectSession,
    capsys: pytest.CaptureFixture[str],
    options: ColumnsOptions,
    file_type: FileType,
) -> None:
    _put(session, "data.dat", AMBIGUOUS)
    path = ProjectPath.model_validate("data.dat")
    read = sf.read(path=path, options=options, file_type=file_type, project=session)
    bundle = mime_bundle(read)
    assert bundle is not None
    assert (read.warnings, WARNING_KIND in bundle.plain) == ((), False)
    args = [
        *("read", "read", "--project", str(session.project.root), "--path", "data.dat"),
        *("--options", options.model_dump_json(), "--file-type", file_type, "--dry-run"),
    ]
    assert run_cli(app, args) == codes.OK
    assert WARNING_KIND not in capsys.readouterr().out
    step = _OBJECT.validate_json(_step(session, "data.dat", options, file_type).model_dump_json())
    file_tool_proposal(session, "read_read_commit", step)
    async with Client(build_server(project=session)) as client:
        view = await client.call_tool("read_read", {"step": step})
    assert view.structured_content is not None
    assert view.structured_content["warnings"] == []


_TABLE_DELIMITERS: Final[dict[str, Literal[",", "whitespace", "\t"]]] = {
    ",": ",",
    " ": "whitespace",
    "\t": "\t",
}
"""The separator a generator writes, and the `TableFormat` delimiter that reads it."""

_READ_ERRORS: Final = (ReadError, NonRectangularGridError, TableTooLargeError, ValueError)

_MATRIX_UNITS: Final = MatrixUnits(axis_unit="nm", delay_unit="ps", value_unit="mOD")


def _reads(raw: bytes, reader: str, separator: str = " ") -> bool:
    """Tell whether the real reader accepts the whole file, as the read step calls it.

    Args:
        raw (bytes): The file.
        reader (str): A format name of `READERS`.
        separator (str): For ``columns`` and ``long``, the cell separator of the file.

    Returns:
        bool: True if the reader returns without a refusal.
    """
    table = TableFormat(delimiter=_TABLE_DELIMITERS[separator])
    try:
        if reader == "columns":
            read_columns(
                raw,
                path="a.dat",
                options=ColumnsOptions(table=table, axis_unit="nm", value_unit="mOD"),
            )
        elif reader == "long":
            read_long(raw, path="a.dat", options=_long_options(table))
        elif reader == "kimopack_sia":
            read_kimopack_sia(raw, path="a.dat", options=TimeResolvedOptions(units=_MATRIX_UNITS))
        else:
            read_skultrafast(raw, path="a.dat", options=TimeResolvedOptions(units=_MATRIX_UNITS))
    except _READ_ERRORS:
        return False
    return True


def _long_options(table: TableFormat) -> LongOptions:
    return LongOptions(
        table=table,
        x_index=0,
        y_index=1,
        z_index=2,
        x_name="x",
        y_name="y",
        x_unit="1",
        y_unit="1",
        z_unit="1",
    )


def _others_accept(raw: bytes) -> list[str]:
    """List the readers other than ``columns`` that accept the whole file, in any delimiter.

    Returns:
        list[str]: Names of readers, with the delimiter of a long table.
    """
    found = [name for name in ("kimopack_sia", "skultrafast") if _reads(raw, name)]
    found += [f"long{s!r}" for s in _TABLE_DELIMITERS if _reads(raw, "long", s)]
    return found


NUMBER_FORMATS: Final[dict[str, Callable[[float], str]]] = {
    "repr": lambda v: repr(float(v)),
    "e18": lambda v: f"{v:.18e}",
    "g": lambda v: f"{v:g}",
    "f6": lambda v: f"{v:.6f}",
    "E": lambda v: f"{v:E}",
    "int": lambda v: str(round(v)),
}
"""Each way a writer writes a number: ``repr``, ``numpy.savetxt``, C ``printf``."""


def _values(seed: int, shape: tuple[int, ...], *, coarse: bool) -> np.ndarray:
    """Draw numbers: a few integers, so values and delays repeat, or a normal sample.

    Returns:
        np.ndarray: An array of the given shape.
    """
    rng = np.random.default_rng(seed)
    return rng.integers(-2, 3, size=shape).astype(float) if coarse else rng.normal(size=shape)


@st.composite
def _matrix_files(draw: st.DrawFn, reader: str) -> tuple[bytes, str]:
    """Draw a delay matrix written for ``reader``: any corner, axis and delays, any size.

    Returns:
        tuple[bytes, str]: The file and ``reader``.
    """
    points = draw(st.sampled_from([2, 3, 4, 6, 40, 800, 2700]))
    delays = draw(st.sampled_from([1, 2, 3, 5, 12]))
    coarse = draw(st.booleans())
    seed = draw(st.integers(0, 2**32 - 1))
    corner = draw(st.sampled_from(["", "0", "7100", "-1.5", "wl", "delay/nm"]))
    separator = "\t" if reader == "kimopack_sia" else draw(st.sampled_from([" ", "\t", "   "]))
    write = NUMBER_FORMATS[draw(st.sampled_from(sorted(NUMBER_FORMATS)))]
    axis = _values(seed, (points,), coarse=coarse) * 100 + 500
    body = _values(seed + 1, (delays, points + 1), coarse=coarse)
    lines = [separator.join([corner, *map(write, axis)])]
    lines += [separator.join(map(write, row)) for row in body]
    return ("\n".join(lines) + "\n").encode(), reader


@st.composite
def _table_files(draw: st.DrawFn) -> tuple[bytes, str, str]:
    """Draw a table of columns: a strictly rising axis and one to four value columns.

    Returns:
        tuple[bytes, str, str]: The file, ``"columns"`` and its separator.
    """
    rows = draw(st.sampled_from([2, 3, 40, 3000, 9000]))
    width = draw(st.integers(2, 5))
    separator = draw(st.sampled_from(sorted(_TABLE_DELIMITERS)))
    seed = draw(st.integers(0, 2**32 - 1))
    write = NUMBER_FORMATS[draw(st.sampled_from(sorted(NUMBER_FORMATS)))]
    coarse = draw(st.booleans())
    axis = np.cumsum(np.abs(_values(seed, (rows,), coarse=False)) + 0.5) + 7000
    body = _values(seed + 1, (rows, width - 1), coarse=coarse)
    lines = [
        separator.join([write(a), *map(write, row)]) for a, row in zip(axis, body, strict=True)
    ]
    return ("\n".join(lines) + "\n").encode(), "columns", separator


@st.composite
def _map_files(draw: st.DrawFn) -> tuple[bytes, str, str]:
    """Draw a long table: a full grid in nested loops or shuffled, with a spare column or not.

    Returns:
        tuple[bytes, str, str]: The file, ``"long"`` and its separator.
    """
    n_x = draw(st.sampled_from([2, 3, 7, 60, 3000]))
    n_y = draw(st.sampled_from([1, 2, 3, 4]))
    separator = draw(st.sampled_from(sorted(_TABLE_DELIMITERS)))
    write = NUMBER_FORMATS[draw(st.sampled_from(["repr", "e18", "g", "f6"]))]
    shape = draw(st.sampled_from(["x-fast", "y-fast", "shuffled"]))
    extra = draw(st.booleans())
    pairs = [(7000.0 + i, 0.5 * j) for j in range(n_y) for i in range(n_x)]
    if shape == "y-fast":
        pairs = sorted(pairs)
    if shape == "shuffled":
        pairs = [
            pairs[k]
            for k in np.random.default_rng(draw(st.integers(0, 99))).permutation(len(pairs))
        ]
    cells = [[write(a), write(b), write(a + b), *([write(1.0)] if extra else [])] for a, b in pairs]
    return ("\n".join(separator.join(row) for row in cells) + "\n").encode(), "long", separator


def _never_another(raw: bytes, own: str, separator: str) -> None:
    """Assert the property of one generated file.

    The file's own reader accepts it. Detection gives that format; or ``columns`` with the
    file's own format named in ``also``, each named format accepted by its reader (a file seen
    whole); or refuses. A file detected as ``columns`` with an empty ``also`` is accepted by no
    other reader.
    """
    assert _reads(raw, own, separator), "the generator wrote a file its own reader refuses"
    outcome = _outcome(raw)
    if isinstance(outcome, frozenset):
        return
    if isinstance(outcome, str):
        assert outcome == own
        if own == "columns":
            assert _others_accept(raw) == []
        return
    format_, also = outcome
    assert format_ == "columns"
    assert own in also or own == "columns"
    if len(raw) < HEAD_BYTES:
        assert all(any(_reads(raw, name, s) for s in _TABLE_DELIMITERS) for name in also)


@given(case=st.one_of(_matrix_files("kimopack_sia"), _matrix_files("skultrafast")))
@settings(max_examples=120, deadline=None)
def test_detection_property_a_matrix_is_itself_or_columns_naming_it_or_refused(
    case: tuple[bytes, str],
) -> None:
    """Sizes from two probe points and one delay to beyond the head; any corner and any order."""
    raw, own = case
    separator = "\t" if own == "kimopack_sia" else " "
    assume(_reads(raw, own, separator))
    _never_another(raw, own, separator)


@given(case=_table_files())
@settings(max_examples=80, deadline=None)
def test_detection_property_a_table_is_columns_or_refused(
    case: tuple[bytes, str, str],
) -> None:
    raw, own, separator = case
    _never_another(raw, own, separator)


@given(case=_map_files())
@settings(max_examples=80, deadline=None)
def test_detection_property_a_map_is_long_or_columns_naming_it_or_refused(
    case: tuple[bytes, str, str],
) -> None:
    raw, own, separator = case
    _never_another(raw, own, separator)
