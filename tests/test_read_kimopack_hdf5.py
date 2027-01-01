"""KiMoPack HDF5 project: a pandas fixed-layout frame read bit-exact, with its refusals.

The frames are synthetic, written in memory with h5py (no real KiMoPack file was seen). The
decoded-size cap is proved with a compressed frame: the file is small, the matrix is not.
The layout cases run the in-process frame read the HDF5 child runs (tests on synthetic
files may do that), composed as `read_kimopack_hdf5` composes it; the tests at the end
go through `read_kimopack_hdf5` and its child and check that both reads agree.
"""

import io
import struct
import sys
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from tests.read_fixtures import refusal
from tests.timeresolved_fixtures import AXIS, DELAYS, UNITS, VALUES, hdf5_frame

from spectrafit.reading import (
    Hdf5ExtraMissingError,
    Hdf5Limits,
    Hdf5ProcessError,
    Hdf5TooLargeError,
    KimopackHdf5Options,
    MatrixLimits,
    ReadError,
    file_hash,
    read_kimopack_hdf5,
)
from spectrafit.reading import hdf5 as entry
from spectrafit.reading._kimopack_hdf5 import KimopackRequest, _read_frame
from spectrafit.reading.columns import ColumnsRead, TableTooLargeError, check_table_size, source_of
from spectrafit.reading.timeresolved import matrix_signals

_PATH = "data/project.hdf5"
_OPTIONS = KimopackHdf5Options(units=UNITS)


def _read(raw: bytes, options: KimopackHdf5Options = _OPTIONS) -> ColumnsRead:
    """Read HDF5 bytes at the test path in this process, as the child reads them.

    Returns:
        ColumnsRead: The signals.
    """
    check_table_size(raw, options.limits.table(delimiter="\t"))
    source = source_of(raw, _PATH)
    request = KimopackRequest(
        limits=options.limits,
        key=options.key,
        transpose=options.transpose,
        max_read_bytes=options.max_read_bytes,
    )
    axis, delays, values = _read_frame(io.BytesIO(raw), request)
    return matrix_signals(axis, delays, values, source=source, units=options.units)


def _read_in_child(raw: bytes, options: KimopackHdf5Options = _OPTIONS) -> ColumnsRead:
    """Read HDF5 bytes at the test path through the library entry and its child.

    Returns:
        ColumnsRead: The signals.
    """
    return read_kimopack_hdf5(raw, path=_PATH, options=options)


def _check(
    read: ColumnsRead,
    raw: bytes,
    axis: np.ndarray = AXIS,
    delays: np.ndarray = DELAYS,
    values: np.ndarray = VALUES,
) -> None:
    """Assert that a read is the truth, exactly, with units, delay conditions and source."""
    assert len(read.signals) == len(delays)
    for signal, delay, row in zip(read.signals, delays, values, strict=True):
        assert np.array_equal(signal.axis, axis)
        assert np.array_equal(signal.values, row)
        assert (signal.axis_unit, signal.value_unit) == ("nm", "mOD")
        (condition,) = signal.conditions
        assert (condition.name, condition.value, condition.unit) == ("delay", float(delay), "ps")
        assert (signal.source.sha256, signal.source.path) == (file_hash(raw), _PATH)


def _edited(raw: bytes, edit: Callable[[h5py.File], None]) -> bytes:
    """Apply an edit to the HDF5 bytes of a frame.

    Returns:
        bytes: The edited file.
    """
    buffer = io.BytesIO(raw)
    with h5py.File(buffer, "a") as file:
        edit(file)
    return buffer.getvalue()


def test_reads_a_pandas_frame_exactly() -> None:
    raw = hdf5_frame(AXIS, DELAYS, VALUES)
    _check(_read(raw), raw)


def test_transposed_frame_other_key_and_other_dtypes() -> None:
    raw = hdf5_frame(DELAYS, AXIS, VALUES.T, key="ds_ori")
    options = KimopackHdf5Options(units=UNITS, key="ds_ori", transpose=True)
    _check(_read(raw, options), raw)
    narrow = hdf5_frame(AXIS.astype(np.float32), DELAYS.astype(np.int32), VALUES.astype(np.float32))
    read = _read(narrow)
    assert np.array_equal(read.signals[0].values, VALUES.astype(np.float32)[0].astype(np.float64))
    assert read.signals[0].conditions[0].value == -1.0


def test_a_non_square_frame_is_read_as_a_person_reads_the_dataframe() -> None:
    """Read the frame as pandas prints it, written down by hand and not computed by the reader.

             400.0  410.0  420.0
    -1.0       0.1    0.2    0.3
     0.5       1.1    1.2    1.3
     2.0       2.1    2.2    2.3
     5.0       3.1    3.2    3.3
    """
    rows = np.array([[0.1, 0.2, 0.3], [1.1, 1.2, 1.3], [2.1, 2.2, 2.3], [3.1, 3.2, 3.3]])
    raw = hdf5_frame([400.0, 410.0, 420.0], [-1.0, 0.5, 2.0, 5.0], rows)
    with h5py.File(io.BytesIO(raw), "r") as file:
        # pandas stores 3 columns by 4 rows transposed as (4, 3), pytables.py:3939-3943
        assert file["ds/block0_values"].shape == (4, 3)
        assert file["ds/block0_values"].attrs["transposed"]
    read = _read(raw)
    assert [s.conditions[0].value for s in read.signals] == [-1.0, 0.5, 2.0, 5.0]
    assert [list(s.axis) for s in read.signals] == [[400.0, 410.0, 420.0]] * 4
    assert [list(s.values) for s in read.signals] == [
        [0.1, 0.2, 0.3],
        [1.1, 1.2, 1.3],
        [2.1, 2.2, 2.3],
        [3.1, 3.2, 3.3],
    ]


def test_a_square_frame_is_not_read_transposed() -> None:
    """Read a three by three frame; a read the wrong way round gives [0, 3, 6].

          10  20  30
    0.0    0   1   2
    1.0    3   4   5
    2.0    6   7   8
    """
    rows = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
    raw = hdf5_frame([10.0, 20.0, 30.0], [0.0, 1.0, 2.0], rows)
    read = _read(raw)
    assert [list(s.values) for s in read.signals] == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    assert [list(s.axis) for s in read.signals] == [[10.0, 20.0, 30.0]] * 3
    swapped = _read(raw, KimopackHdf5Options(units=UNITS, transpose=True))
    assert [s.conditions[0].value for s in swapped.signals] == [10.0, 20.0, 30.0]
    assert [list(s.axis) for s in swapped.signals] == [[0.0, 1.0, 2.0]] * 3
    assert [list(s.values) for s in swapped.signals] == [[0, 3, 6], [1, 4, 7], [2, 5, 8]]


def test_values_stored_without_the_transposed_flag_are_read_as_pandas_reads_them() -> None:
    """``read_array`` (pandas/io/pytables.py:3681, 3717) transposes only when the flag is set."""
    rows = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    raw = hdf5_frame([10.0, 20.0, 30.0], [0.0, 1.0], rows, stored="untransposed")
    assert [list(s.values) for s in _read(raw).signals] == [[0, 1, 2], [3, 4, 5]]
    with h5py.File(io.BytesIO(raw), "r") as file:
        assert file["ds/block0_values"].shape == (3, 2)
        assert not file["ds/block0_values"].attrs["transposed"]


@given(
    axis=st.lists(st.floats(-1e9, 1e9), min_size=2, max_size=5, unique=True),
    delays=st.lists(st.floats(-1e9, 1e9), min_size=1, max_size=4, unique=True),
    data=st.data(),
)
def test_round_trip_is_exact_for_any_frame(
    *, axis: list[float], delays: list[float], data: st.DataObject
) -> None:
    values = np.array([[data.draw(st.floats(-1e300, 1e300)) for _ in axis] for _ in delays])
    raw = hdf5_frame(axis, delays, values)
    _check(_read(raw), raw, np.array(axis), np.array(delays), values)


def test_names_the_members_when_the_key_is_missing() -> None:
    problem, step = refusal(lambda: _read(hdf5_frame(AXIS, DELAYS, VALUES, key="ds_ori")))
    assert "no data frame group 'ds'; its members: ds_ori" in problem
    assert "key option" in step


@pytest.mark.parametrize("raw", [b"", b"not hdf5 at all", b"\x89HDF\r\n\x1a\n" + bytes(64)])
def test_bytes_that_are_no_hdf5_are_refused(raw: bytes) -> None:
    problem, _ = refusal(lambda: _read(raw))
    assert "not HDF5" in problem


def test_hdf4_is_refused_by_name() -> None:
    problem, _ = refusal(lambda: _read(b"\x0e\x03\x13\x01" + bytes(64)))
    assert "HDF4" in problem


def test_without_h5py_the_typed_extra_error() -> None:
    raw = hdf5_frame(AXIS, DELAYS, VALUES)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "h5py", None)
        with pytest.raises(Hdf5ExtraMissingError):
            _read(raw)


def test_byte_cap_comes_before_opening() -> None:
    raw = hdf5_frame(AXIS, DELAYS, VALUES)
    options = KimopackHdf5Options(units=UNITS, limits=MatrixLimits(max_bytes=len(raw) - 1))
    with pytest.raises(TableTooLargeError) as caught:
        read_kimopack_hdf5(raw, path="/not/portable", options=options)
    assert f"the file has {len(raw)} bytes, over max_bytes={len(raw) - 1}" in caught.value.problem
    exact = KimopackHdf5Options(units=UNITS, limits=MatrixLimits(max_bytes=len(raw)))
    assert len(_read(raw, exact).signals) == DELAYS.size


@pytest.mark.parametrize("option", ["max_signals", "max_rows"])
def test_delay_caps_count_the_axis_line_like_the_text_layout(option: str) -> None:
    raw = hdf5_frame(AXIS, DELAYS, VALUES)
    refused = KimopackHdf5Options(units=UNITS, limits=MatrixLimits(**{option: DELAYS.size}))
    with pytest.raises(TableTooLargeError) as caught:
        _read(raw, refused)
    assert f"the frame has 5 delays and the axis line, over {option}=5" in caught.value.problem
    limits = MatrixLimits(**{option: DELAYS.size + 1})
    assert len(_read(raw, KimopackHdf5Options(units=UNITS, limits=limits)).signals) == DELAYS.size


def test_decoded_size_is_capped_before_a_compressed_frame_is_read() -> None:
    size = 400
    ramp = np.arange(size, dtype=float)
    raw = hdf5_frame(ramp, ramp, np.zeros((size, size)), stored="packed")
    assert len(raw) < size * size
    decoded = size * size * 8
    assert len(raw) + 1 < decoded
    options = KimopackHdf5Options(units=UNITS, limits=MatrixLimits(max_bytes=len(raw) + 1))
    with pytest.raises(TableTooLargeError) as caught:
        _read(raw, options)
    head = f"the frame has {size} by {size} cells ({decoded} bytes decoded)"
    assert head in caught.value.problem
    assert len(_read(raw).signals) == size


def test_decoded_size_cap_is_exact() -> None:
    """A compressed 300 by 300 frame decodes to 720000 bytes: that is read, one less is refused."""
    size = 300
    ramp = np.arange(float(size))
    raw = hdf5_frame(ramp, ramp, np.zeros((size, size)), stored="packed")
    decoded = size * size * 8
    assert len(raw) < decoded
    at = KimopackHdf5Options(units=UNITS, limits=MatrixLimits(max_bytes=decoded))
    assert len(_read(raw, at).signals) == size
    below = KimopackHdf5Options(units=UNITS, limits=MatrixLimits(max_bytes=decoded - 1))
    with pytest.raises(TableTooLargeError, match=f"{decoded} bytes decoded"):
        _read(raw, below)


@pytest.mark.parametrize(
    ("transpose", "option", "counted"),
    [(False, "max_rows", 5), (True, "max_rows", 4), (True, "max_signals", 5)],
)
def test_row_cap_counts_what_the_text_layout_counts_with_and_without_transpose(
    *, transpose: bool, option: str, counted: int
) -> None:
    """Delays down: the rows are the delays; delays across: the rows are the axis points."""
    raw = hdf5_frame(AXIS, DELAYS, VALUES) if not transpose else hdf5_frame(DELAYS, AXIS, VALUES.T)
    refused = KimopackHdf5Options(
        units=UNITS, transpose=transpose, limits=MatrixLimits(**{option: counted})
    )
    with pytest.raises(TableTooLargeError, match=f"over {option}={counted} "):
        _read(raw, refused)
    allowed = KimopackHdf5Options(
        units=UNITS, transpose=transpose, limits=MatrixLimits(**{option: counted + 1})
    )
    assert len(_read(raw, allowed).signals) == DELAYS.size


def _drop(name: str) -> Callable[[h5py.File], None]:
    """Make an edit that deletes a dataset of the frame.

    Returns:
        Callable[[h5py.File], None]: The edit.
    """

    def edit(file: h5py.File) -> None:
        del file[f"ds/{name}"]

    return edit


def _replace(file: h5py.File, name: str, data: list[float] | list[str]) -> None:
    """Replace (or add) a dataset of the frame, without the attributes pandas writes."""
    if name in file["ds"]:
        del file[f"ds/{name}"]
    file["ds"].create_dataset(name, data=data)


def _attribute(node: str, name: str, value: np.generic) -> Callable[[h5py.File], None]:
    """Make an edit that sets an attribute of the group or a dataset of the frame.

    Returns:
        Callable[[h5py.File], None]: The edit.
    """

    def edit(file: h5py.File) -> None:
        file[node].attrs[name] = value

    return edit


def _two_dimensional_axis(file: h5py.File) -> None:
    """Replace the index of the frame by a dataset with two dimensions."""
    del file["ds/axis1"]
    file["ds"].create_dataset("axis1", data=np.array([[1.0, 2.0, 3.0]]))


_BAD_FRAMES: dict[str, tuple[Callable[[h5py.File], None], str]] = {
    "no values": (_drop("block0_values"), "no dataset 'block0_values'"),
    "no items": (_drop("block0_items"), "no dataset 'block0_items'"),
    "shape mismatch": (lambda f: _replace(f, "axis0", [1.0, 2.0]), "does not fit"),
    "text values": (lambda f: _replace(f, "block0_values", ["a"]), "does not hold numbers"),
    "second block": (_attribute("ds", "nblocks", np.int64(2)), "attribute nblocks is 2, not 1"),
    "three dimensions": (_attribute("ds", "ndim", np.int64(3)), "attribute ndim is 3, not 2"),
    "a series": (
        _attribute("ds", "pandas_type", np.bytes_("series")),
        "attribute pandas_type is 'series'",
    ),
    "no type": (
        lambda f: f["ds"].attrs.__delitem__("pandas_type"),
        "attribute pandas_type is None",
    ),
    "a multi index": (
        _attribute("ds", "axis1_variety", np.bytes_("multi")),
        "attribute axis1_variety is 'multi'",
    ),
    "dates as index": (
        _attribute("ds/axis1", "kind", np.bytes_("datetime64[ns]")),
        "holds 'datetime64[ns]', not floats or integers",
    ),
    "an index with a unit": (
        _attribute("ds/axis1", "value_type", np.bytes_("datetime64[ns]")),
        "has the attribute value_type",
    ),
    "an empty block": (
        _attribute("ds/block0_values", "shape", np.int64(3)),
        "has the attribute shape",
    ),
    "a flag that is no boolean": (
        _attribute("ds/block0_values", "transposed", np.bytes_("yes")),
        "is not a boolean",
    ),
    "a float where a count belongs": (
        _attribute("ds", "nblocks", np.float64(1.0)),
        "attribute nblocks is None, not 1",
    ),
    "a two-dimensional axis": (
        _two_dimensional_axis,
        "the axes are not one-dimensional or the block is not two-dimensional",
    ),
    "columns in another order": (
        lambda f: f["ds/block0_items"].write_direct(np.ascontiguousarray(AXIS[::-1])),
        "block0_items is not axis0 in order",
    ),
    "values stored the other way": (
        _attribute("ds/block0_values", "transposed", np.False_),
        "(transposed=False) does not fit",
    ),
}


@pytest.mark.parametrize("case", sorted(_BAD_FRAMES))
def test_a_frame_that_is_not_pandas_fixed_layout_of_one_block_is_refused(case: str) -> None:
    edit, text = _BAD_FRAMES[case]
    problem, _ = refusal(lambda: _read(_edited(hdf5_frame(AXIS, DELAYS, VALUES), edit)))
    assert text in problem


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_value_that_is_not_finite_is_refused(bad: float) -> None:
    values = VALUES.copy()
    values[1, 2] = bad
    problem, _ = refusal(lambda: _read(hdf5_frame(AXIS, DELAYS, values)))
    assert "does not make a valid signal" in problem


def test_a_link_out_of_the_file_is_never_followed(tmp_path: Path) -> None:
    elsewhere = tmp_path / "other.h5"
    elsewhere.write_bytes(hdf5_frame(AXIS, DELAYS, VALUES))

    def external(file: h5py.File) -> None:
        del file["ds"]
        file["ds"] = h5py.ExternalLink(str(elsewhere), "/ds")

    def soft(file: h5py.File) -> None:
        file["alias"] = h5py.SoftLink("/ds")

    raw = hdf5_frame(AXIS, DELAYS, VALUES)
    problem, _ = refusal(lambda: _read(_edited(raw, external)))
    assert "no data frame group 'ds'" in problem
    options = KimopackHdf5Options(units=UNITS, key="alias")
    problem, step = refusal(lambda: _read(_edited(raw, soft), options))
    assert "no data frame group 'alias'" in problem
    assert "never followed" in step


def test_a_dataset_stored_in_another_file_is_never_read(tmp_path: Path) -> None:
    sidecar = tmp_path / "values.bin"
    sidecar.write_bytes(VALUES.T.tobytes())

    def external(file: h5py.File) -> None:
        _drop("block0_values")(file)
        file["ds"].create_dataset(
            "block0_values", shape=(4, 5), dtype="f8", external=[(str(sidecar), 0, VALUES.nbytes)]
        )

    def virtual(file: h5py.File) -> None:
        _drop("block0_values")(file)
        layout = h5py.VirtualLayout(shape=(4, 5), dtype="f8")
        layout[:] = h5py.VirtualSource(str(sidecar), "other", shape=(4, 5))
        file["ds"].create_virtual_dataset("block0_values", layout)

    raw = hdf5_frame(AXIS, DELAYS, VALUES)
    for edit in (external, virtual):
        problem, step = refusal(lambda edit=edit: _read(_edited(raw, edit)))
        assert "no dataset 'block0_values' stored in this file" in problem
        assert "never read" in step


def test_the_child_reads_what_the_in_process_read_reads() -> None:
    """The library entry reads in the child, bit for bit as the in-process read."""
    raw = hdf5_frame(AXIS, DELAYS, VALUES)
    _check(_read_in_child(raw), raw)
    swapped = KimopackHdf5Options(units=UNITS, transpose=True)
    rows = np.arange(6.0).reshape(2, 3)
    square = hdf5_frame([10.0, 20.0, 30.0], [0.0, 1.0], rows)
    for options in (_OPTIONS, swapped):
        child, here = _read_in_child(square, options), _read(square, options)
        assert [s.model_dump() for s in child.signals] == [s.model_dump() for s in here.signals]


def test_refusals_cross_the_child_as_their_own_classes() -> None:
    """A cap is `TableTooLargeError`, a missing group `ReadError`, both with the child's text."""
    size = 300
    ramp = np.arange(float(size))
    packed = hdf5_frame(ramp, ramp, np.zeros((size, size)), stored="packed")
    decoded = size * size * 8
    below = KimopackHdf5Options(units=UNITS, limits=MatrixLimits(max_bytes=decoded - 1))
    with pytest.raises(TableTooLargeError, match=f"{decoded} bytes decoded"):
        _read_in_child(packed, below)
    other_key = hdf5_frame(AXIS, DELAYS, VALUES, key="ds_ori")
    with pytest.raises(ReadError, match="no data frame group 'ds'; its members: ds_ori"):
        _read_in_child(other_key)
    with pytest.raises(ReadError, match="not portable"):
        read_kimopack_hdf5(other_key, path="/not/portable", options=_OPTIONS)


def test_the_child_limits_are_the_options_process_limits() -> None:
    """``options.process`` reaches `open_hdf5`: a file over its byte cap starts no child."""
    raw = hdf5_frame(AXIS, DELAYS, VALUES)
    options = KimopackHdf5Options(units=UNITS, process=Hdf5Limits(max_bytes=len(raw) - 1))
    with pytest.raises(Hdf5TooLargeError, match=f"the file has {len(raw)} bytes"):
        _read_in_child(raw, options)


def _rechunked(raw: bytes, chunks: tuple[int, int]) -> bytes:
    """Store ``ds/block0_values`` again with chunks larger than its shape, attributes kept.

    Returns:
        bytes: The changed file.
    """
    buffer = io.BytesIO(raw)
    with h5py.File(buffer, "r+") as file:
        old = file["ds/block0_values"]
        data, attrs = old[()], dict(old.attrs)
        del file["ds/block0_values"]
        new = file["ds"].create_dataset(
            "block0_values", data=data, chunks=chunks, maxshape=(None, None)
        )
        new.attrs.update(attrs)
    return buffer.getvalue()


@pytest.mark.parametrize("read", [_read, _read_in_child])
def test_a_chunk_over_max_read_bytes_is_refused_before_it_is_decoded(
    read: Callable[[bytes, KimopackHdf5Options], ColumnsRead],
) -> None:
    """The cap counts the chunk bytes decompressed, not the shape of the frame."""
    raw = _rechunked(hdf5_frame(AXIS, DELAYS, VALUES), (64, 64))
    chunk = 64 * 64 * 8
    small = KimopackHdf5Options(units=UNITS, max_read_bytes=chunk - 1)
    with pytest.raises(Hdf5TooLargeError, match=f"decompresses {chunk} bytes"):
        read(raw, small)
    _check(read(raw, KimopackHdf5Options(units=UNITS, max_read_bytes=chunk)), raw)


def test_a_child_that_claims_a_frame_over_the_caps_is_killed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller checks the counts of the child's header against the caps again."""
    header = b'{"status":"kimopack","kimopack":{"delays":3,"axis_points":2}}'
    arrays = [bytes(16), bytes(24), bytes(48)]
    frames = b"".join(struct.pack("<Q", len(a)) + a for a in [header, *arrays])
    code = (
        "import struct, sys, time\n"
        "w = lambda b: (sys.stdout.buffer.write(b), sys.stdout.buffer.flush())\n"
        "r = sys.stdin.buffer.read\n"
        "f = lambda: r(struct.unpack('<Q', r(8))[0])\n"
        "reply = lambda b: w(struct.pack('<Q', len(b)) + b)\n"
        'f(); reply(b\'{"status":"ready"}\')\n'
        'f(); reply(b\'{"status":"loaded"}\')\n'
        f"f(); w({frames!r})\ntime.sleep(60)\n"
    )
    monkeypatch.setattr(entry, "_CHILD_ARGV", (sys.executable, "-I", "-c", code))
    raw = hdf5_frame(AXIS, DELAYS, VALUES)
    options = KimopackHdf5Options(units=UNITS, limits=MatrixLimits(max_signals=3))
    with pytest.raises(Hdf5ProcessError) as raised:
        _read_in_child(raw, options)
    assert raised.value.cause == "protocol"
    assert "without a valid frame (its counts are over the caps)" in raised.value.problem
    fitting = KimopackHdf5Options(units=UNITS, limits=MatrixLimits(max_signals=4))
    read = _read_in_child(raw, fitting)
    assert [list(s.values) for s in read.signals] == [[0.0, 0.0]] * 3


def test_values_stored_with_no_transposed_attribute_at_all_are_read_untransposed() -> None:
    rows = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    raw = hdf5_frame([10.0, 20.0, 30.0], [0.0, 1.0], rows, stored="untransposed")
    bare = _edited(raw, lambda f: f["ds/block0_values"].attrs.__delitem__("transposed"))
    assert [list(s.values) for s in _read(bare).signals] == [[0, 1, 2], [3, 4, 5]]
