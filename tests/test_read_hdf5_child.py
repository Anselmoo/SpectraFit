"""`open_hdf5`: HDF5/NeXus read in a child process with deadline and limits.

Stub children (``-c`` code) test the transport.
"""

import gc
import hashlib
import io
import os
import subprocess
import sys
import time
import zlib
from typing import Final

import h5py
import numpy as np
import pytest
from pydantic import BaseModel, Field, ValidationError
from tests.timeresolved_fixtures import AXIS, DELAYS, VALUES, hdf5_frame

import spectrafit.reading
from spectrafit.project import content_hash
from spectrafit.reading import (
    ExplainOptions,
    Hdf5Limits,
    Hdf5ProcessError,
    Hdf5TooLargeError,
    HyperslabOptions,
    Index,
    MatrixLimits,
    ReadError,
    Span,
    nexus,
    open_hdf5,
)
from spectrafit.reading import _hdf5_child as child
from spectrafit.reading import hdf5 as entry
from spectrafit.reading._kimopack_hdf5 import KimopackRequest
from spectrafit.reading.columns import TableTooLargeError
from spectrafit.reading.nexus import Hdf5ExtraMissingError, _data_explain, _read_hyperslab

_PATH: Final = "data/scan.nxs"
_SLACK_S: Final = 2.0
_FAST: Final = Hdf5Limits(deadline_s=2.0)
_SIGNAL: Final = HyperslabOptions(
    dataset="/entry/data/counts", selection=(Index(at=1), Span()), value_unit="1"
)


def _nexus() -> bytes:
    """Build a small NeXus file: a chunked gzip signal (4 x 16) with an energy axis.

    Returns:
        bytes: The file.
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        data = file.create_group("entry/data")
        data.attrs.update({"NX_class": "NXdata", "signal": "counts", "axes": [".", "energy"]})
        data.create_dataset("energy", data=np.linspace(7100.0, 7115.0, 16)).attrs["units"] = "eV"
        counts = np.arange(64.0).reshape(4, 16)
        data.create_dataset("counts", data=counts, chunks=(1, 16), compression="gzip")
    return buffer.getvalue()


def _bomb(points: int) -> bytes:
    """Build one gzip chunk of ``points`` zero float64 without holding them in memory.

    Returns:
        bytes: A file of a few MiB that decompresses to ``8 * points`` bytes.
    """
    compressor = zlib.compressobj(9)
    block = bytes(2**20)
    parts = [compressor.compress(block) for _ in range(points * 8 // len(block))]
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        dataset = file.create_dataset(
            "y", shape=(points,), dtype="<f8", chunks=(points,), compression="gzip"
        )
        dataset.id.write_direct_chunk((0,), b"".join([*parts, compressor.flush()]))
    return buffer.getvalue()


def _gone(pid: int | None, within: float) -> bool:
    """Wait until a process id names no process.

    Returns:
        bool: True once ``os.kill(pid, 0)`` finds no process, False after ``within`` seconds.
    """
    assert pid is not None
    end = time.monotonic() + within
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() > end:
            return False
        time.sleep(0.05)


def test_explain_and_a_hyperslab_in_the_child_equal_the_in_process_reads() -> None:
    """Same tree and signal as in process, each result with the parent's hash."""
    raw = _nexus()
    digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    with open_hdf5(raw, path=_PATH) as handle:
        explained = handle.data_explain()
        signal_read = handle.read_hyperslab(_SIGNAL)
        pid = handle.pid
    assert explained.sha256 == digest
    assert signal_read.source.sha256 == digest
    assert explained.model_copy(update={"sha256": None}) == _data_explain(io.BytesIO(raw))
    in_process = _read_hyperslab(io.BytesIO(raw), path=_PATH, options=_SIGNAL)
    assert content_hash(signal_read) == content_hash(in_process)
    np.testing.assert_array_equal(signal_read.values, np.arange(16.0, 32.0))
    assert _gone(pid, 0.0)


def test_a_collected_handle_kills_its_child_and_a_refusal_keeps_it() -> None:
    """A typed refusal leaves the child serving; dropping the handle kills it."""
    handle = open_hdf5(_nexus(), path=_PATH)
    pid = handle.pid
    with pytest.raises(ReadError):
        handle.read_hyperslab(
            HyperslabOptions(dataset="/nope", selection=(Span(),), value_unit="1")
        )
    assert handle.data_explain().signals
    del handle
    gc.collect()
    assert _gone(pid, _SLACK_S)


def test_the_read_unit_exports_no_in_process_opener_and_the_caller_never_imports_h5py() -> None:
    """Only `open_hdf5` opens a file; libhdf5 stays out of the calling process."""
    assert {"data_explain", "read_hyperslab"}.isdisjoint(spectrafit.reading.__all__)
    code = (
        "import sys\n"
        "from spectrafit.reading import ReadError, open_hdf5\n"
        "try:\n"
        "    open_hdf5(sys.stdin.buffer.read(), path='f.h5').data_explain()\n"
        "except ReadError:\n"
        "    pass\n"
        "sys.exit(int('h5py' in sys.modules))\n"
    )
    raw = _nexus()
    done = subprocess.run(  # noqa: S603  # fixed argv, the interpreter running the tests
        [sys.executable, "-I", "-c", code], input=raw, capture_output=True, check=False
    )
    assert done.returncode == 0, done.stderr.decode()


@pytest.mark.parametrize(
    ("stub", "cause"),
    [
        ("pass", "deadline"),
        ("r(8 + 2**20); w(struct.pack('<Q', 2**40))", "protocol"),
        ("r(8 + 2**20); w(struct.pack('<Q', 4) + b'nope')", "protocol"),
    ],
)
def test_a_child_that_breaks_the_transport_is_killed_with_a_typed_refusal(
    monkeypatch: pytest.MonkeyPatch, stub: str, cause: str
) -> None:
    """A child that never reads 1 MiB, or sends a bad frame, is cut off."""
    ready = b'{"status":"ready"}'
    code = (
        "import struct, sys, time\n"
        "w = lambda b: (sys.stdout.buffer.write(b), sys.stdout.buffer.flush())\n"
        "r = sys.stdin.buffer.read\n"
        "r(struct.unpack('<Q', r(8))[0])\n"
        f"w(struct.pack('<Q', {len(ready)}) + {ready!r})\n{stub}\ntime.sleep(60)\n"
    )
    monkeypatch.setattr(entry, "_CHILD_ARGV", (sys.executable, "-I", "-c", code))
    started = time.monotonic()
    with pytest.raises(Hdf5ProcessError) as raised:
        open_hdf5(bytes(2**20), path=_PATH, limits=Hdf5Limits(deadline_s=1.0))
    assert time.monotonic() - started < 1.0 + _SLACK_S
    assert raised.value.cause == cause
    assert ("1 s" if cause == "deadline" else "sent") in raised.value.problem


@pytest.mark.skipif(sys.platform == "win32", reason="no memory limit on Windows")
def test_a_decompression_bomb_over_the_memory_limit_kills_the_child() -> None:
    """A decompression bomb: 1 GiB from one gzip chunk, cap raised, 256 MiB limit -> memory."""
    raw = _bomb(2**27)
    limits = Hdf5Limits(memory_bytes=256 * 2**20)
    options = HyperslabOptions(
        dataset="/y",
        selection=(Span(stop=2),),
        max_read_bytes=nexus.MAX_HDF5_READ_BYTES_CEILING,
        value_unit="1",
    )
    with (
        open_hdf5(raw, path=_PATH, limits=limits) as handle,
        pytest.raises(Hdf5ProcessError) as raised,
    ):
        handle.read_hyperslab(options)
    assert raised.value.cause == "memory"
    assert str(len(raw) + 256 * 2**20) in raised.value.problem


def test_the_default_decompression_cap_refuses_the_bomb_before_reading() -> None:
    """1 GiB of chunk for 2 points is over `MAX_HDF5_READ_BYTES`; the child lives on."""
    with open_hdf5(_bomb(2**27), path=_PATH) as handle:
        with pytest.raises(Hdf5TooLargeError, match="max_read_bytes"):
            handle.read_hyperslab(
                HyperslabOptions(dataset="/y", selection=(Span(stop=2),), value_unit="1")
            )
        assert handle.data_explain().nodes


@pytest.mark.parametrize(
    ("chunks", "span", "touched"),
    [
        ((1, 16), Span(), 128),
        (None, Span(start=2, stop=6), 32),
        ((1, 4), Span(step=4), 128),
        ((1, 4), Span(step=2), 128),
        ((1, 4), Span(stop=5), 64),
    ],
)
def test_the_decompression_cap_admits_its_limit_and_refuses_one_byte_less(
    chunks: tuple[int, int] | None, span: Span, touched: int
) -> None:
    """Whole chunks touched times their bytes (contiguous: the points) is what the cap counts."""
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.create_dataset("y", data=np.arange(64.0).reshape(4, 16), chunks=chunks)
    options = HyperslabOptions(
        dataset="/y", selection=(Index(at=0), span), max_read_bytes=touched, value_unit="1"
    )
    _read_hyperslab(buffer, path=_PATH, options=options)
    less = options.model_copy(update={"max_read_bytes": touched - 1})
    with pytest.raises(Hdf5TooLargeError, match="max_read_bytes"):
        _read_hyperslab(buffer, path=_PATH, options=less)


@pytest.mark.parametrize(("value", "size"), [(np.arange(16.0), 128), ("x" * 5000, 5000)])
def test_the_attribute_cap_admits_its_limit_and_refuses_one_byte_less(
    value: np.ndarray | str, size: int
) -> None:
    """A fixed-size attribute is checked before its read, a variable-length one after it."""
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.attrs["a"] = value
    assert _data_explain(buffer, max_attribute_bytes=size).nodes
    with pytest.raises(Hdf5TooLargeError, match="max_attribute_bytes"):
        _data_explain(buffer, max_attribute_bytes=size - 1)


_BASE: Final = {"dataset": "/y", "selection": (Span(),)}


@pytest.mark.parametrize(
    ("model", "field", "ceiling", "base"),
    [
        (HyperslabOptions, "max_points", nexus.MAX_HDF5_POINTS_CEILING, _BASE),
        (HyperslabOptions, "max_bytes", nexus.MAX_HDF5_BYTES_CEILING, _BASE),
        (HyperslabOptions, "max_read_bytes", nexus.MAX_HDF5_READ_BYTES_CEILING, _BASE),
        (ExplainOptions, "max_nodes", nexus.MAX_HDF5_NODES_CEILING, {}),
        (ExplainOptions, "max_attribute_bytes", nexus.MAX_HDF5_ATTRIBUTE_BYTES_CEILING, {}),
        (Hdf5Limits, "max_bytes", nexus.MAX_HDF5_BYTES_CEILING, {}),
        (Hdf5Limits, "deadline_s", entry.HDF5_DEADLINE_CEILING_S, {}),
        (Hdf5Limits, "start_s", entry.HDF5_START_CEILING_S, {}),
        (Hdf5Limits, "memory_bytes", entry.HDF5_MEMORY_CEILING_BYTES, {}),
    ],
)
def test_every_override_admits_its_ceiling_and_refuses_one_more(
    model: type[BaseModel], field: str, ceiling: float, base: dict[str, str | tuple[Span, ...]]
) -> None:
    """Each cap an override sets is bounded by a named ceiling."""
    model.model_validate({**base, field: ceiling})
    with pytest.raises(ValidationError):
        model.model_validate({**base, field: ceiling + 1})


def _replies(
    raw: bytes, request: child.ChildRequest, memory_bytes: int = 0
) -> tuple[child.ChildReply, list[np.ndarray]]:
    """Answer one request in this process and decode the frames as the parent does.

    Returns:
        tuple[child.ChildReply, list[np.ndarray]]: The reply and the little-endian float64 arrays.
    """
    reply, *arrays = child.answer(io.BytesIO(raw), request, memory_bytes)
    decoded = [np.frombuffer(a, dtype="<f8") for a in arrays]
    return child.ChildReply.model_validate_json(reply), decoded


def test_the_child_answers_a_hyperslab_with_the_bytes_of_the_axis_and_values() -> None:
    """The arrays follow the header as little-endian float64, whatever the stored type."""
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        data = file.create_group("entry/data")
        data.attrs.update({"NX_class": "NXdata", "signal": "counts", "axes": [".", "energy"]})
        energy = data.create_dataset("energy", data=np.arange(7100, 7104, dtype=">i4"))
        energy.attrs["units"] = "eV"
        data.create_dataset("counts", data=np.arange(8, dtype=">i2").reshape(2, 4))
    # the parent checked the file against its own cap; the child must not apply the caller's again
    request = child.ChildRequest(slab=_SIGNAL.model_copy(update={"max_bytes": 1}))
    reply, (axis, values) = _replies(buffer.getvalue(), request)
    assert (reply.status, reply.slab is not None and reply.slab.points) == ("slab", 4)
    np.testing.assert_array_equal(axis, [7100.0, 7101.0, 7102.0, 7103.0])
    np.testing.assert_array_equal(values, [4.0, 5.0, 6.0, 7.0])


def test_the_child_answers_a_kimopack_frame_with_three_arrays() -> None:
    """Axis, delays and the matrix (delays by axis points), with their counts in the header."""
    limits = MatrixLimits()
    request = child.ChildRequest(kimopack=KimopackRequest(limits=limits, key="ds", transpose=False))
    reply, (axis, delays, values) = _replies(hdf5_frame(AXIS, DELAYS, VALUES), request)
    assert reply.status == "kimopack"
    assert reply.kimopack is not None
    assert (reply.kimopack.delays, reply.kimopack.axis_points) == (len(DELAYS), len(AXIS))
    np.testing.assert_array_equal(axis, AXIS)
    np.testing.assert_array_equal(delays, DELAYS)
    np.testing.assert_array_equal(values.reshape(len(DELAYS), len(AXIS)), VALUES)


@pytest.mark.parametrize(
    "request_",
    [
        child.ChildRequest(slab=_SIGNAL),
        child.ChildRequest(
            kimopack=KimopackRequest(limits=MatrixLimits(), key="ds", transpose=False)
        ),
    ],
    ids=["slab", "kimopack"],
)
def test_a_read_over_the_memory_budget_is_a_memory_breach(request_: child.ChildRequest) -> None:
    """The budget reaches the reader: the child ends with a memory breach, not with data."""
    raw = hdf5_frame(AXIS, DELAYS, VALUES) if request_.kimopack is not None else _nexus()
    with pytest.raises(MemoryError):
        child.answer(io.BytesIO(raw), request_, 1)


def test_the_explain_request_keeps_its_caps_and_takes_the_defaults_without_options() -> None:
    """Custom caps reach the reader; a request without options explains with the defaults."""
    raw = _nexus()
    options = ExplainOptions(max_nodes=50, preview_points=2)
    reply, arrays = _replies(raw, child.ChildRequest(explain=options))
    assert (reply.status, arrays) == ("explained", [])
    assert reply.explain == _data_explain(io.BytesIO(raw), max_nodes=50, preview_points=2)
    assert reply.explain != _data_explain(io.BytesIO(raw))
    assert _replies(raw, child.ChildRequest())[0].explain == _data_explain(io.BytesIO(raw))


@pytest.mark.parametrize(
    ("options", "word"),
    [
        (ExplainOptions(max_nodes=1), "node"),
        (ExplainOptions(max_attributes=1), "attribute"),
        (ExplainOptions(max_attribute_bytes=1), "attribute"),
    ],
    ids=["nodes", "attributes", "attribute-bytes"],
)
def test_each_explain_cap_refuses_in_the_child(options: ExplainOptions, word: str) -> None:
    """A tree over any cap is a ``too_large`` reply naming what was over it."""
    reply, _ = _replies(_nexus(), child.ChildRequest(explain=options))
    assert (reply.status, reply.refusal) == ("refused", "too_large")
    assert word in reply.problem


def test_the_child_does_not_apply_the_default_file_cap_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller may raise the file cap over the default; the parent checked it at the open."""
    seen: list[int] = []
    real = _data_explain

    def spy(stream: io.BytesIO, **caps: int) -> nexus.Hdf5Explain:
        seen.append(caps["max_bytes"])
        return real(stream, **caps)

    monkeypatch.setattr(child, "_data_explain", spy)
    _replies(_nexus(), child.ChildRequest())
    assert seen == [nexus.MAX_HDF5_BYTES_CEILING]


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (ReadError("the file is damaged", "export it again"), "read"),
        (Hdf5TooLargeError("the dataset is too large", "raise the cap"), "too_large"),
        (TableTooLargeError("the frame has too many rows", "cut it"), "table_too_large"),
        (Hdf5ExtraMissingError("h5py is missing", "install the extra"), "extra_missing"),
    ],
    ids=["read", "too-large", "table-too-large", "extra-missing"],
)
def test_each_typed_refusal_keeps_its_class_and_its_text(error: child.Refusal, kind: str) -> None:
    """The parent rebuilds the error from the kind, the problem and the next step."""
    reply = child._refusal(error)  # noqa: SLF001  # the child's mapping of one error
    assert (reply.status, reply.refusal) == ("refused", kind)
    assert (reply.problem, reply.next_step) == (error.problem, error.next_step)
    assert reply.refusal is not None
    assert entry._REFUSALS[reply.refusal] is type(error)  # noqa: SLF001  # the parent's side


@pytest.mark.parametrize("length", [child.MAX_REPLY_TEXT - 1, child.MAX_REPLY_TEXT])
def test_a_refusal_text_up_to_the_limit_is_sent_whole(length: int) -> None:
    """Only a text over the limit is shortened."""
    text = "x" * length
    assert child._refusal(ReadError(text, "y")).problem == text  # noqa: SLF001  # one reply


def test_a_longer_refusal_text_is_shortened_and_says_how_long_it_was() -> None:
    """The reply stays valid and names the full length."""
    length = child.MAX_REPLY_TEXT + 1
    text = "".join(chr(ord("a") + i % 26) for i in range(length))
    reply = child._refusal(ReadError("p", text))  # noqa: SLF001  # one reply
    assert reply.next_step == f"{text[: child.MAX_REPLY_TEXT - 64]}... ({length} characters)"


class _Ps(BaseModel):
    """What `ps` was asked, and the answer it gives.

    Attributes:
        output (bytes): Its standard output.
        calls (list[tuple[list[str], dict[str, int]]]): Each call's argv and options.
    """

    output: bytes
    calls: list[tuple[list[str], dict[str, int]]] = Field(default_factory=list)

    def run(self, argv: list[str], **options: int) -> subprocess.CompletedProcess[bytes]:
        """Record one call and answer it.

        Returns:
            subprocess.CompletedProcess[bytes]: A finished process with `output`.
        """
        self.calls.append((argv, options))
        return subprocess.CompletedProcess(argv, 0, stdout=self.output)


@pytest.mark.parametrize(
    ("output", "resident"),
    [(b"  1234\n", 1234 * 1024), (b"", None), (b"\n", None), (b"\xff 12\n", None)],
    ids=["kib", "empty", "blank", "not-ascii"],
)
def test_the_resident_size_on_macos_is_what_ps_states_in_kib(
    output: bytes, resident: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The memory watch gets bytes, or None when `ps` says nothing usable; it never hangs."""
    ps = _Ps(output=output)
    monkeypatch.setattr(subprocess, "run", ps.run)
    assert entry._rss_bytes(4321) == resident  # noqa: SLF001  # only macOS calls it
    ((argv, options),) = ps.calls
    assert argv == ["/bin/ps", "-o", "rss=", "-p", "4321"]
    assert options == {"capture_output": True, "check": False, "timeout": 5}


@pytest.mark.parametrize(
    "error", [FileNotFoundError(), subprocess.TimeoutExpired("ps", 5)], ids=["missing", "slow"]
)
def test_a_ps_that_cannot_answer_gives_no_size(
    error: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The caller decides what an unmeasurable child means."""

    def fail(*_: object, **__: object) -> None:
        raise error

    monkeypatch.setattr(subprocess, "run", fail)
    assert entry._rss_bytes(1) is None  # noqa: SLF001  # only macOS calls it
