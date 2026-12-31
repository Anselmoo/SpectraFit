"""The bounds of `open_hdf5` on hostile files.

Synthetic files only. Stub children (``-c`` code) test the transport.
"""

import hashlib
import io
import json
import os
import re
import struct
import subprocess
import sys
import threading
import time
import tracemalloc
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final

import h5py
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from spectrafit.reading import (
    ExplainOptions,
    Hdf5Limits,
    Hdf5ProcessError,
    Hdf5TooLargeError,
    HyperslabOptions,
    Index,
    ReadError,
    Span,
    nexus,
    open_hdf5,
)
from spectrafit.reading import _hdf5_child as child
from spectrafit.reading import hdf5 as entry
from spectrafit.reading.nexus import _data_explain, _read_hyperslab, _slab

_PATH: Final = "data/scan.nxs"
_SLACK_S: Final = 2.0
_MIB: Final = 2**20

_STUB: Final = (
    "import json, os, struct, sys, time\n"
    "def w(b):\n"
    "    sys.stdout.buffer.write(struct.pack('<Q', len(b)))\n"
    "    sys.stdout.buffer.write(b)\n"
    "    sys.stdout.buffer.flush()\n"
    "def r():\n"
    "    head = sys.stdin.buffer.read(8)\n"
    "    return sys.stdin.buffer.read(struct.unpack('<Q', head)[0]) if len(head) == 8 else None\n"
)
"""The frame helpers of a stub child: ``w`` sends one frame, ``r`` reads one."""

_SERVE: Final = 'r(); w(b\'{"status":"ready"}\'); r(); w(b\'{"status":"loaded"}\')\n'
"""A stub child that starts and loads like the real one."""


def _stub(monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    """Make `open_hdf5` start a stub child running ``body`` after the frame helpers."""
    monkeypatch.setattr(entry, "_CHILD_ARGV", (sys.executable, "-I", "-c", _STUB + body))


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


def _file(build: str) -> bytes:
    """Build a file in memory with one of the named layouts.

    Returns:
        bytes: The file.
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w", libver="latest") as file:
        if build == "inflating":  # 4 declared points (32 bytes), a 64 MiB deflate stream
            dataset = file.create_dataset(
                "y", shape=(8,), dtype="<f8", chunks=(4,), compression="gzip"
            )
            dataset.id.write_direct_chunk((0,), zlib.compress(bytes(64 * _MIB), 9))
        elif build == "filters":  # shuffle, gzip, fletcher32; one chunk never written
            dataset = file.create_dataset(
                "y",
                shape=(4, 16),
                dtype="<f8",
                chunks=(1, 16),
                compression="gzip",
                shuffle=True,
                fletcher32=True,
                fillvalue=-1.0,
            )
            dataset[:3] = np.arange(48.0).reshape(3, 16)
        elif build == "lzf":
            file.create_dataset("y", data=np.arange(64.0).reshape(4, 16), compression="lzf")
        elif build == "plugin":  # a filter only a plugin provides; plugins are off in the child
            dataset = file.create_dataset(
                "y",
                shape=(8,),
                dtype="<f8",
                chunks=(4,),
                compression=32001,
                allow_unknown_filter=True,
            )
            dataset.id.write_direct_chunk((0,), b"not a blosc stream")
        elif build == "large-chunk":  # one legitimate 8 MiB chunk
            file.create_dataset(
                "y", data=np.zeros((2, 2**20)), chunks=(1, 2**20), compression="gzip"
            )
    return buffer.getvalue()


def _no_decode(self: h5py.Dataset, key: object) -> np.ndarray:  # noqa: ARG001  # the replaced method
    """Stand in for `h5py.Dataset.__getitem__`, so a test proves libhdf5 decoded nothing.

    Raises:
        AssertionError: Always.
    """
    message = "libhdf5 was asked to decode a chunk"
    raise AssertionError(message)


def test_a_chunk_that_inflates_past_its_declared_size_is_refused_before_libhdf5_decodes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """64 MiB of deflate output in a 4-point chunk, default caps."""
    raw = _file("inflating")
    monkeypatch.setattr(h5py.Dataset, "__getitem__", _no_decode)
    options = HyperslabOptions(dataset="/y", selection=(Span(stop=2),), value_unit="1")
    with pytest.raises(ReadError, match="inflates"):
        _read_hyperslab(io.BytesIO(raw), path=_PATH, options=options)


def test_a_preview_of_an_inflating_chunk_is_refused_before_libhdf5_decodes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The preview of `data_explain` reads chunks too; the same check runs before it."""
    raw = _file("inflating")
    monkeypatch.setattr(h5py.Dataset, "__getitem__", _no_decode)
    with pytest.raises(ReadError, match="inflates"):
        _data_explain(io.BytesIO(raw))
    assert _data_explain(io.BytesIO(raw), preview_points=0).nodes


def test_the_child_refuses_an_inflating_chunk_and_keeps_serving() -> None:
    """Through the entry: a typed `ReadError`, the child alive for the next call."""
    with open_hdf5(_file("inflating"), path=_PATH) as handle:
        options = HyperslabOptions(dataset="/y", selection=(Span(stop=2),), value_unit="1")
        with pytest.raises(ReadError, match="inflates"):
            handle.read_hyperslab(options)
        assert handle.data_explain(ExplainOptions(preview_points=0)).nodes


def _compressed_inside_scaleoffset(compression: str) -> bytes:
    """Build an integer dataset whose pipeline is deflate or lzf, then scaleoffset.

    Returns:
        bytes: The file; scaleoffset is decoded first, its chunk is never decoded.
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        plist.set_chunk((4,))
        if compression == "deflate":
            plist.set_deflate(9)
        else:
            plist.set_filter(h5py.h5z.FILTER_LZF, h5py.h5z.FLAG_OPTIONAL)
        plist.set_scaleoffset(h5py.h5z.SO_INT, 0)
        space = h5py.h5s.create_simple((8,))
        dataset = h5py.h5d.create(file.id, b"y", h5py.h5t.STD_I32LE, space, dcpl=plist)
        dataset.write_direct_chunk((0,), b"never decoded")
    return buffer.getvalue()


@pytest.mark.parametrize("compression", ["deflate", "lzf"])
def test_a_filter_decoded_before_a_compressor_is_refused_before_any_chunk_is_read(
    monkeypatch: pytest.MonkeyPatch, compression: str
) -> None:
    """Scaleoffset outside deflate or lzf would leave that stage uncounted.

    Its output is not computed by the check, so the compressor would scan the stored bytes
    instead (the rule holds for deflate and lzf).
    """
    raw = _compressed_inside_scaleoffset(compression)
    options = HyperslabOptions(dataset="/y", selection=(Span(stop=2),), value_unit="1")
    with open_hdf5(raw, path=_PATH) as handle:
        with pytest.raises(ReadError, match="before deflate or lzf"):
            handle.read_hyperslab(options)
        with pytest.raises(ReadError, match="before deflate or lzf"):
            handle.data_explain()
    monkeypatch.setattr(h5py.Dataset, "__getitem__", _no_decode)
    with pytest.raises(ReadError, match="before deflate or lzf"):
        _read_hyperslab(io.BytesIO(raw), path=_PATH, options=options)
    with pytest.raises(ReadError, match="before deflate or lzf"):
        _data_explain(io.BytesIO(raw))


@pytest.mark.parametrize("build", ["filters", "lzf"])
def test_chunks_with_shuffle_fletcher32_lzf_and_unwritten_chunks_still_read(build: str) -> None:
    """The inflate check follows the filter pipeline; a chunk never written reads as fill."""
    raw = _file(build)
    selection = (Index(at=3), Span())
    options = HyperslabOptions(dataset="/y", selection=selection, value_unit="1")
    expected = np.full(16, -1.0) if build == "filters" else np.arange(48.0, 64.0)
    in_process = _read_hyperslab(io.BytesIO(raw), path=_PATH, options=options)
    np.testing.assert_array_equal(in_process.values, expected)
    with open_hdf5(raw, path=_PATH) as handle:
        np.testing.assert_array_equal(handle.read_hyperslab(options).values, expected)
        second = options.model_copy(update={"selection": (Index(at=1), Span())})
        np.testing.assert_array_equal(handle.read_hyperslab(second).values, np.arange(16.0, 32.0))


def test_a_read_over_the_childs_memory_budget_is_a_memory_breach_before_the_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The verified chunk bytes over the budget raise `MemoryError`.

    The child exits with `EXIT_MEMORY` on it, so the caller sees cause ``memory`` on every
    platform, not a libhdf5 allocation failure reported as a damaged file.
    """
    raw = _file("large-chunk")
    monkeypatch.setattr(h5py.Dataset, "__getitem__", _no_decode)
    options = HyperslabOptions(dataset="/y", selection=(Index(at=0), Span(stop=2)), value_unit="1")
    with pytest.raises(MemoryError, match=str(_MIB)):
        _slab(io.BytesIO(raw), options, memory_bytes=_MIB)


def test_an_allocation_failure_inside_libhdf5_is_a_memory_breach_not_a_damaged_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under an address-space limit libhdf5 reports a failed allocation as an error."""
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.create_dataset("y", data=np.arange(8.0))

    def failing(self: h5py.Dataset, key: object) -> np.ndarray:  # noqa: ARG001  # its signature
        message = "Can't synchronously read data (memory allocation failed for raw data chunk)"
        raise OSError(message)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", failing)
    options = HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1")
    with pytest.raises(MemoryError):
        _read_hyperslab(buffer, path=_PATH, options=options)


def test_a_filter_that_needs_a_plugin_is_a_read_error_with_plugins_off() -> None:
    """A plugin filter is refused before decode, by the filter allowlist.

    The child also loads no plugin (``HDF5_PLUGIN_PRELOAD``); since the allowlist this test no
    longer shows that, the environment test does.
    """
    with open_hdf5(_file("plugin"), path=_PATH) as handle:
        options = HyperslabOptions(dataset="/y", selection=(Span(stop=2),), value_unit="1")
        with pytest.raises(ReadError):
            handle.read_hyperslab(options)


def _linked_attributes(attributes: int, links: int) -> bytes:
    """Build one dataset with many attributes, reached through many hard links.

    Returns:
        bytes: The file (about 1 MB at 16 384 x 100).
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w", libver="latest") as file:
        dataset = file.create_dataset("y", data=np.arange(3.0))
        for number in range(attributes):
            dataset.attrs[f"a{number}"] = number
        for number in range(links):
            file[f"g/l{number}"] = dataset
    return buffer.getvalue()


def test_hard_links_times_attributes_stay_bounded_in_the_caller() -> None:
    """Hostile file: 16 384 attributes x 100 hard links; each link names the first path.

    A copy of every attribute under every link would be 1.65 M attributes. The caller holds one
    copy, and its peak stays far below the reply cap.
    """
    raw = _linked_attributes(16_384, 100)
    with open_hdf5(raw, path=_PATH) as handle:
        tracemalloc.start()
        try:
            explained = handle.data_explain()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    paths = {"/y", *(f"/g/l{number}" for number in range(100))}
    links = [node for node in explained.nodes if node.path in paths]
    (first,) = (node for node in links if node.same_as is None)
    assert len(first.attributes) == 16_384
    again = [node for node in links if node is not first]
    assert len(again) == 100
    assert all(node.same_as == first.path and node.attributes == () for node in again)
    assert peak < 64 * _MIB


def test_the_tree_wide_attribute_cap_admits_its_limit_and_refuses_one_more() -> None:
    """Attributes are capped over the whole tree, not by ``max_nodes``."""
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        for name in ("a", "b", "c"):
            file.create_group(name).attrs.update({"x": 1, "y": 2})
    assert _data_explain(buffer, max_attributes=6, max_nodes=4).nodes
    with pytest.raises(Hdf5TooLargeError, match="max_attributes"):
        _data_explain(buffer, max_attributes=5)
    with pytest.raises(Hdf5TooLargeError, match="max_nodes"):
        _data_explain(buffer, max_nodes=3)


def test_the_explanation_byte_cap_admits_its_limit_and_refuses_one_byte_less() -> None:
    """The child refuses a large explanation as `Hdf5TooLargeError`, not by size."""
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        data = file.create_group("entry/data")
        data.attrs.update({"NX_class": "NXdata", "signal": "y"})
        data.create_dataset("y", data=np.arange(4.0))
    explained = _data_explain(buffer)
    size = sum(len(node.model_dump_json()) for node in explained.nodes)
    size += sum(len(signal.model_dump_json()) for signal in explained.signals)
    assert _data_explain(buffer, max_explain_bytes=size) == explained
    with pytest.raises(Hdf5TooLargeError, match="bytes"):
        _data_explain(buffer, max_explain_bytes=size - 1)


def test_the_reply_cap_holds_the_largest_explanation_with_its_envelope() -> None:
    """A child within its explanation cap never hits the caller's reply cap."""
    envelope = child.ChildReply(
        status="explained",
        explain=nexus.Hdf5Explain(n_bytes=nexus.MAX_HDF5_BYTES_CEILING, nodes=(), signals=()),
    ).model_dump_json()
    nodes = nexus.MAX_HDF5_NODES_CEILING + 2 * 1024  # commas between nodes and signals
    assert nexus.MAX_HDF5_EXPLAIN_BYTES + len(envelope) + nodes < entry.MAX_HDF5_REPLY_BYTES


def test_a_reply_at_the_cap_keeps_the_callers_peak_bounded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The worst reply of many tiny attributes."""
    attribute = {"name": "a", "value": "1"}
    count = (entry.MAX_HDF5_REPLY_BYTES - 4096) // (len(json.dumps(attribute)) + 1)
    node = {"path": "/", "kind": "group", "attributes": [attribute] * count}
    reply = {"status": "explained", "explain": {"n_bytes": 1, "nodes": [node], "signals": []}}
    body = json.dumps(reply, separators=(",", ":")).encode()
    assert len(body) <= entry.MAX_HDF5_REPLY_BYTES
    path = tmp_path / "reply.json"
    path.write_bytes(body)
    _stub(monkeypatch, _SERVE + f"r(); w(open({str(path)!r}, 'rb').read()); r()\n")
    with open_hdf5(b"x" * 16, path=_PATH) as handle:
        tracemalloc.start()
        try:
            explained = handle.data_explain()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    assert len(explained.nodes[0].attributes) == count
    assert peak < entry.CALLER_PEAK_PER_REPLY_BYTES


def test_framing_does_not_copy_the_file_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The length prefix and the bytes are written apart; no second copy."""
    _stub(monkeypatch, _SERVE + "r()\n")
    data = bytes(64 * _MIB)
    tracemalloc.start()
    try:
        with open_hdf5(data, path=_PATH):
            _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 8 * _MIB


def test_the_child_gets_only_the_allowlisted_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No token of the caller's environment reaches the child; plugins are off."""
    monkeypatch.setenv("SPECTRAFIT_TEST_SECRET", "token")
    out = tmp_path / "env.json"
    _stub(monkeypatch, f"open({str(out)!r}, 'w').write(json.dumps(dict(os.environ)))\n" + _SERVE)
    with open_hdf5(b"x" * 16, path=_PATH):
        pass
    env = json.loads(out.read_text())
    assert "SPECTRAFIT_TEST_SECRET" not in env
    assert env["HDF5_PLUGIN_PRELOAD"] == "::"
    fixed = {*entry.CHILD_ENV_KEYS, "HDF5_PLUGIN_PRELOAD", "OPENBLAS_NUM_THREADS"}
    assert set(env) - fixed <= {"__CF_USER_TEXT_ENCODING", "LC_CTYPE"}  # set by the OS / PEP 538


@pytest.mark.parametrize(
    "reply",
    [b'{"status":"explained"}', b'{"status":"slab"}', b'{"status":"loaded"}'],
)
def test_a_reply_whose_status_and_fields_disagree_is_a_protocol_refusal(
    monkeypatch: pytest.MonkeyPatch, reply: bytes
) -> None:
    """A wrong or incomplete reply kills the child; no bare ValueError."""
    _stub(monkeypatch, f"r(); w({reply!r}); time.sleep(60)\n")
    with pytest.raises(Hdf5ProcessError) as raised:
        open_hdf5(b"x" * 16, path=_PATH, limits=Hdf5Limits(deadline_s=2.0))
    assert raised.value.cause == "protocol"


def test_a_slab_reply_without_its_arrays_is_a_protocol_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``slab`` header and then nothing ends the handle with a typed refusal."""
    header = (
        '{"status":"slab","slab":{"points":2,"axis_unit":"index","value_unit":"a.u.","items":[]}}'
    )
    _stub(monkeypatch, _SERVE + f"r(); w({header.encode()!r}); os.close(1); time.sleep(60)\n")
    with open_hdf5(b"x" * 16, path=_PATH, limits=Hdf5Limits(deadline_s=2.0)) as handle:
        with pytest.raises(Hdf5ProcessError) as raised:
            handle.read_hyperslab(
                HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1")
            )
        assert raised.value.cause == "protocol"
        assert _gone(handle.pid, _SLACK_S)


def test_a_refusal_text_over_its_cap_is_a_protocol_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The child cannot make the caller re-raise megabytes of text."""
    refused = json.dumps(
        {"status": "refused", "refusal": "read", "problem": "x" * 100_000, "next_step": "y"}
    )
    _stub(monkeypatch, _SERVE + f"r(); w({refused.encode()!r}); time.sleep(60)\n")
    with open_hdf5(b"x" * 16, path=_PATH, limits=Hdf5Limits(deadline_s=2.0)) as handle:
        with pytest.raises(Hdf5ProcessError) as raised:
            handle.data_explain()
        assert raised.value.cause == "protocol"


def test_the_hash_of_a_result_is_the_callers_even_if_the_child_sends_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child that stamps its own hash and size is overruled by the caller."""
    explain = {"n_bytes": 1, "nodes": [], "signals": [], "sha256": "sha256:" + "0" * 64}
    reply = json.dumps({"status": "explained", "explain": explain}).encode()
    _stub(monkeypatch, _SERVE + f"r(); w({reply!r}); r()\n")
    data = b"x" * 16
    with open_hdf5(data, path=_PATH) as handle:
        explained = handle.data_explain()
    assert explained.sha256 == "sha256:" + hashlib.sha256(data).hexdigest()
    assert explained.n_bytes == len(data)


def test_a_memory_poll_that_fails_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """``ps`` timing out, missing or empty kills the child as a memory refusal."""

    def timeout(command: list[str], **kwargs: object) -> object:  # noqa: ARG001  # run's keywords
        raise subprocess.TimeoutExpired(command, 5)

    monkeypatch.setattr(entry.subprocess, "run", timeout)
    assert entry._rss_bytes(os.getpid()) is None  # noqa: SLF001  # the private poll itself
    monkeypatch.setattr(entry, "_POLL_RSS", True)
    _stub(monkeypatch, _SERVE + "r()\n")
    with pytest.raises(Hdf5ProcessError) as raised:
        open_hdf5(b"x" * 16, path=_PATH)
    assert raised.value.cause == "memory"
    assert "could not be measured" in raised.value.problem


def test_a_refusal_names_a_dataset_escaped() -> None:
    """A dataset name with a line break is shown as ``repr``, not raw."""
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.create_dataset("a\nb", data=np.arange(8.0))
    options = HyperslabOptions(
        dataset="/a\nb", selection=(Span(),), max_read_bytes=1, value_unit="1"
    )
    with pytest.raises(Hdf5TooLargeError) as raised:
        _read_hyperslab(buffer, path=_PATH, options=options)
    assert "\n" not in raised.value.problem
    assert repr("/a\nb") in raised.value.problem


def test_a_handle_opened_in_a_finished_thread_keeps_its_child() -> None:
    """The parent-death signal follows the process, not the opening thread (Linux)."""
    handles: list[entry.Hdf5File] = []
    raw = _linked_attributes(1, 1)
    opener = threading.Thread(target=lambda: handles.append(open_hdf5(raw, path=_PATH)))
    opener.start()
    opener.join()
    (handle,) = handles
    time.sleep(0.2)
    with handle:
        assert handle.data_explain().nodes


def test_explain_and_hyperslab_go_to_the_same_live_child() -> None:
    """One child per file serves every call."""
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.create_dataset("y", data=np.arange(8.0))
    with open_hdf5(buffer.getvalue(), path=_PATH) as handle:
        pid = handle.pid
        handle.data_explain()
        assert not _gone(pid, 0.0)
        handle.read_hyperslab(HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1"))
        assert handle.pid == pid
        assert not _gone(pid, 0.0)


def test_the_child_answers_explain_slab_and_refusal_requests_in_process() -> None:
    """`answer` on a synthetic file: one reply, a reply and two arrays, a typed refusal."""
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.create_dataset("y", data=np.arange(8.0))
    explained = child.answer(buffer, child.ChildRequest(explain=ExplainOptions()), 0)
    assert child.ChildReply.model_validate_json(explained[0]).status == "explained"
    slab = HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1")
    reply, axis, values = child.answer(buffer, child.ChildRequest(slab=slab), 0)
    assert child.ChildReply.model_validate_json(reply).status == "slab"
    assert np.frombuffer(values, dtype="<f8").tolist() == list(np.arange(8.0))
    assert len(axis) == len(values)
    missing = slab.model_copy(update={"dataset": "/nope"})
    (refused,) = child.answer(buffer, child.ChildRequest(slab=missing), 0)
    assert child.ChildReply.model_validate_json(refused).refusal == "read"


def _patched(raw: bytes, values: tuple[int, ...], changes: dict[int, int]) -> bytes:
    """Overwrite filter values in a file's pipeline message (stored once, 4 bytes LE each).

    Returns:
        bytes: The file with the changed values.
    """
    old = struct.pack(f"<{len(values)}I", *values)
    assert raw.count(old) == 1
    new = list(values)
    for index, value in changes.items():
        new[index] = value
    return raw.replace(old, struct.pack(f"<{len(new)}I", *new))


def _filtered(kind: str) -> tuple[bytes, tuple[int, ...]]:
    """Build one 8-point dataset in one chunk with an nbit, scaleoffset or lzf filter.

    Returns:
        tuple[bytes, tuple[int, ...]]: The file and the stored values of its filter.
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        if kind == "scaleoffset":
            dataset = file.create_dataset(
                "y", data=np.arange(8, dtype="<i4"), chunks=(8,), scaleoffset=0
            )
        elif kind == "nbit":
            plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            plist.set_chunk((8,))
            plist.set_filter(h5py.h5z.FILTER_NBIT, 0, ())
            space = h5py.h5s.create_simple((8,))
            raw = h5py.h5d.create(file.id, b"y", h5py.h5t.IEEE_F64LE, space, dcpl=plist)
            raw.write(h5py.h5s.ALL, h5py.h5s.ALL, np.arange(8.0))
            dataset = file["y"]
        else:
            dataset = file.create_dataset("y", data=np.arange(8.0), chunks=(8,), compression="lzf")
        values = tuple(int(value) for value in dataset.id.get_create_plist().get_filter(0)[2])
    return buffer.getvalue(), values


def _lzf_expanding() -> bytes:
    """Build an lzf chunk of 8 declared points (64 bytes) whose stream decodes to ~1 MiB.

    Returns:
        bytes: The file; the stream is one literal byte, then 4 096 runs of 264 copied bytes.
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        dataset = file.create_dataset("y", shape=(8,), dtype="<f8", chunks=(8,), compression="lzf")
        dataset.id.write_direct_chunk((0,), b"\x00\x41" + b"\xe0\xff\x00" * 4096)
    return buffer.getvalue()


_HUGE: Final = 2**29
"""An element count (or size) from the file: 2**29 elements of 4 bytes is 2 GiB."""


def _crafted(case: str) -> bytes:
    """Build a hostile file: filter values that make a decoder allocate past the chunk.

    Returns:
        bytes: A file of a few KB.
    """
    if case == "lzf-stream":
        return _lzf_expanding()
    kind, _, field = case.partition("-")
    raw, values = _filtered(kind)
    if kind == "lzf":
        return _patched(raw, values, {2: 3 * 2**30})
    index = 2 if field == "count" else 4
    changes = {index: _HUGE if index == 2 else 2**20}
    if kind == "nbit":
        changes[1] = 0  # need_not_compress off, so the decoder runs and allocates
    return _patched(raw, values, changes)


_CRAFTED_CASES: Final = (
    "scaleoffset-count",
    "scaleoffset-size",
    "nbit-count",
    "nbit-size",
    "lzf-buffer",
    "lzf-stream",
)


@pytest.mark.parametrize("case", _CRAFTED_CASES)
def test_a_filter_that_decodes_past_its_chunk_is_refused_before_libhdf5_decodes_it(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """The filters nbit, scaleoffset and lzf take their buffer sizes from the file.

    Every platform: these pipelines must not reach libhdf5 (here: `_no_decode`).
    """
    raw = _crafted(case)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", _no_decode)
    options = HyperslabOptions(dataset="/y", selection=(Span(stop=2),), value_unit="1")
    with pytest.raises(ReadError):
        _read_hyperslab(io.BytesIO(raw), path=_PATH, options=options)
    with pytest.raises(ReadError):
        _data_explain(io.BytesIO(raw))
    assert _data_explain(io.BytesIO(raw), preview_points=0).nodes


def test_the_child_refuses_a_crafted_filter_and_keeps_serving() -> None:
    """Through the entry: 3.5 KB that asked scaleoffset for 2 GiB is a `ReadError`."""
    options = HyperslabOptions(dataset="/y", selection=(Span(stop=2),), value_unit="1")
    limits = Hdf5Limits(memory_bytes=64 * _MIB)
    with open_hdf5(_crafted("scaleoffset-count"), path=_PATH, limits=limits) as handle:
        with pytest.raises(ReadError, match="declares elements and size"):
            handle.read_hyperslab(options)
        with pytest.raises(ReadError, match="declares elements and size"):
            handle.data_explain()
        assert handle.data_explain(ExplainOptions(preview_points=0)).nodes


@pytest.mark.parametrize("kind", ["scaleoffset", "nbit", "lzf"])
def test_nbit_scaleoffset_and_lzf_datasets_written_by_h5py_still_read(kind: str) -> None:
    """The checks admit what h5py writes, in process and in the child."""
    raw, _ = _filtered(kind)
    options = HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1")
    expected = np.arange(8.0)
    np.testing.assert_array_equal(
        _read_hyperslab(io.BytesIO(raw), path=_PATH, options=options).values, expected
    )
    (node,) = (node for node in _data_explain(io.BytesIO(raw)).nodes if node.path == "/y")
    assert node.preview is not None
    with open_hdf5(raw, path=_PATH) as handle:
        np.testing.assert_array_equal(handle.read_hyperslab(options).values, expected)


@pytest.mark.parametrize(("points", "compression"), [(8, "gzip"), (8, "lzf"), (1024, "gzip")])
def test_scaleoffset_under_deflate_or_lzf_still_reads(points: int, compression: str) -> None:
    """The filter scaleoffset adds a header, so the stage before it gives more.

    Scaleoffset writes 21 bytes of parameters before its data; full-range integers keep every
    bit, the largest output, so deflate or lzf gives more than the declared chunk. That is no
    inflating file.
    """
    values = np.random.default_rng(points).integers(-(2**31), 2**31 - 1, points, dtype="<i4")
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.create_dataset(
            "y", data=values, chunks=(points,), scaleoffset=0, compression=compression
        )
    options = HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1")
    read = _read_hyperslab(io.BytesIO(buffer.getvalue()), path=_PATH, options=options)
    np.testing.assert_array_equal(read.values, values.astype(np.float64))
    assert _data_explain(io.BytesIO(buffer.getvalue())).nodes


def test_an_incompressible_lzf_chunk_stored_raw_still_reads() -> None:
    """A chunk that lzf cannot shrink is stored raw by h5py, its filter-mask bit set."""
    values = np.random.default_rng(7).random(64)
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        dataset = file.create_dataset("y", data=values, chunks=(64,), compression="lzf")
        assert dataset.id.read_direct_chunk((0,))[0] == 1
    options = HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1")
    read = _read_hyperslab(io.BytesIO(buffer.getvalue()), path=_PATH, options=options)
    np.testing.assert_array_equal(read.values, values)


@settings(max_examples=40, deadline=None)
@given(
    data=st.lists(st.integers(min_value=-3, max_value=3), min_size=64, max_size=600),
    width=st.sampled_from(["<i2", "<i4", "<f8"]),
)
def test_the_lzf_length_of_every_compressed_chunk_is_its_declared_size(
    data: list[int], width: str
) -> None:
    """`_lzf` of a chunk h5py compressed gives its declared bytes."""
    array = np.asarray(data, dtype=width)
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        dataset = file.create_dataset("y", data=array, chunks=array.shape, compression="lzf")
        mask, stored = dataset.id.read_direct_chunk((0,))
    if mask == 0:
        scan = nexus._lzf  # noqa: SLF001  # the scanner itself
        assert scan(stored, 2**40, keep=False) == (array.nbytes, b"")
        assert scan(stored, 2**40, keep=True) == (array.nbytes, array.tobytes())


_LZF_BOMB: Final = b"\x00\x41" + b"\xe0\xff\x00" * 20
"""A 62-byte lzf stream (under 8 declared points, 64 bytes) that decodes to 5 281 bytes."""
_LZF_OF_BOMB: Final = b"\x04\x00\x41\xe0\xff\x00\xe0\x30\x02"
"""An lzf stream that decodes to `_LZF_BOMB`: its first 5 bytes, then 57 copied at distance 3."""


def _literal(data: bytes) -> bytes:
    """Encode bytes as an lzf stream of literal runs only (it decodes to ``data``).

    Returns:
        bytes: One control byte before every 32 bytes.
    """
    return b"".join(
        bytes([len(data[at : at + 32]) - 1]) + data[at : at + 32] for at in range(0, len(data), 32)
    )


def _stacked(filters: tuple[str, ...], stored: bytes | None, values: np.ndarray) -> bytes:
    """Build one dataset of one chunk whose filters, in write order, are ``filters``.

    Args:
        filters (tuple[str, ...]): ``"deflate"``, ``"lzf"`` or ``"shuffle"``, in write order.
        stored (bytes | None): A chunk to store as it is, or None to let the filters write it.
        values (np.ndarray): The data (written if ``stored`` is None; its shape and dtype).

    Returns:
        bytes: The file.
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        plist.set_chunk(values.shape)
        for name in filters:
            if name == "deflate":
                plist.set_deflate(6)
            elif name == "shuffle":
                plist.set_shuffle()
            else:
                plist.set_filter(h5py.h5z.FILTER_LZF, h5py.h5z.FLAG_OPTIONAL)
        space = h5py.h5s.create_simple(values.shape)
        kind = h5py.h5t.py_create(values.dtype)
        dataset = h5py.h5d.create(file.id, b"y", kind, space, dcpl=plist)
        if stored is None:
            dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, np.ascontiguousarray(values))
        else:
            dataset.write_direct_chunk((0,), stored)
    return buffer.getvalue()


_STACKED_BOMBS: Final = {
    "lzf-deflate": (("lzf", "deflate"), zlib.compress(_LZF_BOMB)),
    "lzf-lzf": (("lzf", "lzf"), _literal(_LZF_BOMB)),
    "lzf-lzf-lzf": (("lzf", "lzf", "lzf"), _literal(_LZF_OF_BOMB)),
}
"""Each stage gives at most the declared 64 bytes but the next one."""


def _order(filters: tuple[str, ...]) -> str:
    """Give the pattern of the write order a refusal names.

    Returns:
        str: The regular expression of ``write order [...]``.
    """
    return re.escape(f"write order {list(filters)}")


def _never(*args: object, **kwargs: object) -> tuple[int, bytes]:  # noqa: ARG001  # any call
    """Stand in for the check's own decoders, so a test proves it decoded nothing.

    Raises:
        AssertionError: Always.
    """
    message = "the check decoded a stage"
    raise AssertionError(message)


@pytest.mark.parametrize("case", sorted(_STACKED_BOMBS))
def test_an_lzf_stage_after_a_decompressor_is_refused_before_any_chunk_is_decoded(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A chunk with lzf after deflate or lzf is refused by its order.

    To decode such a middle stage in Python takes a time set by the output of the stage
    before (26 s for 178 KB stored). So the refusal comes from the pipeline alone: neither the
    check's decoders (`_never`) nor libhdf5 (`_no_decode`) run.
    """
    filters, stored = _STACKED_BOMBS[case]
    raw = _stacked(filters, stored, np.zeros(8))
    monkeypatch.setattr(h5py.Dataset, "__getitem__", _no_decode)
    monkeypatch.setattr(nexus, "_lzf", _never)
    monkeypatch.setattr(nexus, "_inflate", _never)
    options = HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1")
    with pytest.raises(ReadError, match=_order(filters)):
        _read_hyperslab(io.BytesIO(raw), path=_PATH, options=options)
    with pytest.raises(ReadError, match=_order(filters)):
        _data_explain(io.BytesIO(raw))


def test_the_child_refuses_a_stacked_lzf_chunk_by_its_order_not_its_deadline() -> None:
    """Through the entry it is a `ReadError` naming the order."""
    filters, stored = _STACKED_BOMBS["lzf-lzf-lzf"]
    options = HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1")
    with open_hdf5(_stacked(filters, stored, np.zeros(8)), path=_PATH) as handle:
        with pytest.raises(ReadError, match=_order(filters)):
            handle.read_hyperslab(options)
        assert handle.data_explain(ExplainOptions(preview_points=0)).nodes


_MIDDLE_BOMBS: Final = {
    "deflate-deflate": (("deflate", "deflate"), zlib.compress(zlib.compress(bytes(4096), 9))),
    "deflate-lzf": (("deflate", "lzf"), _literal(zlib.compress(bytes(4096), 9))),
}
"""Admitted orders whose outer stage gives a few bytes, a deflate bomb for the stage after."""


@pytest.mark.parametrize("case", sorted(_MIDDLE_BOMBS))
def test_a_middle_deflate_stage_that_decodes_past_its_chunk_is_refused(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """The inner deflate is decoded on the real output of the outer stage.

    Every platform: a check that counted the inner stage on the stored bytes passed these.
    """
    filters, stored = _MIDDLE_BOMBS[case]
    raw = _stacked(filters, stored, np.zeros(8))
    options = HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1")
    with open_hdf5(raw, path=_PATH) as handle, pytest.raises(ReadError, match="inflates"):
        handle.read_hyperslab(options)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", _no_decode)
    with pytest.raises(ReadError, match="inflates"):
        _read_hyperslab(io.BytesIO(raw), path=_PATH, options=options)
    with pytest.raises(ReadError, match="inflates"):
        _data_explain(io.BytesIO(raw))


def test_the_check_stops_decoding_one_run_past_its_cap() -> None:
    """The check itself never decodes a bomb past its cap plus one run."""
    scan = nexus._lzf  # noqa: SLF001  # the scanner itself
    size, out = scan(_LZF_BOMB, 64, keep=True)
    assert 64 < size <= 64 + 264
    assert len(out) == size
    filters, stored = _STACKED_BOMBS["lzf-lzf-lzf"]
    with h5py.File(io.BytesIO(_stacked(filters, stored, np.zeros(8))), "r") as file:
        dataset = file["y"]
        pipeline = nexus._pipeline(dataset)  # noqa: SLF001  # the filters the counter takes
        mask, data = dataset.id.read_direct_chunk((0,))
    count = nexus._inflated_size  # noqa: SLF001  # the counter itself
    assert 72 < count(data, mask, pipeline, (8, 64), 72) <= 72 + 264


def test_the_check_stops_inflating_one_block_past_its_cap() -> None:
    """`_inflate` on a 64 MiB deflate bomb stops at its cap plus one block.

    Red if the stop is removed (it would inflate all 64 MiB) or moved past one block.
    """
    compressor = zlib.compressobj(9)
    block = bytes(_MIB)
    bomb = b"".join(compressor.compress(block) for _ in range(64)) + compressor.flush()
    inflate = nexus._inflate  # noqa: SLF001  # the inflater itself
    cap = _MIB
    size, out = inflate(bomb, cap, keep=True)
    assert cap < size <= cap + nexus._INFLATE_BLOCK  # noqa: SLF001  # its step
    assert len(out) == size
    assert inflate(bomb, cap, keep=False) == (size, b"")


def test_deflate_then_lzf_still_reads_and_lzf_then_deflate_is_refused() -> None:
    """An honest stack reads unless lzf follows deflate.

    Write order [deflate, lzf] (lzf outermost) reads, in process and in the child; the same
    honest data written [lzf, deflate] is refused by its order.
    """
    values = np.repeat(np.arange(16.0), 8)
    options = HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1")
    raw = _stacked(("deflate", "lzf"), None, values)
    with h5py.File(io.BytesIO(raw), "r") as file:
        assert file["y"].id.read_direct_chunk((0,))[0] == 0  # every filter ran
    read = _read_hyperslab(io.BytesIO(raw), path=_PATH, options=options)
    np.testing.assert_array_equal(read.values, values)
    with open_hdf5(raw, path=_PATH) as handle:
        np.testing.assert_array_equal(handle.read_hyperslab(options).values, values)
    refused = _stacked(("lzf", "deflate"), None, values)
    with pytest.raises(ReadError, match=_order(("lzf", "deflate"))):
        _read_hyperslab(io.BytesIO(refused), path=_PATH, options=options)


def _admitted(filters: tuple[str, ...]) -> bool:
    """Tell whether the reader admits a write order: no lzf has deflate or lzf written after it.

    Returns:
        bool: True if every lzf is the outermost compression.
    """
    return all(
        not {"deflate", "lzf"} & set(filters[at + 1 :])
        for at, name in enumerate(filters)
        if name == "lzf"
    )


@settings(max_examples=30, deadline=None)
@given(
    data=st.lists(st.integers(min_value=-2, max_value=2), min_size=32, max_size=400),
    head=st.sampled_from([(), ("shuffle",)]),
    stages=st.lists(st.sampled_from(["deflate", "lzf"]), min_size=1, max_size=3),
)
def test_every_stage_of_an_honest_stack_counts_to_its_declared_size(
    data: list[int], head: tuple[str, ...], stages: list[str]
) -> None:
    """Each stage is decoded on the real bytes before it.

    So the decoded size of an honest chunk is its declared size, for any order of deflate and
    lzf (lzf a chunk cannot shrink is skipped by its filter-mask bit). An admitted order reads
    exactly; one with lzf after deflate or lzf is refused by its order.
    """
    values = np.repeat(np.asarray(data, dtype="<f8"), 4)
    filters = head + tuple(stages)
    raw = _stacked(filters, None, values)
    with h5py.File(io.BytesIO(raw), "r") as file:
        dataset = file["y"]
        pipeline = nexus._pipeline(dataset)  # noqa: SLF001  # the filters the counter takes
        mask, stored = dataset.id.read_direct_chunk((0,))
        count = nexus._inflated_size  # noqa: SLF001  # the counter itself
        cap = values.nbytes + 4 * len(pipeline)
        assert count(stored, mask, pipeline, (8, values.nbytes), cap) == values.nbytes
    options = HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1")
    if _admitted(filters):
        read = _read_hyperslab(io.BytesIO(raw), path=_PATH, options=options)
        np.testing.assert_array_equal(read.values, values)
    else:
        with pytest.raises(ReadError, match=_order(filters)):
            _read_hyperslab(io.BytesIO(raw), path=_PATH, options=options)


def test_lzf_inside_nbit_is_refused_before_any_chunk_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Write order [lzf, nbit] decodes nbit first.

    Its output is not computed by the check, so lzf would scan the stored bytes instead; the
    scaleoffset case is `test_a_filter_decoded_before_a_compressor_is_refused_...`.
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        plist.set_chunk((8,))
        plist.set_filter(h5py.h5z.FILTER_LZF, h5py.h5z.FLAG_OPTIONAL)
        plist.set_filter(h5py.h5z.FILTER_NBIT, 0, ())
        space = h5py.h5s.create_simple((8,))
        dataset = h5py.h5d.create(file.id, b"y", h5py.h5t.STD_I32LE, space, dcpl=plist)
        dataset.write_direct_chunk((0,), _LZF_BOMB)
    raw = buffer.getvalue()
    monkeypatch.setattr(h5py.Dataset, "__getitem__", _no_decode)
    monkeypatch.setattr(nexus, "_lzf", _never)
    options = HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1")
    with pytest.raises(ReadError, match=r"decode filter \[5\] before deflate or lzf"):
        _read_hyperslab(io.BytesIO(raw), path=_PATH, options=options)
    with pytest.raises(ReadError, match=r"decode filter \[5\] before deflate or lzf"):
        _data_explain(io.BytesIO(raw))


def _cpu_probe(case: str) -> tuple[tuple[str, ...], bytes]:
    """Build a file that costs the check much CPU time.

    ``dl_16``: write order [lzf, deflate], 16 rows of 2**21 points (256 MiB declared); the
    deflate stream (about 174 KB) inflates to an lzf stream of copies of three bytes that
    decodes to the declared size. ``cpu2_12_8``: twelve stacked lzf, 8 rows (128 MiB), one
    literal then copies of 264 bytes (about 1 MB stored).

    Returns:
        tuple[tuple[str, ...], bytes]: The write order and the file.
    """
    rows = 16 if case == "dl_16" else 8
    shape = (rows, 2**21)
    cap = rows * 2**21 * 8
    if case == "dl_16":
        filters: tuple[str, ...] = ("lzf", "deflate")
        copies, rest = divmod((cap - 1) // 3, 2**19)
        compressor = zlib.compressobj(9)
        piece = b"\x20\x00" * 2**19
        parts = [compressor.compress(piece) for _ in range(copies)]
        stored = b"".join(
            [compressor.compress(b"\x00\x00"), *parts, compressor.compress(b"\x20\x00" * rest)]
        )
        stored += compressor.flush()
    else:
        filters = ("lzf",) * 12
        runs = (2 * (cap - 1) // 3 - 2) // 264
        stored = b"\x03\x00\x00\x20\x00" + b"\xe0\xff\x01" * runs
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        plist.set_chunk(shape)
        for name in filters:
            if name == "deflate":
                plist.set_deflate(9)
            else:
                plist.set_filter(h5py.h5z.FILTER_LZF, 0, ())
        space = h5py.h5s.create_simple(shape)
        kind = h5py.h5t.py_create(np.dtype("<f8"))
        dataset = h5py.h5d.create(file.id, b"y", kind, space, dcpl=plist)
        dataset.write_direct_chunk((0, 0), stored)
    return filters, buffer.getvalue()


@pytest.mark.parametrize("case", ["dl_16", "cpu2_12_8"])
def test_the_pre_decode_check_of_a_cpu_probe_takes_a_fraction_of_the_deadline(case: str) -> None:
    """The pre-decode check costs O(stored bytes) or a fraction of the deadline.

    ``dl_16`` kept the child busy 26 s before it read, ``cpu2_12_8``
    reached the 30 s deadline. Both are refused by their filter order before any stage is
    decoded, through `open_hdf5` (never in this process), well inside a quarter of the deadline.
    That no stage is decoded is proved load-free by
    `test_an_lzf_stage_after_a_decompressor_is_refused_before_any_chunk_is_decoded`.
    """
    filters, raw = _cpu_probe(case)
    options = HyperslabOptions(dataset="/y", selection=(Index(at=0), Span(stop=2)), value_unit="1")
    with open_hdf5(raw, path=_PATH) as handle:
        started = time.monotonic()
        with pytest.raises(ReadError, match=_order(filters)):
            handle.read_hyperslab(options)
        assert time.monotonic() - started < entry.HDF5_DEADLINE_S / 4
        assert handle.data_explain().nodes  # chunks over the preview size: never decoded


_BOUND_72: Final = 86
"""`_deflate_bound` of the cap of a two-filter 64-byte chunk: 72 + ceil(72 / 1000) + 13."""


@pytest.mark.parametrize(("extra", "admitted"), [(0, True), (1, False)])
def test_a_middle_deflate_stage_may_give_exactly_the_deflate_bound(
    monkeypatch: pytest.MonkeyPatch, extra: int, *, admitted: bool
) -> None:
    """The outer of two deflates gives a stream.

    An honest inner deflate stream may be longer than the chunk (incompressible data), so the
    outer stage may give `_deflate_bound` of the cap (72 bytes for 64 declared and two filters),
    exactly; one byte more is refused. The inner stream is valid deflate of 64 zero bytes,
    padded with bytes that zlib leaves unread.
    """
    inner = zlib.compress(bytes(64), 9)
    inner += bytes(_BOUND_72 + extra - len(inner))
    raw = _stacked(("deflate", "deflate"), zlib.compress(inner, 9), np.zeros(8))
    options = HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1")
    if admitted:
        read = _read_hyperslab(io.BytesIO(raw), path=_PATH, options=options)
        np.testing.assert_array_equal(read.values, np.zeros(8))
        return
    monkeypatch.setattr(h5py.Dataset, "__getitem__", _no_decode)
    with pytest.raises(ReadError, match="inflates"):
        _read_hyperslab(io.BytesIO(raw), path=_PATH, options=options)


def _shuffle_of_size_zero() -> bytes:
    """Build a shuffled, deflated dataset whose stored shuffle item size is patched to 0.

    Returns:
        bytes: The file (the pipeline message holds the shuffle's one value once).
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.create_dataset("y", data=np.arange(8.0), chunks=(8,), shuffle=True, compression="gzip")
    old = b"shuffle\x00" + struct.pack("<I", 8)
    raw = buffer.getvalue()
    assert raw.count(old) == 1
    return raw.replace(old, b"shuffle\x00" + struct.pack("<I", 0))


def test_a_shuffle_of_item_size_zero_is_a_read_error_naming_the_shuffle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Item size 0 divided by zero, shown as a generic damaged file."""
    raw = _shuffle_of_size_zero()
    with h5py.File(io.BytesIO(raw), "r") as file:
        assert nexus._pipeline(file["y"])[0][2] == (0,)  # noqa: SLF001  # the patched value
    monkeypatch.setattr(h5py.Dataset, "__getitem__", _no_decode)
    options = HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1")
    with pytest.raises(ReadError, match="shuffle filter of '/y' declares an item size of 0"):
        _read_hyperslab(io.BytesIO(raw), path=_PATH, options=options)
    with pytest.raises(ReadError, match="shuffle filter of '/y' declares an item size of 0"):
        _data_explain(io.BytesIO(raw))
    unshuffle = nexus._unshuffle  # noqa: SLF001  # the guard itself
    assert unshuffle(b"abcdef", 0) == b"abcdef"
    assert unshuffle(b"acebdf", 2) == b"abcdef"


@pytest.mark.parametrize(
    ("message", "memory"),
    [
        ("Can't synchronously read data (memory allocation failed for raw data chunk)", True),
        ("Can't read data (can't allocate buffer)", True),
        ("Unable to open object (allocation failed for B-tree header)", True),
        ("Can't read data (Ran out of memory trying to allocate space for data)", True),
        ("Can't read data (chunk storage is not allocated)", False),
        ("Unable to open object (address of object past end of allocation)", False),
        ("Unable to open object (bad allocation size pointer)", False),
        ("Can't read data (invalid space allocation state)", False),
        ("Can't read data (unable to locate/allocate conversion path)", False),
        ("Unable to open object (bad number of allocated slots when parsing efl msg)", False),
    ],
)
def test_only_a_failed_memory_allocation_is_a_memory_breach(
    monkeypatch: pytest.MonkeyPatch, message: str, *, memory: bool
) -> None:
    """The text "allocat" in a damaged file's message is not memory.

    Every platform: a search for the substring alone would make each of these a memory breach.
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.create_dataset("y", data=np.arange(8.0))

    def failing(self: h5py.Dataset, key: object) -> np.ndarray:  # noqa: ARG001  # its signature
        raise OSError(message)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", failing)
    options = HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1")
    with pytest.raises(MemoryError if memory else ReadError):
        _read_hyperslab(buffer, path=_PATH, options=options)


def _run(code: str, *args: str) -> subprocess.CompletedProcess[bytes]:
    """Run Python code in a fresh isolated interpreter (libhdf5 never fails in this process).

    Returns:
        subprocess.CompletedProcess[bytes]: The finished process.
    """
    return subprocess.run(  # noqa: S603  # fixed argv, the interpreter running the tests
        [sys.executable, "-I", "-c", code, *args], capture_output=True, check=False, timeout=120
    )


_UNDER_LIMIT: Final = (
    "import io, sys\n"
    "from spectrafit.reading import HyperslabOptions, ReadError, Span\n"
    "from spectrafit.reading._hdf5_child import ChildConfig, _limit\n"
    "from spectrafit.reading.nexus import _slab\n"
    "data = open(sys.argv[1], 'rb').read()\n"
    "_limit(ChildConfig(file_bytes=len(data), memory_bytes=2**28, cpu_seconds=60))\n"
    "selection = (Span(stop=2),)\n"
    "options = HyperslabOptions(dataset='/y', selection=selection, max_read_bytes=2**30,"
    " value_unit='1')\n"
    "try:\n"
    "    _slab(io.BytesIO(data), options, memory_bytes=int(sys.argv[2]))\n"
    "except MemoryError as error:\n"
    "    sys.stderr.write(str(error))\n"
    "    sys.exit(0)\n"
    "except ReadError as error:\n"
    "    sys.stderr.write(str(error))\n"
    "    sys.exit(3)\n"
    "sys.exit(4)\n"
)
"""Read two points of the file under the child's address-space limit (256 MiB above the start
and the file) with a memory budget of ``argv[2]`` bytes (0: no budget check); exit 0 on
`MemoryError`, 3 on `ReadError` (its text on stderr), 4 if the read succeeds."""


@pytest.mark.skipif(sys.platform != "linux", reason="the address-space limit is Linux only")
def test_a_filter_failing_under_the_address_space_limit_is_a_typed_refusal(
    tmp_path: Path,
) -> None:
    """Libhdf5 decoding under the child's RLIMIT_AS.

    A 512 MiB gzip chunk of zeros (about 0.5 MB stored, not a bomb: the check inflates it to
    its declared size and passes it) read under a limit of 256 MiB above the start. Without a
    budget check libhdf5's deflate filter fails to grow its buffer; HDF5 2.0.0 does not keep a
    filter's own errors, so h5py 3.16 reports only "filter returned failure during read" (seen
    in a python:3.13-slim container), the text a damaged stream gives too: a
    `ReadError` from libhdf5's failure, not the check's "inflates". With the child's budget the
    same read is a `MemoryError` before libhdf5 decodes anything. If a later libhdf5 names the
    allocation, the first run exits 0: then expect `MemoryError` there again. Linux only.
    """
    points = 2**26
    compressor = zlib.compressobj(9)
    block = bytes(_MIB)
    stream = b"".join(compressor.compress(block) for _ in range(points * 8 // _MIB))
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        dataset = file.create_dataset(
            "y", shape=(points,), dtype="<f8", chunks=(points,), compression="gzip"
        )
        dataset.id.write_direct_chunk((0,), stream + compressor.flush())
    path = tmp_path / "large-chunk.h5"
    path.write_bytes(buffer.getvalue())
    unchecked = _run(_UNDER_LIMIT, str(path), "0")
    shown = unchecked.stderr.decode()[-2000:]
    assert unchecked.returncode == 3, (unchecked.returncode, shown)
    assert "structure is damaged" in shown  # libhdf5 failed, not the check ("inflates")
    budgeted = _run(_UNDER_LIMIT, str(path), str(2**28))
    assert budgeted.returncode == 0, (budgeted.returncode, budgeted.stderr.decode()[-2000:])


def _child_with(config: child.ChildConfig) -> subprocess.CompletedProcess[bytes]:
    """Run the real child module on one config frame and an empty input.

    Returns:
        subprocess.CompletedProcess[bytes]: The finished child.
    """
    frame = child.FRAME.pack(len(body := config.model_dump_json().encode())) + body
    return subprocess.run(  # noqa: S603  # our own interpreter and module, no shell
        list(entry._CHILD_ARGV),  # noqa: SLF001  # the argv of the real child
        input=frame,
        capture_output=True,
        check=False,
        timeout=60,
    )


@pytest.mark.skipif(sys.platform != "linux", reason="the orphan check runs on Linux only")
def test_a_child_whose_parent_is_already_gone_exits_as_an_orphan() -> None:
    """A parent pid that is not the child's parent ends it with `EXIT_ORPHAN`."""
    config = child.ChildConfig(
        file_bytes=0, memory_bytes=0, cpu_seconds=5, parent_pid=os.getpid() + 1
    )
    done = _child_with(config)
    assert done.returncode == child.EXIT_ORPHAN
    assert done.stdout == b""  # no "ready" frame


@pytest.mark.skipif(sys.platform != "linux", reason="the parent-death signal is Linux only")
def test_a_refused_parent_death_signal_ends_the_child_at_its_start() -> None:
    """If prctl refuses PR_SET_PDEATHSIG, `_limit` raises before h5py loads."""
    code = (
        "import ctypes, sys\n"
        "from spectrafit.reading._hdf5_child import ChildConfig, _limit\n"
        "class Refusing:\n"
        "    def __init__(self, *args, **options):\n"
        "        pass\n"
        "    def prctl(self, *args):\n"
        "        return -1\n"
        "ctypes.CDLL = Refusing\n"
        "try:\n"
        "    _limit(ChildConfig(file_bytes=0, memory_bytes=0, cpu_seconds=30))\n"
        "except OSError:\n"
        "    sys.exit('h5py' in sys.modules and 5 or 0)\n"
        "sys.exit(3)\n"
    )
    done = _run(code)
    assert done.returncode == 0, done.stderr.decode()[-2000:]


def test_an_orphan_exit_is_reported_as_a_start_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """On the caller's side, on every platform: exit code 4 names the parent, not a crash."""
    _stub(monkeypatch, f"r(); os._exit({child.EXIT_ORPHAN})\n")
    with pytest.raises(Hdf5ProcessError) as raised:
        open_hdf5(b"x" * 16, path=_PATH)
    assert raised.value.cause == "start"
    assert "parent gone" in raised.value.problem


def test_every_child_is_started_by_the_one_launcher_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On every platform the starting thread outlives the thread that opened.

    On Linux the parent-death signal follows the starting thread; this checks the thread
    itself, which the finished-thread test cannot see on macOS.
    """
    starters: list[threading.Thread] = []
    original = entry._spawn  # noqa: SLF001  # the start this test watches

    def watched(env: dict[str, str]) -> "subprocess.Popen[bytes]":
        starters.append(threading.current_thread())
        return original(env)

    monkeypatch.setattr(entry, "_spawn", watched)
    _stub(monkeypatch, _SERVE + "r()\n")
    handles: list[entry.Hdf5File] = []
    opener = threading.Thread(target=lambda: handles.append(open_hdf5(b"x" * 16, path=_PATH)))
    opener.start()
    opener.join()
    handles.append(open_hdf5(b"x" * 16, path=_PATH))
    for handle in handles:
        handle.close()
    first, second = starters
    assert first is second
    assert first is not opener
    assert first is not threading.main_thread()
    assert first.is_alive()


@pytest.mark.skipif(sys.platform != "darwin", reason="the resident-size poll runs on macOS only")
def test_a_child_over_its_resident_size_is_killed_as_a_memory_breach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On macOS the caller polls the child's resident size; 256 MiB touched over a 64 MiB limit.

    The stub writes one byte per page (untouched zero pages are not resident on macOS). Red
    without the comparison: the call then ends at its deadline, cause ``deadline``.
    """
    grow = "x = bytearray(256 * 2**20)\nfor at in range(0, len(x), 4096):\n    x[at] = 1\n"
    _stub(monkeypatch, _SERVE + "r()\n" + grow + "time.sleep(60)\n")
    limits = Hdf5Limits(memory_bytes=64 * _MIB, deadline_s=10.0)
    with open_hdf5(b"x" * 16, path=_PATH, limits=limits) as handle:
        with pytest.raises(Hdf5ProcessError) as raised:
            handle.data_explain()
        assert raised.value.cause == "memory"
        assert _gone(handle.pid, _SLACK_S)


def _reply_of(shape: str) -> bytes:
    """Build an ``explained`` reply at the reply cap of one of the hostile shapes.

    Returns:
        bytes: The JSON frame, at most `MAX_HDF5_REPLY_BYTES`.
    """
    cap = entry.MAX_HDF5_REPLY_BYTES - 4096
    if shape == "attributes":
        attribute = {"name": "a", "value": "1"}
        count = cap // (len(json.dumps(attribute, separators=(",", ":"))) + 1)
        nodes = [{"path": "/", "kind": "group", "attributes": [attribute] * count}]
    elif shape == "nodes":
        node = {"path": "/", "kind": "other"}
        nodes = [node] * (cap // (len(json.dumps(node, separators=(",", ":"))) + 1))
    else:
        nodes = [{"path": "/", "kind": "dataset", "shape": [0] * (cap // 2)}]
    reply = {"status": "explained", "explain": {"n_bytes": 1, "nodes": nodes, "signals": []}}
    body = json.dumps(reply, separators=(",", ":")).encode()
    assert len(body) <= entry.MAX_HDF5_REPLY_BYTES
    return body


@pytest.mark.skipif(sys.platform == "win32", reason="no resource module on Windows")
@pytest.mark.parametrize("shape", ["attributes", "nodes", "shape"])
def test_a_reply_at_the_cap_keeps_the_callers_resident_peak_bounded(
    tmp_path: Path, shape: str
) -> None:
    """The caller's peak resident size, not its traced Python heap, per reply.

    A fresh process (the peak is a high-water mark) reads the frame, validates it as the caller
    does and copies the tree. A bound of 24x is too small for the ``nodes`` shape (macOS).
    """
    path = tmp_path / "reply.json"
    path.write_bytes(_reply_of(shape))
    code = (
        "import resource, sys\n"
        "from spectrafit.reading._hdf5_child import ChildReply\n"
        "body = open(sys.argv[1], 'rb').read()\n"
        "unit = 1 if sys.platform == 'darwin' else 1024\n"
        "base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "reply = ChildReply.model_validate_json(body)\n"
        "tree = reply.explain.model_copy(update={'n_bytes': 2})\n"
        "peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "sys.stdout.write(str((peak - base) * unit))\n"
    )
    done = _run(code, str(path))
    assert done.returncode == 0, done.stderr.decode()[-2000:]
    assert int(done.stdout) < entry.CALLER_PEAK_PER_REPLY_BYTES


def test_attribute_names_stop_at_the_tree_wide_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """The library libhdf5 hands over at most ``max_attributes + 1`` names, not all 1 000.

    Every platform: h5py's ``attrs`` iterator would collect every name first.
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.create_dataset("y", data=np.arange(3.0)).attrs.update(
            {f"a{number}": number for number in range(1000)}
        )
    handed: list[bytes] = []
    original = h5py.h5a.iterate

    def counted(
        target: object, func: Callable[[bytes], object], *args: object, **options: object
    ) -> object:
        def each(name: bytes, *rest: object) -> object:
            handed.append(name)
            return func(name, *rest)

        return original(target, each, *args, **options)

    monkeypatch.setattr(h5py.h5a, "iterate", counted)
    with pytest.raises(Hdf5TooLargeError, match="max_attributes"):
        _data_explain(buffer, max_attributes=10)
    assert len(handed) <= 11


def _chain(depth: int, links: int) -> bytes:
    """Build nested groups ``a/a/...``, each with many hard links to one dataset.

    Returns:
        bytes: The file; the walk pops ``a`` (sorted first) before the links of each level.
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w", libver="latest") as file:
        dataset = file.create_dataset("y", data=np.arange(3.0))
        group = file.require_group("a")
        for _ in range(depth):
            for number in range(links):
                group[f"l{number:03d}"] = dataset
            group = group.require_group("a")
    return buffer.getvalue()


def test_the_walk_pulls_no_more_names_than_the_node_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nested groups with 40 links each: the cap counts over all levels, not per level.

    Every platform: names taken from libhdf5 stay at ``max_nodes + 1``.
    """
    raw = _chain(depth=30, links=40)
    taken: list[str] = []
    original = h5py.Group.__iter__

    def counted(self: h5py.Group) -> Iterator[str]:
        for name in original(self):
            text = str(name)
            taken.append(text)
            yield text

    monkeypatch.setattr(h5py.Group, "__iter__", counted)
    with pytest.raises(Hdf5TooLargeError, match="max_nodes"):
        _data_explain(io.BytesIO(raw), max_nodes=20)
    assert len(taken) <= 21
    small = _chain(depth=2, links=3)  # 11 nodes: the cap still admits its limit
    assert len(_data_explain(io.BytesIO(small), max_nodes=11).nodes) == 11
    with pytest.raises(Hdf5TooLargeError, match="max_nodes"):
        _data_explain(io.BytesIO(small), max_nodes=10)


def test_a_launcher_that_does_not_start_the_child_in_time_is_a_start_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The wait for the launcher has the start budget.

    Every platform: without a budget a launcher 3 s late would make `open_hdf5` wait 3 s and
    succeed. The child started late is killed and reaped.
    """
    late: list[int] = []
    original = entry._spawn  # noqa: SLF001  # the start this test delays

    def slow(env: dict[str, str]) -> "subprocess.Popen[bytes]":
        time.sleep(3.0)
        process = original(env)
        late.append(process.pid)
        return process

    monkeypatch.setattr(entry, "_spawn", slow)
    _stub(monkeypatch, _SERVE + "r()\n")
    started = time.monotonic()
    with pytest.raises(Hdf5ProcessError) as raised:
        open_hdf5(b"x" * 16, path=_PATH, limits=Hdf5Limits(start_s=0.5))
    assert raised.value.cause == "start"
    assert time.monotonic() - started < 2.0
    end = time.monotonic() + 3.0 + _SLACK_S
    while not late and time.monotonic() < end:
        time.sleep(0.05)
    (pid,) = late
    assert _gone(pid, _SLACK_S)
