"""Fuzz the HDF5 readers: what their child runs on the bytes, and the way through it.

`test_raw_bytes_in_one_worker` and `test_mutated_seed_in_one_worker` run the whole profile, 500 or
10 000 examples, on the code that parses the bytes, in one interpreter (`tests.hdf5_worker`).
`test_raw_bytes` and `test_mutated_seed` give the bytes to `open_hdf5` and `read_kimopack_hdf5`,
the entry of every door. It returns, or it raises `ReadError`, `Hdf5TooLargeError`,
`TableTooLargeError` or `Hdf5ProcessError`: a crash or a hang of libhdf5 on an edited file is the
last one, within the deadline of `_LIMITS`. A twentieth of the profile's examples run there: each
one starts a child, about 0.3 s, so 10 000 examples of the four tests would take 3.5 hours.
"""

import contextlib
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests import hdf5_worker
from tests.fuzz_inputs import SEED_ROOT, edited, isolated, seeds
from tests.hdf5_worker import Hdf5Worker, Reader
from tests.timeresolved_fixtures import DELAYS, UNITS

from spectrafit.reading import (
    Hdf5Limits,
    Hdf5ProcessError,
    Hdf5TooLargeError,
    HyperslabOptions,
    Index,
    KimopackHdf5Options,
    ReadError,
    Span,
    open_hdf5,
    read_kimopack_hdf5,
)
from spectrafit.reading.columns import TableTooLargeError

fuzz = pytest.mark.fuzz

_PATH: Final = "data/f.h5"
_LIMITS: Final = Hdf5Limits(deadline_s=5.0)
_SLAB: Final = HyperslabOptions(dataset="/entry/data/counts", selection=(Index(at=0), Span()))
_KIMOPACK: Final = KimopackHdf5Options(units=UNITS, process=_LIMITS)
_REFUSALS: Final = (ReadError, Hdf5TooLargeError, TableTooLargeError, Hdf5ProcessError)
_FUZZ: Final = settings(deadline=None, max_examples=max(1, settings().max_examples // 20))
_WORKER: Final = Hdf5Worker()
_NAMES: Final[tuple[Reader, ...]] = ("kimopack_hdf5", "nexus")
_SLACK_S: Final = 10.0
"""Seconds beyond one deadline per call that a loaded machine may need."""


def _open(data: bytes) -> None:
    with open_hdf5(data, path=_PATH, limits=_LIMITS) as file:
        with contextlib.suppress(ReadError, Hdf5TooLargeError):
            file.data_explain()
        file.read_hyperslab(_SLAB)


def _kimopack(data: bytes) -> None:
    read_kimopack_hdf5(data, path=_PATH, options=_KIMOPACK)


_READS: Final[Mapping[str, Callable[[bytes], None]]] = {
    "nexus": _open,
    "kimopack_hdf5": _kimopack,
}
_FILES: Final = [path for name in _READS for path in sorted((SEED_ROOT / name).iterdir())]


@isolated
def check(reader: str, data: bytes) -> None:
    """Read bytes in a child process: a result or a documented refusal, in bounded time.

    Args:
        reader (str): The seed folder of the reader.
        data (bytes): The file.
    """
    started = time.monotonic()
    with contextlib.suppress(*_REFUSALS):
        _READS[reader](data)
    calls = 3
    assert time.monotonic() - started < calls * _LIMITS.deadline_s + _LIMITS.start_s + _SLACK_S


@fuzz
@pytest.mark.parametrize("reader", sorted(_READS))
@_FUZZ
@given(data=st.binary(max_size=2048).map(lambda tail: b"\x89HDF\r\n\x1a\n" + tail))
def test_raw_bytes(reader: str, data: bytes) -> None:
    """Bytes after the HDF5 signature, so that they reach the child."""
    check(reader, data)


@fuzz
@pytest.mark.parametrize("reader", sorted(_READS))
@_FUZZ
@given(draw=st.data())
def test_mutated_seed(reader: str, draw: st.DataObject) -> None:
    check(reader, draw.draw(edited(seeds(reader))))


@pytest.mark.parametrize("path", _FILES, ids=lambda path: f"{path.parent.name}/{path.name}")
def test_seed_replays(path: Path) -> None:
    check(path.parent.name, path.read_bytes())


@fuzz
@pytest.mark.parametrize("path", _FILES, ids=lambda path: f"{path.parent.name}/{path.name}")
def test_seed_replays_in_poe_fuzz(path: Path) -> None:
    check(path.parent.name, path.read_bytes())


@isolated
def check_in_worker(reader: Reader, data: bytes) -> None:
    """Read bytes in the shared interpreter: a result, a documented error, a crash or a hang.

    Args:
        reader (Reader): The seed folder of the reader.
        data (bytes): The file.
    """
    failure = _WORKER.failure(reader, data)
    assert not failure, failure


@pytest.fixture(scope="module", autouse=True)
def _worker() -> Iterator[None]:
    """End the shared interpreter after the last test of this file.

    Yields:
        None: While the tests run.
    """
    yield
    _WORKER.close()


@fuzz
@pytest.mark.parametrize("reader", _NAMES)
@settings(deadline=None)
@given(data=st.binary(max_size=2048).map(lambda tail: b"\x89HDF\r\n\x1a\n" + tail))
def test_raw_bytes_in_one_worker(reader: Reader, data: bytes) -> None:
    check_in_worker(reader, data)


@fuzz
@pytest.mark.parametrize("reader", _NAMES)
@settings(deadline=None)
@given(draw=st.data())
def test_mutated_seed_in_one_worker(reader: Reader, draw: st.DataObject) -> None:
    check_in_worker(reader, draw.draw(edited(seeds(reader))))


def test_the_worker_reports_an_untyped_exception_and_outlives_a_crash_and_a_hang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The size of the file chooses what a stand-in for the readers does."""
    program = """
import json, os, sys, time
print("ready", flush=True)
while line := sys.stdin.buffer.readline():
    size = json.loads(line)["size"]
    sys.stdin.buffer.read(size)
    if size == 1:
        os.abort()
    if size == 2:
        time.sleep(600)
    sys.stdout.write(json.dumps("OverflowError" if size == 3 else "") + "\\n")
    sys.stdout.flush()
"""
    monkeypatch.setattr(hdf5_worker, "_DEADLINE_S", 0.5)
    worker = Hdf5Worker(program)
    try:
        answers = [worker.failure("nexus", b"x" * size) for size in (0, 1, 0, 2, 0, 3, 0)]
    finally:
        worker.close()
    assert answers == ["", "", "", "", "", "OverflowError", ""]


def _assert_read(reader: Reader) -> None:
    assert _WORKER.answer(reader, seeds(reader)[0]) == ""  # None is a crash


@pytest.mark.parametrize("reader", _NAMES)
def test_the_worker_reads_the_seeds_in_the_watched_folder(reader: Reader) -> None:
    isolated(lambda: _assert_read(reader))()


def test_a_worker_that_does_not_start_is_no_crash_of_a_reader() -> None:
    with pytest.raises(AssertionError, match="did not start"):
        Hdf5Worker("raise ImportError").failure("nexus", b"")


def test_the_seeds_are_read_whole() -> None:
    """The edits start from files that both readers accept."""
    with open_hdf5(seeds("nexus")[0], path=_PATH, limits=_LIMITS) as file:
        assert file.read_hyperslab(_SLAB).value_unit == "counts"
    read = read_kimopack_hdf5(seeds("kimopack_hdf5")[0], path=_PATH, options=_KIMOPACK)
    assert len(read.signals) == DELAYS.size
