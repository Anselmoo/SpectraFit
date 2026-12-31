"""Fuzz the HDF5/NeXus reader in a subprocess: a result or a documented error.

Every case runs the private in-process `data_explain` and `read_hyperslab` in another interpreter
with a deadline, as libhdf5 crashes or hangs on some edited files (the entry
`open_hdf5` turns those into `Hdf5ProcessError`). A crash or hang is that
known outcome and passes; an untyped exception fails. A `MemoryError` is documented too: the
reader raises it when libhdf5 reports a failed allocation, and the child of `open_hdf5` exits on
it with its memory code.
Marked ``fuzz`` (`poe fuzz`); the whole profile runs, as the cases share one interpreter
(`tests.hdf5_worker`) that is started again after a crash; an untyped exception is confirmed in a
fresh one. A case reaches the test as `_Edited`, whose
repr is its length and hash: the repr of 11 kB of bytes exceeds Hypothesis' 30 kB limit, and the
warning it raises under ``filterwarnings = error`` would replace the failure it reports.
"""

import hashlib
import subprocess
import sys
from collections.abc import Iterator
from typing import Final, override

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict
from tests.fuzz_inputs import isolated, seeds
from tests.hdf5_worker import Hdf5Worker

pytestmark = []

_DEADLINE_S: Final = 10.0
_CHILD: Final = """
import io, sys
from spectrafit.reading import Hdf5TooLargeError, HyperslabOptions, Index, ReadError, Span
from spectrafit.reading.nexus import _data_explain as data_explain
from spectrafit.reading.nexus import _read_hyperslab as read_hyperslab
data = sys.stdin.buffer.read()
options = HyperslabOptions(dataset="/entry/data/counts", selection=(Index(at=0), Span()))
for read in (lambda: data_explain(io.BytesIO(data)),
             lambda: read_hyperslab(io.BytesIO(data), path="data/f.nxs", options=options)):
    try:
        read()
    except (ReadError, Hdf5TooLargeError, MemoryError):
        pass
"""
_WORKER: Final = Hdf5Worker()


def _seed() -> bytes:
    """Read the kept NeXus file: a chunked gzip signal, an axis, text attributes, a soft link.

    Returns:
        bytes: The file.
    """
    return seeds("nexus")[0]


@isolated
def _check(data: bytes, *, strict: bool = False) -> None:
    """Run the reader on ``data`` in a fresh interpreter; fail only on an untyped exception.

    ``strict`` also fails a crash or a hang: the child must exit 0.
    """
    try:
        done = subprocess.run(  # noqa: S603  # fixed argv, the interpreter running the tests
            [sys.executable, "-I", "-c", _CHILD],
            input=data,
            capture_output=True,
            timeout=_DEADLINE_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        assert not strict, "the reader hung"
        return  # a libhdf5 hang, a known outcome
    allowed = 0 if strict else min(done.returncode, 0)  # < 0: death by a signal
    assert done.returncode == allowed, done.stderr.decode(errors="replace")


class _Edited(BaseModel):
    """An edited seed with a short repr, so Hypothesis can report the case that failed."""

    model_config = ConfigDict(frozen=True)

    data: bytes

    @override
    def __repr__(self) -> str:
        """Name the length and the SHA-256 of the bytes, never the bytes.

        Returns:
            str: The repr.
        """
        return f"_Edited({len(self.data)} bytes, sha256 {hashlib.sha256(self.data).hexdigest()})"


@st.composite
def _edited(draw: st.DrawFn) -> _Edited:
    """Apply 1 to 8 random edits to the seed: flip a byte, insert, delete or truncate.

    Returns:
        _Edited: The edited seed.
    """
    data = bytearray(_seed())
    for _ in range(draw(st.integers(min_value=1, max_value=8))):
        if not data:
            break
        at = draw(st.integers(min_value=0, max_value=len(data) - 1))
        match draw(st.sampled_from(["flip", "insert", "delete", "truncate"])):
            case "flip":
                data[at] ^= draw(st.integers(min_value=1, max_value=255))
            case "insert":
                data[at:at] = draw(st.binary(min_size=1, max_size=8))
            case "delete":
                del data[at : at + draw(st.integers(min_value=1, max_value=8))]
            case _:
                del data[max(at, 1) :]
    return _Edited(data=bytes(data))


@pytest.fixture(scope="module", autouse=True)
def _worker() -> Iterator[None]:
    """End the shared interpreter after the last test of this file.

    Yields:
        None: While the tests run.
    """
    yield
    _WORKER.close()


@isolated
def _check_in_worker(data: bytes) -> None:
    """Run the reader on ``data`` in the shared interpreter; fail only on an untyped exception."""
    failure = _WORKER.failure("nexus", data)
    assert not failure, failure


@pytest.mark.fuzz
@settings(deadline=None)
@given(data=_edited())
def test_an_edited_nexus_file_gives_a_result_or_a_documented_error(data: _Edited) -> None:
    _check_in_worker(data.data)


def test_the_check_passes_the_seed_and_fails_an_untyped_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The check itself: the seed and a cut seed pass, an untyped exception fails."""
    _check(_seed(), strict=True)
    _check(_seed()[:100], strict=True)
    monkeypatch.setattr(sys.modules[__name__], "_CHILD", "raise OverflowError")
    with pytest.raises(AssertionError, match="OverflowError"):
        _check(_seed())
