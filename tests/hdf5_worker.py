"""One interpreter that reads many HDF5 files, so that a fuzz test runs its full profile.

A child of `open_hdf5` costs about 0.3 s per file: 10 000 examples of one test would take 55
minutes. `Hdf5Worker` runs what that child runs on the bytes (`_data_explain`, `_read_hyperslab`,
`_read_frame`) for one file after another in the same interpreter, a few milliseconds each. It is
started again after a crash or a hang of libhdf5, which stay known outcomes.
"""

import contextlib
import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Final, Literal

_PROGRAM: Final = """
import contextlib, io, json, os, sys, tempfile, traceback
from spectrafit.reading import Hdf5TooLargeError, HyperslabOptions, Index, ReadError, Span
from spectrafit.reading import KimopackHdf5Options, MatrixLimits
from spectrafit.reading._kimopack_hdf5 import KimopackRequest, _read_frame
from spectrafit.reading.columns import TableTooLargeError
from spectrafit.reading.nexus import _data_explain, _read_hyperslab

slab = HyperslabOptions(dataset="/entry/data/counts", selection=(Index(at=0), Span()))
given = {name: KimopackHdf5Options.model_fields[name].default for name in ("key", "transpose")}
frame = KimopackRequest(limits=MatrixLimits(), **given)
reads = {
    "nexus": (
        lambda data: _data_explain(io.BytesIO(data)),
        lambda data: _read_hyperslab(io.BytesIO(data), path="data/f.nxs", options=slab),
    ),
    "kimopack_hdf5": (lambda data: _read_frame(io.BytesIO(data), frame),),
}
home = os.getcwd()
sys.stdout.write("ready\\n")
sys.stdout.flush()
while line := sys.stdin.buffer.readline():
    job = json.loads(line)
    data = sys.stdin.buffer.read(job["size"])
    os.chdir(job["work"])
    tempfile.tempdir = os.environ["TMPDIR"] = job["temp"]
    failure = ""
    for read in reads[job["reader"]]:
        try:
            read(data)
        except (ReadError, Hdf5TooLargeError, TableTooLargeError, MemoryError):
            pass
        except BaseException:
            failure = traceback.format_exc()
    os.chdir(home)
    sys.stdout.write(json.dumps(failure) + "\\n")
    sys.stdout.flush()
"""
_DEADLINE_S: Final = 10.0

type Reader = Literal["nexus", "kimopack_hdf5", "pdf_tables"]


class Hdf5Worker:
    """The interpreter, started at the first file; it ends with its standard input."""

    def __init__(self, program: str = _PROGRAM, deadline_s: float = _DEADLINE_S) -> None:
        """Prepare a worker.

        Args:
            program (str): What the interpreter runs; `tests.pdf_worker` gives the one for
                PDFs, and another one tests the worker itself.
            deadline_s (float): Seconds one file may take before the interpreter is killed.
        """
        self._program = program
        self._deadline_s = deadline_s
        self._process: subprocess.Popen[bytes] | None = None

    def failure(self, reader: Reader, data: bytes) -> str:
        """Read one file; an untyped exception is confirmed in a fresh interpreter.

        A product read always has a fresh interpreter, so what only follows from the files
        before it is no failure of the reader.

        Args:
            reader (Reader): Which reads.
            data (bytes): The file.

        Returns:
            str: The traceback of an untyped exception; empty for a result, a documented error,
                a crash or a hang.
        """
        if self.answer(reader, data) in {None, ""}:
            return ""
        self.close()
        return self.answer(reader, data) or ""

    def _started(self) -> subprocess.Popen[bytes]:
        """Start the interpreter and wait until it has imported the readers.

        Returns:
            subprocess.Popen[bytes]: The interpreter; one that does not get ready is an error of
                the worker and fails the test, never a crash of a reader.
        """
        process = subprocess.Popen(  # noqa: S603  # fixed argv, the interpreter of the tests
            [sys.executable, "-I", "-c", self._program],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=Path(__file__).parent,
        )
        assert process.stdout is not None
        ready = process.stdout.readline() == b"ready\n"
        if not ready:
            process.kill()
            process.communicate()
        assert ready, "the worker did not start"
        return process

    def answer(self, reader: Reader, data: bytes) -> str | None:
        """Send one file and wait for its answer.

        Args:
            reader (Reader): Which reads.
            data (bytes): The file.

        Returns:
            str | None: The traceback or ``""``; None when the interpreter died or was killed at
                the deadline.
        """
        process = self._process = self._process or self._started()
        assert process.stdin is not None
        assert process.stdout is not None
        job = {
            "reader": reader,
            "size": len(data),
            "work": str(Path.cwd()),
            "temp": tempfile.gettempdir(),
        }
        timer = threading.Timer(self._deadline_s, process.kill)
        timer.start()
        try:
            with contextlib.suppress(BrokenPipeError):
                process.stdin.write(json.dumps(job).encode() + b"\n" + data)
                process.stdin.flush()
            line = process.stdout.readline()
        finally:
            timer.cancel()
        if not line:
            self.close()
            return None
        return str(json.loads(line))

    def close(self) -> None:
        """End the interpreter; the next file starts another one."""
        process, self._process = self._process, None
        if process is None:
            return
        process.kill()
        with contextlib.suppress(BrokenPipeError):
            process.communicate()
