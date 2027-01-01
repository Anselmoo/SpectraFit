"""Open an HDF5 or NeXus file in a child process: the one entry of every door.

`open_hdf5` hashes the file's bytes once and starts one child process for the file (``python -I
-m spectrafit.reading._hdf5_child``, no shell), which gets the bytes over a pipe, never a path;
libhdf5 never runs on them in the calling process. `Hdf5File.data_explain`,
`Hdf5File.read_hyperslab` and the frame read of `read_kimopack_hdf5` go to that child; each
result carries the hash computed here, never one from the child. Closing the handle, leaving its
``with`` block or collecting it kills the
child. CLI, notebook and MCP call this function and own no worker or deadline.

Limits (`Hdf5Limits`):

- Start: the launcher thread starts the child within ``start_s`` (a child it starts later is
  killed and reaped), and the child imports its reader and reports ready within ``start_s``,
  apart from any call's deadline. Deadline: loading the bytes and every call finish within
  ``deadline_s``.
- CPU: the child allows itself ``ceil(deadline_s) + 1`` CPU seconds per call (POSIX), so the
  kernel ends a spinning hang even after this process is killed. On Linux the child also gets
  SIGKILL when its parent dies: every child is started from one launcher thread that lives as
  long as this process (Linux sends the signal when the starting thread ends), so a handle
  opened in a short-lived thread keeps its child. macOS has no parent-death signal: an orphan
  that spins is bounded by its CPU limit; one blocked in libhdf5 without spinning outlives a
  parent killed by SIGKILL until its input ends.
- Memory: the file size (the child holds one copy) plus ``memory_bytes`` above the child's start
  footprint. Linux: an address-space limit set in the child before h5py is imported; macOS: this
  process polls the child's resident size every `_POLL_S` and kills it over the limit (a poll
  that fails kills it too); Windows: no OS limit. On every platform the child refuses a read
  whose verified chunk bytes exceed ``memory_bytes`` before libhdf5 decodes it.
- Environment: the child gets only `CHILD_ENV_KEYS` of this process's environment, plus
  ``HDF5_PLUGIN_PRELOAD=::`` (no filter plugin is loaded) and one BLAS thread.
- Reply: one JSON frame is at most `MAX_HDF5_REPLY_BYTES`, checked on its length prefix before
  a byte of it is read; the child refuses an explanation over `MAX_HDF5_EXPLAIN_BYTES` as
  `Hdf5TooLargeError`, so the caller holds one bounded reply at a time.

A crash, a passed deadline or CPU limit, a memory breach or a frame that breaks the protocol
(over `MAX_HDF5_REPLY_BYTES`, cut, not valid, or with fields that do not match its status)
kills the child and raises `Hdf5ProcessError` naming the cause and the limit. An exception in
this process during a call (``KeyboardInterrupt``) kills and reaps the child too, before it
propagates. The handle is then dead: every later call raises the same refusal; nothing
restarts. A typed refusal of the reader (`ReadError`, `Hdf5TooLargeError`) leaves the child
running. A handle is not safe to share between threads.

The limits are chosen, not measured.
"""

import hashlib
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import suppress
from math import ceil
from types import TracebackType
from typing import IO, Final, Literal, NoReturn, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

from spectrafit.errors import SpectraFitError
from spectrafit.project import RawSignal, SourceFile
from spectrafit.reading._files import FrameOverCapError, ReadError
from spectrafit.reading._hdf5_child import (
    EXIT_MEMORY,
    EXIT_ORPHAN,
    ChildConfig,
    ChildReply,
    ChildRequest,
    read_frame,
    write_frames,
)
from spectrafit.reading._kimopack_hdf5 import Frame, KimopackRequest, _check_cells
from spectrafit.reading.columns import TableTooLargeError
from spectrafit.reading.nexus import (
    MAX_HDF5_BYTES,
    MAX_HDF5_BYTES_CEILING,
    MAX_HDF5_EXPLAIN_BYTES,
    ExplainOptions,
    Hdf5Explain,
    Hdf5ExtraMissingError,
    Hdf5TooLargeError,
    HyperslabOptions,
    _signal,
)

HDF5_DEADLINE_S: Final = 30.0  # chosen, not measured
"""Default wall-clock deadline of one call, loading the bytes included."""

HDF5_DEADLINE_CEILING_S: Final = 600.0  # chosen, not measured
"""Highest `deadline_s` an override may set."""

HDF5_START_S: Final = 30.0  # chosen, not measured
"""Default start budget: the child imports its reader and reports ready."""

HDF5_START_CEILING_S: Final = 120.0  # chosen, not measured
"""Highest `start_s` an override may set."""

HDF5_MEMORY_BYTES: Final = 2**30  # chosen, not measured
"""Default working memory of the child above its start footprint and the file."""

HDF5_MEMORY_CEILING_BYTES: Final = 16 * 2**30  # chosen, not measured
"""Highest `memory_bytes` an override may set."""

HDF5_INTERACTIVE_S: Final = 0.05  # chosen, not measured
"""The interactive budget of one small hyperslab round trip: 50 ms."""

MAX_HDF5_REPLY_BYTES: Final = MAX_HDF5_EXPLAIN_BYTES + 2**20  # chosen, not measured
"""The largest JSON frame accepted from the child, checked on its length prefix before a byte
of it is read; a larger one is a protocol refusal. It holds the largest explanation
(`MAX_HDF5_EXPLAIN_BYTES`) with its envelope and separators."""

CALLER_PEAK_PER_REPLY_BYTES: Final = 48 * MAX_HDF5_REPLY_BYTES  # chosen, not measured
"""The bound the tests hold the growth of the caller's peak resident size to while it decodes
one reply at the cap, whatever the reply holds: one Python object per few bytes of JSON at worst, so
a constant factor of the reply cap. Resident size, not the Python heap: pydantic-core allocates
outside it."""

CHILD_ENV_KEYS: Final = ("PATH", "SYSTEMROOT", "TMPDIR", "TEMP", "TMP")
"""The only variables of this process's environment a child gets;
``SYSTEMROOT`` is needed to start Python on Windows."""

_CHILD_ENV_FIXED: Final = (("HDF5_PLUGIN_PRELOAD", "::"), ("OPENBLAS_NUM_THREADS", "1"))
_CHILD_ARGV: Final = (sys.executable, "-I", "-m", "spectrafit.reading._hdf5_child")
_POLL_S: Final = 0.1  # chosen, not measured; macOS overshoots by one poll
_POLL_RSS: Final = sys.platform == "darwin"
_EXIT_WAIT_S: Final = 2.0
_ARRAYS: Final = {"slab": 2, "kimopack": 3}
"""How many raw array frames follow a reply of each status; none follow any other."""
_LAUNCHERS: Final[dict[int, ThreadPoolExecutor]] = {}
_LAUNCHERS_LOCK: Final = threading.Lock()

type Hdf5Cause = Literal[
    "start", "deadline", "cpu", "memory", "crash", "protocol", "closed", "interrupted"
]
"""Why the child of a handle is gone."""

type ReplyStatus = Literal["ready", "loaded", "explained", "slab", "kimopack"]
"""The status a call expects; ``refused`` is always accepted and raised as its refusal."""


class Hdf5ProcessError(SpectraFitError, RuntimeError):
    """The child process of an HDF5 file crashed, ran out of time or memory, or broke protocol.

    A sibling of `ReadError`, not a subclass, as `TableTooLargeError` is.

    Attributes:
        cause (Hdf5Cause): Why the child is gone; the message names the limit.
    """

    def __init__(self, cause: Hdf5Cause, problem: str, next_step: str) -> None:
        """Store the cause beside the problem and the next step.

        Args:
            cause (Hdf5Cause): Why the child is gone.
            problem (str): What happened, naming the limit.
            next_step (str): What the reader can do.
        """
        super().__init__(problem, next_step)
        self.args = (cause, problem, next_step)
        self.cause: Hdf5Cause = cause


class Hdf5Limits(BaseModel):
    """The limits of one opened file; each override is bounded by its ceiling.

    Attributes:
        max_bytes (int): The cap on the file size (default `MAX_HDF5_BYTES`).
        deadline_s (float): The wall-clock deadline of each call (default `HDF5_DEADLINE_S`).
        start_s (float): The start budget of the child (default `HDF5_START_S`).
        memory_bytes (int): The child's working memory above its start footprint and the file
            (default `HDF5_MEMORY_BYTES`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_bytes: int = Field(default=MAX_HDF5_BYTES, ge=1, le=MAX_HDF5_BYTES_CEILING)
    deadline_s: float = Field(default=HDF5_DEADLINE_S, gt=0, le=HDF5_DEADLINE_CEILING_S)
    start_s: float = Field(default=HDF5_START_S, gt=0, le=HDF5_START_CEILING_S)
    memory_bytes: int = Field(default=HDF5_MEMORY_BYTES, ge=2**20, le=HDF5_MEMORY_CEILING_BYTES)


class _Outcome(BaseModel):
    """What the exchange thread got: a reply and its arrays, or why it got none.

    Attributes:
        reply (ChildReply | None): The reply; None if the child closed its output.
        arrays (tuple[bytes, ...]): The axis and the values of a ``slab`` reply; the axis, the
            delays and the values of a ``kimopack`` reply.
        invalid (str | None): What broke the protocol, if anything.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    reply: ChildReply | None = None
    arrays: tuple[bytes, ...] = ()
    invalid: str | None = None


def _rss_bytes(pid: int) -> int | None:
    """Read the resident size of a process with ``ps`` (macOS has no ``/proc``).

    Args:
        pid (int): The process.

    Returns:
        int | None: Its resident bytes; None if ``ps`` is missing, times out or gives nothing.
    """
    try:
        done = subprocess.run(  # noqa: S603  # fixed argv, no shell
            ["/bin/ps", "-o", "rss=", "-p", str(pid)], capture_output=True, check=False, timeout=5
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = done.stdout.decode("ascii", "replace").strip()
    return int(text) * 1024 if text.isdigit() else None


def _launcher() -> ThreadPoolExecutor:
    """Give the one launcher thread of this process, which starts every child.

    Linux sends a child its parent-death signal when the thread that started it ends, so the
    starting thread must live as long as the process; after a fork the child process gets its
    own launcher.

    Returns:
        ThreadPoolExecutor: A one-thread executor.
    """
    with _LAUNCHERS_LOCK:
        launcher = _LAUNCHERS.get(os.getpid())
        if launcher is None:
            launcher = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spectrafit-hdf5")
            _LAUNCHERS[os.getpid()] = launcher
        return launcher


def _popen(seconds: float) -> "subprocess.Popen[bytes]":
    """Start a child from the launcher thread with the allowlisted environment.

    Args:
        seconds (float): How long to wait for the launcher thread (the start budget).

    Returns:
        'subprocess.Popen[bytes]': The child; one started after the wait ended (by the budget
            or an interrupt of this thread) is killed and reaped once it exists. A launcher
            that has not started the child within ``seconds`` raises `Hdf5ProcessError`
            (cause ``start``).
    """
    env = {key: os.environ[key] for key in CHILD_ENV_KEYS if key in os.environ}
    env.update(_CHILD_ENV_FIXED)
    future = _launcher().submit(_spawn, env)
    try:
        return future.result(timeout=seconds)
    except FutureTimeoutError:
        future.add_done_callback(_stop_started)
        problem = f"the HDF5 child process was not started within its start budget of {seconds:g} s"
        step = "check the system or raise start_s"
        failure = Hdf5ProcessError("start", problem, step)
        raise failure from None
    except BaseException:
        future.add_done_callback(_stop_started)
        raise


def _spawn(env: dict[str, str]) -> "subprocess.Popen[bytes]":
    """Start the child process (runs in the launcher thread).

    Args:
        env (dict[str, str]): Its whole environment.

    Returns:
        'subprocess.Popen[bytes]': The child, with pipes to its input and output.
    """
    return subprocess.Popen(  # noqa: S603  # our own interpreter and module, no shell
        _CHILD_ARGV,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
    )


def _stop_started(future: "Future[subprocess.Popen[bytes]]") -> None:
    """Kill and reap a child whose start was abandoned.

    Args:
        future ('Future[subprocess.Popen[bytes]]'): The start.
    """
    if not future.cancelled() and future.exception() is None:
        _stop(future.result())


def _stop(process: "subprocess.Popen[bytes]") -> None:
    """Kill a child and reap it, so its pid is gone; close the pipes.

    Args:
        process ('subprocess.Popen[bytes]'): The child.
    """
    if process.poll() is None:
        process.kill()
    process.wait()
    for pipe in (process.stdin, process.stdout):
        if pipe is not None:
            with suppress(OSError):  # a write cut by the kill cannot be flushed
                pipe.close()


def _exchange(
    process: "subprocess.Popen[bytes]", payloads: tuple[bytes, ...], array_cap: int
) -> _Outcome:
    """Write frames to the child and read one reply with its arrays (runs in a thread).

    Args:
        process ('subprocess.Popen[bytes]'): The child.
        payloads (tuple[bytes, ...]): The frames to send.
        array_cap (int): The most bytes one array frame may have.

    Returns:
        _Outcome: The reply and arrays, or why there is none.
    """
    pipe_in: IO[bytes] | None = process.stdin
    pipe_out: IO[bytes] | None = process.stdout
    if pipe_in is None or pipe_out is None:
        return _Outcome()
    arrays: tuple[bytes | None, ...] = ()
    try:
        write_frames(pipe_in, payloads)
        body = read_frame(pipe_out, MAX_HDF5_REPLY_BYTES)
        reply = None if body is None else ChildReply.model_validate_json(body)
        sizes = () if reply is None else _array_sizes(reply)
        arrays = tuple(read_frame(pipe_out, min(size, array_cap)) for size in sizes)
        if any(
            array is None or len(array) != size for array, size in zip(arrays, sizes, strict=True)
        ):
            return _Outcome(invalid="an array frame that is cut or over its cap")
    except (FrameOverCapError, ValidationError):  # an oversized frame, or a reply not valid
        problem = f"a reply that is over {MAX_HDF5_REPLY_BYTES} bytes, not valid or incomplete"
        return _Outcome(invalid=problem)
    except OSError:
        return _Outcome()
    return _Outcome(reply=reply, arrays=tuple(array for array in arrays if array is not None))


def _array_sizes(reply: ChildReply) -> tuple[int, ...]:
    """The byte size of each raw array frame that follows a reply, from its header.

    Args:
        reply (ChildReply): The reply.

    Returns:
        tuple[int, ...]: Two sizes after a ``slab``, three after a ``kimopack``, none otherwise.
    """
    if reply.slab is not None:
        return (reply.slab.points * 8,) * _ARRAYS["slab"]
    if reply.kimopack is not None:
        delays, points = reply.kimopack.delays, reply.kimopack.axis_points
        return (points * 8, delays * 8, delays * points * 8)
    return ()


_REFUSALS: Final = {
    "read": ReadError,
    "too_large": Hdf5TooLargeError,
    "table_too_large": TableTooLargeError,
    "extra_missing": Hdf5ExtraMissingError,
}
"""The class of each typed refusal a child can report; it is raised here with the same text."""


class Hdf5File(BaseModel):
    """An HDF5 or NeXus file opened by `open_hdf5`, served by its own child process.

    Attributes:
        source (SourceFile): The project-relative path and the content hash of the bytes.
        n_bytes (int): The size of the file.
        limits (Hdf5Limits): The limits of the child.
        _process ('subprocess.Popen[bytes] | None'): The child.
        _finalizer ('weakref.finalize[[subprocess.Popen[bytes]], Hdf5File] | None'): Kills and
            reaps the child once: on close, on a failure, at collection or at exit.
        _failure (Hdf5ProcessError | None): The refusal every call raises once the child is gone.
        _rss_limit (int): The resident-size limit polled on macOS; 0 elsewhere.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: SourceFile
    n_bytes: int
    limits: Hdf5Limits
    _process: "subprocess.Popen[bytes] | None" = PrivateAttr(default=None)
    _finalizer: "weakref.finalize[[subprocess.Popen[bytes]], Hdf5File] | None" = PrivateAttr(
        default=None
    )
    _failure: Hdf5ProcessError | None = PrivateAttr(default=None)
    _rss_limit: int = PrivateAttr(default=0)

    @property
    def pid(self) -> int | None:
        """The process id of the child; None before the start.

        Returns:
            int | None: The pid; after a close it names a process that is gone.
        """
        return None if self._process is None else self._process.pid

    def __enter__(self) -> Self:
        """Use the handle in a ``with`` block.

        Returns:
            Self: The handle.
        """
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Close the handle at the end of the ``with`` block."""
        self.close()

    def close(self) -> None:
        """Kill and reap the child; later calls raise `Hdf5ProcessError` (cause ``closed``)."""
        if self._failure is None:
            closed = "the HDF5 file was closed"
            self._failure = Hdf5ProcessError("closed", closed, "open the file again")
        if self._finalizer is not None:
            self._finalizer()

    def _fail(self, cause: Hdf5Cause, problem: str) -> NoReturn:
        """Kill the child, make the handle dead and raise its `Hdf5ProcessError`.

        Every later call raises the same refusal again.

        Args:
            cause (Hdf5Cause): Why.
            problem (str): What happened, naming the limit.
        """
        failure = Hdf5ProcessError(cause, problem, "check the file or raise the limit")
        self._failure = failure
        if self._finalizer is not None:
            self._finalizer()
        raise failure

    def _memory_problem(self) -> str:
        """Name the memory limit in bytes (file size + ``memory_bytes`` above the start).

        Returns:
            str: The problem text.
        """
        return (
            f"the HDF5 child passed its memory limit of {self.n_bytes + self.limits.memory_bytes}"
        )

    def _ended(self, process: "subprocess.Popen[bytes]") -> NoReturn:
        """Fail the handle with the reason a child stopped answering, from its exit status.

        Args:
            process ('subprocess.Popen[bytes]'): The child.
        """
        try:
            code = process.wait(timeout=_EXIT_WAIT_S)
        except subprocess.TimeoutExpired:
            self._fail("protocol", "the HDF5 child process closed its output")
        cpu = ceil(self.limits.deadline_s) + 1
        if code == EXIT_MEMORY:
            self._fail("memory", self._memory_problem())
        if code == EXIT_ORPHAN:
            self._fail("start", "the HDF5 child process found its parent gone")
        if code < 0 and -code == getattr(signal, "SIGXCPU", 0):
            self._fail("cpu", f"the HDF5 child process passed its CPU limit of {cpu} s")
        self._fail("crash", f"the HDF5 child process crashed (exit status {code})")

    def _call(
        self,
        payloads: tuple[bytes, ...],
        *,
        expect: ReplyStatus,
        seconds: float,
        cause: Hdf5Cause,
        array_cap: int = 0,
    ) -> tuple[ChildReply, tuple[bytes, ...]]:
        """Send frames and wait for one reply under a deadline, watching the memory limit.

        Args:
            payloads (tuple[bytes, ...]): The frames to send.
            expect (ReplyStatus): The status of the reply; any other but ``refused`` is a
                protocol failure.
            seconds (float): The deadline.
            cause (Hdf5Cause): The cause named when the deadline passes.
            array_cap (int): The most bytes one array frame may have.

        Returns:
            tuple[ChildReply, tuple[bytes, ...]]: The reply and its arrays; a ``refused`` reply
                is raised as its typed refusal (`ReadError`, `Hdf5TooLargeError`,
                `TableTooLargeError`, `Hdf5ExtraMissingError`).

        Raises:
            Hdf5ProcessError: On a dead handle, a crash, a passed deadline, CPU or memory limit,
                or a broken frame; the child is killed.

        Anything else raised here during the wait (``KeyboardInterrupt``) propagates after the
        child is killed and reaped; the handle is then dead (cause ``interrupted``).
        """
        process = self._process
        if self._failure is not None or process is None:
            failure = self._failure or Hdf5ProcessError("closed", "no child", "open the file")
            raise Hdf5ProcessError(failure.cause, failure.problem, failure.next_step)
        try:
            outcome = self._wait(process, payloads, seconds, cause, array_cap)
        except Hdf5ProcessError:
            raise
        except BaseException:
            interrupted = "a call to the HDF5 child process was interrupted"
            self._failure = Hdf5ProcessError("interrupted", interrupted, "open the file again")
            if self._finalizer is not None:
                self._finalizer()
            raise
        if outcome.invalid is not None:
            self._fail("protocol", f"the HDF5 child process sent {outcome.invalid}")
        reply = outcome.reply
        if reply is None:
            self._ended(process)
        if reply.refusal is not None:
            raise _REFUSALS[reply.refusal](reply.problem, reply.next_step)
        if reply.status != expect or len(outcome.arrays) != _ARRAYS.get(expect, 0):
            self._fail("protocol", f"the HDF5 child process sent {reply.status!r}, not {expect!r}")
        return reply, outcome.arrays

    def _wait(
        self,
        process: "subprocess.Popen[bytes]",
        payloads: tuple[bytes, ...],
        seconds: float,
        cause: Hdf5Cause,
        array_cap: int,
    ) -> _Outcome:
        """Run the exchange in a thread and wait for it, polling the deadline and the memory.

        Args:
            process ('subprocess.Popen[bytes]'): The child.
            payloads (tuple[bytes, ...]): The frames to send.
            seconds (float): The deadline.
            cause (Hdf5Cause): The cause named when the deadline passes.
            array_cap (int): The most bytes one array frame may have.

        Returns:
            _Outcome: What the exchange got.
        """
        box: queue.Queue[_Outcome] = queue.Queue(maxsize=1)
        thread = threading.Thread(
            target=lambda: box.put(_exchange(process, payloads, array_cap)), daemon=True
        )
        thread.start()
        end = time.monotonic() + seconds
        while True:
            try:
                return box.get(timeout=_POLL_S)
            except queue.Empty:
                pass
            if self._rss_limit:
                resident = _rss_bytes(process.pid)
                if resident is None and process.poll() is None:
                    self._fail("memory", "the memory of the HDF5 child could not be measured")
                if resident is not None and resident > self._rss_limit:
                    self._fail("memory", self._memory_problem())
            if time.monotonic() > end:
                what = "start budget" if cause == "start" else "deadline"
                self._fail(cause, f"the HDF5 child process passed its {what} of {seconds:g} s")

    def _start(self, data: bytes) -> None:
        """Start the child, set its limits and hand it the bytes.

        Args:
            data (bytes): The file's bytes.
        """
        process = _popen(self.limits.start_s)
        self._process = process
        self._finalizer = weakref.finalize(self, _stop, process)
        config = ChildConfig(
            file_bytes=len(data),
            memory_bytes=self.limits.memory_bytes,
            cpu_seconds=ceil(self.limits.deadline_s) + 1,
            parent_pid=os.getpid(),
        )
        payload = (config.model_dump_json().encode(),)
        self._call(payload, expect="ready", seconds=self.limits.start_s, cause="start")
        if _POLL_RSS:
            base = _rss_bytes(process.pid)
            if base is None:
                self._fail("memory", "the memory of the HDF5 child could not be measured")
            self._rss_limit = base + len(data) + self.limits.memory_bytes
        self._call((data,), expect="loaded", seconds=self.limits.deadline_s, cause="deadline")

    def data_explain(self, options: ExplainOptions | None = None) -> Hdf5Explain:
        """Explain the file: its tree, attributes and NXdata signals, read in the child.

        Args:
            options (ExplainOptions | None): The caps; None takes the defaults.

        Returns:
            Hdf5Explain: The tree, with ``sha256`` and ``n_bytes`` set by this process. A file,
                tree or attribute over its cap raises `Hdf5TooLargeError`; a damaged file
                `ReadError`; a child that fails `Hdf5ProcessError`.
        """
        payload = ChildRequest(explain=options or ExplainOptions()).model_dump_json().encode()
        seconds = self.limits.deadline_s
        reply, _ = self._call((payload,), expect="explained", seconds=seconds, cause="deadline")
        if reply.explain is None:  # pragma: no cover  # ChildReply ties the tree to the status
            self._fail("protocol", "the HDF5 child process answered without a tree")
        update = {"sha256": self.source.sha256, "n_bytes": self.n_bytes}
        return reply.explain.model_copy(update=update)

    def read_hyperslab(self, options: HyperslabOptions) -> RawSignal:
        """Read one line of a signal dataset in the child, as an L0 `RawSignal`.

        Args:
            options (HyperslabOptions): The dataset, the selection and the caps.

        Returns:
            RawSignal: The selected points; its source carries the path given to `open_hdf5`
                and the hash computed by this process. Refusals as `data_explain`.
        """
        payload = ChildRequest(slab=options).model_dump_json().encode()
        seconds, cap = self.limits.deadline_s, options.max_points * 8
        reply, arrays = self._call(
            (payload,), expect="slab", seconds=seconds, cause="deadline", array_cap=cap
        )
        header = reply.slab
        if header is None or header.points > options.max_points:
            self._fail("protocol", "the HDF5 child process answered without a valid hyperslab")
        axis, values = (np.frombuffer(array, dtype="<f8").copy() for array in arrays)
        return _signal(header, axis, values, path=self.source.path, sha256=self.source.sha256)

    def _read_kimopack(self, request: KimopackRequest) -> Frame:
        """Read the pandas frame of a KiMoPack project in the child (for `read_kimopack_hdf5`).

        The counts of the header are checked against the caps of the request again here, so a
        child that broke its own check cannot hand this process a larger matrix.

        Args:
            request (KimopackRequest): The group, the orientation and the caps.

        Returns:
            Frame: The probe axis, the delays and the values (delays by axis points). Refusals
                as `data_explain`, a frame over a cap of the request `TableTooLargeError`.
        """
        payload = ChildRequest(kimopack=request).model_dump_json().encode()
        seconds, cap = self.limits.deadline_s, request.limits.max_bytes
        reply, arrays = self._call(
            (payload,), expect="kimopack", seconds=seconds, cause="deadline", array_cap=cap
        )
        header = reply.kimopack
        invalid = "the HDF5 child process answered without a valid frame"
        if header is None:  # pragma: no cover  # ChildReply ties the header to the status
            self._fail("protocol", invalid)
        try:
            _check_cells(header.delays, header.axis_points, request)
        except TableTooLargeError:
            self._fail("protocol", invalid + " (its counts are over the caps)")
        axis, delays, flat = (np.frombuffer(array, dtype="<f8").copy() for array in arrays)
        return axis, delays, flat.reshape(header.delays, header.axis_points)


def open_hdf5(data: bytes, *, path: str, limits: Hdf5Limits | None = None) -> Hdf5File:
    """Open an HDF5 or NeXus file in its own child process.

    Args:
        data (bytes): The file's bytes; hashed here once.
        path (str): The project-relative path recorded as the source of every signal.
        limits (Hdf5Limits | None): The limits; None takes the defaults.

    Returns:
        Hdf5File: The handle, with the child started and the bytes loaded. Use it in a ``with``
            block or call `Hdf5File.close`. A child that cannot import h5py raises
            `Hdf5ExtraMissingError`; one that does not start in time or fails while loading the
            bytes `Hdf5ProcessError`.

    Raises:
        Hdf5TooLargeError: If the file is over ``limits.max_bytes``; no child is started.
        ReadError: If the path is not portable.
    """
    limits = limits or Hdf5Limits()
    if len(data) > limits.max_bytes:
        problem = f"the file has {len(data)} bytes, over the cap of {limits.max_bytes}"
        raise Hdf5TooLargeError(problem + " (option max_bytes)", "cut the file or raise max_bytes")
    try:
        source = SourceFile(path=path, sha256="sha256:" + hashlib.sha256(data).hexdigest())
    except ValidationError:
        problem, step = "the path is not portable", "give a project-relative path"
        raise ReadError(problem, step) from None
    handle = Hdf5File(source=source, n_bytes=len(data), limits=limits)
    try:
        handle._start(data)  # noqa: SLF001  # the factory of the handle
    except BaseException:
        handle.close()
        raise
    return handle
