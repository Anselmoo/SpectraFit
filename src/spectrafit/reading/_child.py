"""Shared pieces of a reader's child process: frames, environment, limits, resident size.

The PDF render child and the PDF text child use them. The HDF5 reader (``hdf5.py`` and
``_hdf5_child.py``) follows the same pattern with its own copies.

A frame is an 8-byte little-endian length and the payload; the length prefix is checked
against a cap before a byte of the payload is read.

Both PDF children follow one life cycle. The caller starts ``python -I -m <module>`` with
`spawn` (no shell, the allowlisted environment of `child_env`, stderr discarded) and sends a
`ChildConfig`; the child (`serve`) sets its CPU limit (`renew_cpu`) and, on Linux, its
parent-death signal (`die_with_parent`), imports its parser and reports ready, then gets one
request and the file's bytes and answers. The caller runs the exchange in a thread and
`supervise` polls it: the start budget until ready, the wall-clock deadline, and the resident
size against the ready footprint plus a memory budget (``/proc`` on Linux, ``ps`` on macOS; no
bound on Windows). A child that passes a limit is killed and reaped and `ChildStopError` names
the cause; `ended` names it from the exit status of a child that closed its output.
"""

import os
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from math import ceil
from typing import IO, Final, Literal, NoReturn

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.errors import SpectraFitError
from spectrafit.reading._files import FrameOverCapError

FRAME: Final = struct.Struct("<Q")
"""The length prefix of every frame."""


EXIT_MEMORY: Final = 3
"""The exit code of a child that ran out of memory."""

EXIT_ORPHAN: Final = 4
"""The exit code of a child whose parent was gone before the parent-death signal was set."""

CHILD_ENV_KEYS: Final = ("PATH", "SYSTEMROOT", "TMPDIR", "TEMP", "TMP")
"""The only variables of the caller's environment a child gets; ``SYSTEMROOT`` starts Python
on Windows."""

POLL_S: Final = 0.05
"""Seconds between two polls of a child's deadline and resident size."""

POLL_RSS: Final = sys.platform in {"linux", "darwin"}
"""Platforms where the caller reads a child's resident size."""

EXIT_WAIT_S: Final = 2.0
"""Seconds a child that closed its output may take to exit before it counts as a protocol
failure."""

REQUEST_CAP: Final = 2**16
"""The largest config or request frame a child accepts."""

type Cause = Literal["start", "deadline", "cpu", "memory", "crash", "protocol"]
"""Why a child was stopped; the same values as ``spectrafit.reading.pdf_tables.ProcessCause``."""


class ChildConfig(BaseModel):
    """The first frame: the limits the child sets on itself.

    Attributes:
        file_bytes (int): The size of the file, the cap of its frame.
        cpu_seconds (int): The CPU seconds the child may use.
        parent_pid (int): The process id of the caller; 0 skips the orphan check.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    file_bytes: int = Field(ge=0)
    cpu_seconds: int = Field(ge=1)
    parent_pid: int = Field(default=0, ge=0)


class Watch(BaseModel):
    """The limits `supervise` holds a child to.

    Attributes:
        what (str): The child, for messages, e.g. ``"PDF text child"``.
        start_s (float): Seconds it may take to report ready.
        deadline (float): When it is killed, on the ``time.monotonic`` clock.
        deadline_text (str): The deadline as the message names it.
        memory (int): Bytes it may grow above its resident size at ready.
        cpu (int): Its CPU limit in seconds, for the message of `ended`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    what: str
    start_s: float
    deadline: float
    deadline_text: str
    memory: int = Field(ge=0)
    cpu: int = Field(ge=1)


class ChildStopError(SpectraFitError, RuntimeError):
    """A child passed a limit, crashed or broke the protocol; it has been killed and reaped.

    A reader turns it into its own error with the same cause.

    Attributes:
        cause (Cause): Why it was stopped.
    """

    def __init__(self, cause: Cause, problem: str) -> None:
        """Store the cause beside the problem, built by the caller, never by the child.

        Args:
            cause (Cause): Why the child was stopped.
            problem (str): What happened, naming the limit.
        """
        super().__init__(problem, "check the input, or raise the limit named in the message")
        self.args = (cause, problem)
        self.cause: Cause = cause


def read_frame(stream: IO[bytes], cap: int) -> bytes | None:
    """Read one frame.

    Args:
        stream (IO[bytes]): The pipe.
        cap (int): The largest payload accepted.

    Returns:
        bytes | None: The payload; None at the end of the input or for a cut frame.

    Raises:
        FrameOverCapError: If the frame announces more than ``cap`` bytes; nothing more is read.
    """
    head = stream.read(FRAME.size)
    if len(head) != FRAME.size:
        return None
    (size,) = FRAME.unpack(head)
    if size > cap:
        problem = f"a frame of {size} bytes is over the cap of {cap}"
        raise FrameOverCapError(
            problem, "stop reading this stream; the other side broke the protocol"
        )
    payload = stream.read(size)
    return payload if len(payload) == size else None


def write_frames(stream: IO[bytes], payloads: list[bytes] | tuple[bytes, ...]) -> None:
    """Write frames and flush: each length prefix and payload apart, so no payload is copied.

    Args:
        stream (IO[bytes]): The pipe.
        payloads (list[bytes] | tuple[bytes, ...]): The payloads.
    """
    for payload in payloads:
        stream.write(FRAME.pack(len(payload)))
        stream.write(payload)
    stream.flush()


def child_env(fixed: tuple[tuple[str, str], ...] = ()) -> dict[str, str]:
    """Return the whole environment of a child: the allowlisted keys plus fixed values.

    Args:
        fixed (tuple[tuple[str, str], ...]): Variables set for every child.

    Returns:
        dict[str, str]: The environment.
    """
    env = {key: os.environ[key] for key in CHILD_ENV_KEYS if key in os.environ}
    env.update(fixed)
    return env


def cpu_budget(seconds: float) -> int:
    """Return the CPU seconds of a child that may run ``seconds`` of wall-clock time: one more.

    So the kernel ends a child that spins after its caller is gone, and the caller's own
    deadline ends it first while the caller lives.

    Args:
        seconds (float): The wall-clock seconds the child may run.

    Returns:
        int: The CPU limit, at least 1.
    """
    return max(ceil(seconds), 0) + 1


def renew_cpu(seconds: int) -> None:
    """Allow ``seconds`` more CPU time than used so far (POSIX; elsewhere nothing).

    Args:
        seconds (int): The CPU budget.
    """
    if sys.platform == "win32":
        return
    import resource  # noqa: PLC0415  # POSIX only

    used = ceil(sum(os.times()[:2]))
    hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
    soft = used + seconds
    resource.setrlimit(
        resource.RLIMIT_CPU, (soft if hard == resource.RLIM_INFINITY else min(soft, hard), hard)
    )


def die_with_parent(parent_pid: int) -> None:
    """On Linux, get SIGKILL when the parent ends; exit at once if it is already gone.

    Args:
        parent_pid (int): The process id of the caller; 0 skips the orphan check.

    Raises:
        OSError: If Linux refuses the parent-death signal.
    """
    if sys.platform != "linux":
        return
    import ctypes  # noqa: PLC0415  # Linux only
    import signal  # noqa: PLC0415  # Linux only

    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL) != 0:  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), "the parent-death signal could not be set")
    if parent_pid and os.getppid() != parent_pid:  # the parent died first
        os._exit(EXIT_ORPHAN)


def rss_bytes(pid: int) -> int | None:
    """Read the resident size of a process: ``/proc`` on Linux, ``ps`` on macOS.

    Args:
        pid (int): The process.

    Returns:
        int | None: Its resident bytes; None where it cannot be read.
    """
    if sys.platform == "linux":
        try:
            with open(f"/proc/{pid}/statm", encoding="ascii") as statm:  # noqa: PTH123  # another process
                return int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            return None
    if sys.platform != "darwin":
        return None
    try:
        done = subprocess.run(  # noqa: S603  # fixed argv, no shell
            ["/bin/ps", "-o", "rss=", "-p", str(pid)], capture_output=True, check=False, timeout=5
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = done.stdout.decode("ascii", "replace").strip()
    return int(text) * 1024 if text.isdigit() else None


def stop(process: "subprocess.Popen[bytes]") -> None:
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


def spawn(argv: tuple[str, ...]) -> "subprocess.Popen[bytes]":
    """Start a child: no shell, the allowlisted environment, stderr discarded.

    Args:
        argv (tuple[str, ...]): Our interpreter, ``-I`` and the child's module.

    Returns:
        'subprocess.Popen[bytes]': The child, its stdin and stdout piped.
    """
    return subprocess.Popen(  # noqa: S603  # our own interpreter and module, no shell
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=child_env(),
    )


def halt(process: "subprocess.Popen[bytes]", cause: Cause, problem: str) -> NoReturn:
    """Kill and reap a child and raise why.

    Args:
        process ('subprocess.Popen[bytes]'): The child.
        cause (Cause): Why.
        problem (str): What happened, naming the limit.

    Raises:
        ChildStopError: Always.
    """
    stop(process)
    raise ChildStopError(cause, problem)


def ended(process: "subprocess.Popen[bytes]", watch: Watch) -> NoReturn:
    """Raise why a child stopped answering, from its exit status (a `ChildStopError`).

    Args:
        process ('subprocess.Popen[bytes]'): The child.
        watch (Watch): Its limits, for the message.
    """
    try:
        code = process.wait(timeout=EXIT_WAIT_S)
    except subprocess.TimeoutExpired:
        halt(process, "protocol", f"the {watch.what} closed its output")
    memory = f"the {watch.what} passed {watch.memory} bytes"
    if code == EXIT_MEMORY:
        halt(process, "memory", memory)
    if code == EXIT_ORPHAN:
        halt(process, "start", f"the {watch.what} found its caller gone")
    if code < 0 and -code == getattr(signal, "SIGXCPU", 0):
        halt(process, "cpu", f"the {watch.what} passed its CPU limit of {watch.cpu} s")
    halt(process, "crash", f"the {watch.what} crashed (exit status {code})")


def supervise[T](
    process: "subprocess.Popen[bytes]",
    exchange: "Callable[[queue.Queue[int | None]], T]",
    watch: Watch,
) -> T:
    """Run the exchange with a child in a thread; poll its start, deadline and memory.

    The exchange puts the child's resident size into the queue once the child reports ready
    (None where it cannot be read); from then on the child may grow by ``watch.memory``. A
    resident size that cannot be read while the child runs counts as a breach.

    Args:
        process ('subprocess.Popen[bytes]'): The child.
        exchange ('Callable[[queue.Queue[int | None]], T]'): Talks to the child; gets the
            queue of the ready footprint.
        watch (Watch): The limits.

    Returns:
        T: What the exchange returned. A passed start budget, deadline or memory raises
            `ChildStopError` with the child killed and reaped.
    """
    box: queue.Queue[T] = queue.Queue(maxsize=1)
    ready: queue.Queue[int | None] = queue.Queue(maxsize=1)
    thread = threading.Thread(target=lambda: box.put(exchange(ready)), daemon=True)
    thread.start()
    started = time.monotonic()
    limit: int | None = None
    while True:
        try:
            return box.get(timeout=POLL_S)
        except queue.Empty:
            pass
        now = time.monotonic()
        if limit is None and not ready.empty():
            base = ready.get()
            if POLL_RSS and base is None:
                halt(process, "memory", f"the memory of the {watch.what} is unknown")
            limit = (base or 0) + watch.memory
        if limit is None and now - started > watch.start_s:
            halt(
                process, "start", f"the {watch.what} passed its start budget of {watch.start_s:g} s"
            )
        if now > watch.deadline:
            halt(process, "deadline", f"the {watch.what} passed {watch.deadline_text}")
        if limit is not None and POLL_RSS:
            _check_memory(process, watch, limit)


def _check_memory(process: "subprocess.Popen[bytes]", watch: Watch, limit: int) -> None:
    """Kill a child above its memory limit, or whose size cannot be read while it runs.

    Args:
        process ('subprocess.Popen[bytes]'): The child.
        watch (Watch): Its limits.
        limit (int): Its largest resident size in bytes.
    """
    resident = rss_bytes(process.pid)
    if resident is None and process.poll() is None:
        halt(process, "memory", f"the memory of the {watch.what} is unknown")
    if resident is not None and resident > limit:
        above = f"{watch.memory} bytes above its start ({limit} resident)"
        halt(process, "memory", f"the {watch.what} passed {above}")


def serve(
    ready: bytes,
    load: Callable[[], bytes | None],
    answer: Callable[[bytes, bytes], list[bytes]],
) -> int:
    """Run a child: config and limits, import, ready, one request and the bytes, the answer.

    Stray output of C code goes to stderr, never into a frame.

    Args:
        ready (bytes): The ready reply.
        load (Callable[[], bytes | None]): Imports the parser after the limits; returns a
            refusal frame if it is missing, else None.
        answer (Callable[[bytes, bytes], list[bytes]]): Answers a request frame and the bytes.

    Returns:
        int: 0 at the end; `EXIT_MEMORY` (by ``os._exit``) out of memory.
    """
    reader = sys.stdin.buffer
    writer = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    config_frame = read_frame(reader, REQUEST_CAP)
    if config_frame is None:
        return 0
    config = ChildConfig.model_validate_json(config_frame)
    try:
        renew_cpu(config.cpu_seconds)
        die_with_parent(config.parent_pid)
        missing = load()
        if missing is not None:
            write_frames(writer, [missing])
            return 0
        write_frames(writer, [ready])
        request = read_frame(reader, REQUEST_CAP)
        data = read_frame(reader, config.file_bytes)
        if request is None or data is None:
            return 0
        write_frames(writer, answer(request, data))
    except MemoryError:
        os._exit(EXIT_MEMORY)
    return 0
