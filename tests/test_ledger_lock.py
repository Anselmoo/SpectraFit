"""Ledger appends hold an exclusive kernel lock and make no folder.

The in-process tests drive every branch of the lock; the process tests run real second
writers (``tests/ledger_writer.py``): two writers on one ledger, a writer killed or stopped
while it holds the lock, and a fork inside the locked span.
"""

import ast
import errno
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable, Iterator
from contextlib import suppress
from pathlib import Path
from typing import ClassVar, Final
from unittest import mock

import pytest
from pydantic import BaseModel

from spectrafit.errors import LogWriteError
from spectrafit.project import ledger
from spectrafit.project.identities import new_run_id
from spectrafit.project.ledger import (
    LEDGER_LOCK_TIMEOUT_SECONDS,
    LEDGER_OPEN_FLAGS,
    LedgerBusyError,
    RunEntry,
    RunLedger,
    append_locked,
)
from spectrafit.project.operation_log import Operation, OperationLog
from spectrafit.steps import Step, Unit

if sys.platform != "win32":
    import fcntl

pytestmark = []

posix_lock = pytest.mark.skipif(
    sys.platform == "win32",
    reason="the helper thread of flock, signals, forks and links; Windows locks with msvcrt",
)

ROOT: Final = Path(__file__).resolve().parents[1]
WRITER: Final = ROOT / "tests" / "ledger_writer.py"
BUSY: Final = (
    "run ledger runs.jsonl is held by another process for more than {seconds} s. Next step: "
    "wait for the other SpectraFit process on this project to finish or stop it, then run "
    "the command again."
)


def _entry() -> RunEntry:
    return RunEntry(run_id=new_run_id(), status="stored")


def _take_lock(descriptor: int) -> None:
    """Take the lock of a ledger as another process would, without waiting.

    Args:
        descriptor (int): An own open file of the ledger; its close frees the lock.

    Raises:
        OSError: Somebody else holds it.
    """  # noqa: DOC502  # raised by the lock call
    if sys.platform == "win32":
        import msvcrt  # noqa: PLC0415  # Windows only

        os.lseek(descriptor, 2**40, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.fixture
def runs(tmp_path: Path) -> RunLedger:
    folder = tmp_path / ".spectrafit"
    folder.mkdir()
    return RunLedger(path=folder / "runs.jsonl")


@pytest.fixture
def held(runs: RunLedger) -> Iterator[int]:
    """Hold the lock through a second open file description, as another process would.

    Teardown frees the lock and then joins every helper still queued behind it, so no helper of
    this test wakes up inside a later one.

    Yields:
        int: The descriptor that holds the lock.
    """
    runs.path.touch()
    descriptor = os.open(runs.path, os.O_RDWR)
    _take_lock(descriptor)
    try:
        yield descriptor
    finally:
        os.close(descriptor)
        _join_lock_threads()


def test_the_timeout_is_ten_seconds() -> None:
    assert LEDGER_LOCK_TIMEOUT_SECONDS == 10.0


def test_a_held_lock_gives_ledger_busy_after_the_timeout_and_writes_nothing(
    runs: RunLedger, held: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    del held
    monkeypatch.setattr(ledger, "LEDGER_LOCK_TIMEOUT_SECONDS", 0.3)
    started = time.monotonic()
    with pytest.raises(LedgerBusyError) as caught:
        runs.append(_entry())
    waited = time.monotonic() - started
    assert str(caught.value) == BUSY.format(seconds="0.3")
    longest = 15.0 if sys.platform == "win32" else 5.0  # msvcrt itself tries for about 10 s
    assert 0.3 <= waited < longest
    assert runs.path.read_bytes() == b""


type Threads = frozenset[threading.Thread]


def _threads_now() -> Threads:
    return frozenset(threading.enumerate())


def _lock_threads(before: Threads) -> list[threading.Thread]:
    """List the live lock helpers started since ``before``, so an earlier test's are not counted.

    Args:
        before (Threads): The threads alive when the counting test began.

    Returns:
        list[threading.Thread]: The helpers named ``ledger-lock`` that are not in ``before``.
    """
    return [
        thread
        for thread in threading.enumerate()
        if thread.name == "ledger-lock" and thread not in before
    ]


def _join_lock_threads(seconds: float = 30.0) -> None:
    for thread in _lock_threads(frozenset()):
        thread.join(seconds)


def _is_free(path: Path) -> bool:
    descriptor = os.open(path, os.O_RDWR)
    try:
        _take_lock(descriptor)
    except (BlockingIOError, PermissionError):  # the second one is the answer of Windows
        return False
    finally:
        os.close(descriptor)
    return True


@posix_lock
def test_an_abandoned_helper_releases_the_lock_and_ends_once_the_holder_lets_go(
    runs: RunLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _threads_now()
    runs.path.touch()
    holder = os.open(runs.path, os.O_RDWR)
    fcntl.flock(holder, fcntl.LOCK_EX)
    monkeypatch.setattr(ledger, "LEDGER_LOCK_TIMEOUT_SECONDS", 0.2)
    try:
        with pytest.raises(LedgerBusyError):
            runs.append(_entry())
        assert len(_lock_threads(before)) == 1  # still blocked behind the holder
        assert _lock_threads(before)[0].daemon  # a hung holder never blocks the interpreter's exit
    finally:
        os.close(holder)
    _join_lock_threads()
    assert _lock_threads(before) == []
    assert _is_free(runs.path)  # the late lock was released at once, no owner left
    assert runs.path.read_bytes() == b""


@posix_lock
def test_a_late_lock_is_released_even_while_a_copy_of_the_descriptor_lives(
    runs: RunLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A forked copy of the ledger descriptor would keep a late lock that is only closed."""
    copies: list[int] = []
    real_dup = os.dup

    def dup_and_keep_a_copy(descriptor: int) -> int:
        copies.append(real_dup(descriptor))  # stands for a forked child's copy
        return real_dup(descriptor)

    runs.path.touch()
    holder = os.open(runs.path, os.O_RDWR)
    fcntl.flock(holder, fcntl.LOCK_EX)
    monkeypatch.setattr(ledger, "LEDGER_LOCK_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(ledger.os, "dup", dup_and_keep_a_copy)
    try:
        with pytest.raises(LedgerBusyError):
            runs.append(_entry())
    finally:
        os.close(holder)
    _join_lock_threads()
    try:
        assert _is_free(runs.path)  # the helper's LOCK_UN, not only its close
    finally:
        for copy in copies:
            os.close(copy)


def test_a_lock_freed_while_waiting_is_taken_in_the_order_of_the_kernel(
    runs: RunLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _threads_now()
    runs.path.touch()
    holder = os.open(runs.path, os.O_RDWR)
    _take_lock(holder)
    monkeypatch.setattr(ledger, "LEDGER_LOCK_TIMEOUT_SECONDS", 30.0)
    timer = threading.Timer(0.3, os.close, args=(holder,))
    timer.start()
    started = time.monotonic()
    entry = runs.append(_entry())
    timer.join()
    assert 0.25 <= time.monotonic() - started < 30.0
    assert runs.entries() == (entry,)
    _join_lock_threads()
    assert _lock_threads(before) == []
    assert _is_free(runs.path)


def test_the_watchdog_works_off_the_main_thread(runs: RunLedger, held: int) -> None:
    del held
    caught: list[BaseException] = []

    def append() -> None:
        try:
            runs.append(_entry())
        except LedgerBusyError as error:
            caught.append(error)

    with mock.patch.object(ledger, "LEDGER_LOCK_TIMEOUT_SECONDS", 0.2):
        worker = threading.Thread(target=append)
        worker.start()
        worker.join(30.0)
    assert [type(error) for error in caught] == [LedgerBusyError]


def _swap(path: Path, how: str) -> None:
    """Put another file at ``path`` or none, as a checkout, restore or editor save does.

    Args:
        path (Path): The ledger file.
        how (str): ``replace`` (`os.replace` of a fresh file onto it), ``rename_aside`` (moved to
            ``.bak`` and a fresh file made) or ``gone`` (moved to ``.bak``, nothing made).
    """
    if how == "replace":
        fresh = path.with_name(path.name + ".new")
        fresh.write_bytes(b"")
        fresh.replace(path)
        return
    path.rename(path.with_name(path.name + ".bak"))
    if how == "rename_aside":
        path.write_bytes(b"")


def _open_descriptors() -> int:
    return sum(1 for _ in Path("/dev/fd").iterdir())


def _read_all(descriptor: int) -> bytes:
    return os.pread(descriptor, 1 << 20, 0)


@posix_lock
@pytest.mark.parametrize("how", ["replace", "rename_aside", "gone"])
def test_an_append_waiting_while_the_ledger_is_swapped_writes_to_the_file_at_the_path(
    runs: RunLedger, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """The lock serialises writers on one inode; the entry must land on the path's one.

    The append opens the ledger and queues behind a holder; the path then names another file
    or none. Without the identity check under the lock it would write to the old inode and report
    success, with the entry gone or in the renamed copy (one writer per path).
    """
    before = _threads_now()
    runs.append(_entry())
    holder = os.open(runs.path, os.O_RDWR)
    fcntl.flock(holder, fcntl.LOCK_EX)
    old = os.open(runs.path, os.O_RDONLY)
    old_bytes = _read_all(old)
    queued = threading.Event()
    real = fcntl.flock

    def spy(descriptor: int, operation: int) -> None:
        if operation == fcntl.LOCK_EX:
            queued.set()
        real(descriptor, operation)

    monkeypatch.setattr(fcntl, "flock", spy)
    entry = _entry()
    caught: list[BaseException] = []

    def append() -> None:
        try:
            runs.append(entry)
        except Exception as error:  # noqa: BLE001  # asserted empty below
            caught.append(error)

    worker = threading.Thread(target=append)
    try:
        worker.start()
        assert queued.wait(30.0)
        _swap(runs.path, how)
    finally:
        os.close(holder)
        worker.join(30.0)
    try:
        assert caught == []
        assert runs.entries() == (entry,)
        assert _read_all(old) == old_bytes  # nothing reached the file that left the path
    finally:
        os.close(old)
    _join_lock_threads()
    assert _lock_threads(before) == []
    assert _is_free(runs.path)


@posix_lock
def test_a_ledger_swapped_at_every_attempt_gives_ledger_busy_at_the_one_deadline(
    runs: RunLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The retries share the watchdog's deadline: no new limit, the same `LedgerBusyError`."""
    before = _threads_now()
    open_before = _open_descriptors()
    runs.path.write_bytes(b"")
    attempts: list[int] = []

    def never_at_path(descriptor: int, _path: Path) -> bool:
        attempts.append(descriptor)
        return False

    monkeypatch.setattr(ledger, "LEDGER_LOCK_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(ledger, "_still_at_path", never_at_path)
    started = time.monotonic()
    with pytest.raises(LedgerBusyError) as caught:
        runs.append(_entry())
    waited = time.monotonic() - started
    assert str(caught.value) == BUSY.format(seconds="0.3")
    assert 0.3 <= waited < 5.0
    assert len(attempts) >= 2  # it reopened the path and tried again
    assert runs.path.read_bytes() == b""
    _join_lock_threads()
    assert _lock_threads(before) == []
    assert _open_descriptors() == open_before  # every reopened descriptor was closed
    assert _is_free(runs.path)


@posix_lock
@pytest.mark.parametrize(
    "error",
    [PermissionError(errno.EACCES, os.strerror(errno.EACCES)), KeyboardInterrupt()],
    ids=["permission", "interrupt"],
)
def test_an_error_while_the_lock_is_held_frees_the_lock_and_the_descriptor(
    runs: RunLedger, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    """Every exit after the lock is taken releases it and closes the descriptor.

    The identity check runs while the lock is held; an `OSError` other than a missing path
    (``EACCES``, ``ENOTDIR``, ``ESTALE``) or an interrupt there must not keep the lock or the
    descriptor for the rest of the process.
    """
    runs.path.write_bytes(b"")
    open_before = _open_descriptors()

    def failing(_descriptor: int, _path: Path) -> bool:
        raise error

    monkeypatch.setattr(ledger, "_still_at_path", failing)
    with pytest.raises(type(error)):
        runs.append(_entry())
    _join_lock_threads()
    assert _open_descriptors() == open_before
    assert _is_free(runs.path)
    assert runs.path.read_bytes() == b""


@posix_lock
def test_a_failing_open_of_the_locked_ledger_frees_the_lock_and_the_descriptor(
    runs: RunLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The span from the held lock to the write also covers wrapping the descriptor."""
    runs.path.write_bytes(b"")
    open_before = _open_descriptors()

    def refused(_descriptor: int, *_args: str, **_kwargs: bool) -> io.BufferedRandom:
        raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))

    monkeypatch.setattr(ledger.os, "fdopen", refused)
    with pytest.raises(OSError, match=os.strerror(errno.EMFILE)):
        runs.append(_entry())
    monkeypatch.undo()
    _join_lock_threads()
    assert _open_descriptors() == open_before
    assert _is_free(runs.path)
    assert runs.path.read_bytes() == b""


@posix_lock
def test_a_ledger_swapped_for_a_link_is_refused_on_the_reopen(
    runs: RunLedger, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The reopen runs the checks of a first open again: a link put at the path is refused."""
    runs.path.write_bytes(b"")
    elsewhere = tmp_path / "elsewhere.jsonl"
    elsewhere.write_bytes(b"")
    real = ledger._still_at_path  # noqa: SLF001  # wrapped, not replaced

    def swap_then_check(descriptor: int, path: Path) -> bool:
        if not path.is_symlink():
            path.unlink()
            path.symlink_to(elsewhere)
        return real(descriptor, path)

    monkeypatch.setattr(ledger, "_still_at_path", swap_then_check)
    with pytest.raises(LogWriteError, match=r"run ledger runs\.jsonl is a symbolic link"):
        runs.append(_entry())
    assert elsewhere.read_bytes() == b""


@posix_lock
def test_a_failing_lock_call_reaches_the_caller_and_writes_nothing(
    runs: RunLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _threads_now()

    def refused(_descriptor: int, _operation: int) -> None:
        raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))

    monkeypatch.setattr(fcntl, "flock", refused)
    with pytest.raises(OSError, match=os.strerror(errno.ENOLCK)):
        runs.append(_entry())
    monkeypatch.undo()
    assert runs.path.read_bytes() == b""
    assert _lock_threads(before) == []


@posix_lock
def test_the_helper_locks_a_duplicate_of_the_ledger_descriptor(
    runs: RunLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[int, int, bool]] = []
    real = fcntl.flock

    def spy(descriptor: int, operation: int) -> None:
        calls.append((descriptor, operation, os.get_inheritable(descriptor)))
        real(descriptor, operation)

    monkeypatch.setattr(fcntl, "flock", spy)
    runs.append(_entry())
    (lock, unlock) = calls
    assert lock[1:] == (fcntl.LOCK_EX, False)  # blocking, on a non-inheritable descriptor
    assert unlock[1] == fcntl.LOCK_UN
    assert lock[0] != unlock[0]


@posix_lock
def test_the_lock_is_released_explicitly_before_the_close(
    runs: RunLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[int, bool]] = []
    real = fcntl.flock

    def spy(descriptor: int, operation: int) -> None:
        open_now = True
        try:
            os.fstat(descriptor)
        except OSError:
            open_now = False
        calls.append((operation, open_now))
        real(descriptor, operation)

    monkeypatch.setattr(fcntl, "flock", spy)
    runs.append(_entry())
    assert calls == [(fcntl.LOCK_EX, True), (fcntl.LOCK_UN, True)]


def test_the_lock_is_released_when_the_write_fails(
    runs: RunLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_descriptor: int) -> None:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(ledger.os, "fsync", broken)
    with pytest.raises(OSError, match="No space left"):
        runs.append(_entry())
    monkeypatch.undo()
    descriptor = os.open(runs.path, os.O_RDWR)
    try:
        _take_lock(descriptor)
    finally:
        os.close(descriptor)


@posix_lock
def test_the_descriptor_is_opened_close_on_exec_and_not_inheritable(
    runs: RunLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[int, bool]] = []
    real_open = os.open

    def spy(path: Path, flags: int, mode: int = 0o777) -> int:
        descriptor = real_open(path, flags, mode)
        seen.append((flags, os.get_inheritable(descriptor)))
        return descriptor

    monkeypatch.setattr(ledger.os, "open", spy)
    runs.append(_entry())
    ((flags, inheritable),) = seen
    assert flags & os.O_CLOEXEC
    assert flags & os.O_NOFOLLOW
    assert flags & os.O_APPEND
    assert inheritable is False


def test_an_append_into_a_missing_folder_refuses_and_creates_none(tmp_path: Path) -> None:
    runs = RunLedger(path=tmp_path / ".spectrafit" / "runs.jsonl")
    with pytest.raises(LogWriteError) as caught:
        runs.append(_entry())
    assert str(caught.value) == (
        "the folder of run ledger runs.jsonl does not exist. Next step: run sf project init, "
        "or restore the project's .spectrafit folder."
    )
    assert list(tmp_path.iterdir()) == []


def test_an_operation_append_into_a_deleted_state_folder_refuses(tmp_path: Path) -> None:
    folder = tmp_path / ".spectrafit"
    folder.mkdir()
    folder.rmdir()
    log = OperationLog(path=folder / "operations.jsonl")
    with pytest.raises(LogWriteError, match=r"the folder of operation log operations\.jsonl"):
        log.append(origin="human", step=_padded(1))
    assert not folder.exists()


def test_a_folder_that_is_a_file_is_a_missing_folder(tmp_path: Path) -> None:
    (tmp_path / "state").write_bytes(b"")
    with pytest.raises(LogWriteError, match="does not exist"):
        RunLedger(path=tmp_path / "state" / "runs.jsonl").append(_entry())


def test_append_locked_gives_the_whole_lines_kept_to_the_line_builder(runs: RunLedger) -> None:
    whole = _entry().model_dump_json().encode()
    runs.path.write_bytes(whole + b"\n" + whole + b"\n" + b'{"torn')
    kept: list[bytes] = []

    def line_of(data: bytes) -> bytes:
        kept.append(data)
        return whole

    descriptor = os.open(runs.path, LEDGER_OPEN_FLAGS)
    assert append_locked(descriptor, runs.path, "run ledger", line_of, lambda _: False) == whole
    assert kept == [whole + b"\n" + whole + b"\n"]
    assert runs.path.read_bytes() == (whole + b"\n") * 3


def test_append_locked_counts_an_unterminated_whole_entry_as_kept(runs: RunLedger) -> None:
    whole = _entry().model_dump_json().encode()
    runs.path.write_bytes(whole)
    kept: list[bytes] = []

    def line_of(data: bytes) -> bytes:
        kept.append(data)
        return whole

    descriptor = os.open(runs.path, LEDGER_OPEN_FLAGS)
    append_locked(descriptor, runs.path, "run ledger", line_of, lambda _line: True)
    assert kept == [whole + b"\n"]
    assert runs.path.read_bytes() == (whole + b"\n") * 2


class _FakeMsvcrt(types.ModuleType):
    LK_LOCK: Final = 1
    LK_UNLCK: Final = 0

    def __init__(self, *, free: bool) -> None:
        super().__init__("msvcrt")
        self.free = free
        self.calls: list[tuple[int, int, int]] = []

    def locking(self, descriptor: int, mode: int, nbytes: int) -> None:
        self.calls.append((mode, nbytes, os.lseek(descriptor, 0, os.SEEK_CUR)))
        if mode == self.LK_LOCK and not self.free:
            raise OSError(errno.EDEADLK, os.strerror(errno.EDEADLK))


@pytest.mark.parametrize("free", [True, False])
def test_windows_locks_one_byte_far_past_the_end_and_keeps_the_position(
    runs: RunLedger, monkeypatch: pytest.MonkeyPatch, *, free: bool
) -> None:
    before = _threads_now()
    fake = _FakeMsvcrt(free=free)
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    monkeypatch.setattr(ledger.sys, "platform", "win32")
    runs.path.write_bytes(b"0123")
    descriptor = os.open(runs.path, os.O_RDWR)
    try:
        os.lseek(descriptor, 2, os.SEEK_SET)
        if free:
            ledger._acquire(descriptor, runs.path, "run ledger", 10.0)  # noqa: SLF001  # the platform branch itself
            assert os.lseek(descriptor, 0, os.SEEK_CUR) == 2
            ledger._release(descriptor)  # noqa: SLF001  # the platform branch itself
        else:
            with pytest.raises(LedgerBusyError, match="held by another process for more than"):
                ledger._acquire(descriptor, runs.path, "run ledger", 10.0)  # noqa: SLF001  # the platform branch itself
        assert os.lseek(descriptor, 0, os.SEEK_CUR) == 2
    finally:
        os.close(descriptor)
    expected = [(fake.LK_LOCK, 1, 2**40)]
    if free:
        expected.append((fake.LK_UNLCK, 1, 2**40))
    assert fake.calls == expected
    assert _lock_threads(before) == []


type Spawn = Callable[..., subprocess.Popen[str]]


OVER_A_BUFFER: Final = max(2**16, 2 * io.DEFAULT_BUFFER_SIZE)
"""Padding that no write buffer holds; the buffer is 8 KiB, and 128 KiB from Python 3.14 on."""
TORN_WARNINGS: Final = frozenset(
    {
        "run ledger runs.jsonl: cut off a torn last line",
        "operation log operations.jsonl: cut off a torn last line",
    }
)
"""What a writer may say on standard error: it is a process without a logging handler."""


@pytest.fixture
def spawn(capfd: pytest.CaptureFixture[str]) -> Iterator[Spawn]:
    """Start writer processes; every one is stopped and its pipe closed at teardown.

    A writer gets this process's ``sys.path`` as ``PYTHONPATH``, so it imports the tree the test
    imports: under mutmut the mutated copy, which the venv's ``.pth`` alone would bypass.

    A writer inherits standard error, so ``capfd`` holds what it says there; the teardown fails on
    any line that is not one of `TORN_WARNINGS`, such as a traceback.

    Args:
        capfd (pytest.CaptureFixture[str]): Reads the descriptors the writers inherit.

    Yields:
        Spawn: Starts ``tests/ledger_writer.py`` with the given arguments.
    """
    started: list[subprocess.Popen[str]] = []

    def start(*args: str, no_lock: bool = False) -> subprocess.Popen[str]:
        process = subprocess.Popen(  # noqa: S603  # our own script
            [sys.executable, str(WRITER), *args],
            cwd=ROOT,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry),
                "SPECTRAFIT_TEST_NO_LOCK": "1" if no_lock else "0",
            },
            stdout=subprocess.PIPE,
            text=True,
        )
        started.append(process)
        return process

    yield start
    for process in started:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=60)
        if process.stdout is not None:
            process.stdout.close()
    said = capfd.readouterr()
    assert said.out == ""
    assert set(said.err.splitlines()) <= TORN_WARNINGS, said.err


def _finish(*processes: subprocess.Popen[str]) -> None:
    for process in processes:
        assert process.wait(timeout=300) == 0


def _wait_for(process: subprocess.Popen[str], line: str) -> None:
    assert process.stdout is not None
    assert process.stdout.readline().strip() == line


def _seed_torn(path: Path, whole: int) -> bytes:
    lines = b"".join(_entry().model_dump_json().encode() + b"\n" for _ in range(whole))
    path.write_bytes(lines + b'{"format":1,"run_id":"01')
    return lines


class _Text(BaseModel):
    text: str


class _Padded(Step):
    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "padded"
    summary: ClassVar[str] = "A test step."
    output_model: ClassVar[type[BaseModel]] = _Text

    text: str


def _padded(pad: int) -> _Padded:
    return _Padded(text="y" * pad)


def _written(process: subprocess.Popen[str]) -> tuple[int, float]:
    """Wait for a ``runs`` or ``ops`` writer and read its count and longest append.

    Args:
        process (subprocess.Popen[str]): The writer.

    Returns:
        tuple[int, float]: Appends made (fewer only after a `LedgerBusyError`) and the
            longest one, in seconds.
    """
    assert process.stdout is not None
    count, worst = process.stdout.readline().split()
    assert process.wait(timeout=600) == 0
    return int(count), float(worst)


@pytest.mark.parametrize("pad", [0, OVER_A_BUFFER], ids=["small", "large"])
def test_two_writers_on_a_torn_run_ledger_land_every_entry(
    runs: RunLedger, pad: int, spawn: Spawn
) -> None:
    """Two writers in a tight loop on one torn ledger, and one append in between.

    The kernel queues the blocked waiter, so every one of the 2 x 200 appends lands within
    the timeout, every line stays whole and every id is unique.
    The first writer stops between reading the torn tail and cutting it, and this process
    appends ``own`` there (`_append_inside_the_pause`). Under the lock ``own`` waits and lands
    after that cut; without it, ``own`` cuts the tail itself, lands, and the writer's late cut
    to the old tail start removes it (the run ids depend on nothing read, so only this cut
    tests the lock).
    """
    seed = _seed_torn(runs.path, 3)
    go = runs.path.parent.parent / "go"
    first = spawn("runs", str(runs.path), "200", str(pad), str(go))
    _wait_for(first, "torn")
    own = _append_inside_the_pause(runs.path, go, lambda: runs.append(_entry()))
    second = spawn("runs", str(runs.path), "200", str(pad))
    counts = [_written(first)[0], _written(second)[0]]
    assert counts == [200, 200]
    assert runs.path.read_bytes().startswith(seed)
    entries = runs.entries()
    assert own in entries
    assert len(entries) == 404
    assert len({entry.run_id for entry in entries}) == 404
    if pad:
        assert sum(len(entry.reason or "") == pad for entry in entries[3:]) == 400


def _append_inside_the_pause[T](path: Path, go: Path, append: Callable[[], T]) -> T:
    """Append in this process while a writer waits between its read and its cut, then free it.

    The writer has printed ``torn``. If a probe finds the lock taken, the writer holds it: the
    append waits for it in a thread and the writer is let go at once, so neither waits for the
    other. If the lock is free, nothing excludes the append: it runs to its end inside the
    writer's pause, and only then is the writer let go. Observed state decides, never a timer.

    Args:
        path (Path): The ledger both append to.
        go (Path): The file that lets the writer go on.
        append (Callable[[], T]): This process's append.

    Returns:
        T: What ``append`` returned.
    """
    if _is_free(path):
        result = append()
        go.touch()
        return result
    results: list[T] = []
    worker = threading.Thread(target=lambda: results.append(append()))
    worker.start()
    go.touch()
    worker.join(60.0)
    (result,) = results
    return result


def _torn_operation_log(tmp_path: Path) -> OperationLog:
    folder = tmp_path / ".spectrafit"
    folder.mkdir()
    log = OperationLog(path=folder / "operations.jsonl")
    for _ in range(2):
        log.append(origin="agent", step=_padded(1))
    with log.path.open("ab") as handle:
        handle.write(b'{"format":1,"operation_id":3,"or')
    return log


def _assert_each_next_position_once(log: OperationLog) -> None:
    """Check that the 2 seeds and 2 x 200 appends hold the positions 1 to 402, each once.

    Args:
        log (OperationLog): The log both writers appended to.
    """
    operations = log.entries()
    assert [operation.operation_id for operation in operations] == list(range(1, 403))
    assert {operation.origin for operation in operations[2:]} == {"human"}
    lines = log.path.read_bytes().splitlines()
    assert [json.loads(line)["operation_id"] for line in lines] == list(range(1, 403))


@pytest.mark.parametrize("pad", [1, OVER_A_BUFFER], ids=["small", "large"])
def test_two_writers_on_a_torn_operation_log_get_each_next_position_once(
    tmp_path: Path, pad: int, spawn: Spawn
) -> None:
    log = _torn_operation_log(tmp_path)
    first = spawn("ops", str(log.path), "200", str(pad))
    second = spawn("ops", str(log.path), "200", str(pad))
    assert [_written(first)[0], _written(second)[0]] == [200, 200]
    _assert_each_next_position_once(log)


def _operation_inside_the_pause(
    tmp_path: Path, spawn: Spawn, *, no_lock: bool
) -> tuple[Operation, list[tuple[int, str]]]:
    """One large-entry writer stops between read and cut; this process appends one operation.

    Args:
        tmp_path (Path): The test's folder.
        spawn (Spawn): Starts the writer.
        no_lock (bool): Whether the writer runs with the lock patched out.

    Returns:
        tuple[Operation, list[tuple[int, str]]]: This process's operation, and the position and
            origin of every operation in the file afterwards.
    """
    log = _torn_operation_log(tmp_path)
    go = tmp_path / "go"
    writer = spawn(
        "ops", str(log.path), "1", str(8 * io.DEFAULT_BUFFER_SIZE), str(go), no_lock=no_lock
    )
    _wait_for(writer, "torn")
    own = _append_inside_the_pause(
        log.path, go, lambda: log.append(origin="agent", step=_padded(1))
    )
    assert _written(writer)[0] == 1
    return own, [(operation.operation_id, operation.origin) for operation in log.entries()]


def test_an_operation_appended_while_a_writer_is_between_read_and_cut_gets_the_next_position(
    tmp_path: Path, spawn: Spawn
) -> None:
    """Under the lock this process's append waits for the writer's span and takes position 4."""
    own, positions = _operation_inside_the_pause(tmp_path, spawn, no_lock=False)
    assert own.operation_id == 4
    assert positions == [(1, "agent"), (2, "agent"), (3, "human"), (4, "agent")]


def test_without_the_lock_a_writer_between_read_and_cut_hands_out_position_three_twice(
    tmp_path: Path, spawn: Spawn
) -> None:
    """Required to fail: the test above with the writer's lock patched out gives this state.

    Negative control, one exact state, no xfail (under ``tests/`` an xfail is reserved for a
    known core defect). Nothing excludes this process's append: it cuts the torn tail and takes
    position 3; the writer then cuts to the old tail start, which removes it, and writes its own
    position 3. A lock check that passes here would fail the equality, and a crashed writer or a
    `LogWriteError` fails it as well.
    """
    own, positions = _operation_inside_the_pause(tmp_path, spawn, no_lock=True)
    assert own.operation_id == 3
    assert positions == [(1, "agent"), (2, "agent"), (3, "human")]


def test_a_writer_imports_from_the_path_of_the_test_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spawn: Spawn
) -> None:
    """A folder put first on this process's path is the writer's first import folder.

    mutmut puts ``mutants/src`` there; without the passed ``PYTHONPATH`` the writer imported
    the original tree through the venv's ``.pth`` and no mutant ever ran in a writer.
    """
    planted = tmp_path / "planted"
    planted.mkdir()
    monkeypatch.syspath_prepend(str(planted))
    writer = spawn("where", str(tmp_path / "unused.jsonl"))
    assert writer.stdout is not None
    seen = json.loads(writer.stdout.readline())
    assert writer.wait(timeout=60) == 0
    assert seen[0] == str(WRITER.parent)
    assert seen[1] == str(planted)
    assert {entry for entry in sys.path if entry} <= set(seen)


def test_a_writer_killed_while_it_holds_the_lock_frees_it_at_once(
    runs: RunLedger, spawn: Spawn
) -> None:
    holder = spawn("hold", str(runs.path), "-1")
    _wait_for(holder, "locked")
    holder.kill()
    holder.wait(timeout=60)
    assert _is_free(runs.path)  # freed by the kill itself: a non-blocking lock gets it, no wait
    runs.append(_entry())
    assert sorted(path.name for path in runs.path.parent.iterdir()) == ["runs.jsonl"]
    assert len(runs.entries()) == 2  # the killed writer's line was written before its fsync


@posix_lock
def test_a_stopped_holder_gives_ledger_busy_and_the_append_succeeds_after_it_resumes(
    runs: RunLedger, monkeypatch: pytest.MonkeyPatch, spawn: Spawn
) -> None:
    ours = _threads_now()
    holder = spawn("hold", str(runs.path), "3")
    _wait_for(holder, "locked")
    holder.send_signal(signal.SIGSTOP)
    try:
        monkeypatch.setattr(ledger, "LEDGER_LOCK_TIMEOUT_SECONDS", 1.0)
        before = runs.path.read_bytes()
        with pytest.raises(LedgerBusyError) as caught:
            runs.append(_entry())
        assert caught.value.next_step.startswith("wait for the other SpectraFit process")
        assert runs.path.read_bytes() == before
        assert len(_lock_threads(ours)) == 1  # the abandoned helper still waits in the kernel
    finally:
        holder.send_signal(signal.SIGCONT)
    _finish(holder)
    _join_lock_threads()  # it got the lock after the holder, released it and ended
    assert _lock_threads(ours) == []
    third = spawn("runs", str(runs.path), "1", "0")
    assert _written(third)[0] == 1  # a third process gets the lock the helper released
    runs.append(_entry())
    assert len(runs.entries()) == 3


@posix_lock
def test_a_fork_inside_the_span_does_not_keep_the_lock_after_the_explicit_unlock(
    runs: RunLedger,
    spawn: Spawn,
) -> None:
    holder = spawn("fork", str(runs.path), "finish")
    assert holder.stdout is not None
    child = int(holder.stdout.readline())
    _wait_for(holder, "locked")
    _finish(holder)
    try:
        os.kill(child, 0)  # the forked child lives with its copy until _reap kills it
        assert _is_free(runs.path)  # unlocked before the close, so the copy keeps no lock
        runs.append(_entry())
    finally:
        _reap(child)
    assert len(runs.entries()) == 2


@posix_lock
def test_a_holder_killed_after_a_fork_leaves_the_lock_to_its_child_until_it_exits(
    runs: RunLedger, monkeypatch: pytest.MonkeyPatch, spawn: Spawn
) -> None:
    holder = spawn("fork", str(runs.path), "hang")
    assert holder.stdout is not None
    child = int(holder.stdout.readline())
    _wait_for(holder, "locked")
    holder.send_signal(signal.SIGKILL)
    holder.wait(timeout=60)
    monkeypatch.setattr(ledger, "LEDGER_LOCK_TIMEOUT_SECONDS", 1.0)
    try:
        assert not _is_free(runs.path)  # the child lives on and holds the lock of its copy
        with pytest.raises(LedgerBusyError):
            runs.append(_entry())
    finally:
        _reap(child)
    monkeypatch.setattr(ledger, "LEDGER_LOCK_TIMEOUT_SECONDS", LEDGER_LOCK_TIMEOUT_SECONDS)
    runs.append(_entry())  # waits in the kernel for the killed child's exit, not on a clock
    assert len(runs.entries()) == 2


def _reap(pid: int) -> None:
    """Kill a forked grandchild of the writer; its exit closes its copy of the descriptor.

    The child is not ours, so no ``waitpid``: the process that adopts it reaps it. It waits for
    this kill (`ledger_writer._CHILD_BACKSTOP_SECONDS` backstop), so the pid still names it
    here. A test that needs the lock after the kill waits for it through the ledger's own
    timeout, which is how a real second writer waits.

    Args:
        pid (int): The forked child's pid, as the writer printed it.
    """
    with suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)


_POOLS: Final = frozenset({"ProcessPoolExecutor", "Pool", "Process"})


def fork_rule_findings(tree: ast.AST, name: str) -> list[str]:
    """List calls of ``os.fork`` and process pools built without a start-method context.

    Args:
        tree (ast.AST): A parsed module.
        name (str): Its file name, for the findings.

    Returns:
        list[str]: One finding per offending call.
    """
    found: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        called = function.attr if isinstance(function, ast.Attribute) else ""
        if isinstance(function, ast.Name):
            called = function.id
        if called in {"fork", "forkpty"}:
            found.append(f"{name}:{node.lineno} calls os.{called}")
        keywords = {keyword.arg for keyword in node.keywords}
        if called in _POOLS and not keywords & {"mp_context", "context"}:
            found.append(f"{name}:{node.lineno} builds {called} without a spawn context")
    return found


@pytest.mark.structural
def test_no_fork_and_no_process_pool_without_a_start_context_in_src() -> None:
    source = ROOT / "src" / "spectrafit"
    findings = [
        finding
        for path in sorted(source.rglob("*.py"))
        for finding in fork_rule_findings(ast.parse(path.read_text()), path.name)
    ]
    assert findings == []


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("import os\nos.fork()\n", ["m.py:2 calls os.fork"]),
        ("from os import fork\nfork()\n", ["m.py:2 calls os.fork"]),
        (
            "ProcessPoolExecutor(max_workers=2)\n",
            ["m.py:1 builds ProcessPoolExecutor without a spawn context"],
        ),
        ("multiprocessing.Pool(2)\n", ["m.py:1 builds Pool without a spawn context"]),
        ("ProcessPoolExecutor(max_workers=2, mp_context=c)\n", []),
        ("multiprocessing.Process(target=f)\n", ["m.py:1 builds Process without a spawn context"]),
    ],
)
@pytest.mark.structural
def test_the_fork_rule_sees_each_kind_of_call(code: str, expected: list[str]) -> None:
    assert fork_rule_findings(ast.parse(code), "m.py") == expected
