"""The run ledger: one line per commit attempt, stored or not.

A `commit_result` call writes one `RunEntry`, whether the result was stored, did not
replay, or had broken lineage, so a refusal is as visible as a success; a
lineage that cannot be read (a kept step refused after a ``NUMERICS_EPOCH`` bump) is
recorded as broken lineage too. The ledger is an append-only JSON Lines file; it is project
history, not a store document, so it leaves every content id alone. Each line carries
``format`` (`LEDGER_FORMAT`).

An append is one write and an fsync, but a crash can still leave a last line without its
newline. If that line is still a valid entry (only the newline is missing), a read keeps it
and the next append ends it with the newline. Otherwise it was never a whole entry: a read
leaves it out, and the next append cuts it off first, so the new entry is never glued to
it. Before cutting anything, the append checks that the ledger is a plain file of its own
(no hard link) and that its own folder is not a symbolic link, so a link planted in the
project never makes it shorten a file elsewhere. A link higher up is the project's own
path (a symlinked home folder, macOS ``/var``) and is followed.

The append is a read-modify-write, so it runs under an exclusive kernel lock on the open ledger
descriptor: a blocking POSIX ``flock`` in a helper thread,
bounded by a watchdog of `LEDGER_LOCK_TIMEOUT_SECONDS`, then `LedgerBusyError`. The kernel
queues the waiter, so a writer in a tight loop cannot starve it, and no signal or alarm is used,
so it works off the main thread. The lock belongs to the opened file, not to the path: once it
is held, the append checks once that the path still names that file (same device and inode). If
the ledger was replaced or renamed aside while the append waited for the lock (a checkout, a
restore, an editor's save by rename), it lets go, opens the path again and retries within the
same deadline. A rename after that check, during the read, write and fsync, is not excluded: an
advisory lock binds only the writers that take it, never a process that renames the file. Every
exit after the lock is taken, an error or an interrupt included, releases it and closes the
descriptor. No lock file exists, so a crash leaves nothing behind; the lock is released
explicitly before the close, so a forked copy of the descriptor never keeps it. The descriptor
is not inherited across exec (``O_CLOEXEC``). Readers take no lock: a live writer's half-written
last line reads as torn. The append creates no folder: a missing ``.spectrafit`` is refused,
never re-created. `append_locked` and `read_lines` are the one implementation that the operation
log of `spectrafit.project.operation_log` shares.
"""

import errno
import logging
import os
import stat
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from spectrafit.errors import KEPT, LogError, LogWriteError, SpectraFitError, describe
from spectrafit.project.hashing import ContentHash
from spectrafit.project.identities import Digest, RunId
from spectrafit.schema.io import MAX_LOG_BYTES, read_capped

_O_NOFOLLOW: Final = getattr(os, "O_NOFOLLOW", 0)
_O_BINARY: Final = getattr(os, "O_BINARY", 0)
_O_CLOEXEC: Final = getattr(os, "O_CLOEXEC", 0)
_KIND: Final = "run ledger"

LEDGER_OPEN_FLAGS: Final = (
    os.O_RDWR | os.O_APPEND | os.O_CREAT | _O_NOFOLLOW | _O_BINARY | _O_CLOEXEC
)
"""Flags of a ledger opened for an append: never a link, never inherited across exec."""
_NEW_PROJECT: Final = "continue in a new project; this one stays readable"
_NEWLINE: Final = b"\n"
_LOG: Final = logging.getLogger(__name__)

LEDGER_FORMAT: Final = 1
"""Format of a run-ledger line; a change of the line layout bumps it."""

LEDGER_LOCK_TIMEOUT_SECONDS: Final = 10.0
"""Longest wait for the append lock before `LedgerBusyError`."""

_WINDOWS_LOCK_OFFSET: Final = 2**40
"""Byte locked on Windows: far past any real ledger size, so readers are never blocked."""


class LedgerBusyError(SpectraFitError):
    """Another process held the append lock of a ledger for longer than the timeout."""


type RunStatus = Literal["stored", "not_reproducible", "broken_lineage"]
"""What became of a commit attempt."""


class RunFlag(BaseModel):
    """Something a commit could not check, recorded beside its status.

    Attributes:
        code (Literal['raw_not_stored_when_read']): The raw signal at ``content_id`` was not
            in the store before the commit (or an earlier commit flagged it), so nothing
            ties its values to its source file: it may be an edited copy.
        content_id (ContentHash): The document the flag is about.
        message (str): What it means, in words.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    code: Literal["raw_not_stored_when_read"]
    content_id: ContentHash
    message: str = Field(min_length=1)


class RunEntry(BaseModel):
    """One commit attempt.

    Attributes:
        format (Literal[1]): The line format, `LEDGER_FORMAT`; always written.
        run_id (RunId): New for every attempt.
        status (RunStatus): Stored, or why not.
        spec_key (Digest | None): SpecKey of the recipe; None when the lineage is broken.
        result_digest (Digest | None): ResultDigest of the candidate.
        content_id (ContentHash | None): Content id of the candidate.
        reason (str | None): Why it was not stored; None when stored.
        flags (tuple[RunFlag, ...]): What the commit could not check, stored or not.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    format: Literal[1] = LEDGER_FORMAT
    run_id: RunId
    status: RunStatus
    spec_key: Digest | None = None
    result_digest: Digest | None = None
    content_id: ContentHash | None = None
    reason: str | None = Field(default=None, min_length=1)
    flags: tuple[RunFlag, ...] = ()

    @property
    def stored(self) -> bool:
        """Whether the result was stored.

        Returns:
            bool: True only for status ``stored``.
        """
        return self.status == "stored"


class RunLedger(BaseModel):
    """An append-only JSON Lines file of `RunEntry`.

    Attributes:
        path (Path): The ledger file; created on the first append, in a folder that
            must exist (`append` makes no folder).
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    path: Path

    def append(self, entry: RunEntry) -> RunEntry:
        """Write one entry durably at the end of the file, under the append lock.

        A last line without its newline (left by a crash) is ended with one if it is a valid
        entry, else cut off, so the new entry starts on a line of its own.
        `check_ledger_path` and `append_locked` raise `LogWriteError` if the ledger's folder does
        not exist or is a symbolic link, the ledger path is a symbolic link (the open also
        refuses to follow one that appears after this check, where the platform allows it),
        or the opened ledger is not a regular file with a single link; `append_locked`
        raises `LedgerBusyError` if another process holds the lock past the timeout.
        Nothing is written then.

        Args:
            entry (RunEntry): The entry.

        Returns:
            RunEntry: The same entry.
        """
        self.append_together((entry,))
        return entry

    def append_together(self, entries: tuple[RunEntry, ...]) -> None:
        """Write the entries of one batch with one write, under one hold of the append lock.

        The rules and errors are those of `append`: a refused write records none of them.

        Args:
            entries (tuple[RunEntry, ...]): The entries, at least one, in write order.
        """
        lines = _NEWLINE.join(entry.model_dump_json().encode() for entry in entries)
        check_ledger_path(self.path, _KIND)
        descriptor = os.open(self.path, LEDGER_OPEN_FLAGS, 0o666)
        append_locked(descriptor, self.path, _KIND, lambda _kept: lines, _is_run_entry)

    def entries(self) -> tuple[RunEntry, ...]:
        """Read every entry in write order, without a lock.

        A last line without its newline is kept if it is a valid entry, else left out: it
        was never a whole entry.

        Returns:
            tuple[RunEntry, ...]: The entries; empty if the file does not exist yet.

        Raises:
            LogError: If a whole line is not a valid entry.
        """
        lines = read_lines(self.path, _KIND, _is_run_entry)
        entries: list[RunEntry] = []
        for number, line in enumerate(lines, start=1):
            try:
                entries.append(RunEntry.model_validate_json(line))
            except ValidationError as error:
                problem = f"run ledger line {number} is not a valid entry"
                raise LogError(problem, "restore the ledger from version control") from error
        return tuple(entries)


type LineOf = Callable[[bytes], bytes]
"""Build the new line (without its newline) from the whole lines already in the file."""

type IsEntry = Callable[[bytes], bool]
"""Tell whether one line, without its newline, is a valid entry."""


def append_locked(
    descriptor: int, path: Path, kind: str, line_of: LineOf, is_entry: IsEntry
) -> bytes:
    """Append one line to a JSON Lines ledger under its exclusive append lock.

    Takes over ``descriptor`` (opened with `LEDGER_OPEN_FLAGS` after `check_ledger_path`)
    and closes it; `_lock_at_path` may swap it for a fresh descriptor of the path. The whole
    span runs under the lock: read, torn-tail check, cut or newline, write and fsync; the lock
    is released explicitly before the close. A file that is not regular or has another link
    raises `LogWriteError`, so does one that would grow beyond `MAX_LOG_BYTES`, a lock not free
    within the timeout raises `LedgerBusyError`; nothing is written then.

    Args:
        descriptor (int): The open ledger.
        path (Path): The ledger file, for messages.
        kind (str): What the file is, for messages, e.g. ``"run ledger"``.
        line_of (LineOf): Builds the new line from the whole lines kept in the file.
        is_entry (IsEntry): Tells whether a last line without its newline is a whole entry.

    Returns:
        bytes: The line written, without its newline.
    """
    locked = _lock_at_path(descriptor, path, kind)
    try:
        with os.fdopen(locked, "r+b", closefd=False) as handle:
            _require_room(path, kind, os.fstat(locked).st_size)
            data = handle.read()
            start = _torn_start(data)
            if start is not None and is_entry(data[start:]):
                _LOG.warning(
                    "%s %s: ended a last line that had no newline", kind, path.name, extra=KEPT
                )
                handle.write(_NEWLINE)
                data += _NEWLINE
            elif start is not None:
                _LOG.warning("%s %s: cut off a torn last line", kind, path.name, extra=KEPT)
                handle.truncate(start)
                data = data[:start]
            line = line_of(data)
            _require_room(path, kind, len(data) + len(line) + 1)
            handle.write(line + _NEWLINE)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        _let_go(locked, held=True)
    return line


def _require_room(path: Path, kind: str, size: int) -> None:
    """Refuse an append after which the ledger could not be read back.

    Args:
        path (Path): The ledger file, for the message.
        kind (str): What the file is, for the message.
        size (int): Its size in bytes, now or with the new line.

    Raises:
        LogWriteError: If the size is over `MAX_LOG_BYTES`.
    """
    if size > MAX_LOG_BYTES:
        problem = f"the {kind} {path.name} would be larger than {MAX_LOG_BYTES} bytes"
        raise LogWriteError(problem, _NEW_PROJECT)


def _whole_file(path: Path, kind: str) -> bytes:
    """Read a ledger of at most `MAX_LOG_BYTES`.

    Args:
        path (Path): The ledger file.
        kind (str): What the file is, for the message.

    Returns:
        bytes: Its content.

    Raises:
        LogError: If it is larger.
        OSError: If it cannot be read.
    """
    try:
        return read_capped(path, MAX_LOG_BYTES)
    except OSError as error:
        if error.errno != errno.EFBIG:
            raise
        problem = f"the {kind} {path.name} is {describe(error)}"
        raise LogError(problem, "restore the log from version control") from error


def _lock_at_path(descriptor: int, path: Path, kind: str) -> int:
    """Hold the append lock on the file the path names now, all within one deadline.

    The deadline is `LEDGER_LOCK_TIMEOUT_SECONDS` from the first attempt. Each attempt is
    `_lock_if_at_path`; when the file left the path while the attempt waited, the path is
    checked (`check_ledger_path`) and opened again for the next attempt. So there is no retry
    count; a path that keeps changing ends in `LedgerBusyError` at the deadline, like a held
    lock. The identity is checked once per attempt, before the read: a rename after it is not
    seen. Every descriptor but the returned one is closed, also when a check, the open or the
    lock raises (`LogWriteError`, `LedgerBusyError`, `OSError`); the error propagates unchanged.

    Args:
        descriptor (int): The open ledger, taken over.
        path (Path): The ledger file.
        kind (str): What the file is, for messages.

    Returns:
        int: A descriptor of the file at ``path``, its lock held.
    """
    deadline = time.monotonic() + LEDGER_LOCK_TIMEOUT_SECONDS
    while not _lock_if_at_path(descriptor, path, kind, deadline):
        check_ledger_path(path, kind)
        descriptor = os.open(path, LEDGER_OPEN_FLAGS, 0o666)
    return descriptor


def _lock_if_at_path(descriptor: int, path: Path, kind: str, deadline: float) -> bool:
    """Take the lock on one open ledger and keep it only if the path still names that file.

    Checks the open file (`_require_plain_file`), takes the lock with the time left until
    ``deadline``, then asks `_still_at_path`. Unless it returns True, the descriptor is closed
    and the lock, if it was taken, released explicitly first: on False, and on any error or
    interrupt (an `OSError` of the identity check, a `KeyboardInterrupt`), which then propagates.

    Args:
        descriptor (int): The open ledger, taken over.
        path (Path): The ledger file.
        kind (str): What the file is, for messages.
        deadline (float): End of the whole wait, on the `time.monotonic` clock.

    Returns:
        bool: True if the lock is held on the file at ``path``; the descriptor stays open.
    """
    held = False
    try:
        _require_plain_file(descriptor, path, kind)
        _acquire(descriptor, path, kind, deadline - time.monotonic())
        held = True
        at_path = _still_at_path(descriptor, path)
    except BaseException:
        _let_go(descriptor, held=held)
        raise
    if not at_path:
        _let_go(descriptor, held=True)
    return at_path


def _let_go(descriptor: int, *, held: bool) -> None:
    """Release the lock explicitly if it is held, then close the descriptor in any case.

    Args:
        descriptor (int): The open ledger.
        held (bool): Whether this process holds its lock; an unheld region is not unlocked,
            which on Windows would raise.
    """
    try:
        if held:
            _release(descriptor)
    finally:
        os.close(descriptor)


def _still_at_path(descriptor: int, path: Path) -> bool:
    """Tell whether ``path`` still names the open file (same device and inode, no link followed).

    The link count is not enough: a file renamed aside keeps its one link.

    Args:
        descriptor (int): The open ledger.
        path (Path): The ledger file.

    Returns:
        bool: False if the path is gone or names another file.
    """
    try:
        named = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return False
    opened = os.fstat(descriptor)
    return (opened.st_dev, opened.st_ino) == (named.st_dev, named.st_ino)


def read_lines(path: Path, kind: str, is_entry: IsEntry) -> tuple[bytes, ...]:
    """Read the whole lines of a JSON Lines ledger, without a lock.

    Args:
        path (Path): The ledger file.
        kind (str): What the file is, for messages.
        is_entry (IsEntry): Tells whether a last line without its newline is a whole entry.

    Returns:
        tuple[bytes, ...]: The lines; a torn last line is left out; empty if no file.
    """
    if not path.is_file():
        return ()
    data = _whole_file(path, kind)
    start = _torn_start(data)
    if start is not None and not is_entry(data[start:]):
        _LOG.warning("%s %s: left out a torn last line", kind, path.name, extra=KEPT)
        data = data[:start]
    return tuple(data.splitlines())


def has_torn_last_line(path: Path, is_entry: IsEntry) -> bool:
    """Tell whether a ledger's last line is torn, the line `read_lines` leaves out.

    Args:
        path (Path): The ledger file.
        is_entry (IsEntry): Tells whether a last line without its newline is a whole entry.

    Returns:
        bool: True if the file ends in a line without its newline that is no whole entry;
            False for a missing file.
    """
    if not path.is_file():
        return False
    data = _whole_file(path, "ledger")
    start = _torn_start(data)
    return start is not None and not is_entry(data[start:])


def check_ledger_path(path: Path, kind: str) -> None:
    """Check a ledger's place before it is opened: its folder exists, nothing is a link.

    No folder is made: a missing ``.spectrafit`` is refused, never re-created.

    Args:
        path (Path): The ledger file.
        kind (str): What the file is, for messages.

    Raises:
        LogWriteError: If the folder is missing or a symbolic link, or the file is a link.
    """
    folder = path.parent
    if folder.is_symlink():
        problem = f"the folder of {kind} {path.name} is a symbolic link"
        raise LogWriteError(problem, "replace the link with the folder itself")
    if not folder.is_dir():
        problem = f"the folder of {kind} {path.name} does not exist"
        raise LogWriteError(
            problem, "run sf project init, or restore the project's .spectrafit folder"
        )
    if path.is_symlink():
        problem = f"{kind} {path.name} is a symbolic link"
        raise LogWriteError(problem, "replace the link with the ledger file itself")


def _require_plain_file(descriptor: int, path: Path, kind: str) -> None:
    """Refuse an opened ledger that is not a regular file of its own; the caller closes it.

    Args:
        descriptor (int): The open ledger.
        path (Path): The ledger file, for the message.
        kind (str): What the file is, for the message.

    Raises:
        LogWriteError: If it is not a regular file or has another hard link.
    """
    facts = os.fstat(descriptor)
    if not stat.S_ISREG(facts.st_mode) or facts.st_nlink != 1:
        problem = f"{kind} {path.name} is not a plain file of its own"
        raise LogWriteError(problem, "replace it with a ledger file that has no other link")


type _Outcome = Literal["held", "abandoned"] | OSError
"""How one lock attempt ended: the lock is held, the caller gave up, or the lock call failed."""


def _acquire(descriptor: int, path: Path, kind: str, timeout: float) -> None:
    """Take the exclusive append lock, waiting at most ``timeout`` seconds.

    No time left (``timeout <= 0``) is a timeout at once. The message names the whole wait,
    `LEDGER_LOCK_TIMEOUT_SECONDS`, of which ``timeout`` is what is left.

    Args:
        descriptor (int): The open ledger.
        path (Path): The ledger file, for the message.
        kind (str): What the file is, for the message.
        timeout (float): Longest wait of this attempt, in seconds; on Windows `msvcrt`'s own
            retry of about 10 s applies instead.

    Raises:
        LedgerBusyError: If the lock is still held by another process at the deadline.
        OSError: If the lock call itself fails (not a timeout).
    """  # noqa: DOC502  # raised by the helper thread's lock call
    if timeout <= 0:
        taken = False
    elif sys.platform == "win32":
        import msvcrt  # noqa: PLC0415  # Windows only

        # LK_LOCK retries for about 10 s, then raises: that is the watchdog on Windows
        position = os.lseek(descriptor, 0, os.SEEK_CUR)
        os.lseek(descriptor, _WINDOWS_LOCK_OFFSET, os.SEEK_SET)
        try:
            msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
            taken = True
        except OSError:
            taken = False
        finally:
            os.lseek(descriptor, position, os.SEEK_SET)
    else:
        taken = _flock_with_watchdog(descriptor, timeout)
    if not taken:
        seconds = LEDGER_LOCK_TIMEOUT_SECONDS
        problem = f"{kind} {path.name} is held by another process for more than {seconds:g} s"
        raise LedgerBusyError(
            problem,
            "wait for the other SpectraFit process on this project to finish or stop it, "
            "then run the command again",
        )


def _flock_with_watchdog(descriptor: int, timeout: float) -> bool:
    """Wait in a blocking ``flock`` on a helper thread; give up after ``timeout`` seconds.

    The helper locks its own descriptor, a non-inheritable duplicate (``O_CLOEXEC``) of the
    ledger's, so the lock belongs to the ledger's open file and `_release` frees it. The
    caller waits on an event. On a timeout it marks the attempt abandoned; if the helper
    gets the lock later, it releases it at once and closes its descriptor, so no lock is ever
    held without an owner. A helper ends when its ``flock`` returns.

    Args:
        descriptor (int): The open ledger.
        timeout (float): Longest wait, in seconds.

    Returns:
        bool: True if the lock is held, False on a timeout.

    Raises:
        OSError: If the lock call fails.
    """  # noqa: DOC502  # raised in the helper thread, re-raised here
    import fcntl  # noqa: PLC0415  # POSIX only

    helper = os.dup(descriptor)
    done = threading.Event()
    guard = threading.Lock()
    outcome: list[_Outcome] = []

    def wait_for_lock() -> None:
        try:
            fcntl.flock(helper, fcntl.LOCK_EX)
        except OSError as error:
            with guard:
                if not outcome:
                    outcome.append(error)
            os.close(helper)
            done.set()
            return
        with guard:
            abandoned = bool(outcome)
            if abandoned:
                fcntl.flock(helper, fcntl.LOCK_UN)
            else:
                outcome.append("held")
        os.close(helper)
        done.set()

    threading.Thread(target=wait_for_lock, name="ledger-lock", daemon=True).start()
    try:
        done.wait(timeout)
    finally:
        with guard:
            if not outcome:
                outcome.append("abandoned")
    first = outcome[0]
    if isinstance(first, OSError):
        raise first
    return first == "held"


def _release(descriptor: int) -> None:
    """Release the append lock explicitly; a forked copy of the descriptor keeps nothing.

    Args:
        descriptor (int): The open ledger whose lock this process holds.
    """
    if sys.platform == "win32":
        import msvcrt  # noqa: PLC0415  # Windows only

        position = os.lseek(descriptor, 0, os.SEEK_CUR)
        os.lseek(descriptor, _WINDOWS_LOCK_OFFSET, os.SEEK_SET)
        try:
            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
        finally:
            os.lseek(descriptor, position, os.SEEK_SET)
        return
    import fcntl  # noqa: PLC0415  # POSIX only

    fcntl.flock(descriptor, fcntl.LOCK_UN)


def _torn_start(data: bytes) -> int | None:
    """Find where a last line without its newline starts.

    Args:
        data (bytes): The ledger's bytes.

    Returns:
        int | None: The offset of the last line when it has no newline, else None.
    """
    if not data or data.endswith(_NEWLINE):
        return None
    return data.rfind(_NEWLINE) + 1


def _is_run_entry(line: bytes) -> bool:
    """Tell whether one line is a valid run entry.

    Args:
        line (bytes): The line without its newline.

    Returns:
        bool: True if the line validates as a `RunEntry`.
    """
    try:
        RunEntry.model_validate_json(line)
    except ValidationError:
        return False
    return True
