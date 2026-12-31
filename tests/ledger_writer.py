"""A second writer process for the ledger lock tests; run as a script.

Modes (first argument), each followed by the ledger path:

- ``runs <path> <count> <pad> [<go>]``: append up to ``count`` run entries, each with a
  reason of ``pad`` characters (0: no reason); stop at the first `LedgerBusyError` and print
  how many were written. With a ``go`` file, the first append that finds a torn last line
  prints ``torn`` and waits between its read and its cut until ``go`` exists (exit 3 after
  60 s), so the test can append exactly where only the lock keeps it out, and say when it has.
- ``ops <path> <count> <pad> [<go>]``: the same with operations of a step whose text field
  has ``pad`` characters.
- ``hold <path> <seconds>``: append one run entry; inside the locked span (at the fsync)
  print ``locked``, sleep ``seconds``, then finish the append normally.
- ``fork <path> <finish|hang>``: append one run entry; inside the locked span fork a child
  that keeps its copy of the descriptor until the test kills it (it exits by itself only
  after `_CHILD_BACKSTOP_SECONDS`), print the child's pid and ``locked``, then finish the
  append (``finish``) or sleep until killed (``hang``). The test owns the child's lifetime:
  a fixed short sleep let it exit, under load, before the test checked that it still lived.
- ``where <path>``: print this process's ``sys.path`` as JSON and append nothing.

The tests start it with the parent test process's ``sys.path`` as ``PYTHONPATH``, so it imports
the same ``spectrafit`` tree as the test (under mutmut, the mutated copy in ``mutants/``).

``SPECTRAFIT_TEST_NO_LOCK=1`` replaces the lock with nothing, for the runs that record what
the lock prevents. The forking helper lives under ``tests/``: a gate test
bans ``os.fork`` in ``src/`` only.
"""

import json
import os
import sys
import time
import warnings
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import ClassVar
from unittest import mock

from pydantic import BaseModel

from spectrafit.project import ledger
from spectrafit.project.identities import new_run_id
from spectrafit.project.ledger import LedgerBusyError, RunEntry, RunLedger
from spectrafit.project.operation_log import OperationLog
from spectrafit.steps import Step, Unit

_REAL_FSYNC = os.fsync
_CHILD_BACKSTOP_SECONDS = 120.0
"""Longest life of a forked child the test never killed (a test that died before its cleanup)."""


class _Text(BaseModel):
    text: str


class PaddedStep(Step):
    """A step whose one field makes its operation as long as the test needs."""

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "padded"
    summary: ClassVar[str] = "A test step."
    output_model: ClassVar[type[BaseModel]] = _Text

    text: str


def _entry(pad: int) -> RunEntry:
    reason = "x" * pad if pad > 0 else None
    status = "stored" if reason is None else "not_reproducible"
    return RunEntry(run_id=new_run_id(), status=status, reason=reason)


def _say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _hold_then(stack: ExitStack, action: str, seconds: float) -> None:
    """Patch the fsync of the append: say ``locked`` there, wait, then do it.

    The lock helper thread may still be ending when ``fork`` forks. Python then warns that the
    child may deadlock; this child only sleeps and exits, so that one warning is ignored.

    Args:
        stack (ExitStack): Undoes the patch at exit.
        action (str): ``hold``, or ``fork`` to fork a child first and print its pid.
        seconds (float): Time to hold the lock; negative: until killed.
    """
    warnings.filterwarnings("ignore", "This process .* is multi-threaded", DeprecationWarning)

    def fsync(fd: int) -> None:
        if action == "fork":
            child = os.fork()
            if child == 0:
                time.sleep(_CHILD_BACKSTOP_SECONDS)
                os._exit(0)
            _say(str(child))
        _say("locked")
        if seconds < 0:
            time.sleep(3600.0)
        time.sleep(seconds)
        _REAL_FSYNC(fd)

    stack.enter_context(mock.patch.object(os, "fsync", fsync))


_GO_WAIT_SECONDS = 60.0


def _pause_at_torn_tail(stack: ExitStack, go: Path) -> None:
    """Wait once, between the read and the cut of the first append that finds a torn tail.

    Prints ``torn``, then waits until ``go`` exists; without it after `_GO_WAIT_SECONDS` the
    process exits with code 3, so a test that never answers fails instead of hanging.

    Args:
        stack (ExitStack): Undoes the patch at exit.
        go (Path): The file the test makes to let the append go on.
    """
    real = ledger._torn_start  # noqa: SLF001  # wrapped, not replaced
    paused: list[bool] = []

    def torn_start(data: bytes) -> int | None:
        start = real(data)
        if start is not None and not paused:
            paused.append(True)
            _say("torn")
            deadline = time.monotonic() + _GO_WAIT_SECONDS
            while not go.exists():
                if time.monotonic() > deadline:
                    raise SystemExit(3)
                time.sleep(0.01)
        return start

    stack.enter_context(mock.patch.object(ledger, "_torn_start", torn_start))


def _until_busy(count: int, append: Callable[[], BaseModel]) -> str:
    """Append up to ``count`` times; stop at the first `LedgerBusyError`.

    Args:
        count (int): Appends to try.
        append (Callable[[], BaseModel]): One append.

    Returns:
        str: How many appends succeeded and the longest one in seconds, space separated.
    """
    worst = 0.0
    for done in range(count):
        started = time.monotonic()
        try:
            append()
        except LedgerBusyError:
            return f"{done} {worst:.3f}"
        worst = max(worst, time.monotonic() - started)
    return f"{count} {worst:.3f}"


def _no_lock(descriptor: int, path: Path, kind: str, timeout: float) -> None:
    del descriptor, path, kind, timeout


def _never_held(descriptor: int) -> None:
    del descriptor


def main(argv: list[str]) -> None:
    with ExitStack() as stack:
        _run(stack, argv)


def _run(stack: ExitStack, argv: list[str]) -> None:
    mode, path = argv[0], Path(argv[1])
    if os.environ.get("SPECTRAFIT_TEST_NO_LOCK") == "1":
        stack.enter_context(mock.patch.object(ledger, "_acquire", _no_lock))
        stack.enter_context(mock.patch.object(ledger, "_release", _never_held))
    if mode in {"runs", "ops"} and len(argv) > 4:
        _pause_at_torn_tail(stack, Path(argv[4]))
    if mode == "runs":
        runs = RunLedger(path=path)
        _say(_until_busy(int(argv[2]), lambda: runs.append(_entry(int(argv[3])))))
    elif mode == "ops":
        log = OperationLog(path=path)
        step = PaddedStep(text="y" * max(int(argv[3]), 1))
        _say(_until_busy(int(argv[2]), lambda: log.append(origin="human", step=step)))
    elif mode == "hold":
        _hold_then(stack, "hold", float(argv[2]))
        RunLedger(path=path).append(_entry(0))
    elif mode == "fork":
        _hold_then(stack, "fork", 0.0 if argv[2] == "finish" else -1.0)
        RunLedger(path=path).append(_entry(0))
    elif mode == "where":
        del path
        _say(json.dumps(sys.path))
    else:
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
