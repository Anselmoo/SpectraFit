"""A spy on file opens for the tests that nothing is opened for reading.

`spy_opens` records, through the interpreter's ``open`` audit event (raised by `open`,
`io.open`, `pathlib` and `os.open` alike), every open of a watched path or of a path below one,
compared on the absolute path without following a link, so a link that points away is caught
at its own name. A relative name, as an open against a folder descriptor gives it, is recorded
whatever it is, since its folder cannot be told from the event. The hook is installed once per
process (audit hooks cannot be removed) and records only while a spy is active.
"""

import os
import sys
from pathlib import Path

import pytest

_SPIES: tuple[tuple[tuple[str, ...], list[str]], ...] = ()
"""The active spies: their watched absolute paths and their records."""

_INSTALLED: list[bool] = []


def _below(name: str, roots: tuple[str, ...]) -> bool:
    return any(name == root or name.startswith(root + os.sep) for root in roots)


def _on_event(event: str, args: tuple[object, ...]) -> None:
    spies = _SPIES
    if event != "open" or not spies or not args:
        return
    path = args[0]
    if not isinstance(path, str | os.PathLike):
        return
    raw = os.fspath(path)
    if not isinstance(raw, str):
        return
    for roots, calls in spies:
        if not Path(raw).is_absolute() or _below(os.path.normpath(raw), roots):
            calls.append(raw)


def spy_opens(monkeypatch: pytest.MonkeyPatch, watched: tuple[Path, ...]) -> list[str]:
    """Record every open of a watched path until `monkeypatch.undo()`.

    Args:
        monkeypatch (pytest.MonkeyPatch): The test's patcher; undo it before asserting.
        watched (tuple[Path, ...]): The paths whose opens, and opens below them, are recorded.

    Returns:
        list[str]: The recorded opens, filled while the spy is active.
    """
    if not _INSTALLED:
        sys.addaudithook(_on_event)
        _INSTALLED.append(True)
    roots = tuple(os.path.normpath(path.absolute()) for path in watched)
    calls: list[str] = []
    monkeypatch.setattr(sys.modules[__name__], "_SPIES", (*_SPIES, (roots, calls)))
    return calls
