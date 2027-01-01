r"""The annotation log as the exports carry it.

A container (the report bundle, a snapshot, the replay artefact, the NeXus file of a map) gets the
log as one extra file: `log_bytes`, the very bytes of the log. A text export (a Longhand or
verification script, the recipe as TOML or Python, the session script, a CSV table) gets it as
comment lines: `log_comments`, a heading and then one line per entry, `COMMENT_PREFIX` and the
entry's canonical JSON envelope; `with_log_comments` puts them at the end of a finished text, and
`without_log_comments` takes them off again for a reader of the text. Markdown has no comment lines,
so `with_log_markdown` writes one HTML comment per entry, which a renderer does not show. A
structured export without comments (the recipe as MCP calls or graph, the ArviZ DataTree) gets one
text per entry: `log_lines`. Each carries the whole log, withdrawn annotations and withdrawals
included, and refuses a log that `AnnotationLog.read` refuses, so an export never leaves entries out
silently.

A note is free text of a user, and a comment line is a place where text could turn into code: a
line break ends the comment, and a hidden character can show another line than the one that is
there. Every character outside printable ASCII is therefore written as its JSON escape
(``\u00e9``). In canonical JSON such a character stands only inside a string, so the line stays
the same JSON value, and its canonical form is the log line again, byte for byte.

A finished export that carries a note says so once, through `tell_of_notes`: how many notes
go out, and that they may hold names and sample data, never what they say. `with_log_comments` and
`with_log_markdown` are the last act of an export and tell by themselves; an export that takes the
log another way calls `tell_of_notes` when it is done. A plan that writes nothing tells nothing. The
notice is a log record, so it is in no file, no stored document and no digest: ``sf`` and the MCP
server write it to standard error, a notebook with the views shows it below the cell, and the MCP
server sends it beside the tool result (`notices_heard`).
"""

import errno
import logging
import re
from collections.abc import Generator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from typing import Final

from spectrafit.errors import KEPT, LogError, describe
from spectrafit.project.annotations import AnnotationLog
from spectrafit.schema.io import MAX_LOG_BYTES, read_capped

COMMENT_PREFIX: Final = "# annotation: "
"""What stands before the envelope on the comment line of an entry."""

MARKDOWN_PREFIX: Final = "<!-- annotation: "
MARKDOWN_SUFFIX: Final = " -->"
"""What stands before and after the envelope in the Markdown comment of an entry."""

_HEADING: Final = "# Annotation log of the project, one entry per line, the oldest first."
_NEWLINE: Final = b"\n"
_NOT_PRINTABLE_ASCII: Final = re.compile(r"[^\x20-\x7e]")

_NOTE: Final = '"doc_type":"annotation"'
"""What only the envelope of a note holds: inside a text of an entry each quote is escaped."""

NOTICE_LOGGER: Final = logging.getLogger(__name__)
"""The logger of the notice; nothing else is logged on it."""

_HEARD: Final[ContextVar[list[str] | None]] = ContextVar("export_notices", default=None)
"""Where the notices of the running `notices_heard` block are kept."""


def tell_of_notes(carried: str) -> None:
    """Say once that a finished export carries notes: how many, never what they say.

    Withdrawn notes count, because their text goes out too; a withdrawal is no note. A closed
    standard error loses the line and never stops the export: `logging` reports a failed write on
    standard error too, and the ``ValueError`` of that report is dropped here.

    Args:
        carried (str): The entries as the export carries them, one per line, in any of the forms
            of this module. Without a note nothing is said.
    """
    count = sum(_NOTE in line for line in carried.split("\n"))
    if not count:
        return
    notes = "1 note goes" if count == 1 else f"{count} notes go"
    message = (
        f"this export carries the annotation log of the project: {notes} out with it, withdrawn "
        "ones included, and may hold names and sample data; read the log before you give the "
        "export away"
    )
    with suppress(ValueError):
        NOTICE_LOGGER.warning(message, extra=KEPT)
    heard = _HEARD.get()
    if heard is not None:
        heard.append(message)


@contextmanager
def notices_heard() -> Generator[list[str]]:
    """Collect the notices of the exports made in this block, for a door that shows them itself.

    Yields:
        list[str]: The notices so far, in order; those of a thread started with a copy of this
            context too, those of any other call never.
    """
    heard: list[str] = []
    token = _HEARD.set(heard)
    try:
        yield heard
    finally:
        _HEARD.reset(token)


def log_bytes(log: AnnotationLog) -> bytes:
    """Read the log for a container that carries it as a file.

    The bytes are read before the check. The log only grows, so the check covers all of them; a
    line another process was still writing is left out, because it was not in the log yet.

    Args:
        log (AnnotationLog): The log.

    Returns:
        bytes: The whole lines of the log file; empty for an empty or missing file.

    Raises:
        LogError: If the log is damaged or too large, as `AnnotationLog.read` says; the message
            names the file without its folder.
        OSError: If the file exists but cannot be read.
    """
    try:
        data = read_capped(log.path, MAX_LOG_BYTES)
    except FileNotFoundError:
        data = b""
    except OSError as error:
        if error.errno != errno.EFBIG:
            raise
        problem = f"the log {log.path.name} is {describe(error)}"
        raise LogError(problem, "restore the log from a backup") from error
    log.read()
    return data[: data.rfind(_NEWLINE) + 1]


def log_lines(log: AnnotationLog | None) -> tuple[str, ...]:
    """Give the log as one text per entry, for a structured export that has no comments.

    Args:
        log (AnnotationLog | None): The log; None for an export that belongs to no project.

    Returns:
        tuple[str, ...]: The lines of the log file in order, unchanged and without line ends; none
            for an empty log or None.
    """
    return () if log is None else tuple(log_bytes(log).decode().split("\n")[:-1])


def log_comments(log: AnnotationLog) -> tuple[str, ...]:
    """Write the log as comment lines of a Python, TOML or shell text.

    Args:
        log (AnnotationLog): The log.

    Returns:
        tuple[str, ...]: The heading and one line per entry in log order, without line ends, all
            printable ASCII; no line at all for an empty log.
    """
    entries = log_lines(log)
    if not entries:
        return ()
    return (_HEADING, *(COMMENT_PREFIX + _escaped(entry) for entry in entries))


def with_log_comments(text: str, log: AnnotationLog | None) -> str:
    """End a Python, TOML, shell or CSV export with the log as comment lines, and tell of its notes.

    Args:
        text (str): The finished text; its last line may lack its line end.
        log (AnnotationLog | None): The log of the project the text comes from; None for a text
            that belongs to no project.

    Returns:
        str: The text, an empty line and the lines of `log_comments`; the text itself, byte for
            byte, for an empty log or None.
    """
    comments = () if log is None else log_comments(log)
    tell_of_notes("\n".join(comments))
    return ended_with(text, comments)


def with_log_markdown(text: str, log: AnnotationLog | None) -> str:
    r"""End a Markdown export with the log as HTML comments, and tell of its notes.

    A renderer does not show the comments. An entry is escaped as on a comment line, and ``<`` and
    ``>`` are too (``\u003c``), so no note can end its comment.

    Args:
        text (str): The finished text.
        log (AnnotationLog | None): The log of the project the text comes from, or None.

    Returns:
        str: The text, an empty line and one comment per entry; the text itself, byte for byte, for
            an empty log or None.
    """
    lines = log_lines(log)
    entries = (
        _escaped(entry).replace("<", _escape("<")).replace(">", _escape(">")) for entry in lines
    )
    tell_of_notes("\n".join(lines))
    return ended_with(text, tuple(MARKDOWN_PREFIX + entry + MARKDOWN_SUFFIX for entry in entries))


def without_log_comments(text: str) -> str:
    """Take off the comment lines that `with_log_comments` put at the end of a CSV text.

    Only a whole block at the very end counts: an empty line, the heading and then nothing but
    entries, each closed. The last cell of the CSV tables that are read back never ends with a
    brace, so a cell that holds text like the block is not taken for it.

    Args:
        text (str): The text, with LF or CRLF line ends.

    Returns:
        str: The text before the block; the text itself if there is no such block.
    """
    start = text.rfind("\n" + _HEADING)
    if start < 0:
        return text
    heading, *entries = (line.removesuffix("\r") for line in text[start + 1 :].split("\n"))
    if entries and not entries[-1]:
        entries.pop()
    whole = heading == _HEADING and bool(entries)
    whole &= all(line.startswith(COMMENT_PREFIX) and line.endswith("}") for line in entries)
    before = text[:start].removesuffix("\r")
    return before if whole and before.endswith("\n") else text


def ended_with(text: str, comments: tuple[str, ...]) -> str:
    """Put comments at the end of a text, after an empty line.

    Args:
        text (str): The finished text; its last line may lack its line end.
        comments (tuple[str, ...]): The comments, one line each.

    Returns:
        str: The text with them; the text itself, byte for byte, without a comment.
    """
    if not comments:
        return text
    ended = text if text.endswith("\n") else text + "\n"
    return "\n".join((ended, *comments, ""))


def _escaped(entry: str) -> str:
    """Escape every character of a JSON text that is not printable ASCII.

    Args:
        entry (str): Canonical JSON, where such a character stands only inside a string.

    Returns:
        str: The same JSON value in printable ASCII.
    """
    return _NOT_PRINTABLE_ASCII.sub(lambda found: _escape(found[0]), entry)


def _escape(character: str) -> str:
    r"""Write a character as JSON escapes, a character above ``U+FFFF`` as its surrogate pair.

    Args:
        character (str): One character.

    Returns:
        str: One or two escapes of the form ``\uXXXX``.
    """
    units = character.encode("utf-16-be").hex()
    return "".join(f"\\u{units[start : start + 4]}" for start in range(0, len(units), 4))


__all__ = [
    "COMMENT_PREFIX",
    "MARKDOWN_PREFIX",
    "MARKDOWN_SUFFIX",
    "NOTICE_LOGGER",
    "ended_with",
    "log_bytes",
    "log_comments",
    "log_lines",
    "notices_heard",
    "tell_of_notes",
    "with_log_comments",
    "with_log_markdown",
    "without_log_comments",
]
