"""The terminal colours of the CLI: three roles, never off a terminal.

Plain text comes first, colour second; data rows neutral; only the cell of concern on standard error
and the final status line borrow semantic colour. So the CLI paints exactly two things: the status
word of its one-line summary (``done``, ``recorded``, ``committed``: success; ``dry run``: warning)
and an error line on standard error with its next step (danger). Command names, data and the hints
on standard output stay plain.

The values are the dark values of the semantic colours in `spectrafit._design_tokens`, since
the terminal is dark-only; warning is a sand colour, not orange, the same token the report uses. A
test keeps each above 3:1 on black (WCAG 1.4.11). On a terminal without 24-bit colour the 16-colour
code is sent, which the terminal's own palette maps to its green, yellow and red.

This module is plain data and the standard library: no ``rich``, so the import contract of the
CLI adapter stays as it is. Colour is never the only cue: the words of a line stay
as they are, and a stream that is not a terminal and ``NO_COLOR`` (set, even empty; no-color.org)
give the text back byte for byte, whatever any setting says. The setting
``show.color`` decides the rest: ``never`` paints nothing, ``auto`` paints a terminal unless
``TERM=dumb``, ``always`` paints a terminal even then.

The settings are read only for a stream that could be painted, so this module imports them late.
"""

import os
from contextvars import ContextVar
from pathlib import Path
from typing import Final, Literal, TextIO

from pydantic import BaseModel, ConfigDict

from spectrafit._design_tokens import DANGER, SUCCESS, WARNING

type Role = Literal["success", "warning", "danger"]
"""What a coloured piece of text means: a good outcome, a cautious one, or an error."""

_TRUE_COLOUR: Final = frozenset({"truecolor", "24bit"})
"""The values of ``COLORTERM`` that announce 24-bit colour."""

_RESET: Final = "\x1b[0m"
"""The sequence that ends every painted text."""


SETTINGS_ROOT: Final[ContextVar[tuple[Path | None] | None]] = ContextVar(
    "settings_root", default=None
)
"""The project root of the running command, in a tuple; None before a command bound it."""

NAMED_ROOT: Final[ContextVar[Path | None]] = ContextVar("named_root", default=None)
"""The project folder the command line names, for an error raised before a command bound it."""


class TerminalColour(BaseModel):
    """One role of the terminal theme.

    Attributes:
        role (Role): The meaning the colour carries.
        source (str): The token of `spectrafit._design_tokens` the value comes from.
        hex (str): The 24-bit value as ``#rrggbb``.
        basic (int): The SGR code of the 16-colour fallback: 31, 32 or 33.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Role
    source: str
    hex: str
    basic: int


THEME: Final = (
    TerminalColour(
        role="success", source="success (system-green, default)", hex=SUCCESS.dark, basic=32
    ),
    TerminalColour(
        role="warning", source="warning (sand, oklch(0.75 0.09 78))", hex=WARNING.dark, basic=33
    ),
    TerminalColour(role="danger", source="danger (system-red, default)", hex=DANGER.dark, basic=31),
)
"""The three roles, one entry each; a test keeps every one above 3:1 on black."""


def _chosen_colour() -> str:
    """Read ``show.color`` for the project of the running command.

    This runs while an error is being written, so nothing is raised here: a refused place is
    left out (`resolve_settings`), and the command that reads the settings reports it.

    Returns:
        str: ``auto``, ``always`` or ``never``.
    """
    from spectrafit.project.settings import (  # noqa: PLC0415 -- only for a terminal
        resolve_settings,
    )

    bound = SETTINGS_ROOT.get()
    report, _ = resolve_settings(project_root=NAMED_ROOT.get() if bound is None else bound[0])
    return str(report.of("show.color").value)


def colour_enabled(stream: TextIO) -> bool:
    """Say whether text written to a stream may carry colour.

    Args:
        stream (TextIO): The stream the text goes to.

    Returns:
        bool: False when ``NO_COLOR`` is set (to any value, the empty one included), when the
            stream is not a terminal, which includes a stream whose ``isatty`` raises, or when
            ``show.color`` is ``never``; on ``auto`` also False when ``TERM`` is ``dumb``; True
            otherwise.

    Examples:
        >>> import io
        >>> colour_enabled(io.StringIO())
        False
    """
    if "NO_COLOR" in os.environ:
        return False
    try:
        terminal = stream.isatty()
    except ValueError:
        return False
    if not terminal:
        return False
    choice = _chosen_colour()
    return choice == "always" or (choice == "auto" and os.environ.get("TERM") != "dumb")


def paint(text: str, role: Role, stream: TextIO) -> str:
    """Colour a text for a stream, or give it back unchanged.

    Args:
        text (str): The text.
        role (Role): The role whose colour it gets.
        stream (TextIO): The stream the text goes to; see `colour_enabled`.

    Returns:
        str: ``text`` itself when the stream takes no colour; otherwise ``text`` between the
            start sequence and ``ESC [ 0 m``. The start sequence is ``ESC [ 38;2;R;G;B m`` when
            ``COLORTERM`` is ``truecolor`` or ``24bit`` and ``ESC [ <basic> m`` otherwise.

    Examples:
        >>> import io
        >>> paint("done", "success", io.StringIO())
        'done'
    """
    if not colour_enabled(stream):
        return text
    colour = next(entry for entry in THEME if entry.role == role)
    if os.environ.get("COLORTERM") in _TRUE_COLOUR:
        red, green, blue = (int(colour.hex[start : start + 2], 16) for start in (1, 3, 5))
        code = f"38;2;{red};{green};{blue}"
    else:
        code = str(colour.basic)
    return f"\x1b[{code}m{text}{_RESET}"
