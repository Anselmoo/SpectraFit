"""The notice of an export that carries notes, shown below the cell that made it.

The library logs the notice and stays silent until a program asks for its log records.
A notebook asks when it loads the views or binds its project, and for this one
notice only.
"""

import logging
import sys
from typing import Final, TextIO

from spectrafit.project.annotation_export import NOTICE_LOGGER

_BELOW_THE_CELL: Final[logging.StreamHandler[TextIO]] = logging.StreamHandler()
"""Writes a notice to the standard error of the running cell."""


def _unseen(record: logging.LogRecord) -> bool:
    """Let a notice pass unless another handler of the program takes it already.

    The stream of the handler is assigned, not set with ``setStream``: that call flushes the
    stream of the notice before, which the cell that redirected it may have closed since.

    Args:
        record (logging.LogRecord): The notice.

    Returns:
        bool: True where no other handler takes a record of this level; the notice then goes to
            the present standard error, which a notebook may change from cell to cell.
    """
    _BELOW_THE_CELL.stream = sys.stderr
    others = (*logging.getLogger().handlers, *logging.getLogger("spectrafit").handlers)
    return all(
        isinstance(handler, logging.NullHandler) or record.levelno < handler.level
        for handler in others
    )


_BELOW_THE_CELL.addFilter(_unseen)


def show_notices() -> None:
    """Show the notice from now on; asking again changes nothing."""
    NOTICE_LOGGER.addHandler(_BELOW_THE_CELL)
