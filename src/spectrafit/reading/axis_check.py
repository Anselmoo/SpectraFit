r"""Tell whether the axis column of a table looks like the wrong one (`axis_warnings`).

The reader takes columns by position, so a file ``intensity,energy`` is read with the intensity as
the axis. Two things together show it in the numbers, and only both together give a warning:

1. The axis turns: it falls back and it rises again, each by more than 1 % of its range
   (`MAX_FALL_BACK`). With the values :math:`x_i` and their range :math:`R`, the largest fall is
   :math:`\max_{i<j}(x_i - x_j)` and the largest rise :math:`\max_{i<j}(x_j - x_i)`; the smaller
   of the two is compared with :math:`R / 100`. A readback that trembles by less is an axis.
2. A column read as values does what an axis does: it never turns back, and it changes in more
   than half of its steps. The second half leaves out a constant column and the number of the
   scan, which stands still inside each scan of two points or more.

So a scan up and down, several scans in one file and a list of points in any order give no
warning by themselves. What the numbers cannot show gives none either: an axis and values that both
run in one direction, and a true axis that turns back itself. A legitimate loop beside a column
that only rises or falls, such as the time or the ring current, looks like a swap and is warned
about; without that column in ``value_indices`` the warning goes.

The check only speaks. It changes, sorts and refuses nothing.
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
import numpy.typing as npt

from spectrafit.steps.files import AxisWarning

if TYPE_CHECKING:
    from spectrafit.reading.columns import ColumnsOptions

MAX_FALL_BACK: Final = 0.01
"""The part of its range by which an axis may turn back and still count as running one way."""

MAX_NAMED_CANDIDATES: Final = 3
"""Most columns a warning names as the possible axis; the others are counted."""


def turns(values: npt.NDArray[np.float64]) -> bool:
    """Tell whether numbers go up and down by more than `MAX_FALL_BACK` of their range.

    The numbers are halved first, so that the difference of two finite numbers is finite.

    Args:
        values (npt.NDArray[np.float64]): Finite numbers, at least one, in the order of the file.

    Returns:
        bool: True if both the largest fall and the largest rise are above the limit.
    """
    halves = values / 2.0
    fall = np.max(np.maximum.accumulate(halves) - halves)
    rise = np.max(halves - np.minimum.accumulate(halves))
    return bool(min(fall, rise) > MAX_FALL_BACK * np.ptp(halves))


def runs_one_way(values: npt.NDArray[np.float64]) -> bool:
    """Tell whether numbers never turn back and change in more than half of their steps.

    Args:
        values (npt.NDArray[np.float64]): Finite numbers in the order of the file.

    Returns:
        bool: True for such numbers, rising or falling; False for fewer than two.
    """
    before, after = values[:-1], values[1:]
    if not ((after >= before).all() or (after <= before).all()):
        return False
    return bool(2 * np.count_nonzero(after != before) > before.size)


def axis_warnings(
    matrix: npt.NDArray[np.float64],
    values: Sequence[int],
    options: "ColumnsOptions",
    *,
    path: str,
    name: Callable[[int], str],
) -> tuple[AxisWarning, ...]:
    """Warn if the axis turns while a line read as values runs in one direction.

    A table without a point and a series the table does not have give no warning: the reader
    refuses them after this check and says why.

    Args:
        matrix (npt.NDArray[np.float64]): The table, one series per column.
        values (Sequence[int]): The series read as values, at least one, from 0.
        options ('ColumnsOptions'): What the read was asked for: the axis, whether a series is a
            column or a row of the file, and whether the values were named, which then have to
            change with the axis.
        path (str): The file, for the message.
        name (Callable[[int], str]): Names a series with its number and its header.

    Returns:
        tuple[AxisWarning, ...]: One warning, or none.
    """
    axis_index = options.axis_index
    points, series = matrix.shape
    if not points or max(values) >= series:
        return ()
    if not turns(matrix[:, axis_index]):
        return ()
    found = [index for index in values if runs_one_way(matrix[:, index])]
    if not found:
        return ()
    shown = tuple(found[:MAX_NAMED_CANDIDATES])
    more = len(found) - len(shown)
    instead = "" if options.value_indices is None else " and other value_indices"
    message = (
        f"{path}: {name(axis_index)} was read as the axis (axis_index {axis_index}), but its "
        f"numbers go up and down, while {_run([name(index) for index in shown], more)} in one "
        f"direction. If {'that' if len(found) == 1 else 'one of them'} is the axis, read the file "
        f"again with axis_index {_listed([str(index) for index in shown], 'or')}"
        f"{instead}. Nothing was changed: if "
        f"{name(axis_index)} is the axis, the read is right. axis_index counts from 0."
    )
    warning = AxisWarning(
        kind="axis_may_be_wrong_column",
        orientation=options.orientation,
        axis_index=axis_index,
        candidates=shown,
        more=more,
        message=message,
    )
    return (warning,)


def _run(names: list[str], more: int) -> str:
    """Write the subject and the verb of the candidates.

    Args:
        names (list[str]): The names, at least one.
        more (int): How many are not named.

    Returns:
        str: For example ``column 2 runs`` or ``column 2, column 3, column 4 and 2 more run``.
    """
    if more:
        return f"{', '.join(names)} and {more} more run"
    return f"{_listed(names, 'and')} {'runs' if len(names) == 1 else 'run'}"


def _listed(items: list[str], last: Literal["and", "or"]) -> str:
    """Join items as a sentence does.

    Args:
        items (list[str]): The items, at least one.
        last (Literal['and', 'or']): The word before the last item.

    Returns:
        str: For example ``1``, ``1 or 2`` and ``1, 2 or 3``.
    """
    if len(items) == 1:
        return items[0]
    return f"{', '.join(items[:-1])} {last} {items[-1]}"
