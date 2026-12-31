"""Which tools ``test_mcp_golden_results.py`` calls so that ``test_mcp_bounds.py`` need not.

The tables of the bounds file name each step by hand. A step they do not name, and a long-running
step, whose start they cannot follow, belong to the golden file, which calls them by their example.
"""

from collections.abc import Collection, Iterable
from typing import Final

from spectrafit.mcp._generator import step_tool_names
from spectrafit.mcp._runs import RUN_CANCEL, RUN_STATUS
from spectrafit.steps import UNIT_PREFIX, Step

RUN_TOOLS: Final = frozenset({RUN_STATUS, RUN_CANCEL})
"""The tools of no single step; listed only beside a long-running one."""


def tool_base(step_cls: type[Step]) -> str:
    """Give the name every tool of a step begins with.

    Args:
        step_cls (type[Step]): The step.

    Returns:
        str: ``<prefix>_<kind>``, the blocking view tool of a step that is not long-running.
    """
    return f"{UNIT_PREFIX[step_cls.unit]}_{step_cls.kind}"


def tools_called_elsewhere(written: Collection[str], steps: Iterable[type[Step]]) -> frozenset[str]:
    """Name what the tables of the bounds file leave to the golden file.

    Args:
        written (Collection[str]): The view tools the tables name, ``<prefix>_<kind>``.
        steps (Iterable[type[Step]]): The steps to look at.

    Returns:
        frozenset[str]: The base name and the tools of each step that is not written or is
            long-running, and the run tools beside a long-running one; empty while every step is
            written and none is flagged.
    """
    found: set[str] = set()
    for step_cls in steps:
        base = tool_base(step_cls)
        if step_cls.long_running:
            found |= RUN_TOOLS
        if step_cls.long_running or base not in written:
            found |= {base, *step_tool_names(step_cls)}
    return frozenset(found)
