"""What a door makes of a tree: its hash, or the text of its limit refusal.

The random trees of seeds 0-9999 hold constant exponents far above the limit of 100, which the
doors refuse. A door test compares outcomes instead of bare hashes: the same hash, or the same
refusal text for the same tree. The tests count the refused trees apart and keep a floor on the
trees compared by hash.
"""

from collections.abc import Callable
from typing import Final

from spectrafit.model.ir.hashing import expression_hash
from spectrafit.model.ir.limits import ExpressionLimitError, check_tree
from spectrafit.model.ir.nodes import Node
from spectrafit.model.ir.text import parse

#: The prefix of a refusal in a door outcome.
_REFUSED: Final = "refused: "


def door_outcome[*Args](build: Callable[[*Args], Node], *args: *Args) -> str:
    """Run a door and return the hash of its tree, or its limit refusal.

    Args:
        build (Callable[[*Args], Node]): The door call.
        *args (*Args): Its arguments.

    Returns:
        str: The expression hash, or ``refused: `` and the refusal text.
    """
    try:
        return expression_hash(build(*args))
    except ExpressionLimitError as refused:
        return f"{_REFUSED}{refused}"


def refused(outcome: str) -> bool:
    """Tell whether a door outcome is a limit refusal.

    Args:
        outcome (str): A result of `door_outcome`.

    Returns:
        bool: True for a refusal, False for a hash.
    """
    return outcome.startswith(_REFUSED)


def read_render(text: str) -> Node:
    """Read back text that `render` wrote, without the character limit of user text.

    Args:
        text (str): Rendered text.

    Returns:
        Node: The tree the string door reads.
    """
    return parse(text, rendered=True)


def checked(tree: Node) -> Node:
    """Return a tree that the limits accept, as every door checks it.

    Args:
        tree (Node): The tree.

    Returns:
        Node: The tree, unchanged.
    """
    check_tree(tree)
    return tree
