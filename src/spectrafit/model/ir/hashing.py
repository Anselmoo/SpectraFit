"""The expression hash of sf-ir.

The hash of an expression is ``sha256("<version>|" + merkle_key(root))`` over the canonical
root, hex-encoded. The Merkle key is the node's own identity (`nodes.py`); a constant enters it
as its IEEE-754 bits in 16 hex digits. The IR version is the salt, so a changed version
changes every hash. A stored hash is checked under the version it was stored with and never
re-salted on load (`document.py`).
"""

import hashlib
import re
from typing import Final

from spectrafit.model.ir.canonical import canonical
from spectrafit.model.ir.nodes import Node

#: The IR version of this code, ``sf-ir/MAJOR.MINOR``; also the hash salt.
IR_VERSION: Final = "sf-ir/0.1"

#: The MAJOR and MINOR of `IR_VERSION`.
IR_MAJOR, IR_MINOR = (int(part) for part in IR_VERSION.removeprefix("sf-ir/").split("."))

#: The form of an IR version, anchored.
VERSION_PATTERN: Final = re.compile(r"^sf-ir/(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


def expression_hash(node: Node, *, version: str = IR_VERSION) -> str:
    """Return the salted hash of an expression.

    Args:
        node (Node): The expression; it is made canonical first.
        version (str): The IR version that salts the hash.

    Returns:
        str: ``sha256(version + "|" + merkle_key(canonical root))`` as 64 hex digits.

    Raises:
        ValueError: The version is not of the form ``sf-ir/MAJOR.MINOR``.

    Examples:
        >>> from spectrafit.model.ir.nodes import AxisNode
        >>> expression_hash(AxisNode(name="x"))[:12]
        '939284e109f8'
    """
    if VERSION_PATTERN.fullmatch(version) is None:
        message = f"'{version}' is not an IR version of the form sf-ir/MAJOR.MINOR"
        raise ValueError(message)
    salted = f"{version}|{canonical(node).key}"
    return hashlib.sha256(salted.encode()).hexdigest()
