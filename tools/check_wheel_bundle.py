"""Compare the JS bundle inside a built wheel with a freshly built one.

The wheel carries the bundle as base64 lines in ``spectrafit/show/_widget_esm.py``, a file that is
committed. A wheel built from a stale file would pass every check that compares it with its own
tree, so this check takes the second bundle from outside: ``node plotlib/build.mjs`` on the locked
packages writes the module again, and its bundle must have the same sha256 as the one in the wheel.

Both modules are parsed, never run. The sha256 is taken of the decoded text, and the digest a
module states for itself must be right too, since the widget is checked against it.

Usage: ``python -m tools.check_wheel_bundle WHEEL MODULE``. Exit codes: 0 same bundle, 1 another
bundle or a wrong stated digest, 2 usage error or a file without a readable bundle.
"""

import ast
import base64
import binascii
import hashlib
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict

MEMBER: Final = "spectrafit/show/_widget_esm.py"
"""Path of the bundle's module inside the wheel."""


class Bundle(BaseModel):
    """The bundle one module carries.

    Attributes:
        stated (str): The sha256 the module states.
        actual (str): The sha256 of the decoded bundle.
    """

    model_config = ConfigDict(frozen=True)

    stated: str
    actual: str


def read_bundle(source: str) -> Bundle:
    """Read the bundle out of the text of a generated module, without running it.

    Args:
        source (str): The text of ``_widget_esm.py``.

    Returns:
        Bundle: Its stated and its actual digest.

    Raises:
        ValueError: If the text is no such module.
    """
    values = {
        node.target.id: node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value
    }
    try:
        stated = ast.literal_eval(values["ESM_SHA256"])
        lines = ast.literal_eval(values["ESM_BASE64"])
        code = base64.b64decode("".join(lines), validate=True)
    except (KeyError, TypeError, binascii.Error) as error:
        msg = "the module holds no readable bundle"
        raise ValueError(msg) from error
    if not code:
        msg = "the module holds an empty bundle"
        raise ValueError(msg)
    return Bundle(stated=str(stated), actual=hashlib.sha256(code).hexdigest())


def problems(wheel: Path, module: Path) -> tuple[str, ...]:
    """Compare the bundle in a wheel with that of a freshly generated module.

    Args:
        wheel (Path): The built wheel.
        module (Path): The module ``node plotlib/build.mjs`` has just written.

    Returns:
        tuple[str, ...]: One line per finding; empty when both hold the same bundle.

    Note:
        A wheel without the module raises KeyError, an unreadable module ValueError.
    """
    with zipfile.ZipFile(wheel) as archive:
        shipped = read_bundle(archive.read(MEMBER).decode("utf-8"))
    fresh = read_bundle(module.read_text(encoding="utf-8"))
    found = [
        f"{name} states sha256 {bundle.stated}, but its bundle has {bundle.actual}"
        for name, bundle in ((wheel.name, shipped), (module.name, fresh))
        if bundle.stated != bundle.actual
    ]
    if shipped.actual != fresh.actual:
        found.append(f"{wheel.name} holds bundle {shipped.actual}, a fresh build {fresh.actual}")
    return tuple(found)


def main(argv: Sequence[str]) -> int:
    """Print every finding, or the digest both bundles share.

    Args:
        argv (Sequence[str]): The wheel and the fresh module.

    Returns:
        int: 0 for the same bundle, 1 on a finding, 2 when one cannot be read.
    """
    if len(argv) != 2 or any(arg.startswith("-") for arg in argv):  # noqa: PLR2004  # two files
        print("usage: python -m tools.check_wheel_bundle WHEEL MODULE", file=sys.stderr)
        return 2
    wheel, module = map(Path, argv)
    try:
        found = problems(wheel, module)
        digest = read_bundle(module.read_text(encoding="utf-8")).actual
    except (OSError, KeyError, ValueError, SyntaxError, zipfile.BadZipFile) as error:
        print(error, file=sys.stderr)
        return 2
    for line in found:
        print(line)
    if not found:
        print(f"the wheel holds the fresh bundle, sha256 {digest}")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
