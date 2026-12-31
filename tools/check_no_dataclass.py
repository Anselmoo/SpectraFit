"""Find any use of dataclasses, stdlib or Pydantic, in Python sources.

Second layer behind ruff `banned-api`: ruff sees imports, this scan
also sees aliased and attribute use. Usage: `python -m tools.check_no_dataclass PATH...`.

Every finding names the module `dataclasses` by an identifier, so an ASCII file whose text
lacks that word holds none and is not parsed. A file with any non-ASCII character is always
parsed: Python normalises identifiers to NFKC, so a fullwidth spelling names the same module
without containing the ASCII word. A file that is parsed and does not parse raises
`SyntaxError`; an unparsable ASCII file without the word is not parsed and passes here (ruff and
`check_no_any` over the same roots still fail on it).
"""

import ast
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

_DATACLASS_MODULES = frozenset({"dataclasses", "pydantic.dataclasses"})


class DataclassUse(BaseModel):
    """One place where a dataclass is imported or used.

    Attributes:
        path (str): File that holds the use.
        line (int): Source line of the import or attribute access.
        detail (str): What was found, e.g. `import dataclasses`.
    """

    model_config = ConfigDict(frozen=True)

    path: str
    line: int
    detail: str


def _violation(node: ast.AST) -> str | None:
    """Return a short description if `node` imports or uses a dataclass, else None.

    Called for every node of every scanned module. Must flag (see
    tests/test_no_dataclass.py::FORBIDDEN): `import dataclasses [as x]`,
    `from dataclasses import ...`, `from pydantic.dataclasses import ...`,
    `from pydantic import dataclasses`, and `pydantic.dataclasses.<name>`.
    Must not flag a field or variable that merely contains the word.
    """
    if isinstance(node, ast.Import):
        hits = [alias.name for alias in node.names if alias.name in _DATACLASS_MODULES]
        return f"import {', '.join(hits)}" if hits else None
    if isinstance(node, ast.ImportFrom):
        if node.module in _DATACLASS_MODULES:
            return f"from {node.module} import ..."
        if node.module == "pydantic" and any(a.name == "dataclasses" for a in node.names):
            return "from pydantic import dataclasses"
        return None
    if (
        isinstance(node, ast.Attribute)
        and node.attr == "dataclasses"
        and isinstance(node.value, ast.Name)
        and node.value.id == "pydantic"
    ):
        return "pydantic.dataclasses attribute access"
    return None


def _may_use_dataclasses(source: str) -> bool:
    """Tell whether a source must be parsed: it is not ASCII or names `dataclasses`.

    Args:
        source (str): Text of one Python file.

    Returns:
        bool: False only for ASCII text without the substring `dataclasses`.
    """
    return "dataclasses" in source or not source.isascii()


def find_dataclass_uses(roots: Sequence[Path]) -> tuple[DataclassUse, ...]:
    """Scan every `*.py` file under `roots`.

    A file that is parsed and does not parse propagates the parser's `SyntaxError`; the
    module docstring names the files that are not parsed.

    Args:
        roots (Sequence[Path]): Files or directories to scan.

    Returns:
        tuple[DataclassUse, ...]: Every use found, in file and walk order.
    """
    uses: list[DataclassUse] = []
    for root in roots:
        files = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for file in files:
            source = file.read_text(encoding="utf-8")
            if not _may_use_dataclasses(source):
                continue
            tree = ast.parse(source, filename=str(file))
            for node in ast.walk(tree):
                if not isinstance(node, ast.stmt | ast.expr):
                    continue
                detail = _violation(node)
                if detail is not None:
                    uses.append(DataclassUse(path=str(file), line=node.lineno, detail=detail))
    return tuple(uses)


def main(argv: Sequence[str]) -> int:
    """Print each finding as `path:line: detail`.

    Args:
        argv (Sequence[str]): Paths to scan.

    Returns:
        int: 1 if there is any finding, else 0.
    """
    uses = find_dataclass_uses([Path(arg) for arg in argv])
    for use in uses:
        print(f"{use.path}:{use.line}: {use.detail}")
    return 1 if uses else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
