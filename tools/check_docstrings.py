"""Enforce enhanced Google docstrings on public functions and Pydantic models.

Builds on ruff's Google convention (D rules) and pydoclint rules (DOC), and adds
what neither checks, on the AST and with type parity against the annotations:

    SFD001  public function with parameters has no Args section
    SFD002  entry is not one line of `name (type): summary` / `type: summary`
    SFD003  Args names differ from the signature (missing, extra or out of order)
    SFD004  documented parameter type differs from its annotation
    SFD005  Returns type differs from the return annotation
    SFD006  Raises entry is not `ExceptionName: summary`
    SFD007  BaseModel fields differ from the Attributes section (names or types)

Usage: `python -m tools.check_docstrings PATH...`.
"""

import ast
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

type Code = Literal["SFD001", "SFD002", "SFD003", "SFD004", "SFD005", "SFD006", "SFD007"]
type Function = ast.FunctionDef | ast.AsyncFunctionDef

_SECTION_NAMES = frozenset(
    {
        "Args",
        "Attributes",
        "Example",
        "Examples",
        "Note",
        "Notes",
        "Raises",
        "References",
        "Returns",
        "See Also",
        "Warning",
        "Warnings",
        "Yields",
    }
)
_NAMED_ENTRY = re.compile(r"^(?P<name>\*{0,2}[A-Za-z_]\w*) \((?P<type>.+)\): \S")
_NAME_ONLY = re.compile(r"^(?P<name>\*{0,2}[A-Za-z_]\w*)\b")
_TYPED_ENTRY = re.compile(r"^(?P<type>[^\s:][^:]*): \S")
_EXCEPTION_ENTRY = re.compile(r"^[A-Z]\w*(\.\w+)*: \S")
_ENTRY_INDENT = "    "


class Entry(BaseModel):
    """One item line of a docstring section.

    Attributes:
        text (str): The item line without its indentation.
        offset (int): Line offset of the item from the docstring's first line.
    """

    model_config = ConfigDict(frozen=True)

    text: str
    offset: int


class Section(BaseModel):
    """A Google docstring section such as Args or Returns.

    Attributes:
        name (str): Section header without the colon.
        entries (tuple[Entry, ...]): Item lines in order; continuation lines are dropped.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    entries: tuple[Entry, ...]


class DocstringFinding(BaseModel):
    """One rule violation.

    Attributes:
        path (str): File that holds the docstring.
        line (int): Approximate source line of the offending entry.
        code (Code): Rule code, SFD001 to SFD007.
        message (str): What is wrong and what was expected.
    """

    model_config = ConfigDict(frozen=True)

    path: str
    line: int
    code: Code
    message: str


def parse_sections(docstring: str) -> dict[str, Section]:
    """Split a cleaned docstring into its Google sections.

    Args:
        docstring (str): Docstring as returned by `ast.get_docstring`.

    Returns:
        dict[str, Section]: Sections by header name; text outside sections is ignored.
    """
    sections: dict[str, Section] = {}
    current: str | None = None
    entries: list[Entry] = []
    for offset, line in enumerate(docstring.splitlines()):
        header = line.rstrip()
        if header.endswith(":") and header[:-1] in _SECTION_NAMES:
            if current is not None:
                sections[current] = Section(name=current, entries=tuple(entries))
            current = header[:-1]
            entries = []
        elif current is not None and line.startswith(_ENTRY_INDENT) and line[4:5] != " ":
            entries.append(Entry(text=line[4:].rstrip(), offset=offset))
        elif current is not None and line and not line.startswith(_ENTRY_INDENT):
            sections[current] = Section(name=current, entries=tuple(entries))
            current = None
            entries = []
    if current is not None:
        sections[current] = Section(name=current, entries=tuple(entries))
    return sections


def _parameters(function: Function) -> list[tuple[str, ast.expr | None]]:
    args = function.args
    named = [*args.posonlyargs, *args.args]
    if named and named[0].arg in {"self", "cls"}:
        named = named[1:]
    result = [(arg.arg, arg.annotation) for arg in named]
    if args.vararg is not None:
        result.append((f"*{args.vararg.arg}", args.vararg.annotation))
    result += [(arg.arg, arg.annotation) for arg in args.kwonlyargs]
    if args.kwarg is not None:
        result.append((f"**{args.kwarg.arg}", args.kwarg.annotation))
    return result


class _Reporter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.findings: list[DocstringFinding] = []

    def add(self, line: int, code: Code, message: str) -> None:
        self.findings.append(
            DocstringFinding(path=str(self.path), line=line, code=code, message=message)
        )


def _docstring_line(node: Function | ast.ClassDef) -> int:
    return node.body[0].lineno if node.body else node.lineno


def _check_named_entries(
    section: Section,
    expected: Sequence[tuple[str, ast.expr | None]],
    base_line: int,
    report: _Reporter,
    mismatch: Code,
) -> None:
    names: list[str] = []
    for entry in section.entries:
        line = base_line + entry.offset
        match = _NAMED_ENTRY.match(entry.text)
        if match is None:
            report.add(line, "SFD002", f"expected `name (type): summary`, got `{entry.text}`")
            loose = _NAME_ONLY.match(entry.text)
            names.append(loose.group("name") if loose else entry.text)
            continue
        names.append(match.group("name"))
        annotation = dict(expected).get(match.group("name"))
        if annotation is not None and match.group("type") != ast.unparse(annotation):
            code: Code = "SFD004" if mismatch == "SFD003" else mismatch
            report.add(
                line,
                code,
                f"`{match.group('name')}` documented as `{match.group('type')}`, "
                f"annotated as `{ast.unparse(annotation)}`",
            )
    wanted = [name for name, _ in expected]
    if names != wanted:
        report.add(
            base_line, mismatch, f"{section.name} lists {names}, signature/fields are {wanted}"
        )


def _check_function(function: Function, report: _Reporter) -> None:
    docstring = ast.get_docstring(function)
    if docstring is None:
        return
    base = _docstring_line(function)
    sections = parse_sections(docstring)
    params = _parameters(function)
    public = not function.name.startswith("_")
    if "Args" in sections:
        _check_named_entries(sections["Args"], params, base, report, "SFD003")
    elif public and params:
        report.add(base, "SFD001", f"`{function.name}` has parameters but no Args section")
    returns = sections.get("Returns")
    if returns is not None and function.returns is not None:
        for entry in returns.entries[:1]:
            match = _TYPED_ENTRY.match(entry.text)
            if match is None:
                report.add(base + entry.offset, "SFD002", f"expected `type: summary`: {entry.text}")
            elif match.group("type") != ast.unparse(function.returns):
                report.add(
                    base + entry.offset,
                    "SFD005",
                    f"Returns `{match.group('type')}`, annotated `{ast.unparse(function.returns)}`",
                )
    for entry in sections["Raises"].entries if "Raises" in sections else ():
        if _EXCEPTION_ENTRY.match(entry.text) is None:
            report.add(
                base + entry.offset, "SFD006", f"expected `ExceptionName: summary`: {entry.text}"
            )


def _is_pydantic_model(cls: ast.ClassDef) -> bool:
    return any(ast.unparse(base).split(".")[-1] == "BaseModel" for base in cls.bases)


def _check_model(cls: ast.ClassDef, report: _Reporter) -> None:
    docstring = ast.get_docstring(cls)
    if docstring is None:
        return
    fields = [
        (stmt.target.id, stmt.annotation)
        for stmt in cls.body
        if isinstance(stmt, ast.AnnAssign)
        and isinstance(stmt.target, ast.Name)
        and stmt.target.id != "model_config"
    ]
    if not fields:
        return
    section = parse_sections(docstring).get("Attributes", Section(name="Attributes", entries=()))
    _check_named_entries(section, fields, _docstring_line(cls), report, "SFD007")


def check_file(path: Path) -> tuple[DocstringFinding, ...]:
    """Check every function, method and Pydantic model in one module.

    Args:
        path (Path): Python source file.

    Returns:
        tuple[DocstringFinding, ...]: Findings in source order.
    """
    report = _Reporter(path)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            _check_function(node, report)
        elif isinstance(node, ast.ClassDef) and _is_pydantic_model(node):
            _check_model(node, report)
    return tuple(sorted(report.findings, key=lambda f: f.line))


def check_docstrings(roots: Sequence[Path]) -> tuple[DocstringFinding, ...]:
    """Check every `*.py` file under `roots`.

    Args:
        roots (Sequence[Path]): Files or directories to scan.

    Returns:
        tuple[DocstringFinding, ...]: All findings, grouped by file.
    """
    findings: list[DocstringFinding] = []
    for root in roots:
        for file in [root] if root.is_file() else sorted(root.rglob("*.py")):
            findings.extend(check_file(file))
    return tuple(findings)


def main(argv: Sequence[str]) -> int:
    """Print each finding as `path:line: code message`.

    Args:
        argv (Sequence[str]): Paths to scan.

    Returns:
        int: 1 if there is any finding, else 0.
    """
    findings = check_docstrings([Path(arg) for arg in argv])
    for finding in findings:
        print(f"{finding.path}:{finding.line}: {finding.code} {finding.message}")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
