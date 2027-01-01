"""Find `Any` in every annotation, and `object` in model fields and aliases.

Third layer behind ruff `ANN401` and ty strict. ANN401 flags only a bare `Any` in a
function signature, so `def f(x: dict[str, Any])` passes it; ty does not forbid `Any`
at all. This scan reads what an annotation says at any depth.

Scope A, model fields: every annotated assignment directly in the body of a model
class. A class is a model if a base is `BaseModel` or `RootModel` (a name, the last
part of a dotted name, or a subscript such as `RootModel[int]`), or is itself a model
class found in any scanned file. Classes are matched by their simple name over all
files given, to a fixpoint; two unrelated classes with the same name make this an
over-approximation, which only ever flags more.

Scope B, type aliases at any depth of a module: `type X = ...` (including bounds and
defaults of its type parameters), `X: TypeAlias = ...` and `X = TypeAliasType("X",
value)` (second positional argument or `value=`), with `TypeAlias` and `TypeAliasType`
from `typing` or `typing_extensions`. At module level a plain `X = value` is an implicit
alias when `value` is a subscript, a `|` union, a string, or a bare `Any` or `object`; a
call such as `object()` or `TypeVar(...)` and a non-string literal are not.

A finding is `Any` (from `typing` or `typing_extensions`, reached through `from ...
import Any [as A]`, `import typing [as t]` and `t.Any`) or the builtin `object`, at any
depth of the annotation or alias value. Strings are read as forward references and
parsed, except inside `Literal[...]` and in the metadata of `Annotated[...]`: Pydantic
resolves `dict[str, "Any"]` and a field typed by `S = "dict[str, Any]"` to a real
`Any`, so quoting hides nothing. An unparsable string is itself a finding in a field or
explicit alias; in an implicit alias it is skipped, because there a string may be prose
or a lookup key (`MAPPING["log level"]`). `MAPPING["Any"]` with `Any` imported is
flagged: rename the key.

Scope C, every other annotation: function parameters of every kind, return types, and
annotated variables at any level (locals, module variables, attributes of non-model
classes). Here only `Any` and unparsable strings are findings; `object` is the correct
type for `__eq__(self, other: object)` or `**kwargs: object` and stays legal.

Named aliases such as `JsonValue` are not expanded; an alias is checked where it is
defined.

Usage: `python -m tools.check_no_any PATH...`.
"""

import ast
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

_TYPING_MODULES = frozenset({"typing", "typing_extensions"})
_ROOT_MODELS = frozenset({"BaseModel", "RootModel"})
_UNREADABLE = "unreadable annotation"

# How a string constant is read: `strict` parses it and reports an unparsable one,
# `lenient` parses it and skips an unparsable one, `skip` leaves it alone.
type _Strings = Literal["strict", "lenient", "skip"]


class AnyUse(BaseModel):
    """One model field or type alias that contains `Any` or `object`.

    Attributes:
        path (str): File that holds the field or alias.
        line (int): Source line of the annotated assignment or alias statement.
        detail (str): What was found, e.g. `Any in field 'x' of model 'M'`.
    """

    model_config = ConfigDict(frozen=True)

    path: str
    line: int
    detail: str


class _Imports(BaseModel):
    """Local names that stand for the typing members of one module.

    Attributes:
        any_names (frozenset[str]): Names bound to `Any`.
        alias_names (frozenset[str]): Names bound to `TypeAlias`.
        alias_type_names (frozenset[str]): Names bound to `TypeAliasType`.
        modules (frozenset[str]): Names bound to `typing` or `typing_extensions`.
    """

    model_config = ConfigDict(frozen=True)

    any_names: frozenset[str]
    alias_names: frozenset[str]
    alias_type_names: frozenset[str]
    modules: frozenset[str]


def _statements(tree: ast.Module) -> list[ast.stmt]:
    """Return every statement of a module at any depth, in `ast.walk` order.

    The one full walk per module: imports, class definitions and annotated statements are
    all statements, so the later passes filter this list instead of walking the tree again.

    Args:
        tree (ast.Module): Parsed module.

    Returns:
        list[ast.stmt]: The statements, breadth first.
    """
    return [node for node in ast.walk(tree) if isinstance(node, ast.stmt)]


def _imports_of(statements: Sequence[ast.stmt]) -> _Imports:
    """Collect the typing imports of a module, in any scope.

    Args:
        statements (Sequence[ast.stmt]): Every statement of the module, from `_statements`.

    Returns:
        _Imports: Local names for `Any`, `TypeAlias`, `TypeAliasType` and the modules.
    """
    members: dict[str, set[str]] = {"Any": set(), "TypeAlias": set(), "TypeAliasType": set()}
    modules: set[str] = set()
    for node in statements:
        if isinstance(node, ast.Import):
            modules.update(a.asname or a.name for a in node.names if a.name in _TYPING_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module in _TYPING_MODULES:
            for alias in node.names:
                members.get(alias.name, set()).add(alias.asname or alias.name)
    return _Imports(
        any_names=frozenset(members["Any"]),
        alias_names=frozenset(members["TypeAlias"]),
        alias_type_names=frozenset(members["TypeAliasType"]),
        modules=frozenset(modules),
    )


def _is_member(
    expr: ast.expr, local_names: frozenset[str], member: str, modules: frozenset[str]
) -> bool:
    """Tell whether `expr` names a typing member, as `Name` or as `module.Name`.

    Args:
        expr (ast.expr): Expression to test.
        local_names (frozenset[str]): Local names bound to the member by `from ... import`.
        member (str): Member name in `typing`, e.g. `Any`.
        modules (frozenset[str]): Local names bound to `typing` or `typing_extensions`.

    Returns:
        bool: True if `expr` is the member.
    """
    if isinstance(expr, ast.Name):
        return expr.id in local_names
    return (
        isinstance(expr, ast.Attribute)
        and expr.attr == member
        and isinstance(expr.value, ast.Name)
        and expr.value.id in modules
    )


def _last_name(expr: ast.expr) -> str:
    """Return the final identifier of a name or dotted name, else an empty string.

    Args:
        expr (ast.expr): Expression such as `Annotated` or `typing.Annotated`.

    Returns:
        str: The identifier, or `""` for any other expression.
    """
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return ""


def _base_name(expr: ast.expr) -> str:
    """Return the simple class name of a base expression, else an empty string.

    Args:
        expr (ast.expr): One entry of a class's bases.

    Returns:
        str: `M` for `M`, `pkg.M` and `M[int]`; `""` for anything else.
    """
    if isinstance(expr, ast.Subscript):
        return _base_name(expr.value)
    return _last_name(expr)


def _scan_string(node: ast.Constant, names: _Imports, strings: _Strings, found: list[str]) -> None:
    """Parse a string annotation and scan the result.

    Args:
        node (ast.Constant): Constant node whose value is a string.
        names (_Imports): Typing names of the module.
        strings (_Strings): `strict` reports an unparsable string, `lenient` skips it.
        found (list[str]): Kinds found so far; extended in place.
    """
    try:
        parsed = ast.parse(str(node.value).strip(), mode="eval")
    except (SyntaxError, ValueError):
        if strings == "strict":
            found.append(_UNREADABLE)
        return
    _scan(parsed.body, names, strings=strings, found=found)


def _scan_subscript(
    node: ast.Subscript, names: _Imports, *, strings: _Strings, found: list[str]
) -> None:
    """Scan `X[...]`: skip `Literal` arguments, treat `Annotated` metadata as plain code.

    Args:
        node (ast.Subscript): Subscript node.
        names (_Imports): Typing names of the module.
        strings (_Strings): How strings are read here.
        found (list[str]): Kinds found so far; extended in place.
    """
    head = _last_name(node.value)
    if head == "Literal":
        return
    _scan(node.value, names, strings=strings, found=found)
    if head == "Annotated" and isinstance(node.slice, ast.Tuple):
        for index, item in enumerate(node.slice.elts):
            _scan(item, names, strings=strings if index == 0 else "skip", found=found)
    else:
        _scan(node.slice, names, strings=strings, found=found)


def _scan(node: ast.AST, names: _Imports, *, strings: _Strings, found: list[str]) -> None:
    """Append `Any`, `object` or the unreadable marker for every hit below `node`.

    Args:
        node (ast.AST): Annotation, alias value or part of one.
        names (_Imports): Typing names of the module.
        strings (_Strings): How a string constant (a forward reference) is read.
        found (list[str]): Kinds found so far; extended in place.
    """
    if isinstance(node, ast.Name) and node.id == "object":
        found.append("object")
    elif isinstance(node, ast.expr) and _is_member(node, names.any_names, "Any", names.modules):
        found.append("Any")
    elif isinstance(node, ast.Constant) and isinstance(node.value, str) and strings != "skip":
        _scan_string(node, names, strings, found)
    elif isinstance(node, ast.Subscript):
        _scan_subscript(node, names, strings=strings, found=found)
    else:
        for child in ast.iter_child_nodes(node):
            _scan(child, names, strings=strings, found=found)


def _kinds(parts: Sequence[ast.AST], names: _Imports, *, strings: _Strings = "strict") -> list[str]:
    """Return the distinct kinds found in the given annotation parts, in order.

    Args:
        parts (Sequence[ast.AST]): Annotation or alias nodes to scan.
        names (_Imports): Typing names of the module.
        strings (_Strings): How string constants (forward references) are read.

    Returns:
        list[str]: `Any`, `object` and the unreadable marker, each at most once.
    """
    found: list[str] = []
    for part in parts:
        _scan(part, names, strings=strings, found=found)
    return list(dict.fromkeys(found))


def _alias_of(stmt: ast.stmt, names: _Imports) -> tuple[str, list[ast.AST], str] | None:
    """Return name, scanned parts and detail suffix if `stmt` defines a type alias.

    Args:
        stmt (ast.stmt): Statement to test.
        names (_Imports): Typing names of the module.

    Returns:
        tuple[str, list[ast.AST], str] | None: Alias name, the nodes that make up its
            value, and `" (TypeAliasType)"` or `""`; None if `stmt` is no alias.
    """
    if isinstance(stmt, ast.TypeAlias):
        return ast.unparse(stmt.name), [*stmt.type_params, stmt.value], ""
    if isinstance(stmt, ast.AnnAssign) and _is_member(
        stmt.annotation, names.alias_names, "TypeAlias", names.modules
    ):
        return ast.unparse(stmt.target), [] if stmt.value is None else [stmt.value], ""
    if (
        isinstance(stmt, ast.Assign)
        and isinstance(stmt.value, ast.Call)
        and _is_member(stmt.value.func, names.alias_type_names, "TypeAliasType", names.modules)
    ):
        call = stmt.value
        value: list[ast.AST] = [
            *call.args[1:2],
            *(kw.value for kw in call.keywords if kw.arg == "value"),
        ]
        return ast.unparse(stmt.targets[0]), value, " (TypeAliasType)"
    return None


def _implicit_alias(stmt: ast.stmt, names: _Imports) -> tuple[str, ast.expr] | None:
    """Return name and value if a module-level `stmt` is an implicit type alias.

    `X = value` with one name target is an alias when `value` is a subscript, a `|`
    union, a string (a field typed `X` resolves it as a forward reference), or a bare
    name that is `Any` or `object`. Calls (`object()`, `TypeVar(...)`), non-string
    literals and lists are not type expressions.

    Args:
        stmt (ast.stmt): Statement from the module body.
        names (_Imports): Typing names of the module.

    Returns:
        tuple[str, ast.expr] | None: Alias name and value; None if `stmt` is no alias.
    """
    if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
        return None
    target = stmt.targets[0]
    if not isinstance(target, ast.Name):
        return None
    value = stmt.value
    is_type_expression = (
        isinstance(value, ast.Subscript)
        or (isinstance(value, ast.BinOp) and isinstance(value.op, ast.BitOr))
        or (isinstance(value, ast.Constant) and isinstance(value.value, str))
        or (isinstance(value, ast.Name) and value.id == "object")
        or _is_member(value, names.any_names, "Any", names.modules)
    )
    return (target.id, value) if is_type_expression else None


def _model_names(modules: Sequence[Sequence[ast.stmt]]) -> frozenset[str]:
    """Find every model class name by fixpoint over all scanned modules.

    Args:
        modules (Sequence[Sequence[ast.stmt]]): The statements of each module, from
            `_statements`.

    Returns:
        frozenset[str]: `BaseModel`, `RootModel` and each class that derives from a model.
    """
    classes = [
        (node.name, {_base_name(base) for base in node.bases})
        for statements in modules
        for node in statements
        if isinstance(node, ast.ClassDef)
    ]
    models = set(_ROOT_MODELS)
    while True:
        found = {name for name, bases in classes if bases & models}
        if found <= models:
            return frozenset(models)
        models |= found


def _any_kinds(parts: Sequence[ast.AST], names: _Imports) -> list[str]:
    """Return the kinds found outside fields and aliases, where `object` is legal.

    Args:
        parts (Sequence[ast.AST]): Annotation nodes to scan.
        names (_Imports): Typing names of the module.

    Returns:
        list[str]: `Any` and the unreadable marker, each at most once.
    """
    return [kind for kind in _kinds(parts, names) if kind != "object"]


def _signature_uses(
    path: Path, func: ast.FunctionDef | ast.AsyncFunctionDef, names: _Imports
) -> list[AnyUse]:
    """Find `Any` in the parameter and return annotations of one function.

    Args:
        path (Path): File the function was parsed from.
        func (ast.FunctionDef | ast.AsyncFunctionDef): Function or method.
        names (_Imports): Typing names of the module.

    Returns:
        list[AnyUse]: One finding per kind per annotated parameter or return type.
    """
    arguments = func.args
    params = [
        *arguments.posonlyargs,
        *arguments.args,
        *([] if arguments.vararg is None else [arguments.vararg]),
        *arguments.kwonlyargs,
        *([] if arguments.kwarg is None else [arguments.kwarg]),
    ]
    uses = [
        AnyUse(
            path=str(path),
            line=param.lineno,
            detail=f"{kind} in parameter '{param.arg}' of function '{func.name}'",
        )
        for param in params
        if param.annotation is not None
        for kind in _any_kinds([param.annotation], names)
    ]
    if func.returns is not None:
        uses.extend(
            AnyUse(
                path=str(path),
                line=func.returns.lineno,
                detail=f"{kind} in return type of function '{func.name}'",
            )
            for kind in _any_kinds([func.returns], names)
        )
    return uses


def _scan_module(
    path: Path, tree: ast.Module, statements: Sequence[ast.stmt], models: frozenset[str]
) -> list[AnyUse]:
    """Find the annotations of one module that contain `Any`, or `object` where banned.

    Args:
        path (Path): File the module was parsed from.
        tree (ast.Module): Parsed module.
        statements (Sequence[ast.stmt]): Every statement of the module, from `_statements`.
        models (frozenset[str]): Model class names over all scanned files.

    Returns:
        list[AnyUse]: Findings of this module, ordered by line.
    """
    names = _imports_of(statements)
    uses: list[AnyUse] = []
    checked: set[ast.stmt] = set()
    for stmt in statements:
        alias = _alias_of(stmt, names)
        if alias is not None:
            checked.add(stmt)
            name, parts, suffix = alias
            uses.extend(
                AnyUse(
                    path=str(path),
                    line=stmt.lineno,
                    detail=f"{kind} in type alias '{name}'{suffix}",
                )
                for kind in _kinds(parts, names)
            )
        elif isinstance(stmt, ast.ClassDef) and stmt.name in models:
            for member in stmt.body:
                if isinstance(member, ast.AnnAssign) and _alias_of(member, names) is None:
                    checked.add(member)
                    field = ast.unparse(member.target)
                    uses.extend(
                        AnyUse(
                            path=str(path),
                            line=member.lineno,
                            detail=f"{kind} in field '{field}' of model '{stmt.name}'",
                        )
                        for kind in _kinds([member.annotation], names)
                    )
        elif isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            uses.extend(_signature_uses(path, stmt, names))
    uses.extend(
        AnyUse(
            path=str(path),
            line=stmt.lineno,
            detail=f"{kind} in variable '{ast.unparse(stmt.target)}'",
        )
        for stmt in statements
        if isinstance(stmt, ast.AnnAssign) and stmt not in checked
        for kind in _any_kinds([stmt.annotation], names)
    )
    uses.extend(_implicit_uses(path, tree, names))
    return sorted(uses, key=lambda use: use.line)


def _implicit_uses(path: Path, tree: ast.Module, names: _Imports) -> list[AnyUse]:
    """Find `Any` and `object` in the implicit type aliases of one module.

    Args:
        path (Path): File the module was parsed from.
        tree (ast.Module): Parsed module.
        names (_Imports): Typing names of the module.

    Returns:
        list[AnyUse]: One finding per kind per implicit alias.
    """
    uses: list[AnyUse] = []
    for stmt in tree.body:
        implicit = _implicit_alias(stmt, names)
        if implicit is not None:
            name, value = implicit
            uses.extend(
                AnyUse(
                    path=str(path),
                    line=stmt.lineno,
                    detail=f"{kind} in implicit type alias '{name}'",
                )
                for kind in _kinds([value], names, strings="lenient")
            )
    return uses


def find_any_uses(roots: Sequence[Path]) -> tuple[AnyUse, ...]:
    """Scan every `*.py` file under `roots`.

    Args:
        roots (Sequence[Path]): Files or directories to scan.

    Returns:
        tuple[AnyUse, ...]: Every finding, in file and line order.
    """
    files = [
        file
        for root in roots
        for file in ([root] if root.is_file() else sorted(root.rglob("*.py")))
    ]
    trees = [ast.parse(file.read_text(encoding="utf-8"), filename=str(file)) for file in files]
    statements = [_statements(tree) for tree in trees]
    models = _model_names(statements)
    uses: list[AnyUse] = []
    for file, tree, module_statements in zip(files, trees, statements, strict=True):
        uses.extend(_scan_module(file, tree, module_statements, models))
    return tuple(uses)


def main(argv: Sequence[str]) -> int:
    """Print each finding as `path:line: detail`.

    Args:
        argv (Sequence[str]): Paths to scan.

    Returns:
        int: 1 if there is any finding, else 0.
    """
    uses = find_any_uses([Path(arg) for arg in argv])
    for use in uses:
        print(f"{use.path}:{use.line}: {use.detail}")
    return 1 if uses else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
