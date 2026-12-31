"""Only `qualified` builds a qualified parameter name under `src/spectrafit`.

The detector walks the syntax tree, not the text, and flags exactly the shapes below. It is a
guard against the common ways to write ``"<id>.<name>"`` by hand, not a proof that no other
construction exists; a shape not listed here is not seen.

A "dot name" is a name bound to the constant ``"."`` by a plain or annotated assignment in the
module or in an enclosing function or class body. A "dotted template" is a name bound the same
way to a ``.format`` template with a dot between or next to fields (``"{}.{}"``), or to a
``%`` template with a dot between or next to ``%s`` fields. Parameters and other bindings are
not followed.

- f-string: a formatted value continued by a constant that starts with a dot and a name
  (``f"{c.id}.center"``); a constant that ends with a name and a dot followed by a formatted
  value (``f"pre1.{n}"``); a bare dot between two formatted values; a dot name as a formatted
  value next to any other part (``f"{c.id}{SEP}{n}"``). The format spec of a formatted value
  (``f"{x:.3f}"``) is not an f-string of its own;
- concatenation with ``+``: one operand ends with a name and a dot, or the next starts with a
  dot and a name, or either is ``"."`` or a dot name (``c.id + ".center"``,
  ``c.id + f".{n}"``, ``a + "." + b``, ``a + SEP + b``);
- augmented assignment: ``name += ".center"``, ``name += f".{n}"`` and ``name += SEP``, where
  the added operand starts with a dot and a name or is a dot name;
- ``.format`` on a constant or a dotted template name with a dot between or next to fields;
- ``%`` on a constant or a dotted template name with a dot between or next to ``%s`` fields;
- join: ``".".join(...)``, ``SEP.join(...)`` and ``str.join(".", ...)`` or ``str.join(SEP, ...)``
  with a dot or a dot name as separator, or with ``"."`` or a dot name among the parts of a
  tuple or list literal (``"".join((a, ".", b))``).

Not detected: a dot reached through ``textwrap``, ``functools``, a lookup table or a function
return; a dot name bound by a loop, an import or a walrus; a dot at the end of a ``%`` or
``.format`` result that ``+`` continues (``"%s." % a + b``); a template or part held in an
attribute.

The one builder is `qualified` in `model/components.py`. Every other hit of those shapes is
listed with the reason, keyed on the file, the function and the code of the joined expression:
a new join in a listed function is still a hit. The list only shrinks: an entry that no longer
matches fails.
"""

import ast
import re
from itertools import pairwise
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict

import spectrafit

SRC: Final = Path(spectrafit.__file__).parent

type Key = tuple[str, str, str]
"""File relative to the package, innermost enclosing function (``""`` at module level), and the
`ast.unparse` text of the expression."""

BUILDER: Final[Key] = ("model/components.py", "qualified", "f'{component.id}.{name}'")
"""The one builder."""

ALLOWED: Final[dict[Key, str]] = {
    BUILDER: "the one builder of a qualified name",
    ("errors.py", "location", "'.'.join(parts)"): (
        "joins the keys of a pydantic error location, not parameter names"
    ),
    ("project/sameness.py", "_metadata_diffs", "f'metadata.{key}'"): (
        "names the aspect and the metadata key of a difference, not a component parameter"
    ),
    ("project/sameness.py", "_metadata_diffs", "f'conditions.{name}'"): (
        "names the aspect and the condition of a difference, not a component parameter"
    ),
    ("fitting/types.py", "name", "f'{self.component}.{self.quantity}'"): (
        "labels a derived quantity (height, area, fwhm) of a component, not a model parameter"
    ),
    ("fitting/_core.py", "solve_image", "f'peak{n}.{name}'"): (
        "spells core's own name of a value of a 2-D peak; an image fit has no component for"
        " `qualified`, and no such name leaves the function"
    ),
    ("project/snapshots.py", "places_in", "f'{field}.{name}'"): (
        "names a field below a JSON document in a warning, not a component parameter"
    ),
    ("project/recipe_views.py", "_step_table", "f'[steps.{name}]'"): (
        "writes a TOML table header for a recipe step, not a component parameter"
    ),
    ("project/recipe_views.py", "_python", "f'{imports.use(type(value))}.{value.name}'"): (
        "emits an enum member reference in generated Python source"
    ),
    ("project/recipe_views.py", "_python_input", "f'{names[node.step]}.content_id'"): (
        "emits an attribute access on a step result in generated Python source"
    ),
    (
        "project/recipe_views.py",
        "_python_call",
        "f\"{name} = sf.{step.kind}({', '.join([*arguments, 'project=project'])})\"",
    ): "emits a facade call in generated Python source",
    ("project/store.py", "temporary_beside", "f'.{path.stem}.{secrets.token_hex(8)}.tmp'"): (
        "builds a hidden temporary file name from a stem and a token"
    ),
    ("report/renderers.py", "figure_file", "f'figure-{number}.{suffix}'"): (
        "joins a figure file stem and its extension, for the file and for the links to it"
    ),
    ("fitting/fit_step.py", "_profiler", "f\"spectrafit.{UNIT_PACKAGE['assess']}\""): (
        "names the package a unit is imported from, not a component parameter"
    ),
    ("project/store.py", "_path", "f'{digest}.json'"): (
        "joins a content digest and the file extension"
    ),
    (
        "project/platform.py",
        "cpu_family",
        "'.'.join((name.lower() for name in self.simd.found))",
    ): "joins the names of instruction sets, not a component parameter",
    (
        "project/platform.py",
        "_core_build",
        "'.'.join([distribution.version.replace('+', '.'), *commits[:1]])",
    ): "joins a package version and a commit",
    ("reading/read_step.py", "_refuse_unused", "f'table.{name}'"): (
        "names a field of the read options in a message"
    ),
    ("modules/registry.py", "_shipped", "f'{package}.{found.name}'"): (
        "joins a package and a file name to a Python module name, not a component parameter"
    ),
    ("project/saved_actions.py", "_path", "f'v{version}.json'"): (
        "joins the version of a saved action and the file extension"
    ),
    ("project/settings.py", "key", "f'{self.unit}.{self.name}'"): (
        "joins the unit and the name of a setting, not a component parameter"
    ),
    ("project/settings.py", "_table_values", "f'{table}.{name}'"): (
        "joins the table and the name of a setting in a settings file"
    ),
    ("project/promote_display.py", "promote_display", "f'{stem}.py'"): (
        "joins the stem a proposal is promoted to and the script extension"
    ),
    ("report/verify.py", "_file_names", "f'{stem}.py'"): (
        "joins a verification file stem and the script extension"
    ),
    ("report/verify.py", "_file_names", "f'{stem}.ipynb'"): (
        "joins a verification file stem and the notebook extension"
    ),
    ("schema/document.py", "_check_model", "f'{where} -> {model.__name__}.{name}'"): (
        "names a model field for a schema error: Model.field"
    ),
    ("steps/__init__.py", "registered_steps", "f'spectrafit.{UNIT_PACKAGE[unit]}'"): (
        "builds the dotted module path of a unit package"
    ),
}
"""Key -> why the dot there is the builder or does not join a component id and a parameter name."""


class Offence(BaseModel):
    """One dotted join in a source text.

    Attributes:
        file (str): Path relative to the package, with ``/``.
        function (str): Name of the innermost enclosing function, ``""`` at module level.
        line (int): Line number.
        shape (str): ``f-string``, ``concatenation``, ``augmented``, ``format``, ``percent`` or
            ``join``.
        code (str): `ast.unparse` of the expression.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    file: str
    function: str
    line: int
    shape: str
    code: str

    @property
    def key(self) -> Key:
        """Give the allowlist key of this offence.

        Returns:
            Key: File, function and code.
        """
        return (self.file, self.function, self.code)


_DOT_THEN_NAME: Final = re.compile(r"^\.[A-Za-z_]")
_NAME_THEN_DOT: Final = re.compile(r"(?<![\w.])[A-Za-z_]\w*\.$")
_FORMAT_JOIN: Final = re.compile(r"\}\.[A-Za-z_{]|(?<![\w.])[A-Za-z_]\w*\.\{")
_PERCENT_JOIN: Final = re.compile(r"%(?:\(\w+\))?s\.(?=[%A-Za-z_])|\.%(?:\(\w+\))?s")


class Bound(BaseModel):
    """The names in scope that are bound to a dot or to a dotted template.

    Attributes:
        dots (frozenset[str]): Names bound to ``"."``.
        formats (frozenset[str]): Names bound to a ``.format`` template with a dotted join.
        percents (frozenset[str]): Names bound to a ``%`` template with a dotted join.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dots: frozenset[str] = frozenset()
    formats: frozenset[str] = frozenset()
    percents: frozenset[str] = frozenset()

    def within(self, inner: "Bound") -> "Bound":
        """Add the names bound in a nested scope.

        Args:
            inner (Bound): The names bound in the nested scope.

        Returns:
            Bound: Both sets of names; a nested binding never removes an outer one.
        """
        return Bound(
            dots=self.dots | inner.dots,
            formats=self.formats | inner.formats,
            percents=self.percents | inner.percents,
        )


def _text(node: ast.expr | None) -> str | None:
    """Give the value of a string constant.

    Args:
        node (ast.expr | None): An expression.

    Returns:
        str | None: The text, None if the node is not a string constant.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _is_dot(node: ast.expr, bound: Bound) -> bool:
    """Tell whether an expression is ``"."``, a dot name, or a formatted value of either.

    Args:
        node (ast.expr): An expression, or a part of an f-string.
        bound (Bound): The names in scope bound to a dot.

    Returns:
        bool: True for the constant, a name in ``bound.dots`` or ``{...}`` around either.
    """
    inner = node.value if isinstance(node, ast.FormattedValue) else node
    return _text(inner) == "." or (isinstance(inner, ast.Name) and inner.id in bound.dots)


def _starts_with_dot(node: ast.expr, bound: Bound) -> bool:
    """Tell whether an operand opens with a dot that continues the text before it.

    Args:
        node (ast.expr): An operand of a concatenation or an augmented assignment.
        bound (Bound): The names in scope bound to a dot.

    Returns:
        bool: True for ``"."``, ``".name"``, a dot name and an f-string that starts with one.
    """
    first = node.values[0] if isinstance(node, ast.JoinedStr) and node.values else node
    text = _text(first)
    return _is_dot(first, bound) or (text is not None and _DOT_THEN_NAME.match(text) is not None)


def _ends_with_dot(node: ast.expr, bound: Bound) -> bool:
    """Tell whether an operand closes with a dot that continues into the text after it.

    Args:
        node (ast.expr): An operand of a concatenation.
        bound (Bound): The names in scope bound to a dot.

    Returns:
        bool: True for ``"."``, ``"name."``, a dot name and an f-string that ends with one.
    """
    last = node.values[-1] if isinstance(node, ast.JoinedStr) and node.values else node
    text = _text(last)
    return _is_dot(last, bound) or (text is not None and _NAME_THEN_DOT.search(text) is not None)


def _fstring_joins(node: ast.JoinedStr, bound: Bound) -> bool:
    """Tell whether an f-string joins a formatted value and a name with a dot.

    Args:
        node (ast.JoinedStr): An f-string that is not a format spec.
        bound (Bound): The names in scope bound to a dot.

    Returns:
        bool: True if a constant part continues or precedes a formatted value with a dot, or
            a dot name is a formatted value next to another part.
    """
    parts = node.values
    for index, part in enumerate(parts):
        if isinstance(part, ast.FormattedValue):
            if len(parts) > 1 and _is_dot(part, bound):
                return True
            continue
        text = _text(part)
        if text is None:
            continue
        after_value = index > 0 and isinstance(parts[index - 1], ast.FormattedValue)
        before_value = index + 1 < len(parts) and isinstance(parts[index + 1], ast.FormattedValue)
        if after_value and (
            _DOT_THEN_NAME.match(text) is not None or (before_value and text == ".")
        ):
            return True
        if before_value and _NAME_THEN_DOT.search(text) is not None:
            return True
    return False


def _operands(node: ast.expr) -> tuple[ast.expr, ...]:
    """Flatten a chain ``a + b + c`` into its operands.

    Args:
        node (ast.expr): The root of the chain.

    Returns:
        tuple[ast.expr, ...]: The operands in source order; ``(node,)`` if it is not a sum.
    """
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return (*_operands(node.left), *_operands(node.right))
    return (node,)


def _join_joins(node: ast.Call, bound: Bound) -> bool:
    """Tell whether a call is a ``.join`` with a dot as separator or among the parts.

    Args:
        node (ast.Call): A call.
        bound (Bound): The names in scope bound to a dot.

    Returns:
        bool: True for ``".".join(...)``, ``SEP.join(...)``, ``str.join(".", ...)`` and
            ``"".join((a, ".", b))``.
    """
    func = node.func
    if not (isinstance(func, ast.Attribute) and func.attr == "join"):
        return False
    unbound = isinstance(func.value, ast.Name) and func.value.id == "str" and bool(node.args)
    separator = node.args[0] if unbound else func.value
    parts_at = 1 if unbound else 0
    if _is_dot(separator, bound):
        return True
    parts = node.args[parts_at] if len(node.args) > parts_at else None
    return isinstance(parts, ast.Tuple | ast.List) and any(_is_dot(e, bound) for e in parts.elts)


def _template_joins(node: ast.expr, pattern: re.Pattern[str], names: frozenset[str]) -> bool:
    """Tell whether a template, written out or held by a name, joins fields with a dot.

    Args:
        node (ast.expr): The template operand.
        pattern (re.Pattern[str]): The dotted-join pattern of the template kind.
        names (frozenset[str]): The names in scope bound to such a template.

    Returns:
        bool: True for a constant that matches the pattern or a name in ``names``.
    """
    text = _text(node)
    if text is not None:
        return pattern.search(text) is not None
    return isinstance(node, ast.Name) and node.id in names


def _call_shape(node: ast.Call, bound: Bound) -> str | None:
    """Name the shape of a call that joins with a dot.

    Args:
        node (ast.Call): A call.
        bound (Bound): The names in scope bound to a dot or a dotted template.

    Returns:
        str | None: ``join``, ``format`` or None.
    """
    if _join_joins(node, bound):
        return "join"
    func = node.func
    if (
        isinstance(func, ast.Attribute)
        and func.attr == "format"
        and _template_joins(func.value, _FORMAT_JOIN, bound.formats)
    ):
        return "format"
    return None


def _binop_shape(node: ast.BinOp, bound: Bound, *, in_chain: bool) -> str | None:
    """Name the shape of a ``+`` or ``%`` that joins with a dot.

    Args:
        node (ast.BinOp): A binary operation.
        bound (Bound): The names in scope bound to a dot or a dotted template.
        in_chain (bool): Whether it is an operand of a larger sum, which reports for itself.

    Returns:
        str | None: ``concatenation``, ``percent`` or None.
    """
    if isinstance(node.op, ast.Add):
        pairs = pairwise(_operands(node))
        joined = any(_ends_with_dot(a, bound) or _starts_with_dot(b, bound) for a, b in pairs)
        return "concatenation" if joined and not in_chain else None
    if isinstance(node.op, ast.Mod) and _template_joins(node.left, _PERCENT_JOIN, bound.percents):
        return "percent"
    return None


def _shape(node: ast.AST, bound: Bound, *, in_spec: bool, in_chain: bool) -> str | None:
    """Name the shape of a node that joins with a dot; the shapes are exactly these.

    - ``f-string``: an f-string that joins formatted values and names with a dot;
    - ``concatenation``: a ``+`` chain with a dot or a dot name at a join;
    - ``augmented``: ``+=`` of an operand that starts with a dot and a name or is a dot name;
    - ``format``: ``.format`` on a template with a dotted join, written out or held by a name;
    - ``percent``: ``%`` on a template with a dotted join, written out or held by a name;
    - ``join``: ``.join`` or ``str.join`` with a dot as separator or among literal parts.

    Args:
        node (ast.AST): Any node.
        bound (Bound): The names in scope bound to a dot or a dotted template.
        in_spec (bool): Whether the node is the format spec of a formatted value.
        in_chain (bool): Whether the node is an operand of a larger sum.

    Returns:
        str | None: The shape, None if the node is none of those shapes.
    """
    if isinstance(node, ast.JoinedStr):
        return "f-string" if not in_spec and _fstring_joins(node, bound) else None
    if isinstance(node, ast.Call):
        return _call_shape(node, bound)
    if isinstance(node, ast.BinOp):
        return _binop_shape(node, bound, in_chain=in_chain)
    if isinstance(node, ast.AugAssign):
        joined = isinstance(node.op, ast.Add) and _starts_with_dot(node.value, bound)
        return "augmented" if joined else None
    return None


def _assigned_text(statement: ast.AST) -> tuple[list[str], str] | None:
    """Give the names and the string constant of a plain or annotated assignment.

    Args:
        statement (ast.AST): Any node.

    Returns:
        tuple[list[str], str] | None: The target names and the text; None for any other node
            or a value that is not a string constant.
    """
    if isinstance(statement, ast.Assign):
        text = _text(statement.value)
        names = [t.id for t in statement.targets if isinstance(t, ast.Name)]
    elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
        text = _text(statement.value)
        names = [statement.target.id]
    else:
        return None
    return (names, text) if text is not None else None


def _scope_bindings(body: list[ast.stmt]) -> Bound:
    """Collect the names a scope binds to ``"."`` or to a dotted template.

    Nested functions and classes are their own scopes and are not entered.

    Args:
        body (list[ast.stmt]): The statements of a module, function or class body.

    Returns:
        Bound: The names, whatever block of the body binds them.
    """
    dots: set[str] = set()
    formats: set[str] = set()
    percents: set[str] = set()
    pending: list[ast.AST] = list(body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        assigned = _assigned_text(node)
        if assigned is not None:
            names, text = assigned
            if text == ".":
                dots.update(names)
            if _FORMAT_JOIN.search(text):
                formats.update(names)
            if _PERCENT_JOIN.search(text):
                percents.update(names)
        pending.extend(ast.iter_child_nodes(node))
    return Bound(dots=frozenset(dots), formats=frozenset(formats), percents=frozenset(percents))


def offences(source: str, file: str) -> tuple[Offence, ...]:
    """Find the dotted joins of the detected shapes in a source text.

    Args:
        source (str): Python source.
        file (str): Name to report, relative to the package.

    Returns:
        tuple[Offence, ...]: In source order.
    """
    found: list[Offence] = []
    tree = ast.parse(source)

    def visit(
        node: ast.AST,
        function: str,
        bound: Bound,
        *,
        in_spec: bool = False,
        in_chain: bool = False,
    ) -> None:
        shape = _shape(node, bound, in_spec=in_spec, in_chain=in_chain)
        if shape is not None and isinstance(node, ast.expr | ast.AugAssign):
            code = ast.unparse(node)
            found.append(
                Offence(file=file, function=function, line=node.lineno, shape=shape, code=code)
            )
        inner = node.name if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) else function
        scope = bound
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            scope = bound.within(_scope_bindings(node.body))
        if isinstance(node, ast.FormattedValue):
            visit(node.value, inner, scope)
            if node.format_spec is not None:
                visit(node.format_spec, inner, scope, in_spec=True)
            return
        chain = isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add)
        for child in ast.iter_child_nodes(node):
            visit(child, inner, scope, in_chain=chain)

    visit(tree, "", _scope_bindings(tree.body))
    return tuple(sorted(found, key=lambda o: o.line))


def tree_offences() -> tuple[Offence, ...]:
    """Find the dotted joins of the detected shapes under the package.

    Returns:
        tuple[Offence, ...]: In file and source order.
    """
    found: list[Offence] = []
    for path in sorted(SRC.rglob("*.py")):
        name = path.relative_to(SRC).as_posix()
        found.extend(offences(path.read_text(encoding="utf-8"), name))
    return tuple(found)


def unlisted(found: tuple[Offence, ...], allowed: dict[Key, str]) -> tuple[Offence, ...]:
    """Give the offences whose file, function and code are not in the allowlist.

    Args:
        found (tuple[Offence, ...]): The offences of a tree.
        allowed (dict[Key, str]): The allowlist.

    Returns:
        tuple[Offence, ...]: The offences to fix or to list with a reason.
    """
    return tuple(offence for offence in found if offence.key not in allowed)


def stale(found: tuple[Offence, ...], allowed: dict[Key, str]) -> tuple[Key, ...]:
    """Give the allowlist keys that match no offence.

    Args:
        found (tuple[Offence, ...]): The offences of a tree.
        allowed (dict[Key, str]): The allowlist.

    Returns:
        tuple[Key, ...]: Keys to remove.
    """
    present = {offence.key for offence in found}
    return tuple(sorted(key for key in allowed if key not in present))


@pytest.mark.structural
def test_no_code_but_qualified_builds_a_qualified_name() -> None:
    hits = [
        f"{o.file}:{o.line} ({o.function or 'module'}): {o.shape}: {o.code}"
        for o in unlisted(tree_offences(), ALLOWED)
    ]
    assert hits == []


@pytest.mark.structural
def test_the_listed_exceptions_are_still_needed() -> None:
    assert stale(tree_offences(), ALLOWED) == ()


@pytest.mark.structural
def test_the_builder_is_found_and_is_the_only_hit_in_its_file() -> None:
    file, function, _ = BUILDER
    inside = offences((SRC / file).read_text(encoding="utf-8"), file)
    assert [(o.function, o.shape, o.key) for o in inside] == [(function, "f-string", BUILDER)]


def _shapes(source: str) -> list[str]:
    return [o.shape for o in offences(source, "x.py")]


@pytest.mark.parametrize(
    ("source", "shape"),
    [
        ('def f(c, n):\n    return f"{c.id}.{n}"\n', "f-string"),
        ('def f(c, n):\n    return f"{c.id}.{n}.tmp"\n', "f-string"),
        ('def f(c):\n    return f"{c.id}.center"\n', "f-string"),
        ('def f(n):\n    return f"pre1.{n}"\n', "f-string"),
        ('def f(c, n):\n    return ".".join((c.id, n))\n', "join"),
        ('def f(c, n):\n    return c.id + "." + n\n', "concatenation"),
        ('def f(c):\n    return "." + c\n', "concatenation"),
        ('def f(c, n):\n    return c.id + f".{n}"\n', "concatenation"),
        ('def f(c):\n    return c.id + ".center"\n', "concatenation"),
        ('def f(n):\n    return "pre1." + n\n', "concatenation"),
        ('def f(c, n):\n    return c.id + "pre1." + n\n', "concatenation"),
        ('def f(c, n):\n    return "{}.{}".format(c.id, n)\n', "format"),
        ('def f(c, n):\n    return "{0}.center".format(c)\n', "format"),
        ('def f(n):\n    return "pre1.{}".format(n)\n', "format"),
        ('def f(c, n):\n    return "%s.%s" % (c.id, n)\n', "percent"),
        ('def f(c):\n    return "%s.center" % c\n', "percent"),
        ('def f(n):\n    return "pre1.%s" % n\n', "percent"),
        ('SEP = "."\n\n\ndef f(c, n):\n    return SEP.join((c.id, n))\n', "join"),
        (
            'SEP: Final = "."\n\n\ndef f(c, n):\n    return SEP.join((c.id, n))\n',
            "join",
        ),
        ('def f(c, n):\n    return "".join((c.id, ".", n))\n', "join"),
        ('def f(c, n):\n    return "".join([c.id, ".", n])\n', "join"),
        ('def f(c, n):\n    return str.join(".", (c.id, n))\n', "join"),
        ('SEP = "."\n\n\ndef f(c, n):\n    return str.join(SEP, (c.id, n))\n', "join"),
        ('def f(n):\n    name = "pre1"\n    name += f".{n}"\n    return name\n', "augmented"),
        ('def f():\n    name = "pre1"\n    name += ".center"\n    return name\n', "augmented"),
        ('SEP = "."\n\n\ndef f(c, n):\n    return c.id + SEP + n\n', "concatenation"),
        ('def f(c, n):\n    sep = "."\n    return c.id + sep + n\n', "concatenation"),
        ('def f(c, n):\n    sep: str = "."\n    return c.id + sep + n\n', "concatenation"),
        ('SEP = "."\n\n\ndef f(c, n):\n    return f"{c.id}{SEP}{n}"\n', "f-string"),
        ('def f(c, n):\n    sep = "."\n    return f"{c.id}{sep}{n}"\n', "f-string"),
        ('def f(c, n):\n    sep = "."\n    return sep.join((c.id, n))\n', "join"),
        (
            'def f(n):\n    name = "pre1"\n    sep = "."\n    name += sep\n    return name + n\n',
            "augmented",
        ),
        ('T = "{}.{}"\n\n\ndef f(c, n):\n    return T.format(c.id, n)\n', "format"),
        ('def f(c, n):\n    t = "{}.{}"\n    return t.format(c.id, n)\n', "format"),
        ('T = "pre1.{}"\n\n\ndef f(n):\n    return T.format(n)\n', "format"),
        ('T = "%s.%s"\n\n\ndef f(c, n):\n    return T % (c.id, n)\n', "percent"),
    ],
    ids=[
        "f-string",
        "f-string-tail",
        "f-string-suffix",
        "f-string-prefix",
        "join",
        "concatenation",
        "leading-dot",
        "add-f-string",
        "add-suffix",
        "add-prefix",
        "add-chain",
        "format",
        "format-suffix",
        "format-prefix",
        "percent",
        "percent-suffix",
        "percent-prefix",
        "join-name",
        "join-final-name",
        "join-parts",
        "join-list",
        "str-join",
        "str-join-name",
        "aug-f-string",
        "aug-suffix",
        "module-dot-add",
        "local-dot-add",
        "local-annotated-dot-add",
        "module-dot-f-string",
        "local-dot-f-string",
        "local-dot-join",
        "aug-dot-name",
        "module-template-format",
        "local-template-format",
        "template-prefix-format",
        "module-template-percent",
    ],
)
def test_the_detector_flags_each_shape(source: str, shape: str) -> None:
    assert _shapes(source) == [shape]


@pytest.mark.parametrize(
    "source",
    [
        'def f(a):\n    return f"{a:.3f}"\n',
        'def f(a):\n    return f"{a:.2e}"\n',
        'def f(a, n):\n    return f"{a:.{n}f}"\n',
        'def f(a):\n    return f"{a}. Next step"\n',
        'def f(a, b):\n    return f"{a} {b}"\n',
        'def f():\n    return "1.5"\n',
        'def f(a):\n    return a + "1.5"\n',
        'def f(a):\n    return a.split(".")\n',
        'def f(a):\n    return "-".join(a)\n',
        'def f(a, b):\n    return a + "-" + b\n',
        'def f(a):\n    return "{:.3f}".format(a)\n',
        'def f(a):\n    return "{:8.{}f}".format(a, 3)\n',
        'def f(a):\n    return "%.3f" % a\n',
        'def f(a):\n    return "cannot read %s." % a\n',
        'def f(a):\n    return "cannot read {}.".format(a)\n',
        'def f(a):\n    return a + " done."\n',
        'def f(a):\n    return "e.g." + a\n',
        'SEP = "-"\n\n\ndef f(a):\n    return SEP.join(a)\n',
        'def f(a):\n    sep = "-"\n    return sep.join(a)\n',
        'def g():\n    sep = "."\n    return sep\n\n\ndef f(a, sep):\n    return a + sep\n',
        'def f(a, sep):\n    return f"{a}{sep}"\n',
        'def f(a):\n    a += ". Next step"\n    return a\n',
        'def f(a):\n    a += " done."\n    return a\n',
        'def f(a):\n    a += "1.5"\n    return a\n',
        "def f(a):\n    a += 1\n    return a\n",
        "def f(a):\n    a += a\n    return a\n",
        'T = "{:.3f}"\n\n\ndef f(a):\n    return T.format(a)\n',
        'T = "{} {}"\n\n\ndef f(a, b):\n    return T.format(a, b)\n',
        'T = "cannot read {}."\n\n\ndef f(a):\n    return T.format(a)\n',
        'def f(a):\n    t = "%.3f"\n    return t % a\n',
        'def f(a):\n    return str.join("-", a)\n',
        "def f(a):\n    return str(a)\n",
        'SEP = "."\n\n\ndef f(a):\n    return SEP\n',
        'def f(a):\n    sep = "."\n    return f"{sep}"\n',
    ],
    ids=[
        "float-spec",
        "exp-spec",
        "nested-spec",
        "sentence-dot",
        "space",
        "number",
        "number-add",
        "split",
        "dash-join",
        "dash-add",
        "format-spec",
        "format-nested-spec",
        "percent-spec",
        "percent-sentence",
        "format-sentence",
        "add-sentence",
        "add-abbreviation",
        "other-separator",
        "local-other-separator",
        "dot-bound-in-another-function",
        "parameter-named-sep",
        "aug-sentence-dot",
        "aug-sentence-end",
        "aug-number",
        "aug-int",
        "aug-name",
        "template-spec",
        "template-spaces",
        "template-sentence",
        "local-percent-spec",
        "str-join-dash",
        "str-call",
        "dot-name-alone",
        "dot-name-alone-f-string",
    ],
)
def test_the_detector_leaves_other_text_alone(source: str) -> None:
    assert _shapes(source) == []


def test_the_detector_names_the_enclosing_function_and_the_code() -> None:
    source = 'def outer():\n    def inner(c, n):\n        return f"{c}.{n}"\n    return inner\n'
    found = offences(source, "x.py")
    assert [(o.function, o.line, o.code) for o in found] == [("inner", 3, "f'{c}.{n}'")]


def test_an_allowed_function_does_not_hide_a_new_join() -> None:
    source = (
        'def put(stem, token):\n    name = f".{stem}.{token}.tmp"\n    return f"{stem}.{token}"\n'
    )
    found = offences(source, "x.py")
    assert [o.function for o in found] == ["put", "put"]
    allowed = {found[0].key: "builds a hidden temporary file name"}
    assert unlisted(found, allowed) == (found[1],)
    assert stale(found, allowed) == ()


def test_an_allowlist_entry_that_matches_nothing_is_stale() -> None:
    found = offences('def put(a, b):\n    return f"{a}.{b}"\n', "x.py")
    allowed = {("x.py", "put", "f'{a}.{b}'"): "listed", ("x.py", "put", "f'{a}.{c}'"): "gone"}
    assert stale(found, allowed) == (("x.py", "put", "f'{a}.{c}'"),)
