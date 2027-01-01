r"""LaTeX output of sf-ir trees, and no LaTeX input.

The first part renders a fixture for each of the 4 node kinds, each v0.1 algebra op,
``kernel_partial`` and each kernel op, and hands all of them to KaTeX in one node process
(`tests/oracle/katex_strict.mjs`, the katex of `package.json`, strict ``"error"`` and
``throwOnError``). The fixture list is built from the node-kind, op and kernel tables, so a new
op without a LaTeX form fails here. Without node or ``npm ci`` this part is skipped, like the
srt tests: the reason names the missing piece.

The second part reads LaTeX back with SymPy ``parse_latex`` (lark backend, a test oracle only), for
random trees over all 17 algebra ops. That parser has no ``cases`` environment
(``LaTeXParsingError: The 'cases' environment is not currently supported by parse_latex``), so
`_read_back` takes the innermost ``cases`` apart at its fixed separators, lets SymPy read its
four operands and puts a symbol in its place, until none is left. Parameter names are swapped
for one-letter symbols before the parse, since the oracle reads no ``\mathrm`` name; the
operators and the structure are what it reads.

The value read back is compared with the IR value, `evaluate` in float64, at rtol 1e-12 where
float64 can carry that: a tree that cancels loses digits in the IR value itself, whatever the
LaTeX says, so a point counts only if the rounding error bound of the evaluation
(`_with_error_bound`) is at most the tolerance. At every other well-conditioned point, complex
values included, the reference is the same tree at 60 digits.
"""

import ast
import json
import math
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Final, assert_never

import numpy as np
import pytest
import sympy
from fastmcp import Client
from fastmcp.exceptions import ToolError
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from sympy.parsing.latex import parse_latex

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.errors import SpecError
from spectrafit.mcp import build_server
from spectrafit.model.expression_check import ExpressionCheckStep, check_expression
from spectrafit.model.ir.components import kernel_leaf
from spectrafit.model.ir.evaluate import evaluate
from spectrafit.model.ir.kernels import KERNELS
from spectrafit.model.ir.latex import render_latex
from spectrafit.model.ir.nodes import (
    AxisNode,
    ConstNode,
    Node,
    NodeKind,
    OpNode,
    ParamNode,
    apply,
    const,
)
from spectrafit.model.ir.ops import ALGEBRA_OPS, KERNEL_PARTIAL, OpGroup
from spectrafit.model.ir.text import ExpressionSyntaxError, parse, render
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.recipe_views import RecipeViewError, load_recipe_toml
from spectrafit.project.session import ProjectSession

REPO: Final = Path(__file__).resolve().parents[1]
KATEX_SCRIPT: Final = REPO / "tests" / "oracle" / "katex_strict.mjs"
KATEX_PACKAGE: Final = REPO / "node_modules" / "katex" / "package.json"
LATEX_PARSERS: Final = ("sympy.parsing.latex", "pylatexenc", "latex2sympy2")
VERDICTS: Final = TypeAdapter(list[str | None])

A: Final = ParamNode(name="a.k")
#: ``peak_1.amplitude``, built by the one builder of qualified names: an id with a digit and an
#: underscore, so the escaping is rendered.
B: Final = kernel_leaf("peak_1", "gaussian").args[1]
X: Final = AxisNode(name="x")
CONDITION: Final = apply("greater", X, A)

#: Constants of each written form: plain, negative, exponent form of both signs.
CONSTANTS: Final = (2.5, -1.5, 1.25e-05, -3e20, 0.0)


def _katex_verdicts(sources: list[str]) -> list[str | None]:
    """Render LaTeX strings with KaTeX in strict mode, in one node process.

    Args:
        sources (list[str]): The LaTeX strings.

    Returns:
        list[str | None]: None for each string KaTeX renders, else its error message.
    """
    node = shutil.which("node")
    if node is None:
        pytest.skip("KaTeX check needs node on PATH (the repo node toolchain)")
    if not KATEX_PACKAGE.is_file():
        pytest.skip("KaTeX check needs `npm ci --ignore-scripts` (node_modules/katex)")
    completed = subprocess.run(  # noqa: S603 - fixed script, input on stdin
        [node, str(KATEX_SCRIPT)],
        input=json.dumps(sources),
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO,
        timeout=120,
    )
    return VERDICTS.validate_json(completed.stdout)


def _op_fixtures() -> dict[str, Node]:
    """Build one fixture tree per algebra op, from the op table.

    Returns:
        dict[str, Node]: The tree of each op name; a comparison stands as a ``where`` condition.
    """
    fixtures: dict[str, Node] = {}
    for spec in ALGEBRA_OPS:
        match spec.group:
            case OpGroup.COMPARISON:
                fixtures[spec.name] = apply("where", apply(spec.name, X, A), X, const(-1.5))
            case OpGroup.SELECTION:
                fixtures[spec.name] = apply("where", CONDITION, apply("negative", X), B)
            case OpGroup.ELEMENTWISE:
                fixtures[spec.name] = apply(spec.name, apply("subtract", X, A))
            case OpGroup.ARITHMETIC:
                operands = (X, B, const(-1.5))[: max(spec.arity, 3 if spec.variadic else 0)]
                fixtures[spec.name] = apply(spec.name, *operands)
            case OpGroup.DERIVATIVE:
                pytest.fail(f"'{spec.name}' is no algebra op")
    return fixtures


def _kernel_fixtures() -> dict[str, Node]:
    """Build one leaf per kernel kind and one ``kernel_partial`` per parameter of each.

    The component id ``peak_1`` holds a digit and an underscore, so the escaping is rendered.

    Returns:
        dict[str, Node]: The trees by label.
    """
    fixtures: dict[str, Node] = {}
    for spec in KERNELS:
        leaf = kernel_leaf("peak_1", spec.kind)
        fixtures[spec.kind] = apply("multiply", A, leaf)
        for index, parameter in enumerate(spec.parameters):
            partial = apply(KERNEL_PARTIAL.name, leaf, const(float(index)))
            fixtures[f"{KERNEL_PARTIAL.name}[{spec.kind}.{parameter}]"] = partial
    return fixtures


def _kind_fixtures() -> dict[str, Node]:
    """Build one tree per node kind, with every constant form and a long axis name.

    Returns:
        dict[str, Node]: The trees by label.
    """
    by_kind: dict[NodeKind, list[Node]] = {
        NodeKind.PARAM: [A, B],
        NodeKind.AXIS: [X, AxisNode(name="energy_loss")],
        NodeKind.CONST: [const(value) for value in CONSTANTS],
        NodeKind.OP: [apply("add", X, apply("pow", const(-1.5), const(-1.25e-05)))],
    }
    assert set(by_kind) == set(NodeKind)
    return {
        f"{kind.value}[{i}]": node
        for kind, nodes in by_kind.items()
        for i, node in enumerate(nodes)
    }


def test_every_node_kind_and_op_renders_to_valid_latex() -> None:
    """Each node kind, algebra op, ``kernel_partial`` and kernel op renders and KaTeX accepts it.

    The harness is checked first: it must refuse a broken argument and a strict-mode
    transgression, else an accepting KaTeX would prove nothing.
    """
    ops = _op_fixtures()
    kernels = _kernel_fixtures()
    assert set(ops) == {spec.name for spec in ALGEBRA_OPS}
    assert {spec.kind for spec in KERNELS} <= set(kernels)
    assert sum(label.startswith(KERNEL_PARTIAL.name) for label in kernels) == sum(
        len(spec.parameters) for spec in KERNELS
    )
    fixtures = _kind_fixtures() | ops | kernels
    sources = {label: render_latex(tree) for label, tree in fixtures.items()}
    for label, source in sources.items():
        assert source.isascii(), label
        assert source.strip() == source, label
    broken = [r"\frac{a}", "a % c"]
    verdicts = _katex_verdicts([*broken, *sources.values()])
    assert all(verdict is not None for verdict in verdicts[: len(broken)])
    assert "commentAtEnd" in str(verdicts[1])
    rejected = {
        label: verdict
        for label, verdict in zip(sources, verdicts[len(broken) :], strict=True)
        if verdict is not None
    }
    assert rejected == {}


@pytest.mark.parametrize(
    ("tree", "latex"),
    [
        (apply("add", X, apply("negative", A)), r"x - \mathrm{k}_{\mathrm{a}}"),
        (apply("add", X, const(-2.0)), "x - 2.0"),
        (
            apply("subtract", X, apply("subtract", A, X)),
            r"x - \left(\mathrm{k}_{\mathrm{a}} - x\right)",
        ),
        (apply("multiply", const(2.0), X), r"x \cdot 2.0"),
        (apply("multiply", X, const(-2.0)), r"x \cdot \left(-2.0\right)"),
        (apply("multiply", X, const(1e-05)), r"x \cdot \left(1 \times 10^{-5}\right)"),
        (
            apply("multiply", A, apply("add", X, A)),
            r"\left(x + \mathrm{k}_{\mathrm{a}}\right) \cdot \mathrm{k}_{\mathrm{a}}",
        ),
        (apply("negative", apply("pow", X, const(2.0))), "-x^{2.0}"),
        (apply("negative", apply("negative", X)), r"-\left(-x\right)"),
        (
            apply("negative", apply("multiply", A, X)),
            r"-\left(x \cdot \mathrm{k}_{\mathrm{a}}\right)",
        ),
        (apply("subtract", apply("add", X, A), X), r"x + \mathrm{k}_{\mathrm{a}} - x"),
        (apply("subtract", X, apply("multiply", A, X)), r"x - x \cdot \mathrm{k}_{\mathrm{a}}"),
        (apply("subtract", X, apply("negative", A)), r"x - -\mathrm{k}_{\mathrm{a}}"),
        (
            apply("add", X, apply("negative", apply("multiply", A, X))),
            r"x - x \cdot \mathrm{k}_{\mathrm{a}}",
        ),
        (
            apply("add", X, apply("negative", apply("add", A, X))),
            r"x - \left(x + \mathrm{k}_{\mathrm{a}}\right)",
        ),
        (apply("add", X, apply("multiply", A, X)), r"x + x \cdot \mathrm{k}_{\mathrm{a}}"),
        (apply("add", X, apply("subtract", A, X)), r"x + \left(\mathrm{k}_{\mathrm{a}} - x\right)"),
        (apply("add", X, const(-1e-05)), r"x - 1 \times 10^{-5}"),
        (
            apply("multiply", X, apply("pow", A, const(2.0))),
            r"x \cdot \mathrm{k}_{\mathrm{a}}^{2.0}",
        ),
        (
            apply("multiply", X, apply("negative", A)),
            r"x \cdot \left(-\mathrm{k}_{\mathrm{a}}\right)",
        ),
        (
            apply("multiply", const(1e-05), apply("exp", X)),
            r"\exp\left(x\right) \cdot \left(1 \times 10^{-5}\right)",
        ),
        (apply("multiply", apply("divide", X, A), X), r"\frac{x}{\mathrm{k}_{\mathrm{a}}} \cdot x"),
        (apply("pow", A, X), r"\mathrm{k}_{\mathrm{a}}^{x}"),
        (apply("pow", const(2.0), X), r"2.0^{x}"),
        (apply("pow", const(1e-05), X), r"\left(1 \times 10^{-5}\right)^{x}"),
        (apply("pow", apply("pow", X, A), X), r"\left(x^{\mathrm{k}_{\mathrm{a}}}\right)^{x}"),
        (apply("pow", apply("negative", X), A), r"\left(-x\right)^{\mathrm{k}_{\mathrm{a}}}"),
        (
            apply("pow", apply("divide", X, A), X),
            r"\left(\frac{x}{\mathrm{k}_{\mathrm{a}}}\right)^{x}",
        ),
        (
            apply("pow", kernel_leaf("e", "constant"), const(2.0)),
            r"\left(\operatorname{constant}\left(x;\, \mathrm{c}_{\mathrm{e}}\right)\right)^{2.0}",
        ),
        (
            apply("divide", apply("negative", X), apply("subtract", A, X)),
            r"\frac{-x}{\mathrm{k}_{\mathrm{a}} - x}",
        ),
        (apply("exp", apply("add", X, A)), r"\exp\left(x + \mathrm{k}_{\mathrm{a}}\right)"),
        (apply("cos", X), r"\cos\left(x\right)"),
        (apply("erf", X), r"\operatorname{erf}\left(x\right)"),
        (apply("sin", X), r"\sin\left(x\right)"),
        (apply("exp", X), r"\exp\left(x\right)"),
        (AxisNode(name="eV"), r"\mathrm{eV}"),
        (AxisNode(name="q"), "q"),
        (const(2.5e-07), r"2.5 \times 10^{-7}"),
        (const(1e16), r"1 \times 10^{16}"),
        (const(0.0001), "0.0001"),
        (
            apply("where", apply("greater", apply("add", X, A), apply("subtract", A, X)), X, A),
            (
                r"\begin{cases} x & \text{if } x + \mathrm{k}_{\mathrm{a}} > "
                r"\mathrm{k}_{\mathrm{a}} - x \\ "
                r"\mathrm{k}_{\mathrm{a}} & \text{otherwise} \end{cases}"
            ),
        ),
        (
            apply("add", X, apply("where", CONDITION, X, A)),
            (
                r"x + \begin{cases} x & \text{if } x > \mathrm{k}_{\mathrm{a}} \\ "
                r"\mathrm{k}_{\mathrm{a}} & \text{otherwise} \end{cases}"
            ),
        ),
        (
            apply(KERNEL_PARTIAL.name, kernel_leaf("bg", "linear"), const(1.0)),
            (
                r"\frac{\partial \operatorname{linear}\left(x;\, \mathrm{slope}_{\mathrm{bg}},\, "
                r"\mathrm{intercept}_{\mathrm{bg}}\right)}"
                r"{\partial \mathrm{intercept}_{\mathrm{bg}}}"
            ),
        ),
        (
            apply("multiply", A, kernel_leaf("pk_2", "arctan_step")),
            (
                r"\operatorname{arctan\_step}\left(x;\, \mathrm{amplitude}_{\mathrm{pk\_2}},\, "
                r"\mathrm{center}_{\mathrm{pk\_2}},\, \mathrm{sigma}_{\mathrm{pk\_2}}\right) "
                r"\cdot \mathrm{k}_{\mathrm{a}}"
            ),
        ),
        (apply("pow", const(-1.5), const(2.0)), r"\left(-1.5\right)^{2.0}"),
        (apply("pow", apply("sin", X), const(2.0)), r"\left(\sin\left(x\right)\right)^{2.0}"),
        (apply("pow", X, apply("pow", X, A)), r"x^{x^{\mathrm{k}_{\mathrm{a}}}}"),
        (apply("divide", apply("add", X, A), X), r"\frac{x + \mathrm{k}_{\mathrm{a}}}{x}"),
        (apply("abs", X), r"\left|x\right|"),
        (apply("log", X), r"\ln\left(x\right)"),
        (apply("sqrt", X), r"\sqrt{x}"),
        (apply("sign", X), r"\operatorname{sgn}\left(x\right)"),
        (B, r"\mathrm{amplitude}_{\mathrm{peak\_1}}"),
        (AxisNode(name="energy_loss"), r"\mathrm{energy\_loss}"),
        (const(-3e20), r"-3 \times 10^{20}"),
        (
            apply("where", apply("greater_equal", X, A), X, const(0.0)),
            (
                r"\begin{cases} x & \text{if } x \geq \mathrm{k}_{\mathrm{a}} \\ "
                r"0.0 & \text{otherwise} \end{cases}"
            ),
        ),
        (
            kernel_leaf("bg", "linear"),
            (
                r"\operatorname{linear}\left(x;\, \mathrm{slope}_{\mathrm{bg}},\, "
                r"\mathrm{intercept}_{\mathrm{bg}}\right)"
            ),
        ),
        (
            apply(KERNEL_PARTIAL.name, kernel_leaf("e", "constant"), const(0.0)),
            (
                r"\frac{\partial \operatorname{constant}\left(x;\, \mathrm{c}_{\mathrm{e}}\right)}"
                r"{\partial \mathrm{c}_{\mathrm{e}}}"
            ),
        ),
    ],
)
def test_each_construct_renders_to_its_latex(tree: Node, latex: str) -> None:
    """Signs, parentheses, display order and every written form match the module's rules.

    Args:
        tree (Node): The tree.
        latex (str): Its expected LaTeX.
    """
    assert render_latex(tree) == latex


def test_a_deep_tree_renders_without_recursion() -> None:
    """The renderer keeps its own stack: 5000 nested exp calls render in linear text."""
    tree: Node = X
    for _ in range(5000):
        tree = apply("exp", tree)
    latex = render_latex(tree)
    assert latex == r"\exp\left(" * 5000 + "x" + r"\right)" * 5000


#: The algebra ops a random tree draws besides ``where``, which brings its two comparisons.
READABLE_UNARY: Final = ("negative", "exp", "log", "sin", "cos", "sqrt", "abs", "sign", "erf")
READABLE_BINARY: Final = ("add", "multiply", "subtract", "divide", "pow")
COMPARISONS: Final = {"greater": " > ", "greater_equal": r" \geq "}
TREE_CONSTANTS: Final = (2.0, 3.0, 0.5, -1.5, 1.25e-05, -2.5e-03, 4.0e05)
PARAMS: Final = ("a.k", "b.width")
SYMBOLS: Final = {"a.k": "p", "b.width": "q"}
POINTS: Final = 5
RTOL: Final = 1e-12
#: The working precision of the oracle in decimal digits; a float64 is exact at this width.
DIGITS: Final = 60
#: The relative change of every constant that probes the conditioning of a point: 4 ulp.
NUDGE: Final = sympy.Float(1 + sympy.Rational(1, 2**50), DIGITS)
#: The largest relative change of the value that `NUDGE` may cause at a compared point; beyond
#: it the value is ill-conditioned in its constants, and the oracle, which reads a constant to
#: within an ulp, cannot tell rounding from a rendering error.
CONDITION_LIMIT: Final = 1e-13
#: The relative distance of two compared operands below which a rounding may decide.
SWITCH_MARGIN: Final = 1e-12


def _random_tree(rng: np.random.Generator, depth: int) -> Node:
    """Draw a tree over the 17 algebra ops from a seeded generator.

    Args:
        rng (np.random.Generator): The generator.
        depth (int): Levels left; at 0 a leaf.

    Returns:
        Node: The tree.
    """
    if depth == 0 or rng.random() < 0.2:
        pick = int(rng.integers(0, 3))
        if pick == 0:
            return X
        if pick == 1:
            return ParamNode(name=str(rng.choice(PARAMS)))
        return const(float(rng.choice(TREE_CONSTANTS)))
    if rng.random() < 0.45:
        return apply(str(rng.choice(READABLE_UNARY)), _random_tree(rng, depth - 1))
    return _random_nary(rng, depth)


def _random_nary(rng: np.random.Generator, depth: int) -> Node:
    """Draw an op of several operands: ``where`` with its comparison, or an arithmetic op.

    Args:
        rng (np.random.Generator): The generator.
        depth (int): Levels left, at least 1.

    Returns:
        Node: The tree.
    """
    op = str(rng.choice((*READABLE_BINARY, "where")))
    if op == "where":
        comparison = str(rng.choice(tuple(COMPARISONS)))
        condition = apply(comparison, _random_tree(rng, depth - 1), _random_tree(rng, depth - 1))
        return apply(op, condition, _random_tree(rng, depth - 1), _random_tree(rng, depth - 1))
    if op == "pow":
        return apply(
            op, _random_tree(rng, depth - 1), const(float(rng.choice((2.0, 3.0, -1.0, 0.5))))
        )
    width = int(rng.integers(2, 4)) if op in {"add", "multiply"} else 2
    return apply(op, *(_random_tree(rng, depth - 1) for _ in range(width)))


X_SYMBOL, P_SYMBOL, Q_SYMBOL = sympy.Symbol("x"), sympy.Symbol("p"), sympy.Symbol("q")

#: The ops but ``where`` as SymPy functions: the second, LaTeX-free route to the value of a tree.
SYMPY_OPS: Final[dict[str, Callable[..., sympy.Expr]]] = {
    "add": sympy.Add,
    "multiply": sympy.Mul,
    "subtract": lambda left, right: left - right,
    "negative": lambda operand: -operand,
    "divide": lambda left, right: left / right,
    "pow": sympy.Pow,
    "exp": sympy.exp,
    "log": sympy.log,
    "sin": sympy.sin,
    "cos": sympy.cos,
    "sqrt": sympy.sqrt,
    "abs": sympy.Abs,
    "sign": sympy.sign,
    "erf": sympy.erf,
}


class Selection(BaseModel):
    """One ``where``, kept apart from the expression that holds its symbol.

    Attributes:
        symbol (sympy.Symbol): What stands for its value.
        op (str): The comparison op of its condition.
        left (sympy.Expr): The left operand of the comparison.
        right (sympy.Expr): The right operand.
        branch (sympy.Expr): The value where the condition holds.
        other (sympy.Expr): The value elsewhere.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    symbol: sympy.Symbol
    op: str
    left: sympy.Expr
    right: sympy.Expr
    branch: sympy.Expr
    other: sympy.Expr


class Formula(BaseModel):
    """An expression over ``x``, ``p``, ``q`` and the symbols of its selections.

    Attributes:
        expression (sympy.Expr): The expression.
        selections (tuple[Selection, ...]): The ``where`` nodes, inner ones first.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    expression: sympy.Expr
    selections: tuple[Selection, ...]


def _direct(tree: Node, *, scale: sympy.Float) -> Formula:
    """Build the SymPy formula of a tree op by op, without LaTeX.

    Args:
        tree (Node): A tree over the algebra ops.
        scale (sympy.Float): The factor on every constant: 1 for the tree itself, a little
            more to see how much a rounding of the constants moves its value.

    Returns:
        Formula: The formula.
    """
    selections: list[Selection] = []
    return Formula(expression=_built(tree, scale, selections), selections=tuple(selections))


def _built(tree: Node, scale: sympy.Float, selections: list[Selection]) -> sympy.Expr:
    """Build the SymPy expression of a subtree.

    Args:
        tree (Node): The subtree.
        scale (sympy.Float): The factor on every constant.
        selections (list[Selection]): Takes one entry per ``where``, inner ones first.

    Returns:
        sympy.Expr: The expression.
    """
    match tree:
        case ConstNode():
            built = sympy.Float(tree.value, DIGITS) * scale
        case AxisNode():
            built = X_SYMBOL
        case ParamNode():
            built = sympy.Symbol(SYMBOLS[tree.name])
        case OpNode(op="where", args=(OpNode() as condition, branch, other)):
            operands = [_built(arg, scale, selections) for arg in (*condition.args, branch, other)]
            built = _select(condition.op, operands, selections)
        case OpNode():
            built = SYMPY_OPS[tree.op](*(_built(arg, scale, selections) for arg in tree.args))
        case _:
            assert_never(tree)
    assert isinstance(built, sympy.Expr)
    return built


def _select(op: str, operands: list[sympy.Expr], selections: list[Selection]) -> sympy.Symbol:
    """Record one ``where`` and return the symbol that stands for it.

    Args:
        op (str): The comparison op.
        operands (list[sympy.Expr]): Left and right of the comparison, branch and other.
        selections (list[Selection]): Takes the entry.

    Returns:
        sympy.Symbol: The symbol, spelled as SymPy reads ``w_{i}``.
    """
    left, right, branch, other = operands
    symbol = sympy.Symbol(f"w_{{{len(selections)}}}")
    selections.append(
        Selection(symbol=symbol, op=op, left=left, right=right, branch=branch, other=other)
    )
    return symbol


type Point = dict[sympy.Symbol, sympy.Expr]
"""The value of each symbol, to `DIGITS` digits."""


def _number_at(expression: sympy.Expr, point: Point) -> sympy.Expr | None:
    """Evaluate an expression at a point to `DIGITS` digits.

    Its floats are widened to `DIGITS` digits with their binary value unchanged, so no product
    of a float and a point value is rounded to 53 bits on the way.

    Args:
        expression (sympy.Expr): The expression.
        point (Point): The value of each symbol; a selection without a value has none here.

    Returns:
        sympy.Expr | None: The number, or None where it is not a finite number.
    """
    floats = {number: sympy.Float(number, DIGITS) for number in expression.atoms(sympy.Float)}
    value = expression.xreplace(floats).xreplace(point).evalf(DIGITS)
    infinite = value.has(sympy.zoo, sympy.oo, sympy.nan)
    if infinite or not value.is_number or value.is_finite is not True:
        return None
    return value


def _holds(selection: Selection, point: Point) -> bool | None:
    """Tell whether the condition of a selection holds at a point.

    Args:
        selection (Selection): The selection.
        point (Point): The value of each symbol.

    Returns:
        bool | None: The truth value; None where an operand is no real number, or where the
            operands differ by at most `SWITCH_MARGIN` relative but not at all, so that a
            rounding decides. Equal operands decide ``>`` against ``>=``.
    """
    left, right = _number_at(selection.left, point), _number_at(selection.right, point)
    if left is None or right is None or left.is_real is not True or right.is_real is not True:
        return None
    gap, size = left - right, abs(left) + abs(right)
    if gap != 0 and abs(gap) <= SWITCH_MARGIN * size:
        return None
    return bool(gap > 0 if selection.op == "greater" else gap >= 0)


def _value(formula: Formula, point: Point) -> complex | None:
    """Evaluate a formula at a point, its selections first.

    Args:
        formula (Formula): The formula.
        point (Point): The exact value of ``x``, ``p`` and ``q``.

    Returns:
        complex | None: The value, or None where it is not a finite number or depends on a
            selection that has none.
    """
    known = dict(point)
    for selection in formula.selections:
        holds = _holds(selection, known)
        if holds is None:
            continue
        chosen = _number_at(selection.branch if holds else selection.other, known)
        if chosen is not None:
            known[selection.symbol] = chosen
    value = _number_at(formula.expression, known)
    if value is None:
        return None
    number = complex(value)
    return number if math.isfinite(abs(number)) else None


#: The innermost ``cases`` environment: one that holds no other.
INNERMOST_CASES: Final = re.compile(
    r"\\begin\{cases\} ((?:(?!\\begin\{cases\}).)*?) \\end\{cases\}"
)


def _read_back(latex: str) -> Formula:
    """Parse rendered LaTeX with SymPy, the parameter names swapped for ``p`` and ``q``.

    Args:
        latex (str): The rendered LaTeX.

    Returns:
        Formula: The formula; every ``cases`` is a selection.
    """
    for name, symbol in SYMBOLS.items():
        component, parameter = name.split(".")
        latex = latex.replace(rf"\mathrm{{{parameter}}}_{{\mathrm{{{component}}}}}", symbol)
    selections: list[Selection] = []
    while (found := INNERMOST_CASES.search(latex)) is not None:
        symbol = _read_cases(found[1], selections)
        latex = f"{latex[: found.start()]}{symbol.name}{latex[found.end() :]}"
    return Formula(expression=_parsed(latex, selections), selections=tuple(selections))


def _read_cases(body: str, selections: list[Selection]) -> sympy.Symbol:
    r"""Read ``<branch> & \text{if } <condition> \\ <other> & \text{otherwise}``.

    Args:
        body (str): What stands between ``\begin{cases}`` and ``\end{cases}``, with no other
            ``cases`` in it, so it holds exactly one comparison.
        selections (list[Selection]): Takes the entry.

    Returns:
        sympy.Symbol: The symbol of the selection.
    """
    first, second = body.split(r" \\ ")
    branch, condition = first.split(r" & \text{if } ")
    other, rest = second.split(r" & \text{otherwise}")
    assert rest == "", body
    ((op, sign),) = [(op, sign) for op, sign in COMPARISONS.items() if sign in condition]
    left, right = condition.split(sign)
    operands = [_parsed(text, selections) for text in (left, right, branch, other)]
    return _select(op, operands, selections)


def _parsed(latex: str, selections: list[Selection]) -> sympy.Expr:
    """Parse LaTeX without ``cases`` with SymPy, folding no constants.

    With folding, SymPy would compute a constant subterm such as ``log(cos(1.25e-05))`` in
    float64 and lose the digits its cancellation needs.

    Args:
        latex (str): The LaTeX.
        selections (list[Selection]): The selections read so far.

    Returns:
        sympy.Expr: The expression.
    """
    with sympy.evaluate(False):  # noqa: FBT003  # SymPy's own positional switch
        expression = parse_latex(latex, backend="lark")
    assert isinstance(expression, sympy.Expr), latex
    known = {X_SYMBOL, P_SYMBOL, Q_SYMBOL, *(selection.symbol for selection in selections)}
    assert expression.free_symbols <= known, latex
    return expression


class Bounded(BaseModel):
    """A float64 value of the IR evaluator and a bound of its absolute rounding error.

    Attributes:
        value (float): The value.
        error (float): The bound; infinite where rounding may choose another branch.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float
    error: float


#: The unit roundoff of float64, and what a library function may add: numpy's vectorised
#: functions state at most 4 ulp.
ROUNDOFF: Final = 2.0**-53
LIBRARY: Final = 8 * ROUNDOFF


def _below(value: Bounded) -> float:
    """Return the smallest magnitude the exact value can have.

    Args:
        value (Bounded): The value.

    Returns:
        float: ``|value| - error``, or 0.
    """
    return max(abs(value.value) - value.error, 0.0)


def _ratio(error: float, size: float) -> float:
    """Divide an error by a magnitude, both not negative.

    Args:
        error (float): The error.
        size (float): The magnitude.

    Returns:
        float: The quotient; 0 for no error, infinite for an error at magnitude 0.
    """
    return error / size if size > 0 else 0.0 if error == 0 else math.inf


#: The error each one-operand op passes on, without its own rounding: from the operand and the
#: magnitude of the result.
UNARY_ERROR: Final[dict[str, Callable[[Bounded, float], float]]] = {
    "negative": lambda a, _: a.error,
    "abs": lambda a, _: a.error,
    "sign": lambda a, _: 0.0 if a.error == 0 or _below(a) > 0 else math.inf,
    "exp": lambda a, size: size * math.expm1(min(a.error, 1.0)) if a.error < 1 else math.inf,
    "log": lambda a, _: _ratio(a.error, _below(a)),
    "sqrt": lambda a, size: _ratio(a.error, size),
    "sin": lambda a, _: a.error,
    "cos": lambda a, _: a.error,
    "erf": lambda a, _: 2 / math.sqrt(math.pi) * a.error,
}


def _with_error_bound(tree: Node, values: Mapping[str, float], x: float) -> Bounded:
    r"""Bound the rounding error of the IR value of a tree, op by op (running error analysis).

    Every op passes on the errors of its operands by its derivative and adds its own rounding:
    :math:`2^{-53}` of the result, `LIBRARY` for a library function. Constants, the axis and
    the parameters are exact, since every point is a float64.

    Args:
        tree (Node): A tree over the algebra ops.
        values (Mapping[str, float]): The parameter values.
        x (float): The point.

    Returns:
        Bounded: The value of `evaluate` and its error bound.
    """
    if not isinstance(tree, OpNode):
        return Bounded(value=_ir_value(tree, values, x), error=0.0)
    if tree.op == "where":
        return _bounded_where(tree, values, x)
    args = [_with_error_bound(arg, values, x) for arg in tree.args]
    value = _ir_value(tree, values, x)
    if tree.op in UNARY_ERROR:
        own = 0.0 if tree.op in {"negative", "abs", "sign"} else LIBRARY * abs(value)
        return Bounded(value=value, error=UNARY_ERROR[tree.op](args[0], abs(value)) + own)
    return Bounded(value=value, error=_nary_error(tree.op, args, abs(value)))


def _nary_error(op: str, args: list[Bounded], size: float) -> float:
    """Bound the error of an arithmetic op of several operands.

    A product, quotient or power of an operand whose value rounds to 0 with an error gets an
    infinite bound, never a too small one.

    Args:
        op (str): ``add``, ``subtract``, ``multiply``, ``divide`` or ``pow``.
        args (list[Bounded]): The operands; the exponent of ``pow`` is a constant.
        size (float): The magnitude of the result.

    Returns:
        float: The bound of the absolute error.
    """
    if op in {"add", "subtract"}:
        terms = math.fsum(abs(arg.value) + arg.error for arg in args)
        return math.fsum(arg.error for arg in args) + len(args) * ROUNDOFF * terms
    relative = [_ratio(arg.error, _below(arg)) for arg in args]
    if op == "pow":
        return size * (2 * abs(args[1].value) * relative[0] + LIBRARY)
    assert op in {"multiply", "divide"}, op
    return size * (2 * math.fsum(relative) + len(args) * ROUNDOFF)


def _bounded_where(tree: OpNode, values: Mapping[str, float], x: float) -> Bounded:
    """Bound a ``where``: the error of the branch taken, if rounding cannot take the other.

    Args:
        tree (OpNode): The ``where`` node.
        values (Mapping[str, float]): The parameter values.
        x (float): The point.

    Returns:
        Bounded: The value and its bound.
    """
    condition, branch, other = tree.args
    assert isinstance(condition, OpNode)
    left, right = (_with_error_bound(arg, values, x) for arg in condition.args)
    gap, error = left.value - right.value, left.error + right.error
    holds = gap > 0 if condition.op == "greater" else gap >= 0
    taken = _with_error_bound(branch if holds else other, values, x)
    decided = error == 0 or abs(gap) > 2 * error
    return Bounded(value=taken.value, error=taken.error if decided else math.inf)


def _ir_value(tree: Node, values: Mapping[str, float], x: float) -> float:
    """Evaluate a tree at one point with the IR evaluator.

    Args:
        tree (Node): The tree.
        values (Mapping[str, float]): The parameter values.
        x (float): The point.

    Returns:
        float: The float64 value.
    """
    return float(evaluate(tree, axes={"x": x}, values=values))


def _ir_reference(tree: Node, draws: Mapping[str, float]) -> float | None:
    """Return the IR value of a tree at a point where float64 carries it to `RTOL`.

    Args:
        tree (Node): The tree.
        draws (Mapping[str, float]): The value of ``x``, ``p`` and ``q``.

    Returns:
        float | None: The value, or None where it is not finite or its error bound is larger.
    """
    values = {name: draws[symbol] for name, symbol in SYMBOLS.items()}
    bounded = _with_error_bound(tree, values, draws["x"])
    if not math.isfinite(bounded.value) or not bounded.error <= RTOL / 2 * abs(bounded.value):
        return None
    return bounded.value


#: The hard bounds of one seed: a tree of depth 4 with a ``where`` (a comparison and four
#: operands) at every level has 426 nodes, and a seed that takes longer than `SEED_SECONDS`
#: fails instead of holding a worker.
MAX_NODES: Final = 426
SEED_SECONDS: Final = 60.0


def _node_count(tree: Node) -> int:
    """Count the nodes of a tree, shared ones once per use.

    Args:
        tree (Node): The tree.

    Returns:
        int: The number of nodes.
    """
    count, stack = 0, [tree]
    while stack:
        node = stack.pop()
        count += 1
        if isinstance(node, OpNode):
            stack.extend(node.args)
    return count


def _ops_of(tree: Node) -> set[str]:
    """Collect the op names of a tree.

    Args:
        tree (Node): The tree.

    Returns:
        set[str]: The names.
    """
    found: set[str] = set()
    stack = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, OpNode):
            found.add(node.op)
            stack.extend(node.args)
    return found


@contextmanager
def _deadline(seconds: float, label: str) -> Generator[None]:
    """Fail the running test once a wall-clock deadline passes (SIGALRM, main thread).

    Windows has no such signal: there the work runs to its end, and the test fails afterwards.

    Args:
        seconds (float): The deadline.
        label (str): What runs, for the failure message.

    Yields:
        None: While the deadline runs.
    """
    late = f"{label} ran past its {seconds} s deadline"
    if sys.platform == "win32":
        started = time.monotonic()
        yield
        assert time.monotonic() - started <= seconds, late
        return

    def _expire(_signum: int, _frame: FrameType | None) -> None:
        pytest.fail(late)

    previous = signal.signal(signal.SIGALRM, _expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous)


def _case(seed: int) -> tuple[Node, list[dict[str, float]]]:
    """Draw the tree and the points of one seed.

    Args:
        seed (int): The seed.

    Returns:
        tuple[Node, list[dict[str, float]]]: The tree, and `POINTS` values of ``x``, ``p``, ``q``.
    """
    rng = np.random.default_rng(seed)
    tree = _random_tree(rng, 4)
    draws = [rng.uniform(0.5, 2.0, size=3).tolist() for _ in range(POINTS)]
    return tree, [dict(zip(("x", "p", "q"), draw, strict=True)) for draw in draws]


@pytest.mark.parametrize("seed", range(1000))
def test_random_trees_read_back_through_sympy_parse_latex(seed: int) -> None:
    """Each seed runs under `SEED_SECONDS` on a tree of at most `MAX_NODES` nodes."""
    tree, _ = _case(seed)
    assert _node_count(tree) <= MAX_NODES
    with _deadline(SEED_SECONDS, f"seed {seed}"):
        _check_read_back(seed)


def _check_read_back(seed: int) -> None:
    """The LaTeX of a random tree, read back by SymPy, has the tree's value at 5 random points.

    Two references: the IR value where float64 carries it to `RTOL` (`_ir_reference`), and the
    tree built op by op in SymPy with exact constants, at 60 digits, where a complex value (a
    root of a negative number) must agree too. Left out are points where the tree has no finite
    value or lies on a switching set, and points where a change of every constant by `NUDGE`
    moves the value by more than `CONDITION_LIMIT` (``cos`` of ``x / 1.25e-05``): there the
    oracle's own float64 reading of the constants and a rendering error look alike.

    Args:
        seed (int): The seed of tree and points.
    """
    tree, points = _case(seed)
    latex = render_latex(tree)
    read = _read_back(latex)
    exact, nudged = _direct(tree, scale=sympy.Float(1, DIGITS)), _direct(tree, scale=NUDGE)
    for draws in points:
        point: Point = {
            sympy.Symbol(name): sympy.Float(value, DIGITS) for name, value in draws.items()
        }
        expected, moved = _value(exact, point), _value(nudged, point)
        if expected is None or moved is None:
            continue
        if abs(moved - expected) > CONDITION_LIMIT * abs(expected):
            continue
        got = _value(read, point)
        assert got is not None, (seed, render(tree), latex)
        assert abs(got - expected) <= RTOL * abs(expected), (seed, render(tree), latex)
        ir = _ir_reference(tree, draws)
        if ir is not None:
            assert abs(got - ir) <= RTOL * abs(ir), (seed, render(tree), latex)


def test_the_round_trip_compares_most_points_with_the_ir_value() -> None:
    """The error bound lets most points through, and the trees draw all 17 algebra ops.

    Measured: the bound admits 4246 of the 5000 points on 871 of the 1000 trees, 247 of them with
    a ``where``; the rest has no finite float64 value or cancels. `_check_read_back` leaves out 71
    of the admitted points before it compares (4175 on 857 trees). The floors count admitted
    points and keep the comparison from emptying unseen.
    """
    drawn: set[str] = set()
    points = trees = selecting = 0
    for seed in range(1000):
        tree, draws = _case(seed)
        ops = _ops_of(tree)
        drawn |= ops
        compared = sum(_ir_reference(tree, draw) is not None for draw in draws)
        points += compared
        trees += compared > 0
        selecting += compared > 0 and "where" in ops
    assert drawn == {spec.name for spec in ALGEBRA_OPS}
    assert points >= 4200
    assert trees >= 850
    assert selecting >= 240


@pytest.mark.structural
def test_no_door_parses_latex() -> None:
    r"""No module under src/spectrafit imports a LaTeX parser; the string door refuses LaTeX.

    The string door refuses ``\frac{a}{b}`` at its first character with its syntax error:
    LaTeX input is not native. The other doors are tested
    separately, one each, with the same error.
    """
    imported: set[str] = set()
    for path in (REPO / "src" / "spectrafit").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported.add(node.module)
    assert {name for name in imported if name.startswith(LATEX_PARSERS)} == set()
    with pytest.raises(ExpressionSyntaxError, match=r"unexpected character '\\' at column 1"):
        parse(r"\frac{a}{b}")


LATEX: Final = r"\frac{a}{b}"
"""An example of LaTeX input: pure ASCII, and no expression."""
EMBEDDING: Final = "a*x + b"
"""A valid expression to put a foreign character into."""
REFUSAL: Final = r"unexpected character '\\' at column 1"


def test_the_library_door_refuses_latex() -> None:
    r"""`check_expression` and the step refuse ``\frac{a}{b}`` with the string door's error.

    The step refuses at validation, as it refuses non-ASCII text, so no plan of it exists.
    """
    with pytest.raises(ExpressionSyntaxError, match=REFUSAL):
        check_expression(LATEX)
    with pytest.raises(ValidationError, match=REFUSAL):
        ExpressionCheckStep(expression=LATEX)


def test_the_notebook_door_refuses_latex() -> None:
    r"""`sf.expression_check` refuses ``\frac{a}{b}`` instead of returning a report."""
    with pytest.raises(SpecError, match=REFUSAL):
        sf.expression_check(expression=LATEX)


def test_the_cli_door_refuses_latex(capsys: pytest.CaptureFixture[str]) -> None:
    r"""``sf model expression-check`` exits with the code of the error's class."""
    code = run_cli(app, ["model", "expression-check", "--expression", LATEX])
    captured = capsys.readouterr()
    assert (code, captured.out) == (codes.DATA, "")
    assert "unexpected character" in captured.err


def _no_stored_document(content_id: str) -> BaseModel:
    """Stand in for the store of a recipe read: the refused recipe must name no input.

    Args:
        content_id (str): The content id asked for.

    Raises:
        AssertionError: Always; a read means the step was not refused first.
    """
    message = f"the TOML door read {content_id} although the step must be refused"
    raise AssertionError(message)


def test_the_toml_door_refuses_latex() -> None:
    r"""A recipe TOML whose ``expression_check`` step holds ``\frac{a}{b}`` is refused.

    The TOML literal string keeps the backslash; the refusal is the string door's error, so the
    recipe never reaches its inputs.
    """
    text = (
        "version = 1\n\n[steps.expression_check]\n"
        f"kind = \"expression_check\"\ninputs = []\nexpression = '{LATEX}'\n"
    )
    with pytest.raises(RecipeViewError, match=REFUSAL):
        load_recipe_toml(text, _no_stored_document)


@pytest.fixture
def anyio_backend() -> str:
    """Run the async tests on asyncio only.

    Returns:
        str: The anyio backend name.
    """
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize("tool", ["model_expression_check", "model_expression_check_commit"])
async def test_the_mcp_door_refuses_latex(tool: str, mcp_project: ProjectSession) -> None:
    r"""Both MCP tools of the step return an error result for ``\frac{a}{b}``, with no plan."""
    gate = ApprovalGate(agent_commits=True)
    async with Client(build_server(project=mcp_project, gate=gate), mode="legacy") as client:
        with pytest.raises(ToolError, match="unexpected character"):
            await client.call_tool(tool, {"step": {"expression": LATEX}})
    assert gate.pending_count == 0
    assert mcp_project.operations.entries() == ()


@pytest.mark.parametrize("source", ["a$", "a{b}", "a & b", "x\\y", "a # b", "a ~ b"])
def test_every_character_outside_the_grammar_is_refused(source: str) -> None:
    """A character that no expression uses is refused at its column, never listed as a name."""
    with pytest.raises(ExpressionSyntaxError, match="unexpected character"):
        check_expression(source)


@given(
    character=st.sampled_from("\\{}$&#~@;:?|'\"`[]%"),
    column=st.integers(min_value=0, max_value=len(EMBEDDING)),
)
def test_a_foreign_character_anywhere_is_refused_at_its_column(character: str, column: int) -> None:
    """A character no expression uses is refused where it stands, wherever it is put."""
    source = EMBEDDING[:column] + character + EMBEDDING[column:]
    with pytest.raises(ExpressionSyntaxError, match=f"at column {column + 1}"):
        check_expression(source)
