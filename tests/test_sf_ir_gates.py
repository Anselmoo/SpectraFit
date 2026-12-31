"""The gates of sf-ir, numbered K1 to K7 here and in the names of the tests.

- K1: the string door and the Python door give one hash (the cross-door fuzz).
- K2: reading what the renderer writes gives the same tree and the same text.
- K3: the derivatives agree with central differences and with multi-dual numbers; it has its own
  file, `test_sf_ir_derivatives.py`.
- K4: the op set and the canonicaliser stay small.
- K5: f with its Jacobian costs a bounded multiple of f alone.
- K6: the DAG of f with its Jacobian is at most 20 times the DAG of f.
- K7: the golden vectors hash alike on every platform.

The hashes of K2 and K7 are also checked, by an oracle that shares no code with sf-ir, in
`test_sf_ir_canonical.py`.

For K1 each of the 10 000 shared random trees of `tests/conftest.py` is made canonical and
rendered as string-door text. The same text, with every function written as an `sx` name, is
the Python-door formula: its syntax tree is evaluated with Python's own operators inside
`trace` (an evaluator of the parsed expression, so constants meet as Python floats, exactly as
in a written model function), and both hashes are compared.

Python evaluates a subterm of constants and operators before the tracer sees it. Such a subterm
either fails in Python (division by zero, overflow, a complex, an infinite or a NaN constant, which
the tracer refuses) or yields a float where the string door keeps an unfolded subterm under the
exact folds. Both are the class "Python rejects constant-only subterm", split here into ``rejects``
and ``folds``; the tests prove the class of every mismatch and fail on any other. That class is the
allowed one: the acceptance is parity >= 99 % on the trees without constant-only parts (100 %
measured), with 0 unclassified mismatches, and the raw rate and class counts always reported.
Measured on the seeds 0-9999: 8540 equal (85.40 % raw), 1224 ``folds``, 236 ``rejects``, 0
unclassified.
"""

import ast
import io
import json
import math
import platform
import re
import statistics
import time
import tokenize
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, override

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict
from tests.sf_ir_doors import door_outcome, read_render, refused
from tests.sf_ir_golden import GOLDEN, GoldenEntry

import spectrafit.expr as sx
from spectrafit.fitting._core import kernel_curves, kernel_partials
from spectrafit.model.ir import canonical as canonicaliser
from spectrafit.model.ir import trace as tracing
from spectrafit.model.ir.canonical import canonical
from spectrafit.model.ir.components import kernel_leaf
from spectrafit.model.ir.derivative import derivatives, free_parameters
from spectrafit.model.ir.document import IrDocument, from_document
from spectrafit.model.ir.evaluate import Vector, evaluate
from spectrafit.model.ir.hashing import expression_hash
from spectrafit.model.ir.kernels import KERNELS
from spectrafit.model.ir.nodes import AxisNode, ConstNode, Node, OpNode, ParamNode, apply, const
from spectrafit.model.ir.ops import ALGEBRA_OPS, KERNEL_PARTIAL
from spectrafit.model.ir.text import FUNCTIONS, parse, render
from spectrafit.model.ir.trace import Component, Operand, Traced, TracingError, trace

#: The parameters of the shared random trees.
PARAMETERS: Final = tuple(f"t{index}.{part}" for index in (1, 2) for part in ("a", "w", "k"))

_SF_CALL: Final = re.compile(
    r"\b(" + "|".join(name for name in (*FUNCTIONS, "where") if name in sx.__all__) + r")\("
)
_BINARY: Final[dict[type[ast.operator], Callable[[Operand, Operand], Operand]]] = {
    ast.Add: lambda left, right: left + right,
    ast.Sub: lambda left, right: left - right,
    ast.Mult: lambda left, right: left * right,
    ast.Div: lambda left, right: left / right,
    ast.Pow: lambda left, right: left**right,
}
_COMPARE: Final[dict[type[ast.cmpop], Callable[[Operand, Operand], Traced | bool]]] = {
    ast.Gt: lambda left, right: left > right,
    ast.GtE: lambda left, right: left >= right,
    ast.Lt: lambda left, right: left < right,
    ast.LtE: lambda left, right: left <= right,
}

type Outcome = Literal["equal", "refused", "rejects", "folds", "unclassified"]
"""The class of one tree: equal hashes, the same limit refusal in both doors, or
the reason of a mismatch."""

type Names = dict[str, Traced | Component]
"""The stand-ins of a traced formula by name."""


class Parity(BaseModel):
    """The outcome of every tree, in seed order.

    Attributes:
        outcomes (tuple[Outcome, ...]): One class per tree.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcomes: tuple[Outcome, ...]

    def count(self, outcome: Outcome) -> int:
        """Count the trees of one class.

        Args:
            outcome (Outcome): The class.

        Returns:
            int: The number of trees.
        """
        return self.outcomes.count(outcome)


def _python_text(text: str) -> str:
    """Write the functions of string-door text as `sx` names.

    Args:
        text (str): String-door text.

    Returns:
        str: Python-door text; ``abs`` and ``**`` stay Python's own spellings.
    """
    return _SF_CALL.sub(r"sx.\1(", text)


class ComplexConstantError(ArithmeticError):
    """Python computed a complex constant, which the tracer refuses as it lifts the operand.

    The evaluator stops there instead of handing the complex on; `test_sf_namespace.py`
    shows the tracer's own refusal of a complex constant.
    """


def _operand(value: object) -> Operand:
    """Narrow an evaluated value to an operand.

    Args:
        value (object): The value.

    Returns:
        Operand: The same value.

    Raises:
        ComplexConstantError: The value is a complex number.
    """
    if isinstance(value, complex):
        raise ComplexConstantError(value)
    assert isinstance(value, Traced | float | int)
    return value


def _evaluate(node: ast.expr, names: Names) -> object:
    """Evaluate a parsed Python-door expression with Python's operators and the `sx` functions.

    Args:
        node (ast.expr): The expression.
        names (Names): The stand-ins.

    Returns:
        object: What Python computes.
    """
    if isinstance(node, ast.Constant | ast.Name | ast.Attribute):
        return _leaf(node, names)
    if isinstance(node, ast.UnaryOp):
        operand = _operand(_evaluate(node.operand, names))
        return -operand if isinstance(node.op, ast.USub) else +operand
    if isinstance(node, ast.BinOp):
        left, right = _operand(_evaluate(node.left, names)), _operand(_evaluate(node.right, names))
        return _BINARY[type(node.op)](left, right)
    if isinstance(node, ast.Compare):
        left = _operand(_evaluate(node.left, names))
        return _COMPARE[type(node.ops[0])](left, _operand(_evaluate(node.comparators[0], names)))
    assert isinstance(node, ast.Call)
    function = _evaluate(node.func, names)
    assert callable(function)
    return function(*(_evaluate(argument, names) for argument in node.args))


def _leaf(node: ast.Constant | ast.Name | ast.Attribute, names: Names) -> object:
    """Evaluate a constant, a name or an attribute.

    Args:
        node (ast.Constant | ast.Name | ast.Attribute): The leaf.
        names (Names): The stand-ins.

    Returns:
        object: The constant, ``abs``, `sx`, a stand-in, an `sx` function or a parameter.
    """
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return {"abs": abs, "sx": sx}.get(node.id) or names[node.id]
    return getattr(_evaluate(node.value, names), node.attr)


def _constant_only(node: ast.expr) -> bool:
    """Tell whether a subterm holds only constants, operators, comparisons and ``abs``.

    Args:
        node (ast.expr): The subterm.

    Returns:
        bool: True if Python evaluates it without the tracer.
    """
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp):
        return _constant_only(node.operand)
    if isinstance(node, ast.BinOp):
        return _constant_only(node.left) and _constant_only(node.right)
    if isinstance(node, ast.Compare):
        return _constant_only(node.left) and _constant_only(node.comparators[0])
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id == "abs" and _constant_only(node.args[0])
    return False


def _constant_subterms(tree: ast.expr) -> list[ast.expr]:
    """Find the maximal constant-only subterms that Python evaluates, bare constants aside.

    Args:
        tree (ast.expr): The Python-door expression.

    Returns:
        list[ast.expr]: The subterms.
    """
    found: list[ast.expr] = []
    stack: list[ast.expr] = [tree]
    while stack:
        node = stack.pop()
        if not isinstance(node, ast.Constant) and _constant_only(node):
            found.append(node)
        else:
            stack.extend(
                child for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr)
            )
    return found


def _python_value(node: ast.expr) -> float | bool | None:
    """Evaluate a constant-only subterm as Python does.

    Args:
        node (ast.expr): The subterm.

    Returns:
        float | bool | None: The finite float or, for a comparison, the bool; None where
            Python rejects the subterm.
    """
    try:
        value = _evaluate(node, {})
    except (ZeroDivisionError, OverflowError, ComplexConstantError):
        return None
    if isinstance(value, bool):
        return value
    if not isinstance(value, float | int):
        return None
    return float(value) if math.isfinite(value) else None


class _Fold(ast.NodeTransformer):
    """Replace marked subterms by placeholder names.

    Attributes:
        marks (dict[int, str]): Placeholder names by the `id` of the subterm.
    """

    def __init__(self, marks: dict[int, str]) -> None:
        """Keep the marks.

        Args:
            marks (dict[int, str]): Placeholder names by the `id` of the subterm.
        """
        self.marks = marks

    @override
    def visit(self, node: ast.AST) -> ast.AST:
        """Replace a marked subterm, else visit the children.

        Args:
            node (ast.AST): The node.

        Returns:
            ast.AST: The placeholder or the visited node.
        """
        mark = self.marks.get(id(node))
        return ast.Name(id=mark) if mark is not None else self.generic_visit(node)


def _literal(*, value: float | bool) -> str:
    """Write a Python value as string-door text.

    Args:
        value (float | bool): A float, or the bool of a comparison.

    Returns:
        str: A parenthesised constant, or a comparison of constants with that truth value.
    """
    if isinstance(value, bool):
        return "1.0 > 0.0" if value else "0.0 > 1.0"
    return f"({value!r})"


def _folded_text(tree: ast.Expression, subterms: list[ast.expr], values: list[float | bool]) -> str:
    """Write string-door text with each subterm replaced by the constant Python computed.

    Args:
        tree (ast.Expression): The Python-door expression.
        subterms (list[ast.expr]): The constant-only subterms.
        values (list[float | bool]): Their Python values, in the same order.

    Returns:
        str: The string-door text Python effectively traced.
    """
    marks = {id(node): f"__c{index}" for index, node in enumerate(subterms)}
    text = ast.unparse(_Fold(marks).visit(tree))
    for index, value in enumerate(values):
        text = text.replace(f"__c{index}", _literal(value=value))
    return text.replace("sx.", "")


def _python_door(tree: ast.expr) -> Node:
    """Trace a Python-door expression.

    Args:
        tree (ast.expr): The parsed Python-door expression.

    Returns:
        Node: The canonical traced tree.
    """

    def model(x: Traced, t1: Component, t2: Component) -> Operand:
        return _operand(_evaluate(tree, {"x": x, "t1": t1, "t2": t2}))

    return trace(model, parameters=PARAMETERS)


def _classify(tree: Node) -> Outcome:
    """Compare the two doors on one tree and prove the class of a mismatch.

    Args:
        tree (Node): A canonical tree.

    Returns:
        Outcome: ``equal``, ``rejects``, ``folds`` or ``unclassified``.
    """
    text = render(tree)
    string_hash = door_outcome(read_render, text)
    parsed = ast.parse(_python_text(text), mode="eval")
    subterms = _constant_subterms(parsed.body)
    values = [_python_value(node) for node in subterms]
    try:
        python_hash = door_outcome(_python_door, parsed.body)
    except (TracingError, ZeroDivisionError, OverflowError, ComplexConstantError):
        return "rejects" if None in values else "unclassified"
    if python_hash == string_hash:
        return "refused" if refused(string_hash) else "equal"
    folded = [value for value in values if value is not None]
    if not subterms or len(folded) != len(values):
        return "unclassified"
    refolded = door_outcome(read_render, _folded_text(parsed, subterms, folded))
    return "folds" if refolded == python_hash else "unclassified"


#: The classes of `Outcome`, in report order.
_CLASSES: Final[tuple[Outcome, ...]] = ("equal", "refused", "folds", "rejects", "unclassified")

#: Trees without constant-only parts and within the limits that both doors hash alike.
K1_CLEAN_EQUAL: Final = 5880

#: Raw random trees within the limits, compared by hash in the recording test.
RECORDING_COMPARED: Final = 9516


@pytest.fixture(scope="module")
def parity(sf_ir_canonical_trees: tuple[Node, ...]) -> Parity:
    """Classify every shared random tree once.

    Args:
        sf_ir_canonical_trees (tuple[Node, ...]): The canonical shared trees.

    Returns:
        Parity: The outcomes.
    """
    return Parity(outcomes=tuple(_classify(tree) for tree in sf_ir_canonical_trees))


@pytest.mark.structural
def test_k1_every_door_mismatch_is_a_python_constant_only_subterm(parity: Parity) -> None:
    """No mismatch outside the class "Python rejects constant-only subterm"."""
    unclassified = [
        seed for seed, outcome in enumerate(parity.outcomes) if outcome == "unclassified"
    ]
    assert unclassified == []
    assert len(parity.outcomes) == 10_000
    classes = ("equal", "refused", "rejects", "folds")
    assert sum(parity.count(name) for name in classes) == 10_000


def _report(parity: Parity, clean: int, clean_equal: int) -> str:
    """Write the raw rate and the class counts of one K1 run.

    Args:
        parity (Parity): The outcome of every tree.
        clean (int): The trees without a constant-only subterm.
        clean_equal (int): Of those, the trees with equal hashes.

    Returns:
        str: One line: raw rate, class counts, parity on the trees without constant-only parts.
    """
    total = len(parity.outcomes)
    counts = {name: parity.count(name) for name in _CLASSES}
    return (
        f"K1 raw {counts['equal'] / total:.2%} ({counts['equal']}/{total}); classes {counts}; "
        f"parity without constant-only parts {clean_equal / clean:.2%} ({clean_equal}/{clean})"
    )


@pytest.mark.structural
@pytest.mark.filterwarnings("ignore:record_property is incompatible with junit_family")
def test_k1_door_parity_on_trees_without_constant_only_parts(
    sf_ir_canonical_trees: tuple[Node, ...],
    parity: Parity,
    record_property: Callable[[str, object], None],
) -> None:
    """K1: parity >= 99 % on trees without constant-only parts.

    Constant-only subterms, which Python folds or rejects before the tracer sees them, are the
    allowed classified class; the raw rate and the class counts are reported next to the
    parity, as test properties and in the assertion message. Trees both doors refuse with
    the same limit text are counted apart and leave the parity set; at least
    `K1_CLEAN_EQUAL` trees are compared by hash.
    """
    clean_outcomes = [
        outcome
        for tree, outcome in zip(sf_ir_canonical_trees, parity.outcomes, strict=True)
        if outcome != "refused"
        and not _constant_subterms(ast.parse(_python_text(render(tree)), mode="eval").body)
    ]
    clean_equal = clean_outcomes.count("equal")
    report = _report(parity, len(clean_outcomes), clean_equal)
    print(report)  # noqa: T201  # the raw rate and class counts are always reported
    for name in _CLASSES:
        record_property(f"k1_{name}", parity.count(name))
    record_property("k1_clean_trees", len(clean_outcomes))
    record_property("k1_clean_equal", clean_equal)
    assert parity.count("unclassified") == 0, report
    assert len(clean_outcomes) > 5_000, report
    assert clean_equal >= K1_CLEAN_EQUAL, report
    assert clean_equal / len(clean_outcomes) >= 0.99, report


def _spelled(node: Node) -> str:
    """Write a tree as nested calls of the tracer's functions: no operator, so no folding.

    Args:
        node (Node): A raw tree.

    Returns:
        str: The nested calls.
    """
    if isinstance(node, ConstNode):
        return repr(node.value)
    if isinstance(node, AxisNode | ParamNode):
        return node.name
    assert isinstance(node, OpNode)
    name = {"abs": "absolute", "pow": "power"}.get(node.op, node.op)
    first, *rest = (_spelled(arg) for arg in node.args)
    if node.op in {"add", "multiply"}:
        for argument in rest:
            first = f"{name}({first}, {argument})"
        return first
    return f"{name}({', '.join((first, *rest))})"


def _call(node: ast.expr, names: Names) -> object:
    """Evaluate a nested call of the tracer's functions.

    Args:
        node (ast.expr): The call, a name, a parameter or a constant.
        names (Names): The stand-ins.

    Returns:
        object: The traced value or the constant.
    """
    if isinstance(node, ast.Constant | ast.UnaryOp):
        return ast.literal_eval(node)
    if isinstance(node, ast.Name):
        return names[node.id]
    if isinstance(node, ast.Attribute):
        return getattr(_call(node.value, names), node.attr)
    assert isinstance(node, ast.Call)
    assert isinstance(node.func, ast.Name)
    function = getattr(tracing, node.func.id)
    assert callable(function)
    return function(*(_call(argument, names) for argument in node.args))


def _spelled_model(call: ast.expr) -> Callable[[Traced, Component, Component], Operand]:
    """Return the model function of one nested call.

    Args:
        call (ast.expr): The parsed nested call.

    Returns:
        Callable[[Traced, Component, Component], Operand]: The model.
    """

    def model(x: Traced, t1: Component, t2: Component) -> Operand:
        return _operand(_call(call, {"x": x, "t1": t1, "t2": t2}))

    return model


def _traced(model: Callable[[Traced, Component, Component], Operand]) -> Node:
    """Trace a spelled model with the shared parameters.

    Args:
        model (Callable[[Traced, Component, Component], Operand]): The model of ``x``, ``t1``
            and ``t2``.

    Returns:
        Node: The canonical traced tree.
    """
    return trace(model, parameters=PARAMETERS)


@pytest.mark.structural
def test_recording_and_one_canonical_pass_reproduce_the_string_door_hash(
    sf_ir_trees: tuple[Node, ...],
) -> None:
    """Spelled without operators, every raw tree traces to the string-door hash: 100 %.

    A tree over an input limit is refused by both doors with the same text; the others,
    `RECORDING_COMPARED` of them, are compared by hash.
    """
    compared = 0
    for seed, tree in enumerate(sf_ir_trees):
        model = _spelled_model(ast.parse(_spelled(tree), mode="eval").body)
        traced = door_outcome(_traced, model)
        string = door_outcome(read_render, render(tree))
        assert traced == string, seed
        compared += not refused(string)
    assert compared == RECORDING_COMPARED


def test_k2_the_round_trip_and_the_renderer_are_fixed_on_every_tree(
    sf_ir_canonical_trees: tuple[Node, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """K2: ``canon(parse(render(n))) == n`` and ``render`` of it is the same text, 10^4 of 10^4.

    The exponent limit refuses 482 of the trees as input. It is lifted here, since
    the check is for every tree: the grammar and the canonical form must hold beyond it too.
    `test_sf_ir_canonical.py` keeps the limit and compares the refusals.
    """

    def any_exponent(_exponent: float) -> bool:
        return True

    monkeypatch.setattr("spectrafit.model.ir.limits._within", any_exponent)
    broken: list[int] = []
    for seed, tree in enumerate(sf_ir_canonical_trees):
        text = render(tree)
        read = canonical(read_render(text))
        if read.key != tree.key or render(read) != text:
            broken.append(seed)
    assert len(sf_ir_canonical_trees) == 10_000
    assert broken == []


#: K4: the most ops, and the most lines of code of the canonicaliser.
K4_OPS: Final = 40
K4_LINES: Final = 400


def code_lines(source: str) -> int:
    """Count the lines of code: lines with a token, without comments and docstrings.

    Args:
        source (str): Python source.

    Returns:
        int: The count; a statement over several lines counts each of them.
    """
    layout = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT}
    rows: set[int] = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type not in layout | {tokenize.ENDMARKER}:
            rows.update(range(token.start[0], token.end[0] + 1))
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef):
            continue
        if ast.get_docstring(node) is not None:
            docstring = node.body[0]
            assert docstring.end_lineno is not None
            rows.difference_update(range(docstring.lineno, docstring.end_lineno + 1))
    return len(rows)


@pytest.mark.structural
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("", 0),
        ("# note\n\n", 0),
        ('"""Doc.\n\nMore.\n"""\nx = 1  # note\n', 1),
        ('def f():\n    """Doc."""\n    return (\n        1\n    )\n', 4),
        ('x = """a\nb"""\n', 2),
    ],
)
def test_the_code_lines_leave_out_blanks_comments_and_docstrings(
    source: str, expected: int
) -> None:
    assert code_lines(source) == expected


@pytest.mark.structural
def test_k4_the_op_set_and_the_canonicaliser_stay_small() -> None:
    """K4: at most 40 ops and at most 400 lines of code in `spectrafit.model.ir.canonical`.

    The ops are the algebra and ``kernel_partial``, 18 in all; the kernel names of the component
    table do not count. The canonicaliser is that one module: it holds every rewrite
    rule.
    """
    assert len(ALGEBRA_OPS) + len([KERNEL_PARTIAL]) <= K4_OPS
    source = Path(canonicaliser.__file__).read_text(encoding="utf-8")
    assert 0 < code_lines(source) <= K4_LINES


#: K5: the points, the timed runs and the Voigt peaks of the timed model.
K5_POINTS: Final = 10_000
K5_RUNS: Final = 20
K5_PEAKS: Final = 10
#: The allowed cost of one active parameter, in units of one evaluation of ``f``.
K5_PER_PARAMETER: Final = 0.5


def _voigt_model() -> tuple[Node, dict[str, float]]:
    """Build ten Voigt peaks on a linear background and values for its 42 parameters.

    Returns:
        tuple[Node, dict[str, float]]: The canonical sum of the kernel leaves and the values.
    """
    peaks = [kernel_leaf(f"p{index}", "true_voigt") for index in range(K5_PEAKS)]
    background = kernel_leaf("bg", "linear")
    model = canonical(apply("add", *peaks, background))
    rng = np.random.default_rng(9)
    values = {name: float(rng.uniform(0.5, 1.5)) for name in free_parameters(model)}
    for index, peak in enumerate(peaks):
        center = peak.args[2]
        assert isinstance(center, ParamNode)
        values[center.name] = 5.0 + 10.0 * index
    return model, values


def _with_partials(model: Node) -> tuple[Node, int]:
    """Join f and every partial derivative in one DAG.

    Args:
        model (Node): The expression.

    Returns:
        tuple[Node, int]: The sum of f and its partials, whose evaluation computes f and every
            column of J once each, and the number of partials. The sum itself adds one
            addition per column, so its time is an upper bound of the time of f and J.
    """
    result = derivatives(model)
    return apply("add", result.function, *result.partials.values()), len(result.partials)


def test_k5_f_and_its_jacobian_take_one_call_of_core_each() -> None:
    """The timed DAG of K5 holds f and all 42 columns, from one curve and one Jacobian call."""
    model, values = _voigt_model()
    joined, active = _with_partials(model)
    x = np.linspace(0.0, 100.0, 101)
    calls: list[str] = []
    leaves: list[OpNode] = []

    def curves(
        kernels: tuple[OpNode, ...], points: Vector, given: Mapping[str, float]
    ) -> Mapping[str, Vector]:
        calls.append("curves")
        leaves.extend(kernels)
        return kernel_curves(kernels, points, given)

    def partials(
        kernels: tuple[OpNode, ...], points: Vector, given: Mapping[str, float]
    ) -> Mapping[str, Vector]:
        calls.append("partials")
        return kernel_partials(kernels, points, given)

    got = evaluate(joined, axes={"x": x}, values=values, kernels=curves, partials=partials)
    assert calls == ["curves", "partials"]
    assert active == 4 * K5_PEAKS + 2
    assert len(leaves) == K5_PEAKS + 1
    f = sum(kernel_curves(tuple(leaves), x, values).values())
    columns = [m.sum(axis=1) for m in kernel_partials(tuple(leaves), x, values).values()]
    np.testing.assert_allclose(got, f + np.sum(columns, axis=0), rtol=1e-10, atol=1e-10)


def _median_seconds(runs: Sequence[Callable[[], Vector]], repeats: int) -> list[float]:
    """Time several calls in turn, so that a slow moment of the machine meets all of them.

    Args:
        runs (Sequence[Callable[[], Vector]]): The calls; each runs once untimed first.
        repeats (int): The timed runs of each.

    Returns:
        list[float]: The median seconds of each call.
    """
    for run in runs:
        run()
    seconds: list[list[float]] = [[] for _ in runs]
    for _ in range(repeats):
        for run, taken in zip(runs, seconds, strict=True):
            start = time.perf_counter()
            run()
            taken.append(time.perf_counter() - start)
    return [statistics.median(taken) for taken in seconds]


@pytest.mark.nightly
@pytest.mark.filterwarnings("ignore:record_property is incompatible with junit_family")
def test_k5_jacobian_cost(record_property: Callable[[str, object], None]) -> None:
    r"""K5: :math:`t(f + J) / t(f) \le 1 + 0.5\,p` for ten Voigts and a line on 10^4 points.

    With :math:`p = 42` active parameters the bound is 22. f takes 11 curves; f and J take the
    same 11 curves, 11 kernel Jacobians and 42 additions, so the bound is met while one kernel
    Jacobian (four columns that share one Faddeeva value) costs less than about 21 curves.
    """
    model, values = _voigt_model()
    joined, active = _with_partials(model)
    axes = {"x": np.linspace(0.0, 100.0, K5_POINTS)}

    def value() -> Vector:
        return evaluate(model, axes=axes, values=values, kernels=kernel_curves)

    def value_and_jacobian() -> Vector:
        return evaluate(
            joined, axes=axes, values=values, kernels=kernel_curves, partials=kernel_partials
        )

    f, both = _median_seconds((value, value_and_jacobian), K5_RUNS)
    bound = 1.0 + K5_PER_PARAMETER * active
    record_property("k5_ratio", both / f)
    record_property("k5_bound", bound)
    assert active == 42
    assert both / f <= bound, f"t(f) {f:.3g} s, t(f + J) {both:.3g} s, ratio {both / f:.2f}"


#: K6: the parameters of a composite model and the largest growth of its DAG.
K6_PARAMETERS: Final = 40
K6_GROWTH: Final = 20.0

#: Formulas of one component over the id ``{0}``, with their number of parameters: a Gaussian, a
#: Lorentzian, an edge with a decaying shoulder, and a peak switched on at its onset.
K6_WRITTEN: Final[tuple[tuple[str, int], ...]] = (
    ("{0}.a * exp(-(x - {0}.c) ** 2 / (2 * {0}.w ** 2))", 3),
    ("{0}.a / (1 + ((x - {0}.c) / {0}.w) ** 2)", 3),
    (
        "{0}.a * (1 + erf((x - {0}.c) / {0}.w)) / 2 + {0}.b * exp(-abs(x - {0}.c) / {0}.d)",
        5,
    ),
    ("where(x > {0}.c, {0}.a * sqrt(abs(x - {0}.c)) * exp(-x / {0}.w), 0)", 3),
)

#: The kernels a composite can hold: core has no Jacobian for ``exp_gaussian`` only, which the
#: size of the DAG does not depend on.
K6_KERNELS: Final[Mapping[str, int]] = {spec.kind: len(spec.parameters) for spec in KERNELS}


def dag_size(roots: Sequence[Node]) -> int:
    """Count the distinct nodes of a DAG.

    Args:
        roots (Sequence[Node]): Its outputs.

    Returns:
        int: The number of distinct Merkle keys.
    """
    seen: set[str] = set()
    stack = list(roots)
    while stack:
        node = stack.pop()
        if node.key not in seen:
            seen.add(node.key)
            if isinstance(node, OpNode):
                stack.extend(node.args)
    return len(seen)


def test_the_dag_size_counts_a_shared_subterm_once() -> None:
    x = AxisNode(name="x")
    assert dag_size([x]) == 1
    assert dag_size([apply("add", apply("exp", x), apply("exp", x)), apply("exp", x)]) == 3


def _growth(model: Node) -> float:
    """Return DAG(f + J) / DAG(f) of a model of `K6_PARAMETERS` parameters.

    Args:
        model (Node): The model.

    Returns:
        float: The ratio of the node counts.
    """
    result = derivatives(model)
    assert len(result.partials) == K6_PARAMETERS
    return dag_size([result.function, *result.partials.values()]) / dag_size([model])


def _filled(terms: list[Node], parameters: int) -> Node:
    """Sum components, with constants for the parameters that are missing to `K6_PARAMETERS`.

    Args:
        terms (list[Node]): The components.
        parameters (int): Their number of parameters.

    Returns:
        Node: The canonical sum.
    """
    filling = [kernel_leaf(f"fill{i}", "constant") for i in range(K6_PARAMETERS - parameters)]
    return canonical(apply("add", *terms, *filling))


@settings(deadline=None)
@given(
    choices=st.lists(
        st.one_of(st.sampled_from(sorted(K6_KERNELS)), st.sampled_from(K6_WRITTEN)),
        min_size=2,
        max_size=K6_PARAMETERS,
    ),
    envelope=st.booleans(),
)
def test_k6_the_jacobian_dag_of_a_composite_stays_small(
    choices: list[str | tuple[str, int]], *, envelope: bool
) -> None:
    """K6: DAG(f + J) / DAG(f) <= 20 on composite models with 40 parameters.

    A composite is a sum of kernel components and components written as formulas, or the product
    of two such sums (an envelope over a spectrum), filled up to 40 parameters.

    For a sum of n kernels f has n + 42 nodes (the sum, the leaves, 40 parameters, the axis)
    and J adds 40 ``kernel_partial`` nodes and at most 7 index constants, so the ratio is below
    2.2. A written component adds per parameter at most the derivatives of its own nodes, and
    the product at most two nodes per column, so 20 is met with a wide margin.
    """
    terms: list[Node] = []
    used = 0
    for index, choice in enumerate(choices):
        size = K6_KERNELS[choice] if isinstance(choice, str) else choice[1]
        if used + size > K6_PARAMETERS:
            break
        name = f"c{index}"
        terms.append(
            kernel_leaf(name, choice) if isinstance(choice, str) else parse(choice[0].format(name))
        )
        used += size
    model = _filled(terms, used)
    if envelope and isinstance(model, OpNode):
        half = len(model.args) // 2
        parts = [apply("add", const(1.0), *part) for part in (model.args[:half], model.args[half:])]
        model = canonical(apply("multiply", *parts))
    assert _growth(model) <= K6_GROWTH


@pytest.mark.filterwarnings("ignore:record_property is incompatible with junit_family")
def test_k7_the_golden_vectors_hash_alike_on_this_platform(
    record_property: Callable[[str, object], None],
) -> None:
    """K7: every stored vector hashes to its stored value, whatever platform runs this test.

    The stored file is the common reference, so equality on Linux and on macOS is equality
    between them; the test properties name the platform of a run. Each formula is hashed as
    the string door reads it and each document as it is loaded.
    """
    record_property("k7_platform", f"{platform.system()}-{platform.machine()}")
    entries = [
        GoldenEntry.model_validate(entry)
        for entry in json.loads(GOLDEN.read_text(encoding="utf-8"))["entries"]
    ]
    assert len(entries) >= 31
    for entry in entries:
        (root,) = from_document(IrDocument.model_validate(entry.document)).values()
        assert expression_hash(root) == entry.hash, entry.name
        if entry.formula is not None:
            assert expression_hash(parse(entry.formula)) == entry.hash, entry.name
