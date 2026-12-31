"""Canonical form keeps values and ignores term order (exact folds only).

These tests guard against folds that change values (an underflowing product folded to 0, an
absorbed ``1`` in ``1e17 + 1 - 1e17``) and against hashes that depend on the text order of a sum.
These tests evaluate trees numerically and write their text in shuffled order.

The evaluator `evaluate` is exact on the ring part of an expression: ``add``, ``subtract``,
``multiply`` and ``negative`` combine exact rationals, ``where`` passes its selected value on
and ``pow(a, 1)`` is ``a``. Every other op rounds its operands to float64 and runs numpy (or
`math.erf`). In this reading associativity and commutativity hold exactly, so rule 2's
reordering is value-neutral, and every other canonical rule must be too: a fold that rounds,
overflows or underflows changes the value. A plain float evaluator cannot test exact equality
here: rule 2 reorders rounding by design. Zeros carry no sign, since the IR
stores ``-0.0`` as ``0.0``; so a division by zero and a zero base with a
negative exponent, where IEEE-754 would read that sign, evaluate to NaN.
"""

import math
from collections.abc import Callable, Mapping
from fractions import Fraction
from typing import Final

import numpy as np
import pytest
from tests.sf_ir_doors import checked, door_outcome, refused

from spectrafit.model.ir.canonical import canonical
from spectrafit.model.ir.hashing import expression_hash
from spectrafit.model.ir.nodes import ConstNode, Node, OpNode, ParamNode
from spectrafit.model.ir.text import parse, render

type Value = Fraction | float
"""An exact finite value, or a float that is infinite or NaN."""

#: Points per tree; each sets the axis ``x`` and every parameter of the shared generator.
POINTS_PER_TREE: Final = 2

_NAMES: Final = ("x", *(f"t{index}.{part}" for index in (1, 2) for part in ("a", "w", "k")))

_FLOAT_OPS: Final[dict[str, Callable[[float], float]]] = {
    "exp": np.exp,
    "log": np.log,
    "sin": np.sin,
    "cos": np.cos,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "sign": np.sign,
    "erf": math.erf,
}


def _as_float(value: Value) -> float:
    """Round a value to float64; an exact value too large for a float becomes infinite.

    Returns:
        float: The float.
    """
    if isinstance(value, float):
        return value
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _as_value(result: float) -> Value:
    """Read a float result back: finite as an exact rational, else as it is.

    Returns:
        Value: The value.
    """
    return Fraction(float(result)) if math.isfinite(result) else float(result)


def _sum(values: list[Value]) -> Value:
    """Add exactly; infinite or NaN terms follow IEEE-754.

    Returns:
        Value: The sum.
    """
    special = [value for value in values if isinstance(value, float)]
    if special:
        return sum(special, 0.0)
    return sum(values, Fraction(0))


def _product(values: list[Value]) -> Value:
    """Multiply exactly; an infinite or NaN factor follows IEEE-754.

    Returns:
        Value: The product.
    """
    special = [value for value in values if isinstance(value, float)]
    if not special:
        return math.prod(values, start=Fraction(1))
    if any(math.isnan(value) for value in special) or any(value == 0 for value in values):
        return math.nan
    negative = sum(1 for value in values if value < 0) % 2
    return -math.inf if negative else math.inf


def _rounded_op(node: OpNode, args: list[Value]) -> Value:
    """Evaluate a non-ring op on float64 operands.

    Returns:
        Value: The result.
    """
    floats = [_as_float(arg) for arg in args]
    with np.errstate(all="ignore"):
        if node.op == "divide":
            top, bottom = floats
            return math.nan if bottom == 0 else _as_value(np.divide(top, bottom))
        if node.op == "pow":
            base, exponent = floats
            if base == 0 and exponent < 0:
                return math.nan
            return _as_value(np.power(base, exponent))
        return _as_value(_FLOAT_OPS[node.op](floats[0]))


_RING: Final[dict[str, Callable[[list[Value]], Value]]] = {
    "add": _sum,
    "subtract": lambda args: _sum([args[0], -args[1]]),
    "multiply": _product,
    "negative": lambda args: -args[0],
    "greater": lambda _: Fraction(0),
    "greater_equal": lambda _: Fraction(0),
}


def _op_value(node: OpNode, args: list[Value]) -> Value:
    """Evaluate one op from the values of its operands.

    Returns:
        Value: The result; a comparison yields 0, ``where`` reads its operands itself.
    """
    ring = _RING.get(node.op)
    if ring is not None:
        return ring(args)
    if node.op == "pow" and args[1] == 1:
        return args[0]
    return _rounded_op(node, args)


def _where(node: OpNode, values: Mapping[str, Value]) -> Value:
    """Select the branch of ``where`` by its comparison; NaN compares false.

    Returns:
        Value: The selected value.
    """
    condition, branch, other = node.args
    assert isinstance(condition, OpNode)
    left, right = (values[arg.key] for arg in condition.args)
    holds = left > right if condition.op == "greater" else left >= right
    return values[branch.key] if holds else values[other.key]


def evaluate(root: Node, point: Mapping[str, float]) -> float:
    """Evaluate an algebra tree at one point, exactly on its ring part (module docstring).

    Args:
        root (Node): The tree; kernel leaves are not supported.
        point (Mapping[str, float]): A value per axis and parameter name.

    Returns:
        float: The value, rounded once to float64.
    """
    values: dict[str, Value] = {}
    stack: list[tuple[Node, bool]] = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if node.key in values:
            continue
        if isinstance(node, ConstNode):
            values[node.key] = Fraction(node.value)
        elif not isinstance(node, OpNode):
            values[node.key] = Fraction(point[node.name])
        elif not ready:
            stack.append((node, True))
            stack.extend((arg, False) for arg in node.args)
        elif node.op == "where":
            values[node.key] = _where(node, values)
        else:
            values[node.key] = _op_value(node, [values[arg.key] for arg in node.args])
    return _as_float(values[root.key])


def _points(seed: int) -> list[dict[str, float]]:
    """Draw the evaluation points of one seed: magnitudes 1e-3 to 1e3, sometimes zero.

    Returns:
        list[dict[str, float]]: `POINTS_PER_TREE` points.
    """
    rng = np.random.default_rng(seed)
    points: list[dict[str, float]] = []
    for _ in range(POINTS_PER_TREE):
        draws = rng.normal(size=len(_NAMES)) * 10.0 ** rng.uniform(-3.0, 3.0, size=len(_NAMES))
        zeros = rng.random(size=len(_NAMES)) < 0.1
        points.append(
            {
                name: 0.0 if zero else float(draw)
                for name, draw, zero in zip(_NAMES, draws, zeros, strict=True)
            }
        )
    return points


def _same(left: float, right: float) -> bool:
    """Tell whether two values are equal, NaN equal to NaN and zeros equal.

    Returns:
        bool: True if equal.
    """
    return (math.isnan(left) and math.isnan(right)) or left == right


def test_canon_keeps_the_value_of_every_random_tree(
    sf_ir_trees: tuple[Node, ...], sf_ir_canonical_trees: tuple[Node, ...]
) -> None:
    """``evaluate(canon(t)) == evaluate(t)`` exactly at 2 points for each of the 10^4 trees.

    NaN and infinite results are compared as such and counted, so the check also shows that
    the generator reaches them.
    """
    changed: list[tuple[int, float, float]] = []
    nan = infinite = finite = 0
    for seed, (tree, canon) in enumerate(zip(sf_ir_trees, sf_ir_canonical_trees, strict=True)):
        for point in _points(seed):
            raw, rewritten = evaluate(tree, point), evaluate(canon, point)
            if not _same(raw, rewritten):
                changed.append((seed, raw, rewritten))
            nan += math.isnan(raw)
            infinite += math.isinf(raw)
            finite += math.isfinite(raw)
    assert changed == []
    assert nan + infinite + finite == 2 * len(sf_ir_trees) == 20_000
    assert min(nan, infinite) > 100
    assert finite > 10_000


_INFIX: Final = {"subtract": "-", "divide": "/", "pow": "**", "greater": ">", "greater_equal": ">="}


def _source(node: Node, rng: np.random.Generator) -> str:
    """Write a raw tree as fully parenthesised text, ``add``/``multiply`` operands shuffled.

    Returns:
        str: Text the string door reads back to the same expression up to operand order.
    """
    if isinstance(node, ConstNode):
        return f"({node.value!r})"
    if not isinstance(node, OpNode):
        return node.name
    args = [_source(arg, rng) for arg in node.args]
    if node.op in {"add", "multiply"}:
        rng.shuffle(args)
        return "(" + (" + " if node.op == "add" else " * ").join(args) + ")"
    if node.op == "where":
        return f"where({args[0][1:-1]}, {args[1]}, {args[2]})"
    if node.op == "negative":
        return f"(-{args[0]})"
    symbol = _INFIX.get(node.op)
    return f"{node.op}({args[0]})" if symbol is None else f"({args[0]} {symbol} {args[1]})"


def test_shuffled_terms_in_the_text_keep_the_hash(sf_ir_trees: tuple[Node, ...]) -> None:
    """Shuffling the operands of every ``add``/``multiply`` in the source text keeps the hash.

    A tree over an input limit is refused with the same text, shuffled or not; the
    refused trees are counted apart and the others compared by hash.
    """
    pairs = [
        (
            door_outcome(parse, _source(tree, np.random.default_rng(seed))),
            door_outcome(checked, tree),
        )
        for seed, tree in enumerate(sf_ir_trees)
    ]
    assert len(pairs) == 10_000
    assert [seed for seed, (read, own) in enumerate(pairs) if read != own] == []
    assert sum(1 for _, own in pairs if not refused(own)) == SHUFFLE_COMPARED


#: The raw random trees within the input limits, compared by hash after the shuffle.
SHUFFLE_COMPARED: Final = 9516


def _hash(source: str) -> str:
    return expression_hash(parse(source))


def _value(source: str, **point: float) -> float:
    return evaluate(canonical(parse(source)), {"x": 1.0} | point)


def test_an_underflowing_product_is_not_folded_to_zero() -> None:
    source = "x * 1e-200 * 1e-200 * 1e200 * 1e200"
    assert _hash(source) != _hash("x * 0")
    assert _value(source) == evaluate(parse(source), {"x": 1.0})
    assert math.isclose(_value(source), 1.0, rel_tol=1e-15)


def test_an_absorbed_term_is_not_lost() -> None:
    assert _hash("x + 1e17 + 1 - 1e17") != _hash("x")
    assert _hash("x + 1e17 + 1 - 1e17") == _hash("x + 1")
    assert _value("x + 1e17 + 1 - 1e17") == 2.0


def test_sum_order_does_not_change_the_hash() -> None:
    assert _hash("x + 0.3 + 0.2 + 0.1") == _hash("x + 0.1 + 0.2 + 0.3")
    assert _hash("x + 0.3 + 0.2 + 0.1") == _hash("0.2 + (x + 0.1) + 0.3")


@pytest.mark.parametrize("source", ["x * 1e308 * 10 * 10", "1e308 * x * 10", "1e308 * 10 * 10"])
def test_an_overflowing_product_round_trips(source: str) -> None:
    canon = canonical(parse(source))
    assert canonical(parse(render(canon))).key == canon.key
    assert not isinstance(canon, ConstNode)
    assert math.isinf(evaluate(canon, {"x": 1.0}))


def test_the_evaluator_reads_parameters_and_follows_ieee_at_the_edges() -> None:
    point = {"x": 2.0, "a.b": -3.0}
    assert evaluate(parse("x * a.b - x / 4"), point) == -6.5
    assert evaluate(ParamNode(name="a.b"), point) == -3.0
    assert math.isnan(evaluate(parse("1 / (x - 2)"), point))
    assert math.isnan(evaluate(parse("(x - 2) ** -1"), point))
    assert evaluate(parse("exp(1000) * -2"), point) == -math.inf
    assert math.isnan(evaluate(parse("exp(1000) * (x - 2)"), point))
    assert math.isnan(evaluate(parse("exp(1000) - exp(1000)"), point))
    assert evaluate(parse("1e308 * 10 + x"), point) == math.inf
    assert evaluate(parse("where(x >= 2, x, a.b) + where(x > 2, x, a.b)"), point) == -1.0
