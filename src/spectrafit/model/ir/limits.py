"""The resource limits of an expression, the same in every door.

These limits bound what an expression may cost before anything folds or evaluates it:

- `MAX_CHARACTERS` characters of user text, for the doors that read text: the string door
  `spectrafit.model.ir.text.parse` and the step ``expression_check`` of the CLI, MCP and
  notebook doors. Text that `render` wrote is read back without it.
- `MAX_DEPTH` levels of depth, counted so that the canonical form never has more levels than
  the tree it comes from. A leaf has depth 1 and an op one more than its deepest operand,
  except that a sign (``negative``) adds no level, since the canonical form moves signs out
  of products and quotients, and a sum or product chain is one level, as the canonical form
  flattens it (`spectrafit.model.ir.canonical.CHAINS`): the operands of nested ``add``, of
  ``subtract``'s left side and of nested ``multiply`` count as operands of the outer node. So
  ``exp(exp(x))`` has depth 3, and a sum of 100 peaks has depth 3 however it is bracketed.
  Parentheses make no node and no level.
- `MAX_NODES` DAG nodes: distinct Merkle keys, so a subtree used twice counts once. The
  canonical form flattens each sum or product chain into its terms, a shared subtree once per
  use, so the terms of one flattened chain are bounded by `MAX_NODES` too: ``s = s + s``
  twenty times holds 21 nodes but 2^20 terms. The node count bounds the expression as
  written; a stored canonical form, which may hold more, is read back without it.
- `MAX_EXPANSION` terms in all flattened chains together, so that many sums which each repeat
  the same long one are refused too. Both counts include constants that fold, and one refusal
  text names both, so it does not depend on which chain the check reaches first.
- `MAX_EXPONENT` for the absolute value of a constant exponent of ``pow``: an exponent with no
  axis, parameter or kernel leaf, such as ``-101``, ``10 * 20`` or ``2 ** 3``. It is valued
  bottom-up in float64, before any power of two constants folds and again on the folded form,
  and refused if the value is above the bound or not finite. A sum or product is valued over
  its flattened terms exactly and rounded once; it is also valued as the evaluator does it,
  operand by operand, so an exponent that overflows there is refused as well. Any other op
  follows `spectrafit.model.ir.evaluate.constant_op`; a ``where`` whose condition is constant
  has the value of the branch it selects.

`check_length` and `check_tree` raise `ExpressionLimitError` with a text that names the limit,
its value and the measured value, and nothing that depends on the door, so each door refuses
with the same text, before any evaluation of the model. The terms and the exponents are judged
on the canonical form, which `check_tree` builds under these limits and returns: it is the form
a project stores, so an accepted expression always loads again. The reverse does not hold: terms
are counted for every chain as written and before constants fold, and exponents also before
powers of constants fold, so a contrived expression whose stored form is small can be refused.

Examples:
    >>> from spectrafit.model.ir.text import parse
    >>> check_tree(parse("exp(exp(x))")).op
    'exp'
    >>> try:
    ...     parse("x ** 101")
    ... except ExpressionLimitError as error:
    ...     print(error.limit, error.value, error.bound)
    exponent 101.0 100
"""

import math
from collections.abc import Callable
from typing import Final, Literal, Self, assert_never, override

from pydantic import BaseModel, ConfigDict

from spectrafit.errors import SpectraFitError
from spectrafit.model.ir.canonical import CHAINS, flat_size, rewrite, written_terms
from spectrafit.model.ir.evaluate import constant_op
from spectrafit.model.ir.nodes import ConstNode, Node, OpNode, apply

#: The longest expression text, in characters.
MAX_CHARACTERS: Final = 2000

#: The deepest expression, in levels as the module docstring counts them.
MAX_DEPTH: Final = 64

#: The most distinct nodes an expression may hold, and the most terms of one flattened chain.
MAX_NODES: Final = 10_000

#: The most terms all sums and products of the canonical form may have together, so a chain
#: that many others extend is not copied without end.
MAX_EXPANSION: Final = 100_000

#: The largest absolute value of a constant exponent of ``pow``.
MAX_EXPONENT: Final = 100

type _ChainValue = Callable[..., float]
"""Values ``add`` or ``multiply``, named first, over its constant operands."""

type LimitKind = Literal["characters", "depth", "nodes", "terms", "exponent"]
"""Which limit an expression broke; ``terms`` bounds one flattened chain and all together."""

#: How far the evaluator's rounding may take an exponent of exactly the bound past it.
_ROUNDING: Final = 1.0 + 1e-9

_SIMPLIFY: Final = "simplify the expression or split it into components"


class ExpressionLimitError(SpectraFitError, ValueError):
    """An expression is larger, deeper or has a larger constant exponent than its limit allows.

    Attributes:
        limit (LimitKind): Which limit was broken.
        value (float): The measured value: characters, depth, nodes or the exponent; for
            ``terms`` the bound plus one, where the count stops.
        bound (int): The limit.
    """

    def __init__(self, limit: LimitKind, value: float, bound: int) -> None:
        """Build the message that names the limit, its bound and the measured value.

        Args:
            limit (LimitKind): Which limit was broken.
            value (float): The measured value.
            bound (int): The limit.
        """
        next_step = _SIMPLIFY
        match limit:
            case "characters":
                problem = f"the expression has {value:.0f} characters, above the {limit} limit"
            case "depth":
                problem = f"the expression has depth {value:.0f}, above the {limit} limit"
            case "nodes":
                problem = f"the expression has {value:.0f} DAG nodes, above the {limit} limit"
            case "terms":
                problem = (
                    "the sums and products of the expression have too many terms once flattened: "
                    f"above {MAX_EXPANSION} together or, in one of them, above the {limit} limit"
                )
            case "exponent":
                problem = f"pow has the constant exponent {value!r}, above the {limit} limit"
                next_step = f"use a finite constant exponent of absolute value at most {bound}"
            case _:
                assert_never(limit)
        problem = f"{problem} of {bound}"
        super().__init__(problem, next_step)
        self.limit: LimitKind = limit
        self.value: float = value
        self.bound: int = bound

    @override
    def __reduce__(self) -> tuple[type[Self], tuple[LimitKind, float, int]]:
        """Pickle by the limit, value and bound, which rebuild the same message.

        Returns:
            tuple[type[Self], tuple[LimitKind, float, int]]: The class and its arguments.
        """
        return type(self), (self.limit, self.value, self.bound)


def check_length(source: str) -> str:
    """Refuse an expression text longer than `MAX_CHARACTERS`.

    Args:
        source (str): The expression text.

    Returns:
        str: The text, unchanged.

    Raises:
        ExpressionLimitError: The text has more than `MAX_CHARACTERS` characters.
    """
    if len(source) > MAX_CHARACTERS:
        raise ExpressionLimitError(limit="characters", value=len(source), bound=MAX_CHARACTERS)
    return source


def check_tree(root: Node, *, as_written: bool = True) -> Node:
    """Return the canonical form of a tree, or refuse a tree that breaks a limit.

    The shape of the tree as written is measured first, in one walk with an explicit stack that
    visits each distinct node once, so a shared subtree costs one visit and no tree reaches
    Python's recursion limit. The canonical form of a tree within the node, terms and depth
    limits is then built under a budget (`_bounded`): it merges terms the tree as written keeps
    apart, such as a sum behind two signs or behind ``** 1``, so the terms and the exponents are
    judged on the form that is stored. Building it again from itself needs no more budget, so a
    document stored from an accepted tree always loads.

    The node limit bounds the expression as written. Its canonical form may hold more nodes,
    since it writes each difference as a sum with a sign, so a canonical form read back from
    a store is checked with ``as_written=False``: without the node limit, but with the others.

    Args:
        root (Node): The tree as written, not yet canonical, or a stored canonical form.
        as_written (bool): False for a canonical form read back, which skips the node limit.

    Returns:
        Node: The canonical form, equal to ``canonical(root)``.

    Raises:
        ExpressionLimitError: The tree breaks a limit; the first broken one in the order
            nodes, terms, depth, terms of the canonical form, exponent is named.
    """
    shapes = _shape(root)
    if as_written and len(shapes) > MAX_NODES:
        raise ExpressionLimitError(limit="nodes", value=len(shapes), bound=MAX_NODES)
    terms = max(shape.terms for shape in shapes.values())
    if terms > MAX_NODES:
        raise ExpressionLimitError(limit="terms", value=MAX_NODES + 1, bound=MAX_NODES)
    if shapes[root.key].depth > MAX_DEPTH:
        raise ExpressionLimitError(limit="depth", value=shapes[root.key].depth, bound=MAX_DEPTH)
    form = _bounded(root, fold_powers=False)
    if form.folds and not form.over:
        form = _bounded(root, fold_powers=True)
    if over := form.over or form.over_evaluated:
        raise ExpressionLimitError(
            limit="exponent", value=max(over, key=_severity), bound=MAX_EXPONENT
        )
    return form.form


class _Bounded(BaseModel):
    """What `_bounded` built.

    Attributes:
        form (Node): The canonical form; with powers of constants kept if they were not folded.
        over (tuple[float, ...]): The constant exponents over the limit, valued exactly.
        over_evaluated (tuple[float, ...]): Those over it by more than rounding as the
            evaluator computes them, operand by operand.
        folds (bool): Whether a power of two constants was kept that may fold.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    form: Node
    over: tuple[float, ...]
    over_evaluated: tuple[float, ...]
    folds: bool


def _bounded(root: Node, *, fold_powers: bool) -> _Bounded:
    """Build the canonical form under the terms limits and value its exponents.

    This is the walk of `spectrafit.model.ir.canonical.canonical`. Before a chain is rewritten
    its flattened terms are counted, so nothing grows past a limit. Before a ``pow`` is
    rewritten its canonical exponent is valued, and a power over the limit is kept, never folded.

    Args:
        root (Node): A tree whose chains as written keep the terms limit.
        fold_powers (bool): False to keep every power of two constants, so that none folds
            before all exponents are judged.

    Returns:
        _Bounded: The form, the exponents over the limit and whether a fold was held back.

    Raises:
        ExpressionLimitError: A chain has more than `MAX_NODES` terms, or all chains
            together have more than `MAX_EXPANSION`.
    """
    done: dict[str, Node] = {}
    exact: dict[str, float | None] = {}
    evaluated: dict[str, float | None] = {}
    over: list[float] = []
    over_evaluated: list[float] = []
    folds = False
    spent = 0
    stack: list[tuple[Node, bool]] = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if not isinstance(node, OpNode) or node.key in done:
            continue
        terms = written_terms(node)
        if not ready:
            stack.append((node, True))
            stack.extend((term, False) for term, _ in terms)
            continue
        chain = CHAINS.get(node.op)
        if chain is not None:
            size = flat_size(chain, terms, done)
            spent += size
            if size > MAX_NODES or spent > MAX_EXPANSION:
                raise ExpressionLimitError(limit="terms", value=MAX_NODES + 1, bound=MAX_NODES)
        elif node.op == "pow":
            base, exponent = (done.get(arg.key, arg) for arg in node.args)
            value = _constant_value(exponent, exact, chain_value=_chain_value)
            used = _constant_value(exponent, evaluated, chain_value=constant_op)
            if used is not None and not _within(used / _ROUNDING):
                over_evaluated.append(used)
            constants = isinstance(base, ConstNode) and isinstance(exponent, ConstNode)
            kept = constants and not fold_powers
            folds = folds or kept
            if value is not None and not _within(value):
                over.append(value)
                kept = True
            if kept:
                done[node.key] = apply("pow", base, exponent)
                continue
        done[node.key] = rewrite(node, terms, done)
    return _Bounded(
        form=done.get(root.key, root),
        over=tuple(over),
        over_evaluated=tuple(over_evaluated),
        folds=folds,
    )


class _Shape(BaseModel):
    """What the shape walk of `check_tree` knows of one node.

    Attributes:
        depth (int): Its depth.
        inner (int): For a sum or product, the deepest of its flattened terms; else 0.
        terms (int): For a sum or product, the number of its flattened terms, counted to one past
            `MAX_NODES`; else 1.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    depth: int
    inner: int
    terms: int


def _shape(root: Node) -> dict[str, _Shape]:
    """Measure every distinct node of a tree.

    Args:
        root (Node): The tree.

    Returns:
        dict[str, _Shape]: The shape of each node by Merkle key.
    """
    shapes: dict[str, _Shape] = {}
    stack: list[tuple[Node, bool]] = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if node.key in shapes:
            continue
        if not isinstance(node, OpNode):
            shapes[node.key] = _Shape(depth=1, inner=0, terms=1)
        elif ready:
            shapes[node.key] = _op_shape(node, shapes)
        else:
            stack.append((node, True))
            stack.extend((arg, False) for arg in node.args)
    return shapes


def _op_shape(node: OpNode, shapes: dict[str, _Shape]) -> _Shape:
    """Combine the shapes of an op node's operands.

    Args:
        node (OpNode): The node.
        shapes (dict[str, _Shape]): The shape of each node done, by Merkle key.

    Returns:
        _Shape: The node's shape.
    """
    below = [shapes[arg.key] for arg in node.args]
    if node.op == "negative":
        return _Shape(depth=below[0].depth, inner=0, terms=1)
    if CHAINS.get(node.op) is None:
        return _Shape(depth=1 + max(shape.depth for shape in below), inner=0, terms=1)
    inner, terms = 0, 0
    for index, shape in enumerate(below):
        continues = _continues(node, index)
        inner = max(inner, shape.inner if continues else shape.depth)
        terms += shape.terms if continues else 1
    return _Shape(depth=1 + inner, inner=inner, terms=min(terms, MAX_NODES + 1))


def _continues(node: OpNode, index: int) -> bool:
    """Tell whether an operand continues its node's sum or product chain.

    Args:
        node (OpNode): A sum, difference or product.
        index (int): The operand's position.

    Returns:
        bool: True if the canonical form flattens the operand's terms into the node's.
    """
    arg = node.args[index]
    return (
        isinstance(arg, OpNode)
        and CHAINS.get(arg.op) == CHAINS.get(node.op)
        and not (node.op == "subtract" and index == 1)
    )


def _constant_value(
    root: Node, values: dict[str, float | None], *, chain_value: _ChainValue
) -> float | None:
    """Value a canonical tree that reads no axis, parameter or kernel leaf, memoised per node.

    A sum or product of the canonical form holds all its terms in a fixed order, so neither the
    order nor the brackets it was written with change its value. Any node but a chain is valued
    by `spectrafit.model.ir.evaluate.constant_op`.

    Args:
        root (Node): The canonical tree.
        values (dict[str, float | None]): The values found so far by Merkle key; extended.
        chain_value (_ChainValue): Values a sum or product: `_chain_value` exactly,
            `constant_op` as the evaluator does, rounding after each operand.

    Returns:
        float | None: The float64 value, or None if the tree is not constant.
    """
    stack: list[tuple[Node, bool]] = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if node.key in values:
            continue
        if not isinstance(node, OpNode):
            values[node.key] = node.value if isinstance(node, ConstNode) else None
        elif ready:
            values[node.key] = _node_value(node, values, chain_value=chain_value)
        else:
            stack.append((node, True))
            stack.extend((arg, False) for arg in node.args)
    return values[root.key]


def _node_value(
    node: OpNode, values: dict[str, float | None], *, chain_value: _ChainValue
) -> float | None:
    """Value one op node whose operands are valued.

    A ``where`` whose condition is constant but not foldable, such as ``exp(1) > 2``, is the
    value of the branch it selects, constant or not.

    Args:
        node (OpNode): The canonical node.
        values (dict[str, float | None]): The value of each operand by Merkle key.
        chain_value (_ChainValue): Values a sum or product, as in `_constant_value`.

    Returns:
        float | None: The node's float64 value, or None if it is not constant.
    """
    if node.op == "where":
        condition, branch, other = node.args
        holds = values[condition.key]
        return None if holds is None else values[(branch if holds else other).key]
    known = [value for arg in node.args if (value := values[arg.key]) is not None]
    if len(known) < len(node.args):
        return None
    return (constant_op if CHAINS.get(node.op) is None else chain_value)(node.op, *known)


def _chain_value(chain: str, *terms: float) -> float:
    """Value a flattened sum or product exactly and round once, by IEEE-754 rules.

    The finite terms are combined as exact integers scaled by a power of two, so the result
    is the correctly rounded sum or product and does not depend on the order of the terms.
    Special values follow IEEE-754: NaN wins; ``inf - inf`` and ``inf * 0`` are NaN; an
    infinity keeps its sign, in a product the product of the signs; an exact zero sum is
    ``-0.0`` only if every term is ``-0.0``, and a zero product carries the product of the
    signs.

    Args:
        chain (str): ``add`` or ``multiply``.
        *terms (float): The signed terms, at least one.

    Returns:
        float: The value.

    Examples:
        >>> _chain_value("multiply", 2.5e-310, 1e300, 2.5e-310, 1e300)
        6.25e-20
        >>> _chain_value("add", 1e308, 1e308, -1e308)
        1e+308
    """
    if any(math.isnan(term) for term in terms):
        return math.nan
    return _sum_value(list(terms)) if chain == "add" else _product_value(list(terms))


def _sum_value(terms: list[float]) -> float:
    """Value a flattened sum of terms that are not NaN, as `_chain_value` describes.

    Args:
        terms (list[float]): The signed terms.

    Returns:
        float: The sum.
    """
    infinite = {term for term in terms if math.isinf(term)}
    if infinite:
        return infinite.pop() if len(infinite) == 1 else math.nan
    if all(term == 0.0 for term in terms):
        return -0.0 if all(math.copysign(1.0, term) < 0 for term in terms) else 0.0
    return _exact_sum(terms)


def _product_value(terms: list[float]) -> float:
    """Value a flattened product of factors that are not NaN, as `_chain_value` describes.

    Args:
        terms (list[float]): The factors.

    Returns:
        float: The product.
    """
    sign = math.prod(math.copysign(1.0, term) for term in terms)
    if any(math.isinf(term) for term in terms):
        return math.nan if 0.0 in terms else math.copysign(math.inf, sign)
    if 0.0 in terms:
        return math.copysign(0.0, sign)
    mantissa, exponent = 1, 0
    for term in terms:
        significand, power = _split(abs(term))
        mantissa *= significand
        exponent += power
    return math.copysign(_scaled(mantissa, exponent), sign)


def _exact_sum(terms: list[float]) -> float:
    """Return the correctly rounded sum of finite terms that are not all zero.

    Args:
        terms (list[float]): The finite terms.

    Returns:
        float: The sum; ``0.0`` if it is exactly zero.
    """
    parts = [_split(term) for term in terms]
    lowest = min(power for _, power in parts)
    total = sum(significand << (power - lowest) for significand, power in parts)
    if total == 0:
        return 0.0
    return math.copysign(_scaled(abs(total), lowest), -1.0 if total < 0 else 1.0)


def _split(value: float) -> tuple[int, int]:
    """Write a finite float as an integer significand times a power of two, exactly.

    Args:
        value (float): The value.

    Returns:
        tuple[int, int]: ``(m, e)`` with ``value == m * 2 ** e``.
    """
    fraction, power = math.frexp(value)
    return int(math.ldexp(fraction, _SIGNIFICAND_BITS)), power - _SIGNIFICAND_BITS


#: The bits of a float64 significand, so ``ldexp(frexp(v)[0], 53)`` is an exact integer.
_SIGNIFICAND_BITS: Final = 53

#: Past this binary order of magnitude a value rounds to ``inf`` or to zero in float64.
_FLOAT_RANGE: Final = 1100


def _scaled(mantissa: int, exponent: int) -> float:
    """Round ``mantissa * 2 ** exponent`` to float64 once, ``inf`` past the largest float.

    Args:
        mantissa (int): A positive integer.
        exponent (int): The binary exponent.

    Returns:
        float: The correctly rounded, non-negative value.
    """
    magnitude = mantissa.bit_length() + exponent
    if magnitude > _FLOAT_RANGE:
        return math.inf
    if magnitude < -_FLOAT_RANGE:
        return 0.0
    try:
        return float(mantissa << exponent) if exponent >= 0 else mantissa / (1 << -exponent)
    except OverflowError:
        return math.inf


def _within(exponent: float) -> bool:
    """Tell whether a constant exponent keeps the limit.

    Args:
        exponent (float): The exponent's float64 value.

    Returns:
        bool: True if it is finite and at most `MAX_EXPONENT` in absolute value.
    """
    return math.isfinite(exponent) and abs(exponent) <= MAX_EXPONENT


def _severity(exponent: float) -> tuple[bool, bool, float, float]:
    """Order exponents over the limit, so the one named does not depend on the operand order.

    Args:
        exponent (float): An exponent over the limit.

    Returns:
        tuple[bool, bool, float, float]: NaN first, then the infinities, then the larger
        absolute value, then the positive one.
    """
    nan = math.isnan(exponent)
    return nan, math.isinf(exponent), 0.0 if nan else abs(exponent), 0.0 if nan else exponent
