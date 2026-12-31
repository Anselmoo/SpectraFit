"""The canonical form of sf-ir.

`canonical` rewrites a tree into its canonical form. The rules with their numbers:

1. ``subtract(a, b)`` becomes ``add(a, negative(b))``.
2. ``add`` and ``multiply`` are flattened and sorted by (rank, Merkle key): constants last in
   sums, first in products.
3. Their constants fold into one, an identity (0 in a sum, 1 in a product) is dropped.
4. Signs leave ``multiply`` and ``divide``: ``(-a)*b`` is ``-(a*b)``, ``-(-a)`` is ``a``, and
   ``negative`` of a constant is the negated constant.
5. and 6. (spellings): ``less``, ``less_equal`` and ``square`` are not ops; the parser writes
   them as ``greater``, ``greater_equal`` and ``pow(a, 2)``. Here ``pow(a, 1)`` becomes ``a``.
7. ``divide``, ``sqrt``, ``abs`` and ``sign`` of constants fold.
8. ``pow`` of two constants folds.
9. ``where`` with a comparison of constants selects its branch; ``where(c, a, a)`` is ``a``.

Exact folds only. A fold of rules 3, 7 or 8 happens only when its float result equals the exact
rational result (`_exact`), so it never rounds, overflows or underflows; otherwise the op stays. The
constants of one sum or product fold at once, from their exact total, or stay apart without
identities, in ascending order of their IEEE-754 bits (`const_bits`). Both depend only on the
multiset of constants, so operand order never changes the hash and ``parse(render(n))`` reads
unfolded constants back as they were.

Sums and products are rewritten as whole chains: the operands of nested ``add``, ``subtract``
(left side; the right side is one negated term) or ``multiply`` nodes are gathered and the
chain is rewritten once. No constants fold at an inner level that the whole chain keeps apart,
and n terms cost O(n log n). The walk keeps its own stack, never Python's recursion limit.

Every rewrite is exact in IEEE-754 (identities up to the sign of a zero) except rule 2's
reordering, which means "same expression up to associativity and commutativity".

Never done: folding ``exp``, ``log``, ``sin``, ``cos``, ``erf`` of constants,
``x/x`` to 1, ``x*0`` to 0, distribution. A fold that is not exact keeps the op, so division
by zero stays IEEE. Kernel leaves and ``kernel_partial`` are never rewritten.
"""

import math
import sys
from collections.abc import Callable, Mapping
from fractions import Fraction
from types import MappingProxyType
from typing import Final

from spectrafit.model.ir.nodes import ConstNode, Node, OpNode, apply, const, const_bits

type _Rule = Callable[[tuple[Node, ...]], Node]
"""A rewrite of one op over canonical operands."""

type Term = tuple[Node, bool]
"""An operand still to make canonical, and whether it enters its sum negated."""

#: The chain an op belongs to: ``subtract`` is a sum (rule 1). The depth limit counts a chain as
#: one level (`spectrafit.model.ir.limits`).
CHAINS: Final[Mapping[str, str]] = MappingProxyType(
    {"add": "add", "subtract": "add", "multiply": "multiply"}
)

#: The largest integral exponent `_pow` tries: beyond it no base but 0 and ±1 stays a finite
#: nonzero float, since ``2.0 ** -1074`` is the smallest one.
_MAX_EXACT_EXPONENT = 1074

#: Past this power of two no odd integer of 53 bits stays a finite nonzero float.
_MAX_PRODUCT_POWER = 1100


def canonical(node: Node) -> Node:
    """Return the canonical form of a tree; idempotent.

    Each node is rewritten after its operands, with an explicit stack, and once per Merkle
    key, so a shared subtree costs one rewrite.

    Args:
        node (Node): The root.

    Returns:
        Node: The canonical root.

    Examples:
        >>> from spectrafit.model.ir.text import parse, render
        >>> render(canonical(parse("1 + x + 2")))
        'x + 3.0'
        >>> render(canonical(parse("x + 0.3 + 0.2 + 0.1")))
        'x + 0.1 + 0.2 + 0.3'
    """
    done: dict[str, Node] = {}
    stack: list[tuple[Node, bool]] = [(node, False)]
    while stack:
        current, ready = stack.pop()
        if not isinstance(current, OpNode) or current.key in done:
            continue
        terms = written_terms(current)
        if ready:
            done[current.key] = rewrite(current, terms, done)
        else:
            stack.append((current, True))
            stack.extend((term, False) for term, _ in terms)
    return done.get(node.key, node)


def written_terms(node: OpNode) -> list[Term]:
    """Return the operands a node is rewritten from: a whole chain for a sum or a product.

    Args:
        node (OpNode): The node.

    Returns:
        list[Term]: The chain's operands that are not themselves part of the chain, or the
            node's own operands; never negated outside a sum.
    """
    chain = CHAINS.get(node.op)
    if chain is None:
        return [(arg, False) for arg in node.args]
    terms: list[Term] = []
    stack: list[Node] = [node]
    while stack:
        current = stack.pop()
        if not (isinstance(current, OpNode) and CHAINS.get(current.op) == chain):
            terms.append((current, False))
        elif current.op == "subtract":
            stack.append(current.args[0])
            terms.append((current.args[1], True))
        else:
            stack.extend(current.args)
    return terms


def rewrite(node: OpNode, terms: list[Term], done: dict[str, Node]) -> Node:
    """Rewrite one node whose terms are canonical already.

    Args:
        node (OpNode): The node.
        terms (list[Term]): Its terms, from `written_terms`.
        done (dict[str, Node]): Canonical forms by the key of the input node; a leaf is its
            own canonical form and is not listed.

    Returns:
        Node: The canonical node.
    """
    args = tuple(_negate(done.get(term.key, term), flip=negated) for term, negated in terms)
    chain = CHAINS.get(node.op)
    return canonical_op(node.op, *args) if chain is None else _collect(chain, args)


def canonical_op(op: str, *args: Node) -> Node:
    """Build one op over canonical operands in canonical form.

    For canonical operands the result is ``canonical(apply(op, *args))``.

    Args:
        op (str): The op name.
        *args (Node): Canonical operands, in order.

    Returns:
        Node: The canonical node.
    """
    rule = _RULES.get(op)
    return apply(op, *args) if rule is None else rule(args)


def flat_size(op: str, terms: list[Term], done: dict[str, Node]) -> int:
    """Count the terms a chain has once its canonical operands are flattened into it.

    `_collect` gathers the operands of a canonical operand of the same chain, in a product also
    of one behind a sign. The count needs no flattening, so a caller can refuse a chain first.

    Args:
        op (str): ``add`` or ``multiply``.
        terms (list[Term]): The chain's terms, from `written_terms`.
        done (dict[str, Node]): Canonical forms, as in `rewrite`.

    Returns:
        int: The number of terms `_flatten` returns.
    """
    size = 0
    for term, negated in terms:
        node = _negate(done.get(term.key, term), flip=negated)
        if op == "multiply":
            node, _ = _unsigned(node)
        size += len(node.args) if isinstance(node, OpNode) and node.op == op else 1
    return size


def _negate(node: Node, *, flip: bool) -> Node:
    """Rule 4: negate if asked, cancelling a double sign and folding a constant.

    Args:
        node (Node): A canonical node.
        flip (bool): Whether to negate it.

    Returns:
        Node: The node or its negation.
    """
    if not flip:
        return node
    if isinstance(node, ConstNode):
        return const(-node.value)
    if isinstance(node, OpNode) and node.op == "negative":
        return node.args[0]
    return apply("negative", node)


def _unsigned(node: Node) -> tuple[Node, bool]:
    """Split a sign off a node.

    Args:
        node (Node): A canonical node.

    Returns:
        tuple[Node, bool]: The node without its sign, and whether there was one.
    """
    if isinstance(node, OpNode) and node.op == "negative":
        return node.args[0], True
    if isinstance(node, ConstNode) and node.value < 0:
        return const(-node.value), True
    return node, False


def _exact(exact: Fraction) -> ConstNode | None:
    """Return the constant of an exact result if a float holds it exactly.

    The fold predicate of every rule: ``float(exact)`` is finite and
    ``Fraction(float(exact)) == exact``. ``float`` rounds correctly, so the check excludes
    rounding, overflow and underflow alike.

    Args:
        exact (Fraction): The exact rational result of a fold.

    Returns:
        ConstNode | None: The constant, or None if no float equals the result.
    """
    try:
        value = float(exact)
    except OverflowError:
        return None
    return const(value) if Fraction(value) == exact else None


def _divide(args: tuple[Node, ...]) -> Node:
    """Rules 4 and 7: pull the signs out, fold two constants if the quotient is exact.

    Args:
        args (tuple[Node, ...]): Numerator and denominator.

    Returns:
        Node: The quotient.
    """
    (top, top_sign), (bottom, bottom_sign) = _unsigned(args[0]), _unsigned(args[1])
    folded = None
    if isinstance(top, ConstNode) and isinstance(bottom, ConstNode) and bottom.value != 0:
        folded = _exact(Fraction(top.value) / Fraction(bottom.value))
    return _negate(folded or apply("divide", top, bottom), flip=top_sign != bottom_sign)


def _pow(args: tuple[Node, ...]) -> Node:
    """Rules 6 and 8: ``pow(a, 1)`` is ``a``; two constants fold if the power is exact.

    Only an integral exponent of at most `_MAX_EXACT_EXPONENT` in size is tried, as the
    rational ``base ** n``; any other exponent, ``0 ** -n`` and a result no float holds
    keep the op.

    Args:
        args (tuple[Node, ...]): Base and exponent.

    Returns:
        Node: The power.
    """
    base, exponent = args
    if not isinstance(exponent, ConstNode):
        return apply("pow", base, exponent)
    if exponent.value == 1.0:
        return base
    power = exponent.value
    exact = power.is_integer() and abs(power) <= _MAX_EXACT_EXPONENT
    if isinstance(base, ConstNode) and exact and (base.value != 0 or power >= 0):
        folded = _exact(Fraction(base.value) ** int(power))
        return folded or apply("pow", base, exponent)
    return apply("pow", base, exponent)


def _elementwise(op: str, operation: Callable[[float], float | None]) -> _Rule:
    """Build rule 7 for a one-operand op: fold a constant if the result is exact.

    Args:
        op (str): The op name.
        operation (Callable[[float], float | None]): The exact result, or None if no float
            holds it.

    Returns:
        _Rule: The rewrite.
    """

    def rule(args: tuple[Node, ...]) -> Node:
        """Fold a constant operand of ``op`` if the result is exact.

        Args:
            args (tuple[Node, ...]): The one operand.

        Returns:
            Node: The constant or the op.
        """
        (operand,) = args
        value = operation(operand.value) if isinstance(operand, ConstNode) else None
        return apply(op, operand) if value is None else const(value)

    return rule


def _sqrt(value: float) -> float | None:
    """Return the square root if it is exact.

    Args:
        value (float): The value.

    Returns:
        float | None: ``sqrt(value)`` if its square is exactly ``value``, else None (a
            negative value included).
    """
    if value < 0:
        return None
    root = math.sqrt(value)
    return root if Fraction(root) ** 2 == Fraction(value) else None


def _where(args: tuple[Node, ...]) -> Node:
    """Rule 9: select the branch of a constant condition, or the one of two equal branches.

    Args:
        args (tuple[Node, ...]): Condition, branch if true, branch if false.

    Returns:
        Node: The selected branch or the op.
    """
    condition, branch, other = args
    op, compared = (condition.op, condition.args) if isinstance(condition, OpNode) else ("", ())
    values = [arg.value for arg in compared if isinstance(arg, ConstNode)]
    if values and len(values) == len(compared):
        left, right = values
        holds = left > right or (op == "greater_equal" and left == right)
        return branch if holds else other
    if branch.key == other.key:
        return branch
    return apply("where", *args)


def _flatten(op: str, args: tuple[Node, ...]) -> tuple[list[Node], bool]:
    """Flatten nested canonical ``op`` operands; in a product, strip operand signs (rule 4).

    Args:
        op (str): ``add`` or ``multiply``.
        args (tuple[Node, ...]): Canonical operands.

    Returns:
        tuple[list[Node], bool]: The flat operands, and whether an odd number of signs was
            stripped.
    """
    flat: list[Node] = []
    flip = False
    stack = list(args)
    while stack:
        arg = stack.pop()
        if op == "multiply":
            arg, sign = _unsigned(arg)
            flip ^= sign
        if isinstance(arg, OpNode) and arg.op == op:
            stack.extend(arg.args)
        else:
            flat.append(arg)
    return flat, flip


def _collect(op: str, args: tuple[Node, ...]) -> Node:
    """Rules 2 and 3: flatten, fold or order the constants, drop identities, sort the rest.

    Args:
        op (str): ``add`` or ``multiply``.
        args (tuple[Node, ...]): Canonical operands.

    Returns:
        Node: The canonical sum or product, possibly a single operand or a constant.
    """
    flat, flip = _flatten(op, args)
    values = [arg.value for arg in flat if isinstance(arg, ConstNode)]
    rest = sorted((arg for arg in flat if not isinstance(arg, ConstNode)), key=lambda arg: arg.key)
    identity = 1.0 if op == "multiply" else 0.0
    constants = [const(value) for value in _gathered(op, values) if value != identity or not rest]
    ordered = [*constants, *rest] if op == "multiply" else [*rest, *constants]
    node = ordered[0] if len(ordered) == 1 else apply(op, *ordered)
    return _negate(node, flip=flip)


def _product(values: list[float]) -> Fraction | None:
    """Multiply constants exactly, or stop once no float can hold the product.

    A float is an odd integer of at most 53 bits times a power of two, and the odd part of a
    product never shrinks, so thousands of factors cost no more than the first few.

    Args:
        values (list[float]): The finite factors, all >= 0.

    Returns:
        Fraction | None: The exact product, or None if no float equals it.
    """
    if 0.0 in values:
        return Fraction(0)
    odd, power = 1, 0
    for value in values:
        numerator, denominator = value.as_integer_ratio()
        twos = (numerator & -numerator).bit_length() - 1
        odd *= numerator >> twos
        power += twos - (denominator.bit_length() - 1)
        if odd.bit_length() > sys.float_info.mant_dig:
            return None
    if abs(power) > _MAX_PRODUCT_POWER:
        return None
    return Fraction(odd) * Fraction(2) ** power


def _gathered(op: str, values: list[float]) -> list[float]:
    """Rule 3: fold the constants of one sum or product into one, if that is exact.

    Args:
        op (str): ``add`` or ``multiply``.
        values (list[float]): The constant values, in any order; in a product all are >= 0.

    Returns:
        list[float]: The one exact value, or else the values without identities, in
            ascending order of their IEEE-754 bit patterns.
    """
    exact = sum(map(Fraction, values), Fraction(0)) if op == "add" else _product(values)
    folded = None if exact is None else _exact(exact)
    if folded is not None:
        return [folded.value]
    identity = 1.0 if op == "multiply" else 0.0
    return sorted((value for value in values if value != identity), key=const_bits)


_RULES: dict[str, _Rule] = {
    "add": lambda args: _collect("add", args),
    "multiply": lambda args: _collect("multiply", args),
    "subtract": lambda args: _collect("add", (args[0], _negate(args[1], flip=True))),
    "negative": lambda args: _negate(args[0], flip=True),
    "divide": _divide,
    "pow": _pow,
    "where": _where,
    "sqrt": _elementwise("sqrt", _sqrt),
    "abs": _elementwise("abs", abs),
    "sign": _elementwise("sign", lambda value: float((value > 0) - (value < 0))),
}
