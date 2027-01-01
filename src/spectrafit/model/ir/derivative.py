r"""Symbolic derivatives of sf-ir on a hash-consed DAG.

`derivatives` builds :math:`\partial f / \partial p` for every requested parameter :math:`p`
as new IR trees. The algebra is differentiated rule by rule; a kernel leaf is never opened: its
partial in the parameter at operand position :math:`i + 1` is the op
``kernel_partial(leaf, i)``, whose value is column :math:`i` of spectrafit-core's analytic
kernel Jacobian (`spectrafit.fitting._core.kernel_partials`), so sf-ir writes no kernel
derivative either.

Every node the builder returns, of :math:`f` and of every partial, comes from one intern table
keyed by Merkle key: a subterm that occurs twice, in :math:`f` or across partials, is one
object, so the node count of DAG(f + J) equals its number of distinct keys. :math:`f` itself
is rebuilt through the table, so its key does not change.

A partial that does not read :math:`p` is a structural zero and is never built: a product with
it vanishes and a sum drops it, so no ``log`` of a negative base or other term that is zero
by structure enters a partial. The derivatives hold off the switching sets of ``where``,
``sign`` and ``abs``, where ``sign`` and the comparisons have the derivative 0; on a switching
set the result is the one-sided value of the branch taken. Second derivatives of kernel leaves
need core's kernel Hessian and are refused.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict

from spectrafit.errors import SpectraFitError
from spectrafit.model.ir.components import leaf_kernel
from spectrafit.model.ir.nodes import (
    ConstNode,
    Node,
    OpNode,
    ParamNode,
    apply,
    const,
    is_comparison,
)
from spectrafit.model.ir.ops import KERNEL_PARTIAL

#: :math:`2 / \sqrt{\pi}`, the factor of :math:`\mathrm{d}\,\mathrm{erf}(u) / \mathrm{d}u`.
_TWO_OVER_ROOT_PI: Final = 2.0 / math.sqrt(math.pi)

#: The constant 1, the partial of a parameter in itself.
_ONE: Final = const(1.0)

_NEXT_STEP: Final = "differentiate an expression of the algebra and kernel leaves only"


class DerivativeError(SpectraFitError, ValueError):
    """An expression cannot be differentiated symbolically.

    The problem names the node that has no derivative rule: a comparison root, or
    ``kernel_partial``, whose derivative would need a kernel Hessian.
    """


class Derivatives(BaseModel):
    r"""An expression and its partial derivatives, all nodes from one intern table.

    Attributes:
        function (Node): The expression, rebuilt from interned nodes; its key is unchanged.
        partials (dict[str, Node]): :math:`\partial f / \partial p` by parameter name, in the
            order asked for; the constant 0 for a parameter the expression does not read.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    function: Node
    partials: dict[str, Node]


type _Partial = Node | None
"""A partial derivative; None is the structural zero."""


type _Dag = dict[str, Node]
"""The intern table of one `derivatives` call: one node object per Merkle key.

It lives only for that call and is passed to every builder function, so the module holds no
state.
"""


def _put(dag: _Dag, node: Node) -> Node:
    """Return the interned node of a key, storing ``node`` if the key is new.

    Args:
        dag (_Dag): The intern table.
        node (Node): A node whose operands are interned.

    Returns:
        Node: The one object of its key.
    """
    return dag.setdefault(node.key, node)


def _op(dag: _Dag, name: str, *args: Node) -> Node:
    """Build and intern an op node.

    Args:
        dag (_Dag): The intern table.
        name (str): The op.
        *args (Node): Interned operands.

    Returns:
        Node: The interned node.
    """
    return _put(dag, apply(name, *args))


def _const(dag: _Dag, value: float) -> Node:
    """Build and intern a constant.

    Args:
        dag (_Dag): The intern table.
        value (float): A finite value.

    Returns:
        Node: The interned constant.
    """
    return _put(dag, const(value))


def _sum(dag: _Dag, *terms: _Partial) -> Node:
    """Add terms, dropping structural zeros; at least one term is not zero.

    Args:
        dag (_Dag): The intern table.
        *terms (_Partial): The terms.

    Returns:
        Node: Their sum, or the one term that is not zero.
    """
    kept = [term for term in terms if term is not None]
    return _op(dag, "add", *kept) if len(kept) > 1 else kept[0]


def _product(dag: _Dag, *factors: Node) -> Node:
    """Multiply factors; a constant 1 drops out.

    Multiplying by exactly 1 is exact in IEEE-754 for every value, so dropping it changes no
    result.

    Args:
        dag (_Dag): The intern table.
        *factors (Node): The factors.

    Returns:
        Node: Their product; the constant 1 when every factor is 1.
    """
    kept = [factor for factor in factors if factor.key != _ONE.key]
    if len(kept) > 1:
        return _op(dag, "multiply", *kept)
    return kept[0] if kept else _const(dag, 1.0)


def _intern_tree(dag: _Dag, root: Node) -> list[Node]:
    """Intern every node of a tree, children first, rebuilding parents onto interned operands.

    Args:
        dag (_Dag): The intern table.
        root (Node): The tree.

    Returns:
        list[Node]: The interned nodes, each key once, every child before its parent.
    """
    order: list[Node] = []
    stack: list[tuple[Node, bool]] = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if node.key in dag:
            continue
        if not isinstance(node, OpNode):
            order.append(_put(dag, node))
        elif ready:
            args = tuple(dag[arg.key] for arg in node.args)
            same = all(new is old for new, old in zip(args, node.args, strict=True))
            order.append(_put(dag, node if same else apply(node.op, *args)))
        else:
            stack.append((node, True))
            stack.extend((arg, False) for arg in reversed(node.args))
    return order


type _Rule = Callable[[_Dag, OpNode, list[_Partial]], Node]
"""The derivative of an op of several operands, at least one of which reads the parameter."""

type _UnaryRule = Callable[[_Dag, OpNode, Node], Node]
"""The derivative of a one-operand op from the partial of its operand."""


def _multiply(dag: _Dag, node: OpNode, partials: list[_Partial]) -> Node:
    """Product rule: the sum over operands of the product with that operand differentiated.

    Args:
        dag (_Dag): The intern table.
        node (OpNode): The ``multiply`` node.
        partials (list[_Partial]): The partials of its operands.

    Returns:
        Node: The derivative.
    """
    terms = [
        _product(dag, *node.args[:index], partial, *node.args[index + 1 :])
        for index, partial in enumerate(partials)
        if partial is not None
    ]
    return _sum(dag, *terms)


def _subtract(dag: _Dag, _node: OpNode, partials: list[_Partial]) -> Node:
    """Difference rule.

    Args:
        dag (_Dag): The intern table.
        _node (OpNode): The ``subtract`` node.
        partials (list[_Partial]): The partials of minuend and subtrahend.

    Returns:
        Node: The derivative.
    """
    left, right = partials
    if right is None:
        return _sum(dag, left)
    if left is None:
        return _op(dag, "negative", right)
    return _op(dag, "subtract", left, right)


def _divide(dag: _Dag, node: OpNode, partials: list[_Partial]) -> Node:
    r"""Quotient rule as :math:`a'/b - (q\,b')/b` with the quotient :math:`q` shared.

    Args:
        dag (_Dag): The intern table.
        node (OpNode): The ``divide`` node :math:`q = a / b`.
        partials (list[_Partial]): The partials of :math:`a` and :math:`b`.

    Returns:
        Node: The derivative.
    """
    top, bottom = partials
    divisor = node.args[1]
    lead = None if top is None else _op(dag, "divide", top, divisor)
    shift = None
    if bottom is not None:
        shift = _op(
            dag, "negative", _op(dag, "divide", _op(dag, "multiply", node, bottom), divisor)
        )
    return _sum(dag, lead, shift)


def _pow(dag: _Dag, node: OpNode, partials: list[_Partial]) -> Node:
    r"""Power rule :math:`b\,a^{b-1} a' + a^b \log(a)\,b'`, each term only where it is read.

    A constant exponent :math:`b` gives the constant :math:`b - 1`; otherwise ``b - 1`` is an
    op. The ``log`` term exists only when :math:`b` reads the parameter.

    Args:
        dag (_Dag): The intern table.
        node (OpNode): The ``pow`` node.
        partials (list[_Partial]): The partials of base and exponent.

    Returns:
        Node: The derivative.
    """
    base, exponent = node.args
    base_partial, exponent_partial = partials
    lowered = None
    if base_partial is not None:
        if isinstance(exponent, ConstNode):
            reduced = _const(dag, exponent.value - 1.0)
        else:
            reduced = _op(dag, "subtract", exponent, _const(dag, 1.0))
        lowered = _product(dag, exponent, _op(dag, "pow", base, reduced), base_partial)
    raised = None
    if exponent_partial is not None:
        raised = _product(dag, node, _op(dag, "log", base), exponent_partial)
    return _sum(dag, lowered, raised)


def _where(dag: _Dag, node: OpNode, partials: list[_Partial]) -> Node:
    """Selection rule: the branch partials under the same condition.

    Args:
        dag (_Dag): The intern table.
        node (OpNode): The ``where`` node.
        partials (list[_Partial]): The partials of condition (unused) and both branches.

    Returns:
        Node: ``where(c, a', b')`` with the constant 0 for a branch that is zero.
    """
    _, left, right = partials
    zero = _const(dag, 0.0)
    return _op(
        dag, "where", node.args[0], zero if left is None else left, zero if right is None else right
    )


def _chain(outer: Callable[[_Dag, OpNode], Node]) -> _UnaryRule:
    r"""Make the chain rule of a one-operand op from its outer derivative.

    Args:
        outer (Callable[[_Dag, OpNode], Node]): :math:`g'(u)` of the node :math:`g(u)`.

    Returns:
        _UnaryRule: The rule :math:`g'(u)\,u'`.
    """

    def rule(dag: _Dag, node: OpNode, inner: Node) -> Node:
        return _product(dag, outer(dag, node), inner)

    return rule


def _erf_outer(dag: _Dag, node: OpNode) -> Node:
    r"""Return :math:`2/\sqrt{\pi}\,\exp(-u^2)` for ``erf(u)``.

    Args:
        dag (_Dag): The intern table.
        node (OpNode): The ``erf`` node.

    Returns:
        Node: The outer derivative.
    """
    operand = node.args[0]
    exponent = _op(dag, "negative", _op(dag, "multiply", operand, operand))
    return _op(dag, "multiply", _const(dag, _TWO_OVER_ROOT_PI), _op(dag, "exp", exponent))


#: The derivative rule of every algebra op of two or more operands.
_RULES: Final[Mapping[str, _Rule]] = {
    "add": lambda dag, _node, partials: _sum(dag, *partials),
    "multiply": _multiply,
    "subtract": _subtract,
    "divide": _divide,
    "pow": _pow,
    "where": _where,
}

#: The derivative rule of every one-operand algebra op but ``sign``.
_UNARY_RULES: Final[Mapping[str, _UnaryRule]] = {
    "negative": lambda dag, _node, inner: _op(dag, "negative", inner),
    "exp": _chain(lambda _dag, node: node),
    "log": lambda dag, node, inner: _op(dag, "divide", inner, node.args[0]),
    "sin": _chain(lambda dag, node: _op(dag, "cos", node.args[0])),
    "cos": lambda dag, node, inner: _op(
        dag, "negative", _product(dag, _op(dag, "sin", node.args[0]), inner)
    ),
    "sqrt": lambda dag, node, inner: _op(
        dag, "divide", inner, _op(dag, "multiply", _const(dag, 2.0), node)
    ),
    "abs": _chain(lambda dag, node: _op(dag, "sign", node.args[0])),
    "erf": _chain(_erf_outer),
}

#: Ops whose derivative is 0 off their switching sets: ``sign`` and the comparisons.
_FLAT: Final = frozenset({"sign", "greater", "greater_equal"})


def free_parameters(root: Node) -> tuple[str, ...]:
    """Return the names of the parameters a tree reads, sorted.

    The operands of a kernel leaf count: the leaf reads every parameter of its component.

    Args:
        root (Node): The tree.

    Returns:
        tuple[str, ...]: The parameter names in sorted order.

    Examples:
        >>> from spectrafit.model.ir.text import parse
        >>> free_parameters(parse("s.v * x + s.u"))
        ('s.u', 's.v')
    """
    names: set[str] = set()
    seen: set[str] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if node.key in seen:
            continue
        seen.add(node.key)
        if isinstance(node, ParamNode):
            names.add(node.name)
        elif isinstance(node, OpNode):
            stack.extend(node.args)
    return tuple(sorted(names))


def derivatives(root: Node, parameters: Sequence[str] | None = None) -> Derivatives:
    r"""Differentiate an expression symbolically in each parameter, on one hash-consed DAG.

    Args:
        root (Node): The expression: algebra ops over axes, parameters, constants and kernel
            leaves.
        parameters (Sequence[str] | None): The parameter names; by default every parameter
            the expression reads, sorted.

    Returns:
        Derivatives: The interned expression and :math:`\partial f / \partial p` per name.

    Raises:
        DerivativeError: The root is a comparison, or the tree holds ``kernel_partial``.

    Examples:
        >>> from spectrafit.model.ir.text import parse, render
        >>> found = derivatives(parse("s.u * exp(s.u * x)"))
        >>> render(found.partials["s.u"])
        'exp(x * s.u) + exp(x * s.u) * x * s.u'
    """
    if isinstance(root, OpNode) and is_comparison(root):
        problem = f"the root '{root.op}' is a comparison, which has no derivative"
        raise DerivativeError(problem, _NEXT_STEP)
    dag: _Dag = {}
    order = _intern_tree(dag, root)
    for node in order:
        if isinstance(node, OpNode) and node.op == KERNEL_PARTIAL.name:
            problem = "second derivatives of a kernel leaf need a kernel Hessian, which core lacks"
            raise DerivativeError(problem, _NEXT_STEP)
    names = free_parameters(root) if parameters is None else tuple(parameters)
    partials = {name: _partial(dag, order, name) or _const(dag, 0.0) for name in names}
    return Derivatives(function=dag[root.key], partials=partials)


def _partial(dag: _Dag, order: list[Node], parameter: str) -> _Partial:
    """Differentiate the interned nodes of a tree, children first, in one parameter.

    Args:
        dag (_Dag): The intern table holding the tree.
        order (list[Node]): The interned nodes, every child before its parent, the root last.
        parameter (str): The parameter name.

    Returns:
        _Partial: The derivative of the root, or None when it does not read the parameter.
    """
    found: dict[str, _Partial] = {}
    for node in order:
        found[node.key] = _node_partial(dag, node, parameter, found)
    return found[order[-1].key]


def _node_partial(dag: _Dag, node: Node, parameter: str, found: Mapping[str, _Partial]) -> _Partial:
    """Differentiate one node whose operands are differentiated.

    Args:
        dag (_Dag): The intern table.
        node (Node): The interned node.
        parameter (str): The parameter name.
        found (Mapping[str, _Partial]): The partials so far, by Merkle key.

    Returns:
        _Partial: The partial of the node.
    """
    if isinstance(node, ParamNode):
        return _const(dag, 1.0) if node.name == parameter else None
    if not isinstance(node, OpNode) or node.op in _FLAT:
        return None
    if leaf_kernel(node) is not None:
        return _leaf_partial(dag, node, parameter)
    partials = [found[arg.key] for arg in node.args]
    if node.op in _UNARY_RULES:
        inner = partials[0]
        return None if inner is None else _UNARY_RULES[node.op](dag, node, inner)
    if all(partial is None for partial in partials):
        return None
    return _RULES[node.op](dag, node, partials)


def _leaf_partial(dag: _Dag, leaf: OpNode, parameter: str) -> _Partial:
    """Differentiate a kernel leaf: ``kernel_partial(leaf, i)`` for its parameter operand ``i``.

    Args:
        dag (_Dag): The intern table.
        leaf (OpNode): The interned kernel leaf.
        parameter (str): The parameter name.

    Returns:
        _Partial: The ``kernel_partial`` node, or None when the leaf does not read the parameter.
    """
    names = [arg.name if isinstance(arg, ParamNode) else "" for arg in leaf.args[1:]]
    if parameter not in names:
        return None
    return _op(dag, KERNEL_PARTIAL.name, leaf, _const(dag, float(names.index(parameter))))
