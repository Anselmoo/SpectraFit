"""The numpy evaluator of sf-ir outside a fit.

`evaluate` computes the algebra above the kernel leaves with numpy, in float64 and by IEEE-754
rules: a division by zero, the logarithm of a negative number or an overflow give
``inf`` or ``NaN`` without a warning. Operands broadcast as in numpy, so a parameter leaf is a
scalar and an axis or a kernel leaf is a curve over its points.

sf-ir never writes a kernel body. The value of every kernel leaf comes from the
injected `KernelCurves` function, which is spectrafit-core's ``evaluate_components`` behind
`spectrafit.fitting._core.kernel_curves`; ``sf-ir`` does not import the fit layer, which imports
the model layer. All leaves of a tree are evaluated in one call, keyed by component id, so one
component id may carry only one kernel kind. The value of ``kernel_partial(leaf, i)`` is
column ``i`` of the leaf's kernel Jacobian, which comes from the injected `KernelPartials`
function, core's analytic Jacobian behind `spectrafit.fitting._core.kernel_partials`;
all partials of a tree take one call, one matrix per leaf.

The walk keeps its own stack and evaluates every distinct Merkle key once, so a deep or shared
tree costs one numpy operation per distinct node.
"""

import math
from collections.abc import Callable, Mapping
from functools import reduce
from typing import Final, NoReturn

import numpy as np
import numpy.typing as npt

from spectrafit.errors import SpectraFitError
from spectrafit.model.ir.components import leaf_component, leaf_kernel
from spectrafit.model.ir.nodes import (
    KERNEL_AXIS,
    AxisNode,
    ConstNode,
    Node,
    OpNode,
    ParamNode,
    is_comparison,
)
from spectrafit.model.ir.ops import KERNEL_PARTIAL

_NEXT_STEP: Final = "give a value for every axis and parameter the tree reads"

type Vector = npt.NDArray[np.float64]
"""A float64 array: a curve over the points of the axis, or a 0-d scalar."""

type _Value = npt.NDArray[np.float64] | npt.NDArray[np.bool_]
"""The value of one node: float64, or bool for a comparison."""


class EvaluationError(SpectraFitError, ValueError):
    """An expression cannot be evaluated with the values given.

    The problem names the missing axis or parameter value, the refused op or the component
    that carries two kernel kinds.
    """


type KernelCurves = Callable[
    [tuple[OpNode, ...], Vector, Mapping[str, float]], Mapping[str, Vector]
]
"""The function that gives the curves of kernel leaves, spectrafit-core behind the fit layer.

It takes kernel leaves with distinct component ids, the points of the axis ``x`` and a value
for every parameter of every leaf, and returns one curve per leaf, one value per point, by
component id (`spectrafit.fitting._core.kernel_curves`).
"""

type KernelPartials = Callable[
    [tuple[OpNode, ...], Vector, Mapping[str, float]], Mapping[str, Vector]
]
"""The function that gives the kernel Jacobian of kernel leaves, core behind the fit layer.

It takes kernel leaves with distinct component ids, the points of the axis ``x`` and a value
for every parameter of every leaf, and returns one matrix per leaf by component id: points by
parameters, columns in the leaf's operand order (`spectrafit.fitting._core.kernel_partials`).
"""


def _erf(value: Vector) -> Vector:
    """Apply `math.erf` elementwise; numpy has no erf and scipy is no runtime dependency.

    Args:
        value (Vector): The operand.

    Returns:
        Vector: ``erf`` of every element, in the shape of the operand.
    """
    flat = np.fromiter((math.erf(item) for item in value.ravel()), np.float64, value.size)
    return flat.reshape(value.shape)


#: The numpy function of every algebra op; ``add`` and ``multiply`` fold their operands left to
#: right in operand order.
_ALGEBRA: Final[dict[str, Callable[..., _Value]]] = {
    "add": lambda *args: reduce(np.add, args),
    "multiply": lambda *args: reduce(np.multiply, args),
    "subtract": np.subtract,
    "negative": np.negative,
    "divide": np.divide,
    "pow": np.power,
    "exp": np.exp,
    "log": np.log,
    "sin": np.sin,
    "cos": np.cos,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "sign": np.sign,
    "greater": np.greater,
    "greater_equal": np.greater_equal,
    "where": np.where,
    "erf": _erf,
}


def constant_op(op: str, *operands: float) -> float:
    """Evaluate one algebra op over constants, as `evaluate` does: float64 by IEEE-754 rules.

    An overflow, a division by zero or a logarithm of a negative number gives ``inf`` or
    ``NaN``, never an error; a comparison gives 1.0 or 0.0, which ``where`` reads as a truth
    value. The exponent limit values constant exponents with it.

    Args:
        op (str): An algebra op.
        *operands (float): Its constant operands, in order.

    Returns:
        float: The value.

    Examples:
        >>> constant_op("pow", 10.0, 400.0)
        inf
    """
    arrays = tuple(np.asarray(value, dtype=np.float64) for value in operands)
    if op == "where":
        arrays = (arrays[0].astype(np.bool_), *arrays[1:])
    with np.errstate(all="ignore"):
        return float(_ALGEBRA[op](*arrays))


def evaluate(
    root: Node,
    *,
    axes: Mapping[str, npt.ArrayLike],
    values: Mapping[str, float],
    kernels: KernelCurves | None = None,
    partials: KernelPartials | None = None,
) -> Vector:
    """Evaluate an expression with numpy, taking kernel leaf values from ``kernels``.

    Args:
        root (Node): The expression, canonical or as written.
        axes (Mapping[str, npt.ArrayLike]): The points of each axis the tree reads; kernel
            leaves read the axis ``x``.
        values (Mapping[str, float]): A value for every parameter the tree reads.
        kernels (KernelCurves | None): The values of kernel leaves; needed when the tree holds
            one, e.g. `spectrafit.fitting._core.kernel_curves`.
        partials (KernelPartials | None): The kernel Jacobians; needed when the tree holds
            ``kernel_partial``, e.g. `spectrafit.fitting._core.kernel_partials`.

    Returns:
        Vector: The value; 0-d when the tree reads no axis and no kernel leaf.

    Raises:
        EvaluationError: The root is a comparison, an axis or parameter has no value, the
            tree holds ``kernel_partial`` without ``partials`` or a kernel leaf without
            ``kernels``, one component id has two kernel kinds, or ``kernels`` or ``partials``
            returns no array of the expected shape.

    Examples:
        >>> from spectrafit.model.ir.text import parse
        >>> evaluate(parse("2 * x + a.k"), axes={"x": [0.0, 1.0]}, values={"a.k": 0.5})
        array([0.5, 2.5])
    """
    if isinstance(root, OpNode) and is_comparison(root):
        problem = f"the root '{root.op}' is a comparison, which has no numeric value"
        raise EvaluationError(problem, _NEXT_STEP)
    order = _post_order(root)
    arrays = {name: np.asarray(points, dtype=np.float64) for name, points in axes.items()}
    known = _kernel_values(order, arrays, values, kernels)
    known |= _partial_values(order, arrays, values, partials)
    with np.errstate(all="ignore"):
        for node in order:
            if node.key not in known:
                known[node.key] = _value(node, known, arrays, values)
    return np.asarray(known[root.key], dtype=np.float64)


def _refuse(problem: str) -> NoReturn:
    """Raise the `EvaluationError` of one problem.

    Args:
        problem (str): What cannot be evaluated.
    """
    error = EvaluationError(problem, _NEXT_STEP)
    raise error


def _post_order(root: Node) -> list[Node]:
    """List the distinct nodes of a tree, every child before its parent.

    Args:
        root (Node): The root.

    Returns:
        list[Node]: Each Merkle key once; the root last. A kernel leaf or ``kernel_partial``
            is listed, its operands are not: core evaluates it whole.
    """
    order: list[Node] = []
    seen: set[str] = set()
    stack: list[tuple[Node, bool]] = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if ready:
            order.append(node)
        elif node.key not in seen:
            seen.add(node.key)
            stack.append((node, True))
            if isinstance(node, OpNode) and leaf_kernel(node) is None and not _is_partial(node):
                stack.extend((arg, False) for arg in reversed(node.args))
    return order


def _is_partial(node: Node) -> bool:
    """Tell whether a node is ``kernel_partial``.

    Args:
        node (Node): Any node.

    Returns:
        bool: True for a ``kernel_partial`` op.
    """
    return isinstance(node, OpNode) and node.op == KERNEL_PARTIAL.name


def _partial_target(node: OpNode) -> tuple[OpNode, int]:
    """Return the kernel leaf and the parameter index of a ``kernel_partial``.

    Args:
        node (OpNode): A ``kernel_partial`` node.

    Returns:
        tuple[OpNode, int]: The leaf and the column index.
    """
    match node.args:
        case (OpNode() as leaf, ConstNode(value=value)):
            return leaf, int(value)
        case _:
            _refuse("kernel_partial takes a kernel leaf and a constant index")


def _partial_values(
    order: list[Node],
    axes: Mapping[str, Vector],
    values: Mapping[str, float],
    partials: KernelPartials | None,
) -> dict[str, _Value]:
    """Evaluate every ``kernel_partial`` of a tree from one call of ``partials``.

    Args:
        order (list[Node]): The distinct nodes of the tree.
        axes (Mapping[str, Vector]): The axis points.
        values (Mapping[str, float]): The parameter values.
        partials (KernelPartials | None): The kernel Jacobian function.

    Returns:
        dict[str, _Value]: The column of every ``kernel_partial`` by its Merkle key.
    """
    nodes = [node for node in order if isinstance(node, OpNode) and _is_partial(node)]
    if not nodes:
        return {}
    leaves: dict[str, OpNode] = {}
    for node in nodes:
        leaf, _ = _partial_target(node)
        if leaves.setdefault(leaf_component(leaf), leaf).key != leaf.key:
            _refuse("one component id is a kernel leaf of two kinds; core node ids are unique")
    if partials is None:
        _refuse("the tree holds kernel_partial, so it needs a kernel Jacobian function")
    x = axes.get(KERNEL_AXIS)
    if x is None:
        _refuse(f"kernel_partial reads the axis '{KERNEL_AXIS}', which has no points")
    matrices = partials(tuple(leaves.values()), x, values)
    found: dict[str, _Value] = {}
    for node in nodes:
        leaf, index = _partial_target(node)
        component_id = leaf_component(leaf)
        matrix = matrices.get(component_id)
        expected = (np.size(x), len(leaf.args) - 1)
        if matrix is None or np.shape(matrix) != expected:
            _refuse(f"the kernel Jacobian function gave no matrix over x for '{component_id}'")
        column = np.asarray(matrix, dtype=np.float64)[:, index]
        found[node.key] = column.reshape(np.shape(x))
    return found


def _kernel_values(
    order: list[Node],
    axes: Mapping[str, Vector],
    values: Mapping[str, float],
    kernels: KernelCurves | None,
) -> dict[str, _Value]:
    """Evaluate every kernel leaf of a tree in one call of ``kernels``.

    Args:
        order (list[Node]): The distinct nodes of the tree.
        axes (Mapping[str, Vector]): The axis points.
        values (Mapping[str, float]): The parameter values.
        kernels (KernelCurves | None): The kernel function.

    Returns:
        dict[str, _Value]: The curve of every kernel leaf by its Merkle key.
    """
    leaves = {
        leaf_component(node): node
        for node in order
        if isinstance(node, OpNode) and leaf_kernel(node) is not None
    }
    if not leaves:
        return {}
    count = sum(1 for node in order if isinstance(node, OpNode) and leaf_kernel(node) is not None)
    if count != len(leaves):
        _refuse("one component id is a kernel leaf of two kinds; core node ids are unique")
    if kernels is None:
        _refuse("the tree holds kernel leaves, so it needs a kernels function")
    x = axes.get(KERNEL_AXIS)
    if x is None:
        _refuse(f"kernel leaves read the axis '{KERNEL_AXIS}', which has no points")
    curves = kernels(tuple(leaves.values()), x, values)
    found: dict[str, _Value] = {}
    for component_id, leaf in leaves.items():
        curve = curves.get(component_id)
        if curve is None or np.shape(curve) != np.shape(x):
            _refuse(f"the kernels function gave no curve over x for '{component_id}'")
        found[leaf.key] = np.asarray(curve, dtype=np.float64)
    return found


def _value(
    node: Node, known: Mapping[str, _Value], axes: Mapping[str, Vector], values: Mapping[str, float]
) -> _Value:
    """Evaluate one node whose children are evaluated.

    Args:
        node (Node): The node; no kernel leaf.
        known (Mapping[str, _Value]): The values by Merkle key so far.
        axes (Mapping[str, Vector]): The axis points.
        values (Mapping[str, float]): The parameter values.

    Returns:
        _Value: The value of the node.
    """
    if isinstance(node, ConstNode):
        return np.asarray(node.value, dtype=np.float64)
    if isinstance(node, ParamNode):
        value = values.get(node.name)
        if value is None:
            _refuse(f"the parameter '{node.name}' has no value")
        return np.asarray(value, dtype=np.float64)
    if isinstance(node, AxisNode):
        points = axes.get(node.name)
        if points is None:
            _refuse(f"the axis '{node.name}' has no points")
        return points
    return _ALGEBRA[node.op](*(known[arg.key] for arg in node.args))
