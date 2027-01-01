"""Components as kernel leaves, shared by both doors.

A component of an expression is one opaque kernel leaf: the `op` named by the core wire string
of its kind, whose operands are the axis ``x`` and then the component's own parameter leaves in
the kernel's parameter order, never sorted. The doors learn the kind of each component from a
model context, a mapping of component id to kernel kind (`ComponentKinds`). Both doors build a
leaf with `kernel_leaf` only, so the string door and the Python door write the same node.

A component id is one identifier and no reserved spelling, like an axis name. The parameter
leaves of a kernel leaf come from the SF2 component class of its kind: its parameter fields in
declaration order, each named by `spectrafit.model.components.qualified`, the one builder of a
qualified name.
"""

from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter

from spectrafit.model.components import (
    ComponentModel,
    FitModel,
    component_parameters,
    qualified,
)
from spectrafit.model.ir.canonical import canonical
from spectrafit.model.ir.kernels import KERNELS, KernelSpec, kernel_spec
from spectrafit.model.ir.nodes import (
    KERNEL_AXIS,
    AxisNode,
    Node,
    OpNode,
    ParamNode,
    apply,
    name_problem,
)

type ComponentKinds = Mapping[str, str]
"""The model context of a door: the kernel kind of each component id."""

_COMPONENT: Final = TypeAdapter[ComponentModel](ComponentModel)


def component_problem(component_id: str, kind: str, axes: tuple[str, ...]) -> str | None:
    """Say why a component id and kind cannot enter a door, or return None if they can.

    Args:
        component_id (str): The component id.
        kind (str): Its kernel kind.
        axes (tuple[str, ...]): The axis names declared in the same door.

    Returns:
        str | None: The reason in a short English phrase, or None.

    Examples:
        >>> component_problem("peak1", "gaussian", ("x",)) is None
        True
        >>> component_problem("x", "linear", ("x",))
        "component id 'x' is also a declared axis"
    """
    problem = name_problem(component_id, qualified=False)
    if problem is not None:
        return f"component id {problem}"
    if kernel_spec(kind) is None:
        kinds = ", ".join(spec.kind for spec in KERNELS)
        return f"component '{component_id}' has the kind '{kind}', no kernel; kernels: {kinds}"
    if component_id in axes:
        return f"component id '{component_id}' is also a declared axis"
    if KERNEL_AXIS not in axes:
        return f"component '{component_id}' reads the axis '{KERNEL_AXIS}', which is not declared"
    return None


def kernel_leaf(component_id: str, kind: str) -> OpNode:
    """Build the kernel leaf of one component.

    Args:
        component_id (str): The component id.
        kind (str): Its kernel kind, a kind of the kernel table.

    Returns:
        OpNode: ``<kind>(x, <id>.<p1>, <id>.<p2>, ...)`` in kernel parameter order.

    Raises:
        ValueError: The kind is not in the kernel table, or the id is not a valid component id
            (Pydantic's `ValidationError`) or name part.

    Examples:
        >>> from spectrafit.model.ir.text import render
        >>> render(kernel_leaf("bg", "linear"))
        'linear(x, bg.slope, bg.intercept)'
    """
    spec = kernel_spec(kind)
    if spec is None:
        message = f"'{kind}' is not a kernel kind"
        raise ValueError(message)
    fields = {name: {"value": 0.0} for name in spec.parameters}
    component = _COMPONENT.validate_python({"kind": kind, "id": component_id} | fields)
    parameters = (
        ParamNode(name=qualified(component, name)) for name, _ in component_parameters(component)
    )
    return OpNode(op=kind, args=(AxisNode(name=KERNEL_AXIS), *parameters))


def model_expression(model: FitModel) -> Node:
    """Write a fit model as its canonical expression: the sum of its components' kernel leaves.

    The order of the components does not matter, as the canonical form sorts the sum. Start
    values, bounds, vary flags and ties are not part of an expression.

    Args:
        model (FitModel): The model.

    Returns:
        Node: The canonical root.

    Raises:
        ValueError: A component id is a reserved name of sf-ir, e.g. ``exp``.

    Examples:
        >>> from spectrafit.model.components import ConstantBackground, ParameterSpec
        >>> from spectrafit.model.ir.text import render
        >>> bg = ConstantBackground(id="bg", c=ParameterSpec(value=1.0))
        >>> render(model_expression(FitModel(components=(bg,))))
        'constant(x, bg.c)'
    """  # noqa: DOC502  # raised by kernel_leaf
    leaves = [kernel_leaf(component.id, component.kind) for component in model.components]
    return canonical(leaves[0] if len(leaves) == 1 else apply("add", *leaves))


def leaf_kernel(node: Node) -> KernelSpec | None:
    """Return the kernel of a kernel leaf.

    Args:
        node (Node): Any node.

    Returns:
        KernelSpec | None: The kernel, or None if the node is no kernel leaf.
    """
    return kernel_spec(node.op) if isinstance(node, OpNode) else None


def leaf_component(leaf: OpNode) -> str:
    """Return the component id of a kernel leaf, read from its first parameter.

    Args:
        leaf (OpNode): A kernel leaf; construction guarantees that all its parameters belong
            to one component.

    Returns:
        str: The component id.
    """
    return next(arg.name.split(".")[0] for arg in leaf.args if isinstance(arg, ParamNode))
