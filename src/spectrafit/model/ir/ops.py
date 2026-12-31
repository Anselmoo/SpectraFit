"""The op table of the IR: the 17 v0.1 algebra ops and the derivative extension.

Every algebra op carries an Array API name except `erf`, which is an extension. `kernel_partial`
is the one extra op that the derivative DAG needs for the partial derivative of a kernel leaf; it
is an extension too. Kernel ops (one per built line shape) live in `kernels.py`, are named by the
core wire string and are disjoint from these names. `MAX_ALGEBRA_OPS` counts algebra ops only.
"""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class OpGroup(StrEnum):
    """The group of an op in the op table.

    Members:
        ARITHMETIC: ``add``, ``multiply``, ``subtract``, ``negative``, ``divide``, ``pow``.
        ELEMENTWISE: ``exp``, ``log``, ``sin``, ``cos``, ``sqrt``, ``abs``, ``sign``, ``erf``.
        COMPARISON: ``greater``, ``greater_equal``; valid only as the condition of ``where``.
        SELECTION: ``where``.
        DERIVATIVE: ``kernel_partial``.
    """

    ARITHMETIC = "arithmetic"
    ELEMENTWISE = "elementwise"
    COMPARISON = "comparison"
    SELECTION = "selection"
    DERIVATIVE = "derivative"


class OpSpec(BaseModel):
    """One entry of the op table.

    Attributes:
        name (str): The op name, the Array API name where ``array_api`` is true.
        arity (int): Number of operands; the minimum for a variadic op.
        variadic (bool): True for the n-ary ops ``add`` and ``multiply``.
        array_api (bool): True if ``name`` is a function of the Array API standard.
        group (OpGroup): The group of the op.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    arity: int
    variadic: bool = False
    array_api: bool = True
    group: OpGroup


def _unary(name: str, *, array_api: bool = True) -> OpSpec:
    """Build the entry of a one-operand elementwise op.

    Args:
        name (str): The op name.
        array_api (bool): Whether ``name`` is an Array API function.

    Returns:
        OpSpec: The entry.
    """
    return OpSpec(name=name, arity=1, array_api=array_api, group=OpGroup.ELEMENTWISE)


#: The 17 v0.1 algebra ops: those of the Array API by group, then the extension `erf`.
ALGEBRA_OPS: tuple[OpSpec, ...] = (
    OpSpec(name="add", arity=2, variadic=True, group=OpGroup.ARITHMETIC),
    OpSpec(name="multiply", arity=2, variadic=True, group=OpGroup.ARITHMETIC),
    OpSpec(name="subtract", arity=2, group=OpGroup.ARITHMETIC),
    OpSpec(name="negative", arity=1, group=OpGroup.ARITHMETIC),
    OpSpec(name="divide", arity=2, group=OpGroup.ARITHMETIC),
    OpSpec(name="pow", arity=2, group=OpGroup.ARITHMETIC),
    _unary("exp"),
    _unary("log"),
    _unary("sin"),
    _unary("cos"),
    _unary("sqrt"),
    _unary("abs"),
    _unary("sign"),
    OpSpec(name="greater", arity=2, group=OpGroup.COMPARISON),
    OpSpec(name="greater_equal", arity=2, group=OpGroup.COMPARISON),
    OpSpec(name="where", arity=3, group=OpGroup.SELECTION),
    _unary("erf", array_api=False),
)

#: Partial derivative of a kernel leaf: operands the leaf node and a ``const`` index.
KERNEL_PARTIAL = OpSpec(name="kernel_partial", arity=2, array_api=False, group=OpGroup.DERIVATIVE)

#: The cap on the number of algebra ops.
MAX_ALGEBRA_OPS = 40


def op_spec(name: str) -> OpSpec | None:
    """Look up an algebra op or ``kernel_partial`` by name.

    Args:
        name (str): The op name.

    Returns:
        OpSpec | None: The entry, or None if ``name`` is not in the table.
    """
    for spec in (*ALGEBRA_OPS, KERNEL_PARTIAL):
        if spec.name == name:
            return spec
    return None
