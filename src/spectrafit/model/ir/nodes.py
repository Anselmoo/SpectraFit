"""The node kinds of the IR and the four node models.

A node is a frozen Pydantic value. Its identity is its Merkle key: the SHA-256 hex digest of
its pre-image, where an `op` names its children by their keys. Two nodes with the same key are the
same expression, so a tree that holds one subtree twice is a hash-consed DAG without any intern
table. Construction checks every rule that a single node can
check: finite constants, the name form, op arity, kernel operands and that a comparison is only
the condition of `where`. Canonical form, display and hash live in their own modules.
"""

import hashlib
import re
import struct
from collections.abc import Mapping
from enum import StrEnum
from typing import Literal, Self, override

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from spectrafit.model.ir.kernels import KernelSpec, kernel_spec
from spectrafit.model.ir.ops import ALGEBRA_OPS, KERNEL_PARTIAL, OpGroup, op_spec


class NodeKind(StrEnum):
    """The four kinds of IR node; nothing else is a node.

    Members:
        PARAM: A model parameter, named ``<component id>.<parameter>``.
        AXIS: A coordinate axis such as ``x``.
        CONST: A finite float64 constant.
        OP: An operation over ordered child nodes, named in the op table; a component is an
            ``op`` named after its kernel kind (kernel table), never a fifth kind.
    """

    PARAM = "param"
    AXIS = "axis"
    CONST = "const"
    OP = "op"


#: Spellings of the string door that no name part may take: the function names, the
#: alias `square`, `where`, the constant `pi` and `inf`, which is refused, never a name.
RESERVED_NAMES: frozenset[str] = frozenset(
    {
        *(spec.name for spec in ALGEBRA_OPS if spec.group is OpGroup.ELEMENTWISE),
        "square",
        "where",
        "pi",
        "inf",
    }
)

#: The axis every kernel leaf reads.
KERNEL_AXIS = "x"

_PART = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_COMPARISONS = frozenset(spec.name for spec in ALGEBRA_OPS if spec.group is OpGroup.COMPARISON)
_WHERE = "where"


def name_problem(name: str, *, qualified: bool) -> str | None:
    """Say why a name cannot name a parameter or an axis, or return None if it can.

    A parameter name is ``<component id>.<parameter>``: exactly two identifier parts. An axis name
    is one identifier. No part may be a reserved spelling; reservation applies to each dotted part,
    so ``exp.center`` and ``peak1.pi`` are refused.

    Args:
        name (str): The name to check.
        qualified (bool): True for a parameter name, False for an axis name.

    Returns:
        str | None: The reason in a short English phrase, or None for a valid name.
    """
    parts = name.split(".")
    if len(parts) != (2 if qualified else 1):
        form = "<component id>.<parameter>" if qualified else "a single identifier"
        return f"'{name}' is not of the form {form}"
    for part in parts:
        if _PART.fullmatch(part) is None:
            return f"'{part}' in '{name}' is not an identifier"
        if part in RESERVED_NAMES:
            return f"'{part}' in '{name}' is a reserved name"
    return None


def _merkle(pre_image: str) -> str:
    """Return the Merkle key of a pre-image.

    Args:
        pre_image (str): The pre-image of a node.

    Returns:
        str: The SHA-256 hex digest of its UTF-8 bytes.
    """
    return hashlib.sha256(pre_image.encode()).hexdigest()


def const_bits(value: float) -> str:
    """Return the IEEE-754 bit pattern of a float as 16 lower-case hex digits.

    This is Rust's ``format!("{:016x}", value.to_bits())``, so a port hashes alike.

    Args:
        value (float): The constant.

    Returns:
        str: The big-endian bit pattern in hex.

    Examples:
        >>> const_bits(1.0)
        '3ff0000000000000'
    """
    return struct.pack(">d", value).hex()


type Node = ParamNode | AxisNode | ConstNode | OpNode
"""Any IR node."""


def _validated_copy[Model: BaseModel](
    node: Model, *, update: Mapping[str, object] | None = None, deep: bool = False
) -> Model:
    """Copy a node and validate the copy, which computes its Merkle key again.

    The ``model_copy`` of every node model: Pydantic's own copy keeps the private key of the
    original, so an updated copy would carry a stale key. A field update that breaks a node rule
    raises Pydantic's ``ValidationError``.

    Args:
        node (Model): The node, bound as `self` of `model_copy`.
        update (Mapping[str, object] | None): New values of fields.
        deep (bool): Whether to copy the fields deeply first.

    Returns:
        Model: The validated copy.
    """
    copied = BaseModel.model_copy(node, update=update, deep=deep)
    return type(node).model_validate(dict(copied))


class ParamNode(BaseModel):
    """A model parameter leaf; pre-image ``p:<name>``.

    Attributes:
        kind (Literal[NodeKind.PARAM]): The node kind.
        name (str): The qualified name ``<component id>.<parameter>``.
        _key (str): The Merkle key, set once after validation.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[NodeKind.PARAM] = NodeKind.PARAM
    name: str
    _key: str = PrivateAttr(default="")

    model_copy = _validated_copy

    @field_validator("name")
    @classmethod
    def _valid_name(cls, name: str) -> str:
        """Refuse a name that is not ``<component id>.<parameter>``.

        Args:
            name (str): The name.

        Returns:
            str: The same name.

        Raises:
            ValueError: The name has another form or a reserved part.
        """
        problem = name_problem(name, qualified=True)
        if problem is not None:
            raise ValueError(problem)
        return name

    @override
    def model_post_init(self, context: object, /) -> None:
        """Compute the Merkle key once.

        Args:
            context (object): Unused Pydantic validation context.
        """
        self._key = _merkle(f"p:{self.name}")

    @property
    def key(self) -> str:
        """str: The Merkle key, the node's identity."""
        return self._key


class AxisNode(BaseModel):
    """A coordinate axis leaf; pre-image ``a:<name>``.

    Attributes:
        kind (Literal[NodeKind.AXIS]): The node kind.
        name (str): The axis name, one identifier such as ``x``.
        _key (str): The Merkle key, set once after validation.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[NodeKind.AXIS] = NodeKind.AXIS
    name: str
    _key: str = PrivateAttr(default="")

    model_copy = _validated_copy

    @field_validator("name")
    @classmethod
    def _valid_name(cls, name: str) -> str:
        """Refuse a name that is not one unreserved identifier.

        Args:
            name (str): The name.

        Returns:
            str: The same name.

        Raises:
            ValueError: The name is dotted, not an identifier or reserved.
        """
        problem = name_problem(name, qualified=False)
        if problem is not None:
            raise ValueError(problem)
        return name

    @override
    def model_post_init(self, context: object, /) -> None:
        """Compute the Merkle key once.

        Args:
            context (object): Unused Pydantic validation context.
        """
        self._key = _merkle(f"a:{self.name}")

    @property
    def key(self) -> str:
        """str: The Merkle key, the node's identity."""
        return self._key


class ConstNode(BaseModel):
    """A finite float64 constant leaf; pre-image ``c:<IEEE-754 bits as 16 hex digits>``.

    ``-0.0`` is stored as ``0.0``, so the two spellings of zero are one node. NaN and infinity
    are refused.

    Attributes:
        kind (Literal[NodeKind.CONST]): The node kind.
        value (float): The finite value.
        _key (str): The Merkle key, set once after validation.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[NodeKind.CONST] = NodeKind.CONST
    value: float = Field(allow_inf_nan=False)
    _key: str = PrivateAttr(default="")

    model_copy = _validated_copy

    @field_validator("value")
    @classmethod
    def _positive_zero(cls, value: float) -> float:
        """Store ``-0.0`` as ``0.0``.

        Args:
            value (float): The finite value.

        Returns:
            float: The value, with a negative zero made positive.
        """
        return value + 0.0

    @override
    def model_post_init(self, context: object, /) -> None:
        """Compute the Merkle key once.

        Args:
            context (object): Unused Pydantic validation context.
        """
        self._key = _merkle(f"c:{const_bits(self.value)}")

    @property
    def key(self) -> str:
        """str: The Merkle key, the node's identity."""
        return self._key


class OpNode(BaseModel):
    """An op over ordered children; pre-image ``o:<op>(<child keys joined by ",">)``.

    The op is an algebra op, ``kernel_partial`` or a kernel kind. A kernel leaf takes the axis
    ``x`` and then one parameter of a single component per kernel parameter, in kernel order,
    never sorted. ``kernel_partial`` takes a kernel leaf and the integral ``const``
    index of a kernel parameter. A comparison may only be the first operand of ``where``, and
    that operand must be a comparison.

    Attributes:
        kind (Literal[NodeKind.OP]): The node kind.
        op (str): The op name.
        args (tuple[Node, ...]): The operands, in order.
        _key (str): The Merkle key, set once from the children's keys.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[NodeKind.OP] = NodeKind.OP
    op: str
    args: tuple[Node, ...]
    _key: str = PrivateAttr(default="")

    model_copy = _validated_copy

    @model_validator(mode="after")
    def _valid_operands(self) -> Self:
        """Refuse an unknown op, a wrong operand count or a misplaced operand.

        Returns:
            Self: The node.

        Raises:
            ValueError: The op or its operands break a rule of the class docstring.
        """
        problem = _operand_problem(self.op, self.args)
        if problem is not None:
            raise ValueError(problem)
        return self

    @override
    def model_post_init(self, context: object, /) -> None:
        """Compute the Merkle key once, from the keys of the children.

        Args:
            context (object): Unused Pydantic validation context.
        """
        children = ",".join(arg.key for arg in self.args)
        self._key = _merkle(f"o:{self.op}({children})")

    @property
    def key(self) -> str:
        """str: The Merkle key, the node's identity."""
        return self._key


OpNode.model_rebuild()


def is_comparison(node: Node) -> bool:
    """Tell whether a node is a comparison op.

    Args:
        node (Node): The node.

    Returns:
        bool: True for ``greater`` and ``greater_equal``.
    """
    return isinstance(node, OpNode) and node.op in _COMPARISONS


def _operand_problem(op: str, args: tuple[Node, ...]) -> str | None:
    """Check the operands of one op node.

    Args:
        op (str): The op name.
        args (tuple[Node, ...]): The operands.

    Returns:
        str | None: The broken rule, or None.
    """
    kernel = kernel_spec(op)
    if kernel is not None:
        return _kernel_problem(kernel, args)
    spec = op_spec(op)
    if spec is None:
        return f"unknown op '{op}'"
    if (len(args) < spec.arity) if spec.variadic else (len(args) != spec.arity):
        return f"op '{op}' takes {spec.arity} operands, got {len(args)}"
    return _partial_problem(args) if spec is KERNEL_PARTIAL else _condition_problem(op, args)


def _condition_problem(op: str, args: tuple[Node, ...]) -> str | None:
    """Check that a comparison is exactly the condition of ``where``.

    Args:
        op (str): The op name.
        args (tuple[Node, ...]): The operands.

    Returns:
        str | None: The broken rule, or None.
    """
    for index, arg in enumerate(args):
        condition = op == _WHERE and index == 0
        if condition and not is_comparison(arg):
            return "where takes a comparison as its condition"
        if is_comparison(arg) and not condition:
            return f"a comparison is valid only as the condition of where, not in '{op}'"
    return None


def _kernel_problem(kernel: KernelSpec, args: tuple[Node, ...]) -> str | None:
    """Check that a kernel leaf reads the axis and its own component's parameters in order.

    Args:
        kernel (KernelSpec): The kernel of the leaf.
        args (tuple[Node, ...]): The operands.

    Returns:
        str | None: The broken rule, or None.
    """
    head, *params = args or (None,)
    if not isinstance(head, AxisNode) or head.name != KERNEL_AXIS:
        return f"kernel '{kernel.kind}' takes the axis '{KERNEL_AXIS}' first"
    parts = [arg.name.split(".") if isinstance(arg, ParamNode) else ["", ""] for arg in params]
    components = {component for component, _ in parts}
    if len(components) != 1 or tuple(name for _, name in parts) != kernel.parameters:
        listed = ", ".join(kernel.parameters)
        return f"kernel '{kernel.kind}' takes the parameters {listed} of one component, in order"
    return None


def _partial_problem(args: tuple[Node, ...]) -> str | None:
    """Check that ``kernel_partial`` names a kernel leaf and one of its parameter indices.

    Args:
        args (tuple[Node, ...]): The two operands.

    Returns:
        str | None: The broken rule, or None.
    """
    leaf, index = args
    kernel = kernel_spec(leaf.op) if isinstance(leaf, OpNode) else None
    if kernel is None:
        return "kernel_partial takes a kernel leaf first"
    count = len(kernel.parameters)
    if not (isinstance(index, ConstNode) and index.value.is_integer() and 0 <= index.value < count):
        return f"kernel_partial takes a parameter index 0..{count - 1} of '{kernel.kind}'"
    return None


def const(value: float) -> ConstNode:
    """Build a constant node.

    Args:
        value (float): A finite value.

    Returns:
        ConstNode: The node.
    """
    return ConstNode(value=value)


def apply(op: str, *args: Node) -> OpNode:
    """Build an op node.

    Args:
        op (str): The op name.
        *args (Node): The operands, in order.

    Returns:
        OpNode: The node.
    """
    return OpNode(op=op, args=args)
