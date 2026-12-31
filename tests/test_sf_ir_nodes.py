"""The four node models: identity by Merkle key and the rules construction checks."""

import hashlib
import math
from collections.abc import Callable

import pytest
from pydantic import ValidationError

from spectrafit.model.ir.kernels import KERNELS, KernelSpec
from spectrafit.model.ir.nodes import (
    AxisNode,
    ConstNode,
    Node,
    OpNode,
    ParamNode,
    apply,
    const,
    const_bits,
)

X = AxisNode(name="x")
AMPLITUDE = KERNELS[0].parameters[0]


def _leaf(kernel: KernelSpec, component: str = "k1") -> OpNode:
    """Build the kernel leaf of one component with its parameters in kernel order.

    Returns:
        OpNode: The leaf.
    """
    return apply(kernel.kind, X, *(ParamNode(name=f"{component}.{p}") for p in kernel.parameters))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_the_merkle_key_is_the_sha256_of_the_pre_image() -> None:
    parameter = ParamNode(name="a.b")
    constant = const(1.5)
    node = apply("add", X, parameter, constant)
    assert X.key == _sha("a:x")
    assert parameter.key == _sha("p:a.b")
    assert constant.key == _sha("c:3ff8000000000000")
    assert node.key == _sha(f"o:add({X.key},{parameter.key},{constant.key})")


@pytest.mark.parametrize(
    ("value", "bits"),
    [(1.0, "3ff0000000000000"), (-2.0, "c000000000000000"), (5e-324, "0000000000000001")],
)
def test_a_constant_pre_image_is_its_ieee_bits_in_16_hex_digits(value: float, bits: str) -> None:
    assert const_bits(value) == bits


def test_negative_zero_is_stored_as_zero() -> None:
    assert const(-0.0).key == const(0.0).key
    assert str(const(-0.0).value) == "0.0"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_constant_is_refused(value: float) -> None:
    with pytest.raises(ValidationError, match="finite number"):
        const(value)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: ParamNode(name="b"), "is not of the form <component id>.<parameter>"),
        (lambda: AxisNode(name="a.b"), "is not of the form a single identifier"),
        (lambda: AxisNode(name="sqrt"), "'sqrt' in 'sqrt' is a reserved name"),
        (lambda: apply("frobnicate", X), "unknown op 'frobnicate'"),
        (lambda: apply("add", X), "op 'add' takes 2 operands, got 1"),
        (lambda: apply("exp", X, X), "op 'exp' takes 1 operands, got 2"),
        (lambda: apply("where", X, X, X), "where takes a comparison as its condition"),
        (
            lambda: apply("exp", apply("greater", X, X)),
            "a comparison is valid only as the condition of where, not in 'exp'",
        ),
        (
            lambda: apply("where", apply("greater", X, X), apply("greater", X, X), X),
            "a comparison is valid only as the condition of where, not in 'where'",
        ),
    ],
)
def test_construction_refuses_a_broken_node(build: Callable[[], Node], message: str) -> None:
    with pytest.raises(ValidationError, match=message.replace("(", r"\(").replace(")", r"\)")):
        build()


@pytest.mark.parametrize("kernel", KERNELS, ids=lambda kernel: kernel.kind)
def test_a_kernel_leaf_reads_the_axis_and_its_own_parameters_in_order(kernel: KernelSpec) -> None:
    leaf = _leaf(kernel)
    names = [arg.name for arg in leaf.args if isinstance(arg, ParamNode)]
    assert names == [f"k1.{parameter}" for parameter in kernel.parameters]
    partial = apply("kernel_partial", leaf, const(len(kernel.parameters) - 1))
    assert partial.args[0].key == leaf.key


@pytest.mark.parametrize(
    ("operands", "message"),
    [
        (lambda p: (*p,), "takes the axis 'x' first"),
        (lambda p: (AxisNode(name="t"), *p), "takes the axis 'x' first"),
        (lambda p: (X, *p[:-1]), "of one component, in order"),
        (lambda p: (X, *p, ParamNode(name="k1.extra")), "of one component, in order"),
        (lambda p: (X, *reversed(p)), "of one component, in order"),
        (lambda p: (X, ParamNode(name=f"k2.{AMPLITUDE}"), *p[1:]), "of one component, in order"),
        (lambda p: (X, const(1.0), *p[1:]), "of one component, in order"),
        (lambda _: (), "takes the axis 'x' first"),
    ],
)
def test_a_kernel_leaf_with_foreign_missing_or_extra_operands_is_refused(
    operands: Callable[[tuple[ParamNode, ...]], tuple[Node, ...]], message: str
) -> None:
    gaussian = KERNELS[0]
    parameters = tuple(ParamNode(name=f"k1.{p}") for p in gaussian.parameters)
    args = operands(parameters)
    with pytest.raises(ValidationError, match=message):
        apply(gaussian.kind, *args)


@pytest.mark.parametrize(
    ("operands", "message"),
    [
        (lambda _: (X, const(0.0)), "takes a kernel leaf first"),
        (lambda leaf: (leaf, const(3.0)), r"takes a parameter index 0\.\.2 of 'gaussian'"),
        (lambda leaf: (leaf, const(-1.0)), "takes a parameter index"),
        (lambda leaf: (leaf, const(0.5)), "takes a parameter index"),
        (lambda leaf: (leaf, X), "takes a parameter index"),
    ],
)
def test_kernel_partial_needs_a_leaf_and_a_parameter_index(
    operands: Callable[[OpNode], tuple[Node, ...]], message: str
) -> None:
    args = operands(_leaf(KERNELS[0]))
    with pytest.raises(ValidationError, match=message):
        apply("kernel_partial", *args)


def test_equal_keys_mean_equal_nodes_and_a_dag_shares_them() -> None:
    first = apply("exp", X)
    second = apply("exp", AxisNode(name="x"))
    assert first.key == second.key
    shared = apply("multiply", first, second)
    assert shared.args[0].key == shared.args[1].key
    assert isinstance(ConstNode(value=2), ConstNode)


@pytest.mark.parametrize("deep", [False, True])
def test_a_copy_with_updated_fields_gets_the_key_of_its_content(*, deep: bool) -> None:
    """``model_copy(update=...)`` validates the copy and computes its key anew."""
    param = ParamNode(name="a.b")
    op = apply("add", AxisNode(name="x"), param)
    copies: list[tuple[Node, Node]] = [
        (param.model_copy(update={"name": "c.d"}, deep=deep), ParamNode(name="c.d")),
        (AxisNode(name="x").model_copy(update={"name": "y"}, deep=deep), AxisNode(name="y")),
        (const(1.0).model_copy(update={"value": -0.0}, deep=deep), const(0.0)),
        (op.model_copy(update={"op": "multiply"}, deep=deep), apply("multiply", *op.args)),
        (op.model_copy(deep=deep), op),
    ]
    for copied, expected in copies:
        assert copied.key == expected.key
        assert copied == expected
    with pytest.raises(ValidationError, match="finite"):
        const(1.0).model_copy(update={"value": math.inf})
    with pytest.raises(ValidationError, match="takes 1 operands"):
        op.model_copy(update={"op": "exp"})
    with pytest.raises(ValidationError, match="reserved"):
        param.model_copy(update={"name": "a.pi"})
