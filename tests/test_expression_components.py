"""Expressions over components and parameters.

The fixture: x in [0, 10] with 1001 points; ``peak1``..``peak3`` Gaussian
components, ``edge`` an ``arctan_step`` kernel leaf and ``bg`` a linear background, with fixed
parameters drawn from one seed. Widths and offsets keep every curve, product and quotient far
from the subnormal range, so the relative tolerance measures the composition and not an
underflow; ``edge`` and ``bg`` stay positive, so no sum cancels.

The reference curves come from spectrafit-core by another route than the evaluator's: one
single-component `FitModel` per component through `CoreEngine.evaluate`, against the one
``evaluate_components`` call behind `kernel_curves`. So a parameter handed to the wrong kernel
operand, or a curve handed to the wrong leaf, fails the comparison.
"""

from collections.abc import Callable, Mapping
from typing import Final

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from spectrafit.fitting._core import CoreEngine, kernel_curves
from spectrafit.fitting.types import FitData
from spectrafit.model.components import FitModel
from spectrafit.model.ir.canonical import canonical
from spectrafit.model.ir.components import kernel_leaf, leaf_component, leaf_kernel
from spectrafit.model.ir.evaluate import Vector, evaluate
from spectrafit.model.ir.hashing import expression_hash
from spectrafit.model.ir.kernels import kernel_spec
from spectrafit.model.ir.limits import ExpressionLimitError
from spectrafit.model.ir.nodes import AxisNode, Node, OpNode, ParamNode
from spectrafit.model.ir.text import parse
from spectrafit.model.ir.trace import Operand, trace

POINTS: Final = 1001
X: Final = np.linspace(0.0, 10.0, POINTS)
SEED: Final = 20261126
RTOL: Final = 1e-12

#: The model context of both doors: the kernel kind of each component id.
COMPONENTS: Final = {
    "peak1": "gaussian",
    "peak2": "gaussian",
    "peak3": "gaussian",
    "edge": "arctan_step",
    "bg": "linear",
}

#: The draw range of each kernel parameter by kind.
RANGES: Final[dict[str, dict[str, tuple[float, float]]]] = {
    "gaussian": {"amplitude": (1.0, 3.0), "center": (3.0, 7.0), "sigma": (2.0, 3.0)},
    "arctan_step": {"amplitude": (0.5, 1.5), "center": (3.0, 7.0), "sigma": (0.5, 1.5)},
    "linear": {"slope": (0.05, 0.2), "intercept": (0.5, 1.0)},
}

type Curves = Mapping[str, Vector]
"""The reference curve of each component by id."""

CURVES_SUM: Final = "(peak1 + peak2) * edge + bg"
CURVES_RATIO: Final = "peak1 * peak2 / peak3"
CURVE_AND_SCALAR: Final = "peak1 * peak2.center + bg"

#: The Python door of each formula, with component stand-ins.
PYTHON: Final[dict[str, Callable[..., Operand]]] = {
    CURVES_SUM: lambda peak1, peak2, edge, bg: (peak1 + peak2) * edge + bg,
    CURVES_RATIO: lambda peak1, peak2, peak3: peak1 * peak2 / peak3,
    CURVE_AND_SCALAR: lambda peak1, peak2, bg: peak1 * peak2.center + bg,
}

#: The numpy composition of each formula over the reference curves and the parameter values.
NUMPY: Final[dict[str, Callable[[Curves, Mapping[str, float]], Vector]]] = {
    CURVES_SUM: lambda c, _: (c["peak1"] + c["peak2"]) * c["edge"] + c["bg"],
    CURVES_RATIO: lambda c, _: c["peak1"] * c["peak2"] / c["peak3"],
    CURVE_AND_SCALAR: lambda c, v: c["peak1"] * v[_name("peak2", "center")] + c["bg"],
}


def _name(component_id: str, parameter: str) -> str:
    """Join a qualified parameter name.

    Args:
        component_id (str): The component id.
        parameter (str): The parameter.

    Returns:
        str: ``<component id>.<parameter>``.
    """
    return f"{component_id}.{parameter}"


def _draw(unit: Callable[[], float]) -> dict[str, float]:
    """Draw a value for every parameter of the fixture.

    Args:
        unit (Callable[[], float]): A source of numbers in [0, 1].

    Returns:
        dict[str, float]: The values by qualified name.
    """
    values: dict[str, float] = {}
    for component_id, kind in COMPONENTS.items():
        for parameter, (low, high) in RANGES[kind].items():
            values[_name(component_id, parameter)] = low + (high - low) * unit()
    return values


def _seeded_values() -> dict[str, float]:
    """Return the fixed parameter values of the fixture, from `SEED`.

    Returns:
        dict[str, float]: The values by qualified name.
    """
    rng = np.random.default_rng(SEED)
    return _draw(lambda: float(rng.random()))


def _reference_curves(values: Mapping[str, float]) -> dict[str, Vector]:
    """Evaluate each component alone, as a one-component model through `CoreEngine`.

    Args:
        values (Mapping[str, float]): The parameter values.

    Returns:
        dict[str, Vector]: The curve of each component by id.
    """
    data = FitData(
        x=tuple(float(point) for point in X), y=(0.0,) * POINTS, axis_unit="1", value_unit="1"
    )
    curves: dict[str, Vector] = {}
    for component_id, kind in COMPONENTS.items():
        names = {parameter: _name(component_id, parameter) for parameter in RANGES[kind]}
        component: dict[str, object] = {"kind": kind, "id": component_id}
        component |= {parameter: {"value": values[name]} for parameter, name in names.items()}
        model = FitModel.model_validate({"components": [component]})
        own = {name: values[name] for name in names.values()}
        curves[component_id] = CoreEngine().evaluate(model, data, own)
    return curves


def _both_doors(formula: str) -> tuple[Node, Node]:
    """Read a formula through the string door and the Python door.

    Args:
        formula (str): A formula of `PYTHON`.

    Returns:
        tuple[Node, Node]: The canonical trees of the string door and of the Python door.
    """
    from_text = canonical(parse(formula, components=COMPONENTS))
    return from_text, trace(PYTHON[formula], components=COMPONENTS)


def _kernel_leaves(root: Node) -> dict[str, OpNode]:
    """Find the kernel leaves of a tree.

    Args:
        root (Node): The root.

    Returns:
        dict[str, OpNode]: The leaves by component id.
    """
    found: dict[str, OpNode] = {}
    stack = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, OpNode) and leaf_kernel(node) is not None:
            found[leaf_component(node)] = node
        elif isinstance(node, OpNode):
            stack.extend(node.args)
    return found


def _assert_matches_numpy(got: Vector, expected: Vector) -> None:
    """Require a finite curve equal to the numpy composition to `RTOL` at every point.

    Args:
        got (Vector): The evaluator's curve.
        expected (Vector): The numpy composition.
    """
    assert got.shape == (POINTS,)
    assert np.all(np.isfinite(got))
    assert np.all(np.isfinite(expected))
    np.testing.assert_allclose(got, expected, rtol=RTOL, atol=0.0)


@pytest.mark.parametrize("formula", [CURVES_SUM, CURVES_RATIO])
def test_component_expressions_hash_alike_through_both_doors(formula: str) -> None:
    """Both doors give one hash, and every component is its own kernel leaf.

    Each leaf is the op of its kind with the axis ``x`` and then its own parameters in
    kernel order, never sorted.

    Args:
        formula (str): A formula of component curves.
    """
    from_text, from_python = _both_doors(formula)
    assert expression_hash(from_text) == expression_hash(from_python)
    assert from_text.key == from_python.key
    leaves = _kernel_leaves(from_text)
    used = {name for name in COMPONENTS if name in formula}
    assert set(leaves) == used
    for component_id, leaf in leaves.items():
        kind = COMPONENTS[component_id]
        spec = kernel_spec(kind)
        assert spec is not None
        assert leaf.op == kind
        parameters = tuple(ParamNode(name=_name(component_id, p)) for p in spec.parameters)
        assert leaf.args == (AxisNode(name="x"), *parameters)


@pytest.mark.parametrize("formula", [CURVES_SUM, CURVES_RATIO])
def test_component_expressions_evaluate_to_the_numpy_composition(formula: str) -> None:
    """Each tree evaluates to the numpy composition of the component curves at every point.

    Args:
        formula (str): A formula of component curves.
    """
    values = _seeded_values()
    expected = NUMPY[formula](_reference_curves(values), values)
    for tree in _both_doors(formula):
        got = evaluate(tree, axes={"x": X}, values=values, kernels=kernel_curves)
        _assert_matches_numpy(got, expected)


def test_a_parameter_beside_curves_is_a_scalar_parameter_leaf() -> None:
    """``peak2.center`` is a scalar parameter leaf of the product, and the value is numpy's."""
    values = _seeded_values()
    from_text, from_python = _both_doors(CURVE_AND_SCALAR)
    assert expression_hash(from_text) == expression_hash(from_python)
    center = ParamNode(name=_name("peak2", "center"))
    assert center in kernel_leaf("peak2", "gaussian").args
    assert set(_kernel_leaves(from_text)) == {"peak1", "bg"}
    assert isinstance(from_text, OpNode)
    assert from_text.op == "add"
    products = [arg for arg in from_text.args if isinstance(arg, OpNode) and arg.op == "multiply"]
    assert len(products) == 1
    assert center in products[0].args
    scalar = evaluate(center, axes={"x": X}, values=values, kernels=kernel_curves)
    assert scalar.shape == ()
    assert float(scalar) == values[center.name]
    expected = NUMPY[CURVE_AND_SCALAR](_reference_curves(values), values)
    got = evaluate(from_text, axes={"x": X}, values=values, kernels=kernel_curves)
    _assert_matches_numpy(got, expected)


@settings(max_examples=25, deadline=None)
@given(units=st.lists(st.floats(0.0, 1.0), min_size=14, max_size=14))
def test_every_draw_of_the_fixture_evaluates_to_the_numpy_composition(
    units: list[float],
) -> None:
    """For any parameter values inside the fixture's ranges, all three formulas match numpy.

    Args:
        units (list[float]): One number in [0, 1] per parameter of the fixture.
    """
    source = iter(units)
    values = _draw(lambda: next(source))
    curves = _reference_curves(values)
    for formula in PYTHON:
        tree = canonical(parse(formula, components=COMPONENTS))
        got = evaluate(tree, axes={"x": X}, values=values, kernels=kernel_curves)
        _assert_matches_numpy(got, NUMPY[formula](curves, values))


@pytest.mark.parametrize(
    ("open_text", "close_text", "levels"), [("(", ")", 997), ("exp(", ")", 62), ("-", "", 1995)]
)
def test_a_component_nested_to_the_bound_is_its_kernel_leaf_and_one_level_more_is_refused(
    open_text: str, close_text: str, levels: int
) -> None:
    """The context resolves a component at the limit; one level more is the typed error.

    A kernel leaf is two levels deep, so 62 calls reach the depth limit; parentheses and signs
    make no level and reach the character limit first.

    Args:
        open_text (str): The text that opens one nesting level.
        close_text (str): The text that closes it.
        levels (int): The most levels within the limits.
    """
    deepest = open_text * levels + "peak1" + close_text * levels
    leaves = _kernel_leaves(parse(deepest, components=COMPONENTS))
    assert set(leaves) == {"peak1"}
    assert leaves["peak1"] == kernel_leaf("peak1", "gaussian")
    too_deep = open_text * (levels + 1) + "peak1" + close_text * (levels + 1)
    with pytest.raises(ExpressionLimitError, match=r"above the (depth|characters) limit"):
        parse(too_deep, components=COMPONENTS)


def test_the_context_is_read_by_id_whatever_its_order() -> None:
    """Each id resolves to its own kind, and the order of the mapping changes no hash."""
    reordered = dict(reversed(list(COMPONENTS.items())))
    for formula in PYTHON:
        assert parse(formula, components=COMPONENTS).key == parse(formula, components=reordered).key
    leaves = _kernel_leaves(parse("peak1 + edge + bg", components=reordered))
    assert {name: leaf.op for name, leaf in leaves.items()} == {
        "peak1": "gaussian",
        "edge": "arctan_step",
        "bg": "linear",
    }
