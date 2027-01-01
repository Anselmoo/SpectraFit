"""The sf-ir numpy evaluator and the component spelling of both doors.

The formulas of components are tested in `tests/test_expression_components.py`. These tests pin
the parts around them: the numpy function of every algebra op, IEEE-754 results without a warning
(pytest turns warnings into errors), one kernel call per tree, the refusals of the evaluator, of
`kernel_curves` and of the two doors, and the component context rules.
"""

import math
from collections.abc import Callable, Mapping
from typing import Final

import numpy as np
import pytest

import spectrafit.fitting._core as core_adapter
from spectrafit.fitting._core import kernel_curves
from spectrafit.fitting.types import FitError
from spectrafit.model.ir.canonical import canonical
from spectrafit.model.ir.components import component_problem, kernel_leaf, leaf_component
from spectrafit.model.ir.evaluate import EvaluationError, Vector, evaluate
from spectrafit.model.ir.nodes import AxisNode, Node, OpNode, ParamNode, apply, const
from spectrafit.model.ir.text import ExpressionSyntaxError, parse, render
from spectrafit.model.ir.trace import Traced, TracingError, trace

X: Final = np.array([0.25, 0.5, 1.5, 2.0])
PARAMETER: Final = "a.k"
K: Final = 0.75


def _name(component_id: str, parameter: str) -> str:
    """Join a qualified parameter name.

    Args:
        component_id (str): The component id.
        parameter (str): The parameter.

    Returns:
        str: ``<component id>.<parameter>``.
    """
    return f"{component_id}.{parameter}"


#: Each algebra op over ``x`` and the parameter, as text, and its numpy value.
ALGEBRA: Final[dict[str, tuple[str, Callable[[Vector], Vector]]]] = {
    "add": ("x + a.k + 1", lambda x: x + K + 1.0),
    "multiply": ("x * a.k * 2", lambda x: x * K * 2.0),
    "subtract": ("x - a.k", lambda x: x - K),
    "negative": ("-x", lambda x: -x),
    "divide": ("x / a.k", lambda x: x / K),
    "pow": ("x ** a.k", lambda x: x**K),
    "exp": ("exp(x)", np.exp),
    "log": ("log(x)", np.log),
    "sin": ("sin(x)", np.sin),
    "cos": ("cos(x)", np.cos),
    "sqrt": ("sqrt(x)", np.sqrt),
    "abs": ("abs(x - 1)", lambda x: np.abs(x - 1.0)),
    "sign": ("sign(x - 1)", lambda x: np.sign(x - 1.0)),
    "erf": ("erf(x)", lambda x: np.array([math.erf(v) for v in x])),
    "greater": ("where(x > 1, x, a.k)", lambda x: np.where(x > 1.0, x, K)),
    "greater_equal": ("where(x >= 1.5, x, a.k)", lambda x: np.where(x >= 1.5, x, K)),
}


class _Recorder:
    """A `KernelCurves` stand-in that records its calls and returns ones.

    Attributes:
        calls (list[tuple[str, ...]]): The component ids of every call.
        values (list[Mapping[str, float]]): The parameter values of every call.
        curves (dict[str, Vector] | None): A fixed answer instead of ones, if set.
    """

    def __init__(self, curves: dict[str, Vector] | None = None) -> None:
        """Start with no calls.

        Args:
            curves (dict[str, Vector] | None): A fixed answer instead of ones.
        """
        self.calls: list[tuple[str, ...]] = []
        self.values: list[Mapping[str, float]] = []
        self.curves = curves

    def __call__(
        self, leaves: tuple[OpNode, ...], x: Vector, values: Mapping[str, float]
    ) -> Mapping[str, Vector]:
        """Record the call and answer.

        Args:
            leaves (tuple[OpNode, ...]): The kernel leaves.
            x (Vector): The axis points.
            values (Mapping[str, float]): The parameter values.

        Returns:
            Mapping[str, Vector]: The fixed answer, or ones over ``x`` for every leaf.
        """
        ids = tuple(leaf_component(leaf) for leaf in leaves)
        self.calls.append(ids)
        self.values.append(values)
        if self.curves is not None:
            return self.curves
        return {component_id: np.ones_like(x) for component_id in ids}


@pytest.mark.parametrize("op", list(ALGEBRA))
def test_every_algebra_op_is_its_numpy_function(op: str) -> None:
    """Each op of the table evaluates to numpy's value, as written and canonical.

    Args:
        op (str): The op.
    """
    text, expected = ALGEBRA[op]
    tree = parse(text)
    for root in (tree, canonical(tree)):
        got = evaluate(root, axes={"x": X}, values={PARAMETER: K})
        np.testing.assert_allclose(got, expected(X), rtol=1e-15, atol=0.0)


def test_division_by_zero_and_log_of_a_negative_follow_ieee_without_a_warning() -> None:
    """``1 / (x - x)`` is inf and ``log(-x)`` NaN; pytest would turn a warning into an error."""
    got = evaluate(parse("1 / (x * 0) + log(-x)"), axes={"x": X}, values={})
    assert np.all(np.isnan(got))
    assert np.all(np.isinf(evaluate(apply("divide", const(1.0), const(0.0)), axes={}, values={})))


def test_a_tree_without_an_axis_is_a_scalar() -> None:
    """A tree of parameters and constants evaluates to a 0-d float64 array."""
    got = evaluate(parse("a.k * 2"), axes={}, values={PARAMETER: K})
    assert got.shape == ()
    assert got.dtype == np.float64
    assert float(got) == 1.5


def test_all_leaves_of_a_tree_go_to_the_kernel_function_in_one_call() -> None:
    """A shared leaf is evaluated once; a tree without leaves never calls the function."""
    context = {"p": "gaussian", "q": "lorentzian"}
    kernels = _Recorder()
    tree = parse("p * q + p / q + exp(p)", components=context)
    values = {PARAMETER: K}
    got = evaluate(tree, axes={"x": X}, values=values, kernels=kernels)
    np.testing.assert_array_equal(got, np.full_like(X, 2.0 + math.e))
    assert len(kernels.calls) == 1
    assert kernels.values[0] is values
    assert sorted(kernels.calls[0]) == ["p", "q"]
    evaluate(parse("x"), axes={"x": X}, values={}, kernels=kernels)
    assert len(kernels.calls) == 1


@pytest.mark.parametrize(
    ("root", "axes", "values", "message"),
    [
        (parse("x"), {}, {}, "the axis 'x' has no points"),
        (parse("a.k"), {}, {}, "the parameter 'a.k' has no value"),
        (
            apply("greater", AxisNode(name="x"), const(1.0)),
            {"x": X},
            {},
            "the root 'greater' is a comparison",
        ),
        (
            apply("kernel_partial", kernel_leaf("p", "gaussian"), const(0.0)),
            {"x": X},
            {},
            "the tree holds kernel_partial, so it needs a kernel Jacobian function",
        ),
        (kernel_leaf("p", "gaussian"), {"x": X}, {}, "needs a kernels function"),
    ],
)
def test_the_evaluator_names_what_it_cannot_evaluate(
    root: Node, axes: dict[str, Vector], values: dict[str, float], message: str
) -> None:
    """A missing axis or value, a comparison root, ``kernel_partial`` and missing kernels.

    Args:
        root (Node): The tree.
        axes (dict[str, Vector]): The axis points.
        values (dict[str, float]): The parameter values.
        message (str): A part of the expected problem.
    """
    with pytest.raises(EvaluationError, match=message.replace("(", r"\(")):
        evaluate(root, axes=axes, values=values)


def test_kernel_leaves_need_the_axis_x_and_one_kind_per_component() -> None:
    """Without ``x`` points or with two kinds of one component id the call is refused."""
    leaf = kernel_leaf("p", "gaussian")
    with pytest.raises(EvaluationError, match="read the axis 'x'"):
        evaluate(leaf, axes={}, values={}, kernels=_Recorder())
    two_kinds = apply("add", leaf, kernel_leaf("p", "lorentzian"))
    with pytest.raises(EvaluationError, match="two kinds"):
        evaluate(two_kinds, axes={"x": X}, values={}, kernels=_Recorder())


@pytest.mark.parametrize("answer", [{}, {"p": np.ones(2)}])
def test_a_kernel_function_without_a_curve_over_x_is_refused(answer: dict[str, Vector]) -> None:
    """A missing curve or one of another shape than ``x`` is an error, never broadcast.

    Args:
        answer (dict[str, Vector]): What the kernel function returns.
    """
    with pytest.raises(EvaluationError, match="no curve over x for 'p'"):
        evaluate(kernel_leaf("p", "gaussian"), axes={"x": X}, values={}, kernels=_Recorder(answer))


def test_kernel_curves_are_core_curves_by_component_id() -> None:
    """Core evaluates each leaf alone: a constant is its value, a line its slope and offset."""
    values = {_name("c", "c"): 2.5, _name("bg", "slope"): 2.0, _name("bg", "intercept"): -1.0}
    leaves = (kernel_leaf("c", "constant"), kernel_leaf("bg", "linear"))
    curves = kernel_curves(leaves, X, values)
    assert set(curves) == {"c", "bg"}
    np.testing.assert_array_equal(curves["c"], np.full_like(X, 2.5))
    np.testing.assert_allclose(curves["bg"], 2.0 * X - 1.0, rtol=1e-15)


def test_kernel_curves_refuse_a_missing_value_and_name_a_core_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parameter without a value is named; a core error becomes a `FitError`.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replaces core's function by one that refuses.
    """
    leaf = kernel_leaf("c", "constant")
    with pytest.raises(FitError, match="the kernel leaf constant has no value for"):
        kernel_curves((leaf,), X, {})

    def refuse(*_: object) -> dict[str, Vector]:
        """Refuse like core's Rust engine.

        Raises:
            ValueError: Always.
        """
        message = "engine refused"
        raise ValueError(message)

    monkeypatch.setattr(core_adapter.spectrafit_core, "evaluate_components", refuse)
    with pytest.raises(FitError, match="could not evaluate the kernels: 'engine refused'"):
        kernel_curves((leaf,), X, {_name("c", "c"): 1.0})


def test_a_component_of_the_context_is_its_kernel_leaf_in_both_doors() -> None:
    """``bg`` reads as the leaf in both doors; ``bg.slope`` is the leaf's own operand."""
    context = {"bg": "linear"}
    leaf = kernel_leaf("bg", "linear")
    assert parse("bg", components=context) == leaf
    assert trace(lambda bg: bg, components=context) == leaf
    slope = ParamNode(name=_name("bg", "slope"))
    assert parse(slope.name, components=context) == slope
    assert trace(lambda bg: bg.slope, components=context) == slope
    assert render(leaf) == "linear(x, bg.slope, bg.intercept)"


def test_the_python_door_reads_declared_parameters_of_a_kernel_component() -> None:
    """A declared parameter of a kernel component is its kernel's; another is refused."""
    context = {"bg": "linear"}
    both = trace(lambda bg: bg + bg.slope, parameters=(_name("bg", "slope"),), components=context)
    assert both == canonical(parse("bg + bg.slope", components=context))
    with pytest.raises(ValueError, match="has no parameter 'sigma'"):
        trace(lambda bg: bg, parameters=(_name("bg", "sigma"),), components=context)


def test_the_string_door_refuses_a_parameter_its_kernel_does_not_have() -> None:
    """``bg.sigma`` of a linear ``bg`` names the kernel's parameters; outside the context any."""
    with pytest.raises(ExpressionSyntaxError, match="has no parameter 'sigma'; it has slope"):
        parse(_name("bg", "sigma"), components={"bg": "linear"})
    assert parse(_name("bg", "sigma")) == ParamNode(name=_name("bg", "sigma"))


def test_a_bare_component_id_without_a_context_stays_an_unknown_name() -> None:
    """Without the model context ``peak1`` is no curve in either door."""
    with pytest.raises(ExpressionSyntaxError, match="unknown name 'peak1'"):
        parse("peak1")
    with pytest.raises(TracingError, match="component 'peak1' used as a value"):
        trace(lambda peak1: peak1.center * peak1, parameters=(_name("peak1", "center"),))


def test_a_kernel_component_names_an_unknown_parameter() -> None:
    """An attribute its kernel lacks is a `TracingError`; other values have no attributes."""
    with pytest.raises(TracingError, match="unknown parameter 'sigma' of component 'bg'"):
        trace(lambda bg: bg.sigma, components={"bg": "linear"})
    with pytest.raises(AttributeError):
        _private_attribute()
    with pytest.raises(AttributeError, match="center"):
        trace(lambda x: x.center)


def _private_attribute() -> object:
    """Read an underscore attribute of a kernel stand-in, which is never a parameter.

    Returns:
        object: Never; the lookup raises.
    """
    stand_in = Traced(node=kernel_leaf("bg", "linear"), component_id="bg", members={})
    hidden = "_hidden"
    return getattr(stand_in, hidden)


@pytest.mark.parametrize(
    ("component_id", "kind", "axes", "message"),
    [
        ("p", "voigt", ("x",), "the kind 'voigt', no kernel"),
        ("exp", "gaussian", ("x",), "component id 'exp' in 'exp' is a reserved name"),
        ("p.q", "gaussian", ("x",), "component id 'p.q' is not of the form"),
        ("x", "gaussian", ("x",), "component id 'x' is also a declared axis"),
        ("p", "gaussian", ("t",), "reads the axis 'x', which is not declared"),
    ],
)
def test_an_invalid_component_context_is_refused_by_both_doors(
    component_id: str, kind: str, axes: tuple[str, ...], message: str
) -> None:
    """An unknown kind, a reserved or dotted id, an axis' name, or no axis ``x``.

    Args:
        component_id (str): The component id.
        kind (str): Its kind.
        axes (tuple[str, ...]): The declared axes.
        message (str): A part of the expected problem.
    """
    assert message in (component_problem(component_id, kind, axes) or "")
    with pytest.raises(ValueError, match=message.replace("(", r"\(")):
        parse("1", axes=axes, components={component_id: kind})
    with pytest.raises(ValueError, match=message.replace("(", r"\(")):
        trace(lambda: 1.0, axes=axes, components={component_id: kind})


def test_a_kernel_leaf_of_an_unknown_kind_is_refused() -> None:
    """`kernel_leaf` builds only kinds of the kernel table."""
    with pytest.raises(ValueError, match="'voigt' is not a kernel kind"):
        kernel_leaf("p", "voigt")
