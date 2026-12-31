"""The exact text of every refusal of both expression doors.

A refusal is the user's instruction, so its whole text is pinned: the problem, the next step
and, for the string door, the column. The Python door's location (``<file>:<line>:``) depends
on the call stack and is replaced by ``<here>`` before the comparison; that it names the
caller's line is the structural test of `tests/test_sf_namespace.py`.
"""

import re
from collections.abc import Callable, Mapping
from typing import Final, cast

import numpy as np
import pytest

import spectrafit.expr as sx
from spectrafit.fitting._core import kernel_curves
from spectrafit.fitting.types import FitError
from spectrafit.model.ir.components import component_problem, kernel_leaf, leaf_component
from spectrafit.model.ir.evaluate import EvaluationError, Vector, evaluate
from spectrafit.model.ir.nodes import OpNode, ParamNode, apply, const
from spectrafit.model.ir.text import ExpressionSyntaxError, parse
from spectrafit.model.ir.trace import Operand, Traced, TracingError, trace

_LOCATION: Final = re.compile(r" at [^ ]+:\d+: `[^`]*`")


def _values(leaf: OpNode, *numbers: float) -> dict[str, float]:
    """Give the first parameters of a kernel leaf values, by the names the leaf holds.

    Args:
        leaf (OpNode): A kernel leaf.
        *numbers (float): Values for its parameters, in kernel order; fewer leave the rest out.

    Returns:
        dict[str, float]: The values by qualified name.
    """
    names = [arg.name for arg in leaf.args if isinstance(arg, ParamNode)]
    return dict(zip(names, numbers, strict=False))


def _refusal(python: Callable[..., Operand], parameters: tuple[str, ...] = ("t1.a",)) -> str:
    """Trace a function that must be refused and return the text without its location.

    Args:
        python (Callable[..., Operand]): The function.
        parameters (tuple[str, ...]): The declared parameters.

    Returns:
        str: The refusal text, the location written ``<here>``.
    """
    with pytest.raises(TracingError) as raised:
        trace(python, parameters=parameters)
    return _LOCATION.sub(" at <here>", str(raised.value))


@pytest.mark.parametrize(
    ("python", "text"),
    [
        (
            lambda x: x + True,
            "a Python bool inside a traced formula at <here>. Next step: use sx.where(cond, a, b).",
        ),
        (
            lambda x: x + "1",
            (
                "a value of type str inside a traced formula at <here>. "
                "Next step: use numbers, declared parameters and axes only."
            ),
        ),
        (
            lambda x: x * (1e308 * 10.0),
            (
                "the constant inf, which Python computed from a constant-only subterm at <here>. "
                "Next step: constants are finite; check the constant part of the formula."
            ),
        ),
        (
            lambda t1: sx.exp(t1) * 2.0,
            (
                "component 't1' used as a value at <here>. Next step: use its parameters, e.g. "
                "t1.<parameter>, or declare its kernel kind in components= of trace() to use it "
                "as a curve."
            ),
        ),
        (
            lambda x: (x > 1) + 1.0,
            (
                "a comparison outside sx.where at <here>. "
                "Next step: use a comparison only as sx.where(cond, a, b)."
            ),
        ),
        (
            lambda x: sx.where(x, 1.0, 2.0),
            (
                "sx.where without a comparison at <here>. "
                "Next step: write the condition as a comparison, x > c."
            ),
        ),
        (
            lambda t1: t1.b,
            (
                "unknown parameter 'b' of component 't1' at <here>. "
                "Next step: declare it in the parameters of trace(); declared: a."
            ),
        ),
        (
            lambda x: x > 1.0,
            (
                "the traced function returns a comparison. "
                "Next step: use a comparison only as sx.where(cond, a, b)."
            ),
        ),
        (
            lambda x, y: x + y,
            (
                "argument 'y' of the traced function is not declared. "
                "Next step: name an axis or a component id: x, t1."
            ),
        ),
    ],
)
def test_each_python_door_refusal_has_its_exact_text(
    python: Callable[..., Operand], text: str
) -> None:
    """Problem and next step of each refusal of the Python door, word for word.

    Args:
        python (Callable[..., Operand]): A function the tracer refuses.
        text (str): The refusal without its location.
    """
    assert _refusal(python) == text


def test_an_unknown_parameter_lists_every_declared_one_sorted() -> None:
    """The next step names all declared parameters of the component, sorted, comma separated."""
    text = _refusal(lambda t1: t1.zz, ("t1.b", "t1.a"))
    assert text.endswith("Next step: declare it in the parameters of trace(); declared: a, b.")


def test_an_undeclared_argument_lists_axes_then_components() -> None:
    """Axes first, then the component ids, comma separated."""
    with pytest.raises(TracingError) as raised:
        trace(lambda x, q, y: x + q + y, parameters=("t1.a", "t2.b"), axes=("x", "q"))
    assert str(raised.value) == (
        "argument 'y' of the traced function is not declared. "
        "Next step: name an axis or a component id: x, q, t1, t2."
    )


def test_a_keyword_only_argument_receives_its_stand_in() -> None:
    """A keyword-only parameter of the traced function gets its axis or component."""
    tree = trace(lambda x, *, t1: x * t1.a, parameters=("t1.a",))
    assert tree == trace(lambda x, t1: x * t1.a, parameters=("t1.a",))


def test_a_kernel_component_names_its_kind_and_all_its_parameters() -> None:
    """A parameter its kernel lacks: kind and every kernel parameter in kernel order."""
    with pytest.raises(ValueError, match="has no parameter") as raised:
        trace(lambda pk: pk, parameters=("pk.zz",), components={"pk": "gaussian"})
    assert str(raised.value) == (
        "component 'pk' (gaussian) has no parameter 'zz'; amplitude, center, sigma"
    )


def test_a_refusal_location_lies_outside_the_tracer_and_quotes_its_line() -> None:
    """The location never names the tracer's own files and always quotes a source line."""
    with pytest.raises(TracingError) as raised:
        trace(lambda x: x + True, parameters=())
    text = str(raised.value)
    assert "trace.py:" not in text
    assert "expr.py:" not in text
    assert "`None`" not in text
    assert re.search(r" at [^ /\\]+\.py:\d+: `[^`]+`\. Next step: ", text)


def test_a_numpy_function_without_a_name_is_called_function() -> None:
    """An array function without ``__name__`` is refused as 'function'."""

    class Nameless:
        """A callable without ``__name__``."""

        def __call__(self, value: Traced) -> Traced:
            """Return the value.

            Args:
                value (Traced): Any traced value.

            Returns:
                Traced: The value.
            """
            return value

    traced = Traced(node=parse("x"))
    with pytest.raises(TracingError) as raised:
        traced.__array_function__(Nameless(), (), (traced,), {})
    assert "the numpy function 'function' cannot be traced" in str(raised.value)


@pytest.mark.parametrize(
    ("source", "text"),
    [
        ("x ^ 2", "'^' is not exponentiation; use '**' at column 3"),
        ("x == 2", "'==' is not supported; compare inside where(...) at column 3"),
        ("x != 2", "'!=' is not supported; compare inside where(...) at column 3"),
        ("x > 2", "a comparison is valid only as the condition of where(...) at column 3"),
        ("x +", "unexpected end of expression at column 4"),
        ("x )", "unexpected ')' at column 3"),
    ],
)
def test_each_string_door_refusal_has_its_exact_text(source: str, text: str) -> None:
    """The first line of the syntax error is the rule and the column, word for word.

    Args:
        source (str): A text the parser refuses.
        text (str): The first line of its error.
    """
    with pytest.raises(ExpressionSyntaxError) as raised:
        parse(source)
    assert str(raised.value).splitlines()[0] == text


def test_the_evaluator_refusals_have_their_exact_text() -> None:
    """kernel_partial, a leaf without kernels and one id with two kinds, word for word."""
    leaf = kernel_leaf("bg", "constant")
    values = _values(leaf, 1.0)
    cases = [
        (
            apply("kernel_partial", leaf, const(0.0)),
            "the tree holds kernel_partial, so it needs a kernel Jacobian function",
        ),
        (leaf, "the tree holds kernel leaves, so it needs a kernels function"),
    ]
    for tree, problem in cases:
        with pytest.raises(EvaluationError) as raised:
            evaluate(tree, axes={"x": [0.0]}, values=values)
        assert str(raised.value).startswith(f"{problem}. Next step: ")
    two = apply("add", leaf, kernel_leaf("bg", "linear"))
    with pytest.raises(EvaluationError) as raised:
        evaluate(
            two,
            axes={"x": [0.0]},
            values=values | _values(kernel_leaf("bg", "linear"), 1.0, 0.0),
            kernels=kernel_curves,
        )
    assert str(raised.value).startswith(
        "one component id is a kernel leaf of two kinds; core node ids are unique. Next step: "
    )


def test_evaluation_results_are_float64_for_integer_inputs() -> None:
    """Integer axes, parameter values and kernel curves still give float64 values."""
    product = evaluate(parse("x * 2"), axes={"x": np.array([1, 2])}, values={})
    assert product.dtype == np.float64
    scalar = evaluate(parse("a.k"), axes={"x": [0.0]}, values={"a.k": 3})
    assert scalar.dtype == np.float64
    leaf = kernel_leaf("bg", "constant")

    def integer_curves(
        leaves: tuple[OpNode, ...], points: Vector, _given: Mapping[str, float]
    ) -> dict[str, Vector]:
        """Return an integer curve, one per point, for each leaf.

        Args:
            leaves (tuple[OpNode, ...]): The kernel leaves.
            points (Vector): The axis points.
            _given (Mapping[str, float]): Unused.

        Returns:
            dict[str, Vector]: The curve by component id, of integer dtype against the declared
                float64 (the case the evaluator must convert).
        """
        integer = np.ones(points.shape, dtype=np.int64)
        return {leaf_component(leaf): cast("Vector", integer) for leaf in leaves}

    curve = evaluate(
        leaf, axes={"x": [0.0, 1.0]}, values=_values(leaf, 1.0), kernels=integer_curves
    )
    assert curve.dtype == np.float64


def test_erf_of_a_scalar_stays_a_scalar() -> None:
    """``erf`` keeps the 0-d shape of a parameter-only argument."""
    value = evaluate(parse("erf(a.k)"), axes={"x": [0.0, 1.0]}, values={"a.k": 0.5})
    assert value.shape == ()


def test_a_component_problem_names_every_kernel_kind() -> None:
    """An unknown kind lists every kernel kind of the table, comma separated."""
    problem = component_problem("bg", "spline", ("x",))
    assert problem is not None
    assert problem.endswith(
        "kernels: gaussian, lorentzian, linear, constant, arctan_step, quadratic, erfc_step, "
        "pseudo_voigt, true_voigt, tanh_step, generalised_logistic, tauc, double_exponential, kww,"
        " exp_over_linear, power_law_offset, pearson7, split_pearson7, moffat, students_t,"
        " log_normal, split_gaussian, skewed_gaussian, exp_gaussian, mgh09_rational,"
        " rational_cubic, power_saturation, saturating_exponential, fano, breit_wigner,"
        " doniach_sunjic, harmonic_ir, asym_ir, cauchy_dispersion"
    )
    reserved = component_problem("exp", "linear", ("x",))
    assert reserved is not None
    assert reserved.startswith("component id ")


def test_kernel_curves_name_the_missing_parameter() -> None:
    """A kernel leaf without the value of one of its parameters is refused by name."""
    linear = kernel_leaf("bg", "linear")
    _, intercept = _values(linear, 0.0, 0.0)
    with pytest.raises(FitError) as raised:
        kernel_curves((linear,), np.array([0.0, 1.0]), _values(linear, 1.0))
    assert str(raised.value) == (
        f"the kernel leaf linear has no value for '{intercept}'. "
        "Next step: give a value for every parameter of the expression."
    )
