"""Edge behaviour of the expression IR doors: writing, folding, nesting limits and values.

Each test pins one observable rule that a looser implementation would break: where a written
form puts parentheses and signs, how canonical constant folding treats
its edge cases and identities, the exact depth limit of the string door, the exact text of
its refusals, and that the evaluator computes in float64 even when it is handed
integers.
"""

from collections.abc import Mapping
from typing import Final, cast

import numpy as np
import pytest
from pydantic import ValidationError

from spectrafit.model.ir.canonical import canonical
from spectrafit.model.ir.components import kernel_leaf, leaf_component, leaf_kernel
from spectrafit.model.ir.evaluate import Vector, evaluate
from spectrafit.model.ir.latex import render_latex
from spectrafit.model.ir.limits import MAX_DEPTH, ExpressionLimitError
from spectrafit.model.ir.nodes import AxisNode, Node, OpNode, ParamNode, apply, const
from spectrafit.model.ir.text import (
    ExpressionSyntaxError,
    display_ranks,
    parse,
    render,
)

_X: Final = AxisNode(name="x")
_Y: Final = AxisNode(name="y")
_Z: Final = AxisNode(name="z")
_A: Final = ParamNode(name="a.k")
_B: Final = ParamNode(name="b.k")

#: An int64 value whose square overflows int64 but not float64.
_LARGE: Final = 2**62


def _first_line(source: str, axes: tuple[str, ...] = ("x",)) -> str:
    """Parse a text that must be refused and return the first line of the refusal.

    Args:
        source (str): The expression text.
        axes (tuple[str, ...]): The declared axes.

    Returns:
        str: The rule and the column.
    """
    with pytest.raises(ExpressionSyntaxError) as raised:
        parse(source, axes=axes)
    return str(raised.value).splitlines()[0]


@pytest.mark.parametrize(
    ("tree", "text", "latex"),
    [
        (apply("pow", const(0.0), _X), "0.0 ** x", "0.0^{x}"),
        (apply("pow", const(0.5), _X), "0.5 ** x", "0.5^{x}"),
        (apply("add", _X, const(0.0)), "x + 0.0", "x + 0.0"),
        (apply("add", _X, const(0.5)), "x + 0.5", "x + 0.5"),
        (apply("add", _X, const(-2.0)), "x - 2.0", "x - 2.0"),
        (
            apply("add", _X, apply("negative", apply("multiply", _A, _B))),
            "x - a.k * b.k",
            r"x - \mathrm{k}_{\mathrm{a}} \cdot \mathrm{k}_{\mathrm{b}}",
        ),
        (apply("add", _X, apply("add", _Y, _Z)), "x + (y + z)", r"x + \left(y + z\right)"),
        (apply("multiply", _X, apply("negative", _Y)), "x * -y", r"x \cdot \left(-y\right)"),
        (apply("greater", _X, const(1.0)), "x > 1.0", "x > 1.0"),
    ],
)
def test_signs_and_parentheses_of_written_forms(tree: Node, text: str, latex: str) -> None:
    """A non-negative constant is a plain leaf, a nested sum keeps its parentheses.

    A constant in [0, 1) is not signed, so it needs no parentheses as a base and is added
    with ``+``; a negated product is subtracted without parentheses; a sum inside a sum and a
    negated factor keep theirs; a bare comparison is written without parentheses.

    Args:
        tree (Node): A tree as written, not canonical.
        text (str): Its string-door text.
        latex (str): Its LaTeX.
    """
    assert render(tree) == text
    assert render_latex(tree) == latex


def test_a_chain_of_powers_nests_up_to_the_depth_limit_and_no_further() -> None:
    """Each ``**`` adds one level: 63 of them reach depth 64 and parse, one more is refused."""
    assert MAX_DEPTH == 64
    deepest = "x" + " ** x" * (MAX_DEPTH - 1)
    assert render(parse(deepest)) == deepest
    with pytest.raises(ExpressionLimitError) as raised:
        parse(deepest + " ** x")
    assert raised.value.problem == "the expression has depth 65, above the depth limit of 64"


def test_the_right_side_of_a_where_comparison_counts_its_level() -> None:
    """The sum after the comparison of ``where`` sits two levels below the call."""
    inner = "exp(" * (MAX_DEPTH - 3) + "x" + ")" * (MAX_DEPTH - 3)
    parse(f"where(x > {inner}, 1, 1)")
    with pytest.raises(ExpressionLimitError) as raised:
        parse(f"where(x > exp({inner}), 1, 1)")
    assert raised.value.problem == "the expression has depth 65, above the depth limit of 64"


@pytest.mark.parametrize(
    ("source", "axes", "text"),
    [
        (
            "zzzzqq(x)",
            ("x",),
            (
                "unknown function 'zzzzqq'; known: exp, log, sin, cos, sqrt, abs, sign, erf, "
                "square, where at column 1"
            ),
        ),
        (
            "where(x, 1, 2)",
            ("x",),
            "where(...) needs a comparison first, e.g. where(x > c, a, b) at column 8",
        ),
        (
            "where(x > 1 > 2, 1, 2)",
            ("x",),
            "comparisons cannot be chained; use separate where(...) calls at column 13",
        ),
        ("inf", ("x",), "'inf' is not allowed: constants are finite at column 1"),
        (
            "foo",
            ("x", "y"),
            (
                "unknown name 'foo': write a parameter as <component id>.<parameter> or declare "
                "the component with its kernel kind; declared axes: x, y; the only named "
                "constant is pi at column 1"
            ),
        ),
    ],
)
def test_string_door_refusals_word_for_word(source: str, axes: tuple[str, ...], text: str) -> None:
    """Rule, list and column of each refusal, word for word.

    Args:
        source (str): A text the parser refuses.
        axes (tuple[str, ...]): The declared axes.
        text (str): The first line of the refusal.
    """
    assert _first_line(source, axes) == text


def test_an_unknown_kernel_parameter_lists_the_kernel_parameters() -> None:
    """A parameter its kernel lacks: kind and every kernel parameter, comma separated."""
    with pytest.raises(ExpressionSyntaxError) as raised:
        parse("pk.zz", components={"pk": "gaussian"})
    assert str(raised.value).splitlines()[0] == (
        "component 'pk' (gaussian) has no parameter 'zz'; it has amplitude, center, sigma "
        "at column 1"
    )


def test_only_an_op_node_has_a_kernel() -> None:
    """An axis or a parameter is no kernel leaf; a kernel leaf names its kernel."""
    assert leaf_kernel(_X) is None
    assert leaf_kernel(_A) is None
    spec = leaf_kernel(kernel_leaf("bg", "linear"))
    assert spec is not None
    assert spec.kind == "linear"


def test_integer_axes_are_computed_in_float64() -> None:
    """An int64 axis is converted before the algebra, so its square does not wrap."""
    squared = evaluate(parse("x * x"), axes={"x": np.array([_LARGE])}, values={})
    assert squared.tolist() == [float(_LARGE) ** 2]


def test_integer_parameter_values_are_computed_in_float64() -> None:
    """An integer parameter value is converted before the algebra, so its square does not wrap."""
    squared = evaluate(parse("a.k * a.k"), axes={"x": [0.0]}, values={"a.k": _LARGE})
    assert float(squared) == float(_LARGE) ** 2


def test_integer_kernel_curves_are_computed_in_float64() -> None:
    """An integer curve from the kernels function is converted before the algebra."""
    leaf = kernel_leaf("bg", "constant")
    (name,) = (arg.name for arg in leaf.args if isinstance(arg, ParamNode))

    def large_curves(
        leaves: tuple[OpNode, ...], points: Vector, _given: Mapping[str, float]
    ) -> dict[str, Vector]:
        """Return an int64 curve of a large value, one per point, for each leaf.

        Args:
            leaves (tuple[OpNode, ...]): The kernel leaves.
            points (Vector): The axis points.
            _given (Mapping[str, float]): Unused.

        Returns:
            dict[str, Vector]: The curve by component id, of integer dtype.
        """
        curve = np.full(points.shape, _LARGE, dtype=np.int64)
        return {leaf_component(item): cast("Vector", curve) for item in leaves}

    squared = evaluate(
        apply("multiply", leaf, leaf),
        axes={"x": [0.0, 1.0]},
        values={name: 1.0},
        kernels=large_curves,
    )
    assert squared.tolist() == [float(_LARGE) ** 2] * 2


def test_the_largest_exact_exponent_folds_in_a_tree_built_in_code() -> None:
    """``2 ** -1074`` folds to the smallest subnormal; the doors refuse its exponent."""
    tree = apply("pow", const(2.0), apply("negative", const(1074.0)))
    assert render(canonical(tree)) == "5e-324"
    with pytest.raises(ExpressionLimitError, match=r"constant exponent -1074\.0"):
        parse("2 ** -1074")


@pytest.mark.parametrize(
    ("source", "text"),
    [
        ("0 ** 0", "1.0"),
        ("x + 0.1 + 0.2 + 0.0", "x + 0.1 + 0.2"),
        ("x * 0.1 * 0.3 * 1.0", "x * 0.1 * 0.3"),
        ("x * 0.1 * 0.3 * 2.0", "x * 0.1 * 0.3 * 2.0"),
        ("0.1 + 0.2 + 0.0", "0.1 + 0.2"),
        ("0.1 * 0.3 * 1.0", "0.1 * 0.3"),
        ("x - 0.7 + 0.1", "x + 0.1 - 0.7"),
    ],
)
def test_constant_folding_at_its_edges(source: str, text: str) -> None:
    """``0 ** 0`` is 1, identities leave an inexact chain.

    The identity leaves a chain of constants only, too, not just one with other operands.

    An inexact chain keeps its other constants, ordered by their IEEE-754 bit patterns, so
    a positive constant comes before a negative one.

    Args:
        source (str): The expression text.
        text (str): The text of its canonical form.
    """
    assert render(canonical(parse(source))) == text


def test_display_ranks_put_axes_then_parameters_then_constants() -> None:
    """An axis has rank 0, a parameter 1, a constant 2; an op the least rank it reads."""
    tree = apply("add", _A, const(1.0))
    ranks = display_ranks(tree)
    assert ranks[_A.key] == 1
    assert ranks[const(1.0).key] == 2
    assert ranks[tree.key] == 1
    assert display_ranks(_X) == {_X.key: 0}


def test_a_where_condition_must_be_a_comparison() -> None:
    """A ``where`` whose condition is no comparison is refused with that rule."""
    with pytest.raises(ValidationError) as raised:
        apply("where", _X, _X, _X)
    assert raised.value.errors()[0]["msg"] == (
        "Value error, where takes a comparison as its condition"
    )
