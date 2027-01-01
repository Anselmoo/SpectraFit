"""The `sx` namespace and the Python door.

The oracle of the Array API standard 2023.12 is `array-api-strict`, read here through
`tools.expr_names.array_api_functions` under `ArrayAPIStrictFlags(api_version="2023.12")`.
"""

import inspect
import keyword
import math
from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np
import pytest

import spectrafit
import spectrafit.expr as sx
from spectrafit.model.ir.canonical import canonical
from spectrafit.model.ir.hashing import expression_hash
from spectrafit.model.ir.nodes import OpNode
from spectrafit.model.ir.ops import ALGEBRA_OPS
from spectrafit.model.ir.text import parse, render
from spectrafit.model.ir.trace import Component, Operand, Traced, TracingError, trace
from tools import expr_names
from tools.expr_names import EXTRA_REASONS, LIST_PATH, STANDARD, array_api_functions
from tools.expr_names import render as render_list

REPO: Final = Path(__file__).resolve().parents[1]
COMMITTED: Final = REPO / LIST_PATH
LAMBDA_PARAMETERS: Final = ("t1.lambda_", "t1.a")


def _absolute(x: Operand) -> Operand:
    # the parameter of `abs` itself has another name from Python 3.15 on
    return abs(x)


#: The two ops of the table that Python also spells with its own builtins.
BUILTIN_SPELLINGS: Final[dict[str, Callable[..., Operand]]] = {
    "abs": _absolute,
    "pow": lambda x, t1: x**t1.a,
}


def _public_names() -> set[str]:
    """Return the non-underscore attributes of the `sx` module."""
    return {name for name in dir(sx) if not name.startswith("_")}


def _positional(function: Callable[..., object]) -> list[tuple[str, str]]:
    """Return the positional parameters of a callable: name and kind, in order."""
    kinds = {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}
    return [
        (parameter.name, parameter.kind.name)
        for parameter in inspect.signature(function).parameters.values()
        if parameter.kind in kinds
    ]


def _hash_of_text(text: str) -> str:
    """Return the string-door hash of a formula."""
    return expression_hash(canonical(parse(text)))


def test_lambda_underscore_traces_to_the_string_door_hash() -> None:
    """A formula over `t1.lambda_` has one hash and one display string in both doors."""
    text = "exp(-x / t1.lambda_) * t1.a"

    def model(x: Traced, t1: Component) -> Traced:
        return sx.exp(-x / t1.lambda_) * t1.a

    traced = trace(model, parameters=LAMBDA_PARAMETERS)
    assert expression_hash(traced) == _hash_of_text(text)
    assert render(traced) == render(canonical(parse(text)))
    assert not keyword.iskeyword("lambda_")
    assert keyword.iskeyword("lambda")


def test_the_oracle_holds_no_function_of_a_later_standard() -> None:
    """The oracle drops functions that array-api-strict marks as 2024.12 and later."""
    oracle = array_api_functions(STANDARD)
    assert {"exp", "where", "square", "less"} <= set(oracle)
    assert "count_nonzero" not in oracle
    assert "count_nonzero" in array_api_functions("2024.12")
    assert "erf" not in oracle


@pytest.mark.structural
def test_array_api_names_take_the_standard_positional_parameters() -> None:
    """Each Array API name of `sx` has the standard's positional parameters, in order."""
    oracle = array_api_functions(STANDARD)
    shared = sorted(_public_names() & set(oracle))
    assert len(shared) == len(sx.__all__) - len(EXTRA_REASONS)
    for name in shared:
        assert _positional(getattr(sx, name)) == _positional(oracle[name]), name


def test_every_algebra_op_has_a_python_door_spelling() -> None:
    """The op table is the source: each algebra op is an `sx` name; two also have a builtin."""
    for spec in ALGEBRA_OPS:
        assert spec.name in sx.__all__ or spec.name in BUILTIN_SPELLINGS, spec.name
        assert (spec.name in BUILTIN_SPELLINGS) <= (spec.name in sx.__all__), spec.name
    for op, python in BUILTIN_SPELLINGS.items():
        traced = trace(python, parameters=("t1.a",))
        assert isinstance(traced, OpNode)
        assert traced.op == op


@pytest.mark.parametrize(
    ("python", "text"),
    [
        (lambda x, t1: sx.square(x) + sx.subtract(t1.a, 2.0), "x ** 2 + t1.a - 2"),
        (lambda x, t1: sx.where(x < t1.a, x, 0.0), "where(t1.a > x, x, 0)"),
        (lambda x, t1: sx.where(x >= 1.0, x, t1.a), "where(x >= 1, x, t1.a)"),
        (lambda x: sx.where(sx.less_equal(x, 1.0), x, 2.0), "where(1 >= x, x, 2)"),
        (lambda x: sx.where(sx.greater_equal(x, 1.0), x, 2.0), "where(x >= 1, x, 2)"),
        (lambda x: sx.where(sx.greater(x, 1.0), x, 2.0), "where(x > 1, x, 2)"),
        (lambda x, t1: sx.where(math.pi > 1.0, x, t1.a), "where(2 > 1, x, t1.a)"),
        (lambda x, t1: sx.where(np.False_, x, t1.a), "where(1 > 2, x, t1.a)"),
        (lambda x, t1: 2.0 / x - 1 * t1.a + (+x), "2 / x - t1.a + x"),
        (lambda x: 3 - x, "3 - x"),
        (lambda x: 2.0**x, "2 ** x"),
        (lambda x, t1: pow(t1.a, x), "t1.a ** x"),
        (lambda x, t1: sx.multiply(sx.add(x, 1), sx.divide(t1.a, 2)), "(x + 1) * (t1.a / 2)"),
        (lambda x: sx.negative(sx.log(sx.sqrt(x))), "-log(sqrt(x))"),
        (lambda x, t1: sx.sin(x) * sx.cos(x) + sx.sign(t1.a), "sin(x) * cos(x) + sign(t1.a)"),
        (lambda x: sx.erf(x * sx.pi), "erf(x * pi)"),
        (lambda x: np.float64(2.0) * x + np.float64(1.0) - x, "2 * x + 1 - x"),
        (lambda x: np.float64(2.0) ** x / np.float64(3.0), "2 ** x / 3"),
        (lambda: 1.5, "1.5"),
        (lambda x, t1: 2.0 + x * t1.a, "2 + x * t1.a"),
        (lambda x, t1: sx.where(x <= t1.a, x, 2.0), "where(t1.a >= x, x, 2)"),
    ],
)
def test_the_python_door_matches_the_string_door(python: Callable[..., Operand], text: str) -> None:
    """Operators, numpy scalars, swapped comparisons and Python-evaluated conditions agree."""
    assert expression_hash(trace(python, parameters=("t1.a",))) == _hash_of_text(text)


def test_the_tree_is_made_canonical_once_at_the_end() -> None:
    """Constants of one chain fold, or stay apart, as in the string door, never pairwise."""
    traced = trace(lambda x: x + 0.1 + 1.0 + 2.0, parameters=())
    assert render(traced) == render(canonical(parse("x + 0.1 + 1.0 + 2.0")))
    assert render(traced) == "x + 0.1 + 1.0 + 2.0"


@pytest.mark.parametrize(
    ("python", "message"),
    [
        (lambda x, t1: x == t1.a, "'==' or '!=' on a traced value"),
        (lambda x, t1: x != t1.a, "'==' or '!=' on a traced value"),
        (lambda x, t1: x or t1.a, "a truth value of a traced value"),
        (lambda x: math.exp(2.0 * x), "a Python number from a traced value"),
        (lambda x: int(2.0 * x), "a Python number from a traced value"),
        (lambda x: [1.0][x], "a Python number from a traced value"),
        (lambda x: complex(2.0 * x), "a Python number from a traced value"),
        (lambda x: list(2.0 * x), "iteration, len() or indexing"),
        (lambda x: len(2.0 * x), "iteration, len() or indexing"),
        (lambda x: x[0], "iteration, len() or indexing"),
        (lambda x: np.asarray(2.0 * x), "a numpy array from a traced value"),
        (lambda x: np.exp(2.0 * x), "the numpy function 'exp' cannot be traced"),
        (lambda x: np.tanh(2.0 * x), "the numpy function 'tanh' cannot be traced"),
        (lambda x: np.add(x, 1.0, dtype=np.float64), "the numpy function 'add' cannot be traced"),
        (lambda x: np.add.reduce(2.0 * x), "the numpy function 'add' cannot be traced"),
        (lambda x: np.where(x > 1, x, 0.0), "the numpy function 'where' cannot be traced"),
        (lambda x: np.mean(2.0 * x), "the numpy function 'mean' cannot be traced"),
        (lambda t1: t1.b, "unknown parameter 'b' of component 't1'"),
        (lambda t1: sx.exp(t1) * 2.0, "component 't1' used as a value"),
        (lambda x: x + True, "a Python bool inside a traced formula"),
        (lambda x: x + "1", "a value of type str inside a traced formula"),
        (lambda x: x * (1e308 * 10.0), "the constant inf"),
        (lambda x: x * (-8.0) ** 0.5, "a value of type complex inside a traced formula"),
        (lambda x: (x > 1) + 1.0, "a comparison outside sx.where"),
        (lambda x: sx.where(x, 1.0, 2.0), "sx.where without a comparison"),
    ],
)
def test_untraceable_operations_raise_a_tracing_error(
    python: Callable[..., Operand], message: str
) -> None:
    """Each refusal names the operation and gives a next step, without the repository path."""
    with pytest.raises(TracingError, match="Next step: ") as raised:
        trace(python, parameters=("t1.a",))
    text = str(raised.value)
    assert message in text
    assert str(REPO) not in text


@pytest.mark.structural
def test_a_refusal_names_the_callers_file_and_line() -> None:
    """The location is the first stack frame outside the tracer, so it depends on the call stack."""
    with pytest.raises(TracingError, match="Next step: ") as raised:
        trace(lambda x, t1: x == t1.a, parameters=("t1.a",))
    assert "test_sf_namespace.py:" in str(raised.value)


def test_a_numpy_function_without_an_sf_name_says_so() -> None:
    """The hint names the `sx` replacement, or says there is none in sf-ir/0.1."""
    with pytest.raises(TracingError, match=r"use sx\.exp instead"):
        trace(lambda x: np.exp(2.0 * x), parameters=())
    with pytest.raises(TracingError, match=r"numpy function 'tanh' has no sf-ir/0\.1 equivalent"):
        trace(lambda x: np.tanh(2.0 * x), parameters=())


@pytest.mark.parametrize(
    ("python", "parameters", "message"),
    [
        (lambda x, y: x + y, ("t1.a",), "argument 'y' of the traced function is not declared"),
        (lambda *x: x[0], (), "argument 'x' of the traced function is not declared"),
        (lambda x: x > 1.0, (), "the traced function returns a comparison"),
    ],
)
def test_a_bad_signature_or_result_is_refused(
    python: Callable[..., Operand], parameters: tuple[str, ...], message: str
) -> None:
    """Unknown bare names are errors in the Python door too."""
    with pytest.raises(TracingError, match=message):
        trace(python, parameters=parameters)


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        (("t1.members",), "parameter 'members' of 't1' is a reserved attribute"),
        (("t1.model_copy",), "parameter 'model_copy' of 't1' is a reserved attribute"),
        (("a",), "is not of the form"),
    ],
)
def test_a_bad_parameter_declaration_is_refused(parameters: tuple[str, ...], message: str) -> None:
    """A declared name must be a parameter name that the stand-in can read as an attribute."""
    with pytest.raises(ValueError, match=message):
        trace(lambda x: x, parameters=parameters)


def test_a_stand_in_answers_underscore_lookups_with_attribute_error() -> None:
    """Python's own probes such as `hasattr(c, "_x")` see a missing attribute, not an error."""
    component = Component(component_id="t1", members={})
    assert not hasattr(component, "_probe")


def test_a_traced_value_shows_its_formula_and_has_no_hash() -> None:
    """`repr` is the string-door text; a traced value is no dictionary key."""
    traced = sx.exp(Traced(node=parse("x")))
    assert repr(traced) == "Traced(exp(x))"
    with pytest.raises(TypeError):
        hash(traced)


@pytest.mark.structural
def test_a_traced_function_names_its_line_outside_the_tracer() -> None:
    """The location is the user's line with its source, without the directory."""

    def model(x: Traced) -> Traced:
        if x:
            return x
        return -x

    with pytest.raises(TracingError) as raised:
        trace(model, parameters=())
    assert "test_sf_namespace.py:" in str(raised.value)
    assert "`if x:`" in str(raised.value)


@pytest.mark.terminal_output  # the tool is a command line of tools/
def test_an_unclassified_or_stale_name_fails_the_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """A name without a class, or an extra that `sx` lacks, stops the rendering."""
    monkeypatch.delitem(expr_names.EXTRA_REASONS, "erf")
    with pytest.raises(expr_names.UnclassifiedNameError, match=r"unclassified sx names: \['erf'\]"):
        render_list()
    assert expr_names.main(["--check"]) == 1
    monkeypatch.setitem(expr_names.EXTRA_REASONS, "erf", "reason")
    monkeypatch.setitem(expr_names.EXTRA_REASONS, "exp", "an Array API name listed as extra")
    with pytest.raises(expr_names.UnclassifiedNameError, match=r"stale extras: \['exp'\]"):
        render_list()


def test_a_reason_with_a_quote_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The list holds plain TOML strings: no quote and no backslash in a reason."""
    monkeypatch.setitem(expr_names.EXTRA_REASONS, "pi", 'the "constant"')
    with pytest.raises(expr_names.UnclassifiedNameError, match="holds a quote or a backslash"):
        render_list()


def test_sf_abs_and_pow_trace_like_the_builtins() -> None:
    """`sx.abs` and `sx.pow` record the ops that `abs()` and `**` reach."""
    assert expression_hash(trace(sx.abs, parameters=())) == expression_hash(
        trace(_absolute, parameters=())
    )
    assert expression_hash(trace(lambda x, t1: sx.pow(x, t1.a), parameters=("t1.a",))) == (
        expression_hash(trace(lambda x, t1: x**t1.a, parameters=("t1.a",)))
    )


def test_no_name_is_in_both_the_facade_and_the_expression_namespace() -> None:
    facade = {name for name in dir(spectrafit) if not name.startswith("_")}
    assert facade & _public_names() == set()
