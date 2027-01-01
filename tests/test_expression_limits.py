"""The resource limits of an expression in the string, Python and MCP doors.

The limits: depth 64, 2000 characters, 10 000 DAG nodes, a constant exponent of absolute value
at most 100. They hold for the canonical form too, which is what a project stores. Each refusal
is the typed `ExpressionLimitError` that names the limit, raised before any evaluation, with the
same text in every door that can reach it. The character limit is a limit of text, so the Python
door, which reads none, cannot reach it; and 2000 characters hold fewer than 10 001 nodes, so
only the Python door reaches the node limit.
"""

import math
import random
import time
from collections.abc import AsyncIterator, Callable
from fractions import Fraction
from functools import partial
from typing import Final, Literal

import pytest
from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport
from fastmcp.exceptions import ToolError
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.sf_ir_doors import checked, door_outcome, refused

import spectrafit
import spectrafit.expr as sx
from spectrafit.cli import build_cli, run_cli
from spectrafit.mcp import build_server
from spectrafit.model.expression_check import MAX_EXPRESSION_LENGTH, ExpressionCheckStep
from spectrafit.model.ir import canonical as canonical_module
from spectrafit.model.ir.canonical import canonical
from spectrafit.model.ir.document import IrDocument, OpRecord, from_document, to_document
from spectrafit.model.ir.evaluate import evaluate
from spectrafit.model.ir.hashing import IR_VERSION
from spectrafit.model.ir.limits import (
    MAX_CHARACTERS,
    MAX_DEPTH,
    MAX_EXPONENT,
    MAX_NODES,
    ExpressionLimitError,
    check_length,
    check_tree,
)
from spectrafit.model.ir.nodes import AxisNode, ConstNode, Node, OpNode, ParamNode, apply, const
from spectrafit.model.ir.text import parse, render
from spectrafit.model.ir.trace import Operand, Traced, TracingError, trace
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.session import ProjectSession

type Mode = Literal["legacy", "auto"]

_X: Final = AxisNode(name="x")


def _exps(levels: int) -> str:
    """Write ``exp(exp(...exp(x)...))`` with a number of calls.

    Args:
        levels (int): The number of calls.

    Returns:
        str: The text; its depth is one more than the calls.
    """
    return "exp(" * levels + "x" + ")" * levels


def _traced_exps(levels: int) -> Callable[[Traced], Operand]:
    """Return a model function that applies ``sx.exp`` a number of times.

    Args:
        levels (int): The number of calls.

    Returns:
        Callable[[Traced], Operand]: The function of the axis ``x``.
    """

    def model(x: Traced) -> Operand:
        value: Operand = x
        for _ in range(levels):
            value = sx.exp(value)
        return value

    return model


def _traced_sum(start_negated: int) -> Callable[[Traced], Operand]:
    """Return a model function ``-(...-x) + 1 + 2 + ... + 4999``, with distinct nodes counted.

    The tree holds ``x``, the signs, 4999 constants and 4999 sums: ``2 + 9998 = 10000`` nodes
    with one sign, one more with two.

    Args:
        start_negated (int): How many signs stand on ``x``.

    Returns:
        Callable[[Traced], Operand]: The function of the axis ``x``.
    """

    def model(x: Traced) -> Operand:
        value: Operand = x
        for _ in range(start_negated):
            value = -value
        for number in range(1, 5000):
            value = value + float(number)
        return value

    return model


def _limit_error(call: Callable[[], object]) -> ExpressionLimitError:
    """Run a call that must be refused by a limit and return the error.

    Args:
        call (Callable[[], object]): The door call.

    Returns:
        ExpressionLimitError: The refusal.
    """
    with pytest.raises(ExpressionLimitError) as raised:
        call()
    return raised.value


def _step_text(expression: str) -> str:
    """Build the expression check step, which must refuse, and return the refusal text.

    Args:
        expression (str): The expression text.

    Returns:
        str: The text of the validation error.
    """
    with pytest.raises(ValidationError) as raised:
        ExpressionCheckStep(expression=expression)
    return str(raised.value)


def test_depth_64_is_accepted_and_65_refused_naming_the_depth_and_the_limit() -> None:
    assert MAX_DEPTH == 64
    accepted, refused = _exps(MAX_DEPTH - 1), _exps(MAX_DEPTH)
    check_tree(parse(accepted))
    assert render(trace(_traced_exps(MAX_DEPTH - 1))) == accepted
    assert ExpressionCheckStep(expression=accepted).run().names == ("exp", "x")
    error = _limit_error(lambda: parse(refused))
    assert (error.limit, error.value, error.bound) == ("depth", 65, 64)
    assert str(error) == (
        "the expression has depth 65, above the depth limit of 64. "
        "Next step: simplify the expression or split it into components."
    )
    assert str(_limit_error(lambda: trace(_traced_exps(MAX_DEPTH)))) == str(error)


def test_a_sum_or_product_chain_is_one_level_whatever_its_length() -> None:
    """A sum of 280 terms is as deep as one term plus one; nesting across chains counts."""
    flat = "+".join(["exp(x)"] * 280)
    check_tree(parse(flat))
    check_tree(parse("*".join(["x"] * 900)))
    nested = "x" + " * (x + (x" * 32 + "))" * 32
    error = _limit_error(lambda: parse(nested))
    assert (error.limit, error.value) == ("depth", 65)
    assert str(_limit_error(lambda: parse(f"x - ({nested})"))).startswith(
        "the expression has depth 66,"
    )


@given(st.lists(st.sampled_from(["exp(", "-", "x ** ", "sqrt(", "(", "+"]), max_size=90))
def test_the_depth_is_one_more_than_the_levels_and_refused_exactly_above_64(
    openers: list[str],
) -> None:
    """Property: calls and exponents add one level each; ``(``, ``+`` and ``-`` none."""
    closers = "".join(")" for opener in reversed(openers) if opener.endswith("("))
    source = "".join(openers) + "x" + closers
    depth = 1 + sum(1 for opener in openers if opener not in {"(", "+", "-"})
    if depth <= MAX_DEPTH:
        check_tree(parse(source))
    else:
        error = _limit_error(lambda: parse(source))
        assert (error.limit, error.value, error.bound) == ("depth", depth, MAX_DEPTH)


def test_2000_characters_are_accepted_and_2001_refused_naming_the_characters() -> None:
    assert MAX_EXPRESSION_LENGTH == MAX_CHARACTERS == 2000
    body = "+".join(["x"] * 1000)
    accepted, refused = " " + body, "  " + body
    assert (len(accepted), len(refused)) == (2000, 2001)
    assert check_length(accepted) == accepted
    check_tree(parse(accepted))
    assert ExpressionCheckStep(expression=accepted).run().length == 2000
    error = _limit_error(lambda: parse(refused))
    assert (error.limit, error.value, error.bound) == ("characters", 2001, 2000)
    assert str(error) == (
        "the expression has 2001 characters, above the characters limit of 2000. "
        "Next step: simplify the expression or split it into components."
    )


@given(st.integers(min_value=MAX_CHARACTERS - 40, max_value=MAX_CHARACTERS + 40))
def test_a_text_is_refused_exactly_above_2000_characters_alike_in_two_doors(size: int) -> None:
    """Property: a text of ``size`` characters passes iff ``size <= 2000``; the step agrees."""
    source = "x" + "+x" * ((size - 1) // 2) + " " * ((size - 1) % 2)
    assert len(source) == size
    if size <= MAX_CHARACTERS:
        check_tree(parse(source))
        assert ExpressionCheckStep(expression=source).run().length == size
        return
    error = _limit_error(lambda: parse(source))
    assert (error.limit, error.value, error.bound) == ("characters", size, MAX_CHARACTERS)
    assert str(error) in _step_text(source)


def _sum_of_nodes(nodes: int) -> Node:
    """Build ``x + 0 + 1 + ...`` with exactly a number of DAG nodes, a sign on ``x`` if even.

    Args:
        nodes (int): The number of distinct nodes, at least 2.

    Returns:
        Node: The tree as written.
    """
    node: Node = apply("negative", _X) if nodes % 2 == 0 else _X
    for number in range((nodes - 1) // 2):
        node = apply("add", node, const(float(number)))
    return node


@settings(max_examples=20, deadline=None)
@given(st.integers(min_value=MAX_NODES - 10, max_value=MAX_NODES + 10))
def test_a_tree_is_refused_exactly_above_10000_dag_nodes(nodes: int) -> None:
    """Property: a tree of ``nodes`` distinct nodes passes iff ``nodes <= 10000``."""
    tree = _sum_of_nodes(nodes)
    if nodes <= MAX_NODES:
        check_tree(tree)
        return
    error = _limit_error(lambda: check_tree(tree))
    assert (error.limit, error.value, error.bound) == ("nodes", nodes, MAX_NODES)


def test_10000_dag_nodes_are_accepted_and_10001_refused_naming_the_nodes() -> None:
    assert MAX_NODES == 10_000
    assert render(trace(_traced_sum(1))) == "-x + 12497500.0"
    error = _limit_error(lambda: trace(_traced_sum(2)))
    assert (error.limit, error.value, error.bound) == ("nodes", 10_001, 10_000)
    assert str(error) == (
        "the expression has 10001 DAG nodes, above the nodes limit of 10000. "
        "Next step: simplify the expression or split it into components."
    )


def test_a_shared_subtree_counts_once() -> None:
    """DAG nodes are distinct Merkle keys: 40 doublings of a quotient hold 41 nodes."""
    node: Node = _X
    for _ in range(40):
        node = apply("divide", node, node)
    check_tree(node)


@pytest.mark.parametrize("exponent", ["100", "-100", "100.0", "0.5", "-0"])
def test_a_constant_exponent_up_to_100_is_accepted(exponent: str) -> None:
    check_tree(parse(f"x ** {exponent}"))
    check_tree(parse(f"pow_base.k ** {exponent}"))
    assert MAX_EXPONENT == 100


@pytest.mark.parametrize(("exponent", "value"), [("101", 101.0), ("-101", -101.0), ("--1e3", 1e3)])
def test_a_constant_exponent_above_100_is_refused_naming_the_bound(
    exponent: str, value: float
) -> None:
    error = _limit_error(lambda: parse(f"x ** {exponent}"))
    assert (error.limit, error.value, error.bound) == ("exponent", value, 100)
    assert str(error) == (
        f"pow has the constant exponent {value!r}, above the exponent limit of 100. "
        "Next step: use a finite constant exponent of absolute value at most 100."
    )


@given(st.floats(allow_nan=False, allow_infinity=False))
def test_the_exponent_bound_decides_alike_in_the_string_and_python_doors(power: float) -> None:
    """Property: ``x ** c`` passes both doors iff ``|c| <= 100``, refused with the same text."""
    if abs(power) <= MAX_EXPONENT:
        check_tree(parse(f"x ** {power!r}"))
        trace(lambda x: x**power)
        return
    text = str(_limit_error(lambda: parse(f"x ** {power!r}")))
    assert text == str(_limit_error(lambda: trace(lambda x: x**power)))
    assert f"constant exponent {power!r}," in text


def _record_constant_powers(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every power of two constants the canonical form tries to fold.

    Args:
        monkeypatch (pytest.MonkeyPatch): Wraps the rule, which still runs.

    Returns:
        list[str]: The rendered powers, filled as they are tried.
    """
    tried: list[str] = []
    rules = canonical_module._RULES  # noqa: SLF001  # wrapped, not replaced
    rule = rules["pow"]

    def recorded(args: tuple[Node, ...]) -> Node:
        if all(isinstance(arg, ConstNode) for arg in args):
            tried.append(render(apply("pow", *args)))
        return rule(args)

    monkeypatch.setitem(rules, "pow", recorded)
    return tried


def test_pow_of_two_constants_never_folds_when_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A refused expression folds none of its powers; ``2 ** 100`` alone folds exactly."""
    folds = _record_constant_powers(monkeypatch)
    _limit_error(lambda: parse("2 ** 101"))
    _limit_error(lambda: trace(lambda x: sx.pow(2.0, 101.0) * x))
    _step_text("2 ** 101")
    _limit_error(lambda: parse("2 ** 3 + x ** (100 + 1)"))
    assert folds == []
    assert render(trace(lambda x: sx.pow(2.0, 100.0) * x)) == "x * 1.2676506002282294e+30"
    assert folds != []


@pytest.mark.parametrize(
    ("source", "value"),
    [
        ("x ** (10 * 20)", 200.0),
        ("x ** -(2 * 60 + 1)", -121.0),
        ("x ** (300 + 0.1)", 300.1),
        pytest.param("x ** (1000 / 3)", 1000 / 3, id="quotient"),
        pytest.param("x ** exp(10)", 22026.465794806718, id="exp"),
        pytest.param("x ** sqrt(20000)", 141.4213562373095, id="sqrt"),
        ("10 ** 10 ** 10", 1e10),
        pytest.param("x ** (2 ** 200)", 2.0**200, id="power-of-two"),
        ("x ** (1 / 0)", math.inf),
        ("x ** -(1 / 0)", -math.inf),
    ],
)
def test_a_constant_exponent_is_valued_in_float64(source: str, value: float) -> None:
    """An exponent spelled as a constant subterm is refused like the constant it evaluates to."""
    error = _limit_error(lambda: parse(source))
    assert (error.limit, error.value) == ("exponent", value)


@pytest.mark.parametrize(
    "source",
    [
        "x ** (1 / 2)",
        "x ** (1 / 3)",
        "x ** (50 + 50)",
        "x ** a.k",
        "x ** (2 ** 3)",
        "x ** square(3)",
        "x ** -(2 ** 3)",
    ],
)
def test_an_exponent_within_the_bound_or_not_constant_is_accepted(source: str) -> None:
    check_tree(parse(source))


def test_of_several_exponents_over_the_bound_the_largest_is_named() -> None:
    """The named exponent does not depend on the order of the operands."""
    for source in ("x ** 150 + x ** -300 + x ** 200", "x ** 200 + x ** 150 + x ** -300"):
        assert _limit_error(partial(parse, source)).value == -300.0
    assert _limit_error(lambda: parse("x ** 300 + x ** -300")).value == 300.0


def _grouped(factors: list[str], cuts: list[int], symbol: str) -> str:
    """Write factors as one bracketed chain, split at the cut positions into nested groups.

    Args:
        factors (list[str]): The constants, as text, in written order.
        cuts (list[int]): Where to split each group, taken in turn modulo its size.
        symbol (str): ``+`` or ``*``.

    Returns:
        str: The text, such as ``((a * b) * (c * d))``.
    """
    if len(factors) == 1:
        return factors[0]
    cut = 1 + (cuts[0] % (len(factors) - 1) if cuts else 0)
    rest = cuts[1:]
    left, right = _grouped(factors[:cut], rest, symbol), _grouped(factors[cut:], rest, symbol)
    return f"({left} {symbol} {right})"


#: Constants whose float64 sums and products depend on the order they are combined in.
_INEXACT: Final = ("1e300", "0.2", "2.5e-310", "1e308", "0.1", "3.0", "-1e17", "1e-200")


@given(
    st.lists(st.sampled_from(_INEXACT), min_size=2, max_size=7),
    st.lists(st.integers(min_value=0, max_value=6), max_size=7),
    st.randoms(use_true_random=False),
    st.sampled_from(["+", "*"]),
)
def test_a_constant_exponent_is_valued_alike_however_its_chain_is_written(
    factors: list[str], cuts: list[int], shuffle: random.Random, symbol: str
) -> None:
    """Property: order and brackets of a constant sum or product never change its verdict.

    The canonical form makes those writings one expression, so their refusal, value and text
    included, must not differ either.
    """
    written = list(factors)
    shuffle.shuffle(written)
    outcomes = {
        door_outcome(parse, f"x ** {_grouped(order, grouping, symbol)}")
        for order, grouping in ((factors, []), (written, cuts))
    }
    assert len(outcomes) == 1


def _rounded(exact: Fraction) -> float:
    """Round an exact rational to float64, ``inf`` with its sign past the largest float.

    Args:
        exact (Fraction): The value.

    Returns:
        float: The correctly rounded value.
    """
    try:
        return float(exact)
    except OverflowError:
        return math.inf if exact > 0 else -math.inf


@given(
    st.lists(
        st.floats(allow_nan=False, allow_infinity=False).filter(lambda value: value != 0.0),
        min_size=2,
        max_size=6,
    ),
    st.sampled_from(["+", "*"]),
)
def test_a_constant_chain_exponent_is_the_correctly_rounded_exact_value(
    terms: list[float], symbol: str
) -> None:
    """Property: a constant sum or product is valued exactly, rounded once, then bounded."""
    exact = Fraction(0) if symbol == "+" else Fraction(1)
    for term in terms:
        exact = exact + Fraction(term) if symbol == "+" else exact * Fraction(term)
    value = _rounded(exact)
    source = "x ** (" + f" {symbol} ".join(f"({term!r})" for term in terms) + ")"
    if math.isfinite(value) and abs(value) <= MAX_EXPONENT:
        check_tree(parse(source))
        return
    error = _limit_error(lambda: parse(source))
    assert (error.limit, error.value) == ("exponent", value)


def _product_text(*factors: float) -> str:
    """Write ``x`` to the power of a product of constants, each spelled exactly.

    Args:
        *factors (float): The constants.

    Returns:
        str: The text.
    """
    return "x ** (" + " * ".join(repr(factor) for factor in factors) + ")"


@pytest.mark.parametrize(
    ("source", "value"),
    [
        ("x ** (1e308 + 1e308 - 1e308)", 1e308),
        (_product_text(2.0**1000, 2.0**1000, 2.0**-1000, 2.0**-1000, 2.0**10), 1024.0),
        ("x ** ((1 / 0) - (1 / 0))", math.nan),
        ("x ** ((1 / 0) * 0 + 200)", math.nan),
        ("x ** (-(1 / 0) * 2 * -3)", math.inf),
        ("x ** (-(1 / 0) + -(1 / 0))", -math.inf),
        pytest.param(
            _product_text(2.0**-1070, 2.0**-1070, 2.0**1000, 2.0**1000, 2.0**1000),
            2.0**860,
            id="underflow-then-large",
        ),
    ],
)
def test_a_constant_chain_follows_ieee_special_values(source: str, value: float) -> None:
    """Infinities and NaN in a chain give the IEEE-754 result; finite parts are exact."""
    error = _limit_error(lambda: parse(source))
    assert error.limit == "exponent"
    assert error.value == value or (math.isnan(error.value) and math.isnan(value))


@pytest.mark.parametrize(
    "source",
    ["x ** (0 * -1)", "x ** (-0.0 + -0.0)", "x ** (1e-320 * 1e-320)", "x ** (1e300 - 1e300)"],
)
def test_a_constant_chain_of_zero_value_is_accepted(source: str) -> None:
    check_tree(parse(source))


@pytest.mark.parametrize(
    ("source", "value"),
    [
        ("x ** where(2 > 1, 200, x)", 200.0),
        ("x ** where(1 > 2, x, -300)", -300.0),
        ("x ** where(a.k > 0, 150, 150)", 150.0),
        ("x ** where(1 >= 1, 101, x)", 101.0),
    ],
)
def test_a_where_that_selects_a_constant_branch_is_valued_as_that_branch(
    source: str, value: float
) -> None:
    """The canonical form selects the branch, so the tree as written is valued alike."""
    error = _limit_error(lambda: parse(source))
    assert (error.limit, error.value) == ("exponent", value)


def test_the_checked_form_of_a_random_tree_is_its_canonical_form(
    sf_ir_trees: tuple[Node, ...], sf_ir_canonical_trees: tuple[Node, ...]
) -> None:
    """The limits build the canonical form themselves, under a budget: it may never differ."""
    accepted, differing = 0, []
    for seed, (tree, canon) in enumerate(zip(sf_ir_trees, sf_ir_canonical_trees, strict=True)):
        try:
            form = check_tree(tree)
        except ExpressionLimitError:
            continue
        accepted += 1
        if form.key != canon.key:
            differing.append(seed)
    assert differing == []
    assert accepted > len(sf_ir_trees) // 2


def test_a_random_tree_the_limits_accept_is_accepted_once_canonical(
    sf_ir_trees: tuple[Node, ...], sf_ir_canonical_trees: tuple[Node, ...]
) -> None:
    """A stored canonical form is checked again on load, so it must never be refused.

    Of the 10^4 raw random trees of seeds 0-9999, every one the limits accept keeps them once
    canonical; the canonical form may drop a refused ``pow`` with the branch it discards.
    """
    flipped = [
        seed
        for seed, (tree, canon) in enumerate(zip(sf_ir_trees, sf_ir_canonical_trees, strict=True))
        if not refused(door_outcome(checked, tree)) and refused(door_outcome(_stored, canon))
    ]
    assert flipped == []


def _stored(tree: Node) -> Node:
    """Check a canonical form as `from_document` checks it on load.

    Args:
        tree (Node): The canonical form.

    Returns:
        Node: The tree, unchanged.
    """
    check_tree(tree, as_written=False)
    return tree


@pytest.mark.parametrize(
    "source",
    ["x ** where(2 > 1, x, 200)", "x ** where(a.k > 0, 200, x)", "x ** where(1 > 2, 200, 3)"],
)
def test_a_where_that_selects_no_constant_over_the_bound_is_accepted(source: str) -> None:
    check_tree(parse(source))


def test_a_doubled_constant_exponent_is_refused_fast_by_its_terms() -> None:
    """``c = c * c`` 40 times in an exponent is refused by its terms, never valued term by term."""
    exponent: Node = const(1.0000001)
    for _ in range(40):
        exponent = apply("multiply", exponent, exponent)
    started = time.perf_counter()
    error = _limit_error(lambda: check_tree(apply("pow", _X, exponent)))
    assert time.perf_counter() - started < 1.0
    assert (error.limit, error.value) == ("terms", MAX_NODES + 1)


def test_a_nan_exponent_is_refused() -> None:
    error = _limit_error(lambda: parse("x ** log(-1)"))
    assert error.limit == "exponent"
    assert math.isnan(error.value)
    assert str(error).startswith("pow has the constant exponent nan, above the exponent limit")


def test_an_inner_pow_over_the_bound_is_named_before_the_outer_value() -> None:
    error = _limit_error(lambda: parse("x ** (2 ** 101) + x ** 101"))
    assert (error.limit, error.value) == ("exponent", 2.0**101)


#: One refused text per limit the string door reaches, with the limit it breaks.
_REFUSED_TEXT: Final = [
    (_exps(MAX_DEPTH), "depth"),
    (" " * MAX_CHARACTERS + "x", "characters"),
    ("x ** -101", "exponent"),
    ("2 ** 1e5", "exponent"),
]


@pytest.mark.parametrize(("source", "limit"), _REFUSED_TEXT)
def test_the_string_and_step_doors_refuse_with_the_same_text_and_fold_nothing(
    source: str, limit: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    folds = _record_constant_powers(monkeypatch)
    error = _limit_error(lambda: parse(source))
    assert error.limit == limit
    assert str(error) in _step_text(source)
    assert folds == []


@pytest.mark.parametrize(
    ("model", "source"),
    [
        (_traced_exps(MAX_DEPTH), _exps(MAX_DEPTH)),
        (lambda x: x**-101, "x ** -101"),
        (lambda x: sx.pow(2.0, 1e5) + x, "2 ** 1e5"),
    ],
)
def test_the_python_door_refuses_with_the_string_door_text_and_folds_nothing(
    model: Callable[[Traced], Operand], source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    folds = _record_constant_powers(monkeypatch)
    assert str(_limit_error(lambda: trace(model))) == str(_limit_error(lambda: parse(source)))
    assert folds == []


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(params=["legacy", "auto"])
def mode(request: pytest.FixtureRequest) -> Mode:
    return "legacy" if request.param == "legacy" else "auto"


@pytest.fixture
async def client(
    mode: Mode, mcp_project: ProjectSession
) -> AsyncIterator[Client[FastMCPTransport]]:
    opened: Client[FastMCPTransport] = Client(
        build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True)), mode=mode
    )
    async with opened:
        yield opened


@pytest.mark.anyio
@pytest.mark.parametrize(("source", "limit"), _REFUSED_TEXT)
@pytest.mark.parametrize("tool", ["model_expression_check", "model_expression_check_commit"])
async def test_the_mcp_door_refuses_with_the_string_door_text(
    client: Client[FastMCPTransport],
    mcp_project: ProjectSession,
    source: str,
    limit: str,
    tool: str,
) -> None:
    error = _limit_error(lambda: parse(source))
    assert error.limit == limit
    with pytest.raises(ToolError) as raised:
        await client.call_tool(tool, {"step": {"expression": source}})
    assert str(raised.value) == str(error)
    assert mcp_project.operations.entries() == ()


@pytest.mark.anyio
async def test_the_mcp_door_accepts_at_the_limits(client: Client[FastMCPTransport]) -> None:
    for source in (_exps(MAX_DEPTH - 1), " " * (MAX_CHARACTERS - 1) + "x", "x ** -100"):
        result = await client.call_tool("model_expression_check", {"step": {"expression": source}})
        assert result.structured_content is not None
        assert result.structured_content["length"] == len(source)


def test_a_tree_built_in_code_is_checked_alike() -> None:
    """`check_tree` is the one check every door calls: a code-built tree meets the same rule."""
    deep: Node = _X
    for _ in range(MAX_DEPTH):
        deep = apply("exp", deep)
    assert str(_limit_error(lambda: check_tree(deep))) == str(
        _limit_error(lambda: parse(_exps(MAX_DEPTH)))
    )
    check_tree(apply("pow", _X, apply("negative", apply("negative", const(100.0)))))


def test_signs_add_no_level_as_the_canonical_form_moves_them() -> None:
    """``(-a) * b`` becomes ``-(a * b)``: a sign may not count, or canonical would be deeper."""
    accepted = "-" * 500 + _exps(MAX_DEPTH - 2) + " * (-x)"
    check_tree(parse(accepted))
    check_tree(parse(render(canonical(parse(accepted))), rendered=True))


@pytest.mark.parametrize("op", ["add", "multiply"])
def test_a_doubled_chain_is_refused_fast_by_its_flattened_terms(op: str) -> None:
    """``s = s + s`` 40 times holds 41 nodes but 2^40 terms, which canonical would expand."""
    node: Node = _X
    for _ in range(40):
        node = apply(op, node, node)
    started = time.perf_counter()
    error = _limit_error(lambda: check_tree(node))
    assert time.perf_counter() - started < 1.0
    assert (error.limit, error.value, error.bound) == ("terms", MAX_NODES + 1, MAX_NODES)


@pytest.mark.parametrize("op", ["add", "multiply"])
def test_the_python_door_refuses_a_doubled_chain_before_canonical(op: str) -> None:
    def model(x: Traced) -> Operand:
        value: Operand = x
        for _ in range(40):
            value = sx.add(value, value) if op == "add" else sx.multiply(value, value)
        return value

    started = time.perf_counter()
    assert _limit_error(lambda: trace(model)).limit == "terms"
    assert time.perf_counter() - started < 1.0


def test_the_terms_limit_is_10000_like_the_nodes() -> None:
    node: Node = _X
    for _ in range(13):
        node = apply("add", node, node)
    check_tree(node)
    flat = apply("add", node, apply("add", node, apply("add", ParamNode(name="a.k"), node)))
    assert _limit_error(lambda: check_tree(flat)).limit == "terms"


def test_a_stored_document_over_a_limit_is_refused_before_canonical() -> None:
    """A document of shared nodes is checked before its canonical form is computed."""
    records: list[AxisNode | OpRecord] = [_X]
    records.extend(OpRecord(op="multiply", args=(level, level)) for level in range(40))
    shared = IrDocument(
        schema_version=IR_VERSION, nodes=tuple(records), outputs={"f": 40}, hashes={"f": "0" * 64}
    )
    started = time.perf_counter()
    assert _limit_error(lambda: from_document(shared)).limit == "terms"
    assert time.perf_counter() - started < 1.0


def _quotient_of_differences(pairs: int) -> Node:
    """Build a balanced quotient over ``a.p<i> - b.p<i>``: ``4 * pairs - 1`` DAG nodes.

    Args:
        pairs (int): The number of differences, at least 1.

    Returns:
        Node: The tree as written, shallow.
    """
    layer: list[Node] = [
        apply("subtract", ParamNode(name=f"a.p{index}"), ParamNode(name=f"b.p{index}"))
        for index in range(pairs)
    ]
    while len(layer) > 1:
        pairs_of = [layer[index : index + 2] for index in range(0, len(layer), 2)]
        layer = [apply("divide", *pair) if len(pair) == 2 else pair[0] for pair in pairs_of]
    return layer[0]


def test_the_stored_canonical_form_of_an_accepted_expression_loads() -> None:
    """The node limit bounds the expression as written, so its stored canonical form loads.

    The canonical form writes each difference as a sum with a sign, one node more, so the
    canonical form of an accepted tree of 9999 nodes holds more than 10 000.
    """
    tree = _quotient_of_differences(2500)
    check_tree(tree)
    stored = canonical(tree)
    assert _limit_error(lambda: check_tree(stored)).limit == "nodes"
    assert from_document(to_document({"f": stored})) == {"f": stored}


@pytest.mark.parametrize(
    "source",
    [
        _exps(MAX_DEPTH - 2) + " * (-x)",
        "x - " + _exps(MAX_DEPTH - 3) + " * (-x)",
        "-(" * 60 + _exps(MAX_DEPTH - 1) + ")" * 60,
        "+".join(["x"] * 1000) + " ",
        "+".join(["x/(-2)"] * 285),
    ],
)
def test_an_accepted_text_at_a_limit_round_trips_through_its_canonical_render(
    source: str,
) -> None:
    """The canonical render of accepted text is read back; text limits bound user text only."""
    assert len(source) <= MAX_CHARACTERS
    canon = canonical(parse(source))
    assert canonical(parse(render(canon), rendered=True)).key == canon.key


def test_the_cli_refuses_with_exit_code_65_and_the_text(capsys: pytest.CaptureFixture[str]) -> None:
    code = run_cli(
        build_cli([ExpressionCheckStep]), ["model", "expression-check", "--expression", "x ** 101"]
    )
    assert code == 65
    assert str(_limit_error(lambda: parse("x ** 101"))) in capsys.readouterr().err


def test_the_notebook_facade_raises_the_limit_error_itself() -> None:
    with pytest.raises(ExpressionLimitError) as raised:
        spectrafit.expression_check(expression=_exps(MAX_DEPTH))
    assert type(raised.value) is ExpressionLimitError
    assert str(raised.value) == str(_limit_error(lambda: parse(_exps(MAX_DEPTH))))


_POSITIVE: Final = apply("greater", _X, const(0.0))

#: Ways to double a term whose copies only the canonical form merges into one chain.
_HIDDEN_DOUBLINGS: Final[dict[str, Callable[[Node], Node]]] = {
    "product-sign": lambda term: apply("multiply", term, apply("negative", term)),
    "negated-product": lambda term: apply(
        "negative",
        apply(
            "multiply", apply("negative", apply("negative", term)), apply("pow", term, const(1.0))
        ),
    ),
    "minus-minus": lambda term: apply("subtract", term, apply("negative", term)),
    "two-signs": lambda term: apply("add", term, apply("negative", apply("negative", term))),
    "power-one": lambda term: apply("add", term, apply("pow", term, const(1.0))),
    "where-alike": lambda term: apply("add", term, apply("where", _POSITIVE, term, term)),
}


@pytest.mark.parametrize("doubling", _HIDDEN_DOUBLINGS.values(), ids=_HIDDEN_DOUBLINGS)
def test_terms_only_the_canonical_form_merges_are_counted(
    doubling: Callable[[Node], Node],
) -> None:
    """8192 merged terms are accepted and load again; 16 384 are refused."""
    term: Node = _X
    for _ in range(13):
        term = doubling(term)
    document = to_document({"f": term})
    assert from_document(document)["f"].key == check_tree(term).key == canonical(term).key
    error = _limit_error(lambda: check_tree(doubling(term)))
    assert (error.limit, error.value) == ("terms", MAX_NODES + 1)


def test_an_exponent_is_judged_by_the_value_that_is_stored() -> None:
    """Two signs hide that 1e17 cancels: the stored exponent is 104, not a rounded 96 or 112."""
    error = _limit_error(lambda: parse("x ** (1e17 - -(104 - 1e17))"))
    assert (error.limit, error.value) == ("exponent", 104.0)
    accepted = parse("x ** (1e17 - -(94 - 1e17))")
    assert render(from_document(to_document({"f": accepted}))["f"]) == "x ** 94.0"


def test_a_fold_that_selects_a_branch_is_judged_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stored exponent is 104, which only the fold of ``2 ** 2`` shows."""
    folds = _record_constant_powers(monkeypatch)
    for base in ("x", "2"):
        source = f"{base} ** (1e17 + where(2 ** 2 > 3, 104 - 1e17, 0))"
        error = _limit_error(partial(parse, source))
        assert (error.limit, error.value) == ("exponent", 104.0)
    assert set(folds) == {"2.0 ** 2.0"}


@pytest.mark.parametrize(
    ("source", "value"),
    [
        ("x ** where(1e-308 * 1e-308 * 1e308 * 1e308 > 0.5, 1, 101)", 101.0),
        ("x ** (1e308 + 1e308 - 1e308 - 1e308 + 0.1 + 0.2)", math.inf),
    ],
)
def test_an_exponent_is_judged_as_the_evaluator_computes_it_too(source: str, value: float) -> None:
    """Exactly the product is 1 and the sum 0.3; operand by operand they are 0 and infinite."""
    error = _limit_error(lambda: parse(source))
    assert (error.limit, error.value) == ("exponent", value)


def test_rounding_in_the_evaluator_does_not_refuse_an_exponent_of_the_bound() -> None:
    """The sum is 100 exactly; added term by term it is 100.00000000000003."""
    tree = parse("x ** (43.1 + 52.7 + 42.8 + 55.3 - 93.9)")
    used = float(evaluate(check_tree(tree), axes={"x": [2.0]}, values={})[0])
    assert 2.0**100 < used < 2.0**100 * (1 + 1e-9)


def test_the_next_float_above_the_exponent_bound_is_refused() -> None:
    check_tree(apply("pow", _X, const(100.0)))
    above = math.nextafter(100.0, math.inf)
    assert _limit_error(lambda: check_tree(apply("pow", _X, const(above)))).value == above


def _params(prefix: str, count: int) -> list[Node]:
    """Return ``count`` different parameters.

    Args:
        prefix (str): The component id.
        count (int): How many.

    Returns:
        list[Node]: The parameter nodes.
    """
    return [ParamNode(name=f"{prefix}.p{index}") for index in range(count)]


def test_one_chain_holds_10000_terms_and_not_one_more() -> None:
    """As written and hidden behind two signs, where only the canonical form merges them."""
    half = apply("add", *_params("a", 5000))
    hidden = apply("negative", apply("negative", half))
    for other in (half, hidden):
        check_tree(apply("add", half, other))
        over = apply("add", half, other, _X)
        assert _limit_error(lambda over=over: check_tree(over)).limit == "terms"


def test_all_chains_hold_100000_terms_and_not_one_more() -> None:
    """Ten sums of 9999 terms and the sum of their ten ``exp`` hold 100 000 terms in all."""
    shared = apply("add", *_params("a", 4999))
    sums = [apply("add", shared, shared, ParamNode(name=f"b.p{index}")) for index in range(10)]
    total = apply("add", *(apply("exp", item) for item in sums))
    assert check_tree(total).key == canonical(total).key
    over = apply("add", total, _X)
    assert _limit_error(lambda: check_tree(over)).limit == "terms"


def _chains(count: int) -> Node:
    """Add ``exp`` of ``count`` different sums that each hold the same 8192 terms and one more.

    Args:
        count (int): The number of sums.

    Returns:
        Node: The tree; its canonical form has ``8193 * count`` terms in those sums.
    """
    shared: Node = _X
    for _ in range(13):
        shared = apply("add", shared, shared)
    total: Node = _X
    for index in range(count):
        chain = apply("add", shared, ParamNode(name=f"a.p{index}"))
        total = apply("add", total, apply("exp", chain))
    return total


def test_all_chains_together_are_bounded() -> None:
    """600 sums of 8193 terms hold few nodes, but writing them out took half a minute."""
    check_tree(_chains(2))
    error = _limit_error(lambda: check_tree(_chains(600)))
    assert (error.limit, error.value, error.bound) == ("terms", MAX_NODES + 1, MAX_NODES)
    assert "above 100000 together or, in one of them, above the terms limit of 10000" in str(error)


def test_a_count_past_every_float_is_refused_with_the_typed_error() -> None:
    """2^1100 terms are more than a float can hold, which must not end in an OverflowError."""
    term: Node = _X
    for _ in range(1100):
        term = apply("add", term, term)
    assert _limit_error(lambda: check_tree(term)).limit == "terms"


def test_the_terms_refusal_does_not_depend_on_the_operand_order() -> None:
    """Two products of one tree break the limit by different counts; either order says the same."""
    shared: Node = _X
    for _ in range(13):
        shared = apply("add", shared, shared)
    hidden = apply("negative", apply("negative", shared))
    two, three = apply("add", shared, hidden), apply("add", shared, hidden, hidden)
    texts = {
        str(_limit_error(lambda pair=pair: check_tree(apply("multiply", *pair))))
        for pair in ((two, three), (three, two))
    }
    assert len(texts) == 1


@pytest.mark.parametrize(("number", "shown"), [(10**400, " inf"), (-(10**400), " -inf")])
def test_a_python_integer_past_every_float_is_a_tracing_error(number: int, shown: str) -> None:
    with pytest.raises(TracingError, match=f"the constant{shown}"):
        trace(lambda x: x * number)


@given(
    factors=st.lists(
        st.one_of(
            st.sampled_from([0.0, 0.5, 2.0, 3.0, 2.0**-1074, 2.0**1000, 2.0**-600, 1e300]),
            st.floats(min_value=0, allow_infinity=False),
        ),
        max_size=8,
    )
)
def test_a_product_of_constants_folds_exactly_as_the_plain_rational_product(
    factors: list[float],
) -> None:
    """The product that stops early folds exactly when the full rational product is a float."""
    exact = math.prod(map(Fraction, factors), start=Fraction(1))
    try:
        fits = Fraction(float(exact)) == exact
    except OverflowError:
        fits = False
    folded = canonical(apply("multiply", const(1.0), const(1.0), *map(const, factors)))
    assert (isinstance(folded, ConstNode) and Fraction(folded.value) == exact) == fits


def test_a_long_product_of_constants_that_never_folds_is_canonical() -> None:
    """8192 tiny factors: folding them exactly would take minutes, so they stay as they are."""
    factor: Node = const(1.0000001e-300)
    for _ in range(13):
        factor = apply("multiply", factor, factor)
    form = check_tree(factor)
    assert isinstance(form, OpNode)
    assert len(form.args) == 2**13
