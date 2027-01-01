"""The string door of sf-ir: grammar, name rules, refusals."""

import inspect
import math
import sys
from collections.abc import Callable
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st

from spectrafit.errors import SpectraFitError
from spectrafit.model.ascii_names import NonAsciiExpressionError
from spectrafit.model.ir.canonical import canonical
from spectrafit.model.ir.document import IrDocument, OpRecord, from_document, to_document
from spectrafit.model.ir.hashing import IR_VERSION, expression_hash
from spectrafit.model.ir.limits import MAX_CHARACTERS, MAX_DEPTH, MAX_NODES, ExpressionLimitError
from spectrafit.model.ir.nodes import AxisNode, ConstNode, Node, OpNode, ParamNode, apply, const
from spectrafit.model.ir.text import ExpressionSyntaxError, parse, render


def _shape(node: Node) -> str:
    """Write a tree as nested op names, so a test can state the parse it expects.

    Returns:
        str: The nested form.
    """
    if isinstance(node, OpNode):
        return f"{node.op}({', '.join(_shape(arg) for arg in node.args)})"
    if isinstance(node, ConstNode):
        return repr(node.value)
    return node.name


@pytest.mark.parametrize(
    ("source", "shape"),
    [
        ("1 + 2 * x", "add(1.0, multiply(2.0, x))"),
        ("x - a.b - 1", "subtract(subtract(x, a.b), 1.0)"),
        ("x / a.b / 2", "divide(divide(x, a.b), 2.0)"),
        ("-x ** 2", "negative(pow(x, 2.0))"),
        ("x ** -2", "pow(x, negative(2.0))"),
        ("2 ** 3 ** x", "pow(2.0, pow(3.0, x))"),
        ("+x", "x"),
        ("--x", "negative(negative(x))"),
        ("(x + 1) * a.b", "multiply(add(x, 1.0), a.b)"),
        ("square(x)", "pow(x, 2.0)"),
        ("where(x < a.c, x, 0)", "where(greater(a.c, x), x, 0.0)"),
        ("where(x <= a.c, x, 0)", "where(greater_equal(a.c, x), x, 0.0)"),
        ("where(x >= 1 + a.c, 1, 0)", "where(greater_equal(x, add(1.0, a.c)), 1.0, 0.0)"),
        ("erf(x) + exp(x) + log(x)", "add(add(erf(x), exp(x)), log(x))"),
        ("sin(x) * cos(x) / sqrt(x)", "divide(multiply(sin(x), cos(x)), sqrt(x))"),
        ("abs(x) - sign(x)", "subtract(abs(x), sign(x))"),
        pytest.param("pi * x", f"multiply({math.pi!r}, x)", id="pi * x-multiply(math.pi, x)"),
        (" 1.5e-3\t*\nx ", "multiply(0.0015, x)"),
        (".5 + 1. + 2E2", "add(add(0.5, 1.0), 200.0)"),
    ],
)
def test_the_grammar_follows_python_precedence(source: str, shape: str) -> None:
    assert _shape(parse(source)) == shape


def test_a_declared_axis_is_an_axis_and_a_qualified_name_a_parameter() -> None:
    node = parse("t * a.b", axes=("t",))
    assert isinstance(node, OpNode)
    axis, parameter = node.args
    assert axis == AxisNode(name="t")
    assert parameter == ParamNode(name="a.b")


@pytest.mark.parametrize(
    ("source", "column", "message"),
    [
        ("x^2", 2, "'^' is not exponentiation; use '**'"),
        ("e * x", 1, "unknown name 'e'"),
        ("mu + x", 1, "unknown name 'mu'"),
        ("x + inf", 5, "'inf' is not allowed"),
        ("x > 1", 3, "a comparison is valid only as the condition of where(...)"),
        ("where((x > 1), x, 0)", 10, "a comparison is valid only as the condition of where(...)"),
        ("where(x > 1 > 0, x, 0)", 13, "comparisons cannot be chained"),
        ("where(x, x, 0)", 8, "where(...) needs a comparison first"),
        ("a.b.c", 1, "'a.b.c' is not of the form <component id>.<parameter>"),
        ("exp.mu", 1, "'exp' in 'exp.mu' is a reserved name"),
        ("a.pi", 1, "'pi' in 'a.pi' is a reserved name"),
        ("a.inf", 1, "'inf' in 'a.inf' is a reserved name"),
        ("a.1b", 1, "'1b' in 'a.1b' is not an identifier"),
        ("expp(x)", 1, "unknown function 'expp'; did you mean 'exp'?"),
        ("gaussian(x)", 1, "unknown function 'gaussian'; known: exp"),
        ("exp + x", 1, "function 'exp' needs its arguments in parentheses"),
        ("x == 1", 3, "'==' is not supported"),
        ("x != 1", 3, "'!=' is not supported"),
        ("2 x", 3, "unexpected 'x'"),
        ("x +", 4, "unexpected end of expression"),
        ("(x", 3, "unexpected end of expression"),
        ("x $ 1", 3, "unexpected character '$'"),
        ("1e999 * x", 1, "number '1e999' is out of the float64 range"),
        (")", 1, "unexpected ')'"),
    ],
)
def test_a_broken_expression_names_the_rule_and_the_column(
    source: str, column: int, message: str
) -> None:
    with pytest.raises(ExpressionSyntaxError) as caught:
        parse(source)
    error = caught.value
    assert isinstance(error, SpectraFitError)
    assert message in error.problem
    assert f"at column {column}\n" in error.problem
    assert error.problem.endswith(f"\n  {source}\n  {' ' * (column - 1)}^\n")
    assert error.next_step == "correct the expression at the marked column"


def test_the_string_door_refuses_non_ascii_text_with_the_ascii_guard() -> None:
    with pytest.raises(NonAsciiExpressionError) as caught:
        parse("x − a.b")
    (violation,) = caught.value.violations
    assert (violation.column, violation.replacement) == (3, "-")


@given(st.floats(allow_nan=False, allow_infinity=False))
def test_every_finite_constant_reads_back_bit_for_bit(value: float) -> None:
    """A constant is written with `repr`; a negative one reads back as `negative` of its size."""
    node = ConstNode(value=value)
    read = parse(render(node))
    if isinstance(read, OpNode):
        assert read.op == "negative"
        (read,) = read.args
        assert isinstance(read, ConstNode)
        read = ConstNode(value=-read.value)
    assert read.key == node.key


@pytest.mark.parametrize(
    ("source", "shown"),
    [
        ("x - (a.b - x)", "x - (a.b - x)"),
        ("(x - 1) * (x + 1)", "(x - 1.0) * (x + 1.0)"),
        ("x / (a.b * x)", "x / (x * a.b)"),
        ("(2 ** 3) ** x", "(2.0 ** 3.0) ** x"),
        ("(-2.0) ** 2", "(-2.0) ** 2.0"),
        ("-(x * a.b)", "-(x * a.b)"),
        ("x - -1.0", "x - -1.0"),
        ("where(x > 1, x, a.b)", "where(x > 1.0, x, a.b)"),
    ],
)
def test_render_parenthesises_only_where_the_grammar_needs_it(source: str, shown: str) -> None:
    text = render(parse(source))
    assert text == shown
    assert render(parse(text)) == text


@pytest.mark.parametrize("axis", ["exp", "a.b", "1x", "pi"])
def test_an_invalid_axis_declaration_is_refused(axis: str) -> None:
    with pytest.raises(ValueError, match=r"^axis "):
        parse("x", axes=(axis,))


def test_the_longest_sum_the_character_limit_allows_is_read_written_and_hashed() -> None:
    """A sum at the character limit parses into one flat ``add`` and round-trips."""
    tail = " - x + 0.1 + 0.2"
    terms = (MAX_CHARACTERS - len(tail) + len(" + ")) // len(" + p000.a")
    source = " + ".join(f"p{index:03d}.a" for index in range(terms)) + tail
    assert len(source) <= MAX_CHARACTERS
    canon = canonical(parse(source))
    assert isinstance(canon, OpNode)
    assert canon.op == "add"
    assert len(canon.args) == terms + 3
    assert canonical(parse(render(canon))).key == canon.key


@pytest.mark.parametrize("terms", [600, 10_000])
def test_a_long_sum_built_in_code_is_written_and_hashed_without_recursion(terms: int) -> None:
    """A sum longer than the string door reads is written, stored and hashed.

    Read back as a canonical form, it has no node limit, and its flattened terms are bounded.
    """
    node: Node = AxisNode(name="x")
    for index in range(terms):
        node = apply("add", node, ParamNode(name=f"p{index}.a"))
    canon = canonical(node)
    assert isinstance(canon, OpNode)
    assert len(canon.args) == terms + 1
    if terms + 2 <= MAX_NODES:
        (loaded,) = from_document(to_document({"f": canon})).values()
        assert expression_hash(loaded) == expression_hash(canon)
        assert parse(render(canon), rendered=True).key != canon.key
        return
    with pytest.raises(ExpressionLimitError, match="above the terms limit of 10000"):
        to_document({"f": canon})
    leaves = [arg for arg in canon.args if not isinstance(arg, OpNode)]
    assert len(leaves) == len(canon.args)
    written_elsewhere = IrDocument(
        schema_version=IR_VERSION,
        nodes=(*leaves, OpRecord(op="add", args=tuple(range(len(leaves))))),
        outputs={"f": len(leaves)},
        hashes={"f": expression_hash(canon)},
    )
    with pytest.raises(ExpressionLimitError, match="above the terms limit of 10000"):
        from_document(written_elsewhere)
    with pytest.raises(ExpressionLimitError, match="above the nodes limit of 10000"):
        parse(render(canon), rendered=True)


#: Each nesting kind: its opening and closing text, the most levels of it within the depth
#: limit and the depth one level more has. A ``where`` holds a comparison, one level more than
#: a leaf; its comparison's right side nests two levels per ``where``.
_DEPTH_NESTS: Final = [
    ("exp(", ")", 63, 65),
    ("square(", ")", 63, 65),
    ("x ** ", "", 63, 65),
    ("where(x > 0, ", ", x)", 62, 65),
    ("where(x > 0, x, ", ")", 62, 65),
    ("where(x > ", ", x, x)", 31, 65),
]


@pytest.mark.parametrize(("open_text", "close_text", "levels", "refused"), _DEPTH_NESTS)
def test_nesting_up_to_the_depth_limit_is_read_and_one_level_more_is_refused(
    open_text: str, close_text: str, levels: int, refused: int
) -> None:
    """Calls, ``where``, signs and exponents nest up to `MAX_DEPTH`, never more.

    The refusal is the typed `ExpressionLimitError` naming the depth, never a `RecursionError`.
    """
    deepest = open_text * levels + "x" + close_text * levels
    assert canonical(parse(deepest)).key == canonical(parse(render(canonical(parse(deepest))))).key
    more = levels + 1
    with pytest.raises(ExpressionLimitError, match=f"has depth {refused}, above the depth limit"):
        parse(open_text * more + "x" + close_text * more)


@pytest.mark.structural
@pytest.mark.parametrize(
    ("open_text", "close_text", "signs"), [("(", ")", 0), ("+", "", 0), ("-", "", 1999)]
)
def test_parentheses_and_signs_make_no_level(open_text: str, close_text: str, signs: int) -> None:
    """Parentheses and ``+`` make no node and ``-`` no level (the canonical form moves signs).

    So they nest as far as the character limit, which then refuses.
    """
    levels = (MAX_CHARACTERS - 1) // len(open_text + close_text)
    tree = _with_headroom(lambda: parse(open_text * levels + "x" + close_text * levels))
    found = 0
    while isinstance(tree, OpNode):
        tree, found = tree.args[0], found + 1
    assert (tree, found) == (AxisNode(name="x"), signs)
    more = levels + 1
    with pytest.raises(ExpressionLimitError, match="above the characters limit of 2000"):
        parse(open_text * more + "x" + close_text * more)


#: The frames left free under the recursion limit when the pressure tests below parse: about
#: 900 of the default 1000 are already in use, as under mutmut's trampolines or a deep caller.
_HEADROOM = 100


def _stack_depth() -> int:
    """Count the Python frames on the call stack, this one included.

    Returns:
        int: The number of frames.
    """
    depth = 0
    frame = inspect.currentframe()
    while frame is not None:
        depth += 1
        frame = frame.f_back
    return depth


def _with_headroom[Result](call: Callable[[], Result]) -> Result:
    """Run a call with only `_HEADROOM` frames left below the recursion limit.

    The helper recurses until the stack is that deep, whatever pytest already uses, then runs
    the call there.

    Args:
        call (Callable[[], Result]): The work to run.

    Returns:
        Result: What the call returns.
    """
    if sys.getrecursionlimit() - _stack_depth() <= _HEADROOM:
        return call()
    return _with_headroom(call)


def _read_write_and_hash(source: str) -> tuple[str, str, str]:
    """Parse, canonicalise, render, re-parse, hash and store an expression.

    Args:
        source (str): The expression text.

    Returns:
        tuple[str, str, str]: The hash of the parse, of the re-parsed rendering and of the
        tree loaded back from its document.
    """
    tree = parse(source)
    shown = render(canonical(tree))
    (loaded,) = from_document(to_document({"f": tree})).values()
    return expression_hash(tree), expression_hash(parse(shown)), expression_hash(loaded)


@pytest.mark.parametrize(("open_text", "close_text", "levels", "refused"), _DEPTH_NESTS)
@pytest.mark.structural
def test_nesting_at_the_depth_limit_parses_with_a_constant_number_of_frames(
    open_text: str, close_text: str, levels: int, refused: int
) -> None:
    """Each nesting kind at the depth limit parses, renders, hashes near the recursion limit.

    The parser keeps the nesting on its own stack, so it needs a constant number of Python
    frames: the work succeeds with 900 of 1000 frames in use, and one level more is still
    refused with the typed error.
    """
    deepest = open_text * levels + "x" + close_text * levels
    hashes = _with_headroom(lambda: _read_write_and_hash(deepest))
    assert hashes == (expression_hash(parse(deepest)),) * 3
    too_deep = open_text * (levels + 1) + "x" + close_text * (levels + 1)
    with pytest.raises(ExpressionLimitError, match=f"has depth {refused},"):
        _with_headroom(lambda: parse(too_deep))


@pytest.mark.structural
def test_siblings_take_the_depth_of_the_deepest_one() -> None:
    """A sum of three terms 63 deep has depth 64; one term one level deeper is refused."""
    chain = "exp(" * 62 + "x" + ")" * 62
    siblings = _with_headroom(lambda: parse(f"{chain} + {chain} - {chain}"))
    assert isinstance(siblings, OpNode)
    assert siblings.op == "subtract"
    with pytest.raises(ExpressionLimitError, match="has depth 65,"):
        _with_headroom(lambda: parse(f"{chain} + exp({chain}) - {chain}"))


def test_a_deep_tree_built_in_code_is_canonicalised_rendered_and_stored() -> None:
    """A tree 10 000 levels deep never reaches Python's recursion limit outside the parser."""
    node: Node = AxisNode(name="x")
    for level in range(10_000):
        node = apply("exp" if level % 2 else "negative", apply("subtract", node, const(1.0)))
    canon = canonical(node)
    shown = render(canon)
    assert shown.count("exp(") == 5_000
    with pytest.raises(ExpressionLimitError, match="above the depth limit of 64"):
        from_document(to_document({"f": node}))
    with pytest.raises(ExpressionLimitError, match="above the characters limit"):
        parse(shown)


@pytest.mark.parametrize(
    "unit", ["-x", "+x", "x ** 2", "exp(x)", "square(x)", "where(x > 0, x, x)"]
)
@pytest.mark.parametrize("joiner", [" + ", " * "])
def test_a_flat_chain_has_the_depth_of_one_term(unit: str, joiner: str) -> None:
    """A chain of 90 terms is one level above its terms, as the canonical form flattens it."""
    tree = parse(joiner.join([unit] * 90))
    assert isinstance(tree, OpNode)
    assert tree.op == ("add" if joiner == " + " else "multiply")


@pytest.mark.structural
def test_mixed_nesting_counts_every_level_toward_the_depth_limit() -> None:
    """Call and exponent levels add up, signs not: 31 repetitions of two levels parse, 32 not."""
    unit, close = "-(exp(x ** ", ")) "
    assert isinstance(_with_headroom(lambda: parse(unit * 31 + "x" + close * 31)), OpNode)
    with pytest.raises(
        ExpressionLimitError, match=f"has depth 65, above the depth limit of {MAX_DEPTH}"
    ):
        _with_headroom(lambda: parse(unit * 32 + "x" + close * 32))
