"""Canonical form, hash and display order of sf-ir.

The random trees come from the session fixtures of `tests/conftest.py` (seeds 0-9999).
"""

import hashlib
import itertools
import json
import math
import operator
import struct
from collections.abc import Callable, Iterator
from fractions import Fraction
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st
from tests.sf_ir_doors import checked, door_outcome, read_render, refused
from tests.sf_ir_golden import GOLDEN, GoldenEntry, golden_entries, golden_text

from spectrafit.model.ir.canonical import canonical, canonical_op
from spectrafit.model.ir.document import IrDocument, OpRecord, from_document
from spectrafit.model.ir.hashing import IR_VERSION, expression_hash
from spectrafit.model.ir.kernels import KERNELS
from spectrafit.model.ir.nodes import AxisNode, ConstNode, Node, NodeKind, OpNode, apply, const
from spectrafit.model.ir.ops import ALGEBRA_OPS, KERNEL_PARTIAL
from spectrafit.model.ir.text import parse, render

#: permutations are checked for nodes with at most this many operands.
MAX_PERMUTED = 6

X = AxisNode(name="x")


def _canon(source: str) -> Node:
    return canonical(parse(source))


def _shown(source: str) -> str:
    return render(_canon(source))


def _nodes(root: Node) -> Iterator[Node]:
    """Yield every distinct node of a tree once, children before parents.

    Yields:
        Node: The next node.
    """
    seen: set[str] = set()
    stack: list[tuple[Node, bool]] = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if node.key in seen:
            continue
        if expanded or not isinstance(node, OpNode):
            seen.add(node.key)
            yield node
            continue
        stack.append((node, True))
        stack.extend((arg, False) for arg in node.args)


@pytest.mark.parametrize(
    ("source", "shown"),
    [
        ("x - a.b", "x - a.b"),
        ("1 + x + 2", "x + 3.0"),
        ("x + 0", "x"),
        ("x * 1", "x"),
        ("-2 * x", "-(x * 2.0)"),
        ("x * -1", "-x"),
        ("-(-x)", "x"),
        ("(-x) * (-a.b)", "x * a.b"),
        ("x / -2", "-(x / 2.0)"),
        ("-2 / x", "-(2.0 / x)"),
        ("-x / -a.b", "x / a.b"),
        ("square(x)", "x ** 2.0"),
        ("x ** 1", "x"),
        ("2 ** 0.5 * x", "x * 2.0 ** 0.5"),
        ("2 ** -2 * x", "x * 0.25"),
        ("(-8) ** (1 / 3)", "(-8.0) ** (1.0 / 3.0)"),
        ("(-2) ** 3", "-8.0"),
        ("1 / 4", "0.25"),
        ("0 ** -1", "0.0 ** -1.0"),
        ("1e300 ** 2", "1e+300 ** 2.0"),
        ("1 / 0 * x", "x * (1.0 / 0.0)"),
        ("1e308 / 1e-308", "1e+308 / 1e-308"),
        ("sqrt(2) * a.s", "a.s * sqrt(2.0)"),
        ("sqrt(0.25)", "0.5"),
        ("sqrt(-1)", "sqrt(-1.0)"),
        ("abs(-3)", "3.0"),
        ("sign(-3) + sign(0) + sign(4)", "0.0"),
        ("where(1 > 2, x, a.b)", "a.b"),
        ("where(2 >= 2, x, a.b)", "x"),
        ("where(2 > 2, x, a.b)", "a.b"),
        ("where(x > 1, a.b, a.b)", "a.b"),
        ("where(x < 1, a.b, x)", "where(1.0 > x, a.b, x)"),
        ("1e308 * x * 10", "x * 10.0 * 1e+308"),
        ("x * 1e308 * 10 * 10", "x * 10.0 * 10.0 * 1e+308"),
        ("x + 0.3 + 0.2 + 0.1", "x + 0.1 + 0.2 + 0.3"),
        ("x + 1e17 + 1 - 1e17", "x + 1.0"),
        ("0.1 + 0.2 - 0.1 + x", "x + 0.2"),
        ("x * 3 * 0.1 * 1", "x * 0.1 * 3.0"),
        ("x - x", "-x + x"),
        ("2 * 3", "6.0"),
        ("0 * -1", "0.0"),
    ],
)
def test_the_canonical_rules_rewrite_as_specified(source: str, shown: str) -> None:
    assert _shown(source) == shown


@pytest.mark.parametrize(("source", "value"), [("exp(2)", 2.0), ("log(3)", 3.0), ("sin(1)", 1.0)])
def test_transcendentals_of_constants_are_not_folded(source: str, value: float) -> None:
    node = _canon(source)
    assert isinstance(node, OpNode)
    assert node.op == source[:3]
    folded = const(getattr(math, source[:3])(value))
    assert node.key != folded.key


@pytest.mark.parametrize(("source", "op"), [("x / x", "divide"), ("x * 0", "multiply")])
def test_x_over_x_and_x_times_zero_are_not_simplified(source: str, op: str) -> None:
    node = _canon(source)
    assert isinstance(node, OpNode)
    assert node.op == op
    assert {arg.key for arg in node.args} >= {X.key}


def test_gathered_constants_fold_only_when_exact_whatever_their_order() -> None:
    """Exact folds only: constants fold at once or stay apart in bit order.

    ``0.1 + 0.2 + 0.3`` has no float equal to its exact sum, so its terms stay; any order
    and any grouping of the text gives one key.
    """
    expected = _canon("x + 0.1 + 0.2 + 0.3")
    assert _canon("x + (0.3 + 0.2) + 0.1").key == expected.key
    assert _canon("0.3 + x + 0.2 + 0.1").key == expected.key
    assert isinstance(expected, OpNode)
    assert [arg.key for arg in expected.args[1:]] == [const(v).key for v in (0.1, 0.2, 0.3)]
    assert (
        _canon("0.3 + 0.2 + 0.1").key == canonical(apply("add", *map(const, (0.2, 0.1, 0.3)))).key
    )
    gathered = [const(0.1), X, const(0.2), const(0.3)]
    keys = {canonical(apply("add", *order)).key for order in itertools.permutations(gathered)}
    assert len(keys) == 1


_PYTHON: dict[str, Callable[[float, float], float]] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "**": operator.pow,
}

#: The op each operator of `_PYTHON` writes.
_OPS: dict[str, str] = {"+": "add", "-": "subtract", "*": "multiply", "/": "divide", "**": "pow"}


def _written(value: float) -> Node:
    """Build a number as the string door reads it: a sign is ``negative`` of the constant.

    The fold is built in code, not parsed: the string door refuses a constant exponent above
    100, and the fold rules hold for every exponent.

    Args:
        value (float): The number.

    Returns:
        Node: The constant, or ``negative`` of its magnitude.
    """
    return apply("negative", const(-value)) if math.copysign(1.0, value) < 0 else const(value)


_EXACT: dict[str, Callable[[Fraction, Fraction], Fraction]] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
}


def _exact_result(left: float, right: float, op: str) -> Fraction | None:
    """Return the exact rational result of a constant operation, or None where none exists.

    ``**`` is exact only for an integral exponent; division by zero has no result.

    Returns:
        Fraction | None: The exact result.
    """
    if op == "**":
        if not right.is_integer() or abs(right) > 1074 or (left == 0 and right < 0):
            return None
        return Fraction(left) ** int(right)
    if op == "/" and right == 0:
        return None
    return _EXACT[op](Fraction(left), Fraction(right))


@given(
    st.floats(allow_nan=False, allow_infinity=False),
    st.floats(allow_nan=False, allow_infinity=False),
    st.sampled_from(sorted(_PYTHON)),
)
def test_a_constant_subtree_folds_exactly_or_not_at_all(left: float, right: float, op: str) -> None:
    """A constant ``+ - * / **`` folds iff a float equals its exact result.

    The fold, where it happens, has the bits Python computes, since Python rounds correctly
    and an exact result needs no rounding.
    """
    node = canonical(apply(_OPS[op], _written(left), _written(right)))
    exact = _exact_result(left, right, op)
    try:
        value = float(exact) if exact is not None else math.nan
    except OverflowError:
        value = math.nan
    if math.isfinite(value) and Fraction(value) == exact:
        assert node.key == const(value).key
        assert value == _PYTHON[op](left, right)
    else:
        assert not isinstance(node, ConstNode)


def test_canon_is_idempotent_on_every_random_tree(sf_ir_canonical_trees: tuple[Node, ...]) -> None:
    unstable = [
        seed for seed, tree in enumerate(sf_ir_canonical_trees) if canonical(tree).key != tree.key
    ]
    assert unstable == []


def test_add_and_multiply_operand_permutations_keep_the_hash(
    sf_ir_canonical_trees: tuple[Node, ...],
) -> None:
    """Every permutation of every ``add``/``multiply`` with k <= 6 operands keeps the hash.

    The Merkle key of the node stays, so the hash of the whole tree does; the counts show
    that the check ran.
    """
    checked = permutations = 0
    broken: list[tuple[int, str]] = []
    for seed, tree in enumerate(sf_ir_canonical_trees):
        for node in _nodes(tree):
            if not (isinstance(node, OpNode) and node.op in {"add", "multiply"}):
                continue
            if len(node.args) > MAX_PERMUTED:
                continue
            checked += 1
            for order in itertools.permutations(node.args):
                permutations += 1
                if canonical_op(node.op, *order).key != node.key:
                    broken.append((seed, render(node)))
    assert broken == []
    assert checked > 1000
    assert permutations > 10 * checked


def test_operand_permutations_of_the_raw_trees_keep_the_hash(
    sf_ir_trees: tuple[Node, ...],
) -> None:
    """Every ``add``/``multiply`` of the raw trees, before canonicalisation, as written.

    Its operands are made canonical one by one; every permutation of them gives one key.
    Raw nodes can hold several constants, so this exercises the value-order fold.
    """
    checked = 0
    broken: list[tuple[int, str]] = []
    for seed, tree in enumerate(sf_ir_trees):
        for node in _nodes(tree):
            if not (isinstance(node, OpNode) and node.op in {"add", "multiply"}):
                continue
            operands = [canonical(arg) for arg in node.args]
            checked += 1
            keys = {canonical_op(node.op, *order).key for order in itertools.permutations(operands)}
            if len(keys) != 1:
                broken.append((seed, render(node)))
    assert broken == []
    assert checked > 10_000


def test_display_order_is_independent_of_hash_order() -> None:
    """``x - mu`` and ``-mu + x`` hash alike and display alike.

    ``mu`` is written as a qualified parameter: a bare ``mu`` is an unknown name.
    Display order is axes, then parameters, then constants.
    """
    written = _canon("x - g1.mu")
    reordered = _canon("-g1.mu + x")
    assert written.key == reordered.key
    assert render(written) == render(reordered) == "x - g1.mu"
    assert isinstance(written, OpNode)
    hash_order = [arg.key for arg in written.args]
    assert hash_order == sorted(hash_order)
    assert _shown("2 + g1.mu * 3 + x * 4 + g1.mu") == "x * 4.0 + g1.mu + g1.mu * 3.0 + 2.0"
    assert _shown("3 * g1.mu * x") == "x * g1.mu * 3.0"


#: The canonical random trees within the input limits, whose hashes the round trip
#: compares: 10 000 less the trees with a constant exponent above 100 in absolute value.
ROUND_TRIP_COMPARED: Final = 9518


def _reparsed(tree: Node) -> Node:
    """Render a tree and read it back through the string door.

    Args:
        tree (Node): A canonical tree.

    Returns:
        Node: The tree the string door reads from its text.
    """
    return read_render(render(tree))


def test_the_round_trip_keeps_the_hash(sf_ir_canonical_trees: tuple[Node, ...]) -> None:
    """``hash(canon(parse(render(n)))) == hash(n)`` for the 10^4 trees of seeds 0-9999.

    A tree over an input limit (a constant exponent above 100 in absolute value) is
    refused by the string door with the text the limits give the tree itself, tree by tree;
    the refused trees are counted apart, and the others are compared by hash.
    """
    pairs = [
        (door_outcome(_reparsed, tree), door_outcome(checked, tree))
        for tree in sf_ir_canonical_trees
    ]
    assert len(pairs) == 10_000
    assert [seed for seed, (read, own) in enumerate(pairs) if read != own] == []
    assert sum(1 for _, own in pairs if not refused(own)) == ROUND_TRIP_COMPARED


def test_a_changed_version_salt_changes_every_hash(
    sf_ir_canonical_trees: tuple[Node, ...],
) -> None:
    unchanged = [
        seed
        for seed, tree in enumerate(sf_ir_canonical_trees)
        if expression_hash(tree, version="sf-ir/0.2") == expression_hash(tree)
    ]
    assert len(sf_ir_canonical_trees) == 10_000
    assert unchanged == []


def test_a_malformed_version_salt_is_refused() -> None:
    with pytest.raises(ValueError, match="not an IR version"):
        expression_hash(X, version="sf-ir/1")


def _stored_entries() -> tuple[GoldenEntry, ...]:
    body = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert body["schema_version"] == IR_VERSION
    return tuple(GoldenEntry.model_validate(entry) for entry in body["entries"])


def _oracle_hash(document: IrDocument) -> str:
    """Recompute ``sha256("sf-ir/0.1|" + merkle_key(root))`` from the JSON records alone.

    An independent reading of the pre-images (a constant is its
    IEEE-754 bits as 16 hex digits); it shares no code with `spectrafit.model.ir`.

    Returns:
        str: The hash of output ``f``.
    """
    keys: list[str] = []
    for record in document.model_dump(mode="json")["nodes"]:
        kind = record["kind"]
        if kind == "op":
            pre_image = f"o:{record['op']}({','.join(keys[arg] for arg in record['args'])})"
        elif kind == "const":
            pre_image = "c:" + struct.pack(">d", float(record["value"])).hex()
        else:
            pre_image = f"{kind[0]}:{record['name']}"
        keys.append(hashlib.sha256(pre_image.encode()).hexdigest())
    root = keys[document.outputs["f"]]
    return hashlib.sha256(f"sf-ir/0.1|{root}".encode()).hexdigest()


def test_the_golden_hashes_follow_the_salted_merkle_key() -> None:
    """At least 31 entries, one per node kind, algebra op with kernel_partial and kernel op.

    31 with the first 9 kernels; one more per kernel op added since (edges, decays, core
    peaks, NIST StRD test functions, resonances).
    """
    stored = _stored_entries()
    names = {entry.name for entry in stored}
    required = {
        *(f"kind:{kind.value}" for kind in NodeKind),
        *(f"op:{spec.name}" for spec in (*ALGEBRA_OPS, KERNEL_PARTIAL)),
        *(f"kernel:{spec.kind}" for spec in KERNELS),
    }
    assert len(required) == len(NodeKind) + len(ALGEBRA_OPS) + 1 + len(KERNELS) >= 31
    assert required <= names
    assert len(stored) == len(names) >= 31
    assert stored == golden_entries()
    assert GOLDEN.read_text(encoding="utf-8") == golden_text(stored)
    for entry in stored:
        document = IrDocument.model_validate(entry.document)
        assert entry.hash == _oracle_hash(document) == document.hashes["f"]
        (root,) = from_document(document).values()
        assert expression_hash(root) == entry.hash


def test_each_golden_op_entry_holds_its_op() -> None:
    """An ``op:`` or ``kernel:`` entry holds that op after canonicalisation.

    `subtract` is the one op canonical form removes (rule 1): it becomes ``add`` of a
    ``negative``.
    """
    for entry in _stored_entries():
        kind, _, name = entry.name.partition(":")
        document = IrDocument.model_validate(entry.document)
        ops = {record.op for record in document.nodes if isinstance(record, OpRecord)}
        if kind in {"op", "kernel"} and name != "subtract":
            assert name in ops, entry.name
        if name == "subtract":
            assert {"add", "negative"} <= ops
