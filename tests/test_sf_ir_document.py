"""The JSON form of sf-ir: node order, sharing, load checks."""

import json

import pytest

from spectrafit.errors import SpectraFitError
from spectrafit.model.ir.canonical import canonical
from spectrafit.model.ir.derivative import derivatives
from spectrafit.model.ir.document import (
    IrDocument,
    IrDocumentError,
    OpRecord,
    from_document,
    to_document,
)
from spectrafit.model.ir.hashing import expression_hash
from spectrafit.model.ir.limits import ExpressionLimitError, LimitKind, check_tree
from spectrafit.model.ir.nodes import AxisNode, ConstNode, Node, OpNode, ParamNode, apply, const
from spectrafit.model.ir.text import parse
from spectrafit.schema.canonical import canonical_json

X = AxisNode(name="x")


def _ops(document: IrDocument) -> list[str]:
    return [record.op if isinstance(record, OpRecord) else "" for record in document.nodes]


def test_nodes_are_post_order_from_the_outputs_in_name_order() -> None:
    """Outputs by name, children in canonical operand order, each node once."""
    f = parse("exp(x) * g1.a")
    g = parse("exp(x) + 1")
    document = to_document({"g": g, "f": f})
    order: list[str] = []
    for root in (f, g):
        order.extend(_post_order(canonical(root), set(order)))
    keys = [_rebuild(document, position).key for position in range(len(document.nodes))]
    assert keys == order
    assert len(keys) == len(set(keys))
    assert list(document.outputs) == ["f", "g"]


def _post_order(node: Node, seen: set[str]) -> list[str]:
    """List the keys of a tree in post-order, skipping keys already seen.

    Returns:
        list[str]: The new keys in visit order.
    """
    if node.key in seen:
        return []
    found: list[str] = []
    for arg in node.args if isinstance(node, OpNode) else ():
        found.extend(_post_order(arg, seen | set(found)))
    if node.key not in found:
        found.append(node.key)
    return found


def _rebuild(document: IrDocument, position: int) -> Node:
    """Rebuild the node at a position.

    Returns:
        Node: The node.
    """
    record = document.nodes[position]
    if isinstance(record, OpRecord):
        return apply(record.op, *(_rebuild(document, arg) for arg in record.args))
    return record


def test_a_shared_subtree_is_stored_once_and_outputs_share_nodes() -> None:
    shared = apply("exp", X)
    document = to_document({"f": apply("multiply", shared, shared), "df": shared})
    assert _ops(document).count("exp") == 1
    loaded = from_document(document)
    assert loaded["df"].key == shared.key
    assert document.hashes == {name: expression_hash(node) for name, node in loaded.items()}


def test_the_canonical_json_bytes_round_trip() -> None:
    document = to_document({"f": parse("x * 0.1 + g1.a ** -2.5 - 1e-300")})
    data = canonical_json(document.model_dump(mode="json"))
    again = IrDocument.model_validate(json.loads(data))
    assert again == document
    assert canonical_json(again.model_dump(mode="json")) == data
    (root,) = from_document(again).values()
    assert root.key == canonical(parse("x * 0.1 + g1.a ** -2.5 - 1e-300")).key


def test_an_older_minor_is_checked_under_its_own_salt() -> None:
    """A stored hash is checked under the salt of its stored version, never re-salted."""
    node = parse("x + g1.a")
    older = to_document({"f": node}, version="sf-ir/0.0")
    assert older.hashes["f"] == expression_hash(node, version="sf-ir/0.0")
    assert from_document(older)["f"].key == canonical(node).key
    resalted = older.model_copy(update={"hashes": {"f": expression_hash(node)}})
    with pytest.raises(IrDocumentError, match="does not match"):
        from_document(resalted)


def _broken(**update: object) -> IrDocument:
    """Return a valid one-output document with some fields replaced.

    Returns:
        IrDocument: The document.
    """
    document = to_document({"f": parse("exp(x) + g1.a")})
    return document.model_copy(update=update)


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (_broken(schema_version="sf-ir/1.0"), "understands sf-ir/0.1, not sf-ir/1.0"),
        (_broken(schema_version="sf-ir/0.2"), "understands sf-ir/0.1, not sf-ir/0.2"),
        (_broken(hashes={"f": "0" * 64}), "the hash of output 'f' does not match its nodes"),
        (_broken(hashes={}), "the outputs and their hashes name different expressions"),
        (_broken(outputs={"f": 9}), "output 'f' points to node 9, outside the node list"),
        (
            _broken(nodes=(OpRecord(op="exp", args=(1,)), X)),
            "node 0 names an operand that is not an earlier node",
        ),
        (
            _broken(nodes=(X, OpRecord(op="exp", args=(1,)))),
            "node 1 names an operand that is not an earlier node",
        ),
        (_broken(nodes=(X, OpRecord(op="nope", args=(0,)))), "node 1 is not a valid op"),
        (
            _broken(
                nodes=(X, ConstNode(value=1.0), OpRecord(op="add", args=(1, 0))),
                outputs={"f": 2},
            ),
            "output 'f' is not in canonical form",
        ),
    ],
)
def test_a_broken_document_is_refused_on_load(document: IrDocument, message: str) -> None:
    with pytest.raises(IrDocumentError, match=message) as caught:
        from_document(document)
    assert isinstance(caught.value, SpectraFitError)


def _exps(count: int) -> Node:
    """Nest ``exp`` around the parameter ``a.k``.

    Args:
        count (int): How many.

    Returns:
        Node: The expression.
    """
    return parse("exp(" * count + "a.k" + ")" * count)


def _product(count: int) -> Node:
    """Multiply sums that all read the parameter ``a.k``, each with a parameter of its own.

    The derivative in ``a.k`` is a sum of ``count`` products of ``count - 1`` factors.

    Args:
        count (int): How many sums.

    Returns:
        Node: The expression, one flat product.
    """
    shared = ParamNode(name="a.k")
    sums = (apply("add", shared, ParamNode(name=f"p{place}.k")) for place in range(count))
    return apply("multiply", *sums)


@pytest.mark.parametrize(
    ("accepted", "refused", "limit"),
    [
        (parse("a.k ** -99"), parse("a.k ** -100"), "exponent"),
        (_exps(62), _exps(63), "depth"),
        (_product(300), _product(320), "terms"),
    ],
    ids=["exponent", "depth", "terms"],
)
def test_a_derivative_that_could_not_be_loaded_is_not_written(
    accepted: Node, refused: Node, limit: LimitKind
) -> None:
    """Each expression keeps the limits; the derivative of the larger one breaks one of them."""
    check_tree(refused)
    slope = derivatives(accepted, ("a.k",)).partials["a.k"]
    assert from_document(to_document({"df": slope}))["df"].key == canonical(slope).key
    outputs = {"f": refused, "df": derivatives(refused, ("a.k",)).partials["a.k"]}
    with pytest.raises(ExpressionLimitError) as caught:
        to_document(outputs)
    assert caught.value.limit == limit
    assert "Next step: " in str(caught.value)


def test_a_version_the_reader_does_not_know_is_not_written() -> None:
    with pytest.raises(IrDocumentError, match=r"understands sf-ir/0\.1, not sf-ir/0\.2") as caught:
        to_document({"f": X}, version="sf-ir/0.2")
    assert str(caught.value).endswith("Next step: write the document as sf-ir/0.1.")


@pytest.mark.parametrize("version", ["sf-ir/0.1.5", "xsf-ir/0.1", "sf-ir/0.1x", "sf-ir/01.1"])
def test_a_malformed_schema_version_is_refused(version: str) -> None:
    with pytest.raises(ValueError, match="schema_version"):
        IrDocument(schema_version=version, nodes=(X,), outputs={"f": 0}, hashes={"f": ""})


def test_a_leaf_record_is_validated_like_a_node() -> None:
    with pytest.raises(ValueError, match="reserved name"):
        IrDocument.model_validate(
            {
                "schema_version": "sf-ir/0.1",
                "nodes": [{"kind": "param", "name": "g1.pi"}],
                "outputs": {"f": 0},
                "hashes": {"f": "0" * 64},
            }
        )
    assert ParamNode(name="g1.a").model_dump(mode="json") == {"kind": "param", "name": "g1.a"}
    assert const(2.0).model_dump(mode="json") == {"kind": "const", "value": 2.0}
