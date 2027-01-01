"""The JSON form of sf-ir: a hash-consed node list with named outputs.

A document holds the canonical outputs as one node list in which every node appears once
and an `op` names its operands by their earlier positions, so there are no cycles. The list order is
fixed: post-order from the outputs taken in name order, children in canonical operand order, each
node at its first visit. The hash does not depend on that order; the bytes of the document, and any
digest over them, do.

Each output carries its expression hash next to the nodes. On load the hash is recomputed
under the salt of the stored ``schema_version``, never re-salted, and a mismatch is an
error. A reader accepts its own MAJOR and any MINOR up to its own.

The module is named ``document`` and not ``json``, so it does not shadow the standard library
module.
"""

from collections.abc import Mapping
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from spectrafit.errors import SpectraFitError, describe
from spectrafit.model.ir.canonical import canonical
from spectrafit.model.ir.hashing import (
    IR_MAJOR,
    IR_MINOR,
    IR_VERSION,
    VERSION_PATTERN,
    expression_hash,
)
from spectrafit.model.ir.limits import check_tree
from spectrafit.model.ir.nodes import AxisNode, ConstNode, Node, NodeKind, OpNode, ParamNode


class IrDocumentError(SpectraFitError, ValueError):
    """A stored sf-ir document cannot be loaded: wrong version, broken list or hash mismatch."""


class OpRecord(BaseModel):
    """An `op` node in the node list; leaves are stored as their node models.

    Attributes:
        kind (Literal[NodeKind.OP]): The node kind.
        op (str): The op name.
        args (tuple[int, ...]): The positions of the operands in the node list, in order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[NodeKind.OP] = NodeKind.OP
    op: str
    args: tuple[int, ...]


type NodeRecord = Annotated[
    ParamNode | AxisNode | ConstNode | OpRecord, Field(discriminator="kind")
]
"""One entry of the node list."""


class IrDocument(BaseModel):
    """A stored set of named sf-ir expressions.

    Attributes:
        schema_version (str): The IR version ``sf-ir/MAJOR.MINOR``; also the hash salt.
        nodes (tuple[NodeRecord, ...]): The node list, operands before the ops that use them.
        outputs (dict[str, int]): The position of each named output's root.
        hashes (dict[str, str]): The expression hash of each named output.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(pattern=VERSION_PATTERN.pattern)
    nodes: tuple[NodeRecord, ...]
    outputs: dict[str, int]
    hashes: dict[str, str]


def to_document(outputs: Mapping[str, Node], *, version: str = IR_VERSION) -> IrDocument:
    """Write named expressions as one canonical document that `from_document` reads.

    The document is read back before it is returned, so an expression no reader would accept is
    refused here and never stored. This matters for a derivative: it may have a larger exponent,
    depth or number of terms than the limits allow, although its expression keeps them.

    Args:
        outputs (Mapping[str, Node]): The expressions by output name.
        version (str): The IR version to write; it salts the hashes.

    Returns:
        IrDocument: The document, nodes in the order the module docstring gives.

    Raises:
        ExpressionLimitError: The canonical form of an expression breaks a limit of
            `spectrafit.model.ir.limits` that holds for stored forms.
        IrDocumentError: ``version`` is one this SpectraFit does not read.
    """  # noqa: DOC502  # raised by the checks this function calls
    records: list[ParamNode | AxisNode | ConstNode | OpRecord] = []
    positions: dict[str, int] = {}
    roots = {name: canonical(outputs[name]) for name in sorted(outputs)}
    for root in roots.values():
        _visit(root, records, positions)
    document = IrDocument(
        schema_version=version,
        nodes=tuple(records),
        outputs={name: positions[root.key] for name, root in roots.items()},
        hashes={name: expression_hash(root, version=version) for name, root in roots.items()},
    )
    _check_version(version, next_step=f"write the document as {IR_VERSION}")
    from_document(document)
    return document


def _visit(
    root: Node,
    records: list[ParamNode | AxisNode | ConstNode | OpRecord],
    positions: dict[str, int],
) -> None:
    """Append a node after its operands, each node once, from an explicit stack.

    Args:
        root (Node): The canonical node.
        records (list[ParamNode | AxisNode | ConstNode | OpRecord]): The list so far.
        positions (dict[str, int]): The positions so far, by Merkle key.
    """
    stack: list[tuple[Node, bool]] = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if node.key in positions:
            continue
        if not isinstance(node, OpNode):
            records.append(node)
        elif ready:
            records.append(OpRecord(op=node.op, args=tuple(positions[a.key] for a in node.args)))
        else:
            stack.append((node, True))
            stack.extend((arg, False) for arg in reversed(node.args))
            continue
        positions[node.key] = len(records) - 1


def from_document(document: IrDocument) -> dict[str, Node]:
    """Load the named expressions of a document and check them.

    Each output must keep the limits that a canonical form keeps (`check_tree` with
    ``as_written=False`` raises `ExpressionLimitError`: terms, depth, exponent) before
    its canonical form is computed, so a document of shared nodes cannot make that
    computation explode.

    Args:
        document (IrDocument): The stored document.

    Returns:
        dict[str, Node]: The canonical expressions by output name.

    Raises:
        IrDocumentError: The version is not readable, an operand points forward, an op
            breaks a node rule, an output is missing, not canonical or has no hash, or a
            recomputed hash differs from the stored one.
    """
    _check_version(document.schema_version)
    built = _build(document.nodes)
    if set(document.hashes) != set(document.outputs):
        problem = "the outputs and their hashes name different expressions"
        raise IrDocumentError(problem, "store one hash per output")
    loaded: dict[str, Node] = {}
    for name, position in document.outputs.items():
        if not 0 <= position < len(built):
            problem = f"output '{name}' points to node {position}, outside the node list"
            raise IrDocumentError(problem, "store the document again from its expressions")
        root = built[position]
        if check_tree(root, as_written=False).key != root.key:
            problem = f"output '{name}' is not in canonical form"
            raise IrDocumentError(problem, "store the document again from its expressions")
        if expression_hash(root, version=document.schema_version) != document.hashes[name]:
            problem = f"the hash of output '{name}' does not match its nodes"
            raise IrDocumentError(problem, "store the document again from its expressions")
        loaded[name] = root
    return loaded


def _check_version(
    version: str, *, next_step: str = "read the document with a SpectraFit that knows it"
) -> None:
    """Accept the reader's MAJOR with any MINOR up to its own.

    Args:
        version (str): The stored ``sf-ir/MAJOR.MINOR``, already of that form.
        next_step (str): What to do about another version.

    Raises:
        IrDocumentError: Another MAJOR, or a newer MINOR.
    """
    major, minor = (int(part) for part in version.removeprefix("sf-ir/").split("."))
    if major != IR_MAJOR or minor > IR_MINOR:
        problem = f"this reader understands {IR_VERSION}, not {version}"
        raise IrDocumentError(problem, next_step)


def _build(records: tuple[ParamNode | AxisNode | ConstNode | OpRecord, ...]) -> list[Node]:
    """Rebuild the nodes of a node list, operands first.

    Args:
        records (tuple[ParamNode | AxisNode | ConstNode | OpRecord, ...]): The node list.

    Returns:
        list[Node]: One node per record, in list order.

    Raises:
        IrDocumentError: An operand points to itself or a later node, or an op breaks a
            node rule.
    """
    built: list[Node] = []
    for position, record in enumerate(records):
        if not isinstance(record, OpRecord):
            built.append(record)
            continue
        if any(not 0 <= arg < position for arg in record.args):
            problem = f"node {position} names an operand that is not an earlier node"
            raise IrDocumentError(problem, "store operands before the ops that use them")
        try:
            built.append(OpNode(op=record.op, args=tuple(built[arg] for arg in record.args)))
        except ValidationError as error:
            problem = f"node {position} is not a valid op: {describe(error)}"
            raise IrDocumentError(
                problem, "store the document again from its expressions"
            ) from error
    return built
