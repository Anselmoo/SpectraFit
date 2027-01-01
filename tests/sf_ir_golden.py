"""The sf-ir golden vectors: one entry per node kind, algebra op, `kernel_partial` and kernel op.

At least 31 entries (4 node kinds, 18 algebra ops with
`kernel_partial`, one per kernel op of `KERNELS`), plus a few canonical rules. An entry is the
formula (none for kernel ops, which have no string spelling), the display text, the canonical
JSON document of the one output ``f`` and its hash. `tests/golden/sf_ir/hashes.json` holds the
vectors; `write_golden` writes them, `golden_entries` computes them for the comparison.
"""

import json
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, JsonValue

from spectrafit.model.ir.canonical import canonical
from spectrafit.model.ir.document import to_document
from spectrafit.model.ir.hashing import IR_VERSION, expression_hash
from spectrafit.model.ir.kernels import KERNELS, KernelSpec
from spectrafit.model.ir.nodes import AxisNode, Node, OpNode, ParamNode, apply, const
from spectrafit.model.ir.text import parse, render

GOLDEN: Final = Path(__file__).resolve().parent / "golden" / "sf_ir" / "hashes.json"

#: Entry name and formula of every entry the string door can write.
FORMULAS: Final = (
    ("kind:param", "g1.mu"),
    ("kind:axis", "x"),
    ("kind:const", "2.5"),
    ("kind:op", "x * g1.mu"),
    ("op:add", "x + g1.mu"),
    ("op:multiply", "g1.w * x"),
    ("op:subtract", "x - g1.mu"),
    ("op:negative", "-(x * g1.w)"),
    ("op:divide", "x / g1.w"),
    ("op:pow", "x ** g1.n"),
    ("op:exp", "exp(-x)"),
    ("op:log", "log(x)"),
    ("op:sin", "sin(g1.w * x)"),
    ("op:cos", "cos(g1.w * x)"),
    ("op:sqrt", "sqrt(x)"),
    ("op:abs", "abs(x - g1.mu)"),
    ("op:sign", "sign(x - g1.mu)"),
    ("op:greater", "where(x > g1.mu, x, 0)"),
    ("op:greater_equal", "where(x >= g1.mu, 1, 0)"),
    ("op:where", "where(x < g1.mu, x, g1.mu)"),
    ("op:erf", "erf(x / g1.w)"),
    ("rule:constant-fold", "1 + x + 2"),
    ("rule:square", "square(x)"),
    ("rule:pow-fold", "2 ** -2 * x"),
    ("rule:pow-inexact", "2 ** 0.5 * x"),
    ("rule:exact-fold-only", "x + 0.3 + 0.2 + 0.1"),
    ("rule:no-underflow-fold", "x * 1e-200 * 1e-200 * 1e200 * 1e200"),
    ("rule:signs", "-(-x) * -g1.w"),
    ("rule:pi", "pi * x"),
    ("rule:gaussian-formula", "exp(-(x - g1.mu) ** 2 / (2 * g1.w ** 2))"),
)

#: The kernel whose leaf the `kernel_partial` entry differentiates, and the parameter index.
PARTIAL_OF: Final = (KERNELS[0], 1)


class GoldenEntry(BaseModel):
    """One golden vector.

    Attributes:
        name (str): ``kind:<kind>``, ``op:<op>``, ``kernel:<kind>`` or ``rule:<rule>``.
        formula (str | None): The string-door text, or None for a node built in code.
        display (str): The display text of the canonical node.
        document (JsonValue): The canonical JSON document of the one output ``f``.
        hash (str): The expression hash under ``sf-ir/0.1``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    formula: str | None
    display: str
    document: JsonValue
    hash: str


def kernel_leaf(kernel: KernelSpec, component: str = "k1") -> OpNode:
    """Build the kernel leaf of one component.

    Args:
        kernel (KernelSpec): The kernel.
        component (str): The component id.

    Returns:
        OpNode: The leaf over ``x`` and the component's parameters in kernel order.
    """
    parameters = (ParamNode(name=f"{component}.{name}") for name in kernel.parameters)
    return apply(kernel.kind, AxisNode(name="x"), *parameters)


def built_nodes() -> tuple[tuple[str, Node], ...]:
    """Return the entries built in code: every kernel op and `kernel_partial`.

    Returns:
        tuple[tuple[str, Node], ...]: Entry name and node.
    """
    kernel, index = PARTIAL_OF
    partial = apply("kernel_partial", kernel_leaf(kernel), const(index))
    kernels = tuple((f"kernel:{spec.kind}", kernel_leaf(spec)) for spec in KERNELS)
    return (*kernels, ("op:kernel_partial", partial))


def _entry(name: str, formula: str | None, node: Node) -> GoldenEntry:
    """Compute one golden vector.

    Args:
        name (str): The entry name.
        formula (str | None): The formula the node was parsed from, if any.
        node (Node): The node.

    Returns:
        GoldenEntry: The vector.
    """
    root = canonical(node)
    document = to_document({"f": root}).model_dump(mode="json")
    return GoldenEntry(
        name=name,
        formula=formula,
        display=render(root),
        document=document,
        hash=expression_hash(root),
    )


def golden_entries() -> tuple[GoldenEntry, ...]:
    """Compute every golden vector with the code under test.

    Returns:
        tuple[GoldenEntry, ...]: The vectors, formulas first.
    """
    parsed = tuple(_entry(name, formula, parse(formula)) for name, formula in FORMULAS)
    return (*parsed, *(_entry(name, None, node) for name, node in built_nodes()))


def golden_text(entries: tuple[GoldenEntry, ...]) -> str:
    """Write the golden file text: sorted keys, one-space indent, a final newline.

    Args:
        entries (tuple[GoldenEntry, ...]): The vectors.

    Returns:
        str: The file text.
    """
    body = {"schema_version": IR_VERSION, "entries": [e.model_dump(mode="json") for e in entries]}
    return json.dumps(body, indent=1, sort_keys=True) + "\n"


def write_golden() -> None:
    """Write `GOLDEN` from the code under test; run by hand only after a reviewed change."""
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(golden_text(golden_entries()), encoding="utf-8")
