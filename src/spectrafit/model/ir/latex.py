r"""LaTeX output of sf-ir trees for reports, methods text and SI.

`render_latex` writes the math-mode LaTeX of a tree; there is no LaTeX input: no door
reads LaTeX, and this module imports no LaTeX parser. The text is plain ASCII and uses only
commands that KaTeX renders in strict mode.

- A parameter ``peak1.center`` is ``\mathrm{center}_{\mathrm{peak1}}``: the parameter with its
  component as subscript. An axis of one letter is itself, a longer axis name upright. An
  underscore of a name is escaped, ``\_``.
- A constant is written from its ``repr``, so it reads back to the same float; the exponent
  form ``1e-05`` is ``1 \times 10^{-5}``.
- ``add``, ``subtract`` and ``negative`` are ``+`` and ``-``; ``multiply`` is ``\cdot``,
  ``divide`` a ``\frac``, ``pow`` a superscript whose base is in parentheses unless it is a
  name or a plain constant.
- ``log`` is the natural logarithm, ``\ln``; ``sign`` is ``\operatorname{sgn}``, ``erf``
  ``\operatorname{erf}``, ``abs`` the bars ``\left| \right|``.
- ``where`` is a ``cases`` environment, with ``\geq`` and ``>`` for its comparison.
- A kernel leaf is its kind as an operator applied to the axis and its parameters,
  ``\operatorname{gaussian}\left(x;\, ...\right)``; ``kernel_partial`` is the partial
  derivative of the leaf by the parameter its index names.

Operands of ``add`` and ``multiply`` are written in the display order of the string door: axes
first, then parameters, then constants. The text is written from an explicit stack, so
a tree of any depth renders.
"""

from collections.abc import Callable
from typing import Final, assert_never, cast

from spectrafit.model.ir.nodes import AxisNode, ConstNode, Node, OpNode, ParamNode
from spectrafit.model.ir.ops import KERNEL_PARTIAL
from spectrafit.model.ir.text import display_ranks

#: Binding levels, loosest first: a comparison, a sum, a product, a sign, a power, a
#: self-delimiting construct (a fraction, a call, bars, ``cases``) and a name or plain number.
_COMPARE, _ADD, _MUL, _UNARY, _POW, _ATOM, _LEAF = 0, 1, 2, 3, 4, 5, 6

#: Ops written as a function of one operand: the text before and after the operand.
_FUNCTIONS: Final = {
    "exp": (r"\exp\left(", r"\right)"),
    "log": (r"\ln\left(", r"\right)"),
    "sin": (r"\sin\left(", r"\right)"),
    "cos": (r"\cos\left(", r"\right)"),
    "sqrt": (r"\sqrt{", "}"),
    "abs": (r"\left|", r"\right|"),
    "sign": (r"\operatorname{sgn}\left(", r"\right)"),
    "erf": (r"\operatorname{erf}\left(", r"\right)"),
}

#: Binary ops written infix, the comparisons of ``where`` among them: the symbol and the levels
#: below which the left and the right operand are parenthesised.
_INFIX: Final = {
    "subtract": ("-", _ADD, _MUL),
    "greater": (">", _ADD, _ADD),
    "greater_equal": (r"\geq", _ADD, _ADD),
}

#: The levels of the ops whose level is not that of a self-delimiting construct.
_LEVELS: Final = {
    "add": _ADD,
    "subtract": _ADD,
    "multiply": _MUL,
    "negative": _UNARY,
    "pow": _POW,
    "greater": _COMPARE,
    "greater_equal": _COMPARE,
}

type _Piece = str | tuple[Node, int]
"""Text to write as it is, or a node to write, parenthesised if it binds below a level."""


def render_latex(node: Node) -> str:
    r"""Render a tree as math-mode LaTeX, in display order.

    Args:
        node (Node): The tree; canonical or as written.

    Returns:
        str: The LaTeX text, plain ASCII, without math delimiters.

    Examples:
        >>> from spectrafit.model.ir.text import parse
        >>> render_latex(parse("a.k / x + 1e-05"))
        '\\frac{\\mathrm{k}_{\\mathrm{a}}}{x} + 1 \\times 10^{-5}'
        >>> render_latex(parse("-x**2"))
        '-x^{2.0}'
    """
    ranks = display_ranks(node)
    written: list[str] = []
    stack: list[_Piece] = [(node, _COMPARE)]
    while stack:
        piece = stack.pop()
        if isinstance(piece, str):
            written.append(piece)
            continue
        child, below = piece
        pieces = _pieces(child, ranks)
        if _level(child) < below:
            pieces = [r"\left(", *pieces, r"\right)"]
        stack.extend(reversed(pieces))
    return "".join(written)


def _level(node: Node) -> int:
    """Return how tightly the LaTeX of a node binds.

    Args:
        node (Node): The node.

    Returns:
        int: One of the binding levels.
    """
    match node:
        case ConstNode():
            if node.value < 0:
                return _UNARY
            return _MUL if "e" in repr(node.value) else _LEAF
        case AxisNode() | ParamNode():
            return _LEAF
        case OpNode():
            return _LEVELS.get(node.op, _ATOM)
        case _:
            assert_never(node)


def _pieces(node: Node, ranks: dict[str, int]) -> list[_Piece]:
    """Split the LaTeX of one node into fixed text and its operands.

    Args:
        node (Node): The node.
        ranks (dict[str, int]): Display ranks by Merkle key, from `display_ranks`.

    Returns:
        list[_Piece]: The pieces in writing order.
    """
    match node:
        case ConstNode():
            return [_number(node.value)]
        case AxisNode():
            return [_axis(node.name)]
        case ParamNode():
            return [_parameter(node.name)]
        case OpNode():
            return _op_pieces(node, ranks)
        case _:
            assert_never(node)


def _op_pieces(node: OpNode, ranks: dict[str, int]) -> list[_Piece]:
    """Split the LaTeX of an op node into fixed text and its operands.

    Args:
        node (OpNode): The node.
        ranks (dict[str, int]): Display ranks by Merkle key.

    Returns:
        list[_Piece]: The pieces in writing order; an op of no other table is a kernel leaf,
        since construction admits only the op table and the kernel table.
    """
    op, args = node.op, node.args
    if op in _FUNCTIONS:
        before, after = _FUNCTIONS[op]
        return [before, (args[0], _COMPARE), after]
    if op in _INFIX:
        symbol, left_below, right_below = _INFIX[op]
        return [(args[0], left_below), f" {symbol} ", (args[1], right_below)]
    build = _BUILDERS.get(op, _kernel_pieces)
    return build(node, ranks)


def _add_pieces(node: OpNode, ranks: dict[str, int]) -> list[_Piece]:
    """Split an ``add`` in display order; a negated term is written with ``-``.

    Args:
        node (OpNode): The ``add`` node.
        ranks (dict[str, int]): Display ranks by Merkle key.

    Returns:
        list[_Piece]: The pieces in writing order.
    """
    first, *rest = sorted(node.args, key=lambda arg: ranks[arg.key])
    pieces: list[_Piece] = [(first, _ADD)]
    for term in rest:
        if isinstance(term, OpNode) and term.op == "negative":
            pieces.extend([" - ", (term.args[0], _MUL)])
        elif isinstance(term, ConstNode) and term.value < 0:
            pieces.extend([" - ", _number(-term.value)])
        else:
            pieces.extend([" + ", (term, _MUL)])
    return pieces


def _multiply_pieces(node: OpNode, ranks: dict[str, int]) -> list[_Piece]:
    """Split a ``multiply`` in display order; a signed later factor is parenthesised.

    Args:
        node (OpNode): The ``multiply`` node.
        ranks (dict[str, int]): Display ranks by Merkle key.

    Returns:
        list[_Piece]: The pieces in writing order.
    """
    first, *rest = sorted(node.args, key=lambda arg: ranks[arg.key])
    pieces: list[_Piece] = [(first, _MUL)]
    for factor in rest:
        pieces.extend([r" \cdot ", (factor, _POW)])
    return pieces


def _negative_pieces(node: OpNode, _ranks: dict[str, int]) -> list[_Piece]:
    """Split a ``negative``: a minus sign before an operand that binds at least as a power.

    Args:
        node (OpNode): The ``negative`` node.
        _ranks (dict[str, int]): Unused.

    Returns:
        list[_Piece]: The pieces in writing order.
    """
    return ["-", (node.args[0], _POW)]


def _divide_pieces(node: OpNode, _ranks: dict[str, int]) -> list[_Piece]:
    """Split a ``divide`` as a fraction.

    Args:
        node (OpNode): The ``divide`` node.
        _ranks (dict[str, int]): Unused.

    Returns:
        list[_Piece]: The pieces in writing order.
    """
    numerator, denominator = node.args
    return [r"\frac{", (numerator, _COMPARE), "}{", (denominator, _COMPARE), "}"]


def _pow_pieces(node: OpNode, _ranks: dict[str, int]) -> list[_Piece]:
    """Split a ``pow`` as a superscript; a base other than a name or plain number is in parentheses.

    Args:
        node (OpNode): The ``pow`` node.
        _ranks (dict[str, int]): Unused.

    Returns:
        list[_Piece]: The pieces in writing order.
    """
    base, exponent = node.args
    return [(base, _LEAF), "^{", (exponent, _COMPARE), "}"]


def _where_pieces(node: OpNode, _ranks: dict[str, int]) -> list[_Piece]:
    """Split a ``where`` as ``cases``: the branch where the condition holds, else the other.

    Args:
        node (OpNode): The ``where`` node.
        _ranks (dict[str, int]): Unused.

    Returns:
        list[_Piece]: The pieces in writing order.
    """
    condition, branch, other = node.args
    return [
        r"\begin{cases} ",
        (branch, _COMPARE),
        r" & \text{if } ",
        (condition, _COMPARE),
        r" \\ ",
        (other, _COMPARE),
        r" & \text{otherwise} \end{cases}",
    ]


def _kernel_pieces(leaf: OpNode, _ranks: dict[str, int]) -> list[_Piece]:
    """Split a kernel leaf: its kind as operator of the axis and its parameters.

    Args:
        leaf (OpNode): A kernel leaf.
        _ranks (dict[str, int]): Unused: the parameters keep the kernel's order.

    Returns:
        list[_Piece]: The pieces in writing order.
    """
    axis, *parameters = leaf.args
    pieces: list[_Piece] = [rf"\operatorname{{{_escape(leaf.op)}}}\left(", (axis, _COMPARE)]
    for index, parameter in enumerate(parameters):
        pieces.extend([r",\, " if index else r";\, ", (parameter, _COMPARE)])
    return [*pieces, r"\right)"]


def _partial_pieces(node: OpNode, _ranks: dict[str, int]) -> list[_Piece]:
    """Split ``kernel_partial``: the partial derivative of the leaf by the indexed parameter.

    Args:
        node (OpNode): A ``kernel_partial`` node; its construction checks that the operands are
            a kernel leaf and an integral parameter index of it, so the casts below hold.
        _ranks (dict[str, int]): Unused.

    Returns:
        list[_Piece]: The pieces in writing order.
    """
    leaf, index = cast("tuple[OpNode, ConstNode]", node.args)
    parameter = leaf.args[1 + int(index.value)]
    return [r"\frac{\partial ", (leaf, _COMPARE), r"}{\partial ", (parameter, _COMPARE), "}"]


#: The ops with a builder of their own, besides the functions, the infix ops and the kernels.
_BUILDERS: Final[dict[str, Callable[[OpNode, dict[str, int]], list[_Piece]]]] = {
    "add": _add_pieces,
    "multiply": _multiply_pieces,
    "negative": _negative_pieces,
    "divide": _divide_pieces,
    "pow": _pow_pieces,
    "where": _where_pieces,
    KERNEL_PARTIAL.name: _partial_pieces,
}


def _number(value: float) -> str:
    """Write a finite constant from its ``repr``; the exponent form as a power of ten.

    Args:
        value (float): The constant.

    Returns:
        str: The LaTeX number.
    """
    text = repr(value)
    if "e" not in text:
        return text
    mantissa, exponent = text.split("e")
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


def _escape(name: str) -> str:
    r"""Escape the underscores of an identifier for LaTeX.

    Args:
        name (str): An identifier.

    Returns:
        str: The name with each ``_`` written ``\_``.
    """
    return name.replace("_", r"\_")


def _axis(name: str) -> str:
    """Write an axis: one letter as it is, a longer name upright.

    Args:
        name (str): The axis name.

    Returns:
        str: The LaTeX name.
    """
    return name if len(name) == 1 and name.isalpha() else rf"\mathrm{{{_escape(name)}}}"


def _parameter(name: str) -> str:
    """Write a parameter ``<component id>.<parameter>`` as the parameter with its component below.

    Args:
        name (str): The qualified name.

    Returns:
        str: The LaTeX name.
    """
    component, parameter = name.split(".")
    return rf"\mathrm{{{_escape(parameter)}}}_{{\mathrm{{{_escape(component)}}}}}"
