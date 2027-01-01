"""The string door of sf-ir: parse text into IR nodes and render nodes as text.

`parse` reads the grammar of the expression language and returns the tree as written; `canonical`
makes it canonical. The text must pass the ASCII check first, and the parser refuses, with a caret
at the token:

- an unknown bare name: a parameter is ``<component id>.<parameter>``, an axis must
  be declared, the only named constant is ``pi`` (there is no ``e``);
- a reserved name part, a name with more than one dot, ``inf``;
- a comparison anywhere but as the condition of ``where``, and chained comparisons;
- ``^``, which is not exponentiation: power is spelled ``**`` only;

It also refuses, with `ExpressionLimitError`, user text over the character limit before it
reads a token, and a tree over the node, terms, depth or exponent limit before it returns it
(`spectrafit.model.ir.limits`). Text that `render` wrote is read back with
``rendered=True``, without the character limit. The parser keeps its open constructs on its
own stack, so its work is linear in the text, whatever the nesting.

The input spellings that are no op of their own become ops here: ``square(a)`` is
``pow(a, 2)`` and ``a < b`` is ``greater(b, a)``.

A component is spelled by its bare id, ``peak1``, and resolves through the model context, the
``components`` mapping of component id to kernel kind, to its kernel leaf; without
a context a bare id stays an unknown name. ``peak1.center`` stays a scalar parameter
leaf; for a component of the context its parameter must be one of its kernel's. `render` shows
a kernel leaf as a call, ``gaussian(x, peak1.amplitude, ...)``, for display only: the parser
does not read that call back.

`render` is the display form and the round-trip form at once: ``parse(render(n))`` has the
hash of ``n``. Operands of ``add`` and ``multiply`` are shown axes first,
then parameters, then constants, whatever their hash order. It writes from an explicit stack, so a
tree of any depth renders.
"""

import difflib
import math
import re
from typing import ClassVar, Final, Literal, NoReturn, assert_never

from pydantic import BaseModel, ConfigDict

from spectrafit.errors import SpectraFitError, terminal_line
from spectrafit.model.ascii_names import require_ascii
from spectrafit.model.ir.components import ComponentKinds, component_problem, kernel_leaf
from spectrafit.model.ir.kernels import kernel_spec
from spectrafit.model.ir.limits import check_length, check_tree
from spectrafit.model.ir.nodes import (
    AxisNode,
    ConstNode,
    Node,
    NodeKind,
    OpNode,
    ParamNode,
    apply,
    const,
    is_comparison,
    name_problem,
)
from spectrafit.model.ir.ops import ALGEBRA_OPS, OpGroup


class ExpressionSyntaxError(SpectraFitError, ValueError):
    """An expression string does not follow the grammar of the string door.

    The problem names the rule, the 1-based column and repeats the text with a caret under
    the offending token.
    """

    own_lines: ClassVar[bool] = True


type TokenKind = Literal["number", "name", "op", "end"]
"""The token classes of the string door."""

type Token = tuple[TokenKind, str, int]
"""A token: its class, its text and its 0-based offset in the source."""

#: The one-operand functions of the string door: the elementwise ops.
FUNCTIONS: Final = tuple(spec.name for spec in ALGEBRA_OPS if spec.group is OpGroup.ELEMENTWISE)

_SQUARE: Final = "square"
_WHERE: Final = "where"
_CALLABLE: Final = (*FUNCTIONS, _SQUARE, _WHERE)
_CONSTANTS: Final = {"pi": math.pi}
_INFINITY: Final = "inf"
_COMPARE: Final = {">": ("greater", False), ">=": ("greater_equal", False)} | {
    "<": ("greater", True),
    "<=": ("greater_equal", True),
}
_SYMBOL: Final = {"greater": ">", "greater_equal": ">="}
_SUM: Final = {"+": "add", "-": "subtract"}
_PRODUCT: Final = {"*": "multiply", "/": "divide"}
_TOKEN: Final = re.compile(
    r"(?P<space>\s+)"
    r"|(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<name>[A-Za-z_]\w*(?:\.\w*)*)"
    r"|(?P<op>\*\*|>=|<=|==|!=|[-+*/(),<>^])",
    re.ASCII,
)
_KINDS: Final[dict[str, TokenKind]] = {"number": "number", "name": "name", "op": "op"}
_NEXT_STEP: Final = "correct the expression at the marked column"


def _fail(source: str, offset: int, message: str) -> NoReturn:
    """Raise the `ExpressionSyntaxError` for one spot of the source.

    Args:
        source (str): The expression text.
        offset (int): The 0-based offset of the offending token.
        message (str): What is wrong there.
    """
    caret = " " * len(terminal_line(source[:offset])) + "^"
    error = ExpressionSyntaxError(
        f"{terminal_line(message)} at column {offset + 1}\n  {terminal_line(source)}\n  {caret}\n",
        _NEXT_STEP,
    )
    raise error


def _tokens(source: str) -> tuple[Token, ...]:
    """Split the source into tokens, ending with an ``end`` token.

    Args:
        source (str): The ASCII expression text.

    Returns:
        tuple[Token, ...]: The tokens without white space.
    """
    found: list[Token] = []
    offset = 0
    while offset < len(source):
        match = _TOKEN.match(source, offset)
        if match is None:
            _fail(source, offset, f"unexpected character '{source[offset]}'")
        kind = _KINDS.get(match.lastgroup or "")
        if kind is not None:
            found.append((kind, match.group(), offset))
        offset = match.end()
    found.append(("end", "", len(source)))
    return tuple(found)


def require_tokens(source: str) -> str:
    r"""Return the source unchanged if the string door can read every character of it.

    This is the lexical stage of `parse` alone, with none of its name or grammar rules. It
    refuses what no expression holds, such as the ``\``, ``{`` and ``}`` of LaTeX: LaTeX input
    is not native, so ``\frac{a}{b}`` is refused at its first character with
    the same `ExpressionSyntaxError` as in `parse`, naming the 1-based column. The text is ASCII
    there, so the ASCII check cannot refuse it.

    Args:
        source (str): The expression text.

    Returns:
        str: The same text.

    Examples:
        >>> require_tokens("a*x + 1")
        'a*x + 1'
    """
    _tokens(source)
    return source


class _Text(BaseModel):
    """The tokenised source a parse walks over.

    Attributes:
        source (str): The expression text, for error messages.
        tokens (tuple[Token, ...]): The tokens, ending with an ``end`` token.
        axes (frozenset[str]): The declared axis names.
        components (tuple[tuple[str, str], ...]): The context: each component id with its
            kernel kind.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str
    tokens: tuple[Token, ...]
    axes: frozenset[str]
    components: tuple[tuple[str, str], ...]

    def kind(self, component_id: str) -> str | None:
        """Return the kernel kind of a component of the context.

        Args:
            component_id (str): A component id.

        Returns:
            str | None: Its kernel kind, or None if the context has no such component.
        """
        return next((kind for name, kind in self.components if name == component_id), None)

    def text(self, index: int) -> str:
        """Return the text of a token.

        Args:
            index (int): The token index.

        Returns:
            str: Its text; empty for the end token.
        """
        return self.tokens[index][1]

    def fail(self, index: int, message: str) -> NoReturn:
        """Raise the `ExpressionSyntaxError` at a token.

        Args:
            index (int): The token index.
            message (str): What is wrong there.
        """
        _fail(self.source, self.tokens[index][2], message)

    def unexpected(self, index: int) -> NoReturn:
        """Raise the error for a token that cannot stand where it stands.

        ``^``, ``==``, ``!=`` and a comparison outside ``where`` get a hint of their own.

        Args:
            index (int): The token index.
        """
        kind, text, _ = self.tokens[index]
        hints = {
            "^": "'^' is not exponentiation; use '**'",
            "==": "'==' is not supported; compare inside where(...)",
            "!=": "'!=' is not supported; compare inside where(...)",
        } | dict.fromkeys(_COMPARE, "a comparison is valid only as the condition of where(...)")
        default = "unexpected end of expression" if kind == "end" else f"unexpected '{text}'"
        self.fail(index, hints.get(text, default))

    def expect(self, index: int, text: str) -> int:
        """Require a token and step over it.

        Args:
            index (int): The token index.
            text (str): The required token text.

        Returns:
            int: The index after it.
        """
        if self.text(index) != text:
            self.unexpected(index)
        return index + 1


type _Parsed = tuple[Node, int]
"""A parsed node and the index of the next token."""

type _FrameKind = Literal["sign", "pow", "product", "sum", "paren", "call", "where"]
"""The open constructs of a parse: a sign or ``**`` waiting for its operand, a product or sum
waiting for its right operand, and a group (parentheses, a call, ``where``) waiting to close."""

type _Frame = tuple[_FrameKind, str, tuple[Node, ...]]
"""An open construct: its kind, its operator or function name (for ``where`` the comparison
once read) and the operands read so far."""

type _Step = tuple[Node | None, int]
"""Where a parse goes on: a finished node or ``None`` for the next operand, then the index of
the next token."""

#: The binary frames, tightest first, and their operator tokens with the ops they spell.
_BINARY: Final[dict[_FrameKind, dict[str, str]]] = {"product": _PRODUCT, "sum": _SUM}

#: The number of sums a ``where`` frame holds after its condition's left side, its right side,
#: and all of them: two sides, the branch and the other branch.
_CONDITION_LEFT, _CONDITION_RIGHT, _WHERE_SUMS = 1, 2, 4


def parse(
    source: str,
    *,
    axes: tuple[str, ...] = ("x",),
    components: ComponentKinds | None = None,
    rendered: bool = False,
) -> Node:
    """Parse an expression string into an IR tree, as written (not canonical).

    Text that is not plain ASCII raises `NonAsciiExpressionError`; text that breaks the
    grammar or a name rule raises `ExpressionSyntaxError`; text or a tree over a limit of
    `spectrafit.model.ir.limits` raises `ExpressionLimitError`.

    Args:
        source (str): The expression text.
        axes (tuple[str, ...]): The declared axis names; any other bare name is an error.
        components (ComponentKinds | None): The model context: the kernel kind of each
            component id that the text may use as a curve.
        rendered (bool): True for text that `render` wrote, read back on a re-read path: the
            character limit bounds user text only, and the canonical form of an accepted
            expression may render longer than its source. The tree limits still apply.

    Returns:
        Node: The root of the tree.

    Raises:
        ValueError: An axis name is dotted, not an identifier or reserved, or a component of
            the context has an invalid id, an unknown kind, an axis' name or no axis ``x``.

    Examples:
        >>> render(parse("2 * x"))
        'x * 2.0'
        >>> render(parse("bg * 2", components={"bg": "constant"}))
        'constant(x, bg.c) * 2.0'
    """
    for axis in axes:
        problem = name_problem(axis, qualified=False)
        if problem is not None:
            message = f"axis {problem}"
            raise ValueError(message)
    context = tuple(dict(components or {}).items())
    for component_id, kind in context:
        problem = component_problem(component_id, kind, axes)
        if problem is not None:
            raise ValueError(problem)
    text = _Text(
        source=require_ascii(source) if rendered else require_ascii(check_length(source)),
        tokens=_tokens(source),
        axes=frozenset(axes),
        components=context,
    )
    node, index = _read(text)
    if text.tokens[index][0] != "end":
        text.unexpected(index)
    check_tree(node)
    return node


def _read(text: _Text) -> _Parsed:
    """Read the longest sum at the start of the tokens, from an explicit stack of open constructs.

    The grammar is that of a recursive-descent parser, read left to right with the same
    errors at the same tokens::

        sum     = product {("+" | "-") product}       left-associative
        product = unary {("*" | "/") unary}           left-associative
        unary   = ("-" | "+") unary | power           unary plus is the identity
        power   = primary ["**" unary]                right-associative: -x**2 is -(x**2)
        primary = number | name | call | "(" sum ")"

    Instead of one Python frame per rule and level, every construct still open is a `_Frame`
    on a list, so a parse needs a constant number of Python frames whatever its nesting.

    Args:
        text (_Text): The source.

    Returns:
        _Parsed: The node and the index of the first token after it.
    """
    stack: list[_Frame] = []
    index = 0
    while True:
        operand, index = _operand(text, stack, index)
        node, index = _operator(text, stack, operand, index)
        if node is not None:
            return node, index


def _operand(text: _Text, stack: list[_Frame], index: int) -> _Parsed:
    """Open the signs and groups in front of an operand and read the number or name it starts with.

    Args:
        text (_Text): The source.
        stack (list[_Frame]): The open constructs; each sign and group is pushed.
        index (int): The first token of the operand.

    Returns:
        _Parsed: The number or name and the next index.
    """
    while True:
        opening = _opening(text, index)
        if opening is None:
            return _atom(text, index), index + 1
        kind, name, width = opening
        stack.append((kind, name, ()))
        index += width


def _opening(text: _Text, index: int) -> tuple[_FrameKind, str, int] | None:
    """Tell whether a token opens a sign, parentheses or a call.

    A call to an unknown function is refused here, before its argument is read.

    Args:
        text (_Text): The source.
        index (int): The token index.

    Returns:
        tuple[_FrameKind, str, int] | None: The kind, the sign or function name and the number
        of tokens it takes; ``None`` for any other token.
    """
    kind, lexeme, _ = text.tokens[index]
    if kind == "op" and lexeme in _SUM:
        return "sign", lexeme, 1
    if kind == "op" and lexeme == "(":
        return "paren", lexeme, 1
    if kind != "name" or text.text(index + 1) != "(":
        return None
    if lexeme == _WHERE:
        return "where", "", 2
    if lexeme not in _CALLABLE:
        close = difflib.get_close_matches(lexeme, _CALLABLE, n=1)
        hint = f"; did you mean '{close[0]}'?" if close else f"; known: {', '.join(_CALLABLE)}"
        text.fail(index, f"unknown function '{lexeme}'{hint}")
    return "call", lexeme, 2


def _atom(text: _Text, index: int) -> Node:
    """Read a number or a name.

    Args:
        text (_Text): The source.
        index (int): The token index.

    Returns:
        Node: The constant, axis, kernel leaf or parameter.
    """
    kind, lexeme, _ = text.tokens[index]
    if kind == "number":
        value = float(lexeme)
        if not math.isfinite(value):
            text.fail(index, f"number '{lexeme}' is out of the float64 range")
        return const(value)
    if kind != "name":
        text.unexpected(index)
    return _name(text, index)


def _operator(text: _Text, stack: list[_Frame], node: Node, index: int) -> _Step:
    """Close what a primary ends, up to the next operator that needs an operand.

    After a primary, ``**`` opens an exponent; otherwise the pending signs and powers take
    their operands, then the pending product and sum, then the group the sum ends.

    Args:
        text (_Text): The source.
        stack (list[_Frame]): The open constructs.
        node (Node): The primary just read.
        index (int): The token after it.

    Returns:
        _Step: The whole sum once the stack is empty, else ``None`` and where the next
        operand starts.
    """
    while True:
        if text.text(index) == "**":
            stack.append(("pow", "**", (node,)))
            return None, index + 1
        node = _unwind(stack, node)
        for kind in _BINARY:
            node, opened = _binary(text, stack, node, index, kind)
            if opened:
                return None, index + 1
        if not stack:
            return node, index
        closed, index = _close(text, stack, node, index)
        if closed is None:
            return None, index
        node = closed


def _unwind(stack: list[_Frame], node: Node) -> Node:
    """Apply the pending signs and powers on top of the stack to a unary operand.

    Args:
        stack (list[_Frame]): The open constructs.
        node (Node): The operand.

    Returns:
        Node: The unary node.
    """
    while stack and stack[-1][0] in {"sign", "pow"}:
        kind, op, operands = stack.pop()
        if kind == "pow":
            node = apply("pow", *operands, node)
        elif op == "-":
            node = apply("negative", node)
    return node


def _binary(
    text: _Text,
    stack: list[_Frame],
    node: Node,
    index: int,
    kind: _FrameKind,
) -> tuple[Node, bool]:
    """Take a right operand into a pending product or sum and open the next one.

    Args:
        text (_Text): The source.
        stack (list[_Frame]): The open constructs.
        node (Node): The operand just completed.
        index (int): The index of the token after it.
        kind (_FrameKind): ``product`` or ``sum``, a key of `_BINARY`.

    Returns:
        tuple[Node, bool]: The left operand so far, and whether an operator opened a frame.
    """
    if stack and stack[-1][0] == kind:
        _, op, (left,) = stack.pop()
        node = apply(op, left, node)
    op = _BINARY[kind].get(text.text(index))
    if op is None:
        return node, False
    stack.append((kind, op, (node,)))
    return node, True


def _close(text: _Text, stack: list[_Frame], node: Node, index: int) -> _Step:
    """End a sum inside the group on top of the stack.

    Args:
        text (_Text): The source.
        stack (list[_Frame]): The open constructs; the group is on top.
        node (Node): The sum.
        index (int): The token after it.

    Returns:
        _Step: The primary the closed group is, or ``None`` and where the next argument of a
        ``where`` starts.
    """
    kind, name, operands = stack.pop()
    if kind == "where":
        return _where(text, stack, (name, (*operands, node)), index)
    after = text.expect(index, ")")
    if kind == "paren":
        return node, after
    if name == _SQUARE:
        return apply("pow", node, const(2.0)), after
    return apply(name, node), after


def _where(
    text: _Text, stack: list[_Frame], frame: tuple[str, tuple[Node, ...]], index: int
) -> _Step:
    """Go on in ``where "(" sum compare sum "," sum "," sum ")"`` after one more sum.

    ``a < b`` becomes ``greater(b, a)``; a missing or chained comparison is refused.

    Args:
        text (_Text): The source.
        stack (list[_Frame]): The open constructs, without this ``where``.
        frame (tuple[str, tuple[Node, ...]]): The comparison once read and the sums read so
            far.
        index (int): The token after the last sum.

    Returns:
        _Step: The ``where`` node after the last sum, else ``None`` and where the next sum
        starts.
    """
    compare, operands = frame
    if len(operands) == _CONDITION_LEFT:
        compare = text.text(index)
        if compare not in _COMPARE:
            text.fail(index, "where(...) needs a comparison first, e.g. where(x > c, a, b)")
        stack.append(("where", compare, operands))
        return None, index + 1
    if len(operands) == _CONDITION_RIGHT and text.text(index) in _COMPARE:
        text.fail(index, "comparisons cannot be chained; use separate where(...) calls")
    if len(operands) < _WHERE_SUMS:
        stack.append(("where", compare, operands))
        return None, text.expect(index, ",")
    left, right, branch, other = operands
    op, swapped = _COMPARE[compare]
    condition = apply(op, right, left) if swapped else apply(op, left, right)
    return apply(_WHERE, condition, branch, other), text.expect(index, ")")


def _name(text: _Text, index: int) -> Node:
    """Resolve a name: axis, component of the context, ``pi`` or ``<component id>.<parameter>``.

    Args:
        text (_Text): The source.
        index (int): The name token.

    Returns:
        Node: The axis, kernel leaf, constant or parameter node.
    """
    name = text.text(index)
    if name in text.axes:
        return AxisNode(name=name)
    kind = text.kind(name)
    if kind is not None:
        return kernel_leaf(name, kind)
    if name in _CONSTANTS:
        return const(_CONSTANTS[name])
    if name == _INFINITY:
        text.fail(index, "'inf' is not allowed: constants are finite")
    if name in _CALLABLE:
        text.fail(index, f"function '{name}' needs its arguments in parentheses")
    if "." not in name:
        message = (
            f"unknown name '{name}': write a parameter as <component id>.<parameter> or "
            f"declare the component with its kernel kind; declared axes: "
            f"{', '.join(sorted(text.axes))}; the only named constant is pi"
        )
        text.fail(index, message)
    problem = name_problem(name, qualified=True) or _member_problem(text, name)
    if problem is not None:
        text.fail(index, problem)
    return ParamNode(name=name)


def _member_problem(text: _Text, name: str) -> str | None:
    """Check that a parameter of a component of the context is one of its kernel's.

    Args:
        text (_Text): The source with its context.
        name (str): A valid qualified name.

    Returns:
        str | None: The broken rule, or None; a component outside the context is not checked.
    """
    component_id, parameter = name.split(".")
    kind = text.kind(component_id)
    spec = None if kind is None else kernel_spec(kind)
    if spec is None or parameter in spec.parameters:
        return None
    listed = ", ".join(spec.parameters)
    return f"component '{component_id}' ({kind}) has no parameter '{parameter}'; it has {listed}"


_ADD, _MUL, _UNARY, _POW, _ATOM = 1, 2, 3, 4, 5
_LEVELS: Final = {
    "add": _ADD,
    "subtract": _ADD,
    "multiply": _MUL,
    "divide": _MUL,
    "negative": _UNARY,
    "pow": _POW,
}


type _Piece = str | tuple[Node, int]
"""Text to write as it is, or a node to write, parenthesised if it binds below a level."""


def render(node: Node) -> str:
    """Render a node as string-door text, in display order.

    The text is written from an explicit stack of pieces, so a deep tree never reaches
    Python's recursion limit and the work is linear in the length of the text.

    Args:
        node (Node): The node; canonical if the text must read back as the same tree.

    Returns:
        str: The text; constants are written with ``repr``, so they read back exactly.

    Examples:
        >>> render(parse("-a.k + x"))
        'x - a.k'
    """
    ranks = display_ranks(node)
    written: list[str] = []
    stack: list[_Piece] = [(node, 0)]
    while stack:
        piece = stack.pop()
        if isinstance(piece, str):
            written.append(piece)
            continue
        child, below = piece
        pieces = _pieces(child, ranks)
        stack.extend(reversed(["(", *pieces, ")"] if _level(child) < below else pieces))
    return "".join(written)


def _level(node: Node) -> int:
    """Return how tightly a node's text binds.

    Args:
        node (Node): The node.

    Returns:
        int: One of the binding levels, loosest first; a comparison binds loosest.
    """
    match node:
        case ConstNode():
            return _UNARY if node.value < 0 else _ATOM
        case AxisNode() | ParamNode():
            return _ATOM
        case OpNode():
            return 0 if is_comparison(node) else _LEVELS.get(node.op, _ATOM)
        case _:
            assert_never(node)


def _pieces(node: Node, ranks: dict[str, int]) -> list[_Piece]:
    """Split the text of one node into fixed text and its operands.

    Args:
        node (Node): The node.
        ranks (dict[str, int]): Display ranks by Merkle key, from `display_ranks`.

    Returns:
        list[_Piece]: The pieces in writing order.
    """
    match node:
        case ConstNode():
            return [repr(node.value)]
        case AxisNode() | ParamNode():
            return [node.name]
        case OpNode():
            return _op_pieces(node, ranks)
        case _:
            assert_never(node)


def _op_pieces(node: OpNode, ranks: dict[str, int]) -> list[_Piece]:
    """Split the text of an op node into fixed text and its operands.

    Args:
        node (OpNode): The node.
        ranks (dict[str, int]): Display ranks by Merkle key, from `display_ranks`.

    Returns:
        list[_Piece]: The pieces in writing order.
    """
    if node.op in {"add", "multiply"}:
        ordered = sorted(node.args, key=lambda arg: ranks[arg.key])
        return _sum_pieces(ordered) if node.op == "add" else _product_pieces(ordered)
    if node.op == "negative":
        return ["-", (node.args[0], _UNARY)]
    infix = _INFIX.get(node.op)
    if infix is None:
        arguments: list[_Piece] = [f"{node.op}("]
        for index, arg in enumerate(node.args):
            arguments.extend([", " if index else "", (arg, 0)])
        return [*arguments, ")"]
    symbol, left_below, right_below = infix
    left, right = node.args
    return [(left, left_below), f" {symbol} ", (right, right_below)]


#: Binary ops written infix: symbol, and the levels below which the left and the right
#: operand are parenthesised. ``**`` is right-associative and takes a signed exponent.
_INFIX: Final = {
    "subtract": ("-", _ADD, _ADD + 1),
    "divide": ("/", _MUL, _MUL + 1),
    "pow": ("**", _ATOM, _UNARY),
    "greater": (">", _ADD, _ADD),
    "greater_equal": (">=", _ADD, _ADD),
}


def _sum_pieces(terms: list[Node]) -> list[_Piece]:
    """Split the terms of an ``add``; a negated term is written with ``-``.

    Args:
        terms (list[Node]): The terms in display order.

    Returns:
        list[_Piece]: The pieces in writing order.
    """
    first, *rest = terms
    pieces: list[_Piece] = [(first, _ADD)]
    for term in rest:
        if isinstance(term, OpNode) and term.op == "negative":
            pieces.extend([" - ", (term.args[0], _ADD + 1)])
        elif isinstance(term, ConstNode) and term.value < 0:
            pieces.append(f" - {-term.value!r}")
        else:
            pieces.extend([" + ", (term, _ADD + 1)])
    return pieces


def _product_pieces(factors: list[Node]) -> list[_Piece]:
    """Split the factors of a ``multiply``.

    Args:
        factors (list[Node]): The factors in display order.

    Returns:
        list[_Piece]: The pieces in writing order.
    """
    first, *rest = factors
    pieces: list[_Piece] = [(first, _MUL)]
    for factor in rest:
        pieces.extend([" * ", (factor, _MUL + 1)])
    return pieces


def display_ranks(root: Node) -> dict[str, int]:
    """Return the display rank of every node: 0 reads an axis, 1 only parameters, 2 is constant.

    Operands of equal rank keep their hash order, since the sort in `_pieces` is stable. The
    LaTeX renderer orders by the same ranks.

    Args:
        root (Node): The root.

    Returns:
        dict[str, int]: The ranks by Merkle key.

    Examples:
        >>> tree = parse("2 + a.k + x")
        >>> display_ranks(tree)[tree.key]
        0
    """
    ranks: dict[str, int] = {}
    stack: list[tuple[Node, bool]] = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if node.key in ranks:
            continue
        if not isinstance(node, OpNode):
            ranks[node.key] = {NodeKind.AXIS: 0, NodeKind.PARAM: 1}.get(node.kind, 2)
        elif ready:
            ranks[node.key] = min(ranks[arg.key] for arg in node.args)
        else:
            stack.append((node, True))
            stack.extend((arg, False) for arg in node.args)
    return ranks
