"""Read and evaluate the formulas a text writes for a line shape, without running the text.

A formula stands in a code span as a reader writes it: ``2 sigma**2`` and ``sigma sqrt 2`` multiply
and call without a sign. `explicit` writes the signs out, `evaluate` parses the result with `ast`
and works out the few kinds of node listed there with the names it is given. Anything else is
refused with a `FormulaError`, so a sentence that is no formula never passes for one.
"""

import ast
import io
import re
import tokenize
from collections import deque
from collections.abc import Callable, Mapping
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.special import erf, erfc, wofz

type Values = NDArray[np.float64] | NDArray[np.complex128] | NDArray[np.bool_]
"""What a formula or a part of it gives, one entry per point."""

FUNCTIONS: Final[Mapping[str, Callable[[Values], Values]]] = {
    "Re": np.real,
    "arctan": np.arctan,
    "cos": np.cos,
    "erf": erf,
    "erfc": erfc,
    "exp": np.exp,
    "ln": np.log,
    "sinh": np.sinh,
    "sqrt": np.sqrt,
    "tanh": np.tanh,
    "w": wofz,
}
"""Every function a formula may call; ``w`` is the Faddeeva function."""
CONSTANTS: Final[Mapping[str, complex]] = {"pi": np.pi, "i": 1j}
"""The names that mean the same in every formula."""
WORDS: Final = frozenset({"if", "else"})
"""The words of a case distinction, which are no names."""

_BINARY: Final[Mapping[type[ast.operator], Callable[[Values, Values], Values]]] = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.divide,
    ast.Pow: np.power,
}
_COMPARED: Final[Mapping[type[ast.cmpop], Callable[[Values, Values], Values]]] = {
    ast.Lt: np.less,
    ast.LtE: np.less_equal,
    ast.Gt: np.greater,
    ast.GtE: np.greater_equal,
}
_SPAN: Final = re.compile(r"(`+)(.+?)\1", re.DOTALL)
_NAME: Final = re.compile(r"(?<![\w.])[A-Za-z]\w*")
_DEFINITION: Final = re.compile(r"([A-Za-z]\w*) = (.+)", re.DOTALL)


class FormulaError(ValueError):
    """A text is no formula, or it uses something no formula here may use."""


def spans(text: str) -> tuple[str, ...]:
    """List the code spans of a text, Markdown or docstring, each on one line.

    Args:
        text (str): The text.

    Returns:
        tuple[str, ...]: What stands between the backticks, in order.
    """
    return tuple(" ".join(found.group(2).split()) for found in _SPAN.finditer(text))


def definitions(text: str) -> dict[str, str]:
    """Collect the names a text defines in a code span of the form ``name = formula``.

    Args:
        text (str): The text.

    Returns:
        dict[str, str]: The first formula of each name.
    """
    found: dict[str, str] = {}
    for span in spans(text):
        match = _DEFINITION.fullmatch(span)
        if match is not None:
            found.setdefault(match.group(1), match.group(2))
    return found


def names_in(formula: str) -> frozenset[str]:
    """List the names of a formula that are neither functions, constants nor words.

    Args:
        formula (str): The formula.

    Returns:
        frozenset[str]: The names.
    """
    known = FUNCTIONS.keys() | CONSTANTS.keys() | WORDS
    return frozenset(found.group() for found in _NAME.finditer(formula)) - known


def _tokens(formula: str) -> list[str]:
    try:
        read = list(tokenize.generate_tokens(io.StringIO(formula).readline))
    except (tokenize.TokenError, SyntaxError) as error:
        raise FormulaError(formula) from error
    kept = {tokenize.NAME, tokenize.NUMBER, tokenize.OP}
    left_out = {tokenize.NEWLINE, tokenize.ENDMARKER}
    if any(token.type not in kept | left_out for token in read):
        raise FormulaError(formula)
    return [token.string for token in read if token.type in kept]


def _starts(sign: str) -> bool:
    return sign == "(" or (sign[0].isalnum() and sign not in WORDS)


def _factor(tokens: deque[str]) -> str:
    """Take one name, number, bracket or call from the front of the tokens.

    Args:
        tokens (deque[str]): The tokens left; those of the factor are removed.

    Returns:
        str: The factor in the grammar of Python.

    Raises:
        FormulaError: If a bracket is not closed or a function has no argument.
    """
    first = tokens.popleft()
    if first == "(":
        inner = _sequence(tokens)
        if not tokens or tokens.popleft() != ")":
            raise FormulaError(inner)
        return f"({inner})"
    if first not in FUNCTIONS:
        return first
    if not tokens or not _starts(tokens[0]):
        raise FormulaError(first)
    argument = _factor(tokens)
    return f"{first}{argument}" if argument.startswith("(") else f"{first}({argument})"


def _sequence(tokens: deque[str]) -> str:
    """Take tokens up to the next closing bracket and write a sign between two factors.

    Args:
        tokens (deque[str]): The tokens left; those that were taken are removed.

    Returns:
        str: The part of the formula in the grammar of Python.
    """
    written: list[str] = []
    after_factor = False
    while tokens and tokens[0] != ")":
        if _starts(tokens[0]):
            written += ["*", _factor(tokens)] if after_factor else [_factor(tokens)]
            after_factor = True
        else:
            written.append(tokens.popleft())
            after_factor = False
    return " ".join(written)


def explicit(formula: str) -> str:
    """Write out the products and calls a reader sees without a sign.

    A name, a number or a bracket directly after another one multiplies it. A function without a
    bracket takes the one factor that follows it.

    Args:
        formula (str): The formula as written.

    Returns:
        str: The same formula in the grammar of Python.

    Raises:
        FormulaError: If the text cannot be split into names, numbers and signs, or a bracket has
            no partner.

    Examples:
        >>> explicit("amplitude * Re w(z) / (2 sigma sqrt 2)")
        'amplitude * Re(w(z)) / (2 * sigma * sqrt(2))'
    """
    tokens = deque(_tokens(formula))
    written = _sequence(tokens)
    if tokens:
        raise FormulaError(formula)
    return written


def _calculated(node: ast.expr, look_up: Callable[[str], Values]) -> Values:
    """Work out a sign or a call.

    Args:
        node (ast.expr): The part of the formula.
        look_up (Callable[[str], Values]): Gives the value of a name.

    Returns:
        Values: One value per point.

    Raises:
        FormulaError: If the node is of any kind not listed here.
    """
    match node:
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return np.negative(_value(operand, look_up))
        case ast.BinOp(left=left, op=sign, right=right) if type(sign) in _BINARY:
            return _BINARY[type(sign)](_value(left, look_up), _value(right, look_up))
        case ast.Compare(left=left, ops=[sign], comparators=[right]) if type(sign) in _COMPARED:
            return _COMPARED[type(sign)](_value(left, look_up), _value(right, look_up))
        case ast.Call(func=ast.Name(id=called), args=[given], keywords=[]) if called in FUNCTIONS:
            return FUNCTIONS[called](_value(given, look_up))
        case _:
            raise FormulaError(ast.unparse(node))


def _value(node: ast.expr, look_up: Callable[[str], Values]) -> Values:
    """Work out one part of a formula: a number, a name, a case distinction, a sign or a call.

    Args:
        node (ast.expr): The part of the formula.
        look_up (Callable[[str], Values]): Gives the value of a name.

    Returns:
        Values: One value per point.
    """
    match node:
        case ast.Constant(value=int() | float() as number) if not isinstance(number, bool):
            return np.asarray(float(number))
        case ast.Name(id=identifier):
            return look_up(identifier)
        case ast.IfExp(test=test, body=body, orelse=other):
            return np.where(_value(test, look_up), _value(body, look_up), _value(other, look_up))
        case _:
            return _calculated(node, look_up)


def evaluate(formula: str, names: Mapping[str, Values], defined: Mapping[str, str]) -> Values:
    """Work out a formula.

    Args:
        formula (str): The formula as written.
        names (Mapping[str, Values]): The value of every parameter and of ``x``.
        defined (Mapping[str, str]): Formulas of further names, each worked out where it is used.

    Returns:
        Values: One value per point.

    Raises:
        FormulaError: If the text is no formula, names something unknown or defines a name by
            itself.
    """
    try:
        tree = ast.parse(explicit(formula), mode="eval")
    except SyntaxError as error:
        raise FormulaError(formula) from error

    def look_up(identifier: str) -> Values:
        if identifier in names:
            return names[identifier]
        if identifier in CONSTANTS:
            return np.asarray(CONSTANTS[identifier])
        if identifier not in defined:
            problem = f"{identifier} in {formula}"
            raise FormulaError(problem)
        rest = {key: text for key, text in defined.items() if key != identifier}
        return evaluate(defined[identifier], names, rest)

    return _value(tree.body, look_up)
