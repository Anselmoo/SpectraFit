"""The expression namespace `spectrafit.expr` of the Python door, imported as ``sx``.

``import spectrafit.expr as sx``: a subset of the Array API plus extras. The top-level word
``sf`` is the facade only.

A model function is written with these functions and Python operators and traced into sf-ir
by `spectrafit.model.ir.trace.trace`. Every public name is a function of the
Python Array API standard 2023.12, with the standard's positional parameters, or an extra
that is listed below.

The names cover the op table of `ops.py` and the input spellings of the string door:

- Array API functions: ``add``, ``subtract``, ``multiply``, ``divide``, ``negative``, ``exp``,
  ``log``, ``sin``, ``cos``, ``sqrt``, ``sign``, ``greater``, ``greater_equal``, ``where``,
  and the spellings ``square`` (``pow(x, 2)``), ``less`` and ``less_equal`` (swapped
  comparisons).
- Extras: ``erf``, an op that is no Array API function, and the constant ``pi``.
- ``abs`` and ``pow`` are Array API functions too. They shadow the builtins inside this module
  only (``# noqa: A001``); Python's own ``abs()``, ``**`` and ``pow()`` reach the same ops through
  the traced value's operators.

There is no ``e`` and no ``inf``, and no ``__array_api_version__``: `sx` is a
subset and claims no version of the standard.

Examples:
    >>> import spectrafit.expr as sx
    >>> from spectrafit.model.ir.text import render
    >>> from spectrafit.model.ir.trace import trace
    >>> render(trace(lambda x, t1: sx.exp(-x / t1.w), parameters=("t1.w",)))
    'exp(-(x / t1.w))'
"""

from math import pi

from spectrafit.model.ir import trace as _trace
from spectrafit.model.ir.trace import (
    add,
    cos,
    divide,
    erf,
    exp,
    greater,
    greater_equal,
    less,
    less_equal,
    log,
    multiply,
    negative,
    sign,
    sin,
    sqrt,
    square,
    subtract,
    where,
)

__all__ = [
    "abs",
    "add",
    "cos",
    "divide",
    "erf",
    "exp",
    "greater",
    "greater_equal",
    "less",
    "less_equal",
    "log",
    "multiply",
    "negative",
    "pi",
    "pow",
    "sign",
    "sin",
    "sqrt",
    "square",
    "subtract",
    "where",
]


def abs(x: _trace.Operand, /) -> _trace.Traced:  # noqa: A001  # the Array API name; shadows the builtin here only
    """Record the absolute value, the Array API function ``abs``.

    Args:
        x (_trace.Operand): The operand.

    Returns:
        _trace.Traced: The ``abs`` op of the operand.
    """
    return _trace.absolute(x)


def pow(x1: _trace.Operand, x2: _trace.Operand, /) -> _trace.Traced:  # noqa: A001  # the Array API name; shadows the builtin here only
    """Record a power, the Array API function ``pow``.

    Args:
        x1 (_trace.Operand): The base.
        x2 (_trace.Operand): The exponent.

    Returns:
        _trace.Traced: The ``pow`` op of the operands.
    """
    return _trace.power(x1, x2)
