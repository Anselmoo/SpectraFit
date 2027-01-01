"""The Python door of sf-ir: trace a function written with the `sx` namespace.

A model function is called once with stand-ins: a `Traced` value for each declared axis and a
`Component` for each component id of the declared parameters, whose attribute
``<component>.<parameter>`` is the `Traced` parameter leaf. Every operation on a `Traced` value
records an IR node through the functions of this module, which `sx` re-exports. `trace`
canonicalises the whole recorded tree once at the end, never step by step, so it reaches the
same canonical form, and hash, as ``canonical(parse(text))`` of the string door.

Each dunder of `Traced` delegates to one module-level function and holds no logic. The rules:

- ``+ - * / **``, unary ``-``, ``abs()`` and ``pow()`` build their ops; unary ``+`` is the
  identity. Python's own ``abs`` and ``**`` are the spellings of the ops ``abs`` and ``pow``,
  so `sx` keeps no function that shadows a builtin.
- ``<``, ``<=``, ``>`` and ``>=`` build comparisons, valid only as the condition of `where`.
- ``==``, ``!=``, ``bool()``, ``float()``, ``int()``, ``complex()``, ``len()``, iteration,
  indexing and numpy array conversion raise `TracingError` with a hint, which names the
  user's file (base name only) and line and quotes the line.
- A numpy scalar inside an operator (``np.float64(2) * x``) reaches the same op; an explicit
  numpy call such as ``np.exp(x)`` is refused with the `sx` replacement.
- Constant-only subterms are evaluated by Python before the tracer sees them. A constant that
  Python made infinite, NaN, complex or a bool is refused: constants are finite floats.
- An argument of the traced function that is neither a declared axis nor a declared
  component is an error.

A component declared with its kernel kind (the ``components`` context, as in the string door)
is a `Traced` value whose node is its kernel leaf, so ``peak1 + peak2``
adds two curves, and whose attribute ``peak1.center`` is still the scalar parameter leaf.
A component known only from ``parameters`` is a `Component`; it carries
parameters only, and using it as a value is refused.
"""

import inspect
import linecache
import math
import numbers
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final, NoReturn, override

import numpy as np
from pydantic import BaseModel, ConfigDict

from spectrafit.errors import SpectraFitError
from spectrafit.model.ir.components import ComponentKinds, component_problem, kernel_leaf
from spectrafit.model.ir.limits import check_tree
from spectrafit.model.ir.nodes import (
    AxisNode,
    Node,
    ParamNode,
    apply,
    const,
    is_comparison,
)
from spectrafit.model.ir.text import render


class TracingError(SpectraFitError, TypeError):
    """An operation inside a traced function cannot be recorded as an IR node.

    The problem names what was refused and where: the base name of the user's file, the line
    and the quoted source line. The next step is the `sx` spelling to use instead.
    """


class Traced(BaseModel):
    """A traced value: the IR node recorded so far, standing in for an axis or parameter array.

    The stand-in of a component with a kernel kind is a `Traced` value too: its node is the
    kernel leaf, and ``component.<parameter>`` is the scalar parameter leaf of its kernel.

    Attributes:
        node (Node): The recorded tree, not canonical.
        component_id (str): For a kernel component, its id; empty for any other value.
        members (dict[str, 'Traced']): For a kernel component, its parameter leaves by name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    node: Node
    component_id: str = ""
    members: dict[str, "Traced"] = {}

    __hash__ = None

    def __getattr__(self, name: str) -> "Traced":
        """Return a parameter of a kernel component.

        Args:
            name (str): The parameter name.

        Returns:
            'Traced': The parameter leaf.
        """
        return member(self, name)

    def __add__(self, other: "Operand") -> "Traced":
        """Return ``add(self, other)``.

        Args:
            other ('Operand'): The right operand.

        Returns:
            'Traced': The sum.
        """
        return add(self, other)

    def __radd__(self, other: "Operand") -> "Traced":
        """Return ``add(other, self)``.

        Args:
            other ('Operand'): The left operand.

        Returns:
            'Traced': The sum.
        """
        return add(other, self)

    def __sub__(self, other: "Operand") -> "Traced":
        """Return ``subtract(self, other)``.

        Args:
            other ('Operand'): The right operand.

        Returns:
            'Traced': The difference.
        """
        return subtract(self, other)

    def __rsub__(self, other: "Operand") -> "Traced":
        """Return ``subtract(other, self)``.

        Args:
            other ('Operand'): The left operand.

        Returns:
            'Traced': The difference.
        """
        return subtract(other, self)

    def __mul__(self, other: "Operand") -> "Traced":
        """Return ``multiply(self, other)``.

        Args:
            other ('Operand'): The right operand.

        Returns:
            'Traced': The product.
        """
        return multiply(self, other)

    def __rmul__(self, other: "Operand") -> "Traced":
        """Return ``multiply(other, self)``.

        Args:
            other ('Operand'): The left operand.

        Returns:
            'Traced': The product.
        """
        return multiply(other, self)

    def __truediv__(self, other: "Operand") -> "Traced":
        """Return ``divide(self, other)``.

        Args:
            other ('Operand'): The divisor.

        Returns:
            'Traced': The quotient.
        """
        return divide(self, other)

    def __rtruediv__(self, other: "Operand") -> "Traced":
        """Return ``divide(other, self)``.

        Args:
            other ('Operand'): The dividend.

        Returns:
            'Traced': The quotient.
        """
        return divide(other, self)

    def __pow__(self, other: "Operand") -> "Traced":
        """Return ``pow(self, other)``.

        Args:
            other ('Operand'): The exponent.

        Returns:
            'Traced': The power.
        """
        return power(self, other)

    def __rpow__(self, other: "Operand") -> "Traced":
        """Return ``pow(other, self)``.

        Args:
            other ('Operand'): The base.

        Returns:
            'Traced': The power.
        """
        return power(other, self)

    def __neg__(self) -> "Traced":
        """Return ``negative(self)``.

        Returns:
            'Traced': The negated value.
        """
        return negative(self)

    def __pos__(self) -> "Traced":
        """Return the value itself: unary plus is the identity.

        Returns:
            'Traced': The same value.
        """
        return identity(self)

    def __abs__(self) -> "Traced":
        """Return ``abs(self)``.

        Returns:
            'Traced': The absolute value.
        """
        return absolute(self)

    def __gt__(self, other: "Operand") -> "Traced":
        """Return ``greater(self, other)``.

        Args:
            other ('Operand'): The right side.

        Returns:
            'Traced': The comparison.
        """
        return greater(self, other)

    def __ge__(self, other: "Operand") -> "Traced":
        """Return ``greater_equal(self, other)``.

        Args:
            other ('Operand'): The right side.

        Returns:
            'Traced': The comparison.
        """
        return greater_equal(self, other)

    def __lt__(self, other: "Operand") -> "Traced":
        """Return ``less(self, other)``.

        Args:
            other ('Operand'): The right side.

        Returns:
            'Traced': The comparison.
        """
        return less(self, other)

    def __le__(self, other: "Operand") -> "Traced":
        """Return ``less_equal(self, other)``.

        Args:
            other ('Operand'): The right side.

        Returns:
            'Traced': The comparison.
        """
        return less_equal(self, other)

    @override
    def __eq__(self, other: object) -> bool:
        """Refuse ``==``: exact float equality is rarely meaningful in a model.

        Args:
            other (object): The right side.

        Returns:
            bool: Never; it raises `TracingError`.
        """
        return refuse("equality")

    @override
    def __ne__(self, other: object) -> bool:
        """Refuse ``!=``: exact float equality is rarely meaningful in a model.

        Args:
            other (object): The right side.

        Returns:
            bool: Never; it raises `TracingError`.
        """
        return refuse("equality")

    def __bool__(self) -> bool:
        """Refuse a truth value: control flow on a traced value is value dependent.

        Returns:
            bool: Never; it raises `TracingError`.
        """
        return refuse("truth")

    def __float__(self) -> float:
        """Refuse a Python number: ``math.*`` functions ask for one.

        Returns:
            float: Never; it raises `TracingError`.
        """
        return refuse("number")

    def __int__(self) -> int:
        """Refuse a Python number: ``math.*`` functions ask for one.

        Returns:
            int: Never; it raises `TracingError`.
        """
        return refuse("number")

    def __index__(self) -> int:
        """Refuse a Python number: ``math.*`` functions ask for one.

        Returns:
            int: Never; it raises `TracingError`.
        """
        return refuse("number")

    def __complex__(self) -> complex:
        """Refuse a Python number: ``cmath.*`` functions ask for one.

        Returns:
            complex: Never; it raises `TracingError`.
        """
        return refuse("number")

    @override
    def __iter__(self) -> NoReturn:
        """Refuse iteration: a model formula is elementwise."""
        refuse("container")

    def __len__(self) -> int:
        """Refuse a length: a model formula is elementwise.

        Returns:
            int: Never; it raises `TracingError`.
        """
        return refuse("container")

    def __getitem__(self, index: object) -> NoReturn:
        """Refuse indexing: a model formula is elementwise.

        Args:
            index (object): The index.
        """
        refuse("container")

    def __array__(self, dtype: object = None, *, copy: object = None) -> NoReturn:
        """Refuse a numpy array: numpy cannot see inside a traced formula.

        Args:
            dtype (object): The requested dtype.
            copy (object): The requested copy mode.
        """
        refuse("array")

    def __array_ufunc__(
        self, ufunc: np.ufunc, method: str, *inputs: object, **kwargs: object
    ) -> "Traced":
        """Record a numpy scalar operator as its op, or refuse an explicit numpy call.

        Args:
            ufunc (np.ufunc): The ufunc numpy dispatches.
            method (str): The ufunc method, ``"__call__"`` for a plain call.
            *inputs (object): The operands.
            **kwargs (object): Ufunc keywords such as ``out``.

        Returns:
            'Traced': The op of an operator with a numpy scalar operand.
        """
        return numpy_ufunc(ufunc, method, inputs, kwargs)

    def __array_function__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...],
        kwargs: Mapping[str, object],
    ) -> NoReturn:
        """Refuse a numpy function call such as ``np.where`` on a traced value.

        Args:
            func (Callable[..., object]): The numpy function.
            types (tuple[type, ...]): The types numpy dispatches on.
            args (tuple[object, ...]): The positional arguments.
            kwargs (Mapping[str, object]): The keyword arguments.
        """
        refuse_numpy(getattr(func, "__name__", "function"))

    @override
    def __repr__(self) -> str:
        """Show the recorded formula in string-door text.

        Returns:
            str: ``Traced(<text>)``.
        """
        return show(self)


type Operand = Traced | float
"""What a `sx` function takes: a traced value or a Python number (an ``int`` is one too)."""

type Condition = Traced | bool | np.bool_
"""The condition of `where`: a traced comparison, or a bool that Python already evaluated."""


class Component(BaseModel):
    """The stand-in of one component id while a function is traced; it holds parameters only.

    ``component.<parameter>`` is the declared parameter leaf. Using the stand-in itself as a
    value is refused: only a component declared with its kernel kind is a curve, a `Traced`
    value.

    Attributes:
        component_id (str): The component id, the first part of its parameters' names.
        members (dict[str, Traced]): The declared parameter leaves by parameter name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    component_id: str
    members: dict[str, Traced]

    def __getattr__(self, name: str) -> Traced:
        """Return a declared parameter of this component.

        Args:
            name (str): The parameter name.

        Returns:
            Traced: The parameter leaf.
        """
        return member(self, name)


_HINTS: Final = {
    "equality": (
        "'==' or '!=' on a traced value",
        (
            "exact float equality is rarely meaningful in a model; compare with >, >=, < or <= "
            "inside sx.where(cond, a, b)"
        ),
    ),
    "truth": (
        "a truth value of a traced value (if, while, and, or)",
        (
            "replace 'if cond: a else: b' by sx.where(cond, a, b); the formula is traced once "
            "for all parameter values"
        ),
    ),
    "number": (
        "a Python number from a traced value (math.* functions ask for one)",
        "use sx.exp, sx.log, sx.sqrt and the other sx functions instead of math.*",
    ),
    "container": (
        "iteration, len() or indexing of a traced value",
        "write the formula elementwise with sx functions",
    ),
    "array": (
        "a numpy array from a traced value",
        "use sx functions; numpy cannot see inside a traced formula",
    ),
}

_TRACER_FILES: Final = frozenset({__file__, str(Path(__file__).parents[2] / "expr.py")})


def _location() -> str:
    """Name the user's code that is being traced: the first frame outside the tracer modules.

    Returns:
        str: ``<file base name>:<line>: `<source line>```; a client-safe text without the
            directory of the file.
    """
    frame = inspect.currentframe()
    while frame is not None and frame.f_code.co_filename in _TRACER_FILES:
        frame = frame.f_back
    if frame is None:
        return "<unknown location>"
    filename, line = frame.f_code.co_filename, frame.f_lineno
    source = linecache.getline(filename, line).strip()
    return f"{Path(filename).name}:{line}: `{source}`"


def _fail(what: str, hint: str) -> NoReturn:
    """Raise the `TracingError` for one refused operation at the user's line.

    Args:
        what (str): What was refused.
        hint (str): What to write instead.
    """
    error = TracingError(f"{what} at {_location()}", hint)
    raise error


def refuse(reason: str) -> NoReturn:
    """Refuse an operation that needs a concrete value or a container.

    Args:
        reason (str): The key of the refusal: ``equality``, ``truth``, ``number``,
            ``container`` or ``array``.
    """
    what, hint = _HINTS[reason]
    _fail(f"{what} cannot be traced", hint)


#: The functions of `sx` and the Python spellings of the other ops, by their numpy ufunc
#: names; an explicit numpy call is refused with this replacement.
_NUMPY_TO_SX: Final = {
    "exp": "sx.exp",
    "log": "sx.log",
    "sin": "sx.sin",
    "cos": "sx.cos",
    "sqrt": "sx.sqrt",
    "square": "sx.square",
    "sign": "sx.sign",
    "absolute": "abs",
    "power": "**",
    "where": "sx.where",
    "erf": "sx.erf",
}


def refuse_numpy(name: str) -> NoReturn:
    """Refuse an explicit numpy call on a traced value, naming the `sx` replacement.

    Args:
        name (str): The numpy function or ufunc name.
    """
    replacement = _NUMPY_TO_SX.get(name)
    hint = (
        f"use {replacement} instead"
        if replacement is not None
        else f"the numpy function '{name}' has no sf-ir/0.1 equivalent; write it from sx functions"
    )
    _fail(f"the numpy function '{name}' cannot be traced", hint)


def numpy_ufunc(
    ufunc: np.ufunc, method: str, inputs: tuple[object, ...], kwargs: Mapping[str, object]
) -> Traced:
    """Record a ufunc that numpy dispatched for an operator with a numpy scalar operand.

    ``np.float64(2) * x`` reaches here as ``np.multiply``; it records the same op as
    ``2.0 * x``. Any other ufunc, method or keyword is an explicit numpy call and refused.

    Args:
        ufunc (np.ufunc): The ufunc.
        method (str): The ufunc method.
        inputs (tuple[object, ...]): The operands.
        kwargs (Mapping[str, object]): The ufunc keywords.

    Returns:
        Traced: The recorded op.
    """
    operator = _OPERATOR_UFUNCS.get(ufunc.__name__)
    if operator is None or method != "__call__" or kwargs:
        refuse_numpy(ufunc.__name__)
    return operator(*(_operand(value) for value in inputs))


def _operand(value: object) -> Operand:
    """Narrow a numpy-dispatched input to an operand, which `_lift` then checks in full.

    Args:
        value (object): The input.

    Returns:
        Operand: The input as a traced value or a float.
    """
    if isinstance(value, Traced):
        return value
    return Traced(node=_lift(value))


def _lift(value: object) -> Node:
    """Turn an operand into its node; a number becomes a finite constant.

    Args:
        value (object): A traced value or a real number.

    Returns:
        Node: The operand's node.
    """
    if isinstance(value, Traced):
        return value.node
    if isinstance(value, Component):
        _fail(
            f"component '{value.component_id}' used as a value",
            f"use its parameters, e.g. {value.component_id}.<parameter>, or declare its "
            "kernel kind in components= of trace() to use it as a curve",
        )
    if isinstance(value, bool | np.bool_):
        _fail("a Python bool inside a traced formula", "use sx.where(cond, a, b)")
    if not isinstance(value, numbers.Real):
        _fail(
            f"a value of type {type(value).__name__} inside a traced formula",
            "use numbers, declared parameters and axes only",
        )
    try:
        number = float(value)
    except OverflowError:
        number = math.inf if abs(value) == value else -math.inf
    if not math.isfinite(number):
        _fail(
            f"the constant {number!r}, which Python computed from a constant-only subterm",
            "constants are finite; check the constant part of the formula",
        )
    return const(number)


def record(op: str, *operands: Operand) -> Traced:
    """Record one op over its operands, as written; `trace` makes the tree canonical at the end.

    Args:
        op (str): The op name of the op table.
        *operands (Operand): The operands, in order.

    Returns:
        Traced: The new node.
    """
    nodes = tuple(_lift(value) for value in operands)
    for index, node in enumerate(nodes):
        condition = op == "where" and index == 0
        if is_comparison(node) and not condition:
            _fail("a comparison outside sx.where", "use a comparison only as sx.where(cond, a, b)")
        if condition and not is_comparison(node):
            _fail("sx.where without a comparison", "write the condition as a comparison, x > c")
    return Traced(node=apply(op, *nodes))


def add(x1: Operand, x2: Operand, /) -> Traced:
    """Return ``x1 + x2``.

    Args:
        x1 (Operand): The first summand.
        x2 (Operand): The second summand.

    Returns:
        Traced: The ``add`` node.
    """
    return record("add", x1, x2)


def subtract(x1: Operand, x2: Operand, /) -> Traced:
    """Return ``x1 - x2``.

    Args:
        x1 (Operand): The minuend.
        x2 (Operand): The subtrahend.

    Returns:
        Traced: The ``subtract`` node.
    """
    return record("subtract", x1, x2)


def multiply(x1: Operand, x2: Operand, /) -> Traced:
    """Return ``x1 * x2``.

    Args:
        x1 (Operand): The first factor.
        x2 (Operand): The second factor.

    Returns:
        Traced: The ``multiply`` node.
    """
    return record("multiply", x1, x2)


def divide(x1: Operand, x2: Operand, /) -> Traced:
    """Return ``x1 / x2``; a zero divisor follows IEEE rules at evaluation.

    Args:
        x1 (Operand): The dividend.
        x2 (Operand): The divisor.

    Returns:
        Traced: The ``divide`` node.
    """
    return record("divide", x1, x2)


def power(x1: Operand, x2: Operand, /) -> Traced:
    """Return ``x1 ** x2``, the op ``pow``; Python spells it ``**`` or ``pow()``.

    Args:
        x1 (Operand): The base.
        x2 (Operand): The exponent.

    Returns:
        Traced: The ``pow`` node.
    """
    return record("pow", x1, x2)


def negative(x: Operand, /) -> Traced:
    """Return ``-x``.

    Args:
        x (Operand): The operand.

    Returns:
        Traced: The ``negative`` node.
    """
    return record("negative", x)


def identity(x: Traced, /) -> Traced:
    """Return ``+x``, which is ``x`` itself.

    Args:
        x (Traced): The operand.

    Returns:
        Traced: The same value.
    """
    return x


def absolute(x: Operand, /) -> Traced:
    """Return ``|x|``, the op ``abs``; Python spells it ``abs()``.

    Args:
        x (Operand): The operand.

    Returns:
        Traced: The ``abs`` node.
    """
    return record("abs", x)


def exp(x: Operand, /) -> Traced:
    """Return the exponential of ``x``.

    Args:
        x (Operand): The operand.

    Returns:
        Traced: The ``exp`` node.
    """
    return record("exp", x)


def log(x: Operand, /) -> Traced:
    """Return the natural logarithm of ``x``.

    Args:
        x (Operand): The operand.

    Returns:
        Traced: The ``log`` node.
    """
    return record("log", x)


def sin(x: Operand, /) -> Traced:
    """Return the sine of ``x`` (radians).

    Args:
        x (Operand): The operand.

    Returns:
        Traced: The ``sin`` node.
    """
    return record("sin", x)


def cos(x: Operand, /) -> Traced:
    """Return the cosine of ``x`` (radians).

    Args:
        x (Operand): The operand.

    Returns:
        Traced: The ``cos`` node.
    """
    return record("cos", x)


def sqrt(x: Operand, /) -> Traced:
    """Return the square root of ``x``.

    Args:
        x (Operand): The operand.

    Returns:
        Traced: The ``sqrt`` node.
    """
    return record("sqrt", x)


def sign(x: Operand, /) -> Traced:
    """Return the sign of ``x``: -1, 0 or 1.

    Args:
        x (Operand): The operand.

    Returns:
        Traced: The ``sign`` node.
    """
    return record("sign", x)


def erf(x: Operand, /) -> Traced:
    """Return the error function of ``x``, an extension: not an Array API function.

    Args:
        x (Operand): The operand.

    Returns:
        Traced: The ``erf`` node.
    """
    return record("erf", x)


def square(x: Operand, /) -> Traced:
    """Return ``x ** 2``; the op is ``pow(x, 2)``.

    Args:
        x (Operand): The operand.

    Returns:
        Traced: The ``pow`` node.
    """
    return record("pow", x, 2.0)


def greater(x1: Operand, x2: Operand, /) -> Traced:
    """Return the comparison ``x1 > x2``, valid only as the condition of `where`.

    Args:
        x1 (Operand): The left side.
        x2 (Operand): The right side.

    Returns:
        Traced: The ``greater`` node.
    """
    return record("greater", x1, x2)


def greater_equal(x1: Operand, x2: Operand, /) -> Traced:
    """Return the comparison ``x1 >= x2``, valid only as the condition of `where`.

    Args:
        x1 (Operand): The left side.
        x2 (Operand): The right side.

    Returns:
        Traced: The ``greater_equal`` node.
    """
    return record("greater_equal", x1, x2)


def less(x1: Operand, x2: Operand, /) -> Traced:
    """Return the comparison ``x1 < x2``, recorded as ``greater(x2, x1)``.

    Args:
        x1 (Operand): The left side.
        x2 (Operand): The right side.

    Returns:
        Traced: The ``greater`` node.
    """
    return record("greater", x2, x1)


def less_equal(x1: Operand, x2: Operand, /) -> Traced:
    """Return the comparison ``x1 <= x2``, recorded as ``greater_equal(x2, x1)``.

    Args:
        x1 (Operand): The left side.
        x2 (Operand): The right side.

    Returns:
        Traced: The ``greater_equal`` node.
    """
    return record("greater_equal", x2, x1)


def where(condition: Condition, x1: Operand, x2: Operand, /) -> Traced:
    """Return ``x1`` where the condition holds, else ``x2``.

    A condition that Python has already evaluated to a bool, ``2.0 > 1.0``, selects its
    branch, as rule 9 of `spectrafit.model.ir.canonical` does for the string door.

    Args:
        condition (Condition): A comparison, or a bool Python evaluated.
        x1 (Operand): The value where the condition holds.
        x2 (Operand): The value elsewhere.

    Returns:
        Traced: The ``where`` node, or the selected branch.
    """
    if isinstance(condition, bool | np.bool_):
        return Traced(node=_lift(x1 if condition else x2))
    return record("where", condition, x1, x2)


#: The ops numpy dispatches through `__array_ufunc__` for an operator with a numpy scalar.
_OPERATOR_UFUNCS: Final[dict[str, Callable[..., Traced]]] = {
    "add": add,
    "subtract": subtract,
    "multiply": multiply,
    "divide": divide,
    "power": power,
    "negative": negative,
    "absolute": absolute,
    "greater": greater,
    "greater_equal": greater_equal,
    "less": less,
    "less_equal": less_equal,
}


def member(component: Component | Traced, name: str) -> Traced:
    """Return a declared parameter of a component stand-in.

    Args:
        component (Component | Traced): The stand-in; a `Traced` value is one if it is a
            kernel component.
        name (str): The parameter name.

    Returns:
        Traced: The parameter leaf.

    Raises:
        AttributeError: The name starts with an underscore, so it is no parameter (Python
            and Pydantic look such names up on every object), or the value is no component.
    """
    if name.startswith("_") or not component.component_id:
        raise AttributeError(name)
    found = component.members.get(name)
    if found is None:
        declared = ", ".join(sorted(component.members))
        _fail(
            f"unknown parameter '{name}' of component '{component.component_id}'",
            f"declare it in the parameters of trace(); declared: {declared}",
        )
    return found


def show(value: Traced) -> str:
    """Return the text of a traced value for ``repr``.

    Args:
        value (Traced): The value.

    Returns:
        str: ``Traced(<string-door text of the recorded tree>)``.
    """
    return f"Traced({render(value.node)})"


def _components(
    parameters: tuple[str, ...], kinds: ComponentKinds, axes: tuple[str, ...]
) -> dict[str, Component | Traced]:
    """Group declared parameter names and kernel components into component stand-ins.

    Args:
        parameters (tuple[str, ...]): Qualified names ``<component id>.<parameter>``.
        kinds (ComponentKinds): The kernel kind of each component that is a curve.
        axes (tuple[str, ...]): The declared axis names.

    Returns:
        dict[str, Component | Traced]: The stand-ins by component id.

    Raises:
        ValueError: A name is not a valid parameter name, or its parameter part is an
            attribute of the stand-in itself and so cannot be read as a parameter; or a
            kernel component has an invalid id or kind, or a declared parameter its kernel
            does not have.
    """
    leaves = {
        component_id: _kernel_stand_in(component_id, kinds[component_id], axes)
        for component_id in kinds
    }
    members: dict[str, dict[str, Traced]] = {}
    for name in parameters:
        leaf = ParamNode(name=name)
        component_id, parameter = name.split(".")
        stand_in = leaves.get(component_id)
        if stand_in is not None and parameter not in stand_in.members:
            listed = ", ".join(stand_in.members)
            kind = kinds[component_id]
            message = (
                f"component '{component_id}' ({kind}) has no parameter '{parameter}'; {listed}"
            )
            raise ValueError(message)
        if parameter in Component.model_fields or hasattr(Component, parameter):
            message = f"parameter '{parameter}' of '{component_id}' is a reserved attribute"
            raise ValueError(message)
        members.setdefault(component_id, {})[parameter] = Traced(node=leaf)
    plain: dict[str, Component | Traced] = {
        component_id: Component(component_id=component_id, members=found)
        for component_id, found in members.items()
        if component_id not in leaves
    }
    return plain | leaves


def _kernel_stand_in(component_id: str, kind: str, axes: tuple[str, ...]) -> Traced:
    """Build the stand-in of a component with a kernel kind.

    Args:
        component_id (str): The component id.
        kind (str): Its kernel kind.
        axes (tuple[str, ...]): The declared axis names.

    Returns:
        Traced: The kernel leaf with its parameter leaves.

    Raises:
        ValueError: The id or kind cannot enter the door (`component_problem`).
    """
    problem = component_problem(component_id, kind, axes)
    if problem is not None:
        raise ValueError(problem)
    leaf = kernel_leaf(component_id, kind)
    members = {
        arg.name.split(".")[1]: Traced(node=arg) for arg in leaf.args if isinstance(arg, ParamNode)
    }
    return Traced(node=leaf, component_id=component_id, members=members)


def trace(
    model: Callable[..., Operand],
    *,
    parameters: tuple[str, ...] = (),
    axes: tuple[str, ...] = ("x",),
    components: ComponentKinds | None = None,
) -> Node:
    """Trace a model function once and return its canonical IR tree.

    Each argument of ``model`` is a declared axis or a component id of ``parameters`` or
    ``components``, matched by its name and passed positionally, or by keyword if it is
    keyword-only. The whole recorded tree is canonicalised once at the end, exactly like
    ``canonical(parse(text, components=...))`` of the string door. A tree over a node, terms,
    depth or exponent limit is refused with `ExpressionLimitError` instead.

    Args:
        model (Callable[..., Operand]): The function, written with `sx` and operators.
        parameters (tuple[str, ...]): The declared parameters, ``<component id>.<parameter>``;
            the parameters of a kernel component are declared by its kind.
        axes (tuple[str, ...]): The declared axis names.
        components (ComponentKinds | None): The model context: the kernel kind of each
            component id that the function may use as a curve.

    Returns:
        Node: The canonical root.

    Raises:
        TracingError: An argument is neither an axis nor a component id, or is variadic, or
            the function returns a comparison.

    Examples:
        >>> import spectrafit.expr as sx
        >>> render(trace(lambda x, t1: 1.0 + x * t1.w + 2.0, parameters=("t1.w",)))
        'x * t1.w + 3.0'
        >>> render(trace(lambda bg: bg * 2.0, components={"bg": "constant"}))
        'constant(x, bg.c) * 2.0'
    """
    axis_nodes = {name: Traced(node=AxisNode(name=name)) for name in axes}
    stand_ins = _components(parameters, components or {}, axes)
    positional: list[Traced | Component] = []
    keywords: dict[str, Traced | Component] = {}
    for argument in inspect.signature(model).parameters.values():
        stand_in: Traced | Component | None = axis_nodes.get(argument.name)
        if stand_in is None:
            stand_in = stand_ins.get(argument.name)
        if stand_in is None or argument.kind in {argument.VAR_POSITIONAL, argument.VAR_KEYWORD}:
            known = ", ".join([*axes, *stand_ins])
            problem = f"argument '{argument.name}' of the traced function is not declared"
            raise TracingError(problem, f"name an axis or a component id: {known}")
        if argument.kind is argument.KEYWORD_ONLY:
            keywords[argument.name] = stand_in
        else:
            positional.append(stand_in)
    root = _lift(model(*positional, **keywords))
    if is_comparison(root):
        message = "the traced function returns a comparison"
        raise TracingError(message, "use a comparison only as sx.where(cond, a, b)")
    return check_tree(root)
