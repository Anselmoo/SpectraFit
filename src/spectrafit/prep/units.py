"""Unit text of derived signals and fit parameters: the one place a later unit grammar changes.

It covers the units of signals and those of the parameters of a fit, which are derived from the
fitted signal's units and each component's dimension declarations.

Units are free text today (there is no unit grammar yet), so a step that changes the unit of its
values builds the new text here and nowhere else.
"""

from typing import Final, Literal, assert_never

from spectrafit.model.components import (
    Dimension,
    FitModel,
    parameter_dimensions,
)

DIMENSIONLESS: Final = "1"
"""The value unit of a ratio of two signals that have the same value unit."""

_OPERATORS: Final = ("/", "^", "*", "·", " ")
"""Marks that make a unit compound, so a quotient or power wraps it in parentheses."""
MIXED_UNIT: Final = "—"
"""The value unit of a ratio of two signals with different value units (an em dash)."""


def ratio_unit(numerator: str, denominator: str) -> str:
    """Name the value unit of a quotient of two signals.

    Args:
        numerator (str): The value unit of A.
        denominator (str): The value unit of B.

    Returns:
        str: ``"1"`` if both units are equal, else the em dash ``"—"``.
    """
    return DIMENSIONLESS if numerator == denominator else MIXED_UNIT


def derivative_unit(value_unit: str, axis_unit: str) -> str:
    """Name the value unit of the derivative of a signal with respect to its axis.

    Args:
        value_unit (str): The value unit of the signal.
        axis_unit (str): The unit of its axis.

    Returns:
        str: ``"<value_unit>/<axis_unit>"``.
    """
    return f"{value_unit}/{axis_unit}"


type _AxisPower = int | Literal["-exponent", "1/shape"]
"""A power of the axis unit: a whole number, or a power the component itself fits."""

_POWERS: Final[dict[Dimension, tuple[int, _AxisPower]]] = {
    "axis": (0, 1),
    "value": (1, 0),
    "value_per_axis": (1, -1),
    "value_per_axis_squared": (1, -2),
    "value_per_axis_cubed": (1, -3),
    "value_times_axis": (1, 1),
    "value_axis_squared": (1, 2),
    "value_axis_fourth": (1, 4),
    "axis_squared": (0, 2),
    "dimensionless": (0, 0),
    "per_axis": (0, -1),
    "inverse_axis": (0, -1),
    "per_axis_squared": (0, -2),
    "per_axis_cubed": (0, -3),
    "inverse_value": (-1, 0),
    "inverse_value_axis": (-1, -1),
    "value_per_axis_to_exponent": (1, "-exponent"),
    "value_axis_to_inverse_shape": (1, "1/shape"),
}
"""Each dimension as the powers of the value unit (-1, 0 or 1) and of the axis unit.

A text power is fitted by the component itself: ``"-exponent"`` is the value unit over the axis
unit to the power of the component's ``exponent`` (the scale of a power law), ``"1/shape"`` the
value unit times the axis unit to the power ``1 / shape`` (the scale of a power law whose
exponent ``-1 / shape`` is fitted). A value power of -1 puts the value unit, times the axis unit
to the opposite of its power, under a ``1``.
"""


def unit_of(dimension: Dimension, *, axis_unit: str, value_unit: str) -> str:
    """Spell the unit of a parameter of a given dimension on a signal.

    The dimension's row of `_POWERS` fixes the unit. A quotient by the dimensionless unit ``"1"``
    is the numerator itself, so a slope on dimensionless synthetic data stays ``"1"``. The scale
    of a power law (``value_per_axis_to_exponent``) has the fitted ``exponent`` of its own
    component as the power: the text names that parameter, since no fixed number can stand
    there.

    Args:
        dimension (Dimension): What the parameter measures.
        axis_unit (str): The unit of the signal's axis.
        value_unit (str): The unit of its values.

    Returns:
        str: The unit text, e.g. ``"eV"``, ``"counts/eV"``, ``"counts/eV^2"``, ``"counts*eV"``
            or ``"1/(counts*ps)"``.

    Examples:
        >>> unit_of("value_per_axis", axis_unit="eV", value_unit="counts")
        'counts/eV'
        >>> unit_of("value_per_axis_squared", axis_unit="eV", value_unit="counts")
        'counts/eV^2'
        >>> unit_of("value_per_axis_squared", axis_unit="cm^-1", value_unit="counts/s")
        '(counts/s)/(cm^-1)^2'
        >>> unit_of("value_per_axis", axis_unit="1", value_unit="1")
        '1'
        >>> unit_of("per_axis", axis_unit="eV", value_unit="counts")
        '1/eV'
        >>> unit_of("value_per_axis_to_exponent", axis_unit="eV", value_unit="counts")
        'counts/eV^exponent'
        >>> unit_of("value_times_axis", axis_unit="eV", value_unit="counts")
        'counts*eV'
        >>> unit_of("axis_squared", axis_unit="eV", value_unit="counts")
        'eV^2'
        >>> unit_of("inverse_value_axis", axis_unit="ps", value_unit="counts")
        '1/(counts*ps)'
        >>> unit_of("value_axis_to_inverse_shape", axis_unit="eV", value_unit="counts")
        'counts*eV^(1/shape)'
        >>> unit_of("value_axis_squared", axis_unit="cm^-1", value_unit="counts")
        'counts*(cm^-1)^2'
        >>> unit_of("value_axis_fourth", axis_unit="nm", value_unit="1")
        'nm^4'
    """
    value_power, axis_power = _POWERS[dimension]
    numerator = value_unit if value_power else DIMENSIONLESS
    match axis_power:
        case "-exponent":
            return _per_power(numerator, axis_unit, "exponent")
        case "1/shape":
            return _scale_of_power_law(axis_unit=axis_unit, value_unit=value_unit)
        case int() if value_power < 0:
            return _per(DIMENSIONLESS, _times(value_unit, _axis_to(axis_unit, -axis_power)))
        case int() if axis_power < 0:
            return _per_power(numerator, axis_unit, -axis_power)
        case int() if axis_power > 1:
            return _times_power(numerator, axis_unit, axis_power)
        case int():
            return _times(numerator, _axis_to(axis_unit, axis_power))
        case _:
            assert_never(axis_power)


def _axis_to(axis_unit: str, power: int) -> str:
    """Spell the axis unit to a power of 0 or more; the dimensionless axis stays ``"1"``.

    Args:
        axis_unit (str): The axis unit.
        power (int): The power, 0 or more.

    Returns:
        str: ``"1"`` for power 0, the unit itself for 1, else ``"<axis>^<power>"``.

    Examples:
        >>> _axis_to("eV", 0), _axis_to("eV", 1), _axis_to("cm^-1", 2), _axis_to("1", 3)
        ('1', 'eV', '(cm^-1)^2', '1')
    """
    if power == 0 or axis_unit == DIMENSIONLESS:
        return DIMENSIONLESS
    return axis_unit if power == 1 else f"{_atom(axis_unit)}^{power}"


def _scale_of_power_law(*, axis_unit: str, value_unit: str) -> str:
    """Spell the value unit times the axis unit to the power ``1 / shape``.

    A dimensionless factor is left out; a compound unit is wrapped in parentheses.

    Args:
        axis_unit (str): The unit of the signal's axis.
        value_unit (str): The unit of its values.

    Returns:
        str: ``"<value>*<axis>^(1/shape)"``, one factor alone, or ``"1"``.
    """
    if axis_unit == DIMENSIONLESS:
        return value_unit
    power = f"{_atom(axis_unit)}^(1/shape)"
    return power if value_unit == DIMENSIONLESS else f"{_atom(value_unit)}*{power}"


def _atom(unit: str) -> str:
    """Wrap a compound unit in parentheses so a quotient or power of it reads one way.

    Args:
        unit (str): A unit as the user gave it.

    Returns:
        str: The unit, in parentheses when it holds an operator or a space.

    Examples:
        >>> _atom("eV"), _atom("cm^-1"), _atom("1/cm"), _atom("a.u.")
        ('eV', '(cm^-1)', '(1/cm)', 'a.u.')
    """
    return f"({unit})" if any(mark in unit for mark in _OPERATORS) else unit


def _times(left: str, right: str) -> str:
    """Spell the product of two units, a dimensionless factor left out.

    Args:
        left (str): The first unit.
        right (str): The second unit.

    Returns:
        str: ``"<left>*<right>"`` with compound factors in parentheses, the other unit alone
            when one is ``"1"``, and ``"1"`` when both are.

    Examples:
        >>> _times("counts", "eV"), _times("1", "cm^-1"), _times("1", "1")
        ('counts*eV', 'cm^-1', '1')
    """
    factors = [_atom(unit) for unit in (left, right) if unit != DIMENSIONLESS]
    if len(factors) == 1:
        return left if right == DIMENSIONLESS else right
    return "*".join(factors) or DIMENSIONLESS


def _times_power(value_unit: str, axis_unit: str, power: int) -> str:
    """Spell the value unit times a power of the axis unit; a ``"1"`` factor drops out.

    Args:
        value_unit (str): The unit of the values.
        axis_unit (str): The unit of the axis.
        power (int): The power of the axis unit, 2 or more.

    Returns:
        str: ``"<value>*<axis>^<power>"``, the value unit alone on a dimensionless axis, the
            power alone for dimensionless values.

    Examples:
        >>> _times_power("counts", "eV", 2), _times_power("counts/s", "1", 4)
        ('counts*eV^2', 'counts/s')
        >>> _times_power("1", "1/cm", 2)
        '(1/cm)^2'
    """
    if axis_unit == DIMENSIONLESS:
        return value_unit
    power_text = f"{_atom(axis_unit)}^{power}"
    if value_unit == DIMENSIONLESS:
        return power_text
    return f"{_atom(value_unit)}*{power_text}"


def _per(numerator: str, denominator: str) -> str:
    if denominator == DIMENSIONLESS:
        return numerator
    return f"{_atom(numerator)}/{_atom(denominator)}"


def _per_power(numerator: str, axis_unit: str, exponent: int | str) -> str:
    """Spell a unit over a power of the axis unit; over the dimensionless axis it is itself.

    Args:
        numerator (str): The unit above the bar, ``"1"`` for a pure inverse.
        axis_unit (str): The axis unit.
        exponent (int | str): The power of the axis unit, 1 or more, or the name of a fitted
            parameter.

    Returns:
        str: ``"<numerator>/<axis>^<exponent>"`` (no ``^1``), each part wrapped where compound.

    Examples:
        >>> _per_power("1", "eV", 1), _per_power("counts", "cm^-1", 3), _per_power("1", "1", 2)
        ('1/eV', 'counts/(cm^-1)^3', '1')
    """
    if exponent == 1:
        return _per(numerator, axis_unit)
    if axis_unit == DIMENSIONLESS:
        return numerator
    return f"{_atom(numerator)}/{_atom(axis_unit)}^{exponent}"


def parameter_units(model: FitModel, *, axis_unit: str, value_unit: str) -> dict[str, str]:
    """Derive the unit of every parameter of a model from the signal's units.

    Args:
        model (FitModel): The model; each component declares its parameters' dimensions.
        axis_unit (str): The unit of the fitted signal's axis.
        value_unit (str): The unit of its values.

    Returns:
        dict[str, str]: The unit by qualified parameter name, in the model's parameter order.
    """
    return {
        name: unit_of(dimension, axis_unit=axis_unit, value_unit=value_unit)
        for name, dimension in parameter_dimensions(model)
    }
