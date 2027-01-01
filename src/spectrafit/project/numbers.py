"""Value(sigma) formatting: the digits shown are justified by sigma.

One pure function, `format_value`, turns a value and its uncertainty into text for every
renderer. Machine outputs (CSV, JSON) never call it and keep full precision.

The rule, stated once:

1. ``q = floor(log10 sigma) - (digits - 1)`` is the decimal exponent of the last shown digit.
2. Sigma is rounded half-up at ``q``. If that carries to ``10**digits``, ``q`` goes up by one
   and sigma is rounded again.
3. The value is rounded half-even at the same ``q``; a value that rounds to zero has no sign.
4. If ``floor(log10 max(|value|, sigma))`` lies outside ``exponent_window``, value and sigma
   share one exponent; with a unit that takes an SI prefix, the exponent is a multiple of
   three and shows as the prefix. The same happens when ``q`` is above the units, because
   a plain ``1000 +- 500`` would hide that the last shown digit is the tens place.
5. `NoSigma` shows the value to six significant digits and always its reason.

All arithmetic is exact `Decimal` arithmetic on the shortest text of each float, so the
result does not depend on the binary value of a tie such as 2.675.

The module lives in `project`, below `show` and `report`, so that the report renderers and the
figure annotations of `show` call one formatter; `spectrafit.report.numbers`
re-exports every name here.
"""

import math
import re
from decimal import ROUND_DOWN, ROUND_HALF_EVEN, ROUND_HALF_UP, Context, Decimal
from typing import Final, Literal, Self, assert_never

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectrafit.errors import SpectraFitError
from spectrafit.project.uncertainty import NoSigma, Sigma, SigmaMethod, Uncertainty

__all__ = [
    "FormatError",
    "Formatted",
    "NoSigma",
    "NotGiven",
    "RoundingRule",
    "ShownUncertainty",
    "Sigma",
    "SigmaDigits",
    "SigmaMethod",
    "StatedSigma",
    "Style",
    "Uncertainty",
    "Window",
    "format_value",
    "render",
    "split_unit",
]

_CONTEXT: Final = Context(prec=1500, rounding=ROUND_DOWN)
"""Context of the steps that need more than 28 digits; it holds every digit of a double.

Its rounding is deliberately not one the rule uses: every rounding step names its own mode.
"""

_NO_SIGMA_DIGITS: Final = 6
"""Significant digits of a value shown without sigma."""

_PREFIXES: Final[dict[int, str]] = {
    -24: "y",
    -21: "z",
    -18: "a",
    -15: "f",
    -12: "p",
    -9: "n",
    -6: "\u00b5",
    -3: "m",
    0: "",
    3: "k",
    6: "M",
    9: "G",
    12: "T",
    15: "P",
    18: "E",
    21: "Z",
    24: "Y",
}
"""SI prefix of a power of ten that is a multiple of three."""

_PREFIXABLE: Final = frozenset(
    {"m", "s", "g", "A", "K", "mol", "cd", "Hz", "N", "Pa", "J", "W", "C", "V", "F", "S", "T"}
    | {"H", "Wb", "eV"}
)
"""Unit symbols that take an SI prefix; any other unit gets a plain exponent instead."""

_NOT_SHOWN: Final = frozenset({"", "1"})
"""Units no text shows: none, and the one of a dimensionless value."""

type Style = Literal["paren", "plusminus", "columns"]
"""``23.457(99)``, ``23.457 ± 0.099`` or two cells separated by a tab."""

type Window = tuple[int, int]


class FormatError(SpectraFitError):
    """A value cannot be formatted."""


class StatedSigma(BaseModel):
    """A standard uncertainty that someone stated and no method produced.

    The uncertainty of a measurement condition is of this kind: the stored
    `Sigma` names the method that produced it, a stated one has none.

    Attributes:
        kind (Literal['stated_sigma']): Tag of the `ShownUncertainty` family.
        value (float): Positive and finite; zero, negative, NaN and infinity are refused.

    Examples:
        >>> StatedSigma(value=0.5).value
        0.5
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    kind: Literal["stated_sigma"] = "stated_sigma"
    value: float = Field(gt=0, allow_inf_nan=False)


class NotGiven(BaseModel):
    """No sigma was given for a value; the note names the reason ``not_given``.

    Never stored: a stored measurement condition says the same with ``sigma`` None. The stored
    `NoSigmaReason` is about an uncertainty a fit was asked for and does not list it.

    Attributes:
        kind (Literal['not_given']): Tag of the `ShownUncertainty` family.

    Examples:
        >>> NotGiven().kind
        'not_given'
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["not_given"] = "not_given"


type ShownUncertainty = Uncertainty | StatedSigma | NotGiven
"""The one sigma type family of store and report, and what `format_value` takes.

`Sigma` has a method, `StatedSigma` has none, `NoSigma` has the reason there is no sigma and
`NotGiven` says that nobody gave one. The report package defines no sigma type of its own.
"""


class SigmaDigits(BaseModel):
    """Rounding rule: show ``digits`` significant digits of sigma.

    Attributes:
        kind (Literal['sigma_digits']): Tag of the rule.
        digits (Literal[1, 2]): Significant digits of sigma; two by default.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["sigma_digits"] = "sigma_digits"
    digits: Literal[1, 2] = 2


type RoundingRule = SigmaDigits
"""The rounding rules; the rule is part of the provenance of a rendered number."""


class Formatted(BaseModel):
    """A value and its uncertainty as text, before a style is chosen.

    Value and sigma share the same decimal places and the same exponent and unit.

    Attributes:
        value (str): The value, a plain decimal with no exponent part.
        sigma (str | None): Sigma in the same form; None where there is none.
        exponent (int | None): Power of ten shared by value and sigma; None for none.
        unit (str | None): Unit, with its SI prefix where one was applied; None for none.
        note (str | None): Why there is no sigma; None where there is one.
        rule (RoundingRule): The rule the digits come from.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: str
    sigma: str | None
    exponent: int | None
    unit: str | None
    note: str | None
    rule: RoundingRule

    @model_validator(mode="after")
    def _sigma_or_note(self) -> Self:
        """Require exactly one of sigma and the note that says why there is none.

        Returns:
            Self: The unchanged text.

        Raises:
            ValueError: If both or neither are set.
        """
        if (self.sigma is None) == (self.note is None):
            message = "a formatted value has either a sigma or the note why it has none"
            raise ValueError(message)
        return self


def _digit(exponent: int) -> Decimal:
    """Return ``10**exponent`` as a `Decimal`, for ``quantize``.

    Args:
        exponent (int): The decimal exponent.

    Returns:
        Decimal: One, with that exponent.
    """
    return Decimal((0, (1,), exponent))


def _round_pair(value: Decimal, sigma: Decimal, digits: int) -> tuple[Decimal, Decimal, int]:
    """Round sigma to ``digits`` significant digits and the value at the same place.

    Args:
        value (Decimal): The value.
        sigma (Decimal): Sigma, positive.
        digits (int): Significant digits of sigma.

    Returns:
        tuple[Decimal, Decimal, int]: The rounded value, the rounded sigma and the exponent
            ``q`` of the last shown digit.
    """
    q = sigma.adjusted() - (digits - 1)
    rounded = sigma.quantize(_digit(q), rounding=ROUND_HALF_UP)
    if rounded.adjusted() > sigma.adjusted():
        q += 1
        rounded = rounded.quantize(_digit(q))
    shown = value.quantize(_digit(q), rounding=ROUND_HALF_EVEN, context=_CONTEXT)
    return _no_negative_zero(shown), rounded, q


def _no_negative_zero(number: Decimal) -> Decimal:
    """Return the number, with the sign of a zero removed.

    Args:
        number (Decimal): A number.

    Returns:
        Decimal: ``number``, or ``0`` with the same exponent if it is a negative zero.
    """
    return number.copy_abs() if number.is_zero() else number


def _round_up_to_three(number: int) -> int:
    """Return the smallest multiple of three that is not below ``number``.

    Args:
        number (int): An integer.

    Returns:
        int: The multiple of three.
    """
    return -((-number) // 3) * 3


def _layout(
    top: int, q: int | None, unit: str | None, window: Window
) -> tuple[int, int | None, str | None]:
    """Choose the power of ten that value and sigma are divided by, and how it is shown.

    The power is never below ``q``, so the last shown digit is at or below the units.

    Args:
        top (int): ``floor(log10)`` of the larger of value and sigma.
        q (int | None): Exponent of the last shown digit; None where trailing zeros are not
            shown, so no digit sits above the units.
        unit (str | None): The unit given, or None.
        window (Window): Inclusive range of ``top`` that needs no exponent.

    Returns:
        tuple[int, int | None, str | None]: The power of ten to divide by, the exponent to
            show (None if the power is zero or an SI prefix stands for it), and the unit text.
    """
    inside = window[0] <= top <= window[1]
    if inside and (q is None or q <= 0):
        return 0, None, unit
    if unit is not None and unit in _PREFIXABLE:
        base = 0 if inside else 3 * (top // 3)
        shift = base if q is None else max(base, _round_up_to_three(q))
        if shift in _PREFIXES:
            return shift, None, _PREFIXES[shift] + unit
    return top, (top or None), unit


def _text(number: Decimal, shift: int) -> str:
    """Write a number divided by ``10**shift`` as a plain decimal.

    Args:
        number (Decimal): A number whose exponent is its last shown place.
        shift (int): The power of ten to divide by.

    Returns:
        str: All digits, no exponent part, as many decimals as the last place says.
    """
    return format(number.scaleb(-shift, context=_CONTEXT), "f")


def format_value(
    value: float,
    uncertainty: ShownUncertainty,
    /,
    *,
    unit: str | None = None,
    rule: RoundingRule | None = None,
    exponent_window: Window = (-2, 4),
) -> Formatted:
    """Format a value with the digits its uncertainty justifies.

    Args:
        value (float): The value; finite.
        uncertainty (ShownUncertainty): Sigma, or the reason there is none.
        unit (str | None): Unit of value and sigma; None or empty for none. A unit that takes
            an SI prefix may be scaled and shown with the prefix.
        rule (RoundingRule | None): How many digits of sigma; two when None.
        exponent_window (Window): Inclusive range of ``floor(log10 max(|value|, sigma))``
            shown without an exponent.

    Returns:
        Formatted: The text of value and sigma; `render` writes it in a style.

    Raises:
        FormatError: If the value is not finite or the window is reversed.

    Examples:
        >>> f = format_value(23.4567, Sigma(value=0.0987, method="engine_covariance"))
        >>> (f.value, f.sigma)
        ('23.457', '0.099')
        >>> render(f, "paren")
        '23.457(99)'
        >>> f = format_value(1.2345e-7, Sigma(value=2.1e-9, method="engine_covariance"), unit="s")
        >>> render(f, "plusminus")
        '123.4 ± 2.1 ns'
    """
    chosen = SigmaDigits() if rule is None else rule
    shown_unit = unit or None
    if not math.isfinite(value):
        problem = "the value is not finite"
        raise FormatError(problem, "give a finite value or leave the parameter out")
    if exponent_window[0] > exponent_window[1]:
        problem = "the exponent window starts above its end"
        raise FormatError(problem, "give the window as (lowest, highest) exponent")
    decimal = Decimal(repr(float(value)))
    rounded_sigma: Decimal | None
    q: int | None
    if isinstance(uncertainty, Sigma | StatedSigma):
        rounded_value, rounded_sigma, q = _round_pair(
            decimal, Decimal(repr(uncertainty.value)), chosen.digits
        )
        top = max(rounded_value.copy_abs(), rounded_sigma).adjusted()
        note = None
    else:
        rounded_value = _significant(decimal, _NO_SIGMA_DIGITS)
        rounded_sigma = None
        top = rounded_value.adjusted()
        q = None
        reason = "not_given" if isinstance(uncertainty, NotGiven) else uncertainty.reason
        note = f"\u03c3 not available: {reason}"
    shift, exponent, text_unit = _layout(top, q, shown_unit, exponent_window)
    return Formatted(
        value=_text(rounded_value, shift),
        sigma=None if rounded_sigma is None else _text(rounded_sigma, shift),
        exponent=exponent,
        unit=text_unit,
        note=note,
        rule=chosen,
    )


def _significant(number: Decimal, digits: int) -> Decimal:
    """Round to ``digits`` significant digits, half-even, and drop trailing zeros.

    Args:
        number (Decimal): A number.
        digits (int): Significant digits.

    Returns:
        Decimal: The rounded number without trailing zeros; zero has no sign.
    """
    if number.is_zero():
        return Decimal(0)
    rounded = number.quantize(_digit(number.adjusted() - digits + 1), rounding=ROUND_HALF_EVEN)
    return rounded.normalize()


def _number(text: str, exponent: int | None) -> str:
    """Join a plain decimal and the exponent.

    Args:
        text (str): The decimal.
        exponent (int | None): The power of ten; None for none.

    Returns:
        str: ``text`` and, if there is an exponent, ``e`` and the exponent.
    """
    return text + _tail(exponent)


def render(formatted: Formatted, style: Style) -> str:
    r"""Write a formatted value in a style.

    Args:
        formatted (Formatted): The result of `format_value`.
        style (Style): ``paren`` for ``23.457(99)``, ``plusminus`` for ``23.457 ± 0.099`` or
            ``columns`` for the value cell and the sigma cell joined by a tab. Without sigma,
            the reason replaces the uncertainty in every style.

    Returns:
        str: The text, with the unit after one blank if there is a unit, never a trailing blank.

    Examples:
        >>> f = format_value(1000.0, Sigma(value=500.0, method="engine_covariance"))
        >>> render(f, "paren")
        '1.00(50)e3'
        >>> render(f, "columns")
        '1.00e3\t0.50e3'
    """
    suffix = "" if formatted.unit is None else f" {formatted.unit}"
    exponent = formatted.exponent
    if formatted.sigma is None:
        value_text = _number(formatted.value, exponent) + suffix
        if style == "columns":
            return f"{value_text}\t{formatted.note}"
        return f"{value_text} ({formatted.note})"
    match style:
        case "paren":
            digits = int(formatted.sigma.replace(".", ""))
            return f"{formatted.value}({digits})" + _tail(exponent) + suffix
        case "plusminus":
            pair = f"{formatted.value} ± {formatted.sigma}"
            return (pair if exponent is None else f"({pair})e{exponent}") + suffix
        case "columns":
            return (
                _number(formatted.value, exponent)
                + suffix
                + "\t"
                + _number(formatted.sigma, exponent)
                + suffix
            )
        case _:
            assert_never(style)


def split_unit(text: str, unit: str) -> tuple[str, str]:
    """Take the unit out of a text of `render`, for a table that has a column for it.

    Args:
        text (str): A value, or a value and its sigma, with notes in brackets behind it.
        unit (str): The unit it was written with, before any SI prefix.

    Returns:
        tuple[str, str]: The text without the unit, and the unit as the text showed it, with its
            prefix. A text that shows no unit is unchanged, and the unit is the given one.

    Examples:
        >>> split_unit("123.4 \u00b1 2.1 ns", "s")
        ('123.4 \u00b1 2.1', 'ns')
        >>> split_unit("3.500 \u00b1 0.050 eV (conditional on p2)", "eV")
        ('3.500 \u00b1 0.050 (conditional on p2)', 'eV')
        >>> split_unit("0.46 \u00b1 0.19", "1")
        ('0.46 \u00b1 0.19', '1')
    """
    if unit in _NOT_SHOWN:
        return text, unit
    prefix = "|".join(filter(None, _PREFIXES.values())) if unit in _PREFIXABLE else ""
    found = re.search(rf" ((?:{prefix})?{re.escape(unit)})(?= \(|\Z)", text)
    if found is None:
        return text, unit
    return text[: found.start()] + text[found.end() :], text[found.start(1) : found.end(1)]


def _tail(exponent: int | None) -> str:
    """Write the exponent that follows a bracket.

    Args:
        exponent (int | None): The power of ten; None for none.

    Returns:
        str: Empty for none, else ``e`` and the exponent.
    """
    return "" if exponent is None else f"e{exponent}"
