r"""All roots of a real polynomial, complex ones included, each with its multiplicity.

Every root is reported: a polynomial of degree :math:`n` gives roots whose multiplicities add up
to :math:`n`, whether they are real or complex.

Repeated roots are found in two stages.

**Exactly repeated.** The coefficients are taken as the rational numbers they are, and Yun's
algorithm splits the polynomial into square-free factors, one for each multiplicity. This needs
no tolerance: :math:`(x + 5)^6 (x + 4)^4` with its integer coefficients gives 6 and 4.

**Repeated but for rounding.** The coefficients of :math:`(x - 0.1)^3` are rounded, so strictly
its roots are three different numbers, at a distance of about :math:`\varepsilon^{1/3}`. In each
square-free factor such a ring is put back together:

1. `numpy.roots` gives the eigenvalues of the companion matrix of the polynomial in
   :math:`x = 2^e t`, scaled so that no coefficient exceeds 1.
2. The values are grouped from the whole set downwards, splitting at the widest gap. The centre
   :math:`z` of a group of :math:`m` values is refined as the simple root that
   :math:`p^{(m-1)}` has there (Newton).
3. The group is one root of multiplicity :math:`m` if no value outside it is closer to
   :math:`z` than its own, and the Taylor coefficients of :math:`p` at :math:`z` below order
   :math:`m` are rounding, the error of :math:`n` multiplications:

   .. math::

       \left|\frac{p^{(k)}(z)}{k!}\right| \le n \varepsilon
       \sum_{i \ge k} \binom{i}{k} |c_i| |z|^{i-k}, \quad k = 0, \dots, m - 1

   Otherwise the group is split further, down to single values.

So two roots count as one only where rounding of the coefficients cannot tell them apart, about
:math:`10^{-7}` relative for a pair and more for a larger group. Conversely, coefficients that are
known to fewer digits than a float holds (copied from a table) give a repeated root as close
separate ones.

The accuracy is that of the problem, not a fixed one: roots that are many, repeated and close
together move far on a rounding of the coefficients, and the grouping can then be wrong. Roots
whose sizes differ by more than floats can resolve are refused, not rounded to zero.
"""

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Final

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.errors import SpectraFitError
from spectrafit.signal.zero import EPS

NEWTON_STEPS: Final = 8
"""Newton steps on the centre of a group; it starts close and converges quadratically."""

LOST_PROBLEM: Final = "the roots span more orders of magnitude than floats can resolve"
"""What went wrong when a root or a coefficient overflows or vanishes."""

LOST_STEP: Final = "rescale the variable, or divide out the largest roots first"
"""The next step for `LOST_PROBLEM`."""


class PolynomialError(SpectraFitError, ValueError):
    """The roots of a polynomial are not defined or cannot be held in a float."""


class PolynomialRoot(BaseModel):
    """One root of a polynomial.

    Attributes:
        value (complex): The root; the imaginary part of a real root is exactly 0.
        multiplicity (int): How often the root occurs, 1 for a simple root.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: complex
    multiplicity: int = Field(ge=1)


def polynomial_roots(
    coefficients: Sequence[float] | npt.NDArray[np.float64],
) -> tuple[PolynomialRoot, ...]:
    """Find every root of a polynomial with real coefficients.

    Args:
        coefficients (Sequence[float] | npt.NDArray[np.float64]): The coefficients, highest power
            first, as `numpy.roots` takes them. Leading zeros are ignored.

    Returns:
        tuple[PolynomialRoot, ...]: The distinct roots with their multiplicities, sorted by real
            part, then by imaginary part. Empty for a constant other than zero, which has none.

    Raises:
        PolynomialError: There is no coefficient, one is not finite, all are zero (then every
            number is a root), or the roots span more orders of magnitude than floats can
            resolve.

    Examples:
        >>> [root.multiplicity for root in polynomial_roots([1, -5, 8, -4])]  # 1, and 2 twice
        [1, 2]
        >>> [root.value for root in polynomial_roots([1, 0, 4])]
        [-2j, 2j]
    """
    values = [float(value) for value in coefficients]
    if not values or not all(math.isfinite(value) for value in values):
        problem = "a polynomial needs at least one coefficient, and every one finite"
        raise PolynomialError(problem, "pass the coefficients, highest power first")
    powers = [index for index, value in enumerate(values) if value != 0.0]
    if not powers:
        problem = "every coefficient is zero, so every number is a root"
        raise PolynomialError(problem, "pass a polynomial with a coefficient other than zero")
    at_zero = len(values) - 1 - powers[-1]
    roots = [PolynomialRoot(value=0j, multiplicity=at_zero)] if at_zero else []
    for factor, repeats in _square_free(values[powers[0] : powers[-1] + 1]):
        scaled, exponent = _scaled(factor)
        computed = np.roots(scaled).astype(np.complex128)
        roots += [
            PolynomialRoot(value=_unscaled(centre, exponent), multiplicity=repeats * count)
            for centre, count in _grouped(scaled, computed, np.empty(0, np.complex128))
        ]
    return tuple(sorted(roots, key=lambda root: (root.value.real, root.value.imag)))


def _square_free(values: Sequence[float]) -> list[tuple[list[float], int]]:
    """Split a polynomial into factors without repeated roots, in exact arithmetic (Yun).

    Args:
        values (Sequence[float]): Finite coefficients, highest power first, the first not zero.

    Returns:
        list[tuple[list[float], int]]: Each factor with the multiplicity its roots have in the
            polynomial; empty for a constant. A polynomial without exactly repeated roots is
            returned unchanged.

    Raises:
        PolynomialError: A coefficient of a factor overflows or vanishes as a float.
    """  # noqa: DOC502  # raised by _as_floats
    if len(values) == 1:
        return []
    exact = [Fraction(value) for value in values]
    slope = _derivative(exact)
    common = _common_divisor(exact, slope)
    if len(common) == 1:
        return [(list(values), 1)]
    factors: list[tuple[list[float], int]] = []
    rest, other = _divided(exact, common)[0], _divided(slope, common)[0]
    multiplicity = 0
    while len(rest) > 1:
        multiplicity += 1
        other = _difference(other, _derivative(rest))
        factor = _common_divisor(rest, other)
        if len(factor) > 1:
            factors.append((_as_floats(factor), multiplicity))
        rest, other = _divided(rest, factor)[0], _divided(other, factor)[0]
    return factors


def _as_floats(exact: Sequence[Fraction]) -> list[float]:
    """Round exact coefficients to floats.

    Args:
        exact (Sequence[Fraction]): The coefficients.

    Returns:
        list[float]: The nearest floats.

    Raises:
        PolynomialError: A coefficient overflows, or one other than zero becomes zero.
    """
    try:
        floats = [float(value) for value in exact]
    except OverflowError as error:
        raise PolynomialError(LOST_PROBLEM, LOST_STEP) from error
    if any(new == 0.0 and old for new, old in zip(floats, exact, strict=True)):
        raise PolynomialError(LOST_PROBLEM, LOST_STEP)
    return floats


def _derivative(exact: Sequence[Fraction]) -> list[Fraction]:
    """Differentiate a polynomial.

    Args:
        exact (Sequence[Fraction]): The coefficients, highest power first.

    Returns:
        list[Fraction]: The coefficients of the derivative; empty for a constant.
    """
    degree = len(exact) - 1
    return [value * (degree - index) for index, value in enumerate(exact[:-1])]


def _difference(first: Sequence[Fraction], second: Sequence[Fraction]) -> list[Fraction]:
    """Subtract two polynomials.

    Args:
        first (Sequence[Fraction]): The coefficients of one, highest power first.
        second (Sequence[Fraction]): The coefficients of the other.

    Returns:
        list[Fraction]: ``first - second`` without leading zeros; empty for zero.
    """
    size = max(len(first), len(second))
    padded = [[Fraction(0)] * (size - len(part)) + list(part) for part in (first, second)]
    return _trimmed([a - b for a, b in zip(*padded, strict=True)])


def _trimmed(exact: list[Fraction]) -> list[Fraction]:
    """Remove the leading zeros of a polynomial.

    Args:
        exact (list[Fraction]): The coefficients, highest power first.

    Returns:
        list[Fraction]: The coefficients from the first that is not zero; empty for zero.
    """
    lead = next((index for index, value in enumerate(exact) if value), len(exact))
    return exact[lead:]


def _divided(
    dividend: Sequence[Fraction], divisor: Sequence[Fraction]
) -> tuple[list[Fraction], list[Fraction]]:
    """Divide two polynomials.

    Args:
        dividend (Sequence[Fraction]): The coefficients, highest power first.
        divisor (Sequence[Fraction]): The coefficients, the first not zero.

    Returns:
        tuple[list[Fraction], list[Fraction]]: The quotient and the remainder, the remainder
            without leading zeros.
    """
    rest, quotient = list(dividend), list[Fraction]()
    while len(rest) >= len(divisor):
        share = rest[0] / divisor[0]
        quotient.append(share)
        for index, value in enumerate(divisor):
            rest[index] -= share * value
        del rest[0]
    return quotient, _trimmed(rest)


def _common_divisor(first: Sequence[Fraction], second: Sequence[Fraction]) -> list[Fraction]:
    """Find the greatest common divisor of two polynomials (Euclid).

    Args:
        first (Sequence[Fraction]): The coefficients of one, highest power first, not zero.
        second (Sequence[Fraction]): The coefficients of the other; empty for zero.

    Returns:
        list[Fraction]: The divisor with a first coefficient of 1; ``[1]`` if there is none.
    """
    larger, smaller = list(first), list(second)
    while smaller:
        smaller = [value / smaller[0] for value in smaller]
        larger, smaller = smaller, _divided(larger, smaller)[1]
    return [value / larger[0] for value in larger]


def _scaled(values: Sequence[float]) -> tuple[list[float], int]:
    r"""Scale the variable by a power of two so that the polynomial is monic and at most 1.

    With :math:`x = 2^e t` the coefficient of :math:`t^{n-k}` is :math:`c_k / (c_0 2^{ek})`. The
    scaling is exact but for the one division, and no later step can overflow.

    Args:
        values (Sequence[float]): Finite coefficients, the first and the last not zero.

    Returns:
        tuple[list[float], int]: The scaled coefficients, the first one 1, and :math:`e`.

    Raises:
        PolynomialError: A coefficient other than zero would become zero.
    """
    parts = [math.frexp(value) for value in values]
    lead, shift = parts[0]
    logs = [
        (math.log2(abs(part / lead)) + power - shift) / index
        for index, (part, power) in enumerate(parts)
        if index and part != 0.0
    ]
    exponent = math.ceil(max(logs, default=0.0))
    scaled = [
        math.ldexp(part / lead, power - shift - exponent * index)
        for index, (part, power) in enumerate(parts)
    ]
    if any(new == 0.0 and old != 0.0 for new, old in zip(scaled, values, strict=True)):
        raise PolynomialError(LOST_PROBLEM, LOST_STEP)
    return scaled, exponent


def _unscaled(root: complex, exponent: int) -> complex:
    """Return a root in the original variable, :math:`2^e t`.

    Args:
        root (complex): The root of the scaled polynomial.
        exponent (int): The exponent of `_scaled`.

    Returns:
        complex: The root; a zero part is a positive zero.

    Raises:
        PolynomialError: The root exceeds the largest float or falls below the smallest.
    """
    try:
        value = complex(math.ldexp(root.real, exponent), math.ldexp(root.imag, exponent))
    except OverflowError as error:
        raise PolynomialError(LOST_PROBLEM, LOST_STEP) from error
    if not value:
        raise PolynomialError(LOST_PROBLEM, LOST_STEP)
    return value + 0j


def _grouped(
    coefficients: Sequence[float],
    members: npt.NDArray[np.complex128],
    others: npt.NDArray[np.complex128],
) -> list[tuple[complex, int]]:
    """Reduce computed roots to distinct roots with their multiplicities.

    A group is one repeated root only if its members are also the computed roots nearest to that
    root. Without this rule a group whose refined centre lands on a repeated root next to it would
    be reported as that root a second time, and its own roots would be lost.

    Args:
        coefficients (Sequence[float]): The polynomial, highest power first.
        members (npt.NDArray[np.complex128]): One or more computed roots of it.
        others (npt.NDArray[np.complex128]): All other computed roots of it.

    Returns:
        list[tuple[complex, int]]: Distinct roots and multiplicities, which add up to the number
            of members.
    """
    if members.size == 1:
        return [(complex(members[0]), 1)]
    centre = _refined_centre(coefficients, members)
    nearest = bool(np.abs(members - centre).max() < np.abs(others - centre).min(initial=np.inf))
    if nearest and _is_repeated(coefficients, centre, members.size):
        return [(centre, members.size)]
    parts = _split(members)
    return [
        pair
        for index, part in enumerate(parts)
        for pair in _grouped(
            coefficients, part, np.concatenate((others, *parts[:index], *parts[index + 1 :]))
        )
    ]


def _refined_centre(coefficients: Sequence[float], members: npt.NDArray[np.complex128]) -> complex:
    """Return where a root of multiplicity ``members.size`` would be, if the members are one.

    The mean of the members is refined by Newton steps on the derivative of order
    ``members.size - 1``, which has a simple root there.

    Args:
        coefficients (Sequence[float]): The polynomial, highest power first.
        members (npt.NDArray[np.complex128]): Two or more computed roots.

    Returns:
        complex: The refined centre.
    """
    count = members.size
    centre = complex(math.fsum(members.real) / count, math.fsum(members.imag) / count)
    for _ in range(NEWTON_STEPS):
        taylor, _sizes = _taylor(coefficients, centre, count)
        if not taylor[count]:
            break
        centre -= taylor[count - 1] / (count * taylor[count])
    return centre


def _is_repeated(coefficients: Sequence[float], centre: complex, count: int) -> bool:
    """Tell whether a polynomial has a root of a given multiplicity, up to rounding.

    Args:
        coefficients (Sequence[float]): The polynomial, highest power first.
        centre (complex): The place of the root.
        count (int): The multiplicity.

    Returns:
        bool: True if the Taylor coefficients at ``centre`` below order ``count`` are rounding.
    """
    taylor, sizes = _taylor(coefficients, centre, count)
    rtol = (len(coefficients) - 1) * EPS
    return all(
        abs(term) <= rtol * size for term, size in zip(taylor[:count], sizes[:count], strict=True)
    )


def _taylor(
    coefficients: Sequence[float], centre: complex, order: int
) -> tuple[list[complex], list[float]]:
    """Expand a polynomial about a point (repeated Horner scheme).

    Args:
        coefficients (Sequence[float]): The polynomial, highest power first.
        centre (complex): The point.
        order (int): The highest order wanted.

    Returns:
        tuple[list[complex], list[float]]: The Taylor coefficients of order 0 to ``order``, and
            for each the sum of the magnitudes of its terms, the scale of its rounding.
    """
    taylor, sizes = [0j] * (order + 1), [0.0] * (order + 1)
    radius = abs(centre)
    for coefficient in coefficients:
        for k in range(order, 0, -1):
            taylor[k] = taylor[k] * centre + taylor[k - 1]
            sizes[k] = sizes[k] * radius + sizes[k - 1]
        taylor[0] = taylor[0] * centre + coefficient
        sizes[0] = sizes[0] * radius + abs(coefficient)
    return taylor, sizes


def _split(members: npt.NDArray[np.complex128]) -> list[npt.NDArray[np.complex128]]:
    """Split points at their widest gap: the single-linkage groups just below that distance.

    The points are visited nearest first (Prim's minimum spanning tree), so a group is left only
    when it is complete and every step as wide as the widest one starts a new group. Equally wide
    gaps split together, which keeps complex conjugates alike.

    Args:
        members (npt.NDArray[np.complex128]): Two or more points.

    Returns:
        list[npt.NDArray[np.complex128]]: Two or more groups.
    """
    order, steps = [0], [0.0]
    distance = {index: abs(member - members[0]) for index, member in enumerate(members) if index}
    while distance:
        nearest = min(distance, key=distance.__getitem__)
        steps.append(float(distance.pop(nearest)))
        order.append(nearest)
        distance = {
            index: min(known, abs(members[index] - members[nearest]))
            for index, known in distance.items()
        }
    cuts = np.flatnonzero(np.array(steps[1:]) >= max(steps)) + 1
    return np.split(members[order], cuts)
