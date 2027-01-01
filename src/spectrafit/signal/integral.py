r"""Sum and integral of sampled data over a range, with the uncertainty of each.

Both functions are one weighted sum of the samples, :math:`R = \sum_i w_i y_i`, so the
uncertainty follows from the same weights:

.. math::

    \sigma_R = \sqrt{\sum_i w_i^2 \sigma_i^2}

- `integral_over_range` is the trapezoid rule on the data's own grid, uniform or not. A range end
  between two samples takes the value on the straight line between them, so the weight of an end
  is shared by the two samples around it. The rule is exact for a constant and a straight line.
- `sum_over_range` gives every sample in the closed range the weight 1. It does not depend on the
  spacing of the samples, so it is no integral.

The range is a closed interval ``lo <= x <= hi`` in axis units and has to lie within the axis: the
data say nothing about the outside, so nothing is extrapolated. An ascending and a descending axis
give the same result. A sample that takes part and is not finite (a masked point of a stored
signal) is refused, not skipped: skipping it would change a sum without a word and would draw a
straight line through the gap of an integral. Whoever wants that drops the point first.

The uncertainties count as independent. After a step that mixes neighbouring points (smoothing,
interpolation) they are not, and the formula above is then not the uncertainty of the result.
"""

import math
from collections.abc import Sequence
from typing import Final

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.errors import SpectraFitError
from spectrafit.signal._coords import CoordinateError, bracket, within

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

MAX_EXPONENT: Final = 1023
"""The largest power of two a float holds."""


class RangeDataError(SpectraFitError, ValueError):
    """The samples of a range cannot be added up: wrong length, not finite, or too large."""


class RangeResult(BaseModel):
    """A sum or an integral over a range.

    Attributes:
        value (float): The sum in value units, or the integral in value units times axis units.
        sigma (float | None): The standard uncertainty of ``value`` in the same units; None
            without uncertainties of the data.
        n_points (int): Number of samples that take part, those on either side of a range end
            between two samples included. It is 0 where no sample does: a sum over a range
            between two samples, or an integral over a range of no width.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float = Field(allow_inf_nan=False)
    sigma: float | None = Field(ge=0.0, allow_inf_nan=False)
    n_points: int = Field(ge=0)


def integral_over_range(
    x: Vector, y: Vector, lo: float, hi: float, sigma: Vector | None = None
) -> RangeResult:
    """Integrate sampled data from ``lo`` to ``hi`` with the trapezoid rule.

    Args:
        x (Vector): The axis, strictly monotonic and finite, uniform or not.
        y (Vector): One value per axis point.
        lo (float): Lower range end in axis units, within the axis.
        hi (float): Upper range end in axis units, within the axis and not below ``lo``.
        sigma (Vector | None): The independent standard uncertainty of each value, or None.

    Returns:
        RangeResult: The integral and its uncertainty.

    Raises:
        CoordinateError: The range is not finite, is reversed, or reaches outside the axis.
        AxisError: The axis is not finite or not strictly monotonic, or has under two points.
        RangeDataError: An array argument is or contains a masked array, the lengths differ, a
            sample that takes part is not finite or has a
            negative uncertainty, or the result exceeds the largest float.

    Examples:
        >>> x, y = np.array([0.0, 1.0, 3.0]), np.array([0.0, 2.0, 6.0])
        >>> integral_over_range(x, y, 0.5, 2.0).value
        3.75
        >>> integral_over_range(x, y, 0.0, 3.0, sigma=np.array([0.0, 2.0, 0.0])).sigma
        3.0
    """  # noqa: DOC502  # raised by _inside and _weighted_sum
    _refuse_masks(x, y, sigma)
    inside = _inside(x, lo, hi)
    scale = math.ldexp(1.0, min(math.frexp(hi - lo)[1], MAX_EXPONENT))
    return _weighted_sum(_trapezoid_weights(x, inside, lo, hi, scale), y, sigma, scale)


def sum_over_range(
    x: Vector, y: Vector, lo: float, hi: float, sigma: Vector | None = None
) -> RangeResult:
    """Add up the values of the samples with ``lo <= x <= hi``, both ends included.

    Args:
        x (Vector): The axis, strictly monotonic and finite, uniform or not.
        y (Vector): One value per axis point.
        lo (float): Lower range end in axis units, within the axis.
        hi (float): Upper range end in axis units, within the axis and not below ``lo``.
        sigma (Vector | None): The independent standard uncertainty of each value, or None.

    Returns:
        RangeResult: The sum, bit for bit that of ``numpy.sum`` over the same samples, and its
            uncertainty.

    Raises:
        CoordinateError: The range is not finite, is reversed, or reaches outside the axis.
        AxisError: The axis is not finite or not strictly monotonic, or has under two points.
        RangeDataError: An array argument is or contains a masked array, the lengths differ, a
            sample that takes part is not finite or has a
            negative uncertainty, or the result exceeds the largest float.

    Examples:
        >>> x, y = np.array([0.0, 1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0, 8.0])
        >>> sum_over_range(x, y, 1.0, 2.0, sigma=np.array([1.0, 3.0, 4.0, 1.0]))
        RangeResult(value=6.0, sigma=5.0, n_points=2)
    """  # noqa: DOC502  # raised by _inside and _weighted_sum
    _refuse_masks(x, y, sigma)
    return _weighted_sum(_inside(x, lo, hi).astype(np.float64), y, sigma)


def _holds_a_mask(values: object) -> bool:
    """Tell whether an argument or anything nested in a list or tuple of it is masked.

    ``np.asarray`` drops the mask of a masked array without a word, so the masked point would
    count as data.

    Args:
        values (object): An array argument or an entry of one.

    Returns:
        bool: True also for a masked array in which no value is masked, and for ``np.ma.masked``.
    """
    if isinstance(values, np.ma.MaskedArray):
        return True
    if isinstance(values, Sequence) and not isinstance(values, str | bytes):
        return any(_holds_a_mask(item) for item in values)
    return False


def _refuse_masks(x: Vector, y: Vector, sigma: Vector | None) -> None:
    """Refuse a masked array in any array argument, also as an entry of a list.

    Args:
        x (Vector): The axis.
        y (Vector): The values.
        sigma (Vector | None): The uncertainties, or None.

    Raises:
        RangeDataError: An argument is or contains a masked array.
    """
    for name, data in (("x", x), ("y", y), ("sigma", sigma)):
        if _holds_a_mask(data):
            problem = f"{name} is or contains a masked array, and its mask would be lost"
            raise RangeDataError(problem, "cut the masked points from x, y and sigma together")


def _inside(x: Vector, lo: float, hi: float) -> npt.NDArray[np.bool_]:
    """Mark the samples in a closed range that lies within the axis.

    Args:
        x (Vector): The axis.
        lo (float): Lower range end.
        hi (float): Upper range end.

    Returns:
        npt.NDArray[np.bool_]: True where ``lo <= x <= hi``.

    Raises:
        CoordinateError: The range is not finite, is reversed, or reaches outside the axis.
        RangeDataError: The axis is wider than the largest float.
    """
    with np.errstate(over="ignore"):  # the steps of an axis wider than the largest float
        inside = within(x, lo, hi)
    first, last = float(x.min()), float(x.max())
    if lo < first or hi > last:
        problem = f"the range [{lo:g}, {hi:g}] reaches outside the data [{first:g}, {last:g}]"
        raise CoordinateError(problem, "choose a range within the data; nothing is extrapolated")
    if math.isinf(last - first):
        problem = "the axis is wider than the largest float"
        raise RangeDataError(problem, "scale the axis down, for example to a larger unit")
    return inside


def _trapezoid_weights(
    x: Vector, inside: npt.NDArray[np.bool_], lo: float, hi: float, scale: float
) -> Vector:
    """Return the weight of every sample in the trapezoid rule, divided by ``scale``.

    The nodes of the rule are the two range ends and the samples strictly between them. A node
    weighs half the distance between its neighbours; the weight of an end goes to the two
    samples around it by linear interpolation. The scale is the power of two above the width of
    the range: the division is exact, and the weights add up to at most 1 (2 for a range wider
    than 2^1023), so a product with a value does not overflow or vanish before the sum.

    Args:
        x (Vector): The axis.
        inside (npt.NDArray[np.bool_]): The samples in the closed range.
        lo (float): Lower range end, within the axis.
        hi (float): Upper range end, within the axis.
        scale (float): The divisor of every weight, a power of two.

    Returns:
        Vector: One weight per sample, 0 for a sample that takes no part; all 0 for a range of
            no width.
    """
    weights = np.zeros(x.size)
    if lo == hi:
        return weights
    between = np.flatnonzero(inside & (x != lo) & (x != hi))
    ends = np.array([lo, hi]) if x[0] < x[-1] else np.array([hi, lo])
    nodes = np.concatenate((ends[:1], x[between], ends[1:]))
    halves = np.abs(np.diff(nodes)) / scale / 2.0
    node_weights = np.append(halves, 0.0) + np.insert(halves, 0, 0.0)
    weights[between] = node_weights[1:-1]
    first = bracket(x, ends)[0]
    for near, far in ((first, first + 1), (first + 1, first)):
        share = (x[far] - ends) / (x[far] - x[near])
        np.add.at(weights, near, share * node_weights[[0, -1]])
    return weights


def _weighted_sum(
    weights: Vector, y: Vector, sigma: Vector | None, scale: float = 1.0
) -> RangeResult:
    """Add up the samples with a non-zero weight and propagate their uncertainties.

    Args:
        weights (Vector): The weight of each sample.
        y (Vector): The values.
        sigma (Vector | None): The uncertainties, or None.
        scale (float): A factor of every weight, applied to the sum and its uncertainty.

    Returns:
        RangeResult: The weighted sum.

    Raises:
        RangeDataError: The lengths differ, a sample that takes part is not finite or has a
            negative uncertainty, or the result exceeds the largest float.
    """
    used = np.flatnonzero(weights)
    for name, data in (("values", y), ("sigma", sigma)):
        if data is None:
            continue
        if data.shape != weights.shape:
            problem = f"{name} has shape {data.shape}, the axis {weights.shape}"
            raise RangeDataError(problem, "pass one entry per axis point")
        bad = ~np.isfinite(data[used]) | ((data[used] < 0.0) & (name == "sigma"))
        if bad.any():
            need = "finite" if name == "values" else "finite and zero or more"
            problem = f"{name} is not {need} at index {int(used[bad][0])}, inside the range"
            raise RangeDataError(problem, "choose another range, or drop the point from the data")
    with np.errstate(over="ignore", invalid="ignore"):
        value = scale * float(np.sum(weights[used] * y[used]))
        spread = None if sigma is None else scale * math.hypot(*(weights[used] * sigma[used]))
    if not (math.isfinite(value) and math.isfinite(spread or 0.0)):
        problem = "the result over the range exceeds the largest float"
        raise RangeDataError(problem, "scale the values down, for example to a larger unit")
    return RangeResult(value=value, sigma=spread, n_points=int(used.size))
