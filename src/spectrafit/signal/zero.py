r"""The one scale-aware zero test: a computed quantity is zero when it is rounding of its scale.

A quantity that is computed from data, such as a residual sum of squares, a noise floor or a
cross product, is almost never exactly ``0.0`` when the true value is zero: it carries the
rounding of the numbers it came from. ``x == 0.0`` then decides by the binary representation of
the input (a grid built as ``0.1 * k`` against one built as ``1.0 * k``), not by the data. The
zero tests of the fit, the prepare steps and the correlation lens ask this module
instead, so they cannot drift apart. They share the rule below, not one floor: each
caller names its scale, and two callers of the same test can pass different scales (see
`is_zero_residual`).

The rule, for a value :math:`v`, a scale :math:`s \ge 0` and a relative tolerance
:math:`\rho`:

.. math::

    v \text{ is zero} \iff |v| \le \rho \, s

The scale is the size of the numbers whose rounding :math:`v` carries; the caller names it,
and each named test below states its own and why:

- `is_zero_residual`: :math:`s = \sum_i y_i^2` over the unmasked points, :math:`\rho =
  \varepsilon` (machine epsilon, :math:`2^{-52}`). A least-squares optimum fixes the residual
  only to a relative :math:`\sqrt{\varepsilon}` of the data, so a root-mean-square residual
  below :math:`\sqrt{\varepsilon}\,\lVert y \rVert` cannot be told from an exact fit:
  :math:`\mathrm{RSS} \le \varepsilon \sum_i y_i^2`. The sum is taken with `math.fsum`, so it
  does not depend on the order of the points. The caller passes :math:`y` in the units of its
  residual: the stationarity check passes :math:`y_i / \sigma_i` with sigma, while T0 and,
  without sigma, T1 and the information criteria pass the unweighted :math:`y`.
- `is_zero_spread`: :math:`s` the lower median of :math:`|y_i|` over the finite points
  (`spread_scale`), :math:`\rho = 16\,\varepsilon`. A spread estimated from first or second
  differences (a scaled MAD) is a median over differences, so the rounding it carries is that
  of values of typical size :math:`M`, at most about :math:`12\,\varepsilon M`: each value is
  within :math:`\varepsilon M / 2` of its true value, a second difference has coefficients
  :math:`(1, -2, 1)`, a deviation from the median is at most twice the error of a difference,
  and the MAD scale is 1.4826. :math:`16\,\varepsilon` lies above that bound and some twelve
  orders of magnitude below the relative noise of any measured spectrum. The largest value is
  not the scale: it is set by the very outlier a deglitch must find (a spike of
  :math:`10^{15}` on noise of 1 would make every floor "rounding"), while the median moves
  only if half of the values are outliers. Where many values are far below the median, the
  scale is too small and the test only comes closer to an exact ``== 0``; it never refuses a
  real noise floor.

An infinite scale (a sum of squares beyond the largest float) bounds nothing: then only an
exact zero is zero (`is_zero`, `zero_flags`), never a finite value.
- `is_zero_cross`: the side of points against a line through :math:`(x_0, y_0)` and
  :math:`(x_1, y_1)`, :math:`d = (x_1 - x_0)(y - y_0) - (y_1 - y_0)(x - x_0)`, with the
  element-wise scale :math:`s = |x_1 - x_0|\,(|y| + |y_0|) + |y_1 - y_0|\,(|x| + |x_0|)`
  (`cross_scale`) and :math:`\rho = 8\,\varepsilon`. A point recorded on the line carries a
  rounding of its own size, :math:`\varepsilon |x|` and :math:`\varepsilon |y|`, not of its
  distance from the vertex, so the scale uses the magnitudes of the coordinates. The two
  differences, the two products and the subtraction add up to about :math:`4\,\varepsilon s`;
  :math:`8\,\varepsilon` keeps a factor two above that. The difference-only scale
  :math:`|x_1 - x_0|\,|y - y_0| + |y_1 - y_0|\,|x - x_0|` is not enough: near a vertex the
  rounding of the point exceeds it by orders of magnitude.
- `zero_flags`: the element-wise rule for arrays, with the scale per element given by the
  caller.
"""

import math
from collections.abc import Collection, Sequence
from typing import Final

import numpy as np
import numpy.typing as npt

type Vector = npt.NDArray[np.float64]
"""A float64 array."""

type Flags = npt.NDArray[np.bool_]
"""A boolean array, one flag per value."""

EPS: Final = float(np.finfo(np.float64).eps)
"""Machine epsilon of float64, :math:`2^{-52}`: the relative tolerance of `is_zero_residual`."""

SPREAD_RTOL: Final = 16.0 * EPS
"""Relative tolerance of `is_zero_spread`: above the rounding of a second-difference MAD."""

CROSS_RTOL: Final = 8.0 * EPS
"""Relative tolerance of `is_zero_cross`: twice the rounding of a two-term cross product."""


def is_zero(value: float, scale: float, rtol: float = EPS) -> bool:
    r"""Tell whether a computed value is zero to rounding: :math:`|v| \le \rho\,s`.

    Args:
        value (float): The computed value.
        scale (float): The size of the numbers the value was computed from, 0 or more.
        rtol (float): The relative tolerance :math:`\rho`.

    Returns:
        bool: True if the value is at most ``rtol * scale`` in magnitude; False for NaN. An
            infinite scale (a sum of squares that overflowed) bounds nothing, so then only an
            exact zero is zero.

    Examples:
        >>> is_zero(1e-20, 1.0), is_zero(1e-3, 1.0), is_zero(0.0, 0.0)
        (True, False, True)
        >>> is_zero(1e303, math.inf), is_zero(0.0, math.inf)
        (False, True)
    """
    if math.isinf(scale):
        return value == 0.0
    return abs(value) <= rtol * scale


def residual_scale(y: Sequence[float], masked: Collection[int] = ()) -> float:
    r"""Return the scale of a residual sum of squares: :math:`\sum_i y_i^2` of the kept points.

    Args:
        y (Sequence[float]): The data values.
        masked (Collection[int]): Indices of the points left out of the fit.

    Returns:
        float: The exactly rounded sum of the squares (`math.fsum`), independent of the order;
            infinite if it exceeds the largest float. The squares are non-negative, so a
            partial sum that overflows means the whole sum does, and infinity is its correctly
            rounded value.

    Examples:
        >>> residual_scale((3.0, 4.0)), residual_scale((3.0, 4.0), masked=(1,))
        (25.0, 9.0)
        >>> residual_scale((1.1e154,) * 21)
        inf
    """
    values = np.asarray(y, dtype=np.float64)
    kept = values[np.isin(np.arange(values.size), tuple(masked), invert=True)]
    with np.errstate(over="ignore"):  # a square beyond the largest float is inf, as in Python
        squares = kept * kept
    try:
        return math.fsum(squares)
    except OverflowError:
        return math.inf


def is_zero_residual(rss: float, y: Sequence[float], masked: Collection[int] = ()) -> bool:
    r"""Tell whether a residual sum of squares is rounding: at most `EPS` times `residual_scale`.

    Args:
        rss (float): The residual sum of squares at the endpoint.
        y (Sequence[float]): The data values.
        masked (Collection[int]): Indices of the points left out of the fit; they are left out
            of the scale too.

    Returns:
        bool: True if the residual is zero to rounding.

    Examples:
        >>> is_zero_residual(1e-20, (3.0, 4.0)), is_zero_residual(1e-3, (3.0, 4.0))
        (True, False)
    """
    return is_zero(rss, residual_scale(y, masked))


def spread_scale(values: Vector) -> float:
    r"""Return the scale of a spread estimated from differences: the median of :math:`|y_i|`.

    The median, not the largest value: the spread is a median over differences, so the rounding
    it carries is that of values of typical size, and one outlier (the spike a deglitch must
    find) cannot set the scale; half of the values would have to be outliers to move it. It is
    the lower median, one of the magnitudes itself, so it cannot overflow as the mean of the
    two middle magnitudes of an even count can.

    Args:
        values (Vector): The values the spread was estimated from.

    Returns:
        float: The lower median magnitude of the finite values (the
            :math:`\lceil n/2 \rceil`-th smallest of :math:`n`); 0.0 if no value is finite.

    Examples:
        >>> import numpy as np
        >>> spread_scale(np.array([1.0, -3.0, 2.0, 1e30, np.nan, np.inf]))
        2.0
    """
    magnitudes = np.abs(values[np.isfinite(values)])
    if not magnitudes.size:
        return 0.0
    middle = (magnitudes.size - 1) // 2
    return float(np.partition(magnitudes, middle)[middle])


def is_zero_spread(spread: float, values: Vector) -> bool:
    r"""Tell whether a noise floor is rounding: at most `SPREAD_RTOL` of `spread_scale`.

    Args:
        spread (float): The spread, e.g. a scaled MAD of first or second differences.
        values (Vector): The values it was estimated from.

    Returns:
        bool: True if the spread is zero to rounding.

    Examples:
        >>> import numpy as np
        >>> ramp = np.linspace(0.0, 3.3, 200)
        >>> is_zero_spread(1.16e-16, ramp), is_zero_spread(1e-3, ramp)
        (True, False)
    """
    return is_zero(spread, spread_scale(values), SPREAD_RTOL)


def cross_scale(
    start: tuple[float, float],
    end: tuple[float, float],
    x: Vector,
    y: Vector,
) -> Vector:
    r"""Return the rounding scale of the side of points against a line, one per point.

    :math:`s = |x_1 - x_0|\,(|y| + |y_0|) + |y_1 - y_0|\,(|x| + |x_0|)`, the size of the
    numbers whose rounding the side :math:`(x_1 - x_0)(y - y_0) - (y_1 - y_0)(x - x_0)` carries.

    Args:
        start (tuple[float, float]): The first point of the line, :math:`(x_0, y_0)`.
        end (tuple[float, float]): The second point of the line, :math:`(x_1, y_1)`.
        x (Vector): The x of each point.
        y (Vector): The y of each point.

    Returns:
        Vector: The scale of each point's side, 0 or more.

    Examples:
        >>> import numpy as np
        >>> cross_scale((0.0, 0.0), (1.0, 2.0), np.array([1.0]), np.array([-3.0]))
        array([5.])
    """
    (x0, y0), (x1, y1) = start, end
    return abs(x1 - x0) * (np.abs(y) + abs(y0)) + abs(y1 - y0) * (np.abs(x) + abs(x0))


def is_zero_cross(
    side: Vector,
    start: tuple[float, float],
    end: tuple[float, float],
    x: Vector,
    y: Vector,
) -> Flags:
    r"""Tell which points lie on a line to rounding: :math:`|d| \le 8\varepsilon\,s` per point.

    Args:
        side (Vector): The side of each point,
            :math:`(x_1 - x_0)(y - y_0) - (y_1 - y_0)(x - x_0)` as the caller computed it.
        start (tuple[float, float]): The first point of the line, :math:`(x_0, y_0)`.
        end (tuple[float, float]): The second point of the line, :math:`(x_1, y_1)`.
        x (Vector): The x of each point.
        y (Vector): The y of each point.

    Returns:
        Flags: True where the side is zero to rounding; False at NaN.

    Examples:
        >>> import numpy as np
        >>> x, y = np.array([0.1 + 0.6 * 0.3, 0.5]), np.array([0.2 + 0.7 * 0.3, 0.9])
        >>> side = 0.6 * (y - 0.2) - 0.7 * (x - 0.1)
        >>> is_zero_cross(side, (0.1, 0.2), (0.7, 0.9), x, y)
        array([ True, False])
    """
    return zero_flags(side, cross_scale(start, end, x, y), CROSS_RTOL)


def zero_flags(values: Vector, scales: Vector, rtol: float = EPS) -> Flags:
    r"""Tell element by element whether computed values are zero to rounding of their scales.

    Args:
        values (Vector): The computed values.
        scales (Vector): The scale of each value, 0 or more; broadcast.
        rtol (float): The relative tolerance :math:`\rho`.

    Returns:
        Flags: True where :math:`|v_i| \le \rho\,s_i`; False at NaN. Where
            the scale is infinite (it overflowed) only an exact zero is zero, as in `is_zero`.

    Examples:
        >>> import numpy as np
        >>> zero_flags(np.array([1e-17, 1e-3, np.nan]), np.array([1.0, 1.0, 1.0]))
        array([ True, False, False])
        >>> zero_flags(np.array([1e300, 0.0]), np.array([np.inf, np.inf]))
        array([False,  True])
    """
    bounded = np.abs(values) <= rtol * scales
    return np.where(np.isinf(scales), values == 0.0, bounded)
