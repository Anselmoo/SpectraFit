"""The one coordinate module: axis uniformity and coordinate to index.

Two rules everything else relies on:

1. Uniformity. An axis is uniform when the mean absolute deviation of its steps, relative to
   the mean step, is below `UNIFORM_RTOL`. The test reads every step: the monotonicity check
   needs the full ``diff`` anyway, so sampling a few blocks of a long input would save nothing
   and could miss a local jump. Savitzky-Golay smoothing and derivatives and the despike references
   ask `require_uniform` instead of guessing.
2. Index rule. `nearest_index` is the only function that turns a coordinate into an index.
   It returns the point nearest to the value; a value exactly halfway between two points
   goes to the lower array index, in every dimension and on ascending and descending axes
   alike. Rounding ties away from zero is not used on purpose: the rule must not depend on
   the sign of the coordinate. A value outside the axis range is refused, never clamped.

Axes are strictly monotonic and finite; a descending axis is allowed and reported as
``descending``. A test keeps every other module free of ``searchsorted``, ``round``,
``rint`` and ``digitize`` calls.

The same module holds the other index questions of the prepare steps, so none of them asks
it a second way: the points within an x-width window (`window_bounds`), the two points a
target lies between and its weight (`bracket`), whether axes are identical (`identical_axes`),
the uniform grid over several scans (`union_grid`) or between two ends (`uniform_grid`), and
runs of points (`true_runs`, `unmasked_runs`, `mask_array`), and a distance in whole points
(`whole_distance`).
"""

from collections.abc import Sequence
from typing import Final

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.errors import SpectraFitError

UNIFORM_RTOL: Final = 1e-4
"""Relative step deviation below which an axis counts as uniform."""

MIN_POINTS: Final = 2
"""An axis has at least two points; with two it is trivially uniform."""

WINDOW_SLACK: Final = 1e-9
"""Relative slack of a window and of the number of grid steps, so that a window of ten steps on
a grid built as ``0.1 * k`` holds five points each side despite rounding."""

WINDOW_ULPS: Final = 8.0
"""Units in the last place of the largest axis value that a window also allows for."""

MAX_GRID_POINTS: Final = 1_000_000
"""Default cap on the points of a union grid; a finer grid needs a larger cap on purpose."""

_COUNT_LIMIT: Final = 10**18
"""Keeps the count of grid steps a finite integer before it is compared with the cap."""


class AxisError(SpectraFitError, ValueError):
    """An axis is not usable as coordinates: too short, not finite or not strictly monotonic."""


class NonUniformAxisError(SpectraFitError, ValueError):
    """An operation needs a uniform axis and this one is not."""


class CoordinateError(SpectraFitError, ValueError):
    """A coordinate cannot be turned into an index: not finite or outside the axis."""


class GridError(SpectraFitError, ValueError):
    """A target grid cannot be built: a bad step, too few points, or more than the cap."""


class UniformityTest(BaseModel):
    """Result of testing an axis for uniform spacing.

    Attributes:
        n_points (int): Number of axis points, at least two.
        mean_step (float): Mean step, negative for a descending axis.
        rel_dev (float): Mean absolute deviation of the steps divided by ``|mean_step|``.
        rtol (float): The tolerance the test used.
        uniform (bool): ``rel_dev < rtol``.
        descending (bool): The axis decreases.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_points: int = Field(ge=MIN_POINTS)
    mean_step: float
    rel_dev: float = Field(ge=0.0)
    rtol: float = Field(gt=0.0)
    uniform: bool
    descending: bool


def check_axis(x: npt.NDArray[np.float64], name: str = "axis") -> npt.NDArray[np.float64]:
    """Check that an axis is 1-D, finite, has two or more points and is strictly monotonic.

    Args:
        x (npt.NDArray[np.float64]): The axis values.
        name (str): The axis name, used in messages.

    Returns:
        npt.NDArray[np.float64]: The steps ``diff(x)``.

    Raises:
        AxisError: The axis is not 1-D, too short, not finite, or not strictly monotonic;
            the message names the first offending index.
    """
    if x.ndim != 1 or x.size < MIN_POINTS:
        problem = f"{name} needs at least {MIN_POINTS} points in one dimension, got shape {x.shape}"
        raise AxisError(problem, "pass a 1-D axis with two or more points")
    finite = np.isfinite(x)
    if not finite.all():
        first = int(np.flatnonzero(~finite)[0])
        problem = f"{name} is not finite at index {first}"
        raise AxisError(problem, "mask or drop non-finite axis points before using the axis")
    steps = np.diff(x)
    sign = np.sign(steps[0])
    bad = np.flatnonzero(np.sign(steps) != sign) if sign != 0 else np.array([0])
    if bad.size:
        first = int(bad[0]) + 1
        problem = f"{name} is not strictly monotonic: it turns or repeats at index {first}"
        raise AxisError(problem, "sort the axis (and its values) or remove repeated points")
    return steps


def check_uniform(
    x: npt.NDArray[np.float64], name: str = "axis", *, rtol: float = UNIFORM_RTOL
) -> UniformityTest:
    """Test whether an axis is uniformly spaced.

    Args:
        x (npt.NDArray[np.float64]): The axis values, strictly monotonic and finite.
        name (str): The axis name, used in messages.
        rtol (float): Tolerance on the relative mean absolute step deviation; positive.

    Returns:
        UniformityTest: The mean step, the relative deviation and the verdict.

    Raises:
        AxisError: As `check_axis`.

    Examples:
        >>> check_uniform(np.array([0.0, 0.1, 0.2, 0.3])).uniform
        True
        >>> check_uniform(np.array([0.0, 0.1, 0.3])).uniform
        False
    """  # noqa: DOC502  # raised by check_axis
    steps = check_axis(x, name)
    mean_step = float(steps.mean())
    rel_dev = float(np.abs(steps - mean_step).mean() / abs(mean_step))
    return UniformityTest(
        n_points=int(x.size),
        mean_step=mean_step,
        rel_dev=rel_dev,
        rtol=rtol,
        uniform=rel_dev < rtol,
        descending=mean_step < 0.0,
    )


def require_uniform(
    x: npt.NDArray[np.float64], name: str = "axis", *, rtol: float = UNIFORM_RTOL
) -> UniformityTest:
    """Return the uniformity test of an axis, or refuse a non-uniform one.

    Args:
        x (npt.NDArray[np.float64]): The axis values.
        name (str): The axis name, used in messages.
        rtol (float): Tolerance, as in `check_uniform`.

    Returns:
        UniformityTest: The passing test; its ``mean_step`` is the step to use.

    Raises:
        NonUniformAxisError: The relative step deviation is ``rtol`` or more.
        AxisError: As `check_axis`.
    """  # noqa: DOC502  # AxisError is raised by check_axis
    test = check_uniform(x, name, rtol=rtol)
    if not test.uniform:
        problem = (
            f"{name} is not uniform: its steps deviate by {test.rel_dev:.3g} of the mean step "
            f"(tolerance {rtol:g})"
        )
        raise NonUniformAxisError(problem, "regrid onto a uniform axis first (prep regrid)")
    return test


def nearest_index(x: npt.NDArray[np.float64], value: float, name: str = "axis") -> int:
    """Turn a coordinate into the index of the nearest axis point; ties go to the lower index.

    Args:
        x (npt.NDArray[np.float64]): The axis values, strictly monotonic and finite.
        value (float): The coordinate, finite and within ``[min(x), max(x)]``.
        name (str): The axis name, used in messages.

    Returns:
        int: The index of the nearest point; of two equally near points, the lower index.

    Raises:
        CoordinateError: The value is not finite or lies outside the axis.
        AxisError: As `check_axis`.

    Examples:
        >>> axis = np.array([0.0, 1.0, 2.0])
        >>> nearest_index(axis, 0.5), nearest_index(axis, 1.5), nearest_index(axis, 1.6)
        (0, 1, 2)
        >>> nearest_index(axis[::-1].copy(), 0.5)  # descending: 1.0 and 0.0 tie, lower index
        1
    """  # noqa: DOC502  # AxisError is raised by check_axis
    steps = check_axis(x, name)
    if not np.isfinite(value):
        problem = f"the coordinate on {name} is not finite"
        raise CoordinateError(problem, "pass a finite coordinate")
    lo, hi = (float(x[-1]), float(x[0])) if steps[0] < 0 else (float(x[0]), float(x[-1]))
    if not lo <= value <= hi:
        problem = f"{value:g} lies outside {name} [{lo:g}, {hi:g}]"
        raise CoordinateError(problem, f"pass a coordinate within [{lo:g}, {hi:g}]")
    ascending = x if steps[0] > 0 else -x
    target = value if steps[0] > 0 else -value
    upper = int(np.searchsorted(ascending, target, side="left"))
    if upper == 0:
        return 0
    lower = upper - 1
    return upper if ascending[upper] - target < target - ascending[lower] else lower


def nearest_indices(
    axes: Sequence[npt.NDArray[np.float64]],
    values: Sequence[float],
    names: Sequence[str] | None = None,
) -> tuple[int, ...]:
    """Apply `nearest_index` in every dimension of a grid: the same rule as in 1-D.

    Args:
        axes (Sequence[npt.NDArray[np.float64]]): One axis per dimension.
        values (Sequence[float]): One coordinate per dimension.
        names (Sequence[str] | None): Axis names for messages; ``axis 0``, ``axis 1``, ...
            by default.

    Returns:
        tuple[int, ...]: One index per dimension.

    Raises:
        CoordinateError: The numbers of axes, values and names differ, or as `nearest_index`.

    Examples:
        >>> grid = (np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0]))
        >>> nearest_indices(grid, (0.5, 1.5))
        (0, 1)
    """
    labels = tuple(names) if names is not None else tuple(f"axis {i}" for i in range(len(axes)))
    if not len(axes) == len(values) == len(labels):
        problem = f"{len(axes)} axes, {len(values)} coordinates and {len(labels)} names differ"
        raise CoordinateError(problem, "pass one coordinate and one name per axis")
    return tuple(
        nearest_index(axis, value, label)
        for axis, value, label in zip(axes, values, labels, strict=True)
    )


def within(
    x: npt.NDArray[np.float64], lo: float, hi: float, name: str = "axis"
) -> npt.NDArray[np.bool_]:
    """Mark the axis points inside a closed range, both ends included.

    Args:
        x (npt.NDArray[np.float64]): The axis values, strictly monotonic and finite.
        lo (float): Lower end, finite.
        hi (float): Upper end, finite and not below ``lo``.
        name (str): The axis name, used in messages.

    Returns:
        npt.NDArray[np.bool_]: True where ``lo <= x <= hi``.

    Raises:
        CoordinateError: An end is not finite, or ``hi < lo``.
        AxisError: As `check_axis`.

    Examples:
        >>> within(np.array([0.0, 1.0, 2.0, 3.0]), 1.0, 2.0).tolist()
        [False, True, True, False]
    """  # noqa: DOC502  # AxisError is raised by check_axis
    check_axis(x, name)
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi < lo:
        problem = f"[{lo:g}, {hi:g}] is not a finite range on {name}"
        raise CoordinateError(problem, "pass finite ends with lo <= hi")
    return (x >= lo) & (x <= hi)


def whole_distance(points: float) -> int:
    """Turn a distance along an axis, given in points, into a whole number of points.

    Args:
        points (float): The distance as a number of points, finite and not below 0. The
            caller checks this; a negative number is not refused and gives 1.

    Returns:
        int: The nearest whole number, a half going to the even one, and at least 1.

    Raises:
        ValueError: The number is NaN.
        OverflowError: The number is infinite.

    Examples:
        >>> whole_distance(3.6), whole_distance(0.2)
        (4, 1)
    """  # noqa: DOC502  # both are raised by round
    return max(1, round(points))


def _is_descending(steps: npt.NDArray[np.float64]) -> bool:
    """Tell whether an axis with these steps decreases.

    Args:
        steps (npt.NDArray[np.float64]): ``diff`` of a strictly monotonic axis, as `check_axis`
            returns it.

    Returns:
        bool: True if the axis decreases; every step has the same sign and none is zero.
    """
    return bool(steps[0] < 0.0)


def window_bounds(
    x: npt.NDArray[np.float64], width: float, name: str = "axis"
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Find, for every point, the points within half a width of it on the axis.

    The window of point ``i`` is the closed range ``[x[i] - width / 2, x[i] + width / 2]``,
    both ends included, widened by `WINDOW_SLACK` of the width and a few units of rounding
    of ``x``, so that the end points of a window of whole steps are in it. It works on
    non-uniform and descending axes alike, and always holds point ``i`` itself.

    Args:
        x (npt.NDArray[np.float64]): The axis values, strictly monotonic and finite.
        width (float): Full width of the window in axis units, finite and positive.
        name (str): The axis name, used in messages.

    Returns:
        tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]: ``(lo, hi)``, so that point ``i``
            has the neighbours ``lo[i]`` up to but not including ``hi[i]``.

    Raises:
        CoordinateError: The width is not finite and positive.
        AxisError: As `check_axis`.

    Examples:
        >>> lo, hi = window_bounds(np.array([0.0, 1.0, 2.0, 3.0]), 2.0)
        >>> lo.tolist(), hi.tolist()
        ([0, 0, 1, 2], [2, 3, 4, 4])
    """  # noqa: DOC502  # AxisError is raised by check_axis
    steps = check_axis(x, name)
    if not (np.isfinite(width) and width > 0.0):
        problem = f"a window width of {width:g} on {name} is not finite and positive"
        raise CoordinateError(problem, "pass a positive finite width in axis units")
    ascending = -x if _is_descending(steps) else x
    reach = (
        width / 2.0
        + WINDOW_SLACK * width
        + WINDOW_ULPS * np.finfo(np.float64).eps * np.abs(x).max()
    )
    lower = np.searchsorted(ascending, ascending - reach)
    upper = np.searchsorted(ascending, ascending + reach, side="right")
    return lower.astype(np.intp), upper.astype(np.intp)


def bracket(
    x: npt.NDArray[np.float64], targets: npt.NDArray[np.float64], name: str = "axis"
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.float64]]:
    """Find the two axis points each target lies between, and its linear weight.

    For target ``t`` the result ``(j, w)`` gives ``y(t) = y[j] * (1 - w) + y[j + 1] * w``.
    A target on a point gets ``w = 0`` (the last point: ``j`` is the one before it and
    ``w = 1``). A target outside the axis is refused, never clamped, so interpolation
    cannot extrapolate.

    Args:
        x (npt.NDArray[np.float64]): The axis values, strictly monotonic and finite.
        targets (npt.NDArray[np.float64]): The coordinates, finite and within the axis.
        name (str): The axis name, used in messages.

    Returns:
        tuple[npt.NDArray[np.intp], npt.NDArray[np.float64]]: The lower index ``j`` in
            ``0 .. n - 2`` and the weight ``w`` in ``[0, 1]`` of each target.

    Raises:
        CoordinateError: A target is not finite or lies outside the axis.
        AxisError: As `check_axis`.

    Examples:
        >>> j, w = bracket(np.array([0.0, 1.0, 3.0]), np.array([0.5, 3.0]))
        >>> j.tolist(), w.tolist()
        ([0, 1], [0.5, 1.0])
    """  # noqa: DOC502  # AxisError is raised by check_axis
    steps = check_axis(x, name)
    descending = _is_descending(steps)
    unusable = ~np.isfinite(targets)
    if unusable.any():
        first = int(np.flatnonzero(unusable)[0])
        problem = f"the target at index {first} on {name} is not finite"
        raise CoordinateError(problem, "pass finite targets")
    lo, hi = (float(x[-1]), float(x[0])) if descending else (float(x[0]), float(x[-1]))
    outside = (targets < lo) | (targets > hi)
    if outside.any():
        first = int(np.flatnonzero(outside)[0])
        count = int(outside.sum())
        subject = "1 target lies" if count == 1 else f"{count} targets lie"
        problem = (
            f"{subject} outside {name} [{lo:g}, {hi:g}], "
            f"the first is {targets[first]:g} at index {first}"
        )
        raise CoordinateError(
            problem, "ask for targets inside the axis; interpolation never extrapolates"
        )
    ascending = -x if descending else x
    wanted = -targets if descending else targets
    lower = np.minimum(np.searchsorted(ascending, wanted, side="right") - 1, x.size - 2)
    # a target between two points gives a quotient of two same-signed steps, within [0, 1]
    weight = (targets - x[lower]) / (x[lower + 1] - x[lower])
    return lower.astype(np.intp), weight


def identical_axes(first: npt.NDArray[np.float64], second: npt.NDArray[np.float64]) -> bool:
    """Tell whether two axes are the same grid, bit for bit.

    Args:
        first (npt.NDArray[np.float64]): One axis.
        second (npt.NDArray[np.float64]): Another axis.

    Returns:
        bool: True if both have the same length and every value is equal.

    Examples:
        >>> identical_axes(np.array([0.0, 0.1]), np.array([0.0, 0.1]))
        True
        >>> identical_axes(np.array([0.0, 0.1]), np.array([0.0, 0.1, 0.2]))
        False
    """
    return first.shape == second.shape and bool(np.array_equal(first, second))


def union_grid(
    axes: Sequence[npt.NDArray[np.float64]],
    step: float | None = None,
    max_points: int = MAX_GRID_POINTS,
    names: Sequence[str] | None = None,
) -> npt.NDArray[np.float64]:
    """Build the uniform ascending grid over the union range of several ascending axes.

    The grid starts at the lowest first point and steps by ``step`` (by default the
    smallest step of any input) while it stays within the highest last point, so it never
    reaches past the data.

    Args:
        axes (Sequence[npt.NDArray[np.float64]]): At least one strictly ascending axis.
        step (float | None): Grid step in axis units, finite and positive; the smallest
            input step if None.
        max_points (int): Most points the grid may have.
        names (Sequence[str] | None): Axis names for messages; ``axis 0``, ``axis 1``, ...
            by default.

    Returns:
        npt.NDArray[np.float64]: The grid, at least two points.

    Raises:
        GridError: No axis, other numbers of names and axes, a bad step, fewer than two
            points, or more than ``max_points``.
        AxisError: An axis is descending, or as `check_axis`.

    Examples:
        >>> union_grid((np.array([0.0, 1.0, 2.0]), np.array([1.0, 1.5, 3.0]))).tolist()
        [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    """
    if not axes:
        problem = "the union grid needs at least one axis"
        raise GridError(problem, "pass the axes of the scans to merge")
    labels = tuple(names) if names is not None else tuple(f"axis {i}" for i in range(len(axes)))
    if len(labels) != len(axes):
        problem = f"{len(labels)} names for {len(axes)} axes"
        raise GridError(problem, "pass one name per axis")
    smallest = np.inf
    for index, axis in enumerate(axes):
        steps = check_axis(axis, labels[index])
        if _is_descending(steps):
            problem = f"{labels[index]} is descending; the union grid needs ascending axes"
            raise AxisError(problem, "reverse the scan before merging")
        smallest = min(smallest, float(steps.min()))
    chosen = smallest if step is None else step
    if not (np.isfinite(chosen) and chosen > 0.0):
        problem = f"the grid step {chosen:g} is not finite and positive"
        raise GridError(problem, "give a positive finite step in axis units")
    low = min(float(axis[0]) for axis in axes)
    high = max(float(axis[-1]) for axis in axes)
    count = int(min(_COUNT_LIMIT, (high - low) / chosen * (1.0 + WINDOW_SLACK))) + 1
    if count > max_points:
        problem = f"the union grid would have {count} points, over the cap of {max_points}"
        raise GridError(problem, "give a coarser step or a target axis")
    if count < MIN_POINTS:
        problem = (
            f"the union grid of step {chosen:g} over [{low:g}, {high:g}] has fewer than "
            f"{MIN_POINTS} points"
        )
        raise GridError(problem, f"give a step smaller than the range {high - low:g}")
    return np.minimum(low + chosen * np.arange(count), high)


def uniform_grid(
    low: float, high: float, step: float, max_points: int = MAX_GRID_POINTS
) -> npt.NDArray[np.float64]:
    """Build the uniform ascending grid ``low, low + step, ...`` that stays within ``high``.

    The last point is the largest ``low + k * step`` not above ``high`` (a relative slack of
    `WINDOW_SLACK` on the step count lets ``0.1 * k`` reach a ``high`` built the same way),
    clipped to ``high``, so the grid never reaches past it.

    Args:
        low (float): First grid point, finite.
        high (float): The grid ends at or below this, finite.
        step (float): Grid step in axis units, finite and positive.
        max_points (int): Most points the grid may have.

    Returns:
        npt.NDArray[np.float64]: The grid, at least two points.

    Raises:
        GridError: A bad end, step or range, fewer than two points, or more than
            ``max_points``.

    Examples:
        >>> uniform_grid(0.0, 1.0, 0.25).tolist()
        [0.0, 0.25, 0.5, 0.75, 1.0]
    """
    if not (np.isfinite(low) and np.isfinite(high)):
        problem = f"the grid ends [{low:g}, {high:g}] are not finite"
        raise GridError(problem, "give finite ends in axis units")
    if not (np.isfinite(step) and step > 0.0):
        problem = f"the grid step {step:g} is not finite and positive"
        raise GridError(problem, "give a positive finite step in axis units")
    count = int(min(_COUNT_LIMIT, (high - low) / step * (1.0 + WINDOW_SLACK))) + 1
    if count > max_points:
        problem = f"the grid would have {count} points, over the cap of {max_points}"
        raise GridError(problem, "give a coarser step or a smaller range")
    if count < MIN_POINTS:
        problem = (
            f"the grid of step {step:g} over [{low:g}, {high:g}] has fewer than {MIN_POINTS} points"
        )
        raise GridError(problem, f"give a step smaller than the range {high - low:g}")
    return np.minimum(low + step * np.arange(count), high)


def true_runs(flags: npt.NDArray[np.bool_]) -> tuple[tuple[int, int], ...]:
    """List the maximal runs of true values as half-open index ranges.

    Args:
        flags (npt.NDArray[np.bool_]): A one-dimensional boolean array.

    Returns:
        tuple[tuple[int, int], ...]: ``(start, stop)`` of each run, in order; a run covers
            ``flags[start:stop]`` and is separated from the next by at least one false value.

    Examples:
        >>> true_runs(np.array([True, True, False, True]))
        ((0, 2), (3, 4))
    """
    padded = np.concatenate(([False], flags, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1]).reshape(-1, 2)
    return tuple((int(start), int(stop)) for start, stop in edges)


def unmasked_runs(masked: npt.NDArray[np.bool_]) -> tuple[tuple[int, int], ...]:
    """List the maximal runs of points that are not masked.

    Args:
        masked (npt.NDArray[np.bool_]): True at the masked points.

    Returns:
        tuple[tuple[int, int], ...]: Half-open ``(start, stop)`` ranges, as `true_runs`.

    Examples:
        >>> unmasked_runs(np.array([False, True, False, False]))
        ((0, 1), (2, 4))
    """
    return true_runs(~masked)


def mask_array(size: int, masked: Sequence[int]) -> npt.NDArray[np.bool_]:
    """Turn the indices of masked points into a boolean array.

    Args:
        size (int): Number of points of the signal.
        masked (Sequence[int]): Indices of the masked points.

    Returns:
        npt.NDArray[np.bool_]: True at the masked points.

    Raises:
        CoordinateError: An index is negative or not below ``size``.

    Examples:
        >>> mask_array(4, (1, 3)).tolist()
        [False, True, False, True]
    """
    flags = np.zeros(size, dtype=np.bool_)
    if not masked:
        return flags
    indices = np.asarray(masked)
    outside = (indices < 0) | (indices >= size)
    if outside.any():
        first = int(indices[np.flatnonzero(outside)[0]])
        problem = f"masked index {first} lies outside {size} points"
        raise CoordinateError(problem, f"mask indices from 0 to {size - 1}")
    flags[indices] = True
    return flags
