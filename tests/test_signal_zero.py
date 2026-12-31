"""The one scale-aware zero test in `spectrafit.signal.zero` (the zero-floor rule).

Each rule is pinned at its boundary: a value equal to ``rtol * scale`` is zero, the next float
above it is not, so a mutant that flips ``<=`` to ``<`` or changes a tolerance is killed.
"""

import math
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st

from spectrafit.fitting.t0 import is_zero_residual as t0_is_zero_residual
from spectrafit.fitting.types import FitData
from spectrafit.signal import zero
from spectrafit.signal.zero import (
    CROSS_RTOL,
    EPS,
    SPREAD_RTOL,
    cross_scale,
    is_zero,
    is_zero_cross,
    is_zero_residual,
    is_zero_spread,
    residual_scale,
    spread_scale,
    zero_flags,
)

_FINITE = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)


def test_the_tolerances_are_machine_epsilon_and_multiples_of_it() -> None:
    assert EPS == 2.0**-52
    assert SPREAD_RTOL == 16.0 * 2.0**-52
    assert CROSS_RTOL == 8.0 * 2.0**-52


def test_is_zero_holds_at_the_bound_and_fails_one_ulp_above() -> None:
    bound = EPS * 3.0
    assert is_zero(bound, 3.0)
    assert is_zero(-bound, 3.0)
    assert not is_zero(math.nextafter(bound, math.inf), 3.0)
    assert not is_zero(-math.nextafter(bound, math.inf), 3.0)
    assert is_zero(math.nextafter(bound, 0.0), 3.0)


def test_is_zero_uses_the_given_tolerance() -> None:
    assert is_zero(0.5, 1.0, rtol=0.5)
    assert not is_zero(math.nextafter(0.5, 1.0), 1.0, rtol=0.5)
    assert not is_zero(0.5, 1.0)


def test_is_zero_at_zero_scale_accepts_only_zero() -> None:
    assert is_zero(0.0, 0.0)
    assert is_zero(-0.0, 0.0)
    assert not is_zero(5e-324, 0.0)


def test_is_zero_is_false_for_nan() -> None:
    assert not is_zero(math.nan, 1.0)
    assert not is_zero(0.0, math.nan)


def test_residual_scale_sums_the_squares_of_the_kept_points() -> None:
    assert residual_scale((3.0, 4.0)) == 25.0
    assert residual_scale((3.0, 4.0), masked=(1,)) == 9.0
    assert residual_scale((3.0, 4.0), masked=(0,)) == 16.0
    assert residual_scale((3.0, 4.0), masked=(0, 1)) == 0.0
    assert residual_scale(()) == 0.0
    assert residual_scale((-2.0,)) == 4.0


def test_residual_scale_ignores_masked_indices_outside_the_data() -> None:
    assert residual_scale((3.0, 4.0), masked=(2, 7, 99)) == 25.0
    assert residual_scale((3.0, 4.0), masked={1, 5}) == 9.0
    assert residual_scale((3.0, 4.0), masked=range(1)) == 16.0


def test_residual_scale_is_infinite_when_a_square_or_the_sum_overflows() -> None:
    assert residual_scale((1e200, 1.0)) == math.inf
    assert residual_scale((1e200, 1.0), masked=(0,)) == 1.0
    assert residual_scale((1.1e154,) * 21) == math.inf
    assert math.isnan(residual_scale((math.nan, 1.0)))


def test_residual_scale_is_exactly_rounded_whatever_the_order() -> None:
    y = (1e8, 1.0, -1e8, 1.0)
    assert residual_scale(y) == math.fsum(v * v for v in y)
    assert residual_scale(y) == residual_scale(tuple(reversed(y)))


def test_is_zero_residual_floor_is_eps_times_the_sum_of_squares() -> None:
    y = (3.0, 4.0)
    floor = EPS * 25.0
    assert is_zero_residual(floor, y)
    assert not is_zero_residual(math.nextafter(floor, math.inf), y)
    assert is_zero_residual(EPS * 9.0, y, masked=(1,))
    assert not is_zero_residual(math.nextafter(EPS * 9.0, math.inf), y, masked=(1,))
    assert is_zero_residual(0.0, (0.0, 0.0))
    assert not is_zero_residual(1e-300, (0.0, 0.0))


@given(
    st.lists(_FINITE, min_size=8, max_size=12),
    st.floats(min_value=0.0, max_value=1e3, allow_nan=False),
    st.sets(st.integers(min_value=0, max_value=11), max_size=4),
)
def test_is_zero_residual_agrees_with_t0_bit_for_bit(
    y: list[float], factor: float, masked: set[int]
) -> None:
    kept = tuple(i for i in sorted(masked) if i < len(y))
    data = FitData(
        x=tuple(float(i) for i in range(len(y))),
        y=tuple(y),
        masked=kept,
        axis_unit="1",
        value_unit="1",
    )
    rss = factor * EPS * residual_scale(y, kept)
    for value in (rss, math.nextafter(rss, math.inf), 0.0):
        assert is_zero_residual(value, y, kept) is t0_is_zero_residual(value, data)


def test_spread_scale_is_the_lower_median_finite_magnitude() -> None:
    assert spread_scale(np.array([1.0, -3.0, np.nan, np.inf, -np.inf])) == 1.0
    assert spread_scale(np.array([1.0, -3.0, 2.0])) == 2.0
    assert spread_scale(np.array([4.0, -1.0, 3.0, -2.0])) == 2.0
    assert spread_scale(np.array([np.nan, np.inf])) == 0.0
    assert spread_scale(np.array([], dtype=np.float64)) == 0.0
    assert spread_scale(np.array([-0.5])) == 0.5
    assert spread_scale(np.array([1e308, -1e308])) == 1e308  # no mean, so no overflow


@given(st.lists(_FINITE, min_size=3, max_size=40), st.integers(min_value=0, max_value=39))
def test_one_outlier_cannot_set_the_spread_scale(values: list[float], at: int) -> None:
    # the scale stays between the smallest and largest of the other magnitudes
    spiked = np.array(values)
    spiked[at % spiked.size] = 1e300
    others = np.abs(np.delete(spiked, at % spiked.size))
    assert others.min() <= spread_scale(spiked) <= others.max()


def test_is_zero_spread_floor_is_sixteen_eps_times_the_median_value() -> None:
    values = np.array([0.0, 2.0, -4.0, 1e30])
    floor = SPREAD_RTOL * 2.0
    assert is_zero_spread(floor, values)
    assert not is_zero_spread(math.nextafter(floor, math.inf), values)
    assert is_zero_spread(0.0, np.array([np.nan]))
    assert not is_zero_spread(1e-300, np.array([np.nan]))


@pytest.mark.parametrize(
    "values",
    [
        np.linspace(0.0, 3.3, 200),
        0.1 * np.arange(200.0),
        np.arange(200.0),
        np.linspace(-7.0, 1e4, 5000),
    ],
    ids=["linspace", "tenth-arange", "arange", "wide-linspace"],
)
def test_a_noise_free_ramp_has_a_zero_spread_of_its_differences(
    values: np.ndarray[tuple[int], np.dtype[np.float64]],
) -> None:
    first = np.diff(values)
    second = values[2:] - 2.0 * values[1:-1] + values[:-2]
    mad_first = 1.4826 * float(np.median(np.abs(first - np.median(first)))) / math.sqrt(2.0)
    mad_second = 1.4826 * float(np.median(np.abs(second - np.median(second))))
    assert is_zero_spread(mad_first, values)
    assert is_zero_spread(mad_second, values)


def test_a_curved_noise_free_signal_has_a_spread_above_rounding() -> None:
    values = np.geomspace(1.0, 1e3, 300)
    first = np.diff(values)
    mad_first = 1.4826 * float(np.median(np.abs(first - np.median(first)))) / math.sqrt(2.0)
    assert not is_zero_spread(mad_first, values)


def test_noise_far_below_any_measurement_is_not_zero() -> None:
    values = np.random.default_rng(7).normal(10.0, 1e-12, 1000)
    first = np.diff(values)
    mad = 1.4826 * float(np.median(np.abs(first - np.median(first)))) / math.sqrt(2.0)
    assert not is_zero_spread(mad, values)


def test_cross_scale_uses_the_magnitudes_of_the_coordinates() -> None:
    x, y = np.array([1.0, -2.0, 0.0]), np.array([-3.0, 0.5, 0.0])
    # |x1 - x0| (|y| + |y0|) + |y1 - y0| (|x| + |x0|) with (x0, y0) = (-1, 2), (x1, y1) = (3, -1)
    assert cross_scale((-1.0, 2.0), (3.0, -1.0), x, y).tolist() == [26.0, 19.0, 11.0]
    assert cross_scale((0.0, 0.0), (0.0, 0.0), x, y).tolist() == [0.0, 0.0, 0.0]


def test_is_zero_cross_holds_at_the_bound_and_fails_one_ulp_above() -> None:
    x, y = np.array([1.0]), np.array([-3.0])
    start, end = (0.0, 0.0), (1.0, 2.0)
    bound = CROSS_RTOL * 5.0
    above = math.nextafter(bound, math.inf)
    assert is_zero_cross(np.array([bound]), start, end, x, y).tolist() == [True]
    assert is_zero_cross(np.array([-bound]), start, end, x, y).tolist() == [True]
    assert is_zero_cross(np.array([above]), start, end, x, y).tolist() == [False]
    assert is_zero_cross(np.array([np.nan]), start, end, x, y).tolist() == [False]


def _edge_points(
    start: tuple[float, float], end: tuple[float, float], count: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    (x0, y0), (x1, y1) = start, end
    t = np.linspace(0.0, 1.0, count)
    x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
    side = (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)
    return x, y, side


def test_every_point_computed_on_a_sloped_edge_is_on_it() -> None:
    # On this edge an exact test finds 346 of the 1001 points.
    start, end = (0.1, 0.2), (0.7, 0.9)
    x, y, side = _edge_points(start, end, 1001)
    assert int(np.count_nonzero(side == 0.0)) < x.size
    assert is_zero_cross(side, start, end, x, y).all()


_COORDINATE = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False).filter(
    lambda v: v == 0.0 or abs(v) >= 1e-6
)


@given(_COORDINATE, _COORDINATE, _COORDINATE, _COORDINATE)
def test_points_on_any_edge_are_on_it_and_a_relative_offset_is_not(
    x0: float, y0: float, x1: float, y1: float
) -> None:
    start, end = (x0, y0), (x1, y1)
    x, y, side = _edge_points(start, end, 101)
    assert is_zero_cross(side, start, end, x, y).all()
    shift = 1e-9 * (abs(x0) + abs(x1) + abs(y0) + abs(y1))
    # Strict, and scaled with y too: a vertical edge (x0 == x1, even both 0) is skipped, since a
    # shift in y moves its points along the edge, not off it.
    if abs(x1 - x0) > 1e-3 * (abs(x0) + abs(x1) + abs(y0) + abs(y1)) and shift > 0.0:
        moved = y + shift
        moved_side = (x1 - x0) * (moved - y0) - (y1 - y0) * (x - x0)
        assert not is_zero_cross(moved_side, start, end, x, moved).any()


def test_zero_flags_compare_each_value_with_its_scale() -> None:
    values = np.array([EPS, math.nextafter(EPS, 1.0), -EPS, np.nan, 0.0])
    scales = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    assert zero_flags(values, scales).tolist() == [True, False, True, False, True]


def test_zero_flags_broadcast_a_scalar_scale_and_take_a_tolerance() -> None:
    values = np.array([0.25, 0.5, 0.75])
    assert zero_flags(values, np.array(1.0), rtol=0.5).tolist() == [True, True, False]
    assert zero_flags(values, np.array([2.0, 1.0, 1.0]), rtol=0.25).tolist() == [
        True,
        False,
        False,
    ]


@pytest.mark.structural
def test_the_module_imports_only_numpy_and_the_standard_library() -> None:
    # signal is a foundation: it imports only errors (pyproject docs map); this module needs not
    # even that, so the fit and prepare units can both import it.
    source = Path(zero.__file__).read_text(encoding="utf-8")
    imports = {line.split()[1] for line in source.splitlines() if line.startswith("import ")}
    froms = {line.split()[1] for line in source.splitlines() if line.startswith("from ")}
    assert imports <= {"math", "numpy", "numpy.typing"}
    assert froms <= {"collections.abc", "typing"}


def test_an_infinite_scale_makes_only_an_exact_zero_zero() -> None:
    # An overflowed scale is no bound; it must not turn every value into rounding
    assert not is_zero(1e303, math.inf)
    assert not is_zero(5e-324, math.inf)
    assert is_zero(0.0, math.inf)
    assert is_zero(-0.0, math.inf)
    assert not is_zero(math.nan, math.inf)
    scales = np.array([math.inf, math.inf, 1.0])
    values = np.array([1e303, 0.0, 1e-17])
    assert zero_flags(values, scales).tolist() == [False, True, True]


def test_a_sum_of_squares_that_overflows_is_infinite_and_does_not_raise() -> None:
    assert residual_scale((1.1e154,) * 21) == math.inf
    assert residual_scale((1.1e155,) * 21) == math.inf
    assert residual_scale((1.1e154,) * 21, masked=range(1, 21)) == 1.1e154 * 1.1e154
    assert not is_zero_residual(1.16e301, (1.1e154,) * 21)
    assert not is_zero_residual(1.16e303, (1.1e155,) * 21)


def test_a_spread_scale_from_overflowing_values_is_not_zero() -> None:
    values = np.tile([1e308, -1e308], 10)
    with np.errstate(over="ignore"):
        floor = float(np.max(np.abs(np.diff(values))))
    assert floor == math.inf
    assert not is_zero_spread(floor, values)
