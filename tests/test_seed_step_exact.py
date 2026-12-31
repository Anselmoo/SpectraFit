"""Exact values of the helpers and refusal boundaries of `step_start`.

Small hand-computed arrays pin the arithmetic of the parabola vertex, the half-maximum crossing,
the half width and the moving average; every refusal is checked at its exact threshold and by
its full message, so a changed number, comparison or text is seen.
"""

import math
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest

from spectrafit.fitting.seed import (
    SeedError,
    _crossing,
    _half_width,
    _moving_average,
    _vertex,
    step_start,
)

type Vector = npt.NDArray[np.float64]


def vec(*values: float) -> Vector:
    """Build a float64 vector.

    Args:
        *values (float): The entries.

    Returns:
        Vector: The array.
    """
    return np.array(values, dtype=np.float64)


def test_the_moving_average_is_the_mean_of_the_window_with_repeated_edges() -> None:
    np.testing.assert_array_equal(_moving_average(vec(0, 0, 3, 0, 0), 3), vec(0, 1, 1, 1, 0))
    np.testing.assert_array_equal(_moving_average(vec(3, 0, 0), 3), vec(2, 1, 0))
    np.testing.assert_array_equal(_moving_average(vec(4, 8, 2), 1), vec(4, 8, 2))
    np.testing.assert_allclose(_moving_average(vec(1, 2, 3, 4, 5), 5), vec(1.6, 2.2, 3.0, 3.8, 4.4))


X7 = vec(0, 1, 2, 3, 4, 5, 6)


def test_the_vertex_of_a_symmetric_parabola_is_its_centre() -> None:
    assert _vertex(X7, vec(9, 9, 1, 2, 1, 9, 9), 3) == pytest.approx(3.0, abs=1e-12)


def test_the_vertex_moves_towards_the_larger_neighbour() -> None:
    """Points (-1, 1), (0, 3), (1, 2) give a = -1.5, b = 0.5 and the vertex -b / 2a = 1/6.

    Points (-1, 2.5), (0, 3), (1, 2) give a = -0.75, b = -0.25 and the vertex -1/6.
    """
    assert _vertex(X7, vec(9, 9, 1, 3, 2, 9, 9), 3) == pytest.approx(3.0 + 1.0 / 6.0, abs=1e-12)
    assert _vertex(X7, vec(9, 9, 2.5, 3, 2, 9, 9), 3) == pytest.approx(3.0 - 1.0 / 6.0, abs=1e-12)


def test_the_vertex_uses_the_three_points_around_the_maximum_only() -> None:
    """The other points are far from any parabola; the three around the maximum must decide."""
    near = _vertex(X7, vec(50, -7, 1, 3, 2, 80, 9), 3)
    assert near == pytest.approx(3.0 + 1.0 / 6.0, abs=1e-12)


def test_the_vertex_follows_an_uneven_axis() -> None:
    """The shifted axis -1, 0, 2 with values 1, 3, 2 gives a = -5/6, b = 7/6 and the vertex 0.7."""
    xs = vec(0, 2, 3, 5, 6)
    assert _vertex(xs, vec(9, 1, 3, 2, 9), 2) == pytest.approx(3.0 + 0.7, abs=1e-12)


def test_the_vertex_of_a_window_with_a_wide_gap_below() -> None:
    """The shifted axis -2, 0, 1 with values 1, 3, 2 gives a = -2/3, b = -1/3, vertex -1/4."""
    xs = vec(0, 1, 3, 4, 5)
    assert _vertex(xs, vec(9, 1, 3, 2, 9), 2) == pytest.approx(3.0 - 0.25, abs=1e-12)


def test_a_vertex_on_the_edge_of_the_window_is_kept() -> None:
    """The parabola 4 - (x + 1)^2 through x = -1, 0, 1 has its vertex exactly at the lower edge."""
    assert _vertex(X7, vec(9, 9, 4, 3, 0, 9, 9), 3) == 2.0
    assert _vertex(X7, vec(9, 9, 0, 3, 4, 9, 9), 3) == 4.0


@pytest.mark.parametrize("values", [(0.0, 1.0, 1.9), (1.9, 1.0, 0.0)])
def test_a_vertex_outside_the_window_falls_back_to_the_maximum_point(
    values: tuple[float, float, float],
) -> None:
    """The curvature is negative, but the vertex lies at +-9.5, outside the three points."""
    assert _vertex(X7, vec(9, 9, *values, 9, 9), 3) == 3.0


@pytest.mark.parametrize(
    "values", [(3.0, 2.0, 2.5), (2.0, 1.5, 3.0), (1.0, 2.0, 10.0), (1.0, 2.0, 3.0)]
)
def test_a_parabola_that_opens_upward_or_is_straight_falls_back_to_the_maximum_point(
    values: tuple[float, float, float],
) -> None:
    assert _vertex(X7, vec(9, 9, *values, 9, 9), 3) == 3.0


PROFILE = vec(0, 1, 3, 4, 2.5, 1, 0)


def test_the_crossing_is_interpolated_linearly_on_either_side() -> None:
    """At level 2 the left crossing is between (1, 1) and (2, 3) at 1.5.

    The right crossing is between (4, 2.5) and (5, 1) at 4 + 1/3.
    """
    assert _crossing(X7, PROFILE, 3, -1, 2.0) == pytest.approx(1.5)
    assert _crossing(X7, PROFILE, 3, 1, 2.0) == pytest.approx(4.0 + 1.0 / 3.0)


def test_the_crossing_uses_the_axis_values() -> None:
    xs = vec(10, 12, 13, 14, 16, 20, 30)
    assert _crossing(xs, PROFILE, 3, -1, 2.0) == pytest.approx(12.5)
    assert _crossing(xs, PROFILE, 3, 1, 2.0) == pytest.approx(16.0 + 4.0 / 3.0)


def test_the_crossing_can_lie_between_the_first_two_points() -> None:
    assert _crossing(X7, vec(0, 3, 4, 5, 4, 3, 2), 3, -1, 2.0) == pytest.approx(2.0 / 3.0)
    assert _crossing(X7, vec(1, 3, 4, 5, 4, 3, 2), 3, -1, 2.0) == pytest.approx(0.5)


def test_the_crossing_can_lie_between_the_last_two_points() -> None:
    assert _crossing(X7, vec(2, 3, 4, 5, 4, 3, 0), 3, 1, 2.0) == pytest.approx(5.0 + 1.0 / 3.0)
    assert _crossing(X7, vec(2, 3, 4, 5, 4, 3, 1), 3, 1, 2.0) == pytest.approx(5.5)


def test_a_slope_that_never_falls_to_the_level_has_no_crossing() -> None:
    assert _crossing(X7, vec(3, 3, 4, 5, 4, 3, 3), 3, -1, 2.0) is None
    assert _crossing(X7, vec(3, 3, 4, 5, 4, 3, 3), 3, 1, 2.0) is None


def test_a_plateau_at_the_level_is_walked_to_its_far_end() -> None:
    plateau = vec(0, 1, 4, 2, 2, 1, 0)
    assert _crossing(X7, plateau, 2, 1, 2.0) == pytest.approx(4.0)


def test_the_half_width_is_half_the_distance_between_the_crossings() -> None:
    """The crossings are 1.5 and 4 + 1/3."""
    assert _half_width(X7, PROFILE, 3) == pytest.approx(0.5 * (4.0 + 1.0 / 3.0 - 1.5))


def test_the_half_width_follows_the_axis() -> None:
    xs = vec(10, 12, 13, 14, 16, 20, 30)
    assert _half_width(xs, PROFILE, 3) == pytest.approx(0.5 * (16.0 + 4.0 / 3.0 - 12.5))


def test_the_half_width_with_only_a_left_crossing_is_the_distance_from_the_maximum() -> None:
    assert _half_width(X7, vec(0, 1, 3, 4, 3, 3, 3), 3) == pytest.approx(3.0 - 1.5)


def test_the_half_width_with_only_a_right_crossing_is_the_distance_from_the_maximum() -> None:
    assert _half_width(X7, vec(3, 3, 3, 4, 3, 1, 0), 3) == pytest.approx(4.5 - 3.0)


def test_the_half_width_without_a_crossing_is_infinite() -> None:
    xs = vec(2, 3, 4, 5, 6, 7)
    assert _half_width(xs, vec(3, 4, 3, 3, 3, 3), 1) == math.inf
    assert _half_width(xs, vec(3, 3, 3, 3, 4, 3), 4) == math.inf
    assert _half_width(xs, vec(3, 3, 4, 3, 3, 3), 2) == math.inf


X20 = tuple(float(i) for i in range(20))
LEVELS = (0.0,) * 10 + (1.0,) * 10


def refused(
    x: object, y: object, *, smooth_points: int = 5, end_fraction: float = 0.1
) -> SeedError:
    """Call `step_start` and return the error it must raise.

    Args:
        x (object): The axis.
        y (object): The values.
        smooth_points (int): Passed on.
        end_fraction (float): Passed on.

    Returns:
        SeedError: The error.
    """
    with pytest.raises(SeedError) as caught:
        step_start(x, y, smooth_points=smooth_points, end_fraction=end_fraction)  # ty: ignore[invalid-argument-type]  # the refusals take arbitrary input
    return caught.value


@pytest.mark.parametrize(
    ("call", "text"),
    [
        (
            lambda: refused(X20, LEVELS, smooth_points=4),
            (
                "smooth_points must be odd and at least 1, got 4. "
                "Next step: pass an odd number of points, for example 5."
            ),
        ),
        (
            lambda: refused(X20, LEVELS, smooth_points=0),
            (
                "smooth_points must be odd and at least 1, got 0. "
                "Next step: pass an odd number of points, for example 5."
            ),
        ),
        (
            lambda: refused(X20, LEVELS, end_fraction=0.0),
            "end_fraction must be in (0, 0.5], got 0.0. Next step: pass a share such as 0.1.",
        ),
        (
            lambda: refused(X20, LEVELS, end_fraction=0.51),
            "end_fraction must be in (0, 0.5], got 0.51. Next step: pass a share such as 0.1.",
        ),
        (
            lambda: refused(X20, (0.0,) * 19),
            (
                "x and y must be one-dimensional and of the same length. "
                "Next step: pass one value of y for each point of x."
            ),
        ),
        (
            lambda: refused(np.zeros((4, 5)), np.zeros((4, 5))),
            (
                "x and y must be one-dimensional and of the same length. "
                "Next step: pass one value of y for each point of x."
            ),
        ),
        (
            lambda: refused(X20[:12], LEVELS[:12]),
            (
                "12 points are too few for smooth_points=5; need 13. "
                "Next step: pass more points or a smaller smooth_points."
            ),
        ),
        (
            lambda: refused(tuple(reversed(X20)), LEVELS),
            (
                "x is not finite and strictly ascending. Next step: check that the axis is the "
                "right column (axis_index of the read options, counted from 0); if it is, sort x "
                "and drop repeated or missing points."
            ),
        ),
        (
            lambda: refused(X20, (*LEVELS[:3], math.nan, *LEVELS[4:])),
            "y holds a value that is not finite. Next step: remove or mask the missing points.",
        ),
        (
            lambda: refused(X20, (3.0,) * 20),
            (
                "the data show no edge: the slope is zero or steepest at an end of the data. "
                "Next step: check that the edge lies inside the data and is not flat."
            ),
        ),
    ],
    ids=[
        "even-window",
        "empty-window",
        "fraction-zero",
        "fraction-over-half",
        "length-mismatch",
        "two-dimensional",
        "too-few",
        "descending",
        "nan",
        "flat",
    ],
)
def test_every_refusal_has_its_exact_message_and_next_step(
    call: Callable[[], SeedError], text: str
) -> None:
    assert str(call()) == text


def test_a_bump_a_ramp_and_a_wide_edge_have_their_own_messages() -> None:
    x = np.linspace(0.0, 10.0, 101)
    bump = np.exp(-0.5 * ((x - 5.0) / 0.5) ** 2)
    assert str(refused(x, bump)) == (
        "the data show no edge: the mean level at both ends is the same. "
        "Next step: pass data that step from one level to another."
    )
    assert str(refused(X20, tuple(0.5 * i for i in range(20)))) == (
        "the data show no edge: the slope is spread over the data, like a ramp. "
        "Next step: pass a range that holds one steep step."
    )


def test_the_window_and_fraction_limits_are_inclusive_where_they_say_so() -> None:
    x = np.linspace(0.0, 10.0, 61)
    y = 2.0 * (0.5 + np.arctan((x - 5.0) / 0.4) / np.pi)
    assert step_start(x, y, smooth_points=1).amplitude.value > 1.5
    assert step_start(x, y, end_fraction=0.5).amplitude.value > 0.0
    assert step_start(x, y, end_fraction=1e-6).amplitude.value > 1.5


def test_the_points_at_each_end_are_counted_with_a_ceiling_and_at_least_one() -> None:
    """0.01 * 40 rounds up to one point: the last value 10 minus the first value 0.

    0.1 * 40 is 4 points: the mean of [8, 8, 9, 10] minus the mean of [0, 1, 2, 2].
    0.026 * 40 = 1.04 rounds up to two points.
    """
    x = np.arange(40.0)
    y = np.array([0, 1, 2, 2, *[2] * 16, *[8] * 16, 8, 8, 9, 10], dtype=np.float64)
    assert step_start(x, y, end_fraction=0.01).amplitude.value == 10.0
    assert step_start(x, y, end_fraction=0.1).amplitude.value == pytest.approx(8.75 - 1.25)
    assert step_start(x, y, end_fraction=0.026).amplitude.value == pytest.approx(9.5 - 0.5)


def test_the_steepest_point_at_the_first_or_last_index_is_refused() -> None:
    first = (0.0, *(10.0,) * 19)
    assert "steepest at an end" in str(refused(X20, first, smooth_points=1))
    last = (*(0.0,) * 19, 10.0)
    assert "steepest at an end" in str(refused(X20, last, smooth_points=1))


def test_the_steepest_point_at_the_second_or_last_but_one_index_is_accepted() -> None:
    second = (0.0, 0.0, *(10.0,) * 18)
    start = step_start(X20, second, smooth_points=1)
    assert start.center.value == pytest.approx(1.5, abs=1e-12)
    assert start.amplitude.value == 10.0
    before_last = (*(0.0,) * 18, 6.0, 10.0)
    start = step_start(X20, before_last, smooth_points=1)
    assert 17.0 < start.center.value < 19.0
    assert start.amplitude.value == 8.0


def test_a_net_step_of_a_thousandth_of_the_range_is_no_edge() -> None:
    """A single spike of 1000 sets the range, so the net step of 1 is exactly a thousandth."""
    x = np.linspace(0.0, 10.0, 101)
    y = np.where(x < 5.0, 0.0, 1.0)
    y[50] = 1000.0
    y[51] = 1.0
    assert abs(float(np.mean(y[-10:]) - np.mean(y[:10]))) == 1.0
    assert float(np.ptp(y)) == 1000.0
    assert "mean level at both ends is the same" in str(refused(x, y))
    y[60:] = 1.01
    assert step_start(x, y).amplitude.value == pytest.approx(1.01)


def test_a_slope_wider_than_a_quarter_of_the_axis_is_no_edge_by_the_range_of_x() -> None:
    xs = np.concatenate([[-100.0], np.linspace(0.0, 20.0, 201)])
    ys = 2.0 * (0.5 + np.arctan((xs - 10.0) / 8.0) / np.pi)
    assert step_start(xs, ys).amplitude.value > 0.0
    xe = np.concatenate([np.linspace(0.0, 20.0, 201), [120.0]])
    ye = 2.0 * (0.5 + np.arctan((xe - 10.0) / 8.0) / np.pi)
    assert step_start(xe, ye).amplitude.value > 0.0


def test_the_slope_is_taken_with_respect_to_x_on_an_uneven_axis() -> None:
    """The axis is dense below 4 and ten times sparser above; a slope per point would peak above."""
    xs = np.concatenate([np.arange(0.0, 4.0, 0.05), np.arange(4.0, 12.0, 0.5)])
    ys = 2.0 * (0.5 + np.arctan((xs - 4.0) / 0.4) / np.pi)
    assert abs(step_start(xs, ys).center.value - 4.0) < 0.1


def test_a_slope_with_a_half_width_of_exactly_a_quarter_of_the_axis_is_still_an_edge() -> None:
    """The half-maximum crossings are exactly 5 and 15, so the half width 5 is 0.25 * 20."""
    slope = [0] * 5 + [4, 6, 6, 6, 6, 8, 6, 6, 6, 6, 4] + [0] * 5
    y = [0.0, 0.0]
    for k in range(1, 20):
        y.append(y[k - 1] + 2.0 * slope[k])
    values = np.array(y)
    np.testing.assert_array_equal(np.gradient(values), np.array(slope, dtype=np.float64))
    start = step_start(np.arange(21.0), values, smooth_points=1)
    assert start.center.value == 10.0
    assert start.sigma.value == pytest.approx(math.sqrt(25.0 - 0.25))


def test_float32_input_gives_the_result_of_the_same_values_as_float64() -> None:
    x = np.linspace(-5.0, 5.0, 201, dtype=np.float32)
    y = (2.0 * (0.5 + np.arctan((x - 1.0) / 0.5) / np.pi)).astype(np.float32)
    narrow = step_start(x, y)  # ty: ignore[invalid-argument-type]  # float32 on purpose
    assert narrow == step_start(x.astype(np.float64), y.astype(np.float64))
