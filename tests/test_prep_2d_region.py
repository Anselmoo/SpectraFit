"""Regions of an image equal matplotlib and numpy, and warn."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from matplotlib.path import Path as Outline
from pydantic import ValidationError
from tests.image_fixtures import Array, counted, image

from spectrafit.modules.map_region import (
    PolygonRegion,
    RectangleRegion,
    region_points,
    region_sum,
)
from spectrafit.prep.base import PrepInputError
from spectrafit.prep.mask import PolygonShape

_ALL = RectangleRegion(axis_lo=0.0, axis_hi=19.0, row_lo=0.0, row_hi=11.0)


def _values(shape: tuple[int, int] = (12, 20)) -> Array:
    # values whose sum depends on the order of adding
    return np.random.default_rng(3).normal(5.0, 1e3, shape)


@pytest.mark.parametrize(
    "corners",
    [
        ((2.3, 1.2), (15.6, 2.7), (11.1, 9.4)),
        ((1.5, 1.5), (17.5, 1.5), (17.5, 9.5), (9.3, 4.2), (1.5, 9.5)),
        ((-5.0, -5.5), (30.0, -5.5), (30.0, 30.5), (-5.0, 30.5)),
        ((2.2, 2.1), (16.4, 9.3), (16.4, 2.1), (2.2, 9.3)),
    ],
    ids=["triangle", "concave", "around everything", "crossing itself"],
)
def test_a_polygon_selects_what_matplotlib_selects(
    corners: tuple[tuple[float, float], ...],
) -> None:
    values = _values()
    plane = image(values, sigma=np.full_like(values, 2.0))
    region = PolygonRegion(shape=PolygonShape(vertices=corners))
    across, up = np.meshgrid(plane.axis, plane.coordinates[0].values)
    points = np.column_stack([across.ravel(), up.ravel()])
    wanted = Outline([*corners, corners[0]], closed=True).contains_points(points)
    inside = region_points(plane, region)
    np.testing.assert_array_equal(inside, wanted.reshape(values.shape))
    made = region_sum(plane, region)
    assert made.value == values[wanted.reshape(values.shape)].sum()
    assert made.sigma == np.sqrt(4.0 * wanted.sum())
    assert (made.n_points, made.n_masked, made.warnings) == (wanted.sum(), 0, ())


@given(st.lists(st.tuples(st.integers(-3, 22), st.integers(-3, 14)), min_size=3, max_size=6))
def test_any_polygon_off_the_points_agrees_with_matplotlib(corners: list[tuple[int, int]]) -> None:
    moved = tuple((x + 0.317, y + 0.4713) for x, y in corners)
    try:
        shape = PolygonShape(vertices=moved)
    except ValidationError:
        return
    plane = image(np.zeros((12, 20)))
    across, up = np.meshgrid(plane.axis, plane.coordinates[0].values)
    apart = np.full(across.shape, np.inf)
    for (x0, y0), (x1, y1) in zip(moved, (*moved[1:], moved[0]), strict=True):
        length = np.hypot(x1 - x0, y1 - y0)
        if length > 0.0:
            cross = (x1 - x0) * (up - y0) - (y1 - y0) * (across - x0)
            apart = np.minimum(apart, np.abs(cross) / length)
    points = np.column_stack([across.ravel(), up.ravel()])
    wanted = Outline([*moved, moved[0]], closed=True).contains_points(points)
    clear = apart > 1e-6
    inside = region_points(plane, PolygonRegion(shape=shape))
    np.testing.assert_array_equal(inside[clear], wanted.reshape(across.shape)[clear])


def test_a_rectangle_selects_a_numpy_slice() -> None:
    counts = np.random.default_rng(4).poisson(50.0, (12, 20)).astype(np.float64)
    plane = image(counts, sigma=np.sqrt(counts))
    region = RectangleRegion(axis_lo=3.0, axis_hi=9.5, row_lo=1.5, row_hi=7.0)
    wanted = np.zeros(counts.shape, dtype=np.bool_)
    wanted[2:8, 3:10] = True
    np.testing.assert_array_equal(region_points(plane, region), wanted)
    made = region_sum(plane, region)
    assert made.value == counts[2:8, 3:10].sum()
    assert made.sigma == pytest.approx(np.sqrt(counts[2:8, 3:10].sum()), rel=1e-15)


def test_edges_belong_to_a_region() -> None:
    plane = image(_values())
    square = RectangleRegion(axis_lo=2.0, axis_hi=5.0, row_lo=1.0, row_hi=3.0)
    shape = PolygonShape(vertices=((2.0, 1.0), (5.0, 1.0), (5.0, 3.0), (2.0, 3.0)))
    inside = region_points(plane, square)
    assert inside.sum() == 4 * 3
    np.testing.assert_array_equal(inside, region_points(plane, PolygonRegion(shape=shape)))
    up = np.nextafter(2.0, 3.0)
    narrower = RectangleRegion(axis_lo=up, axis_hi=5.0, row_lo=1.0, row_hi=3.0)
    assert region_points(plane, narrower).sum() == 3 * 3


def test_a_region_with_its_ends_swapped_is_refused() -> None:
    assert RectangleRegion(axis_lo=1.0, axis_hi=1.0, row_lo=2.0, row_hi=2.0)
    for ends in ({"axis_hi": 0.9}, {"row_hi": 1.9}):
        with pytest.raises(ValidationError, match="axis_lo <= axis_hi"):
            RectangleRegion.model_validate(
                {"axis_lo": 1.0, "axis_hi": 1.0, "row_lo": 2.0, "row_hi": 2.0} | ends
            )


def test_warns_of_an_empty_region_in_every_replicate() -> None:
    rng = np.random.default_rng(11)
    for _ in range(300):
        plane = counted(rng, np.full((12, 20), 5.0))
        row, column = rng.integers(0, 11), rng.integers(0, 19)
        between = RectangleRegion(
            axis_lo=column + 0.2, axis_hi=column + 0.8, row_lo=row + 0.2, row_hi=row + 0.8
        )
        made = region_sum(plane, between)
        assert [warning.kind for warning in made.warnings] == ["empty_region"]
        assert (made.value, made.sigma, made.n_points) == (None, None, 0)


def test_warns_of_bad_points_in_a_region_in_every_replicate() -> None:
    """300 replicates with a masked point and 300 with a saturated one."""
    rng = np.random.default_rng(12)
    for replicate in range(600):
        values = rng.poisson(50.0, (12, 20)).astype(np.float64)
        row, column = rng.integers(0, 12), rng.integers(0, 20)
        masked = np.zeros(values.shape, dtype=np.bool_)
        broken = replicate % 2 == 0
        values[row, column] = np.nan if broken else 65535.0
        masked[row, column] = broken
        made = region_sum(image(values, masked=masked), _ALL, saturation=65535.0)
        assert [warning.kind for warning in made.warnings] == ["bad_points_in_region"]
        assert (made.n_masked, made.n_saturated) == ((1, 0) if broken else (0, 1))
        assert made.value == np.nansum(values)


def test_a_healthy_region_does_not_warn() -> None:
    values = np.full((12, 20), 99.0)
    assert region_sum(image(values), _ALL, saturation=np.nextafter(99.0, 100.0)).warnings == ()
    at_limit = region_sum(image(values), _ALL, saturation=99.0)
    assert at_limit.n_saturated == 240
    outside = np.zeros(values.shape, dtype=np.bool_)
    outside[0, 0] = True
    inner = RectangleRegion(axis_lo=1.0, axis_hi=5.0, row_lo=1.0, row_hi=5.0)
    assert region_sum(image(values, masked=outside), inner).warnings == ()


def test_a_region_of_masked_points_has_no_sum() -> None:
    values = np.ones((3, 3))
    made = region_sum(
        image(values, sigma=values, masked=values > 0.0),
        RectangleRegion(axis_lo=0.0, axis_hi=2.0, row_lo=0.0, row_hi=2.0),
    )
    assert made.value is None
    assert [warning.kind for warning in made.warnings] == ["empty_region", "bad_points_in_region"]


def test_shared_uncertainties_are_not_passed_off_as_a_sigma() -> None:
    values = np.ones((12, 20))
    correlated = region_sum(image(values, sigma=values, sigma_correlated=True), _ALL)
    assert (correlated.value, correlated.sigma) == (240.0, None)
    with pytest.raises(PrepInputError, match="relative uncertainty"):
        region_sum(image(values, sigma=values, scale_sigma=np.full(12, 0.1)), _ALL)


def test_the_warning_counts_the_masked_and_the_saturated_points() -> None:
    """Six points, one masked and two at the limit: the sum of the other five is a lower bound."""
    values = np.array([[1.0, 2.0, 9.0], [9.0, 3.0, 4.0]])
    masked = values == 2.0
    region = RectangleRegion(axis_lo=0.0, axis_hi=2.0, row_lo=0.0, row_hi=1.0)
    made = region_sum(image(values, masked=masked), region, saturation=9.0)
    assert (made.value, made.n_points, made.n_masked, made.n_saturated) == (26.0, 6, 1, 2)
    (warning,) = made.warnings
    assert warning.message == (
        "1 masked and 2 saturated of 6 points in the region; the sum is too low"
    )


def test_a_region_of_one_point_has_the_sigma_of_that_point() -> None:
    values = np.arange(6.0).reshape(2, 3)
    region = RectangleRegion(axis_lo=1.0, axis_hi=1.0, row_lo=1.0, row_hi=1.0)
    made = region_sum(image(values, sigma=values + 0.5), region)
    assert (made.value, made.sigma, made.n_points) == (4.0, 4.5, 1)


def test_a_normalised_image_is_refused_with_the_order_that_works() -> None:
    values = np.ones((12, 20))
    with pytest.raises(PrepInputError) as caught:
        region_sum(image(values, sigma=values, scale_sigma=np.full(12, 0.1)), _ALL)
    assert caught.value.problem == (
        "each row has a relative uncertainty of its own, which the sum would leave out"
    )
    assert caught.value.next_step == "take the sum before the rows are normalised"
