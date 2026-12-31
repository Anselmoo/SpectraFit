"""Reduction of a map equals numpy exactly, with sigma propagated."""

from typing import Literal

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from tests.image_fixtures import Array, image

from spectrafit.modules.map_reduce import BlockBin, Combine, MapReduction, bin_map, reduce_map
from spectrafit.prep.base import PrepInputError
from spectrafit.project import content_hash
from spectrafit.project.maps import MapCoordinate, SignalMap


def _noisy(shape: tuple[int, int], seed: int) -> tuple[Array, Array]:
    # values that do not add up exactly, so another order of adding differs in the last bit
    rng = np.random.default_rng(seed)
    return rng.normal(1.0, 1e3, shape), rng.uniform(0.1, 3.0, shape)


@pytest.mark.parametrize("combine", ["sum", "mean"])
@pytest.mark.parametrize(("over", "axis"), [("axis", 1), ("pixels", 0)])
@pytest.mark.parametrize("shape", [(2, 2), (37, 129), (64, 128)])
def test_a_reduction_equals_numpy_exactly(
    combine: Combine, over: Literal["axis", "pixels"], axis: int, shape: tuple[int, int]
) -> None:
    values, sigma = _noisy(shape, 7)
    plane = image(values, sigma=sigma)
    made = reduce_map(plane, MapReduction(over=over, combine=combine))
    wanted = values.sum(axis=axis) if combine == "sum" else values.mean(axis=axis)
    n = 1 if combine == "sum" else shape[axis]
    np.testing.assert_array_equal(made.signal.values, wanted)
    assert made.signal.sigma is not None
    np.testing.assert_array_equal(made.signal.sigma, np.sqrt((sigma**2).sum(axis=axis)) / n)
    np.testing.assert_array_equal(
        made.signal.axis, plane.coordinates[0].values if axis == 1 else plane.axis
    )
    assert made.report.n_per_sample == (shape[axis],) * shape[1 - axis]
    assert made.signal.parents == (content_hash(plane),)
    assert made.content_id == content_hash(made.signal)


@pytest.mark.parametrize("combine", ["sum", "mean"])
@pytest.mark.parametrize("blocks", [(1, 1), (2, 3), (5, 1), (1, 7), (9, 14)])
def test_a_binning_equals_numpy_exactly(combine: Combine, blocks: tuple[int, int]) -> None:
    values, sigma = _noisy((20, 30), 8)
    made = bin_map(
        image(values, sigma=sigma), BlockBin(pixels=blocks[0], points=blocks[1], combine=combine)
    )
    rows, points = 20 // blocks[0], 30 // blocks[1]
    cut = values[: rows * blocks[0], : points * blocks[1]]
    parts = cut.reshape(rows, blocks[0], points, blocks[1])
    wanted = parts.sum(axis=(1, 3)) if combine == "sum" else parts.mean(axis=(1, 3))
    np.testing.assert_array_equal(made.map.plane(), wanted)
    spread = sigma[: rows * blocks[0], : points * blocks[1]].reshape(parts.shape)
    n = 1 if combine == "sum" else blocks[0] * blocks[1]
    out = made.map.sigma_plane()
    assert out is not None
    np.testing.assert_array_equal(out, np.sqrt((spread**2).sum(axis=(1, 3))) / n)
    assert made.report.dropped_pixels == 20 - rows * blocks[0]
    assert made.report.dropped_points == 30 - points * blocks[1]
    assert made.map.axis[0] == (blocks[1] - 1) / 2


def test_binned_counts_equal_the_sum_over_each_slice() -> None:
    counts = np.random.default_rng(9).poisson(40.0, (12, 20)).astype(np.float64)
    made = bin_map(image(counts), BlockBin(pixels=3, points=4, combine="sum")).map
    for row, column in np.ndindex(4, 5):
        block = counts[3 * row : 3 * row + 3, 4 * column : 4 * column + 4]
        assert made.plane()[row, column] == block.sum()
    assert not made.sigma


@given(
    st.integers(2, 9),
    st.integers(2, 9),
    st.integers(0, 2**32 - 1),
    st.sampled_from(["sum", "mean"]),
)
def test_masked_values_follow_a_plain_loop(
    n_rows: int, n_points: int, seed: int, combine: Combine
) -> None:
    rng = np.random.default_rng(seed)
    values = rng.integers(0, 1000, (n_rows, n_points)).astype(np.float64)
    masked = rng.random(values.shape) < 0.3
    sigma = np.ones_like(values)
    made = reduce_map(
        image(values, sigma=sigma, masked=masked), MapReduction(over="pixels", combine=combine)
    )
    assert made.signal.sigma is not None
    for k in range(n_points):
        kept = values[~masked[:, k], k]
        assert made.report.n_per_sample[k] == kept.size
        lost = kept.size == 0 if combine == "mean" else kept.size < n_rows
        assert (k in made.signal.masked) == lost
        if not lost:
            assert made.signal.values[k] == (kept.sum() if combine == "sum" else kept.mean())
            wanted = np.sqrt(kept.size) / (1 if combine == "sum" else kept.size)
            assert made.signal.sigma[k] == wanted


def test_an_empty_block_is_masked_and_counted() -> None:
    masked = np.zeros((4, 4), dtype=np.bool_)
    masked[:2, :2] = True
    masked[2, 2] = True
    plane = image(np.ones((4, 4)), masked=masked)
    mean = bin_map(plane, BlockBin(pixels=2, points=2))
    assert mean.map.masked == ((0,), ())
    assert mean.report.n_masked == 1
    total = bin_map(plane, BlockBin(pixels=2, points=2, combine="sum"))
    assert total.map.masked == ((0,), (1,))


def test_the_uncertainty_of_a_row_factor_is_kept() -> None:
    values, scale = (
        np.array([[1.0, 2.0], [3.0, 5.0], [7.0, 1.0], [2.0, 2.0]]),
        np.array([0.1, 0.3, 0.2, 0.0]),
    )
    plane = image(values, sigma=np.ones_like(values), scale_sigma=scale)
    along = reduce_map(plane, MapReduction(over="axis"))
    assert along.signal.sigma is not None
    wanted = np.sqrt(2.0 + (np.array([3.0, 8.0, 8.0, 4.0]) * scale) ** 2)
    np.testing.assert_allclose(along.signal.sigma, wanted, rtol=1e-15)
    assert along.report.scale_sigma is None
    across = reduce_map(plane, MapReduction(over="pixels"))
    assert across.report.scale_sigma == 0.3
    binned = bin_map(plane, BlockBin(pixels=2)).map.scale_sigma
    assert binned is not None
    assert binned.tolist() == [0.3, 0.2]


def test_points_that_share_noise_are_not_combined_along_the_axis() -> None:
    values = np.ones((4, 4))
    plane = image(values, sigma=values, sigma_correlated=True)
    for refused in (
        lambda: reduce_map(plane, MapReduction(over="axis")),
        lambda: bin_map(plane, BlockBin(points=2)),
    ):
        with pytest.raises(PrepInputError, match="share noise"):
            refused()
    assert reduce_map(plane, MapReduction(over="pixels")).signal.sigma_correlated
    assert bin_map(plane, BlockBin(pixels=2)).map.sigma_correlated


def test_a_block_must_leave_two_cells_in_each_direction() -> None:
    plane = image(np.ones((4, 6)))
    assert bin_map(plane, BlockBin(pixels=2, points=3)).map.plane().shape == (2, 2)
    for blocks in (BlockBin(pixels=3), BlockBin(points=4)):
        with pytest.raises(PrepInputError, match="needs two in each direction"):
            bin_map(plane, blocks)


def test_a_map_with_two_coordinates_is_no_image() -> None:
    flat = image(np.ones((4, 3)))
    second = MapCoordinate(name="y", unit="px", values=np.zeros(4))
    grid = SignalMap.model_validate(
        {name: getattr(flat, name) for name in SignalMap.model_fields if name != "coordinates"}
        | {"coordinates": (*flat.coordinates, second)}
    )
    assert reduce_map(grid, MapReduction(over="pixels")).signal.values.tolist() == [4.0] * 3
    for refused in (
        lambda: reduce_map(grid, MapReduction(over="axis")),
        lambda: bin_map(grid, BlockBin()),
    ):
        with pytest.raises(PrepInputError, match="is no image"):
            refused()
