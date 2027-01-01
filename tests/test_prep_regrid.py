"""Regrid: linear interpolation and block binning with exact sigma propagation."""

from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.interpolate import interp1d
from scipy.stats import binned_statistic
from tests.prep_signals import fetcher, prepared, raw

from spectrafit.prep.base import PrepInputError, ReportedPreview
from spectrafit.prep.interpolation import UniformAxis, interpolate
from spectrafit.prep.regrid import BinFactor, Regrid, _plane, block_mean_2d, regrid_signal
from spectrafit.project import content_hash
from spectrafit.signal import CoordinateError, GridError

ZERO = "sha256:" + "00" * 32


def _bin(source: str, method: str, factor: int, edge: str = "drop") -> Regrid:
    return Regrid.model_validate(
        {
            "source": source,
            "method": method,
            "target": {"kind": "factor", "factor": [factor]},
            "edge": edge,
        }
    )


def _linear(source: str, start: float, stop: float, step: float) -> Regrid:
    target = {"kind": "uniform", "start": start, "stop": stop, "step": step}
    return Regrid.model_validate({"source": source, "method": "linear", "target": target})


# --- binning -------------------------------------------------------------------------------


def test_bin_by_4_on_white_noise_halves_sigma_and_the_scatter_agrees() -> None:
    rng = np.random.default_rng(3)
    signal = raw(np.arange(10_000) * 0.1, rng.normal(0.0, 1.0, 10_000), np.ones(10_000))
    out, report = regrid_signal(_bin(content_hash(signal), "bin_mean", 4), signal)
    assert out.axis.size == 2500
    assert out.sigma is not None
    assert np.median(out.sigma) == 0.5  # sqrt(4 * 1) / 4 is exact
    assert report.empirical_se_ratio == pytest.approx(1.0, abs=0.05)
    assert out.values.std() == pytest.approx(0.5, rel=0.05)


def test_the_x_of_a_block_is_the_mean_of_its_x_on_a_non_uniform_axis() -> None:
    signal = raw([0.0, 1.0, 3.0, 6.0], [1.0, 1.0, 1.0, 1.0])
    out, _ = regrid_signal(_bin(content_hash(signal), "bin_mean", 2), signal)
    assert out.axis.tolist() == [0.5, 4.5]


def test_a_factor_of_zero_or_two_factors_are_refused_before_anything_runs() -> None:
    with pytest.raises(ValidationError):
        BinFactor(factor=(0,))
    with pytest.raises(ValidationError):
        BinFactor(factor=())
    with pytest.raises(ValidationError, match="only one bin factor"):
        Regrid.model_validate(
            {"source": ZERO, "method": "bin_mean", "target": {"kind": "factor", "factor": [4, 4]}}
        )


def test_the_target_must_suit_the_method() -> None:
    with pytest.raises(ValidationError, match="linear needs a uniform target axis"):
        Regrid.model_validate(
            {"source": ZERO, "method": "linear", "target": {"kind": "factor", "factor": [2]}}
        )
    uniform = {"kind": "uniform", "start": 0.0, "stop": 1.0, "step": 0.1}
    with pytest.raises(ValidationError, match="bin factor"):
        Regrid.model_validate({"source": ZERO, "method": "bin_sum", "target": uniform})


def test_edge_drop_removes_the_short_block_and_partial_keeps_it_with_its_own_n() -> None:
    values = np.arange(10.0)
    signal = raw(np.arange(10.0), values, np.ones(10))
    dropped, drop_report = regrid_signal(_bin(content_hash(signal), "bin_mean", 4), signal)
    assert dropped.values.tolist() == [1.5, 5.5]
    assert (drop_report.n_in, drop_report.n_out, drop_report.n_short_blocks) == (10, 2, 0)
    kept, keep_report = regrid_signal(_bin(content_hash(signal), "bin_mean", 4, "partial"), signal)
    assert kept.values.tolist() == [1.5, 5.5, 8.5]
    assert kept.axis.tolist() == [1.5, 5.5, 8.5]
    assert kept.sigma is not None
    assert kept.sigma.tolist() == pytest.approx([0.5, 0.5, np.sqrt(2.0) / 2.0])
    assert (keep_report.n_out, keep_report.n_short_blocks) == (3, 1)


def test_bin_sum_adds_and_adds_the_variances() -> None:
    signal = raw(np.arange(6.0), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3.0, 4.0, 1.0, 1.0, 2.0, 2.0])
    out, _ = regrid_signal(_bin(content_hash(signal), "bin_sum", 2), signal)
    assert out.values.tolist() == [3.0, 7.0, 11.0]
    assert out.sigma is not None
    assert out.sigma.tolist() == pytest.approx([5.0, np.sqrt(2.0), np.sqrt(8.0)])


def test_masked_points_leave_their_block_and_an_empty_block_is_masked_with_nulls() -> None:
    values = np.array([1.0, 100.0, 3.0, 4.0, np.nan, np.nan, 7.0, 9.0])
    sigma = np.array([1.0, 1.0, 1.0, 1.0, np.nan, np.nan, 2.0, 2.0])
    signal = prepared(np.arange(8.0), values, sigma=sigma, masked=(1, 4, 5))
    out, report = regrid_signal(_bin(content_hash(signal), "bin_mean", 2), signal)
    assert out.masked == (2,)
    assert out.values[0] == 1.0
    assert out.axis[0] == 0.0  # the x of the points that stay
    assert out.axis[2] == 4.5  # an empty block keeps the mean of all its x
    assert np.isnan(out.values[2])
    assert out.sigma is not None
    assert np.isnan(out.sigma[2])
    assert out.sigma[0] == 1.0
    assert out.sigma[3] == pytest.approx(np.sqrt(8.0) / 2.0)
    assert (report.n_masked_out, report.n_short_blocks) == (1, 2)


def test_the_old_mask_counts_and_birge_do_not_follow_the_points() -> None:
    signal = prepared(
        np.arange(4.0),
        [1.0, 2.0, 3.0, 4.0],
        n_contrib=(2, 2, 2, 2),
        birge=[1.0, 1.0, 1.0, 1.0],
    )
    out, _ = regrid_signal(_bin(content_hash(signal), "bin_mean", 2), signal)
    assert (out.masked, out.n_contrib, out.birge) == ((), (), None)


def test_binning_that_leaves_fewer_than_two_points_is_refused() -> None:
    signal = raw([0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
    for edge in ("drop", "partial"):
        with pytest.raises(PrepInputError) as error:
            regrid_signal(_bin(content_hash(signal), "bin_mean", 4, edge), signal)
        assert "output points. Next step: use a smaller factor; a signal needs 2 points." in str(
            error.value
        )
    out, _ = regrid_signal(_bin(content_hash(signal), "bin_mean", 2, "partial"), signal)
    assert out.values.tolist() == [1.5, 3.0]


@given(
    st.integers(2, 6),
    st.lists(st.floats(-100, 100), min_size=12, max_size=60),
    st.sampled_from(["bin_mean", "bin_sum"]),
)
@settings(max_examples=40)
def test_bins_equal_scipy_binned_statistic(factor: int, values: list[float], method: str) -> None:
    n = len(values) // factor * factor
    signal = raw(np.arange(len(values)) * 1.0, values)
    out, _ = regrid_signal(_bin(content_hash(signal), method, factor), signal)
    edges = np.arange(0, n + 1, factor) - 0.5
    statistic = "mean" if method == "bin_mean" else "sum"
    oracle = binned_statistic(np.arange(n), np.asarray(values)[:n], statistic, bins=edges)
    assert np.allclose(out.values, oracle.statistic, rtol=1e-12, atol=1e-9)
    expected_x = binned_statistic(np.arange(n), np.arange(n), "mean", bins=edges).statistic
    assert np.allclose(out.axis, expected_x, rtol=1e-12)


# --- linear --------------------------------------------------------------------------------


def test_linear_regrids_onto_a_uniform_axis_and_propagates_sigma() -> None:
    signal = raw([0.0, 1.0, 3.0], [0.0, 10.0, 30.0], [1.0, 2.0, 4.0])
    out, report = regrid_signal(_linear(content_hash(signal), 0.0, 3.0, 0.5), signal)
    assert out.axis.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    assert out.values.tolist() == pytest.approx([0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
    assert out.sigma is not None
    assert out.sigma[1] == pytest.approx(np.sqrt(0.25 * 1.0 + 0.25 * 4.0))
    assert out.sigma[3] == pytest.approx(np.sqrt(0.75**2 * 4.0 + 0.25**2 * 16.0))
    assert (out.sigma[0], out.sigma[2], out.sigma[-1]) == (1.0, 2.0, 4.0)
    assert out.sigma_correlated is True
    assert report.n_masked_out == 0


def test_linear_never_extrapolates() -> None:
    signal = raw([0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
    with pytest.raises(CoordinateError, match="outside axis"):
        regrid_signal(_linear(content_hash(signal), 0.0, 2.5, 0.5), signal)
    with pytest.raises(CoordinateError, match="outside axis"):
        regrid_signal(_linear(content_hash(signal), -0.5, 2.0, 0.5), signal)


def test_linear_never_interpolates_across_a_masked_point() -> None:
    values = np.array([0.0, 1.0, np.nan, 3.0, 4.0])
    signal = prepared(np.arange(5.0), values, masked=(2,))
    out, report = regrid_signal(_linear(content_hash(signal), 0.0, 4.0, 0.5), signal)
    # targets 1.5, 2.0, 2.5 lean on the masked point; 1.0 and 3.0 sit on real points
    assert out.axis.tolist()[3:6] == [1.5, 2.0, 2.5]
    assert out.masked == (3, 4, 5)
    assert out.values[2] == 1.0
    assert out.values[6] == 3.0
    assert report.n_masked_out == 3
    assert np.isnan(out.values[4])


def test_a_target_on_a_masked_point_is_masked() -> None:
    signal = prepared([0.0, 1.0, 2.0], [0.0, np.nan, 2.0], masked=(1,))
    out, _ = regrid_signal(_linear(content_hash(signal), 0.0, 2.0, 1.0), signal)
    assert out.masked == (1,)


@st.composite
def _steps_and_target_step(draw: st.DrawFn) -> tuple[list[float], float]:
    # step <= span keeps two grid points; `uniform_grid` raises GridError below that.
    steps = draw(st.lists(st.floats(0.1, 2.0), min_size=3, max_size=29))
    span = float(np.sum(steps))
    return steps, draw(st.floats(0.05, min(0.4, span)))


@given(_steps_and_target_step(), st.lists(st.floats(-50, 50), min_size=30, max_size=30))
@settings(max_examples=40)
def test_linear_equals_scipy_interp1d(case: tuple[list[float], float], values: list[float]) -> None:
    steps, step = case
    axis = np.r_[0.0, np.cumsum(steps)]
    y = np.asarray(values[: axis.size])
    signal = raw(axis, y)
    target = UniformAxis(start=0.0, stop=float(axis[-1]), step=step)
    out, _ = regrid_signal(_linear(content_hash(signal), 0.0, float(axis[-1]), step), signal)
    assert np.allclose(out.values, interp1d(axis, y)(target.points()), rtol=1e-12, atol=1e-9)


def test_a_linear_target_grid_with_fewer_than_two_points_is_refused() -> None:
    signal = raw([0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
    with pytest.raises(GridError) as error:
        regrid_signal(_linear(content_hash(signal), 0.0, 2.0, 3.0), signal)
    assert "has fewer than 2 points" in str(error.value)
    assert "Next step: give a step smaller than the range 2." in str(error.value)


def test_linear_on_a_descending_axis_gives_an_ascending_one() -> None:
    signal = raw([3.0, 2.0, 0.0], [30.0, 20.0, 0.0])
    out, _ = regrid_signal(_linear(content_hash(signal), 0.0, 3.0, 1.0), signal)
    assert out.axis.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert out.values.tolist() == pytest.approx([0.0, 10.0, 20.0, 30.0])


def test_the_uniform_axis_is_validated() -> None:
    for kwargs in (
        {"start": 1.0, "stop": 1.0, "step": 0.1},
        {"start": 0.0, "stop": 1.0, "step": 0.0},
        {"start": 0.0, "stop": float("inf"), "step": 0.1},
    ):
        with pytest.raises(ValidationError):
            UniformAxis.model_validate(kwargs)
    with pytest.raises(GridError, match="over the cap"):
        UniformAxis(start=0.0, stop=1.0, step=1e-3, max_points=10).points()


def test_interpolate_leaves_the_sigma_out_when_there_is_none() -> None:
    values, sigma, usable = interpolate(
        np.array([0.0, 1.0]), np.array([0.0, 2.0]), None, np.zeros(2, dtype=bool), np.array([0.5])
    )
    assert (values.tolist(), sigma, usable.tolist()) == ([1.0], None, [True])


# --- the step ------------------------------------------------------------------------------


def test_lineage_units_and_the_preview() -> None:
    signal = raw(np.arange(8.0), np.arange(8.0), axis_unit="keV", value_unit="counts")
    step = _bin(content_hash(signal), "bin_sum", 2)
    preview = step.run(fetcher(signal))
    assert isinstance(preview, ReportedPreview)
    assert preview.signal.parents == (content_hash(signal),)
    assert preview.signal.operation.name == "regrid"
    assert (preview.signal.axis_unit, preview.signal.value_unit) == ("keV", "counts")
    assert preview.content_id == content_hash(preview.signal)
    assert preview.report.n_out == 4


def test_the_source_must_be_the_one_the_step_names() -> None:
    signal = raw(np.arange(8.0), np.arange(8.0))
    with pytest.raises(PrepInputError, match="but its source is"):
        regrid_signal(_bin(ZERO, "bin_mean", 2), signal)
    with pytest.raises(PrepInputError, match="but its source is"):
        regrid_signal(_linear(ZERO, 0.0, 7.0, 1.0), signal)


# --- cases that pin the arithmetic (for mutation testing) --------------------------


@pytest.mark.parametrize("method", ["bin_mean", "bin_sum"])
def test_the_pooled_scatter_ratio_by_hand(method: str) -> None:
    # blocks (0, 2) and (4, 6), sigma 1: s^2 = 2 in both. The mean has SE^2 = s^2 / 2 = 1
    # against sigma_prop^2 = 2 / 4; the sum has SE^2 = 2 s^2 = 4 against 2: sqrt(2) either way.
    signal = raw(np.arange(4.0), [0.0, 2.0, 4.0, 6.0], np.ones(4))
    _, report = regrid_signal(_bin(content_hash(signal), method, 2), signal)
    assert report.empirical_se_ratio == pytest.approx(2.0**0.5, rel=1e-12)


def test_the_scatter_ratio_counts_the_unmasked_points_of_each_block() -> None:
    values = np.array([0.0, 2.0, 99.0, 4.0, 7.0, 7.0])
    sigma = np.array([1.0, 1.0, np.nan, 1.0, 1.0, 1.0])
    signal = prepared(np.arange(6.0), values, sigma=sigma, masked=(2,))
    out, report = regrid_signal(_bin(content_hash(signal), "bin_mean", 3), signal)
    assert out.values.tolist() == [1.0, 6.0]
    # block 0: n = 2, s^2 = 2, SE^2 = 1, sigma_prop^2 = 1/2; block 1: n = 3, s^2 = 3, SE^2 = 1,
    # sigma_prop^2 = 1/3
    assert report.empirical_se_ratio == pytest.approx(np.sqrt((2.0 + 3.0) / 2.0), rel=1e-12)


def test_blocks_of_one_point_have_no_scatter_ratio() -> None:
    signal = raw(np.arange(4.0), [0.0, 2.0, 4.0, 6.0], np.ones(4))
    assert (
        regrid_signal(_bin(content_hash(signal), "bin_mean", 1), signal)[1].empirical_se_ratio
        is None
    )


def test_an_all_masked_short_last_block_sits_at_the_mean_of_its_real_points() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, np.nan]
    signal = prepared(np.arange(7.0), values, masked=(6,))
    out, report = regrid_signal(_bin(content_hash(signal), "bin_mean", 3, "partial"), signal)
    assert out.axis.tolist() == [1.0, 4.0, 6.0]
    assert out.masked == (2,)
    assert report.n_short_blocks == 1


def test_the_counts_and_birge_of_the_input_never_follow_a_regrid_of_the_same_size() -> None:
    signal = prepared(
        np.arange(4.0), [1.0, 2.0, 3.0, 4.0], n_contrib=(2, 2, 2, 2), birge=[1.0, 1.0, 1.0, 1.0]
    )
    same_points, _ = regrid_signal(_bin(content_hash(signal), "bin_mean", 1), signal)
    assert (same_points.n_contrib, same_points.birge) == ((), None)
    resampled, _ = regrid_signal(_linear(content_hash(signal), 0.0, 3.0, 1.0), signal)
    assert (resampled.n_contrib, resampled.birge) == ((), None)


def _oracle_block_means(
    values: list[list[float]], factor: tuple[int, int], *, partial: bool
) -> list[list[float]]:
    """Block means by plain loops, one block at a time: the independent reference.

    Args:
        values (list[list[float]]): The map, row by row.
        factor (tuple[int, int]): Cells per block along rows and columns.
        partial (bool): Keep the short edge blocks instead of dropping them.

    Returns:
        list[list[float]]: The block means.
    """
    rows, cols = len(values), len(values[0])
    out = []
    for r0 in range(0, rows, factor[0]):
        if r0 + factor[0] > rows and not partial:
            continue
        line = []
        for c0 in range(0, cols, factor[1]):
            if c0 + factor[1] > cols and not partial:
                continue
            cells = [
                values[r][c]
                for r in range(r0, min(r0 + factor[0], rows))
                for c in range(c0, min(c0 + factor[1], cols))
            ]
            line.append(sum(cells) / len(cells))
        out.append(line)
    return out


def test_a_1000_by_1000_map_binned_4_by_4_gives_250_by_250_with_sigma_over_4() -> None:
    rng = np.random.default_rng(5)
    values = rng.normal(0.0, 1.0, (1000, 1000))
    out = block_mean_2d(values, np.ones((1000, 1000)), factor=(4, 4))
    assert out.values.shape == (250, 250)
    assert out.sigma is not None
    assert out.sigma.shape == (250, 250)
    assert np.all(out.sigma == 0.25)  # sqrt(16 * 1) / 16 is exact
    assert out.values.std() == pytest.approx(0.25, rel=0.02)  # the scatter agrees with sigma / 4
    assert out.edge == "drop"  # the edge-block policy is recorded, also when no edge block exists
    assert (out.shape_in, out.shape_out) == ((1000, 1000), (250, 250))
    assert (out.n_dropped_rows, out.n_dropped_cols, out.n_short_blocks) == (0, 0, 0)
    assert np.all(out.n_cells == 16)


def test_the_block_means_of_a_4_by_5_map_by_hand_with_the_edge_dropped() -> None:
    """Values 10 r + c in 2 x 2 blocks; the fifth column is the edge and is dropped.

    Block (0, 0) holds 0, 1, 10, 11 (mean 5.5), block (0, 1) holds 2, 3, 12, 13 (7.5); the second
    block row holds 20, 21, 30, 31 (25.5) and 22, 23, 32, 33 (27.5).
    """
    values = np.array([[10.0 * r + c for c in range(5)] for r in range(4)])
    out = block_mean_2d(values, factor=(2, 2))
    assert out.values.tolist() == [[5.5, 7.5], [25.5, 27.5]]
    assert out.sigma is None
    assert (out.edge, out.n_dropped_rows, out.n_dropped_cols) == ("drop", 0, 1)
    assert (out.shape_in, out.shape_out, out.n_short_blocks) == ((4, 5), (2, 2), 0)


def test_partial_edge_blocks_by_hand_keep_their_own_cell_count_and_sigma() -> None:
    """A 3 x 5 map in 2 x 2 blocks has edge blocks of 1 x 2, 2 x 1 and 1 x 1 cells.

    Sigma per block: (0, 0) is sqrt(1 + 4 + 4 + 9) / 4; (1, 0) holds cells (2, 0) and (2, 1)
    with sigma 3 and 4, so sqrt(9 + 16) / 2; (0, 2) holds (0, 4) and (1, 4) with sigma 5 and
    6; (1, 2) is the single cell (2, 4) with sigma 7.
    """
    values = np.array([[10.0 * r + c for c in range(5)] for r in range(3)])
    sigma = np.array([[1.0 + r + c for c in range(5)] for r in range(3)])
    out = block_mean_2d(values, sigma, factor=(2, 2), edge="partial")
    assert out.values.tolist() == [[5.5, 7.5, 9.0], [20.5, 22.5, 24.0]]
    assert out.sigma is not None
    assert out.sigma[0, 0] == pytest.approx(np.sqrt(18.0) / 4.0, rel=1e-14)
    assert out.sigma[1, 0] == pytest.approx(5.0 / 2.0, rel=1e-14)
    assert out.sigma[0, 2] == pytest.approx(np.sqrt(25.0 + 36.0) / 2.0, rel=1e-14)
    assert out.sigma[1, 2] == 7.0
    assert out.n_cells.tolist() == [[4, 4, 2], [2, 2, 1]]
    assert out.n_cells.dtype == np.int64
    assert (out.edge, out.shape_out, out.n_short_blocks) == ("partial", (2, 3), 4)
    assert (out.n_dropped_rows, out.n_dropped_cols) == (0, 0)


def test_masked_cells_leave_their_block_and_an_empty_block_is_nan_and_masked() -> None:
    """Block 0 keeps cells 1, 3, 4; block 1 has no cell left; block 2 keeps 5 and 6."""
    values = np.array([[1.0, 100.0, 7.0, 8.0, 5.0, 6.0], [3.0, 4.0, 9.0, 9.0, np.nan, np.nan]])
    sigma = np.array([[1.0, 1.0, 1.0, 1.0, 2.0, 2.0], [1.0, 1.0, 1.0, 1.0, np.nan, np.nan]])
    masked = np.array(
        [
            [False, True, True, True, False, False],
            [False, False, True, True, True, True],
        ]
    )
    out = block_mean_2d(values, sigma, factor=(2, 2), masked=masked)
    assert out.n_cells.tolist() == [[3, 0, 2]]
    assert out.values[0, 0] == pytest.approx(8.0 / 3.0, rel=1e-14)
    assert np.isnan(out.values[0, 1])
    assert out.values[0, 2] == 5.5
    assert out.sigma is not None
    assert out.sigma[0, 0] == pytest.approx(np.sqrt(3.0) / 3.0, rel=1e-14)
    assert np.isnan(out.sigma[0, 1])
    assert out.sigma[0, 2] == pytest.approx(np.sqrt(8.0) / 2.0, rel=1e-14)
    assert (out.n_masked_out, out.n_short_blocks) == (1, 3)  # every block here lacks cells


def _maps(
    max_blocks: int = 5, max_factor: int = 4
) -> st.SearchStrategy[tuple[tuple[int, int], np.ndarray]]:
    """Draw a factor and a map with a whole number of blocks along each axis.

    Args:
        max_blocks (int): Most blocks along an axis.
        max_factor (int): Largest factor along an axis.

    Returns:
        st.SearchStrategy[tuple[tuple[int, int], np.ndarray]]: (factor, map) pairs.
    """

    def build(
        shape: tuple[int, int, int, int],
    ) -> st.SearchStrategy[tuple[tuple[int, int], np.ndarray]]:
        fr, fc, br, bc = shape
        grid = st.lists(
            st.lists(st.floats(-100, 100), min_size=fc * bc, max_size=fc * bc),
            min_size=fr * br,
            max_size=fr * br,
        )
        return grid.map(lambda rows: ((fr, fc), np.asarray(rows, dtype=np.float64)))

    return st.tuples(
        st.integers(1, max_factor),
        st.integers(1, max_factor),
        st.integers(1, max_blocks),
        st.integers(1, max_blocks),
    ).flatmap(build)


@given(_maps())
@settings(max_examples=60)
def test_the_mean_of_the_block_means_of_an_evenly_divisible_map_is_the_map_mean(
    case: tuple[tuple[int, int], np.ndarray],
) -> None:
    factor, values = case
    for edge in ("drop", "partial"):  # no edge block exists, so the policy cannot matter
        out = block_mean_2d(values, factor=factor, edge=edge)
        assert out.values.mean() == pytest.approx(values.mean(), rel=1e-9, abs=1e-9)
        assert out.n_short_blocks == 0
        assert (out.n_dropped_rows, out.n_dropped_cols) == (0, 0)


@given(
    st.integers(1, 4),
    st.integers(1, 4),
    st.lists(st.lists(st.floats(-100, 100), min_size=9, max_size=9), min_size=7, max_size=7),
)
@settings(max_examples=60)
def test_block_means_equal_the_loop_oracle_and_partial_blocks_weigh_back_to_the_mean(
    fr: int, fc: int, rows: list[list[float]]
) -> None:
    values = np.asarray(rows, dtype=np.float64)
    for edge in ("drop", "partial"):
        out = block_mean_2d(values, factor=(fr, fc), edge=edge)
        oracle = _oracle_block_means(rows, (fr, fc), partial=edge == "partial")
        assert np.allclose(out.values, oracle, rtol=1e-12, atol=1e-9)
    kept = block_mean_2d(values, factor=(fr, fc), edge="partial")
    # every cell sits in exactly one block, so the cell-count-weighted block means give the mean
    weighted = (kept.values * kept.n_cells).sum() / kept.n_cells.sum()
    assert kept.n_cells.sum() == values.size
    assert weighted == pytest.approx(values.mean(), rel=1e-9, abs=1e-9)
    dropped = block_mean_2d(values, factor=(fr, fc))
    assert dropped.n_dropped_rows == 7 % fr
    assert dropped.n_dropped_cols == 9 % fc


@given(st.floats(0.01, 100.0), st.integers(1, 5), st.integers(1, 5))
@settings(max_examples=30)
def test_a_constant_sigma_becomes_sigma_over_the_root_of_the_cells_of_a_block(
    sigma: float, fr: int, fc: int
) -> None:
    out = block_mean_2d(
        np.zeros((5 * fr, 5 * fc)), np.full((5 * fr, 5 * fc), sigma), factor=(fr, fc)
    )
    assert out.sigma is not None
    assert np.allclose(out.sigma, sigma / np.sqrt(fr * fc), rtol=1e-12)


def test_the_block_mean_refuses_what_it_cannot_bin_and_says_what_to_do() -> None:
    """Each refusal names a next step; a partial edge keeps the map that drop refuses."""
    flat = np.ones(8)
    cases = (
        (lambda: block_mean_2d(flat, factor=(2, 2)), "2-D"),
        (lambda: block_mean_2d(np.ones((4, 4)), np.ones((4, 5)), factor=(2, 2)), "shape"),
        (lambda: block_mean_2d(np.ones((4, 4)), factor=(5, 2)), "no complete block"),
        (lambda: block_mean_2d(np.ones((4, 4)), factor=(0, 2)), "at least 1"),
        (
            lambda: block_mean_2d(
                np.ones((4, 4)), masked=np.zeros((2, 2), dtype=bool), factor=(2, 2)
            ),
            "shape",
        ),
        (lambda: block_mean_2d(np.array([[1.0, np.nan], [1.0, 1.0]]), factor=(2, 2)), "not finite"),
    )
    for build, word in cases:
        with pytest.raises(PrepInputError, match=word) as error:
            build()
        assert "Next step:" in str(error.value)
    assert block_mean_2d(np.ones((4, 4)), factor=(5, 2), edge="partial").values.shape == (1, 2)


def test_the_regrid_step_still_takes_one_factor_while_the_array_function_takes_two() -> None:
    with pytest.raises(ValidationError, match="only one bin factor"):
        Regrid.model_validate(
            {"source": ZERO, "method": "bin_mean", "target": {"kind": "factor", "factor": [2, 2]}}
        )
    assert block_mean_2d(np.ones((4, 4)), factor=(2, 2)).values.shape == (2, 2)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (
            lambda: block_mean_2d(np.ones(8), factor=(2, 2)),
            "values has 1 dimensions. Next step: give a 2-D array.",
        ),
        (
            lambda: block_mean_2d(np.ones((4, 4)), np.ones((4, 5)), factor=(2, 2)),
            (
                "sigma has shape (4, 5), the values have shape (4, 4). "
                "Next step: give sigma the shape (4, 4)."
            ),
        ),
        (
            lambda: block_mean_2d(np.ones((4, 4)), masked=np.zeros((2, 2)), factor=(2, 2)),
            (
                "masked has shape (2, 2), the values have shape (4, 4). "
                "Next step: give masked the shape (4, 4)."
            ),
        ),
        (
            lambda: block_mean_2d(np.ones((4, 4)), factor=(0, 2)),
            "factor (0, 2) is below 1. Next step: give each factor at least 1.",
        ),
        (
            lambda: block_mean_2d(np.ones((4, 4)), factor=(5, 2)),
            (
                "no complete block of (5, 2) fits in a map of shape (4, 4). "
                "Next step: use a smaller factor or edge='partial'."
            ),
        ),
        (
            lambda: block_mean_2d(np.array([[1.0, np.nan], [1.0, 1.0]]), factor=(2, 2)),
            (
                "an unmasked cell is not finite, or its sigma is negative. "
                "Next step: mask the cell before binning."
            ),
        ),
    ],
    ids=["not-2d", "sigma-shape", "masked-shape", "factor-below-1", "no-block", "not-finite"],
)
def test_each_block_mean_refusal_names_the_argument_and_the_next_step(
    build: Callable[[], object], message: str
) -> None:
    with pytest.raises(PrepInputError) as error:
        build()
    assert str(error.value) == message


def test_a_sigma_must_be_finite_and_not_negative_where_the_values_are() -> None:
    """Zero sigma is allowed; a negative one or a NaN value next to a finite sigma is not."""
    values = np.ones((2, 2))
    out = block_mean_2d(values, np.zeros((2, 2)), factor=(2, 2))
    assert out.sigma is not None
    assert out.sigma.tolist() == [[0.0]]
    with pytest.raises(PrepInputError, match="sigma is negative"):
        block_mean_2d(values, np.array([[1.0, -1.0], [1.0, 1.0]]), factor=(2, 2))
    with pytest.raises(PrepInputError, match="not finite"):
        block_mean_2d(np.array([[1.0, np.nan], [1.0, 1.0]]), np.ones((2, 2)), factor=(2, 2))


def test_an_uneven_factor_is_recorded_as_given() -> None:
    out = block_mean_2d(np.arange(24.0).reshape(4, 6), factor=(2, 3))
    assert out.factor == (2, 3)
    assert out.values.tolist() == [[4.0, 7.0], [16.0, 19.0]]


def test_a_factor_with_three_entries_is_refused() -> None:
    with pytest.raises(ValueError, match="zip"):
        block_mean_2d(np.ones((4, 4)), factor=(2, 2, 2))  # ty: ignore[invalid-argument-type]  wrong arity on purpose


def test_a_plane_of_integers_is_copied_to_float64() -> None:
    plane = _plane([[1, 2], [3, 4]], "values")
    assert plane.dtype == np.float64
    assert plane.tolist() == [[1.0, 2.0], [3.0, 4.0]]
