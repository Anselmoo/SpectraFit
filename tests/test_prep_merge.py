"""Merge: the union range, scans per point and the Birge ratio per point."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.interpolate import interp1d
from tests.prep_signals import ZERO, fetcher, prepared, raw

from spectrafit.prep.base import PrepInputError, ReportedPreview
from spectrafit.prep.interpolation import UniformAxis
from spectrafit.prep.merge import Merge, UnionGrid, merge_signals
from spectrafit.project import PreparedSignal, RawSignal, content_hash
from spectrafit.signal import AxisError, GridError


def _merge(*signals: RawSignal | PreparedSignal, **options: object) -> Merge:
    return Merge.model_validate({"sources": [content_hash(s) for s in signals], **options})


def _scan(x0: float, x1: float, seed: int, step: float = 0.1, sigma: float = 1.0) -> RawSignal:
    count = int((x1 - x0) / step + 0.5) + 1
    rng = np.random.default_rng(seed)
    return raw(x0 + step * np.arange(count), rng.normal(0.0, sigma, count), np.full(count, sigma))


# --- counts and sigma ------------------------------------------------------------------------


def test_two_half_overlapping_scans_count_one_or_two_and_sigma_grows_by_root_two() -> None:
    a, b = _scan(0.0, 10.0, 1), _scan(5.0, 15.0, 2)
    out, report = merge_signals(_merge(a, b, weighting="equal"), (a, b))
    assert set(out.n_contrib) == {1, 2}
    assert out.sigma is not None
    n = np.asarray(out.n_contrib)
    only_one, both = out.axis < 4.9, (out.axis > 5.1) & (out.axis < 9.9)
    ratio = np.median(out.sigma[only_one]) / np.median(out.sigma[both])
    assert ratio == pytest.approx(np.sqrt(2.0), rel=1e-9)
    assert "N_CONTRIB_VARIES" in report.warnings
    assert (report.n_contrib_min, report.n_contrib_max) == (1, 2)
    assert n[only_one].max() == 1
    assert n[both].min() == 2
    assert out.axis[0] == 0.0
    assert out.axis[-1] == pytest.approx(15.0)
    assert not report.identical_grids
    assert out.sigma_correlated


def test_a_scan_contributes_only_inside_its_own_range() -> None:
    a = raw([0.0, 1.0, 2.0], [10.0, 10.0, 10.0], [1.0, 1.0, 1.0])
    b = raw([1.0, 2.0, 3.0], [20.0, 20.0, 20.0], [1.0, 1.0, 1.0])
    out, _ = merge_signals(_merge(a, b, weighting="equal"), (a, b))
    assert out.axis.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert out.n_contrib == (1, 2, 2, 1)
    assert out.values.tolist() == [10.0, 15.0, 15.0, 20.0]


def test_a_point_without_a_contributor_is_masked_with_null_value_and_sigma() -> None:
    a, b = _scan(0.0, 5.0, 1), _scan(10.0, 15.0, 2)
    step = _merge(
        a, b, weighting="equal", grid={"kind": "uniform", "start": 0.0, "stop": 15.0, "step": 0.1}
    )
    out, report = merge_signals(step, (a, b))
    gap = np.asarray(out.n_contrib) == 0
    assert gap.sum() > 40
    assert out.sigma is not None
    assert np.isnan(out.sigma[gap]).all()
    assert np.isnan(out.values[gap]).all()
    assert set(np.flatnonzero(gap)) <= set(out.masked)
    assert np.isfinite(out.sigma[~gap]).all()
    assert report.n_contrib_min == 0


def test_min_contrib_masks_points_with_fewer_scans_but_keeps_their_values() -> None:
    a = raw([0.0, 1.0, 2.0], [10.0, 10.0, 10.0], [1.0, 1.0, 1.0])
    b = raw([1.0, 2.0, 3.0], [20.0, 20.0, 20.0], [1.0, 1.0, 1.0])
    out, _ = merge_signals(_merge(a, b, weighting="equal", min_contrib=2), (a, b))
    assert out.masked == (0, 3)
    assert out.values.tolist() == [10.0, 15.0, 15.0, 20.0]


# --- the arithmetic --------------------------------------------------------------------------


def test_inverse_variance_mean_sigma_and_birge_by_hand() -> None:
    a = raw([0.0, 1.0], [1.0, 1.0], [1.0, 1.0])
    b = raw([0.0, 1.0], [3.0, 3.0], [2.0, 2.0])
    out, report = merge_signals(_merge(a, b), (a, b))
    assert out.values.tolist() == pytest.approx([1.4, 1.4])
    assert out.sigma is not None
    assert out.sigma.tolist() == pytest.approx([1.0 / np.sqrt(1.25)] * 2)
    chi2 = (0.4**2) / 1.0 + (1.6**2) / 4.0
    assert out.birge is not None
    assert out.birge.tolist() == pytest.approx([np.sqrt(chi2)] * 2)
    assert report.birge_global == pytest.approx(np.sqrt(chi2))


def test_equal_weights_and_the_birge_ratio_of_three_scans() -> None:
    scans = tuple(raw([0.0, 1.0], [v, v], [1.0, 1.0]) for v in (1.0, 2.0, 6.0))
    out, _ = merge_signals(_merge(*scans, weighting="equal"), scans)
    assert out.values.tolist() == [3.0, 3.0]
    assert out.sigma is not None
    assert out.sigma.tolist() == pytest.approx([np.sqrt(3.0) / 3.0] * 2)
    assert out.birge is not None
    assert out.birge.tolist() == pytest.approx([np.sqrt(14.0 / 2.0)] * 2)


def test_equal_weighting_keeps_the_birge_ratio_a_consistency_check_of_unequal_sigmas() -> None:
    # two scans of the same truth with sigma 1 and 3: consistent, so the ratio is about 1
    rng = np.random.default_rng(7)
    axis = np.arange(2000.0)
    truth = np.sin(axis / 50.0)
    scans = tuple(
        raw(axis, truth + rng.normal(0.0, s, axis.size), np.full(axis.size, s)) for s in (1.0, 3.0)
    )
    out, report = merge_signals(_merge(*scans, weighting="equal"), scans)
    assert report.birge_global == pytest.approx(1.0, rel=0.05)
    assert report.warnings == ()
    assert report.flagged_regions == ()
    assert out.values.tobytes() == np.mean([s.values for s in scans], axis=0).tobytes()
    assert out.sigma is not None
    assert out.sigma.tolist() == pytest.approx([np.sqrt(10.0) / 2.0] * axis.size)


def test_birge_is_null_where_fewer_than_two_scans_contributed() -> None:
    a, b = _scan(0.0, 3.0, 1), _scan(2.0, 5.0, 2)
    out, _ = merge_signals(_merge(a, b), (a, b))
    assert out.birge is not None
    n = np.asarray(out.n_contrib)
    assert np.isnan(out.birge[n < 2]).all()
    assert np.isfinite(out.birge[n >= 2]).all()


@given(st.integers(2, 6), st.integers(3, 40), st.integers(0, 10_000))
@settings(max_examples=40)
def test_identical_grids_equal_the_numpy_mean_bit_for_bit(k: int, n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    axis = np.sort(rng.uniform(0.0, 10.0, n)) + np.arange(n) * 1e-3
    scans = tuple(
        raw(axis, rng.normal(0.0, 1e3, n) * rng.choice([1e-9, 1.0, 1e9], n)) for _ in range(k)
    )
    out, report = merge_signals(_merge(*scans, weighting="equal"), scans)
    oracle = np.mean([s.values for s in scans], axis=0)
    assert report.identical_grids
    assert out.values.tobytes() == oracle.tobytes()
    assert out.axis.tobytes() == axis.tobytes()
    assert out.n_contrib == (k,) * n


def test_identical_grids_with_sigma_are_the_same_point_for_point_and_not_correlated() -> None:
    scans = tuple(_scan(0.0, 10.0, seed) for seed in range(5))
    out, report = merge_signals(_merge(*scans, weighting="equal"), scans)
    assert out.values.tobytes() == np.mean([s.values for s in scans], axis=0).tobytes()
    assert out.sigma is not None
    assert out.sigma.tolist() == pytest.approx([1.0 / np.sqrt(5.0)] * out.axis.size)
    assert report.identical_grids
    assert not out.sigma_correlated


def test_masked_input_points_never_contribute_and_lower_the_count() -> None:
    values = np.array([1.0, 100.0, 3.0, 4.0])
    first = prepared(np.arange(4.0), values, sigma=np.ones(4), masked=(1,))
    second = raw(np.arange(4.0), [1.0, 2.0, 3.0, 4.0], np.ones(4))
    out, _ = merge_signals(_merge(first, second, weighting="equal"), (first, second))
    assert out.n_contrib == (2, 1, 2, 2)
    assert out.values[1] == 2.0
    assert out.sigma is not None
    assert out.sigma[1] == 1.0


@given(
    st.lists(st.floats(0.05, 0.5), min_size=4, max_size=15),
    st.lists(st.floats(0.05, 0.5), min_size=4, max_size=15),
    st.integers(0, 1000),
)
@settings(max_examples=30)
def test_the_merge_equals_an_inverse_variance_mean_over_scipy_interpolation_weights(
    steps_a: list[float], steps_b: list[float], seed: int
) -> None:
    rng = np.random.default_rng(seed)
    axes = [np.r_[0.0, np.cumsum(steps_a)], np.r_[0.0, np.cumsum(steps_b)] + 0.07]
    sigmas = [rng.uniform(0.5, 2.0, x.size) for x in axes]
    scans = tuple(
        raw(x, rng.normal(0.0, 1.0, x.size), sigma) for x, sigma in zip(axes, sigmas, strict=True)
    )
    out, _ = merge_signals(_merge(*scans), scans)
    num, den = np.zeros(out.axis.size), np.zeros(out.axis.size)
    for scan, sigma in zip(scans, sigmas, strict=True):
        # the interpolation operator, found by interpolating the unit vectors
        weights = interp1d(
            scan.axis, np.eye(scan.axis.size), axis=0, bounds_error=False, fill_value=0.0
        )(out.axis)
        inside = (out.axis >= scan.axis[0]) & (out.axis <= scan.axis[-1])
        variance = (weights**2) @ sigma**2
        inverse = np.where(inside, 1.0 / np.where(inside, variance, 1.0), 0.0)
        num += inverse * (weights @ scan.values)
        den += inverse
    assert np.allclose(out.values, num / den, rtol=1e-10, atol=1e-12)
    assert out.sigma is not None
    assert np.allclose(out.sigma, 1.0 / np.sqrt(den), rtol=1e-10)


# --- the Birge ratio flags the scan that does not belong -----------------------------------


def _damaged(n: int = 6, bad: int = 4, width: int = 40) -> tuple[RawSignal, ...]:
    axis = 7100.0 + 0.1 * np.arange(301)
    scans = []
    for k in range(n):
        values = np.random.default_rng(k).normal(0.0, 1.0, axis.size)
        if k == bad:
            values[120 : 120 + width] += 8.0  # 7112.0 to 7116.0
        scans.append(raw(axis, values, np.ones(axis.size)))
    return tuple(scans)


def test_a_damaged_scan_is_named_in_the_region_it_damages() -> None:
    scans = _damaged()
    _, report = merge_signals(_merge(*scans), scans)
    assert "BIRGE_HIGH" in report.warnings
    (region,) = report.flagged_regions
    assert region.scan == 4
    assert region.x_lo <= 7114.0 <= region.x_hi


def test_a_run_of_fewer_than_five_points_is_not_a_region() -> None:
    scans = _damaged(width=4)
    _, report = merge_signals(_merge(*scans), scans)
    assert report.flagged_regions == ()
    assert "BIRGE_HIGH" not in report.warnings


def test_the_threshold_is_the_steps_own() -> None:
    scans = _damaged()
    _, report = merge_signals(_merge(*scans, birge_warn=50.0), scans)
    assert report.flagged_regions == ()


def test_with_only_two_scans_no_scan_can_be_singled_out() -> None:
    axis = np.arange(30.0)
    a = raw(axis, np.zeros(30), np.ones(30))
    b = raw(axis, np.full(30, 9.0), np.ones(30))
    _, report = merge_signals(_merge(a, b), (a, b))
    assert [r.scan for r in report.flagged_regions] == [None]
    assert report.birge_global is not None
    assert report.birge_global > 2.0


def test_birge_is_absent_without_sigma() -> None:
    axis = np.arange(5.0)
    a, b = raw(axis, np.zeros(5)), raw(axis, np.ones(5))
    out, report = merge_signals(_merge(a, b, weighting="equal"), (a, b))
    assert (out.sigma, out.birge, report.birge_global) == (None, None, None)
    assert out.values.tolist() == [0.5] * 5


# --- what is refused -----------------------------------------------------------------------


def test_inverse_variance_needs_sigma_in_every_scan() -> None:
    axis = np.arange(5.0)
    a, b = raw(axis, np.zeros(5), np.ones(5)), raw(axis, np.ones(5))
    with pytest.raises(PrepInputError) as error:
        merge_signals(_merge(a, b), (a, b))
    assert str(error.value) == (
        "inverse_variance weighting needs sigma in every source. "
        "Next step: use weighting equal, or merge scans that have sigma."
    )


@pytest.mark.parametrize(
    "grid", [{"kind": "union"}, {"kind": "uniform", "start": 0.0, "stop": 2.0, "step": 0.5}]
)
def test_a_descending_axis_is_refused_on_either_grid(grid: dict[str, object]) -> None:
    a = raw([2.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    b = raw([0.0, 1.0, 2.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    with pytest.raises(AxisError) as error:
        merge_signals(_merge(a, b, grid=grid), (a, b))
    assert str(error.value) == (
        "source 0 is descending; merge needs ascending axes. "
        "Next step: reverse the scan before merging."
    )


def test_the_grid_cap_is_the_steps_own() -> None:
    a, b = _scan(0.0, 5.0, 1), _scan(2.0, 8.0, 2)
    with pytest.raises(GridError, match="over the cap of 10"):
        merge_signals(_merge(a, b, grid={"kind": "union", "max_points": 10}), (a, b))


def test_a_given_union_step_is_used() -> None:
    a, b = _scan(0.0, 5.0, 1), _scan(2.0, 8.0, 2)
    out, _ = merge_signals(_merge(a, b, grid={"kind": "union", "step": 0.5}), (a, b))
    assert np.diff(out.axis).tolist() == pytest.approx([0.5] * (out.axis.size - 1))


def test_sources_must_be_at_least_two_different_matching_scans() -> None:
    a, b = _scan(0.0, 5.0, 1), _scan(0.0, 5.0, 2)
    with pytest.raises(ValidationError):
        Merge(sources=(content_hash(a),))
    with pytest.raises(PrepInputError, match="names the same source more than once"):
        merge_signals(Merge(sources=(content_hash(a), content_hash(a))), (a, a))
    with pytest.raises(PrepInputError, match=r"but its source 1 is"):
        merge_signals(Merge(sources=(content_hash(a), ZERO)), (a, b))


def test_units_must_agree() -> None:
    a = raw([0.0, 1.0], [1.0, 2.0], [1.0, 1.0])
    b = raw([0.0, 1.0], [1.0, 2.0], [1.0, 1.0], axis_unit="keV")
    with pytest.raises(PrepInputError, match="disagree on the axis unit"):
        merge_signals(_merge(a, b), (a, b))


def test_the_union_axis_and_target_are_validated() -> None:
    for bad in ({"kind": "union", "step": 0.0}, {"kind": "union", "max_points": 0}):
        with pytest.raises(ValidationError):
            Merge.model_validate({"sources": [ZERO, "sha256:" + "11" * 32], "grid": bad})
    assert UnionGrid().step == "smallest_input"
    assert UniformAxis(start=0.0, stop=1.0, step=0.5).points().tolist() == [0.0, 0.5, 1.0]


# --- the step ------------------------------------------------------------------------------


def test_lineage_and_the_preview() -> None:
    a, b = _scan(0.0, 5.0, 1), _scan(0.0, 5.0, 2)
    step = _merge(a, b)
    preview = step.run(fetcher(a, b))
    assert isinstance(preview, ReportedPreview)
    assert preview.signal.parents == (content_hash(a), content_hash(b))
    assert preview.signal.operation.name == "merge"
    assert preview.content_id == content_hash(preview.signal)
    assert preview.report.n_contrib_max == 2


# --- cases that pin the arithmetic (for mutation testing) --------------------------


def _layers(
    offsets: dict[tuple[int, int], dict[int, float]], n: int = 40, k: int = 6, spread: float = 1e-9
) -> tuple[RawSignal, ...]:
    # k scans of zeros with sigma 1 (a 1e-9 step apart, so no two are the same document);
    # offsets[(start, stop)][scan] is added on the run
    axis = np.arange(n) * 1.0
    scans = []
    for scan in range(k):
        values = np.full(n, spread * scan)
        for (start, stop), per_scan in offsets.items():
            values[start:stop] += per_scan.get(scan, 0.0)
        scans.append(raw(axis, values, np.ones(n)))
    return tuple(scans)


def test_equal_weights_ignore_a_different_sigma_per_scan() -> None:
    a = raw([0.0, 1.0], [1.0, 1.0], [1.0, 1.0])
    b = raw([0.0, 1.0], [3.0, 3.0], [2.0, 2.0])
    out, _ = merge_signals(_merge(a, b, weighting="equal"), (a, b))
    assert out.values.tolist() == [2.0, 2.0]
    assert out.sigma is not None
    assert out.sigma.tolist() == pytest.approx([np.sqrt(5.0) / 2.0] * 2)


def test_without_sigma_only_the_valid_scans_enter_the_mean() -> None:
    a = raw([0.0, 1.0, 2.0], [10.0, 10.0, 10.0])
    b = raw([1.0, 2.0, 3.0], [20.0, 20.0, 20.0])
    out, _ = merge_signals(_merge(a, b, weighting="equal"), (a, b))
    assert out.values.tolist() == [10.0, 15.0, 15.0, 20.0]
    masked = prepared([0.0, 1.0, 2.0], [10.0, np.nan, 10.0], masked=(1,))
    out, _ = merge_signals(_merge(masked, a, weighting="equal"), (masked, a))
    assert out.values.tolist() == [10.0, 10.0, 10.0]


def test_inverse_variance_leaves_a_gap_masked_without_a_division_by_zero() -> None:
    a, b = _scan(0.0, 5.0, 1), _scan(10.0, 15.0, 2)
    step = _merge(a, b, grid={"kind": "uniform", "start": 0.0, "stop": 15.0, "step": 0.1})
    out, _ = merge_signals(step, (a, b))
    gap = np.asarray(out.n_contrib) == 0
    assert gap.any()
    assert set(np.flatnonzero(gap)) <= set(out.masked)
    assert np.isnan(out.values[gap]).all()
    assert out.sigma is not None
    assert np.isnan(out.sigma[gap]).all()
    assert np.isfinite(out.sigma[~gap]).all()


def test_the_same_axes_merge_bit_for_bit() -> None:
    axis = np.arange(4.0)
    scans = (raw(axis, [-0.0, 1.0, -0.0, 3.0]), raw(axis, [-0.0, 2.0, -0.0, 4.0]))
    out, report = merge_signals(_merge(*scans, weighting="equal"), scans)
    assert report.identical_grids
    assert report.warnings == ()
    assert out.values.tobytes() == np.mean([s.values for s in scans], axis=0).tobytes()
    assert out.axis.tobytes() == axis.tobytes()


def test_the_flagged_threshold_is_strict_and_a_region_is_five_points_or_more() -> None:
    # three scans -2, 0, 2 (sigma 1): the Birge ratio is exactly sqrt(8 / 2) = 2
    layers = _layers({(10, 20): {0: -2.0, 2: 2.0}}, k=3, spread=0.0)
    _, report = merge_signals(_merge(*layers, weighting="equal"), layers)
    assert report.flagged_regions == ()
    _, report = merge_signals(_merge(*layers, weighting="equal", birge_warn=1.999), layers)
    assert [(r.x_lo, r.x_hi) for r in report.flagged_regions] == [(10.0, 19.0)]
    five = _layers({(10, 15): {0: -2.0, 2: 2.0}}, k=3, spread=0.0)
    _, report = merge_signals(_merge(*five, weighting="equal", birge_warn=1.999), five)
    assert [(r.x_lo, r.x_hi) for r in report.flagged_regions] == [(10.0, 14.0)]
    four = _layers({(10, 14): {0: -2.0, 2: 2.0}}, k=3, spread=0.0)
    _, report = merge_signals(_merge(*four, weighting="equal", birge_warn=1.999), four)
    assert report.flagged_regions == ()


def test_every_region_is_named_by_its_own_window_and_a_short_run_does_not_stop_the_scan() -> None:
    layers = _layers(
        {(2, 4): {5: 9.0}, (8, 16): {1: 8.0}, (20, 28): {4: 12.0}, (32, 40): {1: 8.0}},
        n=40,
        k=6,
    )
    _, report = merge_signals(_merge(*layers), layers)
    assert [(r.x_lo, r.x_hi, r.scan) for r in report.flagged_regions] == [
        (8.0, 15.0, 1),
        (20.0, 27.0, 4),
        (32.0, 39.0, 1),
    ]


def test_a_scan_can_be_named_when_more_scans_than_points_overlap() -> None:
    layers = _layers({(0, 5): {6: 20.0}}, n=5, k=7)
    _, report = merge_signals(_merge(*layers), layers)
    assert [r.scan for r in report.flagged_regions] == [6]


def test_three_scans_are_enough_to_name_the_odd_one() -> None:
    layers = _layers({(0, 10): {2: 20.0}}, n=10, k=3)
    _, report = merge_signals(_merge(*layers), layers)
    assert [r.scan for r in report.flagged_regions] == [2]


def test_inverse_variance_weights_decide_which_scan_does_not_belong() -> None:
    axis = np.arange(10.0)
    sigmas = (10.0, 1.0, 1.0, 0.5)
    offsets = (10.0, 0.0, 1e-9, 3.0)  # scan 0 is 1 sigma off, scan 3 is 6 sigma off
    scans = tuple(
        raw(axis, np.full(10, off), np.full(10, s)) for off, s in zip(offsets, sigmas, strict=True)
    )
    _, report = merge_signals(_merge(*scans), scans)
    assert [r.scan for r in report.flagged_regions] == [3]


def test_the_ranking_prefers_the_scan_that_lowers_the_ratio_most() -> None:
    layers = _layers({(0, 10): {1: 6.0, 3: 12.0}}, n=10, k=6)
    _, report = merge_signals(_merge(*layers), layers)
    assert [r.scan for r in report.flagged_regions] == [3]


def test_a_scan_whose_axis_is_not_monotonic_is_named() -> None:
    a = raw([0.0, 1.0, 2.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    bad = raw([0.0, 2.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    with pytest.raises(AxisError, match="source 1 is not strictly monotonic"):
        merge_signals(_merge(a, bad), (a, bad))


# --- a uniformly understated sigma is warned about globally ----------------------------------


def _uniform_scans(true_sigma: float, stated: float, seed: int) -> tuple[RawSignal, ...]:
    axis = 7100.0 + 0.1 * np.arange(500)
    rng = np.random.default_rng(seed)
    return tuple(
        raw(axis, rng.normal(0.0, true_sigma, axis.size), np.full(axis.size, stated))
        for _ in range(4)
    )


@pytest.mark.parametrize("seed", range(5))
def test_scans_whose_noise_is_one_point_eight_times_their_sigma_warn_birge_high(seed: int) -> None:
    scans = _uniform_scans(1.8, 1.0, seed)
    out, report = merge_signals(_merge(*scans, birge_warn=50.0), scans)  # no region can flag
    assert report.flagged_regions == ()  # only the whole is off, so the warning is global
    assert report.birge_global == pytest.approx(1.8, rel=0.05)
    assert "BIRGE_HIGH" in report.warnings
    assert out.sigma is not None
    assert out.sigma[0] == pytest.approx(0.5)  # the merged sigma is not inflated by the ratio


@pytest.mark.parametrize("seed", range(8))
def test_consistent_scans_do_not_warn_birge_high(seed: int) -> None:
    scans = _uniform_scans(1.0, 1.0, seed)
    _, report = merge_signals(_merge(*scans), scans)
    assert report.birge_global == pytest.approx(1.0, rel=0.05)
    assert report.warnings == ()


def test_the_global_birge_threshold_is_the_steps_own() -> None:
    scans = _uniform_scans(1.8, 1.0, 0)
    _, report = merge_signals(_merge(*scans, birge_global_warn=2.0), scans)
    assert report.warnings == ()
    with pytest.raises(ValidationError):
        _merge(*scans, birge_global_warn=0.0)


def test_the_global_ratio_exactly_at_the_threshold_does_not_warn_and_just_below_does() -> None:
    scans = _uniform_scans(1.8, 1.0, 0)
    _, probe = merge_signals(_merge(*scans, birge_warn=50.0), scans)
    ratio = probe.birge_global
    assert ratio is not None
    at = merge_signals(_merge(*scans, birge_warn=50.0, birge_global_warn=ratio), scans)[1]
    below = np.nextafter(ratio, 0.0)
    under = merge_signals(_merge(*scans, birge_warn=50.0, birge_global_warn=below), scans)[1]
    assert at.warnings == ()
    assert "BIRGE_HIGH" in under.warnings
