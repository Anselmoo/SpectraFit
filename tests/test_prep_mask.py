"""Mask: five ways to exclude points, all of them blank, never delete."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.stats import median_abs_deviation
from tests.oracle.engine_scipy import ScipyEngine
from tests.prep_signals import fetcher, prepared, raw

from spectrafit.fitting import FitData, FitRequest, fit_data_from_signal, fit_spectrum
from spectrafit.fitting._core import CoreEngine
from spectrafit.model.components import ConstantBackground, FitModel, GaussianPeak, ParameterSpec
from spectrafit.prep.base import PrepInputError, ReportedPreview
from spectrafit.prep.mask import (
    MAD_SCALE,
    Mask,
    MedianDeglitch,
    NonFinite,
    Polygon,
    PolygonShape,
    Ranges,
    ValueRange,
    XRange,
    _scale,
    mask_points,
    noise_floor,
    polygon_labels,
)
from spectrafit.project import content_hash
from spectrafit.project.sameness import assert_signal_equal
from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import TableFormat, parse_table

ZERO = "sha256:" + "00" * 32
STEP_X = 0.05
WINDOW_X = 20 * STEP_X  # 21 points: the smallest window with no miss of a 12 sigma spike in 500


def _mask(
    source: str, *methods: Ranges | ValueRange | NonFinite | MedianDeglitch | Polygon
) -> Mask:
    return Mask(source=source, methods=methods, reason="test")


def _spiked(n: int = 10_000, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    axis = np.arange(n) * STEP_X
    values = rng.normal(0.0, 1.0, n)
    spikes = np.sort(rng.choice(np.arange(200, n - 200, 400), 5, replace=False))
    values[spikes] += rng.choice([-1.0, 1.0], 5) * rng.uniform(15.0, 25.0, 5)
    return axis, values, spikes


# --- ranges --------------------------------------------------------------------------------


def test_ranges_mask_inside_with_both_ends_and_keep_every_array() -> None:
    signal = raw([0.0, 1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0, 9.0], [1.0] * 5)
    step = _mask(content_hash(signal), Ranges(ranges=(XRange(lo=1.0, hi=2.0),)))
    out, report = mask_points(step, signal)
    assert out.masked == (1, 2)
    assert (report.n_total, report.n_masked, report.n_already_masked) == (5, 2, 0)
    # everything but the mask is the input's, bit for bit
    assert_signal_equal(
        signal, out, aspects=("shape", "axis", "values", "sigma", "units", "metadata")
    )
    assert out.axis.size == signal.axis.size


def test_ranges_outside_masks_what_lies_in_no_rectangle() -> None:
    signal = raw([0.0, 1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0, 9.0])
    inside = XRange(lo=1.0, hi=1.0)
    other = XRange(lo=3.0, hi=3.5)
    out, _ = mask_points(
        _mask(content_hash(signal), Ranges(ranges=(inside, other), where="outside")), signal
    )
    assert out.masked == (0, 2, 4)


def test_a_y_window_makes_the_range_a_marquee() -> None:
    signal = raw([0.0, 1.0, 2.0, 3.0], [1.0, 5.0, 9.0, 5.0])
    box = XRange(lo=0.0, hi=3.0, y_lo=4.0, y_hi=6.0)
    out, _ = mask_points(_mask(content_hash(signal), Ranges(ranges=(box,))), signal)
    assert out.masked == (1, 3)
    only_low = XRange(lo=0.0, hi=3.0, y_hi=5.0)
    out, _ = mask_points(_mask(content_hash(signal), Ranges(ranges=(only_low,))), signal)
    assert out.masked == (0, 1, 3)
    only_high = XRange(lo=0.0, hi=3.0, y_lo=5.0)
    out, _ = mask_points(_mask(content_hash(signal), Ranges(ranges=(only_high,))), signal)
    assert out.masked == (1, 2, 3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lo": 2.0, "hi": 1.0},
        {"lo": 0.0, "hi": 1.0, "y_lo": 2.0, "y_hi": 1.0},
        {"lo": float("nan"), "hi": 1.0},
        {"lo": 0.0, "hi": float("inf")},
    ],
)
def test_a_range_needs_ordered_finite_ends(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        XRange.model_validate(kwargs)


def test_a_y_window_is_one_sided_without_the_other_end() -> None:
    assert XRange(lo=0.0, hi=1.0, y_lo=3.0).y_hi is None
    assert XRange(lo=0.0, hi=1.0, y_hi=3.0).y_lo is None


def test_ranges_work_on_a_descending_axis() -> None:
    signal = raw([4.0, 3.0, 2.0, 1.0], [1.0, 2.0, 3.0, 4.0])
    out, _ = mask_points(
        _mask(content_hash(signal), Ranges(ranges=(XRange(lo=2.5, hi=3.5),))), signal
    )
    assert out.masked == (1,)


# --- value range and non-finite ---------------------------------------------------------


def test_value_range_masks_outside_the_bounds() -> None:
    signal = raw([0.0, 1.0, 2.0, 3.0], [-5.0, 0.0, 1.0, 9.0])
    both = mask_points(_mask(content_hash(signal), ValueRange(lo=-1.0, hi=2.0)), signal)[0]
    assert both.masked == (0, 3)
    low = mask_points(_mask(content_hash(signal), ValueRange(lo=0.0)), signal)[0]
    assert low.masked == (0,)
    high = mask_points(_mask(content_hash(signal), ValueRange(hi=1.0)), signal)[0]
    assert high.masked == (3,)


def test_value_range_needs_a_bound_and_ordered_bounds() -> None:
    with pytest.raises(ValidationError, match="needs lo, hi or both"):
        ValueRange()
    with pytest.raises(ValidationError, match="lo <= hi"):
        ValueRange(lo=2.0, hi=1.0)
    assert ValueRange(lo=1.0, hi=1.0).lo == 1.0


def test_nonfinite_flags_the_nulls_and_counts_them() -> None:
    signal = prepared([0.0, 1.0, 2.0, 3.0, 4.0], [1.0, np.nan, np.nan, 4.0, 5.0], masked=(1, 2))
    out, report = mask_points(_mask(content_hash(signal), NonFinite()), signal)
    assert out.masked == (1, 2)
    assert np.isnan(out.values).tolist() == [False, True, True, False, False]
    assert out.axis.size == out.values.size == 5
    assert (report.n_masked, report.n_already_masked) == (2, 2)
    assert report.by_method == (("nonfinite", 2),)


# --- deglitch ------------------------------------------------------------------------------


def test_deglitch_finds_five_spikes_and_no_false_positive_at_k_6() -> None:
    axis, values, spikes = _spiked()
    signal = raw(axis, values)
    step = _mask(content_hash(signal), MedianDeglitch(window_x=WINDOW_X, k_mad=6.0))
    out, report = mask_points(step, signal)
    assert out.masked == tuple(int(i) for i in spikes)
    assert report.n_masked == 5


def test_no_false_positive_over_many_seeds() -> None:
    flagged = 0
    for seed in range(20):
        axis, values, spikes = _spiked(seed=seed)
        signal = raw(axis, values)
        step = _mask(content_hash(signal), MedianDeglitch(window_x=WINDOW_X))
        out, _ = mask_points(step, signal)
        flagged += len(set(out.masked) - {int(i) for i in spikes})
        assert set(spikes.tolist()) <= set(out.masked)
    assert flagged == 0


def test_the_global_floor_stops_a_quiet_window_from_flagging_noise() -> None:
    rng = np.random.default_rng(3)
    values = rng.normal(0.0, 1.0, 4000)
    values[1000:1011] = 0.02 * rng.normal(size=11)  # a window whose own MAD is tiny
    signal = raw(np.arange(4000) * 1.0, values)
    out, _ = mask_points(_mask(content_hash(signal), MedianDeglitch(window_x=10.0)), signal)
    assert len(out.masked) <= 2  # a handful of edge points at most, never the whole noisy rim


def test_noise_floor_of_white_noise_is_its_sigma_and_ignores_spikes() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(0.0, 2.5, 20_000)
    usable = np.ones(values.size, dtype=bool)
    assert noise_floor(values, usable) == pytest.approx(2.5, rel=0.03)
    values[::500] += 400.0
    assert noise_floor(values, usable) == pytest.approx(2.5, rel=0.03)
    assert noise_floor(values, np.r_[True, True, np.zeros(values.size - 2, dtype=bool)]) == 0.0
    assert pytest.approx(1.4826, abs=1e-4) == MAD_SCALE


REFUSED = (
    "the noise floor is zero, so every point off the local median would be flagged. "
    "Next step: deglitch only data with a nonzero point-to-point scatter, "
    "or mask with value_range."
)


def test_a_flat_signal_has_a_zero_noise_floor_so_the_deglitch_refuses_it() -> None:
    # a zero floor would flag every point off the local median, so the deglitch refuses it
    values = np.full(60, 3.0)
    values[30] = 3.001
    signal = raw(np.arange(60) * 1.0, values)
    with pytest.raises(PrepInputError) as error:
        mask_points(_mask(content_hash(signal), MedianDeglitch(window_x=6.0)), signal)
    assert str(error.value) == REFUSED


def test_low_count_data_with_a_zero_noise_floor_is_refused_not_masked_by_a_quarter() -> None:
    counts = np.random.default_rng(3).poisson(0.3, 2000).astype(np.float64)
    signal = raw(np.arange(2000) * 1.0, counts)
    assert noise_floor(counts, np.ones(2000, dtype=bool)) == 0.0
    with pytest.raises(PrepInputError) as error:
        mask_points(_mask(content_hash(signal), MedianDeglitch(window_x=10.0)), signal)
    assert str(error.value) == REFUSED
    other = Ranges(ranges=(XRange(lo=0.0, hi=1.0),))
    out, _ = mask_points(_mask(content_hash(signal), other), signal)
    assert out.masked == (0, 1)  # the other methods do not need a noise floor


def test_a_deviation_of_exactly_k_scales_is_not_flagged_and_a_larger_one_is() -> None:
    # 100 flat points (window MAD 0, so the scale is the noise floor) inside noise; the
    # spike stays above the median of the difference deviations, so it leaves the floor alone
    values = np.r_[np.random.default_rng(5).normal(0.0, 1.0, 400), np.zeros(100)]
    values[450] = 50.0
    usable = np.ones(values.size, dtype=bool)
    floor = noise_floor(values, usable)
    values[450] = 4.0 * floor  # exact: a power of two times the floor
    assert noise_floor(values, usable) == floor
    signal = raw(np.arange(values.size) * 1.0, values)
    method = MedianDeglitch(window_x=6.0, k_mad=4.0)
    out, _ = mask_points(_mask(content_hash(signal), method), signal)
    assert 450 not in out.masked
    values[450] = np.nextafter(4.0 * floor, np.inf)
    signal = raw(np.arange(values.size) * 1.0, values)
    out, _ = mask_points(_mask(content_hash(signal), method), signal)
    assert 450 in out.masked


def test_the_last_point_is_a_neighbour_of_the_one_before_it() -> None:
    # a window of one point each side: the spike at n - 2 has the zeros at n - 3 and n - 1
    values = np.r_[np.random.default_rng(8).normal(0.0, 1.0, 60), 0.0, 10.0, 0.0]
    signal = raw(np.arange(values.size) * 1.0, values)
    method = MedianDeglitch(window_x=2.0, min_neighbours=2)
    out, _ = mask_points(_mask(content_hash(signal), method), signal)
    assert values.size - 2 in out.masked


def test_the_window_is_in_axis_units_so_a_non_uniform_axis_works() -> None:
    # dense on the left (step 0.1), sparse on the right (step 1.0): a window of 1.0 holds
    # 11 points on the left and one on the right, which is too few to judge.
    axis = np.r_[np.arange(0.0, 20.0, 0.1), np.arange(20.0, 40.0, 1.0)]
    values = np.zeros(axis.size)
    values[50] = 50.0
    values[-5] = 50.0
    signal = raw(axis, values + np.random.default_rng(1).normal(0, 1, axis.size))
    out, _ = mask_points(_mask(content_hash(signal), MedianDeglitch(window_x=1.0)), signal)
    assert 50 in out.masked
    assert axis.size - 5 not in out.masked


def test_points_masked_on_input_stay_out_of_the_window_statistics() -> None:
    values = np.zeros(41)
    values[19:22] = [900.0, 900.0, 900.0]
    values[10] = 30.0
    base = np.random.default_rng(2).normal(0, 1, 41)
    clean = prepared(np.arange(41) * 1.0, values + base, masked=(19, 20, 21))
    out, report = mask_points(_mask(content_hash(clean), MedianDeglitch(window_x=10.0)), clean)
    assert 10 in out.masked
    assert report.n_already_masked == 3
    assert set(out.masked) >= {19, 20, 21}


def test_a_point_with_too_few_usable_neighbours_is_not_judged() -> None:
    signal = raw([0.0, 1.0, 2.0], [0.0, 100.0, 0.0])
    out, _ = mask_points(_mask(content_hash(signal), MedianDeglitch(window_x=2.0)), signal)
    assert out.masked == ()
    assert MedianDeglitch(window_x=1.0).min_neighbours == 3
    assert MedianDeglitch(window_x=1.0).k_mad == 6.0


@pytest.mark.parametrize("k", [0.0, -1.0, float("nan"), float("inf")])
def test_k_mad_must_be_positive_and_finite(k: float) -> None:
    with pytest.raises(ValidationError):
        MedianDeglitch(window_x=1.0, k_mad=k)


@pytest.mark.parametrize("kwargs", [{"window_x": 0.0}, {"window_x": 1.0, "min_neighbours": 1}])
def test_the_window_and_the_neighbour_count_are_bounded(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        MedianDeglitch.model_validate(kwargs)


def test_the_deglitch_floor_is_reported() -> None:
    axis, values, _ = _spiked()
    signal = raw(axis, values)
    _, report = mask_points(
        _mask(content_hash(signal), MedianDeglitch(window_x=0.5), NonFinite()), signal
    )
    assert report.noise_floor == pytest.approx(1.0, rel=0.05)
    assert [name for name, _ in report.by_method] == ["median_deglitch", "nonfinite"]


# --- the step ------------------------------------------------------------------------------


@given(
    st.lists(st.floats(-10, 10, allow_nan=False), min_size=4, max_size=30),
    st.lists(st.integers(0, 29), max_size=6, unique=True),
    st.floats(-5, 5),
)
def test_mask_never_changes_values_axis_or_sigma_and_is_a_union(
    values: list[float], preset: list[int], cut: float
) -> None:
    n = len(values)
    already = tuple(sorted(i for i in preset if i < n))
    sigma = [0.5] * n
    base = prepared(np.arange(n, dtype=float), values, sigma=sigma, masked=already)
    first = Ranges(ranges=(XRange(lo=0.0, hi=n / 3),))
    second = ValueRange(lo=cut)
    forward = mask_points(_mask(content_hash(base), first, second), base)[0]
    backward = mask_points(_mask(content_hash(base), second, first), base)[0]
    assert forward.masked == backward.masked
    assert set(already) <= set(forward.masked)
    assert forward.values.tobytes() == base.values.tobytes()
    assert forward.axis.tobytes() == base.axis.tobytes()
    assert forward.sigma is not None
    assert base.sigma is not None
    assert forward.sigma.tobytes() == base.sigma.tobytes()
    assert list(forward.masked) == sorted(set(forward.masked))


def test_the_mask_keeps_lineage_units_and_the_old_mask() -> None:
    signal = prepared([0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0], masked=(0,), axis_unit="keV")
    step = _mask(content_hash(signal), ValueRange(hi=3.0))
    out, report = mask_points(step, signal)
    assert out.parents == (content_hash(signal),)
    assert out.operation.name == "mask"
    assert out.axis_unit == "keV"
    assert out.masked == (0, 3)
    assert (report.n_already_masked, report.n_masked) == (1, 2)


def test_the_step_needs_a_method_and_a_reason() -> None:
    with pytest.raises(ValidationError):
        Mask(source=ZERO, methods=(), reason="why")
    with pytest.raises(ValidationError):
        Mask(source=ZERO, methods=(NonFinite(),), reason="")
    with pytest.raises(ValidationError):
        Mask(source=ZERO, methods=(NonFinite(),), reason="   ")


def test_the_reason_is_part_of_the_plan() -> None:
    from spectrafit.project.hashing import plan_hash  # noqa: PLC0415  # only this test needs it

    a = Mask(source=ZERO, methods=(NonFinite(),), reason="one")
    b = Mask(source=ZERO, methods=(NonFinite(),), reason="two")
    assert plan_hash(a) != plan_hash(b)


def test_run_previews_the_masked_signal_with_its_report() -> None:
    signal = raw([0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 40.0])
    step = _mask(content_hash(signal), ValueRange(hi=10.0))
    preview = step.run(fetcher(signal))
    assert isinstance(preview, ReportedPreview)
    assert preview.signal.masked == (3,)
    assert preview.content_id == content_hash(preview.signal)
    assert preview.report.n_masked == 1


def test_run_refuses_a_signal_its_source_does_not_name() -> None:
    signal = raw([0.0, 1.0], [1.0, 2.0])
    step = _mask(ZERO, NonFinite())
    with pytest.raises(PrepInputError, match="but its source is"):
        mask_points(step, signal)


# --- the oracle (hampel-median-mad-deglitch) --------------------------------------------


def _scipy_deglitch(
    axis: np.ndarray, values: np.ndarray, width: float, k: float, min_neighbours: int
) -> np.ndarray:
    # one loop over scipy's MAD and numpy's median, sharing no code with the step
    floor = median_abs_deviation(np.diff(values), scale="normal") / np.sqrt(2.0)
    flags = np.zeros(values.size, dtype=bool)
    for i in range(values.size):
        near = np.abs(axis - axis[i]) <= width / 2.0 * (1.0 + 1e-9)
        near[i] = False
        if near.sum() < min_neighbours:
            continue
        scale = max(median_abs_deviation(values[near], scale="normal"), floor)
        flags[i] = abs(values[i] - np.median(values[near])) > k * scale
    return flags


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10_000), st.sampled_from([4.0, 6.0, 10.0]), st.sampled_from([2.0, 4.0, 8.0]))
def test_the_flags_equal_a_scipy_loop(seed: int, width: float, k: float) -> None:
    rng = np.random.default_rng(seed)
    values = rng.normal(0.0, 1.0, 120)
    values[rng.integers(0, 120, 6)] += rng.choice([-1.0, 1.0], 6) * rng.uniform(3.0, 12.0, 6)
    axis = np.arange(120) * 1.0
    signal = raw(axis, values)
    step = _mask(content_hash(signal), MedianDeglitch(window_x=width, k_mad=k, min_neighbours=3))
    out, _ = mask_points(step, signal)
    expected = _scipy_deglitch(axis, values, width, k, 3)
    assert out.masked == tuple(np.flatnonzero(expected).tolist())


# --- masking equals deleting, also through spectrafit-core ---------------------------------


def test_masking_a_point_equals_deleting_it() -> None:
    """A masked fit through spectrafit-core equals the fit with the points deleted.

    The core adapter hands core the unmasked points only.
    """
    x = np.linspace(-5.0, 5.0, 41)
    rng = np.random.default_rng(1)
    y = 2.0 * np.exp(-0.5 * ((x - 0.3) / 0.8) ** 2) + 0.5 + rng.normal(0.0, 0.03, x.size)
    signal = raw(x, y, np.full(x.size, 0.03))
    box = Ranges(ranges=(XRange(lo=2.5, hi=3.5),))
    masked, _ = mask_points(_mask(content_hash(signal), box), signal)
    keep = ~((x >= 2.5) & (x <= 3.5))
    deleted = FitData(
        x=tuple(x[keep]),
        y=tuple(y[keep]),
        sigma=(0.03,) * int(keep.sum()),
        axis_unit="1",
        value_unit="1",
    )
    model = FitModel(
        components=(
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=1.0, min=0.0),
                center=ParameterSpec(value=0.2),
                sigma=ParameterSpec(value=1.0, min=0.05),
            ),
            ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),
        )
    )
    with_mask = fit_spectrum(
        FitRequest(model=model, data=fit_data_from_signal(masked)), engine=CoreEngine()
    )
    without = fit_spectrum(FitRequest(model=model, data=deleted), engine=CoreEngine())
    got = {p.name: p.value for p in with_mask.outcome.parameters}
    want = {p.name: p.value for p in without.outcome.parameters}
    assert got == pytest.approx(want, rel=1e-9)
    assert with_mask.outcome.dof == without.outcome.dof == 36 - 4
    assert with_mask.outcome.rss == pytest.approx(without.outcome.rss, rel=1e-9)
    assert with_mask.stationarity.passed == without.stationarity.passed


def test_a_mask_step_output_fits_like_deletion_with_the_oracle() -> None:
    """A Mask step's output, fitted by the oracle, equals the fit with those points deleted.

    The step blanks and never deletes; the oracle honours the mask, so the two fits must agree
    to the tolerances of `tests/test_fit_mask.py` (dof equal, rss 1e-10, parameters 1e-9).
    """
    x = np.linspace(-5.0, 5.0, 41)
    rng = np.random.default_rng(1)
    y = 2.0 * np.exp(-0.5 * ((x - 0.3) / 0.8) ** 2) + 0.5 + rng.normal(0.0, 0.03, x.size)
    signal = raw(x, y, np.full(x.size, 0.03))
    box = Ranges(ranges=(XRange(lo=2.5, hi=3.5),))
    masked, _ = mask_points(_mask(content_hash(signal), box), signal)
    keep = ~((x >= 2.5) & (x <= 3.5))
    assert masked.masked == tuple(np.flatnonzero(~keep).tolist())
    assert len(masked.masked) == 5
    deleted = FitData(
        x=tuple(x[keep]),
        y=tuple(y[keep]),
        sigma=(0.03,) * int(keep.sum()),
        axis_unit="1",
        value_unit="1",
    )
    model = FitModel(
        components=(
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=1.0, min=0.0),
                center=ParameterSpec(value=0.2),
                sigma=ParameterSpec(value=1.0, min=0.05),
            ),
            ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),
        )
    )
    engine = ScipyEngine()
    with_mask = engine.solve(FitRequest(model=model, data=fit_data_from_signal(masked)))
    without = engine.solve(FitRequest(model=model, data=deleted))
    assert with_mask.dof == without.dof == int(keep.sum()) - 4
    assert with_mask.rss == pytest.approx(without.rss, rel=1e-10)
    got = {p.name: p.value for p in with_mask.parameters}
    want = {p.name: p.value for p in without.parameters}
    assert got.keys() == want.keys()
    for name, value in got.items():
        assert value == pytest.approx(want[name], rel=1e-9, abs=1e-12)


@pytest.mark.parametrize(
    "cell", [b"nan", b"inf", b"-inf", b"NaN", b"-Infinity", b"1e999", b"-1e999"]
)
def test_readers_refuse_every_non_finite_cell(cell: bytes) -> None:
    """A NaN, +Inf or -Inf table cell, spelled or overflowing, is a ReadError naming its line.

    Args:
        cell (bytes): A non-finite cell placed on line 2.
    """
    with pytest.raises(ReadError, match=r"line 2\b"):
        parse_table(b"1 2\n3 " + cell + b"\n", TableFormat())


@pytest.mark.parametrize("bad", [float("inf"), float("-inf")], ids=["+inf", "-inf"])
def test_only_nan_can_reach_a_mask_because_signals_refuse_inf(bad: float) -> None:
    """A signal never holds an infinite value, so NaN (a null) is the only non-finite a Mask sees.

    Args:
        bad (float): An infinity placed in the values.
    """
    axis = [0.0, 1.0, 2.0, 3.0, 4.0]
    with pytest.raises(ValidationError):
        raw(axis, [1.0, bad, 3.0, 4.0, 5.0])
    with pytest.raises(ValidationError):
        prepared(axis, [1.0, bad, 3.0, 4.0, 5.0], masked=(1,))
    signal = prepared(axis, [1.0, np.nan, np.nan, 4.0, 5.0], masked=(1, 2))
    _, report = mask_points(_mask(content_hash(signal), NonFinite()), signal)
    assert report.by_method == (("nonfinite", 2),)
    assert report.n_masked == 2


SQUARE = PolygonShape(vertices=((2.0, 1.0), (4.0, 1.0), (4.0, 3.0), (2.0, 3.0)))


def _square_label_at(x: float, y: float) -> int:
    return int(polygon_labels(Polygon(polygons=(SQUARE,)), np.array([x]), np.array([y]))[0])


def test_a_square_polygon_masks_its_inside_and_its_edge_points() -> None:
    """Mask the left edge, top edge, inside, bottom edge and vertex (4, 3); not a point above."""
    axis = np.array([0.0, 1.0, 2.0, 2.5, 3.0, 3.25, 3.5, 4.0, 4.5, 5.0])
    values = np.array([2.0, 2.0, 2.0, 3.5, 3.0, 2.0, 1.0, 3.0, 2.0, 1.0])
    sigma = np.full(axis.size, 0.5)
    signal = raw(axis, values, sigma)
    step = _mask(content_hash(signal), Polygon(polygons=(SQUARE,)))
    out, report = mask_points(step, signal)
    assert out.masked == (2, 4, 5, 6, 7)
    assert report.by_method == (("polygon", 5),)
    assert out.axis.tobytes() == signal.axis.tobytes()
    assert out.values.tobytes() == signal.values.tobytes()
    assert out.sigma is not None
    assert signal.sigma is not None
    assert out.sigma.tobytes() == signal.sigma.tobytes()


@pytest.mark.parametrize(
    ("x", "y", "label"),
    [
        (2.0, 1.0, 1),
        (4.0, 1.0, 1),
        (4.0, 3.0, 1),
        (2.0, 3.0, 1),
        (3.0, 1.0, 1),
        (4.0, 2.0, 1),
        (3.0, 3.0, 1),
        (2.0, 2.0, 1),
        (3.0, 2.0, 1),
        pytest.param(np.nextafter(4.0, 5.0), 2.0, 0, id="above 4.0-2.0-0"),
        pytest.param(np.nextafter(2.0, 1.0), 2.0, 0, id="below 2.0-2.0-0"),
        pytest.param(3.0, np.nextafter(3.0, 4.0), 0, id="3.0-above 3.0-0"),
        pytest.param(3.0, np.nextafter(1.0, 0.0), 0, id="3.0-below 1.0-0"),
        (0.0, 2.0, 0),
        (6.0, 2.0, 0),
    ],
)
def test_every_edge_and_vertex_of_a_square_counts_as_inside(x: float, y: float, label: int) -> None:
    assert _square_label_at(x, y) == label


def test_a_slanted_edge_counts_and_a_ray_through_a_vertex_is_counted_once() -> None:
    """Edge points count, a point on an edge's line beyond it does not, a ray via (4, 2) cancels."""
    triangle = Polygon(polygons=(PolygonShape(vertices=((0.0, 0.0), (4.0, 2.0), (0.0, 4.0))),))
    axis = np.array([2.0, 6.0, -1.0, 1.0, 3.0, 4.0, 0.0])
    values = np.array([1.0, 3.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    expected = [1, 0, 0, 1, 1, 1, 1]
    assert polygon_labels(triangle, axis, values).tolist() == expected


def test_two_overlapping_polygons_label_1_and_2_and_mask_the_union() -> None:
    first = PolygonShape(vertices=((0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)))
    second = PolygonShape(vertices=((1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)))
    axis = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    values = np.array([5.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    method = Polygon(polygons=(first, second))
    labels = polygon_labels(method, axis, values)
    assert labels.dtype == np.int64
    assert labels.tolist() == [0, 1, 1, 1, 1, 2, 2, 0]
    assert polygon_labels(Polygon(polygons=(second, first)), axis, values).tolist() == [
        0,
        2,
        1,
        1,
        1,
        1,
        1,
        0,
    ]
    signal = raw(axis, values)
    out, report = mask_points(_mask(content_hash(signal), method), signal)
    assert out.masked == tuple(np.flatnonzero(labels > 0).tolist())
    assert report.by_method == (("polygon", 6),)


def test_where_outside_masks_the_complement_but_never_a_null() -> None:
    axis = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    values = np.array([2.0, 2.0, 2.0, np.nan, 2.0, 2.0])
    signal = prepared(axis, values, masked=(3,))
    inside = Polygon(polygons=(SQUARE,))
    outside = Polygon(polygons=(SQUARE,), where="outside")
    assert polygon_labels(inside, axis, values).tolist() == [0, 0, 1, 0, 1, 0]
    got_in, _ = mask_points(_mask(content_hash(signal), inside), signal)
    got_out, report = mask_points(_mask(content_hash(signal), outside), signal)
    assert got_in.masked == (2, 3, 4)
    assert got_out.masked == (0, 1, 3, 5)
    assert report.by_method == (("polygon", 3),)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "+inf", "-inf"])
def test_a_point_whose_x_is_not_finite_lies_in_no_polygon(bad: float) -> None:
    axis = np.array([3.0, bad, 3.0])
    values = np.array([2.0, 2.0, bad])
    assert polygon_labels(Polygon(polygons=(SQUARE,)), axis, values).tolist() == [1, 0, 0]


def test_a_polygon_mask_step_validates_from_json_lists() -> None:
    """The MCP and TOML doors send corners as JSON lists, not tuples."""
    step = Mask.model_validate(
        {
            "source": ZERO,
            "methods": [
                {"method": "polygon", "polygons": [{"vertices": [[0, 0], [1, 0], [0, 1]]}]}
            ],
            "reason": "lasso",
        }
    )
    (method,) = step.methods
    assert isinstance(method, Polygon)
    assert method.polygons[0].vertices == ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
    assert Mask.model_validate_json(step.model_dump_json()) == step


def _star_free_distance(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    ends = np.roll(corners, -1, axis=0)
    nearest = np.full(len(points), np.inf)
    for start, end in zip(corners, ends, strict=True):
        edge = end - start
        along = np.clip(((points - start) @ edge) / (edge @ edge), 0.0, 1.0)
        gap = points - (start + along[:, None] * edge)
        nearest = np.minimum(nearest, np.hypot(gap[:, 0], gap[:, 1]))
    return nearest


# an axis-parallel C shape, and a concave arrow with slanted edges and a reflex corner
C_SHAPE = (
    (0.0, 0.0),
    (6.0, 0.0),
    (6.0, 2.0),
    (2.0, 2.0),
    (2.0, 4.0),
    (6.0, 4.0),
    (6.0, 6.0),
    (0.0, 6.0),
)
ARROW = ((0.3, 0.7), (5.9, 3.1), (0.6, 6.2), (2.45, 3.3))


@pytest.mark.parametrize("outline", [C_SHAPE, ARROW], ids=["c-shape", "arrow"])
def test_polygon_agrees_with_matplotlib_off_the_edges(
    outline: tuple[tuple[float, float], ...],
) -> None:
    from matplotlib.path import Path  # noqa: PLC0415  # only this oracle test needs it

    corners = np.array(outline)
    points = np.random.default_rng(11).uniform(-1.0, 7.0, (2000, 2))
    method = Polygon(polygons=(PolygonShape(vertices=tuple(map(tuple, corners.tolist()))),))
    ours = polygon_labels(method, points[:, 0], points[:, 1]) > 0
    ring = np.vstack([corners, corners[:1]])
    codes = [Path.MOVETO, *[Path.LINETO] * (len(corners) - 1), Path.CLOSEPOLY]
    theirs = Path(ring, codes).contains_points(points)
    far = _star_free_distance(points, corners) > 1e-9
    assert far.sum() > 1900  # matplotlib leaves the boundary undefined, so it is left out
    assert theirs[far].any()
    assert not theirs[far].all()
    assert (ours[far] == theirs[far]).all()


@settings(max_examples=50, deadline=None)
@given(st.integers(0, 10_000), st.integers(0, 3), st.sampled_from([1, -1]))
def test_the_square_labels_do_not_depend_on_the_vertex_order_and_outside_is_their_complement(
    seed: int, shift: int, step: int
) -> None:
    axis = (np.arange(14) * 0.5 - 1.0).astype(np.float64)
    values = (np.random.default_rng(seed).integers(-2, 9, 14) / 2.0).astype(np.float64)
    corners = SQUARE.vertices[shift:] + SQUARE.vertices[:shift]
    corners = corners[::step]
    labels = polygon_labels(Polygon(polygons=(SQUARE,)), axis, values)
    moved = Polygon(polygons=(PolygonShape(vertices=corners),), where="outside")
    assert polygon_labels(moved, axis, values).tolist() == labels.tolist()
    signal = raw(axis, values)
    out, _ = mask_points(_mask(content_hash(signal), moved), signal)
    assert out.masked == tuple(np.flatnonzero(labels == 0).tolist())


@pytest.mark.parametrize(
    "vertices",
    [
        ((0.0, 0.0), (1.0, 1.0)),
        ((0.0, 0.0), (1.0, 0.0), (float("inf"), 1.0)),
        ((0.0, 0.0), (1.0, 0.0), (float("nan"), 1.0)),
        ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0)),
        ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        ((0.0, 1.0), (0.0, 3.0), (0.0, 2.0), (0.0, 0.0)),
    ],
    ids=["two", "inf", "nan", "collinear", "one-point", "vertical-line"],
)
def test_a_polygon_needs_three_finite_vertices_that_enclose_an_area(
    vertices: tuple[tuple[float, float], ...],
) -> None:
    with pytest.raises(ValidationError):
        PolygonShape.model_validate({"vertices": vertices})


def test_a_triangle_with_large_finite_corners_is_accepted_and_masks_its_inside() -> None:
    """Products of corners near 1e200 would overflow to inf; the power-of-two scale keeps them.

    Unscaled, ``1e200 * 1e200 == 1e200 * 2e200`` both read inf and called the triangle a line.
    """
    big = PolygonShape(vertices=((0.0, 0.0), (1e200, 1e200), (2e200, 1e200)))
    axis = np.array([1.5e200, 0.5e200, 1.0e200, 3e200])
    values = np.array([0.9e200, 0.9e200, 1e200, 0.5e200])
    labels = polygon_labels(Polygon(polygons=(big,)), axis, values).tolist()
    assert labels == [1, 0, 1, 0]


def test_a_far_point_next_to_a_small_polygon_is_not_scaled_into_an_overflow() -> None:
    """Corners below 1 keep their scale; a point near the float limit lies in no polygon."""
    tiny = PolygonShape(vertices=((0.0, 0.0), (1e-3, 0.0), (1e-3, 1e-3), (0.0, 1e-3)))
    axis = np.array([5e-4, 1.7e308, 5e-4])
    values = np.array([5e-4, 5e-4, 1.7e308])
    assert polygon_labels(Polygon(polygons=(tiny,)), axis, values).tolist() == [1, 0, 0]


def test_the_polygon_method_needs_a_polygon_and_a_known_side() -> None:
    with pytest.raises(ValidationError):
        Polygon(polygons=())
    with pytest.raises(ValidationError):
        Polygon.model_validate({"polygons": [SQUARE.model_dump()], "where": "beside"})
    loaded = Polygon.model_validate({"polygons": [{"vertices": [[0, 0], [1, 0], [0, 1]]}]})
    assert loaded.method == "polygon"
    assert loaded.where == "inside"


# --- cases that pin the arithmetic (for mutation testing) --------------------------


def test_a_y_window_only_masks_points_inside_the_x_range_too() -> None:
    signal = raw([0.0, 1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 9.0, 5.0, 5.0])
    box = XRange(lo=1.0, hi=3.0, y_lo=4.0, y_hi=6.0)
    out, _ = mask_points(_mask(content_hash(signal), Ranges(ranges=(box,))), signal)
    assert out.masked == (1, 3)
    low_only = XRange(lo=1.0, hi=3.0, y_lo=6.0)
    out, _ = mask_points(_mask(content_hash(signal), Ranges(ranges=(low_only,))), signal)
    assert out.masked == (2,)


def test_the_noise_floor_needs_exactly_three_usable_points() -> None:
    values = np.array([0.0, 1.0, 0.5, 9.0])
    assert noise_floor(values, np.array([True, True, True, False])) > 0.0
    assert noise_floor(values, np.array([True, True, False, False])) == 0.0
    steps = np.diff(values[:3])
    expected = MAD_SCALE * np.median(np.abs(steps - np.median(steps))) / np.sqrt(2.0)
    assert noise_floor(values, np.array([True, True, True, False])) == pytest.approx(expected)


def test_masked_points_stay_out_of_the_window_and_out_of_the_noise_floor() -> None:
    rng = np.random.default_rng(5)
    values = np.r_[rng.normal(0.0, 0.1, 20), rng.normal(0.0, 1000.0, 20)]
    values[10] = 5.0  # a spike 50 sigma high among clean points
    masked = tuple(range(20, 40))
    signal = prepared(np.arange(40.0), values, masked=masked)
    out, report = mask_points(_mask(content_hash(signal), MedianDeglitch(window_x=10.0)), signal)
    assert 10 in out.masked
    assert report.noise_floor is not None
    assert report.noise_floor < 1.0


def test_masked_values_equal_to_a_spike_do_not_hide_it() -> None:
    values = np.random.default_rng(6).normal(0.0, 0.1, 30)
    values[10:16] = 5.0  # a spike, and masked points at its level inside its window
    signal = prepared(np.arange(30.0), values, masked=(11, 12, 13, 14, 15))
    out, _ = mask_points(_mask(content_hash(signal), MedianDeglitch(window_x=10.0)), signal)
    assert 10 in out.masked


def test_the_deglitch_gives_the_same_flags_in_many_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    values = rng.normal(0.0, 1.0, 400)
    values[[0, 1, 150, 399]] += 40.0  # a spike at the very first and the very last point too
    signal = raw(np.arange(400.0), values)
    step = _mask(content_hash(signal), MedianDeglitch(window_x=10.0, min_neighbours=2))
    whole, _ = mask_points(step, signal)
    monkeypatch.setattr("spectrafit.prep.mask._ROWS_BYTES", 8 * 11 * 7)  # 7 rows at a time
    chunked, _ = mask_points(step, signal)
    assert chunked.masked == whole.masked
    assert {0, 150, 399} <= set(whole.masked)


def test_the_deglitch_holds_only_the_window_width_in_memory_per_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget = 8 * 11 * 7  # bytes: 7 rows of the 11-point window
    held: list[tuple[int, ...]] = []
    nanmedian = np.nanmedian

    def spy(values: np.ndarray, axis: int) -> np.ndarray:
        held.append(values.shape)
        return nanmedian(values, axis=axis)

    values = np.random.default_rng(7).normal(0.0, 1.0, 400)
    signal = raw(np.arange(400.0), values)
    step = _mask(content_hash(signal), MedianDeglitch(window_x=10.0, min_neighbours=2))
    monkeypatch.setattr("spectrafit.prep.mask._ROWS_BYTES", budget)
    monkeypatch.setattr(np, "nanmedian", spy)
    mask_points(step, signal)
    assert held
    assert {width for _, width in held} == {11}  # the widest window, not a sum of its bounds
    assert max(rows * width * 8 for rows, width in held) <= budget


def test_a_chunk_without_a_judgeable_point_does_not_end_the_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = np.random.default_rng(8).normal(0.0, 0.1, 60)
    values[40] = 9.0
    signal = prepared(np.arange(60.0), values, masked=tuple(range(20)))
    monkeypatch.setattr("spectrafit.prep.mask._ROWS_BYTES", 8 * 11 * 5)  # 5 rows at a time
    out, _ = mask_points(_mask(content_hash(signal), MedianDeglitch(window_x=10.0)), signal)
    assert 40 in out.masked


FEW = (
    "fewer than three unmasked points, so the deglitch has no noise floor. "
    "Next step: deglitch a signal with at least three unmasked points."
)


@pytest.mark.parametrize("masked", [tuple(range(8)), tuple(range(1, 10)), tuple(range(10))[:9]])
def test_a_mostly_masked_signal_is_refused_for_its_few_points_not_for_a_zero_floor(
    masked: tuple[int, ...],
) -> None:
    rng = np.random.default_rng(1)
    signal = prepared(np.arange(10.0), rng.normal(0.0, 1.0, 10), masked=masked)
    with pytest.raises(PrepInputError) as error:
        mask_points(_mask(content_hash(signal), MedianDeglitch(window_x=4.0)), signal)
    assert str(error.value) == FEW


def test_three_unmasked_points_have_a_noise_floor_and_are_not_refused_as_few() -> None:
    values = np.array([0.0, 1.0, 0.5, 9.0, 9.0, 9.0, 9.0, 9.0])
    signal = prepared(np.arange(8.0), values, masked=(3, 4, 5, 6, 7))
    out, report = mask_points(_mask(content_hash(signal), MedianDeglitch(window_x=6.0)), signal)
    assert report.noise_floor is not None
    assert report.noise_floor > 0.0
    assert set(range(3, 8)) <= set(out.masked)


def test_a_flat_but_populated_signal_still_gets_the_zero_floor_message() -> None:
    signal = raw(np.arange(60) * 1.0, np.full(60, 3.0))
    with pytest.raises(PrepInputError) as error:
        mask_points(_mask(content_hash(signal), MedianDeglitch(window_x=6.0)), signal)
    assert str(error.value) == REFUSED


def test_the_end_of_the_axis_is_not_a_neighbour_of_the_last_point() -> None:
    # window of one point each side: the last point has one neighbour, one short of two.
    # Were the window end inclusive, the clamped index would count the point as its own
    # neighbour, judge it, and (at k 0.5) flag it.
    values = np.r_[np.random.default_rng(4).normal(0.0, 0.01, 30), 0.0, 5.0]
    signal = raw(np.arange(values.size) * 1.0, values)
    method = MedianDeglitch(window_x=2.0, min_neighbours=2, k_mad=0.5)
    out, _ = mask_points(_mask(content_hash(signal), method), signal)
    assert values.size - 1 not in out.masked


@pytest.mark.parametrize(
    ("largest", "scale"),
    [
        (0.5, 1.0),
        (1.0, 0.5),
        (1.5, 0.5),
        (2.0, 0.25),
        (3.0, 0.25),
        pytest.param(-1000.0, 2.0**-10, id="-1000.0-2.0**-10"),
    ],
)
def test_the_corner_scale_is_the_power_of_two_that_brings_every_coordinate_below_1(
    largest: float, scale: float
) -> None:
    """``2**-k`` with ``2**(k-1) <= max |c| < 2**k``; corners already below 1 keep scale 1."""
    assert _scale(((0.0, 0.0), (largest, 0.0), (0.0, 0.25))) == scale
