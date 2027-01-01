"""Smooth: linear smoothers with a recorded equivalent FWHM."""

import math
from fractions import Fraction
from typing import get_args

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.optimize import brentq
from scipy.signal import freqz, savgol_coeffs, savgol_filter
from tests.prep_signals import fetcher, prepared, raw

from spectrafit.prep.base import PrepInputError, ReportedPreview
from spectrafit.prep.smooth import (
    FWHM_PER_SIGMA,
    SMOOTH_BIAS_RATIO,
    SMOOTH_BIAS_RATIO_VERSION,
    GaussianKernel,
    MovingAverage,
    SavitzkyGolay,
    Smooth,
    Smoother,
    SmoothingBiasWarning,
    SmoothReport,
    equivalent_fwhm_points,
    smooth_signal,
    smoothing_bias_ratio,
    smoothing_bias_warning,
)
from spectrafit.prep.union import PrepStepSpec
from spectrafit.project import content_hash
from spectrafit.signal import NonUniformAxisError

ZERO = "sha256:" + "00" * 32
STEP_X = 0.05


def _smooth(
    source: str,
    method: Smoother,
    policy: str = "raise",
    short: str = "copy_unsmoothed",
) -> Smooth:
    return Smooth.model_validate(
        {
            "source": source,
            "method": method.model_dump(),
            "mask_policy": policy,
            "short_run": short,
        }
    )


def _noisy(n: int = 400, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 1.0, n)


SMOOTHERS = [
    MovingAverage(window=5),
    MovingAverage(window=9),
    SavitzkyGolay(window=7, polyorder=2),
    SavitzkyGolay(window=11, polyorder=3),
    GaussianKernel(sigma_points=1.5),
    GaussianKernel(sigma_points=3.0),
]


# --- equivalent FWHM -----------------------------------------------------------------------


def test_gaussian_sigma_3_reports_fwhm_7_06_points_and_scales_with_the_step() -> None:
    signal = raw(np.arange(1000) * STEP_X, _noisy(1000))
    step = _smooth(content_hash(signal), GaussianKernel(sigma_points=3.0))
    _, report = smooth_signal(step, signal)
    assert report.equivalent_fwhm_points == pytest.approx(7.0645, abs=1e-3)
    assert report.equivalent_fwhm == pytest.approx(7.0645 * STEP_X, abs=1e-4)
    assert report.axis_unit == "eV"
    assert pytest.approx(2.3548, abs=1e-4) == FWHM_PER_SIGMA


@pytest.mark.parametrize("window", [3, 5, 9])
def test_moving_average_matches_its_second_moment(window: int) -> None:
    kernel = np.full(window, 1.0 / window)
    offsets = np.arange(window) - window // 2
    sigma = math.sqrt(float(np.sum(kernel * offsets**2)))
    expected = FWHM_PER_SIGMA * sigma
    assert equivalent_fwhm_points(MovingAverage(window=window)) == pytest.approx(
        expected, rel=1e-12
    )


@pytest.mark.parametrize(("window", "order"), [(5, 2), (7, 2), (11, 3), (21, 2), (31, 4)])
def test_savitzky_golay_fwhm_is_the_half_power_gaussian_by_scipy(window: int, order: int) -> None:
    coefficients = savgol_coeffs(window, order)
    half_power = 1.0 / math.sqrt(2.0)

    def gain_error(omega: float) -> float:
        return float(abs(freqz(coefficients, worN=[omega])[1][0])) - half_power

    grid = np.linspace(0.0, math.pi, 20_001)
    first = int(np.flatnonzero(np.abs(freqz(coefficients, worN=grid)[1]) <= half_power)[0])
    crossing = brentq(gain_error, grid[first - 1], grid[first], xtol=1e-15)
    expected = FWHM_PER_SIGMA * math.sqrt(math.log(2.0)) / crossing
    got = equivalent_fwhm_points(SavitzkyGolay(window=window, polyorder=order))
    assert got == pytest.approx(expected, rel=6e-7)  # linear interpolation on 8192 points


def test_a_wider_savitzky_golay_window_smooths_more_and_a_higher_order_less() -> None:
    narrow = equivalent_fwhm_points(SavitzkyGolay(window=7, polyorder=2))
    wide = equivalent_fwhm_points(SavitzkyGolay(window=21, polyorder=2))
    sharp = equivalent_fwhm_points(SavitzkyGolay(window=21, polyorder=6))
    assert narrow < wide
    assert sharp < wide


def test_the_bias_ratio_and_its_versioned_threshold() -> None:
    assert SMOOTH_BIAS_RATIO == 0.2
    assert SMOOTH_BIAS_RATIO_VERSION == 1
    fwhm = equivalent_fwhm_points(GaussianKernel(sigma_points=3.0))
    assert smoothing_bias_ratio(fwhm, 30.0) == pytest.approx(7.0645 / 30.0, abs=1e-4)
    assert smoothing_bias_ratio(fwhm, 30.0) > SMOOTH_BIAS_RATIO
    assert smoothing_bias_ratio(fwhm, 300.0) < SMOOTH_BIAS_RATIO
    for bad in (0.0, -1.0):
        with pytest.raises(PrepInputError, match="positive"):
            smoothing_bias_ratio(bad, 1.0)
        with pytest.raises(PrepInputError, match="positive"):
            smoothing_bias_ratio(1.0, bad)


def test_the_bias_warning_fires_for_a_30_point_peak_and_not_for_300() -> None:
    signal = raw(np.arange(1000) * STEP_X, _noisy(1000))
    step = _smooth(content_hash(signal), GaussianKernel(sigma_points=3.0))
    _, report = smooth_signal(step, signal)
    warning = smoothing_bias_warning(report, 30 * STEP_X)
    assert isinstance(warning, SmoothingBiasWarning)
    assert warning.ratio == pytest.approx(7.0645 / 30.0, abs=1e-4)
    assert warning.threshold == SMOOTH_BIAS_RATIO
    assert warning.threshold_version == SMOOTH_BIAS_RATIO_VERSION
    assert warning.axis_unit == report.axis_unit
    assert warning.narrowest_fwhm == 30 * STEP_X
    assert warning.ratio > warning.threshold
    assert smoothing_bias_warning(report, 300 * STEP_X) is None


def test_the_bias_warning_is_silent_at_exactly_the_threshold() -> None:
    report = SmoothReport(
        equivalent_fwhm_points=2.0, equivalent_fwhm=1.0, axis_unit="eV", n_segments=1
    )
    assert smoothing_bias_ratio(report.equivalent_fwhm, 5.0) == SMOOTH_BIAS_RATIO
    assert smoothing_bias_warning(report, 5.0) is None
    assert smoothing_bias_warning(report, math.nextafter(5.0, 0.0)) is not None


@pytest.mark.parametrize(
    "bad", [0.0, -1.0, math.nan, math.inf, -math.inf], ids=["0", "-1", "nan", "+inf", "-inf"]
)
def test_the_bias_warning_refuses_a_peak_width_that_is_not_finite_and_positive(bad: float) -> None:
    report = SmoothReport(
        equivalent_fwhm_points=2.0, equivalent_fwhm=1.0, axis_unit="eV", n_segments=1
    )
    with pytest.raises(PrepInputError, match="positive"):
        smoothing_bias_warning(report, bad)


@pytest.mark.parametrize("method", SMOOTHERS, ids=lambda method: method.method)
def test_every_smooth_method_reports_its_equivalent_fwhm_with_a_unit(method: Smoother) -> None:
    signal = raw(np.arange(200) * STEP_X, _noisy(200), axis_unit="keV")
    _, report = smooth_signal(_smooth(content_hash(signal), method), signal)
    assert report.equivalent_fwhm > 0.0
    assert report.equivalent_fwhm == pytest.approx(report.equivalent_fwhm_points * STEP_X)
    assert report.axis_unit == "keV"


@pytest.mark.parametrize(
    "method",
    [
        MovingAverage(window=5),
        SavitzkyGolay(window=7, polyorder=2),
        GaussianKernel(sigma_points=2.0),
    ],
    ids=lambda method: method.method,
)
def test_every_smooth_method_writes_equivalent_fwhm_with_its_unit(method: Smoother) -> None:
    """Each `Smooth` method puts `equivalent_fwhm` and its unit into the report of its step.

    The `Filter` PrepStep is not in the union yet; the last assertion fails the day
    it joins, so that `Filter` cannot land without the same report test.
    """
    step_x = 0.5
    signal = raw(np.arange(60) * step_x, _noisy(60), axis_unit="keV")
    preview = _smooth(content_hash(signal), method).run(fetcher(signal))
    assert isinstance(preview, ReportedPreview)
    points = equivalent_fwhm_points(method)
    assert preview.report.equivalent_fwhm_points == points
    assert preview.report.equivalent_fwhm == points * step_x
    assert preview.report.axis_unit == "keV"
    members = get_args(get_args(PrepStepSpec.__value__)[0])
    assert "filter" not in {member.kind for member in members}


def _exact_savgol_taps(window: int, polyorder: int) -> list[float]:
    # least squares in exact rational arithmetic: tap j is sum_k g_k x_j^k with (V^T V) g = e_0
    offsets = [Fraction(i - window // 2) for i in range(window)]
    size = polyorder + 1
    rows = [
        [sum((x ** (r + c) for x in offsets), Fraction(0)) for c in range(size)]
        + [Fraction(r == 0)]
        for r in range(size)
    ]
    for col in range(size):  # Gauss-Jordan elimination
        pivot = next(r for r in range(col, size) if rows[r][col] != 0)
        rows[col], rows[pivot] = rows[pivot], rows[col]
        rows[col] = [v / rows[col][col] for v in rows[col]]
        for r in range(size):
            if r != col:
                rows[r] = [a - rows[r][col] * b for a, b in zip(rows[r], rows[col], strict=True)]
    g = [rows[r][size] for r in range(size)]
    return [float(sum((g[k] * x**k for k in range(size)), Fraction(0))) for x in offsets]


@pytest.mark.parametrize(("window", "polyorder"), [(51, 11), (21, 15), (11, 4), (31, 8)])
def test_the_savitzky_golay_taps_match_an_exact_rational_least_squares(
    window: int, polyorder: int
) -> None:
    # the response to a unit impulse in the interior is the tap vector itself
    impulse = np.zeros(3 * window)
    impulse[3 * window // 2] = 1.0
    signal = raw(np.arange(impulse.size) * 1.0, impulse)
    method = SavitzkyGolay(window=window, polyorder=polyorder)
    out, _ = smooth_signal(_smooth(content_hash(signal), method), signal)
    centre = 3 * window // 2
    taps = out.values[centre - window // 2 : centre + window // 2 + 1]
    assert taps == pytest.approx(_exact_savgol_taps(window, polyorder), abs=1e-9)


def test_a_high_order_savitzky_golay_window_keeps_its_equivalent_fwhm() -> None:
    # a window of 51 points at order 11 passes frequencies up to about 1/4.4 points
    fwhm = equivalent_fwhm_points(SavitzkyGolay(window=51, polyorder=11))
    assert fwhm == pytest.approx(4.396, abs=1e-3)


# --- against scipy -------------------------------------------------------------------------


@pytest.mark.parametrize(("window", "order"), [(5, 2), (7, 3), (11, 2), (21, 4)])
def test_savitzky_golay_equals_scipy_interp_mode_edges_included(window: int, order: int) -> None:
    values = _noisy(300)
    signal = raw(np.arange(300) * 0.1, values)
    step = _smooth(content_hash(signal), SavitzkyGolay(window=window, polyorder=order))
    out, _ = smooth_signal(step, signal)
    expected = savgol_filter(values, window, order, mode="interp")
    assert np.allclose(out.values, expected, rtol=0.0, atol=1e-11)


@pytest.mark.parametrize("window", [3, 5, 9])
def test_moving_average_interior_equals_scipy_uniform_filter(window: int) -> None:
    values = _noisy(300)
    signal = raw(np.arange(300) * 0.1, values)
    out, _ = smooth_signal(_smooth(content_hash(signal), MovingAverage(window=window)), signal)
    expected = uniform_filter1d(values, window, mode="nearest")
    half = window // 2
    assert np.allclose(out.values[half:-half], expected[half:-half], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("sigma", [0.5, 1.5, 3.0])
def test_gaussian_interior_equals_scipy_gaussian_filter(sigma: float) -> None:
    values = _noisy(300)
    signal = raw(np.arange(300) * 0.1, values)
    out, _ = smooth_signal(
        _smooth(content_hash(signal), GaussianKernel(sigma_points=sigma)), signal
    )
    expected = gaussian_filter1d(values, sigma, truncate=4.0, mode="nearest")
    half = int(4.0 * sigma + 0.5)
    assert np.allclose(out.values[half:-half], expected[half:-half], rtol=0.0, atol=1e-12)


def test_the_edge_of_a_moving_average_is_the_mean_of_the_points_it_can_see() -> None:
    values = np.array([4.0, 8.0, 3.0, 1.0, 7.0, 2.0, 6.0, 5.0])
    signal = raw(np.arange(8.0), values)
    out, _ = smooth_signal(_smooth(content_hash(signal), MovingAverage(window=5)), signal)
    assert out.values[0] == pytest.approx(values[:3].mean())
    assert out.values[1] == pytest.approx(values[:4].mean())
    assert out.values[-1] == pytest.approx(values[-3:].mean())
    assert out.values[-2] == pytest.approx(values[-4:].mean())


# --- what a smoother must keep -------------------------------------------------------------


@given(st.floats(-1e3, 1e3), st.sampled_from(range(len(SMOOTHERS))))
@settings(max_examples=40)
def test_a_constant_stays_constant_edges_included(level: float, which: int) -> None:
    signal = raw(np.arange(60) * 0.5, np.full(60, level))
    out, _ = smooth_signal(_smooth(content_hash(signal), SMOOTHERS[which]), signal)
    assert np.allclose(out.values, level, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("method", [m for m in SMOOTHERS if isinstance(m, SavitzkyGolay)])
def test_savitzky_golay_keeps_a_line_edges_included(method: SavitzkyGolay) -> None:
    line = 3.0 + 0.25 * np.arange(60.0)
    signal = raw(np.arange(60.0), line)
    out, _ = smooth_signal(_smooth(content_hash(signal), method), signal)
    assert np.allclose(out.values, line, rtol=0.0, atol=1e-9)


def test_the_last_point_is_processed_not_copied_or_dropped() -> None:
    values = np.array([1.0, 5.0, 2.0, 8.0, 3.0, 9.0, 4.0])
    signal = raw(np.arange(7.0), values)
    out, _ = smooth_signal(_smooth(content_hash(signal), MovingAverage(window=3)), signal)
    assert out.values[-1] == pytest.approx((9.0 + 4.0) / 2.0)
    assert out.values[0] == pytest.approx((1.0 + 5.0) / 2.0)
    assert out.values.size == 7


# --- masked points -------------------------------------------------------------------------


def test_raise_policy_refuses_masked_points_and_names_the_way_out() -> None:
    signal = prepared(np.arange(8.0), np.arange(8.0), masked=(3,))
    with pytest.raises(PrepInputError) as error:
        smooth_signal(_smooth(content_hash(signal), MovingAverage(window=3)), signal)
    assert str(error.value) == (
        "smooth got a signal with 1 masked points. "
        "Next step: set mask_policy to per_segment to smooth each unmasked run."
    )


@given(
    st.lists(st.integers(8, 40), min_size=2, max_size=4),
    st.lists(st.integers(1, 3), min_size=1, max_size=3),
    st.integers(0, 1000),
)
@settings(max_examples=30)
def test_the_output_is_null_exactly_where_the_input_is_null(
    lengths: list[int], gaps: list[int], seed: int
) -> None:
    rng = np.random.default_rng(seed)
    values, masked = [], []
    for index, length in enumerate(lengths):
        values.extend(rng.normal(0.0, 1.0, length))
        if index < len(lengths) - 1:
            gap = gaps[index % len(gaps)]
            masked.extend(range(len(values), len(values) + gap))
            values.extend([np.nan] * gap)
    signal = prepared(np.arange(len(values)) * 0.1, values, masked=tuple(masked))
    method = SavitzkyGolay(window=5, polyorder=2)
    out, _ = smooth_signal(_smooth(content_hash(signal), method, "per_segment"), signal)
    assert np.array_equal(np.isnan(out.values), np.isnan(signal.values))
    assert np.isnan(out.values).sum() == len(masked)


@given(
    st.lists(st.integers(8, 40), min_size=2, max_size=4),
    st.lists(st.integers(1, 3), min_size=1, max_size=3),
    st.integers(0, 1000),
)
@settings(max_examples=30)
def test_per_segment_smooths_every_run_alone_and_keeps_masked_values(
    lengths: list[int], gaps: list[int], seed: int
) -> None:
    rng = np.random.default_rng(seed)
    pieces, masked, position = [], [], 0
    for index, length in enumerate(lengths):
        pieces.append((position, position + length))
        position += length
        if index < len(lengths) - 1:
            gap = gaps[index % len(gaps)]
            masked.extend(range(position, position + gap))
            position += gap
    n = position
    values = rng.normal(0.0, 1.0, n)
    signal = prepared(np.arange(n) * 0.1, values, masked=tuple(masked))
    method = MovingAverage(window=5)
    out, report = smooth_signal(_smooth(content_hash(signal), method, "per_segment"), signal)
    assert out.masked == tuple(masked)
    assert out.values[masked].tobytes() == values[masked].tobytes()
    for start, stop in pieces:
        alone = raw(np.arange(stop - start) * 0.1, values[start:stop])
        single, _ = smooth_signal(_smooth(content_hash(alone), method), alone)
        assert out.values[start:stop].tobytes() == single.values.tobytes()
    assert report.n_segments == len(pieces)


def test_null_values_of_masked_points_stay_null_and_do_not_spread() -> None:
    values = np.arange(12.0)
    values[5] = np.nan
    signal = prepared(np.arange(12.0), values, masked=(5,))
    out, _ = smooth_signal(
        _smooth(content_hash(signal), MovingAverage(window=3), "per_segment"), signal
    )
    assert np.isnan(out.values[5])
    assert np.isfinite(np.delete(out.values, 5)).all()


def test_a_short_run_is_copied_by_default_and_reported() -> None:
    values = np.array([1.0, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    signal = prepared(np.arange(7.0), values, masked=(1,))
    step = _smooth(content_hash(signal), MovingAverage(window=3), "per_segment")
    out, report = smooth_signal(step, signal)
    assert report.short_runs == ((0, 1),)
    assert out.values[0] == 1.0
    assert out.masked == (1,)
    assert report.n_segments == 1


def test_a_short_run_can_be_masked_instead() -> None:
    values = np.array([1.0, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    signal = prepared(np.arange(7.0), values, masked=(1,))
    step = _smooth(content_hash(signal), MovingAverage(window=3), "per_segment", "mask")
    out, report = smooth_signal(step, signal)
    assert out.masked == (0, 1)
    assert report.short_runs == ((0, 1),)


def test_each_run_has_its_own_uniform_step_and_the_report_uses_their_median() -> None:
    axis = np.r_[np.arange(10) * 0.1, np.arange(10) * 0.3 + 5.0, np.arange(10) * 0.5 + 20.0]
    signal = prepared(axis, np.arange(30.0), masked=())
    gapped = prepared(axis, np.arange(30.0), masked=(10, 20))
    del signal
    step = _smooth(content_hash(gapped), MovingAverage(window=3), "per_segment")
    _, report = smooth_signal(step, gapped)
    assert report.n_segments == 3
    assert report.equivalent_fwhm == pytest.approx(report.equivalent_fwhm_points * 0.3)


def test_a_run_that_is_not_uniform_is_refused() -> None:
    axis = np.r_[np.arange(10) * 0.1, np.arange(10) * 0.3 + 5.0]
    signal = raw(axis, np.arange(20.0))
    with pytest.raises(NonUniformAxisError, match=r"the run 0:20 is not uniform"):
        smooth_signal(_smooth(content_hash(signal), MovingAverage(window=3)), signal)


def test_nothing_to_smooth_is_an_error_not_a_silent_copy() -> None:
    signal = raw([0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(PrepInputError) as error:
        smooth_signal(_smooth(content_hash(signal), MovingAverage(window=5)), signal)
    assert str(error.value) == (
        "no run of unmasked points reaches the kernel length 5. "
        "Next step: use a smaller window or mask less."
    )


@pytest.mark.parametrize("sigma", [1e12, 1e18, 1e19, 1e300, 1.7e308])
def test_a_gaussian_far_longer_than_the_signal_is_refused_before_it_is_built(sigma: float) -> None:
    """NumPy refused such a kernel by its size, with a ValueError or a MemoryError."""
    signal = raw(np.arange(20.0), np.arange(20.0))
    with pytest.raises(PrepInputError, match="no run of unmasked points reaches the kernel length"):
        smooth_signal(_smooth(content_hash(signal), GaussianKernel(sigma_points=sigma)), signal)


@pytest.mark.parametrize(
    "method",
    [
        GaussianKernel(sigma_points=3.0),
        MovingAverage(window=25),
        SavitzkyGolay(window=25, polyorder=2),
    ],
    ids=lambda method: method.method,
)
def test_a_kernel_needs_a_run_of_its_own_length(method: Smoother) -> None:
    """One point less than the 25 of the kernel is refused; 25 and 26 points are smoothed."""
    short = raw(np.arange(24.0), np.arange(24.0))
    with pytest.raises(PrepInputError) as error:
        smooth_signal(_smooth(content_hash(short), method), short)
    assert error.value.problem == "no run of unmasked points reaches the kernel length 25"
    for size in (25, 26):
        signal = raw(np.arange(float(size)), np.ones(size))
        out, report = smooth_signal(_smooth(content_hash(signal), method), signal)
        assert report.n_segments == 1
        assert out.values == pytest.approx(np.ones(size))


# --- sigma ---------------------------------------------------------------------------------


def test_sigma_is_propagated_on_the_diagonal_and_flagged_correlated() -> None:
    signal = raw(np.arange(40.0), _noisy(40), np.full(40, 2.0))
    out, _ = smooth_signal(_smooth(content_hash(signal), MovingAverage(window=5)), signal)
    assert out.sigma is not None
    assert out.sigma[10:30] == pytest.approx(2.0 / math.sqrt(5.0))
    assert out.sigma[0] == pytest.approx(2.0 / math.sqrt(3.0))
    assert out.sigma_correlated is True


@given(st.integers(0, 1000))
@settings(max_examples=20, deadline=None)  # no deadline: one example can exceed 200 ms under load
def test_the_propagated_sigma_matches_the_operator_row_norm(seed: int) -> None:
    rng = np.random.default_rng(seed)
    sigma = rng.uniform(0.5, 2.0, 50)
    signal = raw(np.arange(50.0), rng.normal(size=50), sigma)
    method = SavitzkyGolay(window=7, polyorder=2)
    out, _ = smooth_signal(_smooth(content_hash(signal), method), signal)
    # the operator applied to unit vectors gives its columns, hence the row norms
    columns = np.array(
        [
            smooth_signal(
                _smooth(content_hash(unit := raw(np.arange(50.0), np.eye(50)[j])), method), unit
            )[0].values
            for j in range(50)
        ]
    )
    assert out.sigma is not None
    assert np.allclose(out.sigma, np.sqrt((columns.T**2) @ sigma**2), rtol=1e-12)


def test_a_signal_without_sigma_stays_without() -> None:
    signal = raw(np.arange(20.0), _noisy(20))
    out, _ = smooth_signal(_smooth(content_hash(signal), MovingAverage(window=3)), signal)
    assert out.sigma is None


def test_sigma_of_masked_points_is_kept_null() -> None:
    sigma = np.full(12, 1.0)
    sigma[5] = np.nan
    values = np.arange(12.0)
    values[5] = np.nan
    signal = prepared(np.arange(12.0), values, sigma=sigma, masked=(5,))
    step = _smooth(content_hash(signal), MovingAverage(window=3), "per_segment")
    out, _ = smooth_signal(step, signal)
    assert out.sigma is not None
    assert np.isnan(out.sigma[5])
    assert np.isfinite(np.delete(out.sigma, 5)).all()


# --- the step ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method",
    [
        {"method": "moving_average", "window": 4},
        {"method": "moving_average", "window": 1},
        {"method": "savitzky_golay", "window": 6, "polyorder": 2},
        {"method": "savitzky_golay", "window": 5, "polyorder": 4},
        {"method": "savitzky_golay", "window": 5, "polyorder": -1},
        {"method": "gaussian", "sigma_points": 0.4},
        {"method": "gaussian", "sigma_points": float("inf")},
    ],
)
def test_smoother_parameters_are_bounded(method: dict[str, float | str]) -> None:
    with pytest.raises(ValidationError):
        Smooth.model_validate({"source": ZERO, "method": method})


def test_lineage_units_and_values_of_the_output() -> None:
    signal = raw(np.arange(20.0), _noisy(20), axis_unit="keV", value_unit="counts")
    out, _ = smooth_signal(_smooth(content_hash(signal), MovingAverage(window=3)), signal)
    assert out.parents == (content_hash(signal),)
    assert out.operation.name == "smooth"
    assert (out.axis_unit, out.value_unit) == ("keV", "counts")
    assert out.axis.tobytes() == signal.axis.tobytes()


def test_run_previews_the_smoothed_signal_with_its_report() -> None:
    signal = raw(np.arange(20.0), _noisy(20))
    step = _smooth(content_hash(signal), GaussianKernel(sigma_points=1.0))
    preview = step.run(fetcher(signal))
    assert isinstance(preview, ReportedPreview)
    assert preview.content_id == content_hash(preview.signal)
    assert preview.report.equivalent_fwhm_points == pytest.approx(FWHM_PER_SIGMA)


# --- cases that pin the arithmetic (for mutation testing) --------------------------


def test_an_even_window_says_why_it_is_refused() -> None:
    message = "Value error, the window must be odd, so the smoothed point sits in its centre"
    for method in (
        {"method": "moving_average", "window": 4},
        {"method": "savitzky_golay", "window": 6, "polyorder": 2},
    ):
        with pytest.raises(ValidationError) as error:
            Smooth.model_validate({"source": ZERO, "method": method})
        assert [item["msg"] for item in error.value.errors()] == [message]


def test_the_bias_ratio_accepts_any_positive_width_and_names_the_problem() -> None:
    assert smoothing_bias_ratio(0.5, 2.0) == 0.25
    assert smoothing_bias_ratio(2.0, 0.5) == 4.0
    # a SpectraFitError that is a ValueError too: the message has a next step
    with pytest.raises(PrepInputError) as error:
        smoothing_bias_ratio(1.0, 0.0)
    assert isinstance(error.value, ValueError)
    assert str(error.value) == (
        "both widths must be finite and positive. "
        "Next step: give both widths as positive numbers in one axis unit."
    )


def test_a_run_as_long_as_the_kernel_is_smoothed_and_a_later_short_run_is_reported() -> None:
    values = np.arange(10.0) ** 2
    exact = prepared(np.arange(10.0), values, masked=(3,))
    step = _smooth(content_hash(exact), MovingAverage(window=3), "per_segment")
    out, report = smooth_signal(step, exact)
    assert report.short_runs == ()
    assert report.n_segments == 2
    assert out.values[0] == pytest.approx(0.5)
    assert out.values[5] == pytest.approx((16.0 + 25.0 + 36.0) / 3.0)
    late = prepared(np.arange(10.0), values, masked=(7,))
    _, report = smooth_signal(
        _smooth(content_hash(late), MovingAverage(window=3), "per_segment"), late
    )
    assert report.short_runs == ((8, 10),)
