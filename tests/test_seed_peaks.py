"""Peak finding for seeding.

Methods ``peak-find-prominence-smoothed``, ``peak-find-mexican-hat`` and
``peak-find-second-derivative``. The oracle of the prominence detector is
``scipy.signal.find_peaks`` run on the same smoothed copy: indices and prominences must agree to
1e-12 relative over 50 seeded signals. The two filter detectors are tested against the closed
forms of their kernels and against synthetic peaks of known position and height; the amplitude of
a peak start is the height above the mean of the two bases of the smoothed copy.
"""

import math
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.signal import find_peaks as scipy_find_peaks

import spectrafit
from spectrafit.fitting import seed
from spectrafit.fitting.seed import (
    MexicanHatDetector,
    NoiseEstimate,
    PeakFinding,
    PeakList,
    PeakStart,
    ProminenceDetector,
    SecondDerivativeDetector,
    SeedError,
    estimate_noise,
    find_peaks,
)

type Vector = npt.NDArray[np.float64]

SEEDS = tuple(range(7_100, 7_150))
RELATIVE = 1e-12


def gaussian(x: Vector, height: float, center: float, sigma: float) -> Vector:
    """Evaluate a Gaussian of a given height.

    Args:
        x (Vector): The axis.
        height (float): Value at the centre.
        center (float): Position.
        sigma (float): Width.

    Returns:
        Vector: The values.
    """
    return height * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def noisy_peaks(seed_value: int) -> tuple[Vector, Vector]:
    """Build a seeded signal of two to four Gaussians on a ramp, with noise.

    Args:
        seed_value (int): Seed of the generator.

    Returns:
        tuple[Vector, Vector]: Axis and values.
    """
    rng = np.random.default_rng(seed_value)
    x = np.linspace(0.0, 100.0, 801)
    y = 0.01 * x + rng.normal(0.0, 1.0, x.size)
    for _ in range(int(rng.integers(2, 5))):
        y += gaussian(x, rng.uniform(8.0, 80.0), rng.uniform(5.0, 95.0), rng.uniform(0.8, 3.0))
    return x, y


def clean_suite(heights: tuple[float, ...], sigma: float = 2.0) -> tuple[Vector, Vector]:
    """Build noise-free Gaussians, 12 sigma apart, plus a fixed pseudo-noise of SD about 1.

    Args:
        heights (tuple[float, ...]): One height per peak.
        sigma (float): Width of every peak.

    Returns:
        tuple[Vector, Vector]: Axis and values.
    """
    x = np.linspace(0.0, 12.0 * sigma * (len(heights) + 1), 1200)
    y = np.random.default_rng(5).normal(0.0, 1.0, x.size)
    for k, height in enumerate(heights):
        y += gaussian(x, height, 12.0 * sigma * (k + 1), sigma)
    return x, y


def narrow_suite() -> tuple[Vector, Vector]:
    """Build three Gaussians of 3 points sigma (heights 90, 60, 75) with noise of SD 1.

    Returns:
        tuple[Vector, Vector]: Axis (one unit per point) and values.
    """
    x = np.arange(400.0)
    y = np.random.default_rng(8).normal(0.0, 1.0, x.size)
    for height, center in ((90.0, 100.0), (60.0, 200.0), (75.0, 300.0)):
        y += gaussian(x, height, center, 3.0)
    return x, y


def smoothed_copy(y: Vector, points: int = 5) -> Vector:
    """Smooth like the seeding module does.

    Args:
        y (Vector): The values.
        points (int): Width of the moving average.

    Returns:
        Vector: The smoothed copy.
    """
    return seed._moving_average(y, points)  # noqa: SLF001  # the oracle needs the exact copy


def test_the_default_finding_is_prominence_at_7_5_sigma() -> None:
    finding = PeakFinding()
    assert isinstance(finding.detector, ProminenceDetector)
    assert finding.prominence_sigma == 7.5
    assert finding.max_peaks is None
    assert finding.detector.smooth_points == 5


def test_the_default_threshold_is_7_5_times_the_noise_of_the_raw_values() -> None:
    """Sigma is the noise of the raw values, not of the smoothed copy."""
    x, y = noisy_peaks(SEEDS[0])
    found = find_peaks(x, y)
    noise = estimate_noise(y)
    assert found.noise == noise
    assert found.threshold == 7.5 * noise.sigma
    assert found.finding == PeakFinding()


def test_a_peak_just_below_7_5_sigma_is_not_found_and_one_just_above_is() -> None:
    """A noise-free peak, scaled so that its prominence on the smoothed copy is 7.3 or 7.7."""
    x = np.linspace(0.0, 100.0, 1001)
    unit = gaussian(x, 1.0, 50.0, 4.0)
    unit_prominence = float(
        scipy_find_peaks(smoothed_copy(unit), prominence=0.0)[1]["prominences"][0]
    )
    noise = NoiseEstimate(sigma=1.0, n_used=x.size, method="mad_first_difference")
    below = find_peaks(x, unit * 7.3 / unit_prominence, noise=noise)
    above = find_peaks(x, unit * 7.7 / unit_prominence, noise=noise)
    assert below.peaks == ()
    assert len(above.peaks) == 1
    assert above.peaks[0].prominence == pytest.approx(7.7, rel=1e-9)


@pytest.mark.parametrize("seed_value", SEEDS)
def test_indices_and_prominences_equal_scipys_on_the_smoothed_copy(seed_value: int) -> None:
    x, y = noisy_peaks(seed_value)
    found = find_peaks(x, y)
    indices, properties = scipy_find_peaks(smoothed_copy(y), prominence=found.threshold)
    assert [peak.index for peak in found.peaks] == indices.tolist()
    expected = properties["prominences"]
    assert [peak.prominence for peak in found.peaks] == pytest.approx(expected, rel=RELATIVE)


@pytest.mark.parametrize("seed_value", SEEDS[:10])
def test_plateaus_and_ties_follow_scipys_rules(seed_value: int) -> None:
    """Quantised values make flat tops and equal heights; the rules are scipy's."""
    rng = np.random.default_rng(seed_value)
    x = np.arange(400.0)
    y = np.round(np.cumsum(rng.normal(0.0, 1.0, x.size)) / 2.0)
    noise = NoiseEstimate(sigma=0.2, n_used=x.size, method="mad_first_difference")
    finding = PeakFinding(detector=ProminenceDetector(smooth_points=1), prominence_sigma=5.0)
    found = find_peaks(x, y, finding=finding, noise=noise)
    indices, properties = scipy_find_peaks(y, prominence=found.threshold)
    assert [peak.index for peak in found.peaks] == indices.tolist()
    assert [peak.prominence for peak in found.peaks] == pytest.approx(
        properties["prominences"], rel=RELATIVE
    )


def test_the_most_prominent_peaks_are_kept_and_listed_by_ascending_centre() -> None:
    x, y = clean_suite((30.0, 90.0, 60.0, 45.0))
    everything = find_peaks(x, y)
    assert len(everything.peaks) == 4
    assert [p.center for p in everything.peaks] == sorted(p.center for p in everything.peaks)
    kept = find_peaks(x, y, finding=PeakFinding(max_peaks=2))
    assert len(kept.peaks) == 2
    heights = sorted(p.height for p in everything.peaks)
    assert sorted(p.height for p in kept.peaks) == pytest.approx(heights[-2:])
    assert [p.center for p in kept.peaks] == sorted(p.center for p in kept.peaks)


@pytest.mark.parametrize(
    "detector",
    [ProminenceDetector(), MexicanHatDetector(), SecondDerivativeDetector()],
    ids=["prominence", "mexican_hat", "second_derivative"],
)
def test_pure_noise_gives_no_peak(
    detector: ProminenceDetector | MexicanHatDetector | SecondDerivativeDetector,
) -> None:
    finding = PeakFinding(detector=detector)
    for seed_value in range(40):
        y = np.random.default_rng(seed_value).normal(0.0, 3.0, 600)
        assert find_peaks(np.arange(600.0), y, finding=finding).peaks == ()


@given(scale=st.floats(min_value=0.05, max_value=200.0), shift=st.floats(-500.0, 500.0))
@settings(max_examples=30, deadline=None)
def test_the_peaks_do_not_depend_on_the_unit_or_the_level_of_the_values(
    scale: float, shift: float
) -> None:
    x, y = clean_suite((60.0, 90.0))
    reference = find_peaks(x, y)
    scaled = find_peaks(x, scale * y + shift)
    assert [p.index for p in scaled.peaks] == [p.index for p in reference.peaks]
    for got, want in zip(scaled.peaks, reference.peaks, strict=True):
        assert got.prominence == pytest.approx(scale * want.prominence, rel=1e-6)


_CWT = "find_peaks" + "_cwt"


def test_the_continuous_wavelet_finder_is_absent_from_the_source_tree() -> None:
    root = Path(spectrafit.__file__).parent
    assert not hasattr(seed, _CWT)
    assert _CWT not in dir(seed)
    offenders = [
        path.name for path in root.rglob("*.py") if _CWT in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_every_output_is_a_frozen_start_value_with_an_approximate_width() -> None:
    x, y = clean_suite((70.0, 50.0))
    found = find_peaks(x, y)
    assert isinstance(found, PeakList)
    assert len(found.peaks) == 2
    for peak in found.peaks:
        assert isinstance(peak, PeakStart)
        assert peak.kind == "start_value"
        assert peak.sigma_status == "approximate"
        with pytest.raises(ValidationError):
            peak.center = 0.0  # ty: ignore[invalid-assignment]  # a frozen model refuses the write
    with pytest.raises(ValidationError):
        found.threshold = 0.0  # ty: ignore[invalid-assignment]  # a frozen model refuses the write


def test_a_forged_start_value_is_refused() -> None:
    good = {
        "kind": "start_value",
        "index": 3,
        "center": 1.0,
        "height": 2.0,
        "prominence": 1.0,
        "sigma": 0.5,
        "sigma_status": "approximate",
    }
    assert PeakStart.model_validate(good).index == 3
    for change in (
        {"kind": "result"},
        {"sigma_status": "exact"},
        {"sigma": 0.0},
        {"prominence": -1.0},
        {"unit": "eV"},
    ):
        with pytest.raises(ValidationError):
            PeakStart.model_validate({**good, **change})


def test_a_peak_list_must_run_in_ascending_position() -> None:
    x, y = clean_suite((70.0, 50.0))
    found = find_peaks(x, y)
    with pytest.raises(ValidationError):
        PeakList(
            peaks=tuple(reversed(found.peaks)),
            noise=found.noise,
            threshold=found.threshold,
            finding=found.finding,
        )


def test_a_clean_gaussian_gives_its_position_height_and_width() -> None:
    x = np.linspace(0.0, 100.0, 1001)
    y = gaussian(x, 40.0, 37.3, 3.0) + 5.0
    noise = NoiseEstimate(sigma=0.5, n_used=x.size, method="mad_first_difference")
    (peak,) = find_peaks(x, y, noise=noise).peaks
    assert peak.center == pytest.approx(37.3, abs=0.05)
    assert peak.height == pytest.approx(40.0, rel=0.05)
    assert peak.sigma == pytest.approx(3.0, rel=0.1)
    assert peak.prominence == pytest.approx(40.0, rel=0.05)


def test_the_width_is_never_below_one_grid_step() -> None:
    x = np.linspace(0.0, 100.0, 201)
    y = gaussian(x, 50.0, 50.0, 0.1)
    noise = NoiseEstimate(sigma=0.5, n_used=x.size, method="mad_first_difference")
    (peak,) = find_peaks(x, y, noise=noise).peaks
    assert peak.sigma >= 0.5 * (1.0 - 1e-12)


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (np.arange(5.0), np.arange(5.0)),
        (np.arange(40.0), np.append(np.arange(39.0), np.nan)),
        (np.arange(40.0)[::-1], np.arange(40.0)),
        (np.arange(40.0), np.arange(39.0)),
    ],
    ids=["too_short", "nan", "descending_axis", "length_mismatch"],
)
def test_bad_input_is_a_seed_error_with_a_next_step(x: Vector, y: Vector) -> None:
    with pytest.raises(SeedError) as caught:
        find_peaks(x, y)
    assert caught.value.next_step


def test_a_flat_signal_has_no_noise_floor_and_is_refused() -> None:
    with pytest.raises(SeedError):
        find_peaks(np.arange(60.0), np.full(60, 2.0))


def test_a_zero_noise_is_refused_instead_of_flagging_every_ripple() -> None:
    noise = NoiseEstimate(sigma=0.0, n_used=60, method="mad_first_difference")
    with pytest.raises(SeedError):
        find_peaks(np.arange(60.0), np.sin(np.arange(60.0)), noise=noise)


@pytest.mark.parametrize("width", [1.0, 2.5, 4.0])
def test_the_mexican_hat_kernel_is_its_closed_form(width: float) -> None:
    kernel = seed._mexican_hat_kernel(width)  # noqa: SLF001  # the closed form is the contract
    half = (kernel.size - 1) // 2
    offsets = np.arange(-half, half + 1, dtype=np.float64)
    u2 = (offsets / width) ** 2
    assert kernel.size % 2 == 1
    assert half == math.ceil(5.0 * width)
    assert kernel == pytest.approx((1.0 - u2) * np.exp(-0.5 * u2), rel=1e-12, abs=1e-15)
    assert kernel[half] == 1.0
    assert abs(kernel.sum()) < 1e-3 * np.abs(kernel).sum()


@pytest.mark.parametrize("points", [1, 3, 5, 9])
def test_the_second_derivative_kernel_is_a_box_times_minus_the_second_difference(
    points: int,
) -> None:
    kernel = seed._second_derivative_kernel(points)  # noqa: SLF001  # the closed form is the contract
    expected = np.convolve(np.full(points, 1.0 / points), [-1.0, 2.0, -1.0])
    assert kernel.size == points + 2
    assert kernel == pytest.approx(expected, rel=1e-12, abs=1e-15)
    assert kernel.sum() == pytest.approx(0.0, abs=1e-12)


def test_the_matched_filter_threshold_is_scaled_by_the_noise_gain() -> None:
    x, y = clean_suite((80.0,))
    noise = estimate_noise(y)
    hat = PeakFinding(detector=MexicanHatDetector(width_points=3.0))
    gain = float(np.linalg.norm(seed._mexican_hat_kernel(3.0)))  # noqa: SLF001  # the contract
    assert find_peaks(x, y, finding=hat).threshold == pytest.approx(7.5 * noise.sigma * gain)
    second = PeakFinding(detector=SecondDerivativeDetector(smooth_points=5))
    gain = float(np.linalg.norm(seed._second_derivative_kernel(5)))  # noqa: SLF001  # the contract
    assert find_peaks(x, y, finding=second).threshold == pytest.approx(7.5 * noise.sigma * gain)


def test_the_filter_gain_is_the_noise_gain_of_the_response() -> None:
    """The scaling is right: white noise filtered with the kernel has SD sigma times the norm."""
    kernel = seed._mexican_hat_kernel(3.0)  # noqa: SLF001  # the contract
    noise = np.random.default_rng(3).normal(0.0, 1.0, 200_000)
    response = np.convolve(noise, kernel, mode="valid")
    assert response.std() == pytest.approx(np.linalg.norm(kernel), rel=0.01)


@pytest.mark.parametrize(
    "detector",
    [MexicanHatDetector(width_points=3.0), SecondDerivativeDetector(smooth_points=5)],
    ids=["mexican_hat", "second_derivative"],
)
def test_the_filter_detectors_find_the_peaks_of_a_suite(
    detector: MexicanHatDetector | SecondDerivativeDetector,
) -> None:
    x, y = narrow_suite()
    found = find_peaks(x, y, finding=PeakFinding(detector=detector))
    assert len(found.peaks) == 3
    for peak, (center, height) in zip(
        found.peaks, ((100.0, 90.0), (200.0, 60.0), (300.0, 75.0)), strict=True
    ):
        assert peak.center == pytest.approx(center, abs=1.0)
        assert peak.height == pytest.approx(height, rel=0.15)
        assert peak.sigma_status == "approximate"
        assert peak.kind == "start_value"


def test_a_filter_detector_gives_the_same_start_description_as_the_prominence_detector() -> None:
    x = np.linspace(0.0, 100.0, 1001)
    y = gaussian(x, 40.0, 37.3, 3.0)
    noise = NoiseEstimate(sigma=0.3, n_used=x.size, method="mad_first_difference")
    base = find_peaks(x, y, noise=noise).peaks
    hat = find_peaks(
        x, y, finding=PeakFinding(detector=MexicanHatDetector(width_points=20.0)), noise=noise
    ).peaks
    assert len(base) == len(hat) == 1
    assert hat[0].index == base[0].index
    assert hat[0].center == pytest.approx(base[0].center, abs=1e-9)
    assert hat[0].height == pytest.approx(base[0].height, rel=1e-9)


def test_the_method_ids_are_the_registered_ones() -> None:
    assert ProminenceDetector.METHOD_ID == "peak-find-prominence-smoothed"
    assert MexicanHatDetector.METHOD_ID == "peak-find-mexican-hat"
    assert SecondDerivativeDetector.METHOD_ID == "peak-find-second-derivative"


def test_the_finding_models_refuse_bad_settings() -> None:
    for call in (
        lambda: ProminenceDetector(smooth_points=4),
        lambda: ProminenceDetector(smooth_points=0),
        lambda: SecondDerivativeDetector(smooth_points=2),
        lambda: MexicanHatDetector(width_points=0.5),
        lambda: PeakFinding(prominence_sigma=0.0),
        lambda: PeakFinding(max_peaks=0),
        lambda: PeakFinding.model_validate({"detector": {"method": "cwt"}}),
    ):
        with pytest.raises(ValidationError):
            call()
    parsed = PeakFinding.model_validate(
        {"detector": {"method": "mexican_hat", "width_points": 2.0}}
    )
    assert isinstance(parsed.detector, MexicanHatDetector)
    assert PeakFinding.model_validate_json(parsed.model_dump_json()) == parsed


@pytest.mark.parametrize(
    ("start", "expected"),
    [(0, 3), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3), (6, 8), (8, 8)],
)
def test_climbing_stops_at_the_nearest_local_maximum(start: int, expected: int) -> None:
    values = np.array([0.0, 1.0, 2.0, 5.0, 3.0, 1.0, 2.0, 4.0, 6.0])
    assert seed._climb(values, start) == expected  # noqa: SLF001  # the walk is the contract


def test_a_filter_hit_off_the_smoothed_top_is_moved_onto_it() -> None:
    """The response peaks at the true centre; the smoothed copy may peak a point away."""
    x, y = narrow_suite()
    hat = find_peaks(x, y, finding=PeakFinding(detector=MexicanHatDetector(width_points=3.0)))
    base = find_peaks(x, y)
    smoothed = smoothed_copy(y)
    for peak in hat.peaks:
        assert smoothed[peak.index] >= smoothed[peak.index - 1]
        assert smoothed[peak.index] >= smoothed[peak.index + 1]
    assert {p.index for p in hat.peaks} <= {p.index for p in base.peaks}


FWHM_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
"""Sigma of a Gaussian of FWHM 1."""


@pytest.mark.parametrize("separation", [1.0, 1.1, 1.2, 1.5])
def test_a_resolved_equal_doublet_gives_each_top_its_own_centre_and_width(
    separation: float,
) -> None:
    """Hand oracle: two noise-free Gaussians of FWHM 1 at -D/2 and +D/2, 20 points per FWHM.

    The dip stays above half height up to D = 1.2, so a top fit over every point above half
    height spans both tops; it stops at the dip instead.

    Tolerance class: a start value, so a threshold, not a pin. The centre bound is 0.2 FWHM; at D =
    1.0 the observed errors are +0.195 and -0.185, so that row has almost no margin.
    """
    x = np.arange(-5.0, 5.0 + 1e-9, 0.05)
    y = gaussian(x, 1.0, -separation / 2.0, FWHM_SIGMA)
    y += gaussian(x, 1.0, separation / 2.0, FWHM_SIGMA)
    noise = NoiseEstimate(sigma=1e-3, n_used=x.size, method="mad_third_difference")
    left, right = find_peaks(x, y, noise=noise).peaks
    assert left.center == pytest.approx(-separation / 2.0, abs=0.2)
    assert right.center == pytest.approx(separation / 2.0, abs=0.2)
    for peak in (left, right):
        assert FWHM_SIGMA / 1.5 <= peak.sigma <= 1.5 * FWHM_SIGMA


def test_the_kept_peak_of_a_doublet_still_stops_at_the_dip() -> None:
    """A neighbour dropped by ``max_peaks`` still limits the top fit: it passed the threshold."""
    x = np.arange(-5.0, 5.0 + 1e-9, 0.05)
    y = gaussian(x, 1.0, -0.6, FWHM_SIGMA) + gaussian(x, 0.9, 0.6, FWHM_SIGMA)
    noise = NoiseEstimate(sigma=1e-3, n_used=x.size, method="mad_third_difference")
    (kept,) = find_peaks(x, y, noise=noise, finding=PeakFinding(max_peaks=1)).peaks
    assert kept.center == pytest.approx(-0.6, abs=0.2)
    assert kept.sigma <= 1.5 * FWHM_SIGMA


@pytest.mark.parametrize(("limits", "low", "high"), [((2, 8), 2, 8), ((0, 10), 1, 9)])
def test_the_top_fit_uses_the_points_above_half_height_up_to_the_limits(
    limits: tuple[int, int], low: int, high: int
) -> None:
    """Oracle: numpy's parabola through the log of exactly the points ``low .. high``.

    The values are a peak above half height at indices 1 to 9 (0.4 of the top at 0 and 10); the
    limits cut the walk at 2 and 8, the dips; without a limit closer in, half height stops it.
    """
    xs = np.arange(11, dtype=np.float64)
    smoothed = np.array([0.4, 0.55, 0.62, 0.8, 0.93, 1.0, 0.95, 0.85, 0.66, 0.52, 0.4])
    center, width = seed._top_fit(xs, smoothed, 5, 0.0, limits)  # noqa: SLF001  # the limits are the contract
    c, b, _ = np.polyfit(xs[low : high + 1] - 5.0, np.log(smoothed[low : high + 1]), 2)
    assert center == pytest.approx(5.0 - 0.5 * b / c, rel=1e-12)
    assert width == pytest.approx(min(math.sqrt(-0.5 / c), xs[high] - xs[low]), rel=1e-12)


@pytest.mark.parametrize(
    ("curvature", "span", "expected"),
    [
        (-0.5, 1.0, 1.0),
        (-0.5 * (1.0 + 1e-15), 1.0, math.sqrt(0.5 / (0.5 * (1.0 + 1e-15)))),
        (-0.5 * (1.0 - 1e-15), 1.0, 1.0),
        (-2.0, 1.0, 0.5),
        (-0.02, 1.0, 1.0),
    ],
    ids=["at the span", "just below", "just above", "narrow", "wide"],
)
def test_the_start_width_is_capped_at_the_span_of_the_fitted_top(
    curvature: float, span: float, expected: float
) -> None:
    """``sqrt(-1 / (2 c))`` up to the span: at, just inside and just beyond the cap."""
    width = seed._gaussian_width(curvature, span)  # noqa: SLF001  # the cap is the contract
    assert width == expected
    assert width <= span


def test_a_flat_topped_peak_gets_the_span_of_its_top_as_width() -> None:
    """A super-Gaussian of order 100 has a top flatter than any Gaussian over its half height.

    Its log is ``-(x/s)^100``; numpy's parabola through the log of the smoothed points above half
    height gives a sigma of 9.75 for ``s = 3``, above the 5.96 the top spans, so the cap binds.
    """
    x = np.linspace(-10.0, 10.0, 2001)
    y = 50.0 * np.exp(-((x / 3.0) ** 100))
    noise = NoiseEstimate(sigma=0.1, n_used=x.size, method="mad_third_difference")
    (peak,) = find_peaks(x, y, noise=noise).peaks
    above = x[_smoothed_above_half(y)]
    assert peak.sigma == pytest.approx(above[-1] - above[0], rel=1e-12)
    assert peak.sigma < 2.0 * 3.0 * math.log(2.0) ** (1.0 / 100.0)


def _smoothed_above_half(y: Vector) -> npt.NDArray[np.bool_]:
    """Mark the points of the 5-point moving average above half its height (bases at 0).

    Args:
        y (Vector): The values, ending at 0 on both sides.

    Returns:
        npt.NDArray[np.bool_]: True above half the maximum.
    """
    smoothed = smoothed_copy(y)
    return smoothed > 0.5 * smoothed.max()
