r"""The imaging correction of a planar detector on synthetic spectra.

The detector is invented: 500 pixels, about 0.08 eV per pixel, an elastic line of 800 counts and
width 3 pixels that follows the incident energy, two fluorescence lines that keep their pixels and
are up to six times as strong, Poisson counts on a background of 20.

Can the coefficients meet their intervals? A line of these counts has a centre good to
:math:`\sqrt{2 s / (\sqrt\pi A)} \approx 0.07` pixels at worst (noise of the top at every point),
6 meV. Ten lines over 400 pixels then fix the energy at the middle to about 2 meV and the slope
to 2e-5 eV per pixel, so an interval test has something to test. Over 80 seeds the mean square of
the coefficient errors in units of the covariance has the expectation 1 and the standard error
:math:`\sqrt{2 / (2 \cdot 80)} = 0.11`; it is asked for within four. The covariance never shrinks
below that of the line fits and grows with the scatter, so it errs to the safe side by design.

`tracked_line` is a simple second way: subtract
the median spectrum, follow the highest point, take a centroid, fit a straight line. It finds the
same axis where it is applicable. Difference: it has no uncertainty.
"""

import itertools
import math
from collections.abc import Sequence
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.optimize import least_squares
from tests.prep_signals import OPERATION, SOURCE
from tests.read_fixtures import refusal

from spectrafit.fitting.seed import PeakStart
from spectrafit.modules.detector_axis import (
    AxisPolynomial,
    CalibrationOptions,
    DetectorCalibration,
    _fit_curve,
    _moving_line,
    _Peak,
    calibrate_detector,
    calibrated_spectrum,
    loss_axis_sigma,
)
from spectrafit.modules.loss_axis import AxisError, find_elastic_line, loss_spectrum
from spectrafit.project import PreparedSignal, RawSignal, content_hash
from spectrafit.project.conditions import Condition

type Vector = npt.NDArray[np.float64]

PIXELS: Final[Vector] = np.arange(500.0)
STRAIGHT: Final = (500.0, 0.08)
CURVED: Final = (500.0, 0.08, 4e-5)
FALLING: Final = (500.0, -0.08)
MIDDLE: Final = 250.0
FIXED: Final = ((170.0, 5000.0, 6.0), (330.0, 2500.0, 6.0))


def energy_of(pixel: Vector | float, truth: Sequence[float]) -> Vector:
    """Give the true energy of a pixel.

    Returns:
        Vector: The polynomial about the middle pixel.
    """
    return np.polynomial.polynomial.polyval(np.asarray(pixel) - MIDDLE, list(truth))


def pixel_of(energy: float, truth: Sequence[float]) -> float:
    """Give the true pixel of an energy, by interpolation on a fine grid.

    Returns:
        float: The pixel.
    """
    grid = np.linspace(-100.0, 600.0, 700001)
    values = energy_of(grid, truth)
    order = np.argsort(values)
    return float(np.interp(energy, values[order], grid[order]))


def bump(center: float, height: float, width: float) -> Vector:
    """Give a Gaussian over the pixels.

    Returns:
        Vector: The values.
    """
    return height * np.exp(-0.5 * ((PIXELS - center) / width) ** 2)


def spectrum(  # noqa: PLR0913  # one keyword per ingredient of the synthetic spectrum
    incident: float,
    rng: np.random.Generator,
    truth: Sequence[float] = STRAIGHT,
    *,
    height: float = 800.0,
    loss: float | None = None,
    fixed: Sequence[tuple[float, float, float]] = FIXED,
    sigma: bool = True,
    energy_sigma: float | None = None,
) -> RawSignal:
    """Draw one detector spectrum at an incident energy.

    Returns:
        RawSignal: The counts, with a second line ``loss`` below the elastic one if given.
    """
    mean = 20.0 + bump(pixel_of(incident, truth), height, 3.0)
    for center, strength, width in fixed:
        mean = mean + bump(center, strength, width)
    if loss is not None:
        mean = mean + bump(pixel_of(incident - loss, truth), 2.0 * height, 4.0)
    counts = rng.poisson(mean).astype(np.float64)
    return RawSignal(
        axis=PIXELS,
        values=counts,
        sigma=np.sqrt(np.maximum(counts, 1.0)) if sigma else None,
        axis_unit="pixel",
        value_unit="counts",
        source=SOURCE,
        conditions=(
            Condition(name="incident_energy", value=incident, sigma=energy_sigma, unit="eV"),
        ),
    )


def series(  # noqa: PLR0913  # as spectrum
    seed: int,
    truth: Sequence[float] = STRAIGHT,
    *,
    count: int = 15,
    height: float = 800.0,
    loss: float | None = None,
    fixed: Sequence[tuple[float, float, float]] = FIXED,
) -> list[RawSignal]:
    """Draw spectra at incident energies spread over the detector.

    Returns:
        list[RawSignal]: One per energy.
    """
    rng = np.random.default_rng(seed)
    ends = energy_of(np.array([40.0, 460.0]), truth)
    energies = np.linspace(ends[0], ends[1], count)
    return [spectrum(float(e), rng, truth, height=height, loss=loss, fixed=fixed) for e in energies]


def kinds(calibration: DetectorCalibration) -> set[str]:
    """Name the warnings of a calibration.

    Returns:
        set[str]: Their kinds.
    """
    return {warning.kind for warning in calibration.warnings}


def distance(calibration: DetectorCalibration, truth: Sequence[float]) -> float:
    """Give the squared distance of the coefficients from the truth in units of the covariance.

    Returns:
        float: Divided by the number of coefficients, so 1 is expected.
    """
    curve = calibration.curve.about(MIDDLE)
    miss = np.array(curve.coefficients) - np.array(truth)
    return float(np.dot(miss, np.linalg.solve(np.array(curve.covariance), miss))) / len(miss)


def tracked_line(spectra: Sequence[RawSignal]) -> tuple[float, float]:
    """Follow the line through a map with simple arithmetic.

    Returns:
        tuple[float, float]: Slope and energy at pixel 0.
    """
    counts = np.array([s.values for s in spectra])
    energies = np.array([s.conditions[0].value for s in spectra])
    moving = np.clip(counts - np.median(counts, axis=0), 0.0, None)
    centers = []
    for row in moving:
        top = int(np.argmax(row[3:-3])) + 3
        part = row[top - 2 : top + 3]
        centers.append(float(np.arange(top - 2, top + 3) @ part / part.sum()))
    places, keep = np.array(centers), np.ones(len(centers), dtype=bool)
    for _ in range(6):
        slope, level = np.polyfit(places[keep], energies[keep], 1)
        miss = np.abs(energies - slope * places - level)
        keep = miss < max(3.0 * 1.48 * float(np.median(miss[keep])), 0.6)
    return float(slope), float(level)


@pytest.mark.parametrize(
    "truth", [STRAIGHT, CURVED, FALLING], ids=["straight", "curved", "falling"]
)
def test_the_coefficients_are_found_within_their_covariance(truth: tuple[float, ...]) -> None:
    """Three seeds of each detector, far inside the 1e-6 limit of the chi-squared."""
    for seed in range(3):
        found = calibrate_detector(
            series(seed, truth), CalibrationOptions(order=1 if len(truth) == len(STRAIGHT) else 2)
        )
        assert distance(found, truth) < 10.0
        assert found.curve.about(MIDDLE).coefficients[1] == pytest.approx(truth[1], abs=1e-4)
        assert found.fixed_lines == pytest.approx((170.0, 330.0), abs=0.5)
        assert {spectrum.reason for spectrum in found.rejected} <= {"no_line", "blended"}
        assert len(found.lines) + len(found.rejected) == 15
        assert kinds(found) <= {"spectra_left_out"}


def test_the_covariance_is_honest_over_seeds() -> None:
    """Mean squared error in units of the covariance; see the module docstring for the bound."""
    seeds = 80
    fixed = ((330.0, 2500.0, 6.0),)
    pulls = [
        distance(calibrate_detector(series(100 + s, count=11, fixed=fixed)), STRAIGHT)
        for s in range(seeds)
    ]
    assert abs(float(np.mean(pulls)) - 1.0) < 4.0 * math.sqrt(1.0 / seeds)


def test_the_port_of_the_arithmetic_finds_the_same_axis() -> None:
    """Strong elastic lines and weak fluorescence, where following the maximum works."""
    spectra = series(5, height=3000.0, fixed=((170.0, 300.0, 6.0),))
    slope, level = tracked_line(spectra)
    ours = calibrate_detector(spectra).curve.about(0.0).coefficients
    assert ours[1] == pytest.approx(slope, rel=1e-3)
    assert ours[0] == pytest.approx(level, abs=0.03)


def test_a_weak_moving_line_wins_over_strong_fixed_ones() -> None:
    """The elastic line has a fiftieth of the counts of a line that does not move."""
    strong = ((170.0, 20000.0, 5.0), (330.0, 20000.0, 5.0))
    found = calibrate_detector(series(2, height=400.0, fixed=strong))
    assert found.curve.about(MIDDLE).coefficients == pytest.approx(STRAIGHT, rel=2e-3)


def test_fixed_lines_alone_give_no_axis() -> None:
    """Without a moving line there is an error, never an axis through the fluorescence."""
    problem, step = refusal(lambda: calibrate_detector(series(3, height=0.0)))
    assert "no line moves" in problem
    assert "30 peaks keep their pixel" in problem
    assert "above the edge" in step


@pytest.mark.parametrize("truth", [STRAIGHT, FALLING], ids=["rising", "falling"])
def test_the_elastic_line_is_told_from_a_loss_that_moves_with_it(truth: tuple[float, ...]) -> None:
    """The loss line has twice the counts and a constant distance of 4 eV."""
    found = calibrate_detector(series(4, truth, loss=4.0, fixed=((330.0, 2500.0, 6.0),)))
    assert found.curve.about(MIDDLE).coefficients[0] == pytest.approx(500.0, abs=0.05)
    assert "several_moving_lines" in kinds(found)


def partly_elastic(
    seed: int,
    shown: Sequence[int],
    truth: Sequence[float] = STRAIGHT,
    fixed: Sequence[tuple[float, float, float]] = (),
    count: int = 15,
) -> list[RawSignal]:
    """Draw spectra that all show a loss line 4 eV down, and only some the elastic line.

    Returns:
        list[RawSignal]: Spectra from 488 to 516 eV; the loss line has twice the counts.
    """
    rng = np.random.default_rng(seed)
    return [
        spectrum(
            float(energy),
            rng,
            truth,
            height=800.0 if number in shown else 0.0,
            fixed=(*fixed, (pixel_of(float(energy) - 4.0, truth), 1600.0, 4.0)),
        )
        for number, energy in enumerate(np.linspace(488.0, 516.0, count))
    ]


@pytest.mark.parametrize("truth", [STRAIGHT, FALLING, CURVED], ids=["rising", "falling", "curved"])
@pytest.mark.parametrize("shown", [(1, 4, 7, 10, 13), (0, 2, 5, 7, 9, 11, 14)], ids=["5", "7"])
def test_an_elastic_line_in_the_minority_wins_over_a_loss_in_all_spectra(
    truth: tuple[float, ...], shown: tuple[int, ...]
) -> None:
    """The loss line has more spectra and more counts, yet its axis is 4 eV wrong."""
    options = CalibrationOptions(order=1 if len(truth) == len(STRAIGHT) else 2)
    for seed in range(3):
        found = calibrate_detector(partly_elastic(seed, shown, truth), options)
        assert distance(found, truth) < 10.0
        assert len(found.lines) == len(shown)
        assert {"several_moving_lines", "spectra_left_out"} <= kinds(found)
        assert "line_above" not in kinds(found)


def test_an_elastic_line_in_the_minority_wins_beside_fluorescence() -> None:
    """A fixed line, and the elastic line in a third of 15 and of 21 spectra."""
    for count in (15, 21):
        shown = tuple(range(1, count, 3))
        spectra = partly_elastic(1, shown, fixed=((330.0, 2500.0, 6.0),), count=count)
        found = calibrate_detector(spectra)
        assert distance(found, STRAIGHT) < 10.0
        assert "several_moving_lines" in kinds(found)


@pytest.mark.parametrize(
    ("order", "shown", "offset", "warned"),
    [
        (1, (), -4.0, False),
        (1, (8,), -4.0, True),
        (1, (2, 11), -4.0, True),
        (1, (2, 7, 11), 0.0, False),
        (2, (2, 7, 11), -4.0, True),
        (2, (2, 5, 8, 11), 0.0, False),
    ],
)
def test_too_few_elastic_lines_for_a_curve_give_a_warning(
    order: int, shown: tuple[int, ...], offset: float, *, warned: bool
) -> None:
    """At ``order + 2`` energies the elastic line is taken; below that, ``line_above`` says so.

    Without any elastic line nothing in the data tells that the axis is off.
    """
    truth = STRAIGHT if order == 1 else CURVED
    options = CalibrationOptions(order=1 if order == 1 else 2)
    found = calibrate_detector(partly_elastic(3, shown, truth), options)
    middle = found.curve.about(MIDDLE).coefficients[0]
    assert middle == pytest.approx(500.0 - offset, abs=0.05)
    assert ("line_above" in kinds(found)) == warned
    assert ("several_moving_lines" in kinds(found)) == (offset == 0.0)


def ideal_peak(energy: float, above: float = 0.0) -> _Peak:
    """Give a peak ``above`` pixels from the elastic line at 0.1 eV per pixel, tolerance 1 pixel.

    Returns:
        _Peak: The peak; its spectrum is numbered by the energy in units of 1 meV.
    """
    start = PeakStart(
        index=0, center=10.0 * (energy - 500.0) + above, height=100.0, prominence=100.0, sigma=2.0
    )
    return _Peak(
        spectrum=round(1000.0 * (energy - 500.0)), energy=energy, start=start, tolerance=1.0
    )


@pytest.mark.parametrize(
    ("extra", "taken", "above"),
    [
        (((502.0, 40.0), (505.0, 41.9), (508.0, 40.0)), True, 0),
        (((502.0, 40.0), (505.0, 42.1), (508.0, 40.0)), False, 3),
        (((502.0, 40.0), (508.0, 40.0)), False, 2),
        (((504.0, 40.0), (504.21, 40.0), (504.42, 40.0)), True, 0),
        (((504.0, 40.0), (504.19, 40.0), (504.38, 40.0)), False, 3),
        (((505.0, 2.1),), False, 1),
        (((505.0, 1.9),), False, 0),
        (((505.0, -40.0),), False, 0),
    ],
    ids=["near", "apart", "two", "travels", "stands", "beyond", "within", "loss"],
)
def test_the_bounds_of_a_line_above(
    extra: tuple[tuple[float, float], ...], *, taken: bool, above: int
) -> None:
    """Two tolerances from a constant distance, four of travel, three energies, for order 1."""
    energies = {500.0 + step for step in range(10)} | {energy for energy, _ in extra}
    line = [ideal_peak(energy) for energy in sorted(energies)]
    more = [ideal_peak(energy, distance) for energy, distance in extra]
    found = _moving_line(sorted([*line, *more], key=lambda p: p.energy), 1)
    assert found is not None
    assert found.track == tuple(more if taken else line)
    assert found.parallel == ((tuple(line),) if taken else ())
    assert len(found.above) == above


def test_spectra_left_out_are_warned_about() -> None:
    """One of twelve spectra has no elastic line; without it nothing is left out."""
    rng = np.random.default_rng(29)
    energies = np.linspace(484.0, 516.0, 12)
    spectra = [spectrum(float(e), rng, fixed=()) for e in energies]
    assert kinds(calibrate_detector(spectra)) == set()
    spectra[5] = spectrum(float(energies[5]), rng, height=0.0, fixed=())
    found = calibrate_detector(spectra)
    assert [r.reason for r in found.rejected] == ["no_line"]
    assert [w.message for w in found.warnings if w.kind == "spectra_left_out"] == [
        "1 of 12 spectra were left out; see rejected"
    ]


def test_a_line_on_the_flank_of_a_fixed_line_is_left_out() -> None:
    """Pixel 200 is 30 from a fixed line of width 6: a peak of its own, on a bent background."""
    rng = np.random.default_rng(28)
    places = [60.0, 100.0, 200.0, 250.0, 280.0, 400.0, 440.0]
    energies = [float(energy_of(p, STRAIGHT)) for p in places]
    found = calibrate_detector([spectrum(e, rng) for e in energies])
    assert [(r.incident_energy, r.reason) for r in found.rejected] == [(energies[2], "blended")]


def test_repeats_at_one_energy_are_no_fixed_line() -> None:
    """Six repeats of one energy among nine spectra."""
    rng = np.random.default_rng(6)
    energies = [484.0, *[488.0] * 6, 500.0, 516.0]
    found = calibrate_detector([spectrum(e, rng) for e in energies])
    assert len(found.lines) == 9
    assert distance(found, STRAIGHT) < 10.0


def test_a_straight_line_through_a_curved_detector_is_marked_or_refused() -> None:
    """A weak curvature gives the warning, a strong one the error."""
    weak = calibrate_detector(series(7, (500.0, 0.08, 2e-6)))
    assert "curvature" in kinds(weak)
    assert "curvature" not in kinds(calibrate_detector(series(7)))
    problem, step = refusal(lambda: calibrate_detector(series(7, CURVED)))
    assert "off the best curve" in problem
    assert "order 2" in step


def test_scatter_beyond_the_uncertainties_widens_the_covariance() -> None:
    """Incident energies that are off by 50 meV and do not say so."""
    rng = np.random.default_rng(8)
    clean = series(8)
    shaken = [
        s.model_copy(
            update={
                "conditions": (
                    Condition(
                        name="incident_energy",
                        value=s.conditions[0].value + float(rng.normal(0.0, 0.05)),
                        unit="eV",
                    ),
                )
            }
        )
        for s in clean
    ]
    one, two = calibrate_detector(clean), calibrate_detector(shaken)
    assert "excess_scatter" not in kinds(one)
    assert "excess_scatter" in kinds(two)
    assert two.scatter == pytest.approx(0.05, rel=0.6)
    assert distance(two, STRAIGHT) < 10.0
    ratio = two.curve.covariance[0][0] / one.curve.covariance[0][0]
    assert ratio == pytest.approx((two.chi2 / two.dof) / max(one.chi2 / one.dof, 1.0), rel=0.1)


def test_a_stated_energy_uncertainty_enters_the_covariance() -> None:
    """50 meV per energy dominate the 3 meV of a line centre."""
    rng = np.random.default_rng(9)
    spectra = [
        spectrum(float(e), rng, fixed=(), energy_sigma=0.05) for e in np.linspace(484.0, 516.0, 10)
    ]
    found = calibrate_detector(spectra)
    assert math.sqrt(found.curve.covariance[0][0]) == pytest.approx(0.05 / math.sqrt(10), rel=0.02)


@pytest.mark.parametrize("order", [1, 2])
def test_the_curve_is_the_least_squares_fit_with_errors_in_both(order: int) -> None:
    """Oracle: scipy moves every pixel freely within its sigma (total least squares)."""
    rng = np.random.default_rng(10)
    pixels = np.linspace(20.0, 480.0, 9)
    truth = (500.0, 0.08, 3e-5)[: order + 1]
    sigma_p, sigma_e = np.linspace(0.1, 0.4, 9), np.full(9, 0.01)
    seen = pixels + rng.normal(0.0, sigma_p)
    energies = energy_of(pixels, truth) + rng.normal(0.0, sigma_e)
    curve, chi2 = _fit_curve(seen, energies, sigma_p, sigma_e, order)

    def residuals(values: Vector) -> Vector:
        places = seen + values[order + 1 :] * sigma_p
        model = energy_of(places, (values * steps)[: order + 1])
        return np.concatenate([(energies - model) / sigma_e, values[order + 1 :]])

    steps = np.concatenate([np.array([1.0, 1e-2, 1e-5])[: order + 1], np.ones(9)])
    start = np.concatenate([np.array(truth) / steps[: order + 1], np.zeros(9)])
    best = least_squares(residuals, start, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    errors = np.sqrt(np.diag(np.array(curve.about(MIDDLE).covariance)))
    ours = np.array(curve.about(MIDDLE).coefficients)
    assert np.abs(ours - (best.x * steps)[: order + 1]) == pytest.approx(
        0.0, abs=0.05 * errors.max()
    )
    assert (np.abs(ours - (best.x * steps)[: order + 1]) < 0.05 * errors).all()
    assert chi2 == pytest.approx(2.0 * best.cost, rel=0.01)


@pytest.mark.parametrize(("order", "count"), [(1, 3), (2, 4)])
def test_the_least_number_of_energies(order: int, count: int) -> None:
    """``order + 2`` energies give an axis with a warning; one fewer, or a repeat, gives none."""
    rng = np.random.default_rng(11)
    options = CalibrationOptions(order=1 if order == 1 else 2)
    truth = STRAIGHT if order == 1 else CURVED
    ends = energy_of(np.array([40.0, 460.0]), truth)
    energies = np.linspace(ends[0], ends[1], count).tolist()
    spectra = [spectrum(e, rng, truth, fixed=()) for e in energies]
    found = calibrate_detector(spectra, options)
    assert found.dof == 1
    assert "few_energies" in kinds(found)
    assert f"needs {count}" in refusal(lambda: calibrate_detector(spectra[1:], options))[0]
    repeat = [*spectra[1:], spectrum(energies[1], rng, truth, fixed=())]
    assert f"needs {count}" in refusal(lambda: calibrate_detector(repeat, options))[0]
    enough = [spectrum(float(e), rng, truth, fixed=()) for e in np.linspace(*ends, count + 2)]
    assert "few_energies" not in kinds(calibrate_detector(enough, options))


def test_input_that_cannot_be_calibrated_is_refused() -> None:
    """Wrong axis, no energy, two units, one spectrum twice, no peaks at all."""
    spectra = series(12, count=4, fixed=())
    first = spectra[0]
    cases = {
        "not in 'eV'": first.model_copy(update={"axis_unit": "eV"}),
        "no condition": first.model_copy(update={"conditions": ()}),
        "different units": first.model_copy(
            update={"conditions": (Condition(name="incident_energy", value=0.4, unit="keV"),)}
        ),
    }
    for words, wrong in cases.items():
        assert words in refusal(lambda wrong=wrong: calibrate_detector([wrong, *spectra[1:]]))[0]
    assert "twice" in refusal(lambda: calibrate_detector([first, *spectra]))[0]
    empty = series(12, count=4, height=0.0, fixed=())
    assert "no line moves" in refusal(lambda: calibrate_detector(empty))[0]


def test_spectra_without_sigma_are_marked() -> None:
    """The axis is found; the warning says that its uncertainty is too small."""
    rng = np.random.default_rng(13)
    spectra = [spectrum(float(e), rng, sigma=False) for e in np.linspace(484.0, 516.0, 12)]
    found = calibrate_detector(spectra)
    assert "spectra_without_sigma" in kinds(found)
    assert found.curve.about(MIDDLE).coefficients == pytest.approx(STRAIGHT, rel=1e-3)


@pytest.fixture(scope="module")
def straight() -> DetectorCalibration:
    """Calibrate the straight detector once.

    Returns:
        DetectorCalibration: Its axis.
    """
    return calibrate_detector(series(20))


def test_points_outside_the_calibrated_range_are_masked(straight: DetectorCalibration) -> None:
    """Mask, refuse or keep; the boundary itself belongs to the range."""
    signal = spectrum(495.0, np.random.default_rng(21))
    made = calibrated_spectrum(signal, straight)
    inside = (straight.pixel_min <= PIXELS) & (straight.pixel_max >= PIXELS)
    assert made.signal.masked == tuple(np.flatnonzero(~inside).tolist())
    assert np.array_equal(made.signal.values, signal.values)
    assert "outside_range" in {w.kind for w in made.warnings}
    kept = calibrated_spectrum(signal, straight, "keep")
    assert kept.signal.masked == ()
    assert "outside_range" in {w.kind for w in kept.warnings}
    assert kept.signal.operation != made.signal.operation
    assert "outside" in refusal(lambda: calibrated_spectrum(signal, straight, "refuse"))[0]
    exact = straight.model_copy(update={"pixel_min": 0.0, "pixel_max": 499.0})
    assert calibrated_spectrum(signal, exact, "refuse").signal.masked == ()
    short = straight.model_copy(update={"pixel_min": 0.0, "pixel_max": 498.5})
    assert "1 points" in refusal(lambda: calibrated_spectrum(signal, short, "refuse"))[0]
    away = straight.model_copy(update={"pixel_min": 600.0, "pixel_max": 700.0})
    assert "fewer than two" in refusal(lambda: calibrated_spectrum(signal, away))[0]


def test_the_energy_axis_has_its_lineage_and_uncertainty(straight: DetectorCalibration) -> None:
    """Energies from the curve, smallest uncertainty amid the lines, parents named once."""
    signal = spectrum(495.0, np.random.default_rng(22))
    made = calibrated_spectrum(signal, straight)
    assert made.signal.axis_unit == "eV"
    assert np.array_equal(made.signal.axis, straight.curve.energy(PIXELS))
    assert made.signal.axis == pytest.approx(energy_of(PIXELS, STRAIGHT), abs=0.02)
    assert made.signal.parents[0] == content_hash(signal)
    assert set(made.signal.parents[1:]) == {line.source for line in straight.lines}
    assert made.signal.conditions == signal.conditions
    sigma = np.array(made.axis_sigma)
    assert abs(float(np.argmin(sigma)) - straight.curve.origin) < 40.0
    assert sigma.min() == pytest.approx(math.sqrt(straight.curve.covariance[0][0]), rel=0.05)
    assert "not in pixels" in refusal(lambda: calibrated_spectrum(made.signal, straight))[0]


def test_an_axis_that_falls_with_the_pixel_comes_out_rising() -> None:
    """Points and uncertainty turn round together; a line on a strong flank is marked."""
    found = calibrate_detector(series(23, FALLING))
    signal = spectrum(488.0, np.random.default_rng(24), FALLING)
    made = calibrated_spectrum(signal, found)
    assert (np.diff(made.signal.axis) > 0.0).all()
    assert np.array_equal(made.signal.values, signal.values[::-1])
    assert made.axis_sigma[0] == pytest.approx(float(found.curve.sigma(np.array([499.0]))[0]))
    assert find_elastic_line(made.signal).center == pytest.approx(488.0, abs=0.02)
    crowded = calibrated_spectrum(spectrum(495.0, np.random.default_rng(24), FALLING), found)
    beside = find_elastic_line(crowded.signal)
    assert beside.center == pytest.approx(495.0, abs=0.1)
    assert "poor_fit" in {warning.kind for warning in beside.warnings}


def test_the_loss_axis_loses_the_common_error(straight: DetectorCalibration) -> None:
    """At the elastic line only the error of its centre is left; away from it that of the slope."""
    shifted = calibrated_spectrum(spectrum(507.0, np.random.default_rng(25)), straight).signal
    made = loss_spectrum(shifted, find_elastic_line(shifted))
    sigma = np.array(loss_axis_sigma(straight, made))
    center_sigma = made.zero.center_sigma
    assert center_sigma is not None
    loss = made.signal.axis
    slope = straight.curve.coefficients[1]
    expected = np.hypot(center_sigma, math.sqrt(straight.curve.covariance[1][1]) * loss / slope)
    assert sigma == pytest.approx(expected, rel=1e-9)
    blank = made.model_copy(update={"zero": made.zero.model_copy(update={"center_sigma": None})})
    assert "no uncertainty" in refusal(lambda: loss_axis_sigma(straight, blank))[0]


def test_the_error_of_a_loss_matches_its_scatter_over_calibrations() -> None:
    """Forty calibrations: the scatter of a 20 eV distance has the size the covariance says.

    The standard error of a deviation from 40 draws is 11 %; it is asked for within four.
    """
    ends = np.array([400.0]), 150.0
    lengths, said = [], []
    for seed in range(40):
        curve = calibrate_detector(series(300 + seed, count=11, fixed=())).curve
        lengths.append(float(curve.energy(ends[0])[0] - curve.energy(np.array([ends[1]]))[0]))
        said.append(float(curve.sigma(*ends)[0]))
    assert float(np.mean(lengths)) == pytest.approx(20.0, abs=5.0 * float(np.mean(said)))
    ratio = float(np.std(lengths, ddof=1)) / float(np.sqrt(np.mean(np.square(said))))
    assert ratio == pytest.approx(1.0, abs=0.45)


CURVE = AxisPolynomial(
    origin=200.0,
    coefficients=(500.0, 0.08, 4e-5),
    covariance=((1e-4, 1e-8, 0.0), (1e-8, 1e-10, 0.0), (0.0, 0.0, 1e-15)),
)


@given(
    pixel=st.floats(min_value=-500.0, max_value=2000.0),
    origin=st.floats(min_value=-1000.0, max_value=3000.0),
)
def test_energy_and_pixel_are_inverse_and_the_origin_does_not_matter(
    pixel: float, origin: float
) -> None:
    """On the branch of the origin (the curve turns at pixel -800)."""
    place = np.array([pixel])
    assert CURVE.pixel(CURVE.energy(place)) == pytest.approx(place, abs=1e-8)
    moved = CURVE.about(origin)
    assert moved.energy(place) == pytest.approx(CURVE.energy(place), abs=1e-9)
    assert moved.sigma(place) == pytest.approx(CURVE.sigma(place), rel=1e-3, abs=1e-6)
    assert moved.slope(place) == pytest.approx(CURVE.slope(place), abs=1e-12)


def test_the_inverse_stops_at_the_turn() -> None:
    """The lowest energy of the curve is 460 eV, at pixel -800."""
    assert CURVE.pixel(np.array([460.0])) == pytest.approx([-800.0], abs=1e-4)
    assert "does not reach" in refusal(lambda: CURVE.pixel(np.array([459.9])))[0]
    assert CURVE.rises_or_falls(-799.0, 500.0)
    assert not CURVE.rises_or_falls(-800.0, 500.0)
    flat = AxisPolynomial(
        origin=-800.0, coefficients=(460.0, 0.0, 4e-5), covariance=CURVE.covariance
    )
    with pytest.raises(AxisError):
        flat.pixel(np.array([470.0]))


@pytest.mark.parametrize(
    ("coefficients", "covariance"),
    [
        ((1.0, 2.0), ((1.0,),)),
        ((1.0, 2.0), ((1.0, 0.5), (0.4, 1.0))),
        ((1.0, 2.0), ((1.0, 2.0), (2.0, 1.0))),
        ((1.0, 2.0), ((-1.0, 0.0), (0.0, 1.0))),
        ((1.0, 0.0), ((1.0, 0.0), (0.0, 1.0))),
    ],
    ids=["shape", "asymmetric", "indefinite", "negative", "flat"],
)
def test_a_hand_written_curve_is_checked(
    coefficients: tuple[float, ...], covariance: tuple[tuple[float, ...], ...]
) -> None:
    """A covariance must be one, and the energy must depend on the pixel."""
    with pytest.raises(ValidationError):
        AxisPolynomial(origin=0.0, coefficients=coefficients, covariance=covariance)


def test_a_calibration_reads_back_equal_and_checks_its_range(straight: DetectorCalibration) -> None:
    """JSON round trip; a range that is empty or holds the turn is refused."""
    body = straight.model_dump_json()
    assert DetectorCalibration.model_validate_json(body) == straight
    fields = straight.model_dump()
    with pytest.raises(ValidationError, match="below pixel_max"):
        DetectorCalibration.model_validate({**fields, "pixel_min": straight.pixel_max})
    turned = {**fields, "curve": CURVE.model_dump(), "pixel_min": -900.0}
    with pytest.raises(ValidationError, match="turns within"):
        DetectorCalibration.model_validate(turned)


def test_a_spectrum_beyond_the_turn_is_refused(straight: DetectorCalibration) -> None:
    """The curve turns at pixel 300 of 500, outside the calibrated range."""
    curve = AxisPolynomial(
        origin=300.0, coefficients=(500.0, 0.0, 1e-4), covariance=CURVE.covariance
    )
    bent = straight.model_copy(update={"curve": curve, "pixel_min": 310.0, "pixel_max": 400.0})
    signal = spectrum(495.0, np.random.default_rng(26))
    assert "turns within the spectrum" in refusal(lambda: calibrated_spectrum(signal, bent))[0]


def test_the_order_of_the_spectra_does_not_matter() -> None:
    """The same spectra in another order give the same calibration."""
    spectra = series(27, count=8)
    assert calibrate_detector(spectra) == calibrate_detector(spectra[::-1])


def test_lines_are_listed_by_energy_with_their_residuals(straight: DetectorCalibration) -> None:
    """Chi-squared and scatter follow from the listed lines."""
    energies = [line.incident_energy for line in straight.lines]
    assert all(b > a for a, b in itertools.pairwise(energies))
    residuals = np.array([line.residual for line in straight.lines])
    pixels = np.array([line.pixel for line in straight.lines])
    spread = straight.curve.slope(pixels) * np.array([s.pixel_sigma for s in straight.lines])
    assert float(np.sum((residuals / spread) ** 2)) == pytest.approx(straight.chi2, rel=1e-6)
    assert float(residuals @ residuals) / straight.dof == pytest.approx(straight.scatter**2)


def test_a_point_masked_before_stays_masked_on_the_energy_axis(
    straight: DetectorCalibration,
) -> None:
    signal = spectrum(495.0, np.random.default_rng(21))
    outside = calibrated_spectrum(signal, straight).signal.masked
    before = int(np.flatnonzero(straight.pixel_min <= PIXELS)[5])
    assert outside
    assert before not in outside
    masked = PreparedSignal(
        parents=(content_hash(signal),),
        axis=signal.axis,
        values=signal.values,
        sigma=signal.sigma,
        axis_unit=signal.axis_unit,
        value_unit=signal.value_unit,
        operation=OPERATION,
        masked=(before,),
        n_contrib=(1,) * signal.axis.size,
        conditions=signal.conditions,
    )
    made = calibrated_spectrum(masked, straight).signal
    assert set(made.masked) == {before, *outside}
