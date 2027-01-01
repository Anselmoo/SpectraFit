"""Seeding on a grid of simulated spectra: close pairs, single peaks, noise.

The grid has two Gaussians of FWHM 1 at ``-D/2`` and ``+D/2`` on 201 points of step 0.05 (20 points
per FWHM), ``D`` = 0.4 to 1.2 FWHM, height ratio 1 and 0.3, white noise of SD ``1/SNR`` at SNR 20,
50 and 200, 200 seeds per cell. A cell counts a spectrum as *detected* when both true centres are
matched one to one by reported centres within ``min(D/2, 0.25)`` FWHM, as *surplus* when more than
two centres are reported and as *off* when exactly two are reported but not both within the
tolerance.

Correlated noise: a single Gaussian of SNR 50 resampled by a linear regrid, or with its noise
averaged over 3 or 5 points, is read as noise of a lower level by the third differences (0.28 and
0.45 of its SD); with the threshold on that level, 160 of 200 regridded spectra report a second
centre. So such noise is read by the first differences.

The equal doublet at D = 1.1, SNR 50 is a documented limit: the threshold of 7.5 times the noise of
the raw values, applied to the 5-point average, rules out 95 % for the default search at the true
noise. `reachable` derives this for every cell. Other detectors have other limits.
"""

import functools
import itertools
import math

import numpy as np
import numpy.typing as npt
import pytest
from scipy.stats import median_abs_deviation
from tests.prep_signals import raw

from spectrafit.fitting.seed import (
    PeakFinding,
    ProminenceDetector,
    SeedError,
    estimate_noise,
    find_peaks,
)
from spectrafit.prep.regrid import Regrid, regrid_signal
from spectrafit.project import content_hash

type Vector = npt.NDArray[np.float64]

FWHM = 1.0
SIG = FWHM / (2.0 * math.sqrt(2.0 * math.log(2.0)))
X = np.arange(-5.0, 5.0 + 1e-9, 0.05)
SEPS = tuple(round(0.4 + 0.1 * k, 1) for k in range(9))
RATIOS = (1.0, 0.3)
SNRS = (20, 50, 200)
NSEED = 200
SHAPES = ("gauss", "lor")


def gauss(x: Vector, a: float, c: float, s: float) -> Vector:
    """Evaluate a Gaussian.

    Args:
        x (Vector): The axis.
        a (float): Height.
        c (float): Centre.
        s (float): Standard deviation.

    Returns:
        Vector: The values.
    """
    return a * np.exp(-0.5 * ((x - c) / s) ** 2)


def reported(y: Vector) -> list[float]:
    """Give the centres the default call of the peak search reports.

    Args:
        y (Vector): The values on `X`.

    Returns:
        list[float]: The reported centres; empty if the call refuses the data.
    """
    try:
        return [peak.center for peak in find_peaks(X, y).peaks]
    except SeedError:
        return []


def score(found: list[float], truths: list[float], tol: float) -> tuple[bool, bool, bool]:
    """Score one spectrum: detected, surplus, off.

    Args:
        found (list[float]): The reported centres.
        truths (list[float]): The true centres.
        tol (float): The match tolerance.

    Returns:
        tuple[bool, bool, bool]: Both centres matched one to one; more centres than truths;
            as many centres as truths but not all matched.
    """
    found = [c for c in found if math.isfinite(c)]
    k = min(len(found), len(truths))
    best = 0
    for pf in itertools.permutations(found, k):
        for pt in itertools.permutations(truths, k):
            best = max(best, sum(abs(f - t) <= tol for f, t in zip(pf, pt, strict=True)))
    detected = best == len(truths)
    extra = len(found) > len(truths)
    off = len(found) == len(truths) and not detected
    return detected, extra, off


@functools.cache
def cell(sep: float, ratio: float, snr: int) -> tuple[int, int, int]:
    """Count one cell of the grid: detected, surplus and off spectra of `NSEED`.

    Args:
        sep (float): Separation in FWHM.
        ratio (float): Height of the second peak.
        snr (int): Signal-to-noise ratio of the first peak.

    Returns:
        tuple[int, int, int]: The three counts.
    """
    truths = [-sep / 2.0, sep / 2.0]
    tol = min(sep / 2.0, 0.25)
    clean = gauss(X, 1.0, truths[0], SIG) + gauss(X, ratio, truths[1], SIG)
    counts = [0, 0, 0]
    for s in range(NSEED):
        rng = np.random.default_rng([int(sep * 10), int(ratio * 10), snr, s])
        y = clean + rng.normal(0.0, 1.0 / snr, X.size)
        for k, hit in enumerate(score(reported(y), truths, tol)):
            counts[k] += hit
    return counts[0], counts[1], counts[2]


def single(shape: str) -> Vector:
    """Give the noise-free single peak: height 1, FWHM 1, at 0.

    Args:
        shape (str): ``"gauss"`` or ``"lor"``.

    Returns:
        Vector: The values on `X`.
    """
    hw = FWHM / 2.0
    return gauss(X, 1.0, 0.0, SIG) if shape == "gauss" else 1.0 / (1.0 + (X / hw) ** 2)


def null_draws(snr: int, shape: str) -> list[Vector]:
    """Draw the 200 noisy single-peak spectra of one cell.

    Args:
        snr (int): Signal-to-noise ratio.
        shape (str): ``"gauss"`` (seed 999) or ``"lor"`` (seed 998).

    Returns:
        list[Vector]: The spectra.
    """
    clean = single(shape)
    first = 999 if shape == "gauss" else 998
    return [
        clean + np.random.default_rng([first, snr, s]).normal(0.0, 1.0 / snr, X.size)
        for s in range(NSEED)
    ]


@pytest.mark.parametrize(("ratio", "snr", "sep"), list(itertools.product(RATIOS, SNRS, SEPS)))
def test_no_cell_of_the_probe_grid_reports_a_pair_off_or_a_surplus_centre(
    ratio: float, snr: int, sep: float
) -> None:
    """Every two reported centres are the two true ones, and never more than two are reported."""
    _, surplus, off = cell(sep, ratio, snr)
    assert (surplus, off) == (0, 0)


def reachable(sep: float, ratio: float, snr: int, noise: Vector) -> float:
    """Bound the share of spectra in which the default search can report two peaks.

    Two maxima are kept only if some point between them lies 7.5 sigma below the highest smoothed
    value on each side. The true sigma is used and `find_peaks` is not called.

    Args:
        sep (float): Separation in FWHM.
        ratio (float): Height of the second peak.
        snr (int): Signal-to-noise ratio of the first peak.
        noise (Vector): White noise of SD 1, one spectrum per row, averaged over 5 points.

    Returns:
        float: The share of rows with such a point.
    """
    search = PeakFinding()
    assert search.detector == ProminenceDetector(smooth_points=5)
    clean = gauss(X, 1.0, -sep / 2.0, SIG) + gauss(X, ratio, sep / 2.0, SIG)
    smooth = np.convolve(clean, np.full(5, 0.2), mode="valid") + noise / snr
    left = np.maximum.accumulate(smooth, axis=1)
    right = np.maximum.accumulate(smooth[:, ::-1], axis=1)[:, ::-1]
    depth = (np.minimum(left, right) - smooth).max(axis=1)
    return float(np.mean(depth >= search.prominence_sigma / snr))


def test_the_default_search_can_reach_95_percent_in_four_cells_of_the_grid() -> None:
    """Its threshold and average rule out the other 50 at the true noise."""
    white = np.random.default_rng(536).standard_normal((4000, X.size))
    noise = np.mean([white[:, k : X.size - 4 + k] for k in range(5)], axis=0)
    share = {
        (ratio, sep, snr): reachable(sep, ratio, snr, noise)
        for ratio, sep, snr in itertools.product(RATIOS, SEPS, SNRS)
    }
    allowed = {key for key, value in share.items() if value >= 0.95}
    assert allowed == {(1.0, 1.0, 200), (1.0, 1.1, 200), (1.0, 1.2, 50), (1.0, 1.2, 200)}
    assert 0.65 <= share[1.0, 1.1, 50] <= 0.75
    assert max(value for key, value in share.items() if key not in allowed) < 0.75


@pytest.mark.parametrize(("sep", "snr"), [(1.1, 200), (1.2, 50), (1.2, 200)])
def test_an_equal_doublet_gives_both_centres_in_95_percent_of_seeds(sep: float, snr: int) -> None:
    """Both centres within ``min(D/2, 0.25)`` in at least 190 of 200 seeds."""
    detected, _, _ = cell(sep, 1.0, snr)
    assert detected >= 190


@pytest.mark.parametrize(("snr", "shape"), list(itertools.product(SNRS, SHAPES)))
def test_the_noise_estimate_stays_within_five_percent_of_the_true_sigma(
    snr: int, shape: str
) -> None:
    """The median estimate over 200 single-peak spectra is within 5 % of ``1/SNR``."""
    ratio = float(np.median([estimate_noise(y).sigma * snr for y in null_draws(snr, shape)]))
    assert 0.95 <= ratio <= 1.05


@pytest.mark.parametrize(("snr", "shape"), list(itertools.product(SNRS, SHAPES)))
def test_a_single_peak_gives_a_second_centre_in_at_most_one_percent_of_seeds(
    snr: int, shape: str
) -> None:
    """At most 2 of 200 single Gaussians or Lorentzians report more than one centre.

    `find_peaks` is called directly, so a refusal fails the test instead of counting as one peak,
    and every draw must report its peak.
    """
    counts = [len(find_peaks(X, y).peaks) for y in null_draws(snr, shape)]
    assert min(counts) >= 1
    assert sum(count > 1 for count in counts) <= 2


REGRID_SD = 0.02
"""Noise SD of the regridded single peak: SNR 50 on a height of 1."""


def regridded(source_step: float, target_step: float, s: int) -> tuple[Vector, Vector]:
    """Regrid one noisy single Gaussian linearly, as the prep step Regrid does.

    Args:
        source_step (float): Step of the uniform source axis from -5 to 5.
        target_step (float): Step of the uniform target axis from -4.5 to 4.5.
        s (int): Seed index; the generator is ``default_rng([31337, s])``.

    Returns:
        tuple[Vector, Vector]: The target axis and the interpolated values.
    """
    rng = np.random.default_rng([31337, s])
    x = np.arange(-5.0, 5.0 + 1e-9, source_step)
    y = gauss(x, 1.0, 0.0, SIG) + rng.normal(0.0, REGRID_SD, x.size)
    signal = raw(x, y)
    step = Regrid.model_validate(
        {
            "source": content_hash(signal),
            "method": "linear",
            "target": {"kind": "uniform", "start": -4.5, "stop": 4.5, "step": target_step},
        }
    )
    out, _ = regrid_signal(step, signal)
    return np.asarray(out.axis, dtype=np.float64), np.asarray(out.values, dtype=np.float64)


def averaged(s: int, points: int) -> Vector:
    """Give the single Gaussian with white noise of SD `REGRID_SD` averaged over points.

    The moving sum is divided by the square root of ``points``, so each point keeps the SD.

    Args:
        s (int): Seed index; the generator is ``default_rng([5, s])``.
        points (int): Width of the moving sum.

    Returns:
        Vector: The values on `X`.
    """
    white = np.random.default_rng([5, s]).normal(0.0, REGRID_SD, X.size + points - 1)
    return single("gauss") + np.convolve(white, np.ones(points), mode="valid") / math.sqrt(points)


@pytest.mark.parametrize(("source_step", "target_step"), [(0.05, 0.025), (0.1, 0.05)])
def test_a_single_peak_after_a_linear_regrid_gives_a_second_centre_in_at_most_one_percent(
    source_step: float, target_step: float
) -> None:
    """At most 2 of 200 regridded single Gaussians report more than one centre.

    With the third differences alone 160 (step 0.05 to 0.025) and 60 (0.1 to 0.05) of 200 would; the
    first differences give 0 in both.
    """
    counts = [len(find_peaks(*regridded(source_step, target_step, s)).peaks) for s in range(NSEED)]
    assert min(counts) >= 1
    assert sum(count > 1 for count in counts) <= 2


@pytest.mark.parametrize("points", [3, 5])
def test_a_single_peak_on_averaged_noise_gives_a_second_centre_rarely(points: int) -> None:
    """At most 2 of 200 single Gaussians on averaged noise report more than one centre.

    With the third differences alone 8 of 200 would at 3 points (first differences: 0); a whiteness
    check at lag 2 and 3 only would leave 8 at 5 points. Not asserted: at 7 points the first
    differences alone give 10 of 200, and the default call 11.
    """
    counts = [len(find_peaks(X, averaged(s, points)).peaks) for s in range(NSEED)]
    assert min(counts) >= 1
    assert sum(count > 1 for count in counts) <= 2


@pytest.mark.parametrize("s", range(5))
def test_piecewise_linear_noise_is_read_by_the_first_differences(s: int) -> None:
    """A regrid to a quarter of the step is piecewise linear: third differences are rounding.

    They read 2.4e-14 of the true SD (42 peaks, draw 0), so the first differences are taken.
    """
    _, values = regridded(0.05, 0.0125, s)
    estimate = estimate_noise(values)
    oracle = median_abs_deviation(np.diff(values), scale="normal") / math.sqrt(2.0)
    assert estimate.method == "mad_first_difference"
    assert estimate.sigma == pytest.approx(oracle, rel=1e-5)
