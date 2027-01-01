"""Start values from the data alone: edge steps, noise, peaks and spec patches.

Everything here gives start values, not results. `step_start` starts an edge step,
`estimate_noise` reads the noise of the raw values, `find_peaks` lists the peaks of a spectrum,
`propose` turns them into typed spec patches and `apply_patches` applies them to a model. The
batch driver seeds each item with `propose` under the ``propose`` policy.

Edge step
---------

These are start values, not results: `step_start` gives a `ParameterSpec` per parameter of an
`ArctanStep`, to be refined by a fit. Nothing here is a measurement of the step.

The position is the point of steepest slope of a moving-average copy of the data, refined by a
parabola through three points of the absolute derivative. The height is the mean of the last
points minus the mean of the first points, so a descending edge gives a negative amplitude. The
width is the half width at half maximum of the absolute derivative around the position: for an
arctangent step that derivative is a Lorentzian whose half width at half maximum is ``sigma``.
The moving average broadens that profile by about half its own width; the broadening is removed
in quadrature (an approximation: a box convolved with a Lorentzian does not combine in
quadrature) and the result is never below one grid step.

Refused: a non-finite, too short or unsorted input; a net step at or below 0.1 % of the range of
the values; the steepest slope at either end; a slope that never falls to half its maximum inside
the data or whose half width exceeds a quarter of the axis (a ramp).

Not detected: noisy flat data are refused only sometimes (7 of 100 at one measured setting), and
pure noise returns plausible-looking start values. A returned value is no evidence of an edge.

Scope: one edge on a smooth background. A pre-edge peak at least as high as the step, or a peak
right after the edge at least twice as high, pulls the position onto the peak (97 to 100 of 100
measured fits).

Peaks
-----

`find_peaks` lists the peaks of a spectrum as start values, `propose` turns them into
typed spec patches (`SetStart` on a template, `AddPeak` without one) and `apply_patches` applies
them. The default detector takes the topographic prominence of a moving-average copy of the
data and keeps the peaks at or above 7.5 times the noise of the raw values (`estimate_noise`, the
MAD of their third differences, which a peak's flanks do not inflate, or of their first
differences where the noise is not white).
The two filter detectors (Mexican hat, second derivative) keep the local maxima of a filtered
copy that reach the same multiple of the noise times the noise gain of the filter; they use the
values and not the prominence, because the side lobes of a matched filter make a noise ripple
between two peaks look prominent. Every peak is then described on the smoothed copy. Height,
centre and width are start values, never results: the width, read off a parabola through the
log of the peak top, is labelled approximate. That parabola takes the points above half height
but stops at the dip to a neighbouring peak that reached the threshold, so each top of a
resolved pair gets its own centre; a top whose neighbour stays below the threshold is fitted
across both and describes the blend. The width is capped at the span of the points it was
fitted to, then floored at the median grid step. The amplitude of a start
is the height above the mean of the two bases, which is what spectrafit-core's Gaussian and
Lorentzian evaluate to at their centre.

Not detected: a peak below the threshold, a shoulder without a minimum on either side, and any
negative peak. Overlapping peaks whose smoothed sum has one maximum come out as one peak, and so
does a pair whose dip is below the threshold: two equal Gaussians 1.1 FWHM apart at SNR 50 come
out as two in 121 of 200 draws.

No technique vocabulary beyond "edge step" and "peak" is used.
"""

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Annotated, ClassVar, Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from spectrafit.errors import SpectraFitError
from spectrafit.fitting.types import FitData
from spectrafit.model.components import (
    AsymmetricBand,
    BreitWignerFano,
    ComponentModel,
    DoniachSunjicPeak,
    ExpGaussianPeak,
    FanoResonance,
    FitModel,
    GaussianPeak,
    HarmonicOscillatorBand,
    LogNormalPeak,
    LorentzianPeak,
    MoffatPeak,
    ParameterSpec,
    Pearson7Peak,
    PseudoVoigtPeak,
    SkewedGaussianPeak,
    SplitGaussianPeak,
    SplitPearson7Peak,
    StudentsTPeak,
    TrueVoigtPeak,
    component_parameters,
    qualified,
)
from spectrafit.prep.mask import MAD_SCALE, noise_floor
from spectrafit.signal.zero import is_zero_spread

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

METHOD_ID: Final = "edge-step-start-max-derivative"

_SIGMA_FLOOR_FRACTION: Final = 0.01
"""Lower bound of the width, as a fraction of the grid step."""

_NO_STEP_FRACTION: Final = 1e-3
"""Smallest net step, as a fraction of the range of the values, that counts as an edge."""

_WIDEST_EDGE_FRACTION: Final = 0.25
"""Widest half width at half maximum of an edge, as a fraction of the range of the axis."""

_MIN_EXTRA_POINTS: Final = 3
"""Points needed beyond two smoothing windows: the three of the parabola."""

_MIN_NOISE_POINTS: Final = 3
"""Finite points the noise estimate needs: two differences."""

_NOISE_ORDER: Final = 3
"""Order of the differences the noise estimate takes from `_MIN_HIGH_ORDER_POINTS` points on."""

_MIN_HIGH_ORDER_POINTS: Final = _NOISE_ORDER + 2
"""Finite points the third differences need: two of them, as the first differences need three."""

_WHITENESS_LAGS: Final = (2, 3, 4)
"""Lags of the third differences compared with lag 1 to tell white from correlated noise.

Lags 2 and 3 alone missed noise averaged over 5 to 9 points: a second peak on a single Gaussian
in 8 to 43 of 200 draws where the first differences gave none."""

_WHITENESS_LIMIT: Final = 1.6
"""Largest ratio of a lag-2, 3 or 4 reading to the lag-1 reading that still counts as white.

Measured on 201 points, 20 points per FWHM. White noise under one Gaussian or
Lorentzian at SNR 20, 50 and 200 read above it in 12 of 1,200 draws (10 of them a Gaussian at SNR
200, largest 1.79), under an equal doublet at 1.1 and 1.2 FWHM, SNR 50 and 200 in 150 of 800.
Noise averaged over 2 to 9 points under a Gaussian, 200 draws per width, read at or below it in 14
of 1,600 draws at SNR 20 (12 of them at 8 and 9 points), 2 at SNR 50 and none at SNR 200; after a
linear regrid to 0.9 to 0.4 of the step in 9 of 1,200. Such a draw keeps the third differences,
which read its noise too low. A white draw read above it only gets the first differences."""

_MIN_WHITENESS_POINTS: Final = max(_WHITENESS_LAGS) * _MIN_HIGH_ORDER_POINTS
"""Finite points the whiteness check needs: two third differences in each phase of lag 4."""

_DEFAULT_SMOOTH_POINTS: Final = 5
"""Width of the moving average of the detectors, in points."""

_DEFAULT_PROMINENCE_SIGMA: Final = 7.5
"""Default prominence threshold, in noise units."""

_DEFAULT_HAT_WIDTH: Final = 3.0
"""Default width of the Mexican hat, in points."""

_HAT_HALF_WIDTHS: Final = 5.0
"""Half length of the Mexican-hat kernel, in widths: the closed form is below 1e-4 beyond it."""

_FIRST_REACH: Final = 32
"""Points the first window of the walk from a maximum covers; it doubles."""

_DESCRIBE_POINTS: Final = 5
"""Width of the moving average that describes the peaks a filter detector found."""

_SECOND_DIFFERENCE: Final = (-1.0, 2.0, -1.0)
"""Minus the second difference: positive at a maximum."""

_HALF_MAXIMUM: Final = 0.5
"""Fraction of the height that bounds the top of a peak used for the width."""

_MIN_TOP_POINTS: Final = 3
"""Points of the peak top the width needs: the three of the parabola."""

_HWHM_PER_SIGMA: Final = math.sqrt(2.0 * math.log(2.0))
"""Half width at half maximum of a Gaussian, in sigma; the Lorentzian start uses the same FWHM."""

_VOIGT_FWHM_LORENTZ: Final = 0.5346
"""Lorentzian coefficient of the Olivero-Longbothum Voigt FWHM approximation."""

_VOIGT_FWHM_QUADRATURE: Final = 0.2166
"""Quadrature coefficient of the Olivero-Longbothum Voigt FWHM approximation."""

_PSEUDO_VOIGT_START_FRACTION: Final = 0.5
"""Start Lorentzian fraction of a seeded pseudo-Voigt: halfway between the limits."""

_PEARSON7_START_M: Final = 2.0
"""Start exponent of a seeded Pearson VII (and Moffat ``beta``): between Lorentzian and Gaussian.

Pearson VII of ``m``, Moffat of ``beta = m`` and Student's t of ``nu = 2 m - 1`` are one shape,
so the three t-like kinds start from the same curve.
"""

_STUDENTS_T_START_NU: Final = 2.0 * _PEARSON7_START_M - 1.0
"""Start degrees of freedom of a seeded Student's t: the shape of `_PEARSON7_START_M`."""

_LORENTZIAN_EXPONENT: Final = 1.0
"""Lower bound of a seeded tail exponent (``m``, ``beta``, ``nu``): the Lorentzian limit."""

_SKEW_START: Final = 0.5
"""Start skew of a seeded skewed Gaussian; at 0 the skew column equals the centre column."""

_FANO_START_Q: Final = 5.0
"""Start asymmetry of a seeded Fano or Breit-Wigner-Fano line: nearly a Lorentzian."""


class SeedError(SpectraFitError, ValueError):
    """Start values cannot be derived from the data.

    The message names the problem and a next step.
    """


class StepStart(BaseModel):
    """Start values for an `ArctanStep`.

    Attributes:
        amplitude (ParameterSpec): Height of the step, unbounded; negative for a descending edge.
        center (ParameterSpec): Position, bounded to the range of the data.
        sigma (ParameterSpec): Width, bounded below by a small fraction of the grid step.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec


def step_start(
    x: Sequence[float] | Vector,
    y: Sequence[float] | Vector,
    *,
    smooth_points: int = 5,
    end_fraction: float = 0.1,
) -> StepStart:
    """Derive start values for an edge step from the data.

    Args:
        x (Sequence[float] | Vector): Axis, finite and strictly ascending.
        y (Sequence[float] | Vector): Values, finite, one per point of ``x``.
        smooth_points (int): Width of the moving average in points, odd and at least 1.
        end_fraction (float): Share of the points at each end that gives the level before and
            after the edge, in (0, 0.5].

    Returns:
        StepStart: Amplitude, position and width, with the position bounded to the data.

    Raises:
        SeedError: If a setting is out of range, there are too few points, ``x`` is not finite
            and ascending, ``y`` is not finite, the net step is at or below 0.1 % of the range
            of the values, the steepest slope is at an end of the data, or the slope never falls
            to half its maximum inside the data or has a half width above a quarter of the axis
            (a ramp). Noisy flat data are refused only sometimes; a returned value is no
            evidence of an edge.

    Examples:
        >>> import numpy as np
        >>> x = np.linspace(-5.0, 5.0, 201)
        >>> y = 2.0 * (0.5 + np.arctan((x - 1.0) / 0.5) / np.pi)
        >>> start = step_start(x, y)
        >>> abs(start.center.value - 1.0) < 0.05
        True
        >>> round(start.amplitude.value, 1)
        1.9
    """
    if smooth_points < 1 or smooth_points % 2 == 0:
        problem = f"smooth_points must be odd and at least 1, got {smooth_points}"
        raise SeedError(problem, "pass an odd number of points, for example 5")
    if not 0.0 < end_fraction <= 0.5:  # noqa: PLR2004  # the two ends must not overlap
        problem = f"end_fraction must be in (0, 0.5], got {end_fraction}"
        raise SeedError(problem, "pass a share such as 0.1")
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    _check_data(xs, ys, smooth_points)
    grid_step = float(np.median(np.diff(xs)))
    smoothed = _moving_average(ys, smooth_points)
    slope = np.abs(np.gradient(smoothed, xs))
    peak = int(np.argmax(slope))
    if peak in {0, xs.size - 1}:  # flat data have an all-zero slope, whose first maximum is index 0
        problem = "the data show no edge: the slope is zero or steepest at an end of the data"
        raise SeedError(problem, "check that the edge lies inside the data and is not flat")
    count = max(1, math.ceil(end_fraction * xs.size))
    amplitude = float(np.mean(ys[-count:]) - np.mean(ys[:count]))
    if abs(amplitude) <= _NO_STEP_FRACTION * float(np.ptp(ys)):
        problem = "the data show no edge: the mean level at both ends is the same"
        raise SeedError(problem, "pass data that step from one level to another")
    width = _half_width(xs, slope, peak)
    if width > _WIDEST_EDGE_FRACTION * float(xs[-1] - xs[0]):
        problem = "the data show no edge: the slope is spread over the data, like a ramp"
        raise SeedError(problem, "pass a range that holds one steep step")
    center = _vertex(xs, slope, peak)
    broadening = 0.5 * smooth_points * grid_step
    sigma = max(math.sqrt(max(width**2 - broadening**2, 0.0)), grid_step)
    return StepStart(
        amplitude=ParameterSpec(value=amplitude),
        center=ParameterSpec(value=center, min=float(xs[0]), max=float(xs[-1])),
        sigma=ParameterSpec(value=sigma, min=_SIGMA_FLOOR_FRACTION * grid_step),
    )


def _check_data(xs: Vector, ys: Vector, smooth_points: int) -> None:
    """Refuse data from which no start values can be derived.

    Args:
        xs (Vector): The axis.
        ys (Vector): The values.
        smooth_points (int): The moving-average width.

    Raises:
        SeedError: If the arrays differ in length, are too short, or hold a non-finite value
            or a non-ascending axis.
    """
    needed = 2 * smooth_points + _MIN_EXTRA_POINTS
    if xs.ndim != 1 or ys.shape != xs.shape:
        problem = "x and y must be one-dimensional and of the same length"
        raise SeedError(problem, "pass one value of y for each point of x")
    if xs.size < needed:
        problem = f"{xs.size} points are too few for smooth_points={smooth_points}; need {needed}"
        raise SeedError(problem, "pass more points or a smaller smooth_points")
    if not np.isfinite(xs).all() or not (np.diff(xs) > 0.0).all():
        problem = "x is not finite and strictly ascending"
        next_step = (
            "check that the axis is the right column (axis_index of the read options, counted "
            "from 0); if it is, sort x and drop repeated or missing points"
        )
        raise SeedError(problem, next_step)
    if not np.isfinite(ys).all():
        problem = "y holds a value that is not finite"
        raise SeedError(problem, "remove or mask the missing points")


def _moving_average(ys: Vector, window: int) -> Vector:
    """Smooth with a centred moving average; the ends repeat their edge value.

    Args:
        ys (Vector): The values.
        window (int): The odd width in points.

    Returns:
        Vector: The smoothed copy, as long as ``ys``.
    """
    half = window // 2
    padded = np.pad(ys, half, mode="edge")
    return np.convolve(padded, np.full(window, 1.0 / window), mode="valid")


def _vertex(xs: Vector, slope: Vector, peak: int) -> float:
    """Refine the position of the slope maximum with a parabola through three points.

    Args:
        xs (Vector): The axis.
        slope (Vector): The absolute derivative.
        peak (int): Index of the maximum, not at an end.

    Returns:
        float: The vertex of the parabola, or ``xs[peak]`` where the parabola has no maximum
            inside the three points.
    """
    below = float(xs[peak - 1] - xs[peak])
    above = float(xs[peak + 1] - xs[peak])
    slope_below = float(slope[peak - 1] - slope[peak]) / below
    slope_above = float(slope[peak + 1] - slope[peak]) / above
    curvature = (slope_above - slope_below) / (above - below)
    if not curvature < 0.0:
        return float(xs[peak])
    offset = -(slope_below - curvature * below) / (2.0 * curvature)
    if not below <= offset <= above:
        return float(xs[peak])
    return float(xs[peak]) + offset


def _half_width(xs: Vector, slope: Vector, peak: int) -> float:
    """Measure the half width at half maximum of the slope around its maximum.

    Args:
        xs (Vector): The axis.
        slope (Vector): The absolute derivative.
        peak (int): Index of the maximum.

    Returns:
        float: Half the distance between the half-maximum crossings, found by linear
            interpolation; the distance to the one crossing found if the other lies outside
            the data; ``math.inf`` if neither is found (the slope never falls to half its
            maximum inside the data: spread over all of it, a ramp).
    """
    half = 0.5 * slope[peak]
    left = _crossing(xs, slope, peak, -1, half)
    right = _crossing(xs, slope, peak, 1, half)
    if left is not None and right is not None:
        return 0.5 * (right - left)
    if left is not None:
        return float(xs[peak]) - left
    if right is not None:
        return right - float(xs[peak])
    return math.inf


def _crossing(xs: Vector, slope: Vector, peak: int, step: int, level: float) -> float | None:
    """Find where the slope falls to a level, walking away from the maximum.

    Args:
        xs (Vector): The axis.
        slope (Vector): The absolute derivative.
        peak (int): Index of the maximum.
        step (int): -1 to walk left, +1 to walk right.
        level (float): The level to cross.

    Returns:
        float | None: The interpolated position of the first crossing, or None if the slope
            stays at or above the level up to the end of the data.
    """
    i = peak
    while 0 <= i + step < xs.size:
        j = i + step
        if slope[j] < level:
            fraction = (slope[i] - level) / (slope[i] - slope[j])
            return float(xs[i] + fraction * (xs[j] - xs[i]))
        i = j
    return None


def _require_odd(points: int) -> int:
    """Require an odd number of points.

    Args:
        points (int): The width of a moving average.

    Returns:
        int: The same width.

    Raises:
        ValueError: If the width is even.
    """
    if points % 2 == 0:
        message = f"the width must be odd, got {points}"
        raise ValueError(message)
    return points


type PeakKind = Literal[
    "gaussian",
    "lorentzian",
    "pseudo_voigt",
    "true_voigt",
    "pearson7",
    "split_pearson7",
    "moffat",
    "students_t",
    "log_normal",
    "split_gaussian",
    "skewed_gaussian",
    "exp_gaussian",
    "fano",
    "breit_wigner",
    "doniach_sunjic",
    "harmonic_ir",
    "asym_ir",
]
"""The kinds of peak kernel that can be seeded from a Gaussian seed."""

type SeededPeak = (
    GaussianPeak
    | LorentzianPeak
    | PseudoVoigtPeak
    | TrueVoigtPeak
    | Pearson7Peak
    | SplitPearson7Peak
    | MoffatPeak
    | StudentsTPeak
    | LogNormalPeak
    | SplitGaussianPeak
    | SkewedGaussianPeak
    | ExpGaussianPeak
    | FanoResonance
    | BreitWignerFano
    | DoniachSunjicPeak
    | HarmonicOscillatorBand
    | AsymmetricBand
)
"""A peak component built from a Gaussian seed."""


type OddPoints = Annotated[int, Field(ge=1), AfterValidator(_require_odd)]
"""An odd number of points, at least 1."""


class NoiseEstimate(BaseModel):
    """The white-noise level of a spectrum.

    Attributes:
        sigma (float): Standard deviation of the noise, in the units of the values; not negative.
        n_used (NonNegativeInt): Finite points the estimate is based on.
        method (Literal['mad_third_difference', 'mad_first_difference']): How ``sigma`` was
            read: ``1.4826 * MAD / sqrt(20)`` of the third differences (five finite points or
            more), or ``1.4826 * MAD / sqrt(2)`` of the first differences (three or four, or
            third differences without spread beyond rounding, overflowing, or reading noise
            that is not white).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    sigma: float = Field(ge=0.0, allow_inf_nan=False)
    n_used: NonNegativeInt
    method: Literal["mad_third_difference", "mad_first_difference"] = "mad_third_difference"


def _mad_of_differences(values: Vector, order: int, lag: int = 1) -> float:
    r"""Scale the MAD of the differences of one order and lag to the SD of white noise.

    The ``k``-th difference of white noise of SD :math:`\sigma` has the SD
    :math:`\sigma \sqrt{\binom{2k}{k}}`, so the scaled MAD is divided by that root. At a lag
    :math:`L` the differences are taken within each of the :math:`L` phases ``values[p::L]``
    and pooled; on white noise they have the same SD as at lag 1.

    Args:
        values (Vector): The finite values, in order.
        order (int): The order ``k`` of the differences; every phase holds at least ``k + 2``
            values.
        lag (int): The lag :math:`L`, at least 1.

    Returns:
        float: ``1.4826 * MAD(diff_k) / sqrt(C(2k, k))``; not finite where a difference of
            values near the float limit overflows.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        steps = np.concatenate([np.diff(values[phase::lag], n=order) for phase in range(lag)])
        spread = float(np.median(np.abs(steps - np.median(steps))))
    return MAD_SCALE * spread / math.sqrt(math.comb(2 * order, order))


def _ratio_reads_white(ratio: float) -> bool:
    """Tell whether a lag ratio of the third-difference readings belongs to white noise.

    Args:
        ratio (float): The largest lag-2, 3 or 4 reading over the lag-1 reading.

    Returns:
        bool: True at or below `_WHITENESS_LIMIT`; False above it and for NaN.
    """
    return ratio <= _WHITENESS_LIMIT


def _third_differences_read_white(values: Vector, sigma: float) -> bool:
    """Tell whether the noise looks white to the third differences, so their reading holds.

    Noise shared between neighbouring points (a linear regrid, a moving average) has little power
    at the shortest scale, where the lag-1 third differences look: they read it far below its SD,
    0.28 of it after a linear regrid to half the step, and a piecewise-linear regrid they read as
    rounding. The same differences at lag 2 to 4 look at longer scales and read it higher; on
    white noise every lag reads the same. Below `_MIN_WHITENESS_POINTS` the check is not run.

    Args:
        values (Vector): The finite values, in order.
        sigma (float): The lag-1 reading; positive and finite.

    Returns:
        bool: False if a lag-2, 3 or 4 reading exceeds `_WHITENESS_LIMIT` times ``sigma``.
    """
    if values.size < _MIN_WHITENESS_POINTS:
        return True
    longest = max(_mad_of_differences(values, _NOISE_ORDER, lag) for lag in _WHITENESS_LAGS)
    return _ratio_reads_white(longest / sigma)


def estimate_noise(y: Sequence[float] | Vector) -> NoiseEstimate:
    """Estimate the white-noise level of values from their third differences.

    The first difference of a peak grows with its height, so a MAD of first differences reads a
    peak's flanks as noise: on a Gaussian sampled 20 points per FWHM it was 1.03, 1.19 and 1.38
    times the true SD at SNR 20, 50 and 200. The third difference of a quadratic is zero
    and that of a peak sampled finely is small, so from five finite points on the MAD of the third
    differences is taken: within 2 % on the same peaks, Gaussian or Lorentzian, up to SNR 200. The
    limits are the sampling and the whiteness. At 10 points per FWHM the estimate reads 1.19 times
    the SD of a Gaussian at SNR 1000, at 5 points 1.26 at SNR 200. Noise correlated between
    neighbouring points (after a linear regrid or a moving average) is read far lower by the third
    differences than by the first: 0.28 of its SD after a regrid to half the step (first
    differences: 0.60), which put a second peak on 160 of 200 single Gaussians. So from 20 finite
    points on the third differences are also taken at lag 2, 3 and 4; where one reads more than 1.6
    times lag 1, the noise is not white and the MAD of the first differences is taken. That choice
    is visible as the method. It is a fallback, not a correction: the first differences still read
    correlated noise low, and a regrid to a quarter of the step gives a second peak on a single
    Gaussian in nearly every draw. Noise correlated over more points than the check sees passes it
    in some draws (2 of 200 averaged over 15 points). The check also falls back on white noise where
    the peaks are sampled coarsely or the SNR is high (a Gaussian at SNR 200 in 10 of 200 draws,
    more at 10 points per FWHM), where the first differences read the noise high; and on many short
    series of white noise. Three or four finite points give the MAD of the first differences, and so
    do values whose third differences have no spread beyond rounding (noise-free synthetic data,
    whose only scatter is the signal's own) and values so close to the float limit that a third
    difference overflows. Masked gaps are bridged, as by the deglitch.

    Args:
        y (Sequence[float] | Vector): The values; a point that is not finite is left out.

    Returns:
        NoiseEstimate: The level, which counts the points it is based on.

    Raises:
        SeedError: If the values are not one-dimensional, fewer than three are finite, or the
            noise floor is zero (a constant or exactly repeating signal).

    Examples:
        >>> import numpy as np
        >>> noise = estimate_noise(np.random.default_rng(1).normal(0.0, 2.0, 2000))
        >>> abs(noise.sigma - 2.0) < 0.2
        True
    """
    values = np.asarray(y, dtype=np.float64)
    if values.ndim != 1:
        problem = "the values must be one-dimensional"
        raise SeedError(problem, "pass one value for each point")
    usable = np.isfinite(values)
    count = int(np.count_nonzero(usable))
    if count < _MIN_NOISE_POINTS:
        problem = f"{count} finite points are too few to estimate the noise; need 3"
        raise SeedError(problem, "pass more points, or give the noise level explicitly")
    if count >= _MIN_HIGH_ORDER_POINTS:
        finite = values[usable]
        sigma = _mad_of_differences(finite, _NOISE_ORDER)
        if (
            math.isfinite(sigma)
            and not is_zero_spread(sigma, finite)
            and _third_differences_read_white(finite, sigma)
        ):
            return NoiseEstimate(sigma=sigma, n_used=count, method="mad_third_difference")
    sigma = noise_floor(values, usable)
    if is_zero_spread(sigma, values[usable]):
        problem = "the noise floor is zero: the values have no point-to-point scatter"
        raise SeedError(problem, "pass data with scatter, or give the noise level explicitly")
    return NoiseEstimate(sigma=sigma, n_used=count, method="mad_first_difference")


class ProminenceDetector(BaseModel):
    """Peaks by topographic prominence on a moving-average copy of the data.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        method (Literal['prominence']): Discriminator.
        smooth_points (OddPoints): Width of the moving average in points, odd and at least 1.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    METHOD_ID: ClassVar[str] = "peak-find-prominence-smoothed"

    method: Literal["prominence"] = "prominence"
    smooth_points: OddPoints = _DEFAULT_SMOOTH_POINTS


class MexicanHatDetector(BaseModel):
    """Peaks by a Mexican-hat matched filter: local maxima of the filtered values.

    Every hit is moved uphill to a local maximum of a 5-point moving average of the data, where
    the peak is described, so the candidates are always maxima of that copy, whatever the width.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        method (Literal['mexican_hat']): Discriminator.
        width_points (float): Width of the hat, in points, at least 1; about the sigma of the
            peaks to find.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    METHOD_ID: ClassVar[str] = "peak-find-mexican-hat"

    method: Literal["mexican_hat"] = "mexican_hat"
    width_points: float = Field(default=_DEFAULT_HAT_WIDTH, ge=1.0, allow_inf_nan=False)


class SecondDerivativeDetector(BaseModel):
    """Peaks by minus the second difference of a moving-average copy: maxima of the filtered values.

    Every hit is moved uphill to a local maximum of the smoothed copy, where the peak is
    described, so a shoulder without a maximum of that copy merges into its main peak.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        method (Literal['second_derivative']): Discriminator.
        smooth_points (OddPoints): Width of the moving average in points, odd and at least 1.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    METHOD_ID: ClassVar[str] = "peak-find-second-derivative"

    method: Literal["second_derivative"] = "second_derivative"
    smooth_points: OddPoints = _DEFAULT_SMOOTH_POINTS


type PeakDetector = Annotated[
    ProminenceDetector | MexicanHatDetector | SecondDerivativeDetector,
    Field(discriminator="method"),
]
"""One of the peak detectors."""


class PeakFinding(BaseModel):
    """How to find peaks: the detector and the threshold.

    Attributes:
        detector (PeakDetector): The detector; the prominence detector by default.
        prominence_sigma (PositiveFloat): Threshold in units of the noise of the raw values; 7.5 by
            default. A filter detector multiplies it by the noise gain of its filter.
        max_peaks (PositiveInt | None): Keep at most this many of the most prominent peaks; None
            keeps all.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    detector: PeakDetector = Field(default_factory=ProminenceDetector)
    prominence_sigma: PositiveFloat = Field(default=_DEFAULT_PROMINENCE_SIGMA, allow_inf_nan=False)
    max_peaks: PositiveInt | None = None


class PeakStart(BaseModel):
    """One peak as start values for a fit; not a result.

    Attributes:
        kind (Literal['start_value']): Marks the numbers as start values.
        index (NonNegativeInt): Index of the peak in the data.
        center (float): Position, the vertex of a parabola fitted to the log of the top of the
            smoothed copy.
        height (float): Height of the smoothed copy above the mean of the two bases; the start
            of an ``amplitude``.
        prominence (float): Topographic prominence on the smoothed copy; not negative.
        sigma (PositiveFloat): Gaussian width read off the top of the smoothed copy, at least
            one grid step.
        sigma_status (Literal['approximate']): The width is an estimate from smoothed data.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["start_value"] = "start_value"
    index: NonNegativeInt
    center: float = Field(allow_inf_nan=False)
    height: float = Field(allow_inf_nan=False)
    prominence: float = Field(ge=0.0, allow_inf_nan=False)
    sigma: PositiveFloat = Field(allow_inf_nan=False)
    sigma_status: Literal["approximate"] = "approximate"


class PeakList(BaseModel):
    """The peaks found in a spectrum, by ascending position.

    Attributes:
        peaks (tuple[PeakStart, ...]): The peaks, ascending in index; may be empty.
        noise (NoiseEstimate): The noise the threshold is a multiple of.
        threshold (float): The threshold in the units the detector compares: the prominence of
            the values for the prominence detector, the filtered values for a filter detector.
        finding (PeakFinding): The settings used.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    peaks: tuple[PeakStart, ...]
    noise: NoiseEstimate
    threshold: float = Field(ge=0.0, allow_inf_nan=False)
    finding: PeakFinding

    @model_validator(mode="after")
    def _check_order(self) -> Self:
        """Require ascending positions in the data.

        Returns:
            Self: The unchanged list.

        Raises:
            ValueError: If an index is not above the one before.
        """
        indices = [peak.index for peak in self.peaks]
        if any(later <= earlier for earlier, later in itertools.pairwise(indices)):
            message = "the peaks must be listed by strictly ascending index"
            raise ValueError(message)
        return self


def _mexican_hat_kernel(width: float) -> Vector:
    """Build the Mexican-hat kernel ``(1 - u^2) exp(-u^2 / 2)``, ``u = offset / width``.

    Args:
        width (float): Width in points.

    Returns:
        Vector: The kernel on the offsets ``-h .. h``, ``h = ceil(5 * width)``; 1 at the centre.
    """
    half = math.ceil(_HAT_HALF_WIDTHS * width)
    u2 = (np.arange(-half, half + 1, dtype=np.float64) / width) ** 2
    return (1.0 - u2) * np.exp(-0.5 * u2)


def _second_derivative_kernel(points: int) -> Vector:
    """Build the kernel of a moving average followed by minus the second difference.

    Args:
        points (int): Width of the moving average.

    Returns:
        Vector: The kernel, ``points + 2`` long, in index units.
    """
    return np.convolve(np.full(points, 1.0 / points), np.asarray(_SECOND_DIFFERENCE))


def _filter(ys: Vector, kernel: Vector) -> Vector:
    """Filter with an odd symmetric kernel; the ends repeat their edge value.

    Args:
        ys (Vector): The values.
        kernel (Vector): The kernel, odd length.

    Returns:
        Vector: The response, as long as ``ys``.
    """
    half = (kernel.size - 1) // 2
    return np.convolve(np.pad(ys, half, mode="edge"), kernel, mode="valid")


def _local_maxima(values: Vector) -> npt.NDArray[np.intp]:
    """Find the local maxima; a flat top counts once, at its middle (as scipy does).

    Args:
        values (Vector): The values.

    Returns:
        npt.NDArray[np.intp]: Indices of the maxima, never an end point.
    """
    steps = np.sign(np.diff(values))
    moves = np.flatnonzero(steps)
    rises = np.flatnonzero((steps[moves][:-1] > 0) & (steps[moves][1:] < 0))
    return (moves[rises] + 1 + moves[rises + 1]) // 2


def _span(values: Vector, peak: int, side: Literal[-1, 1]) -> Vector:
    """Give the values from a maximum to the nearest strictly higher point on one side.

    The search doubles its window, so a noise maximum with a higher point nearby costs little.

    Args:
        values (Vector): The curve.
        peak (int): Index of the maximum.
        side (Literal[-1, 1]): -1 to walk left, +1 to walk right.

    Returns:
        Vector: The values walked, the maximum included, the higher point not; up to the end of
            the curve if there is none.
    """
    top = values[peak]
    checked = peak
    reach = _FIRST_REACH
    while True:
        if side < 0:
            low = max(checked - reach, 0)
            higher = np.flatnonzero(values[low:checked] > top)
            if higher.size:
                return values[low + int(higher[-1]) + 1 : peak + 1]
            if low == 0:
                return values[: peak + 1]
            checked = low
        else:
            high = min(checked + 1 + reach, values.size)
            higher = np.flatnonzero(values[checked + 1 : high] > top)
            if higher.size:
                return values[peak : checked + 1 + int(higher[0])]
            if high == values.size:
                return values[peak:]
            checked = high - 1
        reach *= 2


def _prominences(values: Vector, peaks: npt.NDArray[np.intp]) -> tuple[Vector, Vector, Vector]:
    """Measure the topographic prominence of local maxima (scipy's definition).

    From a maximum, each side is walked while the values stay at or below the maximum; the base
    on that side is the lowest value walked.

    Args:
        values (Vector): The curve.
        peaks (npt.NDArray[np.intp]): Indices of local maxima of ``values``.

    Returns:
        tuple[Vector, Vector, Vector]: Per maximum the prominence (height above the higher of the
            two bases), the left base and the right base.
    """
    left_base = np.array([_span(values, int(p), -1).min() for p in peaks])
    right_base = np.array([_span(values, int(p), 1).min() for p in peaks])
    return values[peaks] - np.maximum(left_base, right_base), left_base, right_base


def _climb(values: Vector, start: int) -> int:
    """Walk uphill from a point to the nearest local maximum.

    Args:
        values (Vector): The curve.
        start (int): Where to start.

    Returns:
        int: The index where neither neighbour is higher.
    """
    here = start
    while True:
        left = float(values[here - 1]) if here > 0 else -math.inf
        right = float(values[here + 1]) if here < values.size - 1 else -math.inf
        if max(left, right) <= values[here]:
            return here
        here += -1 if left >= right else 1


def _gaussian_width(curvature: float, span: float) -> float:
    """Give the Gaussian width of a log-parabola top, capped at the span it was fitted over.

    A Gaussian's top above half height spans about 2.35 widths, so a width above the whole span
    means a top flatter than any Gaussian over those points (a plateau, or two tops in one fit):
    the curvature then does not fix the width, and the span is the most the data support.

    Args:
        curvature (float): The quadratic coefficient ``c`` of the log of the top, negative.
        span (float): Distance between the first and the last point of the fit, positive.

    Returns:
        float: ``min(sqrt(-1 / (2 c)), span)``.
    """
    return min(math.sqrt(-0.5 / curvature), span)


def _top_fit(
    xs: Vector, smoothed: Vector, index: int, baseline: float, limits: tuple[int, int]
) -> tuple[float, float]:
    """Fit a parabola to the log of the peak top: a Gaussian through the top.

    The fit stops at the dip to a neighbouring peak: where two tops share a dip above half
    height, a fit over every point above half height spans both and puts the vertex near their
    midpoint, with a width several times too large.

    Args:
        xs (Vector): The axis.
        smoothed (Vector): The smoothed copy.
        index (int): The maximum, not at an end.
        baseline (float): Mean of the two bases, below the maximum.
        limits (tuple[int, int]): The first and the last index the fit may use: the dips to the
            neighbouring peaks, or the ends of the data.

    Returns:
        tuple[float, float]: The vertex and the width of `_gaussian_width`, fitted to the
            contiguous points more than half the maximum's height above the baseline, within the
            limits (at least the three central points); ``(nan, nan)`` if a point is not above
            the baseline, the curvature is not negative or the vertex lies outside the points.
    """
    above = smoothed - baseline > _HALF_MAXIMUM * (float(smoothed[index]) - baseline)
    low = high = index
    while low > limits[0] and above[low - 1]:
        low -= 1
    while high < limits[1] and above[high + 1]:
        high += 1
    if high - low + 1 < _MIN_TOP_POINTS:
        low, high = index - 1, index + 1
    top = smoothed[low : high + 1] - baseline
    if not (top > 0.0).all():
        return math.nan, math.nan
    offsets = xs[low : high + 1] - xs[index]
    curvature, slope, _ = (float(c) for c in np.polyfit(offsets, np.log(top), 2))
    vertex = -0.5 * slope / curvature if curvature < 0.0 else math.nan
    if not offsets[0] <= vertex <= offsets[-1]:
        return math.nan, math.nan
    return float(xs[index]) + vertex, _gaussian_width(curvature, float(xs[high] - xs[low]))


def _dip_limits(smoothed: Vector, tops: Sequence[int]) -> dict[int, tuple[int, int]]:
    """Give each top the indices its top fit may reach: the dips to its neighbours.

    Args:
        smoothed (Vector): The smoothed copy.
        tops (Sequence[int]): Indices of the peaks that reached the threshold, ascending.

    Returns:
        dict[int, tuple[int, int]]: Per top the lowest point between it and the top before it
            (the first index of the data for the first top) and the lowest point between it and
            the top after it (the last index for the last top); the first of equal lows.
    """
    if not tops:
        return {}
    dips = [
        left + int(np.argmin(smoothed[left : right + 1]))
        for left, right in itertools.pairwise(tops)
    ]
    return dict(zip(tops, zip([0, *dips], [*dips, smoothed.size - 1], strict=True), strict=True))


def _describe(
    xs: Vector,
    smoothed: Vector,
    index: int,
    profile: tuple[float, float, float],
    limits: tuple[int, int],
) -> PeakStart:
    """Describe one maximum of the smoothed copy as start values.

    Args:
        xs (Vector): The axis.
        smoothed (Vector): The smoothed copy.
        index (int): The maximum, not at an end.
        profile (tuple[float, float, float]): Its topographic prominence, left base and right
            base (`_prominences`).
        limits (tuple[int, int]): The dips to its neighbouring peaks (`_dip_limits`).

    Returns:
        PeakStart: Centre, height above the mean of the bases, prominence and width.
    """
    prominence, left_base, right_base = profile
    baseline = 0.5 * (left_base + right_base)
    height = float(smoothed[index]) - baseline
    center, width = _top_fit(xs, smoothed, index, baseline, limits)
    grid_step = float(np.median(np.diff(xs)))
    return PeakStart(
        index=index,
        center=center if math.isfinite(center) else _vertex(xs, smoothed, index),
        height=height,
        prominence=prominence,
        sigma=max(width, grid_step) if math.isfinite(width) else grid_step,
    )


def find_peaks(
    x: Sequence[float] | Vector,
    y: Sequence[float] | Vector,
    *,
    finding: PeakFinding | None = None,
    noise: NoiseEstimate | None = None,
) -> PeakList:
    """Find the peaks of a spectrum and give them as start values.

    The default call takes the prominence of a moving-average copy and keeps the peaks at or
    above 7.5 times the noise of the raw values. A filter detector keeps the local maxima of its
    filtered values that reach the same multiple of the noise times the norm of its kernel, the
    noise gain: 7.5 standard deviations of the noise of the filtered values. The two levels are
    not equal in sensitivity (the box average of the prominence detector lowers the noise it
    sees, a filter's response has its own noise); both give practically no false alarm on white
    noise.

    The threshold limits what the default call can separate: two peaks are reported only if
    the dip between them is 7.5 times the noise deep. At 20 points per FWHM two equal Gaussians need
    a distance of about 1.0 FWHM at SNR 200 and 1.2 at SNR 50; a second peak of 0.3 of the height
    within 1.2 FWHM makes no dip and is never reported.

    Args:
        x (Sequence[float] | Vector): Axis, finite and strictly ascending.
        y (Sequence[float] | Vector): Values, finite, one per point of ``x``.
        finding (PeakFinding | None): The settings; None means ``PeakFinding()``.
        noise (NoiseEstimate | None): The noise level; None estimates it from ``y``.

    Returns:
        PeakList: The peaks by ascending position; empty if none reaches the threshold.

    Raises:
        SeedError: If the data are too short, not finite or not ascending, the noise cannot
            be estimated, or the noise level given is zero.

    Examples:
        >>> import numpy as np
        >>> x = np.linspace(0.0, 10.0, 401)
        >>> y = 30.0 * np.exp(-0.5 * ((x - 4.0) / 0.5) ** 2) + np.sin(37.0 * x) * 0.2
        >>> [round(peak.center, 1) for peak in find_peaks(x, y).peaks]
        [4.0]
    """
    settings = finding if finding is not None else PeakFinding()
    detector = settings.detector
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    window = (
        _DESCRIBE_POINTS if isinstance(detector, MexicanHatDetector) else detector.smooth_points
    )
    _check_data(xs, ys, window)
    level = noise if noise is not None else estimate_noise(ys)
    if level.sigma <= 0.0:
        problem = "the noise level is zero, so every ripple would be a peak"
        raise SeedError(problem, "pass a positive noise level or let find_peaks estimate it")
    smoothed = _moving_average(ys, window)
    peaks = _local_maxima(smoothed)
    prominence, left_base, right_base = _prominences(smoothed, peaks)
    threshold = settings.prominence_sigma * level.sigma
    if isinstance(detector, ProminenceDetector):
        chosen = np.flatnonzero(prominence >= threshold)
    else:
        kernel = (
            _mexican_hat_kernel(detector.width_points)
            if isinstance(detector, MexicanHatDetector)
            else _second_derivative_kernel(detector.smooth_points)
        )
        threshold *= float(np.linalg.norm(kernel))
        response = _filter(ys, kernel)
        hits = (i for i in _local_maxima(response) if response[i] >= threshold)
        tops = {_climb(smoothed, int(i)) for i in hits}
        chosen = np.flatnonzero(np.isin(peaks, sorted(tops)))
    limits = _dip_limits(smoothed, [int(peaks[k]) for k in chosen])
    if settings.max_peaks is not None and chosen.size > settings.max_peaks:
        chosen = chosen[np.argsort(-prominence[chosen], kind="stable")[: settings.max_peaks]]
    return PeakList(
        peaks=tuple(
            _describe(
                xs,
                smoothed,
                int(peaks[k]),
                (float(prominence[k]), float(left_base[k]), float(right_base[k])),
                limits[int(peaks[k])],
            )
            for k in sorted(chosen)
        ),
        noise=level,
        threshold=threshold,
        finding=settings,
    )


class SetStart(BaseModel):
    """Change the start value of one parameter; bounds and the vary flag stay.

    Attributes:
        op (Literal['set_start']): Discriminator.
        component (str): Id of the component.
        parameter (str): Unqualified name of the parameter.
        spec (ParameterSpec): The new spec: the template's bounds and vary flag with the new
            value; `apply_patches` refuses anything else.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    op: Literal["set_start"] = "set_start"
    component: str = Field(min_length=1)
    parameter: str = Field(min_length=1)
    spec: ParameterSpec


class AddPeak(BaseModel):
    """Add a peak component to the model.

    Attributes:
        op (Literal['add_peak']): Discriminator.
        peak (SeededPeak): The component, with an id not yet in the model.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    op: Literal["add_peak"] = "add_peak"
    peak: SeededPeak = Field(discriminator="kind")


type SpecPatch = Annotated[SetStart | AddPeak, Field(discriminator="op")]
"""One edit of a model's start values or components."""


class SeedProposal(BaseModel):
    """Spec patches that seed a model from the peaks of a spectrum.

    Attributes:
        patches (tuple[SpecPatch, ...]): The patches, in the order to apply them.
        peaks (PeakList): All peaks found, of which the patches use the most prominent.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    patches: tuple[SpecPatch, ...]
    peaks: PeakList


def _varying_peaks(template: FitModel) -> list[GaussianPeak | LorentzianPeak]:
    """List the Gaussian and Lorentzian components with at least one varying parameter.

    Args:
        template (FitModel): The template.

    Returns:
        list[GaussianPeak | LorentzianPeak]: By ascending start centre; ties keep model order.
    """
    peaks = [
        component
        for component in template.components
        if isinstance(component, GaussianPeak | LorentzianPeak)
        and any(spec.vary for _, spec in component_parameters(component))
    ]
    return sorted(peaks, key=lambda component: component.center.value)


def _clipped(spec: ParameterSpec, value: float) -> ParameterSpec:
    """Give a spec the same bounds and vary flag with a new value inside the bounds.

    Args:
        spec (ParameterSpec): The template's spec.
        value (float): The wanted start value.

    Returns:
        ParameterSpec: The spec with the value clipped into ``[min, max]``.
    """
    lower = -math.inf if spec.min is None else spec.min
    upper = math.inf if spec.max is None else spec.max
    return ParameterSpec(
        value=min(max(value, lower), upper), min=spec.min, max=spec.max, vary=spec.vary
    )


def _seed_values(kind: PeakKind, start: PeakStart) -> dict[str, float]:
    """Give the start value of each peak parameter for one kernel, from its builder.

    Args:
        kind (PeakKind): The kernel.
        start (PeakStart): The peak.

    Returns:
        dict[str, float]: Amplitude, centre and width as the builder sets them.
    """
    peak = from_gaussian_seed(
        kind, component_id="seed", center=start.center, height=start.height, sigma_gauss=start.sigma
    )
    return {name: spec.value for name, spec in component_parameters(peak)}


def propose(
    x: Sequence[float] | Vector,
    y: Sequence[float] | Vector,
    *,
    template: FitModel | None = None,
    peak_kind: PeakKind = "gaussian",
    finding: PeakFinding | None = None,
) -> SeedProposal:
    """Propose start values from the peaks of a spectrum, as spec patches.

    With a template, the most prominent peaks (as many as the template has varying Gaussian or
    Lorentzian components) are sorted by position and paired in order with the template's peaks
    sorted by start centre. Each varying parameter gets a `SetStart`, clipped into its bounds;
    fixed parameters, bounds and the background are not touched. Without a template, every
    peak found becomes an `AddPeak` of ``peak_kind``, with ids ``peak_1``, ``peak_2``, ...

    Args:
        x (Sequence[float] | Vector): Axis, finite and strictly ascending.
        y (Sequence[float] | Vector): Values, finite, one per point of ``x``.
        template (FitModel | None): The model to seed; None builds peaks from scratch.
        peak_kind (PeakKind): The line shape of the new peaks; with a
            template the template's own shapes count.
        finding (PeakFinding | None): How to find the peaks; None means ``PeakFinding()``.

    Returns:
        SeedProposal: The patches and the peaks they come from.

    Raises:
        SeedError: If no peak is found, the template has no varying peak, fewer peaks are found
            than the template has varying peaks, or the data cannot be searched (`find_peaks`).
    """
    found = find_peaks(x, y, finding=finding)
    if not found.peaks:
        problem = "no peak reaches the prominence threshold"
        next_step = (
            "lower prominence_sigma in finding, smooth more, or give the start values by hand"
        )
        raise SeedError(problem, next_step)
    if template is None:
        xs = np.asarray(x, dtype=np.float64)
        bounds = PeakBounds(
            center_min=float(xs[0]),
            center_max=float(xs[-1]),
            sigma_min=_SIGMA_FLOOR_FRACTION * float(np.median(np.diff(xs))),
        )
        return SeedProposal(
            patches=tuple(
                AddPeak(
                    peak=from_gaussian_seed(
                        peak_kind,
                        component_id=f"peak_{k}",
                        center=start.center,
                        height=start.height,
                        sigma_gauss=start.sigma,
                        bounds=bounds,
                    )
                )
                for k, start in enumerate(found.peaks, start=1)
            ),
            peaks=found,
        )
    targets = _varying_peaks(template)
    if not targets:
        problem = "the template has no Gaussian or Lorentzian component with a varying parameter"
        raise SeedError(problem, "add a peak component, or seed without a template")
    if len(found.peaks) < len(targets):
        problem = (
            f"{len(found.peaks)} peaks were found, the template has {len(targets)} varying peaks"
        )
        next_step = (
            "lower prominence_sigma in finding, remove a peak from the template, or give the "
            "start values by hand (a lower value can still find too few)"
        )
        raise SeedError(problem, next_step)
    best = sorted(found.peaks, key=lambda peak: -peak.prominence)[: len(targets)]
    patches: list[SpecPatch] = []
    for component, start in zip(targets, sorted(best, key=lambda peak: peak.index), strict=True):
        wanted = _seed_values(component.kind, start)
        patches.extend(
            SetStart(
                component=component.id,
                parameter=name,
                spec=_clipped(spec, wanted[name]),
            )
            for name, spec in component_parameters(component)
            if spec.vary
        )
    return SeedProposal(patches=tuple(patches), peaks=found)


class PeakBounds(BaseModel):
    """Bounds a seeded peak carries; None leaves a side open.

    Attributes:
        center_min (float | None): Lower bound of the centre.
        center_max (float | None): Upper bound of the centre.
        sigma_min (float | None): Lower bound of the width.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    center_min: float | None = Field(default=None, allow_inf_nan=False)
    center_max: float | None = Field(default=None, allow_inf_nan=False)
    sigma_min: float | None = Field(default=None, allow_inf_nan=False)


def _seeded[P: GaussianPeak | LorentzianPeak](
    shape: type[P], component_id: str, start: tuple[float, float, float], bounds: PeakBounds
) -> P:
    """Build a peak of one class from a centre, height and width.

    Args:
        shape (type[P]): The peak class.
        component_id (str): Component id.
        start (tuple[float, float, float]): Centre (clipped into the bounds), height (the
            amplitude) and width (in the class's own ``sigma``, clipped up to its bound).
        bounds (PeakBounds): The bounds to set.

    Returns:
        P: The component.
    """
    amplitude, center, sigma = _seed_specs(start, bounds)
    return shape(id=component_id, amplitude=amplitude, center=center, sigma=sigma)


def _seed_specs(
    start: tuple[float, float, float], bounds: PeakBounds
) -> tuple[ParameterSpec, ParameterSpec, ParameterSpec]:
    """Give the amplitude, centre and width specs of a seeded peak.

    Args:
        start (tuple[float, float, float]): Centre (clipped into the bounds), height (the
            amplitude, bounded at 0 from below) and width (clipped up to its bound).
        bounds (PeakBounds): The bounds to set.

    Returns:
        tuple[ParameterSpec, ParameterSpec, ParameterSpec]: Amplitude, centre and width.
    """
    center, height, width = start
    lower = -math.inf if bounds.center_min is None else bounds.center_min
    upper = math.inf if bounds.center_max is None else bounds.center_max
    return (
        ParameterSpec(value=height, min=0.0),
        ParameterSpec(
            value=min(max(center, lower), upper), min=bounds.center_min, max=bounds.center_max
        ),
        ParameterSpec(
            value=width if bounds.sigma_min is None else max(width, bounds.sigma_min),
            min=bounds.sigma_min,
        ),
    )


def _gaussian_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> GaussianPeak:
    """Build a Gaussian: its ``sigma`` is the seed's.

    Args:
        component_id (str): Component id.
        center (float): Start centre.
        height (float): Start amplitude.
        sigma_gauss (float): Gaussian width.
        bounds (PeakBounds): The bounds to set.

    Returns:
        GaussianPeak: The component.
    """
    return _seeded(GaussianPeak, component_id, (center, height, sigma_gauss), bounds)


def _lorentzian_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> LorentzianPeak:
    """Build a Lorentzian: its ``sigma`` is the half width at half maximum with the same FWHM.

    Args:
        component_id (str): Component id.
        center (float): Start centre.
        height (float): Start amplitude.
        sigma_gauss (float): Gaussian width whose FWHM the Lorentzian takes.
        bounds (PeakBounds): The bounds to set.

    Returns:
        LorentzianPeak: The component.
    """
    return _seeded(
        LorentzianPeak, component_id, (center, height, _HWHM_PER_SIGMA * sigma_gauss), bounds
    )


def _pseudo_voigt_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> PseudoVoigtPeak:
    """Build a pseudo-Voigt: the seed's ``sigma`` and a Lorentzian fraction of 1/2 in [0, 1].

    The shared ``sigma`` is the Gaussian standard deviation of the seed; with fraction 1/2 the
    peak is a little narrower than the seed (the Lorentzian part has half width ``sigma``), a
    start value the fit refines.

    Args:
        component_id (str): Component id.
        center (float): Start centre.
        height (float): Start amplitude.
        sigma_gauss (float): Gaussian width.
        bounds (PeakBounds): The bounds to set.

    Returns:
        PseudoVoigtPeak: The component.
    """
    amplitude, centre, sigma = _seed_specs((center, height, sigma_gauss), bounds)
    fraction = ParameterSpec(value=_PSEUDO_VOIGT_START_FRACTION, min=0.0, max=1.0)
    return PseudoVoigtPeak(
        id=component_id, amplitude=amplitude, center=centre, sigma=sigma, fraction=fraction
    )


def _true_voigt_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> TrueVoigtPeak:
    """Build a true Voigt whose Gaussian and Lorentzian parts share one FWHM.

    The FWHM of the Voigt is taken as the seed's Gaussian FWHM ``F``. With equal part widths
    ``f``, the approximation of J. J. Olivero, R. L. Longbothum, J. Quant. Spectrosc. Radiat.
    Transfer 17, 233 (1977), ``F = 0.5346 f + sqrt(0.2166 f**2 + f**2)``, gives ``f``; then
    ``sigma = f / (2 sqrt(2 ln 2))`` and ``gamma = f / 2``, bounded at 0 from below.

    Args:
        component_id (str): Component id.
        center (float): Start centre.
        height (float): Start amplitude.
        sigma_gauss (float): Gaussian width of the seed.
        bounds (PeakBounds): The bounds to set; ``sigma_min`` bounds the Gaussian width.

    Returns:
        TrueVoigtPeak: The component.
    """
    part = (2.0 * _HWHM_PER_SIGMA * sigma_gauss) / (
        _VOIGT_FWHM_LORENTZ + math.sqrt(_VOIGT_FWHM_QUADRATURE + 1.0)
    )
    amplitude, centre, sigma = _seed_specs((center, height, part / (2.0 * _HWHM_PER_SIGMA)), bounds)
    gamma = ParameterSpec(value=part / 2.0, min=0.0)
    return TrueVoigtPeak(
        id=component_id, amplitude=amplitude, center=centre, sigma=sigma, gamma=gamma
    )


def _exponent(value: float) -> ParameterSpec:
    """Give a tail exponent's start spec, bounded below at the Lorentzian limit.

    Args:
        value (float): The start value.

    Returns:
        ParameterSpec: ``value`` with ``min = 1``.
    """
    return ParameterSpec(value=value, min=_LORENTZIAN_EXPONENT)


def _pearson7_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> Pearson7Peak:
    """Build a Pearson VII of exponent 2 whose half width is the seed's.

    ``sigma`` is the half width at half maximum for every ``m``, so it is the seed's,
    ``sqrt(2 ln 2) sigma_gauss``; ``m`` is bounded below at the Lorentzian, 1.

    Args:
        component_id (str): Component id.
        center (float): Start centre.
        height (float): Start amplitude.
        sigma_gauss (float): Gaussian width of the seed.
        bounds (PeakBounds): The bounds to set.

    Returns:
        Pearson7Peak: The component.
    """
    amplitude, centre, sigma = _seed_specs((center, height, _HWHM_PER_SIGMA * sigma_gauss), bounds)
    return Pearson7Peak(
        id=component_id,
        amplitude=amplitude,
        center=centre,
        sigma=sigma,
        m=_exponent(_PEARSON7_START_M),
    )


def _split_pearson7_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> SplitPearson7Peak:
    """Build a split Pearson VII that starts as the symmetric one of `_pearson7_from_seed`.

    Args:
        component_id (str): Component id.
        center (float): Start centre.
        height (float): Start amplitude.
        sigma_gauss (float): Gaussian width of the seed.
        bounds (PeakBounds): The bounds to set; ``sigma_min`` bounds both half widths.

    Returns:
        SplitPearson7Peak: The component.
    """
    amplitude, centre, sigma = _seed_specs((center, height, _HWHM_PER_SIGMA * sigma_gauss), bounds)
    return SplitPearson7Peak(
        id=component_id,
        amplitude=amplitude,
        center=centre,
        sigma_l=sigma,
        sigma_r=sigma,
        m_l=_exponent(_PEARSON7_START_M),
        m_r=_exponent(_PEARSON7_START_M),
    )


def _moffat_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> MoffatPeak:
    """Build a Moffat of ``beta = 2`` whose half width is the seed's.

    The half width at half maximum of a Moffat is ``sigma sqrt(2**(1/beta) - 1)``, so
    ``sigma`` is the seed's half width over that root; ``beta`` is bounded below at 1.

    Args:
        component_id (str): Component id.
        center (float): Start centre.
        height (float): Start amplitude.
        sigma_gauss (float): Gaussian width of the seed.
        bounds (PeakBounds): The bounds to set.

    Returns:
        MoffatPeak: The component.
    """
    width = _HWHM_PER_SIGMA * sigma_gauss / math.sqrt(2.0 ** (1.0 / _PEARSON7_START_M) - 1.0)
    amplitude, centre, sigma = _seed_specs((center, height, width), bounds)
    return MoffatPeak(
        id=component_id,
        amplitude=amplitude,
        center=centre,
        sigma=sigma,
        beta=_exponent(_PEARSON7_START_M),
    )


def _students_t_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> StudentsTPeak:
    """Build a Student's t of ``nu = 3`` whose half width is the seed's.

    The half width at half maximum is ``sigma sqrt(nu (2**(2/(nu + 1)) - 1))``, so ``sigma`` is
    the seed's half width over that root; ``nu`` is bounded below at 1.

    Args:
        component_id (str): Component id.
        center (float): Start centre.
        height (float): Start amplitude.
        sigma_gauss (float): Gaussian width of the seed.
        bounds (PeakBounds): The bounds to set.

    Returns:
        StudentsTPeak: The component.
    """
    nu = _STUDENTS_T_START_NU
    width = _HWHM_PER_SIGMA * sigma_gauss / math.sqrt(nu * (2.0 ** (2.0 / (nu + 1.0)) - 1.0))
    amplitude, centre, sigma = _seed_specs((center, height, width), bounds)
    return StudentsTPeak(
        id=component_id, amplitude=amplitude, center=centre, sigma=sigma, nu=_exponent(nu)
    )


def _log_width(center: float, sigma_gauss: float) -> float:
    """Give the width in ``ln x`` of a log-normal at ``center`` with the FWHM of a Gaussian.

    The log-normal's FWHM is ``2 center sinh(sigma sqrt(2 ln 2))``; setting it to the
    Gaussian's ``2 sqrt(2 ln 2) sigma_gauss`` gives ``sigma``.

    Args:
        center (float): Position of the maximum, positive.
        sigma_gauss (float): Gaussian width, in axis units.

    Returns:
        float: The width in ``ln x``.
    """
    return math.asinh(_HWHM_PER_SIGMA * sigma_gauss / center) / _HWHM_PER_SIGMA


def _log_normal_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> LogNormalPeak:
    """Build a log-normal at the seed's centre with the seed's FWHM.

    ``sigma`` is a width in ``ln x``, so the axis width of the seed and of ``sigma_min`` are
    converted by `_log_width` at the centre. The centre is bounded at 0 from below, where the
    peak is not defined, besides any bound given.

    Args:
        component_id (str): Component id.
        center (float): Start centre, positive.
        height (float): Start amplitude.
        sigma_gauss (float): Gaussian width of the seed.
        bounds (PeakBounds): The bounds to set.

    Returns:
        LogNormalPeak: The component.

    Raises:
        SeedError: If the centre is not positive.
    """
    if center <= 0.0:
        problem = f"a log-normal peak needs a positive centre, the seed is at {center}"
        raise SeedError(problem, "seed a log-normal on a positive axis, or use another kind")
    lower = 0.0 if bounds.center_min is None else max(bounds.center_min, 0.0)
    amplitude, centre, _ = _seed_specs(
        (center, height, sigma_gauss), bounds.model_copy(update={"center_min": lower})
    )
    floor = None if bounds.sigma_min is None else _log_width(centre.value, bounds.sigma_min)
    width = _log_width(centre.value, sigma_gauss)
    sigma = ParameterSpec(value=width if floor is None else max(width, floor), min=floor)
    return LogNormalPeak(id=component_id, amplitude=amplitude, center=centre, sigma=sigma)


def _split_gaussian_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> SplitGaussianPeak:
    """Build a split Gaussian with the seed's width on both sides.

    Args:
        component_id (str): Component id.
        center (float): Start centre.
        height (float): Start amplitude.
        sigma_gauss (float): Gaussian width.
        bounds (PeakBounds): The bounds to set; ``sigma_min`` bounds both widths.

    Returns:
        SplitGaussianPeak: The component.
    """
    amplitude, centre, sigma = _seed_specs((center, height, sigma_gauss), bounds)
    return SplitGaussianPeak(
        id=component_id, amplitude=amplitude, center=centre, sigma_l=sigma, sigma_r=sigma
    )


def _skewed_gaussian_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> SkewedGaussianPeak:
    """Build a skewed Gaussian with the seed's width and a small positive skew.

    A skew of 0 would start the fit where the derivative by ``gamma`` is proportional to the
    one by ``center``; 0.5 starts close to the Gaussian with a regular Jacobian, and the fit
    may move it to either sign (no bound).

    Args:
        component_id (str): Component id.
        center (float): Start centre.
        height (float): Start amplitude (the value at the centre).
        sigma_gauss (float): Gaussian width.
        bounds (PeakBounds): The bounds to set.

    Returns:
        SkewedGaussianPeak: The component.
    """
    amplitude, centre, sigma = _seed_specs((center, height, sigma_gauss), bounds)
    return SkewedGaussianPeak(
        id=component_id,
        amplitude=amplitude,
        center=centre,
        sigma=sigma,
        gamma=ParameterSpec(value=_SKEW_START),
    )


def _exp_gaussian_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> ExpGaussianPeak:
    """Build an exponentially modified Gaussian with the seed's area, mean and variance.

    The Gaussian part and the tail share the seed's variance equally: ``sigma = tau =
    sigma_gauss / sqrt 2`` with ``gamma = 1 / tau``. The mean of the peak is
    ``center + tau``, so ``center`` starts one ``tau`` below the seed's centre. The amplitude
    is an area here: the seed Gaussian's, ``height sigma_gauss sqrt(2 pi)``. Amplitude and
    ``gamma`` are bounded at 0 from below.

    Args:
        component_id (str): Component id.
        center (float): Centre of the seed: the start mean of the peak.
        height (float): Height of the seed.
        sigma_gauss (float): Gaussian width of the seed.
        bounds (PeakBounds): The bounds to set; ``sigma_min`` bounds ``sigma``.

    Returns:
        ExpGaussianPeak: The component.
    """
    tau = sigma_gauss / math.sqrt(2.0)
    area = height * sigma_gauss * math.sqrt(2.0 * math.pi)
    amplitude, centre, sigma = _seed_specs((center - tau, area, tau), bounds)
    return ExpGaussianPeak(
        id=component_id,
        amplitude=amplitude,
        center=centre,
        sigma=sigma,
        gamma=ParameterSpec(value=1.0 / tau, min=0.0),
    )


def _fano_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> FanoResonance:
    """Build a nearly Lorentzian Fano resonance with the seed's FWHM and its height at the centre.

    ``q`` starts at 5, so the zero lies 5 half widths below the centre and the maximum 4 %
    above the value at the centre; ``gamma`` is the Lorentzian half width with the seed's
    FWHM, bounded by ``sigma_min``; ``amplitude = height / q**2``, so the value at ``center``
    is the height. A Gaussian seed carries no sign of the asymmetry: a line whose maximum lies
    below its centre (``q < 0``) needs a negative ``q`` start by hand. Measured once: from
    this start the Breit-Wigner-Fano twin did not converge on replicate 0 of gate case R2
    (``q = -2``), and the Fano start reached the truth on R1 (``q = 2``).

    Args:
        component_id (str): Component id.
        center (float): Start centre.
        height (float): Start value at the centre.
        sigma_gauss (float): Gaussian width whose FWHM the line takes.
        bounds (PeakBounds): The bounds to set; ``sigma_min`` bounds ``gamma``.

    Returns:
        FanoResonance: The component.
    """
    amplitude, centre, gamma = _seed_specs(
        (center, height / _FANO_START_Q**2, _HWHM_PER_SIGMA * sigma_gauss), bounds
    )
    q = ParameterSpec(value=_FANO_START_Q)
    return FanoResonance(id=component_id, amplitude=amplitude, center=centre, gamma=gamma, q=q)


def _breit_wigner_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> BreitWignerFano:
    """Build the Breit-Wigner-Fano twin of `_fano_from_seed`: ``sigma`` is twice its ``gamma``.

    Args:
        component_id (str): Component id.
        center (float): Start centre.
        height (float): Start value at the centre.
        sigma_gauss (float): Gaussian width whose FWHM the line takes.
        bounds (PeakBounds): The bounds to set; ``sigma_min`` bounds ``sigma``.

    Returns:
        BreitWignerFano: The component.
    """
    amplitude, centre, sigma = _seed_specs(
        (center, height / _FANO_START_Q**2, 2.0 * _HWHM_PER_SIGMA * sigma_gauss), bounds
    )
    q = ParameterSpec(value=_FANO_START_Q)
    return BreitWignerFano(id=component_id, amplitude=amplitude, center=centre, sigma=sigma, q=q)


def _doniach_sunjic_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> DoniachSunjicPeak:
    """Build a symmetric Doniach-Sunjic line, the Lorentzian of `_lorentzian_from_seed`.

    ``gamma`` starts at 0, bounded to [0, 1]; the fit lets the asymmetry grow.

    Args:
        component_id (str): Component id.
        center (float): Start centre.
        height (float): Start amplitude, the height at ``gamma = 0``.
        sigma_gauss (float): Gaussian width whose FWHM the line takes.
        bounds (PeakBounds): The bounds to set.

    Returns:
        DoniachSunjicPeak: The component.
    """
    amplitude, centre, sigma = _seed_specs((center, height, _HWHM_PER_SIGMA * sigma_gauss), bounds)
    gamma = ParameterSpec(value=0.0, min=0.0, max=1.0)
    return DoniachSunjicPeak(
        id=component_id, amplitude=amplitude, center=centre, sigma=sigma, gamma=gamma
    )


def _harmonic_ir_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> HarmonicOscillatorBand:
    """Build an oscillator band with the seed's FWHM near the resonance and its height there.

    Near a sharp resonance the band is a Lorentzian of half width ``sigma / 2``, so ``sigma``
    is twice the Lorentzian half width with the seed's FWHM; ``amplitude = height * (sigma
    center)**2`` puts the height at ``x = center`` (0 for a centre at 0, where the band has no
    resonance).

    Args:
        component_id (str): Component id.
        center (float): Start resonance frequency.
        height (float): Start value at the resonance.
        sigma_gauss (float): Gaussian width whose FWHM the band takes.
        bounds (PeakBounds): The bounds to set; ``sigma_min`` bounds ``sigma``.

    Returns:
        HarmonicOscillatorBand: The component.
    """
    _, centre, sigma = _seed_specs((center, height, 2.0 * _HWHM_PER_SIGMA * sigma_gauss), bounds)
    amplitude = ParameterSpec(value=height * (sigma.value * centre.value) ** 2, min=0.0)
    return HarmonicOscillatorBand(id=component_id, amplitude=amplitude, center=centre, sigma=sigma)


def _asym_ir_from_seed(
    component_id: str, center: float, height: float, sigma_gauss: float, bounds: PeakBounds
) -> AsymmetricBand:
    """Build a symmetric asymmetric band: ``k = 0``, the seed's ``sigma``, twice its height.

    At ``k = 0`` the band is a Gaussian of height ``amplitude / 2``.

    Args:
        component_id (str): Component id.
        center (float): Start centre.
        height (float): Start value at the centre.
        sigma_gauss (float): Gaussian width.
        bounds (PeakBounds): The bounds to set.

    Returns:
        AsymmetricBand: The component.
    """
    amplitude, centre, sigma = _seed_specs((center, 2.0 * height, sigma_gauss), bounds)
    k = ParameterSpec(value=0.0)
    return AsymmetricBand(id=component_id, amplitude=amplitude, center=centre, sigma=sigma, k=k)


type SeedBuilder = Callable[[str, float, float, float, PeakBounds], SeededPeak]
"""Builds a peak from a component id, centre, height, Gaussian width and bounds."""

PEAK_SEED_BUILDERS: Final[Mapping[PeakKind, SeedBuilder]] = MappingProxyType(
    {
        "gaussian": _gaussian_from_seed,
        "lorentzian": _lorentzian_from_seed,
        "pseudo_voigt": _pseudo_voigt_from_seed,
        "true_voigt": _true_voigt_from_seed,
        "pearson7": _pearson7_from_seed,
        "split_pearson7": _split_pearson7_from_seed,
        "moffat": _moffat_from_seed,
        "students_t": _students_t_from_seed,
        "log_normal": _log_normal_from_seed,
        "split_gaussian": _split_gaussian_from_seed,
        "skewed_gaussian": _skewed_gaussian_from_seed,
        "exp_gaussian": _exp_gaussian_from_seed,
        "fano": _fano_from_seed,
        "breit_wigner": _breit_wigner_from_seed,
        "doniach_sunjic": _doniach_sunjic_from_seed,
        "harmonic_ir": _harmonic_ir_from_seed,
        "asym_ir": _asym_ir_from_seed,
    }
)
"""One builder for every peak kernel of `spectrafit.model.components` that is not an edge."""


def from_gaussian_seed(  # noqa: PLR0913  # the seed is five numbers and a kind; all are keyword-only
    kind: PeakKind,
    *,
    component_id: str,
    center: float,
    height: float,
    sigma_gauss: float,
    bounds: PeakBounds | None = None,
) -> SeededPeak:
    """Build a peak component of any seedable kernel from a Gaussian seed.

    The value of the peak at its centre is the height: for the height-normalised kinds that is
    the amplitude, which is what spectrafit-core's Gaussian and Lorentzian evaluate to at their
    centre; the other kinds set their scale so (an exponentially modified Gaussian, whose
    amplitude is an area, takes the seed's area; see each builder). A Lorentzian's ``sigma`` is
    its half width at half maximum, taken to have the FWHM of the Gaussian; each kind's builder
    says how it matches the seed. The amplitude is bounded at 0 from below; the centre and width
    get the bounds given, and their start values are clipped into them.

    Args:
        kind (PeakKind): The kernel, a key of `PEAK_SEED_BUILDERS`.
        component_id (str): Component id, matching the id pattern of the model.
        center (float): Start centre.
        height (float): Start amplitude, positive.
        sigma_gauss (float): Gaussian width, positive.
        bounds (PeakBounds | None): Bounds of the centre and width; None leaves them open.

    Returns:
        SeededPeak: The component, of the class of ``kind``.

    Raises:
        SeedError: If the kind has no builder (an edge, or a kernel without one), or the height
            or width is not positive and finite, or the centre is not finite (or, for a
            log-normal, not positive).

    Examples:
        >>> peak = from_gaussian_seed(
        ...     "lorentzian", component_id="p", center=2.0, height=5.0, sigma_gauss=0.5
        ... )
        >>> (peak.kind, peak.amplitude.value, round(peak.sigma.value, 3))
        ('lorentzian', 5.0, 0.589)
    """
    builder = PEAK_SEED_BUILDERS.get(kind)
    if builder is None:
        known = ", ".join(sorted(PEAK_SEED_BUILDERS))
        problem = f"there is no Gaussian-seed builder for the kind {kind!r}"
        raise SeedError(problem, f"use one of {known}; an edge is seeded by step_start")
    if not (
        math.isfinite(center)
        and math.isfinite(height)
        and height > 0.0
        and math.isfinite(sigma_gauss)
        and sigma_gauss > 0.0
    ):
        problem = "the seed needs a finite centre and a positive, finite height and width"
        raise SeedError(problem, "pass the height and width of a peak found in the data")
    return builder(component_id, center, height, sigma_gauss, bounds or PeakBounds())


def unmasked_xy(data: FitData) -> tuple[Vector, Vector]:
    """Give the axis and values of the points a fit uses: the masked indices left out.

    Seeding knows no mask, so a caller that seeds a `FitData` passes these; an index of a
    `PeakStart` then refers to the points kept.

    Args:
        data (FitData): The spectrum.

    Returns:
        tuple[Vector, Vector]: ``x`` and ``y`` without the masked points.
    """
    keep = np.ones(len(data.x), dtype=np.bool_)
    keep[list(data.masked)] = False
    return np.asarray(data.x, dtype=np.float64)[keep], np.asarray(data.y, dtype=np.float64)[keep]


def apply_patches(model: FitModel | None, patches: Sequence[SpecPatch]) -> FitModel:
    """Apply spec patches in order.

    Args:
        model (FitModel | None): The model to edit; None starts from no components.
        patches (Sequence[SpecPatch]): The patches. A `SetStart` may change the value only: its
            bounds and vary flag must equal the parameter's, and the parameter must vary.

    Returns:
        FitModel: The edited model; ``model`` itself if there are no patches.

    Raises:
        SeedError: If a patch names an unknown component or parameter, a `SetStart` changes a
            bound or the vary flag or targets a fixed parameter, an `AddPeak` repeats an id, or
            the result has no component.
    """
    components: list[ComponentModel] = list(model.components) if model is not None else []
    for patch in patches:
        if isinstance(patch, SetStart):
            _set_start(components, patch)
        else:
            if any(component.id == patch.peak.id for component in components):
                problem = f"the model already has a component {patch.peak.id}"
                raise SeedError(problem, "give the added peak an id the model does not have")
            components.append(patch.peak)
    if not components:
        problem = "the patches leave no component"
        raise SeedError(problem, "add a peak, or pass a model")
    ties = () if model is None else model.ties
    return (
        model
        if model is not None and not patches
        else FitModel(components=tuple(components), ties=ties)
    )


def _set_start(components: list[ComponentModel], patch: SetStart) -> None:
    """Apply one `SetStart` to a list of components, in place.

    Args:
        components (list[ComponentModel]): The components.
        patch (SetStart): The patch.

    Raises:
        SeedError: If the component or parameter is unknown, the parameter is fixed, or the
            patch changes a bound or the vary flag.
    """
    position = next((i for i, c in enumerate(components) if c.id == patch.component), None)
    if position is None:
        problem = f"the model has no component {patch.component}"
        raise SeedError(problem, "use a component id of the model")
    component = components[position]
    current = dict(component_parameters(component)).get(patch.parameter)
    if current is None:
        problem = f"component {patch.component} has no parameter {patch.parameter}"
        raise SeedError(
            problem, "use one of " + ", ".join(n for n, _ in component_parameters(component))
        )
    if not current.vary:
        problem = f"parameter {patch.parameter} of {patch.component} is fixed"
        raise SeedError(problem, "leave a fixed parameter as it is")
    if (patch.spec.min, patch.spec.max, patch.spec.vary) != (
        current.min,
        current.max,
        current.vary,
    ):
        name = qualified(component, patch.parameter)
        problem = f"the patch for {name} changes a bound or the vary flag"
        raise SeedError(problem, "patch the start value only: keep min, max and vary")
    components[position] = component.model_copy(update={patch.parameter: patch.spec})
