r"""Imaging correction of a planar detector: the energy calibration of its pixels.

A flat detector behind a curved grating or crystal sees equal pixels as unequal energy steps. The
imaging correction finds the energy of each pixel from spectra at several incident energies: well
above the edge the elastic line lies at the incident energy :math:`E_i`, so its pixel :math:`p_i`
moves with it. `calibrate_detector` finds that line, fits its centre where a
spectrum shows it, and fits

.. math:: E(p) = c_0 + c_1 (p - p_0) + c_2 (p - p_0)^2

to the pairs, a straight line (``order=1``) or with the second order. `calibrated_spectrum` puts a
spectrum on the result, and `loss_axis_sigma` gives the error of an energy loss, in which the
common error of :math:`c_0` cancels.

**The line that moves.** A fluorescence line stays in its pixel whatever the incident energy is,
and it is often the strongest line. A peak that keeps its place over half the range of incident
energies is therefore taken out first. Among the rest, every small set of peaks from different
spectra proposes a curve, and the curve that most spectra agree with wins. If a second line moves
in parallel (an energy loss has a constant distance from the elastic line), the one at the higher
emitted energy is the elastic line, and a warning says that there was a choice. This holds also if
fewer spectra show it, down to ``order + 2`` energies; a peak further up that belongs to no such
line gives a warning of its own (``line_above``). An elastic line that lies on a fixed line is left
out, since that line pulls its centre. If no spectrum shows a peak above a loss line, or only
where it runs into a fixed line, the data cannot tell that loss line from the elastic one.

**Uncertainty.** Each pair has the variance
:math:`\sigma_{E,i}^2 + (E'(p_i)\,\sigma_{p,i})^2`; the fit repeats until the slope in it stands
still. If the scatter is larger than that, the covariance grows by :math:`\chi^2/\nu`; it never
shrinks. An error common to all incident energies (the calibration of the monochromator) is not
visible here and is not in the covariance.

**Limits.** The calibration holds between the outermost lines it rests on. Points outside are
masked by default. At least ``order + 2`` different energies are needed, since fewer leave no
check of the curve. Straightening curved or tilted lines in the camera image itself is another
step and is not done here.
"""

import itertools
import math
from collections.abc import Sequence
from typing import Final, Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

from spectrafit.errors import shorten
from spectrafit.fitting.seed import PeakFinding, PeakStart
from spectrafit.modules.loss_axis import (
    WINDOW_WIDTHS,
    AxisError,
    Finite,
    LineBackground,
    LossSpectrum,
    SignalDocument,
    Vector,
    chi2_is_excessive,
    default_half_window,
    fit_line,
    line_candidates,
    on_new_axis,
    operation_from,
)
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import ContentHash, content_hash
from spectrafit.project.tiers import PreparedSignal, masked_of
from spectrafit.reading.detector_spectrum import INCIDENT_ENERGY, PIXEL_UNIT

type AxisWarningKind = Literal[
    "few_energies",
    "spectra_left_out",
    "excess_scatter",
    "curvature",
    "several_moving_lines",
    "line_above",
    "outside_range",
    "spectra_without_sigma",
]
type RejectedReason = Literal["no_line", "off_curve", "blended", "fit_failed"]

_PERSISTS: Final = 0.5  # share of the energy range over which a fixed line keeps its pixel
_MIN_TRAVEL: Final = 4.0  # tolerances the elastic line must move in all
_MAX_PEAKS: Final = 6  # peaks per spectrum that may propose a curve
_MAX_PIVOTS: Final = 12  # spectra whose peaks propose curves
_GROUP_WIDTH: Final = 2.0  # tolerances a parallel line may stray from a constant distance
_FEW_DOF: Final = 3  # below, the scatter is hardly tested
_CURVATURE_SIGMAS: Final = 3.0
_ITERATIONS: Final = 20
_CHUNK: Final = 4096
_HALF: Final = 0.5


class AxisWarning(BaseModel):
    """A typed warning about a calibration or its use.

    Attributes:
        kind (AxisWarningKind): What is wrong.
        message (str): One sentence for the report.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: AxisWarningKind
    message: str = Field(min_length=1)


class AxisPolynomial(BaseModel):
    r"""The energy of a pixel as a polynomial of first or second order, with its covariance.

    Attributes:
        origin (Finite): The pixel :math:`p_0` the polynomial is written about.
        coefficients (tuple[Finite, ...]): :math:`c_0, c_1` and, for second order, :math:`c_2`.
        covariance (tuple[tuple[Finite, ...], ...]): Of the coefficients, symmetric.

    Examples:
        >>> line = AxisPolynomial(
        ...     origin=100.0, coefficients=(500.0, 0.5), covariance=((0.01, 0.0), (0.0, 1e-4))
        ... )
        >>> line.energy(np.array([100.0, 110.0])).tolist()
        [500.0, 505.0]
        >>> line.about(0.0).coefficients
        (450.0, 0.5)
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    origin: Finite
    coefficients: tuple[Finite, ...] = Field(min_length=2, max_length=3)
    covariance: tuple[tuple[Finite, ...], ...]

    @model_validator(mode="after")
    def _is_covariance(self) -> Self:
        """Require a covariance of the right shape and a slope or curvature.

        Returns:
            Self: The unchanged polynomial.

        Raises:
            ValueError: If the covariance does not fit the coefficients, is not symmetric or has
                a negative eigenvalue beyond rounding, or the energy does not depend on the pixel.
        """
        size = len(self.coefficients)
        if len(self.covariance) != size or any(len(row) != size for row in self.covariance):
            message = f"the covariance of {size} coefficients is {size} by {size}"
            raise ValueError(message)
        matrix = np.array(self.covariance)
        deviations = np.sqrt(np.abs(np.diag(matrix)))
        scale = np.where(deviations > 0.0, deviations, 1.0)
        correlation = matrix / np.outer(scale, scale)
        if (
            not np.allclose(correlation, correlation.T, rtol=0.0, atol=1e-9)
            or np.linalg.eigvalsh(correlation)[0] < -1e-9  # noqa: PLR2004  # rounding of the inverse
        ):
            message = "the covariance is not symmetric and positive semi-definite"
            raise ValueError(message)
        if not any(self.coefficients[1:]):
            message = "the energy does not depend on the pixel"
            raise ValueError(message)
        return self

    def _powers(self, pixels: Vector) -> Vector:
        return np.vander(pixels - self.origin, len(self.coefficients), increasing=True)

    def energy(self, pixels: Vector) -> Vector:
        """Give the energy of pixels.

        Args:
            pixels (Vector): The pixels.

        Returns:
            Vector: One energy per pixel.
        """
        return self._powers(pixels) @ np.array(self.coefficients)

    def slope(self, pixels: Vector) -> Vector:
        """Give the dispersion, the energy step per pixel.

        Args:
            pixels (Vector): The pixels.

        Returns:
            Vector: One signed step per pixel.
        """
        factors = np.arange(1, len(self.coefficients)) * np.array(self.coefficients[1:])
        return self._powers(pixels)[:, :-1] @ factors

    def sigma(self, pixels: Vector, reference: float | None = None) -> Vector:
        """Give the standard uncertainty of energies, or of their distance from one pixel.

        The errors of neighbouring pixels are almost the same, so the error of a distance is much
        smaller than that of an energy.

        Args:
            pixels (Vector): The pixels.
            reference (float | None): The pixel the distances are measured from; None for the
                energies themselves.

        Returns:
            Vector: One uncertainty per pixel; 0 at the reference.
        """
        rows = self._powers(pixels)
        if reference is not None:
            rows = rows - self._powers(np.array([reference]))
        variance = np.einsum("ij,jk,ik->i", rows, np.array(self.covariance), rows)
        return np.sqrt(np.maximum(variance, 0.0))

    def pixel(self, energies: Vector) -> Vector:
        """Give the pixel of energies, on the branch of the curve that holds the origin.

        Args:
            energies (Vector): The energies.

        Returns:
            Vector: One pixel per energy.

        Raises:
            AxisError: If the curve never reaches an energy or is flat at the origin.
        """
        constant, linear, *rest = self.coefficients
        quadratic = rest[0] if rest else 0.0
        distance = energies - constant
        root = linear * linear + 4.0 * quadratic * distance
        if linear == 0.0 or (root < 0.0).any():
            problem = "the calibration does not reach every energy"
            raise AxisError(problem, "stay within the calibrated range of pixels")
        shift = 2.0 * distance / (linear + math.copysign(1.0, linear) * np.sqrt(root))
        return self.origin + shift

    def about(self, origin: float) -> "AxisPolynomial":
        """Write the same polynomial about another pixel, for example pixel 0.

        Args:
            origin (float): The new pixel.

        Returns:
            'AxisPolynomial': The same curve with the same uncertainty.
        """
        size, shift = len(self.coefficients), origin - self.origin
        change = np.array(
            [
                [math.comb(k, j) * shift ** (k - j) if k >= j else 0.0 for k in range(size)]
                for j in range(size)
            ]
        )
        return AxisPolynomial(
            origin=origin,
            coefficients=tuple((change @ np.array(self.coefficients)).tolist()),
            covariance=_symmetric(change @ np.array(self.covariance) @ change.T),
        )

    def rises_or_falls(self, lower: float, upper: float) -> bool:
        """Tell whether the energy is strictly monotonic between two pixels.

        Args:
            lower (float): One pixel.
            upper (float): The other.

        Returns:
            bool: True if the slope has one sign at both ends.
        """
        ends = self.slope(np.array([lower, upper]))
        return bool(ends[0] * ends[1] > 0.0)


def _symmetric(matrix: Vector) -> tuple[tuple[float, ...], ...]:
    # the mean with the transpose, so that rounding leaves no asymmetry
    size = len(matrix)
    return tuple(
        tuple(_HALF * float(matrix[i, j] + matrix[j, i]) for j in range(size)) for i in range(size)
    )


class CalibrationLine(BaseModel):
    """The elastic line of one spectrum of a calibration.

    Attributes:
        source (ContentHash): Content id of the spectrum.
        incident_energy (Finite): Its incident energy.
        energy_sigma (float): Standard uncertainty of that energy; 0 if none was given.
        pixel (Finite): Centre of the line.
        pixel_sigma (PositiveFloat): Its standard uncertainty.
        residual (Finite): Incident energy minus calibrated energy.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: ContentHash
    incident_energy: Finite
    energy_sigma: float = Field(ge=0.0, allow_inf_nan=False)
    pixel: Finite
    pixel_sigma: PositiveFloat = Field(allow_inf_nan=False)
    residual: Finite


class RejectedSpectrum(BaseModel):
    """A spectrum the calibration does not rest on.

    Attributes:
        source (ContentHash): Content id of the spectrum.
        incident_energy (Finite): Its incident energy.
        reason (RejectedReason): ``no_line``: no peak but fixed ones; ``off_curve``: no peak
            where the moving line should be; ``blended``: a fixed line or another peak in the
            fit window; ``fit_failed``: no line or no uncertainty from the fit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: ContentHash
    incident_energy: Finite
    reason: RejectedReason


class DetectorCalibration(BaseModel):
    """The energy axis of a planar detector and what it rests on.

    Attributes:
        curve (AxisPolynomial): Energy by pixel, about a pixel amid the lines.
        energy_unit (str): Unit of the energies.
        pixel_min (Finite): Lowest pixel of a line used; the calibration holds from here,
        pixel_max (Finite): to here.
        lines (tuple[CalibrationLine, ...]): The lines used, by ascending incident energy.
        rejected (tuple[RejectedSpectrum, ...]): The other spectra, in the same order.
        fixed_lines (tuple[Finite, ...]): Pixels of the lines that do not move.
        chi2 (float): Weighted sum of squared residuals.
        dof (int): Lines minus coefficients, at least 1.
        scatter (float): Standard deviation of the residuals in the energy unit.
        warnings (tuple[AxisWarning, ...]): What limits the calibration.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    curve: AxisPolynomial
    energy_unit: str = Field(min_length=1)
    pixel_min: Finite
    pixel_max: Finite
    lines: tuple[CalibrationLine, ...] = Field(min_length=3)
    rejected: tuple[RejectedSpectrum, ...] = ()
    fixed_lines: tuple[Finite, ...] = ()
    chi2: float = Field(ge=0.0, allow_inf_nan=False)
    dof: int = Field(ge=1)
    scatter: float = Field(ge=0.0, allow_inf_nan=False)
    warnings: tuple[AxisWarning, ...] = ()

    @model_validator(mode="after")
    def _one_direction(self) -> Self:
        """Require a range in which every energy belongs to one pixel.

        Returns:
            Self: The unchanged calibration.

        Raises:
            ValueError: If the range is empty or the curve turns in it.
        """
        if not self.pixel_min < self.pixel_max:
            message = "pixel_min lies below pixel_max"
            raise ValueError(message)
        if not self.curve.rises_or_falls(self.pixel_min, self.pixel_max):
            message = "the curve turns within the calibrated range"
            raise ValueError(message)
        return self


class CalibrationOptions(BaseModel):
    """How a detector is calibrated; lengths are in pixels.

    Attributes:
        order (Literal[1, 2]): Straight line, or with the second order.
        condition (str): Name of the condition that holds the incident energy.
        tolerance (PositiveFloat | None): How far a peak may lie from the curve to be its line;
            None takes half the Gaussian width of the peak, at least one pixel.
        half_window (PositiveFloat | None): Half the width of the window each line is fitted in;
            None takes four widths of the line as found.
        background (LineBackground): What is fitted under the line.
        finding (PeakFinding): The peak finder; its threshold is in units of the noise.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    order: Literal[1, 2] = 1
    condition: str = Field(default=INCIDENT_ENERGY, min_length=1)
    tolerance: PositiveFloat | None = Field(default=None, allow_inf_nan=False)
    half_window: PositiveFloat | None = Field(default=None, allow_inf_nan=False)
    background: LineBackground = "linear"
    finding: PeakFinding = PeakFinding()


class _Peak(BaseModel):
    """A peak of one spectrum that may be the elastic line.

    Attributes:
        spectrum (int): Position of its spectrum in ascending incident energy.
        energy (float): The incident energy.
        start (PeakStart): Centre, height and width.
        tolerance (float): How far it may lie from a curve, in pixels.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    spectrum: int
    energy: float
    start: PeakStart
    tolerance: float


class CalibratedSpectrum(BaseModel):
    """A detector spectrum on its energy axis.

    Attributes:
        signal (PreparedSignal): The spectrum, energy ascending; counts stay per pixel.
        axis_sigma (tuple[Finite, ...]): Standard uncertainty of each energy, from the covariance
            of the calibration. The errors of all points are correlated, almost completely.
        warnings (tuple[AxisWarning, ...]): Those of the calibration, then those of this use.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    signal: PreparedSignal
    axis_sigma: tuple[Finite, ...]
    warnings: tuple[AxisWarning, ...] = ()


def _incident_energy(signal: SignalDocument, name: str) -> Condition:
    """Give the condition that holds the incident energy of a detector spectrum.

    Args:
        signal (SignalDocument): The spectrum.
        name (str): Name of the condition.

    Returns:
        Condition: The energy.

    Raises:
        AxisError: If the axis is not in pixels or the condition is missing.
    """
    if signal.axis_unit != PIXEL_UNIT:
        problem = f"a detector is calibrated in pixels, not in {shorten(signal.axis_unit)}"
        raise AxisError(problem, "read the spectra with axis_unit pixel")
    for condition in signal.conditions:
        if condition.name == name:
            return condition
    problem = f"a spectrum has no condition {shorten(name)}, so its incident energy is unknown"
    raise AxisError(problem, "give the incident energy of every spectrum when it is read")


def _sorted_input(
    spectra: Sequence[SignalDocument], options: CalibrationOptions
) -> tuple[tuple[SignalDocument, ...], tuple[Condition, ...], tuple[str, ...]]:
    """Check the spectra of a calibration and order them by incident energy.

    Args:
        spectra (Sequence[SignalDocument]): The spectra.
        options (CalibrationOptions): The order and the name of the condition.

    Returns:
        tuple[tuple[SignalDocument, ...], tuple[Condition, ...], tuple[str, ...]]: The spectra,
            their energies and their content ids.

    Raises:
        AxisError: If there are too few different energies, two units, or a spectrum twice.
    """
    pairs = [(_incident_energy(signal, options.condition), signal) for signal in spectra]
    pairs.sort(key=lambda pair: pair[0].value)
    energies = tuple(energy for energy, _ in pairs)
    _require_energies(len({energy.value for energy in energies}), options.order)
    if len({energy.unit for energy in energies}) > 1:
        problem = "the incident energies have different units"
        raise AxisError(problem, "give all incident energies in one unit")
    ids = tuple(content_hash(signal) for _, signal in pairs)
    if len(set(ids)) < len(ids):
        problem = "one spectrum is given twice"
        raise AxisError(problem, "give each spectrum once")
    return tuple(signal for _, signal in pairs), energies, ids


def _require_energies(found: int, order: int) -> None:
    """Refuse too few different incident energies.

    Args:
        found (int): How many there are.
        order (int): Order of the curve.

    Raises:
        AxisError: If fewer than ``order + 2``, which leave no check of the curve.
    """
    if found < order + 2:
        problem = (
            f"a moving line at {found} different incident energies is too few for order {order}, "
            f"which needs {order + 2}"
        )
        raise AxisError(problem, "add spectra well above the edge at other incident energies")


def _split_fixed(peaks: Sequence[_Peak]) -> tuple[tuple[_Peak, ...], tuple[_Peak, ...]]:
    """Separate the peaks that keep their pixel while the incident energy changes.

    A peak is fixed if spectra with a peak in the same place span half the range of incident
    energies. Counting spectra instead would take repeats at one energy for a fixed line.

    Args:
        peaks (Sequence[_Peak]): All peaks.

    Returns:
        tuple[tuple[_Peak, ...], tuple[_Peak, ...]]: The moving and the fixed ones.
    """
    if not peaks:
        return (), ()
    place = np.array([p.start.center for p in peaks])
    energy = np.array([p.energy for p in peaks])
    near = np.abs(place[:, None] - place) <= np.array([p.tolerance for p in peaks])[:, None]
    span = np.where(near, energy, -np.inf).max(1) - np.where(near, energy, np.inf).min(1)
    fixed = span >= _PERSISTS * np.ptp(energy)
    return (
        tuple(p for p, still in zip(peaks, fixed, strict=True) if not still),
        tuple(p for p, still in zip(peaks, fixed, strict=True) if still),
    )


def _strongest(peaks: Sequence[_Peak]) -> tuple[_Peak, ...]:
    """Keep the most prominent peaks of each spectrum.

    Args:
        peaks (Sequence[_Peak]): The peaks, by spectrum.

    Returns:
        tuple[_Peak, ...]: At most `_MAX_PEAKS` of each spectrum.
    """
    kept: list[_Peak] = []
    for _, group in itertools.groupby(peaks, key=lambda p: p.spectrum):
        kept.extend(sorted(group, key=lambda p: -p.start.prominence)[:_MAX_PEAKS])
    return tuple(kept)


def _proposals(peaks: Sequence[_Peak], order: int, origin: float) -> Vector:
    """Give the curves through every ``order + 1`` peaks of different spectra.

    At most `_MAX_PIVOTS` spectra, spread over the energies, propose curves.

    Args:
        peaks (Sequence[_Peak]): The moving peaks.
        order (int): Order of the curve.
        origin (float): Pixel the curves are written about.

    Returns:
        Vector: One row of coefficients per curve.
    """
    spectra = sorted({p.spectrum for p in peaks})
    # whole numbers nearest to equal steps from the first to the last spectrum
    steps = _MAX_PIVOTS - 1
    pivots = {
        spectra[(2 * i * (len(spectra) - 1) + steps) // (2 * steps)] for i in range(_MAX_PIVOTS)
    }
    usable = [p for p in peaks if p.spectrum in pivots]
    sets = [
        chosen
        for chosen in itertools.combinations(usable, order + 1)
        if len({p.energy for p in chosen}) == order + 1
        and all(
            abs(a.start.center - b.start.center) > max(a.tolerance, b.tolerance)
            for a, b in itertools.combinations(chosen, 2)
        )
    ]
    if not sets:
        return np.empty((0, order + 1))
    pixels = np.array([[p.start.center - origin for p in chosen] for chosen in sets])
    energies = np.array([[p.energy for p in chosen] for chosen in sets])
    design = pixels[:, :, None] ** np.arange(order + 1)
    return np.linalg.solve(design, energies[:, :, None])[:, :, 0]


def _best_curve(
    peaks: Sequence[_Peak], order: int, origin: float
) -> tuple[Vector, tuple[_Peak, ...]] | None:
    """Find the curve that the peaks of most spectra lie on.

    A spectrum counts by its peak nearest to the curve: one minus the squared distance over the
    squared tolerance, or nothing beyond the tolerance. Between curves that as many spectra
    support, the one they lie closer to wins. A curve must be monotonic over its peaks and move by
    four tolerances at least.

    Args:
        peaks (Sequence[_Peak]): The moving peaks.
        order (int): Order of the curve.
        origin (float): Pixel the curves are written about.

    Returns:
        tuple[Vector, tuple[_Peak, ...]] | None: Coefficients and one peak per spectrum, or None
            if no curve has ``order + 2`` spectra at different energies.
    """
    curves = _proposals(peaks, order, origin)
    place = np.array([p.start.center - origin for p in peaks])
    energy = np.array([p.energy for p in peaks])
    tolerance = np.array([p.tolerance for p in peaks])
    spectra, member = np.unique([p.spectrum for p in peaks], return_inverse=True)
    powers = place[:, None] ** np.arange(order + 1)
    slopes = powers[:, :-1] * np.arange(1, order + 1)
    best: tuple[float, Vector, tuple[_Peak, ...]] | None = None
    for first in range(0, len(curves), _CHUNK):
        chunk = curves[first : first + _CHUNK]
        steps = np.abs(chunk[:, 1:] @ slopes.T)
        misses = np.abs(energy - chunk @ powers.T)
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.nan_to_num(misses / (steps * tolerance), nan=np.inf, posinf=np.inf)
        gain = np.maximum(1.0 - share**2, 0.0)
        totals = np.sum([gain[:, member == k].max(1) for k in range(spectra.size)], axis=0)
        for row in np.argsort(-totals, kind="stable"):
            if best is not None and totals[row] <= best[0]:
                break
            chosen = _supporters(peaks, gain[row], member, spectra.size)
            if _is_a_track(chosen, chunk[row], order, origin):
                best = (float(totals[row]), chunk[row], chosen)
                break
    return None if best is None else best[1:]


def _supporters(
    peaks: Sequence[_Peak], gain: Vector, member: np.ndarray, count: int
) -> tuple[_Peak, ...]:
    """Give the peak of each spectrum that lies closest to a curve, within its tolerance.

    Args:
        peaks (Sequence[_Peak]): The peaks.
        gain (Vector): What each adds to the score of the curve; 0 beyond the tolerance.
        member (np.ndarray): Number of the spectrum of each peak.
        count (int): How many spectra there are.

    Returns:
        tuple[_Peak, ...]: At most one per spectrum, in their order.
    """
    chosen: list[_Peak] = []
    for spectrum in range(count):
        own = np.flatnonzero(member == spectrum)
        top = own[np.argmax(gain[own])]
        if gain[top] > 0.0:
            chosen.append(peaks[top])
    return tuple(chosen)


def _travels(peaks: Sequence[_Peak]) -> bool:
    """Tell whether peaks lie apart, not in one place.

    Args:
        peaks (Sequence[_Peak]): The peaks.

    Returns:
        bool: True from four of their median tolerances on.
    """
    width = float(np.ptp([p.start.center for p in peaks]))
    return width >= _MIN_TRAVEL * float(np.median([p.tolerance for p in peaks]))


def _is_a_track(chosen: Sequence[_Peak], curve: Vector, order: int, origin: float) -> bool:
    """Tell whether the peaks on a curve are a line that moves with the incident energy.

    Args:
        chosen (Sequence[_Peak]): The peaks on it.
        curve (Vector): Its coefficients.
        order (int): Order of the curve.
        origin (float): Pixel it is written about.

    Returns:
        bool: True for ``order + 2`` energies, four tolerances of travel and one direction.
    """
    if len({p.energy for p in chosen}) < order + 2:
        return False
    if not _travels(chosen):
        return False
    places = np.array([p.start.center for p in chosen])
    ends = np.array([places.min(), places.max()]) - origin
    slopes = curve[1] + (2.0 * curve[2] * ends if order > 1 else 0.0 * ends)
    return bool(slopes[0] * slopes[1] > 0.0)


class _Moving(BaseModel):
    """What the search among the moving peaks found.

    Attributes:
        track (tuple[_Peak, ...]): The elastic line, one peak per spectrum that shows it.
        parallel (tuple[tuple[_Peak, ...], ...]): The other lines that move in parallel.
        above (tuple[_Peak, ...]): Peaks at higher emitted energy than the elastic line that
            belong to no line.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    track: tuple[_Peak, ...]
    parallel: tuple[tuple[_Peak, ...], ...] = ()
    above: tuple[_Peak, ...] = ()


def _moving_line(peaks: Sequence[_Peak], order: int) -> _Moving | None:
    """Find the elastic line among the moving peaks.

    The curve most spectra agree with need not be the elastic line: a loss line may show in more
    spectra. Every line at a constant distance from it with ``order + 2`` energies is therefore a
    candidate, however few spectra show it, and the one at the highest emitted energy is the
    elastic line. Peaks still further up, too few for a curve, are reported.

    Args:
        peaks (Sequence[_Peak]): The moving peaks.
        order (int): Order of the curve.

    Returns:
        _Moving | None: The elastic line and what moves with it; None if nothing moves.
    """
    if not peaks:
        return None
    origin = float(np.mean([p.start.center for p in peaks]))
    found = _best_curve(_strongest(peaks), order, origin)
    if found is None:
        return None
    first = found[1]
    left = [p for p in peaks if p not in first]
    distance, reach = _distances(left, first, order, origin)
    groups = _parallel_groups(left, distance, reach, order + 2)
    lines = [(0.0, first)]
    lines += [(float(np.median(distance[g])), tuple(left[j] for j in g)) for g in groups]
    top, track = max(lines, key=lambda each: each[0])
    on_a_line = {j for group in groups for j in group}
    beyond = np.flatnonzero(distance > top + reach)
    return _Moving(
        track=track,
        parallel=tuple(line for _, line in lines if line is not track),
        above=tuple(left[j] for j in beyond if j not in on_a_line),
    )


def _distances(
    peaks: Sequence[_Peak], line: Sequence[_Peak], order: int, origin: float
) -> tuple[Vector, Vector]:
    """Give the energy distance of peaks from a moving line.

    Args:
        peaks (Sequence[_Peak]): The peaks.
        line (Sequence[_Peak]): The peaks of the line, which give its curve.
        order (int): Order of the curve.
        origin (float): Pixel the curve is written about.

    Returns:
        tuple[Vector, Vector]: Emitted minus incident energy of each peak on the curve, so a loss
            is negative, and how far that may stray for peaks of one line.
    """
    powers = (np.array([p.start.center for p in line]) - origin)[:, None] ** np.arange(order + 1)
    curve = np.linalg.lstsq(powers, np.array([p.energy for p in line]), rcond=None)[0]
    place = (np.array([p.start.center for p in peaks]) - origin)[:, None] ** np.arange(order + 1)
    steps = np.abs(place[:, :-1] @ (np.arange(1, order + 1) * curve[1:]))
    distance = place @ curve - np.array([p.energy for p in peaks])
    return distance, _GROUP_WIDTH * steps * np.array([p.tolerance for p in peaks])


def _parallel_groups(
    peaks: Sequence[_Peak], distance: Vector, reach: Vector, least: int
) -> list[list[int]]:
    """Group the peaks that keep one energy distance from a moving line, the largest group first.

    Args:
        peaks (Sequence[_Peak]): The peaks.
        distance (Vector): Their energy distances.
        reach (Vector): How far the distance of another peak of the same line may be off.
        least (int): Different incident energies a group needs.

    Returns:
        list[list[int]]: Numbers of the peaks of each line that travels, one per spectrum.
    """
    energies, member = np.unique([p.energy for p in peaks], return_inverse=True)
    shows = np.eye(energies.size)[member]
    near = np.abs(distance - distance[:, None]) <= reach[:, None]
    groups: list[list[int]] = []
    while near.any():
        sizes = np.count_nonzero(near @ shows, axis=1)
        seed = int(np.argmax(sizes))
        if sizes[seed] < least:
            break
        members = np.flatnonzero(near[seed])
        near[:, members] = False
        near[members] = False
        off = np.abs(distance - float(np.median(distance[members])))
        far_first = members[np.argsort(-off[members], kind="stable")].tolist()
        nearest = {peaks[j].spectrum: j for j in far_first}
        group = sorted(nearest.values())
        if _travels([peaks[j] for j in group]):
            groups.append(group)
    return groups


def _fit_curve(
    pixels: Vector, energies: Vector, pixel_sigma: Vector, energy_sigma: Vector, order: int
) -> tuple[AxisPolynomial, float]:
    """Fit the energies to the pixels with errors in both.

    Args:
        pixels (Vector): Centres of the lines.
        energies (Vector): Incident energies.
        pixel_sigma (Vector): Their uncertainties, positive.
        energy_sigma (Vector): Those of the energies, 0 allowed.
        order (int): Order of the curve.

    Returns:
        tuple[AxisPolynomial, float]: The curve about the mean pixel, its covariance scaled up
            by the reduced chi-squared where that is above 1, and the chi-squared.

    Raises:
        AxisError: If the curve turns at a line, so that a weight has no meaning.
    """
    origin = float(np.mean(pixels))
    length = 0.5 * float(np.ptp(pixels))
    design = ((pixels - origin) / length)[:, None] ** np.arange(order + 1)
    slopes = design[:, :-1] * np.arange(1, order + 1)
    solution = np.linalg.lstsq(design, energies, rcond=None)[0]
    for _ in range(_ITERATIONS):
        spread = np.hypot(energy_sigma, slopes @ solution[1:] / length * pixel_sigma)
        if not (spread > 0.0).all():
            problem = "the curve is flat at one of its lines"
            raise AxisError(problem, "use order 1 or spectra on one side of the turn")
        weighted = design / spread[:, None]
        previous = solution
        solution = np.linalg.lstsq(weighted, energies / spread, rcond=None)[0]
        if np.allclose(solution, previous, rtol=1e-13, atol=0.0):
            break
    chi2 = float(np.sum(((energies - design @ solution) / spread) ** 2))
    factor = max(chi2 / (pixels.size - order - 1), 1.0) if pixels.size > order + 1 else 1.0
    units = length ** -np.arange(order + 1, dtype=np.float64)
    covariance = np.linalg.inv(weighted.T @ weighted) * np.outer(units, units) * factor
    curve = AxisPolynomial(
        origin=origin,
        coefficients=tuple((solution * units).tolist()),
        covariance=_symmetric(covariance),
    )
    return curve, chi2


def _elastic_lines(
    spectra: Sequence[SignalDocument],
    peaks: Sequence[_Peak],
    fixed: Sequence[_Peak],
    track: Sequence[_Peak],
    options: CalibrationOptions,
) -> tuple[list[tuple[int, float, float]], list[tuple[int, RejectedReason]]]:
    """Fit the elastic line of each spectrum, or say why it is left out.

    Args:
        spectra (Sequence[SignalDocument]): The spectra, by incident energy.
        peaks (Sequence[_Peak]): All peaks.
        fixed (Sequence[_Peak]): Those that do not move.
        track (Sequence[_Peak]): The peak of the elastic line, for the spectra that show it.
        options (CalibrationOptions): Window and background.

    Returns:
        tuple[list[tuple[int, float, float]], list[tuple[int, RejectedReason]]]: Number of the
            spectrum with the centre and sigma of its line, and those left out with the reason.
    """
    lines: list[tuple[int, float, float]] = []
    rejected: list[tuple[int, RejectedReason]] = []
    moving = {p.spectrum for p in peaks if p not in fixed}
    on_track = {p.spectrum: p for p in track}
    for number, signal in enumerate(spectra):
        line = on_track.get(number)
        if line is None:
            rejected.append((number, "off_curve" if number in moving else "no_line"))
            continue
        beside = [p for p in peaks if p.spectrum == number and p is not line]
        found = _fitted_center(signal, line, beside, fixed, options)
        if isinstance(found, str):
            rejected.append((number, found))
        else:
            lines.append((number, *found))
    return lines, rejected


def _fitted_center(
    signal: SignalDocument,
    line: _Peak,
    beside: Sequence[_Peak],
    fixed: Sequence[_Peak],
    options: CalibrationOptions,
) -> tuple[float, float] | RejectedReason:
    """Fit the centre of one elastic line, unless another line lies in its window.

    A fixed line counts with its flank, four of its widths, since the flank of a strong line bends
    the background. It counts also where the spectrum shows no peak of its own there: under the
    elastic line it is not seen, and still pulls the centre.

    Args:
        signal (SignalDocument): The spectrum.
        line (_Peak): Its elastic line.
        beside (Sequence[_Peak]): Its other peaks.
        fixed (Sequence[_Peak]): The fixed peaks of all spectra.
        options (CalibrationOptions): Window and background.

    Returns:
        tuple[float, float] | RejectedReason: Centre and sigma, or why there is none.
    """
    step = float(np.median(np.abs(np.diff(signal.axis))))
    half = options.half_window or default_half_window(line.start, step)
    center = line.start.center
    if any(abs(p.start.center - center) < half for p in beside) or any(
        abs(p.start.center - center) < half + WINDOW_WIDTHS * p.start.sigma for p in fixed
    ):
        return "blended"
    try:
        fitted = fit_line(signal, line.start, (center - half, center + half), options.background)
    except AxisError:
        return "fit_failed"
    if fitted.center_sigma is None:
        return "fit_failed"
    return fitted.center, fitted.center_sigma


def calibrate_detector(
    spectra: Sequence[SignalDocument], options: CalibrationOptions | None = None
) -> DetectorCalibration:
    """Find the energy axis of a planar detector from elastic lines (imaging correction).

    Args:
        spectra (Sequence[SignalDocument]): Spectra over pixels, each with its incident energy as
            a condition; take them well above the edge, where fluorescence stays in its place.
        options (CalibrationOptions | None): Order and search; None for the defaults.

    Returns:
        DetectorCalibration: The curve with covariance and valid range, the lines it rests on and
            the spectra left out, with a warning for few energies, spectra left out, scatter
            beyond the uncertainties, a straight line where the data are curved, a second
            moving line, and peaks above the elastic line in a few spectra.

    Raises:
        AxisError: If a spectrum is not in pixels or has no incident energy, fewer than
            ``order + 2`` different energies are given or are left, no line moves with the
            incident energy, most spectra have their moving peak off the best curve, or the
            curve turns between its lines.
    """
    chosen = options if options is not None else CalibrationOptions()
    ordered, energies, ids = _sorted_input(spectra, chosen)
    peaks = tuple(
        _Peak(
            spectrum=number,
            energy=energy.value,
            start=start,
            tolerance=chosen.tolerance or max(_HALF * start.sigma, 1.0),
        )
        for number, (signal, energy) in enumerate(zip(ordered, energies, strict=True))
        for start in line_candidates(signal, chosen.finding)
    )
    moving, fixed = _split_fixed(peaks)
    found = _moving_line(moving, chosen.order)
    if found is None:
        problem = (
            f"no line moves with the incident energy in {chosen.order + 2} spectra or more "
            f"({len(fixed)} peaks keep their pixel)"
        )
        raise AxisError(problem, "use spectra well above the edge, further apart in energy")
    track = found.track
    lines, rejected = _elastic_lines(ordered, peaks, fixed, track, chosen)
    explained = {p.spectrum for group in found.parallel for p in group}
    astray = sum(reason == "off_curve" and n not in explained for n, reason in rejected)
    if astray > len(track):
        problem = (
            f"{astray} spectra have a moving peak off the best curve of order {chosen.order} and "
            f"only {len(track)} lie on it, so the curve is not that of the detector"
        )
        raise AxisError(problem, "use order 2 for a curved axis, or spectra further from the edge")
    used = [energies[number] for number, _, _ in lines]
    _require_energies(len({energy.value for energy in used}), chosen.order)
    arrays = (
        np.array([pixel for _, pixel, _ in lines]),
        np.array([energy.value for energy in used]),
        np.array([sigma for _, _, sigma in lines]),
        np.array([energy.sigma or 0.0 for energy in used]),
    )
    curve, chi2 = _fit_curve(*arrays, chosen.order)
    low, high = float(arrays[0].min()), float(arrays[0].max())
    if not curve.rises_or_falls(low, high):
        problem = "the curve turns between its lines, so an energy has two pixels"
        raise AxisError(problem, "use order 1, or more lines spread over the detector")
    residuals = arrays[1] - curve.energy(arrays[0])
    dof = len(lines) - chosen.order - 1
    return DetectorCalibration(
        curve=curve,
        energy_unit=used[0].unit,
        pixel_min=low,
        pixel_max=high,
        lines=tuple(
            CalibrationLine(
                source=ids[number],
                incident_energy=energy.value,
                energy_sigma=energy.sigma or 0.0,
                pixel=pixel,
                pixel_sigma=sigma,
                residual=float(residual),
            )
            for (number, pixel, sigma), energy, residual in zip(lines, used, residuals, strict=True)
        ),
        rejected=tuple(
            RejectedSpectrum(
                source=ids[number],
                incident_energy=energies[number].value,
                reason=reason,
            )
            for number, reason in rejected
        ),
        fixed_lines=_places(fixed),
        chi2=chi2,
        dof=dof,
        scatter=math.sqrt(float(residuals @ residuals) / dof),
        warnings=_calibration_warnings(
            arrays,
            chosen.order,
            chi2,
            len(rejected),
            found,
            unweighted=any(ordered[number].sigma is None for number, _, _ in lines),
        ),
    )


def _places(fixed: Sequence[_Peak]) -> tuple[float, ...]:
    """Give one pixel for each line that does not move.

    Args:
        fixed (Sequence[_Peak]): The fixed peaks of all spectra.

    Returns:
        tuple[float, ...]: The median pixel of each group of peaks closer than their tolerance.
    """
    groups: list[list[float]] = []
    for peak in sorted(fixed, key=lambda p: p.start.center):
        if groups and peak.start.center - groups[-1][-1] <= peak.tolerance:
            groups[-1].append(peak.start.center)
        else:
            groups.append([peak.start.center])
    return tuple(float(np.median(group)) for group in groups)


def _calibration_warnings(  # noqa: PLR0913  # what each warning needs, from one call
    arrays: tuple[Vector, Vector, Vector, Vector],
    order: int,
    chi2: float,
    rejected: int,
    moving: _Moving,
    *,
    unweighted: bool,
) -> tuple[AxisWarning, ...]:
    """List what limits a calibration.

    Args:
        arrays (tuple[Vector, Vector, Vector, Vector]): Pixels, energies and their sigmas.
        order (int): Order of the curve.
        chi2 (float): Its chi-squared.
        rejected (int): Spectra left out.
        moving (_Moving): The elastic line and what moves in parallel.
        unweighted (bool): A line was fitted in a spectrum without sigma.

    Returns:
        tuple[AxisWarning, ...]: The warnings.
    """
    count = arrays[0].size
    dof = count - order - 1
    found: list[AxisWarning] = []
    if dof < _FEW_DOF:
        message = (
            f"the curve rests on {count} lines, {dof} more than it has coefficients: its scatter "
            "is hardly tested and a 68 % interval needs the wider Student t factor"
        )
        found.append(AxisWarning(kind="few_energies", message=message))
    if rejected:
        message = f"{rejected} of {count + rejected} spectra were left out; see rejected"
        found.append(AxisWarning(kind="spectra_left_out", message=message))
    if chi2_is_excessive(chi2, dof):
        message = (
            f"the lines scatter more than their uncertainties explain (chi-squared {chi2:.3g} for "
            f"{dof} degrees of freedom); the covariance was scaled up to the scatter"
        )
        found.append(AxisWarning(kind="excess_scatter", message=message))
    if order == 1 and _is_curved(arrays):
        message = "the lines follow a curve, not a straight line: calibrate with order 2"
        found.append(AxisWarning(kind="curvature", message=message))
    if moving.parallel:
        message = (
            f"{len(moving.parallel) + 1} lines move with the incident energy; the one at the "
            f"highest emitted energy, seen in {len(moving.track)} spectra, was taken as the "
            "elastic one"
        )
        found.append(AxisWarning(kind="several_moving_lines", message=message))
    if moving.above:
        message = (
            f"{len({p.spectrum for p in moving.above})} spectra show a peak above the line taken "
            "as the elastic one; if that peak is the elastic line, every energy here is wrong"
        )
        found.append(AxisWarning(kind="line_above", message=message))
    if unweighted:
        message = "spectra without sigma were fitted: the uncertainty of their lines is too small"
        found.append(AxisWarning(kind="spectra_without_sigma", message=message))
    return tuple(found)


def _is_curved(arrays: tuple[Vector, Vector, Vector, Vector]) -> bool:
    """Tell whether a second-order term is significant.

    Args:
        arrays (tuple[Vector, Vector, Vector, Vector]): Pixels, energies and their sigmas.

    Returns:
        bool: True above three standard errors; False with too few lines to tell.
    """
    if arrays[0].size < len(arrays) or np.unique(arrays[1]).size < len(arrays):
        return False
    try:
        curve, _ = _fit_curve(*arrays, 2)
    except AxisError:
        return True
    return abs(curve.coefficients[2]) > _CURVATURE_SIGMAS * math.sqrt(curve.covariance[2][2])


def calibrated_spectrum(
    signal: SignalDocument,
    calibration: DetectorCalibration,
    outside: Literal["mask", "refuse", "keep"] = "mask",
) -> CalibratedSpectrum:
    """Put a detector spectrum on its energy axis.

    Args:
        signal (SignalDocument): The spectrum over pixels.
        calibration (DetectorCalibration): The energy axis of the detector.
        outside (Literal['mask', 'refuse', 'keep']): What happens to unmasked points outside the
            calibrated range: masked, so that no fit uses them; an error; or used, with the
            uncertainty of the extrapolated curve. The first and the last give a warning.

    Returns:
        CalibratedSpectrum: The spectrum with the uncertainty of each energy.

    Raises:
        AxisError: If the axis is not in pixels, a point lies outside and ``outside`` is
            ``"refuse"``, fewer than two usable points lie inside, or the curve turns within the
            spectrum.
    """
    if signal.axis_unit != PIXEL_UNIT:
        problem = f"the axis is in {shorten(signal.axis_unit)}, not in pixels"
        raise AxisError(problem, "give the spectrum as it was read from the detector")
    pixels = signal.axis
    if not calibration.curve.rises_or_falls(float(pixels.min()), float(pixels.max())):
        problem = "the calibration curve turns within the spectrum, so an energy has two pixels"
        raise AxisError(problem, "cut the spectrum to the calibrated pixels, or use order 1")
    beyond = (pixels < calibration.pixel_min) | (pixels > calibration.pixel_max)
    usable = np.ones(pixels.size, dtype=bool)
    usable[list(masked_of(signal))] = False
    count = int(np.count_nonzero(beyond & usable))
    span = f"pixels {calibration.pixel_min:.6g} to {calibration.pixel_max:.6g}"
    if count and outside == "refuse":
        problem = f"{count} points lie outside the calibrated {span}"
        raise AxisError(problem, "add calibration energies there, or let them be masked")
    if outside == "mask" and np.count_nonzero(usable & ~beyond) < 2:  # noqa: PLR2004  # a signal
        problem = f"fewer than two points lie inside the calibrated {span}"
        raise AxisError(problem, "calibrate with lines on the pixels of this spectrum")
    warnings = list(calibration.warnings)
    if count:
        done = "are masked" if outside == "mask" else "have extrapolated energies"
        message = f"{count} points outside the calibrated {span} {done}"
        warnings.append(AxisWarning(kind="outside_range", message=message))
    energies = calibration.curve.energy(pixels)
    made = on_new_axis(
        signal,
        energies,
        axis_unit=calibration.energy_unit,
        operation=operation_from(f"detector_axis_{outside}", calibration),
        outside=beyond if outside == "mask" else None,
        parents=tuple(line.source for line in calibration.lines),
    )
    sigma = calibration.curve.sigma(pixels)
    ordered = sigma[::-1] if energies[0] > energies[-1] else sigma
    return CalibratedSpectrum(
        signal=made, axis_sigma=tuple(ordered.tolist()), warnings=tuple(warnings)
    )


def loss_axis_sigma(calibration: DetectorCalibration, spectrum: LossSpectrum) -> tuple[float, ...]:
    """Give the standard uncertainty of each energy loss of a calibrated spectrum.

    An energy loss is the distance from the elastic line, so the error of the absolute energy
    drops out. What is left is the error of the line's centre, the same at every point, and that
    of the dispersion, which grows with the loss; they are independent and add in quadrature.

    Args:
        calibration (DetectorCalibration): The calibration the energies come from.
        spectrum (LossSpectrum): The spectrum on its loss axis.

    Returns:
        tuple[float, ...]: One per point, in the order of the loss axis.

    Raises:
        AxisError: If the zero has no uncertainty, or the energies are not those of the
            calibration.
    """
    zero = spectrum.zero
    if zero.center_sigma is None or zero.axis_unit != calibration.energy_unit:
        problem = "the zero has no uncertainty or is not in the unit of the calibration"
        raise AxisError(problem, "find the elastic line in a spectrum with this calibration")
    pixels = calibration.curve.pixel(zero.center - spectrum.signal.axis)
    reference = float(calibration.curve.pixel(np.array([zero.center]))[0])
    spread = calibration.curve.sigma(pixels, reference)
    return tuple(math.hypot(float(each), zero.center_sigma) for each in spread)
