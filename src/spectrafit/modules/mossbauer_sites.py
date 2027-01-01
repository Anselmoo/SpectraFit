r"""Read iron sites and the velocity calibration out of Moessbauer fits.

`fit_alpha_iron` fits a spectrum of the standard and gives gain and offset of the velocity axis
with their uncertainty; the step ``calibrate_velocity`` applies them to a sample spectrum.
`read_sites` turns the fitted line centres of a `MossbauerModel` back into isomer shift,
quadrupole splitting, hyperfine field and quadrupole shift. The map is linear, so the covariance
of the centres propagates exactly.

On a calibrated axis :math:`v = (r - o) / g` a quantity :math:`q` also carries the error of the
calibration, :math:`\partial q / \partial g = -q / g` and, for the isomer shift only,
:math:`\partial \delta / \partial o = -1 / g`. Both parts are independent, since they come from
two spectra, and add in quadrature.

A number that the data cannot support is returned with a typed `MossbauerWarning`. A limit counts
as met only if the value clears it by three standard errors, and a missing standard error never
clears it: the warnings err towards warning. On weak lines a fit trades width for splitting and
the linear standard error is too small, so a quadrupole splitting must also pass a refit: with the
splitting held at half the line width, :math:`\chi^2` has to rise by the square of three.

The lines of two sites can often be paired into other sites that give the same curve: two doublets
of one width, and of one depth where the depths are tied, or two sextets of one field, width and
depth, which can exchange their outer lines. The fit ends at the pairing nearest to its start
values, with small errors. `read_sites` recombines the fitted lines and warns, with the other
sites in the message, where :math:`\chi^2` rises by less than the square of three and a site moves
by more than its errors. It names no pairing as the right one. Not searched are exchanges
round three or more sites, chance matches of single sextet lines, and lines that overlap too far
for the fit to separate them.

Every hyperfine field is a `HyperfineField`, which carries the constant it was converted with.
`compare_decompositions` puts several site models of one spectrum side by side. It says that the
decomposition is not unique and names none of them as the true one.

The full width at half maximum of a Voigt line is taken from J. J. Olivero and R. L. Longbothum,
J. Quant. Spectrosc. Radiat. Transfer 17, 233 (1977), which is good to 2 parts in 10^4:
:math:`w = 0.5346\,w_L + \sqrt{0.2166\,w_L^2 + w_G^2}`.
"""

import math
from collections.abc import Sequence
from itertools import combinations
from typing import Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.errors import SpectraFitError, shorten
from spectrafit.fitting.engine import default_engine
from spectrafit.fitting.run import fit_data_from_signal, fit_spectrum
from spectrafit.fitting.stable_algebra import gram, least_squares
from spectrafit.fitting.types import FitData, FitError, FitRequest, FitResult
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    LinearTerm,
    LinearTie,
    ParameterSpec,
    TrueVoigtPeak,
    apply_ties,
    component_by_id,
    component_parameters,
    parameter_specs,
    qualified,
)
from spectrafit.model.mossbauer import (
    ALPHA_IRON_LINES,
    EPSILON_SIGNS,
    FIELD_CONVERSION,
    FIELD_SLOPES,
    GAUSSIAN_FWHM,
    POWDER_DEPTHS,
    VELOCITY_UNIT,
    WIDTH_MIN,
    Doublet,
    FieldConversion,
    MossbauerModel,
    MossbauerWarning,
    Sextet,
    SiteQuantity,
    Vector,
    VelocityCalibration,
    absorption_lines,
    center_ref,
    line_kind,
    linear_map,
    linear_ties,
    site_map,
)
from spectrafit.prep.base import ReportedPreview, SignalDocument
from spectrafit.project.annotation_export import with_log_markdown
from spectrafit.project.annotations import AnnotationLog
from spectrafit.project.hashing import content_hash
from spectrafit.project.uncertainty import NOT_VARIED, NoSigma, Sigma, Uncertainty
from spectrafit.report.experiment import (
    ExperimentError,
    ExperimentReport,
    ExperimentRun,
    experiment_report,
)
from spectrafit.report.numbers import NotGiven, format_value, render

CLEARANCE: Final = 3.0
"""Standard errors by which a value must clear a limit to count as beyond it."""

MIN_SNR: Final = 3.0
"""Least line depth over the noise of one point for a line to count."""

MAX_MISFIT: Final = 0.1
"""Largest share of the structure of an alpha-iron spectrum its fit may leave.

Measured: at most 0.02 for saturated lines (reduced chi-squared 12) and for a tenth of a second
phase, about 0.97 for peaks instead of dips, where the fit lands between the lines.
"""

PAIRING_STEPS: Final = 12
"""Most steps, halved ones included, from recombined lines to their minimum; two do as a rule."""

PAIRING_GAIN: Final = 0.01
"""Steps end when one changes the residual sum by less than this share of the noise of a point."""

MAX_PAIRINGS: Final = 100
"""Most other pairings of lines one reading tries, which bounds its time; 10 doublets have 90."""

SHOWN_PAIRINGS: Final = 6
"""Most other pairings a message writes out; three doublets have six from exchanges of two lines."""

_LINE_ROUNDING: Final = 1e-9  # mm/s, two positions of a line that differ by no more are equal
_DEPENDENT: Final = 1e-10  # least part of a unit column that the ones before do not describe
_IRON: Final = "iron"
_START_WIDTH: Final = 0.3  # mm/s, a usual width of a thin alpha-iron foil
_GAINS: Final = np.arange(0.80, 1.2501, 0.01)  # start gains tried; beyond, lines change places
_OFFSETS: Final = np.arange(-2.0, 2.0001, 0.05)  # start offsets tried, mm/s
_BOX: Final = 5  # points averaged before the start is searched
_MIN_POINTS: Final = 3  # unmasked points within the half width of a measured line
_MIN_LINES: Final = 2  # lines that determine a gain and an offset
_MIN_MODELS: Final = 2  # site models that make a comparison


class MossbauerError(SpectraFitError, ValueError):
    """A spectrum, fit and site model do not belong together or cannot be evaluated."""


class _Combination(BaseModel):
    """A weighted sum of fitted parameters.

    Attributes:
        value (float): The sum.
        sigma (Uncertainty): Its standard error; a reason of `NOT_VARIED` without a fitted one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float
    sigma: Uncertainty

    @property
    def error(self) -> float | None:
        """Give the error a limit is judged with: 0 for a number that was not varied.

        Returns:
            float | None: None where the fit gives no error.
        """
        if isinstance(self.sigma, Sigma):
            return self.sigma.value
        return 0.0 if self.sigma.reason in NOT_VARIED else None


def _combine(fit: FitResult, terms: dict[str, float], constant: float = 0.0) -> _Combination:
    """Evaluate a weighted sum of free parameters with the covariance the fit's sigmas rest on.

    Args:
        fit (FitResult): The fit.
        terms (dict[str, float]): Weight by qualified name of a free parameter.
        constant (float): Added to the sum.

    Returns:
        _Combination: The sum; without a sigma where the fit withholds one of a parameter.
    """
    values = {p.name: p.value for p in fit.outcome.parameters}
    value = math.fsum([constant, *(weight * values[name] for name, weight in terms.items())])
    used = {name: weight for name, weight in terms.items() if weight != 0.0}
    if not used:
        return _Combination(value=value, sigma=NoSigma(reason="fixed"))
    for name in used:
        shown = fit.sigmas.of(name).sigma
        if isinstance(shown, NoSigma):
            return _Combination(value=value, sigma=shown)
    covariance, factor = fit.outcome.covariance, fit.sigmas.factor
    missing = _Combination(value=value, sigma=NoSigma(reason="not_estimated"))
    if covariance is None or factor is None:
        return missing
    rows = [covariance.names.index(name) for name in used]
    block = np.array([[covariance.matrix[i][j] for j in rows] for i in rows], dtype=np.float64)
    weights = np.array(list(used.values()))
    variance = float(weights @ block @ weights) * factor**2
    if not (math.isfinite(variance) and variance > 0.0):
        return missing
    return _Combination(
        value=value, sigma=Sigma(value=math.sqrt(variance), method="engine_covariance")
    )


def _clears(value: float, error: float | None, limit: float) -> bool:
    """Tell whether a value lies beyond a limit by `CLEARANCE` standard errors.

    Args:
        value (float): The value.
        error (float | None): Its standard error; None never clears.
        limit (float): The limit.

    Returns:
        bool: True when ``value - CLEARANCE * error >= limit``.

    Examples:
        >>> _clears(4.0, 0.25, 3.0), _clears(4.0, 0.5, 3.0), _clears(4.0, None, 3.0)
        (True, False, False)
    """
    return error is not None and value - CLEARANCE * error >= limit


def _distance_clears(distance: _Combination, width: _Combination, share: float) -> bool:
    """Tell whether two lines are further apart than a share of the line width.

    Args:
        distance (_Combination): Their distance, either sign.
        width (_Combination): The full width at half maximum.
        share (float): The share.

    Returns:
        bool: True when the distance clears it, the errors of both added in quadrature.
    """
    if distance.error is None or width.error is None:
        return False
    error = math.hypot(distance.error, share * width.error)
    return _clears(abs(distance.value), error, share * width.value)


def _noise_at(fit: FitResult, component: str) -> float | None:
    """Give the noise of one point within a line: the median sigma there, else the residuals'.

    Args:
        fit (FitResult): The fit.
        component (str): Id of the line.

    Returns:
        float | None: In the value unit; None when fewer than three unmasked points lie within
            half the line width of the centre, so that the line itself was not measured.
    """
    data = fit.request.data
    values = {p.name: p.value for p in fit.outcome.parameters}
    center = values[_name(fit.request.model, component, "center")]
    half = 0.5 * _line_width(fit, component).value
    near = np.abs(np.asarray(data.x, dtype=np.float64) - center) <= abs(half)
    near[list(data.masked)] = False
    if np.count_nonzero(near) < _MIN_POINTS:
        return None
    if data.sigma is None:
        return math.sqrt(fit.outcome.rss / max(fit.outcome.dof, 1))
    return float(np.median(np.asarray(data.sigma, dtype=np.float64)[near]))


def _line_is_seen(fit: FitResult, component: str) -> bool:
    """Tell whether the depth of a line with its own amplitude clears `MIN_SNR` times the noise.

    Args:
        fit (FitResult): The fit.
        component (str): Id of the line.

    Returns:
        bool: False for a line too weak, without a standard error, or on masked points.
    """
    noise = _noise_at(fit, component)
    depth = _combine(fit, {_name(fit.request.model, component, "amplitude"): -1.0})
    return noise is not None and _clears(depth.value, depth.error, MIN_SNR * noise)


def _name(model: FitModel, component: str, parameter: str) -> str:
    return qualified(component_by_id(model, component), parameter)


def _held_at(fit: FitResult, name: str) -> bool:
    """Tell whether the fit did not vary a parameter.

    Args:
        fit (FitResult): The fit.
        name (str): Qualified name.

    Returns:
        bool: True where the sigma policy gives a reason of `NOT_VARIED`.
    """
    sigma = fit.sigmas.of(name).sigma
    return isinstance(sigma, NoSigma) and sigma.reason in NOT_VARIED


def _part_width(fit: FitResult, component: str, parameter: str, factor: float) -> _Combination:
    """Give the full width of the one part of a line that a width parameter stands for.

    Args:
        fit (FitResult): The fit.
        component (str): Id of the line.
        parameter (str): Its width parameter.
        factor (float): The full width at half maximum over the parameter.

    Returns:
        _Combination: The width in mm/s.
    """
    return _combine(fit, {_name(fit.request.model, component, parameter): factor})


def _lorentzian_width(fit: FitResult, component: str) -> _Combination:
    """Give the full width of the Lorentzian part of a line.

    Args:
        fit (FitResult): The fit.
        component (str): Id of the line.

    Returns:
        _Combination: The width of a Lorentzian line itself.
    """
    voigt = isinstance(component_by_id(fit.request.model, component), TrueVoigtPeak)
    return _part_width(fit, component, "gamma" if voigt else "sigma", 2.0)


def _line_width(fit: FitResult, component: str) -> _Combination:
    """Give the full width at half maximum of a line, its Gaussian part included.

    The width of a Voigt line is linearised at the fitted values, so that its error comes from
    the covariance of both parts; a part the model holds adds none.

    Args:
        fit (FitResult): The fit.
        component (str): Id of the line.

    Returns:
        _Combination: The width in mm/s.
    """
    model = fit.request.model
    lorentzian = _lorentzian_width(fit, component)
    if not isinstance(component_by_id(model, component), TrueVoigtPeak):
        return lorentzian
    gaussian = _part_width(fit, component, "sigma", GAUSSIAN_FWHM)
    root = math.hypot(math.sqrt(0.2166) * lorentzian.value, gaussian.value)
    width = 0.5346 * lorentzian.value + root
    slopes = {
        _name(model, component, "gamma"): 2.0 * (0.5346 + 0.2166 * lorentzian.value / root),
        _name(model, component, "sigma"): GAUSSIAN_FWHM * gaussian.value / root,
    }
    free = {name: slope for name, slope in slopes.items() if not _held_at(fit, name)}
    values = {p.name: p.value for p in fit.outcome.parameters}
    return _combine(fit, free, width - math.fsum(k * values[name] for name, k in free.items()))


def _width(fit: FitResult, group: str) -> _Combination:
    """Give the full width at half maximum of a group of lines.

    Args:
        fit (FitResult): The fit.
        group (str): Id of the site.

    Returns:
        _Combination: That of its first line, which the others follow.
    """
    return _line_width(fit, f"{group}_1")


def _usable(data: FitData) -> tuple[Vector, Vector]:
    kept = np.ones(len(data.x), dtype=bool)
    kept[list(data.masked)] = False
    return (
        np.asarray(data.x, dtype=np.float64)[kept],
        np.asarray(data.y, dtype=np.float64)[kept],
    )


def _iron_start(x: Vector, y: Vector) -> tuple[float, float, Vector, float]:
    """Find where the pattern of alpha-iron lies best in a spectrum.

    Every gain from 0.80 to 1.25 and offset within 2 mm/s is scored by the absorption at the
    six recorded positions, each weighted by the depth of its line.

    Args:
        x (Vector): The recorded velocities, ascending.
        y (Vector): The counts.

    Returns:
        tuple[float, float, Vector, float]: Gain, offset, the absorption at the six lines (0
            outside the axis) and the baseline.
    """
    baseline = float(np.median(y))
    padded = np.pad(baseline - y, _BOX // 2, mode="edge")
    absorption = np.convolve(padded, np.full(_BOX, 1.0 / _BOX), mode="valid")
    lines = np.array(ALPHA_IRON_LINES)
    weights = np.array([3.0, 2.0, 1.0, 1.0, 2.0, 3.0])
    places = _GAINS[:, None, None] * lines + _OFFSETS[None, :, None]
    depths = np.interp(places, x, absorption, left=0.0, right=0.0)
    best = np.unravel_index(np.argmax(depths @ weights), depths.shape[:2])
    return float(_GAINS[best[0]]), float(_OFFSETS[best[1]]), depths[best], baseline


def fit_alpha_iron(reference: SignalDocument) -> VelocityCalibration:
    """Measure the linear velocity error of a spectrometer on a spectrum of alpha-iron.

    The six line centres follow the published positions by ``gain`` and ``offset`` alone; the
    depths are free, since a rolled foil has texture, and one width serves all lines. Lines
    outside the axis are left out of the model. The result goes into the prepare step
    ``calibrate_velocity``.

    Args:
        reference (SignalDocument): The spectrum of the standard; its axis is in mm/s.

    Returns:
        VelocityCalibration: Gain and offset with sigma, and a warning when fewer than six lines
            are resolved: inside the axis, deeper than three times the noise, and a line width
            away from their neighbours. No line counts as resolved in a fit that does not
            describe the spectrum, as for peaks above the background.

    Raises:
        MossbauerError: If the axis is not in mm/s or runs up and down, fewer than two lines lie
            on it, or the fit gives no positive gain.
    """
    data = fit_data_from_signal(reference)
    if data.axis_unit != VELOCITY_UNIT:
        problem = f"a velocity calibration needs an axis in mm/s, not {shorten(data.axis_unit)}"
        raise MossbauerError(problem, "read the alpha-iron spectrum with axis_unit mm/s")
    x, y = _usable(data)
    if x.size == 0:
        problem = "every point of the alpha-iron spectrum is masked"
        raise MossbauerError(problem, "unmask the lines of the standard")
    steps = np.diff(x)
    if (steps > 0.0).any() and (steps < 0.0).any():
        problem = "the velocities run up and down, not in one direction"
        raise MossbauerError(problem, "fold the spectrum first, then calibrate")
    if x[0] > x[-1]:
        x, y = x[::-1], y[::-1]
    gain, offset, depths, baseline = _iron_start(x, y)
    lines = np.array(ALPHA_IRON_LINES)
    starts = offset + gain * lines
    inside = np.flatnonzero((starts >= x[0]) & (starts <= x[-1]))
    if inside.size < _MIN_LINES:
        problem = f"{inside.size} alpha-iron lines lie on the axis, a calibration needs two"
        raise MossbauerError(problem, "record the standard over a wider velocity range")
    design = np.column_stack([np.ones(inside.size), lines[inside]])
    free, inverse, ties = linear_map(design, np.zeros(inside.size))
    least = float(np.max(depths)) if np.max(depths) > 0.0 else 1.0
    peaks, width_ties = absorption_lines(
        _IRON,
        tuple((float(starts[i]), max(float(depths[i]), 0.01 * least)) for i in inside),
        _START_WIDTH,
        frozenset(free),
        tied_depths=False,
    )
    others = tuple(
        (line, float(ties[line, 0]), tuple(ties[line, 1:].tolist()))
        for line in range(inside.size)
        if line not in free
    )
    model = FitModel(
        components=(*peaks, ConstantBackground(id="baseline", c=ParameterSpec(value=baseline))),
        ties=(*width_ties, *linear_ties(_IRON, free, others)),
    )
    fit = fit_spectrum(FitRequest(model=model, data=data))
    return _calibration(fit, free, inverse, inside, content_hash(reference))


def _calibration(
    fit: FitResult,
    free: tuple[int, ...],
    inverse: Vector,
    inside: np.ndarray,
    reference: str,
) -> VelocityCalibration:
    """Read gain and offset off the fit of the standard.

    Args:
        fit (FitResult): The fit.
        free (tuple[int, ...]): The two lines of the model whose centres are free.
        inverse (Vector): Offset and gain as weights of the two centres.
        inside (np.ndarray): The alpha-iron line each line of the model stands for.
        reference (str): Content id of the spectrum.

    Returns:
        VelocityCalibration: The calibration with its warning.

    Raises:
        MossbauerError: If the gain is not positive.
    """
    names = [_name(fit.request.model, f"{_IRON}_{line + 1}", "center") for line in free]
    offset = _combine(fit, dict(zip(names, inverse[0].tolist(), strict=True)))
    gain = _combine(fit, dict(zip(names, inverse[1].tolist(), strict=True)))
    if not gain.value > 0.0:
        problem = "the fit of the alpha-iron spectrum gives no positive gain"
        next_step = (
            "check that the spectrum is that of alpha-iron, and that the axis holds velocities in "
            "mm/s, not channel numbers"
        )
        raise MossbauerError(problem, next_step)
    correlation = 0.0
    total = _combine(fit, dict(zip(names, (inverse[0] + inverse[1]).tolist(), strict=True)))
    if offset.error is not None and gain.error is not None and total.error is not None:
        product = 2.0 * offset.error * gain.error
        correlation = (total.error**2 - offset.error**2 - gain.error**2) / product
    described = fit.stationarity.passed and _misfit(fit) <= MAX_MISFIT
    resolved = _resolved_iron_lines(fit, offset, gain, inside) if described else 0
    warnings: tuple[MossbauerWarning, ...] = ()
    if not described:
        message = (
            "the fit of six absorption lines does not describe the alpha-iron spectrum, so no "
            "line is resolved and gain and offset mean nothing: check that its lines are dips"
        )
        warnings = (MossbauerWarning(kind="too_few_calibration_lines", message=message),)
    return VelocityCalibration(
        reference=reference,
        gain=gain.value,
        offset=offset.value,
        gain_sigma=gain.error,
        offset_sigma=offset.error,
        correlation=min(max(correlation, -1.0), 1.0),
        resolved_lines=resolved,
        warnings=warnings,
    )


def _misfit(fit: FitResult) -> float:
    r"""Give the share of the structure of a spectrum that its fit leaves in the residuals.

    With the weighted residual sum :math:`R` of the fit, :math:`T` of the weighted mean, and the
    noise :math:`s^2` of one of the :math:`n` points, the share is
    :math:`(R - n s^2) / (T - n s^2)`. Unlike the reduced chi-squared it stays small for a good
    fit of a spectrum with very many counts. :math:`s^2` is 1 with sigma; without, it is half the
    mean squared difference of neighbouring residuals.

    Args:
        fit (FitResult): The fit.

    Returns:
        float: 0 for a fit down to the noise, about 1 for one that explains nothing; 0 for a
            spectrum without structure, which has no line to count either.
    """
    data = fit.request.data
    kept = np.ones(len(data.x), dtype=bool)
    kept[list(data.masked)] = False
    y = np.asarray(data.y, dtype=np.float64)[kept]
    values = {p.name: p.value for p in fit.outcome.parameters}
    curve = default_engine().evaluate(fit.request.model, data, values)[kept]
    sigma = np.ones(y.size)
    if data.sigma is not None:
        sigma = np.asarray(data.sigma, dtype=np.float64)[kept]
    left = (y - curve) / sigma
    whole = (y - np.average(y, weights=sigma**-2)) / sigma
    noise = y.size * (1.0 if data.sigma is not None else 0.5 * float(np.mean(np.diff(left) ** 2)))
    structure = float(whole @ whole) - noise
    unexplained = max(float(left @ left) - noise, 0.0)
    return float(unexplained / structure) if structure > 0.0 else 0.0


def _resolved_iron_lines(
    fit: FitResult, offset: _Combination, gain: _Combination, inside: np.ndarray
) -> int:
    """Count the lines of the standard that are on the axis, seen and apart from the others.

    Args:
        fit (FitResult): The fit of the standard.
        offset (_Combination): The fitted offset.
        gain (_Combination): The fitted gain.
        inside (np.ndarray): The alpha-iron line each line of the model stands for.

    Returns:
        int: 0 to 6.
    """
    if offset.error is None or gain.error is None:
        return 0
    width = _width(fit, _IRON)
    x, _ = _usable(fit.request.data)
    places = [offset.value + gain.value * ALPHA_IRON_LINES[i] for i in inside]
    resolved = 0
    for number, place in enumerate(places):
        apart = all(
            abs(place - other) >= width.value for k, other in enumerate(places) if k != number
        )
        on_axis = min(x[0], x[-1]) <= place <= max(x[0], x[-1])
        if apart and on_axis and _line_is_seen(fit, f"{_IRON}_{number + 1}"):
            resolved += 1
    return resolved


class SiteValue(BaseModel):
    """A quantity of a site with the two parts of its uncertainty.

    Attributes:
        value (float): The value; on a calibrated axis relative to alpha-iron.
        unit (str): ``mm/s``, ``T`` or ``1``.
        sigma (Uncertainty): The standard uncertainty with the calibration error included, or
            the reason there is none (``fixed`` for a quantity the fit held).
        fit_sigma (float | None): The part from the fit of the sample.
        calibration_sigma (float | None): The part from the velocity calibration; None without.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float = Field(allow_inf_nan=False)
    unit: str
    sigma: Uncertainty
    fit_sigma: float | None = None
    calibration_sigma: float | None = None


class HyperfineField(BaseModel):
    """A hyperfine field next to the constant that turned a line distance into it.

    Attributes:
        value (float): The magnitude.
        unit (str): ``T``.
        sigma (Uncertainty): As in `SiteValue`.
        fit_sigma (float | None): As in `SiteValue`.
        calibration_sigma (float | None): As in `SiteValue`.
        conversion (FieldConversion): The constant and its source.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float = Field(allow_inf_nan=False)
    unit: str
    sigma: Uncertainty
    fit_sigma: float | None = None
    calibration_sigma: float | None = None
    conversion: FieldConversion


class SiteReading(BaseModel):
    """The quantities of one site.

    Attributes:
        id (str): The site.
        kind (Literal['doublet', 'sextet']): What it is.
        isomer_shift (SiteValue): Its centre.
        quadrupole_splitting (SiteValue | None): Of a doublet; the magnitude.
        hyperfine_field (HyperfineField | None): Of a sextet; the magnitude, with the constant
            it rests on.
        quadrupole_shift (SiteValue | None): Of a sextet.
        linewidth (SiteValue): Full width at half maximum, of the Lorentzian part of a Voigt line.
        gaussian_width (SiteValue | None): Full width at half maximum of the Gaussian part; None
            for Lorentzian lines.
        intensity_ratio (SiteValue | None): Depth of the second line over the first of a doublet,
            of the second over the third of a sextet; None when the intensities are tied.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    kind: Literal["doublet", "sextet"]
    isomer_shift: SiteValue
    quadrupole_splitting: SiteValue | None = None
    hyperfine_field: HyperfineField | None = None
    quadrupole_shift: SiteValue | None = None
    linewidth: SiteValue
    gaussian_width: SiteValue | None = None
    intensity_ratio: SiteValue | None = None


class MossbauerReading(BaseModel):
    """The sites of a fit with what limits them.

    Attributes:
        zero (Literal['alpha_iron', 'uncalibrated']): What the isomer shifts are relative to.
        sites (tuple[SiteReading, ...]): In the order of the model.
        warnings (tuple[MossbauerWarning, ...]): Those of the sites, then those of the
            calibration.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    zero: Literal["alpha_iron", "uncalibrated"]
    sites: tuple[SiteReading, ...]
    warnings: tuple[MossbauerWarning, ...] = ()


def _calibration_error(
    calibration: VelocityCalibration, quantity: SiteQuantity | Literal["linewidth"], value: float
) -> float | None:
    """Propagate the error of gain and offset into one quantity.

    Args:
        calibration (VelocityCalibration): The calibration; without sigmas where the model does
            not follow the axis (`_rescales`).
        quantity (SiteQuantity | Literal['linewidth']): Which quantity.
        value (float): Its value on the calibrated axis.

    Returns:
        float | None: The standard error; None where the calibration has none.
    """
    if calibration.gain_sigma is None or calibration.offset_sigma is None:
        return None
    by_gain = -value / calibration.gain * calibration.gain_sigma
    shift = -1.0 / calibration.gain if quantity == "isomer_shift" else 0.0
    by_offset = shift * calibration.offset_sigma
    variance = by_gain**2 + by_offset**2 + 2.0 * calibration.correlation * by_gain * by_offset
    return math.sqrt(max(variance, 0.0))


def _rescales(model: MossbauerModel) -> bool:
    """Tell whether every line can follow a change of the axis, so that its effect is known.

    A quantity held at a number in mm/s or T does not move with the axis. The others then bend
    to make up for it, by an amount that depends on the whole fit. Only zero is the same number
    on every scale, and a held isomer shift does not follow the offset at any value. A held width
    is never zero.

    Args:
        model (MossbauerModel): The sites.

    Returns:
        bool: True when no site holds an isomer shift, a width, or a splitting, field or shift
            but zero.
    """
    if any(isinstance(site, Sextet) and site.fixed_widths for site in model.sites):
        return False
    return all(
        name != "isomer_shift" and float(getattr(site, name)) == 0.0
        for site in model.sites
        for name in site.fixed
    )


def _site_value(
    found: _Combination,
    quantity: SiteQuantity | Literal["linewidth"],
    calibration: VelocityCalibration | None,
) -> SiteValue:
    """Join the two parts of the uncertainty of a quantity.

    Args:
        found (_Combination): The quantity from the fit.
        quantity (SiteQuantity | Literal['linewidth']): Which one.
        calibration (VelocityCalibration | None): The calibration of the axis, if any.

    Returns:
        SiteValue: A quantity the fit held keeps no sigma.
    """
    unit = "T" if quantity == "hyperfine_field" else VELOCITY_UNIT
    sigma = found.sigma
    if calibration is None or not isinstance(sigma, Sigma):
        return SiteValue(
            value=found.value,
            unit=unit,
            sigma=sigma,
            fit_sigma=sigma.value if isinstance(sigma, Sigma) else None,
        )
    error = _calibration_error(calibration, quantity, found.value)
    return SiteValue(
        value=found.value,
        unit=unit,
        sigma=(
            NoSigma(reason="not_estimated")
            if error is None
            else Sigma(value=math.hypot(sigma.value, error), method=sigma.method)
        ),
        fit_sigma=sigma.value,
        calibration_sigma=error,
    )


def _ratio(fit: FitResult, over: str, under: str) -> SiteValue:
    """Give the ratio of two line depths by the delta method.

    Args:
        fit (FitResult): The fit.
        over (str): Id of the line above the bar.
        under (str): Id of the line below it.

    Returns:
        SiteValue: Without a calibration part: a velocity error leaves depths alone.
    """
    model = fit.request.model
    names = [_name(model, line, "amplitude") for line in (over, under)]
    top, bottom = (_combine(fit, {name: -1.0}).value for name in names)
    ratio = top / bottom if bottom else 0.0
    sigma: Uncertainty = NoSigma(reason="not_estimated")
    if bottom:
        slope = _combine(fit, {names[0]: 1.0 / bottom, names[1]: -ratio / bottom})
        sigma = slope.sigma
    return SiteValue(
        value=ratio,
        unit="1",
        sigma=sigma,
        fit_sigma=sigma.value if isinstance(sigma, Sigma) else None,
    )


def _quantities(fit: FitResult, site: Doublet | Sextet) -> dict[SiteQuantity, dict[str, float]]:
    """Write each varied quantity of a site as weights of its free line centres.

    Args:
        fit (FitResult): The fit.
        site (Doublet | Sextet): The site.

    Returns:
        dict[SiteQuantity, dict[str, float]]: Weight by qualified centre name.
    """
    mapped = site_map(site)
    names = [_name(fit.request.model, f"{site.id}_{line + 1}", "center") for line in mapped.lines]
    return {
        quantity: dict(zip(names, row, strict=True))
        for quantity, row in zip(mapped.varied, mapped.inverse, strict=True)
    }


def _combination_of(
    fit: FitResult, site: Doublet | Sextet, weights: dict[SiteQuantity, float]
) -> _Combination:
    """Evaluate a weighted sum of the quantities of a site, held ones included.

    Args:
        fit (FitResult): The fit.
        site (Doublet | Sextet): The site.
        weights (dict[SiteQuantity, float]): Weight by quantity.

    Returns:
        _Combination: The sum with its standard error.
    """
    terms, constant = _terms_of(fit, site, weights)
    return _combine(fit, terms, constant)


def _terms_of(
    fit: FitResult, site: Doublet | Sextet, weights: dict[SiteQuantity, float]
) -> tuple[dict[str, float], float]:
    """Write a weighted sum of the quantities of a site in its free line centres.

    Args:
        fit (FitResult): The fit.
        site (Doublet | Sextet): The site.
        weights (dict[SiteQuantity, float]): Weight by quantity.

    Returns:
        tuple[dict[str, float], float]: Weight by centre name, and the constant.
    """
    mapped, varied = site_map(site), _quantities(fit, site)
    terms: dict[str, float] = {}
    constant = 0.0
    for quantity, weight in weights.items():
        if quantity not in varied:
            constant += weight * float(getattr(site, quantity))
            continue
        row = varied[quantity]
        for (name, factor), zero in zip(row.items(), mapped.constant, strict=True):
            terms[name] = terms.get(name, 0.0) + weight * factor
            constant -= weight * factor * zero
    return terms, constant


def _site_reading(
    fit: FitResult, site: Doublet | Sextet, calibration: VelocityCalibration | None
) -> SiteReading:
    """Read one site.

    The sign of a splitting and of a field is not in the spectrum: exchanging all lines gives the
    same curve. The magnitude is returned, and the lines are named as for a positive value.

    Args:
        fit (FitResult): The fit.
        site (Doublet | Sextet): The site.
        calibration (VelocityCalibration | None): The calibration of the axis, if any.

    Returns:
        SiteReading: Its quantities.
    """
    shift = _combination_of(fit, site, {"isomer_shift": 1.0})
    first = f"{site.id}_1"
    width = _site_value(_lorentzian_width(fit, first), "linewidth", calibration)
    size: SiteQuantity = "quadrupole_splitting" if isinstance(site, Doublet) else "hyperfine_field"
    signed = _combination_of(fit, site, {size: 1.0})
    magnitude = _site_value(
        _Combination(value=abs(signed.value), sigma=signed.sigma), size, calibration
    )
    turned = signed.value < 0.0
    if isinstance(site, Doublet):
        over, under = ("1", "2") if turned else ("2", "1")
        epsilon = gaussian = field = None
    else:
        over, under = ("5", "4") if turned else ("2", "3")
        epsilon = _site_value(
            _combination_of(fit, site, {"quadrupole_shift": 1.0}), "quadrupole_shift", calibration
        )
        field = HyperfineField(
            value=magnitude.value,
            unit=magnitude.unit,
            sigma=magnitude.sigma,
            fit_sigma=magnitude.fit_sigma,
            calibration_sigma=magnitude.calibration_sigma,
            conversion=FIELD_CONVERSION,
        )
        gaussian = (
            None
            if site.gaussian_width is None
            else _site_value(
                _part_width(fit, first, "sigma", GAUSSIAN_FWHM), "linewidth", calibration
            )
        )
    free = site.intensities == "free"
    return SiteReading(
        id=site.id,
        kind=site.kind,
        isomer_shift=_site_value(shift, "isomer_shift", calibration),
        quadrupole_splitting=magnitude if isinstance(site, Doublet) else None,
        hyperfine_field=field,
        quadrupole_shift=epsilon,
        linewidth=width,
        gaussian_width=gaussian,
        intensity_ratio=_ratio(fit, f"{site.id}_{over}", f"{site.id}_{under}") if free else None,
    )


def _lines_overlap(fit: FitResult, site: Sextet) -> bool:
    """Tell whether two lines of a sextet lie within a line width of each other.

    Args:
        fit (FitResult): The fit.
        site (Sextet): The site.

    Returns:
        bool: True unless every pair of lines clears the width.
    """
    width = _width(fit, site.id)
    return any(
        not _distance_clears(
            _combination_of(
                fit,
                site,
                {
                    "hyperfine_field": FIELD_SLOPES[b] - FIELD_SLOPES[a],
                    "quadrupole_shift": float(EPSILON_SIGNS[b] - EPSILON_SIGNS[a]),
                },
            ),
            width,
            1.0,
        )
        for a, b in combinations(range(len(FIELD_SLOPES)), 2)
    )


def _at_half_width(fit: FitResult, site: Doublet, center: float, half_width: float) -> FitModel:
    """Build the fitted model with the splitting of a doublet tied to half its line width.

    Half the full width is the half width, so line 2 lies one width parameter above line 1. A
    held isomer shift is free here: the refit can then only come closer to the data, which errs
    towards the warning.

    Args:
        fit (FitResult): The fit; every other parameter starts at its endpoint.
        site (Doublet): The doublet.
        center (float): Start value of the isomer shift, mm/s.
        half_width (float): Start value of the half width, mm/s.

    Returns:
        FitModel: The model without a splitting of its own.
    """
    model = fit.request.model
    lower, upper = center_ref(site.id, 0), center_ref(site.id, 1)
    starts = {p.name: p.value for p in fit.outcome.parameters}
    for ref, side in ((lower, -0.5), (upper, 0.5)):
        starts[_name(model, ref.id, "center")] = center + side * half_width
        starts[_name(model, ref.id, "sigma")] = half_width
    components = []
    for component in model.components:
        update = {
            name: spec.model_copy(update={"value": starts[qualified(component, name)]})
            for name, spec in component_parameters(component)
        }
        if component.id in {lower.id, upper.id}:
            center_spec = update["center"]
            update["center"] = center_spec.model_copy(update={"vary": component.id == lower.id})
        components.append(component.model_copy(update=update))
    width = lower.model_copy(update={"param": "sigma"})
    terms = tuple(LinearTerm(source=source, factor=1.0) for source in (lower, width))
    others = (
        tie
        for tie in model.ties
        if not (isinstance(tie, LinearTie) and tie.target in {lower, upper})
    )
    return FitModel(
        components=tuple(components), ties=(*others, LinearTie(target=upper, terms=terms))
    )


def _splitting_is_shown(fit: FitResult, site: Doublet) -> bool:
    r"""Tell whether the data show a quadrupole splitting above half the line width.

    The value must clear the limit with the covariance of the fit, free intensities must show
    both lines, and holding the splitting at the limit must raise :math:`\chi^2` by `CLEARANCE`
    squared. The refit starts at the centre of the doublet and, with free intensities, at either
    line too, since a weak one may have settled on noise; the lowest sum counts, and a refit that
    fails shows nothing. A splitting the model holds is judged by its value alone.

    Args:
        fit (FitResult): The fit.
        site (Doublet): The doublet.

    Returns:
        bool: True when all three hold.
    """
    width = _width(fit, site.id)
    splitting = _combination_of(fit, site, {"quadrupole_splitting": 1.0})
    if not _distance_clears(splitting, width, 0.5):
        return False
    if "quadrupole_splitting" in site.fixed:
        return True
    if site.intensities == "free" and not all(
        _line_is_seen(fit, f"{site.id}_{line}") for line in (1, 2)
    ):
        return False
    data, outcome = fit.request.data, fit.outcome
    scale = 1.0 if data.sigma is not None else outcome.rss / max(outcome.dof, 1)
    half = max(0.5 * width.value, WIDTH_MIN)
    one, two = _line_centers(fit, site)
    starts = [(0.5 * (one + two), max(half, 0.5 * abs(two - one)))]
    if site.intensities == "free":
        starts += [(one, half), (two, half)]
    for center, start in starts:
        request = fit.request.model_copy(update={"model": _at_half_width(fit, site, center, start)})
        try:
            rise = default_engine().solve(request).rss - outcome.rss
        except FitError:
            return False
        if not rise >= CLEARANCE**2 * scale:
            return False
    return True


def _site_warnings(fit: FitResult, site: Doublet | Sextet) -> list[MossbauerWarning]:
    """Find what the data cannot support in one site.

    Args:
        fit (FitResult): The fit.
        site (Doublet | Sextet): The site.

    Returns:
        list[MossbauerWarning]: At most one per kind.
    """
    found: list[MossbauerWarning] = []
    if isinstance(site, Doublet):
        if not _splitting_is_shown(fit, site):
            found.append(
                MossbauerWarning(
                    kind="unresolved_quadrupole_splitting",
                    sites=(site.id,),
                    message=f"the quadrupole splitting of {site.id} is not shown to exceed half "
                    "the line width: splitting and width cannot be told apart",
                )
            )
    elif _lines_overlap(fit, site):
        found.append(
            MossbauerWarning(
                kind="overlapping_sextet_lines",
                sites=(site.id,),
                message=f"lines of the sextet {site.id} lie within a line width of each other: "
                "its field and quadrupole shift are weakly determined",
            )
        )
    count = 2 if isinstance(site, Doublet) else len(FIELD_SLOPES)
    if site.intensities == "free":
        weak = [k for k in range(1, count + 1) if not _line_is_seen(fit, f"{site.id}_{k}")]
        if weak:
            found.append(
                MossbauerWarning(
                    kind="weak_line_in_free_intensities",
                    sites=(site.id,),
                    message=f"line {', '.join(map(str, weak))} of {site.id} is not shown to be "
                    "three times as deep as the noise: tie the intensities",
                )
            )
    return found


def _line_centers(fit: FitResult, site: Doublet | Sextet) -> list[float]:
    values = {p.name: p.value for p in fit.outcome.parameters}
    count = 2 if isinstance(site, Doublet) else len(FIELD_SLOPES)
    return [
        values[_name(fit.request.model, f"{site.id}_{line + 1}", "center")] for line in range(count)
    ]


def _differ(fit: FitResult, parameter: str, first: str, second: str) -> bool:
    """Tell whether a parameter of two lines differs by more than `CLEARANCE` standard errors.

    Args:
        fit (FitResult): The fit.
        parameter (str): ``amplitude`` or ``sigma``; free for both lines.
        first (str): Id of one line.
        second (str): Id of the other.

    Returns:
        bool: False where the fit gives no standard error.
    """
    model = fit.request.model
    terms = {_name(model, first, parameter): 1.0, _name(model, second, parameter): -1.0}
    difference = _combine(fit, terms)
    return difference.error is not None and abs(difference.value) > CLEARANCE * difference.error


def _lines_of_own_depth(site: Doublet) -> tuple[str, ...]:
    """Give the ids of the lines whose depths are parameters of the fit.

    Args:
        site (Doublet): The site.

    Returns:
        tuple[str, ...]: Both lines with free intensities; line 1 alone where line 2 is tied to it.
    """
    return tuple(f"{site.id}_{line}" for line in ((1, 2) if site.intensities == "free" else (1,)))


def _other_pairing(fit: FitResult, first: Doublet, second: Doublet) -> _Combination | None:
    """Give the least difference of the shifts when four lines are paired another way.

    Two doublets of one width, and of one depth where the depths are tied, give the same spectrum
    whichever two of the four lines make a site. Where only one site has tied depths, a free line
    of that depth can take the place of either of its lines, whichever number the free line has.

    Args:
        fit (FitResult): The fit.
        first (Doublet): One site.
        second (Doublet): The other.

    Returns:
        _Combination | None: The smaller difference of the two other pairings; None where widths
            or depths tell the sites apart.
    """
    if _differ(fit, "sigma", f"{first.id}_1", f"{second.id}_1"):
        return None
    if "tied" in {first.intensities, second.intensities} and all(
        _differ(fit, "amplitude", ours, theirs)
        for ours in _lines_of_own_depth(first)
        for theirs in _lines_of_own_depth(second)
    ):
        return None
    found: list[_Combination] = []
    for side in (0.5, -0.5):
        # pair line 1 of the first site with line 1 (or 2) of the second: half the two splittings
        one, zero = _terms_of(fit, first, {"quadrupole_splitting": 0.5})
        two, rest = _terms_of(fit, second, {"quadrupole_splitting": side})
        found.append(_combine(fit, one | two, zero + rest))
    return min(found, key=lambda pairing: abs(pairing.value))


def _indistinct(fit: FitResult, first: Doublet | Sextet, second: Doublet | Sextet) -> bool:
    """Tell whether two isomer shifts lie within half a line width of each other.

    Where a line of one site lies within half a width of a line of the other, the data hardly say
    which belongs to which site. Exchanging two lines a distance d apart moves the two centres
    against each other by d over the number of lines of each site. The difference must clear the
    limit by that much more, since a fit may end at either assignment. Two doublets that neither
    width nor depth tells apart are also judged by their other pairings of the four lines.

    Args:
        fit (FitResult): The fit.
        first (Doublet | Sextet): One site.
        second (Doublet | Sextet): The other.

    Returns:
        bool: True unless their distance clears half the larger width.
    """
    terms, constant = _terms_of(fit, first, {"isomer_shift": 1.0})
    others, zero = _terms_of(fit, second, {"isomer_shift": -1.0})
    distance = _combine(fit, terms | others, constant + zero)
    if isinstance(first, Doublet) and isinstance(second, Doublet):
        paired = _other_pairing(fit, first, second)
        if paired is not None and abs(paired.value) < abs(distance.value):
            distance = paired
    width = max((_width(fit, first.id), _width(fit, second.id)), key=lambda w: w.value)
    ours, theirs = _line_centers(fit, first), _line_centers(fit, second)
    gaps = [abs(a - b) for a in ours for b in theirs if abs(a - b) < 0.5 * width.value]
    exchange = sum(gaps) * (1.0 / len(ours) + 1.0 / len(theirs))
    certain = distance.model_copy(update={"value": max(abs(distance.value) - exchange, 0.0)})
    return not _distance_clears(certain, width, 0.5)


type _Exchange = tuple[tuple[int, int], ...]
"""Lines of one site, counted from 0, that change places with lines of another."""


class _Pairing(BaseModel):
    """The lines of a fit assigned to its sites in another way.

    Attributes:
        rise (float): Residual sum of squares over that of the fit; negative where it is lower.
        values (dict[str, float]): Every parameter of the model by qualified name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rise: float
    values: dict[str, float]


def _line_weights(site: Doublet | Sextet, line: int) -> dict[SiteQuantity, float]:
    """Write the centre of a line as a weighted sum of the quantities of its site.

    Args:
        site (Doublet | Sextet): The site.
        line (int): The line, from 0.

    Returns:
        dict[SiteQuantity, float]: Weight by quantity.
    """
    if isinstance(site, Doublet):
        return {"isomer_shift": 1.0, "quadrupole_splitting": (-0.5, 0.5)[line]}
    return {
        "isomer_shift": 1.0,
        "hyperfine_field": FIELD_SLOPES[line],
        "quadrupole_shift": float(EPSILON_SIGNS[line]),
    }


def _exchanges(
    fit: FitResult, first: Doublet | Sextet, second: Doublet | Sextet
) -> tuple[tuple[_Exchange, ...], ...]:
    r"""List the exchanges of lines that can turn two sites into two others.

    Four lines make two doublets in three ways, so there are two others. Either follows from
    exchanging one line of each site, or the two lines left over: the sites are the same, their
    names change places.

    The centres of a sextet rest on three quantities. Its outer two lines give the field and
    :math:`\delta + \varepsilon`, the inner four the field and :math:`\delta - \varepsilon`; no
    other split leaves both parts with less than the whole site. So only the outer lines can
    change places as a pair, with those of another sextet or with a doublet; between two sextets
    the exchange of the inner lines gives the same sites with their names changed. Lines of another
    kind, Voigt beside Lorentzian, are not exchanged.

    Args:
        fit (FitResult): The fit.
        first (Doublet | Sextet): One site.
        second (Doublet | Sextet): The other.

    Returns:
        tuple[tuple[_Exchange, ...], ...]: Per other pairing the exchanges that lead to it.
    """
    if isinstance(first, Doublet) and isinstance(second, Doublet):
        return ((((1, 0),), ((0, 1),)), (((1, 1),), ((0, 0),)))
    if line_kind(first) != line_kind(second):
        return ()
    ours, theirs = (
        sorted(range(len(lines)), key=lines.__getitem__)
        for lines in (_line_centers(fit, first), _line_centers(fit, second))
    )
    outer = ((ours[0], theirs[0]), (ours[-1], theirs[-1]))
    if len(ours) != len(theirs):
        return ((outer,),)
    return ((outer, tuple(zip(ours[1:-1], theirs[1:-1], strict=True))),)


def _names_matter(first: Doublet | Sextet, second: Doublet | Sextet) -> bool:
    """Tell whether two sites with their names exchanged are another model.

    Args:
        first (Doublet | Sextet): One site.
        second (Doublet | Sextet): The other.

    Returns:
        bool: True where one site alone has tied depths, or either holds a quantity or a width.
    """
    held = any(
        site.fixed or (isinstance(site, Sextet) and site.fixed_widths) for site in (first, second)
    )
    return held or first.intensities != second.intensities


def _moves_a_site(
    fit: FitResult, first: Doublet | Sextet, second: Doublet | Sextet, exchange: _Exchange
) -> bool:
    """Tell whether an exchange of lines changes the sites by more than their errors.

    Exchanging lines a distance d apart moves the splitting of a doublet by d and its shift by
    d / 2, and the errors of both follow in the same proportion.

    Args:
        fit (FitResult): The fit.
        first (Doublet | Sextet): One site.
        second (Doublet | Sextet): The other.
        exchange (_Exchange): The lines that change places.

    Returns:
        bool: True when two of them lie more than `CLEARANCE` standard errors apart; False where
            the fit gives no error, since `_indistinct` then warns by itself.
    """
    for one, other in exchange:
        terms, constant = _terms_of(fit, first, _line_weights(first, one))
        others, zero = _terms_of(fit, second, _line_weights(second, other))
        negative = {name: -weight for name, weight in others.items()}
        distance = _combine(fit, terms | negative, constant - zero)
        if distance.error is not None and abs(distance.value) > CLEARANCE * distance.error:
            return True
    return False


def _site_from_lines(
    model: FitModel, site: Doublet | Sextet, lines: list[str], values: dict[str, float]
) -> dict[str, float]:
    """Give the free parameters of a site that is made of the given fitted lines.

    The centres are the least-squares sites of the line centres. A common width is the mean
    weighted by the squared depth, as the error of a width goes with one over the depth.

    Args:
        model (FitModel): The fitted model.
        site (Doublet | Sextet): The site; quantities and widths it holds stay as they are.
        lines (list[str]): Ids of the lines that take the place of its own, in their order.
        values (dict[str, float]): Every fitted parameter by qualified name.

    Returns:
        dict[str, float]: By qualified name.
    """
    mapped, own = site_map(site), [f"{site.id}_{line + 1}" for line in range(len(lines))]
    depths = np.array([values[_name(model, line, "amplitude")] for line in lines])
    found: dict[str, float] = {}
    if mapped.varied:
        weights = [_line_weights(site, line) for line in range(len(lines))]
        held = [
            math.fsum(w * float(getattr(site, q)) for q, w in row.items() if q not in mapped.varied)
            for row in weights
        ]
        design = np.array([[row[quantity] for quantity in mapped.varied] for row in weights])
        centers = np.array([values[_name(model, line, "center")] for line in lines])
        fitted = design @ least_squares(design, centers - held) + held
        found |= {_name(model, own[k], "center"): float(fitted[k]) for k in mapped.lines}
    for name, spec in component_parameters(component_by_id(model, own[0])):
        if spec.vary and name not in {"amplitude", "center"}:
            widths = [values[_name(model, line, name)] for line in lines]
            found[_name(model, own[0], name)] = float(
                np.average(widths, weights=depths**2 + np.finfo(np.float64).tiny)
            )
    names = [_name(model, line, "amplitude") for line in own]
    if site.intensities == "free":
        return found | {name: float(depth) for name, depth in zip(names, depths, strict=True)}
    ratio = np.ones(2) if isinstance(site, Doublet) else np.array(POWDER_DEPTHS) / POWDER_DEPTHS[0]
    return found | {names[0]: float(depths @ ratio / (ratio @ ratio))}


class _Frame(BaseModel):
    r"""What every pairing of the lines of one fit is judged with.

    All ties of a lowered `MossbauerModel` are linear, so with the free parameters :math:`p` every
    parameter is :math:`T p + t`.

    Attributes:
        fitted (dict[str, float]): The parameters of the fit by qualified name.
        x (Vector): The unmasked velocities.
        y (Vector): The data there.
        scale (Vector): Their sigma; 1 without one.
        names (tuple[str, ...]): Every parameter by qualified name.
        free (tuple[str, ...]): The varied ones.
        lower (Vector): Their lower bounds.
        upper (Vector): Their upper bounds.
        ties (Vector): :math:`T`, a row per parameter and a column per varied one.
        offset (Vector): :math:`t`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    fitted: dict[str, float]
    x: Vector
    y: Vector
    scale: Vector
    names: tuple[str, ...]
    free: tuple[str, ...]
    lower: Vector
    upper: Vector
    ties: Vector
    offset: Vector


def _frame(fit: FitResult) -> _Frame:
    """Collect the data and the ties of a fit.

    Args:
        fit (FitResult): A fit of a lowered `MossbauerModel`.

    Returns:
        _Frame: The frame.
    """
    model, data = fit.request.model, fit.request.data
    kept = np.ones(len(data.x), dtype=bool)
    kept[list(data.masked)] = False
    specs = dict(parameter_specs(model))
    free = tuple(name for name, spec in specs.items() if spec.vary)
    zero = dict.fromkeys(specs, 0.0) | {n: spec.value for n, spec in specs.items() if not spec.vary}
    base = apply_ties(model, zero)
    moved = [apply_ties(model, zero | {name: 1.0}) for name in free]
    low, high = zip(*((specs[name].min, specs[name].max) for name in free), strict=True)
    return _Frame(
        fitted={p.name: p.value for p in fit.outcome.parameters},
        x=np.asarray(data.x, dtype=np.float64)[kept],
        y=np.asarray(data.y, dtype=np.float64)[kept],
        scale=np.ones(np.count_nonzero(kept))
        if data.sigma is None
        else np.asarray(data.sigma, dtype=np.float64)[kept],
        names=tuple(specs),
        free=free,
        lower=np.array([-math.inf if bound is None else bound for bound in low]),
        upper=np.array([math.inf if bound is None else bound for bound in high]),
        ties=np.array([[one[name] - base[name] for one in moved] for name in specs]),
        offset=np.array([base[name] for name in specs]),
    )


def _curve_and_slopes(
    model: FitModel, values: dict[str, float], x: Vector
) -> tuple[Vector, Vector]:
    """Give a curve of lines on a flat baseline with its derivative in every parameter.

    Args:
        model (FitModel): A lowered `MossbauerModel`.
        values (dict[str, float]): Every parameter by qualified name.
        x (Vector): The velocities.

    Returns:
        tuple[Vector, Vector]: The curve, and one column per parameter in the order of the model,
            as if no parameter were tied.
    """
    from spectrafit.fitting._core import kernel_jacobian  # noqa: PLC0415  # lazy: the core extension loads only when used

    curve, columns = np.zeros(x.size), list[Vector]()
    for component in model.components:
        given = {
            name: values[qualified(component, name)] for name, _ in component_parameters(component)
        }
        if isinstance(component, ConstantBackground):
            columns.append(np.ones(x.size))
            curve += given["c"]
            continue
        meta, matrix = kernel_jacobian(component.kind, given, x)
        slopes = {name: matrix[:, number] for number, name in enumerate(meta.param_names)}
        columns += [slopes[name] for name in given]
        curve += given["amplitude"] * slopes["amplitude"]  # a line is linear in its depth
    return curve, np.column_stack(columns)


def _solved(matrix: Vector, vector: Vector) -> Vector:
    """Solve the normal equations of a step by elimination.

    NumPy's own loops only: the bits do not depend on the thread count, at a fraction of the time
    `least_squares` takes above 25 columns.

    Args:
        matrix (Vector): Symmetric, not negative, with a diagonal of 1 or 0.
        vector (Vector): The right-hand side.

    Returns:
        Vector: The solution; 0 for a parameter that the ones before it already describe.

    Examples:
        >>> _solved(np.array([[1.0, 0.5], [0.5, 1.0]]), np.array([2.0, 2.5])).tolist()
        [1.0, 2.0]
        >>> _solved(np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([2.0, 2.0])).tolist()
        [2.0, 0.0]
    """
    left = np.column_stack([matrix, vector])
    for place in range(vector.size):
        if left[place, place] <= _DEPENDENT:
            left[place] = 0.0
            left[:, place] = 0.0
            continue
        left[place] /= left[place, place]
        others = left[:, place].copy()
        others[place] = 0.0
        left -= others[:, None] * left[place]
    return left[:, -1]


def _settled(fit: FitResult, frame: _Frame, start: dict[str, float]) -> _Pairing:
    """Move recombined lines to the nearby minimum of the residual sum of squares.

    The start differs from the minimum by the noise of the lines only, so a Gauss-Newton step or
    two on the derivatives of the lines is enough and no solver runs. The steps come from the
    normal equations, which many sites need for speed; a step that raises the sum is halved. The
    sum returned is that of the parameters returned, so it is never too low.

    Args:
        fit (FitResult): The fit.
        frame (_Frame): Its data, ties and bounds, which hold here too.
        start (dict[str, float]): The varied parameters by qualified name.

    Returns:
        _Pairing: The parameters and their residual sum of squares over that of the fit.
    """
    model, outcome = fit.request.model, fit.outcome
    point = best = np.array([start[name] for name in frame.free])
    change = np.zeros(best.size)
    lowest = math.inf
    for _ in range(PAIRING_STEPS + 1):
        values = dict(zip(frame.names, (frame.ties @ point + frame.offset).tolist(), strict=True))
        curve, slopes = _curve_and_slopes(model, values, frame.x)
        residual = (frame.y - curve) / frame.scale
        rss = float(residual @ residual)
        gain, enough = lowest - rss, PAIRING_GAIN * rss / max(outcome.dof, 1)
        if gain > 0.0:
            lowest, best = rss, point
            jacobian = slopes / frame.scale[:, None] @ frame.ties
            size = np.linalg.norm(jacobian, axis=0)
            size[size == 0.0] = 1.0
            scaled = jacobian / size
            change = _solved(gram(scaled, scaled), gram(scaled, residual)) / size
        else:
            change = 0.5 * change
        if abs(gain) <= enough:
            break
        point = np.clip(best + change, frame.lower, frame.upper)
    values = dict(zip(frame.names, (frame.ties @ best + frame.offset).tolist(), strict=True))
    return _Pairing(rise=lowest - outcome.rss, values=values)


def _fits_as_well(rise: float, noise: float) -> bool:
    """Tell whether a residual sum of squares is too close to that of the fit to tell them apart.

    Args:
        rise (float): The sum less that of the fit; negative where it is lower.
        noise (float): The variance of one residual: 1 for residuals over their sigma.

    Returns:
        bool: True below `CLEARANCE` squared times the noise.

    Examples:
        >>> _fits_as_well(8.9, 1.0), _fits_as_well(9.0, 1.0), _fits_as_well(9.0, 2.0)
        (True, False, True)
    """
    return rise < CLEARANCE**2 * noise


def _placed_lines(
    fit: FitResult, site: Doublet | Sextet, values: dict[str, float]
) -> list[tuple[float, float]]:
    """Give the line centres of a site by rising velocity, with the errors of the fit.

    Args:
        fit (FitResult): The fit.
        site (Doublet | Sextet): The site.
        values (dict[str, float]): Every parameter by qualified name, of the fit or of a pairing.

    Returns:
        list[tuple[float, float]]: Centre and standard error; 0 for a line that is held.
    """
    lines = []
    for line in range(len(_line_centers(fit, site))):
        error = _combination_of(fit, site, _line_weights(site, line)).error
        center = values[_name(fit.request.model, f"{site.id}_{line + 1}", "center")]
        lines.append((center, 0.0 if error is None else error))
    return sorted(lines)


def _same_sites(
    fit: FitResult,
    sites: tuple[Doublet | Sextet, Doublet | Sextet],
    one: dict[str, float],
    other: dict[str, float],
) -> bool:
    r"""Tell whether two sets of parameters give the same two sites, whatever their names.

    Recombined lines can run back to the sites they were taken from. All points around one minimum
    whose sum lies less than :math:`3^2` above it are within three standard errors of it in every
    line centre, so this is the measure: no line of the sites, or of the sites with their names
    exchanged, is further away than `CLEARANCE` standard errors.

    Args:
        fit (FitResult): The fit, which gives the errors.
        sites (tuple[Doublet | Sextet, Doublet | Sextet]): The two sites.
        one (dict[str, float]): Every parameter by qualified name.
        other (dict[str, float]): The same of the other set.

    Returns:
        bool: True for the same sites.
    """
    here = [_placed_lines(fit, site, one) for site in sites]
    there = [_placed_lines(fit, site, other) for site in sites]
    return any(
        all(
            len(ours) == len(theirs)
            and all(
                abs(a - b) <= max(CLEARANCE * max(first, second), _LINE_ROUNDING)
                for (a, first), (b, second) in zip(ours, theirs, strict=True)
            )
            for ours, theirs in zip(here, order, strict=True)
        )
        for order in (there, there[::-1])
    )


def _other_pairings(
    fit: FitResult, frame: _Frame, first: Doublet | Sextet, second: Doublet | Sextet
) -> tuple[_Pairing, ...]:
    r"""Find the other pairings of the lines of two sites that fit equally well within noise.

    The model with the lines of the sites a and b paired anew has as many free parameters as the
    fit, and its own minimum. It counts as equally good when

    .. math::

        \chi^2_\text{other} - \chi^2_\text{fit} < 3^2,

    the square of `CLEARANCE`; without a sigma of the data :math:`\chi^2` is the residual sum
    over :math:`s^2 = \text{RSS} / \text{dof}`. Two sites whose lines agree in k conditions
    (width; depth where it is tied; for sextets also the field) fit exactly in both pairings. The
    difference is then that of two independent :math:`\chi^2_k`, and reaches 9 in 0.19 % (k = 1),
    :math:`\tfrac{1}{2} e^{-9/2}` = 0.55 % (k = 2) or 1.1 % (k = 3) of spectra. Lines that differ
    by z joint standard errors raise the difference to about :math:`z^2`: it stays below 9 in
    0.4 % of spectra at z = 6, in 4 % at z = 5. Between 3 and 6 the noise decides.

    A width says nothing on a line too weak to show it, which is why the sums are compared and not
    the fitted widths.

    A pairing is left out where it changes no site by more than its errors, or where the lines run
    back to the sites of the fit (`_same_sites`), as those of sextets of nearby fields and of sites
    with held values can. More than two sites are taken in pairs, with every parameter of the
    others free. Not found are a ring of three sites whose every pair is excluded by a held value,
    lines of a sextet that stand by chance where another site needs them, and sites whose lines
    overlap so far that the fit does not give single lines.

    Args:
        fit (FitResult): The fit.
        frame (_Frame): Its data and ties.
        first (Doublet | Sextet): One site.
        second (Doublet | Sextet): The other.

    Returns:
        tuple[_Pairing, ...]: At most two.
    """
    model, fitted = fit.request.model, frame.fitted
    noise = 1.0
    if fit.request.data.sigma is None:
        noise = fit.outcome.rss / max(fit.outcome.dof, 1)
    found: list[_Pairing] = []
    for equivalent in _exchanges(fit, first, second):
        if not all(_moves_a_site(fit, first, second, exchange) for exchange in equivalent):
            continue
        tried: list[_Pairing] = []
        for exchange in equivalent if _names_matter(first, second) else equivalent[:1]:
            ours = [f"{first.id}_{k + 1}" for k in range(len(_line_centers(fit, first)))]
            theirs = [f"{second.id}_{k + 1}" for k in range(len(_line_centers(fit, second)))]
            for one, other in exchange:
                ours[one], theirs[other] = theirs[other], ours[one]
            start = (
                fitted
                | _site_from_lines(model, first, ours, fitted)
                | _site_from_lines(model, second, theirs, fitted)
            )
            pairing = _settled(fit, frame, start)
            known = (fitted, *(earlier.values for earlier in found))
            if _fits_as_well(pairing.rise, noise) and not any(
                _same_sites(fit, (first, second), pairing.values, values) for values in known
            ):
                tried.append(pairing)
        if tried:
            found.append(min(tried, key=lambda pairing: pairing.rise))
    return tuple(found)


def _described(model: FitModel, site: Doublet | Sextet, values: dict[str, float]) -> str:
    """Write a site with the quantities that its line centres give.

    Args:
        model (FitModel): The fitted model.
        site (Doublet | Sextet): The site.
        values (dict[str, float]): Every parameter by qualified name.

    Returns:
        str: Magnitudes for the splitting and the field, whose signs a spectrum does not give.
    """
    count = 2 if isinstance(site, Doublet) else len(FIELD_SLOPES)
    weights = [_line_weights(site, line) for line in range(count)]
    centers = np.array([values[_name(model, f"{site.id}_{k + 1}", "center")] for k in range(count)])
    design = np.array([list(row.values()) for row in weights])
    shift, size, *rest = least_squares(design, centers).tolist()
    text = f"{site.id} with isomer shift {shift:.3f}"
    if isinstance(site, Doublet):
        return f"{text} and quadrupole splitting {abs(size):.3f} mm/s"
    return f"{text}, quadrupole shift {rest[0]:.3f} mm/s and hyperfine field {abs(size):.2f} T"


class _PairedSites(BaseModel):
    """Two sites whose lines can be paired in another way.

    Attributes:
        first (Doublet | Sextet): One site.
        second (Doublet | Sextet): The other.
        pairings (tuple[_Pairing, ...]): The other pairings, at least one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    first: Doublet | Sextet
    second: Doublet | Sextet
    pairings: tuple[_Pairing, ...] = Field(min_length=1)


def _linked(found: list[_PairedSites]) -> list[list[_PairedSites]]:
    """Group the pairs of sites that have a site in common, directly or through others.

    Args:
        found (list[_PairedSites]): The pairs.

    Returns:
        list[list[_PairedSites]]: The groups, by their first pair.
    """
    groups: list[list[_PairedSites]] = []
    for pair in found:
        ids = {pair.first.id, pair.second.id}
        touched = [
            group for group in groups if any(ids & {one.first.id, one.second.id} for one in group)
        ]
        merged = [one for group in touched for one in group]
        groups = [group for group in groups if group not in touched]
        groups.append([*merged, pair])
    return groups


def _pairing_advice(sites: list[Doublet | Sextet]) -> str:
    """Say what can decide between pairings.

    Args:
        sites (list[Doublet | Sextet]): The sites.

    Returns:
        str: One sentence without its full stop.
    """
    quantities = ["isomer shift"]
    if any(isinstance(site, Doublet) for site in sites):
        quantities.append("quadrupole splitting")
    if any(isinstance(site, Sextet) for site in sites):
        quantities.append("quadrupole shift")
    known = f"{', '.join(quantities[:-1])} or {quantities[-1]}"
    free = any(site.intensities == "free" for site in sites)
    return (
        f"What can decide: a known {known}, held in a new fit that starts at the values listed "
        "here for the pairing with that value; a spectrum at another temperature or in an "
        f"applied field{'; line intensities tied for a known reason' if free else ''}"
    )


def _pairing_message(fit: FitResult, group: list[_PairedSites]) -> str:
    """Say which other sites the lines give and what can decide between them.

    Args:
        fit (FitResult): The fit.
        group (list[_PairedSites]): The pairs of sites, linked by sites in common.

    Returns:
        str: For the report. It ranks no pairing, and writes out `SHOWN_PAIRINGS` at most.
    """
    model = fit.request.model
    fitted = {p.name: p.value for p in fit.outcome.parameters}
    sites = _sites_of(group)
    names = [site.id for site in sites]
    this = " beside ".join(_described(model, site, fitted) for site in sites)
    others = [
        " beside ".join(_described(model, site, one.values) for site in (pair.first, pair.second))
        for pair in group
        for one in pair.pairings
    ]
    more = len(others) - SHOWN_PAIRINGS
    hidden = f"; and {more} more" if more > 0 else ""
    step = ", two sites at a time" if len(group) > 1 else ""
    return (
        f"the lines of {', '.join(names[:-1])} and {names[-1]} can be paired into sites in another "
        "way that fits equally well within noise, so the data alone cannot decide between them. "
        f"This fit: {this}. As good within noise, or better{step}: "
        f"{'; or '.join(others[:SHOWN_PAIRINGS])}{hidden}. {_pairing_advice(sites)}"
    )


def _sites_of(group: list[_PairedSites]) -> list[Doublet | Sextet]:
    """List the sites of a group once.

    Args:
        group (list[_PairedSites]): The pairs.

    Returns:
        list[Doublet | Sextet]: In the order of the pairs.
    """
    return list({site.id: site for pair in group for site in (pair.first, pair.second)}.values())


def _shift_warnings(fit: FitResult, model: MossbauerModel) -> list[MossbauerWarning]:
    """Find the sites whose isomer shifts are not told apart, or rest on the start values.

    Two sites get one warning at most, which holds both messages where both cases apply. Sites
    linked by equally good pairings, as many like doublets are, share one more. Beyond
    `MAX_PAIRINGS` nothing is tried, and a warning says so, since the rest is not known.

    Args:
        fit (FitResult): The fit.
        model (MossbauerModel): The sites.

    Returns:
        list[MossbauerWarning]: Of the kind ``indistinct_isomer_shifts``.
    """
    frame = _frame(fit)
    close: dict[tuple[str, ...], list[str]] = {}
    found: list[_PairedSites] = []
    tried = total = 0
    for first, second in combinations(model.sites, 2):
        if _indistinct(fit, first, second):
            message = (
                f"the isomer shifts of {first.id} and {second.id} are not shown to differ by more "
                "than half a line width: the data may hold one site"
            )
            close[first.id, second.id] = [message]
        count = len(_exchanges(fit, first, second))
        total += count
        if total > MAX_PAIRINGS:
            continue
        tried = total
        pairings = _other_pairings(fit, frame, first, second)
        if pairings:
            found.append(_PairedSites(first=first, second=second, pairings=pairings))
    for group in _linked(found):
        ids = tuple(site.id for site in _sites_of(group))
        close.setdefault(ids, []).append(_pairing_message(fit, group))
    warnings = [
        MossbauerWarning(
            kind="indistinct_isomer_shifts", sites=ids, message=". Also, ".join(messages)
        )
        for ids, messages in close.items()
    ]
    if total > MAX_PAIRINGS:
        warnings.append(
            MossbauerWarning(
                kind="indistinct_isomer_shifts",
                sites=tuple(site.id for site in model.sites),
                message=f"only {tried} of the {total} ways to exchange lines between two sites "
                "were tried, so further sites may fit equally well: fit fewer sites, or hold "
                "known values",
            )
        )
    return warnings


def read_sites(
    fit: FitResult,
    model: MossbauerModel,
    calibrated: ReportedPreview[VelocityCalibration] | None = None,
) -> MossbauerReading:
    """Give the isomer shift, splittings, field and widths of the sites of a fit.

    A doublet whose splitting looks resolved is refitted with the splitting held at the limit,
    once, or up to three times with free intensities. The lines of every two sites are paired in the
    other ways that are possible, without a refit. The warning ``indistinct_isomer_shifts`` says in
    its message which case it found: shifts too close to tell two sites, other sites that fit
    equally well, or both. Many like sites share one message, and at most `MAX_PAIRINGS` pairings
    are tried.

    Args:
        fit (FitResult): A fit of ``model.fit_model()``.
        model (MossbauerModel): The sites, as they were lowered for the fit.
        calibrated (ReportedPreview[VelocityCalibration] | None): The output of the step
            ``calibrate_velocity`` whose signal was fitted; its uncertainty then enters every
            velocity. A model that holds an isomer shift, or another quantity at a value but
            zero, has no calibrated sigma, since it cannot follow the axis. None for a spectrum
            whose axis was never calibrated.

    Returns:
        MossbauerReading: The sites and the typed warnings. Without a calibration the isomer
            shifts are relative to the recorded zero and a warning says so.

    Raises:
        MossbauerError: If the fit is of another model or of another axis than the calibrated
            one, or its axis is not in mm/s.
    """  # noqa: DOC502  # raised by _require_same_fit
    _require_same_fit(fit, model, calibrated)
    calibration = None if calibrated is None else calibrated.report
    if calibration is not None and not _rescales(model):
        calibration = calibration.model_copy(update={"gain_sigma": None, "offset_sigma": None})
    warnings = [warning for site in model.sites for warning in _site_warnings(fit, site)]
    warnings += _shift_warnings(fit, model)
    if calibration is None:
        warnings.append(
            MossbauerWarning(
                kind="uncalibrated_isomer_shift",
                sites=tuple(site.id for site in model.sites),
                message="the velocity axis is not calibrated, so the isomer shifts are not "
                "relative to alpha-iron: run calibrate_velocity on a spectrum of the standard",
            )
        )
    else:
        warnings += calibration.warnings
    return MossbauerReading(
        zero="uncalibrated" if calibration is None else "alpha_iron",
        sites=tuple(_site_reading(fit, site, calibration) for site in model.sites),
        warnings=tuple(warnings),
    )


def _same_spectrum(data: FitData, signal: SignalDocument) -> bool:
    return np.array_equal(data.x, signal.axis) and np.array_equal(
        np.asarray(data.y, dtype=np.float64), signal.values, equal_nan=True
    )


def _require_same_fit(
    fit: FitResult,
    model: MossbauerModel,
    calibrated: ReportedPreview[VelocityCalibration] | None,
) -> None:
    """Refuse a fit that the model or the calibration does not belong to.

    Args:
        fit (FitResult): The fit.
        model (MossbauerModel): The sites.
        calibrated (ReportedPreview[VelocityCalibration] | None): The calibrated spectrum.

    Raises:
        MossbauerError: If ``model`` is no site model, or the model, the unit or the axis differs.
    """
    if not isinstance(model, MossbauerModel):
        problem = f"the sites are a MossbauerModel, not a {type(model).__name__}"
        raise MossbauerError(problem, "pass the MossbauerModel itself, not its fit_model()")
    if fit.request.model != model.fit_model():
        problem = "the fit is not a fit of these sites"
        raise MossbauerError(problem, "fit the spectrum with model.fit_model() of the same model")
    data = fit.request.data
    if data.axis_unit != VELOCITY_UNIT:
        problem = f"the fitted axis is in {shorten(data.axis_unit)}, not in mm/s"
        raise MossbauerError(problem, "read the spectrum with axis_unit mm/s")
    if calibrated is not None and not _same_spectrum(data, calibrated.signal):
        problem = "the fitted spectrum is not the calibrated one"
        raise MossbauerError(problem, "fit the signal that calibrate_velocity made")


class Decomposition(BaseModel):
    """One site model of a spectrum with its fit, as `compare_decompositions` takes it.

    Attributes:
        name (str): What the report calls the model.
        model (MossbauerModel): The sites.
        fit (FitResult): The fit of ``model.fit_model()``.
        calibrated (ReportedPreview[VelocityCalibration] | None): As in `read_sites`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    name: str = Field(min_length=1)
    model: MossbauerModel
    fit: FitResult
    calibrated: ReportedPreview[VelocityCalibration] | None = None


class SiteShare(BaseModel):
    """How much of the absorption of a model a site takes.

    Attributes:
        site (str): The site.
        share (float): Its area over that of all sites, 0 to 1.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    site: str
    share: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class DecompositionReading(BaseModel):
    """What one model makes of the spectrum.

    Attributes:
        name (str): The model.
        reading (MossbauerReading): Its sites and warnings.
        shares (tuple[SiteShare, ...] | None): The area of each site, in the order of the model;
            None where the fit gives a line no area or an area of the wrong sign.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    reading: MossbauerReading
    shares: tuple[SiteShare, ...] | None


class DecompositionReport(BaseModel):
    """Several site models of one spectrum side by side.

    Attributes:
        unique (Literal[False]): Whether the spectrum gives one decomposition. It never does:
            two models that both describe it are the counterexample, and a lower criterion
            says how well a model describes the counts, not which sites the sample holds.
        conclusion (str): The same as a sentence for the report.
        models (tuple[DecompositionReading, ...]): The models in the order given.
        statistics (ExperimentReport): Misfit, free parameters and criterion of each model.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    unique: Literal[False] = False
    conclusion: str = Field(min_length=1)
    models: tuple[DecompositionReading, ...] = Field(min_length=2)
    statistics: ExperimentReport


def _shares(fit: FitResult, model: MossbauerModel) -> tuple[SiteShare, ...] | None:
    """Give the part of the absorption area each site takes.

    Args:
        fit (FitResult): The fit.
        model (MossbauerModel): The sites.

    Returns:
        tuple[SiteShare, ...] | None: The shares, which sum to 1; None without an area for every
            line, or with a line that points up.
    """
    areas: list[float] = []
    for site in model.sites:
        total = 0.0
        for line in range(len(_line_centers(fit, site))):
            entry = fit.outcome.derived_entry(f"{site.id}_{line + 1}", "area")
            if entry is None or not entry.value <= 0.0:
                return None
            total -= entry.value
        areas.append(total)
    whole = math.fsum(areas)
    if not whole > 0.0:
        return None
    return tuple(
        SiteShare(site=site.id, share=min(area / whole, 1.0))
        for site, area in zip(model.sites, areas, strict=True)
    )


def _require_comparable(decompositions: Sequence[Decomposition]) -> None:
    """Refuse models that are no alternatives for one spectrum.

    Args:
        decompositions (Sequence[Decomposition]): The models.

    Raises:
        MossbauerError: If there are fewer than two, two have one spectrum model, or their fits
            read different data.
    """
    if len(decompositions) < _MIN_MODELS:
        problem = "a comparison of decompositions needs two site models"
        raise MossbauerError(problem, "fit the spectrum with a second set of sites")
    if len({given.fit.request.data.model_dump_json() for given in decompositions}) > 1:
        problem = "the site models were fitted to different data"
        raise MossbauerError(problem, "fit every model to the same spectrum, sigma and mask")
    if any(a.model == b.model for a, b in combinations(decompositions, 2)):
        problem = "two of the decompositions are the same site model"
        raise MossbauerError(problem, "give models with different sites")


def compare_decompositions(decompositions: Sequence[Decomposition]) -> DecompositionReport:
    """Compare several site models of one spectrum without naming one as the true one.

    A sum of lines can be split into sites in more than one way, and the spectrum alone does not
    choose. The report therefore gives the sites and area shares of every model next to misfit,
    free parameters and criterion, and always says that the decomposition is not unique.

    Args:
        decompositions (Sequence[Decomposition]): At least two different site models, each with
            its fit of the same spectrum.

    Returns:
        DecompositionReport: The models in the order given.

    Raises:
        MossbauerError: If the fits are not of these models, of different data, or two names or
            models are the same.
    """
    _require_comparable(decompositions)
    models = tuple(
        DecompositionReading(
            name=given.name,
            reading=read_sites(given.fit, given.model, given.calibrated),
            shares=_shares(given.fit, given.model),
        )
        for given in decompositions
    )
    try:
        statistics = experiment_report(
            [
                ExperimentRun(name=d.name, result=d.fit, stationarity=d.fit.stationarity)
                for d in decompositions
            ]
        )
    except ExperimentError as error:
        raise MossbauerError(error.problem, error.next_step) from error
    return DecompositionReport(
        conclusion=f"The decomposition is not unique: {len(models)} site models of this one "
        "spectrum are compared, and the spectrum alone does not say which sites the sample "
        "holds. A lower criterion means a better description of the counts for the number of "
        "free parameters, not the true model. A choice needs other evidence, such as spectra "
        "at other temperatures or in an applied field.",
        models=models,
        statistics=statistics,
    )


def _shown(value: SiteValue | HyperfineField | None) -> str:
    """Write a quantity of a site for a table cell.

    Args:
        value (SiteValue | HyperfineField | None): The quantity; None for one the site lacks.

    Returns:
        str: The number with sigma and unit; a field also with its constant.
    """
    if value is None:
        return "-"
    unit = None if value.unit == "1" else value.unit
    text = render(format_value(value.value, value.sigma, unit=unit), "paren")
    if isinstance(value, HyperfineField):
        return f"{text} at {value.conversion.tesla_per_mm_s:.4f} T/(mm/s)"
    return text


def render_sites_markdown(
    reading: MossbauerReading,
    shares: tuple[SiteShare, ...] | None = None,
    *,
    annotations: AnnotationLog | None = None,
) -> str:
    """Write the sites of a reading as a Markdown table with its warnings.

    Every field stands next to the constant it was converted with, whose source is named below
    the table.

    Args:
        reading (MossbauerReading): The sites.
        shares (tuple[SiteShare, ...] | None): Their area shares, if known.
        annotations (AnnotationLog | None): The annotation log of the project the sites comes from;
            a reading does not know its project, so without the argument there is no log.

    Returns:
        str: The table, one line per source of a constant and one per warning; then the entries of
            the log as HTML comments, which a renderer does not show.
    """
    header = (
        "site",
        "kind",
        "isomer shift",
        "quadrupole splitting",
        "quadrupole shift",
        "hyperfine field",
        "line width",
        "Gaussian width",
        "area share",
    )
    areas = {share.site: f"{100.0 * share.share:.1f} %" for share in shares or ()}
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for site in reading.sites:
        cells = (
            site.id,
            site.kind,
            _shown(site.isomer_shift),
            _shown(site.quadrupole_splitting),
            _shown(site.quadrupole_shift),
            _shown(site.hyperfine_field),
            _shown(site.linewidth),
            _shown(site.gaussian_width),
            areas.get(site.id, "-"),
        )
        lines.append("| " + " | ".join(cells) + " |")
    fields = [site.hyperfine_field for site in reading.sites if site.hyperfine_field is not None]
    sources = dict.fromkeys(field.conversion.source for field in fields)
    notes = [f"- field constant: {source}" for source in sources]
    notes += [f"- {warning.kind}: {warning.message}" for warning in reading.warnings]
    text = "\n".join([*lines, *([""] if notes else []), *notes]) + "\n"
    return with_log_markdown(text, annotations)


def render_decompositions_markdown(
    report: DecompositionReport, *, annotations: AnnotationLog | None = None
) -> str:
    """Write a comparison of site models as Markdown: the conclusion first, then the numbers.

    Args:
        report (DecompositionReport): The comparison.
        annotations (AnnotationLog | None): The annotation log of the project the fits comes from;
            a report does not know its project, so without the argument there is no log.

    Returns:
        str: The conclusion, a table of misfit and criterion, and the sites of each model; then the
            entries of the log as HTML comments, which a renderer does not show.
    """
    lines = [
        report.conclusion,
        "",
        "| model | sites | free parameters | chi-square | criterion | difference |",
        "|" + " --- |" * 6,
    ]
    for model, row in zip(report.models, report.statistics.rows, strict=True):
        chi2, aic, delta = (
            "-" if number is None else render(format_value(number, NotGiven()), "columns")
            for number in (row.chi2, row.aic, row.delta_aic)
        )
        name = model.name.replace("|", "\\|")
        cells = (name, len(model.reading.sites), row.n_free, chi2, aic, delta)
        lines.append("| " + " | ".join(str(cell).split("\t")[0] for cell in cells) + " |")
    reasons = [f"- {row.name}: {row.reason}" for row in report.statistics.rows if row.rank is None]
    lines += [""] * bool(reasons) + reasons
    for model in report.models:
        table = render_sites_markdown(model.reading, model.shares).rstrip("\n")
        lines += ["", f"### {model.name}", "", table]
    return with_log_markdown("\n".join(lines) + "\n", annotations)
