r"""The zero of an energy-loss axis from the elastic line of each spectrum.

In a RIXS spectrum the elastic line lies where the emitted energy equals the incident energy.
`find_elastic_line` finds it, fits one Gaussian on a background to it and gives its centre with a
standard uncertainty; `loss_spectrum` puts the spectrum on the axis

.. math:: E_\mathrm{loss} = E_\mathrm{elastic} - E_\mathrm{out},

so an energy loss is positive. Every spectrum gets its own zero from its own line. The uncertainty
of the zero is an error common to all points of the axis: `LossSpectrum.signal` stores it as the
condition `ELASTIC_LINE`, with its sigma, and no point's own sigma is changed.

Which line is the elastic one: nothing emits above the incident energy (energy gain at low loss is
neglected), so it is the peak at the highest emitted energy. Where the incident energy is known,
as the condition ``incident_energy`` in the unit of the axis or as ``ElasticSearch.expected``, the
peak must also lie within ``max_offset`` of it. Without it the rule alone decides, and the result
says so with a warning, since a spectrum whose elastic line is too weak to be found would be put
on the zero of another line.

How good the centre can be: for a Gaussian of height :math:`A` and width :math:`s` on points
:math:`d` apart with noise :math:`\sigma` per point, no unbiased estimate has a variance below
:math:`2 s \sigma^2 d / (\sqrt{\pi} A^2)`. A line of 1000 counts and a width of 3 pixels is thus
known to about 0.06 pixels at best when every point has the noise of its top.

The window is given as half its width and named so. A background is fitted with the line, since a
slope under it moves the centre. The line is chosen by a threshold in units of the noise. The zero
keeps its uncertainty. The values are not divided by the height of the line.
"""

import math
from typing import Annotated, Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

from spectrafit.errors import SpectraFitError, shorten
from spectrafit.fitting.run import fit_data_from_signal, fit_spectrum
from spectrafit.fitting.seed import (
    MexicanHatDetector,
    NoiseEstimate,
    PeakFinding,
    PeakStart,
    find_peaks,
    unmasked_xy,
)
from spectrafit.fitting.types import FitData, FitRequest, FitResult
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    qualified,
)
from spectrafit.project.conditions import ELASTIC_LINE, Condition
from spectrafit.project.hashing import (
    ContentHash,
    content_hash,
    is_known_by,
    recorded_plan_hash,
)
from spectrafit.project.tiers import (
    OperationRef,
    PreparedSignal,
    RawSignal,
    birge_of,
    masked_of,
    n_contrib_of,
    sigma_correlated_of,
)
from spectrafit.project.uncertainty import Sigma
from spectrafit.reading.detector_spectrum import INCIDENT_ENERGY
from spectrafit.schema import canonical_json

type SignalDocument = RawSignal | PreparedSignal
"""A stored signal: raw or prepared."""

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

type Finite = Annotated[float, Field(allow_inf_nan=False)]
type LineBackground = Literal["linear", "constant", "none"]
"""What is fitted under the line."""

type LineWarningKind = Literal[
    "no_sigma",
    "elastic_line_assumed",
    "off_incident_energy",
    "neighbour_in_window",
    "poor_fit",
    "undersampled",
    "no_uncertainty",
]

ENERGY_UNITS: Final = ("meV", "eV", "keV")
"""Units of an axis that is an energy, so that a difference on it is an energy loss."""

DEFAULT_MAX_OFFSET: Final = 2.0
"""Largest distance of the elastic line from the incident energy, in axis units."""

WINDOW_WIDTHS: Final = 4.0
"""Default half width of the fit window, in Gaussian widths of the line as found."""

_MIN_WINDOW_STEPS: Final = 4.0
_MIN_DEPTH: Final = 3.0  # standard errors by which the height of a fitted line must clear zero
_MIN_WIDTH_STEPS: Final = 0.5  # below this Gaussian width the pixels do not resolve the line
_FWHM: Final = 2.0 * math.sqrt(2.0 * math.log(2.0))  # of a Gaussian, in its widths
_EXCESS: Final = 3.0  # normal deviations at which a chi-squared counts as too large


class AxisError(SpectraFitError, ValueError):
    """A spectrum gives no energy axis or no zero: the line, its fit or the input is unusable."""


class LineWarning(BaseModel):
    """A typed warning about a fitted line.

    Attributes:
        kind (LineWarningKind): What is wrong.
        message (str): One sentence for the report.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: LineWarningKind
    message: str = Field(min_length=1)


class ElasticSearch(BaseModel):
    """How the elastic line is found and fitted; lengths are in the unit of the axis.

    Attributes:
        expected (float | None): Where the line should be; None takes the condition
            ``incident_energy`` of the spectrum if its unit is that of the axis.
        max_offset (PositiveFloat): Largest accepted distance from there.
        half_window (PositiveFloat | None): Half the width of the fit window; None takes
            `WINDOW_WIDTHS` times the width of the line as found, at least four points.
        background (LineBackground): What is fitted under the line.
        finding (PeakFinding): The peak finder; its threshold is in units of the noise.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    expected: float | None = Field(default=None, allow_inf_nan=False)
    max_offset: PositiveFloat = Field(default=DEFAULT_MAX_OFFSET, allow_inf_nan=False)
    half_window: PositiveFloat | None = Field(default=None, allow_inf_nan=False)
    background: LineBackground = "linear"
    finding: PeakFinding = PeakFinding()


class LineFit(BaseModel):
    """One Gaussian line fitted in a window; lengths are in the unit of the axis.

    Attributes:
        source (ContentHash): Content id of the spectrum.
        axis_unit (str): Unit of the axis.
        center (Finite): The centre.
        center_sigma (PositiveFloat | None): Its standard uncertainty; None if there is none. It is
            scaled by the root of the reduced chi-squared where that is too large for noise.
        width (PositiveFloat): Gaussian width (standard deviation, not FWHM).
        height (Finite): Height above the background.
        lower (Finite): Lower end of the window; the ends themselves are not fitted.
        upper (Finite): Upper end of the window.
        background (LineBackground): What was fitted under the line.
        points (int): Points fitted.
        reduced_chi2 (Finite | None): Of the fit; None without sigma or degrees of freedom.
        warnings (tuple[LineWarning, ...]): What limits the numbers.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: ContentHash
    axis_unit: str = Field(min_length=1)
    center: Finite
    center_sigma: PositiveFloat | None = Field(default=None, allow_inf_nan=False)
    width: PositiveFloat = Field(allow_inf_nan=False)
    height: Finite
    lower: Finite
    upper: Finite
    background: LineBackground
    points: int = Field(ge=1)
    reduced_chi2: Finite | None = None
    warnings: tuple[LineWarning, ...] = ()

    @model_validator(mode="after")
    def _center_inside(self) -> Self:
        """Require the centre inside the window.

        Returns:
            Self: The unchanged fit.

        Raises:
            ValueError: If it is not.
        """
        if not self.lower < self.center < self.upper:
            message = "the centre of a line lies inside its window"
            raise ValueError(message)
        return self


class LossSpectrum(BaseModel):
    """A spectrum on the energy-loss axis.

    Attributes:
        signal (PreparedSignal): The spectrum, loss ascending; its condition `ELASTIC_LINE` is
            the zero with its sigma.
        zero (LineFit): The elastic line the zero comes from, with its warnings.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    signal: PreparedSignal
    zero: LineFit


def chi2_is_excessive(chi2: float, dof: float) -> bool:
    r"""Tell whether a chi-squared is too large for noise, by the Wilson-Hilferty transform.

    :math:`(\chi^2/\nu)^{1/3}` is close to normal with mean :math:`1 - 2/(9\nu)` and variance
    :math:`2/(9\nu)`; more than three deviations above counts as excessive.

    Args:
        chi2 (float): The chi-squared.
        dof (float): Its degrees of freedom; they need not be a whole number.

    Returns:
        bool: False below one degree of freedom.

    Examples:
        >>> chi2_is_excessive(30.0, 30), chi2_is_excessive(80.0, 30), chi2_is_excessive(5.0, 0)
        (False, True, False)
    """
    if dof < 1:
        return False
    variance = 2.0 / (9.0 * dof)
    return math.cbrt(chi2 / dof) - (1.0 - variance) > _EXCESS * math.sqrt(variance)


def _ascending(data: FitData) -> tuple[Vector, Vector, Vector | None]:
    """Give the unmasked points of a spectrum by ascending axis.

    Args:
        data (FitData): The spectrum.

    Returns:
        tuple[Vector, Vector, Vector | None]: Axis, values and sigma or None.

    Raises:
        AxisError: If fewer than two points are unmasked or the axis repeats or turns.
    """
    x, y = unmasked_xy(data)
    sigma = None
    if data.sigma is not None:
        kept = np.ones(len(data.x), dtype=bool)
        kept[list(data.masked)] = False
        sigma = np.asarray(data.sigma, dtype=np.float64)[kept]
    if x.size > 1 and x[0] > x[-1]:
        x, y, sigma = x[::-1], y[::-1], None if sigma is None else sigma[::-1]
    if x.size <= 1 or not (np.diff(x) > 0.0).all():
        problem = "the spectrum has no two unmasked points on an axis that rises or falls"
        raise AxisError(problem, "check the axis and the mask of the spectrum")
    return x, y, sigma


def line_candidates(signal: SignalDocument, finding: PeakFinding) -> tuple[PeakStart, ...]:
    """Find the peaks of a spectrum that stand out from the noise at their own place.

    The peak finder compares with one noise level for the whole spectrum. Counts scatter more on
    top of a strong line, where a ripple can pass that level. So with a sigma the prominence, which
    is read off a moving average, must also reach the threshold in units of the noise that average
    has at the place of the peak.

    Args:
        signal (SignalDocument): The spectrum.
        finding (PeakFinding): Detector and threshold.

    Returns:
        tuple[PeakStart, ...]: By ascending axis; ``index`` counts the unmasked points in that
            order.

    Raises:
        SeedError: If the spectrum is too short for the peak finder.
        AxisError: If it has no usable axis.
    """  # noqa: DOC502  # raised by find_peaks and _ascending
    x, y, sigma = _ascending(fit_data_from_signal(signal))
    noise = None
    if np.ptp(y) > 0.0 and sigma is not None:
        noise = NoiseEstimate(sigma=float(np.median(sigma)), n_used=int(y.size))
    elif np.ptp(y) == 0.0:
        return ()
    peaks = find_peaks(x, y, finding=finding, noise=noise).peaks
    if sigma is None:
        return peaks
    detector = finding.detector
    averaged = 5 if isinstance(detector, MexicanHatDetector) else detector.smooth_points
    limit = finding.prominence_sigma / math.sqrt(averaged)
    return tuple(p for p in peaks if p.prominence >= limit * sigma[p.index])


def _model(background: LineBackground, start: PeakStart, level: float) -> FitModel:
    """Build the line on its background, on an axis whose zero is the expected centre.

    Args:
        background (LineBackground): What lies under the line.
        start (PeakStart): Height and width to start from.
        level (float): Start of the background.

    Returns:
        FitModel: The model; the line has the id ``line``.
    """
    line = GaussianPeak(
        id="line",
        amplitude=ParameterSpec(value=start.height),
        center=ParameterSpec(value=0.0),
        sigma=ParameterSpec(value=start.sigma),
    )
    match background:
        case "linear":
            under = LinearBackground(
                id="under", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=level)
            )
            return FitModel(components=(line, under))
        case "constant":
            return FitModel(
                components=(line, ConstantBackground(id="under", c=ParameterSpec(value=level)))
            )
        case "none":
            return FitModel(components=(line,))


def fit_line(
    signal: SignalDocument,
    start: PeakStart,
    window: tuple[float, float],
    background: LineBackground = "linear",
    *,
    notes: tuple[LineWarning, ...] = (),
) -> LineFit:
    """Fit one Gaussian line on a background to the points strictly inside a window.

    The fit runs on the axis minus ``start.center``, so that the background and the centre are
    not strongly correlated far from zero.

    Args:
        signal (SignalDocument): The spectrum; its sigma weights the points if it has one.
        start (PeakStart): Centre, height and width to start from.
        window (tuple[float, float]): Lower and upper end on the axis.
        background (LineBackground): What is fitted under the line.
        notes (tuple[LineWarning, ...]): Warnings about how the line was chosen, to add.

    Returns:
        LineFit: The line, with a warning for a spectrum without sigma, a fit worse than the
            noise, a line narrower than half a point and a missing uncertainty.

    Raises:
        AxisError: If the window has too few points, the fit fails or ends where the residuals can
            still fall (`StationarityCheck`), or what it finds is no line above the background
            with its centre inside the window.
    """
    data = fit_data_from_signal(signal)
    x, y, sigma = _ascending(data)
    inside = (x > window[0]) & (x < window[1])
    x, y = x[inside], y[inside]
    level = float(min(y[0], y[-1])) if y.size else 0.0
    model = _model(background, start, level)
    free = {"linear": 5, "constant": 4, "none": 3}[background]
    if x.size <= free:
        problem = f"the window holds {x.size} points, a line with its background needs {free + 1}"
        raise AxisError(problem, "widen half_window or choose a simpler background")
    cut = FitData(
        x=tuple((x - start.center).tolist()),
        y=tuple(y.tolist()),
        sigma=None if sigma is None else tuple(sigma[inside].tolist()),
        axis_unit=data.axis_unit,
        value_unit=data.value_unit,
    )
    fit = fit_spectrum(FitRequest(model=model, data=cut))
    names = {p: qualified(fit.request.model.components[0], p) for p in _LINE_PARAMETERS}
    values = {p.name: p.value for p in fit.outcome.parameters}
    center = start.center + values[names["center"]]
    width, height = abs(values[names["sigma"]]), values[names["amplitude"]]
    depth = fit.sigmas.of(names["amplitude"]).sigma
    if (
        not (fit.outcome.success and fit.stationarity.passed)
        or not window[0] < center < window[1]
        or not height > (_MIN_DEPTH * depth.value if isinstance(depth, Sigma) else 0.0)
        or not 0.0 < width < window[1] - window[0]
    ):
        problem = f"no line could be fitted near {start.center:.6g} {data.axis_unit}"
        raise AxisError(problem, "check the window, or name another place as expected")
    shown = fit.sigmas.of(names["center"]).sigma
    center_sigma = shown.value if isinstance(shown, Sigma) else None
    reduced = _reduced_chi2(fit)
    if center_sigma is not None and reduced is not None and _is_poor(fit):
        center_sigma *= math.sqrt(reduced)
    return LineFit(
        source=content_hash(signal),
        axis_unit=data.axis_unit,
        center=center,
        center_sigma=center_sigma,
        width=width,
        height=height,
        lower=window[0],
        upper=window[1],
        background=background,
        points=int(x.size),
        reduced_chi2=reduced,
        warnings=(*_fit_warnings(fit, center_sigma, width, float(np.median(np.diff(x)))), *notes),
    )


_LINE_PARAMETERS: Final = ("center", "sigma", "amplitude")


def _reduced_chi2(fit: FitResult) -> float | None:
    """Give the reduced chi-squared of a weighted fit.

    Args:
        fit (FitResult): The fit.

    Returns:
        float | None: None without sigma or degrees of freedom.
    """
    if fit.request.data.sigma is None or fit.outcome.dof < 1:
        return None
    return fit.outcome.rss / fit.outcome.dof


def _is_poor(fit: FitResult) -> bool:
    # a weighted fit that leaves more than the noise
    weighted = fit.request.data.sigma is not None
    return weighted and chi2_is_excessive(fit.outcome.rss, fit.outcome.dof)


def _fit_warnings(
    fit: FitResult, center_sigma: float | None, width: float, step: float
) -> tuple[LineWarning, ...]:
    """List what limits the numbers of a line fit.

    Args:
        fit (FitResult): The fit.
        center_sigma (float | None): The uncertainty of the centre.
        width (float): The Gaussian width.
        step (float): Median distance of the points.

    Returns:
        tuple[LineWarning, ...]: The warnings.
    """
    found: list[LineWarning] = []
    if center_sigma is None:
        message = "the fit gives no uncertainty of the centre, so the axis has none for its zero"
        found.append(LineWarning(kind="no_uncertainty", message=message))
    if fit.request.data.sigma is None:
        message = (
            "the spectrum has no sigma: the uncertainty of the centre assumes the same noise at "
            "every point, which is too small for counts; read them with noise = counts"
        )
        found.append(LineWarning(kind="no_sigma", message=message))
    elif _is_poor(fit):
        message = (
            f"the line fit has a reduced chi-squared of {fit.outcome.rss / fit.outcome.dof:.3g}: "
            "the line is no single Gaussian or has a hidden neighbour; the uncertainty of its "
            "centre was scaled up by the root of that number and may still be too small"
        )
        found.append(LineWarning(kind="poor_fit", message=message))
    if width < _MIN_WIDTH_STEPS * step:
        message = "the line is narrower than its points resolve, so its centre is uncertain"
        found.append(LineWarning(kind="undersampled", message=message))
    return tuple(found)


def default_half_window(start: PeakStart, step: float) -> float:
    """Give the default half width of the window around a line.

    Args:
        start (PeakStart): The line as found.
        step (float): Median distance of the points.

    Returns:
        float: `WINDOW_WIDTHS` widths, at least a little over four points.
    """
    return max(WINDOW_WIDTHS * start.sigma, (_MIN_WINDOW_STEPS + 0.5) * step)


def _expected_place(signal: SignalDocument, search: ElasticSearch) -> float | None:
    """Give the energy at which the elastic line is expected.

    Args:
        signal (SignalDocument): The spectrum.
        search (ElasticSearch): Its ``expected`` goes first.

    Returns:
        float | None: None where neither the search nor a condition in the unit of the axis says.
    """
    if search.expected is not None:
        return search.expected
    for condition in signal.conditions:
        if condition.name == INCIDENT_ENERGY and condition.unit == signal.axis_unit:
            return condition.value
    return None


def find_elastic_line(signal: SignalDocument, search: ElasticSearch | None = None) -> LineFit:
    """Find the elastic line of a spectrum on an energy axis and fit its centre.

    Args:
        signal (SignalDocument): The spectrum over emitted energy.
        search (ElasticSearch | None): How to look for it; None for the defaults.

    Returns:
        LineFit: The line. It warns when no incident energy confirms that the line is the elastic
            one, when the line lies more than its full width from that energy, and when another peak
            cut the window short.

    Raises:
        AxisError: If the axis is no energy, is a loss axis already, no peak stands out, or none
            lies within ``max_offset`` of the incident energy.
    """
    options = search if search is not None else ElasticSearch()
    _require_energy_axis(signal)
    peaks = line_candidates(signal, options.finding)
    expected = _expected_place(signal, options)
    near = tuple(
        p for p in peaks if expected is None or abs(p.center - expected) <= options.max_offset
    )
    if not near:
        where = "" if expected is None else f" within {options.max_offset:g} of {expected:.6g}"
        problem = f"no peak stands out from the noise{where}, so there is no elastic line"
        raise AxisError(problem, "check the incident energy and max_offset, or lower the threshold")
    line = near[-1]
    step = float(np.median(np.abs(np.diff(signal.axis))))
    half = options.half_window or default_half_window(line, step)
    window, cut = _window_beside(line, peaks, half)
    found: list[LineWarning] = []
    if cut:
        message = (
            "another peak lies inside the window, which was cut halfway to it; its flank can still "
            "pull the centre by more than the uncertainty says"
        )
        found.append(LineWarning(kind="neighbour_in_window", message=message))
    if expected is None:
        message = (
            "no incident energy is known in the unit of the axis: the line at the highest "
            "emitted energy was taken as the elastic one"
        )
        found.append(LineWarning(kind="elastic_line_assumed", message=message))
    elif abs(line.center - expected) > _FWHM * line.sigma:
        message = (
            f"the line lies {abs(line.center - expected):.3g} from the incident energy, more than "
            "its own full width: check the calibration and that it is the elastic line"
        )
        found.append(LineWarning(kind="off_incident_energy", message=message))
    return fit_line(signal, line, window, options.background, notes=tuple(found))


def _require_energy_axis(signal: SignalDocument) -> None:
    """Refuse a spectrum that has no emitted-energy axis.

    Args:
        signal (SignalDocument): The spectrum.

    Raises:
        AxisError: If its unit is no energy or its axis is an energy loss already.
    """
    if signal.axis_unit not in ENERGY_UNITS:
        problem = f"the axis is in {shorten(signal.axis_unit)}, an energy loss needs an energy"
        raise AxisError(problem, "calibrate the detector axis first (detector_axis)")
    if any(condition.name == ELASTIC_LINE for condition in signal.conditions):
        problem = "the spectrum is on an energy-loss axis already"
        raise AxisError(problem, "start from the spectrum over emitted energy")


def _window_beside(
    line: PeakStart, peaks: tuple[PeakStart, ...], half: float
) -> tuple[tuple[float, float], bool]:
    """Give the window around a line, cut halfway to a peak that lies inside it.

    Args:
        line (PeakStart): The line.
        peaks (tuple[PeakStart, ...]): All peaks of the spectrum, the line among them.
        half (float): Half the width of the window.

    Returns:
        tuple[tuple[float, float], bool]: The two ends, and whether one was cut.
    """
    lower, upper = line.center - half, line.center + half
    others = [p.center for p in peaks if p.index != line.index and lower < p.center < upper]
    lower = max([lower, *(0.5 * (line.center + c) for c in others if c < line.center)])
    upper = min([upper, *(0.5 * (line.center + c) for c in others if c > line.center)])
    return (lower, upper), bool(others)


def on_new_axis(  # noqa: PLR0913  # one keyword per stored field that a new axis changes
    signal: SignalDocument,
    axis: Vector,
    *,
    axis_unit: str,
    operation: OperationRef,
    outside: npt.NDArray[np.bool_] | None = None,
    parents: tuple[str, ...] = (),
    conditions: tuple[Condition, ...] = (),
) -> PreparedSignal:
    """Put a spectrum on another axis, point by point, and order it by the new axis.

    No value is interpolated or scaled: a value stays what was measured in its pixel, also where
    the new axis has uneven steps. Sigma, mask, contributions and declarations go along.

    Args:
        signal (SignalDocument): The spectrum.
        axis (Vector): One new axis value per point, strictly rising or falling.
        axis_unit (str): Its unit.
        operation (OperationRef): What made the axis.
        outside (npt.NDArray[np.bool_] | None): Points to mask beside those masked already.
        parents (tuple[str, ...]): Documents the axis comes from, beside the spectrum itself.
        conditions (tuple[Condition, ...]): Conditions to add.

    Returns:
        PreparedSignal: The spectrum, axis ascending.
    """
    source = content_hash(signal)
    order = slice(None, None, -1 if axis[0] > axis[-1] else 1)
    masked = np.zeros(axis.size, dtype=bool)
    masked[list(masked_of(signal))] = True
    if outside is not None:
        masked |= outside
    birge = birge_of(signal)
    return PreparedSignal(
        parents=(source, *dict.fromkeys(p for p in parents if p != source)),
        axis=axis[order] + 0.0,
        values=signal.values[order],
        axis_unit=axis_unit,
        value_unit=signal.value_unit,
        operation=operation,
        sigma=None if signal.sigma is None else signal.sigma[order],
        masked=tuple(np.flatnonzero(masked[order]).tolist()),
        n_contrib=n_contrib_of(signal)[order],
        birge=None if birge is None else birge[order],
        sigma_correlated=sigma_correlated_of(signal),
        conditions=(*signal.conditions, *conditions),
        metadata=signal.metadata,
        static_subtraction=PreparedSignal.carried_subtraction((signal,)),
    )


def operation_from(name: str, record: BaseModel) -> OperationRef:
    """Name an axis operation by what it was made with.

    Args:
        name (str): Name of the operation.
        record (BaseModel): Everything that fixes the new axis.

    Returns:
        OperationRef: The name and the digest of the record, as an operation line has it.
    """
    body = canonical_json(record.model_dump(mode="json")).decode()
    return OperationRef(name=name, digest=recorded_plan_hash(name, body))


def loss_spectrum(signal: SignalDocument, zero: LineFit) -> LossSpectrum:
    """Put a spectrum on the energy-loss axis of its own elastic line.

    Args:
        signal (SignalDocument): The spectrum over emitted energy.
        zero (LineFit): Its elastic line, from `find_elastic_line`.

    Returns:
        LossSpectrum: The spectrum with a positive energy loss below the elastic line.

    Raises:
        AxisError: If the line was fitted in another spectrum, or the axis is no emitted energy.

    Examples:
        >>> import numpy as np
        >>> from spectrafit.project import RawSignal, SourceFile
        >>> energy = np.linspace(95.0, 101.0, 121)
        >>> counts = np.round(900.0 * np.exp(-0.5 * ((energy - 100.0) / 0.2) ** 2) + 20.0)
        >>> file = SourceFile(path="a.txt", sha256="sha256:" + "0" * 64)
        >>> spectrum = RawSignal(
        ...     axis=energy,
        ...     values=counts,
        ...     sigma=np.sqrt(counts),
        ...     axis_unit="eV",
        ...     value_unit="counts",
        ...     source=file,
        ... )
        >>> shifted = loss_spectrum(spectrum, find_elastic_line(spectrum)).signal
        >>> [round(float(end), 2) for end in (shifted.axis[0], shifted.axis[-1])]
        [-1.0, 5.0]
    """
    _require_energy_axis(signal)
    if not is_known_by(signal, zero.source):
        problem = f"the elastic line was fitted in {zero.source}, not in this spectrum"
        raise AxisError(problem, "use the zero of this spectrum: every spectrum has its own")
    made = on_new_axis(
        signal,
        zero.center - signal.axis,
        axis_unit=signal.axis_unit,
        operation=operation_from("loss_axis", zero),
        conditions=(
            Condition(
                name=ELASTIC_LINE,
                value=zero.center,
                sigma=zero.center_sigma,
                unit=signal.axis_unit,
            ),
        ),
    )
    return LossSpectrum(signal=made, zero=zero)
