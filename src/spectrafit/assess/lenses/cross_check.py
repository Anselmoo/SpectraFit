"""Numeric cross-check of a fit: model-free chord-baseline area, height and FWHM per peak.

`numeric_cross_check` reads a stored `FitResult` and, for every Gaussian or Lorentzian peak of its
model, measures the peak again from the data alone: a straight chord between the
two window ends is the baseline, the trapezoid area above it on the actual ``x`` values is the
area, the largest excess over the chord (refined by a three-point parabola) is the
height, and the width at half that height above the chord, crossed on both sides with linear
interpolation, is the FWHM (always crossed: the excess is zero at both chord ends), not a
horizontal level through one knot. The lens is a check only: the fitted value stays
primary and the text says so.

Windows. The model is evaluated per peak, one component at a time, with the fitted values
(`Engine.evaluate`; no derived quantity of the model is formed here: that is core's part). A
window covers the points where the component exceeds ``window_fraction`` of its largest value, plus
one point on each side; the end points carry the chord. A window cut by an end of the data is
``WINDOW_TRUNCATED``; two windows that intersect make both peaks ``OVERLAP``. Masked points are
left out; the trapezoid then spans the gap. Baseline components are ignored on purpose (the chord
is the baseline), and an arctan step is not a peak.

Comparison. The fitted values are the derived quantities of the fit (`FitResult.derived`: height,
area and FWHM with spectrafit-core's delta-method sigma), read by `fitted_quantities`; a
caller may give others as `FittedQuantity`. A fitted value with its sigma is compared by
``z = (fitted - numeric) / sqrt(sigma_fitted**2 + sigma_numeric**2)``; ``|z| <= z_threshold`` is
consistent. Only the area has a numeric sigma: it is linear in the data, so its sigma is the exact
propagation of the data's sigma. Height and FWHM show the fitted value beside the numeric one and
say ``not_compared`` (``NO_SIGMA``), as does an area whose fit or data have no sigma. The two areas
share the data, so their errors are not independent: for an efficient fit ``z`` spreads less than a
standard normal, and the lens flags fewer sound fits than the 4.6 % of independent values.

Defaults: ``window_fraction = 1e-4`` (a Gaussian keeps all but 2e-5 of its area inside, a Lorentzian
about 0.6 % outside) and ``z_threshold = 2``.
"""

import math
from collections.abc import Sequence
from typing import ClassVar, Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, model_validator

from spectrafit.errors import SpectraFitError
from spectrafit.fitting.engine import Engine, default_engine
from spectrafit.fitting.types import FitData, FitResult
from spectrafit.model.components import FitModel, GaussianPeak, LorentzianPeak
from spectrafit.project.uncertainty import Sigma
from spectrafit.signal import mask_array

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

type Quantity = Literal["area", "height", "fwhm"]
"""A peak quantity the lens measures."""

type RowStatus = Literal["consistent", "inconsistent", "not_compared", "not_applicable"]
"""The outcome of one row: compared and agreeing or not, numeric only, or no numeric value."""

type RowReason = Literal[
    "OVERLAP",
    "WINDOW_TRUNCATED",
    "NOT_ABOVE_CHORD",
    "TOO_FEW_POINTS",
    "EVALUATION_REFUSED",
    "NO_FITTED_VALUE",
    "NO_SIGMA",
]
"""Why a row is not compared or not applicable."""

type PeakReason = Literal[
    "OVERLAP", "WINDOW_TRUNCATED", "NOT_ABOVE_CHORD", "TOO_FEW_POINTS", "EVALUATION_REFUSED"
]
"""Why a peak has no numeric values."""

QUANTITIES: Final[tuple[Quantity, ...]] = ("area", "height", "fwhm")
"""The quantities in row order."""

LABEL: Final = "model-free, chord baseline, check only"
"""The label every cross-check carries."""

MIN_WINDOW_POINTS: Final = 3
"""Fewest points a chord window holds."""

_PEAK_KINDS: Final = (GaussianPeak, LorentzianPeak)
_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")


class CrossCheckError(SpectraFitError, ValueError):
    """A chord peak cannot be measured: too few points, or nothing above the chord."""


class CrossCheckSettings(BaseModel):
    """The versioned settings of the cross-check.

    Attributes:
        version (str): Identifies this set; recorded in every lens.
        window_fraction (float): A window covers where the component exceeds this fraction of
            its largest value.
        z_threshold (float): ``|z|`` at most this is consistent.
        status (Literal['provisional']): The numbers may change with a new version.
    """

    model_config = _FROZEN

    version: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$", max_length=64)
    window_fraction: float = Field(gt=0.0, lt=1.0)
    z_threshold: float = Field(gt=0.0, allow_inf_nan=False)
    status: Literal["provisional"] = "provisional"


DEFAULT_CROSS_CHECK_SETTINGS: Final = CrossCheckSettings(
    version="numeric-cross-check-1", window_fraction=1e-4, z_threshold=2.0
)
"""The current settings: windows down to 1e-4 of the peak, consistent within 2 sigma."""


class ChordPeak(BaseModel):
    """A peak measured over a chord baseline.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        area (float): Trapezoid area above the chord.
        area_sigma (float | None): Its sigma from the data's sigma; None without sigma.
        centre (float): Position of the largest excess over the chord.
        height (float): That excess, above zero.
        fwhm (float): Width at half height above the chord; the excess is zero at both chord
            ends, so the half height is always crossed inside the window.
    """

    METHOD_ID: ClassVar[str] = "chord-baseline-numeric-peak"

    model_config = _FROZEN

    area: float = Field(allow_inf_nan=False)
    area_sigma: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    centre: float = Field(allow_inf_nan=False)
    height: float = Field(gt=0.0, allow_inf_nan=False)
    fwhm: float = Field(gt=0.0, allow_inf_nan=False)


def _trapezoid_weights(x: Vector) -> Vector:
    """Return the trapezoid weights of an axis: ``sum(w * y) == trapezoid(y, x)``.

    Args:
        x (Vector): The abscissa, ascending.

    Returns:
        Vector: One weight per point.
    """
    steps = np.diff(x)
    weights = np.zeros(x.size)
    weights[:-1] += steps / 2.0
    weights[1:] += steps / 2.0
    return weights


def _vertex(x: Vector, d: Vector, top: int) -> tuple[float, float]:
    """Refine a maximum by the parabola through it and its two neighbours.

    Args:
        x (Vector): The abscissa.
        d (Vector): The excess over the chord.
        top (int): Index of the largest excess.

    Returns:
        tuple[float, float]: The vertex position and value; the point itself at a window end or
            when the three points are not concave.
    """
    if top == 0 or top == x.size - 1:
        return float(x[top]), float(d[top])
    x0, x1, x2 = (float(v) for v in x[top - 1 : top + 2])
    d0, d1, d2 = (float(v) for v in d[top - 1 : top + 2])
    # the quadratic through three points, in Newton form
    s1 = (d1 - d0) / (x1 - x0)
    s2 = (d2 - d1) / (x2 - x1)
    curvature = (s2 - s1) / (x2 - x0)
    if curvature >= 0.0:
        return x1, d1
    at = 0.5 * (x0 + x1) - s1 / (2.0 * curvature)
    value = d0 + s1 * (at - x0) + curvature * (at - x0) * (at - x1)
    return at, value


def _crossing(x: Vector, d: Vector, level: float, top: int, side: Literal[-1, 1]) -> float:
    """Find where the excess first falls below a level, walking from the top outward.

    Args:
        x (Vector): The abscissa.
        d (Vector): The excess over the chord.
        level (float): The level.
        top (int): Index to start from.
        side (Literal[-1, 1]): -1 walks left, 1 right.

    Returns:
        float: The interpolated crossing. The excess is zero at both chord ends, so a level
            above zero is always crossed; were it not (rounding), the window end is taken.
    """
    below = np.flatnonzero(d[top::side] < level)
    if below.size == 0:
        return float(x[0] if side == -1 else x[-1])
    outer = top + side * int(below[0])
    inner = outer - side
    t = (float(d[inner]) - level) / (float(d[inner]) - float(d[outer]))
    return float(x[inner]) + t * (float(x[outer]) - float(x[inner]))


def chord_peak(x: npt.ArrayLike, y: npt.ArrayLike, sigma: npt.ArrayLike | None) -> ChordPeak:
    """Measure one peak over the chord between the first and the last point.

    Args:
        x (npt.ArrayLike): The window's abscissa, ascending, at least three points.
        y (npt.ArrayLike): The data at ``x``.
        sigma (npt.ArrayLike | None): The data's sigma at ``x``, or None.

    Returns:
        ChordPeak: Area (with sigma when the data have it), centre, height and FWHM.

    Raises:
        CrossCheckError: If the window has fewer than three points or no point lies above the
            chord.
    """
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    if xs.size < MIN_WINDOW_POINTS:
        problem = f"a chord window needs {MIN_WINDOW_POINTS} points, this one has {xs.size}"
        raise CrossCheckError(problem, "widen the window or unmask points")
    span = float(xs[-1] - xs[0])
    chord = ys[0] + (ys[-1] - ys[0]) * (xs - xs[0]) / span
    excess = ys - chord
    # the chord's own trapezoid is (y0 + yn) * span / 2, so the end weights lose span / 2
    weights = _trapezoid_weights(xs)
    weights[0] -= span / 2.0
    weights[-1] -= span / 2.0
    area = float(weights @ ys)
    area_sigma = None
    if sigma is not None:
        sd = np.asarray(sigma, dtype=np.float64)
        area_sigma = float(np.sqrt(np.sum((weights * sd) ** 2)))
    top = int(np.argmax(excess))
    centre, height = _vertex(xs, excess, top)
    if height <= 0.0:
        problem = "no point of the window lies above the chord"
        raise CrossCheckError(problem, "the component is not a peak over this window")
    left = _crossing(xs, excess, height / 2.0, top, -1)
    right = _crossing(xs, excess, height / 2.0, top, 1)
    return ChordPeak(
        area=area, area_sigma=area_sigma, centre=centre, height=height, fwhm=right - left
    )


class ChordWindow(BaseModel):
    """The points one chord spans, as indices into the fit's data.

    Attributes:
        lo_index (NonNegativeInt): Index of the left end point.
        hi_index (NonNegativeInt): Index of the right end point.
        x_lo (float): Its abscissa.
        x_hi (float): Its abscissa.
    """

    model_config = _FROZEN

    lo_index: NonNegativeInt
    hi_index: NonNegativeInt
    x_lo: float = Field(allow_inf_nan=False)
    x_hi: float = Field(allow_inf_nan=False)


class PeakCheck(BaseModel):
    """The numeric measurement of one fitted peak, or why there is none.

    Attributes:
        component (str): The component id.
        window (ChordWindow | None): The chord window; None if it could not be found.
        reason (PeakReason | None): Why the peak has no numbers.
        measured (ChordPeak | None): Area, height and FWHM over the chord; given exactly when
            ``reason`` is None.
    """

    model_config = _FROZEN

    component: str
    window: ChordWindow | None = None
    reason: PeakReason | None = None
    measured: ChordPeak | None = None

    @model_validator(mode="after")
    def _numbers_or_reason(self) -> Self:
        """Require numbers exactly when there is no reason against them.

        Returns:
            Self: The unchanged check.

        Raises:
            ValueError: If both or neither are given.
        """
        if (self.measured is None) == (self.reason is None):
            message = "a peak check has numbers exactly when it has no reason"
            raise ValueError(message)
        return self

    @property
    def applicable(self) -> bool:
        """Whether the lens measured the peak.

        Returns:
            bool: True when there is no reason against it.
        """
        return self.reason is None


class FittedQuantity(BaseModel):
    """A fitted derived quantity given to the lens for comparison.

    Attributes:
        component (str): The component id.
        quantity (Quantity): Which quantity.
        value (float): The fitted value.
        sigma (float | None): Its standard uncertainty; None if the fit has none.
    """

    model_config = _FROZEN

    component: str = Field(min_length=1)
    quantity: Quantity
    value: float = Field(allow_inf_nan=False)
    sigma: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)


def fitted_quantities(result: FitResult) -> tuple[FittedQuantity, ...]:
    """Read the derived quantities of a fit for the comparison; nothing is computed here.

    Args:
        result (FitResult): The fit.

    Returns:
        tuple[FittedQuantity, ...]: One per quantity the engine derived a value for, in the fit's
            order; the sigma is None where the fit withholds it.
    """
    return tuple(
        FittedQuantity(
            component=derived.component,
            quantity=derived.quantity,
            value=derived.value,
            sigma=derived.sigma.value if isinstance(derived.sigma, Sigma) else None,
        )
        for derived in result.derived
        if derived.value is not None
    )


def _number(value: float | None, sigma: float | None) -> str:
    """Format a value with its sigma.

    Args:
        value (float | None): The value.
        sigma (float | None): Its sigma.

    Returns:
        str: ``v +/- s``, ``v``, or ``not available``.
    """
    if value is None:
        return "not available"
    return f"{value:.6g}" if sigma is None else f"{value:.6g} +/- {sigma:.2g}"


class CrossCheckRow(BaseModel):
    """One quantity of one peak: the fitted value (primary) next to the chord value.

    Attributes:
        component (str): The component id.
        quantity (Quantity): Which quantity.
        fitted (float | None): The fitted value, if given.
        fitted_sigma (float | None): Its sigma.
        numeric (float | None): The chord-baseline value.
        numeric_sigma (float | None): Its sigma (area only).
        z (float | None): ``(fitted - numeric) / combined sigma`` when both sigmas exist.
        status (RowStatus): Consistent, inconsistent, not compared or not applicable.
        reason (RowReason | None): Why not compared or not applicable.
    """

    model_config = _FROZEN

    component: str
    quantity: Quantity
    fitted: float | None = None
    fitted_sigma: float | None = None
    numeric: float | None = None
    numeric_sigma: float | None = None
    z: float | None = None
    status: RowStatus
    reason: RowReason | None = None

    def text(self) -> str:
        """Write the row as one line.

        Returns:
            str: The fitted value named as primary, then the chord-baseline check.
        """
        fitted = _number(self.fitted, self.fitted_sigma)
        numeric = _number(self.numeric, self.numeric_sigma)
        verdict = self.status.replace("_", " ")
        if self.z is not None:
            verdict = f"z = {self.z:.2f}, {verdict}"
        if self.reason is not None:
            verdict = f"{verdict}: {self.reason}"
        return (
            f"{self.component} {self.quantity}: fitted {fitted} (the fitted value is primary); "
            f"chord-baseline check {numeric} ({verdict})"
        )


class NumericCrossCheck(BaseModel):
    """The numeric cross-check lens of one fit.

    Attributes:
        kind (Literal['numeric_cross_check']): The lens.
        label (Literal['model-free, chord baseline, check only']): What it is.
        settings (CrossCheckSettings): The versioned settings.
        peaks (tuple[PeakCheck, ...]): One per Gaussian or Lorentzian peak, model order.
        rows (tuple[CrossCheckRow, ...]): Area, height and FWHM per peak.
        applicable_fraction (float | None): Peaks measured over peaks; None without a peak.
    """

    model_config = _FROZEN

    kind: Literal["numeric_cross_check"] = "numeric_cross_check"
    label: Literal["model-free, chord baseline, check only"] = LABEL
    settings: CrossCheckSettings
    peaks: tuple[PeakCheck, ...]
    rows: tuple[CrossCheckRow, ...]
    applicable_fraction: float | None = Field(default=None, ge=0.0, le=1.0)

    def text(self) -> str:
        """Write the lens as lines of text.

        Returns:
            str: A header naming the chord baseline and the fitted value as primary, the count
                of measured peaks and one line per row.
        """
        measured = sum(peak.applicable for peak in self.peaks)
        header = (
            f"Numeric cross-check ({self.label}); the fitted value is primary, the chord value "
            f"only checks it. Measured {measured} of {len(self.peaks)} peaks."
        )
        return "\n".join((header, *(row.text() for row in self.rows)))


def _peak_values(result: FitResult, cid: str) -> dict[str, float]:
    """Return the fitted values of one component by qualified name.

    Args:
        result (FitResult): The fit.
        cid (str): The component id.

    Returns:
        dict[str, float]: ``"<id>.<name>" -> value`` of that component.
    """
    prefix = f"{cid}."
    return {p.name: p.value for p in result.outcome.parameters if p.name.startswith(prefix)}


def _window(curve: Vector, used: npt.NDArray[np.intp], fraction: float) -> tuple[int, int] | None:
    """Find a component's window among the used points.

    Args:
        curve (Vector): The component at every data point.
        used (npt.NDArray[np.intp]): Data indices of the used points, ascending ``x``.
        fraction (float): The window covers where ``|curve|`` exceeds this of its largest value.

    Returns:
        tuple[int, int] | None: Positions in ``used`` of the window ends; None when the window
            reaches an end of the data.
    """
    values = np.abs(curve[used])
    above = np.flatnonzero(values > fraction * float(values.max()))
    lo, hi = int(above[0]) - 1, int(above[-1]) + 1
    if lo < 0 or hi > used.size - 1:
        return None
    return lo, hi


def _measure(  # noqa: PLR0913  # the fit and the per-peak inputs, one argument each
    result: FitResult,
    component: GaussianPeak | LorentzianPeak,
    *,
    used: npt.NDArray[np.intp],
    evaluator: Engine,
    fraction: float,
    x: Vector,
) -> PeakCheck:
    """Measure one peak over its chord window.

    Args:
        result (FitResult): The fit.
        component (GaussianPeak | LorentzianPeak): The peak.
        used (npt.NDArray[np.intp]): Data indices of the used points, ascending ``x``.
        evaluator (Engine): Evaluates the component.
        fraction (float): The window fraction.
        x (Vector): The data's abscissa.

    Returns:
        PeakCheck: The measurement, or a reason without one.
    """
    data = result.request.data
    if used.size < MIN_WINDOW_POINTS:
        return PeakCheck(component=component.id, reason="TOO_FEW_POINTS")
    try:
        curve = np.asarray(
            evaluator.evaluate(
                FitModel(components=(component,)), data, _peak_values(result, component.id)
            ),
            dtype=np.float64,
        )
    except SpectraFitError:
        return PeakCheck(component=component.id, reason="EVALUATION_REFUSED")
    if not bool(np.all(np.isfinite(curve[used]))) or float(np.max(np.abs(curve[used]))) == 0.0:
        return PeakCheck(component=component.id, reason="EVALUATION_REFUSED")
    ends = _window(curve, used, fraction)
    if ends is None:
        return PeakCheck(component=component.id, reason="WINDOW_TRUNCATED")
    points = used[ends[0] : ends[1] + 1]
    window = ChordWindow(
        lo_index=int(points[0]),
        hi_index=int(points[-1]),
        x_lo=float(x[points[0]]),
        x_hi=float(x[points[-1]]),
    )
    sigma = None if data.sigma is None else np.asarray(data.sigma, dtype=np.float64)[points]
    try:
        peak = chord_peak(x[points], np.asarray(data.y, dtype=np.float64)[points], sigma)
    except CrossCheckError:
        reason: PeakReason = (
            "TOO_FEW_POINTS" if points.size < MIN_WINDOW_POINTS else ("NOT_ABOVE_CHORD")
        )
        return PeakCheck(component=component.id, window=window, reason=reason)
    return PeakCheck(component=component.id, window=window, measured=peak)


def _with_overlaps(peaks: Sequence[PeakCheck]) -> tuple[PeakCheck, ...]:
    """Mark every peak whose window intersects another peak's window.

    Args:
        peaks (Sequence[PeakCheck]): The measured peaks.

    Returns:
        tuple[PeakCheck, ...]: The peaks, overlapping ones without numbers and with ``OVERLAP``.
    """
    windows = [(i, p.window) for i, p in enumerate(peaks) if p.window is not None]
    hit: set[int] = set()
    for a, (i, first) in enumerate(windows):
        for j, second in windows[a + 1 :]:
            if first.x_lo <= second.x_hi and second.x_lo <= first.x_hi:
                hit.update((i, j))
    return tuple(
        PeakCheck(component=p.component, window=p.window, reason="OVERLAP") if i in hit else p
        for i, p in enumerate(peaks)
    )


def _row(
    peak: PeakCheck, quantity: Quantity, given: FittedQuantity | None, z_max: float
) -> CrossCheckRow:
    """Build one row of a peak.

    Args:
        peak (PeakCheck): The measured peak.
        quantity (Quantity): The quantity.
        given (FittedQuantity | None): The fitted value, if any.
        z_max (float): The consistency threshold.

    Returns:
        CrossCheckRow: The row.
    """
    fitted = None if given is None else given.value
    fitted_sigma = None if given is None else given.sigma
    measured = peak.measured
    if measured is None:
        return CrossCheckRow(
            component=peak.component,
            quantity=quantity,
            fitted=fitted,
            fitted_sigma=fitted_sigma,
            status="not_applicable",
            reason=peak.reason,
        )
    numeric = {"area": measured.area, "height": measured.height, "fwhm": measured.fwhm}[quantity]
    numeric_sigma = measured.area_sigma if quantity == "area" else None
    common = CrossCheckRow(
        component=peak.component,
        quantity=quantity,
        fitted=fitted,
        fitted_sigma=fitted_sigma,
        numeric=numeric,
        numeric_sigma=numeric_sigma,
        status="not_compared",
    )
    if fitted is None:
        return common.model_copy(update={"reason": "NO_FITTED_VALUE"})
    if fitted_sigma is None or numeric_sigma is None:
        return common.model_copy(update={"reason": "NO_SIGMA"})
    combined = math.hypot(fitted_sigma, numeric_sigma)
    if combined == 0.0:
        return common.model_copy(update={"reason": "NO_SIGMA"})
    z = (fitted - numeric) / combined
    status: RowStatus = "consistent" if abs(z) <= z_max else "inconsistent"
    return common.model_copy(update={"z": z, "status": status})


def _used(data: FitData) -> npt.NDArray[np.intp]:
    """Return the indices of the unmasked points in ascending ``x`` order (stable).

    Args:
        data (FitData): The data.

    Returns:
        npt.NDArray[np.intp]: The indices.
    """
    kept = ~mask_array(len(data.x), data.masked)
    order = np.argsort(np.asarray(data.x, dtype=np.float64), kind="stable")
    return order[kept[order]]


def numeric_cross_check(
    result: FitResult,
    *,
    fitted: Sequence[FittedQuantity] | None = None,
    engine: Engine | None = None,
    settings: CrossCheckSettings = DEFAULT_CROSS_CHECK_SETTINGS,
) -> NumericCrossCheck:
    """Measure every peak of a stored fit over a chord baseline; the result is not changed.

    Args:
        result (FitResult): The fit.
        fitted (Sequence[FittedQuantity] | None): The fitted values to compare with; None reads
            the fit's own derived quantities (`fitted_quantities`), empty gives numeric values
            only.
        engine (Engine | None): Evaluates each peak; None uses spectrafit-core.
        settings (CrossCheckSettings): Window fraction and consistency threshold.

    Returns:
        NumericCrossCheck: One `PeakCheck` per Gaussian or Lorentzian peak, three rows each,
            and the fraction of peaks measured.
    """
    evaluator = default_engine() if engine is None else engine
    data = result.request.data
    used = _used(data)
    x = np.asarray(data.x, dtype=np.float64)
    components = [c for c in result.request.model.components if isinstance(c, _PEAK_KINDS)]
    measured = [
        _measure(result, c, used=used, evaluator=evaluator, fraction=settings.window_fraction, x=x)
        for c in components
    ]
    peaks = _with_overlaps(measured)
    compared = fitted_quantities(result) if fitted is None else fitted
    given = {(q.component, q.quantity): q for q in compared}
    rows = tuple(
        _row(peak, quantity, given.get((peak.component, quantity)), settings.z_threshold)
        for peak in peaks
        for quantity in QUANTITIES
    )
    fraction = sum(p.applicable for p in peaks) / len(peaks) if peaks else None
    return NumericCrossCheck(
        settings=settings, peaks=peaks, rows=rows, applicable_fraction=fraction
    )
