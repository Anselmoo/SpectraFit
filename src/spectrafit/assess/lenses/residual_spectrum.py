"""Residual spectrum of a fit: Welch PSD of the normalised residuals as a whiteness check.

`residual_spectrum` reads a stored `FitResult`, forms its normalised residuals (`residual_vector`)
and returns a `ResidualSpectrum`: the one-sided Welch power spectral density, the window's
equivalent noise bandwidth, the slope of the PSD in dB over frequency and the drop of the top
quarter of the band below the lowest quarter. White residuals give a flat PSD; smoothing or
regridding before the fit correlates neighbouring points and suppresses high frequencies, which
χ² does not show.

Welch method (scipy's defaults, computed in numpy; scipy is a test oracle only). Segments of
``nperseg = min(segment, n)`` points with 50 % overlap, each made zero-mean (constant detrend)
and multiplied by a periodic Hann window; the squared FFT magnitudes are averaged and scaled by
``1 / (fs * sum(w**2))``, i.e. by the window's mean square, so the level does not depend on the
window and the one-sided PSD integrates to the mean windowed power (Parseval). The ENBW is
``nperseg * sum(w**2) / sum(w)**2`` bins (1.5 for Hann) and that many frequency steps.

Segments come from runs: the residuals in ascending ``x`` order are cut where a step differs from
the first step of its run by more than half of it (a masked point, a gap, another grid), each run
of at least ``nperseg`` points must be uniform by the rule of `spectrafit.signal.check_uniform`,
and all runs used must share one step. Fewer than two segments make the lens not applicable.

The rules: the slope is an ordinary least-squares fit of ``10 log10 PSD`` against the frequency as a
fraction of Nyquist over every second bin without the DC and Nyquist bins (neighbouring Hann bins
are correlated, so every bin would understate its SE); ``SLOPED`` at ``|slope| >= 2 SE``.
``HF_SUPPRESSED`` when the mean PSD of the lowest quarter (without DC) lies more than 6 dB above
that of the top quarter. White residuals stay below that limit, and smoothed input lies above it;
the tests check both.
"""

import math
from collections.abc import Iterator, Sequence
from typing import Annotated, ClassVar, Final, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.assess.lenses._residuals import (
    ModelNotFiniteError,
    Normalisation,
    NoScaleError,
    ResidualVector,
    TooFewPointsError,
    residual_vector,
)
from spectrafit.errors import SpectraFitError
from spectrafit.fitting.engine import Engine
from spectrafit.fitting.types import FitResult
from spectrafit.signal import UNIFORM_RTOL, check_uniform

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

type SpectrumFlag = Literal["HF_SUPPRESSED", "SLOPED"]
"""A spectrum flag: high frequencies suppressed, or a PSD slope away from zero."""

type NotApplicableReason = Literal[
    "too_few_points",
    "model_not_finite",
    "no_scale",
    "evaluation_refused",
    "too_few_segments",
    "unequal_steps",
]
"""Why a fit has no residual spectrum."""

MIN_SEGMENTS: Final = 2
"""Fewest Welch segments a spectrum is averaged over."""

RUN_STEP_TOLERANCE: Final = 0.5
"""A run ends where a step differs from the run's first step by more than this fraction of it."""

_QUARTER: Final = 0.25
_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")


class ReciprocalUnit(BaseModel):
    """The unit of a frequency over an axis: one over the axis unit.

    Attributes:
        kind (Literal['reciprocal']): Tag of the `FrequencyUnit` union.
        of (str): The axis unit, as the data give it.
    """

    model_config = _FROZEN

    kind: Literal["reciprocal"] = "reciprocal"
    of: str = Field(min_length=1)

    def render(self) -> str:
        """Write the unit as text.

        Returns:
            str: ``1/<unit>``; a unit with ``/``, ``*``, ``^`` or a space goes in parentheses.
        """
        compound = any(sign in self.of for sign in "/*^ ")
        return f"1/({self.of})" if compound else f"1/{self.of}"


class NoUnit(BaseModel):
    """No frequency unit, and why: the axis unit was not given; never a guessed string.

    Attributes:
        kind (Literal['none']): Tag of the `FrequencyUnit` union.
        reason (Literal['axis_unit_missing']): Why there is no unit.
    """

    model_config = _FROZEN

    kind: Literal["none"] = "none"
    reason: Literal["axis_unit_missing"]

    def render(self) -> str:
        """Write the missing unit as text.

        Returns:
            str: ``no unit (axis unit missing)``.
        """
        return "no unit (axis unit missing)"


type FrequencyUnit = Annotated[ReciprocalUnit | NoUnit, Field(discriminator="kind")]
"""The unit of the frequency axis: derived from the axis unit, or a typed reason."""


def frequency_unit(axis_unit: str | None) -> ReciprocalUnit | NoUnit:
    """Derive the frequency unit from an axis unit.

    Args:
        axis_unit (str | None): The unit of the fit's abscissa; None when it is not known.

    Returns:
        ReciprocalUnit | NoUnit: One over the axis unit, or `NoUnit` without one.
    """
    if axis_unit is None or not axis_unit:
        return NoUnit(reason="axis_unit_missing")
    return ReciprocalUnit(of=axis_unit)


class WelchSettings(BaseModel):
    """Welch settings: scipy.signal.welch's defaults.

    Attributes:
        window (Literal['hann']): The periodic Hann window.
        segment (int): Most points per segment; ``nperseg = min(segment, n)``. Even.
        overlap (float): Fraction of a segment shared with the next; fixed at 0.5.
        detrend (Literal['constant']): Each segment is made zero-mean.
    """

    model_config = _FROZEN

    window: Literal["hann"] = "hann"
    segment: int = Field(default=256, ge=16, le=1 << 16, multiple_of=2)
    overlap: float = Field(default=0.5, ge=0.5, le=0.5)
    detrend: Literal["constant"] = "constant"


class SpectrumThresholds(BaseModel):
    """The versioned levels the spectrum flags are judged at.

    Attributes:
        version (str): Identifies this set of levels; recorded in every section.
        slope_se (float): ``SLOPED`` when ``|slope|`` is at least this many SE.
        hf_drop_db (float): ``HF_SUPPRESSED`` when the high-frequency drop exceeds it.
        status (Literal['provisional']): The levels may change with a new version.
    """

    model_config = _FROZEN

    version: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$", max_length=64)
    slope_se: float = Field(gt=0.0, allow_inf_nan=False)
    hf_drop_db: float = Field(gt=0.0, allow_inf_nan=False)
    status: Literal["provisional"] = "provisional"


DEFAULT_SPECTRUM_THRESHOLDS: Final = SpectrumThresholds(
    version="residual-spectrum-1", slope_se=2.0, hf_drop_db=6.0
)
"""The current levels: 2 SE for the slope, 6 dB for the drop."""


class WelchPsd(BaseModel):
    """A one-sided Welch PSD with its window bandwidth, slope and high-frequency drop.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        step (float): The axis step of the runs, above zero.
        nperseg (int): Points per segment.
        n_segments (int): Segments averaged.
        frequency (tuple[float, ...]): Bin frequencies, ``k / (nperseg * step)``.
        psd (tuple[float, ...]): Density per bin, one-sided.
        enbw_bins (float): Equivalent noise bandwidth of the window in bins.
        enbw (float): The same in frequency units.
        slope (float | None): dB per Nyquist frequency; None with fewer than three bins.
        slope_se (float | None): Its standard error.
        hf_drop_db (float | None): Lowest quarter over top quarter, in dB; None if a band is
            empty or its mean is zero.
    """

    METHOD_ID: ClassVar[str] = "welch-psd-residual-spectrum"

    model_config = _FROZEN

    step: float = Field(gt=0.0, allow_inf_nan=False)
    nperseg: int = Field(ge=2)
    n_segments: int = Field(ge=1)
    frequency: tuple[float, ...]
    psd: tuple[float, ...]
    enbw_bins: float = Field(gt=0.0, allow_inf_nan=False)
    enbw: float = Field(gt=0.0, allow_inf_nan=False)
    slope: float | None = Field(default=None, allow_inf_nan=False)
    slope_se: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    hf_drop_db: float | None = Field(default=None, allow_inf_nan=False)


def _hann(n: int) -> Vector:
    """Return the periodic (DFT-even) Hann window.

    Args:
        n (int): Points.

    Returns:
        Vector: ``0.5 - 0.5 cos(2 pi k / n)``.
    """
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)


def _segment_spectra(
    arrays: Sequence[Vector], nperseg: int, window: Vector
) -> Iterator[npt.NDArray[np.complex128]]:
    """Yield the FFT of every 50 %-overlapping, zero-mean, windowed segment of each run.

    Args:
        arrays (Sequence[Vector]): The runs.
        nperseg (int): Points per segment.
        window (Vector): The window, ``nperseg`` points.

    Yields:
        npt.NDArray[np.complex128]: ``rfft((segment - mean) * window)``, run by run, in order.
    """
    hop = nperseg - nperseg // 2
    for run in arrays:
        for start in range(0, run.size - nperseg + 1, hop):
            segment = run[start : start + nperseg]
            yield np.fft.rfft((segment - segment.mean()) * window)


def _one_sided(
    total: npt.NDArray[np.inexact], *, nperseg: int, count: int, step: float, window_power: float
) -> npt.NDArray[np.inexact]:
    """Scale a sum of segment (cross) periodograms to a one-sided density.

    Args:
        total (npt.NDArray[np.inexact]): Sum over segments of ``conj(X) Y`` (``|X|^2`` for a PSD).
        nperseg (int): Points per segment.
        count (int): Segments summed, at least one.
        step (float): Axis step, above zero; ``fs = 1 / step``.
        window_power (float): ``sum(w**2)`` of the window.

    Returns:
        npt.NDArray[np.inexact]: ``total / count / (fs sum(w**2))``, doubled above DC; the
            Nyquist bin of an even segment is not doubled.
    """
    density = total / count * step / window_power
    density[1:] *= 2.0
    if nperseg % 2 == 0:
        density[-1] /= 2.0
    return density


def welch_psd(runs: Sequence[npt.ArrayLike], *, step: float, settings: WelchSettings) -> WelchPsd:
    """Average Hann-windowed periodograms over 50 %-overlapping segments of each run.

    Args:
        runs (Sequence[npt.ArrayLike]): Uniformly sampled runs, all with the axis step ``step``;
            ``nperseg`` is ``min(settings.segment, longest run)``, as scipy's for one run.
        step (float): The axis step, above zero.
        settings (WelchSettings): Segment length and the fixed Welch choices.

    Returns:
        WelchPsd: The density, its bandwidth and the whiteness numbers.

    Raises:
        SpectraFitError: If no run has two points or none holds a whole segment.
    """
    arrays = [np.asarray(run, dtype=np.float64) for run in runs]
    nperseg = min(settings.segment, max((a.size for a in arrays), default=0))
    if nperseg < 2:  # noqa: PLR2004  # a segment needs two points
        problem = "no run has two points"
        raise SpectraFitError(problem, "give the lens longer unmasked uniform runs")
    window = _hann(nperseg)
    power = np.zeros(nperseg // 2 + 1)
    count = 0
    for spectrum in _segment_spectra(arrays, nperseg, window):
        power += np.abs(spectrum) ** 2
        count += 1
    if count == 0:
        problem = f"no run holds a whole segment of {nperseg} points"
        raise SpectraFitError(problem, "give the lens longer unmasked uniform runs")
    window_power = float(np.sum(window**2))
    psd = np.asarray(
        _one_sided(power, nperseg=nperseg, count=count, step=step, window_power=window_power),
        dtype=np.float64,
    )
    frequency = np.fft.rfftfreq(nperseg, d=step)
    enbw_bins = nperseg * window_power / float(np.sum(window)) ** 2
    slope, slope_se = _slope(frequency, psd)
    return WelchPsd(
        step=step,
        nperseg=nperseg,
        n_segments=count,
        frequency=tuple(float(f) for f in frequency),
        psd=tuple(float(p) for p in psd),
        enbw_bins=enbw_bins,
        enbw=enbw_bins / (nperseg * step),
        slope=slope,
        slope_se=slope_se,
        hf_drop_db=_hf_drop_db(frequency, psd),
    )


def _slope(frequency: Vector, psd: Vector) -> tuple[float | None, float | None]:
    """Fit ``10 log10 psd`` against frequency over Nyquist on every second inner bin.

    Args:
        frequency (Vector): Bin frequencies, DC first, Nyquist last.
        psd (Vector): The density.

    Returns:
        tuple[float | None, float | None]: Slope in dB per Nyquist and its OLS standard error;
            None when fewer than three bins with a positive density remain.
    """
    inner = slice(1, frequency.size - 1, 2)
    x = frequency[inner] / frequency[-1]
    p = psd[inner]
    keep = p > 0.0
    x, p = x[keep], p[keep]
    if x.size < 3:  # noqa: PLR2004  # a line and its SE need three points
        return None, None
    y = 10.0 * np.log10(p)
    xc = x - x.mean()
    sxx = float(np.sum(xc**2))
    slope = float(np.sum(xc * (y - y.mean()))) / sxx
    fitted = y.mean() + slope * xc
    s2 = float(np.sum((y - fitted) ** 2)) / (x.size - 2)
    return slope, math.sqrt(s2 / sxx)


def _hf_drop_db(frequency: Vector, psd: Vector) -> float | None:
    """Compare the mean density of the lowest quarter (without DC) with the top quarter.

    Args:
        frequency (Vector): Bin frequencies, DC first, Nyquist last.
        psd (Vector): The density.

    Returns:
        float | None: ``10 log10(low / top)`` in dB, positive for a drop; None if a band is
            empty or has no power.
    """
    fraction = frequency / frequency[-1]
    low = psd[(fraction > 0.0) & (fraction <= _QUARTER)]
    top = psd[fraction > 1.0 - _QUARTER]
    if low.size == 0 or top.size == 0:
        return None
    low_mean, top_mean = float(low.mean()), float(top.mean())
    if low_mean <= 0.0 or top_mean <= 0.0:
        return None
    return 10.0 * math.log10(low_mean / top_mean)


class ResidualSpectrum(BaseModel):
    """The residual spectrum lens of one fit.

    Attributes:
        kind (Literal['residual_spectrum']): The lens.
        status (Literal['computed', 'not_applicable']): Whether the numbers exist.
        reason (NotApplicableReason | None): Why not, for ``not_applicable``.
        normalised (Normalisation): How the residuals were scaled.
        frequency_unit (FrequencyUnit): One over the axis unit, or `NoUnit`.
        settings (WelchSettings): The Welch settings.
        thresholds (SpectrumThresholds): The versioned levels of the flags.
        n_points (int): Residual points the lens saw.
        n_runs (int): Runs that gave segments.
        nperseg (int | None): Points per segment.
        n_segments (int): Segments averaged.
        step (float | None): Axis step of the runs.
        frequency (tuple[float, ...]): Bin frequencies.
        psd (tuple[float, ...]): One-sided density of the normalised residuals.
        enbw_bins (float | None): Window ENBW in bins.
        enbw (float | None): Window ENBW in frequency units.
        slope (float | None): PSD slope in dB per Nyquist frequency.
        slope_se (float | None): Its standard error.
        hf_drop_db (float | None): High-frequency drop in dB.
        flags (tuple[SpectrumFlag, ...]): Raised flags.
    """

    model_config = _FROZEN

    kind: Literal["residual_spectrum"] = "residual_spectrum"
    status: Literal["computed", "not_applicable"]
    reason: NotApplicableReason | None = None
    normalised: Normalisation
    frequency_unit: FrequencyUnit
    settings: WelchSettings
    thresholds: SpectrumThresholds
    n_points: int = Field(ge=0)
    n_runs: int = Field(default=0, ge=0)
    nperseg: int | None = None
    n_segments: int = Field(default=0, ge=0)
    step: float | None = None
    frequency: tuple[float, ...] = ()
    psd: tuple[float, ...] = ()
    enbw_bins: float | None = None
    enbw: float | None = None
    slope: float | None = None
    slope_se: float | None = None
    hf_drop_db: float | None = None
    flags: tuple[SpectrumFlag, ...] = ()


class _Runs(BaseModel):
    """Runs of residuals usable for segments, or the reason there are none.

    Attributes:
        runs (tuple[tuple[float, ...], ...]): Residual values of each run.
        step (float | None): Their common step.
        reason (NotApplicableReason | None): Why no runs, if so.
    """

    model_config = _FROZEN

    runs: tuple[tuple[float, ...], ...] = ()
    step: float | None = None
    reason: NotApplicableReason | None = None


def _split(x: Vector) -> list[tuple[int, int]]:
    """Cut an ascending axis where a step leaves its run's first step by more than half.

    Args:
        x (Vector): The abscissa, ascending.

    Returns:
        list[tuple[int, int]]: Half-open point ranges; the step that breaks a run belongs to
            neither neighbour.
    """
    steps = np.diff(x)
    out: list[tuple[int, int]] = []
    start = 0
    while start < x.size:
        stop = start + 1
        if start < steps.size and steps[start] > 0.0:
            first = float(steps[start])
            while stop < x.size and abs(float(steps[stop - 1]) - first) <= (
                RUN_STEP_TOLERANCE * first
            ):
                stop += 1
        out.append((start, stop))
        start = stop
    return out


class _Ranges(BaseModel):
    """Point ranges of the uniform runs with whole segments, or the reason there are none.

    Attributes:
        ranges (tuple[tuple[int, int], ...]): Half-open point ranges of the runs.
        step (float | None): Their common step.
        reason (NotApplicableReason | None): Why no runs, if so.
    """

    model_config = _FROZEN

    ranges: tuple[tuple[int, int], ...] = ()
    step: float | None = None
    reason: NotApplicableReason | None = None


def _run_ranges(x: Vector, nperseg: int) -> _Ranges:
    """Select the uniform runs with whole segments and check that they share one step.

    Args:
        x (Vector): The abscissa, ascending.
        nperseg (int): Points per segment.

    Returns:
        _Ranges: The runs' point ranges and their step, or the reason none is usable.
    """
    kept: list[tuple[int, int]] = []
    steps: list[float] = []
    for start, stop in _split(x):
        if stop - start < nperseg:
            continue
        test = check_uniform(x[start:stop], "the residual run")
        if not test.uniform:
            continue
        kept.append((start, stop))
        steps.append(abs(test.mean_step))
    hop = nperseg - nperseg // 2
    if not kept or sum((stop - start - nperseg) // hop + 1 for start, stop in kept) < (
        MIN_SEGMENTS
    ):
        return _Ranges(reason="too_few_segments")
    if max(steps) - min(steps) > UNIFORM_RTOL * min(steps):
        return _Ranges(reason="unequal_steps")
    return _Ranges(ranges=tuple(kept), step=float(np.mean(steps)))


def _runs(x: Vector, values: Vector, nperseg: int) -> _Runs:
    """Cut the residuals into the uniform runs with whole segments.

    Args:
        x (Vector): The abscissa, ascending.
        values (Vector): The residuals at ``x``.
        nperseg (int): Points per segment.

    Returns:
        _Runs: The runs and their step, or the reason none is usable.
    """
    found = _run_ranges(x, nperseg)
    if found.reason is not None:
        return _Runs(reason=found.reason)
    runs = tuple(tuple(float(v) for v in values[start:stop]) for start, stop in found.ranges)
    return _Runs(runs=runs, step=found.step)


def _vector(result: FitResult, engine: Engine | None) -> ResidualVector | NotApplicableReason:
    """Form the normalised residuals of a fit, or say why they cannot be formed.

    Args:
        result (FitResult): The fit.
        engine (Engine | None): Evaluates the model; None uses spectrafit-core.

    Returns:
        ResidualVector | NotApplicableReason: The residuals, or the reason.
    """
    try:
        return residual_vector(result, engine=engine)
    except TooFewPointsError:
        return "too_few_points"
    except ModelNotFiniteError:
        return "model_not_finite"
    except NoScaleError:
        return "no_scale"
    except SpectraFitError:
        return "evaluation_refused"


def residual_spectrum(
    result: FitResult,
    *,
    axis_unit: str | None,
    engine: Engine | None = None,
    settings: WelchSettings | None = None,
    thresholds: SpectrumThresholds = DEFAULT_SPECTRUM_THRESHOLDS,
) -> ResidualSpectrum:
    """Compute the Welch PSD of a stored fit's normalised residuals; the result is not changed.

    Args:
        result (FitResult): The fit, converged or not.
        axis_unit (str | None): Unit of the fit's abscissa (a `FitResult` carries none); None
            gives `NoUnit`, never a guessed unit.
        engine (Engine | None): Evaluates the model; None uses spectrafit-core.
        settings (WelchSettings | None): Welch settings; None takes scipy's defaults.
        thresholds (SpectrumThresholds): The versioned levels of the flags.

    Returns:
        ResidualSpectrum: The computed section, or ``not_applicable`` with the reason when the
            residuals cannot be formed, fewer than two segments fit into uniform runs, or the
            runs have different steps.
    """
    chosen = WelchSettings() if settings is None else settings
    unit = frequency_unit(axis_unit)
    normalised: Normalisation = "sigma" if result.request.data.sigma is not None else "by_rms"

    def not_applicable(reason: NotApplicableReason, n_points: int = 0) -> ResidualSpectrum:
        return ResidualSpectrum(
            status="not_applicable",
            reason=reason,
            normalised=normalised,
            frequency_unit=unit,
            settings=chosen,
            thresholds=thresholds,
            n_points=n_points,
        )

    vector = _vector(result, engine)
    if not isinstance(vector, ResidualVector):
        return not_applicable(vector)
    nperseg = min(chosen.segment, vector.n)
    found = _runs(np.asarray(vector.x), vector.array(), nperseg)
    if found.reason is not None or found.step is None:
        return not_applicable(found.reason or "too_few_segments", vector.n)
    psd = welch_psd(found.runs, step=found.step, settings=chosen)
    return ResidualSpectrum(
        status="computed",
        normalised=vector.normalised,
        frequency_unit=unit,
        settings=chosen,
        thresholds=thresholds,
        n_points=vector.n,
        n_runs=len(found.runs),
        nperseg=psd.nperseg,
        n_segments=psd.n_segments,
        step=psd.step,
        frequency=psd.frequency,
        psd=psd.psd,
        enbw_bins=psd.enbw_bins,
        enbw=psd.enbw,
        slope=psd.slope,
        slope_se=psd.slope_se,
        hf_drop_db=psd.hf_drop_db,
        flags=flags_of(psd, thresholds),
    )


def flags_of(psd: WelchPsd, thresholds: SpectrumThresholds) -> tuple[SpectrumFlag, ...]:
    """Judge a PSD under a set of thresholds.

    Args:
        psd (WelchPsd): The spectrum.
        thresholds (SpectrumThresholds): The levels.

    Returns:
        tuple[SpectrumFlag, ...]: ``HF_SUPPRESSED`` and ``SLOPED`` as they apply, in that order.
    """
    flags: list[SpectrumFlag] = []
    if psd.hf_drop_db is not None and psd.hf_drop_db > thresholds.hf_drop_db:
        flags.append("HF_SUPPRESSED")
    if (
        psd.slope is not None
        and psd.slope_se is not None
        and abs(psd.slope) >= thresholds.slope_se * psd.slope_se
    ):
        flags.append("SLOPED")
    return tuple(flags)


type CrossNotApplicableReason = NotApplicableReason | Literal["different_grids"]
"""Why two fits have no residual cross spectrum: a reason of either fit, or unequal grids."""


class CrossSpectrum(BaseModel):
    """The Welch cross spectral density of the normalised residuals of two fits.

    A residual diagnostic only: it tells whether two fits on
    one grid leave correlated residuals, frequency by frequency. No fit, model or prep
    function takes it as input.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        kind (Literal['residual_cross_spectrum']): The lens.
        status (Literal['computed', 'not_applicable']): Whether the numbers exist.
        reason (CrossNotApplicableReason | None): Why not, for ``not_applicable``.
        normalised (tuple[Normalisation, Normalisation]): How each fit's residuals were scaled.
        frequency_unit (FrequencyUnit): One over the axis unit, or `NoUnit`.
        settings (WelchSettings): The Welch settings.
        n_points (int): Residual points of each fit.
        n_runs (int): Runs that gave segments.
        nperseg (int | None): Points per segment.
        n_segments (int): Segments averaged.
        step (float | None): Axis step of the runs.
        frequency (tuple[float, ...]): Bin frequencies.
        real (tuple[float, ...]): Real part of the one-sided density ``conj(X_first) X_second``.
        imag (tuple[float, ...]): Its imaginary part.
    """

    METHOD_ID: ClassVar[str] = "welch-csd-residual-cross-spectrum"

    model_config = _FROZEN

    kind: Literal["residual_cross_spectrum"] = "residual_cross_spectrum"
    status: Literal["computed", "not_applicable"]
    reason: CrossNotApplicableReason | None = None
    normalised: tuple[Normalisation, Normalisation]
    frequency_unit: FrequencyUnit
    settings: WelchSettings
    n_points: int = Field(ge=0)
    n_runs: int = Field(default=0, ge=0)
    nperseg: int | None = None
    n_segments: int = Field(default=0, ge=0)
    step: float | None = None
    frequency: tuple[float, ...] = ()
    real: tuple[float, ...] = ()
    imag: tuple[float, ...] = ()


def residual_cross_spectrum(
    first: FitResult,
    second: FitResult,
    *,
    axis_unit: str | None,
    engine: Engine | None = None,
    settings: WelchSettings | None = None,
) -> CrossSpectrum:
    """Compute the Welch CSD of two stored fits' normalised residuals; neither fit is changed.

    The segments, window, detrend and scaling are those of `welch_psd`, so the CSD of a fit
    with itself is its PSD; scipy.signal.csd(first, second) is the oracle (``conj`` on the
    first). Both fits must leave their residuals at the same points: equal ``x`` after the
    masked points are left out.

    Args:
        first (FitResult): The first fit.
        second (FitResult): The second fit.
        axis_unit (str | None): Unit of the shared abscissa; None gives `NoUnit`.
        engine (Engine | None): Evaluates the models; None uses spectrafit-core.
        settings (WelchSettings | None): Welch settings; None takes scipy's defaults.

    Returns:
        CrossSpectrum: The density, or ``not_applicable`` with the reason when either fit's
            residuals cannot be formed, the two grids differ, or fewer than two segments fit
            into uniform runs with one step.
    """
    chosen = WelchSettings() if settings is None else settings
    unit = frequency_unit(axis_unit)
    scaled: tuple[Normalisation, Normalisation] = (
        "sigma" if first.request.data.sigma is not None else "by_rms",
        "sigma" if second.request.data.sigma is not None else "by_rms",
    )

    def not_applicable(reason: CrossNotApplicableReason, n_points: int = 0) -> CrossSpectrum:
        return CrossSpectrum(
            status="not_applicable",
            reason=reason,
            normalised=scaled,
            frequency_unit=unit,
            settings=chosen,
            n_points=n_points,
        )

    a, b = _vector(first, engine), _vector(second, engine)
    if not isinstance(a, ResidualVector):
        return not_applicable(a)
    if not isinstance(b, ResidualVector):
        return not_applicable(b)
    x = np.asarray(a.x)
    if a.n != b.n or not np.array_equal(x, np.asarray(b.x)):
        return not_applicable("different_grids")
    nperseg = min(chosen.segment, a.n)
    found = _run_ranges(x, nperseg)
    if found.reason is not None or found.step is None:
        return not_applicable(found.reason or "too_few_segments", a.n)
    window = _hann(nperseg)
    first_runs = [a.array()[start:stop] for start, stop in found.ranges]
    second_runs = [b.array()[start:stop] for start, stop in found.ranges]
    total = np.zeros(nperseg // 2 + 1, dtype=np.complex128)
    count = 0
    for x_spectrum, y_spectrum in zip(
        _segment_spectra(first_runs, nperseg, window),
        _segment_spectra(second_runs, nperseg, window),
        strict=True,
    ):
        total += np.conjugate(x_spectrum) * y_spectrum
        count += 1
    density = np.asarray(
        _one_sided(
            total,
            nperseg=nperseg,
            count=count,
            step=found.step,
            window_power=float(np.sum(window**2)),
        ),
        dtype=np.complex128,
    )
    return CrossSpectrum(
        status="computed",
        normalised=(a.normalised, b.normalised),
        frequency_unit=unit,
        settings=chosen,
        n_points=a.n,
        n_runs=len(found.ranges),
        nperseg=nperseg,
        n_segments=count,
        step=found.step,
        frequency=tuple(float(f) for f in np.fft.rfftfreq(nperseg, d=found.step)),
        real=tuple(float(v) for v in density.real),
        imag=tuple(float(v) for v in density.imag),
    )
