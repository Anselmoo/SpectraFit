"""Smooth: linear smoothers that record what they cost in axis units.

A smoother is a linear operator on each run of unmasked points: a symmetric kernel inside, an
edge rule that keeps constants at the ends (moving average and Gaussian: the kernel cut at the
run's end and renormalised; Savitzky-Golay: the polynomial fitted to the first or last window).
Masked points never enter a window and keep their values bit for bit.

Every `Smooth` reports the equivalent Gaussian FWHM, ``2 sqrt(2 ln 2) sigma``: a moving
average uses its window's standard deviation (second-moment match), a Gaussian its nominal
sigma (the cut kernel's second moment gives 7.0626 points at 3, not 7.0645), and Savitzky-Golay,
whose kernel has negative lobes, the sigma of the Gaussian with the same half-power frequency.
The output sigma is the diagonal propagation; the signal stores ``sigma_correlated`` and a
fit refuses it. Savitzky and Golay 1964, doi:10.1021/ac60214a047; the Gaussian reach
``int(4 sigma + 0.5)`` is scipy.ndimage's.
"""

import math
from typing import Annotated, ClassVar, Final, Literal, Self, override

import numpy as np
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, PositiveFloat, model_validator

from spectrafit.prep.base import (
    PrepInputError,
    ReportedPreview,
    SignalDocument,
    prepared_signal,
    read_signal,
)
from spectrafit.prep.interpolation import Vector
from spectrafit.project.hashing import ContentHash, content_hash
from spectrafit.project.tiers import PreparedSignal, masked_of
from spectrafit.signal import mask_array, require_uniform, unmasked_runs
from spectrafit.steps import Door, FetchDocument, Step, Unit, register_step

FWHM_PER_SIGMA: Final = 2.0 * math.sqrt(2.0 * math.log(2.0))  # 2.3548: FWHM of a Gaussian / sigma
GAUSS_TRUNCATE: Final = 4.0  # a Gaussian kernel reaches int(4 sigma + 0.5) points each side
SMOOTH_BIAS_RATIO: Final = 0.2
"""Equivalent FWHM over the narrowest peak's FWHM above which smoothing warns; a new value is a new
`SMOOTH_BIAS_RATIO_VERSION`."""
SMOOTH_BIAS_RATIO_VERSION: Final = 1
_SCAN: Final = 8192  # frequencies scanned between 0 and pi for the half-power crossing
_HALF_POWER_GAIN: Final = 1.0 / math.sqrt(2.0)


def _odd(window: int) -> int:
    # an even window has no centre point
    if window % 2 == 0:
        message = "the window must be odd, so the smoothed point sits in its centre"
        raise ValueError(message)
    return window


type OddWindow = Annotated[int, Field(ge=3), AfterValidator(_odd)]


class MovingAverage(BaseModel):
    """Equal weights over ``window`` points.

    Attributes:
        METHOD_ID (ClassVar[str]): The id of this method.
        method (Literal['moving_average']): Discriminator.
        window (OddWindow): Odd number of points, at least 3.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    METHOD_ID: ClassVar[str] = "moving-average-smoother"
    method: Literal["moving_average"] = "moving_average"
    window: OddWindow


class SavitzkyGolay(BaseModel):
    """Local polynomial fit of ``polyorder`` over ``window`` points, value at the centre.

    Attributes:
        METHOD_ID (ClassVar[str]): The id of this method.
        method (Literal['savitzky_golay']): Discriminator.
        window (OddWindow): Odd number of points, at least 3.
        polyorder (int): Order of the polynomial, at most ``window - 2`` (the identity above).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    METHOD_ID: ClassVar[str] = "savitzky-golay-smoother"
    method: Literal["savitzky_golay"] = "savitzky_golay"
    window: OddWindow
    polyorder: int = Field(ge=0)

    @model_validator(mode="after")
    def _smooths(self) -> Self:
        # a polynomial of order window - 1 reproduces the data
        if self.polyorder > self.window - 2:
            message = "the polynomial order must be at most window - 2"
            raise ValueError(message)
        return self


class GaussianKernel(BaseModel):
    """Gaussian weights of standard deviation ``sigma_points``, cut at four sigma.

    Attributes:
        METHOD_ID (ClassVar[str]): The id of this method.
        method (Literal['gaussian']): Discriminator.
        sigma_points (float): Standard deviation in points, finite and at least 0.5.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    METHOD_ID: ClassVar[str] = "gaussian-smoother"
    method: Literal["gaussian"] = "gaussian"
    sigma_points: float = Field(ge=0.5, allow_inf_nan=False)

    @property
    def window(self) -> int:
        """Give the number of points of the kernel without building it.

        Returns:
            int: ``2 int(4 sigma + 0.5) + 1``, an odd number; ``4 sigma + 0.5`` counts as the
                largest float where it overflows.
        """
        return 2 * int(min(GAUSS_TRUNCATE * self.sigma_points + 0.5, np.finfo(float).max)) + 1


type Smoother = Annotated[
    MovingAverage | SavitzkyGolay | GaussianKernel, Field(discriminator="method")
]
"""One linear smoother."""


class SmoothReport(BaseModel):
    """What a `Smooth` did and what it cost.

    Attributes:
        equivalent_fwhm_points (PositiveFloat): FWHM of the equivalent Gaussian, in points.
        equivalent_fwhm (PositiveFloat): The same in axis units.
        axis_unit (str): The unit of ``equivalent_fwhm``.
        n_segments (int): Runs that were smoothed.
        short_runs (tuple[tuple[int, int], ...]): Index ranges of runs shorter than the kernel.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    equivalent_fwhm_points: PositiveFloat
    equivalent_fwhm: PositiveFloat
    axis_unit: str
    n_segments: int = Field(ge=1)
    short_runs: tuple[tuple[int, int], ...] = ()


@register_step
class Smooth(Step):
    """Smooth a stored signal with a linear smoother and record its equivalent FWHM.

    Attributes:
        step (Literal['smooth']): Discriminator of the PrepStep union.
        source (ContentHash): Content id of the stored input signal.
        method (Smoother): The smoother.
        mask_policy (Literal['raise', 'per_segment']): ``raise`` refuses a signal with masked
            points; ``per_segment`` smooths each run of unmasked points on its own.
        short_run (Literal['copy_unsmoothed', 'mask']): A run shorter than the kernel keeps
            its values or is masked.
    """

    unit: ClassVar[Unit] = "prepare"
    kind = "smooth"
    summary = (
        "Smooth a stored signal (moving average, Savitzky-Golay or Gaussian); the report "
        "gives the equivalent Gaussian FWHM in points and axis units."
    )
    output_model: ClassVar[type[BaseModel]] = ReportedPreview[SmoothReport]

    step: Literal["smooth"] = "smooth"
    source: ContentHash
    method: Smoother
    mask_policy: Literal["raise", "per_segment"] = "raise"
    short_run: Literal["copy_unsmoothed", "mask"] = "copy_unsmoothed"

    @override
    def run(
        self, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> ReportedPreview[SmoothReport]:
        # the preview of smooth_signal on the stored source
        prepared, report = smooth_signal(self, read_signal(self, self.source, fetch))
        return ReportedPreview(content_id=content_hash(prepared), signal=prepared, report=report)


def smoothing_bias_ratio(equivalent_fwhm: float, narrowest_fwhm: float) -> float:
    """Return the smoother's width relative to the narrowest peak it was applied to.

    Args:
        equivalent_fwhm (float): `SmoothReport.equivalent_fwhm`, in axis units.
        narrowest_fwhm (float): FWHM of the narrowest peak in the same units, finite and positive.

    Returns:
        float: The ratio; above `SMOOTH_BIAS_RATIO` the fit to smoothed data is visibly wider.

    Raises:
        PrepInputError: A width is not finite and positive (zero, negative, NaN or infinite).
    """
    widths = (equivalent_fwhm, narrowest_fwhm)
    if not all(math.isfinite(width) and width > 0.0 for width in widths):
        problem = "both widths must be finite and positive"
        raise PrepInputError(problem, "give both widths as positive numbers in one axis unit")
    return equivalent_fwhm / narrowest_fwhm


class SmoothingBiasWarning(BaseModel):
    """The smoother is wide next to the narrowest peak, so a fit to it reads too wide.

    A warning is a value, not an exception: the caller (a fit or a report) decides what to do
    with it, and the library never prints. It is not stored in `Smooth` or `SmoothReport`, so
    the step plan hash is unchanged.

    Attributes:
        code (Literal['SMOOTHING_BIAS']): Stable warning code.
        ratio (PositiveFloat): Equivalent FWHM over the narrowest peak FWHM.
        threshold (PositiveFloat): The `SMOOTH_BIAS_RATIO` the ratio exceeded.
        threshold_version (int): The `SMOOTH_BIAS_RATIO_VERSION` of ``threshold``, at least 1.
        narrowest_fwhm (PositiveFloat): FWHM of the narrowest peak, in axis units.
        axis_unit (str): The unit of ``narrowest_fwhm`` (that of the smoothed axis).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: Literal["SMOOTHING_BIAS"] = "SMOOTHING_BIAS"
    ratio: PositiveFloat
    threshold: PositiveFloat
    threshold_version: int = Field(ge=1)
    narrowest_fwhm: PositiveFloat
    axis_unit: str


def smoothing_bias_warning(
    report: SmoothReport, narrowest_fwhm: float
) -> SmoothingBiasWarning | None:
    """Return a warning when the smoother is too wide for the narrowest peak, else ``None``.

    The rule is strict: a computed quotient equal to the float `SMOOTH_BIAS_RATIO` is silent
    (rounding of the quotient decides widths that are 0.2 apart only on paper). A ``narrowest_fwhm``
    that is not finite and positive is refused by `smoothing_bias_ratio` with a `PrepInputError`.

    Args:
        report (SmoothReport): What the `Smooth` step reported.
        narrowest_fwhm (float): FWHM of the narrowest peak in the same axis unit as
            ``report.axis_unit``, supplied by the caller, finite and positive.

    Returns:
        SmoothingBiasWarning | None: The warning, or ``None`` at or below the threshold.
    """
    ratio = smoothing_bias_ratio(report.equivalent_fwhm, narrowest_fwhm)
    if ratio <= SMOOTH_BIAS_RATIO:
        return None
    return SmoothingBiasWarning(
        ratio=ratio,
        threshold=SMOOTH_BIAS_RATIO,
        threshold_version=SMOOTH_BIAS_RATIO_VERSION,
        narrowest_fwhm=narrowest_fwhm,
        axis_unit=report.axis_unit,
    )


def _half_power_sigma(kernel: Vector) -> float:
    # return the sigma of the Gaussian that has the kernel's half-power frequency.
    half = kernel.size // 2
    omega = np.linspace(0.0, math.pi, _SCAN)
    gain = kernel[half] + 2.0 * np.cos(np.outer(omega, np.arange(1, half + 1))) @ kernel[half + 1 :]
    first = int(np.flatnonzero(gain <= _HALF_POWER_GAIN)[0])
    # the gain falls through the half-power gain between two grid points: interpolate linearly
    pair = [first, first - 1]
    return math.sqrt(math.log(2.0)) / float(np.interp(_HALF_POWER_GAIN, gain[pair], omega[pair]))


def equivalent_fwhm_points(method: Smoother) -> float:
    """Return the FWHM, in points, of the Gaussian that smooths as much as the method.

    Args:
        method (Smoother): The smoother.

    Returns:
        float: See the module docstring for the definition per smoother.

    Examples:
        >>> f"{equivalent_fwhm_points(GaussianKernel(sigma_points=3.0)):.4f}"
        '7.0645'
    """
    if isinstance(method, GaussianKernel):
        return FWHM_PER_SIGMA * method.sigma_points
    if isinstance(method, MovingAverage):
        return FWHM_PER_SIGMA * math.sqrt((method.window**2 - 1) / 12.0)
    return FWHM_PER_SIGMA * _half_power_sigma(_taps(method)[0])


def linear_response(method: Smoother) -> tuple[float, ...]:
    """Return a smoother's transfer function as FIR taps: its interior kernel.

    The kernel is applied centred, so its phase is zero; the edge rows are not shift-invariant
    and have no transfer function. The taps sum to one.

    Args:
        method (Smoother): The smoother.

    Returns:
        tuple[float, ...]: The odd number of taps, symmetric about the centre.

    Examples:
        >>> linear_response(MovingAverage(window=3)) == (1 / 3, 1 / 3, 1 / 3)
        True
    """
    return tuple(float(tap) for tap in _taps(method)[0])


def _taps(method: Smoother) -> tuple[Vector, Vector]:
    # return a smoother's interior kernel and its left edge rows.
    half = method.window // 2
    if isinstance(method, SavitzkyGolay):
        # offsets in units of the half window keep the Vandermonde matrix well scaled
        offsets = np.arange(-half, half + 1) / half
        fit = np.linalg.pinv(np.vander(offsets, method.polyorder + 1, increasing=True))
        rows = np.vander(offsets[:half], method.polyorder + 1, increasing=True)
        return fit[0], rows @ fit
    if isinstance(method, MovingAverage):
        kernel = np.full(method.window, 1.0 / method.window)
    else:
        kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / method.sigma_points) ** 2)
        kernel = kernel / kernel.sum()
    edge = np.zeros((half, kernel.size))
    for i in range(half):
        cut = kernel[half - i :]
        edge[i, : cut.size] = cut / cut.sum()
    return kernel, edge


def _apply(kernel: Vector, edge: Vector, run: Vector) -> Vector:
    # apply the operator to one run: convolution inside, edge rows at both ends.
    width, half = kernel.size, kernel.size // 2
    out = np.empty_like(run)
    out[half : run.size - half] = np.convolve(run, kernel, mode="valid")
    out[:half] = edge @ run[:width]
    out[run.size - half :] = edge[::-1, ::-1] @ run[run.size - width :]
    return out


def smooth_signal(step: Smooth, signal: SignalDocument) -> tuple[PreparedSignal, SmoothReport]:
    """Smooth every run of unmasked points that is at least as long as the kernel.

    The kernel is built only if a run is as long as it, so a kernel longer than the signal costs no
    memory and is refused with the same error at any size.

    Args:
        step (Smooth): The step.
        signal (SignalDocument): The input signal; its content id must be ``step.source``.

    Returns:
        tuple[PreparedSignal, SmoothReport]: The smoothed signal and what it cost.

    Raises:
        PrepInputError: The signal has masked points and ``mask_policy`` is ``raise``, or no
            run is as long as the kernel.
        NonUniformAxisError: A run to smooth has a non-uniform axis.
    """  # noqa: DOC502  # NonUniformAxisError is raised by require_uniform
    masked = mask_array(signal.axis.size, masked_of(signal))
    if step.mask_policy == "raise" and masked.any():
        problem = f"smooth got a signal with {int(masked.sum())} masked points"
        raise PrepInputError(problem, "set mask_policy to per_segment to smooth each unmasked run")
    runs = unmasked_runs(masked)
    smoothed = [(start, stop) for start, stop in runs if stop - start >= step.method.window]
    short = [(start, stop) for start, stop in runs if stop - start < step.method.window]
    if not smoothed:
        problem = f"no run of unmasked points reaches the kernel length {step.method.window}"
        raise PrepInputError(problem, "use a smaller window or mask less")
    kernel, edge = _taps(step.method)
    values = signal.values.copy()
    sigma = None if signal.sigma is None else signal.sigma.copy()
    steps: list[float] = []
    for start, stop in smoothed:
        name = f"the run {start}:{stop}"
        steps.append(abs(require_uniform(signal.axis[start:stop], name).mean_step))
        values[start:stop] = _apply(kernel, edge, values[start:stop])
        if sigma is not None:
            sigma[start:stop] = np.sqrt(_apply(kernel**2, edge**2, sigma[start:stop] ** 2))
    if step.short_run == "mask":
        for start, stop in short:
            masked[start:stop] = True
    points = equivalent_fwhm_points(step.method)
    prepared = prepared_signal(
        step,
        step.source,
        signal,
        signal.axis,
        values,
        sigma=sigma,
        masked=tuple(int(i) for i in np.flatnonzero(masked)),
        correlates=True,
        counts=False,
    )
    report = SmoothReport(
        equivalent_fwhm_points=points,
        equivalent_fwhm=points * float(np.median(steps)),
        axis_unit=signal.axis_unit,
        n_segments=len(steps),
        short_runs=tuple(short),
    )
    return prepared, report
