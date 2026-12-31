"""Despike: flag spikes as a mask, never remove or replace a point.

Every method returns a mask; the axis, values and sigma of the output are those of the input,
bit for bit, so a despiked signal has as many points as before. The first method is the
recommended one and is the only one that warns of nothing:

- `Hampel`: Mask's Hampel deglitch (`flag_deglitch`), a point is flagged when it lies more than
  ``k`` scaled MADs of its x-width window from the window's median, the scale never below the
  global noise floor ``1.4826 * MAD(first differences) / sqrt(2)``. Hampel 1974,
  doi:10.1080/01621459.1974.10482962. ``window_x`` is the full window width in axis units, so
  ``window_x = 10 dx`` is a half window of 5 points on a uniform grid.
- `RunningMedian`, `Tukey3RS3R` and `RobustWhittaker` build a reference curve and flag the points
  with ``|y - reference| > k * floor``, the same global floor. Each warns once in the report.
  They need every point usable: a masked or non-finite point is refused, since a gap would
  change what the reference means. They need a uniform axis (`require_uniform`), so a
  non-uniform one raises `NonUniformAxisError`.

A spike is a one-off event in one scan. No filter can tell a narrow real feature from a spike
in a single scan, so record replicate scans: a spike is absent from the other scans of the same
condition, and only then is flagging it a measurement-based decision rather than a guess.
"""

import math
from typing import Annotated, ClassVar, Final, Literal, assert_never, override

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat

from spectrafit.prep.base import (
    PrepInputError,
    ReportedPreview,
    SignalDocument,
    prepared_signal,
    read_signal,
)
from spectrafit.prep.mask import MedianDeglitch, flag_deglitch, required_floor
from spectrafit.project.hashing import ContentHash, content_hash
from spectrafit.project.tiers import PreparedSignal, masked_of
from spectrafit.signal import mask_array, require_uniform, window_bounds
from spectrafit.steps import Door, FetchDocument, Step, Unit, register_step

DEFAULT_K: Final = 6.0  # Mask's shipped threshold for the deglitch
BISQUARE_C: Final = 4.685  # Tukey's bisquare tuning constant, 95 % efficiency at normal noise
IRLS_PASSES: Final = 10  # fixed number of reweighting passes of `RobustWhittaker`
_ROWS_BYTES: Final = 16_000_000  # bytes of window values held at once in the running median
_MIN_POINTS: Final = 5  # points the splitting of 3RS3R needs (two on each side of a 2-flat)
_MIN_WEIGHTED: Final = 2  # weighted points that fix the line the penalty leaves free

type Vector = npt.NDArray[np.float64]
type Flags = npt.NDArray[np.bool_]
type DespikeOption = Literal["running_median", "tukey_3rs3r", "robust_whittaker"]
_WEAKNESS: Final[dict[DespikeOption, str]] = {
    "running_median": "a running median cuts a feature narrower than half its window; "
    "it is flagged",
    "tukey_3rs3r": "3RS3R keeps a spike three points wide or more, which is then not flagged",
    "robust_whittaker": "a smooth reference flags a real feature sharper than its window",
}
type DespikeName = Literal["hampel", "running_median", "tukey_3rs3r", "robust_whittaker"]


class Hampel(BaseModel):
    """Hampel identifier with a global noise floor (Mask's deglitch), the recommended method.

    Attributes:
        METHOD_ID (ClassVar[str]): The id of this method.
        method (Literal['hampel']): Discriminator.
        window_x (PositiveFloat): Full width of the window in axis units, not in points.
        k (float): Threshold in scaled MADs, above 0; 6 is Mask's shipped value.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    METHOD_ID: ClassVar[str] = "despike-hampel"
    method: Literal["hampel"] = "hampel"
    window_x: PositiveFloat = Field(allow_inf_nan=False)
    k: float = Field(default=DEFAULT_K, gt=0.0, allow_inf_nan=False)


class RunningMedian(BaseModel):
    """Reference is the running median over the points within ``window_x / 2`` of each point.

    The window is the one of Hampel's deglitch (`spectrafit.signal.window_bounds`): ``window_x =
    10 dx`` is 11 points, ``7 dx`` is 7. The ends repeat the edge value (the ``nearest`` rule). A
    window narrower than three points, or as wide as the signal, is refused.

    Attributes:
        METHOD_ID (ClassVar[str]): The id of this method.
        method (Literal['running_median']): Discriminator.
        window_x (PositiveFloat): Full width of the window in axis units.
        k (float): Threshold in global noise floors, above 0.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    METHOD_ID: ClassVar[str] = "despike-running-median"
    method: Literal["running_median"] = "running_median"
    window_x: PositiveFloat = Field(allow_inf_nan=False)
    k: float = Field(default=DEFAULT_K, gt=0.0, allow_inf_nan=False)


class Tukey3RS3R(BaseModel):
    """Reference is Tukey's 3RS3R smoother: repeated running median of 3, splitting, again.

    It has no window: it works in points. A spike of one or two points is removed by the median
    of 3 and the splitting; one three points wide or wider is kept and not flagged.

    Attributes:
        METHOD_ID (ClassVar[str]): The id of this method.
        method (Literal['tukey_3rs3r']): Discriminator.
        k (float): Threshold in global noise floors, above 0.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    METHOD_ID: ClassVar[str] = "despike-tukey-3rs3r"
    method: Literal["tukey_3rs3r"] = "tukey_3rs3r"
    k: float = Field(default=DEFAULT_K, gt=0.0, allow_inf_nan=False)


class RobustWhittaker(BaseModel):
    """Reference is a bisquare-reweighted Whittaker smoother with a second-difference penalty.

    The penalty is ``lambda = (W / (2 pi))**4`` with ``W = window_x / dx`` points: in the
    wide-window limit the period at which the smoother passes half of a sinusoid's amplitude
    (0.60 at ``W = 4``, 0.52 at ``W = 10``). The weights start at 1 and are
    reweighted `IRLS_PASSES` times by the bisquare of ``r / (BISQUARE_C * floor)``.

    Attributes:
        METHOD_ID (ClassVar[str]): The id of this method.
        method (Literal['robust_whittaker']): Discriminator.
        window_x (PositiveFloat): Period of half amplitude, in axis units.
        k (float): Threshold in global noise floors, above 0.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    METHOD_ID: ClassVar[str] = "despike-robust-whittaker"
    method: Literal["robust_whittaker"] = "robust_whittaker"
    window_x: PositiveFloat = Field(allow_inf_nan=False)
    k: float = Field(default=DEFAULT_K, gt=0.0, allow_inf_nan=False)


type DespikeMethod = Annotated[
    Hampel | RunningMedian | Tukey3RS3R | RobustWhittaker, Field(discriminator="method")
]
"""One despike method; `Hampel` is the recommended one and the only one without a warning."""


class DespikeWarning(BaseModel):
    """The warning of one option: it names the method and says what it cannot tell apart.

    Attributes:
        code (Literal['DESPIKE_OPTION']): Stable warning code.
        method (DespikeOption): The method that was used.
        message (str): What the option does and what it misses.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: Literal["DESPIKE_OPTION"] = "DESPIKE_OPTION"
    method: DespikeOption
    message: str


class DespikeReport(BaseModel):
    """What a `Despike` flagged.

    Attributes:
        method (DespikeName): The method used.
        n_total (int): Points of the signal.
        n_flagged (int): Points this step flagged, whether or not they were masked before.
        n_masked (int): Points masked in the output.
        n_already_masked (int): Points the input had masked.
        noise_floor (float): The global noise floor of the threshold.
        warnings (tuple[DespikeWarning, ...]): One for an option, none for `Hampel`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: DespikeName
    n_total: int = Field(ge=2)
    n_flagged: int = Field(ge=0)
    n_masked: int = Field(ge=0)
    n_already_masked: int = Field(ge=0)
    noise_floor: float = Field(ge=0.0)
    warnings: tuple[DespikeWarning, ...] = ()


@register_step
class Despike(Step):
    """Flag spikes of a stored signal as a mask; no point is removed and no value replaced.

    Spikes are best found by replicate scans of the same condition (see the module docstring):
    a filter cannot tell a narrow real feature from a spike in one scan.

    Attributes:
        step (Literal['despike']): Discriminator of the PrepStep union.
        source (ContentHash): Content id of the stored input signal.
        method (DespikeMethod): `Hampel` (recommended) or an option with a warning.
    """

    unit: ClassVar[Unit] = "prepare"
    kind = "despike"
    summary = (
        "Flag spikes of a stored signal as a mask: Hampel with a global noise floor, or a "
        "running median, Tukey 3RS3R or robust Whittaker reference with a warning. Values stay; "
        "record replicate scans."
    )
    output_model: ClassVar[type[BaseModel]] = ReportedPreview[DespikeReport]

    step: Literal["despike"] = "despike"
    source: ContentHash
    method: DespikeMethod

    @override
    def run(
        self, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> ReportedPreview[DespikeReport]:
        # the preview of despike_signal on the stored source
        prepared, report = despike_signal(self, read_signal(self, self.source, fetch))
        return ReportedPreview(content_id=content_hash(prepared), signal=prepared, report=report)


def _three(values: Vector) -> Vector:
    # running median of 3, the two end values copied
    out = values.copy()
    out[1:-1] = np.median(np.stack((values[:-2], values[1:-1], values[2:])), axis=0)
    return out


def _three_r(values: Vector) -> Vector:
    # "3" repeated until nothing changes, then the end-point rule on the original ends
    current, following = values, _three(values)
    while not np.array_equal(following, current):
        current, following = following, _three(following)
    out = current.copy()
    out[0] = np.median((3.0 * out[1] - 2.0 * out[2], values[0], out[1]))
    out[-1] = np.median((out[-2], values[-1], 3.0 * out[-2] - 2.0 * out[-3]))
    return out


def tukey_3rs3r(values: Vector) -> Vector:
    """Smooth with Tukey's 3RS3R: 3R, then splitting of two-point flats, then 3R.

    Args:
        values (Vector): The values, finite, at least five.

    Returns:
        Vector: The smooth, ends by Tukey's end-point rule, two-point peaks and valleys split.
    """
    return _three_r(_split(_three_r(values)))


def _median3(first: Vector, second: Vector, third: Vector) -> Vector:
    # element-wise median of three arrays
    return np.median(np.stack((first, second, third)), axis=0)


def _split(values: Vector) -> Vector:
    # a flat of exactly two equal points that is a strict peak or valley is split: each of its
    # points becomes the median of itself, its outer neighbour and the line through the two
    # points outside; the tests read the input, so neighbouring splits do not interact
    out = values.copy()
    at = np.arange(2, values.size - 3)
    left, first, second, right = values[at - 1], values[at], values[at + 1], values[at + 2]
    peak = (left < first) & (right < second)
    hit = at[(first == second) & (peak | (left > first) & (right > second))]
    out[hit] = _median3(values[hit], values[hit - 1], 3.0 * values[hit - 1] - 2.0 * values[hit - 2])
    out[hit + 1] = _median3(
        values[hit + 1], values[hit + 2], 3.0 * values[hit + 2] - 2.0 * values[hit + 3]
    )
    return out


def running_median(values: Vector, half: int) -> Vector:
    """Return the running median over ``2 * half + 1`` points, the edge value repeated.

    Args:
        values (Vector): The values, finite.
        half (int): Points on each side of the centre, at least 1.

    Returns:
        Vector: The median of every window, as ``scipy.ndimage.median_filter(mode="nearest")``.
    """
    windows = sliding_window_view(np.pad(values, half, mode="edge"), 2 * half + 1)
    chunk = max(1, _ROWS_BYTES // (8 * (2 * half + 1)))
    out = np.empty(values.size)
    for start in range(0, values.size, chunk):
        out[start : start + chunk] = np.median(windows[start : start + chunk], axis=1)
    return out


def _penalty_bands(size: int) -> tuple[Vector, Vector, Vector]:
    # the diagonal and the first and second off-diagonal of D'D, D the second difference
    diagonal, first = np.zeros(size), np.zeros(size - 1)
    diagonal[:-2] += 1.0
    diagonal[1:-1] += 4.0
    diagonal[2:] += 1.0
    first[:-1] -= 2.0
    first[1:] -= 2.0
    return diagonal, first, np.ones(size - 2)


def _solve_pentadiagonal(diagonal: Vector, first: Vector, second: Vector, rhs: Vector) -> Vector:
    # solve a symmetric positive definite pentadiagonal system through its banded Cholesky
    # factor L (diagonal l0, first and second sub-diagonal l1, l2); the two leading zeros of
    # `forward` and the two trailing zeros of `out` stand for the points beyond the ends
    n = rhs.size
    d, e, f = diagonal.tolist(), [*first.tolist(), 0.0], [*second.tolist(), 0.0, 0.0]
    l0, l1, l2 = [0.0] * n, [0.0] * n, [0.0] * n
    near = middle = far = 0.0  # L[j, j-1], L[j, j-2], L[j+1, j-1]
    for j in range(n):
        lead = d[j] - near**2 - middle**2
        if lead <= np.finfo(np.float64).eps * d[j]:
            problem = "the Whittaker reference has too few weighted points to be determined"
            raise PrepInputError(problem, "use a narrower window_x or a signal with fewer outliers")
        l0[j] = math.sqrt(lead)
        l1[j] = (e[j] - far * near) / l0[j]
        l2[j] = f[j] / l0[j]
        near, middle, far = l1[j], far, l2[j]
    forward = [0.0, 0.0]
    for j in range(n):
        previous = (l1[j - 1] if j else 0.0) * forward[-1] + (
            l2[j - 2] if j > 1 else 0.0
        ) * forward[-2]
        forward.append((rhs[j] - previous) / l0[j])
    out = [0.0, 0.0]
    for j in range(n - 1, -1, -1):
        out.append((forward[j + 2] - l1[j] * out[-1] - l2[j] * out[-2]) / l0[j])
    return np.array(out[:1:-1])


def whittaker_reference(values: Vector, penalty: float, floor: float) -> Vector:
    """Fit the bisquare-reweighted Whittaker smoother, `IRLS_PASSES` solves from unit weights.

    Args:
        values (Vector): The values, finite, at least three.
        penalty (float): The weight of the squared second differences, above 0.
        floor (float): The noise floor that scales the bisquare, above 0.

    Returns:
        Vector: The fitted curve of the last pass.

    Raises:
        PrepInputError: The system is singular, too few points keep a weight.
    """
    diagonal, first, second = _penalty_bands(values.size)
    weights = np.ones(values.size)
    for _ in range(IRLS_PASSES):
        if np.count_nonzero(weights) < _MIN_WEIGHTED:
            problem = "the Whittaker reference has too few weighted points to be determined"
            raise PrepInputError(problem, "use a narrower window_x or a signal with fewer outliers")
        fit = _solve_pentadiagonal(
            weights + penalty * diagonal, penalty * first, penalty * second, weights * values
        )
        scaled = (values - fit) / (BISQUARE_C * floor)
        weights = np.where(np.abs(scaled) < 1.0, (1.0 - scaled**2) ** 2, 0.0)
    return fit


def _reference(
    method: RunningMedian | Tukey3RS3R | RobustWhittaker, axis: Vector, values: Vector, floor: float
) -> Vector:
    # the reference curve of an option, on a uniform axis
    step = abs(require_uniform(axis, "the signal").mean_step)
    match method:
        case RunningMedian():
            lower, upper = window_bounds(axis, method.window_x, "the signal")
            middle = values.size // 2
            half = middle - int(lower[middle])
            if half < 1 or lower[middle] == 0 or upper[middle] == values.size:
                problem = (
                    f"a window of {method.window_x:g} is not 3 points or more within {values.size}"
                )
                raise PrepInputError(problem, "use a window of 3 points or more, within the signal")
            return running_median(values, half)
        case Tukey3RS3R():
            if values.size < _MIN_POINTS:
                problem = f"3RS3R needs {_MIN_POINTS} points, the signal has {values.size}"
                raise PrepInputError(problem, "use Hampel on so short a signal")
            return tukey_3rs3r(values)
        case RobustWhittaker():
            penalty = (method.window_x / step / (2.0 * math.pi)) ** 4
            return whittaker_reference(values, penalty, floor)
        case _:
            assert_never(method)


def _flags(
    method: DespikeMethod, axis: Vector, values: Vector, before: Flags
) -> tuple[Flags, float]:
    # the points a method flags and the global noise floor it used
    match method:
        case Hampel():
            deglitch = MedianDeglitch(window_x=method.window_x, k_mad=method.k)
            flags, floor = flag_deglitch(deglitch, axis, values, before)
            _require_a_judged_point(deglitch, axis, values, before)
            return flags, floor
        case RunningMedian() | Tukey3RS3R() | RobustWhittaker():
            if before.any() or not np.isfinite(values).all():
                problem = f"{method.method} needs every point usable, but some are masked or null"
                raise PrepInputError(problem, "use hampel, or despike before masking")
            floor = required_floor(values, np.isfinite(values), "despike")
            reference = _reference(method, axis, values, floor)
            return np.abs(values - reference) > method.k * floor, floor
        case _:
            assert_never(method)


def _require_a_judged_point(
    deglitch: MedianDeglitch, axis: Vector, values: Vector, before: Flags
) -> None:
    """Refuse a Hampel window in which no point has enough usable neighbours to be judged.

    Such a window flags nothing and would read as a clean signal.

    Args:
        deglitch (MedianDeglitch): The Hampel window, threshold and least number of neighbours.
        axis (Vector): The x of each point.
        values (Vector): The y of each point.
        before (Flags): True at the points already masked.

    Raises:
        PrepInputError: No point has `min_neighbours` usable neighbours within ``window_x / 2``.
    """
    usable = np.isfinite(values) & ~before
    lower, upper = window_bounds(axis, deglitch.window_x)
    counts = np.concatenate(([0], np.cumsum(usable)))
    neighbours = counts[upper] - counts[lower] - usable
    if not (usable & (neighbours >= deglitch.min_neighbours)).any():
        problem = (
            f"no point has {deglitch.min_neighbours} usable neighbours within window_x / 2 ="
            f" {deglitch.window_x / 2:g}, so Hampel would judge nothing and flag nothing"
        )
        raise PrepInputError(problem, "use a window_x of at least four axis steps")


def _warnings(method: DespikeMethod) -> tuple[DespikeWarning, ...]:
    # what an option other than Hampel does wrong; empty for Hampel
    if isinstance(method, Hampel):
        return ()
    message = f"{method.method}: {_WEAKNESS[method.method]}; Hampel is recommended"
    return (DespikeWarning(method=method.method, message=message),)


def despike_signal(step: Despike, signal: SignalDocument) -> tuple[PreparedSignal, DespikeReport]:
    """Mask the spikes of a signal, on top of the input's own mask.

    Args:
        step (Despike): The step.
        signal (SignalDocument): The input signal; its content id must be ``step.source``.

    Returns:
        tuple[PreparedSignal, DespikeReport]: The signal with the larger mask, axis, values and
            sigma untouched, and the counts with the warning of an option.

    Raises:
        PrepInputError: The signal is not ``step.source``; fewer than three usable points or a
            noise floor of zero; an option meets a masked or null point, a window narrower than
            three points or wider than the signal, a signal too short for 3RS3R, or a
            Whittaker system without enough weighted points.
        NonUniformAxisError: An option got a non-uniform axis.
    """  # noqa: DOC502  # raised by prepared_signal, the deglitch and the axis checks
    axis, values = signal.axis, signal.values
    before = mask_array(axis.size, masked_of(signal))
    flags, floor = _flags(step.method, axis, values, before)
    union = before | flags
    prepared = prepared_signal(
        step,
        step.source,
        signal,
        axis,
        values,
        sigma=signal.sigma,
        masked=tuple(int(i) for i in np.flatnonzero(union)),
    )
    report = DespikeReport(
        method=step.method.method,
        n_total=axis.size,
        n_flagged=int(flags.sum()),
        n_masked=int(union.sum()),
        n_already_masked=int(before.sum()),
        noise_floor=floor,
        warnings=_warnings(step.method),
    )
    return prepared, report
