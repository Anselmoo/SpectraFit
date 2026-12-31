"""Derivative: first derivative on any sorted grid and a cumulative trapezoid.

Two methods, both linear in the values, so the output sigma is the diagonal propagation through
the stencil weights, ``sigma_i^2 = sum_j w_ij^2 sigma_j^2``, and is flagged correlated (the
stencils of neighbouring points share data, so a fit refuses it):

- `CentralDifference`: the derivative of the parabola through three neighbouring points, which
  is second order on any sorted grid (``h1 = x_i - x_(i-1)``, ``h2 = x_(i+1) - x_i``; the
  weights ``-h2 / (h1 (h1 + h2))``, ``(h2 - h1) / (h1 h2)``, ``h1 / (h2 (h1 + h2))``). The end
  points use the three points at that end, which is second order too. Fornberg 1988,
  doi:10.1090/S0025-5718-1988-0935077-0.
- `SavitzkyGolay`: the derivative of the local polynomial of order ``polyorder`` over ``window``
  points, at the centre; at the first and last ``window // 2`` points the polynomial fitted to the
  first or last window, as the smoother does. It needs a uniform axis (`require_uniform`).
  Savitzky and Golay 1964, doi:10.1021/ac60214a047.

The derivative has the value unit ``"<value unit>/<axis unit>"`` (`derivative_unit`). Only the
first derivative exists. `cumulative_trapezoid` is a plain helper and no PrepStep: it returns
numbers, not a signal with lineage.
"""

from fractions import Fraction
from typing import Annotated, ClassVar, Final, Literal, Self, assert_never, override

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectrafit.prep.base import (
    PrepInputError,
    ReportedPreview,
    SignalDocument,
    prepared_signal,
    read_signal,
)
from spectrafit.prep.smooth import OddWindow
from spectrafit.prep.units import derivative_unit
from spectrafit.project.hashing import ContentHash, content_hash
from spectrafit.project.tiers import PreparedSignal, masked_of
from spectrafit.signal import AxisError, check_axis, mask_array, require_uniform, unmasked_runs
from spectrafit.steps import Door, FetchDocument, Step, Unit, register_step

# the method of `cumulative_trapezoid`; the two classes carry their own ids
METHOD_ID: Final = "trapezoid-running-integral"
THREE_POINTS: Final = 3  # nodes of the central-difference stencil

type Vector = npt.NDArray[np.float64]
"""Savitzky-Golay derivative weights per unit step: the interior kernel, the first and the
last ``window // 2`` rows."""


class CentralDifference(BaseModel):
    """Three-point derivative on the actual axis spacing, second order on any sorted grid.

    Attributes:
        METHOD_ID (ClassVar[str]): The id of this method.
        method (Literal['central_difference']): Discriminator.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    METHOD_ID: ClassVar[str] = "central-difference-derivative"
    method: Literal["central_difference"] = "central_difference"


class SavitzkyGolay(BaseModel):
    """Derivative of the local polynomial of order ``polyorder`` over ``window`` points.

    Attributes:
        METHOD_ID (ClassVar[str]): The id of this method.
        method (Literal['savitzky_golay']): Discriminator.
        window (OddWindow): Odd number of points, at least 3.
        polyorder (int): Order of the polynomial, at least 1 and at most ``window - 2``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    METHOD_ID: ClassVar[str] = "savitzky-golay-derivative"
    method: Literal["savitzky_golay"] = "savitzky_golay"
    window: OddWindow
    polyorder: int = Field(ge=1)

    @model_validator(mode="after")
    def _differentiates(self) -> Self:
        # a polynomial of order window - 1 reproduces the data, so its slope is noise
        if self.polyorder > self.window - 2:
            message = "the polynomial order must be at most window - 2"
            raise ValueError(message)
        return self


type DerivativeMethod = Annotated[CentralDifference | SavitzkyGolay, Field(discriminator="method")]
"""One derivative method."""


class DerivativeReport(BaseModel):
    """What a `Derivative` used.

    Attributes:
        stencil_points (int): Points of the stencil: 3 for central difference, else the window.
        value_unit (str): The unit of the derivative values.
        n_segments (int): Runs of unmasked points that were differentiated.
        short_runs (tuple[tuple[int, int], ...]): Index ranges of runs shorter than the stencil,
            masked in the output.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    stencil_points: int = Field(ge=THREE_POINTS)
    value_unit: str
    n_segments: int = Field(ge=1)
    short_runs: tuple[tuple[int, int], ...] = ()


@register_step
class Derivative(Step):
    """Differentiate a stored signal once, with sigma propagated through the stencil.

    Attributes:
        step (Literal['derivative']): Discriminator of the PrepStep union.
        source (ContentHash): Content id of the stored input signal.
        method (DerivativeMethod): Central difference or Savitzky-Golay.
        mask_policy (Literal['raise', 'per_segment']): ``raise`` refuses a signal with masked
            points; ``per_segment`` differentiates each run of unmasked points on its own and
            masks the points of a run shorter than the stencil.
    """

    unit: ClassVar[Unit] = "prepare"
    kind = "derivative"
    summary = (
        "First derivative of a stored signal: 3-point central difference on any sorted "
        "axis, or Savitzky-Golay on a uniform one, with sigma propagated by the stencil."
    )
    output_model: ClassVar[type[BaseModel]] = ReportedPreview[DerivativeReport]

    step: Literal["derivative"] = "derivative"
    source: ContentHash
    method: DerivativeMethod
    mask_policy: Literal["raise", "per_segment"] = "raise"

    @override
    def run(
        self, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> ReportedPreview[DerivativeReport]:
        # the preview of differentiate on the stored source
        prepared, report = differentiate(self, read_signal(self, self.source, fetch))
        return ReportedPreview(content_id=content_hash(prepared), signal=prepared, report=report)


def cumulative_trapezoid(x: Vector, y: Vector) -> Vector:
    """Integrate ``y`` over ``x`` with the trapezoid rule, cumulatively from the first point.

    This is a helper and no PrepStep: it records no lineage and is not in the registry.

    Args:
        x (Vector): A strictly monotonic axis of two or more points.
        y (Vector): The values, one per point of ``x``.

    Returns:
        Vector: ``out[i] = integral of y from x[0] to x[i]``, so ``out[0]`` is 0 and ``out[-1]``
            equals ``np.trapezoid(y, x)`` to rounding; negative for a descending axis.

    Raises:
        AxisError: ``x`` is not a usable axis, or ``y`` and ``x`` differ in length.
    """
    steps = check_axis(x)
    if y.shape != x.shape:
        problem = f"y has {y.size} values for an axis of {x.size} points"
        raise AxisError(problem, "give one value per axis point")
    return np.concatenate(([0.0], np.cumsum(0.5 * steps * (y[1:] + y[:-1]))))


def _central_weights(axis: Vector) -> tuple[npt.NDArray[np.intp], Vector]:
    # per point, the index of the first of its three nodes and the derivative weights there:
    # the derivative at t of the Lagrange basis on nodes a, b, c (interior: centred on t).
    n = axis.size
    start = np.clip(np.arange(n) - 1, 0, n - THREE_POINTS)
    a, b, c = axis[start], axis[start + 1], axis[start + 2]
    weights = np.stack(
        [
            ((axis - b) + (axis - c)) / ((a - b) * (a - c)),
            ((axis - a) + (axis - c)) / ((b - a) * (b - c)),
            ((axis - a) + (axis - b)) / ((c - a) * (c - b)),
        ],
        axis=1,
    )
    return start, weights


def _central(axis: Vector, values: Vector, sigma: Vector | None) -> tuple[Vector, Vector | None]:
    # three-point derivative on every point of one run
    start, weights = _central_weights(axis)
    index = start[:, None] + np.arange(THREE_POINTS)
    out = np.sum(weights * values[index], axis=1)
    if sigma is None:
        return out, None
    return out, np.sqrt(np.sum(weights**2 * sigma[index] ** 2, axis=1))


def _dot(left: list[Fraction], right: list[Fraction]) -> Fraction:
    # the exact sum of the products
    return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))


def _solve_exact(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Invert a small nonsingular rational matrix by Gauss-Jordan elimination.

    Args:
        matrix (list[list[Fraction]]): A square matrix with an inverse.

    Returns:
        list[list[Fraction]]: Its exact inverse.
    """
    n = len(matrix)
    rows = [row[:] + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(matrix)]
    for col in range(n):
        swap = next(r for r in range(col, n) if rows[r][col] != 0)
        rows[col], rows[swap] = rows[swap], rows[col]
        lead = rows[col][col]
        rows[col] = [x / lead for x in rows[col]]
        for r in range(n):
            factor = rows[r][col]
            if r != col and factor != 0:
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[col], strict=True)]
    return [row[n:] for row in rows]


def sg_slope_weights(window: int, polyorder: int) -> Vector:
    """Return the exact Savitzky-Golay first-derivative weights per unit step, rounded once.

    Row ``u + window // 2`` holds the weights that give the slope, at offset ``u`` from the centre
    of a window of ``window`` points, of the least-squares polynomial of degree ``polyorder``
    (interior points use the centre row, the first and last ``window // 2`` points the off-centre
    rows). The least-squares problem is solved in rational arithmetic and each weight is rounded
    to the nearest float once, so the weights are the same bits on every platform; a weight from
    LAPACK (``pinv``) differs in its last bits between BLAS builds, and a derivative near zero
    magnifies that past the cross-platform tolerance.

    Args:
        window (int): Odd number of points of the window.
        polyorder (int): Degree of the fitted polynomial, at least 1 and below ``window - 1``.

    Returns:
        Vector: A ``window`` by ``window`` matrix, row per evaluation offset, column per point.

    Examples:
        >>> sg_slope_weights(5, 2)[2].tolist()
        [-0.2, -0.1, 0.0, 0.1, 0.2]
    """
    offsets = [Fraction(i - window // 2) for i in range(window)]
    design = [[u**j for j in range(polyorder + 1)] for u in offsets]
    powers = [list(column) for column in zip(*design, strict=True)]
    inverse = _solve_exact([[_dot(row, column) for column in powers] for row in powers])
    taps = [[_dot(row, point) for row in inverse] for point in design]
    slopes = [[j * u ** max(j - 1, 0) for j in range(polyorder + 1)] for u in offsets]
    return np.array([[float(_dot(slope, tap)) for tap in taps] for slope in slopes])


def _sg(
    weights: Vector, step: float, values: Vector, sigma: Vector | None
) -> tuple[Vector, Vector | None]:
    # apply the weights to one run of at least window points; ``step`` is the signed axis step.
    # Element-wise products and np.sum, no BLAS: the same bits on every platform.
    width, half = weights.shape[0], weights.shape[0] // 2
    start = np.clip(np.arange(values.size) - half, 0, values.size - width)
    rows = weights[np.arange(values.size) - start]
    index = start[:, None] + np.arange(width)
    out = np.sum(rows * values[index], axis=1) / step
    if sigma is None:
        return out, None
    return out, np.sqrt(np.sum(rows**2 * sigma[index] ** 2, axis=1)) / abs(step)


def _run_derivative(
    method: DerivativeMethod, axis: Vector, values: Vector, sigma: Vector | None
) -> tuple[Vector, Vector | None]:
    # the derivative of one run of unmasked points
    match method:
        case CentralDifference():
            check_axis(axis, "the run")
            return _central(axis, values, sigma)
        case SavitzkyGolay():
            step = require_uniform(axis, "the run").mean_step
            return _sg(sg_slope_weights(method.window, method.polyorder), step, values, sigma)
        case _:
            assert_never(method)


def differentiate(
    step: Derivative, signal: SignalDocument
) -> tuple[PreparedSignal, DerivativeReport]:
    """Differentiate every run of unmasked points that is at least as long as the stencil.

    Args:
        step (Derivative): The step.
        signal (SignalDocument): The input signal; its content id must be ``step.source``.

    Returns:
        tuple[PreparedSignal, DerivativeReport]: The derivative on the same axis, with the unit
            ``"<value unit>/<axis unit>"`` and a correlated sigma if the input has one, and what
            was used. Masked points, and points of runs shorter than the stencil, are masked
            with NaN values.

    Raises:
        PrepInputError: The signal has masked points and ``mask_policy`` is ``raise``, or no
            run is as long as the stencil.
        AxisError: A run's axis is not strictly monotonic.
        NonUniformAxisError: Savitzky-Golay got a run with a non-uniform axis.
    """  # noqa: DOC502  # AxisError and NonUniformAxisError are raised by the axis checks
    masked = mask_array(signal.axis.size, masked_of(signal))
    if step.mask_policy == "raise" and masked.any():
        problem = f"derivative got a signal with {int(masked.sum())} masked points"
        raise PrepInputError(problem, "set mask_policy to per_segment to use each unmasked run")
    width = step.method.window if isinstance(step.method, SavitzkyGolay) else THREE_POINTS
    values = np.full(signal.axis.size, np.nan)
    sigma = None if signal.sigma is None else np.full(signal.axis.size, np.nan)
    runs = unmasked_runs(masked)
    short = tuple((start, stop) for start, stop in runs if stop - start < width)
    segments = len(runs) - len(short)
    for start, stop in runs:
        run = slice(start, stop)
        if stop - start < width:
            masked[run] = True
            continue
        out, out_sigma = _run_derivative(
            step.method,
            signal.axis[run],
            signal.values[run],
            None if signal.sigma is None else signal.sigma[run],
        )
        values[run] = out
        if sigma is not None and out_sigma is not None:
            sigma[run] = out_sigma
    if segments == 0:
        problem = f"no run of unmasked points reaches the stencil length {width}"
        raise PrepInputError(problem, "use a smaller window or mask less")
    unit = derivative_unit(signal.value_unit, signal.axis_unit)
    prepared = prepared_signal(
        step,
        step.source,
        signal,
        signal.axis,
        values,
        sigma=sigma,
        masked=tuple(int(i) for i in np.flatnonzero(masked)),
        correlates=True,
        value_unit=unit,
        counts=False,
    )
    report = DerivativeReport(
        stencil_points=width, value_unit=unit, n_segments=segments, short_runs=short
    )
    return prepared, report
