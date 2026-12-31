"""Combine: difference, sum or ratio of two signals on the overlap of their ranges.

The output axis is the axis of A (``source``) cut to the overlap of both ranges; B (``other``)
is interpolated linearly onto it and never extrapolated, so the result range is the overlap.
With ``B'`` for B on that axis and ``s`` the ``scale``:

- ``difference``: ``A - s B'``; ``sum``: ``A + s B'``; both with ``sigma^2 = sigma_A^2 + s^2
  sigma_B'^2``;
- ``ratio``: ``A / B'`` with ``r = A / B'`` and ``sigma_r = sqrt(sigma_A^2 + r^2 sigma_B'^2) /
  |B'|``, which equals the relative form ``|r| sqrt((sigma_A / A)^2 + (sigma_B' / B')^2)`` and
  stays finite at ``A = 0``. A ratio has no ``scale``: a ``scale`` other than 1 is refused.

``sigma_B'`` is B's sigma propagated through the interpolation weights (`interpolate`). A and B
are taken as independent, and `CombineReport` says so (``covariance_note``); correlation
between them is never assumed away silently. An input with sigma on only one side is refused,
because any sigma assumed for the other would be a number nobody measured. A point is masked
(value and sigma null) where A is masked, where B' is not usable (it leans on a masked point),
where ``|B'| < ratio_floor`` for a ratio, and where the result or its sigma is not finite and
positive, so a ratio is never infinite. The output sigma is correlated when B was interpolated
between its own points. The ratio of two signals with the same value unit has the unit ``"1"``;
with differing units it has ``"—"`` (`ratio_unit`). Sigma propagation after JCGM 100:2008,
section 5.1.
"""

from typing import ClassVar, Final, Literal, Self, assert_never, override

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectrafit.prep.base import (
    PrepInputError,
    ReportedPreview,
    SignalDocument,
    merged_signal,
    read_signal,
)
from spectrafit.prep.interpolation import interpolate
from spectrafit.prep.merge import FinitePositive
from spectrafit.prep.units import ratio_unit
from spectrafit.project.hashing import ContentHash, content_hash
from spectrafit.project.tiers import PreparedSignal, masked_of
from spectrafit.signal import AxisError, check_axis, mask_array
from spectrafit.steps import Door, FetchDocument, Step, Unit, register_step

METHOD_ID: Final = "combine-on-overlap-with-sigma"

_MIN_POINTS: Final = 2  # output points that make a signal

type Vector = npt.NDArray[np.float64]
type Flags = npt.NDArray[np.bool_]


class CombineReport(BaseModel):
    """How two signals were combined.

    Attributes:
        covariance_note (Literal['independent_assumed']): A and B are taken as independent;
            no covariance between them enters the output sigma.
        overlap_lo (float): Lower end of the overlap of both axes.
        overlap_hi (float): Upper end of the overlap of both axes.
        n_masked (int): Output points that are masked, for any reason.
        n_below_floor (int): Points masked only because ``|B'| < ratio_floor``; 0 unless a ratio.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    covariance_note: Literal["independent_assumed"] = "independent_assumed"
    overlap_lo: float
    overlap_hi: float
    n_masked: int = Field(ge=0)
    n_below_floor: int = Field(ge=0)


@register_step
class Combine(Step):
    """Combine two stored signals into their difference, sum or ratio on the overlap.

    Attributes:
        step (Literal['combine']): Discriminator of the PrepStep union.
        source (ContentHash): Content id of A; its axis, cut to the overlap, is the output axis.
        other (ContentHash): Content id of B, interpolated onto A's axis, never extrapolated.
        operation (Literal['difference', 'sum', 'ratio']): ``A - s B'``, ``A + s B'`` or
            ``A / B'``.
        scale (float): The factor ``s`` of B' in a difference or sum; finite. A ratio takes 1.
        ratio_floor (FinitePositive): Required, with no default: points where ``|B'|`` is
            below it are masked in a ratio. It is required for every operation so that a step
            that changes to ``ratio`` later has already named it.
    """

    unit: ClassVar[Unit] = "prepare"
    kind = "combine"
    summary = (
        "Combine two stored signals into difference, sum or ratio on the overlap of their "
        "ranges, with sigma propagated and a ratio masked where B is below a floor."
    )
    output_model: ClassVar[type[BaseModel]] = ReportedPreview[CombineReport]

    step: Literal["combine"] = "combine"
    source: ContentHash
    other: ContentHash
    operation: Literal["difference", "sum", "ratio"]
    scale: float = Field(default=1.0, allow_inf_nan=False)
    ratio_floor: FinitePositive

    @model_validator(mode="after")
    def _ratio_has_no_scale(self) -> Self:
        # refuse a scale the ratio would ignore, so it never reads as if it had an effect.
        if self.operation == "ratio" and self.scale != 1.0:
            message = "a ratio has no scale: leave scale at 1.0, or scale the signal first"
            raise ValueError(message)
        return self

    @override
    def run(
        self, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> ReportedPreview[CombineReport]:
        # the preview of combine_signals on the two stored sources
        first = read_signal(self, self.source, fetch)
        prepared, report = combine_signals(self, first, read_signal(self, self.other, fetch))
        return ReportedPreview(content_id=content_hash(prepared), signal=prepared, report=report)


def _ascending(signal: SignalDocument, name: str) -> None:
    # refuse a descending or non-monotonic axis, as Merge does
    if check_axis(signal.axis, name)[0] < 0.0:
        problem = f"{name} is descending; combine needs ascending axes"
        raise AxisError(problem, "reverse the signal before combining")


def _require_sigma_on_both_sides(first: SignalDocument, second: SignalDocument) -> None:
    # refuse a sigma on one side only: the other side's sigma would be invented
    if (first.sigma is None) != (second.sigma is None):
        missing = "source" if first.sigma is None else "other"
        problem = f"{missing} has no sigma while the other signal has one"
        raise PrepInputError(
            problem, "combine two signals that both have sigma, or two that have none"
        )


def _arithmetic(
    step: Combine, first: tuple[Vector, Vector | None], second: tuple[Vector, Vector | None]
) -> tuple[Vector, Vector | None]:
    # the operation and its propagated sigma on arrays that are finite everywhere
    (a, sa), (b, sb) = first, second
    match step.operation:
        case "difference":
            value, factor = a - step.scale * b, step.scale
        case "sum":
            value, factor = a + step.scale * b, step.scale
        case "ratio":
            value, factor = a / b, a / b
        case _:
            assert_never(step.operation)
    if sa is None or sb is None:
        return value, None
    sigma = np.hypot(sa, factor * sb)
    return value, sigma / np.abs(b) if step.operation == "ratio" else sigma


def combine_signals(
    step: Combine, first: SignalDocument, second: SignalDocument
) -> tuple[PreparedSignal, CombineReport]:
    """Combine two signals on the overlap of their ranges; see the module docstring.

    Args:
        step (Combine): The step.
        first (SignalDocument): A; its content id must be ``step.source``.
        second (SignalDocument): B; its content id must be ``step.other``.

    Returns:
        tuple[PreparedSignal, CombineReport]: The combined signal, with A's axis cut to the
            overlap and null at masked points, and how it was made.

    Raises:
        PrepInputError: A source does not match its input, the units of a difference or sum
            disagree, only one input has sigma, or the ranges share fewer than two points of A.
        AxisError: An axis is descending or not monotonic.
    """  # noqa: DOC502  # PrepInputError is also raised by merged_signal
    _ascending(first, "source")
    _ascending(second, "other")
    _require_sigma_on_both_sides(first, second)
    lo, hi = max(first.axis[0], second.axis[0]), min(first.axis[-1], second.axis[-1])
    inside = (first.axis >= lo) & (first.axis <= hi)
    if int(inside.sum()) < _MIN_POINTS:
        problem = f"the ranges of source and other share {int(inside.sum())} points of source"
        raise PrepInputError(problem, "combine signals whose ranges overlap in two or more points")
    grid = first.axis[inside]
    own_masked = mask_array(first.axis.size, masked_of(first))[inside]
    other, other_sigma, usable = interpolate(
        second.axis,
        second.values,
        second.sigma,
        mask_array(second.axis.size, masked_of(second)),
        grid,
    )
    keep = ~own_masked & usable
    below = np.zeros_like(keep)
    if step.operation == "ratio":
        below = keep & (np.abs(other) < step.ratio_floor)
    keep &= ~below
    a_sigma = None if first.sigma is None else np.where(keep, first.sigma[inside], 1.0)
    b_sigma = None if other_sigma is None else np.where(keep, other_sigma, 1.0)
    with np.errstate(over="ignore", invalid="ignore"):
        value, sigma = _arithmetic(
            step,
            (np.where(keep, first.values[inside], 0.0), a_sigma),
            (np.where(keep, other, 1.0), b_sigma),
        )
    keep &= np.isfinite(value)
    if sigma is not None:
        keep &= np.isfinite(sigma) & (sigma > 0.0)
    prepared = merged_signal(
        step,
        (step.source, step.other),
        (first, second),
        grid,
        np.where(keep, value, np.nan),
        sigma=None if sigma is None else np.where(keep, sigma, np.nan),
        masked=tuple(int(i) for i in np.flatnonzero(~keep)),
        correlates=not bool(np.isin(grid, second.axis).all()),
        value_unit=(
            ratio_unit(first.value_unit, second.value_unit) if step.operation == "ratio" else None
        ),
        counts=step.operation == "sum" and step.scale == 1.0,
    )
    report = CombineReport(
        overlap_lo=float(lo),
        overlap_hi=float(hi),
        n_masked=int((~keep).sum()),
        n_below_floor=int(below.sum()),
    )
    return prepared, report
