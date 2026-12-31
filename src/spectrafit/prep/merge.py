"""Merge: average scans on the union range with a per-point count and Birge ratio.

A scan contributes only inside its own range (linear interpolation, never extrapolated) and
through unmasked points. ``inverse_variance``: ``w = 1 / s_k^2``, ``s = 1 / sqrt(sum w)``;
``equal``: ``w = 1``, ``s = sqrt(sum s_k^2) / n``; the mean is ``sum(w y_k) / sum(w)``. The
Birge ratio is ``sqrt(chi2 / (n - 1))`` with ``chi2 = sum((y_k - y_w)^2 / s_k^2)`` about the
inverse-variance mean ``y_w`` whatever the weighting, null for ``n < 2``. With the same axis
in every scan and the default grid the merge runs point for point; with equal weighting its
mean is bit for bit ``numpy.mean`` over the stack. Points with fewer than ``min_contrib``
scans are masked (value and sigma null with none). A run of 5 or more points above
``birge_warn`` is a flagged region naming the scan whose removal lowers the ratio most. A
global ratio above ``birge_global_warn`` warns too (understated sigmas flag no region); the
merged sigma is never inflated by it.
Birge 1932, doi:10.1103/PhysRev.40.207.
"""

from typing import Annotated, ClassVar, Final, Literal, override

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt

from spectrafit.prep.base import (
    PrepInputError,
    ReportedPreview,
    SignalDocument,
    merged_signal,
    read_signal,
)
from spectrafit.prep.interpolation import UniformAxis, Vector, interpolate
from spectrafit.project.hashing import ContentHash, content_hash
from spectrafit.project.tiers import PreparedSignal, masked_of
from spectrafit.signal import (
    AxisError,
    check_axis,
    identical_axes,
    mask_array,
    true_runs,
    union_grid,
)
from spectrafit.steps import Door, FetchDocument, Step, Unit, register_step

METHOD_ID: Final = "inverse-variance-merge-with-birge-ratio"

MIN_REGION: Final = 5  # consecutive points above the Birge threshold that make a region
_PAIR: Final = 2  # scans a Birge ratio needs

type FinitePositive = Annotated[PositiveFloat, Field(allow_inf_nan=False)]
"""A finite float above zero; infinity has no RFC 8785 form, so no step digest."""
type Flags = npt.NDArray[np.bool_]
type MergeWarning = Literal["N_CONTRIB_VARIES", "BIRGE_HIGH"]


class UnionGrid(BaseModel):
    """The uniform grid over the union of the scans' ranges.

    Attributes:
        kind (Literal['union']): Discriminator against an explicit axis.
        step (Literal['smallest_input'] | FinitePositive): Spacing; the scans' smallest step.
        max_points (PositiveInt): Most points the grid may have.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["union"] = "union"
    step: Literal["smallest_input"] | FinitePositive = "smallest_input"
    max_points: PositiveInt = 200_000


type MergeGrid = Annotated[
    UnionGrid | UniformAxis, Field(discriminator="kind")
]  # Where to merge: the union grid, or an explicit uniform axis


class FlaggedRegion(BaseModel):
    """A run of points whose scatter is larger than the uncertainties explain.

    Attributes:
        x_lo (float): Axis value of the first point.
        x_hi (float): Axis value of the last point.
        scan (int | None): Index of the scan whose removal lowers the Birge ratio most; None
            when removing any scan leaves fewer than two scans at every point.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    x_lo: float
    x_hi: float
    scan: int | None = Field(default=None, ge=0)


class MergeReport(BaseModel):
    """How the scans were combined; the per-point counts and ratios are in the signal.

    Attributes:
        identical_grids (bool): The merge ran point for point (same axes, default grid).
        n_contrib_min (int): Fewest scans behind any output point.
        n_contrib_max (int): Most scans behind any output point.
        birge_global (float | None): ``sqrt(sum chi2 / sum (n - 1))`` over points with two
            or more scans; None without sigma or without such a point.
        flagged_regions (tuple[FlaggedRegion, ...]): Runs of 5+ points above ``birge_warn``.
        warnings (tuple[MergeWarning, ...]): ``N_CONTRIB_VARIES``; ``BIRGE_HIGH`` for a flagged
            region or a global ratio above ``birge_global_warn``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    identical_grids: bool
    n_contrib_min: int = Field(ge=0)
    n_contrib_max: int = Field(ge=0)
    birge_global: float | None = Field(default=None, ge=0.0)
    flagged_regions: tuple[FlaggedRegion, ...] = ()
    warnings: tuple[MergeWarning, ...] = ()


@register_step
class Merge(Step):
    """Merge several scans onto one grid, with the number of scans and Birge ratio per point.

    Attributes:
        step (Literal['merge']): Discriminator of the PrepStep union.
        sources (tuple[ContentHash, ...]): Content ids of at least two different scans.
        weighting (Literal['inverse_variance', 'equal']): How scans are weighted.
        grid (UnionGrid | UniformAxis): The union grid or an explicit axis.
        min_contrib (PositiveInt): Points with fewer scans are masked.
        birge_warn (PositiveFloat): Finite Birge ratio above which a region is flagged.
        birge_global_warn (PositiveFloat): Finite global ratio above which ``BIRGE_HIGH`` is
            warned even without a flagged region. The merged sigma is not scaled by the ratio.
    """

    unit: ClassVar[Unit] = "prepare"
    kind = "merge"
    summary = (
        "Merge several stored scans onto the union range with an inverse-variance or equal "
        "mean, the number of scans per point and the Birge ratio per point."
    )
    output_model: ClassVar[type[BaseModel]] = ReportedPreview[MergeReport]

    step: Literal["merge"] = "merge"
    sources: tuple[ContentHash, ...] = Field(min_length=2)
    weighting: Literal["inverse_variance", "equal"] = "inverse_variance"
    grid: UnionGrid | UniformAxis = Field(default=UnionGrid(), discriminator="kind")
    min_contrib: PositiveInt = 1
    birge_warn: PositiveFloat = Field(default=2.0, allow_inf_nan=False)
    birge_global_warn: PositiveFloat = Field(default=1.5, allow_inf_nan=False)

    @override
    def run(
        self, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> ReportedPreview[MergeReport]:
        # the preview of merge_signals on the stored sources
        signals = tuple(read_signal(self, source, fetch) for source in self.sources)
        prepared, report = merge_signals(self, signals)
        return ReportedPreview(content_id=content_hash(prepared), signal=prepared, report=report)


def _combine(
    values: Vector, sigma: Vector | None, valid: Flags, weighting: str
) -> tuple[Vector, Vector | None, npt.NDArray[np.int64], Vector | None]:
    # mean, uncertainty, scan count and chi2 of the valid entries of each column
    n = valid.sum(axis=0)
    safe = np.maximum(n, 1)
    clean = np.where(valid, values, 0.0)
    mean = clean.sum(axis=0) / safe
    if sigma is None:
        return mean, None, n, None
    s2 = np.where(valid, sigma, 1.0) ** 2
    total = (valid / s2).sum(axis=0)
    total = np.where(total > 0.0, total, 1.0)
    centre = ((valid / s2) * clean).sum(axis=0) / total  # chi2 is about this mean, always
    if weighting == "inverse_variance":
        mean, merged = centre, 1.0 / np.sqrt(total)
    else:
        merged = np.sqrt(np.where(valid, s2, 0.0).sum(axis=0)) / safe
    chi2 = (valid * np.where(valid, clean - centre, 0.0) ** 2 / s2).sum(axis=0)
    return mean, merged, n, chi2


def _ratio(chi2: Vector, n: npt.NDArray[np.int64]) -> Vector:
    # Birge ratio, null where fewer than two scans contributed
    return np.where(n >= _PAIR, np.sqrt(chi2 / np.maximum(n - 1, 1)), np.nan)


def _stack(
    signals: tuple[SignalDocument, ...], grid: Vector, *, same: bool
) -> tuple[Vector, Vector | None, Flags]:
    # every scan on the grid: values, sigma (None unless every scan has it) and validity;
    # with the same axes the scans are taken as they are, not interpolated
    shape = (len(signals), grid.size)
    values, sigma, valid = np.zeros(shape), np.zeros(shape), np.zeros(shape, dtype=bool)
    for k, signal in enumerate(signals):
        free = ~mask_array(signal.axis.size, masked_of(signal))
        inside = (grid >= signal.axis[0]) & (grid <= signal.axis[-1])
        if same:
            y, s, usable = signal.values, signal.sigma, free
        else:
            y, s, usable = interpolate(
                signal.axis, signal.values, signal.sigma, ~free, grid[inside]
            )
        values[k, inside], valid[k, inside] = np.where(usable, y, 0.0), usable
        if s is not None:
            sigma[k, inside] = np.where(usable, s, 0.0)
    return values, sigma if all(s.sigma is not None for s in signals) else None, valid


def _flag(
    stack: tuple[Vector, Vector, Flags], birge: Vector, step: Merge, grid: Vector
) -> tuple[FlaggedRegion, ...]:
    # runs of Birge above the threshold, each naming the scan whose removal helps most
    values, sigma, valid = stack
    regions = []
    for start, stop in true_runs(birge > step.birge_warn):
        if stop - start < MIN_REGION:
            continue
        window = slice(start, stop)
        scores = np.full(valid.shape[0], np.inf)
        for k in np.flatnonzero(valid[:, window].any(axis=1)):
            kept = valid[:, window].copy()
            kept[k] = False
            _, _, n, chi2 = _combine(values[:, window], sigma[:, window], kept, step.weighting)
            if chi2 is not None and (n >= _PAIR).any():
                scores[k] = float(np.nanmean(_ratio(chi2, n) ** 2))
        best = int(np.argmin(scores))
        regions.append(
            FlaggedRegion(
                x_lo=float(grid[start]),
                x_hi=float(grid[stop - 1]),
                scan=best if np.isfinite(scores[best]) else None,
            )
        )
    return tuple(regions)


def merge_signals(
    step: Merge, signals: tuple[SignalDocument, ...]
) -> tuple[PreparedSignal, MergeReport]:
    """Merge scans onto the grid; see the module docstring for the arithmetic.

    Args:
        step (Merge): The step.
        signals (tuple[SignalDocument, ...]): The scans, in the order of ``step.sources``.

    Returns:
        tuple[PreparedSignal, MergeReport]: The merged signal and how it was made.

    Raises:
        PrepInputError: A source does not match its input, units disagree, or inverse-variance
            weighting meets a scan without sigma.
        AxisError: A scan's axis is descending or not monotonic.
        GridError: The grid cannot be built.
    """  # noqa: DOC502  # PrepInputError is also raised by merged_signal, GridError by the grid
    for index, signal in enumerate(signals):
        if check_axis(signal.axis, f"source {index}")[0] < 0.0:
            problem = f"source {index} is descending; merge needs ascending axes"
            raise AxisError(problem, "reverse the scan before merging")
    if step.weighting == "inverse_variance" and any(s.sigma is None for s in signals):
        problem = "inverse_variance weighting needs sigma in every source"
        raise PrepInputError(problem, "use weighting equal, or merge scans that have sigma")
    axes = [signal.axis for signal in signals]
    spec = step.grid
    same = all(identical_axes(axes[0], axis) for axis in axes[1:])
    point_for_point = same and isinstance(spec, UnionGrid) and spec.step == "smallest_input"
    if point_for_point:
        grid = axes[0]
    elif isinstance(spec, UnionGrid):
        grid = union_grid(
            axes, None if spec.step == "smallest_input" else spec.step, spec.max_points
        )
    else:
        grid = spec.points()
    values, sigma, valid = _stack(signals, grid, same=point_for_point)
    mean, merged, n, chi2 = _combine(values, sigma, valid, step.weighting)
    birge = None if chi2 is None else _ratio(chi2, n)
    masked = n < step.min_contrib
    empty = n == 0
    regions = (
        () if birge is None or sigma is None else _flag((values, sigma, valid), birge, step, grid)
    )
    pairs = n >= _PAIR
    overall = (
        float(np.sqrt(chi2[pairs].sum() / (n[pairs] - 1).sum()))
        if chi2 is not None and pairs.any()
        else None
    )
    warnings: list[MergeWarning] = ["N_CONTRIB_VARIES"] if n.min() != n.max() else []
    if regions or (overall is not None and overall > step.birge_global_warn):
        warnings.append("BIRGE_HIGH")
    prepared = merged_signal(
        step,
        step.sources,
        signals,
        grid,
        np.where(empty, np.nan, mean),
        sigma=None if merged is None else np.where(empty, np.nan, merged),
        masked=tuple(int(i) for i in np.flatnonzero(masked)),
        n_contrib=tuple(int(c) for c in n),
        birge=birge,
        correlates=not point_for_point,
    )
    report = MergeReport(
        identical_grids=point_for_point,
        n_contrib_min=int(n.min()),
        n_contrib_max=int(n.max()),
        birge_global=overall,
        flagged_regions=regions,
        warnings=tuple(warnings),
    )
    return prepared, report
