"""Regrid: linear interpolation onto a uniform axis, or exact block binning.

``linear`` never extrapolates. ``bin_mean`` and ``bin_sum`` take blocks of ``factor``
consecutive points: ``x`` is the mean of the block's own ``x``, masked points leave their
block, an empty block is masked with null value and sigma, and the sigma is ``sqrt(sum s^2) / n``
(mean) or ``sqrt(sum s^2)`` (sum). ``empirical_se_ratio`` is the pooled
``sqrt(mean((SE_emp / s_prop)^2))`` over blocks of two or more points, about 1 for white noise
(a median would be biased low). The 2-D block mean is `block_mean_2d`, a function on arrays with a
recorded edge-block policy; the step takes 2-D input when the 2-D signal exists.
"""

from typing import ClassVar, Final, Literal, Self, override

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator, model_validator

from spectrafit.prep.base import (
    PrepInputError,
    ReportedPreview,
    SignalDocument,
    prepared_signal,
    read_signal,
)
from spectrafit.prep.interpolation import UniformAxis, Vector, interpolate
from spectrafit.project.hashing import ContentHash, content_hash
from spectrafit.project.tiers import PreparedSignal, masked_of
from spectrafit.signal import mask_array
from spectrafit.steps import Door, FetchDocument, Step, Unit, register_step

METHOD_ID: Final = "block-mean-binning-with-sigma"

_MIN_BLOCKS: Final = 2  # output points a stored signal needs at least
_MAP_DIMS: Final = 2

type Grid = npt.NDArray[np.float64]
type Cells = npt.NDArray[np.bool_]
type Counts = npt.NDArray[np.int64]
type Edge = Literal["drop", "partial"]


class BinFactor(BaseModel):
    """Bin by consecutive blocks of ``factor`` points.

    Attributes:
        kind (Literal['factor']): Discriminator against a target axis.
        factor (tuple[PositiveInt, ...]): Points per block; one entry (a 2nd waits for 2-D).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["factor"] = "factor"
    factor: tuple[PositiveInt, ...] = Field(min_length=1, max_length=2)


class RegridReport(BaseModel):
    """What a `Regrid` did to the points.

    Attributes:
        n_in (int): Points of the input.
        n_out (int): Points of the output.
        n_short_blocks (int): Blocks with fewer points than the factor (edge or masked).
        n_masked_out (int): Output points masked (empty blocks, targets on masked points).
        empirical_se_ratio (float | None): Pooled sample-to-propagated sigma ratio; None
            without sigma or without a block of two points.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_in: int = Field(ge=2)
    n_out: int = Field(ge=2)
    n_short_blocks: int = Field(default=0, ge=0)
    n_masked_out: int = Field(default=0, ge=0)
    empirical_se_ratio: float | None = Field(default=None, ge=0.0)


@register_step
class Regrid(Step):
    """Interpolate onto a uniform axis, or bin by blocks, with the uncertainty propagated.

    Attributes:
        step (Literal['regrid']): Discriminator of the PrepStep union.
        source (ContentHash): Content id of the stored input signal.
        method (Literal['linear', 'bin_mean', 'bin_sum']): How to regrid.
        target (UniformAxis | BinFactor): An axis for ``linear``, a factor for the others.
        edge (Literal['drop', 'partial']): The last block of a binning, when shorter than
            the factor: dropped, or kept with its own number of points.
    """

    unit: ClassVar[Unit] = "prepare"
    kind = "regrid"
    summary = (
        "Regrid a stored signal: linear interpolation onto a uniform axis, or block binning "
        "(mean or sum) with the uncertainty propagated and masked points left out."
    )
    output_model: ClassVar[type[BaseModel]] = ReportedPreview[RegridReport]

    step: Literal["regrid"] = "regrid"
    source: ContentHash
    method: Literal["linear", "bin_mean", "bin_sum"]
    target: UniformAxis | BinFactor = Field(discriminator="kind")
    edge: Literal["drop", "partial"] = "drop"

    @model_validator(mode="after")
    def _target_fits_method(self) -> Self:
        # require an axis for ``linear``, one factor for binning.
        if (self.method == "linear") != isinstance(self.target, UniformAxis):
            message = "linear needs a uniform target axis; bin_mean and bin_sum need a bin factor"
            raise ValueError(message)
        if isinstance(self.target, BinFactor) and len(self.target.factor) > 1:
            message = "only one bin factor is supported; 2-D maps arrive with the 2-D signal"
            raise ValueError(message)
        return self

    @override
    def run(
        self, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> ReportedPreview[RegridReport]:
        # the preview of regrid_signal on the stored source
        prepared, report = regrid_signal(self, read_signal(self, self.source, fetch))
        return ReportedPreview(content_id=content_hash(prepared), signal=prepared, report=report)


def _blocks(array: Vector, blocks: int, factor: int) -> Vector:
    # the head of the array as ``blocks`` rows of ``factor``, the tail padded with 0
    head = array[: blocks * factor]
    return np.pad(head, (0, blocks * factor - head.size)).reshape(blocks, factor)


def _bin(step: Regrid, signal: SignalDocument, factor: int) -> tuple[PreparedSignal, RegridReport]:
    # blocks of ``factor`` points; the rules are in the module docstring
    axis, sigma = signal.axis, signal.sigma
    masked = mask_array(axis.size, masked_of(signal))
    blocks = axis.size // factor if step.edge == "drop" else -(-axis.size // factor)
    if blocks < _MIN_BLOCKS:
        problem = f"{axis.size} points in blocks of {factor} leave {blocks} output points"
        raise PrepInputError(problem, f"use a smaller factor; a signal needs {_MIN_BLOCKS} points")
    real = np.arange(factor) < np.clip(axis.size - np.arange(blocks) * factor, 0, factor)[:, None]
    keep = real & (_blocks((~masked).astype(np.float64), blocks, factor) > 0.0)
    n, mean = keep.sum(axis=1), step.method == "bin_mean"
    safe = np.maximum(n, 1)
    grid = _blocks(axis, blocks, factor)
    y = np.where(keep, _blocks(np.where(masked, 0.0, signal.values), blocks, factor), 0.0)
    total = y.sum(axis=1)
    out = total / safe if mean else total
    empty = n == 0
    out_x = np.where(
        empty, (grid * real).sum(axis=1) / real.sum(axis=1), (grid * keep).sum(axis=1) / safe
    )
    out_sigma, ratio = None, None
    if sigma is not None:
        s2 = np.where(keep, _blocks(np.where(masked, 0.0, sigma), blocks, factor) ** 2, 0.0)
        out_sigma = np.sqrt(s2.sum(axis=1)) / (safe if mean else 1)
        pair = n >= 2  # noqa: PLR2004  # a sample variance needs two points
        if pair.any():
            spread = (np.where(keep, y - (total / safe)[:, None], 0.0) ** 2).sum(axis=1)
            sample = spread[pair] / (n[pair] - 1) * (1.0 / safe[pair] if mean else safe[pair])
            ratio = float(np.sqrt(np.mean(sample / out_sigma[pair] ** 2)))
        out_sigma = np.where(empty, np.nan, out_sigma)
    prepared = prepared_signal(
        step,
        step.source,
        signal,
        out_x,
        np.where(empty, np.nan, out),
        sigma=out_sigma,
        masked=tuple(int(i) for i in np.flatnonzero(empty)),
        moved=True,
    )
    report = RegridReport(
        n_in=axis.size,
        n_out=blocks,
        n_short_blocks=int((n < factor).sum()),
        n_masked_out=int(empty.sum()),
        empirical_se_ratio=ratio,
    )
    return prepared, report


def _resample(
    step: Regrid, signal: SignalDocument, axis: UniformAxis
) -> tuple[PreparedSignal, RegridReport]:
    # linear interpolation onto the target axis, inside the signal's own range
    targets = axis.points()
    masked = mask_array(signal.axis.size, masked_of(signal))
    values, sigma, usable = interpolate(signal.axis, signal.values, signal.sigma, masked, targets)
    prepared = prepared_signal(
        step,
        step.source,
        signal,
        targets,
        np.where(usable, values, np.nan),
        sigma=None if sigma is None else np.where(usable, sigma, np.nan),
        masked=tuple(int(i) for i in np.flatnonzero(~usable)),
        moved=True,
        correlates=True,
    )
    report = RegridReport(
        n_in=signal.axis.size,
        n_out=targets.size,
        n_masked_out=int((~usable).sum()),
    )
    return prepared, report


def regrid_signal(step: Regrid, signal: SignalDocument) -> tuple[PreparedSignal, RegridReport]:
    """Interpolate or bin a signal; the points move, so the old mask and counts do not carry.

    Args:
        step (Regrid): The step.
        signal (SignalDocument): The input signal; its content id must be ``step.source``.

    Returns:
        tuple[PreparedSignal, RegridReport]: The regridded signal and the counts.

    Raises:
        PrepInputError: The signal is not ``step.source``, or it has fewer points than a block.
        CoordinateError: A target of ``linear`` lies outside the signal's axis.
    """  # noqa: DOC502  # raised by prepared_signal and bracket
    if isinstance(step.target, UniformAxis):
        return _resample(step, signal, step.target)
    return _bin(step, signal, step.target.factor[0])


class BlockMean2D(BaseModel):
    """A 2-D block mean with its edge-block policy recorded.

    Attributes:
        values (Grid): Block means, NaN where no cell is left.
        sigma (Grid | None): ``sqrt(sum s^2) / n`` per block; None without sigma, NaN where empty.
        n_cells (Counts): Unmasked cells behind each block.
        edge (Edge): The edge-block policy: ``drop`` removes the blocks that would run past the
            map, ``partial`` keeps them with their own cell count.
        factor (tuple[PositiveInt, PositiveInt]): Cells per block along rows and columns.
        shape_in (tuple[int, int]): Shape of the map.
        shape_out (tuple[int, int]): Shape of the result.
        n_dropped_rows (int): Rows left out by ``drop``.
        n_dropped_cols (int): Columns left out by ``drop``.
        n_short_blocks (int): Blocks with fewer cells than the factor (edge or masked).
        n_masked_out (int): Blocks without any unmasked cell.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    values: Grid
    sigma: Grid | None
    n_cells: Counts
    edge: Edge
    factor: tuple[PositiveInt, PositiveInt]
    shape_in: tuple[int, int]
    shape_out: tuple[int, int]
    n_dropped_rows: int = Field(ge=0)
    n_dropped_cols: int = Field(ge=0)
    n_short_blocks: int = Field(ge=0)
    n_masked_out: int = Field(ge=0)

    @field_validator("values", "sigma", "n_cells")
    @classmethod
    def _read_only[A: (Grid, Counts)](cls, value: A | None) -> A | None:
        """Hold a read-only copy, so the frozen model's maps cannot be changed in place.

        Args:
            value (A | None): A map (`Grid` or `Counts`), or None for a missing sigma.

        Returns:
            A | None: A copy whose ``writeable`` flag is off; None stays None.
        """
        if value is None:
            return None
        held = value.copy()
        held.flags.writeable = False
        return held


def _plane(array: npt.ArrayLike, name: str, shape: tuple[int, ...] | None = None) -> Grid:
    """Copy an array to a float64 2-D grid, checked against an expected shape.

    Args:
        array (npt.ArrayLike): The input.
        name (str): Its argument name, for the message.
        shape (tuple[int, ...] | None): The required shape, or None for any 2-D shape.

    Returns:
        Grid: A float64 copy.

    Raises:
        PrepInputError: The array is not 2-D or its shape differs from ``shape``.
    """
    out = np.array(array, dtype=np.float64)
    if out.ndim != _MAP_DIMS:
        problem = f"{name} has {out.ndim} dimensions"
        raise PrepInputError(problem, "give a 2-D array")
    if shape is not None and out.shape != shape:
        problem = f"{name} has shape {out.shape}, the values have shape {shape}"
        raise PrepInputError(problem, f"give {name} the shape {shape}")
    return out


def _tiles(
    array: npt.NDArray[np.float64], blocks: tuple[int, int], factor: tuple[int, int]
) -> Grid:
    """Crop or zero-pad an array to whole blocks and split it into tiles.

    Zero padding adds nothing to a block sum, so the partial edge blocks sum only their own
    cells.

    Args:
        array (npt.NDArray[np.float64]): The 2-D grid.
        blocks (tuple[int, int]): Blocks along rows and columns.
        factor (tuple[int, int]): Cells per block along rows and columns.

    Returns:
        Grid: Shape (block row, row, block column, column); sum over axes 1 and 3 per block.
    """
    out = np.zeros((blocks[0] * factor[0], blocks[1] * factor[1]))
    r, c = min(out.shape[0], array.shape[0]), min(out.shape[1], array.shape[1])
    out[:r, :c] = array[:r, :c]
    return out.reshape(blocks[0], factor[0], blocks[1], factor[1])


def _block_counts(shape: tuple[int, int], factor: tuple[int, int], edge: Edge) -> tuple[int, int]:
    """Count the blocks along rows and columns.

    Args:
        shape (tuple[int, int]): Shape of the map.
        factor (tuple[int, int]): Cells per block along rows and columns.
        edge (Edge): ``drop`` counts whole blocks only; ``partial`` adds the short last block.

    Returns:
        tuple[int, int]: Blocks along rows and columns.

    Raises:
        PrepInputError: No block fits along an axis.
    """
    rows, cols = (
        (n // f if edge == "drop" else -(-n // f)) for n, f in zip(shape, factor, strict=True)
    )
    if min(rows, cols) < 1:
        problem = f"no complete block of {factor} fits in a map of shape {shape}"
        raise PrepInputError(problem, "use a smaller factor or edge='partial'")
    return rows, cols


def block_mean_2d(
    values: npt.ArrayLike,
    sigma: npt.ArrayLike | None = None,
    *,
    factor: tuple[int, int],
    edge: Edge = "drop",
    masked: npt.ArrayLike | None = None,
) -> BlockMean2D:
    """Bin a 2-D array by ``factor[0] x factor[1]`` blocks with the uncertainty propagated.

    The rules of the 1-D ``bin_mean``: masked cells leave their block, an empty block is NaN
    with NaN sigma, and sigma is ``sqrt(sum s^2) / n`` (exact for independent cells; white
    noise gives ``sigma / sqrt(factor[0] * factor[1])``). A 1000 x 1000 map by 4 x 4 gives
    250 x 250 with ``sigma / 4``.

    Args:
        values (npt.ArrayLike): The map, 2-D; non-finite values are allowed only where masked.
        sigma (npt.ArrayLike | None): Uncertainty per cell, same shape; or None.
        factor (tuple[int, int]): Cells per block along rows and columns, each at least 1.
        edge (Edge): ``drop`` leaves out the rows and columns that do not fill a block;
            ``partial`` keeps those blocks with their own cell count.
        masked (npt.ArrayLike | None): True where a cell is masked; None for none.

    Returns:
        BlockMean2D: The block means, sigma, counts and the recorded edge policy.

    Raises:
        PrepInputError: An array is not 2-D or the shapes differ, a factor is below 1, no
            complete block fits under ``drop``, or an unmasked cell is not finite.
    """
    grid = _plane(values, "values")
    shape = (grid.shape[0], grid.shape[1])
    spread = None if sigma is None else _plane(sigma, "sigma", shape)
    flags = np.zeros(shape, dtype=bool) if masked is None else _plane(masked, "masked", shape) != 0
    if min(factor) < 1:
        problem = f"factor {factor} is below 1"
        raise PrepInputError(problem, "give each factor at least 1")
    blocks = _block_counts(shape, factor, edge)
    bad = ~np.isfinite(grid) if spread is None else ~np.isfinite(grid) | ~(spread >= 0.0)
    if (bad & ~flags).any():
        problem = "an unmasked cell is not finite, or its sigma is negative"
        raise PrepInputError(problem, "mask the cell before binning")
    n_cells = _tiles((~flags).astype(np.float64), blocks, factor).sum(axis=(1, 3)).astype(np.int64)
    safe, empty = np.maximum(n_cells, 1).astype(np.float64), n_cells == 0
    mean = _tiles(np.where(flags, 0.0, grid), blocks, factor).sum(axis=(1, 3)) / safe
    out_sigma = None
    if spread is not None:
        variance = _tiles(np.where(flags, 0.0, spread) ** 2, blocks, factor).sum(axis=(1, 3))
        out_sigma = np.where(empty, np.nan, np.sqrt(variance) / safe)
    dropped = (shape[0] - blocks[0] * factor[0], shape[1] - blocks[1] * factor[1])
    return BlockMean2D(
        values=np.where(empty, np.nan, mean),
        sigma=out_sigma,
        n_cells=n_cells,
        edge=edge,
        factor=(factor[0], factor[1]),
        shape_in=shape,
        shape_out=blocks,
        n_dropped_rows=max(dropped[0], 0),
        n_dropped_cols=max(dropped[1], 0),
        n_short_blocks=int((n_cells < factor[0] * factor[1]).sum()),
        n_masked_out=int(empty.sum()),
    )
