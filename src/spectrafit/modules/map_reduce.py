r"""Reduce a map: sum or mean along one direction, and binning by blocks.

The values are those of `numpy.sum` and `numpy.mean` on the plane, bit for bit where no point is
masked. The uncertainty of independent values is :math:`\sqrt{\sum \sigma^2}`, divided by the
number of values for a mean.

A masked value is left out of a mean. A sum has no meaning with a part missing, so it is masked
where one of its values is; the rule is that of `spectrafit.modules.rixs_map.cut_map`.

Points that share noise (``sigma_correlated``) are not combined along the axis, since the sigma of
the result would be wrong. The relative uncertainty of a factor that a row shares
(``scale_sigma``) enters the sigma of a value that comes from one row only. Where rows are
combined, the report or the binned map carries the largest one beside the values.
"""

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from spectrafit.modules.image_common import FROZEN, Vector, image_rows
from spectrafit.modules.map_definition import derived_by
from spectrafit.prep.base import PrepInputError
from spectrafit.project.hashing import ContentHash, content_hash, stored_id
from spectrafit.project.maps import Flags, MapCoordinate, Plane, SignalMap, masked_rows
from spectrafit.project.metadata import REDUCTION_DEFINITION
from spectrafit.project.tiers import PreparedSignal

type Combine = Literal["sum", "mean"]
"""How several values become one."""


class MapReduction(BaseModel):
    """Combine a map along one direction into a spectrum.

    Attributes:
        over (Literal['axis', 'pixels']): ``"axis"`` gives one value per pixel, ``"pixels"`` one
            spectrum over the axis.
        combine (Combine): Sum or mean. A sum adds the values as they are, without cell widths.
    """

    model_config = FROZEN

    over: Literal["axis", "pixels"]
    combine: Combine = "sum"


class BlockBin(BaseModel):
    """Combine blocks of neighbouring points of an image.

    Attributes:
        pixels (int): Rows per block.
        points (int): Axis points per block.
        combine (Combine): Sum or mean of each block.
    """

    model_config = FROZEN

    pixels: int = Field(default=1, ge=1)
    points: int = Field(default=1, ge=1)
    combine: Combine = "mean"


class ReduceReport(BaseModel):
    """What a reduction combined.

    Attributes:
        n_per_sample (tuple[int, ...]): Unmasked values behind each point of the spectrum.
        scale_sigma (float | None): For a reduction over the pixels the largest relative
            uncertainty of a row factor, which is not in the sigma; None if there is none.
    """

    model_config = FROZEN

    n_per_sample: tuple[int, ...]
    scale_sigma: float | None = None


class BinReport(BaseModel):
    """What a binning left out.

    Attributes:
        dropped_pixels (int): Rows at the end that fill no block.
        dropped_points (int): Axis points at the end that fill no block.
        n_masked (int): Blocks without a usable value.
    """

    model_config = FROZEN

    dropped_pixels: int = Field(ge=0)
    dropped_points: int = Field(ge=0)
    n_masked: int = Field(ge=0)


class ReducedSignal(BaseModel):
    """The spectrum of a reduction, not stored.

    Attributes:
        content_id (ContentHash): The id the signal gets when it is stored.
        signal (PreparedSignal): The spectrum; its parent is the map.
        report (ReduceReport): What was combined.
    """

    model_config = FROZEN

    content_id: ContentHash
    signal: PreparedSignal
    report: ReduceReport


class BinnedMap(BaseModel):
    """A binned image, not stored.

    Attributes:
        content_id (ContentHash): The id the map gets when it is stored.
        map (SignalMap): The image; its parent is the map that was binned.
        report (BinReport): What was left out.
    """

    model_config = FROZEN

    content_id: ContentHash
    map: SignalMap
    report: BinReport


def _combined(
    plane: SignalMap, shape: tuple[int, ...], over: tuple[int, ...], combine: Combine
) -> tuple[Plane, Plane | None, Flags]:
    # values, sigma and mask of the plane in another shape, combined over some dimensions
    rows, points = shape[0] * shape[1], shape[2] * shape[3]
    free = ~plane.masked_plane()[:rows, :points].reshape(shape)
    values, sigma = plane.plane()[:rows, :points].reshape(shape), plane.sigma_plane()
    count = free.sum(axis=over)
    whole = int(np.prod([shape[k] for k in over]))
    masked = count == 0 if combine == "mean" else count < whole
    divisor = np.where(masked, np.nan, count if combine == "mean" else 1.0)
    out = np.where(free, values, 0.0).sum(axis=over) / divisor
    if sigma is None:
        return out, None, masked
    variance = np.where(free, sigma[:rows, :points].reshape(shape) ** 2, 0.0).sum(axis=over)
    return out, np.sqrt(variance) / divisor, masked


def _refuse_shared_noise(plane: SignalMap) -> None:
    # points that share noise cannot be combined along the axis
    if plane.sigma_correlated:
        problem = "neighbouring points share noise, so the sigma of their sum is not known"
        raise PrepInputError(problem, "combine the points of the map before its axis is changed")


def reduce_map(plane: SignalMap, step: MapReduction) -> ReducedSignal:
    """Sum or average a map along its axis or over its pixels.

    Args:
        plane (SignalMap): The map; over the axis it needs one coordinate per pixel.
        step (MapReduction): Direction, sum or mean.

    Returns:
        ReducedSignal: The spectrum over the pixel coordinate or over the axis.

    Raises:
        PrepInputError: If points that share noise would be combined, or a map with two
            coordinates per pixel is reduced over its axis.
    """  # noqa: DOC502  # raised by image_rows and _refuse_shared_noise
    n_pixels, n_points = len(plane.values), plane.axis.size
    whole, scale = (1, n_pixels, 1, n_points), plane.scale_sigma
    if step.over == "axis":
        _refuse_shared_noise(plane)
        rows = image_rows(plane)
        axis, unit = rows.values, rows.unit
        shape, over = (n_pixels, 1, 1, n_points), (1, 2, 3)
    else:
        axis, unit, shape, over = plane.axis, plane.axis_unit, (1, n_pixels, n_points, 1), (0, 1, 3)
    values, sigma, masked = _combined(plane, shape, over, step.combine)
    if step.over == "axis" and sigma is not None and scale is not None:
        sigma = np.hypot(sigma, values * scale)
    free = ~plane.masked_plane().reshape(whole)
    used = free.sum(axis=(0, 2, 3) if step.over == "axis" else (0, 1, 2))
    metadata = plane.metadata.without_declared_noise()
    by = derived_by("map_reduce", step, metadata, REDUCTION_DEFINITION)
    signal = PreparedSignal(
        parents=(stored_id(plane),),
        axis=axis,
        values=values,
        axis_unit=unit,
        value_unit=plane.value_unit,
        operation=by.operation,
        sigma=sigma,
        masked=tuple(np.flatnonzero(masked).tolist()),
        sigma_correlated=plane.sigma_correlated,
        conditions=plane.conditions,
        metadata=by.metadata,
    )
    largest = None if step.over == "axis" or scale is None else float(scale.max())
    report = ReduceReport(n_per_sample=tuple(used.tolist()), scale_sigma=largest)
    return ReducedSignal(content_id=content_hash(signal), signal=signal, report=report)


def _block_centres(points: Vector, size: int, count: int) -> Vector:
    # the mean position of each whole block
    return points[: size * count].reshape(count, size).mean(axis=1)


def bin_map(plane: SignalMap, step: BlockBin) -> BinnedMap:
    """Combine blocks of rows and axis points of an image.

    A block lies at the mean of its positions. Rows and points at the end that do not fill a
    block are left out and counted.

    Args:
        plane (SignalMap): The image.
        step (BlockBin): Size of a block, sum or mean.

    Returns:
        BinnedMap: The smaller image.

    Raises:
        PrepInputError: If fewer than two blocks fit in a direction, the map is no image, or points
            that share noise would be combined.
    """
    rows = image_rows(plane)
    if step.points > 1:
        _refuse_shared_noise(plane)
    n_rows, n_points = rows.values.size // step.pixels, plane.axis.size // step.points
    if min(n_rows, n_points) <= 1:
        problem = f"blocks of {step.pixels} x {step.points} leave {n_rows} x {n_points} cells"
        raise PrepInputError(problem, "use smaller blocks; an image needs two in each direction")
    shape = (n_rows, step.pixels, n_points, step.points)
    values, sigma, masked = _combined(plane, shape, (1, 3), step.combine)
    scale = plane.scale_sigma
    if scale is not None:
        scale = scale[: n_rows * step.pixels].reshape(n_rows, step.pixels).max(axis=1)
    by = derived_by("map_bin", step, plane.metadata.without_declared_noise())
    derived = SignalMap(
        parents=(stored_id(plane),),
        operation=by.operation,
        coordinates=(
            MapCoordinate(
                name=rows.name,
                unit=rows.unit,
                values=_block_centres(rows.values, step.pixels, n_rows),
            ),
        ),
        axis_name=plane.axis_name,
        axis=_block_centres(plane.axis, step.points, n_points),
        axis_unit=plane.axis_unit,
        value_unit=plane.value_unit,
        values=tuple(values),
        sigma=() if sigma is None else tuple(sigma),
        masked=masked_rows(masked),
        scale_sigma=scale,
        sigma_correlated=plane.sigma_correlated,
        conditions=plane.conditions,
        metadata=by.metadata,
    )
    report = BinReport(
        dropped_pixels=rows.values.size - n_rows * step.pixels,
        dropped_points=plane.axis.size - n_points * step.points,
        n_masked=int(masked.sum()),
    )
    return BinnedMap(content_id=content_hash(derived), map=derived, report=report)
