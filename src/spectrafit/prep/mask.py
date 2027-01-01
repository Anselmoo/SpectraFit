"""Mask: leave points out of every fit without deleting them.

A mask only grows ``masked``; axis, values and sigma stay bit for bit, and the methods' order
does not matter (the step masks the union). ``median_deglitch`` is a Hampel filter with a
global noise floor: a point is flagged when it deviates from the median of the other usable
points in its x-width window by more than ``k`` times the larger of the window's scaled MAD
(``1.4826 * MAD``) and the signal's noise floor (scaled MAD of the first differences / sqrt 2).
Hampel 1974, doi:10.1080/01621459.1974.10482962. ``polygon`` is a lasso: it masks the points
(x, value) that fall inside any of some polygons; a point on an edge or a vertex counts as
inside (a point whose cross product with the edge is zero to rounding, `is_zero_cross`, counts as
on it, so a point recorded on a slanted edge is masked wherever the float arithmetic put it),
and `polygon_labels` numbers the polygons so a caller sees which one selected each point.
"""

import math
from itertools import pairwise
from typing import Annotated, ClassVar, Final, Literal, Self, assert_never, override

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveFloat, model_validator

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
from spectrafit.signal import mask_array, window_bounds, within
from spectrafit.signal.zero import is_zero_cross, is_zero_spread
from spectrafit.steps import Door, FetchDocument, Step, Unit, register_step

MAD_SCALE: Final = 1.482602218505602  # 1 / Phi^-1(3/4): the MAD of normal noise times this is sigma
_MIN_USABLE: Final = 3  # usable points a noise floor needs: two differences for a MAD
_ROWS_BYTES: Final = 16_000_000  # bytes of window values held at once in the deglitch
_MIN_CORNERS: Final = 3  # corners of the smallest polygon
_FLOOR_WORDS: Final = {
    "deglitch": ("unmasked", "the local median", ", or mask with value_range"),
    "despike": ("usable", "the reference", ""),
}

type Flags = npt.NDArray[np.bool_]
type Vertex = tuple[FiniteFloat, FiniteFloat]
"""One polygon corner as ``(x, value)``, both finite."""


class XRange(BaseModel):
    """A rectangle of the plane: an x range and an optional y window, ends included.

    Attributes:
        lo (float): Lower x end, finite.
        hi (float): Upper x end, finite and not below ``lo``.
        y_lo (float | None): Lower y end; no lower limit if None.
        y_hi (float | None): Upper y end; no upper limit if None.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    lo: float = Field(allow_inf_nan=False)
    hi: float = Field(allow_inf_nan=False)
    y_lo: float | None = Field(default=None, allow_inf_nan=False)
    y_hi: float | None = Field(default=None, allow_inf_nan=False)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        # require ``lo <= hi`` and ``y_lo <= y_hi`` where both are given.
        if self.hi < self.lo or (None not in (self.y_lo, self.y_hi) and self.y_hi < self.y_lo):  # ty: ignore[unsupported-operator]  # ty cannot narrow y_hi through the None-in-tuple test
            message = "a range needs lo <= hi and y_lo <= y_hi"
            raise ValueError(message)
        return self


class Ranges(BaseModel):
    """Mask the points inside (or outside) the union of some rectangles.

    Attributes:
        method (Literal['ranges']): Discriminator.
        ranges (tuple[XRange, ...]): At least one rectangle.
        where (Literal['inside', 'outside']): Mask points inside any rectangle, or in none.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: Literal["ranges"] = "ranges"
    ranges: tuple[XRange, ...] = Field(min_length=1)
    where: Literal["inside", "outside"] = "inside"


def _scale(vertices: tuple[Vertex, ...]) -> float:
    """Return the power of two, at most 1, that brings every corner coordinate below 1.

    Multiplying by a power of two is exact (barring underflow of a coordinate far smaller than
    the largest), so the edge tests keep their meaning while a cross product of corners stays
    at most 4 in magnitude, never an overflow to inf. Corners already below 1 are kept as they
    are, so a point far from a small polygon is never scaled up into an overflow.

    Args:
        vertices (tuple[Vertex, ...]): The corners.

    Returns:
        float: ``2**-k`` with ``2**(k-1) <= max |coordinate| < 2**k``, or 1.0 when that is
            larger than 1 or every coordinate is zero.
    """
    largest = max(abs(c) for vertex in vertices for c in vertex)
    if largest < 1.0:
        return 1.0
    return math.ldexp(1.0, -math.frexp(largest)[1])


def _scaled(vertices: tuple[Vertex, ...]) -> tuple[Vertex, ...]:
    """Return the corners multiplied by `_scale`.

    Args:
        vertices (tuple[Vertex, ...]): The corners.

    Returns:
        tuple[Vertex, ...]: The scaled corners, in order.
    """
    scale = _scale(vertices)
    return tuple((x * scale, y * scale) for x, y in vertices)


class PolygonShape(BaseModel):
    """A lasso: a closed polygon in the (x, value) plane, given by its corners.

    The last corner joins the first; the polygon may be concave. Self-crossing outlines are
    accepted and read by the even-odd rule: a region the outline wraps twice is outside.

    Attributes:
        vertices (tuple[Vertex, ...]): At least three corners, each ``(x, value)`` and
            finite, not all on one line as decided by the float cross product (corners within
            rounding of one line may pass or fail).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    vertices: tuple[Vertex, ...] = Field(min_length=_MIN_CORNERS)

    @model_validator(mode="after")
    def _encloses_an_area(self) -> Self:
        """Require that the corners do not all lie on one line.

        Returns:
            Self: The validated polygon.

        Raises:
            ValueError: Every corner lies on one line, or on one point.
        """
        (x0, y0), *rest = _scaled(self.vertices)
        far = next(((x, y) for x, y in rest if (x, y) != (x0, y0)), None)
        if far is None or all(
            (far[0] - x0) * (y - y0) == (far[1] - y0) * (x - x0) for x, y in rest
        ):
            message = "a polygon needs corners that enclose an area, not all on one line"
            raise ValueError(message)
        return self


class Polygon(BaseModel):
    """Mask the points inside (or outside) the union of some polygons.

    A point on an edge or a vertex counts as inside: exactly at vertices and on edges parallel
    to an axis; on a slanted edge within the rounding of the float cross product. A null value
    (NaN) lies in no polygon, so it is never flagged here, not even by ``where="outside"``.

    Attributes:
        method (Literal['polygon']): Discriminator.
        polygons (tuple[PolygonShape, ...]): At least one polygon.
        where (Literal['inside', 'outside']): Mask points inside any polygon, or in none.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: Literal["polygon"] = "polygon"
    polygons: tuple[PolygonShape, ...] = Field(min_length=1)
    where: Literal["inside", "outside"] = "inside"


class ValueRange(BaseModel):
    """Mask the points whose value lies outside ``[lo, hi]``.

    Attributes:
        method (Literal['value_range']): Discriminator.
        lo (float | None): Values below this are masked; no lower limit if None.
        hi (float | None): Values above this are masked; no upper limit if None.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: Literal["value_range"] = "value_range"
    lo: float | None = Field(default=None, allow_inf_nan=False)
    hi: float | None = Field(default=None, allow_inf_nan=False)

    @model_validator(mode="after")
    def _one_bound(self) -> Self:
        # require at least one bound and ``lo <= hi``.
        if self.lo is None and self.hi is None:
            message = "value_range needs lo, hi or both"
            raise ValueError(message)
        if self.lo is not None and self.hi is not None and self.hi < self.lo:
            message = "value_range needs lo <= hi"
            raise ValueError(message)
        return self


class NonFinite(BaseModel):
    """Mask the points whose value is not finite (a null of a prepared signal).

    Attributes:
        method (Literal['nonfinite']): Discriminator.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: Literal["nonfinite"] = "nonfinite"


class MedianDeglitch(BaseModel):
    """Mask the points that deviate from their neighbours' median by more than ``k`` MADs.

    Attributes:
        METHOD_ID (ClassVar[str]): The id of this method.
        method (Literal['median_deglitch']): Discriminator.
        window_x (PositiveFloat): Full width of the window in axis units, not in points.
        k_mad (float): Threshold in scaled MADs, above 0.
        min_neighbours (int): Fewest usable neighbours a point needs to be judged.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    METHOD_ID: ClassVar[str] = "hampel-median-mad-deglitch"
    method: Literal["median_deglitch"] = "median_deglitch"
    window_x: PositiveFloat = Field(allow_inf_nan=False)
    k_mad: float = Field(default=6.0, gt=0.0, allow_inf_nan=False)
    min_neighbours: int = Field(default=3, ge=2)


type MaskMethod = Annotated[
    Ranges | ValueRange | NonFinite | MedianDeglitch | Polygon, Field(discriminator="method")
]
"""One way to flag points; a `Mask` takes the union of several."""


class MaskReport(BaseModel):
    """How many points a `Mask` excludes, so a caller can state it.

    Attributes:
        n_total (int): Points of the signal.
        n_masked (int): Points masked in the output.
        n_already_masked (int): Points the input had masked.
        by_method (tuple[tuple[str, int], ...]): Each listed method's name and the points it
            flagged, in step order, whether or not they were masked already.
        noise_floor (float | None): The global noise floor of a deglitch; None without one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_total: int = Field(ge=2)
    n_masked: int = Field(ge=0)
    n_already_masked: int = Field(ge=0)
    by_method: tuple[tuple[str, int], ...]
    noise_floor: float | None = Field(default=None, ge=0.0)


@register_step
class Mask(Step):
    """Exclude points from every fit by masking them; values, axis and sigma stay.

    Attributes:
        step (Literal['mask']): Discriminator of the PrepStep union.
        source (ContentHash): Content id of the stored input signal.
        methods (tuple[MaskMethod, ...]): At least one; the step masks the union.
        reason (str): Why these points are excluded; kept in the plan, so in the lineage.
    """

    unit: ClassVar[Unit] = "prepare"
    kind = "mask"
    summary = (
        "Mask points of a stored signal by x or y range, polygon, value range, non-finite value "
        "or median deglitch; masked points keep their values and leave every fit."
    )
    output_model: ClassVar[type[BaseModel]] = ReportedPreview[MaskReport]

    step: Literal["mask"] = "mask"
    source: ContentHash
    methods: tuple[MaskMethod, ...] = Field(min_length=1)
    reason: str = Field(min_length=1, pattern=r"\S")

    @override
    def run(
        self, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> ReportedPreview[MaskReport]:
        # the preview of mask_points on the stored source
        prepared, report = mask_points(self, read_signal(self, self.source, fetch))
        return ReportedPreview(content_id=content_hash(prepared), signal=prepared, report=report)


def _flag_ranges(method: Ranges, axis: Vector, values: Vector) -> Flags:
    # flag the points inside (or outside) the union of rectangles.
    inside = np.zeros(axis.size, dtype=np.bool_)
    for box in method.ranges:
        hit = within(axis, box.lo, box.hi)
        if box.y_lo is not None:
            hit &= values >= box.y_lo
        if box.y_hi is not None:
            hit &= values <= box.y_hi
        inside |= hit
    return inside if method.where == "inside" else ~inside


def _inside_shape(shape: PolygonShape, axis: Vector, values: Vector) -> Flags:
    """Test which points lie in one polygon, edges and vertices included.

    Even-odd ray casting towards +x with the half-open rule on y, plus an on-edge test: the
    cross product of the edge and the point is zero to rounding (`is_zero_cross`) and the point
    lies in the edge's bounding box. Points and corners are first multiplied by the power of
    two of `_scale`, so large finite corners do not overflow the cross product. One pass per
    edge keeps the memory at a few arrays of the signal's length.

    Args:
        shape (PolygonShape): The polygon.
        axis (Vector): The x of each point.
        values (Vector): The y of each point; NaN lies in no polygon.

    Returns:
        Flags: True where the point is inside or on the boundary.
    """
    scale = _scale(shape.vertices)
    axis = axis * scale
    values = values * scale
    vertices = _scaled(shape.vertices)
    odd = np.zeros(axis.size, dtype=np.bool_)
    on_edge = np.zeros(axis.size, dtype=np.bool_)
    corners = (*vertices, vertices[0])
    for (x0, y0), (x1, y1) in pairwise(corners):
        side = (x1 - x0) * (values - y0) - (y1 - y0) * (axis - x0)
        on_edge |= (
            is_zero_cross(side, (x0, y0), (x1, y1), axis, values)
            & (axis >= min(x0, x1))
            & (axis <= max(x0, x1))
            & (values >= min(y0, y1))
            & (values <= max(y0, y1))
        )
        odd ^= ((values > y0) != (values > y1)) & ((side > 0.0) == (y1 > y0))
    return odd | on_edge


def polygon_labels(method: Polygon, axis: Vector, values: Vector) -> npt.NDArray[np.int64]:
    """Number the polygon each point falls in.

    A point on an edge or a vertex counts as inside, a point within rounding of an edge
    included (`is_zero_cross`). Where polygons overlap, the point takes the
    lower index, so the first polygon in step order wins. ``where`` does not change the labels;
    the mask of the method is ``labels > 0``, or for ``where="outside"`` the finite points with
    label 0 (a NaN point gets label 0 and is never flagged).

    Args:
        method (Polygon): The polygons.
        axis (Vector): The x of each point.
        values (Vector): The y of each point; a point whose x or y is not finite gets label 0.

    Returns:
        npt.NDArray[np.int64]: Per point, the 1-based index of the first polygon that contains
            it, 0 if none does.
    """
    labels = np.zeros(axis.size, dtype=np.int64)
    usable = np.isfinite(values) & np.isfinite(axis)
    found = np.zeros(np.count_nonzero(usable), dtype=np.int64)
    for number, shape in enumerate(method.polygons, start=1):
        found[_inside_shape(shape, axis[usable], values[usable]) & (found == 0)] = number
    labels[usable] = found
    return labels


def _flag_polygon(method: Polygon, axis: Vector, values: Vector) -> Flags:
    """Flag the points in (or, for ``outside``, beyond) the polygons; a null is never flagged.

    Args:
        method (Polygon): The polygons and the side.
        axis (Vector): The x of each point.
        values (Vector): The y of each point.

    Returns:
        Flags: True at the points to mask.
    """
    inside = polygon_labels(method, axis, values) > 0
    if method.where == "inside":
        return inside
    return ~inside & np.isfinite(values) & np.isfinite(axis)


def _flag_value_range(method: ValueRange, values: Vector) -> Flags:
    # flag the points whose value lies outside the bounds; a null is not flagged here.
    lo = -np.inf if method.lo is None else method.lo
    hi = np.inf if method.hi is None else method.hi
    return (values < lo) | (values > hi)


def noise_floor(values: Vector, usable: Flags) -> float:
    """Estimate the white-noise level of a signal from its first differences.

    Args:
        values (Vector): The values.
        usable (Flags): True at the points that count.

    Returns:
        float: ``1.4826 * MAD(diff) / sqrt(2)`` of the differences between consecutive usable
            points, taken across masked gaps; 0 if fewer than three points are usable. It is
            robust against spikes and slow structure.
    """
    kept = values[usable]
    if kept.size < _MIN_USABLE:
        return 0.0
    steps = np.diff(kept)
    return float(MAD_SCALE * np.median(np.abs(steps - np.median(steps))) / np.sqrt(2.0))


def required_floor(values: Vector, usable: Flags, task: Literal["deglitch", "despike"]) -> float:
    """Give the noise floor a deglitch or despike compares with, which must not be zero.

    Args:
        values (Vector): The values.
        usable (Flags): True at the points that count.
        task (Literal['deglitch', 'despike']): What needs the floor, for the message.

    Returns:
        float: `noise_floor`; positive.

    Raises:
        PrepInputError: Fewer than three usable points, or a noise floor of zero to rounding.
    """
    points, reference, also = _FLOOR_WORDS[task]
    if np.count_nonzero(usable) < _MIN_USABLE:
        problem = f"fewer than three {points} points, so the {task} has no noise floor"
        raise PrepInputError(problem, f"{task} a signal with at least three unmasked points")
    floor = noise_floor(values, usable)
    if is_zero_spread(floor, values[usable]):
        problem = f"the noise floor is zero, so every point off {reference} would be flagged"
        next_step = f"{task} only data with a nonzero point-to-point scatter{also}"
        raise PrepInputError(problem, next_step)
    return floor


def flag_deglitch(
    method: MedianDeglitch, axis: Vector, values: Vector, excluded: Flags
) -> tuple[Flags, float]:
    """Flag the points that deviate from their neighbours by more than k scaled MADs.

    The scale of a point is its window's MAD, never below the global `noise_floor`.

    Args:
        method (MedianDeglitch): The window, threshold and least number of neighbours.
        axis (Vector): The x of each point.
        values (Vector): The y of each point.
        excluded (Flags): True at the points that do not count (already masked).

    Returns:
        tuple[Flags, float]: True at the flagged points, and the global noise floor used.

    Raises:
        PrepInputError: Fewer than three usable points, or a noise floor of zero.
    """  # noqa: DOC502  # raised by required_floor
    usable = np.isfinite(values) & ~excluded
    lower, upper = window_bounds(axis, method.window_x)
    floor = required_floor(values, usable, "deglitch")
    reach = int((upper - lower).max())
    flags = np.zeros(values.size, dtype=np.bool_)
    chunk = max(1, _ROWS_BYTES // (8 * reach))
    for start in range(0, values.size, chunk):
        rows = np.arange(start, min(start + chunk, values.size))
        index = lower[rows, None] + np.arange(reach)
        inside = (index < upper[rows, None]) & (index != rows[:, None])
        index = np.minimum(index, values.size - 1)
        near = np.where(inside & usable[index], values[index], np.nan)
        judged = np.isfinite(near).sum(axis=1) >= method.min_neighbours
        judged &= usable[rows]
        if not judged.any():
            continue
        near = near[judged]
        centre = np.nanmedian(near, axis=1)
        scale = np.maximum(MAD_SCALE * np.nanmedian(np.abs(near - centre[:, None]), axis=1), floor)
        flags[rows[judged]] = np.abs(values[rows[judged]] - centre) > method.k_mad * scale
    return flags, floor


def mask_points(step: Mask, signal: SignalDocument) -> tuple[PreparedSignal, MaskReport]:
    """Mask the union of what every method flags, on top of the input's own mask.

    Args:
        step (Mask): The step.
        signal (SignalDocument): The input signal; its content id must be ``step.source``.

    Returns:
        tuple[PreparedSignal, MaskReport]: The signal with the larger mask, and the counts.

    Raises:
        PrepInputError: The signal is not ``step.source``, or a deglitch meets fewer than
            three unmasked points or data whose noise floor is zero (it would flag every
            point off the local median).
    """  # noqa: DOC502  # raised by prepared_signal and by the deglitch
    axis, values = signal.axis, signal.values
    before = mask_array(axis.size, masked_of(signal))
    union, counts, floor = before.copy(), [], None
    for method in step.methods:
        match method:
            case Ranges():
                flags = _flag_ranges(method, axis, values)
            case Polygon():
                flags = _flag_polygon(method, axis, values)
            case ValueRange():
                flags = _flag_value_range(method, values)
            case NonFinite():
                flags = ~np.isfinite(values)
            case MedianDeglitch():
                flags, floor = flag_deglitch(method, axis, values, before)
            case _:
                assert_never(method)
        union |= flags
        counts.append((method.method, int(flags.sum())))
    prepared = prepared_signal(
        step,
        step.source,
        signal,
        axis,
        values,
        sigma=signal.sigma,
        masked=tuple(int(i) for i in np.flatnonzero(union)),
    )
    report = MaskReport(
        n_total=axis.size,
        n_masked=int(union.sum()),
        n_already_masked=int(before.sum()),
        by_method=tuple(counts),
        noise_floor=floor,
    )
    return prepared, report
