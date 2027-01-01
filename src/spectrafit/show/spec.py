"""The resolved figure: `FigureSpec` and its eight layer kinds.

A `FigureSpec` is what a renderer draws and nothing more. Physical size, limits, tick values,
tick labels, colour limits, decimated data and colours are numbers in it; a renderer never
computes a limit, a tick or a colour. The same spec gives the same `figure_digest`, so a stored
figure can be checked against the one a renderer was given.

The layer union is closed at eight kinds: `Line`, `Points`, `Band`,
`Rect`, `Rule`, `Raster`, `Path` and `Text`. Every statistics or fit-diagnostic plot is reduced
in Python to these kinds.

Data are plain tuples of finite floats, so a spec round-trips through canonical JSON; a NaN
never enters one (a masked point is left out by the builder, not carried as NaN).

Display transforms. A `Line` or `Points` layer holds its values as measured and may carry
``scale`` and ``offset``; the renderer draws `drawn_y` (``scale * y + offset``) and the axis
limits were resolved on those drawn values. A layer with a transform must say so in
``transform_label``.

Axis breaks. An `AxisSpec` may leave out ranges of its values (`AxisBreak`).
`spectrafit.show.breaks` says where a value of such an axis sits, one rule for both renderers,
and the validator refuses a break that carries no mark.
"""

import hashlib
import itertools
import math
import operator
from typing import Annotated, Final, Literal, Self, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    PositiveFloat,
    StringConstraints,
    model_validator,
)

from spectrafit.errors import SpectraFitError
from spectrafit.schema.canonical import canonical_json

type Hex = Annotated[str, StringConstraints(pattern=r"^#[0-9a-f]{6}$")]
"""A colour as ``#rrggbb`` in lower case."""

type Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
"""Text that is not empty after stripping."""

type Floats = tuple[FiniteFloat, ...]
"""Finite numbers; a NaN or infinity is refused when a model is built."""

type Dash = Literal["solid", "dashed", "dotted"]
"""Line style: a second cue next to colour."""

type Marker = Literal["circle", "square", "triangle", "diamond"]
"""Point shape: a second cue next to colour."""

type AxisScale = Literal["linear", "log"]
"""Axis scale."""

type RasterNorm = Literal["linear", "log", "asinh"]
"""How a raster maps values to colours; a closed set, no look-up-table curves."""

ASINH_WIDTH_FRACTION: Final = 0.1
"""Linear width of the ``asinh`` norm as a fraction of ``vmax - vmin``.

Both renderers use ``linear_width = ASINH_WIDTH_FRACTION * (vmax - vmin)``, a function of the
two numbers the spec carries, so the norm is the same everywhere."""

type BreakMark = Literal["slashes"]
"""How an axis break is shown: two slashes across the axis line, one at each end of the gap."""

MAX_BREAKS: Final = 4
"""Most breaks of one axis."""

SECONDARY_TOLERANCE: Final = 1e-9
"""Absolute tolerance of a secondary tick label against ``f(position)``."""

SECONDARY_ROUNDING_FROM: Final = 1e6
"""Magnitude above which the absolute bound is about one unit in the last place."""

SECONDARY_ROUNDING: Final = 1e-12
"""Relative allowance for double rounding of ``f(f^-1(value))``, used above
`SECONDARY_ROUNDING_FROM` only, where `SECONDARY_TOLERANCE` cannot be met by a double."""

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class FigureError(SpectraFitError, ValueError):
    """A figure input is unusable: a malformed colour, an unknown file format."""


def _require_equal(**lengths: int) -> None:
    """Require equal lengths of the named arrays.

    Args:
        **lengths (int): Length of each array, by its field name.

    Raises:
        ValueError: If the lengths differ; the message lists them.
    """
    if len(set(lengths.values())) != 1:
        listed = ", ".join(f"{name} has {n}" for name, n in lengths.items())
        message = f"the arrays must have the same length: {listed}"
        raise ValueError(message)


class Line(BaseModel):
    """A polyline through ``(x, y)`` (a curve, a model, a spectrum).

    Attributes:
        kind (Literal['line']): Tag of the `Layer` union.
        label (Name | None): Legend text; None if the layer has no legend entry.
        x (Floats): Abscissa values; at least two, one per ``y``.
        y (Floats): Values as measured, before the display transform.
        color (Hex): Colour.
        dash (Dash): Line style.
        scale (FiniteFloat): Factor of the display transform; the drawn value is
            ``scale * y + offset``.
        offset (FiniteFloat): Offset of the display transform.
        transform_label (Name | None): The label that states the transform; the validator
            refuses a scaled or offset trace without one.
        n_source (int | None): Points before M4 decimation; None if the line was not
            decimated. Records the downsampling.
    """

    model_config = _FROZEN

    kind: Literal["line"] = "line"
    label: Name | None = None
    x: Floats = Field(min_length=2)
    y: Floats = Field(min_length=2)
    color: Hex
    dash: Dash = "solid"
    scale: FiniteFloat = 1.0
    offset: FiniteFloat = 0.0
    transform_label: Name | None = None
    n_source: int | None = Field(default=None, ge=2)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        """Require one ``y`` per ``x`` and ``n_source`` at least the number of points kept.

        Returns:
            Self: The unchanged layer.

        Raises:
            ValueError: If a rule is broken.
        """
        _require_equal(x=len(self.x), y=len(self.y))
        if self.n_source is not None and self.n_source < len(self.x):
            message = f"n_source {self.n_source} is below the {len(self.x)} points kept"
            raise ValueError(message)
        return self


class Points(BaseModel):
    """Markers at ``(x, y)`` with optional symmetric error bars (a measurement, residuals).

    Attributes:
        kind (Literal['points']): Tag of the `Layer` union.
        label (Name | None): Legend text.
        x (Floats): Abscissa values; at least two, one per ``y``.
        y (Floats): Values as measured, before the display transform.
        color (Hex): Colour.
        marker (Marker): Marker shape.
        size (PositiveFloat): Marker diameter in points.
        scale (FiniteFloat): Factor of the display transform.
        offset (FiniteFloat): Offset of the display transform.
        transform_label (Name | None): States the transform; see `Line`.
        x_err (Floats | None): Half-length of the horizontal bar per point, not negative.
        y_err (Floats | None): Half-length of the vertical bar per point, not negative, in
            data units; the renderer draws ``abs(scale) * y_err``.
    """

    model_config = _FROZEN

    kind: Literal["points"] = "points"
    label: Name | None = None
    x: Floats = Field(min_length=2)
    y: Floats = Field(min_length=2)
    color: Hex
    marker: Marker = "circle"
    size: PositiveFloat = Field(default=3.0, allow_inf_nan=False)
    scale: FiniteFloat = 1.0
    offset: FiniteFloat = 0.0
    transform_label: Name | None = None
    x_err: Floats | None = None
    y_err: Floats | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        """Require one ``y`` per ``x`` and one non-negative half-length per point and bar.

        Returns:
            Self: The unchanged layer.

        Raises:
            ValueError: If a rule is broken.
        """
        _require_equal(x=len(self.x), y=len(self.y))
        for name, bars in (("x_err", self.x_err), ("y_err", self.y_err)):
            if bars is None:
                continue
            _require_equal(x=len(self.x), **{name: len(bars)})
            if min(bars) < 0.0:
                message = f"{name} must not be negative"
                raise ValueError(message)
        return self


def drawn_y(layer: Line | Points) -> tuple[float, ...]:
    """Give the values of a trace as drawn, after its display transform.

    Args:
        layer (Line | Points): The trace.

    Returns:
        tuple[float, ...]: ``scale * y + offset`` per point.
    """
    return tuple(layer.scale * value + layer.offset for value in layer.y)


class Band(BaseModel):
    """The area between two curves (an uncertainty band).

    Attributes:
        kind (Literal['band']): Tag of the `Layer` union.
        label (Name | None): Legend text.
        x (Floats): Abscissa values; at least two.
        y_low (Floats): Lower edge, one per ``x``.
        y_high (Floats): Upper edge, one per ``x``, not below ``y_low``.
        color (Hex): Fill colour.
        alpha (float): Opacity, above 0 and at most 1.
    """

    model_config = _FROZEN

    kind: Literal["band"] = "band"
    label: Name | None = None
    x: Floats = Field(min_length=2)
    y_low: Floats = Field(min_length=2)
    y_high: Floats = Field(min_length=2)
    color: Hex
    alpha: float = Field(default=0.25, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _edges_ordered(self) -> Self:
        """Require equal lengths and ``y_low <= y_high`` at every point.

        Returns:
            Self: The unchanged layer.

        Raises:
            ValueError: If an edge is crossed.
        """
        _require_equal(x=len(self.x), y_low=len(self.y_low), y_high=len(self.y_high))
        if any(low > high for low, high in zip(self.y_low, self.y_high, strict=True)):
            message = "y_low must not exceed y_high"
            raise ValueError(message)
        return self


class Rect(BaseModel):
    """Axis-aligned rectangles in data coordinates: bars, histogram bins, spans.

    Attributes:
        kind (Literal['rect']): Tag of the `Layer` union.
        label (Name | None): Legend text.
        x0 (Floats): Left edge per rectangle; at least one.
        x1 (Floats): Right edge, not below ``x0``.
        y0 (Floats): Lower edge, not above ``y1``.
        y1 (Floats): Upper edge.
        color (Hex): Fill colour.
        alpha (float): Opacity, above 0 and at most 1.
    """

    model_config = _FROZEN

    kind: Literal["rect"] = "rect"
    label: Name | None = None
    x0: Floats = Field(min_length=1)
    x1: Floats = Field(min_length=1)
    y0: Floats = Field(min_length=1)
    y1: Floats = Field(min_length=1)
    color: Hex
    alpha: float = Field(default=1.0, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _edges_ordered(self) -> Self:
        """Require equal lengths and ordered edges.

        Returns:
            Self: The unchanged layer.

        Raises:
            ValueError: If an edge pair is reversed.
        """
        _require_equal(x0=len(self.x0), x1=len(self.x1), y0=len(self.y0), y1=len(self.y1))
        if any(a > b for a, b in zip(self.x0, self.x1, strict=True)) or any(
            a > b for a, b in zip(self.y0, self.y1, strict=True)
        ):
            message = "a rectangle's lower edge must not exceed its upper edge"
            raise ValueError(message)
        return self


class Rule(BaseModel):
    """A reference line across the whole panel (zero line, threshold).

    Attributes:
        kind (Literal['rule']): Tag of the `Layer` union.
        label (Name | None): Legend text.
        orientation (Literal['horizontal', 'vertical']): ``horizontal`` sits at a y value.
        value (FiniteFloat): Position on the other axis, in data units.
        color (Hex): Colour.
        dash (Dash): Line style.
    """

    model_config = _FROZEN

    kind: Literal["rule"] = "rule"
    label: Name | None = None
    orientation: Literal["horizontal", "vertical"]
    value: FiniteFloat
    color: Hex
    dash: Dash = "dashed"


class Raster(BaseModel):
    """A 2-D grid drawn as an image (a map, a matrix).

    The colour limits are numbers here; a renderer never derives them from the data.

    Attributes:
        kind (Literal['raster']): Tag of the `Layer` union.
        label (Name | None): Colour bar title.
        values (tuple[Floats, ...]): Rows of the grid, row 0 at ``y0``; every row has the same
            length.
        x0 (FiniteFloat): Left edge of the grid in data units.
        x1 (FiniteFloat): Right edge, above ``x0``.
        y0 (FiniteFloat): Lower edge.
        y1 (FiniteFloat): Upper edge, above ``y0``.
        vmin (FiniteFloat): Value drawn with the first colour of the map.
        vmax (FiniteFloat): Value drawn with the last colour, above ``vmin``.
        cmap (Name): Name of the colour map; the validator refuses a rainbow map.
        norm (RasterNorm): ``linear``, ``log`` or ``asinh``; the colour of ``v`` follows
            ``(f(v) - f(vmin)) / (f(vmax) - f(vmin))`` with ``f`` the identity, ``log10`` or
            ``arcsinh(v / w)``, ``w = ASINH_WIDTH_FRACTION * (vmax - vmin)``. ``log`` needs
            every value above zero.
    """

    model_config = _FROZEN

    kind: Literal["raster"] = "raster"
    label: Name | None = None
    values: tuple[Floats, ...] = Field(min_length=1)
    x0: FiniteFloat
    x1: FiniteFloat
    y0: FiniteFloat
    y1: FiniteFloat
    vmin: FiniteFloat
    vmax: FiniteFloat
    cmap: Name
    norm: RasterNorm = "linear"

    @model_validator(mode="after")
    def _grid_ordered(self) -> Self:
        """Require a rectangular grid, ordered extent, ordered colour limits and a log-safe grid.

        Returns:
            Self: The unchanged layer.

        Raises:
            ValueError: If a rule is broken.
        """
        if len({len(row) for row in self.values}) != 1 or len(self.values[0]) == 0:
            message = "every row of the grid must have the same, non-zero length"
            raise ValueError(message)
        if not (self.x0 < self.x1 and self.y0 < self.y1):
            message = "the extent needs x0 < x1 and y0 < y1"
            raise ValueError(message)
        if not self.vmin < self.vmax:
            message = "the colour limits need vmin < vmax"
            raise ValueError(message)
        if self.norm == "log" and (self.vmin <= 0.0 or min(map(min, self.values)) <= 0.0):
            message = "a log norm needs vmin and every value above zero"
            raise ValueError(message)
        return self


class Path(BaseModel):
    """A polyline or polygon in data coordinates (an ellipse, an outline).

    Attributes:
        kind (Literal['path']): Tag of the `Layer` union.
        label (Name | None): Legend text.
        x (Floats): Vertices; at least two.
        y (Floats): Vertices, one per ``x``.
        closed (bool): Whether the last vertex joins the first.
        color (Hex): Outline colour.
        fill (Hex | None): Fill colour; None for an outline only.
        dash (Dash): Line style.
    """

    model_config = _FROZEN

    kind: Literal["path"] = "path"
    label: Name | None = None
    x: Floats = Field(min_length=2)
    y: Floats = Field(min_length=2)
    closed: bool = False
    color: Hex
    fill: Hex | None = None
    dash: Dash = "solid"

    @model_validator(mode="after")
    def _same_length(self) -> Self:
        """Require one ``y`` per ``x``.

        Returns:
            Self: The unchanged layer.
        """
        _require_equal(x=len(self.x), y=len(self.y))
        return self


class Text(BaseModel):
    """A text at a data position (results box, equation, region label).

    Attributes:
        kind (Literal['text']): Tag of the `Layer` union.
        label (Name | None): Legend text.
        x (FiniteFloat): Anchor in data units.
        y (FiniteFloat): Anchor in data units.
        text (Name): The text, already formatted; a renderer shows it as given.
        color (Hex): Colour.
        anchor (Literal['left', 'center', 'right']): Horizontal alignment at the anchor.
    """

    model_config = _FROZEN

    kind: Literal["text"] = "text"
    label: Name | None = None
    x: FiniteFloat
    y: FiniteFloat
    text: Name
    color: Hex
    anchor: Literal["left", "center", "right"] = "left"


type Layer = Annotated[
    Line | Points | Band | Rect | Rule | Raster | Path | Text, Field(discriminator="kind")
]
"""The closed union of the eight layer kinds."""


class Affine(BaseModel):
    """The transform ``f(x) = scale * x + offset`` of a secondary axis (a unit change).

    Attributes:
        kind (Literal['affine']): Tag of the `AxisTransform` union.
        scale (FiniteFloat): Factor, not zero.
        offset (FiniteFloat): Offset.
    """

    model_config = _FROZEN

    kind: Literal["affine"] = "affine"
    scale: FiniteFloat
    offset: FiniteFloat = 0.0

    @model_validator(mode="after")
    def _invertible(self) -> Self:
        """Require a scale that is not zero, so the transform has an inverse.

        Returns:
            Self: The unchanged transform.

        Raises:
            ValueError: If ``scale`` is zero.
        """
        if self.scale == 0.0:
            message = "an affine transform needs a scale that is not zero"
            raise ValueError(message)
        return self

    def forward(self, x: float) -> float:
        """Give ``f(x)``.

        Args:
            x (float): Position on the primary axis.

        Returns:
            float: ``scale * x + offset``.
        """
        return self.scale * x + self.offset

    def inverse(self, y: float) -> float:
        """Give the primary position of a secondary value.

        Args:
            y (float): Value on the secondary axis.

        Returns:
            float: ``(y - offset) / scale``.
        """
        return (y - self.offset) / self.scale


class Reciprocal(BaseModel):
    """The transform ``f(x) = scale / x`` of a secondary axis (energy to wavelength).

    The primary axis must lie above zero, where ``f`` is monotonic.

    Attributes:
        kind (Literal['reciprocal']): Tag of the `AxisTransform` union.
        scale (FiniteFloat): Numerator, not zero.
    """

    model_config = _FROZEN

    kind: Literal["reciprocal"] = "reciprocal"
    scale: FiniteFloat

    @model_validator(mode="after")
    def _invertible(self) -> Self:
        """Require a numerator that is not zero, so the transform has an inverse.

        Returns:
            Self: The unchanged transform.

        Raises:
            ValueError: If ``scale`` is zero.
        """
        if self.scale == 0.0:
            message = "a reciprocal transform needs a scale that is not zero"
            raise ValueError(message)
        return self

    def forward(self, x: float) -> float:
        """Give ``f(x)``.

        Args:
            x (float): Position on the primary axis, not zero.

        Returns:
            float: ``scale / x``.
        """
        return self.scale / x

    def inverse(self, y: float) -> float:
        """Give the primary position of a secondary value.

        Args:
            y (float): Value on the secondary axis, not zero.

        Returns:
            float: ``scale / y``; the reciprocal is its own inverse.
        """
        return self.scale / y


type AxisTransform = Annotated[Affine | Reciprocal, Field(discriminator="kind")]
"""The closed set of secondary-axis transforms: data, never code."""


class SecondaryAxis(BaseModel):
    """A second axis on the far side of a panel, a function of the primary one.

    The ticks sit at positions of the primary axis; each label is the value ``f(position)``.

    Attributes:
        label (Name): What the axis shows.
        unit (str | None): Unit; None says none was stated, an empty string says dimensionless.
        transform (AxisTransform): ``f``, from primary position to the value shown.
        ticks (Floats): Positions on the primary axis, strictly increasing; the enclosing
            `AxisSpec` checks that they lie inside its limits.
        tick_labels (tuple[str, ...]): One label per tick; a number equal to ``f(tick)`` within
            `SECONDARY_TOLERANCE` absolute, or `SECONDARY_ROUNDING` relative above 1e6.
    """

    model_config = _FROZEN

    label: Name
    unit: str | None = None
    transform: AxisTransform
    ticks: Floats = Field(min_length=1)
    tick_labels: tuple[str, ...]


class AxisBreak(BaseModel):
    """A range of values an axis leaves out, drawn as a small gap.

    A break without a mark can be written down but not validated: a reader who sees no mark
    takes the distances on the page for distances in the data.

    Attributes:
        lo (FiniteFloat): First value left out.
        hi (FiniteFloat): Last value left out, above ``lo``.
        mark (BreakMark | None): How the break is shown on the axis; None, the default, says it
            is not shown, and the validator refuses the figure.
    """

    model_config = _FROZEN

    lo: FiniteFloat
    hi: FiniteFloat
    mark: BreakMark | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        """Require a break with a width.

        Returns:
            Self: The unchanged break.

        Raises:
            ValueError: If ``lo`` is not below ``hi``.
        """
        if not self.lo < self.hi:
            message = f"a break needs lo < hi, got {self.lo} and {self.hi}"
            raise ValueError(message)
        return self


def break_problem(
    breaks: tuple[AxisBreak, ...],
    limits: tuple[float, float],
    *,
    scale: AxisScale,
    secondary: bool,
) -> str | None:
    """Say why an axis cannot have these breaks.

    Args:
        breaks (tuple[AxisBreak, ...]): The breaks.
        limits (tuple[float, float]): Lower and upper limit of the axis.
        scale (AxisScale): Its scale.
        secondary (bool): Whether it has a secondary axis.

    Returns:
        str | None: The reason, or None when nothing is wrong. Breaks need a linear axis without
            a secondary one, lie inside the limits without touching them, and increase without
            touching each other.
    """
    if not breaks:
        return None
    if scale == "log":
        return "a break on a logarithmic axis is not supported"
    if secondary:
        return "a break on an axis with a secondary axis is not supported"
    if breaks[0].lo <= limits[0] or max(cut.hi for cut in breaks) >= limits[1]:
        return f"every break must lie inside the limits {limits[0]:g} and {limits[1]:g}"
    if any(one.hi >= other.lo for one, other in itertools.pairwise(breaks)):
        return "the breaks must increase and not touch each other"
    return None


class AxisSpec(BaseModel):
    """One resolved axis: limits, tick values and their labels are numbers and text.

    Attributes:
        label (Name): What the axis shows.
        unit (str | None): Unit; None says no unit was stated (a style warning); an empty
            string says the axis is dimensionless on purpose.
        scale (AxisScale): Linear or log.
        lo (FiniteFloat): Lower limit; positive on a log axis.
        hi (FiniteFloat): Upper limit, above ``lo``.
        ticks (Floats): Tick values, strictly increasing and inside ``[lo, hi]``, none inside
            a break.
        tick_labels (tuple[str, ...]): One label per tick.
        secondary (SecondaryAxis | None): A second axis opposite this one (top for ``x``, right
            for ``y``); None for none. Not on a log axis.
        breaks (tuple[AxisBreak, ...]): Ranges the axis leaves out from low to high, see
            `break_problem`; none by default. An axis without one is written without the field,
            so a figure without breaks has the JSON and the digest of one that never had the field.
    """

    model_config = _FROZEN

    label: Name
    unit: str | None = None
    scale: AxisScale = "linear"
    lo: FiniteFloat
    hi: FiniteFloat
    ticks: Floats
    tick_labels: tuple[str, ...]
    secondary: SecondaryAxis | None = None
    breaks: tuple[AxisBreak, ...] = Field(
        default=(), max_length=MAX_BREAKS, exclude_if=operator.not_
    )

    @model_validator(mode="after")
    def _resolved(self) -> Self:
        """Require ordered limits, positive ones on a log axis, and fitting ticks and breaks.

        Returns:
            Self: The unchanged axis.

        Raises:
            ValueError: If a rule is broken.
        """
        if not self.lo < self.hi:
            message = f"limits need lo < hi, got {self.lo} and {self.hi}"
            raise ValueError(message)
        if self.scale == "log" and self.lo <= 0.0:
            message = "a log axis needs a positive lower limit"
            raise ValueError(message)
        if len(self.tick_labels) != len(self.ticks):
            message = f"{len(self.ticks)} ticks but {len(self.tick_labels)} tick labels"
            raise ValueError(message)
        increasing = all(a < b for a, b in zip(self.ticks, self.ticks[1:], strict=False))
        if not increasing or any(not self.lo <= tick <= self.hi for tick in self.ticks):
            message = "ticks must increase strictly and lie inside the limits"
            raise ValueError(message)
        if self.secondary is not None:
            self._check_secondary(self.secondary)
        problem = break_problem(
            self.breaks,
            (self.lo, self.hi),
            scale=self.scale,
            secondary=self.secondary is not None,
        )
        if problem is not None:
            raise ValueError(problem)
        if any(cut.lo < tick < cut.hi for cut in self.breaks for tick in self.ticks):
            message = "a tick lies inside a break, where the axis shows nothing"
            raise ValueError(message)
        return self

    def _check_secondary(self, second: SecondaryAxis) -> None:
        """Require a secondary axis whose labels equal ``f(position)``.

        Args:
            second (SecondaryAxis): The secondary axis.

        Raises:
            ValueError: If the axis is logarithmic, the transform is not monotonic over the
                limits, a tick lies outside them or does not increase, or a label is not
                the number ``f(position)`` to `SECONDARY_TOLERANCE` absolute
                (`SECONDARY_ROUNDING` relative is allowed above 1e6).
        """
        if self.scale == "log":
            message = "a secondary axis on a log axis is not supported"
            raise ValueError(message)
        if isinstance(second.transform, Reciprocal) and self.lo <= 0.0:
            message = "a reciprocal secondary axis needs limits above zero"
            raise ValueError(message)
        if len(second.tick_labels) != len(second.ticks):
            message = f"{len(second.ticks)} secondary ticks but {len(second.tick_labels)} labels"
            raise ValueError(message)
        inside = all(self.lo <= tick <= self.hi for tick in second.ticks)
        if not inside or any(a >= b for a, b in zip(second.ticks, second.ticks[1:], strict=False)):
            message = "secondary ticks must increase strictly and lie inside the limits"
            raise ValueError(message)
        for tick, text in zip(second.ticks, second.tick_labels, strict=True):
            try:
                shown = float(text)
            except ValueError:
                message = f"secondary tick label {text!r} is not a number"
                raise ValueError(message) from None
            expected = second.transform.forward(tick)
            error = abs(shown - expected)
            rounded = abs(expected) > SECONDARY_ROUNDING_FROM and error <= SECONDARY_ROUNDING * abs(
                expected
            )
            if error > SECONDARY_TOLERANCE and not rounded:
                message = f"secondary tick label {text!r} differs from f({tick:g})"
                raise ValueError(message)


class Panel(BaseModel):
    """One plot area: two axes and the layers drawn in it, bottom layer first.

    Attributes:
        x (AxisSpec): Horizontal axis.
        y (AxisSpec): Vertical axis.
        layers (tuple[Layer, ...]): At least one layer, drawn in order.
        row (int): Grid row, 0 at the top.
        col (int): Grid column, 0 at the left.
    """

    model_config = _FROZEN

    x: AxisSpec
    y: AxisSpec
    layers: tuple[Layer, ...] = Field(min_length=1)
    row: int = Field(default=0, ge=0)
    col: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _no_broken_raster(self) -> Self:
        """Refuse a raster on a broken axis, whose equal cells would need unequal widths.

        Returns:
            Self: The unchanged panel.

        Raises:
            ValueError: If the panel has a raster and an axis with a break.
        """
        if (self.x.breaks or self.y.breaks) and any(isinstance(v, Raster) for v in self.layers):
            message = "a raster cannot be drawn on an axis with a break"
            raise ValueError(message)
        return self


class FigureSpec(BaseModel):
    """The resolved figure a renderer draws.

    Attributes:
        width_mm (PositiveFloat): Figure width in millimetres.
        height_mm (PositiveFloat): Figure height in millimetres.
        dpi (int): Resolution of a raster export, at least 72.
        rows (int): Rows of the panel grid.
        cols (int): Columns of the panel grid.
        row_ratios (tuple[PositiveFloat, ...]): Relative height of each row.
        panels (tuple[Panel, ...]): At least one, in distinct, in-grid cells.
        target_id (Name): The target the figure was resolved for, e.g. ``"neutral"``.
        target_version (Name): Version of that target.
        font_size_pt (PositiveFloat): Base font size in points.
        line_width_pt (PositiveFloat): Line width in points.
        description (Name): What the figure shows, for the accessible name of the figure root.
    """

    model_config = _FROZEN

    width_mm: PositiveFloat = Field(allow_inf_nan=False)
    height_mm: PositiveFloat = Field(allow_inf_nan=False)
    dpi: int = Field(default=300, ge=72)
    rows: int = Field(default=1, ge=1)
    cols: int = Field(default=1, ge=1)
    row_ratios: tuple[PositiveFloat, ...] = Field(min_length=1)
    panels: tuple[Panel, ...] = Field(min_length=1)
    target_id: Name
    target_version: Name
    font_size_pt: PositiveFloat = Field(allow_inf_nan=False)
    line_width_pt: PositiveFloat = Field(allow_inf_nan=False)
    description: Name

    @model_validator(mode="after")
    def _grid_fits(self) -> Self:
        """Require one row ratio per row and distinct panel cells inside the grid.

        Returns:
            Self: The unchanged figure.

        Raises:
            ValueError: If a rule is broken.
        """
        if len(self.row_ratios) != self.rows or not all(map(math.isfinite, self.row_ratios)):
            message = f"row_ratios needs {self.rows} finite entries, one per row"
            raise ValueError(message)
        cells = [(panel.row, panel.col) for panel in self.panels]
        if len(set(cells)) != len(cells):
            message = "two panels share a grid cell"
            raise ValueError(message)
        if any(row >= self.rows or col >= self.cols for row, col in cells):
            message = f"a panel lies outside the {self.rows} x {self.cols} grid"
            raise ValueError(message)
        return self


def figure_digest(spec: FigureSpec) -> str:
    """Hash a figure: SHA-256 of its RFC 8785 canonical JSON, defaults included.

    Args:
        spec (FigureSpec): The resolved figure.

    Returns:
        str: ``sha256:`` plus 64 lowercase hex digits; equal for equal specs.
    """
    body = cast("dict[str, JsonValue]", spec.model_dump(mode="json"))
    return f"sha256:{hashlib.sha256(canonical_json(body)).hexdigest()}"
