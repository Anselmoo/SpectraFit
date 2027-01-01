"""The theme-free `FigureDraft` and the `Target` that resolves it.

A draft is what a builder knows: data in data coordinates, the axes it wants, optional
colours. It holds no limit, tick, format or physical size that a renderer or a journal would
decide. `spectrafit.show.build.build` binds a draft to a `Target` and returns the resolved
`FigureSpec`; the target binds before the ticks are resolved, because tick density depends on
the physical width. Same draft and target, same spec.

Each draft layer mirrors the layer of the same name in `spectrafit.show.spec` with the colour
optional (a layer without one gets the next colour of the target's palette) and, for a raster,
colour limits that are asked for rather than given.
"""

from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveFloat, model_validator

from spectrafit.show.palette import PALETTE
from spectrafit.show.spec import (
    MAX_BREAKS,
    AxisBreak,
    AxisScale,
    AxisTransform,
    Dash,
    Floats,
    Hex,
    Marker,
    Name,
    RasterNorm,
)

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class Target(BaseModel):
    """Where a figure is going: physical size, type and the palette.

    The built-in targets are the neutral one and those of the plot styles
    (`spectrafit.show.style`). A journal figure may use the SpectraFit colours, never the
    SpectraFit logo or house fonts.

    Attributes:
        id (Name): Target name, e.g. ``"neutral"``.
        version (Name): Version of the target definition.
        width_mm (PositiveFloat): Figure width in millimetres.
        height_mm (PositiveFloat): Default figure height in millimetres.
        dpi (int): Resolution of a raster export, at least 72.
        font_size_pt (PositiveFloat): Base font size in points.
        line_width_pt (PositiveFloat): Line width in points.
        palette (tuple[Hex, ...]): Colours given to layers without one, in order, then again.
    """

    model_config = _FROZEN

    id: Name
    version: Name
    width_mm: PositiveFloat = Field(allow_inf_nan=False)
    height_mm: PositiveFloat = Field(allow_inf_nan=False)
    dpi: int = Field(ge=72)
    font_size_pt: PositiveFloat = Field(allow_inf_nan=False)
    line_width_pt: PositiveFloat = Field(allow_inf_nan=False)
    palette: tuple[Hex, ...] = Field(min_length=1)


NEUTRAL: Final = Target(
    id="neutral",
    version="1",
    width_mm=120.0,
    height_mm=80.0,
    dpi=300,
    font_size_pt=8.0,
    line_width_pt=1.0,
    palette=PALETTE,
)
"""The neutral built-in target: 120 mm wide, the contrast-checked palette."""


class Quantiles(BaseModel):
    """Ask for raster colour limits at two quantiles of the grid values.

    Resolved once, in Python, into ``vmin`` and ``vmax`` of the spec.

    Attributes:
        kind (Literal['quantiles']): Tag of the `ColorLimits` union.
        lo (float): Lower quantile, 0 to 1.
        hi (float): Upper quantile, above ``lo``, at most 1.
    """

    model_config = _FROZEN

    kind: Literal["quantiles"] = "quantiles"
    lo: float = Field(default=0.01, ge=0.0, le=1.0)
    hi: float = Field(default=0.99, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        """Require ``lo < hi``.

        Returns:
            Self: The unchanged request.

        Raises:
            ValueError: If the quantiles are not ordered.
        """
        if not self.lo < self.hi:
            message = f"quantiles need lo < hi, got {self.lo} and {self.hi}"
            raise ValueError(message)
        return self


class Explicit(BaseModel):
    """Give raster colour limits as numbers.

    Attributes:
        kind (Literal['explicit']): Tag of the `ColorLimits` union.
        vmin (FiniteFloat): Lower limit.
        vmax (FiniteFloat): Upper limit, above ``vmin``.
    """

    model_config = _FROZEN

    kind: Literal["explicit"] = "explicit"
    vmin: FiniteFloat
    vmax: FiniteFloat

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        """Require ``vmin < vmax``.

        Returns:
            Self: The unchanged request.

        Raises:
            ValueError: If the limits are not ordered.
        """
        if not self.vmin < self.vmax:
            message = f"colour limits need vmin < vmax, got {self.vmin} and {self.vmax}"
            raise ValueError(message)
        return self


type ColorLimits = Annotated[Quantiles | Explicit, Field(discriminator="kind")]
"""Quantiles to resolve, or numbers to take as they are."""


class LineDraft(BaseModel):
    """Draft of a `Line`; ``color`` None takes the next palette colour.

    Attributes:
        kind (Literal['line']): Tag of the `LayerDraft` union.
        label (Name | None): Legend text.
        x (Floats): Abscissa values, at least two.
        y (Floats): Values as measured.
        color (Hex | None): Colour or None.
        dash (Dash): Line style.
        scale (FiniteFloat): Display factor.
        offset (FiniteFloat): Display offset.
        transform_label (Name | None): States the display transform.
    """

    model_config = _FROZEN

    kind: Literal["line"] = "line"
    label: Name | None = None
    x: Floats = Field(min_length=2)
    y: Floats = Field(min_length=2)
    color: Hex | None = None
    dash: Dash = "solid"
    scale: FiniteFloat = 1.0
    offset: FiniteFloat = 0.0
    transform_label: Name | None = None


class PointsDraft(BaseModel):
    """Draft of a `Points` layer.

    Attributes:
        kind (Literal['points']): Tag of the `LayerDraft` union.
        label (Name | None): Legend text.
        x (Floats): Abscissa values, at least two.
        y (Floats): Values as measured.
        x_err (Floats | None): Half-lengths of horizontal bars.
        y_err (Floats | None): Half-lengths of vertical bars.
        color (Hex | None): Colour or None.
        marker (Marker): Marker shape.
        size (PositiveFloat): Marker diameter in points.
        scale (FiniteFloat): Display factor.
        offset (FiniteFloat): Display offset.
        transform_label (Name | None): States the display transform.
    """

    model_config = _FROZEN

    kind: Literal["points"] = "points"
    label: Name | None = None
    x: Floats = Field(min_length=2)
    y: Floats = Field(min_length=2)
    x_err: Floats | None = None
    y_err: Floats | None = None
    color: Hex | None = None
    marker: Marker = "circle"
    size: PositiveFloat = Field(default=3.0, allow_inf_nan=False)
    scale: FiniteFloat = 1.0
    offset: FiniteFloat = 0.0
    transform_label: Name | None = None


class BandDraft(BaseModel):
    """Draft of a `Band`.

    Attributes:
        kind (Literal['band']): Tag of the `LayerDraft` union.
        label (Name | None): Legend text.
        x (Floats): Abscissa values, at least two.
        y_low (Floats): Lower edge.
        y_high (Floats): Upper edge.
        color (Hex | None): Colour or None.
        alpha (float): Opacity.
    """

    model_config = _FROZEN

    kind: Literal["band"] = "band"
    label: Name | None = None
    x: Floats = Field(min_length=2)
    y_low: Floats = Field(min_length=2)
    y_high: Floats = Field(min_length=2)
    color: Hex | None = None
    alpha: float = Field(default=0.25, gt=0.0, le=1.0)


class RectDraft(BaseModel):
    """Draft of a `Rect` layer.

    Attributes:
        kind (Literal['rect']): Tag of the `LayerDraft` union.
        label (Name | None): Legend text.
        x0 (Floats): Left edges.
        x1 (Floats): Right edges.
        y0 (Floats): Lower edges.
        y1 (Floats): Upper edges.
        color (Hex | None): Colour or None.
        alpha (float): Opacity.
    """

    model_config = _FROZEN

    kind: Literal["rect"] = "rect"
    label: Name | None = None
    x0: Floats = Field(min_length=1)
    x1: Floats = Field(min_length=1)
    y0: Floats = Field(min_length=1)
    y1: Floats = Field(min_length=1)
    color: Hex | None = None
    alpha: float = Field(default=1.0, gt=0.0, le=1.0)


class RuleDraft(BaseModel):
    """Draft of a `Rule`.

    Attributes:
        kind (Literal['rule']): Tag of the `LayerDraft` union.
        label (Name | None): Legend text.
        orientation (Literal['horizontal', 'vertical']): Direction of the line.
        value (FiniteFloat): Position in data units.
        color (Hex | None): Colour or None.
        dash (Dash): Line style.
    """

    model_config = _FROZEN

    kind: Literal["rule"] = "rule"
    label: Name | None = None
    orientation: Literal["horizontal", "vertical"]
    value: FiniteFloat
    color: Hex | None = None
    dash: Dash = "dashed"


class RasterDraft(BaseModel):
    """Draft of a `Raster`; the colour limits are asked for and resolved by `build`.

    Attributes:
        kind (Literal['raster']): Tag of the `LayerDraft` union.
        label (Name | None): Legend text.
        values (tuple[Floats, ...]): Rows of the grid, row 0 at ``y0``.
        x0 (FiniteFloat): Left edge in data units.
        x1 (FiniteFloat): Right edge.
        y0 (FiniteFloat): Lower edge.
        y1 (FiniteFloat): Upper edge.
        limits (ColorLimits): Quantiles to resolve, or explicit limits.
        cmap (Name): Colour map name.
        norm (RasterNorm): ``linear``, ``log`` or ``asinh``; ``log`` needs every value above
            zero, and `build` refuses a grid that has none.
    """

    model_config = _FROZEN

    kind: Literal["raster"] = "raster"
    label: Name | None = None
    values: tuple[Floats, ...] = Field(min_length=1)
    x0: FiniteFloat
    x1: FiniteFloat
    y0: FiniteFloat
    y1: FiniteFloat
    limits: ColorLimits = Quantiles()
    cmap: Name = "viridis"
    norm: RasterNorm = "linear"


class PathDraft(BaseModel):
    """Draft of a `Path`.

    Attributes:
        kind (Literal['path']): Tag of the `LayerDraft` union.
        label (Name | None): Legend text.
        x (Floats): Vertices, at least two.
        y (Floats): Vertices.
        closed (bool): Whether the last vertex joins the first.
        color (Hex | None): Colour or None.
        fill (Hex | None): Fill colour.
        dash (Dash): Line style.
    """

    model_config = _FROZEN

    kind: Literal["path"] = "path"
    label: Name | None = None
    x: Floats = Field(min_length=2)
    y: Floats = Field(min_length=2)
    closed: bool = False
    color: Hex | None = None
    fill: Hex | None = None
    dash: Dash = "solid"


class TextDraft(BaseModel):
    """Draft of a `Text` layer.

    Attributes:
        kind (Literal['text']): Tag of the `LayerDraft` union.
        label (Name | None): Legend text.
        x (FiniteFloat): Anchor in data units.
        y (FiniteFloat): Anchor in data units.
        text (Name): The text, already formatted.
        color (Hex | None): Colour or None.
        anchor (Literal['left', 'center', 'right']): Horizontal alignment.
    """

    model_config = _FROZEN

    kind: Literal["text"] = "text"
    label: Name | None = None
    x: FiniteFloat
    y: FiniteFloat
    text: Name
    color: Hex | None = None
    anchor: Literal["left", "center", "right"] = "left"


type LayerDraft = Annotated[
    LineDraft
    | PointsDraft
    | BandDraft
    | RectDraft
    | RuleDraft
    | RasterDraft
    | PathDraft
    | TextDraft,
    Field(discriminator="kind"),
]
"""The eight layer drafts, one per layer kind."""


class SecondaryDraft(BaseModel):
    """What a builder asks of a secondary axis; `build` resolves its ticks and labels.

    Attributes:
        label (Name): What the axis shows.
        unit (str | None): Unit; None says none was stated, an empty string says dimensionless.
        transform (AxisTransform): The function from primary position to the value shown.
    """

    model_config = _FROZEN

    label: Name
    unit: str | None = None
    transform: AxisTransform


class AxisDraft(BaseModel):
    """What a builder asks of one axis; `build` resolves limits and ticks.

    Attributes:
        label (Name): What the axis shows.
        unit (str | None): Unit; None says none was stated, an empty string says dimensionless.
        scale (AxisScale): Linear or log.
        limits (tuple[FiniteFloat, FiniteFloat] | None): Explicit limits, lower first; None
            takes the range of the data with a small margin (decades on a log axis).
        secondary (SecondaryDraft | None): A second axis on the far side, a function of this
            one (top for ``x``, right for ``y``); None for none. Not on a log axis.
        breaks (tuple[AxisBreak, ...]): Ranges to leave out, each with its mark; only on a
            linear axis without a secondary one. `build` keeps the ticks out of them.
    """

    model_config = _FROZEN

    label: Name
    unit: str | None = None
    scale: AxisScale = "linear"
    limits: tuple[FiniteFloat, FiniteFloat] | None = None
    secondary: SecondaryDraft | None = None
    breaks: tuple[AxisBreak, ...] = Field(default=(), max_length=MAX_BREAKS)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        """Require explicit limits to be ordered.

        Returns:
            Self: The unchanged request.

        Raises:
            ValueError: If the limits are not ordered.
        """
        if self.limits is not None and not self.limits[0] < self.limits[1]:
            message = f"limits need lo < hi, got {self.limits[0]} and {self.limits[1]}"
            raise ValueError(message)
        return self


class PanelDraft(BaseModel):
    """One plot area of a draft.

    Attributes:
        x (AxisDraft): Horizontal axis request.
        y (AxisDraft): Vertical axis request.
        layers (tuple[LayerDraft, ...]): At least one, drawn in order.
        row (int): Grid row, 0 at the top.
        col (int): Grid column.
    """

    model_config = _FROZEN

    x: AxisDraft
    y: AxisDraft
    layers: tuple[LayerDraft, ...] = Field(min_length=1)
    row: int = Field(default=0, ge=0)
    col: int = Field(default=0, ge=0)


class FigureDraft(BaseModel):
    """A figure before its target decides size, ticks and colours.

    Attributes:
        panels (tuple[PanelDraft, ...]): At least one.
        rows (int): Rows of the grid.
        cols (int): Columns of the grid.
        row_ratios (tuple[PositiveFloat, ...] | None): Relative row heights; equal rows if None.
        height_mm (PositiveFloat | None): Figure height; the target's if None.
        share_x (bool): Resolve one x axis (limits and ticks) for all panels of a column, from
            the data of all of them, so a fit and its residuals line up.
        description (Name): What the figure shows, for its accessible name.
    """

    model_config = _FROZEN

    panels: tuple[PanelDraft, ...] = Field(min_length=1)
    rows: int = Field(default=1, ge=1)
    cols: int = Field(default=1, ge=1)
    row_ratios: tuple[PositiveFloat, ...] | None = None
    height_mm: PositiveFloat | None = Field(default=None, allow_inf_nan=False)
    share_x: bool = False
    description: Name

    @model_validator(mode="after")
    def _grid_fits(self) -> Self:
        """Require one ratio per row and distinct panel cells inside the grid.

        Returns:
            Self: The unchanged draft.

        Raises:
            ValueError: If a rule is broken.
        """
        if self.row_ratios is not None and len(self.row_ratios) != self.rows:
            message = f"row_ratios has {len(self.row_ratios)} entries for {self.rows} rows"
            raise ValueError(message)
        cells = [(panel.row, panel.col) for panel in self.panels]
        if len(set(cells)) != len(cells):
            message = "two panels share a grid cell"
            raise ValueError(message)
        if any(row >= self.rows or col >= self.cols for row, col in cells):
            message = f"a panel lies outside the {self.rows} x {self.cols} grid"
            raise ValueError(message)
        return self
