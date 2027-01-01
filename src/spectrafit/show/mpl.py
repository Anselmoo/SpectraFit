"""The matplotlib renderer: CLI window, files and static export draw from a `FigureSpec`.

The renderer draws and never computes. Limits, ticks and tick labels are set from the spec with
autoscaling off, so the Axes report exactly what the spec says; the only arithmetic is the
display transform a layer carries (``scale * y + offset``). `check` runs first, so a figure that
breaks a blocking rule never reaches a file.

An axis with breaks shows its parts on one scale with a small gap for each range it leaves out.
Nothing of a layer is drawn in the gap (`visible_layers`), the axis line stops there, and two
slashes mark it. A line that crosses a gap runs straight on the page between its two nearest
points, as it does between two points of a log axis.

It builds a `matplotlib.figure.Figure` directly, with no pyplot and no GUI backend, so nothing
is registered globally and a server or test can render in any thread. Its settings are applied
in an `rc_context`, so global matplotlib state is left as found.

Lines and text are always vectors in a PDF or SVG. So are markers, until there are so many that
the file gets large and slow to open (`PDF_PICTURE_FROM`, `SVG_PICTURE_FROM`).

A PDF is written without stream compression, so its images stay RGB and never become palette
images; its size grows with the raster's area at the spec's dpi.

Output is deterministic: for the same spec, SVG and PDF are identical byte for byte. The SVG id
salt is fixed and the date fields of SVG, PDF and PNG are omitted. Text is drawn as paths in SVG
and embedded as TrueType in PDF, so the bytes do not depend on installed fonts beyond the
DejaVu Sans that matplotlib ships. A figure in a plot style (`spectrafit.show.style`) is the
exception: it is drawn in the first font of the style that the machine has.

The legend leaves out a trace whose legend text is written at it as a `Text` layer.
"""

import io
from collections.abc import Generator
from contextlib import contextmanager
from typing import Final, Literal, assert_never

import numpy as np
import numpy.typing as npt
from matplotlib import rc_context, rcParams
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import AsinhNorm, LogNorm, Normalize
from matplotlib.container import ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.path import Path as Outline
from matplotlib.scale import FuncScale
from matplotlib.ticker import NullLocator
from matplotlib.typing import RcKeyType

from spectrafit.show import spec as figure
from spectrafit.show.breaks import page_knots, place, visible_layers
from spectrafit.show.cues import legend_text, names_at
from spectrafit.show.graph import GraphChart
from spectrafit.show.spec import ASINH_WIDTH_FRACTION, FigureError, FigureSpec
from spectrafit.show.style import Form, form_of, installed_fonts
from spectrafit.show.validate import check

type Format = Literal["svg", "pdf", "png"]
"""File formats `render` writes."""

_DASH: Final = {"solid": "-", "dashed": "--", "dotted": ":"}
_MARKER: Final = {"circle": "o", "square": "s", "triangle": "^", "diamond": "D"}
_SLASH: Final = {
    "x": Outline([(-0.35, -1.0), (0.35, 1.0)]),
    "y": Outline([(-1.0, -0.35), (1.0, 0.35)]),
}
_HASH_SALT: Final = "spectrafit-show"
_NO_LEGEND: Final = "_nolegend_"
_MM_PER_INCH: Final = 25.4
_BELOW_LAYERS: Final = -1

PDF_PICTURE_FROM: Final = 30_000
"""From this many points on the markers of a layer are one picture in a PDF, at the spec's dpi.
In the figure of a fit the objects take less room below about 25,000 points, because the picture is
not compressed; from here on the file does not grow with the points."""

SVG_PICTURE_FROM: Final = 2_000
"""The same for an SVG, where a marker takes more room and a picture is compressed."""


type RcValue = str | float | bool | list[str]
"""A matplotlib setting the renderer uses."""


def _form_settings(form: Form, spec: FigureSpec) -> dict[RcKeyType, RcValue]:
    """Give the matplotlib settings a plot style adds.

    Args:
        form (Form): The form of the style.
        spec (FigureSpec): The figure; its font size is used.

    Returns:
        dict[RcKeyType, RcValue]: Fonts, inks, axis lines, tick marks and the small text sizes.
    """
    small = form.small_text * spec.font_size_pt
    return {
        "font.family": list(installed_fonts(form)),
        "mathtext.default": "regular",
        "text.color": form.ink,
        "axes.labelcolor": form.ink,
        "axes.edgecolor": form.axis,
        "axes.linewidth": form.axis_line_pt,
        "legend.fontsize": small,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.color": form.axis,
        "ytick.color": form.axis,
        "xtick.labelcolor": form.ink,
        "ytick.labelcolor": form.ink,
        "xtick.labelsize": small,
        "ytick.labelsize": small,
        "xtick.major.size": form.tick_length_pt,
        "ytick.major.size": form.tick_length_pt,
        "xtick.major.width": form.axis_line_pt,
        "ytick.major.width": form.axis_line_pt,
    }


def rc_settings(spec: FigureSpec) -> dict[RcKeyType, RcValue]:
    """Give the matplotlib settings a figure is drawn with.

    Args:
        spec (FigureSpec): The figure; its font size, line width and plot style are used.

    Returns:
        dict[RcKeyType, RcValue]: The settings by their matplotlib name. A figure without a style
            sets no font, no ink and no tick mark.
    """
    base: dict[RcKeyType, RcValue] = {
        "font.size": spec.font_size_pt,
        "lines.linewidth": spec.line_width_pt,
        "axes.linewidth": 0.8 * spec.line_width_pt,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.hashsalt": _HASH_SALT,
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
    }
    form = form_of(spec)
    return base if form is None else base | _form_settings(form, spec)


@contextmanager
def _settings(spec: FigureSpec) -> Generator[None]:
    """Apply the renderer's matplotlib settings for the length of a draw.

    Args:
        spec (FigureSpec): The figure.

    Yields:
        None: Control, while the settings hold.
    """
    with rc_context(rc_settings(spec)):
        yield


def _draw_grid(ax: Axes, spec: FigureSpec) -> None:
    """Draw the grid of a plot style at the ticks of the spec, below every layer.

    Args:
        ax (Axes): The Axes, with its ticks set.
        spec (FigureSpec): The figure; nothing changes when its style has no grid.
    """
    form = form_of(spec)
    if form is None or form.grid is None:
        return
    ax.grid(visible=True, color=form.grid, linewidth=form.grid_line_pt)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_zorder(_BELOW_LAYERS)


def _without_repeats(spec: FigureSpec, panel: figure.Panel) -> figure.Panel:
    """Take the legend entry from each trace that has it written at it.

    Args:
        spec (FigureSpec): The figure.
        panel (figure.Panel): One of its panels.

    Returns:
        figure.Panel: The panel; a trace whose legend text is part of a text at it has none.
    """
    layers = [
        layer.model_copy(update={"label": None, "transform_label": None})
        if isinstance(layer, figure.Line | figure.Points)
        and (text := legend_text(layer)) is not None
        and any({*text.split(", ")} <= {*name.split(", ")} for name in names_at(spec, panel, layer))
        else layer
        for layer in panel.layers
    ]
    return panel.model_copy(update={"layers": tuple(layers)})


def _draw_trace(ax: Axes, layer: figure.Line | figure.Points, order: int) -> None:
    """Draw a line or markers with their error bars.

    Args:
        ax (Axes): The Axes.
        layer (figure.Line | figure.Points): The layer.
        order (int): Its position, used as the stacking order.
    """
    text = legend_text(layer) or _NO_LEGEND
    y = figure.drawn_y(layer)
    if isinstance(layer, figure.Line):
        ax.plot(
            layer.x, y, color=layer.color, linestyle=_DASH[layer.dash], label=text, zorder=order
        )
        return
    bars = None if layer.y_err is None else [abs(layer.scale) * e for e in layer.y_err]
    ax.errorbar(
        layer.x,
        y,
        yerr=bars,
        xerr=layer.x_err,
        fmt=_MARKER[layer.marker],
        markersize=layer.size,
        color=layer.color,
        elinewidth=0.6,
        label=text,
        zorder=order,
    )


def _draw_layer(ax: Axes, layer: figure.Layer, order: int) -> None:  # one branch per layer kind
    """Draw one layer; nothing is derived from the data.

    Args:
        ax (Axes): The Axes, with its scale set and autoscaling off.
        layer (figure.Layer): The layer.
        order (int): Its position, used as the stacking order.
    """
    label = layer.label if layer.label is not None else _NO_LEGEND
    match layer:
        case figure.Line() | figure.Points():
            _draw_trace(ax, layer, order)
        case figure.Band():
            ax.fill_between(
                layer.x,
                layer.y_low,
                layer.y_high,
                color=layer.color,
                alpha=layer.alpha,
                linewidth=0,
                label=label,
                zorder=order,
            )
        case figure.Rect():
            boxes = [
                [(a, c), (b, c), (b, d), (a, d)]
                for a, b, c, d in zip(layer.x0, layer.x1, layer.y0, layer.y1, strict=True)
            ]
            ax.add_collection(
                PolyCollection(
                    boxes,
                    facecolors=layer.color,
                    alpha=layer.alpha,
                    linewidths=0,
                    label=label,
                    zorder=order,
                )
            )
        case figure.Rule():
            draw_rule = ax.axhline if layer.orientation == "horizontal" else ax.axvline
            draw_rule(
                layer.value,
                color=layer.color,
                linestyle=_DASH[layer.dash],
                label=label,
                zorder=order,
            )
        case figure.Raster():
            image = ax.imshow(
                np.asarray(layer.values),
                extent=(layer.x0, layer.x1, layer.y0, layer.y1),
                origin="lower",
                cmap=layer.cmap,
                norm=_norm(layer),
                aspect="auto",
                interpolation="nearest",
                zorder=order,
            )
            ax.figure.colorbar(image, ax=ax, label=layer.label)
        case figure.Path():
            ax.add_patch(
                Polygon(
                    list(zip(layer.x, layer.y, strict=True)),
                    closed=layer.closed,
                    fill=layer.fill is not None,
                    facecolor=layer.fill or "none",
                    edgecolor=layer.color,
                    linestyle=_DASH[layer.dash],
                    label=label,
                    zorder=order,
                )
            )
        case figure.Text():  # pragma: no branch  the match is exhaustive
            ax.text(layer.x, layer.y, layer.text, color=layer.color, ha=layer.anchor, zorder=order)


def _set_scale(ax: Axes, axis: figure.AxisSpec, name: Literal["x", "y"]) -> None:
    """Set the scale of an axis; one with breaks gets the map of `page_knots`.

    Args:
        ax (Axes): The Axes.
        axis (figure.AxisSpec): The axis.
        name (Literal['x', 'y']): Which axis it is.
    """
    set_scale = ax.set_xscale if name == "x" else ax.set_yscale
    if not axis.breaks:
        set_scale(axis.scale)
        return
    knots, places = page_knots(axis)

    def forward(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Give the place on the page.

        Args:
            values (npt.ArrayLike): Values of the axis.

        Returns:
            npt.NDArray[np.float64]: Fractions of the axis length.
        """
        return place(values, knots, places)

    def inverse(fractions: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Give the value at a place.

        Args:
            fractions (npt.ArrayLike): Fractions of the axis length.

        Returns:
            npt.NDArray[np.float64]: Values of the axis.
        """
        return place(fractions, places, knots)

    set_scale(FuncScale(ax.xaxis if name == "x" else ax.yaxis, functions=(forward, inverse)))


def _parts(axis: figure.AxisSpec) -> list[tuple[float, float]]:
    """Give the parts of an axis that show values.

    Args:
        axis (figure.AxisSpec): The axis.

    Returns:
        list[tuple[float, float]]: Start and end of each part as fractions of the axis length.
    """
    _, places = page_knots(axis)
    return list(zip(places[::2], places[1::2], strict=True))


def _mark_breaks(ax: Axes, axis: figure.AxisSpec, name: Literal["x", "y"]) -> None:
    """Draw the axis line in its parts, with a slash at each end of every gap.

    Args:
        ax (Axes): The Axes; its bottom or left spine is hidden.
        axis (figure.AxisSpec): An axis with breaks.
        name (Literal['x', 'y']): Which axis it is.
    """
    spine = ax.spines["bottom" if name == "x" else "left"]
    spine.set_visible(False)
    width, order = spine.get_linewidth(), spine.get_zorder()
    parts = _parts(axis)
    ends = [end for part in parts for end in part][1:-1]
    for places in [*parts, ends]:
        zeros = [0.0] * len(places)
        line = Line2D(
            *((places, zeros) if name == "x" else (zeros, places)),
            transform=ax.transAxes,
            color=spine.get_edgecolor(),
            linewidth=width,
            clip_on=False,
            zorder=order,
            gid=f"axis-break-{name}",
        )
        if places is ends:
            line.set_linestyle("none")
            line.set_marker(_SLASH[name])
            line.set_markersize(rcParams["font.size"])
            line.set_markeredgewidth(width)
        ax.add_line(line)


def _show_breaks(ax: Axes, panel: figure.Panel) -> None:
    """Keep the layers out of the gaps of a panel and mark its breaks.

    Args:
        ax (Axes): The Axes, with every layer drawn.
        panel (figure.Panel): The panel; nothing changes when it has no break.
    """
    if not (panel.x.breaks or panel.y.breaks):
        return
    window = Outline.make_compound_path(
        *(
            Outline([(a, c), (b, c), (b, d), (a, d), (a, c)], closed=True)
            for a, b in _parts(panel.x)
            for c, d in _parts(panel.y)
        )
    )
    for artist in (*ax.lines, *ax.collections, *ax.patches):
        artist.set_clip_path(window, ax.transAxes)
    if panel.x.breaks:
        _mark_breaks(ax, panel.x, "x")
    if panel.y.breaks:
        _mark_breaks(ax, panel.y, "y")


def _axis_label(axis: figure.AxisSpec | figure.SecondaryAxis) -> str:
    """Give an axis title: the label, then the unit in parentheses if it has one.

    Args:
        axis (figure.AxisSpec | figure.SecondaryAxis): The axis.

    Returns:
        str: ``label (unit)``, or just ``label`` for a dimensionless or unitless axis.
    """
    return axis.label if axis.unit in (None, "") else f"{axis.label} ({axis.unit})"


def _norm(layer: figure.Raster) -> Normalize:
    """Give the colour norm of a raster, its limits being the spec's numbers.

    Args:
        layer (figure.Raster): The raster layer.

    Returns:
        Normalize: ``Normalize``, ``LogNorm`` or ``AsinhNorm`` with ``vmin`` and ``vmax`` of the
            layer; the ``asinh`` linear width is `ASINH_WIDTH_FRACTION` of their difference.
    """
    match layer.norm:
        case "log":
            return LogNorm(vmin=layer.vmin, vmax=layer.vmax)
        case "asinh":
            return AsinhNorm(
                linear_width=ASINH_WIDTH_FRACTION * (layer.vmax - layer.vmin),
                vmin=layer.vmin,
                vmax=layer.vmax,
            )
        case "linear":
            return Normalize(vmin=layer.vmin, vmax=layer.vmax)
        case _:
            assert_never(layer.norm)


def _draw_secondary(ax: Axes, panel: figure.Panel) -> None:
    """Draw the secondary axes of a panel from their spec ticks, with no transform function.

    Args:
        ax (Axes): The panel's Axes.
        panel (figure.Panel): The panel.
    """
    if (top := panel.x.secondary) is not None:
        twin = ax.twiny()
        twin.set_autoscale_on(False)
        twin.set_xlim(panel.x.lo, panel.x.hi)
        twin.set_xticks(top.ticks, labels=top.tick_labels)
        twin.xaxis.set_minor_locator(NullLocator())
        twin.set_xlabel(_axis_label(top))
        twin.spines["top"].set_visible(True)
    if (right := panel.y.secondary) is not None:
        twin = ax.twinx()
        twin.set_autoscale_on(False)
        twin.set_ylim(panel.y.lo, panel.y.hi)
        twin.set_yticks(right.ticks, labels=right.tick_labels)
        twin.yaxis.set_minor_locator(NullLocator())
        twin.set_ylabel(_axis_label(right))
        twin.spines["right"].set_visible(True)


def _fix_axes(ax: Axes, panel: figure.Panel) -> None:
    """Set limits, ticks and labels from the spec, after the layers have been drawn.

    Args:
        ax (Axes): The Axes.
        panel (figure.Panel): The panel.
    """
    ax.set_xlim(panel.x.lo, panel.x.hi)
    ax.set_ylim(panel.y.lo, panel.y.hi)
    ax.set_xticks(panel.x.ticks, labels=panel.x.tick_labels)
    ax.set_yticks(panel.y.ticks, labels=panel.y.tick_labels)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(_axis_label(panel.x))
    ax.set_ylabel(_axis_label(panel.y))
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(frameon=False)


def _refuse_graph(spec: FigureSpec | GraphChart) -> FigureSpec:
    """Refuse a graph chart before anything is drawn.

    Args:
        spec (FigureSpec | GraphChart): What the caller asked to draw.

    Returns:
        FigureSpec: ``spec``, when it is a figure.

    Raises:
        FigureError: If it is a graph chart; the message names its kind.
    """
    if isinstance(spec, FigureSpec):
        return spec
    problem = f"matplotlib does not draw the graph kind {spec.kind!r}, which holds data only"
    raise FigureError(problem, "no renderer of this version draws it; use its data")


def draw(spec: FigureSpec | GraphChart) -> Figure:
    """Draw a figure from its spec and return it, unsaved.

    Args:
        spec (FigureSpec | GraphChart): The resolved figure; a graph chart is refused.

    Returns:
        Figure: A matplotlib figure whose Axes report the spec's limits, ticks and labels.
            Panel Axes come first in ``figure.axes``, in the spec's panel order; a colour bar
            is added after them.

    Raises:
        FigureError: If ``spec`` is a graph chart; no figure is made.
        FigureRuleError: If the figure breaks a blocking rule; nothing is drawn.
    """  # noqa: DOC502  # raised by _refuse_graph and check
    spec = _refuse_graph(spec)
    check(spec)
    with _settings(spec):
        fig = Figure(
            figsize=(spec.width_mm / _MM_PER_INCH, spec.height_mm / _MM_PER_INCH),
            dpi=spec.dpi,
            layout="constrained",
        )
        grid = fig.add_gridspec(spec.rows, spec.cols, height_ratios=spec.row_ratios)
        axes = [fig.add_subplot(grid[panel.row, panel.col]) for panel in spec.panels]
        for ax, panel in zip(axes, spec.panels, strict=True):
            _set_scale(ax, panel.x, "x")
            _set_scale(ax, panel.y, "y")
            ax.set_autoscale_on(False)
            for order, pieces in enumerate(visible_layers(_without_repeats(spec, panel))):
                for layer in pieces:
                    _draw_layer(ax, layer, order)
            _fix_axes(ax, panel)
            _draw_grid(ax, spec)
            _show_breaks(ax, panel)
            _draw_secondary(ax, panel)
    return fig


def _markers_as_picture(fig: Figure, count: int) -> None:
    """Make the markers and error bars of each large layer one picture in a vector file.

    Args:
        fig (Figure): The drawn figure.
        count (int): The number of points from which a layer is large.
    """
    for container in (one for ax in fig.axes for one in ax.containers):
        if isinstance(container, ErrorbarContainer):
            markers, caps, bars = container.lines
            if np.size(markers.get_xdata()) >= count:
                for artist in (markers, *caps, *bars):
                    artist.set_rasterized(True)


def render(spec: FigureSpec | GraphChart, fmt: Format) -> bytes:
    """Render a figure to the bytes of a file.

    Args:
        spec (FigureSpec | GraphChart): The resolved figure; a graph chart is refused.
        fmt (Format): ``svg``, ``pdf`` or ``png``.

    Returns:
        bytes: The file. SVG and PDF are identical for the same spec; a PNG has the size
            ``width_mm / 25.4 * dpi`` by ``height_mm / 25.4 * dpi`` pixels, rounded down.

    Raises:
        FigureError: If ``spec`` is a graph chart or ``fmt`` is not one of the three formats.
        FigureRuleError: If the figure breaks a blocking rule.
    """  # noqa: DOC502  # raised by draw
    spec = _refuse_graph(spec)
    if fmt not in ("svg", "pdf", "png"):
        problem = f"format {fmt!r} is not one of svg, pdf, png"
        raise FigureError(problem, "ask for svg, pdf or png")
    fig = draw(spec)
    if fmt != "png":
        _markers_as_picture(fig, PDF_PICTURE_FROM if fmt == "pdf" else SVG_PICTURE_FROM)
    metadata = {
        "svg": {"Date": None, "Title": spec.description},
        "pdf": {"CreationDate": None, "Title": spec.description},
        "png": {"Software": None, "Title": spec.description},
    }
    buffer = io.BytesIO()
    with _settings(spec), rc_context({"pdf.compression": 0} if fmt == "pdf" else None):
        fig.savefig(buffer, format=fmt, dpi=spec.dpi, metadata=metadata[fmt])
    return buffer.getvalue()
