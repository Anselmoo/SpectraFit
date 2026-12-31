"""What tells the traces of a panel apart beside their colour.

A figure must stay readable in grey print and for a reader who does not see the colours, so every
trace has a second cue: its dash, its marker, or its name written at it. The builders follow one
rule:

- Up to three lines each get a dash of their own, and up to four point clouds a marker of their
  own (`shapes`).
- With more traces the shapes run out. Every trace then keeps the plain shape and gets its name
  as a `Text` layer in its colour (`build_named`).
- With very many traces the names do not fit, or they cover the next trace. The figure is then
  made taller, with the same limits and ticks: up to twice its height to keep the names clear,
  and up to eight times to find a place at all. If that is not enough, it is refused, because a
  figure whose traces nobody can tell apart is worth nothing.

A name is *at* a trace when the trace runs within one line height of the text (`names_at`); the
validator uses the same measure. The size of a text is estimated from its number of characters,
as for the tick labels, and the plot area from the margins of the notebook widget. The names are
placed after the figure is resolved, so they move no limit and no tick. Both renderers draw them
as any other `Text` layer.
"""

import itertools
import operator
from collections.abc import Mapping, Sequence
from typing import Final, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.show.breaks import page_knots, place
from spectrafit.show.build import FigureBuildError, build
from spectrafit.show.draft import NEUTRAL, FigureDraft, Target
from spectrafit.show.spec import (
    AxisSpec,
    Band,
    Dash,
    FigureSpec,
    Line,
    Marker,
    Name,
    Panel,
    Path,
    Points,
    Rect,
    Text,
    drawn_y,
)

type Vector = npt.NDArray[np.float64]
"""A float64 array."""

type Box = tuple[float, float, float, float]
"""Left, right, lower and upper edge in points, from the lower left corner of the plot area."""

type Series = Line | Points | Band | Rect | Path
"""The layer kinds that can be one of several series of a panel."""

type Spot = Literal["peak", "component", "end"]
"""Where a name goes among places that are about equally free: near the highest point of its
trace where it runs alone; the same for the component of a model, but first of all clearly at its
own curve; or at the right end, so that the names of stacked traces stand in a column."""

DASHES: Final[tuple[Dash, ...]] = ("solid", "dashed", "dotted")
"""Every dash, in the order the lines of a panel take them."""

MARKERS: Final[tuple[Marker, ...]] = ("circle", "square", "triangle", "diamond")
"""Every marker, in the order the point clouds of a panel take them."""

HEIGHTS: Final = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
"""Heights tried until every name has a free place, as multiples of the wanted height."""

CLEAR_UP_TO: Final = 2.0
"""Largest multiple tried only to keep the names from covering other traces."""

REACH_EM: Final = 1.0
"""A trace runs at a text when it comes this close to it, in multiples of the font size."""

_CHAR_EM: Final = 0.64
_ASCENT_EM: Final = 0.75
_DESCENT_EM: Final = 0.25
_MARGIN_EM: Final = {"left": 4.5, "right": 1.0, "top": 1.0, "bottom": 3.2}
_CELL_EM: Final = 0.25
_CANDIDATES: Final = 48
_GAPS_EM: Final = (0.15, 0.45, 0.75, -0.3, -0.75, -1.2)
_EDGE_EM: Final = 0.4
_CROWDED: Final = 3.0
_COVERS: Final = 30.0
_OWN: Final = 1.0
_FAR: Final = 10.0
_ASIDE: Final = 2.0
_ALONE: Final = 2.0
_SAFE: Final = 0.7
_NEVER: Final = 1e6
_CLEARLY: Final = 2.0
"""How many times further off every other trace is than its own where a name is clearly at it."""
_UNCLEAR: Final = 1e4
_MISTAKEN: Final = 1e7
"""Cost of a place where the name can be read as that of a trace drawn in the same way: above all
others, since the figure is refused when a name does not tell one trace."""
_PT_MM: Final = 25.4 / 72.0


class SeriesName(BaseModel):
    """A name to write at one trace.

    Attributes:
        layers (tuple[int, ...]): Index of each layer the trace is made of: its points and its
            curve, or its pieces. The first gives the colour.
        name (Name): The text.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    layers: tuple[int, ...] = Field(min_length=1)
    name: Name


def shapes[Shape: str](count: int, kinds: tuple[Shape, ...], colours: int) -> tuple[Shape, ...]:
    """Give each of several traces its dash or marker.

    Args:
        count (int): Number of traces.
        kinds (tuple[Shape, ...]): The dashes or markers to choose from.
        colours (int): Number of colours the traces go through before they repeat.

    Returns:
        tuple[Shape, ...]: One per trace: all different if there are enough kinds. If not, the
            first kind until the colours repeat, then the next; the traces then need names.

    Examples:
        >>> shapes(3, DASHES, 6)
        ('solid', 'dashed', 'dotted')
        >>> shapes(4, DASHES, 6)
        ('solid', 'solid', 'solid', 'solid')
    """
    if count <= len(kinds):
        return kinds[:count]
    return tuple(kinds[(k // colours) % len(kinds)] for k in range(count))


def legend_text(layer: Series) -> str | None:
    """Give the text a legend shows for a layer.

    Args:
        layer (Series): The layer.

    Returns:
        str | None: The label and the text that states the display transform, separated by a
            comma, or the one that exists; None if the layer has neither.
    """
    stated = layer.transform_label if isinstance(layer, Line | Points) else None
    return ", ".join(text for text in (layer.label, stated) if text is not None) or None


def distinct(names: Sequence[str]) -> tuple[str, ...]:
    """Make the names of traces different from each other, so that a name tells one trace.

    Args:
        names (Sequence[str]): The names, e.g. two spectra at the same temperature.

    Returns:
        tuple[str, ...]: The names; one that was there before gets the next free number.

    Examples:
        >>> distinct(["300 K", "310 K", "300 K"])
        ('300 K', '310 K', '300 K (2)')
    """
    found: dict[str, None] = {}
    for name in names:
        tries = (name if k == 1 else f"{name} ({k})" for k in itertools.count(1))
        found[next(text for text in tries if text not in found)] = None
    return tuple(found)


def _area(spec: FigureSpec, panel: Panel) -> tuple[float, float]:
    """Give the size of the plot area of a panel, as the notebook widget lays it out.

    Args:
        spec (FigureSpec): The figure.
        panel (Panel): The panel.

    Returns:
        tuple[float, float]: Width and height in points, at least one line height each.
    """
    font = spec.font_size_pt
    width = spec.width_mm / _PT_MM / spec.cols
    height = spec.height_mm / _PT_MM * spec.row_ratios[panel.row] / sum(spec.row_ratios)
    return (
        max(font, width - (_MARGIN_EM["left"] + _MARGIN_EM["right"]) * font),
        max(font, height - (_MARGIN_EM["top"] + _MARGIN_EM["bottom"]) * font),
    )


def _on_page(values: npt.ArrayLike, axis: AxisSpec, length: float) -> Vector:
    """Give the place of values on the page.

    Args:
        values (npt.ArrayLike): Values of the axis.
        axis (AxisSpec): The axis.
        length (float): Its length in points.

    Returns:
        Vector: Distances from the lower end in points. What lies further out than one axis
            length is put there, so an outlier does not become an endless line.
    """
    at = np.asarray(values, dtype=np.float64)
    if axis.scale == "log":
        low, high = np.log10([axis.lo, axis.hi])
        share = (np.log10(np.maximum(at, np.finfo(np.float64).tiny)) - low) / (high - low)
    else:
        share = place(at, *page_knots(axis))
    return np.clip(share, -1.0, 2.0) * length


def _value_at(position: float, axis: AxisSpec, length: float) -> float:
    """Give the value of an axis at a place of the page, the inverse of `_on_page`.

    Args:
        position (float): Distance from the lower end in points.
        axis (AxisSpec): The axis.
        length (float): Its length in points.

    Returns:
        float: The value.
    """
    share = position / length
    if axis.scale == "log":
        low, high = np.log10([axis.lo, axis.hi])
        return float(10.0 ** (low + share * (high - low)))
    knots, places = page_knots(axis)
    return float(place(share, places, knots))


def _dense(rows: Vector, step: float) -> Vector:
    """Add rows to a polyline until neighbours are close to each other.

    Args:
        rows (Vector): One row per vertex, its columns in points.
        step (float): Largest change of a column from row to row.

    Returns:
        Vector: The rows, with evenly spaced ones between them.
    """
    moves = np.diff(rows, axis=0)
    parts = np.maximum(1, np.ceil(np.abs(moves).max(axis=1) / step)).astype(np.intp)
    start = np.repeat(np.arange(parts.size), parts)
    inner = np.arange(start.size) - np.repeat(np.cumsum(parts) - parts, parts)
    return np.vstack([rows[start] + moves[start] * (inner / parts[start])[:, None], rows[-1:]])


def _pieces(spec: FigureSpec, panel: Panel, layer: Series) -> Vector:
    """Cut a layer into small boxes on the page.

    Args:
        spec (FigureSpec): The figure.
        panel (Panel): The panel.
        layer (Series): The layer.

    Returns:
        Vector: One row per piece: left, right, lower and upper edge in points. A line becomes
            points at most `_CELL_EM` apart, a marker the height of it and its error bar, a band
            its columns.
    """
    width, height = _area(spec, panel)
    step = _CELL_EM * spec.font_size_pt

    def across(values: npt.ArrayLike) -> Vector:
        """Give the horizontal places.

        Args:
            values (npt.ArrayLike): Abscissa values.

        Returns:
            Vector: Points from the left edge.
        """
        return _on_page(values, panel.x, width)

    def up(values: npt.ArrayLike) -> Vector:
        """Give the vertical places.

        Args:
            values (npt.ArrayLike): Values as drawn.

        Returns:
            Vector: Points from the lower edge.
        """
        return _on_page(values, panel.y, height)

    match layer:
        case Rect():
            return np.column_stack([across(layer.x0), across(layer.x1), up(layer.y0), up(layer.y1)])
        case Band():
            rows = _dense(
                np.column_stack([across(layer.x), up(layer.y_low), up(layer.y_high)]), step
            )
            return rows[:, [0, 0, 1, 2]]
        case Points():
            centre = np.asarray(drawn_y(layer))
            half = abs(layer.scale) * np.asarray(layer.y_err or (0.0,) * centre.size)
            x, radius = across(layer.x), layer.size / 2.0
            return np.column_stack([x, x, up(centre - half) - radius, up(centre + half) + radius])
        case Path():
            close = slice(0, 1 if layer.closed else 0)
            x, y = (*layer.x, *layer.x[close]), (*layer.y, *layer.y[close])
            return _dense(np.column_stack([across(x), up(y)]), step)[:, [0, 0, 1, 1]]
        case _:
            rows = _dense(np.column_stack([across(layer.x), up(drawn_y(layer))]), step)
            return rows[:, [0, 0, 1, 1]]


def _text_width(text: str, font: float) -> float:
    """Estimate the width of a text.

    Args:
        text (str): The text.
        font (float): Font size in points.

    Returns:
        float: Points.
    """
    return len(text) * _CHAR_EM * font


def _text_box(spec: FigureSpec, panel: Panel, text: Text) -> Box:
    """Estimate where a text layer stands on the page.

    Args:
        spec (FigureSpec): The figure.
        panel (Panel): The panel.
        text (Text): The layer.

    Returns:
        Box: Its box.
    """
    width, height = _area(spec, panel)
    font = spec.font_size_pt
    wide = _text_width(text.text, font)
    x = float(_on_page(text.x, panel.x, width))
    base = float(_on_page(text.y, panel.y, height))
    left = x - {"left": 0.0, "center": 0.5, "right": 1.0}[text.anchor] * wide
    return left, left + wide, base - _DESCENT_EM * font, base + _ASCENT_EM * font


def _runs_at(pieces: Vector, box: Box, reach: float) -> bool:
    """Say whether a trace comes close to a text.

    Args:
        pieces (Vector): The trace, from `_pieces`.
        box (Box): The box of the text.
        reach (float): How close is close, in points.

    Returns:
        bool: True if a piece touches the box widened by ``reach`` on every side.
    """
    left, right, low, high = box
    return bool(
        np.any(
            (pieces[:, 1] >= left - reach)
            & (pieces[:, 0] <= right + reach)
            & (pieces[:, 3] >= low - reach)
            & (pieces[:, 2] <= high + reach)
        )
    )


def names_at(spec: FigureSpec, panel: Panel, layer: Series) -> frozenset[str]:
    """Find the names written at a trace.

    A text counts when the trace runs within `REACH_EM` of it and it belongs to the trace: it
    repeats the legend text, or it has the colour of the trace.

    Args:
        spec (FigureSpec): The figure.
        panel (Panel): The panel of the layer.
        layer (Series): The trace.

    Returns:
        frozenset[str]: The texts; empty if there is none.
    """
    repeated = {layer.label, legend_text(layer)}
    texts = [
        text
        for text in panel.layers
        if isinstance(text, Text) and (text.text in repeated or text.color == layer.color)
    ]
    if not texts:
        return frozenset()
    pieces = _pieces(spec, panel, layer)
    reach = REACH_EM * spec.font_size_pt
    return frozenset(
        text.text for text in texts if _runs_at(pieces, _text_box(spec, panel, text), reach)
    )


def _note_height(low: float, box: Box, taken: Sequence[Box], top: float, line: float) -> float:
    """Move a note up, line by line, until it covers no note written before it.

    Args:
        low (float): The wanted base line, in points from the lower edge of the plot area.
        box (Box): The box of the note at that base line.
        taken (Sequence[Box]): The boxes of the notes written before.
        top (float): The highest base line that keeps the note inside.
        line (float): The height of one line in points.

    Returns:
        float: The base line to use; ``top`` if there is no free one below it.
    """
    left, right, bottom, upper = box
    base = low
    while base < top and any(
        left < other_right
        and right > other_left
        and bottom + base - low < other_upper
        and upper + base - low > other_bottom
        for other_left, other_right, other_bottom, other_upper in taken
    ):
        base = min(base + line, top)
    return base


def keep_notes_inside(spec: FigureSpec, number: int, at_floor: frozenset[int]) -> FigureSpec:
    """Keep the texts of a panel inside its plot area and off each other.

    A text stays at its abscissa and turns to the other side of it when it would run out to the
    right; only a text that fits on neither side is moved along the axis. A text wider than the
    plot area is centred and still runs out.

    Args:
        spec (FigureSpec): The figure.
        number (int): Index of the panel.
        at_floor (frozenset[int]): Which texts, counted from 0 in layer order, mark a place on the
            x axis that has no value; they stand at the bottom of the plot area.

    Returns:
        FigureSpec: The figure with the anchor and place of its texts adjusted.
    """
    panel = spec.panels[number]
    font = spec.font_size_pt
    width, height = _area(spec, panel)
    edge = _EDGE_EM * font
    lowest = _DESCENT_EM * font
    highest = height - _ASCENT_EM * font
    taken: list[Box] = []
    layers = list(panel.layers)
    texts = ((k, layer) for k, layer in enumerate(layers) if isinstance(layer, Text))
    for count, (index, text) in enumerate(texts):
        wide = _text_width(text.text, font)
        at = float(_on_page(text.x, panel.x, width))
        x, y = text.x, text.y
        if at + wide <= width - edge:
            anchor = "left"
        elif at - wide >= edge:
            anchor = "right"
        else:
            anchor = "center"
            half = wide / 2.0 + edge
            middle = width / 2.0 if 2.0 * half > width else min(max(at, half), width - half)
            if middle != at:
                x = _value_at(middle, panel.x, width)
        given = float(_on_page(text.y, panel.y, height))
        wanted = lowest + edge if count in at_floor else min(max(given, lowest), highest)
        tried = _value_at(wanted, panel.y, height)
        box = _text_box(spec, panel, text.model_copy(update={"anchor": anchor, "x": x, "y": tried}))
        base = _note_height(wanted, box, taken, highest, (_ASCENT_EM + _DESCENT_EM) * font + edge)
        if base != given:
            y = _value_at(base, panel.y, height)
        placed = text.model_copy(update={"anchor": anchor, "x": x, "y": y})
        taken.append(_text_box(spec, panel, placed))
        layers[index] = placed
    panels = list(spec.panels)
    panels[number] = panel.model_copy(update={"layers": tuple(layers)})
    return spec.model_copy(update={"panels": tuple(panels)})


def _crowd(pieces: Vector, size: tuple[float, float], cell: float) -> Vector:
    """Count the pieces of the traces over the page, summed from the lower left corner.

    Args:
        pieces (Vector): The pieces.
        size (tuple[float, float]): Width and height of the plot area in points.
        cell (float): Side of a cell in points.

    Returns:
        Vector: Summed-area table: entry ``(i, j)`` counts the cells left of ``i`` and below
            ``j`` that a piece covers, one count per piece.
    """
    nx, ny = (int(np.ceil(length / cell)) for length in size)
    seen = pieces[(pieces[:, 0] >= 0.0) & (pieces[:, 0] <= size[0])]
    column = np.minimum(seen[:, 0] // cell, nx - 1).astype(np.intp)
    low, high = (np.clip(seen[:, k] // cell, -1, ny).astype(np.intp) for k in (2, 3))
    inside = (high >= 0) & (low < ny)
    marks = np.zeros((nx, ny + 1))
    np.add.at(marks, (column[inside], np.maximum(low[inside], 0)), 1.0)
    np.add.at(marks, (column[inside], np.minimum(high[inside] + 1, ny)), -1.0)
    covered = np.cumsum(marks, axis=1)[:, :ny]
    return np.pad(covered.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))


def _count(table: Vector, boxes: npt.ArrayLike, cell: float) -> Vector:
    """Count what lies in boxes.

    Args:
        table (Vector): The table of `_crowd`.
        boxes (npt.ArrayLike): One box, or one per row.
        cell (float): Side of a cell in points.

    Returns:
        Vector: Number of covered cells of each box, once per piece.
    """
    nx, ny = (size - 1 for size in table.shape)
    left, right, low, high = np.floor(np.asarray(boxes, dtype=np.float64).T / cell).astype(np.intp)
    left, right = np.clip(left, 0, nx), np.clip(right + 1, 0, nx)
    low, high = np.clip(low, 0, ny), np.clip(high + 1, 0, ny)
    return np.asarray(table[right, high] - table[left, high] - table[right, low] + table[left, low])


def _landmark(own: Vector, others: Vector, cell: float) -> tuple[float, float]:
    """Find the point a reader knows a trace by: the highest where it runs alone.

    Args:
        own (Vector): The pieces of the trace.
        others (Vector): Table of the other traces.
        cell (float): Side of a cell in points.

    Returns:
        tuple[float, float]: Its place; the highest point of all if the trace is nowhere alone.
    """
    around = own + _ALONE * cell * np.array([-1.0, 1.0, -1.0, 1.0])
    alone = own[_count(others, around, cell) == 0.0]
    seen = alone if alone.size else own
    top = int(np.argmax(seen[:, 3]))
    return float(seen[top, 0]), float(seen[top, 3])


def _wider(boxes: Vector, by: float) -> Vector:
    """Make boxes wider and higher.

    Args:
        boxes (Vector): One box per row.
        by (float): How much at each edge, in points.

    Returns:
        Vector: The larger boxes.
    """
    return boxes + by * np.array([-1.0, 1.0, -1.0, 1.0])


def _clear_of(boxes: Vector, taken: Sequence[Vector], font: float) -> npt.NDArray[np.bool_]:
    """Say which places keep their distance from the names that are already written.

    The gap beside a name is wide, because matplotlib gives the plot area less width than the
    estimate when a colour bar stands next to it.

    Args:
        boxes (Vector): One place per row.
        taken (Sequence[Vector]): The boxes of the names.
        font (float): Font size in points.

    Returns:
        npt.NDArray[np.bool_]: One entry per place.
    """
    clear = np.ones(len(boxes), dtype=np.bool_)
    beside, above = font, _CELL_EM * font
    for left, right, low, high in taken:
        clear &= (
            (boxes[:, 0] >= right + beside)
            | (boxes[:, 1] <= left - beside)
            | (boxes[:, 2] >= high + above)
            | (boxes[:, 3] <= low - above)
        )
    return clear


def _distance(boxes: Vector, pieces: Vector) -> Vector:
    """Give the distance of each place to the nearest piece of some traces.

    Args:
        boxes (Vector): One place per row.
        pieces (Vector): The pieces, from `_pieces`.

    Returns:
        Vector: One distance in points per place, 0 where they touch; infinity without a piece.
    """
    if not len(pieces):
        return np.full(len(boxes), np.inf)
    left, right, low, high = (pieces[:, k] for k in range(4))
    across = np.maximum(left - boxes[:, 1:2], boxes[:, 0:1] - right)
    up = np.maximum(low - boxes[:, 3:4], boxes[:, 2:3] - high)
    return np.asarray(np.hypot(np.maximum(across, 0.0), np.maximum(up, 0.0)).min(axis=1))


def _clearly_at(
    boxes: Vector, own: Vector, parts: Mapping[int, Vector], layers: Sequence[int], cell: float
) -> npt.NDArray[np.bool_]:
    """Say which places are clearly at one trace.

    Args:
        boxes (Vector): One place per row.
        own (Vector): The pieces of the trace.
        parts (Mapping[int, Vector]): The pieces of every trace of the panel by layer index.
        layers (Sequence[int]): The layers of the trace itself.
        cell (float): Side of a cell in points, the least distance another trace must keep.

    Returns:
        npt.NDArray[np.bool_]: True where every other trace is at least `_CLEARLY` times as far
            off as the trace itself.
    """
    rest = [piece for k, piece in parts.items() if k not in layers]
    nearest_other = _distance(boxes, np.vstack(rest or [np.empty((0, 4))]))
    return np.asarray(nearest_other >= np.maximum(_CLEARLY * _distance(boxes, own), cell))


def _look(trace: Line | Points) -> tuple[str, str, str]:
    """Give what a reader sees of a trace beside its course.

    Args:
        trace (Line | Points): The trace.

    Returns:
        tuple[str, str, str]: Its kind, its dash or marker and its colour.
    """
    return trace.kind, trace.dash if isinstance(trace, Line) else trace.marker, trace.color


def _mistaken(
    boxes: Vector,
    parts: Mapping[int, Vector],
    traces: Mapping[int, Line | Points],
    layers: Sequence[int],
    reach: float,
) -> npt.NDArray[np.bool_]:
    """Say at which places a name would also stand at a trace that looks the same.

    With more traces than colours and dashes together, some look alike. `names_at` then gives a
    name to each of them that runs within its reach.

    Args:
        boxes (Vector): One place per row.
        parts (Mapping[int, Vector]): The pieces of every trace of the panel by layer index.
        traces (Mapping[int, Line | Points]): The traces themselves.
        layers (Sequence[int]): The layers of the trace the name is for.
        reach (float): How close is close, in points.

    Returns:
        npt.NDArray[np.bool_]: One entry per place.
    """
    looks = {_look(traces[k]) for k in layers}
    found = np.zeros(len(boxes), dtype=np.bool_)
    for twin in (k for k, one in traces.items() if k not in layers and _look(one) in looks):
        left, right, low, high = (parts[twin][:, k] for k in range(4))
        beside = np.maximum(left - boxes[:, 1:2], boxes[:, 0:1] - right) <= reach
        level = np.maximum(low - boxes[:, 3:4], boxes[:, 2:3] - high) <= reach
        found |= (beside & level).any(axis=1)
    return found


def _places(own: Vector, wide: float, size: tuple[float, float], font: float) -> Vector:
    """List the places right above and right below a trace where a text fits into the panel.

    Args:
        own (Vector): The pieces of the trace.
        wide (float): Width of the text in points.
        size (tuple[float, float]): Width and height of the plot area in points.
        font (float): Font size in points.

    Returns:
        Vector: One row per place: its box, and 1 if it is below the trace, else 0. There is no
            row if the text fits nowhere.
    """
    edge = wide / 2.0 + _EDGE_EM * font
    if 2.0 * edge > size[0]:
        return np.empty((0, 5))
    tall = (_ASCENT_EM + _DESCENT_EM) * font
    centres = np.linspace(edge, size[0] - edge, _CANDIDATES)
    top = np.clip(own[np.argmax(own[:, 3]), 0], centres[0], centres[-1])
    rows: list[tuple[float, float, float, float, float]] = []
    for centre in np.append(centres, top).tolist():
        near = own[np.abs(own[:, 0] - centre) <= wide / 2.0]
        if not near.size:
            continue
        above, below = float(near[:, 3].max()), float(near[:, 2].min()) - tall
        for gap in _GAPS_EM:
            for low, under in ((above + gap * font, 0.0), (below - gap * font, 1.0)):
                rows.append((centre - wide / 2.0, centre + wide / 2.0, low, low + tall, under))
    places = np.array(rows).reshape(-1, 5)
    return places[(places[:, 2] >= 0.0) & (places[:, 3] <= size[1])]


def _name_panel(
    spec: FigureSpec, number: int, names: Sequence[SeriesName], spot: Spot
) -> tuple[int, Panel]:
    """Write the names at the traces of one panel.

    Each name goes to the place with the least cost: covering another trace or almost
    touching it costs most, then what the name covers of its own trace, then another trace close
    by and the distance to `Spot`. For the right end a place above the trace goes before any
    place below it, where the next trace runs. For the peak the name of the trace with the largest
    range goes first. For a component a place where every other trace is at least `_CLEARLY` times
    as far off as its own, measured between the boxes, goes before all others; such a place is not
    counted as covering or crowding another trace. A place that is also at a trace of the same
    look comes last of all. No name touches another name.

    Args:
        spec (FigureSpec): The figure.
        number (int): Index of the panel.
        names (Sequence[SeriesName]): The names, at least one, all different.
        spot (Spot): Where a name goes among equally free places.

    Returns:
        tuple[int, Panel]: How many names cover another trace or can be read as the name of
            one, and the panel with one `Text` per
            name, in the given order, behind the last named layer.

    Raises:
        FigureBuildError: If a name has no free place.
    """
    panel = spec.panels[number]
    font, size = spec.font_size_pt, _area(spec, panel)
    cell, reach = _CELL_EM * font, REACH_EM * font
    traces = {k: layer for k, layer in enumerate(panel.layers) if isinstance(layer, Line | Points)}
    parts = {k: _pieces(spec, panel, layer) for k, layer in traces.items()}
    everything = _crowd(np.vstack(list(parts.values())), size, cell)
    order = list(names)
    if spot != "end":
        order.sort(key=lambda entry: -max(float(np.ptp(parts[k][:, 3])) for k in entry.layers))
    texts: dict[str, Text] = {}
    taken: list[Vector] = []
    covering = 0
    for entry in order:
        own = np.vstack([parts[k] for k in entry.layers])
        places = _places(own, _text_width(entry.name, font), size, font)
        places = places[_clear_of(places, taken, font)]
        for kind in {traces[k].kind for k in entry.layers}:
            same = np.vstack([parts[k] for k in entry.layers if traces[k].kind == kind])
            near = _wider(places[:, :4], _SAFE * reach)
            places = places[_count(_crowd(same, size, cell), near, cell) > 0.0]
        if not len(places):
            problem = f"no free place in panel {number} for the name {entry.name!r} of a trace"
            raise FigureBuildError(
                problem, "draw fewer traces, shorten their names or take a larger target"
            )
        boxes, below = places[:, :4], places[:, 4]
        mine = _crowd(own, size, cell)
        others = everything - mine
        covered = _count(others, _wider(boxes, _CELL_EM * font), cell)
        under = _count(everything, boxes, cell)
        clear = (spot == "component") & _clearly_at(boxes, own, parts, entry.layers, cell)
        # The counts are by cell; a place measured as clear covers no other trace.
        covered = np.where(clear, 0.0, covered)
        under = np.where(clear, _count(mine, boxes, cell), under)
        cost = _OWN * under + covered
        cost += _CROWDED * (~clear & (_count(others, _wider(boxes, reach), cell) > 0.0))
        cost += _COVERS * (covered > 0.0)
        cost += _MISTAKEN * (mistaken := _mistaken(boxes, parts, traces, entry.layers, reach))
        centre = boxes[:, 0:2].mean(axis=1) / size[0]
        if spot != "end":
            top = _landmark(own, others, cell)
            middle = boxes[:, 2:4].mean(axis=1) / size[1]
            cost += _FAR * (np.abs(centre - top[0] / size[0]) + np.abs(middle - top[1] / size[1]))
            cost += _UNCLEAR * ~clear
        else:
            cost += _ASIDE * (1.0 - centre)
            cost[below > 0.0] += _NEVER * (below == 0.0).any()
        best = int(np.argmin(cost))
        taken.append(boxes[best])
        covering += int(covered[best] > 0.0 or mistaken[best])
        texts[entry.name] = Text(
            x=_value_at(float(centre[best]) * size[0], panel.x, size[0]),
            y=_value_at(float(boxes[best, 2]) + _DESCENT_EM * font, panel.y, size[1]),
            text=entry.name,
            color=traces[entry.layers[0]].color,
            anchor="center",
        )
    behind = 1 + max(index for entry in names for index in entry.layers)
    written = [texts[entry.name] for entry in names]
    layers = (*panel.layers[:behind], *written, *panel.layers[behind:])
    return covering, panel.model_copy(update={"layers": layers})


def _named(
    spec: FigureSpec, names: Mapping[int, Sequence[SeriesName]], spot: Spot
) -> tuple[int, FigureSpec]:
    """Write the names into a resolved figure.

    Args:
        spec (FigureSpec): The figure.
        names (Mapping[int, Sequence[SeriesName]]): The names by panel index, at least one each.
        spot (Spot): Where a name goes among equally free places.

    Returns:
        tuple[int, FigureSpec]: How many names cover another trace, and the figure.
    """
    done = {k: _name_panel(spec, k, entries, spot) for k, entries in names.items()}
    panels = tuple(done[k][1] if k in done else panel for k, panel in enumerate(spec.panels))
    return sum(count for count, _ in done.values()), spec.model_copy(update={"panels": panels})


def build_named(
    draft: FigureDraft,
    names: Mapping[int, Sequence[SeriesName]],
    target: Target = NEUTRAL,
    *,
    spot: Spot = "end",
) -> FigureSpec:
    """Resolve a draft and write names at its traces.

    Args:
        draft (FigureDraft): The figure.
        names (Mapping[int, Sequence[SeriesName]]): The names by panel index; a panel without
            names stays as `build` gives it.
        target (Target): Size, type and palette.
        spot (Spot): Where a name goes among equally free places.

    Returns:
        FigureSpec: The figure of `build` with one `Text` per name: same limits, ticks and
            layers. Its height is the first of `HEIGHTS` at which every name has a place, or a
            larger one up to `CLEAR_UP_TO` if fewer names cover another trace there.

    Raises:
        FigureBuildError: If a name has no free place at any height, or the draft cannot be
            resolved.
    """
    spec = build(draft, target)
    wanted = {k: entries for k, entries in names.items() if len(entries) > 0}
    tried: list[tuple[int, FigureSpec]] = []
    for times in HEIGHTS:
        if tried and (tried[-1][0] == 0 or times > CLEAR_UP_TO):
            break
        higher = spec.model_copy(update={"height_mm": spec.height_mm * times})
        try:
            tried.append(_named(higher, wanted, spot))
        except FigureBuildError:
            if times == HEIGHTS[-1]:
                raise
    return min(tried, key=operator.itemgetter(0))[1]
