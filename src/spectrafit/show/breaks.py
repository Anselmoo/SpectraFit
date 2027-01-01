"""What an axis with breaks looks like on the page.

An `AxisSpec` may leave out ranges of its values. `page_knots` and `place` say where a value of
such an axis sits, and `visible_layers` takes out of the layers what lies in a break. The
matplotlib renderer calls them; ``plotlib/src/axis.ts`` and ``plotlib/src/breaks.ts`` hold the
same rules for the notebook widget, and the tests of both use the same axis and the same places.

What lies in a break is taken out and not only clipped: a break is narrow on the page, so the
markers and steep lines of the values left out would spill over its edges and look like data.
"""

import itertools
import math
from collections.abc import Sequence
from typing import Final

import numpy as np
import numpy.typing as npt

from spectrafit.show.spec import (
    AxisSpec,
    Band,
    Layer,
    Line,
    Panel,
    Path,
    Points,
    Raster,
    Rect,
    Rule,
    drawn_y,
)

BREAK_GAP: Final = 0.02
"""Part of the axis length an `AxisBreak` keeps on the page, whatever range it leaves out.

``plotlib/src/axis.ts`` holds the same number."""


def page_knots(axis: AxisSpec) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Give the corner points of the map from the values of an axis to its page.

    A break keeps `BREAK_GAP` of the axis length; the values that are left share the rest with
    one scale, so equal distances in the data stay equal on the page in every part.

    Args:
        axis (AxisSpec): The axis; linear when it has breaks.

    Returns:
        tuple[tuple[float, ...], tuple[float, ...]]: The limits and the ends of the breaks from
            low to high, and the place of each as a fraction of the axis length, 0 to 1. Without
            a break these are the two limits at 0 and 1.
    """
    edges = [end for cut in axis.breaks for end in (cut.lo, cut.hi)]
    knots = (axis.lo, *edges, axis.hi)
    widths = [high - low for low, high in zip(knots[::2], knots[1::2], strict=True)]
    share = (1.0 - BREAK_GAP * len(axis.breaks)) / math.fsum(widths)
    places: list[float] = [0.0]
    for width in widths:
        start = places[-1]
        places += [start + share * width, start + share * width + BREAK_GAP]
    places[-2:] = [1.0]
    return knots, tuple(places)


def place(
    values: npt.ArrayLike, source: tuple[float, ...], target: tuple[float, ...]
) -> npt.NDArray[np.float64]:
    """Map values through a rising, piecewise linear function given by its corner points.

    Args:
        values (npt.ArrayLike): The values.
        source (tuple[float, ...]): Corner points, at least two, strictly increasing.
        target (tuple[float, ...]): Value of the function at each. Swapping ``source`` and
            ``target`` gives the inverse.

    Returns:
        npt.NDArray[np.float64]: The mapped values. Beyond the first and last corner the outer
            pieces go on, so a point outside the limits is never drawn on the edge.
    """
    at = np.asarray(values, dtype=np.float64)
    x, y = np.asarray(source), np.asarray(target)
    slope = np.diff(y) / np.diff(x)
    below = np.minimum(at - x[0], 0.0) * slope[0]
    above = np.maximum(at - x[-1], 0.0) * slope[-1]
    return np.asarray(np.interp(at, x, y) + below + above)


def _cut_of(value: float, axis: AxisSpec) -> int:
    """Find the break a value lies in.

    Args:
        value (float): A value of the axis.
        axis (AxisSpec): The axis.

    Returns:
        int: Index of the break with ``lo < value < hi``, or -1; the ends of a break are shown.
    """
    return next((k for k, cut in enumerate(axis.breaks) if cut.lo < value < cut.hi), -1)


def _shown(panel: Panel, x: Sequence[float], y: Sequence[float]) -> list[bool]:
    """Say for each point whether no break hides it.

    Args:
        panel (Panel): The panel.
        x (Sequence[float]): Abscissa values.
        y (Sequence[float]): Values as drawn.

    Returns:
        list[bool]: One entry per point.
    """
    return [_cut_of(a, panel.x) == _cut_of(b, panel.y) == -1 for a, b in zip(x, y, strict=True)]


def _within(axis: AxisSpec, one: float, other: float) -> bool:
    """Say whether a break holds a whole range of values, its ends included.

    Args:
        axis (AxisSpec): The axis.
        one (float): One end of the range.
        other (float): The other end.

    Returns:
        bool: True if nothing of the range between the two is shown.
    """
    low, high = min(one, other), max(one, other)
    return any(cut.lo <= low and high <= cut.hi for cut in axis.breaks)


def _line_pieces(panel: Panel, layer: Line) -> list[Layer]:
    """Cut a line at every segment that a break holds from end to end.

    Args:
        panel (Panel): The panel.
        layer (Line): The line.

    Returns:
        list[Layer]: The pieces of two points or more; the first keeps the legend texts.
    """
    points = zip(layer.x, drawn_y(layer), strict=True)
    cuts = [
        k
        for k, ((x0, y0), (x1, y1)) in enumerate(itertools.pairwise(points), 1)
        if _within(panel.x, x0, x1) or _within(panel.y, y0, y1)
    ]
    spans = [
        (start, stop)
        for start, stop in itertools.pairwise((0, *cuts, len(layer.x)))
        if stop - start > 1
    ]
    return [
        layer.model_copy(
            update={
                "x": layer.x[start:stop],
                "y": layer.y[start:stop],
                "label": layer.label if number == 0 else None,
                "transform_label": layer.transform_label if number == 0 else None,
            }
        )
        for number, (start, stop) in enumerate(spans)
    ]


def _points_left(panel: Panel, layer: Points) -> list[Layer]:
    """Drop the points that lie in a break, with their error bars.

    Args:
        panel (Panel): The panel.
        layer (Points): The points.

    Returns:
        list[Layer]: The layer with the other points, or nothing when none is left.
    """
    shown = _shown(panel, layer.x, drawn_y(layer))
    if not any(shown):
        return []
    x_err, y_err = (
        None if errors is None else tuple(itertools.compress(errors, shown))
        for errors in (layer.x_err, layer.y_err)
    )
    return [
        layer.model_copy(
            update={
                "x": tuple(itertools.compress(layer.x, shown)),
                "y": tuple(itertools.compress(layer.y, shown)),
                "x_err": x_err,
                "y_err": y_err,
            }
        )
    ]


def _rects_left(panel: Panel, layer: Rect) -> list[Layer]:
    """Drop the rectangles that lie in a break with their whole width or height.

    Args:
        panel (Panel): The panel.
        layer (Rect): The rectangles.

    Returns:
        list[Layer]: The layer with the other rectangles, or nothing when none is left.
    """
    kept = [
        box
        for box in zip(layer.x0, layer.x1, layer.y0, layer.y1, strict=True)
        if not (_within(panel.x, *box[:2]) or _within(panel.y, *box[2:]))
    ]
    if not kept:
        return []
    x0, x1, y0, y1 = zip(*kept, strict=True)
    return [layer.model_copy(update={"x0": x0, "x1": x1, "y0": y0, "y1": y1})]


def visible_layers(panel: Panel) -> list[list[Layer]]:
    """Give the layers of a panel without what lies in a break.

    Args:
        panel (Panel): The panel.

    Returns:
        list[list[Layer]]: For each layer what is drawn of it, in drawing order; the layer itself
            in a panel without a break. A line comes in pieces that end in the break, points,
            rectangles, rules and texts are dropped when they lie in one. A band and a path stay
            whole: they are closed shapes, which the renderer clips.
    """
    if not (panel.x.breaks or panel.y.breaks):
        return [[layer] for layer in panel.layers]
    left: list[list[Layer]] = []
    for layer in panel.layers:
        match layer:
            case Line():
                left.append(_line_pieces(panel, layer))
            case Points():
                left.append(_points_left(panel, layer))
            case Rect():
                left.append(_rects_left(panel, layer))
            case Rule():
                axis = panel.y if layer.orientation == "horizontal" else panel.x
                left.append([layer] if _cut_of(layer.value, axis) == -1 else [])
            case Band() | Path() | Raster():
                left.append([layer])
            case _:
                left.append([layer] if _shown(panel, [layer.x], [layer.y])[0] else [])
    return left
