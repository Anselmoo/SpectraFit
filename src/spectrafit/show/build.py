"""Resolve a `FigureDraft` and a `Target` into a `FigureSpec`.

`build` is where every number a renderer would otherwise have to compute is computed, once:

- Log-axis zero guard: a value at or below zero on a log axis raises
  `FigureBuildError` naming the layer and the axis. Nothing is dropped, and no spec exists
  afterwards. Error-bar ends count: a bar that would reach zero cannot be drawn on a log axis.
- Limits: the explicit limits of the draft, else the range of everything the panel draws
  (error bars included) with a 5 % margin; a log axis takes whole decades. A panel whose x
  limits are explicit is a cropped view: its y limits, when not explicit, come from what lies
  inside that x window only, so a huge peak outside it cannot flatten the view. A window that holds
  nothing falls back to everything the panel draws.
- Ticks: a 1-2-5 "nice numbers" rule, as many as fit the panel's physical length (one per
  20 mm, 3 to 8), every tick inside the limits. Labels share one number of decimals on a
  linear axis, or scientific notation with one mantissa length when a decimal form would need
  more than four decimals or reach 1e6.
- M4 decimation: a `Line` above 20 000 points is reduced to the first, last,
  minimum and maximum point of each pixel column at twice the CSS width of its panel
  (``CSS px = mm / 25.4 * 96``). If the lines of a panel still hold more than 100 000 points
  in total, every line is reduced. LTTB is never used. The decimated points are the spec's
  data and ``n_source`` records the original count.
- Raster colour limits: quantiles become ``vmin`` and ``vmax`` numbers. A ``log`` norm needs
  every value above zero; a grid with a value at or below zero is refused, never masked.
- Secondary axis: its ticks are 1-2-5 values of the *shown* quantity, placed at the primary position
  ``f^-1(value)``, so each label equals ``f(position)``. Labels that would touch, by a conservative
  width estimate, are dropped left to right until none overlap. A reciprocal transform needs
  positive primary limits; a secondary axis on a log axis is refused.
- Axis breaks: each part of a broken axis gets its own 1-2-5 ticks, and a tick
  whose label would touch the one before is dropped. M4 columns are columns of the page, so the
  parts that are left keep the detail they show.
- Colours: a layer without one takes the target's palette in order, panel by panel.

Same draft and target give the same spec and so the same `figure_digest`.
"""

import itertools
import math
from collections.abc import Iterator, Sequence
from decimal import Decimal
from typing import Final, assert_never

import numpy as np
import numpy.typing as npt

from spectrafit.errors import SpectraFitError
from spectrafit.prep.mask import XRange
from spectrafit.show.breaks import page_knots, place
from spectrafit.show.draft import (
    NEUTRAL,
    AxisDraft,
    BandDraft,
    Explicit,
    FigureDraft,
    LayerDraft,
    LineDraft,
    PanelDraft,
    PathDraft,
    PointsDraft,
    Quantiles,
    RasterDraft,
    RectDraft,
    RuleDraft,
    SecondaryDraft,
    Target,
    TextDraft,
)
from spectrafit.show.palette import REFERENCE
from spectrafit.show.spec import (
    AxisSpec,
    Band,
    FigureSpec,
    Hex,
    Layer,
    Line,
    Panel,
    Path,
    Points,
    Raster,
    Reciprocal,
    Rect,
    Rule,
    SecondaryAxis,
    Text,
    break_problem,
)

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

type Reach = tuple[Vector, Vector]
"""Every x and every y value a layer puts on its axes, as drawn."""

type Tick = tuple[int, int]
"""A tick as ``(n, e)``: the value ``n * 10**e`` with an integer ``n``."""

TRACE_LIMIT: Final = 20_000
"""A line with more points than this is M4-decimated."""

VIEW_LIMIT: Final = 100_000
"""Most line points a panel keeps before every line is decimated."""

SPAN_ALPHA: Final = 0.2
"""Opacity of a marked range, light enough to see the data through it."""

_CSS_PX_PER_MM: Final = 96.0 / 25.4
_MARGIN: Final = 0.05
_MM_PER_TICK: Final = 20.0
_MIN_TICKS: Final = 3
_MAX_TICKS: Final = 8
_SCI_DECIMALS: Final = 4
_SCI_MAGNITUDE: Final = 1e6
_STEPS: Final = (1, 2, 5)
_LADDER_TRIES: Final = 6
_QUANTILE_PAD: Final = 0.5
_CHAR_EM: Final = 0.64
_LABEL_GAP_EM: Final = 0.8
_LINE_EM: Final = 1.0
_AXES_FRACTION: Final = 0.7
_PT_MM: Final = 25.4 / 72.0


class FigureBuildError(SpectraFitError, ValueError):
    """A draft cannot be resolved: a log axis that cannot show a value, an axis with no data."""


def m4_columns(panel_width_mm: float) -> int:
    """Give the number of pixel columns M4 reduces to: twice the CSS width of the panel.

    Args:
        panel_width_mm (float): Physical width of the panel in millimetres.

    Returns:
        int: ``2 * round(panel_width_mm / 25.4 * 96)`` with halves rounded up, at least 2.

    Examples:
        >>> m4_columns(25.4)
        192
    """
    return max(2, 2 * math.floor(panel_width_mm * _CSS_PX_PER_MM + 0.5))


def _value(tick: Tick) -> float:
    """Give the double nearest to ``n * 10**e``, computed from integers.

    Args:
        tick (Tick): The tick as ``(n, e)``.

    Returns:
        float: The value; exact decimal tick values never pick up ``k * 0.1`` rounding noise.
    """
    n, e = tick
    return float(Decimal(n).scaleb(e))


def _significant(n: int) -> int:
    """Count the significant digits of an integer, zero counting as one.

    Args:
        n (int): The integer.

    Returns:
        int: Digits without trailing zeros.
    """
    return len(str(abs(n)).rstrip("0")) or 1


def tick_labels(ticks: Sequence[Tick], *, uniform: bool) -> tuple[str, ...]:
    """Format ticks with one rule: fixed decimals, or scientific for extreme magnitudes.

    Args:
        ticks (Sequence[Tick]): The ticks.
        uniform (bool): True gives every label the same number of decimals (a linear axis);
            False gives each label only the decimals it needs (decades of a log axis).

    Returns:
        tuple[str, ...]: One label per tick.

    Examples:
        >>> tick_labels([(0, -1), (5, -1), (10, -1)], uniform=True)
        ('0.0', '0.5', '1.0')
    """
    values = [_value(tick) for tick in ticks]
    deepest = min((e for _, e in ticks), default=0)
    biggest = max((abs(v) for v in values), default=0.0)
    if deepest < -_SCI_DECIMALS or biggest >= _SCI_MAGNITUDE:
        mantissa = max(_significant(n) for n, _ in ticks) - 1
        return tuple(f"{v:.{mantissa}e}" for v in values)
    return tuple(
        f"{v:.{max(0, -deepest if uniform else -e)}f}"
        for v, (_, e) in zip(values, ticks, strict=True)
    )


def _ladder(index: int) -> Tick:
    """Give the 1-2-5 step of a ladder position: 1, 2, 5, 10, 20, 50, ... as ``(m, e)``.

    Args:
        index (int): Position; 0 is 1, 1 is 2, 2 is 5, 3 is 10.

    Returns:
        Tick: The step ``m * 10**e``.
    """
    e, r = divmod(index, 3)
    return _STEPS[r], e


def _linear_ticks(lo: float, hi: float, count: int) -> tuple[Tick, ...]:
    """Choose 1-2-5 ticks inside ``[lo, hi]``, about ``count`` of them.

    The step is the smallest 1-2-5 step at least ``(hi - lo) / (count - 1)``; if fewer than
    two ticks fall inside, smaller steps are tried.

    Args:
        lo (float): Lower limit.
        hi (float): Upper limit, above ``lo``.
        count (int): Wanted number of ticks, at least 2.

    Returns:
        tuple[Tick, ...]: Increasing ticks inside the limits; possibly fewer than two for a
            range too narrow for its magnitude.
    """
    raw = hi / (count - 1) - lo / (count - 1)
    if not 0.0 < raw < math.inf:
        return ()
    index = 3 * math.floor(math.log10(raw))
    while _value(_ladder(index)) < raw:
        index += 1
    best: tuple[Tick, ...] = ()
    for attempt in range(_LADDER_TRIES):  # pragma: no branch  a finer step always holds two ticks
        m, e = _ladder(index - attempt)
        step = _value((m, e))
        kmin, kmax = math.ceil(lo / step) - 1, math.floor(hi / step) + 1
        best = tuple(tick for k in range(kmin, kmax + 1) if lo <= _value(tick := (k * m, e)) <= hi)
        if len(best) >= 2:  # noqa: PLR2004  # two ticks are the least an axis can show
            break
    return best


def _log_ticks(lo: float, hi: float, count: int) -> tuple[Tick, ...]:
    """Choose ticks of a log axis: every decade, thinned to about ``count``.

    With fewer than two decades inside the limits, the 1-2-5 values of each decade are used.

    Args:
        lo (float): Lower limit, positive.
        hi (float): Upper limit, above ``lo``.
        count (int): Wanted number of ticks.

    Returns:
        tuple[Tick, ...]: Increasing ticks inside the limits.
    """
    first = math.floor(math.log10(lo)) - 1
    last = math.ceil(math.log10(hi)) + 1
    decades = tuple((1, k) for k in range(first, last + 1) if lo <= _value((1, k)) <= hi)
    if len(decades) >= 2:  # noqa: PLR2004  # two ticks are the least an axis can show
        return decades[:: math.ceil(len(decades) / count)]
    return tuple(
        tick for k in range(first, last + 1) for m in _STEPS if lo <= _value(tick := (m, k)) <= hi
    )


def _tick_count(length_mm: float) -> int:
    """Give the number of ticks an axis of a physical length can carry.

    Args:
        length_mm (float): Length of the axis in millimetres.

    Returns:
        int: One tick per 20 mm, at least 3 and at most 8.
    """
    return min(_MAX_TICKS, max(_MIN_TICKS, math.floor(length_mm / _MM_PER_TICK + 0.5)))


def _limits(draft: AxisDraft, values: Vector, where: str) -> tuple[float, float]:
    """Resolve the limits of one axis.

    Args:
        draft (AxisDraft): The axis request.
        values (Vector): Everything drawn on the axis; positive on a log axis.
        where (str): The axis named for an error, e.g. ``"panel 0, x axis"``.

    Returns:
        tuple[float, float]: The explicit limits, else the data range plus margin, or whole
            decades on a log axis.

    Raises:
        FigureBuildError: If explicit log limits are not positive, no layer puts a value on
            the axis, or the values are so large that a margin overflows.
    """
    log = draft.scale == "log"
    if draft.limits is not None:
        if log and draft.limits[0] <= 0.0:
            problem = f"{where} is logarithmic but its lower limit is {draft.limits[0]:g}"
            raise FigureBuildError(problem, "give a positive lower limit or use a linear axis")
        return draft.limits
    if values.size == 0:
        problem = f"{where} has no layer that puts a value on it"
        raise FigureBuildError(problem, "add a layer with data on this axis or give its limits")
    low, high = float(values.min()), float(values.max())
    if log:
        k_lo, k_hi = math.floor(math.log10(low)), math.ceil(math.log10(high))
        while _value((1, k_lo)) > low:
            k_lo -= 1
        while _value((1, k_hi)) < high:
            k_hi += 1
        return _value((1, k_lo)), _value((1, k_hi if k_hi > k_lo else k_lo + 1))
    pad = _MARGIN * high - _MARGIN * low if high > low else (_MARGIN * abs(low) or 1.0)
    if not (math.isfinite(low - pad) and math.isfinite(high + pad)):
        problem = f"{where} holds values too large to give limits with a margin"
        raise FigureBuildError(problem, "rescale the values or give explicit limits")
    return low - pad, high + pad


def _secondary(  # noqa: PLR0913  # the axis, its limits and length, and the two label facts
    draft: SecondaryDraft,
    primary: tuple[float, float],
    length_mm: float,
    *,
    font_size_pt: float,
    horizontal: bool,
    where: str,
) -> SecondaryAxis:
    """Resolve the ticks and labels of a secondary axis.

    Args:
        draft (SecondaryDraft): The request.
        primary (tuple[float, float]): Limits of the primary axis, ``lo < hi``.
        length_mm (float): Physical length of the primary axis in millimetres.
        font_size_pt (float): Font size of the labels in points.
        horizontal (bool): True for a top axis, whose labels need their width; False for a
            right axis, whose labels need their height.
        where (str): The axis named for an error.

    Returns:
        SecondaryAxis: Ticks at primary positions, labelled with ``f(position)``; at least one.

    Raises:
        FigureBuildError: If a reciprocal transform meets limits at or below zero, or no 1-2-5
            value lies inside the range of the secondary axis.
    """
    transform = draft.transform
    lo, hi = primary
    if isinstance(transform, Reciprocal) and lo <= 0.0:
        problem = f"{where} has a reciprocal secondary axis but its lower limit is {lo:g}"
        raise FigureBuildError(problem, "use limits above zero or an affine transform")
    ends = sorted((transform.forward(lo), transform.forward(hi)))
    nice = _linear_ticks(ends[0], ends[1], _tick_count(length_mm))
    if not nice:
        problem = f"{where} has a secondary range too narrow for its magnitude"
        raise FigureBuildError(problem, "widen the limits of the axis")
    labels = tick_labels(nice, uniform=True)
    placed = sorted(
        (min(max(transform.inverse(_value(tick)), lo), hi), text)
        for tick, text in zip(nice, labels, strict=True)
    )
    mm_per_unit = length_mm * _AXES_FRACTION / (hi - lo)
    kept = _apart(
        [(position * mm_per_unit, text) for position, text in placed],
        font_size_pt=font_size_pt,
        horizontal=horizontal,
    )
    return SecondaryAxis(
        label=draft.label,
        unit=draft.unit,
        transform=transform,
        ticks=tuple(placed[index][0] for index in kept),
        tick_labels=tuple(placed[index][1] for index in kept),
    )


def _apart(
    placed: Sequence[tuple[float, str]], *, font_size_pt: float, horizontal: bool
) -> list[int]:
    """Pick the tick labels that do not touch, going from low to high.

    Args:
        placed (Sequence[tuple[float, str]]): Position of each label in millimetres, rising, and
            its text.
        font_size_pt (float): Font size of the labels in points.
        horizontal (bool): Whether the labels stand side by side, so that their width counts and
            not their height.

    Returns:
        list[int]: Index of each label kept, by a conservative estimate of its width; the first
            is always kept.
    """
    kept: list[int] = []
    for index, (position, text) in enumerate(placed):
        if kept:
            before, previous = placed[kept[-1]]
            extent = (
                (len(text) + len(previous)) * _CHAR_EM / 2 if horizontal else _LINE_EM
            ) + _LABEL_GAP_EM
            if position - before < extent * font_size_pt * _PT_MM:
                continue
        kept.append(index)
    return kept


def _broken_ticks(
    axis: AxisSpec, length_mm: float, *, font_size_pt: float, horizontal: bool
) -> AxisSpec:
    """Give an axis with breaks its ticks: 1-2-5 values of each part, labels apart.

    Args:
        axis (AxisSpec): The axis with its limits and breaks; its ticks are replaced.
        length_mm (float): Its physical length in millimetres.
        font_size_pt (float): Font size of the labels in points.
        horizontal (bool): Whether the axis is horizontal.

    Returns:
        AxisSpec: The axis with ticks in its parts only. Each part gets ticks by its share of the
            length, at least two before the labels that would touch are dropped.
    """
    knots, places = page_knots(axis)
    count = _tick_count(length_mm)
    ticks = [
        tick
        for low, high, start, stop in zip(
            knots[::2], knots[1::2], places[::2], places[1::2], strict=True
        )
        for tick in _linear_ticks(low, high, max(2, math.floor(count * (stop - start) + 0.5)))
    ]
    values = [_value(tick) for tick in ticks]
    labels = tick_labels(ticks, uniform=True)
    page = place(values, knots, places) * length_mm * _AXES_FRACTION
    kept = _apart(
        list(zip(page.tolist(), labels, strict=True)),
        font_size_pt=font_size_pt,
        horizontal=horizontal,
    )
    return axis.model_copy(
        update={
            "ticks": tuple(values[index] for index in kept),
            "tick_labels": tuple(labels[index] for index in kept),
        }
    )


def _axis(  # noqa: PLR0913  # the request, the data, the length and the label facts
    draft: AxisDraft,
    values: Vector,
    length_mm: float,
    where: str,
    *,
    font_size_pt: float,
    horizontal: bool,
) -> AxisSpec:
    """Resolve limits, ticks and tick labels of one axis.

    Args:
        draft (AxisDraft): The axis request.
        values (Vector): Everything drawn on the axis.
        length_mm (float): Physical length of the axis in millimetres.
        where (str): The axis named for an error.
        font_size_pt (float): Font size of the labels in points, for a secondary axis or breaks.
        horizontal (bool): Whether the axis is horizontal.

    Returns:
        AxisSpec: The resolved axis.

    Raises:
        FigureBuildError: If a log axis has no positive data or limits (from ``_limits``), a
            secondary axis is asked for on a log axis, a reciprocal secondary axis meets a
            lower limit at or below zero, its range is too narrow for a tick (from
            ``_secondary``), or the axis cannot have its breaks (`break_problem`).
    """
    lo, hi = _limits(draft, values, where)
    problem = break_problem(
        draft.breaks, (lo, hi), scale=draft.scale, secondary=draft.secondary is not None
    )
    if problem is not None:
        refused = f"{where}: {problem}"
        raise FigureBuildError(refused, "change or remove the break")
    count = _tick_count(length_mm)
    log = draft.scale == "log"
    ticks = _log_ticks(lo, hi, count) if log else _linear_ticks(lo, hi, count)
    second = None
    if draft.secondary is not None:
        if log:
            problem = f"{where} is logarithmic and has a secondary axis"
            raise FigureBuildError(problem, "use a linear axis or drop the secondary axis")
        second = _secondary(
            draft.secondary,
            (lo, hi),
            length_mm,
            font_size_pt=font_size_pt,
            horizontal=horizontal,
            where=where,
        )
    axis = AxisSpec(
        label=draft.label,
        unit=draft.unit,
        scale=draft.scale,
        lo=lo,
        hi=hi,
        ticks=() if draft.breaks else tuple(_value(tick) for tick in ticks),
        tick_labels=() if draft.breaks else tick_labels(ticks, uniform=not log),
        secondary=second,
        breaks=draft.breaks,
    )
    if not draft.breaks:
        return axis
    return _broken_ticks(axis, length_mm, font_size_pt=font_size_pt, horizontal=horizontal)


def _array(values: Sequence[float]) -> Vector:
    """Convert numbers to a float64 vector.

    Args:
        values (Sequence[float]): The numbers.

    Returns:
        Vector: The vector.
    """
    return np.asarray(values, dtype=np.float64)


def _shown(values: Sequence[float], scale: float, offset: float) -> Vector:
    """Apply a display transform.

    Args:
        values (Sequence[float]): Values as measured.
        scale (float): The factor.
        offset (float): The offset.

    Returns:
        Vector: ``scale * values + offset``.
    """
    return scale * _array(values) + offset


def _bars(centre: Vector, half: Sequence[float] | None) -> list[Vector]:
    """Give both ends of error bars around a centre, or nothing without bars.

    Args:
        centre (Vector): Bar centres as drawn.
        half (Sequence[float] | None): Half-lengths as drawn, not negative.

    Returns:
        list[Vector]: The lower and upper ends, or an empty list.
    """
    if half is None:
        return []
    spread = _array(half)
    return [centre - spread, centre + spread]


def _reach(layer: LayerDraft) -> Reach:  # noqa: PLR0911  # one branch per layer kind
    """Collect every x and y value a layer draws, display transform and error bars included.

    Args:
        layer (LayerDraft): The layer draft.

    Returns:
        Reach: The x values and the y values.
    """
    empty = np.empty(0)
    match layer:
        case LineDraft(x=x, y=y, scale=scale, offset=offset):
            return _array(x), _shown(y, scale, offset)
        case PointsDraft(x=x, y=y, x_err=x_err, y_err=y_err, scale=scale, offset=offset):
            shown = _shown(y, scale, offset)
            half_y = None if y_err is None else [abs(scale) * e for e in y_err]
            return (
                np.concatenate([_array(x), *_bars(_array(x), x_err)]),
                np.concatenate([shown, *_bars(shown, half_y)]),
            )
        case BandDraft(x=x, y_low=low, y_high=high):
            return _array(x), np.concatenate([_array(low), _array(high)])
        case RectDraft(x0=x0, x1=x1, y0=y0, y1=y1):
            return np.concatenate([_array(x0), _array(x1)]), np.concatenate(
                [_array(y0), _array(y1)]
            )
        case RuleDraft(orientation="horizontal", value=value):
            return empty, _array([value])
        case RuleDraft(value=value):
            return _array([value]), empty
        case RasterDraft(x0=x0, x1=x1, y0=y0, y1=y1):
            return _array([x0, x1]), _array([y0, y1])
        case PathDraft(x=x, y=y):
            return _array(x), _array(y)
        case TextDraft(x=x, y=y):  # pragma: no branch  the match is exhaustive
            return _array([x]), _array([y])
        case _:
            assert_never(layer)


def _inside(x: Vector, window: tuple[float, float]) -> npt.NDArray[np.bool_]:
    """Mark the positions that lie in a closed window.

    Args:
        x (Vector): Positions.
        window (tuple[float, float]): Lower and upper x limit.

    Returns:
        npt.NDArray[np.bool_]: True where ``window[0] <= x <= window[1]``.
    """
    return (x >= window[0]) & (x <= window[1])


def _visible_points(layer: PointsDraft, window: tuple[float, float]) -> Vector:
    """Collect the y values of the points inside an x window, error-bar ends included.

    Args:
        layer (PointsDraft): The points layer.
        window (tuple[float, float]): Lower and upper x limit.

    Returns:
        Vector: The y values as drawn, display transform included.
    """
    keep = _inside(_array(layer.x), window)
    shown = _shown(layer.y, layer.scale, layer.offset)[keep]
    if layer.y_err is None:
        return shown
    spread = abs(layer.scale) * _array(layer.y_err)[keep]
    return np.concatenate([shown, shown - spread, shown + spread])


def _visible_y(layer: LayerDraft, window: tuple[float, float]) -> Vector:  # noqa: PLR0911  # one branch per layer kind
    """Collect the y values a layer draws at positions inside an x window.

    A point counts when its own x lies in the window; its error bars count with it. A
    rectangle or raster counts when its x range overlaps the window, a horizontal rule always.

    Args:
        layer (LayerDraft): The layer draft.
        window (tuple[float, float]): Lower and upper x limit.

    Returns:
        Vector: The y values as drawn, display transform included.
    """
    empty = np.empty(0)
    match layer:
        case LineDraft(x=x, y=y, scale=scale, offset=offset):
            return _shown(y, scale, offset)[_inside(_array(x), window)]
        case PointsDraft():
            return _visible_points(layer, window)
        case BandDraft(x=x, y_low=low, y_high=high):
            keep = _inside(_array(x), window)
            return np.concatenate([_array(low)[keep], _array(high)[keep]])
        case RectDraft(x0=x0, x1=x1, y0=y0, y1=y1):
            keep = (_array(x0) <= window[1]) & (_array(x1) >= window[0])
            return np.concatenate([_array(y0)[keep], _array(y1)[keep]])
        case RuleDraft(orientation="horizontal", value=value):
            return _array([value])
        case RuleDraft():
            return empty
        case RasterDraft(x0=x0, x1=x1, y0=y0, y1=y1):
            overlaps = x0 <= window[1] and x1 >= window[0]
            return _array([y0, y1]) if overlaps else empty
        case PathDraft(x=x, y=y):
            return _array(y)[_inside(_array(x), window)]
        case TextDraft(x=x, y=y):  # pragma: no branch  the match is exhaustive
            return _array([y]) if window[0] <= x <= window[1] else empty
        case _:
            assert_never(layer)


def _y_values(panel: PanelDraft, layers: Sequence[Reach]) -> Vector:
    """Collect the y values that decide the y limits of a panel.

    Args:
        panel (PanelDraft): The panel draft.
        layers (Sequence[Reach]): The reach of each of its layers.

    Returns:
        Vector: Every y value drawn, or, for a panel with explicit x limits and no explicit y
            limits, those inside the x window when there are any.
    """
    everything = np.concatenate([ys for _, ys in layers])
    if panel.x.limits is None or panel.y.limits is not None:
        return everything
    visible = np.concatenate([_visible_y(layer, panel.x.limits) for layer in panel.layers])
    return visible if visible.size else everything


def _name(index: int, layer: LayerDraft) -> str:
    """Name a layer for an error message.

    Args:
        index (int): Position of the layer in its panel.
        layer (LayerDraft): The layer.

    Returns:
        str: E.g. ``layer 2 (line 'model')``.
    """
    suffix = "" if layer.label is None else f" {layer.label!r}"
    return f"layer {index} ({layer.kind}{suffix})"


def _guard(
    reaches: Sequence[Reach], layers: Sequence[LayerDraft], panel: PanelDraft, number: int
) -> None:
    """Refuse a value at or below zero on a log axis.

    Args:
        reaches (Sequence[Reach]): The reach of each layer.
        layers (Sequence[LayerDraft]): The layers, in the same order.
        panel (PanelDraft): The panel, for the axis scales.
        number (int): Its index, for the message.

    Raises:
        FigureBuildError: If any value on a log axis is not positive; the error names the
            layer and the axis, and nothing is returned.
    """
    for index, (layer, (xs, ys)) in enumerate(zip(layers, reaches, strict=True)):
        for axis_name, draft, values in (("x", panel.x, xs), ("y", panel.y, ys)):
            if draft.scale == "log" and values.size and not (values > 0.0).all():
                worst = float(values.min())
                problem = (
                    f"panel {number} {_name(index, layer)} has a value of {worst:g} on the "
                    f"logarithmic {axis_name} axis, which cannot show it"
                )
                raise FigureBuildError(
                    problem,
                    "remove or correct the value, or use a linear axis; "
                    "values and error-bar ends are never dropped silently",
                )


def _m4(position: Vector, y: Vector, columns: int) -> npt.NDArray[np.intp]:
    """Pick the first, last, minimum and maximum point of each pixel column (M4).

    Args:
        position (Vector): Horizontal position of each point, ascending.
        y (Vector): The value of each point.
        columns (int): Number of pixel columns, at least 1.

    Returns:
        npt.NDArray[np.intp]: Ascending indices of the kept points; at most ``4 * columns``,
            and always the first and last point and the global minimum and maximum.
    """
    n = position.size
    span = position[-1] - position[0]
    if span > 0.0:
        scaled = (position - position[0]) / span * columns
        column = np.minimum(scaled.astype(np.intp), columns - 1)
    else:
        column = np.zeros(n, dtype=np.intp)
    starts = np.concatenate(([0], np.flatnonzero(np.diff(column)) + 1))
    stops = np.concatenate((starts[1:], [n]))
    kept = [starts, stops - 1]
    for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
        part = y[start:stop]
        kept.extend(([start + int(part.argmin())], [start + int(part.argmax())]))
    return np.unique(np.concatenate(kept))


def _thin(
    x: Sequence[float], y: Sequence[float], *, axis: AxisSpec, columns: int, where: str
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """M4-decimate a trace to at most ``4 * columns`` points.

    Args:
        x (Sequence[float]): Abscissa, monotonic either way; positive on a log axis.
        y (Sequence[float]): Values as measured.
        axis (AxisSpec): The x axis: the pixel columns are equal in log x on a log axis, and
            equal on the page of an axis with breaks.
        columns (int): Pixel columns.
        where (str): The layer named for an error.

    Returns:
        tuple[tuple[float, ...], tuple[float, ...]]: The kept points, in the original order.

    Raises:
        FigureBuildError: If x is not monotonic, so a pixel column would not be a run of points.
    """
    xs, ys = _array(x), _array(y)
    steps = np.diff(xs)
    ascending = bool((steps >= 0.0).all())
    if not ascending and not (steps <= 0.0).all():
        problem = f"{where} has more than {TRACE_LIMIT} points and its x is not monotonic"
        raise FigureBuildError(problem, "sort the points by x, or draw the trace as a path")
    position = np.log10(xs) if axis.scale == "log" else xs
    if axis.breaks:
        position = place(xs, *page_knots(axis))
    order = slice(None) if ascending else slice(None, None, -1)
    kept = _m4(position[order], ys[order], columns)
    if not ascending:
        kept = (xs.size - 1 - kept)[::-1]
    return tuple(float(v) for v in xs[kept]), tuple(float(v) for v in ys[kept])


type Thinned = dict[int, tuple[tuple[float, ...], tuple[float, ...], int | None]]
"""Per line layer index: kept ``x``, kept ``y`` and the original count (None if kept whole)."""


def _thin_lines(
    panel: PanelDraft, number: int, columns: int, limit: int, axis: AxisSpec
) -> Thinned:
    """Decimate every line of a panel that has more than ``limit`` points.

    Args:
        panel (PanelDraft): The panel.
        number (int): Its index, for error messages.
        columns (int): Pixel columns of the panel.
        limit (int): Lines with more points than this are decimated.
        axis (AxisSpec): The resolved x axis of the panel.

    Returns:
        Thinned: For each line layer index, its kept points and the original count.
    """
    out: Thinned = {}
    for index, layer in enumerate(panel.layers):
        if not isinstance(layer, LineDraft):
            continue
        if len(layer.x) > limit:
            where = f"panel {number} {_name(index, layer)}"
            x, y = _thin(layer.x, layer.y, axis=axis, columns=columns, where=where)
            out[index] = (x, y, len(layer.x))
        else:
            out[index] = (layer.x, layer.y, None)
    return out


def _pick(colour: str | None, palette: Iterator[str]) -> str:
    """Give a layer's own colour, else the next palette colour.

    Args:
        colour (str | None): The layer's colour.
        palette (Iterator[str]): The panel's palette cycle.

    Returns:
        str: The colour.
    """
    return colour if colour is not None else next(palette)


def _color_limits(
    values: Sequence[Sequence[float]], request: Quantiles | Explicit
) -> tuple[float, float]:
    """Resolve raster colour limits into numbers.

    Args:
        values (Sequence[Sequence[float]]): The grid.
        request (Quantiles | Explicit): Quantiles to take, or the numbers.

    Returns:
        tuple[float, float]: ``vmin`` and ``vmax``; for a grid of one value, that value plus
            and minus 0.5 so the limits stay ordered.
    """
    if isinstance(request, Explicit):
        return request.vmin, request.vmax
    low, high = (
        float(q)
        for q in np.quantile(_array(list(itertools.chain(*values))), [request.lo, request.hi])
    )
    return (low, high) if low < high else (low - _QUANTILE_PAD, high + _QUANTILE_PAD)


def _guard_norm(index: int, layer: RasterDraft, vmin: float) -> None:
    """Refuse a ``log`` norm that cannot show every cell of the grid.

    Args:
        index (int): Position of the layer in its panel, for the message.
        layer (RasterDraft): The raster draft.
        vmin (float): Its resolved lower colour limit.

    Raises:
        FigureBuildError: If the norm is ``log`` and a value, or ``vmin``, is at or below
            zero; matplotlib would draw such a cell as missing, and nothing is dropped.
    """
    if layer.norm != "log":
        return
    worst = min(min(row) for row in layer.values)
    if worst <= 0.0 or vmin <= 0.0:
        problem = (
            f"layer {index} (raster) has a log norm but a value of {min(worst, vmin):g}, "
            "which cannot be shown"
        )
        raise FigureBuildError(
            problem, "use the linear or asinh norm, or remove the values at or below zero"
        )


def _layer(index: int, layer: LayerDraft, palette: Iterator[str], lines: Thinned) -> Layer:  # noqa: PLR0911  # one branch per layer kind
    """Resolve one layer draft into its spec layer.

    Args:
        index (int): Position of the layer in its panel.
        layer (LayerDraft): The draft.
        palette (Iterator[str]): The panel's palette cycle, advanced once per layer without a
            colour.
        lines (Thinned): The kept points of every line layer of the panel.

    Returns:
        Layer: The spec layer.
    """
    match layer:
        case LineDraft():
            x, y, n_source = lines[index]
            return Line(
                x=x,
                y=y,
                n_source=n_source,
                color=_pick(layer.color, palette),
                dash=layer.dash,
                scale=layer.scale,
                offset=layer.offset,
                transform_label=layer.transform_label,
                label=layer.label,
            )
        case PointsDraft():
            return Points(
                x=layer.x,
                y=layer.y,
                x_err=layer.x_err,
                y_err=layer.y_err,
                color=_pick(layer.color, palette),
                marker=layer.marker,
                size=layer.size,
                scale=layer.scale,
                offset=layer.offset,
                transform_label=layer.transform_label,
                label=layer.label,
            )
        case BandDraft():
            return Band(
                x=layer.x,
                y_low=layer.y_low,
                y_high=layer.y_high,
                color=_pick(layer.color, palette),
                alpha=layer.alpha,
                label=layer.label,
            )
        case RectDraft():
            return Rect(
                x0=layer.x0,
                x1=layer.x1,
                y0=layer.y0,
                y1=layer.y1,
                color=_pick(layer.color, palette),
                alpha=layer.alpha,
                label=layer.label,
            )
        case RuleDraft():
            return Rule(
                orientation=layer.orientation,
                value=layer.value,
                color=_pick(layer.color, palette),
                dash=layer.dash,
                label=layer.label,
            )
        case RasterDraft():
            vmin, vmax = _color_limits(layer.values, layer.limits)
            _guard_norm(index, layer, vmin)
            return Raster(
                values=layer.values,
                x0=layer.x0,
                x1=layer.x1,
                y0=layer.y0,
                y1=layer.y1,
                vmin=vmin,
                vmax=vmax,
                cmap=layer.cmap,
                norm=layer.norm,
                label=layer.label,
            )
        case PathDraft():
            return Path(
                x=layer.x,
                y=layer.y,
                closed=layer.closed,
                color=_pick(layer.color, palette),
                fill=layer.fill,
                dash=layer.dash,
                label=layer.label,
            )
        case TextDraft():  # pragma: no branch  the match is exhaustive
            return Text(
                x=layer.x,
                y=layer.y,
                text=layer.text,
                color=_pick(layer.color, palette),
                anchor=layer.anchor,
                label=layer.label,
            )
        case _:
            assert_never(layer)


def _layers(
    panel: PanelDraft, number: int, columns: int, target: Target, axis: AxisSpec
) -> tuple[Layer, ...]:
    """Resolve the layers of a panel: decimation, colours, colour limits.

    Args:
        panel (PanelDraft): The panel.
        number (int): Its index, for error messages.
        columns (int): Pixel columns of the panel (twice its CSS width).
        target (Target): The target whose palette gives missing colours.
        axis (AxisSpec): The resolved x axis of the panel.

    Returns:
        tuple[Layer, ...]: The spec layers, in drawing order.
    """
    lines = _thin_lines(panel, number, columns, TRACE_LIMIT, axis)
    if sum(len(x) for x, _, _ in lines.values()) > VIEW_LIMIT:
        lines = _thin_lines(panel, number, columns, 0, axis)
    palette = itertools.cycle(target.palette)
    return tuple(_layer(i, layer, palette, lines) for i, layer in enumerate(panel.layers))


def build(draft: FigureDraft, target: Target = NEUTRAL) -> FigureSpec:
    """Resolve a draft for a target into the figure a renderer draws.

    Args:
        draft (FigureDraft): The theme-free figure.
        target (Target): Size, type and palette; the neutral target by default.

    Returns:
        FigureSpec: Limits, ticks, tick labels, decimated data, colours and colour limits
            are all numbers in it; the same draft and target give the same `figure_digest`.

    Raises:
        FigureBuildError: A value at or below zero on a log axis, an axis with no data, a
            log axis with a non-positive explicit limit, an axis that cannot have its breaks, or
            a long trace whose x is not monotonic.
    """  # noqa: DOC502  # raised by the helpers it calls
    height = draft.height_mm if draft.height_mm is not None else target.height_mm
    ratios = draft.row_ratios if draft.row_ratios is not None else (1.0,) * draft.rows
    reaches = [[_reach(layer) for layer in panel.layers] for panel in draft.panels]
    for number, (panel, reach) in enumerate(zip(draft.panels, reaches, strict=True)):
        _guard(reach, panel.layers, panel, number)
    x_values = [np.concatenate([xs for xs, _ in reach]) for reach in reaches]
    panels = []
    for number, (panel, reach) in enumerate(zip(draft.panels, reaches, strict=True)):
        shared = [x_values[i] for i, other in enumerate(draft.panels) if other.col == panel.col]
        x_data = np.concatenate(shared) if draft.share_x else x_values[number]
        y_data = _y_values(panel, reach)
        width = target.width_mm / draft.cols
        x_axis = _axis(
            panel.x,
            x_data,
            width,
            f"panel {number}, x axis",
            font_size_pt=target.font_size_pt,
            horizontal=True,
        )
        panels.append(
            Panel(
                x=x_axis,
                y=_axis(
                    panel.y,
                    y_data,
                    height * ratios[panel.row] / sum(ratios),
                    f"panel {number}, y axis",
                    font_size_pt=target.font_size_pt,
                    horizontal=False,
                ),
                layers=_layers(panel, number, m4_columns(width), target, x_axis),
                row=panel.row,
                col=panel.col,
            )
        )
    return FigureSpec(
        width_mm=target.width_mm,
        height_mm=height,
        dpi=target.dpi,
        rows=draft.rows,
        cols=draft.cols,
        row_ratios=ratios,
        panels=tuple(panels),
        target_id=target.id,
        target_version=target.version,
        font_size_pt=target.font_size_pt,
        line_width_pt=target.line_width_pt,
        description=draft.description,
    )


def span(
    figure: FigureSpec,
    roi: XRange,
    *,
    panel: int = 0,
    color: Hex = REFERENCE,
    label: str | None = None,
) -> FigureSpec:
    """Mark an x range in a built figure as a rectangle of the full panel height.

    The range is the one a `Mask` with `Ranges` takes, so the figure shows which points a step
    selects: both ends belong to it, and the rectangle has exactly its ends. The part beyond the
    limits of the panel is clipped. A range whose ends are equal selects a point but has no width,
    so nothing of it can be seen.

    Args:
        figure (FigureSpec): The figure.
        roi (XRange): The range in data coordinates, without a y window.
        panel (int): Index of the panel in ``figure.panels``.
        color (Hex): Fill colour.
        label (str | None): Legend text.

    Returns:
        FigureSpec: The same figure with one more `Rect` on top of the layers of the panel.

    Raises:
        FigureBuildError: The figure has no such panel, the range has a y window, it reaches zero
            on a logarithmic axis, or it lies outside the x limits of the panel.
    """
    if not 0 <= panel < len(figure.panels):
        problem = f"the figure has no panel {panel}"
        raise FigureBuildError(problem, f"give an index from 0 to {len(figure.panels) - 1}")
    target = figure.panels[panel]
    if roi.y_lo is not None or roi.y_hi is not None:
        problem = "a range with a y window has no full height"
        raise FigureBuildError(problem, "leave y_lo and y_hi out")
    if target.x.scale == "log" and roi.lo <= 0.0:
        problem = f"the range starts at {roi.lo:g}, which a logarithmic axis cannot show"
        raise FigureBuildError(problem, "start the range above zero")
    if roi.hi < target.x.lo or roi.lo > target.x.hi:
        limits = f"[{target.x.lo:g}, {target.x.hi:g}]"
        problem = f"the range [{roi.lo:g}, {roi.hi:g}] lies outside the x limits {limits}"
        raise FigureBuildError(problem, "mark a range the panel shows, or widen its limits")
    box = Rect(
        x0=(roi.lo,),
        x1=(roi.hi,),
        y0=(target.y.lo,),
        y1=(target.y.hi,),
        color=color,
        alpha=SPAN_ALPHA,
        label=label,
    )
    marked = target.model_copy(update={"layers": (*target.layers, box)})
    panels = (*figure.panels[:panel], marked, *figure.panels[panel + 1 :])
    return figure.model_copy(update={"panels": panels})
