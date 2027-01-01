"""Figures from the backbone: signal, fit, joint fit, Q-Q plot, waterfall, parameter series.

Each builder reduces its plot to a `FigureDraft` of the eight layer kinds and hands it to
`build`; no builder draws, ticks or colours anything itself. Python computes
every number here: the model values, the residuals, the normal quantiles.

Masked points. A fit leaves its masked points out (`FitData.masked`), so the data points, the
residuals and the Q-Q plot do too; the model line is still evaluated at every ``x``. A signal
may carry NaN where it is masked; the signal figure and the waterfall draw the finite points
and break the line at a gap rather than join across it.

Second cues. A figure with several traces tells them apart by more than their colour: by dash or
marker while there are enough of them, and beyond that by the name of each trace written at it
(`spectrafit.show.cues`).
"""

import math
import re
from collections.abc import Mapping, Sequence
from statistics import NormalDist
from typing import Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from spectrafit.fitting import Engine, FitResult
from spectrafit.fitting.batch import BatchRow
from spectrafit.fitting.joint import name_in_spectrum
from spectrafit.fitting.types import FitData, JointFitResult
from spectrafit.model.components import FitModel, apply_ties, component_parameters, qualified
from spectrafit.prep.base import SignalDocument
from spectrafit.project.numbers import Style, format_value, render
from spectrafit.project.uncertainty import NoSigma, Sigma
from spectrafit.show.build import FigureBuildError, build
from spectrafit.show.cues import (
    DASHES,
    MARKERS,
    SeriesName,
    build_named,
    distinct,
    keep_notes_inside,
    shapes,
)
from spectrafit.show.draft import (
    NEUTRAL,
    AxisDraft,
    FigureDraft,
    LayerDraft,
    LineDraft,
    PanelDraft,
    PointsDraft,
    RuleDraft,
    Target,
    TextDraft,
)
from spectrafit.show.palette import MIN_CONTRAST, REFERENCE, contrast_ratio
from spectrafit.show.spec import FigureSpec, Hex, Name

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

_WATERFALL_GAP = 1.1
_FIT_RATIOS = (3.0, 1.0)
_RESIDUAL_MARGIN = 0.1
"""Free share of a residual panel above and below its values: it is a quarter of the figure, so the
5 % every other panel has are less than half a marker."""
_CURVE = "#000000"
"""Colour of the fitted curves drawn over points in the colours of the palette."""
_DENSE_FROM = 100
"""From this many points on the markers of a fit get the size `_DENSE_SIZE`."""
_USUAL_SIZE = 3.0
_DENSE_SIZE = 1.4
"""Marker diameter in points at which a line of the usual width is seen over a dense row of them."""
_MIN_POINTS = 2
_MIN_COMPONENTS = 2
"""A model needs this many components before each one gets its own line."""
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
"""One whole name in an equation template; `A1` is never read inside `A10`."""


def _numbers(values: npt.ArrayLike) -> Vector:
    """Convert numbers to a float64 vector.

    Args:
        values (npt.ArrayLike): The numbers.

    Returns:
        Vector: The vector.
    """
    return np.asarray(values, dtype=np.float64)


def _tuple(values: Vector) -> tuple[float, ...]:
    """Convert a vector to a tuple of Python floats.

    Args:
        values (Vector): The vector.

    Returns:
        tuple[float, ...]: Its items.
    """
    return tuple(float(v) for v in values)


def _axis(label: str, unit: str | None, limits: tuple[float, float] | None = None) -> AxisDraft:
    """Make an axis whose unit is printed once.

    The renderers print the unit in brackets behind the label. A label that already ends so,
    such as ``energy (eV)`` with the unit ``eV``, loses its own copy.

    Args:
        label (str): What the axis shows.
        unit (str | None): Its unit; None or empty for none.
        limits (tuple[float, float] | None): Lower and upper limit; None takes them from the data.

    Returns:
        AxisDraft: The axis. A label that is nothing but the unit stays as written.
    """
    if unit is not None and unit != "":
        bare = label.rstrip().removesuffix(f"({unit})")
        if bare != label.rstrip() and bare.strip():
            label = bare.rstrip()
    return AxisDraft(label=label, unit=unit, limits=limits)


def _three_digits(value: float) -> str:
    """Write a display shift with three significant digits, for text only.

    Args:
        value (float): The shift.

    Returns:
        str: The rounded number; whole numbers below a million have no exponent.

    Examples:
        >>> _three_digits(3.66481), _three_digits(12345.6)
        ('3.66', '12300')
    """
    return f"{float(f'{value:.3g}'):g}"


def _finite_runs(
    x: Vector, y: Vector, where: str
) -> list[tuple[tuple[float, ...], tuple[float, ...]]]:
    """Split a trace at its non-finite values into runs of finite points.

    Args:
        x (Vector): Abscissa.
        y (Vector): Values; NaN at a masked point.
        where (str): The trace named for an error.

    Returns:
        list[tuple[tuple[float, ...], tuple[float, ...]]]: Each run of consecutive finite points.

    Raises:
        FigureBuildError: If no run has two points, so there is nothing to draw as a line.
    """
    finite = np.isfinite(y)
    edges = np.flatnonzero(np.diff(finite.astype(np.int8))) + 1
    runs = [
        (_tuple(x[start:stop]), _tuple(y[start:stop]))
        for start, stop in zip(
            np.concatenate(([0], edges)), np.concatenate((edges, [y.size])), strict=True
        )
        if finite[start] and stop - start >= _MIN_POINTS
    ]
    if not runs:
        problem = f"{where} has fewer than two finite points in a row"
        raise FigureBuildError(problem, "unmask or interpolate the signal, or draw another one")
    return runs


def signal_figure(
    signal: SignalDocument,
    *,
    x_label: str = "axis",
    y_label: str = "signal",
    target: Target = NEUTRAL,
) -> FigureSpec:
    """Draw a signal: its values against its axis, with the units the document states.

    Args:
        signal (SignalDocument): A raw or prepared signal. NaN values (masked points) break
            the line. Its sigma is not drawn.
        x_label (str): What the axis shows; a signal document stores only its unit.
        y_label (str): What the values show.
        target (Target): Size, type and palette.

    Returns:
        FigureSpec: One panel with one `Line` per run of finite points.
    """
    runs = _finite_runs(_numbers(signal.axis), _numbers(signal.values), "the signal")
    layers = tuple(
        LineDraft(x=x, y=y, color=target.palette[0], label=y_label if index == 0 else None)
        for index, (x, y) in enumerate(runs)
    )
    panel = PanelDraft(
        x=_axis(x_label, signal.axis_unit),
        y=_axis(y_label, signal.value_unit),
        layers=layers,
    )
    draft = FigureDraft(
        panels=(panel,), description=f"{y_label} against {x_label}, {signal.axis.size} points"
    )
    return build(draft, target)


def _residual_limits(residuals: Sequence[Vector]) -> tuple[float, float] | None:
    """Give a residual panel limits that leave room for the whole of its outermost markers.

    Args:
        residuals (Sequence[Vector]): The residuals of each series of the panel.

    Returns:
        tuple[float, float] | None: The range of the residuals and of the line at zero with
            `_RESIDUAL_MARGIN` of it on both sides; None, the limits every panel gets, where all
            residuals are zero or the range is no finite number.
    """
    low = min(0.0, *(float(values.min()) for values in residuals))
    high = max(0.0, *(float(values.max()) for values in residuals))
    pad = _RESIDUAL_MARGIN * high - _RESIDUAL_MARGIN * low
    if not (pad > 0.0 and math.isfinite(low - pad) and math.isfinite(high + pad)):
        return None
    return low - pad, high + pad


def _under_a_curve(colour: Hex) -> Hex:
    """Give points a colour a curve in `_CURVE` can be seen on.

    Args:
        colour (Hex): The colour of the palette.

    Returns:
        Hex: The colour itself where the curve has a contrast of `MIN_CONTRAST` on it; a dark one,
            such as the ink the plot styles begin with, is mixed with white in equal parts.
    """
    if contrast_ratio(colour, _CURVE) >= MIN_CONTRAST:
        return colour
    parts = (int(colour[at : at + 2], 16) for at in (1, 3, 5))
    return "#" + "".join(f"{(part + 255) // 2:02x}" for part in parts)


class _FitView(BaseModel):
    """A fit evaluated at its own points, masked points left out.

    Attributes:
        x (tuple[float, ...]): Abscissa of the points the fit used.
        y (tuple[float, ...]): Data at those points.
        sigma (tuple[float, ...] | None): Sigma at those points, or None if the fit had none.
        model (tuple[float, ...]): The fitted model at those points.
        line_x (tuple[float, ...]): Abscissa of the points the line is drawn over (`_drawn`),
            ascending.
        line_y (tuple[float, ...]): The fitted model at ``line_x``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    x: tuple[float, ...]
    y: tuple[float, ...]
    sigma: tuple[float, ...] | None
    model: tuple[float, ...]
    line_x: tuple[float, ...]
    line_y: tuple[float, ...]

    def residuals(self) -> Vector:
        """Give data minus model at the points the fit used.

        Returns:
            Vector: ``y - model`` in point order, computed in float64.
        """
        return _numbers(self.y) - _numbers(self.model)


def _engine(engine: Engine | None) -> Engine:
    """Give the engine to evaluate with.

    Args:
        engine (Engine | None): The caller's engine, or None.

    Returns:
        Engine: ``engine``, or spectrafit-core when it is None.
    """
    if engine is None:
        from spectrafit.fitting._core import CoreEngine  # noqa: PLC0415  # lazy, as in fit_spectrum: no native extension at import

        return CoreEngine()
    return engine


def _drawn(data: FitData, *, fitted_range: bool) -> npt.NDArray[np.intp]:
    """Give the points a line of the model is drawn over, sorted by x.

    Args:
        data (FitData): The data.
        fitted_range (bool): True for the points from the first to the last unmasked one, masked
            points between them included; False for every point.

    Returns:
        npt.NDArray[np.intp]: Their positions.
    """
    x = _numbers(data.x)
    order = np.argsort(x, kind="stable")
    kept = np.delete(x, list(data.masked))
    if not fitted_range or not kept.size:
        return order
    ascending = x[order]
    return order[(ascending >= kept.min()) & (ascending <= kept.max())]


def _component_lines(
    result: FitResult, engine: Engine | None, target: Target, *, fitted_range: bool
) -> tuple[LineDraft, ...]:
    """Evaluate each component of a fitted model on its own, as broken lines sorted by x.

    The ties are applied to the fitted values first (`apply_ties`), then each component is
    evaluated as a one-component model without ties through `Engine.evaluate`. Every engine
    then gives the tied components, whether or not its own component evaluation applies ties,
    and the curves sum to the model line up to rounding. Like the
    model line, a component is drawn over the points `_drawn` gives.

    Args:
        result (FitResult): The fit.
        engine (Engine | None): Evaluates the components; None uses spectrafit-core.
        target (Target): The palette, whose length says when the colours repeat.
        fitted_range (bool): Draw only over the fitted range (`_drawn`).

    Returns:
        tuple[LineDraft, ...]: One `LineDraft` per component in model order, labelled by the
            component id and coloured from the palette; empty for a one-component model, whose
            single component is the model line. Two components are dashed and dotted, more are
            all dashed until the colours repeat; the model line alone is solid.
    """
    model = result.request.model
    if len(model.components) < _MIN_COMPONENTS:
        return ()
    engine = _engine(engine)
    data = result.request.data
    values = apply_ties(model, {p.name: p.value for p in result.outcome.parameters})
    x = _numbers(data.x)
    order = _drawn(data, fitted_range=fitted_range)
    lines: list[LineDraft] = []
    dashes = shapes(len(model.components), DASHES[1:], len(target.palette))
    for component, dash in zip(model.components, dashes, strict=True):
        own = {
            qualified(component, name): values[qualified(component, name)]
            for name, _ in component_parameters(component)
        }
        curve = _numbers(engine.evaluate(FitModel(components=(component,)), data, own))
        lines.append(
            LineDraft(x=_tuple(x[order]), y=_tuple(curve[order]), dash=dash, label=component.id)
        )
    return tuple(lines)


def _evaluate(result: FitResult, engine: Engine | None, *, fitted_range: bool = False) -> _FitView:
    """Evaluate the fitted model and find the points the fit used.

    Args:
        result (FitResult): The fit.
        engine (Engine | None): Evaluates the model; None uses spectrafit-core.
        fitted_range (bool): Draw the line only over the fitted range (`_drawn`).

    Returns:
        _FitView: The used points with their model values, and the model line.

    Raises:
        FigureBuildError: If fewer than two points are left after masking.
    """  # noqa: DOC502  # raised by _view
    values = {p.name: p.value for p in result.outcome.parameters}
    model, data = result.request.model, result.request.data
    return _view(model, data, values, _engine(engine), fitted_range=fitted_range)


def _view(
    model: FitModel,
    data: FitData,
    values: Mapping[str, float],
    engine: Engine,
    *,
    fitted_range: bool = False,
) -> _FitView:
    """Evaluate a model at given values and find the points a fit to the data uses.

    Args:
        model (FitModel): The model.
        data (FitData): The data.
        values (Mapping[str, float]): A value for every parameter.
        engine (Engine): Evaluates the model.
        fitted_range (bool): Draw the line only over the fitted range (`_drawn`).

    Returns:
        _FitView: The used points with their model values, and the model line.

    Raises:
        FigureBuildError: If fewer than two points are left after masking.
    """
    curve = np.asarray(engine.evaluate(model, data, values), dtype=np.float64)
    kept = np.ones(curve.size, dtype=bool)
    kept[list(data.masked)] = False
    if kept.sum() < _MIN_POINTS:
        problem = f"only {int(kept.sum())} unmasked point(s) are left in the fit"
        raise FigureBuildError(problem, "unmask points to draw the fit")
    x = _numbers(data.x)
    order = _drawn(data, fitted_range=fitted_range)
    sigma = None if data.sigma is None else _numbers(data.sigma)[kept]
    return _FitView(
        x=_tuple(x[kept]),
        y=_tuple(_numbers(data.y)[kept]),
        sigma=None if sigma is None else _tuple(sigma),
        model=_tuple(curve[kept]),
        line_x=_tuple(x[order]),
        line_y=_tuple(curve[order]),
    )


def fit_figure(  # noqa: PLR0913  # labels and units are keywords of one figure
    result: FitResult,
    *,
    engine: Engine | None = None,
    x_label: str = "x",
    x_unit: str | None = None,
    y_label: str = "signal",
    y_unit: str | None = None,
    target: Target = NEUTRAL,
    fitted_range: bool = True,
) -> FigureSpec:
    """Draw a fit: data, model and components above, the residuals below (a fit never goes without).

    Args:
        result (FitResult): The fit.
        engine (Engine | None): Evaluates the model at the fitted values; None uses
            spectrafit-core.
        x_label (str): What the axis shows; a fit stores no names.
        x_unit (str | None): Unit of the axis; None draws a style warning.
        y_label (str): What the values show.
        y_unit (str | None): Unit of the values; None draws a style warning.
        target (Target): Size, type and palette.
        fitted_range (bool): Draw the model and its components only from the first to the last
            fitted point, so masked ends do not widen the axis; False draws them over every x.

    Returns:
        FigureSpec: Two panels sharing one x axis, heights 3 to 1. The top panel has the
            data as `Points` (with a sigma error bar when the fit had sigma) and the model as
            a `Line` sorted by x, then, for a model of two or more components, one broken
            `Line` per component labelled by its id, in model order (`_component_lines`); the
            bottom has the residuals, data minus model, as `Points` and a `Rule` at zero.
            Masked points are left out of the points and residuals, and the description counts
            them. From `_DENSE_FROM` points on the markers are smaller, so the line is seen.
            More than two components also get their id written at their curve.

    Raises:
        FigureBuildError: If ``result`` is no fit of one spectrum, fewer than two unmasked points
            are left, or there are so many components that their names do not fit.
    """
    if not isinstance(result, FitResult):
        problem = f"fit_figure draws the FitResult of one spectrum, not a {type(result).__name__}"
        next_step = (
            "draw a joint fit with stacked_figure"
            if isinstance(result, JointFitResult)
            else "pass a FitResult, such as the result of one row of a batch table"
        )
        raise FigureBuildError(problem, next_step)
    view = _evaluate(result, engine, fitted_range=fitted_range)
    components = _component_lines(result, engine, target, fitted_range=fitted_range)
    size = _DENSE_SIZE if len(view.x) >= _DENSE_FROM else _USUAL_SIZE
    top = PanelDraft(
        x=_axis(x_label, x_unit),
        y=_axis(y_label, y_unit),
        layers=(
            PointsDraft(x=view.x, y=view.y, y_err=view.sigma, label="data", size=size),
            LineDraft(x=view.line_x, y=view.line_y, label="model"),
            *components,
        ),
    )
    residuals = view.residuals()
    left_out = len(result.request.data.masked)
    masked = f", {left_out} masked point{'' if left_out == 1 else 's'} left out" if left_out else ""
    bottom = PanelDraft(
        x=_axis(x_label, x_unit),
        y=_axis("residual", y_unit, _residual_limits([residuals])),
        layers=(
            PointsDraft(x=view.x, y=_tuple(residuals), size=size),
            RuleDraft(orientation="horizontal", value=0.0, color=REFERENCE),
        ),
        row=1,
    )
    draft = FigureDraft(
        panels=(top, bottom),
        rows=2,
        row_ratios=_FIT_RATIOS,
        share_x=True,
        description=f"Fit of {len(view.x)} points{masked}: data and model above, residuals below",
    )
    named = [
        SeriesName(layers=(k,), name=line.label)
        for k, line in enumerate(components, 2)
        if len(components) >= len(DASHES) and line.label is not None
    ]
    return build_named(draft, {0: named}, target, spot="component")


def qq_figure(
    result: FitResult, *, engine: Engine | None = None, target: Target = NEUTRAL
) -> FigureSpec:
    """Draw a normal Q-Q plot of the standardised residuals of a fit.

    Residuals are divided by their sigma when the fit had one, else by their sample standard
    deviation (n - 1). They are sorted and plotted against the standard normal quantiles at
    ``(i - 0.5) / n``; the dashed line is ``y = x``.

    Args:
        result (FitResult): The fit.
        engine (Engine | None): Evaluates the model; None uses spectrafit-core.
        target (Target): Size, type and palette.

    Returns:
        FigureSpec: One panel with the `Points` and the reference `Line`.

    Raises:
        FigureBuildError: If the residuals are all equal, so there is no scale to standardise
            by, or fewer than two unmasked points are left.
    """
    view = _evaluate(result, engine)
    residual = view.residuals()
    if view.sigma is not None:
        scaled = residual / _numbers(view.sigma)
    elif np.ptp(residual) > 0.0:
        scaled = residual / np.std(residual, ddof=1)
    else:
        problem = "all residuals are equal, so they have no scale to standardise by"
        raise FigureBuildError(problem, "check the fit; give sigma to standardise by it")
    ordered = np.sort(scaled)
    n = ordered.size
    quantiles = _numbers([NormalDist().inv_cdf((i - 0.5) / n) for i in range(1, n + 1)])
    low = float(min(quantiles[0], ordered[0]))
    high = float(max(quantiles[-1], ordered[-1]))
    panel = PanelDraft(
        x=AxisDraft(label="theoretical quantile", unit=""),
        y=AxisDraft(label="standardised residual", unit=""),
        layers=(
            PointsDraft(x=_tuple(quantiles), y=_tuple(ordered), label="residuals"),
            LineDraft(x=(low, high), y=(low, high), color=REFERENCE, dash="dashed", label="y = x"),
        ),
    )
    draft = FigureDraft(
        panels=(panel,), description=f"Normal Q-Q plot of {n} standardised residuals"
    )
    return build(draft, target)


def waterfall(  # labels are keywords of one figure
    signals: Sequence[SignalDocument],
    *,
    offset: float | None = None,
    x_label: str = "axis",
    y_label: str = "signal",
    target: Target = NEUTRAL,
) -> FigureSpec:
    """Stack signals one above the other with a display offset.

    Trace ``k`` is a `Line` that carries the display offset ``k * offset`` and a
    ``transform_label`` that states it, so the figure says that the heights are shifted. The
    trace colours follow the palette. Up to three traces have a dash each. More traces are solid,
    with their name and offset written at them as a `Text`, and the dash changes when the palette
    runs out.

    Args:
        signals (Sequence[SignalDocument]): At least one; all with the same axis and value units.
        offset (float | None): Shift between neighbouring traces in the value unit, positive;
            None takes 1.1 times the largest span (maximum minus minimum) of any trace.
        x_label (str): What the axis shows.
        y_label (str): What the values show.
        target (Target): Size, type and palette.

    Returns:
        FigureSpec: One panel; each trace is one `Line` per run of finite points.

    Raises:
        FigureBuildError: If there is no signal, the units differ, ``offset`` is not a
            positive number, or there are so many traces that their names do not fit.
    """
    if not signals:
        problem = "the waterfall has no signal"
        raise FigureBuildError(problem, "pass at least one signal")
    units = {(s.axis_unit, s.value_unit) for s in signals}
    if len(units) != 1:
        problem = f"the signals have different units: {sorted(units)}"
        raise FigureBuildError(problem, "convert the signals to one axis and value unit first")
    axis_unit, value_unit = units.pop()
    step = _waterfall_offset(signals, offset)
    colours = target.palette
    dashes = shapes(len(signals), DASHES, len(colours))
    layers: list[LayerDraft] = []
    names: list[SeriesName] = []
    for k, signal in enumerate(signals):
        shift = k * step
        runs = _finite_runs(_numbers(signal.axis), _numbers(signal.values), f"signal {k}")
        pieces = tuple(range(len(layers), len(layers) + len(runs)))
        stated = f"offset {_three_digits(shift)} {value_unit}".strip()
        names.append(SeriesName(layers=pieces, name=f"trace {k + 1}, {stated}"))
        layers.extend(
            LineDraft(
                x=x,
                y=y,
                color=colours[k % len(colours)],
                dash=dashes[k],
                label=f"trace {k + 1}" if index == 0 else None,
                offset=shift,
                transform_label=stated,
            )
            for index, (x, y) in enumerate(runs)
        )
    panel = PanelDraft(
        x=_axis(x_label, axis_unit),
        y=_axis(y_label, value_unit),
        layers=tuple(layers),
    )
    draft = FigureDraft(
        panels=(panel,),
        description=f"Waterfall of {len(signals)} signals, each shifted by "
        f"{_three_digits(step)} {value_unit}",
    )
    return build_named(draft, {0: names if len(names) > len(DASHES) else ()}, target)


def _waterfall_offset(signals: Sequence[SignalDocument], offset: float | None) -> float:
    """Resolve the shift between waterfall traces.

    Args:
        signals (Sequence[SignalDocument]): The signals.
        offset (float | None): The wanted shift, or None for the default.

    Returns:
        float: ``offset``, or 1.1 times the largest span of a trace (1 if every trace is flat).

    Raises:
        FigureBuildError: If ``offset`` is given and is not a finite, positive number.
    """
    if offset is not None:
        if not (math.isfinite(offset) and offset > 0.0):
            problem = f"the waterfall offset {offset:g} is not a positive number"
            raise FigureBuildError(problem, "pass a positive offset in the value unit")
        return offset
    spans = [
        float(np.ptp(values[np.isfinite(values)]))
        for values in (_numbers(s.values) for s in signals)
    ]
    return _WATERFALL_GAP * max(spans) if max(spans) > 0.0 else 1.0


def _joint_values(result: JointFitResult, place: int) -> dict[str, float]:
    """Give the parameters of one spectrum of a joint fit under the names of the model.

    Args:
        result (JointFitResult): The fit; a parameter of spectrum ``i`` alone is named
            ``<component>_s<i>.<parameter>``, a shared one as in the model.
        place (int): The spectrum, from 0.

    Returns:
        dict[str, float]: A value for every parameter of the model.
    """
    found = {p.name: p.value for p in result.outcome.parameters}
    values: dict[str, float] = {}
    for component in result.request.model.components:
        for parameter, _ in component_parameters(component):
            name = qualified(component, parameter)
            own = name_in_spectrum(component, parameter, place)
            values[name] = found[own] if own in found else found[name]
    return values


def _joint_order(result: JointFitResult, order_by: str | None) -> list[tuple[int, str]]:
    """Order the spectra of a joint fit and name each.

    Args:
        result (JointFitResult): The fit.
        order_by (str | None): The condition to order by; None keeps the order of the fit.

    Returns:
        list[tuple[int, str]]: The place of each spectrum in the fit and its legend text.

    Raises:
        FigureBuildError: If a spectrum lacks the condition.
    """
    spectra = result.request.spectra
    if order_by is None:
        return [(place, f"spectrum {place}") for place in range(len(spectra))]
    found: list[tuple[float, int, str]] = []
    for place, spectrum in enumerate(spectra):
        given = next((c for c in spectrum.conditions if c.name == order_by), None)
        if given is None:
            problem = f"spectrum {place} of the fit has no condition {order_by!r}"
            raise FigureBuildError(problem, "order by a condition every spectrum has")
        found.append((given.value, place, f"{given.value:g} {given.unit}".strip()))
    return [(place, label) for _, place, label in sorted(found)]


def stacked_figure(  # noqa: PLR0913  # labels are keywords of one figure
    result: JointFitResult,
    *,
    order_by: str | None = None,
    offset: float | None = None,
    engine: Engine | None = None,
    x_label: str = "axis",
    y_label: str = "signal",
    target: Target = NEUTRAL,
) -> FigureSpec:
    """Draw the spectra of a joint fit over each other, each with its fitted curve.

    Args:
        result (JointFitResult): The fit.
        order_by (str | None): The condition that orders and names the spectra from the bottom
            up, such as the incident energy or the field; None keeps the order of the fit.
        offset (float | None): Shift between neighbouring spectra in the value unit; 0 lays them
            on one base line, None takes 1.1 times the largest span of the data.
        engine (Engine | None): Evaluates the model; None uses spectrafit-core.
        x_label (str): What the axis shows.
        y_label (str): What the values show.
        target (Target): Size, type and palette.

    Returns:
        FigureSpec: Two panels sharing one x axis, heights 3 to 1. The top has for every spectrum
            the points the fit used and its curve, shifted together, with the shift stated in the
            label. The points have the colours of the palette, a dark one lightened. Every curve
            is black and drawn over its points, so that it can be seen on them, from the first to
            the last fitted one. The bottom has the
            residuals of all spectra, data minus model and not shifted, and a `Rule` at zero. Up
            to three spectra have a dash and up to four a marker each. From two spectra on the
            name and shift of each is written at it above, and with more than four spectra the
            name also at its residuals.

    Raises:
        FigureBuildError: If a spectrum lacks the condition or has fewer than two unmasked points,
            the offset is negative or not finite, or there are so many spectra that their names
            do not fit.
    """
    if offset is not None and not (math.isfinite(offset) and offset >= 0.0):
        problem = f"the offset {offset:g} between the spectra is no finite number from 0 on"
        raise FigureBuildError(problem, "pass 0 or a positive offset in the value unit")
    engine = _engine(engine)
    model, first = result.request.model, result.request.spectra[0].data
    order = _joint_order(result, order_by)
    texts = distinct([text for _, text in order])
    views = [
        _view(
            model,
            result.request.spectra[place].data,
            _joint_values(result, place),
            engine,
            fitted_range=True,
        )
        for place, _ in order
    ]
    span = max(float(np.ptp(_numbers(view.y))) for view in views)
    step = (_WATERFALL_GAP * span or 1.0) if offset is None else offset
    points: list[LayerDraft] = []
    curves: list[LayerDraft] = []
    residuals = [view.residuals() for view in views]
    bottom: list[LayerDraft] = []
    shown: list[str] = []
    dashes = shapes(len(views), DASHES, len(target.palette))
    markers = shapes(len(views), MARKERS, len(target.palette))
    for k, (view, label) in enumerate(zip(views, texts, strict=True)):
        colour, shift = _under_a_curve(target.palette[k % len(target.palette)]), k * step
        stated = f"offset {_three_digits(shift)} {first.value_unit}".strip() if shift else None
        shown.append(label if stated is None else f"{label}, {stated}")
        points.append(
            PointsDraft(
                x=view.x,
                y=view.y,
                y_err=view.sigma,
                color=colour,
                marker=markers[k],
                offset=shift,
                transform_label=stated,
            )
        )
        curves.append(
            LineDraft(
                x=view.line_x,
                y=view.line_y,
                color=_CURVE,
                dash=dashes[k],
                label=label,
                offset=shift,
                transform_label=stated,
            )
        )
        bottom.append(
            PointsDraft(x=view.x, y=_tuple(residuals[k]), color=colour, marker=markers[k])
        )
    bottom.append(RuleDraft(orientation="horizontal", value=0.0, color=REFERENCE))
    x_axis = _axis(x_label, first.axis_unit)
    draft = FigureDraft(
        panels=(
            PanelDraft(
                x=x_axis,
                y=_axis(y_label, first.value_unit),
                layers=(*points, *curves),
            ),
            PanelDraft(
                x=x_axis,
                y=_axis("residual", first.value_unit, _residual_limits(residuals)),
                layers=tuple(bottom),
                row=1,
            ),
        ),
        rows=2,
        row_ratios=_FIT_RATIOS,
        share_x=True,
        description=f"Joint fit of {len(views)} spectra, each shifted by {_three_digits(step)} "
        f"{first.value_unit}; residuals below".replace("  ", " "),
    )
    names = {
        0: [SeriesName(layers=(k, len(views) + k), name=text) for k, text in enumerate(shown)]
        if len(texts) > 1
        else [],
        1: [SeriesName(layers=(k,), name=text) for k, text in enumerate(texts)]
        if len(texts) > len(MARKERS)
        else [],
    }
    return build_named(draft, names, target)


class SeriesItem(BaseModel):
    """One fitted parameter of a series, with the condition it was measured at.

    Attributes:
        label (Name): Names the item in a note, e.g. the spectrum or the fit.
        condition (FiniteFloat | None): Value of the declared condition (temperature, time,
            ...); None says there is none, which `parameter_series` refuses.
        value (FiniteFloat | None): The parameter value. A failed item may have none; if it has
            one, such as where the fit stopped, it only places the note and is never a result.
        sigma (Sigma | NoSigma): The standard uncertainty with its method, or why there is none.
        status (Literal['ok', 'failed']): Whether the fit that gave the value succeeded.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: Name
    condition: FiniteFloat | None
    value: FiniteFloat | None
    sigma: Sigma | NoSigma
    status: Literal["ok", "failed"] = "ok"

    @model_validator(mode="after")
    def _fitted_has_a_value(self) -> Self:
        """Require a value of a fitted item.

        Returns:
            Self: The unchanged item.

        Raises:
            ValueError: If a fitted item has no value.
        """
        if self.status == "ok" and self.value is None:
            message = "a fitted item needs a value; say status 'failed' where there is none"
            raise ValueError(message)
        return self


def series_item_from_row(row: BatchRow, parameter: str, condition: float | None) -> SeriesItem:
    """Make the series item of one row of a batch table.

    The status of the row does not decide: a row with a warning is a fitted item when the engine
    reported success, and a failed item without a value when it did not, so that the value it
    stopped at, often its start value, is never drawn. A row without a result is failed too.

    Args:
        row (BatchRow): The row; its label names the item.
        parameter (str): Qualified parameter name, such as ``peak.center``. It is checked only
            where the row has a result.
        condition (float | None): The condition the spectrum of the row was measured at.

    Returns:
        SeriesItem: With the value and standard uncertainty of the fit, or failed.

    Raises:
        FigureBuildError: If the fit of the row has no parameter of that name.
    """
    result = row.result
    found: float | None = None
    sigma: Sigma | NoSigma = NoSigma(reason="fit_failed")
    if result is not None:
        values = {p.name: p.value for p in result.outcome.parameters}
        if parameter not in values:
            problem = f"the fit of {row.label!r} has no parameter {parameter!r}"
            raise FigureBuildError(problem, f"take one of {', '.join(values)}")
        if result.outcome.success:
            found = values[parameter]
            sigma = result.sigmas.of(parameter).sigma
    return SeriesItem(
        label=row.label,
        condition=condition,
        value=found,
        sigma=sigma,
        status="failed" if found is None else "ok",
    )


def _series_points(
    fitted: Sequence[tuple[float, float, Sigma | NoSigma]], label: str, colour: Hex
) -> tuple[PointsDraft, ...]:
    """Make the point layers of a series: with error bars, and without for items with no sigma.

    A layer has bars at all of its points or at none, so there are two. They look the same and
    one of them carries the legend text. A layer needs two points: a single one is given twice,
    at the same place, which draws as one marker.

    Args:
        fitted (Sequence[tuple[float, float, Sigma | NoSigma]]): Condition, value and uncertainty
            of each fitted item, in drawing order.
        label (str): What the parameter is.
        colour (Hex): The colour of both layers.

    Returns:
        tuple[PointsDraft, ...]: One or two layers; the one with error bars first.
    """
    barred = [(at, value, s.value) for at, value, s in fitted if isinstance(s, Sigma)]
    bare = [(at, value) for at, value, s in fitted if isinstance(s, NoSigma)]
    layers: list[PointsDraft] = []
    if barred:
        twice = barred * 2 if len(barred) == 1 else barred
        x, y, bars = zip(*twice, strict=True)
        layers.append(PointsDraft(x=x, y=y, y_err=bars, color=colour, label=label))
    if bare:
        twice_bare = bare * 2 if len(bare) == 1 else bare
        x_bare, y_bare = zip(*twice_bare, strict=True)
        name = None if layers else label
        layers.append(PointsDraft(x=x_bare, y=y_bare, color=colour, label=name))
    return tuple(layers)


def parameter_series(  # noqa: PLR0913  # labels and units are keywords of one figure
    items: Sequence[SeriesItem],
    *,
    parameter_label: str,
    condition_label: str,
    parameter_unit: str | None = None,
    condition_unit: str | None = None,
    target: Target = NEUTRAL,
) -> FigureSpec:
    """Plot one fitted parameter against the condition of each item.

    Only `Points` and `Text` layers are used. The items are ordered by their condition value
    (stable for equal values) and nothing else orders them. An item that fitted with a sigma
    gets an error bar; one that fitted without gets a point without a bar and a note that names
    the reason; a failed item gets only a note at its position, at the bottom of the axes if it
    has no value. No item is dropped without a mark. The notes are kept inside the axes.

    Args:
        items (Sequence[SeriesItem]): The fitted items, each with a condition value.
        parameter_label (str): What the parameter is.
        condition_label (str): What the condition is.
        parameter_unit (str | None): Unit of the parameter; None draws a style warning.
        condition_unit (str | None): Unit of the condition; None draws a style warning.
        target (Target): Size, type and palette.

    Returns:
        FigureSpec: One panel, the fitted items as one or two `Points` layers, with and without
            error bars (`_series_points`), and one `Text` note per failed or sigma-less item.

    Raises:
        FigureBuildError: If there is no item, an item has no condition value, or fewer than
            two items fitted.
    """
    if not items:
        problem = "the series has no items"
        raise FigureBuildError(problem, "pass at least one item per condition value")
    placed: list[tuple[float, SeriesItem]] = []
    for item in items:
        if item.condition is None:
            problem = (
                f"item {item.label!r} has no value of the condition {condition_label!r}, "
                "so it has no place on the axis"
            )
            raise FigureBuildError(
                problem, "give every item the value of the condition it was measured at"
            )
        placed.append((item.condition, item))
    placed.sort(key=lambda pair: pair[0])
    fitted = [
        (at, item.value, item.sigma)
        for at, item in placed
        if item.status == "ok" and item.value is not None
    ]
    if len(fitted) < _MIN_POINTS:
        problem = f"only {len(fitted)} item(s) fitted, of {len(items)}"
        raise FigureBuildError(problem, "a series needs two fitted items; check the failed fits")
    points = _series_points(fitted, parameter_label, target.palette[0])
    noted = [(at, item, text) for at, item in placed if (text := _series_note(item)) is not None]
    bottom = min(value for _, value, _ in fitted)
    notes = tuple(
        TextDraft(x=at, y=bottom if item.value is None else item.value, text=text, color=REFERENCE)
        for at, item, text in noted
    )
    at_floor = frozenset(k for k, (_, item, _) in enumerate(noted) if item.value is None)
    panel = PanelDraft(
        x=_axis(condition_label, condition_unit),
        y=_axis(parameter_label, parameter_unit),
        layers=(*points, *notes),
    )
    draft = FigureDraft(
        panels=(panel,),
        description=(
            f"{parameter_label} against {condition_label}, {len(fitted)} fitted of "
            f"{len(items)} items, {len(notes)} noted"
        ),
    )
    return keep_notes_inside(build(draft, target), 0, at_floor)


def _series_note(item: SeriesItem) -> str | None:
    """Word the note an item needs so that it is not read as a plain result.

    Args:
        item (SeriesItem): The item.

    Returns:
        str | None: None for a fitted item with a sigma; else its label and what is missing.
    """
    if item.status == "failed":
        return f"{item.label}: fit failed"
    if isinstance(item.sigma, NoSigma):
        return f"{item.label}: no \u03c3 ({item.sigma.reason})"
    return None


class EquationParameter(BaseModel):
    """One fitted parameter an equation text shows, with its uncertainty.

    Attributes:
        name (str): The name as the template writes it, e.g. ``A1``; an ASCII identifier, so a
            name that no template could match is refused (``mu``, not ``\u03bc``).
        value (FiniteFloat): The fitted value.
        sigma (Sigma | NoSigma): The standard uncertainty, or why there is none.
        unit (str | None): Unit of value and sigma; None for none.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    value: FiniteFloat
    sigma: Sigma | NoSigma
    unit: str | None = None


def equation_text(  # noqa: PLR0913  # the anchor and the look are keywords of one layer
    template: str,
    parameters: Sequence[EquationParameter],
    *,
    x: FiniteFloat,
    y: FiniteFloat,
    style: Style = "paren",
    anchor: Literal["left", "center", "right"] = "left",
    color: Hex | None = REFERENCE,
) -> TextDraft:
    """Write an equation or results box as a `Text` layer, values resolved.

    Every name of the template that is a parameter becomes
    ``render(format_value(value, sigma), style)``; a name is matched whole, so ``A1`` never
    matches inside ``A10``. Text that is no parameter name stays as written. The values are
    resolved here, so the figure digest changes when a value changes; no
    number is formatted any other way.

    Args:
        template (str): The equation, e.g. ``"A1 + A10 * exp(-t / tau)"``.
        parameters (Sequence[EquationParameter]): The parameters to show.
        x (FiniteFloat): Anchor of the text in data units.
        y (FiniteFloat): Anchor of the text in data units.
        style (Style): ``paren`` or ``plusminus``; ``columns`` joins by a tab and is refused.
        anchor (Literal['left', 'center', 'right']): Horizontal alignment.
        color (Hex | None): Colour of the text or None; default the reference grey.

    Returns:
        TextDraft: The layer, to be added to a panel.

    Raises:
        FigureBuildError: If the template is blank, two parameters share a name, or the style is
            ``columns``.
    """
    if not template.strip():
        problem = "the equation template is empty"
        raise FigureBuildError(problem, "write the equation with the parameter names in it")
    if style == "columns":
        problem = "the columns style joins value and sigma by a tab and does not fit an equation"
        raise FigureBuildError(problem, "use style 'paren' or 'plusminus'")
    names = [parameter.name for parameter in parameters]
    if len(set(names)) != len(names):
        problem = "two parameters of the equation share a name"
        raise FigureBuildError(problem, "give every parameter one entry")
    shown = {
        parameter.name: render(
            format_value(parameter.value, parameter.sigma, unit=parameter.unit), style
        )
        for parameter in parameters
    }

    def resolve(token: re.Match[str]) -> str:
        return shown.get(token.group(0), token.group(0))

    return TextDraft(x=x, y=y, text=_IDENTIFIER.sub(resolve, template), anchor=anchor, color=color)
