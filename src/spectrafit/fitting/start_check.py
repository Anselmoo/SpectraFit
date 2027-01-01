r"""Repeat one fit from other start values and say whether one ends clearly lower.

A least-squares fit walks downhill from its start values and stops in the first minimum. "Success"
says that it stopped cleanly, not that no lower minimum exists. `check_starts` solves the same
problem again from `OTHER_STARTS` shifted sets of start values and compares the ends.

Each set shifts every free position by up to `POSITION_SHIFT` of the axis range of the fitted
points and multiplies every free width by up to `WIDTH_FACTOR` either way. All other start values,
the fixed parameters, the ties and the bounds stay as the user gave them; a shifted value is put
strictly inside its bounds. The shifts are points of an additive recurrence: with :math:`d`
shifted parameters and :math:`\varphi_d` the positive root of :math:`x^{d+1} = x + 1`, set
:math:`k` has the coordinates :math:`(1/2 + k \varphi_d^{-j}) \bmod 1` for :math:`j = 1 \dots d`.
They fill the box evenly, hold no random number and are the same on every call. The positions come
first and then the widths, each sorted by name, so the order of the components does not matter.

A repeat counts only where the engine reports success, every width is positive and no peak became
narrower than one step of the axis: such a spike follows one noisy point and is no better answer.
It is clearly better where its :math:`\chi^2` is more than `CLEARLY_LOWER` below that of the
fit. Data without errors have no :math:`\chi^2`; there the residual sums of squares are divided by
the noise variance of the better fit, its residual sum of squares over its degrees of freedom. The
standard deviation of that noise is at least `EXACT_FIT` of the range of the values, so two ends of
data without noise that differ in the last digits only are no finding.

The check only looks: `with_start_check` puts its outcome beside the result, whose fields, JSON and
content id stay the same. It misses minima its few starts do not reach, so finding nothing is no
proof. `spectrafit.fitting.run.fit_spectrum`, series, joint fits and the replay never run it.
"""

import logging
import math
import sys
from collections.abc import Mapping
from typing import Final

from pydantic import BaseModel

from spectrafit.errors import SpectraFitError, describe
from spectrafit.fitting.engine import Engine, default_engine
from spectrafit.fitting.types import (
    BetterStart,
    EngineOutcome,
    FitData,
    FitRequest,
    FitResult,
    JointFitResult,
    NamedValue,
    StartCheck,
    _grid_step,
)
from spectrafit.model.components import (
    ComponentModel,
    FitModel,
    ParameterSpec,
    component_parameters,
    nonpositive_widths,
    qualified,
    width_rules,
)

_LOG = logging.getLogger(__name__)

METHOD_ID: Final = "other-starts-check"

OTHER_STARTS: Final = 8
"""How many other sets of start values are tried."""

POSITION_SHIFT: Final = 0.1
"""The largest shift of a position, as a part of the axis range of the fitted points."""

WIDTH_FACTOR: Final = 2.0
"""The largest factor on a width, up or down."""

CLEARLY_LOWER: Final = 10.0
"""How much lower the chi2 of a repeat must be, more than which counts as clearly better."""

EXACT_FIT: Final = 1e-6
"""The smallest estimated noise, as a part of the range of the fitted values."""

_INSIDE: Final = 1e-6
"""The distance of a shifted start from a bound, in axis ranges or in start widths."""

SINGLE_FITS_ONLY: Final = (
    "not repeated from other start values; that check is made for single fits only"
)
"""What a series or a joint fit says beside its result."""


def shifted_positions(component: ComponentModel) -> tuple[str, ...]:
    """Name the parameters of a component that are positions on the axis.

    A position is a shape parameter in units of the axis that is no width. A component without a
    width has none, because a decay time or a term of a rational function is measured from zero and
    not from a place; the one exception is an onset, which states no feature scale since its
    curve has no length of its own. The vertex of a parabola is no shape parameter: a parabola is
    linear in its three coefficients and has a single minimum.

    Args:
        component (ComponentModel): The component.

    Returns:
        tuple[str, ...]: Unqualified names, in the order of the component.
    """
    widths = {rule.parameter for rule in width_rules(component)}
    scales = dict(component.FEATURE_SCALES)
    return tuple(
        name
        for name, dimension in component.DIMENSIONS
        if dimension == "axis"
        and name in component.SHAPE
        and name not in widths
        and (widths or scales[name] is None)
    )


def shifted_widths(component: ComponentModel) -> tuple[str, ...]:
    """Name the parameters of a component that are widths of a line.

    Args:
        component (ComponentModel): The component.

    Returns:
        tuple[str, ...]: Unqualified names of its `width_rules`, a width relative to the position
            included.
    """
    return tuple(rule.parameter for rule in width_rules(component))


def _spread(sets: int, dimension: int) -> tuple[tuple[float, ...], ...]:
    """Give evenly spread points of the unit cube, the same ones on every call.

    Args:
        sets (int): How many points.
        dimension (int): Coordinates of a point, at least 1.

    Returns:
        tuple[tuple[float, ...], ...]: The points of the additive recurrence, each coordinate in
            [0, 1).

    Examples:
        >>> [round(point[0], 3) for point in _spread(3, 1)]
        [0.118, 0.736, 0.354]
    """
    root = 2.0
    for _ in range(50):
        root = math.pow(1.0 + root, 1.0 / (dimension + 1))
    steps = [math.pow(root, -j) for j in range(1, dimension + 1)]
    return tuple(tuple((0.5 + k * step) % 1.0 for step in steps) for k in range(1, sets + 1))


def _inside(spec: ParameterSpec, value: float, margin: float) -> float:
    """Put a shifted start strictly inside the bounds of its parameter.

    Args:
        spec (ParameterSpec): The parameter as the user gave it.
        value (float): The shifted start.
        margin (float): The distance to keep from a bound; positive.

    Returns:
        float: The value, moved to ``margin`` inside a bound it crosses or to the next number;
            the middle of bounds too close for that; the user's own start where no number lies
            between the bounds.
    """
    low = -math.inf if spec.min is None else spec.min
    high = math.inf if spec.max is None else spec.max
    first = max(low + margin, math.nextafter(low, math.inf))
    last = min(high - margin, math.nextafter(high, -math.inf))
    if first < last:
        return min(max(value, first), last)
    middle = 0.5 * low + 0.5 * high
    return middle if low < middle < high else spec.value


def _axis_range(data: FitData) -> float:
    left_out = set(data.masked)
    used = [x for i, x in enumerate(data.x) if i not in left_out]
    return max(used) - min(used)


def _smallest_noise(data: FitData) -> float:
    """Give the smallest noise an estimate from the residuals may have.

    Args:
        data (FitData): The spectrum.

    Returns:
        float: `EXACT_FIT` of the range of the fitted values, of their size where all are equal.
    """
    left_out = set(data.masked)
    used = [y for i, y in enumerate(data.y) if i not in left_out]
    return EXACT_FIT * ((max(used) - min(used)) or abs(used[0]))


def _free(model: FitModel, *, widths: bool) -> dict[str, ParameterSpec]:
    """Find the free positions or the free widths of a model.

    Args:
        model (FitModel): The model with the user's start values.
        widths (bool): Whether to find the widths; else the positions.

    Returns:
        dict[str, ParameterSpec]: The specs by qualified name, sorted by name.
    """
    found: dict[str, ParameterSpec] = {}
    for component in model.components:
        specs = dict(component_parameters(component))
        names = shifted_widths(component) if widths else shifted_positions(component)
        found |= {qualified(component, name): specs[name] for name in names if specs[name].vary}
    return dict(sorted(found.items()))


def _with_starts(model: FitModel, starts: Mapping[str, float]) -> FitModel:
    """Give a model other start values.

    Args:
        model (FitModel): The model.
        starts (Mapping[str, float]): New start values by qualified name, inside the bounds.

    Returns:
        FitModel: The model with these starts and everything else as before, ties included.
    """
    components: list[ComponentModel] = []
    for component in model.components:
        moved = {
            name: spec.model_copy(update={"value": starts[qualified(component, name)]})
            for name, spec in component_parameters(component)
            if qualified(component, name) in starts
        }
        components.append(component.model_copy(update=moved) if moved else component)
    return model.model_copy(update={"components": tuple(components)})


def other_starts(request: FitRequest) -> tuple[Mapping[str, float], ...]:
    """Make the other sets of start values of a fit.

    Args:
        request (FitRequest): The fit with the user's start values.

    Returns:
        tuple[Mapping[str, float], ...]: `OTHER_STARTS` sets, each with the start of every free
            position and width by qualified name; empty for a model without either. A width that
            starts at 0 has no factor and stays there.
    """
    span = _axis_range(request.data)
    positions, widths = (
        _free(request.model, widths=False),
        _free(request.model, widths=True),
    )
    if not positions and not widths:
        return ()
    sets: list[Mapping[str, float]] = []
    for point in _spread(OTHER_STARTS, len(positions) + len(widths)):
        shifts = [2.0 * coordinate - 1.0 for coordinate in point]
        moved = {
            name: _inside(spec, spec.value + shift * POSITION_SHIFT * span, _INSIDE * span)
            for (name, spec), shift in zip(positions.items(), shifts, strict=False)
        }
        moved |= {
            name: _inside(spec, spec.value * WIDTH_FACTOR**shift, _INSIDE * abs(spec.value))
            if spec.value != 0.0
            else 0.0
            for (name, spec), shift in zip(widths.items(), shifts[len(positions) :], strict=True)
        }
        sets.append(moved)
    return tuple(sets)


def _collapsed_lines(
    model: FitModel, ends: Mapping[str, float], step: float | None
) -> frozenset[str]:
    """Name the lines that ended narrower than one step of the axis.

    Such a line sits on one point, so it follows the noise of that point or a bad reading. An edge
    may be that sharp: it still separates the points on its two sides.

    Args:
        model (FitModel): The model.
        ends (Mapping[str, float]): The fitted values by qualified name.
        step (float | None): The step of the axis; None names no line.

    Returns:
        frozenset[str]: The ids of the peaks whose full width at half maximum is below the step;
            two half widths count with their mean, the two widths of a Voigt line with their sum,
            which is never below its true width.
    """
    found: set[str] = set()
    for component in model.components:
        rules = width_rules(component)
        if step is None or component.ROLE != "peak" or not rules:
            continue
        total = 0.0
        for rule in rules:
            place = rule.relative_to
            scale = 1.0 if place is None else ends[qualified(component, place)]
            total += rule.fwhm * abs(ends[qualified(component, rule.parameter)] * scale)
        if total / sum(not rule.zero_is_a_limit for rule in rules) < step:
            found.add(component.id)
    return frozenset(found)


def _repeat(solver: Engine, fit: FitResult, starts: Mapping[str, float]) -> EngineOutcome | None:
    """Solve the fit again from other start values.

    Args:
        solver (Engine): The engine.
        fit (FitResult): The fit.
        starts (Mapping[str, float]): The other start values.

    Returns:
        EngineOutcome | None: The end point; None where it cannot count: the engine refuses the
            start or reports no success, a width ended at or below zero, or a line that the fit
            shows wider ended narrower than one step of the axis.
    """
    request = fit.request
    again = request.model_copy(update={"model": _with_starts(request.model, starts)})
    try:
        outcome = solver.solve(again)
    except (SpectraFitError, ValueError) as error:
        _LOG.debug("a repeat from other start values failed: %s", describe(error))
        return None
    ends = {p.name: p.value for p in outcome.parameters}
    if not outcome.success or nonpositive_widths(request.model, ends):
        return None
    step = _grid_step(request.data)
    shown = _collapsed_lines(request.model, {p.name: p.value for p in fit.outcome.parameters}, step)
    return outcome if _collapsed_lines(request.model, ends, step) <= shown else None


def _gain(fit: FitResult, repeat: EngineOutcome) -> float:
    """Say how much lower a repeat ends than the fit.

    Args:
        fit (FitResult): The fit.
        repeat (EngineOutcome): The end of a repeat.

    Returns:
        float: The difference in chi2; without errors of the data the difference of the residual
            sums of squares over the noise variance the better of the two leaves.
    """
    lower = fit.outcome.rss - repeat.rss
    if fit.request.data.sigma is not None:
        return lower
    better = repeat if lower > 0.0 else fit.outcome
    variance = max(better.rss / max(better.dof, 1), _smallest_noise(fit.request.data) ** 2)
    return min(lower / variance, sys.float_info.max) if variance > 0.0 else 0.0


def check_starts(fit: FitResult, *, engine: Engine | None = None) -> StartCheck:
    """Repeat a fit from other start values and compare where the repeats end.

    Args:
        fit (FitResult): The fit; it is read and never changed.
        engine (Engine | None): The solver; None uses spectrafit-core.

    Returns:
        StartCheck: How many starts were tried and ended, and the lowest one if it is clearly
            better; or the reason why no check was made.
    """
    request = fit.request
    units = fit.parameter_units
    positions = _free(request.model, widths=False)
    if fit.stationarity.chi2 is None:
        return StartCheck(tried=0, ended=0, free_positions=len(positions), not_made="no_chi2")
    sets = other_starts(request)
    if not sets:
        return StartCheck(tried=0, ended=0, free_positions=0, not_made="nothing_to_shift")
    if _axis_range(request.data) <= 0.0:
        return StartCheck(tried=0, ended=0, free_positions=len(positions), not_made="no_axis_range")
    solver = default_engine() if engine is None else engine
    ended = [
        (starts, outcome)
        for starts in sets
        if (outcome := _repeat(solver, fit, starts)) is not None
    ]
    better: BetterStart | None = None
    if ended:
        starts, lowest = min(ended, key=lambda pair: pair[1].rss)
        gain = _gain(fit, lowest)
        if gain > CLEARLY_LOWER:
            ends = {p.name: p.value for p in lowest.parameters}
            better = BetterStart(
                chi2=fit.outcome.rss,
                better_chi2=lowest.rss,
                gain=gain,
                noise_estimated=request.data.sigma is None,
                starts=_named(starts, units),
                positions=_named({name: ends[name] for name in positions}, units),
            )
            _LOG.info("%s", better.text)
    return StartCheck(
        tried=len(sets), ended=len(ended), free_positions=len(positions), better=better
    )


def _named(values: Mapping[str, float], units: Mapping[str, str]) -> tuple[NamedValue, ...]:
    return tuple(
        NamedValue(
            name=name, value=value, unit="" if units.get(name) in {None, "1"} else units[name]
        )
        for name, value in values.items()
    )


def with_start_check[O: BaseModel](output: O) -> O:
    """Check the start values of a single fit; what every door calls on the fit it shows.

    Args:
        output (O): What a step returned.

    Returns:
        O: For a `FitResult` a copy with the outcome of `check_starts` beside it, the same in every
            field; any other output unchanged.
    """
    if not isinstance(output, FitResult):
        return output
    return output.with_start_check(check_starts(output))


def start_check_text(output: BaseModel) -> str | None:
    """Say what the check found for an output, or that a joint fit has none.

    Args:
        output (BaseModel): What a door shows.

    Returns:
        str | None: `StartCheck.text` of a checked fit, `SINGLE_FITS_ONLY` for a joint fit; None
            for a fit nobody checked and for every other output.
    """
    if isinstance(output, JointFitResult):
        return SINGLE_FITS_ONLY
    if isinstance(output, FitResult) and output.start_check is not None:
        return output.start_check.text
    return None
