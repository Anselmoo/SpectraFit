r"""Where raw counts are too low for the ``sqrt(max(y, 1))`` weighting.

The weighting takes the variance of a point from the count itself. A count that happens to be low
gets a small sigma and a large weight, so the fitted curve lies below the truth; the lower the
counts, the more. The size of this follows from the Poisson distribution alone. For an expected
count :math:`\mu` a point adds, with :math:`w = 1 / \max(y, 1)`,

.. math:: \bar w(\mu) = E[w], \qquad \bar g(\mu) = E[(y - \mu)\, w] = 1 - e^{-\mu} - \mu \bar w(\mu)

to the normal equations, and :math:`\bar g` is not 0 as it would be for a sigma known beforehand.
To first order the fit therefore ends a step

.. math:: \delta = (J^T \bar W J)^{-1} J^T \bar g

away from the truth, with :math:`J` the model Jacobian at the endpoint. `low_counts_warning` moves
every component by that step and compares the area between its two curves with the area under it, so
a shift of height, width and position counts.

A fitted background level is low by about one count whatever its height. That is much or little
measured by its error bar, which shrinks with the number of points: over 201 points a level of 20 is
three error bars low and one of 1000 less than half of one. So a background is judged by its own
error bar, `ERROR_BAR_LIMIT`, and by the area: with `SHIFT_LIMIT` where the model has no
peak or edge that the fit moves, with the wider `BACKGROUND_LIMIT` beside one. Beside any other
moving component the area under a background counts as one count per point at least: a level of
about zero is off by a small part of a count, which is much only as a fraction of itself.

For a peak the limit is `SHIFT_LIMIT`. Measured on a Gaussian over 201 points, 10 widths to each
side, 500 seeds per rung: the area is 26 to 28 % too small at 5 counts in the top and 8 to 9 % at 20
counts on a background of 0 or 5 %, and the predicted shift is above 8 % in 99 % of those fits; from
100 counts on a 20 % background the bias is below 1 % and the prediction below 0.2 %. A limit on the
counts in the top alone does not work: a Lorentzian with 100 counts on no background is 6 % too
small through its long tails, a Gaussian only from 40 counts down by 5 %.

The prediction is the bias of the weighting only. With few points in a narrow peak the fit has a
further bias of its own, which this module does not see. Counts averaged with equal weights have
less bias than predicted, so there the warning errs on the safe side.

Data without the declaration get the same bias from the same sigma. `_look_like_counts` finds them,
and the warning then says that this is a guess. Nothing else changes: no sigma, no fitted
value, no stored declaration. The errors must be the root of the count to the last bit, so it is
silent for a sigma column rounded in a text file or kept in single precision, for scaled or averaged
counts, for summed counts whose sigma was propagated, and where one spectrum of a joint fit has
another sigma. Where a user leaves the points without a count out, the prediction still counts them.

In a joint fit every spectrum is judged on its own points, with its own components beside it, as if
fitted alone. Only the step :math:`\delta` is that of the whole fit, so a parameter that is shared
has the step all its spectra give together, not that of one alone.

K. J. Mighell, Astrophys. J. 518, 380 (1999), doi:10.1086/307253.
"""

import logging
import math
from collections.abc import Collection, Mapping
from types import MappingProxyType
from typing import Final

import numpy as np
from pydantic import BaseModel, ConfigDict

from spectrafit.fitting.engine import Engine, Vector
from spectrafit.fitting.linearisation import Linearisation
from spectrafit.fitting.stable_algebra import gram, least_squares, times
from spectrafit.fitting.stationarity import held_names
from spectrafit.fitting.types import FitData, FitError, LowCountsWarning
from spectrafit.model.components import (
    ComponentModel,
    ConstantBackground,
    FitModel,
    apply_ties,
    component_parameters,
    qualified,
)
from spectrafit.project.uncertainty import plain_number

_LOG: Final = logging.getLogger(__name__)

METHOD_ID: Final = "low-counts-weighting-shift"

SHIFT_LIMIT: Final = 0.04
"""Predicted shift above which a fit of declared counts warns, as a fraction of the area.

The bias to catch is 5 %; one percentage point is left for the scatter of the prediction between two
spectra of one sample, so a fit at 5 % still warns."""

BACKGROUND_LIMIT: Final = 0.1
"""The limit of the area under a background beside a peak or an edge that the fit moves; from here
on the warning speaks of the area and not only of the error bar."""

ERROR_BAR_LIMIT: Final = 0.4
r"""Largest predicted shift of a background without a warning, in its own error bars.

An estimate that is :math:`b` error bars off has a 68 % interval that holds the truth with
probability :math:`\Phi(1 - b) - \Phi(-1 - b)`. The coverage band of `spectrafit.synthetic.gate`
starts at 0.64; the interval reaches it up to :math:`b = 0.42642`, rounded down here."""

_NO_NAMES: Final[Mapping[str, str]] = MappingProxyType({})
"""Every component is shown by its own id."""

_NO_POINTS: Final[Mapping[str, slice]] = MappingProxyType({})
"""Every component is seen at all points: the fit of one spectrum."""

_ALL_POINTS: Final = slice(None)

_NAMED: Final = 5
"""Components of a joint fit that a part of the sentence names; the others are counted there."""

_GUESS: Final = (
    "these values look like raw counts with errors from the root of the count, but are not "
    "declared as counts; if they are, "
)
"""How the message starts for data without the declaration."""

_UNTIL_POISSON: Final = (
    'read them with noise="counts" and without a sigma column; this alone does not remove the '
    "shift, and SpectraFit has no Poisson fit, so count longer, or sum neighbouring points before "
    "the fit (regrid with bin_sum), which makes it smaller"
)
"""What such a message advises. The sum reduces the shift only while the peak stays resolved; the
declaration comes first because the regrid keeps it, so the fit of the sum is judged as well."""

_BARS: Final = ("read", "their error bars allow")
"""The verb and the bars of a sentence about more than one background."""

_SEVERAL: Final = "backgrounds named here read up to"
"""The subject and the verb where more than one background is over the limit of its area. The names
stand in the clause before, and every component is named once."""

_WHY_LOW: Final = "because raw counts are weighted by themselves"
"""Why a background reads low."""

_STEADY: Final = (
    f"; no peak or edge is expected to shift by more than {ERROR_BAR_LIMIT} of its error bar"
)
"""What is said of the signals beside a background where the prediction leaves them in place."""

_NO_POISSON_FIT: Final = "a Poisson fit would remove this shift, but SpectraFit does not have one"
"""The lasting remedy, named to a user who has declared the counts already."""

_ONE_COUNT: Final = (0.75, 1.5)
"""Shifts in counts that the message calls one count."""

_SERIES_BELOW: Final = 50.0
"""Expected count up to which `expected_weighting` adds the Poisson series."""

_SERIES_TERMS: Final = 200
"""Terms of that series: the Poisson tail beyond 200 is below 1e-50 at a mean of 50."""

_ASYMPTOTIC_TERMS: Final = 20
"""Terms of the asymptotic series above; the first one left out is below 1e-15 of the sum."""

_PROBE: Final = 1e-3
"""Fraction of the predicted step over which a component is differenced."""


def expected_weighting(mu: Vector) -> tuple[Vector, Vector]:
    r"""Return :math:`E[1/\max(y,1)]` and :math:`E[(y-\mu)/\max(y,1)]` of Poisson counts.

    The first is :math:`e^{-\mu}(1 + \sum_{k \ge 1} \mu^k / (k\,k!))`, summed up to a mean of 50
    and taken from its asymptotic series :math:`\sum_j j!/\mu^{j+1}` above. The second
    follows as :math:`1 - e^{-\mu}` minus :math:`\mu` times the first; above 50 its own series
    :math:`-\sum_{j \ge 1} j!/\mu^j` avoids the difference of two numbers near 1.

    Args:
        mu (Vector): Expected counts; a negative one, where a model dips below 0, counts as 0.

    Returns:
        tuple[Vector, Vector]: The expected weight and the expected weighted deviation.

    Examples:
        >>> weight, deviation = expected_weighting(np.array([0.0, 1000.0]))
        >>> [round(float(v), 6) for v in (*weight, *deviation)]
        [1.0, 0.001001, 0.0, -0.001002]
    """
    mean = np.maximum(mu, 0.0)
    low = np.minimum(mean, _SERIES_BELOW)
    term = np.exp(-low)
    weight = term.copy()
    for k in range(1, _SERIES_TERMS):
        term = term * low / k
        weight += term / k
    deviation = -np.expm1(-low) - low * weight
    high = mean > _SERIES_BELOW
    inverse = 1.0 / np.maximum(mean, _SERIES_BELOW)
    part = inverse.copy()
    tail = np.zeros_like(mean)
    for j in range(1, _ASYMPTOTIC_TERMS):
        part = part * inverse * j
        tail += part
    return np.where(high, inverse + tail, weight), np.where(high, -mean * tail, deviation)


def _step(lin: Linearisation) -> dict[str, float]:
    """Return how far the weighting is expected to move each free parameter.

    Parameters held at a bound do not move, and masked points carry no row.

    Args:
        lin (Linearisation): The model linearised at the endpoint, of data with a sigma.

    Returns:
        dict[str, float]: The step by qualified name, without the held and excluded parameters.
    """
    held = set(held_names(lin))
    moving = [k for k, (name, _, _) in enumerate(lin.plan) if name not in held]
    used = np.ones(len(lin.f0), dtype=np.bool_)
    used[list(lin.data.masked)] = False
    if not moving or lin.data.sigma is None:
        return {}
    sigma = np.array(lin.data.sigma, dtype=np.float64)[used]
    jacobian = lin.jacobian_array()[np.ix_(used, moving)] * sigma[:, None]
    weight, deviation = expected_weighting(np.array(lin.f0, dtype=np.float64)[used])
    root = np.sqrt(weight)
    rows = jacobian * root[:, None]
    norm = np.sqrt(np.sum(rows * rows, axis=0))
    norm = np.where(norm > 0.0, norm, 1.0)
    scaled = least_squares(rows / norm, deviation / root)
    names = [lin.plan[k][0] for k in moving]
    return dict(zip(names, (scaled / norm).tolist(), strict=True))


def _in_error_bars(lin: Linearisation, step: Mapping[str, float], names: Collection[str]) -> float:
    """Return the largest predicted shift of some parameters, or of their curve, in error bars.

    The error bars are those of a fit with the declared sigma as it is. The curve is judged at
    every point as well, because the parameters of a sloped background share an offset that none of
    them shows alone.

    Args:
        lin (Linearisation): The model linearised at the endpoint.
        step (Mapping[str, float]): The predicted step of the free parameters (`_step`).
        names (Collection[str]): The parameters, those of one component.

    Returns:
        float: The largest ratio; 0 if none of the parameters moves.
    """
    columns = [k for k, (name, _, _) in enumerate(lin.plan) if name in step]
    own = [i for i, k in enumerate(columns) if lin.plan[k][0] in names]
    if not own or lin.data.sigma is None:
        return 0.0
    white = lin.jacobian_array()[:, columns]
    norm = np.sqrt(np.sum(white * white, axis=0))
    norm = np.where(norm > 0.0, norm, 1.0)
    covariance = np.linalg.pinv(gram(white / norm, white / norm)) / np.outer(norm, norm)
    moved = np.array([step[lin.plan[k][0]] for k in columns])[own]
    rows = np.vstack([np.eye(len(own)), white[:, own]])
    deviation = np.sqrt(
        np.maximum(np.sum(times(rows, covariance[np.ix_(own, own)]) * rows, axis=1), 0.0)
    )
    known = deviation > 0.0
    return float(np.max(np.abs(times(rows, moved))[known] / deviation[known], initial=0.0))


def _curve(
    solver: Engine, component: ComponentModel, data: FitData, values: Mapping[str, float]
) -> Vector:
    """Evaluate one component alone.

    Args:
        solver (Engine): The engine of the fit.
        component (ComponentModel): The component.
        data (FitData): The abscissa.
        values (Mapping[str, float]): A value for every parameter of the whole model.

    Returns:
        Vector: The component at every point.
    """
    own = {
        name: values[name]
        for name in (qualified(component, p) for p, _ in component_parameters(component))
    }
    return solver.evaluate(FitModel(components=(component,)), data, own)


def _in_counts(curves: tuple[Vector, Vector, Vector]) -> float:
    """Return the mean predicted shift of a component's curve, in counts; negative if it reads low.

    Args:
        curves (tuple[Vector, Vector, Vector]): The component at the points of its spectrum with
            the values below, at and above the endpoint, `_PROBE` of the step apart.

    Returns:
        float: The shift.
    """
    below, _, above = curves
    return float(np.mean(above - below)) / (2.0 * _PROBE)


def _shift(x: Vector, curves: tuple[Vector, Vector, Vector], *, floor: float) -> float:
    """Return the predicted shift of one component as a fraction of the area under it.

    The area is taken along the axis of its spectrum alone: on the joined axis of a joint fit the
    points of the other spectra lie between its own.

    Args:
        x (Vector): The axis of the spectrum, in any order.
        curves (tuple[Vector, Vector, Vector]): As for `_in_counts`.
        floor (float): The least area to compare with, in counts per point over the whole axis.

    Returns:
        float: The area between the moved and the fitted curve over the area under the fitted
            one; 0 for a component that is zero on the axis.
    """
    below, at, above = curves
    order = np.argsort(x, kind="stable")
    area = max(
        float(np.trapezoid(np.abs(at[order]), x[order])), floor * float(x[order[-1]] - x[order[0]])
    )
    moved = float(np.trapezoid(np.abs(above - below)[order], x[order])) / (2.0 * _PROBE)
    return moved / area if area > 0.0 else 0.0


def _moving(model: FitModel, values: Mapping[str, float], moved: Mapping[str, float]) -> set[str]:
    """Return the components that the predicted step moves, ties included.

    Args:
        model (FitModel): The fitted model.
        values (Mapping[str, float]): The values of the whole model at the endpoint.
        moved (Mapping[str, float]): The values beside the endpoint.

    Returns:
        set[str]: The ids; a component whose parameters are all fixed or held is not among them.
    """
    return {
        component.id
        for component in model.components
        for name in (qualified(component, p) for p, _ in component_parameters(component))
        if moved[name] != values[name]
    }


def _look_like_counts(data: FitData) -> bool:
    r"""Tell whether data without a declaration look like raw counts weighted by themselves.

    Every point the fit uses must have a whole value of at least 0 and the sigma
    :math:`\sqrt{\max(y, 1)}`, the float64 value `spectrafit.reading.counts.counting_sigma` gives.
    IEEE 754 rounds a square root correctly, so NumPy, `math.sqrt` and a file written in full
    precision agree to the last bit and no tolerance is needed. The sigma must also differ between
    points: values of 0 and 1 have the root 1 everywhere, as has data with a constant sigma of 1.

    Args:
        data (FitData): The data; for a joint fit the points of all spectra.

    Returns:
        bool: True if all of this holds; False without a sigma or without a point in use.
    """
    if data.sigma is None:
        return False
    used = np.ones(len(data.y), dtype=np.bool_)
    used[list(data.masked)] = False
    y = np.array(data.y, dtype=np.float64)[used]
    sigma = np.array(data.sigma, dtype=np.float64)[used]
    whole = (y >= 0.0) & (np.floor(y) == y)
    root = sigma == np.sqrt(np.maximum(y, 1.0))
    return bool(np.all(whole & root) and np.unique(sigma).size > 1)


def low_counts_warning(
    solver: Engine,
    lin: Linearisation,
    model: FitModel,
    names: Mapping[str, str] = _NO_NAMES,
    points: Mapping[str, slice] = _NO_POINTS,
) -> LowCountsWarning | None:
    """Warn where counts are too low for their weighting to leave a component in place.

    Counts are data declared as such, or data that look like it (`_look_like_counts`); the limits
    are the same and the message differs.

    Args:
        solver (Engine): The engine of the fit, which evaluates a component alone.
        lin (Linearisation): The model linearised at the endpoint.
        model (FitModel): The fitted model.
        names (Mapping[str, str]): The id to show for a component, by its id in the model; the id
            itself where there is none. Components of one shown id, the copies of a shared one, are
            named once, at the place of the first, with their largest shift.
        points (Mapping[str, slice]): For a joint fit the points of the spectrum of each component,
            by its id in the model. The message then names at most `_NAMED` components in a part
            and counts the rest; ``components`` holds all.

    Returns:
        LowCountsWarning | None: One warning that names the components whose predicted shift is
            above `SHIFT_LIMIT`, or `BACKGROUND_LIMIT` for a background beside a moving peak or
            edge, and the backgrounds shifted by more than `ERROR_BAR_LIMIT` of their error bar;
            None where there is none or the data are no counts. A component the engine cannot
            evaluate beside the endpoint is left unmeasured.
    """
    declared = lin.data.noise is not None
    if not declared and not _look_like_counts(lin.data):
        return None
    step = _step(lin)

    def beside(fraction: float) -> dict[str, float]:
        moved = {k: v + fraction * step.get(k, 0.0) for k, v in lin.endpoint.items()}
        return apply_ties(model, moved)

    sides = (beside(-_PROBE), beside(0.0), beside(_PROBE))
    moving = _moving(model, sides[1], sides[2])
    x = np.array(lin.data.x, dtype=np.float64)
    shifts: dict[str, float] = {}
    offsets: dict[str, tuple[float, float]] = {}
    readings: dict[str, float] = {}
    for component in model.components:
        background = type(component).ROLE == "background"
        own = points.get(component.id, _ALL_POINTS)
        beside_it = [
            type(c).ROLE
            for c in model.components
            if c.id in moving - {component.id} and points.get(c.id, _ALL_POINTS) == own
        ]
        signal = any(role != "background" for role in beside_it)
        limit = BACKGROUND_LIMIT if background and signal else SHIFT_LIMIT
        floor = 1.0 if background and beside_it else 0.0
        try:
            below, at, above = (_curve(solver, component, lin.data, v)[own] for v in sides)
        except FitError:
            _LOG.debug("the shift of %s by low counts could not be evaluated", component.id)
            continue
        curves = (below, at, above)
        shift = _shift(x[own], curves, floor=floor)
        if not math.isfinite(shift):
            continue
        name = names.get(component.id, component.id)
        if shift > limit:
            if background and shift > shifts.get(name, 0.0):
                readings[name] = _in_counts(curves)
            shifts[name] = max(shift, shifts.get(name, 0.0))
        elif background and shift > 0.0 and _bars(lin, step, component) > ERROR_BAR_LIMIT:
            offsets[name] = (shift, _in_counts(curves))
    offsets = {name: offset for name, offset in offsets.items() if name not in shifts}
    if not shifts and not offsets:
        return None
    others = [c for c in model.components if type(c).ROLE != "background" and c.id in moving]
    steady = bool(others) and all(_bars(lin, step, c) <= ERROR_BAR_LIMIT for c in others)
    shown = dict.fromkeys(names.get(c.id, c.id) for c in model.components)
    named = [name for name in shown if name in shifts or name in offsets]
    worst = max([*shifts.values(), *(shift for shift, _ in offsets.values())])
    most = _NAMED if points else len(named)
    flat = {names.get(c.id, c.id) for c in model.components if isinstance(c, ConstantBackground)}
    message = _message(
        {
            name: _Shifted(share=shift, constant=name in flat, counts=readings.get(name))
            for name, shift in shifts.items()
        },
        offsets,
        most=most,
        steady=steady and not shifts,
        declared=declared,
    )
    return LowCountsWarning(components=tuple(named), shift=worst, message=message)


def _bars(lin: Linearisation, step: Mapping[str, float], component: ComponentModel) -> float:
    """Return the predicted shift of one component in its error bars (`_in_error_bars`).

    Args:
        lin (Linearisation): The model linearised at the endpoint.
        step (Mapping[str, float]): The predicted step.
        component (ComponentModel): The component.

    Returns:
        float: The largest ratio of its free parameters and of its curve.
    """
    names = {qualified(component, name) for name, _ in component_parameters(component)}
    return _in_error_bars(lin, step, names)


class _Shifted(BaseModel):
    """A component whose predicted shift is above the limit of its area.

    Attributes:
        share (float): The shift as a fraction of the area.
        constant (bool): Whether it is a constant, which has a value but no area.
        counts (float | None): The mean shift in counts, negative if it reads low; None for a
            component that is no background.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    share: float
    constant: bool
    counts: float | None


def _listed(names: Collection[str], most: int) -> str:
    """Name components in a sentence.

    Args:
        names (Collection[str]): The names, in order.
        most (int): How many are named; the rest is counted.

    Returns:
        str: The names with commas, and the number of the others.
    """
    shown = ", ".join(list(names)[:most])
    return f"{shown} and {len(names) - most} more" if len(names) > most else shown


def _whole(shifts: Mapping[str, _Shifted]) -> str:
    """Name what the largest shift is a share of.

    Args:
        shifts (Mapping[str, _Shifted]): The components over the limit.

    Returns:
        str: The value for constants alone, the area otherwise; where both are shifted, the area
            with a word on the constant, whose share of its value is the same number.
    """
    constants = sum(shifted.constant for shifted in shifts.values())
    if not constants:
        return "the area"
    if constants < len(shifts):
        return "the area (for a constant: of its value)"
    return "its value" if constants == 1 else "their values"


def _amount(counts: Collection[float]) -> str:
    """Say how low the backgrounds read.

    Args:
        counts (Collection[float]): The shift of each in counts, at least one.

    Returns:
        str: The largest shift among them, as a plain number, and its direction.
    """
    size = max(counts, key=abs)
    low, high = _ONE_COUNT
    amount = "one count" if low <= abs(size) < high else f"{plain_number(abs(size))} counts"
    return f"about {amount} {'low' if size < 0.0 else 'high'}"


def _message(
    shifts: Mapping[str, _Shifted],
    offsets: Mapping[str, tuple[float, float]],
    *,
    most: int,
    steady: bool,
    declared: bool,
) -> str:
    """Write the one sentence of the warning.

    Data that only look like counts get a guess that says so, and what makes the shift smaller:
    more counts per point, by a longer measurement or by a sum of neighbouring points.

    A background over the limit of its area also gets its shift in counts: the shift is about one
    count from a few counts on, so the share of the area alone does not show where it comes from.

    Args:
        shifts (Mapping[str, _Shifted]): The components over the limit of the area.
        offsets (Mapping[str, tuple[float, float]]): The backgrounds over the limit of the error
            bar only, with their shift in counts second.
        most (int): Components a part of the sentence names; it counts the others.
        steady (bool): True if the prediction leaves every peak and edge within its error bar.
        declared (bool): Whether the data were declared as counts.

    Returns:
        str: The sentence.
    """
    parts: list[str] = []
    readings = [s.counts for s in shifts.values() if s.counts is not None]
    if shifts:
        share = max(shifted.share for shifted in shifts.values())
        text = (
            f"the counts are too low for the sqrt(counts) weighting: it is expected to shift "
            f"{_listed(shifts, most)} by up to {share:.0%} of {_whole(shifts)}"
        )
        if readings:
            subject = "background named here reads" if len(readings) == 1 else _SEVERAL
            text += f"; the {subject} {_amount(readings)}, {_WHY_LOW}"
        advice = "; count longer, or do not rely on the fitted values of these components"
        parts.append(text + advice if declared else text)
    if offsets:
        verb, whose = ("reads", "its error bar allows") if len(offsets) == 1 else _BARS
        amount = _amount([counts for _, counts in offsets.values()])
        text = f"{_listed(offsets, most)} {verb} {amount}, more than {whose} for, {_WHY_LOW}"
        parts.append(text + _STEADY if steady else text)
    if declared and (readings or offsets):
        parts.append(_NO_POISSON_FIT)
    found = "; ".join(parts)
    return found if declared else f"{_GUESS}{found}; {_UNTIL_POISSON}"
