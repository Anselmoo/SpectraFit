r"""The ratio of the areas of two fitted peaks, with an error that knows they were fitted together.

For :math:`R = A_1 / A_2` the delta method gives

.. math:: s_R^2 = f^2\, g_R^\mathsf{T} C g_R, \qquad g_R = \frac{g_1 - R\, g_2}{A_2},

with :math:`g_i` the gradient of area :math:`i` by the free parameters, :math:`C` the covariance of
the engine, joined by name, and :math:`f` the one factor of the fit that puts an engine error on the
scale of the shown errors (`spectrafit.fitting.derived.noise_factor`). Written this way the
part the two areas share cancels before it is squared.

**The gradient.** The values of the areas are the engine's. It gives no gradient of them, so the
written-out derivatives of its own line shape are integrated over the whole line; no line shape is
written here. With :math:`x = w \tan\theta`, :math:`w` the larger width, a Lorentzian becomes a
constant and every tail ends at a finite value, so the midpoint rule with `_POINTS` points is right
to rounding. The centre does not change an area and is set to 0. A tie is followed to the free
parameters behind it by the chain rule (`tie_slopes`).

**The guard.** Each area and each area error is built again from the gradient and compared with the
engine's own raw numbers; beyond `AGREEMENT_RTOL` there is no sigma. The engine gives no area error
to a peak with a tied parameter (``tied_dependency``: it does not follow the tie). That alone does
not withhold the ratio, since the tie is followed here. In place of the missing error two other
things are asked of every peak: an area grows in proportion to its widths, so
:math:`\sum_w w\, \partial A / \partial w = A` must hold, and no parameter behind the area may lie
within `FOLD_MARGIN` errors of a point where the delta method fails (a width at 0, a fraction at 0
or 1), which the engine tests only for peaks without a tie.

**What withholds the sigma.** Everything that withholds the one of an area or of a free parameter
behind it, a gap in the covariance, a sigma from a confirming solve, and a second area too close to
zero: by Fieller's theorem the interval of the ratio at a level is unbounded as soon as
:math:`q\, s_2 \ge |A_2|`, with :math:`q` the quantile of the level.

**Limit.** The delta method is of first order. Where ties make the ratio pass an extreme, it
hardly changes to first order and the sigma is too small; only where it does not change at all is
it withheld. Where the curve bends within the error bars, as with peaks that overlap, the ratio
is skewed and the symmetric interval holds it less often than stated. The fit finds that itself
(`spectrafit.fitting.estimate_shift`); the ratio warns when a parameter behind its areas is named.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
from pydantic import BaseModel, ConfigDict

from spectrafit.errors import shorten
from spectrafit.fitting.derived import DERIVED_KINDS, quantity_dependencies
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.sigma_policy import is_zero_error
from spectrafit.fitting.types import (
    AreaRatio,
    DerivedQuantity,
    EstimateShiftWarning,
    FitError,
    FitResult,
    NoRatioSigma,
    ShownWarning,
)
from spectrafit.model.components import (
    ComponentKindError,
    ComponentModel,
    FitModel,
    component_by_id,
    component_parameters,
    free_parameter_names,
    qualified,
    tie_slopes,
    tie_terms,
)
from spectrafit.project.uncertainty import (
    Covariance,
    NoSigma,
    NoSigmaReason,
    Sigma,
    T0Diagnostics,
    coverage_quantile,
)

__all__ = [
    "AGREEMENT_RTOL",
    "BOUNDED_LEVEL",
    "DENOMINATOR_WARNING",
    "FOLD_MARGIN",
    "METHOD_ID",
    "area_ratio",
]

METHOD_ID: Final = "derived-area-ratio"

DENOMINATOR_WARNING: Final = 0.20
"""Relative error of the second area from which the ratio carries a warning.

Measured with draws of two normal areas, for ratios from 0.1 to 10 and correlations of -0.9, 0 and
0.9: up to here the symmetric intervals of 68 % and 95 % hold the true ratio in 64 to 73 % and 93 to
97 % of the draws, and at 0.25 no longer."""

BOUNDED_LEVEL: Final = 0.95
"""The level at which the interval of the ratio must have an end for a sigma to be given.

With a given noise the relative error of the second area must stay below 1/1.96, about 0.51; with a
noise estimated from the residuals the quantile is the one of Student's t."""

AGREEMENT_RTOL: Final = 1e-9
"""Most a rebuilt area, or its error, may differ from the engine's, relative.

Both sides round. Over 796 peaks of the four kinds in 400 overlapping pairs the largest difference
was 7e-15 for an area and 5e-14 for an error (error terms that cancel to a part in 20). The bound
leaves four orders of magnitude for stronger cancellation, and is far below the digits an error
is shown with. It also says when the terms of a sum have cancelled to nothing."""

FOLD_MARGIN: Final = 2.5
"""Errors a width must be away from 0, and a fraction from 0 and 1: the margin of the engine."""

_POINTS: Final = 512
"""Points of the integral over the line; 256 give the areas of the four kinds to rounding."""

_WIDTHS: Final = frozenset({"sigma", "gamma"})
_FRACTION: Final = "fraction"
_CENTER: Final = "center"
_TIED: Final[NoSigmaReason] = "tied_dependency"


type _Missing = NoSigma | NoRatioSigma
"""What a ratio shows instead of a sigma."""


class _Behind(BaseModel):
    """The free parameters of a fit and how the others follow them.

    Attributes:
        free (tuple[str, ...]): The free parameters, in the order of the model.
        moves (dict[str, dict[str, float]]): For each free parameter how far every parameter
            moves with it, itself by 1.
        reads (dict[str, tuple[str, ...]]): What each tied parameter reads.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    free: tuple[str, ...]
    moves: dict[str, dict[str, float]]
    reads: dict[str, tuple[str, ...]]

    def chain(self, names: Sequence[str]) -> tuple[str, ...]:
        """List some parameters and every one they follow over ties.

        Args:
            names (Sequence[str]): Qualified names.

        Returns:
            tuple[str, ...]: Each name once.
        """
        found: dict[str, None] = {}
        waiting = list(names)
        while waiting:
            name = waiting.pop(0)
            if name not in found:
                found[name] = None
                waiting += self.reads.get(name, ())
        return tuple(found)

    def gradient(self, partials: Mapping[str, float]) -> Vector:
        """Carry derivatives by any parameters over to the free ones.

        Args:
            partials (Mapping[str, float]): The derivative by each parameter it depends on.

        Returns:
            Vector: The derivative by each free parameter, in the order of ``free``.
        """
        return np.array(
            [
                math.fsum(
                    slope * self.moves[name].get(moved, 0.0) for moved, slope in partials.items()
                )
                for name in self.free
            ],
            dtype=np.float64,
        )


def _behind(model: FitModel, values: Mapping[str, float]) -> _Behind:
    """Follow the ties of a model at its fitted values.

    Args:
        model (FitModel): The model.
        values (Mapping[str, float]): The value of every parameter.

    Returns:
        _Behind: The free parameters and what moves with them.
    """
    free = tuple(free_parameter_names(model))
    terms = [tie_terms(model, tie) for tie in model.ties]
    return _Behind(
        free=free,
        moves={name: {name: 1.0, **tie_slopes(model, values, name)} for name in free},
        reads={term.target: term.reads for term in terms},
    )


def _area_partials(component: ComponentModel, values: Mapping[str, float]) -> dict[str, float]:
    """Integrate the engine's derivatives of one peak over the whole line.

    Args:
        component (ComponentModel): The peak.
        values (Mapping[str, float]): The value of every parameter of the model.

    Returns:
        dict[str, float]: The derivative of the area by each parameter of the peak but its centre,
            by qualified name.
    """
    from spectrafit.fitting._core import kernel_jacobian  # noqa: PLC0415  # lazy: the core extension loads only when used

    cells = {
        name: values[qualified(component, name)] for name, _ in component_parameters(component)
    }
    width = max(abs(value) for name, value in cells.items() if name in _WIDTHS)
    angle = (np.arange(_POINTS) + 0.5) / _POINTS * math.pi - math.pi / 2.0
    points = width * np.tan(angle)
    weights = math.pi / _POINTS * width / np.cos(angle) ** 2
    meta, matrix = kernel_jacobian(component.kind, {**cells, _CENTER: 0.0}, points)
    return {
        qualified(component, name): float(slope)
        for name, slope in zip(meta.param_names, weights @ matrix, strict=True)
        if name != _CENTER
    }


def _agrees(rebuilt: float, given: float) -> bool:
    """Tell whether a rebuilt number is the engine's.

    Args:
        rebuilt (float): The number worked out here.
        given (float): The engine's.

    Returns:
        bool: False for a difference beyond `AGREEMENT_RTOL`, and for one that is not finite.
    """
    return abs(rebuilt - given) <= AGREEMENT_RTOL * abs(given)


def _spread(gradient: Vector, covariance: Vector) -> float | None:
    r"""Return :math:`\sqrt{g^\mathsf{T} C g}`.

    Args:
        gradient (Vector): The gradient by the free parameters.
        covariance (Vector): Their covariance; NaN for a gap, which counts only where the gradient
            is not zero.

    Returns:
        float | None: The standard error; 0 for a gradient of zeros, None where an entry that is
            needed is a gap, or the terms cancel to less than `AGREEMENT_RTOL` of their size, which
            leaves too few digits.
    """
    used = np.flatnonzero(gradient)
    if used.size == 0:
        return 0.0
    slopes, block = gradient[used], covariance[np.ix_(used, used)]
    variance = float(slopes @ block @ slopes)
    size = float(np.abs(slopes) @ np.abs(block) @ np.abs(slopes))
    if not (math.isfinite(size) and variance > AGREEMENT_RTOL * size):
        return None
    return math.sqrt(variance)


def _covariance(covariance: Covariance, free: Sequence[str]) -> Vector:
    """Return the engine's covariance in the order of the free parameters, joined by name.

    Args:
        covariance (Covariance): The engine's covariance.
        free (Sequence[str]): The free parameters.

    Returns:
        Vector: Square; NaN for a gap and for a parameter the covariance does not name.
    """
    known = set(covariance.names)
    matrix = np.full((len(free), len(free)), np.nan)
    for i, row in enumerate(free):
        for j, column in enumerate(free):
            if row in known and column in known:
                entry = covariance.entry(row, column)
                matrix[i, j] = math.nan if entry is None else entry
    return matrix


def _sources(behind: _Behind, peak: ComponentModel) -> list[str]:
    """List the free parameters behind the area of a peak, over its ties; no centre is one.

    Args:
        behind (_Behind): The free parameters of the fit.
        peak (ComponentModel): The peak.

    Returns:
        list[str]: Each name once.
    """
    chain = behind.chain(quantity_dependencies(peak, "area", varied_only=False))
    return [name for name in chain if name in behind.moves]


def _without_error(
    result: FitResult, behind: _Behind, peaks: Sequence[ComponentModel]
) -> _Missing | None:
    """Look for what withholds the error of an area or of a free parameter behind it.

    Args:
        result (FitResult): The fit.
        behind (_Behind): Its free parameters.
        peaks (Sequence[ComponentModel]): The two peaks.

    Returns:
        _Missing | None: The first reason found; None where nothing stands against an error.
    """
    if not result.stationarity.passed:
        return NoSigma(reason="non_stationary")
    t0 = {parameter.name: parameter.sigma for parameter in result.uncertainty.parameters}
    for peak in peaks:
        area = _area(result, peak)
        if isinstance(area.sigma, NoSigma) and area.sigma.reason != _TIED:
            return area.sigma
        if area.confirmed_by is not None:
            return NoRatioSigma(reason="confirming_solve")
        sources = _sources(behind, peak)
        if not sources:
            return NoSigma(reason="fixed")
        for name in sources:
            for sigma in (result.sigmas.of(name).sigma, t0[name]):
                if isinstance(sigma, NoSigma):
                    return sigma
    return None


def _near_fold(
    model: FitModel,
    values: Mapping[str, float],
    behind: _Behind,
    covariance: Vector,
    peaks: Sequence[ComponentModel],
) -> bool:
    """Tell whether a width or a fraction behind the areas is close to where the method fails.

    Args:
        model (FitModel): The model.
        values (Mapping[str, float]): The value of every parameter.
        behind (_Behind): The free parameters.
        covariance (Vector): Their raw covariance, whose errors the engine's margin counts in.
        peaks (Sequence[ComponentModel]): The two peaks.

    Returns:
        bool: True where one lies within `FOLD_MARGIN` errors of such a point, or has no error to
            count in.
    """
    short = {
        qualified(component, name): name
        for component in model.components
        if component.kind in DERIVED_KINDS
        for name, _ in component_parameters(component)
    }
    own = [
        name for peak in peaks for name in quantity_dependencies(peak, "area", varied_only=False)
    ]
    for name in behind.chain(own):
        value, role = values[name], short.get(name)
        if role in _WIDTHS:
            distance = abs(value)
        elif role == _FRACTION:
            distance = min(value, 1.0 - value)
        else:
            continue
        gradient = behind.gradient({name: 1.0})
        error = _spread(gradient, covariance)
        if gradient.any() and (error is None or distance < FOLD_MARGIN * error):
            return True
    return False


def _area(result: FitResult, peak: ComponentModel) -> DerivedQuantity:
    """Return the area of a peak as the fit shows it.

    Args:
        result (FitResult): The fit.
        peak (ComponentModel): A component of a kind in `DERIVED_KINDS`.

    Returns:
        DerivedQuantity: The area; one without a value for a result that lists none.
    """
    for quantity in result.derived:
        if quantity.component == peak.id and quantity.quantity == "area":
            return quantity
    missing = NoSigma(reason="not_estimated")
    return DerivedQuantity(component=peak.id, quantity="area", value=None, sigma=missing, unit="")


def _checked_gradient(
    result: FitResult,
    peak: ComponentModel,
    values: Mapping[str, float],
    behind: _Behind,
    covariance: Vector,
) -> Vector | _Missing:
    """Return the gradient of one area once it has given the engine's numbers back.

    Args:
        result (FitResult): The fit.
        peak (ComponentModel): The peak.
        values (Mapping[str, float]): The value of every parameter.
        behind (_Behind): The free parameters.
        covariance (Vector): Their raw covariance.

    Returns:
        Vector | _Missing: The derivative of the area by each free parameter;
            ``engine_disagreement`` where the area, its error or the growth with the widths is not
            the engine's; ``not_estimated`` where the engine cannot differentiate the peak, or the
            covariance has a gap or too few digits.
    """
    entry = result.outcome.derived_entry(peak.id, "area")
    amplitude = type(peak).AMPLITUDE
    if entry is None or amplitude is None:
        return NoSigma(reason="not_estimated")
    try:
        partials = _area_partials(peak, values)
    except FitError:
        return NoSigma(reason="not_estimated")
    height = qualified(peak, amplitude)
    widths = [qualified(peak, n) for n, _ in component_parameters(peak) if n in _WIDTHS]
    rebuilt = (
        values[height] * partials[height],
        math.fsum(values[name] * partials[name] for name in widths),
    )
    gradient = behind.gradient(partials)
    error = _spread(gradient, covariance)
    if error is None:
        return NoSigma(reason="not_estimated")
    same = all(_agrees(area, entry.value) for area in rebuilt)
    if entry.engine_sigma is not None:
        same = same and _agrees(error, entry.engine_sigma)
    return gradient if same else NoRatioSigma(reason="engine_disagreement")


def _checked_gradients(
    result: FitResult,
    peaks: tuple[ComponentModel, ComponentModel],
    values: Mapping[str, float],
    behind: _Behind,
    covariance: Vector,
) -> tuple[Vector, Vector] | _Missing:
    """Return the gradients of both areas where the delta method holds for them.

    Args:
        result (FitResult): The fit.
        peaks (tuple[ComponentModel, ComponentModel]): The two peaks.
        values (Mapping[str, float]): The value of every parameter.
        behind (_Behind): The free parameters.
        covariance (Vector): Their raw covariance.

    Returns:
        tuple[Vector, Vector] | _Missing: The two gradients, or the first reason there is none;
            ``near_fold`` as in `_near_fold`.
    """
    first, second = (_checked_gradient(result, peak, values, behind, covariance) for peak in peaks)
    if isinstance(first, NoSigma | NoRatioSigma):
        return first
    if isinstance(second, NoSigma | NoRatioSigma):
        return second
    if _near_fold(result.request.model, values, behind, covariance, peaks):
        return NoSigma(reason="near_fold")
    return first, second


def _ratio_gradient(first: Vector, second: Vector, ratio: float, area: float) -> Vector:
    """Return the gradient of the ratio, exactly zero where its two terms cancel.

    Args:
        first (Vector): The gradient of the first area.
        second (Vector): The gradient of the second area.
        ratio (float): The ratio.
        area (float): The second area.

    Returns:
        Vector: One entry per free parameter.
    """
    difference = first - ratio * second
    size = np.abs(first) + np.abs(ratio * second)
    return np.where(np.abs(difference) <= AGREEMENT_RTOL * size, 0.0, difference / area)


def _badly_known(peak: ComponentModel, relative: float) -> ShownWarning | None:
    """Warn where the second area is known too badly for a symmetric error.

    Args:
        peak (ComponentModel): The second peak.
        relative (float): The error of its area over the area.

    Returns:
        ShownWarning | None: None below `DENOMINATOR_WARNING`.
    """
    if relative < DENOMINATOR_WARNING:
        return None
    message = (
        f"the error of the area of {peak.id} is {100.0 * relative:.0f} % of that area. The true "
        "ratio then reaches further to one side than value and error say: take the error as a "
        "rough guide, or turn the ratio around if the other area is known better"
    )
    return ShownWarning(kind="denominator_badly_known", message=message)


def _shifted(result: FitResult, peaks: Sequence[ComponentModel]) -> ShownWarning | None:
    """Warn where the fit finds a parameter behind the areas shifted.

    The signal of the fit alone is not enough: it can come from other peaks, or from a centre,
    which changes no area.

    Args:
        result (FitResult): The fit.
        peaks (Sequence[ComponentModel]): The two peaks.

    Returns:
        ShownWarning | None: None where no such parameter is named.
    """
    values = {parameter.name: parameter.value for parameter in result.outcome.parameters}
    behind = _behind(result.request.model, values)
    sources = {name for peak in peaks for name in _sources(behind, peak)}
    named = [
        name
        for warning in result.warnings
        if isinstance(warning, EstimateShiftWarning)
        for name in warning.parameters
        if name in sources
    ]
    if not named:
        return None
    message = (
        "the error bar of this ratio can be much too small, mostly because the peaks overlap: the "
        f"curve bends within the error bars of {', '.join(named)}. In simulated fits of two peaks "
        "the 95 % interval held the true ratio in as few as 71 % of the fits at a distance of 1.5 "
        "sigma, and in as few as 21 % at 1 sigma. Fix or tie a width or a distance you know, or "
        "look at the profile intervals of these parameters before quoting the ratio"
    )
    return ShownWarning(kind="shifted_areas", message=message)


class _Linear(BaseModel):
    """What the areas of two peaks do to first order.

    Attributes:
        first (Vector): The gradient of the first area by the free parameters.
        second (Vector): The gradient of the second area.
        covariance (Vector): The raw covariance of the free parameters, NaN for a gap.
        factor (float): What puts an error from it on the scale of the shown errors.
        error (float): The error of the second area, on that scale.
        quantile (float): The quantile of `BOUNDED_LEVEL` for this fit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    first: Vector
    second: Vector
    covariance: Vector
    factor: float
    error: float
    quantile: float


def _linear(result: FitResult, peaks: tuple[ComponentModel, ComponentModel]) -> _Linear | _Missing:
    """Work out the gradients of the two areas and check them.

    Args:
        result (FitResult): The fit.
        peaks (tuple[ComponentModel, ComponentModel]): The two peaks.

    Returns:
        _Linear | _Missing: The checked gradients with the covariance, or the first reason that
            stands against an error.
    """
    outcome, diagnostics = result.outcome, result.uncertainty.diagnostics
    model = result.request.model
    values = {parameter.name: parameter.value for parameter in outcome.parameters}
    behind = _behind(model, values)
    missing = _without_error(result, behind, peaks)
    if missing is not None:
        return missing
    if outcome.covariance is None:
        return NoSigma(reason="no_covariance")
    covariance = _covariance(outcome.covariance, behind.free)
    gradients = _checked_gradients(result, peaks, values, behind, covariance)
    if isinstance(gradients, NoSigma | NoRatioSigma):
        return gradients
    first, second = gradients
    factor, error = result.sigmas.factor, _spread(second, covariance)
    if factor is None or error is None or not isinstance(diagnostics, T0Diagnostics):
        return NoSigma(reason="not_estimated")
    return _Linear(
        first=first,
        second=second,
        covariance=covariance,
        factor=factor,
        error=factor * error,
        quantile=coverage_quantile(BOUNDED_LEVEL, diagnostics.quantile, diagnostics.dof),
    )


def _ratio_sigma(linear: _Linear, ratio: float, area: float) -> Sigma | _Missing:
    """Return the error of the ratio.

    Args:
        linear (_Linear): The gradients and the covariance.
        ratio (float): The ratio.
        area (float): The second area.

    Returns:
        Sigma | _Missing: Positive and finite; else ``unbounded_interval``,
            ``no_first_order_change``, ``not_estimated`` where the terms cancel or an entry is
            missing, or ``zero_sigma``.
    """
    if linear.quantile * linear.error >= abs(area):
        return NoRatioSigma(reason="unbounded_interval")
    gradient = _ratio_gradient(linear.first, linear.second, ratio, area)
    if not gradient.any():
        return NoRatioSigma(reason="no_first_order_change")
    spread = _spread(gradient, linear.covariance)
    error = math.inf if spread is None else linear.factor * spread
    if not math.isfinite(error):
        return NoSigma(reason="not_estimated")
    if is_zero_error(error, ratio):
        return NoSigma(reason="zero_sigma")
    return Sigma(value=error, method="engine_covariance")


def area_ratio(result: FitResult, numerator: str, denominator: str) -> AreaRatio:
    """Divide the area of one fitted peak by the area of another; `FitResult.area_ratio`.

    Args:
        result (FitResult): The fit.
        numerator (str): Id of the peak whose area is divided.
        denominator (str): Id of the peak whose area it is divided by.

    Returns:
        AreaRatio: The ratio with its `Sigma`, or the first reason there is none.

    Raises:
        ComponentKindError: If a component is of a kind without a derived area.
    """
    model = result.request.model
    peaks = (component_by_id(model, numerator), component_by_id(model, denominator))
    for peak in peaks:
        if peak.kind not in DERIVED_KINDS:
            problem = f"component {shorten(peak.id)} is of kind {peak.kind}, which has no area"
            raise ComponentKindError(
                problem, f"use a peak of kind {', '.join(sorted(DERIVED_KINDS))}"
            )
    areas = [_area(result, peak) for peak in peaks]
    first, second = (area.value for area in areas)
    if first is None or second is None:
        missing = areas[0] if first is None else areas[1]
        return AreaRatio(
            numerator=numerator, denominator=denominator, value=None, sigma=missing.sigma
        )
    ratio = first / second if second != 0.0 else math.inf
    if not math.isfinite(ratio):
        return AreaRatio(
            numerator=numerator,
            denominator=denominator,
            value=None,
            sigma=NoRatioSigma(reason="zero_denominator"),
        )
    badly: ShownWarning | None = None
    sigma: Sigma | _Missing
    with np.errstate(all="ignore"):
        linear = _linear(result, peaks)
        if isinstance(linear, _Linear):
            badly = _badly_known(peaks[1], linear.error / abs(second))
            sigma = _ratio_sigma(linear, ratio, second)
        else:
            sigma = linear
    shifted = _shifted(result, peaks) if isinstance(sigma, Sigma) else None
    held = sorted({bound.name for bound in result.outcome.at_bound})
    return AreaRatio(
        numerator=numerator,
        denominator=denominator,
        value=ratio,
        sigma=sigma,
        conditional_on=tuple(held) if isinstance(sigma, Sigma) else (),
        warnings=tuple(found for found in (badly, shifted) if found is not None),
    )
