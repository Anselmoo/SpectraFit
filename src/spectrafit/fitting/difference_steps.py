"""The difference columns of the model Jacobian at a fit endpoint: bounds, steps and what they give.

Every column comes from calls of ``evaluate`` alone (`call_model`). The step of a parameter follows
from the feature scale its component states (`_step_scales`), from the ties that carry it into
others, and from the room its bounds leave (`_difference`). `_Differencer` takes the difference and
says whether the column was used, not resolved or refused. `truncation_errors` tells afterwards how
far the length of a step can put a column of a stored check off.

The docstring of `spectrafit.fitting.stationarity` states the rules in full.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Final

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.fitting.engine import Vector
from spectrafit.fitting.stable_algebra import _EPS, norm
from spectrafit.fitting.types import (
    BoundSide,
    ColumnStatus,
    DifferenceKind,
    FitError,
    StationarityCheck,
)
from spectrafit.model.components import (
    FitModel,
    ParameterSpec,
    apply_ties,
    component_parameters,
    qualified,
    tie_slopes,
    tie_terms,
)
from spectrafit.model.feature_scale import Extent

THETA_FLOOR: Final = 1e-3
"""Floor of the parameter size ``max(|θ|, THETA_FLOOR)`` that scales the Gauss-Newton columns."""


COLUMN_RTOL: Final = 1e-4
"""Difference of two columns of a parameter without a stated scale, relative to the finer one.

Where the curve is smooth, halving a central step leaves a quarter of its truncation error and
halving a one-sided one leaves half, so an accepted column is off by at most a third of this or by
all of it; a tenth of the 1e-3 to which sigmas are compared (``CONFIRM_RTOL``). A tied parameter
that moves by more than this off the slope of its tie, because its shift rounds, is reported the
same way.
"""


ROUNDING_FACTOR: Final = 10.0
"""How many rounding bounds of a difference count as rounding, as in T0's `RESOLUTION_FACTOR`."""


AT_BOUND_REL: Final = 1e-4
"""Relative tolerance of the active-bound rule of core."""


H_CENTRAL: Final = math.pow(_EPS, 1.0 / 3.0)
"""Relative central-difference step ε^(1/3)."""


H_ONE_SIDED: Final = math.pow(_EPS, 0.5)
"""Relative one-sided step at an active bound ε^(1/2)."""


type Evaluate = Callable[[Mapping[str, float]], Vector]
"""The model at the data abscissa for a value of every qualified parameter name."""


def _lower(spec: ParameterSpec) -> float:
    """Return the lower bound of a spec, ``-inf`` if none.

    Args:
        spec (ParameterSpec): The spec.

    Returns:
        float: Lower bound.
    """
    return -math.inf if spec.min is None else spec.min


def _upper(spec: ParameterSpec) -> float:
    """Return the upper bound of a spec, ``inf`` if none.

    Args:
        spec (ParameterSpec): The spec.

    Returns:
        float: Upper bound.
    """
    return math.inf if spec.max is None else spec.max


def _bound_tolerance(spec: ParameterSpec) -> float:
    """Return core's active-bound tolerance of a parameter.

    Args:
        spec (ParameterSpec): Bounds and the start value.

    Returns:
        float: ``1e-4 · (hi - lo)`` for a two-sided box, else ``1e-4 · max(|start|, 1)``.
    """
    lower, upper = _lower(spec), _upper(spec)
    two_sided = math.isfinite(lower) and math.isfinite(upper)
    return AT_BOUND_REL * ((upper - lower) if two_sided else max(abs(spec.value), 1.0))


def _active_side(value: float, spec: ParameterSpec) -> BoundSide | None:
    """Return the bound a value is active at by core's rule, or None.

    Args:
        value (float): Parameter value.
        spec (ParameterSpec): Bounds and the start value (tolerance base of a one-sided bound).

    Returns:
        BoundSide | None: ``"lower"``, ``"upper"`` or None.
    """
    lower, upper = _lower(spec), _upper(spec)
    tolerance = _bound_tolerance(spec)
    if value - lower <= tolerance:
        return "lower"
    if upper - value <= tolerance:
        return "upper"
    return None


def call_model(evaluate: Evaluate, values: Mapping[str, float], n: int) -> Vector:
    """Evaluate the model on a fresh mapping and require n finite values.

    Args:
        evaluate (Evaluate): The model.
        values (Mapping[str, float]): Every qualified parameter value.
        n (int): Expected number of points.

    Returns:
        Vector: The model values.

    Raises:
        ValueError: If the length is wrong (a broken model, not a degenerate fit).
        FitError: If a value is not finite.
    """
    out = np.asarray(evaluate(dict(values)), dtype=np.float64)
    if out.shape != (n,):
        message = f"evaluate returned shape {out.shape}, expected ({n},)"
        raise ValueError(message)
    if not np.all(np.isfinite(out)):
        bad = int(np.count_nonzero(~np.isfinite(out)))
        # Count only: an error names no parameter values (SpectraFitError contract).
        problem = f"the model is not finite at {bad} of {n} points"
        raise FitError(problem, "bound the parameters away from where the model is undefined")
    return out


type _Moves = tuple[tuple[str, float], ...]
"""Tied parameters with the slope of each tie."""


class _StepScale(BaseModel):
    """The step scale of one free parameter.

    Attributes:
        length (float): The scale; positive and finite.
        stated (bool): Whether every component the parameter enters states a scale for it.
        moves (tuple[tuple[str, float], ...]): The tied parameters through which it moves the
            curve, with the slopes of their ties. One that contributes less than `COLUMN_RTOL` of
            the change is left out: two ties can cancel, as the width of a peak does in the height
            that an area tie gives to a peak of the same width, and what is left is rounding.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    length: float = Field(gt=0.0, allow_inf_nan=False)
    stated: bool
    moves: tuple[tuple[str, float], ...] = ()


def _own_scales(
    model: FitModel, values: Mapping[str, float], extent: Extent
) -> dict[str, tuple[float, bool]]:
    """Return the feature scale of every parameter in its own component.

    Args:
        model (FitModel): The model.
        values (Mapping[str, float]): The endpoint with ties applied.
        extent (Extent): What the model covers of the axis and the value.

    Returns:
        dict[str, tuple[float, bool]]: Scale and whether the component states it. Infinity where
            the curve does not change with the parameter, so for the shape of a component whose
            amplitude is 0. Where the component states none, or none that is positive, the scale
            is the length of the axis for a parameter measured on it, else
            ``max(|θ|, THETA_FLOOR)``.
    """
    scales: dict[str, tuple[float, bool]] = {}
    for component in model.components:
        dimensions = dict(type(component).DIMENSIONS)
        cells = {n: values[qualified(component, n)] for n, _ in component_parameters(component)}
        amplitude = type(component).AMPLITUDE
        silent = amplitude is not None and cells[amplitude] == 0.0
        for name, scale_of in type(component).FEATURE_SCALES:
            if silent and name in type(component).SHAPE:
                scales[qualified(component, name)] = (math.inf, True)
                continue
            scale = 0.0 if scale_of is None else scale_of(cells, extent)
            stated = scale > 0.0
            if not stated:
                on_axis = dimensions[name] == "axis" and extent.span > 0.0
                scale = extent.span if on_axis else max(abs(cells[name]), THETA_FLOOR)
            scales[qualified(component, name)] = (scale, stated)
    return scales


def _step_scales(
    model: FitModel, values: Mapping[str, float], names: Sequence[str], extent: Extent
) -> dict[str, _StepScale]:
    """Return the step scale of each named parameter, ties included.

    Args:
        model (FitModel): The model.
        values (Mapping[str, float]): The endpoint.
        names (Sequence[str]): Free parameters.
        extent (Extent): What the model covers of the axis and the value.

    Returns:
        dict[str, _StepScale]: The smallest of the parameter's own scale and the scales of the
            parameters tied to it, each divided by the slope of its tie;
            ``max(|θ|, THETA_FLOOR)`` where the curve does not change with any of them.
    """
    resolved = apply_ties(model, values) if model.ties else values
    own = _own_scales(model, resolved, extent)
    out: dict[str, _StepScale] = {}
    for name in names:
        slopes = tie_slopes(model, resolved, name) if model.ties else {}
        reached = {n: own[n][0] / abs(slope) for n, slope in slopes.items()}
        length = min([own[name][0], *reached.values()])
        out[name] = _StepScale(
            length=length if math.isfinite(length) else max(abs(resolved[name]), THETA_FLOOR),
            stated=all(own[n][1] for n in (name, *slopes)),
            moves=tuple(
                (n, slope) for n, slope in slopes.items() if length > COLUMN_RTOL * reached[n]
            ),
        )
    return out


def _difference(
    value: float, spec: ParameterSpec, side: BoundSide | None, scale: float
) -> tuple[DifferenceKind, float]:
    """Return the difference kind and the signed step for one parameter.

    Args:
        value (float): Parameter value.
        spec (ParameterSpec): Bounds.
        side (BoundSide | None): Active bound, if any.
        scale (float): The step scale of the parameter.

    Returns:
        tuple[DifferenceKind, float]: Kind and signed step; a central kind returns the
            positive half step.
    """
    up_room = _upper(spec) - value
    down_room = value - _lower(spec)
    if side == "lower":
        return "one_sided_lower", min(H_ONE_SIDED * scale, up_room)
    if side == "upper":
        return "one_sided_upper", -min(H_ONE_SIDED * scale, down_room)
    h = H_CENTRAL * scale
    if down_room >= h and up_room >= h:
        return "central", h
    if up_room >= down_room:
        return "one_sided_lower", min(h, up_room)
    return "one_sided_upper", -min(h, down_room)


def _without_scale(model: FitModel) -> frozenset[str]:
    """Name the parameters whose difference step rests on no stated feature scale.

    Args:
        model (FitModel): The model.

    Returns:
        frozenset[str]: Those whose component states none, and those a tie carries into one.
    """
    vague = {
        qualified(component, name)
        for component in model.components
        for name, scale in type(component).FEATURE_SCALES
        if scale is None
    }
    terms = [tie_terms(model, tie) for tie in model.ties]
    for _ in terms:
        vague.update(name for term in terms if term.target in vague for name in term.reads)
    return frozenset(vague)


def truncation_errors(
    check: StationarityCheck, model: FitModel, names: Mapping[str, str]
) -> dict[str, float]:
    r"""Return how far the length of its step can put each column of a stored check off.

    With the step :math:`h` and the feature scale :math:`L`, a central column is off by about
    :math:`(h / L)^2` of its norm and a one-sided one by about :math:`h / L`. `_difference` takes
    :math:`h / L` from the kind of the column and whether its bound is active, and only ever
    shortens the step, which lowers this error. A column without a stated scale is known to
    `COLUMN_RTOL` only. The rounding of the difference is not counted.

    Args:
        check (StationarityCheck): The check of the endpoint, with its rules.
        model (FitModel): The model, for the parameters without a stated scale.
        names (Mapping[str, str]): The name in the model by the name of a rule; they differ for a
            parameter of one spectrum of a joint fit.

    Returns:
        dict[str, float]: The error relative to the norm of the column, by the name of the rule.
            Only columns that were ``used`` have one.
    """
    active = {bound.name for bound in check.active}
    vague = _without_scale(model)
    errors: dict[str, float] = {}
    for rule in check.rules:
        if rule.kind == "excluded" or rule.column != "used" or rule.name not in names:
            continue
        one_sided = H_ONE_SIDED if rule.name in active else H_CENTRAL
        error = H_CENTRAL**2 if rule.kind == "central" else one_sided
        errors[rule.name] = max(error, COLUMN_RTOL) if names[rule.name] in vague else error
    return errors


class _Differencer(BaseModel):
    """What the difference columns of one endpoint share.

    Attributes:
        evaluate (Callable[[Mapping[str, float]], Vector]): The model.
        model (FitModel): The model's components and ties.
        base (dict[str, float]): The endpoint.
        f0 (tuple[float, ...]): The model at the endpoint.
        sigma (tuple[float, ...]): The sigma per point; 1 without sigma and at a masked point.
        masked (tuple[int, ...]): The masked points, whose rows are 0: they carry no information.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    evaluate: Callable[[Mapping[str, float]], Vector]
    model: FitModel
    base: dict[str, float]
    f0: tuple[float, ...]
    sigma: tuple[float, ...]
    masked: tuple[int, ...]

    def _weigh(self, values: Vector) -> Vector:
        """Return values per point divided by sigma, 0 at masked points.

        Args:
            values (Vector): One value per point.

        Returns:
            Vector: The weighted values.
        """
        weighted: Vector = values / np.array(self.sigma)
        weighted[list(self.masked)] = 0.0
        return weighted

    def _shifted(self, name: str, step: float, moves: _Moves) -> dict[str, float] | None:
        """Return the endpoint with one parameter shifted, or None where the shift is lost.

        Args:
            name (str): The parameter.
            step (float): The signed step.
            moves (_Moves): The tied parameters that move with it.

        Returns:
            dict[str, float] | None: None where the parameter, or one tied to it, rounds to its
                unshifted value.
        """
        moved = {**self.base, name: self.base[name] + step}
        if moved[name] == self.base[name]:
            return None
        if moves:
            before, after = apply_ties(self.model, self.base), apply_ties(self.model, moved)
            if any(before[n] == after[n] for n, _ in moves):
                return None
        return moved

    def ties_follow(self, name: str, kind: DifferenceKind, step: float, moves: _Moves) -> bool:
        """Tell whether the tied parameters really move by the slope of their ties.

        Args:
            name (str): The parameter.
            kind (DifferenceKind): Central or one-sided.
            step (float): A step whose shift is not lost.
            moves (_Moves): The tied parameters that move with it.

        Returns:
            bool: False where the rounding of a tied value changes its shift by more than
                `COLUMN_RTOL`.
        """
        if not moves:
            return True
        up, down = (
            apply_ties(self.model, {**self.base, name: self.base[name] + h})
            for h in (step, -step if kind == "central" else 0.0)
        )
        moved = up[name] - down[name]
        return all(
            abs((up[n] - down[n]) / (slope * moved) - 1.0) <= COLUMN_RTOL for n, slope in moves
        )

    def column(self, name: str, kind: DifferenceKind, step: float, moves: _Moves) -> Vector | None:
        """Return one column of the model Jacobian weighted by ``1 / sigma``.

        Args:
            name (str): The parameter.
            kind (DifferenceKind): Central or one-sided.
            step (float): The signed step; the half step of a central difference.
            moves (_Moves): The tied parameters that move with it.

        Returns:
            Vector | None: The column divided by the change the parameter really made; None where
                a shift is lost to rounding.
        """
        n = len(self.f0)
        up = self._shifted(name, step, moves)
        if up is None:
            return None
        low, below = self.base[name], np.array(self.f0, dtype=np.float64)
        if kind == "central":
            down = self._shifted(name, -step, moves)
            if down is None:
                return None
            low, below = down[name], call_model(self.evaluate, down, n)
        difference = call_model(self.evaluate, up, n) - below
        return self._weigh(difference / (up[name] - low))

    def agree(self, coarse: Vector, fine: Vector, width: float) -> bool:
        """Tell whether the columns of two step sizes agree.

        Args:
            coarse (Vector): The column of the step.
            fine (Vector): The column of half the step.
            width (float): The distance of the two evaluations of ``fine``.

        Returns:
            bool: True where they differ by at most `COLUMN_RTOL` of the finer one and
                `ROUNDING_FACTOR` times the rounding of the difference.
        """
        curve = norm(self._weigh(np.array(self.f0)))
        rounding = ROUNDING_FACTOR * 2.0 * _EPS * curve / width
        limit = COLUMN_RTOL * norm(fine) + rounding
        return norm(coarse - fine) <= limit

    def resolve(
        self, name: str, kind: DifferenceKind, step: float, scale: _StepScale
    ) -> tuple[Vector, float, ColumnStatus]:
        """Return the column of one parameter, the step it used and what became of it.

        Args:
            name (str): The parameter.
            kind (DifferenceKind): Central or one-sided.
            step (float): The signed step from ``scale``.
            scale (_StepScale): Its step scale.

        Returns:
            tuple[Vector, float, ColumnStatus]: A zero column with step 0 when ``refused``.
        """
        used = step if scale.stated else step / 2.0
        fine = self.column(name, kind, used, scale.moves)
        if fine is None:
            return np.zeros(len(self.f0), dtype=np.float64), 0.0, "refused"
        if not self.ties_follow(name, kind, used, scale.moves):
            return fine, used, "unresolved"
        if scale.stated:
            return fine, used, "used"
        coarse = self.column(name, kind, step, scale.moves)
        width = abs(used) * (2.0 if kind == "central" else 1.0)
        if coarse is None or not self.agree(coarse, fine, width):
            return fine, used, "unresolved"
        return fine, used, "used"
