"""The T1 bound-aware profile likelihood of a fit.

T0 reads the curvature at the endpoint; T1 follows the objective itself. For a parameter ``p`` it
fixes ``p`` at a grid of values, refits every other free parameter and reads the rise of the
objective, ``delta_chi2(v) = (RSS(v) - RSS_hat) / s2``. The interval at a level is where the rise
crosses that level's threshold (Venzon and Moolgavkar 1988, Raue et al. 2009). A bound is
respected: the walk never leaves the box, a bound point is evaluated exactly, and an edge that the
bound truncates is the bound, flagged ``at_bound`` (no sigma then).

Quantile family: with sigma the rise is a chi-squared with one degree of freedom, so the
interval at a level sits at its normal threshold, 1 at the 68.27 % level and `CHI2_1_95` at 95 %.
Without sigma the rise is divided by the estimated ``s2``, an F(1, dof) variable, so the interval at
a level sits at ``t_dof(level) ** 2`` (`interval_threshold`), about 1.17 and 5.99 at dof 6. The
sigma of a parameter is the half-width of the crossing at a rise of exactly 1 in both families,
which for a linear model is the T0 sigma.

Algorithm, fixed per parameter:

- Profiled: every free parameter that T0 did not exclude, in model order, or ``names``.
  A parameter at a bound is profiled too: that is where T0 has no sigma.
- Rise: with sigma, ``delta_chi2 = RSS(v) - RSS_hat`` (sigma taken as the truth, as T0 does when it
  is absolute); without sigma, ``(RSS(v) - RSS_hat) / s2`` with ``s2 = RSS_hat / dof``.
- Step: ``delta = sigma_T0 / 2`` when T0 gave a sigma, else ``0.1 * max(|p_hat|, 1e-3)``.
- Walk: from the estimate outward on each side in steps of ``delta``, warm-starting every refit from
  the previous point, until the rise reaches the 95 % threshold of the family (`CHI2_1_95`, or
  ``t_dof(0.95) ** 2``: 161.4 at dof 1, 18.5 at dof 2), ``max_steps`` grid points were tried, or the
  bound was reached.
- Edge at a threshold ``t``: the thresholds are the rise 1 (the sigma), and the thresholds of the
  two coverage levels (68.27 % and 95 %), which for sigma coincide with the first two. Bracket it on
  the walk, then secant steps on the signed square root of the rise (exact for a quadratic profile),
  at most three extra refits, stopping at ``|rise - t| <= 0.01``. The edge is the interpolated root
  of the final bracket, not the nearest evaluated point.
- A refit is trusted on its endpoint, not on the engine's flag: the stationarity check of the fit
  (the fit's own tolerance) runs on the refit's model, the profiled parameter held fixed.
  Nor on the engine's ``rss``: every rise is the chi2 that check recomputes, at the refit and at
  the optimum of the fit.
- One refusal of the engine is left to that check: a refit with a height held at 0, in which the
  model reacts to none of the free parameters (`FLAT_REGION`). Without it the walk would lose the
  outer end of a bracket, and with it a limit that exists. A rate, a time or a position gets no
  such exception: its side stays open.
- Nothing raises for a degenerate fit: a refit that raises, does not converge, is not finite or
  fails that check is skipped and counted, a side that cannot be bracketed is reported as not
  closed.

Cost: refits = grid points x free parameters. A regular parameter needs about 10 to 14 refits; one
parameter needs at most ``2 * (max_steps + 9)``, one extra refit budget per threshold and side.
"""

import json
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from spectrafit.errors import shorten
from spectrafit.fitting.engine import Engine, Vector, default_engine
from spectrafit.fitting.engine_words import trial_limit_advice
from spectrafit.fitting.fit_step import register_profiler
from spectrafit.fitting.linearisation import linearise
from spectrafit.fitting.stationarity import stationarity_from
from spectrafit.fitting.t0 import is_zero_residual
from spectrafit.fitting.types import (
    EngineOutcome,
    EngineWarning,
    EngineWarningKind,
    FitError,
    FitRequest,
    FitResult,
    FitWarning,
)
from spectrafit.model.components import (
    ArctanStep,
    AsymmetricBand,
    Component,
    ErfcStep,
    FitModel,
    GaussianPeak,
    KwwDecay,
    LogNormalPeak,
    LorentzianPeak,
    ParameterSpec,
    Pearson7Peak,
    PseudoVoigtPeak,
    SkewedGaussianPeak,
    SplitGaussianPeak,
    SplitPearson7Peak,
    TanhStep,
    TrueVoigtPeak,
    component_parameters,
    parameter_specs,
    qualified,
)
from spectrafit.project.uncertainty import (
    CHI2_1_95,
    GATE_LEVELS,
    NOT_VARIED,
    CovarianceScaling,
    Interval,
    NoCovariance,
    NoSigma,
    NoSigmaReason,
    OpenInterval,
    ParameterUncertainty,
    ProfileDiagnostics,
    ProfileTrace,
    Sigma,
    T0Diagnostics,
    Uncertainty,
    UncertaintyError,
    UncertaintyResult,
    Verdict,
    VerdictReason,
    interval_threshold,
    quantile_family,
)

METHOD_ID: Final = "t1-bound-aware-profile-likelihood"
"""Identifier of this method."""

EDGE_TOLERANCE: Final = 0.01
"""An edge is found when the rise at an evaluated point is within this of the threshold."""

EDGE_REFITS: Final = 3
"""Most extra refits that find one edge at one threshold."""

MAX_STEPS: Final = 40
"""Most grid points per side, unless the caller of `profile_likelihood` gives another number."""

_NEGATIVE_RISE: Final = 1e-9
"""Relative size of a negative rise that is rounding; a larger one is a better minimum."""

_STEP_FLOOR: Final = 1e-3
"""Floor of ``|p_hat|`` in the fallback step."""

_NAMED_IN_A_HINT: Final = 6
"""Most parameters the next step of a warning names; it counts the rest."""

_POORLY: Final[frozenset[EngineWarningKind]] = frozenset(
    {"parameter_poorly_determined", "ill_conditioned"}
)
"""The engine's warnings that call a parameter poorly determined: its value is open by more
than its own size, or its error cannot be computed to working precision."""

_NOT_PROFILED: Final[frozenset[NoSigmaReason]] = frozenset({*NOT_VARIED, "excluded"})
"""Why T0 gives a parameter no sigma where `profile_likelihood` follows no profile of it either."""

_SILENT: Final[frozenset[NoSigmaReason]] = frozenset({*NOT_VARIED, "not_estimated"})
"""Why a parameter without a profile is not mentioned: nobody asked for one, or it has none."""

_STEP_FRACTION: Final = 0.1
"""Fallback step as a fraction of ``max(|p_hat|, _STEP_FLOOR)``."""

type _Direction = Literal[-1, 1]

type _Refit = Callable[[float, Mapping[str, float]], "_Point | None"]
"""Refit with the profiled parameter fixed at a value, from a start; None where it failed."""


class _Point(BaseModel):
    """One evaluated point of a profile.

    Attributes:
        value (float): The fixed value of the profiled parameter.
        delta (float): The rise of the objective above its minimum; not negative.
        start (dict[str, float]): The fitted values of the free parameters, the warm start of
            the next refit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float
    delta: float
    start: dict[str, float]


class _Context(BaseModel):
    """What the profile of one parameter needs.

    Attributes:
        request (FitRequest): The fit the profile belongs to.
        name (str): The qualified name of the profiled parameter.
        estimate (_Point): The fitted point; rise 0, the endpoint values as start.
        delta (float): The grid step; positive and finite.
        lower (float | None): The lower bound; None if there is none.
        upper (float | None): The upper bound; None if there is none.
        rss_hat (float): The chi2 recomputed at the endpoint by its stationarity check.
        scale (float): The divisor of a difference of residual sums: 1 with sigma, else ``s2``.
        level_thresholds (tuple[float, float]): The rise of each coverage level, `GATE_LEVELS`
            order.
        tau (float): The tolerance of the stationarity check of a refit endpoint; the fit's own.
        max_steps (int): Most grid points per side.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    request: FitRequest
    name: str
    estimate: _Point
    delta: float
    lower: float | None
    upper: float | None
    rss_hat: float
    scale: float
    level_thresholds: tuple[float, float]
    tau: float
    max_steps: int

    @property
    def thresholds(self) -> tuple[float, ...]:
        """The rises whose edges are searched: 1 (the sigma), then each level's, ascending."""
        return _edge_thresholds(self.level_thresholds)

    @property
    def target(self) -> float:
        """The rise the walk goes on until: the threshold of the 95 % level."""
        return self.level_thresholds[-1]


class _Side(BaseModel):
    """What the walk found on one side of the estimate.

    Attributes:
        points (tuple[_Point, ...]): Evaluated points, nearest to the estimate first.
        bound (_Point | None): The point at the bound where the walk reached it (the estimate
            itself where there is no room); None if it did not, or the bound refit failed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    points: tuple[_Point, ...]
    bound: _Point | None


class _Edge(BaseModel):
    """One edge of an interval.

    Attributes:
        value (float): Where the rise crosses the threshold, or the bound that truncates it.
        at_bound (bool): The edge is the bound, not a crossing.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float
    at_bound: bool


class _Found(BaseModel):
    """The profile of one parameter.

    Attributes:
        name (str): The parameter name.
        estimate (float): The fitted value.
        points (tuple[_Point, ...]): Every evaluated point, the estimate included, ascending.
        thresholds (tuple[float, ...]): The rises the edges belong to; the first is 1.
        edges (tuple[tuple[_Edge | None, _Edge | None], ...]): Lower and upper edge at each
            threshold of ``thresholds``; None where that side was not bracketed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    estimate: float
    points: tuple[_Point, ...]
    thresholds: tuple[float, ...]
    edges: tuple[tuple[_Edge | None, _Edge | None], ...]


def _edge_thresholds(level_thresholds: tuple[float, float]) -> tuple[float, ...]:
    """Return the rises whose edges one profile searches.

    Args:
        level_thresholds (tuple[float, float]): The rise of each coverage level.

    Returns:
        tuple[float, ...]: ``1.0`` first (the sigma), then the level thresholds, without repeating
            the 1.0 that a normal 68 % level already is.
    """
    return tuple(dict.fromkeys((1.0, *level_thresholds)))


def _fixed_model(model: FitModel, name: str, value: float, start: Mapping[str, float]) -> FitModel:
    """Return the model with one parameter fixed and the free ones started elsewhere.

    Args:
        model (FitModel): The model of the fit.
        name (str): The qualified name of the parameter to fix.
        value (float): Its fixed value, inside its bounds.
        start (Mapping[str, float]): New start values of the free parameters, by qualified name;
            a name that is missing keeps its start; each is clipped into its bounds.

    Returns:
        FitModel: A model whose ``name`` has ``vary=False`` and the value; bounds are kept.
    """
    components = []
    for component in model.components:
        update: dict[str, ParameterSpec] = {}
        for local, spec in component_parameters(component):
            qualified_name = qualified(component, local)
            if qualified_name == name:
                update[local] = spec.model_copy(update={"value": value, "vary": False})
            elif spec.vary and qualified_name in start:
                lower = -math.inf if spec.min is None else spec.min
                upper = math.inf if spec.max is None else spec.max
                clipped = min(max(start[qualified_name], lower), upper)
                update[local] = spec.model_copy(update={"value": clipped})
        components.append(component.model_copy(update=update) if update else component)
    return FitModel(components=tuple(components), ties=model.ties)


def _stationary(
    solver: Engine, request: FitRequest, outcome: EngineOutcome, tau: float
) -> float | None:
    """Check that a refit ended at a stationary point, by the check the fit itself runs.

    Args:
        solver (Engine): The engine that evaluates the model.
        request (FitRequest): The refit, with the profiled parameter held fixed.
        outcome (EngineOutcome): What the engine returned for it.
        tau (float): Tolerance on the predicted decrease.

    Returns:
        float | None: The chi2 recomputed at the endpoint if the check passes; None if it fails or
            cannot run (a model that is not finite at the endpoint or at a difference step). The
            engine's own ``rss`` is not used.
    """

    def evaluate(values: Mapping[str, float]) -> Vector:
        return solver.evaluate(request.model, request.data, values)

    endpoint = {p.name: p.value for p in outcome.parameters}
    try:
        lin = linearise(evaluate, request.model, request.data, endpoint, tau)
        check = stationarity_from(lin, tau)
    except FitError:
        return None
    return check.chi2 if check.passed else None


FLAT_REGION: Final = "flat_region"
"""How the engine's message starts where the model reacts to none of the free parameters."""


TRUE_HEIGHTS: Final[tuple[type[Component], ...]] = (
    GaussianPeak,
    LorentzianPeak,
    ArctanStep,
    ErfcStep,
    TanhStep,
    PseudoVoigtPeak,
    TrueVoigtPeak,
    KwwDecay,
    Pearson7Peak,
    SplitPearson7Peak,
    LogNormalPeak,
    SplitGaussianPeak,
    SkewedGaussianPeak,
    AsymmetricBand,
)
"""The components whose ``AMPLITUDE`` limits the curve, whatever values the others take.

A stretched decay needs a positive ``tau`` for that, and a Pearson VII peak a positive ``m``, as
their formulas ask. Not in the list: a component whose curve can grow without limit beside a tiny
``AMPLITUDE``, such as a Fano line with a large ``q``, a Tauc edge, or a saturation curve with a
negative rate; and those limited only for a part of the values that a free parameter can take."""


def _is_height(model: FitModel, name: str) -> bool:
    """Tell whether a parameter is a height that limits the curve of its component.

    Args:
        model (FitModel): The model of the fit.
        name (str): The qualified name of the parameter.

    Returns:
        bool: True for the ``AMPLITUDE`` of a component of `TRUE_HEIGHTS`.
    """
    return any(
        component.AMPLITUDE is not None and qualified(component, component.AMPLITUDE) == name
        for component in model.components
        if isinstance(component, TRUE_HEIGHTS)
    )


def _may_be_used(outcome: EngineOutcome, *, zero_height: bool) -> bool:
    """Tell whether the stationarity check may judge the endpoint of a refit.

    Where the model reacts to none of the free parameters nothing was fitted, so the engine refuses
    the endpoint. With a height of `TRUE_HEIGHTS` held at 0 the curve is 0 for every value of the
    others, and it goes to 0 with the height, so the objective there closes the bracket. Every other
    refusal stands. A rate held at 0 is flat too, but the objective jumps there: just above 0 a
    larger height makes up for it, and a limit found from the value at 0 would be too narrow. A
    position can be flat beside a better fit.

    Args:
        outcome (EngineOutcome): What the engine returned for the refit.
        zero_height (bool): Whether the refit holds a height at 0.

    Returns:
        bool: True for a success, and for a refusal as `FLAT_REGION` with a height held at 0.
    """
    return outcome.success or (zero_height and outcome.message.startswith(FLAT_REGION))


def _refitter(solver: Engine, ctx: _Context, log: list[bool], flags: set[VerdictReason]) -> _Refit:
    """Return the refit of one parameter's profile.

    Args:
        solver (Engine): The engine that solves each refit.
        ctx (_Context): The profile's context.
        log (list[bool]): Receives one entry per refit tried: True if it succeeded.
        flags (set[VerdictReason]): Receives ``profile_refit_failed`` for a refit that failed, was
            reported unsuccessful (`FLAT_REGION` with a height held at 0 excepted), was not
            finite or ended where the stationarity check fails, and
            ``non_stationary_endpoint`` for a rise below the rounding tolerance (a better minimum).

    Returns:
        _Refit: A function from the fixed value and the start values to a point, or None.
    """
    tolerance = _NEGATIVE_RISE * max(1.0, ctx.rss_hat / ctx.scale)
    height = _is_height(ctx.request.model, ctx.name)

    def refit(value: float, start: Mapping[str, float]) -> _Point | None:
        request = FitRequest(
            model=_fixed_model(ctx.request.model, ctx.name, value, start),
            data=ctx.request.data,
            settings=ctx.request.settings,
        )
        try:
            outcome = solver.solve(request)
        except FitError:
            outcome = None
        chi2: float | None = None
        usable = outcome is not None and _may_be_used(outcome, zero_height=height and value == 0.0)
        if outcome is not None and usable and math.isfinite(outcome.rss):
            chi2 = _stationary(solver, request, outcome, ctx.tau)
        if outcome is None or chi2 is None:
            log.append(False)
            flags.add("profile_refit_failed")
            return None
        log.append(True)
        rise = (chi2 - ctx.rss_hat) / ctx.scale
        if rise < -tolerance:
            flags.add("non_stationary_endpoint")
        fitted = {p.name: p.value for p in outcome.parameters if p.vary}
        return _Point(value=value, delta=max(rise, 0.0), start=fitted)

    return refit


def _walk(ctx: _Context, refit: _Refit, direction: _Direction) -> _Side:
    """Walk outward from the estimate until the 95 % threshold, a bound, or the step limit.

    Args:
        ctx (_Context): The profile's context.
        refit (_Refit): The refit function.
        direction (_Direction): -1 for the lower side, 1 for the upper.

    Returns:
        _Side: The evaluated points and the bound point if the bound was reached.
    """
    bound = ctx.lower if direction < 0 else ctx.upper
    if bound is not None and direction * (bound - ctx.estimate.value) <= 0.0:
        return _Side(points=(), bound=ctx.estimate)
    points: list[_Point] = []
    current = ctx.estimate
    for k in range(1, ctx.max_steps + 1):
        value = ctx.estimate.value + direction * k * ctx.delta
        at_bound = False
        if bound is not None and direction * (value - bound) >= 0.0:
            value, at_bound = bound, True
        point = refit(value, current.start)
        if point is not None:
            points.append(point)
            current = point
        if at_bound:
            return _Side(points=tuple(points), bound=point)
        if point is not None and point.delta >= ctx.target:
            break
    return _Side(points=tuple(points), bound=None)


def _interpolate(inner: _Point, outer: _Point, threshold: float) -> float:
    """Return the value where the signed square root of the rise reaches ``sqrt(threshold)``.

    Linear in ``sqrt(delta)``, so exact for a quadratic profile.

    Args:
        inner (_Point): The bracket end with the smaller rise.
        outer (_Point): The bracket end with the larger rise.
        threshold (float): The threshold.

    Returns:
        float: A value between the two ends.
    """
    near, far = math.sqrt(inner.delta), math.sqrt(outer.delta)
    if far <= near:
        return outer.value
    fraction = min(max((math.sqrt(threshold) - near) / (far - near), 0.0), 1.0)
    return inner.value + fraction * (outer.value - inner.value)


def _refine(
    refit: _Refit, inner: _Point, outer: _Point, threshold: float
) -> tuple[float, tuple[_Point, ...]]:
    """Find the crossing of a threshold inside a bracket by secant steps.

    Args:
        refit (_Refit): The refit function.
        inner (_Point): The bracket end with a rise below the threshold.
        outer (_Point): The bracket end with a rise at or above it.
        threshold (float): The threshold.

    Returns:
        tuple[float, tuple[_Point, ...]]: The interpolated root of the final bracket and the points
            the extra refits evaluated (at most `EDGE_REFITS`).
    """
    extra: list[_Point] = []
    for _ in range(EDGE_REFITS):
        if min(abs(inner.delta - threshold), abs(outer.delta - threshold)) <= EDGE_TOLERANCE:
            break
        value = _interpolate(inner, outer, threshold)
        if value in {inner.value, outer.value}:
            break
        nearer = inner if abs(value - inner.value) <= abs(value - outer.value) else outer
        point = refit(value, nearer.start)
        if point is None:
            break
        extra.append(point)
        if point.delta < threshold:
            inner = point
        else:
            outer = point
    return _interpolate(inner, outer, threshold), tuple(extra)


def _edges_of_side(
    ctx: _Context, refit: _Refit, side: _Side
) -> tuple[tuple[_Edge | None, ...], tuple[_Point, ...]]:
    """Find the edge of one side at every threshold.

    The points a refinement evaluates join the pool, so the next threshold brackets on them.

    Args:
        ctx (_Context): The profile's context.
        refit (_Refit): The refit function.
        side (_Side): What the walk found.

    Returns:
        tuple[tuple[_Edge | None, ...], tuple[_Point, ...]]: One edge per threshold, None where the
            side has neither a crossing nor a bound; and every extra point evaluated.
    """
    pool = list(side.points)
    origin = ctx.estimate.value
    extras: list[_Point] = []
    edges: list[_Edge | None] = []
    for threshold in ctx.thresholds:
        pool.sort(key=lambda p: abs(p.value - origin))
        inner = ctx.estimate
        edge: _Edge | None = None
        crossed = False
        for outer in pool:
            if outer.delta >= threshold:
                value, added = _refine(refit, inner, outer, threshold)
                edge, crossed = _Edge(value=value, at_bound=False), True
                pool.extend(added)
                extras.extend(added)
                break
            inner = outer
        if not crossed and side.bound is not None:
            edge = _Edge(value=side.bound.value, at_bound=True)
        edges.append(edge)
    return tuple(edges), tuple(extras)


def _profile_one(ctx: _Context, refit: _Refit) -> _Found:
    """Profile one parameter: walk both sides, then find the edges.

    Args:
        ctx (_Context): The profile's context.
        refit (_Refit): The refit function.

    Returns:
        _Found: Every evaluated point and the edges at each threshold.
    """
    lower_side, upper_side = _walk(ctx, refit, -1), _walk(ctx, refit, 1)
    lower_edges, lower_extra = _edges_of_side(ctx, refit, lower_side)
    upper_edges, upper_extra = _edges_of_side(ctx, refit, upper_side)
    evaluated = [ctx.estimate, *lower_side.points, *upper_side.points, *lower_extra, *upper_extra]
    unique: dict[float, _Point] = {}
    for point in evaluated:
        unique.setdefault(point.value, point)
    return _Found(
        name=ctx.name,
        estimate=ctx.estimate.value,
        points=tuple(unique[value] for value in sorted(unique)),
        thresholds=ctx.thresholds,
        edges=tuple(zip(lower_edges, upper_edges, strict=True)),
    )


def _uncertainty(found: _Found, level_thresholds: tuple[float, float]) -> ParameterUncertainty:
    """Return the sigma and the intervals of a profiled parameter.

    Args:
        found (_Found): Its profile.
        level_thresholds (tuple[float, float]): The rise of each coverage level, `GATE_LEVELS`
            order.

    Returns:
        ParameterUncertainty: The sigma, half the width of the crossing at the rise 1, if that
            crossing is closed on both sides and neither edge is a bound, else the reason; one
            interval per level with an edge on both sides, one open interval per level with an
            edge on one side only, and nothing at a level without an edge.
    """
    intervals: list[Interval] = []
    opened: list[OpenInterval] = []
    for level, threshold in zip(GATE_LEVELS, level_thresholds, strict=True):
        lower, upper = found.edges[found.thresholds.index(threshold)]
        if lower is None or upper is None:
            if lower is not None:
                edge = min(lower.value, found.estimate)
                opened.append(OpenInterval(level=level, lower=edge, at_bound=lower.at_bound))
            if upper is not None:
                edge = max(upper.value, found.estimate)
                opened.append(OpenInterval(level=level, upper=edge, at_bound=upper.at_bound))
            continue
        intervals.append(
            Interval(
                level=level,
                lower=min(lower.value, found.estimate),
                upper=max(upper.value, found.estimate),
                lower_at_bound=lower.at_bound,
                upper_at_bound=upper.at_bound,
            )
        )
    lower68, upper68 = found.edges[0]
    sigma: Uncertainty
    if lower68 is None or upper68 is None:
        truncated = any(edge is not None and edge.at_bound for edge in (lower68, upper68))
        sigma = NoSigma(reason="at_bound" if truncated else "profile_not_closed")
    elif lower68.at_bound or upper68.at_bound:
        sigma = NoSigma(reason="at_bound")
    elif upper68.value - lower68.value > 0.0:
        sigma = Sigma(value=(upper68.value - lower68.value) / 2.0, method="profile_likelihood")
    else:
        sigma = NoSigma(reason="zero_sigma")
    return ParameterUncertainty(
        name=found.name,
        estimate=found.estimate,
        sigma=sigma,
        intervals=tuple(intervals),
        open_intervals=tuple(opened),
    )


def _step(sigma: Uncertainty, estimate: float) -> float:
    """Return the grid step of a parameter.

    Args:
        sigma (Uncertainty): The T0 sigma of the parameter.
        estimate (float): The fitted value.

    Returns:
        float: Half the T0 sigma, else ``0.1 * max(|estimate|, 1e-3)``.
    """
    if isinstance(sigma, Sigma):
        return sigma.value / 2.0
    return _STEP_FRACTION * max(abs(estimate), _STEP_FLOOR)


def _selection(
    result: FitResult, names: Sequence[str] | None, excluded: frozenset[str]
) -> tuple[str, ...]:
    """Return the parameters to profile, in model order.

    Args:
        result (FitResult): The fit.
        names (Sequence[str] | None): The caller's choice; None for every free parameter.
        excluded (frozenset[str]): The parameters T0 left out.

    Returns:
        tuple[str, ...]: Free parameters that are not excluded, restricted to ``names`` if given.

    Raises:
        UncertaintyError: If a name is no parameter of the fit or is held fixed.
    """
    specs = dict(parameter_specs(result.request.model))
    if names is not None:
        for name in names:
            if name not in specs:
                problem = f"{shorten(name)} is no parameter of this fit"
                free = ", ".join(known for known, spec in specs.items() if spec.vary)
                next_step = f"use one of {free}" if free else "leave a parameter free in the fit"
                raise UncertaintyError(problem, next_step)
            if not specs[name].vary:
                problem = f"{shorten(name)} is held fixed, so it has no profile"
                raise UncertaintyError(problem, "profile a parameter that is free in the fit")
    wanted = None if names is None else set(names)
    return tuple(
        name
        for name, spec in specs.items()
        if spec.vary and name not in excluded and (wanted is None or name in wanted)
    )


class _Setting(BaseModel):
    """What every parameter of one profile run shares.

    Attributes:
        request (FitRequest): The fit.
        excluded (frozenset[str]): Parameters T0 excluded.
        selected (tuple[str, ...]): Parameters to profile.
        rss_hat (float): The chi2 recomputed at the endpoint by its stationarity check.
        scale (float): The divisor of a difference of residual sums: 1 with sigma, else ``s2``.
        level_thresholds (tuple[float, float]): The rise of each coverage level, `GATE_LEVELS`
            order: `interval_threshold` of the quantile family of ``scaling`` and the degrees of
            freedom.
        tau (float): The tolerance of the fit's stationarity check, reused on every refit.
        scaling (CovarianceScaling): ``absolute`` with sigma, ``scaled`` without.
        unscaled (Literal['no_dof', 'zero_sigma'] | None): Why no profile can be scaled; None if
            one can.
        max_steps (int): Most grid points per side.
        start (dict[str, float]): The endpoint values of the free parameters.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    request: FitRequest
    excluded: frozenset[str]
    selected: tuple[str, ...]
    rss_hat: float
    scale: float
    level_thresholds: tuple[float, float]
    tau: float
    scaling: CovarianceScaling
    unscaled: Literal["no_dof", "zero_sigma"] | None
    max_steps: int
    start: dict[str, float]


def _level_thresholds(scaling: CovarianceScaling, dof: int) -> tuple[float, float]:
    """Return the rise of each coverage level for a scaling.

    Args:
        scaling (CovarianceScaling): ``absolute`` gives the normal thresholds, ``scaled`` Student t.
        dof (int): Degrees of freedom of the fit.

    Returns:
        tuple[float, float]: `interval_threshold` at each of `GATE_LEVELS`; the normal pair where a
            scaled fit has no degree of freedom (nothing is profiled then).
    """
    if scaling == "scaled" and dof < 1:
        return 1.0, CHI2_1_95
    quantile = quantile_family(scaling)
    return interval_threshold(GATE_LEVELS[0], quantile, dof), interval_threshold(
        GATE_LEVELS[1], quantile, dof
    )


def _setting(
    result: FitResult, diagnostics: T0Diagnostics, selected: tuple[str, ...], max_steps: int
) -> _Setting:
    """Collect what the profiles of one fit share.

    Args:
        result (FitResult): The fit.
        diagnostics (T0Diagnostics): Its T0 diagnostics.
        selected (tuple[str, ...]): The parameters to profile.
        max_steps (int): Most grid points per side.

    Returns:
        _Setting: The scale of a rise, or why there is none, and the endpoint values.

    Raises:
        UncertaintyError: If the fit is a Poisson fit, which has no chi-square.
    """
    request, rss_hat = result.request, result.stationarity.chi2
    if rss_hat is None:
        problem = "a Poisson fit has no chi-square whose rise a profile could follow"
        raise UncertaintyError(problem, "profile a least-squares fit")
    weighted = request.data.sigma is not None
    unscaled: Literal["no_dof", "zero_sigma"] | None = None
    if not weighted and diagnostics.dof <= 0:
        unscaled = "no_dof"
    elif not weighted and is_zero_residual(rss_hat, request.data):
        unscaled = "zero_sigma"
    scale = 1.0 if weighted or unscaled is not None else rss_hat / diagnostics.dof
    scaling: CovarianceScaling = "absolute" if weighted else "scaled"
    return _Setting(
        request=request,
        excluded=frozenset(diagnostics.excluded),
        selected=selected,
        rss_hat=rss_hat,
        scale=scale,
        level_thresholds=_level_thresholds(scaling, diagnostics.dof),
        tau=result.stationarity.tau,
        scaling=scaling,
        unscaled=unscaled,
        max_steps=max_steps,
        start={p.name: p.value for p in result.outcome.parameters if p.vary},
    )


def _unprofiled(
    row: ParameterUncertainty, setting: _Setting, *, fixed: bool
) -> ParameterUncertainty:
    """Return a parameter that was not profiled, with the reason.

    Args:
        row (ParameterUncertainty): The T0 row of the parameter.
        setting (_Setting): The run's shared setting.
        fixed (bool): The fit did not vary the parameter: its value was set, or it is tied.

    Returns:
        ParameterUncertainty: ``fixed``, ``tied`` or ``excluded`` as T0 said, ``no_dof`` or
            ``zero_sigma`` where nothing can be scaled, else ``not_estimated``.
    """
    reason: NoSigmaReason = "not_estimated"
    if fixed:
        tied = isinstance(row.sigma, NoSigma) and row.sigma.reason == "tied"
        reason = "tied" if tied else "fixed"
    elif row.name in setting.excluded:
        reason = "excluded"
    elif row.name in setting.selected and setting.unscaled is not None:
        reason = setting.unscaled
    return ParameterUncertainty(name=row.name, estimate=row.estimate, sigma=NoSigma(reason=reason))


def _profile_parameter(
    solver: Engine,
    setting: _Setting,
    row: ParameterUncertainty,
    log: list[bool],
    flags: set[VerdictReason],
) -> tuple[ParameterUncertainty, ProfileTrace]:
    """Profile one parameter and collect the verdict reasons its profile gives.

    Args:
        solver (Engine): The engine that solves each refit.
        setting (_Setting): The run's shared setting.
        row (ParameterUncertainty): The T0 row; its sigma gives the step.
        log (list[bool]): Receives one entry per refit.
        flags (set[VerdictReason]): Receives the verdict reasons.

    Returns:
        tuple[ParameterUncertainty, ProfileTrace]: The sigma and intervals, and every evaluated
            point.
    """
    spec = dict(parameter_specs(setting.request.model))[row.name]
    ctx = _Context(
        request=setting.request,
        name=row.name,
        estimate=_Point(value=row.estimate, delta=0.0, start=setting.start),
        delta=_step(row.sigma, row.estimate),
        lower=spec.min,
        upper=spec.max,
        rss_hat=setting.rss_hat,
        scale=setting.scale,
        level_thresholds=setting.level_thresholds,
        tau=setting.tau,
        max_steps=setting.max_steps,
    )
    found = _profile_one(ctx, _refitter(solver, ctx, log, flags))
    edges = [edge for pair in found.edges for edge in pair]
    if any(edge is None for edge in edges):
        flags.add("profile_not_closed")
    if any(edge is not None and edge.at_bound for edge in edges):
        flags.add("parameter_at_bound")
    trace = ProfileTrace(
        name=found.name,
        values=tuple(p.value for p in found.points),
        delta_chi2=tuple(p.delta for p in found.points),
    )
    return _uncertainty(found, setting.level_thresholds), trace


def profile_likelihood(
    result: FitResult,
    *,
    engine: Engine | None = None,
    names: Sequence[str] | None = None,
    max_steps: int = MAX_STEPS,
) -> UncertaintyResult:
    """Return the T1 bound-aware profile-likelihood result of a fit.

    Per profiled parameter the result has a `Sigma` (half the width of the crossing at a rise of 1)
    where that crossing is closed on both sides and no bound truncates it, else the typed reason;
    intervals at the two coverage levels with their bound flags, at the `interval_threshold` of
    the quantile family (normal with sigma, Student t without), a level that closes on one side
    only as an open interval with that edge; and the profile trace of every evaluated
    point. The walk goes on until the rise reaches the 95 % threshold of the family.
    The covariance is ``not_a_covariance_method``. Parameters that are not profiled keep their
    reason: ``fixed``, ``tied`` and ``excluded`` as in T0, a free parameter left out of ``names`` is
    ``not_estimated``. The verdict names ``profile_not_closed`` for a side that could not be
    bracketed, ``profile_refit_failed`` for a refit the engine refused (`FitError`), that did not
    converge (`FLAT_REGION` with a height held at 0 excepted), was not finite or ended where the
    stationarity check of the fit fails (such a refit is not used),
    ``parameter_at_bound`` for an edge that is a bound, and ``non_stationary_endpoint`` if the fit's
    own check failed or a refit found a lower objective than the endpoint. Without sigma and with
    ``dof <= 0`` (``no_dof``) or a zero residual (``zero_sigma``) no profile can be scaled: those
    parameters are not profiled. It never raises for a degenerate fit. A profile passes no
    positive check, so a verdict without a reason is ``unflagged``, never
    ``defensible``; the chi-squared test of the given sigma stays with the T0 result.

    Cost: refits = grid points x free parameters; a regular parameter takes about 10 to 14, and
    one takes at most ``2 * (max_steps + 9)``. Each refit is one `Engine.solve` and the
    ``1 + n_free`` model evaluations of the stationarity check.

    Args:
        result (FitResult): The fit; its T0 result gives the step of each parameter.
        engine (Engine | None): Solves the refits; None uses spectrafit-core.
        names (Sequence[str] | None): Qualified names to profile; None profiles every free
            parameter that T0 did not exclude.
        max_steps (int): Most grid points tried on each side of the estimate; at least 1.

    Returns:
        UncertaintyResult: A ``t1_profile_likelihood`` result, parameters in the fit's order.

    Raises:
        UncertaintyError: If ``max_steps`` is below 1, a name in ``names`` is unknown or held
            fixed, or the fit is a Poisson fit, which has no chi-square.
    """
    if max_steps < 1:
        problem = f"max_steps is {max_steps}, below 1"
        raise UncertaintyError(problem, "allow at least one grid point per side")
    t0 = result.uncertainty
    diagnostics = t0.diagnostics
    if not isinstance(diagnostics, T0Diagnostics):
        problem = "the uncertainty of the fit is not a T0 result"
        raise UncertaintyError(problem, "profile a FitResult as fit_spectrum returns it")
    selected = _selection(result, names, frozenset(diagnostics.excluded))
    setting = _setting(result, diagnostics, selected, max_steps)
    solver = default_engine() if engine is None else engine
    flags: set[VerdictReason] = set()
    if not result.stationarity.passed:
        flags.add("non_stationary_endpoint")
    if "chi2_inconsistent_with_sigma" in t0.verdict.reasons:
        flags.add("chi2_inconsistent_with_sigma")
    specs = dict(parameter_specs(result.request.model))
    log: list[bool] = []
    rows: list[ParameterUncertainty] = []
    traces: list[ProfileTrace] = []
    for row in t0.parameters:
        spec = specs.get(row.name)
        if spec is None or row.name not in selected or setting.unscaled is not None:
            unprofiled = _unprofiled(row, setting, fixed=spec is not None and not spec.vary)
            if row.name in selected and setting.unscaled is not None:
                flags.add("profile_not_closed")
            rows.append(unprofiled)
            continue
        profiled, trace = _profile_parameter(solver, setting, row, log, flags)
        rows.append(profiled)
        traces.append(trace)
    return UncertaintyResult(
        method="t1_profile_likelihood",
        parameters=tuple(rows),
        covariance=NoCovariance(reason="not_a_covariance_method"),
        diagnostics=ProfileDiagnostics(
            scaling=setting.scaling,
            quantile=quantile_family(setting.scaling),
            dof=diagnostics.dof,
            max_threshold=max(
                [setting.level_thresholds[1], *(d for t in traces for d in t.delta_chi2)]
            ),
            traces=tuple(traces),
            n_refits=len(log),
            n_failed_refits=log.count(False),
        ),
        verdict=Verdict.of(flags),
    )


@register_profiler
def _profile_of_the_fit_door(result: FitResult, names: tuple[str, ...]) -> UncertaintyResult:
    """Profile the parameters a fit step names, with the default engine and step limit.

    Args:
        result (FitResult): The fit.
        names (tuple[str, ...]): Qualified names of free parameters.

    Returns:
        UncertaintyResult: `profile_likelihood` of these parameters.
    """
    return profile_likelihood(result, names=names)


class ProfileNotes(BaseModel):
    """What every door says about the profile intervals of a fit.

    Attributes:
        intervals (tuple[tuple[str, str], ...]): Name and text of each profiled parameter, then
            ``verdict`` with the reasons if the profile has any; empty without a profile.
        next_step (str | None): The call that profiles the parameters the data do not determine or
            determine poorly; None if there are none left without a profile.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    intervals: tuple[tuple[str, str], ...] = ()
    next_step: str | None = None

    @property
    def interval_lines(self) -> tuple[str, ...]:
        """Write the intervals as plain text.

        Returns:
            tuple[str, ...]: ``profile intervals`` and one indented line per entry; empty for none.
        """
        found = (f"  {name}: {text}" for name, text in self.intervals)
        return ("profile intervals", *found) if self.intervals else ()

    @property
    def next_lines(self) -> tuple[str, ...]:
        """Write the next step as plain text.

        Returns:
            tuple[str, ...]: One ``next:`` line; empty if there is no next step.
        """
        return () if self.next_step is None else (f"next: {self.next_step}",)


def profile_notes(
    t0: UncertaintyResult,
    stored: Sequence[UncertaintyResult],
    units: Mapping[str, str],
    warnings: Sequence[FitWarning],
) -> ProfileNotes:
    """Describe the profile a fit stores and the one it still needs; no refit runs here.

    Args:
        t0 (UncertaintyResult): The T0 result of the fit.
        stored (Sequence[UncertaintyResult]): The uncertainty results its storable form holds.
        units (Mapping[str, str]): The unit of each parameter; ``1`` or a missing one shows none.
        warnings (Sequence[FitWarning]): The warnings of the fit.

    Returns:
        ProfileNotes: The texts. The next step names the parameters without a profile that T0 or
            the engine calls not determined or poorly determined (`_next_profile`).
    """
    profile = next((r for r in stored if r.method == "t1_profile_likelihood"), None)
    diagnostics = None if profile is None else profile.diagnostics
    traced = (
        {trace.name for trace in diagnostics.traces}
        if isinstance(diagnostics, ProfileDiagnostics)
        else set[str]()
    )
    intervals: list[tuple[str, str]] = []
    for row in () if profile is None else profile.parameters:
        if row.name in traced:
            intervals.append((row.name, _interval_text(row, units.get(row.name, ""))))
        elif isinstance(row.sigma, NoSigma) and row.sigma.reason not in _SILENT:
            intervals.append((row.name, f"no profile ({row.sigma.reason})"))
    if profile is not None and profile.verdict.reasons:
        reasons = ", ".join(profile.verdict.reasons)
        intervals.append(("verdict", f"{profile.verdict.status}: {reasons}"))
    return ProfileNotes(intervals=tuple(intervals), next_step=_next_profile(t0, warnings, traced))


def fit_profile_notes(fit: FitResult) -> ProfileNotes:
    """Describe the profile a fit stores, the one it still needs, and a limit that keeps it open.

    A profile holds that trial fits failed, not why. Where a side stays open after a failed one, the
    first trial fit beyond the last point is run again, at most one for each side of a profiled
    parameter. It is refused where a tied parameter ends outside its own limits, and then the next
    step names that limit. No other fit runs here.

    Args:
        fit (FitResult): The fit.

    Returns:
        ProfileNotes: `profile_notes` of the fit; its next step starts with the limits, if any.
    """
    stored = () if fit.result is None else fit.result.uncertainty
    notes = profile_notes(fit.uncertainty, stored, fit.parameter_units, fit.warnings)
    profile = next((r for r in stored if r.method == "t1_profile_likelihood"), None)
    if profile is None or "profile_refit_failed" not in profile.verdict.reasons:
        return notes
    steps = [*_limits_in_the_way(fit, profile), notes.next_step]
    told = "; ".join(step for step in steps if step is not None)
    return notes.model_copy(update={"next_step": told or None})


def _limits_in_the_way(fit: FitResult, profile: UncertaintyResult) -> list[str]:
    """Say which limits of tied parameters keep a profile open.

    Args:
        fit (FitResult): The fit.
        profile (UncertaintyResult): Its profile.

    Returns:
        list[str]: One sentence for each tied parameter and what to do about it.
    """
    found: dict[str, tuple[str, dict[str, None]]] = {}
    for name, value in _next_trials(fit, profile):
        error = _refusal(fit, name, value)
        advice = None if error is None else trial_limit_advice(fit.request.model, error)
        if error is not None and advice is not None:
            found.setdefault(advice, (error.problem, {}))[1][name] = None
    return [
        f"the profile of {', '.join(names)} stays open because a trial fit was refused: "
        f"{problem}; {advice}; then fit again"
        for advice, (problem, names) in found.items()
    ]


def _next_trials(fit: FitResult, profile: UncertaintyResult) -> list[tuple[str, float]]:
    """List the first value beyond the last point on each open side of a profile.

    Args:
        fit (FitResult): The fit.
        profile (UncertaintyResult): Its profile.

    Returns:
        list[tuple[str, float]]: The profiled parameter and the value its trial fit holds it at. A
            side that used all of its `MAX_STEPS` has none, since no fit ran beyond.
    """
    diagnostics = profile.diagnostics
    traces = diagnostics.traces if isinstance(diagnostics, ProfileDiagnostics) else ()
    specs = dict(parameter_specs(fit.request.model))
    level = GATE_LEVELS[-1]
    trials: list[tuple[str, float]] = []
    for trace in traces:
        row = next(r for r in profile.parameters if r.name == trace.name)
        if any(interval.level == level for interval in row.intervals):
            continue
        edges = next((o for o in row.open_intervals if o.level == level), None)
        t0 = next(r for r in fit.uncertainty.parameters if r.name == trace.name)
        delta, spec = _step(t0.sigma, t0.estimate), specs[trace.name]
        reach = (MAX_STEPS + 0.5) * delta
        below, above = trace.values[0] - delta, trace.values[-1] + delta
        if (edges is None or edges.lower is None) and t0.estimate - below < reach:
            trials.append((trace.name, below if spec.min is None else max(below, spec.min)))
        if (edges is None or edges.upper is None) and above - t0.estimate < reach:
            trials.append((trace.name, above if spec.max is None else min(above, spec.max)))
    return trials


def _refusal(fit: FitResult, name: str, value: float) -> FitError | None:
    """Run one trial fit of a profile again for the reason it was refused.

    Args:
        fit (FitResult): The fit.
        name (str): The profiled parameter.
        value (float): The value it is held at.

    Returns:
        FitError | None: The refusal; None where the engine gives an outcome.
    """
    request = fit.request
    start = {p.name: p.value for p in fit.outcome.parameters if p.vary}
    trial = FitRequest(
        model=_fixed_model(request.model, name, value, start),
        data=request.data,
        settings=request.settings,
    )
    try:
        default_engine().solve(trial)
    except FitError as error:
        return error
    return None


def _named(warnings: Sequence[FitWarning], kinds: Collection[EngineWarningKind]) -> set[str]:
    """Collect the parameters that warnings of the engine name.

    Args:
        warnings (Sequence[FitWarning]): The warnings of a fit.
        kinds (Collection[EngineWarningKind]): The kinds to read.

    Returns:
        set[str]: Qualified names; empty where no warning is of these kinds or none names one.
    """
    return {
        name
        for warning in warnings
        if isinstance(warning, EngineWarning) and warning.kind in kinds
        for name in warning.parameters
    }


def _undetermined(t0: UncertaintyResult, warnings: Sequence[FitWarning]) -> set[str]:
    """Name the parameters the data do not determine.

    Args:
        t0 (UncertaintyResult): The T0 result of the fit.
        warnings (Sequence[FitWarning]): The warnings of the fit.

    Returns:
        set[str]: Those whose T0 sigma is withheld as ``rank_deficient`` and those the engine names
            so. Either can be silent where the other speaks: T0 at an endpoint of a stopped fit.
    """
    withheld = {
        row.name
        for row in t0.parameters
        if isinstance(row.sigma, NoSigma) and row.sigma.reason == "rank_deficient"
    }
    return withheld | _named(warnings, {"rank_deficient"})


def _next_profile(
    t0: UncertaintyResult, warnings: Sequence[FitWarning], traced: Collection[str]
) -> str | None:
    """Name the call that profiles the parameters a warning calls undetermined; it runs nothing.

    A parameter that is both not determined and poorly determined counts as not determined. A
    warning that names no parameter gives no call: the one for no degree of freedom, and a T0
    verdict ``ill_conditioned`` without a warning of the engine beside it. A parameter that no
    longer changes the curve is named as well, although its profile stays flat or counts the rise
    from a point that is no minimum: its own warning, ``stopped_on_plateau``, names the remedy,
    another start.

    Args:
        t0 (UncertaintyResult): The T0 result of the fit.
        warnings (Sequence[FitWarning]): The warnings of the fit.
        traced (Collection[str]): The parameters profiled already.

    Returns:
        str | None: The next step with the field ``profile`` and the option of the command line,
            the parameters that are not determined first; None without such a parameter, and for a
            Poisson fit, which has no chi-square to profile.
    """
    diagnostics = t0.diagnostics
    if not isinstance(diagnostics, T0Diagnostics) or diagnostics.chi2 is None:
        return None
    left = [
        row.name
        for row in t0.parameters
        if row.name not in traced
        and not (isinstance(row.sigma, NoSigma) and row.sigma.reason in _NOT_PROFILED)
    ]
    undetermined, doubted = _undetermined(t0, warnings), _named(warnings, _POORLY)
    missing = [name for name in left if name in undetermined]
    poorly = [name for name in left if name in doubted - undetermined]
    names = [*missing, *poorly]
    if not names:
        return None
    call = json.dumps(names[:_NAMED_IN_A_HINT])
    more = len(names) - _NAMED_IN_A_HINT
    kinds = "undetermined or poorly determined" if poorly else "undetermined"
    rest = f"; {more} more parameters are {kinds}" if more > 0 else ""
    problem = _problem(
        missing[:_NAMED_IN_A_HINT], poorly[: max(0, _NAMED_IN_A_HINT - len(missing))]
    )
    return (
        f"{problem}; fit again with profile={call} for their "
        f"profile intervals (sf fit fit ... --profile '{call}'){rest}"
    )


def _problem(missing: Sequence[str], poorly: Sequence[str]) -> str:
    """Say what the data leave open, "not determined" apart from "poorly determined".

    Args:
        missing (Sequence[str]): The named parameters the data do not determine.
        poorly (Sequence[str]): The named parameters the data determine only poorly. A warning may
            name one for its correlation with another, hence "alone or together".

    Returns:
        str: The clause that leads the next step; it repeats the names only where both groups
            have some.
    """
    if not poorly:
        return "the data do not determine these parameters"
    if not missing:
        return "the data determine these parameters only poorly, alone or together"
    return (
        f"the data do not determine {', '.join(missing)} and determine {', '.join(poorly)} only "
        "poorly, alone or together"
    )


def _interval_text(row: ParameterUncertainty, unit: str) -> str:
    """Write the intervals of a profiled parameter, one per coverage level.

    Args:
        row (ParameterUncertainty): The parameter.
        unit (str): Its unit; ``1`` or an empty one is not written.

    Returns:
        str: The estimate, then per level both edges, or the one edge and the open side, or that
            the level is open at both sides; an edge that is a parameter bound says so.
    """
    suffix = f" {unit}" if unit not in {"", "1"} else ""
    texts = [f"{_edge_text(row.estimate, _narrowest(row))}{suffix}"]
    closed = {interval.level: interval for interval in row.intervals}
    opened = {interval.level: interval for interval in row.open_intervals}
    for level in GATE_LEVELS:
        lower: str | None = None
        upper: str | None = None
        if level in closed:
            both = closed[level]
            lower = _marked_edge(both.lower, row.estimate, at_bound=both.lower_at_bound)
            upper = _marked_edge(both.upper, row.estimate, at_bound=both.upper_at_bound)
        elif level in opened:
            one = opened[level]
            if one.lower is not None:
                lower = _marked_edge(one.lower, row.estimate, at_bound=one.at_bound)
            if one.upper is not None:
                upper = _marked_edge(one.upper, row.estimate, at_bound=one.at_bound)
        texts.append(f"{100.0 * level:.4g} % {_span(lower, upper, suffix)}")
    return "; ".join(texts)


def _span(lower: str | None, upper: str | None, suffix: str) -> str:
    """Write the range between two edges, either of which may be missing.

    Args:
        lower (str | None): The lower edge; None where the interval is open below.
        upper (str | None): The upper edge; None where it is open above.
        suffix (str): The unit with a leading space, or nothing.

    Returns:
        str: The range, or which side is open.
    """
    if lower is None and upper is None:
        return "open at both sides"
    if upper is None:
        return f"from {lower}{suffix}, open above"
    if lower is None:
        return f"up to {upper}{suffix}, open below"
    return f"{lower} to {upper}{suffix}"


def _marked_edge(edge: float, estimate: float, *, at_bound: bool) -> str:
    """Write an edge and say so if it is a parameter bound.

    Args:
        edge (float): The edge.
        estimate (float): The fitted value, which gives the digits.
        at_bound (bool): The edge is a bound, not a crossing of the profile.

    Returns:
        str: The number, with ``(parameter bound)`` where it is one.
    """
    text = _edge_text(edge, abs(edge - estimate))
    return f"{text} (parameter bound)" if at_bound else text


def _narrowest(row: ParameterUncertainty) -> float:
    """Return the smallest distance of an edge from the estimate; 0 without one.

    Args:
        row (ParameterUncertainty): The parameter.

    Returns:
        float: The distance, zero ones left out.
    """
    edges = [
        edge
        for interval in (*row.intervals, *row.open_intervals)
        for edge in (interval.lower, interval.upper)
        if edge is not None and edge != row.estimate
    ]
    return min((abs(edge - row.estimate) for edge in edges), default=0.0)


def _edge_text(value: float, distance: float) -> str:
    """Write a number with three significant digits of its distance from the estimate.

    Args:
        value (float): The number.
        distance (float): The distance; 0 writes six significant digits.

    Returns:
        str: The number with 3 to 17 significant digits.

    Examples:
        >>> _edge_text(7110.012345, 0.0123)
        '7110.0123'
        >>> _edge_text(1.5, 0.0)
        '1.5'
    """
    if value == 0.0 or distance == 0.0:
        return f"{value:.6g}"
    digits = 3 + math.floor(math.log10(abs(value))) - math.floor(math.log10(distance))
    return f"{value:.{min(max(digits, 3), 17)}g}"
