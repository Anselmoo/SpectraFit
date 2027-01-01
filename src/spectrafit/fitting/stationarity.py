"""The SpectraFit 2 stationarity check of a fit endpoint.

The check asks whether a Gauss-Newton step from the endpoint would still lower χ². It is
computed from the model alone: a finite-difference Jacobian built from calls of ``evaluate``,
never the solver's Jacobian, so it stays independent of the engine that produced the endpoint.
This module does not import ``spectrafit_core``.

Rules:

- Free parameters only (``vary=True``), in model order.
- Active bound (core's rule): ``θ - lo <= 1e-4 · (hi - lo)`` (lower, tested first) or
  ``hi - θ <= 1e-4 · (hi - lo)`` (upper) for a two-sided box; for a one-sided bound the
  tolerance is ``1e-4 · max(|θ_start|, 1)`` with ``θ_start`` the spec's start value.
- Exclusion: a component whose declared
  amplitude parameter is free and at an active bound, and whose chi-squared contribution
  ``‖(f(θ) - f(θ with the amplitude 0)) / sigma‖²`` is at most ``tau`` in the units of the
  predicted decrease (the data cannot see the peak: it is absent), has its free shape parameters
  excluded from the Jacobian. Without sigma the contribution is divided by ``s² = RSS / dof``;
  where ``s²`` is undefined or 0, only a contribution of exactly 0 is absent. The contribution
  reads neither the start values nor the box, nor, with sigma, the units of the data: a peak of
  427 sigma at amplitude 1e-4 is present, an amplitude of 50 in ``[0, 1e6]`` is active (1e-4 of
  the box is 100) but not absent. Absence needs an active amplitude, so for a one-sided bound
  the at-bound tolerance ``1e-4 · max(|θ_start|, 1)`` still decides it: there the start value
  gates absence. A peak capped where the data see it keeps its shape parameters
  differenced. Excluded parameters are never differenced, have the rule kind
  ``"excluded"`` with step 0 and are never held (exclusion takes precedence). A fixed
  amplitude never triggers exclusion.
- Differences, step scale ``L_j`` the feature scale the component states for the parameter, such
  as the peak width for a position or the height of the whole curve for a peak height
  (`spectrafit.model.feature_scale`),
  never the size of a position:
  central with ``h_j = ε^(1/3) · L_j``; at an active bound one-sided into the box with
  ``h_j = ε^(1/2) · L_j``; one-sided into the box with ``h_j = ε^(1/3) · L_j`` where a central
  step would leave the box. A one-sided kind names the bound the column is one-sided at:
  ``"one_sided_lower"`` steps up from (near) the lower bound, ``"one_sided_upper"`` steps down
  from (near) the upper bound. Where a central step would leave the box on both sides, the
  column steps towards the larger room. A step never leaves the box: where the room is
  smaller than ``h_j``, the step is shortened to the room.
- Ties: a parameter that ties carry into others takes the smallest of its own scale and theirs,
  each divided by the slope of the tie.
- A parameter without a stated scale starts from the length of the axis (a position) or from
  ``max(|θ_j|, 1e-3)`` and is differenced with ``h_j`` and ``h_j / 2``. The finer column is used;
  where the two differ by more than `COLUMN_RTOL` of its norm and more than rounding, the rule
  says ``"unresolved"``.
- Where a shifted value, of the parameter or of one tied to it, rounds to the unshifted one, the
  column is refused: it is 0, its step is 0 and the rule says ``"refused"``. The check
  then says nothing about that direction, so T0 gives no parameter a sigma and its verdict names
  ``stationarity_not_checked``. A tied parameter of a component with amplitude 0 loses nothing.
- Residual ``r = (y - f) / sigma`` with sigma, the raw residual ``y - f`` without; gradient
  ``g = -2 J_rᵀ r`` with ``J_r`` the Jacobian of the model divided by sigma.
- Held: active and not excluded, the gradient points out of the box (lower: ``g > 0``,
  upper: ``g < 0``) and the single-column decrease exceeds ``tau``: ``(J_j^T r)^2 / ||J_j||^2``
  in the units of the predicted decrease (divided by ``s^2`` without sigma). A converged
  interior optimum that merely lies inside core's tolerance has a gradient of rounding size
  whose sign is the solver's direction of approach; it is not held. The amplitude of an absent
  component is held as well, unless its gradient points into the box and its single-column
  decrease exceeds ``tau`` (the data want the peak back, and the check must see that column).
  At an RSS that is zero to rounding (`spectrafit.signal.zero`) or, without sigma, at
  ``dof <= 0`` only absent amplitudes are held.
- Step: ``numpy.linalg.lstsq(rcond=None)``, or its equal without threads for a large fit
  (`least_squares`, `is_large`), on the columns of the remaining parameters, each
  scaled by ``max(|θ_j|, 1e-3)``; predicted ``ΔRSS = ‖J_F p_F‖²``.
- Decrease: with sigma, ``Δχ² = ΔRSS`` (``decrease_kind="delta_chi2"``); without sigma,
  ``Δχ²_s = ΔRSS / s²`` with ``s² = RSS / dof``, ``dof = n - n_free``
  (``"delta_chi2_scaled"``). ``gn_rel = ΔRSS / RSS`` is reported for parity with core and
  never decides. ``passed = predicted_decrease <= tau``.
- Realised decrease R: one more evaluation at ``θ + p`` (unscaled step on the remaining
  parameters), clipped to the box; ``R = χ²(θ) - χ²(θ + p)`` in the units of the predicted
  decrease. R is the full step, no line search, so at a far stall it can be large and negative.

Edge cases: an RSS that is zero to rounding (`spectrafit.signal.zero`, scale
``sum((y / sigma)^2)`` with sigma and ``sum(y^2)`` without) gives a predicted and realised
decrease of 0 and ``gn_rel = 0`` (no residual is left to project), so the check passes.
Without sigma and with ``dof <= 0`` the scale ``s²`` is undefined and the check raises
`FitError` naming dof, rather than passing silently; with sigma ``dof <= 0`` is allowed. A
non-finite model value raises `FitError`, the one error a caller catches for a degenerate fit;
a model of the wrong length is a broken model and raises a plain ``ValueError``.

What the label promises: "at rest here" says that no small change of the parameters lowers
chi-squared noticeably. It does not say that the endpoint is the best minimum. A shape parameter
that the data do not see, because the height of its peak is zero or its difference column is
rounding only (`vanished_columns`), was not checked, and the label names it. The naming is text
only: it takes nothing out of the check and changes no number, verdict or warning kind.

Where the parts are: `spectrafit.fitting.stable_algebra` has the products and decompositions,
`spectrafit.fitting.difference_steps` the bounds, steps and columns,
`spectrafit.fitting.linearisation` the model linearised at the endpoint, and
`spectrafit.fitting.stationarity_text` the sentences. This module holds the check and its report.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
from numpy.linalg import LinAlgError

from spectrafit.errors import describe
from spectrafit.fitting.difference_steps import (
    THETA_FLOOR,
    Evaluate,
    _lower,
    _upper,
    call_model,
)
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.linearisation import (
    TAU_DEFAULT,
    Linearisation,
    _linearise,
    _residual,
    _sigma,
)
from spectrafit.fitting.stable_algebra import _EPS, dot, gram, least_squares, norm, times
from spectrafit.fitting.stationarity_text import _component_of, _taken, at_rest_text
from spectrafit.fitting.types import (
    BoundSide,
    ColumnStatus,
    DecreaseKind,
    DifferenceKind,
    DifferenceRule,
    FitData,
    FitError,
    StationarityCheck,
    StationarityWarning,
    UnseenShape,
)
from spectrafit.model.components import FitModel
from spectrafit.signal.zero import is_zero_residual

METHOD_ID: Final = "stationarity-projected-gauss-newton"
"""Identifier of this check."""


def _held(
    plan: Sequence[tuple[str, DifferenceKind, float]],
    active: Mapping[str, BoundSide],
    gradient: Vector,
) -> list[bool]:
    """Return, per planned column, whether the parameter is held at its bound.

    Args:
        plan (Sequence[tuple[str, DifferenceKind, float]]): Planned columns.
        active (Mapping[str, BoundSide]): Active bounds.
        gradient (Vector): ``-2 J_rᵀ r`` per planned column.

    Returns:
        list[bool]: True where the gradient points out of the box at an active bound.
    """
    return [
        (active.get(name) == "lower" and bool(gradient[k] > 0))
        or (active.get(name) == "upper" and bool(gradient[k] < 0))
        for k, (name, _, _) in enumerate(plan)
    ]


def _gauss_newton(scaled: Vector, residual: Vector) -> tuple[float, Vector]:
    """Return the predicted RSS decrease and the scaled step of a Gauss-Newton step.

    Args:
        scaled (Vector): Column-scaled Jacobian of the residual model (non-held columns).
        residual (Vector): Residual.

    Returns:
        tuple[float, Vector]: ``‖J q‖²`` and ``q``; zero when there is no column.

    Raises:
        FitError: The least-squares solver finds no solution, as for a column that is not finite.
    """
    if scaled.shape[1] == 0:
        return 0.0, np.zeros(0, dtype=np.float64)
    try:
        q = least_squares(scaled, residual)
    except LinAlgError as error:
        problem = f"the Gauss-Newton step has no solution ({describe(error)})"
        advice = "rescale the data or bound the parameters"
        raise FitError(problem, advice) from error
    return float(np.sum(times(scaled, q) ** 2)), q


def _units(rss: float, dof: int, *, weighted: bool) -> float:
    """Return the divisor that turns an RSS decrease into the reported decrease.

    Args:
        rss (float): RSS at the endpoint; positive.
        dof (int): Degrees of freedom.
        weighted (bool): Whether sigma was given.

    Returns:
        float: 1 with sigma, ``s² = RSS / dof`` without.

    Raises:
        FitError: Without sigma and with ``dof <= 0``.
    """
    if weighted:
        return 1.0
    if dof <= 0:
        problem = f"dof = {dof} <= 0 without sigma: s^2 = RSS / dof is undefined"
        raise FitError(problem, "give sigma, add points or fix parameters")
    return rss / dof


def _is_exact(lin: Linearisation) -> bool:
    r"""Tell whether the endpoint residual is zero to rounding (`is_zero_residual`).

    The scale is :math:`\sum_i (y_i / \sigma_i)^2` with sigma and :math:`\sum_i y_i^2`
    without, over the unmasked points: the residual sum of squares is compared with the data in
    its own units, so a weighted fit of large counts is not taken for an exact one.

    Args:
        lin (Linearisation): The model linearised at the endpoint.

    Returns:
        bool: True if ``lin.rss`` is rounding of the data.
    """
    data = lin.data
    y = (
        data.y
        if data.sigma is None
        else tuple(v / s for v, s in zip(data.y, data.sigma, strict=True))
    )
    return is_zero_residual(lin.rss, y, data.masked)


def held_names(lin: Linearisation, tau: float = TAU_DEFAULT) -> tuple[str, ...]:
    """Return the parameters held at an active bound, in free order.

    A parameter is held if it is active by core's rule, not excluded, its gradient points out of the
    box and the chi-squared decrease of a Gauss-Newton step on its column alone,
    ``(J_j^T r)^2 / ||J_j||^2``, exceeds ``tau`` in the units of the predicted decrease (divided
    by ``s^2 = RSS / dof`` without sigma); a zero column is never held this way. The amplitude
    of an absent component (`Linearisation.absent`) is held unless its gradient points into the
    box and its single-column decrease exceeds ``tau``. The check and the T0
    covariance both read this set, so they cannot disagree about it. At ``RSS == 0``, and
    without sigma at ``dof <= 0``, where ``s^2`` is undefined, only absent amplitudes are held.

    Args:
        lin (Linearisation): The model linearised at the endpoint.
        tau (float): Tolerance on the single-column decrease.

    Returns:
        tuple[str, ...]: The held names.
    """
    absent = frozenset(lin.absent)
    if _is_exact(lin) or (not lin.weighted and lin.dof <= 0):
        return tuple(name for name, _, _ in lin.plan if name in absent)
    jac, residual = lin.jacobian_array(), lin.residual_array()
    with np.errstate(all="ignore"):
        projection = gram(jac, residual)
        norm2 = np.sum(jac * jac, axis=0)
        drop = np.where(norm2 > 0.0, projection**2 / np.where(norm2 > 0.0, norm2, 1.0), 0.0)
        drop = drop / _units(lin.rss, lin.dof, weighted=lin.weighted)
    active = {bound.name: bound.side for bound in lin.active}
    out = _held(lin.plan, active, -2.0 * projection)
    names: list[str] = [
        name
        for (name, _, _), points_out, decrease in zip(lin.plan, out, drop, strict=True)
        if (points_out and bool(decrease > tau))
        or (name in absent and (points_out or not bool(decrease > tau)))
    ]
    return tuple(names)


def _length(values: Vector) -> float:
    """Return the Euclidean length of a vector whose squares may leave the range of a float.

    Args:
        values (Vector): ``(n,)``.

    Returns:
        float: ``||values||``.
    """
    size = float(np.max(np.abs(values), initial=0.0))
    return size * norm(values / size) if 0.0 < size < math.inf else size


def _curve_rounding(lin: Linearisation) -> float:
    r"""Return the most by which two evaluations of the unchanged curve differ.

    Args:
        lin (Linearisation): The model linearised at the endpoint.

    Returns:
        float: :math:`\varepsilon \lVert f / \sigma \rVert` over the unmasked points, without
            sigma :math:`\varepsilon \lVert f \rVert`.
    """
    sigma, curve = _sigma(lin.data), np.array(lin.f0, dtype=np.float64)
    if sigma is not None:
        curve = curve / sigma
    curve[list(lin.data.masked)] = 0.0
    return _EPS * _length(curve)


def vanished_columns(lin: Linearisation) -> tuple[str, ...]:
    r"""Return the parameters whose difference column is rounding only.

    A column is the difference of two evaluations of the curve :math:`f` a distance :math:`w`
    apart. A stored value carries a relative error of at most :math:`\varepsilon / 2`, so two
    evaluations of an unchanged curve differ by at most :math:`\varepsilon |f|` per point. The
    column of parameter :math:`j` has vanished where

    .. math:: w \lVert J_j \rVert \le \varepsilon \lVert f \rVert,

    both divided by sigma and without the masked points; the bound itself counts as vanished. The
    limit comes from the arithmetic alone and is no tolerance to choose.

    This is the raw test of a column. It knows nothing of heights, bounds or absent peaks, and it
    drops nothing for them: any differenced parameter can be named, a height or a background too.
    Not named are parameters without a column (`Linearisation.excluded`) and refused ones
    (`Linearisation.refused`), whose shift was lost, so that their zero column says nothing.

    Args:
        lin (Linearisation): The model linearised at the endpoint.

    Returns:
        tuple[str, ...]: Their qualified names, free order.
    """
    limit, jac = _curve_rounding(lin), lin.jacobian_array()
    widths = [abs(step) * (2.0 if kind == "central" else 1.0) for _, kind, step in lin.plan]
    return tuple(
        name
        for k, (name, _, _) in enumerate(lin.plan)
        if widths[k] > 0.0 and widths[k] * _length(jac[:, k]) <= limit
    )


def _height_is_zero(lin: Linearisation, height: str) -> bool:
    """Tell whether a component is unseen because of its height, not of its place or shape.

    Args:
        lin (Linearisation): The model linearised at the endpoint.
        height (str): The qualified height of the component.

    Returns:
        bool: True at a height of 0, and where a height that has an effect of its own adds no more
            than rounding to the curve. False for a peak outside the data.
    """
    value = abs(lin.endpoint[height])
    if value == 0.0:
        return True
    differenced = [name for name, _, _ in lin.plan]
    if height not in differenced or height in {*vanished_columns(lin), *lin.refused}:
        return False
    column = lin.jacobian_array()[:, differenced.index(height)]
    return value * _length(column) <= _curve_rounding(lin)


def _unseen(lin: Linearisation) -> tuple[UnseenShape, ...]:
    """Return the shapes the label names beside those the check leaves out.

    Args:
        lin (Linearisation): The model linearised at the endpoint.

    Returns:
        tuple[UnseenShape, ...]: The shape parameters whose column vanished, one entry per
            component, model order.
    """
    vanished = frozenset(vanished_columns(lin))
    return tuple(
        UnseenShape(names=names, why="height_zero" if _height_is_zero(lin, height) else "no_effect")
        for height, shape in lin.shapes
        if (names := tuple(name for name in shape if name in vanished))
    )


def stationarity_from(lin: Linearisation, tau: float = TAU_DEFAULT) -> StationarityCheck:
    """Return the stationarity check of a linearisation.

    Evaluates the model once more, at the clipped Gauss-Newton step.

    Args:
        lin (Linearisation): The model linearised at the endpoint.
        tau (float): Tolerance on the predicted decrease.

    Returns:
        StationarityCheck: The check block of the fit result.

    Raises:
        FitError: The model is not finite at the step, the Gauss-Newton step has no solution, the
            residual sum of squares or its decrease is not finite, or there is no sigma and
            ``dof <= 0``.
        ValueError: The model has the wrong length.
    """  # noqa: DOC502  # raised by the helpers
    data, base, plan = lin.data, lin.endpoint, lin.plan
    n = len(data.y)
    jac, residual, rss = lin.jacobian_array(), lin.residual_array(), lin.rss
    held = held_names(lin, tau)
    stepping = [k for k, (name, _, _) in enumerate(plan) if name not in held]
    theta = np.array([base[plan[k][0]] for k in stepping], dtype=np.float64)
    scale = np.maximum(np.abs(theta), THETA_FLOOR)
    delta_rss, q = _gauss_newton(jac[:, stepping] * scale, residual)

    specs = dict(lin.specs)
    trial = dict(base)
    for k, step in zip(stepping, q * scale, strict=True):
        name = plan[k][0]
        moved = base[name] + float(step)
        trial[name] = min(max(moved, _lower(specs[name])), _upper(specs[name]))
    trial_residual = _residual(data, call_model(lin.evaluate, trial, n))
    realised_rss = rss - dot(trial_residual, trial_residual)

    if _is_exact(lin):
        predicted, realised, gn_rel = 0.0, 0.0, 0.0
    else:
        units = _units(rss, lin.dof, weighted=lin.weighted)
        predicted, realised, gn_rel = delta_rss / units, realised_rss / units, delta_rss / rss
    if not all(math.isfinite(v) for v in (rss, predicted, realised, gn_rel)):
        # The residual overflowed (or its trial step did): no decrease can be read from it.
        problem = "the residual sum of squares or its decrease at the trial step is not finite"
        raise FitError(problem, "rescale the data or bound the parameters")
    decrease_kind: DecreaseKind = "delta_chi2" if lin.weighted else "delta_chi2_scaled"
    steps = {name: (kind, abs(step)) for name, kind, step in plan}
    status: dict[str, ColumnStatus] = dict.fromkeys(lin.unresolved, "unresolved")
    status.update(dict.fromkeys(lin.refused, "refused"))
    return StationarityCheck(
        chi2=rss,
        dof=lin.dof,
        decrease_kind=decrease_kind,
        predicted_decrease=predicted,
        gn_rel=gn_rel,
        realised_decrease=realised,
        tau=tau,
        passed=predicted <= tau,
        active=lin.active,
        held=held,
        excluded=lin.excluded,
        rules=tuple(
            DifferenceRule(
                name=name,
                kind=steps[name][0],
                step=steps[name][1],
                column=status.get(name, "used"),
            )
            if name in steps
            else DifferenceRule(name=name, kind="excluded", step=0.0)
            for name in lin.free
        ),
        unseen=_unseen(lin),
    )


def _check(  # noqa: PLR0913  # `exclude` exists for tests only
    evaluate: Evaluate,
    model: FitModel,
    data: FitData,
    values: Mapping[str, float],
    *,
    tau: float,
    exclude: bool,
) -> StationarityCheck:
    """Run the check; ``exclude=False`` keeps absent components in (tests only).

    Args:
        evaluate (Evaluate): The model.
        model (FitModel): Model with bounds, start values and vary flags.
        data (FitData): y and optional sigma at the abscissa ``evaluate`` uses.
        values (Mapping[str, float]): The endpoint, every qualified parameter name.
        tau (float): Tolerance.
        exclude (bool): Apply the amplitude-bound exclusion.

    Returns:
        StationarityCheck: The check block.
    """
    lin = _linearise(evaluate, model, data, values, absence=tau if exclude else None)
    return stationarity_from(lin, tau)


def check_stationarity(
    evaluate: Evaluate,
    model: FitModel,
    data: FitData,
    values: Mapping[str, float],
    *,
    tau: float = TAU_DEFAULT,
) -> StationarityCheck:
    """Check a fit endpoint for stationarity from model evaluations alone.

    The rules are in the module docstring. ``evaluate`` is the only thing called: once at the
    endpoint, once or twice per differenced parameter (twice as often without a stated feature
    scale), and once at the clipped step. Each call gets a fresh mapping.

    Args:
        evaluate (Evaluate): The model at the data abscissa for a full parameter mapping.
        model (FitModel): Model with bounds, start values and vary flags.
        data (FitData): y and optional sigma (sigma-weighted χ² when given).
        values (Mapping[str, float]): The endpoint, a value for every qualified name.
        tau (float): Tolerance on the predicted decrease.

    Returns:
        StationarityCheck: The check block of the fit result.

    Examples:
        >>> import numpy as np
        >>> from spectrafit.model.components import (
        ...     LinearBackground,
        ...     ParameterSpec,
        ...     parameter_names,
        ... )
        >>> p = ParameterSpec(value=0.0)
        >>> model = FitModel(components=(LinearBackground(id="bg", slope=p, intercept=p),))
        >>> x = np.array([0.0, 1.0, 2.0, 3.0])
        >>> y, sigma = (1.0, 3.0, 5.0, 7.0), (1.0, 1.0, 1.0, 1.0)
        >>> data = FitData(x=tuple(x), y=y, sigma=sigma, axis_unit="1", value_unit="1")
        >>> slope, intercept = parameter_names(model)
        >>> def line(v):
        ...     return v[slope] * x + v[intercept]
        >>> check = check_stationarity(line, model, data, {slope: 2.0, intercept: 0.0})
        >>> check.passed, round(check.predicted_decrease, 6)
        (False, 4.0)
    """
    return _check(evaluate, model, data, values, tau=tau, exclude=True)


def unseen_shapes(check: StationarityCheck) -> tuple[UnseenShape, ...]:
    """Return every shape the label "at rest here" names.

    Args:
        check (StationarityCheck): The check, also one without `StationarityCheck.unseen`.

    Returns:
        tuple[UnseenShape, ...]: One per component: first the shapes the check leaves out, then
            ``check.unseen``.
    """
    absent: dict[str, list[str]] = {}
    for name in check.excluded:
        absent.setdefault(_component_of(name), []).append(name)
    left_out = tuple(UnseenShape(names=tuple(names), why="left_out") for names in absent.values())
    return (*left_out, *check.unseen)


def at_rest_label(check: StationarityCheck) -> str:
    """Return the label of a check (`at_rest_text`).

    Args:
        check (StationarityCheck): The check.

    Returns:
        str: The label.
    """
    names = [rule.name for rule in check.rules]
    return at_rest_text(check.predicted_decrease, unseen_shapes(check), names, passed=check.passed)


def stationarity_warning(check: StationarityCheck) -> StationarityWarning | None:
    """Return the non-stationarity warning for a failed check, None for a passed one.

    Args:
        check (StationarityCheck): The check.

    Returns:
        StationarityWarning | None: The warning with predicted and realised decrease; its message is
            the label (`at_rest_label`) and what the step does as far as the bounds allow.
    """
    if check.passed:
        return None
    return StationarityWarning(
        predicted_decrease=check.predicted_decrease,
        realised_decrease=check.realised_decrease,
        tau=check.tau,
        held=check.held,
        excluded=check.excluded,
        message=f"{at_rest_label(check)} {_taken(check.realised_decrease)}",
    )


def _names(items: Sequence[str]) -> str:
    """Return names joined by commas, or ``none``.

    Args:
        items (Sequence[str]): Names.

    Returns:
        str: The list.
    """
    return ", ".join(items) if items else "none"


def format_stationarity(check: StationarityCheck) -> tuple[str, ...]:
    """Return the report lines of a stationarity check: value, tolerance, pass/fail.

    Args:
        check (StationarityCheck): The check.

    Returns:
        tuple[str, ...]: Plain ASCII lines, no trailing newline.

    Examples:
        >>> from spectrafit.fitting.types import StationarityCheck
        >>> c = StationarityCheck(
        ...     chi2=10.0,
        ...     dof=8,
        ...     decrease_kind="delta_chi2",
        ...     predicted_decrease=2e-6,
        ...     gn_rel=2e-7,
        ...     realised_decrease=1e-6,
        ...     tau=1e-3,
        ...     passed=True,
        ... )
        >>> format_stationarity(c)[1]
        '  predicted decrease delta_chi2 = 2.000e-06 (tolerance 1.0e-03)'
    """
    verdict = f"{'PASS' if check.passed else 'FAIL'}. {at_rest_label(check)}"
    active = [f"{bound.name} ({bound.side})" for bound in check.active]
    doubtful = [f"{rule.name} ({rule.column})" for rule in check.rules if rule.column != "used"]
    goodness = (
        f"deviance = {check.deviance:.6g}" if check.chi2 is None else f"chi2 = {check.chi2:.6g}"
    )
    return (
        f"Stationarity check ({METHOD_ID}): {verdict}",
        (
            f"  predicted decrease {check.decrease_kind} = {check.predicted_decrease:.3e}"
            f" (tolerance {check.tau:.1e})"
        ),
        f"  realised decrease along the step = {check.realised_decrease:.3e}",
        f"  {goodness}, dof = {check.dof}, gn_rel = {check.gn_rel:.3e} (parity only)",
        f"  active bounds: {_names(active)}",
        f"  held: {_names(check.held)}",
        f"  excluded: {_names(check.excluded)}",
        *((f"  derivative not resolved: {_names(doubtful)}",) if doubtful else ()),
    )
