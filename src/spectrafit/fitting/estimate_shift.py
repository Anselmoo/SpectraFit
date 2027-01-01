r"""Whether the curvature of the model shifts the estimates of a fit against their error bars.

The error bars of a least-squares fit take the model as a straight line in its parameters. Where it
bends within an error bar, as for a peak with a weak shoulder that can trade area with it, the
estimates are shifted on average and the intervals miss the truth more often on one side.

**The shift.** With white noise of size 1, :math:`J` the Jacobian of the model at the solution
(:math:`n \times p`), :math:`H_i` its second derivatives at point :math:`i` and
:math:`C = (J^T J)^{-1}`, the mean of the estimates differs from the truth, to second order, by

.. math:: b = -\tfrac12\, C J^T m, \qquad m_i = \operatorname{tr}(C H_i)

(Box 1971). It follows from the normal equations: the noise :math:`e` moves the estimates by
:math:`d = C J^T e` to first order. The curve then moves by :math:`J d` and by
:math:`\tfrac12 d^T H_i d`, whose mean is :math:`\tfrac12 m_i`; the fit answers this second part
with a step of the opposite sign. Noise of size :math:`s` makes the shift :math:`s^2 b` and the
error bar :math:`s \sqrt{C_{aa}}`, so the shift in error bars grows as :math:`s`.

**Its cost.** With :math:`J D = U S V^T`, :math:`D` the scales that give the columns unit length,
and :math:`W = D V S^{-1}`, we have :math:`C = W W^T` and :math:`J W = U`. Hence

.. math:: m = \sum_k \frac{\partial^2 f}{\partial w_k^2}, \qquad b = -\tfrac12\, W U^T m

with :math:`w_k` the columns of :math:`W`. Only the second derivative along each of these :math:`p`
directions is needed, two model evaluations each, and not the :math:`p (p + 1) / 2` mixed ones. The
stationarity check has the Jacobian already.

**The rule.** `estimate_shift_warning` warns where the shift of a parameter exceeds `SHIFT_LIMIT` of
its error bar. That is the bias limit of `spectrafit.synthetic.gate`, not a number read off a
fit. The prediction is a flag and no correction: where it is large, the terms left out matter too,
and it can be off by more than a factor of two either way. No value or error bar changes.

The shift belongs to the parameters as the model states them. A peak given by its height has another
one than the same peak given by its area. Heights, areas and widths derived from the parameters are
not judged, and neither is the choice between two solutions.

**Where the rule is silent.** It gives no verdict, raises nothing and says nothing where

- the endpoint failed the stationarity check or was not checked: the formula holds at a minimum
  only, and ``non_stationary_endpoint`` speaks;
- there is no covariance: too few points, a rank-deficient fit, a residual of zero without a sigma,
  a derivative lost to rounding. There is then no error bar to compare with, and the verdict says
  why;
- the parameter has no error bar in the doors: it is fixed, tied to another one, held at a bound,
  excluded or withheld. The others are judged as their error bars are, with the held ones fixed.
  What a tie or a fixed value does to the curve is in the derivatives;
- the model is not finite beside the endpoint;
- the second derivatives would be rounding (`ROUNDING_LIMIT`), as where a parameter stands on a
  bound and leaves no room for a step.

An ill-conditioned fit that still has error bars is judged. A fit with a sigma and no degree of
freedom is judged too: its error bars rest on the sigma.
"""

import math
from collections.abc import Collection, Mapping
from typing import Final

import numpy as np

from spectrafit.fitting.difference_steps import call_model
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.linearisation import Linearisation
from spectrafit.fitting.stable_algebra import gram, norm, thin_svd, times
from spectrafit.fitting.types import EstimateShiftWarning
from spectrafit.project.uncertainty import (
    ESTIMATE_SHIFT_TEXT,
    Covariance,
    T0Diagnostics,
    UncertaintyResult,
    Verdict,
    plain_number,
)

METHOD_ID: Final = "second-order-estimate-shift"
"""Identifier of this method."""

SHIFT_LIMIT: Final = 0.1
"""Largest predicted shift without a warning, in error bars.

It is the bias limit of `spectrafit.synthetic.gate`."""

STEP: Final = 1e-3
r"""Most any parameter moves in a second difference, as a fraction of its feature scale.

The error of the difference is about :math:`h^2 / 12` of the second derivative from the terms left
out and :math:`4 \varepsilon / h^2` of the curve from rounding: 1e-7 and 9e-10 at this step."""

ROUNDING_LIMIT: Final = 0.1 * SHIFT_LIMIT
"""Rounding of a shift above which it is not judged; a tenth of the limit it is compared with."""

_EPS: Final = float(np.finfo(np.float64).eps)

_UNFIT: Final = frozenset({"non_stationary_endpoint", "stationarity_not_checked"})
"""Verdict reasons of an endpoint that is not known to be a minimum."""


def estimate_shifts(lin: Linearisation, uncertainty: UncertaintyResult) -> dict[str, float]:
    r"""Predict how far the curvature of the model shifts each estimate, in its error bars.

    Args:
        lin (Linearisation): The model linearised at the endpoint.
        uncertainty (UncertaintyResult): The T0 result of the same endpoint; its covariance names
            the parameters and its scaling gives the size of the noise.

    Returns:
        dict[str, float]: :math:`s\, b_a / \sqrt{C_{aa}}` by qualified name, positive where the
            estimate is too large on average; empty where the module docstring says that the
            rule is silent.

    Examples:
        >>> from spectrafit.fitting.linearisation import linearise
        >>> from spectrafit.fitting.stationarity import stationarity_from
        >>> from spectrafit.fitting.t0 import t0_from
        >>> from spectrafit.fitting.types import FitData
        >>> from spectrafit.model.components import (
        ...     ConstantBackground,
        ...     FitModel,
        ...     ParameterSpec,
        ...     qualified,
        ... )
        >>> level = ConstantBackground(id="c", c=ParameterSpec(value=1.0))
        >>> x, y, sigma = (0.0, 1.0), (math.e, math.e), (0.5, 0.5)
        >>> data = FitData(x=x, y=y, sigma=sigma, axis_unit="1", value_unit="1")
        >>> curve = lambda v: np.full(2, math.exp(v[name]))
        >>> model, name = FitModel(components=(level,)), qualified(level, "c")
        >>> lin = linearise(curve, model, data, {name: 1.0})
        >>> found = estimate_shifts(lin, t0_from(lin, stationarity=stationarity_from(lin)))
        >>> round(found[name], 6) == round(-0.25 / math.e / math.sqrt(2.0), 6)
        True
    """
    covariance, diagnostics = uncertainty.covariance, uncertainty.diagnostics
    if (
        not isinstance(covariance, Covariance)
        or not isinstance(diagnostics, T0Diagnostics)
        or _UNFIT.intersection(uncertainty.verdict.reasons)
        or len(lin.scales) != len(lin.plan)
    ):
        return {}
    size = 1.0 if diagnostics.scaling == "absolute" else math.sqrt(diagnostics.s2 or 0.0)
    try:
        with np.errstate(all="ignore"):
            shifts = _shifts(lin, covariance.names)
    except ValueError:  # the model is not finite beside the endpoint, or LAPACK gave up
        return {}
    return {name: size * shift for name, shift in shifts.items()} if size > 0.0 else {}


def _shifts(lin: Linearisation, names: tuple[str, ...]) -> dict[str, float]:
    """Return the shifts for noise of size 1, or none where they are not resolved.

    Args:
        lin (Linearisation): The model linearised at the endpoint.
        names (tuple[str, ...]): The parameters of the covariance.

    Returns:
        dict[str, float]: By qualified name.

    Raises:
        ValueError: The model is not finite beside the endpoint, or the decomposition of the
            Jacobian did not converge.
    """  # noqa: DOC502  # raised by the helpers
    at = {name: k for k, (name, _, _) in enumerate(lin.plan)}
    jacobian = lin.jacobian_array()[:, [at[name] for name in names]]
    scale = 1.0 / np.linalg.norm(jacobian, axis=0)
    left, singular, right = thin_svd(jacobian * scale)
    directions = scale[:, None] * right.T / singular
    bend = np.zeros(jacobian.shape[0], dtype=np.float64)
    rounding = 0.0
    lost = _rounding(lin, jacobian, names)
    for direction in directions.T:
        step = _step(lin, dict(zip(names, direction.tolist(), strict=True)))
        if not step > 0.0:
            return {}
        bend += _second_derivative(lin, names, step * direction) / step**2
        rounding += lost / step**2
    if not rounding / 2.0 <= ROUNDING_LIMIT:
        return {}
    shift = -0.5 * times(directions, gram(left, bend))
    ratio = shift / np.sqrt(np.sum(directions * directions, axis=1))
    if not bool(np.all(np.isfinite(ratio))):
        return {}
    return dict(zip(names, ratio.tolist(), strict=True))


def _step(lin: Linearisation, direction: Mapping[str, float]) -> float:
    """Return how far to go along a direction, both ways, for a second difference.

    Args:
        lin (Linearisation): The model linearised at the endpoint.
        direction (Mapping[str, float]): The move of each parameter for a step of 1.

    Returns:
        float: The longest step in which no parameter moves by more than `STEP` of its feature scale
            or leaves its box; 0 where a parameter that moves stands on its bound.
    """
    specs = dict(lin.specs)
    longest = math.inf
    for (name, _, _), scale in zip(lin.plan, lin.scales, strict=True):
        speed = abs(direction.get(name, 0.0))
        if speed == 0.0:
            continue
        value, spec = lin.endpoint[name], specs[name]
        below = math.inf if spec.min is None else value - spec.min
        above = math.inf if spec.max is None else spec.max - value
        longest = min(longest, min(STEP * scale, below, above) / speed)
    return longest if math.isfinite(longest) else 0.0


def _second_derivative(lin: Linearisation, names: tuple[str, ...], move: Vector) -> Vector:
    """Return the second difference of the weighted model over one move, both ways.

    Args:
        lin (Linearisation): The model linearised at the endpoint.
        names (tuple[str, ...]): The parameters that move.
        move (Vector): How far each moves.

    Returns:
        Vector: ``f(+move) - 2 f + f(-move)`` over sigma, 0 at a masked point.
    """
    here = np.array(lin.f0, dtype=np.float64)

    def beside(sign: float) -> Vector:
        moved = {
            name: lin.endpoint[name] + sign * part
            for name, part in zip(names, move.tolist(), strict=True)
        }
        return call_model(lin.evaluate, {**lin.endpoint, **moved}, here.size) - here

    return _weighted(lin, beside(1.0) + beside(-1.0))


def _weighted(lin: Linearisation, values: Vector) -> Vector:
    """Return values per point over sigma, 0 at a masked point.

    Args:
        lin (Linearisation): The linearisation, for the sigma and the mask.
        values (Vector): One value per point.

    Returns:
        Vector: The weighted values.
    """
    sigma = np.ones(values.size) if lin.data.sigma is None else np.array(lin.data.sigma)
    masked = list(lin.data.masked)
    sigma[masked] = 1.0
    weighted: Vector = values / sigma
    weighted[masked] = 0.0
    return weighted


def _rounding(lin: Linearisation, jacobian: Vector, names: tuple[str, ...]) -> float:
    r"""Bound the rounding of one second difference of the weighted model.

    The four curves are each rounded by :math:`\varepsilon |f|`, and the two shifted values of a
    parameter by :math:`\varepsilon |\theta_j|`, which moves the curve by that much of its column.

    Args:
        lin (Linearisation): The model linearised at the endpoint.
        jacobian (Vector): The columns of the parameters.
        names (tuple[str, ...]): The parameters, in the order of the columns.

    Returns:
        float: The Euclidean length over the points.
    """
    curve = norm(_weighted(lin, np.array(lin.f0, dtype=np.float64)))
    values = np.array([abs(lin.endpoint[name]) for name in names])
    moved = float(np.sum(np.linalg.norm(jacobian, axis=0) * values))
    return _EPS * (4.0 * curve + 2.0 * moved)


def estimate_shift_warning(
    lin: Linearisation, uncertainty: UncertaintyResult, judged: Collection[str]
) -> EstimateShiftWarning | None:
    """Warn where the model bends so much that an estimate is shifted by a part of its error bar.

    Args:
        lin (Linearisation): The model linearised at the endpoint.
        uncertainty (UncertaintyResult): The T0 result of the same endpoint.
        judged (Collection[str]): The parameters that are shown with an error bar.

    Returns:
        EstimateShiftWarning | None: One warning that names every judged parameter whose
            predicted shift is above `SHIFT_LIMIT`; None where there is none or the rule is silent.
    """
    shifts = estimate_shifts(lin, uncertainty)
    sizes = {name: abs(b) for name, b in shifts.items() if name in judged}
    over = {name: size for name, size in sizes.items() if size > SHIFT_LIMIT}
    if not over:
        return None
    worst = max(over, key=over.__getitem__)
    size = f"by about {plain_number(over[worst])} error bars"
    message = ESTIMATE_SHIFT_TEXT.format(most=f" (most of all {worst}, {size})")
    return EstimateShiftWarning(
        parameters=tuple(over), shift=over[worst], message=message[0].upper() + message[1:]
    )


def with_estimate_shift(
    uncertainty: UncertaintyResult, warning: EstimateShiftWarning | None
) -> UncertaintyResult:
    """Put the finding into the verdict, where the stored result keeps it.

    Args:
        uncertainty (UncertaintyResult): The T0 result.
        warning (EstimateShiftWarning | None): What `estimate_shift_warning` found.

    Returns:
        UncertaintyResult: The result with the reason ``shifted_estimates``; unchanged for None.
    """
    if warning is None:
        return uncertainty
    verdict = uncertainty.verdict
    return UncertaintyResult(
        method=uncertainty.method,
        parameters=uncertainty.parameters,
        covariance=uncertainty.covariance,
        diagnostics=uncertainty.diagnostics,
        verdict=Verdict.of((*verdict.reasons, warning.kind), verdict.passed),
    )
