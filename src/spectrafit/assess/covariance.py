"""The T0 covariance of a finished fit under a scaling the caller chooses.

`fit_spectrum` stores the T0 result under the default rule: absolute with sigma, scaled without.
`t0_covariance` reads the same endpoint again under the other scaling, from model evaluations
alone, and records the choice as ``explicit``. It adds no model evaluation beyond the one
linearisation the T0 module itself needs: the drop-one rises do not depend on the
scaling (``s^2`` follows whether sigma is given), so the fit's own ``component_not_required``
list is carried over, on the fallback through `t0_uncertainty` too. ``vertex_undefined``
and ``shifted_estimates`` rest on the sigma of the scaling, so they are tested again
instead; the second takes two more model evaluations per free parameter.
"""

from collections.abc import Mapping

from spectrafit.fitting.engine import Engine, Vector, default_engine
from spectrafit.fitting.estimate_shift import estimate_shift_warning, with_estimate_shift
from spectrafit.fitting.linearisation import linearise
from spectrafit.fitting.t0 import (
    component_requirement,
    component_significance,
    t0_from,
    t0_uncertainty,
    vertex_definition,
)
from spectrafit.fitting.types import FitError, FitResult
from spectrafit.project.uncertainty import (
    CovarianceScaling,
    Sigma,
    T0Diagnostics,
    UncertaintyResult,
)


def t0_covariance(
    result: FitResult, *, scaling: CovarianceScaling | None = None, engine: Engine | None = None
) -> UncertaintyResult:
    """Return the T0 covariance of a fit under an explicit scaling.

    With ``scaling=None`` the fit's own T0 result is returned unchanged. Otherwise the model is
    linearised again at the engine's endpoint and read under ``scaling``: ``absolute`` takes the
    given sigma as the truth (no covariance without a sigma), ``scaled`` multiplies by
    ``s^2 = RSS / dof``. The result records ``scaling_rule="explicit"``. Cost: one linearisation,
    and two evaluations per free parameter for the shift of the estimates; no refit.

    Args:
        result (FitResult): The fit.
        scaling (CovarianceScaling | None): The scaling to apply; None keeps the fit's own.
        engine (Engine | None): Evaluates the model; None uses spectrafit-core.

    Returns:
        UncertaintyResult: A ``t0_covariance`` result; never an exception for a degenerate fit,
            which gives a typed reason instead.
    """
    if scaling is None:
        return result.uncertainty
    solver = default_engine() if engine is None else engine
    model, data = result.request.model, result.request.data

    def evaluate(values: Mapping[str, float]) -> Vector:
        return solver.evaluate(model, data, values)

    own = result.uncertainty.diagnostics
    drops = own.not_required if isinstance(own, T0Diagnostics) else ()
    rises = {drop.component: drop.dchi2 for drop in drops}
    endpoint = {p.name: p.value for p in result.outcome.parameters}
    try:
        lin = linearise(evaluate, model, data, endpoint, result.stationarity.tau)
    except FitError:
        fallback = t0_uncertainty(evaluate, model, data, endpoint, scaling=scaling)
        return component_requirement(fallback, rises)
    uncertainty = component_significance(
        t0_from(lin, scaling=scaling, stationarity=result.stationarity), model
    )
    found = component_requirement(vertex_definition(uncertainty, model), rises)
    shown = tuple(p.name for p in found.parameters if isinstance(p.sigma, Sigma))
    return with_estimate_shift(found, estimate_shift_warning(lin, found, shown))
