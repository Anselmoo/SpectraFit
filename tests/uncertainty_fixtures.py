"""Real T0 results for tests that build a `FitResult` without running an engine.

A `FitResult` carries a T0 uncertainty. A test that assembles one by hand takes it from
here: the covariance is computed by `t0_uncertainty` from the model and the data of the request,
never written out, so a hand-built result cannot disagree with the numbers it claims.
"""

import math
from collections.abc import Mapping, Sequence

import numpy as np

from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.linearisation import Linearisation, linearise
from spectrafit.fitting.sigma_policy import parameter_sigmas
from spectrafit.fitting.stationarity import stationarity_from, stationarity_warning
from spectrafit.fitting.t0 import t0_from, t0_uncertainty
from spectrafit.fitting.types import (
    ActiveBound,
    EngineInfo,
    EngineOutcome,
    FitData,
    FitRequest,
    FitResult,
    StationarityCheck,
)
from spectrafit.model.components import FitModel, FittedParameter, ParameterSpec, parameter_specs
from spectrafit.project.uncertainty import CovarianceScaling, UncertaintyResult

_ENGINE = CoreEngine()


def core_evaluate(model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
    """Evaluate a model at the abscissa of the data with spectrafit-core.

    Args:
        model (FitModel): The model.
        data (FitData): The abscissa.
        values (Mapping[str, float]): A value for every qualified parameter name.

    Returns:
        Vector: The model at ``data.x``.
    """
    return _ENGINE.evaluate(model, data, values)


def uncertainty_at(
    model: FitModel,
    data: FitData,
    values: Mapping[str, float],
    *,
    scaling: CovarianceScaling | None = None,
) -> UncertaintyResult:
    """Return the T0 result of a model at an endpoint, evaluated by spectrafit-core.

    Args:
        model (FitModel): The model.
        data (FitData): The data.
        values (Mapping[str, float]): The endpoint, a value for every qualified name.
        scaling (CovarianceScaling | None): An explicit scaling; None for the default rule.

    Returns:
        UncertaintyResult: The T0 result; a typed reason where there is no covariance.
    """
    return t0_uncertainty(
        lambda v: core_evaluate(model, data, v), model, data, values, scaling=scaling
    )


def uncertainty_for(request: FitRequest, outcome: EngineOutcome) -> UncertaintyResult:
    """Return the T0 result at the endpoint of an outcome, as `fit_spectrum` would store it.

    Args:
        request (FitRequest): What was fitted.
        outcome (EngineOutcome): The outcome whose parameters are the endpoint.

    Returns:
        UncertaintyResult: The T0 result.
    """
    values = {p.name: p.value for p in outcome.parameters}
    return uncertainty_at(request.model, request.data, values)


def outcome_at(
    request: FitRequest, values: Mapping[str, float], *, success: bool = True
) -> EngineOutcome:
    """Return a stub engine's outcome that reports the given endpoint, without a covariance.

    Args:
        request (FitRequest): What was fitted.
        values (Mapping[str, float]): The endpoint, a value for every qualified name.
        success (bool): The engine's own verdict.

    Returns:
        EngineOutcome: ``rss`` and ``dof`` from the linearisation where it exists, else 0 and
            the point count minus the free parameters.
    """
    specs = parameter_specs(request.model)
    n_free = sum(spec.vary for _, spec in specs)
    dof = len(request.data.x) - len(request.data.masked) - n_free
    rss = 0.0
    try:
        rss = linearise(
            lambda v: core_evaluate(request.model, request.data, v),
            request.model,
            request.data,
            values,
        ).rss
    except ValueError:
        rss = 0.0
    if not math.isfinite(rss):
        rss = 0.0
    return EngineOutcome(
        engine=EngineInfo(name="stub", version="0"),
        success=success,
        message="stub",
        parameters=tuple(
            FittedParameter(name=name, value=values[name], engine_sigma=None, vary=spec.vary)
            for name, spec in specs
        ),
        rss=rss,
        dof=dof,
        n_iterations=1,
    )


def result_at(
    request: FitRequest,
    values: Mapping[str, float],
    *,
    scaling: CovarianceScaling | None = None,
) -> FitResult:
    """Assemble a `FitResult` at an endpoint the way `fit_spectrum` does, with a stub engine.

    The stationarity check and the T0 result come from one linearisation. Where the model cannot
    be linearised (not finite, or no sigma and no degrees of freedom) the check is a passed
    placeholder and T0 reports its typed reason.

    Args:
        request (FitRequest): What was fitted.
        values (Mapping[str, float]): The endpoint, a value for every qualified name.
        scaling (CovarianceScaling | None): An explicit scaling; None for the default rule.

    Returns:
        FitResult: A result whose uncertainty is a real T0 result.
    """
    outcome = outcome_at(request, values)
    try:
        lin = linearise(
            lambda v: core_evaluate(request.model, request.data, v),
            request.model,
            request.data,
            values,
        )
        check = stationarity_from(lin)
    except ValueError:
        check = StationarityCheck(
            chi2=0.0,
            dof=outcome.dof,
            decrease_kind="delta_chi2" if request.data.sigma is not None else "delta_chi2_scaled",
            predicted_decrease=0.0,
            gn_rel=0.0,
            realised_decrease=0.0,
            tau=1e-3,
            passed=True,
        )
        uncertainty = uncertainty_at(request.model, request.data, values, scaling=scaling)
    else:
        uncertainty = t0_from(lin, scaling=scaling, stationarity=check)
    warning = stationarity_warning(check)
    return FitResult(
        request=request,
        outcome=outcome,
        stationarity=check,
        warnings=() if warning is None else (warning,),
        uncertainty=uncertainty,
        sigmas=parameter_sigmas(outcome, uncertainty),
    )


def uncertainty_for_cells(
    data: FitData,
    cells: Sequence[FittedParameter],
    active: Sequence[ActiveBound] = (),
) -> UncertaintyResult:
    """Return the T0 result of cells whose names belong to no model, on a polynomial of those names.

    A report test names its cells freely (``a.edge``). The model is the polynomial
    ``sum_k value_k * x**k`` over the cells in order, which is linear, so its Jacobian is exact;
    the linearisation is built directly and read by `t0_from`, the T0 code that a real fit runs.

    Args:
        data (FitData): The data; its mask and sigma apply.
        cells (Sequence[FittedParameter]): The cells, in the order of the polynomial's powers.
        active (Sequence[ActiveBound]): Cells to treat as sitting at a bound.

    Returns:
        UncertaintyResult: A T0 result naming the cells, in order.
    """
    x = np.asarray(data.x, dtype=np.float64)
    names = [cell.name for cell in cells]
    basis = {name: x**k for k, name in enumerate(names)}
    values = {cell.name: cell.value for cell in cells}

    def evaluate(v: Mapping[str, float]) -> Vector:
        return sum((v[name] * basis[name] for name in names), np.zeros_like(x))

    sides = {bound.name: bound.side for bound in active}
    specs = tuple(
        (
            cell.name,
            ParameterSpec(
                value=cell.value,
                min=cell.value if sides.get(cell.name) == "lower" else None,
                max=cell.value if sides.get(cell.name) == "upper" else None,
                vary=cell.vary,
            ),
        )
        for cell in cells
    )
    free = tuple(cell.name for cell in cells if cell.vary)
    masked = list(data.masked)
    sigma = (
        np.ones_like(x) if data.sigma is None else np.nan_to_num(np.asarray(data.sigma), nan=1.0)
    )
    f0 = evaluate(values)
    residual = (np.nan_to_num(np.asarray(data.y), nan=0.0) - f0) / sigma
    residual[masked] = 0.0
    jacobian = (
        np.column_stack([basis[name] / sigma for name in free]) if free else np.empty((x.size, 0))
    )
    jacobian[masked] = 0.0
    return t0_from(
        Linearisation(
            evaluate=evaluate,
            data=data,
            endpoint=values,
            specs=specs,
            free=free,
            active=tuple(bound for bound in active if bound.name in free),
            excluded=(),
            absent=(),
            plan=tuple((name, "central", 1e-6) for name in free),
            f0=tuple(f0.tolist()),
            residual=tuple(residual.tolist()),
            jacobian=tuple(tuple(row) for row in jacobian.tolist()),
            rss=float(residual @ residual),
            dof=x.size - len(masked) - len(free),
            weighted=data.sigma is not None,
        )
    )
