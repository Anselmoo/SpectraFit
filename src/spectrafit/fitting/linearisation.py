"""The model linearised at a fit endpoint: what the stationarity check and the T0 covariance share.

`linearise` evaluates the model at the endpoint, finds the active bounds and the absent components,
and takes one difference column per remaining free parameter
(`spectrafit.fitting.difference_steps`). The result, `Linearisation`, holds the residual and the
Jacobian, both divided by sigma where one is given and 0 at masked points.

The rules of the differences, the active bounds and the exclusion are stated in full in the
docstring of `spectrafit.fitting.stationarity`.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Final

import numpy as np
from pydantic import BaseModel, ConfigDict

from spectrafit.fitting.difference_steps import (
    Evaluate,
    _active_side,
    _difference,
    _Differencer,
    _step_scales,
    call_model,
)
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.stable_algebra import dot
from spectrafit.fitting.types import (
    ActiveBound,
    BoundSide,
    ColumnStatus,
    DifferenceKind,
    FitData,
)
from spectrafit.model.components import (
    FitModel,
    ParameterSpec,
    component_parameters,
    parameter_specs,
    qualified,
    tied_names,
)
from spectrafit.model.feature_scale import Extent

TAU_DEFAULT: Final = 1e-3
"""Default tolerance on the predicted decrease of chi-squared."""


type _Free = Sequence[tuple[str, ParameterSpec]]
"""Free parameters with their specs, model order."""


def _contribution(
    evaluate: Evaluate, data: FitData, f0: Vector, values: Mapping[str, float], amplitude: str
) -> float:
    """Return the chi-squared contribution of one component at the endpoint.

    ``‖(f(θ) - f(θ with the amplitude 0)) / sigma‖²``, the raw squares without sigma, masked
    points left out. It does not depend on the start values; with sigma, not on the units.

    Args:
        evaluate (Evaluate): The model.
        data (FitData): The data.
        f0 (Vector): The model at the endpoint.
        values (Mapping[str, float]): The endpoint by qualified name.
        amplitude (str): The qualified amplitude of the component.

    Returns:
        float: The contribution.
    """
    removed = f0 - call_model(evaluate, {**values, amplitude: 0.0}, f0.size)
    sigma = _sigma(data)
    if sigma is not None:
        removed = removed / sigma
    removed[list(data.masked)] = 0.0
    return dot(removed, removed)


def _absent_components(
    model: FitModel, active: Mapping[str, BoundSide], invisible: Callable[[str], bool]
) -> tuple[frozenset[str], frozenset[str]]:
    """Return the excluded shape parameters and the amplitudes of absent components.

    A component is absent when its amplitude is at an active bound and the data cannot see it;
    a peak capped where the data see it still constrains its shape.

    Args:
        model (FitModel): The model.
        active (Mapping[str, BoundSide]): Free parameters at an active bound.
        invisible (Callable[[str], bool]): Whether the data cannot see the component of a
            qualified amplitude.

    Returns:
        tuple[frozenset[str], frozenset[str]]: The free shape parameters of absent components
        and their amplitudes, qualified names.
    """
    excluded: set[str] = set()
    absent: set[str] = set()
    for component in model.components:
        amplitude = type(component).AMPLITUDE
        if amplitude is None:
            continue
        amplitude_name = qualified(component, amplitude)
        if amplitude_name not in active or not invisible(amplitude_name):
            continue
        absent.add(amplitude_name)
        shape = set(type(component).SHAPE)
        excluded.update(
            qualified(component, name)
            for name, spec in component_parameters(component)
            if name in shape and spec.vary
        )
    return frozenset(excluded), frozenset(absent)


def _endpoint(model: FitModel, values: Mapping[str, float]) -> dict[str, float]:
    """Return the endpoint as floats in model order, requiring exactly the model's names.

    Args:
        model (FitModel): The model.
        values (Mapping[str, float]): The endpoint.

    Returns:
        dict[str, float]: Every qualified name with its value.

    Raises:
        ValueError: On a missing or unknown name.
    """
    specs = parameter_specs(model)
    names = {name for name, _ in specs}
    missing = sorted(names - set(values))
    unknown = sorted(set(values) - names)
    if missing or unknown:
        message = f"values must name every model parameter; missing {missing}, unknown {unknown}"
        raise ValueError(message)
    return {name: float(values[name]) for name, _ in specs}


def _sigma(data: FitData) -> Vector | None:
    # sigma with 1 at the masked points: their rows are zeroed, so a tiny sigma must not overflow
    if data.sigma is None:
        return None
    sigma = np.array(data.sigma, dtype=np.float64)
    sigma[list(data.masked)] = 1.0
    return sigma


def _residual(data: FitData, model_values: Vector) -> Vector:
    """Return ``(y - f) / sigma`` with sigma, ``y - f`` without; 0 at masked points.

    Args:
        data (FitData): The data.
        model_values (Vector): The model.

    Returns:
        Vector: The residual.
    """
    residual = np.asarray(data.y, dtype=np.float64) - model_values
    sigma = _sigma(data)
    if sigma is not None:
        residual = residual / sigma
    residual[list(data.masked)] = 0.0  # a masked point leaves the residual, whatever its y
    return residual


def _free_shapes(model: FitModel) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return the free shape parameters of every component.

    Args:
        model (FitModel): The model.

    Returns:
        tuple[tuple[str, tuple[str, ...]], ...]: The qualified height, free or not, and the
            qualified free shape parameters of each component that has both, model order.
    """
    found: list[tuple[str, tuple[str, ...]]] = []
    for component in model.components:
        height, shape = type(component).AMPLITUDE, type(component).SHAPE
        free = {name for name, spec in component_parameters(component) if spec.vary}
        names = tuple(qualified(component, name) for name in shape if name in free)
        if height is not None and names:
            found.append((qualified(component, height), names))
    return tuple(found)


class Linearisation(BaseModel):
    """The model linearised at a fit endpoint, shared by the check and T0.

    Everything is computed once from model evaluations alone: the endpoint, the
    parameters and their active bounds, which columns were differenced and how, the model at
    the endpoint, the sigma-weighted residual and the sigma-weighted model Jacobian. The
    stationarity check (`stationarity_from`) and the T0 covariance (`spectrafit.fitting.t0`) read it
    and never evaluate the model for the Jacobian again.

    Attributes:
        evaluate (Callable[[Mapping[str, float]], Vector]): The model, kept for the realised
            decrease of the check.
        data (FitData): The data the residual is taken against.
        endpoint (dict[str, float]): Every qualified parameter name with its value, model order.
        specs (tuple[tuple[str, ParameterSpec], ...]): Every parameter with its spec, model
            order.
        free (tuple[str, ...]): The names with ``vary=True``, model order.
        active (tuple[ActiveBound, ...]): Free parameters at an active bound, free order.
        excluded (tuple[str, ...]): Free shape parameters of an absent component, free
            order.
        absent (tuple[str, ...]): Amplitudes of absent components, free
            order; empty with the exclusion off.
        plan (tuple[tuple[str, DifferenceKind, float], ...]): Name, difference kind and signed
            step of every differenced column, free order, excluded ones left out; step 0 for a
            refused one.
        scales (tuple[float, ...]): The feature scale of each parameter of ``plan``, in its order:
            the length over which the curve changes with it.
        unresolved (tuple[str, ...]): Parameters without a stated feature scale whose column
            depends on the step, free order.
        refused (tuple[str, ...]): Parameters whose shift is lost to rounding, free
            order; their column is 0.
        f0 (tuple[float, ...]): The model at the endpoint.
        residual (tuple[float, ...]): ``(y - f0) / sigma`` with sigma, ``y - f0`` without; 0 at
            masked points.
        jacobian (tuple[tuple[float, ...], ...]): One row per point, ``len(plan)`` columns; the
            model Jacobian divided by sigma where given, rows of masked points 0.
        rss (float): ``residual @ residual``.
        dof (int): Unmasked points minus free parameters; may be zero or negative.
        weighted (bool): Whether sigma was given.
        shapes (tuple[tuple[str, tuple[str, ...]], ...]): The height of each component with its
            free shape parameters, for the label only.
        tied (frozenset[str]): The parameters that follow others by a tie of the model.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    evaluate: Callable[[Mapping[str, float]], Vector]
    data: FitData
    endpoint: dict[str, float]
    specs: tuple[tuple[str, ParameterSpec], ...]
    free: tuple[str, ...]
    active: tuple[ActiveBound, ...]
    excluded: tuple[str, ...]
    absent: tuple[str, ...]
    plan: tuple[tuple[str, DifferenceKind, float], ...]
    scales: tuple[float, ...] = ()
    unresolved: tuple[str, ...] = ()
    refused: tuple[str, ...] = ()
    f0: tuple[float, ...]
    residual: tuple[float, ...]
    jacobian: tuple[tuple[float, ...], ...]
    rss: float
    dof: int
    weighted: bool
    shapes: tuple[tuple[str, tuple[str, ...]], ...] = ()
    tied: frozenset[str] = frozenset()

    def residual_array(self) -> Vector:
        """Return the residual as a new array.

        Returns:
            Vector: ``(n,)`` float64.
        """
        return np.array(self.residual, dtype=np.float64)

    def jacobian_array(self) -> Vector:
        """Return the weighted model Jacobian as a new array.

        Returns:
            Vector: ``(n, len(plan))`` float64; ``(n, 0)`` without a differenced column.
        """
        return np.array(self.jacobian, dtype=np.float64).reshape(len(self.residual), len(self.plan))


def _linearise(
    evaluate: Evaluate,
    model: FitModel,
    data: FitData,
    values: Mapping[str, float],
    *,
    absence: float | None,
) -> Linearisation:
    """Build the linearisation; ``absence=None`` keeps absent components in (tests only).

    Args:
        evaluate (Evaluate): The model.
        model (FitModel): Model with bounds, start values and vary flags.
        data (FitData): y and optional sigma at the abscissa ``evaluate`` uses.
        values (Mapping[str, float]): The endpoint, every qualified parameter name.
        absence (float | None): Tolerance on the contribution of an absent component, the
            check's tau; None applies no amplitude-bound exclusion.

    Returns:
        Linearisation: The shared linearisation.
    """
    base = _endpoint(model, values)
    specs = parameter_specs(model)
    free: _Free = [(name, spec) for name, spec in specs if spec.vary]
    n = len(data.y)
    dof = n - len(data.masked) - len(free)
    f0 = call_model(evaluate, base, n)
    residual = _residual(data, f0)
    rss = dot(residual, residual)

    active: dict[str, BoundSide] = {}
    for name, spec in free:
        side = _active_side(base[name], spec)
        if side is not None:
            active[name] = side
    weighted = data.sigma is not None
    tau = 0.0 if absence is None else absence
    limit = tau if weighted else (tau * rss / dof if dof > 0 else 0.0)

    def invisible(amplitude: str) -> bool:
        return _contribution(evaluate, data, f0, base, amplitude) <= limit

    excluded, absent = (
        _absent_components(model, active, invisible)
        if absence is not None
        else (frozenset[str](), frozenset[str]())
    )
    sigma = _sigma(data)
    differencer = _Differencer(
        evaluate=evaluate,
        model=model,
        base=base,
        f0=tuple(f0.tolist()),
        sigma=(1.0,) * n if sigma is None else tuple(sigma.tolist()),
        masked=data.masked,
    )
    masked = frozenset(data.masked)
    used_points = [i for i in range(n) if i not in masked] or list(range(n))
    extent = Extent.of([data.x[i] for i in used_points], [float(f0[i]) for i in used_points])
    differenced = [(name, spec) for name, spec in free if name not in excluded]
    scales = _step_scales(model, base, [name for name, _ in differenced], extent)
    plan: list[tuple[str, DifferenceKind, float]] = []
    columns: list[Vector] = []
    status: dict[str, ColumnStatus] = {}
    for name, spec in differenced:
        kind, step = _difference(base[name], spec, active.get(name), scales[name].length)
        column, used, status[name] = differencer.resolve(name, kind, step, scales[name])
        plan.append((name, kind, used))
        columns.append(column)
    jac = np.column_stack(columns) if columns else np.empty((n, 0), dtype=np.float64)
    return Linearisation(
        evaluate=evaluate,
        data=data,
        endpoint=base,
        specs=specs,
        free=tuple(name for name, _ in free),
        active=tuple(ActiveBound(name=name, side=side) for name, side in active.items()),
        excluded=tuple(name for name, _ in free if name in excluded),
        absent=tuple(name for name, _ in free if name in absent),
        plan=tuple(plan),
        scales=tuple(scales[name].length for name, _, _ in plan),
        unresolved=tuple(name for name, state in status.items() if state == "unresolved"),
        refused=tuple(name for name, state in status.items() if state == "refused"),
        f0=tuple(f0.tolist()),
        residual=tuple(residual.tolist()),
        jacobian=tuple(tuple(row) for row in jac.tolist()),
        rss=rss,
        dof=dof,
        weighted=weighted,
        shapes=_free_shapes(model),
        tied=tied_names(model),
    )


def linearise(
    evaluate: Evaluate,
    model: FitModel,
    data: FitData,
    values: Mapping[str, float],
    tau: float = TAU_DEFAULT,
) -> Linearisation:
    """Linearise the model at a fit endpoint from model evaluations alone.

    One evaluation at the endpoint and one or two per differenced parameter (twice as many
    without a stated feature scale), each on a fresh mapping. The rules of the differences, the
    active bounds and the exclusion are in the module docstring.

    Args:
        evaluate (Evaluate): The model at the data abscissa for a full parameter mapping.
        model (FitModel): Model with bounds, start values and vary flags.
        data (FitData): y and optional sigma at the abscissa ``evaluate`` uses.
        values (Mapping[str, float]): The endpoint, a value for every qualified name.
        tau (float): Tolerance on the contribution of an absent component, the same as the
            check's.

    Returns:
        Linearisation: What the stationarity check and the T0 covariance both read.

    Raises:
        ValueError: On a missing or unknown name or a model of the wrong length.
        FitError: If the model is not finite at the endpoint or at a difference step.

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
        >>> data = FitData(x=tuple(x), y=(1.0, 3.0, 5.0, 7.0), axis_unit="1", value_unit="1")
        >>> slope, intercept = parameter_names(model)
        >>> def line(v):
        ...     return v[slope] * x + v[intercept]
        >>> lin = linearise(line, model, data, {slope: 2.0, intercept: 0.0})
        >>> lin.jacobian_array().shape, lin.dof
        ((4, 2), 2)
    """  # noqa: DOC502  # raised by the helpers
    return _linearise(evaluate, model, data, values, absence=tau)
