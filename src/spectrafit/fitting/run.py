"""The library entry point of the fit unit: `fit_spectrum`.

One call fits a spectrum with an engine (spectrafit-core by default) and returns a frozen
`FitResult` that carries the engine's verdict unchanged, the SpectraFit 2 stationarity check
of the endpoint beside it, and the warning when the check fails. Nothing is printed;
diagnostics go to the ``spectrafit.fitting.run`` logger, which is silent by default.

Two inputs make the check impossible, and `fit_spectrum` raises `FitError` for them
rather than returning a result without its evidence:

- no sigma and no degrees of freedom (``n <= free parameters``): the noise scale
  ``s^2 = RSS / dof`` is undefined; refused before the engine runs;
- a model that is not finite at the engine's endpoint or at a difference step of the check
  (for example a width at 0): the endpoint cannot be judged.
"""

import logging
import math
from collections.abc import Mapping
from typing import Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from spectrafit.errors import describe
from spectrafit.fitting.autocorrelation import VariedParameters, residual_correlation
from spectrafit.fitting.counting import low_counts_warning
from spectrafit.fitting.derived import (
    DERIVED_QUANTITIES,
    derived_quantities,
    noise_factor,
    quantity_dependencies,
)
from spectrafit.fitting.engine import Engine, Vector, default_engine
from spectrafit.fitting.engine_words import engine_text
from spectrafit.fitting.estimate_shift import estimate_shift_warning, with_estimate_shift
from spectrafit.fitting.identifiability import lint_model
from spectrafit.fitting.linearisation import TAU_DEFAULT, Linearisation, linearise
from spectrafit.fitting.plateau import plateau_warning
from spectrafit.fitting.sigma_policy import parameter_sigmas, stored_parameter
from spectrafit.fitting.stable_algebra import dot
from spectrafit.fitting.stationarity import stationarity_from, stationarity_warning
from spectrafit.fitting.stationarity_text import still_falls
from spectrafit.fitting.t0 import (
    component_requirement,
    component_significance,
    t0_from,
    vertex_definition,
)
from spectrafit.fitting.types import (
    ConfirmingSolve,
    EngineDerived,
    EngineOutcome,
    FitData,
    FitError,
    FitRequest,
    FitResult,
    FitSettings,
    OutcomeT0,
    TrfSettings,
)
from spectrafit.model.background import (
    BackgroundVariants,
    DeclaredSubtraction,
    ExcludedVariant,
    QuantitySpread,
    variant_models,
    variant_spread,
)
from spectrafit.model.components import (
    ComponentModel,
    FitModel,
    FittedParameter,
    ParameterSpec,
    component_parameters,
    free_parameter_names,
    qualified,
    tie_terms,
)
from spectrafit.project.conditions import Condition
from spectrafit.project.tiers import (
    FitSettingsRecord,
    ModelledResult,
    OperationRef,
    Signal,
    SubtractionRecord,
    declared_subtraction_of,
    masked_of,
    sigma_correlated_of,
)
from spectrafit.project.uncertainty import Sigma, T0Diagnostics, UncertaintyResult

_LOG = logging.getLogger(__name__)

#: Reads the stored record of a solver's settings.
_SETTINGS_RECORD: Final[TypeAdapter[FitSettingsRecord]] = TypeAdapter(FitSettingsRecord)

#: Most parameter names an error message lists before it counts the rest.
_SHOWN_NAMES = 3


def fit_spectrum(
    request: FitRequest, *, engine: Engine | None = None, tau: float = TAU_DEFAULT
) -> FitResult:
    """Fit a spectrum and check the endpoint the engine returns.

    Before the solver runs, the identifiability lint reads the model, its bounds and the axis
    (`spectrafit.fitting.identifiability.lint_model`); its findings but the strong
    correlations are the last warnings of the result and never stop the fit.

    An outcome that breaks the contract of `FitResult` raises its pydantic
    ``ValidationError``; one whose parameters the T0 result does not name in order is refused
    by `OutcomeT0` before the sigma policy is decided from it.

    Args:
        request (FitRequest): Model, data and solver settings.
        engine (Engine | None): The solver; None uses spectrafit-core.
        tau (float): Stationarity tolerance.

    Returns:
        FitResult: The request, the engine's outcome unchanged, the stationarity check and
            the warnings: the engine's, then, when the check fails, exactly one stationarity
            warning, then one `PlateauWarning` where the fit stopped with a parameter that no
            longer changes the curve, then the one for correlated residuals, then one
            `LowCountsWarning` where raw counts are too low for their weighting, then one
            `EstimateShiftWarning` where the bend of the model shifts an estimate, then the
            findings of the identifiability lint but the strong correlations.

    Raises:
        FitError: Every point is masked, there is no sigma and no degree of freedom, or the
            model is not finite where the check evaluates it.

    Examples:
        >>> import numpy as np
        >>> from spectrafit.fitting import FitData, FitRequest, fit_spectrum, values_of
        >>> from spectrafit.model.components import (
        ...     FitModel,
        ...     GaussianPeak,
        ...     LinearBackground,
        ...     ParameterSpec,
        ... )
        >>> x = np.linspace(-5.0, 5.0, 101)
        >>> y = 2.0 * np.exp(-0.5 * (x / 0.7) ** 2) + 0.5
        >>> model = FitModel(
        ...     components=(
        ...         GaussianPeak(
        ...             id="g",
        ...             amplitude=ParameterSpec(value=1.0, min=0.0),
        ...             center=ParameterSpec(value=0.2),
        ...             sigma=ParameterSpec(value=1.0, min=0.05),
        ...         ),
        ...         LinearBackground(
        ...             id="bg",
        ...             slope=ParameterSpec(value=0.0, vary=False),
        ...             intercept=ParameterSpec(value=0.0),
        ...         ),
        ...     )
        ... )
        >>> sigma = tuple(np.full_like(x, 0.01))
        >>> data = FitData(x=tuple(x), y=tuple(y), sigma=sigma, axis_unit="1", value_unit="1")
        >>> result = fit_spectrum(FitRequest(model=model, data=data))
        >>> result.outcome.engine.name
        'spectrafit-core'
        >>> result.outcome.success, result.stationarity.passed, result.warnings
        (True, True, ())
        >>> round(values_of(result, model.components[0]).sigma.value, 6)
        0.7
    """
    solver = default_engine() if engine is None else engine
    model, data = request.model, request.data
    n_free = len(free_parameter_names(model))
    n_used = len(data.x) - len(data.masked)
    if n_used == 0:
        problem = "the spectrum has no unmasked points, so nothing can be fitted"
        raise FitError(problem, "check the range of the mask")
    if data.sigma is None and n_used <= n_free:
        problem = (
            f"{n_used} points for {n_free} free parameters without sigma: the noise "
            "scale RSS / dof is undefined, so the endpoint cannot be checked"
        )
        raise FitError(problem, "give sigma, add points or fix parameters")
    masked = set(data.masked)
    lint = lint_model(model, [value for i, value in enumerate(data.x) if i not in masked])
    for finding in lint.warnings:
        _LOG.info("identifiability lint of %s: %s", lint.model_hash, finding.message)
    outcome = solver.solve(request)
    _LOG.debug(
        "engine %s %s: success=%s, %d iterations",
        outcome.engine.name,
        outcome.engine.version,
        outcome.success,
        outcome.n_iterations,
    )

    def evaluate(values: Mapping[str, float]) -> Vector:
        return solver.evaluate(model, data, values)

    endpoint = {p.name: p.value for p in outcome.parameters}
    try:
        lin = linearise(evaluate, model, data, endpoint, tau)
        check = stationarity_from(lin, tau)
    except ValueError as error:
        problem = f"the stationarity check cannot run at the engine's endpoint: {describe(error)}"
        raise FitError(
            problem, "bound the parameters away from where the model is undefined"
        ) from error
    warning = stationarity_warning(check)
    if warning is not None:
        _LOG.info("non-stationary endpoint: %s", warning.message)
    plateau = plateau_warning(lin, tau)
    if plateau is not None:
        _LOG.info("stopped on a plateau: %s", plateau.message)
    low_counts = low_counts_warning(solver, lin, model)
    if low_counts is not None:
        _LOG.info("low counts: %s", low_counts.message)
    uncertainty = vertex_definition(
        component_significance(t0_from(lin, stationarity=check), model), model
    )
    source = _confirmed(solver, request, outcome, uncertainty) if check.passed else outcome
    uncertainty = component_requirement(
        uncertainty, drop_one_dchi2(solver, request, outcome, uncertainty)
    )
    OutcomeT0(outcome=outcome, uncertainty=uncertainty)
    sigmas = parameter_sigmas(outcome, uncertainty)
    shifted = estimate_shift_warning(lin, uncertainty, sigmas.with_sigma)
    if shifted is not None:
        _LOG.info("shifted estimates: %s", shifted.message)
    uncertainty = with_estimate_shift(uncertainty, shifted)
    correlation, correlated = residual_correlation(
        data,
        np.asarray(lin.f0, dtype=np.float64),
        parameters=_varied(lin),
    )
    return FitResult(
        request=request,
        outcome=outcome,
        stationarity=check,
        warnings=(
            *outcome.warnings,
            *(w for w in (warning, plateau, correlated, low_counts, shifted) if w is not None),
            *lint.warnings,
        ),
        residual_correlation=correlation,
        uncertainty=uncertainty,
        sigmas=sigmas,
        derived=derived_quantities(
            model,
            source,
            uncertainty,
            sigmas=sigmas,
            axis_unit=data.axis_unit,
            value_unit=data.value_unit,
            stationary=check.passed,
        ),
    )


def _varied(lin: Linearisation) -> VariedParameters:
    """Give the correlation test the varied parameters of a fit and the curve they give.

    Args:
        lin (Linearisation): The model linearised at the endpoint.

    Returns:
        VariedParameters: Every free parameter, also one the stationarity check leaves out; ties
            are applied by the engine's own evaluation.
    """
    specs = dict(lin.specs)
    boxes = [(specs[name].min, specs[name].max) for name in lin.free]

    def curve(values: Vector) -> Vector:
        return lin.evaluate({**lin.endpoint, **dict(zip(lin.free, values.tolist(), strict=True))})

    return VariedParameters(
        curve=curve,
        values=tuple(lin.endpoint[name] for name in lin.free),
        lower=tuple(-math.inf if lower is None else lower for lower, _ in boxes),
        upper=tuple(math.inf if upper is None else upper for _, upper in boxes),
    )


CONFIRM_SHIFT: Final = 0.1
"""Most a varied parameter may move in a confirming solve, in its own standard errors.

An endpoint that passes the stationarity check lies within about :math:`\\sqrt{2\tau}` (0.045
at :math:`\tau = 10^{-3}`) standard errors of the minimum along each direction; the standard errors
there can still differ by about 1 %, so `CONFIRM_RTOL` decides.
"""

CONFIRM_RTOL: Final = 1e-3
"""Most a confirming solve's parameter standard error may differ from T0's at the endpoint.

Relative, after `noise_factor`; a confirming solve whose standard errors do not reproduce the
endpoint's T0 sigma to this level would give derived sigmas that disagree with the parameters'
in the same result, so ``fit_failed`` stands then.
"""


def _at_endpoint(model: FitModel, values: Mapping[str, float]) -> FitModel:
    """Return the model with every parameter's start value set to the endpoint.

    Args:
        model (FitModel): The fitted model.
        values (Mapping[str, float]): The endpoint by qualified name.

    Returns:
        FitModel: The same components, bounds, vary flags and ties, started at ``values``.
    """
    components = tuple(
        component.model_copy(
            update={
                name: spec.model_copy(update={"value": values[qualified(component, name)]})
                for name, spec in component_parameters(component)
            }
        )
        for component in model.components
    )
    return model.model_copy(update={"components": components})


def _value(outcome: EngineOutcome, name: str) -> float:
    """Return the fitted value of one parameter of an outcome.

    Args:
        outcome (EngineOutcome): The outcome.
        name (str): The qualified name.

    Returns:
        float: The value.
    """
    return next(p.value for p in outcome.parameters if p.name == name)


def _same_solve(outcome: EngineOutcome, refit: EngineOutcome, errors: Mapping[str, float]) -> bool:
    """Tell whether a confirming solve can stand in for the fit's own solve.

    Args:
        outcome (EngineOutcome): The fit's own outcome.
        refit (EngineOutcome): The confirming solve's outcome.
        errors (Mapping[str, float]): The confirming solve's standard error of each varied
            parameter that has one.

    Returns:
        bool: True when it succeeded, holds the same parameters on a bound by name, states
            the same covariance degrees of freedom and gives only positive finite standard
            errors.
    """
    return (
        refit.success
        and refit.covariance_dof == outcome.covariance_dof
        and {b.name for b in refit.at_bound} == {b.name for b in outcome.at_bound}
        and all(math.isfinite(se) and se > 0.0 for se in errors.values())
    )


def _confirmed(
    solver: Engine, request: FitRequest, outcome: EngineOutcome, uncertainty: UncertaintyResult
) -> EngineOutcome:
    """Give the derived standard errors that only the engine's own success flag stands against.

    The SpectraFit 2 stationarity check decides whether an endpoint is defended, not the
    engine's flag. At an endpoint of a solve without success, for instance a stationary
    one reached on the last allowed iteration, every derived standard error is ``fit_failed``,
    whether the engine withheld it or gave it (`spectrafit.fitting._core.derived_entries`). This
    solves once more from that endpoint with the same
    settings. Its standard errors replace the ``fit_failed`` ones, the values stay those of
    the endpoint, when the confirming solve succeeds, holds the same parameters on a bound (by
    name, so the conditional mark stays true) with the same covariance degrees of freedom,
    gives every varied parameter with a standard error a positive finite one (a zero one
    cannot measure a shift and rejects the solve),
    moves no varied parameter by more than `CONFIRM_SHIFT` of its standard error, and
    reproduces the T0 sigma of every varied parameter the quantity depends on to
    `CONFIRM_RTOL`; any other ``fit_failed`` entry stands. Each replaced entry carries a
    `ConfirmingSolve` with the largest shift and the largest sigma deviation.

    Args:
        solver (Engine): The engine of the fit.
        request (FitRequest): The fit request.
        outcome (EngineOutcome): The engine's outcome at a stationary endpoint.
        uncertainty (UncertaintyResult): The T0 uncertainty at that endpoint.

    Returns:
        EngineOutcome: The outcome, its ``fit_failed`` derived entries confirmed where possible.
    """
    if not any(entry.reason == "fit_failed" for entry in outcome.derived):
        return outcome
    endpoint = {p.name: p.value for p in outcome.parameters}
    again = FitRequest(
        model=_at_endpoint(request.model, endpoint), data=request.data, settings=request.settings
    )
    try:
        refit = solver.solve(again)
    except FitError:
        return outcome
    factor = noise_factor(refit, uncertainty)
    errors = {
        p.name: p.engine_sigma for p in refit.parameters if p.vary and p.engine_sigma is not None
    }
    if factor is None or not _same_solve(outcome, refit, errors):
        return outcome
    shift = max(
        (abs(endpoint[name] - _value(refit, name)) / se for name, se in errors.items()),
        default=0.0,
    )
    if shift > CONFIRM_SHIFT:
        return outcome
    t0 = {p.name: p.sigma for p in uncertainty.parameters}

    def deviation(name: str) -> float:
        sigma, se = t0.get(name), errors.get(name)
        if not isinstance(sigma, Sigma) or se is None:
            return math.inf
        return abs(se * factor / sigma.value - 1.0)

    components = {component.id: component for component in request.model.components}
    confirmed = {(entry.component, entry.quantity): entry for entry in refit.derived}
    derived: list[EngineDerived] = []
    for entry in outcome.derived:
        again_entry = confirmed.get((entry.component, entry.quantity))
        component = components.get(entry.component)
        if entry.reason != "fit_failed" or again_entry is None or component is None:
            derived.append(entry)
            continue
        names = quantity_dependencies(component, entry.quantity)
        worst = max((deviation(name) for name in names), default=0.0)
        if worst > CONFIRM_RTOL or again_entry.engine_sigma is None:
            derived.append(entry)
            continue
        marker = ConfirmingSolve(max_shift=shift, max_sigma_deviation=worst)
        derived.append(
            again_entry.model_copy(update={"value": entry.value, "confirmed_by": marker})
        )
    return outcome.model_copy(update={"derived": tuple(derived)})


def _tested_components(model: FitModel) -> tuple[ComponentModel, ...]:
    """Return the components the drop-one test measures, in model order.

    A component is tested when it declares an amplitude and its ``center`` varies;
    a fixed centre keeps the Wald test only. A component that a tie sets or reads
    is not tested either: removing it would change what the tie means, so its rise is not
    that of leaving out one component.

    Args:
        model (FitModel): The fitted model.

    Returns:
        tuple[ComponentModel, ...]: The tested components.
    """
    tied = {
        component_id
        for tie in model.ties
        for terms in (tie_terms(model, tie),)
        for component_id in (terms.target_component, *terms.source_components)
    }
    return tuple(
        component
        for component in model.components
        if type(component).AMPLITUDE is not None
        and component.id not in tied
        and isinstance(centre := getattr(component, "center", None), ParameterSpec)
        and centre.vary
    )


def _without(model: FitModel, dropped: ComponentModel) -> FitModel:
    """Return the model with one component switched off and held, the rest as given.

    The component stays in the model, so its id remains valid, with its amplitude at 0 and
    every parameter fixed: it contributes nothing, and its centre and width, which no data
    determine at zero amplitude, are not varied. The amplitude's bounds are dropped, since 0
    may lie outside them.

    Args:
        model (FitModel): The model started at the endpoint.
        dropped (ComponentModel): The component to switch off.

    Returns:
        FitModel: The model of the refit without the component.
    """
    amplitude = type(dropped).AMPLITUDE
    held: dict[str, ParameterSpec] = {
        name: spec.model_copy(update={"vary": False})
        for name, spec in component_parameters(dropped)
    }
    if amplitude is not None:
        held[amplitude] = ParameterSpec(value=0.0, vary=False)
    switched_off = type(dropped).model_validate({**dict(dropped), **held})
    components = tuple(
        switched_off if component.id == dropped.id else component for component in model.components
    )
    return model.model_copy(update={"components": components})


def _held_rss(solver: Engine, model: FitModel, data: FitData) -> float:
    """Return the residual sum of squares of a model without a free parameter, as the engine's.

    Weighted by sigma when the data carry one, masked points left out.

    Args:
        solver (Engine): The engine that evaluates the model.
        model (FitModel): A model whose every parameter is fixed.
        data (FitData): The data.

    Returns:
        float: The residual sum of squares; NaN or infinite where the model is not finite.
    """
    values = {
        qualified(c, name): spec.value
        for c in model.components
        for name, spec in component_parameters(c)
    }
    residual = np.asarray(data.y, dtype=np.float64) - np.asarray(
        solver.evaluate(model, data, values), dtype=np.float64
    )
    if data.sigma is not None:
        residual = residual / np.asarray(data.sigma, dtype=np.float64)
    residual[list(data.masked)] = 0.0
    return dot(residual, residual)


def drop_one_dchi2(
    solver: Engine, request: FitRequest, outcome: EngineOutcome, uncertainty: UncertaintyResult
) -> dict[str, float]:
    """Measure the drop-one chi-squared rise of every tested component.

    For each component of `_tested_components`, its amplitude is set to 0 and the other
    parameters are refitted from the endpoint with the fit's engine and settings (a true refit,
    not a linear re-adjustment); the rise is ``(rss of the refit - rss at the
    endpoint) / s^2``, both from the engine, with ``s^2 = 1`` when the data carry sigma and the
    T0 ``s2 = RSS / dof`` of the full fit when they do not. A refit that left no free parameter
    is evaluated instead of solved. A refit's own success flag is not read: an unconverged
    refit's rss bounds the refitted minimum from above, so it can only hide the reason, never
    raise it. A component whose refit fails with a `FitError` or gives a non-finite rise is
    left unmeasured, as are all components when the result is not T0's or, without sigma,
    ``s2`` is not positive and finite. One refit per tested component; measured on the
    four-peak G8 gate case at a few milliseconds each.

    Args:
        solver (Engine): The engine of the fit.
        request (FitRequest): The fit request.
        outcome (EngineOutcome): The engine's outcome of the full fit.
        uncertainty (UncertaintyResult): The T0 uncertainty of the full fit.

    Returns:
        dict[str, float]: The rise by component id, model order; may be negative where a refit
            finds a lower minimum than the fit's endpoint.
    """
    diagnostics = uncertainty.diagnostics
    if not isinstance(diagnostics, T0Diagnostics):
        return {}
    s2 = 1.0 if request.data.sigma is not None else diagnostics.s2
    if s2 is None or not (math.isfinite(s2) and s2 > 0.0):
        return {}
    start = _at_endpoint(request.model, {p.name: p.value for p in outcome.parameters})
    rises: dict[str, float] = {}
    for component in _tested_components(start):
        model = _without(start, component)
        try:
            if free_parameter_names(model):
                again = FitRequest(model=model, data=request.data, settings=request.settings)
                rss = solver.solve(again).rss
            else:
                rss = _held_rss(solver, model, request.data)
        except FitError:
            _LOG.debug("drop-one refit without %s failed; not tested", component.id)
            continue
        rise = (rss - outcome.rss) / s2
        if math.isfinite(rise):
            rises[component.id] = rise
    return rises


def declared_subtraction(record: SubtractionRecord | None) -> DeclaredSubtraction | None:
    """Return the fit input's declaration of a stored one.

    The stored record lives in the project unit and the fit input's type in the model unit,
    which cannot import each other; both name the same fields and the same closed method list.

    Args:
        record (SubtractionRecord | None): The declaration a signal or a result stores.

    Returns:
        DeclaredSubtraction | None: The same method, program and version; None for None.
    """
    if record is None:
        return None
    return DeclaredSubtraction(method=record.method, program=record.program, version=record.version)


def subtraction_record(declaration: DeclaredSubtraction | None) -> SubtractionRecord | None:
    """Return the stored record of a fit input's declaration, the inverse of `declared_subtraction`.

    Args:
        declaration (DeclaredSubtraction | None): The fit input's declaration.

    Returns:
        SubtractionRecord | None: The same method, program and version; None for None.
    """
    if declaration is None:
        return None
    return SubtractionRecord(
        method=declaration.method, program=declaration.program, version=declaration.version
    )


def fit_data_from_signal(signal: Signal) -> FitData:
    """Return the fit input of a stored signal: axis, values, sigma, the mask and declarations.

    The points stay where they are: a masked point keeps its index and whatever value it
    has (NaN for a null), and the engine leaves it out. Nothing is deleted. A sigma
    that is correlated between points (smoothed or interpolated) is refused: the engine takes
    it as independent and would understate the parameter uncertainty. The static subtraction
    the signal's lineage declares (`declared_subtraction_of`) becomes the input's
    declaration, so every door that fits a stored signal reports it. So does a declaration that
    the values are counts (`Metadata.declared_noise`), while the signal has a sigma.

    Args:
        signal (Signal): A raw or prepared signal.

    Returns:
        FitData: ``x`` is the axis, ``y`` the values, ``sigma`` the uncertainties or None,
            ``masked`` the signal's masked indices, ``static_subtraction`` and ``noise`` the
            declarations.

    Raises:
        FitError: The signal's sigma is correlated between points, or it has no axis or value
            unit.
    """
    if not (signal.axis_unit and signal.value_unit):
        problem = "the signal has no axis or no value unit, so its parameters would have none"
        next_step = 'read the file again with axis_unit and value_unit ("1" for none)'
        raise FitError(problem, next_step)
    if sigma_correlated_of(signal):
        problem = (
            "the signal's sigma is correlated between points (smoothed or interpolated), "
            "so a fit would understate the parameter uncertainty"
        )
        next_step = "fit the signal before smoothing or interpolation, or drop its sigma"
        raise FitError(problem, next_step)
    return FitData(
        x=tuple(signal.axis.tolist()),
        y=tuple(signal.values.tolist()),
        sigma=None if signal.sigma is None else tuple(signal.sigma.tolist()),
        masked=masked_of(signal),
        static_subtraction=declared_subtraction(declared_subtraction_of(signal)),
        noise=None if signal.sigma is None else signal.metadata.declared_noise(),
        axis_unit=signal.axis_unit,
        value_unit=signal.value_unit,
    )


def fit_signal(signal: Signal, model: FitModel, settings: FitSettings | None = None) -> FitResult:
    """Fit a stored signal with a model: the one call the fit door makes.

    Args:
        signal (Signal): A raw or prepared signal; its masked points are left out.
        model (FitModel): The model with its start values and bounds.
        settings (FitSettings | None): Solver settings; None takes the defaults.

    Returns:
        FitResult: The parameters with their uncertainty, the verdict and the checks.
    """
    request = FitRequest(
        model=model,
        data=fit_data_from_signal(signal),
        settings=TrfSettings() if settings is None else settings,
    )
    return fit_spectrum(request)


def settings_record(settings: FitSettings) -> FitSettingsRecord:
    """Return the stored record of a fit's solver settings.

    Every field is written out, the defaults included, so a stored result never depends on a
    default of `FitSettings` that may change.

    Args:
        settings (FitSettings): The settings the fit ran with.

    Returns:
        FitSettingsRecord: The record of the same solver with the same options.
    """
    return _SETTINGS_RECORD.validate_python(settings.model_dump())


def agreed_conditions(
    parent_conditions: tuple[tuple[Condition, ...], ...],
) -> tuple[Condition, ...]:
    """Return the conditions every parent gives identically, in the first parent's order.

    A condition is kept when each parent holds an equal one: the same name, value, sigma and
    unit. A condition one parent lacks or gives with another value, sigma or unit is
    dropped; a report shows such a loss as for a merge of disagreeing scans. No
    parents give no conditions.

    Args:
        parent_conditions (tuple[tuple[Condition, ...], ...]): The conditions of each parent.

    Returns:
        tuple[Condition, ...]: The conditions all parents agree on.

    Examples:
        >>> t = Condition(name="temperature", value=295.0, unit="K")
        >>> p = Condition(name="potential", value=0.1, unit="V")
        >>> agreed_conditions(((t, p), (p,)))
        (Condition(name='potential', value=0.1, sigma=None, unit='V'),)
        >>> agreed_conditions(())
        ()
    """
    if not parent_conditions:
        return ()
    first, *others = parent_conditions
    return tuple(c for c in first if all(c in other for other in others))


def modelled_result(
    result: FitResult,
    *,
    parents: tuple[str, ...],
    operation: OperationRef,
    parent_conditions: tuple[tuple[Condition, ...], ...],
    units: Mapping[str, str] | None = None,
) -> ModelledResult:
    """Return the storable `ModelledResult` of a fit: parameters, sigma and covariance.

    Each parameter's sigma, withheld reason and mark are the fit's sigma policy
    (`FitResult.sigmas`, `stored_parameter`); a fixed parameter has none. The
    covariance is stored as the engine returned it. The T0 result
    is stored beside it, and so are the solver settings of the request,
    so equal numbers from another solver are another result. The stationarity
    block stays on the `FitResult`: `ModelledResult` has no field for it.
    The measurement conditions come from the parents only: the result
    keeps the conditions that every parent gives identically, by `agreed_conditions`; no caller
    names them, so no given tuple can differ from the parents'.
    The static subtraction its data declare is copied from the request
    (``result.request.data.static_subtraction``): a fit of a stored signal took it
    from the signal's lineage, which `check_subtraction_copy` compares the copy with later.
    The verdict on correlated residuals is copied with the version of its level.

    Args:
        result (FitResult): The fit.
        parents (tuple[str, ...]): Content ids of the signals the fit read.
        operation (OperationRef): The operation that produced the result.
        parent_conditions (tuple[tuple[Condition, ...], ...]): The conditions of each parent,
            one entry per parent and aligned with ``parents``.
        units (Mapping[str, str] | None): A unit for every parameter, by qualified name; None
            takes the units the fit derives (`FitResult.parameter_units`). Given
            units must equal the derived ones: an explicit unit that disagrees is refused.

    Returns:
        ModelledResult: Parameters in model order, with the covariance and the conditions the
            parents agree on.

    Raises:
        FitError: When ``parent_conditions`` differs in length from ``parents``, or ``units``
            misses a parameter or names another unit than the derived one.
    """
    if len(parent_conditions) != len(parents):
        problem = (
            f"the fit has {len(parents)} parents but {len(parent_conditions)} conditions "
            "tuples; each parent gives one"
        )
        raise FitError(problem, "pass the conditions of every parent, in parent order")
    derived = result.parameter_units
    if units is None:
        units = derived
    missing = [p.name for p in result.outcome.parameters if p.name not in units]
    if missing:
        shown = ", ".join(missing[:_SHOWN_NAMES])
        more = f" (+{len(missing) - _SHOWN_NAMES} more)" if len(missing) > _SHOWN_NAMES else ""
        problem = f"no unit for {len(missing)} parameters: {shown}{more}"
        raise FitError(problem, 'give a unit for every parameter, "1" for a dimensionless one')
    differing = [name for name, unit in derived.items() if units.get(name, unit) != unit]
    if differing:
        name = differing[0]
        problem = (
            f"the unit {units[name]!r} of {name!r} differs from {derived[name]!r}, the unit "
            "its data and model derive"
        )
        raise FitError(problem, "leave the units out, or give the data their true units")
    parameters = tuple(
        stored_parameter(p, result.sigmas.of(p.name), units[p.name])
        for p in result.outcome.parameters
    )
    return ModelledResult(
        parents=parents,
        parameters=parameters,
        operation=operation,
        covariance=result.outcome.covariance,
        conditions=agreed_conditions(parent_conditions),
        uncertainty=(result.uncertainty,),
        fit_settings=settings_record(result.request.settings),
        static_subtraction=subtraction_record(result.request.data.static_subtraction),
        residual_correlation=result.residual_correlation,
    )


#: Fewest variants a spread is computed over.
_MIN_SPREAD_VARIANTS = 2


class VariantFit(BaseModel):
    """The fit of one background variant, with its own stationarity check.

    Attributes:
        name (str): The variant name from the design.
        result (FitResult): The fit of the base peaks plus this variant's background, made by
            `fit_spectrum`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    result: FitResult


class VariantWarning(BaseModel):
    """A warning about one background variant whose fit is unsound or unconfirmed.

    A non-stationary variant is always left out of the spread; a variant only
    its engine calls not converged stays in.

    Attributes:
        kind (Literal['variant_non_stationary', 'variant_not_converged']): The stationarity
            check of the variant failed (for the spread it decides), or only its engine
            reported no convergence.
        variant (str): Name of the variant.
        message (str): One English sentence for the report.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["variant_non_stationary", "variant_not_converged"]
    variant: str = Field(min_length=1)
    message: str = Field(min_length=1)


class BackgroundVariantFit(BaseModel):
    """A background-variant design fitted: every variant and the spread of each peak quantity.

    The background choice is a nuisance factor: the spread of a peak quantity across
    the variants is reported next to that quantity's own uncertainty, never in place of it.

    Attributes:
        variants (tuple[VariantFit, ...]): One fit per variant, in design order.
        spreads (tuple[QuantitySpread, ...]): One spread per peak parameter, qualified names in
            model order, each over the variants in design order.
        warnings (tuple[VariantWarning, ...]): One entry per unsound variant, in design order:
            its check failed (the sentence also names a missing convergence), or only the
            engine reported no convergence. Empty when every variant is sound. The variants
            left out of the spreads are each spread's ``excluded``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    variants: tuple[VariantFit, ...]
    spreads: tuple[QuantitySpread, ...]
    warnings: tuple[VariantWarning, ...] = ()


def _peak_parameter_names(model: FitModel) -> tuple[str, ...]:
    """Return the qualified names of every parameter of the peak and edge components.

    Every variant keeps the peaks and the edges of its base, so their parameters
    are one quantity across the variants; the backgrounds the variants replace are not.

    Args:
        model (FitModel): A variant model; its peaks are those of the design's base.

    Returns:
        tuple[str, ...]: ``"<id>.<name>"`` for each peak or edge component and each of its
            parameters, in model order, fixed ones included.
    """
    return tuple(
        qualified(component, name)
        for component in model.components
        if component.ROLE in {"peak", "edge"}
        for name, _ in component_parameters(component)
    )


def _variant_warning(name: str, result: FitResult) -> VariantWarning | None:
    """Return the one warning of a variant fit that cannot be trusted, or None.

    The engine's success flag is never trusted alone: the stationarity check decides on its
    own. A failed check gives ``variant_non_stationary`` whatever the solver's flag says; when
    the engine also reports no convergence, the one sentence names both causes.

    Args:
        name (str): The variant name.
        result (FitResult): The variant's fit.

    Returns:
        VariantWarning | None: The warning, or None if the check passed and the engine
            reports convergence.
    """
    check = result.stationarity
    converged = result.outcome.success
    if check.passed and converged:
        return None
    reason = " ".join(engine_text(result).split()) or "no reason given"
    if check.passed:
        message = (
            f"The engine reports no success for background variant {name} "
            f"(stop reason: {reason}), although its endpoint passes the stationarity check; "
            "its values are in the spread, re-fit it with a larger budget to confirm them."
        )
        return VariantWarning(kind="variant_not_converged", variant=name, message=message)
    cause = still_falls(check.predicted_decrease)
    if not converged:
        cause += f", and the engine reports no success (stop reason: {reason})"
    message = (
        f"The fit of background variant {name} is not at rest: {cause}, so it is left out of the "
        "spread."
    )
    return VariantWarning(kind="variant_non_stationary", variant=name, message=message)


def fit_background_variants(
    design: BackgroundVariants,
    data: FitData,
    *,
    engine: Engine | None = None,
    settings: FitSettings | None = None,
    tau: float = TAU_DEFAULT,
) -> BackgroundVariantFit:
    """Fit every background variant of a design and report the spread of each peak quantity.

    Each variant model (the base peaks plus the variant's background) is fitted jointly with
    `fit_spectrum`, so each carries its own stationarity check. A variant whose check does not
    pass is left out of every spread and listed in its ``excluded``. A variant
    only its engine calls not converged stays in (for spread membership the check decides).
    Each adds a `VariantWarning`.
    The derived quantities are the parameters of the peak and edge components, which every
    variant keeps, then the height, area and FWHM of each peak (`FitResult.derived`)
    that every counted variant derived; the spread of each is `variant_spread` over the
    variants in design order. Each spread marks the variants in which the
    quantity, or a parameter a derived quantity depends on, is fixed, at a bound or
    undetermined. A `SpreadError`
    from `variant_spread` propagates as it is.

    Args:
        design (BackgroundVariants): The base peaks and at least two background alternatives.
        data (FitData): The spectrum, fitted once per variant.
        engine (Engine | None): The solver for every variant; None uses spectrafit-core.
        settings (FitSettings | None): Solver settings for every variant; None uses the defaults.
        tau (float): Stationarity tolerance.

    Returns:
        BackgroundVariantFit: The fit and the spreads, with the variant warnings.

    Raises:
        FitError: A variant cannot be fitted or checked (see `fit_spectrum`), or fewer than
            two variants are left for the spreads; the message names the variants.
    """
    chosen = TrfSettings() if settings is None else settings
    fits: list[VariantFit] = []
    warnings: list[VariantWarning] = []
    models = variant_models(design)
    for variant, model in zip(design.variants, models, strict=True):
        try:
            result = fit_spectrum(
                FitRequest(model=model, data=data, settings=chosen), engine=engine, tau=tau
            )
        except FitError as error:
            problem = f"background variant {variant.name}: {error.problem}"
            raise FitError(problem, error.next_step) from error
        except ValidationError as error:
            problem = (
                f"background variant {variant.name}: the engine returned a result that is not "
                f"valid ({error.error_count()} validation errors)"
            )
            raise FitError(problem, "check the engine against the FitOutcome contract") from error
        fits.append(VariantFit(name=variant.name, result=result))
        warning = _variant_warning(variant.name, result)
        if warning is not None:
            _LOG.info("background variant %s: %s", variant.name, warning.message)
            warnings.append(warning)
    excluded = tuple(
        ExcludedVariant(variant=fit.name) for fit in fits if not fit.result.stationarity.passed
    )
    left_out = {entry.variant for entry in excluded}
    counted = [fit for fit in fits if fit.name not in left_out]
    if len(counted) < _MIN_SPREAD_VARIANTS:
        problem = (
            f"only {len(counted)} of {len(fits)} background variants end at rest; "
            f"left out as not at rest: {', '.join(sorted(left_out))}"
        )
        next_step = "re-fit those variants from better start values or with a larger budget"
        raise FitError(problem, next_step)
    names = _peak_parameter_names(models[0])
    cells = {name: [_cell(fit, name) for fit in counted] for name in names}
    values = {name: [cell.value for cell in row] for name, row in cells.items()}
    derived = _derived_values(counted)
    spreads = tuple(
        _derived_marked(spread, counted, models[0])
        if spread.name in derived
        else _marked(spread, counted, cells[spread.name])
        for spread in variant_spread({**values, **derived}, excluded=excluded)
    )
    return BackgroundVariantFit(variants=tuple(fits), spreads=spreads, warnings=tuple(warnings))


def _derived_values(counted: list[VariantFit]) -> dict[str, list[float]]:
    """Return the value of each derived quantity in every counted variant.

    A quantity joins the spreads when every counted variant derived a value for it; one that a
    variant did not derive (not finite there, or an engine that derives none) has no spread,
    as a spread over fewer variants than the parameters' would not compare with them.

    Args:
        counted (list[VariantFit]): The variants the spreads count, in design order.

    Returns:
        dict[str, list[float]]: ``"<id>.<quantity>"`` to its value per variant, in the order
            of the first variant's derived quantities.
    """
    tables = [{d.name: d.value for d in fit.result.derived} for fit in counted]
    values: dict[str, list[float]] = {}
    for name in tables[0]:
        row = [table.get(name) for table in tables]
        present = [value for value in row if value is not None]
        if len(present) == len(row):
            values[name] = present
    return values


def _cell(fit: VariantFit, name: str) -> FittedParameter:
    """Return the fitted cell of a parameter in a variant fit.

    The stationarity check of `fit_spectrum` refuses an endpoint that does not name every
    model parameter, and the T0 contract of `FitResult` refuses an outcome whose parameters
    differ from the model's; a missing cell is still refused here with a `FitError` that names
    the variant, never with a bare `StopIteration`.

    Args:
        fit (VariantFit): The variant fit.
        name (str): The qualified parameter name.

    Returns:
        FittedParameter: The engine's cell for that name.

    Raises:
        FitError: The variant's outcome has no cell for ``name``.
    """
    cell = next((p for p in fit.result.outcome.parameters if p.name == name), None)
    if cell is None:
        problem = f"background variant {fit.name}: the fit has no value for {name}"
        raise FitError(problem, "check the engine against the FitOutcome contract")
    return cell


def _derived_marked(
    spread: QuantitySpread, counted: list[VariantFit], model: FitModel
) -> QuantitySpread:
    """Mark the counted variants in which a derived quantity's parameters are not determined.

    The marks of a parameter's spread (`_marked`) carry over through the parameters the
    quantity depends on (`quantity_dependencies`, fixed ones included): ``fixed`` when every
    one of them is fixed, ``at_bound`` when one is at an active bound, ``undetermined`` when
    the check excluded one.

    Args:
        spread (QuantitySpread): The spread of one derived quantity, ``<id>.<quantity>``.
        counted (list[VariantFit]): The variants the spread counts, in design order.
        model (FitModel): A variant model; its peaks are those of every variant.

    Returns:
        QuantitySpread: The same spread with ``fixed``, ``at_bound`` and ``undetermined``.
    """
    component_id, _, kind = spread.name.rpartition(".")
    component = next(c for c in model.components if c.id == component_id)
    quantity = next(q for q in DERIVED_QUANTITIES if q == kind)
    names = quantity_dependencies(component, quantity, varied_only=False)
    fixed, at_bound, undetermined = [], [], []
    for fit in counted:
        vary = {p.name: p.vary for p in fit.result.outcome.parameters}
        active = {bound.name for bound in fit.result.stationarity.active}
        if not any(vary.get(name, False) for name in names):
            fixed.append(fit.name)
        if active.intersection(names):
            at_bound.append(fit.name)
        if set(fit.result.stationarity.excluded).intersection(names):
            undetermined.append(fit.name)
    return spread.model_copy(
        update={
            "fixed": tuple(fixed),
            "at_bound": tuple(at_bound),
            "undetermined": tuple(undetermined),
        }
    )


def _marked(
    spread: QuantitySpread, counted: list[VariantFit], cells: list[FittedParameter]
) -> QuantitySpread:
    """Mark the counted variants in which a quantity is fixed, at a bound or undetermined.

    Args:
        spread (QuantitySpread): The spread of one quantity.
        counted (list[VariantFit]): The variants the spread counts, in design order.
        cells (list[FittedParameter]): The quantity's cell in each counted variant.

    Returns:
        QuantitySpread: The same spread with ``fixed``, ``at_bound`` and ``undetermined``.
    """
    name = spread.name
    pairs = list(zip(counted, cells, strict=True))
    return QuantitySpread.model_validate(
        {
            **spread.model_dump(),
            "fixed": tuple(fit.name for fit, cell in pairs if not cell.vary),
            "at_bound": tuple(
                fit.name
                for fit, _ in pairs
                if any(bound.name == name for bound in fit.result.stationarity.active)
            ),
            "undetermined": tuple(
                fit.name for fit, _ in pairs if name in fit.result.stationarity.excluded
            ),
        }
    )
