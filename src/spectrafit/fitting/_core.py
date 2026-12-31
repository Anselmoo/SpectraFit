"""spectrafit-core implementation of the `Engine` port.

The only module in `spectrafit` that imports `spectrafit_core` (import-linter contract
`spectrafit-core-adapter-only`). It maps the SpectraFit 2 model and data to core's
`FitGraph` and `MeasurementData`, and core's `FitResult` back to an `EngineOutcome` without
changing core's verdict: `success` and `message` are passed through as they are. In core, `success`
requires a convergence stop at a Gauss-Newton stationary end point; SF2's own stationarity check
stays beside it. An end point core does not judge stationary has no covariance and no standard error
at all: each varied parameter is then ``no_covariance`` (`missing_sigma`), unless a bound or a
warning explains it first. Core's test is relative (a predicted decrease of at most 1e-6 of the
residual sum of squares), SF2's is absolute in chi-squared, so a fit can pass SF2's check and still
carry no engine error; none is made up for it here. The residual sum of squares and the degrees of
freedom are computed here from the model, so they do not depend on core's residual convention.

A masked point stays in the request and in the result. `CoreEngine.solve` hands core the unmasked
points only, and the residual sum of squares and the degrees of freedom count the unmasked points
only; a fit with a mask therefore equals the fit of the data with those points deleted.
"""

import json
import math
import re
import sys
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from importlib.metadata import version
from typing import Final, Literal, assert_never

import numpy as np
import spectrafit_core
from pydantic import BaseModel, ConfigDict
from spectrafit_core import FitGraph, MeasurementData, ModelNodeSpec, ModelType, Parameter
from spectrafit_core._core import kernel_jacobian as _core_kernel_jacobian
from spectrafit_core.result import StderrReason

from spectrafit.errors import describe, shorten
from spectrafit.fitting.engine import (
    PEAK_PARAMETERS,
    ImageOutcome,
    ImageProblem,
    PeakShape,
    Vector,
)
from spectrafit.fitting.engine_words import tied_limit_error
from spectrafit.fitting.types import (
    ActiveBound,
    DerivedKind,
    EngineDerived,
    EngineInfo,
    EngineOutcome,
    EngineWarning,
    EngineWarningKind,
    FitData,
    FitError,
    FitRequest,
    FitSettings,
    FittedParameter,
    JointOutcome,
    JointProblem,
    MissingSigma,
)
from spectrafit.model.components import (
    AreaRatioTie,
    ComponentModel,
    FitModel,
    LinearTie,
    OffsetTie,
    RatioTie,
    UnknownParameterError,
    apply_ties,
    component_parameters,
    nonpositive_widths,
    parameter_names,
    parameter_specs,
    parse_qualified,
    qualified,
    tie_terms,
    tied_names,
)
from spectrafit.model.ir.nodes import OpNode, ParamNode
from spectrafit.project.uncertainty import Covariance, NoSigmaReason

_MODEL_TYPES: dict[str, ModelType] = {
    "gaussian": ModelType.GAUSSIAN,
    "lorentzian": ModelType.LORENTZIAN,
    "linear": ModelType.LINEAR,
    "constant": ModelType.CONSTANT,
    "arctan_step": ModelType.ARCTAN_STEP,
    "quadratic": ModelType.QUADRATIC,
    "erfc_step": ModelType.ERFC_STEP,
    "pseudo_voigt": ModelType.PSEUDO_VOIGT,
    "true_voigt": ModelType.TRUE_VOIGT,
    "tanh_step": ModelType.TANH_STEP,
    "generalised_logistic": ModelType.GENERALISED_LOGISTIC,
    "tauc": ModelType.TAUC,
    "double_exponential": ModelType.DOUBLE_EXPONENTIAL,
    "kww": ModelType.KWW,
    "exp_over_linear": ModelType.EXP_OVER_LINEAR,
    "power_law_offset": ModelType.POWER_LAW_OFFSET,
    "pearson7": ModelType.PEARSON7,
    "split_pearson7": ModelType.SPLIT_PEARSON7,
    "moffat": ModelType.MOFFAT,
    "students_t": ModelType.STUDENTS_T,
    "log_normal": ModelType.LOG_NORMAL,
    "split_gaussian": ModelType.SPLIT_GAUSSIAN,
    "skewed_gaussian": ModelType.SKEWED_GAUSSIAN,
    "exp_gaussian": ModelType.EXP_GAUSSIAN,
    "mgh09_rational": ModelType.MGH09_RATIONAL,
    "rational_cubic": ModelType.RATIONAL_CUBIC,
    "power_saturation": ModelType.POWER_SATURATION,
    "saturating_exponential": ModelType.SATURATING_EXPONENTIAL,
    "fano": ModelType.FANO,
    "breit_wigner": ModelType.BREIT_WIGNER,
    "doniach_sunjic": ModelType.DONIACH,
    "harmonic_ir": ModelType.HARMONIC_IR,
    "asym_ir": ModelType.ASYM_IR,
    "cauchy_dispersion": ModelType.CAUCHY_DISPERSION,
}

#: Core's names of the parameters of `gaussian2d`, in the order of `PEAK_PARAMETERS`.
_PEAK_NAMES = ("amplitude", "center_x", "center_y", "sigma_x", "sigma_y")

#: What core raises at a refused call: its `SpectraFitError` and, from Rust, a `ValueError`.
_CORE_ERRORS = (spectrafit_core.SpectraFitError, ValueError)


#: The quantity names core derives, keyed by the last part of core's ``"<node>.<quantity>"``.
_DERIVED_KINDS: Mapping[str, DerivedKind] = {"area": "area", "fwhm": "fwhm", "height": "height"}

#: Core's warning kinds in the SpectraFit 2 vocabulary (`EngineWarningKind`). The last two belong to
#: limits between parameters and to correlated noise, which no request to core asks for.
WARNING_KINDS: Mapping[str, EngineWarningKind] = {
    "parameter_at_bound": "parameter_at_bound",
    "parameter_unidentified": "rank_deficient",
    "covariance_ill_conditioned": "ill_conditioned",
    "dof_clamped": "no_dof",
    "parameter_poorly_determined": "parameter_poorly_determined",
    "noise_scale_uncertain": "noise_scale_uncertain",
    "relation_active": "other",
    "noise_ill_conditioned": "other",
}

#: The no-sigma reason of a parameter that a warning of this kind names.
_NAMED_REASONS: Mapping[EngineWarningKind, NoSigmaReason] = {
    "rank_deficient": "rank_deficient",
    "ill_conditioned": "not_estimated",
}

#: A whole token of a message: a maximal run of identifier characters and dots.
_TOKEN = re.compile(r"[A-Za-z0-9_.]+")

#: A part of a dotted token that starts like an identifier (a name, not a digit of a number).
_IDENTIFIER_START = re.compile(r"[A-Za-z_]")

#: An ellipsis: core's list of names may have been cut.
_TRUNCATED = re.compile(r"\.\.\.|\u2026")

_REFUSED_NEXT = "check that the start values, bounds and data are valid for the model"
_NO_SCALE = frozenset({"exact_fit", "too_few_spare_points"})
_NO_SCALE_NEXT = (
    "give every spectrum a sigma, leave this spectrum out, or estimate one scale for all with "
    'noise_model="common_scale"'
)
_PEAK_NEXT = "start closer to the peaks, or fit fewer of them"
_JACOBIAN_NEXT = "use finite differences for this kernel"
_CORE_CONTRACT_NEXT = "report this to spectrafit-core: its fit result breaks its contract"


#: Core's validation context for options that set ``max_iterations`` on purpose
#: (``spectrafit_core.options.KEEP_MAX_ITERATIONS``).
_KEEP_MAX_ITERATIONS: Final[Mapping[str, bool]] = {"keep_max_iterations": True}


#: The qualified names of the last model checked, keyed by identity: a fit or a stationarity
#: check calls `evaluate` many times with one model, which then builds its names once.
_LAST_NAMES: dict[int, tuple[FitModel, frozenset[str]]] = {}


def _known_names(model: FitModel) -> frozenset[str]:
    """Return the qualified names of a model's parameters, cached for the last model.

    Args:
        model (FitModel): The model; frozen, so its names never change.

    Returns:
        frozenset[str]: Every ``<component id>.<parameter>`` of the model.
    """
    entry = _LAST_NAMES.get(id(model))
    if entry is not None and entry[0] is model:
        return entry[1]
    names = frozenset(parameter_names(model))
    _LAST_NAMES.clear()
    _LAST_NAMES[id(model)] = (model, names)
    return names


def require_known_names(
    model: FitModel, names: Iterable[str], *, complete: bool = False, side: str = "the caller"
) -> None:
    """Check qualified names that cross the core FFI against the model.

    Checked: the keys of ``values`` that `to_graph` and `CoreEngine.evaluate` hand to core, the
    parameter names core returns from a fit, and its covariance order (see
    `CoreEngine.solve`). Names inside core's `FitGraph` come from the model itself.

    Args:
        model (FitModel): The model the names are about.
        names (Iterable[str]): Qualified names.
        complete (bool): Also require a name for every parameter of the model.
        side (str): Who gave the names, for the message of a missing one.

    Raises:
        QualifiedNameError: If a name is not ``<component id>.<parameter>``.
        UnknownComponentError: If a name's component is not in the model.
        UnknownParameterError: If a name's parameter is not one of its component's, or, with
            ``complete``, a parameter of the model has no name.
    """  # noqa: DOC502  # the unknown-name errors are raised by parse_qualified
    known = _known_names(model)
    given = set(names) if complete else names
    for name in given:
        if name not in known:
            parse_qualified(model, name)  # every name outside `known` raises here
    if complete:
        missing = [name for name in parameter_names(model) if name not in given]
        if missing:
            problem = f"{side} gave no value for {shorten(missing[0])}"
            raise UnknownParameterError(problem, "give a value for every parameter of the model")


def _check_covariance_order(model: FitModel, order: Sequence[str]) -> None:
    """Check core's covariance order: known names, each free parameter at most once.

    Core writes its free keys there (spectrafit-core `build_free_keys`, `postfit.rs`), so a
    repeated name or a fixed parameter breaks its contract.

    Args:
        model (FitModel): The fitted model.
        order (Sequence[str]): Core's ``covariance_param_order``.

    Raises:
        FitError: If a name is repeated or names a fixed parameter.
        QualifiedNameError: If a name is not ``<component id>.<parameter>``.
        UnknownComponentError: If a name's component is not in the model.
        UnknownParameterError: If a name's parameter is not one of its component's.
    """  # noqa: DOC502  # the unknown-name errors are raised by require_known_names
    require_known_names(model, order)
    if len(set(order)) != len(order):
        problem = "spectrafit-core returned a covariance order that repeats a parameter"
        raise FitError(problem, _CORE_CONTRACT_NEXT)
    fixed = [name for name, spec in parameter_specs(model) if not spec.vary and name in order]
    if fixed:
        problem = f"spectrafit-core returned a covariance for the fixed parameter {fixed[0]}"
        raise FitError(problem, _CORE_CONTRACT_NEXT)


def tie_expressions(model: FitModel) -> dict[str, str]:
    """Lower the typed ties of a model to core's ``Parameter.expr`` strings.

    The engine gets plain expressions over ``<component id>.<parameter>`` names and no new
    primitive. An area tie writes the target width in place: its own tie expression in
    parentheses when it is tied, its fixed value otherwise, so no expression reads its own
    component. Numbers are written by `repr`, which round-trips a float exactly. `apply_ties` does
    the same arithmetic in the same order.

    Args:
        model (FitModel): A valid model.

    Returns:
        dict[str, str]: The expression of every tied parameter, by qualified name.
    """
    expressions: dict[str, str] = {}
    specs = dict(parameter_specs(model))
    for tie in model.ties:
        terms = tie_terms(model, tie)
        if isinstance(tie, OffsetTie):
            expressions[terms.target] = f"{terms.reads[0]} + {tie.delta!r}"
        elif isinstance(tie, RatioTie):
            expressions[terms.target] = f"{tie.factor!r} * {terms.reads[0]}"
        elif isinstance(tie, LinearTie):
            products = [
                f"{term.factor!r} * {name}"
                for term, name in zip(tie.terms, terms.reads, strict=True)
            ]
            expressions[terms.target] = " + ".join([repr(tie.offset), *products])
    for tie in model.ties:
        if isinstance(tie, AreaRatioTie):
            amplitude, sigma, width = tie_terms(model, tie).reads
            divisor = (
                f"({expressions[width]})" if width in expressions else repr(specs[width].value)
            )
            target = tie_terms(model, tie).target
            expressions[target] = f"{tie.factor!r} * {amplitude} * {sigma} / {divisor}"
    return expressions


def _node(
    component: ComponentModel,
    values: Mapping[str, float] | None,
    expressions: Mapping[str, str],
) -> ModelNodeSpec:
    """Return core's node for one component.

    Args:
        component (ComponentModel): The component.
        values (Mapping[str, float] | None): Values by qualified name that replace the start
            values; None keeps the start values.
        expressions (Mapping[str, str]): Core tie expressions by qualified name.

    Returns:
        ModelNodeSpec: The node with core `Parameter`s.
    """
    parameters: dict[str, Parameter] = {}
    for name, spec in component_parameters(component):
        key = qualified(component, name)
        value = spec.value if values is None else values[key]
        parameters[name] = Parameter(
            value=value,
            min=-np.inf if spec.min is None else spec.min,
            max=np.inf if spec.max is None else spec.max,
            vary=spec.vary,
            expr=expressions.get(key),
        )
    return ModelNodeSpec(
        id=component.id, model_type=_MODEL_TYPES[component.kind], parameters=parameters
    )


def to_graph(model: FitModel, values: Mapping[str, float] | None = None) -> FitGraph:
    """Return core's `FitGraph` for a SpectraFit 2 model.

    Args:
        model (FitModel): The model.
        values (Mapping[str, float] | None): Optional values by qualified name.

    Returns:
        FitGraph: One node per component, in model order.

    Raises:
        QualifiedNameError: If a key of ``values`` is not ``<component id>.<parameter>``.
        UnknownComponentError: If a key names a component the model does not have.
        UnknownParameterError: If a key names a parameter its component does not have, or a
            parameter of the model has no key.
    """  # noqa: DOC502  # raised by require_known_names
    if values is not None:
        require_known_names(model, values, complete=True)
    expressions = tie_expressions(model)
    return FitGraph(nodes=[_node(component, values, expressions) for component in model.components])


def kernel_curves(
    leaves: tuple[OpNode, ...], x: Vector, values: Mapping[str, float]
) -> dict[str, Vector]:
    """Evaluate sf-ir kernel leaves with core's `evaluate_components`.

    The `KernelCurves` function of `spectrafit.model.ir.evaluate.evaluate`: core is the one
    owner of every kernel body, so sf-ir takes the curve of each leaf from here. All leaves go
    to core in one graph, one node per leaf, its id the leaf's component id and its parameters
    the leaf's parameter operands, by name.

    Args:
        leaves (tuple[OpNode, ...]): Kernel leaves with distinct component ids.
        x (Vector): The points of the axis ``x``.
        values (Mapping[str, float]): A value for every parameter of every leaf.

    Returns:
        dict[str, Vector]: The curve of each leaf by component id, one value per point.

    Raises:
        FitError: A parameter has no value, or core refuses the call.
    """
    nodes: list[ModelNodeSpec] = []
    given: dict[str, float] = {}
    for leaf in leaves:
        names = [arg.name for arg in leaf.args if isinstance(arg, ParamNode)]
        missing = [name for name in names if name not in values]
        if missing:
            problem = f"the kernel leaf {leaf.op} has no value for {shorten(missing[0])}"
            raise FitError(problem, "give a value for every parameter of the expression")
        given |= {name: values[name] for name in names}
        parameters = {name.split(".")[1]: Parameter(value=values[name]) for name in names}
        component_id = names[0].split(".")[0]
        nodes.append(
            ModelNodeSpec(id=component_id, model_type=_MODEL_TYPES[leaf.op], parameters=parameters)
        )
    points = [float(value) for value in x]
    measurement = MeasurementData(x=points, y=[0.0] * len(points), sigma=None)
    try:
        curves = spectrafit_core.evaluate_components(FitGraph(nodes=nodes), given, measurement)
    except _CORE_ERRORS as error:
        problem = f"spectrafit-core could not evaluate the kernels: {shorten(describe(error))}"
        raise FitError(problem, _REFUSED_NEXT) from error
    return {node.id: np.asarray(curves[node.id], dtype=np.float64) for node in nodes}


class KernelValidity(BaseModel):
    """The validity domain core reports for one call of its kernel Jacobian.

    Core reports it for ``true_voigt`` only: the ratio ``gamma / sigma`` and the reach of the
    points, ``max |x - center| / sigma``, against the ranges where every column meets 1e-12
    against mpmath. A non-finite ratio or reach (``sigma = 0``) arrives as ``inf`` or ``nan``.

    Attributes:
        gamma_over_sigma (float): ``|gamma| / |sigma|`` of the call.
        reach_over_sigma (float): The reach of the points in units of ``|sigma|``.
        gamma_over_sigma_range (tuple[float, float]): The tested range of the ratio.
        reach_over_sigma_min (float): The smallest tested reach.
        reach_over_sigma_max (float): The largest tested reach.
        inside (bool): True when the call lies inside the tested domain.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    gamma_over_sigma: float
    reach_over_sigma: float
    gamma_over_sigma_range: tuple[float, float]
    reach_over_sigma_min: float
    reach_over_sigma_max: float
    inside: bool


class KernelJacobianMeta(BaseModel):
    """What core reports next to a kernel Jacobian.

    Attributes:
        kind (str): The kernel kind.
        param_names (tuple[str, ...]): The column names, in core's parameter order.
        method (str): How core computes the columns; ``"analytic"`` where it has a formula.
        n_points (int): The number of rows.
        layout (str): The memory layout, ``"row_major_points_by_params"``.
        core_sha (str): The core commit the binary was built from.
        validity (KernelValidity | None): The validity domain of the call, for the kinds
            that report one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    param_names: tuple[str, ...]
    method: str
    n_points: int
    layout: str
    core_sha: str
    validity: KernelValidity | None = None


def kernel_jacobian(
    kind: str, values: Mapping[str, float], x: Vector
) -> tuple[KernelJacobianMeta, Vector]:
    """Return core's analytic Jacobian of one kernel at the points ``x``.

    Core owns every kernel body and its Jacobian; sf-ir chains through the columns. Core
    differentiates every kind but ``exp_gaussian``, which it refuses.

    Args:
        kind (str): The kernel kind.
        values (Mapping[str, float]): A value for every kernel parameter, by short name.
        x (Vector): The points.

    Returns:
        tuple[KernelJacobianMeta, Vector]: Core's report and the Jacobian, points by
            parameters, columns in the order of ``param_names``.

    Raises:
        FitError: Core refuses the kind, the parameter names or the points.
    """
    points = np.ascontiguousarray(x, dtype=np.float64)
    try:
        meta, matrix = _core_kernel_jacobian(kind, json.dumps(dict(values)), points)
    except _CORE_ERRORS as error:
        problem = f"spectrafit-core has no kernel Jacobian for {kind}: {shorten(describe(error))}"
        raise FitError(problem, _JACOBIAN_NEXT) from error
    return KernelJacobianMeta.model_validate_json(meta), np.asarray(matrix, dtype=np.float64)


def kernel_partials(
    leaves: tuple[OpNode, ...], x: Vector, values: Mapping[str, float]
) -> dict[str, Vector]:
    """Give the kernel Jacobian of sf-ir kernel leaves.

    The `KernelPartials` function of `spectrafit.model.ir.evaluate.evaluate`: the value of
    ``kernel_partial(leaf, i)`` is column ``i`` of the matrix of the leaf's component. Columns
    are taken by name, so they follow the leaf's operand order whatever order core reports.

    Args:
        leaves (tuple[OpNode, ...]): Kernel leaves with distinct component ids.
        x (Vector): The points of the axis ``x``.
        values (Mapping[str, float]): A value for every parameter of every leaf.

    Returns:
        dict[str, Vector]: Points by parameters, in the leaf's operand order, by component id.

    Raises:
        FitError: A parameter has no value, or core has no Jacobian for a leaf's kind.
    """
    found: dict[str, Vector] = {}
    for leaf in leaves:
        names = [arg.name for arg in leaf.args if isinstance(arg, ParamNode)]
        missing = [name for name in names if name not in values]
        if missing:
            problem = f"the kernel leaf {leaf.op} has no value for {shorten(missing[0])}"
            raise FitError(problem, "give a value for every parameter of the expression")
        short = [name.split(".")[1] for name in names]
        meta, matrix = kernel_jacobian(
            leaf.op, {s: values[n] for s, n in zip(short, names, strict=True)}, x
        )
        found[names[0].split(".")[0]] = matrix[:, [meta.param_names.index(s) for s in short]]
    return found


def joint_graph(problem: JointProblem) -> FitGraph:
    """Return core's `FitGraph` of a joint fit: every component sees one spectrum.

    Core's `GlobalFitGraph` assembles the same flat graph, but ties whole parameters of a node to
    the first spectrum only. SpectraFit's typed ties say that and more (a constant between two
    spectra, the ties inside the model), so the graph is built from them.

    Args:
        problem (JointProblem): The flat model and the spectrum of each component.

    Returns:
        FitGraph: `to_graph` of the flat model, each node scoped to its spectrum.
    """
    graph = to_graph(problem.model)
    nodes = [
        node.model_copy(update={"dataset_index": problem.places[node.id]}) for node in graph.nodes
    ]
    return graph.model_copy(update={"nodes": nodes})


def core_options(
    settings: FitSettings, noise_scale: Literal["common", "per_dataset"] = "common"
) -> spectrafit_core.FitOptions:
    """Translate solver settings to core's options.

    The iteration limit stays core's ``max_iterations``. Newer cores deprecate that option
    in favour of a budget, which counts other things, so a budget would stop fits elsewhere. The
    validation context says that the option is meant, and a user who sets a limit then sees no
    `DeprecationWarning` about a name they never wrote. A core without the deprecation ignores it.

    Args:
        settings (FitSettings): The solver and its limits.
        noise_scale (Literal['common', 'per_dataset']): Whether core estimates one noise level
            for all spectra or one for each.

    Returns:
        spectrafit_core.FitOptions: The options of a fit.
    """
    return spectrafit_core.FitOptions.model_validate(
        {
            "solver": settings.kind,
            "max_iterations": settings.iteration_limit,
            "tolerance": settings.convergence_tolerance,
            "noise_scale": noise_scale,
        },
        context=_KEEP_MAX_ITERATIONS,
    )


def to_measurement(data: FitData) -> MeasurementData:
    """Return core's `MeasurementData` for a spectrum.

    Args:
        data (FitData): The spectrum.

    Returns:
        MeasurementData: x, y and sigma as lists.
    """
    sigma = None if data.sigma is None else list(data.sigma)
    return MeasurementData(x=list(data.x), y=list(data.y), sigma=sigma)


def abscissa_measurement(data: FitData) -> MeasurementData:
    """Return core's `MeasurementData` for evaluating a model at every point of a spectrum.

    Core's `evaluate` reads the abscissa only, and its measurement refuses the NaN that a masked
    point may hold, so y is zero and sigma is absent here.

    Args:
        data (FitData): The spectrum; masked points included.

    Returns:
        MeasurementData: ``data.x`` with a zero ordinate and no sigma.
    """
    return MeasurementData(x=list(data.x), y=[0.0] * len(data.x), sigma=None)


def unmasked_measurement(data: FitData) -> MeasurementData:
    """Return core's `MeasurementData` for the points of a spectrum that are not masked.

    Args:
        data (FitData): The spectrum.

    Returns:
        MeasurementData: x, y and sigma without the masked indices, in order; the spectrum
            itself when nothing is masked.
    """
    if not data.masked:
        return to_measurement(data)
    left_out = set(data.masked)
    kept = [k for k in range(len(data.x)) if k not in left_out]
    sigma = None if data.sigma is None else [data.sigma[k] for k in kept]
    return MeasurementData(x=[data.x[k] for k in kept], y=[data.y[k] for k in kept], sigma=sigma)


def weighted_rss(data: FitData, model_values: Vector) -> float:
    """Return the residual sum of squares, sigma-weighted when the data carry sigma.

    Args:
        data (FitData): The spectrum.
        model_values (Vector): The model at ``data.x``, one value per point, masked or not.

    Returns:
        float: ``sum(((y - f) / sigma)**2)``, or ``sum((y - f)**2)`` without sigma, over the
            points that are not masked; ``inf`` when the sum overflows, which the caller
            refuses as a non-finite endpoint.
    """
    kept = np.ones(len(data.x), dtype=bool)
    kept[list(data.masked)] = False
    residual = (np.asarray(data.y, dtype=np.float64) - model_values)[kept]
    if data.sigma is not None:
        residual = residual / np.asarray(data.sigma, dtype=np.float64)[kept]
    # Squared by a ufunc, not by `@`: a BLAS dot product overflows silently on macOS
    # Accelerate and with a RuntimeWarning on Linux OpenBLAS. The ufunc reports the overflow
    # the same way everywhere, and the inf it yields is refused by the caller.
    with np.errstate(over="ignore"):
        return float(np.sum(residual * residual))


def message_names(message: str, names: Collection[str]) -> tuple[frozenset[str], bool]:
    """Read the known parameter names a warning message mentions, and whether it says more.

    A token is a maximal run of identifier characters and dots with its outer dots trimmed, so
    every known qualified name is found with identifier boundaries on both sides: a name in
    quotes, in brackets or followed by a full stop is read, while ``g.center`` is not read out
    of ``g.center.raw``, ``g.center.5`` or ``xg.center``. A dotted token with a part that starts
    like an identifier and that is no known name (``h.amplitude``, a cut-off ``g.cent``,
    ``g.center.raw``) makes the message unreadable, and so does an ellipsis (a cut list); a
    number such as ``1.5e10`` does not. Hence every mention of a known name is either read or
    makes the message unreadable, unless it is part of another known name.

    Args:
        message (str): Core's free-text warning message.
        names (Collection[str]): The qualified names of the model.

    Returns:
        tuple[frozenset[str], bool]: The known names the message mentions, and True when it
            also mentions an unknown qualified token or is cut off.
    """
    tokens = {match.group().strip(".") for match in _TOKEN.finditer(message)}
    dotted = {
        token
        for token in tokens
        if "." in token and any(_IDENTIFIER_START.match(part) for part in token.split("."))
    }
    said = frozenset(token for token in dotted if token in names)
    return said, len(said) < len(dotted) or _TRUNCATED.search(message) is not None


def _stated_parameters(warning: spectrafit_core.ResultWarning) -> Collection[str]:
    """Read the parameter names core states on a warning, if its wheel has the field.

    ``ResultWarning.parameters`` holds qualified names, empty by default; a wheel may lack the
    field, so it is read only when present.

    Args:
        warning (spectrafit_core.ResultWarning): One core warning.

    Returns:
        Collection[str]: The stated names; empty without the field.
    """
    stated: object = getattr(warning, "parameters", ())
    if not isinstance(stated, (tuple, list)):
        return ()
    return [n for n in stated if isinstance(n, str)]


def engine_warnings(
    names: Sequence[str], result: spectrafit_core.FitResult, varied: Collection[str]
) -> tuple[EngineWarning, ...]:
    """Map core's warnings to typed `EngineWarning`s that name their parameters.

    A warning names a parameter that core's message mentions as a whole token
    (`message_names`; core writes the names after a colon, separated by commas, a stable form
    but not a stable key) or that core's per-parameter fields mark: ``at_bound`` set for
    ``parameter_at_bound``; a varied parameter off its bounds without a standard error for
    ``parameter_unidentified`` and ``covariance_ill_conditioned``, since at a stationary end point
    core gives such a parameter no standard error only for those, and a result carries at most one
    of the two. At an end point core judges not stationary no parameter has a standard error,
    so a missing one says nothing about the warning and marks nothing.

    Fail closed: where core states the parameters in a field of the warning, and each is a
    parameter of the model, they are the names. Otherwise there is only a free-text message, whose
    wording core does not promise to keep: a ``parameter_unidentified`` or
    ``covariance_ill_conditioned`` warning whose message names no parameter of the model, names
    a qualified token that is not a parameter of the model, or is cut off by an ellipsis names
    every varied parameter, so `CoreEngine.solve` withholds every free standard error rather
    than pass one through that core may have called meaningless. A ``parameter_at_bound``
    warning needs no such rule: core's ``at_bound`` field names its parameters.

    Args:
        names (Sequence[str]): The qualified names of the model, model order.
        result (spectrafit_core.FitResult): Core's result, its names checked against the model.
        varied (Collection[str]): The names the fit varied.

    Returns:
        tuple[EngineWarning, ...]: One per core warning, in core's order.
    """
    marked_at_bound = {n for n in names if result.parameters[n].at_bound is not None}
    no_minimum = result.stationarity is not None and not result.stationarity.stationary
    unexplained = {
        n
        for n in varied
        if not no_minimum
        and result.parameters[n].stderr is None
        and result.parameters[n].at_bound is None
    }
    warnings: list[EngineWarning] = []
    for warning in result.warnings:
        kind = WARNING_KINDS.get(warning.kind, "other")
        marked: Collection[str] = ()
        if kind == "parameter_at_bound":
            marked = marked_at_bound
        elif kind in _NAMED_REASONS:
            marked = unexplained
        else:
            marked = _stated_parameters(warning)
        said, unreadable = message_names(warning.message, names)
        stated = _stated_parameters(warning)
        if kind in _NAMED_REASONS and stated and set(stated) <= set(names):
            marked = {*unexplained, *stated}
        elif kind in _NAMED_REASONS and (unreadable or not said):
            marked = varied
        named = tuple(n for n in names if n in said or n in marked)
        engine_kind = None if kind != "other" else warning.kind
        message = warning.message or f"core gave no message for {warning.kind}"
        warnings.append(
            EngineWarning(kind=kind, parameters=named, message=message, engine_kind=engine_kind)
        )
    return tuple(warnings)


def missing_sigma(
    parameters: Sequence[FittedParameter],
    result: spectrafit_core.FitResult,
    warnings: Sequence[EngineWarning],
    tied: Collection[str],
) -> tuple[MissingSigma, ...]:
    """Give every parameter without a standard error core's reason for it.

    The first that applies: ``tied`` for a parameter that follows another one, which core gives the
    error of its source where that has one, ``fixed`` for any other the fit did not vary,
    ``at_bound`` for one core puts on a bound, the reason of the warning that names it
    (``rank_deficient`` for ``parameter_unidentified``, ``not_estimated`` for
    ``covariance_ill_conditioned``), ``no_covariance`` when core gave no covariance, else
    ``not_estimated``.

    Args:
        parameters (Sequence[FittedParameter]): The fitted parameters, model order.
        result (spectrafit_core.FitResult): Core's result.
        warnings (Sequence[EngineWarning]): The mapped warnings of ``result``.
        tied (Collection[str]): The parameters that follow another one (`tied_names`).

    Returns:
        tuple[MissingSigma, ...]: One per parameter without a standard error, model order.
    """
    named = {
        n: _NAMED_REASONS[w.kind]
        for w in warnings
        if w.kind in _NAMED_REASONS
        for n in w.parameters
    }
    reasons: list[MissingSigma] = []
    for parameter in parameters:
        if parameter.engine_sigma is not None:
            continue
        reason: NoSigmaReason
        if not parameter.vary:
            reason = "tied" if parameter.name in tied else "fixed"
        elif result.parameters[parameter.name].at_bound is not None:
            reason = "at_bound"
        elif parameter.name in named:
            reason = named[parameter.name]
        elif result.covariance is None:
            reason = "no_covariance"
        else:
            reason = "not_estimated"
        reasons.append(MissingSigma(name=parameter.name, reason=reason))
    return tuple(reasons)


def derived_reason(reason: StderrReason) -> NoSigmaReason:
    """Name core's reason for a withheld derived standard error in the SpectraFit 2 vocabulary.

    ``no_covariance``, ``at_bound``, ``tied_dependency``, ``near_fold`` and ``fit_failed`` keep
    their names; ``no_free_dependency`` (every parameter the quantity depends on is fixed) is
    ``fixed`` and ``non_finite_variance`` is ``not_estimated``. A reason core adds later fails
    the type check here instead of passing unnamed.

    Args:
        reason (StderrReason): Core's reason.

    Returns:
        NoSigmaReason: The reason a `NoSigma` carries.

    Examples:
        >>> derived_reason("no_free_dependency"), derived_reason("near_fold")
        ('fixed', 'near_fold')
    """
    match reason:
        case "no_covariance" | "at_bound" | "tied_dependency" | "near_fold" | "fit_failed":
            return reason
        case "no_free_dependency":
            return "fixed"
        case "non_finite_variance":
            return "not_estimated"
        case _:
            assert_never(reason)


def _tied_limit(model: FitModel, error: Exception) -> FitError | None:
    """Read core's refusal of a fit that ended with a tied parameter outside its limits.

    Core names the parameter in the fields ``node`` and ``param`` of the error. Its kind stands for
    other refusals too, so the parameter has to be a tied one.

    Args:
        model (FitModel): The fitted model.
        error (Exception): What core raised.

    Returns:
        FitError | None: The refusal in the words of a user; None for any other error.
    """
    if not isinstance(error, spectrafit_core.SpecError) or error.kind != "unsupported_by_solver":
        return None
    named = (
        qualified(component, name)
        for component in model.components
        if component.id == error.node
        for name, _ in component_parameters(component)
        if name == error.param
    )
    found = next(named, None)
    return None if found is None else tied_limit_error(model, found, str(error))


def _not_finite_next(model: FitModel) -> str:
    """Say what helps where the model is not finite at the end of a fit.

    Args:
        model (FitModel): The model with its start values.

    Returns:
        str: The widths that start at 0, where the model divides by 0, but not one that follows
            another by a tie; without one, the advice to bound the parameters.
    """
    tied = {tie_terms(model, tie).target for tie in model.ties}
    starts = {name: spec.value for name, spec in parameter_specs(model) if name not in tied}
    zero = [name for name in nonpositive_widths(model, starts) if starts[name] == 0.0]
    if not zero:
        return "bound the parameters away from where the model is undefined"
    return f"give {', '.join(zero)} a start value above 0"


def derived_entries(result: spectrafit_core.FitResult) -> tuple[EngineDerived, ...]:
    """Map core's derived quantities to typed entries, in core's order.

    Core keys each ``"<node id>.<quantity>"``; the node id is the component id (`to_graph`). A
    standard error core gives without a reason is checked here, never trusted: a missing or
    non-finite one is ``not_estimated``, and one below the smallest normal float (zero, negative
    or subnormal) is ``zero_sigma``, never a `Sigma`.

    A fit without success gives no derived standard error: each is ``fit_failed``. Core itself
    gives them where a spent iteration limit left it at an endpoint it judges stationary. Shown as
    they stand they would carry no mark, in the serialized outcome either, so
    `spectrafit.fitting.run` gets them from a confirming solve.

    Args:
        result (spectrafit_core.FitResult): Core's result.

    Returns:
        tuple[EngineDerived, ...]: One entry per quantity core derived.

    Raises:
        FitError: A key does not name a component and one of ``area``, ``fwhm``, ``height``.
    """
    entries: list[EngineDerived] = []
    for key, quantity in result.derived.items():
        component, _, name = key.rpartition(".")
        kind = _DERIVED_KINDS.get(name)
        if not component or kind is None:
            problem = f"spectrafit-core derived a quantity with an unknown key {key!r}"
            raise FitError(problem, _CORE_CONTRACT_NEXT)
        reason: NoSigmaReason | None = None
        stderr = quantity.stderr
        if quantity.stderr_reason is not None:
            reason = derived_reason(quantity.stderr_reason)
        elif stderr is None or not math.isfinite(stderr):
            reason = "not_estimated"
        elif stderr < sys.float_info.min:
            reason = "zero_sigma"
        elif not result.success:
            reason = "fit_failed"
        entries.append(
            EngineDerived(
                component=component,
                quantity=kind,
                value=quantity.value,
                engine_sigma=None if reason is not None else stderr,
                reason=reason,
            )
        )
    return tuple(entries)


def covariance_dof(result: spectrafit_core.FitResult, n_used: int) -> int | None:
    """Return the degrees of freedom core scaled its covariance with when it had no sigma.

    Core divides the residual sum of squares by ``n_used - held - rank``: the columns of the
    parameters it holds on a bound count, the null directions of the Jacobian do not
    (spectrafit-core ``spectrafit-solver/src/covariance.rs``, ``dof = rows - held_n - rank``,
    clamped at 1 there). Its covariance keeps a finite positive variance exactly for the
    ``rank`` kept directions' parameters, a zero row for a held one and None for a null-space
    one, so ``rank`` is counted from the diagonal and ``held`` from ``at_bound``. The result is
    not clamped; T0 divides by ``n_used - n_varied`` instead (`spectrafit.fitting.derived`).

    Without a covariance nothing was scaled and the rank is unknown, so there is no number to
    state. That is every fit whose end point core does not judge stationary, a fit stopped by
    ``max_iterations`` on its way included.

    Args:
        result (spectrafit_core.FitResult): Core's result.
        n_used (int): The points core fitted.

    Returns:
        int | None: ``n_used - held - rank``; None without a covariance.
    """
    if result.covariance is None:
        return None
    held = sum(p.at_bound is not None for p in result.parameters.values())
    diagonal = [row[i] for i, row in enumerate(result.covariance)]
    rank = sum(1 for v in diagonal if v is not None and math.isfinite(v) and v > 0.0)
    return n_used - held - rank


def withhold_covariance(
    order: Sequence[str], matrix: Sequence[Sequence[float | None]], withheld: Collection[str]
) -> Covariance:
    """Return core's covariance with the row and column of every withheld parameter set to None.

    A parameter whose standard error is withheld (`CoreEngine.solve`) keeps no covariance
    either: None is the form core itself gives a null-space column, so `corr` computes no
    correlation with it.

    Args:
        order (Sequence[str]): Core's ``covariance_param_order``.
        matrix (Sequence[Sequence[float | None]]): Core's covariance, in that order.
        withheld (Collection[str]): The names whose standard error is withheld.

    Returns:
        Covariance: The covariance, unchanged where neither row nor column is withheld.
    """
    gone = [name in withheld for name in order]
    return Covariance(
        names=tuple(order),
        matrix=tuple(
            tuple(None if gone[i] or gone[j] else entry for j, entry in enumerate(row))
            for i, row in enumerate(matrix)
        ),
    )


def image_graph(peaks: Sequence[PeakShape]) -> FitGraph:
    """Give core's graph of a sum of 2-D Gaussians, every parameter free and without bounds.

    Args:
        peaks (Sequence[PeakShape]): The start values.

    Returns:
        FitGraph: One node ``peak<n>`` per peak, n from 0.
    """
    nodes = [
        ModelNodeSpec(
            id=f"peak{number}",
            model_type=ModelType.GAUSSIAN2D,
            parameters={
                name: Parameter(value=value)
                for name, value in zip(_PEAK_NAMES, peak.values(), strict=True)
            },
        )
        for number, peak in enumerate(peaks)
    ]
    return FitGraph(nodes=nodes)


def peak_covariance(
    result: spectrafit_core.FitResult, names: Sequence[str], sign: Vector
) -> tuple[tuple[float, ...], ...] | None:
    """Return core's covariance of an image fit, or None where it cannot be used.

    None if core gives none, calls a parameter unidentified or the covariance ill-conditioned
    (`_NAMED_REASONS`, as `CoreEngine.solve`), or an entry is not finite or a variance not positive.

    Args:
        result (spectrafit_core.FitResult): Core's result.
        names (Sequence[str]): Core's parameter names in the order wanted.
        sign (Vector): -1 for each parameter whose sign was turned, else 1.

    Returns:
        tuple[tuple[float, ...], ...] | None: The covariance in the order of ``names``.
    """
    unsure = any(WARNING_KINDS.get(warning.kind) in _NAMED_REASONS for warning in result.warnings)
    if result.covariance is None or result.covariance_param_order is None or unsure:
        return None
    order = [result.covariance_param_order.index(name) for name in names]
    raw = np.array(result.covariance, dtype=np.float64)[np.ix_(order, order)]
    if not np.isfinite(raw).all() or (np.diag(raw) <= 0.0).any():
        return None
    return tuple(tuple(map(float, row)) for row in raw * np.outer(sign, sign))


class CoreEngine:
    """The spectrafit-core engine for spectra and images; holds no state."""

    @property
    def info(self) -> EngineInfo:
        """Name and installed version of spectrafit-core.

        Returns:
            EngineInfo: ``spectrafit-core`` and its distribution version.
        """
        return EngineInfo(name="spectrafit-core", version=version("spectrafit-core"))

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate the model with core's `evaluate` (never core's Jacobian).

        Args:
            model (FitModel): The model.
            data (FitData): The abscissa.
            values (Mapping[str, float]): A value for every qualified parameter name.

        Returns:
            Vector: The model at ``data.x``.

        Raises:
            FitError: When core refuses the call (its own `SpectraFitError`, or the
                `ValueError` its Rust engine raises).
            QualifiedNameError: If a key of ``values`` is not ``<component id>.<parameter>``;
                core is not called.
            UnknownComponentError: If a key names a component the model does not have.
            UnknownParameterError: If a key names a parameter its component does not have,
                or, for a model with ties, a parameter of the model has no key.
        """  # noqa: DOC502  # the name errors are raised by require_known_names
        # A tied model needs every value: its ties read them before core is called.
        require_known_names(model, values, complete=bool(model.ties))
        # Set the tied values here, so that every value given to core fits the ties.
        given = apply_ties(model, values) if model.ties else dict(values)
        try:
            out = spectrafit_core.evaluate(to_graph(model), given, abscissa_measurement(data))
        except _CORE_ERRORS as error:
            problem = f"spectrafit-core could not evaluate the model: {shorten(describe(error))}"
            raise FitError(problem, _REFUSED_NEXT) from error
        return np.asarray(out, dtype=np.float64)

    def solve(self, request: FitRequest) -> EngineOutcome:
        """Fit with core's `fit` and return core's outcome unchanged but for withheld errors.

        A parameter that a ``parameter_unidentified`` or ``covariance_ill_conditioned``
        warning names has its standard error withheld (None, with the reason in
        ``missing_sigma``): core states that such an error is missing or carries no correct
        digit, so a finite one (a standard error beyond 2**26 times the value) must not pass
        as a sigma into a report, a batch row or a stored result. Its row and column of the
        covariance are withheld the same way (`withhold_covariance`). When such a warning's
        message names no parameter of the model, names a qualified token the model lacks or is
        cut off, every free parameter counts as named (`engine_warnings`): no standard error
        passes on a warning whose names cannot all be read.

        Core is given the unmasked points only; the model is evaluated at every
        point, and the residual sum of squares and the degrees of freedom count the unmasked
        points.

        Args:
            request (FitRequest): Model, data and settings.

        Returns:
            EngineOutcome: Core's verdict, parameters in model order, covariance, core's
                warnings (`engine_warnings`), the reason of each missing standard error
                (`missing_sigma`) and the parameters core puts on a bound.

        Raises:
            FitError: When the model is not finite at core's endpoint, core refuses the
                call (its own `SpectraFitError`, or the `ValueError` its Rust engine raises),
                or core's covariance order repeats a name or names a fixed parameter.
            QualifiedNameError: If a parameter name or covariance name core returns is not
                ``<component id>.<parameter>``.
            UnknownComponentError: If core returns a name whose component the model lacks.
            UnknownParameterError: If core returns a name whose parameter its component
                lacks, or returns no value for a parameter of the model.
        """  # noqa: DOC502  # the name errors are raised by require_known_names
        options = core_options(request.settings)
        try:
            result = spectrafit_core.fit(
                to_graph(request.model), unmasked_measurement(request.data), options
            )
        except _CORE_ERRORS as error:
            refused = _tied_limit(request.model, error)
            if refused is not None:
                raise refused from error
            problem = f"spectrafit-core could not fit the model: {shorten(describe(error))}"
            raise FitError(problem, _REFUSED_NEXT) from error

        def rss_at(values: Mapping[str, float]) -> float:
            return weighted_rss(request.data, self.evaluate(request.model, request.data, values))

        return self._outcome(
            request.model,
            result,
            n_used=len(request.data.x) - len(request.data.masked),
            rss_at=rss_at,
        )

    def solve_image(self, problem: ImageProblem) -> ImageOutcome:
        """Fit 2-D Gaussian peaks with core's `fit` and its kernel `gaussian2d`.

        Core has no bounds on the widths here. The kernel depends on their square only, so a
        negative end point is the same peak, and its magnitude is returned; the row and the column
        of such a width in the covariance change their sign with it. `peak_covariance` says when no
        covariance is passed on.

        Args:
            problem (ImageProblem): Points, weights and start values.

        Returns:
            ImageOutcome: Core's verdict, the peaks and their covariance.

        Raises:
            FitError: When core refuses the call or returns an end point that is no peak.
        """
        try:
            measured = MeasurementData(
                x=np.column_stack([problem.x, problem.y]).tolist(),
                y=problem.values.tolist(),
                sigma=problem.sigma.tolist(),
            )
            result = spectrafit_core.fit(image_graph(problem.peaks), measured)
        except _CORE_ERRORS as error:
            cause = f"spectrafit-core could not fit the image: {shorten(describe(error))}"
            raise FitError(cause, _PEAK_NEXT) from error
        names = [f"peak{n}.{name}" for n in range(len(problem.peaks)) for name in _PEAK_NAMES]
        ends = np.array([result.parameters[name].value for name in names])
        is_width = np.array([".sigma_" in name for name in names])
        if not np.isfinite(ends).all() or (ends[is_width] == 0.0).any():
            cause = "spectrafit-core returned an end point that is no peak"
            raise FitError(cause, _PEAK_NEXT)
        sign = np.where(is_width & (ends < 0.0), -1.0, 1.0)
        shapes = (ends * sign).reshape(-1, len(PEAK_PARAMETERS)).tolist()
        return ImageOutcome(
            engine=self.info,
            success=result.success,
            message=result.message,
            peaks=tuple(
                PeakShape(**dict(zip(PEAK_PARAMETERS, shape, strict=True))) for shape in shapes
            ),
            covariance=peak_covariance(result, names, sign),
        )

    def solve_joint(self, problem: JointProblem) -> JointOutcome:
        """Fit several spectra in one solve with core's joint fit.

        What `solve` says of withheld standard errors, masked points and the verdict holds here
        too. The residual sum of squares is weighted by sigma where the spectra have one, and
        unweighted otherwise, also where core gave each spectrum a scale of its own.

        Args:
            problem (JointProblem): The flat model, the spectra and the settings.

        Returns:
            JointOutcome: Core's outcome in the flat names, and the noise level core estimated
                for each spectrum, None where it estimated none.

        Raises:
            FitError: When core refuses the call, for instance because a spectrum leaves too few
                points to estimate its noise from, or the model is not finite at the endpoint.
        """
        each = problem.noise_model == "scale_per_spectrum"
        options = core_options(problem.settings, "per_dataset" if each else "common")
        measured = [unmasked_measurement(data) for data in problem.datasets]
        try:
            result = spectrafit_core.fit(joint_graph(problem), measured, options)
        except _CORE_ERRORS as error:
            if isinstance(error, spectrafit_core.SpectraFitError) and error.kind in _NO_SCALE:
                reason = describe(error).removeprefix("input error: ").partition(";")[0]
                cause = f"no noise scale for each spectrum: {reason.replace('dataset', 'spectrum')}"
                raise FitError(cause, _NO_SCALE_NEXT) from error
            refused = _tied_limit(problem.model, error)
            if refused is not None:
                raise refused from error
            cause = f"spectrafit-core could not fit the spectra: {shorten(describe(error))}"
            raise FitError(cause, _REFUSED_NEXT) from error

        def rss_at(values: Mapping[str, float]) -> float:
            resolved = apply_ties(problem.model, values)
            return math.fsum(
                weighted_rss(data, self.evaluate_part(problem, place, resolved))
                for place, data in enumerate(problem.datasets)
            )

        used = sum(len(data.x) - len(data.masked) for data in problem.datasets)
        outcome = self._outcome(problem.model, result, n_used=used, rss_at=rss_at)
        levels = tuple(part.noise_scale for part in result.dataset_slices or ())
        return JointOutcome(outcome=outcome, noise_levels=levels or (None,) * len(problem.datasets))

    def evaluate_part(
        self, problem: JointProblem, place: int, resolved: Mapping[str, float]
    ) -> Vector:
        """Evaluate what the model gives for one spectrum of a joint fit.

        Args:
            problem (JointProblem): The joint fit.
            place (int): The spectrum, from 0.
            resolved (Mapping[str, float]): The flat values with the ties applied.

        Returns:
            Vector: The curve at every point of that spectrum.
        """
        part = problem.part(place)
        values = {name: resolved[name] for name in parameter_names(part)}
        return self.evaluate(part, problem.datasets[place], values)

    def _outcome(
        self,
        model: FitModel,
        result: spectrafit_core.FitResult,
        *,
        n_used: int,
        rss_at: Callable[[Mapping[str, float]], float],
    ) -> EngineOutcome:
        """Map core's result to an `EngineOutcome`, for one spectrum and for several.

        Args:
            model (FitModel): The fitted model.
            result (spectrafit_core.FitResult): Core's result.
            n_used (int): The points core fitted.
            rss_at (Callable[[Mapping[str, float]], float]): The residual sum of squares for a
                value of every parameter.

        Returns:
            EngineOutcome: See `solve`.

        Raises:
            FitError: When the model is not finite at the endpoint; and what `solve` names for
                core's parameter and covariance names.
        """
        require_known_names(model, result.parameters, complete=True, side="spectrafit-core")
        specs = parameter_specs(model)
        names = [name for name, _ in specs]
        varied = {name for name, spec in specs if spec.vary}
        warnings = engine_warnings(names, result, varied)
        withheld = {n for w in warnings if w.kind in _NAMED_REASONS for n in w.parameters}
        parameters = tuple(
            FittedParameter(
                name=name,
                value=result.parameters[name].value,
                engine_sigma=None if name in withheld else result.parameters[name].stderr,
                vary=spec.vary,
            )
            for name, spec in specs
        )
        values = {p.name: p.value for p in parameters}
        rss = rss_at(values)
        if not math.isfinite(rss):
            problem = (
                f"spectrafit-core returned an endpoint where the model is not finite "
                f"(core: success={result.success}, {shorten(result.message)})"
            )
            raise FitError(problem, _not_finite_next(model))
        covariance = None
        if result.covariance is not None and result.covariance_param_order is not None:
            _check_covariance_order(model, result.covariance_param_order)
            covariance = withhold_covariance(
                result.covariance_param_order, result.covariance, withheld
            )
        n_varied = sum(spec.vary for _, spec in specs)
        return EngineOutcome(
            engine=self.info,
            success=result.success,
            message=result.message,
            parameters=parameters,
            covariance=covariance,
            rss=rss,
            dof=n_used - n_varied,
            n_iterations=result.n_iter,
            n_evaluations=result.n_func_evals,
            warnings=warnings,
            missing_sigma=missing_sigma(parameters, result, warnings, tied_names(model)),
            at_bound=tuple(
                ActiveBound(name=name, side=side)
                for name in names
                if (side := result.parameters[name].at_bound) is not None
            ),
            derived=derived_entries(result),
            covariance_dof=covariance_dof(result, n_used),
        )
