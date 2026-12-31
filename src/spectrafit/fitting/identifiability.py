r"""The identifiability lint: what the model and the axis say before a fit.

`lint_model` reads a model as its canonical, hashed sf-ir expression, its start values and
bounds and the points of the data axis, never the data values, their sigma or a solver result.
It predicts which parameters the fit is likely to end with strongly correlated, at a bound or
undetermined, and returns each as a typed `IdentifiabilityWarning`. It refuses nothing: a model
it cannot evaluate gives one finding that says so.

The prediction is the linearised covariance of the fit at the start values,
:math:`C = (J^T J)^{-1}`, with :math:`J` the derivative of the expression by every free parameter
at the points of the axis, every point weighted alike. sf-ir differentiates the algebra; a kernel
leaf takes spectrafit-core's analytic Jacobian, or a central difference of core's curve for a
kind core has none for. Ties carry no expression, so their chain
factor, written out per kind of tie, is added here. The covariance is read from the singular
value decomposition of :math:`J` with unit-norm columns, so the units of the parameters do not
matter:

- **undetermined**: parameters that share a direction with a singular value at most `RCOND` of
  the largest, as the axis fixes at most a combination of them; and a parameter in no such
  direction whose own size moves the model by at most `RCOND` of the model. They leave the two
  rules below.
- **correlated**: :math:`|C_{ij}| / \sqrt{C_{ii} C_{jj}}` above `CORRELATION_LIMIT`. Parameters
  linked by such pairs are one finding, which states the strongest pair. It is no warning of
  the fit (`IdentifiabilityLint.warnings`).
- **at a bound**: a start value closer to a bound than `BOUND_REACH` standard errors
  :math:`s \sqrt{C_{ii}}`. The noise :math:`s` is unknown before a fit, so it is taken as the
  height of the model at the start over `NOMINAL_SNR`. A start on the bound itself is always
  a finding, also for a model that is zero at the start and so has no height.

The start values are part of the model the user wrote; a start far from the answer gives a
prediction for the wrong place.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Final, assert_never

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.errors import describe, shorten
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.stable_algebra import gram, thin_svd
from spectrafit.fitting.t0 import RCOND
from spectrafit.fitting.types import FitError, IdentifiabilityWarning
from spectrafit.model.components import (
    AreaRatioTie,
    FitModel,
    LinearTie,
    OffsetTie,
    ParameterSpec,
    RatioTie,
    apply_ties,
    ordered_ties,
    parameter_specs,
    tie_terms,
)
from spectrafit.model.ir.canonical import canonical
from spectrafit.model.ir.components import leaf_component, model_expression
from spectrafit.model.ir.derivative import derivatives
from spectrafit.model.ir.evaluate import KernelPartials, evaluate
from spectrafit.model.ir.hashing import expression_hash
from spectrafit.model.ir.nodes import KERNEL_AXIS, Node, OpNode, ParamNode

METHOD_ID: Final = "identifiability-lint-start-covariance"
"""Identifier of this method."""

CORRELATION_LIMIT: Final = 0.9
"""Predicted |correlation| above which a pair is a finding."""

NOMINAL_SNR: Final = 100.0
"""Height of the model over the noise assumed by the bound rule, as no noise is known yet.

The signal-to-noise ratio of most coverage-gate cases; the true one only scales the distance
at which a bound is called near."""

BOUND_REACH: Final = 2.0
"""Standard errors at `NOMINAL_SNR` within which a bound is near the start value.

Measured on the coverage-gate cases: a start of a well-conditioned case is 5 or more standard
errors from every bound (2.6 for the weak shoulder of G3), an amplitude of the twin peaks of
D1 less than 0.2."""

_STEP: Final = math.pow(float(np.finfo(np.float64).eps), 1.0 / 3.0)
"""Relative step of a central difference."""

_SCALE_FLOOR: Final = 1e-3
"""Floor of the size ``max(|value|, floor)`` a step is relative to; a parameter that starts
below it has no size of its own."""

_NULL_SHARE: Final = 1e-4
"""Upper limit of the cutoff `_null_cutoff` sets on an entry of the null-space projector."""

_COLUMN_ERROR: Final = _STEP**2
"""Relative error of a Jacobian column: that of a central difference, the least exact source."""

type _Values = Mapping[str, float]
"""A value for every parameter of an expression."""


class IdentifiabilityLint(BaseModel):
    """What the lint found for one model.

    Attributes:
        model_hash (str | None): The sf-ir hash of the canonical expression that was read; None
            when the model has no sf-ir form.
        findings (tuple[IdentifiabilityWarning, ...]): The findings: undetermined, correlated,
            then at a bound, each kind in the order of its parameter names.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    findings: tuple[IdentifiabilityWarning, ...] = ()

    @property
    def warnings(self) -> tuple[IdentifiabilityWarning, ...]:
        """Return the findings a fit warns of: every one but a strong correlation.

        Peaks two widths apart or closer correlate strongly in precise fits too, so a correlation
        is no fault of a fit. A fit shows how strongly each parameter depends on the others
        beside its error instead (`spectrafit.fitting.dependency`).

        Returns:
            tuple[IdentifiabilityWarning, ...]: The findings without ``likely_correlated``, in
                order.
        """
        return tuple(found for found in self.findings if found.kind != "likely_correlated")


class _Prediction(BaseModel):
    """The linearised covariance at the start values, for a noise of 1.

    Attributes:
        groups (tuple[tuple[str, ...], ...]): The undetermined groups.
        names (tuple[str, ...]): The determined free parameters, sorted.
        spread (tuple[float, ...]): The standard error of each of them.
        correlation (tuple[tuple[float, ...], ...]): Their correlation matrix.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    groups: tuple[tuple[str, ...], ...]
    names: tuple[str, ...]
    spread: tuple[float, ...]
    correlation: tuple[tuple[float, ...], ...]


def lint_model(model: FitModel, axis: Sequence[float]) -> IdentifiabilityLint:
    """Lint a fit model before it is fitted.

    Args:
        model (FitModel): The model with its start values, bounds and ties.
        axis (Sequence[float]): The points the fit uses, the masked ones left out.

    Returns:
        IdentifiabilityLint: The hash of the model's expression and the findings; components in
            another order give the same.

    Examples:
        >>> from spectrafit.model.components import LinearBackground, ParameterSpec
        >>> p = ParameterSpec(value=1.0)
        >>> model = FitModel(components=(LinearBackground(id="bg", slope=p, intercept=p),))
        >>> lint_model(model, (-1.0, 0.0, 1.0)).findings
        ()
        >>> [f.kind for f in lint_model(model, (9.0, 10.0, 11.0)).findings]
        ['likely_correlated']
    """
    specs = dict(parameter_specs(model))
    try:
        root = model_expression(model)
    except ValueError as error:
        return IdentifiabilityLint(findings=_not_checked(_free(specs), error))
    return _lint(root, specs, axis, model)


def lint_expression(
    root: Node, parameters: Mapping[str, ParameterSpec], axis: Sequence[float]
) -> IdentifiabilityLint:
    """Lint an sf-ir expression, however it was written, before it is fitted.

    Args:
        root (Node): The expression over the axis ``x``, from either door.
        parameters (Mapping[str, ParameterSpec]): Start value, bounds and vary flag of every
            parameter the expression reads, by qualified name.
        axis (Sequence[float]): The points the fit uses.

    Returns:
        IdentifiabilityLint: The hash of the canonical expression and the findings.
    """
    return _lint(root, parameters, axis, None)


def _lint(
    root: Node,
    specs: Mapping[str, ParameterSpec],
    axis: Sequence[float],
    model: FitModel | None,
) -> IdentifiabilityLint:
    """Read the findings off the canonical form of an expression.

    Args:
        root (Node): The expression.
        specs (Mapping[str, ParameterSpec]): The parameters.
        axis (Sequence[float]): The points.
        model (FitModel | None): The model whose ties apply; None for an expression without ties.

    Returns:
        IdentifiabilityLint: The hash and the findings.
    """
    # Sum order changes rounding, so only the canonical form is evaluated.
    form = canonical(root)
    digest = expression_hash(form)
    free = _free(specs)
    if not free:
        return IdentifiabilityLint(model_hash=digest)
    sizes = np.array([abs(specs[name].value) for name in free])
    x = np.asarray(axis, dtype=np.float64)
    try:
        with np.errstate(all="ignore"):
            at_start, jacobian = _linearised(form, specs, x, model)
            weak = _weak(at_start, jacobian, sizes) & ~_confounded(jacobian)
            prediction = _predict(free, jacobian, ~weak)
    except (ValueError, ArithmeticError) as error:
        return IdentifiabilityLint(model_hash=digest, findings=_not_checked(free, error))
    noise = _height(at_start) / NOMINAL_SNR
    findings = (
        *(_undetermined(group, specs, x) for group in prediction.groups),
        *_correlated(prediction),
        *_near_bounds(prediction, specs, noise),
    )
    return IdentifiabilityLint(model_hash=digest, findings=findings)


def _free(specs: Mapping[str, ParameterSpec]) -> tuple[str, ...]:
    """Return the names of the parameters the fit may vary, sorted.

    Args:
        specs (Mapping[str, ParameterSpec]): The parameters.

    Returns:
        tuple[str, ...]: The names with ``vary=True``; sorted, so that the order in which the
            components are written changes no finding.
    """
    return tuple(sorted(name for name, spec in specs.items() if spec.vary))


def _linearised(
    form: Node, specs: Mapping[str, ParameterSpec], x: Vector, model: FitModel | None
) -> tuple[Vector, Vector]:
    """Evaluate an expression and its derivative by every free parameter at the start values.

    The derivative by a parameter is the sum, over the parameters its ties move, of the
    expression's partial derivative times the tie's chain factor. The terms are added exactly, so
    that neither their order nor a cancellation between them changes the derivative.

    Args:
        form (Node): The canonical expression.
        specs (Mapping[str, ParameterSpec]): The parameters.
        x (Vector): The points.
        model (FitModel | None): The model whose ties apply; None for an expression without ties.

    Returns:
        tuple[Vector, Vector]: The values at the points, and the Jacobian, points by free
            parameters in the order of `_free`.

    Raises:
        ValueError: A value or a derivative is not finite.
    """
    from spectrafit.fitting._core import kernel_curves  # noqa: PLC0415  # lazy: the core extension loads only when used

    written = {name: spec.value for name, spec in specs.items()}
    start = written if model is None else apply_ties(model, written)
    chain = {name: _rates(model, start, name) for name in _free(specs)}
    moved = sorted({target for factors in chain.values() for target in factors})
    partials = derivatives(form, moved).partials
    matrices = _kernel_matrices(specs)

    def points(node: Node) -> Vector:
        values = evaluate(
            node, axes={KERNEL_AXIS: x}, values=start, kernels=kernel_curves, partials=matrices
        )
        return np.broadcast_to(values, x.shape)

    at_start = points(form)
    direct = {target: points(partials[target]) for target in moved}
    columns = [
        _exact_sum([factors[target] * direct[target] for target in sorted(factors)])
        for factors in chain.values()
    ]
    jacobian = np.column_stack(columns)
    if not (np.all(np.isfinite(at_start)) and np.all(np.isfinite(jacobian))):
        message = "the model or its derivative is not finite at the start values"
        raise ValueError(message)
    return at_start, jacobian


def _exact_sum(terms: Sequence[Vector]) -> Vector:
    """Add vectors point by point, rounded once.

    Args:
        terms (Sequence[Vector]): The vectors, at least one, all of one length.

    Returns:
        Vector: The correctly rounded sum at each point.

    Raises:
        ValueError: The terms of a point are infinities of both signs.
        OverflowError: A partial sum leaves the floating-point range.
    """  # noqa: DOC502  # raised by math.fsum
    if len(terms) == 1:
        return terms[0]
    return np.array([math.fsum(point) for point in np.column_stack(terms).tolist()])


def _rates(model: FitModel | None, start: _Values, name: str) -> dict[str, float]:
    """Return how fast each parameter follows one free parameter through the ties.

    The derivative of each tie is written out: a difference of tied values would round a small
    move away beside a large offset.

    Args:
        model (FitModel | None): The model whose ties apply; None without ties.
        start (_Values): The start values, ties applied.
        name (str): The free parameter.

    Returns:
        dict[str, float]: The derivative of every parameter that moves; 1 for ``name`` itself.
    """
    rates: dict[str, float] = {name: 1.0}
    if model is None:
        return rates
    for tie in ordered_ties(model):
        terms = tie_terms(model, tie)
        if not any(read in rates for read in terms.reads):
            continue
        read_rates = [rates.get(read, 0.0) for read in terms.reads]
        match tie:
            case OffsetTie():
                rates[terms.target] = read_rates[0]
            case RatioTie():
                rates[terms.target] = tie.factor * read_rates[0]
            case LinearTie():
                rates[terms.target] = math.fsum(
                    term.factor * rate for term, rate in zip(tie.terms, read_rates, strict=True)
                )
            case AreaRatioTie():
                amplitude, source_width, width = (start[read] for read in terms.reads)
                d_amplitude, d_source_width, d_width = read_rates
                product = d_amplitude * source_width + amplitude * d_source_width
                rates[terms.target] = (tie.factor * product - start[terms.target] * d_width) / width
            case _:
                assert_never(tie)
    return {target: rate for target, rate in rates.items() if rate != 0.0}


def _steps(value: float, spec: ParameterSpec) -> tuple[float, float]:
    """Return the two ends of a difference about a value, inside its box.

    Args:
        value (float): The value.
        spec (ParameterSpec): Its bounds.

    Returns:
        tuple[float, float]: One step below and above; one-sided at a bound.
    """
    step = _STEP * max(abs(value), _SCALE_FLOOR)
    lower = value - step if spec.min is None else max(value - step, min(spec.min, value))
    upper = value + step if spec.max is None else min(value + step, max(spec.max, value))
    return lower, upper


def _kernel_matrices(specs: Mapping[str, ParameterSpec]) -> KernelPartials:
    """Give the Jacobian of each kernel leaf, computed once per leaf.

    Args:
        specs (Mapping[str, ParameterSpec]): The bounds a difference stays within.

    Returns:
        KernelPartials: The function `spectrafit.model.ir.evaluate.evaluate` takes; it serves
            one axis and one set of values only.
    """
    known: dict[str, Vector] = {}

    def matrices(leaves: tuple[OpNode, ...], x: Vector, values: _Values) -> dict[str, Vector]:
        for leaf in leaves:
            if leaf.key not in known:
                known[leaf.key] = _kernel_matrix(leaf, x, values, specs)
        return {leaf_component(leaf): known[leaf.key] for leaf in leaves}

    return matrices


def _kernel_matrix(
    leaf: OpNode, x: Vector, values: _Values, specs: Mapping[str, ParameterSpec]
) -> Vector:
    """Return the Jacobian of one kernel leaf: core's analytic one, else differences.

    Args:
        leaf (OpNode): The leaf.
        x (Vector): The points.
        values (_Values): The parameter values.
        specs (Mapping[str, ParameterSpec]): The bounds.

    Returns:
        Vector: Points by parameters, in the leaf's operand order.
    """
    from spectrafit.fitting._core import kernel_curves, kernel_partials  # noqa: PLC0415  # lazy: the core extension loads only when used

    component = leaf_component(leaf)
    try:
        analytic = kernel_partials((leaf,), x, values)[component]
    except FitError:
        analytic = None
    if analytic is not None and np.all(np.isfinite(analytic)):
        return analytic

    def curve(name: str, value: float) -> Vector:
        return kernel_curves((leaf,), x, {**values, name: value})[component]

    columns: list[Vector] = []
    for name in (arg.name for arg in leaf.args if isinstance(arg, ParamNode)):
        lower, upper = _steps(values[name], specs[name])
        columns.append((curve(name, upper) - curve(name, lower)) / (upper - lower))
    return np.column_stack(columns)


def _weak(at_start: Vector, jacobian: Vector, sizes: Vector) -> np.ndarray:
    """Tell which free parameters hardly move the model by their own size.

    The rule compares two heights of the model, so no unit of the axis, the values or a
    parameter changes it. A parameter that starts at exactly 0 has no size to compare.

    Args:
        at_start (Vector): The model at the points.
        jacobian (Vector): Points by free parameters.
        sizes (Vector): The magnitude of each start value.

    Returns:
        np.ndarray: Boolean; True for a column of zeros, and for a parameter whose own size
            moves the model by at most `RCOND` of its largest value.
    """
    largest = np.abs(jacobian).max(axis=0)
    small = largest * sizes <= RCOND * np.abs(at_start).max()
    return (largest == 0.0) | (small & (sizes > 0.0))


def _confounded(jacobian: Vector) -> np.ndarray:
    """Tell which parameters that move the model share an undetermined direction.

    Such a parameter is named with the others of its direction however small its own effect is.

    Args:
        jacobian (Vector): Points by free parameters.

    Returns:
        np.ndarray: Boolean, one entry per column; False for a column of zeros.
    """
    shared = np.zeros(jacobian.shape[1], dtype=np.bool_)
    moving = np.flatnonzero(np.abs(jacobian).max(axis=0) > 0.0)
    if moving.size:
        unit, _ = _unit_columns(jacobian[:, moving])
        _, singular, vt = thin_svd(unit)
        shared[moving] = _null_links(singular, vt).any(axis=1)
    return shared


def _unit_columns(columns: Vector) -> tuple[Vector, Vector]:
    """Scale the columns of a Jacobian to norm 1.

    Fewer points than parameters are filled up with zero rows, so the directions without any
    data show as null directions too.

    Args:
        columns (Vector): Points by parameters, no column all zero.

    Returns:
        tuple[Vector, Vector]: The scaled columns and their norms.

    Raises:
        ValueError: A norm overflows.
    """
    largest = np.abs(columns).max(axis=0)
    norms = largest * np.linalg.norm(columns / largest, axis=0)
    if not np.all(np.isfinite(norms)):
        message = "the derivative at the start values overflows"
        raise ValueError(message)
    missing = max(0, columns.shape[1] - columns.shape[0])
    # Dividing by the norm in one step would lose digits where the norm is subnormal.
    unit = columns / largest / (norms / largest)
    return np.pad(unit, ((0, missing), (0, 0))), norms


def _rank(singular: Vector) -> int:
    """Count the directions the axis determines.

    Args:
        singular (Vector): The singular values of the unit columns, descending.

    Returns:
        int: How many are above `RCOND` of the largest.
    """
    return int(np.count_nonzero(singular > RCOND * singular[0]))


def _null_links(singular: Vector, vt: Vector) -> np.ndarray:
    """Tell which parameters move together along the undetermined directions.

    Args:
        singular (Vector): The singular values, descending.
        vt (Vector): The right singular vectors, one per row.

    Returns:
        np.ndarray: Square and boolean: the entries of the null-space projector above
            `_null_cutoff`.
    """
    rank = _rank(singular)
    return np.abs(gram(vt[rank:], vt[rank:])) > _null_cutoff(singular, rank)


def _null_cutoff(singular: Vector, rank: int) -> float:
    r"""Return the share of a null direction below which a parameter is not part of it.

    Two effects give a parameter outside a direction a share of it: the error of the columns
    (`_COLUMN_ERROR`) over the smallest kept singular value, and a null value :math:`s_0` that
    is small but not zero. A share :math:`v` adds :math:`v^2 / s_0^2` to a variance, which is
    nothing new below :math:`v = s_0 / s_{kept}`.

    Args:
        singular (Vector): The singular values, descending.
        rank (int): How many are kept, at least one.

    Returns:
        float: The larger of the two, at most `_NULL_SHARE`.
    """
    dropped = float(singular[rank]) if rank < singular.size else 0.0
    error = max(_COLUMN_ERROR * float(singular[0]), dropped)
    return min(_NULL_SHARE, error / float(singular[rank - 1]))


def _predict(names: tuple[str, ...], jacobian: Vector, effective: np.ndarray) -> _Prediction:
    """Read the linearised covariance off the Jacobian at the start values.

    Args:
        names (tuple[str, ...]): The free parameters, one per column.
        jacobian (Vector): Points by parameters.
        effective (np.ndarray): Which parameters to read; each other one is a group of its own.

    Returns:
        _Prediction: The undetermined groups and the covariance of the other parameters.

    Raises:
        ValueError: The norm of a column or a standard error overflows (numpy's
            ``LinAlgError`` is a ``ValueError`` too).
    """
    seen = np.flatnonzero(effective)
    unseen = [(names[k],) for k in np.flatnonzero(~effective)]
    if not seen.size:
        return _Prediction(groups=tuple(unseen), names=(), spread=(), correlation=())
    unit, norms = _unit_columns(jacobian[:, seen])
    _, singular, vt = thin_svd(unit)
    rank = _rank(singular)
    shared = _linked(_null_links(singular, vt))
    groups = [tuple(names[seen[k]] for k in group) for group in shared]
    lost = {k for group in shared for k in group}
    known = [k for k in range(seen.size) if k not in lost]
    factor = vt[:rank, known].T / singular[:rank]
    covariance = gram(factor.T, factor.T)
    root = np.sqrt(np.diag(covariance))
    spread = root / norms[known]
    if not np.all(np.isfinite(spread)):
        message = "a standard error predicted at the start values overflows"
        raise ValueError(message)
    return _Prediction(
        groups=tuple(sorted([*unseen, *groups])),
        names=tuple(names[seen[k]] for k in known),
        spread=tuple(spread.tolist()),
        correlation=tuple(tuple(row) for row in (covariance / np.outer(root, root)).tolist()),
    )


def _linked(links: np.ndarray) -> list[list[int]]:
    """Return the groups of indices a symmetric relation connects, directly or through others.

    Args:
        links (np.ndarray): Square and boolean; an index without any link, also not to itself,
            is in no group.

    Returns:
        list[list[int]]: The groups, each ascending, in the order of their first index.
    """
    groups: list[list[int]] = []
    pending = [int(k) for k in np.flatnonzero(links.any(axis=1))]
    while pending:
        group, frontier = {pending[0]}, [pending[0]]
        while frontier:
            fresh = {int(k) for k in np.flatnonzero(links[frontier.pop()])} - group
            group |= fresh
            frontier.extend(fresh)
        groups.append(sorted(group))
        pending = [k for k in pending if k not in group]
    return groups


def _height(values: Vector) -> float:
    """Return the height of the model at the start: its range, or its level when it is flat.

    Args:
        values (Vector): The model at the points.

    Returns:
        float: ``max - min``; the largest magnitude when the model is constant.
    """
    return float(np.ptp(values)) or float(np.abs(values).max())


def _centres_outside(group: tuple[str, ...], specs: Mapping[str, ParameterSpec], x: Vector) -> str:
    """Name the centres of a group that start off the data axis, as after a mix of eV and keV.

    Args:
        group (tuple[str, ...]): The parameters, sorted.
        specs (Mapping[str, ParameterSpec]): The start values.
        x (Vector): The points, at least one.

    Returns:
        str: The end of a sentence; empty if every centre starts on the axis.
    """
    low, high = float(x.min()), float(x.max())
    outside = [
        f"{name} starts at {specs[name].value:.7g}"
        for name in group
        if name.rpartition(".")[2] == "center" and not low <= specs[name].value <= high
    ]
    if not outside:
        return ""
    where = f"outside the data range {low:.7g} to {high:.7g}"
    return f"; {', '.join(outside)}, {where}: check the unit of the axis"


def _undetermined(
    group: tuple[str, ...], specs: Mapping[str, ParameterSpec], x: Vector
) -> IdentifiabilityWarning:
    """Word the finding of one undetermined group.

    Args:
        group (tuple[str, ...]): The parameters, sorted.
        specs (Mapping[str, ParameterSpec]): The start values.
        x (Vector): The points.

    Returns:
        IdentifiabilityWarning: The finding.
    """
    if len(group) == 1:
        reason = (
            f"{group[0]} has no effect on the model over the data axis at the start values, so "
            "the data cannot determine it: fix it, change its start value or extend the axis"
        )
    else:
        reason = (
            f"the data axis determines only a combination of {', '.join(group)} at the start "
            "values, not each of them: fix or tie at least one"
        )
    reason += _centres_outside(group, specs, x)
    return IdentifiabilityWarning(kind="likely_undetermined", parameters=group, message=reason)


def _correlated(prediction: _Prediction) -> list[IdentifiabilityWarning]:
    """Word one finding per group of parameters that strong correlations link.

    Args:
        prediction (_Prediction): The linearised covariance.

    Returns:
        list[IdentifiabilityWarning]: The findings.
    """
    if not prediction.names:
        return []
    r = np.array(prediction.correlation)
    np.fill_diagonal(r, 0.0)
    strong = np.abs(r)
    findings: list[IdentifiabilityWarning] = []
    for group in _linked(strong > CORRELATION_LIMIT):
        inner = strong[np.ix_(group, group)]
        first, second = (group[int(k)] for k in np.unravel_index(inner.argmax(), inner.shape))
        names = prediction.names
        reason = (
            f"{names[first]} and {names[second]} are likely to end strongly correlated "
            f"(r = {r[first, second]:.3f} at the start values, limit {CORRELATION_LIMIT}), so "
            "neither value stands on its own: fix or tie one, or extend the data axis"
        )
        others = [names[k] for k in group if k not in {first, second}]
        if others:
            reason += f"; linked with them: {', '.join(others)}"
        findings.append(
            IdentifiabilityWarning(
                kind="likely_correlated", parameters=tuple(names[k] for k in group), message=reason
            )
        )
    return findings


def _near_bounds(
    prediction: _Prediction, specs: Mapping[str, ParameterSpec], noise: float
) -> list[IdentifiabilityWarning]:
    """Word one finding per parameter that starts on a bound or within reach of it.

    Args:
        prediction (_Prediction): The linearised covariance for a noise of 1.
        specs (Mapping[str, ParameterSpec]): The bounds and start values.
        noise (float): The nominal noise.

    Returns:
        list[IdentifiabilityWarning]: The findings, naming the nearer bound, the lower of two
            equally near.
    """
    findings: list[IdentifiabilityWarning] = []
    for name, spread in zip(prediction.names, prediction.spread, strict=True):
        spec = specs[name]
        bounds = [
            (abs(spec.value - bound), side, bound)
            for side, bound in (("lower", spec.min), ("upper", spec.max))
            if bound is not None
        ]
        if not bounds:
            continue
        distance, side, bound = min(bounds, key=lambda entry: entry[0])
        if distance > 0.0 and distance >= BOUND_REACH * noise * spread:
            continue
        reason = (
            f"Before the fit: {name} starts within {BOUND_REACH:g} standard errors of its {side} "
            f"bound {bound:g} (predicted for an assumed signal-to-noise ratio of {NOMINAL_SNR:g}), "
            "so it is likely to end there: move the bound or the start value, or fix the "
            "parameter. Whether it did end there is told by the warning parameter_at_bound"
        )
        findings.append(
            IdentifiabilityWarning(kind="likely_at_bound", parameters=(name,), message=reason)
        )
    return findings


def _not_checked(
    names: tuple[str, ...], error: ValueError | ArithmeticError
) -> tuple[IdentifiabilityWarning, ...]:
    """Word the finding of a model the lint cannot read; the fit goes on.

    Args:
        names (tuple[str, ...]): The free parameters.
        error (ValueError | ArithmeticError): Why.

    Returns:
        tuple[IdentifiabilityWarning, ...]: One finding; none without a free parameter.
    """
    if not names:
        return ()
    reason = (
        "the parameters were not checked for identifiability before the fit: "
        f"{shorten(describe(error))}"
    )
    return (
        IdentifiabilityWarning(
            kind="identifiability_not_checked", parameters=names, message=reason
        ),
    )
