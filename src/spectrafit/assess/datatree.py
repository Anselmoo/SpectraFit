"""The ArviZ export of an `UncertaintyResult` as an `xarray.DataTree`.

The export carries what the result stores and nothing else: no ``posterior`` group and no
invented draws, because T0 and T1 produce none. ArviZ reads it with ``arviz.from_netcdf`` after
``DataTree.to_netcdf``. The tree has three nodes:

- ``/`` holds the schema of the stored result and the layout version of this export, the
  method, the scaling with its quantile family and degrees of freedom, and the verdict as
  attributes;
- ``/uncertainty`` holds the estimate, the sigma or the reason there is none, the held
  parameters a sigma is conditional on, the interval edges and their bound flags at each level,
  and the covariance, over the dimensions ``parameter``, ``parameter_b`` and ``level``;
- ``/uncertainty_diagnostics`` holds the diagnostics of the method: scalars as attributes, and
  the T0 sandwich covariance or the T1 profile traces, with the rise each reached on either
  side, as variables.

With the annotation log of the result's project the tree has a fourth node,
``/annotation_log``, whose variable ``line`` holds the lines of the log over the dimension
``entry``; joined with line ends they are the log file. Such a tree has layout `LOG_LAYOUT`.

A missing value is NaN (a float variable) or an empty string (a reason); a diagnostic that is
None is left out of the attributes. Names are coordinate values, never dimension or variable
names, because a qualified parameter name need not be a valid netCDF name. ``xarray`` is
imported inside the functions: the unit packages are imported by `registered_steps`, and the
default install has no ``arviz`` extra.
"""

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Final, assert_never

import numpy as np
from numpy.typing import NDArray

from spectrafit.errors import SpectraFitError
from spectrafit.project.annotation_export import log_lines, tell_of_notes
from spectrafit.project.annotations import AnnotationLog
from spectrafit.project.tiers import ModelledResult
from spectrafit.project.uncertainty import (
    GATE_LEVELS,
    BootstrapDiagnostics,
    CorrelatedNoiseDiagnostics,
    Covariance,
    Interval,
    NoCovariance,
    NoSigma,
    ParameterInterval,
    ProfileDiagnostics,
    Sigma,
    T0Diagnostics,
    UncertaintyError,
    UncertaintyResult,
    as_interval_estimate,
)

if TYPE_CHECKING:
    from xarray import Dataset, DataTree

_JOIN: Final = ","
"""Joins the verdict reasons and the name lists of the T0 diagnostics into one attribute."""

DATATREE_LAYOUT: Final = "1"
"""The layout version of this export; raised whenever a node, variable or attribute changes
(every export is versioned)."""

LOG_LAYOUT: Final = "2"
"""The layout version of a tree with the node ``/annotation_log``: layout `DATATREE_LAYOUT` and that
node. A tree without a log keeps `DATATREE_LAYOUT`."""


class ArvizExtraMissingError(SpectraFitError, ImportError):
    """The optional ``arviz`` extra is not installed, so the DataTree export cannot run."""


def _names(result: UncertaintyResult) -> tuple[str, ...]:
    """Return the parameter names in the order of the result.

    Args:
        result (UncertaintyResult): The result.

    Returns:
        tuple[str, ...]: One name per parameter.
    """
    return tuple(parameter.name for parameter in result.parameters)


def _levels(result: UncertaintyResult) -> tuple[float, ...]:
    """Return the levels of the export: the coverage levels and every stored level, ascending.

    Args:
        result (UncertaintyResult): The result.

    Returns:
        tuple[float, ...]: Distinct levels in ascending order.
    """
    stored = {interval.level for parameter in result.parameters for interval in parameter.intervals}
    return tuple(sorted({*GATE_LEVELS, *stored}))


def _from_stored(name: str, estimate: float, interval: Interval) -> ParameterInterval:
    """Return a stored interval as an interval row without a sigma.

    Args:
        name (str): The parameter name.
        estimate (float): The fitted value.
        interval (Interval): The stored interval.

    Returns:
        ParameterInterval: The row; it keeps the bound flags.
    """
    return ParameterInterval(
        name=name,
        estimate=estimate,
        sigma=None,
        lower=interval.lower,
        upper=interval.upper,
        lower_at_bound=interval.lower_at_bound,
        upper_at_bound=interval.upper_at_bound,
    )


def _rows_at(result: UncertaintyResult, level: float) -> dict[str, ParameterInterval]:
    """Return the interval row of each parameter at a level, by name.

    The rows come from `as_interval_estimate`: the stored interval, else the Wald interval of
    a T0 result, else the interpolation on a T1 trace. Where that cannot be derived for the
    result (a parameter with a sigma but neither a stored interval nor a trace), only the
    stored intervals at the level are used and the rest stay empty.

    Args:
        result (UncertaintyResult): The result.
        level (float): The coverage.

    Returns:
        dict[str, ParameterInterval]: Rows of the parameters that have one at the level.
    """
    try:
        estimate = as_interval_estimate(result, level)
    except UncertaintyError:
        return {
            parameter.name: _from_stored(parameter.name, parameter.estimate, interval)
            for parameter in result.parameters
            for interval in parameter.intervals
            if interval.level == level
        }
    return {row.name: row for row in estimate.parameters}


def _edges(
    rows: list[dict[str, ParameterInterval]],
    names: tuple[str, ...],
    read: Callable[[ParameterInterval], float | None],
) -> NDArray[np.float64]:
    """Lay one edge of the interval rows out over ``level`` and ``parameter``.

    Args:
        rows (list[dict[str, ParameterInterval]]): The rows of each level.
        names (tuple[str, ...]): The parameter axis.
        read (Callable[[ParameterInterval], float | None]): Takes the edge from a row.

    Returns:
        NDArray[np.float64]: ``(len(rows), len(names))``; NaN where there is no edge.
    """
    grid = np.full((len(rows), len(names)), math.nan, dtype=np.float64)
    for i, by_name in enumerate(rows):
        for j, name in enumerate(names):
            row = by_name.get(name)
            edge = None if row is None else read(row)
            if edge is not None:
                grid[i, j] = edge
    return grid


def _flags(
    rows: list[dict[str, ParameterInterval]],
    names: tuple[str, ...],
    read: Callable[[ParameterInterval], bool],
) -> NDArray[np.bool_]:
    """Lay one bound flag of the interval rows out over ``level`` and ``parameter``.

    Args:
        rows (list[dict[str, ParameterInterval]]): The rows of each level.
        names (tuple[str, ...]): The parameter axis.
        read (Callable[[ParameterInterval], bool]): Takes the flag from a row.

    Returns:
        NDArray[np.bool_]: ``(len(rows), len(names))``; False where there is no row.
    """
    return np.array(
        [[name in by_name and read(by_name[name]) for name in names] for by_name in rows],
        dtype=np.bool_,
    )


def _matrix(covariance: Covariance, names: tuple[str, ...]) -> NDArray[np.float64]:
    """Lay a covariance out on the parameter axis, NaN where it has no entry.

    Args:
        covariance (Covariance): A covariance of some or all of the parameters.
        names (tuple[str, ...]): The parameter axis.

    Returns:
        NDArray[np.float64]: A square matrix of ``len(names)`` rows.
    """
    position = {name: index for index, name in enumerate(names)}
    matrix = np.full((len(names), len(names)), math.nan, dtype=np.float64)
    for i, row_name in enumerate(covariance.names):
        for j, column_name in enumerate(covariance.names):
            entry = covariance.matrix[i][j]
            if entry is not None:
                matrix[position[row_name], position[column_name]] = entry
    return matrix


def _uncertainty_node(result: UncertaintyResult) -> "Dataset":
    """Build the ``/uncertainty`` node.

    Args:
        result (UncertaintyResult): The result.

    Returns:
        'Dataset': Estimate, sigma, reason, conditional mark (comma-joined), edges, bound flags
            and, if stored, the covariance.
    """
    import xarray as xr  # noqa: PLC0415  # optional extra, see the module docstring

    names = _names(result)
    levels = _levels(result)
    rows = [_rows_at(result, level) for level in levels]
    sigmas = [parameter.sigma for parameter in result.parameters]
    by_parameter = ("parameter",)
    by_level = ("level", "parameter")
    data_vars: dict[str, tuple[tuple[str, ...], NDArray[np.generic]]] = {
        "estimate": (
            by_parameter,
            np.array([p.estimate for p in result.parameters], dtype=np.float64),
        ),
        "sigma": (
            by_parameter,
            np.array([s.value if isinstance(s, Sigma) else math.nan for s in sigmas]),
        ),
        "no_sigma_reason": (
            by_parameter,
            np.array([s.reason if isinstance(s, NoSigma) else "" for s in sigmas], dtype=np.str_),
        ),
        "conditional_on": (
            by_parameter,
            np.array([_JOIN.join(p.conditional_on) for p in result.parameters], dtype=np.str_),
        ),
        "lower": (by_level, _edges(rows, names, lambda row: row.lower)),
        "upper": (by_level, _edges(rows, names, lambda row: row.upper)),
        "lower_at_bound": (by_level, _flags(rows, names, lambda row: row.lower_at_bound)),
        "upper_at_bound": (by_level, _flags(rows, names, lambda row: row.upper_at_bound)),
    }
    coords: dict[str, NDArray[np.generic]] = {
        "parameter": np.array(names, dtype=np.str_),
        "level": np.array(levels, dtype=np.float64),
    }
    if isinstance(result.covariance, Covariance):
        data_vars["covariance"] = (("parameter", "parameter_b"), _matrix(result.covariance, names))
        coords["parameter_b"] = np.array(names, dtype=np.str_)
    return xr.Dataset(data_vars=data_vars, coords=coords)


def _t0_node(result: UncertaintyResult, diagnostics: T0Diagnostics) -> "Dataset":
    """Build the ``/uncertainty_diagnostics`` node of a T0 result.

    Args:
        result (UncertaintyResult): The result.
        diagnostics (T0Diagnostics): Its diagnostics.

    Returns:
        'Dataset': The scalars as attributes; the sandwich covariance as a variable if there is one,
            else the reason as an attribute.
    """
    import xarray as xr  # noqa: PLC0415  # optional extra, see the module docstring

    attrs: dict[str, str | float | int] = {
        "dof": diagnostics.dof,
        "rank": diagnostics.rank,
        "rcond": diagnostics.rcond,
        "condition_limit": diagnostics.condition_limit,
        "column_scaling": diagnostics.column_scaling,
        "sandwich_kind": diagnostics.sandwich_kind,
        "at_bound": _JOIN.join(diagnostics.at_bound),
        "excluded": _JOIN.join(diagnostics.excluded),
    }
    optional = {
        "chi2": diagnostics.chi2,
        "s2": diagnostics.s2,
        "chi2_z": diagnostics.chi2_z,
        "condition_number": diagnostics.condition_number,
    }
    attrs.update({key: value for key, value in optional.items() if value is not None})
    sandwich = diagnostics.sandwich
    if isinstance(sandwich, NoCovariance):
        attrs["sandwich_no_covariance_reason"] = sandwich.reason
        return xr.Dataset(attrs=attrs)
    names = _names(result)
    return xr.Dataset(
        data_vars={"sandwich": (("parameter", "parameter_b"), _matrix(sandwich, names))},
        coords={
            "parameter": np.array(names, dtype=np.str_),
            "parameter_b": np.array(names, dtype=np.str_),
        },
        attrs=attrs,
    )


def _t1_node(diagnostics: ProfileDiagnostics) -> "Dataset":
    """Build the ``/uncertainty_diagnostics`` node of a T1 result.

    Traces differ in length, so they are padded with NaN to the longest one; a stored value is
    always finite, so the padding is unambiguous. ``max_threshold`` is the rise the profiles
    walked towards; ``trace_reach_lower`` and ``trace_reach_upper`` are the largest rise each
    trace reached below and above its minimum, which is less where it stopped early.

    Args:
        diagnostics (ProfileDiagnostics): Its diagnostics.

    Returns:
        'Dataset': The counts and the target threshold as attributes; the traces over ``trace``
            and ``point`` and their reach over ``trace`` as variables, if there are any.
    """
    import xarray as xr  # noqa: PLC0415  # optional extra, see the module docstring

    attrs: dict[str, float | int] = {
        "max_threshold": diagnostics.max_threshold,
        "n_refits": diagnostics.n_refits,
        "n_failed_refits": diagnostics.n_failed_refits,
    }
    traces = diagnostics.traces
    if not traces:
        return xr.Dataset(attrs=attrs)
    width = max(len(trace.values) for trace in traces)
    values = np.full((len(traces), width), math.nan, dtype=np.float64)
    rises = np.full((len(traces), width), math.nan, dtype=np.float64)
    reach = np.zeros((2, len(traces)), dtype=np.float64)
    for i, trace in enumerate(traces):
        values[i, : len(trace.values)] = trace.values
        rises[i, : len(trace.delta_chi2)] = trace.delta_chi2
        minimum = min(range(len(trace.values)), key=lambda k: trace.delta_chi2[k])
        reach[0, i] = max(trace.delta_chi2[: minimum + 1])
        reach[1, i] = max(trace.delta_chi2[minimum:])
    by_point = ("trace", "point")
    return xr.Dataset(
        data_vars={
            "trace_values": (by_point, values),
            "trace_delta_chi2": (by_point, rises),
            "trace_reach_lower": (("trace",), reach[0]),
            "trace_reach_upper": (("trace",), reach[1]),
        },
        coords={"trace": np.array([trace.name for trace in traces], dtype=np.str_)},
        attrs=attrs,
    )


def _correlated_node(diagnostics: CorrelatedNoiseDiagnostics) -> "Dataset":
    """Build the ``/uncertainty_diagnostics`` node of a covariance for correlated noise.

    Args:
        diagnostics (CorrelatedNoiseDiagnostics): Its diagnostics.

    Returns:
        'Dataset': The estimator and the held parameters as attributes; the autocorrelation over
            ``lag``, from 1.
    """
    import xarray as xr  # noqa: PLC0415  # optional extra, see the module docstring

    found = np.array(diagnostics.autocorrelation, dtype=np.float64)
    return xr.Dataset(
        data_vars={"autocorrelation": (("lag",), found)},
        coords={"lag": np.arange(1, found.size + 1)},
        attrs={
            "estimator": diagnostics.estimator,
            "at_bound": _JOIN.join(diagnostics.at_bound),
        },
    )


def _t2b_node(diagnostics: BootstrapDiagnostics) -> "Dataset":
    """Build the ``/uncertainty_diagnostics`` node of a bootstrap result.

    Args:
        diagnostics (BootstrapDiagnostics): Its diagnostics.

    Returns:
        'Dataset': The counts, the seed and the choices as attributes; ``block_length`` only for
            the block bootstrap.
    """
    import xarray as xr  # noqa: PLC0415  # optional extra, see the module docstring

    attrs: dict[str, str | int] = {
        "n_resamples": diagnostics.n_resamples,
        "n_failed_resamples": diagnostics.n_failed_resamples,
        "seed": diagnostics.seed,
        "rescaled": int(diagnostics.rescaled),
        "interval_method": diagnostics.interval_method,
    }
    if diagnostics.block_length is not None:
        attrs["block_length"] = diagnostics.block_length
    return xr.Dataset(attrs=attrs)


def _log_node(lines: tuple[str, ...]) -> "DataTree":
    """Build the ``/annotation_log`` node.

    Args:
        lines (tuple[str, ...]): The lines of the log, at least one.

    Returns:
        'DataTree': The variable ``line`` over ``entry``, as objects: a fixed text width would
            take the room of the longest note for every entry.
    """
    import xarray as xr  # noqa: PLC0415  # optional extra, see the module docstring

    return xr.DataTree(
        dataset=xr.Dataset(data_vars={"line": (("entry",), np.array(lines, dtype=np.object_))})
    )


def to_datatree(
    result: UncertaintyResult, *, annotations: AnnotationLog | None = None
) -> "DataTree":
    """Export an uncertainty result as an ArviZ-readable ``xarray.DataTree``.

    The tree has no ``posterior`` group. Write it with ``DataTree.to_netcdf(path,
    engine="h5netcdf")`` and open it with ``arviz.from_netcdf``. The intervals are at the two
    coverage levels and at every level the result stores; each edge is the stored interval, else the
    Wald interval of a T0 result, else the interpolation on a T1 trace (`as_interval_estimate`),
    and NaN where the result has none. The root attribute ``spectrafit_schema`` names the stored
    schema the result belongs to (``modelled_result/<SchemaVer>``) and ``datatree_layout`` the
    version of this layout. Only a T0 result has a scaling rule, so ``scaling_rule`` is left out
    for the others, and a bootstrap has no quantile family, so ``quantile`` is left out for it.

    Args:
        result (UncertaintyResult): The result.
        annotations (AnnotationLog | None): The annotation log of the project the result comes from;
            a result does not know its project, so without the argument there is no log.

    Returns:
        'DataTree': The root with the attributes ``spectrafit_schema``, ``datatree_layout``,
            ``method``, ``scaling``, ``quantile``, ``dof``, ``verdict_status``,
            ``verdict_reasons`` and ``verdict_passed`` (comma-joined), ``scaling_rule`` for
            T0, and the groups
            ``uncertainty`` and ``uncertainty_diagnostics``, and ``annotation_log`` for a log with
            an entry.

    Raises:
        ArvizExtraMissingError: If ``xarray`` is not installed.
    """
    try:
        import xarray as xr  # noqa: PLC0415  # optional extra, see the module docstring
    except ImportError as error:
        problem = "the ArviZ export needs xarray, which the optional arviz extra provides"
        raise ArvizExtraMissingError(problem, "pip install 'spectrafit[arviz]'") from error
    lines = log_lines(annotations)
    diagnostics = result.diagnostics
    attrs: dict[str, str | int] = {
        "spectrafit_schema": f"{ModelledResult.DOC_TYPE}/{ModelledResult.SCHEMA_VERSION}",
        "datatree_layout": LOG_LAYOUT if lines else DATATREE_LAYOUT,
        "method": result.method,
        "scaling": diagnostics.scaling,
        "dof": diagnostics.dof,
        "verdict_status": result.verdict.status,
        "verdict_reasons": _JOIN.join(result.verdict.reasons),
        "verdict_passed": _JOIN.join(result.verdict.passed),
    }
    if not isinstance(diagnostics, BootstrapDiagnostics):
        attrs["quantile"] = diagnostics.quantile
    match diagnostics:
        case T0Diagnostics():
            attrs["scaling_rule"] = diagnostics.scaling_rule
            node = _t0_node(result, diagnostics)
        case ProfileDiagnostics():
            node = _t1_node(diagnostics)
        case CorrelatedNoiseDiagnostics():
            node = _correlated_node(diagnostics)
        case BootstrapDiagnostics():
            node = _t2b_node(diagnostics)
        case _:
            assert_never(diagnostics)
    children = {
        "uncertainty": xr.DataTree(dataset=_uncertainty_node(result)),
        "uncertainty_diagnostics": xr.DataTree(dataset=node),
    }
    if lines:
        children["annotation_log"] = _log_node(lines)
    tree = xr.DataTree(dataset=xr.Dataset(attrs=attrs), children=children)
    tell_of_notes("\n".join(lines))
    return tree
