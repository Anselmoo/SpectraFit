"""A type-driven walker: every number in a model carries evidence, an exemption or a baseline pair.

On a synthetic project every numeric field of every stored L2/L3 document and of
the rendered report is typed `Sigma` or `NoSigma(reason)`, or of a kind in one declared exempt
registry. `walk` visits a model instance field by field, by its declared fields, into nested
models, tuples, lists and mappings, and gives one `Finding` per numeric leaf (an ``int`` that is
not a ``bool``, a ``float``, a numpy number or a numeric numpy array), named by the class that
declares the field and the field, a `FieldKey`.

A field is classed by its annotation, not only by its value (`_shape`): a field whose annotation
admits a number gets a finding even when its value holds none (None, an empty container, a union
branch without numbers), and a model class its annotation admits but its value does not hold (an
empty tuple of rows, a None, a union branch not taken) is walked by its declared fields, once per
walk, so a bare ``float | None`` left at None is still a violation. An annotation the walker
cannot class is a `TypeError`, never skipped. A leaf is

- ``evidence``: it sits in a `Sigma`, `NoSigma`, `StatedSigma` or `NotGiven`, or it is the
  ``value`` or ``estimate`` of a model whose ``sigma`` field is annotated to hold only those
  types (no None, no bare number);
- ``exempt``: its field is in `EXEMPT`, with one of the `ExemptKind` kinds and a reason;
- ``pair``: its field is in `PAIR_BASELINE`, a value or sigma stored as a bare float beside its
  partner (the stored value/sigma pairs, which go only when these records store a typed `Sigma`);
- ``violation``: anything else, such as a bare float added to a result model.

The registries key a field by the qualified name of its declaring class, `module.QualName`
(`qualified`), so two classes of one name (the batch and the report `ParameterRow`) never share
an entry. The exempt kinds are counts, ids, grid coordinates, physical constants with a source,
a statistic or threshold, and a setting or geometry.
An entry that names no numeric field declared by its class
is stale (`stale_entries`). `PAIR_BASELINE` only shrinks: an entry the walk no longer meets fails
the test until it is removed, and it may hold at most `PAIR_CEILING` entries.
"""

import datetime as dt
import importlib
import types
from collections.abc import Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from enum import Enum
from pathlib import PurePath
from types import MappingProxyType
from typing import Annotated, Final, Literal, TypeAliasType, Union, get_args, get_origin

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.project.uncertainty import NoSigma, Sigma
from spectrafit.report.numbers import NotGiven, StatedSigma

type ExemptKind = Literal[
    "count",
    "identifier",
    "grid_coordinate",
    "physical_constant",
    "statistic_or_threshold",
    "setting_or_geometry",
]
"""Why a number needs no sigma: it is counted, names something, places a point on a grid, is a
constant with a source, describes the fit's statistics or a threshold applied to them, or is a
setting or a drawing's geometry chosen by the user or the code."""

type Verdict = Literal["evidence", "exempt", "pair", "violation"]
"""How the walker classed a numeric leaf."""

type FieldKey = tuple[str, str]
"""A field as the registry names it: the qualified name of the class that declares it, then the
field."""

_EVIDENCE: Final = (Sigma, NoSigma, StatedSigma, NotGiven)
"""The types that are evidence themselves: a sigma with its method, or the reason for none."""

_VALUED: Final = frozenset({"value", "estimate"})
"""Fields whose number is defended by the evidence in the ``sigma`` field of the same model."""


class Exemption(BaseModel):
    """One entry of the exempt registry.

    Attributes:
        kind (ExemptKind): Which exempt kind the field is.
        reason (str): Why the number needs no sigma, in one line.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ExemptKind
    reason: str = Field(min_length=1)


def _entry(kind: ExemptKind, reason: str) -> Exemption:
    """Build a registry entry.

    Args:
        kind (ExemptKind): The kind.
        reason (str): The reason.

    Returns:
        Exemption: The entry.
    """
    return Exemption(kind=kind, reason=reason)


_STAT: Final = "statistic_or_threshold"
_SETTING: Final = "setting_or_geometry"
_DRAWN: Final = "drawn coordinates; the numbers are reported elsewhere"

EXEMPT: Final[Mapping[FieldKey, Exemption]] = MappingProxyType(
    {
        ("spectrafit.project.uncertainty.Covariance", "matrix"): _entry(
            _STAT, "the covariance is the evidence of the parameters"
        ),
        ("spectrafit.project.tiers.LmSettingsRecord", "iteration_limit"): _entry(
            _SETTING, "a solver setting"
        ),
        ("spectrafit.project.tiers.LmSettingsRecord", "convergence_tolerance"): _entry(
            _SETTING, "a solver setting"
        ),
        ("spectrafit.project.tiers.TrfSettingsRecord", "iteration_limit"): _entry(
            _SETTING, "a solver setting"
        ),
        ("spectrafit.project.tiers.TrfSettingsRecord", "convergence_tolerance"): _entry(
            _SETTING, "a solver setting"
        ),
        ("spectrafit.project.uncertainty.T0Diagnostics", "chi2"): _entry(_STAT, "a fit statistic"),
        ("spectrafit.project.uncertainty.T0Diagnostics", "chi2_z"): _entry(
            _STAT, "a fit statistic"
        ),
        ("spectrafit.project.uncertainty.T0Diagnostics", "condition_limit"): _entry(
            _STAT, "a threshold of the T0 check"
        ),
        ("spectrafit.project.uncertainty.T0Diagnostics", "condition_number"): _entry(
            _STAT, "a fit statistic"
        ),
        ("spectrafit.project.uncertainty.T0Diagnostics", "dof"): _entry(
            "count", "degrees of freedom"
        ),
        ("spectrafit.project.uncertainty.T0Diagnostics", "rank"): _entry(
            "count", "the rank of the Jacobian"
        ),
        ("spectrafit.project.uncertainty.T0Diagnostics", "rcond"): _entry(
            _STAT, "a threshold of the rank decision"
        ),
        ("spectrafit.project.uncertainty.T0Diagnostics", "s2"): _entry(_STAT, "a fit statistic"),
        ("spectrafit.report.model.Report", "format_version"): _entry(
            "identifier", "the report layout's version"
        ),
        ("spectrafit.report.model.ParameterRow", "dependency"): _entry(
            _STAT, "a statistic of the covariance behind the errors, with its real digits only"
        ),
        ("spectrafit.report.model.Provenance", "epoch"): _entry(
            "identifier", "the numerics epoch of the result"
        ),
        ("spectrafit.report.model.ValidationStudy", "concentrations"): _entry(
            "grid_coordinate", "the known concentrations of the standards"
        ),
        ("spectrafit.report.model.ValidationStudy", "responses"): _entry(
            _STAT, "the measurements themselves; their scatter gives the sigmas"
        ),
        ("spectrafit.report.model.RecoveryLevel", "concentration"): _entry(
            "grid_coordinate", "the known concentration of a sample"
        ),
        ("spectrafit.report.model.RecoveryLevel", "responses"): _entry(
            _STAT, "the measurements themselves; their scatter gives the sigmas"
        ),
        ("spectrafit.report.model.MethodValidation", "dof"): _entry("count", "degrees of freedom"),
        ("spectrafit.report.model.MethodValidation", "slope_rsd"): _entry(
            _STAT, "the statistic the validity of the LOD sigma is judged by"
        ),
        ("spectrafit.assess.series.quantification.LimitConstants", "alpha"): _entry(
            _STAT, "an error rate"
        ),
        ("spectrafit.assess.series.quantification.LimitConstants", "beta"): _entry(
            _STAT, "an error rate"
        ),
        ("spectrafit.assess.series.quantification.LimitConstants", "k_critical"): _entry(
            _STAT, "a multiplier of the guideline"
        ),
        ("spectrafit.assess.series.quantification.LimitConstants", "k_detection"): _entry(
            _STAT, "a multiplier of the guideline"
        ),
        ("spectrafit.assess.series.quantification.LimitConstants", "k_quantification"): _entry(
            _STAT, "a multiplier of the guideline"
        ),
        ("spectrafit.report.model.FitStatistics", "chi2"): _entry(_STAT, "a fit statistic"),
        ("spectrafit.report.model.FitStatistics", "deviance"): _entry(_STAT, "a fit statistic"),
        ("spectrafit.report.model.FitStatistics", "dof"): _entry("count", "degrees of freedom"),
        ("spectrafit.report.model.FitStatistics", "n_evaluations"): _entry(
            "count", "model evaluations"
        ),
        ("spectrafit.report.model.FitStatistics", "n_iterations"): _entry(
            "count", "solver iterations"
        ),
        ("spectrafit.report.model.FitStatistics", "n_points"): _entry("count", "points used"),
        ("spectrafit.report.model.FitStatistics", "n_varied"): _entry("count", "varied parameters"),
        ("spectrafit.report.model.FitStatistics", "predicted_decrease"): _entry(
            _STAT, "the stationarity statistic"
        ),
        ("spectrafit.report.model.FitStatistics", "reduced_chi2"): _entry(_STAT, "a fit statistic"),
        ("spectrafit.report.model.FitStatistics", "rss"): _entry(_STAT, "a fit statistic"),
        ("spectrafit.report.model.FitStatistics", "tau"): _entry(
            _STAT, "the stationarity threshold"
        ),
        (
            "spectrafit.assess.lenses.residuals.DiagnosticThresholds",
            "autocorrelation_alpha",
        ): _entry(_STAT, "a test level"),
        ("spectrafit.assess.lenses.residuals.DiagnosticThresholds", "max_lags"): _entry(
            _SETTING, "a test setting"
        ),
        ("spectrafit.assess.lenses.residuals.DiagnosticThresholds", "normality_alpha"): _entry(
            _STAT, "a test level"
        ),
        ("spectrafit.assess.lenses.residuals.JarqueBera", "excess_kurtosis"): _entry(
            _STAT, "a test statistic"
        ),
        ("spectrafit.assess.lenses.residuals.JarqueBera", "p_value"): _entry(
            _STAT, "a test statistic"
        ),
        ("spectrafit.assess.lenses.residuals.JarqueBera", "skewness"): _entry(
            _STAT, "a test statistic"
        ),
        ("spectrafit.assess.lenses.residuals.JarqueBera", "statistic"): _entry(
            _STAT, "a test statistic"
        ),
        ("spectrafit.fitting.autocorrelation.LjungBox", "lag1"): _entry(_STAT, "a test statistic"),
        ("spectrafit.fitting.autocorrelation.LjungBox", "lags"): _entry("count", "lags tested"),
        ("spectrafit.fitting.autocorrelation.LjungBox", "p_value"): _entry(
            _STAT, "a test statistic"
        ),
        ("spectrafit.fitting.autocorrelation.LjungBox", "statistic"): _entry(
            _STAT, "a test statistic"
        ),
        ("spectrafit.assess.lenses.residuals.QQPair", "sample"): _entry(
            _STAT, "a residual quantile"
        ),
        ("spectrafit.assess.lenses.residuals.QQPair", "theoretical"): _entry(
            "grid_coordinate", "a normal quantile"
        ),
        ("spectrafit.assess.lenses.residuals.ResidualDiagnostics", "n_points"): _entry(
            "count", "residuals tested"
        ),
        ("spectrafit.assess.lenses.residuals.ResidualDiagnostics", "qq_max_deviation"): _entry(
            _STAT, "a test statistic"
        ),
        ("spectrafit.assess.lenses.filter_response.FilterResponse", "cycles_per_sample"): _entry(
            "grid_coordinate", "the frequency grid"
        ),
        ("spectrafit.assess.lenses.filter_response.FilterResponse", "frequency"): _entry(
            "grid_coordinate", "the frequency grid"
        ),
        ("spectrafit.assess.lenses.filter_response.FilterResponse", "magnitude"): _entry(
            _SETTING, "the exact response of the declared filter"
        ),
        ("spectrafit.assess.lenses.filter_response.FilterResponse", "position"): _entry(
            "identifier", "the step's place in the recipe"
        ),
        ("spectrafit.assess.lenses.filter_response.FilterResponse", "step"): _entry(
            "grid_coordinate", "the axis step of the filtered signal"
        ),
        ("spectrafit.assess.lenses.filter_response.FirResponse", "b"): _entry(
            _SETTING, "the coefficients of the declared filter"
        ),
        ("spectrafit.show.spec.AxisBreak", "hi"): _entry(_SETTING, "an end of an axis break"),
        ("spectrafit.show.spec.AxisBreak", "lo"): _entry(_SETTING, "an end of an axis break"),
        ("spectrafit.show.spec.AxisSpec", "hi"): _entry(_SETTING, "an axis limit of a figure"),
        ("spectrafit.show.spec.AxisSpec", "lo"): _entry(_SETTING, "an axis limit of a figure"),
        ("spectrafit.show.spec.AxisSpec", "ticks"): _entry(_SETTING, "tick positions of a figure"),
        ("spectrafit.show.spec.FigureSpec", "cols"): _entry(_SETTING, "the panel grid of a figure"),
        ("spectrafit.show.spec.FigureSpec", "dpi"): _entry(_SETTING, "a figure setting"),
        ("spectrafit.show.spec.FigureSpec", "font_size_pt"): _entry(_SETTING, "a figure setting"),
        ("spectrafit.show.spec.FigureSpec", "height_mm"): _entry(_SETTING, "a figure setting"),
        ("spectrafit.show.spec.FigureSpec", "line_width_pt"): _entry(_SETTING, "a figure setting"),
        ("spectrafit.show.spec.FigureSpec", "row_ratios"): _entry(
            _SETTING, "the panel grid of a figure"
        ),
        ("spectrafit.show.spec.FigureSpec", "rows"): _entry(_SETTING, "the panel grid of a figure"),
        ("spectrafit.show.spec.FigureSpec", "width_mm"): _entry(_SETTING, "a figure setting"),
        ("spectrafit.show.spec.Panel", "col"): _entry(_SETTING, "a panel's place in the grid"),
        ("spectrafit.show.spec.Panel", "row"): _entry(_SETTING, "a panel's place in the grid"),
        ("spectrafit.show.spec.Line", "offset"): _entry(_SETTING, "a drawing offset"),
        ("spectrafit.show.spec.Line", "scale"): _entry(_SETTING, "a drawing scale"),
        ("spectrafit.show.spec.Line", "x"): _entry("grid_coordinate", "the axis of a drawn curve"),
        ("spectrafit.show.spec.Line", "y"): _entry(
            _SETTING, "drawn coordinates; the numbers are reported elsewhere"
        ),
        ("spectrafit.show.spec.Points", "offset"): _entry(_SETTING, "a drawing offset"),
        ("spectrafit.show.spec.Points", "scale"): _entry(_SETTING, "a drawing scale"),
        ("spectrafit.show.spec.Points", "size"): _entry(_SETTING, "a marker size"),
        ("spectrafit.show.spec.Points", "x"): _entry("grid_coordinate", "the axis of drawn points"),
        ("spectrafit.show.spec.Points", "y"): _entry(
            _SETTING, "drawn coordinates; the numbers are reported elsewhere"
        ),
        ("spectrafit.show.spec.Rule", "value"): _entry(
            _SETTING, "the position of a reference line"
        ),
        ("spectrafit.assess.audit.MethodBreak", "position"): _entry(
            "identifier", "the break's place among the audited runs"
        ),
        ("spectrafit.assess.lenses.filter_response.IirResponse", "a"): _entry(
            _SETTING, "the coefficients of the declared filter"
        ),
        ("spectrafit.assess.lenses.filter_response.IirResponse", "b"): _entry(
            _SETTING, "the coefficients of the declared filter"
        ),
        ("spectrafit.assess.lenses.filter_response.SosResponse", "sections"): _entry(
            _SETTING, "the coefficients of the declared filter"
        ),
        ("spectrafit.fitting.types.RobustError", "value"): _entry(
            _STAT, "a robust standard error is itself the evidence of the parameter beside it"
        ),
        ("spectrafit.fitting.types.ConfirmingSolve", "max_shift"): _entry(
            _STAT, "a statistic of the confirming solve"
        ),
        ("spectrafit.fitting.types.ConfirmingSolve", "max_sigma_deviation"): _entry(
            _STAT, "a statistic of the confirming solve"
        ),
        ("spectrafit.project.uncertainty.Interval", "level"): _entry(
            _SETTING, "the confidence level asked for"
        ),
        ("spectrafit.project.uncertainty.Interval", "lower"): _entry(
            _STAT, "the interval is the evidence of the parameter"
        ),
        ("spectrafit.project.uncertainty.Interval", "upper"): _entry(
            _STAT, "the interval is the evidence of the parameter"
        ),
        ("spectrafit.project.uncertainty.ProfileDiagnostics", "dof"): _entry(
            "count", "degrees of freedom"
        ),
        ("spectrafit.project.uncertainty.ProfileDiagnostics", "max_threshold"): _entry(
            _STAT, "the threshold the profiles walked towards"
        ),
        ("spectrafit.project.uncertainty.ProfileDiagnostics", "n_failed_refits"): _entry(
            "count", "refits that failed"
        ),
        ("spectrafit.project.uncertainty.ProfileDiagnostics", "n_refits"): _entry(
            "count", "refits made"
        ),
        ("spectrafit.project.uncertainty.ProfileTrace", "delta_chi2"): _entry(
            _STAT, "the profile statistic"
        ),
        ("spectrafit.project.uncertainty.ComponentDrop", "dchi2"): _entry(
            _STAT, "the drop-one test statistic"
        ),
        ("spectrafit.project.uncertainty.ProfileTrace", "values"): _entry(
            "grid_coordinate", "the parameter grid of the profile"
        ),
        ("spectrafit.project.tiers.ModelledResult", "deviance"): _entry(_STAT, "a fit statistic"),
        ("spectrafit.project.tiers.JointSpectrum", "rss"): _entry(_STAT, "a fit statistic"),
        ("spectrafit.project.tiers.JointSpectrum", "noise_level"): _entry(
            _STAT, "the residual scatter of one spectrum, as s2"
        ),
        ("spectrafit.project.tiers.JointSpectrum", "spare_points"): _entry(
            "count", "points left to estimate the noise"
        ),
        ("spectrafit.project.tiers.CurveBand", "level"): _entry(
            _SETTING, "the confidence level asked for"
        ),
        ("spectrafit.project.tiers.CurveBand", "axis"): _entry(
            "grid_coordinate", "the axis of the band"
        ),
        ("spectrafit.project.tiers.CurveBand", "lower"): _entry(
            _STAT, "the band is the evidence of the curve"
        ),
        ("spectrafit.project.tiers.CurveBand", "upper"): _entry(
            _STAT, "the band is the evidence of the curve"
        ),
        ("spectrafit.project.uncertainty.OpenInterval", "level"): _entry(
            _SETTING, "the confidence level asked for"
        ),
        ("spectrafit.project.uncertainty.OpenInterval", "lower"): _entry(
            _STAT, "the interval is the evidence of the parameter"
        ),
        ("spectrafit.project.uncertainty.OpenInterval", "upper"): _entry(
            _STAT, "the interval is the evidence of the parameter"
        ),
        ("spectrafit.project.uncertainty.CorrelatedNoiseDiagnostics", "dof"): _entry(
            "count", "degrees of freedom"
        ),
        ("spectrafit.project.uncertainty.CorrelatedNoiseDiagnostics", "autocorrelation"): _entry(
            _STAT, "a statistic of the residuals"
        ),
        ("spectrafit.project.uncertainty.BootstrapDiagnostics", "dof"): _entry(
            "count", "degrees of freedom"
        ),
        ("spectrafit.project.uncertainty.BootstrapDiagnostics", "n_resamples"): _entry(
            "count", "resamples drawn"
        ),
        ("spectrafit.project.uncertainty.BootstrapDiagnostics", "n_failed_resamples"): _entry(
            "count", "resamples left out"
        ),
        ("spectrafit.project.uncertainty.BootstrapDiagnostics", "seed"): _entry(
            "identifier", "names the resamples"
        ),
        ("spectrafit.project.uncertainty.BootstrapDiagnostics", "block_length"): _entry(
            _SETTING, "a setting of the block bootstrap"
        ),
        ("spectrafit.show.spec.Affine", "offset"): _entry(_SETTING, "a secondary-axis transform"),
        ("spectrafit.show.spec.Affine", "scale"): _entry(_SETTING, "a secondary-axis transform"),
        ("spectrafit.show.spec.Band", "alpha"): _entry(_SETTING, "a drawing opacity"),
        ("spectrafit.show.spec.Band", "x"): _entry("grid_coordinate", "the axis of a drawn band"),
        ("spectrafit.show.spec.Band", "y_high"): _entry(_SETTING, _DRAWN),
        ("spectrafit.show.spec.Band", "y_low"): _entry(_SETTING, _DRAWN),
        ("spectrafit.show.spec.Line", "n_source"): _entry("count", "points before decimation"),
        ("spectrafit.show.spec.Path", "x"): _entry(_SETTING, _DRAWN),
        ("spectrafit.show.spec.Path", "y"): _entry(_SETTING, _DRAWN),
        ("spectrafit.show.spec.Points", "x_err"): _entry(_SETTING, _DRAWN),
        ("spectrafit.show.spec.Points", "y_err"): _entry(_SETTING, _DRAWN),
        ("spectrafit.show.spec.Raster", "values"): _entry(_SETTING, _DRAWN),
        ("spectrafit.show.spec.Raster", "vmax"): _entry(_SETTING, "a colour-scale limit"),
        ("spectrafit.show.spec.Raster", "vmin"): _entry(_SETTING, "a colour-scale limit"),
        ("spectrafit.show.spec.Raster", "x0"): _entry(_SETTING, "a raster's extent"),
        ("spectrafit.show.spec.Raster", "x1"): _entry(_SETTING, "a raster's extent"),
        ("spectrafit.show.spec.Raster", "y0"): _entry(_SETTING, "a raster's extent"),
        ("spectrafit.show.spec.Raster", "y1"): _entry(_SETTING, "a raster's extent"),
        ("spectrafit.show.spec.Reciprocal", "scale"): _entry(
            _SETTING, "a secondary-axis transform"
        ),
        ("spectrafit.show.spec.Rect", "alpha"): _entry(_SETTING, "a drawing opacity"),
        ("spectrafit.show.spec.Rect", "x0"): _entry(_SETTING, "a drawn rectangle"),
        ("spectrafit.show.spec.Rect", "x1"): _entry(_SETTING, "a drawn rectangle"),
        ("spectrafit.show.spec.Rect", "y0"): _entry(_SETTING, "a drawn rectangle"),
        ("spectrafit.show.spec.Rect", "y1"): _entry(_SETTING, "a drawn rectangle"),
        ("spectrafit.show.spec.SecondaryAxis", "ticks"): _entry(
            _SETTING, "tick positions of a figure"
        ),
        ("spectrafit.show.spec.Text", "x"): _entry(_SETTING, "a label's position"),
        ("spectrafit.show.spec.Text", "y"): _entry(_SETTING, "a label's position"),
    }
)
"""The exempt registry: one entry per `FieldKey` that needs no sigma, with its kind."""

PAIR_BASELINE: Final[frozenset[FieldKey]] = frozenset(
    {
        ("spectrafit.project.conditions.Condition", "sigma"),
        ("spectrafit.project.conditions.Condition", "value"),
        ("spectrafit.project.tiers.ParameterValue", "sigma"),
        ("spectrafit.project.tiers.ParameterValue", "value"),
        ("spectrafit.project.tiers.ResultRow", "sigma"),
        ("spectrafit.project.tiers.ResultRow", "value"),
        ("spectrafit.report.model.ParameterRow", "sigma"),
        ("spectrafit.report.model.ParameterRow", "value"),
        ("spectrafit.report.model.ConditionRow", "sigma"),
        ("spectrafit.report.model.ConditionRow", "value"),
    }
)
"""Value/sigma pairs stored or reported as bare floats; shrink-only (see the module text)."""

PAIR_CEILING: Final = 10
"""The most entries `PAIR_BASELINE` may hold; lower it with every removal, never raise it."""


class Finding(BaseModel):
    """One numeric leaf and how the walker classed it.

    Attributes:
        owner (str): The qualified name of the class that declares the field.
        name (str): The field.
        path (str): Where in the walked model, such as ``parameters[0].value``; a class walked
            by annotation shows as ``rows<Row>.value``.
        verdict (Verdict): ``evidence``, ``exempt``, ``pair`` or ``violation``.
        kind (ExemptKind | None): The exempt kind; set exactly for ``exempt``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    owner: str
    name: str
    path: str
    verdict: Verdict
    kind: ExemptKind | None = None

    @property
    def key(self) -> FieldKey:
        """Give the field as the registry names it.

        Returns:
            FieldKey: ``(owner, name)``.
        """
        return (self.owner, self.name)


class _Shape(BaseModel):
    """What an annotation admits, as far as the walker cares.

    Attributes:
        numeric (bool): A number can sit directly in the field, or in a container in it.
        none (bool): None is admitted.
        models (tuple[type[BaseModel], ...]): The model classes it admits, in annotation order.
    """

    model_config = ConfigDict(frozen=True)

    numeric: bool = False
    none: bool = False
    models: tuple[type[BaseModel], ...] = ()


_CONTAINERS: Final = (tuple, list, set, frozenset, Sequence, AbstractSet)
"""Origins whose arguments are the items' annotations."""

_MAPPINGS: Final = (dict, Mapping)
"""Origins whose second argument is the values' annotation; keys are never walked."""

_TEXT_LIKE: Final = (str, bytes, Enum, dt.date, dt.datetime, dt.time, PurePath)
"""Leaf classes that are no number."""


def _merged(shapes: Sequence[_Shape]) -> _Shape:
    """Merge the shapes of the arms of a union or the items of a container.

    Args:
        shapes (Sequence[_Shape]): The parts.

    Returns:
        _Shape: Numeric or optional when one part is; the model classes of all, once each.
    """
    models: list[type[BaseModel]] = []
    for shape in shapes:
        models.extend(model for model in shape.models if model not in models)
    return _Shape(
        numeric=any(shape.numeric for shape in shapes),
        none=any(shape.none for shape in shapes),
        models=tuple(models),
    )


def _class_shape(annotation: type, where: str) -> _Shape:
    """Give the shape of a plain class annotation.

    Args:
        annotation (type): The class.
        where (str): ``Class.field`` for the error message.

    Returns:
        _Shape: A model, a number, or nothing the walker classes.

    Raises:
        TypeError: The class is none the walker knows.
    """
    if issubclass(annotation, BaseModel):
        return _Shape(models=(annotation,))
    if annotation is types.NoneType:
        return _Shape(none=True)
    if issubclass(annotation, bool | np.bool_):
        return _Shape()
    if issubclass(annotation, int | float | np.number | np.ndarray):
        return _Shape(numeric=True)
    if issubclass(annotation, _TEXT_LIKE):
        return _Shape()
    message = f"{where}: the walker cannot class the annotation {annotation!r}"
    raise TypeError(message)


def _unwrapped(annotation: object) -> object:
    """Strip aliases (`type X = ...`, also with arguments) and `Annotated` from an annotation.

    Args:
        annotation (object): An annotation.

    Returns:
        object: The annotation below every alias and `Annotated`.
    """
    while True:
        origin = get_origin(annotation)
        if isinstance(annotation, TypeAliasType):
            annotation = annotation.__value__
        elif isinstance(origin, TypeAliasType):
            annotation = origin.__value__
        elif origin is Annotated:
            annotation = get_args(annotation)[0]
        else:
            return annotation


def _literal_shape(arguments: tuple[object, ...]) -> _Shape:
    """Give the shape of a `Literal`: numeric when one of its values is a number.

    Args:
        arguments (tuple[object, ...]): The literal values.

    Returns:
        _Shape: The shape.
    """
    numeric = any(
        isinstance(item, int | float) and not isinstance(item, bool) for item in arguments
    )
    return _Shape(numeric=numeric, none=None in arguments)


def _shape(annotation: object, where: str) -> _Shape:
    """Give what an annotation admits: numbers, None and which model classes.

    Aliases (`type X = ...`), `Annotated`, unions, `Literal`, containers, mappings (their
    values), numpy arrays and plain classes are read; anything else is a `TypeError`, so a new
    annotation form cannot hide a number from the walker.

    Args:
        annotation (object): A field's annotation as pydantic holds it.
        where (str): ``Class.field`` for the error message.

    Returns:
        _Shape: The shape.

    Raises:
        TypeError: The annotation has a form or a class the walker does not know.
    """
    bare = _unwrapped(annotation)
    origin = get_origin(bare)
    arguments = get_args(bare)
    if bare is None:
        found = _Shape(none=True)
    elif origin is Literal:
        found = _literal_shape(arguments)
    elif origin in (Union, types.UnionType) or origin in _CONTAINERS:
        found = _merged([_shape(item, where) for item in arguments if item is not Ellipsis])
    elif origin in _MAPPINGS:
        found = _shape(arguments[1], where)
    elif origin is np.ndarray:
        found = _Shape(numeric=True)
    elif isinstance(bare, type):
        found = _class_shape(bare, where)
    else:
        message = f"{where}: the walker cannot class the annotation {bare!r}"
        raise TypeError(message)
    return found


def qualified(cls: type) -> str:
    """Name a class as the registries key it.

    Args:
        cls (type): The class.

    Returns:
        str: ``module.QualName``, e.g. ``spectrafit.report.model.ParameterRow``.
    """
    return f"{cls.__module__}.{cls.__qualname__}"


def _owner(model: type[BaseModel], name: str) -> type[BaseModel]:
    """Give the class that declares a field, so an inherited field keeps its registry key.

    Args:
        model (type[BaseModel]): The class of the instance walked.
        name (str): The field.

    Returns:
        type[BaseModel]: The most basic model class in the MRO that has the field.
    """
    for cls in reversed(model.__mro__):
        if issubclass(cls, BaseModel) and name in cls.model_fields:
            return cls
    return model


def _field_shape(cls: type[BaseModel], name: str) -> _Shape:
    """Give the shape of one declared field.

    Args:
        cls (type[BaseModel]): The class.
        name (str): A field of it.

    Returns:
        _Shape: The shape of the field's annotation.
    """
    return _shape(cls.model_fields[name].annotation, f"{qualified(cls)}.{name}")


def _backed(cls: type[BaseModel]) -> bool:
    """Tell whether a class's ``sigma`` field is annotated to hold only evidence.

    Args:
        cls (type[BaseModel]): The class.

    Returns:
        bool: True when ``sigma`` admits model classes only, each an evidence type, and neither
            None nor a bare number; then ``value`` and ``estimate`` are defended.
    """
    if "sigma" not in cls.model_fields:
        return False
    shape = _field_shape(cls, "sigma")
    evidence = all(issubclass(model, _EVIDENCE) for model in shape.models)
    return bool(shape.models) and evidence and not shape.numeric and not shape.none


def _is_number(value: object) -> bool:
    """Tell whether a value is a numeric leaf.

    Args:
        value (object): The value.

    Returns:
        bool: True for an ``int`` (not a ``bool``), a ``float``, a numpy number, or a numpy
            array of integers or floats.
    """
    if isinstance(value, bool | np.bool_):
        return False
    if isinstance(value, np.ndarray):
        return value.dtype.kind in "iuf"
    return isinstance(value, int | float | np.integer | np.floating)


def _classed(key: FieldKey, path: str, *, defended: bool) -> Finding:
    """Class one numeric leaf.

    Args:
        key (FieldKey): The field it belongs to.
        path (str): Where it sits.
        defended (bool): Whether evidence of its own model defends it.

    Returns:
        Finding: The leaf with its verdict.
    """
    owner, name = key
    if defended:
        return Finding(owner=owner, name=name, path=path, verdict="evidence")
    exemption = EXEMPT.get(key)
    if exemption is not None:
        return Finding(owner=owner, name=name, path=path, verdict="exempt", kind=exemption.kind)
    verdict: Verdict = "pair" if key in PAIR_BASELINE else "violation"
    return Finding(owner=owner, name=name, path=path, verdict=verdict)


class _Walk(BaseModel):
    """The state of one `walk`: the model classes already walked by annotation.

    Attributes:
        by_class (set[type[BaseModel]]): Classes walked by their declared fields, without an
            instance; each is walked once per `walk`.
    """

    by_class: set[type[BaseModel]] = Field(default_factory=set)


def _models_in(value: object) -> Iterator[BaseModel]:
    """Yield the model instances directly in a value or its containers, not inside models.

    Args:
        value (object): A field's value.

    Yields:
        BaseModel: Each instance.
    """
    if isinstance(value, BaseModel):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _models_in(item)
    elif isinstance(value, tuple | list | frozenset | set):
        for item in value:
            yield from _models_in(item)


def _visit(
    value: object, key: FieldKey, path: str, state: _Walk, *, defended: bool
) -> Iterator[Finding]:
    """Walk one value below a field.

    Args:
        value (object): The value.
        key (FieldKey): The field it belongs to.
        path (str): Where it sits.
        state (_Walk): The state of the walk.
        defended (bool): Whether evidence of the enclosing model defends its numbers.

    Yields:
        Finding: One per numeric leaf.
    """
    if isinstance(value, BaseModel):
        yield from _model(value, path, state)
    elif _is_number(value):
        yield _classed(key, path, defended=defended)
    elif isinstance(value, Mapping):
        for entry, item in value.items():
            yield from _visit(item, key, f"{path}[{entry!r}]", state, defended=defended)
    elif isinstance(value, tuple | list | frozenset | set):
        for position, item in enumerate(value):
            yield from _visit(item, key, f"{path}[{position}]", state, defended=defended)


def _field(model: BaseModel, name: str, path: str, state: _Walk) -> Iterator[Finding]:
    """Walk one declared field of an instance, by its value and by its annotation.

    The value gives a finding per number it holds. When the annotation admits a number and the
    value holds none, the field still gets one finding at its path. Every model class the
    annotation admits but the value does not hold is walked by its declared fields.

    Args:
        model (BaseModel): The instance.
        name (str): The field.
        path (str): Where the field sits.
        state (_Walk): The state of the walk.

    Yields:
        Finding: One per numeric leaf, and one for a numeric field without a number.
    """
    cls = type(model)
    owner = _owner(cls, name)
    key = (qualified(owner), name)
    defended = isinstance(model, _EVIDENCE) or (name in _VALUED and _backed(cls))
    value = getattr(model, name)
    found = list(_visit(value, key, path, state, defended=defended))
    yield from found
    shape = _field_shape(owner, name)
    if shape.numeric and not any(f.key == key and f.path.startswith(path) for f in found):
        yield _classed(key, path, defended=defended)
    held = {type(instance) for instance in _models_in(value)}
    for unheld in shape.models:
        if unheld not in held:
            yield from _by_class(unheld, f"{path}<{unheld.__name__}>", state)


def _by_class(cls: type[BaseModel], path: str, state: _Walk) -> Iterator[Finding]:
    """Walk a model class without an instance: one finding per field that admits a number.

    Args:
        cls (type[BaseModel]): The class.
        path (str): Where an instance would sit, e.g. ``rows<Row>``.
        state (_Walk): The state of the walk; a class already walked this way is skipped.

    Yields:
        Finding: One per numeric field, then those of the model classes its fields admit.
    """
    if cls in state.by_class:
        return
    state.by_class.add(cls)
    evidence = issubclass(cls, _EVIDENCE)
    for name in cls.model_fields:
        owner = _owner(cls, name)
        shape = _field_shape(owner, name)
        defended = evidence or (name in _VALUED and _backed(cls))
        if shape.numeric:
            yield _classed((qualified(owner), name), f"{path}.{name}", defended=defended)
        for model in shape.models:
            yield from _by_class(model, f"{path}.{name}<{model.__name__}>", state)


def _model(model: BaseModel, path: str, state: _Walk) -> Iterator[Finding]:
    """Walk the declared fields of one model instance.

    Args:
        model (BaseModel): The model.
        path (str): Where it sits; empty at the root.
        state (_Walk): The state of the walk.

    Yields:
        Finding: One per numeric leaf; every leaf of an evidence type is ``evidence``.
    """
    for name in type(model).model_fields:
        yield from _field(model, name, f"{path}.{name}" if path else name, state)


def walk(model: BaseModel) -> tuple[Finding, ...]:
    """Class every numeric field and leaf of a model instance.

    Args:
        model (BaseModel): A stored document, a report, or any model.

    Returns:
        tuple[Finding, ...]: One per numeric leaf, and one per numeric field that holds no
        number, in field order. A field whose annotation the walker cannot class raises the
        `TypeError` of `_shape`.
    """
    return tuple(_model(model, "", _Walk()))


def _resolve(owner: str) -> type[BaseModel] | None:
    """Find the model class a qualified name names.

    Args:
        owner (str): ``module.QualName``.

    Returns:
        type[BaseModel] | None: The class, or None when no module prefix of the name imports
        to a module that holds a model class of the rest of the name.
    """
    parts = owner.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            found: object = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for attribute in parts[cut:]:
            found = getattr(found, attribute, None)
        if isinstance(found, type) and issubclass(found, BaseModel):
            return found
        return None
    return None


def stale_entries(keys: Iterable[FieldKey]) -> tuple[tuple[FieldKey, str], ...]:
    """Name every registry entry that no longer names a numeric field its class declares.

    Args:
        keys (Iterable[FieldKey]): The entries, e.g. `EXEMPT` or `PAIR_BASELINE`.

    Returns:
        tuple[tuple[FieldKey, str], ...]: Each stale entry with its reason, in the order given
        (sorted for an unordered set): no such class, no such field, declared by another class
        (an inherited field is keyed by its declaring class), or not a numeric field.
    """
    ordered = sorted(keys) if isinstance(keys, AbstractSet) else list(keys)
    stale: list[tuple[FieldKey, str]] = []
    for owner, name in ordered:
        cls = _resolve(owner)
        if cls is None:
            reason = "no such class"
        elif name not in cls.model_fields:
            reason = "no such field"
        elif (declarer := _owner(cls, name)) is not cls:
            reason = f"declared by {qualified(declarer)}"
        elif not _field_shape(cls, name).numeric:
            reason = "not a numeric field"
        else:
            continue
        stale.append(((owner, name), reason))
    return tuple(stale)
