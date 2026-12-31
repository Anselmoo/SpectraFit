"""Typed model components and the fit model built from them.

A component is a frozen value: one line shape or background with one `ParameterSpec` per
parameter. Each component class declares its role (peak, edge or background), its
amplitude parameter and its shape parameters as class variables; the stationarity check needs
the roles to exclude the shape parameters of a component whose amplitude sits at a bound.
It also states the feature scale of each parameter, from which the check takes its
difference steps.
Parameter names are qualified as ``<component id>.<parameter>``, the form spectrafit-core uses.
That string is built by `qualified` and checked against a model by `parse_qualified`; inside
Python a parameter is a `ParamRef` (``component.ref.center``) and a fitted one a
`FittedParameter` in a typed view (``fit.values_of``), never a string.
"""

import math
import re
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from typing import Annotated, ClassVar, Final, Literal, Self, assert_never, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    ValidationError,
    ValidationInfo,
    model_validator,
)
from pydantic_core import ErrorDetails, InitErrorDetails

from spectrafit.errors import SpectraFitError, document_child, replaced_errors, shorten
from spectrafit.model.feature_scale import (
    FeatureScale,
    asymmetric_center_scale,
    axis_power_reach,
    bowl_reach,
    constant_scale,
    cubic_denominator_scale,
    denominator_scale,
    edge_rate_scale,
    inverse_scale,
    linear_scale,
    log_center_scale,
    mgh09_scale,
    modified_area_reach,
    modified_rate_scale,
    narrowed_scale,
    onset_reach,
    oscillator_reach,
    oscillator_scale,
    pole_distance,
    power_law_reach,
    raised_scale,
    rate_scale,
    relaxation_scale,
    resonance_reach,
    size_scale,
    total_width_scale,
    vertex_scale,
    voigt_sigma_scale,
    width_scale,
)

type Role = Literal["peak", "edge", "background"]
"""What a component contributes: a peak, an absorption edge, or a background.

An edge (`ArctanStep`, `ErfcStep`, `TanhStep`, `GeneralisedLogistic`, `TaucEdge`) is fitted
jointly like the others. It is not a peak: the peak height and the signal-to-noise ratio of a
synthetic template exclude it. It is not a replaceable background either: every background
variant keeps it next to the peaks.
"""

type DerivedDimension = Literal[
    "dimensionless",
    "per_axis",
    "inverse_axis",
    "per_axis_squared",
    "per_axis_cubed",
    "inverse_value",
    "inverse_value_axis",
    "value_per_axis_to_exponent",
    "value_axis_to_inverse_shape",
]
"""The dimensions of `Dimension` that are a pure number, an inverse unit or a power-law scale."""

type Dimension = (
    Literal[
        "axis",
        "value",
        "value_per_axis",
        "value_per_axis_squared",
        "value_per_axis_cubed",
        "value_times_axis",
        "value_axis_squared",
        "value_axis_fourth",
        "axis_squared",
    ]
    | DerivedDimension
)
"""What a parameter measures, so its unit follows from the signal's units.

`axis` takes the axis unit (a position or a width), `value` the value unit (a height or an
offset), `value_per_axis` and `value_per_axis_squared` a slope and a curvature, `dimensionless` a
pure number such as a mixing fraction, `value_times_axis` an area (the amplitude of an
area-normalised peak). `value_axis_squared` and `value_axis_fourth` are the value unit times the
axis unit squared or to the fourth (the coefficients of a Cauchy dispersion curve, the scale of
an oscillator band). `axis_squared`, `per_axis_squared`, `per_axis_cubed` and
`value_per_axis_cubed` are the coefficients of a rational function. `per_axis` and
`inverse_axis` are both a rate or a steepness (one over the axis unit; the edge, peak, decay,
NIST and resonance kinds named it), `inverse_value` and `inverse_value_axis` the terms of a
denominator under a value (one over the value unit, one over value times axis unit).
`value_per_axis_to_exponent` is the value unit over the axis unit raised to the component's own
fitted ``exponent`` (the scale of a power law), and `value_axis_to_inverse_shape` the scale of a
power law whose exponent ``-1 / shape`` is itself fitted: the value unit times the axis unit to
the power ``1 / shape``. `spectrafit.prep.units.unit_of` spells the unit from its row of
`spectrafit.prep.units._POWERS`.
"""

_ID_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*$"


class ParameterSpec(BaseModel):
    """Start value, bounds and the vary flag of one model parameter.

    Attributes:
        value (float): Start value; finite and inside the bounds.
        min (float | None): Lower bound; None for unbounded.
        max (float | None): Upper bound; None for unbounded.
        vary (bool): Whether the fit may change the value.

    Examples:
        >>> ParameterSpec(value=1.0, min=0.0).min
        0.0
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    value: float = Field(allow_inf_nan=False)
    min: float | None = Field(default=None, allow_inf_nan=False)
    max: float | None = Field(default=None, allow_inf_nan=False)
    vary: bool = True

    @model_validator(mode="after")
    def _check_bounds(self) -> Self:
        """Require ``min < max`` and the value inside the bounds.

        Returns:
            Self: The unchanged spec.

        Raises:
            ValueError: If the bounds are reversed or the value lies outside them.
        """
        lower = -math.inf if self.min is None else self.min
        upper = math.inf if self.max is None else self.max
        if lower >= upper:
            message = f"min {self.min} must be below max {self.max}"
            raise ValueError(message)
        if not lower <= self.value <= upper:
            message = f"start value {self.value} lies outside [{self.min}, {self.max}]"
            raise ValueError(message)
        return self


ENGINE_SIGMA_TEXT: Final = (
    "The raw standard error of the engine, not the one to report. The error to report, or the "
    "reason why there is none, is in `sigmas` of the fit result."
)
"""What the schema says of ``engine_sigma``, so that nobody reports it."""


class FittedParameter(BaseModel):
    """One parameter as the engine returned it.

    Attributes:
        name (str): Qualified name ``<component id>.<parameter>``.
        value (float): Fitted value; finite.
        engine_sigma (float | None): The standard error as the engine gave it, on its own
            scale; None if it gave none. What a door shows for the parameter is decided once per
            fit, in ``FitResult.sigmas``, and can be another number or none.
        vary (bool): Whether the fit varied it.
    """

    # Own flag: a parent's revalidate_instances does not cascade to nested instances.
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    name: str = Field(min_length=1)
    value: float = Field(allow_inf_nan=False)
    engine_sigma: float | None = Field(
        default=None, ge=0.0, allow_inf_nan=False, description=ENGINE_SIGMA_TEXT
    )
    vary: bool = True


class UnknownComponentError(SpectraFitError, LookupError):
    """A component id is not in the model, or not the one a typed reference names.

    The message names the id, cut to a bounded length, and a next step.
    """


class ComponentKindError(SpectraFitError, TypeError):
    """A component has another kind than the caller asked for.

    The message names the id and both kinds.
    """


class UnknownParameterError(SpectraFitError, KeyError):
    """A parameter name is not a parameter of the component or fit, or a cell for it is missing.

    The message names the component and the name, cut to a bounded length, and, for a name the
    component or the fit does not have, lists parameters it has. A result whose outcome
    does not list the parameters of its model once each is `InconsistentResultError`, not this.
    """


class QualifiedNameError(SpectraFitError, ValueError):
    """A boundary string is not ``<component id>.<parameter>`` with exactly one dot.

    The message shows the text cut to a bounded length.
    """


class ParamRef(BaseModel):
    """A reference to one parameter of one component of a model.

    A value: it compares and hashes by its fields and has no operators. ``component.ref``
    builds the typed view of a component's references; ``parse_qualified`` builds one from a
    boundary string after checking it against the model.

    Attributes:
        kind (str): Component kind, e.g. ``"gaussian"``.
        id (str): Component id.
        param (str): Parameter name within the component.

    Examples:
        >>> ParamRef(kind="gaussian", id="g1", param="center")
        ParamRef(kind='gaussian', id='g1', param='center')
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    kind: str
    id: str
    param: str


class OffsetTie(BaseModel):
    """Tie one parameter to another plus a constant: ``target = source + delta``.

    A spin-orbit doublet ties the centre of its minor line to the major one this way. The sign
    of ``delta`` follows the axis: positive on a binding-energy axis, negative on a kinetic one.

    Attributes:
        kind (Literal['offset']): Discriminator.
        target (ParamRef): The tied parameter; its spec must have ``vary=False``.
        source (ParamRef): The parameter it follows; of another component.
        delta (float): The constant added; finite.

    Examples:
        >>> a = ParamRef(kind="gaussian", id="a", param="center")
        >>> b = ParamRef(kind="gaussian", id="b", param="center")
        >>> OffsetTie(target=b, source=a, delta=5.7).delta
        5.7
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    kind: Literal["offset"] = "offset"
    target: ParamRef
    source: ParamRef
    delta: float = Field(allow_inf_nan=False)


class RatioTie(BaseModel):
    """Tie one parameter to a multiple of another: ``target = factor * source``.

    Attributes:
        kind (Literal['ratio']): Discriminator.
        target (ParamRef): The tied parameter; its spec must have ``vary=False``.
        source (ParamRef): The parameter it follows; of another component.
        factor (float): The multiplier; finite.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    kind: Literal["ratio"] = "ratio"
    target: ParamRef
    source: ParamRef
    factor: float = Field(allow_inf_nan=False)


class AreaRatioTie(BaseModel):
    """Tie the area of one peak to a multiple of another's.

    ``area(target_component) = factor * area(source_component)``. Both peaks have one kind,
    Gaussian or Lorentzian, whose area is ``amplitude * sigma`` times a constant of the kind,
    so the tie sets the target amplitude to ``factor * a_s * s_s / s_t``. The ties of a model
    may form no cycle between components, so the target width ``s_t`` must not be free: it is fixed,
    or tied to another component, and the lowering writes its value or its tie in its place.

    Attributes:
        kind (Literal['area_ratio']): Discriminator.
        target_component (str): Id of the peak whose amplitude is tied; ``vary=False``.
        source_component (str): Id of the peak it follows.
        factor (float): Area of the target over the area of the source; positive.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    kind: Literal["area_ratio"] = "area_ratio"
    target_component: str = Field(pattern=_ID_PATTERN)
    source_component: str = Field(pattern=_ID_PATTERN)
    factor: float = Field(gt=0.0, allow_inf_nan=False)


class LinearTerm(BaseModel):
    """One term ``factor * source`` of a `LinearTie`.

    Attributes:
        source (ParamRef): The parameter it reads.
        factor (float): The multiplier; finite.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    source: ParamRef
    factor: float = Field(allow_inf_nan=False)


class LinearTie(BaseModel):
    """Tie one parameter to a weighted sum of others: ``offset + sum(factor * source)``.

    Line positions that follow from fewer physical quantities than there are lines are tied this
    way: three lines of a Zeeman sextet fix its isomer shift, field and quadrupole
    shift, and with them the other three lines.

    Attributes:
        kind (Literal['linear']): Discriminator.
        target (ParamRef): The tied parameter; its spec must have ``vary=False``.
        terms (tuple[LinearTerm, ...]): The terms, at least one, each with its own source, all
            of other components than the target.
        offset (float): The constant added; finite.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    kind: Literal["linear"] = "linear"
    target: ParamRef
    terms: tuple[LinearTerm, ...] = Field(min_length=1)
    offset: float = Field(default=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _distinct_sources(self) -> Self:
        """Require each source once, so a term cannot hide in another.

        Returns:
            Self: The unchanged tie.

        Raises:
            ValueError: If two terms read one parameter.
        """
        if len({term.source for term in self.terms}) != len(self.terms):
            message = "a linear tie reads each source once; add the factors of a repeated one"
            raise ValueError(message)
        return self


type AnyTie = OffsetTie | RatioTie | AreaRatioTie | LinearTie
"""The tie models without their discriminator."""

type Tie = Annotated[AnyTie, Field(discriminator="kind")]
"""One tie of a model: the closed set the engine receives as expressions."""

AREA_TIE_KINDS: frozenset[str] = frozenset({"gaussian", "lorentzian"})
"""Kinds whose area is ``amplitude * sigma`` times a constant of the kind (core's kernels)."""


class PeakParams[T](BaseModel):
    """The parameters of a peak (Gaussian, Lorentzian), one cell of type ``T`` each.

    Attributes:
        amplitude (T): The amplitude parameter.
        center (T): The position parameter.
        sigma (T): The width parameter.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    center: T
    sigma: T


class LinearParams[T](BaseModel):
    """The parameters of a linear background, one cell of type ``T`` each.

    Attributes:
        slope (T): The slope parameter.
        intercept (T): The intercept parameter.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    slope: T
    intercept: T


class ConstantParams[T](BaseModel):
    """The parameter of a constant background, one cell of type ``T``.

    Attributes:
        c (T): The constant level.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    c: T


class QuadraticParams[T](BaseModel):
    """The parameters of a quadratic background, one cell of type ``T`` each.

    Attributes:
        amplitude (T): The curvature parameter.
        center (T): The position of the vertex.
        offset (T): The value at the vertex.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    center: T
    offset: T


class PseudoVoigtParams[T](BaseModel):
    """The parameters of a pseudo-Voigt peak, one cell of type ``T`` each.

    Attributes:
        amplitude (T): The amplitude parameter.
        center (T): The position parameter.
        sigma (T): The width parameter.
        fraction (T): The Lorentzian fraction.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    center: T
    sigma: T
    fraction: T


class VoigtParams[T](BaseModel):
    """The parameters of a true Voigt peak, one cell of type ``T`` each.

    Attributes:
        amplitude (T): The amplitude parameter.
        center (T): The position parameter.
        sigma (T): The Gaussian width parameter.
        gamma (T): The Lorentzian width parameter.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    center: T
    sigma: T
    gamma: T


type PeakRefs = PeakParams[ParamRef]
"""The references of a peak (alias: a module-level parametrisation would register a class)."""

type PeakValues = PeakParams[FittedParameter]
"""The fitted cells of a peak."""

type LinearRefs = LinearParams[ParamRef]
"""The references of a linear background."""

type LinearValues = LinearParams[FittedParameter]
"""The fitted cells of a linear background."""

type ConstantRefs = ConstantParams[ParamRef]
"""The references of a constant background."""

type ConstantValues = ConstantParams[FittedParameter]
"""The fitted cells of a constant background."""

type QuadraticRefs = QuadraticParams[ParamRef]
"""The references of a quadratic background."""

type QuadraticValues = QuadraticParams[FittedParameter]
"""The fitted cells of a quadratic background."""

type PseudoVoigtRefs = PseudoVoigtParams[ParamRef]
"""The references of a pseudo-Voigt peak."""

type PseudoVoigtValues = PseudoVoigtParams[FittedParameter]
"""The fitted cells of a pseudo-Voigt peak."""

type VoigtRefs = VoigtParams[ParamRef]
"""The references of a true Voigt peak."""

type VoigtValues = VoigtParams[FittedParameter]
"""The fitted cells of a true Voigt peak."""


def _ref_cell(kind: str, component_id: str) -> Callable[[str], ParamRef]:
    """Give the factory of the `ParamRef` cells of one component.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        Callable[[str], ParamRef]: Maps a parameter name to its reference.
    """
    return lambda name: ParamRef(kind=kind, id=component_id, param=name)


def _value_cell(
    component_id: str, cells: Mapping[str, FittedParameter]
) -> Callable[[str], FittedParameter]:
    """Give the factory of the fitted cells of one component.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        Callable[[str], FittedParameter]: Maps a parameter name to its cell; raises
            `UnknownParameterError` for a name with no cell.
    """

    def cell(name: str) -> FittedParameter:
        if name not in cells:
            problem = f"component {shorten(component_id)} has no fitted cell for {name!r}"
            raise UnknownParameterError(
                problem, "pass one cell for every parameter of the component"
            )
        return cells[name]

    return cell


def peak_refs(kind: str, component_id: str) -> PeakRefs:
    """Give the typed references of a peak component; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        PeakRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return PeakParams[ParamRef](
        amplitude=cell("amplitude"), center=cell("center"), sigma=cell("sigma")
    )


def peak_values(component_id: str, cells: Mapping[str, FittedParameter]) -> PeakValues:
    """Give the fitted cells of a peak component; ``values`` delegates here.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        PeakValues: One cell per parameter.

    Raises:
        UnknownParameterError: If a parameter has no cell.
    """  # noqa: DOC502  # raised by the cell factory
    cell = _value_cell(component_id, cells)
    return PeakParams[FittedParameter](
        amplitude=cell("amplitude"), center=cell("center"), sigma=cell("sigma")
    )


def linear_refs(kind: str, component_id: str) -> LinearRefs:
    """Give the typed references of a linear component; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        LinearRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return LinearParams[ParamRef](slope=cell("slope"), intercept=cell("intercept"))


def linear_values(component_id: str, cells: Mapping[str, FittedParameter]) -> LinearValues:
    """Give the fitted cells of a linear component; ``values`` delegates here.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        LinearValues: One cell per parameter.

    Raises:
        UnknownParameterError: If a parameter has no cell.
    """  # noqa: DOC502  # raised by the cell factory
    cell = _value_cell(component_id, cells)
    return LinearParams[FittedParameter](slope=cell("slope"), intercept=cell("intercept"))


def constant_refs(kind: str, component_id: str) -> ConstantRefs:
    """Give the typed references of a constant component; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        ConstantRefs: One `ParamRef` per parameter.
    """
    return ConstantParams[ParamRef](c=_ref_cell(kind, component_id)("c"))


def constant_values(component_id: str, cells: Mapping[str, FittedParameter]) -> ConstantValues:
    """Give the fitted cells of a constant component; ``values`` delegates here.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        ConstantValues: One cell per parameter.

    Raises:
        UnknownParameterError: If a parameter has no cell.
    """  # noqa: DOC502  # raised by the cell factory
    return ConstantParams[FittedParameter](c=_value_cell(component_id, cells)("c"))


def quadratic_refs(kind: str, component_id: str) -> QuadraticRefs:
    """Give the typed references of a quadratic component; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        QuadraticRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return QuadraticParams[ParamRef](
        amplitude=cell("amplitude"), center=cell("center"), offset=cell("offset")
    )


def quadratic_values(component_id: str, cells: Mapping[str, FittedParameter]) -> QuadraticValues:
    """Give the fitted cells of a quadratic component; ``values`` delegates here.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        QuadraticValues: One cell per parameter.

    Raises:
        UnknownParameterError: If a parameter has no cell.
    """  # noqa: DOC502  # raised by the cell factory
    cell = _value_cell(component_id, cells)
    return QuadraticParams[FittedParameter](
        amplitude=cell("amplitude"), center=cell("center"), offset=cell("offset")
    )


def pseudo_voigt_refs(kind: str, component_id: str) -> PseudoVoigtRefs:
    """Give the typed references of a pseudo-Voigt component; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        PseudoVoigtRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return PseudoVoigtParams[ParamRef](
        amplitude=cell("amplitude"),
        center=cell("center"),
        sigma=cell("sigma"),
        fraction=cell("fraction"),
    )


def pseudo_voigt_values(
    component_id: str, cells: Mapping[str, FittedParameter]
) -> PseudoVoigtValues:
    """Give the fitted cells of a pseudo-Voigt component; ``values`` delegates here.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        PseudoVoigtValues: One cell per parameter.

    Raises:
        UnknownParameterError: If a parameter has no cell.
    """  # noqa: DOC502  # raised by the cell factory
    cell = _value_cell(component_id, cells)
    return PseudoVoigtParams[FittedParameter](
        amplitude=cell("amplitude"),
        center=cell("center"),
        sigma=cell("sigma"),
        fraction=cell("fraction"),
    )


def voigt_refs(kind: str, component_id: str) -> VoigtRefs:
    """Give the typed references of a true Voigt component; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        VoigtRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return VoigtParams[ParamRef](
        amplitude=cell("amplitude"), center=cell("center"), sigma=cell("sigma"), gamma=cell("gamma")
    )


def voigt_values(component_id: str, cells: Mapping[str, FittedParameter]) -> VoigtValues:
    """Give the fitted cells of a true Voigt component; ``values`` delegates here.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        VoigtValues: One cell per parameter.

    Raises:
        UnknownParameterError: If a parameter has no cell.
    """  # noqa: DOC502  # raised by the cell factory
    cell = _value_cell(component_id, cells)
    return VoigtParams[FittedParameter](
        amplitude=cell("amplitude"), center=cell("center"), sigma=cell("sigma"), gamma=cell("gamma")
    )


class GaussianPeak(BaseModel):
    """Gaussian peak ``amplitude * exp(-(x - center)**2 / (2 * sigma**2))``.

    The area is ``amplitude * sigma * sqrt(2 pi)``. Parameters, names and evaluation are
    spectrafit-core's ``gaussian``.

    Attributes:
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['gaussian']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Height at the centre, in the unit of the values.
        center (ParameterSpec): Peak position.
        sigma (ParameterSpec): Standard deviation, in the unit of the axis; the full width at half
            maximum is ``2.355 * sigma``.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma", "axis"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("center", width_scale("sigma")),
        ("sigma", width_scale("sigma")),
    )

    kind: Literal["gaussian"] = "gaussian"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec

    @property
    def ref(self) -> PeakParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            PeakParams[ParamRef]: One `ParamRef` per parameter.
        """
        return peak_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> PeakParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            PeakParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return peak_values(self.id, cells)


class LorentzianPeak(BaseModel):
    """Lorentzian peak ``amplitude / (1 + ((x - center) / sigma)**2)``.

    The area is ``amplitude * sigma * pi``. Parameters, names and evaluation are
    spectrafit-core's ``lorentzian``.

    Attributes:
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['lorentzian']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Height at the centre, in the unit of the values.
        center (ParameterSpec): Peak position.
        sigma (ParameterSpec): Half width at half maximum, in the unit of the axis; the full
            width at half maximum is ``2 * sigma``.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma", "axis"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("center", width_scale("sigma")),
        ("sigma", width_scale("sigma")),
    )

    kind: Literal["lorentzian"] = "lorentzian"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec

    @property
    def ref(self) -> PeakParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            PeakParams[ParamRef]: One `ParamRef` per parameter.
        """
        return peak_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> PeakParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            PeakParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return peak_values(self.id, cells)


class ArctanStep(BaseModel):
    """Arctangent step, rising: ``amplitude * (1/2 + arctan((x - center) / sigma) / pi)``.

    A smooth edge that rises along the axis from 0 to a positive ``amplitude`` (it falls when the
    amplitude is negative) around ``center``; ``sigma`` is the half width at half maximum of its
    derivative, a Lorentzian. The parameter names are spectrafit-core's ``amplitude``, ``center``
    and ``sigma``, so the step shares the peak view (`PeakParams`): one view class per
    parameter-name set.

    The role is "edge": `BackgroundVariants` keeps the step in every variant, as
    it keeps the peaks, while the peak height and the signal-to-noise ratio of a synthetic
    template that holds an `ArctanStep` exclude the height of the step.

    Attributes:
        ROLE (ClassVar[Role]): Edge.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['arctan_step']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Height of the step, which rises along the axis for a positive
            ``amplitude`` and falls for a negative one.
        center (ParameterSpec): Position of the half-height point.
        sigma (ParameterSpec): Width: half width at half maximum of the derivative.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    ROLE: ClassVar[Role] = "edge"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma", "axis"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("center", width_scale("sigma")),
        ("sigma", width_scale("sigma")),
    )

    kind: Literal["arctan_step"] = "arctan_step"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec

    @property
    def ref(self) -> PeakParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            PeakParams[ParamRef]: One `ParamRef` per parameter.
        """
        return peak_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> PeakParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            PeakParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return peak_values(self.id, cells)


class LinearBackground(BaseModel):
    """Linear background ``slope * x + intercept``, fitted jointly with the peaks.

    Attributes:
        ROLE (ClassVar[Role]): Background.
        AMPLITUDE (ClassVar[str | None]): None: a background has no amplitude.
        SHAPE (ClassVar[tuple[str, ...]]): None.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['linear']): Discriminator.
        id (str): Component id, unique within a model.
        slope (ParameterSpec): Slope.
        intercept (ParameterSpec): Value at x = 0.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    ROLE: ClassVar[Role] = "background"
    AMPLITUDE: ClassVar[str | None] = None
    SHAPE: ClassVar[tuple[str, ...]] = ()
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("slope", "value_per_axis"),
        ("intercept", "value"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("slope", linear_scale("slope", axis_power_reach(1))),
        ("intercept", linear_scale("intercept")),
    )

    kind: Literal["linear"] = "linear"
    id: str = Field(pattern=_ID_PATTERN)
    slope: ParameterSpec
    intercept: ParameterSpec

    @property
    def ref(self) -> LinearParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            LinearParams[ParamRef]: One `ParamRef` per parameter.
        """
        return linear_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> LinearParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            LinearParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return linear_values(self.id, cells)


class ConstantBackground(BaseModel):
    """Constant background ``c``, fitted jointly with the peaks.

    The parameter is named ``c`` like spectrafit-core's constant node (``spectrafit_core.constant``
    requires ``c``).

    Attributes:
        ROLE (ClassVar[Role]): Background.
        AMPLITUDE (ClassVar[str | None]): None: a background has no amplitude.
        SHAPE (ClassVar[tuple[str, ...]]): None.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['constant']): Discriminator.
        id (str): Component id, unique within a model.
        c (ParameterSpec): The constant level.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    ROLE: ClassVar[Role] = "background"
    AMPLITUDE: ClassVar[str | None] = None
    SHAPE: ClassVar[tuple[str, ...]] = ()
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (("c", "value"),)
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("c", linear_scale("c")),
    )

    kind: Literal["constant"] = "constant"
    id: str = Field(pattern=_ID_PATTERN)
    c: ParameterSpec

    @property
    def ref(self) -> ConstantParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            ConstantParams[ParamRef]: One `ParamRef` per parameter.
        """
        return constant_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> ConstantParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            ConstantParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return constant_values(self.id, cells)


class QuadraticBackground(BaseModel):
    """Quadratic background ``amplitude * (x - center)**2 + offset``, fitted jointly.

    The parameter names are spectrafit-core's ``amplitude``, ``center`` and ``offset``. Here
    ``amplitude`` is the curvature of the parabola, not a peak amplitude, so the amplitude
    exclusion of the stationarity check does not apply (``AMPLITUDE`` is None).

    Attributes:
        ROLE (ClassVar[Role]): Background.
        AMPLITUDE (ClassVar[str | None]): None: the amplitude is a curvature, not a height.
        SHAPE (ClassVar[tuple[str, ...]]): Empty, ``()``: no parameter is a shape parameter.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['quadratic']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Curvature.
        center (ParameterSpec): Position of the vertex.
        offset (ParameterSpec): Value at the vertex.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    ROLE: ClassVar[Role] = "background"
    AMPLITUDE: ClassVar[str | None] = None
    SHAPE: ClassVar[tuple[str, ...]] = ()
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value_per_axis_squared"),
        ("center", "axis"),
        ("offset", "value"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude", bowl_reach)),
        ("center", vertex_scale),
        ("offset", linear_scale("offset")),
    )

    kind: Literal["quadratic"] = "quadratic"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    offset: ParameterSpec

    @property
    def ref(self) -> QuadraticParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            QuadraticParams[ParamRef]: One `ParamRef` per parameter.
        """
        return quadratic_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> QuadraticParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            QuadraticParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return quadratic_values(self.id, cells)


class ErfcStep(BaseModel):
    """Erfc step, falling: ``amplitude/2 * erfc((x - center) / (sigma sqrt 2))``.

    The complementary error function (NIST DLMF 7.2.2) as the edge of a Gaussian-broadened
    absorption onset (J. Stöhr, NEXAFS Spectroscopy, Springer 1992, doi 10.1007/978-3-662-02853-7).
    The value is ``amplitude`` times the normal survival function with standard deviation
    ``sigma``, so it falls along the axis from a positive ``amplitude`` to 0 around ``center``, the
    opposite direction to `ArctanStep`. Fitted to a rising edge it gives a negative ``amplitude``,
    on a background that is higher by the height of the edge. Its derivative is a Gaussian of
    standard deviation ``sigma``. Parameters, names and evaluation are spectrafit-core's
    ``erfc_step``.

    The role is "edge", as for `ArctanStep`: background variants keep the step,
    and the peak height and template signal-to-noise ratio exclude it.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Edge.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['erfc_step']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Height of the step, which falls along the axis for a positive
            ``amplitude``; a fit to a rising edge gives a negative one.
        center (ParameterSpec): Position of the half-height point.
        sigma (ParameterSpec): Width: standard deviation of the Gaussian derivative.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-erfc-step"
    ROLE: ClassVar[Role] = "edge"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma", "axis"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("center", width_scale("sigma")),
        ("sigma", width_scale("sigma")),
    )

    kind: Literal["erfc_step"] = "erfc_step"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec

    @property
    def ref(self) -> PeakParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            PeakParams[ParamRef]: One `ParamRef` per parameter.
        """
        return peak_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> PeakParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            PeakParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return peak_values(self.id, cells)


class PseudoVoigtPeak(BaseModel):
    """Pseudo-Voigt peak ``amplitude * (fraction * L + (1 - fraction) * G)`` (Wertheim et al.).

    The linear mix of a Lorentzian and a Gaussian of G. K. Wertheim, M. A. Butler, K. W. West,
    D. N. E. Buchanan, Rev. Sci. Instrum. 45, 1369 (1974), height-normalised: with
    ``z = (x - center) / sigma``, ``G = exp(-z**2 / 2)`` and ``L = 1 / (1 + z**2)``, so the
    value at ``center`` is ``amplitude``. One ``sigma`` serves both parts, as in
    spectrafit-core's ``pseudo_voigt``: it is the standard deviation of the Gaussian and the
    half width at half maximum of the Lorentzian, so the two parts do not share one FWHM (this
    is not the FWHM-matched form of Thompson, Cox and Hastings). ``fraction`` 0 is the
    `GaussianPeak`, 1 the `LorentzianPeak`. The engine does not go beyond them: a ``fraction``
    below 0 gives the curve of 0 and one above 1 the curve of 1, so a fitted value there says
    nothing. Give it the bounds 0 and 1; it has none by default. Between them the area is
    ``amplitude * sigma * (fraction * pi + (1 - fraction) * sqrt(2 pi))``.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['pseudo_voigt']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Height at the centre.
        center (ParameterSpec): Peak position.
        sigma (ParameterSpec): Width: Gaussian standard deviation and Lorentzian HWHM.
        fraction (ParameterSpec): Lorentzian fraction, 0 to 1; outside, the curve is that of the
            nearer end, so give it the bounds 0 and 1.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-pseudo-voigt"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma", "fraction")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma", "axis"),
        ("fraction", "dimensionless"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("center", width_scale("sigma")),
        ("sigma", width_scale("sigma")),
        ("fraction", constant_scale(1.0)),
    )

    kind: Literal["pseudo_voigt"] = "pseudo_voigt"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec
    fraction: ParameterSpec

    @property
    def ref(self) -> PseudoVoigtParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            PseudoVoigtParams[ParamRef]: One `ParamRef` per parameter.
        """
        return pseudo_voigt_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> PseudoVoigtParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            PseudoVoigtParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return pseudo_voigt_values(self.id, cells)


class TrueVoigtPeak(BaseModel):
    """Voigt peak ``amplitude * Re w(z) / Re w(z0)``, ``z = (x - center + i gamma)/(sigma sqrt 2)``.

    The convolution of a Gaussian and a Lorentzian through the Faddeeva function ``w``, the profile
    of B. H. Armstrong, J. Quant. Spectrosc. Radiat. Transfer 7, 61 (1967) (NIST DLMF 7.19). It is
    divided by its value at ``center``, where ``z0 = i gamma / (sigma sqrt 2)``, as
    spectrafit-core's ``true_voigt`` does, so the value at ``center`` is ``amplitude``. ``sigma``
    is the standard deviation of the Gaussian, ``gamma`` the half width at half maximum of the
    Lorentzian; ``gamma`` to 0 gives the `GaussianPeak`, ``sigma`` to 0 the `LorentzianPeak`. The
    engine takes ``gamma`` without its sign, so a negative ``gamma`` gives the curve of the
    positive one. The area is ``amplitude`` divided by the Voigt density at its centre.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['true_voigt']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Height at the centre.
        center (ParameterSpec): Peak position.
        sigma (ParameterSpec): Gaussian standard deviation.
        gamma (ParameterSpec): Lorentzian half width at half maximum.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-true-voigt"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma", "gamma")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma", "axis"),
        ("gamma", "axis"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("center", total_width_scale("sigma", "gamma")),
        ("sigma", voigt_sigma_scale),
        ("gamma", total_width_scale("sigma", "gamma")),
    )

    kind: Literal["true_voigt"] = "true_voigt"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec
    gamma: ParameterSpec

    @property
    def ref(self) -> VoigtParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            VoigtParams[ParamRef]: One `ParamRef` per parameter.
        """
        return voigt_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> VoigtParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            VoigtParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return voigt_values(self.id, cells)


class TanhStep(BaseModel):
    """Hyperbolic-tangent step, rising: ``amplitude/2 * (1 + tanh((x - center) / sigma))``.

    The logistic function of P.-F. Verhulst (Correspondance mathématique et physique 10, 1838;
    translated by M. Vogels et al., J. Biol. Phys. 3, 183 (1975)), written through
    ``logistic(u) = (1 + tanh(u / 2)) / 2``: the value is ``amplitude`` times the distribution
    function of a logistic distribution of scale ``sigma / 2``. It rises from 0 to
    ``amplitude`` around ``center`` (falls when the amplitude is negative), the same direction
    as `ArctanStep`; its slope at ``center`` is ``amplitude / (2 sigma)`` and its derivative is
    ``amplitude / (2 sigma) * sech((x - center) / sigma)**2``. It approaches its plateaus
    exponentially, faster than the arctangent step and slower than the erfc step. Parameters,
    names and evaluation are spectrafit-core's ``tanh_step``.

    The role is "edge", as for `ArctanStep`: background variants keep the step,
    and the peak height and template signal-to-noise ratio exclude it.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Edge.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['tanh_step']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Height of the step, which rises along the axis for a positive
            ``amplitude`` and falls for a negative one.
        center (ParameterSpec): Position of the half-height point.
        sigma (ParameterSpec): Width: the distance from ``center`` at which the step has
            covered ``(1 + tanh(1)) / 2``, about 88 %, of its height.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-tanh-step"
    ROLE: ClassVar[Role] = "edge"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma", "axis"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("center", width_scale("sigma")),
        ("sigma", width_scale("sigma")),
    )

    kind: Literal["tanh_step"] = "tanh_step"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec

    @property
    def ref(self) -> PeakParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            PeakParams[ParamRef]: One `ParamRef` per parameter.
        """
        return peak_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> PeakParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            PeakParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return peak_values(self.id, cells)


class GeneralisedLogisticParams[T](BaseModel):
    """The parameters of a generalised logistic step, one cell of type ``T`` each.

    Attributes:
        amplitude (T): The upper plateau.
        shift (T): The offset of the exponent.
        rate (T): The rate of the exponent per axis unit.
        shape (T): The Richards shape exponent.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    shift: T
    rate: T
    shape: T


type GeneralisedLogisticRefs = GeneralisedLogisticParams[ParamRef]
"""The references of a generalised logistic step."""

type GeneralisedLogisticValues = GeneralisedLogisticParams[FittedParameter]
"""The fitted cells of a generalised logistic step."""


def generalised_logistic_refs(kind: str, component_id: str) -> GeneralisedLogisticRefs:
    """Give the typed references of a generalised logistic component; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        GeneralisedLogisticRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return GeneralisedLogisticParams[ParamRef](
        amplitude=cell("amplitude"), shift=cell("shift"), rate=cell("rate"), shape=cell("shape")
    )


def generalised_logistic_values(
    component_id: str, cells: Mapping[str, FittedParameter]
) -> GeneralisedLogisticValues:
    """Give the fitted cells of a generalised logistic component; ``values`` delegates here.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        GeneralisedLogisticValues: One cell per parameter.

    Raises:
        UnknownParameterError: If a parameter has no cell.
    """  # noqa: DOC502  # raised by the cell factory
    cell = _value_cell(component_id, cells)
    return GeneralisedLogisticParams[FittedParameter](
        amplitude=cell("amplitude"), shift=cell("shift"), rate=cell("rate"), shape=cell("shape")
    )


class GeneralisedLogistic(BaseModel):
    """Generalised logistic step, rising: ``amplitude / (1 + exp(shift - rate x))**(1/shape)``.

    The growth curve of F. J. Richards, J. Exp. Bot. 10, 290 (1959): a sigmoid that rises from
    0 to ``amplitude`` when ``rate`` and ``shape`` are positive, with the half-way point and the
    steepness set by ``shift`` and ``rate`` and its asymmetry by ``shape``. ``shape`` 1 is the
    plain logistic, the `TanhStep` with ``center = shift / rate`` and ``sigma = 2 / rate``;
    other values move the inflection point off the half height, toward the lower plateau for
    ``shape`` above 1. The parametrisation is spectrafit-core's ``generalised_logistic``, the
    form of NIST StRD's Rat43 (``shape`` free) and Rat42 (``shape`` held at 1): the exponent is
    ``shift - rate x``, not ``(x - center) / sigma``, so ``shift`` and ``rate`` are strongly
    correlated when the half-way point lies far from ``x = 0``. ``shape`` 0 is no curve; core
    returns NaN there, so bound ``shape`` away from 0.

    The role is "edge": it is a step from one plateau to another, kept in every
    background variant and excluded from the peak height and template signal-to-noise ratio.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Edge.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['generalised_logistic']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Height of the step, which rises along the axis for a positive
            ``amplitude`` with a positive ``rate`` and ``shape``; it is the plateau for large
            ``rate x``.
        shift (ParameterSpec): The offset of the exponent, a pure number.
        rate (ParameterSpec): The rate of the exponent, per axis unit.
        shape (ParameterSpec): The Richards exponent; not 0.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-generalised-logistic"
    ROLE: ClassVar[Role] = "edge"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("shift", "rate", "shape")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("shift", "dimensionless"),
        ("rate", "per_axis"),
        ("shape", "dimensionless"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("shift", constant_scale(1.0)),
        ("rate", edge_rate_scale),
        ("shape", size_scale("shape")),
    )

    kind: Literal["generalised_logistic"] = "generalised_logistic"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    shift: ParameterSpec
    rate: ParameterSpec
    shape: ParameterSpec

    @property
    def ref(self) -> GeneralisedLogisticParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            GeneralisedLogisticParams[ParamRef]: One `ParamRef` per parameter.
        """
        return generalised_logistic_refs(self.kind, self.id)

    def values(
        self, cells: Mapping[str, FittedParameter]
    ) -> GeneralisedLogisticParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            GeneralisedLogisticParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return generalised_logistic_values(self.id, cells)


class TaucParams[T](BaseModel):
    """The parameters of a Tauc band-gap edge, one cell of type ``T`` each.

    Attributes:
        amplitude (T): The scale of the absorption above the gap.
        e_gap (T): The band-gap energy.
        exponent (T): The Tauc power.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    e_gap: T
    exponent: T


type TaucRefs = TaucParams[ParamRef]
"""The references of a Tauc edge."""

type TaucValues = TaucParams[FittedParameter]
"""The fitted cells of a Tauc edge."""


def tauc_refs(kind: str, component_id: str) -> TaucRefs:
    """Give the typed references of a Tauc component; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        TaucRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return TaucParams[ParamRef](
        amplitude=cell("amplitude"), e_gap=cell("e_gap"), exponent=cell("exponent")
    )


def tauc_values(component_id: str, cells: Mapping[str, FittedParameter]) -> TaucValues:
    """Give the fitted cells of a Tauc component; ``values`` delegates here.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        TaucValues: One cell per parameter.

    Raises:
        UnknownParameterError: If a parameter has no cell.
    """  # noqa: DOC502  # raised by the cell factory
    cell = _value_cell(component_id, cells)
    return TaucParams[FittedParameter](
        amplitude=cell("amplitude"), e_gap=cell("e_gap"), exponent=cell("exponent")
    )


class TaucEdge(BaseModel):
    """Tauc band-gap edge ``amplitude * (x - e_gap)**exponent`` above ``e_gap``, 0 below.

    The power law of the absorption above an optical band gap of J. Tauc, R. Grigorovici,
    A. Vancu, phys. stat. sol. (b) 15, 627 (1966): ``(alpha h nu)`` grows as
    ``(h nu - E_g)**exponent``, ``exponent`` 2 for allowed indirect and 1/2 for allowed direct
    transitions. The kernel is spectrafit-core's ``tauc``, the forward power law in the excess
    energy itself: it models ``alpha h nu``; it does not divide by the photon energy ``x``, so
    it models ``alpha`` only where ``x`` varies little over the fitted window. The value is
    exactly 0 at and below ``e_gap``. Its derivative by ``e_gap`` is continuous at the gap only
    for ``exponent`` above 1 and diverges there for ``exponent`` below 1; ``amplitude`` and
    ``exponent`` are strongly correlated over a short window. Core's Jacobian of this kernel is
    a central difference.

    The role is "edge": it is an absorption onset, kept in every background
    variant and excluded from the peak height and template signal-to-noise ratio.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Edge.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['tauc']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): The value one axis unit above the gap; its unit is the
            value unit over the axis unit to the power ``exponent``.
        e_gap (ParameterSpec): The band-gap energy, where the edge sets in.
        exponent (ParameterSpec): The Tauc power, a pure number.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-tauc"
    ROLE: ClassVar[Role] = "edge"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("e_gap", "exponent")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value_per_axis_to_exponent"),
        ("e_gap", "axis"),
        ("exponent", "dimensionless"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude", onset_reach)),
        ("e_gap", None),
        ("exponent", size_scale("exponent")),
    )

    kind: Literal["tauc"] = "tauc"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    e_gap: ParameterSpec
    exponent: ParameterSpec

    @property
    def ref(self) -> TaucParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            TaucParams[ParamRef]: One `ParamRef` per parameter.
        """
        return tauc_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> TaucParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            TaucParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return tauc_values(self.id, cells)


class DoubleExponentialParams[T](BaseModel):
    """The parameters of a double-exponential decay, one cell of type ``T`` each.

    Attributes:
        A1 (T): The amplitude of the first term.
        lam1 (T): The rate of the first term.
        A2 (T): The amplitude of the second term.
        lam2 (T): The rate of the second term.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    A1: T
    lam1: T
    A2: T
    lam2: T


class KwwParams[T](BaseModel):
    """The parameters of a KWW stretched exponential, one cell of type ``T`` each.

    Attributes:
        amplitude (T): The value at ``x = 0``.
        tau (T): The relaxation time.
        beta (T): The stretching exponent.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    tau: T
    beta: T


class ExpOverLinearParams[T](BaseModel):
    """The parameters of an exponential over a line, one cell of type ``T`` each.

    Attributes:
        rate (T): The rate of the exponential.
        lin_const (T): The constant term of the denominator.
        lin_slope (T): The slope of the denominator.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    rate: T
    lin_const: T
    lin_slope: T


class PowerLawOffsetParams[T](BaseModel):
    """The parameters of a power law with an offset, one cell of type ``T`` each.

    Attributes:
        amplitude (T): The scale.
        offset (T): The shift of the origin.
        shape (T): The inverse of the negated exponent.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    offset: T
    shape: T


type DoubleExponentialRefs = DoubleExponentialParams[ParamRef]
"""The references of a double-exponential decay."""

type DoubleExponentialValues = DoubleExponentialParams[FittedParameter]
"""The fitted cells of a double-exponential decay."""

type KwwRefs = KwwParams[ParamRef]
"""The references of a KWW decay."""

type KwwValues = KwwParams[FittedParameter]
"""The fitted cells of a KWW decay."""

type ExpOverLinearRefs = ExpOverLinearParams[ParamRef]
"""The references of an exponential over a line."""

type ExpOverLinearValues = ExpOverLinearParams[FittedParameter]
"""The fitted cells of an exponential over a line."""

type PowerLawOffsetRefs = PowerLawOffsetParams[ParamRef]
"""The references of a power-law background."""

type PowerLawOffsetValues = PowerLawOffsetParams[FittedParameter]
"""The fitted cells of a power-law background."""


def double_exponential_refs(kind: str, component_id: str) -> DoubleExponentialRefs:
    """Give the typed references of a double-exponential component; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        DoubleExponentialRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return DoubleExponentialParams[ParamRef](
        A1=cell("A1"), lam1=cell("lam1"), A2=cell("A2"), lam2=cell("lam2")
    )


def double_exponential_values(
    component_id: str, cells: Mapping[str, FittedParameter]
) -> DoubleExponentialValues:
    """Give the fitted cells of a double-exponential component; ``values`` delegates here.

    A parameter without a cell raises `UnknownParameterError` from the cell factory.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        DoubleExponentialValues: One cell per parameter.
    """
    cell = _value_cell(component_id, cells)
    return DoubleExponentialParams[FittedParameter](
        A1=cell("A1"), lam1=cell("lam1"), A2=cell("A2"), lam2=cell("lam2")
    )


def kww_refs(kind: str, component_id: str) -> KwwRefs:
    """Give the typed references of a KWW component; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        KwwRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return KwwParams[ParamRef](amplitude=cell("amplitude"), tau=cell("tau"), beta=cell("beta"))


def kww_values(component_id: str, cells: Mapping[str, FittedParameter]) -> KwwValues:
    """Give the fitted cells of a KWW component; ``values`` delegates here.

    A parameter without a cell raises `UnknownParameterError` from the cell factory.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        KwwValues: One cell per parameter.
    """
    cell = _value_cell(component_id, cells)
    return KwwParams[FittedParameter](
        amplitude=cell("amplitude"), tau=cell("tau"), beta=cell("beta")
    )


def exp_over_linear_refs(kind: str, component_id: str) -> ExpOverLinearRefs:
    """Give the typed references of an exponential-over-line component; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        ExpOverLinearRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return ExpOverLinearParams[ParamRef](
        rate=cell("rate"), lin_const=cell("lin_const"), lin_slope=cell("lin_slope")
    )


def exp_over_linear_values(
    component_id: str, cells: Mapping[str, FittedParameter]
) -> ExpOverLinearValues:
    """Give the fitted cells of an exponential-over-line component; ``values`` delegates here.

    A parameter without a cell raises `UnknownParameterError` from the cell factory.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        ExpOverLinearValues: One cell per parameter.
    """
    cell = _value_cell(component_id, cells)
    return ExpOverLinearParams[FittedParameter](
        rate=cell("rate"), lin_const=cell("lin_const"), lin_slope=cell("lin_slope")
    )


def power_law_offset_refs(kind: str, component_id: str) -> PowerLawOffsetRefs:
    """Give the typed references of a power-law component; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        PowerLawOffsetRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return PowerLawOffsetParams[ParamRef](
        amplitude=cell("amplitude"), offset=cell("offset"), shape=cell("shape")
    )


def power_law_offset_values(
    component_id: str, cells: Mapping[str, FittedParameter]
) -> PowerLawOffsetValues:
    """Give the fitted cells of a power-law component; ``values`` delegates here.

    A parameter without a cell raises `UnknownParameterError` from the cell factory.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        PowerLawOffsetValues: One cell per parameter.
    """
    cell = _value_cell(component_id, cells)
    return PowerLawOffsetParams[FittedParameter](
        amplitude=cell("amplitude"), offset=cell("offset"), shape=cell("shape")
    )


class DoubleExponentialDecay(BaseModel):
    """Double-exponential decay ``A1 * exp(-lam1 * x) + A2 * exp(-lam2 * x)``.

    The sum of two first-order decays, the bi-exponential model of a fluorescence or
    population decay with two lifetimes ``1 / lam1`` and ``1 / lam2`` (J. R. Lakowicz,
    Principles of Fluorescence Spectroscopy, 3rd ed., Springer 2006, doi
    10.1007/978-0-387-46312-4). The value at ``x = 0`` is ``A1 + A2``; the area over
    ``[0, inf)`` is ``A1 / lam1 + A2 / lam2`` for positive rates. The two terms are
    interchangeable, so equal rates leave the split of the amplitude unidentified: bound the
    rates apart. Parameters, names and evaluation are spectrafit-core's ``double_exponential``:
    the time origin is ``x = 0``, so shift the axis before the fit.

    The role is "peak": the decay is the signal, so background variants keep it. It has two
    amplitudes and no single one, so ``AMPLITUDE`` is None and no seed builder applies.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak: the signal, kept by background variants.
        AMPLITUDE (ClassVar[str | None]): None: two amplitudes, none scales the whole.
        SHAPE (ClassVar[tuple[str, ...]]): Empty, ``()``: no amplitude to gate them on.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['double_exponential']): Discriminator.
        id (str): Component id, unique within a model.
        A1 (ParameterSpec): Amplitude of the first term, its value at ``x = 0``.
        lam1 (ParameterSpec): Rate of the first term, per axis unit.
        A2 (ParameterSpec): Amplitude of the second term.
        lam2 (ParameterSpec): Rate of the second term, per axis unit.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-double-exponential"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = None
    SHAPE: ClassVar[tuple[str, ...]] = ()
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("A1", "value"),
        ("lam1", "inverse_axis"),
        ("A2", "value"),
        ("lam2", "inverse_axis"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("A1", linear_scale("A1")),
        ("lam1", rate_scale("lam1")),
        ("A2", linear_scale("A2")),
        ("lam2", rate_scale("lam2")),
    )

    kind: Literal["double_exponential"] = "double_exponential"
    id: str = Field(pattern=_ID_PATTERN)
    A1: ParameterSpec
    lam1: ParameterSpec
    A2: ParameterSpec
    lam2: ParameterSpec

    @property
    def ref(self) -> DoubleExponentialParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            DoubleExponentialParams[ParamRef]: One `ParamRef` per parameter.
        """
        return double_exponential_refs(self.kind, self.id)

    def values(
        self, cells: Mapping[str, FittedParameter]
    ) -> DoubleExponentialParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        A parameter without a cell raises `UnknownParameterError`.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            DoubleExponentialParams[FittedParameter]: One cell per parameter.
        """
        return double_exponential_values(self.id, cells)


class KwwDecay(BaseModel):
    """Kohlrausch-Williams-Watts stretched exponential ``amplitude * exp(-(x / tau)**beta)``.

    The relaxation function of R. Kohlrausch, Ann. Phys. 167, 56 (1854), doi
    10.1002/andp.18541670103, and G. Williams, D. C. Watts, Trans. Faraday Soc. 66, 80
    (1970), doi 10.1039/TF9706600080. ``beta`` 1 is a single exponential of rate ``1 / tau``
    (a `DoubleExponentialDecay` with one term); ``beta`` below 1 stretches it over many time
    scales. With ``u = x / tau`` the value is ``amplitude`` times the Weibull survival function
    of shape ``beta``: ``amplitude`` at ``x = 0``, ``amplitude / e`` at ``x = tau``, and
    the area over ``[0, inf)`` is ``amplitude * tau * Gamma(1 + 1 / beta)``. The kernel is 0
    for ``x < 0``, where a fractional power of a negative base has no real value. Keep
    ``tau`` positive and ``beta`` in ``(0, 1]`` with bounds. Parameters, names and evaluation
    are spectrafit-core's ``kww``.

    The role is "peak": the decay is the signal, so background variants keep it. It has no
    centre and no width, so no seed builder applies.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak: the signal, kept by background variants.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters: unidentified at amplitude 0.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['kww']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Value at ``x = 0``.
        tau (ParameterSpec): Relaxation time, in axis units; positive.
        beta (ParameterSpec): Stretching exponent, in ``(0, 1]``.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-kww"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("tau", "beta")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("tau", "axis"),
        ("beta", "dimensionless"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("tau", relaxation_scale),
        ("beta", size_scale("beta")),
    )

    kind: Literal["kww"] = "kww"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    tau: ParameterSpec
    beta: ParameterSpec

    @property
    def ref(self) -> KwwParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            KwwParams[ParamRef]: One `ParamRef` per parameter.
        """
        return kww_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> KwwParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        A parameter without a cell raises `UnknownParameterError`.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            KwwParams[FittedParameter]: One cell per parameter.
        """
        return kww_values(self.id, cells)


class ExpOverLinear(BaseModel):
    """Exponential over a line ``exp(-rate * x) / (lin_const + lin_slope * x)``.

    The model of the NIST StRD Chwirut1 and Chwirut2 datasets (ultrasonic response against
    metal distance; NIST Statistical Reference Datasets, nonlinear regression, no DOI): a test
    function of the nonlinear-regression literature, not a spectroscopic line shape. It has
    no linear amplitude: ``1 / lin_const`` scales the value at ``x = 0`` and also shapes the
    curve. ``lin_slope`` 0 is a single exponential of height ``1 / lin_const`` (a
    `DoubleExponentialDecay` with one term). The denominator has one root at
    ``x = -lin_const / lin_slope``; there the kernel is not a number, so keep the root off the
    axis with bounds. Parameters, names and evaluation are spectrafit-core's
    ``exp_over_linear``.

    The role is "peak": the curve is the signal, so background variants keep it. It has no
    centre and no width, so no seed builder applies.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak: the signal, kept by background variants.
        AMPLITUDE (ClassVar[str | None]): None: no parameter only scales the curve.
        SHAPE (ClassVar[tuple[str, ...]]): Empty, ``()``: no amplitude to gate them on.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['exp_over_linear']): Discriminator.
        id (str): Component id, unique within a model.
        rate (ParameterSpec): Rate of the exponential, per axis unit.
        lin_const (ParameterSpec): Constant term of the denominator, per value unit.
        lin_slope (ParameterSpec): Slope of the denominator, per value and axis unit.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-exp-over-linear"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = None
    SHAPE: ClassVar[tuple[str, ...]] = ()
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("rate", "inverse_axis"),
        ("lin_const", "inverse_value"),
        ("lin_slope", "inverse_value_axis"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("rate", rate_scale("rate")),
        ("lin_const", denominator_scale("lin_const")),
        ("lin_slope", denominator_scale("lin_slope")),
    )

    kind: Literal["exp_over_linear"] = "exp_over_linear"
    id: str = Field(pattern=_ID_PATTERN)
    rate: ParameterSpec
    lin_const: ParameterSpec
    lin_slope: ParameterSpec

    @property
    def ref(self) -> ExpOverLinearParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            ExpOverLinearParams[ParamRef]: One `ParamRef` per parameter.
        """
        return exp_over_linear_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> ExpOverLinearParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        A parameter without a cell raises `UnknownParameterError`.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            ExpOverLinearParams[FittedParameter]: One cell per parameter.
        """
        return exp_over_linear_values(self.id, cells)


class PowerLawBackground(BaseModel):
    """Power-law background ``amplitude * (offset + x)**(-1 / shape)``.

    The power-law background of an electron energy-loss spectrum below an ionisation edge,
    ``A * E**(-r)`` (R. F. Egerton, Electron Energy-Loss Spectroscopy in the Electron
    Microscope, 3rd ed., Springer 2011, doi 10.1007/978-1-4419-9583-4), here with the origin
    shifted by ``offset`` and the exponent written ``r = 1 / shape``: the model of the NIST
    StRD Bennett5 dataset (no DOI). ``shape`` -1 makes it the line
    ``amplitude * x + amplitude * offset``. At ``offset + x = 1`` the value is ``amplitude``;
    for ``offset + x <= 0`` the kernel is not a number, so keep ``offset`` above the negated
    axis minimum with a bound. ``shape`` 0 has no exponent: keep it away from 0 with a bound.
    Parameters, names and evaluation are spectrafit-core's ``power_law_offset``.

    The role is "background": background variants replace it. As for the other backgrounds,
    ``AMPLITUDE`` is None, so neither the stationarity exclusion nor the significance flag of
    a peak amplitude applies to ``amplitude``. The unit of ``amplitude`` depends on the fitted
    ``shape``: it is the value unit times the axis unit to the power ``1 / shape``.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Background.
        AMPLITUDE (ClassVar[str | None]): None: a background has no amplitude.
        SHAPE (ClassVar[tuple[str, ...]]): Empty, ``()``: no amplitude to gate them on.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['power_law_offset']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Scale, the value at ``offset + x = 1``.
        offset (ParameterSpec): Shift of the origin, in axis units.
        shape (ParameterSpec): Inverse of the negated exponent; not 0.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-power-law-offset"
    ROLE: ClassVar[Role] = "background"
    AMPLITUDE: ClassVar[str | None] = None
    SHAPE: ClassVar[tuple[str, ...]] = ()
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value_axis_to_inverse_shape"),
        ("offset", "axis"),
        ("shape", "dimensionless"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude", power_law_reach)),
        ("offset", pole_distance),
        ("shape", size_scale("shape")),
    )

    kind: Literal["power_law_offset"] = "power_law_offset"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    offset: ParameterSpec
    shape: ParameterSpec

    @property
    def ref(self) -> PowerLawOffsetParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            PowerLawOffsetParams[ParamRef]: One `ParamRef` per parameter.
        """
        return power_law_offset_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> PowerLawOffsetParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        A parameter without a cell raises `UnknownParameterError`.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            PowerLawOffsetParams[FittedParameter]: One cell per parameter.
        """
        return power_law_offset_values(self.id, cells)


class Pearson7Params[T](BaseModel):
    """The parameters of a Pearson VII peak, one cell of type ``T`` each.

    Attributes:
        amplitude (T): The amplitude parameter.
        center (T): The position parameter.
        sigma (T): The half width at half maximum.
        m (T): The shape exponent.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    center: T
    sigma: T
    m: T


class SplitPearson7Params[T](BaseModel):
    """The parameters of a split Pearson VII peak, one cell of type ``T`` each.

    Attributes:
        amplitude (T): The amplitude parameter.
        center (T): The position parameter.
        sigma_l (T): The half width at half maximum below the centre.
        sigma_r (T): The half width at half maximum above the centre.
        m_l (T): The shape exponent below the centre.
        m_r (T): The shape exponent above the centre.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    center: T
    sigma_l: T
    sigma_r: T
    m_l: T
    m_r: T


class MoffatParams[T](BaseModel):
    """The parameters of a Moffat peak, one cell of type ``T`` each.

    Attributes:
        amplitude (T): The amplitude parameter.
        center (T): The position parameter.
        sigma (T): The width parameter.
        beta (T): The wing exponent.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    center: T
    sigma: T
    beta: T


class StudentsTParams[T](BaseModel):
    """The parameters of a Student's t peak, one cell of type ``T`` each.

    Attributes:
        amplitude (T): The amplitude parameter.
        center (T): The position parameter.
        sigma (T): The scale parameter.
        nu (T): The degrees of freedom.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    center: T
    sigma: T
    nu: T


class SplitGaussianParams[T](BaseModel):
    """The parameters of a split Gaussian peak, one cell of type ``T`` each.

    Attributes:
        amplitude (T): The amplitude parameter.
        center (T): The position parameter.
        sigma_l (T): The standard deviation below the centre.
        sigma_r (T): The standard deviation above the centre.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    center: T
    sigma_l: T
    sigma_r: T


class SkewParams[T](BaseModel):
    """The parameters of a skewed or an exponentially modified Gaussian, one cell each.

    Attributes:
        amplitude (T): The amplitude parameter.
        center (T): The position parameter.
        sigma (T): The Gaussian standard deviation.
        gamma (T): The skew (skewed Gaussian) or the tail rate (exponentially modified).
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    center: T
    sigma: T
    gamma: T


def _refs_view[V: BaseModel](view: type[V], kind: str, component_id: str) -> V:
    """Fill a typed view with one `ParamRef` per field; the ``ref`` of the core peak kinds.

    Args:
        view (type[V]): The parametrised view, e.g. ``MoffatParams[ParamRef]``.
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        V: One `ParamRef` per field of the view.
    """
    cell = _ref_cell(kind, component_id)
    return view.model_validate({name: cell(name) for name in view.model_fields})


def _values_view[V: BaseModel](
    view: type[V], component_id: str, cells: Mapping[str, FittedParameter]
) -> V:
    """Fill a typed view with the fitted cells; the ``values`` of the core peak kinds.

    A field without a cell is an `UnknownParameterError` from the cell factory.

    Args:
        view (type[V]): The parametrised view, e.g. ``MoffatParams[FittedParameter]``.
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        V: One cell per field of the view.
    """
    cell = _value_cell(component_id, cells)
    return view.model_validate({name: cell(name) for name in view.model_fields})


class Pearson7Peak(BaseModel):
    """Pearson VII peak ``amplitude / (1 + z**2 (2**(1/m) - 1))**m``, ``z = (x - center) / sigma``.

    The Pearson type VII curve of K. Pearson, Phil. Trans. R. Soc. Lond. A 216, 429 (1916), in
    the height-normalised form of M. M. Hall Jr. et al., J. Appl. Cryst. 10, 66 (1977): the
    value at ``center`` is ``amplitude`` and ``sigma`` is the half width at half maximum for every
    ``m``. ``m = 1`` is the `LorentzianPeak`; ``m`` to infinity tends to a Gaussian. It is a
    Student's t density with ``2 m - 1`` degrees of freedom, rescaled, so the area is finite for
    ``m > 1/2``: ``amplitude * sigma * sqrt(pi) * Gamma(m - 1/2) / (Gamma(m) sqrt(2**(1/m) - 1))``.
    Parameters, names and evaluation are spectrafit-core's ``pearson7``.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['pearson7']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Height at the centre.
        center (ParameterSpec): Peak position.
        sigma (ParameterSpec): Half width at half maximum.
        m (ParameterSpec): Shape exponent, positive; 1 is the Lorentzian.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-pearson7"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma", "m")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma", "axis"),
        ("m", "dimensionless"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("center", width_scale("sigma")),
        ("sigma", width_scale("sigma")),
        ("m", size_scale("m")),
    )

    kind: Literal["pearson7"] = "pearson7"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec
    m: ParameterSpec

    @property
    def ref(self) -> Pearson7Params[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            Pearson7Params[ParamRef]: One `ParamRef` per parameter.
        """
        return _refs_view(Pearson7Params[ParamRef], self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> Pearson7Params[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        A parameter without a cell is an `UnknownParameterError` from the cell factory.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            Pearson7Params[FittedParameter]: One cell per parameter.
        """
        return _values_view(Pearson7Params[FittedParameter], self.id, cells)


class SplitPearson7Peak(BaseModel):
    """Split Pearson VII ``amplitude / (1 + z**2 (2**(1/m) - 1))**m``, width and ``m`` per side.

    A `Pearson7Peak` with ``z = (x - center) / (sigma_l if x < center else sigma_r)`` and
    ``m = m_l if x < center else m_r``. Split-type profile functions for asymmetric powder peaks:
    H. Toraya, Array-type universal profile function for powder pattern fitting, J. Appl. Cryst.
    23, 485 (1990), doi 10.1107/S002188989000704X. Both sides are ``amplitude`` at ``center``,
    so the curve is continuous there with slope 0 on both sides; its area is the mean of the two
    Pearson VII areas. Equal sides give the `Pearson7Peak`.
    Parameters, names and evaluation are spectrafit-core's ``split_pearson7``.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['split_pearson7']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Height at the centre.
        center (ParameterSpec): Peak position.
        sigma_l (ParameterSpec): Half width at half maximum below the centre.
        sigma_r (ParameterSpec): Half width at half maximum above the centre.
        m_l (ParameterSpec): Shape exponent below the centre.
        m_r (ParameterSpec): Shape exponent above the centre.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-split-pearson7"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma_l", "sigma_r", "m_l", "m_r")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma_l", "axis"),
        ("sigma_r", "axis"),
        ("m_l", "dimensionless"),
        ("m_r", "dimensionless"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("center", width_scale("sigma_l", "sigma_r")),
        ("sigma_l", width_scale("sigma_l")),
        ("sigma_r", width_scale("sigma_r")),
        ("m_l", size_scale("m_l")),
        ("m_r", size_scale("m_r")),
    )

    kind: Literal["split_pearson7"] = "split_pearson7"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma_l: ParameterSpec
    sigma_r: ParameterSpec
    m_l: ParameterSpec
    m_r: ParameterSpec

    @property
    def ref(self) -> SplitPearson7Params[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            SplitPearson7Params[ParamRef]: One `ParamRef` per parameter.
        """
        return _refs_view(SplitPearson7Params[ParamRef], self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> SplitPearson7Params[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        A parameter without a cell is an `UnknownParameterError` from the cell factory.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            SplitPearson7Params[FittedParameter]: One cell per parameter.
        """
        return _values_view(SplitPearson7Params[FittedParameter], self.id, cells)


class MoffatPeak(BaseModel):
    """Moffat peak ``amplitude / (1 + z**2)**beta`` with ``z = (x - center) / sigma``.

    The profile of A. F. J. Moffat, Astron. Astrophys. 3, 455 (1969), height-normalised: the
    value at ``center`` is ``amplitude``. ``beta = 1`` is the `LorentzianPeak`; a larger
    ``beta`` has lighter wings and, with ``sigma`` scaled as ``sqrt(beta)``, tends to a Gaussian.
    The half width at half maximum is ``sigma * sqrt(2**(1/beta) - 1)`` and the area, finite for
    ``beta > 1/2``, ``amplitude * sigma * sqrt(pi) * Gamma(beta - 1/2) / Gamma(beta)``.
    Parameters, names and evaluation are spectrafit-core's ``moffat``.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['moffat']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Height at the centre.
        center (ParameterSpec): Peak position.
        sigma (ParameterSpec): Width: the half width at half maximum when ``beta`` is 1.
        beta (ParameterSpec): Wing exponent, positive; 1 is the Lorentzian.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-moffat"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma", "beta")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma", "axis"),
        ("beta", "dimensionless"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("center", width_scale("sigma")),
        ("sigma", width_scale("sigma")),
        ("beta", size_scale("beta")),
    )

    kind: Literal["moffat"] = "moffat"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec
    beta: ParameterSpec

    @property
    def ref(self) -> MoffatParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            MoffatParams[ParamRef]: One `ParamRef` per parameter.
        """
        return _refs_view(MoffatParams[ParamRef], self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> MoffatParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        A parameter without a cell is an `UnknownParameterError` from the cell factory.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            MoffatParams[FittedParameter]: One cell per parameter.
        """
        return _values_view(MoffatParams[FittedParameter], self.id, cells)


class StudentsTPeak(BaseModel):
    """Student t peak ``amplitude / (1 + z**2 / nu)**((nu + 1) / 2)``, ``z = (x - center) / sigma``.

    The density of Student's t distribution ("Student", Biometrika 6, 1 (1908)) with location
    ``center``, scale ``sigma`` and ``nu`` degrees of freedom, height-normalised: the value at
    ``center`` is ``amplitude``. ``nu = 1`` is the `LorentzianPeak`; ``nu`` to infinity is the
    `GaussianPeak` of standard deviation ``sigma``. The area is ``amplitude`` over the density at
    the centre, ``amplitude * sigma * sqrt(nu pi) * Gamma(nu / 2) / Gamma((nu + 1) / 2)``.
    Parameters, names and evaluation are spectrafit-core's ``students_t``.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['students_t']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Height at the centre.
        center (ParameterSpec): Peak position.
        sigma (ParameterSpec): Scale of the distribution.
        nu (ParameterSpec): Degrees of freedom, positive; 1 is the Lorentzian.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-students-t"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma", "nu")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma", "axis"),
        ("nu", "dimensionless"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("center", width_scale("sigma")),
        ("sigma", width_scale("sigma")),
        ("nu", size_scale("nu")),
    )

    kind: Literal["students_t"] = "students_t"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec
    nu: ParameterSpec

    @property
    def ref(self) -> StudentsTParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            StudentsTParams[ParamRef]: One `ParamRef` per parameter.
        """
        return _refs_view(StudentsTParams[ParamRef], self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> StudentsTParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        A parameter without a cell is an `UnknownParameterError` from the cell factory.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            StudentsTParams[FittedParameter]: One cell per parameter.
        """
        return _values_view(StudentsTParams[FittedParameter], self.id, cells)


class LogNormalPeak(BaseModel):
    """Log-normal peak ``amplitude * exp(-ln(x / center)**2 / (2 sigma**2))`` for ``x > 0``, else 0.

    A Gaussian in ``ln x`` (E. Limpert, W. A. Stahel, M. Abbt, BioScience 51, 341 (2001)),
    height-normalised: its maximum, at ``x = center``, is ``amplitude``.
    ``sigma`` is a width in ``ln x``, a pure number, so the peak widens in proportion to
    ``center``; its full width at half maximum is ``2 center sinh(sigma sqrt(2 ln 2))``. The
    axis must be positive where the peak lies (``center > 0``); at ``x <= 0`` the value is 0. The
    area is ``amplitude * center * sigma * sqrt(2 pi) * exp(sigma**2 / 2)``. Parameters, names
    and evaluation are spectrafit-core's ``log_normal``.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['log_normal']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Height at the maximum.
        center (ParameterSpec): Position of the maximum, positive.
        sigma (ParameterSpec): Width in ``ln x``, dimensionless.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-log-normal"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma", "dimensionless"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("center", log_center_scale),
        ("sigma", width_scale("sigma")),
    )

    kind: Literal["log_normal"] = "log_normal"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec

    @property
    def ref(self) -> PeakParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            PeakParams[ParamRef]: One `ParamRef` per parameter.
        """
        return peak_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> PeakParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        A parameter without a cell is an `UnknownParameterError` from the cell factory.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            PeakParams[FittedParameter]: One cell per parameter.
        """
        return peak_values(self.id, cells)


class SplitGaussianPeak(BaseModel):
    """Split Gaussian ``amplitude * exp(-(x - center)**2 / (2 s**2))``, own width ``s`` per side.

    ``s = sigma_l if x < center else sigma_r``: the two-piece normal of J. F. Gibbons, S. Mylroie,
    Appl. Phys. Lett. 22, 568 (1973) (ion-implantation profiles; also called the bi-Gaussian).
    Both halves are ``amplitude`` at ``center``, so the curve and its first derivative are
    continuous. Equal widths give the `GaussianPeak`; the area is
    ``amplitude * sqrt(pi / 2) * (sigma_l + sigma_r)``. Parameters, names and evaluation are
    spectrafit-core's ``split_gaussian``.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['split_gaussian']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Height at the centre.
        center (ParameterSpec): Peak position.
        sigma_l (ParameterSpec): Standard deviation below the centre.
        sigma_r (ParameterSpec): Standard deviation above the centre.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-split-gaussian"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma_l", "sigma_r")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma_l", "axis"),
        ("sigma_r", "axis"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("center", width_scale("sigma_l", "sigma_r")),
        ("sigma_l", width_scale("sigma_l")),
        ("sigma_r", width_scale("sigma_r")),
    )

    kind: Literal["split_gaussian"] = "split_gaussian"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma_l: ParameterSpec
    sigma_r: ParameterSpec

    @property
    def ref(self) -> SplitGaussianParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            SplitGaussianParams[ParamRef]: One `ParamRef` per parameter.
        """
        return _refs_view(SplitGaussianParams[ParamRef], self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> SplitGaussianParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        A parameter without a cell is an `UnknownParameterError` from the cell factory.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            SplitGaussianParams[FittedParameter]: One cell per parameter.
        """
        return _values_view(SplitGaussianParams[FittedParameter], self.id, cells)


class SkewedGaussianPeak(BaseModel):
    """Skewed Gaussian ``amplitude * exp(-z**2 / 2) * (1 + erf(gamma z / sqrt 2))``.

    With ``z = (x - center) / sigma``: the skew-normal density of A. Azzalini, Scand. J.
    Statist. 12, 171 (1985), ``2 phi(z) Phi(gamma z) / sigma``, scaled so that the value at
    ``center`` is ``amplitude`` (``center`` is the location, not the maximum, which moves
    towards the longer tail). ``gamma = 0`` is the
    `GaussianPeak`; ``gamma > 0`` puts the tail above the centre, ``gamma < 0`` below. The area
    is ``amplitude * sigma * sqrt(2 pi)`` for every ``gamma``. Near ``gamma = 0`` the derivative
    by ``gamma`` is proportional to the one by ``center``, so a nearly symmetric peak leaves
    ``gamma`` poorly determined. Parameters, names and evaluation are spectrafit-core's
    ``skewed_gaussian``.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['skewed_gaussian']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Value at the centre.
        center (ParameterSpec): Location.
        sigma (ParameterSpec): Scale: the Gaussian standard deviation.
        gamma (ParameterSpec): Skew, dimensionless; 0 is the Gaussian.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-skewed-gaussian"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma", "gamma")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma", "axis"),
        ("gamma", "dimensionless"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("center", narrowed_scale("sigma", "gamma")),
        ("sigma", width_scale("sigma")),
        ("gamma", constant_scale(1.0)),
    )

    kind: Literal["skewed_gaussian"] = "skewed_gaussian"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec
    gamma: ParameterSpec

    @property
    def ref(self) -> SkewParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            SkewParams[ParamRef]: One `ParamRef` per parameter.
        """
        return _refs_view(SkewParams[ParamRef], self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> SkewParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        A parameter without a cell is an `UnknownParameterError` from the cell factory.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            SkewParams[FittedParameter]: One cell per parameter.
        """
        return _values_view(SkewParams[FittedParameter], self.id, cells)


class ExpGaussianPeak(BaseModel):
    """Gaussian of area ``amplitude`` convolved with a decay ``gamma * exp(-gamma t)``.

    The exponentially modified Gaussian
    ``amplitude * gamma / 2 * exp(gamma (center - x) + (gamma sigma)**2 / 2) *
    erfc((center + gamma sigma**2 - x) / (sigma sqrt 2))``, the peak of E. Grushka, Anal.
    Chem. 44, 1733 (1972): a normal density of mean ``center`` and standard deviation
    ``sigma`` convolved with an exponential of rate ``gamma`` (mean ``1 / gamma``), tailing
    to higher ``x``. Unlike the other peaks it is area-normalised: ``amplitude`` is the area,
    not the height, and neither the maximum nor its position is a parameter (the mean is
    ``center + 1 / gamma``). ``gamma`` to infinity is the Gaussian of area ``amplitude``;
    ``gamma`` to 0 spreads the peak out and flattens it to 0. Parameters, names and evaluation
    are spectrafit-core's ``exp_gaussian`` (an overflow-free form for large ``gamma sigma``).

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['exp_gaussian']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Area under the peak.
        center (ParameterSpec): Mean of the Gaussian part.
        sigma (ParameterSpec): Standard deviation of the Gaussian part.
        gamma (ParameterSpec): Rate of the exponential tail, per axis unit, positive.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-exp-gaussian"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma", "gamma")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value_times_axis"),
        ("center", "axis"),
        ("sigma", "axis"),
        ("gamma", "per_axis"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude", modified_area_reach)),
        ("center", width_scale("sigma")),
        ("sigma", width_scale("sigma")),
        ("gamma", modified_rate_scale),
    )

    kind: Literal["exp_gaussian"] = "exp_gaussian"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec
    gamma: ParameterSpec

    @property
    def ref(self) -> SkewParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            SkewParams[ParamRef]: One `ParamRef` per parameter.
        """
        return _refs_view(SkewParams[ParamRef], self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> SkewParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        A parameter without a cell is an `UnknownParameterError` from the cell factory.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            SkewParams[FittedParameter]: One cell per parameter.
        """
        return _values_view(SkewParams[FittedParameter], self.id, cells)


class SaturationParams[T](BaseModel):
    """The parameters of a saturating curve (exponential or power law), one cell each.

    Attributes:
        amplitude (T): The plateau the curve approaches.
        rate (T): The rate parameter.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    rate: T


class Mgh09Params[T](BaseModel):
    """The parameters of the MGH09 rational function, one cell of type ``T`` each.

    Attributes:
        amplitude (T): The scale ``b1``.
        num_lin (T): The coefficient of ``x`` in the numerator, ``b2``.
        den_lin (T): The coefficient of ``x`` in the denominator, ``b3``.
        den_const (T): The constant of the denominator, ``b4``.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    num_lin: T
    den_lin: T
    den_const: T


class RationalCubicParams[T](BaseModel):
    """The parameters of a rational cubic over cubic, one cell of type ``T`` each.

    Attributes:
        a0 (T): Constant of the numerator.
        a1 (T): Coefficient of ``x`` in the numerator.
        a2 (T): Coefficient of ``x**2`` in the numerator.
        a3 (T): Coefficient of ``x**3`` in the numerator.
        b1 (T): Coefficient of ``x`` in the denominator.
        b2 (T): Coefficient of ``x**2`` in the denominator.
        b3 (T): Coefficient of ``x**3`` in the denominator.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    a0: T
    a1: T
    a2: T
    a3: T
    b1: T
    b2: T
    b3: T


type SaturationRefs = SaturationParams[ParamRef]
"""The references of a saturating curve."""

type SaturationValues = SaturationParams[FittedParameter]
"""The fitted cells of a saturating curve."""

type Mgh09Refs = Mgh09Params[ParamRef]
"""The references of an MGH09 rational."""

type Mgh09Values = Mgh09Params[FittedParameter]
"""The fitted cells of an MGH09 rational."""

type RationalCubicRefs = RationalCubicParams[ParamRef]
"""The references of a rational cubic."""

type RationalCubicValues = RationalCubicParams[FittedParameter]
"""The fitted cells of a rational cubic."""

_RATIONAL_CUBIC = ("a0", "a1", "a2", "a3", "b1", "b2", "b3")
"""The parameters of the rational cubic, in core's order."""


def saturation_refs(kind: str, component_id: str) -> SaturationRefs:
    """Give the typed references of a saturating component; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        SaturationRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return SaturationParams[ParamRef](amplitude=cell("amplitude"), rate=cell("rate"))


def saturation_values(component_id: str, cells: Mapping[str, FittedParameter]) -> SaturationValues:
    """Give the fitted cells of a saturating component; ``values`` delegates here.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        SaturationValues: One cell per parameter.

    Raises:
        UnknownParameterError: If a parameter has no cell.
    """  # noqa: DOC502  # raised by the cell factory
    cell = _value_cell(component_id, cells)
    return SaturationParams[FittedParameter](amplitude=cell("amplitude"), rate=cell("rate"))


def mgh09_refs(kind: str, component_id: str) -> Mgh09Refs:
    """Give the typed references of an MGH09 rational; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        Mgh09Refs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return Mgh09Params[ParamRef](
        amplitude=cell("amplitude"),
        num_lin=cell("num_lin"),
        den_lin=cell("den_lin"),
        den_const=cell("den_const"),
    )


def mgh09_values(component_id: str, cells: Mapping[str, FittedParameter]) -> Mgh09Values:
    """Give the fitted cells of an MGH09 rational; ``values`` delegates here.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        Mgh09Values: One cell per parameter.

    Raises:
        UnknownParameterError: If a parameter has no cell.
    """  # noqa: DOC502  # raised by the cell factory
    cell = _value_cell(component_id, cells)
    return Mgh09Params[FittedParameter](
        amplitude=cell("amplitude"),
        num_lin=cell("num_lin"),
        den_lin=cell("den_lin"),
        den_const=cell("den_const"),
    )


def rational_cubic_refs(kind: str, component_id: str) -> RationalCubicRefs:
    """Give the typed references of a rational cubic; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        RationalCubicRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return RationalCubicParams[ParamRef].model_validate(
        {name: cell(name) for name in _RATIONAL_CUBIC}
    )


def rational_cubic_values(
    component_id: str, cells: Mapping[str, FittedParameter]
) -> RationalCubicValues:
    """Give the fitted cells of a rational cubic; ``values`` delegates here.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        RationalCubicValues: One cell per parameter.

    Raises:
        UnknownParameterError: If a parameter has no cell.
    """  # noqa: DOC502  # raised by the cell factory
    cell = _value_cell(component_id, cells)
    return RationalCubicParams[FittedParameter].model_validate(
        {name: cell(name) for name in _RATIONAL_CUBIC}
    )


class Mgh09Rational(BaseModel):
    """Kowalik-Osborne rational ``amplitude * (x**2 + num_lin x) / (x**2 + den_lin x + den_const)``.

    The rational function of J. S. Kowalik and M. R. Osborne, Methods for Unconstrained
    Optimization Problems (Elsevier North-Holland, as the StRD file cites it), a test problem of
    J. J. Moré, B. S. Garbow and K. E. Hillstrom, ACM Trans. Math. Softw. 7, 17 (1981), and the
    model of the NIST StRD set MGH09: ``amplitude``, ``num_lin``,
    ``den_lin`` and ``den_const`` are its ``b1`` to ``b4``. It is 0 at ``x = 0`` and tends to
    ``amplitude`` for large ``|x|``. The denominator has no real root when
    ``den_lin**2 < 4 den_const``; at a root core returns NaN.
    Parameters, names and evaluation are spectrafit-core's ``mgh09_rational``.

    The role is "background": the curve has no centre and no width, so it is neither a peak nor an
    edge, and a background variant may replace it like a polynomial.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Background.
        AMPLITUDE (ClassVar[str | None]): Name of the parameter that scales the curve.
        SHAPE (ClassVar[tuple[str, ...]]): The parameters the data cannot see at zero scale.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['mgh09_rational']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Scale, the limit for large ``|x|``.
        num_lin (ParameterSpec): Coefficient of ``x`` in the numerator.
        den_lin (ParameterSpec): Coefficient of ``x`` in the denominator.
        den_const (ParameterSpec): Constant of the denominator.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-mgh09-rational"
    ROLE: ClassVar[Role] = "background"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("num_lin", "den_lin", "den_const")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("num_lin", "axis"),
        ("den_lin", "axis"),
        ("den_const", "axis_squared"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("num_lin", mgh09_scale("num_lin")),
        ("den_lin", mgh09_scale("den_lin")),
        ("den_const", mgh09_scale("den_const")),
    )

    kind: Literal["mgh09_rational"] = "mgh09_rational"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    num_lin: ParameterSpec
    den_lin: ParameterSpec
    den_const: ParameterSpec

    @property
    def ref(self) -> Mgh09Params[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            Mgh09Params[ParamRef]: One `ParamRef` per parameter.
        """
        return mgh09_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> Mgh09Params[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            Mgh09Params[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return mgh09_values(self.id, cells)


class RationalCubic(BaseModel):
    """Rational cubic ``(a0 + a1 x + a2 x**2 + a3 x**3) / (1 + b1 x + b2 x**2 + b3 x**3)``.

    The rational-function class of the NIST StRD sets Thurber and Hahn1 (cubic over cubic) and
    Kirby2 (quadratic over quadratic: ``a3`` and ``b3`` fixed at 0); a Padé-type form,
    G. A. Baker and P. Graves-Morris, Padé Approximants, 2nd ed. (Cambridge University Press,
    1996). The denominator's constant is 1, so no coefficient is redundant. A cubic denominator
    (``b3 != 0``) has a real root somewhere; at a root core returns NaN, so the data must lie
    on one side of it. Parameters, names and evaluation are spectrafit-core's
    ``rational_cubic``.

    The role is "background": the curve has no centre and no width, so it is neither a peak nor an
    edge; no single parameter scales it, so it has no amplitude.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Background.
        AMPLITUDE (ClassVar[str | None]): None: no one parameter scales the curve.
        SHAPE (ClassVar[tuple[str, ...]]): Empty, ``()``.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['rational_cubic']): Discriminator.
        id (str): Component id, unique within a model.
        a0 (ParameterSpec): Constant of the numerator, the value at ``x = 0``.
        a1 (ParameterSpec): Coefficient of ``x`` in the numerator.
        a2 (ParameterSpec): Coefficient of ``x**2`` in the numerator.
        a3 (ParameterSpec): Coefficient of ``x**3`` in the numerator.
        b1 (ParameterSpec): Coefficient of ``x`` in the denominator.
        b2 (ParameterSpec): Coefficient of ``x**2`` in the denominator.
        b3 (ParameterSpec): Coefficient of ``x**3`` in the denominator.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-rational-cubic"
    ROLE: ClassVar[Role] = "background"
    AMPLITUDE: ClassVar[str | None] = None
    SHAPE: ClassVar[tuple[str, ...]] = ()
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("a0", "value"),
        ("a1", "value_per_axis"),
        ("a2", "value_per_axis_squared"),
        ("a3", "value_per_axis_cubed"),
        ("b1", "per_axis"),
        ("b2", "per_axis_squared"),
        ("b3", "per_axis_cubed"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("a0", linear_scale("a0", axis_power_reach(0))),
        ("a1", linear_scale("a1", axis_power_reach(1))),
        ("a2", linear_scale("a2", axis_power_reach(2))),
        ("a3", linear_scale("a3", axis_power_reach(3))),
        ("b1", cubic_denominator_scale(1)),
        ("b2", cubic_denominator_scale(2)),
        ("b3", cubic_denominator_scale(3)),
    )

    kind: Literal["rational_cubic"] = "rational_cubic"
    id: str = Field(pattern=_ID_PATTERN)
    a0: ParameterSpec
    a1: ParameterSpec
    a2: ParameterSpec
    a3: ParameterSpec
    b1: ParameterSpec
    b2: ParameterSpec
    b3: ParameterSpec

    @property
    def ref(self) -> RationalCubicParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            RationalCubicParams[ParamRef]: One `ParamRef` per parameter.
        """
        return rational_cubic_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> RationalCubicParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            RationalCubicParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return rational_cubic_values(self.id, cells)


class PowerSaturation(BaseModel):
    """Power-law saturation ``amplitude * (1 - (1 + rate x / 2)**-2)`` (NIST StRD Misra1b).

    The monomolecular-adsorption model of D. Misra, NIST (1978), dental research adsorption
    study, as certified in the NIST StRD set Misra1b: ``amplitude`` and ``rate`` are its ``b1``
    and ``b2``. It is 0 at ``x = 0``, has slope ``amplitude * rate`` there and approaches
    ``amplitude`` as ``rate x`` grows; it has a pole at ``x = -2 / rate``. Parameters, names
    and evaluation are spectrafit-core's ``power_saturation``.

    The role is "background": the curve has no centre and no width, so it is neither a peak nor an
    edge.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Background.
        AMPLITUDE (ClassVar[str | None]): Name of the parameter that scales the curve.
        SHAPE (ClassVar[tuple[str, ...]]): The parameters the data cannot see at zero scale.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['power_saturation']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): The plateau.
        rate (ParameterSpec): The rate, in inverse axis units.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-power-saturation"
    ROLE: ClassVar[Role] = "background"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("rate",)
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("rate", "per_axis"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("rate", rate_scale("rate")),
    )

    kind: Literal["power_saturation"] = "power_saturation"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    rate: ParameterSpec

    @property
    def ref(self) -> SaturationParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            SaturationParams[ParamRef]: One `ParamRef` per parameter.
        """
        return saturation_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> SaturationParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            SaturationParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return saturation_values(self.id, cells)


class SaturatingExponential(BaseModel):
    """Saturating exponential ``amplitude * (1 - exp(-rate x))`` (NIST StRD BoxBOD, Misra1a).

    First-order approach to a plateau, the biochemical-oxygen-demand model of G. E. P. Box,
    W. G. Hunter and J. S. Hunter, Statistics for Experimenters (Wiley, 1978), pp. 483-487, and
    the model of the NIST StRD sets BoxBOD and Misra1a: ``amplitude`` and ``rate`` are their
    ``b1`` and ``b2``. It is 0 at ``x = 0``, has slope ``amplitude * rate`` there and
    approaches ``amplitude`` as ``rate x`` grows. Parameters, names and evaluation are
    spectrafit-core's ``saturating_exponential``.

    The role is "background": the curve has no centre and no width, so it is neither a peak nor an
    edge.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Background.
        AMPLITUDE (ClassVar[str | None]): Name of the parameter that scales the curve.
        SHAPE (ClassVar[tuple[str, ...]]): The parameters the data cannot see at zero scale.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['saturating_exponential']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): The plateau.
        rate (ParameterSpec): The rate, in inverse axis units.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-saturating-exponential"
    ROLE: ClassVar[Role] = "background"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("rate",)
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("rate", "per_axis"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("rate", rate_scale("rate")),
    )

    kind: Literal["saturating_exponential"] = "saturating_exponential"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    rate: ParameterSpec

    @property
    def ref(self) -> SaturationParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            SaturationParams[ParamRef]: One `ParamRef` per parameter.
        """
        return saturation_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> SaturationParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            SaturationParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return saturation_values(self.id, cells)


class FanoParams[T](BaseModel):
    """The parameters of a Fano resonance, one cell of type ``T`` each.

    Attributes:
        amplitude (T): The scale parameter.
        center (T): The resonance position.
        gamma (T): The half width.
        q (T): The asymmetry parameter.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    center: T
    gamma: T
    q: T


class BreitWignerParams[T](BaseModel):
    """The parameters of a Breit-Wigner-Fano resonance, one cell of type ``T`` each.

    Attributes:
        amplitude (T): The scale parameter.
        center (T): The resonance position.
        sigma (T): The full width.
        q (T): The asymmetry parameter.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    center: T
    sigma: T
    q: T


class AsymIrParams[T](BaseModel):
    """The parameters of an asymmetric infrared band, one cell of type ``T`` each.

    Attributes:
        amplitude (T): The Gaussian scale.
        center (T): The band position.
        sigma (T): The Gaussian standard deviation.
        k (T): The steepness of the logistic factor.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    amplitude: T
    center: T
    sigma: T
    k: T


class CauchyParams[T](BaseModel):
    """The coefficients of a Cauchy dispersion curve, one cell of type ``T`` each.

    Attributes:
        a (T): The constant term.
        b (T): The coefficient of ``x**-2``.
        c (T): The coefficient of ``x**-4``.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    a: T
    b: T
    c: T


type FanoRefs = FanoParams[ParamRef]
"""The references of a Fano resonance."""

type FanoValues = FanoParams[FittedParameter]
"""The fitted cells of a Fano resonance."""

type BreitWignerRefs = BreitWignerParams[ParamRef]
"""The references of a Breit-Wigner-Fano line."""

type BreitWignerValues = BreitWignerParams[FittedParameter]
"""The fitted cells of a Breit-Wigner-Fano line."""

type AsymIrRefs = AsymIrParams[ParamRef]
"""The references of an asymmetric band."""

type AsymIrValues = AsymIrParams[FittedParameter]
"""The fitted cells of an asymmetric band."""

type CauchyRefs = CauchyParams[ParamRef]
"""The references of a Cauchy dispersion curve."""

type CauchyValues = CauchyParams[FittedParameter]
"""The fitted cells of a Cauchy dispersion curve."""


def fano_refs(kind: str, component_id: str) -> FanoRefs:
    """Give the typed references of a Fano component; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        FanoRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return FanoParams[ParamRef](
        amplitude=cell("amplitude"), center=cell("center"), gamma=cell("gamma"), q=cell("q")
    )


def fano_values(component_id: str, cells: Mapping[str, FittedParameter]) -> FanoValues:
    """Give the fitted cells of a Fano component; ``values`` delegates here.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        FanoValues: One cell per parameter.

    Raises:
        UnknownParameterError: If a parameter has no cell.
    """  # noqa: DOC502  # raised by the cell factory
    cell = _value_cell(component_id, cells)
    return FanoParams[FittedParameter](
        amplitude=cell("amplitude"), center=cell("center"), gamma=cell("gamma"), q=cell("q")
    )


def breit_wigner_refs(kind: str, component_id: str) -> BreitWignerRefs:
    """Give the typed references of a Breit-Wigner-Fano component; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        BreitWignerRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return BreitWignerParams[ParamRef](
        amplitude=cell("amplitude"), center=cell("center"), sigma=cell("sigma"), q=cell("q")
    )


def breit_wigner_values(
    component_id: str, cells: Mapping[str, FittedParameter]
) -> BreitWignerValues:
    """Give the fitted cells of a Breit-Wigner-Fano component; ``values`` delegates here.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        BreitWignerValues: One cell per parameter.

    Raises:
        UnknownParameterError: If a parameter has no cell.
    """  # noqa: DOC502  # raised by the cell factory
    cell = _value_cell(component_id, cells)
    return BreitWignerParams[FittedParameter](
        amplitude=cell("amplitude"), center=cell("center"), sigma=cell("sigma"), q=cell("q")
    )


def asym_ir_refs(kind: str, component_id: str) -> AsymIrRefs:
    """Give the typed references of an asymmetric infrared band; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        AsymIrRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return AsymIrParams[ParamRef](
        amplitude=cell("amplitude"), center=cell("center"), sigma=cell("sigma"), k=cell("k")
    )


def asym_ir_values(component_id: str, cells: Mapping[str, FittedParameter]) -> AsymIrValues:
    """Give the fitted cells of an asymmetric infrared band; ``values`` delegates here.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        AsymIrValues: One cell per parameter.

    Raises:
        UnknownParameterError: If a parameter has no cell.
    """  # noqa: DOC502  # raised by the cell factory
    cell = _value_cell(component_id, cells)
    return AsymIrParams[FittedParameter](
        amplitude=cell("amplitude"), center=cell("center"), sigma=cell("sigma"), k=cell("k")
    )


def cauchy_refs(kind: str, component_id: str) -> CauchyRefs:
    """Give the typed references of a Cauchy dispersion curve; ``ref`` delegates here.

    Args:
        kind (str): Component kind.
        component_id (str): Component id.

    Returns:
        CauchyRefs: One `ParamRef` per parameter.
    """
    cell = _ref_cell(kind, component_id)
    return CauchyParams[ParamRef](a=cell("a"), b=cell("b"), c=cell("c"))


def cauchy_values(component_id: str, cells: Mapping[str, FittedParameter]) -> CauchyValues:
    """Give the fitted cells of a Cauchy dispersion curve; ``values`` delegates here.

    Args:
        component_id (str): Component id, for the message.
        cells (Mapping[str, FittedParameter]): Fitted cells by unqualified parameter name.

    Returns:
        CauchyValues: One cell per parameter.

    Raises:
        UnknownParameterError: If a parameter has no cell.
    """  # noqa: DOC502  # raised by the cell factory
    cell = _value_cell(component_id, cells)
    return CauchyParams[FittedParameter](a=cell("a"), b=cell("b"), c=cell("c"))


class FanoResonance(BaseModel):
    """Fano resonance ``amplitude * (q + e)**2 / (1 + e**2)`` with ``e = (x - center) / gamma``.

    The line shape of a discrete state that interferes with a continuum, U. Fano, Phys. Rev.
    124, 1866 (1961), in spectrafit-core's ``fano`` form: ``gamma`` is the half width, ``q``
    the asymmetry. ``amplitude`` is a scale, not the height: the value is ``amplitude * q**2``
    at ``center``, the maximum ``amplitude * (1 + q**2)`` at ``e = 1 / q``, the zero at
    ``e = -q``, and the curve tends to ``amplitude`` on both sides, so the resonance carries
    its own continuum level. A large ``|q|`` gives a Lorentzian of height ``amplitude * q**2``;
    ``q`` and ``-q`` are mirror images about ``center``. The area above the continuum level
    is ``amplitude * pi * gamma * (q**2 - 1)`` (principal value).

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['fano']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Scale: the continuum level far from the resonance.
        center (ParameterSpec): Resonance position.
        gamma (ParameterSpec): Half width.
        q (ParameterSpec): Fano asymmetry parameter.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-fano"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "gamma", "q")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("gamma", "axis"),
        ("q", "dimensionless"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude", resonance_reach)),
        ("center", width_scale("gamma")),
        ("gamma", width_scale("gamma")),
        ("q", raised_scale("q")),
    )

    kind: Literal["fano"] = "fano"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    gamma: ParameterSpec
    q: ParameterSpec

    @property
    def ref(self) -> FanoParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            FanoParams[ParamRef]: One `ParamRef` per parameter.
        """
        return fano_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> FanoParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            FanoParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return fano_values(self.id, cells)


class BreitWignerFano(BaseModel):
    """Breit-Wigner-Fano line ``amplitude * (q g + (x - center))**2 / (g**2 + (x - center)**2)``.

    The Breit-Wigner resonance (G. Breit, E. Wigner, Phys. Rev. 49, 519 (1936)) with Fano's
    interference term, as used for the G band of disordered carbon (A. C. Ferrari,
    J. Robertson, Phys. Rev. B 61, 14095 (2000)), in spectrafit-core's ``breit_wigner`` form:
    ``g = sigma / 2``, so ``sigma`` is the full width and ``q`` the asymmetry. With
    ``gamma = sigma / 2`` it is the `FanoResonance` exactly; ``amplitude`` is a scale (the
    value at ``center`` is ``amplitude * q**2``, the level far away ``amplitude``).

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['breit_wigner']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Scale: the level far from the resonance.
        center (ParameterSpec): Resonance position.
        sigma (ParameterSpec): Full width, twice the half width ``g``.
        q (ParameterSpec): Asymmetry parameter.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-breit-wigner"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma", "q")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma", "axis"),
        ("q", "dimensionless"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude", resonance_reach)),
        ("center", width_scale("sigma")),
        ("sigma", width_scale("sigma")),
        ("q", raised_scale("q")),
    )

    kind: Literal["breit_wigner"] = "breit_wigner"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec
    q: ParameterSpec

    @property
    def ref(self) -> BreitWignerParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            BreitWignerParams[ParamRef]: One `ParamRef` per parameter.
        """
        return breit_wigner_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> BreitWignerParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            BreitWignerParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return breit_wigner_values(self.id, cells)


class DoniachSunjicPeak(BaseModel):
    """Doniach-Sunjic core-level line ``amplitude * cos(phi) / (1 + u**2)**((1 - gamma) / 2)``.

    The photoemission line of a core hole screened by the conduction electrons of a metal,
    S. Doniach, M. Sunjic, J. Phys. C 3, 285 (1970), in spectrafit-core's ``doniach_sunjic``
    form: ``u = (x - center) / sigma``, ``phi = pi gamma / 2 + (1 - gamma) arctan(u)``, with
    the area factor of the paper folded into ``amplitude``. ``sigma`` is the lifetime half
    width and ``gamma`` the singularity (asymmetry) index, kept in [0, 1) with bounds.
    ``gamma = 0`` is the `LorentzianPeak` exactly; for ``gamma > 0`` the value at ``center`` is
    ``amplitude * cos(pi gamma / 2)``, the maximum moves off ``center``, and the tail toward
    lower ``x`` falls only as ``|u|**(gamma - 1)``, so the area is infinite.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['doniach_sunjic']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Scale; the height at ``center`` for ``gamma = 0``.
        center (ParameterSpec): Line position.
        sigma (ParameterSpec): Lifetime half width.
        gamma (ParameterSpec): Asymmetry index, 0 to below 1.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-doniach-sunjic"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma", "gamma")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma", "axis"),
        ("gamma", "dimensionless"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("center", width_scale("sigma")),
        ("sigma", width_scale("sigma")),
        ("gamma", constant_scale(1.0)),
    )

    kind: Literal["doniach_sunjic"] = "doniach_sunjic"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec
    gamma: ParameterSpec

    @property
    def ref(self) -> VoigtParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            VoigtParams[ParamRef]: One `ParamRef` per parameter; the parameter names are
                those of the true Voigt, so the view is shared.
        """
        return voigt_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> VoigtParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            VoigtParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return voigt_values(self.id, cells)


class HarmonicOscillatorBand(BaseModel):
    """Damped harmonic oscillator band ``amplitude / ((center**2 - x**2)**2 + (sigma x)**2)``.

    The squared response magnitude of a driven, damped (Lorentz) oscillator, C. F. Bohren, D. R.
    Huffman, Absorption and Scattering of Light by Small Particles, Wiley (1983), doi
    10.1002/9783527618156, in spectrafit-core's ``harmonic_ir`` form: ``center`` is the
    resonance frequency and ``sigma`` the damping rate. ``amplitude`` is a scale, not the
    height: the value at ``x = center`` is ``amplitude / (sigma center)**2``. Close to a sharp
    resonance (``sigma << center``) the band is a Lorentzian of half width ``sigma / 2``; it is
    even in ``x``, so it has a mirror band at ``-center``. The unit of ``amplitude`` is the
    value unit times the fourth power of the axis unit.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['harmonic_ir']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Scale; value times axis to the fourth.
        center (ParameterSpec): Resonance frequency.
        sigma (ParameterSpec): Damping rate, the full width of the band near a sharp resonance.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-harmonic-ir"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value_axis_fourth"),
        ("center", "axis"),
        ("sigma", "axis"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude", oscillator_reach)),
        ("center", oscillator_scale),
        ("sigma", oscillator_scale),
    )

    kind: Literal["harmonic_ir"] = "harmonic_ir"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec

    @property
    def ref(self) -> PeakParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            PeakParams[ParamRef]: One `ParamRef` per parameter.
        """
        return peak_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> PeakParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            PeakParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return peak_values(self.id, cells)


class AsymmetricBand(BaseModel):
    """Asymmetric band ``amplitude * G / (1 + exp(-k (x - center)))``, a Gaussian by a logistic.

    spectrafit-core's ``asym_ir``: a Gaussian ``G = exp(-(x - center)**2 / (2 sigma**2))`` times a
    logistic factor of steepness ``k`` that shifts weight to the side ``k`` points at. It is a
    symmetric density perturbed by a symmetric distribution function, A. Azzalini,
    A. Capitanio, J. R. Stat. Soc. B 65, 367 (2003), so its area is
    ``amplitude * sigma * sqrt(2 pi) / 2`` for every ``k``. The value at ``center`` is
    ``amplitude / 2``; ``k = 0`` is a `GaussianPeak` of height ``amplitude / 2`` and ``k`` to
    ``-k`` mirrors it about ``center``. core caps the logistic exponent ``-k (x - center)`` at 50,
    so far on the suppressed side the band is ``G exp(-50)`` times ``amplitude`` instead of
    smaller; that changes the value by at most ``2e-22 * amplitude``. This is not the
    sigmoidal-width band of Stancik and Brauns (2008).

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Peak.
        AMPLITUDE (ClassVar[str | None]): Name of the amplitude parameter.
        SHAPE (ClassVar[tuple[str, ...]]): Shape parameters.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['asym_ir']): Discriminator.
        id (str): Component id, unique within a model.
        amplitude (ParameterSpec): Gaussian scale, twice the value at ``center``.
        center (ParameterSpec): Band position.
        sigma (ParameterSpec): Gaussian standard deviation.
        k (ParameterSpec): Steepness of the logistic factor, in inverse axis units.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-asym-ir"
    ROLE: ClassVar[Role] = "peak"
    AMPLITUDE: ClassVar[str | None] = "amplitude"
    SHAPE: ClassVar[tuple[str, ...]] = ("center", "sigma", "k")
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("amplitude", "value"),
        ("center", "axis"),
        ("sigma", "axis"),
        ("k", "per_axis"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("amplitude", linear_scale("amplitude")),
        ("center", asymmetric_center_scale),
        ("sigma", width_scale("sigma")),
        ("k", inverse_scale("sigma")),
    )

    kind: Literal["asym_ir"] = "asym_ir"
    id: str = Field(pattern=_ID_PATTERN)
    amplitude: ParameterSpec
    center: ParameterSpec
    sigma: ParameterSpec
    k: ParameterSpec

    @property
    def ref(self) -> AsymIrParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            AsymIrParams[ParamRef]: One `ParamRef` per parameter.
        """
        return asym_ir_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> AsymIrParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            AsymIrParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return asym_ir_values(self.id, cells)


class CauchyDispersion(BaseModel):
    """Cauchy dispersion curve ``a + b / x**2 + c / x**4``, 0 at ``x <= 0``.

    Cauchy's empirical refractive index of a transparent medium against the wavelength
    ``x`` (M. Born, E. Wolf, Principles of Optics, 7th ed., Cambridge University Press 1999,
    doi 10.1017/CBO9781139644181), in spectrafit-core's ``cauchy_dispersion`` form. The axis
    must be a positive wavelength: spectrafit-core sets the value, and every derivative, to 0 at
    ``x <= 0``. The curve is the whole model of a dispersion measurement, not a peak; its role
    is background, as a smooth curve without an amplitude, so it has no seed. The parameter names
    ``a``, ``b``, ``c`` are core's.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        ROLE (ClassVar[Role]): Background.
        AMPLITUDE (ClassVar[str | None]): None: the curve has no amplitude.
        SHAPE (ClassVar[tuple[str, ...]]): Empty, ``()``: no parameter is a shape parameter.
        DIMENSIONS (ClassVar[tuple[tuple[str, Dimension], ...]]): The dimension of each
            parameter, from which its unit is derived.
        FEATURE_SCALES (ClassVar[tuple[tuple[str, FeatureScale | None], ...]]): The change of
            each parameter over which the curve changes; None if it has no length.
        kind (Literal['cauchy_dispersion']): Discriminator.
        id (str): Component id, unique within a model.
        a (ParameterSpec): The value at infinite wavelength.
        b (ParameterSpec): Coefficient of ``x**-2``; value times axis squared.
        c (ParameterSpec): Coefficient of ``x**-4``; value times axis to the fourth.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    METHOD_ID: ClassVar[str] = "lineshape-cauchy-dispersion"
    ROLE: ClassVar[Role] = "background"
    AMPLITUDE: ClassVar[str | None] = None
    SHAPE: ClassVar[tuple[str, ...]] = ()
    DIMENSIONS: ClassVar[tuple[tuple[str, Dimension], ...]] = (
        ("a", "value"),
        ("b", "value_axis_squared"),
        ("c", "value_axis_fourth"),
    )
    FEATURE_SCALES: ClassVar[tuple[tuple[str, FeatureScale | None], ...]] = (
        ("a", linear_scale("a", axis_power_reach(0))),
        ("b", linear_scale("b", axis_power_reach(-2))),
        ("c", linear_scale("c", axis_power_reach(-4))),
    )

    kind: Literal["cauchy_dispersion"] = "cauchy_dispersion"
    id: str = Field(pattern=_ID_PATTERN)
    a: ParameterSpec
    b: ParameterSpec
    c: ParameterSpec

    @property
    def ref(self) -> CauchyParams[ParamRef]:
        """Give the typed references to the parameters of this component.

        Returns:
            CauchyParams[ParamRef]: One `ParamRef` per parameter.
        """
        return cauchy_refs(self.kind, self.id)

    def values(self, cells: Mapping[str, FittedParameter]) -> CauchyParams[FittedParameter]:
        """Give the fitted cells of this component as a typed view.

        Args:
            cells (Mapping[str, FittedParameter]): The fitted cells by unqualified name.

        Returns:
            CauchyParams[FittedParameter]: One cell per parameter.

        Raises:
            UnknownParameterError: If a parameter has no cell.
        """  # noqa: DOC502  # raised by the cell factory
        return cauchy_values(self.id, cells)


type ComponentModel = (
    GaussianPeak
    | LorentzianPeak
    | ArctanStep
    | LinearBackground
    | ConstantBackground
    | QuadraticBackground
    | ErfcStep
    | PseudoVoigtPeak
    | TrueVoigtPeak
    | TanhStep
    | GeneralisedLogistic
    | TaucEdge
    | DoubleExponentialDecay
    | KwwDecay
    | ExpOverLinear
    | PowerLawBackground
    | Pearson7Peak
    | SplitPearson7Peak
    | MoffatPeak
    | StudentsTPeak
    | LogNormalPeak
    | SplitGaussianPeak
    | SkewedGaussianPeak
    | ExpGaussianPeak
    | Mgh09Rational
    | RationalCubic
    | PowerSaturation
    | SaturatingExponential
    | FanoResonance
    | BreitWignerFano
    | DoniachSunjicPeak
    | HarmonicOscillatorBand
    | AsymmetricBand
    | CauchyDispersion
)
"""Any component class, for annotations that take one component without a discriminator."""

type Component = Annotated[ComponentModel, Field(discriminator="kind")]
"""One model component; the union grows with the line shapes SpectraFit 2 exposes."""


def _no_ties(ties: tuple[AnyTie, ...]) -> bool:
    """Tell whether a model has no ties, so its serialized body leaves the field out.

    Args:
        ties (tuple[AnyTie, ...]): The ties of a model.

    Returns:
        bool: True for ``()``: a model without ties is written without the ``ties`` field.
    """
    return not ties


class FitModel(BaseModel):
    """A model: components summed, each with unique id.

    Attributes:
        components (tuple[Component, ...]): At least one component.
        ties (tuple[Tie, ...]): Ties between parameters of its components; ``()`` by default
            and then left out of the serialized body.

    Examples:
        >>> p = ParameterSpec(value=1.0)
        >>> model = FitModel(components=(LinearBackground(id="bg", slope=p, intercept=p),))
        >>> bg = model.components[0]
        >>> parameter_names(model) == (qualified(bg, "slope"), qualified(bg, "intercept"))
        True
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    components: tuple[Component, ...] = Field(min_length=1)
    ties: tuple[Tie, ...] = Field(default=(), exclude_if=_no_ties)

    @model_validator(mode="after")
    def _check_unique_ids(self) -> Self:
        """Require unique component ids.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If two components share an id.
        """
        ids = [component.id for component in self.components]
        duplicates = sorted({cid for cid in ids if ids.count(cid) > 1})
        if duplicates:
            message = f"duplicate component ids: {duplicates}"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _check_ties(self) -> Self:
        """Require every tie to name parameters of the model and the ties to form no cycle.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: With the first problem `tie_problem` finds.
        """
        problem = tie_problem(self)
        if problem is not None:
            raise ValueError(problem)
        return self

    @model_validator(mode="wrap")
    @classmethod
    def _name_all_absent_parts(
        cls, data: object, handler: ModelWrapValidatorHandler[Self], info: ValidationInfo
    ) -> Self:
        """Report every tie that names something absent, together with all other errors.

        The checks above run only on a model whose fields are all valid, and `_check_ties` stops
        at the first problem. So where the model is refused, the ties of the input are looked
        through again (`_absent_in_ties`), and each absent name becomes an error of its own at
        the field that holds it. No model is accepted or refused because of this.

        A list of a JSON document reaches this validator as a Python list, which strict
        validation refuses for a tuple. It becomes a tuple first, as JSON input has no other
        way to write one.

        Args:
            data (object): The input: a mapping or an instance.
            handler (ModelWrapValidatorHandler[Self]): The validation of the fields and the
                checks above.
            info (ValidationInfo): Tells JSON input from Python input.

        Returns:
            Self: The model as the handler gives it.

        Raises:
            ValidationError: The errors of the handler and one for each absent name.
        """
        given = _tuples_of_fields(data) if info.mode == "json" else data
        try:
            return handler(given)
        except ValidationError as error:
            absent = _absent_in_ties(given)
            if not absent:
                raise
            complete = replaced_errors(error, _joined_details(error.errors(), absent))
            raise complete from None


def component_parameters(component: ComponentModel) -> tuple[tuple[str, ParameterSpec], ...]:
    """Return the parameters of one component, unqualified, in declaration order.

    Args:
        component (ComponentModel): The component.

    Returns:
        tuple[tuple[str, ParameterSpec], ...]: ``(name, spec)`` pairs.
    """
    return tuple(
        (name, value)
        for name, value in (
            (name, getattr(component, name)) for name in type(component).model_fields
        )
        if isinstance(value, ParameterSpec)
    )


def qualified(component: ComponentModel, name: str) -> str:
    """Build the qualified name ``<component id>.<name>`` of one parameter.

    This is the one place that joins the two parts.

    Args:
        component (ComponentModel): The component.
        name (str): The parameter name, one of the component's `ParameterSpec` fields.

    Returns:
        str: ``"<id>.<name>"``.

    Raises:
        UnknownParameterError: If ``name`` is not a parameter of the component.
    """
    field = type(component).model_fields.get(name)
    if field is None or field.annotation is not ParameterSpec:
        names = ", ".join(parameter for parameter, _ in component_parameters(component))
        problem = f"component {shorten(component.id)} has no parameter {shorten(name)}"
        raise UnknownParameterError(problem, f"use one of {names}")
    return f"{component.id}.{name}"


def component_by_id(model: FitModel, component_id: str) -> ComponentModel:
    """Find the component with an id.

    Args:
        model (FitModel): The model.
        component_id (str): The component id.

    Returns:
        ComponentModel: The component.

    Raises:
        UnknownComponentError: If no component has the id.
    """
    for component in model.components:
        if component.id == component_id:
            return component
    problem = f"the model has no component {shorten(component_id)}"
    ids = ", ".join(component.id for component in model.components)
    raise UnknownComponentError(problem, f"use one of {ids}")


def get[K: ComponentModel](model: FitModel, component_id: str, kind: type[K]) -> K:
    """Find the component with an id and give it as its own class.

    Args:
        model (FitModel): The model.
        component_id (str): The component id.
        kind (type[K]): The class the component must have.

    Returns:
        K: The component, typed as ``kind``.

    Raises:
        ComponentKindError: If the component is not an instance of ``kind``; it is a
            `TypeError`.
    """
    component = component_by_id(model, component_id)
    if not isinstance(component, kind):
        problem = (
            f"component {shorten(component_id)} is a {component.kind} component, "
            f"not a {kind.__name__}"
        )
        raise ComponentKindError(problem, f"ask for {type(component).__name__}")
    return component


def parse_qualified(model: FitModel, text: str) -> ParamRef:
    """Check a boundary string ``<component id>.<parameter>`` against a model.

    The string form lives at the TOML, MCP, schema JSON and core boundaries; this is
    where it becomes a reference. Both parts must exist in the model.

    Args:
        model (FitModel): The model the string is about.
        text (str): The boundary string, with exactly one dot.

    Returns:
        ParamRef: The reference to the named parameter.

    Raises:
        QualifiedNameError: If the text does not have the form.
    """  # the unknown-name errors are raised by the lookups
    parts = text.split(".")
    if len(parts) != 2 or not all(parts):  # noqa: PLR2004  # id and parameter
        problem = f"{shorten(text)} is not <component id>.<parameter>"
        raise QualifiedNameError(problem, "write one component id, one dot and one parameter name")
    component = component_by_id(model, parts[0])
    qualified(component, parts[1])
    return ParamRef(kind=component.kind, id=component.id, param=parts[1])


def parameter_specs(model: FitModel) -> tuple[tuple[str, ParameterSpec], ...]:
    """Return every parameter of a model with its qualified name, in component order.

    Args:
        model (FitModel): The model.

    Returns:
        tuple[tuple[str, ParameterSpec], ...]: ``("<id>.<name>", spec)`` pairs.
    """
    return tuple(
        (qualified(component, name), spec)
        for component in model.components
        for name, spec in component_parameters(component)
    )


class WidthRule(BaseModel):
    """What one width parameter of a component means, for its default lower bound.

    Attributes:
        parameter (str): The width parameter.
        fwhm (float): The full width at half maximum over the parameter: of the line, of the
            derivative of a step, of a symmetric line with that side for a split one. Where it
            depends on another shape parameter, the value of the Gaussian or Lorentzian member.
        relative_to (str | None): The position parameter a dimensionless width multiplies; None
            for a width on the axis.
        zero_is_a_limit (bool): Whether the line is still defined at width 0, because another
            width carries it.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    parameter: str
    fwhm: float = Field(gt=0.0, allow_inf_nan=False)
    relative_to: str | None = None
    zero_is_a_limit: bool = False


WIDTH_FLOOR_STEPS: Final = 0.1
"""The default lower bound of a width: the FWHM in grid steps.

Checked with the information matrix and scipy on a unit grid. A Gaussian of this FWHM touches at
most one point, so its width has no finite standard error at any noise; the width is known to 10 %
at a signal-to-noise ratio of 1000 only from an FWHM of 0.6 steps (on a point) to 1 step (between
two). The tails of a Lorentzian carry more: at 0.1 steps its width is known to 14 % at a ratio of
1000 if it sits exactly on a point, and not at all at 0.25 steps beside one. So a line narrower
than the bound is one whose width the data do not hold, save such a Lorentzian. It ends at the
bound with the engine's ``parameter_at_bound`` warning, never as a width of its own; a caller who
means it states ``min``.

This holds on an even axis. On an uneven one the step is the finest the axis has over five points
(`spectrafit.fitting.types.FitRequest`), so a line that a finely sampled region resolves is not held
wide, wherever the fit starts. For a line in a coarser region the bound is then far below 0.1 local
steps; such a fit has to be told by its other warnings, such as ``parameter_poorly_determined``.
"""

_GAUSS_FWHM: Final = 2.0 * math.sqrt(2.0 * math.log(2.0))
_SECH2_FWHM: Final = 2.0 * math.acosh(math.sqrt(2.0))

_AXIS_WIDTHS: Final[Mapping[str, float]] = {
    "gaussian": _GAUSS_FWHM,
    "lorentzian": 2.0,
    "arctan_step": 2.0,
    "erfc_step": _GAUSS_FWHM,
    "tanh_step": _SECH2_FWHM,
    "pseudo_voigt": 2.0,
    "pearson7": 2.0,
    "moffat": 2.0,
    "students_t": 2.0,
    "skewed_gaussian": _GAUSS_FWHM,
    "exp_gaussian": _GAUSS_FWHM,
    "breit_wigner": 1.0,
    "doniach_sunjic": 2.0,
    "harmonic_ir": 1.0,
    "asym_ir": _GAUSS_FWHM,
}
"""FWHM over ``sigma`` of the kinds whose one width is ``sigma`` on the axis."""

_WIDTH_RULES: Final[Mapping[str, tuple[WidthRule, ...]]] = {
    **{kind: (WidthRule(parameter="sigma", fwhm=f),) for kind, f in _AXIS_WIDTHS.items()},
    "true_voigt": (
        WidthRule(parameter="sigma", fwhm=_GAUSS_FWHM),
        WidthRule(parameter="gamma", fwhm=2.0, zero_is_a_limit=True),
    ),
    "split_gaussian": tuple(
        WidthRule(parameter=side, fwhm=_GAUSS_FWHM) for side in ("sigma_l", "sigma_r")
    ),
    "split_pearson7": tuple(WidthRule(parameter=side, fwhm=2.0) for side in ("sigma_l", "sigma_r")),
    "log_normal": (WidthRule(parameter="sigma", fwhm=_GAUSS_FWHM, relative_to="center"),),
    "fano": (WidthRule(parameter="gamma", fwhm=2.0),),
}
"""The width parameters of each kind that has any.

A decay time (`KwwDecay`), a rate and the parameters of a rational function are no widths.
"""


def width_rules(component: ComponentModel) -> tuple[WidthRule, ...]:
    """Return the width parameters of a component with their rules; empty if it has none.

    Args:
        component (ComponentModel): The component.

    Returns:
        tuple[WidthRule, ...]: One rule per width parameter.
    """
    return _WIDTH_RULES.get(component.kind, ())


def _width_floor(rule: WidthRule, specs: Mapping[str, ParameterSpec], grid_step: float) -> float:
    """Return the default lower bound of one width.

    Args:
        rule (WidthRule): The width.
        specs (Mapping[str, ParameterSpec]): The parameters of its component.
        grid_step (float): The step of the axis, on an uneven one the finest; positive.

    Returns:
        float: 0 for a width whose zero is a limit of the line; else the value at which the FWHM
            is `WIDTH_FLOOR_STEPS` steps, for a relative width at the start of its position.
            Infinity where that position is not positive, so that no start lies above it.
    """
    if rule.zero_is_a_limit:
        return 0.0
    position = 1.0 if rule.relative_to is None else specs[rule.relative_to].value
    scale = rule.fwhm * position
    return WIDTH_FLOOR_STEPS * grid_step / scale if scale > 0.0 else math.inf


def _with_floor(spec: ParameterSpec, floor: float) -> ParameterSpec:
    """Return a width with its default lower bound, unless something else was asked for.

    Args:
        spec (ParameterSpec): The width as given.
        floor (float): The default lower bound.

    Returns:
        ParameterSpec: The spec with ``min`` at the floor; as given if it states a ``min``, does
            not vary, or starts at or below the floor.
    """
    if not spec.vary or spec.min is not None or not floor < spec.value:
        return spec
    return spec.model_copy(update={"min": floor})


def with_width_floors(model: FitModel, grid_step: float) -> FitModel:
    """Give every open width of a model its default lower bound.

    A mirrored line (negative width, negative or positive amplitude) is the same curve, so an
    unbounded fit can end there and report success. A width that varies and states no ``min``
    gets one here: the value at which its FWHM is `WIDTH_FLOOR_STEPS` grid steps. A stated
    ``min`` stays, also one at or below zero, which is how the bound is removed. So does a start
    at or below the bound: the caller asked for a narrower line. Applying it twice changes nothing.

    Args:
        model (FitModel): The model as given.
        grid_step (float): The step of the axis, on an uneven one the finest; positive.

    Returns:
        FitModel: The model with the bounds; the same object if none was added.

    Examples:
        >>> p = ParameterSpec(value=1.0)
        >>> peak = LorentzianPeak(id="p", amplitude=p, center=p, sigma=p)
        >>> bounded = with_width_floors(FitModel(components=(peak,)), 0.5)
        >>> dict(component_parameters(bounded.components[0]))["sigma"].min
        0.025
        >>> with_width_floors(bounded, 0.5) is bounded
        True
    """
    components: list[ComponentModel] = []
    for component in model.components:
        specs = dict(component_parameters(component))
        added = {
            rule.parameter: bounded
            for rule in width_rules(component)
            if (bounded := _with_floor(specs[rule.parameter], _width_floor(rule, specs, grid_step)))
            is not specs[rule.parameter]
        }
        components.append(component.model_copy(update=added) if added else component)
    if all(new is old for new, old in zip(components, model.components, strict=True)):
        return model
    return model.model_copy(update={"components": tuple(components)})


def nonpositive_widths(model: FitModel, values: Mapping[str, float]) -> tuple[str, ...]:
    """Name the widths that are at or below zero, where they are no widths.

    Args:
        model (FitModel): The model.
        values (Mapping[str, float]): The values by qualified name; a width without one is not
            named.

    Returns:
        tuple[str, ...]: Qualified names in model order. A width whose zero is a limit of the
            line (``gamma`` of a true Voigt) counts only below zero.
    """
    return tuple(
        name
        for component in model.components
        for rule in width_rules(component)
        for name in (qualified(component, rule.parameter),)
        if name in values
        and (values[name] < 0.0 or (values[name] == 0.0 and not rule.zero_is_a_limit))
    )


def parameter_dimensions(model: FitModel) -> tuple[tuple[str, Dimension], ...]:
    """Return the dimension of every parameter of a model, in component order.

    Args:
        model (FitModel): The model.

    Returns:
        tuple[tuple[str, Dimension], ...]: ``("<id>.<name>", dimension)`` pairs, in the order
            of `parameter_specs`.
    """
    return tuple(
        (qualified(component, name), dict(component.DIMENSIONS)[name])
        for component in model.components
        for name, _ in component_parameters(component)
    )


def parameter_names(model: FitModel) -> tuple[str, ...]:
    """Return the qualified names of every parameter of a model.

    Args:
        model (FitModel): The model.

    Returns:
        tuple[str, ...]: ``"<id>.<name>"`` in component order.
    """
    return tuple(name for name, _ in parameter_specs(model))


def free_parameter_names(model: FitModel) -> tuple[str, ...]:
    """Return the qualified names of the parameters the fit may vary.

    Args:
        model (FitModel): The model.

    Returns:
        tuple[str, ...]: Names whose spec has ``vary=True``, in component order.
    """
    return tuple(name for name, spec in parameter_specs(model) if spec.vary)


class TieTerms(BaseModel):
    """What one tie sets and what it reads, as qualified names.

    Attributes:
        target (str): The qualified name of the tied parameter.
        target_component (str): Id of the component of the tied parameter.
        reads (tuple[str, ...]): The qualified names the tie reads, in the order it reads them.
        source_components (tuple[str, ...]): Ids of the other components it reads.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    target: str
    target_component: str
    reads: tuple[str, ...]
    source_components: tuple[str, ...]


def _lacks_component(component_id: str) -> str:
    """Say that a tie names a component the model does not have.

    Args:
        component_id (str): The id the tie names.

    Returns:
        str: The message.
    """
    return f"a tie names the component {shorten(component_id)}, which the model does not have"


def _area_lacks_component(component_id: str) -> str:
    """Say that an area tie names a component the model does not have.

    Args:
        component_id (str): The id the tie names.

    Returns:
        str: The message.
    """
    return f"an area tie names {shorten(component_id)}, which the model does not have"


def _other_kind(component_id: str, named: str, kind: str) -> str:
    """Say that a tie names a component by another kind than it has.

    Args:
        component_id (str): The id of the component.
        named (str): The kind the tie names.
        kind (str): The kind the component has.

    Returns:
        str: The message.
    """
    return f"a tie names {shorten(component_id)} as {named}, but it is {kind}"


def _lacks_parameter(component_id: str, param: str) -> str:
    """Say that a tie names a parameter its component does not have.

    Args:
        component_id (str): The id of the component.
        param (str): The parameter the tie names.

    Returns:
        str: The message.
    """
    return f"a tie names a parameter {shorten(param)} that {component_id} does not have"


def _ref_name(by_id: Mapping[str, ComponentModel], ref: ParamRef) -> str:
    """Give the qualified name of a reference after checking it against the components.

    Args:
        by_id (Mapping[str, ComponentModel]): The components of the model by id.
        ref (ParamRef): The reference.

    Returns:
        str: ``"<id>.<param>"``.

    Raises:
        ValueError: If the component is missing, has another kind, or lacks the parameter.
    """
    component = by_id.get(ref.id)
    if component is None:
        raise ValueError(_lacks_component(ref.id))
    if component.kind != ref.kind:
        raise ValueError(_other_kind(ref.id, ref.kind, component.kind))
    try:
        return qualified(component, ref.param)
    except UnknownParameterError as error:
        raise ValueError(_lacks_parameter(ref.id, ref.param)) from error


def _area_component(by_id: Mapping[str, ComponentModel], component_id: str) -> ComponentModel:
    """Give a component an area tie names, which must exist and have an area kind.

    Args:
        by_id (Mapping[str, ComponentModel]): The components of the model by id.
        component_id (str): The id the tie names.

    Returns:
        ComponentModel: The component.

    Raises:
        ValueError: If the component is missing or its kind is not in `AREA_TIE_KINDS`.
    """
    component = by_id.get(component_id)
    if component is None:
        raise ValueError(_area_lacks_component(component_id))
    if component.kind not in AREA_TIE_KINDS:
        kinds = ", ".join(sorted(AREA_TIE_KINDS))
        message = f"an area tie needs a peak of kind {kinds}; {component_id} is {component.kind}"
        raise ValueError(message)
    return component


def tie_terms(model: FitModel, tie: AnyTie) -> TieTerms:
    """Give what a tie of a model sets and reads.

    An area tie reads the source amplitude and width and the target width, in this order.

    Args:
        model (FitModel): The model; its components only are used.
        tie (AnyTie): One of its ties.

    Returns:
        TieTerms: The target, the names read and the other components read.

    Raises:
        ValueError: If the tie names a component or parameter the model does not have, or an
            area tie names peaks of different kinds or of a kind without an area.
    """
    by_id = {component.id: component for component in model.components}
    if isinstance(tie, AreaRatioTie):
        target = _area_component(by_id, tie.target_component)
        source = _area_component(by_id, tie.source_component)
        if target.kind != source.kind:
            message = (
                f"an area tie needs two peaks of one kind; {target.id} is {target.kind}, "
                f"{source.id} is {source.kind}"
            )
            raise ValueError(message)
        reads = (
            qualified(source, "amplitude"),
            qualified(source, "sigma"),
            qualified(target, "sigma"),
        )
        return TieTerms(
            target=qualified(target, "amplitude"),
            target_component=target.id,
            reads=reads,
            source_components=(source.id,),
        )
    sources = (
        tuple(term.source for term in tie.terms) if isinstance(tie, LinearTie) else (tie.source,)
    )
    return TieTerms(
        target=_ref_name(by_id, tie.target),
        target_component=tie.target.id,
        reads=tuple(_ref_name(by_id, source) for source in sources),
        source_components=tuple(dict.fromkeys(source.id for source in sources)),
    )


def _tuples_of_fields(data: object) -> object:
    """Give the components and ties of a JSON model as tuples; see `_with_tuples`.

    Args:
        data (object): The input of the model as Python objects.

    Returns:
        object: The same input; every other field unchanged.
    """
    if not isinstance(data, dict):
        return data
    return {
        key: _with_tuples(value) if key in {"components", "ties"} else value
        for key, value in data.items()
    }


def _with_tuples(data: object) -> object:
    """Turn every list of a JSON document into a tuple, at any depth.

    Args:
        data (object): The document as Python objects.

    Returns:
        object: The same document; every other value unchanged.
    """
    if isinstance(data, dict):
        return {key: _with_tuples(value) for key, value in data.items()}
    if isinstance(data, list | tuple):
        return tuple(_with_tuples(value) for value in data)
    return data


@cache
def _parameters_by_kind() -> Mapping[str, frozenset[str]]:
    """List the parameter names of every component kind.

    Returns:
        Mapping[str, frozenset[str]]: The names by kind.
    """
    return {
        cls.model_fields["kind"].default: frozenset(
            name for name, field in cls.model_fields.items() if field.annotation is ParameterSpec
        )
        for cls in get_args(ComponentModel.__value__)
    }


class _GivenComponents(BaseModel):
    """What can be read of the components of a model that was refused.

    Attributes:
        kinds (dict[str, str | None]): The kind by component id; None where it is no known kind
            or two components of the id differ in it.
        complete (bool): Every component has a readable id, so an id that is not in ``kinds``
            belongs to no component.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    kinds: dict[str, str | None]
    complete: bool


def _given_components(components: object) -> _GivenComponents:
    """Read the ids and kinds of components that may be invalid.

    Args:
        components (object): The components of the input.

    Returns:
        _GivenComponents: What can be read of them.
    """
    if not isinstance(components, list | tuple):
        return _GivenComponents(kinds={}, complete=False)
    kinds: dict[str, str | None] = {}
    complete = True
    for component in components:
        component_id = document_child(component, "id")
        if not isinstance(component_id, str) or re.search(_ID_PATTERN, component_id) is None:
            complete = False
            continue
        kind = document_child(component, "kind")
        known = kind if isinstance(kind, str) and kind in _parameters_by_kind() else None
        kinds[component_id] = known if kinds.get(component_id, known) == known else None
    return _GivenComponents(kinds=kinds, complete=complete)


def _absent_part(components: _GivenComponents, ref: object) -> str | None:
    """Say what a reference of a tie names that the components do not have.

    Args:
        components (_GivenComponents): The components.
        ref (object): The reference as given; it may be invalid.

    Returns:
        str | None: The message; None if nothing is absent or it cannot be told.
    """
    component_id, named, param = (document_child(ref, part) for part in ("id", "kind", "param"))
    if not isinstance(component_id, str):
        return None
    if component_id not in components.kinds:
        return _lacks_component(component_id) if components.complete else None
    kind = components.kinds[component_id]
    if kind is None:
        return None
    if isinstance(named, str) and named != kind:
        return _other_kind(component_id, named, kind)
    if isinstance(param, str) and param not in _parameters_by_kind()[kind]:
        return _lacks_parameter(component_id, param)
    return None


def _absent_in_tie(
    components: _GivenComponents, tie: object
) -> list[tuple[tuple[int | str, ...], str]]:
    """Find every name of one tie that the components do not have.

    Args:
        components (_GivenComponents): The components.
        tie (object): The tie as given; it may be invalid.

    Returns:
        list[tuple[tuple[int | str, ...], str]]: The field inside the tie and the message.
    """
    kind = document_child(tie, "kind")
    if kind == "area_ratio":
        return [
            ((field,), _area_lacks_component(component_id))
            for field in ("target_component", "source_component")
            if isinstance(component_id := document_child(tie, field), str)
            and re.search(_ID_PATTERN, component_id) is not None
            and components.complete
            and component_id not in components.kinds
        ]
    fields: list[tuple[int | str, ...]] = []
    if isinstance(kind, str) and kind in {"offset", "ratio"}:
        fields = [("target",), ("source",)]
    elif kind == "linear":
        terms = document_child(tie, "terms")
        count = len(terms) if isinstance(terms, list | tuple) else 0
        fields = [("target",), *(("terms", place, "source") for place in range(count))]
    found: list[tuple[tuple[int | str, ...], str]] = []
    for field in fields:
        ref = tie
        for part in field:
            ref = document_child(ref, part)
        message = _absent_part(components, ref)
        if message is not None:
            found.append((field, message))
    return found


def _absent_in_ties(data: object) -> list[InitErrorDetails]:
    """Find every name in the ties of a refused model that its components do not have.

    Args:
        data (object): The input of the model: a mapping or an instance.

    Returns:
        list[InitErrorDetails]: One error per name, at ``ties``, the position of the tie and the
            field that holds the name; in the order of the ties.
    """
    ties = document_child(data, "ties")
    if not isinstance(ties, list | tuple):
        return []
    components = _given_components(document_child(data, "components"))
    return [
        InitErrorDetails(
            type="value_error",
            loc=("ties", place, *field),
            input=tie,
            ctx={"error": ValueError(message)},
        )
        for place, tie in enumerate(ties)
        for field, message in _absent_in_tie(components, tie)
    ]


def _joined_details(
    errors: Sequence[ErrorDetails], absent: Sequence[InitErrorDetails]
) -> list[ErrorDetails | InitErrorDetails]:
    """Join the errors of a model with those of its absent names, in the order of the fields.

    The error of the whole model that repeats the first absent name is left out.

    Args:
        errors (Sequence[ErrorDetails]): The errors of the validation.
        absent (Sequence[InitErrorDetails]): The absent names.

    Returns:
        list[ErrorDetails | InitErrorDetails]: Errors of the components, then of each tie in
            turn, then of anything else.
    """
    named = {str(detail.get("ctx", {}).get("error")) for detail in absent}
    kept = [
        detail
        for detail in errors
        if detail["loc"] or str(detail.get("ctx", {}).get("error")) not in named
    ]

    def place(detail: ErrorDetails | InitErrorDetails) -> tuple[int, int]:
        field, item = (*detail.get("loc", ()), None, None)[:2]
        if field == "components":
            return 0, 0
        return (1, item if isinstance(item, int) else -1) if field == "ties" else (2, 0)

    return sorted([*kept, *absent], key=place)


def tied_names(model: FitModel) -> frozenset[str]:
    """Name the parameters of a model that follow others, by any of its ties.

    Args:
        model (FitModel): The model.

    Returns:
        frozenset[str]: The qualified names of the targets; empty for a model without ties.

    Raises:
        ValueError: As `tie_terms`.
    """  # noqa: DOC502  # raised by tie_terms
    return frozenset(tie_terms(model, tie).target for tie in model.ties)


def _has_cycle(edges: Mapping[str, frozenset[str]]) -> bool:
    """Tell whether a directed graph given as successor sets has a cycle.

    Args:
        edges (Mapping[str, frozenset[str]]): Successors by node.

    Returns:
        bool: True when some node reaches itself.
    """
    state: dict[str, int] = {}

    def visit(node: str) -> bool:
        if state.get(node) == 1:
            return True
        if state.get(node) == 2:  # noqa: PLR2004  # 2 marks a finished node
            return False
        state[node] = 1
        if any(visit(successor) for successor in edges.get(node, frozenset())):
            return True
        state[node] = 2
        return False

    return any(visit(node) for node in edges)


def _target_problem(terms: TieTerms, spec: ParameterSpec, targets: set[str]) -> str | None:
    """Find the problem of one tie target, or None.

    Args:
        terms (TieTerms): What the tie sets and reads.
        spec (ParameterSpec): The spec of its target.
        targets (set[str]): The targets of the ties before it.

    Returns:
        str | None: The message; None when the target reads no parameter of its own component,
            is tied once and has ``vary=False``.
    """
    if terms.target_component in terms.source_components:
        return (
            f"the tie of {terms.target} reads its own component; spectrafit-core accepts "
            "ties between components only"
        )
    if terms.target in targets:
        return f"{terms.target} is tied twice"
    if spec.vary:
        return f"{terms.target} is tied, so its spec needs vary=False"
    return None


def tie_problem(model: FitModel) -> str | None:
    """Find the first problem of a model's ties, or None.

    A tie must name parameters of the model; its target must have ``vary=False``, be tied once
    and belong to another component than every parameter the tie reads; the ties must form no
    cycle between components; and the target width of an area tie must be fixed or tied.

    Args:
        model (FitModel): The model, with unique component ids.

    Returns:
        str | None: The message of the first problem; None when the ties are valid.
    """
    specs = dict(parameter_specs(model))
    targets: set[str] = set()
    edges: dict[str, set[str]] = {}
    widths: list[tuple[str, str]] = []
    for tie in model.ties:
        try:
            terms = tie_terms(model, tie)
        except ValueError as error:
            return str(error)
        problem = _target_problem(terms, specs[terms.target], targets)
        if problem is not None:
            return problem
        targets.add(terms.target)
        for component_id in terms.source_components:
            edges.setdefault(component_id, set()).add(terms.target_component)
        if isinstance(tie, AreaRatioTie):
            widths.append((tie.target_component, terms.reads[2]))
    for component_id, width in widths:
        if width not in targets and specs[width].vary:
            return (
                f"the area tie of {component_id} needs its width {width} fixed or tied: a "
                "free width would make the tie read its own component"
            )
    if _has_cycle({node: frozenset(after) for node, after in edges.items()}):
        return "the ties form a cycle between components"
    return None


def ordered_ties(model: FitModel) -> tuple[AnyTie, ...]:
    """Give the ties of a model so that a tie comes after every tie whose target it reads.

    Args:
        model (FitModel): A valid model.

    Returns:
        tuple[AnyTie, ...]: The ties in an order of evaluation;
            the model order where it allows.
    """
    terms = [(tie, tie_terms(model, tie)) for tie in model.ties]
    pending = list(terms)
    done: set[str] = set()
    tied = {term.target for _, term in terms}
    order: list[AnyTie] = []
    while pending:
        ready = next(
            entry
            for entry in pending
            if all(name in done or name not in tied for name in entry[1].reads)
        )
        pending.remove(ready)
        done.add(ready[1].target)
        order.append(ready[0])
    return tuple(order)


def tie_slopes(model: FitModel, values: Mapping[str, float], source: str) -> dict[str, float]:
    """Give how far each tied parameter moves per unit of one free parameter.

    The derivative of `apply_ties` by ``source``, carried through ties that read tied parameters.

    Args:
        model (FitModel): A valid model.
        values (Mapping[str, float]): A value for every qualified parameter name, ties applied.
        source (str): The qualified name of the parameter that moves.

    Returns:
        dict[str, float]: The slope of every tied parameter that moves with ``source``; empty
            when none does.

    Examples:
        >>> fixed = ParameterSpec(value=2.0, vary=False)
        >>> a, b = (
        ...     GaussianPeak(id=n, amplitude=fixed, center=fixed, sigma=fixed) for n in ("a", "b")
        ... )
        >>> tie = RatioTie(target=b.ref.sigma, source=a.ref.sigma, factor=3.0)
        >>> model = FitModel(components=(a, b), ties=(tie,))
        >>> values = {name: spec.value for name, spec in parameter_specs(model)}
        >>> tie_slopes(model, values, qualified(a, "sigma")) == {qualified(b, "sigma"): 3.0}
        True
    """
    slopes: dict[str, float] = {source: 1.0}
    for tie in ordered_ties(model):
        terms = tie_terms(model, tie)
        moved = [slopes.get(name, 0.0) for name in terms.reads]
        slope: float
        match tie:
            case OffsetTie():
                slope = moved[0]
            case RatioTie():
                slope = tie.factor * moved[0]
            case AreaRatioTie():
                height, width, own = (values[name] for name in terms.reads)
                slope = (
                    tie.factor
                    * (moved[0] * width + height * moved[1] - height * width * moved[2] / own)
                    / own
                )
            case LinearTie():
                slope = math.fsum(
                    term.factor * rate for term, rate in zip(tie.terms, moved, strict=True)
                )
            case _:
                assert_never(tie)
        if slope != 0.0:
            slopes[terms.target] = slope
    del slopes[source]
    return slopes


def apply_ties(model: FitModel, values: Mapping[str, float]) -> dict[str, float]:
    """Give parameter values with every tied parameter set from what its tie reads.

    The arithmetic is the one `spectrafit.fitting._core` writes into core's expressions, in the
    same order of operations, so it gives core's tied values.

    Args:
        model (FitModel): A valid model.
        values (Mapping[str, float]): A value for every qualified parameter name.

    Returns:
        dict[str, float]: The values, tied ones replaced; a copy when the model has no ties.
    """
    resolved = dict(values)
    for tie in ordered_ties(model):
        terms = tie_terms(model, tie)
        read = [resolved[name] for name in terms.reads]
        match tie:
            case OffsetTie():
                resolved[terms.target] = read[0] + tie.delta
            case RatioTie():
                resolved[terms.target] = tie.factor * read[0]
            case AreaRatioTie():
                resolved[terms.target] = tie.factor * read[0] * read[1] / read[2]
            case LinearTie():
                total = tie.offset
                for term, value in zip(tie.terms, read, strict=True):
                    total += term.factor * value
                resolved[terms.target] = total
            case _:
                assert_never(tie)
    return resolved
