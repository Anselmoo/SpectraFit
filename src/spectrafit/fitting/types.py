"""Frozen values that cross the fit seam: request, engine outcome, stationarity block, result.

Everything on either side of the fit seam is typed against these models. The engine's own verdict
(`EngineOutcome.success`, `message`) is carried unchanged; the SpectraFit 2 stationarity check sits
beside it in `FitResult`, and neither overrides the other.
"""

import math
from collections.abc import Mapping
from itertools import pairwise
from statistics import median
from types import MappingProxyType
from typing import Annotated, ClassVar, Final, Literal, Self, override

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    ModelWrapValidatorHandler,
    NonNegativeInt,
    PrivateAttr,
    Tag,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WithJsonSchema,
    WrapValidator,
    computed_field,
    model_validator,
)
from pydantic.json_schema import JsonDict
from pydantic_core import ErrorDetails, InitErrorDetails, PydanticCustomError

from spectrafit.errors import SpectraFitError, close_names, shorten
from spectrafit.fitting.vertex import undefined_vertices
from spectrafit.model.background import DeclaredSubtraction
from spectrafit.model.components import (
    FitModel,
    FittedParameter,
    UnknownParameterError,
    nonpositive_widths,
    with_width_floors,
)
from spectrafit.prep.units import parameter_units as derived_units
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import ContentHash, content_hash
from spectrafit.project.metadata import MAX_SAFE_INTEGER, NoiseModel
from spectrafit.project.selection import Selection
from spectrafit.project.tiers import (
    JointNoiseModel,
    ModelledResult,
    ResidualCorrelation,
    SolverName,
)
from spectrafit.project.uncertainty import (
    Covariance,
    Finite,
    NonNegativeFinite,
    NoSigma,
    NoSigmaReason,
    PolicySigmaMethod,
    Sigma,
    T0Diagnostics,
    Uncertainty,
    UncertaintyResult,
    UndefinedVertex,
    reason_message,
)

Solver = SolverName
"""The solvers a fit can run with (one literal, defined with the stored `FitSettingsRecord`)."""

MaskablePoint = Annotated[float, WithJsonSchema({"type": ["number", "null"]})]
"""One ``y`` or ``sigma`` value of `FitData`: a float in memory, a number or ``null`` on disk.

A masked point is NaN in memory and ``null`` on disk, so the JSON Schema
admits ``null`` at every item, as the stored `NullableArray` does. It is looser than the model:
`FitData` reads a ``null`` back as NaN only at a masked index and refuses it anywhere else. A
plain alias rather than a ``type`` statement, so the item schema is inlined, not a ``$ref``.
"""

type DecreaseKind = Literal["delta_chi2", "delta_chi2_scaled"]
"""Δχ² with sigma-weighted residuals, or Δχ²_s = ΔRSS / s² with s² = RSS / dof."""

type DifferenceKind = Literal["central", "one_sided_lower", "one_sided_upper", "excluded"]
"""How a parameter's column was differenced; a one-sided column steps into the box."""

type ColumnStatus = Literal["used", "unresolved", "refused"]
"""What became of a differenced column.

``unresolved``: the parameter states no feature scale and two step sizes give different columns;
the finer one is used and the parameter is reported. ``refused``: a shifted value rounds to the
unshifted one, so there is no difference; the column is 0 and no parameter of the
fit gets a T0 sigma.
"""

type BoundSide = Literal["lower", "upper"]
"""Which bound a parameter is active at."""

type EngineWarningKind = Literal[
    "parameter_at_bound",
    "rank_deficient",
    "ill_conditioned",
    "no_dof",
    "parameter_poorly_determined",
    "noise_scale_uncertain",
    "other",
]
"""What an engine warns about, in the SpectraFit 2 verdict and no-sigma vocabulary.

Six kinds of spectrafit-core map one to one: ``parameter_at_bound`` stays, a parameter core calls
``parameter_unidentified`` is ``rank_deficient``, ``covariance_ill_conditioned`` is
``ill_conditioned`` and ``dof_clamped`` (no more points than free parameters) is ``no_dof``.
``parameter_poorly_determined`` (a standard error larger than the parameter's own size) and
``noise_scale_uncertain`` (few points carry a noise scale that a joint fit estimates, or a given
sigma is far too small) keep core's names and withhold no standard error.
Core's kinds for limits between parameters and for correlated noise, which no fit of this app asks
for, and a kind this app does not know (a newer core) are ``other`` and keep core's own kind in
`EngineWarning.engine_kind`; ``other`` withholds no standard error.
"""


class FitError(SpectraFitError, ValueError):
    """A fit whose endpoint cannot be checked for stationarity.

    Raised for data without sigma and with no degrees of freedom, and for a model that is
    not finite at the engine's endpoint or where the check evaluates it. The message names
    the cause and a next step.
    """


# The fit-seam models revalidate instances, since a model_copy skips validation.
_CHECKED = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

_POLICY_METHODS: Final[frozenset[str]] = frozenset(
    {"engine_covariance", "t0_covariance_absolute", "t0_covariance_scaled"}
)
"""The members of `PolicySigmaMethod`: the methods a sigma policy shows."""


def _is_positive_finite(value: float) -> bool:
    """Tell whether a sigma value is finite and greater than zero.

    Args:
        value (float): The sigma at one index.

    Returns:
        bool: True for a finite positive value; False for NaN, infinity, zero and negatives.
    """
    return math.isfinite(value) and value > 0


def _is_nan_or_positive_finite(value: float) -> bool:
    """Tell whether a sigma at a masked point is NaN or finite and greater than zero.

    Args:
        value (float): The sigma at one masked index.

    Returns:
        bool: True for NaN or a finite positive value; False for infinity, zero and negatives.
    """
    return math.isnan(value) or _is_positive_finite(value)


def _undeclared(declaration: DeclaredSubtraction | NoiseModel | None) -> bool:
    """Tell whether data leave a declaration out, so that their dump leaves the key out.

    Leaving it out keeps the JSON, and so the request digest, of undeclared data unchanged.

    Args:
        declaration (DeclaredSubtraction | NoiseModel | None): The data's declaration.

    Returns:
        bool: True for no declaration.
    """
    return declaration is None


class FitData(BaseModel):
    """A 1-D spectrum to fit.

    Attributes:
        x (tuple[float, ...]): Abscissa; finite; at least two points.
        y (tuple[MaskablePoint, ...]): Ordinate; same length as x; finite at an unmasked
            point, NaN or finite at a masked point, never infinite.
        sigma (tuple[MaskablePoint, ...] | None): Standard uncertainty of y; same length;
            finite and positive at an unmasked point, NaN or finite and positive at a
            masked point, never zero, negative or infinite.
        masked (tuple[NonNegativeInt, ...]): Indices of the points the fit leaves out, ascending,
            without repeats and in range; their ``y`` and ``sigma`` may be NaN (a point
            with no value), written as ``null`` in JSON, which the JSON Schema admits. The
            points stay in the arrays: an engine leaves them out of the residual and the
            degrees of freedom, it never deletes them.
        axis_unit (str): Unit of ``x``, e.g. ``"eV"``; required, never a silent default;
            an empty unit is refused too. Synthetic data without a physical unit
            take ``"1"``.
        value_unit (str): Unit of ``y`` and ``sigma``, e.g. ``"counts"``; required likewise.
        static_subtraction (DeclaredSubtraction | None): The static background subtraction the
            values passed before SpectraFit saw them, declared by the user; None (the
            default) when the background is in the data and fitted jointly. It does not
            change the fit; the report step turns it into the static-subtraction flag.
            Left out of the serialized form when None.
        noise (NoiseModel | None): ``"counts"`` when ``y`` was declared as raw counts and
            ``sigma`` is their ``sqrt(max(y, 1))``; it needs a sigma. It does not
            change the fit, which warns where the counts are too low for this weighting
            (`LowCountsWarning`). None says that nothing was declared: the fit then warns too,
            as a guess, if the values and the sigma look exactly like raw counts. Left out
            of the serialized form when None.

    Examples:
        >>> FitData(x=(0.0, 1.0), y=(1.0, 2.0), axis_unit="eV", value_unit="counts").sigma is None
        True
    """

    # Revalidates instances, since a model_copy skips field validation.
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    x: tuple[float, ...] = Field(min_length=2)
    y: tuple[MaskablePoint, ...] = Field(min_length=2)
    sigma: tuple[MaskablePoint, ...] | None = None
    masked: tuple[NonNegativeInt, ...] = ()
    axis_unit: str = Field(min_length=1)
    value_unit: str = Field(min_length=1)
    static_subtraction: DeclaredSubtraction | None = Field(default=None, exclude_if=_undeclared)
    noise: NoiseModel | None = Field(default=None, exclude_if=_undeclared)

    @model_validator(mode="before")
    @classmethod
    def _null_at_masked_points_is_nan(cls, data: object) -> object:
        """Read the JSON null of a masked point back as NaN.

        Pydantic writes a NaN of ``y`` or ``sigma`` as ``null`` in JSON, also when the data sit
        inside another model, and ``null`` is not a float. A null at an index of ``masked`` is
        therefore NaN again; a null anywhere else is still refused by the field types.

        A JSON array reaches this validator as a list, and strict validation refuses a list
        for a tuple field. Every list value therefore becomes a tuple first, so strict and lax
        validation read the same JSON as the same data (the MCP door validates strictly).

        Args:
            data (object): The input: a mapping, or an instance that is passed through.

        Returns:
            object: The mapping with list values as tuples and null replaced by NaN at masked
                indices; anything else unchanged.
        """
        if not isinstance(data, dict):
            return data
        fixed = {
            key: tuple(value) if isinstance(value, list) else value for key, value in data.items()
        }
        masked = fixed.get("masked")
        if not isinstance(masked, tuple):
            return fixed
        left_out = {i for i in masked if isinstance(i, int)}
        for key in ("y", "sigma"):
            values = fixed.get(key)
            if isinstance(values, tuple):
                fixed[key] = tuple(
                    math.nan if v is None and i in left_out else v for i, v in enumerate(values)
                )
        return fixed

    @model_validator(mode="after")
    def _check_lengths(self) -> Self:
        """Require equal lengths and the value rule for x, y and sigma.

        ``x`` is finite at every index. ``y`` is finite at an unmasked index and never
        infinite at any index, so NaN is legal only at a masked index. ``sigma``, when given,
        is finite and positive at an unmasked index and NaN or finite and positive at a masked
        index; it is never zero, negative or infinite.

        Returns:
            Self: The unchanged data.

        Raises:
            ValueError: If a rule is broken.
        """
        if len(self.y) != len(self.x):
            message = f"x has {len(self.x)} points but y has {len(self.y)}"
            raise ValueError(message)
        if list(self.masked) != sorted(set(self.masked)) or (
            self.masked and self.masked[-1] >= len(self.x)
        ):
            message = "masked must be ascending, without repeats and below the number of points"
            raise ValueError(message)
        left_out = set(self.masked)
        kept = [i for i in range(len(self.x)) if i not in left_out]
        if not (
            all(math.isfinite(v) for v in self.x) and all(math.isfinite(self.y[i]) for i in kept)
        ):
            message = "x and y must be finite"
            raise ValueError(message)
        if any(math.isinf(v) for v in self.y):
            message = "y must not be infinite, also at a masked point"
            raise ValueError(message)
        if self.sigma is not None:
            if len(self.sigma) != len(self.x):
                message = f"x has {len(self.x)} points but sigma has {len(self.sigma)}"
                raise ValueError(message)
            if not all(_is_positive_finite(self.sigma[i]) for i in kept):
                message = "sigma must be finite and positive"
                raise ValueError(message)
            if not all(_is_nan_or_positive_finite(self.sigma[i]) for i in left_out):
                message = "sigma at a masked point must be NaN or finite and positive"
                raise ValueError(message)
        elif self.noise is not None:
            message = "data declared as counts need the sigma of the counts"
            raise ValueError(message)
        return self


NO_OPTION_OF_THE_SOLVER: Final = "no_option_of_the_solver"
"""Type of the validation error for an option the selected solver does not have."""


def _require_kind(schema: JsonDict) -> None:
    """Say in the JSON Schema that a settings document names its solver, as reading it demands.

    Args:
        schema (JsonDict): The schema of one solver's settings, changed in place.
    """
    required = schema.setdefault("required", [])
    if isinstance(required, list) and "kind" not in required:
        required.append("kind")


DEFAULT_CONVERGENCE_TOLERANCE: Final = 1e-12
"""The convergence tolerance of a fit that names none.

At 1e-8 five of the fifteen NIST StRD problems missed the accuracy bars from start2 (Roszman1
reached LRE 5.1 for b2, Thurber 4.4); 1e-12 is the loosest power of ten at which all of them
reach LRE >= 6 for values and RSS and >= 4 for standard errors (smallest value LRE 6.5), with
both solvers and the default iteration limit. The time of a whole fit on the coverage-gate cases
did not change measurably (median ratio 0.99, largest 1.08).
"""

_SETTINGS_CONFIG = ConfigDict(**_CHECKED, json_schema_extra=_require_kind)


class LmSettings(BaseModel):
    """The options of the Levenberg-Marquardt solver.

    The option names of every solver are SpectraFit's own and no engine's; the
    adapter of an engine (`spectrafit.fitting._core`) is the one place that translates them.

    Attributes:
        kind (Literal['lm']): The solver name.
        iteration_limit (int): How long the solver may search; from 1 to 2^53 - 1.
        convergence_tolerance (float): The relative change at which the solver stops; not
            negative.
    """

    model_config: ClassVar[ConfigDict] = _SETTINGS_CONFIG

    kind: Literal["lm"] = "lm"
    iteration_limit: int = Field(default=200, ge=1, le=MAX_SAFE_INTEGER)
    convergence_tolerance: float = Field(
        default=DEFAULT_CONVERGENCE_TOLERANCE, ge=0.0, allow_inf_nan=False
    )


class TrfSettings(BaseModel):
    """The options of the Levenberg-Marquardt solver with steps scaled near two-sided bounds.

    The solver of a fit that names none.

    Attributes:
        kind (Literal['trf']): The solver name.
        iteration_limit (int): How long the solver may search; from 1 to 2^53 - 1.
        convergence_tolerance (float): The relative change at which the solver stops; not
            negative.
    """

    model_config: ClassVar[ConfigDict] = _SETTINGS_CONFIG

    kind: Literal["trf"] = "trf"
    iteration_limit: int = Field(default=200, ge=1, le=MAX_SAFE_INTEGER)
    convergence_tolerance: float = Field(
        default=DEFAULT_CONVERGENCE_TOLERANCE, ge=0.0, allow_inf_nan=False
    )


def _with_solver(detail: ErrorDetails) -> InitErrorDetails:
    """Turn the error of an unknown option into one that names the option and the solver.

    Args:
        detail (ErrorDetails): One error of the settings. The location of an unknown option is
            the selected solver, then the option.

    Returns:
        InitErrorDetails: The error to raise; unchanged unless it is about an unknown option.
    """
    loc = detail["loc"]
    if detail["type"] != "extra_forbidden":
        return InitErrorDetails(
            type=detail["type"], loc=loc, input=detail["input"], ctx=detail.get("ctx", {})
        )
    foreign = PydanticCustomError(
        NO_OPTION_OF_THE_SOLVER,
        "{option} is no option of the selected solver {solver}",
        {"option": shorten(str(loc[-1])), "solver": str(loc[0])},
    )
    return InitErrorDetails(type=foreign, loc=loc, input=detail["input"])


def _name_the_selected_solver(data: object, handler: ValidatorFunctionWrapHandler) -> object:
    """Say of an option the selected solver does not have which solver is selected.

    It holds for an option of another solver and for a name no solver knows. Every other error
    is kept as it is, so a document still reports all of them at once.

    Args:
        data (object): The settings as given.
        handler (ValidatorFunctionWrapHandler): The validation of the union.

    Returns:
        object: The settings model the union chose.

    Raises:
        ValidationError: With the errors the settings gave, an option the solver does not have
            reported as `NO_OPTION_OF_THE_SOLVER`.
    """  # noqa: DOC502  # raised as `named`, which the rule cannot resolve
    try:
        return handler(data)
    except ValidationError as error:
        details = [_with_solver(detail) for detail in error.errors()]
        named = ValidationError.from_exception_data(error.title, details)
        raise named from None


type FitSettings = Annotated[
    LmSettings | TrfSettings,
    Field(discriminator="kind"),
    WrapValidator(_name_the_selected_solver),
]
"""Solver settings of a fit: one model per solver, told apart by ``kind``, the solver name."""


_REGION_STEPS: Final = 4
"""Steps between the five points that hold height, position, width and background of one line."""


def _grid_step(data: FitData) -> float | None:
    """Return the step the default width bounds count in: the finest one of the axis.

    It is the median step between the distinct unmasked positions, or the mean step of the densest
    five neighbouring ones where that is below half the median. So a region that resolves a line
    is found wherever the fit starts, and two readings close together are no region. Above half,
    the bound is at most 0.2 local steps, which no Gaussian width is known at; the steps of an
    even axis differ by rounding only and keep the median, bit for bit.

    Args:
        data (FitData): The spectrum.

    Returns:
        float | None: The step; None for fewer than two distinct positions.
    """
    left_out = set(data.masked)
    positions = sorted({x for i, x in enumerate(data.x) if i not in left_out})
    steps = [right - left for left, right in pairwise(positions)]
    if not steps:
        return None
    middle = median(steps)
    spans = zip(positions, positions[_REGION_STEPS:], strict=False)
    densest = min(((right - left) / _REGION_STEPS for left, right in spans), default=middle)
    return densest if densest < 0.5 * middle else middle


class FitRequest(BaseModel):
    """Everything an engine needs for one fit.

    Attributes:
        model (FitModel): The model with start values and bounds. A varied width without a
            ``min`` gets the default lower bound of `with_width_floors` from the axis.
        data (FitData): The spectrum.
        settings (FitSettings): Solver settings.
    """

    # A request revalidates instances so that a model_copy that put an invalid model into it is
    # rejected where it enters a FitResult; fit_spectrum takes a request as given.
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    model: FitModel
    data: FitData
    settings: FitSettings = TrfSettings()

    @model_validator(mode="after")
    def _bound_the_widths(self) -> Self:
        """Give each open width its default lower bound (`with_width_floors`).

        The bound needs the axis, so a model alone cannot carry it. It is set here, where model
        and data meet, so that every engine, check and refit reads the same bounds.

        Returns:
            Self: The request with the bounds in its model.
        """
        step = _grid_step(self.data)
        if step is not None:
            object.__setattr__(self, "model", with_width_floors(self.model, step))
        return self


class EngineInfo(BaseModel):
    """Which engine produced an outcome.

    Attributes:
        name (str): Engine name, e.g. ``"spectrafit-core"``.
        version (str): Engine version string.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)


class ActiveBound(BaseModel):
    """A parameter at an active bound by core's rule.

    Attributes:
        name (str): Qualified parameter name.
        side (BoundSide): The bound it sits at.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    name: str
    side: BoundSide


def _no_engine_kind(value: str | None) -> bool:
    """Tell whether an engine warning carries no foreign kind, so that its dump leaves it out.

    Args:
        value (str | None): The ``engine_kind`` of the warning.

    Returns:
        bool: True for None.
    """
    return value is None


class EngineWarning(BaseModel):
    """A warning the engine gave about its result, typed in the SpectraFit 2 vocabulary.

    Attributes:
        kind (EngineWarningKind): What the warning is about (see `EngineWarningKind`).
        parameters (tuple[str, ...]): The qualified names it is about, model order, each once;
            empty for ``no_dof``, which is about the whole fit.
        message (str): The engine's own sentence, not a stable key.
        engine_kind (str | None): The engine's own kind of a warning this app does not know
            (``kind`` is then ``other``); None for every known kind, and left out of the JSON.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    kind: EngineWarningKind
    parameters: tuple[str, ...] = ()
    message: str = Field(min_length=1)
    engine_kind: str | None = Field(default=None, min_length=1, exclude_if=_no_engine_kind)

    @model_validator(mode="after")
    def _engine_kind_iff_other(self) -> Self:
        """Require the engine's own kind exactly for ``other``.

        Returns:
            Self: The unchanged warning.

        Raises:
            ValueError: If ``engine_kind`` is missing for ``other`` or set for a known kind.
        """
        if (self.kind == "other") != (self.engine_kind is not None):
            message = "an engine warning of kind other carries the engine's kind, no other does"
            raise ValueError(message)
        return self

    @property
    def text(self) -> str:
        """Return the sentence a user reads: the message, led by the engine's own kind if foreign.

        Returns:
            str: ``<engine kind>: <message>`` for ``other``, else the message unchanged.
        """
        return self.message if self.engine_kind is None else f"{self.engine_kind}: {self.message}"

    @model_validator(mode="after")
    def _unique_parameters(self) -> Self:
        """Require each parameter once.

        Returns:
            Self: The unchanged warning.

        Raises:
            ValueError: If a name repeats.
        """
        if len(set(self.parameters)) != len(self.parameters):
            message = "an engine warning names a parameter more than once"
            raise ValueError(message)
        return self


class MissingSigma(BaseModel):
    """Why the engine gave one parameter no standard error.

    Attributes:
        name (str): Qualified parameter name.
        reason (NoSigmaReason): ``tied`` for a parameter that follows another one, ``fixed`` for any
            other the fit did not vary, ``at_bound`` for one on a bound, ``rank_deficient`` for one
            the data do not determine, ``not_estimated`` for one the engine could not compute,
            ``no_covariance`` where the engine gave no covariance at all.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    name: str = Field(min_length=1)
    reason: NoSigmaReason


type DerivedKind = Literal["area", "fwhm", "height"]
"""A quantity derived from the fitted parameters of one peak component."""


class ConfirmingSolve(BaseModel):
    """Provenance of a derived sigma taken from a confirming solve, not the fit's own solve.

    spectrafit-core withholds every derived sigma when it reports no success; at an endpoint
    the SpectraFit 2 stationarity check accepts, `spectrafit.fitting.fit_spectrum` solves once
    more from that endpoint and takes the sigma from there when the second solve reproduces the
    first (`spectrafit.fitting.run.CONFIRM_SHIFT`, `CONFIRM_RTOL`).

    Attributes:
        kind (Literal['confirmation_solve']): Where the sigma came from.
        max_shift (NonNegativeFinite): The largest move of a varied parameter in the
            confirming solve, in that parameter's standard errors.
        max_sigma_deviation (NonNegativeFinite): The largest relative deviation of a
            dependency's standard error in the confirming solve from its T0 sigma.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    kind: Literal["confirmation_solve"] = "confirmation_solve"
    max_shift: NonNegativeFinite
    max_sigma_deviation: NonNegativeFinite


def _unconfirmed(confirmation: ConfirmingSolve | None) -> bool:
    """Tell whether a sigma came from the fit's own solve, so a dump leaves the marker out.

    Args:
        confirmation (ConfirmingSolve | None): The marker.

    Returns:
        bool: True for None.
    """
    return confirmation is None


_ENGINE_DERIVED_TEXT: Final = (
    "The raw standard error of the engine, not the one to report. The error to report, or the "
    "reason why there is none, is in `derived` of the fit result."
)


class EngineDerived(BaseModel):
    """A quantity the engine derived from the fitted parameters of one component.

    Exactly one of ``engine_sigma`` and ``reason`` is given: the engine's delta-method standard
    error, or why it withholds one.

    Attributes:
        component (str): Id of the component.
        quantity (DerivedKind): Which quantity.
        value (Finite): The value at the fitted parameters.
        engine_sigma (float | None): The engine's standard error, positive and finite; None
            exactly when ``reason`` is given.
        reason (NoSigmaReason | None): Why the engine gives no standard error.
        confirmed_by (ConfirmingSolve | None): Set when the standard error comes from a
            confirming solve; only with a standard error.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    component: str = Field(min_length=1)
    quantity: DerivedKind
    value: Finite
    engine_sigma: float | None = Field(
        default=None, gt=0.0, allow_inf_nan=False, description=_ENGINE_DERIVED_TEXT
    )
    reason: NoSigmaReason | None = None
    confirmed_by: ConfirmingSolve | None = Field(default=None, exclude_if=_unconfirmed)

    @model_validator(mode="after")
    def _one_of_error_and_reason(self) -> Self:
        """Require exactly one of a standard error and a reason.

        Returns:
            Self: The unchanged entry.

        Raises:
            ValueError: If both or neither are given, or a confirmation marker has no
                standard error.
        """
        if (self.engine_sigma is None) == (self.reason is None):
            message = (
                f"the {self.quantity} of component {self.component} needs a standard error or a "
                "reason, exactly one"
            )
            raise ValueError(message)
        if self.confirmed_by is not None and self.engine_sigma is None:
            message = (
                f"the {self.quantity} of component {self.component} is confirmed but has no "
                "standard error"
            )
            raise ValueError(message)
        return self


def _no_derived(derived: tuple[BaseModel, ...]) -> bool:
    """Tell whether no quantity was derived, so that a dump leaves the field out.

    Args:
        derived (tuple[BaseModel, ...]): The derived entries.

    Returns:
        bool: True for ``()``: an outcome or result without them keeps the bytes it had.
    """
    return not derived


def _no_dof(dof: int | None) -> bool:
    """Tell whether an engine stated no covariance degrees of freedom, so a dump leaves it out.

    Args:
        dof (int | None): The stated degrees of freedom.

    Returns:
        bool: True for None: an outcome without them keeps the bytes it had.
    """
    return dof is None


class EngineOutcome(BaseModel):
    """What an engine returned, its verdict carried unchanged.

    One exception: a standard error the engine's own warning calls unidentified or
    ill-conditioned is withheld (None, its reason in ``missing_sigma``), as the engine states
    that it carries no correct digit.

    Attributes:
        engine (EngineInfo): The engine.
        success (bool): The engine's own verdict.
        message (str): The engine's own termination message.
        parameters (tuple[FittedParameter, ...]): Every model parameter, model order. The
            covariance has another order, so never pair the two by position: read both by name.
        covariance (Covariance | None): The engine's covariance of the varied parameters, in the
            order of its own ``names`` (spectrafit-core sorts them), not of ``parameters``. Read it
            by name with `Covariance.entry`.
        rss (float): Residual sum of squares at the endpoint, sigma-weighted when sigma is given.
        dof (int): Degrees of freedom, points minus varied parameters.
        n_iterations (int): Iterations the engine reports.
        n_evaluations (int | None): Model evaluations, if the engine reports them.
        warnings (tuple[EngineWarning, ...]): The engine's warnings about its result, in its
            order; `FitResult` carries them first among its warnings.
        missing_sigma (tuple[MissingSigma, ...]): The engine's reason for each parameter it
            gave no standard error, model order; a parameter not listed has a standard error or
            came from an engine that states no reason.
        at_bound (tuple[ActiveBound, ...]): The varied parameters the engine says end on a
            finite bound, with the side, model order; empty from an engine that states none.
        derived (tuple[EngineDerived, ...]): The quantities the engine derived from the fitted
            parameters, each component and quantity once; empty from an engine that derives
            none, and left out of the JSON then.
        covariance_dof (int | None): The degrees of freedom the engine divided the residual sum
            of squares by for its covariance without sigma (points used minus held parameters
            minus the rank of the kept columns); None from an engine that states none or gave no
            covariance, and left out of the JSON then.
    """

    # Revalidates instances, since a model_copy skips field validation.
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    engine: EngineInfo
    success: bool
    message: str
    parameters: tuple[FittedParameter, ...] = Field(min_length=1)
    covariance: Covariance | None = None
    rss: float = Field(ge=0.0, allow_inf_nan=False)
    dof: int
    n_iterations: int = Field(ge=0)
    n_evaluations: int | None = Field(default=None, ge=0)
    warnings: tuple[EngineWarning, ...] = ()
    missing_sigma: tuple[MissingSigma, ...] = ()
    at_bound: tuple[ActiveBound, ...] = ()
    derived: tuple[EngineDerived, ...] = Field(default=(), exclude_if=_no_derived)
    covariance_dof: int | None = Field(default=None, exclude_if=_no_dof)

    def derived_entry(self, component: str, quantity: DerivedKind) -> EngineDerived | None:
        """Return what the engine derived for one quantity of one component.

        Args:
            component (str): Id of the component.
            quantity (DerivedKind): Which quantity.

        Returns:
            EngineDerived | None: The entry; None if the engine derived none.
        """
        return next(
            (d for d in self.derived if d.component == component and d.quantity == quantity),
            None,
        )

    def sigma_reason(self, name: str) -> NoSigmaReason | None:
        """Return the engine's reason that a parameter has no standard error.

        Args:
            name (str): Qualified parameter name.

        Returns:
            NoSigmaReason | None: The reason in ``missing_sigma``; None for a parameter it does
                not list.
        """
        return next((m.reason for m in self.missing_sigma if m.name == name), None)

    @model_validator(mode="after")
    def _check_missing_sigma(self) -> Self:
        """Require each reason to name a parameter once, and one without a standard error.

        Returns:
            Self: The unchanged outcome.

        Raises:
            ValueError: If a reason names a parameter that is not in ``parameters``, that has a
                standard error, or that another reason names.
        """
        errors = {p.name: p.engine_sigma for p in self.parameters}
        names = [m.name for m in self.missing_sigma]
        if len(set(names)) != len(names):
            message = "missing_sigma names a parameter more than once"
            raise ValueError(message)
        for name in names:
            if name not in errors:
                message = f"missing_sigma names {name!r}, which is not a parameter of the outcome"
                raise ValueError(message)
            if errors[name] is not None:
                message = f"missing_sigma names {name!r}, which has a standard error"
                raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _unique_derived(self) -> Self:
        """Require each derived quantity of a component once.

        Returns:
            Self: The unchanged outcome.

        Raises:
            ValueError: If a component and quantity repeat.
        """
        keys = [(d.component, d.quantity) for d in self.derived]
        if len(set(keys)) != len(keys):
            message = "the engine derived a quantity of a component more than once"
            raise ValueError(message)
        return self


def _unset(value: BaseModel | float | str | None) -> bool:
    """Tell whether an optional field is unset, so its dump leaves it out.

    Args:
        value (BaseModel | float | str | None): The field's value.

    Returns:
        bool: True for None.
    """
    return value is None


def _is_used(column: str) -> bool:
    """Tell whether a column is an ordinary one, so its serialized rule leaves the status out.

    Args:
        column (str): The status.

    Returns:
        bool: True for ``used``: such a rule keeps the bytes it had before the status existed.
    """
    return column == "used"


class DifferenceRule(BaseModel):
    """How one free parameter's Jacobian column was formed.

    Attributes:
        name (str): Qualified parameter name.
        kind (DifferenceKind): Central, one-sided into the box, or excluded.
        step (float): The step used; 0 when excluded or refused.
        column (ColumnStatus): Whether the column was used, is unresolved or was refused; left
            out of the serialized rule when it was used.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    name: str
    kind: DifferenceKind
    step: float = Field(ge=0.0, allow_inf_nan=False)
    column: ColumnStatus = Field(default="used", exclude_if=_is_used)


class UnseenShape(BaseModel):
    """Shape parameters of one component that were not checked at the endpoint.

    Attributes:
        names (tuple[str, ...]): The qualified names, all of one component.
        why (Literal['height_zero', 'no_effect', 'left_out']): ``height_zero``: the height of the
            component is zero, so the data do not see them. ``no_effect``: the data do not see them
            at this value, as a rate on its plateau. ``left_out``: the check leaves them out,
            because the component adds nothing noticeable and its height is at a bound.
            That says nothing about the data: with a shared or tied parameter they may see it
            through another component.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    names: tuple[str, ...] = Field(min_length=1)
    why: Literal["height_zero", "no_effect", "left_out"]


def _all_seen(unseen: tuple[UnseenShape, ...]) -> bool:
    """Tell whether a check has nothing to add, so its serialized form keeps the bytes it had.

    Args:
        unseen (tuple[UnseenShape, ...]): The shapes the data do not see.

    Returns:
        bool: True for none.
    """
    return not unseen


class StationarityCheck(BaseModel):
    """The SpectraFit 2 stationarity block of every fit result.

    Attributes:
        chi2 (float | None): χ² (sigma-weighted) or RSS at the endpoint; None for a fit under the
            Poisson likelihood, which has none.
        deviance (float | None): The goodness of a Poisson fit: twice the distance of its
            log-likelihood from the one of a perfect fit. None, and left out of the serialized
            check, for every other fit.
        dof (int): Degrees of freedom.
        decrease_kind (DecreaseKind): Which decrease decides.
        predicted_decrease (float): Δχ² or Δχ²_s predicted by the Gauss-Newton step.
        gn_rel (float): ΔRSS / RSS, reported for parity with core; never decides.
        realised_decrease (float): χ² decrease realised along the clipped step, same units
            as ``predicted_decrease``; negative if the step made it worse.
        tau (float): Tolerance.
        passed (bool): ``predicted_decrease <= tau``.
        active (tuple[ActiveBound, ...]): Free parameters at an active bound.
        held (tuple[str, ...]): Active parameters whose gradient points out of the box.
        excluded (tuple[str, ...]): Shape parameters of a component whose amplitude is at
            a bound; disjoint from ``held``.
        rules (tuple[DifferenceRule, ...]): One per free parameter.
        unseen (tuple[UnseenShape, ...]): What the label "at rest here" names beside
            ``excluded``: shape parameters whose difference column is rounding only. Text only, it
            changes no number. Left out of the
            serialized form when empty; `spectrafit.fitting.stationarity.unseen_shapes` gives
            every named shape.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    chi2: float | None = Field(ge=0.0, allow_inf_nan=False)
    deviance: float | None = Field(default=None, ge=0.0, allow_inf_nan=False, exclude_if=_unset)
    dof: int
    decrease_kind: DecreaseKind
    predicted_decrease: float = Field(ge=0.0, allow_inf_nan=False)
    gn_rel: float = Field(ge=0.0, allow_inf_nan=False)
    realised_decrease: float = Field(allow_inf_nan=False)
    tau: float = Field(gt=0.0, allow_inf_nan=False)
    passed: bool
    active: tuple[ActiveBound, ...] = ()
    held: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()
    rules: tuple[DifferenceRule, ...] = ()
    unseen: tuple[UnseenShape, ...] = Field(default=(), exclude_if=_all_seen)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        """Require one goodness, ``passed`` to match the decrease, and disjoint sets.

        Returns:
            Self: The unchanged check.

        Raises:
            ValueError: If a rule is broken.
        """
        if (self.chi2 is None) != (self.deviance is not None):
            message = "a fit has a chi2, or a deviance under the Poisson likelihood, not both"
            raise ValueError(message)
        if self.passed != (self.predicted_decrease <= self.tau):
            message = "passed must equal predicted_decrease <= tau"
            raise ValueError(message)
        overlap = sorted(set(self.held) & set(self.excluded))
        if overlap:
            message = f"held and excluded overlap: {overlap}"
            raise ValueError(message)
        return self


class StationarityWarning(BaseModel):
    """Warning attached when the predicted decrease exceeds τ.

    Attributes:
        kind (Literal['non_stationary_endpoint']): Warning kind.
        predicted_decrease (float): As in the check.
        realised_decrease (float): As in the check.
        tau (float): The tolerance.
        held (tuple[str, ...]): Held parameters.
        excluded (tuple[str, ...]): Excluded parameters.
        message (str): One sentence for the report.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    kind: Literal["non_stationary_endpoint"] = "non_stationary_endpoint"
    predicted_decrease: float = Field(ge=0.0, allow_inf_nan=False)
    realised_decrease: float = Field(allow_inf_nan=False)
    tau: float = Field(gt=0.0, allow_inf_nan=False)
    held: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()
    message: str = Field(min_length=1)


class CorrelatedResidualsWarning(BaseModel):
    """Warning that neighbouring residuals of the fit are not independent.

    The error bars assume independent noise; correlated noise or a wrong or incomplete model can
    cause the pattern. The warning changes no value, withholds no sigma and leaves ``success``.

    Attributes:
        kind (Literal['correlated_residuals']): Warning kind.
        level_version (str): Version of the level, the one of `FitResult.residual_correlation`.
        lags (int): Lags of the Ljung-Box statistic.
        lag1 (float): Lag-1 autocorrelation of the residuals in ``x`` order.
        statistic (float): The Ljung-Box statistic.
        p_value (float): Its chi-squared tail with ``lags`` degrees of freedom.
        message (str): One line for the report.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    kind: Literal["correlated_residuals"] = "correlated_residuals"
    level_version: str = Field(min_length=1, max_length=64)
    lags: int = Field(ge=1)
    lag1: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    statistic: float = Field(ge=0.0, allow_inf_nan=False)
    p_value: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    message: str = Field(min_length=1)


class EstimateShiftWarning(BaseModel):
    """Warning that the bend of the model shifts the estimates of the fit.

    The error bars take the model as straight. Where it bends within an error bar the estimates are
    shifted on average, by the amount `spectrafit.fitting.estimate_shift` predicts. The warning
    changes no value, withholds no sigma and leaves ``success``. The verdict of the T0 result
    carries a reason of the same name, which the stored result keeps.

    Attributes:
        kind (Literal['shifted_estimates']): Warning kind.
        parameters (tuple[str, ...]): The parameters whose predicted shift is above the limit,
            model order.
        shift (float): The largest predicted shift among them, in error bars. It can be twice the
            true one where it is large.
        message (str): One line for the report.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    kind: Literal["shifted_estimates"] = "shifted_estimates"
    parameters: tuple[str, ...] = Field(min_length=1)
    shift: float = Field(gt=0.0, allow_inf_nan=False)
    message: str = Field(min_length=1)


class PlateauWarning(BaseModel):
    """Warning that the fit stopped where a parameter no longer changes the curve.

    Nothing confirms that the fit converged in that parameter: the slope the solver follows has
    vanished, so it stopped on a plateau. It may be the best fit or not; the stationarity check,
    which reads the same slope, passes (`spectrafit.fitting.plateau`). The warning changes no
    value, no sigma and not the engine's own ``success``, which every door shows beside it.

    Attributes:
        kind (Literal['stopped_on_plateau']): Warning kind.
        parameters (tuple[str, ...]): The parameters without influence on the curve, model order.
        message (str): What happened and the next step, for the report.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    kind: Literal["stopped_on_plateau"] = "stopped_on_plateau"
    parameters: tuple[str, ...] = Field(min_length=1)
    message: str = Field(min_length=1)


class UnequalNoiseWarning(BaseModel):
    """Warning that one noise scale was used for spectra whose noise differs.

    The error bars of what belongs to one spectrum alone, such as its height, are then too large
    for a quiet spectrum and too small for a noisy one (`spectrafit.fitting.unequal_noise`). A model
    that fits one spectrum worse than the others looks the same. No value or sigma changes.

    Attributes:
        kind (Literal['unequal_noise']): Warning kind.
        spectra (tuple[NonNegativeInt, ...]): The spectra that differ from the others,
            from 0, ascending.
        ratios (tuple[NonNegativeFinite, ...]): For each of them the noise it shows over the noise
            the error bars are based on.
        message (str): What it does to the error bars and the next step, for the report.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    kind: Literal["unequal_noise"] = "unequal_noise"
    spectra: tuple[NonNegativeInt, ...] = Field(min_length=1)
    ratios: tuple[NonNegativeFinite, ...] = Field(min_length=1)
    message: str = Field(min_length=1)

    @model_validator(mode="after")
    def _one_ratio_each(self) -> Self:
        """Require the spectra ascending, each once and with a ratio.

        Returns:
            Self: The unchanged warning.

        Raises:
            ValueError: If they repeat, are out of order or their number is not that of the ratios.
        """
        if list(self.spectra) != sorted(set(self.spectra)) or len(self.spectra) != len(self.ratios):
            message = "a warning on unequal noise names each spectrum once, ascending, with a ratio"
            raise ValueError(message)
        return self


class ConditionSigmaWarning(BaseModel):
    """Warning that the error bars leave out the uncertainty of a measured condition.

    A parameter follows the condition, or the condition is the zero of an energy-loss axis, from
    which all positions are measured. The fit takes it as exact, so the error bars can be far too
    small (`spectrafit.fitting.condition_sigma`). No value or sigma changes.

    Attributes:
        kind (Literal['condition_sigma_left_out']): Warning kind.
        condition (str): The name of the condition.
        parameters (tuple[str, ...]): The parameters it moves, by their names in the model.
        shifts (tuple[NonNegativeFinite, ...]): How far one standard uncertainty moves each of
            them in the spectrum where it is largest, in the unit of the parameter.
        message (str): What is missing and the next step, for the report.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    kind: Literal["condition_sigma_left_out"] = "condition_sigma_left_out"
    condition: str = Field(min_length=1)
    parameters: tuple[str, ...] = Field(min_length=1)
    shifts: tuple[NonNegativeFinite, ...] = Field(min_length=1)
    message: str = Field(min_length=1)

    @model_validator(mode="after")
    def _one_shift_each(self) -> Self:
        """Require one shift for each parameter.

        Returns:
            Self: The unchanged warning.

        Raises:
            ValueError: If their numbers differ.
        """
        if len(self.parameters) != len(self.shifts):
            message = "a warning on the sigma of a condition has one shift for each parameter"
            raise ValueError(message)
        return self


type IdentifiabilityKind = Literal[
    "likely_undetermined", "likely_correlated", "likely_at_bound", "identifiability_not_checked"
]
"""What the identifiability lint says about parameters before a fit."""

_IDENTIFIABILITY_KINDS: Final[tuple[IdentifiabilityKind, ...]] = (
    "likely_undetermined",
    "likely_correlated",
    "likely_at_bound",
    "identifiability_not_checked",
)
"""The members of `IdentifiabilityKind`; a tuple, since an input kind may be unhashable."""


class IdentifiabilityWarning(BaseModel):
    """A finding of the identifiability lint, made before the solver ran.

    It is a prediction from the model, its bounds and the data axis, never a verdict on the fit,
    and it refuses nothing. The fit's own correlations, bounds and sigmas are in the result.

    Attributes:
        kind (IdentifiabilityKind): ``likely_undetermined`` for parameters the axis does not
            fix, ``likely_correlated`` for parameters likely to end with a correlation above 0.9
            in magnitude (no fit warns of it; the saved JSON of a fit may hold it),
            ``likely_at_bound`` for one likely to end at a bound,
            ``identifiability_not_checked`` where the model could not be read.
        parameters (tuple[str, ...]): The qualified names it is about, sorted, each once.
        message (str): The reason, one sentence for the report.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    kind: IdentifiabilityKind
    parameters: tuple[str, ...] = Field(min_length=1)
    message: str = Field(min_length=1)

    @model_validator(mode="after")
    def _sorted_parameters(self) -> Self:
        """Require the parameters sorted, each once.

        Returns:
            Self: The unchanged warning.

        Raises:
            ValueError: If they are unsorted or repeat.
        """
        if list(self.parameters) != sorted(set(self.parameters)):
            message = "an identifiability warning names its parameters sorted, each once"
            raise ValueError(message)
        return self


class LowCountsWarning(BaseModel):
    """Warning that raw counts are too low for the ``sqrt(max(y, 1))`` weighting.

    A count that happens to be low gets a small sigma and so pulls the fit down: the lower the
    counts, the more the fit misses them. `spectrafit.fitting.counting.low_counts_warning`
    predicts by how much for every component. A background is named already where the shift is more
    than 0.4 of its error bar: it reads about one count low, while peaks may be right.
    The counts are declared, or the data look like counts and the message says so.

    Attributes:
        kind (Literal['low_counts']): Warning kind.
        components (tuple[str, ...]): Ids of the components over a limit, model order.
        shift (float): The largest predicted shift among them, as a fraction of the area of the
            component; for a background beside another component of one count per point at least.
        message (str): One sentence for the report.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    kind: Literal["low_counts"] = "low_counts"
    components: tuple[str, ...] = Field(min_length=1)
    shift: float = Field(gt=0.0, allow_inf_nan=False)
    message: str = Field(min_length=1)


_TAG_OF_KIND: Final[Mapping[str, str]] = MappingProxyType(
    {
        "non_stationary_endpoint": "stationarity",
        "correlated_residuals": "correlation",
        "low_counts": "low_counts",
        "shifted_estimates": "shift",
        "stopped_on_plateau": "plateau",
        "unequal_noise": "unequal_noise",
        "condition_sigma_left_out": "condition_sigma",
    }
)
"""The branch of `FitWarning` of each kind that is the only one of its warning class."""


def _warning_tag(value: object) -> str:
    """Tag the branch of `FitWarning` by the class or the kind of a warning.

    Args:
        value (object): A warning or the dict being validated.

    Returns:
        str: ``stationarity`` for a `StationarityWarning` or a dict of its kind (or without a
            kind, as its kind is its default), ``identifiability`` for an
            `IdentifiabilityWarning` or a dict of one of its kinds, ``correlation`` for a
            `CorrelatedResidualsWarning` or a dict of its kind, ``low_counts`` for a
            `LowCountsWarning` or a dict of its kind, ``shift`` for an `EstimateShiftWarning` or a
            dict of its kind, ``plateau`` for a `PlateauWarning` or a dict of its kind,
            ``unequal_noise`` for an `UnequalNoiseWarning` or a dict of its kind,
            ``condition_sigma`` for a `ConditionSigmaWarning` or a dict of its kind, ``engine``
            otherwise.
    """
    if isinstance(value, IdentifiabilityWarning):
        return "identifiability"
    if isinstance(
        value,
        StationarityWarning
        | CorrelatedResidualsWarning
        | LowCountsWarning
        | EstimateShiftWarning
        | PlateauWarning
        | UnequalNoiseWarning
        | ConditionSigmaWarning,
    ):
        kind: object = value.kind
    else:
        kind = value.get("kind", "non_stationary_endpoint") if isinstance(value, dict) else None
    if isinstance(kind, str) and kind in _TAG_OF_KIND:
        return _TAG_OF_KIND[kind]
    return "identifiability" if kind in _IDENTIFIABILITY_KINDS else "engine"


type FitWarning = Annotated[
    Annotated[EngineWarning, Tag("engine")]
    | Annotated[StationarityWarning, Tag("stationarity")]
    | Annotated[CorrelatedResidualsWarning, Tag("correlation")]
    | Annotated[IdentifiabilityWarning, Tag("identifiability")]
    | Annotated[LowCountsWarning, Tag("low_counts")]
    | Annotated[EstimateShiftWarning, Tag("shift")]
    | Annotated[PlateauWarning, Tag("plateau")]
    | Annotated[UnequalNoiseWarning, Tag("unequal_noise")]
    | Annotated[ConditionSigmaWarning, Tag("condition_sigma")],
    Discriminator(_warning_tag),
]
"""A warning of a fit result: the engine's, the SpectraFit 2 stationarity check's, the one for
correlated residuals, that raw counts are too low, that the bend of the model shifts the
estimates, that the fit stopped on a plateau, that spectra fitted with one noise scale differ in
their noise, that the uncertainty of a condition is left out, or a finding the identifiability
lint made before the fit."""


def _absent(value: BaseModel | str | None) -> bool:
    """Tell whether an optional field is unset, so that its dump leaves the key out.

    Args:
        value (BaseModel | str | None): The field's value.

    Returns:
        bool: True for None.
    """
    return value is None


def _check_marks(owner: str, sigma: Uncertainty, marks: tuple[str, ...]) -> None:
    """Require a conditional mark to sit on a `Sigma` and to be sorted without repeats.

    Args:
        owner (str): The name the error message gives.
        sigma (Uncertainty): The sigma the mark belongs to.
        marks (tuple[str, ...]): The parameters the sigma is conditional on.

    Raises:
        ValueError: If the mark sits on a `NoSigma`, or is unsorted or repeats.
    """
    if marks and isinstance(sigma, NoSigma):
        message = f"{owner} has no Sigma, so it is conditional on nothing: {list(marks)}"
        raise ValueError(message)
    if list(marks) != sorted(set(marks)):
        message = f"{owner} is conditional on {list(marks)}: sort them, without repeats"
        raise ValueError(message)


ROBUST_LABEL: Final = "robust (HC0)"
"""The label every door puts on a robust standard error."""


class RobustError(BaseModel):
    """The robust standard error beside the normal one, or the typed reason there is none.

    Only a fit of data without a sigma has one: the square root of the parameter's
    diagonal entry of the HC0 sandwich T0 stores (`T0Diagnostics.sandwich`, White 1980). It
    allows for noise whose size changes along the spectrum, never replaces the normal error and
    does not repair what ``not_repaired`` lists.

    Attributes:
        label (Literal['robust (HC0)']): What the number is, the same words in every door.
        value (float | None): The standard error, positive; None, and left out of the JSON,
            where there is none.
        sigma_withheld (NoSigmaReason | None): Why there is none; None, and left out of the JSON,
            with a value.
        not_repaired (tuple[Literal['correlated_noise'], Literal['wrong_model']]): What makes
            the robust error as wrong as the normal one.

    Examples:
        >>> RobustError(sigma_withheld="at_bound").model_dump(exclude={"not_repaired"})
        {'label': 'robust (HC0)', 'sigma_withheld': 'at_bound'}
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    label: Literal["robust (HC0)"] = ROBUST_LABEL
    value: float | None = Field(default=None, gt=0.0, allow_inf_nan=False, exclude_if=_unset)
    sigma_withheld: NoSigmaReason | None = Field(default=None, exclude_if=_unset)
    not_repaired: tuple[Literal["correlated_noise"], Literal["wrong_model"]] = (
        "correlated_noise",
        "wrong_model",
    )

    @model_validator(mode="after")
    def _value_or_reason(self) -> Self:
        """Require exactly one of the number and the reason there is none.

        Returns:
            Self: The unchanged entry.

        Raises:
            ValueError: If both or neither are given.
        """
        if (self.value is None) == (self.sigma_withheld is None):
            message = "a robust standard error is either a number or the reason there is none"
            raise ValueError(message)
        return self


class ParameterSigma(BaseModel):
    """The sigma every door shows for one parameter, or the typed reason it shows none.

    Decided once per fit by `spectrafit.fitting.sigma_policy.parameter_sigmas`; the report and
    batch rows, the stored result, the notebook view, the JSON of the MCP door and the
    derived-quantity gate read it and decide nothing of their own.

    Attributes:
        name (str): Qualified parameter name.
        sigma (Uncertainty): `Sigma` with method ``engine_covariance``, the engine's standard
            error on T0's scale, or, where the two scales cannot be matched, T0's own `Sigma`
            with its ``t0_covariance_*`` method; or `NoSigma` with the reason none is shown
            (``zero_sigma`` included: an error below the resolution of the value is no number
            a door shows).
        conditional_on (tuple[str, ...]): The other parameters held at a bound, by the engine or
            by T0, that the sigma is conditional on, sorted; only a `Sigma` carries it. A robust
            value is conditional on the same parameters.
        robust (RobustError | None): The robust standard error beside the sigma, or why there is
            none; None, and left out of the JSON, for data with a sigma.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    name: str = Field(min_length=1)
    sigma: Uncertainty
    conditional_on: tuple[str, ...] = ()
    robust: RobustError | None = Field(default=None, exclude_if=_unset)

    @property
    def shown(self) -> float | None:
        """Give the number a door shows as the sigma.

        Returns:
            float | None: The value of a `Sigma`; None for every `NoSigma`.
        """
        return self.sigma.value if isinstance(self.sigma, Sigma) else None

    @property
    def sigma_withheld(self) -> NoSigmaReason | None:
        """Give the reason a door shows no number.

        Returns:
            NoSigmaReason | None: The reason of the `NoSigma`; None where `shown` is a number.
        """
        return None if isinstance(self.sigma, Sigma) else self.sigma.reason

    @property
    def method(self) -> PolicySigmaMethod | None:
        """Give the method a door names beside the shown number.

        Returns:
            PolicySigmaMethod | None: The method of the `Sigma`; None for a `NoSigma` (and for
                a method no policy rule gives, which `_check_method` refuses on construction).
        """
        if not isinstance(self.sigma, Sigma):
            return None
        match self.sigma.method:
            case "engine_covariance" | "t0_covariance_absolute" | "t0_covariance_scaled" as method:
                return method
            case _:
                return None

    @model_validator(mode="after")
    def _check_method(self) -> Self:
        """Require a shown sigma to carry a method the policy gives.

        Returns:
            Self: The unchanged entry.

        Raises:
            ValueError: If the `Sigma` carries a method that is no `PolicySigmaMethod`.
        """
        if isinstance(self.sigma, Sigma) and self.sigma.method not in _POLICY_METHODS:
            message = f"{self.name}: no sigma policy rule gives {self.sigma.method}"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _check_robust(self) -> Self:
        """Refuse a robust number beside a withheld sigma.

        Returns:
            Self: The unchanged entry.

        Raises:
            ValueError: If the sigma is a `NoSigma` and the robust error has a value.
        """
        if self.shown is None and self.robust is not None and self.robust.value is not None:
            message = f"{self.name} withholds its sigma, so it shows no robust one"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _check_conditional(self) -> Self:
        """Require a valid mark that does not name the parameter itself.

        Returns:
            Self: The unchanged entry.

        Raises:
            ValueError: If the mark sits on a `NoSigma`, is unsorted, repeats or names the
                parameter itself.
        """
        _check_marks(self.name, self.sigma, self.conditional_on)
        if self.name in self.conditional_on:
            message = f"{self.name} cannot be conditional on itself"
            raise ValueError(message)
        return self


class ParameterSigmas(BaseModel):
    """The sigma policy of one fit: what every door shows for each parameter.

    Attributes:
        factor (float | None): `spectrafit.fitting.derived.noise_factor`, the factor that put
            each shown engine error on T0's scale; None where the scales cannot be matched, and
            then a parameter shows T0's own sigma, with T0's method, or T0's reason.
        held (tuple[str, ...]): The parameters held at a bound by the engine (its ``at_bound``)
            or by T0 (its ``at_bound``), sorted: the engine's shown sigma is conditional on them
            but its own parameter, T0's own sigma on T0's part of them only. A derived sigma is
            conditional on the engine's held set only, whose columns the engine's covariance
            holds fixed.
        parameters (tuple[ParameterSigma, ...]): One per parameter of the outcome, in its order.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    factor: float | None = Field(gt=0.0, allow_inf_nan=False)
    held: tuple[str, ...] = ()
    parameters: tuple[ParameterSigma, ...] = Field(min_length=1)

    def of(self, name: str) -> ParameterSigma:
        """Return the entry of one parameter, by name: its error, or the reason there is none.

        Args:
            name (str): Qualified parameter name.

        Returns:
            ParameterSigma: The entry; its ``sigma`` is a `Sigma` or a `NoSigma`.

        Raises:
            UnknownParameterError: If no parameter has that name; the message lists close names.
        """
        for entry in self.parameters:
            if entry.name == name:
                return entry
        problem = f"the fit has no parameter {shorten(name)}"
        raise UnknownParameterError(
            problem, close_names(name, [entry.name for entry in self.parameters])
        )

    @property
    def with_sigma(self) -> tuple[str, ...]:
        """Return the parameters that are shown with a standard error.

        Returns:
            tuple[str, ...]: Their names, in the order of the outcome.
        """
        return tuple(entry.name for entry in self.parameters if entry.shown is not None)

    @model_validator(mode="after")
    def _check_held(self) -> Self:
        """Require the held set sorted without repeats, and unique parameter names.

        Returns:
            Self: The unchanged policy.

        Raises:
            ValueError: If ``held`` is unsorted or repeats, a name repeats, the engine's
                sigma is not conditional on exactly the held parameters but its own, or T0's
                own sigma is conditional on a parameter outside the held set. T0's sigma is
                conditional on T0's held set only, which the policy does not store
                apart, so only the subset is checked.
        """
        if list(self.held) != sorted(set(self.held)):
            message = f"held {list(self.held)}: sort them, without repeats"
            raise ValueError(message)
        names = [entry.name for entry in self.parameters]
        if len(set(names)) != len(names):
            message = "the sigma policy names a parameter more than once"
            raise ValueError(message)
        for entry in self.parameters:
            marks = tuple(name for name in self.held if name != entry.name)
            if entry.method == "engine_covariance" and entry.conditional_on != marks:
                message = f"{entry.name} must be conditional on {list(marks)}"
                raise ValueError(message)
            if not set(entry.conditional_on) <= set(marks):
                message = f"{entry.name} is conditional on parameters outside {list(marks)}"
                raise ValueError(message)
        return self


type DependencyReason = NoSigmaReason | Literal["not_resolved"]
"""Why there is no dependency: the reason the parameter shows no error, ``no_covariance`` also where
the covariance behind the error is missing or incomplete, and ``not_resolved`` where the parameters
are so close to dependent that fewer than two digits of the number would be real."""


class ParameterDependency(BaseModel):
    """How strongly one parameter of a fit depends on the others, worked out when it is shown.

    Attributes:
        name (str): The parameter.
        dependency (float | None): The square of the multiple correlation of the parameter with the
            others that have an error: 0 for none, close to 1 where they can nearly replace it.
            It is rounded to the digits that are real, two of 1 less the value, so it is never 1.
        dependency_withheld (DependencyReason | None): Why there is none; left out of the JSON
            otherwise.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    name: str = Field(min_length=1)
    dependency: float | None = Field(default=None, ge=0.0, lt=1.0, allow_inf_nan=False)
    dependency_withheld: DependencyReason | None = Field(default=None, exclude_if=_absent)

    @model_validator(mode="after")
    def _value_or_reason(self) -> Self:
        """Require a value or a reason, not both.

        Returns:
            Self: The unchanged entry.

        Raises:
            ValueError: If both or neither is given.
        """
        if (self.dependency is None) == (self.dependency_withheld is None):
            message = f"{self.name} needs a dependency or the reason there is none"
            raise ValueError(message)
        return self


DEPENDENCIES_TEXT: Final = (
    "How strongly each parameter depends on the others that show an error: the square of its "
    "multiple correlation with them, from the covariance behind the shown errors. 0 is "
    "independent; close to 1 the others can nearly replace it, which is no fault by itself. Two "
    "digits of 1 less the value are real and shown. Worked out when it is shown, never stored and "
    "left out of a shard or a batch."
)
"""The description of ``dependencies`` in the JSON schema of a fit."""


def _without_dependencies(data: object) -> object:
    """Leave ``dependencies`` out of a fit that is read, since they are worked out again.

    Args:
        data (object): The input: a mapping, or an instance that is passed through.

    Returns:
        object: The mapping without them; anything else unchanged.
    """
    if not isinstance(data, dict):
        return data
    return {key: value for key, value in data.items() if key != "dependencies"}


class DerivedQuantity(BaseModel):
    """A quantity derived from the fitted parameters of one peak component, with its evidence.

    Every value carries a `Sigma` or the typed reason there is none, never NaN. A value the engine
    did not derive (it is not finite there, or the engine
    derives none) is None and its sigma is a `NoSigma`.

    Attributes:
        component (str): Id of the component.
        quantity (DerivedKind): ``height`` (the peak value), ``area`` (the integral over the
            real line) or ``fwhm`` (the full width at half maximum).
        value (Finite | None): The value at the fitted parameters; None where none was derived.
        sigma (Uncertainty): `Sigma`, or the typed reason there is none.
        unit (str): Unit of value and sigma, derived from the data's units.
        conditional_on (tuple[str, ...]): The parameters the engine put on a bound, sorted: its
            covariance, and so the sigma, holds them fixed. Only a `Sigma` carries it.
        confirmed_by (ConfirmingSolve | None): Set when the sigma comes from a confirming
            solve (`ConfirmingSolve`); only a `Sigma` carries it.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    component: str = Field(min_length=1)
    quantity: DerivedKind
    value: Finite | None
    sigma: Uncertainty
    unit: str
    conditional_on: tuple[str, ...] = ()
    confirmed_by: ConfirmingSolve | None = Field(default=None, exclude_if=_unconfirmed)

    @property
    def name(self) -> str:
        """Give the qualified name ``<component id>.<quantity>``.

        Returns:
            str: The name, e.g. ``"g.area"``.
        """
        return f"{self.component}.{self.quantity}"

    @model_validator(mode="after")
    def _evidence(self) -> Self:
        """Require a `NoSigma` for a missing value and a valid conditional mark.

        Returns:
            Self: The unchanged quantity.

        Raises:
            ValueError: If a missing value has a `Sigma`, or the conditional mark is unsorted,
                repeats or sits on a `NoSigma`.
        """
        if self.value is None and isinstance(self.sigma, Sigma):
            message = f"{self.name} has no value, so it cannot have a sigma"
            raise ValueError(message)
        marks = self.conditional_on
        if marks and isinstance(self.sigma, NoSigma):
            message = f"{self.name} has no Sigma, so it is conditional on nothing: {list(marks)}"
            raise ValueError(message)
        if self.confirmed_by is not None and isinstance(self.sigma, NoSigma):
            message = f"{self.name} has no Sigma, so no solve confirmed one"
            raise ValueError(message)
        if list(marks) != sorted(set(marks)):
            message = f"{self.name} is conditional on {list(marks)}: sort them, without repeats"
            raise ValueError(message)
        return self


class ShownWarning(BaseModel):
    """One warning a fit shows the user in every door.

    Attributes:
        kind (str): Stable kind, such as ``non_stationary_endpoint`` or a T0 verdict reason.
        message (str): One sentence on one line.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    kind: str = Field(min_length=1)
    message: str = Field(min_length=1)


type RatioReason = Literal[
    "zero_denominator",
    "unbounded_interval",
    "confirming_solve",
    "engine_disagreement",
    "no_first_order_change",
]
"""Why the ratio of two areas has no sigma though both areas may have one.

``zero_denominator``: the second area is zero, or so small that the ratio is not finite; there is no
value either. ``unbounded_interval``: the second area is known so badly that the 95 % interval of
the ratio has no end. ``confirming_solve``: the sigma of an area comes from a second solve, which
says nothing about how the two areas move together. ``engine_disagreement``: an area or its error,
worked out again for the ratio, is not the one of the engine. ``no_first_order_change``: no free
parameter moves the ratio to first order, as where ties fix it; this is no proof that it is exact.
"""


class NoRatioSigma(BaseModel):
    """The ratio of two areas has no sigma for a reason of its own.

    Attributes:
        kind (Literal['no_ratio_sigma']): What tells it from a `Sigma` and a `NoSigma`.
        reason (RatioReason): The reason.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    kind: Literal["no_ratio_sigma"] = "no_ratio_sigma"
    reason: RatioReason


class AreaRatio(BaseModel):
    """The area of one peak over the area of another, with its error.

    It is worked out when it is asked for and never stored. The error is symmetric, value -+ sigma,
    though the true spread of a ratio is not: the less is known about the second area, the further
    it reaches to one side. In simulated draws of two normal areas, with ratios from 0.1 to 10 and
    correlations of -0.9, 0 and 0.9, the intervals of 68 % and 95 % held the true ratio about as
    often as they say while the error of the second area was at most 20 % of it, and no longer at
    25 %. So a warning is set from 20 % on.
    That holds for a known noise or many spare points. With few degrees of freedom, multiply sigma
    by the quantile of Student's t, and the limit where the interval has no end comes earlier.

    Two more things make the error too small. A numerator that overlaps the other peak skews the
    ratio too, however well the second area is known: with two Gaussians 1.5 sigma apart, one
    twice or four times as high as the other, the 95 % interval held the true ratio in 71 to 95 %
    of the simulated fits that gave an error, at 1 sigma in 21 to 63 %. A warning is set where the
    fit finds a parameter behind an area shifted (`EstimateShiftWarning`). And where ties make the
    ratio pass a largest or smallest value, it hardly changes to first order near it, and the error
    is too small without a warning.

    Attributes:
        numerator (str): Id of the component whose area is divided.
        denominator (str): Id of the component whose area it is divided by.
        value (Finite | None): The ratio, a pure number; None where an area has no value or the
            second one is zero.
        sigma (Sigma | NoSigma | NoRatioSigma): Its standard error, or why there is none: the reason
            an area or a parameter has none, or one of the ratio's own.
        conditional_on (tuple[str, ...]): The parameters on a bound, sorted, that the error holds
            fixed. Only a `Sigma` carries it.
        warnings (tuple[ShownWarning, ...]): ``denominator_badly_known`` where the error of the
            second area is 20 % of it or more, then ``shifted_areas`` where the ratio has a sigma
            and the fit finds a free parameter behind an area shifted. Mostly empty.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    numerator: str = Field(min_length=1)
    denominator: str = Field(min_length=1)
    value: Finite | None
    sigma: Sigma | NoSigma | NoRatioSigma
    conditional_on: tuple[str, ...] = ()
    warnings: tuple[ShownWarning, ...] = ()

    @model_validator(mode="after")
    def _evidence(self) -> Self:
        """Require a value for a sigma, and a sigma for what it is conditional on.

        Returns:
            Self: The unchanged ratio.

        Raises:
            ValueError: If a `Sigma` has no value, or the marks are unsorted, repeat or stand
                without a `Sigma`.
        """
        given = isinstance(self.sigma, Sigma)
        if given and self.value is None:
            message = "a ratio without a value cannot have a sigma"
            raise ValueError(message)
        marks = self.conditional_on
        if (marks and not given) or list(marks) != sorted(set(marks)):
            message = f"conditional on {list(marks)}: only for a sigma, sorted, without repeats"
            raise ValueError(message)
        return self


def _require_t0_of(outcome: EngineOutcome, uncertainty: UncertaintyResult) -> None:
    """Require a T0 result of exactly the outcome's parameters, in the outcome's order.

    The one rule both `OutcomeT0` and `FitResult` check, so the two refusals cannot drift.

    Args:
        outcome (EngineOutcome): The engine's outcome.
        uncertainty (UncertaintyResult): The T0 result of the same fit.

    Raises:
        ValueError: If the uncertainty is of another method or names other parameters.
    """
    if uncertainty.method != "t0_covariance":
        message = f"the uncertainty of a fit result is the T0 covariance, not {uncertainty.method}"
        raise ValueError(message)
    names = tuple(p.name for p in uncertainty.parameters)
    expected = tuple(p.name for p in outcome.parameters)
    if names != expected:
        message = (
            f"the uncertainty must name the parameters of the outcome in its order; "
            f"got {len(names)} names, expected {len(expected)}"
        )
        raise ValueError(message)


class OutcomeT0(BaseModel):
    """An engine outcome and its T0 result, checked to be of the same parameters.

    `spectrafit.fitting.run.fit_spectrum` builds it before the sigma policy is decided: the
    policy assumes the pair is consistent, so an outcome that breaks the T0 contract of
    `FitResult` (a parameter returned twice, say) is refused with that contract's
    `ValidationError`, not with a later symptom in the policy.

    Attributes:
        outcome (EngineOutcome): The engine's outcome.
        uncertainty (UncertaintyResult): The T0 result of the same fit.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    outcome: EngineOutcome
    uncertainty: UncertaintyResult

    @model_validator(mode="after")
    def _check_pair(self) -> Self:
        """Require the T0 result to name the outcome's parameters, in its order.

        `_require_t0_of` raises a ``ValueError`` if the uncertainty is of another method or
        names other parameters.

        Returns:
            Self: The unchanged pair.
        """
        _require_t0_of(self.outcome, self.uncertainty)
        return self


STALE_SIGMA_POLICY: Final = "stale_sigma_policy"
"""The error type of a `FitResult` instance whose stored ``sigmas`` the current policy does not
decide: a copy with another outcome or uncertainty, refused where it is validated."""


SIGMA_POLICY_UNDECIDABLE: Final = "sigma_policy_undecidable"
"""The error type of a `FitResult` read without ``sigmas`` whose outcome or uncertainty does
not validate, so the policy cannot be decided again; the message names which."""


def _read_or_none[M: BaseModel](model: type[M], value: object) -> M | None:
    """Validate a value as a model, or give None where it does not validate.

    Args:
        model (type[M]): The model.
        value (object): The value.

    Returns:
        M | None: The validated model; None on a validation error.
    """
    try:
        return model.model_validate(value)
    except ValidationError:
        return None


def _decided_sigmas(outcome: EngineOutcome, uncertainty: UncertaintyResult) -> ParameterSigmas:
    """Decide the sigma policy of an outcome and its T0 result.

    The policy module imports this one, so it is imported when a result is validated.

    Args:
        outcome (EngineOutcome): The engine's outcome.
        uncertainty (UncertaintyResult): The T0 result of the same fit.

    Returns:
        ParameterSigmas: `spectrafit.fitting.sigma_policy.parameter_sigmas` of the pair.
    """
    from spectrafit.fitting.sigma_policy import parameter_sigmas  # noqa: PLC0415  # imports this module

    return parameter_sigmas(outcome, uncertainty)


type NoStartCheck = Literal["nothing_to_shift", "no_axis_range", "no_chi2"]
"""Why no other start values were tried.

``nothing_to_shift``: no free parameter is a position or a width. ``no_axis_range``: the fitted
points all lie at one place. ``no_chi2``: a fit under the Poisson likelihood has no chi2 to compare.
"""

_NO_START_CHECK: Final[Mapping[NoStartCheck, str]] = MappingProxyType(
    {
        "nothing_to_shift": "the model has no free position and no free width",
        "no_axis_range": "all fitted points lie at one place on the axis",
        "no_chi2": "the fit has no chi2 to compare",
    }
)

BETTER_START_FOUND: Final = "better_start_found"
"""Kind of the warning that another start gives a clearly better fit."""

SEVERAL_POSITIONS: Final = 5
"""From this number of free positions on, eight starts missed about one wrong fit in four."""

MANY_POSITIONS: Final = 10
"""From this number of free positions on, eight starts missed a third of the wrong fits or more."""


class NamedValue(BaseModel):
    """One parameter value by its name.

    Attributes:
        name (str): The qualified parameter name.
        value (float): The value.
        unit (str): Its unit; empty for a number without one.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    name: str
    value: float = Field(allow_inf_nan=False)
    unit: str = ""

    @property
    def text(self) -> str:
        """Write the value for a sentence.

        Returns:
            str: ``<name> = <value> <unit>`` with eight digits.
        """
        return " ".join(f"{self.name} = {self.value:.8g} {self.unit}".split())

    @property
    def exact_text(self) -> str:
        """Write the value for a sentence with every digit it needs.

        A fit can end elsewhere from a start that is rounded, and a rounded one can lie outside
        its bounds.

        Returns:
            str: ``<name> = <value> <unit>`` with the shortest number that reads back the same.
        """
        return " ".join(f"{self.name} = {self.value!r} {self.unit}".split())


class BetterStart(BaseModel):
    """A start from which the same fit ends clearly lower.

    Attributes:
        chi2 (float): The chi2 of the fit that was checked; without errors of the data its residual
            sum of squares.
        better_chi2 (float): The same number of the better fit.
        gain (float): How much lower the better fit ends: the difference of the two, without errors
            of the data divided by the noise variance estimated from the better fit.
        noise_estimated (bool): Whether the noise was estimated, because the data have no errors.
        starts (tuple[NamedValue, ...]): The start value of each shifted parameter; every other
            parameter starts where the user put it.
        positions (tuple[NamedValue, ...]): Where the better fit ends with each shifted position.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    chi2: float = Field(ge=0.0, allow_inf_nan=False)
    better_chi2: float = Field(ge=0.0, allow_inf_nan=False)
    gain: float = Field(gt=0.0, allow_inf_nan=False)
    noise_estimated: bool
    starts: tuple[NamedValue, ...] = Field(min_length=1)
    positions: tuple[NamedValue, ...]

    @property
    def text(self) -> str:
        """Say what was found, how to get there and that the shown fit was kept.

        Returns:
            str: Three or four sentences on one line, the last without a full stop.
        """
        measure = "residual sum of squares" if self.noise_estimated else "chi2"
        told = f", {self.gain:.6g} times the noise variance estimated from it"
        lower = f"{self.chi2 - self.better_chi2:.6g} lower" + (told if self.noise_estimated else "")
        starts = ", ".join(value.exact_text for value in self.starts)
        ends = ", ".join(value.text for value in self.positions)
        where = f"It ends at {ends}. " if ends else ""
        return (
            f"another start gives a clearly better fit: its {measure} is {self.better_chi2:.6g} "
            f"instead of {self.chi2:.6g}, which is {lower}. {where}To get it, fit again from "
            f"{starts}. The result shown here is the one from your start values and was not changed"
        )


class StartCheck(BaseModel):
    """What came of repeating one fit from other start values.

    It is worked out beside a result and never stored with it.

    Attributes:
        tried (int): How many other sets of start values were tried; 0 where no check was made.
        ended (int): How many of them ended as a fit that can be compared: the engine reports
            success, and no line has collapsed or follows a single point.
        free_positions (int): How many free parameters are positions.
        better (BetterStart | None): The lowest repeat, if it is clearly better; else None.
        not_made (NoStartCheck | None): Why no check was made; None for one that was.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    tried: int = Field(ge=0)
    ended: int = Field(ge=0)
    free_positions: int = Field(ge=0)
    better: BetterStart | None = None
    not_made: NoStartCheck | None = None

    @model_validator(mode="after")
    def _counts_agree(self) -> Self:
        """Require counts that fit the outcome.

        Returns:
            Self: The unchanged check.

        Raises:
            ValueError: If more repeats ended than were tried, a better one was found although none
                ended, or a check that was not made has repeats.
        """
        if self.ended > self.tried or (self.better is not None and self.ended == 0):
            message = "a repeat that ended, or was better, must be among those that were tried"
            raise ValueError(message)
        if (self.not_made is not None) != (self.tried == 0):
            message = "a check has other starts, or the reason why there are none"
            raise ValueError(message)
        return self

    @property
    def text(self) -> str:
        """Say in one line how many starts were tried and what came of it.

        Returns:
            str: One line that never says that the fit is the best one.
        """
        if self.not_made is not None:
            return f"no other starts were tried: {_NO_START_CHECK[self.not_made]}"
        if self.better is not None:
            return (
                f"{self.tried} other starts tried, and one gives a clearly better fit; see the "
                f"warning {BETTER_START_FOUND}"
            )
        if self.ended == 0:
            return (
                f"{self.tried} other starts were tried and none of them gave a usable fit, so "
                "this check says nothing"
            )
        if self.ended == self.tried:
            found = f"{self.tried} other starts found nothing clearly better"
        else:
            found = (
                f"{self.tried} other starts found nothing clearly better; "
                f"{self.tried - self.ended} of them gave no usable fit"
            )
        if self.free_positions < MANY_POSITIONS:
            part = "six" if self.free_positions < SEVERAL_POSITIONS else "four"
            return f"{found}. In tests this missed about one wrong fit in {part}"
        return (
            f"{found}. With {self.free_positions} free positions this says little: in tests it "
            "missed a third of the wrong fits or more"
        )


def _shown_warnings(
    warnings: tuple[FitWarning, ...],
    uncertainty: UncertaintyResult,
    *,
    widths: tuple[str, ...],
    vertices: tuple[UndefinedVertex, ...] = (),
    failure: str | None = None,
) -> tuple[ShownWarning, ...]:
    """List what a fit, of one spectrum or of several, tells the user.

    Args:
        warnings (tuple[FitWarning, ...]): The warnings of the result.
        uncertainty (UncertaintyResult): Its T0 result, for the reasons of the verdict.
        widths (tuple[str, ...]): The widths that ended at or below zero.
        vertices (tuple[UndefinedVertex, ...]): The backgrounds without a defined vertex; without
            them the sentence is the general one.
        failure (str | None): Why the fit is no success; None for a success.

    Returns:
        tuple[ShownWarning, ...]: In the order of `FitResult.shown_warnings`.
    """
    shown: list[ShownWarning] = []
    if failure is not None:
        shown.append(ShownWarning(kind="engine_not_converged", message=failure))
    shown += [
        ShownWarning(kind=w.kind, message=w.text if isinstance(w, EngineWarning) else w.message)
        for w in warnings
    ]
    if widths:
        message = (
            f"the fit ended with a width at or below zero ({', '.join(widths)}), which is no "
            "width: the line is a mirror image or has collapsed; give the width a positive min"
        )
        shown.append(ShownWarning(kind="nonpositive_width", message=message))
    named = {w.kind for w in shown}
    diagnostics = uncertainty.diagnostics
    drops = diagnostics.not_required if isinstance(diagnostics, T0Diagnostics) else ()
    shown += [
        ShownWarning(kind=reason, message=reason_message(reason, drops, vertices))
        for reason in uncertainty.verdict.reasons
        if reason not in named
    ]
    return tuple(w.model_copy(update={"message": " ".join(w.message.split())}) for w in shown)


def _require_shift_in_both(
    warnings: tuple[FitWarning, ...], uncertainty: UncertaintyResult
) -> None:
    """Require one warning on shifted estimates exactly where the verdict names the reason.

    Args:
        warnings (tuple[FitWarning, ...]): The warnings of a fit.
        uncertainty (UncertaintyResult): Its T0 result, the part that is stored.

    Raises:
        ValueError: If there is a warning without the reason, the reason without a warning, or
            more than one warning.
    """
    warned = sum(isinstance(w, EstimateShiftWarning) for w in warnings)
    if warned != ("shifted_estimates" in uncertainty.verdict.reasons):
        message = "shifted estimates need exactly one warning and the reason in the verdict"
        raise ValueError(message)


class FitResult(BaseModel):  # noqa: PLW1641  # Pydantic gives a frozen model its hash
    """Result of one fit: the engine's outcome and the SpectraFit 2 check, side by side.

    Attributes:
        request (FitRequest): What was fitted.
        outcome (EngineOutcome): The engine's outcome, unchanged (core's verdict). Its parameters
            and its covariance stand in different orders: read them by name, the error of a
            parameter with ``sigmas.of(name).sigma`` and a covariance with
            ``outcome.covariance.entry(name, other)``.
        stationarity (StationarityCheck): The SpectraFit 2 check.
        warnings (tuple[FitWarning, ...]): The engine's warnings
            (``outcome.warnings``, in order), then one `StationarityWarning` if the check
            failed, then one `PlateauWarning` if the fit stopped where a parameter no longer
            changes the curve, then one `CorrelatedResidualsWarning` if the residuals are
            correlated,
            then one `LowCountsWarning` if raw counts are too low for their
            weighting, then one `EstimateShiftWarning` if the bend of the model shifts an
            estimate, then the findings the identifiability lint made before the fit, its strong
            correlations left out (`spectrafit.fitting.identifiability.lint_model`).
        uncertainty (UncertaintyResult): The T0 covariance of this fit, or the typed reason there
            is none; method ``t0_covariance``, one entry per parameter of the
            outcome, in the outcome's order.
        sigmas (ParameterSigmas): The sigma every door shows for each parameter, or the reason
            it shows none, and what a shown sigma is conditional on
            (`spectrafit.fitting.sigma_policy.parameter_sigmas`); one entry per
            parameter of the outcome, in its order. A result read from a mapping or JSON has it
            decided again from its outcome and T0, whatever was stored (a Slurm shard result of
            an earlier run); an instance whose stored one the current policy does not decide (a
            `model_copy` that changed the outcome) is refused with the error type
            `STALE_SIGMA_POLICY`.
        derived (tuple[DerivedQuantity, ...]): Height, area and FWHM of every peak component the
            engine derives them for, model order, each with `Sigma` or `NoSigma`
            (`spectrafit.fitting.derived_quantities`); empty, and left out of the JSON, for a
            model without such a component.
        residual_correlation (ResidualCorrelation | None): Whether the residuals are correlated
            and the version of the level that decided it; None, and left out of the
            JSON, for a stored result without this field. A result keeps the verdict it was made
            with, also where a later version of the level would judge otherwise.
        result (ModelledResult | None): The storable result of this fit, made only by the fit
            door (`spectrafit.fitting.fit_step.Fit`), whose commit stores it after a
            fresh-process replay; None (left out of the JSON) everywhere else.
        result_id (ContentHash | None): The content id of ``result``, the ``--target`` of
            ``sf report close-report``; given exactly when ``result`` is.
        _start_check (StartCheck | None): What `start_check` gives; in no dump and no digest.
    """

    # Revalidates instances, since a model_copy skips field validation.
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    request: FitRequest
    outcome: EngineOutcome
    stationarity: StationarityCheck
    warnings: tuple[FitWarning, ...] = ()
    uncertainty: UncertaintyResult
    sigmas: ParameterSigmas
    derived: tuple[DerivedQuantity, ...] = Field(default=(), exclude_if=_no_derived)
    residual_correlation: ResidualCorrelation | None = Field(default=None, exclude_if=_absent)
    result: ModelledResult | None = Field(default=None, exclude_if=_absent)
    result_id: ContentHash | None = Field(default=None, exclude_if=_absent)

    _start_check: StartCheck | None = PrivateAttr(default=None)

    @property
    def start_check(self) -> StartCheck | None:
        """What came of repeating the fit from other start values.

        Returns:
            StartCheck | None: The outcome that `with_start_check` set beside this result; None
                where nobody asked for it, and in a result read back from JSON.
        """
        return self._start_check

    def with_start_check(self, check: StartCheck) -> Self:
        """Give this result with the outcome of the check beside it.

        Args:
            check (StartCheck): What came of the repeats.

        Returns:
            Self: A copy with the same fields, and so the same JSON and content id.
        """
        copied = self.model_copy()
        copied._start_check = check  # noqa: SLF001  # a new copy of the same class
        return copied

    def _unchecked(self) -> Self:
        """Give this result without the outcome of the check.

        Returns:
            Self: This result, or a copy where an outcome is beside it.
        """
        if self._start_check is None:
            return self
        copied = self.model_copy()
        copied._start_check = None  # noqa: SLF001  # a new copy of the same class
        return copied

    @override
    def __eq__(self, other: object) -> bool:
        """Compare the fields only: a result read back from its JSON equals the one written.

        Args:
            other (object): What to compare with.

        Returns:
            bool: True for a result with the same fields, whatever `start_check` gives.
        """
        if not isinstance(other, FitResult):
            return NotImplemented
        return BaseModel.__eq__(self._unchecked(), other._unchecked())

    @model_validator(mode="wrap")
    @classmethod
    def _sigmas_decided_again(cls, data: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        """Decide ``sigmas`` again for a result read from a mapping or JSON.

        The policy is a function of the outcome and T0 alone, so a stored ``sigmas`` is never
        trusted where it can be decided again: a stored result without this field or with another
        decision (one that differs, e.g. a Slurm shard result of an earlier run in the same work
        directory) reads with the current rule's decision, and no shard is lost for it. An instance
        is passed through: its stored policy is checked by `_check_policy`, so a `model_copy` that
        changed the outcome is refused. A wrap validator, since only it sees an instance as one
        (Pydantic hands a revalidated instance to a before validator as a mapping of its fields).

        Args:
            data (object): The input: a mapping, or an instance that is passed through.
            handler (ModelWrapValidatorHandler[Self]): The rest of the validation.

        Returns:
            Self: The result validated from the mapping with ``sigmas`` decided from its
                outcome and uncertainty, or from the input unchanged. A mapping whose outcome
                or uncertainty does not validate keeps a stored ``sigmas``, so the field checks
                report it.

        Raises:
            PydanticCustomError: Of type `SIGMA_POLICY_UNDECIDABLE` for a mapping without
                ``sigmas`` whose outcome or uncertainty does not validate; the message names
                which.
        """
        if not isinstance(data, dict):
            return handler(data)
        outcome, uncertainty = (
            _read_or_none(EngineOutcome, data.get("outcome")),
            _read_or_none(UncertaintyResult, data.get("uncertainty")),
        )
        if outcome is not None and uncertainty is not None:
            return handler({**data, "sigmas": _decided_sigmas(outcome, uncertainty)})
        if "sigmas" in data:
            return handler(data)
        broken = " and ".join(
            name
            for name, read in (("outcome", outcome), ("uncertainty", uncertainty))
            if read is None
        )
        detail = f"sigmas are not stored and cannot be decided again: {broken} does not validate"
        raise PydanticCustomError(SIGMA_POLICY_UNDECIDABLE, "{detail}", {"detail": detail})

    @model_validator(mode="after")
    def _check_sigmas(self) -> Self:
        """Require the sigma policy to name the outcome's parameters, in its order.

        Returns:
            Self: The unchanged result.

        Raises:
            ValueError: If the policy names other parameters or another order.
        """
        names = [p.name for p in self.outcome.parameters]
        if [entry.name for entry in self.sigmas.parameters] != names:
            message = "sigmas must name the parameters of the outcome, in its order"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _check_result_id(self) -> Self:
        """Require ``result_id`` exactly with ``result``, and equal to its content id.

        Returns:
            Self: The unchanged result.

        Raises:
            ValueError: If only one is given, or the id is not the result's.
        """
        if self.result is None and self.result_id is None:
            return self
        if self.result is None or self.result_id != content_hash(self.result):
            message = "result_id must be the content id of result, and given exactly with it"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _check_stored_sigmas(self) -> Self:
        """Require a stored result to carry the sigma and the reason the policy shows.

        ``sigmas`` is decided again where a result is read from a mapping; the
        stored `ModelledResult` in ``result`` is not, since it is a stored document with its
        own content id. A file made with another rule would then carry a stored sigma the policy
        does not show, so the two are compared exactly: the stored ``sigma`` with
        `ParameterSigma.shown`, ``sigma_withheld`` with `ParameterSigma.sigma_withheld` (None for a
        fixed parameter), ``conditional_on`` with the policy's mark and ``sigma_method`` with
        `ParameterSigma.method`.

        Returns:
            Self: The unchanged result.

        Raises:
            ValueError: If a stored parameter's sigma, reason, mark or method differs from the
                policy's, or the fit has no parameter of its name, naming the first.
        """
        if self.result is None:
            return self
        decided = {entry.name: entry for entry in self.sigmas.parameters}
        for stored in self.result.parameters:
            entry = decided.get(stored.name)
            if entry is None:
                message = f"the stored result names {stored.name}, which the fit does not have"
                raise ValueError(message)
            reason = None if entry.sigma_withheld == "fixed" else entry.sigma_withheld
            kept = (stored.sigma, stored.sigma_withheld, stored.conditional_on, stored.sigma_method)
            shown = (entry.shown, reason, entry.conditional_on, entry.method)
            if kept != shown:
                message = (
                    f"the stored result shows another sigma at {stored.name}: stored "
                    f"{kept}, policy {shown} (sigma, reason, mark, method); store the fit again"
                )
                raise ValueError(message)
        return self

    @computed_field
    @property
    def parameter_units(self) -> dict[str, str]:
        """Derive the unit of every parameter from the request.

        The units follow from the data's units and the model's dimension declarations. They
        are written to JSON, and checked, never trusted, when read back.

        Returns:
            dict[str, str]: The unit by qualified parameter name, in the model's order.
        """
        data = self.request.data
        return derived_units(
            self.request.model, axis_unit=data.axis_unit, value_unit=data.value_unit
        )

    @computed_field(description=DEPENDENCIES_TEXT, exclude_if=_absent, repr=False)
    @property
    def dependencies(self) -> tuple[ParameterDependency, ...] | None:
        """Say how strongly each parameter depends on the others, for the JSON of a fit step.

        The step gives its fit a ``result``; a fit without one is part of a shard, a batch or a
        digest, whose bytes hold no number that is only shown.

        Returns:
            tuple[ParameterDependency, ...] | None: One per parameter, in the order of the
                outcome; None, and left out of the JSON, without a ``result``.
        """
        if self.result is None:
            return None
        return _shown_dependencies(self)

    def area_ratio(self, numerator: str, denominator: str) -> AreaRatio:
        """Divide the area of one peak by the area of another, with the error of the ratio.

        The error takes into account that the two areas are fitted together, so it is not the one
        that follows from the errors of the two areas alone. It is worked out here and never
        stored (`spectrafit.fitting.area_ratio`).

        Args:
            numerator (str): Id of the peak whose area is divided.
            denominator (str): Id of the peak whose area it is divided by.

        Returns:
            AreaRatio: The ratio with a `Sigma` or the reason there is none, and warnings where
                the second area is known badly or a parameter behind the areas is shifted.

        Raises:
            UnknownComponentError: If the model has no component with an id.
            ComponentKindError: If a component is of a kind without a derived area.
        """  # noqa: DOC502  # raised by area_ratio
        from spectrafit.fitting.area_ratio import area_ratio  # noqa: PLC0415  # imports this module

        return area_ratio(self, numerator, denominator)

    @property
    def shown_warnings(self) -> tuple[ShownWarning, ...]:
        """Return the warnings the user is shown, led by one for an engine that did not succeed.

        The report, its JSON, the CLI's plain text and the coverage gate all read this one
        tuple, so a T0 verdict reason the gate counts is one the user reads. Every
        reason of the T0 verdict that no earlier warning names is added with the plain sentence
        of `reason_message`; ``component_not_required`` states the measured drop-one dchi2 of
        each component the diagnostics list, and ``vertex_undefined`` the curvature
        and standard error of each quadratic background it names.

        Returns:
            tuple[ShownWarning, ...]: ``engine_not_converged`` first when the engine's own
                verdict is a failure, then the result's warnings in order, then
                ``nonpositive_width`` when a width ended at or below zero, then the T0
                verdict reasons not named yet, in the verdict's order, then ``better_start_found``
                where `start_check` holds a clearly better start; every message on one line.
        """
        values = {p.name: p.value for p in self.outcome.parameters}
        shown = _shown_warnings(
            self.warnings,
            self.uncertainty,
            widths=nonpositive_widths(self.request.model, values),
            vertices=undefined_vertices(self.uncertainty, self.request.model),
            failure=_failure(self),
        )
        if self._start_check is None or self._start_check.better is None:
            return shown
        message = self._start_check.better.text
        return (*shown, ShownWarning(kind=BETTER_START_FOUND, message=message))

    @model_validator(mode="before")
    @classmethod
    def _units_read_back(cls, data: object) -> object:
        """Accept ``parameter_units`` in the input only where they equal the derived units.

        The JSON of a result carries the derived units; reading it back drops them after the
        check, so a unit edited in the file is refused instead of silently replaced. The
        ``dependencies`` are dropped too: they are worked out again.

        Args:
            data (object): The input: a mapping, or an instance that is passed through.

        Returns:
            object: The mapping without ``parameter_units`` and ``dependencies``; anything else
                unchanged.

        Raises:
            ValueError: If the given units differ from the units the request derives.
        """
        data = _without_dependencies(data)
        if not isinstance(data, dict) or "parameter_units" not in data:
            return data
        rest = {key: value for key, value in data.items() if key != "parameter_units"}
        request = FitRequest.model_validate(rest.get("request"))
        units = derived_units(
            request.model,
            axis_unit=request.data.axis_unit,
            value_unit=request.data.value_unit,
        )
        if data["parameter_units"] != units:
            message = "parameter_units differ from the units the request's data and model derive"
            raise ValueError(message)
        return rest

    @model_validator(mode="after")
    def _check_warning(self) -> Self:
        """Require exactly one non-stationarity warning when, and only when, the check failed.

        Returns:
            Self: The unchanged result.

        Raises:
            ValueError: If the warnings do not match the check.
        """
        flagged = sum(w.kind == "non_stationary_endpoint" for w in self.warnings)
        if flagged != (0 if self.stationarity.passed else 1):
            message = "a failed stationarity check needs exactly one warning, a passed one none"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _check_residual_correlation(self) -> Self:
        """Require the warning, the verdict and the stored result to say the same.

        Returns:
            Self: The unchanged result.

        Raises:
            ValueError: If there is not exactly one `CorrelatedResidualsWarning` of the verdict's
                level for ``correlated_residuals`` and none otherwise, or if ``result`` stores
                another verdict.
        """
        record = self.residual_correlation
        warned = [
            w.level_version for w in self.warnings if isinstance(w, CorrelatedResidualsWarning)
        ]
        correlated = record is not None and record.verdict == "correlated_residuals"
        if warned != ([record.level_version] if record is not None and correlated else []):
            message = "correlated residuals need exactly one warning of the same level version"
            raise ValueError(message)
        if self.result is not None and self.result.residual_correlation != record:
            message = "the stored result has another verdict on correlated residuals than the fit"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _check_estimate_shift(self) -> Self:
        """Require the warning on shifted estimates and the reason in the verdict together.

        Returns:
            Self: The unchanged result.
        """
        _require_shift_in_both(self.warnings, self.uncertainty)
        return self

    @model_validator(mode="after")
    def _check_engine_warnings(self) -> Self:
        """Require the engine warnings to be the outcome's, in its order.

        Returns:
            Self: The unchanged result.

        Raises:
            ValueError: If the engine warnings differ from ``outcome.warnings``.
        """
        engine = tuple(w for w in self.warnings if isinstance(w, EngineWarning))
        if engine != self.outcome.warnings:
            message = "the engine warnings of a result must be its outcome's, in order"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _check_uncertainty(self) -> Self:
        """Require a T0 result of exactly the outcome's parameters, in the outcome's order.

        `_require_t0_of` raises a ``ValueError`` if the uncertainty is of another method or
        names other parameters.

        Returns:
            Self: The unchanged result.
        """
        _require_t0_of(self.outcome, self.uncertainty)
        return self

    @model_validator(mode="after")
    def _check_derived(self) -> Self:
        """Require each derived quantity once, of a component of the request's model.

        Returns:
            Self: The unchanged result.

        Raises:
            ValueError: If a derived quantity repeats or names a component the model lacks.
        """
        names = [d.name for d in self.derived]
        if len(set(names)) != len(names):
            message = "a derived quantity of a fit result is given more than once"
            raise ValueError(message)
        ids = {component.id for component in self.request.model.components}
        strangers = sorted({d.component for d in self.derived} - ids)
        if strangers:
            message = f"derived quantities name components the model lacks: {strangers}"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _check_policy(self) -> Self:
        """Require the stored sigma policy to be the one the outcome and T0 decide.

        ``sigmas`` is stored once, when the fit runs; a `model_copy` that changes the outcome or
        the uncertainty would otherwise show a stale, confident sigma. A mapping or JSON never
        reaches this check stale (`_sigmas_decided_again` decides its policy again), so it
        guards instances: the policy is decided again here and compared with the stored one.
        `model_copy` itself validates nothing, so a stale copy is refused only where it is
        validated: passed to `model_validate` or put into a validating container (the class
        revalidates instances, so a `BatchRow` or a shard row that takes it refuses it). Defined
        last, so it runs after every other check of the
        class: a result whose sigmas, uncertainty or derived quantities do not match its
        outcome reports that first, and the policy is decided only from a consistent pair.

        Returns:
            Self: The unchanged result.

        Raises:
            PydanticCustomError: Of type `STALE_SIGMA_POLICY` if the stored policy differs from
                the decided one; the message names the first parameter that differs, or the
                factor and held set where every entry agrees, and says to rebuild the copy.
        """
        decided = _decided_sigmas(self.outcome, self.uncertainty)
        if self.sigmas == decided:
            return self
        detail = (
            "sigmas differ from the sigma policy in factor or held: stored "
            f"{self.sigmas.factor}, {list(self.sigmas.held)}; decided {decided.factor}, "
            f"{list(decided.held)}"
        )
        for stored, expected in zip(self.sigmas.parameters, decided.parameters, strict=True):
            if stored != expected:
                detail = (
                    f"sigmas differ from the sigma policy at {stored.name}: stored "
                    f"{stored.model_dump()}, decided {expected.model_dump()}"
                )
                break
        detail += (
            "; the result was copied with another outcome or uncertainty: rebuild it with "
            "the policy decided again, or fit it again"
        )
        raise PydanticCustomError(STALE_SIGMA_POLICY, "{detail}", {"detail": detail})


type JointNoise = Literal["common_scale", "scale_per_spectrum"]
"""How a joint fit of spectra without a sigma estimates the noise: one scale for all of them, or one
for each. With a sigma nothing is estimated and the choice changes nothing."""

JOINT_NOISE_DEFAULT: Final[JointNoise] = "scale_per_spectrum"
"""The noise model of a joint fit that names none, at every door."""


class ConditionTie(BaseModel):
    r"""Tie one parameter of every spectrum to a measurement condition of that spectrum.

    In spectrum :math:`i` with the condition :math:`c_i` the parameter is :math:`p + f c_i`. The
    model's start value and bounds are those of :math:`p`, which the fit varies, one for all
    spectra; with ``vary=False`` they fix it, and with the value 0 the parameter is the condition
    itself. An emission line that follows the incident energy is tied this way, and so is a line
    that moves with a magnetic field. The uncertainty of the condition is not in the error bars
    of the fit; if it is above zero, the fit warns (`ConditionSigmaWarning`).

    Attributes:
        parameter (str): The parameter, ``<component id>.<parameter>`` of the model.
        condition (str): The name of the condition; every spectrum has it.
        factor (float | None): The factor :math:`f`, in the unit of the parameter per unit of the
            condition. None is 1 and requires both to have one unit.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    parameter: str = Field(min_length=1)
    condition: str = Field(min_length=1)
    factor: float | None = Field(default=None, allow_inf_nan=False)


class JointInput(BaseModel):
    """One spectrum of a joint fit.

    Attributes:
        signal (ContentHash): Content id of the stored signal.
        data (FitData): Its points.
        conditions (tuple[Condition, ...]): Its measurement conditions.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    signal: ContentHash
    data: FitData
    conditions: tuple[Condition, ...] = ()


class JointRequest(BaseModel):
    """Everything a joint fit needs.

    The spectra are kept ascending by content id and the names sorted, so the order in which they
    are given changes nothing.

    Attributes:
        spectra (tuple[JointInput, ...]): The spectra, at least one, each signal once.
        model (FitModel): The model of every spectrum, with one set of start values and bounds. A
            varied width without a ``min`` gets the default lower bound of `with_width_floors`
            from the finest axis.
        shared (tuple[str, ...]): The parameters with one value for all spectra; every other one
            belongs to its spectrum alone.
        condition_ties (tuple[ConditionTie, ...]): The parameters that follow a condition.
        noise_model (JointNoise): How the noise of spectra without a sigma is estimated: one scale
            for each (``scale_per_spectrum``), or one for all (``common_scale``). The first gives
            a quiet spectrum more weight than a noisy one, and it refuses a spectrum with fewer than
            two spare points or without any scatter.
        settings (FitSettings): Solver settings.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    spectra: tuple[JointInput, ...] = Field(min_length=1)
    model: FitModel
    shared: tuple[str, ...] = ()
    condition_ties: tuple[ConditionTie, ...] = ()
    noise_model: JointNoise = JOINT_NOISE_DEFAULT
    settings: FitSettings = TrfSettings()

    @model_validator(mode="after")
    def _in_one_order(self) -> Self:
        """Sort the spectra and the names, refuse a repeated one, and bound the widths.

        Returns:
            Self: The request in its one order.

        Raises:
            ValueError: If a signal is given twice, or a parameter is shared or tied twice.
        """
        spectra = tuple(sorted(self.spectra, key=lambda spectrum: spectrum.signal))
        if len({spectrum.signal for spectrum in spectra}) != len(spectra):
            message = "a joint fit takes each signal once"
            raise ValueError(message)
        ties = tuple(sorted(self.condition_ties, key=lambda tie: tie.parameter))
        names = [*self.shared, *(tie.parameter for tie in ties)]
        if len(set(names)) != len(names):
            message = "a parameter is shared once or follows one condition, not both or twice"
            raise ValueError(message)
        object.__setattr__(self, "spectra", spectra)
        object.__setattr__(self, "shared", tuple(sorted(self.shared)))
        object.__setattr__(self, "condition_ties", ties)
        steps = [step for s in spectra if (step := _grid_step(s.data)) is not None]
        if steps:
            object.__setattr__(self, "model", with_width_floors(self.model, min(steps)))
        return self


class JointProblem(BaseModel):
    """A joint fit as an engine takes it: one flat model whose components each see one spectrum.

    Attributes:
        model (FitModel): The components of every spectrum, with the ties that share a parameter.
        places (dict[str, int]): The spectrum of each component, from 0, by component id.
        datasets (tuple[FitData, ...]): The spectra; all have a sigma or none has.
        noise_model (JointNoise): How the noise is estimated without a sigma.
        settings (FitSettings): Solver settings.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    model: FitModel
    places: dict[str, int]
    datasets: tuple[FitData, ...] = Field(min_length=1)
    noise_model: JointNoise = JOINT_NOISE_DEFAULT
    settings: FitSettings = TrfSettings()

    def part(self, place: int) -> FitModel:
        """Return the components of one spectrum, without ties: they are applied to the values.

        Args:
            place (int): The spectrum, from 0.

        Returns:
            FitModel: Its components, in the order of the flat model.
        """
        return FitModel(
            components=tuple(c for c in self.model.components if self.places[c.id] == place)
        )


class JointOutcome(BaseModel):
    """What an engine returned for a joint fit.

    Attributes:
        outcome (EngineOutcome): Its outcome, in the names of the flat model.
        noise_levels (tuple[float | None, ...]): The standard deviation of the noise it estimated
            for each spectrum; None where it estimated none.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    outcome: EngineOutcome
    noise_levels: tuple[float | None, ...]


class JointSpectrumFit(BaseModel):
    """What a joint fit says of one spectrum.

    Attributes:
        signal (ContentHash): Content id of the signal.
        parameters (tuple[str, ...]): The parameters its model reads, in the order of the result.
        n_points (int): The points fitted, masked ones left out.
        rss (NonNegativeFinite): Sum of its squared residuals, not weighted by a sigma.
        noise_level (float | None): The noise estimated for it alone, in the unit of its values;
            None where its sigma is given, one scale holds for all, or none was found.
        spare_points (NonNegativeFinite): Its points less its share of the parameters.
        residual_correlation (ResidualCorrelation): Whether its residuals are correlated.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    signal: ContentHash
    parameters: tuple[str, ...] = Field(min_length=1)
    n_points: int = Field(ge=0)
    rss: NonNegativeFinite
    noise_level: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    spare_points: NonNegativeFinite
    residual_correlation: ResidualCorrelation


class JointFitResult(BaseModel):
    """Result of a joint fit: one fit with one covariance that names every spectrum.

    A shared parameter keeps its name; one of spectrum ``i`` alone, from 0 in the order of
    ``spectra``, is ``<component>_s<i>.<parameter>``. The fit of one spectrum has the plain names,
    and its numbers are those of the single fit.

    Attributes:
        request (JointRequest): What was fitted, the spectra ascending by content id.
        outcome (EngineOutcome): The engine's outcome.
        stationarity (StationarityCheck): The SpectraFit 2 check of the whole fit.
        warnings (tuple[FitWarning, ...]): The engine's, then those of the checks, as in
            `FitResult`; one for each spectrum with correlated residuals. The identifiability
            lint runs for one spectrum only.
        uncertainty (UncertaintyResult): The T0 covariance of the whole fit.
        sigmas (ParameterSigmas): The sigma every door shows.
        derived (tuple[DerivedQuantity, ...]): Height, area and FWHM of the peaks.
        parameter_units (dict[str, str]): The unit of every parameter.
        spectra (tuple[JointSpectrumFit, ...]): One entry per spectrum.
        noise_model (JointNoiseModel | None): Where the size of the noise comes from; None for
            one spectrum.
        residual_correlation (ResidualCorrelation): The verdict over all spectra.
        selection (Selection | None): The filter the spectra were chosen by, with the content ids
            it resolved to; None, and left out of the JSON, for spectra named one by one.
        result (ModelledResult | None): The storable result, made by the step `joint`.
        result_id (ContentHash | None): Its content id, given exactly with ``result``.
    """

    model_config: ClassVar[ConfigDict] = _CHECKED

    request: JointRequest
    outcome: EngineOutcome
    stationarity: StationarityCheck
    warnings: tuple[FitWarning, ...] = ()
    uncertainty: UncertaintyResult
    sigmas: ParameterSigmas
    derived: tuple[DerivedQuantity, ...] = ()
    parameter_units: dict[str, str]
    spectra: tuple[JointSpectrumFit, ...] = Field(min_length=1)
    noise_model: JointNoiseModel | None
    residual_correlation: ResidualCorrelation
    selection: Selection | None = Field(default=None, exclude_if=_absent)
    result: ModelledResult | None = Field(default=None, exclude_if=_absent)
    result_id: ContentHash | None = Field(default=None, exclude_if=_absent)

    @computed_field(description=DEPENDENCIES_TEXT, exclude_if=_absent, repr=False)
    @property
    def dependencies(self) -> tuple[ParameterDependency, ...] | None:
        """Say how strongly each parameter depends on the others, for the JSON of a fit step.

        The step gives its fit a ``result``; a fit without one is part of a shard, a batch or a
        digest, whose bytes hold no number that is only shown.

        Returns:
            tuple[ParameterDependency, ...] | None: One per parameter, in the order of the
                outcome; None, and left out of the JSON, without a ``result``.
        """
        if self.result is None:
            return None
        return _shown_dependencies(self)

    @model_validator(mode="before")
    @classmethod
    def _read_back(cls, data: object) -> object:
        """Read the JSON of a fit, whose dependencies are worked out again.

        Args:
            data (object): The input.

        Returns:
            object: The input without ``dependencies``.
        """
        return _without_dependencies(data)

    @property
    def shown_warnings(self) -> tuple[ShownWarning, ...]:
        """Return the warnings the user is shown, as `FitResult.shown_warnings` does.

        Returns:
            tuple[ShownWarning, ...]: The engine's failure, the warnings of the result, the widths
                at or below zero in any spectrum, and the T0 verdict reasons not named yet.
        """
        values = {p.name: p.value for p in self.outcome.parameters}
        widths: dict[str, None] = {}
        for place, spectrum in enumerate(self.spectra):
            by_model = {name.replace(f"_s{place}.", "."): name for name in spectrum.parameters}
            seen = {plain: values[name] for plain, name in by_model.items()}
            widths |= dict.fromkeys(
                by_model[plain] for plain in nonpositive_widths(self.request.model, seen)
            )
        return _shown_warnings(
            self.warnings, self.uncertainty, widths=tuple(widths), failure=_failure(self)
        )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        """Require the parts to be of the same fit.

        `_require_t0_of` raises a ``ValueError`` for an uncertainty of other parameters, and
        `_require_shift_in_both` where the warning on shifted estimates and the verdict differ.

        Returns:
            Self: The unchanged result.

        Raises:
            ValueError: If the spectra or a selection are not the request's, the sigmas are not
                those of the policy, or ``result_id`` is not the content id of ``result``.
        """
        _require_t0_of(self.outcome, self.uncertainty)
        _require_shift_in_both(self.warnings, self.uncertainty)
        signals = tuple(spectrum.signal for spectrum in self.request.spectra)
        if tuple(spectrum.signal for spectrum in self.spectra) != signals:
            message = "the spectra of a joint fit are those of its request, in its order"
            raise ValueError(message)
        if self.selection is not None and self.selection.content_ids != signals:
            message = "the selection resolved to other spectra than the fit has"
            raise ValueError(message)
        if self.sigmas != _decided_sigmas(self.outcome, self.uncertainty):
            message = "sigmas differ from the sigma policy of the outcome; fit the spectra again"
            raise ValueError(message)
        stored = None if self.result is None else content_hash(self.result)
        if self.result_id != stored:
            message = "result_id must be the content id of result, and given exactly with it"
            raise ValueError(message)
        return self


def _failure(fit: FitResult | JointFitResult) -> str | None:
    """Say why a fit is no success.

    The module that words it imports this one, so it is imported when a fit failed.

    Args:
        fit (FitResult | JointFitResult): The fit.

    Returns:
        str | None: `spectrafit.fitting.engine_words.failure_text`; None for a success.
    """
    if fit.outcome.success:
        return None
    from spectrafit.fitting.engine_words import failure_text  # noqa: PLC0415  # imports this module

    return failure_text(fit)


def _shown_dependencies(fit: FitResult | JointFitResult) -> tuple[ParameterDependency, ...]:
    """Work out the dependencies of a fit.

    The module that does it imports this one, so it is imported when they are asked for.

    Args:
        fit (FitResult | JointFitResult): The fit.

    Returns:
        tuple[ParameterDependency, ...]: `spectrafit.fitting.dependency.parameter_dependencies`.
    """
    from spectrafit.fitting.dependency import parameter_dependencies  # noqa: PLC0415  # imports this module

    return parameter_dependencies(fit)
