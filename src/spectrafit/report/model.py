"""The report model: one frozen description of a fit that every renderer reads.

`build_report` fills it from a `FitResult`; the renderers in `spectrafit.report.renderers` and
the tables in `spectrafit.report.tables` only read it. The model holds numbers at full
precision plus the human text of each fitted value, so a renderer never formats a fitted
float itself.

``Report.figures`` holds resolved `FigureSpec`s, which the renderers draw as pictures. The residual
diagnostics carry their normal Q-Q plot as numbers (quantile pairs and the largest deviation);
`spectrafit.show.builders.qq_figure` draws it beside the report.
"""

import unicodedata
from typing import Annotated, Final, Literal, Self, override

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from spectrafit.assess.audit import ConsistencyAudit
from spectrafit.assess.lenses.filter_response import FilterResponse
from spectrafit.assess.lenses.residuals import ResidualDiagnostics
from spectrafit.assess.series.quantification import LimitConstants
from spectrafit.errors import SpectraFitError
from spectrafit.fitting.dependency import dependency_text as written_dependency
from spectrafit.fitting.dependency import with_dependency
from spectrafit.fitting.sigma_policy import with_robust
from spectrafit.fitting.stationarity_text import at_rest_text
from spectrafit.fitting.types import (
    BoundSide,
    ConfirmingSolve,
    DependencyReason,
    DerivedKind,
    ParameterDependency,
    RobustError,
    UnseenShape,
)
from spectrafit.project.metadata import Note
from spectrafit.project.numbers import StatedSigma
from spectrafit.project.uncertainty import (
    Finite,
    NoSigma,
    NoSigmaReason,
    Sigma,
    SigmaMethod,
    Uncertainty,
)
from spectrafit.show.spec import FigureSpec
from spectrafit.steps import Door

_FORBIDDEN_CATEGORIES: Final = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})
"""Unicode categories a report text may not hold: the set of `project.tiers`."""


def condition_identity(name: str) -> str:
    """Fold a condition name to its identity: NFKC, then case folding.

    Args:
        name (str): The name.

    Returns:
        str: Equal for names that are one name.
    """
    return unicodedata.normalize("NFKC", name).casefold()


class ReportError(SpectraFitError, ValueError):
    """A report cannot be built, read back or written.

    Raised for a result whose text cannot be shown on one line, a unit given for a parameter
    that does not exist and a damaged checksum file: the build, read and content side (exit 65).
    `ReportWriteError` is the write side.
    """


class ReportWriteError(SpectraFitError, RuntimeError):
    """A report cannot be written because its output place is refused.

    Raised for a bundle directory that is not empty or is not a directory, before any file is
    written. It sits beside `ReportError`, not below it (a class is at most one level below its
    root); the command line exits with the I/O error code for it.
    """


def _one_line(text: str) -> str:
    """Require text that fits on one line of every rendering.

    Args:
        text (str): The text.

    Returns:
        str: The unchanged text.

    Raises:
        ValueError: If it has a control, format, private-use or unassigned character, a line or
            paragraph separator, a lone surrogate, or white space at either end.
    """
    if text != text.strip() or any(unicodedata.category(c) in _FORBIDDEN_CATEGORIES for c in text):
        message = "text must be one line, without control or format characters or outer white space"
        raise ValueError(message)
    return text


type Line = Annotated[str, AfterValidator(_one_line)]
"""Text of one line: no character of `_FORBIDDEN_CATEGORIES`, no outer white space."""

type ContentHash = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
"""A stored document's content hash: ``sha256:`` and 64 lower-case hex characters."""

type Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
"""A sha256 digest as 64 lower-case hex characters."""


class DoorMetadata(BaseModel):
    """Which door started the analysis.

    Attributes:
        door (Door): ``library``, ``cli``, ``notebook`` or ``mcp``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    door: Door


def _unmarked(marks: tuple[str, ...]) -> bool:
    """Tell whether a parameter row's sigma is conditional on nothing.

    Args:
        marks (tuple[str, ...]): The row's conditional mark.

    Returns:
        bool: True for ``()``, so the JSON of an unmarked row keeps the bytes it had.
    """
    return not marks


def _not_withheld(reason: NoSigmaReason | None) -> bool:
    """Tell whether a parameter row withholds no sigma for a reason it states.

    Args:
        reason (NoSigmaReason | None): The row's withheld reason.

    Returns:
        bool: True for None, so the JSON of a row with a sigma (or a fixed one) keeps the
            bytes it had.
    """
    return reason is None


def _not_robust(value: RobustError | str | None) -> bool:
    """Tell whether a parameter row carries no robust error, so the JSON leaves the key out.

    Args:
        value (RobustError | str | None): The row's robust error or its text.

    Returns:
        bool: True for None, so the JSON of a fit of data with a sigma keeps the bytes it had.
    """
    return value is None


def _no_dependency(value: float | str | None) -> bool:
    """Tell whether a parameter row lacks a part of its dependency, so the JSON leaves the key out.

    Args:
        value (float | str | None): The number, the reason there is none, or the text.

    Returns:
        bool: True for None, so a row without one leaves the key out.
    """
    return value is None


REDUCED_CHI2_UNAVAILABLE: Final = "reduced_chi2_unavailable"
"""Kind of the warning beside a ``null`` ``reduced_chi2``."""


class ParameterRow(BaseModel):
    """One fitted parameter as the report shows it.

    Attributes:
        name (Line): Qualified parameter name.
        value (float): Fitted value, finite, copied unchanged from the engine outcome.
        sigma (float | None): The sigma the fit's sigma policy shows, not negative;
            None where it shows none.
        sigma_method (SigmaMethod | None): How sigma was obtained; set only with a sigma.
        sigma_withheld (NoSigmaReason | None): Why a varied or tied parameter shows no sigma, as
            the policy states it (the same reason its text names); None with a sigma and for a
            fixed parameter, and left out of the JSON then.
        vary (bool): Whether the fit varied the parameter.
        unit (Line): Unit of value and sigma; empty for none.
        at_bound (BoundSide | None): The bound the parameter sits at, from the stationarity
            check; None if it is not at one.
        conditional_on (tuple[str, ...]): The parameters held at a bound that the sigma is
            conditional on, sorted (the fit's sigma policy); only a row with a sigma
            carries it, and the JSON leaves it out when empty.
        text (Line): The human text of value and sigma, the only form a renderer shows.
        robust (RobustError | None): The robust (HC0) standard error beside the sigma, or why
            there is none; None, and left out of the JSON, for data with a sigma.
        robust_text (Line | None): The human text of ``robust``; given exactly with it.
        dependency (float | None): How strongly the parameter depends on the others that show an
            error, as `ParameterDependency` has it; only a row with a sigma has one.
        dependency_withheld (DependencyReason | None): Why there is no dependency.
        dependency_text (Line | None): The human text of the dependency or of its reason. All
            three are None, and left out of the JSON, only in a report without this field.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Line = Field(min_length=1)
    value: float = Field(allow_inf_nan=False)
    sigma: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    sigma_method: SigmaMethod | None = None
    sigma_withheld: NoSigmaReason | None = Field(default=None, exclude_if=_not_withheld)
    vary: bool
    unit: Line
    at_bound: BoundSide | None = None
    conditional_on: tuple[str, ...] = Field(default=(), exclude_if=_unmarked)
    text: Line = Field(min_length=1)
    robust: RobustError | None = Field(default=None, exclude_if=_not_robust)
    robust_text: Line | None = Field(default=None, min_length=1, exclude_if=_not_robust)
    dependency: float | None = Field(
        default=None, ge=0.0, lt=1.0, allow_inf_nan=False, exclude_if=_no_dependency
    )
    dependency_withheld: DependencyReason | None = Field(default=None, exclude_if=_no_dependency)
    dependency_text: Line | None = Field(default=None, min_length=1, exclude_if=_no_dependency)

    @model_validator(mode="after")
    def _robust_with_its_text(self) -> Self:
        """Require the robust error with its text, and no robust number without a sigma.

        Returns:
            Self: The unchanged row.

        Raises:
            ValueError: If only one of ``robust`` and ``robust_text`` is given, or a robust
                number stands beside a withheld sigma.
        """
        if (self.robust is None) != (self.robust_text is None):
            message = f"{self.name} needs its robust error and its text together"
            raise ValueError(message)
        if self.sigma is None and self.robust is not None and self.robust.value is not None:
            message = f"{self.name} has no sigma, so it shows no robust one"
            raise ValueError(message)
        return self

    @property
    def line(self) -> str:
        """The row on one line, for a door without a table.

        Returns:
            str: The text of value and sigma, then the robust error and the dependency where the
                row has them.
        """
        text = with_robust(self.text, self.robust_text)
        return text if self.dependency_text is None else with_dependency(text, self.dependency_text)

    @model_validator(mode="after")
    def _method_needs_sigma(self) -> Self:
        """Require a sigma where a sigma method or a conditional mark is given.

        Returns:
            Self: The unchanged row.

        Raises:
            ValueError: If there is a method or a mark but no sigma, a withheld reason beside a
                sigma, or the mark is unsorted or repeats.
        """
        if self.sigma_method is not None and self.sigma is None:
            message = "a sigma method needs a sigma"
            raise ValueError(message)
        if self.sigma_withheld is not None and self.sigma is not None:
            message = f"{self.name} has a sigma and a reason it has none"
            raise ValueError(message)
        marks = self.conditional_on
        if marks and self.sigma is None:
            message = f"{self.name} has no sigma, so it is conditional on nothing"
            raise ValueError(message)
        if list(marks) != sorted(set(marks)):
            message = f"{self.name} is conditional on {list(marks)}: sort them, without repeats"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _dependency_with_its_text(self) -> Self:
        """Require the dependency or its reason with its text, or none of the three.

        Returns:
            Self: The unchanged row.

        Raises:
            ValueError: If there is not exactly one of number and reason beside a text, there is
                one without a text, a number stands beside a withheld sigma, or the text shows
                another number, or a number in place of a reason.
        """
        given = (self.dependency is not None) + (self.dependency_withheld is not None)
        if given != (self.dependency_text is not None):
            message = f"{self.name} needs its dependency as a number or a reason, with its text"
            raise ValueError(message)
        if self.dependency is None:
            if self.dependency_text is not None and not self.dependency_text.startswith(
                "not available ("
            ):
                message = f"the text of {self.name} does not show its dependency"
                raise ValueError(message)
            return self
        if self.sigma is None:
            message = f"{self.name} shows no error, so it has no dependency"
            raise ValueError(message)
        entry = ParameterDependency(name=self.name, dependency=self.dependency)
        if self.dependency_text != written_dependency(entry):
            message = f"the text of {self.name} does not show its dependency"
            raise ValueError(message)
        return self


def _unconfirmed(confirmation: ConfirmingSolve | None) -> bool:
    """Tell whether a derived row's sigma came from the fit's own solve.

    Args:
        confirmation (ConfirmingSolve | None): The marker.

    Returns:
        bool: True for None, so the JSON leaves the key out.
    """
    return confirmation is None


class DerivedRow(BaseModel):
    """One derived quantity of a peak as the report shows it.

    Attributes:
        name (Line): ``<component id>.<quantity>``.
        quantity (DerivedKind): ``height``, ``area`` or ``fwhm``.
        value (Finite | None): The value at full precision; None where none was derived.
        sigma (Uncertainty): `Sigma`, or `NoSigma` with the reason there is none.
        unit (Line): Unit of value and sigma; empty for none.
        conditional_on (tuple[str, ...]): Parameters held at a bound that the sigma is
            conditional on, sorted.
        confirmed_by (ConfirmingSolve | None): Set when the sigma came from a confirming solve,
            with its largest parameter shift and sigma deviation; left out of the JSON otherwise.
        text (Line): The human text of value and sigma, the reason of a `NoSigma` included; the
            only form a renderer shows.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Line = Field(min_length=1)
    quantity: DerivedKind
    value: Finite | None
    sigma: Uncertainty
    unit: Line
    conditional_on: tuple[str, ...] = ()
    confirmed_by: ConfirmingSolve | None = Field(default=None, exclude_if=_unconfirmed)
    text: Line = Field(min_length=1)

    @model_validator(mode="after")
    def _evidence(self) -> Self:
        """Re-check on load what `DerivedQuantity` requires: no value means no `Sigma`.

        Returns:
            Self: The unchanged row.

        Raises:
            ValueError: If a row without a value has a `Sigma`, or the conditional mark is
                unsorted, repeats or sits on a `NoSigma`.
        """
        sigma_given = isinstance(self.sigma, Sigma)
        if self.value is None and sigma_given:
            message = f"{self.name} has no value, so it cannot have a sigma"
            raise ValueError(message)
        marks = self.conditional_on
        if (marks or self.confirmed_by is not None) and not sigma_given:
            message = f"{self.name} has no Sigma, so it is conditional on nothing"
            raise ValueError(message)
        if list(marks) != sorted(set(marks)):
            message = f"{self.name} is conditional on {list(marks)}: sort them, without repeats"
            raise ValueError(message)
        return self


def _no_derived(rows: tuple[DerivedRow, ...]) -> bool:
    """Tell whether a report has no derived quantities, so its serialized form leaves them out.

    Args:
        rows (tuple[DerivedRow, ...]): The derived rows of a report.

    Returns:
        bool: True for none.
    """
    return not rows


class ConditionRow(BaseModel):
    """One measurement condition as the report shows it.

    A condition has no sigma method: none is recorded for it.

    Attributes:
        name (Line): What was set or measured, such as ``temperature``.
        value (float): The value, finite, copied unchanged from the condition.
        sigma (float | None): Standard uncertainty, not negative; None where none is known.
        unit (Line): Unit of value and sigma; empty for none.
        text (Line): The human text of value and sigma, the only form a renderer shows.
        provenance (ContentHash): Content hash of the stored result the condition comes from;
            never the request digest.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Line = Field(min_length=1)
    value: float = Field(allow_inf_nan=False)
    sigma: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    unit: Line
    text: Line = Field(min_length=1)
    provenance: ContentHash


def _no_deviance(value: float | None) -> bool:
    """Tell whether a fit has no deviance, so its report keeps the fields it had.

    Args:
        value (float | None): The deviance.

    Returns:
        bool: True for None.
    """
    return value is None


def _all_seen(unseen: tuple[UnseenShape, ...]) -> bool:
    """Tell whether a fit names no unseen shape, so its report keeps the fields it had.

    Args:
        unseen (tuple[UnseenShape, ...]): The unseen shapes.

    Returns:
        bool: True for none.
    """
    return not unseen


class FitStatistics(BaseModel):
    """The numbers that describe the fit as a whole.

    Attributes:
        n_points (int): Points the fit used; masked points are not counted.
        n_varied (int): Parameters the fit varied.
        dof (int): Degrees of freedom, as the engine reports them.
        rss (float): Residual sum of squares at the endpoint.
        chi2 (float | None): χ² (sigma-weighted) or RSS at the endpoint, from the stationarity
            check; None for a fit under the Poisson likelihood.
        reduced_chi2 (float | None): ``chi2 / dof``; None when ``dof`` is not positive, there is
            no ``chi2`` or the data came without errors.
        deviance (float | None): The goodness of a Poisson fit; None, and left out of the JSON,
            for every other fit.
        success (bool): The engine's own verdict.
        message (Line): The engine's own termination message, white space collapsed.
        n_iterations (int): Iterations the engine reports.
        n_evaluations (int | None): Model evaluations, if the engine reports them.
        engine_name (Line): Engine name.
        engine_version (Line): Engine version.
        stationarity_passed (bool): Whether the stationarity check passed.
        predicted_decrease (float): Decrease the Gauss-Newton step predicts.
        tau (float): The tolerance the check used.
        unseen (tuple[UnseenShape, ...]): The shape parameters the check could not see;
            left out of the JSON when there are none. The tables show them in the
            words of `Report.at_rest`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_points: int = Field(ge=0)
    n_varied: int = Field(ge=0)
    dof: int
    rss: float = Field(ge=0.0, allow_inf_nan=False)
    chi2: float | None = Field(ge=0.0, allow_inf_nan=False)
    reduced_chi2: float | None = Field(default=None, allow_inf_nan=False)
    deviance: float | None = Field(
        default=None, ge=0.0, allow_inf_nan=False, exclude_if=_no_deviance
    )
    success: bool
    message: Line
    n_iterations: int = Field(ge=0)
    n_evaluations: int | None = Field(default=None, ge=0)
    engine_name: Line
    engine_version: Line
    stationarity_passed: bool
    predicted_decrease: float = Field(ge=0.0, allow_inf_nan=False)
    tau: float = Field(gt=0.0, allow_inf_nan=False)
    unseen: tuple[UnseenShape, ...] = Field(default=(), exclude_if=_all_seen)

    @model_validator(mode="after")
    def _check_verdict(self) -> Self:
        """Require the verdict the check's numbers give and one goodness.

        Returns:
            Self: The unchanged statistics.

        Raises:
            ValueError: If ``stationarity_passed`` is not ``predicted_decrease <= tau``, the fit
                has both or neither of a chi2 and a deviance, or a reduced chi2 without a chi2.
        """
        if (self.chi2 is None) != (self.deviance is not None):
            message = "a fit has a chi2, or a deviance under the Poisson likelihood, not both"
            raise ValueError(message)
        if self.chi2 is None and self.reduced_chi2 is not None:
            message = "reduced_chi2 needs a chi2"
            raise ValueError(message)
        if self.stationarity_passed != (self.predicted_decrease <= self.tau):
            message = (
                f"stationarity_passed={self.stationarity_passed} contradicts predicted decrease "
                f"{self.predicted_decrease!r} against tau {self.tau!r}"
            )
            raise ValueError(message)
        return self

    def without_errors(self) -> bool:
        """Tell whether the data came without errors, so ``chi2`` is only the ``rss`` again.

        Returns:
            bool: True for a chi2 whose reduced one is missing although ``dof`` is positive.
        """
        return self.chi2 is not None and self.reduced_chi2 is None and self.dof > 0

    def unset(self) -> frozenset[str]:
        """Name the fields a table leaves out.

        Returns:
            frozenset[str]: ``unseen``; ``deviance`` unless this is a Poisson fit; ``chi2`` of data
                without errors, which repeats ``rss``.
        """
        left_out = {"unseen"}
        if self.deviance is None:
            left_out.add("deviance")
        if self.without_errors():
            left_out.add("chi2")
        return frozenset(left_out)


class ReportWarning(BaseModel):
    """A warning the report carries next to the numbers it concerns.

    Attributes:
        kind (Line): Stable kind of the warning, such as ``non_stationary_endpoint``.
        message (Line): One sentence for the reader.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Line = Field(min_length=1)
    message: Line = Field(min_length=1)


class Provenance(BaseModel):
    """What the numbers came from.

    Attributes:
        request_digest (Digest): sha256 of the canonical JSON of the fit request.
        engine_name (Line): Engine name.
        engine_version (Line): Engine version.
        spectrafit_version (Line): Installed SpectraFit version.
        epoch (int): `NUMERICS_EPOCH` of the SpectraFit that built the report.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_digest: Digest
    engine_name: Line
    engine_version: Line
    spectrafit_version: Line
    epoch: int = Field(ge=0)


def _no_notes(notes: tuple[Note, ...]) -> bool:
    """Tell whether a report has no notes, so that its serialized form leaves the field out.

    Args:
        notes (tuple[Note, ...]): The notes of a report.

    Returns:
        bool: True for no notes.
    """
    return not notes


def _no_filters(filters: tuple[FilterResponse, ...]) -> bool:
    """Tell whether a report has no filter responses, so its serialized form leaves the field out.

    Args:
        filters (tuple[FilterResponse, ...]): The filter responses of a report.

    Returns:
        bool: True for none.
    """
    return not filters


def _no_figures(figures: tuple[FigureSpec, ...]) -> bool:
    """Tell whether a report has no figures, so its serialized form leaves the field out.

    Args:
        figures (tuple[FigureSpec, ...]): The figures of a report.

    Returns:
        bool: True for none.
    """
    return not figures


LIMIT_SIGMA_OUTSIDE_BAND: Final = "limit_sigma_outside_band"
"""Kind of the warning beside a LOD and LOQ whose sigma is outside its validated range."""

LIMIT_SIGMA_MIN_DOF: Final = 16
"""Fewest degrees of freedom of the calibration line at which the delta-method sigma of a LOD or
LOQ meets the coverage bands 0.64 to 0.73 and 0.93 to 0.97, so 18 calibration points."""

LIMIT_SIGMA_MAX_SLOPE_RSD: Final = 0.05
"""Largest sigma(S) / S at which the delta-method sigma of a LOD or LOQ meets those bands."""

MIN_RECOVERY_LEVELS: Final = 3
"""Fewest known concentrations of a recovery study."""

MIN_REPLICATES: Final = 2
"""Fewest replicates per recovery level: a standard deviation needs two."""


class RecoveryLevel(BaseModel):
    """Replicate measurements of one sample of known concentration.

    Attributes:
        concentration (Finite): The known concentration, positive.
        responses (tuple[Finite, ...]): The measured response of each replicate, at least
            `MIN_REPLICATES`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    concentration: Finite = Field(gt=0.0)
    responses: tuple[Finite, ...] = Field(min_length=MIN_REPLICATES)


class ValidationStudy(BaseModel):
    """The measurements of a method validation: calibration standards and recovery samples.

    Attributes:
        concentrations (tuple[Finite, ...]): The known concentration of each calibration point.
        responses (tuple[Finite, ...]): The measured response of each calibration point.
        recovery (tuple[RecoveryLevel, ...]): The recovery samples, at least
            `MIN_RECOVERY_LEVELS` different concentrations inside the calibrated range.
        concentration_unit (Line): Unit of every concentration; ``1`` for a pure number.
        response_unit (Line): Unit of every response; ``1`` for a pure number.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    concentrations: tuple[Finite, ...] = Field(min_length=3)
    responses: tuple[Finite, ...] = Field(min_length=3)
    recovery: tuple[RecoveryLevel, ...] = Field(min_length=MIN_RECOVERY_LEVELS)
    concentration_unit: Line = Field(min_length=1)
    response_unit: Line = Field(min_length=1)

    @model_validator(mode="after")
    def _levels_in_range(self) -> Self:
        """Require paired calibration points and distinct recovery levels inside their range.

        Returns:
            Self: The unchanged study.

        Raises:
            ValueError: If the calibration points are not pairs, a recovery concentration
                repeats, or one lies outside the calibrated range, where the line is not tested.
        """
        if len(self.concentrations) != len(self.responses):
            message = "give one response per calibration concentration"
            raise ValueError(message)
        levels = [level.concentration for level in self.recovery]
        if len(set(levels)) != len(levels):
            message = "give each recovery concentration once, with all its replicates"
            raise ValueError(message)
        low, high = min(self.concentrations), max(self.concentrations)
        if min(levels) < low or max(levels) > high:
            message = f"a recovery concentration is outside the calibrated {low!r} to {high!r}"
            raise ValueError(message)
        return self


type ValidationQuantity = Literal[
    "slope",
    "intercept",
    "residual_sd",
    "range_low",
    "range_high",
    "recovery",
    "repeatability",
    "lod",
    "loq",
]
"""A characteristic of a method validation."""

type ValidationSigmaMethod = Literal[
    "calibration_covariance", "replicate_standard_error", "delta_method"
]
"""How the sigma of a characteristic was obtained.

``calibration_covariance``: the covariance of the least-squares calibration line.
``replicate_standard_error``: the standard error of the replicates' mean, at the fitted line; the
line's own uncertainty, common to every replicate, is not in it. ``delta_method``: first-order
propagation of the residual SD and the slope into a limit.
"""


class ValidationRow(BaseModel):
    """One characteristic of a method validation as the report shows it.

    Attributes:
        name (Line): The characteristic, with the known concentration for a recovery level.
        quantity (ValidationQuantity): Which characteristic it is.
        value (Finite): The value at full precision.
        sigma (StatedSigma | NoSigma): The standard uncertainty, or the reason there is none.
        sigma_method (ValidationSigmaMethod | None): How sigma was obtained; None without one.
        unit (Line): Unit of value and sigma.
        text (Line): The human text of value and sigma, the only form a renderer shows.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Line = Field(min_length=1)
    quantity: ValidationQuantity
    value: Finite
    sigma: StatedSigma | NoSigma
    sigma_method: ValidationSigmaMethod | None = None
    unit: Line = Field(min_length=1)
    text: Line = Field(min_length=1)

    @model_validator(mode="after")
    def _method_with_sigma(self) -> Self:
        """Require a sigma method exactly when there is a sigma.

        Returns:
            Self: The unchanged row.

        Raises:
            ValueError: If one is given without the other.
        """
        if isinstance(self.sigma, StatedSigma) != (self.sigma_method is not None):
            message = f"{self.name} needs a sigma method exactly when it has a sigma"
            raise ValueError(message)
        return self


class MethodValidation(BaseModel):
    """The method validation section of a report.

    Attributes:
        guideline (Literal['ICH Q2(R2)']): The guideline the characteristics follow.
        limits (LimitConstants): The definition and constants of LOD and LOQ.
        dof (int): Degrees of freedom of the calibration line, ``n - 2``.
        slope_rsd (float): ``sigma(S) / S`` of the calibration slope.
        rows (tuple[ValidationRow, ...]): Slope, intercept, residual SD, the two ends of the
            range, per recovery level its recovery and its repeatability, LOD and LOQ.
        study (ValidationStudy): The measurements every number comes from.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    guideline: Literal["ICH Q2(R2)"] = "ICH Q2(R2)"
    limits: LimitConstants
    dof: int = Field(ge=1)
    slope_rsd: float = Field(gt=0.0, allow_inf_nan=False)
    rows: tuple[ValidationRow, ...] = Field(min_length=1)
    study: ValidationStudy

    @property
    def limit_sigma_in_band(self) -> bool:
        """Whether the sigma of LOD and LOQ is inside the range its coverage was tested for.

        Returns:
            bool: True from `LIMIT_SIGMA_MIN_DOF` degrees of freedom and up to
                `LIMIT_SIGMA_MAX_SLOPE_RSD`, both included.
        """
        return self.dof >= LIMIT_SIGMA_MIN_DOF and self.slope_rsd <= LIMIT_SIGMA_MAX_SLOPE_RSD


class FittedLine(BaseModel):
    """One component of the fitted model.

    Attributes:
        id (Line): Its id, the part of a parameter name before the dot.
        kind (Line): Its line shape, such as ``gaussian``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: Line
    kind: Line


class FittedWith(BaseModel):
    """Which data a report is about, and with which line shapes they were fitted.

    Attributes:
        files (tuple[Line, ...]): The data files, as paths in the project; several for scans that
            were merged before the fit.
        components (tuple[FittedLine, ...]): The components of the model, in its order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    files: tuple[Line, ...] = Field(min_length=1)
    components: tuple[FittedLine, ...] = Field(min_length=1)


def _not_told(fitted: FittedWith | None) -> bool:
    """Tell whether a report does not say what was fitted, so its serialized form leaves it out.

    Args:
        fitted (FittedWith | None): The section.

    Returns:
        bool: True for None.
    """
    return fitted is None


def _no_validation(validation: MethodValidation | None) -> bool:
    """Tell whether a report has no method validation, so its serialized form leaves it out.

    Args:
        validation (MethodValidation | None): The section.

    Returns:
        bool: True for None.
    """
    return validation is None


class Report(BaseModel):  # noqa: PLW1641  # Pydantic gives a frozen model its hash
    """One report of one fit; the single model all four renderings read.

    Attributes:
        format_version (Literal[7]): Version of this model's layout.
        title (Line): Title of the report.
        parameters (tuple[ParameterRow, ...]): One row per parameter, model order, names unique.
        derived (tuple[DerivedRow, ...]): Height, area and FWHM of each peak the engine derives
            them for, with sigma or the reason there is none (`FitResult.derived`). Left out of
            the serialized form when there are none.
        conditions (tuple[ConditionRow, ...]): The measurement conditions of the fitted signal in
            the order given, names unique, possibly none.
        notes (tuple[Note, ...]): The free-text notes attached to the signal at read time, as
            read and in the order written; the text is byte-identical to the stored note.
            Left out of the serialized form when there are none, so a report
            without notes keeps its bytes and its content digest.
        statistics (FitStatistics): The fit as a whole.
        warnings (tuple[ReportWarning, ...]): Warnings, possibly none.
        residual_diagnostics (ResidualDiagnostics): The residual section of every report,
            converged fit or not: Q-Q pairs, normality, autocorrelation, the flags
            and the threshold version they were judged at; ``not_available`` with a reason when
            the residuals cannot be tested. Recomputed from the fit at every build, never stored
            with the run.
        filter_responses (tuple[FilterResponse, ...]): The |H(f)| of every linear filtering
            step of the fit's recipe, in step order. Left out of the serialized form
            when there are none, so a report of a recipe without a filter has no such section.
        validation (MethodValidation | None): The method validation of the analysis.
            Left out of the serialized form when there is none.
        fitted (FittedWith | None): The data files and the line shapes, for a fit of a stored
            signal. Left out of the serialized form when there is none, as in a report of a request.
        audit (ConsistencyAudit): The method-break audit the build runs: of the given runs of the
            bound project, or the empty ``single_request`` audit without one. Required, so no report
            exists without it; it holds content ids and digests only, never a project path.
        figures (tuple[FigureSpec, ...]): Resolved figures of the report, in the order given;
            filled by the figure unit, none by default. Left out of the serialized form when
            there are none, so a report without figures keeps its bytes and content digest.
        provenance (Provenance): What the numbers came from.
        door (DoorMetadata): The door that started the analysis; not part of the content digest.
        _other_starts (str | None): What `other_starts` gives; in no dump and no digest.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[7] = 7
    title: Line = Field(min_length=1)
    parameters: tuple[ParameterRow, ...] = Field(min_length=1)
    derived: tuple[DerivedRow, ...] = Field(default=(), exclude_if=_no_derived)
    conditions: tuple[ConditionRow, ...] = ()
    notes: tuple[Note, ...] = Field(default=(), exclude_if=_no_notes)
    statistics: FitStatistics
    warnings: tuple[ReportWarning, ...] = ()
    residual_diagnostics: ResidualDiagnostics
    filter_responses: tuple[FilterResponse, ...] = Field(default=(), exclude_if=_no_filters)
    validation: MethodValidation | None = Field(default=None, exclude_if=_no_validation)
    fitted: FittedWith | None = Field(default=None, exclude_if=_not_told)
    audit: ConsistencyAudit
    figures: tuple[FigureSpec, ...] = Field(default=(), exclude_if=_no_figures)
    provenance: Provenance
    door: DoorMetadata

    _other_starts: str | None = PrivateAttr(default=None)

    @property
    def other_starts(self) -> str | None:
        """How many other start values the reported fit was repeated from, and what came of it.

        A better start is one of ``warnings`` too. This line is shown and never written to the
        JSON of the report, whose form it would change.

        Returns:
            str | None: One line; None for a report whose builder did not check it, and for one
                read back from JSON.
        """
        return self._other_starts

    def with_other_starts(self, line: str, warnings: tuple[ReportWarning, ...]) -> Self:
        """Give this report with the outcome of the repeats from other start values.

        Args:
            line (str): What came of them, in one line.
            warnings (tuple[ReportWarning, ...]): The warning of a better start, or none.

        Returns:
            Self: A copy with the line beside it and the warnings after its own.
        """
        copied = self.model_copy(update={"warnings": self.warnings + warnings})
        copied._other_starts = line  # noqa: SLF001  # a new copy of the same class
        return copied

    def _bare(self) -> Self:
        """Give this report without the line on the repeats.

        Returns:
            Self: This report, or a copy where the line is beside it.
        """
        if self._other_starts is None:
            return self
        copied = self.model_copy()
        copied._other_starts = None  # noqa: SLF001  # a new copy of the same class
        return copied

    @override
    def __eq__(self, other: object) -> bool:
        """Compare the fields only: a report read back from its JSON equals the one written.

        Args:
            other (object): What to compare with.

        Returns:
            bool: True for a report with the same fields, whatever `other_starts` gives.
        """
        if not isinstance(other, Report):
            return NotImplemented
        return BaseModel.__eq__(self._bare(), other._bare())

    @model_validator(mode="after")
    def _unique_names(self) -> Self:
        """Require parameter names that are unique, and condition names that are unique.

        A table row is found by name.

        Returns:
            Self: The unchanged report.

        Raises:
            ValueError: If two parameters or two conditions share a name.
        """
        names = [row.name for row in self.parameters]
        if len(set(names)) != len(names):
            message = "parameter names must be unique"
            raise ValueError(message)
        condition_names = [condition_identity(row.name) for row in self.conditions]
        if len(set(condition_names)) != len(condition_names):
            message = "condition names must be unique under NFKC and case folding"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _dependency_for_all_or_none(self) -> Self:
        """Require a dependency, or its reason, in every parameter row or in none.

        Returns:
            Self: The unchanged report.

        Raises:
            ValueError: If only some rows have one, for the reader could not tell a missing entry
                from a report without any.
        """
        if len({row.dependency_text is None for row in self.parameters}) > 1:
            message = "give the dependency, or its reason, for every parameter or none"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _null_statistic_has_its_warning(self) -> Self:
        """Require the warning that names why ``reduced_chi2`` is ``null``.

        A ``null`` that stands for a number that cannot be computed sits beside its reason in
        the one report JSON every door writes, so a report read back from JSON cannot hide it.

        Returns:
            Self: The unchanged report.

        Raises:
            ValueError: If ``reduced_chi2`` is None and no warning has the kind
                `REDUCED_CHI2_UNAVAILABLE`.
        """
        if self.statistics.reduced_chi2 is None and not any(
            warning.kind == REDUCED_CHI2_UNAVAILABLE for warning in self.warnings
        ):
            message = f"reduced_chi2 is null without a {REDUCED_CHI2_UNAVAILABLE} warning"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _limit_sigma_has_its_warning(self) -> Self:
        """Require the warning beside a LOD and LOQ sigma outside its validated range.

        Returns:
            Self: The unchanged report.

        Raises:
            ValueError: If the sigma is outside the range and no warning has the kind
                `LIMIT_SIGMA_OUTSIDE_BAND`.
        """
        if (
            self.validation is not None
            and not self.validation.limit_sigma_in_band
            and not any(warning.kind == LIMIT_SIGMA_OUTSIDE_BAND for warning in self.warnings)
        ):
            message = f"the sigma of LOD and LOQ needs a {LIMIT_SIGMA_OUTSIDE_BAND} warning"
            raise ValueError(message)
        return self

    def at_rest(self) -> str:
        """Say what the stationarity check found, in the words of every door.

        Returns:
            str: The label, with the shape parameters that were not checked.
        """
        fit = self.statistics
        varied = [row.name for row in self.parameters if row.vary]
        return at_rest_text(
            fit.predicted_decrease, fit.unseen, varied, passed=fit.stationarity_passed
        )

    @override
    def __str__(self) -> str:
        """Show the report as readable text, so that ``print(report)`` shows its tables.

        The text is `render_markdown`: the title, then the warnings, the parameters with their
        value and uncertainty and the statistics before the residual, audit and provenance
        sections. ``repr`` stays the model repr.

        Returns:
            str: The Markdown rendering of the report.
        """
        from spectrafit.report.renderers import render_markdown  # noqa: PLC0415  # renderers import this module

        return render_markdown(self)

    def _repr_markdown_(self) -> str:
        """Show the report as Markdown tables in Jupyter and other rich displays.

        Returns:
            str: The Markdown rendering of the report, the same text as ``str``.
        """
        return str(self)

    def _repr_html_(self) -> str:
        """Show the report as HTML tables in Jupyter, which prefers HTML over Markdown.

        Returns:
            str: The sections of `render_html` without the document or its style sheet, so the
                notebook's own style applies.
        """
        from spectrafit.report.renderers import _html_fragment  # noqa: PLC0415  # renderers import this module

        return _html_fragment(self)
