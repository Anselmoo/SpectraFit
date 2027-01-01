"""Declared model-space designs: every tried model is a row, the criterion fixed first.

A design is a set of candidate models, the solver settings and one selection criterion. It is
declared before it runs: `declare_design` names the design by the SpecKey of its canonical JSON
and `run_design` takes only a `DeclaredDesign` whose key still matches the design inside it, so
a design that was changed after the declaration, or never declared, is refused. The criterion
is part of the key, so the model that is selected cannot be chosen after the numbers are seen.

`run_design` fits every candidate to the same spectrum with the executors of
`spectrafit.fitting.executors` and returns a `DesignReport` with exactly one `DesignRow` per
candidate, in declaration order: a failed fit, a lost shard or a fit with no defined criterion
is a row, never a missing one. AIC and BIC come from the closed forms in
`information_criteria` (method id ``information-criteria-aic-bic``); only the declared
criterion ranks. A rank is given to every row that has a criterion value, also a ``warning`` row,
whose status and reason say what is doubtful; the row with rank 1 is the selected one.

The criteria read ``stationarity.chi2``, the sum of squares recomputed from the model at the
endpoint, never the engine's own ``rss``. A candidate whose stationarity check
cannot run has no `FitResult`: it is a ``failed`` row whose reason names the check, without
criteria or rank. Without sigma the AIC takes its small-sample form AICc, and the row's
``aic_form`` names the form that was used.
"""

import logging
import math
from collections.abc import Sequence
from typing import Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    NonNegativeInt,
    PositiveInt,
    ValidationError,
    model_validator,
)

from spectrafit.errors import SpectraFitError, describe
from spectrafit.fitting._shard import (
    LABEL_MAX,
    ItemStatus,
    Shard,
    ShardLost,
    ShardResult,
    ShardRow,
    check_row,
    json_of,
    work_item,
)
from spectrafit.fitting.engine import Engine
from spectrafit.fitting.executors import Executor, InlineExecutor, execute, shards_for
from spectrafit.fitting.linearisation import TAU_DEFAULT
from spectrafit.fitting.types import FitData, FitResult, FitSettings, TrfSettings
from spectrafit.model.components import FitModel, free_parameter_names
from spectrafit.project.identities import Digest, RunId, new_run_id, spec_key
from spectrafit.signal.zero import is_zero_residual

__all__ = [
    "MAX_CANDIDATES",
    "METHOD_ID",
    "CandidateModel",
    "DeclaredDesign",
    "DesignError",
    "DesignReport",
    "DesignRow",
    "InformationCriteria",
    "ModelSpaceDesign",
    "SelectionCriterion",
    "declare_design",
    "design_key",
    "information_criteria",
    "run_design",
]

METHOD_ID: Final = "information-criteria-aic-bic"

MAX_CANDIDATES: Final = 64
"""Most candidates of one design; a model space of 10 to 30 models is the usual size."""

_LOG = logging.getLogger(__name__)

_NAME_PATTERN: Final = r"^[A-Za-z_][A-Za-z0-9_]*$"
"""The pattern of a component id, which a candidate name follows."""

_AIC_PENALTY: Final = 2.0
"""The AIC charges 2 per counted parameter."""

_MIN_SPARE: Final = 1
"""The smallest ``n - K - 1`` for which AICc is defined."""

_CHECKED = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")
"""Frozen models that contain models: a `model_copy` that skipped validation is caught when the
instance is used again."""

type SelectionCriterion = Literal["aic", "bic"]
"""The criterion that ranks the candidates; it is fixed in the design, before the run."""

type CriterionForm = Literal["aic", "aicc"]
"""The form of the AIC: ``aic`` is chi2 + 2 k with sigma, ``aicc`` the small-sample form without."""

_POISSON_REASON: Final = "a Poisson fit has no chi-square: AIC and BIC are not defined"
_UNRANKED_REASON: Final = "RSS is exactly zero: AIC and BIC are undefined, the row is not ranked"


class DesignError(SpectraFitError, ValueError):
    """A design that cannot be declared or run as asked.

    Raised for a design that was not declared, a declaration whose key no longer matches its
    design, an engine given with an executor other than inline, a tolerance or data that
    cannot be fitted, and arguments for which AIC and BIC are undefined. The message names
    the cause and a next step.
    """


class InformationCriteria(BaseModel):
    """The two information criteria of one fit.

    Attributes:
        aic (float | None): The AIC in the form ``aic_form`` names; None where AICc is undefined.
        aic_form (CriterionForm | None): ``aic`` with sigma, ``aicc`` without; None exactly when
            ``aic`` is.
        aic_reason (str | None): Why there is no AIC; None exactly when there is one.
        bic (float): ``fit term + k ln n``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    aic: float | None = Field(allow_inf_nan=False)
    aic_form: CriterionForm | None
    aic_reason: str | None = Field(default=None, min_length=1)
    bic: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_form(self) -> Self:
        """Require a form beside an AIC, and a reason where there is none.

        Returns:
            Self: The unchanged criteria.

        Raises:
            ValueError: The three AIC fields disagree.
        """
        absent = self.aic is None
        if (self.aic_form is None, self.aic_reason is not None) != (absent, absent):
            message = "an AIC has a form and no reason; a missing AIC has a reason and no form"
            raise ValueError(message)
        return self


def information_criteria(
    chi2_or_rss: float, n_points: PositiveInt, n_free: NonNegativeInt, *, weighted: bool
) -> InformationCriteria:
    """Compute AIC and BIC of a least-squares fit from its closed forms.

    With sigma the fit term is chi2, so ``AIC = chi2 + 2 k`` and ``BIC = chi2 + k ln n``. Without
    sigma the noise variance is estimated, so the fit term is ``n ln(RSS / n)``. The AIC is then
    the small-sample form ``AICc = n ln(RSS / n) + 2 K + 2 K (K + 1) / (n - K - 1)``, where
    ``K = k + 1`` counts the noise variance too, and ``BIC = n ln(RSS / n) + k ln n``.
    For ``n - K - 1 < 1`` AICc is undefined: the result has no AIC, says why and keeps its BIC.
    Constants that are the same for every model of one spectrum are dropped, so only differences
    between models fitted to the same points mean something; ``k`` counts the free parameters
    of the model, not its fixed or tied ones.

    Args:
        chi2_or_rss (float): chi2 (sigma-weighted residuals) when ``weighted``, otherwise the
            residual sum of squares.
        n_points (PositiveInt): Number of unmasked points ``n``.
        n_free (NonNegativeInt): Number of free parameters ``k``.
        weighted (bool): Whether the fit used sigma.

    Returns:
        InformationCriteria: AIC, the name of its form, and BIC.

    Raises:
        DesignError: ``n_points`` below 1 or ``n_free`` below 0; the value negative or not
            finite; or, without sigma, an RSS of exactly 0, for which ``ln(RSS / n)`` is
            undefined.

    Examples:
        >>> got = information_criteria(10.0, 50, 3, weighted=True)
        >>> got.aic, got.aic_form
        (16.0, 'aic')
        >>> small = information_criteria(8.0, 8, 2, weighted=False)
        >>> small.aic, small.aic_form
        (12.0, 'aicc')
    """
    if n_points < 1 or n_free < 0:
        problem = f"the counts are out of range: {n_points} points, {n_free} free parameters"
        raise DesignError(
            problem, "pass at least one point and a free-parameter count of 0 or more"
        )
    term = "chi2" if weighted else "RSS"
    if not math.isfinite(chi2_or_rss) or chi2_or_rss < 0:
        problem = f"the {term} must be finite and not negative, got {chi2_or_rss}"
        raise DesignError(problem, "pass the sum of squares of a fit that finished")
    if not weighted and chi2_or_rss == 0:
        problem = "the RSS is exactly zero, so n ln(RSS / n) is undefined"
        next_step = "give sigma, so that chi2 is used, or do not rank a perfect fit by AIC"
        raise DesignError(problem, next_step)
    fit_term = chi2_or_rss if weighted else n_points * math.log(chi2_or_rss / n_points)
    bic = fit_term + n_free * math.log(n_points)
    if weighted:
        return InformationCriteria(aic=fit_term + _AIC_PENALTY * n_free, aic_form="aic", bic=bic)
    counted = n_free + 1
    spare = n_points - counted - 1
    if spare < _MIN_SPARE:
        reason = (
            f"too few points for AICc: n - K - 1 = {spare} with n = {n_points} points and "
            f"K = {counted} parameters, the noise variance counted; not ranked by AIC"
        )
        return InformationCriteria(aic=None, aic_form=None, aic_reason=reason, bic=bic)
    penalty = _AIC_PENALTY * counted + _AIC_PENALTY * counted * (counted + 1) / spare
    return InformationCriteria(aic=fit_term + penalty, aic_form="aicc", bic=bic)


class CandidateModel(BaseModel):
    """One model of a design, with the name its row carries.

    Attributes:
        name (str): The candidate's name, in the pattern of a component id; unique in a design.
        model (FitModel): The model, with start values and bounds.
    """

    model_config = _CHECKED

    name: str = Field(pattern=_NAME_PATTERN, max_length=LABEL_MAX)
    model: FitModel


class ModelSpaceDesign(BaseModel):
    """A model space and the rule that selects from it, before anything is fitted.

    Attributes:
        name (str): The design's name, 1 to 200 characters.
        candidates (tuple[CandidateModel, ...]): 1 to 64 candidates with unique names, in the
            order their rows will appear.
        criterion (SelectionCriterion): The criterion that ranks the rows, fixed in advance.
        settings (FitSettings): Solver settings of every fit.
    """

    model_config = _CHECKED

    name: str = Field(min_length=1, max_length=LABEL_MAX)
    candidates: tuple[CandidateModel, ...] = Field(min_length=1, max_length=MAX_CANDIDATES)
    criterion: SelectionCriterion
    settings: FitSettings = TrfSettings()

    @model_validator(mode="after")
    def _check_names(self) -> Self:
        """Require unique candidate names.

        Returns:
            Self: The unchanged design.

        Raises:
            ValueError: A name is used twice.
        """
        names = [candidate.name for candidate in self.candidates]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            message = f"candidate names must be unique, repeated: {repeated}"
            raise ValueError(message)
        return self


def design_key(design: ModelSpaceDesign) -> Digest:
    """Name a design by the canonical JSON of everything it fixes.

    The candidates, their order, the settings and the criterion are in the key; the declaration's
    run id is not, so two declarations of one design have one key.

    Args:
        design (ModelSpaceDesign): The design.

    Returns:
        Digest: The `SpecKey` of the design.
    """
    spec: JsonValue = {"kind": "model-space-design", "design": json_of(design)}
    return spec_key(spec)


class DeclaredDesign(BaseModel):
    """A design together with the key it was declared under.

    Attributes:
        design (ModelSpaceDesign): The design.
        design_key (Digest): `design_key` of the design; the model does not validate if it
            differs, so a design changed after the declaration is caught.
        declared_run (RunId): The run id of the declaration.
    """

    model_config = _CHECKED

    design: ModelSpaceDesign
    design_key: Digest
    declared_run: RunId

    @model_validator(mode="after")
    def _check_key(self) -> Self:
        """Require the key to be the design's own key.

        Returns:
            Self: The unchanged declaration.

        Raises:
            ValueError: The key is not the key of the design inside.
        """
        if self.design_key != design_key(self.design):
            message = "design_key is not the key of the design: it changed after it was declared"
            raise ValueError(message)
        return self


def declare_design(design: ModelSpaceDesign) -> DeclaredDesign:
    """Declare a design: fix its key before it is run.

    Args:
        design (ModelSpaceDesign): The candidates, settings and criterion.

    Returns:
        DeclaredDesign: The design, its key and a fresh declaration run id.

    Raises:
        DesignError: The design does not validate, e.g. its candidates were swapped without
            validation.

    Examples:
        >>> from spectrafit.model.components import ConstantBackground, FitModel, ParameterSpec
        >>> level = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),))
        >>> design = ModelSpaceDesign(
        ...     name="levels",
        ...     candidates=(CandidateModel(name="level", model=level),),
        ...     criterion="bic",
        ... )
        >>> declare_design(design).design_key.startswith("sha256:")
        True
    """
    try:
        return DeclaredDesign(
            design=design, design_key=design_key(design), declared_run=new_run_id()
        )
    except ValidationError as error:
        problem = f"the design does not validate: {describe(error)}"
        raise DesignError(problem, "build the design again from its candidates") from error


def _n_free_of(result: FitResult) -> int:
    """Count the parameters a fit varied.

    Args:
        result (FitResult): The fit.

    Returns:
        int: Parameters of the outcome whose ``vary`` is true; a fixed or tied one is not.
    """
    return sum(parameter.vary for parameter in result.outcome.parameters)


def _n_points_of(data: FitData) -> int:
    """Count the points a fit uses.

    Args:
        data (FitData): The spectrum.

    Returns:
        int: Points that are not masked.
    """
    return len(data.x) - len(data.masked)


def _criteria_of(result: FitResult) -> InformationCriteria | None:
    """Compute the criteria of a fit from its request and its recomputed sum of squares.

    The sum of squares is ``stationarity.chi2``, recomputed from the model at the endpoint; the
    engine's ``rss`` is never read.

    Args:
        result (FitResult): The fit.

    Returns:
        InformationCriteria | None: AIC and BIC; None for a Poisson fit, which has no chi-square,
            and without sigma and with an RSS that is
            zero to rounding (`spectrafit.signal.zero.is_zero_residual`), where ``n ln(RSS / n)``
            is set by rounding, not by the data.
    """
    data = result.request.data
    weighted = data.sigma is not None
    chi2 = result.stationarity.chi2
    if chi2 is None or (not weighted and is_zero_residual(chi2, data.y, data.masked)):
        return None
    return information_criteria(chi2, _n_points_of(data), _n_free_of(result), weighted=weighted)


def _missing_reason(result: FitResult) -> str | None:
    """Say why a fitted row lacks a criterion.

    Args:
        result (FitResult): The fit of the row.

    Returns:
        str | None: The reason neither criterion or no AIC is defined; None when both are.
    """
    if result.stationarity.chi2 is None:
        return _POISSON_REASON
    criteria = _criteria_of(result)
    return _UNRANKED_REASON if criteria is None else criteria.aic_reason


class DesignRow(BaseModel):
    """What happened to one candidate: its fit, its criteria and its rank.

    The status is the closed set of the batch driver. A ``failed``, ``cancelled`` or ``lost`` row
    has a reason and no result, no criteria and no rank; ``ok`` and ``warning`` rows have a result
    and criteria recomputed from it. Without sigma a criterion can be undefined: both for an RSS
    that is zero to rounding, the AIC alone for too few points (``n - K - 1 < 1``); the row is
    then a ``warning`` whose reason says so.

    Attributes:
        name (str): The candidate's name.
        run_id (RunId): The run id of this fit.
        status (ItemStatus): ``ok``, ``warning``, ``failed``, ``cancelled`` or ``lost``.
        reason (str | None): Why, unless ``ok``.
        n_free (NonNegativeInt): Free parameters; of the fit when there is one, else of the model.
        n_points (NonNegativeInt): Unmasked points of the spectrum.
        aic (float | None): AIC, when the row has a fit and the criterion is defined.
        aic_form (CriterionForm | None): The form of ``aic``: ``aic`` with sigma, ``aicc``
            without; None exactly when ``aic`` is.
        bic (float | None): BIC, when the row has a fit and the criterion is defined.
        rank (PositiveInt | None): Rank by the declared criterion among the rows that have one,
            1 for the lowest; ties go to the earlier candidate.
        selected (bool): Whether this is the selected row, which is the one with rank 1.
        result (FitResult | None): What `fit_spectrum` returned, for ``ok`` and ``warning``.
    """

    model_config = _CHECKED

    name: str = Field(pattern=_NAME_PATTERN, max_length=LABEL_MAX)
    run_id: RunId
    status: ItemStatus
    reason: str | None = Field(default=None, min_length=1)
    n_free: NonNegativeInt
    n_points: NonNegativeInt
    aic: float | None = Field(default=None, allow_inf_nan=False)
    aic_form: CriterionForm | None = None
    bic: float | None = Field(default=None, allow_inf_nan=False)
    rank: PositiveInt | None = None
    selected: bool = False
    result: FitResult | None = None

    @model_validator(mode="after")
    def _check_row(self) -> Self:
        """Require the status, the counts and the criteria to match the result.

        Returns:
            Self: The unchanged row.

        Raises:
            ValueError: A rule is broken.
        """
        check_row(self.status, self.reason, self.result)
        if self.result is None:
            present = (self.aic, self.aic_form, self.bic, self.rank)
            if any(value is not None for value in present) or self.selected:
                message = f"a {self.status} row has no criteria, rank or selection"
                raise ValueError(message)
            return self
        data = self.result.request.data
        if (self.n_free, self.n_points) != (_n_free_of(self.result), _n_points_of(data)):
            message = "n_free and n_points must be those of the fit in the row"
            raise ValueError(message)
        expected = _criteria_of(self.result)
        if (self.aic, self.aic_form, self.bic) != (
            (None, None, None)
            if expected is None
            else (expected.aic, expected.aic_form, expected.bic)
        ):
            message = "aic, aic_form and bic must be recomputed from the fit in the row"
            raise ValueError(message)
        missing = _missing_reason(self.result)
        if missing is not None and missing not in (self.reason or ""):
            message = f"a row that lacks a criterion says why: {missing}"
            raise ValueError(message)
        if self.rank is not None and self.bic is None:
            message = "a row without criteria has no rank"
            raise ValueError(message)
        if self.selected and self.rank != 1:
            message = "only the row with rank 1 is selected"
            raise ValueError(message)
        return self


def _criterion_value(row: DesignRow, criterion: SelectionCriterion) -> float | None:
    """Read the value the declared criterion ranks by.

    Args:
        row (DesignRow): The row.
        criterion (SelectionCriterion): The declared criterion.

    Returns:
        float | None: The row's AIC or BIC; None if it has none.
    """
    return row.aic if criterion == "aic" else row.bic


def _ranks_of(rows: Sequence[DesignRow], criterion: SelectionCriterion) -> tuple[int | None, ...]:
    """Rank the rows that have a criterion value, lowest first, ties by declaration order.

    Args:
        rows (Sequence[DesignRow]): The rows in declaration order.
        criterion (SelectionCriterion): The declared criterion.

    Returns:
        tuple[int | None, ...]: One entry per row: ranks 1 to m, None for a row with no value.
    """
    scored = [
        (position, value)
        for position, row in enumerate(rows)
        if (value := _criterion_value(row, criterion)) is not None
    ]
    scored.sort(key=lambda pair: (pair[1], pair[0]))
    ranks: list[int | None] = [None] * len(rows)
    for rank, (position, _) in enumerate(scored, start=1):
        ranks[position] = rank
    return tuple(ranks)


class DesignReport(BaseModel):
    """The report of a design run: one row per tried model and the selected name.

    Attributes:
        design (ModelSpaceDesign): The design that was run; the rows are checked against its
            candidates.
        design_key (Digest): The key of the declared design; the key of ``design``.
        criterion (SelectionCriterion): The criterion that was declared and that ranks; the one
            of ``design``.
        rows (tuple[DesignRow, ...]): One row per candidate, in declaration order, with unique
            names and run ids; ranks are 1 to m among the rows that have a criterion value.
        selected (str | None): The name of the row with rank 1; None when no row has a rank.
    """

    model_config = _CHECKED

    design: ModelSpaceDesign
    design_key: Digest
    criterion: SelectionCriterion
    rows: tuple[DesignRow, ...] = Field(min_length=1)
    selected: str | None = None

    @model_validator(mode="after")
    def _check_rows(self) -> Self:
        """Require one row per candidate, ranks by the declared criterion, and one selection.

        Returns:
            Self: The unchanged report.

        Raises:
            ValueError: A rule is broken.
        """
        if self.design_key != design_key(self.design) or self.criterion != self.design.criterion:
            message = "design_key and criterion must be those of the design in the report"
            raise ValueError(message)
        if [row.name for row in self.rows] != [c.name for c in self.design.candidates]:
            message = "rows must be one per candidate of the design, in declaration order"
            raise ValueError(message)
        if len({row.run_id for row in self.rows}) != len(self.rows):
            message = "every row has its own run id"
            raise ValueError(message)
        if tuple(row.rank for row in self.rows) != _ranks_of(self.rows, self.criterion):
            message = (
                f"rank must follow the declared criterion {self.criterion}: 1 to m by value, "
                "ties by declaration order"
            )
            raise ValueError(message)
        first = next((row.name for row in self.rows if row.rank == 1), None)
        if self.selected != first or [row.name for row in self.rows if row.selected] != (
            [] if first is None else [first]
        ):
            message = "selected must be the row with rank 1, and only that row is marked selected"
            raise ValueError(message)
        return self


def _require_declared(declared: DeclaredDesign) -> DeclaredDesign:
    """Check that a design was declared and still matches its key.

    Args:
        declared (DeclaredDesign): What the caller passed.

    Returns:
        DeclaredDesign: The declaration, revalidated.

    Raises:
        DesignError: It is not a `DeclaredDesign`, or it does not validate: a changed design
            or a key that is not the design's.
    """
    if not isinstance(declared, DeclaredDesign):
        problem = "the design was not declared before the run"
        next_step = "call declare_design(design) first and pass what it returns"
        raise DesignError(problem, next_step)
    try:
        return DeclaredDesign.model_validate(declared)
    except ValidationError as error:
        problem = f"the declared design does not match its key: {describe(error)}"
        next_step = "declare the design again with declare_design before running it"
        raise DesignError(problem, next_step) from error


def _require_runnable(executor: Executor, engine: Engine | None, tau: float, data: FitData) -> None:
    """Refuse a run that cannot be made as asked.

    Args:
        executor (Executor): Where the fits run.
        engine (Engine | None): The solver of the inline executor.
        tau (float): The stationarity tolerance.
        data (FitData): The spectrum.

    Raises:
        DesignError: An engine with a pool or Slurm executor, whose workers use spectrafit-core;
            a tolerance that is not positive and finite; no unmasked point.
    """
    if engine is not None and not isinstance(executor, InlineExecutor):
        problem = "an engine can only run inline: pool and Slurm workers use spectrafit-core"
        raise DesignError(problem, "drop the engine or use the inline executor")
    if not (math.isfinite(tau) and tau > 0):
        problem = f"tau must be finite and positive, got {tau}"
        raise DesignError(problem, "pass a positive stationarity tolerance")
    if _n_points_of(data) < 1:
        problem = "the spectrum has no unmasked points"
        raise DesignError(problem, "pass a spectrum with at least one unmasked point")


def _run_key(declared: DeclaredDesign, data: FitData, tau: float) -> Digest:
    """Name one run of a design: the design, the spectrum and the tolerance.

    A Slurm work directory records this key, so that only the same run is resumed in it.

    Args:
        declared (DeclaredDesign): The declaration.
        data (FitData): The spectrum.
        tau (float): The stationarity tolerance.

    Returns:
        Digest: The `SpecKey` of the run; run ids are left out, so a restart has the same key.
    """
    spec: JsonValue = {
        "kind": "design-run",
        "design_key": declared.design_key,
        "data": json_of(data),
        "tau": tau,
    }
    return spec_key(spec)


def _unfitted_row(
    candidate: CandidateModel, run_id: RunId, n_points: int, status: ItemStatus, reason: str | None
) -> DesignRow:
    """Make a row that has no fit.

    Args:
        candidate (CandidateModel): The candidate; its model gives the free-parameter count.
        run_id (RunId): The run id of the item.
        n_points (int): Unmasked points of the spectrum.
        status (ItemStatus): ``failed``, ``cancelled`` or ``lost``.
        reason (str | None): Why; a row without a fit has one.

    Returns:
        DesignRow: The row, with no result, criteria or rank.
    """
    return DesignRow(
        name=candidate.name,
        run_id=run_id,
        status=status,
        reason=reason,
        n_free=len(free_parameter_names(candidate.model)),
        n_points=n_points,
    )


def _fitted_row(
    candidate: CandidateModel, n_points: int, answer: ShardRow, result: FitResult
) -> DesignRow:
    """Make a row that has a fit, with its criteria.

    Where a criterion is undefined (without sigma: an RSS that is zero to rounding, or too few
    points for AICc) the row is a ``warning`` whose reason says so, and that criterion does not
    rank it.

    Args:
        candidate (CandidateModel): The candidate.
        n_points (int): Unmasked points of the spectrum.
        answer (ShardRow): The worker's row; its status is ``ok`` or ``warning``.
        result (FitResult): The fit in the row.

    Returns:
        DesignRow: The row.
    """
    criteria = _criteria_of(result)
    status, reason = answer.status, answer.reason
    missing = _missing_reason(result)
    if missing is not None:
        status = "warning"
        reason = missing if reason is None else f"{reason}; {missing}"
    return DesignRow(
        name=candidate.name,
        run_id=answer.run_id,
        status=status,
        reason=reason,
        n_free=_n_free_of(result),
        n_points=n_points,
        aic=None if criteria is None else criteria.aic,
        aic_form=None if criteria is None else criteria.aic_form,
        bic=None if criteria is None else criteria.bic,
        result=result,
    )


def _lost_rows(
    shard: Shard, reason: str, candidates: Sequence[CandidateModel], n_points: int
) -> list[tuple[int, DesignRow]]:
    """Make the ``lost`` rows of a shard that gave no usable result.

    Args:
        shard (Shard): The shard.
        reason (str): Why the shard is lost.
        candidates (Sequence[CandidateModel]): All candidates, by item index.
        n_points (int): Unmasked points of the spectrum.

    Returns:
        list[tuple[int, DesignRow]]: ``(index, row)`` for every item of the shard.
    """
    return [
        (
            item.index,
            _unfitted_row(candidates[item.index], item.run_id, n_points, "lost", reason),
        )
        for item in shard.items
    ]


def _rows_of(
    shard: Shard,
    done: ShardResult | ShardLost,
    candidates: Sequence[CandidateModel],
    n_points: int,
) -> list[tuple[int, DesignRow]]:
    """Turn what an executor returned for a shard into rows, one per item of the shard.

    Args:
        shard (Shard): The shard that was run.
        done (ShardResult | ShardLost): What came back.
        candidates (Sequence[CandidateModel]): All candidates, by item index.
        n_points (int): Unmasked points of the spectrum.

    Returns:
        list[tuple[int, DesignRow]]: ``(index, row)`` per item; ``lost`` rows when the shard gave
            nothing usable or answered for other items than its own.
    """
    if isinstance(done, ShardLost):
        return _lost_rows(shard, done.reason, candidates, n_points)
    asked = [(item.index, item.run_id) for item in shard.items]
    if [(row.index, row.run_id) for row in done.rows] != asked:
        problem = "a worker answered for other items than the shard it was given"
        reason = str(DesignError(problem, "run the design again; report it if it repeats"))
        return _lost_rows(shard, reason, candidates, n_points)
    rows: list[tuple[int, DesignRow]] = []
    for answer in done.rows:
        candidate = candidates[answer.index]
        if answer.result is None:
            row = _unfitted_row(candidate, answer.run_id, n_points, answer.status, answer.reason)
        else:
            row = _fitted_row(candidate, n_points, answer, answer.result)
        rows.append((answer.index, row))
    return rows


def run_design(
    declared: DeclaredDesign,
    data: FitData,
    *,
    executor: Executor = InlineExecutor(),  # noqa: B008  # a frozen model, never changed
    engine: Engine | None = None,
    tau: float = TAU_DEFAULT,
) -> DesignReport:
    """Fit every candidate of a declared design to one spectrum and report all of them.

    One row per candidate comes back, in declaration order, whatever happened to the fit. The
    rows are ranked by the criterion the design declared; nothing else ranks them.

    Args:
        declared (DeclaredDesign): The declaration from `declare_design`.
        data (FitData): The spectrum every candidate is fitted to.
        executor (Executor): Where the fits run; the report does not depend on it.
        engine (Engine | None): The solver of the inline executor; None uses spectrafit-core.
        tau (float): The stationarity tolerance.

    Returns:
        DesignReport: One `DesignRow` per candidate and the selected name.

    Raises:
        DesignError: The design was not declared or no longer matches its key; an engine with
            a pool or Slurm executor; a tolerance that is not positive and finite; no
            unmasked point.
    """
    checked = _require_declared(declared)
    _require_runnable(executor, engine, tau, data)
    design = checked.design
    candidates = design.candidates
    master = Shard(
        models=tuple(candidate.model for candidate in candidates),
        items=tuple(
            work_item(position, candidate.name, new_run_id(), position, data)
            for position, candidate in enumerate(candidates)
        ),
        settings=design.settings,
        seed_policy="template",
        halt_on_error=False,
        tau=tau,
    )
    shards = shards_for(master, executor)
    done = execute(shards, executor, engine=engine, batch_key=_run_key(checked, data, tau))
    if len(done) != len(shards):
        problem = f"the executor returned {len(done)} results for {len(shards)} shards"
        raise DesignError(problem, "report this as a bug of the executor")
    n_points = _n_points_of(data)
    indexed: list[tuple[int, DesignRow]] = []
    for shard, answer in zip(shards, done, strict=True):
        indexed.extend(_rows_of(shard, answer, candidates, n_points))
    indexed.sort(key=lambda pair: pair[0])
    drafts = tuple(row for _, row in indexed)
    ranks = _ranks_of(drafts, design.criterion)
    rows = tuple(
        row.model_copy(update={"rank": rank, "selected": rank == 1})
        for row, rank in zip(drafts, ranks, strict=True)
    )
    selected = next((row.name for row in rows if row.selected), None)
    report = DesignReport(
        design=design,
        design_key=checked.design_key,
        criterion=design.criterion,
        rows=rows,
        selected=selected,
    )
    _LOG.debug("design %s: %d rows, selected %s", checked.design_key, len(report.rows), selected)
    return report
