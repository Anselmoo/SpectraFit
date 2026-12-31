r"""The experiment report: every run side by side, ranked by the recomputed chi-square.

An experiment is several fits of one spectrum, for instance the candidates of a model-space
design (`spectrafit.fitting.design`). Its report shows every run as a row, not only the
winner: the information criterion, delta AIC to the best run, the Akaike weight, and for each
parameter that every run shares the pull of the run's value against the best run's.

Ranking. The criterion reads ``stationarity.chi2``, the chi-square
recomputed from the model, never the engine's ``rss``. With a sigma on the data
``AIC = chi2 + 2 k``; without one the noise variance is estimated and the criterion is the
small-sample form ``AICc = n ln(RSS / n) + 2 K + 2 K (K + 1) / (n - K - 1)`` with
``K = k + 1``. ``k`` counts the free parameters, so fixed and tied ones do not count. A run
that has no fit, no stationarity check, an RSS that is zero to rounding without a sigma, or
``n - K - 1 < 1`` is listed as not ranked with weight 0 and the reason, never dropped.

With ``delta_i = criterion_i - min_j criterion_j`` the Akaike weight of a ranked run is
:math:`w_i = e^{-\delta_i / 2} / \sum_j e^{-\delta_j / 2}`, so the weights of the ranked runs
sum to 1.

Pull. For a parameter ``p`` shared by every run that has a fit, the pull of run ``i`` is
:math:`(p_i - p_r) / \sqrt{\sigma_i^2 + \sigma_r^2}` against the reference run ``r``, the
run of rank 1, with the sigmas every door shows. It treats the two estimates as
independent, which fits to the same points are not, so a pull says how far a run's value lies
from the winner's in units of their own errors and is no test statistic. A pull without both
sigmas is ``None`` beside its reason.
"""

import math
from collections.abc import Sequence
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectrafit.errors import SpectraFitError
from spectrafit.fitting.design import DesignReport
from spectrafit.fitting.types import FitResult, StationarityCheck
from spectrafit.project.annotation_export import with_log_markdown
from spectrafit.project.annotations import AnnotationLog
from spectrafit.report.numbers import NotGiven, format_value, render
from spectrafit.signal.zero import is_zero_residual

__all__ = [
    "ExperimentError",
    "ExperimentPull",
    "ExperimentReport",
    "ExperimentRow",
    "ExperimentRun",
    "experiment_report",
    "experiment_runs",
    "render_experiment_markdown",
]

type CriterionForm = Literal["aic", "aicc"]
"""``aic``: chi2 + 2 k with a sigma; ``aicc``: the small-sample form without one."""

_FROZEN = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

_NOT_RANKED: Final = "not ranked"
_AIC_PENALTY: Final = 2.0


class ExperimentError(SpectraFitError, ValueError):
    """An experiment that cannot be reported: no run, repeated names or runs that do not compare.

    The message names the cause and a next step.
    """


class ExperimentRun(BaseModel):
    """One run of an experiment, as the report reads it.

    Attributes:
        name (str): The row label; unique in the experiment.
        result (FitResult | None): The fit; None for a run that produced none.
        stationarity (StationarityCheck | None): The check whose ``chi2`` ranks the run; None
            for a run without one, which is not ranked. `experiment_runs` takes it from the
            result.
    """

    model_config = _FROZEN

    name: str = Field(min_length=1)
    result: FitResult | None
    stationarity: StationarityCheck | None


class ExperimentPull(BaseModel):
    """The pull of one parameter of one run against the reference run.

    Attributes:
        parameter (str): Qualified parameter name.
        pull (float | None): ``(p - p_ref) / sqrt(sigma^2 + sigma_ref^2)``; None without a
            number.
        reason (str | None): Why there is no number; None exactly when ``pull`` is a number.
    """

    model_config = _FROZEN

    parameter: str = Field(min_length=1)
    pull: float | None = Field(default=None, allow_inf_nan=False)
    reason: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _reason_beside_null(self) -> Self:
        """Require a reason exactly when the pull is null.

        Returns:
            Self: The unchanged pull.

        Raises:
            ValueError: A null pull has no reason, or a number has one.
        """
        if (self.pull is None) != (self.reason is not None):
            message = "a pull is null exactly when it has a reason"
            raise ValueError(message)
        return self


class ExperimentRow(BaseModel):
    """One run in the table.

    Attributes:
        name (str): The run's label.
        rank (int | None): 1 for the lowest criterion, ties by order; None if not ranked.
        form (CriterionForm | None): The criterion form used; None if not ranked.
        chi2 (float | None): The recomputed chi-square (``stationarity.chi2``) the run was
            ranked by; None for a run without a check.
        n_free (int): Free parameters ``k``; 0 for a run without a fit.
        n_points (int): Unmasked points; 0 for a run without a fit.
        aic (float | None): The criterion value; None if not ranked.
        delta_aic (float | None): The value minus the best; 0.0 for the best; None if not ranked.
        weight (float): The Akaike weight; 0.0 if not ranked.
        reason (str | None): Why the run is not ranked; None for a ranked run.
        pulls (tuple[ExperimentPull, ...]): One per shared parameter; empty for a run without
            a fit.
    """

    model_config = _FROZEN

    name: str = Field(min_length=1)
    rank: int | None = Field(default=None, ge=1)
    form: CriterionForm | None = None
    chi2: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    n_free: int = Field(default=0, ge=0)
    n_points: int = Field(default=0, ge=0)
    aic: float | None = Field(default=None, allow_inf_nan=False)
    delta_aic: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    weight: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    reason: str | None = Field(default=None, min_length=1)
    pulls: tuple[ExperimentPull, ...] = ()

    @model_validator(mode="after")
    def _ranked_or_reasoned(self) -> Self:
        """Require a ranked row to have its numbers and an unranked one a reason and weight 0.

        Returns:
            Self: The unchanged row.

        Raises:
            ValueError: The ranking fields disagree.
        """
        ranked = (self.rank, self.form, self.aic, self.delta_aic)
        if self.rank is None:
            if any(value is not None for value in ranked) or self.weight != 0.0:
                message = "a row that is not ranked has no rank, criterion or weight"
                raise ValueError(message)
            if self.reason is None:
                message = "a row that is not ranked has a reason"
                raise ValueError(message)
        elif any(value is None for value in ranked) or self.reason is not None:
            message = "a ranked row has its criterion and no reason"
            raise ValueError(message)
        return self


class ExperimentReport(BaseModel):
    """The runs of an experiment side by side.

    Attributes:
        criterion (CriterionForm | None): The form every ranked run used; None if none is ranked.
        reference (str | None): The run the pulls are against, the one of rank 1; None if none.
        shared (tuple[str, ...]): The parameters every run with a fit lists, in the order of the
            first such run.
        rows (tuple[ExperimentRow, ...]): One per run, in the order given.
    """

    model_config = _FROZEN

    criterion: CriterionForm | None = None
    reference: str | None = None
    shared: tuple[str, ...] = ()
    rows: tuple[ExperimentRow, ...] = Field(min_length=1)


class _Score(BaseModel):
    """The criterion of one run: its value, form and counts.

    Attributes:
        aic (float): The criterion value.
        form (CriterionForm): ``aic`` or ``aicc``.
        chi2 (float): The recomputed chi-square it was computed from.
        n_free (int): Free parameters ``k``.
        n_points (int): Unmasked points ``n``.
    """

    model_config = _FROZEN

    aic: float
    form: CriterionForm
    chi2: float
    n_free: int
    n_points: int


def experiment_runs(report: DesignReport) -> tuple[ExperimentRun, ...]:
    """Make the runs of a model-space design report, one per row.

    Args:
        report (DesignReport): The design report.

    Returns:
        tuple[ExperimentRun, ...]: A run per row, in declaration order; the check is that of
            the row's result, none for a row without a result.
    """
    return tuple(
        ExperimentRun(
            name=row.name,
            result=row.result,
            stationarity=None if row.result is None else row.result.stationarity,
        )
        for row in report.rows
    )


def _counts_of(result: FitResult) -> tuple[int, int]:
    """Count the free parameters and the unmasked points of a fit.

    Args:
        result (FitResult): The fit.

    Returns:
        tuple[int, int]: ``(k, n)``; ``k`` counts the parameters the outcome varied.
    """
    data = result.request.data
    free = sum(parameter.vary for parameter in result.outcome.parameters)
    return free, len(data.x) - len(data.masked)


def _recomputed_chi2(run: ExperimentRun) -> float | str:
    """Give the chi-square the stationarity check recomputed, or why there is none.

    Args:
        run (ExperimentRun): The run.

    Returns:
        float | str: The chi-square; the reason without a check, or for a Poisson fit.
    """
    if run.stationarity is None:
        return "no stationarity check: the engine's rss is not trusted to rank"
    if run.stationarity.chi2 is None:
        return "a Poisson fit has no chi-square to rank it by"
    return run.stationarity.chi2


def _score_of(run: ExperimentRun) -> _Score | str:
    """Compute the criterion of one run from its recomputed chi-square.

    Args:
        run (ExperimentRun): The run.

    Returns:
        _Score | str: The score, or the reason the run is not ranked.
    """
    if run.result is None:
        return "the run has no fit result"
    chi2 = _recomputed_chi2(run)
    if isinstance(chi2, str):
        return chi2
    free, n = _counts_of(run.result)
    data = run.result.request.data
    if data.sigma is not None:
        return _Score(
            aic=chi2 + _AIC_PENALTY * free, form="aic", chi2=chi2, n_free=free, n_points=n
        )
    if chi2 == 0.0 or is_zero_residual(chi2, data.y, data.masked):
        return "the RSS is zero to rounding, so n ln(RSS / n) is undefined"
    big_k = free + 1
    if n - big_k - 1 < 1:
        return f"too few points for AICc: n - K - 1 = {n - big_k - 1} with n = {n}, K = {big_k}"
    aicc = (
        n * math.log(chi2 / n)
        + _AIC_PENALTY * big_k
        + _AIC_PENALTY * big_k * (big_k + 1) / (n - big_k - 1)
    )
    return _Score(aic=aicc, form="aicc", chi2=chi2, n_free=free, n_points=n)


def _check_comparable(scores: Sequence[_Score | str]) -> None:
    """Require the scored runs to be fits of one spectrum under one form.

    Args:
        scores (Sequence[_Score | str]): The score or reason of each run.

    Raises:
        ExperimentError: Two scored runs differ in the number of points or the form.
    """
    scored = [score for score in scores if isinstance(score, _Score)]
    if len({score.n_points for score in scored}) > 1:
        problem = "the ranked runs have different numbers of points, not the same spectrum"
        raise ExperimentError(problem, "give runs that fit the same spectrum")
    if len({score.form for score in scored}) > 1:
        problem = "some runs have a sigma and some have none, so their criteria do not compare"
        raise ExperimentError(problem, "give every run of the experiment the same sigma handling")


def _weights_of(deltas: Sequence[float]) -> tuple[float, ...]:
    """Compute Akaike weights from criterion differences.

    Args:
        deltas (Sequence[float]): ``criterion - min(criterion)`` of the ranked runs.

    Returns:
        tuple[float, ...]: ``exp(-delta / 2)`` divided by its sum; they sum to 1.
    """
    raw = [math.exp(-delta / 2.0) for delta in deltas]
    total = math.fsum(raw)
    return tuple(value / total for value in raw)


def _shared_of(runs: Sequence[ExperimentRun]) -> tuple[str, ...]:
    """Name the parameters every run with a fit lists.

    Args:
        runs (Sequence[ExperimentRun]): The runs.

    Returns:
        tuple[str, ...]: The common names, in the order of the first run with a fit.
    """
    fitted = [run.result for run in runs if run.result is not None]
    if not fitted:
        return ()
    common = set.intersection(*({p.name for p in r.outcome.parameters} for r in fitted))
    return tuple(p.name for p in fitted[0].outcome.parameters if p.name in common)


def _pull_of(name: str, result: FitResult, reference: FitResult | None) -> ExperimentPull:
    """Compute the pull of one parameter of one run against the reference run.

    Args:
        name (str): Qualified parameter name, listed by both fits.
        result (FitResult): The run's fit.
        reference (FitResult | None): The fit of the run of rank 1, if any.

    Returns:
        ExperimentPull: The pull, or null with the reason.
    """
    if reference is None:
        return ExperimentPull(parameter=name, reason="no ranked run to compare with")
    sigma, sigma_ref = result.sigmas.of(name), reference.sigmas.of(name)
    for entry in (sigma, sigma_ref):
        if entry.shown is None:
            return ExperimentPull(parameter=name, reason=f"no sigma shown: {entry.sigma_withheld}")
    combined = math.hypot(sigma.shown or 0.0, sigma_ref.shown or 0.0)
    if combined == 0.0:
        return ExperimentPull(parameter=name, reason="the combined sigma is zero")
    value = next(p.value for p in result.outcome.parameters if p.name == name)
    value_ref = next(p.value for p in reference.outcome.parameters if p.name == name)
    return ExperimentPull(parameter=name, pull=(value - value_ref) / combined)


class _Place(BaseModel):
    """Where a ranked run stands.

    Attributes:
        rank (int): 1 for the lowest criterion.
        delta (float): The criterion minus the best one.
        weight (float): The Akaike weight.
    """

    model_config = _FROZEN

    rank: int
    delta: float
    weight: float


def _places_of(scores: Sequence[_Score | str]) -> dict[int, _Place]:
    """Rank the scored runs, lowest criterion first, ties by order, and weigh them.

    Args:
        scores (Sequence[_Score | str]): The score or reason of each run.

    Returns:
        dict[int, _Place]: The place of every ranked run, by its index in ``scores``; a run
            that is not ranked has no entry.
    """
    scored = sorted(
        ((index, score) for index, score in enumerate(scores) if isinstance(score, _Score)),
        key=lambda pair: (pair[1].aic, pair[0]),
    )
    if not scored:
        return {}
    deltas = [score.aic - scored[0][1].aic for _, score in scored]
    weights = _weights_of(deltas)
    return {
        index: _Place(rank=rank, delta=delta, weight=weight)
        for rank, ((index, _), delta, weight) in enumerate(
            zip(scored, deltas, weights, strict=True), start=1
        )
    }


def _row_of(
    run: ExperimentRun, score: _Score | str, place: _Place | None, pulls: tuple[ExperimentPull, ...]
) -> ExperimentRow:
    """Build the table row of one run.

    Args:
        run (ExperimentRun): The run.
        score (_Score | str): Its score, or the reason it has none.
        place (_Place | None): Its place; None if it is not ranked.
        pulls (tuple[ExperimentPull, ...]): Its pulls.

    Returns:
        ExperimentRow: The row.
    """
    if not isinstance(score, _Score) or place is None:
        free, n = (0, 0) if run.result is None else _counts_of(run.result)
        chi2 = None if run.stationarity is None else run.stationarity.chi2
        reason = score if isinstance(score, str) else "the run could not be placed"
        return ExperimentRow(
            name=run.name, chi2=chi2, n_free=free, n_points=n, reason=reason, pulls=pulls
        )
    return ExperimentRow(
        name=run.name,
        rank=place.rank,
        form=score.form,
        chi2=score.chi2,
        n_free=score.n_free,
        n_points=score.n_points,
        aic=score.aic,
        delta_aic=place.delta,
        weight=place.weight,
        pulls=pulls,
    )


def experiment_report(runs: Sequence[ExperimentRun]) -> ExperimentReport:
    """Put the runs of an experiment side by side, ranked by the recomputed chi-square.

    Args:
        runs (Sequence[ExperimentRun]): The runs, at least one, with unique names.

    Returns:
        ExperimentReport: One row per run in the order given, with delta AIC, Akaike weight and
            the pulls of the shared parameters against the run of rank 1.

    Raises:
        ExperimentError: No run, a repeated name, or ranked runs that are not fits of one
            spectrum under one sigma handling.

    Examples:
        >>> try:
        ...     experiment_report(())
        ... except ExperimentError as error:
        ...     print(error)
        an experiment has no run. Next step: give at least one run.
    """
    if not runs:
        problem = "an experiment has no run"
        raise ExperimentError(problem, "give at least one run")
    if len({run.name for run in runs}) != len(runs):
        problem = "two runs have the same name"
        raise ExperimentError(problem, "name every run once")
    scores = [_score_of(run) for run in runs]
    _check_comparable(scores)
    places = _places_of(scores)
    first = next((index for index, place in places.items() if place.rank == 1), None)
    reference = None if first is None else runs[first].result
    shared = _shared_of(runs)
    rows = tuple(
        _row_of(
            run,
            score,
            places.get(index),
            ()
            if run.result is None
            else tuple(_pull_of(name, run.result, reference) for name in shared),
        )
        for index, (run, score) in enumerate(zip(runs, scores, strict=True))
    )
    best = next((row for row in rows if row.rank == 1), None)
    return ExperimentReport(
        criterion=None if best is None else best.form,
        reference=None if best is None else best.name,
        shared=shared,
        rows=rows,
    )


def _cell(text: str) -> str:
    """Escape a table cell.

    Args:
        text (str): The cell text.

    Returns:
        str: The text with pipes escaped.
    """
    return text.replace("|", "\\|")


def _number(value: float) -> str:
    """Write a number that has no sigma, the way every other report table does.

    Args:
        value (float): A finite number.

    Returns:
        str: The value part of `format_value`, without the note that no sigma was given.
    """
    return render(format_value(value, NotGiven()), "columns").split("\t")[0]


def render_experiment_markdown(
    report: ExperimentReport, *, annotations: AnnotationLog | None = None
) -> str:
    """Render the side-by-side table as Markdown, one line per run.

    Args:
        report (ExperimentReport): The report.
        annotations (AnnotationLog | None): The annotation log of the project the runs comes from;
            a report does not know its project, so without the argument there is no log.

    Returns:
        str: A table with the columns run, rank, criterion, delta AIC, weight, one pull column
            per shared parameter and a note; a run that is not ranked reads ``not ranked``
            with its reason in the note; then the entries of the log as HTML comments, which a
            renderer does not show.
    """
    header = ["run", "rank", "criterion", "delta AIC", "weight", *report.shared, "note"]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(" --- " for _ in header) + "|",
    ]
    for row in report.rows:
        ranked = row.rank is not None
        pulls = {pull.parameter: pull for pull in row.pulls}
        cells = [
            row.name,
            str(row.rank) if ranked else _NOT_RANKED,
            _number(row.aic) if row.aic is not None else "-",
            _number(row.delta_aic) if row.delta_aic is not None else "-",
            _number(row.weight),
            *(
                "-"
                if (pull := pulls.get(name)) is None or pull.pull is None
                else _number(pull.pull)
                for name in report.shared
            ),
            row.reason or "",
        ]
        lines.append("| " + " | ".join(_cell(cell) for cell in cells) + " |")
    return with_log_markdown("\n".join(lines) + "\n", annotations)
