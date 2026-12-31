"""Declared model-space designs: an undeclared design is refused, every model is a row.

A design is declared before the run: `declare_design` fixes the candidates, the settings and the
criterion in a key, and `run_design` refuses anything that is not a declaration that still
matches its key. Every fit result here comes from `fit_spectrum` through `run_design`; no test
builds a `FitResult` by hand. `ScriptedEngine` shifts the model curve, so that the recomputed
chi-square of an endpoint is a chosen number; `PlantedRssEngine` changes only the ``rss`` the
engine reports, which no criterion reads.
"""

import itertools
import math
import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, cast, override

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.stats import qmc
from tests.batch_fixtures import POINTS, StubEngine, is_drop_one_refit, spectrum, template
from tests.goodness import chi2_of

from spectrafit.errors import SpectraFitError
from spectrafit.fitting import Engine, EngineOutcome, FitData, FitRequest, TrfSettings, Vector
from spectrafit.fitting import design as design_module
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting._shard import Shard, ShardLost, ShardResult, run_shard
from spectrafit.fitting.design import (
    MAX_CANDIDATES,
    METHOD_ID,
    CandidateModel,
    DeclaredDesign,
    DesignError,
    DesignReport,
    DesignRow,
    InformationCriteria,
    ModelSpaceDesign,
    SelectionCriterion,
    declare_design,
    information_criteria,
    run_design,
)
from spectrafit.fitting.doe import MAX_RUNS as DOE_MAX_RUNS
from spectrafit.fitting.doe import (
    DesignPoint,
    ScipyExtraMissingError,
    SobolMultistart,
    StartBox,
    StartFactor,
    enumerate_design,
    enumeration_digest,
    point_starts,
    sobol_points,
    sobol_starts,
)
from spectrafit.fitting.executors import Executor, LocalPoolExecutor, SlurmExecutor
from spectrafit.fitting.run import _tested_components
from spectrafit.fitting.seed import apply_patches
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    OffsetTie,
    ParameterSpec,
    ParamRef,
    free_parameter_names,
    parameter_specs,
    qualified,
)
from spectrafit.project.identities import Digest, RunId, new_run_id

ROOT: Final = Path(__file__).resolve().parents[1]
"""The repository root."""

FIXED_RUN: Final[RunId] = "00000000000000000000000000"
"""Replaces every run id, so that reports of different runs compare equal."""

NAMES: Final = ("bg_only", "one_peak", "two_peaks", "three_peaks", "too_big")
"""The candidates of `five_design`, in declaration order; the last has no degrees of freedom."""

FREE_COUNTS: Final = (1, 4, 7, 10, 43)
"""Free parameters of each of the five candidates."""

TOO_MANY_PEAKS: Final = 14
"""Gaussians of the candidate that has more free parameters than `POINTS` points."""

RSS_ONE_PEAK: Final = 1.0
"""The sum of squares `ScriptedEngine` gives for four free parameters."""

RSS_TWO_PEAKS: Final = 0.8
"""And for seven: a gain between the AICc and the BIC break-even ratios at 41 points."""

RANK_FIRST: Final = 1
"""The rank of the selected row."""


def peaks_model(count: int) -> FitModel:
    """Build a model of ``count`` Gaussians on a constant level.

    Args:
        count (int): Number of Gaussians, at least 1.

    Returns:
        FitModel: ``3 * count + 1`` free parameters, the peaks spread over the axis.
    """
    peaks = tuple(
        GaussianPeak(
            id=f"g{number}",
            amplitude=ParameterSpec(value=1.0, min=0.0),
            center=ParameterSpec(value=-3.0 + 6.0 * number / max(count, 1)),
            sigma=ParameterSpec(value=0.8, min=0.05),
        )
        for number in range(count)
    )
    return FitModel(components=(*peaks, ConstantBackground(id="bg", c=ParameterSpec(value=0.0))))


def candidate(name: str, model: FitModel) -> CandidateModel:
    """Name a model as a candidate.

    Args:
        name (str): The candidate's name.
        model (FitModel): The model.

    Returns:
        CandidateModel: The candidate.
    """
    return CandidateModel(name=name, model=model)


def five_candidates() -> tuple[CandidateModel, ...]:
    """Build the five candidates of `NAMES`.

    Returns:
        tuple[CandidateModel, ...]: A level, one peak, two, three, and a model with more free
            parameters than there are points.
    """
    level = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),))
    return (
        candidate(NAMES[0], level),
        candidate(NAMES[1], template()),
        candidate(NAMES[2], peaks_model(2)),
        candidate(NAMES[3], peaks_model(3)),
        candidate(NAMES[4], peaks_model(TOO_MANY_PEAKS)),
    )


def five_design(criterion: SelectionCriterion = "aic") -> ModelSpaceDesign:
    """Build the design of five candidates.

    Args:
        criterion (SelectionCriterion): The criterion fixed in advance.

    Returns:
        ModelSpaceDesign: The design, named ``five``.
    """
    return ModelSpaceDesign(name="five", candidates=five_candidates(), criterion=criterion)


def unweighted() -> FitData:
    """Build a spectrum without sigma.

    Returns:
        FitData: `POINTS` points; the last candidate has no degrees of freedom on it.
    """
    return spectrum(0, with_sigma=False)


class ScriptedEngine(StubEngine):
    """An engine whose endpoint has a chosen sum of squares for each number of free parameters.

    The fit is still made by `fit_spectrum`, which checks the endpoint. The model curve is shifted
    by a fixed vector, so that the residual at the start values, which the stub returns as the
    endpoint, alternates in sign and has the chosen sum of squares: the recomputed chi-square is
    the scripted one, so the AIC and the BIC can be made to disagree. The drop-one refits
    are not candidate fits and get the stub's own curve.

    Attributes:
        table (Mapping[int, float]): The sum of squares (chi2 with sigma) by number of free
            parameters.
    """

    def __init__(self, table: Mapping[int, float]) -> None:
        """Keep the table.

        Args:
            table (Mapping[int, float]): The sum of squares by number of free parameters.
        """
        super().__init__()
        self.table = table

    @override
    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate as the stub does, shifted to the scripted residual at the start values.

        Args:
            model (FitModel): The model.
            data (FitData): The spectrum.
            values (Mapping[str, float]): Every parameter.

        Returns:
            Vector: The shifted model at ``data.x``.
        """
        curve = super().evaluate(model, data, values)
        if is_drop_one_refit(FitRequest(model=model, data=data)):
            return curve
        start = {name: spec.value for name, spec in parameter_specs(model)}
        used = len(data.x) - len(data.masked)
        size = math.sqrt(self.table[len(free_parameter_names(model))] / used)
        residual = size * np.where(np.arange(len(data.x)) % 2 == 0, 1.0, -1.0)
        if data.sigma is not None:
            residual *= np.asarray(data.sigma)
        shift = np.asarray(data.y) - residual - super().evaluate(model, data, start)
        return np.asarray(curve + shift, dtype=np.float64)


def two_candidate_design(criterion: SelectionCriterion) -> DeclaredDesign:
    """Declare a design of the one-peak and the two-peak model.

    Args:
        criterion (SelectionCriterion): The criterion fixed in advance.

    Returns:
        DeclaredDesign: The declaration.
    """
    design = ModelSpaceDesign(
        name="two",
        candidates=(candidate("one_peak", template()), candidate("two_peaks", peaks_model(2))),
        criterion=criterion,
    )
    return declare_design(design)


def scripted() -> ScriptedEngine:
    """Build the engine that makes the AIC and the BIC disagree.

    Returns:
        ScriptedEngine: Four free parameters give `RSS_ONE_PEAK`, seven give `RSS_TWO_PEAKS`.
    """
    return ScriptedEngine({4: RSS_ONE_PEAK, 7: RSS_TWO_PEAKS})


def without_run_ids(report: DesignReport) -> DesignReport:
    """Replace every run id, so that two runs of one design compare equal.

    Args:
        report (DesignReport): The report.

    Returns:
        DesignReport: The report with `FIXED_RUN` in every row.
    """
    return report.model_copy(
        update={"rows": tuple(row.model_copy(update={"run_id": FIXED_RUN}) for row in report.rows)}
    )


def tampered(report: DesignReport, **update: object) -> DesignReport:
    """Put a change into a report without validation, then read it back through validation.

    Args:
        report (DesignReport): The report.
        **update (object): The fields to replace.

    Returns:
        DesignReport: The revalidated report; raises `ValidationError` if the change is invalid.
    """
    return DesignReport.model_validate(report.model_copy(update=update))


@pytest.fixture(scope="module")
def run_five() -> tuple[DeclaredDesign, DesignReport]:
    """Run the five-candidate design once, inline, on data without sigma.

    Returns:
        tuple[DeclaredDesign, DesignReport]: The declaration and what `run_design` returned.
    """
    declared = declare_design(five_design("aic"))
    return declared, run_design(declared, unweighted())


def test_a_plain_design_is_refused() -> None:
    plain = five_design()
    with pytest.raises(DesignError, match="declared") as raised:
        run_design(cast("DeclaredDesign", plain), unweighted())
    assert isinstance(raised.value, SpectraFitError)
    assert isinstance(raised.value, ValueError)
    assert "Next step" in str(raised.value)


def test_a_swapped_design_is_refused() -> None:
    declared = declare_design(five_design())
    other = ModelSpaceDesign(name="other", candidates=five_candidates()[:2], criterion="aic")
    forged = declared.model_copy(update={"design": other})
    with pytest.raises(DesignError, match="key") as raised:
        run_design(forged, unweighted())
    assert "declare_design" in str(raised.value)


def test_swapped_candidates_are_refused() -> None:
    declared = declare_design(five_design())
    swapped = declared.design.model_copy(update={"candidates": five_candidates()[1:]})
    with pytest.raises(DesignError):
        run_design(declared.model_copy(update={"design": swapped}), unweighted())


def test_a_changed_criterion_is_refused() -> None:
    declared = declare_design(five_design("aic"))
    swapped = declared.design.model_copy(update={"criterion": "bic"})
    with pytest.raises(DesignError):
        run_design(declared.model_copy(update={"design": swapped}), unweighted())


def test_a_constructed_declaration_with_a_foreign_key_is_refused() -> None:
    declared = declare_design(five_design())
    other = declare_design(five_design("bic"))
    forged = DeclaredDesign.model_construct(
        design=declared.design, design_key=other.design_key, declared_run=declared.declared_run
    )
    with pytest.raises(DesignError):
        run_design(forged, unweighted())


def test_a_constructed_declaration_without_fields_is_refused() -> None:
    with pytest.raises(DesignError):
        run_design(DeclaredDesign.model_construct(), unweighted())


def test_an_inner_design_changed_after_the_key_was_made_is_refused_at_declaration() -> None:
    swapped = five_design().model_copy(update={"candidates": ()})
    with pytest.raises(DesignError):
        declare_design(swapped)


class CountingEngine(StubEngine):
    """A stub engine that counts its fits and, apart, the drop-one refits.

    Attributes:
        fits (int): The number of `solve` calls of a candidate's own fit so far.
        refits (int): The number of drop-one refits so far.
    """

    def __init__(self) -> None:
        """Start at zero fits."""
        super().__init__()
        self.fits = 0
        self.refits = 0

    @override
    def solve(self, request: FitRequest) -> EngineOutcome:
        """Count the fit or the refit, then solve as the stub does.

        Args:
            request (FitRequest): Model and data.

        Returns:
            EngineOutcome: The stub's outcome.
        """
        if is_drop_one_refit(request):
            self.refits += 1
        else:
            self.fits += 1
        return super().solve(request)


def _undeclared() -> DeclaredDesign:
    """Pass a plain design where a declaration is expected.

    Returns:
        DeclaredDesign: The plain design, typed as a declaration.
    """
    return cast("DeclaredDesign", five_design())


def _candidates_changed_after_declaration() -> DeclaredDesign:
    """Change the candidates of a declaration after its key was made.

    Returns:
        DeclaredDesign: The declaration with fewer candidates than its key names.
    """
    declared = declare_design(five_design())
    changed = declared.design.model_copy(update={"candidates": five_candidates()[:2]})
    return declared.model_copy(update={"design": changed})


def _criterion_changed_after_declaration() -> DeclaredDesign:
    """Change the criterion of a declaration after its key was made.

    Returns:
        DeclaredDesign: The declaration whose design now selects by BIC, its key by AIC.
    """
    declared = declare_design(five_design("aic"))
    changed = declared.design.model_copy(update={"criterion": "bic"})
    return declared.model_copy(update={"design": changed})


def _foreign_key() -> DeclaredDesign:
    """Put the key of another design on a declaration, without validation.

    Returns:
        DeclaredDesign: The declaration with a key that is not the digest of its design.
    """
    declared = declare_design(five_design())
    other = declare_design(five_design("bic"))
    return DeclaredDesign.model_construct(
        design=declared.design, design_key=other.design_key, declared_run=declared.declared_run
    )


@pytest.mark.parametrize(
    "make",
    [
        _undeclared,
        _candidates_changed_after_declaration,
        _criterion_changed_after_declaration,
        _foreign_key,
    ],
)
def test_a_design_not_declared_before_execution_raises_and_0_fits_run(
    make: Callable[[], DeclaredDesign], monkeypatch: pytest.MonkeyPatch
) -> None:
    """No declaration, or a digest that differs, raises a typed error, 0 fits run.

    The engine counts every fit and the dispatch is spied on; neither is reached.
    """
    dispatched = spy_on_execute(monkeypatch)
    engine = CountingEngine()
    with pytest.raises(DesignError) as raised:
        run_design(make(), unweighted(), engine=engine)
    assert isinstance(raised.value, SpectraFitError)
    assert (engine.fits, engine.refits, dispatched) == (0, 0, [])


def test_the_counting_engine_counts_the_fits_of_a_declared_design(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control of the test above: a declared design runs one fit per candidate, once."""
    dispatched = spy_on_execute(monkeypatch)
    engine = CountingEngine()
    run_design(declare_design(five_design()), unweighted(), engine=engine)
    assert len(dispatched) == 1
    assert engine.fits == len(NAMES) - 1
    fitted = five_candidates()[: len(NAMES) - 1]
    assert engine.refits == sum(len(_tested_components(c.model)) for c in fitted) == 6


def test_a_declaration_is_reread_with_the_same_key_and_run() -> None:
    declared = declare_design(five_design())
    again = DeclaredDesign.model_validate_json(declared.model_dump_json())
    assert again == declared
    assert again.design_key == declared.design_key
    assert again.declared_run == declared.declared_run


def test_a_foreign_key_does_not_read() -> None:
    declared = declare_design(five_design())
    other = declare_design(five_design("bic"))
    with pytest.raises(ValidationError, match="design_key"):
        DeclaredDesign(
            design=declared.design, design_key=other.design_key, declared_run=declared.declared_run
        )


def test_the_key_names_the_design_and_not_the_declaration() -> None:
    first = declare_design(five_design("aic"))
    second = declare_design(five_design("aic"))
    assert first.design_key == second.design_key
    assert first.declared_run != second.declared_run
    assert declare_design(five_design("bic")).design_key != first.design_key
    fewer = ModelSpaceDesign(name="five", candidates=five_candidates()[:4], criterion="aic")
    assert declare_design(fewer).design_key != first.design_key
    renamed = ModelSpaceDesign(name="six", candidates=five_candidates(), criterion="aic")
    assert declare_design(renamed).design_key != first.design_key
    loose = ModelSpaceDesign(
        name="five",
        candidates=five_candidates(),
        criterion="aic",
        settings=TrfSettings(iteration_limit=7),
    )
    assert declare_design(loose).design_key != first.design_key


def test_a_declared_run_is_a_fresh_run_id() -> None:
    declared = declare_design(five_design())
    assert re.fullmatch(r"[0-9A-HJKMNP-TV-Z]{26}", declared.declared_run)
    assert declared.declared_run != new_run_id()


def test_the_model_space_is_bounded_and_named() -> None:
    model = template()
    with pytest.raises(ValidationError):
        ModelSpaceDesign(name="none", candidates=(), criterion="aic")
    many = tuple(candidate(f"m{number}", model) for number in range(MAX_CANDIDATES + 1))
    with pytest.raises(ValidationError):
        ModelSpaceDesign(name="many", candidates=many, criterion="aic")
    ModelSpaceDesign(name="most", candidates=many[:MAX_CANDIDATES], criterion="bic")
    twice = (candidate("same", model), candidate("same", model))
    with pytest.raises(ValidationError, match="same"):
        ModelSpaceDesign(name="twice", candidates=twice, criterion="aic")
    for bad in ("", "1peak", "two peaks", "peak.one", "mü"):
        with pytest.raises(ValidationError):
            CandidateModel(name=bad, model=model)
    with pytest.raises(ValidationError):
        ModelSpaceDesign(name="", candidates=(candidate("a", model),), criterion="aic")
    with pytest.raises(ValidationError, match="criterion"):
        ModelSpaceDesign.model_validate(
            {"name": "x", "candidates": (candidate("a", model),), "criterion": "hq"}
        )


@pytest.mark.parametrize(
    "executor", [LocalPoolExecutor(workers=2), SlurmExecutor(work_dir=".", shards=2)]
)
def test_an_engine_needs_the_inline_executor(executor: Executor) -> None:
    declared = declare_design(five_design())
    with pytest.raises(DesignError, match="engine") as raised:
        run_design(declared, unweighted(), executor=executor, engine=StubEngine())
    assert "Next step" in str(raised.value)


@pytest.mark.parametrize("tau", [0.0, -1.0, math.inf, math.nan])
def test_a_tolerance_must_be_positive_and_finite(tau: float) -> None:
    with pytest.raises(DesignError, match="tau"):
        run_design(declare_design(five_design()), unweighted(), tau=tau)


def test_data_without_unmasked_points_is_refused() -> None:
    nothing = FitData(
        x=(0.0, 1.0),
        y=(math.nan, math.nan),
        sigma=(math.nan, math.nan),
        masked=(0, 1),
        axis_unit="1",
        value_unit="1",
    )
    with pytest.raises(DesignError, match="points"):
        run_design(declare_design(five_design()), nothing)


def test_five_candidates_give_five_rows_in_declaration_order(
    run_five: tuple[DeclaredDesign, DesignReport],
) -> None:
    declared, report = run_five
    assert len(report.rows) == len(declared.design.candidates) == len(NAMES)
    assert tuple(row.name for row in report.rows) == NAMES
    assert report.design_key == declared.design_key
    assert report.criterion == "aic"
    assert len({row.run_id for row in report.rows}) == len(NAMES)


def test_the_failed_row_is_kept_without_criteria_or_rank(
    run_five: tuple[DeclaredDesign, DesignReport],
) -> None:
    _, report = run_five
    failed = report.rows[-1]
    assert failed.status == "failed"
    assert failed.result is None
    assert (failed.aic, failed.bic, failed.rank, failed.selected) == (None, None, None, False)
    assert failed.reason is not None
    assert "Next step" in failed.reason
    assert (failed.n_free, failed.n_points) == (FREE_COUNTS[-1], POINTS)


def test_the_other_rows_carry_their_counts_criteria_and_a_rank(
    run_five: tuple[DeclaredDesign, DesignReport],
) -> None:
    _, report = run_five
    fitted = report.rows[:-1]
    assert tuple(row.n_free for row in fitted) == FREE_COUNTS[:-1]
    for row in fitted:
        assert row.status in {"ok", "warning"}
        assert row.result is not None
        assert row.n_points == POINTS
        rss = chi2_of(row.result.stationarity)
        assert row.aic == pytest.approx(textbook_criterion(rss, POINTS, row.n_free, "aic"))
        assert row.bic == pytest.approx(textbook_criterion(rss, POINTS, row.n_free, "bic"))
    assert sorted(row.rank for row in fitted if row.rank is not None) == [1, 2, 3, 4]


def test_the_selected_row_is_the_lowest_of_the_declared_criterion(
    run_five: tuple[DeclaredDesign, DesignReport],
) -> None:
    _, report = run_five
    ranked = [row for row in report.rows if row.aic is not None]
    best = min(ranked, key=lambda row: row.aic or math.inf)
    assert report.selected == best.name
    assert [row.name for row in report.rows if row.selected] == [best.name]
    assert best.rank == RANK_FIRST


def test_a_weighted_run_uses_chi2_and_a_peak_count_that_fits_the_data() -> None:
    data = spectrum(0)
    design = ModelSpaceDesign(name="weighted", candidates=five_candidates()[:3], criterion="bic")
    report = run_design(declare_design(design), data)
    assert len(report.rows) == len(design.candidates)
    for row in report.rows:
        assert row.result is not None
        chi2 = chi2_of(row.result.stationarity)
        assert row.aic == pytest.approx(chi2 + 2 * row.n_free)
        assert row.bic == pytest.approx(chi2 + row.n_free * math.log(POINTS))


def test_n_free_follows_the_vary_flags_of_the_candidate() -> None:
    fixed = FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=0.5, vary=False)),
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=1.0, min=0.0),
                center=ParameterSpec(value=0.3, vary=False),
                sigma=ParameterSpec(value=1.0, min=0.05),
            ),
        )
    )
    declared = declare_design(
        ModelSpaceDesign(name="fixed", candidates=(candidate("fixed", fixed),), criterion="aic")
    )
    report = run_design(declared, spectrum(0))
    assert report.rows[0].n_free == len(free_parameter_names(fixed)) == 2
    assert report.rows[0].rank == RANK_FIRST


def test_the_declared_criterion_alone_picks_the_model() -> None:
    data = unweighted()
    by_aic = run_design(two_candidate_design("aic"), data, engine=scripted())
    by_bic = run_design(two_candidate_design("bic"), data, engine=scripted())
    assert by_aic.selected == "two_peaks"
    assert by_bic.selected == "one_peak"
    assert [row.rank for row in by_aic.rows] == [2, 1]
    assert [row.rank for row in by_bic.rows] == [1, 2]
    # The same fits, the same numbers: only the criterion that was declared differs.
    assert [(row.aic, row.bic) for row in by_aic.rows] == [
        (row.aic, row.bic) for row in by_bic.rows
    ]
    assert by_aic.design_key != by_bic.design_key


def twelve_candidates() -> tuple[CandidateModel, ...]:
    """Build the twelve candidates of the declared model-space design.

    Returns:
        tuple[CandidateModel, ...]: A level, one to ten Gaussians on a level, and the model with
            more free parameters than `POINTS` points, which fails on data without sigma.
    """
    level = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),))
    peaks = tuple(candidate(f"peaks_{count}", peaks_model(count)) for count in range(2, 11))
    return (
        candidate("level", level),
        candidate("one_peak", template()),
        *peaks,
        candidate("too_big", peaks_model(TOO_MANY_PEAKS)),
    )


TWELVE_RSS: Final = {1: 5.0, 4: RSS_ONE_PEAK, 7: RSS_TWO_PEAKS} | {
    3 * count + 1: RSS_TWO_PEAKS for count in range(3, 11)
}
"""Recomputed RSS by free count: the AICc picks two peaks, the BIC one; more peaks gain nothing."""


def test_a_twelve_model_design_with_one_failed_model_gives_twelve_rows() -> None:
    """12 tried models, 1 of them failing, give 12 report rows.

    The failed model is a row with its status and reason, in its declared place; the other
    eleven are fitted rows.
    """
    candidates = twelve_candidates()
    declared = declare_design(
        ModelSpaceDesign(name="twelve", candidates=candidates, criterion="aic")
    )
    report = run_design(declared, unweighted(), engine=ScriptedEngine(TWELVE_RSS))
    assert len(report.rows) == len(candidates) == 12
    assert [row.name for row in report.rows] == [entry.name for entry in candidates]
    failed = [row for row in report.rows if row.status == "failed"]
    assert [row.name for row in failed] == ["too_big"]
    assert failed[0].reason is not None
    assert failed[0].result is None
    assert all(row.status in {"ok", "warning"} for row in report.rows if row not in failed)
    assert sum(row.result is not None for row in report.rows) == 11


def textbook_criterion(
    rss: float, n_points: int, n_free: int, criterion: SelectionCriterion
) -> float:
    """Recompute an information criterion of a fit without sigma, independently of the package.

    The usual forms of AIC and BIC (Akaike 1974, Schwarz 1978) with the noise scale estimated and
    the constants common to one spectrum dropped: the small-sample AIC (`hand_aicc`) and
    ``BIC = n ln(RSS / n) + k ln n``.

    Args:
        rss (float): The residual sum of squares of the fit.
        n_points (int): Points ``n`` of the spectrum.
        n_free (int): Free parameters ``k`` of the candidate.
        criterion (SelectionCriterion): ``"aic"`` or ``"bic"``.

    Returns:
        float: The criterion.
    """
    if criterion == "aic":
        return hand_aicc(rss, n_points, n_free)
    return n_points * math.log(rss / n_points) + n_free * math.log(n_points)


@pytest.mark.parametrize(("criterion", "other"), [("aic", "bic"), ("bic", "aic")])
def test_the_choice_is_the_declared_criterion_over_all_rows(
    criterion: SelectionCriterion, other: SelectionCriterion
) -> None:
    """The declared criterion chooses over all rows of the 12-model design, one model failing.

    The oracle reads only the scripted RSS, the number of points of the data and the free
    parameters of the candidate, never the row's criterion or rank; the failed row has no fit
    and so no criterion, and the argmin runs over the other eleven. The two criteria pick
    different models here, so ranking by the undeclared one fails the test.
    """
    data = unweighted()
    candidates = twelve_candidates()
    declared = declare_design(
        ModelSpaceDesign(name="twelve", candidates=candidates, criterion=criterion)
    )
    swapped = ModelSpaceDesign(name="twelve", candidates=candidates, criterion=other)
    assert declared.design_key != declare_design(swapped).design_key
    report = run_design(declared, data, engine=ScriptedEngine(TWELVE_RSS))
    assert len(report.rows) == len(candidates) == 12
    assert [row.status for row in report.rows].count("failed") == 1
    oracle: dict[SelectionCriterion, dict[str, float]] = {"aic": {}, "bic": {}}
    for row, entry in zip(report.rows, candidates, strict=True):
        n_free = len(free_parameter_names(entry.model))
        assert (row.n_free, row.n_points) == (n_free, len(data.x))
        if row.result is None:
            continue
        for name, values in oracle.items():
            values[row.name] = textbook_criterion(TWELVE_RSS[n_free], len(data.x), n_free, name)
    assert len(oracle[criterion]) == 11
    picks = {name: min(values, key=values.__getitem__) for name, values in oracle.items()}
    assert picks[criterion] != picks[other]
    best = sorted(oracle[criterion].values())
    assert best[0] < best[1]
    assert report.selected == picks[criterion]
    ranked = sorted(oracle[criterion], key=oracle[criterion].__getitem__)
    ranks = {row.name: row.rank for row in report.rows if row.rank is not None}
    assert sorted(ranks, key=ranks.__getitem__) == ranked
    with pytest.raises(ValidationError, match="criterion"):
        tampered(report, criterion=other)


def test_ties_are_ranked_in_declaration_order() -> None:
    engine = ScriptedEngine({4: RSS_ONE_PEAK, 7: RSS_ONE_PEAK})
    design = ModelSpaceDesign(
        name="tie",
        candidates=(
            candidate("first", template()),
            candidate("second", template()),
            candidate("third", template()),
        ),
        criterion="aic",
    )
    report = run_design(declare_design(design), unweighted(), engine=engine)
    assert [row.rank for row in report.rows] == [1, 2, 3]
    assert report.selected == "first"


def test_an_exactly_zero_rss_without_sigma_is_not_ranked() -> None:
    engine = ScriptedEngine({4: 0.0, 7: RSS_TWO_PEAKS})
    report = run_design(two_candidate_design("aic"), unweighted(), engine=engine)
    zero, other = report.rows
    assert zero.status == "warning"
    assert zero.reason is not None
    assert "zero" in zero.reason
    assert zero.result is not None
    assert (zero.aic, zero.bic, zero.rank, zero.selected) == (None, None, None, False)
    assert (other.rank, other.selected, report.selected) == (1, True, "two_peaks")


def test_a_row_without_criteria_cannot_carry_a_rank() -> None:
    engine = ScriptedEngine({4: 0.0, 7: RSS_TWO_PEAKS})
    zero = run_design(two_candidate_design("aic"), unweighted(), engine=engine).rows[0]
    with pytest.raises(ValidationError, match="rank"):
        DesignRow.model_validate(zero.model_copy(update={"rank": 1}))


def test_when_no_row_has_a_criterion_nothing_is_selected() -> None:
    engine = ScriptedEngine({4: 0.0, 7: 0.0})
    report = run_design(two_candidate_design("bic"), unweighted(), engine=engine)
    assert len(report.rows) == 2
    assert report.selected is None
    assert all(row.rank is None and not row.selected for row in report.rows)


def test_a_zero_chi2_with_sigma_is_still_ranked() -> None:
    engine = ScriptedEngine({4: 0.0, 7: RSS_TWO_PEAKS})
    report = run_design(two_candidate_design("aic"), spectrum(0), engine=engine)
    assert report.rows[0].aic == pytest.approx(2 * 4)
    assert report.selected == "one_peak"


def test_information_criteria_closed_forms() -> None:
    n, k = 41, 4
    weighted = information_criteria(3.5, n, k, weighted=True)
    assert weighted.aic == pytest.approx(3.5 + 2 * k)
    assert weighted.bic == pytest.approx(3.5 + k * math.log(n))
    plain = information_criteria(0.8, n, k, weighted=False)
    assert plain.aic == pytest.approx(n * math.log(0.8 / n) + 10 + 60 / 35)
    assert (weighted.aic_form, plain.aic_form) == ("aic", "aicc")
    assert plain.bic == pytest.approx(n * math.log(0.8 / n) + k * math.log(n))
    assert isinstance(plain, InformationCriteria)
    assert information_criteria(2.0, 10, 0, weighted=True) == InformationCriteria(
        aic=2.0, aic_form="aic", bic=2.0
    )


def test_the_design_names_its_method_id() -> None:
    assert METHOD_ID == "information-criteria-aic-bic"


@pytest.mark.parametrize("rss", [0.0, -1.0, math.nan, math.inf])
def test_an_undefined_unweighted_criterion_is_refused(rss: float) -> None:
    with pytest.raises(DesignError, match="RSS") as raised:
        information_criteria(rss, 10, 2, weighted=False)
    assert "Next step" in str(raised.value)


@pytest.mark.parametrize("chi2", [-1.0, math.nan, math.inf])
def test_an_undefined_weighted_criterion_is_refused(chi2: float) -> None:
    with pytest.raises(DesignError, match="chi2"):
        information_criteria(chi2, 10, 2, weighted=True)


@pytest.mark.parametrize(("n_points", "n_free"), [(0, 1), (-3, 1), (5, -1)])
def test_counts_must_be_in_range(n_points: int, n_free: int) -> None:
    with pytest.raises(DesignError, match="count"):
        information_criteria(1.0, n_points, n_free, weighted=True)


@given(
    value=st.floats(min_value=1e-12, max_value=1e9),
    n_points=st.integers(min_value=1, max_value=10_000),
    n_free=st.integers(min_value=0, max_value=200),
    weighted=st.booleans(),
)
def test_bic_minus_aic_is_the_difference_of_the_penalties(
    value: float, n_points: int, n_free: int, *, weighted: bool
) -> None:
    got = information_criteria(value, n_points, n_free, weighted=weighted)
    if got.aic is None:
        assert not weighted
        assert n_points < n_free + 3
        return
    counted = n_free + 1
    charged = (
        2 * n_free
        if weighted
        else 2 * counted + 2 * counted * (counted + 1) / (n_points - counted - 1)
    )
    assert got.bic - got.aic == pytest.approx(n_free * math.log(n_points) - charged, abs=1e-6)


@given(
    value=st.floats(min_value=1e-9, max_value=1e6),
    n_points=st.integers(min_value=2, max_value=1000),
    n_free=st.integers(min_value=0, max_value=50),
)
def test_a_larger_model_with_the_same_fit_never_scores_better(
    value: float, n_points: int, n_free: int
) -> None:
    small = information_criteria(value, n_points, n_free, weighted=True)
    large = information_criteria(value, n_points, n_free + 1, weighted=True)
    assert small.aic is not None
    assert large.aic is not None
    assert large.aic > small.aic
    assert large.bic > small.bic


def test_a_local_pool_gives_the_same_report_as_inline(
    run_five: tuple[DeclaredDesign, DesignReport],
) -> None:
    declared, inline = run_five
    pooled = run_design(declared, unweighted(), executor=LocalPoolExecutor(workers=2))
    assert len(pooled.rows) == len(NAMES)
    assert {row.run_id for row in pooled.rows}.isdisjoint({row.run_id for row in inline.rows})
    assert without_run_ids(pooled) == without_run_ids(inline)


type Dispatch = tuple[ShardResult | ShardLost, ...]
"""What `execute` returns: one answer per shard."""

type Answer = Callable[[Sequence[Shard]], Dispatch]
"""How a replaced `execute` answers for the shards it is given."""


def replace_execute(monkeypatch: pytest.MonkeyPatch, answer: Answer) -> None:
    """Replace the one dispatch call of `run_design` by a function of the shards alone.

    Args:
        monkeypatch (pytest.MonkeyPatch): The test's monkeypatch.
        answer (Answer): What to return for the shards.
    """

    def fake(
        shards: Sequence[Shard],
        _executor: Executor,
        *,
        engine: Engine | None,  # noqa: ARG001  # the signature of execute
        batch_key: Digest | None = None,  # noqa: ARG001  # the signature of execute
    ) -> Dispatch:
        return answer(shards)

    monkeypatch.setattr(design_module, "execute", fake)


def spy_on_execute(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Sequence[Shard], Digest | None]]:
    """Record the shards and the batch key of every dispatch, and run them for real.

    Args:
        monkeypatch (pytest.MonkeyPatch): The test's monkeypatch.

    Returns:
        list[tuple[Sequence[Shard], Digest | None]]: One entry per dispatch, filled as it runs.
    """
    seen: list[tuple[Sequence[Shard], Digest | None]] = []
    real = design_module.execute

    def spy(
        shards: Sequence[Shard],
        executor: Executor,
        *,
        engine: Engine | None,
        batch_key: Digest | None = None,
    ) -> Dispatch:
        seen.append((shards, batch_key))
        return real(shards, executor, engine=engine, batch_key=batch_key)

    monkeypatch.setattr(design_module, "execute", spy)
    return seen


def test_the_run_is_dispatched_once_with_a_key_of_design_and_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = spy_on_execute(monkeypatch)
    declared = declare_design(five_design())
    run_design(declared, unweighted())
    run_design(declared, spectrum(1, with_sigma=False))
    (first_shards, first_key), (second_shards, second_key) = seen
    assert len(first_shards) == len(second_shards) == 1
    assert len(first_shards[0].items) == len(NAMES)
    assert first_key is not None
    assert first_key.startswith("sha256:")
    assert first_key != declared.design_key
    assert first_key != second_key


def test_the_master_shard_holds_every_model_once_and_every_item_its_own_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = spy_on_execute(monkeypatch)
    declared = declare_design(five_design("bic"))
    run_design(declared, unweighted(), tau=1.5)
    ((shards, _),) = seen
    (shard,) = shards
    assert shard.models == tuple(c.model for c in declared.design.candidates)
    assert [(item.index, item.model_index, item.label) for item in shard.items] == [
        (number, number, name) for number, name in enumerate(NAMES)
    ]
    assert (shard.seed_policy, shard.halt_on_error, shard.tau) == ("template", False, 1.5)
    assert shard.settings == declared.design.settings


def test_a_lost_shard_leaves_one_row_per_model(monkeypatch: pytest.MonkeyPatch) -> None:
    replace_execute(
        monkeypatch,
        lambda shards: tuple(ShardLost(reason="worker exited with code 9") for _ in shards),
    )
    report = run_design(declare_design(five_design()), unweighted())
    assert tuple(row.name for row in report.rows) == NAMES
    assert {row.status for row in report.rows} == {"lost"}
    assert all(row.reason == "worker exited with code 9" for row in report.rows)
    assert all(row.result is None and row.rank is None for row in report.rows)
    assert report.selected is None


def test_a_shard_that_answers_for_other_items_is_lost(monkeypatch: pytest.MonkeyPatch) -> None:
    def crossed(shards: Sequence[Shard]) -> Dispatch:
        done = tuple(run_shard(shard, engine=None) for shard in shards)
        return tuple(ShardResult(rows=tuple(reversed(answer.rows))) for answer in done)

    replace_execute(monkeypatch, crossed)
    report = run_design(declare_design(five_design()), unweighted())
    assert len(report.rows) == len(NAMES)
    assert {row.status for row in report.rows} == {"lost"}
    assert all(row.reason is not None and "other items" in row.reason for row in report.rows)


def test_a_wrong_number_of_answers_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    replace_execute(monkeypatch, lambda _shards: ())
    with pytest.raises(DesignError, match="results"):
        run_design(declare_design(five_design()), unweighted())


def test_a_report_is_reread_equal(run_five: tuple[DeclaredDesign, DesignReport]) -> None:
    _, report = run_five
    assert DesignReport.model_validate_json(report.model_dump_json()) == report
    row = report.rows[1]
    assert DesignRow.model_validate_json(row.model_dump_json()) == row


def test_a_report_with_a_swapped_rank_does_not_validate(
    run_five: tuple[DeclaredDesign, DesignReport],
) -> None:
    _, report = run_five
    first = next(row for row in report.rows if row.rank == 1)
    second = next(row for row in report.rows if row.rank == 2)
    rows = tuple(
        row.model_copy(update={"rank": 2, "selected": False})
        if row.name == first.name
        else row.model_copy(update={"rank": 1, "selected": True})
        if row.name == second.name
        else row
        for row in report.rows
    )
    with pytest.raises(ValidationError, match="rank"):
        tampered(report, rows=rows, selected=second.name)


def test_a_report_must_name_the_row_that_is_selected(
    run_five: tuple[DeclaredDesign, DesignReport],
) -> None:
    _, report = run_five
    with pytest.raises(ValidationError, match="selected"):
        tampered(report, selected=report.rows[-1].name)
    with pytest.raises(ValidationError, match="selected"):
        tampered(report, selected=None)


def test_a_report_must_hold_one_row_per_candidate_in_declaration_order(
    run_five: tuple[DeclaredDesign, DesignReport],
) -> None:
    _, report = run_five
    with pytest.raises(ValidationError, match="one per candidate"):
        tampered(report, rows=report.rows[:-1])
    with pytest.raises(ValidationError, match="one per candidate"):
        tampered(report, rows=report.rows[1:])
    with pytest.raises(ValidationError, match="one per candidate"):
        tampered(report, rows=(*report.rows[:2][::-1], *report.rows[2:]))
    repeated = report.rows[0].model_copy(update={"run_id": new_run_id()})
    with pytest.raises(ValidationError, match="one per candidate"):
        tampered(report, rows=(*report.rows, repeated))


def test_a_report_keeps_the_key_and_the_criterion_of_its_design(
    run_five: tuple[DeclaredDesign, DesignReport],
) -> None:
    declared, report = run_five
    assert report.design == declared.design
    other = declare_design(five_design("bic"))
    with pytest.raises(ValidationError, match="criterion"):
        tampered(report, criterion="bic")
    with pytest.raises(ValidationError, match="design_key"):
        tampered(report, design_key=other.design_key)


def test_a_report_may_not_repeat_a_run_id(run_five: tuple[DeclaredDesign, DesignReport]) -> None:
    _, report = run_five
    rows = tuple(row.model_copy(update={"run_id": FIXED_RUN}) for row in report.rows)
    with pytest.raises(ValidationError, match="run id"):
        tampered(report, rows=rows)


def test_a_report_has_at_least_one_row(run_five: tuple[DeclaredDesign, DesignReport]) -> None:
    _, report = run_five
    with pytest.raises(ValidationError):
        tampered(report, rows=(), selected=None)


def test_a_row_that_failed_has_no_criteria(run_five: tuple[DeclaredDesign, DesignReport]) -> None:
    _, report = run_five
    failed = report.rows[-1]
    for update in (
        {"aic": 1.0},
        {"aic_form": "aic"},
        {"bic": 1.0},
        {"rank": 5},
        {"selected": True},
    ):
        with pytest.raises(ValidationError):
            DesignRow.model_validate(failed.model_copy(update=update))


def test_a_row_with_a_wrong_criterion_does_not_validate(
    run_five: tuple[DeclaredDesign, DesignReport],
) -> None:
    _, report = run_five
    row = report.rows[1]
    assert row.aic is not None
    for update in ({"aic": row.aic + 1.0}, {"n_free": row.n_free + 1}, {"n_points": POINTS + 1}):
        with pytest.raises(ValidationError):
            DesignRow.model_validate(row.model_copy(update=update))


def test_a_row_is_selected_only_at_rank_one_and_is_ranked_only_with_a_criterion(
    run_five: tuple[DeclaredDesign, DesignReport],
) -> None:
    _, report = run_five
    row = next(row for row in report.rows if row.rank == 2)
    for update in ({"selected": True}, {"aic": None}, {"bic": None}):
        with pytest.raises(ValidationError):
            DesignRow.model_validate(row.model_copy(update=update))
    dropped = tuple(
        item.model_copy(update={"rank": None}) if item.name == row.name else item
        for item in report.rows
    )
    with pytest.raises(ValidationError, match="rank"):
        tampered(report, rows=dropped)


def test_a_row_status_must_match_its_result_and_reason(
    run_five: tuple[DeclaredDesign, DesignReport],
) -> None:
    _, report = run_five
    failed, fitted = report.rows[-1], report.rows[1]
    with pytest.raises(ValidationError):
        DesignRow.model_validate(failed.model_copy(update={"status": "ok", "reason": None}))
    with pytest.raises(ValidationError):
        DesignRow.model_validate(fitted.model_copy(update={"status": "failed"}))


def hand_aicc(rss: float, n_points: int, n_free: int) -> float:
    """Compute AICc with NumPy, independently of the package.

    ``n ln(RSS / n) + 2 K + 2 K (K + 1) / (n - K - 1)`` with ``K = k + 1``.

    Args:
        rss (float): The residual sum of squares.
        n_points (int): Unmasked points ``n``.
        n_free (int): Free parameters ``k``, without the noise variance.

    Returns:
        float: AICc.
    """
    n, counted = np.float64(n_points), np.float64(n_free) + 1
    fit = n * np.log(np.float64(rss) / n)
    return float(fit + 2 * counted + 2 * counted * (counted + 1) / (n - counted - 1))


def short_spectrum(used: int, *, with_sigma: bool) -> FitData:
    """Cut `spectrum` to ``used`` unmasked points around the peak, plus two masked points.

    Args:
        used (int): The number of unmasked points.
        with_sigma (bool): Keep sigma.

    Returns:
        FitData: ``used + 2`` points, the first and the last of them masked.
    """
    full = spectrum(0, with_sigma=with_sigma)
    start = (POINTS - used) // 2 - 1
    cut = slice(start, start + used + 2)
    return FitData(
        x=full.x[cut],
        y=full.y[cut],
        sigma=None if full.sigma is None else full.sigma[cut],
        masked=(0, used + 1),
        axis_unit="1",
        value_unit="1",
    )


def doublet(*, tied: bool) -> FitModel:
    """Build two Gaussians on a fixed level; tying the second centre removes one free parameter.

    Args:
        tied (bool): Tie the second centre to the first; otherwise it is free.

    Returns:
        FitModel: Six free parameters, or five when tied; the level is fixed.
    """
    first, second = (
        GaussianPeak(
            id=name,
            amplitude=ParameterSpec(value=1.0, min=0.0),
            center=ParameterSpec(value=center, vary=vary),
            sigma=ParameterSpec(value=0.8, min=0.05),
        )
        for name, center, vary in (("a", -0.5, True), ("b", 0.5, not tied))
    )
    tie = OffsetTie(
        target=ParamRef(kind="gaussian", id="b", param="center"),
        source=ParamRef(kind="gaussian", id="a", param="center"),
        delta=1.0,
    )
    level = ConstantBackground(id="bg", c=ParameterSpec(value=0.5, vary=False))
    return FitModel(components=(first, second, level), ties=(tie,) if tied else ())


def test_aicc_is_the_criterion_without_a_sigma_and_aic_with_one() -> None:
    """AICc ranks without a sigma and AIC with one, on fits of spectrafit-core.

    Seven points and the four parameters of `template` leave ``n - K - 1 = 1``, the fewest AICc
    takes; a free doublet (``k = 6``) leaves -1, a tied one (``k = 5``) 0. Without sigma the
    template has AICc equal to the NumPy value to 1e-12 relative and is the only one ranked by
    AIC; the doublets say why, and keep the BIC that ranks them when BIC is declared. With sigma
    all three have ``chi2 + 2 k`` and a rank. The fixed level and the tied centre do not count.
    """
    candidates = (
        candidate("template", template()),
        candidate("tied", doublet(tied=True)),
        candidate("free", doublet(tied=False)),
    )
    counts = (4, 5, 6)
    n = 7

    def run(criterion: SelectionCriterion, data: FitData) -> DesignReport:
        design = ModelSpaceDesign(name="aicc", candidates=candidates, criterion=criterion)
        return run_design(declare_design(design), data)

    bare = run("aic", short_spectrum(n, with_sigma=False))
    assert tuple((row.n_points, row.n_free) for row in bare.rows) == tuple((n, k) for k in counts)
    chi2 = [chi2_of(row.result.stationarity) for row in bare.rows if row.result is not None]
    assert len(chi2) == len(candidates)
    assert bare.rows[0].aic == pytest.approx(hand_aicc(chi2[0], n, 4), rel=1e-12, abs=0.0)
    assert [row.aic_form for row in bare.rows] == ["aicc", None, None]
    assert [row.rank for row in bare.rows] == [1, None, None]
    for row, value, k, spare in zip(bare.rows[1:], chi2[1:], counts[1:], (0, -1), strict=True):
        assert row.aic is None
        assert row.status == "warning"
        assert row.reason is not None
        assert f"n - K - 1 = {spare} with n = {n} points and K = {k + 1}" in row.reason
        assert row.bic == pytest.approx(n * np.log(value / n) + k * np.log(n), rel=1e-12)

    by_bic = run("bic", short_spectrum(n, with_sigma=False))
    assert [row.bic for row in by_bic.rows] == [row.bic for row in bare.rows]
    assert sorted(row.rank or 0 for row in by_bic.rows) == [1, 2, 3]

    weighted = run("aic", short_spectrum(n, with_sigma=True))
    assert [row.aic_form for row in weighted.rows] == ["aic"] * 3
    assert sorted(row.rank or 0 for row in weighted.rows) == [1, 2, 3]
    for row, k in zip(weighted.rows, counts, strict=True):
        assert row.result is not None
        assert row.aic == pytest.approx(
            chi2_of(row.result.stationarity) + 2 * k, rel=1e-12, abs=0.0
        )


@pytest.mark.parametrize(
    ("with_sigma", "zero", "spare", "form", "has_bic", "word"),
    [
        (True, False, 1, "aic", True, None),
        (True, False, 0, "aic", True, None),
        (True, True, 1, "aic", True, None),
        (True, True, 0, "aic", True, None),
        (False, False, 2, "aicc", True, None),
        (False, False, 1, "aicc", True, None),
        (False, False, 0, None, True, "too few points"),
        (False, True, 1, None, False, "zero"),
        (False, True, 0, None, False, "zero"),
    ],
)
def test_aicc_decision_table(  # noqa: PLR0913, PLR0917  # one argument per column of the table
    with_sigma: bool,  # noqa: FBT001  # parametrised flag
    zero: bool,  # noqa: FBT001  # parametrised flag
    spare: int,
    form: str | None,
    has_bic: bool,  # noqa: FBT001  # parametrised flag
    word: str | None,
) -> None:
    """Which criteria a fitted candidate has.

    =====  =========  =============  ============  =============================
    sigma  RSS zero   n - K - 1      AIC           BIC and reason
    =====  =========  =============  ============  =============================
    yes    any        any            chi2 + 2 k    BIC, no criterion reason
    no     no         1 or more      AICc          BIC, no criterion reason
    no     no         below 1        none          BIC, "too few points"
    no     yes        any            none          no BIC, "zero"
    =====  =========  =============  ============  =============================
    """
    data = short_spectrum(6 + spare, with_sigma=with_sigma)
    design = ModelSpaceDesign(
        name="table", candidates=(candidate("one_peak", template()),), criterion="aic"
    )
    engine = ScriptedEngine({4: 0.0 if zero else RSS_ONE_PEAK})
    (row,) = run_design(declare_design(design), data, engine=engine).rows
    assert row.result is not None
    assert row.n_points - (row.n_free + 1) - 1 == spare
    assert (row.aic_form, row.aic is not None, row.rank) == (
        form,
        form is not None,
        None if form is None else 1,
    )
    assert (row.bic is not None) is has_bic
    for text in ("too few points", "zero"):
        assert (text in (row.reason or "")) is (text == word)


def test_aicc_corrects_the_choice_the_plain_aic_would_make() -> None:
    """A gain of 18 % for three more parameters on 41 points: AIC takes it, AICc does not.

    ``41 ln 0.82 = -8.14``; the AIC charges 6 more, AICc ``20.5 - 11.71 = 8.79`` more.
    """
    engine = ScriptedEngine({4: 1.0, 7: 0.82})
    design = two_candidate_design("aic")
    assert POINTS * math.log(0.82) + 2 * 3 < 0
    assert hand_aicc(0.82, POINTS, 7) > hand_aicc(1.0, POINTS, 4)
    assert run_design(design, unweighted(), engine=engine).selected == "one_peak"
    assert run_design(design, spectrum(0), engine=ScriptedEngine({4: 9.0, 7: 0.0})).selected == (
        "two_peaks"
    )


@given(
    rss=st.floats(min_value=1e-9, max_value=1e9),
    n_points=st.integers(min_value=1, max_value=400),
    n_free=st.integers(min_value=0, max_value=60),
)
def test_aicc_is_defined_exactly_from_one_spare_point(
    rss: float, n_points: int, n_free: int
) -> None:
    got = information_criteria(rss, n_points, n_free, weighted=False)
    if n_points < n_free + 3:
        assert (got.aic, got.aic_form) == (None, None)
        assert got.aic_reason is not None
        return
    assert (got.aic_form, got.aic_reason) == ("aicc", None)
    scale = n_points * abs(math.log(rss / n_points)) + 1.0
    assert got.aic == pytest.approx(hand_aicc(rss, n_points, n_free), rel=1e-12, abs=1e-12 * scale)


def test_aicc_fields_must_agree() -> None:
    """A value needs its form and no reason; a missing value needs a reason and no form."""
    InformationCriteria(aic=1.0, aic_form="aicc", bic=1.0)
    InformationCriteria(aic=None, aic_form=None, aic_reason="few", bic=1.0)
    for aic, form, reason in (
        (1.0, None, None),
        (1.0, "aic", "few"),
        (None, "aicc", "few"),
        (None, None, None),
    ):
        with pytest.raises(ValidationError, match="reason"):
            InformationCriteria.model_validate(
                {"aic": aic, "aic_form": form, "aic_reason": reason, "bic": 1.0}
            )


def test_aicc_row_keeps_its_form_and_its_reason() -> None:
    """A row whose form is renamed, or whose reason for a missing AIC is dropped, is refused."""
    engine = ScriptedEngine({1: 5.0, 4: RSS_ONE_PEAK})
    design = ModelSpaceDesign(name="few", candidates=five_candidates()[:2], criterion="aic")
    data = short_spectrum(6, with_sigma=False)
    ranked, missing = run_design(declare_design(design), data, engine=engine).rows
    assert (ranked.aic_form, missing.aic_form) == ("aicc", None)
    assert DesignRow.model_validate_json(missing.model_dump_json()) == missing
    for row, update in (
        (ranked, {"aic_form": "aic"}),
        (ranked, {"aic_form": None}),
        (missing, {"aic_form": "aicc"}),
        (missing, {"status": "ok", "reason": None}),
        (missing, {"reason": "something else"}),
    ):
        with pytest.raises(ValidationError):
            DesignRow.model_validate(row.model_copy(update=update))


class PlantedRssEngine(CoreEngine):
    """Spectrafit-core, except that it reports a wrong ``rss``.

    Attributes:
        planted (Mapping[int, float]): The wrong RSS by number of free parameters.
    """

    def __init__(self, planted: Mapping[int, float]) -> None:
        """Keep the wrong values.

        Args:
            planted (Mapping[int, float]): The wrong RSS by number of free parameters.
        """
        super().__init__()
        self.planted = planted

    @override
    def solve(self, request: FitRequest) -> EngineOutcome:
        """Solve with a spectrafit-core engine of its own, then replace the reported sum of squares.

        Args:
            request (FitRequest): Model and data.

        Returns:
            EngineOutcome: Core's outcome with the planted ``rss``.
        """
        outcome = CoreEngine().solve(request)
        free = sum(parameter.vary for parameter in outcome.parameters)
        return outcome.model_copy(update={"rss": self.planted.get(free, outcome.rss)})


class UndefinedEndpointEngine(PlantedRssEngine):
    """An engine that solves, then has no finite model value for the two-peak candidate.

    The solve succeeds and reports a planted ``rss``; only the stationarity check, which
    evaluates the model at that endpoint, cannot run.
    """

    @override
    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate with spectrafit-core, or return NaN for a model of seven free parameters.

        Args:
            model (FitModel): The model.
            data (FitData): The abscissa.
            values (Mapping[str, float]): Every parameter.

        Returns:
            Vector: The model at ``data.x``, or NaN at every point.
        """
        curve = super().evaluate(model, data, values)
        return np.full_like(curve, np.nan) if len(free_parameter_names(model)) == 7 else curve


def numpy_chi2(row: DesignRow) -> float:
    """Recompute the sum of squares of a row with NumPy, from its parameters and data alone.

    Args:
        row (DesignRow): A fitted row of Gaussians on a level.

    Returns:
        float: ``sum(((y - f) / sigma)**2)``, or without sigma the plain sum.
    """
    assert row.result is not None
    data = row.result.request.data
    values = {p.name: p.value for p in row.result.outcome.parameters}
    x = np.asarray(data.x)
    curve = np.zeros_like(x)
    for part in row.result.request.model.components:
        if isinstance(part, GaussianPeak):
            t = (x - values[qualified(part, "center")]) / values[qualified(part, "sigma")]
            curve += values[qualified(part, "amplitude")] * np.exp(-0.5 * t**2)
        else:
            curve += values[qualified(part, "c")]
    residual = np.asarray(data.y) - curve
    return float(np.sum((residual / (1.0 if data.sigma is None else np.asarray(data.sigma))) ** 2))


@pytest.mark.parametrize("with_sigma", [True, False])
@pytest.mark.parametrize("criterion", ["aic", "bic"])
def test_the_ranking_reads_the_recomputed_chi_square(
    criterion: SelectionCriterion,
    with_sigma: bool,  # noqa: FBT001  # parametrised flag
) -> None:
    """A wrong ``rss`` changes nothing, and a candidate that cannot be checked gets no rank.

    The planted values would put the level first and the true model last. The criteria are
    compared with those of the honest engine, exactly, and with NumPy on the residuals of the
    reported parameters. With the third engine the two-peak candidate has no finite model value,
    so its stationarity check cannot run: it keeps its row, unranked, with the reason.
    """
    data = spectrum(0, with_sigma=with_sigma)
    design = ModelSpaceDesign(name="rss", candidates=five_candidates()[:3], criterion=criterion)
    declared = declare_design(design)
    planted = {1: 1e-6, 4: 1e6, 7: 1.0}
    honest = run_design(declared, data, engine=CoreEngine())
    wrong = run_design(declared, data, engine=PlantedRssEngine(planted))

    def ranking(report: DesignReport) -> list[tuple[float | None, float | None, int | None]]:
        return [(row.aic, row.bic, row.rank) for row in report.rows]

    assert [row.result.outcome.rss for row in wrong.rows if row.result] == list(planted.values())
    assert ranking(wrong) == ranking(honest)
    assert wrong.selected == honest.selected != "bg_only"
    for row, k in zip(wrong.rows, (1, 4, 7), strict=True):
        chi2 = numpy_chi2(row)
        fit = chi2 if with_sigma else POINTS * np.log(chi2 / POINTS)
        aic = chi2 + 2 * k if with_sigma else hand_aicc(chi2, POINTS, k)
        assert row.aic == pytest.approx(aic, rel=1e-9)
        assert row.bic == pytest.approx(fit + k * np.log(POINTS), rel=1e-9)
    assert sorted(row.rank or 0 for row in wrong.rows) == [1, 2, 3]

    unchecked = run_design(declared, data, engine=UndefinedEndpointEngine(planted))
    assert ranking(unchecked)[2] == (None, None, None)
    assert not unchecked.rows[2].selected
    assert "stationarity check cannot run" in (unchecked.rows[2].reason or "")
    assert [row[:2] for row in ranking(unchecked)[:2]] == [row[:2] for row in ranking(honest)[:2]]
    assert sorted(row.rank or 0 for row in unchecked.rows) == [0, 1, 2]


@pytest.mark.parametrize("rss", [0.0, 1e300])
def test_the_recomputed_chi_square_decides_what_is_zero(rss: float) -> None:
    """An engine ``rss`` of zero or a huge one neither unranks a fit nor changes its criteria."""
    design = two_candidate_design("aic")
    honest = run_design(design, unweighted(), engine=CoreEngine())
    wrong = run_design(design, unweighted(), engine=PlantedRssEngine({4: rss, 7: rss}))
    assert [(row.aic, row.bic, row.rank) for row in wrong.rows] == [
        (row.aic, row.bic, row.rank) for row in honest.rows
    ]
    assert all(row.rank is not None for row in wrong.rows)


def test_a_row_takes_no_recomputed_criteria_from_a_fit_without_a_check() -> None:
    """A fit whose stationarity block was removed is refused, so it cannot be ranked."""
    row = run_design(two_candidate_design("aic"), unweighted(), engine=CoreEngine()).rows[0]
    assert row.result is not None
    stripped = row.result.model_copy(update={"stationarity": None})
    with pytest.raises(ValidationError, match="stationarity"):
        DesignRow.model_validate(row.model_copy(update={"result": stripped}))


ENUMERATE_LEVELS: Final = ((0.5, 1.0, 2.0), (10.0, 20.0), (-1.0, 0.0, 1.0, 3.0))
"""Levels of the three start factors of the enumeration: 3 * 2 * 4 = 24 runs."""

ENUMERATE_SCRIPT: Final = """
import sys
from spectrafit.fitting.doe import StartFactor, enumerate_design, enumeration_digest
factors = (
    StartFactor(component="g", parameter="amplitude", levels=(0.5, 1.0, 2.0)),
    StartFactor(component="g", parameter="center", levels=(10.0, 20.0)),
    StartFactor(component="bg", parameter="c", levels=(-1.0, 0.0, 1.0, 3.0)),
)
sys.stdout.write(enumeration_digest(enumerate_design(factors)))
"""
"""Prints the digest of the enumeration; run in a fresh process per hash seed.

The child runs with ``-s -P`` (no user site, no script directory on the path), not ``-I``:
``-I`` implies ``-E``, which would ignore the ``PYTHONHASHSEED`` the test sets."""


def test_enumerate_yields_the_product_once_in_a_fixed_order() -> None:
    names = (("g", "amplitude"), ("g", "center"), ("bg", "c"))
    factors = tuple(
        StartFactor(component=c, parameter=p, levels=levels)
        for (c, p), levels in zip(names, ENUMERATE_LEVELS, strict=True)
    )
    points = enumerate_design(factors)
    expected = list(itertools.product(*ENUMERATE_LEVELS))
    assert len(points) == math.prod(len(levels) for levels in ENUMERATE_LEVELS) == 24
    assert [tuple(level.value for level in point.levels) for point in points] == expected
    assert [point.index for point in points] == list(range(24))
    digests = {
        subprocess.run(  # noqa: S603  # fixed argv: this interpreter and a literal script
            [sys.executable, "-s", "-P", "-c", ENUMERATE_SCRIPT],
            check=True,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONHASHSEED": str(hash_seed)},
        ).stdout
        for hash_seed in (1, 2)
    }
    assert digests == {enumeration_digest(points)}


def test_a_factor_refuses_repeated_or_non_finite_levels() -> None:
    for levels in ((1.0, 1.0), (1.0, math.nan), (), (True, 2.0)):
        with pytest.raises(ValidationError):
            StartFactor(component="g", parameter="center", levels=levels)


SOBOL_BOX: Final = (
    ("g", "amplitude", 0.1, 2.0),
    ("g", "center", 10.0, 70.0),
    ("g", "sigma", 1.0, 15.0),
)
"""The parameter box of the Sobol starts: component, parameter, low, high."""


@pytest.mark.parametrize(
    ("seed", "scramble"), [(0, True), (7, True), (2**40 + 3, True), (5, False)]
)
def test_sobol_points_equal_scipy_qmc(seed: int, scramble: bool) -> None:  # noqa: FBT001  # parametrised flag
    box = tuple(StartBox(component=c, parameter=p, low=lo, high=hi) for c, p, lo, hi in SOBOL_BOX)
    plan = SobolMultistart(box=box, n_starts=32, seed=seed, scramble=scramble)
    reference = qmc.scale(
        qmc.Sobol(len(box), scramble=scramble, rng=np.random.default_rng(seed)).random_base2(5),
        [b[2] for b in SOBOL_BOX],
        [b[3] for b in SOBOL_BOX],
    )
    model = FitModel(
        components=(
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=1.0, min=0.0, max=5.0),
                center=ParameterSpec(value=40.0, min=0.0, max=100.0),
                sigma=ParameterSpec(value=5.0, min=0.5, max=30.0),
            ),
        )
    )
    starts = sobol_starts(plan, model)
    assert len(starts) == 32
    got = [[patch.spec.value for patch in start] for start in starts]
    assert got == reference.tolist()
    assert all(
        [(patch.component, patch.parameter) for patch in start]
        == [(c, p) for c, p, _, _ in SOBOL_BOX]
        for start in starts
    )


def test_sobol_without_the_extra_names_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "scipy.stats", None)
    plan = SobolMultistart(
        box=(StartBox(component="g", parameter="center", low=0.0, high=1.0),), n_starts=4, seed=1
    )
    with pytest.raises(ScipyExtraMissingError) as raised:
        sobol_points(plan)
    assert isinstance(raised.value, ImportError)
    assert "spectrafit[doe]" in str(raised.value)


@given(counts=st.lists(st.integers(min_value=1, max_value=4), min_size=1, max_size=4))
def test_every_combination_is_one_run(counts: list[int]) -> None:
    factors = tuple(
        StartFactor(component="g", parameter=f"p{i}", levels=tuple(float(v) for v in range(n)))
        for i, n in enumerate(counts)
    )
    points = enumerate_design(factors)
    combinations = [tuple(level.value for level in point.levels) for point in points]
    assert len(points) == math.prod(counts)
    assert len(set(combinations)) == len(combinations)
    assert all(
        [(level.component, level.parameter) for level in point.levels]
        == [("g", f"p{i}") for i in range(len(counts))]
        for point in points
    )


def test_an_enumeration_refuses_no_factor_a_repeated_parameter_or_too_many_runs() -> None:
    center = StartFactor(component="g", parameter="center", levels=(1.0, 2.0))
    with pytest.raises(DesignError, match="no factor"):
        enumerate_design(())
    with pytest.raises(DesignError, match="more than one factor: center of g"):
        enumerate_design((center, center))
    wide = tuple(
        StartFactor(component="g", parameter=f"p{i}", levels=tuple(float(v) for v in range(64)))
        for i in range(3)
    )
    assert DOE_MAX_RUNS < 64**3
    with pytest.raises(DesignError, match="runs, more than"):
        enumerate_design(wide)


def test_an_enumeration_digest_changes_with_the_order() -> None:
    first = StartFactor(component="g", parameter="center", levels=(1.0, 2.0))
    second = StartFactor(component="g", parameter="sigma", levels=(0.5, 1.0))
    assert enumeration_digest(enumerate_design((first, second))) != enumeration_digest(
        enumerate_design((second, first))
    )


def test_an_enumeration_digest_pins_the_run_order() -> None:
    first = StartFactor(component="g", parameter="center", levels=(1.0, 2.0))
    second = StartFactor(component="g", parameter="sigma", levels=(0.5, 1.0))
    points = enumerate_design((first, second))
    reordered = tuple(
        DesignPoint.model_validate({"index": index, "levels": point.levels})
        for index, point in enumerate(reversed(points))
    )
    assert {point.levels for point in reordered} == {point.levels for point in points}
    assert enumeration_digest(reordered) != enumeration_digest(points)


def test_a_sobol_declaration_refuses_a_bad_count_box_or_repeat() -> None:
    side = StartBox(component="g", parameter="center", low=0.0, high=1.0)
    with pytest.raises(ValidationError, match="power of two"):
        SobolMultistart(box=(side,), n_starts=24, seed=0)
    with pytest.raises(ValidationError, match="more than once"):
        SobolMultistart(box=(side, side), n_starts=4, seed=0)
    with pytest.raises(ValidationError, match="must be below"):
        StartBox(component="g", parameter="center", low=1.0, high=1.0)
    with pytest.raises(ValidationError):
        SobolMultistart(box=(side,), n_starts=4, seed=-1)


def test_the_seed_fixes_the_scrambled_points() -> None:
    def plan(seed: int) -> SobolMultistart:
        side = StartBox(component="g", parameter="center", low=0.0, high=1.0)
        return SobolMultistart(box=(side,), n_starts=8, seed=seed)

    assert sobol_points(plan(3)) == sobol_points(plan(3))
    assert sobol_points(plan(3)) != sobol_points(plan(4))


def _gaussian_template(*, sigma_vary: bool = True) -> FitModel:
    return FitModel(
        components=(
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=1.0, min=0.0, max=5.0),
                center=ParameterSpec(value=40.0, min=0.0, max=100.0),
                sigma=ParameterSpec(value=5.0, min=0.5, max=30.0, vary=sigma_vary),
            ),
        )
    )


def test_sobol_starts_apply_to_the_template_and_keep_its_bounds() -> None:
    side = StartBox(component="g", parameter="center", low=10.0, high=70.0)
    plan = SobolMultistart(box=(side,), n_starts=4, seed=11)
    template = _gaussian_template()
    for start in sobol_starts(plan, template):
        seeded = apply_patches(template, start)
        (peak,) = seeded.components
        assert isinstance(peak, GaussianPeak)
        assert (peak.center.min, peak.center.max, peak.center.vary) == (0.0, 100.0, True)
        assert 10.0 <= peak.center.value <= 70.0


@pytest.mark.parametrize(
    ("side", "sigma_vary", "match"),
    [
        (StartBox(component="h", parameter="center", low=1.0, high=2.0), True, "no component h"),
        (StartBox(component="g", parameter="width", low=1.0, high=2.0), True, "no parameter"),
        (StartBox(component="g", parameter="sigma", low=1.0, high=2.0), False, "is fixed"),
        (StartBox(component="g", parameter="center", low=-1.0, high=2.0), True, "outside"),
        (StartBox(component="g", parameter="center", low=1.0, high=200.0), True, "outside"),
    ],
)
def test_sobol_starts_refuse_a_box_the_template_cannot_take(
    side: StartBox,
    sigma_vary: bool,  # noqa: FBT001  # parametrised flag
    match: str,
) -> None:
    plan = SobolMultistart(box=(side,), n_starts=2, seed=0)
    with pytest.raises(DesignError, match=match):
        sobol_starts(plan, _gaussian_template(sigma_vary=sigma_vary))


def test_each_run_reaches_the_template_as_start_patches() -> None:
    factors = (
        StartFactor(component="g", parameter="center", levels=(20.0, 60.0)),
        StartFactor(component="g", parameter="sigma", levels=(2.0, 4.0)),
    )
    template = _gaussian_template()
    seen = []
    for point in enumerate_design(factors):
        (peak,) = apply_patches(template, point_starts(point, template)).components
        assert isinstance(peak, GaussianPeak)
        assert (peak.sigma.min, peak.sigma.max) == (0.5, 30.0)
        seen.append((peak.center.value, peak.sigma.value))
    assert seen == [(20.0, 2.0), (20.0, 4.0), (60.0, 2.0), (60.0, 4.0)]
    outside = StartFactor(component="g", parameter="center", levels=(500.0,))
    with pytest.raises(DesignError, match="outside"):
        point_starts(enumerate_design((outside,))[0], template)
