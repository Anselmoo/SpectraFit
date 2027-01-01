"""An experiment report shows its runs side by side, ranked by the recomputed chi-square.

Every expectation is written out by hand or computed with NumPy from the ranking formulas;
none of it reads `spectrafit.report.experiment`.

Decision table of the ranking of one run:

=============  ==========  =========================  ==========================================
result         stationar.  sigma on the data          effect
=============  ==========  =========================  ==========================================
none           any         any                        not ranked, weight 0, reason names the fit
yes            none        any                        not ranked, weight 0, reason names the check
yes            yes         given                      AIC = chi2 + 2 k
yes            yes         none, n - K - 1 >= 1       AICc with K = k + 1
yes            yes         none, n - K - 1 < 1        not ranked, weight 0, reason says why
yes            yes         none, chi2 zero            not ranked, weight 0, reason says why
=============  ==========  =========================  ==========================================
"""

import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from tests.uncertainty_fixtures import uncertainty_for_cells

from spectrafit.errors import SpectraFitError
from spectrafit.fitting.sigma_policy import parameter_sigmas
from spectrafit.fitting.types import (
    EngineInfo,
    EngineOutcome,
    FitData,
    FitRequest,
    FitResult,
    StationarityCheck,
)
from spectrafit.model.components import FitModel, FittedParameter, GaussianPeak, ParameterSpec
from spectrafit.project import AnnotationLog
from spectrafit.project.annotations import Annotation
from spectrafit.report.experiment import (
    ExperimentError,
    ExperimentRun,
    experiment_report,
    render_experiment_markdown,
)

_PEAK = GaussianPeak(
    id="g",
    amplitude=ParameterSpec(value=3.0, min=0.0),
    center=ParameterSpec(value=5.0),
    sigma=ParameterSpec(value=1.0, min=0.05),
)


def _data(n: int, *, sigma: bool) -> FitData:
    return FitData(
        x=tuple(float(i) for i in range(n)),
        y=tuple(float(i % 3) + 1.0 for i in range(n)),
        sigma=(0.5,) * n if sigma else None,
        axis_unit="1",
        value_unit="1",
    )


def _result(
    cells: Sequence[tuple[str, float, float | None, bool]],
    *,
    chi2: float,
    rss: float | None = None,
    n: int = 12,
    sigma: bool = True,
) -> FitResult:
    """Build a result whose engine rss and recomputed chi2 may differ.

    Returns:
        FitResult: A hand-built result of a stub engine.
    """
    parameters = tuple(
        FittedParameter(name=name, value=value, engine_sigma=stderr, vary=vary)
        for name, value, stderr, vary in cells
    )
    data = _data(n, sigma=sigma)
    outcome = EngineOutcome(
        engine=EngineInfo(name="stub", version="0.1"),
        success=True,
        message="converged",
        parameters=parameters,
        rss=chi2 if rss is None else rss,
        dof=3,
        n_iterations=7,
        n_evaluations=40,
    )
    check = StationarityCheck(
        chi2=chi2,
        dof=3,
        decrease_kind="delta_chi2" if sigma else "delta_chi2_scaled",
        predicted_decrease=0.0,
        gn_rel=0.0,
        realised_decrease=0.0,
        tau=1e-6,
        passed=True,
    )
    uncertainty = uncertainty_for_cells(data, parameters)
    return FitResult(
        request=FitRequest(model=FitModel(components=(_PEAK,)), data=data),
        outcome=outcome,
        stationarity=check,
        uncertainty=uncertainty,
        sigmas=parameter_sigmas(outcome, uncertainty),
    )


def _run(name: str, result: FitResult | None) -> ExperimentRun:
    return ExperimentRun(
        name=name, result=result, stationarity=None if result is None else result.stationarity
    )


def _cells(
    values: Sequence[float], sigmas: Sequence[float]
) -> list[tuple[str, float, float, bool]]:
    return [(f"a.p{i}", v, s, True) for i, (v, s) in enumerate(zip(values, sigmas, strict=True))]


# Four runs of one experiment. chi2 and the number of free parameters k give
# AIC = chi2 + 2 k = 16.0, 16.5, 17.2, 24.0, so delta AIC = 0, 0.5, 1.2, 8.0.
_CHI2 = (10.0, 6.5, 9.2, 20.0)
_K = (3, 5, 4, 2)
_VALUES = ((1.0, 2.0, 7.0), (1.2, 2.1, 5.0, 6.0, 8.0), (0.9, 2.0, 4.0, 3.0), (1.5, 3.0))
_SIGMAS = ((0.1, 0.2, 0.3), (0.1, 0.2, 0.2, 0.2, 0.2), (0.2, 0.2, 0.2, 0.2), (0.1, 0.3))


def _four() -> tuple[ExperimentRun, ...]:
    return tuple(
        _run(f"m{i + 1}", _result(_cells(_VALUES[i], _SIGMAS[i]), chi2=_CHI2[i])) for i in range(4)
    )


def test_runs_side_by_side() -> None:
    """Four rows, delta AIC best at 0, weights summing to 1, one pull per shared parameter."""
    report = experiment_report(_four())
    aic = np.array(_CHI2) + 2.0 * np.array(_K)
    delta = aic - aic.min()
    weights = np.exp(-delta / 2.0) / np.exp(-delta / 2.0).sum()

    assert len(report.rows) == 4
    assert [row.name for row in report.rows] == ["m1", "m2", "m3", "m4"]
    assert [row.delta_aic for row in report.rows] == pytest.approx(delta.tolist(), abs=1e-12)
    assert min(row.delta_aic for row in report.rows if row.delta_aic is not None) == 0.0
    assert [row.rank for row in report.rows] == [1, 2, 3, 4]
    assert [row.weight for row in report.rows] == pytest.approx(weights.tolist(), abs=1e-12)
    assert abs(math.fsum(row.weight for row in report.rows) - 1.0) <= 1e-12
    assert report.shared == ("a.p0", "a.p1")
    for row in report.rows:
        assert [pull.parameter for pull in row.pulls] == ["a.p0", "a.p1"]

    expected = {
        (i, j): (_VALUES[i][j] - _VALUES[0][j]) / math.hypot(_SIGMAS[i][j], _SIGMAS[0][j])
        for i in range(4)
        for j in range(2)
    }
    for i, row in enumerate(report.rows):
        got = [pull.pull for pull in row.pulls]
        assert got == pytest.approx([expected[i, 0], expected[i, 1]], abs=1e-12)
    assert report.rows[1].pulls[0].pull == pytest.approx(0.2 / math.sqrt(0.02), abs=1e-12)
    assert report.rows[0].pulls[0].pull == 0.0
    assert report.reference == "m1"

    table = [
        line for line in render_experiment_markdown(report).splitlines() if line.startswith("|")
    ]
    assert len(table) == 2 + 4
    assert [line.split("|")[1].strip() for line in table[2:]] == ["m1", "m2", "m3", "m4"]


def test_ranking_reads_the_recomputed_chi2() -> None:
    """A wrong engine rss changes no rank; a run without a stationarity check is not ranked."""
    good = _result(_cells((1.0, 2.0), (0.1, 0.1)), chi2=10.0, rss=500.0)
    better = _result(_cells((1.0, 2.0), (0.1, 0.1)), chi2=6.0, rss=900.0)
    unchecked = _result(_cells((1.0, 2.0), (0.1, 0.1)), chi2=1.0, rss=1.0)
    runs = (
        _run("good", good),
        _run("better", better),
        ExperimentRun(name="unchecked", result=unchecked, stationarity=None),
    )
    report = experiment_report(runs)
    by_name = {row.name: row for row in report.rows}

    assert by_name["better"].rank == 1
    assert by_name["good"].rank == 2
    assert by_name["better"].chi2 == 6.0
    assert by_name["good"].aic == pytest.approx(10.0 + 2 * 2, abs=1e-12)
    delta = 4.0
    assert by_name["good"].weight == pytest.approx(1.0 / (1.0 + math.exp(delta / 2.0)), abs=1e-12)
    assert by_name["unchecked"].rank is None
    assert by_name["unchecked"].weight == 0.0
    assert by_name["unchecked"].delta_aic is None
    assert by_name["unchecked"].reason is not None
    assert "stationarity" in by_name["unchecked"].reason
    assert by_name["better"].weight + by_name["good"].weight == pytest.approx(1.0, abs=1e-12)
    text = render_experiment_markdown(report)
    assert "not ranked" in text

    # The same runs with every engine rss exchanged for another number rank the same.
    swapped = (
        _run("good", _result(_cells((1.0, 2.0), (0.1, 0.1)), chi2=10.0, rss=1.0)),
        _run("better", _result(_cells((1.0, 2.0), (0.1, 0.1)), chi2=6.0, rss=1e6)),
        ExperimentRun(name="unchecked", result=unchecked, stationarity=None),
    )
    assert experiment_report(swapped).model_dump() == report.model_dump()


def test_a_run_without_a_fit_is_a_row_that_is_not_ranked() -> None:
    """A failed fit stays in the table with weight 0 and the reason that it has no result."""
    ok = _run("ok", _result(_cells((1.0, 2.0), (0.1, 0.1)), chi2=5.0))
    failed = ExperimentRun(name="failed", result=None, stationarity=None)
    report = experiment_report((ok, failed))

    assert [row.rank for row in report.rows] == [1, None]
    assert report.rows[1].weight == 0.0
    assert report.rows[1].pulls == ()
    assert report.rows[1].reason is not None
    assert "no fit result" in report.rows[1].reason
    assert report.rows[0].weight == 1.0


@pytest.mark.parametrize(
    ("n", "ranked"), [(5, False), (6, False), (7, True), (8, True), (50, True)]
)
def test_aicc_boundary_without_sigma(n: int, *, ranked: bool) -> None:
    """Without sigma K = k + 1 = 5 for k = 4: n - K - 1 = n - 6 must be at least 1."""
    cells = _cells((1.0, 2.0, 3.0, 4.0), (0.1, 0.1, 0.1, 0.1))
    row = experiment_report((_run("big", _result(cells, chi2=3.0, n=n, sigma=False)),)).rows[0]
    if not ranked:
        assert row.rank is None
        assert row.weight == 0.0
        assert row.aic is None
        assert row.reason is not None
        assert "n - K - 1" in row.reason
        return
    k_noise = 5
    expected = n * math.log(3.0 / n) + 2 * k_noise + 2 * k_noise * (k_noise + 1) / (n - k_noise - 1)
    assert row.rank == 1
    assert row.form == "aicc"
    assert row.aic == pytest.approx(expected, abs=1e-12)


def test_aicc_without_sigma_equals_a_numpy_hand_computation() -> None:
    """AICc = n ln(RSS/n) + 2K + 2K(K+1)/(n-K-1) with K = k + 1, to 1e-12 relative."""
    n, rss, k = 30, 7.5, 3
    cells = _cells((1.0, 2.0, 3.0), (0.1, 0.1, 0.1))
    report = experiment_report((_run("only", _result(cells, chi2=rss, n=n, sigma=False)),))
    big_k = k + 1
    expected = float(n * np.log(rss / n) + 2 * big_k + 2 * big_k * (big_k + 1) / (n - big_k - 1))
    assert report.rows[0].aic == pytest.approx(expected, rel=1e-12)
    assert report.rows[0].form == "aicc"
    assert report.criterion == "aicc"


def test_with_sigma_the_criterion_is_plain_aic() -> None:
    """With a sigma the form stays chi2 + 2 k and the report says so."""
    cells = _cells((1.0, 2.0, 3.0), (0.1, 0.1, 0.1))
    report = experiment_report((_run("only", _result(cells, chi2=8.0)),))
    assert report.rows[0].aic == 8.0 + 2 * 3
    assert report.rows[0].form == "aic"
    assert report.criterion == "aic"


def test_fixed_and_tied_parameters_do_not_count() -> None:
    """A parameter with vary False is not a free parameter."""
    cells = [("a.p0", 1.0, 0.1, True), ("a.p1", 2.0, None, False), ("a.p2", 3.0, None, False)]
    report = experiment_report((_run("only", _result(cells, chi2=8.0)),))
    assert report.rows[0].n_free == 1
    assert report.rows[0].aic == 8.0 + 2


def test_zero_rss_without_sigma_is_not_ranked() -> None:
    """The refusal of an RSS that is zero stays."""
    cells = _cells((1.0, 2.0), (0.1, 0.1))
    report = experiment_report((_run("flat", _result(cells, chi2=0.0, n=20, sigma=False)),))
    assert report.rows[0].rank is None
    assert report.rows[0].reason is not None
    assert "zero" in report.rows[0].reason


def test_a_pull_without_a_sigma_carries_its_reason() -> None:
    """A fixed parameter has no sigma, so its pull is null beside the reason, never a number."""
    fixed = [("a.p0", 1.0, 0.1, True), ("a.p1", 2.0, None, False)]
    runs = (
        _run("m1", _result(fixed, chi2=5.0)),
        _run("m2", _result(fixed, chi2=6.0)),
    )
    report = experiment_report(runs)
    first, second = report.rows[0].pulls
    assert first.pull == 0.0
    assert first.reason is None
    assert second.pull is None
    assert second.reason is not None
    assert "fixed" in second.reason
    dumped = json.loads(report.model_dump_json(), parse_constant=_refuse)
    assert dumped["rows"][0]["pulls"][1] == {
        "parameter": "a.p1",
        "pull": None,
        "reason": second.reason,
    }


def _refuse(token: str) -> float:
    raise AssertionError(token)


def test_a_parameter_not_in_every_run_is_not_shared() -> None:
    """Only the names every run with a fit lists get a pull."""
    report = experiment_report(_four())
    assert report.shared == ("a.p0", "a.p1")
    assert all(len(row.pulls) == 2 for row in report.rows)


def test_without_a_ranked_run_the_pulls_name_why_they_are_missing() -> None:
    """With no reference run a pull is null with the reason; weights are all 0."""
    cells = _cells((1.0, 2.0), (0.1, 0.1))
    unchecked = ExperimentRun(name="a", result=_result(cells, chi2=1.0), stationarity=None)
    report = experiment_report((unchecked,))
    assert report.reference is None
    assert report.rows[0].weight == 0.0
    pull = report.rows[0].pulls[0]
    assert pull.pull is None
    assert pull.reason is not None
    assert "no ranked run" in pull.reason


def test_runs_on_different_spectra_are_refused() -> None:
    """Weights compare fits to the same points only."""
    cells = _cells((1.0, 2.0), (0.1, 0.1))
    runs = (
        _run("a", _result(cells, chi2=5.0, n=12)),
        _run("b", _result(cells, chi2=5.0, n=13)),
    )
    with pytest.raises(ExperimentError) as caught:
        experiment_report(runs)
    assert isinstance(caught.value, SpectraFitError)
    assert "same spectrum" in str(caught.value)


def test_runs_with_and_without_sigma_are_refused() -> None:
    """AIC and AICc do not compare."""
    cells = _cells((1.0, 2.0), (0.1, 0.1))
    runs = (
        _run("a", _result(cells, chi2=5.0, n=12, sigma=True)),
        _run("b", _result(cells, chi2=5.0, n=12, sigma=False)),
    )
    with pytest.raises(ExperimentError):
        experiment_report(runs)


def test_run_names_must_be_unique() -> None:
    """A table row is found by its name."""
    cells = _cells((1.0, 2.0), (0.1, 0.1))
    result = _result(cells, chi2=5.0)
    with pytest.raises(ExperimentError):
        experiment_report((_run("a", result), _run("a", result)))


def test_an_empty_experiment_is_refused() -> None:
    """No run, no report."""
    with pytest.raises(ExperimentError):
        experiment_report(())


def test_a_tie_goes_to_the_earlier_run() -> None:
    """Equal AIC: both delta 0, equal weights 1/2, rank by declaration order."""
    cells = _cells((1.0, 2.0), (0.1, 0.1))
    runs = (_run("a", _result(cells, chi2=5.0)), _run("b", _result(cells, chi2=5.0)))
    report = experiment_report(runs)
    assert [row.rank for row in report.rows] == [1, 2]
    assert [row.weight for row in report.rows] == [0.5, 0.5]
    assert [row.delta_aic for row in report.rows] == [0.0, 0.0]


@given(
    chi2=st.lists(st.floats(min_value=0.1, max_value=1e3), min_size=1, max_size=6),
)
def test_weights_sum_to_one_and_order_follows_chi2(chi2: list[float]) -> None:
    """Invariants: weights in [0, 1] sum to 1 within 1e-12; delta >= 0 with min 0; rank by chi2."""
    cells = _cells((1.0, 2.0), (0.1, 0.1))
    runs = tuple(_run(f"r{i}", _result(cells, chi2=value)) for i, value in enumerate(chi2))
    report = experiment_report(runs)
    assert abs(math.fsum(row.weight for row in report.rows) - 1.0) <= 1e-12
    deltas = [row.delta_aic for row in report.rows if row.delta_aic is not None]
    assert min(deltas) == 0.0
    assert all(d >= 0.0 for d in deltas)
    by_rank = sorted(report.rows, key=lambda row: row.rank or 0)
    values = [row.chi2 for row in by_rank if row.chi2 is not None]
    assert values == sorted(values)
    assert all(0.0 <= row.weight <= 1.0 for row in report.rows)


def test_the_markdown_table_holds_every_number_and_every_missing_one() -> None:
    """The whole table: criterion, weight, pulls, reasons; a dash for what a run does not have."""
    runs = (
        _run("a|1", _result(_cells((1.0, 2.0), (0.1, 0.1)), chi2=6.0)),
        _run("b", _result([("a.p0", 1.5, 0.1, True), ("a.p1", 2.0, None, True)], chi2=10.0)),
        ExperimentRun(name="none", result=None, stationarity=None),
    )
    # AIC = chi2 + 2 k = 10 and 14, delta 4, weights 1 / (1 + e^-2) and e^-2 / (1 + e^-2);
    # the pull of a.p0 of b is 0.5 / hypot(0.1, 0.1).
    report = experiment_report(runs)
    weight = 1.0 / (1.0 + math.exp(-2.0))
    assert [row.weight for row in report.rows] == pytest.approx([weight, 1.0 - weight, 0.0])

    assert render_experiment_markdown(report) == (
        "| run | rank | criterion | delta AIC | weight | a.p0 | a.p1 | note |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| a\\|1 | 1 | 10 | 0 | 0.880797 | 0 | 0 |  |\n"
        "| b | 2 | 14 | 4 | 0.119203 | 3.53553 | - |  |\n"
        "| none | not ranked | - | - | 0 | - | - | the run has no fit result |\n"
    )


def test_the_markdown_table_ends_with_the_log_of_the_project(tmp_path: Path) -> None:
    """A note of the project travels with the exported table as a comment below it."""
    path = tmp_path / "project.log"
    log = AnnotationLog(path=path)
    created = datetime(2026, 1, 1, tzinfo=UTC)
    target = "sha256:" + "11" * 32
    log.append(Annotation(target=target, author="morgan", created=created, text="sample drifted"))
    report = experiment_report((_run("m", _result(_cells((1.0,), (0.1,)), chi2=5.0)),))
    plain = render_experiment_markdown(report)
    text = render_experiment_markdown(report, annotations=log)

    assert text.startswith(plain + "\n<!-- ")
    assert "sample drifted" in text.removeprefix(plain)
