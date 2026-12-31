"""A fit under the Poisson likelihood has no chi-square and shows its deviance.

SpectraFit has no Poisson fit yet, so a least-squares fit stands in, with the goodness of a
Poisson fit written into its stationarity block. What is tested is the form: a null chi-square and
a deviance in the fit result and in the report, in every door, and no change for any other fit.
"""

import json
import math

import numpy as np
import pytest
from pydantic import ValidationError

from spectrafit.assess import profile_likelihood
from spectrafit.assess.profile import UncertaintyError
from spectrafit.cli._adapter import _number_lines
from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum
from spectrafit.fitting.design import DesignRow, _criteria_of, _missing_reason
from spectrafit.fitting.stationarity import format_stationarity
from spectrafit.fitting.types import StationarityCheck
from spectrafit.model.components import ConstantBackground, FitModel, ParameterSpec
from spectrafit.notebook._render import fit_view, report_view
from spectrafit.report.build import build_report
from spectrafit.report.experiment import ExperimentRun, _score_of
from spectrafit.report.model import FitStatistics, Report
from spectrafit.report.renderers import render_html, render_json, render_markdown
from spectrafit.report.tables import statistics_csv

pytestmark = []

DEVIANCE = 41.25


def _least_squares() -> FitResult:
    x = np.arange(40.0)
    y = np.random.default_rng(3).poisson(30.0, x.size).astype(float)
    model = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=25.0)),))
    data = FitData(x=tuple(x), y=tuple(y), axis_unit="eV", value_unit="counts")
    return fit_spectrum(FitRequest(model=model, data=data))


def _poisson() -> FitResult:
    done = _least_squares()
    check = {**done.stationarity.model_dump(), "chi2": None, "deviance": DEVIANCE}
    return FitResult.model_validate({**done.model_dump(), "stationarity": check})


def test_a_poisson_fit_result_is_read_back_with_a_null_chi_square() -> None:
    result = _poisson()
    stored = json.loads(result.model_dump_json())["stationarity"]
    assert stored["chi2"] is None
    assert stored["deviance"] == DEVIANCE
    assert FitResult.model_validate_json(result.model_dump_json()) == result


def test_every_other_fit_keeps_its_number_and_its_fields() -> None:
    result = _least_squares()
    check = json.loads(result.model_dump_json())["stationarity"]
    statistics = json.loads(render_json(build_report(result, title="t")))["statistics"]
    for block in (check, statistics):
        assert block["chi2"] == pytest.approx(result.outcome.rss)
        assert "deviance" not in block
    texts = (
        render_markdown(build_report(result, title="t")),
        *format_stationarity(result.stationarity),
    )
    assert not any("deviance" in text for text in texts)


@pytest.mark.parametrize(
    ("chi2", "deviance", "valid"),
    [
        (1.0, None, True),
        (None, 1.0, True),
        (None, 0.0, True),
        (None, None, False),
        (1.0, 1.0, False),
        (0.0, 0.0, False),
        (None, -5e-324, False),
        (None, math.inf, False),
        (None, math.nan, False),
        (-5e-324, None, False),
    ],
)
def test_a_fit_has_a_chi_square_or_a_deviance(
    chi2: float | None, deviance: float | None, *, valid: bool
) -> None:
    """One row per combination of the two goodness numbers, with the edges of their range."""
    done = _least_squares()
    check = {**done.stationarity.model_dump(), "chi2": chi2, "deviance": deviance}
    statistics = {
        **build_report(done, title="t").statistics.model_dump(),
        "chi2": chi2,
        "reduced_chi2": None,
        "deviance": deviance,
    }
    if valid:
        assert StationarityCheck.model_validate(check).deviance == deviance
        assert FitStatistics.model_validate(statistics).chi2 == chi2
        return
    with pytest.raises(ValidationError):
        StationarityCheck.model_validate(check)
    with pytest.raises(ValidationError):
        FitStatistics.model_validate(statistics)


def test_a_reduced_chi_square_needs_a_chi_square() -> None:
    statistics = build_report(_least_squares(), title="t").statistics.model_dump()
    with pytest.raises(ValidationError, match="reduced_chi2"):
        FitStatistics.model_validate(
            {**statistics, "chi2": None, "reduced_chi2": 1.0, "deviance": 1.0}
        )


def test_every_door_shows_the_deviance_and_no_chi_square() -> None:
    result = _poisson()
    report = build_report(result, title="t")
    assert (report.statistics.chi2, report.statistics.reduced_chi2) == (None, None)
    assert report.statistics.deviance == DEVIANCE
    (why,) = [w.message for w in report.warnings if w.kind == "reduced_chi2_unavailable"]
    assert why == "a Poisson fit has no chi2: its goodness of fit is the deviance"
    assert Report.model_validate_json(render_json(report)) == report

    assert "| deviance | 41.25 |" in render_markdown(report)
    assert "41.25" in render_html(report)
    assert f"statistics,deviance,{DEVIANCE}" in statistics_csv(report).splitlines()
    for view in (fit_view(result), report_view(report)):
        rows = {row.label: row.text for row in view.rows}
        assert rows["deviance"] == "41.25"
        assert "χ²" not in rows
    (line,) = [line for line in format_stationarity(result.stationarity) if "dof" in line]
    assert line.startswith("  deviance = 41.25, dof = 39")
    for lines in (_number_lines(result), _number_lines(report)):
        assert not any("chi2 = " in text for text in lines)


def test_what_needs_a_chi_square_says_why_it_has_none() -> None:
    result = _poisson()
    run = ExperimentRun(name="a", result=result, stationarity=result.stationarity)
    assert _score_of(run) == "a Poisson fit has no chi-square to rank it by"
    assert _criteria_of(result) is None
    assert _missing_reason(result) == "a Poisson fit has no chi-square: AIC and BIC are not defined"
    assert DesignRow.model_fields["aic"].default is None
    with pytest.raises(UncertaintyError, match="Poisson fit has no chi-square"):
        profile_likelihood(result)
