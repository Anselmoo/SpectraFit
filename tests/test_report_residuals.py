"""Every fit report carries its residual diagnostics, in every rendering."""

import json

import pytest
from pydantic import ValidationError
from tests.report_facts import (
    expected_facts,
    facts_from_html,
    facts_from_markdown,
    facts_from_notebook,
)
from tests.report_fit import UNITS, gaussian_fit, hand_built, model

from spectrafit.assess.lenses.residuals import DiagnosticThresholds
from spectrafit.fitting import FitData, FitRequest, TrfSettings, fit_spectrum
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import FittedParameter
from spectrafit.report.build import build_report, content_digest
from spectrafit.report.model import Report
from spectrafit.report.renderers import render_html, render_json, render_markdown, render_notebook


def _not_converged() -> FitResult:
    """Fit the seeded Gaussian of the report tests with one iteration only.

    Returns:
        FitResult: A fit whose engine reports no convergence.
    """
    data = gaussian_fit().request.data
    request = FitRequest(model=model(), data=data, settings=TrfSettings(iteration_limit=1))
    result = fit_spectrum(request)
    assert not result.outcome.success
    return result


def _unweighted() -> FitResult:
    """Refit the seeded Gaussian without sigma.

    Returns:
        FitResult: A converged fit of data without sigma.
    """
    data = gaussian_fit().request.data
    plain = FitData(x=data.x, y=data.y, axis_unit="1", value_unit="1")
    return fit_spectrum(FitRequest(model=model(), data=plain))


def _section_facts(report: Report) -> dict[str, str]:
    """Return the facts of the residual tables only.

    Returns:
        dict[str, str]: Facts whose key starts with a residual table title.
    """
    return {k: v for k, v in expected_facts(report).items() if k.startswith("Residual")}


def _assert_in_every_rendering(report: Report) -> None:
    """Require the residual facts in Markdown, HTML and notebook, and the section in JSON."""
    wanted = _section_facts(report)
    html_facts, _ = facts_from_html(render_html(report))
    for found in (
        facts_from_markdown(render_markdown(report)),
        facts_from_notebook(render_notebook(report)),
        html_facts,
    ):
        assert {k: found.get(k) for k in wanted} == wanted
    loaded = json.loads(render_json(report))
    assert loaded["residual_diagnostics"]["status"] == report.residual_diagnostics.status
    assert Report.model_validate_json(render_json(report)) == report


@pytest.mark.parametrize("which", ["converged", "not_converged"])
def test_every_report_has_the_section_with_qq_normality_and_autocorrelation(which: str) -> None:
    result = gaussian_fit() if which == "converged" else _not_converged()
    report = build_report(result, title=f"Gaussian {which}", units=UNITS)
    section = report.residual_diagnostics
    assert section.status == "computed"
    assert section.normality is not None
    assert section.autocorrelation is not None
    assert len(section.qq) >= 2
    wanted = _section_facts(report)
    assert wanted["Residual diagnostics/normality_test"] == "jarque_bera"
    assert wanted["Residual diagnostics/autocorrelation_test"] == "ljung_box"
    assert "Residual Q-Q/0/theoretical" in wanted
    _assert_in_every_rendering(report)


def test_a_report_whose_residuals_cannot_be_formed_says_why_in_every_rendering() -> None:
    cells = (FittedParameter(name="a.free", value=2.25, engine_sigma=0.125, vary=True),)
    report = build_report(hand_built(cells), title="Edges")
    section = report.residual_diagnostics
    assert section.status == "not_available"
    assert section.reason == "evaluation_refused"
    assert _section_facts(report)["Residual diagnostics/reason"] == "evaluation_refused"
    assert "No Q-Q pairs" in render_markdown(report)
    _assert_in_every_rendering(report)


def test_a_new_threshold_version_changes_the_verdict_never_the_stored_run() -> None:
    result = gaussian_fit()
    stored = result.model_dump_json()
    current = build_report(result, title="t")
    section = current.residual_diagnostics
    assert section.normality is not None
    assert "NON_NORMAL" not in section.flags
    strict = DiagnosticThresholds(
        version="residual-diagnostics-strict",
        normality_alpha=min(0.999, section.normality.p_value * 2),
        autocorrelation_alpha=0.005,
    )
    again = build_report(result, title="t", thresholds=strict)
    assert "NON_NORMAL" in again.residual_diagnostics.flags
    assert again.residual_diagnostics.thresholds.version == "residual-diagnostics-strict"
    assert again.residual_diagnostics.normality == section.normality
    assert content_digest(again) != content_digest(current)
    assert again.provenance.request_digest == current.provenance.request_digest
    assert result.model_dump_json() == stored


def test_an_unweighted_report_is_labelled_by_rms_and_flagged_in_every_rendering() -> None:
    report = build_report(_unweighted(), title="unweighted")
    facts = _section_facts(report)
    assert facts["Residual diagnostics/normalised"] == "by_rms"
    assert facts["Residual diagnostics/flags"].split(", ")[0] == "UNWEIGHTED"
    _assert_in_every_rendering(report)
    weighted = build_report(gaussian_fit(), title="weighted")
    assert "UNWEIGHTED" not in weighted.residual_diagnostics.flags


def test_a_report_of_layout_2_without_the_section_is_refused() -> None:
    report = build_report(gaussian_fit(), title="t")
    old = report.model_dump(mode="json")
    old["format_version"] = 2
    old.pop("residual_diagnostics")
    with pytest.raises(ValidationError):
        Report.model_validate(old)
