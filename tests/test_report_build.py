"""The report builder: values bit for bit, text from the number rule, one digest for every door."""

import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Final, get_args

import numpy as np
import pytest
from pydantic import ValidationError
from scipy import signal as scipy_signal
from tests.goodness import chi2_of
from tests.prep_signals import raw as prep_raw
from tests.report_facts import (
    expected_facts,
    facts_from_html,
    facts_from_markdown,
    facts_from_notebook,
)
from tests.report_fit import AMPLITUDE, CENTER, PEAK, TRUTH, UNITS, gaussian_fit, hand_built

from spectrafit.assess.lenses.filter_response import (
    FilterResponse,
    FilterSource,
    FirResponse,
    IirResponse,
    SosResponse,
    filter_response,
    filter_responses,
)
from spectrafit.errors import SpectraFitError
from spectrafit.fitting import FitRequest, fit_data_from_signal, fit_spectrum
from spectrafit.fitting.types import ActiveBound, FitData, FitResult
from spectrafit.model.background import DeclaredSubtraction, static_subtraction_flag
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    FittedParameter,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    QualifiedNameError,
    UnknownComponentError,
    UnknownParameterError,
    parse_qualified,
)
from spectrafit.notebook._render import report_view
from spectrafit.prep.interpolation import UniformAxis
from spectrafit.prep.regrid import Regrid
from spectrafit.prep.smooth import SavitzkyGolay, Smooth
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import NUMERICS_EPOCH, content_hash
from spectrafit.project.metadata import Note
from spectrafit.project.recipe import (
    Lineage,
    PlanStore,
    Workspace,
    document_of,
    documents_on_path,
    lineage_of,
)
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import PreparedSignal
from spectrafit.project.uncertainty import NoSigmaReason, reason_message
from spectrafit.report.build import build_report, content_digest, package_version
from spectrafit.report.build_step import ParameterUnit, ReportBuild
from spectrafit.report.model import Door, ParameterRow, Report, ReportError, ReportWarning
from spectrafit.report.numbers import NoSigma, NotGiven, Sigma, StatedSigma, format_value, render
from spectrafit.report.renderers import (
    render_html,
    render_json,
    render_markdown,
    render_notebook,
)
from spectrafit.report.tables import statistics_csv
from spectrafit.schema.canonical import canonical_json
from spectrafit.show.spec import AxisSpec, FigureSpec, Line, Panel

FILTER_MODEL = FitModel(
    components=(
        GaussianPeak(
            id="g",
            amplitude=ParameterSpec(value=40.0, min=0.0),
            center=ParameterSpec(value=709.5),
            sigma=ParameterSpec(value=2.0, min=0.1),
        ),
        LinearBackground(
            id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
        ),
    )
)


@pytest.fixture(scope="module")
def fit() -> FitResult:
    return gaussian_fit()


@pytest.fixture(scope="module")
def report(fit: FitResult) -> Report:
    return build_report(fit, title="Gaussian on a line", units=UNITS)


def test_values_and_sigmas_are_copied_bit_for_bit(fit: FitResult, report: Report) -> None:
    parameters = fit.outcome.parameters
    assert [row.name for row in report.parameters] == [p.name for p in parameters]
    assert [float(row.value).hex() for row in report.parameters] == [
        float(p.value).hex() for p in parameters
    ]
    assert [row.sigma for row in report.parameters] == [p.engine_sigma for p in parameters]
    assert all(row.sigma_method == "engine_covariance" for row in report.parameters)
    assert all(row.at_bound is None for row in report.parameters)


def test_the_real_fit_recovers_the_truth_within_three_sigma(report: Report) -> None:
    for row in report.parameters:
        assert row.sigma is not None
        assert abs(row.value - TRUTH[row.name]) <= 3.0 * row.sigma, row.name


def test_the_text_is_the_number_rule_with_the_unit(report: Report) -> None:
    for row in report.parameters:
        assert row.sigma is not None
        sigma = Sigma(value=row.sigma, method="engine_covariance")
        expected = render(format_value(row.value, sigma, unit=UNITS[row.name]), "plusminus")
        assert row.text == expected
        assert row.unit == UNITS[row.name]
    center = next(row for row in report.parameters if row.name == CENTER)
    assert center.text.endswith(" eV")
    assert "±" in center.text


def test_the_statistics_and_provenance_come_from_the_result(fit: FitResult, report: Report) -> None:
    stats, outcome, check = report.statistics, fit.outcome, fit.stationarity
    assert (stats.n_points, stats.n_varied, stats.dof) == (81, 5, outcome.dof)
    assert stats.dof == 76
    assert stats.rss == outcome.rss
    assert stats.chi2 == check.chi2
    assert stats.reduced_chi2 == chi2_of(check) / outcome.dof
    assert stats.success is outcome.success
    assert stats.message == outcome.message
    assert (stats.engine_name, stats.engine_version) == ("spectrafit-core", outcome.engine.version)
    assert stats.stationarity_passed is check.passed
    assert (stats.predicted_decrease, stats.tau) == (check.predicted_decrease, check.tau)
    provenance = report.provenance
    assert provenance.engine_name == "spectrafit-core"
    assert provenance.spectrafit_version == package_version("spectrafit")
    assert provenance.epoch == NUMERICS_EPOCH
    preimage = canonical_json(fit.request.model_dump(mode="json"))
    assert provenance.request_digest == hashlib.sha256(preimage).hexdigest()
    assert report.warnings == ()
    assert report.door.door == "library"


def _cells(
    *,
    vary: bool = True,
    stderr: float | None = 0.25,
    name: str = AMPLITUDE,
) -> tuple[FittedParameter, ...]:
    return (
        FittedParameter(name=name, value=3.5, engine_sigma=stderr, vary=vary),
        FittedParameter(name=CENTER, value=710.25, engine_sigma=0.03, vary=True),
    )


@pytest.mark.parametrize(
    "case",
    [
        (False, None, "fixed"),
        (False, 0.0, "fixed"),
        (True, None, "no_covariance"),
        (True, 0.0, "zero_sigma"),
    ],
)
def test_a_missing_sigma_shows_its_typed_reason(
    case: tuple[bool, float | None, NoSigmaReason],
) -> None:
    vary, stderr, reason = case
    built = build_report(hand_built(_cells(vary=vary, stderr=stderr)), title="t")
    row = built.parameters[0]
    assert row.sigma is None
    assert row.sigma_method is None
    assert row.sigma_withheld == (reason if vary else None)
    assert row.text == render(format_value(3.5, NoSigma(reason=reason)), "plusminus")
    assert f"σ not available: {reason}" in row.text
    assert row.vary is vary
    assert built.parameters[1].text == "710.250 ± 0.030"


def test_a_parameter_at_a_bound_names_the_side() -> None:
    result = hand_built(_cells(), active=(ActiveBound(name=CENTER, side="upper"),))
    built = build_report(result, title="t")
    assert [row.at_bound for row in built.parameters] == [None, "upper"]


_FIXTURE_REASONS: Final = ("chi2_inconsistent_with_sigma", "stationarity_not_checked")
"""The T0 verdict reasons of the hand-built fit, shown after its warnings."""


def test_a_failed_stationarity_check_carries_its_warning() -> None:
    result = hand_built(_cells(), passed=False)
    built = build_report(result, title="t")
    assert built.statistics.stationarity_passed is False
    assert [(w.kind, w.message) for w in built.warnings] == [
        ("non_stationary_endpoint", "the endpoint is not stationary"),
        *((r, reason_message(r)) for r in _FIXTURE_REASONS),
    ]


def test_an_engine_without_convergence_leads_the_warnings() -> None:
    result = hand_built(_cells(), passed=False)
    outcome = result.outcome.model_copy(update={"success": False, "message": "stalled\n at  step"})
    built = build_report(result.model_copy(update={"outcome": outcome}), title="t")
    assert built.statistics.success is False
    assert [w.kind for w in built.warnings] == [
        "engine_not_converged",
        "non_stationary_endpoint",
        *_FIXTURE_REASONS,
    ]
    assert built.warnings[0].message == "the engine reports no convergence: stalled at step"


def test_a_masked_point_with_no_value_is_not_counted_and_does_not_stop_the_digest() -> None:
    built = build_report(hand_built(_cells(), masked_nan=True, dof=2), title="t")
    assert built.statistics.n_points == 3
    assert len(built.provenance.request_digest) == 64


def test_no_degrees_of_freedom_means_no_reduced_chi2() -> None:
    built = build_report(hand_built(_cells(), dof=0), title="t")
    assert built.statistics.reduced_chi2 is None
    assert built.statistics.chi2 == 2.5


def test_free_text_is_collapsed_to_one_line() -> None:
    result = hand_built(_cells(), message="stopped:\n  tolerance\treached")
    built = build_report(result, title="  two\nlines  ")
    assert built.title == "two lines"
    assert built.statistics.message == "stopped: tolerance reached"


def test_refusals_are_report_errors_with_a_next_step() -> None:
    with pytest.raises(ReportError, match="Next step: give names"):
        build_report(hand_built(_cells(name="a\nb")), title="t")
    with pytest.raises(ReportError, match="not installed"):
        package_version("no-such-distribution-spectrafit")


@pytest.mark.parametrize(
    ("parts", "error"),
    [
        (("nope",), QualifiedNameError),
        (("ghost", "center"), UnknownComponentError),
        ((None, "ghost"), UnknownParameterError),
    ],
    ids=["no-dot", "component", "parameter"],
)
def test_a_unit_for_an_unknown_name_is_refused_as_the_model_refuses_it(
    parts: tuple[str | None, ...], error: type[SpectraFitError]
) -> None:
    result = hand_built(_cells())
    given = ".".join(part or result.request.model.components[0].id for part in parts)
    with pytest.raises(error) as expected:
        parse_qualified(result.request.model, given)
    with pytest.raises(error) as refused:
        build_report(result, title="t", units={given: "eV"})
    assert str(refused.value) == str(expected.value)


# Library seams of the report; the door check is tests/test_report_doors.py.
@pytest.mark.parametrize("door", get_args(Door.__value__))
def test_the_content_digest_is_equal_for_every_door(
    fit: FitResult, report: Report, door: Door
) -> None:
    other = build_report(fit, title="Gaussian on a line", units=UNITS, door=door)
    assert other.door.door == door
    assert content_digest(other) == content_digest(report)
    assert len(content_digest(report)) == 64


def test_the_content_digest_changes_with_any_content(report: Report) -> None:
    first = report.parameters[0]
    rows = (
        first.model_copy(update={"value": math.nextafter(first.value, math.inf)}),
        first.model_copy(update={"sigma": 123.0}),
        first.model_copy(update={"text": first.text + " "}),
    )
    changed = [
        report.model_copy(update={"parameters": (row, *report.parameters[1:])}) for row in rows
    ]
    changed.append(report.model_copy(update={"title": "Another"}))
    changed.append(
        report.model_copy(update={"statistics": report.statistics.model_copy(update={"rss": 0.5})})
    )
    changed.append(
        report.model_copy(
            update={
                "provenance": report.provenance.model_copy(update={"epoch": NUMERICS_EPOCH + 1})
            }
        )
    )
    digests = [content_digest(report), *(content_digest(other) for other in changed)]
    assert len(set(digests)) == len(digests)


def test_the_door_is_the_only_field_left_out_of_the_digest(report: Report) -> None:
    body = report.model_dump(mode="json", exclude={"door"})
    assert set(body) == set(Report.model_fields) - {
        "door",
        "notes",
        "filter_responses",
        "validation",
        "fitted",
        "figures",
    }
    assert content_digest(report) == hashlib.sha256(canonical_json(body)).hexdigest()
    noted = report.model_copy(update={"notes": (Note(text="n", source="user"),)})
    noted_body = noted.model_dump(mode="json", exclude={"door"})
    assert set(noted_body) == set(Report.model_fields) - {
        "door",
        "filter_responses",
        "validation",
        "fitted",
        "figures",
    }
    assert content_digest(noted) == hashlib.sha256(canonical_json(noted_body)).hexdigest()


def test_the_model_refuses_a_method_without_sigma_and_a_repeated_name(report: Report) -> None:
    first = report.parameters[0]
    with pytest.raises(ValidationError, match="needs a sigma"):
        ParameterRow(
            name="a",
            value=1.0,
            sigma_method="engine_covariance",
            vary=True,
            unit="",
            text="1",
        )
    with pytest.raises(ValidationError, match="must be unique"):
        Report.model_validate(
            {**report.model_dump(), "parameters": (first.model_dump(), first.model_dump())}
        )


@pytest.mark.parametrize(
    ("dof", "reduced"),
    [(1, 2.5), (2, 1.25), pytest.param(3, 2.5 / 3, id="3-2.5/3"), (0, None)],
)
def test_the_reduced_chi2_is_chi2_over_the_degrees_of_freedom(
    dof: int, reduced: float | None
) -> None:
    built = build_report(hand_built(_cells(), dof=dof), title="t")
    assert built.statistics.reduced_chi2 == reduced
    assert built.statistics.dof == dof
    assert built.statistics.n_varied == 2


def test_the_refusals_of_the_builder_have_exact_messages() -> None:
    with pytest.raises(ReportError) as shown:
        build_report(hand_built(_cells(name="a\nb")), title="t")
    assert str(shown.value) == (
        "the result cannot be shown in a report: name: Value error, "
        "text must be one line, without control or format characters or outer white space. "
        "Next step: give names, units and titles on one line."
    )
    with pytest.raises(ReportError) as missing:
        package_version("no-such-distribution-spectrafit")
    assert str(missing.value) == (
        "the distribution 'no-such-distribution-spectrafit' is not installed. "
        "Next step: install the package, then build the report again."
    )


LINE_RULE = "text must be one line, without control or format characters or outer white space"


def test_the_line_rule_of_the_model_names_its_reason() -> None:
    with pytest.raises(ValidationError) as error:
        ReportWarning(kind="a\tb", message="m")
    assert [(e["loc"], e["msg"]) for e in error.value.errors()] == [
        (("kind",), f"Value error, {LINE_RULE}")
    ]


RESULT_HASH = "sha256:" + "ab" * 32
TEMPERATURE = Condition(name="temperature", value=295.15, sigma=0.5, unit="K")
PRESSURE = Condition(name="pressure", value=101325.0, sigma=None, unit="Pa")
DELAY = Condition(name="delay", value=0.25, sigma=0.0, unit="")


def test_a_report_has_no_conditions_unless_given(report: Report) -> None:
    assert report.conditions == ()
    assert report.format_version == 7


def test_conditions_are_copied_bit_for_bit_in_the_given_order(fit: FitResult) -> None:
    given = (PRESSURE, TEMPERATURE, DELAY)
    rows = build_report(fit, title="t", conditions=given, result_hash=RESULT_HASH).conditions
    assert [row.name for row in rows] == ["pressure", "temperature", "delay"]
    assert [float(row.value).hex() for row in rows] == [float(c.value).hex() for c in given]
    assert [row.sigma for row in rows] == [None, 0.5, 0.0]
    assert [row.unit for row in rows] == ["Pa", "K", ""]


def test_the_condition_text_is_the_number_rule_and_names_a_missing_sigma(fit: FitResult) -> None:
    rows = build_report(
        fit, title="t", conditions=(TEMPERATURE, PRESSURE, DELAY), result_hash=RESULT_HASH
    ).conditions
    texts = {row.name: row.text for row in rows}
    assert texts["temperature"] == render(
        format_value(295.15, StatedSigma(value=0.5), unit="K"), "plusminus"
    )
    assert texts["temperature"] == "295.15 \u00b1 0.50 K"
    assert texts["pressure"] == render(format_value(101325.0, NotGiven(), unit="Pa"), "plusminus")
    assert "\u03c3 not available: not_given" in texts["pressure"]
    assert texts["delay"] == render(format_value(0.25, NoSigma(reason="zero_sigma")), "plusminus")
    assert "\u03c3 not available: zero_sigma" in texts["delay"]


def test_conditions_change_the_content_digest_and_a_repeated_name_is_refused(
    fit: FitResult,
) -> None:
    plain = content_digest(build_report(fit, title="t"))
    with_one = content_digest(
        build_report(fit, title="t", conditions=(TEMPERATURE,), result_hash=RESULT_HASH)
    )
    assert plain != with_one
    assert with_one == content_digest(
        build_report(fit, title="t", conditions=(TEMPERATURE,), result_hash=RESULT_HASH)
    )
    with pytest.raises(ReportError, match=r"Next step: "):
        build_report(fit, title="t", conditions=(TEMPERATURE, TEMPERATURE), result_hash=RESULT_HASH)
    multiline = Condition(name="a\nb", value=1.0, unit="K")
    with pytest.raises(ReportError, match=r"Next step: "):
        build_report(fit, title="t", conditions=(multiline,), result_hash=RESULT_HASH)


def test_a_condition_row_carries_the_result_hash_and_never_the_request_digest(
    fit: FitResult,
) -> None:
    built = build_report(
        fit, title="t", conditions=(TEMPERATURE, PRESSURE), result_hash=RESULT_HASH
    )
    assert {row.provenance for row in built.conditions} == {RESULT_HASH}
    assert built.provenance.request_digest != RESULT_HASH.removeprefix("sha256:")
    assert {row.provenance for row in built.conditions}.isdisjoint(
        {built.provenance.request_digest, "sha256:" + built.provenance.request_digest}
    )
    plain = build_report(fit, title="t", result_hash=RESULT_HASH)
    assert plain.conditions == ()


def test_conditions_without_the_result_hash_are_refused_with_no_fallback(fit: FitResult) -> None:
    with pytest.raises(ReportError) as refused:
        build_report(fit, title="t", conditions=(TEMPERATURE,))
    assert str(refused.value) == (
        "the conditions have no valid result hash. "
        "Next step: pass result_hash=content_hash(stored result) with the conditions."
    )
    with pytest.raises(ReportError, match=r"Next step: "):
        build_report(fit, title="t", conditions=(TEMPERATURE,), result_hash="not a hash")


@pytest.mark.parametrize(
    "name",
    ["a\u200bb", "a\u00adb", " lead", "trail ", "a\u2028b", "a\x00b", "a\tb", ""],
    ids=["zero-width", "soft-hyphen", "lead", "trail", "line-sep", "nul", "tab", "empty"],
)
def test_a_condition_name_must_be_one_line_without_control_or_format_characters(
    fit: FitResult, name: str
) -> None:
    bad = Condition.model_construct(name=name, value=1.0, sigma=None, unit="K")
    with pytest.raises(ReportError, match=r"Next step: "):
        build_report(fit, title="t", conditions=(bad,), result_hash=RESULT_HASH)


SEVEN_CATEGORIES = {
    "Cc": "a\x00b",
    "Cf": "a\u200bb",
    "Cs": "a\ud800b",
    "Co": "a\ue000b",
    "Cn": "a\u0378b",
    "Zl": "a\u2028b",
    "Zp": "a\u2029b",
}
"""One character of each category a report text refuses (as `project.tiers`)."""


@pytest.mark.parametrize("category", sorted(SEVEN_CATEGORIES))
def test_a_report_text_refuses_each_of_the_seven_categories(fit: FitResult, category: str) -> None:
    text = SEVEN_CATEGORIES[category]
    assert unicodedata.category(text[1]) == category
    bad = Condition.model_construct(name=text, value=1.0, sigma=None, unit="K")
    with pytest.raises(
        ReportError, match=r"must be one line, without control or format characters.*Next step: "
    ):
        build_report(fit, title="t", conditions=(bad,), result_hash=RESULT_HASH)
    if category in {"Zl", "Zp"}:  # a title collapses separators as white space before the check
        assert build_report(fit, title=text).title == "a b"
        return
    with pytest.raises(
        ReportError, match=r"must be one line, without control or format characters.*Next step: "
    ):
        build_report(fit, title=text)


def test_a_condition_unit_follows_the_same_rule_but_may_be_empty(fit: FitResult) -> None:
    for unit in ("K\u200b", " K", "K ", "K\n"):
        bad = Condition.model_construct(name="t", value=1.0, sigma=None, unit=unit)
        with pytest.raises(ReportError, match=r"Next step: "):
            build_report(fit, title="t", conditions=(bad,), result_hash=RESULT_HASH)
    ok = Condition(name="t", value=1.0, unit="")
    assert (
        build_report(fit, title="t", conditions=(ok,), result_hash=RESULT_HASH).conditions[0].unit
        == ""
    )


def test_names_are_one_identity_under_nfkc_and_case_folding_but_units_are_exact(
    fit: FitResult,
) -> None:
    for first, second in (
        ("Temperature", "temperature"),
        ("temp", "\uff54emp"),
        ("\u00dftress", "SSTRESS"),
    ):
        pair = (
            Condition(name=first, value=1.0, unit="K"),
            Condition(name=second, value=2.0, unit="K"),
        )
        with pytest.raises(ReportError, match=r"Next step: "):
            build_report(fit, title="t", conditions=pair, result_hash=RESULT_HASH)
    units = (
        Condition(name="a", value=1.0, unit="K"),
        Condition(name="b", value=2.0, unit="k"),
    )
    built = build_report(fit, title="t", conditions=units, result_hash=RESULT_HASH)
    assert [row.unit for row in built.conditions] == ["K", "k"]


def test_a_report_of_format_version_1_is_refused(report: Report) -> None:
    old = report.model_dump(mode="json")
    old["format_version"] = 1
    old.pop("conditions")
    with pytest.raises(ValidationError):
        Report.model_validate(old)


def test_a_report_of_the_last_alpha_is_refused_by_its_number(report: Report) -> None:
    """Layout 6 is layout 7 with ``tau_status`` in the statistics; the numbers are the same."""
    old = report.model_dump(mode="json")
    old["format_version"] = 6
    old["statistics"]["tau_status"] = "provisional"
    with pytest.raises(ValidationError, match=r"format_version\n  Input should be 7"):
        Report.model_validate(old)


def test_a_condition_dropped_by_a_merge_is_a_warning_not_a_row(fit: FitResult) -> None:
    built = build_report(fit, title="t", dropped_conditions=("temperature", "pressure"))
    assert built.conditions == ()
    dropped = [w for w in built.warnings if w.kind == "condition_dropped"]
    assert [w.message for w in dropped] == [
        f"the condition {name} differs between the merged scans and is not in the conditions table"
        for name in ("temperature", "pressure")
    ]
    assert built.warnings[-2:] == tuple(dropped)
    multiline = build_report(fit, title="t", dropped_conditions=("a\nb",))
    assert "a b" in multiline.warnings[-1].message


def test_a_dropped_name_is_checked_and_repeats_are_left_out(fit: FitResult) -> None:
    once = build_report(fit, title="t", dropped_conditions=("a", "A", "a"))
    assert [w.kind for w in once.warnings].count("condition_dropped") == 1
    with pytest.raises(ReportError, match=r"empty name.*Next step: "):
        build_report(fit, title="t", dropped_conditions=(" ",))
    with pytest.raises(ReportError, match=r"both in the table and dropped.*Next step: "):
        build_report(
            fit,
            title="t",
            conditions=(TEMPERATURE,),
            result_hash=RESULT_HASH,
            dropped_conditions=("Temperature",),
        )


def test_a_static_subtraction_is_a_flag_in_the_report(fit: FitResult) -> None:
    """The flag is the last warning, in the Report and in all four renderings."""
    declared = DeclaredSubtraction(method="snip", program="Athena", version="0.9.26")
    flag = static_subtraction_flag(fit.request.model, declared)
    assert flag is not None
    plain = build_report(fit, title="t", units=UNITS, dropped_conditions=("temperature",))
    built = build_report(
        fit, title="t", units=UNITS, dropped_conditions=("temperature",), static_subtraction=flag
    )
    assert built.warnings[:-1] == plain.warnings
    assert built.warnings[-1] == ReportWarning(
        kind="static_background_subtraction", message=flag.message
    )
    assert "snip" in built.warnings[-1].message
    index = len(built.warnings) - 1
    html_facts, _ = facts_from_html(render_html(built))
    found = [
        facts_from_markdown(render_markdown(built)),
        html_facts,
        facts_from_notebook(render_notebook(built)),
        expected_facts(Report.model_validate_json(render_json(built))),
    ]
    for facts in found:
        assert facts == expected_facts(built)
        assert facts[f"Warnings/{index}/kind"] == "static_background_subtraction"
        assert facts[f"Warnings/{index}/message"] == flag.message


def test_no_static_subtraction_leaves_the_report_unchanged(fit: FitResult) -> None:
    default = build_report(fit, title="t", units=UNITS)
    explicit = build_report(fit, title="t", units=UNITS, static_subtraction=None)
    assert explicit == default
    assert "static_background_subtraction" not in {w.kind for w in default.warnings}


def test_the_static_subtraction_message_is_one_line(fit: FitResult) -> None:
    declared = DeclaredSubtraction(method="snip", program="a\nb", version="1")
    flag = static_subtraction_flag(fit.request.model, declared)
    assert flag is not None
    built = build_report(fit, title="t", static_subtraction=flag)
    assert "a b" in built.warnings[-1].message
    assert "\n" not in built.warnings[-1].message


TAIL_HALF_WIDTH = 6.0
"""Points farther than this from the true centre (5 peak widths, eV) form the static tails."""


def _tail_line_subtracted(joint: FitResult, declared: DeclaredSubtraction | None) -> FitRequest:
    """Return the request of the same data with a straight line through its tails subtracted.

    The line is the least-squares fit (`numpy.polyfit`, degree 1) to the points farther than
    `TAIL_HALF_WIDTH` from the true centre; it is subtracted before the fit, and the peak is
    fitted alone, so no background is fitted jointly.

    Args:
        joint (FitResult): The joint fit whose data and settings are reused.
        declared (DeclaredSubtraction | None): The declaration the data carry, or None for
            subtracted data whose subtraction is not declared.

    Returns:
        FitRequest: The peak-only request on the statically subtracted data.
    """
    x = np.asarray(joint.request.data.x)
    y = np.asarray(joint.request.data.y)
    tails = np.abs(x - TRUTH[CENTER]) > TAIL_HALF_WIDTH
    slope, intercept = np.polyfit(x[tails], y[tails], 1)
    data = FitData(
        x=joint.request.data.x,
        y=tuple(float(v) for v in y - (slope * x + intercept)),
        sigma=joint.request.data.sigma,
        static_subtraction=declared,
        axis_unit="1",
        value_unit="1",
    )
    return FitRequest(
        model=FitModel(components=(PEAK,)), data=data, settings=joint.request.settings
    )


def _static_flags(report: Report) -> int:
    """Count the warnings of kind `static_background_subtraction` in a report.

    Args:
        report (Report): The built report.

    Returns:
        int: The number of static-subtraction warnings; a doubled warning counts twice.
    """
    return sum(w.kind == "static_background_subtraction" for w in report.warnings)


TAIL_LINE = DeclaredSubtraction(method="linear", program="TailFitter", version="3.1.4")
"""The declaration of the tail-line subtraction: a program name found nowhere else in a report."""


def test_a_static_subtraction_is_flagged_once_and_a_joint_fit_never(fit: FitResult) -> None:
    """Declared subtracted data give 1 flag; undeclared or jointly fitted, 0.

    Every arm runs the report step (`ReportBuild`), the path of every door: the step fits the
    request and reads the flag from the declaration on its data. The declared and undeclared
    arms are the same subtracted data, so only the declaration tells them apart; the joint
    arm fits the unsubtracted data with the line as a model component.
    """
    declared = ReportBuild(request=_tail_line_subtracted(fit, TAIL_LINE), title="t").run()
    undeclared = ReportBuild(request=_tail_line_subtracted(fit, None), title="t").run()
    units = tuple(ParameterUnit(name=name, unit=unit) for name, unit in UNITS.items())
    joint = ReportBuild(request=fit.request, title="t", units=units).run()
    assert _static_flags(declared) == 1
    assert _static_flags(undeclared) == 0
    assert _static_flags(joint) == 0
    (flagged,) = (w for w in declared.warnings if w.kind == "static_background_subtraction")
    assert "by linear" in flagged.message
    assert "TailFitter" in flagged.message
    assert "3.1.4" in flagged.message
    assert flagged.message.endswith("no background is fitted jointly with the peaks")
    assert declared.warnings[:-1] == undeclared.warnings


def test_notes_are_copied_as_given_and_change_the_content_digest(
    fit: FitResult, report: Report
) -> None:
    note = Note(text="a\r\nb  \u00a0\n", source="user")
    built = build_report(fit, title="Gaussian on a line", units=UNITS, notes=(note,))
    assert built.notes == (note,)
    assert built.notes[0].text == "a\r\nb  \u00a0\n"
    assert report.notes == ()
    assert content_digest(built) != content_digest(report)
    again = build_report(fit, title="Gaussian on a line", units=UNITS, notes=(note,))
    assert content_digest(again) == content_digest(built)


def _recipe_fit(tmp_path: Path, *, smoothed: bool) -> tuple[FitResult, tuple[FilterResponse, ...]]:
    """Regrid a raw signal, smooth it if asked, fit it and read the recipe's filter responses.

    Returns:
        tuple[FitResult, tuple[FilterResponse, ...]]: The fit and the |H(f)| sections of its
            recipe.
    """
    store = ObjectStore(root=tmp_path / "store")
    workspace = Workspace(store=store, plans=PlanStore(root=tmp_path / "plans"))
    axis = np.linspace(700.0, 720.0, 201)
    values = 50.0 * np.exp(-0.5 * ((axis - 710.0) / 1.5) ** 2) + 0.2 * (axis - 700.0)
    values = values + np.random.default_rng(7).normal(0.0, 0.5, axis.size)
    raw = prep_raw(axis, values)
    workspace = workspace.with_document(raw)
    regrid = Regrid(
        source=content_hash(raw),
        method="linear",
        target=UniformAxis(start=701.0, stop=719.0, step=0.1),
    )
    workspace, output = workspace.run(regrid)
    signal = document_of(output)
    if smoothed:
        smooth = Smooth(source=content_hash(signal), method=SavitzkyGolay(window=9, polyorder=2))
        workspace, output = workspace.run(smooth)
        signal = document_of(output)
    assert isinstance(signal, PreparedSignal)
    lineage = lineage_of(signal, workspace)
    assert isinstance(lineage, Lineage)
    filters = filter_responses(lineage.recipe.steps, documents_on_path(lineage, workspace))
    result = fit_spectrum(FitRequest(model=FILTER_MODEL, data=fit_data_from_signal(signal)))
    return result, filters


@pytest.mark.parametrize("recipe", ["smooth", "no-filter"])
def test_filter_response_shown_exactly_when_a_filter_is_in_the_recipe(
    tmp_path: Path, recipe: str
) -> None:
    smoothed = recipe == "smooth"
    result, filters = _recipe_fit(tmp_path, smoothed=smoothed)
    report = build_report(result, title="Filtered fit", filters=filters)
    markdown, html_text = render_markdown(report), render_html(report)
    loaded = json.loads(render_json(report))
    if not smoothed:
        assert filters == ()
        assert report.filter_responses == ()
        assert "filter_responses" not in loaded
        assert "Filter response" not in markdown
        assert "Filter magnitude" not in html_text
        return
    (section,) = report.filter_responses
    assert section.step_kind == "smooth"
    assert section.method == "savitzky_golay"
    assert isinstance(section.response, FirResponse)
    w, h = scipy_signal.freqz(section.response.b, worN=512, fs=1.0 / 0.1)
    floor = 1e-15 * float(np.max(np.abs(h)))
    (stored,) = loaded["filter_responses"]
    np.testing.assert_allclose(stored["magnitude"], np.abs(h), rtol=1e-9, atol=floor)
    np.testing.assert_allclose(stored["frequency"], w, rtol=1e-9, atol=0.0)
    assert stored["frequency_unit"] == {"kind": "reciprocal", "of": "eV"}
    html_facts, _ = facts_from_html(html_text)
    heading = f"Filter magnitude, step {section.position}"
    for facts in (
        facts_from_markdown(markdown),
        facts_from_notebook(render_notebook(report)),
        html_facts,
    ):
        shown = [float(facts[f"{heading}/{k}/magnitude"]) for k in range(512)]
        np.testing.assert_allclose(shown, np.abs(h), rtol=1e-9, atol=floor)
        assert facts[f"Filter response, step {section.position}/method"] == "savitzky_golay"
    assert Report.model_validate_json(render_json(report)) == report


def test_filter_responses_change_the_content_digest(tmp_path: Path) -> None:
    result, filters = _recipe_fit(tmp_path, smoothed=True)
    plain = build_report(result, title="Filtered fit")
    shown = build_report(result, title="Filtered fit", filters=filters)
    assert content_digest(plain) != content_digest(shown)
    assert "filter_responses" not in json.loads(render_json(plain))


def test_every_form_of_filter_response_renders_the_same_facts(fit: FitResult) -> None:
    source = FilterSource(
        position=0, step_kind="smooth", method="moving_average", zero_phase=True, interior_only=True
    )
    sections = (
        filter_response(FirResponse(b=(0.25, 0.5, 0.25)), source=source),
        filter_response(
            IirResponse(b=(0.5,), a=(1.0, -0.5)),
            source=source.model_validate({**source.model_dump(), "position": 1}),
            step=0.5,
            axis_unit="eV",
        ),
        filter_response(
            SosResponse(sections=((1.0, 0.0, 0.0, 1.0, -0.25, 0.0),)),
            source=source.model_validate({**source.model_dump(), "position": 2}),
        ),
    )
    report = build_report(fit, title="Forms", filters=sections)
    html_facts, _ = facts_from_html(render_html(report))
    want = expected_facts(report)
    assert want["Filter magnitude, step 0/0/frequency"] == "not available"
    assert want["Filter response, step 2/coefficients"] == "1"
    assert want["Filter response, step 1/frequency_unit"] == "1/eV"
    for found in (
        facts_from_markdown(render_markdown(report)),
        facts_from_notebook(render_notebook(report)),
        html_facts,
    ):
        assert found == want
    assert Report.model_validate_json(render_json(report)) == report


def _figure() -> FigureSpec:
    """Build one small resolved figure.

    Returns:
        FigureSpec: A one-panel line figure.
    """
    axis = AxisSpec(label="x", unit="eV", lo=0.0, hi=1.0, ticks=(0.0, 1.0), tick_labels=("a", "b"))
    line = Line(x=(0.0, 1.0), y=(0.0, 1.0), color="#0072b2")
    return FigureSpec(
        width_mm=120.0,
        height_mm=80.0,
        row_ratios=(1.0,),
        panels=(Panel(x=axis, y=axis, layers=(line,)),),
        target_id="neutral",
        target_version="1",
        font_size_pt=8.0,
        line_width_pt=1.0,
        description="a figure",
    )


def test_figures_are_left_out_when_empty_and_round_trip_when_given(report: Report) -> None:
    assert report.figures == ()
    assert "figures" not in json.loads(render_json(report))
    assert Report.model_validate_json(render_json(report)) == report
    shown = Report.model_validate({**report.model_dump(), "figures": (_figure(),)})
    loaded = json.loads(render_json(shown))
    assert len(loaded["figures"]) == 1
    assert Report.model_validate_json(render_json(shown)) == shown
    assert content_digest(shown) != content_digest(report)


@pytest.mark.parametrize("given", [True, False], ids=["errors", "no-errors"])
def test_a_chi2_is_shown_exactly_when_the_data_came_with_errors(given: bool) -> None:  # noqa: FBT001  a test case
    """With errors every number stays as the engine gives it; without them only rss is shown."""
    x = np.linspace(0.0, 10.0, 41)
    y = 5.0 + np.random.default_rng(2).normal(0.0, 0.1, x.size)
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(0.1,) * x.size if given else None,
        axis_unit="eV",
        value_unit="counts",
    )
    level = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=4.0)),))
    result = fit_spectrum(FitRequest(model=level, data=data))
    report = build_report(result, title="t")
    numbers, check = report.statistics, result.stationarity
    assert check.chi2 is not None
    assert (numbers.rss, numbers.chi2) == (result.outcome.rss, check.chi2)
    assert numbers.reduced_chi2 == (check.chi2 / result.outcome.dof if given else None)
    told = [w.message for w in report.warnings if w.kind == "reduced_chi2_unavailable"]
    assert len(told) == (0 if given else 1)
    assert Report.model_validate_json(render_json(report)) == report
    for text in (render_markdown(report), statistics_csv(report)):
        rows = [re.split(r"[ |,]+", line) for line in text.splitlines()]
        assert sum("chi2" in row for row in rows) == (1 if given else 0)
        assert sum("rss" in row[:3] for row in rows) == 1
        assert sum("reduced_chi2" in row for row in rows) == 1
    shown = [row.label for row in report_view(report).rows]
    assert ("χ²" in shown, "sum of squares" in shown) == (given, not given)
