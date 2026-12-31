"""One report model, four renderings that carry the same facts."""

import ast
import html
import json
import re
from pathlib import Path
from typing import get_args

import pytest
from hypothesis import given
from hypothesis import strategies as st
from tests.report_facts import (
    expected_facts,
    facts_from_html,
    facts_from_markdown,
    facts_from_notebook,
)
from tests.report_fit import UNITS, gaussian_fit, hand_built

import spectrafit
from spectrafit.fitting.derived import derived_quantities
from spectrafit.fitting.types import ActiveBound
from spectrafit.model.components import FittedParameter
from spectrafit.notebook import mime_bundle
from spectrafit.project.conditions import Condition
from spectrafit.project.metadata import Note
from spectrafit.project.uncertainty import Sigma
from spectrafit.report.build import build_report
from spectrafit.report.model import ParameterRow, Report, ReportWarning
from spectrafit.report.renderers import (
    NOT_AVAILABLE,
    RENDERERS,
    ReportFormat,
    render_html,
    render_json,
    render_markdown,
    render_notebook,
)

REPORT_SOURCE = Path(spectrafit.__file__).parent / "report"
HUMAN = (render_markdown, render_html, render_notebook)


@pytest.fixture(scope="module")
def report() -> Report:
    return build_report(gaussian_fit(), title="Gaussian | on a <line>", units=UNITS)


def _edge_report() -> Report:
    cells = (
        FittedParameter(name="a.fixed", value=1.5, engine_sigma=None, vary=False),
        FittedParameter(name="a.free", value=2.25, engine_sigma=0.125, vary=True),
        FittedParameter(name="a.zero", value=-3.0, engine_sigma=0.0, vary=True),
        FittedParameter(name="a.edge", value=0.0, engine_sigma=None, vary=True),
    )
    result = hand_built(
        cells, active=(ActiveBound(name="a.edge", side="lower"),), passed=False, dof=0
    )
    return build_report(result, title="Edges", units={"a.free": "eV", "a.fixed": "s"})


def _all_facts(report: Report) -> list[dict[str, str]]:
    html_facts, _ = facts_from_html(render_html(report))
    return [
        facts_from_markdown(render_markdown(report)),
        html_facts,
        facts_from_notebook(render_notebook(report)),
        expected_facts(Report.model_validate_json(render_json(report))),
    ]


@pytest.mark.parametrize("which", ["gaussian", "edges"])
def test_the_four_renderings_carry_the_same_facts(report: Report, which: str) -> None:
    subject = report if which == "gaussian" else _edge_report()
    want = expected_facts(subject)
    for found in _all_facts(subject):
        assert found == want
    assert len(want) > 40


def test_the_facts_include_every_field_the_brief_names() -> None:
    subject = _edge_report()
    facts = expected_facts(subject)
    assert facts["title"] == "Edges"
    assert facts["Parameters/3/at bound"] == "lower"
    assert facts["Parameters/0/at bound"] == "none"
    assert facts["Parameters/1/unit"] == "eV"
    assert facts["Parameters/1/value"] == "2.25 ± 0.13"
    assert "σ not available: zero_sigma" in facts["Parameters/2/value"]
    assert facts["Statistics/reduced_chi2"] == NOT_AVAILABLE
    assert facts["Statistics/stationarity_passed"] == "False"
    assert facts["Statistics/n_evaluations"] == "40"
    assert facts["Statistics/rss"] == "2.5"
    assert facts["Warnings/0/kind"] == "non_stationary_endpoint"
    assert facts["Provenance/engine_name"] == "stub"
    assert set(facts) >= {f"Provenance/{name}" for name in ("request_digest", "epoch")}


def test_the_json_oracle_reads_back_to_an_equal_report(report: Report) -> None:
    assert Report.model_validate_json(render_json(report)) == report
    edge = _edge_report()
    assert Report.model_validate_json(render_json(edge)) == edge
    assert json.loads(render_json(report))["parameters"][0]["value"] == report.parameters[0].value


def test_a_fitted_value_is_shown_only_as_its_text(report: Report) -> None:
    for render in HUMAN:
        shown = render(report)
        for row in report.parameters:
            assert row.text.removesuffix(f" {row.unit}") in shown
            assert row.text not in shown  # the unit stands in its column
            assert repr(row.value) not in shown


def test_the_statistics_show_repr_and_not_available(report: Report) -> None:
    text = render_markdown(report)
    assert f"| rss | {report.statistics.rss!r} |" in text
    assert f"| n_iterations | {report.statistics.n_iterations} |" in text
    assert f"| n_evaluations | {NOT_AVAILABLE} |" in render_markdown(
        report.model_copy(
            update={"statistics": report.statistics.model_copy(update={"n_evaluations": None})}
        )
    )


def test_the_html_is_one_file_with_every_text_escaped(report: Report) -> None:
    page = render_html(report)
    facts, external = facts_from_html(page)
    assert external == []
    assert "<script" not in page
    assert "http" not in re.sub(r"data:font/woff2;base64,[A-Za-z0-9+/=]+", "", page)
    assert facts["title"] == "Gaussian | on a <line>"
    assert "Gaussian | on a &lt;line&gt;" in page
    assert "<line>" not in page
    assert '<meta charset="utf-8">' in page


def test_the_notebook_is_nbformat_4_markdown_cells_without_ids(report: Report) -> None:
    notebook = json.loads(render_notebook(report))
    assert (notebook["nbformat"], notebook["nbformat_minor"]) == (4, 4)
    assert notebook["metadata"] == {}
    cells = notebook["cells"]
    assert [cell["cell_type"] for cell in cells] == ["markdown"] * 11
    assert all(set(cell) == {"cell_type", "metadata", "source"} for cell in cells)
    assert cells[0]["source"] == ["# Gaussian \\| on a \\<line\\>"]


def test_the_empty_warnings_say_so_in_every_format(report: Report) -> None:
    quiet = report.model_copy(update={"warnings": ()})
    assert "No warnings." in render_markdown(quiet)
    assert "No warnings." in render_html(quiet)
    assert "No warnings." in render_notebook(quiet)


_SPECIAL = st.text(alphabet="|<>&`*_\\[]#~$ ab1\"'", min_size=1, max_size=12)
_ANY = st.text(
    alphabet=st.characters(blacklist_categories=("Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp")),
    min_size=1,
    max_size=12,
)
_LINE = st.one_of(_SPECIAL, _ANY).filter(lambda text: text == text.strip())
_UNIT = st.one_of(st.just(""), _LINE)


@given(
    title=_LINE,
    names=st.lists(_LINE, min_size=1, max_size=3, unique=True),
    unit=_UNIT,
    text=_LINE,
    kind=_LINE,
    message=_LINE,
)
def test_special_characters_keep_the_four_fact_sets_equal(  # noqa: PLR0913, PLR0917  # one per strategy
    report: Report, title: str, names: list[str], unit: str, text: str, kind: str, message: str
) -> None:
    rows = tuple(
        ParameterRow(name=name, value=1.0 / (i + 3), vary=True, unit=unit, text=text)
        for i, name in enumerate(names)
    )
    subject = report.model_copy(
        update={
            "title": title,
            "parameters": rows,
            "warnings": (ReportWarning(kind=kind, message=message),),
        }
    )
    subject = Report.model_validate(subject.model_dump())
    want = expected_facts(subject)
    assert want["title"] == title
    for found in _all_facts(subject):
        assert found == want


def test_the_renderers_are_the_four_formats_and_there_is_no_latex() -> None:
    formats = set(get_args(ReportFormat.__value__))
    assert formats == {"markdown", "html", "notebook", "json"}
    assert set(RENDERERS) == formats
    assert not any("latex" in key.lower() or key.lower() == "tex" for key in RENDERERS)
    for module in REPORT_SOURCE.glob("*.py"):
        tree = ast.parse(module.read_text(encoding="utf-8"))
        names = {
            node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef | ast.ClassDef)
        }
        assert not [name for name in names if "latex" in name.lower()], module.name


def test_every_renderer_returns_text_for_the_same_report(report: Report) -> None:
    outputs: dict[ReportFormat, str] = {key: fn(report) for key, fn in RENDERERS.items()}
    assert all(text.endswith("\n") for text in outputs.values())
    assert len(set(outputs.values())) == 4
    assert RENDERERS["json"] is render_json


RESULT_HASH = "sha256:" + "ab" * 32
CONDITIONS = (
    Condition(name="temperature", value=295.15, sigma=0.5, unit="K"),
    Condition(name="a | b", value=1.0, sigma=None, unit=""),
)


def test_conditions_are_a_table_after_the_parameters_only_when_there_are_some(
    report: Report,
) -> None:
    with_conditions = build_report(
        gaussian_fit(), title="t", units=UNITS, conditions=CONDITIONS, result_hash=RESULT_HASH
    )
    for render in HUMAN:
        text = render(with_conditions)
        assert "Conditions" in text
        assert text.index("Parameters") < text.index("Conditions") < text.index("Statistics")
        assert "Conditions" not in render(report)
    markdown = render_markdown(with_conditions)
    assert "| name | text |" in markdown
    assert "| temperature | 295.15 ± 0.50 K |" in markdown
    assert "| a \\| b |" in markdown
    for found in _all_facts(with_conditions):
        assert found == expected_facts(with_conditions)
    assert expected_facts(with_conditions)["Conditions/0/text"] == "295.15 ± 0.50 K"


def test_the_json_rendering_carries_the_condition_numbers_at_full_precision() -> None:
    subject = build_report(
        gaussian_fit(), title="t", units=UNITS, conditions=CONDITIONS, result_hash=RESULT_HASH
    )
    loaded = json.loads(render_json(subject))
    assert loaded["format_version"] == 7
    assert [
        (c["name"], c["value"], c["sigma"], c["unit"], c["provenance"])
        for c in loaded["conditions"]
    ] == [
        ("temperature", 295.15, 0.5, "K", RESULT_HASH),
        ("a | b", 1.0, None, "", RESULT_HASH),
    ]
    assert Report.model_validate_json(render_json(subject)) == subject


NOTE = Note(
    text='A | b <c> & "d" *e* \u00e9\u03c3\n  second line\n\nlast \U0001f600', source="file_note"
)
"""A read-time note with markup characters, a line break, a blank line and non-ASCII text."""


def _markdown_note_lines(markdown: str) -> list[str]:
    """Return the lines of the Notes section of a Markdown rendering, quotes and escapes undone."""
    head = "## Notes\n\nThe notes that are stored with the data, word for word.\n\n"
    block = markdown.split(head, 1)[1].split("\n\n## ", 1)[0]
    lines = [line.removeprefix("> ").removeprefix(">") for line in block.split("\n")]
    return [re.sub(r"\\(.)", r"\1", line) for line in lines]


def test_a_read_time_note_is_unchanged_in_the_report_and_its_renderings() -> None:
    """The note text is byte-identical in the report model and the JSON.

    The three human renderings show the same text, escaped only as their syntax needs. The stored
    record is tested in `tests/test_read_time_note.py`.
    """
    subject = build_report(gaussian_fit(), title="t", units=UNITS, notes=(NOTE,))
    assert subject.notes == (NOTE,)
    assert subject.notes[0].text.encode() == NOTE.text.encode()
    loaded = json.loads(render_json(subject))
    assert [(n["text"], n["source"]) for n in loaded["notes"]] == [(NOTE.text, "file_note")]
    assert Report.model_validate_json(render_json(subject)) == subject
    assert _markdown_note_lines(render_markdown(subject)) == [
        "Note 1 (file_note)",
        *NOTE.text.split("\n"),
    ]
    assert html.escape(NOTE.text) in render_html(subject)
    cells = json.loads(render_notebook(subject))["cells"]
    notes_cell = next(c for c in cells if c["source"][0].startswith("## Notes"))
    assert _markdown_note_lines("".join(notes_cell["source"]))[1:] == NOTE.text.split("\n")


def test_the_notes_come_after_the_conditions_and_in_the_order_given() -> None:
    second = Note(text="second", source="user")
    subject = build_report(
        gaussian_fit(),
        title="t",
        units=UNITS,
        conditions=CONDITIONS,
        result_hash=RESULT_HASH,
        notes=(NOTE, second),
    )
    for render in HUMAN:
        text = render(subject)
        assert text.index("Conditions") < text.index("Notes") < text.index("Statistics")
    assert [n.text for n in subject.notes] == [NOTE.text, "second"]
    assert _markdown_note_lines(render_markdown(subject)) == [
        "Note 1 (file_note)",
        *NOTE.text.split("\n"),
        "",
        "Note 2 (user)",
        "second",
    ]


def test_the_warnings_stand_first_and_a_sentence_stands_above_every_table() -> None:
    subject = build_report(
        gaussian_fit(),
        title="t",
        units=UNITS,
        conditions=CONDITIONS,
        result_hash=RESULT_HASH,
        notes=(NOTE,),
    )
    told = ReportWarning(kind="k", message="m")
    subject = subject.model_copy(update={"warnings": (told,)})
    sections = render_markdown(subject).split("\n## ")[1:]
    assert sections[0].startswith("Warnings\n\nRead these before you use the numbers below.\n\n|")
    page = render_html(subject)
    assert page.index("<h2>Warnings</h2>") < page.index("<h2>Parameters</h2>")
    leads: list[str] = []
    for section in sections:
        heading, lead, *body = section.split("\n\n")
        if not body:
            assert (heading, lead.strip()) == ("Method breaks", "No method breaks.")
            continue
        assert re.fullmatch(r"[A-Z][^|<>\\]*\.", lead)
        assert f"<h2>{heading}</h2>\n<p>{html.escape(lead)}</p>\n" in page
        leads.append(lead)
    assert len(leads) == len(set(leads)) >= 9


def test_a_report_without_warnings_says_so_before_the_numbers(report: Report) -> None:
    quiet = report.model_copy(update={"warnings": ()})
    assert "\n\n## Warnings\n\nNo warnings.\n\n## Parameters\n" in render_markdown(quiet)


def test_a_report_without_notes_has_no_notes_section_and_no_notes_key(report: Report) -> None:
    assert report.notes == ()
    for render in HUMAN:
        assert "Notes" not in render(report)
    assert "notes" not in json.loads(render_json(report))


def test_the_derived_quantities_are_a_table_after_the_parameters(report: Report) -> None:
    """Height, area and FWHM of the peak, each as its value(sigma) text, in every rendering.

    The table sits between the parameters and the statistics, holds one row per quantity of
    `FitResult.derived`, and the JSON keeps the value and the typed sigma at full precision; a
    report of a model without a peak has no such table.
    """
    names = [row.name for row in report.derived]
    assert names == ["g.height", "g.area", "g.fwhm"]
    for render in HUMAN:
        text = render(report)
        derived = text.index("Derived quantities")
        assert text.index("Parameters") < derived < text.index("Statistics")
    markdown = render_markdown(report)
    assert "| name | value | unit | conditional on |" in markdown
    facts = facts_from_markdown(markdown)
    for i, row in enumerate(report.derived):
        assert facts[f"Derived quantities/{i}/name"] == row.name
        assert facts[f"Derived quantities/{i}/value"] == row.text.removesuffix(f" {row.unit}")
        assert facts[f"Derived quantities/{i}/unit"] == row.unit
    loaded = json.loads(render_json(report))
    assert [entry["value"] for entry in loaded["derived"]] == [row.value for row in report.derived]
    assert [entry["sigma"]["value"] for entry in loaded["derived"]] == [
        row.sigma.value for row in report.derived if isinstance(row.sigma, Sigma)
    ]
    bare = report.model_copy(update={"derived": ()})
    assert all("Derived quantities" not in render(bare) for render in HUMAN)
    assert "derived" not in json.loads(render_json(bare))


def test_a_quantity_the_engine_did_not_derive_shows_not_derived_and_its_reason() -> None:
    """A derived quantity without a value is a row with its reason in the report and notebook.

    An engine that derives nothing leaves each quantity of a covered peak without a value and
    with ``NoSigma("not_estimated")``; Markdown, HTML, notebook and the notebook view show
    ``not derived`` with the reason, and the JSON keeps ``null`` and the typed reason.
    """
    fit = gaussian_fit()
    bare = fit.outcome.model_copy(update={"derived": ()})
    missing = derived_quantities(
        fit.request.model,
        bare,
        fit.uncertainty,
        sigmas=fit.sigmas,
        axis_unit="eV",
        value_unit="counts",
    )
    result = fit.model_copy(update={"outcome": bare, "derived": missing})
    report = build_report(result, title="nothing derived", units=UNITS)

    text = "not derived (σ not available: not_estimated)"
    assert [row.text for row in report.derived] == [text] * 3
    for render in HUMAN:
        assert text in html.unescape(render(report))
    loaded = json.loads(render_json(report))
    assert [(d["value"], d["sigma"]["reason"]) for d in loaded["derived"]] == [
        (None, "not_estimated")
    ] * 3
    view = mime_bundle(result)
    assert view is not None
    assert view.plain.count(text) == 3


def test_a_stored_derived_row_is_checked_again_on_load(report: Report) -> None:
    """A report read back refuses a derived row without a value but with a Sigma, or bad marks."""
    loaded = json.loads(render_json(report))
    no_value = json.loads(render_json(report))
    no_value["derived"][0]["value"] = None
    marked = json.loads(render_json(report))
    marked["derived"][0]["sigma"] = {"kind": "no_sigma", "reason": "at_bound"}
    marked["derived"][0]["conditional_on"] = [report.parameters[2].name]
    unsorted = json.loads(render_json(report))
    unsorted["derived"][0]["conditional_on"] = ["z", "a"]

    assert Report.model_validate(loaded) == report
    for bad, words in (
        (no_value, "no value"),
        (marked, "conditional on nothing"),
        (unsorted, "sort"),
    ):
        with pytest.raises(ValueError, match=words):
            Report.model_validate(bad)


def test_a_prefixed_unit_stands_in_the_column_and_an_error_with_another_one_keeps_its_own(
    report: Report,
) -> None:
    """The column shows the prefix of the value; an error in ``ps`` beside ``ns`` stays complete."""
    row = report.parameters[0].model_copy(
        update={"text": "2.50 ± 0.10 ns", "unit": "s", "robust": 2e-10, "robust_text": "200 ps"}
    )
    same = row.model_copy(update={"robust_text": "0.20 ns"})
    subject = report.model_copy(update={"parameters": (row, same)})
    for facts in (
        facts_from_markdown(render_markdown(subject)),
        facts_from_html(render_html(subject))[0],
        facts_from_notebook(render_notebook(subject)),
    ):
        assert [facts[f"Parameters/{i}/value"] for i in (0, 1)] == ["2.50 ± 0.10"] * 2
        assert [facts[f"Parameters/{i}/unit"] for i in (0, 1)] == ["ns", "ns"]
        assert [facts[f"Parameters/{i}/robust (HC0)"] for i in (0, 1)] == ["200 ps", "0.20"]
