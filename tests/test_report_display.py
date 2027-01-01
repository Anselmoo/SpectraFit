"""A report shows as readable text in a terminal and as tables in Jupyter, not as a model repr."""

import re

import pytest
from tests.report_facts import in_cell
from tests.report_fit import UNITS, gaussian_fit, pinned_report

from spectrafit.report.build import build_report
from spectrafit.report.model import Report
from spectrafit.report.renderers import render_html

TITLE = "Gaussian peak"


@pytest.fixture(scope="module")
def report() -> Report:
    return build_report(gaussian_fit(), title=TITLE, units=UNITS)


def test_the_fixture_has_values_with_a_sigma(report: Report) -> None:
    assert any("±" in row.text for row in report.parameters)


def test_str_is_the_markdown_with_the_warnings_first(report: Report) -> None:
    text = str(report)
    assert text.startswith(f"# {TITLE}\n\n## Warnings\n")
    for row in report.parameters:
        value, unit = in_cell(row.text, row.unit)
        assert f"| {row.name} | {value} |" in text
        assert f"| {unit} |" in text
    assert "QQPair(" not in text
    assert "Report(" not in text
    assert text.index("## Warnings") < text.index("## Parameters") < text.index("Q-Q")


def test_repr_markdown_is_the_same_readable_text(report: Report) -> None:
    markdown = report._repr_markdown_()
    assert markdown.startswith(f"# {TITLE}\n\n## Warnings\n")
    assert markdown == str(report)


def _style_selectors(fragment: str) -> list[str]:
    """Read every selector of the ``style`` elements of a fragment.

    Args:
        fragment (str): The HTML fragment.

    Returns:
        list[str]: The selectors, one rule per line of each sheet.
    """
    selectors: list[str] = []
    for sheet in re.findall(r"<style>(.*?)</style>", fragment, flags=re.DOTALL):
        for line in sheet.strip().splitlines():
            selectors.extend(s.strip() for s in line.split("{", 1)[0].split(","))
    return selectors


def test_repr_html_is_a_fragment_with_every_parameter(report: Report) -> None:
    fragment = report._repr_html_()
    body = fragment[fragment.index('<div class="sf-report">') :]
    assert body.startswith(f'<div class="sf-report">\n<h1>{TITLE}</h1>\n')
    assert '<section data-section="parameters">\n<h2>Parameters</h2>\n<p>Each parameter' in body
    for row in report.parameters:
        assert f"<td>{row.name}</td>" in fragment
        value, unit = in_cell(row.text, row.unit)
        assert f'<td class="num">{value}</td>' in fragment
        assert f"<td>{unit}</td>" in fragment
    for whole_document in ("<html", "<body", "<!DOCTYPE"):
        assert whole_document not in fragment
    assert all(s.startswith(".sf-report") for s in _style_selectors(fragment))
    assert "QQPair(" not in fragment


def test_repr_html_styles_only_its_own_div(report: Report) -> None:
    fragment = report._repr_html_()
    assert fragment.startswith("<style>\n.sf-report{")
    assert fragment.count("<style") == 1
    assert fragment.endswith("</div>\n")
    selectors = _style_selectors(fragment)
    assert selectors
    assert all(s == ".sf-report" or s.startswith(".sf-report ") for s in selectors)


def test_warnings_and_number_columns_are_marked_for_the_style(report: Report) -> None:
    fragment = report._repr_html_()
    assert '<section data-section="warnings">' in fragment
    assert '<section data-section="statistics">' in fragment
    assert fragment.count("</section>") == fragment.count("<section ")


def test_a_warning_kind_is_a_badge_in_its_cell_with_the_message_unchanged() -> None:
    warned = pinned_report(warning=True)
    (warning,) = warned.warnings
    row = (
        f'<tr><td><span class="sf-badge">{warning.kind}</span></td><td>{warning.message}</td></tr>'
    )
    assert row in render_html(warned)
    assert row in warned._repr_html_()


def test_repr_stays_the_model_repr(report: Report) -> None:
    assert repr(report).startswith("Report(format_version=7, title='Gaussian peak'")
