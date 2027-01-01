"""The notebook form of the five result types: short text, stored outputs, fallback.

``tests/golden/notebook/results.ipynb`` holds the outputs of the five top-level results as a
saved notebook does, so a viewer without a kernel shows them. Rewrite it after a wanted change
with ``uv run python -c "from tests.test_notebook_repr import GOLDEN, golden_text;
GOLDEN.write_text(golden_text())"``.
"""

import functools
import json
import re
import sys
from pathlib import Path
from typing import ClassVar, Final

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, JsonValue
from tests.batch_fixtures import items, template
from tests.report_fit import AMPLITUDE, CENTER, hand_built, pinned_report

from spectrafit.fitting.batch import run_batch
from spectrafit.fitting.types import FitResult, FittedParameter
from spectrafit.notebook import MimeBundle, Row, View, mime_bundle, register_view
from spectrafit.notebook.views import PLAIN_COLUMNS, PLAIN_LINES
from spectrafit.show.build import build
from spectrafit.show.draft import AxisDraft, FigureDraft, LineDraft, PanelDraft
from spectrafit.show.spec import FigureSpec

GOLDEN: Final = Path(__file__).parent / "golden" / "notebook" / "results.ipynb"
SVG: Final = "image/svg+xml"
EXTERNAL: Final = re.compile(
    r"""<(?:script|link|iframe|object|embed)\b|@import|url\(\s*['"]?(?!\#|data:)"""
    r"""|\b(?:src|href|xlink:href)\s*=\s*['"](?!\#|data:)""",
)
"""What makes a browser fetch something: a loading element, a CSS load, a non-local link."""
MORE_ROWS: Final = re.compile("… ([0-9]+) more rows")
MORE_LEFT: Final = re.compile("… ([0-9]+) more (?:rows|lines)")
ID: Final = re.compile(r"sha256:[0-9a-f]{64}|(?<![0-9A-Za-z])[0-9A-HJKMNP-TV-Z]{26}(?![0-9A-Za-z])")


@functools.cache
def _fit() -> FitResult:
    """A hand-built fit whose endpoint is not stationary, so it carries a warning.

    Returns:
        FitResult: A result of the stub engine.
    """
    cells = (
        FittedParameter(name=AMPLITUDE, value=50.0, engine_sigma=0.125, vary=True),
        FittedParameter(name=CENTER, value=710.5, engine_sigma=None, vary=False),
    )
    return hand_built(cells, passed=False)


def _figure() -> FigureSpec:
    axis_x = AxisDraft(label="energy", unit="eV")
    axis_y = AxisDraft(label="intensity", unit="counts")
    layer = LineDraft(x=(0.0, 1.0, 2.0), y=(1.0, 3.0, 2.0))
    panel = PanelDraft(x=axis_x, y=axis_y, layers=(layer,))
    return build(FigureDraft(panels=(panel,), description="a measured line"))


@functools.cache
def results() -> tuple[BaseModel, ...]:
    """One instance of each of the five top-level result types, with fixed numbers.

    Returns:
        tuple[BaseModel, ...]: FitResult, UncertaintyResult, ResultsTable, Report, FigureSpec.
    """
    table = run_batch(items(2), template())
    rows = tuple(row.model_copy(update={"result": _fit()}) for row in table.rows)
    return (
        _fit(),
        _fit().uncertainty,
        table.model_copy(update={"rows": rows}),
        pinned_report(warning=True),
        _figure(),
    )


def _bundle(model: BaseModel) -> MimeBundle:
    bundle = mime_bundle(model)
    assert bundle is not None
    return bundle


def golden_text() -> str:
    """Give the text of the golden notebook: one code cell per result, with its outputs.

    The embedded response JSON is left out: it holds run ids, which differ from run to run.

    Returns:
        str: The notebook as nbformat 4.5 JSON.
    """
    cells: list[JsonValue] = []
    for number, model in enumerate(results(), start=1):
        data: dict[str, JsonValue] = {"text/plain": _bundle(model).plain}
        data["text/html"] = _bundle(model).html
        svg = _bundle(model).svg
        if svg is not None:
            data[SVG] = svg
        output = {"output_type": "execute_result", "execution_count": number}
        cells.append(
            {
                "cell_type": "code",
                "id": type(model).__name__,
                "execution_count": number,
                "metadata": {},
                "source": "# a result; its outputs are below",
                "outputs": [{**output, "data": data, "metadata": {}}],
            }
        )
    notebook = {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


class _Output(BaseModel):
    model_config = ConfigDict(extra="ignore")

    data: dict[str, str]


class _Cell(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    outputs: tuple[_Output, ...]


class _Notebook(BaseModel):
    model_config = ConfigDict(extra="ignore")

    cells: tuple[_Cell, ...]


def _stored() -> dict[str, dict[str, str]]:
    notebook = _Notebook.model_validate_json(GOLDEN.read_text(encoding="utf-8"))
    return {cell.id: cell.outputs[0].data for cell in notebook.cells}


def test_the_text_of_each_result_is_the_stored_one_and_fits_40_lines_and_100_columns() -> None:
    stored = _stored()
    assert sorted(stored) == sorted(type(model).__name__ for model in results())
    for model in results():
        plain = _bundle(model).plain
        assert plain == stored[type(model).__name__]["text/plain"]
        assert len(plain.splitlines()) <= PLAIN_LINES
        assert max(map(len, plain.splitlines())) <= PLAIN_COLUMNS


def test_the_stored_notebook_holds_an_svg_for_every_figure() -> None:
    stored = _stored()
    figures = [model for model in results() if isinstance(model, FigureSpec)]
    assert len(figures) == 1
    for figure in figures:
        data = stored[type(figure).__name__]
        assert "<svg" in data[SVG]
        assert data[SVG].count("</svg>") == 1
    assert [name for name, data in stored.items() if SVG in data] == ["FigureSpec"]


def test_the_html_of_each_result_requests_nothing_and_shows_no_id() -> None:
    for model in results():
        markup = _bundle(model).html
        assert EXTERNAL.search(markup) is None, type(model).__name__
        assert ID.search(markup) is None, type(model).__name__


@pytest.mark.parametrize(
    "markup",
    [
        '<script src="x.js">',
        "<img src='https://example.org/a.png'>",
        '<a href="http://example.org">',
        '<div style="background: url(https://example.org/a.png)">',
        "@import 'a.css'",
    ],
)
def test_the_scan_finds_each_planted_request(markup: str) -> None:
    assert EXTERNAL.search(markup) is not None


def test_widget_missing_degrades(monkeypatch: pytest.MonkeyPatch) -> None:
    present = {type(model).__name__: _bundle(model).plain for model in results()}
    assert not any("widget" in plain for plain in present.values())
    monkeypatch.setitem(sys.modules, "anywidget", None)
    monkeypatch.delitem(sys.modules, "spectrafit.show.widget", raising=False)
    for model in results():
        bundle = _bundle(model)
        assert bundle.plain.strip()
        assert bundle.html.strip()
        if isinstance(model, FigureSpec):
            (line,) = [row for row in bundle.plain.splitlines() if "widget" in row]
            assert "anywidget does not import" in line
            assert bundle.svg is not None
            assert "<svg" in bundle.html
        else:
            assert bundle.plain == present[type(model).__name__]
    assert "the endpoint is not stationary" in _bundle(results()[0]).plain
    assert "χ²" in _bundle(results()[0]).html


class _Lines(BaseModel):
    """A test model whose view holds as many body and warning rows as it says."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    body: int
    warnings: int
    width: int = 1


def _lines_view(lines: _Lines) -> View:
    body = tuple(Row(label="", text=f"row {number}") for number in range(lines.body))
    kept = tuple(
        Row(label="warning", text=f"W{number} " + "word " * lines.width)
        for number in range(lines.warnings)
    )
    return View(title="Lines", rows=body + kept, keep=len(kept), bounded=True)


register_view(_Lines, _lines_view)


@pytest.mark.parametrize(
    ("body", "shown", "cut"),
    [(38, 39, None), (39, 40, None), (40, 40, "  … 2 more lines")],
)
def test_the_line_limit_counts_the_title(body: int, shown: int, cut: str | None) -> None:
    lines = _bundle(_Lines(body=body, warnings=0)).plain.splitlines()
    assert len(lines) == shown
    assert (lines[-1] == cut) is (cut is not None)


def test_a_long_view_keeps_every_warning() -> None:
    lines = _bundle(_Lines(body=60, warnings=3)).plain.splitlines()
    assert len(lines) == PLAIN_LINES
    assert [line.split()[1] for line in lines[-3:]] == ["W0", "W1", "W2"]
    assert lines[-4].endswith("more lines")


def test_more_warnings_than_lines_are_all_shown() -> None:
    plain = _bundle(_Lines(body=5, warnings=45)).plain
    assert all(f"W{number} " in plain for number in range(45))
    assert "… 5 more lines" in plain


@given(body=st.integers(0, 60), warnings=st.integers(0, 4), width=st.integers(1, 80))
def test_every_line_is_narrow_and_each_warning_keeps_its_words(
    body: int, warnings: int, width: int
) -> None:
    plain = _bundle(_Lines(body=body, warnings=warnings, width=width)).plain
    lines = plain.splitlines()
    assert max(map(len, lines)) <= PLAIN_COLUMNS
    words = " ".join(plain.split())
    for number in range(warnings):
        assert f"warning: W{number} " + " ".join(["word"] * width) in words
    assert len(lines) <= PLAIN_LINES


def test_a_wrapped_warning_breaks_between_words_only() -> None:
    message = "the x-axis " + "well-conditioned " * 20

    class _Hyphens(BaseModel):
        pass

    row = Row(label="warning", text=message)
    register_view(_Hyphens, lambda _: View(title="T", rows=(row,), keep=1, bounded=True))
    plain = _bundle(_Hyphens()).plain
    assert max(map(len, plain.splitlines())) <= PLAIN_COLUMNS
    assert message.strip() in " ".join(plain.split())


def _wide_fit(count: int, *, passed: bool = True) -> FitResult:
    cells = tuple(
        FittedParameter(name=f"g.p{number}", value=1.0, engine_sigma=None, vary=False)
        for number in range(count)
    )
    return hand_built(cells, passed=passed)


@pytest.mark.parametrize("count", [25, 45, 60])
def test_a_real_result_over_the_limit_counts_every_row_it_leaves_out(count: int) -> None:
    lines = _bundle(_wide_fit(count, passed=False)).plain.splitlines()
    assert len(lines) <= PLAIN_LINES
    assert "the endpoint is not stationary" in lines[-1]
    shown = sum(line.startswith("    g.p") for line in lines)
    counts = [int(found[1]) for line in lines if (found := MORE_LEFT.search(line))]
    assert shown + sum(counts) >= count
    assert bool(counts) is (shown < count)


def test_the_text_and_the_html_count_the_same_rows_left_out() -> None:
    bundle = _bundle(_wide_fit(60))
    (in_text,) = MORE_ROWS.findall(bundle.plain)
    assert MORE_ROWS.findall(bundle.html) == [in_text]


def test_a_row_count_survives_a_cut_for_wrapped_lines() -> None:
    body = tuple(Row(label="", text=f"row {number} " + "word " * 30) for number in range(30))
    counter = Row(label="", text="… 7 more rows")

    class _Wrapped(BaseModel):
        pass

    register_view(_Wrapped, lambda _: View(title="T", rows=(*body, counter), bounded=True))
    lines = _bundle(_Wrapped()).plain.splitlines()
    assert len(lines) == PLAIN_LINES
    assert lines[-1].strip() == "… 7 more rows"
    assert lines[-2].endswith("more lines")
