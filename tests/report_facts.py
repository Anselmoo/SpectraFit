"""Read the facts back out of each rendering of a report, without the renderers' own code.

A fact is a key and the text a reader sees: ``title``, ``Parameters/0/name``,
``Statistics/rss``, ``Warnings/0/kind``, ``Provenance/request_digest``, ``Metadata/door``.
`expected_facts` derives the set from the model with the rule the renderers state; each
`facts_from_*` function parses one rendering. Equal sets show the four formats differ only in
presentation.
"""

import html.parser
import re
from typing import override

from pydantic import BaseModel, ConfigDict

from spectrafit.report.model import Report
from spectrafit.report.renderers import (
    Scalar,
    audit_rows,
    break_rows,
    filter_rows,
    magnitude_rows,
    note_rows,
    residual_rows,
    validation_rows,
)

type Table = tuple[tuple[str, ...], list[tuple[str, ...]]]
"""Column names and rows of one table."""

type Facts = dict[str, str]

_UNESCAPE = re.compile(r"\\([\\`*_\[\]<>|&#~$])")
INDEXED = (
    "Parameters",
    "Derived quantities",
    "Validation characteristics",
    "Conditions",
    "Warnings",
    "Residual Q-Q",
    "Method breaks",
    "Audit notes",
)
INDEXED_PREFIXES = ("Filter magnitude, step ",)


def scalar(value: Scalar) -> str:
    """Apply the stated rule: repr of a float, str of the rest, ``not available`` for None.

    Args:
        value (Scalar): A statistics or provenance value.

    Returns:
        str: The text a human rendering shows.
    """
    if value is None:
        return "not available"
    return repr(value) if isinstance(value, float) else str(value)


def in_cell(text: str, unit: str) -> tuple[str, str]:
    """Apply the stated rule: a unit stands in its column, with its prefix, and not in the value.

    Args:
        text (str): The text of a row, such as ``123.4 ± 2.1 ns (conditional on a)``.
        unit (str): The unit of the row.

    Returns:
        tuple[str, str]: The text without the unit, and the unit it showed.
    """
    if unit in {"", "1"}:
        return text, unit
    for at in range(len(text)):
        for prefix in ("", *"yzafpnµmkMGTPEZY"):
            head, shown = text[:at], prefix + unit
            rest = text[at:].removeprefix(f" {shown}")
            if rest != text[at:] and (rest == "" or rest.startswith(" (")):
                return head + rest, shown
    return text, unit


def _filter_and_audit_facts(report: Report) -> Facts:
    """Derive the facts of the filter responses and the consistency audit.

    Args:
        report (Report): The report.

    Returns:
        Facts: The facts of those sections.
    """
    facts: Facts = {}
    for filtered in report.filter_responses:
        described = f"Filter response, step {filtered.position}"
        for name, text in filter_rows(filtered):
            facts[f"{described}/{name}"] = text
        grid = f"Filter magnitude, step {filtered.position}"
        for i, cells in enumerate(magnitude_rows(filtered)):
            columns = ("cycles_per_sample", "frequency", "magnitude")
            facts.update({f"{grid}/{i}/{c}": cell for c, cell in zip(columns, cells, strict=True)})
    for name, text in audit_rows(report.audit):
        facts[f"Consistency audit/{name}"] = text
    for i, cells in enumerate(break_rows(report.audit)):
        columns = ("kind", "before", "after", "position", "crosses")
        facts.update(
            {f"Method breaks/{i}/{c}": cell for c, cell in zip(columns, cells, strict=True)}
        )
    for i, cells in enumerate(note_rows(report.audit)):
        columns = ("kind", "concerns", "runs")
        facts.update({f"Audit notes/{i}/{c}": cell for c, cell in zip(columns, cells, strict=True)})
    return facts


def _validation_facts(report: Report) -> Facts:
    """Derive the facts of the method validation.

    Args:
        report (Report): The report.

    Returns:
        Facts: The facts of the section; none for a report without one.
    """
    if report.validation is None:
        return {}
    facts = {f"Method validation/{name}": text for name, text in validation_rows(report.validation)}
    for i, row in enumerate(report.validation.rows):
        at = f"Validation characteristics/{i}"
        facts[f"{at}/name"] = row.name
        facts[f"{at}/value"], facts[f"{at}/unit"] = in_cell(row.text, row.unit)
        facts[f"{at}/sigma method"] = row.sigma_method or "none"
    return facts


def _parameter_facts(report: Report) -> Facts:
    """Derive the facts of the parameters.

    Args:
        report (Report): The report.

    Returns:
        Facts: The facts of the table; the robust error and the dependency where a row has them.
    """
    facts: Facts = {}
    for i, row in enumerate(report.parameters):
        facts[f"Parameters/{i}/name"] = row.name
        facts[f"Parameters/{i}/value"], unit = in_cell(row.text, row.unit)
        if row.robust_text is not None:
            bare, shown = in_cell(row.robust_text, row.unit)
            facts[f"Parameters/{i}/robust (HC0)"] = bare if shown == unit else row.robust_text
        if row.dependency_text is not None:
            facts[f"Parameters/{i}/dependency"] = row.dependency_text
        facts[f"Parameters/{i}/unit"] = unit
        facts[f"Parameters/{i}/at bound"] = row.at_bound or "none"
    return facts


def expected_facts(report: Report) -> Facts:
    """Derive the facts of a report from the model.

    Args:
        report (Report): The report.

    Returns:
        Facts: Every fact a rendering must carry.
    """
    facts: Facts = {"title": report.title}
    facts.update(_parameter_facts(report))
    for i, derived in enumerate(report.derived):
        facts[f"Derived quantities/{i}/name"] = derived.name
        value, unit = in_cell(derived.text, derived.unit)
        facts[f"Derived quantities/{i}/value"] = value
        facts[f"Derived quantities/{i}/unit"] = unit
        facts[f"Derived quantities/{i}/conditional on"] = (
            ", ".join(derived.conditional_on) or "none"
        )
    for i, condition in enumerate(report.conditions):
        facts[f"Conditions/{i}/name"] = condition.name
        facts[f"Conditions/{i}/text"] = condition.text
    shown = report.statistics.model_dump()  # a least-squares fit has no deviance to show
    for name in shown.keys() - {"unseen"}:  # the label below says it in words
        facts[f"Statistics/{name}"] = scalar(shown[name])
    facts["Statistics/at_rest_here"] = report.at_rest()
    for i, warning in enumerate(report.warnings):
        facts[f"Warnings/{i}/kind"] = warning.kind
        facts[f"Warnings/{i}/message"] = warning.message
    section = report.residual_diagnostics
    for name, text in residual_rows(section):
        facts[f"Residual diagnostics/{name}"] = text
    for i, pair in enumerate(section.qq):
        facts[f"Residual Q-Q/{i}/theoretical"] = scalar(pair.theoretical)
        facts[f"Residual Q-Q/{i}/sample"] = scalar(pair.sample)
    facts.update(_filter_and_audit_facts(report))
    facts.update(_validation_facts(report))
    for name, value in report.provenance:
        facts[f"Provenance/{name}"] = scalar(value)
    facts["Metadata/format_version"] = str(report.format_version)
    facts["Metadata/door"] = report.door.door
    return facts


def flatten(title: str, tables: dict[str, Table]) -> Facts:
    """Turn parsed tables into facts.

    Args:
        title (str): The title found.
        tables (dict[str, Table]): The tables found, by heading.

    Returns:
        Facts: The facts, keyed like `expected_facts`.
    """
    facts: Facts = {"title": title}
    for heading, (columns, rows) in tables.items():
        for i, row in enumerate(rows):
            if heading in INDEXED or heading.startswith(INDEXED_PREFIXES):
                facts.update(
                    {f"{heading}/{i}/{c}": cell for c, cell in zip(columns, row, strict=True)}
                )
            else:
                facts[f"{heading}/{row[0]}"] = row[1]
    return facts


def _unescape(text: str) -> str:
    return _UNESCAPE.sub(r"\1", text)


def _cells(line: str) -> tuple[str, ...]:
    """Split a markdown row at the pipes that are not escaped, then undo the escapes.

    Args:
        line (str): One table row.

    Returns:
        tuple[str, ...]: The cells, unescaped.
    """
    cells: list[str] = []
    current: list[str] = []
    i = 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line):
            current.append(line[i : i + 2])
            i += 2
            continue
        if line[i] == "|":
            cells.append("".join(current))
            current = []
        else:
            current.append(line[i])
        i += 1
    return tuple(_unescape(cell[1:-1]) for cell in cells[1:])


def facts_from_markdown(text: str) -> Facts:
    """Read the facts of a markdown rendering: the title, then a heading and a body per table.

    The sentence above a table and the one below a parameter table with robust errors are no facts
    of the report; they are read past, and `tests/test_report_render.py` and
    `tests/test_robust_error.py` check them.

    Args:
        text (str): The markdown.

    Returns:
        Facts: The facts found.
    """
    first, *blocks = text.rstrip("\n").split("\n\n")
    tables: dict[str, Table] = {}
    heading = ""
    for block in blocks:
        if block.startswith("## "):
            heading = block.removeprefix("## ")
            assert heading not in tables
            tables[heading] = ((), [])
        elif block.startswith("|"):
            assert tables[heading] == ((), [])
            lines = block.split("\n")
            tables[heading] = (_cells(lines[0]), [_cells(line) for line in lines[2:]])
    title = _unescape(first.removeprefix("# "))
    return flatten(title, tables)


class _Cell(BaseModel):
    model_config = ConfigDict(extra="ignore")

    cell_type: str
    source: list[str]


class _Notebook(BaseModel):
    model_config = ConfigDict(extra="ignore")

    nbformat: int
    nbformat_minor: int
    cells: list[_Cell]


def facts_from_notebook(text: str) -> Facts:
    """Read the facts from the cell sources of a notebook rendering.

    Args:
        text (str): The notebook JSON.

    Returns:
        Facts: The facts found.
    """
    notebook = _Notebook.model_validate_json(text)
    assert (notebook.nbformat, notebook.nbformat_minor) == (4, 4)
    assert {cell.cell_type for cell in notebook.cells} == {"markdown"}
    return facts_from_markdown("\n\n".join("".join(cell.source) for cell in notebook.cells))


class _HtmlFacts(html.parser.HTMLParser):
    """Collect the title, the headings and the table cells of a report page."""

    def __init__(self) -> None:
        super().__init__()
        self.h1: str | None = None
        self.page_title: str | None = None
        self.tables: dict[str, Table] = {}
        self._heading = ""
        self._open: str | None = None
        self._text: list[str] = []
        self._row: list[str] = []
        self._header = False
        self.external: list[str] = []

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"h1", "h2", "td", "th", "title", "style"}:
            self._open, self._text = tag, []
        if tag == "tr":
            self._row = []
        if tag == "thead":
            self._header = True
        if tag == "table":
            self.tables[self._heading] = ((), [])
        self.external.extend(f"{tag}:{k}" for k, _ in attrs if k in {"src", "href"})

    @override
    def handle_data(self, data: str) -> None:
        if self._open is not None:
            self._text.append(data)

    @override
    def handle_endtag(self, tag: str) -> None:
        text = "".join(self._text)
        if tag != self._open:
            if tag == "thead":
                self._header = False
            if tag == "tr":
                _columns, rows = self.tables[self._heading]
                if self._header:
                    self.tables[self._heading] = (tuple(self._row), rows)
                else:
                    rows.append(tuple(self._row))
            return
        self._open = None
        if tag == "h1":
            self.h1 = text
        elif tag == "title":
            self.page_title = text
        elif tag == "h2":
            self._heading = text
            self.tables.setdefault(text, ((), []))
        elif tag in {"td", "th"}:
            self._row.append(text)


def facts_from_html(text: str) -> tuple[Facts, list[str]]:
    """Read the facts of an HTML rendering and the external references it holds.

    Args:
        text (str): The HTML.

    Returns:
        tuple[Facts, list[str]]: The facts and the ``src`` and ``href`` attributes found.
    """
    parser = _HtmlFacts()
    parser.feed(text)
    parser.close()
    assert parser.h1 is not None
    assert parser.page_title == parser.h1
    return flatten(parser.h1, parser.tables), parser.external
