"""The registry of notebook views and the mime bundle each one makes.

A view turns one result model into a `View`: a title and rows of label and text, or, for a
figure, the SVG it renders. `mime_bundle` lays the view out as ``text/plain`` and ``text/html``,
adds ``image/svg+xml`` where there is a figure, and embeds the exact `model_dump_json` of the
model, the response the MCP tool returns, under `RESPONSE_MIME`. A model whose type has no
registered view gets no bundle, so the front end falls back to its own repr; `missing_views` names
the steps whose output is in that state, which is how a test finds a step without a view.

Every number a view shows is written by `number_text` or by the report unit's `format_value`
directly; nothing here formats a number another way. Views are registered by type: a model
finds the view of the nearest class in its method resolution order, so one view of a generic
model (`ReportedPreview`) covers each of its parametrisations; `BaseModel` itself never has one.

`install` hands the views to a running IPython shell through its mime-bundle formatter; the shell
is read by attribute, so this package never imports IPython.
"""

import html
import math
import re
import textwrap
from collections.abc import Callable, Iterable
from functools import partial
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.notebook._cells import CellRuns
from spectrafit.notebook._notices import show_notices
from spectrafit.project.session import ProjectSession
from spectrafit.report.numbers import NotGiven, format_value, render
from spectrafit.steps import Step

__all__ = [
    "HIDDEN",
    "PLAIN_COLUMNS",
    "PLAIN_LINES",
    "RESPONSE_MIME",
    "MimeBundle",
    "Renderer",
    "Row",
    "View",
    "hide_ids",
    "install",
    "is_identifier",
    "mime_bundle",
    "missing_views",
    "number_text",
    "register_view",
    "registered_views",
    "view_for",
]

RESPONSE_MIME: Final = "text/vnd.spectrafit.response+json"
"""The mime type of the embedded response: the model's `model_dump_json`, unchanged.

A ``text/`` type keeps the JSON a string in the notebook file, so it equals the MCP response
byte for byte; front ends that do not know the type ignore it.
"""

PLAIN_LINES: Final = 40
"""Most lines of a ``text/plain`` view; only the rows `View.keep` protects may exceed it."""

PLAIN_COLUMNS: Final = 100
"""Widest line of a ``text/plain`` view; a longer row is wrapped between words."""

_STALE_ROW_TEXT: Final = "an upstream cell was run again; run this cell again before you commit"
_DAMAGED_LOG_TEXT: Final = "not known: the operation log of the project cannot be read"
_ROW_COUNT: Final = re.compile("… [0-9]+ more rows")
"""The text of the row that counts the rows a view left out."""

_RUNS: Final = "_spectrafit_cell_runs"
"""The shell attribute that holds the `CellRuns` of an installed shell."""

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")

_ID: Final = r"sha256:[0-9a-f]{64}|[0-9a-f]{64}|[0-9A-HJKMNP-TV-Z]{26}"
_DELIMITERS: Final = r"""\s,;()\[\]{}<>"'=`\u2018\u2019\u201a\u201c\u201d\u201e\u00ab\u00bb"""
"""Blanks, brackets, the equals sign, and quotes: straight, back, curly, low and angle quotes."""
_IDENTIFIER: Final = re.compile(
    rf"(?<![^{_DELIMITERS}])(?:{_ID})(?=[.:]?(?:[{_DELIMITERS}]|$))",
)
_WHOLE_ID: Final = re.compile(_ID)
HIDDEN: Final = "…"
"""What a view shows in place of an id."""
_SEPARATORS: Final = " ,;:"


class Row(BaseModel):
    """One line of a view: a label and its text, indented by its depth.

    Attributes:
        label (str): What the line names; empty for a line of text only.
        text (str): The shown value, already formatted.
        depth (int): Indentation level, 0 at the top.
    """

    model_config = _FROZEN

    label: str
    text: str
    depth: int = Field(default=0, ge=0)


class View(BaseModel):
    """What a renderer makes of one model, before the layout into mime types.

    Attributes:
        title (str): The first line: what the model is.
        rows (tuple[Row, ...]): The lines below the title, in order.
        svg (str | None): The SVG document of a figure; None for every other model.
        keep (int): How many of the last rows, the warnings, ``text/plain`` never leaves out.
        bounded (bool): Whether ``text/plain`` holds at most `PLAIN_LINES` lines of at most
            `PLAIN_COLUMNS` columns, warnings apart; the views of the five result types do.
    """

    model_config = _FROZEN

    title: str = Field(min_length=1)
    rows: tuple[Row, ...] = ()
    svg: str | None = None
    keep: int = Field(default=0, ge=0)
    bounded: bool = False


class MimeBundle(BaseModel):
    """The mime bundle of one model, as a notebook front end receives it.

    Attributes:
        plain (str): ``text/plain``: the title and one line per row.
        html (str): ``text/html``: the same lines as an escaped table; the figure inline.
        svg (str | None): ``image/svg+xml`` for a figure; None otherwise.
        response (str): The model's `model_dump_json`, the response the MCP tool returns.
    """

    model_config = _FROZEN

    plain: str = Field(min_length=1)
    html: str = Field(min_length=1)
    svg: str | None = None
    response: str

    def data(self) -> dict[str, str]:
        """Give the bundle keyed by mime type, the form IPython publishes.

        Returns:
            dict[str, str]: ``text/plain``, ``text/html``, `RESPONSE_MIME` and, for a figure,
                ``image/svg+xml``.
        """
        data = {"text/plain": self.plain, "text/html": self.html, RESPONSE_MIME: self.response}
        if self.svg is not None:
            data["image/svg+xml"] = self.svg
        return data


type Renderer = Callable[[BaseModel], View]
"""A view: makes the `View` of a model of the type it is registered for."""

_VIEWS: dict[type[BaseModel], Renderer] = {}


def register_view[M: BaseModel](model_type: type[M], renderer: Callable[[M], View]) -> None:
    """Register the view of a model type, replacing an earlier one of the same type.

    Args:
        model_type (type[M]): The type; its subclasses and parametrisations share the view
            unless they have their own.
        renderer (Callable[[M], View]): Makes the view of one instance.
    """

    def checked(model: BaseModel) -> View:
        if not isinstance(model, model_type):
            message = f"the view of {model_type.__name__} got a {type(model).__name__}"
            raise TypeError(message)
        return renderer(model)

    _VIEWS[model_type] = checked


def registered_views() -> tuple[type[BaseModel], ...]:
    """List the model types that have a view of their own, in registration order.

    Returns:
        tuple[type[BaseModel], ...]: The types.
    """
    return tuple(_VIEWS)


def view_for(model_type: type[BaseModel]) -> Renderer | None:
    """Find the view of a model type: its own, or that of the nearest base class with one.

    Args:
        model_type (type[BaseModel]): The type.

    Returns:
        Renderer | None: The view, or None when no class below `BaseModel` has one.
    """
    below = model_type.__mro__[: model_type.__mro__.index(BaseModel)]
    found = (_VIEWS[base] for base in below if issubclass(base, BaseModel) and base in _VIEWS)
    return next(found, None)


def missing_views(steps: Iterable[type[Step]]) -> tuple[str, ...]:
    """Name the steps whose output model has no view.

    Args:
        steps (Iterable[type[Step]]): Step classes, e.g. `registered_steps()`.

    Returns:
        tuple[str, ...]: The kind of each step without a view, in the given order.
    """
    return tuple(step.kind for step in steps if view_for(step.output_model) is None)


def mime_bundle(
    model: BaseModel, *, stale: bool = False, damaged_log: bool = False
) -> MimeBundle | None:
    """Make the mime bundle of a model from its registered view.

    Args:
        model (BaseModel): A result, e.g. the output of a step.
        stale (bool): Whether a cell the result rests on was run again; the view then says so
            in its first row. The response is unchanged.
        damaged_log (bool): Whether an operation log could not be read, so that nothing tells
            what is stale; the first row then says that instead.

    Returns:
        MimeBundle | None: The bundle; None when the model's type has no view. Its
            ``text/plain`` and ``text/html`` show no hash or ULID (`_porcelain`); the response
            and the figure are unchanged.
    """
    renderer = view_for(type(model))
    if renderer is None:
        return None
    view = _porcelain(renderer(model))
    if stale or damaged_log:
        mark = Row(label="stale", text=_DAMAGED_LOG_TEXT if damaged_log else _STALE_ROW_TEXT)
        view = view.model_copy(update={"rows": (mark, *view.rows)})
    return MimeBundle(
        plain=_plain(view),
        html=_html(view),
        svg=view.svg,
        response=model.model_dump_json(),
    )


def is_identifier(text: str) -> bool:
    """Tell whether a whole text is an id: what a model's hash or ULID field holds.

    An id is ``sha256:`` and 64 lowercase hex digits (a ``ContentHash``), a bare 64-hex
    digest, or a 26-character Crockford base-32 ULID. A run of decimal digits is a number,
    not an id, even at those lengths.

    Args:
        text (str): A field value.

    Returns:
        bool: True when the text is exactly one id.
    """
    return _WHOLE_ID.fullmatch(text) is not None and not text.isdigit()


def hide_ids(text: str) -> str:
    """Replace every id that stands alone as a token in a text by `HIDDEN`.

    A token is delimited by the start or end of the text, whitespace or one of
    ``,;()[]{}<>"'=``, a backtick or a typographic quote; one full stop or colon may end it, as
    in ``<ULID>: committed``. An id is what
    `is_identifier` accepts. A digest or ULID inside a longer word (``data_<hex>.csv``,
    ``<ULID>.csv``), a shorter hex run, a column label and the digits of a number are user
    text and are never changed.

    Args:
        text (str): A title, label or row text.

    Returns:
        str: The text with each such id replaced.
    """

    def hidden(match: re.Match[str]) -> str:
        run = match.group()
        return HIDDEN if is_identifier(run) else run

    return _IDENTIFIER.sub(hidden, text)


def _porcelain(view: View) -> View:
    """Hide the ids standing alone in a view; a row that showed nothing but ids is dropped.

    Ids are for the store, not for a reader, so the one layout step every view
    passes through removes them (`hide_ids`); the figure is left as drawn. A renderer hides an id
    it knows by field (`is_identifier`); this pass catches one written into free text.

    Args:
        view (View): The view as its renderer made it.

    Returns:
        View: The view with `hide_ids` applied to its title and to each row's label and text.
    """
    first_kept = len(view.rows) - view.keep
    shown = tuple(
        (number >= first_kept, Row(label=hide_ids(row.label), text=text, depth=row.depth))
        for number, row in enumerate(view.rows)
        if (text := hide_ids(row.text)).strip(_SEPARATORS + HIDDEN) or not text
    )
    return View(
        title=hide_ids(view.title),
        rows=tuple(row for _, row in shown),
        svg=view.svg,
        keep=sum(kept for kept, _ in shown),
        bounded=view.bounded,
    )


def number_text(value: float, unit: str | None = None) -> str:
    """Write a number without an uncertainty: `format_value` with `NotGiven`, value part only.

    A non-finite number is named, not formatted, since `format_value` takes finite values.

    Args:
        value (float): The number.
        unit (str | None): Its unit; None or empty for none.

    Returns:
        str: The text, e.g. ``7110.01 eV``, ``NaN`` or ``-∞``.
    """
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "∞" if value > 0 else "-∞"
    return render(format_value(value, NotGiven(), unit=unit), "columns").split("\t")[0]


def _plain(view: View) -> str:
    """Lay a view out as text: the title, then each row indented, labels aligned per depth.

    In a `View.bounded` view a line wider than `PLAIN_COLUMNS` is wrapped, and a view longer than
    `PLAIN_LINES` lines leaves out rows before the last `View.keep` rows, the warnings, and
    counts the lines left out. The warnings are never cut, also where they alone are longer.

    Args:
        view (View): The view.

    Returns:
        str: The lines, joined by newlines.
    """
    widths: dict[int, int] = {}
    for row in view.rows:
        widths[row.depth] = max(widths.get(row.depth, 0), len(row.label))
    wrap = _wrapped if view.bounded else _unwrapped
    title = wrap(view.title, "  ")
    first_kept = len(view.rows) - view.keep
    body: list[str] = []
    kept: list[str] = []
    counter: list[str] = []
    for number, row in enumerate(view.rows):
        warning = number >= first_kept
        lines = _row_lines(row, widths[row.depth], wrap)
        if warning:
            kept.extend("\n".join(lines).split("\n"))
        elif not row.label and _ROW_COUNT.fullmatch(row.text):
            counter.extend(lines)
        else:
            body.extend(lines)
    room = PLAIN_LINES - len(title) - len(kept) - len(counter)
    if view.bounded and len(body) > room:
        shown = max(room - 1, 0)
        body = [*body[:shown], f"  … {len(body) - shown} more lines"]
    return "\n".join((*title, *body, *counter, *kept))


def _unwrapped(text: str, hanging: str) -> list[str]:
    """Keep a text as one entry, without trailing blanks: the layout of an unbounded view.

    Args:
        text (str): The text.
        hanging (str): Unused; the signature is that of `_wrapped`.

    Returns:
        list[str]: The text.
    """
    del hanging
    return [text.rstrip()]


def _row_lines(row: Row, width: int, wrap: Callable[[str, str], list[str]]) -> list[str]:
    """Lay one row out as text lines.

    Args:
        row (Row): The row.
        width (int): The widest label at its depth.
        wrap (Callable[[str, str], list[str]]): Splits a line, given the indentation of what
            follows the first one.

    Returns:
        list[str]: Its lines.
    """
    indent = "  " * (row.depth + 1)
    if not row.label:
        return wrap(indent + row.text, indent + "  ")
    start = f"{indent}{row.label}:".ljust(len(indent) + width + 2)
    return wrap(start + row.text, indent + "  ")


def _wrapped(text: str, hanging: str) -> list[str]:
    """Split a text at its line breaks and wrap each line that is wider than `PLAIN_COLUMNS`.

    Args:
        text (str): The text.
        hanging (str): The indentation of every line after the first one.

    Returns:
        list[str]: The lines, without trailing blanks.
    """
    lines: list[str] = []
    for number, part in enumerate(text.split("\n")):
        line = (part if number == 0 else hanging + part).rstrip()
        if len(line) > PLAIN_COLUMNS:
            lines += textwrap.wrap(
                line, width=PLAIN_COLUMNS, subsequent_indent=hanging, break_on_hyphens=False
            )
        else:
            lines.append(line)
    return lines


def _html(view: View) -> str:
    """Lay a view out as an HTML fragment: a caption, an escaped table and the figure inline.

    Args:
        view (View): The view.

    Returns:
        str: The fragment; every text is escaped.
    """
    cells = "".join(
        f'<tr class="sf-depth-{row.depth}"><th>{html.escape(row.label)}</th>'
        f"<td>{html.escape(row.text)}</td></tr>"
        for row in view.rows
    )
    table = f"<table>{cells}</table>" if cells else ""
    figure = "" if view.svg is None else _inline_svg(view.svg)
    return (
        f'<div class="sf-view"><p><strong>{html.escape(view.title)}</strong></p>'
        f"{table}{figure}</div>"
    )


def _inline_svg(svg: str) -> str:
    """Drop the XML prolog of an SVG document, so it can stand inside HTML.

    Args:
        svg (str): The SVG document.

    Returns:
        str: The ``<svg>`` element and what follows it.
    """
    start = svg.find("<svg")
    return svg if start < 0 else svg[start:]


def _published(model: BaseModel, *, runs: CellRuns | None = None) -> dict[str, str]:
    """Give IPython the bundle of a model; an empty bundle leaves the model to its own repr.

    Args:
        model (BaseModel): The model IPython displays.
        runs (CellRuns | None): The cell runs of the shell; None marks nothing as stale.

    Returns:
        dict[str, str]: The bundle keyed by mime type, or empty without a view.
    """
    if runs is not None:
        runs.catch_up()
    stale = runs is not None and any(runs.stale(content_id) for content_id in _shown_ids(model))
    bundle = mime_bundle(model, stale=stale, damaged_log=runs is not None and runs.damaged)
    return {} if bundle is None else bundle.data()


def _shown_ids(model: BaseModel) -> tuple[str, ...]:
    """Give the content ids of the documents a result holds.

    Args:
        model (BaseModel): A result.

    Returns:
        tuple[str, ...]: Its ``result_id``, ``content_id`` or ``content_ids``; maybe none.
    """
    single = (getattr(model, name, None) for name in ("result_id", "content_id"))
    ids = [value for value in single if isinstance(value, str)]
    many: object = getattr(model, "content_ids", ())
    if isinstance(many, tuple):
        ids += [value for value in many if isinstance(value, str)]
    return tuple(ids)


def _watch_cells(shell: object) -> CellRuns | None:
    """Follow the cell runs of a shell, once per shell.

    Args:
        shell (object): The running shell.

    Returns:
        CellRuns | None: The shell's cell runs; None where it has no cell events.
    """
    held = getattr(shell, _RUNS, None)
    if isinstance(held, CellRuns):
        return held
    register = getattr(getattr(shell, "events", None), "register", None)
    if not callable(register):
        return None

    def projects() -> list[ProjectSession]:
        names: object = getattr(shell, "user_ns", None)
        values = list(names.values()) if isinstance(names, dict) else []
        return [value for value in values if isinstance(value, ProjectSession)]

    runs = CellRuns(projects)

    def before(info: object) -> None:
        runs.catch_up()
        runs.begin(getattr(info, "cell_id", None))

    def after(result: object) -> None:
        del result
        runs.catch_up()

    register("pre_run_cell", before)
    register("post_run_cell", after)
    setattr(shell, _RUNS, runs)
    return runs


def install(shell: object) -> None:
    """Register every view with an IPython shell, so a result displays as its bundle.

    The shell is read by attribute (``shell.display_formatter.mimebundle_formatter.for_type``),
    so this package never imports IPython. The shell looks a printer up along the model's method
    resolution order, as `view_for` does. Installing again also registers views added since.
    Where the shell has cell events, a view of a result whose upstream cell was run again
    says ``stale`` (`CellRuns`). An export that carries notes says so below its cell
    (`show_notices`).

    Args:
        shell (object): The running shell, e.g. ``get_ipython()``.

    Raises:
        TypeError: The object has no mime-bundle formatter with ``for_type``.
    """
    display = getattr(shell, "display_formatter", None)
    register = getattr(getattr(display, "mimebundle_formatter", None), "for_type", None)
    if not callable(register):
        message = f"{type(shell).__name__} has no display_formatter.mimebundle_formatter.for_type"
        raise TypeError(message)
    published = partial(_published, runs=_watch_cells(shell))
    for model_type in registered_views():
        register(model_type, published)
    show_notices()
