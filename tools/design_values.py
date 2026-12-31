"""Write the design values of SpectraFit as CSS, as JSON and as a page.

The values live in ``src/spectrafit/_design_tokens.py``, ``src/spectrafit/show/palette.py`` and
``src/spectrafit/show/style.py``. This tool reads them and writes three files in ``docs/style``:
``spectrafit.css`` (custom properties for the light and the dark theme), ``spectrafit.json`` (the
same values) and ``README.md`` (what each value is for, and the sources). Only the purposes and the
sources are written here. A value without a purpose, and a purpose without a value, is an error.

``python -m tools.design_values`` writes the files; ``--check`` writes nothing and fails when a
committed file differs.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from spectrafit import _design_tokens
from spectrafit._design_tokens import Token
from spectrafit.show.palette import DESIGN_SYSTEM_PLOT, SCIENTIFIC_INK, SCIENTIFIC_SERIES
from spectrafit.show.spec import FigureSpec
from spectrafit.show.style import SHIPPED_FONT, Form, PlotStyle, form_of, plot_target

FOLDER: Final = Path(__file__).resolve().parents[1] / "docs" / "style"
"""The folder of the three files."""

type Group = Literal[
    "font",
    "text size",
    "line height",
    "letter spacing",
    "weight",
    "spacing",
    "radius",
    "width",
    "shadow",
]
"""The kinds of a value that is the same in both themes."""

COLOUR_USES: Final = {
    "surface-page": "background of a page",
    "surface-card": "background of a card, a note or a figure",
    "border-subtle": "line between rows, edge of a card",
    "border-strong": "line under a table head, edge of a button, axes and grid of a figure",
    "text-primary": "text, and the measured data of a figure",
    "text-secondary": "labels, table heads, side notes",
    "success": "a finished step in the terminal",
    "warning": "a warning; a sand colour, so that it is not taken for an error",
    "warning-soft": "background of a warning label",
    "danger": "an error in the terminal",
}
"""What each colour token is for."""

VALUE_USES: Final[dict[str, tuple[Group, str]]] = {
    "FONT_BODY": ("font", "text and titles"),
    "FONT_MONO": ("font", "numbers, tables, code and labels"),
    "TEXT_XS": ("text size", "tables and notes"),
    "TEXT_SM": ("text size", "the sentence in place of an empty table"),
    "TEXT_BASE": ("text size", "running text"),
    "TEXT_2XL": ("text size", "title of a page"),
    "LEADING_TIGHT": ("line height", "titles"),
    "LEADING_NORMAL": ("line height", "running text"),
    "TRACKING_TIGHT": ("letter spacing", "titles"),
    "TRACKING_WIDE": ("letter spacing", "table heads in capitals"),
    "WEIGHT_REGULAR": ("weight", "text"),
    "WEIGHT_SEMIBOLD": ("weight", "titles, table heads, labels"),
    "SPACE_2": ("spacing", "inside a small element, below a heading"),
    "SPACE_3": ("spacing", "between a heading and its content, inside a button"),
    "SPACE_4": ("spacing", "side margin of a page"),
    "SPACE_5": ("spacing", "below a title"),
    "SPACE_6": ("spacing", "above a section, top and bottom of a page"),
    "RADIUS_MD": ("radius", "buttons and fields"),
    "RADIUS_LG": ("radius", "cards"),
    "RADIUS_FULL": ("radius", "round labels"),
    "LAYOUT_CONTENT": ("width", "largest width of the content of a page"),
    "SHADOW_SM": ("shadow", "a card that lies on the page"),
}
"""The group and the purpose of each value that is the same in both themes."""

APPLE: Final = frozenset(
    {
        "#007aff",
        "#0a84ff",
        "#64d2ff",
        "#ff2d55",
        "#ff375f",
        "#ffd60a",
        "#8e8e93",
        "#f2f2f7",
        "#1c1c1e",
        "#c7c7cc",
        "#48484a",
        "#34c759",
        "#30d158",
        "#ff3b30",
        "#ff453a",
    }
)
"""The values that equal a system colour of Apple as published before June 2025."""

OKABE_ITO: Final = frozenset({"#0072b2", "#d55e00"})
"""The values of the scientific style that are colours of Okabe and Ito."""

STYLES: Final[tuple[PlotStyle, ...]] = ("scientific", "scientific-spectrafit", "spectrafit")
"""The plot styles, in the order of the page."""

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")


class Colour(BaseModel):
    """One colour in both themes.

    Attributes:
        name (str): The name without the prefix ``--sf-``.
        light (str): The value of the light theme.
        dark (str): The value of the dark theme.
        use (str): What it is for.
    """

    model_config = _FROZEN

    name: str
    light: str
    dark: str
    use: str


class Value(BaseModel):
    """One value that is the same in both themes.

    Attributes:
        name (str): The name without the prefix ``--sf-``.
        group (Group): The kind of the value.
        value (str): The CSS value.
        use (str): What it is for.
    """

    model_config = _FROZEN

    name: str
    group: Group
    value: str
    use: str


class FigureStyle(BaseModel):
    """The sizes, inks and drawing order of one plot style.

    Attributes:
        name (str): The name `plot_target` takes.
        width_mm (float): Width in millimetres.
        height_mm (float): Height in millimetres.
        dpi (int): Resolution of a picture file.
        text_pt (float): Size of axis labels and titles in points.
        small_text_pt (float): Size of tick labels and of the legend in points.
        curve_pt (float): Width of a curve in points.
        axis_pt (float): Width of an axis line in points.
        grid_pt (float | None): Width of a grid line in points; None for no grid.
        tick_pt (float): Length of a tick in points; 0 for no tick marks.
        ink (str): Colour of the text.
        axis (str): Colour of axes and ticks.
        grid (str | None): Colour of the grid; None for no grid.
        fonts (tuple[str, ...]): Wanted fonts, best first.
        palette (tuple[str, ...]): Colours in the order of drawing.
    """

    model_config = _FROZEN

    name: str
    width_mm: float
    height_mm: float
    dpi: int
    text_pt: float
    small_text_pt: float
    curve_pt: float
    axis_pt: float
    grid_pt: float | None
    tick_pt: float
    ink: str
    axis: str
    grid: str | None
    fonts: tuple[str, ...]
    palette: tuple[str, ...]


class DesignValues(BaseModel):
    """All design values, as the JSON file holds them.

    Attributes:
        colours (tuple[Colour, ...]): Colours of pages, text and states.
        plot (tuple[Colour, ...]): Colours of curves in the SpectraFit palette.
        scientific (tuple[Colour, ...]): Ink and curves of the scientific palette; for white paper,
            so both themes hold the same value.
        values (tuple[Value, ...]): Fonts, sizes, spacing, radii, widths and shadow.
        figures (tuple[FigureStyle, ...]): The plot styles.
    """

    model_config = _FROZEN

    colours: tuple[Colour, ...]
    plot: tuple[Colour, ...]
    scientific: tuple[Colour, ...]
    values: tuple[Value, ...]
    figures: tuple[FigureStyle, ...]


def _form(style: PlotStyle) -> Form:
    """Give the form of a plot style.

    Args:
        style (PlotStyle): The style.

    Returns:
        Form: Its form.

    Raises:
        ValueError: If the style has none.
    """
    target = plot_target(style)
    form = form_of(FigureSpec.model_construct(target_id=target.id, target_version=target.version))
    if form is None:
        message = f"the style {style} has no form"
        raise ValueError(message)
    return form


def _figure(style: PlotStyle) -> FigureStyle:
    """Read one plot style.

    Args:
        style (PlotStyle): The style.

    Returns:
        FigureStyle: Its sizes, inks and colours.
    """
    target, form = plot_target(style), _form(style)
    return FigureStyle(
        name=style,
        width_mm=target.width_mm,
        height_mm=target.height_mm,
        dpi=target.dpi,
        text_pt=target.font_size_pt,
        small_text_pt=round(target.font_size_pt * form.small_text, 6),
        curve_pt=target.line_width_pt,
        axis_pt=form.axis_line_pt,
        grid_pt=None if form.grid is None else form.grid_line_pt,
        tick_pt=form.tick_length_pt,
        ink=form.ink,
        axis=form.axis,
        grid=form.grid,
        fonts=form.fonts,
        palette=target.palette,
    )


def read_values() -> DesignValues:
    """Read every design value from the package.

    Returns:
        DesignValues: The values with their purposes.

    Raises:
        ValueError: If a value has no purpose here, or a purpose has no value.
    """
    module = {name: value for name, value in vars(_design_tokens).items() if name.isupper()}
    tokens = [value for value in module.values() if isinstance(value, Token)]
    plain = {name: value for name, value in module.items() if isinstance(value, str)}
    odd = {token.name for token in tokens} ^ COLOUR_USES.keys() | plain.keys() ^ VALUE_USES.keys()
    if odd:
        message = f"a value without a purpose, or a purpose without a value: {sorted(odd)}"
        raise ValueError(message)
    series = (("ink", SCIENTIFIC_INK), *enumerate(SCIENTIFIC_SERIES, start=1))
    return DesignValues(
        colours=tuple(
            Colour(name=t.name, light=t.light, dark=t.dark, use=COLOUR_USES[t.name]) for t in tokens
        ),
        plot=tuple(
            Colour(name=t.name, light=t.light, dark=t.dark, use="a curve")
            for t in DESIGN_SYSTEM_PLOT
        ),
        scientific=tuple(
            Colour(
                name=f"scientific-{key}" if key == "ink" else f"scientific-series-{key}",
                light=colour,
                dark=colour,
                use="text, axes and measured data" if key == "ink" else "a curve",
            )
            for key, colour in series
        ),
        values=tuple(
            Value(name=name.lower().replace("_", "-"), group=group, value=plain[name], use=use)
            for name, (group, use) in VALUE_USES.items()
        ),
        figures=tuple(_figure(style) for style in STYLES),
    )


def css(values: DesignValues) -> str:
    """Write the custom properties.

    The light theme is the default. The dark one follows the system, unless the root element says
    ``data-theme="light"``; ``data-theme="dark"`` asks for it.

    Args:
        values (DesignValues): The values.

    Returns:
        str: The style sheet.
    """
    themed = (*values.colours, *values.plot)
    light = [f"  --sf-{c.name}: {c.light};" for c in themed]
    dark = [f"--sf-{c.name}: {c.dark};" for c in themed]
    same = [f"  --sf-{c.name}: {c.light};" for c in values.scientific]
    same += [f"  --sf-{v.name}: {v.value};" for v in values.values]
    paper = values.figures[0]
    same += [
        f"  --sf-scientific-width: {paper.width_mm:g}mm;",
        f"  --sf-scientific-height: {paper.height_mm:g}mm;",
        f"  --sf-scientific-text: {paper.text_pt:g}pt;",
        f"  --sf-scientific-text-small: {paper.small_text_pt:g}pt;",
        f"  --sf-scientific-curve: {paper.curve_pt:g}pt;",
        f"  --sf-scientific-axis: {paper.axis_pt:g}pt;",
        f"  --sf-scientific-tick: {paper.tick_pt:g}pt;",
    ]
    lines = [
        "/* The design values of SpectraFit. Generated: change the values in the package, then run",
        "   `python -m tools.design_values`. README.md beside this file says what each is for. */",
        ":root {",
        "  color-scheme: light dark;",
        *light,
        *same,
        "}",
        "@media (prefers-color-scheme: dark) {",
        '  :root:not([data-theme="light"]) {',
        *(f"    {line}" for line in dark),
        "  }",
        "}",
        ':root[data-theme="light"] {',
        "  color-scheme: light;",
        "}",
        ':root[data-theme="dark"] {',
        "  color-scheme: dark;",
        *(f"  {line}" for line in dark),
        "}",
    ]
    return "\n".join(lines) + "\n"


def _marked(colour: str) -> str:
    """Write a colour for the page, with the mark of its source.

    Args:
        colour (str): The CSS colour.

    Returns:
        str: The colour as code; `(A)` for a system colour of Apple, `(O)` for Okabe and Ito.

    Examples:
        >>> _marked("#007aff"), _marked("#0072b2"), _marked("#111111")
        ('`#007aff` (A)', '`#0072b2` (O)', '`#111111`')
    """
    mark = " (A)" if colour in APPLE else " (O)" if colour in OKABE_ITO else ""
    return f"`{colour}`{mark}"


def _row(*cells: str) -> str:
    """Write one row of a table.

    Args:
        *cells (str): The cells.

    Returns:
        str: The row.

    Examples:
        >>> _row("a", "b")
        '| a | b |'
    """
    return f"| {' | '.join(cells)} |"


def _colour_table(colours: Sequence[Colour]) -> list[str]:
    """Write the table of colours with two themes.

    Args:
        colours (Sequence[Colour]): The colours.

    Returns:
        list[str]: The lines.
    """
    return [
        _row("Name", "Light", "Dark", "For"),
        "|---|---|---|---|",
        *(_row(f"`--sf-{c.name}`", _marked(c.light), _marked(c.dark), c.use) for c in colours),
    ]


def _figure_table(figures: Sequence[FigureStyle]) -> list[str]:
    """Write the table of the plot styles, one column each.

    Args:
        figures (Sequence[FigureStyle]): The styles.

    Returns:
        list[str]: The lines.
    """

    def grid(f: FigureStyle) -> str:
        return "none" if f.grid is None else f"{f.grid_pt:g} pt, `{f.grid}`"

    rows = {
        "Size": [f"{f.width_mm:g} x {f.height_mm:g} mm" for f in figures],
        "Axis labels": [f"{f.text_pt:g} pt" for f in figures],
        "Tick labels, legend": [f"{f.small_text_pt:g} pt" for f in figures],
        "Curves": [f"{f.curve_pt:g} pt" for f in figures],
        "Axes": [f"{f.axis_pt:g} pt, `{f.axis}`" for f in figures],
        "Tick length": ["none" if f.tick_pt == 0 else f"{f.tick_pt:g} pt" for f in figures],
        "Grid": [grid(f) for f in figures],
        "Text colour": [f"`{f.ink}`" for f in figures],
        "Picture files": [f"{f.dpi} dpi" for f in figures],
        "Fonts": [", ".join(f.fonts) for f in figures],
        "Colours in drawing order": [" ".join(f"`{c}`" for c in f.palette) for f in figures],
    }
    return [
        _row("", *(f"`{f.name}`" for f in figures)),
        f"|---{'|---' * len(figures)}|",
        *(_row(name, *cells) for name, cells in rows.items()),
    ]


def page(values: DesignValues) -> str:
    """Write the page that explains the values.

    Args:
        values (DesignValues): The values.

    Returns:
        str: The Markdown text.
    """
    lines = [
        "# Design values",
        "",
        (
            "The colours, sizes and fonts of SpectraFit, for everybody who builds on them. "
            "[spectrafit.css](spectrafit.css) holds them as CSS variables, "
            "[spectrafit.json](spectrafit.json) as data."
        ),
        "",
        (
            "These three files are generated. The values live in "
            "`src/spectrafit/_design_tokens.py`, `src/spectrafit/show/palette.py` and "
            "`src/spectrafit/show/style.py`. "
            "Change them there, then run `python -m tools.design_values`. A test fails when "
            "the files differ."
        ),
        "",
        (
            "The light theme is the default. The dark one follows the system; "
            '`data-theme="light"` or `data-theme="dark"` on the root element decides it.'
        ),
        "",
        (
            "(A) marks a system colour of Apple, (O) a colour of Okabe and Ito; see "
            "[Sources](#sources)."
        ),
        "",
        "## Pages, text and states",
        "",
        *_colour_table(values.colours),
        "",
        "## Fonts, sizes, spacing, radii, width and shadow",
        "",
        _row("Name", "Kind", "Value", "For"),
        "|---|---|---|---|",
        *(_row(f"`--sf-{v.name}`", v.group, f"`{v.value}`", v.use) for v in values.values),
        "",
        "## Plot colours of SpectraFit",
        "",
        (
            "For documentation and reports. Give curves a second mark beside the colour, such as "
            "dashes: some pairs look alike to colour-blind readers."
        ),
        "",
        *_colour_table(values.plot),
        "",
        "## Plot colours of the scientific style",
        "",
        (
            "For papers, on white, so they have no dark values. Here too some pairs need a second "
            "mark: [the manual](../manual/show.md#plot-styles) names them."
        ),
        "",
        _row("Name", "Value", "For"),
        "|---|---|---|",
        *(_row(f"`--sf-{c.name}`", _marked(c.light), c.use) for c in values.scientific),
        "",
        "## Figures",
        "",
        (
            "The three plot styles. They draw for white paper: a figure takes the light values, "
            "also in a dark notebook. A figure for a paper carries no logo and no house font. If "
            f"no font of the list is installed, {SHIPPED_FONT} takes its place."
        ),
        "",
        (
            "A figure without a style has colours of its own, `PALETTE` in "
            "`src/spectrafit/show/palette.py`. They are not in these files."
        ),
        "",
        *_figure_table(values.figures),
        "",
        (
            "The CSS file holds the sizes of `scientific` as `--sf-scientific-width`, `-height`, "
            "`-text`, `-text-small`, `-curve`, `-axis` and `-tick`."
        ),
        "",
        "## Sources",
        "",
        "- The sizes and colours are the author's own work, except for the values named here.",
        (
            '- (O) Masataka Okabe and Kei Ito, "Color Universal Design (CUD): How to make figures '
            'and presentations that are friendly to Colorblind people", 2002, modified 2008, '
            "<https://jfly.uni-koeln.de/color/>."
        ),
        (
            f"- (A) {len(APPLE)} values equal system colours of Apple as published before "
            "June 2025 "
            "in the Human Interface Guidelines, "
            "<https://developer.apple.com/design/human-interface-guidelines/color>. "
            "The page shows newer values for some of them today."
        ),
        (
            '- Fonts: IBM Plex Sans (Copyright 2017 IBM Corp., Reserved Font Name "Plex") and '
            "JetBrains Mono, both under the SIL Open Font License 1.1. The files and both licence "
            "texts are in `src/spectrafit/report/fonts`."
        ),
    ]
    return "\n".join(lines) + "\n"


def render() -> dict[str, str]:
    """Write all three files in memory.

    Returns:
        dict[str, str]: File name to text.
    """
    values = read_values()
    return {
        "README.md": page(values),
        "spectrafit.css": css(values),
        "spectrafit.json": values.model_dump_json(indent=2) + "\n",
    }


def main(argv: Sequence[str]) -> int:
    """Write or check the files.

    Args:
        argv (Sequence[str]): The command line without the program name.

    Returns:
        int: 0, or 1 when ``--check`` finds a file that differs.
    """
    parser = argparse.ArgumentParser(prog="design_values", description="Write the design values.")
    parser.add_argument("--check", action="store_true", help="write nothing, fail on a difference")
    parser.add_argument("--folder", type=Path, default=FOLDER, help="where the files are")
    args = parser.parse_args(argv)
    stale = 0
    for name, text in render().items():
        path = args.folder / name
        if args.check:
            if not path.is_file() or path.read_bytes() != text.encode():
                print(f"{path}: differs; run python -m tools.design_values", file=sys.stderr)
                stale = 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode())
    return stale


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
