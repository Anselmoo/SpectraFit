"""The look of the HTML report: the project's colours, fonts and components as CSS.

The rules:

* tokens: `spectrafit._design_tokens`, the one copy of the colours in the package, light and dark
  theme, some of them below the contrast of WCAG AA. ``warning`` is sand, because orange gives
  badge text only 1.8:1 in the light theme; the lightness of ``oklch(0.50 0.09 78)`` light and
  ``oklch(0.75 0.09 78)`` dark is picked so the badge text clears 4.5:1 on its own tint in both
  themes;
* title: display face, semibold, tracking tight, leading tight; no rule under it;
* section heading: mono, 11px, uppercase, tracking 0.08em, hairline in ``border-subtle``, in
  ``text-secondary`` so that it stays readable;
* tables: mono ``text-xs``, header 10.5px uppercase 600 tracking 0.04em over ``border-strong``, rows
  split by ``border-subtle``, no zebra, cells 9px 12px, numbers right-aligned, header text
  ``text-secondary`` for the same reason;
* warning kinds: a small badge in the cell, never a tinted row, never a left stripe;
* notes: a card (``surface-card``, ``border-subtle``, ``radius-lg``, padding 20px, ``shadow-sm``; no
  shadow in print);
* fonts: IBM Plex Sans for text and display, JetBrains Mono for data. The standalone report embeds
  them, as ``data:`` URIs of the woff2 files in ``fonts/`` (SIL OFL 1.1, provenance in its README),
  so it stays one file with nothing loaded from outside; the notebook fragment keeps the stacks,
  since every output cell would otherwise carry the fonts again.

`document_css` styles the standalone file of `render_html`: the light theme by default, the
dark theme under ``prefers-color-scheme: dark``, the light theme without backgrounds in print.
`fragment_css` styles the notebook fragment of ``Report._repr_html_``: every selector starts with
``.sf-report``, and since the notebook's theme is unknown it sets no text or page colour; the
greys are the light theme's alphas applied to the inherited text colour. No rule of the fragment
loads a font file or any other resource; the font tokens are stacks.
"""

import re
from base64 import b64encode
from functools import cache
from importlib.resources import files
from typing import Final

from pydantic import BaseModel, ConfigDict

from spectrafit._design_tokens import (
    BORDER_STRONG,
    BORDER_SUBTLE,
    FONT_BODY,
    FONT_MONO,
    LAYOUT_CONTENT,
    LEADING_NORMAL,
    LEADING_TIGHT,
    RADIUS_FULL,
    RADIUS_LG,
    SHADOW_SM,
    SPACE_2,
    SPACE_3,
    SPACE_4,
    SPACE_5,
    SPACE_6,
    SURFACE_CARD,
    SURFACE_PAGE,
    TEXT_2XL,
    TEXT_BASE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TEXT_SM,
    TEXT_XS,
    TRACKING_TIGHT,
    TRACKING_WIDE,
    WARNING,
    WARNING_SOFT,
    WEIGHT_REGULAR,
    WEIGHT_SEMIBOLD,
    Theme,
)

TOKENS: Final = (
    SURFACE_PAGE,
    SURFACE_CARD,
    BORDER_SUBTLE,
    BORDER_STRONG,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    WARNING,
    WARNING_SOFT,
)
"""Every colour token the report uses, in the order of the custom properties."""

CARD_PADDING: Final = "20px"
"""The padding of a note card, a value outside the spacing scale."""

FRAGMENT_GREYS: Final = {
    "text-secondary": "60%",
    "border-subtle": "29%",
    "border-strong": "22%",
}
"""Share of the inherited text colour that stands in for each grey in the notebook fragment.

``text-secondary`` and ``border-subtle`` are the alphas of the light tokens; ``border-strong`` is
opaque in the design, and 22 % of black on white is its light value ``#c7c7cc`` to within one
step per channel."""

BADGE_SELECTOR: Final = ".sf-badge"
"""The class selector of a status label; the renderer writes ``<span class="sf-badge">``."""


class FontFace(BaseModel):
    """One embedded font file.

    Attributes:
        family (str): The CSS family name, as the font stacks name it.
        weight (int): The CSS weight the file serves.
        file (str): The woff2 file in the ``fonts`` folder of this package.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    family: str
    weight: int
    file: str


FONT_FACES: Final = (
    FontFace(family="IBM Plex Sans", weight=400, file="IBMPlexSans-Regular.woff2"),
    FontFace(family="IBM Plex Sans", weight=600, file="IBMPlexSans-SemiBold.woff2"),
    FontFace(family="JetBrains Mono", weight=400, file="JetBrainsMono-Regular.woff2"),
    FontFace(family="JetBrains Mono", weight=600, file="JetBrainsMono-SemiBold.woff2"),
)
"""The four faces the report uses: text and data, regular and semibold."""

_RGBA: Final = re.compile(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*([\d.]+)\s*)?\)")


def flatten_colour(colour: str, over: str) -> str:
    """Composite a CSS colour on an opaque one.

    Args:
        colour (str): ``#rrggbb``, ``rgb(r,g,b)`` or ``rgba(r,g,b,a)``.
        over (str): The opaque ``#rrggbb`` underneath.

    Returns:
        str: The opaque ``#rrggbb`` a viewer sees, each channel rounded half up.

    Examples:
        >>> flatten_colour("rgba(0,0,0,.5)", "#ffffff")
        '#808080'
        >>> flatten_colour("#102030", "#ffffff")
        '#102030'
    """
    match = _RGBA.fullmatch(colour)
    if match is None:
        return colour
    alpha = 1.0 if match[4] is None else float(match[4])
    below = tuple(int(over[i : i + 2], 16) for i in (1, 3, 5))
    above = tuple(int(match[i]) for i in (1, 2, 3))
    mixed = tuple(int(alpha * a + (1 - alpha) * b + 0.5) for a, b in zip(above, below, strict=True))
    return "#{:02x}{:02x}{:02x}".format(*mixed)


def _variables(theme: Theme) -> str:
    """Write the custom properties of one theme.

    Args:
        theme (Theme): The theme whose values are written.

    Returns:
        str: ``--sf-name:value;`` declarations, one per token.
    """
    return "".join(f"--sf-{token.name}:{token.value(theme)};" for token in TOKENS)


def _rule(selector: str, *declarations: str) -> str:
    """Write one CSS rule.

    Args:
        selector (str): The selector list.
        *declarations (str): ``property:value`` pairs without the semicolon; empty ones are dropped.

    Returns:
        str: The rule.

    Examples:
        >>> _rule("h1", "margin:0", "", "color:red")
        'h1{margin:0;color:red}'
    """
    return f"{selector}{{{';'.join(d for d in declarations if d)}}}"


def _grey(name: str, *, fragment: bool) -> str:
    """Give the CSS value of a grey token.

    Args:
        name (str): ``text-secondary``, ``border-subtle`` or ``border-strong``.
        fragment (bool): True for the notebook fragment, whose theme is unknown.

    Returns:
        str: The custom property in the document; in the fragment, that share of the inherited
            text colour (`FRAGMENT_GREYS`), so it reads on a light and on a dark notebook.

    Examples:
        >>> _grey("border-subtle", fragment=False)
        'var(--sf-border-subtle)'
        >>> _grey("border-subtle", fragment=True)
        'color-mix(in srgb,currentColor 29%,transparent)'
    """
    if fragment:
        return f"color-mix(in srgb,currentColor {FRAGMENT_GREYS[name]},transparent)"
    return f"var(--sf-{name})"


def _rules(scope: str, *, fragment: bool) -> list[str]:
    """Write the component rules shared by the document and the fragment.

    Args:
        scope (str): The selector prefix: empty for the document, ``.sf-report `` for the fragment.
        fragment (bool): True for the notebook fragment: greys from the inherited text colour, no
            text colour on primary text and no card surface.

    Returns:
        list[str]: One rule per entry, every selector starting with ``scope``. Numbers are the
            ``num`` cells the renderer marks (right-aligned); the second column of the statistics
            section, which mixes numbers and words and keeps the bare ``<td>`` markup, gets tabular
            digits only.
    """
    secondary = _grey("text-secondary", fragment=fragment)
    subtle = _grey("border-subtle", fragment=fragment)
    strong = _grey("border-strong", fragment=fragment)
    primary = "" if fragment else "color:var(--sf-text-primary)"
    card = "" if fragment else "background:var(--sf-surface-card)"
    shadow = "" if fragment else f"box-shadow:{SHADOW_SM}"
    numbers = f"{scope}td.num,{scope}th.num"
    statistics = f'{scope}[data-section="statistics"] td+td'
    return [
        # Title: display face, semibold, tight tracking and leading.
        _rule(
            f"{scope}h1",
            f"font-family:{FONT_BODY}",
            f"font-size:{TEXT_2XL}",
            f"font-weight:{WEIGHT_SEMIBOLD}",
            f"letter-spacing:{TRACKING_TIGHT}",
            f"line-height:{LEADING_TIGHT}",
            f"margin:0 0 {SPACE_5}",
        ),
        # section label
        _rule(
            f"{scope}h2",
            f"font-family:{FONT_MONO}",
            "font-size:11px",
            f"font-weight:{WEIGHT_REGULAR}",
            "letter-spacing:0.08em",
            "text-transform:uppercase",
            f"color:{secondary}",
            f"border-bottom:1px solid {subtle}",
            f"padding-bottom:{SPACE_2}",
            f"margin:{SPACE_6} 0 {SPACE_3}",
        ),
        # tables
        _rule(
            f"{scope}table",
            "width:100%",
            "border-collapse:collapse",
            f"font-family:{FONT_MONO}",
            f"font-size:{TEXT_XS}",
        ),
        _rule(
            f"{scope}th",
            "text-align:left",
            "padding:9px 12px",
            f"border-bottom:1px solid {strong}",
            f"color:{secondary}",
            f"font-weight:{WEIGHT_SEMIBOLD}",
            "text-transform:uppercase",
            f"letter-spacing:{TRACKING_WIDE}",
            "font-size:10.5px",
        ),
        _rule(f"{scope}tbody tr", f"border-bottom:1px solid {subtle}"),
        _rule(f"{scope}td", "text-align:left", "padding:9px 12px", primary),
        _rule(numbers, "text-align:right", "font-variant-numeric:tabular-nums"),
        # The statistics values mix numbers and words: tabular digits, but left-aligned.
        _rule(statistics, "font-variant-numeric:tabular-nums"),
        # warning badge
        _rule(
            f"{scope}{BADGE_SELECTOR}",
            "display:inline-flex",
            "align-items:center",
            f"font-family:{FONT_MONO}",
            "font-size:10.5px",
            f"font-weight:{WEIGHT_SEMIBOLD}",
            "letter-spacing:0.03em",
            "text-transform:uppercase",
            "padding:2px 7px",
            f"border-radius:{RADIUS_FULL}",
            "background:var(--sf-warning-soft)",
            "color:var(--sf-warning)",
            "border:1px solid transparent",
        ),
        # Body scale, small, for the sentence shown instead of an empty table.
        _rule(f"{scope}section>p", f"font-size:{TEXT_SM}", f"color:{secondary}"),
        # Card: the notes.
        _rule(
            f"{scope}pre",
            f"font-family:{FONT_MONO}",
            f"font-size:{TEXT_XS}",
            f"padding:{CARD_PADDING}",
            f"border:1px solid {subtle}",
            f"border-radius:{RADIUS_LG}",
            "overflow-x:auto",
            "white-space:pre-wrap",
            card,
            shadow,
        ),
    ]


@cache
def font_face_css() -> str:
    """Write the ``@font-face`` rules that embed the report's fonts.

    Returns:
        str: One rule per entry of `FONT_FACES`, one per line, each with its woff2 file inlined as
            a base64 ``data:`` URI; built once per process.

    Examples:
        >>> faces = font_face_css().splitlines()
        >>> len(faces), faces[0].startswith("@font-face{font-family:'IBM Plex Sans';")
        (4, True)
    """
    folder = files("spectrafit.report").joinpath("fonts")
    rules: list[str] = []
    for face in FONT_FACES:
        data = b64encode(folder.joinpath(face.file).read_bytes()).decode("ascii")
        rules.append(
            f"@font-face{{font-family:'{face.family}';font-style:normal;"
            f"font-weight:{face.weight};font-display:swap;"
            f"src:url(data:font/woff2;base64,{data}) format('woff2')}}"
        )
    return "\n".join(rules)


def document_css() -> str:
    """Write the style sheet of the standalone HTML report.

    Returns:
        str: The CSS of ``render_html``: the light theme by default, the dark values under
            ``prefers-color-scheme: dark`` and the light values again, without backgrounds, in
            print. The fonts come first, embedded (`font_face_css`); no external resource.

    Examples:
        >>> css = document_css()
        >>> css.startswith("@font-face{")
        True
        >>> ":root{--sf-surface-page:#f2f2f7;" in css
        True
        >>> "@media (prefers-color-scheme:dark)" in css and "@media print" in css
        True
        >>> "@import" in css or "url(http" in css
        False
    """
    page = _rule(
        "body",
        "margin:0 auto",
        f"padding:{SPACE_6} {SPACE_4}",
        f"max-width:{LAYOUT_CONTENT}",
        f"font-family:{FONT_BODY}",
        f"font-size:{TEXT_BASE}",
        f"line-height:{LEADING_NORMAL}",
        "background:var(--sf-surface-page)",
        "color:var(--sf-text-primary)",
    )
    printed = (
        f"@media print{{:root{{{_variables('light')}}}body{{background:none;max-width:none}}"
        "pre{background:none;box-shadow:none}section{break-inside:avoid}}"
    )
    lines = [
        font_face_css(),
        f":root{{{_variables('light')}}}",
        f"@media (prefers-color-scheme:dark){{:root{{{_variables('dark')}}}}}",
        page,
        *_rules("", fragment=False),
        printed,
    ]
    return "\n".join(lines)


def fragment_css() -> str:
    """Write the style sheet of the notebook fragment.

    Returns:
        str: CSS in which every selector starts with ``.sf-report``. It sets no text or page colour
            and draws its greys from the inherited text colour; the warning badge keeps the
            inherited text on a sand tint. So the fragment reads on a light and on a dark notebook
            and restyles nothing outside its own ``div``.

    Examples:
        >>> css = fragment_css()
        >>> all(line.startswith(".sf-report") for line in css.splitlines())
        True
        >>> "@media" in css
        False
    """
    badge = f"--sf-warning:currentColor;--sf-warning-soft:{WARNING_SOFT.dark};"
    lines = [
        f".sf-report{{{badge}font-family:{FONT_BODY};line-height:{LEADING_NORMAL}}}",
        *_rules(".sf-report ", fragment=True),
    ]
    return "\n".join(lines)
