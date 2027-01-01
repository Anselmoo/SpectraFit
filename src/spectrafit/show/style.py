"""The plot styles: a scientific form in two colour sets, and the SpectraFit form.

A style is a built-in `Target` (size, type, line width, palette) together with a `Form` (fonts,
inks, ticks, grid). A caller picks one of the three names of `PlotStyle` and passes
`plot_target` of it as the ``target`` of any builder:

| Style | Form | Colours | For |
|---|---|---|---|
| ``scientific`` | scientific style | scientific style | papers |
| ``scientific-spectrafit`` | scientific style | SpectraFit style | papers |
| ``spectrafit`` | SpectraFit style | SpectraFit style | documentation, reports |

The figure carries its style by its target id and version, which it stores anyway. So the style
follows a figure into a notebook, a report bundle or a file read back, and no field is added. A
figure for any other target, the neutral one included, has no form and is drawn as before.

SpectraFit colours may be used in a journal figure. Its logo and its house fonts may not: a
scientific form lists journal fonts only, and no style draws a logo or a name.

The first font of a form that is installed is used, and DejaVu Sans, which matplotlib ships,
stands in for all of them and for each glyph the font lacks. The text widths, and with them the
bytes of a styled file, therefore depend on the fonts of the machine.

The sizes and colours of the scientific style are the author's own work; two of its colours,
``#0072b2`` and ``#d55e00``, are values of Okabe and Ito (source in ``palette.py``). It has no minor
ticks: a renderer draws only the ticks of the spec, and the spec has none.
"""

from typing import Final, Literal

from matplotlib import font_manager
from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveFloat

from spectrafit._design_tokens import BORDER_STRONG, TEXT_PRIMARY
from spectrafit.show.draft import Target
from spectrafit.show.palette import DESIGN_SYSTEM_PLOT, SCIENTIFIC_INK, SCIENTIFIC_SERIES
from spectrafit.show.spec import FigureError, FigureSpec, Hex, Name

type PlotStyle = Literal["scientific", "scientific-spectrafit", "spectrafit"]
"""The plot styles."""

SHIPPED_FONT: Final = "DejaVu Sans"
"""The font matplotlib ships, so it is there without an installed font."""


class Form(BaseModel):
    """What a style sets beyond the size, type and palette of its target.

    Attributes:
        fonts (tuple[Name, ...]): Wanted fonts, best first; `SHIPPED_FONT` is always the last.
        ink (Hex): Colour of titles, tick labels and the legend.
        axis (Hex): Colour of axis lines and tick marks.
        grid (Hex | None): Colour of grid lines at the ticks, below the data; None for no grid.
        axis_line_pt (PositiveFloat): Width of axis lines and tick marks in points.
        grid_line_pt (PositiveFloat): Width of grid lines in points.
        tick_length_pt (NonNegativeFloat): Length of a tick mark in points; 0 draws none.
        small_text (PositiveFloat): Size of tick labels and legend as a part of the base size.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    fonts: tuple[Name, ...] = Field(min_length=1)
    ink: Hex
    axis: Hex
    grid: Hex | None = None
    axis_line_pt: PositiveFloat
    grid_line_pt: PositiveFloat = 0.5
    tick_length_pt: NonNegativeFloat
    small_text: PositiveFloat = Field(le=1.0)


_SPECTRAFIT_COLOURS: Final = (
    TEXT_PRIMARY.light,
    *(token.light for token in DESIGN_SYSTEM_PLOT),
)

_SCIENTIFIC: Final = Target(
    id="scientific",
    version="1",
    width_mm=84.0,
    height_mm=63.0,
    dpi=600,
    font_size_pt=7.0,
    line_width_pt=1.0,
    palette=(SCIENTIFIC_INK, SCIENTIFIC_SERIES[1], SCIENTIFIC_SERIES[0], *SCIENTIFIC_SERIES[2:]),
)
_SCIENTIFIC_SPECTRAFIT: Final = _SCIENTIFIC.model_copy(
    update={"id": "scientific-spectrafit", "palette": _SPECTRAFIT_COLOURS}
)
_SPECTRAFIT: Final = Target(
    id="spectrafit",
    version="1",
    width_mm=120.0,
    height_mm=80.0,
    dpi=300,
    font_size_pt=8.0,
    line_width_pt=1.2,
    palette=_SPECTRAFIT_COLOURS,
)

_SCIENTIFIC_FORM: Final = Form(
    fonts=("Arial", "Helvetica", "Arimo", "Liberation Sans", "Nimbus Sans"),
    ink=SCIENTIFIC_INK,
    axis=SCIENTIFIC_INK,
    axis_line_pt=0.5,
    tick_length_pt=2.0,
    small_text=6.0 / 7.0,
)
_SCIENTIFIC_SPECTRAFIT_FORM: Final = _SCIENTIFIC_FORM.model_copy(
    update={"ink": TEXT_PRIMARY.light, "axis": TEXT_PRIMARY.light}
)
_SPECTRAFIT_FORM: Final = Form(
    fonts=("IBM Plex Sans",),
    ink=TEXT_PRIMARY.light,
    axis=BORDER_STRONG.light,
    grid=BORDER_STRONG.light,
    axis_line_pt=0.8,
    grid_line_pt=0.4,
    tick_length_pt=0.0,
    small_text=0.9,
)


def plot_target(style: PlotStyle) -> Target:
    """Give the target of a plot style, to pass as ``target`` to a builder.

    The data come first in most figures and a palette is used in order, so both palettes start
    with the ink: points black, then the fitted curve, then its components.

    Args:
        style (PlotStyle): The style.

    Returns:
        Target: 84 mm wide at 7 pt for the scientific styles, 120 mm at 8 pt for
            ``spectrafit``. A copy with another size keeps the style.

    Raises:
        FigureError: If there is no style of this name.

    Examples:
        >>> plot_target("scientific").width_mm
        84.0
    """
    match style:
        case "scientific":
            return _SCIENTIFIC
        case "scientific-spectrafit":
            return _SCIENTIFIC_SPECTRAFIT
        case "spectrafit":
            return _SPECTRAFIT
        case _:
            problem = f"{style!r} is not a plot style"
            raise FigureError(problem, "take scientific, scientific-spectrafit or spectrafit")


def form_of(spec: FigureSpec) -> Form | None:
    """Give the form of the style a figure was built for.

    Args:
        spec (FigureSpec): The figure.

    Returns:
        Form | None: The form, or None if the target is not exactly that of a style: a target
            of another version is not drawn as if it were this one.
    """
    forms = (
        (_SCIENTIFIC, _SCIENTIFIC_FORM),
        (_SCIENTIFIC_SPECTRAFIT, _SCIENTIFIC_SPECTRAFIT_FORM),
        (_SPECTRAFIT, _SPECTRAFIT_FORM),
    )
    for target, form in forms:
        if (target.id, target.version) == (spec.target_id, spec.target_version):
            return form
    return None


def installed_fonts(form: Form) -> tuple[str, ...]:
    """Give the fonts to draw with.

    Args:
        form (Form): The form.

    Returns:
        tuple[str, ...]: The first font of the form that matplotlib finds, if any, then
            `SHIPPED_FONT` for the glyphs it lacks.
    """
    there = frozenset(font_manager.fontManager.get_font_names())
    return (*[name for name in form.fonts if name in there][:1], SHIPPED_FONT)
