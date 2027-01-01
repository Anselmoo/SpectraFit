"""The plot styles: a scientific form in two colour sets, and the SpectraFit form.

A style is a `Target` the figure is built for, so the figure carries its style by the target id
it has always had, and every door that draws a `FigureSpec` draws the style. A figure of any other
target gets the settings the renderer had before there were styles.
"""

import re
from itertools import combinations
from typing import Final, get_args

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from spectrafit import _design_tokens
from spectrafit.notebook._render import figure_view
from spectrafit.show import mpl
from spectrafit.show.build import build
from spectrafit.show.draft import (
    NEUTRAL,
    AxisDraft,
    FigureDraft,
    LineDraft,
    PanelDraft,
    PointsDraft,
    RasterDraft,
)
from spectrafit.show.mpl import draw, render
from spectrafit.show.palette import (
    DESIGN_SYSTEM_PLOT,
    MIN_CONTRAST,
    WHITE,
    DesignToken,
    check_design_palette,
    contrast_ratio,
    luminance,
)
from spectrafit.show.spec import FigureError, FigureSpec, figure_digest
from spectrafit.show.style import PlotStyle, form_of, installed_fonts, plot_target
from spectrafit.show.validate import MIN_GREY_DIFFERENCE, validate

STYLES: Final[tuple[PlotStyle, ...]] = (
    "scientific",
    "scientific-spectrafit",
    "spectrafit",
)
SCIENTIFIC: Final[tuple[PlotStyle, ...]] = ("scientific", "scientific-spectrafit")
HOUSE_FONTS: Final = ("IBM Plex Sans", "IBM Plex Mono", "JetBrains Mono")
SHIPPED_FONT: Final = "DejaVu Sans"
X: Final = tuple(float(v) for v in np.linspace(0.0, 10.0, 21))


def _draft() -> FigureDraft:
    """Give a figure with points, a line and a map.

    Returns:
        FigureDraft: Two panels, no colour stated.
    """
    axis = AxisDraft(label="energy", unit="eV")
    traces = PanelDraft(
        x=axis,
        y=AxisDraft(label="intensity", unit="counts"),
        layers=(
            PointsDraft(x=X, y=X, label="data"),
            LineDraft(x=X, y=tuple(0.9 * v for v in X), label="model"),
        ),
    )
    grid = RasterDraft(
        values=((1.0, 2.0), (3.0, 4.0)), x0=0.0, x1=10.0, y0=0.0, y1=1.0, label="counts"
    )
    plane = PanelDraft(x=axis, y=AxisDraft(label="loss", unit="eV"), layers=(grid,), row=1)
    return FigureDraft(panels=(traces, plane), rows=2, description="traces over a map")


def _styled(name: PlotStyle) -> FigureSpec:
    return build(_draft(), plot_target(name))


def _fonts_of(figure: Figure) -> set[str]:
    """Name every font family a figure asks for in its axis titles and tick labels.

    Args:
        figure (Figure): The drawn figure.

    Returns:
        set[str]: Font names.
    """
    return {
        family
        for ax in figure.axes
        for text in (ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels())
        for family in text.get_fontfamily()
    }


def _legend_sizes(axes: Axes) -> list[float]:
    """Give the text sizes of a legend.

    Args:
        axes (Axes): Drawn Axes that have a legend.

    Returns:
        list[float]: One size in points per entry.
    """
    legend = axes.get_legend()
    assert legend is not None
    return [float(text.get_fontsize()) for text in legend.get_texts()]


def test_the_choice_is_closed() -> None:
    assert get_args(PlotStyle.__value__) == STYLES
    assert [plot_target(name).id for name in STYLES] == list(STYLES)


def test_an_unknown_style_is_refused_with_the_names_there_are() -> None:
    with pytest.raises(FigureError, match="'nature' is not a plot style") as caught:
        plot_target("nature")  # ty: ignore[invalid-argument-type]  # the refusal at run time
    assert all(name in str(caught.value) for name in STYLES)


@pytest.mark.parametrize("name", STYLES)
def test_a_styled_figure_renders_to_every_format_and_passes_the_rules(name: PlotStyle) -> None:
    spec = _styled(name)
    assert validate(spec).ok
    assert render(spec, "svg").startswith(b"<?xml")
    assert render(spec, "pdf").startswith(b"%PDF")
    assert render(spec, "png").startswith(b"\x89PNG")


def test_the_three_styles_draw_three_different_pictures() -> None:
    assert len({render(_styled(name), "svg") for name in STYLES}) == len(STYLES)


@pytest.mark.parametrize("name", STYLES)
def test_a_style_needs_no_new_field_and_survives_storage(name: PlotStyle) -> None:
    spec = _styled(name)
    assert set(FigureSpec.model_fields) == set(NEUTRAL_FIELDS)
    again = FigureSpec.model_validate_json(spec.model_dump_json())
    assert figure_digest(again) == figure_digest(spec)
    assert render(again, "svg") == render(spec, "svg")


NEUTRAL_FIELDS: Final = (
    "width_mm",
    "height_mm",
    "dpi",
    "rows",
    "cols",
    "row_ratios",
    "panels",
    "target_id",
    "target_version",
    "font_size_pt",
    "line_width_pt",
    "description",
)
"""The stored fields of a figure before there were styles."""


@pytest.mark.parametrize("name", STYLES)
def test_the_notebook_shows_the_style_the_renderer_draws(name: PlotStyle) -> None:
    spec = _styled(name)
    assert figure_view(spec).svg == render(spec, "svg").decode("utf-8")


def test_a_figure_without_a_style_keeps_the_settings_it_had() -> None:
    spec = build(_draft())
    assert form_of(spec) is None
    assert mpl.rc_settings(spec) == {
        "font.size": 8.0,
        "lines.linewidth": 1.0,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.hashsalt": "spectrafit-show",
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
    }


@given(
    target_id=st.one_of(st.sampled_from(["neutral", *STYLES]), st.text(min_size=1, max_size=12)),
    version=st.one_of(st.just("1"), st.text(min_size=1, max_size=4)),
)
def test_only_the_exact_target_of_a_style_has_a_form(target_id: str, version: str) -> None:
    spec = BASE.model_copy(update={"target_id": target_id, "target_version": version})
    known = {(plot_target(name).id, plot_target(name).version) for name in STYLES}
    assert (form_of(spec) is not None) == ((target_id, version) in known)


BASE: Final = build(_draft())


@pytest.mark.parametrize("name", STYLES)
def test_a_resized_target_keeps_its_style(name: PlotStyle) -> None:
    wide = plot_target(name).model_copy(update={"width_mm": 174.0})
    spec = build(_draft(), wide)
    assert spec.width_mm == 174.0
    form = form_of(spec)
    assert form is not None
    assert form == form_of(_styled(name))


def test_the_scientific_form_has_the_sizes_the_manual_states() -> None:
    target = plot_target("scientific")
    assert (target.font_size_pt, target.line_width_pt, target.dpi) == (7.0, 1.0, 600)
    axes = draw(_styled("scientific")).axes[0]
    for axis in (axes.xaxis, axes.yaxis):
        tick = axis.get_major_ticks()[0]
        assert tick.tick1line.get_markersize() == 2.0
        assert tick.get_tickdir() == "in"
        assert tick.label1.get_fontsize() == pytest.approx(6.0)
        assert axis.label.get_fontsize() == 7.0
    assert _legend_sizes(axes) == pytest.approx([6.0, 6.0])
    assert axes.spines["left"].get_linewidth() == 0.5
    assert to_hex(axes.spines["left"].get_edgecolor()) == "#111111"
    assert not any(line.get_visible() for line in axes.get_xgridlines())


def test_the_two_scientific_styles_differ_in_colour_only() -> None:
    plain, coloured = (plot_target(name) for name in SCIENTIFIC)
    same = {"id": "x", "palette": NEUTRAL.palette}
    assert plain.model_copy(update=same) == coloured.model_copy(update=same)
    first, second = (form_of(_styled(name)) for name in SCIENTIFIC)
    assert first is not None
    assert second is not None
    ink = {"ink": "#000000", "axis": "#000000"}
    assert first.model_copy(update=ink) == second.model_copy(update=ink)
    assert coloured.palette == plot_target("spectrafit").palette


def test_the_spectrafit_form_has_a_grid_below_the_data_and_the_inks_of_the_design_system() -> None:
    axes = draw(_styled("spectrafit")).axes[1]
    lines = axes.get_xgridlines()
    assert lines
    assert all(line.get_visible() for line in lines)
    assert to_hex(lines[0].get_color()) == _design_tokens.BORDER_STRONG.light
    assert axes.xaxis.get_zorder() < axes.images[0].get_zorder()
    assert axes.yaxis.get_zorder() < axes.images[0].get_zorder()
    assert to_hex(axes.xaxis.label.get_color()) == _design_tokens.TEXT_PRIMARY.light


def test_the_spectrafit_form_has_the_size_the_manual_states_and_its_own_line_and_text_sizes() -> (
    None
):
    spec = _styled("spectrafit")
    assert (spec.width_mm, spec.font_size_pt) == (120.0, 8.0)
    axes = draw(spec).axes[0]
    assert [axes.spines[side].get_linewidth() for side in ("left", "bottom")] == [0.8, 0.8]
    for axis in (axes.xaxis, axes.yaxis):
        assert axis.get_major_ticks()[0].label1.get_fontsize() == pytest.approx(7.2)
    assert _legend_sizes(axes) == pytest.approx([7.2, 7.2])


@pytest.mark.parametrize("name", STYLES)
def test_limits_and_ticks_stay_those_of_the_spec(name: PlotStyle) -> None:
    spec = _styled(name)
    for ax, panel in zip(draw(spec).axes, spec.panels, strict=False):
        assert ax.get_xlim() == (panel.x.lo, panel.x.hi)
        assert tuple(ax.get_xticks()) == panel.x.ticks
        assert tuple(ax.get_yticks()) == panel.y.ticks
        assert len(ax.xaxis.get_minorticklocs()) == 0


@pytest.mark.parametrize("name", STYLES)
def test_no_style_needs_an_installed_font(
    name: PlotStyle, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(font_manager.fontManager, "get_font_names", lambda: [SHIPPED_FONT])
    assert render(_styled(name), "pdf").startswith(b"%PDF")
    assert _fonts_of(draw(_styled(name))) == {SHIPPED_FONT}
    assert "not found" not in caplog.text


def test_the_first_installed_font_of_a_form_wins_and_the_shipped_one_fills_gaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    form = form_of(_styled("scientific"))
    assert form is not None
    monkeypatch.setattr(
        font_manager.fontManager, "get_font_names", lambda: ["Liberation Sans", "Arial", "Other"]
    )
    assert installed_fonts(form) == ("Arial", SHIPPED_FONT)
    monkeypatch.setattr(font_manager.fontManager, "get_font_names", lambda: ["Other"])
    assert installed_fonts(form) == (SHIPPED_FONT,)


@pytest.mark.parametrize("name", SCIENTIFIC)
def test_a_journal_figure_has_no_house_font_even_where_one_is_installed(
    name: PlotStyle, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        font_manager.fontManager, "get_font_names", lambda: [*HOUSE_FONTS, SHIPPED_FONT]
    )
    assert _fonts_of(draw(_styled(name))) == {SHIPPED_FONT}


@pytest.mark.parametrize("name", SCIENTIFIC)
@pytest.mark.parametrize("fmt", ["svg", "pdf", "png"])
def test_a_journal_figure_carries_no_brand_name(name: PlotStyle, fmt: mpl.Format) -> None:
    file = render(_styled(name), fmt).lower()
    assert not re.search(rb"spectrafit|plex|jetbrains", file)


def test_the_spectrafit_form_asks_for_the_body_font_of_the_design_system() -> None:
    form = form_of(_styled("spectrafit"))
    assert form is not None
    assert _design_tokens.FONT_BODY.startswith(f"'{form.fonts[0]}'")


def _tokens(colours: tuple[str, ...]) -> tuple[DesignToken, ...]:
    """Name the colours of a white-paper palette by themselves for the palette check.

    Args:
        colours (tuple[str, ...]): The palette.

    Returns:
        tuple[DesignToken, ...]: One token per colour, equal in both themes.
    """
    return tuple(DesignToken(name=colour, light=colour, dark=colour) for colour in colours)


def _too_close(name: PlotStyle) -> dict[str, set[tuple[str, str]]]:
    """Find the pairs of a style's colours that a colour-blind reader can mix up.

    Args:
        name (PlotStyle): The style.

    Returns:
        dict[str, set[tuple[str, str]]]: The pairs under `MIN_CVD_DELTA_E` per vision.
    """
    found: dict[str, set[tuple[str, str]]] = {}
    for row in check_design_palette(_tokens(plot_target(name).palette)).failing_separation:
        if row.theme == "light":
            found.setdefault(row.vision, set()).add((row.first, row.second))
    return found


@pytest.mark.parametrize("name", STYLES)
def test_every_colour_of_a_style_has_three_to_one_against_white(name: PlotStyle) -> None:
    assert all(
        contrast_ratio(colour, WHITE) >= MIN_CONTRAST for colour in plot_target(name).palette
    )


def test_the_spectrafit_colours_stay_apart_for_colour_blind_readers() -> None:
    assert plot_target("spectrafit").palette == (
        "#000000",
        *(token.light for token in DESIGN_SYSTEM_PLOT),
    )
    assert _too_close("spectrafit") == {}


def test_the_scientific_colours_that_a_colour_blind_reader_mixes_up_are_known() -> None:
    blue, vermilion, green, purple, sand, sky = (
        "#0072b2",
        "#d55e00",
        "#008060",
        "#a8558a",
        "#b07800",
        "#2f8ac4",
    )
    assert plot_target("scientific").palette == (
        "#111111",
        vermilion,
        blue,
        green,
        purple,
        sand,
        sky,
    )
    assert _too_close("scientific") == {
        "normal": {(blue, sky)},
        "deuteranopia": {(vermilion, sand), (blue, sky)},
        "protanopia": {(vermilion, sand), (blue, sky)},
        "tritanopia": {(blue, sky), (blue, green), (green, sky), (purple, sand)},
    }


@pytest.mark.parametrize(
    ("name", "close", "pairs"), [("scientific", 16, 21), ("spectrafit", 26, 36)]
)
def test_most_colour_pairs_of_a_style_are_alike_in_grey_print(
    name: PlotStyle, close: int, pairs: int
) -> None:
    levels = [luminance(colour) for colour in plot_target(name).palette]
    gaps = [abs(one - other) for one, other in combinations(levels, 2)]
    assert len(gaps) == pairs
    assert sum(gap < MIN_GREY_DIFFERENCE for gap in gaps) == close


@pytest.mark.parametrize("name", STYLES)
def test_two_series_that_only_colour_tells_apart_are_refused_in_every_style(
    name: PlotStyle,
) -> None:
    lines = tuple(LineDraft(x=X, y=tuple(k * v for v in X), label=f"s{k}") for k in (1.0, 2.0))
    panel = PanelDraft(
        x=AxisDraft(label="x", unit="1"), y=AxisDraft(label="y", unit="1"), layers=lines
    )
    spec = build(FigureDraft(panels=(panel,), description="two lines"), plot_target(name))
    assert [finding.rule for finding in validate(spec).blocking] == ["colour-alone"]
