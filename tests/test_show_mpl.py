"""The matplotlib renderer draws only what the spec says.

Every limit, tick and tick label is read back from the matplotlib Axes and compared with the
spec; SVG and PDF bytes are identical for the same spec.
"""

import ast
import itertools
import math
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import AsinhNorm, LogNorm, Normalize
from matplotlib.figure import Figure
from tests.prep_signals import raw

import spectrafit.show
from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.show.build import build
from spectrafit.show.builders import fit_figure, qq_figure, signal_figure, waterfall
from spectrafit.show.draft import (
    NEUTRAL,
    AxisDraft,
    BandDraft,
    Explicit,
    FigureDraft,
    LineDraft,
    PanelDraft,
    PathDraft,
    PointsDraft,
    RasterDraft,
    RectDraft,
    RuleDraft,
    SecondaryDraft,
    TextDraft,
)
from spectrafit.show.mpl import PDF_PICTURE_FROM, SVG_PICTURE_FROM, draw, render
from spectrafit.show.spec import (
    ASINH_WIDTH_FRACTION,
    Affine,
    AxisSpec,
    AxisTransform,
    FigureError,
    FigureSpec,
    Panel,
    Raster,
    RasterNorm,
    Reciprocal,
)
from spectrafit.show.validate import FigureRuleError
from spectrafit.synthetic import SyntheticSignal, scenario

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
X = tuple(float(v) for v in np.linspace(1.0, 100.0, 50))


def _all_kinds() -> FigureSpec:
    grid = tuple(tuple(float(r * 4 + c) for c in range(4)) for r in range(3))
    panel = PanelDraft(
        x=AxisDraft(label="energy", unit="eV"),
        y=AxisDraft(label="intensity", unit="counts"),
        layers=(
            LineDraft(x=X, y=tuple(v * 0.5 for v in X), label="line"),
            PointsDraft(x=X, y=X, y_err=(1.0,) * 50, x_err=(0.5,) * 50, label="points"),
            BandDraft(x=X, y_low=tuple(v - 5 for v in X), y_high=tuple(v + 5 for v in X)),
            RectDraft(
                x0=(10.0, 40.0), x1=(20.0, 50.0), y0=(0.0, 0.0), y1=(30.0, 60.0), label="bins"
            ),
            RuleDraft(orientation="horizontal", value=50.0),
            RuleDraft(orientation="vertical", value=30.0, label="mark"),
            RasterDraft(
                values=grid,
                x0=60.0,
                x1=90.0,
                y0=0.0,
                y1=20.0,
                limits=Explicit(vmin=0.0, vmax=11.0),
                label="map",
            ),
            PathDraft(x=(5.0, 15.0, 10.0), y=(70.0, 70.0, 90.0), closed=True, fill="#cccccc"),
            PathDraft(x=(5.0, 15.0, 10.0), y=(95.0, 95.0, 99.0)),
            TextDraft(x=50.0, y=95.0, text="A1 = 3.2", anchor="center"),
        ),
    )
    return build(FigureDraft(panels=(panel,), description="every layer kind"))


def _log_two_panel() -> FigureSpec:
    top = PanelDraft(
        x=AxisDraft(label="energy", unit="eV", scale="log"),
        y=AxisDraft(label="intensity", unit="counts", scale="log"),
        layers=(LineDraft(x=X, y=tuple(v**2 for v in X)),),
    )
    bottom = PanelDraft(
        x=AxisDraft(label="energy", unit="eV"),
        y=AxisDraft(label="residual", unit="counts"),
        layers=(LineDraft(x=X, y=tuple(np.cos(v) for v in X)),),
        row=1,
    )
    return build(
        FigureDraft(
            panels=(top, bottom), rows=2, row_ratios=(3.0, 1.0), description="log over linear"
        )
    )


def _g1() -> SyntheticSignal:
    return scenario("G1", replicate=0)


def _signal_figure() -> FigureSpec:
    g1 = _g1()
    return signal_figure(
        raw(g1.axis, g1.values, sigma=g1.sigma, axis_unit="eV", value_unit="counts")
    )


def _fit_figure() -> FigureSpec:
    g1 = _g1()
    data = FitData(x=g1.axis, y=g1.values, sigma=g1.sigma, axis_unit="1", value_unit="1")
    result = fit_spectrum(FitRequest(model=g1.spec.model, data=data))
    return fit_figure(result, x_unit="eV", y_unit="counts")


def _qq_figure() -> FigureSpec:
    g1 = _g1()
    data = FitData(x=g1.axis, y=g1.values, sigma=g1.sigma, axis_unit="1", value_unit="1")
    return qq_figure(fit_spectrum(FitRequest(model=g1.spec.model, data=data)))


def _waterfall() -> FigureSpec:
    x = np.linspace(0.0, 10.0, 60)
    traces = [
        raw(x, np.exp(-((x - 3.0 - k) ** 2)), axis_unit="eV", value_unit="counts") for k in range(3)
    ]
    return waterfall(traces)


@pytest.mark.parametrize(
    "make",
    [_all_kinds, _log_two_panel, _signal_figure, _fit_figure, _qq_figure, _waterfall],
    ids=["all-kinds", "log-two-panel", "signal", "fit", "qq", "waterfall"],
)
def test_each_spec_renders_to_svg_pdf_and_png(make: Callable[[], FigureSpec]) -> None:
    spec = make()
    svg, pdf, png = render(spec, "svg"), render(spec, "pdf"), render(spec, "png")
    assert svg.lstrip().startswith(b"<?xml")
    assert b"<svg" in svg
    assert pdf.startswith(b"%PDF-")
    assert pdf.rstrip().endswith(b"%%EOF")
    assert png.startswith(PNG_MAGIC)
    assert len(svg) > 1000
    assert len(pdf) > 1000
    assert len(png) > 1000


def test_svg_and_pdf_bytes_are_identical_on_two_renders() -> None:
    spec = _all_kinds()
    assert render(spec, "svg") == render(spec, "svg")
    assert render(spec, "pdf") == render(spec, "pdf")
    assert render(spec, "png") == render(spec, "png")
    assert render(spec, "svg") != render(_log_two_panel(), "svg")


def test_output_carries_no_date_and_no_brand_font() -> None:
    spec = _all_kinds()
    svg, pdf = render(spec, "svg"), render(spec, "pdf")
    assert b"<dc:date>" not in svg
    assert b"CreationDate" not in pdf
    assert b"ModDate" not in pdf
    for blob in (svg, pdf):
        assert b"IBM Plex" not in blob
        assert b"JetBrains" not in blob


def test_a_stored_spec_renders_to_the_same_bytes_and_limits() -> None:
    spec = _all_kinds()
    stored = FigureSpec.model_validate_json(spec.model_dump_json())
    assert render(stored, "svg") == render(spec, "svg")
    assert render(stored, "pdf") == render(spec, "pdf")
    assert draw(stored).axes[0].images[0].get_clim() == (0.0, 11.0)


def test_a_figure_without_labels_has_no_legend() -> None:
    draft = FigureDraft(
        panels=(
            PanelDraft(
                x=AxisDraft(label="e", unit="eV"),
                y=AxisDraft(label="i", unit="counts"),
                layers=(LineDraft(x=(0.0, 1.0), y=(0.0, 1.0)),),
            ),
        ),
        description="plain",
    )
    assert draw(build(draft)).axes[0].get_legend() is None


def test_the_description_is_the_title_of_the_file() -> None:
    spec = _all_kinds()
    assert b"<dc:title>every layer kind</dc:title>" in render(spec, "svg")
    assert b"/Title (every layer kind)" in render(spec, "pdf")


def test_png_size_follows_millimetres_and_dpi() -> None:
    spec = _all_kinds()
    png = render(spec, "png")
    width, height = struct.unpack(">II", png[16:24])
    assert width == math.floor(spec.width_mm / 25.4 * spec.dpi)
    assert height == math.floor(spec.height_mm / 25.4 * spec.dpi)
    low = spec.model_copy(update={"dpi": 100})
    width, height = struct.unpack(">II", render(low, "png")[16:24])
    assert (width, height) == (math.floor(120 / 25.4 * 100), math.floor(80 / 25.4 * 100))


def test_the_figure_has_the_physical_size_of_the_spec() -> None:
    figure = draw(_all_kinds())
    width, height = figure.get_size_inches()
    assert width * 25.4 == pytest.approx(120.0)
    assert height * 25.4 == pytest.approx(80.0)


@pytest.mark.parametrize("make", [_all_kinds, _log_two_panel], ids=["all-kinds", "log-two-panel"])
def test_axes_report_exactly_the_limits_and_ticks_of_the_spec(
    make: Callable[[], FigureSpec],
) -> None:
    spec = make()
    figure = draw(spec)
    axes = figure.axes[: len(spec.panels)]
    assert len(axes) == len(spec.panels)
    for ax, panel in zip(axes, spec.panels, strict=True):
        assert ax.get_xlim() == (panel.x.lo, panel.x.hi)
        assert ax.get_ylim() == (panel.y.lo, panel.y.hi)
        assert ax.get_xscale() == panel.x.scale
        assert ax.get_yscale() == panel.y.scale
        assert not ax.get_autoscalex_on()
        assert not ax.get_autoscaley_on()
        np.testing.assert_array_equal(ax.get_xticks(), panel.x.ticks)
        np.testing.assert_array_equal(ax.get_yticks(), panel.y.ticks)
        assert [t.get_text() for t in ax.get_xticklabels()] == list(panel.x.tick_labels)
        assert [t.get_text() for t in ax.get_yticklabels()] == list(panel.y.tick_labels)
        assert len(ax.xaxis.get_minorticklocs()) == 0
        assert len(ax.yaxis.get_minorticklocs()) == 0
        assert ax.get_xlabel() == f"{panel.x.label} ({panel.x.unit})"
        assert ax.get_ylabel() == f"{panel.y.label} ({panel.y.unit})"


def test_ticks_and_limits_survive_a_full_draw() -> None:
    spec = _log_two_panel()
    figure = draw(spec)
    figure.canvas.draw()
    for ax, panel in zip(figure.axes, spec.panels, strict=True):
        assert ax.get_xlim() == (panel.x.lo, panel.x.hi)
        assert ax.get_ylim() == (panel.y.lo, panel.y.hi)
        np.testing.assert_array_equal(ax.get_yticks(), panel.y.ticks)


def test_row_ratios_set_the_panel_heights() -> None:
    figure = draw(_log_two_panel())
    top, bottom = figure.axes
    assert top.get_position().height / bottom.get_position().height == pytest.approx(3.0, rel=0.1)
    assert top.get_position().y0 > bottom.get_position().y0


def test_every_layer_kind_is_drawn() -> None:
    ax = draw(_all_kinds()).axes[0]
    assert len(ax.images) == 1
    assert any(isinstance(c, PolyCollection) for c in ax.collections)
    assert len(ax.patches) == 2
    assert [t.get_text() for t in ax.texts] == ["A1 = 3.2"]
    legend = ax.get_legend()
    assert legend is not None
    assert {t.get_text() for t in legend.get_texts()} >= {"line", "points", "bins", "mark"}


def test_raster_uses_the_colour_limits_of_the_spec_and_a_colour_bar() -> None:
    figure = draw(_all_kinds())
    image = figure.axes[0].images[0]
    assert image.get_clim() == (0.0, 11.0)
    assert image.get_cmap().name == "viridis"
    assert list(image.get_extent()) == [60.0, 90.0, 0.0, 20.0]
    assert len(figure.axes) == 2
    assert figure.axes[1].get_ylabel() == "map"


def test_display_transform_is_applied_when_drawing() -> None:
    draft = FigureDraft(
        panels=(
            PanelDraft(
                x=AxisDraft(label="e", unit="eV"),
                y=AxisDraft(label="i", unit="counts"),
                layers=(
                    LineDraft(
                        x=(0.0, 1.0), y=(1.0, 2.0), scale=10.0, offset=5.0, transform_label="x10 +5"
                    ),
                    PointsDraft(
                        x=(0.0, 1.0),
                        y=(1.0, 2.0),
                        y_err=(0.5, 0.5),
                        scale=-2.0,
                        offset=0.0,
                        transform_label="x-2",
                    ),
                ),
            ),
        ),
        description="transforms",
    )
    spec = build(draft)
    ax = draw(spec).axes[0]
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), [15.0, 25.0])
    legend = ax.get_legend()
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == ["x10 +5", "x-2"]
    markers = [line for line in ax.lines if line.get_marker() == "o"]
    np.testing.assert_array_equal(markers[0].get_ydata(), [-2.0, -4.0])
    bars = ax.collections[0]
    assert isinstance(bars, LineCollection)
    segments = [seg.tolist() for seg in bars.get_segments()]
    assert segments == [[[0.0, -3.0], [0.0, -1.0]], [[1.0, -5.0], [1.0, -3.0]]]
    assert spec.panels[0].y.lo < -5.0


def test_a_blocking_rule_stops_the_render_before_any_bytes() -> None:
    draft = FigureDraft(
        panels=(
            PanelDraft(
                x=AxisDraft(label="e", unit="eV"),
                y=AxisDraft(label="i", unit="counts"),
                layers=(
                    RasterDraft(values=((0.0, 1.0),), x0=0.0, x1=1.0, y0=0.0, y1=1.0, cmap="jet"),
                ),
            ),
        ),
        description="jet",
    )
    spec = build(draft)
    out = None
    with pytest.raises(FigureRuleError, match="colormap"):
        out = render(spec, "svg")
    assert out is None
    with pytest.raises(FigureRuleError):
        draw(spec)


def test_an_unknown_format_is_refused() -> None:
    with pytest.raises(FigureError, match="format 'tiff'"):
        render(_all_kinds(), "tiff")  # ty: ignore[invalid-argument-type]  # a runtime string from a door


def test_rendering_leaves_matplotlib_global_state_alone() -> None:
    before = dict(mpl.rcParams)
    render(_all_kinds(), "svg")
    render(_all_kinds(), "pdf")
    assert dict(mpl.rcParams) == before


def test_no_figure_stays_open_in_a_global_registry() -> None:
    import matplotlib.pyplot as plt  # noqa: PLC0415  # only to prove pyplot holds no figure

    render(_all_kinds(), "png")
    assert plt.get_fignums() == []


def test_the_renderer_never_imports_pyplot_or_a_gui_backend() -> None:
    source = (Path(spectrafit.show.__file__).parent / "mpl.py").read_text()
    imports = {
        alias.name
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    } | {
        node.module
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert not any("pyplot" in name for name in imports)


def test_no_decimation_code_path_is_lttb() -> None:
    root = Path(spectrafit.show.__file__).parent
    names = {
        node.name.lower()
        for path in root.glob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef | ast.ClassDef)
    }
    assert not any("lttb" in name or "largest_triangle" in name for name in names)
    assert any("m4" in name for name in names)


def test_neutral_target_is_the_default_size() -> None:
    assert (NEUTRAL.width_mm, NEUTRAL.height_mm) == (120.0, 80.0)


def _grid_spec(norm: RasterNorm, vmin: float, vmax: float) -> FigureSpec:
    layer = Raster(
        values=((2.0, 3.0, 4.0), (5.0, 6.0, 7.0)),
        x0=0.0,
        x1=1.0,
        y0=0.0,
        y1=1.0,
        vmin=vmin,
        vmax=vmax,
        cmap="viridis",
        norm=norm,
    )
    axis = AxisSpec(label="x", unit="", lo=0.0, hi=1.0, ticks=(0.0, 1.0), tick_labels=("0", "1"))
    panel = Panel(x=axis, y=axis, layers=(layer,))
    return FigureSpec(
        width_mm=85.0,
        height_mm=60.0,
        row_ratios=(1.0,),
        panels=(panel,),
        target_id="t",
        target_version="1",
        font_size_pt=8.0,
        line_width_pt=1.0,
        description="a grid",
    )


@pytest.mark.parametrize("norm", ["linear", "log", "asinh"])
def test_the_renderer_takes_colour_limits_from_the_spec_not_from_the_data(
    norm: RasterNorm,
) -> None:
    image = draw(_grid_spec(norm, 0.5, 40.0)).axes[0].images[0]
    assert image.get_clim() == (0.5, 40.0)
    assert image.norm.vmin == 0.5
    assert image.norm.vmax == 40.0


@pytest.mark.parametrize(
    ("norm", "cls"), [("linear", Normalize), ("log", LogNorm), ("asinh", AsinhNorm)]
)
def test_the_renderer_draws_each_norm_with_its_own_matplotlib_norm(
    norm: RasterNorm, cls: type[Normalize]
) -> None:
    image = draw(_grid_spec(norm, 1.0, 10.0)).axes[0].images[0]
    assert type(image.norm) is cls
    colours = image.norm(np.array([1.0, 3.0, 10.0]))
    assert colours[0] == 0.0
    assert colours[2] == 1.0
    log = (np.log10(3.0) - 0.0) / 1.0
    expected = {"linear": 2.0 / 9.0, "log": log}
    if norm in expected:
        assert colours[1] == pytest.approx(expected[norm])
    else:
        width = ASINH_WIDTH_FRACTION * 9.0
        span = np.arcsinh(10.0 / width) - np.arcsinh(1.0 / width)
        assert colours[1] == pytest.approx(
            (np.arcsinh(3.0 / width) - np.arcsinh(1.0 / width)) / span
        )


def _extents(fig: Figure, ax_index: int, *, horizontal: bool) -> list[tuple[float, float]]:
    fig.draw_without_rendering()
    ax = fig.axes[ax_index]
    labels = ax.get_xticklabels() if horizontal else ax.get_yticklabels()
    boxes = [t.get_window_extent() for t in labels if t.get_text()]
    return sorted((b.x0, b.x1) if horizontal else (b.y0, b.y1) for b in boxes)


SECONDARY_CASES = [
    (Reciprocal(scale=12398.419843320026), (2.0, 12.0), 8.0),
    (Reciprocal(scale=12398.419843320026), (2.0, 12.0), 14.0),
    (Reciprocal(scale=12398.419843320026), (7100.0, 7180.0), 8.0),
    (Affine(scale=8065.54, offset=0.0), (0.001, 0.02), 8.0),
    (Affine(scale=1.0e7, offset=-123456.789), (0.5, 0.6), 14.0),
    (Affine(scale=1.0, offset=273.15), (-40.0, 400.0), 10.0),
]


@pytest.mark.parametrize(("transform", "limits", "font"), SECONDARY_CASES)
def test_top_axis_labels_do_not_overlap_at_85_mm(
    transform: AxisTransform, limits: tuple[float, float], font: float
) -> None:
    second = SecondaryDraft(label="other", unit="u", transform=transform)
    x = AxisDraft(label="energy", unit="eV", limits=limits, secondary=second)
    panel = PanelDraft(
        x=x, y=AxisDraft(label="i", unit="a.u."), layers=(LineDraft(x=limits, y=(1.0, 2.0)),)
    )
    target = NEUTRAL.model_copy(update={"width_mm": 85.0, "font_size_pt": font})
    spec = build(FigureDraft(panels=(panel,), description="a top axis"), target)
    sec = spec.panels[0].x.secondary
    assert sec is not None
    fig = draw(spec)
    assert fig.get_figwidth() * 25.4 == pytest.approx(85.0)
    top = fig.axes[1]
    assert [t.get_text() for t in top.get_xticklabels()] == list(sec.tick_labels)
    assert tuple(top.get_xticks()) == sec.ticks
    assert top.get_xlim() == (spec.panels[0].x.lo, spec.panels[0].x.hi)
    boxes = _extents(fig, 1, horizontal=True)
    assert len(boxes) == len(sec.tick_labels)
    assert all(a_end < b_start for (_, a_end), (b_start, _) in itertools.pairwise(boxes))


def test_right_axis_labels_do_not_overlap_in_height() -> None:
    second = SecondaryDraft(label="other", unit="u", transform=Affine(scale=3.0, offset=-7.0))
    y = AxisDraft(label="i", unit="a.u.", limits=(0.0, 100.0), secondary=second)
    panel = PanelDraft(
        x=AxisDraft(label="e", unit="eV"), y=y, layers=(LineDraft(x=(0.0, 1.0), y=(1.0, 2.0)),)
    )
    target = NEUTRAL.model_copy(update={"width_mm": 85.0, "height_mm": 40.0, "font_size_pt": 12.0})
    spec = build(FigureDraft(panels=(panel,), description="a right axis"), target)
    sec = spec.panels[0].y.secondary
    assert sec is not None
    fig = draw(spec)
    boxes = _extents(fig, 1, horizontal=False)
    assert len(boxes) == len(sec.tick_labels) >= 1
    assert all(a_end < b_start for (_, a_end), (b_start, _) in itertools.pairwise(boxes))


def test_a_spec_without_a_secondary_axis_draws_no_twin() -> None:
    assert len(draw(_log_two_panel()).axes) == 2


def _quantile_spec(scale: float) -> FigureSpec:
    rng = np.random.default_rng(11)
    grid = tuple(tuple(float(v) for v in row) for row in scale * rng.gamma(2.0, 3.0, (20, 30)))
    layer = RasterDraft(values=grid, x0=0.0, x1=1.0, y0=0.0, y1=1.0)
    panel = PanelDraft(
        x=AxisDraft(label="x", unit=""), y=AxisDraft(label="y", unit=""), layers=(layer,)
    )
    return build(FigureDraft(panels=(panel,), description="a map from quantiles"))


def test_a_json_round_trip_keeps_the_limits_after_the_data_is_rebuilt() -> None:
    original = _quantile_spec(1.0)
    stored = original.model_dump_json()
    rebuilt = _quantile_spec(1.5)
    assert rebuilt.panels[0].layers[0] != original.panels[0].layers[0]
    restored = FigureSpec.model_validate_json(stored)
    clim = draw(original).axes[0].images[0].get_clim()
    assert draw(restored).axes[0].images[0].get_clim() == clim
    assert draw(rebuilt).axes[0].images[0].get_clim() != clim
    assert render(restored, "svg") == render(original, "svg")
    assert render(restored, "pdf") == render(original, "pdf")


@pytest.mark.parametrize(
    ("fmt", "limit", "mark"),
    [("pdf", PDF_PICTURE_FROM, b"/Subtype /Image"), ("svg", SVG_PICTURE_FROM, b"<image")],
)
def test_many_markers_are_one_picture_and_the_line_and_the_text_stay_vectors(
    fmt: Literal["pdf", "svg"], limit: int, mark: bytes
) -> None:
    """One point below the limit nothing is a picture; from it on the file stops growing."""
    held: list[bytes] = []
    for count in (limit - 1, limit, 2 * limit):
        x = tuple(np.linspace(0.0, 1.0, count).tolist())
        draft = PanelDraft(
            x=AxisDraft(label="x", unit=""),
            y=AxisDraft(label="y", unit=""),
            layers=(PointsDraft(x=x, y=x, y_err=x), LineDraft(x=x[:9], y=x[:9])),
        )
        held.append(render(build(FigureDraft(panels=(draft,), description="many")), fmt))
    assert [mark in drawn for drawn in held] == [False, True, True]
    assert len(held[2]) < 1.1 * len(held[1])
    line = b"stroke: #d55e00" if fmt == "svg" else b"0.8352941176 0.368627451 0 RG"
    assert all(line in drawn for drawn in held)
