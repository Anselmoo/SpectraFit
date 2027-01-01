"""Each layer kind becomes the matplotlib artist the spec describes, property by property.

The renderer must pass colour, style, opacity, stacking order, labels and extents from the spec
to the artist; a dropped argument would fall back to a matplotlib default that looks plausible
(mutation testing of `spectrafit.show.mpl`).
"""

import struct

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.container import ErrorbarContainer
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.patches import Polygon
from matplotlib.typing import ColorType
from numpy.typing import ArrayLike

from spectrafit.show.build import build
from spectrafit.show.draft import (
    AxisDraft,
    BandDraft,
    Explicit,
    FigureDraft,
    LayerDraft,
    LineDraft,
    PanelDraft,
    PathDraft,
    PointsDraft,
    RasterDraft,
    RectDraft,
    RuleDraft,
    TextDraft,
)
from spectrafit.show.mpl import draw, render
from spectrafit.show.spec import FigureSpec

COLOUR = "#123456"
FILL = "#abcdef"
ORDER = 5


def _spec(
    *layers: LayerDraft, x_unit: str | None = "eV", y_unit: str | None = "counts"
) -> FigureSpec:
    filler = LineDraft(x=(0.0, 1.0), y=(0.0, 1.0), color=COLOUR, dash="dotted")
    fillers = (filler,) * ORDER
    panel = PanelDraft(
        x=AxisDraft(label="energy", unit=x_unit),
        y=AxisDraft(label="intensity", unit=y_unit),
        layers=(*fillers, *layers),
    )
    return build(FigureDraft(panels=(panel,), description="artists"))


def _ax(*layers: LayerDraft) -> Axes:
    return draw(_spec(*layers)).axes[0]


def _rgba(color: ColorType) -> tuple[float, ...]:
    return tuple(float(v) for v in to_rgba(color))


def _floats(values: ArrayLike) -> list[float]:
    return np.asarray(values, dtype=np.float64).ravel().tolist()


def _first(colors: ArrayLike) -> tuple[float, ...]:
    return tuple(float(v) for v in np.asarray(colors, dtype=np.float64)[0])


def test_a_line_keeps_colour_style_order_label_and_width() -> None:
    layer = LineDraft(x=(0.25, 1.0), y=(0.5, 1.0), color=COLOUR, dash="dotted", label="curve")
    line = _ax(layer).lines[ORDER]
    assert _floats(line.get_xdata()) == [0.25, 1.0]
    assert _floats(line.get_ydata()) == [0.5, 1.0]
    assert line.get_color() == COLOUR
    assert line.get_linestyle() == ":"
    assert line.get_zorder() == ORDER
    assert line.get_label() == "curve"
    assert line.get_linewidth() == 1.0
    dashed = _ax(LineDraft(x=(0.0, 1.0), y=(0.0, 1.0), dash="dashed", color=COLOUR))
    assert dashed.lines[ORDER].get_linestyle() == "--"
    assert dashed.lines[ORDER].get_label() == "_nolegend_"


def test_points_keep_marker_size_colour_order_and_their_error_bars() -> None:
    layer = PointsDraft(
        x=(0.0, 1.0),
        y=(1.0, 2.0),
        x_err=(0.1, 0.2),
        y_err=(0.3, 0.4),
        color=COLOUR,
        marker="diamond",
        size=4.5,
        label="measured",
    )
    ax = _ax(layer)
    container = ax.containers[0]
    assert isinstance(container, ErrorbarContainer)
    data_line, caps, bars = container.lines
    assert data_line.get_marker() == "D"
    assert data_line.get_markersize() == 4.5
    assert data_line.get_color() == COLOUR
    assert data_line.get_linestyle() == "None"
    assert ORDER <= data_line.get_zorder() < ORDER + 1
    assert container.get_label() == "measured"
    assert len(caps) == 0
    assert len(bars) == 2
    for bar in bars:
        assert isinstance(bar, LineCollection)
        assert _floats(bar.get_linewidth()) == [0.6]
        assert _first(bar.get_color()) == to_rgba(COLOUR)
        assert bar.get_zorder() == ORDER


def test_error_bar_ends_in_x_and_y_are_both_drawn() -> None:
    layer = PointsDraft(x=(0.0, 1.0), y=(1.0, 2.0), x_err=(0.1, 0.2), y_err=(0.3, 0.4))
    ax = _ax(layer)
    container = ax.containers[0]
    assert isinstance(container, ErrorbarContainer)
    segments = [seg.tolist() for bar in container.lines[2] for seg in bar.get_segments()]
    assert [[-0.1, 1.0], [0.1, 1.0]] in segments
    assert [[0.8, 2.0], [1.2, 2.0]] in segments
    assert [[0.0, 0.7], [0.0, 1.3]] in segments
    assert [[1.0, 1.6], [1.0, 2.4]] in segments


def test_a_band_keeps_colour_opacity_order_and_label() -> None:
    layer = BandDraft(
        x=(0.0, 1.0), y_low=(0.25, 0.5), y_high=(1.0, 2.0), color=COLOUR, alpha=0.5, label="band"
    )
    band = _ax(layer).collections[0]
    assert isinstance(band, PolyCollection)
    assert _first(band.get_facecolor()) == pytest.approx(to_rgba(COLOUR, 0.5))
    assert _floats(band.get_linewidth()) == [0.0]
    assert band.get_zorder() == ORDER
    assert band.get_label() == "band"
    outline = np.asarray(band.get_paths()[0].vertices)
    corners = {(float(a), float(b)) for a, b in outline}
    assert {(0.0, 0.25), (1.0, 0.5), (0.0, 1.0), (1.0, 2.0)} <= corners


def test_rects_keep_colour_opacity_order_label_and_corners() -> None:
    layer = RectDraft(
        x0=(0.0, 2.0),
        x1=(1.0, 3.0),
        y0=(0.0, 0.0),
        y1=(1.0, 2.0),
        color=COLOUR,
        alpha=0.5,
        label="bins",
    )
    rects = _ax(layer).collections[0]
    assert isinstance(rects, PolyCollection)
    assert _first(rects.get_facecolor()) == pytest.approx(to_rgba(COLOUR, 0.5))
    assert _floats(rects.get_linewidth()) == [0.0]
    assert rects.get_zorder() == ORDER
    assert rects.get_label() == "bins"
    corners = [np.asarray(path.vertices)[:4].tolist() for path in rects.get_paths()]
    assert corners[1] == [[2.0, 0.0], [3.0, 0.0], [3.0, 2.0], [2.0, 2.0]]


def test_rules_run_the_right_way_with_colour_style_order_and_label() -> None:
    horizontal = RuleDraft(
        orientation="horizontal", value=0.5, color=COLOUR, dash="dotted", label="zero"
    )
    line = _ax(horizontal).lines[ORDER]
    assert _floats(line.get_ydata()) == [0.5, 0.5]
    assert _floats(line.get_xdata()) == [0.0, 1.0]
    assert (line.get_color(), line.get_linestyle(), line.get_zorder()) == (COLOUR, ":", ORDER)
    assert line.get_label() == "zero"
    vertical = _ax(RuleDraft(orientation="vertical", value=0.25, color=COLOUR)).lines[ORDER]
    assert _floats(vertical.get_xdata()) == [0.25, 0.25]
    assert _floats(vertical.get_ydata()) == [0.0, 1.0]
    assert vertical.get_linestyle() == "--"
    assert vertical.get_label() == "_nolegend_"


def test_a_raster_keeps_map_limits_extent_origin_and_gets_a_colour_bar() -> None:
    layer = RasterDraft(
        values=((0.0, 1.0, 2.0), (3.0, 4.0, 5.0)),
        x0=0.0,
        x1=3.0,
        y0=0.0,
        y1=2.0,
        limits=Explicit(vmin=-1.0, vmax=20.0),
        cmap="magma",
        label="map",
    )
    figure = draw(_spec(layer))
    ax = figure.axes[0]
    image = ax.images[0]
    assert image.get_cmap().name == "magma"
    assert image.get_clim() == (-1.0, 20.0)
    assert list(image.get_extent()) == [0.0, 3.0, 0.0, 2.0]
    assert image.origin == "lower"
    assert image.get_interpolation() == "nearest"
    assert image.get_zorder() == ORDER
    assert ax.get_aspect() == "auto"
    assert image.colorbar is not None
    assert image.colorbar.ax is figure.axes[1]
    assert figure.axes[1].get_ylabel() == "map"
    assert np.asarray(image.get_array(), dtype=np.float64).tolist() == [
        [0.0, 1.0, 2.0],
        [3.0, 4.0, 5.0],
    ]
    bare = draw(_spec(RasterDraft(values=((0.0, 1.0),), x0=0.0, x1=1.0, y0=0.0, y1=1.0)))
    assert bare.axes[0].images[0].colorbar is not None


def test_a_path_keeps_vertices_closure_fill_colours_style_order_and_label() -> None:
    layer = PathDraft(
        x=(0.0, 1.0, 0.5),
        y=(0.0, 0.0, 1.0),
        closed=True,
        color=COLOUR,
        fill=FILL,
        dash="dashed",
        label="outline",
    )
    patch = _ax(layer).patches[0]
    assert isinstance(patch, Polygon)
    assert patch.get_closed()
    assert patch.get_fill()
    assert _rgba(patch.get_facecolor()) == to_rgba(FILL)
    assert _rgba(patch.get_edgecolor()) == to_rgba(COLOUR)
    assert patch.get_linestyle() == "--"
    assert patch.get_zorder() == ORDER
    assert patch.get_label() == "outline"
    assert patch.get_xy()[:3].tolist() == [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]
    outline = _ax(PathDraft(x=(0.0, 1.0), y=(0.0, 1.0), color=COLOUR)).patches[0]
    assert isinstance(outline, Polygon)
    assert not outline.get_closed()
    assert not outline.get_fill()
    assert _rgba(outline.get_facecolor()) == (0.0, 0.0, 0.0, 0.0)
    assert outline.get_linestyle() == "-"
    assert outline.get_label() == "_nolegend_"


def test_a_text_keeps_string_colour_alignment_position_and_order() -> None:
    text = _ax(TextDraft(x=0.25, y=0.75, text="A1 = 2", color=COLOUR, anchor="right")).texts[0]
    assert text.get_text() == "A1 = 2"
    assert text.get_color() == COLOUR
    assert text.get_horizontalalignment() == "right"
    assert text.get_position() == (0.25, 0.75)
    assert text.get_zorder() == ORDER


def test_legend_has_no_frame_and_lists_label_and_transform_together() -> None:
    layer = LineDraft(
        x=(0.0, 1.0), y=(0.0, 1.0), color=COLOUR, scale=2.0, transform_label="x2", label="curve"
    )
    legend = _ax(layer).get_legend()
    assert legend is not None
    assert not legend.get_frame_on()
    assert [t.get_text() for t in legend.get_texts()] == ["curve, x2"]


def test_axis_titles_add_the_unit_only_when_there_is_one() -> None:
    line = LineDraft(x=(0.0, 1.0), y=(0.0, 1.0))
    ax = draw(_spec(line, x_unit="eV", y_unit="")).axes[0]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("energy (eV)", "intensity")
    ax = draw(_spec(line, x_unit=None, y_unit="counts")).axes[0]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("energy", "intensity (counts)")


def test_the_figure_has_the_spec_dpi_a_constrained_layout_and_a_grid() -> None:
    top = PanelDraft(
        x=AxisDraft(label="e", unit="eV"),
        y=AxisDraft(label="i", unit="counts"),
        layers=(LineDraft(x=(0.0, 1.0), y=(0.0, 1.0)),),
    )
    draft = FigureDraft(
        panels=(top, top.model_copy(update={"col": 1})), cols=2, description="two columns"
    )
    spec = build(draft).model_copy(update={"dpi": 150})
    figure = draw(spec)
    assert figure.dpi == 150
    assert isinstance(figure.get_layout_engine(), ConstrainedLayoutEngine)
    left, right = figure.axes
    assert right.get_position().x0 > left.get_position().x1
    assert left.get_position().width == pytest.approx(right.get_position().width, rel=0.05)


def test_a_png_carries_its_title_and_no_software_stamp() -> None:
    spec = _spec(LineDraft(x=(0.0, 1.0), y=(0.0, 1.0)))
    png = render(spec, "png")
    chunks = {}
    position = 8
    while position < len(png):
        (length,) = struct.unpack(">I", png[position : position + 4])
        kind = png[position + 4 : position + 8]
        chunks.setdefault(kind, []).append(png[position + 8 : position + 8 + length])
        position += 12 + length
    texts = [chunk.split(b"\x00", 1) for chunk in chunks.get(b"tEXt", [])]
    assert [b"Title", b"artists"] in texts
    assert all(key != b"Software" for key, _ in texts)


def test_a_png_is_drawn_at_the_spec_dpi_not_matplotlib_default() -> None:
    spec = _spec(LineDraft(x=(0.0, 1.0), y=(0.0, 1.0)))
    low = spec.model_copy(update={"dpi": 80})
    wide = struct.unpack(">II", render(low, "png")[16:24])
    assert wide == (int(spec.width_mm / 25.4 * 80), int(spec.height_mm / 25.4 * 80))


def test_an_unlabelled_layer_has_no_legend_entry_of_any_kind() -> None:
    ax = _ax(
        PointsDraft(x=(0.0, 1.0), y=(1.0, 2.0)),
        BandDraft(x=(0.0, 1.0), y_low=(0.0, 0.0), y_high=(1.0, 1.0)),
    )
    assert ax.containers[0].get_label() == "_nolegend_"
    assert ax.collections[-1].get_label() == "_nolegend_"
    assert ax.get_legend() is None
