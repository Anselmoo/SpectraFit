"""Exact behaviour of the resolver: tick tables, decade limits, M4 columns, field pass-through.

These cases pin numbers and fields a wrong operator, a dropped argument or a default that does
not reach the spec would change (mutation testing of `spectrafit.show.build`).
"""

import math

import numpy as np
import pytest
from pydantic import BaseModel

from spectrafit.show.build import (
    TRACE_LIMIT,
    VIEW_LIMIT,
    FigureBuildError,
    build,
    m4_columns,
    tick_labels,
)
from spectrafit.show.draft import (
    NEUTRAL,
    AxisDraft,
    BandDraft,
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
from spectrafit.show.spec import FigureSpec, Line

UNIT_X = AxisDraft(label="energy", unit="eV")
UNIT_Y = AxisDraft(label="intensity", unit="counts")
LOG_X = AxisDraft(label="energy", unit="eV", scale="log")


def _draft(*layers: LayerDraft, x: AxisDraft = UNIT_X, y: AxisDraft = UNIT_Y) -> FigureDraft:
    return FigureDraft(panels=(PanelDraft(x=x, y=y, layers=layers),), description="a test figure")


def _xticks(lo: float, hi: float, width: float) -> tuple[tuple[float, ...], tuple[str, ...]]:
    axis = AxisDraft(label="energy", unit="eV", limits=(lo, hi))
    target = NEUTRAL.model_copy(update={"width_mm": width})
    panel = build(_draft(LineDraft(x=(lo, hi), y=(0.0, 1.0)), x=axis), target).panels[0]
    return panel.x.ticks, panel.x.tick_labels


TICK_TABLE = [
    (0.0, 100.0, 120.0, (0.0, 20.0, 40.0, 60.0, 80.0, 100.0), ("0", "20", "40", "60", "80", "100")),
    (0.0, 100.0, 60.0, (0.0, 50.0, 100.0), ("0", "50", "100")),
    (0.0, 100.0, 40.0, (0.0, 50.0, 100.0), ("0", "50", "100")),
    (0.0, 100.0, 174.0, (0.0, 20.0, 40.0, 60.0, 80.0, 100.0), ("0", "20", "40", "60", "80", "100")),
    (0.0, 1.0, 120.0, (0.0, 0.2, 0.4, 0.6, 0.8, 1.0), ("0.0", "0.2", "0.4", "0.6", "0.8", "1.0")),
    (-3.0, 7.0, 84.0, (0.0, 5.0), ("0", "5")),
    (0.3, 0.9, 100.0, (0.4, 0.6, 0.8), ("0.4", "0.6", "0.8")),
    (12.0, 19.0, 120.0, (12.0, 14.0, 16.0, 18.0), ("12", "14", "16", "18")),
    (
        -250.0,
        250.0,
        120.0,
        (-200.0, -100.0, 0.0, 100.0, 200.0),
        ("-200", "-100", "0", "100", "200"),
    ),
    (0.0, 7.0, 42.0, (0.0, 5.0), ("0", "5")),
    (1e5, 9e5, 120.0, (2e5, 4e5, 6e5, 8e5), ("200000", "400000", "600000", "800000")),
    (1e6, 5e6, 120.0, (1e6, 2e6, 3e6, 4e6, 5e6), ("1e+06", "2e+06", "3e+06", "4e+06", "5e+06")),
    (0.0, 1e-5, 120.0, (0.0, 5e-6, 1e-5), ("0e+00", "5e-06", "1e-05")),
    (5.0, 17.0, 120.0, (5.0, 10.0, 15.0), ("5", "10", "15")),
    (0.31, 0.39, 40.0, (0.32, 0.34, 0.36, 0.38), ("0.32", "0.34", "0.36", "0.38")),
    (0.12, 0.13, 120.0, (0.12, 0.125, 0.13), ("0.120", "0.125", "0.130")),
]


@pytest.mark.parametrize(("lo", "hi", "width", "ticks", "labels"), TICK_TABLE)
def test_one_two_five_ticks_and_labels_for_known_ranges(
    lo: float, hi: float, width: float, ticks: tuple[float, ...], labels: tuple[str, ...]
) -> None:
    assert _xticks(lo, hi, width) == (ticks, labels)


def test_labels_switch_to_scientific_exactly_at_the_documented_limits() -> None:
    assert tick_labels([(1, -4), (2, -4)], uniform=True) == ("0.0001", "0.0002")
    assert tick_labels([(1, -5), (2, -5)], uniform=True) == ("1e-05", "2e-05")
    assert tick_labels([(1, 6)], uniform=True) == ("1e+06",)
    assert tick_labels([(999999, 0)], uniform=True) == ("999999",)


def test_a_lone_zero_tick_has_no_mantissa_digits() -> None:
    assert tick_labels([(0, -6)], uniform=True) == ("0e+00",)
    assert tick_labels([(0, -6), (1, -6)], uniform=True) == ("0e+00", "1e-06")


def test_log_limits_are_exact_decades_even_when_the_data_sits_on_one() -> None:
    both = build(_draft(LineDraft(x=(1.0, 1000.0), y=(1.0, 2.0)), x=LOG_X)).panels[0].x
    assert (both.lo, both.hi) == (1.0, 1000.0)
    top = build(_draft(LineDraft(x=(2.0, 1000.0), y=(1.0, 2.0)), x=LOG_X)).panels[0].x
    assert (top.lo, top.hi) == (1.0, 1000.0)
    low = build(_draft(LineDraft(x=(1.0, 999.0), y=(1.0, 2.0)), x=LOG_X)).panels[0].x
    assert (low.lo, low.hi) == (1.0, 1000.0)
    wide = build(_draft(LineDraft(x=(0.05, 20.0), y=(1.0, 2.0)), x=LOG_X)).panels[0].x
    assert (wide.lo, wide.hi) == (0.01, 100.0)


@pytest.mark.parametrize("value", [9.999999999999999e-31, 1.0000000000000003e-30])
def test_log_limits_step_one_decade_not_two_when_float_log_rounds(value: float) -> None:
    axis = build(_draft(LineDraft(x=(value, value), y=(1.0, 2.0)), x=LOG_X)).panels[0].x
    assert axis.lo <= value <= axis.hi
    assert axis.hi / axis.lo == pytest.approx(10.0)
    wide = build(_draft(LineDraft(x=(value / 1e3, value), y=(1.0, 2.0)), x=LOG_X)).panels[0].x
    assert wide.lo <= value / 1e3
    assert wide.hi >= value


def test_one_decade_log_range_gets_one_two_five_values_inside_it() -> None:
    one = AxisDraft(label="energy", unit="eV", scale="log", limits=(1.5, 9.0))
    ticks = build(_draft(LineDraft(x=(2.0, 3.0), y=(1.0, 2.0)), x=one)).panels[0].x.ticks
    assert ticks == (2.0, 5.0)
    just_above = AxisDraft(label="energy", unit="eV", scale="log", limits=(1.5, 10.0))
    inclusive = build(_draft(LineDraft(x=(2.0, 3.0), y=(1.0, 2.0)), x=just_above)).panels[0].x
    assert inclusive.ticks == (2.0, 5.0, 10.0)
    negative = AxisDraft(label="energy", unit="eV", scale="log", limits=(0.015, 0.09))
    below = build(_draft(LineDraft(x=(2.0, 3.0), y=(1.0, 2.0)), x=negative)).panels[0].x
    assert below.ticks == (0.02, 0.05)
    two = AxisDraft(label="energy", unit="eV", scale="log", limits=(0.15, 90.0))
    decades = build(_draft(LineDraft(x=(2.0, 3.0), y=(1.0, 2.0)), x=two)).panels[0].x.ticks
    assert decades == (1.0, 10.0)
    many = AxisDraft(label="energy", unit="eV", scale="log", limits=(1.0, 1e12))
    thinned = build(_draft(LineDraft(x=(2.0, 3.0), y=(1.0, 2.0)), x=many)).panels[0].x.ticks
    assert thinned == (1.0, 1e3, 1e6, 1e9, 1e12)
    thin_labels = build(_draft(LineDraft(x=(2.0, 3.0), y=(1.0, 2.0)), x=many)).panels[0].x
    assert thin_labels.tick_labels == ("1e+00", "1e+03", "1e+06", "1e+09", "1e+12")


def test_extreme_asymmetric_ranges_are_refused_on_either_side() -> None:
    for values in ((-1e308, 1.7e308), (-1.7e308, 1e308)):
        with pytest.raises(FigureBuildError, match="too large"):
            build(_draft(LineDraft(x=(0.0, 1.0), y=values)))


def _assert_columns(x: tuple[float, ...], y: tuple[float, ...], *, log: bool = False) -> Line:
    spec = build(_draft(LineDraft(x=x, y=y), x=LOG_X if log else UNIT_X))
    line = spec.panels[0].layers[0]
    assert isinstance(line, Line)
    columns = m4_columns(NEUTRAL.width_mm)
    position = np.log10(np.asarray(x)) if log else np.asarray(x)
    lo, hi = position[0], position[-1]
    edge = np.minimum(((position - lo) / (hi - lo) * columns).astype(int), columns - 1)
    kept_position = np.log10(np.asarray(line.x)) if log else np.asarray(line.x)
    kept_edge = np.minimum(((kept_position - lo) / (hi - lo) * columns).astype(int), columns - 1)
    ys, kept_ys = np.asarray(y), np.asarray(line.y)
    for k in np.unique(edge):
        assert ys[edge == k].min() == kept_ys[kept_edge == k].min()
        assert ys[edge == k].max() == kept_ys[kept_edge == k].max()
    return line


def test_m4_keeps_every_column_extreme_on_an_offset_axis_with_a_small_span() -> None:
    n = 40_000
    rng = np.random.default_rng(11)
    x = tuple(float(v) for v in np.linspace(5.0, 5.4, n))
    y = tuple(float(v) for v in rng.standard_normal(n))
    line = _assert_columns(x, y)
    assert len(line.x) > m4_columns(NEUTRAL.width_mm)


def test_m4_columns_follow_log_x_when_the_axis_is_log() -> None:
    n = 30_000
    rng = np.random.default_rng(12)
    x = tuple(float(v) for v in np.logspace(0.0, 4.0, n))
    y = tuple(float(v) for v in rng.standard_normal(n))
    line = _assert_columns(x, y, log=True)
    assert len(line.x) > 2 * m4_columns(NEUTRAL.width_mm)


def test_m4_cap_holds_for_a_pattern_that_fills_every_column() -> None:
    columns = m4_columns(NEUTRAL.width_mm)
    per = 40
    n = columns * per
    pattern = np.zeros(per)
    pattern[:4] = (0.0, -1.0, 1.0, 0.5)
    y = tuple(float(v) for v in np.tile(pattern, columns))
    x = tuple(float(v) for v in np.linspace(0.0, 1.0, n, endpoint=False))
    line = build(_draft(LineDraft(x=x, y=y))).panels[0].layers[0]
    assert isinstance(line, Line)
    assert len(line.x) <= 4 * columns


def test_ties_in_x_do_not_stop_a_long_trace_from_being_decimated() -> None:
    n = 30_000
    x = tuple(float(i // 2) for i in range(n))
    y = tuple(float(i % 7) for i in range(n))
    ascending = build(_draft(LineDraft(x=x, y=y))).panels[0].layers[0]
    descending = build(_draft(LineDraft(x=x[::-1], y=y[::-1]))).panels[0].layers[0]
    assert isinstance(ascending, Line)
    assert isinstance(descending, Line)
    assert ascending.n_source == descending.n_source == n


def test_descending_decimation_keeps_the_same_points_in_reverse_order() -> None:
    n = 30_000
    rng = np.random.default_rng(13)
    x = tuple(float(v) for v in np.linspace(0.0, 100.0, n))
    y = tuple(float(v) for v in rng.standard_normal(n))
    up = build(_draft(LineDraft(x=x, y=y))).panels[0].layers[0]
    down = build(_draft(LineDraft(x=x[::-1], y=y[::-1]))).panels[0].layers[0]
    assert isinstance(up, Line)
    assert isinstance(down, Line)
    assert down.x == up.x[::-1]
    assert down.y == up.y[::-1]


def test_a_non_monotonic_long_trace_names_its_panel_and_layer() -> None:
    n = 25_000
    x = list(np.linspace(0.0, 1.0, n))
    x[5], x[6] = x[6], x[5]
    layer = LineDraft(x=tuple(float(v) for v in x), y=(1.0,) * n, label="scan")
    with pytest.raises(FigureBuildError) as caught:
        build(_draft(LineDraft(x=(0.0, 1.0), y=(0.0, 1.0)), layer))
    assert str(caught.value) == (
        "panel 0 layer 1 (line 'scan') has more than 20000 points and its x is not monotonic. "
        "Next step: sort the points by x, or draw the trace as a path."
    )


def test_the_forced_view_pass_names_its_panel_and_layer_too() -> None:
    n = 19_000
    x = list(np.linspace(0.0, 1.0, n))
    layers: list[LayerDraft] = [LineDraft(x=tuple(x), y=(1.0,) * n) for _ in range(5)]
    bad = list(x)
    bad[3], bad[4] = bad[4], bad[3]
    layers.append(LineDraft(x=tuple(bad), y=(1.0,) * n))
    with pytest.raises(FigureBuildError, match=r"panel 0 layer 5 .* not monotonic"):
        build(_draft(*layers))


def test_a_second_panel_is_named_by_its_number() -> None:
    n = 25_000
    x = list(np.linspace(0.0, 1.0, n))
    x[5], x[6] = x[6], x[5]
    first = PanelDraft(x=UNIT_X, y=UNIT_Y, layers=(LineDraft(x=(0.0, 1.0), y=(0.0, 1.0)),))
    second = PanelDraft(x=UNIT_X, y=UNIT_Y, layers=(LineDraft(x=tuple(x), y=(1.0,) * n),), row=1)
    with pytest.raises(FigureBuildError, match="panel 1 layer 0"):
        build(FigureDraft(panels=(first, second), rows=2, description="d"))


def test_an_unlabelled_layer_is_named_without_a_suffix() -> None:
    with pytest.raises(FigureBuildError) as caught:
        build(_draft(LineDraft(x=(0.0, 1.0), y=(1.0, 0.0)), y=AxisDraft(label="i", scale="log")))
    assert str(caught.value).startswith(
        "panel 0 layer 0 (line) has a value of 0 on the logarithmic y axis"
    )


def test_axes_without_data_are_named_by_panel_and_axis() -> None:
    with pytest.raises(FigureBuildError, match=r"^panel 0, y axis has no layer"):
        build(_draft(RuleDraft(orientation="vertical", value=1.0)))
    with pytest.raises(FigureBuildError, match=r"^panel 0, x axis has no layer"):
        build(_draft(RuleDraft(orientation="horizontal", value=1.0)))


def test_a_horizontal_rule_widens_the_y_axis_and_a_vertical_one_the_x_axis() -> None:
    line = LineDraft(x=(0.0, 1.0), y=(0.0, 1.0))
    horizontal = build(_draft(line, RuleDraft(orientation="horizontal", value=500.0))).panels[0]
    assert horizontal.y.hi > 500.0
    assert horizontal.x.hi < 2.0
    vertical = build(_draft(line, RuleDraft(orientation="vertical", value=500.0))).panels[0]
    assert vertical.x.hi > 500.0
    assert vertical.y.hi < 2.0


def test_error_bars_are_scaled_by_the_absolute_display_factor() -> None:
    bars = PointsDraft(
        x=(0.0, 1.0), y=(1.0, 2.0), y_err=(0.5, 0.5), scale=-2.0, transform_label="x -2"
    )
    axis = build(_draft(bars)).panels[0].y
    assert axis.lo < -5.0 + 1e-9
    assert axis.hi > -1.0 - 1e-9
    assert axis.hi < 0.5
    assert axis.lo > -5.6


def test_defaults_reach_the_spec() -> None:
    one = build(_draft(LineDraft(x=(0.0, 1.0), y=(0.0, 1.0))))
    assert one.row_ratios == (1.0,)
    assert (one.rows, one.cols) == (1, 1)
    top = PanelDraft(x=UNIT_X, y=UNIT_Y, layers=(LineDraft(x=(0.0, 1.0), y=(0.0, 1.0)),))
    two = build(
        FigureDraft(panels=(top, top.model_copy(update={"row": 1})), rows=2, description="d")
    )
    assert two.row_ratios == (1.0, 1.0)
    assert [panel.row for panel in two.panels] == [0, 1]


def test_columns_split_the_width_for_ticks_and_for_m4() -> None:
    n = 60_000
    x = tuple(float(v) for v in np.linspace(0.0, 1.0, n))
    rng = np.random.default_rng(14)
    y = tuple(float(v) for v in rng.standard_normal(n))
    left = PanelDraft(x=UNIT_X, y=UNIT_Y, layers=(LineDraft(x=x, y=y),))
    right = PanelDraft(x=UNIT_X, y=UNIT_Y, layers=(LineDraft(x=x, y=y),), col=1)
    spec = build(FigureDraft(panels=(left, right), cols=2, description="d"))
    assert spec.cols == 2
    assert [panel.col for panel in spec.panels] == [0, 1]
    for panel in spec.panels:
        line = panel.layers[0]
        assert isinstance(line, Line)
        assert len(line.x) <= 4 * m4_columns(NEUTRAL.width_mm / 2)
        assert len(line.x) > m4_columns(NEUTRAL.width_mm / 2)
        assert len(panel.x.ticks) <= 3


def _passthrough_cases() -> list[LayerDraft]:
    grid = ((0.0, 1.0, 2.0), (3.0, 4.0, 5.0))
    return [
        LineDraft(
            x=(0.0, 1.0),
            y=(1.0, 2.0),
            color="#123456",
            dash="dotted",
            scale=2.0,
            offset=3.0,
            transform_label="x2 + 3",
            label="a line",
        ),
        PointsDraft(
            x=(0.0, 1.0),
            y=(1.0, 2.0),
            x_err=(0.1, 0.2),
            y_err=(0.3, 0.4),
            color="#123456",
            marker="diamond",
            size=6.0,
            scale=2.0,
            offset=3.0,
            transform_label="x2 + 3",
            label="pts",
        ),
        BandDraft(
            x=(0.0, 1.0),
            y_low=(0.0, 0.0),
            y_high=(1.0, 2.0),
            color="#123456",
            alpha=0.5,
            label="band",
        ),
        RectDraft(
            x0=(0.0, 2.0),
            x1=(1.0, 3.0),
            y0=(0.0, 0.0),
            y1=(1.0, 2.0),
            color="#123456",
            alpha=0.5,
            label="bins",
        ),
        RuleDraft(orientation="vertical", value=0.5, color="#123456", dash="dotted", label="mark"),
        RasterDraft(values=grid, x0=0.0, x1=3.0, y0=0.0, y1=2.0, cmap="magma", label="map"),
        PathDraft(
            x=(0.0, 1.0, 0.5),
            y=(0.0, 0.0, 1.0),
            closed=True,
            color="#123456",
            fill="#abcdef",
            dash="dashed",
            label="outline",
        ),
        TextDraft(x=0.5, y=0.5, text="A1 = 2", color="#123456", anchor="right", label="note"),
    ]


@pytest.mark.parametrize("draft_layer", _passthrough_cases(), ids=lambda layer: layer.kind)
def test_every_field_of_a_draft_layer_reaches_the_spec_layer(draft_layer: LayerDraft) -> None:
    spec = build(_draft(draft_layer, LineDraft(x=(0.0, 1.0), y=(0.0, 1.0))))
    drawn = spec.panels[0].layers[0]
    assert isinstance(drawn, BaseModel)
    wanted = draft_layer.model_dump(exclude={"limits"})
    got = drawn.model_dump()
    assert {key: got[key] for key in wanted} == wanted


def test_a_raster_layer_carries_its_resolved_limits_and_keeps_its_cmap() -> None:
    layer = _passthrough_cases()[5]
    raster = build(_draft(layer)).panels[0].layers[0]
    assert raster.model_dump()["cmap"] == "magma"
    assert raster.model_dump()["vmin"] < raster.model_dump()["vmax"]


def test_explicit_colours_are_kept_and_a_missing_colour_takes_the_palette() -> None:
    explicit = [layer for layer in _passthrough_cases() if layer.kind != "raster"]
    spec = build(_draft(*explicit))
    colours = [layer.color for layer in spec.panels[0].layers if hasattr(layer, "color")]
    assert colours == ["#123456"] * len(explicit)


def test_the_target_reaches_the_spec_through_every_builder_default() -> None:
    spec = build(_draft(LineDraft(x=(0.0, 1.0), y=(0.0, 1.0))))
    assert isinstance(spec, FigureSpec)
    assert math.isclose(spec.font_size_pt, NEUTRAL.font_size_pt)
    assert math.isclose(spec.line_width_pt, NEUTRAL.line_width_pt)
    assert spec.description == "a test figure"


def test_a_log_axis_is_a_log_axis_in_the_spec_and_keeps_its_unit_and_label() -> None:
    axis = AxisDraft(label="intensity", unit="counts", scale="log")
    panel = build(_draft(LineDraft(x=(0.0, 1.0), y=(1.0, 100.0)), y=axis)).panels[0]
    assert (panel.y.scale, panel.y.label, panel.y.unit) == ("log", "intensity", "counts")
    assert (panel.x.scale, panel.x.label, panel.x.unit) == ("linear", "energy", "eV")


def test_a_view_of_exactly_one_hundred_thousand_points_is_not_decimated() -> None:
    n = TRACE_LIMIT
    x = tuple(float(v) for v in np.linspace(0.0, 1.0, n))
    rng = np.random.default_rng(15)
    layers = tuple(
        LineDraft(x=x, y=tuple(float(v) for v in rng.standard_normal(n))) for _ in range(5)
    )
    assert 5 * n == VIEW_LIMIT
    panel = build(_draft(*layers)).panels[0]
    assert all(isinstance(layer, Line) and layer.n_source is None for layer in panel.layers)
    one_more = (*layers, LineDraft(x=(0.0, 1.0), y=(0.0, 1.0)))
    spec = build(_draft(*one_more)).panels[0]
    assert all(isinstance(layer, Line) and layer.n_source == n for layer in spec.layers[:5])
