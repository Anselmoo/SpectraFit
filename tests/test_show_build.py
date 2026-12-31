"""Resolve a draft into a spec: log guard, limits, ticks, M4, raster limits, colours.

A log axis rejects a non-positive value and returns no spec. The decimation, limits and ticks are
computed in Python (the "no LTTB" and renderer-parity checks live in `test_show_mpl.py`), and
raster colour limits are numbers in the spec.
"""

from typing import get_args

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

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
    Explicit,
    FigureDraft,
    LayerDraft,
    LineDraft,
    PanelDraft,
    PathDraft,
    PointsDraft,
    Quantiles,
    RasterDraft,
    RectDraft,
    RuleDraft,
    SecondaryDraft,
    Target,
    TextDraft,
)
from spectrafit.show.mpl import draw
from spectrafit.show.palette import PALETTE
from spectrafit.show.spec import (
    Affine,
    AxisTransform,
    FigureSpec,
    Line,
    Points,
    Raster,
    RasterNorm,
    Reciprocal,
    figure_digest,
)

X_AXIS = AxisDraft(label="energy", unit="eV")
Y_AXIS = AxisDraft(label="intensity", unit="counts")


def _draft(
    *layers: LayerDraft,
    x: AxisDraft = X_AXIS,
    y: AxisDraft = Y_AXIS,
) -> FigureDraft:
    return FigureDraft(panels=(PanelDraft(x=x, y=y, layers=layers),), description="a test figure")


def _line(  # noqa: PLR0913  # mirrors the fields of a line draft
    y: tuple[float, ...] = (1.0, 2.0, 3.0),
    x: tuple[float, ...] | None = None,
    *,
    color: str | None = None,
    label: str | None = None,
    scale: float = 1.0,
    offset: float = 0.0,
    transform_label: str | None = None,
) -> LineDraft:
    xs = x if x is not None else tuple(float(i) for i in range(len(y)))
    return LineDraft(
        x=xs,
        y=y,
        color=color,
        label=label,
        scale=scale,
        offset=offset,
        transform_label=transform_label,
    )


def _colours(spec: FigureSpec, panel: int = 0) -> list[str]:
    return [layer.color for layer in spec.panels[panel].layers if not isinstance(layer, Raster)]


def _lines(spec: FigureSpec) -> list[Line]:
    return [layer for layer in spec.panels[0].layers if isinstance(layer, Line)]


def _wave(n: int, *, seed: int = 1) -> tuple[tuple[float, ...], tuple[float, ...]]:
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 100.0, n)
    y = np.sin(x) + 0.3 * rng.standard_normal(n)
    return tuple(float(v) for v in x), tuple(float(v) for v in y)


LOG_Y = AxisDraft(label="intensity", unit="counts", scale="log")
LOG_X = AxisDraft(label="energy", unit="eV", scale="log")


@pytest.mark.parametrize("bad", [0.0, -1.0, -1e-300])
def test_log_axis_rejects_a_non_positive_value_and_returns_no_spec(bad: float) -> None:
    spec = None
    with pytest.raises(FigureBuildError) as caught:
        spec = build(_draft(_line((1.0, bad, 3.0), label="model"), y=LOG_Y))
    assert spec is None
    message = str(caught.value)
    assert "panel 0" in message
    assert "layer 0 (line 'model')" in message
    assert "logarithmic y axis" in message
    assert f"{bad:g}" in message
    assert "never dropped silently" in message
    assert caught.value.next_step


def test_log_axis_guard_names_the_x_axis_and_checks_the_displayed_value() -> None:
    with pytest.raises(FigureBuildError, match="logarithmic x axis"):
        build(_draft(_line((1.0, 2.0, 3.0), x=(0.0, 1.0, 2.0)), x=LOG_X))
    shifted = _line((1.0, 2.0, 3.0), scale=1.0, offset=-1.0, transform_label="shifted by -1")
    with pytest.raises(FigureBuildError, match="logarithmic y axis"):
        build(_draft(shifted, y=LOG_Y))
    fine = _line((1.0, 2.0, 3.0), scale=1.0, offset=1.0, transform_label="shifted by 1")
    assert build(_draft(fine, y=LOG_Y)).panels[0].y.lo == 1.0


def _zero_on_log_y() -> list[LayerDraft]:
    return [
        PointsDraft(x=(1.0, 2.0), y=(1.0, 0.0)),
        PointsDraft(x=(1.0, 2.0), y=(1.0, 0.5), y_err=(0.1, 0.6)),
        PointsDraft(x=(0.0, 2.0), y=(1.0, 1.0), x_err=(0.0, 0.0)),
        BandDraft(x=(1.0, 2.0), y_low=(0.0, 0.0), y_high=(1.0, 1.0)),
        RectDraft(x0=(1.0,), x1=(2.0,), y0=(0.0,), y1=(1.0,)),
        RuleDraft(orientation="horizontal", value=0.0),
        RasterDraft(values=((1.0, 2.0),), x0=1.0, x1=2.0, y0=0.0, y1=1.0),
        PathDraft(x=(1.0, 2.0), y=(1.0, -1.0)),
        TextDraft(x=1.0, y=0.0, text="zero"),
    ]


@pytest.mark.parametrize("layer", _zero_on_log_y(), ids=lambda layer: layer.kind)
def test_every_layer_kind_is_guarded_on_a_log_axis(layer: LayerDraft) -> None:
    both_log = _draft(layer, LineDraft(x=(1.0, 2.0), y=(1.0, 2.0)), x=LOG_X, y=LOG_Y)
    with pytest.raises(FigureBuildError, match="layer 0"):
        build(both_log)


def test_log_axis_with_a_non_positive_explicit_limit_raises() -> None:
    axis = AxisDraft(label="intensity", unit="counts", scale="log", limits=(0.0, 10.0))
    with pytest.raises(FigureBuildError, match="lower limit is 0"):
        build(_draft(_line(), y=axis))


def test_an_axis_without_any_value_cannot_be_resolved() -> None:
    with pytest.raises(FigureBuildError, match="panel 0, y axis has no layer"):
        build(_draft(RuleDraft(orientation="vertical", value=1.0)))
    limited = AxisDraft(label="intensity", unit="counts", limits=(0.0, 1.0))
    assert (
        build(_draft(RuleDraft(orientation="vertical", value=1.0), y=limited)).panels[0].y.hi == 1.0
    )


def test_limits_are_explicit_or_the_data_range_with_a_five_percent_margin() -> None:
    panel = build(_draft(_line((0.0, 10.0), x=(0.0, 4.0)))).panels[0]
    assert (panel.x.lo, panel.x.hi) == (pytest.approx(-0.2), pytest.approx(4.2))
    assert (panel.y.lo, panel.y.hi) == (pytest.approx(-0.5), pytest.approx(10.5))
    fixed = AxisDraft(label="energy", unit="eV", limits=(1.0, 3.0))
    panel = build(_draft(_line((0.0, 10.0), x=(0.0, 4.0)), x=fixed)).panels[0]
    assert (panel.x.lo, panel.x.hi) == (1.0, 3.0)
    assert panel.x.ticks[0] >= 1.0
    assert panel.x.ticks[-1] <= 3.0


def test_constant_data_still_gets_ordered_limits() -> None:
    panel = build(_draft(_line((5.0, 5.0)))).panels[0]
    assert panel.y.lo < 5.0 < panel.y.hi
    zero = build(_draft(_line((0.0, 0.0)))).panels[0]
    assert (zero.y.lo, zero.y.hi) == (-1.0, 1.0)


def test_error_bars_extend_the_limits_and_a_display_transform_is_applied() -> None:
    bars = PointsDraft(x=(0.0, 1.0), y=(1.0, 2.0), y_err=(1.0, 1.0), x_err=(0.5, 0.5))
    panel = build(_draft(bars)).panels[0]
    assert panel.y.lo < 0.0
    assert panel.y.hi > 3.0
    assert panel.x.lo < -0.5
    scaled = PointsDraft(
        x=(0.0, 1.0), y=(1.0, 2.0), y_err=(1.0, 1.0), scale=-2.0, offset=10.0, transform_label="t"
    )
    panel = build(_draft(scaled)).panels[0]
    assert panel.y.lo < 4.0
    assert panel.y.hi > 10.0


def test_ticks_use_one_two_five_steps_and_a_common_number_of_decimals() -> None:
    axis = AxisDraft(label="energy", unit="eV", limits=(0.0, 1.0))
    panel = build(_draft(_line(), x=axis)).panels[0]
    assert panel.x.ticks == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    assert panel.x.tick_labels == ("0.0", "0.2", "0.4", "0.6", "0.8", "1.0")
    axis = AxisDraft(label="energy", unit="eV", limits=(-30.0, 130.0))
    panel = build(_draft(_line(), x=axis)).panels[0]
    assert panel.x.ticks == (0.0, 50.0, 100.0)
    assert panel.x.tick_labels == ("0", "50", "100")
    axis = AxisDraft(label="energy", unit="eV", limits=(-3.0, 13.0))
    panel = build(_draft(_line(), x=axis)).panels[0]
    assert panel.x.ticks == (0.0, 5.0, 10.0)
    axis = AxisDraft(label="energy", unit="eV", limits=(-0.3, 1.3))
    panel = build(_draft(_line(), x=axis)).panels[0]
    assert panel.x.ticks == (0.0, 0.5, 1.0)
    assert panel.x.tick_labels == ("0.0", "0.5", "1.0")
    axis = AxisDraft(label="energy", unit="eV", limits=(0.0, 0.5))
    panel = build(_draft(_line(), x=axis)).panels[0]
    assert panel.x.ticks == (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
    assert 0.3 in panel.x.ticks


def test_tick_count_follows_the_physical_length() -> None:
    narrow = NEUTRAL.model_copy(update={"width_mm": 42.0})
    wide = NEUTRAL.model_copy(update={"width_mm": 174.0})
    axis = AxisDraft(label="energy", unit="eV", limits=(0.0, 100.0))
    draft = _draft(_line(), x=axis)
    assert len(build(draft, narrow).panels[0].x.ticks) < len(build(draft, wide).panels[0].x.ticks)
    assert 3 <= len(build(draft, narrow).panels[0].x.ticks) <= 8
    assert len(build(draft, wide).panels[0].x.ticks) <= 11


def test_narrow_limits_fall_back_to_a_finer_step() -> None:
    axis = AxisDraft(label="energy", unit="eV", limits=(0.31, 0.39))
    ticks = build(_draft(_line(), x=axis)).panels[0].x.ticks
    assert len(ticks) >= 2
    assert all(0.31 <= t <= 0.39 for t in ticks)


@pytest.mark.parametrize(
    "limits", [(0.0, 5e-324), (0.0, 1e-320), (-1e-310, 1e-310), (1e300, 1.7e308)]
)
def test_extreme_limits_never_crash_the_tick_rule(limits: tuple[float, float]) -> None:
    axis = AxisDraft(label="energy", unit="eV", limits=limits)
    spec = build(_draft(_line(), x=axis)).panels[0].x
    assert (spec.lo, spec.hi) == limits
    assert list(spec.ticks) == sorted(set(spec.ticks))
    assert all(limits[0] <= t <= limits[1] for t in spec.ticks)


def test_values_too_large_for_a_margin_are_refused_not_overflowed() -> None:
    with pytest.raises(FigureBuildError, match="too large"):
        build(_draft(_line((-1.7e308, 1.7e308))))


def test_tick_labels_switch_to_scientific_at_extremes() -> None:
    assert tick_labels([(0, -1), (5, -1), (10, -1)], uniform=True) == ("0.0", "0.5", "1.0")
    assert tick_labels([(0, 0), (2, 0), (4, 0)], uniform=True) == ("0", "2", "4")
    assert tick_labels([(1, -6), (2, -6)], uniform=True) == ("1e-06", "2e-06")
    assert tick_labels([(0, 6), (1, 6), (15, 5)], uniform=True) == ("0.0e+00", "1.0e+06", "1.5e+06")
    assert tick_labels([(1, -3), (1, 0), (1, 2)], uniform=False) == ("0.001", "1", "100")
    assert tick_labels([(1, -3), (1, 0)], uniform=True) == ("0.001", "1.000")
    assert tick_labels([], uniform=True) == ()


def test_log_axis_takes_whole_decades_and_labels_them() -> None:
    panel = build(_draft(_line((3.0, 40.0, 5000.0), x=(3.0, 40.0, 5000.0)), x=LOG_X)).panels[0]
    assert (panel.x.lo, panel.x.hi) == (1.0, 10000.0)
    assert panel.x.ticks == (1.0, 10.0, 100.0, 1000.0, 10000.0)
    assert panel.x.tick_labels == ("1", "10", "100", "1000", "10000")
    small = build(_draft(_line((1.0, 2.0), x=(0.002, 0.5)), x=LOG_X)).panels[0]
    assert (small.x.lo, small.x.hi) == (0.001, 1.0)
    assert small.x.tick_labels == ("0.001", "0.01", "0.1", "1")
    same = build(_draft(_line((1.0, 2.0), x=(10.0, 10.0)), x=LOG_X)).panels[0]
    assert (same.x.lo, same.x.hi) == (10.0, 100.0)
    thinned = build(_draft(_line((3.0, 40.0, 5000.0)), y=LOG_Y)).panels[0]
    assert thinned.y.ticks == (1.0, 100.0, 10000.0)


@pytest.mark.parametrize("value", [9.999999999999999e-31, 1.0000000000000003e-30])
def test_log_limits_enclose_a_value_next_to_a_power_of_ten(value: float) -> None:
    axis = build(_draft(_line((1.0, 2.0), x=(value, value)), x=LOG_X)).panels[0].x
    assert axis.lo <= value <= axis.hi
    assert axis.lo < axis.hi


def test_log_axis_with_many_decades_is_thinned_and_one_decade_uses_one_two_five() -> None:
    many = build(_draft(_line((1e-9, 1e9)), y=LOG_Y)).panels[0]
    assert 2 <= len(many.y.ticks) <= 5
    narrow = AxisDraft(label="intensity", unit="counts", scale="log", limits=(2.0, 80.0))
    ticks = build(_draft(_line((3.0, 4.0)), y=narrow)).panels[0].y.ticks
    assert ticks == (2.0, 5.0, 10.0, 20.0, 50.0)
    one = AxisDraft(label="intensity", unit="counts", scale="log", limits=(1.5, 9.0))
    assert build(_draft(_line((3.0, 4.0)), y=one)).panels[0].y.ticks == (2.0, 5.0)


def test_m4_columns_is_twice_the_css_width() -> None:
    assert m4_columns(120.0) == 2 * round(120.0 / 25.4 * 96.0) == 908
    assert m4_columns(25.4) == 192
    assert m4_columns(0.01) == 2


def test_long_line_is_reduced_by_m4_and_keeps_the_extremes() -> None:
    x, y = _wave(60_000)
    line = build(_draft(LineDraft(x=x, y=y))).panels[0].layers[0]
    assert isinstance(line, Line)
    cap = 4 * m4_columns(NEUTRAL.width_mm)
    assert len(line.x) <= cap
    assert len(line.x) > m4_columns(NEUTRAL.width_mm)
    assert line.n_source == 60_000
    assert line.x[0] == x[0]
    assert line.x[-1] == x[-1]
    assert min(line.y) == min(y)
    assert max(line.y) == max(y)
    assert list(line.x) == sorted(line.x)
    original = dict(zip(x, y, strict=True))
    assert all(original[a] == b for a, b in zip(line.x, line.y, strict=True))


def test_every_pixel_column_keeps_its_first_last_min_and_max() -> None:
    x, y = _wave(40_000, seed=5)
    columns = m4_columns(NEUTRAL.width_mm)
    line = build(_draft(LineDraft(x=x, y=y))).panels[0].layers[0]
    assert isinstance(line, Line)
    span = x[-1] - x[0]
    for k in range(columns):
        lo, hi = x[0] + span * k / columns, x[0] + span * (k + 1) / columns
        inside = [
            v for u, v in zip(x, y, strict=True) if lo <= u < hi or (k == columns - 1 and u == hi)
        ]
        kept = [
            v
            for u, v in zip(line.x, line.y, strict=True)
            if lo <= u < hi or (k == columns - 1 and u == hi)
        ]
        assert min(kept) == pytest.approx(min(inside))
        assert max(kept) == pytest.approx(max(inside))


def test_line_at_the_trace_limit_is_not_decimated() -> None:
    x, y = _wave(TRACE_LIMIT)
    line = build(_draft(LineDraft(x=x, y=y))).panels[0].layers[0]
    assert isinstance(line, Line)
    assert line.n_source is None
    assert line.y == y
    over = build(_draft(LineDraft(x=(*x, 101.0), y=(*y, 0.0)))).panels[0].layers[0]
    assert isinstance(over, Line)
    assert over.n_source == TRACE_LIMIT + 1


def test_descending_x_and_log_x_are_decimated_in_order() -> None:
    x, y = _wave(30_000)
    descending = build(_draft(LineDraft(x=x[::-1], y=y[::-1]))).panels[0].layers[0]
    assert isinstance(descending, Line)
    assert list(descending.x) == sorted(descending.x, reverse=True)
    assert descending.x[0] == x[-1]
    assert descending.x[-1] == x[0]
    assert min(descending.y) == min(y)
    positive = tuple(v + 1.0 for v in x)
    logged = build(_draft(LineDraft(x=positive, y=y), x=LOG_X)).panels[0].layers[0]
    assert isinstance(logged, Line)
    assert len(logged.x) <= 4 * m4_columns(NEUTRAL.width_mm)
    assert min(logged.y) == min(y)
    assert max(logged.y) == max(y)


def test_non_monotonic_long_trace_is_refused_not_decimated_wrongly() -> None:
    x, y = _wave(25_000)
    shuffled = (x[1], x[0], *x[2:])
    with pytest.raises(FigureBuildError, match="not monotonic"):
        build(_draft(LineDraft(x=shuffled, y=y, label="scan")))


def test_flat_long_line_collapses_to_one_column() -> None:
    n = TRACE_LIMIT + 5
    line = build(_draft(LineDraft(x=(1.0,) * n, y=tuple(float(i % 7) for i in range(n)))))
    kept = line.panels[0].layers[0]
    assert isinstance(kept, Line)
    assert len(kept.x) <= 4
    assert (min(kept.y), max(kept.y)) == (0.0, 6.0)


def test_many_medium_lines_are_all_decimated_to_hold_the_view_budget() -> None:
    n = 19_000
    x, y = _wave(n)
    layers = tuple(LineDraft(x=x, y=y) for _ in range(VIEW_LIMIT // n + 1))
    panel = build(_draft(*layers)).panels[0]
    assert all(isinstance(layer, Line) and layer.n_source == n for layer in panel.layers)
    assert sum(len(layer.x) for layer in panel.layers if isinstance(layer, Line)) < VIEW_LIMIT
    few = build(_draft(*layers[:5])).panels[0]
    assert all(isinstance(layer, Line) and layer.n_source is None for layer in few.layers)


def test_raster_limits_from_quantiles_are_numpy_quantiles_and_numbers() -> None:
    rng = np.random.default_rng(3)
    grid = rng.gamma(2.0, 3.0, size=(40, 50))
    rows = tuple(tuple(float(v) for v in row) for row in grid)
    draft = _draft(
        RasterDraft(values=rows, x0=0.0, x1=1.0, y0=0.0, y1=1.0, limits=Quantiles(lo=0.02, hi=0.98))
    )
    raster = build(draft).panels[0].layers[0]
    assert isinstance(raster, Raster)
    lo, hi = np.quantile(grid, [0.02, 0.98])
    assert raster.vmin == pytest.approx(lo, rel=1e-12)
    assert raster.vmax == pytest.approx(hi, rel=1e-12)
    assert isinstance(raster.vmin, float)
    assert raster.vmin < float(grid.max())
    assert raster.values == rows
    assert figure_digest(build(draft)) == figure_digest(build(draft))


def test_raster_default_quantiles_and_explicit_limits() -> None:
    rows = ((0.0, 1.0, 2.0), (3.0, 4.0, 100.0))
    default = build(_draft(RasterDraft(values=rows, x0=0.0, x1=1.0, y0=0.0, y1=1.0)))
    raster = default.panels[0].layers[0]
    assert isinstance(raster, Raster)
    lo, hi = np.quantile(np.array(rows), [0.01, 0.99])
    assert (raster.vmin, raster.vmax) == (pytest.approx(lo), pytest.approx(hi))
    given_ = build(
        _draft(
            RasterDraft(
                values=rows, x0=0.0, x1=1.0, y0=0.0, y1=1.0, limits=Explicit(vmin=-1.0, vmax=9.0)
            )
        )
    )
    raster = given_.panels[0].layers[0]
    assert isinstance(raster, Raster)
    assert (raster.vmin, raster.vmax) == (-1.0, 9.0)
    flat = build(_draft(RasterDraft(values=((2.0, 2.0),), x0=0.0, x1=1.0, y0=0.0, y1=1.0)))
    raster = flat.panels[0].layers[0]
    assert isinstance(raster, Raster)
    assert (raster.vmin, raster.vmax) == (1.5, 2.5)


def test_color_limit_requests_are_checked() -> None:
    with pytest.raises(ValidationError):
        Quantiles(lo=0.9, hi=0.1)
    with pytest.raises(ValidationError):
        Explicit(vmin=1.0, vmax=1.0)


def test_a_draft_asks_for_limits_only_as_quantiles_or_explicit() -> None:
    rows = ((0.0, 1.0),)
    extent = {"x0": 0.0, "x1": 1.0, "y0": 0.0, "y1": 1.0}
    for request in ({"kind": "auto"}, {"kind": "quantiles", "vmin": 0.0}, {"vmin": 0.0}):
        with pytest.raises(ValidationError):
            RasterDraft.model_validate({"values": rows, "limits": request, **extent})


_GRID = ((1.0, 4.0, 9.0), (16.0, 25.0, 100.0))


def _raster(norm: RasterNorm, rows: tuple[tuple[float, ...], ...] = _GRID) -> RasterDraft:
    return RasterDraft(values=rows, x0=0.0, x1=1.0, y0=0.0, y1=1.0, norm=norm)


def test_norm_is_one_of_linear_log_asinh_and_defaults_to_linear() -> None:
    assert get_args(RasterNorm.__value__) == ("linear", "log", "asinh")
    assert RasterDraft(values=_GRID, x0=0.0, x1=1.0, y0=0.0, y1=1.0).norm == "linear"
    for bad in ("symlog", "power", "sqrt", "lut:inferno", ""):
        with pytest.raises(ValidationError):
            RasterDraft.model_validate(
                {"values": _GRID, "x0": 0.0, "x1": 1.0, "y0": 0.0, "y1": 1.0, "norm": bad}
            )


@pytest.mark.parametrize("norm", ["linear", "log", "asinh"])
def test_the_norm_reaches_the_spec_and_changes_only_the_digest(norm: RasterNorm) -> None:
    spec = build(_draft(_raster(norm)))
    layer = spec.panels[0].layers[0]
    assert isinstance(layer, Raster)
    assert layer.norm == norm
    linear = build(_draft(_raster("linear")))
    assert (figure_digest(spec) == figure_digest(linear)) == (norm == "linear")
    assert layer.values == _GRID


@pytest.mark.parametrize("bad", [0.0, -3.0])
def test_a_log_norm_refuses_a_cell_it_cannot_show_and_the_others_accept_it(bad: float) -> None:
    rows = ((bad, 4.0, 9.0), (16.0, 25.0, 100.0))
    with pytest.raises(FigureBuildError) as caught:
        build(_draft(_raster("log", rows)))
    assert "layer 0 (raster)" in str(caught.value)
    assert f"{bad:g}" in str(caught.value)
    assert caught.value.next_step
    for norm in ("linear", "asinh"):
        assert build(_draft(_raster(norm, rows))).panels[0].layers


def test_a_log_norm_refuses_explicit_limits_at_or_below_zero() -> None:
    draft = RasterDraft(
        values=_GRID,
        x0=0.0,
        x1=1.0,
        y0=0.0,
        y1=1.0,
        norm="log",
        limits=Explicit(vmin=-1.0, vmax=100.0),
    )
    with pytest.raises(FigureBuildError, match="log norm"):
        build(_draft(draft))


def test_layers_without_a_colour_take_the_palette_in_order_per_panel() -> None:
    draft = FigureDraft(
        panels=(
            PanelDraft(
                x=X_AXIS,
                y=Y_AXIS,
                layers=(
                    _line(),
                    _line(color="#123456"),
                    _line(),
                    RuleDraft(orientation="horizontal", value=1.0),
                ),
            ),
            PanelDraft(x=X_AXIS, y=Y_AXIS, layers=(_line(), _line()), row=1),
        ),
        rows=2,
        description="two panels",
    )
    spec = build(draft)
    first = _colours(spec, 0)
    assert first == [PALETTE[0], "#123456", PALETTE[1], PALETTE[2]]
    second = _colours(spec, 1)
    assert second == [PALETTE[0], PALETTE[1]]


def test_palette_cycles_when_a_panel_has_more_layers_than_colours() -> None:
    spec = build(_draft(*[_line() for _ in range(len(PALETTE) + 1)]))
    colours = [layer.color for layer in spec.panels[0].layers if isinstance(layer, Line)]
    assert colours[-1] == PALETTE[0]
    assert colours[: len(PALETTE)] == list(PALETTE)


def test_target_sets_size_and_a_second_target_gives_a_second_digest() -> None:
    draft = _draft(_line())
    spec = build(draft)
    assert (spec.width_mm, spec.height_mm, spec.dpi) == (120.0, 80.0, 300)
    assert (spec.target_id, spec.target_version) == ("neutral", "1")
    narrow = Target(
        id="narrow",
        version="2",
        width_mm=84.0,
        height_mm=60.0,
        dpi=600,
        font_size_pt=7.0,
        line_width_pt=0.75,
        palette=("#000000",),
    )
    other = build(draft, narrow)
    assert (other.width_mm, other.height_mm, other.dpi) == (84.0, 60.0, 600)
    assert (other.font_size_pt, other.line_width_pt) == (7.0, 0.75)
    assert _colours(other) == ["#000000"]
    assert figure_digest(other) != figure_digest(spec)
    assert build(draft.model_copy(update={"height_mm": 40.0})).height_mm == 40.0


def test_panels_of_a_shared_column_get_one_x_axis() -> None:
    top = PanelDraft(x=X_AXIS, y=Y_AXIS, layers=(_line((0.0, 100.0), x=(0.0, 10.0)),))
    bottom = PanelDraft(x=X_AXIS, y=Y_AXIS, layers=(_line((0.0, 100.0), x=(2.0, 5.0)),), row=1)
    alone = FigureDraft(panels=(top, bottom), rows=2, description="d")
    shared = alone.model_copy(update={"share_x": True})
    assert build(alone).panels[1].x != build(alone).panels[0].x
    assert build(shared).panels[1].x == build(shared).panels[0].x
    tall = shared.model_copy(update={"row_ratios": (3.0, 1.0), "height_mm": 200.0})
    spec = build(tall)
    assert spec.row_ratios == (3.0, 1.0)
    assert spec.height_mm == 200.0
    assert len(spec.panels[0].y.ticks) > len(spec.panels[1].y.ticks)


def test_draft_grid_is_checked() -> None:
    panel = PanelDraft(x=X_AXIS, y=Y_AXIS, layers=(_line(),))
    with pytest.raises(ValidationError, match="row_ratios"):
        FigureDraft(panels=(panel,), row_ratios=(1.0, 2.0), description="d")
    with pytest.raises(ValidationError, match="share a grid cell"):
        FigureDraft(panels=(panel, panel), description="d")
    with pytest.raises(ValidationError, match="outside"):
        FigureDraft(panels=(panel.model_copy(update={"col": 1}),), description="d")
    with pytest.raises(ValidationError, match="lo < hi"):
        AxisDraft(label="x", limits=(1.0, 1.0))


finite = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)
positive = st.floats(min_value=1e-6, max_value=1e6, allow_nan=False, allow_infinity=False)


@st.composite
def _drafts(draw: st.DrawFn) -> tuple[FigureDraft, float]:
    log_y = draw(st.booleans())
    n = draw(st.integers(min_value=2, max_value=30))
    ys = tuple(draw(st.lists(positive if log_y else finite, min_size=n, max_size=n)))
    xs = tuple(draw(st.lists(finite, min_size=n, max_size=n)))
    limits = draw(st.none() | st.tuples(finite, finite).filter(lambda t: t[0] < t[1]))
    y = AxisDraft(
        label="y",
        unit="u",
        scale="log" if log_y else "linear",
        limits=(1e-3, 1e3) if log_y and limits else None,
    )
    x = AxisDraft(label="x", unit="u", limits=limits)
    width = draw(st.floats(min_value=30.0, max_value=300.0))
    return _draft(LineDraft(x=xs, y=ys), x=x, y=y), width


@given(_drafts())
def test_build_is_deterministic_and_ticks_are_monotonic_inside_the_limits(
    case: tuple[FigureDraft, float],
) -> None:
    draft, width = case
    target = NEUTRAL.model_copy(update={"width_mm": width})
    spec = build(draft, target)
    assert figure_digest(spec) == figure_digest(build(draft, target))
    for axis in (spec.panels[0].x, spec.panels[0].y):
        assert axis.lo < axis.hi
        assert list(axis.ticks) == sorted(set(axis.ticks))
        assert all(axis.lo <= t <= axis.hi for t in axis.ticks)
        assert len(axis.tick_labels) == len(axis.ticks)


@given(
    st.lists(finite, min_size=2, max_size=40),
    st.floats(min_value=0.0, max_value=1.0),
)
def test_data_always_lies_inside_the_resolved_limits(values: list[float], fraction: float) -> None:
    axis = build(_draft(_line(tuple(values)))).panels[0].y
    assert axis.lo <= min(values)
    assert axis.hi >= max(values)
    assert axis.lo <= fraction * max(values) + (1 - fraction) * min(values) <= axis.hi


def _elastic_view(y_axis: AxisDraft = Y_AXIS) -> FigureDraft:
    x = tuple(float(v) for v in range(301))
    y = tuple(1.0 + 0.01 * v if v < 200 else 1.0e6 if v == 200 else 1.0 for v in x)
    return _draft(
        _line(y, x),
        PointsDraft(x=x, y=y, y_err=(0.5,) * len(x)),
        x=AxisDraft(label="energy", unit="eV", limits=(0.0, 100.0)),
        y=y_axis,
    )


def test_a_cropped_view_takes_its_y_limits_from_the_window_only() -> None:
    axis = build(_elastic_view()).panels[0].y
    assert axis.hi < 5.0
    assert axis.lo <= 1.0
    assert axis.hi >= 2.0 + 0.5


def test_without_a_window_the_y_limits_cover_everything_drawn() -> None:
    draft = _elastic_view()
    open_x = draft.panels[0].model_copy(update={"x": X_AXIS})
    axis = build(draft.model_copy(update={"panels": (open_x,)})).panels[0].y
    assert axis.hi >= 1.0e6


def test_explicit_y_limits_win_over_the_window() -> None:
    axis = (
        build(_elastic_view(AxisDraft(label="intensity", unit="counts", limits=(0.0, 1e7))))
        .panels[0]
        .y
    )
    assert (axis.lo, axis.hi) == (0.0, 1e7)


def test_a_layer_wholly_outside_the_window_adds_nothing_to_the_y_range() -> None:
    inside = _line((1.0, 2.0, 3.0), (10.0, 20.0, 30.0))
    outside = _line((1.0e9, 2.0e9), (500.0, 600.0))
    draft = _draft(inside, outside, x=AxisDraft(label="energy", unit="eV", limits=(0.0, 100.0)))
    assert build(draft).panels[0].y.hi < 4.0


def test_a_log_axis_in_a_window_takes_whole_decades_of_the_window() -> None:
    x = (1.0, 10.0, 100.0, 1000.0)
    draft = _draft(
        _line((1.0, 10.0, 100.0, 1.0e6), x),
        x=AxisDraft(label="energy", unit="eV", limits=(0.5, 200.0)),
        y=LOG_Y,
    )
    axis = build(draft).panels[0].y
    assert axis.hi == 100.0


def _far_layers() -> tuple[LayerDraft, ...]:
    far, big = (500.0, 600.0), (1.0e9, 2.0e9)
    grid = ((1.0, 2.0), (3.0, 4.0))
    return (
        BandDraft(x=(1.0, 5.0, *far), y_low=(0.0, 1.0, *big), y_high=(2.0, 3.0, *big)),
        RectDraft(x0=(1.0, 400.0), x1=(2.0, 450.0), y0=(0.0, 1.0e9), y1=(1.0, 2.0e9)),
        RectDraft(x0=(-9.0,), x1=(-5.0,), y0=(0.0,), y1=(1.0e9,)),
        RasterDraft(values=grid, x0=300.0, x1=400.0, y0=0.0, y1=1.0e9),
        PathDraft(x=(1.0, 2.0, 700.0), y=(1.0, 2.0, 1.0e9)),
        TextDraft(x=800.0, y=1.0e9, text="far"),
        RuleDraft(orientation="vertical", value=900.0),
        PointsDraft(x=(1.0, 600.0), y=(1.0, 1.0e9), y_err=(0.5, 1.0), scale=2.0),
    )


def test_every_layer_kind_outside_the_window_leaves_the_y_range_alone() -> None:
    window = AxisDraft(label="energy", unit="eV", limits=(0.0, 10.0))
    axis = build(_draft(*_far_layers(), x=window)).panels[0].y
    assert axis.hi < 10.0


def test_what_lies_in_the_window_still_counts_for_every_layer_kind() -> None:
    window = AxisDraft(label="energy", unit="eV", limits=(0.0, 10.0))
    inside = (
        BandDraft(x=(1.0, 2.0), y_low=(0.0, 0.0), y_high=(40.0, 40.0)),
        RectDraft(x0=(5.0,), x1=(50.0,), y0=(0.0,), y1=(50.0,)),
        RasterDraft(values=((1.0, 2.0),), x0=9.0, x1=50.0, y0=0.0, y1=60.0),
        PathDraft(x=(1.0, 2.0), y=(0.0, 70.0)),
        TextDraft(x=3.0, y=80.0, text="in"),
        RuleDraft(orientation="horizontal", value=90.0),
        PointsDraft(x=(1.0, 2.0), y=(95.0, 0.0), y_err=(10.0, 0.0)),
    )
    for layer in inside:
        axis = build(_draft(_line((1.0, 2.0), (1.0, 2.0)), layer, x=window)).panels[0].y
        assert (
            axis.hi
            >= {
                "band": 40.0,
                "rect": 50.0,
                "raster": 60.0,
                "path": 70.0,
                "text": 80.0,
                "rule": 90.0,
                "points": 105.0,
            }[layer.kind]
        )


def test_a_window_without_data_falls_back_to_everything_drawn() -> None:
    window = AxisDraft(label="energy", unit="eV", limits=(1000.0, 2000.0))
    axis = build(_draft(_line((1.0, 5.0, 9.0), (0.0, 1.0, 2.0)), x=window)).panels[0].y
    assert axis.lo <= 1.0
    assert axis.hi >= 9.0


def test_points_layer_is_resolved_like_the_draft() -> None:
    layer = (
        build(
            _draft(
                PointsDraft(x=(0.0, 1.0), y=(1.0, 2.0), y_err=(0.1, 0.2), marker="square", size=5.0)
            )
        )
        .panels[0]
        .layers[0]
    )
    assert isinstance(layer, Points)
    assert (layer.marker, layer.size, layer.y_err) == ("square", 5.0, (0.1, 0.2))


TOP_TARGET = NEUTRAL.model_copy(update={"width_mm": 85.0})
"""A one-column journal width."""

ABS_TOLERANCE = 1e-9
"""Absolute tolerance: a label differs from f(position) by at most this."""

REL_TOLERANCE = 1e-9
"""Relative tolerance against the larger value on the secondary axis (also asserted)."""


def _with_secondary(
    transform: AxisTransform, limits: tuple[float, float], *, font_size_pt: float = 8.0
) -> FigureSpec:
    second = SecondaryDraft(label="wavelength", unit="nm", transform=transform)
    x = AxisDraft(label="energy", unit="eV", limits=limits, secondary=second)
    target = TOP_TARGET.model_copy(update={"font_size_pt": font_size_pt})
    return build(_draft(_line((1.0, 2.0), limits), x=x), target)


@given(
    scale=st.floats(0.01, 1.0e3),
    offset=st.floats(-100.0, 100.0),
    lo=st.floats(0.5, 50.0),
    span=st.floats(0.5, 500.0),
    reciprocal=st.booleans(),
)
def test_secondary_labels_equal_the_transform_of_the_primary_position(
    *, scale: float, offset: float, lo: float, span: float, reciprocal: bool
) -> None:
    transform: AxisTransform = (
        Reciprocal(scale=scale) if reciprocal else Affine(scale=scale, offset=offset)
    )
    axis = _with_secondary(transform, (lo, lo + span)).panels[0].x
    second = axis.secondary
    assert second is not None
    assert second.ticks
    assert len(second.ticks) == len(second.tick_labels)
    assert all(axis.lo <= t <= axis.hi for t in second.ticks)
    assert list(second.ticks) == sorted(set(second.ticks))
    biggest = max(abs(transform.forward(axis.lo)), abs(transform.forward(axis.hi)))
    for position, text in zip(second.ticks, second.tick_labels, strict=True):
        error = abs(float(text) - transform.forward(position))
        assert error <= ABS_TOLERANCE
        assert error <= REL_TOLERANCE * biggest


def test_the_energy_to_wavelength_axis_labels_round_values_at_their_positions() -> None:
    hc = 12398.419843320026
    axis = _with_secondary(Reciprocal(scale=hc), (2.0, 12.0)).panels[0].x
    second = axis.secondary
    assert second is not None
    for position, text in zip(second.ticks, second.tick_labels, strict=True):
        assert position == pytest.approx(hc / float(text), rel=1e-12)
    assert second.tick_labels == tuple(sorted(second.tick_labels, key=float, reverse=True))


def test_a_secondary_axis_that_cannot_be_resolved_is_refused_with_its_name() -> None:
    reciprocal = SecondaryDraft(label="wavelength", unit="nm", transform=Reciprocal(scale=1.0))
    crossing = AxisDraft(label="energy", unit="eV", limits=(-1.0, 5.0), secondary=reciprocal)
    with pytest.raises(FigureBuildError, match=r"panel 0, x axis.*lower limit is -1"):
        build(_draft(_line((1.0, 2.0)), x=crossing))
    log = AxisDraft(label="energy", unit="eV", scale="log", secondary=reciprocal)
    with pytest.raises(FigureBuildError, match="logarithmic and has a secondary axis"):
        build(_draft(_line((1.0, 2.0), (1.0, 10.0)), x=log))


def test_a_right_axis_is_resolved_like_a_top_axis() -> None:
    second = SecondaryDraft(label="rate", unit="1/s", transform=Affine(scale=2.0, offset=1.0))
    y = AxisDraft(label="intensity", unit="counts", limits=(0.0, 10.0), secondary=second)
    right = build(_draft(_line((1.0, 5.0)), y=y)).panels[0].y.secondary
    assert right is not None
    for position, text in zip(right.ticks, right.tick_labels, strict=True):
        assert float(text) == pytest.approx(2.0 * position + 1.0, rel=1e-12)


def test_the_secondary_axis_is_part_of_the_digest() -> None:
    limits = (2.0, 12.0)
    first = _with_secondary(Reciprocal(scale=12398.4), limits)
    assert figure_digest(first) != figure_digest(_with_secondary(Reciprocal(scale=12398.5), limits))
    plain = build(
        _draft(_line((1.0, 2.0), limits), x=AxisDraft(label="energy", unit="eV", limits=limits)),
        TOP_TARGET,
    )
    assert figure_digest(first) != figure_digest(plain)
    assert plain.panels[0].x.secondary is None


def test_the_right_axis_shows_its_own_numbers() -> None:
    second = SecondaryDraft(label="other", unit="u", transform=Affine(scale=3.0, offset=-7.0))
    y = AxisDraft(label="i", unit="a.u.", limits=(0.0, 100.0), secondary=second)
    panel = PanelDraft(
        x=AxisDraft(label="e", unit="eV"), y=y, layers=(LineDraft(x=(0.0, 1.0), y=(1.0, 2.0)),)
    )
    spec = build(FigureDraft(panels=(panel,), description="a right axis"), NEUTRAL)
    sec = spec.panels[0].y.secondary
    assert sec is not None
    right = draw(spec).axes[1]
    shown = [t.get_text() for t in right.get_yticklabels()]
    assert shown == list(sec.tick_labels)
    assert tuple(right.get_yticks()) == sec.ticks
    for text, at in zip(shown, sec.ticks, strict=True):
        assert float(text.replace("\N{MINUS SIGN}", "-")) == pytest.approx(3.0 * at - 7.0)
