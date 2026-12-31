"""Figure rule validator: blocking rules and style warnings."""

import pickle
from itertools import combinations
from pathlib import Path as FilePath
from typing import Final

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from spectrafit.errors import SpectraFitError
from spectrafit.show.build import build
from spectrafit.show.draft import (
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
    TextDraft,
)
from spectrafit.show.mpl import draw, render
from spectrafit.show.palette import PALETTE, luminance
from spectrafit.show.spec import (
    Band,
    Dash,
    FigureSpec,
    Layer,
    Line,
    Marker,
    Panel,
    Path,
    Points,
    Rect,
)
from spectrafit.show.validate import (
    MIN_GREY_DIFFERENCE,
    RAINBOW_COLORMAPS,
    FigureFinding,
    FigureReport,
    FigureRuleError,
    check,
    greyscale_clashes,
    validate,
)

UNIT_X = AxisDraft(label="energy", unit="eV")
UNIT_Y = AxisDraft(label="intensity", unit="counts")


def _spec(*layers: LayerDraft, x: AxisDraft = UNIT_X, y: AxisDraft = UNIT_Y) -> FigureSpec:
    return build(
        FigureDraft(panels=(PanelDraft(x=x, y=y, layers=layers),), description="a test figure")
    )


def _raster(cmap: str) -> RasterDraft:
    return RasterDraft(values=((0.0, 1.0), (2.0, 3.0)), x0=0.0, x1=1.0, y0=0.0, y1=1.0, cmap=cmap)


def _line(
    *, scale: float = 1.0, offset: float = 0.0, transform_label: str | None = None
) -> LineDraft:
    return LineDraft(
        x=(0.0, 1.0), y=(1.0, 2.0), scale=scale, offset=offset, transform_label=transform_label
    )


@pytest.mark.parametrize(
    "cmap", ["jet", "JET", "Rainbow", "hsv", "turbo", "nipy_spectral", "jet_r"]
)
def test_rainbow_colormap_fails_validation(cmap: str) -> None:
    spec = _spec(_raster(cmap))
    report = validate(spec)
    assert [f.rule for f in report.blocking] == ["colormap"]
    assert not report.ok
    assert cmap in report.blocking[0].message
    with pytest.raises(FigureRuleError, match="colormap") as caught:
        check(spec)
    assert caught.value.findings == report.blocking
    assert caught.value.next_step


@pytest.mark.parametrize("cmap", ["viridis", "cividis", "gray", "Greys", "magma_r"])
def test_perceptual_colormaps_pass(cmap: str) -> None:
    report = check(_spec(_raster(cmap)))
    assert report.ok
    assert report.blocking == ()


def test_the_banned_list_names_the_usual_rainbows() -> None:
    assert {"jet", "rainbow", "hsv", "gist_rainbow", "nipy_spectral", "turbo"} <= RAINBOW_COLORMAPS
    assert all(name == name.lower() for name in RAINBOW_COLORMAPS)


@pytest.mark.parametrize(
    "layer",
    [
        _line(scale=10.0),
        _line(offset=2.0),
        _line(scale=0.5, offset=-1.0),
        PointsDraft(x=(0.0, 1.0), y=(1.0, 2.0), scale=100.0),
    ],
    ids=["scale", "offset", "both", "points"],
)
def test_scaled_or_offset_trace_without_a_label_fails(layer: LayerDraft) -> None:
    spec = _spec(layer)
    report = validate(spec)
    assert [f.rule for f in report.blocking] == ["scale-label"]
    assert "transform_label" in report.blocking[0].message
    with pytest.raises(FigureRuleError, match="scale-label"):
        check(spec)


def test_a_labelled_scaled_trace_passes() -> None:
    report = check(_spec(_line(scale=10.0, offset=1.0, transform_label="x10, shifted by 1")))
    assert report.ok
    assert report.findings == ()


def test_an_untransformed_trace_needs_no_label() -> None:
    assert check(_spec(_line())).findings == ()


def test_an_axis_without_a_unit_only_warns() -> None:
    spec = _spec(_line(), x=AxisDraft(label="energy"))
    report = check(spec)
    assert report.ok
    assert [(f.rule, f.severity) for f in report.findings] == [("axis-unit", "warn")]
    assert "x axis" in report.findings[0].message
    both = check(_spec(_line(), x=AxisDraft(label="energy"), y=AxisDraft(label="intensity")))
    assert len(both.findings) == 2
    assert {"x axis" in f.message for f in both.findings} == {True, False}


def test_a_dimensionless_axis_is_not_a_missing_unit() -> None:
    assert check(_spec(_line(), y=AxisDraft(label="ratio", unit=""))).findings == ()


def test_blocking_and_warning_findings_come_together() -> None:
    spec = _spec(_raster("jet"), _line(scale=3.0), x=AxisDraft(label="energy"))
    report = validate(spec)
    assert sorted((f.rule, f.severity) for f in report.findings) == [
        ("axis-unit", "warn"),
        ("colormap", "block"),
        ("scale-label", "block"),
    ]
    with pytest.raises(FigureRuleError) as caught:
        check(spec)
    assert len(caught.value.findings) == 2
    assert all(f.severity == "block" for f in caught.value.findings)


def test_the_error_names_the_layer_and_the_panel() -> None:
    report = validate(_spec(_line(), _raster("jet")))
    assert "panel 0 layer 1" in report.blocking[0].message
    assert isinstance(FigureRuleError(report.findings), SpectraFitError)


def test_the_error_survives_pickling() -> None:
    finding = FigureFinding(rule="colormap", severity="block", message="panel 0 layer 0: jet")
    error = FigureRuleError((finding,))
    copy = pickle.loads(pickle.dumps(error))  # noqa: S301  # our own bytes
    assert copy.findings == (finding,)
    assert str(copy) == str(error)


def test_report_properties() -> None:
    warn = FigureFinding(rule="axis-unit", severity="warn", message="m")
    block = FigureFinding(rule="colormap", severity="block", message="m")
    assert FigureReport(findings=(warn,)).ok
    assert FigureReport(findings=(warn, block)).blocking == (block,)
    assert not FigureReport(findings=(warn, block)).ok


GOLDEN_FIGURES: Final = tuple(
    sorted((FilePath(__file__).parents[1] / "plotlib" / "test").glob("golden-*.json"))
)
BLUE: Final = "#0072b2"
ORANGE: Final = "#d55e00"
BLACK: Final = "#000000"


def _trace(color: str, dash: Dash = "solid", label: str | None = None) -> LineDraft:
    return LineDraft(x=(0.0, 1.0), y=(1.0, 2.0), color=color, dash=dash, label=label)


def _dots(color: str, marker: Marker = "circle", label: str | None = None) -> PointsDraft:
    return PointsDraft(x=(0.0, 1.0), y=(1.0, 2.0), color=color, marker=marker, label=label)


def _area(color: str, label: str | None, alpha: float = 0.25) -> BandDraft:
    return BandDraft(
        x=(0.0, 1.0), y_low=(1.0, 1.0), y_high=(2.0, 2.0), color=color, label=label, alpha=alpha
    )


def _bins(color: str, label: str, x0: float) -> RectDraft:
    return RectDraft(x0=(x0,), x1=(x0 + 0.2,), y0=(1.0,), y1=(2.0,), color=color, label=label)


def _outline(color: str, label: str, dash: Dash = "solid") -> PathDraft:
    return PathDraft(x=(0.0, 1.0), y=(1.0, 2.0), color=color, label=label, dash=dash)


@pytest.mark.parametrize(
    ("first", "second", "fails"),
    [
        (_trace(BLUE), _trace(ORANGE), True),
        (_trace(BLUE), _trace(ORANGE, "dashed"), False),
        (_trace(BLUE), _trace(BLUE), False),
        (_dots(BLUE), _dots(ORANGE), True),
        (_dots(BLUE), _dots(ORANGE, "square"), False),
        (_trace(BLUE), _dots(ORANGE), False),
        (_trace(BLUE, label="a"), _trace(BLUE), False),
        (_trace(BLUE), _trace(BLUE, label="a"), False),
        (_trace(BLUE, label="a"), _trace(BLUE, label="b"), True),
        (_trace(BLUE, label="a"), _trace(BLUE, "dotted", label="b"), False),
        (_area(BLUE, "a"), _area(ORANGE, "b"), True),
        (_area(BLUE, "a"), _area(ORANGE, "b", 0.5), False),
        (_area(BLUE, "a"), _area(BLUE, "b"), False),
        (_area(BLUE, "a"), _area(ORANGE, None), False),
        (_bins(BLUE, "a", 0.0), _bins(ORANGE, "b", 0.5), True),
        (_outline(BLUE, "a"), _outline(ORANGE, "b"), True),
        (_outline(BLUE, "a"), _outline(ORANGE, "b", "dashed"), False),
    ],
    ids=[
        "lines",
        "dash",
        "one-colour",
        "points",
        "marker",
        "kind",
        "continued",
        "named-later",
        "one-colour-two-names",
        "one-colour-dash",
        "bands",
        "opacity",
        "bands-one-colour",
        "band-without-name",
        "bins",
        "paths",
        "path-dash",
    ],
)
def test_two_series_told_apart_by_colour_alone_fail_validation(
    first: LayerDraft, second: LayerDraft, *, fails: bool
) -> None:
    spec = _spec(first, second)
    report = validate(spec)
    assert [f.rule for f in report.blocking] == (["colour-alone"] if fails else [])
    if fails:
        assert "panel 0 layers 0, 1" in report.blocking[0].message
        with pytest.raises(FigureRuleError, match="colour-alone"):
            render(spec, "svg")
    else:
        assert render(spec, "svg")


def test_the_refusal_names_the_series_and_the_remedy() -> None:
    spec = _spec(_trace(BLUE, label="cold"), _trace(BLACK, "dashed"), _trace(ORANGE, label="hot"))
    with pytest.raises(FigureRuleError) as caught:
        render(spec, "png")
    (finding,) = caught.value.findings
    assert finding.message == (
        "panel 0 layers 0, 2: the line series 'cold', 'hot' share the dash 'solid', so nothing "
        "but colour tells them apart; give each its own dash (solid, dashed, dotted), or write "
        "the name of each at it as a Text layer in its colour"
    )
    dots = validate(_spec(_dots(BLUE), _dots(ORANGE))).blocking[0].message
    assert f"the points series {BLUE}, {ORANGE} share the marker 'circle'" in dots
    assert "its own marker (circle, square, triangle, diamond)" in dots
    fills = validate(_spec(_area(BLUE, "a"), _area(ORANGE, "b"))).blocking[0].message
    assert "share the opacity 0.25" in fills
    assert "give each its own opacity, or" in fills


@pytest.mark.parametrize(("count", "tail"), [(8, "'s7' share"), (9, "'s7' and 1 more share")])
def test_a_long_refusal_counts_the_series_it_does_not_name(count: int, tail: str) -> None:
    layers = [_trace(f"#0000{16 + k:02x}", label=f"s{k}") for k in range(count)]
    (finding,) = validate(_spec(*layers)).blocking
    assert tail in finding.message
    assert "'s8'" not in finding.message


def _names(*named: tuple[str, float, float, str]) -> tuple[TextDraft, ...]:
    return tuple(TextDraft(text=t, x=x, y=y, color=c, anchor="center") for t, x, y, c in named)


@pytest.mark.parametrize(
    ("names", "passes"),
    [
        (_names(("cold", 0.5, 1.5, BLUE), ("hot", 0.5, 2.5, ORANGE)), True),
        (_names(("cold", 0.5, 1.5, BLACK), ("hot", 0.5, 2.5, BLACK)), True),
        (_names(("low", 0.5, 1.5, BLUE), ("high", 0.5, 2.5, ORANGE)), True),
        (_names(("low", 0.5, 1.5, BLACK), ("high", 0.5, 2.5, BLACK)), False),
        (_names(("cold", 0.5, 1.5, BLUE)), False),
        (_names(("cold", 0.9, 1.0, BLUE), ("hot", 0.1, 3.0, ORANGE)), False),
        (_names(("same", 0.5, 1.5, BLUE), ("same", 0.5, 2.5, ORANGE)), False),
    ],
    ids=[
        "legend text, own colour",
        "legend text, black",
        "other text, own colour",
        "other text, black",
        "one series without a name",
        "far from the trace",
        "one name for both",
    ],
)
def test_a_name_at_each_trace_is_a_second_cue(
    names: tuple[TextDraft, ...], *, passes: bool
) -> None:
    cold = LineDraft(x=(0.0, 1.0), y=(1.0, 2.0), color=BLUE, label="cold")
    hot = LineDraft(x=(0.0, 1.0), y=(2.0, 3.0), color=ORANGE, label="hot")
    assert validate(_spec(cold, hot, *names)).ok is passes


def _user_spec() -> FigureSpec:
    line = Line(x=(0.0, 1.0), y=(1.0, 2.0), color=BLUE, label="mine")
    other = line.model_copy(update={"color": ORANGE, "label": "yours", "y": (2.0, 1.0)})
    made = _spec(_trace(BLUE))
    panel = made.panels[0].model_copy(update={"layers": (line, other)})
    return made.model_copy(update={"panels": (panel,)})


def test_an_own_spec_told_apart_by_colour_alone_is_refused_by_every_check() -> None:
    spec = _user_spec()
    for refuse in (check, draw):
        with pytest.raises(FigureRuleError, match=r"'mine', 'yours'.*its own dash"):
            refuse(spec)
    assert not validate(spec).ok


@pytest.mark.parametrize("golden", GOLDEN_FIGURES, ids=lambda path: path.stem)
def test_each_golden_figure_keeps_its_series_apart_in_greyscale(golden: FilePath) -> None:
    spec = FigureSpec.model_validate_json(golden.read_text(encoding="utf-8"))
    assert validate(spec).ok
    assert greyscale_clashes(spec) == ()
    assert render(spec, "png")


def _is_series(layer: Layer) -> bool:
    """Say whether a layer is a series: a trace, or a filled layer with a name in the legend.

    Args:
        layer (Layer): The layer.

    Returns:
        bool: False for a raster, a reference line, a text and an unnamed fill or path.
    """
    return isinstance(layer, Line | Points) or (
        isinstance(layer, Band | Rect | Path) and layer.label is not None
    )


def _grey_level(spec: FigureSpec, panel: Panel, layer: Layer) -> float:
    """Render one series of a figure alone, turn the picture grey and read the grey of the series.

    The picture has the size, resolution and line widths of the figure; axes and legend are left
    out. Its grey is the relative luminance of each pixel, so opacity counts as it is seen.

    Args:
        spec (FigureSpec): The figure.
        panel (Panel): The panel of the series.
        layer (Layer): The series.

    Returns:
        float: Relative luminance of the darkest pixel, which is the inside of the series.
    """
    alone = panel.model_copy(update={"layers": (layer,)})
    figure = draw(spec.model_copy(update={"panels": (alone,)}))
    axes = figure.axes[0]
    axes.set_axis_off()
    if (legend := axes.get_legend()) is not None:
        legend.remove()
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    channel = np.asarray(canvas.buffer_rgba())[..., :3] / 255.0
    linear = np.where(channel <= 0.04045, channel / 12.92, ((channel + 0.055) / 1.055) ** 2.4)
    return float((linear @ np.array([0.2126, 0.7152, 0.0722])).min())


def _look_alike(one: Layer, other: Layer) -> bool:
    """Say whether two series share kind and dash or marker; written apart from the validator.

    Args:
        one (Layer): A series.
        other (Layer): Another one.

    Returns:
        bool: True if only colour can tell them apart.
    """
    keys = ("kind", "dash", "marker")
    return all(getattr(one, key, None) == getattr(other, key, None) for key in keys)


def _grey_misses(spec: FigureSpec) -> dict[tuple[int, int, int], float]:
    """Find every pair of series of a panel that the rendered greyscale figure brings too close.

    Only series of one kind with one dash or marker are compared; fills have neither, so
    two fills of one kind are always compared.

    Args:
        spec (FigureSpec): The figure.

    Returns:
        dict[tuple[int, int, int], float]: Panel and both layers, with the difference in relative
            luminance to three decimals, for each pair below `MIN_GREY_DIFFERENCE`.
    """
    misses: dict[tuple[int, int, int], float] = {}
    for number, panel in enumerate(spec.panels):
        greys = {
            index: _grey_level(spec, panel, layer)
            for index, layer in enumerate(panel.layers)
            if _is_series(layer)
        }
        for first, second in combinations(greys, 2):
            if not _look_alike(panel.layers[first], panel.layers[second]):
                continue
            difference = abs(greys[first] - greys[second])
            if difference < MIN_GREY_DIFFERENCE:
                misses[number, first, second] = round(difference, 3)
    return misses


@pytest.mark.parametrize("golden", GOLDEN_FIGURES, ids=lambda path: path.stem)
def test_each_golden_figure_rendered_in_greyscale_has_no_pair_below_15_percent(
    golden: FilePath,
) -> None:
    spec = FigureSpec.model_validate_json(golden.read_text(encoding="utf-8"))
    assert _grey_misses(spec) == {}


def test_the_rendered_greyscale_check_finds_a_planted_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The planted figures break the colour rule too, so the render is let through for them."""
    monkeypatch.setattr("spectrafit.show.mpl.check", lambda _: None)
    assert _grey_misses(_spec(_trace(BLUE), _trace(ORANGE))) == {(0, 0, 1): 0.069}
    assert _grey_misses(_spec(_dots(BLUE), _dots(ORANGE))) == {(0, 0, 1): 0.069}
    assert _grey_misses(_spec(_trace(BLACK), _trace(ORANGE))) == {}
    assert _grey_misses(_spec(_trace(BLUE), _trace(ORANGE, "dashed"))) == {}
    assert _grey_misses(_spec(_trace(BLUE), _dots(ORANGE))) == {}


def test_the_series_of_the_figure_of_every_kind_differ_in_kind() -> None:
    """Its line, points and bins are close in grey, and each pair differs in kind."""
    (path,) = (path for path in GOLDEN_FIGURES if path.stem == "golden-all-kinds")
    (panel,) = FigureSpec.model_validate_json(path.read_text(encoding="utf-8")).panels
    kinds = [layer.kind for layer in panel.layers if _is_series(layer)]
    assert sorted(kinds) == ["line", "points", "rect"]


def test_there_are_golden_figures() -> None:
    assert len(GOLDEN_FIGURES) >= 2


def test_series_closer_than_15_percent_in_grey_are_found() -> None:
    assert abs(luminance(BLUE) - luminance(ORANGE)) < MIN_GREY_DIFFERENCE
    near = _spec(_trace(BLUE, label="a"), _trace(ORANGE, label="b"))
    assert [f.rule for f in greyscale_clashes(near)] == ["greyscale"]
    far = _spec(_trace(BLACK, label="a"), _trace(ORANGE, label="b"))
    assert greyscale_clashes(far) == ()
    cued = _spec(_trace(BLUE, label="a"), _trace(ORANGE, "dotted", label="b"))
    assert greyscale_clashes(cued) == ()
    unnamed = _spec(_trace(BLUE), _trace(ORANGE))
    assert [f.rule for f in greyscale_clashes(unnamed)] == ["greyscale"]
    written = _names(("a", 0.5, 1.5, BLUE), ("b", 0.5, 1.5, ORANGE))
    named = _spec(_trace(BLUE, label="a"), _trace(ORANGE, label="b"), *written)
    assert len(greyscale_clashes(named)) == 1
    one_trace = _spec(_trace(BLUE, label="a"), _trace(BLUE))
    assert greyscale_clashes(one_trace) == ()


def test_the_palette_cannot_keep_15_percent_between_all_its_pairs() -> None:
    lights = [luminance(colour) for colour in PALETTE]
    pairs = [abs(one - other) for one, other in combinations(lights, 2)]
    assert len(pairs) == 15
    assert sum(gap >= MIN_GREY_DIFFERENCE for gap in pairs) == 5
    apart = [
        group
        for size in (2, 3)
        for group in combinations(lights, size)
        if all(abs(a - b) >= MIN_GREY_DIFFERENCE for a, b in combinations(group, 2))
    ]
    assert max(map(len, apart)) == 2


def test_the_palette_holds_three_colours_at_most_that_grey_keeps_apart() -> None:
    lights = sorted(luminance(colour) for colour in PALETTE)
    assert max(lights) <= 0.30
    kept = [lights[0]]
    for value in lights[1:]:
        if value - kept[-1] >= MIN_GREY_DIFFERENCE:
            kept.append(value)
    assert len(kept) <= 3
