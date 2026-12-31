"""An axis break is declared, marked and drawn as marked by matplotlib.

The TypeScript half of the drawing is tested in ``plotlib/test/scene.test.ts`` with the same axis
(0 to 100 without 20 to 80) and the same places on the page.
"""

import itertools
import json
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from pydantic import ValidationError

from spectrafit.show.breaks import BREAK_GAP, page_knots, place, visible_layers
from spectrafit.show.build import TRACE_LIMIT, FigureBuildError, build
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
    RuleDraft,
    SecondaryDraft,
    TextDraft,
)
from spectrafit.show.mpl import draw, render
from spectrafit.show.spec import (
    MAX_BREAKS,
    Affine,
    AxisBreak,
    AxisSpec,
    FigureSpec,
    Line,
    Points,
    Rect,
    figure_digest,
)
from spectrafit.show.validate import FigureRuleError, check, validate

MARKED: Final = AxisBreak(lo=20.0, hi=80.0, mark="slashes")
UNMARKED: Final = AxisBreak(lo=20.0, hi=80.0)
POINTS: Final = PointsDraft(
    x=(0.0, 10.0, 50.0, 90.0, 100.0), y=(1.0, 2.0, 9.0, 3.0, 2.0), color="#0072b2"
)


def _axis(*breaks: AxisBreak, ticks: tuple[float, ...] = (0.0, 100.0)) -> AxisSpec:
    """Give an axis from 0 to 100 with breaks.

    Args:
        *breaks (AxisBreak): The breaks.
        ticks (tuple[float, ...]): Tick values.

    Returns:
        AxisSpec: The axis.
    """
    labels = tuple(f"{tick:g}" for tick in ticks)
    return AxisSpec(
        label="energy", unit="eV", lo=0.0, hi=100.0, ticks=ticks, tick_labels=labels, breaks=breaks
    )


def _figure(
    *breaks: AxisBreak, layers: tuple[LayerDraft, ...] = (POINTS,), on_y: bool = False
) -> FigureSpec:
    """Build a figure of one panel whose x or y axis runs from 0 to 100 with breaks.

    Args:
        *breaks (AxisBreak): The breaks.
        layers (tuple[LayerDraft, ...]): The layers.
        on_y (bool): Whether the breaks sit on the y axis.

    Returns:
        FigureSpec: The figure.
    """
    broken = AxisDraft(label="energy", unit="eV", limits=(0.0, 100.0), breaks=breaks)
    plain = AxisDraft(label="intensity", unit="counts", limits=(0.0, 100.0))
    x, y = (plain, broken) if on_y else (broken, plain)
    panel = PanelDraft(x=x, y=y, layers=layers)
    return build(FigureDraft(panels=(panel,), description="a broken axis"))


def _marks(ax: Axes, name: str) -> list[Line2D]:
    """Find the drawn marks of an axis.

    Args:
        ax (Axes): The Axes.
        name (str): ``x`` or ``y``.

    Returns:
        list[Line2D]: The artists that carry the slashes.
    """
    return [line for line in ax.lines if line.get_gid() == f"axis-break-{name}"]


@pytest.mark.parametrize("on_y", [False, True], ids=["x", "y"])
def test_an_unmarked_axis_break_fails_validation(*, on_y: bool) -> None:
    spec = _figure(UNMARKED, on_y=on_y)
    report = validate(spec)
    assert [(f.rule, f.severity) for f in report.findings] == [("axis-break", "block")]
    name = "y" if on_y else "x"
    assert f"panel 0: the {name} axis leaves out 20 to 80" in report.blocking[0].message
    with pytest.raises(FigureRuleError, match="axis-break"):
        check(spec)
    with pytest.raises(FigureRuleError, match="axis-break"):
        render(spec, "svg")


def test_a_marked_axis_break_passes_and_each_unmarked_one_is_named() -> None:
    assert check(_figure(MARKED)).findings == ()
    two = (
        AxisBreak(lo=10.0, hi=20.0),
        AxisBreak(lo=40.0, hi=50.0, mark="slashes"),
        AxisBreak(lo=60.0, hi=70.0),
    )
    messages = [f.message for f in validate(_figure(*two)).blocking]
    assert len(messages) == 2
    assert "10 to 20" in messages[0]
    assert "60 to 70" in messages[1]


def test_a_break_nobody_marked_counts_as_unmarked() -> None:
    assert AxisBreak(lo=0.0, hi=1.0).mark is None


def test_a_figure_without_a_break_is_written_and_hashed_as_before() -> None:
    spec = _figure()
    assert "breaks" not in spec.model_dump_json()
    assert figure_digest(spec) == figure_digest(
        FigureSpec.model_validate_json(spec.model_dump_json())
    )
    broken = _figure(MARKED)
    assert '"breaks":[{"lo":20.0,"hi":80.0,"mark":"slashes"}]' in broken.model_dump_json()
    assert FigureSpec.model_validate_json(broken.model_dump_json()) == broken
    assert figure_digest(broken) not in {figure_digest(spec), figure_digest(_figure(UNMARKED))}


@pytest.mark.parametrize(
    ("breaks", "message"),
    [
        ((AxisBreak(lo=0.0, hi=50.0),), "inside the limits"),
        ((AxisBreak(lo=50.0, hi=100.0),), "inside the limits"),
        ((AxisBreak(lo=-5.0, hi=50.0),), "inside the limits"),
        ((AxisBreak(lo=20.0, hi=40.0), AxisBreak(lo=40.0, hi=60.0)), "increase"),
        ((AxisBreak(lo=50.0, hi=60.0), AxisBreak(lo=20.0, hi=30.0)), "increase"),
    ],
    ids=["at-lo", "at-hi", "below-lo", "touching", "falling"],
)
def test_breaks_out_of_place_are_refused(breaks: tuple[AxisBreak, ...], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _axis(*breaks)
    with pytest.raises(FigureBuildError, match=message):
        _figure(*breaks)


def test_breaks_just_inside_the_limits_are_taken() -> None:
    lowest = float(np.nextafter(0.0, 1.0))
    highest = float(np.nextafter(100.0, 0.0))
    assert _axis(AxisBreak(lo=lowest, hi=50.0)).breaks
    assert _axis(AxisBreak(lo=50.0, hi=highest)).breaks


@pytest.mark.parametrize(("lo", "hi"), [(1.0, 1.0), (2.0, 1.0)])
def test_a_break_needs_a_width(lo: float, hi: float) -> None:
    with pytest.raises(ValidationError, match="lo < hi"):
        AxisBreak(lo=lo, hi=hi)


def test_an_axis_takes_a_limited_number_of_breaks() -> None:
    breaks = tuple(AxisBreak(lo=10.0 * k + 1.0, hi=10.0 * k + 5.0) for k in range(MAX_BREAKS + 1))
    assert len(_axis(*breaks[:-1]).breaks) == MAX_BREAKS
    with pytest.raises(ValidationError, match="at most"):
        _axis(*breaks)


@pytest.mark.parametrize(
    ("tick", "taken"), [(20.0, True), (80.0, True), (20.0001, False), (50.0, False)]
)
def test_a_tick_inside_a_break_is_refused(tick: float, *, taken: bool) -> None:
    if taken:
        assert _axis(MARKED, ticks=(0.0, tick)).ticks == (0.0, tick)
        return
    with pytest.raises(ValidationError, match="inside a break"):
        _axis(MARKED, ticks=(0.0, tick))


def test_what_a_broken_axis_cannot_carry_is_refused() -> None:
    log = AxisDraft(label="t", scale="log", limits=(1.0, 100.0), breaks=(MARKED,))
    twin = AxisDraft(
        label="t",
        limits=(0.0, 100.0),
        breaks=(MARKED,),
        secondary=SecondaryDraft(label="u", transform=Affine(scale=2.0)),
    )
    plain = AxisDraft(label="y")
    line = LineDraft(x=(1.0, 2.0), y=(1.0, 2.0))
    for axis, message in ((log, "logarithmic"), (twin, "secondary axis")):
        draft = FigureDraft(
            panels=(PanelDraft(x=axis, y=plain, layers=(line,)),), description="refused"
        )
        with pytest.raises(FigureBuildError, match=message):
            build(draft)
    grid = RasterDraft(values=((0.0, 1.0),), x0=0.0, x1=100.0, y0=0.0, y1=1.0)
    with pytest.raises(ValidationError, match="raster"):
        _figure(MARKED, layers=(grid,))
    whole = json.loads(_figure(layers=(grid,)).model_dump_json())
    whole["panels"][0]["x"] = json.loads(_axis(MARKED).model_dump_json())
    with pytest.raises(ValidationError, match="raster"):
        FigureSpec.model_validate_json(json.dumps(whole))


def test_the_places_on_the_page() -> None:
    knots, places = page_knots(_axis(MARKED))
    assert knots == (0.0, 20.0, 80.0, 100.0)
    assert places == pytest.approx((0.0, 0.49, 0.51, 1.0), abs=1e-15)
    assert page_knots(_axis()) == ((0.0, 100.0), (0.0, 1.0))
    at = place(np.array([-10.0, 0.0, 10.0, 50.0, 90.0, 100.0, 110.0]), knots, places)
    np.testing.assert_allclose(at, [-0.245, 0.0, 0.245, 0.5, 0.755, 1.0, 1.245], atol=1e-15)


@given(
    ends=st.lists(st.integers(1, 999), min_size=2, max_size=2 * MAX_BREAKS, unique=True),
    values=st.lists(st.floats(-50.0, 150.0), min_size=2, max_size=20),
)
def test_the_page_map_keeps_the_order_and_has_an_inverse(
    ends: list[int], values: list[float]
) -> None:
    edges = sorted(ends)
    breaks = tuple(
        AxisBreak(lo=a / 10.0, hi=b / 10.0) for a, b in zip(edges[::2], edges[1::2], strict=False)
    )
    knots, places = page_knots(_axis(*breaks))
    assert places[0] == 0.0
    assert places[-1] == 1.0
    gaps = np.diff(places)[1::2]
    np.testing.assert_allclose(gaps, BREAK_GAP, atol=1e-12)
    rising = np.sort(np.asarray(values))
    page = place(rising, knots, places)
    assert (np.diff(page) >= -1e-12).all()
    np.testing.assert_allclose(place(page, places, knots), rising, atol=1e-6)


def _painted(figure: Figure) -> npt.NDArray[np.bool_]:
    """Rasterise a figure and mark every pixel that is not white.

    Args:
        figure (Figure): The figure.

    Returns:
        npt.NDArray[np.bool_]: Rows from the top, columns from the left.
    """
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    pixels = np.asarray(canvas.buffer_rgba())[..., :3]
    return np.asarray((pixels < 250).any(axis=-1))


@pytest.mark.parametrize("on_y", [False, True], ids=["x", "y"])
def test_matplotlib_draws_the_break_with_its_mark(*, on_y: bool) -> None:
    name = "y" if on_y else "x"
    figure = draw(_figure(MARKED, on_y=on_y))
    figure.canvas.draw()
    ax = figure.axes[0]
    assert (ax.get_ylim() if on_y else ax.get_xlim()) == (0.0, 100.0)
    to_page = ax.transData + ax.transAxes.inverted()
    corner = [to_page.transform((v, v))[int(on_y)] for v in (0.0, 10.0, 20.0, 80.0, 100.0)]
    np.testing.assert_allclose(corner, [0.0, 0.245, 0.49, 0.51, 1.0], atol=1e-9)
    assert not ax.spines["left" if on_y else "bottom"].get_visible()
    assert ax.spines["bottom" if on_y else "left"].get_visible()
    (slashes,) = [m for m in _marks(ax, name) if m.get_marker() != "None"]
    along = slashes.get_ydata() if on_y else slashes.get_xdata()
    np.testing.assert_allclose(np.asarray(along, dtype=float), [0.49, 0.51], atol=1e-12)
    assert not _marks(draw(_figure()).axes[0], name)


def test_nothing_of_a_layer_is_painted_in_the_gap() -> None:
    line = LineDraft(x=(0.0, 100.0), y=(50.0, 50.0), color="#000000")
    spread = PointsDraft(x=(0.0, 50.0), y=(60.0, 60.0), y_err=(5.0, 5.0), color="#000000")
    figure = draw(_figure(MARKED, layers=(line, spread)))
    painted = _painted(figure)
    ax = figure.axes[0]
    box = ax.get_window_extent()
    height = painted.shape[0]
    rows = slice(
        int(height - (box.y0 + 0.9 * box.height)), int(height - (box.y0 + 0.2 * box.height))
    )
    left, right = (box.x0 + f * box.width for f in (0.49, 0.51))
    assert not painted[rows, int(left) + 2 : int(right) - 1].any()
    assert painted[rows, int(left) - 10 : int(left) - 2].any()
    assert painted[rows, int(right) + 3 : int(right) + 10].any()


def test_what_lies_in_a_break_does_not_spill_over_its_edges() -> None:
    x = tuple(float(v) for v in np.linspace(20.0, 80.0, 241)[1:-1])
    wild = tuple(10.0 if k % 2 else 90.0 for k in range(len(x)))
    ends = LineDraft(x=(0.0, 20.0, *x, 80.0, 100.0), y=(5.0, 5.0, *wild, 5.0, 5.0), color="#000000")
    dots = PointsDraft(x=x, y=wild, y_err=(5.0,) * len(x), size=8.0, color="#000000")
    figure = draw(_figure(MARKED, layers=(ends, dots)))
    painted = _painted(figure)
    box = figure.axes[0].get_window_extent()
    height = painted.shape[0]
    rows = slice(
        int(height - (box.y0 + 0.88 * box.height)), int(height - (box.y0 + 0.12 * box.height))
    )
    assert not painted[rows, int(box.x0) + 4 : int(box.x1)].any()


BOX: Final = RectDraft(
    x0=(0.0, 20.0, 70.0), x1=(20.0, 80.0, 90.0), y0=(0.0,) * 3, y1=(5.0,) * 3, color="#0072b2"
)


def test_what_is_left_of_each_layer_kind() -> None:
    line = LineDraft(
        x=(10.0, 30.0, 40.0, 70.0, 90.0),
        y=(1.0, 2.0, 3.0, 4.0, 5.0),
        label="a",
        scale=2.0,
        transform_label="2 y",
    )
    bars = PointsDraft(
        x=(20.0, 50.0, 80.0), y=(1.0, 2.0, 3.0), x_err=(0.1, 0.2, 0.3), y_err=(1.0, 2.0, 3.0)
    )
    hidden = PointsDraft(x=(30.0, 40.0), y=(1.0, 2.0))
    rules = tuple(
        RuleDraft(orientation=o, value=v)
        for o, v in (("vertical", 50.0), ("vertical", 80.0), ("horizontal", 50.0))
    )
    texts = (TextDraft(x=50.0, y=1.0, text="in"), TextDraft(x=20.0, y=1.0, text="out"))
    band = BandDraft(x=(0.0, 50.0, 100.0), y_low=(0.0,) * 3, y_high=(1.0,) * 3)
    shape = PathDraft(x=(0.0, 50.0), y=(0.0, 1.0))
    layers = (line, bars, hidden, BOX, *rules, *texts, band, shape)
    panel = _figure(MARKED, layers=layers).panels[0]
    left = visible_layers(panel)
    assert [len(pieces) for pieces in left] == [2, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1]
    first, second = left[0]
    assert isinstance(first, Line)
    assert isinstance(second, Line)
    assert (first.x, first.y, first.label) == ((10.0, 30.0), (1.0, 2.0), "a")
    assert (second.x, second.y, second.label) == ((70.0, 90.0), (4.0, 5.0), None)
    assert (first.transform_label, second.transform_label) == ("2 y", None)
    (points,) = left[1]
    assert isinstance(points, Points)
    assert (points.x, points.y) == ((20.0, 80.0), (1.0, 3.0))
    assert (points.x_err, points.y_err) == ((0.1, 0.3), (1.0, 3.0))
    (box,) = left[3]
    assert isinstance(box, Rect)
    assert (box.x0, box.x1) == ((0.0, 70.0), (20.0, 90.0))
    assert all(low < high for low, high in zip(box.y0, box.y1, strict=True))
    whole = _figure(layers=layers).panels[0]
    assert visible_layers(whole) == [[layer] for layer in whole.layers]


def test_a_line_between_two_breaks_is_kept_and_a_y_break_sees_the_drawn_value() -> None:
    two = (AxisBreak(lo=20.0, hi=40.0, mark="slashes"), AxisBreak(lo=60.0, hi=80.0, mark="slashes"))
    line = LineDraft(x=(30.0, 70.0), y=(1.0, 2.0))
    panel = _figure(*two, layers=(line,)).panels[0]
    assert visible_layers(panel) == [[panel.layers[0]]]
    raised = PointsDraft(
        x=(1.0, 2.0), y=(5.0, 50.0), scale=2.0, offset=20.0, transform_label="2 y + 20"
    )
    ((kept,),) = visible_layers(_figure(MARKED, layers=(raised,), on_y=True).panels[0])
    assert isinstance(kept, Points)
    assert kept.x == (2.0,)
    assert kept.transform_label == "2 y + 20"


def test_the_drawing_of_a_broken_axis_is_deterministic_in_every_format() -> None:
    spec = _figure(MARKED)
    assert render(spec, "svg") == render(spec, "svg")
    assert render(spec, "pdf") == render(spec, "pdf")
    assert render(spec, "png").startswith(b"\x89PNG")


def test_the_ticks_of_a_broken_axis_stand_in_its_parts_and_apart() -> None:
    axis = _figure(MARKED).panels[0].x
    assert all(not 20.0 < tick < 80.0 for tick in axis.ticks)
    assert axis.ticks == (0.0, 10.0, 20.0, 90.0, 100.0), "each part rounds its share half up"
    assert any(tick <= 20.0 for tick in axis.ticks)
    assert any(tick >= 80.0 for tick in axis.ticks)
    assert [float(text) for text in axis.tick_labels] == list(axis.ticks)
    figure = draw(_figure(MARKED))
    figure.canvas.draw()
    boxes = [t.get_window_extent() for t in figure.axes[0].get_xticklabels() if t.get_text()]
    assert len(boxes) == len(axis.ticks)
    for before, after in itertools.pairwise(boxes):
        assert before.x1 < after.x0


def test_a_long_line_is_thinned_by_its_place_on_the_page() -> None:
    n = 2 * TRACE_LIMIT
    x = np.linspace(0.0, 100.0, n)
    y = 50.0 + 40.0 * np.sin(40.0 * x)
    cut = AxisBreak(lo=1.0, hi=99.0, mark="slashes")
    layers = (LineDraft(x=tuple(x.tolist()), y=tuple(y.tolist())),)
    (line,) = _figure(cut, layers=layers).panels[0].layers
    (whole,) = _figure(layers=layers).panels[0].layers
    assert isinstance(line, Line)
    assert isinstance(whole, Line)
    assert line.n_source == whole.n_source == n
    seen = np.asarray(line.x)
    before = np.asarray(whole.x)
    kept = int(((seen <= 1.0) | (seen >= 99.0)).sum())
    assert kept == int(((x <= 1.0) | (x >= 99.0)).sum())
    assert kept > 4 * int(((before <= 1.0) | (before >= 99.0)).sum())


@pytest.mark.parametrize("on_y", [False, True], ids=["x", "y"])
def test_the_broken_axis_line_looks_like_the_spine_it_replaces(*, on_y: bool) -> None:
    """Both parts and the slashes lie on the edge of the plot area, in the pen of the spine."""
    name = "y" if on_y else "x"
    ax = draw(_figure(MARKED, on_y=on_y)).axes[0]
    spine = ax.spines["left" if on_y else "bottom"]
    marks = _marks(ax, name)

    assert spine.get_visible() is False
    assert len(marks) == 3
    for line in marks:
        along, across = line.get_ydata(), line.get_xdata()
        if not on_y:
            along, across = across, along
        np.testing.assert_array_equal(np.asarray(across, dtype=float), [0.0, 0.0])
        assert len(np.asarray(along)) == 2
        assert line.get_transform() == ax.transAxes
        assert line.get_color() == spine.get_edgecolor()
        assert line.get_linewidth() == spine.get_linewidth()
        assert line.get_zorder() == spine.get_zorder()
        assert line.get_clip_on() is False
    (slashes,) = [line for line in marks if line.get_marker() != "None"]
    assert slashes.get_markeredgewidth() == spine.get_linewidth()
