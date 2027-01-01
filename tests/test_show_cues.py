"""Every figure tells its traces apart without colour.

The place of a name is judged by the picture: matplotlib gives the extent of each text it drew,
which does not depend on the estimate the builders place the names with.
"""

import itertools
from collections.abc import Sequence
from functools import cache
from typing import Final

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.transforms import Bbox
from tests.oracle.engine_scipy import ScipyEngine
from tests.prep_signals import raw

from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting.joint import fit_joint
from spectrafit.fitting.types import JointFitResult, JointInput, JointRequest
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
)
from spectrafit.modules.rixs_map import MapCut, plane_figure
from spectrafit.prep.base import SignalDocument
from spectrafit.project.conditions import Condition
from spectrafit.reading.detector_map import EMISSION
from spectrafit.show.build import FigureBuildError, build
from spectrafit.show.builders import fit_figure, stacked_figure, waterfall
from spectrafit.show.cues import (
    CLEAR_UP_TO,
    DASHES,
    HEIGHTS,
    MARKERS,
    SeriesName,
    build_named,
    distinct,
    names_at,
    shapes,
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
    RectDraft,
    TextDraft,
)
from spectrafit.show.mpl import draw
from spectrafit.show.palette import PALETTE
from spectrafit.show.spec import (
    AxisBreak,
    AxisScale,
    Band,
    FigureSpec,
    Line,
    Path,
    Points,
    Rect,
    Rule,
    Text,
)
from spectrafit.show.stats import RixsMap, rixs_figure
from spectrafit.show.validate import validate

X: Final = np.linspace(0.0, 20.0, 121)


def _gauss(height: float, center: float, width: float) -> np.ndarray:
    return height * np.exp(-0.5 * ((X - center) / width) ** 2)


def _floats(values: np.ndarray) -> tuple[float, ...]:
    return tuple(float(v) for v in values)


def _signals(count: int, seed: int = 5) -> list[SignalDocument]:
    rng = np.random.default_rng(seed)
    return [
        raw(
            _floats(X),
            _floats(
                5.0 + _gauss(40.0, 4.0 + 12.0 * rng.random(), 1.0) + rng.normal(0.0, 0.8, X.size)
            ),
            axis_unit="eV",
            value_unit="counts",
        )
        for _ in range(count)
    ]


def _model(peaks: int) -> FitModel:
    return FitModel(
        components=(
            ConstantBackground(id="background", c=ParameterSpec(value=5.0)),
            *(
                GaussianPeak(
                    id=f"peak{k}",
                    amplitude=ParameterSpec(value=20.0 + 7.0 * k),
                    center=ParameterSpec(value=20.0 * (k + 1) / (peaks + 1)),
                    sigma=ParameterSpec(value=0.8, min=0.05),
                )
                for k in range(peaks)
            ),
        )
    )


@cache
def _fit(peaks: int) -> FigureSpec:
    model = _model(peaks)
    values = 5.0 + sum(
        (_gauss(20.0 + 7.0 * k, 20.0 * (k + 1) / (peaks + 1), 0.8) for k in range(peaks)),
        np.zeros(X.size),
    )
    noise = np.random.default_rng(peaks).normal(0.0, 1.0, X.size)
    data = FitData(x=_floats(X), y=_floats(values + noise), axis_unit="eV", value_unit="counts")
    engine = ScipyEngine()
    return fit_figure(
        fit_spectrum(FitRequest(model=model, data=data), engine=engine), engine=engine
    )


@cache
def _joint(count: int, *, repeated: bool = False, masked: tuple[int, ...] = ()) -> JointFitResult:
    rng = np.random.default_rng(count)
    spectra = tuple(
        JointInput(
            signal="sha256:" + f"{k:064x}",
            data=FitData(
                x=_floats(X),
                y=_floats(5.0 + _gauss(20.0 + 3.0 * k, 10.0, 0.8) + rng.normal(0.0, 1.0, X.size)),
                masked=masked,
                axis_unit="eV",
                value_unit="counts",
            ),
            conditions=(
                Condition(name="temperature", value=300.0 if repeated else 300.0 + k, unit="K"),
            ),
        )
        for k in range(count)
    )
    return fit_joint(JointRequest(spectra=spectra, model=_model(1)))


def _rixs(cuts: int) -> FigureSpec:
    x, y = np.linspace(-1.0, 6.0, 71), np.linspace(100.0, 106.0, 31)
    z = tuple(
        _floats(
            np.exp(-0.5 * (x / 0.3) ** 2) + 0.6 * np.exp(-0.5 * ((x - (at - 101.0)) / 0.4) ** 2)
        )
        for at in y
    )
    return rixs_figure(
        RixsMap(
            x=_floats(x),
            y=_floats(y),
            z=z,
            x_label="energy transfer",
            x_unit="eV",
            y_label="incident energy",
            y_unit="eV",
            z_label="intensity",
            cuts=_floats(np.linspace(100.4, 105.6, cuts)),
        )
    )


def _texts(spec: FigureSpec, panel: int = 0) -> list[Text]:
    return [layer for layer in spec.panels[panel].layers if isinstance(layer, Text)]


def _lines(spec: FigureSpec, panel: int = 0) -> list[Line]:
    return [layer for layer in spec.panels[panel].layers if isinstance(layer, Line)]


def _rules(spec: FigureSpec) -> list[Rule]:
    return [layer for layer in spec.panels[0].layers if isinstance(layer, Rule)]


def _assert_readable(spec: FigureSpec) -> None:
    """Check in the drawn picture that the names stand free of each other and inside it.

    Args:
        spec (FigureSpec): The figure.
    """
    figure = draw(spec)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    for ax in figure.axes[: len(spec.panels)]:
        boxes = [text.get_window_extent(canvas.get_renderer()) for text in ax.texts]
        for one, other in itertools.combinations(boxes, 2):
            assert Bbox.intersection(one, other) is None
        for box in boxes:
            assert box.x0 >= 0.0
            assert box.y0 >= 0.0
            assert box.x1 <= figure.bbox.x1
            assert box.y1 <= figure.bbox.y1


@pytest.mark.parametrize("count", [1, 2, 3, 4, 6, 7, 8, 19])
def test_a_waterfall_has_a_dash_or_a_name_for_every_trace(count: int) -> None:
    spec = waterfall(_signals(count))
    assert validate(spec).ok
    lines = _lines(spec)
    assert [line.color for line in lines] == [PALETTE[k % 6] for k in range(count)]
    if count <= len(DASHES):
        assert [line.dash for line in lines] == list(DASHES[:count])
        assert _texts(spec) == []
        assert spec.height_mm == NEUTRAL.height_mm
    else:
        assert [text.text for text in _texts(spec)] == [
            f"{line.label}, {line.transform_label}" for line in lines
        ]
        assert [text.color for text in _texts(spec)] == [line.color for line in lines]
        _assert_readable(spec)


@pytest.mark.parametrize("peaks", [0, 1, 2, 5])
def test_a_fit_has_a_dash_or_a_name_for_every_component(peaks: int) -> None:
    spec = _fit(peaks)
    assert validate(spec).ok
    model, *components = _lines(spec)
    assert (model.label, model.dash) == ("model", "solid")
    if peaks == 0:
        assert components == []
    elif peaks == 1:
        assert [line.dash for line in components] == ["dashed", "dotted"]
        assert _texts(spec) == []
    else:
        assert {line.dash for line in components} == {"dashed"}
        assert [text.text for text in _texts(spec)] == [line.label for line in components]
        _assert_readable(spec)


@pytest.mark.parametrize("count", [1, 3, 4, 5, 8])
@pytest.mark.parametrize("offset", [None, 0.0])
def test_stacked_spectra_have_shapes_or_names_in_both_panels(
    count: int, offset: float | None
) -> None:
    spec = stacked_figure(_joint(count), order_by="temperature", offset=offset)
    assert validate(spec).ok
    residuals = [layer for layer in spec.panels[1].layers if isinstance(layer, Points)]
    points = [layer for layer in spec.panels[0].layers if isinstance(layer, Points)]
    assert [layer.marker for layer in points] == [layer.marker for layer in residuals]
    lines = _lines(spec)
    if count <= len(DASHES):
        assert [line.dash for line in lines] == list(DASHES[:count])
    names = [line.label for line in lines] if count > 1 else []
    assert [text.text.split(", ")[0] for text in _texts(spec)] == names
    if count <= len(MARKERS):
        assert [layer.marker for layer in residuals] == list(MARKERS[:count])
        assert _texts(spec, 1) == []
    else:
        assert [text.text for text in _texts(spec, 1)] == names
    _assert_readable(spec)


def test_the_curves_of_stacked_spectra_end_with_their_fitted_points() -> None:
    ends = (0, 1, 2, X.size - 1)
    for line in _lines(stacked_figure(_joint(2, masked=ends))):
        assert line.x == _floats(X[3:-1])


def test_two_spectra_at_one_condition_get_two_names() -> None:
    spec = stacked_figure(_joint(4, repeated=True), order_by="temperature")
    names = ["300 K", "300 K (2)", "300 K (3)", "300 K (4)"]
    assert [line.label for line in _lines(spec)] == names
    assert validate(spec).ok


@pytest.mark.parametrize("cuts", [1, 3, 4, 7])
def test_the_cuts_of_a_map_have_a_dash_or_a_name(cuts: int) -> None:
    spec = _rixs(cuts)
    assert validate(spec).ok
    lines, rules = _lines(spec, 1), _rules(spec)
    assert [rule.color for rule in rules] == [line.color for line in lines]
    if cuts <= len(DASHES):
        assert [rule.dash for rule in rules] == [line.dash for line in lines]
        assert [line.dash for line in lines] == list(DASHES[:cuts])
        assert _texts(spec, 1) == []
    else:
        assert {rule.dash for rule in rules} == {"dashed"}
        assert [text.text for text in _texts(spec, 1)] == [line.label for line in lines]
        _assert_readable(spec)


def test_the_cuts_of_a_plane_have_a_dash_or_a_name_in_each_panel() -> None:
    from tests.test_rixs_module import three_features  # noqa: PLC0415  # a heavy test module

    plane = three_features(np.random.default_rng(3))
    few = tuple(MapCut(held="incident_energy", at=at) for at in (5063.0, 5068.0, 5071.0))
    many = tuple(MapCut(held=EMISSION, at=at) for at in (5054.0, 5058.0, 5060.0, 5063.0))
    spec = plane_figure(plane, (*few, *many))
    assert validate(spec).ok
    assert [line.dash for line in _lines(spec, 1)] == list(DASHES)
    assert _texts(spec, 1) == []
    assert {line.dash for line in _lines(spec, 2)} == {"solid"}
    assert [text.text for text in _texts(spec, 2)] == [line.label for line in _lines(spec, 2)]
    across = [rule.dash for rule in _rules(spec) if rule.orientation == "vertical"]
    assert list(dict.fromkeys(across)) == list(DASHES)
    assert {rule.dash for rule in _rules(spec) if rule.orientation == "horizontal"} == {"dashed"}
    _assert_readable(spec)


def _draft(*layers: LayerDraft, height: float | None = None, log: bool = False) -> FigureDraft:
    scale: AxisScale = "log" if log else "linear"
    panel = PanelDraft(
        x=AxisDraft(label="energy", unit="eV"),
        y=AxisDraft(label="intensity", unit="counts", scale=scale),
        layers=layers,
    )
    return FigureDraft(panels=(panel,), height_mm=height, description="names")


def _steps(count: int, *, log: bool = False) -> tuple[LineDraft, ...]:
    return tuple(
        LineDraft(
            x=(0.0, 1.0, 2.0),
            y=(10.0**k,) * 3 if log else (float(k),) * 3,
            label=f"s{k}",
            color=PALETTE[k % 6],
        )
        for k in range(count)
    )


def _named(count: int) -> dict[int, tuple[SeriesName, ...]]:
    return {0: tuple(SeriesName(layers=(k,), name=f"s{k}") for k in range(count))}


@settings(max_examples=25, deadline=None)
@given(count=st.integers(4, 12), seed=st.integers(0, 10_000), scale=st.floats(1e-6, 1e6))
def test_names_change_no_value_limit_tick_or_unit(count: int, seed: int, scale: float) -> None:
    rng = np.random.default_rng(seed)
    layers = tuple(
        LineDraft(x=_floats(X), y=_floats(scale * (k + rng.random(X.size))), color=PALETTE[k % 6])
        for k in range(count)
    )
    draft = _draft(*layers)
    plain, named = build(draft), build_named(draft, _named(count))
    (before,), (after,) = plain.panels, named.panels
    assert (after.x, after.y) == (before.x, before.y)
    assert after.layers[:count] == before.layers
    assert [layer.kind for layer in after.layers[count:]] == ["text"] * count
    assert validate(named).ok
    same = named.model_copy(update={"panels": plain.panels, "height_mm": plain.height_mm})
    assert same == plain
    assert named.height_mm / plain.height_mm in HEIGHTS


def test_a_figure_without_names_is_the_one_of_build() -> None:
    draft = _draft(*_steps(2))
    assert build_named(draft, {}) == build_named(draft, {0: ()}) == build(draft)


def test_names_stand_before_the_layers_behind_the_last_named_one() -> None:
    draft = _draft(*_steps(3))
    names = {0: (SeriesName(layers=(1,), name="b"), SeriesName(layers=(0,), name="a"))}
    kinds = [layer.kind for layer in build_named(draft, names).panels[0].layers]
    assert kinds == ["line", "line", "text", "text", "line"]
    assert [text.text for text in _texts(build_named(draft, names))] == ["b", "a"]


def test_a_crowded_figure_grows_and_a_hopeless_one_is_refused() -> None:
    assert build_named(_draft(*_steps(4)), _named(4)).height_mm == NEUTRAL.height_mm
    grown = waterfall(_signals(60))
    assert CLEAR_UP_TO * NEUTRAL.height_mm < grown.height_mm < HEIGHTS[-1] * NEUTRAL.height_mm
    assert validate(grown).ok
    _assert_readable(grown)
    with pytest.raises(FigureBuildError, match=r"no free place in panel 0 for the name") as caught:
        build_named(_draft(*(_steps(1) * 400)), _named(400))
    assert "draw fewer traces" in caught.value.next_step


def test_a_name_wider_than_the_panel_is_refused() -> None:
    names = {0: (SeriesName(layers=(0,), name="w" * 400),)}
    with pytest.raises(FigureBuildError, match="no free place"):
        build_named(_draft(*_steps(1)), names)


def test_the_height_grows_only_so_far_to_keep_names_clear() -> None:
    crossing = tuple(
        LineDraft(x=_floats(X), y=_floats(np.sin(X * (3.0 + k))), color=PALETTE[k])
        for k in range(5)
    )
    spec = build_named(_draft(*crossing), _named(5))
    assert spec.height_mm <= CLEAR_UP_TO * NEUTRAL.height_mm


@pytest.mark.parametrize("log", [False, True])
def test_names_stand_right_above_their_traces(*, log: bool) -> None:
    """The highest trace has no room above it, so its name stands right below."""
    spec = build_named(_draft(*_steps(5, log=log), log=log), _named(5))
    axis = spec.panels[0].y
    for text, line in zip(_texts(spec), _lines(spec), strict=True):
        values = np.array([axis.lo, axis.hi, line.y[0], text.y])
        low, high, at, base = np.log10(values) if log else values
        above = (base - at) / (high - low)
        assert (-0.12 < above < 0.0) if line.label == "s4" else (0.0 < above < 0.1)
        assert names_at(spec, spec.panels[0], line) == {line.label}


@pytest.mark.parametrize(
    ("layer", "found"),
    [
        (LineDraft(x=(0.0, 10.0), y=(0.0, 10.0), color="#0072b2"), True),
        (LineDraft(x=(0.0, 10.0), y=(10.0, 0.0), color="#0072b2"), False),
        (LineDraft(x=(0.0, 10.0), y=(0.0, 10.0), color="#d55e00"), False),
        (LineDraft(x=(0.0, 10.0), y=(0.0, 10.0), color="#d55e00", label="here"), True),
        (PointsDraft(x=(0.0, 8.0), y=(0.0, 8.0), color="#0072b2"), True),
        (PointsDraft(x=(0.0, 8.0), y=(0.0, 3.0), color="#0072b2"), False),
        (PointsDraft(x=(0.0, 8.0), y=(0.0, 3.0), y_err=(0.0, 5.0), color="#0072b2"), True),
        (BandDraft(x=(0.0, 10.0), y_low=(5.0, 5.0), y_high=(10.0, 10.0), color="#0072b2"), True),
        (BandDraft(x=(0.0, 10.0), y_low=(0.0, 0.0), y_high=(3.0, 3.0), color="#0072b2"), False),
        (RectDraft(x0=(5.0,), x1=(10.0,), y0=(5.0,), y1=(10.0,), color="#0072b2"), True),
        (RectDraft(x0=(0.0,), x1=(5.0,), y0=(5.0,), y1=(10.0,), color="#0072b2"), False),
        (PathDraft(x=(0.0, 0.0, 10.0), y=(0.0, 10.0, 10.0), color="#0072b2"), False),
        (PathDraft(x=(0.0, 0.0, 10.0), y=(0.0, 10.0, 10.0), closed=True, color="#0072b2"), True),
    ],
)
def test_a_name_belongs_to_the_trace_it_stands_at(layer: LayerDraft, *, found: bool) -> None:
    corners = LineDraft(x=(0.0, 10.0), y=(-0.5, 10.5), color="#000000", dash="dotted")
    text = TextDraft(x=8.0, y=8.0, text="here", color="#0072b2", anchor="center")
    spec = build(_draft(corners, layer, text))
    drawn = spec.panels[0].layers[1]
    assert isinstance(drawn, Line | Points | Band | Rect | Path)
    assert names_at(spec, spec.panels[0], drawn) == ({"here"} if found else frozenset())


@pytest.mark.parametrize(("anchor", "found"), [("left", False), ("right", True)])
def test_the_anchor_of_a_name_counts(anchor: str, *, found: bool) -> None:
    trace = LineDraft(x=(0.0, 2.0), y=(5.0, 5.0), color="#0072b2")
    wide = LineDraft(x=(0.0, 10.0), y=(0.0, 0.0), color="#000000", dash="dotted")
    text = TextDraft(x=3.5, y=5.0, text="0123456789", color="#0072b2")
    spec = build(_draft(trace, wide, text.model_copy(update={"anchor": anchor})))
    drawn = spec.panels[0].layers[0]
    assert isinstance(drawn, Line)
    assert bool(names_at(spec, spec.panels[0], drawn)) is found


def test_a_name_is_found_on_a_broken_axis() -> None:
    trace = LineDraft(x=(0.0, 1.0, 99.0, 100.0), y=(1.0, 1.0, 5.0, 5.0), color="#0072b2")
    text = TextDraft(x=99.0, y=5.0, text="late", color="#0072b2", anchor="center")
    axis = AxisDraft(label="energy", unit="eV", breaks=(AxisBreak(lo=2, hi=98, mark="slashes"),))
    draft = _draft(trace, text)
    panel = draft.panels[0].model_copy(update={"x": axis})
    spec = build(draft.model_copy(update={"panels": (panel,)}))
    drawn = spec.panels[0].layers[0]
    assert isinstance(drawn, Line)
    assert names_at(spec, spec.panels[0], drawn) == {"late"}


def test_the_legend_leaves_out_what_is_written_at_its_trace() -> None:
    ax = draw(_fit(3)).axes[0]
    legend = ax.get_legend()
    assert legend is not None
    assert sorted(text.get_text() for text in legend.get_texts()) == ["data", "model"]
    assert draw(waterfall(_signals(4))).axes[0].get_legend() is None
    few = draw(waterfall(_signals(3))).axes[0].get_legend()
    assert few is not None
    assert len(few.get_texts()) == 3


def test_a_legend_entry_stays_if_only_a_part_of_a_word_is_written() -> None:
    trace = LineDraft(x=(0.0, 1.0), y=(1.0, 1.0), color="#0072b2", label="low")
    text = TextDraft(x=0.5, y=1.0, text="yellow", color="#0072b2")
    legend = draw(build(_draft(trace, text))).axes[0].get_legend()
    assert legend is not None
    assert [entry.get_text() for entry in legend.get_texts()] == ["low"]


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (0, ()),
        (1, ("solid",)),
        (3, ("solid", "dashed", "dotted")),
        (4, ("solid", "solid", "dashed", "dashed")),
        (7, ("solid", "solid", "dashed", "dashed", "dotted", "dotted", "solid")),
    ],
)
def test_shapes_differ_while_there_are_enough(count: int, expected: Sequence[str]) -> None:
    assert shapes(count, DASHES, 2) == expected


@given(st.lists(st.sampled_from(["a", "b", "a (2)", "a (2) (2)"]), max_size=12))
def test_distinct_names_are_distinct_and_keep_what_is_unique(names: list[str]) -> None:
    made = distinct(names)
    assert len(made) == len(set(made)) == len(names)
    assert all(
        new == old or new.startswith(f"{old} (") for new, old in zip(made, names, strict=True)
    )
    if len(set(names)) == len(names):
        assert list(made) == names


def _two_overlapping_peaks(seed: int) -> FigureSpec:
    """Fit two overlapping peaks on a sloping background of counts and draw the fit.

    Args:
        seed (int): The seed of the counting noise.

    Returns:
        FigureSpec: The fit figure, with the names of its three components.
    """
    x = np.linspace(525.0, 545.0, 401)
    y = 200.0 + 0.5 * (x - 525.0)
    y += 900.0 * np.exp(-0.5 * ((x - 532.0) / 0.8) ** 2)
    y += 500.0 * np.exp(-0.5 * ((x - 533.5) / 1.0) ** 2)
    y = np.random.default_rng(seed).poisson(y).astype(np.float64)
    data = FitData(
        x=_floats(x), y=_floats(y), sigma=_floats(np.sqrt(y)), axis_unit="eV", value_unit="counts"
    )
    model = FitModel(
        components=(
            LinearBackground(
                id="bg", slope=ParameterSpec(value=0.5), intercept=ParameterSpec(value=-60.0)
            ),
            GaussianPeak(
                id="p1",
                amplitude=ParameterSpec(value=900),
                center=ParameterSpec(value=532),
                sigma=ParameterSpec(value=0.8),
            ),
            GaussianPeak(
                id="p2",
                amplitude=ParameterSpec(value=500),
                center=ParameterSpec(value=533.5),
                sigma=ParameterSpec(value=1),
            ),
        )
    )
    return fit_figure(fit_spectrum(FitRequest(model=model, data=data)), x_unit="eV")


def _gap(box: Bbox, path: np.ndarray) -> float:
    """Give the smallest distance between a box and the vertices of a densely sampled curve.

    Returns:
        float: The distance in pixels, 0 where a vertex is inside the box.
    """
    across = np.maximum(0.0, np.maximum(box.x0 - path[:, 0], path[:, 0] - box.x1))
    up = np.maximum(0.0, np.maximum(box.y0 - path[:, 1], path[:, 1] - box.y1))
    return float(np.hypot(across, up).min())


def _dense_path(points: np.ndarray) -> np.ndarray:
    """Sample a polyline finely.

    Returns:
        np.ndarray: One row per sample, x and y.
    """
    steps = np.linspace(0.0, 1.0, 40)[:, None, None]
    return (points[:-1] + steps * np.diff(points, axis=0)).reshape(-1, 2)


def _names_and_curves(seed: int) -> tuple[dict[str, Bbox], dict[str, np.ndarray]]:
    """Draw the two overlapping peaks and read the picture.

    Args:
        seed (int): The seed of the counting noise.

    Returns:
        tuple[dict[str, Bbox], dict[str, np.ndarray]]: The box of each name and the places of
            each curve and of the data, both in pixels.
    """
    spec = _two_overlapping_peaks(seed)
    assert validate(spec).ok
    figure = draw(spec)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    ax = figure.axes[0]
    drawn = spec.panels[0].layers
    curves = {
        str(layer.label): _dense_path(ax.transData.transform(np.column_stack([layer.x, layer.y])))
        for layer in drawn
        if isinstance(layer, Line)
    }
    (data,) = [layer for layer in drawn if isinstance(layer, Points)]
    curves["data"] = ax.transData.transform(np.column_stack([data.x, data.y]))
    boxes = {text.get_text(): text.get_window_extent(canvas.get_renderer()) for text in ax.texts}
    assert set(boxes) == {"bg", "p1", "p2"}
    return boxes, curves


@pytest.mark.parametrize("seed", [0, 1, 3, 4, 8, 12, 20, 36])
def test_the_name_of_a_component_is_nearer_to_its_curve_than_to_any_other(seed: int) -> None:
    """Measured in the drawn picture, in pixels: the text box against every curve and the data."""
    boxes, curves = _names_and_curves(seed)
    for name, box in boxes.items():
        own = _gap(box, curves[name])
        others = {label: _gap(box, path) for label, path in curves.items() if label != name}
        assert own < min(others.values()), (name, own, others)


@pytest.mark.parametrize("seed", [0, 3, 4, 20])
def test_the_name_of_a_peak_stands_by_its_top_where_that_is_free(seed: int) -> None:
    """The second peak has room above it, so its name does not sink to the base line."""
    boxes, curves = _names_and_curves(seed)
    for name in ("p1", "p2"):
        top = curves[name][np.argmax(curves[name][:, 1])]
        assert _gap(boxes[name], top[None, :]) < 2.0 * boxes[name].height, name


@pytest.mark.parametrize("peaks", [12, 13, 14, 15, 18])
def test_evenly_spaced_peaks_on_a_constant_can_be_drawn_with_more_than_twelve_looks(
    peaks: int,
) -> None:
    """Colours and dashes repeat from the thirteenth component on; the names still tell them."""
    x = np.linspace(0.0, 10.0 * (peaks + 1), 401)
    noise = np.random.default_rng(1).normal(0.0, 2.0, x.size)
    centers = 10.0 * np.arange(1, peaks + 1)[:, None]
    y = 50.0 + np.sum(100.0 * np.exp(-0.5 * ((x - centers) / 2.0) ** 2), axis=0) + noise
    model = FitModel(
        components=(
            *(
                GaussianPeak(
                    id=f"p{k + 1}",
                    amplitude=ParameterSpec(value=100.0),
                    center=ParameterSpec(value=10.0 * (k + 1)),
                    sigma=ParameterSpec(value=2.0),
                )
                for k in range(peaks)
            ),
            ConstantBackground(id="bg", c=ParameterSpec(value=50.0)),
        )
    )
    data = FitData(x=_floats(x), y=_floats(y), axis_unit="eV", value_unit="counts")
    fit = fit_spectrum(FitRequest(model=model, data=data))
    assert validate(fit_figure(fit)).blocking == ()
