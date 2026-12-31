"""The plot catalogue matches the renderers; matplotlib refuses graph charts.

The renderer side is found without reading the catalogue: every public function of the
builder modules whose return type is `FigureSpec`, and every member of the `GraphChart` union.
The TypeScript draw table is not part of this comparison.

The Python half of the comparison: each statistics and fit-diagnostic kind builds a FigureSpec
from the eight layer kinds and draws in matplotlib with the spec's layer count, ticks and
limits. matplotlib gives every artist of a layer the layer's position as its z-order, so the
number of distinct z-orders on an Axes is the number of layers it drew.
"""

import inspect
import typing
from collections.abc import Callable
from types import ModuleType

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pydantic import BaseModel
from scipy.cluster import hierarchy
from tests.prep_signals import raw

from spectrafit.assess.lenses.correlation import (
    ParameterEnsemble,
    ensemble_correlation,
    fit_correlation,
)
from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting.joint import fit_joint
from spectrafit.fitting.types import JointInput, JointRequest
from spectrafit.project.uncertainty import Sigma
from spectrafit.show import builders, corner, mpl, stats
from spectrafit.show.builders import SeriesItem
from spectrafit.show.catalogue import CATALOGUE, LAYER_KINDS, PlotKind, mismatches
from spectrafit.show.graph import (
    GRAPH_KINDS,
    Chord,
    EdgeBundling,
    FlowLink,
    GraphChart,
    GraphNode,
    Pack,
    Sankey,
    TreeNode,
)
from spectrafit.show.spec import FigureError, FigureSpec
from spectrafit.show.stats import BoxGroup, RixsMap
from spectrafit.synthetic import scenario

_BUILDER_MODULES: tuple[ModuleType, ...] = (builders, corner, stats)


def _builder_names() -> set[str]:
    names: set[str] = set()
    for module in _BUILDER_MODULES:
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if name.startswith("_") or function.__module__ != module.__name__:
                continue
            if typing.get_type_hints(function).get("return") is FigureSpec:
                names.add(f"{module.__name__}.{name}")
    return names


def _graph_union_members() -> tuple[type[BaseModel], ...]:
    union = typing.get_args(GraphChart.__value__)[0]  # Annotated[union, discriminator]
    members: tuple[object, ...] = typing.get_args(union)
    return tuple(m for m in members if isinstance(m, type) and issubclass(m, BaseModel))


def _graph_kind_names() -> set[str]:
    return {str(member.model_fields["kind"].default) for member in _graph_union_members()}


def test_graph_kinds_lists_exactly_the_members_of_the_graph_chart_union() -> None:
    assert _graph_union_members() == GRAPH_KINDS


@pytest.mark.structural
def test_the_catalogue_and_the_renderers_have_zero_mismatches() -> None:
    assert mismatches(CATALOGUE, _builder_names(), _graph_kind_names()) == ()


@pytest.mark.structural
def test_a_builder_missing_from_the_catalogue_is_a_mismatch() -> None:
    planted = _builder_names() | {"spectrafit.show.stats.violin_figure"}
    found = mismatches(CATALOGUE, planted, _graph_kind_names())
    assert len(found) == 1
    assert "violin_figure" in found[0]


@pytest.mark.structural
def test_a_catalogue_kind_with_no_renderer_is_a_mismatch() -> None:
    without_box = _builder_names() - {"spectrafit.show.stats.box_figure"}
    without_pack = _graph_kind_names() - {"pack"}
    found = mismatches(CATALOGUE, without_box, without_pack)
    assert len(found) == 2
    assert any("box" in line for line in found)
    assert any("pack" in line for line in found)


def test_every_entry_states_purpose_reduction_rules_and_the_graph_kinds_are_typescript_only() -> (
    None
):
    for entry in CATALOGUE:
        assert entry.purpose
        assert entry.reduction
        assert "axis-unit" in entry.rules or entry.typescript_only
    graph = {entry.kind for entry in CATALOGUE if entry.typescript_only}
    assert graph == _graph_kind_names()
    assert all(entry.renderers == ("typescript",) for entry in CATALOGUE if entry.typescript_only)
    assert all(
        entry.renderers == ("matplotlib", "typescript")
        for entry in CATALOGUE
        if not entry.typescript_only
    )


def test_catalogue_kinds_are_unique() -> None:
    kinds = [entry.kind for entry in CATALOGUE]
    assert len(kinds) == len(set(kinds))


def test_an_entry_drawn_by_matplotlib_alone_is_refused() -> None:
    with pytest.raises(ValueError, match="TypeScript only"):
        PlotKind(
            kind="box",
            purpose="spread",
            renderers=("matplotlib",),
            reduction="quartiles",
            builder="spectrafit.show.stats.box_figure",
            layers=("rect",),
            rules=("axis-unit",),
        )


def test_a_graph_entry_with_a_builder_or_layers_is_refused() -> None:
    with pytest.raises(ValueError, match="TypeScript-only"):
        PlotKind(
            kind="sankey",
            purpose="flows",
            renderers=("typescript",),
            reduction="none",
            builder="spectrafit.show.stats.box_figure",
            layers=(),
            rules=(),
        )
    with pytest.raises(ValueError, match="builder"):
        PlotKind(
            kind="box",
            purpose="spread",
            renderers=("matplotlib", "typescript"),
            reduction="quartiles",
            builder=None,
            layers=("rect",),
            rules=("axis-unit",),
        )


def _sankey() -> Sankey:
    return Sankey(
        nodes=(GraphNode(id="raw"), GraphNode(id="fit"), GraphNode(id="report")),
        links=(
            FlowLink(source="raw", target="fit", value=3.0),
            FlowLink(source="fit", target="report", value=2.0),
        ),
        description="data flow",
    )


def _tree() -> TreeNode:
    return TreeNode(
        id="root",
        children=(
            TreeNode(id="a", value=1.0),
            TreeNode(id="g", children=(TreeNode(id="b", value=2.0), TreeNode(id="c", value=3.0))),
        ),
    )


def _graphs() -> tuple[GraphChart, ...]:
    return (
        _sankey(),
        Chord(names=("a", "b"), matrix=((0.0, 1.0), (2.0, 0.0)), description="flows between"),
        EdgeBundling(
            root=_tree(),
            links=(FlowLink(source="a", target="c", value=1.0),),
            description="bundled links",
        ),
        Pack(root=_tree(), description="nested sizes"),
    )


@pytest.mark.parametrize("chart", _graphs(), ids=lambda chart: chart.kind)
def test_matplotlib_refuses_a_graph_chart_naming_its_kind_and_draws_no_figure(
    chart: GraphChart, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[int] = []

    def forbidden(*args: object, **kwargs: object) -> Figure:
        made.append(len(args) + len(kwargs))
        message = "matplotlib made a figure for a graph chart"
        raise AssertionError(message)

    monkeypatch.setattr(mpl, "Figure", forbidden)
    with pytest.raises(FigureError, match=f"'{chart.kind}'"):
        mpl.draw(chart)
    with pytest.raises(FigureError, match=f"'{chart.kind}'"):
        mpl.render(chart, "svg")
    assert made == []


@pytest.mark.parametrize(
    ("make", "problem"),
    [
        (
            lambda: Sankey(
                nodes=(GraphNode(id="a"),),
                links=(FlowLink(source="a", target="b", value=1.0),),
                description="d",
            ),
            "unknown node",
        ),
        (
            lambda: Sankey(nodes=(GraphNode(id="a"), GraphNode(id="a")), links=(), description="d"),
            "twice",
        ),
        (lambda: Chord(names=("a", "b"), matrix=((0.0,),), description="d"), "square"),
        (lambda: Chord(names=("a",), matrix=((-1.0,),), description="d"), "negative"),
        (
            lambda: Pack(
                root=TreeNode(id="r", children=(TreeNode(id="r", value=1.0),)), description="d"
            ),
            "twice",
        ),
        (
            lambda: Pack(root=TreeNode(id="r", children=(TreeNode(id="a"),)), description="d"),
            "value",
        ),
        (
            lambda: EdgeBundling(
                root=_tree(), links=(FlowLink(source="a", target="g", value=1.0),), description="d"
            ),
            "leaf",
        ),
    ],
)
def test_a_malformed_graph_chart_is_refused(make: Callable[[], GraphChart], problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        make()


def _samples() -> dict[str, Callable[[], FigureSpec]]:
    rng = np.random.default_rng(7)
    g1 = scenario("G1", replicate=0)
    signal = raw(g1.axis, g1.values, sigma=g1.sigma, axis_unit="eV", value_unit="counts")
    result = fit_spectrum(
        FitRequest(
            model=g1.spec.model, data=FitData(x=g1.axis, y=g1.values, axis_unit="1", value_unit="1")
        )
    )
    weighted = fit_spectrum(
        FitRequest(
            model=g1.spec.model,
            data=FitData(x=g1.axis, y=g1.values, sigma=g1.sigma, axis_unit="1", value_unit="1"),
        )
    )
    ensemble = ParameterEnsemble(
        source="batch",
        names=("a", "b"),
        labels=tuple(f"m{i}" for i in range(60)),
        samples=tuple(tuple(row) for row in rng.normal(size=(60, 2)).tolist()),
    )
    x = tuple(float(v) for v in np.linspace(0.0, 4.0, 9))
    rixs = RixsMap(
        x=x,
        y=x,
        z=tuple(tuple(float(np.exp(-((a - b) ** 2))) for a in x) for b in x),
        x_label="energy transfer",
        x_unit="eV",
        y_label="incident energy",
        y_unit="eV",
        z_label="intensity",
        cuts=(1.0, 3.0),
    )
    joint = fit_joint(
        JointRequest(
            spectra=tuple(
                JointInput(signal="sha256:" + digit * 64, data=weighted.request.data)
                for digit in "ab"
            ),
            model=g1.spec.model,
        )
    )
    return {
        "signal": lambda: builders.signal_figure(signal),
        "fit": lambda: builders.fit_figure(weighted, x_unit="eV", y_unit="counts"),
        "qq": lambda: builders.qq_figure(result),
        "waterfall": lambda: builders.waterfall([signal, signal]),
        "stacked": lambda: builders.stacked_figure(joint),
        "parameter_series": lambda: builders.parameter_series(
            [
                SeriesItem(
                    label=f"T{k}",
                    condition=float(k),
                    value=float(k),
                    sigma=Sigma(value=0.1, method="engine_covariance"),
                )
                for k in range(3)
            ],
            parameter_label="area",
            condition_label="temperature",
        ),
        "corner": lambda: corner.corner_figure(ensemble, ensemble_correlation(ensemble)),
        "ellipses": lambda: corner.ellipse_figure(fit_correlation(weighted)),
        "histogram": lambda: stats.histogram_figure(rng.normal(size=80), bandwidth=0.4),
        "acf": lambda: stats.acf_figure(rng.normal(size=80)),
        "box": lambda: stats.box_figure((BoxGroup(label="a", values=(1.0, 2.0, 9.0, 3.0)),)),
        "dendrogram": lambda: stats.dendrogram_figure(
            hierarchy.linkage(rng.normal(size=(6, 2))).tolist()
        ),
        "rixs_map": lambda: stats.rixs_figure(rixs),
    }


def _drawn_layers(ax: Axes) -> int:
    artists = [*ax.lines, *ax.collections, *ax.patches, *ax.images, *ax.texts]
    # errorbar lifts its marker line 0.1 above the bars of the same layer
    return len({int(artist.get_zorder()) for artist in artists})


@pytest.mark.parametrize(
    "entry", [entry for entry in CATALOGUE if not entry.typescript_only], ids=lambda e: e.kind
)
def test_each_statistics_kind_draws_in_matplotlib_with_the_specs_layers_ticks_and_limits(
    entry: PlotKind,
) -> None:
    spec = _samples()[entry.kind]()
    fig = mpl.draw(spec)
    for ax, panel in zip(fig.axes, spec.panels, strict=False):
        assert {layer.kind for layer in panel.layers} <= set(entry.layers)
        assert _drawn_layers(ax) == len(panel.layers)
        assert ax.get_xlim() == (panel.x.lo, panel.x.hi)
        assert ax.get_ylim() == (panel.y.lo, panel.y.hi)
        assert tuple(ax.get_xticks()) == panel.x.ticks
        assert tuple(ax.get_yticks()) == panel.y.ticks


def test_every_matplotlib_kind_has_a_sample_and_names_only_the_eight_layer_kinds() -> None:
    drawn = {entry.kind for entry in CATALOGUE if not entry.typescript_only}
    assert drawn == set(_samples())
    for entry in CATALOGUE:
        assert set(entry.layers) <= set(LAYER_KINDS)


def test_a_link_between_declared_nodes_is_taken() -> None:
    nodes = (GraphNode(id="a"), GraphNode(id="b"))
    links = (FlowLink(source="a", target="b", value=1.0),)
    assert Sankey(nodes=nodes, links=links, description="d").links == links
