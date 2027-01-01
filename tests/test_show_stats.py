"""Statistics plots reduced in Python, checked against scipy and matplotlib oracles.

The numbers each builder draws are compared with an open-source oracle at the sibling oracle
tolerance (``rtol=1e-12``, ``atol=1e-15 * max|oracle|``): the Gaussian KDE with scipy's
``gaussian_kde`` (its scalar ``bw_method`` is a factor on the ``ddof=1`` sample standard
deviation), the biased ACF with ``scipy.signal.correlate``, the box statistics with
``matplotlib.cbook.boxplot_stats`` and the dendrogram layout with
``scipy.cluster.hierarchy.dendrogram``. scipy is a test oracle only.
"""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from matplotlib.cbook import boxplot_stats
from pydantic import ValidationError
from scipy import signal as scipy_signal
from scipy.cluster import hierarchy
from scipy.stats import gaussian_kde

from spectrafit.show.build import FigureBuildError
from spectrafit.show.spec import Line, Path, Points, Raster, Rect, Rule, Text
from spectrafit.show.stats import (
    BoxGroup,
    RixsMap,
    acf_figure,
    autocorrelation,
    box_figure,
    box_stats,
    dendrogram_figure,
    dendrogram_layout,
    histogram_figure,
    kde_density,
    rixs_figure,
)


def _close(actual: npt.ArrayLike, oracle: npt.ArrayLike) -> None:
    reference = np.asarray(oracle, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    scale = float(np.max(np.abs(reference))) if reference.size else 0.0
    np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-15 * scale)


@settings(max_examples=30, deadline=None)
@given(
    n=st.integers(min_value=5, max_value=400),
    seed=st.integers(min_value=0, max_value=2**31),
    bandwidth=st.floats(min_value=0.05, max_value=5.0),
)
def test_the_kde_equals_scipys_gaussian_kde_at_the_same_bandwidth(
    n: int, seed: int, bandwidth: float
) -> None:
    values = np.random.default_rng(seed).normal(2.0, 1.5, n)
    at = np.linspace(values.min() - 3.0, values.max() + 3.0, 101)
    oracle = gaussian_kde(values, bw_method=bandwidth / np.std(values, ddof=1))(at)
    _close(kde_density(values, bandwidth, at), oracle)


@settings(max_examples=30, deadline=None)
@given(
    n=st.integers(min_value=3, max_value=500),
    seed=st.integers(min_value=0, max_value=2**31),
)
def test_the_acf_equals_the_lag0_normalised_correlation_of_scipy(n: int, seed: int) -> None:
    values = np.random.default_rng(seed).normal(0.0, 1.0, n)
    max_lag = min(n - 1, 25)
    centred = values - values.mean()
    full = scipy_signal.correlate(centred, centred, mode="full", method="direct")
    oracle = full[n - 1 : n + max_lag] / full[n - 1]
    _close(autocorrelation(values, max_lag), oracle)


@settings(max_examples=30, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=300),
    seed=st.integers(min_value=0, max_value=2**31),
)
def test_box_statistics_equal_matplotlibs_tukey_boxplot_stats(n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    values = np.concatenate([rng.normal(0.0, 1.0, n), rng.normal(0.0, 8.0, n // 10)])
    oracle = boxplot_stats(values, whis=1.5)[0]
    stats = box_stats(values)
    _close(
        (stats.q1, stats.median, stats.q3, stats.whisker_low, stats.whisker_high),
        (oracle["q1"], oracle["med"], oracle["q3"], oracle["whislo"], oracle["whishi"]),
    )
    assert sorted(stats.outliers) == sorted(float(v) for v in oracle["fliers"])


@pytest.mark.parametrize(
    ("top", "whisker_high", "outliers"),
    [(6.0, 6.0, ()), (6.5, 3.0, (6.5,))],
)
def test_a_value_exactly_at_the_whisker_reach_is_inside_and_one_beyond_is_an_outlier(
    top: float, whisker_high: float, outliers: tuple[float, ...]
) -> None:
    # Sorted, q1 = 1 and q3 = 3, so the reach is 3 +- 1.5 * 2: -2 and 6 lie exactly on it.
    values = (-2.0, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0, top)
    stats = box_stats(values)
    oracle = boxplot_stats(np.asarray(values), whis=1.5)[0]
    assert (stats.q1, stats.q3) == (1.0, 3.0)
    assert (stats.whisker_low, stats.whisker_high) == (-2.0, whisker_high)
    assert (oracle["whislo"], oracle["whishi"]) == (-2.0, whisker_high)
    assert tuple(stats.outliers) == outliers


def _links(icoord: npt.ArrayLike, dcoord: npt.ArrayLike) -> list[tuple[float, ...]]:
    return sorted(
        tuple(float(v) for v in (*xs, *ys))
        for xs, ys in zip(np.asarray(icoord), np.asarray(dcoord), strict=True)
    )


@settings(max_examples=30, deadline=None)
@given(
    n=st.integers(min_value=2, max_value=30),
    seed=st.integers(min_value=0, max_value=2**31),
    method=st.sampled_from(["single", "complete", "average", "ward"]),
)
def test_the_dendrogram_layout_equals_scipys(n: int, seed: int, method: str) -> None:
    points = np.random.default_rng(seed).normal(size=(n, 2))
    linkage = hierarchy.linkage(points, method=method)
    oracle = hierarchy.dendrogram(linkage, no_plot=True)
    layout = dendrogram_layout(linkage.tolist())
    assert layout.leaves == tuple(oracle["leaves"])
    # scipy puts leaf i at 5 + 10 i; the layout puts it at i.
    ours = [(*link.x, *link.y) for link in layout.links]
    scaled = (np.asarray(oracle["icoord"]) - 5.0) / 10.0
    assert len(ours) == len(oracle["icoord"])
    for mine, theirs in zip(sorted(ours), _links(scaled, oracle["dcoord"]), strict=True):
        _close(mine, theirs)


@pytest.mark.parametrize(
    ("linkage", "problem"),
    [
        ([], "at least one merge"),
        ([[0.0, 1.0, 1.0]], "four numbers"),
        ([[0.0, 0.5, 1.0, 2.0]], "whole number"),
        ([[0.0, 2.0, 1.0, 2.0]], "not a cluster yet"),
        ([[0.0, 0.0, 1.0, 2.0]], "merged twice"),
        ([[0.0, 1.0, -1.0, 2.0]], "finite and not negative"),
        ([[0.0, 1.0, 2.0, 2.0], [2.0, 3.0, 1.0, 3.0]], "below"),
    ],
)
def test_a_malformed_linkage_is_refused_with_the_reason(
    linkage: list[list[float]], problem: str
) -> None:
    with pytest.raises(FigureBuildError, match=problem):
        dendrogram_layout(linkage)


def test_the_kde_refuses_a_bandwidth_that_is_not_positive() -> None:
    with pytest.raises(FigureBuildError, match="bandwidth"):
        kde_density([1.0, 2.0], 0.0, [1.0])


@pytest.mark.parametrize(("values", "max_lag"), [([1.0, 1.0, 1.0], 1), ([1.0, 2.0], 2)])
def test_the_acf_refuses_constant_values_and_a_lag_beyond_the_data(
    values: list[float], max_lag: int
) -> None:
    with pytest.raises(FigureBuildError):
        autocorrelation(values, max_lag)


def test_box_statistics_refuse_no_values() -> None:
    with pytest.raises(FigureBuildError, match="no values"):
        box_stats([])


def test_the_histogram_figure_is_density_bars_and_the_kde_line() -> None:
    values = np.random.default_rng(1).normal(5.0, 1.0, 200)
    spec = histogram_figure(values, bandwidth=0.3, label="area", unit="counts")
    bars, line = spec.panels[0].layers
    assert isinstance(bars, Rect)
    assert isinstance(line, Line)
    widths = np.asarray(bars.x1) - np.asarray(bars.x0)
    assert float(np.sum(widths * np.asarray(bars.y1))) == pytest.approx(1.0)
    assert line.label == "KDE, bandwidth 0.3 counts"


def test_the_histogram_takes_an_explicit_bin_count() -> None:
    values = np.random.default_rng(2).normal(0.0, 1.0, 50)
    spec = histogram_figure(values, bandwidth=0.5, bins=7)
    bars = spec.panels[0].layers[0]
    assert isinstance(bars, Rect)
    assert len(bars.x0) == 7


def test_the_acf_figure_has_bars_the_zero_line_and_the_white_noise_band() -> None:
    values = np.random.default_rng(3).normal(0.0, 1.0, 100)
    spec = acf_figure(values)
    bars, zero, upper, lower = spec.panels[0].layers
    assert isinstance(bars, Rect)
    assert len(bars.x0) == 11  # lags 0..10 by the residual lens rule min(10, n // 5)
    assert isinstance(zero, Rule)
    assert isinstance(upper, Rule)
    assert isinstance(lower, Rule)
    assert upper.value == pytest.approx(1.96 / 10.0)
    assert lower.value == pytest.approx(-1.96 / 10.0)


def test_the_box_figure_draws_boxes_whiskers_medians_and_outliers() -> None:
    groups = (
        BoxGroup(label="a", values=(1.0, 2.0, 3.0, 4.0, 100.0)),
        BoxGroup(label="b", values=(2.0, 3.0, 4.0, 5.0, 6.0)),
    )
    spec = box_figure(groups, label="width", unit="eV")
    layers = spec.panels[0].layers
    assert isinstance(layers[0], Rect)
    assert sum(isinstance(layer, Path) for layer in layers) == 6
    outliers = [layer for layer in layers if isinstance(layer, Points)]
    assert len(outliers) == 1
    assert list(zip(outliers[0].x, outliers[0].y, strict=True)) == [(0.0, 100.0), (0.0, 100.0)]
    assert [layer.text for layer in layers if isinstance(layer, Text)] == ["a", "b"]


def test_a_box_figure_without_outliers_has_no_points_layer() -> None:
    spec = box_figure((BoxGroup(label="a", values=(1.0, 2.0, 3.0)),))
    assert not any(isinstance(layer, Points) for layer in spec.panels[0].layers)


def test_the_dendrogram_figure_has_one_path_per_merge_and_the_leaf_labels() -> None:
    linkage = hierarchy.linkage(np.random.default_rng(4).normal(size=(5, 2))).tolist()
    spec = dendrogram_figure(linkage, labels=("a", "b", "c", "d", "e"))
    layers = spec.panels[0].layers
    assert sum(isinstance(layer, Path) for layer in layers) == 4
    assert sorted(layer.text for layer in layers if isinstance(layer, Text)) == list("abcde")


def test_the_dendrogram_refuses_labels_of_another_count() -> None:
    linkage = [[0.0, 1.0, 1.0, 2.0]]
    with pytest.raises(FigureBuildError, match="labels"):
        dendrogram_figure(linkage, labels=("a",))


def _rixs(cuts: tuple[float, ...] = (1.0, 2.0)) -> RixsMap:
    x = tuple(float(v) for v in np.linspace(-1.0, 5.0, 13))
    y = tuple(float(v) for v in np.linspace(0.0, 3.0, 7))
    z = tuple(tuple(float(np.exp(-((a - b) ** 2))) for a in x) for b in y)
    return RixsMap(
        x=x,
        y=y,
        z=z,
        x_label="energy transfer",
        x_unit="eV",
        y_label="incident energy",
        y_unit="eV",
        z_label="intensity",
        cuts=cuts,
    )


def test_the_rixs_figure_links_each_cut_rule_to_its_cut_line_by_colour() -> None:
    rixs = _rixs()
    spec = rixs_figure(rixs)
    top, bottom = spec.panels
    rules = [layer for layer in top.layers if isinstance(layer, Rule)]
    lines = [layer for layer in bottom.layers if isinstance(layer, Line)]
    assert [rule.value for rule in rules] == [1.0, 2.0]
    assert [rule.color for rule in rules] == [line.color for line in lines]
    assert lines[0].y == rixs.z[2]  # y = 1.0 is row 2 of 0, 0.5, ..., 3.0
    assert lines[1].y == rixs.z[4]


def test_the_rixs_figure_has_the_incident_energy_on_x_unless_asked() -> None:
    rixs = _rixs()
    top, bottom = rixs_figure(rixs).panels
    old_top, old_bottom = rixs_figure(rixs, incident_axis="y").panels
    assert (top.x.label, top.y.label) == ("incident energy", "energy transfer")
    assert (old_top.x.label, old_top.y.label) == ("energy transfer", "incident energy")
    assert old_bottom == bottom
    picture, old = top.layers[0], old_top.layers[0]
    assert isinstance(picture, Raster)
    assert isinstance(old, Raster)
    assert old.values == rixs.z
    assert picture.values == tuple(zip(*rixs.z, strict=True))
    assert (picture.x0, picture.x1, picture.y0, picture.y1) == (old.y0, old.y1, old.x0, old.x1)
    assert {layer.orientation for layer in top.layers if isinstance(layer, Rule)} == {"vertical"}
    assert {r.orientation for r in old_top.layers if isinstance(r, Rule)} == {"horizontal"}


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"x": (0.0, 1.0, 3.0)}, "evenly spaced"),
        ({"z": ((1.0,),)}, "one row per y"),
        ({"cuts": (9.0,)}, "inside"),
    ],
)
def test_a_malformed_rixs_map_is_refused(
    change: dict[str, tuple[float, ...] | tuple[tuple[float, ...], ...]], problem: str
) -> None:
    fields = _rixs().model_dump() | change
    with pytest.raises(ValidationError, match=problem):
        RixsMap.model_validate(fields)


@pytest.mark.parametrize(
    ("values", "problem"),
    [([], "no values"), ([1.0, float("nan"), float("inf")], "2 of 3 values")],
)
def test_the_histogram_refuses_no_values_and_non_finite_values(
    values: list[float], problem: str
) -> None:
    with pytest.raises(FigureBuildError, match=problem):
        histogram_figure(values, bandwidth=1.0)


@pytest.mark.parametrize(
    "compute",
    [
        lambda: autocorrelation([1.0, float("nan"), 2.0, 3.0], 1),
        lambda: box_stats([1.0, float("nan"), 2.0]),
        lambda: kde_density([1.0, float("inf")], 1.0, [0.0]),
    ],
    ids=["acf", "box", "kde"],
)
def test_a_non_finite_value_is_refused_not_carried_into_the_numbers(
    compute: Callable[[], object],
) -> None:
    with pytest.raises(FigureBuildError, match="not finite"):
        compute()


@pytest.mark.parametrize(
    ("unit", "x_unit", "density_unit"),
    [(None, None, None), ("", "", ""), ("eV", "eV", "1/eV")],
)
def test_the_density_unit_follows_the_value_unit(
    unit: str | None, x_unit: str | None, density_unit: str | None
) -> None:
    panel = histogram_figure([1.0, 2.0, 3.0, 4.0], bandwidth=0.5, unit=unit).panels[0]
    assert (panel.x.unit, panel.y.unit) == (x_unit, density_unit)


def test_an_off_grid_cut_draws_its_rule_at_the_row_it_takes() -> None:
    rixs = _rixs(cuts=(1.4,))  # nearest row is y = 1.5 (row 3); the floor would be y = 1.0
    top, bottom = rixs_figure(rixs).panels
    rule = next(layer for layer in top.layers if isinstance(layer, Rule))
    line = next(layer for layer in bottom.layers if isinstance(layer, Line))
    assert rule.value == 1.5
    assert line.y == rixs.z[3]
    assert line.label == "1.5 eV"


def test_a_histogram_of_one_repeated_value_gets_a_unit_wide_range() -> None:
    spec = histogram_figure([2.0, 2.0, 2.0], bandwidth=0.5)
    bars = spec.panels[0].layers[0]
    assert isinstance(bars, Rect)
    assert (bars.x0[0], bars.x1[-1]) == (1.5, 2.5)


def test_the_box_figure_refuses_no_groups() -> None:
    with pytest.raises(FigureBuildError, match="no groups"):
        box_figure(())
