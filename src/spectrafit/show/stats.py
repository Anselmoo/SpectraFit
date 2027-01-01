"""Statistics plots reduced in Python to the eight layer kinds.

Each builder computes its numbers here and hands a `FigureDraft` to `build`, so matplotlib and
the TypeScript renderer draw the same layers, ticks and limits. Conventions:

- Histogram with KDE: bars normalised to unit area (``count / (n * width)``), the bin rule of
  the corner plot unless a count is given, and a Gaussian kernel density with an explicit
  bandwidth ``h`` in data units, ``f(x) = mean(phi((x - x_i) / h)) / h``; no rule picks ``h``.
- ACF: the biased estimator normalised by lag 0, ``r_k = sum_t d_t d_(t+k) / sum_t d_t^2``
  with ``d = x - mean(x)``, up to the residual lens's lag rule ``max(1, min(10, n // 5))`` unless
  given; the band is ``+-1.96 / sqrt(n)``, the white-noise 95 % band.
- Box: Tukey quartiles by numpy's ``linear`` percentile (type 7); each whisker ends at the
  most extreme value inside ``1.5 IQR`` of its quartile, and values beyond are drawn.
- Dendrogram: a scipy-format linkage matrix (``a, b, height, count`` per merge) laid out in
  numpy, children left then right as scipy draws them, leaf ``i`` of the order at ``x = i``.
- RIXS map: a regular grid with horizontal cuts; each cut is the grid row nearest to it,
  drawn below the map in the colour of its rule on the map, the rule at that row's ``y``. Up to
  three cuts share the dash of their rule too; with more, each cut has its ``y`` written at it.

scipy is a test oracle only and never imported here.
"""

import math
from collections.abc import Sequence
from typing import Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from spectrafit.fitting.autocorrelation import lag_count
from spectrafit.show.build import FigureBuildError, build
from spectrafit.show.corner import bin_count
from spectrafit.show.cues import DASHES, SeriesName, build_named, distinct, shapes
from spectrafit.show.draft import (
    NEUTRAL,
    AxisDraft,
    FigureDraft,
    LayerDraft,
    LineDraft,
    PanelDraft,
    PathDraft,
    PointsDraft,
    RasterDraft,
    RectDraft,
    RuleDraft,
    Target,
    TextDraft,
)
from spectrafit.show.palette import REFERENCE
from spectrafit.show.spec import FigureSpec, Floats, Name
from spectrafit.signal import nearest_index

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

_FROZEN = ConfigDict(frozen=True, extra="forbid")
_KDE_POINTS: Final = 256
_KDE_REACH: Final = 3.0
_WHISKER: Final = 1.5
_WHITE_NOISE_Z: Final = 1.96
_BAR_WIDTH: Final = 0.6
_LINKAGE_COLUMNS: Final = 4
_GRID_RTOL: Final = 1e-9
_LABEL_DROP: Final = 0.05


def _vector(values: npt.ArrayLike) -> Vector:
    """Convert numbers to a flat float64 vector.

    Args:
        values (npt.ArrayLike): The numbers.

    Returns:
        Vector: The values as float64; a flat float64 input comes back without a copy, so
            callers never write into the result.
    """
    return np.asarray(values, dtype=np.float64).ravel()


def _sample(values: npt.ArrayLike, what: str) -> Vector:
    """Convert a sample to a vector, refusing an empty one or one with a non-finite value.

    Args:
        values (npt.ArrayLike): The sample.
        what (str): The plot, for the message.

    Returns:
        Vector: The values as float64.

    Raises:
        FigureBuildError: If there are no values or one is NaN or infinite.
    """
    sample = _vector(values)
    if sample.size == 0:
        problem = f"a {what} of no values"
        raise FigureBuildError(problem, "give at least one value")
    if (bad := int(np.count_nonzero(~np.isfinite(sample)))) > 0:
        problem = f"{bad} of {sample.size} values of the {what} are not finite"
        raise FigureBuildError(problem, "leave masked or non-finite values out before plotting")
    return sample


def _floats(values: Vector) -> tuple[float, ...]:
    """Give a vector as a tuple of Python floats.

    Args:
        values (Vector): The numbers.

    Returns:
        tuple[float, ...]: One float per entry.
    """
    return tuple(float(v) for v in values)


def kde_density(values: npt.ArrayLike, bandwidth: float, at: npt.ArrayLike) -> Vector:
    """Evaluate the Gaussian kernel density estimate of ``values`` at ``at``.

    Args:
        values (npt.ArrayLike): The sample.
        bandwidth (float): The kernel standard deviation ``h``, in data units.
        at (npt.ArrayLike): Where to evaluate it.

    Returns:
        Vector: ``mean(phi((at - x_i) / h)) / h`` at each point.

    Raises:
        FigureBuildError: If the bandwidth is not positive and finite, or the sample is empty
            or holds a non-finite value.
    """
    sample = _sample(values, "KDE")
    if not (math.isfinite(bandwidth) and bandwidth > 0.0):
        problem = f"a KDE needs a positive finite bandwidth, got {bandwidth!r}"
        raise FigureBuildError(problem, "give the bandwidth explicitly, in data units")
    z = (_vector(at)[:, None] - sample[None, :]) / bandwidth
    return np.exp(-0.5 * z * z).sum(axis=1) / (sample.size * bandwidth * math.sqrt(2.0 * math.pi))


def histogram_figure(  # noqa: PLR0913  # labels and units are keywords of one figure
    values: npt.ArrayLike,
    *,
    bandwidth: float,
    bins: int | None = None,
    label: str = "value",
    unit: str | None = None,
    target: Target = NEUTRAL,
) -> FigureSpec:
    """Draw a histogram normalised to unit area with its kernel density estimate.

    Args:
        values (npt.ArrayLike): The sample; at least one value, all finite.
        bandwidth (float): The KDE bandwidth in the unit of the values; explicit, no default.
        bins (int | None): Number of bins; None uses the corner plot's rule.
        label (str): What the values are.
        unit (str | None): Their unit.
        target (Target): Size, type and palette.

    Returns:
        FigureSpec: One panel with a `Rect` of the bars and a `Line` of the density.

    Raises:
        FigureBuildError: If there are no values, one is not finite, or the bandwidth is not
            positive.
    """  # noqa: DOC502  # raised by _sample and kde_density
    sample = _sample(values, "histogram")
    low, high = float(sample.min()), float(sample.max())
    if low == high:
        low, high = low - 0.5, high + 0.5
    counts, edges = np.histogram(sample, bins=bins or bin_count(sample.size), range=(low, high))
    heights = counts / (sample.size * np.diff(edges))
    grid = np.linspace(low - _KDE_REACH * bandwidth, high + _KDE_REACH * bandwidth, _KDE_POINTS)
    density_line = kde_density(sample, bandwidth, grid)
    suffix = "" if unit in (None, "") else f" {unit}"
    # an unstated unit stays unstated; a dimensionless value has a dimensionless density
    density_unit = None if unit is None else (f"1/{unit}" if unit else "")
    panel = PanelDraft(
        x=AxisDraft(label=label, unit=unit),
        y=AxisDraft(label="density", unit=density_unit),
        layers=(
            RectDraft(
                x0=_floats(edges[:-1]),
                x1=_floats(edges[1:]),
                y0=(0.0,) * heights.size,
                y1=_floats(heights),
                alpha=0.6,
            ),
            LineDraft(
                x=_floats(grid),
                y=_floats(density_line),
                label=f"KDE, bandwidth {bandwidth:g}{suffix}",
            ),
        ),
    )
    description = f"Histogram of {sample.size} values of {label} with a Gaussian KDE"
    return build(FigureDraft(panels=(panel,), description=description), target)


def autocorrelation(values: npt.ArrayLike, max_lag: int) -> Vector:
    """Give the biased sample autocorrelation, normalised by lag 0.

    Args:
        values (npt.ArrayLike): The series, e.g. the normalised residuals of a fit.
        max_lag (int): The last lag; at least 1 and below the number of values.

    Returns:
        Vector: ``r_0 = 1, r_1, ..., r_max_lag``.

    Raises:
        FigureBuildError: If the lag is out of range, a value is not finite or the values are
            constant.
    """
    d = _sample(values, "autocorrelation")
    d = d - d.mean()
    if not 1 <= max_lag < d.size:
        problem = f"lag {max_lag} is outside 1 .. {d.size - 1} for {d.size} values"
        raise FigureBuildError(problem, "ask for fewer lags or give more values")
    denominator = float(d @ d)
    if denominator == 0.0:
        problem = "the values are constant, so their autocorrelation is not defined"
        raise FigureBuildError(problem, "check the series; a constant has no correlation")
    return np.array([float(d[: d.size - k] @ d[k:]) / denominator for k in range(max_lag + 1)])


def acf_figure(
    values: npt.ArrayLike, *, max_lag: int | None = None, target: Target = NEUTRAL
) -> FigureSpec:
    """Draw the autocorrelation function of a series with the white-noise band.

    Args:
        values (npt.ArrayLike): The series.
        max_lag (int | None): The last lag; None uses ``max(1, min(10, n // 5))``.
        target (Target): Size, type and palette.

    Returns:
        FigureSpec: One panel: a `Rect` bar per lag, a `Rule` at zero and two dashed `Rule`s at
            ``+-1.96 / sqrt(n)``.

    Raises:
        FigureBuildError: If the lag is out of range or the values are constant.
    """  # noqa: DOC502  # raised by autocorrelation
    n = _vector(values).size
    r = autocorrelation(values, lag_count(n) if max_lag is None else max_lag)
    lags = np.arange(r.size, dtype=np.float64)
    band = _WHITE_NOISE_Z / math.sqrt(n)
    panel = PanelDraft(
        x=AxisDraft(label="lag", unit=""),
        y=AxisDraft(label="autocorrelation", unit=""),
        layers=(
            RectDraft(
                x0=_floats(lags - _BAR_WIDTH / 2),
                x1=_floats(lags + _BAR_WIDTH / 2),
                y0=_floats(np.minimum(r, 0.0)),
                y1=_floats(np.maximum(r, 0.0)),
            ),
            RuleDraft(orientation="horizontal", value=0.0, color=REFERENCE, dash="solid"),
            RuleDraft(
                orientation="horizontal", value=band, color=REFERENCE, label="95 % white noise"
            ),
            RuleDraft(orientation="horizontal", value=-band, color=REFERENCE),
        ),
    )
    description = f"Autocorrelation of {n} values up to lag {r.size - 1}"
    return build(FigureDraft(panels=(panel,), description=description), target)


class BoxStats(BaseModel):
    """The Tukey box statistics of one sample.

    Attributes:
        q1 (float): Lower quartile.
        median (float): Median.
        q3 (float): Upper quartile.
        whisker_low (float): Smallest value at or above ``q1 - 1.5 IQR``.
        whisker_high (float): Largest value at or below ``q3 + 1.5 IQR``.
        outliers (tuple[float, ...]): The values beyond the whiskers, in sample order.
    """

    model_config = _FROZEN

    q1: float
    median: float
    q3: float
    whisker_low: float
    whisker_high: float
    outliers: tuple[float, ...]


def box_stats(values: npt.ArrayLike) -> BoxStats:
    """Compute the Tukey box statistics of a sample.

    Args:
        values (npt.ArrayLike): The sample.

    Returns:
        BoxStats: Quartiles (numpy ``linear``), whiskers at the most extreme values inside
            ``1.5 IQR`` and the outliers.

    Raises:
        FigureBuildError: If there are no values or one is not finite.
    """  # noqa: DOC502  # raised by _sample
    x = _sample(values, "box plot")
    q1, median, q3 = (float(v) for v in np.percentile(x, (25.0, 50.0, 75.0)))
    reach = _WHISKER * (q3 - q1)
    inside = x[(x >= q1 - reach) & (x <= q3 + reach)]
    low = min(float(inside.min()), q1) if inside.size else q1
    high = max(float(inside.max()), q3) if inside.size else q3
    return BoxStats(
        q1=q1,
        median=median,
        q3=q3,
        whisker_low=low,
        whisker_high=high,
        outliers=_floats(x[(x < low) | (x > high)]),
    )


class BoxGroup(BaseModel):
    """One box of a box plot.

    Attributes:
        label (Name): The group, written under its box.
        values (Floats): Its sample; at least one value.
    """

    model_config = _FROZEN

    label: Name
    values: Floats = Field(min_length=1)


def box_figure(
    groups: Sequence[BoxGroup],
    *,
    label: str = "value",
    unit: str | None = None,
    target: Target = NEUTRAL,
) -> FigureSpec:
    """Draw one Tukey box per group, side by side at ``x = 0, 1, ...``.

    Args:
        groups (Sequence[BoxGroup]): The groups, at least one.
        label (str): What the values are.
        unit (str | None): Their unit.
        target (Target): Size, type and palette.

    Returns:
        FigureSpec: One panel: a `Rect` of the boxes, two whisker `Path`s and a median `Path`
            per group, the outliers as one `Points` layer if any (a lone outlier is listed twice
            at the same place, as a `Points` layer holds at least two), and the group names as
            `Text`.

    Raises:
        FigureBuildError: If no group is given.
    """
    if not groups:
        problem = "a box plot of no groups"
        raise FigureBuildError(problem, "give at least one group")
    found = [box_stats(group.values) for group in groups]
    half = _BAR_WIDTH / 2
    centres = range(len(groups))
    layers: list[LayerDraft] = [
        RectDraft(
            x0=tuple(i - half for i in centres),
            x1=tuple(i + half for i in centres),
            y0=tuple(s.q1 for s in found),
            y1=tuple(s.q3 for s in found),
            alpha=0.6,
        )
    ]
    for i, s in zip(centres, found, strict=True):
        layers += [
            PathDraft(x=(i, i), y=(s.whisker_low, s.q1), color=REFERENCE),
            PathDraft(x=(i, i), y=(s.q3, s.whisker_high), color=REFERENCE),
            PathDraft(x=(i - half, i + half), y=(s.median, s.median), color=REFERENCE),
        ]
    outliers = [(float(i), v) for i, s in zip(centres, found, strict=True) for v in s.outliers]
    if outliers:
        x, y = zip(*(outliers * 2 if len(outliers) == 1 else outliers), strict=True)
        layers.append(PointsDraft(x=x, y=y, label="outliers", color=REFERENCE))
    bottom = min(s.whisker_low for s in found)
    layers += [
        TextDraft(x=float(i), y=bottom, text=group.label, anchor="center", color=REFERENCE)
        for i, group in zip(centres, groups, strict=True)
    ]
    panel = PanelDraft(
        x=AxisDraft(label="group", unit=""),
        y=AxisDraft(label=label, unit=unit),
        layers=tuple(layers),
    )
    description = f"Box plot of {label} in {len(groups)} groups"
    return build(FigureDraft(panels=(panel,), description=description), target)


class DendrogramLink(BaseModel):
    """One merge drawn as a bracket: up from each child to the merge height and across.

    Attributes:
        x (tuple[float, float, float, float]): Left child, left child, right child, right child.
        y (tuple[float, float, float, float]): Left child height, merge height twice, right
            child height.
    """

    model_config = _FROZEN

    x: tuple[float, float, float, float]
    y: tuple[float, float, float, float]


class DendrogramLayout(BaseModel):
    """The drawn form of a hierarchical clustering.

    Attributes:
        leaves (tuple[int, ...]): Leaf indices in drawing order; leaf ``leaves[i]`` is at ``x = i``.
        links (tuple[DendrogramLink, ...]): One bracket per merge, in linkage order.
    """

    model_config = _FROZEN

    leaves: tuple[int, ...]
    links: tuple[DendrogramLink, ...]


def _row_problem(
    row: Sequence[float], index: int, heights: list[float], used: set[int]
) -> str | None:
    """Check one merge of a linkage matrix against the merges before it.

    Args:
        row (Sequence[float]): ``a, b, height, count``.
        index (int): Its row number.
        heights (list[float]): The height of every cluster so far, leaves at zero.
        used (set[int]): The clusters already merged.

    Returns:
        str | None: What is wrong with the row, or None.
    """
    if len(row) != _LINKAGE_COLUMNS:
        return f"linkage row {index} must hold four numbers"
    a, b, height = row[0], row[1], row[2]
    if not (a.is_integer() and b.is_integer()):
        return f"linkage row {index}: a cluster is a whole number"
    for child in (int(a), int(b)):
        if not 0 <= child < len(heights):
            return f"row {index}: cluster {child} is not a cluster yet"
        if child in used or a == b:
            return f"row {index}: cluster {child} is merged twice"
    if not (math.isfinite(height) and height >= 0.0):
        return f"row {index}: a height is finite and not negative"
    below = height < max(heights[int(a)], heights[int(b)])
    return f"row {index}: the merge lies below a child merge" if below else None


def _merges(linkage: Sequence[Sequence[float]]) -> list[tuple[int, int, float]]:
    """Check a scipy-format linkage matrix and read its merges.

    Args:
        linkage (Sequence[Sequence[float]]): One row ``a, b, height, count`` per merge.

    Returns:
        list[tuple[int, int, float]]: ``(a, b, height)`` per merge.

    Raises:
        FigureBuildError: If the matrix is not a valid linkage of ``len + 1`` leaves.
    """
    fix = "pass the linkage matrix of scipy.cluster.hierarchy.linkage"
    heights = [0.0] * (len(linkage) + 1)
    used: set[int] = set()
    merges: list[tuple[int, int, float]] = []
    for index, row in enumerate(linkage):
        if (problem := _row_problem(row, index, heights, used)) is not None:
            raise FigureBuildError(problem, fix)
        a, b = int(row[0]), int(row[1])
        used.update((a, b))
        heights.append(row[2])
        merges.append((a, b, row[2]))
    if not merges:
        problem = "a linkage needs at least one merge"
        raise FigureBuildError(problem, fix)
    return merges


def dendrogram_layout(linkage: Sequence[Sequence[float]]) -> DendrogramLayout:
    """Lay out a dendrogram from a scipy-format linkage matrix.

    Args:
        linkage (Sequence[Sequence[float]]): One row ``a, b, height, count`` per merge; the
            ``count`` column is not read.

    Returns:
        DendrogramLayout: The leaf order (children left then right, from the last merge) and
            one bracket per merge.

    Raises:
        FigureBuildError: If the matrix is not a valid linkage.
    """  # noqa: DOC502  # raised by _merges
    merges = _merges(linkage)
    n = len(merges) + 1
    leaves: list[int] = []
    stack = [2 * n - 2]
    while stack:
        node = stack.pop()
        if node < n:
            leaves.append(node)
        else:
            a, b, _ = merges[node - n]
            stack += [b, a]
    x = [0.0] * (2 * n - 1)
    y = [0.0] * (2 * n - 1)
    for position, leaf in enumerate(leaves):
        x[leaf] = float(position)
    links: list[DendrogramLink] = []
    for index, (a, b, height) in enumerate(merges):
        links.append(DendrogramLink(x=(x[a], x[a], x[b], x[b]), y=(y[a], height, height, y[b])))
        x[n + index] = (x[a] + x[b]) / 2.0
        y[n + index] = height
    return DendrogramLayout(leaves=tuple(leaves), links=tuple(links))


def dendrogram_figure(
    linkage: Sequence[Sequence[float]],
    *,
    labels: Sequence[str] | None = None,
    height_label: str = "distance",
    target: Target = NEUTRAL,
) -> FigureSpec:
    """Draw a dendrogram from a precomputed scipy-format linkage matrix.

    Args:
        linkage (Sequence[Sequence[float]]): One row ``a, b, height, count`` per merge.
        labels (Sequence[str] | None): One name per leaf, in leaf index order, written under
            the leaves; None writes none.
        height_label (str): What the merge height is.
        target (Target): Size, type and palette.

    Returns:
        FigureSpec: One panel with one `Path` per merge and a `Text` per leaf name.

    Raises:
        FigureBuildError: If the linkage is invalid or the labels are not one per leaf.
    """
    layout = dendrogram_layout(linkage)
    colour = target.palette[0]
    layers: list[LayerDraft] = [
        PathDraft(x=link.x, y=link.y, color=colour) for link in layout.links
    ]
    if labels is not None:
        if len(labels) != len(layout.leaves):
            problem = f"{len(labels)} labels for {len(layout.leaves)} leaves"
            raise FigureBuildError(problem, "give one label per leaf, in leaf index order")
        drop = -_LABEL_DROP * max(link.y[1] for link in layout.links)
        layers += [
            TextDraft(x=float(i), y=drop, text=labels[leaf], anchor="center", color=REFERENCE)
            for i, leaf in enumerate(layout.leaves)
        ]
    panel = PanelDraft(
        x=AxisDraft(label="leaf", unit=""),
        y=AxisDraft(label=height_label, unit=""),
        layers=tuple(layers),
    )
    description = f"Dendrogram of {len(layout.leaves)} leaves"
    return build(FigureDraft(panels=(panel,), description=description), target)


def _evenly_spaced(values: Floats, name: str) -> None:
    """Require a strictly rising, evenly spaced axis.

    Args:
        values (Floats): The axis.
        name (str): Its field name, for the message.

    Raises:
        ValueError: If it is not.
    """
    steps = np.diff(np.asarray(values))
    if steps.size == 0 or steps.min() <= 0.0 or not np.allclose(steps, steps[0], rtol=_GRID_RTOL):
        message = f"{name} must be strictly rising and evenly spaced, at least two values"
        raise ValueError(message)


class RixsMap(BaseModel):
    """A RIXS map on a regular grid with the incident energies to cut it at.

    Attributes:
        x (Floats): Energy transfer (or emission energy), evenly spaced, rising.
        y (Floats): Incident energy, evenly spaced, rising.
        z (tuple[Floats, ...]): One row per ``y``, one value per ``x``.
        x_label (Name): What ``x`` is.
        x_unit (str): Its unit.
        y_label (Name): What ``y`` is.
        y_unit (str): Its unit.
        z_label (Name): What the intensity is.
        cuts (tuple[FiniteFloat, ...]): Incident energies inside the ``y`` range to cut at.
    """

    model_config = _FROZEN

    x: Floats
    y: Floats
    z: tuple[Floats, ...]
    x_label: Name
    x_unit: str
    y_label: Name
    y_unit: str
    z_label: Name
    cuts: tuple[FiniteFloat, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _regular(self) -> Self:
        _evenly_spaced(self.x, "x")
        _evenly_spaced(self.y, "y")
        if len(self.z) != len(self.y) or any(len(row) != len(self.x) for row in self.z):
            message = "z must hold one row per y value, each with one value per x value"
            raise ValueError(message)
        for cut in self.cuts:
            if not self.y[0] <= cut <= self.y[-1]:
                message = f"cut {cut:g} is not inside the y range {self.y[0]:g} .. {self.y[-1]:g}"
                raise ValueError(message)
        return self


type IncidentAxis = Literal["x", "y"]
"""Which axis of a RIXS picture has the incident energy."""


def rixs_figure(
    rixs: RixsMap, *, incident_axis: IncidentAxis = "x", target: Target = NEUTRAL
) -> FigureSpec:
    """Draw a RIXS map with its cuts: the map above, each cut as a line below in its colour.

    Args:
        rixs (RixsMap): The map and the cut positions.
        incident_axis (IncidentAxis): The axis of the picture that has the incident energy, the
            ``y`` of the map. Only the picture turns, not the map and not the cuts.
        target (Target): Size, type and palette.

    Returns:
        FigureSpec: Two panels: a `Raster` with a `Rule` per cut at its incident energy (vertical,
            or horizontal with the incident energy on the y axis), and a `Line` per cut through
            the grid row nearest to it; the rule and the line's label give that row's ``y``, not
            the asked-for value. Up to three cuts have a dash each, the same for rule and line.
            With more, the rules are dashed, the lines solid, and the label is written at each
            line as a `Text`.
    """
    y = np.asarray(rixs.y)
    dx = (rixs.x[-1] - rixs.x[0]) / (len(rixs.x) - 1)
    dy = (rixs.y[-1] - rixs.y[0]) / (len(rixs.y) - 1)
    colours = [target.palette[k % len(target.palette)] for k in range(len(rixs.cuts))]
    dashes = shapes(len(colours), DASHES, len(target.palette))
    marks = dashes if len(dashes) <= len(DASHES) else ("dashed",) * len(dashes)
    rows = [nearest_index(y, cut, rixs.y_label) for cut in rixs.cuts]
    unit = f" {rixs.y_unit}" if rixs.y_unit else ""
    texts = distinct([f"{rixs.y[row]:g}{unit}" for row in rows])
    upright = incident_axis == "x"
    along = AxisDraft(label=rixs.x_label, unit=rixs.x_unit)
    incident = AxisDraft(label=rixs.y_label, unit=rixs.y_unit)
    x_ends = (rixs.x[0] - dx / 2, rixs.x[-1] + dx / 2)
    y_ends = (rixs.y[0] - dy / 2, rixs.y[-1] + dy / 2)
    (left, right), (low, high) = (y_ends, x_ends) if upright else (x_ends, y_ends)
    held: Literal["vertical", "horizontal"] = "vertical" if upright else "horizontal"
    top = PanelDraft(
        x=incident if upright else along,
        y=along if upright else incident,
        layers=(
            RasterDraft(
                values=tuple(zip(*rixs.z, strict=True)) if upright else rixs.z,
                x0=left,
                x1=right,
                y0=low,
                y1=high,
                label=rixs.z_label,
            ),
            *(
                RuleDraft(orientation=held, value=rixs.y[row], color=colour, dash=mark)
                for row, colour, mark in zip(rows, colours, marks, strict=True)
            ),
        ),
    )
    bottom = PanelDraft(
        x=along,
        y=AxisDraft(label=rixs.z_label, unit=""),
        layers=tuple(
            LineDraft(x=rixs.x, y=rixs.z[row], color=colour, dash=dash, label=text)
            for row, colour, dash, text in zip(rows, colours, dashes, texts, strict=True)
        ),
        row=1,
    )
    description = f"RIXS map of {len(rixs.y)} by {len(rixs.x)} points with {len(rows)} cuts"
    names = [SeriesName(layers=(k,), name=text) for k, text in enumerate(texts)]
    return build_named(
        FigureDraft(panels=(top, bottom), rows=2, row_ratios=(2.0, 1.0), description=description),
        {1: names if len(names) > len(DASHES) else ()},
        target,
        spot="peak",
    )
