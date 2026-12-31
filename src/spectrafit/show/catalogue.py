"""The plot catalogue: every plot kind, who draws it and how Python reduces it.

Each `PlotKind` states its purpose, its renderer(s), the Python-side reduction, the layer kinds
the reduction uses and the validator rules that apply. Statistics and fit-diagnostic kinds are
reduced in Python to the eight layer kinds and drawn by both renderers. The four graph kinds of
`GraphChart` hold data only and no renderer of this version draws them; their entries name the
TypeScript renderer, for which they are meant. `mismatches` compares the catalogue with the builders
and graph kinds that exist, so a kind added on one side only fails.
"""

from collections.abc import Iterable
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from spectrafit.show.spec import Name
from spectrafit.show.validate import RuleId

type Renderer = Literal["matplotlib", "typescript"]
"""A renderer: matplotlib (CLI, files) or the TypeScript plot library (notebook)."""

type LayerKind = Literal["line", "points", "band", "rect", "rule", "raster", "path", "text"]
"""The tag of one of the eight layer kinds."""

LAYER_KINDS: Final[tuple[LayerKind, ...]] = (
    "line",
    "points",
    "band",
    "rect",
    "rule",
    "raster",
    "path",
    "text",
)
"""The eight layer kinds."""

_BOTH: Final[tuple[Renderer, ...]] = ("matplotlib", "typescript")
_TS: Final[tuple[Renderer, ...]] = ("typescript",)


class PlotKind(BaseModel):
    """One entry of the plot catalogue.

    Attributes:
        kind (Name): The plot kind; a graph kind is its `GraphChart` tag.
        purpose (Name): What the plot shows.
        renderers (tuple[Renderer, ...]): Both for a reduced kind; TypeScript only for a graph.
        reduction (Name): What Python computes before a renderer draws.
        builder (str | None): Qualified name of the builder function; None for a graph kind.
        layers (tuple[LayerKind, ...]): The layer kinds its spec may hold; empty for a graph.
        rules (tuple[RuleId, ...]): The validator rules that apply to it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Name
    purpose: Name
    renderers: tuple[Renderer, ...]
    reduction: Name
    builder: str | None
    layers: tuple[LayerKind, ...]
    rules: tuple[RuleId, ...]

    @property
    def typescript_only(self) -> bool:
        """Say whether only the TypeScript renderer draws the kind.

        Returns:
            bool: True for the graph kinds.
        """
        return self.renderers == _TS

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.renderers not in (_BOTH, _TS):
            message = f"{self.kind}: renderers are both, or TypeScript only"
            raise ValueError(message)
        if self.typescript_only and (self.builder is not None or self.layers):
            message = f"{self.kind}: a TypeScript-only kind has no Python builder and no layers"
            raise ValueError(message)
        if not self.typescript_only and (self.builder is None or not self.layers):
            message = f"{self.kind}: a kind both renderers draw needs a builder and its layers"
            raise ValueError(message)
        return self


def _reduced(  # noqa: PLR0913  # one argument per catalogue column
    kind: str,
    purpose: str,
    reduction: str,
    builder: str,
    layers: tuple[LayerKind, ...],
    *,
    rules: tuple[RuleId, ...] = ("axis-unit",),
) -> PlotKind:
    """Build the entry of a kind both renderers draw.

    Args:
        kind (str): The kind.
        purpose (str): What it shows.
        reduction (str): What Python computes.
        builder (str): The builder, ``module.function`` below ``spectrafit.show``.
        layers (tuple[LayerKind, ...]): The layer kinds it uses.
        rules (tuple[RuleId, ...]): The validator rules that apply.

    Returns:
        PlotKind: The entry.
    """
    return PlotKind(
        kind=kind,
        purpose=purpose,
        renderers=_BOTH,
        reduction=reduction,
        builder=f"spectrafit.show.{builder}",
        layers=layers,
        rules=rules,
    )


def _graph(kind: str, purpose: str) -> PlotKind:
    """Build the entry of a graph kind, which no renderer of this version draws.

    Args:
        kind (str): The `GraphChart` tag.
        purpose (str): What it shows.

    Returns:
        PlotKind: The entry.
    """
    return PlotKind(
        kind=kind,
        purpose=purpose,
        renderers=_TS,
        reduction="none: d3 computes the layout from the nodes, links and values",
        builder=None,
        layers=(),
        rules=(),
    )


CATALOGUE: Final[tuple[PlotKind, ...]] = (
    _reduced(
        "signal",
        "a spectrum against its axis",
        "finite runs; M4 decimation above the point budget",
        "builders.signal_figure",
        ("line",),
    ),
    _reduced(
        "fit",
        "data, model and the residual below it",
        "model evaluated at the data; residuals",
        "builders.fit_figure",
        ("line", "points", "rule", "text"),
        rules=("axis-unit", "colour-alone"),
    ),
    _reduced(
        "qq",
        "normality of the standardised residuals",
        "sorted standardised residuals against normal quantiles",
        "builders.qq_figure",
        ("points", "line"),
    ),
    _reduced(
        "waterfall",
        "signals stacked by a stated offset",
        "display offset per trace, stated in the label",
        "builders.waterfall",
        ("line", "text"),
        rules=("axis-unit", "scale-label", "colour-alone"),
    ),
    _reduced(
        "stacked",
        "the spectra of a joint fit over each other with their curves",
        "model evaluated per spectrum; residuals; display offset stated in the label",
        "builders.stacked_figure",
        ("line", "points", "rule", "text"),
        rules=("axis-unit", "scale-label", "colour-alone"),
    ),
    _reduced(
        "parameter_series",
        "one parameter against a condition",
        "items ordered by condition; notes for items without sigma or failed",
        "builders.parameter_series",
        ("points", "text"),
    ),
    _reduced(
        "corner",
        "marginals and pair scatters of an ensemble",
        "histogram bins; Pearson r per pair",
        "corner.corner_figure",
        ("rect", "points", "text"),
    ),
    _reduced(
        "ellipses",
        "1-sigma covariance ellipses of one fit",
        "ellipse outlines from the covariance",
        "corner.ellipse_figure",
        ("path", "text"),
    ),
    _reduced(
        "histogram",
        "a distribution with its kernel density",
        "unit-area bins; Gaussian KDE with an explicit bandwidth",
        "stats.histogram_figure",
        ("rect", "line"),
    ),
    _reduced(
        "acf",
        "autocorrelation of a series, e.g. residuals",
        "biased ACF normalised by lag 0; white-noise band",
        "stats.acf_figure",
        ("rect", "rule"),
    ),
    _reduced(
        "box",
        "spread of several groups",
        "Tukey quartiles, 1.5 IQR whiskers, outliers",
        "stats.box_figure",
        ("rect", "path", "points", "text"),
    ),
    _reduced(
        "dendrogram",
        "a hierarchical clustering",
        "leaf order and merge brackets from a linkage matrix",
        "stats.dendrogram_figure",
        ("path", "text"),
    ),
    _reduced(
        "rixs_map",
        "a RIXS map with its cuts",
        "grid extent; the row nearest each cut",
        "stats.rixs_figure",
        ("raster", "rule", "line", "text"),
        rules=("axis-unit", "colormap", "colour-alone"),
    ),
    _graph("sankey", "flows between nodes"),
    _graph("chord", "flows between groups"),
    _graph("edge_bundling", "links between leaves of a hierarchy"),
    _graph("pack", "a hierarchy sized by its leaves"),
)
"""Every plot kind."""


def mismatches(
    catalogue: Iterable[PlotKind], builders: Iterable[str], graph_kinds: Iterable[str]
) -> tuple[str, ...]:
    """Compare the catalogue with the builders and graph kinds that exist.

    Args:
        catalogue (Iterable[PlotKind]): The entries.
        builders (Iterable[str]): Qualified names of the builder functions that return a
            `FigureSpec`.
        graph_kinds (Iterable[str]): The tags of the `GraphChart` members.

    Returns:
        tuple[str, ...]: One line per mismatch, sorted; empty when both sides agree.
    """
    entries = tuple(catalogue)
    listed_builders = {entry.builder for entry in entries if entry.builder is not None}
    listed_graphs = {entry.kind for entry in entries if entry.typescript_only}
    have_builders, have_graphs = set(builders), set(graph_kinds)
    found = [f"builder {name} is not in the catalogue" for name in have_builders - listed_builders]
    found += [
        f"catalogue builder {name} does not exist" for name in listed_builders - have_builders
    ]
    found += [f"graph kind {kind} is not in the catalogue" for kind in have_graphs - listed_graphs]
    found += [
        f"catalogue graph kind {kind} has no GraphChart member"
        for kind in listed_graphs - have_graphs
    ]
    return tuple(sorted(found))
