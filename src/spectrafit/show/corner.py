"""Corner plot of a parameter ensemble and covariance ellipses of one fit.

Both figures are built from the eight existing layer kinds: a corner plot has
one histogram per parameter on the diagonal (`Rect` bars) and one scatter per pair below it
(`Points`) with the Pearson correlation as `Text`; the ellipse figure has one closed `Path` per
pair of parameters with a sigma and its correlation as `Text`. The numbers come from
`spectrafit.assess.lenses.correlation`; nothing is computed here but bin edges and outlines.
"""

import math
from collections.abc import Mapping
from typing import Final

import numpy as np

from spectrafit.assess.lenses.correlation import (
    EnsembleCorrelation,
    FitCorrelation,
    ParameterEnsemble,
)
from spectrafit.show.build import FigureBuildError, build
from spectrafit.show.draft import (
    NEUTRAL,
    AxisDraft,
    FigureDraft,
    LayerDraft,
    PanelDraft,
    PathDraft,
    PointsDraft,
    RectDraft,
    Target,
    TextDraft,
)
from spectrafit.show.palette import REFERENCE
from spectrafit.show.spec import FigureSpec

_MIN_BINS: Final = 5
_MAX_BINS: Final = 30
_CELL_MM: Final = 30.0


def correlation_text(r: float | None) -> str:
    """Write a correlation for a panel: sign always shown, two decimals.

    Args:
        r (float | None): The correlation, or None where it is not defined.

    Returns:
        str: ``r = +0.83``, ``r = -0.12`` or ``r not defined``.
    """
    return "r not defined" if r is None else f"r = {r:+.2f}"


def bin_count(n: int) -> int:
    """Give the number of histogram bins for ``n`` values: ``ceil(sqrt(n))`` within 5 to 30.

    Args:
        n (int): Number of values.

    Returns:
        int: The bin count.
    """
    return max(_MIN_BINS, min(_MAX_BINS, math.ceil(math.sqrt(n))))


def _axis(name: str, units: Mapping[str, str] | None) -> AxisDraft:
    """Build the axis of one parameter.

    Args:
        name (str): The parameter.
        units (Mapping[str, str] | None): Unit by parameter; None states none.

    Returns:
        AxisDraft: Labelled with the name; the unit when given.
    """
    return AxisDraft(label=name, unit=None if units is None else units.get(name))


def _histogram(values: np.ndarray, *, bimodal: bool) -> tuple[LayerDraft, ...]:
    """Draw the marginal of one parameter as bars, with a note when it is bimodal.

    Args:
        values (np.ndarray): The parameter's values.
        bimodal (bool): Whether the lens flagged the marginal bimodal.

    Returns:
        tuple[LayerDraft, ...]: One `Rect` layer, and a `Text` reading ``bimodal`` if flagged.
    """
    bins = bin_count(values.size)
    low, high = float(values.min()), float(values.max())
    if low == high:
        low, high = low - 0.5, high + 0.5
    counts, edges = np.histogram(values, bins=bins, range=(low, high))
    bars = RectDraft(
        x0=tuple(float(e) for e in edges[:-1]),
        x1=tuple(float(e) for e in edges[1:]),
        y0=(0.0,) * bins,
        y1=tuple(float(c) for c in counts),
        alpha=0.6,
    )
    if not bimodal:
        return (bars,)
    note = TextDraft(x=low, y=float(counts.max()), text="bimodal", color=REFERENCE)
    return (bars, note)


def corner_figure(
    ensemble: ParameterEnsemble,
    lens: EnsembleCorrelation,
    *,
    units: Mapping[str, str] | None = None,
    target: Target = NEUTRAL,
) -> FigureSpec:
    """Draw the corner plot of an ensemble.

    Args:
        ensemble (ParameterEnsemble): The members.
        lens (EnsembleCorrelation): `ensemble_correlation` of the same ensemble.
        units (Mapping[str, str] | None): Unit by parameter; None draws a style warning.
        target (Target): Size, type and palette.

    Returns:
        FigureSpec: A ``k x k`` grid: histograms on the diagonal, scatters with ``r`` below it,
            nothing above it.

    Raises:
        FigureBuildError: If the lens is of another ensemble.
    """
    if lens.names != ensemble.names or lens.n_members != len(ensemble.samples):
        problem = "the correlation lens is not of this ensemble"
        raise FigureBuildError(problem, "pass ensemble_correlation(ensemble) of the same ensemble")
    samples = ensemble.array()
    names = ensemble.names
    panels: list[PanelDraft] = []
    for i, row_name in enumerate(names):
        for j, col_name in enumerate(names[: i + 1]):
            if i == j:
                layers = _histogram(samples[:, i], bimodal=row_name in lens.bimodal)
                y_axis = AxisDraft(label="members", unit="")
            else:
                x, y = samples[:, j], samples[:, i]
                text = TextDraft(
                    x=float(x.min()),
                    y=float(y.max()),
                    text=correlation_text(lens.matrix[i][j]),
                    color=REFERENCE,
                )
                layers = (
                    PointsDraft(x=tuple(map(float, x)), y=tuple(map(float, y)), size=2.0),
                    text,
                )
                y_axis = _axis(row_name, units)
            panels.append(
                PanelDraft(x=_axis(col_name, units), y=y_axis, layers=layers, row=i, col=j)
            )
    size = len(names)
    draft = FigureDraft(
        panels=tuple(panels),
        rows=size,
        cols=size,
        height_mm=_CELL_MM * size,
        description=(
            f"Corner plot of {size} parameters over {len(ensemble.samples)} "
            f"{ensemble.source} members"
        ),
    )
    return build(draft, target)


def ellipse_figure(
    lens: FitCorrelation,
    *,
    units: Mapping[str, str] | None = None,
    target: Target = NEUTRAL,
) -> FigureSpec:
    """Draw the 1-sigma covariance ellipses of one fit, one panel per pair.

    Args:
        lens (FitCorrelation): `fit_correlation` of the fit.
        units (Mapping[str, str] | None): Unit by parameter; None draws a style warning.
        target (Target): Size, type and palette.

    Returns:
        FigureSpec: Panel ``(row j - 1, col i)`` holds the ellipse of parameters ``i < j`` of
            ``lens.names`` as a closed `Path` and its ``r`` as `Text`.

    Raises:
        FigureBuildError: If the fit has no ellipse (no covariance, or fewer than two
            parameters with a sigma); the lens flags say why.
    """
    if not lens.ellipses:
        flags = ", ".join(lens.flags) or "fewer than two parameters with a sigma"
        problem = f"the fit has no covariance ellipse ({flags})"
        raise FigureBuildError(problem, "read the lens flags; refit with free parameters")
    names = lens.names
    panels: list[PanelDraft] = []
    for shape in lens.ellipses:
        i, j = names.index(shape.x_name), names.index(shape.y_name)
        x, y = shape.outline()
        layers: tuple[LayerDraft, ...] = (
            PathDraft(x=x, y=y, closed=True),
            TextDraft(
                x=shape.x_centre,
                y=shape.y_centre,
                text=correlation_text(shape.correlation),
                color=REFERENCE,
                anchor="center",
            ),
        )
        panels.append(
            PanelDraft(
                x=_axis(shape.x_name, units),
                y=_axis(shape.y_name, units),
                layers=layers,
                row=j - 1,
                col=i,
            )
        )
    size = len(names) - 1
    draft = FigureDraft(
        panels=tuple(panels),
        rows=size,
        cols=size,
        height_mm=_CELL_MM * size,
        description=f"Covariance ellipses (1 sigma) of {len(names)} parameters of one fit",
    )
    return build(draft, target)
