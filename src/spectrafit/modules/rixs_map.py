r"""Processing of a RIXS plane: energy transfer, normalisation, cuts and the figure.

A plane is a `SignalMap` with the incident energy as its pixel coordinate and the emission energy
as its axis (`spectrafit.reading.detector_map` reads one). Five functions work on it:

- `energy_transfer_map` puts it on the axis :math:`E_{loss} = E_{in} - E_{out}`, positive where the
  sample took up energy.
- `normalise_map` divides each row by the height or the mean of a line in it.
- `cut_map` takes a spectrum at a fixed incident energy, emission energy or energy transfer. The
  cut is an ordinary `PreparedSignal`, so everything that works on a spectrum works on it. To fit
  a row over the energy transfer take it with ``over_transfer`` from the plane over the emission
  energy: a row of a regridded plane shares noise between points and a fit refuses it.
- `cut_path` takes a spectrum along a straight line or polyline.
- `plane_figure` draws the plane and cuts through it.

**Regridding.** A value :math:`y_j` is read as the height over the cell of its point, which reaches
half way to both neighbours. The loss axis differs from row to row, so the cells of a row are laid
over one common grid and each target cell :math:`k` of width :math:`W` gets its share

.. math:: z_k = \frac{1}{W} \sum_j L_{jk}\, y_j, \qquad
          \sigma_k^2 = \frac{1}{W^2} \sum_j L_{jk}^2 \sigma_j^2,

with :math:`L_{jk}` the length both cells have in common. Then :math:`\sum_k W z_k` equals
:math:`\sum_j w_j y_j` exactly, apart from rounding. The centre of gravity of a line moves by at
most :math:`W/2`, because every share moves from inside a target cell to its middle. One source cell
may feed two targets, so neighbours share noise and the map says so (``sigma_correlated``). A
target cell that the detector covers only in part, at both ends of a row, keeps its share so that
nothing is lost, but is masked: its height is too low by the uncovered part.

**Paths.** `cut_map` takes measured lines as they are; a slanted line meets no measured points, so
`cut_path` interpolates between the four around each place. With :math:`W_{ki}` the sum of the
bilinear shares of value :math:`i` in sample :math:`k` over the lines of the band,

.. math:: z_k = \frac{\sum_i W_{ki} y_i}{\sum_i W_{ki}}, \qquad
          \sigma_k = \frac{\sqrt{\sum_i W_{ki}^2 \sigma_i^2
              + \sum_r \left(s_r \sum_{i \in r} W_{ki} y_i\right)^2}}{\sum_i W_{ki}}, \qquad
          n_k = \frac{\left(\sum_i W_{ki}\right)^2}{\sum_i W_{ki}^2},

where :math:`s_r` is the ``scale_sigma`` of row :math:`r`, zero for a map without one, and
:math:`n_k` the effective number of samples. The measured values are taken as independent.

A step that derives a document records itself by kind and parameters, as a `Step` of the same kind
and parameters would, and writes the parameters into the metadata of the document
(`spectrafit.modules.map_definition`).
"""

from collections.abc import Sequence
from itertools import pairwise
from typing import Annotated, Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveFloat, model_validator

from spectrafit.modules.map_definition import derived_by
from spectrafit.prep.base import PrepInputError
from spectrafit.project.conditions import Condition, folded_name
from spectrafit.project.hashing import ContentHash, content_hash, stored_id
from spectrafit.project.maps import Flags, MapCoordinate, Plane, SignalMap, masked_rows
from spectrafit.project.metadata import CUT_DEFINITION
from spectrafit.project.tiers import PreparedSignal
from spectrafit.reading.detector_map import EMISSION, INCIDENT
from spectrafit.show.cues import DASHES, SeriesName, build_named, distinct, shapes
from spectrafit.show.draft import (
    NEUTRAL,
    AxisDraft,
    Explicit,
    FigureDraft,
    LineDraft,
    PanelDraft,
    RasterDraft,
    RectDraft,
    RuleDraft,
    Target,
)
from spectrafit.show.spec import FigureSpec, RasterNorm
from spectrafit.show.stats import IncidentAxis
from spectrafit.signal import (
    MAX_GRID_POINTS,
    GridError,
    bracket,
    nearest_index,
    uniform_grid,
    within,
)

type Vector = npt.NDArray[np.float64]
type Held = Literal["incident_energy", "emission_energy", "energy_transfer"]
"""The energy that is constant along a cut."""

TRANSFER: Final = "energy_transfer"
"""Name of the axis of a plane on the energy-transfer axis."""

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")
_CELL_RTOL: Final = 1e-9  # part of a cell below which an overlap or a gap is rounding
_PICTURE_CELLS: Final = 2000  # most picture cells per direction
_MISSING_COLOUR: Final = "#bdbdbd"
_COLOUR_QUANTILES: Final = (0.01, 0.999)  # lines cover little of a plane


class EnergyTransfer(BaseModel):
    """Put a plane on the energy-transfer axis.

    Attributes:
        step (PositiveFloat): Width of a cell of the new axis in its unit. A step near the pixel
            width keeps the resolution; a wide step gives the band means of the plane with an
            exact sigma.
        lo (FiniteFloat | None): Centre of the first cell; None, together with ``hi``, for a
            grid of multiples of ``step`` that covers every row, so that 0 is a centre.
        hi (FiniteFloat | None): The last cell is centred at or below this. Intensity outside the
            given range is left out and reported.
    """

    model_config = _FROZEN

    step: PositiveFloat = Field(allow_inf_nan=False)
    lo: FiniteFloat | None = None
    hi: FiniteFloat | None = None

    @model_validator(mode="after")
    def _both_ends(self) -> Self:
        """Require both ends or none.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If only one end is given.
        """
        if (self.lo is None) != (self.hi is None):
            message = "give lo and hi together, or neither"
            raise ValueError(message)
        return self


class ElasticWindow(BaseModel):
    """The points around the elastic line of each row.

    Attributes:
        kind (Literal['elastic']): Tag of the window union.
        half_width (PositiveFloat): Distance from the elastic line, both ends included.
    """

    model_config = _FROZEN

    kind: Literal["elastic"] = "elastic"
    half_width: PositiveFloat = Field(allow_inf_nan=False)


class AxisWindow(BaseModel):
    """The points between two fixed values of the axis, such as an emission line.

    Attributes:
        kind (Literal['axis']): Tag of the window union.
        lo (FiniteFloat): Lower end, included.
        hi (FiniteFloat): Upper end, included, above ``lo``.
    """

    model_config = _FROZEN

    kind: Literal["axis"] = "axis"
    lo: FiniteFloat
    hi: FiniteFloat

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        """Require ``lo < hi``.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If the ends are not ordered.
        """
        if not self.lo < self.hi:
            message = f"the window needs lo < hi, got {self.lo} and {self.hi}"
            raise ValueError(message)
        return self


type Window = Annotated[ElasticWindow | AxisWindow, Field(discriminator="kind")]
"""Where the line lies that a row is divided by."""


class Normalise(BaseModel):
    """Divide each row of a plane by a line in it.

    Attributes:
        window (Window): Where the line is.
        divisor (Literal['max', 'mean']): The highest value in the window, or the mean of the
            window. The highest of several noisy values is too high on average; the mean is not.
    """

    model_config = _FROZEN

    window: Window
    divisor: Literal["max", "mean"] = "max"


class MapCut(BaseModel):
    """A cut through a plane at one constant energy.

    Attributes:
        held (Held): The energy that is constant. A cut at constant energy transfer needs a plane
            on that axis (`energy_transfer_map`).
        at (FiniteFloat): Its value, inside the plane.
        width (float): Full width of the band that is combined, both ends included; 0 takes the
            one measured line nearest to ``at``.
        combine (Literal['mean', 'sum']): Mean over the lines of the band, or their sum (a partial
            yield). A masked value is left out of a mean, and masks the point of a sum.
        over_transfer (bool): Give one row of a plane over the emission energy as a spectrum over
            the energy transfer. The axis is subtracted from the incident energy, not regridded,
            so the points stay independent and the spectrum can be fitted; a row of a regridded
            plane cannot (its ``sigma_correlated`` is set). Only at constant incident energy and
            with ``width`` 0.
    """

    model_config = _FROZEN

    held: Held
    at: FiniteFloat
    width: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    combine: Literal["mean", "sum"] = "mean"
    over_transfer: bool = False

    @model_validator(mode="after")
    def _one_row(self) -> Self:
        """Require a single row for a change of the axis without regridding.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If ``over_transfer`` is set for another cut than one row.
        """
        if self.over_transfer and (self.held != INCIDENT or self.width > 0.0):
            message = "over_transfer needs held='incident_energy' and width 0"
            raise ValueError(message)
        return self


class PathCut(BaseModel):
    """A cut along a straight line or polyline through a plane.

    The axis of the cut is the length along the path in the energy unit. A cut at the constant
    energy transfer ``L`` is the path from ``(E0, E0 - L)`` to ``(E1, E1 - L)`` of a plane over
    the emission energy. Its axis runs over sqrt(2) times the incident energy, so a width fitted
    on it is sqrt(2) times as large; for a spectrum over the incident energy cut the plane
    `energy_transfer_map` returns with a `MapCut`.

    Attributes:
        vertices (tuple[tuple[FiniteFloat, FiniteFloat], ...]): Two or more corners, each the
            incident energy and the value on the axis of the plane, inside the plane; no two equal
            in a row.
        n_samples (int): Points of the cut, even in path length, the first and the last vertex
            included. Samples closer than the points of the plane share noise; on a diagonal one
            sample per row avoids that.
        width (float): Full width of the band that is averaged, both ends included, perpendicular
            to the path; 0 takes the path alone. On a diagonal the band covers energy transfers
            up to ``width / sqrt(2)`` to either side.
    """

    model_config = _FROZEN

    vertices: tuple[tuple[FiniteFloat, FiniteFloat], ...] = Field(min_length=2)
    n_samples: int = Field(ge=2, le=MAX_GRID_POINTS)
    width: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _no_empty_leg(self) -> Self:
        """Require a length for every leg.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If two equal vertices follow each other.
        """
        if any(first == second for first, second in pairwise(self.vertices)):
            message = "two equal vertices follow each other"
            raise ValueError(message)
        return self


class TransferReport(BaseModel):
    """What the change to the energy-transfer axis did.

    Attributes:
        integral_in (float): Sum over all rows of value times cell width, masked points left out.
        integral_out (float): The same on the new axis, partly covered cells included.
        n_partial (int): Cells that are masked because a row covers them only in part.
        n_empty (int): Cells that no measured value reaches; they have no value.
    """

    model_config = _FROZEN

    integral_in: float
    integral_out: float
    n_partial: int = Field(ge=0)
    n_empty: int = Field(ge=0)


class NormaliseReport(BaseModel):
    """What each row was divided by.

    Attributes:
        divisor (tuple[float, ...]): The divisor of each row, in the old value unit.
        sigma (tuple[float, ...]): Its standard uncertainty; empty if the plane has no sigma.
    """

    model_config = _FROZEN

    divisor: tuple[float, ...]
    sigma: tuple[float, ...] = ()


class CutReport(BaseModel):
    """What a cut combined: whole lines of the plane, or places along a path.

    The sigma of the cut and ``n_per_sample`` take the values of the plane as independent.

    Attributes:
        lines (tuple[float, ...]): The measured values of the held energy, rising; empty for a
            path.
        path (tuple[tuple[float, float], ...]): Where each point of a path cut lies: incident
            energy and value on the axis of the plane. Empty for a cut of whole lines.
        n_per_sample (tuple[float, ...]): Effective number of values behind each point of the cut,
            the square of the summed weights over the sum of their squares; 0 at a masked point.
            Whole lines have weight 1, so there it is their number.
        scale_sigma (float | None): For a cut at constant incident energy the relative uncertainty
            of the factor all its points share, the largest of the combined rows. It is not in
            the sigma of the points. None if there is none, and for other cuts, whose sigma
            contains it.
    """

    model_config = _FROZEN

    lines: tuple[float, ...] = ()
    path: tuple[tuple[float, float], ...] = ()
    n_per_sample: tuple[float, ...]
    scale_sigma: float | None = None

    @model_validator(mode="after")
    def _one_kind(self) -> Self:
        """Require either lines or a path.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If both or neither are given.
        """
        if bool(self.lines) == bool(self.path):
            message = "a cut combines either lines or places along a path"
            raise ValueError(message)
        return self


class TransferMap(BaseModel):
    """A plane on the energy-transfer axis, not stored.

    Attributes:
        content_id (ContentHash): The id the map gets when it is stored.
        map (SignalMap): The plane.
        report (TransferReport): What the change of the axis did.
    """

    model_config = _FROZEN

    content_id: ContentHash
    map: SignalMap
    report: TransferReport


class NormalisedMap(BaseModel):
    """A plane whose rows were divided by a line, not stored.

    Attributes:
        content_id (ContentHash): The id the map gets when it is stored.
        map (SignalMap): The plane.
        report (NormaliseReport): What each row was divided by.
    """

    model_config = _FROZEN

    content_id: ContentHash
    map: SignalMap
    report: NormaliseReport


class CutSignal(BaseModel):
    """A cut through a plane, not stored.

    Attributes:
        content_id (ContentHash): The id the signal gets when it is stored.
        signal (PreparedSignal): The cut. Its parent is the plane; the energy a `MapCut` holds is
            one of its conditions.
        report (CutReport): What was combined.
    """

    model_config = _FROZEN

    content_id: ContentHash
    signal: PreparedSignal
    report: CutReport


def _incident(plane: SignalMap) -> MapCoordinate:
    """Return the incident energies of a plane.

    Args:
        plane (SignalMap): The map.

    Returns:
        MapCoordinate: Its one coordinate.

    Raises:
        PrepInputError: If the map is no RIXS plane.
    """
    first = plane.coordinates[0]
    axes = (EMISSION, TRANSFER)
    if len(plane.coordinates) > 1 or first.name != INCIDENT or plane.axis_name not in axes:
        names = [coordinate.name for coordinate in plane.coordinates]
        problem = f"a map of {names} by {plane.axis_name!r} is no RIXS plane"
        raise PrepInputError(problem, f"pass a map of {INCIDENT!r} by one of {axes}")
    if first.unit != plane.axis_unit:
        problem = f"the incident energy is in {first.unit!r} and the axis in {plane.axis_unit!r}"
        raise PrepInputError(problem, "give both energies in one unit")
    return first


def _cell_edges(axis: Vector) -> Vector:
    """Return the edges of the cells of an axis: half way between points, the ends mirrored.

    Args:
        axis (Vector): Rising points.

    Returns:
        Vector: One edge more than points.
    """
    middle = (axis[1:] + axis[:-1]) / 2.0
    return np.concatenate(
        [[axis[0] - (middle[0] - axis[0])], middle, [axis[-1] + (axis[-1] - middle[-1])]]
    )


def _loss_grid(step: EnergyTransfer, low: float, high: float, n_rows: int) -> Vector:
    """Return the centres of the new axis.

    Args:
        step (EnergyTransfer): Cell width and optional ends.
        low (float): The lowest cell edge of all rows.
        high (float): The highest one.
        n_rows (int): Rows of the plane, each of which gets the grid; the plane may have
            `MAX_GRID_POINTS` points in all.

    Returns:
        Vector: The centres, uniform and rising.

    Raises:
        GridError: If the grid has fewer than two points, or the plane too many.
    """
    most = MAX_GRID_POINTS // n_rows
    if step.lo is not None and step.hi is not None:
        return uniform_grid(step.lo, step.hi, step.step, most)
    first = np.floor(low / step.step + 0.5)
    last = np.ceil(high / step.step - 0.5)
    if last <= first:
        problem = f"a step of {step.step:g} puts every point into one cell"
        raise GridError(problem, f"give a step well below the range {high - low:g}")
    count = uniform_grid(0.0, float(last - first), 1.0, most).size
    return (first + np.arange(count)) * step.step


class _Shares(BaseModel):
    """The common pieces of the cells of one row and the cells of the new axis.

    Attributes:
        length (Vector): Length of each piece.
        source (npt.NDArray[np.int64]): The cell of the row it lies in.
        target (npt.NDArray[np.int64]): The new cell it lies in.
        size (int): Number of new cells.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    length: Vector
    source: npt.NDArray[np.int64]
    target: npt.NDArray[np.int64]
    size: int

    @classmethod
    def between(cls, source: Vector, target: Vector, free: Flags) -> Self:
        """Lay the cells of one row over the new cells.

        Args:
            source (Vector): Rising cell edges of the row.
            target (Vector): Rising edges of the new cells.
            free (Flags): False at the points of the row that must not be used.

        Returns:
            Self: The pieces, each in exactly one cell of either side.
        """
        edges = np.union1d(source, target)
        # every cell edge is an edge of a piece, so counting them gives the cell a piece lies in
        old = np.cumsum(np.isin(edges, source))[:-1] - 1
        new = np.cumsum(np.isin(edges, target))[:-1] - 1
        used = (old >= 0) & (old < free.size) & (new >= 0) & (new < target.size - 1)
        used[used] = free[old[used]]
        return cls(
            length=np.diff(edges)[used],
            source=old[used],
            target=new[used],
            size=target.size - 1,
        )

    def add(self, weights: Vector) -> Vector:
        """Add up a weight per piece in each new cell.

        Args:
            weights (Vector): One weight per piece.

        Returns:
            Vector: One sum per new cell.
        """
        return np.bincount(self.target, weights=weights, minlength=self.size)

    def splits(self, width: float) -> bool:
        """Tell whether a cell of the row feeds more than one new cell.

        Args:
            width (float): Width of a new cell; a piece far below it is rounding.

        Returns:
            bool: True if two new cells share noise.
        """
        real = self.source[self.length > _CELL_RTOL * width]
        return np.unique(real).size < real.size


def _nothing_covered(plane: SignalMap, edges: Vector, target: Vector) -> tuple[str, str]:
    """Say why a new axis gets no value from a plane.

    Args:
        plane (SignalMap): The plane over the emission energy.
        edges (Vector): Its rising cell edges.
        target (Vector): The rising cell edges of the new axis, at least three.

    Returns:
        tuple[str, str]: The problem and the next step. Either the points in the range are masked,
            or the plane has none there. The problem then names the gap between two rows that the
            range lies in, or for a range beside the plane what the plane covers.
    """
    energies = plane.coordinates[0].values
    lowest, highest = energies - edges[-1], energies - edges[0]
    asked = f"from {(target[0] + target[1]) / 2.0:.7g} to {(target[-2] + target[-1]) / 2.0:.7g}"
    unit = plane.axis_unit
    if ((lowest < target[-1]) & (highest > target[0])).any():
        problem = f"every point of the plane with an energy transfer {asked} {unit} is masked"
        return problem, "choose another range, or check the mask"
    problem = f"no point of the plane has an energy transfer {asked} {unit}; "
    check = "check that both energies are in the unit"
    below, above = highest[highest <= target[0]], lowest[lowest >= target[-1]]
    if below.size and above.size:
        problem += "it lies in a gap between two rows, which runs "
        problem += f"from {below[-1]:.7g} to {above[0]:.7g} {unit}"
        return problem, f"choose lo and hi so that they reach beyond that gap; {check}"
    problem += f"the plane covers {lowest[0]:.7g} to {highest[-1]:.7g} {unit}"
    if (lowest[1:] - highest[:-1] > _CELL_RTOL * (highest[-1] - lowest[0])).any():
        problem += ", with gaps between its rows"
        return problem, f"choose lo and hi inside that range and outside its gaps; {check}"
    return problem, f"choose lo and hi inside that range; {check}"


def energy_transfer_map(plane: SignalMap, step: EnergyTransfer) -> TransferMap:
    """Put a plane on the axis of the energy transfer, incident minus emission energy.

    The integral over the axis is conserved row by row; the module docstring has the rule.

    Args:
        plane (SignalMap): Incident by emission energy.
        step (EnergyTransfer): The new axis.

    Returns:
        TransferMap: The plane on the new axis, rows as before.

    A new axis with fewer than two or too many points is a `GridError`.

    Raises:
        PrepInputError: If the map is no plane over the emission energy, a condition has the
            name of the new axis, or no usable point of the plane lies on the new axis.
    """
    incident = _incident(plane)
    if plane.axis_name != EMISSION:
        problem = "the plane is on the energy-transfer axis already"
        raise PrepInputError(problem, f"pass the plane over {EMISSION!r}")
    if any(folded_name(condition.name) == TRANSFER for condition in plane.conditions):
        problem = f"a condition of the plane has the name of the new axis, {TRANSFER!r}"
        raise PrepInputError(problem, "rename the condition before the axis is changed")
    edges, energies = _cell_edges(plane.axis), incident.values
    centres = _loss_grid(step, energies[0] - edges[-1], energies[-1] - edges[0], energies.size)
    target = np.append(centres - step.step / 2.0, centres[-1] + step.step / 2.0)
    values, sigma = plane.plane()[:, ::-1], plane.sigma_plane()
    free = ~plane.masked_plane()[:, ::-1]
    out = np.zeros((energies.size, centres.size))
    spread, covered = np.zeros_like(out), np.zeros_like(out)
    correlated = plane.sigma_correlated
    for row, energy in enumerate(energies.tolist()):
        shares = _Shares.between((energy - edges)[::-1], target, free[row])
        out[row] = shares.add(shares.length * values[row][shares.source]) / step.step
        covered[row] = shares.add(shares.length) / step.step
        if sigma is not None:
            noise = shares.length * sigma[row, ::-1][shares.source]
            spread[row] = np.sqrt(shares.add(noise**2)) / step.step
            correlated = correlated or shares.splits(step.step)
    empty, partial = covered == 0.0, covered < 1.0 - _CELL_RTOL
    if empty.all():
        raise PrepInputError(*_nothing_covered(plane, edges, target))
    out[empty], spread[empty] = np.nan, np.nan
    by = derived_by("rixs_energy_transfer", step, plane.metadata.without_declared_noise())
    derived = SignalMap(
        parents=(stored_id(plane),),
        operation=by.operation,
        coordinates=plane.coordinates,
        axis_name=TRANSFER,
        axis=centres,
        axis_unit=plane.axis_unit,
        value_unit=plane.value_unit,
        values=tuple(out),
        sigma=() if sigma is None else tuple(spread),
        masked=masked_rows(partial),
        scale_sigma=plane.scale_sigma,
        sigma_correlated=correlated,
        conditions=plane.conditions,
        metadata=by.metadata,
    )
    report = TransferReport(
        integral_in=float((np.where(free, values, 0.0) * np.diff(edges)[::-1]).sum()),
        integral_out=float(np.nansum(out) * step.step),
        n_partial=int((partial & ~empty).sum()),
        n_empty=int(empty.sum()),
    )
    return TransferMap(content_id=content_hash(derived), map=derived, report=report)


def _window(
    plane: SignalMap, window: ElasticWindow | AxisWindow, energy: float, free: Flags
) -> npt.NDArray[np.int64]:
    """Return the usable points of one row inside the window.

    Args:
        plane (SignalMap): The plane.
        window (ElasticWindow | AxisWindow): The window.
        energy (float): The incident energy of the row.
        free (Flags): False at its masked points.

    Returns:
        npt.NDArray[np.int64]: The indices, at least one.

    Raises:
        PrepInputError: If the window holds no usable point.
    """
    if isinstance(window, AxisWindow):
        lo, hi = window.lo, window.hi
    else:
        centre = energy if plane.axis_name == EMISSION else 0.0
        lo, hi = centre - window.half_width, centre + window.half_width
    inside = np.flatnonzero(within(plane.axis, lo, hi, plane.axis_name) & free)
    if inside.size == 0:
        problem = f"the row at {energy:g} {plane.axis_unit} has no point in [{lo:g}, {hi:g}]"
        raise PrepInputError(problem, "widen the window, or choose one the detector covers")
    return inside


def normalise_map(plane: SignalMap, step: Normalise) -> NormalisedMap:
    """Divide each row of a plane by the height or the mean of a line in it.

    The uncertainty of the divisor is common to all points of a row. It goes into ``scale_sigma``
    of the new plane and not into the sigma of the points; a factor the row had before drops out
    of the ratio, and its uncertainty with it. Where the points share noise
    (``sigma_correlated``) the uncertainty of a mean is too small, so ``max`` is the only divisor
    there.

    Args:
        plane (SignalMap): Incident energy by emission energy or energy transfer.
        step (Normalise): The line and the divisor.

    Returns:
        NormalisedMap: The dimensionless plane and the divisors.

    Raises:
        PrepInputError: If the map is no plane, the window of a row is empty, a divisor is not
            positive, or a mean is asked for where neighbouring points share noise.
    """
    energies = _incident(plane).values
    if step.divisor == "mean" and plane.sigma_correlated:
        problem = "neighbouring points share noise, so the sigma of their mean is not known"
        raise PrepInputError(problem, "normalise the plane before its axis is changed")
    values, sigma, free = plane.plane(), plane.sigma_plane(), ~plane.masked_plane()
    divisors, errors = np.zeros(energies.size), np.zeros(energies.size)
    for row, energy in enumerate(energies.tolist()):
        inside = _window(plane, step.window, energy, free[row])
        if step.divisor == "max":
            inside = inside[[np.argmax(values[row, inside])]]
        divisors[row] = values[row, inside].mean()
        if not divisors[row] > 0.0:
            problem = f"the divisor of the row at {energy:g} is {divisors[row]:g}, not positive"
            raise PrepInputError(problem, "choose a window that holds a line")
        if sigma is not None:
            errors[row] = np.sqrt((sigma[row, inside] ** 2).sum()) / inside.size
    by = derived_by("rixs_normalise", step, plane.metadata.without_declared_noise())
    derived = SignalMap(
        parents=(stored_id(plane),),
        operation=by.operation,
        coordinates=plane.coordinates,
        axis_name=plane.axis_name,
        axis=plane.axis,
        axis_unit=plane.axis_unit,
        value_unit="1",
        values=tuple(values / divisors[:, None]),
        sigma=() if sigma is None else tuple(sigma / divisors[:, None]),
        masked=plane.masked,
        scale_sigma=None if sigma is None else errors / divisors,
        sigma_correlated=plane.sigma_correlated,
        conditions=plane.conditions,
        metadata=by.metadata,
    )
    report = NormaliseReport(
        divisor=tuple(divisors.tolist()), sigma=() if sigma is None else tuple(errors.tolist())
    )
    return NormalisedMap(content_id=content_hash(derived), map=derived, report=report)


class _Lines(BaseModel):
    """The lines of a plane that one cut combines, one row per line.

    Attributes:
        values (Plane): The values.
        variance (Plane | None): Their squared sigma, or None without sigma.
        free (Flags): False at the masked values.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    values: Plane
    variance: Plane | None
    free: Flags

    def combined(self, combine: Literal["mean", "sum"]) -> tuple[Vector, Vector | None, Flags]:
        r"""Combine the lines point by point.

        Args:
            combine (Literal['mean', 'sum']): Mean of the unmasked values, or sum.

        Returns:
            tuple[Vector, Vector | None, Flags]: The values, their sigma
                :math:`\sqrt{\sum \sigma^2}` (over the number of values for a mean), and True
                where a point is masked: no value for a mean, one missing for a sum.
        """
        count = self.free.sum(axis=0)
        masked = count == 0 if combine == "mean" else count < self.free.shape[0]
        divisor = np.where(masked, np.nan, count if combine == "mean" else 1.0)
        values = np.where(self.free, self.values, 0.0).sum(axis=0) / divisor
        if self.variance is None:
            return values, None, masked
        total = np.where(self.free, self.variance, 0.0).sum(axis=0)
        return values, np.sqrt(total) / divisor, masked


def _band(axis: Vector, cut: MapCut) -> npt.NDArray[np.int64]:
    """Return the lines a cut combines.

    Args:
        axis (Vector): The measured values of the held energy, rising.
        cut (MapCut): The cut.

    Returns:
        npt.NDArray[np.int64]: Their indices, at least one.

    A position outside the plane is a `CoordinateError`.

    Raises:
        PrepInputError: If the band lies between two lines.
    """
    nearest = nearest_index(axis, cut.at, cut.held)
    if cut.width == 0.0:
        return np.array([nearest])
    half = cut.width / 2.0
    lines = np.flatnonzero(within(axis, cut.at - half, cut.at + half, cut.held))
    if lines.size == 0:
        problem = f"no line lies within {half:g} of {cut.at:g}; the nearest is {axis[nearest]:g}"
        raise PrepInputError(problem, "widen the band, or set width to 0 for the nearest line")
    return lines


def _take(
    plane: SignalMap, lines: npt.NDArray[np.int64], cut: MapCut
) -> tuple[Vector, Vector | None, Flags]:
    """Take the lines out of the plane and combine them.

    One line is taken as it is: its values and, at constant incident energy, its sigma are those of
    the plane bit for bit, masked points included.

    Args:
        plane (SignalMap): The plane.
        lines (npt.NDArray[np.int64]): The rows, or for another held energy the columns.
        cut (MapCut): The cut.

    Returns:
        tuple[Vector, Vector | None, Flags]: Values, sigma and mask of the cut.
    """
    across = cut.held != INCIDENT
    values, sigma, free = plane.plane(), plane.sigma_plane(), ~plane.masked_plane()
    if across:
        values, free = values.T, free.T
        sigma = None if sigma is None else sigma.T
    values, free = values[lines], free[lines]
    sigma = None if sigma is None else sigma[lines]
    if lines.size == 1:
        out, error, masked = values[0], None if sigma is None else sigma[0], ~free[0]
    else:
        variance = None if sigma is None else sigma**2
        out, error, masked = _Lines(values=values, variance=variance, free=free).combined(
            cut.combine
        )
    if across and error is not None and plane.scale_sigma is not None:
        error = np.hypot(error, out * plane.scale_sigma)
    return out, error, masked


def cut_map(plane: SignalMap, cut: MapCut) -> CutSignal:
    """Cut a plane at one constant energy.

    A cut at constant incident energy is a spectrum over the axis of the plane; any other one is a
    spectrum over the incident energy. Its sigma follows from independent values; the uncertainty
    of a row's divisor is added where the points come from different rows.

    A map declared as raw counts gives a declared cut for one line and for a sum. The mean of
    several lines is no count, so it has no declaration, and its fit gives no warning about low
    counts; fit the sum where the counts are low.

    Args:
        plane (SignalMap): Incident energy by emission energy or energy transfer.
        cut (MapCut): Where, how wide, mean or sum.

    Returns:
        CutSignal: The spectrum and the lines behind it.

    A position outside the plane is a `CoordinateError`.

    Raises:
        PrepInputError: If the map is no plane, it has no axis of the held energy, no line lies
            in the band, a band is asked for along an axis whose points share noise, or
            ``over_transfer`` for a plane that is on that axis already.
    """
    incident = _incident(plane)
    across = cut.held != INCIDENT
    if across and cut.held != plane.axis_name:
        problem = f"the plane has no {cut.held} axis; its axis is {plane.axis_name}"
        step = "cut the plane energy_transfer_map returns, or the one it was made from"
        raise PrepInputError(problem, step)
    held = plane.axis if across else incident.values
    lines = _band(held, cut)
    if across and lines.size > 1 and plane.sigma_correlated:
        problem = "neighbouring points share noise, so the sigma of a band is not known"
        step = "make the band one cell: energy_transfer_map with step equal to the band width"
        raise PrepInputError(problem, step)
    if cut.over_transfer and plane.axis_name != EMISSION:
        problem = "the plane is on the energy-transfer axis already"
        raise PrepInputError(problem, f"cut the plane over {EMISSION!r}, or drop over_transfer")
    values, sigma, masked = _take(plane, lines, cut)
    free = ~plane.masked_plane()
    used = np.where(masked, 0, free[:, lines].sum(axis=1) if across else free[lines].sum(axis=0))
    axis = incident.values if across else plane.axis
    if cut.over_transfer:
        axis = (held[lines[0]] - axis)[::-1]
        values, masked, used = values[::-1], masked[::-1], used[::-1]
        sigma = None if sigma is None else sigma[::-1]
    counts = lines.size == 1 or cut.combine == "sum"
    metadata = plane.metadata if counts else plane.metadata.without_declared_noise()
    by = derived_by("rixs_cut", cut, metadata, CUT_DEFINITION)
    signal = PreparedSignal(
        parents=(stored_id(plane),),
        axis=axis,
        values=values,
        axis_unit=plane.axis_unit,
        value_unit=plane.value_unit,
        operation=by.operation,
        sigma=sigma,
        masked=tuple(np.flatnonzero(masked).tolist()),
        sigma_correlated=plane.sigma_correlated and not across,
        conditions=(
            *plane.conditions,
            Condition(name=cut.held, value=float(held[lines].mean()), unit=plane.axis_unit),
        ),
        metadata=by.metadata,
    )
    scale = plane.scale_sigma
    report = CutReport(
        lines=tuple(held[lines].tolist()),
        n_per_sample=tuple(used.tolist()),
        scale_sigma=None if across or scale is None else float(scale[lines].max()),
    )
    return CutSignal(content_id=content_hash(signal), signal=signal, report=report)


def _sample_path(cut: PathCut, incident: Vector, axis: Vector) -> tuple[Vector, Plane, Plane]:
    """Place the samples of a path and the lines of its band.

    Args:
        cut (PathCut): The path.
        incident (Vector): The incident energies of the plane, rising.
        axis (Vector): The axis of the plane, rising.

    Returns:
        tuple[Vector, Plane, Plane]: The path length at each sample, the place of each sample, and
            the places of all lines of the band, sample by sample. The lines lie no further apart
            than one cell of the plane in either direction.

    Raises:
        GridError: If samples times lines exceed `MAX_GRID_POINTS`.
    """
    corners = np.array(cut.vertices)
    legs = np.diff(corners, axis=0)
    lengths = np.hypot(legs[:, 0], legs[:, 1])
    reached = np.concatenate([[0.0], np.cumsum(lengths)])
    position = np.linspace(0.0, reached[-1], cut.n_samples)
    leg, part = bracket(reached, position, "path length")
    path = corners[leg] + part[:, None] * legs[leg]
    path[part == 1.0] = corners[leg + 1][part == 1.0]  # a + (b - a) can miss b by rounding
    normals = np.column_stack([-legs[:, 1], legs[:, 0]]) / lengths[:, None]
    cell = np.array([np.diff(incident).min(), np.diff(axis).min()])
    cells = cut.width * float((np.abs(normals) / cell).max())
    lines = float(np.ceil(cells * (1.0 - _CELL_RTOL))) + 1.0
    if lines * cut.n_samples > MAX_GRID_POINTS:
        problem = f"{cut.n_samples} samples of {lines:g} lines are over {MAX_GRID_POINTS} places"
        raise GridError(problem, "take fewer samples or a narrower band")
    half = cut.width / 2.0
    offsets = np.linspace(-half, half, int(lines))
    places = path[:, None, :] + offsets[None, :, None] * normals[leg][:, None, :]
    return position, path, places.reshape(-1, 2)


def _cell_parts(axis: Vector, at: Vector, name: str) -> tuple[npt.NDArray[np.intp], Vector]:
    """Find the cell of each place and how far into it the place lies.

    Args:
        axis (Vector): Rising points of the plane.
        at (Vector): The places. One that leaves the axis by rounding counts as its end, one
            further out is a `CoordinateError`.
        name (str): What the axis is, for messages.

    Returns:
        tuple[npt.NDArray[np.intp], Vector]: The point below each place and the part of the step
            to the next one, exactly 0 or 1 where only rounding is missing.
    """
    slack = _CELL_RTOL * np.diff(axis)[[0, -1]]
    inside = np.where((at < axis[0]) & (at >= axis[0] - slack[0]), axis[0], at)
    inside = np.where((at > axis[-1]) & (at <= axis[-1] + slack[1]), axis[-1], inside)
    lower, part = bracket(axis, inside, name)
    return lower, np.where(part < _CELL_RTOL, 0.0, np.where(part > 1.0 - _CELL_RTOL, 1.0, part))


type _Indices = npt.NDArray[np.intp]
type _Weights = tuple[Vector, _Indices, _Indices, _Indices]
"""Weights of the values of a plane in the samples of a path, those above 0: the weight, its sample,
the row and the column of its value. Sorted by sample, row and column; none occurs twice."""


def _path_weights(plane: SignalMap, places: Plane, size: int) -> _Weights:
    """Share each place of a path among the four values around it.

    Args:
        plane (SignalMap): The plane.
        places (Plane): Incident energy and axis value of each place, sample by sample, equally
            many per sample. A place that would use a masked value is left out.
        size (int): Number of samples.

    Returns:
        _Weights: The bilinear shares, summed over the places of a sample.
    """
    below, up = _cell_parts(plane.coordinates[0].values, places[:, 0], INCIDENT)
    left, along = _cell_parts(plane.axis, places[:, 1], plane.axis_name)
    rows = np.stack([below, below, below + 1, below + 1])
    columns = np.stack([left, left + 1, left, left + 1])
    lower, before = 1.0 - up, 1.0 - along
    shares = np.stack([lower * before, lower * along, up * before, up * along])
    used = shares > 0.0
    used &= ~(used & plane.masked_plane()[rows, columns]).any(axis=0)
    samples = np.broadcast_to(np.arange(places.shape[0]) // (places.shape[0] // size), used.shape)
    shape = (size, len(plane.values), plane.axis.size)
    pairs = np.ravel_multi_index((samples[used], rows[used], columns[used]), shape)
    found, entry = np.unique(pairs, return_inverse=True)
    sample, row, column = np.unravel_index(found, shape)
    return np.bincount(entry, weights=shares[used], minlength=found.size), sample, row, column


def _path_sigma(
    plane: SignalMap, weights: _Weights, row_factor: Vector | None, size: int
) -> tuple[Vector, bool]:
    """Propagate the sigma of a plane to the weighted sums along a path.

    Args:
        plane (SignalMap): The plane, with sigma.
        weights (_Weights): The weights.
        row_factor (Vector | None): The relative uncertainty each row shares, or None to leave it
            out.
        size (int): Number of samples.

    Returns:
        tuple[Vector, bool]: The sigma of each sum, not yet divided by the summed weights, and
            True if two samples share noise: a value, or a row whose noise is common to them.

    Raises:
        PrepInputError: If a sample mixes values of one row that share noise.
    """
    weight, sample, row, column = weights
    turns = (np.diff(sample) > 0) | (np.diff(row) > 0)
    starts = np.flatnonzero(np.concatenate([[row.size > 0], turns]))  # of one row in one sample
    if plane.sigma_correlated and starts.size < row.size:
        problem = (
            "neighbouring points share noise, so the sigma of a value between them is not known"
        )
        raise PrepInputError(problem, "cut along a cell centre, or cut the plane before the regrid")
    noise = np.bincount(
        sample, weights=(weight * np.stack(plane.sigma)[row, column]) ** 2, minlength=size
    )
    same_value = np.unique(row * plane.axis.size + column).size < row.size
    same_row = np.unique(row[starts]).size < starts.size
    correlated = same_value or (same_row and plane.sigma_correlated)
    if row_factor is None or row.size == 0:
        return np.sqrt(noise), correlated
    in_row = np.add.reduceat(weight * plane.plane()[row, column], starts)
    common = (in_row * row_factor[row[starts]]) ** 2
    shared = np.bincount(sample[starts], weights=common, minlength=size)
    return np.hypot(np.sqrt(noise), np.sqrt(shared)), correlated or same_row


def cut_path(plane: SignalMap, cut: PathCut) -> CutSignal:
    """Cut a plane along a straight line or polyline, averaged over a band.

    Values between the points of the plane are interpolated bilinearly; the module docstring has
    the formulas. A place next to a masked value is left out of the mean of the band, and a sample
    with no place left is masked. Along one incident energy the uncertainty the row shares is
    reported and not put into the sigma, as `cut_map` does. ``sigma_correlated`` is set if two
    samples share a value or the uncertainty of a row.

    Args:
        plane (SignalMap): Incident energy by emission energy or energy transfer.
        cut (PathCut): The path, the number of samples and the width of the band.

    Returns:
        CutSignal: The spectrum over the path length, and where each point lies.

    A band that leaves the plane is a `CoordinateError`, one of too many places a `GridError`, and
    a map that is no plane, or whose neighbouring points share noise that a sample would mix, a
    `PrepInputError`.
    """
    incident, size = _incident(plane).values, cut.n_samples
    position, path, places = _sample_path(cut, incident, plane.axis)
    weights = _path_weights(plane, places, size)
    weight, sample, row, column = weights
    total = np.bincount(sample, weights=weight, minlength=size)
    masked = total == 0.0
    divisor = np.where(masked, np.nan, total)
    summed = np.bincount(sample, weights=weight * plane.plane()[row, column], minlength=size)
    squares = np.bincount(sample, weights=weight**2, minlength=size)
    one_energy = len({energy for energy, _ in cut.vertices}) == 1
    scale, sigma, correlated = plane.scale_sigma, None, False
    if plane.sigma:
        noise, correlated = _path_sigma(plane, weights, None if one_energy else scale, size)
        sigma = noise / divisor
    metadata = plane.metadata.without_declared_noise()
    by = derived_by("rixs_path_cut", cut, metadata, CUT_DEFINITION)
    signal = PreparedSignal(
        parents=(stored_id(plane),),
        axis=position,
        values=summed / divisor,
        axis_unit=plane.axis_unit,
        value_unit=plane.value_unit,
        operation=by.operation,
        sigma=sigma,
        masked=tuple(np.flatnonzero(masked).tolist()),
        sigma_correlated=correlated,
        conditions=plane.conditions,
        metadata=by.metadata,
    )
    reported = one_energy and scale is not None
    report = CutReport(
        path=tuple((energy, value) for energy, value in path.tolist()),
        n_per_sample=tuple((total**2 / np.where(masked, 1.0, squares)).tolist()),
        scale_sigma=float(scale[row].max(initial=0.0)) if reported else None,
    )
    return CutSignal(content_id=content_hash(signal), signal=signal, report=report)


def _picture_index(axis: Vector) -> tuple[npt.NDArray[np.int64], Vector]:
    """Return an even picture grid over an axis, each picture cell showing the nearest point.

    Args:
        axis (Vector): Rising points.

    Returns:
        tuple[npt.NDArray[np.int64], Vector]: The point each picture cell shows, and the edges of
            the cells.
    """
    wanted = np.ceil((axis[-1] - axis[0]) / np.diff(axis).min() * (1.0 - _CELL_RTOL)) + 1
    count = int(min(wanted, _PICTURE_CELLS))
    centres = np.linspace(axis[0], axis[-1], count)
    shown = np.array([nearest_index(axis, centre) for centre in centres.tolist()])
    return shown, _cell_edges(centres)


def _missing(gaps: Flags, x: Vector, y: Vector) -> tuple[RectDraft, ...]:
    """Return grey rectangles over the picture cells without a usable value.

    Args:
        gaps (Flags): True where a picture cell has none, row by column.
        x (Vector): Column edges.
        y (Vector): Row edges.

    Returns:
        tuple[RectDraft, ...]: One layer with one rectangle per run of cells; none without gaps.
    """
    if not gaps.any():
        return ()
    padded = np.pad(gaps, ((0, 0), (1, 1))).astype(np.int8)
    turns = np.diff(padded, axis=1)
    rows, starts = np.nonzero(turns == 1)
    ends = np.nonzero(turns == -1)[1]
    return (
        RectDraft(
            x0=tuple(x[starts].tolist()),
            x1=tuple(x[ends].tolist()),
            y0=tuple(y[rows].tolist()),
            y1=tuple(y[rows + 1].tolist()),
            color=_MISSING_COLOUR,
        ),
    )


def _raster(
    plane: SignalMap, norm: RasterNorm, incident_axis: IncidentAxis
) -> tuple[RasterDraft | RectDraft, ...]:
    """Draw the values of a plane on an even picture grid.

    Args:
        plane (SignalMap): The plane.
        norm (RasterNorm): The colour scale.
        incident_axis (IncidentAxis): The axis of the picture that has the incident energy.

    Returns:
        tuple[RasterDraft | RectDraft, ...]: The picture, and grey where no usable value is.

    Raises:
        PrepInputError: If every point of the plane is masked.
    """
    columns, x = _picture_index(plane.axis)
    rows, y = _picture_index(plane.coordinates[0].values)
    gaps = plane.masked_plane()[np.ix_(rows, columns)]
    values = plane.plane()[np.ix_(rows, columns)]
    if gaps.all():
        problem = "every point of the plane is masked"
        raise PrepInputError(problem, "draw a plane with at least one usable value")
    low, high = np.quantile(values[~gaps], _COLOUR_QUANTILES).tolist()
    values[gaps] = values[~gaps].min()
    if incident_axis == "x":
        values, gaps, x, y = values.T, gaps.T, y, x
    return (
        RasterDraft(
            values=tuple(tuple(row) for row in values.tolist()),
            x0=float(x[0]),
            x1=float(x[-1]),
            y0=float(y[0]),
            y1=float(y[-1]),
            limits=Explicit(vmin=low, vmax=high if high > low else low + 1.0),
            norm=norm,
            label=f"intensity ({plane.value_unit})",
        ),
        *_missing(gaps, x, y),
    )


def _axis_draft(name: str, unit: str) -> AxisDraft:
    # the axis of an energy, its name as words
    return AxisDraft(label=name.replace("_", " "), unit=unit)


def _cut_panel(
    plane: SignalMap,
    cuts: Sequence[tuple[MapCut, str]],
    row: int,
    axis_name: str,
    incident_axis: IncidentAxis,
) -> tuple[PanelDraft, tuple[RuleDraft, ...]]:
    """Draw the cuts that share one abscissa, and where they lie in the plane.

    Up to three cuts have a dash each, which their rules repeat. The lines of more cuts are solid
    and need names, and their rules are dashed.

    Args:
        plane (SignalMap): The plane.
        cuts (Sequence[tuple[MapCut, str]]): The cuts with their colours, at least one.
        row (int): The row of the panel; it is also the number of the panel in the figure.
        axis_name (str): The energy the cuts run along.
        incident_axis (IncidentAxis): The axis of the picture that has the incident energy.

    Returns:
        tuple[PanelDraft, tuple[RuleDraft, ...]]: The panel, and one rule per measured line.
    """
    lines: list[LineDraft] = []
    rules: list[RuleDraft] = []
    few = len(cuts) <= len(DASHES)
    drawings = [cut_map(plane, cut.model_copy(update={"over_transfer": False})) for cut, _ in cuts]
    held = [drawn.signal.conditions[-1] for drawn in drawings]
    texts = distinct([f"{at.value:g} {at.unit}" for at in held])
    dashes = shapes(len(cuts), DASHES, len({colour for _, colour in cuts}))
    for (cut, colour), drawn, text, dash in zip(cuts, drawings, texts, dashes, strict=True):
        keep = np.ones(drawn.signal.axis.size, dtype=np.bool_)
        keep[list(drawn.signal.masked)] = False
        lines.append(
            LineDraft(
                x=tuple(drawn.signal.axis[keep].tolist()),
                y=tuple(drawn.signal.values[keep].tolist()),
                color=colour,
                dash=dash,
                label=text,
            )
        )
        upright = (cut.held == INCIDENT) == (incident_axis == "x")
        rules.extend(
            RuleDraft(
                orientation="vertical" if upright else "horizontal",
                value=line,
                color=colour,
                dash=dash if few else "dashed",
            )
            for line in dict.fromkeys((drawn.report.lines[0], drawn.report.lines[-1]))
        )
    panel = PanelDraft(
        x=_axis_draft(axis_name, plane.axis_unit),
        y=AxisDraft(label="intensity", unit=plane.value_unit),
        layers=tuple(lines),
        row=row,
    )
    return panel, tuple(rules)


def plane_figure(
    plane: SignalMap,
    cuts: Sequence[MapCut] = (),
    *,
    norm: RasterNorm = "linear",
    incident_axis: IncidentAxis = "x",
    target: Target = NEUTRAL,
) -> FigureSpec:
    """Draw a plane, and below it the cuts through it.

    The picture has even cells, each in the colour of the nearest measured point; nothing is
    interpolated. Grey cells have no usable value. The cuts are those of `cut_map`, from the
    measured grid and not from the picture, on the axis of the plane. A band is marked by its first
    and last line. Up to three cuts of a panel have a dash each, the same as their rules; with more,
    each line has its label written at it as a `Text`. The incident energy runs to the right, so a
    cut at constant incident energy is a vertical rule.

    Args:
        plane (SignalMap): Incident energy by emission energy or energy transfer.
        cuts (Sequence[MapCut]): The cuts to draw; none for the plane alone.
        norm (RasterNorm): The colour scale: ``linear``, ``log`` or ``asinh``.
        incident_axis (IncidentAxis): ``y`` draws the incident energy upwards instead. Only the
            picture turns, not the plane, the cuts or their panels.
        target (Target): Size, type and palette.

    Returns:
        FigureSpec: The plane, a panel with the cuts at constant incident energy and one with the
            others, each only if there are such cuts.

    A cut the plane does not allow is refused as by `cut_map`, a map without a usable value is a
    `PrepInputError`, and values at or below 0 on a log scale are a `FigureBuildError`, as are so
    many cuts that their names do not fit.
    """
    incident = _incident(plane)
    coloured = [(cut, target.palette[i % len(target.palette)]) for i, cut in enumerate(cuts)]
    groups = (
        (plane.axis_name, [pair for pair in coloured if pair[0].held == INCIDENT]),
        (INCIDENT, [pair for pair in coloured if pair[0].held != INCIDENT]),
    )
    panels: list[PanelDraft] = []
    rules: list[RuleDraft] = []
    for name, pairs in groups:
        if pairs:
            panel, marks = _cut_panel(plane, pairs, len(panels) + 1, name, incident_axis)
            panels.append(panel)
            rules.extend(marks)
    along = _axis_draft(plane.axis_name, plane.axis_unit)
    across = _axis_draft(INCIDENT, incident.unit)
    top = PanelDraft(
        x=across if incident_axis == "x" else along,
        y=along if incident_axis == "x" else across,
        layers=(*_raster(plane, norm, incident_axis), *rules),
    )
    size = f"{incident.values.size} by {plane.axis.size} points"
    draft = FigureDraft(
        panels=(top, *panels),
        rows=1 + len(panels),
        row_ratios=(2.0, *(1.0 for _ in panels)),
        height_mm=target.height_mm * (1.0 + len(panels) / 2.0),
        description=f"RIXS plane of {size} with {len(coloured)} cuts; grey is not measured",
    )
    names = {
        k: [
            SeriesName(layers=(place,), name=line.label)
            for place, line in enumerate(panel.layers)
            if line.label is not None
        ]
        for k, panel in enumerate(panels, 1)
        if len(panel.layers) > len(DASHES)
    }
    return build_named(draft, names, target, spot="peak")
