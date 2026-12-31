r"""Cuts along a path and the x range a figure marks.

**What the numeric checks can reach.**

- A diagonal against the regridded plane: bilinear interpolation of a smooth :math:`f` misses it by
  at most :math:`B = (h_x^2 \max|f_{xx}| + h_y^2 \max|f_{yy}|)/8`. Both sides interpolate, each on
  its own grid, so they differ by at most :math:`B_f + B_g`. A regrid whose step is the pixel width
  of an even axis is linear interpolation, hence its error is the :math:`h_y` term of :math:`B_g`;
  the :math:`h_x` term is the interpolation over the incident energy done here. With the numbers
  of `_LINE` the bound is 11.2 of a height of 400, and half a cell of offset already breaks it.
- Median of :math:`\sigma_k \sqrt{n_k}` for noise of size 1: an identity of both formulas, so only
  rounding is left; the scatter over seeds is what tests the sigma.
- The marked range: both sides compare the same floats, so the sets of points are equal. The SVG
  rounds to 0.01 px, hence 0.02 px between the renderers.
- Scatter within 10 %: the standard deviation of 1500 draws is known to
  :math:`1/\sqrt{2 \cdot 1499} = 1.8` %, so 10 % is 5.5 standard deviations.

Tolerance classes: exact where one measured value is taken, rounding level (1e-9 to
1e-15 relative) for sums of a few terms, the derived bound for the diagonal, statistical for the
scatter, with fixed seeds.
"""

from itertools import pairwise
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from pydantic import ValidationError
from tests.prep_signals import raw
from tests.test_rixs_module import error_of, plane_of, sigma_of

from spectrafit.modules import rixs_map
from spectrafit.modules.rixs_map import (
    CutReport,
    EnergyTransfer,
    MapCut,
    PathCut,
    cut_map,
    cut_path,
    energy_transfer_map,
)
from spectrafit.prep.base import PrepInputError
from spectrafit.prep.mask import Mask, Ranges, XRange, mask_points
from spectrafit.project.hashing import content_hash, recorded_plan_hash
from spectrafit.project.maps import SignalMap
from spectrafit.project.metadata import COUNTS_DECLARATION, Metadata, MetaItem, Note
from spectrafit.show.build import FigureBuildError, build, span
from spectrafit.show.draft import AxisDraft, FigureDraft, PanelDraft, PointsDraft
from spectrafit.show.mpl import draw
from spectrafit.show.spec import AxisScale, FigureSpec, Rect
from spectrafit.signal import MAX_GRID_POINTS, CoordinateError, GridError

type Array = npt.NDArray[np.float64]

# height, incident energy, energy transfer, width along the first, width along the second
_LINE: Final = (400.0, 5065.0, 5.1, 1.3, 1.6)
_STEP_IN: Final = 0.25
_STEP_OUT: Final = 0.4
_INCIDENT: Final = 5060.0 + _STEP_IN * np.arange(41.0)
_EMISSION: Final = 5040.0 + _STEP_OUT * np.arange(110.0)


def line_at(incident: Array, transfer: Array | float) -> Array:
    """Give the height of the one Gaussian line of the test plane.

    Returns:
        Array: The analytic value at each place.
    """
    height, energy, loss, across, along = _LINE
    return height * np.exp(
        -0.5 * ((incident - energy) / across) ** 2 - 0.5 * ((transfer - loss) / along) ** 2
    )


def bilinear_bounds() -> tuple[float, float]:
    """Derive the largest interpolation error on the measured and on the regridded plane.

    The second derivative of a Gaussian is largest in size at its peak. At constant emission
    energy the transfer moves with the incident energy, so both widths enter there.

    Returns:
        tuple[float, float]: ``B_f`` over the emission energy, ``B_g`` over the energy transfer.
    """
    height, _, _, across, along = _LINE
    over_loss = height / along**2
    over_energy = height / across**2
    measured = (_STEP_IN**2 * (over_energy + over_loss) + _STEP_OUT**2 * over_loss) / 8.0
    regridded = (_STEP_IN**2 * over_energy + _STEP_OUT**2 * over_loss) / 8.0
    return measured, regridded


def diagonal(loss: float, per_row: int = 5) -> PathCut:
    """Give the path at one energy transfer across the test plane.

    Returns:
        PathCut: ``per_row`` samples from one incident energy to the next.
    """
    first, last = float(_INCIDENT[0]), float(_INCIDENT[-1])
    return PathCut(
        vertices=((first, first - loss), (last, last - loss)),
        n_samples=(_INCIDENT.size - 1) * per_row + 1,
    )


def test_a_diagonal_cut_equals_the_cut_of_the_sheared_map() -> None:
    """The regridded side comes from `cut_map`, so no fault of `cut_path` can cancel."""
    plane = plane_of(
        _INCIDENT, _EMISSION, line_at(_INCIDENT[:, None], _INCIDENT[:, None] - _EMISSION)
    )
    sheared = energy_transfer_map(plane, EnergyTransfer(step=_STEP_OUT, lo=0.07, hi=10.07)).map
    assert sheared.masked == ()
    bound_f, bound_g = bilinear_bounds()
    assert bound_f + bound_g == pytest.approx(11.17, abs=0.01)
    rounding = 4e-9 * _LINE[0]
    shifted, flipped = [], []
    for loss in sheared.axis.tolist():
        cut = cut_path(plane, diagonal(loss))
        energies = np.array(cut.report.path)[:, 0]
        column = cut_map(sheared, MapCut(held="energy_transfer", at=loss)).signal.values
        straight = np.interp(energies, _INCIDENT, column)
        truth = line_at(energies, loss)
        assert np.abs(cut.signal.values - straight).max() <= bound_f + bound_g + rounding
        assert np.abs(cut.signal.values - truth).max() <= bound_f + rounding
        assert np.abs(straight - truth).max() <= bound_g + rounding
        np.testing.assert_allclose(cut.signal.values[::5], column, atol=1e-9)
        np.testing.assert_allclose(
            cut.signal.axis, np.sqrt(2.0) * (energies - energies[0]), atol=1e-9
        )
        off = cut_path(plane, diagonal(loss + _STEP_OUT / 2.0)).signal.values
        shifted.append(np.abs(off - straight).max())
        wrong = cut_path(plane, diagonal(-loss)).signal.values
        flipped.append(np.abs(wrong - straight).max())
    assert max(shifted) > 2.0 * (bound_f + bound_g), "the bound must see half a cell"
    assert max(flipped) > 2.0 * (bound_f + bound_g), "the bound must see the sign of the loss"


def noisy_plane(*, scale: bool = True, masked: bool = True) -> SignalMap:
    """Build a plane of 9 by 12 random values with sigma, on even axes.

    Returns:
        SignalMap: The plane, with a few masked values and a row uncertainty if asked.
    """
    rng = np.random.default_rng(32)
    flags = np.zeros((9, 12), dtype=np.bool_)
    if masked:
        flags[[1, 4, 4, 5, 8], [3, 5, 6, 5, 11]] = True
    return plane_of(
        50.0 + 0.25 * np.arange(9.0),
        30.0 + 0.4 * np.arange(12.0),
        rng.normal(20.0, 5.0, (9, 12)),
        rng.uniform(0.5, 2.0, (9, 12)),
        masked=flags,
        scale=rng.uniform(0.01, 0.1, 9) if scale else None,
    )


def along(plane: SignalMap, held: str, index: int, width: float = 0.0) -> PathCut:
    """Give the path along one measured line of a plane, one sample per point.

    Returns:
        PathCut: Along a row for the incident energy as ``held``, else along a column.
    """
    incident, axis = plane.coordinates[0].values, plane.axis
    if held == "incident_energy":
        at = float(incident[index])
        ends = ((at, float(axis[0])), (at, float(axis[-1])))
        return PathCut(vertices=ends, n_samples=axis.size, width=width)
    at = float(axis[index])
    ends = ((float(incident[0]), at), (float(incident[-1]), at))
    return PathCut(vertices=ends, n_samples=incident.size, width=width)


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("held", ["incident_energy", "emission_energy", "energy_transfer"])
def test_width_zero_equals_a_single_line(held: str, *, scale: bool) -> None:
    """A masked value is kept by `cut_map` and has no value on a path; both mask the point."""
    plane = noisy_plane(scale=scale)
    if held == "energy_transfer":
        plane = energy_transfer_map(plane, EnergyTransfer(step=0.3)).map
        assert plane.sigma_correlated
    rows = held == "incident_energy"
    lines = plane.coordinates[0].values if rows else plane.axis
    for index, at in enumerate(lines.tolist()):
        path = cut_path(plane, along(plane, held, index))
        line = cut_map(plane, MapCut.model_validate({"held": held, "at": at}))
        free = np.ones(line.signal.values.size, dtype=np.bool_)
        free[list(line.signal.masked)] = False
        assert path.signal.masked == line.signal.masked
        assert np.isnan(path.signal.values[~free]).all()
        np.testing.assert_array_equal(path.signal.values[free], line.signal.values[free])
        np.testing.assert_allclose(
            error_of(path.signal)[free],
            error_of(line.signal)[free],
            rtol=1e-15 if scale and not rows else 0.0,
        )
        assert path.report.n_per_sample == line.report.n_per_sample
        assert path.report.scale_sigma == line.report.scale_sigma
        assert path.signal.sigma_correlated == line.signal.sigma_correlated
        np.testing.assert_allclose(
            path.signal.axis, line.signal.axis - line.signal.axis[0], atol=1e-12
        )


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize(("held", "width"), [("incident_energy", 1.0), ("emission_energy", 1.6)])
def test_a_band_on_the_grid_is_the_band_of_whole_lines(
    held: str, width: float, *, masked: bool
) -> None:
    plane = noisy_plane(masked=masked)
    path = cut_path(plane, along(plane, held, 4, width))
    lines = plane.coordinates[0].values if held == "incident_energy" else plane.axis
    band = cut_map(
        plane, MapCut.model_validate({"held": held, "at": lines[4], "width": width + 1e-9})
    )
    assert len(band.report.lines) == 5
    np.testing.assert_allclose(path.signal.values, band.signal.values, rtol=1e-14)
    np.testing.assert_allclose(error_of(path.signal), error_of(band.signal), rtol=1e-14)
    np.testing.assert_allclose(path.report.n_per_sample, band.report.n_per_sample, rtol=1e-14)
    assert path.signal.masked == band.signal.masked


def test_the_ends_of_a_path_are_its_vertices() -> None:
    """The axes reach over zero: between numbers of one size ``a + (b - a)`` would be exact."""
    rng = np.random.default_rng(7)
    plane = plane_of(np.linspace(-2.0, 10.0, 9), np.linspace(-3.0, 9.0, 12), np.ones((9, 12)))
    for _ in range(400):
        corners = np.column_stack([rng.uniform(-2.0, 10.0, 4), rng.uniform(-3.0, 9.0, 4)])
        cut = PathCut(vertices=tuple((float(a), float(b)) for a, b in corners), n_samples=11)
        got = cut_path(plane, cut)
        assert got.report.path[0] == cut.vertices[0]
        assert got.report.path[-1] == cut.vertices[-1]
        length = sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in pairwise(cut.vertices))
        np.testing.assert_allclose(got.signal.axis, np.linspace(0.0, length, 11), rtol=1e-12)


def naive_cut(plane: SignalMap, cut: PathCut) -> tuple[list[float], list[float], list[float]]:
    """Repeat the definition of a cut value by value: one dictionary of weights per sample.

    Returns:
        tuple[list[float], list[float], list[float]]: Value, sigma and effective number.
    """
    energies, axis = plane.coordinates[0].values, plane.axis
    y, sigma, bad = plane.plane(), sigma_of(plane), plane.masked_plane()
    scale = plane.scale_sigma if plane.scale_sigma is not None else np.zeros(energies.size)
    corners = np.array(cut.vertices)
    legs = np.diff(corners, axis=0)
    lengths = np.sqrt((legs**2).sum(axis=1))
    normals = np.array([[-dy, dx] for dx, dy in legs]) / lengths[:, None]
    finest = np.array([np.diff(energies).min(), np.diff(axis).min()])
    gaps = int(np.ceil(cut.width * (np.abs(normals) / finest).max() * (1.0 - 1e-9)))
    out: tuple[list[float], list[float], list[float]] = ([], [], [])
    for position in np.linspace(0.0, lengths.sum(), cut.n_samples):
        leg, rest = 0, float(position)
        while leg < len(lengths) - 1 and rest >= lengths[leg]:
            rest -= float(lengths[leg])
            leg += 1
        centre = corners[leg] + legs[leg] * min(rest / lengths[leg], 1.0)
        weights: dict[tuple[int, int], float] = {}
        for line in range(gaps + 1):
            offset = cut.width * (line / gaps - 0.5) if gaps else 0.0
            energy, value = centre + offset * normals[leg]
            i = min(int(np.sum(energies <= energy)) - 1, energies.size - 2)
            j = min(int(np.sum(axis <= value)) - 1, axis.size - 2)
            u = (energy - energies[i]) / (energies[i + 1] - energies[i])
            v = (value - axis[j]) / (axis[j + 1] - axis[j])
            four = {
                (i, j): (1 - u) * (1 - v),
                (i, j + 1): (1 - u) * v,
                (i + 1, j): u * (1 - v),
                (i + 1, j + 1): u * v,
            }
            if any(bad[at] and share > 1e-9 for at, share in four.items()):
                continue
            for at, share in four.items():
                weights[at] = weights.get(at, 0.0) + share
        total = sum(weights.values())
        if not weights:
            for column in out[:2]:
                column.append(np.nan)
            out[2].append(0.0)
            continue
        noise = sum((w * sigma[at]) ** 2 for at, w in weights.items())
        for row in {i for i, _ in weights}:
            in_row = sum(w * y[at] for at, w in weights.items() if at[0] == row)
            noise += (scale[row] * in_row) ** 2
        out[0].append(sum(w * y[at] for at, w in weights.items()) / total)
        out[1].append(np.sqrt(noise) / total)
        out[2].append(total**2 / sum(w * w for w in weights.values()))
    return out


@given(
    corners=st.lists(
        st.tuples(st.floats(50.3, 51.7), st.floats(30.6, 33.8)), min_size=2, max_size=4
    ).filter(lambda c: all(np.hypot(b[0] - a[0], b[1] - a[1]) > 0.05 for a, b in pairwise(c))),
    n_samples=st.integers(2, 12),
    width=st.sampled_from([0.0, 0.11, 0.3, 0.55]),
    scale=st.booleans(),
)
def test_a_path_cut_follows_its_definition(
    corners: list[tuple[float, float]], n_samples: int, width: float, *, scale: bool
) -> None:
    plane = noisy_plane(scale=scale)
    if len({energy for energy, _ in corners}) == 1:
        plane = noisy_plane(scale=False)
    cut = PathCut(vertices=tuple(corners), n_samples=n_samples, width=width)
    got = cut_path(plane, cut)
    values, sigma, count = naive_cut(plane, cut)
    np.testing.assert_allclose(got.signal.values, values, rtol=1e-6)
    np.testing.assert_allclose(error_of(got.signal), sigma, rtol=1e-6)
    np.testing.assert_allclose(got.report.n_per_sample, count, rtol=1e-6)
    assert got.signal.masked == tuple(np.flatnonzero(np.isnan(values)))


def white_plane(
    rng: np.random.Generator | None, level: float = 0.0, scale: float | None = None
) -> SignalMap:
    """Build a 12 by 80 plane at one level with noise of size 1, or without noise.

    Returns:
        SignalMap: The plane; with ``scale`` every row has its own factor of that uncertainty.
    """
    values = np.full((12, 80), level)
    if rng is not None:
        factor = 1.0 + (scale or 0.0) * rng.normal(size=(12, 1))
        values = values * factor + rng.normal(size=(12, 80))
    return plane_of(
        10.0 + np.arange(12.0),
        20.0 + 0.5 * np.arange(80.0),
        values,
        np.ones((12, 80)),
        scale=None if scale is None else np.full(12, scale),
    )


_ON_GRID: Final = PathCut(vertices=((10.0, 40.0), (21.0, 40.0)), n_samples=12, width=4.0)
_SLANTED: Final = PathCut(vertices=((13.2, 26.1), (18.1, 49.3)), n_samples=25, width=4.0)


@pytest.mark.parametrize("cut", [_ON_GRID, _SLANTED], ids=["on-grid", "slanted"])
def test_band_mean_sigma_scales_with_the_samples_per_point(cut: PathCut) -> None:
    """White noise of size 1 and a band 8 axis steps wide; error times root count has median 1."""
    got = cut_path(white_plane(np.random.default_rng(1)), cut)
    count = np.array(got.report.n_per_sample)
    assert np.median(error_of(got.signal) * np.sqrt(count)) == pytest.approx(1.0, abs=1e-12)
    assert count.min() > 4.0
    if cut is _ON_GRID:
        np.testing.assert_allclose(count, 9.0, rtol=1e-14)
        np.testing.assert_allclose(error_of(got.signal), 1.0 / 3.0, rtol=1e-14)


def test_the_centre_of_a_cell_is_the_mean_of_four_values() -> None:
    cut = PathCut(vertices=((10.5, 20.25), (12.5, 22.25)), n_samples=3)
    got = cut_path(white_plane(np.random.default_rng(1)), cut)
    assert got.report.n_per_sample == (4.0, 4.0, 4.0)
    assert error_of(got.signal).tolist() == [0.5, 0.5, 0.5]
    assert not got.signal.sigma_correlated


@pytest.mark.parametrize(
    ("cut", "level", "scale"),
    [
        (PathCut(vertices=((10.3, 24.1), (20.7, 55.2)), n_samples=30), 0.0, None),
        (_SLANTED, 0.0, None),
        (
            PathCut(vertices=((12.1, 30.3), (17.3, 35.2), (13.4, 45.7)), n_samples=30, width=1.7),
            0.0,
            None,
        ),
        (
            PathCut(vertices=((12.3, 30.2), (18.9, 45.6)), n_samples=30, width=1.2),
            100.0,
            0.02,
        ),
    ],
    ids=["line", "band", "corner", "row-factor"],
)
def test_the_stated_sigma_is_the_scatter_over_seeds(
    cut: PathCut, level: float, scale: float | None
) -> None:
    rng = np.random.default_rng(403)
    drawn = [cut_path(white_plane(rng, level, scale), cut).signal.values for _ in range(1500)]
    stated = error_of(cut_path(white_plane(None, level, scale), cut).signal)
    ratio = np.std(np.array(drawn), axis=0, ddof=1) / stated
    assert np.abs(ratio - 1.0).max() < 0.1
    assert abs(ratio.mean() - 1.0) < 0.03


def test_samples_that_share_a_row_factor_are_marked_correlated() -> None:
    """Ten samples half way between rows use no value twice, but each row twice."""
    between = PathCut(vertices=((10.5, 25.0), (19.5, 43.0)), n_samples=10)
    on_rows = PathCut(vertices=((10.0, 25.0), (19.0, 43.0)), n_samples=10)
    dense = PathCut(vertices=((10.0, 25.0), (10.0, 26.0)), n_samples=5)
    plain, factor = white_plane(None, 100.0), white_plane(None, 100.0, 0.02)
    assert cut_path(factor, between).signal.sigma_correlated
    assert not cut_path(plain, between).signal.sigma_correlated
    assert not cut_path(factor, on_rows).signal.sigma_correlated
    assert cut_path(plain, dense).signal.sigma_correlated


def test_along_one_incident_energy_the_row_factor_is_reported_apart() -> None:
    plane = white_plane(None, 100.0, 0.02)
    row = cut_path(plane, PathCut(vertices=((12.5, 25.0), (12.5, 30.0)), n_samples=11))
    np.testing.assert_allclose(error_of(row.signal), np.sqrt(0.5), rtol=1e-15)
    assert row.report.scale_sigma == 0.02
    assert not row.signal.sigma_correlated
    column = cut_path(plane, PathCut(vertices=((10.0, 25.0), (21.0, 25.0)), n_samples=12))
    np.testing.assert_allclose(error_of(column.signal), np.sqrt(5.0), rtol=1e-14)
    assert column.report.scale_sigma is None


def test_the_report_keeps_the_samples_per_point() -> None:
    got = cut_path(noisy_plane(), PathCut(vertices=((50.2, 30.5), (51.7, 34.0)), n_samples=9))
    back = CutReport.model_validate_json(got.report.model_dump_json())
    assert back == got.report
    assert len(back.n_per_sample) == len(back.path) == got.signal.values.size == 9
    with pytest.raises(ValidationError, match="either lines or places"):
        CutReport(n_per_sample=(1.0,))
    with pytest.raises(ValidationError, match="either lines or places"):
        CutReport(lines=(1.0,), path=((1.0, 2.0),), n_per_sample=(1.0,))


def test_a_map_without_sigma_gives_a_cut_without_one() -> None:
    plane = noisy_plane()
    bare = plane_of(plane.coordinates[0].values, plane.axis, plane.plane())
    got = cut_path(bare, PathCut(vertices=((50.0, 30.0), (50.0, 34.0)), n_samples=30, width=0.0))
    assert got.signal.sigma is None
    assert not got.signal.sigma_correlated
    assert min(got.report.n_per_sample) >= 1.0


def test_a_sample_without_a_usable_place_is_masked() -> None:
    plane = plane_of(
        np.arange(3.0),
        np.arange(4.0),
        np.arange(12.0).reshape(3, 4),
        np.ones((3, 4)),
        masked=np.array([[True] * 4, [False] * 4, [False] * 4]),
    )
    edge = cut_path(plane, PathCut(vertices=((0.0, 0.0), (2.0, 0.0)), n_samples=5))
    assert edge.signal.masked == (0, 1)
    assert edge.report.n_per_sample == (0.0, 0.0, 1.0, 2.0, 1.0)
    np.testing.assert_array_equal(edge.signal.values, [np.nan, np.nan, 4.0, 6.0, 8.0])
    band = cut_path(plane, PathCut(vertices=((1.0, 0.0), (1.0, 3.0)), n_samples=4, width=2.0))
    assert band.signal.masked == ()
    assert band.report.n_per_sample == (2.0, 2.0, 2.0, 2.0)
    gone = cut_path(plane, PathCut(vertices=((0.0, 0.0), (0.0, 3.0)), n_samples=4))
    assert gone.signal.masked == (0, 1, 2, 3)


def test_the_cut_carries_its_plane_and_its_definition() -> None:
    """The stored text is the preimage of the operation digest and makes the same cut again."""
    old = MetaItem(key="cut_definition[*]", value='{"a":1}, {"a":2}', source="reader_derived")
    sample = MetaItem(key="sample", value="powder", source="user")
    note = Note(text="kept", source="user")
    noisy = noisy_plane()
    plane = SignalMap.model_validate(
        {
            **dict(noisy),
            "metadata": Metadata.of(items=(COUNTS_DECLARATION, old, sample), notes=(note,)),
        }
    )
    cut = PathCut(vertices=((50.2, 30.5), (51.7, 34.0)), n_samples=9, width=0.2)
    got = cut_path(plane, cut)
    item = got.signal.metadata.get(rixs_map.CUT_DEFINITION)
    assert item is not None
    assert isinstance(item.value, str)
    assert got.signal.metadata.items == (item, sample)
    assert got.signal.metadata.notes == (note,)
    again = PathCut.model_validate_json(item.value)
    assert again == cut
    assert cut_path(plane, again).content_id == got.content_id == content_hash(got.signal)
    operation = got.signal.operation
    assert operation.name == "rixs_path_cut"
    assert recorded_plan_hash(operation.name, item.value) == operation.digest
    assert got.signal.parents == (content_hash(plane),)
    assert (got.signal.axis_unit, got.signal.value_unit) == ("eV", "counts")


def test_places_outside_the_plane_are_refused() -> None:
    plane = white_plane(None)
    slack = 0.5e-9
    inside = PathCut(vertices=((10.0 - slack, 30.0), (21.0 + slack, 30.0)), n_samples=2)
    assert cut_path(plane, inside).report.n_per_sample == (1.0, 1.0)
    for low, high in ((10.0 - 3e-9, 21.0), (10.0, 21.0 + 3e-9)):
        cut = PathCut(vertices=((low, 30.0), (high, 30.0)), n_samples=2)
        with pytest.raises(CoordinateError, match="outside incident_energy"):
            cut_path(plane, cut)
    band = PathCut(vertices=((10.0, 21.0), (21.0, 21.0)), n_samples=2, width=2.0)
    cut_path(plane, band)
    with pytest.raises(CoordinateError, match="outside emission_energy"):
        cut_path(plane, band.model_copy(update={"width": 2.1}))


def test_neighbours_that_share_noise_are_not_mixed() -> None:
    moved = energy_transfer_map(noisy_plane(masked=False), EnergyTransfer(step=0.3)).map
    centre = float(moved.axis[8])
    ends = ((50.0, centre), (52.0, centre))
    cut_path(moved, PathCut(vertices=ends, n_samples=30))
    between = ((50.0, centre + 0.1), (52.0, centre + 0.1))
    for cut in (
        PathCut(vertices=between, n_samples=9),
        PathCut(vertices=ends, n_samples=9, width=0.6),
    ):
        with pytest.raises(PrepInputError, match="neighbouring points share noise"):
            cut_path(moved, cut)


def test_paths_that_mean_nothing_are_refused() -> None:
    ends = ((10.0, 40.0), (21.0, 40.0))
    for bad in (
        {"vertices": ends[:1], "n_samples": 5},
        {"vertices": (*ends, ends[1]), "n_samples": 5},
        {"vertices": ends, "n_samples": 1},
        {"vertices": ends, "n_samples": MAX_GRID_POINTS + 1},
        {"vertices": ends, "n_samples": 5, "width": -0.1},
        {"vertices": ends, "n_samples": 5, "width": np.inf},
        {"vertices": ((10.0, np.nan), ends[1]), "n_samples": 5},
    ):
        with pytest.raises(ValidationError):
            PathCut.model_validate(bad)


def test_too_many_places_are_refused_before_they_are_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The band of `_ON_GRID` has 9 lines of 12 samples, 108 places."""
    plane = white_plane(None)
    monkeypatch.setattr(rixs_map, "MAX_GRID_POINTS", 108)
    cut_path(plane, _ON_GRID)
    monkeypatch.setattr(rixs_map, "MAX_GRID_POINTS", 107)
    with pytest.raises(GridError, match="12 samples of 9 lines"):
        cut_path(plane, _ON_GRID)
    with pytest.raises(GridError, match="samples of inf lines"):
        cut_path(plane, _ON_GRID.model_copy(update={"width": 1.7e308}))


_GOLDEN_SPAN: Final = Path(__file__).resolve().parents[1] / "plotlib/test/golden-span.json"


def points_figure(
    x: Array, y: Array, *, scale: AxisScale = "linear", limits: tuple[float, float] | None = None
) -> FigureSpec:
    """Build a figure of one panel with a marker per point.

    Returns:
        FigureSpec: The figure.
    """
    panel = PanelDraft(
        x=AxisDraft(label="energy", unit="eV", scale=scale, limits=limits),
        y=AxisDraft(label="intensity", unit="counts"),
        layers=(PointsDraft(x=tuple(x.tolist()), y=tuple(y.tolist())),),
    )
    return build(FigureDraft(panels=(panel,), description="points"))


def drawn_box(figure: Figure) -> Array:
    """Read back the corners of the one rectangle matplotlib draws.

    Returns:
        Array: The corners in data coordinates, x before y.
    """
    (boxes,) = [c for c in figure.axes[0].collections if isinstance(c, PolyCollection)]
    (path,) = boxes.get_paths()
    return np.asarray(path.vertices)


@st.composite
def axis_and_roi(draw_: st.DrawFn) -> tuple[Array, AxisScale, XRange]:
    """Draw an axis, rising or falling, linear or logarithmic, and a range on or beside its points.

    Returns:
        tuple[Array, AxisScale, XRange]: The axis, the scale of the figure and the range.
    """
    steps = draw_(st.lists(st.floats(0.01, 3.0), min_size=3, max_size=25))
    axis = 0.5 + np.cumsum(steps)
    ends = []
    for _ in range(2):
        point = float(axis[draw_(st.integers(0, axis.size - 1))])
        side = draw_(st.sampled_from(["on", "below", "above", "off"]))
        ends.append(
            {
                "on": point,
                "below": float(np.nextafter(point, -np.inf)),
                "above": float(np.nextafter(point, np.inf)),
                "off": point + draw_(st.floats(-0.4, 0.4)),
            }[side]
        )
    if draw_(st.booleans()):
        ends = [ends[0], ends[0]]
    scale: AxisScale = draw_(st.sampled_from(["linear", "log"]))
    return axis[:: draw_(st.sampled_from([1, -1]))], scale, XRange(lo=min(ends), hi=max(ends))


@settings(max_examples=100)
@given(case=axis_and_roi())
def test_a_roi_selects_the_same_points_in_prep_and_in_the_figure(
    case: tuple[Array, AxisScale, XRange],
) -> None:
    axis, scale, roi = case
    signal = raw(axis, np.cos(axis))
    step = Mask(source=content_hash(signal), methods=(Ranges(ranges=(roi,)),), reason="roi")
    masked = mask_points(step, signal)[0].masked
    low, high = float(axis.min()) * 0.5, float(axis.max()) * 1.5
    # test_a_roi_the_panel_cannot_show_is_refused has the ranges outside the panel.
    assume(roi.hi >= low and roi.lo <= high)
    figure = span(points_figure(axis, np.cos(axis), scale=scale, limits=(low, high)), roi)
    x = drawn_box(draw(figure))[:, 0]
    assert masked == tuple(np.flatnonzero((axis >= x.min()) & (axis <= x.max())).tolist())


def test_both_renderers_draw_the_roi_at_the_same_place() -> None:
    """The d3 half reads the same golden figure in ``plotlib/test/scene.test.ts``."""
    spec = FigureSpec.model_validate_json(_GOLDEN_SPAN.read_text("utf-8"))
    points, marked = spec.panels[0].layers
    assert isinstance(marked, Rect)
    x_axis, y_axis = spec.panels[0].x, spec.panels[0].y
    assert y_axis.scale == "log"
    figure = draw(spec)
    figure.canvas.draw()
    ax = figure.axes[0]
    corners = ax.transAxes.inverted().transform(ax.transData.transform(drawn_box(figure)))
    width = x_axis.hi - x_axis.lo
    left, right = (marked.x0[0] - x_axis.lo) / width, (marked.x1[0] - x_axis.lo) / width
    np.testing.assert_allclose(corners.min(axis=0), [left, 0.0], atol=1e-9)
    np.testing.assert_allclose(corners.max(axis=0), [right, 1.0], atol=1e-9)
    assert points.kind == "points"
    inside = [i for i, x in enumerate(points.x) if marked.x0[0] <= x <= marked.x1[0]]
    assert inside == list(range(11, 18))


def test_a_span_is_one_more_rect_of_the_panel_it_names() -> None:
    x = np.arange(5.0)
    panel = points_figure(x, x).panels[0]
    base = points_figure(x, x)
    two = FigureSpec.model_validate(
        {
            **dict(base),
            "rows": 2,
            "row_ratios": (1.0, 1.0),
            "panels": (panel, panel.model_copy(update={"row": 1})),
        }
    )
    marked = span(two, XRange(lo=1.0, hi=2.0), panel=1, color="#123456", label="roi")
    assert marked.panels[0] == two.panels[0]
    assert marked.panels[1].layers[:-1] == two.panels[1].layers
    assert marked.panels[1].layers[-1] == Rect(
        x0=(1.0,),
        x1=(2.0,),
        y0=(panel.y.lo,),
        y1=(panel.y.hi,),
        color="#123456",
        alpha=0.2,
        label="roi",
    )
    assert marked.model_copy(update={"panels": two.panels}) == two
    for number in (-1, 2):
        with pytest.raises(FigureBuildError, match="has no panel"):
            span(two, XRange(lo=1.0, hi=2.0), panel=number)


def test_a_roi_the_panel_cannot_show_is_refused() -> None:
    x = np.arange(1.0, 6.0)
    linear = points_figure(x, x, limits=(1.0, 5.0))
    for window in ({"y_lo": 1.0}, {"y_hi": 1.0}):
        with pytest.raises(FigureBuildError, match="y window"):
            span(linear, XRange.model_validate({"lo": 1.0, "hi": 2.0, **window}))
    below, above = float(np.nextafter(1.0, 0.0)), float(np.nextafter(5.0, 6.0))
    for lo, hi in ((0.0, below), (above, 9.0)):
        with pytest.raises(FigureBuildError, match="outside the x limits"):
            span(linear, XRange(lo=lo, hi=hi))
    for lo, hi in ((0.0, 1.0), (5.0, 9.0), (-3.0, 9.0)):
        layer = span(linear, XRange(lo=lo, hi=hi)).panels[0].layers[-1]
        assert isinstance(layer, Rect)
        assert (layer.x0, layer.x1) == ((lo,), (hi,))
    log = points_figure(x, x, scale="log", limits=(1.0, 5.0))
    span(log, XRange(lo=float(np.nextafter(0.0, 1.0)), hi=2.0))
    for lo in (0.0, -1.0):
        with pytest.raises(FigureBuildError, match="logarithmic"):
            span(log, XRange(lo=lo, hi=2.0))
