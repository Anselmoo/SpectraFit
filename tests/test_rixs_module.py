r"""The RIXS plane: energy transfer, cuts, normalisation, figure.

**What the numeric checks can reach.** The regrid shares each cell among the cells it overlaps.

- Integral, rtol 1e-10: the shares of a cell add up to the cell, so only rounding is left. With
  about 200 pieces per row it is below :math:`200 \cdot 2^{-53} \approx 2 \cdot 10^{-14}`.
- Centre within 1 grid step: every share moves by at most half a target cell, so the centre of
  gravity moves by at most 0.5 steps; between cells of equal width it does not move at all.
- Cuts with 0 differing values: one line is taken, never averaged, so equality is exact.

**The reference.** The functions ``port_*`` are an independent reference written for this test.
SpectraFit is compared with them, never they with themselves. The reference differs on purpose in:

- it counts all columns from the twelfth as pixels, region sums included, and stretches the pixel
  number by :math:`n/(n-1)`; the reader starts at the first unnamed column and counts by one;
- it stops at a scan that was cut off; the reader drops or averages it and says so;
- its windows and bands leave out the upper end; here both ends belong to them;
- it writes the energy transfer as emission minus incident energy; here it is the opposite;
- it shifts spectra to the elastic line by whole pixels; the regrid shares intensity instead.
"""

from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.image_runs import load_record, make_run, misses, other_figures

from spectrafit.fitting import FitError
from spectrafit.fitting.run import fit_signal
from spectrafit.fitting.values import values_of
from spectrafit.model.components import ConstantBackground, FitModel, GaussianPeak, ParameterSpec
from spectrafit.modules.rixs_map import (
    AxisWindow,
    ElasticWindow,
    EnergyTransfer,
    MapCut,
    Normalise,
    cut_map,
    energy_transfer_map,
    normalise_map,
    plane_figure,
)
from spectrafit.prep.base import PrepInputError
from spectrafit.project import Condition, PreparedSignal, SourceFile, content_hash
from spectrafit.project.hashing import recorded_plan_hash
from spectrafit.project.maps import MapCoordinate, SignalMap, masked_rows
from spectrafit.project.metadata import COUNTS_DECLARATION, Metadata
from spectrafit.reading.detector_map import (
    DetectorTableOptions,
    read_detector_map,
)
from spectrafit.schema import dump_body
from spectrafit.show.build import FigureBuildError
from spectrafit.show.draft import NEUTRAL
from spectrafit.show.spec import Line, Raster, Rect, Rule, Text
from spectrafit.signal import CoordinateError, GridError

type Array = npt.NDArray[np.float64]

_SOURCE: Final = SourceFile(path="maps/a.dat", sha256="sha256:" + "ab" * 32)


def plane_of(  # noqa: PLR0913  # one keyword per field a test varies
    incident: Array,
    emission: Array,
    values: Array,
    sigma: Array | None = None,
    *,
    masked: npt.NDArray[np.bool_] | None = None,
    scale: Array | None = None,
    axis_name: str = "emission_energy",
    conditions: tuple[Condition, ...] = (),
    metadata: Metadata | None = None,
) -> SignalMap:
    """Build a plane as read from a file.

    Returns:
        SignalMap: The plane.
    """
    return SignalMap(
        source=_SOURCE,
        coordinates=(MapCoordinate(name="incident_energy", unit="eV", values=incident),),
        axis_name=axis_name,
        axis=emission,
        axis_unit="eV",
        value_unit="counts",
        values=tuple(values),
        sigma=() if sigma is None else tuple(sigma),
        masked=() if masked is None else masked_rows(masked),
        scale_sigma=scale,
        conditions=conditions,
        metadata=metadata or Metadata(),
    )


def error_of(signal: PreparedSignal) -> Array:
    """Give the sigma of a cut that has one.

    Returns:
        Array: The uncertainties.
    """
    assert signal.sigma is not None
    return signal.sigma


def sigma_of(plane: SignalMap) -> Array:
    """Give the sigma of a plane that has one.

    Returns:
        Array: The uncertainties.
    """
    sigma = plane.sigma_plane()
    assert sigma is not None
    return sigma


# (incident energy, energy transfer, height, width along both)
_FEATURES: Final = (
    (5063.0, 0.0, 400.0, 0.7),
    (5068.0, 8.0, 250.0, 0.9),
    (5071.0, 17.0, 300.0, 0.8),
)


def three_features(rng: np.random.Generator | None = None) -> SignalMap:
    """Build a 64 by 128 plane with three separate Gaussian features, Poisson noise if asked.

    Returns:
        SignalMap: The plane over the emission energy, 0.4 eV per pixel.
    """
    incident = 5060.0 + 0.25 * np.arange(64.0)
    emission = 5035.0 + 0.4 * np.arange(128.0)
    loss = incident[:, None] - emission
    expected = np.zeros((64, 128))
    for energy, transfer, height, width in _FEATURES:
        across = np.exp(-0.5 * ((incident[:, None] - energy) / width) ** 2)
        expected += height * across * np.exp(-0.5 * ((loss - transfer) / width) ** 2)
    values = expected if rng is None else rng.poisson(expected).astype(np.float64)
    return plane_of(incident, emission, values, np.sqrt(np.maximum(values, 1.0)))


def _centre(plane: SignalMap, feature: tuple[float, float, float, float]) -> tuple[float, float]:
    """Give the centre of gravity in energy transfer near a feature, and the intensity there.

    Returns:
        tuple[float, float]: The centre and the sum of the values.
    """
    energy, transfer, _, width = feature
    rows = np.abs(plane.coordinates[0].values - energy) < 4.0 * width
    columns = np.abs(plane.axis - transfer) < 4.0 * width
    weights = np.nan_to_num(plane.plane())[np.ix_(rows, columns)].sum(axis=0)
    return float((weights * plane.axis[columns]).sum() / weights.sum()), float(weights.sum())


@pytest.mark.parametrize("step", [0.4, 0.3, 1.0])
def test_the_energy_transfer_regrid_keeps_positions_and_intensity(step: float) -> None:
    plane = three_features()
    moved = energy_transfer_map(plane, EnergyTransfer(step=step))
    assert moved.map.axis_name == "energy_transfer"
    np.testing.assert_allclose(np.diff(moved.map.axis), step, rtol=1e-10)
    rows_in = plane.plane().sum(axis=1) * 0.4
    rows_out = np.nansum(moved.map.plane(), axis=1) * step
    np.testing.assert_allclose(rows_out, rows_in, rtol=1e-10)
    assert moved.report.integral_out == pytest.approx(moved.report.integral_in, rel=1e-10)
    assert moved.report.integral_in == pytest.approx(rows_in.sum(), rel=1e-10)
    for feature in _FEATURES:
        assert abs(_centre(moved.map, feature)[0] - feature[1]) < step


def test_the_regrid_of_a_noisy_plane_keeps_positions_and_intensity() -> None:
    """Counting noise adds width / sqrt(N) to the centre, here below 0.02 of a step."""
    plane = three_features(np.random.default_rng(20261222))
    moved = energy_transfer_map(plane, EnergyTransfer(step=0.4))
    assert moved.report.integral_out == pytest.approx(moved.report.integral_in, rel=1e-10)
    for feature in _FEATURES:
        centre, counts = _centre(moved.map, feature)
        assert feature[3] / np.sqrt(counts) < 0.02 * 0.4
        assert abs(centre - feature[1]) < 0.4


def overlap_oracle(plane: SignalMap, centres: Array, step: float) -> tuple[Array, Array, Array]:
    """Regrid cell by cell from the definition, without any shared code.

    Returns:
        tuple[Array, Array, Array]: Values, sigma and covered fraction.
    """
    axis = plane.axis
    half = np.diff(axis) / 2.0
    low = axis - np.concatenate([half[:1], half])
    high = axis + np.concatenate([half, half[-1:]])
    free = ~plane.masked_plane()
    shape = (len(plane.values), centres.size)
    values, variance, covered = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    for i, energy in enumerate(plane.coordinates[0].values):
        for k, centre in enumerate(centres):
            for j in range(axis.size):
                top = min(energy - low[j], centre + step / 2.0)
                length = max(0.0, top - max(energy - high[j], centre - step / 2.0))
                if free[i, j] and length > 0.0:
                    values[i, k] += length / step * plane.values[i][j]
                    variance[i, k] += (length / step * plane.sigma[i][j]) ** 2
                    covered[i, k] += length / step
    return values, np.sqrt(variance), covered


@given(
    seed=st.integers(0, 2**32 - 1),
    n_rows=st.integers(2, 4),
    n_columns=st.integers(3, 9),
    step=st.floats(0.2, 3.0),
)
def test_the_regrid_follows_the_definition_on_uneven_axes_with_masked_points(
    seed: int, n_rows: int, n_columns: int, step: float
) -> None:
    rng = np.random.default_rng(seed)
    incident = 50.0 + np.cumsum(rng.uniform(0.1, 2.0, n_rows))
    emission = 40.0 + np.cumsum(rng.uniform(0.3, 1.5, n_columns))
    assume(incident[-1] - incident[0] + emission[-1] - emission[0] > 2.0 * step)
    values = rng.normal(5.0, 3.0, (n_rows, n_columns))
    sigma = rng.uniform(0.1, 1.0, (n_rows, n_columns))
    plane = plane_of(incident, emission, values, sigma, masked=rng.random(values.shape) < 0.15)
    moved = energy_transfer_map(plane, EnergyTransfer(step=step))
    want, spread, covered = overlap_oracle(plane, moved.map.axis, step)
    # pieces and gaps of rounding size are no cells of their own
    reached, real = ~np.isnan(moved.map.plane()), covered > 1e-9
    assert reached[real].all()
    np.testing.assert_allclose(moved.map.plane()[real], want[real], atol=1e-10, rtol=1e-9)
    np.testing.assert_allclose(sigma_of(moved.map)[real], spread[real], rtol=1e-6)
    clear = np.abs(covered - 1.0) > 1e-7
    np.testing.assert_array_equal(moved.map.masked_plane()[clear], covered[clear] < 1.0)
    assert not moved.map.masked_plane()[~clear].any() or (covered[~clear] < 1.0).any()
    scale = np.abs(values).sum() * 1.5
    assert abs(moved.report.integral_out - moved.report.integral_in) < 1e-10 * scale


def test_cells_that_fit_exactly_are_moved_and_not_mixed() -> None:
    incident, emission = np.array([10.0, 11.0, 12.0]), np.array([5.0, 5.5, 6.0, 6.5])
    values = np.arange(12.0).reshape(3, 4) + 1.0
    plane = plane_of(incident, emission, values, np.sqrt(values))
    moved = energy_transfer_map(plane, EnergyTransfer(step=0.5))
    assert moved.map.axis.tolist() == [3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]
    assert moved.map.plane()[0, :4].tolist() == [4.0, 3.0, 2.0, 1.0]
    assert np.isnan(moved.map.plane()[0, 4:]).all()
    assert moved.map.plane()[2, 4:].tolist() == [12.0, 11.0, 10.0, 9.0]
    np.testing.assert_allclose(sigma_of(moved.map)[1, 2:6] ** 2, [8.0, 7.0, 6.0, 5.0], rtol=1e-14)
    assert not moved.map.sigma_correlated
    assert (moved.report.n_partial, moved.report.n_empty) == (0, 12)


def test_mixed_cells_are_marked_and_half_covered_ones_are_masked() -> None:
    plane = plane_of(np.array([10.0, 11.0]), np.array([5.0, 6.0, 7.0]), np.ones((2, 3)))
    assert not energy_transfer_map(plane, EnergyTransfer(step=0.75)).map.sigma_correlated
    plane = plane_of(
        np.array([10.0, 11.0]), np.array([5.0, 6.0, 7.0]), np.ones((2, 3)), np.ones((2, 3))
    )
    moved = energy_transfer_map(plane, EnergyTransfer(step=1.0, lo=2.5, hi=6.5))
    assert moved.map.sigma_correlated
    assert moved.map.axis.tolist() == [2.5, 3.5, 4.5, 5.5, 6.5]
    np.testing.assert_array_equal(
        moved.map.plane(), [[0.5, 1.0, 1.0, 0.5, np.nan], [np.nan, 0.5, 1.0, 1.0, 0.5]]
    )
    assert moved.map.masked == ((0, 3, 4), (0, 1, 4))
    assert (moved.report.n_partial, moved.report.n_empty) == (4, 2)
    np.testing.assert_allclose(sigma_of(moved.map)[0, 1], np.sqrt(0.5), rtol=1e-15)


def test_a_given_range_reports_what_it_leaves_out() -> None:
    plane = plane_of(np.array([10.0, 11.0]), np.array([5.0, 6.0, 7.0]), np.ones((2, 3)))
    moved = energy_transfer_map(plane, EnergyTransfer(step=1.0, lo=4.0, hi=5.0))
    assert (moved.report.integral_in, moved.report.integral_out) == (6.0, 4.0)


def test_the_regrid_carries_what_belongs_to_the_plane() -> None:
    warm = Condition(name="temperature", value=20.0, sigma=0.1, unit="K")
    plane = plane_of(
        np.array([10.0, 11.0]),
        np.array([5.0, 6.0, 7.0]),
        np.ones((2, 3)),
        np.ones((2, 3)),
        scale=np.array([0.1, 0.2]),
        conditions=(warm,),
        metadata=Metadata(items=(COUNTS_DECLARATION,)),
    )
    moved = energy_transfer_map(plane, EnergyTransfer(step=1.0))
    assert moved.map.parents == (content_hash(plane),)
    assert moved.content_id == content_hash(moved.map)
    assert moved.map.conditions == (warm,)
    assert moved.map.metadata.declared_noise() is None
    assert [item.key for item in moved.map.metadata.items] == ["map_definition"]
    assert moved.map.scale_sigma is not None
    assert moved.map.scale_sigma.tolist() == [0.1, 0.2]
    assert SignalMap.model_validate(dump_body(moved.map)) == moved.map
    other = energy_transfer_map(plane, EnergyTransfer(step=1.5))
    assert moved.map.operation is not None
    assert other.map.operation is not None
    assert moved.map.operation.name == "rixs_energy_transfer"
    assert moved.map.operation.digest != other.map.operation.digest


def test_an_axis_that_cannot_be_built_is_refused() -> None:
    plane = plane_of(np.array([10.0, 11.0]), np.array([5.0, 6.0, 7.0]), np.ones((2, 3)))
    with pytest.raises(GridError, match="over the cap"):
        energy_transfer_map(plane, EnergyTransfer(step=1e-7))
    with pytest.raises(GridError, match="step of 20 puts every point into one cell"):
        energy_transfer_map(plane, EnergyTransfer(step=20.0))
    with pytest.raises(GridError, match="fewer than 2"):
        energy_transfer_map(plane, EnergyTransfer(step=1.0, lo=4.0, hi=4.5))
    moved = energy_transfer_map(plane, EnergyTransfer(step=1.0)).map
    with pytest.raises(PrepInputError, match="energy-transfer axis already"):
        energy_transfer_map(moved, EnergyTransfer(step=1.0))


def test_a_map_that_is_no_plane_is_refused() -> None:
    cut = MapCut(held="incident_energy", at=10.0)
    axis, values = np.array([5.0, 6.0]), np.ones((2, 2))
    with pytest.raises(PrepInputError, match="no RIXS plane"):
        cut_map(plane_of(np.array([10.0, 11.0]), axis, values, axis_name="wavelength"), cut)
    plane = plane_of(np.array([10.0, 11.0]), axis, values)
    first = plane.coordinates[0]
    body = dump_body(plane)
    for name, unit, message in (
        ("delay", "eV", "no RIXS plane"),
        ("incident_energy", "keV", "in 'keV' and the axis in 'eV'"),
    ):
        changed = first.model_copy(update={"name": name, "unit": unit})
        wrong = SignalMap.model_validate({**body, "coordinates": (changed,)})
        with pytest.raises(PrepInputError, match=message):
            cut_map(wrong, cut)
    second = first.model_copy(update={"name": "y"})
    image = SignalMap.model_validate({**body, "coordinates": (first, second)})
    with pytest.raises(PrepInputError, match="no RIXS plane"):
        cut_map(image, cut)


def test_cuts_equal_numpy_slices_of_the_regridded_plane() -> None:
    plane = three_features(np.random.default_rng(3))
    moved = energy_transfer_map(plane, EnergyTransfer(step=0.3)).map
    values, sigma, masked = moved.plane(), sigma_of(moved), moved.masked_plane()
    for row in range(64):
        at = float(moved.coordinates[0].values[row])
        cut = cut_map(moved, MapCut(held="incident_energy", at=at))
        np.testing.assert_array_equal(cut.signal.values, values[row])
        np.testing.assert_array_equal(cut.signal.sigma, sigma[row])
        np.testing.assert_array_equal(cut.signal.axis, moved.axis)
        assert cut.signal.masked == tuple(np.flatnonzero(masked[row]))
        assert cut.signal.sigma_correlated
    for column in range(moved.axis.size):
        cut = cut_map(moved, MapCut(held="energy_transfer", at=float(moved.axis[column])))
        np.testing.assert_array_equal(cut.signal.values, values[:, column])
        np.testing.assert_array_equal(cut.signal.sigma, sigma[:, column])
        np.testing.assert_array_equal(cut.signal.axis, moved.coordinates[0].values)
        assert cut.signal.masked == tuple(np.flatnonzero(masked[:, column]))
        assert not cut.signal.sigma_correlated
    column = cut_map(plane, MapCut(held="emission_energy", at=float(plane.axis[17])))
    np.testing.assert_array_equal(column.signal.values, plane.plane()[:, 17])
    np.testing.assert_array_equal(column.signal.sigma, sigma_of(plane)[:, 17])


_SMALL: Final = plane_of(
    np.array([10.0, 11.0, 12.0, 13.0]),
    np.array([5.0, 6.0, 7.0]),
    np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [1.0, 1.0, 1.0]]),
    np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0], [1.0, 1.0, 1.0]]),
    masked=np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]], dtype=np.bool_),
)


def test_a_band_is_a_mean_or_a_sum_with_propagated_sigma() -> None:
    band = MapCut(held="incident_energy", at=11.0, width=2.0)
    mean = cut_map(_SMALL, band)
    assert mean.report.lines == (10.0, 11.0, 12.0)
    assert mean.report.n_per_sample == (3, 2, 3)
    assert mean.signal.values.tolist() == [4.0, 5.0, 6.0]
    root = np.sqrt(14.0) / 3.0
    np.testing.assert_allclose(error_of(mean.signal), [root, np.sqrt(10.0) / 2.0, root], rtol=1e-15)
    assert mean.signal.masked == ()
    pair = cut_map(_SMALL, MapCut(held="incident_energy", at=10.5, width=1.0))
    assert pair.report.n_per_sample == (2, 1, 2)
    assert pair.signal.values.tolist() == [2.5, 2.0, 4.5]
    assert pair.signal.masked == ()
    total = cut_map(_SMALL, band.model_copy(update={"combine": "sum"}))
    np.testing.assert_array_equal(total.signal.values, [12.0, np.nan, 18.0])
    np.testing.assert_allclose(
        error_of(total.signal), [np.sqrt(14.0), np.nan, np.sqrt(14.0)], rtol=1e-15
    )
    assert total.signal.masked == (1,)
    assert total.report.n_per_sample == (3, 0, 3)
    held = total.signal.conditions[-1]
    assert (held.name, held.value, held.unit) == ("incident_energy", 11.0, "eV")
    assert total.signal.parents == (content_hash(_SMALL),)
    assert total.content_id == content_hash(total.signal)


def test_a_cut_carries_its_definition() -> None:
    """The stored text is the preimage of the operation digest and makes the same cut again."""
    cut = MapCut(held="incident_energy", at=11.0, width=2.0, combine="sum")
    got = cut_map(_SMALL, cut)
    item = got.signal.metadata.get("cut_definition")
    assert item is not None
    assert isinstance(item.value, str)
    assert MapCut.model_validate_json(item.value) == cut
    assert cut_map(_SMALL, MapCut.model_validate_json(item.value)).content_id == got.content_id
    operation = got.signal.operation
    assert recorded_plan_hash(operation.name, item.value) == operation.digest


def test_a_band_across_the_axis_runs_over_the_incident_energy() -> None:
    cut = cut_map(_SMALL, MapCut(held="emission_energy", at=6.5, width=1.0, combine="sum"))
    assert cut.report.lines == (6.0, 7.0)
    np.testing.assert_array_equal(cut.signal.values, [5.0, np.nan, 17.0, 2.0])
    assert cut.signal.axis.tolist() == [10.0, 11.0, 12.0, 13.0]
    assert cut.signal.conditions[-1].value == 6.5


@pytest.mark.parametrize(
    ("width", "lines"),
    [
        (0.0, (11.0,)),
        (2.0 - 1e-9, (11.0,)),
        (2.0, (10.0, 11.0, 12.0)),
        (2.0 + 1e-9, (10.0, 11.0, 12.0)),
        (4.0, (10.0, 11.0, 12.0, 13.0)),
    ],
)
def test_both_ends_of_a_band_belong_to_it(width: float, lines: tuple[float, ...]) -> None:
    cut = cut_map(_SMALL, MapCut(held="incident_energy", at=11.0, width=width))
    assert cut.report.lines == lines


def test_a_cut_without_sigma_has_none_and_a_masked_point_stays_masked() -> None:
    bare = plane_of(
        _SMALL.coordinates[0].values, _SMALL.axis, _SMALL.plane(), masked=_SMALL.masked_plane()
    )
    for width in (0.0, 2.0):
        cut = cut_map(bare, MapCut(held="incident_energy", at=11.0, width=width))
        assert cut.signal.sigma is None
    row = cut_map(_SMALL, MapCut(held="incident_energy", at=11.0))
    assert row.signal.masked == (1,)
    assert row.signal.values.tolist() == [4.0, 5.0, 6.0]
    assert row.report.n_per_sample == (1, 0, 1)
    whole = plane_of(
        np.array([10.0, 11.0]),
        np.array([5.0, 6.0]),
        np.ones((2, 2)),
        np.ones((2, 2)),
        masked=np.array([[True, False], [True, False]]),
    )
    empty = cut_map(whole, MapCut(held="incident_energy", at=10.5, width=1.0))
    assert empty.signal.masked == (0,)
    assert np.isnan(empty.signal.values[0])


def test_cuts_the_plane_cannot_give_are_refused() -> None:
    moved = energy_transfer_map(_SMALL, EnergyTransfer(step=0.8)).map
    with pytest.raises(PrepInputError, match="no energy_transfer axis"):
        cut_map(_SMALL, MapCut(held="energy_transfer", at=4.0))
    with pytest.raises(PrepInputError, match="no emission_energy axis"):
        cut_map(moved, MapCut(held="emission_energy", at=6.0))
    two = MapCut(held="energy_transfer", at=4.4, width=0.9)
    assert np.count_nonzero(np.abs(moved.axis - 4.4) <= 0.45) == 2
    with pytest.raises(PrepInputError, match="sigma of a band is not known"):
        cut_map(moved, two)
    with pytest.raises(PrepInputError, match="no line lies within"):
        cut_map(_SMALL, MapCut(held="incident_energy", at=10.4, width=0.2))
    for at in (np.nextafter(10.0, 0.0), np.nextafter(13.0, 14.0)):
        with pytest.raises(CoordinateError, match="outside incident_energy"):
            cut_map(_SMALL, MapCut(held="incident_energy", at=at))
    with pytest.raises(PrepInputError, match="already"):
        cut_map(moved, MapCut(held="incident_energy", at=11.0, over_transfer=True))
    cut_map(moved, MapCut(held="incident_energy", at=11.0, width=2.0))


def test_specs_that_contradict_themselves_are_refused() -> None:
    with pytest.raises(ValidationError, match="over_transfer needs"):
        MapCut(held="incident_energy", at=1.0, width=1.0, over_transfer=True)
    with pytest.raises(ValidationError, match="over_transfer needs"):
        MapCut(held="emission_energy", at=1.0, over_transfer=True)
    with pytest.raises(ValidationError, match="lo and hi together"):
        EnergyTransfer(step=1.0, lo=1.0)
    with pytest.raises(ValidationError, match="lo and hi together"):
        EnergyTransfer(step=1.0, hi=1.0)
    with pytest.raises(ValidationError, match="lo < hi"):
        AxisWindow(lo=1.0, hi=1.0)
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValidationError):
            EnergyTransfer(step=bad)
        with pytest.raises(ValidationError):
            ElasticWindow(half_width=bad)


def test_the_sigma_of_bands_and_new_cells_is_the_scatter_over_seeds() -> None:
    """600 planes of white noise: the spread of every point within 10 % on average."""
    rng = np.random.default_rng(12)
    incident, emission = 50.0 + 0.7 * np.arange(8.0), 30.0 + 0.5 * np.arange(12.0)
    sigma = np.broadcast_to(np.linspace(0.5, 2.0, 12), (8, 12))
    bands, cells = [], []
    stated: list[Array] = []
    for _ in range(600):
        plane = plane_of(incident, emission, rng.normal(0.0, sigma), sigma)
        band = cut_map(plane, MapCut(held="emission_energy", at=32.0, width=2.0)).signal
        moved = energy_transfer_map(plane, EnergyTransfer(step=0.8)).map
        cell = cut_map(moved, MapCut(held="incident_energy", at=52.1)).signal
        keep = [i for i in range(cell.values.size) if i not in cell.masked]
        bands.append(band.values)
        cells.append(cell.values[keep])
        stated = [error_of(band), error_of(cell)[keep]]
    for drawn, want in zip((bands, cells), stated, strict=True):
        ratio = np.std(np.array(drawn), axis=0, ddof=1) / want
        assert ratio.size >= 5
        assert abs(ratio.mean() - 1.0) < 0.1
        assert np.abs(ratio - 1.0).max() < 5.0 / np.sqrt(2 * 599)


def test_a_row_over_the_energy_transfer_is_a_spectrum_a_fit_takes() -> None:
    """The elastic line and one loss at known places, inside four sigma of the fit."""
    rng = np.random.default_rng(7)
    emission = 60.0 + 0.1 * np.arange(200.0)
    incident = np.array([75.0, 76.0])
    loss = incident[:, None] - emission
    expected = 50.0 + 2000.0 * np.exp(-0.5 * (loss / 0.4) ** 2)
    expected += 900.0 * np.exp(-0.5 * ((loss - 4.2) / 0.6) ** 2)
    counts = rng.poisson(expected).astype(np.float64)
    plane = plane_of(incident, emission, counts, np.sqrt(np.maximum(counts, 1.0)))
    cut = cut_map(plane, MapCut(held="incident_energy", at=75.0, over_transfer=True))
    np.testing.assert_array_equal(cut.signal.axis, (75.0 - emission)[::-1])
    np.testing.assert_array_equal(cut.signal.values, counts[0, ::-1])
    np.testing.assert_array_equal(cut.signal.sigma, sigma_of(plane)[0, ::-1])
    elastic = GaussianPeak(
        id="elastic",
        amplitude=ParameterSpec(value=1500.0),
        center=ParameterSpec(value=0.1),
        sigma=ParameterSpec(value=0.5),
    )
    feature = GaussianPeak(
        id="loss",
        amplitude=ParameterSpec(value=700.0),
        center=ParameterSpec(value=4.0),
        sigma=ParameterSpec(value=0.5),
    )
    level = ConstantBackground(id="level", c=ParameterSpec(value=40.0))
    model = FitModel(components=(elastic, feature, level))
    fit = fit_signal(cut.signal, model)
    for peak, centre, width in ((elastic, 0.0, 0.4), (feature, 4.2, 0.6)):
        found = values_of(fit, peak)
        for cell, truth in ((found.center, centre), (found.sigma, width)):
            assert cell.engine_sigma is not None
            assert 0.0 < cell.engine_sigma < 0.05
            assert abs(cell.value - truth) < 4.0 * cell.engine_sigma
    moved = energy_transfer_map(plane, EnergyTransfer(step=0.15)).map
    row = cut_map(moved, MapCut(held="incident_energy", at=75.0)).signal
    with pytest.raises(FitError, match="correlated between points"):
        fit_signal(row, model)


def test_masked_points_turn_with_the_axis() -> None:
    cut = cut_map(_SMALL, MapCut(held="incident_energy", at=11.0, over_transfer=True))
    assert cut.signal.axis.tolist() == [4.0, 5.0, 6.0]
    assert cut.signal.values.tolist() == [6.0, 5.0, 4.0]
    lopsided = plane_of(
        np.array([10.0, 11.0]),
        np.array([5.0, 6.0, 7.0]),
        np.ones((2, 3)),
        masked=np.array([[True, False, False], [False, False, False]]),
    )
    turned = cut_map(lopsided, MapCut(held="incident_energy", at=10.0, over_transfer=True))
    assert turned.signal.masked == (2,)
    assert turned.report.n_per_sample == (1, 1, 0)


def _line_plane() -> SignalMap:
    # elastic lines of height 8 and 4 at the incident energies 6 and 7
    values = np.array([[1.0, 8.0, 2.0, 1.0], [1.0, 2.0, 4.0, 9.0]])
    return plane_of(np.array([6.0, 7.0]), np.array([5.0, 6.0, 7.0, 8.0]), values, np.sqrt(values))


def test_a_row_is_divided_by_the_height_of_its_elastic_line() -> None:
    plane = _line_plane()
    done = normalise_map(plane, Normalise(window=ElasticWindow(half_width=0.5)))
    assert done.report.divisor == (8.0, 4.0)
    np.testing.assert_allclose(done.report.sigma, np.sqrt([8.0, 4.0]), rtol=1e-15)
    np.testing.assert_array_equal(done.map.plane(), plane.plane() / [[8.0], [4.0]])
    np.testing.assert_array_equal(sigma_of(done.map), sigma_of(plane) / [[8.0], [4.0]])
    assert done.map.scale_sigma is not None
    np.testing.assert_allclose(done.map.scale_sigma, 1.0 / np.sqrt([8.0, 4.0]), rtol=1e-15)
    assert done.map.value_unit == "1"
    assert done.map.parents == (content_hash(plane),)
    wide = normalise_map(plane, Normalise(window=ElasticWindow(half_width=1.0)))
    assert wide.report.divisor == (8.0, 9.0)


def test_a_mean_divisor_has_the_sigma_of_a_mean() -> None:
    step = Normalise(window=AxisWindow(lo=5.0, hi=7.0), divisor="mean")
    done = normalise_map(_line_plane(), step)
    np.testing.assert_allclose(done.report.divisor, [11.0 / 3.0, 7.0 / 3.0], rtol=1e-15)
    np.testing.assert_allclose(done.report.sigma, np.sqrt([11.0, 7.0]) / 3.0, rtol=1e-15)


def test_the_uncertainty_of_the_divisor_enters_cuts_from_row_to_row_only() -> None:
    plane = normalise_map(_line_plane(), Normalise(window=ElasticWindow(half_width=0.5))).map
    row = cut_map(plane, MapCut(held="incident_energy", at=6.0))
    np.testing.assert_array_equal(row.signal.sigma, sigma_of(plane)[0])
    assert row.report.scale_sigma == pytest.approx(1.0 / np.sqrt(8.0), rel=1e-15)
    both = cut_map(plane, MapCut(held="incident_energy", at=6.5, width=1.0))
    assert both.report.scale_sigma == 0.5
    column = cut_map(plane, MapCut(held="emission_energy", at=8.0))
    assert column.report.scale_sigma is None
    values, sigma = plane.plane()[:, 3], sigma_of(plane)[:, 3]
    np.testing.assert_allclose(
        error_of(column.signal), np.sqrt(sigma**2 + values**2 / [8.0, 4.0]), rtol=1e-14
    )


def test_on_the_transfer_axis_the_elastic_line_lies_at_zero() -> None:
    moved = energy_transfer_map(_line_plane(), EnergyTransfer(step=1.0)).map
    done = normalise_map(moved, Normalise(window=ElasticWindow(half_width=0.5)))
    assert done.report.divisor == (8.0, 4.0)


def test_a_plane_without_sigma_is_normalised_without_one() -> None:
    line = _line_plane()
    plane = plane_of(line.coordinates[0].values, line.axis, line.plane())
    done = normalise_map(plane, Normalise(window=ElasticWindow(half_width=0.5)))
    assert done.report.sigma == ()
    assert done.map.sigma_plane() is None
    assert done.map.scale_sigma is None


def test_a_divisor_that_means_nothing_is_refused() -> None:
    values = np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    hidden = np.array([[False, False, True], [False, False, False]])
    plane = plane_of(np.array([10.0, 11.0]), np.array([5.0, 6.0, 7.0]), values, masked=hidden)
    with pytest.raises(PrepInputError, match="is 0, not positive"):
        normalise_map(plane, Normalise(window=AxisWindow(lo=5.0, hi=6.0)))
    with pytest.raises(PrepInputError, match=r"at 10 eV has no point in \[6.5, 7.5\]"):
        normalise_map(plane, Normalise(window=AxisWindow(lo=6.5, hi=7.5)))
    with pytest.raises(PrepInputError, match="has no point"):
        normalise_map(plane, Normalise(window=ElasticWindow(half_width=0.5)))
    mixed = energy_transfer_map(_SMALL, EnergyTransfer(step=0.8)).map
    window = AxisWindow(lo=4.0, hi=7.0)
    with pytest.raises(PrepInputError, match="sigma of their mean is not known"):
        normalise_map(mixed, Normalise(window=window, divisor="mean"))
    assert normalise_map(mixed, Normalise(window=window)).map.sigma_correlated


# The reference arithmetic. A row of the table: 11 leading cells, then five region sums the
# reference takes for pixels, then the detector.
_LEAD: Final = 11
_EXTRA: Final = 5
_SLOPE: Final = 1.25
_NAMES: Final = "mZ mX Energy Point I0 T1 T2 T3 T4 T5 Frame Roi1 Roi2 Roi3 Roi4 Roi5"
_LINE: Final = (5031.0, 5049.0)
"""An invented emission line, constant in emission energy."""


def port_mean(rows: Array) -> tuple[Array, Array]:
    """Average equal parts of the table: energies in eV, and counts as pixel by energy.

    Returns:
        tuple[Array, Array]: Mean incident energy, and mean counts from the twelfth column on.
    """
    points = np.unique(rows[:, 3]).size
    repeats = rows.shape[0] / points
    energy = np.sum(np.split(rows[:, 2] * 1000.0, repeats), axis=0) / repeats
    counts = [
        np.sum(np.split(rows[:, column], repeats), axis=0) / repeats
        for column in range(_LEAD, rows.shape[1])
    ]
    return energy, np.array(counts)


def port_emission(size: int, slope: float, offset: float) -> Array:
    """Give the emission energy of each column, with the stretched pixel number.

    Returns:
        Array: One energy per column.
    """
    return slope * np.linspace(0, size, size) + offset


def port_nearest(axis: Array, value: float) -> int:
    """Give the index of the closest point.

    Returns:
        int: The index.
    """
    return int(np.argmin(np.abs(axis - value)))


def port_elastic(energy: Array, emission: Array, counts: Array) -> Array:
    """Divide every spectrum by its maximum from 4 pixels below the elastic line to 3 above.

    Returns:
        Array: The normalised counts, pixel by energy.
    """
    out = np.zeros_like(counts)
    for i, value in enumerate(energy.tolist()):
        middle = port_nearest(emission, value)
        out[:, i] = counts[:, i] / np.max(counts[middle - 4 : middle + 4, i])
    return out


def port_line(emission: Array, counts: Array, lo: float, hi: float) -> Array:
    """Divide every spectrum by its maximum between two emission energies, the upper left out.

    Returns:
        Array: The normalised counts, pixel by energy.
    """
    part = counts[port_nearest(emission, lo) : port_nearest(emission, hi)]
    return counts / part.max(axis=0)


def port_yield(emission: Array, counts: Array, lo: float, hi: float) -> Array:
    """Add up an emission range, the upper end left out, and divide by the last point.

    Returns:
        Array: The partial yield.
    """
    total = counts[port_nearest(emission, lo) : port_nearest(emission, hi)].sum(axis=0)
    return total / total[-1]


def port_transfer_sum(
    energy: Array, emission: Array, counts: Array, rows: range, reach: tuple[int, int]
) -> Array:
    """Add spectra after moving each by whole pixels so that the elastic lines meet.

    Returns:
        Array: The sum from ``reach[0]`` pixels below the elastic line to ``reach[1]`` above.
    """
    total = np.zeros(sum(reach))
    for i in rows:
        middle = port_nearest(emission, float(energy[i]))
        total += counts[middle - reach[0] : middle + reach[1], i]
    return total


def beamline_table(step: float, *, scans: int = 3, seed: int = 5) -> Array:
    """Build a table: elastic line, one loss that follows it, one line that stays, Poisson noise.

    Returns:
        Array: 24 incident energies from 5070 eV per scan, 120 pixels of 1.25 eV from 5000 eV.
    """
    rng = np.random.default_rng(seed)
    pixel = 5000.0 + _SLOPE * np.arange(120.0)
    rows = []
    for _ in range(scans):
        for point in range(24):
            energy = 5070.0 + step * point
            expected = 3.0 + 400.0 * np.exp(-0.5 * ((pixel - energy) / 1.5) ** 2)
            expected += 150.0 * np.exp(-0.5 * ((pixel - energy + 21.0) / 2.0) ** 2)
            expected += 300.0 * np.exp(-0.5 * ((pixel - 5040.0) / 3.0) ** 2)
            counts = rng.poisson(expected)
            lead = [0.0, 0.0, energy / 1000.0, point, *([1.0] * 6), 7.0]
            rows.append([*lead, *([counts.sum()] * _EXTRA), *counts])
    return np.array(rows, dtype=np.float64)


def _text(rows: Array) -> bytes:
    # the table as the beamline writes it
    lines = [" ".join(repr(value) for value in row) for row in rows.tolist()]
    return (f"#{_NAMES}\n" + "\n".join(lines) + "\n").encode()


def read_table(rows: Array, **changes: str) -> SignalMap:
    """Read a table with its true calibration.

    Returns:
        SignalMap: The plane.
    """
    options = DetectorTableOptions.model_validate(
        {
            "incident_column": "Energy",
            "incident_unit": "keV",
            "step_column": "Point",
            "calibration": (5000.0, _SLOPE),
            "noise": "counts",
            **changes,
        }
    )
    return read_detector_map(_text(rows), path="maps/a.dat", options=options).map


def port_detector(rows: Array) -> tuple[Array, Array, Array]:
    """Run the reference on the detector alone, with the energies of the reader.

    Returns:
        tuple[Array, Array, Array]: Incident energy, emission energy, counts (pixel by energy).
    """
    energy, counts = port_mean(rows)
    return energy, 5000.0 + _SLOPE * np.arange(120.0), counts[_EXTRA:]


def test_the_mean_of_repeats_is_that_of_the_reference() -> None:
    rows = beamline_table(1.0)
    energy, counts = port_mean(rows)
    plane = read_table(rows)
    np.testing.assert_array_equal(plane.plane(), counts[_EXTRA:].T)
    np.testing.assert_allclose(plane.coordinates[0].values, energy, rtol=1e-15)
    assert plane.coordinates[0].values.size == 24


def test_the_reference_counts_region_sums_as_pixels() -> None:
    """Its constants fit its own count; read with them, a pixel would be 5 steps off."""
    rows = beamline_table(1.0)
    size = rows.shape[1] - _LEAD
    stretch = size / (size - 1)
    reference = port_emission(size, _SLOPE, 4990.0)[_EXTRA:]
    first = 4990.0 + _EXTRA * _SLOPE * stretch
    options = DetectorTableOptions(
        incident_column="Energy",
        step_column="Point",
        calibration=(first, _SLOPE * stretch),
    )
    ours = read_detector_map(_text(rows), path="maps/a.dat", options=options).map.axis
    np.testing.assert_allclose(ours, reference, rtol=1e-14)
    taken_over = 4990.0 + _SLOPE * np.arange(120.0)
    assert (reference - taken_over).min() > _EXTRA * _SLOPE


def test_the_reference_stops_at_a_cut_off_scan_and_the_reader_does_not() -> None:
    whole = beamline_table(1.0)
    short = np.concatenate([whole, beamline_table(1.0, scans=1, seed=6)[:10]])
    with pytest.raises(ValueError, match="equal division"):
        port_mean(short)
    np.testing.assert_array_equal(read_table(short).plane(), read_table(whole).plane())


def test_the_normalisations_are_those_of_the_reference() -> None:
    rows = beamline_table(1.0)
    energy, emission, counts = port_detector(rows)
    plane = read_table(rows)
    elastic = normalise_map(plane, Normalise(window=ElasticWindow(half_width=3.0 * _SLOPE)))
    np.testing.assert_allclose(
        elastic.map.plane(), port_elastic(energy, emission, counts).T, rtol=1e-14
    )
    line = normalise_map(plane, Normalise(window=AxisWindow(lo=_LINE[0], hi=_LINE[1])))
    np.testing.assert_allclose(line.map.plane(), port_line(emission, counts, *_LINE).T, rtol=1e-14)


def test_the_partial_yield_is_that_of_the_reference() -> None:
    rows = beamline_table(1.0)
    _, emission, counts = port_detector(rows)
    last = float(emission[port_nearest(emission, _LINE[1]) - 1])
    first = float(emission[port_nearest(emission, _LINE[0])])
    band = MapCut(
        held="emission_energy", at=(first + last) / 2.0, width=last - first, combine="sum"
    )
    ours = cut_map(read_table(rows), band).signal.values
    np.testing.assert_allclose(ours / ours[-1], port_yield(emission, counts, *_LINE), rtol=1e-14)


def test_the_mean_over_a_band_of_incident_energies_is_that_of_the_reference() -> None:
    rows = beamline_table(1.0)
    _, _, counts = port_detector(rows)
    ours = cut_map(read_table(rows), MapCut(held="incident_energy", at=5075.0, width=4.0))
    np.testing.assert_allclose(ours.signal.values, counts[:, 3:8].mean(axis=1), rtol=1e-14)


def test_the_transfer_sum_is_that_of_the_reference_where_whole_pixels_fit() -> None:
    """The incident energy steps by one pixel, so the reference rounds nothing."""
    rows = beamline_table(_SLOPE)
    energy, emission, counts = port_detector(rows)
    moved = energy_transfer_map(read_table(rows), EnergyTransfer(step=_SLOPE)).map
    band = MapCut(
        held="incident_energy",
        at=float(energy[4:12].mean()),
        width=float(energy[11] - energy[4]) + 0.1,
        combine="sum",
    )
    ours = cut_map(moved, band).signal
    want = port_transfer_sum(energy, emission, counts, range(4, 12), (40, 20))
    inside = (ours.axis > -20.0 * _SLOPE + 0.1) & (ours.axis < 40.0 * _SLOPE + 0.1)
    np.testing.assert_allclose(ours.values[inside], want[::-1], rtol=1e-12)


def test_whole_pixel_shifts_move_a_line_and_shares_do_not() -> None:
    emission = 5000.0 + _SLOPE * np.arange(120.0)
    energy = np.array([5070.5, 5071.75])
    values = np.exp(-0.5 * ((emission - energy[:, None]) / 2.0) ** 2)
    moved = energy_transfer_map(plane_of(energy, emission, values), EnergyTransfer(step=_SLOPE))
    total = np.nansum(moved.map.plane(), axis=0)
    assert abs((total * moved.map.axis).sum() / total.sum()) < 1e-6
    reference = port_transfer_sum(energy, emission, values.T, range(2), (20, 20))
    pixels = np.arange(-20.0, 20.0) * _SLOPE
    assert abs((reference * pixels).sum() / reference.sum()) == pytest.approx(0.5, abs=1e-6)


def test_the_figure_shows_the_plane_and_its_cuts() -> None:
    plane = three_features(np.random.default_rng(3))
    cuts = (
        MapCut(held="incident_energy", at=5063.0),
        MapCut(held="emission_energy", at=5060.0),
        MapCut(held="incident_energy", at=5068.0, width=1.0),
    )
    figure = plane_figure(plane, cuts)
    top, rows, columns = figure.panels
    picture = top.layers[0]
    assert isinstance(picture, Raster)
    assert np.array(picture.values).shape == (128, 64)
    np.testing.assert_array_equal(np.array(picture.values), plane.plane().T)
    assert (picture.x0, picture.x1) == (pytest.approx(5059.875), pytest.approx(5075.875))
    assert (picture.y0, picture.y1) == (pytest.approx(5034.8), pytest.approx(5086.0))
    rules = [layer for layer in top.layers if isinstance(layer, Rule)]
    assert [(r.orientation, round(r.value, 6)) for r in rules] == [
        ("vertical", 5063.0),
        ("vertical", 5067.5),
        ("vertical", 5068.5),
        ("horizontal", 5059.8),
    ]
    first, band = rows.layers
    assert isinstance(first, Line)
    assert isinstance(band, Line)
    assert first.label == "5063 eV"
    assert first.y == tuple(plane.plane()[12].tolist())
    assert first.color == rules[0].color != rules[1].color == rules[2].color == band.color
    (column,) = columns.layers
    assert isinstance(column, Line)
    assert column.x == tuple(plane.coordinates[0].values.tolist())
    assert figure.height_mm == 160.0
    assert plane_figure(plane).height_mm == 80.0
    assert picture.vmin == 0.0
    assert picture.vmax == pytest.approx(np.quantile(plane.plane(), 0.999), rel=1e-12)
    assert (top.x.label, top.y.label) == ("incident energy", "emission energy")
    assert [panel.x.label for panel in (rows, columns)] == ["emission energy", "incident energy"]


def test_the_old_way_round_turns_only_the_picture() -> None:
    values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    masked = np.array([[True, False, False], [False, False, True]])
    plane = plane_of(np.array([10.0, 11.0]), np.array([1.0, 2.0, 3.0]), values, masked=masked)
    cuts = (MapCut(held="incident_energy", at=11.0), MapCut(held="emission_energy", at=2.0))
    default, old = plane_figure(plane, cuts), plane_figure(plane, cuts, incident_axis="y")
    assert plane_figure(plane, cuts, incident_axis="x") == default
    assert old.panels[1:] == default.panels[1:]
    (new_top, old_top) = (default.panels[0], old.panels[0])
    for before, now in ((old_top.x, new_top.y), (old_top.y, new_top.x)):
        assert (before.label, before.unit, before.lo, before.hi) == (
            now.label,
            now.unit,
            now.lo,
            now.hi,
        )
    (new_picture, new_grey, *new_rules), (picture, grey, *rules) = new_top.layers, old_top.layers
    assert isinstance(picture, Raster)
    assert isinstance(new_picture, Raster)
    assert picture.values == ((2.0, 2.0, 3.0), (4.0, 5.0, 2.0))
    assert new_picture.values == tuple(zip(*picture.values, strict=True))
    assert (picture.x0, picture.x1, picture.y0, picture.y1) == (0.5, 3.5, 9.5, 11.5)
    assert (new_picture.y0, new_picture.y1, new_picture.x0, new_picture.x1) == (0.5, 3.5, 9.5, 11.5)
    assert (picture.vmin, picture.vmax) == (new_picture.vmin, new_picture.vmax)
    assert isinstance(grey, Rect)
    assert isinstance(new_grey, Rect)
    here = set(zip(grey.x0, grey.x1, grey.y0, grey.y1, strict=True))
    assert here == {(0.5, 1.5, 9.5, 10.5), (2.5, 3.5, 10.5, 11.5)}
    assert here == set(zip(new_grey.y0, new_grey.y1, new_grey.x0, new_grey.x1, strict=True))
    assert [r.orientation for r in rules if isinstance(r, Rule)] == ["horizontal", "vertical"]
    assert [r.orientation for r in new_rules if isinstance(r, Rule)] == ["vertical", "horizontal"]


def test_unmeasured_cells_are_grey_and_uneven_steps_show_the_nearest_row() -> None:
    values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    masked = np.array([[True, False, True], [False, False, False], [False, True, True]])
    plane = plane_of(np.array([10.0, 11.0, 14.0]), np.array([1.0, 2.0, 3.0]), values, masked=masked)
    (panel,) = plane_figure(plane, incident_axis="y").panels
    picture, grey = panel.layers
    assert isinstance(picture, Raster)
    assert isinstance(grey, Rect)
    assert picture.values == (
        (2.0, 2.0, 2.0),
        (4.0, 5.0, 6.0),
        (4.0, 5.0, 6.0),
        (7.0, 2.0, 2.0),
        (7.0, 2.0, 2.0),
    )
    corners = zip(grey.x0, grey.x1, grey.y0, grey.y1, strict=True)
    assert list(corners) == [
        (0.5, 1.5, 9.5, 10.5),
        (2.5, 3.5, 9.5, 10.5),
        (1.5, 3.5, 12.5, 13.5),
        (1.5, 3.5, 13.5, 14.5),
    ]
    (turned,) = plane_figure(plane).panels
    new_picture, new_grey = turned.layers
    assert isinstance(new_picture, Raster)
    assert isinstance(new_grey, Rect)
    assert new_picture.values == tuple(zip(*picture.values, strict=True))
    now = zip(new_grey.x0, new_grey.x1, new_grey.y0, new_grey.y1, strict=True)
    assert list(now) == [
        (9.5, 10.5, 0.5, 1.5),
        (12.5, 14.5, 1.5, 2.5),
        (9.5, 10.5, 2.5, 3.5),
        (12.5, 14.5, 2.5, 3.5),
    ]
    cut = plane_figure(plane, (MapCut(held="incident_energy", at=11.0, over_transfer=True),))
    line = cut.panels[1].layers[0]
    assert isinstance(line, Line)
    assert line.x == (1.0, 2.0, 3.0)


def test_figures_that_cannot_be_drawn_are_refused_and_flat_ones_can() -> None:
    axes = (np.array([10.0, 11.0]), np.array([1.0, 2.0]))
    with pytest.raises(PrepInputError, match="every point of the plane is masked"):
        plane_figure(plane_of(*axes, np.ones((2, 2)), masked=np.ones((2, 2), dtype=np.bool_)))
    flat = plane_figure(plane_of(*axes, np.zeros((2, 2)))).panels[0].layers[0]
    assert isinstance(flat, Raster)
    assert (flat.vmin, flat.vmax) == (0.0, 1.0)
    with pytest.raises(FigureBuildError):
        plane_figure(plane_of(*axes, np.zeros((2, 2))), norm="log")


def _bumps(at: float = 4.0) -> SignalMap:
    # five spectra with their peak at ``at`` on an axis from 0 to 20
    incident, emission = np.arange(10.0, 15.0), np.linspace(0.0, 20.0, 81)
    shape = np.exp(-0.5 * ((emission - at) / 1.5) ** 2)
    return plane_of(incident, emission, np.outer(10.0 * np.arange(1.0, 6.0), shape))


def test_every_axis_of_the_figure_states_its_unit() -> None:
    """The plane is in counts and keV on purpose: a unit left out or mixed up shows."""
    values = np.arange(12.0).reshape(3, 4)
    plane = SignalMap(
        source=_SOURCE,
        coordinates=(
            MapCoordinate(name="incident_energy", unit="keV", values=np.array([5.0, 6.0, 7.0])),
        ),
        axis_name="emission_energy",
        axis=np.array([1.0, 2.0, 3.0, 4.0]),
        axis_unit="keV",
        value_unit="photons",
        values=tuple(values),
    )
    cuts = (MapCut(held="incident_energy", at=6.0), MapCut(held="emission_energy", at=2.0))
    figure = plane_figure(plane, cuts)
    top, row, column = figure.panels
    assert [(p.x.label, p.x.unit, p.y.label, p.y.unit) for p in figure.panels] == [
        ("incident energy", "keV", "emission energy", "keV"),
        ("emission energy", "keV", "intensity", "photons"),
        ("incident energy", "keV", "intensity", "photons"),
    ]
    assert top.layers[0].label == "intensity (photons)"
    assert [line.label for panel in (row, column) for line in panel.layers] == ["6 keV", "2 keV"]
    assert figure.description == "RIXS plane of 3 by 4 points with 2 cuts; grey is not measured"


def test_the_picture_is_twice_as_high_as_each_panel_of_cuts() -> None:
    cuts = (MapCut(held="incident_energy", at=11.0), MapCut(held="emission_energy", at=4.0))
    assert plane_figure(_bumps(), cuts).row_ratios == (2.0, 1.0, 1.0)
    assert plane_figure(_bumps(), cuts[:1]).row_ratios == (2.0, 1.0)


def test_a_masked_point_is_left_out_of_the_line_of_a_cut_and_grey_in_the_picture() -> None:
    values = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    masked = np.array([[False, False, True, False], [False, False, False, False]])
    plane = plane_of(np.array([10.0, 11.0]), np.array([1.0, 2.0, 3.0, 4.0]), values, masked=masked)
    figure = plane_figure(plane, (MapCut(held="incident_energy", at=10.0),), incident_axis="y")
    line, grey = figure.panels[1].layers[0], figure.panels[0].layers[1]
    assert isinstance(line, Line)
    assert (line.x, line.y) == ((1.0, 2.0, 4.0), (1.0, 2.0, 4.0))
    assert isinstance(grey, Rect)
    assert (grey.x0, grey.x1, grey.y0, grey.y1) == ((2.5,), (3.5,), (9.5,), (10.5,))
    red, green, blue = (int(grey.color[i : i + 2], 16) for i in (1, 3, 5))
    assert red == green == blue
    assert grey.color not in NEUTRAL.palette


def test_more_than_three_cuts_have_their_names_at_the_peaks() -> None:
    """The lines peak at 4 on an axis up to 20; a name at the right end would stand near 20."""
    cuts = tuple(MapCut(held="incident_energy", at=at) for at in (10.0, 11.0, 12.0, 13.0))
    layers = plane_figure(_bumps(), cuts).panels[1].layers
    names = [layer for layer in layers if isinstance(layer, Text)]
    assert [name.text for name in names] == ["10 eV", "11 eV", "12 eV", "13 eV"]
    assert all(name.x < 10.0 for name in names)


def test_the_figure_has_the_size_and_colours_of_its_target() -> None:
    target = NEUTRAL.model_copy(
        update={"id": "column", "width_mm": 85.0, "font_size_pt": 7.0, "palette": ("#123456",)}
    )
    figure = plane_figure(_bumps(), (MapCut(held="incident_energy", at=11.0),), target=target)
    assert (figure.target_id, figure.width_mm, figure.font_size_pt) == ("column", 85.0, 7.0)
    line = figure.panels[1].layers[0]
    assert isinstance(line, Line)
    assert line.color == "#123456"


def test_a_normalised_plane_keeps_the_conditions_it_was_measured_under() -> None:
    held = (Condition(name="temperature", value=10.0, unit="K"),)
    line = _line_plane()
    plane = plane_of(line.coordinates[0].values, line.axis, line.plane(), conditions=held)
    done = normalise_map(plane, Normalise(window=ElasticWindow(half_width=0.5)))
    assert done.map.conditions == held


def test_refused_planes_say_what_is_wrong_and_what_to_do() -> None:
    line, narrow = _line_plane(), Normalise(window=AxisWindow(lo=5.2, hi=5.8))
    dark = plane_of(line.coordinates[0].values, line.axis, np.zeros((2, 4)))
    hidden = plane_of(
        line.coordinates[0].values, line.axis, line.plane(), masked=np.ones((2, 4), np.bool_)
    )
    mixed = energy_transfer_map(_SMALL, EnergyTransfer(step=0.8)).map
    mean = Normalise(window=AxisWindow(lo=4.0, hi=7.0), divisor="mean")
    for act, problem, step in (
        (
            lambda: normalise_map(line, narrow),
            "the row at 6 eV has no point in [5.2, 5.8]",
            "widen the window, or choose one the detector covers",
        ),
        (
            lambda: normalise_map(dark, Normalise(window=ElasticWindow(half_width=0.5))),
            "the divisor of the row at 6 is 0, not positive",
            "choose a window that holds a line",
        ),
        (
            lambda: normalise_map(mixed, mean),
            "neighbouring points share noise, so the sigma of their mean is not known",
            "normalise the plane before its axis is changed",
        ),
        (
            lambda: plane_figure(hidden),
            "every point of the plane is masked",
            "draw a plane with at least one usable value",
        ),
    ):
        with pytest.raises(PrepInputError) as caught:
            act()
        assert (caught.value.problem, caught.value.next_step) == (problem, step)


def test_a_window_beyond_the_largest_float_is_refused_by_the_name_of_the_axis() -> None:
    plane = plane_of(np.array([1e308, 1.1e308]), np.array([5.0, 6.0]), np.ones((2, 2)))
    with pytest.raises(CoordinateError, match="is not a finite range on emission_energy"):
        normalise_map(plane, Normalise(window=ElasticWindow(half_width=1e308)))


def test_a_fine_axis_is_thinned_for_the_picture_only() -> None:
    fine = np.linspace(0.0, 1.0, 2501)
    plane = plane_of(np.array([10.0, 11.0]), fine, np.tile(fine, (2, 1)))
    figure = plane_figure(plane, (MapCut(held="emission_energy", at=0.5),))
    picture = figure.panels[0].layers[0]
    assert isinstance(picture, Raster)
    assert (len(picture.values), len(picture.values[0])) == (2000, 2)


@pytest.mark.nightly
def test_the_features_of_a_rixs_plane_are_recovered_within_the_bounds_in_2000_planes() -> None:
    """Height, both energies and both widths of three features, by the image fit in core."""
    made = make_run("plane")
    assert misses("plane", made) == []
    assert other_figures(made, load_record().runs["plane"]) == []


@pytest.mark.parametrize(
    ("cut", "counts"),
    [
        (MapCut(held="incident_energy", at=11.0), True),
        (MapCut(held="emission_energy", at=6.0), True),
        (MapCut(held="incident_energy", at=11.0, width=0.5), True),
        (MapCut(held="incident_energy", at=11.0, width=2.0, combine="sum"), True),
        (MapCut(held="incident_energy", at=11.0, width=2.0), False),
        (MapCut(held="emission_energy", at=6.0, width=2.0), False),
    ],
)
def test_the_mean_of_several_lines_is_no_count(cut: MapCut, *, counts: bool) -> None:
    """A sum of counts is a count with the root of itself as sigma, their mean is not."""
    values = np.array([[4.0, 9.0, 1.0], [16.0, 25.0, 4.0], [9.0, 4.0, 1.0]])
    plane = plane_of(
        np.array([10.0, 11.0, 12.0]),
        np.array([5.0, 6.0, 7.0]),
        values,
        np.sqrt(values),
        metadata=Metadata(items=(COUNTS_DECLARATION,)),
    )
    made = cut_map(plane, cut).signal
    assert (made.metadata.declared_noise() == "counts") is counts
    if counts:
        assert made.sigma is not None
        np.testing.assert_allclose(made.sigma**2, made.values, rtol=1e-15)


@pytest.mark.parametrize("name", ["energy_transfer", "Energy_Transfer"])
def test_a_condition_with_the_name_of_the_new_axis_is_refused(name: str) -> None:
    plane = plane_of(
        np.array([10.0, 11.0]),
        np.array([5.0, 6.0, 7.0]),
        np.ones((2, 3)),
        np.ones((2, 3)),
        conditions=(Condition(name=name, value=1.0, unit="eV"),),
    )
    with pytest.raises(PrepInputError, match=r"has the name of the new axis.*rename the condition"):
        energy_transfer_map(plane, EnergyTransfer(step=1.0))
