"""An exported map reads back bit for bit from HDF5 and from text."""

import csv
import io
import sys

import h5py
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from tests.image_fixtures import Array, image

from spectrafit.modules.map_export import NEXUS_GROUP, map_to_long, map_to_nexus
from spectrafit.project import SourceFile, content_hash
from spectrafit.project.maps import MapCoordinate, SignalMap, masked_rows
from spectrafit.reading import HyperslabOptions, Index, Span, open_hdf5
from spectrafit.reading.nexus import Hdf5ExtraMissingError


def _full(n_coordinates: int) -> SignalMap:
    """Build a map with awkward numbers in every field.

    Args:
        n_coordinates (int): Coordinates per pixel, 1 or 2.

    Returns:
        SignalMap: Six pixels by nine points, two of them masked, one without a value.
    """
    rng = np.random.default_rng(51)
    values = rng.normal(0.0, 1.0, (6, 9))
    # read from text: the last bit of a power of ten from numpy depends on the processor
    values *= [[float(f"1e{power}") for power in row] for row in rng.integers(-300, 300, (6, 9))]
    values[0, 0], values[0, 1] = 5e-324, np.nextafter(1.0, 2.0)
    masked = np.zeros((6, 9), dtype=np.bool_)
    masked[2, 4] = masked[5, 8] = True
    values[2, 4] = np.nan
    sigma = rng.uniform(1e-9, 1e9, (6, 9))
    sigma[2, 4] = np.nan
    places = [np.repeat([0.1, 1 / 3], 3), np.tile([0.1, 0.2, 0.7], 2)]
    if n_coordinates == 1:
        places = [np.cumsum(rng.uniform(0.0, 1.0, 6))]
    return SignalMap(
        source=SourceFile(path="maps/a.dat", sha256="sha256:" + "ab" * 32),
        coordinates=tuple(
            MapCoordinate(name=name, unit="mm", values=place)
            for name, place in zip("xy", places, strict=False)
        ),
        axis_name="emission_energy",
        axis=np.cumsum(rng.uniform(0.0, 1.0, 9)),
        axis_unit="eV",
        value_unit="counts",
        values=tuple(values),
        sigma=tuple(sigma),
        masked=masked_rows(masked),
        scale_sigma=rng.uniform(0.0, 0.1, 6),
    )


def _long_columns(text: str) -> tuple[list[str], Array]:
    # header and numbers of a long table, an empty cell as NaN
    lines = text.splitlines()
    rows = list(csv.reader(lines[1:]))
    return rows[0], np.array([[float(cell or "nan") for cell in row] for row in rows[1:]])


@pytest.mark.parametrize("n_coordinates", [1, 2])
def test_a_nexus_file_reads_back_bit_for_bit(n_coordinates: int) -> None:
    plane = _full(n_coordinates)
    sigma, scale = plane.sigma_plane(), plane.scale_sigma
    assert sigma is not None
    assert scale is not None
    with h5py.File(io.BytesIO(map_to_nexus(plane)), "r") as file:
        data = file[NEXUS_GROUP]
        wanted = {"signal": plane.plane(), "signal_errors": sigma, "axis": plane.axis}
        wanted |= {"row_scale_errors": scale}
        wanted |= {f"coordinate_{k}": c.values for k, c in enumerate(plane.coordinates, 1)}
        for name, array in wanted.items():
            assert data[name].dtype == np.float64
            assert data[name][()].tobytes() == array.tobytes(), name
        np.testing.assert_array_equal(data["signal_mask"][()], plane.masked_plane())
        assert set(data) == {*wanted, "signal_mask"}
        assert (data.attrs["NX_class"], data.attrs["signal"]) == ("NXdata", "signal")
        assert data.attrs["map_id"] == content_hash(plane)
        assert (data["axis"].attrs["units"], data["signal"].attrs["units"]) == ("eV", "counts")
        assert data["axis"].attrs["long_name"] == "emission_energy"
        assert not data["signal_errors"].attrs["correlated_along_axis"]


def test_the_reader_of_nexus_files_gives_the_same_row() -> None:
    values = np.random.default_rng(52).normal(0.0, 1e5, (4, 7))
    plane = image(values, axis=np.cumsum(np.full(7, 0.1)))
    options = HyperslabOptions(
        dataset=f"{NEXUS_GROUP}/signal", selection=(Index(at=2), Span(start=0, stop=7))
    )
    read = open_hdf5(map_to_nexus(plane), path="maps/a.nxs").read_hyperslab(options)
    assert read.values.tobytes() == values[2].tobytes()
    assert read.axis.tobytes() == plane.axis.tobytes()
    assert (read.axis_unit, read.value_unit) == ("px", "counts")


@pytest.mark.parametrize("n_coordinates", [1, 2])
def test_a_long_table_reads_back_bit_for_bit(n_coordinates: int) -> None:
    plane = _full(n_coordinates)
    text = map_to_long(plane)
    header, table = _long_columns(text)
    names = ["x [mm]", "y [mm]"][:n_coordinates]
    assert header == [
        *names,
        "emission_energy [eV]",
        "value [counts]",
        "sigma [counts]",
        "masked",
        "row scale sigma [1]",
    ]
    assert text.splitlines()[0] == f"# map {content_hash(plane)}"
    columns = dict(zip(header, table.T, strict=True))
    sigma, scale = plane.sigma_plane(), plane.scale_sigma
    assert sigma is not None
    assert scale is not None
    for name, coordinate in zip(names, plane.coordinates, strict=True):
        assert columns[name].tobytes() == np.repeat(coordinate.values, 9).tobytes()
    assert columns["emission_energy [eV]"].tobytes() == np.tile(plane.axis, 6).tobytes()
    assert columns["value [counts]"].tobytes() == plane.plane().tobytes()
    assert columns["sigma [counts]"].tobytes() == sigma.tobytes()
    assert columns["masked"].tolist() == plane.masked_plane().ravel().tolist()
    assert columns["row scale sigma [1]"].tobytes() == np.repeat(scale, 9).tobytes()


@given(
    st.lists(
        st.lists(st.floats(allow_nan=False, allow_infinity=False), min_size=3, max_size=3),
        min_size=2,
        max_size=4,
    )
)
def test_any_values_survive_both_forms(rows: list[list[float]]) -> None:
    plane = image(np.array(rows))
    _, table = _long_columns(map_to_long(plane))
    assert table[:, 2].tobytes() == plane.plane().tobytes()
    with h5py.File(io.BytesIO(map_to_nexus(plane)), "r") as file:
        assert file[f"{NEXUS_GROUP}/signal"][()].tobytes() == plane.plane().tobytes()
        assert "signal_errors" not in file[NEXUS_GROUP]


def test_shared_noise_is_named_in_both_forms() -> None:
    ones = np.ones((2, 2))
    plane = image(ones, sigma=ones, sigma_correlated=True)
    assert "correlated sigma [counts]" in _long_columns(map_to_long(plane))[0]
    with h5py.File(io.BytesIO(map_to_nexus(plane)), "r") as file:
        assert file[f"{NEXUS_GROUP}/signal_errors"].attrs["correlated_along_axis"]


def test_without_h5py_the_missing_extra_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(Hdf5ExtraMissingError, match=r"spectrafit\[hdf5\]"):
        map_to_nexus(image(np.ones((2, 2))))
