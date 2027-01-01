"""The stored map document: grid rules, uncertainties and a round trip with equal hashes.

The round trip reads a map from a detector table, stores it, fits every pixel,
writes the report and reads both back; `tests/test_map_fit.py` has the rest of the fits.
`SignalMap` joins `STORED_TYPES` with the integration step, so the store tests use a registry
of their own.
"""

import copy
import pickle
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import JsonValue, ValidationError

from spectrafit.fitting import (
    map_fit_csv,
    map_fit_report,
    map_items,
    pixel_signal,
    read_map_fit_csv,
    run_batch,
)
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
)
from spectrafit.project import ObjectStore, SourceFile, content_hash
from spectrafit.project.conditions import Condition
from spectrafit.project.maps import MapCoordinate, Plane, SignalMap, masked_rows
from spectrafit.project.tiers import ConditionError, RawSignal, with_conditions
from spectrafit.reading.detector_map import DetectorTableOptions, read_detector_map
from spectrafit.schema import (
    Registry,
    SchemaError,
    SchemaVer,
    canonical_json,
    dump_body,
    dump_envelope,
    load_input,
    read_stored,
)

_ID: Final = "sha256:" + "ab" * 32
_OTHER: Final = "sha256:" + "cd" * 32


def map_registry() -> Registry:
    """Build a registry that knows the map type.

    Returns:
        Registry: Only `SignalMap`.
    """
    registry = Registry()
    registry.register(SignalMap)
    return registry


def _body(**changes: JsonValue) -> dict[str, JsonValue]:
    """Give the body of a valid 2 by 3 map, some fields replaced; None leaves a field out.

    Returns:
        dict[str, JsonValue]: The body as JSON values.
    """
    body: dict[str, JsonValue] = {
        "source": {"path": "maps/a.dat", "sha256": _ID},
        "coordinates": [{"name": "incident_energy", "unit": "eV", "values": [10.0, 11.0]}],
        "axis_name": "emission_energy",
        "axis": [1.0, 2.0, 4.0],
        "axis_unit": "eV",
        "value_unit": "counts",
        "values": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        "sigma": [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
    }
    body.update(changes)
    return {key: value for key, value in body.items() if value is not None}


def _coordinates(*columns: list[float]) -> list[JsonValue]:
    # one coordinate per column, named x and y
    return [
        {"name": name, "unit": "mm", "values": list(column)}
        for name, column in zip("xy", columns, strict=False)
    ]


def _conditions(*names: str, unit: str = "K") -> list[JsonValue]:
    # one condition per name
    return [{"name": name, "value": 1.0, "unit": unit} for name in names]


def _synthetic_map() -> SignalMap:
    """Read 64 incident energies by 128 pixels, three Gaussian features, Poisson noise.

    Returns:
        SignalMap: The map `read_detector_map` makes of the table.
    """
    rng = np.random.default_rng(20261222)
    incident = 5.06 + 0.00025 * np.arange(64)
    pixel = np.arange(128.0)
    expected = 5.0 + sum(
        height
        * np.exp(-0.5 * ((incident[:, None] - at) / 0.002) ** 2)
        * np.exp(-0.5 * ((pixel - line) / 4.0) ** 2)
        for height, at, line in ((300.0, 5.063, 30.0), (200.0, 5.068, 64.0), (150.0, 5.072, 100.0))
    )
    rows = [
        f"{energy!r} {step} " + " ".join(str(count) for count in rng.poisson(line))
        for step, (energy, line) in enumerate(zip(incident.tolist(), expected, strict=True))
    ]
    raw = ("#Energy Step\n" + "\n".join(rows) + "\n").encode()
    options = DetectorTableOptions(
        incident_column="Energy",
        incident_unit="keV",
        step_column="Step",
        calibration=(5000.0, 0.5),
        noise="counts",
    )
    return read_detector_map(raw, path="maps/synthetic.dat", options=options).map


_LINES: Final = {"a": 5015.0, "b": 5032.0, "c": 5050.0}
"""Emission energy of the three features, in eV; their width is 2 eV."""


def _lines_on_a_level() -> FitModel:
    """Build the model of every pixel: the three lines with free heights on a free level.

    Returns:
        FitModel: Linear in its four free parameters, so numpy gives the same optimum.
    """
    lines = tuple(
        GaussianPeak(
            id=name,
            amplitude=ParameterSpec(value=10.0),
            center=ParameterSpec(value=at, vary=False),
            sigma=ParameterSpec(value=2.0, vary=False),
        )
        for name, at in _LINES.items()
    )
    return FitModel(components=(*lines, ConstantBackground(id="bg", c=ParameterSpec(value=1.0))))


def _numpy_heights(plane: SignalMap) -> Plane:
    """Solve every pixel with numpy: the reference of the fits.

    Returns:
        Plane: Per pixel the three heights and the level of the weighted least-squares optimum.
    """
    curves = [np.exp(-0.5 * ((plane.axis - at) / 2.0) ** 2) for at in _LINES.values()]
    design = np.column_stack([*curves, np.ones(plane.axis.size)])
    return np.stack(
        [
            np.linalg.lstsq(design / sigma[:, None], values / sigma, rcond=None)[0]
            for values, sigma in zip(plane.values, plane.sigma, strict=True)
        ]
    )


_FRESH_READ: Final = """
import sys
from pathlib import Path
from spectrafit.fitting import read_map_fit_csv
from spectrafit.project import ObjectStore, content_hash
from spectrafit.project.maps import SignalMap
from spectrafit.schema import Registry
known = Registry()
known.register(SignalMap)
kept = ObjectStore(root=Path(sys.argv[1])).get(SignalMap, sys.argv[2], known).document
report = read_map_fit_csv(Path(sys.argv[3]).read_bytes().decode())
assert report.map_id == content_hash(kept)
for told, held in zip(report.coordinates, kept.coordinates, strict=True):
    assert (told.name, told.unit) == (held.name, held.unit)
    assert told.values == tuple(held.values.tolist())
sys.stdout.write(content_hash(kept) + " " + report.content_digest)
"""
"""Reads the stored map and the report file in a process that has seen neither."""


def test_a_synthetic_map_round_trips_through_the_2d_document_types(tmp_path: Path) -> None:
    """Read, store, fit per pixel, report, re-read: equal hashes and the same coordinates."""
    read = _synthetic_map()
    assert read.plane().shape == (64, 128)
    store = ObjectStore(root=tmp_path / "store")
    content_id = store.put(read, map_registry())

    table = run_batch(map_items(read), _lines_on_a_level())
    report = map_fit_report(read, table)
    fitted = [
        [parameter.value for parameter in row.result.outcome.parameters if parameter.vary]
        for row in table.rows
        if row.result is not None
    ]
    np.testing.assert_allclose(fitted, _numpy_heights(read), rtol=1e-6, atol=1e-6)
    path = tmp_path / "report.csv"
    path.write_bytes(map_fit_csv(report).encode())

    again = store.get(SignalMap, content_id, map_registry()).document
    told = read_map_fit_csv(path.read_bytes().decode())

    assert content_id == content_hash(read) == content_hash(again) == told.map_id
    assert again == read
    assert again.coordinates[0].values.tobytes() == read.coordinates[0].values.tobytes()
    assert again.axis.tobytes() == read.axis.tobytes()
    assert again.plane().tobytes() == read.plane().tobytes()
    assert told == report == map_fit_report(again, table)
    assert told.content_digest == report.content_digest
    (coordinate,) = told.coordinates
    assert (coordinate.name, coordinate.unit) == ("incident_energy", "eV")
    assert np.array(coordinate.values).tobytes() == read.coordinates[0].values.tobytes()

    fresh = subprocess.run(  # noqa: S603  # our interpreter, a fixed script
        [sys.executable, "-c", _FRESH_READ, str(tmp_path / "store"), content_id, str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert fresh.stdout.split() == [content_id, report.content_digest]


def test_a_map_of_an_image_has_two_coordinates_per_pixel() -> None:
    body = _body(coordinates=_coordinates([0.0, 0.0], [0.0, 1.0]))
    image = SignalMap.model_validate(body)
    assert [c.name for c in image.coordinates] == ["x", "y"]
    assert SignalMap.model_validate(dump_body(image)) == image


def test_the_origin_decides_the_tier() -> None:
    read = SignalMap.model_validate(_body())
    operation: JsonValue = {"name": "rixs_normalise", "digest": _OTHER}
    derived = SignalMap.model_validate(
        _body(source=None, parents=[_ID], operation=operation, metadata=_BY)
    )
    assert (read.tier, derived.tier) == ("L0", "L1")


_OPERATION: Final[JsonValue] = {"name": "x", "digest": _OTHER}
_BY: Final[JsonValue] = {
    "items": [{"key": "map_definition", "value": "{}", "source": "reader_derived"}]
}


@pytest.mark.parametrize(
    ("source", "parents", "operation", "valid"),
    [
        (True, False, False, True),
        (True, False, True, False),
        (True, True, False, False),
        (True, True, True, False),
        (False, True, True, True),
        (False, True, False, False),
        (False, False, True, False),
        (False, False, False, False),
    ],
)
def test_a_map_is_either_read_or_derived(
    source: bool,  # noqa: FBT001  # a row of the decision table
    parents: bool,  # noqa: FBT001  # as above
    operation: bool,  # noqa: FBT001  # as above
    valid: bool,  # noqa: FBT001  # as above
) -> None:
    changes: dict[str, JsonValue] = {
        "parents": [_ID] if parents else [],
        "operation": _OPERATION if operation else None,
    }
    if not source:
        changes["source"] = None
    if valid:
        metadata = _BY if operation else None
        SignalMap.model_validate(_body(**changes, metadata=metadata))
        return
    with pytest.raises(ValidationError, match="either a source file, or parents"):
        SignalMap.model_validate(_body(**changes))


def test_two_names_that_differ_in_case_only_get_a_hint() -> None:
    """Temperature and time are a usual pair, so the message proposes names for them."""
    with pytest.raises(SchemaError) as caught:
        load_input(SignalMap, _body(conditions=_conditions("T", "t")))
    assert str(caught.value) == (
        "different names are needed, and upper and lower case do not count: 'T' and 't' are the "
        "same. Next step: give each a full name of its own, such as temperature and time."
    )
    with pytest.raises(ConditionError) as refused:
        with_conditions(
            RawSignal(
                axis=np.array([1.0, 2.0]),
                values=np.array([1.0, 2.0]),
                axis_unit="eV",
                value_unit="counts",
                source=SourceFile(path="maps/a.dat", sha256=_ID),
            ),
            (Condition(name="T", value=1.0, unit="K"), Condition(name="t", value=1.0, unit="s")),
        )
    assert str(refused.value) == str(caught.value), "one text for a map and a spectrum"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"source": None, "parents": [_ID, _ID], "operation": _OPERATION}, "parent occurs twice"),
        ({"axis": [1.0, 2.0, 2.0]}, "strictly increasing"),
        ({"axis": [1.0], "values": [[1.0], [2.0]], "sigma": []}, "2 or more"),
        ({"values": [[1.0, 2.0, 3.0]]}, "at least 2 items"),
        ({"values": [[1.0, 2.0, 3.0], [4.0, 5.0]]}, "values must have 2 rows of 3"),
        ({"sigma": [[1.0, 1.0, 1.0]]}, "sigma must have 2 rows of 3"),
        ({"coordinates": _coordinates([1.0])}, "one value per pixel"),
        ({"coordinates": _coordinates([1.0, 1.0])}, "must rise"),
        ({"coordinates": _coordinates([2.0, 1.0])}, "must rise"),
        ({"coordinates": _coordinates([0.0, 0.0], [1.0, 1.0])}, "must rise"),
        ({"coordinates": _coordinates([0.0, 0.0], [1.0, 0.0])}, "must rise"),
        ({"coordinates": _coordinates([0.0, 1.0]) * 2}, "different names"),
        ({"axis_name": "incident_energy"}, "different names"),
        ({"axis_name": "Incident_Energy"}, "different names"),
        ({"conditions": _conditions("incident_energy")}, "different names"),
        ({"conditions": _conditions("INCIDENT_ENERGY")}, "different names"),
        ({"conditions": _conditions("emission_energy")}, "different names"),
        ({"conditions": _conditions("t", "T")}, "different names"),
        ({"conditions": _conditions("\u00b5", "\u03bc")}, "different names"),
        ({"axis_name": "a\nb"}, "axis name .* is not one line"),
        ({"axis_unit": " "}, "axis unit .* is not one line"),
        ({"value_unit": " "}, "value unit .* is not one line"),
        ({"value_unit": "counts "}, "value unit .* is not one line"),
        ({"conditions": _conditions("t\t")}, "condition name .* is not one line"),
        ({"conditions": _conditions("t", unit=" ")}, "condition unit .* is not one line"),
        (
            {"coordinates": [{"name": " x", "unit": "eV", "values": [1.0, 2.0]}]},
            "coordinate name .* is not one line",
        ),
        (
            {"coordinates": [{"name": "x", "unit": "\u200b", "values": [1.0, 2.0]}]},
            "coordinate unit .* is not one line",
        ),
        ({"coordinates": []}, "at least 1 item"),
        ({"masked": [[], []]}, "one entry per pixel, or none"),
        ({"masked": [[0]]}, "one entry per pixel, or none"),
        ({"masked": [[], [3]]}, "ascending, distinct and on the axis"),
        ({"masked": [[], [1, 0]]}, "ascending, distinct and on the axis"),
        ({"masked": [[], [1, 1]]}, "ascending, distinct and on the axis"),
        ({"values": [[1.0, 2.0, 3.0], [None, 5.0, 6.0]]}, "null at an unmasked point"),
        ({"sigma": [[1.0, 1.0, 1.0], [None, 2.0, 2.0]]}, "sigma must be positive"),
        ({"sigma": [[1.0, 1.0, 1.0], [0.0, 2.0, 2.0]]}, "sigma must be positive"),
        ({"sigma": [], "sigma_correlated": True}, "only stored together with sigma"),
        ({"scale_sigma": [0.1]}, "one value per pixel"),
        ({"scale_sigma": [0.1, -1e-300]}, "not negative"),
        ({"sigma": [], "scale_sigma": [0.1, 0.1]}, "scale_sigma is only stored together with"),
        (
            {"conditions": [{"name": "t", "value": 1.0, "unit": "K"}] * 2},
            "duplicate condition names",
        ),
    ],
)
def test_a_map_that_contradicts_itself_is_refused(
    changes: Mapping[str, JsonValue], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        SignalMap.model_validate(_body(**changes))


def test_names_that_differ_and_a_condition_without_a_unit_are_allowed() -> None:
    """Whatever a map allows, the conditions of one of its pixels can take one more."""
    plane = SignalMap.model_validate(_body(conditions=_conditions("ph", "phase", unit="")))
    assert [condition.unit for condition in plane.conditions] == ["", ""]
    warm = Condition(name="temperature", value=20.0, unit="K")
    pixel = pixel_signal(plane, 0)
    signal = RawSignal(
        axis=pixel.axis,
        values=pixel.values,
        axis_unit=pixel.axis_unit,
        value_unit=pixel.value_unit,
        source=SourceFile(path="maps/a.dat", sha256=_ID),
        conditions=pixel.conditions,
    )
    assert with_conditions(signal, (warm,)).conditions == (*pixel.conditions, warm)


def test_the_largest_index_and_a_zero_row_uncertainty_are_allowed() -> None:
    body = _body(
        masked=[[], [2]],
        values=[[1.0, 2.0, 3.0], [4.0, 5.0, None]],
        sigma=[[1.0, 1.0, 1.0], [2.0, 2.0, None]],
        scale_sigma=[0.0, 0.25],
    )
    document = SignalMap.model_validate(body)
    assert np.isnan(document.plane()[1, 2])
    assert document.masked_plane().tolist() == [[False] * 3, [False, False, True]]
    assert SignalMap.model_validate(dump_body(document)) == document


def test_unset_fields_are_not_stored() -> None:
    plain = SignalMap.model_validate(_body(sigma=None))
    needed = {"source", "coordinates", "axis_name", "axis", "axis_unit", "value_unit", "values"}
    assert set(dump_body(plain)) == needed
    assert plain.sigma_plane() is None


def test_equality_hash_and_copies_follow_the_stored_body() -> None:
    first = SignalMap.model_validate(_body(scale_sigma=[0.1, 0.2]))
    other = SignalMap.model_validate(_body())
    assert first != other
    assert first != "a map"
    for twin in (copy.deepcopy(first), pickle.loads(pickle.dumps(first))):  # noqa: S301  # own bytes
        assert twin == first
        assert hash(twin) == hash(first)
        assert not twin.values[0].flags.writeable


@given(
    st.lists(
        st.lists(st.one_of(st.none(), st.floats(-1e9, 1e9)), min_size=3, max_size=3),
        min_size=2,
        max_size=5,
    )
)
def test_any_plane_with_gaps_keeps_its_values_and_its_hash(rows: list[list[float | None]]) -> None:
    plane = np.array([[np.nan if v is None else v for v in row] for row in rows])
    document = SignalMap(
        source=SourceFile(path="maps/a.dat", sha256=_ID),
        coordinates=(MapCoordinate(name="x", unit="mm", values=np.arange(float(len(rows)))),),
        axis_name="energy",
        axis=np.arange(3.0),
        axis_unit="eV",
        value_unit="counts",
        values=tuple(plane),
        masked=masked_rows(np.isnan(plane)),
    )
    again = SignalMap.model_validate(dump_body(document))
    assert content_hash(again) == content_hash(document)
    np.testing.assert_array_equal(again.plane(), plane)
    np.testing.assert_array_equal(again.masked_plane(), np.isnan(plane))


_LATER: Final[dict[str, JsonValue]] = {
    "name": "incident_energy",
    "unit": "eV",
    "values": [10.0, 11.0],
    "later": "kept",
}


def _one_addition_newer(**changes: JsonValue) -> bytes:
    # a stored map of the next ADDITION, with a new key in its one coordinate
    version = SignalMap.SCHEMA_VERSION
    newer = SchemaVer(model=version.model, revision=version.revision, addition=version.addition + 1)
    body = {**_body(coordinates=[_LATER]), **changes}
    return canonical_json({"doc_type": "signal_map", "schema_version": str(newer), "body": body})


@pytest.mark.parametrize("count", [1, 2])
def test_a_later_field_of_a_coordinate_is_kept_and_does_not_stop_the_read(count: int) -> None:
    """The item with the unknown key does not count, so one coordinate looks like none."""
    other: dict[str, JsonValue] = {**_LATER, "name": "y"}
    coordinates: list[JsonValue] = [_LATER, other]
    raw = _one_addition_newer(coordinates=coordinates[:count])
    stored = read_stored(SignalMap, raw, map_registry(), _ID)
    assert stored.extensions == {f"/coordinates/{k}/later": "kept" for k in range(count)}
    assert stored.document.coordinates[0].values.tolist() == [10.0, 11.0]
    again = dump_envelope(stored.document, stored.extensions, stored.stored_version, map_registry())
    assert again == raw


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"axis_unit": 5}, "axis_unit"),
        ({"values": [[1.0, 2.0, 3.0]]}, "values: .*at least 2"),
        ({"coordinates": [{**_LATER, "unit": 5}]}, "coordinates.0.unit"),
        ({"coordinates": [{**_LATER, "name": name} for name in "xyz"]}, "coordinates: .*at most 2"),
        ({"coordinates": [{**_LATER, "values": [11.0, 10.0]}]}, "pixels must rise"),
        ({"coordinates": [_LATER, 5]}, "coordinates.1"),
        ({"coordinates": []}, "coordinates: .*at least 1"),
    ],
)
def test_a_later_field_hides_no_real_error(changes: dict[str, JsonValue], message: str) -> None:
    with pytest.raises(SchemaError, match=message):
        read_stored(SignalMap, _one_addition_newer(**changes), map_registry(), _ID)


def test_a_later_field_under_the_version_of_the_code_is_refused() -> None:
    raw = _one_addition_newer().replace(b'"1-0-1"', b'"1-0-0"')
    with pytest.raises(SchemaError, match="later"):
        read_stored(SignalMap, raw, map_registry(), _ID)
