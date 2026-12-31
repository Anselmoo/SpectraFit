"""Units travel unchanged from the file to the stored result, the report and the CLI JSON.

A CSV with an axis in eV and values in counts is read, fitted and reported through the notebook
and the CLI. Each parameter's unit is derived from the signal's units and the component's
dimension: a centre and a width in eV, a height in counts, a slope in
counts/eV. A missing unit is a validation error, never a silent default, and a unit that
disagrees with the derived one is refused wherever it is given.
"""

import json
import re
from pathlib import Path
from typing import Final, get_args

import numpy as np
import pytest
from pydantic import BaseModel, Field, JsonValue, ValidationError
from tests.model_results import every_kind
from tests.prep_signals import raw

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting import FitData, FitResult
from spectrafit.fitting.run import fit_data_from_signal, modelled_result
from spectrafit.fitting.types import FitError
from spectrafit.model.components import (
    AsymmetricBand,
    BreitWignerFano,
    CauchyDispersion,
    ComponentModel,
    DerivedDimension,
    Dimension,
    DoniachSunjicPeak,
    ExpGaussianPeak,
    FanoResonance,
    FitModel,
    GaussianPeak,
    HarmonicOscillatorBand,
    LinearBackground,
    Mgh09Rational,
    ParameterSpec,
    PowerSaturation,
    PseudoVoigtPeak,
    QuadraticBackground,
    RationalCubic,
    SaturatingExponential,
    component_parameters,
    parameter_dimensions,
    qualified,
)
from spectrafit.prep.units import _POWERS, parameter_units, unit_of
from spectrafit.project.hashing import content_hash
from spectrafit.project.registry import REGISTRY
from spectrafit.project.session import PROJECT_ENV, init_project
from spectrafit.project.tiers import ModelledResult, OperationRef, PreparedSignal, RawSignal
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.reading.digitized import DigitizedSignal
from spectrafit.reading.long import LongOptions
from spectrafit.reading.read_step import Read
from spectrafit.reading.timeresolved import TimeResolvedOptions
from spectrafit.report.build import build_report
from spectrafit.report.model import ReportError
from spectrafit.steps import registered_steps
from spectrafit.steps.paths import ProjectPath
from spectrafit.synthetic.spec import SyntheticSpec

OPTIONS: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="counts"
)
MODEL: Final = FitModel(
    components=(
        GaussianPeak(
            id="p1",
            amplitude=ParameterSpec(value=4.0),
            center=ParameterSpec(value=7109.5),
            sigma=ParameterSpec(value=1.0, min=0.01),
        ),
        LinearBackground(
            id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
        ),
    )
)
PEAK, LINE = MODEL.components
CENTER: Final = qualified(PEAK, "center")
EXPECTED: Final = {
    qualified(PEAK, "amplitude"): "counts",
    CENTER: "eV",
    qualified(PEAK, "sigma"): "eV",
    qualified(LINE, "slope"): "counts/eV",
    qualified(LINE, "intercept"): "counts",
}


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project holding ``spectrum.csv``: a Gaussian on a line in eV and counts.

    Returns:
        Path: The initialised project folder.
    """
    folder = tmp_path / "project"
    folder.mkdir()
    x = np.linspace(7100.0, 7120.0, 201)
    y = 5.0 * np.exp(-0.5 * ((x - 7110.0) / 1.2) ** 2) + 0.3 + 0.01 * (x - 7100.0)
    y = y + np.random.default_rng(11).normal(0.0, 0.05, x.size)
    lines = ["energy,intensity", *(f"{a:.3f},{b:.6f}" for a, b in zip(x, y, strict=True))]
    (folder / "spectrum.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    init_project(folder)
    return folder


def _units_of(stored: ModelledResult) -> dict[str, str]:
    return {parameter.name: parameter.unit for parameter in stored.parameters}


def _report_units(result: FitResult) -> dict[str, str]:
    report = json.loads(build_report(result, title="units").model_dump_json())
    return {row["name"]: row["unit"] for row in report["parameters"]}


def test_units_travel_unchanged_to_result_report_and_json(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = sf.open_project(root)
    signals = sf.read(
        path=ProjectPath.model_validate("spectrum.csv"), options=OPTIONS, project=session
    )
    notebook = sf.fit(source=signals.content_ids[0], model=MODEL, project=session)
    assert notebook.parameter_units == EXPECTED
    assert notebook.result_id is not None
    stored = session.fetch(notebook.result_id)
    assert isinstance(stored, ModelledResult)
    assert _units_of(stored) == EXPECTED
    assert _report_units(notebook) == EXPECTED

    (source,) = signals.content_ids
    fit = ("fit", "fit", "--project", str(root), "--source", source)
    capsys.readouterr()
    assert run_cli(app, [*fit, "--model", MODEL.model_dump_json(), "--yes", "--json"]) == codes.OK
    printed = json.loads(capsys.readouterr().out)
    assert printed["parameter_units"] == EXPECTED
    assert {p["name"]: p["unit"] for p in printed["result"]["parameters"]} == EXPECTED
    assert printed["result_id"] == notebook.result_id
    assert FitResult.model_validate(printed) == notebook


def test_every_component_declares_the_dimension_of_each_of_its_parameters() -> None:
    components = (
        *MODEL.components,
        QuadraticBackground(
            id="q",
            amplitude=ParameterSpec(value=0.0),
            center=ParameterSpec(value=0.0),
            offset=ParameterSpec(value=0.0),
        ),
        PseudoVoigtPeak(
            id="v",
            amplitude=ParameterSpec(value=1.0),
            center=ParameterSpec(value=0.0),
            sigma=ParameterSpec(value=1.0),
            fraction=ParameterSpec(value=0.5),
        ),
    )
    for component in components:
        declared = [name for name, _ in component.DIMENSIONS]
        assert declared == [name for name, _ in component_parameters(component)]
    units = parameter_units(FitModel(components=components), axis_unit="eV", value_unit="counts")
    quadratic, voigt = components[-2:]
    assert units[qualified(quadratic, "amplitude")] == "counts/eV^2"
    assert units[qualified(quadratic, "offset")] == "counts"
    assert units[qualified(voigt, "fraction")] == "1"
    assert units[qualified(voigt, "sigma")] == "eV"
    assert [name for name, _ in parameter_dimensions(MODEL)] == list(EXPECTED)


def test_dimensionless_units_stay_one() -> None:
    assert unit_of("value_per_axis", axis_unit="1", value_unit="1") == "1"
    assert unit_of("value_per_axis_squared", axis_unit="1", value_unit="counts") == "counts"
    assert unit_of("value_per_axis_squared", axis_unit="s", value_unit="1") == "1/s^2"
    assert unit_of("dimensionless", axis_unit="eV", value_unit="counts") == "1"


@pytest.mark.parametrize(
    ("axis", "value", "per_axis", "per_axis_squared"),
    [
        ("eV", "a.u.", "a.u./eV", "a.u./eV^2"),
        ("cm^-1", "counts", "counts/(cm^-1)", "counts/(cm^-1)^2"),
        ("1/cm", "counts", "counts/(1/cm)", "counts/(1/cm)^2"),
        ("eV", "counts/s", "(counts/s)/eV", "(counts/s)/eV^2"),
        ("keV", "photons s^-1", "(photons s^-1)/keV", "(photons s^-1)/keV^2"),
    ],
)
def test_a_compound_unit_is_wrapped_so_its_quotient_reads_one_way(
    axis: str, value: str, per_axis: str, per_axis_squared: str
) -> None:
    spelled = [
        unit_of(dimension, axis_unit=axis, value_unit=value)
        for dimension in ("value_per_axis", "value_per_axis_squared")
    ]
    assert spelled == [per_axis, per_axis_squared]


@pytest.mark.parametrize(
    ("axis", "value", "area", "rate"),
    [
        ("eV", "counts", "counts*eV", "1/eV"),
        ("cm^-1", "counts/s", "(counts/s)*(cm^-1)", "1/(cm^-1)"),
        ("1", "counts", "counts", "1"),
        ("s", "1", "s", "1/s"),
    ],
)
def test_an_area_and_a_rate_take_the_product_and_the_inverse_of_the_axis_unit(
    axis: str, value: str, area: str, rate: str
) -> None:
    assert unit_of("value_times_axis", axis_unit=axis, value_unit=value) == area
    assert unit_of("per_axis", axis_unit=axis, value_unit=value) == rate


def test_an_exponentially_modified_gaussian_has_an_area_amplitude_and_a_rate() -> None:
    peak = ExpGaussianPeak(
        id="emg",
        amplitude=ParameterSpec(value=10.0),
        center=ParameterSpec(value=0.0),
        sigma=ParameterSpec(value=1.0),
        gamma=ParameterSpec(value=0.5),
    )
    units = parameter_units(FitModel(components=(peak,)), axis_unit="eV", value_unit="counts")
    assert units == {
        qualified(peak, "amplitude"): "counts*eV",
        qualified(peak, "center"): "eV",
        qualified(peak, "sigma"): "eV",
        qualified(peak, "gamma"): "1/eV",
    }


def test_a_stored_signal_without_a_unit_is_refused_as_a_fit_error() -> None:
    """The guard of the fit stays for a signal that never passed the validation."""
    axis = np.linspace(0.0, 1.0, 5)
    signal = raw(axis, axis, axis_unit="eV", value_unit="counts")
    signal = signal.model_copy(update={"axis_unit": ""})
    with pytest.raises(FitError, match="no axis or no value unit") as caught:
        fit_data_from_signal(signal)
    assert codes.exit_code_of_class(type(caught.value)) == codes.NOT_COMPLETED


def test_fit_data_without_a_unit_is_a_validation_error() -> None:
    with pytest.raises(ValidationError, match="axis_unit"):
        FitData.model_validate({"x": (0.0, 1.0), "y": (1.0, 2.0), "value_unit": "counts"})
    with pytest.raises(ValidationError, match="value_unit"):
        FitData.model_validate({"x": (0.0, 1.0), "y": (1.0, 2.0), "axis_unit": "eV"})


_READ: Final = {"options": {"axis_unit": "1", "value_unit": "1"}, "path": "spectrum.csv"}
_LONG: Final[dict[str, JsonValue]] = {
    "x_index": 0,
    "y_index": 1,
    "z_index": 2,
    "x_name": "x",
    "y_name": "y",
    "x_unit": "1",
    "y_unit": "1",
    "z_unit": "1",
}
_RAW: Final[dict[str, JsonValue]] = {
    "axis": [0.0, 1.0],
    "values": [1.0, 2.0],
    "axis_unit": "1",
    "value_unit": "1",
    "source": {"path": "a.csv", "sha256": "sha256:" + "ab" * 32},
}
_PREPARED: Final[dict[str, JsonValue]] = {
    **{name: value for name, value in _RAW.items() if name != "source"},
    "parents": ["sha256:" + "ab" * 32],
    "operation": {"name": "merge", "digest": "sha256:" + "ab" * 32},
}
_DATA: Final[dict[str, JsonValue]] = {
    "x": [0.0, 1.0],
    "y": [1.0, 2.0],
    "axis_unit": "1",
    "value_unit": "1",
}


def _replaced(spec: JsonValue, path: tuple[str, ...], unit: str | None) -> JsonValue:
    """Copy a specification with one unit replaced, or left out for None.

    Returns:
        JsonValue: The copy.
    """
    assert isinstance(spec, dict)
    first, *rest = path
    if rest:
        return {**spec, first: _replaced(spec[first], tuple(rest), unit)}
    kept = {name: value for name, value in spec.items() if name != first}
    return kept if unit is None else {**kept, first: unit}


@pytest.mark.parametrize("unit", [None, ""], ids=["missing", "empty"])
@pytest.mark.parametrize(
    ("model", "spec", "paths"),
    [
        (Read, _READ, (("options", "axis_unit"), ("options", "value_unit"))),
        (LongOptions, _LONG, (("x_unit",), ("y_unit",), ("z_unit",))),
        (RawSignal, _RAW, (("axis_unit",), ("value_unit",))),
        (PreparedSignal, _PREPARED, (("axis_unit",), ("value_unit",))),
        (FitData, _DATA, (("axis_unit",), ("value_unit",))),
    ],
    ids=["read", "long", "raw-signal", "prepared-signal", "fit-data"],
)
def test_a_missing_unit_is_a_path_error(
    model: type[BaseModel], spec: JsonValue, paths: tuple[tuple[str, ...], ...], unit: str | None
) -> None:
    """One axis and one value column without a unit: one error per field, at its path."""
    text = json.dumps(spec)
    assert model.model_validate_json(text) is not None
    without = spec
    for path in paths:
        without = _replaced(without, path, unit)
    with pytest.raises(ValidationError) as caught:
        model.model_validate_json(json.dumps(without))
    kind = "missing" if unit is None else "string_too_short"
    assert {(error["loc"], error["type"]) for error in caught.value.errors()} == {
        (path, kind) for path in paths
    }


_NOT_AN_AXIS_OR_VALUE: Final[dict[tuple[str, str], str]] = {
    ("Condition", "unit"): "a measurement condition; may be empty",
    ("MetaItem", "unit"): "a metadata item of the file, not an axis or a value",
    ("ColumnsOptions", "label_unit"): "a condition, required together with label_index",
    ("ParameterUnit", "unit"): "derived; the report refuses one that differs",
    ("ParameterValue", "unit"): "derived and written out in a result",
    ("ResultRow", "unit"): "derived and written out in a stored table",
}
"""Unit fields that are not the unit of an axis or a value column, each with its reason."""


def _unit_fields(model: type[BaseModel]) -> dict[tuple[str, str], bool]:
    """Walk the JSON Schema of a model for its unit fields.

    Args:
        model (type[BaseModel]): A user document or a stored signal.

    Returns:
        dict[tuple[str, str], bool]: ``(object, field)`` to whether the field is required, has no
            default and refuses the empty text.
    """
    schema = model.model_json_schema()
    found: dict[tuple[str, str], bool] = {}
    for title, node in ((model.__name__, schema), *schema.get("$defs", {}).items()):
        for name, field in node.get("properties", {}).items():
            if re.search(r"(^|_)unit$", name):
                required = name in node.get("required", ())
                explicit = "default" not in field and field.get("minLength", 0) >= 1
                found[title, name] = required and explicit
    return found


def _user_documents() -> tuple[type[BaseModel], ...]:
    """Name every model a user writes units in: the input of every step, data and signals.

    Returns:
        tuple[type[BaseModel], ...]: The models.
    """
    steps = tuple(registered_steps())
    return (
        *steps,
        *REGISTRY.types(),
        FitData,
        LongOptions,
        TimeResolvedOptions,
        SyntheticSpec,
        DigitizedSignal,
    )


def test_every_unit_field_is_required() -> None:
    """No unit of an axis or a value column is optional, defaulted or empty; none is a parameter's.

    `HyperslabOptions` is left out: the file states the unit there, and its two optional fields
    only fill what the file leaves open, or the read is refused (tests/test_read_nexus.py).
    """
    found: dict[tuple[str, str], bool] = {}
    for model in _user_documents():
        found |= _unit_fields(model)
    assert found.keys() >= _NOT_AN_AXIS_OR_VALUE.keys(), "a row is stale"
    assert found.keys() >= {
        ("RawSignal", "axis_unit"),
        ("LongOptions", "z_unit"),
        ("AxisGrid", "unit"),
        ("SyntheticSpec", "value_unit"),
        ("DigitizedSignal", "value_unit"),
    }
    loose = {field for field, explicit in found.items() if not explicit}
    assert loose - _NOT_AN_AXIS_OR_VALUE.keys() == set()
    assert _unit_fields(FitModel) == {}


def test_the_walk_reports_a_planted_optional_unit() -> None:
    class Planted(BaseModel):
        axis_unit: str = Field(min_length=1)
        value_unit: str = Field(default="a.u.", min_length=1)
        x_unit: str

    assert _unit_fields(Planted) == {
        ("Planted", "axis_unit"): True,
        ("Planted", "value_unit"): False,
        ("Planted", "x_unit"): False,
    }


@pytest.fixture
def fitted(root: Path) -> FitResult:
    """The notebook fit of the project's file.

    Returns:
        FitResult: The fit, with its stored result.
    """
    session = sf.open_project(root)
    signals = sf.read(
        path=ProjectPath.model_validate("spectrum.csv"), options=OPTIONS, project=session
    )
    return sf.fit(source=signals.content_ids[0], model=MODEL, project=session)


def test_an_edited_unit_in_the_json_is_refused_when_read_back(fitted: FitResult) -> None:
    printed = json.loads(fitted.model_dump_json())
    printed["parameter_units"][CENTER] = "keV"
    with pytest.raises(ValidationError, match="parameter_units differ"):
        FitResult.model_validate(printed)


def test_a_unit_that_disagrees_with_the_derived_one_is_refused(fitted: FitResult) -> None:
    operation = OperationRef(name="fit", digest="sha256:" + "ab" * 32)
    wrong = {**EXPECTED, CENTER: "keV"}
    with pytest.raises(FitError, match=rf"'keV' of '{re.escape(CENTER)}' differs from 'eV'"):
        modelled_result(
            fitted,
            parents=("sha256:" + "cd" * 32,),
            operation=operation,
            units=wrong,
            parent_conditions=((),),
        )
    agreed = modelled_result(
        fitted,
        parents=("sha256:" + "cd" * 32,),
        operation=operation,
        units=EXPECTED,
        parent_conditions=((),),
    )
    assert _units_of(agreed) == EXPECTED
    with pytest.raises(ReportError, match=rf"'keV' of '{re.escape(CENTER)}' differs from 'eV'"):
        build_report(fitted, title="units", units={CENTER: "keV"})
    assert build_report(fitted, title="units", units={CENTER: "eV"}).parameters[1].unit == "eV"


def test_a_result_id_that_is_not_the_results_content_id_is_refused(fitted: FitResult) -> None:
    assert fitted.result is not None
    assert fitted.result_id == content_hash(fitted.result)
    with pytest.raises(ValidationError, match="result_id must be the content id"):
        FitResult.model_validate(fitted.model_copy(update={"result_id": "sha256:" + "0" * 64}))
    with pytest.raises(ValidationError, match="result_id must be the content id"):
        FitResult.model_validate(fitted.model_copy(update={"result": None}))


def test_an_empty_unit_is_refused_like_a_missing_one() -> None:
    with pytest.raises(ValidationError, match="axis_unit"):
        FitData(x=(0.0, 1.0), y=(1.0, 2.0), axis_unit="", value_unit="counts")
    with pytest.raises(ValidationError, match="value_unit"):
        FitData(x=(0.0, 1.0), y=(1.0, 2.0), axis_unit="eV", value_unit="")


def test_the_nist_test_functions_declare_every_parameter_and_spell_its_unit() -> None:
    """Rates and rational coefficients carry inverse and squared axis units."""
    nist = Mgh09Rational | RationalCubic | PowerSaturation | SaturatingExponential
    components = tuple(component for component in every_kind() if isinstance(component, nist))
    assert len(components) == 4
    for component in components:
        declared = [name for name, _ in component.DIMENSIONS]
        assert declared == [name for name, _ in component_parameters(component)]
    units = parameter_units(FitModel(components=components), axis_unit="eV", value_unit="counts")
    spelled = {
        component.kind: [units[qualified(component, name)] for name, _ in component.DIMENSIONS]
        for component in components
    }
    assert spelled == {
        "mgh09_rational": ["counts", "eV", "eV", "eV^2"],
        "rational_cubic": [
            "counts",
            "counts/eV",
            "counts/eV^2",
            "counts/eV^3",
            "1/eV",
            "1/eV^2",
            "1/eV^3",
        ],
        "power_saturation": ["counts", "1/eV"],
        "saturating_exponential": ["counts", "1/eV"],
    }


@pytest.mark.parametrize(
    ("dimension", "axis", "value", "expected"),
    [
        ("axis_squared", "cm^-1", "counts", "(cm^-1)^2"),
        ("axis_squared", "1", "counts", "1"),
        ("per_axis", "cm^-1", "counts", "1/(cm^-1)"),
        ("per_axis", "1", "counts", "1"),
        ("per_axis_squared", "s", "counts", "1/s^2"),
        ("per_axis_squared", "1", "counts", "1"),
        ("per_axis_cubed", "1/cm", "counts", "1/(1/cm)^3"),
        ("value_per_axis_cubed", "eV", "counts/s", "(counts/s)/eV^3"),
        ("value_per_axis_cubed", "1", "counts", "counts"),
        ("value_per_axis_squared", "1/cm", "counts", "counts/(1/cm)^2"),
    ],
)
def test_the_inverse_and_power_dimensions_spell_their_units(
    dimension: Dimension, axis: str, value: str, expected: str
) -> None:
    assert unit_of(dimension, axis_unit=axis, value_unit=value) == expected


def test_every_dimension_has_a_row_of_powers() -> None:
    """A `Dimension` literal without a `_POWERS` row would fail at run time with a KeyError.

    `Dimension` is a base `Literal` joined with `DerivedDimension`, so both are unpacked.
    """
    base, derived = get_args(Dimension.__value__)
    assert derived is DerivedDimension
    literals = set(get_args(base)) | set(get_args(DerivedDimension.__value__))
    assert set(_POWERS) == literals


@pytest.mark.parametrize(
    ("axis", "value", "per_axis", "squared", "fourth"),
    [
        ("nm", "1", "1/nm", "nm^2", "nm^4"),
        ("cm^-1", "counts", "1/(cm^-1)", "counts*(cm^-1)^2", "counts*(cm^-1)^4"),
        ("eV", "counts/s", "1/eV", "(counts/s)*eV^2", "(counts/s)*eV^4"),
        ("1", "counts", "1", "counts", "counts"),
    ],
)
def test_an_inverse_axis_and_a_value_times_an_axis_power_are_spelled_one_way(
    axis: str, value: str, per_axis: str, squared: str, fourth: str
) -> None:
    spelled = [
        unit_of(dimension, axis_unit=axis, value_unit=value)
        for dimension in ("per_axis", "value_axis_squared", "value_axis_fourth")
    ]
    assert spelled == [per_axis, squared, fourth]


def test_the_resonance_kinds_derive_their_parameter_units() -> None:
    resonances = (
        FanoResonance
        | BreitWignerFano
        | DoniachSunjicPeak
        | HarmonicOscillatorBand
        | AsymmetricBand
        | CauchyDispersion
    )
    fano, bwf, ds, osc, band, curve = (
        component for component in every_kind() if isinstance(component, resonances)
    )
    units = parameter_units(
        FitModel(components=(fano, bwf, ds, osc, band, curve)),
        axis_unit="cm^-1",
        value_unit="counts",
    )

    def unit(component: ComponentModel, name: str) -> str:
        return units[qualified(component, name)]

    assert unit(fano, "q") == unit(bwf, "q") == unit(ds, "gamma") == "1"
    assert unit(fano, "gamma") == unit(osc, "sigma") == "cm^-1"
    assert unit(osc, "amplitude") == "counts*(cm^-1)^4"
    assert unit(band, "k") == "1/(cm^-1)"
    assert [unit(curve, name) for name in ("a", "b", "c")] == [
        "counts",
        "counts*(cm^-1)^2",
        "counts*(cm^-1)^4",
    ]
