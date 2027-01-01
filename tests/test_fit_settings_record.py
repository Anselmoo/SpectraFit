"""A stored fit result records the solver settings it ran with.

The settings are part of the result's identity: equal numbers from another solver are another
result, so their content ids differ, and the same fit stored twice keeps one id.
"""

import hashlib
import typing
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import TypeAdapter, ValidationError

from spectrafit.fitting import (
    FitData,
    FitRequest,
    FitResult,
    FitSettings,
    LmSettings,
    TrfSettings,
    fit_spectrum,
    modelled_result,
    settings_record,
)
from spectrafit.fitting.sigma_policy import parameter_sigmas
from spectrafit.fitting.types import Solver
from spectrafit.model.components import FitModel, GaussianPeak, ParameterSpec
from spectrafit.project import (
    REGISTRY,
    FitSettingsRecord,
    ModelledResult,
    ObjectStore,
    OperationRef,
    ParameterValue,
    SolverName,
    content_hash,
)
from spectrafit.project.identities import result_digest
from spectrafit.project.tiers import LmSettingsRecord, TrfSettingsRecord
from spectrafit.schema import SchemaError, dump_body, read_stored

_PARENT = "sha256:" + "1" * 64
_OPERATION = OperationRef(name="fit_spectrum", digest="sha256:" + "2" * 64)
_PEAK = GaussianPeak(
    id="g",
    amplitude=ParameterSpec(value=8.0, min=0.0),
    center=ParameterSpec(value=0.3, min=-3.0, max=3.0),
    sigma=ParameterSpec(value=1.2, min=0.05),
)


def _fit(settings: FitSettings) -> FitResult:
    """Fit a noisy Gaussian with the given settings.

    Args:
        settings (FitSettings): The solver settings.

    Returns:
        FitResult: The fit.
    """
    x = np.linspace(-5.0, 5.0, 41)
    noise = np.random.default_rng(20261129).normal(0.0, 0.05, x.size)
    y = 10.0 * np.exp(-0.5 * x**2) + noise
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(0.05,) * x.size,
        axis_unit="1",
        value_unit="1",
    )
    return fit_spectrum(
        FitRequest(model=FitModel(components=(_PEAK,)), data=data, settings=settings)
    )


def _stored(result: FitResult) -> ModelledResult:
    """Return the storable result of a fit.

    Args:
        result (FitResult): The fit.

    Returns:
        ModelledResult: Its stored form.
    """
    return modelled_result(
        result, parents=(_PARENT,), operation=_OPERATION, parent_conditions=((),)
    )


def _with_settings(result: FitResult, settings: FitSettings) -> FitResult:
    """Return the same fit, numbers unchanged, as if it had run with other settings.

    Args:
        result (FitResult): The fit.
        settings (FitSettings): The settings to record instead.

    Returns:
        FitResult: Rebuilt through validation, so every check runs again.
    """
    request = FitRequest(model=result.request.model, data=result.request.data, settings=settings)
    return FitResult.model_validate(
        {
            "request": request,
            "outcome": result.outcome,
            "stationarity": result.stationarity,
            "uncertainty": result.uncertainty,
            "sigmas": parameter_sigmas(result.outcome, result.uncertainty),
            "warnings": result.warnings,
        }
    )


def _result(settings: FitSettingsRecord | None) -> ModelledResult:
    """Return a small hand-made result with the given settings.

    Args:
        settings (FitSettingsRecord | None): The settings to store.

    Returns:
        ModelledResult: One parameter.
    """
    return ModelledResult(
        parents=(_PARENT,),
        parameters=(ParameterValue(name="a", value=1.0, unit=""),),
        operation=_OPERATION,
        fit_settings=settings,
    )


def test_equal_numbers_from_another_solver_are_another_result(tmp_path: Path) -> None:
    trf = _fit(TrfSettings())
    lm = _with_settings(trf, LmSettings())
    assert lm.outcome == trf.outcome

    stored_trf, stored_lm = _stored(trf), _stored(lm)

    assert stored_trf.parameters == stored_lm.parameters
    assert stored_trf.covariance == stored_lm.covariance
    assert stored_trf.uncertainty == stored_lm.uncertainty
    assert stored_trf.solver == "trf"
    assert stored_lm.solver == "lm"
    assert stored_trf != stored_lm
    assert content_hash(stored_trf) != content_hash(stored_lm)
    assert result_digest(stored_trf) != result_digest(stored_lm)
    store = ObjectStore(root=tmp_path)
    assert store.put(stored_trf) != store.put(stored_lm)


def test_the_same_fit_with_the_same_solver_keeps_one_id(tmp_path: Path) -> None:
    first = _stored(_fit(LmSettings()))
    again = _stored(_fit(LmSettings()))

    assert first == again
    assert content_hash(first) == content_hash(again)
    assert result_digest(first) == result_digest(again)
    store = ObjectStore(root=tmp_path)
    stored_id = store.put(first)
    assert store.put(again) == stored_id
    read = store.get(ModelledResult, stored_id, REGISTRY).document
    assert isinstance(read, ModelledResult)
    assert read.fit_settings == first.fit_settings
    assert content_hash(read) == stored_id


def test_default_settings_are_written_out_in_the_stored_body() -> None:
    stored = _stored(_fit(TrfSettings()))

    body = dump_body(stored)

    assert body["fit_settings"] == {
        "kind": "trf",
        "iteration_limit": 200,
        "convergence_tolerance": 1e-12,
    }


def test_the_record_carries_only_the_solver_settings_not_the_engine() -> None:
    result = _fit(LmSettings(iteration_limit=50, convergence_tolerance=1e-10))

    stored = _stored(result)

    assert stored.fit_settings == LmSettingsRecord(
        kind="lm", iteration_limit=50, convergence_tolerance=1e-10
    )
    body = dump_body(stored)
    settings = body["fit_settings"]
    assert isinstance(settings, dict)
    assert set(settings) == {"kind", "iteration_limit", "convergence_tolerance"}
    assert result.outcome.engine.version not in str(body)


def test_a_result_without_settings_keeps_its_old_body_and_has_no_solver() -> None:
    result = _result(None)

    assert result.solver is None
    assert "fit_settings" not in dump_body(result)


_TWINS: Final = (
    (LmSettings, LmSettingsRecord),
    (TrfSettings, TrfSettingsRecord),
)
"""The settings model of each solver and its stored record."""

_RECORD: Final[TypeAdapter[FitSettingsRecord]] = TypeAdapter(FitSettingsRecord)
_SETTINGS: Final[TypeAdapter[FitSettings]] = TypeAdapter(FitSettings)


def test_the_records_have_the_fields_and_bounds_of_the_settings() -> None:
    """One concept: the stored twins cannot drift from the fit seam's settings."""
    for settings, record in _TWINS:
        assert set(record.model_fields) == set(settings.model_fields)
        for name, field in record.model_fields.items():
            twin = settings.model_fields[name]
            assert field.annotation == twin.annotation, name
            assert field.metadata == twin.metadata, name
            assert field.is_required(), name
            if name != "kind":
                assert field.metadata, name
    names = tuple(settings.model_fields["kind"].default for settings, _ in _TWINS)
    assert typing.get_args(SolverName.__value__) == names == ("lm", "trf")
    assert Solver is SolverName


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("kind", "bfgs"),
        ("kind", "dogleg"),
        ("iteration_limit", 0),
        ("convergence_tolerance", -1e-9),
        ("convergence_tolerance", float("nan")),
        ("convergence_tolerance", float("inf")),
        ("initial_trust_radius", 2.0),
    ],
)
def test_the_record_refuses_what_the_settings_refuse(field: str, value: str | float) -> None:
    good: dict[str, str | float] = {
        "kind": "trf",
        "iteration_limit": 1,
        "convergence_tolerance": 0.0,
    }
    assert _SETTINGS.validate_python(good).model_dump() == good
    assert _RECORD.validate_python(good).model_dump() == good
    with pytest.raises(ValidationError):
        _RECORD.validate_python(good | {field: value})
    with pytest.raises(ValidationError):
        _SETTINGS.validate_python(good | {field: value})


@pytest.mark.parametrize("settings", [LmSettings, TrfSettings])
def test_the_iteration_limit_ends_at_the_largest_integer_a_document_holds(
    settings: type[LmSettings | TrfSettings],
) -> None:
    """Above 2^53 - 1 no canonical JSON can store the limit, so reading refuses it by path."""
    largest = 2**53 - 1
    for limit in (largest - 1, largest):
        stored = _result(settings_record(settings(iteration_limit=limit)))
        assert content_hash(stored)
    for limit in (largest + 1, 10**30):
        with pytest.raises(ValidationError) as caught:
            settings(iteration_limit=limit)
        assert [error["loc"] for error in caught.value.errors()] == [("iteration_limit",)]


def test_the_record_needs_every_field() -> None:
    with pytest.raises(ValidationError):
        _RECORD.validate_python({"kind": "trf"})
    with pytest.raises(ValidationError):
        _RECORD.validate_python({"kind": "trf", "iteration_limit": 1})


def test_a_negative_zero_tolerance_is_stored_as_zero() -> None:
    record = TrfSettingsRecord(kind="trf", iteration_limit=1, convergence_tolerance=-0.0)

    assert np.signbit(record.convergence_tolerance).item() is False
    assert content_hash(_result(record)) == content_hash(
        _result(TrfSettingsRecord(kind="trf", iteration_limit=1, convergence_tolerance=0.0))
    )


_LIMIT: Final = st.integers(min_value=1, max_value=10**9)
_TOLERANCE: Final = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)


@given(
    settings=st.one_of(
        st.builds(LmSettings, iteration_limit=_LIMIT, convergence_tolerance=_TOLERANCE),
        st.builds(TrfSettings, iteration_limit=_LIMIT, convergence_tolerance=_TOLERANCE),
    )
)
def test_the_converter_keeps_every_setting(settings: FitSettings) -> None:
    record = settings_record(settings)

    assert record.model_dump() == settings.model_dump()
    stored = _result(record)
    assert ModelledResult.model_validate(stored.model_dump()).fit_settings == record


def _old_envelope(version: str, settings: str | None) -> bytes:
    """Write a stored result by hand, as a release of schema MODEL 1 left it on disk.

    Args:
        version (str): The stored schema version.
        settings (str | None): The stored settings as canonical JSON; None for a result
            without any.

    Returns:
        bytes: The envelope in canonical JSON.
    """
    stored = "" if settings is None else f'"fit_settings":{settings},'
    digest = "sha256:" + "2" * 64
    body = (
        f'{{{stored}"operation":{{"digest":"{digest}","name":"fit"}},'
        f'"parameters":[{{"name":"a","unit":"","value":1.5}}],"parents":["{_PARENT}"]}}'
    )
    text = f'{{"body":{body},"doc_type":"modelled_result","schema_version":"{version}"}}'
    return text.encode()


def _planted(root: Path, raw: bytes) -> tuple[ObjectStore, str]:
    """Put bytes an older release wrote into a store, under the id that release gave them.

    Args:
        root (Path): The folder of the store.
        raw (bytes): The envelope.

    Returns:
        tuple[ObjectStore, str]: The store and the content id, taken by hand.
    """
    body = raw[len(b'{"body":') : raw.index(b',"doc_type":')]
    preimage = b"spectrafit/content/v1\nmodelled_result\n1\n" + body
    content_id = "sha256:" + hashlib.sha256(preimage).hexdigest()
    store = ObjectStore(root=root)
    path = store.object_path(content_id)
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    return store, content_id


@pytest.mark.parametrize("version", ["1-0-5", "1-0-6", "1-1-0", "1-1-4"])
@pytest.mark.parametrize("solver", ["lm", "trf"])
def test_a_result_stored_with_the_old_option_names_still_reads(
    tmp_path: Path, version: str, solver: str
) -> None:
    """An old result reads from the store under its old id, its values unchanged."""
    raw = _old_envelope(version, f'{{"max_iterations":50,"solver":"{solver}","tolerance":0.25}}')
    store, content_id = _planted(tmp_path, raw)

    stored = store.get(ModelledResult, content_id, REGISTRY)

    assert (stored.content_id, str(stored.stored_version)) == (content_id, version)
    assert stored.migrated
    assert stored.document.parameters == (ParameterValue(name="a", value=1.5, unit=""),)
    assert dump_body(stored.document)["fit_settings"] == {
        "kind": solver,
        "iteration_limit": 50,
        "convergence_tolerance": 0.25,
    }
    assert store.object_path(content_id).read_bytes() == raw


@pytest.mark.parametrize("version", ["1-0-0", "1-0-4", "1-1-4"])
def test_a_result_stored_without_settings_still_reads_without_them(
    tmp_path: Path, version: str
) -> None:
    store, content_id = _planted(tmp_path, _old_envelope(version, None))

    stored = store.get(ModelledResult, content_id, REGISTRY)

    assert stored.document.fit_settings is None
    assert stored.document.solver is None


@pytest.mark.parametrize(
    "settings",
    [
        '{"max_iterations":50,"solver":"dogleg","tolerance":0.25}',
        '{"max_iterations":50,"solver":[],"tolerance":0.25}',
        '{"max_iterations":50,"solver":"lm"}',
        '{"delta0":1,"max_iterations":50,"solver":"lm","tolerance":0.25}',
        '{"convergence_tolerance":0.25,"iteration_limit":50,"kind":"lm"}',
        "[]",
        '{"max_iterations":0,"solver":"lm","tolerance":0.25}',
    ],
    ids=[
        "solver-not-offered",
        "solver-type",
        "missing",
        "extra",
        "new-names",
        "list",
        "out-of-bounds",
    ],
)
def test_a_body_no_release_of_model_1_wrote_is_refused(tmp_path: Path, settings: str) -> None:
    """The migration never guesses: settings MODEL 1 could not hold are an error on reading."""
    store, content_id = _planted(tmp_path, _old_envelope("1-1-4", settings))

    with pytest.raises(SchemaError, match="modelled_result stored at 1-1-4"):
        store.get(ModelledResult, content_id, REGISTRY)


def test_a_result_with_the_old_names_under_the_new_version_is_refused() -> None:
    raw = _old_envelope("2-0-0", '{"max_iterations":50,"solver":"lm","tolerance":0.25}')

    with pytest.raises(SchemaError, match="fit_settings"):
        read_stored(ModelledResult, raw, REGISTRY, _PARENT)
