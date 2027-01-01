"""The fit part of the replay step list: opaque requests by graph position.

The step list may carry fit requests as canonical JSON the project unit does not interpret. The
input of a fit is named by position, the request is validated by a callback the fit unit
supplies, and the stored bytes round-trip without loss. Replay still executes the preparation
steps only. The chain is synthetic (`tests/replay_chain.py`): two scans, five steps.
"""

import json
import re
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import JsonValue, TypeAdapter, ValidationError
from tests.replay_chain import Chain, build_chain, read_entry
from tests.test_golden import GOLDEN_IDS

from spectrafit.fitting.types import FitSettings, TrfSettings
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
)
from spectrafit.project.hashing import NUMERICS_EPOCH, content_hash
from spectrafit.project.replay_artefact import (
    CATALOG_FILE,
    STEP_LIST_FILE,
    FitRequestValidator,
    ReplayArtefactError,
    ReplaySame,
    export_replay_artefact,
    load_step_list,
    recipe_of,
    replay_frozen,
    step_list_of,
)
from spectrafit.project.step_list import (
    FitEntry,
    RawEntry,
    ReplayStepList,
    StepBinding,
    StepEntry,
    StepNode,
    materialise_names,
)
from spectrafit.schema import canonical_json, dump_body, dump_envelope

GOLDEN: Final = Path(__file__).parent / "golden" / "project" / "replay_step_list.json"
ID: Final = "sha256:" + "ab" * 32
REQUEST_A: Final[JsonValue] = {
    "model": {"components": [{"id": "p", "kind": "gaussian"}]},
    "settings": {"kind": "trf", "convergence_tolerance": 1e-12, "iteration_limit": 200},
}
REQUEST_B: Final[JsonValue] = {
    "model": {"nested": {"weights": [0.1, 1e-12, 3, -2.5e22], "flag": True, "none": None}},
    "settings": {"solver": "lm", "text": "µ ä"},
}


_NUMBERS: Final = (
    "write the numbers of the step list as integers within plus or minus 2^53 - 1 "
    "or as floats below 2^53 or from 1e21 up"
)


@pytest.fixture
def chain(tmp_path: Path) -> Chain:
    return build_chain(tmp_path)


def _fit(origin: str, index: int, request: JsonValue = REQUEST_A) -> FitEntry:
    node = StepNode(origin="raw" if origin == "raw" else "step", index=index)
    return FitEntry(input=node, request=request)


def _accept(_request: JsonValue) -> None:
    return None


def _export(
    chain: Chain,
    fits: tuple[FitEntry, ...] = (),
    validator: FitRequestValidator | None = None,
) -> None:
    export_replay_artefact(
        chain.lineage,
        chain.raw,
        manifest=chain.manifest,
        catalog=chain.catalog,
        data_root=chain.data_root,
        reader=read_entry,
        freeze_dir=chain.freeze,
        fits=fits,
        fit_validator=validator,
    )


def _raw(file: str = "scans/a.dat") -> RawEntry:
    return RawEntry(file=file, source_path="raw/a.dat", reader="columns", options={}, signal=0)


def _smooth(origin: str, index: int) -> StepEntry:
    node = StepNode(origin="raw" if origin == "raw" else "step", index=index)
    binding = StepBinding(field="source", many=False, nodes=(node,))
    return StepEntry(kind="smooth", parameters={}, inputs=(binding,))


def _small(*fits: FitEntry, n_steps: int = 2, n_raw: int = 1) -> ReplayStepList:
    """Build a step list of `n_raw` raw entries read by the first steps, then smooth chains.

    Returns:
        ReplayStepList: The list with the given fits.
    """
    raw = tuple(_raw(f"scans/{i}.dat") for i in range(n_raw))
    steps = [_smooth("raw", i) for i in range(n_raw)]
    steps.extend(_smooth("step", i) for i in range(n_steps - n_raw))
    return ReplayStepList(epoch=1, raw=raw, steps=materialise_names(tuple(steps)), fits=fits)


def _written_bytes(chain: Chain) -> bytes:
    return (chain.freeze / STEP_LIST_FILE).read_bytes()


def test_the_schema_version_is_the_addition_1_0_4() -> None:
    """The one place that pins the version: 1-0-4 adds raw-entry conditions."""
    assert str(ReplayStepList.SCHEMA_VERSION) == "1-0-4"


def test_a_step_list_without_fits_dumps_the_body_it_dumped_before_the_addition() -> None:
    envelope = json.loads(GOLDEN.read_bytes())
    old = load_step_list(GOLDEN.read_bytes())
    assert old.fits == ()
    assert canonical_json(dump_body(old)) == canonical_json(envelope["body"])
    assert b'"fits"' not in canonical_json(dump_body(old))
    assert "fits" not in dump_body(old)
    # the content id hashes the body and the MODEL only, so the pinned id still holds
    assert content_hash(old) == GOLDEN_IDS["replay_step_list"]
    assert dump_envelope(old) == canonical_json(
        {**envelope, "schema_version": str(ReplayStepList.SCHEMA_VERSION)}
    )


def test_a_step_list_written_as_1_0_0_still_loads() -> None:
    assert load_step_list(GOLDEN.read_bytes()).fits == ()


def test_a_newer_addition_than_the_code_knows_is_refused() -> None:
    version = ReplayStepList.SCHEMA_VERSION
    newer = f"{version.model}-{version.revision}-{version.addition + 1}"
    envelope = json.loads(GOLDEN.read_bytes())
    envelope["schema_version"] = newer
    with pytest.raises(ReplayArtefactError) as caught:
        load_step_list(canonical_json(envelope))
    assert (
        caught.value.problem == f"the step list version {newer} is newer than this code's {version}"
    )
    assert caught.value.next_step == "update SpectraFit to read it"


def test_a_fit_on_the_last_step_is_accepted() -> None:
    step_list = _small(_fit("step", 1))
    assert step_list.fits[0].input == StepNode(origin="step", index=1)


def test_a_fit_on_a_raw_entry_is_accepted() -> None:
    step_list = _small(_fit("raw", 0))
    assert step_list.fits[0].input == StepNode(origin="raw", index=0)


@pytest.mark.parametrize(
    ("origin", "index", "match"),
    [
        pytest.param("step", 2, r"fit 0 reads step 2, which does not exist", id="step == len"),
        pytest.param("step", 3, r"fit 0 reads step 3, which does not exist", id="step > len"),
        pytest.param("raw", 1, r"fit 0 reads raw entry 1, which does not exist", id="raw == len"),
        pytest.param("raw", 5, r"fit 0 reads raw entry 5, which does not exist", id="raw > len"),
    ],
)
def test_a_fit_reading_a_position_that_does_not_exist_is_refused(
    origin: str, index: int, match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        _small(_fit(origin, index))


def test_the_second_fit_is_named_by_its_own_index() -> None:
    with pytest.raises(ValidationError, match=r"fit 1 reads step 2"):
        _small(_fit("step", 1), _fit("step", 2))


def test_a_negative_position_is_refused() -> None:
    with pytest.raises(ValidationError):
        StepNode(origin="step", index=-1)
    with pytest.raises(ValidationError):
        FitEntry.model_validate({"input": {"origin": "raw", "index": -1}, "request": {}})


def test_a_fit_cannot_read_another_fit() -> None:
    with pytest.raises(ValidationError):
        FitEntry.model_validate({"input": {"origin": "fit", "index": 0}, "request": {}})


def test_a_raw_entry_read_only_by_a_fit_counts_as_read() -> None:
    raw = (_raw("scans/0.dat"), _raw("scans/1.dat"))
    steps = (_smooth("raw", 0),)
    with pytest.raises(ValidationError, match=r"raw entries \[1\] are never read"):
        ReplayStepList(epoch=1, raw=raw, steps=steps)
    fitted = ReplayStepList(epoch=1, raw=raw, steps=steps, fits=(_fit("raw", 1),))
    assert fitted.fits[0].input.index == 1


def test_a_fit_entry_has_no_unknown_field_and_its_request_is_required() -> None:
    with pytest.raises(ValidationError):
        FitEntry.model_validate({"input": {"origin": "raw", "index": 0}})
    with pytest.raises(ValidationError):
        FitEntry.model_validate({"input": {"origin": "raw", "index": 0}, "request": {}, "extra": 1})
    with pytest.raises(ValidationError):
        FitEntry.model_validate({"request": {}})


def test_a_fit_entry_is_frozen() -> None:
    assert FitEntry.model_config.get("frozen") is True
    assert FitEntry.model_config.get("extra") == "forbid"


def _with_fits(chain: Chain, *fits: FitEntry) -> bytes:
    step_list = step_list_of(chain.recipe, chain.raw, fits)
    return dump_envelope(step_list)


def test_a_step_list_with_fits_needs_a_validator() -> None:
    step_list = _small(_fit("step", 1), _fit("raw", 0))
    with pytest.raises(ReplayArtefactError) as caught:
        load_step_list(dump_envelope(step_list))
    assert (
        caught.value.problem == "the step list holds 2 fit requests and no fit validator was given"
    )
    assert caught.value.next_step == "pass the fit unit's validator as fit_validator"


def test_the_missing_validator_text_counts_one_request_singular() -> None:
    step_list = _small(_fit("step", 1))
    with pytest.raises(ReplayArtefactError) as caught:
        load_step_list(dump_envelope(step_list))
    assert (
        caught.value.problem == "the step list holds 1 fit request and no fit validator was given"
    )


def test_a_step_list_without_fits_needs_no_validator_and_never_calls_one() -> None:
    calls: list[JsonValue] = []

    def validator(request: JsonValue) -> None:
        calls.append(request)

    step_list = _small()
    assert load_step_list(dump_envelope(step_list), fit_validator=validator) == step_list
    assert load_step_list(dump_envelope(step_list)) == step_list
    assert calls == []


def test_the_validator_is_called_once_per_fit_with_the_exact_request() -> None:
    calls: list[JsonValue] = []

    def validator(request: JsonValue) -> None:
        calls.append(request)

    step_list = _small(_fit("step", 1, REQUEST_A), _fit("raw", 0, REQUEST_B))
    loaded = load_step_list(dump_envelope(step_list), fit_validator=validator)
    assert loaded == step_list
    assert calls == [REQUEST_A, REQUEST_B]


def test_an_invalid_request_is_refused_naming_the_fit_index() -> None:
    calls: list[JsonValue] = []

    def validator(request: JsonValue) -> None:
        calls.append(request)
        if request == REQUEST_B:
            message = "solver 'x' is not known"
            raise ValueError(message)

    step_list = _small(_fit("step", 1, REQUEST_A), _fit("raw", 0, REQUEST_B))
    with pytest.raises(ReplayArtefactError) as caught:
        load_step_list(dump_envelope(step_list), fit_validator=validator)
    assert caught.value.problem == "fit 1 is refused by the fit unit: solver 'x' is not known"
    assert caught.value.next_step == "write the fit request again with the fit unit"
    assert calls == [REQUEST_A, REQUEST_B]


def test_the_first_invalid_request_stops_the_check() -> None:
    calls: list[JsonValue] = []

    def validator(request: JsonValue) -> None:
        calls.append(request)
        message = "no"
        raise ValueError(message)

    step_list = _small(_fit("step", 1, REQUEST_A), _fit("raw", 0, REQUEST_B))
    with pytest.raises(ReplayArtefactError, match=r"fit 0 is refused"):
        load_step_list(dump_envelope(step_list), fit_validator=validator)
    assert calls == [REQUEST_A]


def test_a_validator_error_that_is_not_a_value_error_passes_through() -> None:
    def validator(_request: JsonValue) -> None:
        message = "model"
        raise KeyError(message)

    step_list = _small(_fit("step", 1))
    with pytest.raises(KeyError):
        load_step_list(dump_envelope(step_list), fit_validator=validator)


@pytest.mark.parametrize(
    "request_body",
    [
        pytest.param({"model": ID}, id="a value"),
        pytest.param({ID: 1}, id="a key"),
        pytest.param({"model": {"deep": [{"k": [ID]}]}}, id="a nested list value"),
        pytest.param({"model": {"deep": {ID: [1]}}}, id="a nested key"),
        pytest.param({"model": f"see {ID} here"}, id="inside a longer string"),
    ],
)
def test_a_content_id_inside_a_request_is_refused_before_the_validator_runs(
    request_body: JsonValue,
) -> None:
    calls: list[JsonValue] = []

    def validator(request: JsonValue) -> None:
        calls.append(request)

    data = dump_envelope(_small(_fit("step", 1, request_body)))
    with pytest.raises(ReplayArtefactError) as caught:
        load_step_list(data, fit_validator=validator)
    assert caught.value.problem == "the step list names a content id or an operation digest"
    assert caught.value.next_step == "a step list names inputs by position only"
    assert calls == []


def test_the_exporter_refuses_a_request_that_names_a_content_id(chain: Chain) -> None:
    with pytest.raises(ReplayArtefactError, match="content id"):
        _export(chain, (_fit("step", 4, {"model": chain.root_ids[0]}),), _accept)
    assert list(chain.freeze.iterdir()) == []


def test_the_exporter_writes_the_fits_and_they_load_back_equal(chain: Chain) -> None:
    fits = (_fit("step", 4, REQUEST_A), _fit("raw", 1, REQUEST_B))
    _export(chain, fits, _accept)
    loaded = load_step_list(_written_bytes(chain), fit_validator=_accept)
    assert loaded.fits == fits
    assert loaded.fits[0].request == REQUEST_A
    assert loaded.fits[1].request == REQUEST_B
    assert loaded.fits[1].input == StepNode(origin="raw", index=1)


def test_the_round_trip_is_lossless_down_to_the_bytes(chain: Chain) -> None:
    fits = (_fit("step", 4, REQUEST_A), _fit("raw", 1, REQUEST_B))
    _export(chain, fits, _accept)
    written = _written_bytes(chain)
    loaded = load_step_list(written, fit_validator=_accept)
    assert dump_envelope(loaded) == written
    assert not written.endswith(b"\n")
    again = step_list_of(
        recipe_of(loaded, chain.recipe.roots), loaded.raw, loaded.fits, loaded.expected
    )
    assert again == loaded
    assert dump_envelope(again) == written


def test_the_request_is_canonical_json_in_the_file(chain: Chain) -> None:
    fits = (_fit("step", 4, REQUEST_B),)
    _export(chain, fits, _accept)
    written = _written_bytes(chain)
    assert canonical_json(REQUEST_B) in written
    body = json.loads(written)["body"]
    assert list(body) == sorted(body)
    assert body["fits"] == [{"input": {"index": 4, "origin": "step"}, "request": REQUEST_B}]
    assert b'"weights":[0.1,1e-12,3,-2.5e+22]' in written


def test_a_float_request_value_keeps_its_exact_text(chain: Chain) -> None:
    request: JsonValue = {"a": 0.1, "b": 1e-12, "c": 1e21, "d": 5e-324, "e": 123456789.125}
    _export(chain, (_fit("step", 4, request),), _accept)
    written = _written_bytes(chain)
    loaded = load_step_list(written, fit_validator=_accept)
    assert loaded.fits[0].request == request
    assert dump_envelope(loaded) == written


@pytest.mark.parametrize("number", [2.5e17, -2.5e20, 9007199254740992.0, 1e16])
def test_the_exporter_refuses_a_float_the_json_text_would_turn_into_an_integer(
    chain: Chain, number: float
) -> None:
    """Canonical JSON writes 2^53 <= |x| < 1e21 without an exponent; reading gives an integer."""
    with pytest.raises(ReplayArtefactError) as caught:
        _export(chain, (_fit("step", 4, {"bound": number}),), _accept)
    assert caught.value.problem.startswith(
        "the step list does not round-trip through canonical JSON: "
        "value cannot be written as canonical JSON: "
    )
    assert "exceeds safe integer domain" in caught.value.problem
    assert caught.value.next_step == _NUMBERS
    assert list(chain.freeze.iterdir()) == []


def test_the_exporter_refuses_a_reload_that_writes_other_bytes(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spectrafit.project import replay_artefact  # noqa: PLC0415  # the name under test

    real = replay_artefact.load_step_list

    def altered(raw: bytes, *, fit_validator: FitRequestValidator | None = None) -> ReplayStepList:
        loaded = real(raw, fit_validator=fit_validator)
        return loaded.model_copy(update={"epoch": loaded.epoch + 1})

    monkeypatch.setattr(replay_artefact, "load_step_list", altered)
    with pytest.raises(ReplayArtefactError) as caught:
        _export(chain, (_fit("step", 4),), _accept)
    assert caught.value.problem == "the step list does not write the same bytes after a reload"
    assert caught.value.next_step == "write the step list again with the exporter"
    assert list(chain.freeze.iterdir()) == []


def test_the_exporter_refuses_such_a_float_in_a_step_parameter_with_no_fit(chain: Chain) -> None:
    leaking = chain.recipe.steps[0].model_copy(
        update={"parameters": {**chain.recipe.steps[0].parameters, "note": 2.5e17}}
    )
    recipe = chain.recipe.model_copy(update={"steps": (leaking, *chain.recipe.steps[1:])})
    with pytest.raises(ReplayArtefactError) as caught:
        export_replay_artefact(
            chain.lineage.model_copy(update={"recipe": recipe}),
            chain.raw,
            manifest=chain.manifest,
            catalog=chain.catalog,
            data_root=chain.data_root,
            reader=read_entry,
            freeze_dir=chain.freeze,
        )
    assert caught.value.problem.startswith(
        "the step list does not round-trip through canonical JSON: "
    )
    assert caught.value.next_step == _NUMBERS
    assert list(chain.freeze.iterdir()) == []


def test_the_exporter_refuses_an_integer_beyond_two_to_the_53_minus_1(chain: Chain) -> None:
    with pytest.raises(ReplayArtefactError) as caught:
        _export(chain, (_fit("step", 4, {"count": 10**17}),), _accept)
    assert caught.value.problem.startswith(
        "the step list does not round-trip through canonical JSON: "
    )
    assert caught.value.next_step == _NUMBERS
    assert list(chain.freeze.iterdir()) == []


@pytest.mark.parametrize(
    "number",
    [
        9.007199254740991e15,
        1e21,
        1e300,
        pytest.param(2.0**52, id="2.0**52"),
        0.1,
        3.0,
        12345.678,
        -1e-300,
    ],
)
def test_the_exporter_accepts_floats_that_survive(chain: Chain, number: float) -> None:
    _export(chain, (_fit("step", 4, {"bound": number}),), _accept)
    written = _written_bytes(chain)
    assert dump_envelope(load_step_list(written, fit_validator=_accept)) == written


def test_the_exporter_validates_before_it_writes(chain: Chain) -> None:
    calls: list[JsonValue] = []

    def validator(request: JsonValue) -> None:
        calls.append(request)
        if request == REQUEST_B:
            message = "bad bound"
            raise ValueError(message)

    fits = (_fit("step", 4, REQUEST_A), _fit("raw", 0, REQUEST_B))
    with pytest.raises(ReplayArtefactError) as caught:
        _export(chain, fits, validator)
    assert caught.value.problem == "fit 1 is refused by the fit unit: bad bound"
    assert calls == [REQUEST_A, REQUEST_B]
    assert list(chain.freeze.iterdir()) == []


def test_the_exporter_without_a_validator_refuses_fits_and_writes_nothing(chain: Chain) -> None:
    with pytest.raises(ReplayArtefactError, match="no fit validator was given"):
        _export(chain, (_fit("step", 4),), None)
    assert list(chain.freeze.iterdir()) == []


def test_the_exporter_refuses_a_fit_at_a_position_that_does_not_exist(chain: Chain) -> None:
    with pytest.raises(ReplayArtefactError, match="fit 0 reads step 5") as caught:
        _export(chain, (_fit("step", 5),), _accept)
    assert caught.value.next_step == "rebuild the recipe from the result's lineage"
    assert list(chain.freeze.iterdir()) == []


def test_the_exporter_without_fits_writes_the_bytes_without_the_fits_part(chain: Chain) -> None:
    _export(chain)
    assert b'"fits"' not in _written_bytes(chain)
    assert json.loads(_written_bytes(chain))["schema_version"] == str(ReplayStepList.SCHEMA_VERSION)


def test_step_list_of_takes_fits_and_recipe_of_ignores_them(chain: Chain) -> None:
    fits = (_fit("step", 4),)
    with_fits = step_list_of(chain.recipe, chain.raw, fits)
    without = step_list_of(chain.recipe, chain.raw)
    assert with_fits.fits == fits
    assert without.fits == ()
    assert recipe_of(with_fits, chain.recipe.roots) == recipe_of(without, chain.recipe.roots)
    assert recipe_of(with_fits, chain.recipe.roots).spec() == chain.recipe.spec()
    assert with_fits.epoch == NUMERICS_EPOCH


def test_step_list_of_wraps_a_bad_fit_position_in_the_artefact_error(chain: Chain) -> None:
    with pytest.raises(ReplayArtefactError, match="fit 0 reads raw entry 2"):
        step_list_of(chain.recipe, chain.raw, (_fit("raw", 2),))


def test_the_preparation_replay_is_the_same_with_fits_present(chain: Chain) -> None:
    fits = (_fit("step", 4, REQUEST_A), _fit("raw", 0, REQUEST_B))
    _export(chain, fits, _accept)
    frozen = replay_frozen(chain.freeze, chain.data_root, read_entry, fit_validator=_accept)
    assert isinstance(frozen, ReplaySame)
    assert tuple(content_hash(doc) for doc in frozen.documents) == chain.output_ids


def test_a_replay_with_fits_validates_them_once_each_at_the_load_and_at_the_replay(
    chain: Chain,
) -> None:
    calls: list[JsonValue] = []

    def validator(request: JsonValue) -> None:
        calls.append(request)

    fits = (_fit("step", 4, REQUEST_A), _fit("raw", 0, REQUEST_B))
    _export(chain, fits, _accept)
    replay_frozen(chain.freeze, chain.data_root, read_entry, fit_validator=validator)
    assert calls == [REQUEST_A, REQUEST_B, REQUEST_A, REQUEST_B]


def test_a_replay_with_fits_and_no_validator_is_refused_before_a_file_is_read(
    chain: Chain,
) -> None:
    _export(chain, (_fit("step", 4),), _accept)
    (chain.freeze / CATALOG_FILE).write_bytes(b"")
    with pytest.raises(ReplayArtefactError, match="no fit validator was given"):
        replay_frozen(chain.freeze, chain.data_root, read_entry)


def test_a_replay_with_an_invalid_request_is_refused_before_a_file_is_read(chain: Chain) -> None:
    _export(chain, (_fit("step", 4),), _accept)
    (chain.freeze / CATALOG_FILE).write_bytes(b"")

    def refuse(_request: JsonValue) -> None:
        message = "no such solver"
        raise ValueError(message)

    with pytest.raises(ReplayArtefactError, match="fit 0 is refused by the fit unit"):
        replay_frozen(chain.freeze, chain.data_root, read_entry, fit_validator=refuse)


def test_a_replay_without_fits_is_unchanged_and_calls_no_validator(chain: Chain) -> None:
    calls: list[JsonValue] = []

    def validator(request: JsonValue) -> None:
        calls.append(request)

    _export(chain)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry, fit_validator=validator)
    assert isinstance(verdict, ReplaySame)
    assert tuple(content_hash(doc) for doc in verdict.documents) == chain.output_ids
    assert calls == []


def _fit_unit_validator(request: JsonValue) -> None:
    """The adapter the fit unit supplies: the model and the settings must validate.

    Raises:
        ValueError: If the request is not an object with a valid model and valid settings.
    """
    if not isinstance(request, dict) or set(request) != {"model", "settings"}:
        message = "a fit request is an object of model and settings"
        raise ValueError(message)
    FitModel.model_validate(request["model"])
    TypeAdapter(FitSettings).validate_python(request["settings"])


def _real_request(solver: str = "trf", tolerance: float = 1e-10) -> JsonValue:
    """Build a request from a real model and settings; the two knobs are written after dumping.

    Returns:
        JsonValue: The request object of model and settings.
    """
    model = FitModel(
        components=(
            GaussianPeak(
                id="p1",
                amplitude=ParameterSpec(value=2.0, min=0.0, max=10.0),
                center=ParameterSpec(value=0.1, min=-1.0, max=1.0),
                sigma=ParameterSpec(value=0.3, min=1e-12, max=5.0),
            ),
            ConstantBackground(id="bg", c=ParameterSpec(value=0.05)),
        )
    )
    settings = TrfSettings(iteration_limit=50)
    request: dict[str, JsonValue] = {
        "model": model.model_dump(mode="json"),
        "settings": {
            **settings.model_dump(mode="json"),
            "kind": solver,
            "convergence_tolerance": tolerance,
        },
    }
    return request


def test_a_real_fit_unit_validator_plugs_in_and_the_request_round_trips(chain: Chain) -> None:
    request = _real_request()
    _export(chain, (_fit("step", 4, request),), _fit_unit_validator)
    written = _written_bytes(chain)
    loaded = load_step_list(written, fit_validator=_fit_unit_validator)
    assert loaded.fits[0].request == request
    assert dump_envelope(loaded) == written
    assert isinstance(loaded.fits[0].request, dict)
    model = FitModel.model_validate(loaded.fits[0].request["model"])
    assert [component.id for component in model.components] == ["p1", "bg"]
    assert model.model_dump(mode="json") == loaded.fits[0].request["model"]


@pytest.mark.parametrize(
    ("request_body", "needle"),
    [
        pytest.param(_real_request("newton"), "kind", id="an unknown solver"),
        pytest.param(
            _real_request(tolerance=-1.0), "convergence_tolerance", id="a negative tolerance"
        ),
        pytest.param(
            {"model": {"components": []}, "settings": {}}, "components", id="no component"
        ),
        pytest.param({"settings": {}}, "model and settings", id="no model"),
        pytest.param(["not", "an", "object"], "model and settings", id="not an object"),
    ],
)
def test_a_real_fit_unit_validator_refuses_a_bad_request_naming_the_fit(
    chain: Chain, request_body: JsonValue, needle: str
) -> None:
    with pytest.raises(ReplayArtefactError) as caught:
        _export(
            chain,
            (_fit("step", 4, _real_request()), _fit("raw", 0, request_body)),
            _fit_unit_validator,
        )
    assert caught.value.problem.startswith("fit 1 is refused by the fit unit: ")
    assert needle in caught.value.problem
    assert "\n" not in caught.value.problem
    assert list(chain.freeze.iterdir()) == []


def test_the_validator_type_is_a_callable_of_one_json_value_returning_none() -> None:
    validator: FitRequestValidator = _fit_unit_validator
    assert validator(_real_request()) is None


def test_the_loaded_fit_regex_never_sees_a_content_id(chain: Chain) -> None:
    _export(chain, (_fit("step", 4, _real_request()),), _fit_unit_validator)
    assert re.search(r"sha256:[0-9a-f]{64}", _written_bytes(chain).decode()) is None


def test_hand_written_fits_in_a_body_load_through_the_envelope(chain: Chain) -> None:
    _export(chain)
    envelope = json.loads(_written_bytes(chain))
    envelope["body"]["fits"] = [{"input": {"origin": "step", "index": 4}, "request": REQUEST_A}]
    loaded = load_step_list(canonical_json(envelope), fit_validator=_accept)
    assert loaded.fits == (_fit("step", 4, REQUEST_A),)
    envelope["body"]["fits"] = [{"input": {"origin": "step", "index": 5}, "request": REQUEST_A}]
    with pytest.raises(ReplayArtefactError, match="fit 0 reads step 5"):
        load_step_list(canonical_json(envelope), fit_validator=_accept)
    envelope["body"]["fits"] = [{"input": {"origin": "step", "index": 4}}]
    with pytest.raises(ReplayArtefactError, match="the step list is invalid"):
        load_step_list(canonical_json(envelope), fit_validator=_accept)


def _storable(number: float) -> bool:
    return abs(number) < 2.0**53 or abs(number) >= 1e21


_NUMBERS_OK: Final = st.one_of(
    st.integers(min_value=-(2**53) + 1, max_value=2**53 - 1),
    st.floats(allow_nan=False, allow_infinity=False).filter(_storable),
)
_TEXT: Final = st.text(max_size=12).filter(lambda text: "sha256:" not in text)
_JSON: Final[st.SearchStrategy[JsonValue]] = st.recursive(
    st.one_of(st.none(), st.booleans(), _NUMBERS_OK, _TEXT),
    lambda inner: st.one_of(st.lists(inner, max_size=4), st.dictionaries(_TEXT, inner, max_size=4)),
    max_leaves=12,
)


@given(request=_JSON)
def test_any_json_request_round_trips_to_the_same_bytes_and_the_validator_sees_it(
    request: JsonValue,
) -> None:
    seen: list[JsonValue] = []

    def validator(value: JsonValue) -> None:
        seen.append(value)

    step_list = _small(_fit("step", 1, request))
    written = dump_envelope(step_list)
    loaded = load_step_list(written, fit_validator=validator)
    assert loaded == step_list
    assert seen == [request]
    assert dump_envelope(loaded) == written
    assert canonical_json(request) in written


def test_an_explicit_empty_fits_list_is_refused_so_absent_is_the_one_stored_form() -> None:
    envelope = json.loads(GOLDEN.read_bytes())
    envelope["body"]["fits"] = []
    with pytest.raises(ReplayArtefactError) as caught:
        load_step_list(canonical_json(envelope))
    assert caught.value.problem == (
        "the step list stores an empty fits list; absent is the one stored form of no fits"
    )
    assert caught.value.next_step == "write the step list again with the exporter"


def test_a_step_list_with_fits_still_writes_the_part() -> None:
    envelope = json.loads(GOLDEN.read_bytes())
    envelope["body"]["fits"] = [{"input": {"origin": "step", "index": 0}, "request": {"model": 1}}]
    loaded = load_step_list(canonical_json(envelope), fit_validator=lambda _request: None)
    assert len(loaded.fits) == 1
    assert "fits" in dump_body(loaded)
