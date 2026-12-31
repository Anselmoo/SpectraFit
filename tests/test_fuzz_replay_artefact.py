"""Fuzz the step-list loader.

`load_step_list` reads untrusted bytes from the freeze directory. It returns a `ReplayStepList`
or raises `ReplayArtefactError`. `replay_frozen` reads the same bytes from the step-list file of
a freeze directory and returns a verdict, or raises an error its docstring names: the two of the
step list, or `ExternalDataError` and `ExternalHashMismatchError`. An error of the reader the test
passes in, such as a column option it does not know, must come out as the very same object. Any
other exception fails the test, and a hang is stopped by the limit in `tests/conftest.py` (no
Hypothesis deadline). A load that succeeds must re-dump to bytes that load again to an equal
step list. Generators: raw bytes; a valid step list written by the exporter from the synthetic
chain, with 1 to 8 random edits (flip, insert, delete, truncate, duplicate); the same bytes with
one key written twice; the kept seeds with 1 to 3 values changed, which stay valid JSON and so
reach the steps; and the exported step list with one step of another kind or method, with 1 to 3 of
that step's values changed.
"""

import re
import shutil
import tempfile
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import JsonValue, ValidationError
from tests.fuzz_inputs import isolated, seed_files, seed_id, seeds, unchanged
from tests.replay_chain import Chain, build_chain, read_entry

from spectrafit.project.external_data import ExternalDataError, ExternalHashMismatchError
from spectrafit.project.replay_artefact import (
    CATALOG_FILE,
    MANIFEST_FILE,
    STEP_LIST_FILE,
    ReplayArtefactError,
    StepListVersionError,
    export_replay_artefact,
    load_step_list,
    replay_frozen,
)
from spectrafit.project.step_list import RawEntry
from spectrafit.project.tiers import RawSignal
from spectrafit.reading import ReadError, TableTooLargeError
from spectrafit.schema import canonical_json, dump_envelope, parse_json

pytestmark = [
    pytest.mark.fuzz,
]

_EDITS: Final = ("flip", "insert", "delete", "truncate", "duplicate")
_READER_ERRORS: Final = (ValidationError, ReadError, TableTooLargeError, IndexError)
"""What `read_entry` raises for options, a source path or a signal index it cannot serve."""
_ODD_VALUES: Final[tuple[JsonValue, ...]] = (
    None,
    True,
    0,
    1,
    -1,
    2,
    0.5,
    1e-12,
    1e17,
    1e300,
    -1e300,
    2**52,
    "",
    " x",
    "x\n",
    "../x",
    "linear",
    "step",
    [],
    {},
)
_OTHER_STEPS: Final[dict[str, tuple[str, dict[str, JsonValue]]]] = {
    "smooth-gaussian": ("smooth", {"method": {"method": "gaussian", "sigma_points": 3.0}}),
    "smooth-savitzky-golay": (
        "smooth",
        {"method": {"method": "savitzky_golay", "window": 7, "polyorder": 2}},
    ),
    "derivative-central": ("derivative", {"method": {"method": "central_difference"}}),
    "derivative-savitzky-golay": (
        "derivative",
        {"method": {"method": "savitzky_golay", "window": 7, "polyorder": 2}},
    ),
    "despike-hampel": ("despike", {"method": {"method": "hampel", "window_x": 5.0, "k": 6.0}}),
    "despike-running-median": (
        "despike",
        {"method": {"method": "running_median", "window_x": 5.0, "k": 6.0}},
    ),
    "despike-tukey": ("despike", {"method": {"method": "tukey_3rs3r", "k": 6.0}}),
    "mask": (
        "mask",
        {
            "methods": [
                {"method": "ranges", "ranges": [{"lo": 10.0, "hi": 11.0}], "where": "inside"},
                {"method": "value_range", "lo": 0.0, "hi": None},
                {"method": "median_deglitch", "window_x": 5.0, "k_mad": 6.0, "min_neighbours": 3},
            ],
            "reason": "synthetic",
        },
    ),
    "combine-difference": (
        "combine",
        {"operation": "difference", "scale": 1.0, "ratio_floor": 1e-6},
    ),
    "combine-ratio": ("combine", {"operation": "ratio", "scale": 1.0, "ratio_floor": 1e-6}),
}
"""Kind and parameters of steps no kept seed has; each one runs on the synthetic chain."""
_KEY: Final = re.compile(rb'"([a-z0-9_]+)":')


@pytest.fixture(scope="module")
def chain(tmp_path_factory: pytest.TempPathFactory) -> Chain:
    """The synthetic chain with its replay artefact in ``chain.freeze``.

    Returns:
        Chain: The data root, the artefact and the documents behind it.
    """
    chain = build_chain(tmp_path_factory.mktemp("fuzz-chain"))
    export_replay_artefact(
        chain.lineage,
        chain.raw,
        manifest=chain.manifest,
        catalog=chain.catalog,
        data_root=chain.data_root,
        reader=read_entry,
        freeze_dir=chain.freeze,
    )
    return chain


@pytest.fixture(scope="module")
def seed(chain: Chain) -> bytes:
    """The step-list bytes the exporter writes for the synthetic chain.

    Returns:
        bytes: A valid step list.
    """
    return (chain.freeze / STEP_LIST_FILE).read_bytes()


@isolated
def _load_or_refuse(data: bytes) -> None:
    try:
        loaded = load_step_list(data)
    except ReplayArtefactError:
        return
    assert load_step_list(dump_envelope(loaded)) == loaded


@isolated
def _replay_or_refuse(chain: Chain, data: bytes) -> None:
    """Replay a freeze directory whose step list holds any bytes."""
    of_reader: list[Exception] = []

    def reader(entry: RawEntry, raw: bytes) -> RawSignal:
        try:
            return read_entry(entry, raw)
        except _READER_ERRORS as error:
            of_reader.append(error)
            raise

    with tempfile.TemporaryDirectory() as folder:
        for name in (MANIFEST_FILE, CATALOG_FILE):
            shutil.copyfile(chain.freeze / name, Path(folder) / name)
        (Path(folder) / STEP_LIST_FILE).write_bytes(data)
        refusals = (
            ReplayArtefactError,
            StepListVersionError,
            ExternalDataError,
            ExternalHashMismatchError,
        )
        with unchanged(Path(folder)), unchanged(chain.data_root):
            try:
                replayed = replay_frozen(Path(folder), chain.data_root, reader)
            except refusals:
                return
            except _READER_ERRORS as error:
                if not any(error is raised for raised in of_reader):
                    raise
                return
        assert len(replayed.documents) == len(load_step_list(data).steps)


@isolated
def _replay_to_another_document(chain: Chain, data: bytes, index: int) -> None:
    """Replay a step list that must give a verdict, with another document at one step."""
    with tempfile.TemporaryDirectory() as folder:
        for name in (MANIFEST_FILE, CATALOG_FILE):
            shutil.copyfile(chain.freeze / name, Path(folder) / name)
        (Path(folder) / STEP_LIST_FILE).write_bytes(data)
        with unchanged(Path(folder)), unchanged(chain.data_root):
            replayed = replay_frozen(Path(folder), chain.data_root, read_entry)
        assert replayed.documents[index] != chain.outputs[index]


@st.composite
def _mutated(draw: st.DrawFn, seed: bytes) -> bytes:
    data = bytearray(seed)
    for _ in range(draw(st.integers(min_value=1, max_value=8))):
        edit = draw(st.sampled_from(_EDITS))
        position = draw(st.integers(min_value=0, max_value=len(data)))
        if edit == "flip" and data:
            data[min(position, len(data) - 1)] ^= draw(st.integers(min_value=1, max_value=255))
        elif edit == "insert":
            data[position:position] = draw(st.binary(min_size=1, max_size=8))
        elif edit == "delete":
            del data[position : position + draw(st.integers(min_value=1, max_value=8))]
        elif edit == "truncate":
            del data[position:]
        elif edit == "duplicate":
            length = draw(st.integers(min_value=1, max_value=32))
            data[position:position] = data[position : position + length]
    return bytes(data)


def _places(body: JsonValue) -> list[tuple[str | int, ...]]:
    """List where a value of the raw entries or the steps sits, as keys and indices.

    Returns:
        list[tuple[str | int, ...]]: The places, outer ones first.
    """
    assert isinstance(body, dict)
    found: list[tuple[str | int, ...]] = []
    pending: list[tuple[tuple[str | int, ...], JsonValue]] = [
        (("raw",), body["raw"]),
        (("steps",), body["steps"]),
    ]
    while pending:
        place, value = pending.pop(0)
        if isinstance(value, dict):
            pending.extend(((*place, key), value[key]) for key in sorted(value))
        elif isinstance(value, list):
            pending.extend(((*place, number), item) for number, item in enumerate(value))
        if len(place) > 1:
            found.append(place)
    return found


def _with(value: JsonValue, place: tuple[str | int, ...], new: JsonValue) -> JsonValue:
    """Copy a JSON value with another value at one place of `_places`.

    Returns:
        JsonValue: The copy.
    """
    if not place:
        return new
    if isinstance(value, dict):
        return {k: _with(v, place[1:], new) if k == place[0] else v for k, v in value.items()}
    if isinstance(value, list):
        return [_with(v, place[1:], new) if n == place[0] else v for n, v in enumerate(value)]
    return value


def _with_step(kept: bytes, name: str) -> tuple[JsonValue, int]:
    """Put one step of `_OTHER_STEPS` in place of the merge at the end of the exported list.

    It reads the first regridded scan, a combine the second one too, and no step reads its output.

    Returns:
        tuple[JsonValue, int]: The envelope, and the index of the new step.
    """
    envelope = parse_json(kept)
    kind, parameters = _OTHER_STEPS[name]
    assert isinstance(envelope, dict)
    body = envelope["body"]
    assert isinstance(body, dict)
    steps = body["steps"]
    assert isinstance(steps, list)
    index = len(steps) - 1
    step = steps[index]
    assert isinstance(step, dict)
    step.update({"kind": kind, "name": "changed_1", "parameters": dict(parameters)})
    step["inputs"] = [
        {"field": field, "many": False, "nodes": [{"origin": "step", "index": node}]}
        for field, node in (("source", 1), ("other", 3))[: 2 if kind == "combine" else 1]
    ]
    return envelope, index


@st.composite
def _other_step(draw: st.DrawFn, kept: bytes) -> bytes:
    """Put a step of `_OTHER_STEPS` in and give 1 to 3 of its parameters another value.

    Returns:
        bytes: The changed step list.
    """
    envelope, index = _with_step(kept, draw(st.sampled_from(sorted(_OTHER_STEPS))))
    assert isinstance(envelope, dict)
    parameters = ("steps", index, "parameters")
    for _ in range(draw(st.integers(min_value=1, max_value=3))):
        places = [p for p in _places(envelope["body"]) if p[:3] == parameters]
        place = draw(st.sampled_from(places))
        envelope["body"] = _with(envelope["body"], place, draw(st.sampled_from(_ODD_VALUES)))
    return canonical_json(envelope)


@st.composite
def _other_values(draw: st.DrawFn, kept: bytes) -> bytes:
    """Give 1 to 3 values of the raw entries and steps another value; the JSON stays valid.

    Returns:
        bytes: The changed step list.
    """
    envelope = parse_json(kept)
    assert isinstance(envelope, dict)
    for _ in range(draw(st.integers(min_value=1, max_value=3))):
        place = draw(st.sampled_from(_places(envelope["body"])))
        envelope["body"] = _with(envelope["body"], place, draw(st.sampled_from(_ODD_VALUES)))
    return canonical_json(envelope)


def test_the_seed_carries_the_expected_answer_and_the_raw_hashes(seed: bytes) -> None:
    """The mutated seeds start from a step list with the 1-0-2 parts, so they edit those too."""
    envelope = parse_json(seed)
    assert isinstance(envelope, dict)
    body = envelope["body"]
    assert isinstance(body, dict)
    assert "expected" in body
    loaded = isolated(load_step_list)(seed)
    assert loaded.expected is not None
    assert len(loaded.expected.roots) == len(loaded.raw)
    assert all(entry.sha256 is not None for entry in loaded.raw)


def test_the_seed_is_a_valid_step_list(seed: bytes) -> None:
    load = isolated(load_step_list)
    assert load(seed) == load(dump_envelope(load(seed)))


@given(data=st.binary(max_size=2048))
@settings(deadline=None)
def test_raw_bytes(chain: Chain, data: bytes) -> None:
    _load_or_refuse(data)
    _replay_or_refuse(chain, data)


@given(data=st.data())
@settings(deadline=None)
def test_mutated_seed(chain: Chain, seed: bytes, data: st.DataObject) -> None:
    kept = data.draw(st.sampled_from((seed, *seeds("step_list"))))
    changed = data.draw(_mutated(kept))
    _load_or_refuse(changed)
    _replay_or_refuse(chain, changed)


@given(changed=st.sampled_from(seeds("step_list")).flatmap(_other_values))
@settings(deadline=None)
def test_changed_values_of_a_seed(chain: Chain, changed: bytes) -> None:
    """Most byte edits break the JSON; these reach the kinds, parameters and conditions.

    Only the replay is checked, not the re-dump: the loader reads an integer beyond 2^53 - 1 that
    canonical JSON cannot write back, which the exporter refuses to freeze.
    """
    _replay_or_refuse(chain, changed)


@pytest.mark.parametrize("name", _OTHER_STEPS)
def test_a_step_no_seed_has_runs_before_it_is_changed(chain: Chain, seed: bytes, name: str) -> None:
    """The start of `test_changed_values_of_a_step_no_seed_has` is a verdict, not a refusal."""
    envelope, index = _with_step(seed, name)
    _replay_to_another_document(chain, canonical_json(envelope), index)


@given(data=st.data())
@settings(deadline=None)
def test_changed_values_of_a_step_no_seed_has(
    chain: Chain, seed: bytes, data: st.DataObject
) -> None:
    """The kept seeds hold few kinds and methods; these are the other ones of the prepare unit."""
    _replay_or_refuse(chain, data.draw(_other_step(seed)))


@pytest.mark.parametrize("path", seed_files("step_list"), ids=seed_id)
def test_seed_replays_in_poe_fuzz(chain: Chain, path: Path) -> None:
    _load_or_refuse(path.read_bytes())
    _replay_or_refuse(chain, path.read_bytes())


@given(data=st.data())
@settings(deadline=None)
def test_a_key_written_twice(seed: bytes, data: st.DataObject) -> None:
    hits = list(_KEY.finditer(seed))
    hit = data.draw(st.sampled_from(hits))
    value = data.draw(st.sampled_from([b"null", b"0", b"[]", b"{}", b'"x"']))
    _load_or_refuse(seed[: hit.start()] + hit.group(0) + value + b"," + seed[hit.start() :])
