"""Property and fuzz tests of the project brick: identities, ledger, plan store, replay.

The property tests state what must hold for every input of a domain: a run id is
a sortable ULID that carries its time, a SpecKey follows the JSON value and nothing else, a
ResultDigest follows every body field, the ledger gives back what it was given, the plan store
gives back the step it kept. The fuzz tests feed bytes to the three readers of
files and of standard input and accept only the documented outcomes; they carry the `fuzz`
marker, so `poe test` leaves them out and `poe fuzz` runs them. No deadline: a deadline is
flaky on a shared runner (as in `tests/conftest.py`); the property tests that fsync a file
or load the step registry for the first time drop it too.
"""

import json
import random
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError
from tests.fuzz_inputs import SEED_ROOT, isolated, seed_files, seed_id, seeds, unchanged

from spectrafit.errors import LogError
from spectrafit.prep.smooth import MovingAverage, Smooth
from spectrafit.project.hashing import ContentHash, content_hash, plan_hash
from spectrafit.project.identities import new_run_id, result_digest, spec_key
from spectrafit.project.ledger import RunEntry, RunLedger, RunStatus
from spectrafit.project.recipe import (
    Binding,
    LineageError,
    PlanStore,
    Recipe,
    RecipeRoot,
    RecipeStep,
    RootRef,
    StepRef,
    convert_plans,
)
from spectrafit.project.replay import ReplayReport, main
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import RawSignal, SourceFile
from spectrafit.schema import canonical_json

_CROCKFORD: Final = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_MAX_SAFE: Final = 2**53 - 1
_TIME_LIMIT: Final = 2**48

type _Path = tuple[str | int, ...]


_times = st.integers(min_value=0, max_value=_TIME_LIMIT - 1)
_hex_digests = st.binary(min_size=32, max_size=32).map(lambda raw: "sha256:" + raw.hex())
_leaves = (
    st.none()
    | st.booleans()
    | st.integers(min_value=-_MAX_SAFE, max_value=_MAX_SAFE)
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=8)
)


def _containers(children: st.SearchStrategy[JsonValue]) -> st.SearchStrategy[JsonValue]:
    return st.lists(children, max_size=4) | st.dictionaries(
        st.text(max_size=6), children, max_size=4
    )


_json_values: st.SearchStrategy[JsonValue] = st.recursive(_leaves, _containers, max_leaves=12)


class _Parts(BaseModel):
    """The fields of a synthetic raw signal that a result digest must follow.

    Attributes:
        axis (tuple[float, float, float, float]): Strictly increasing axis values.
        values (tuple[float, float, float, float]): Signal values, one per axis point.
        axis_unit (str): Unit of the axis.
        value_unit (str): Unit of the values.
        path (str): Project-relative path of the source file.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    axis: tuple[float, float, float, float]
    values: tuple[float, float, float, float]
    axis_unit: str = "eV"
    value_unit: str = "a.u."
    path: str = "raw/scan.dat"

    def to_raw(self) -> RawSignal:
        """Build the raw signal.

        Returns:
            RawSignal: The signal with a fixed source hash.
        """
        return RawSignal(
            axis=list(self.axis),
            values=list(self.values),
            axis_unit=self.axis_unit,
            value_unit=self.value_unit,
            source=SourceFile(path=self.path, sha256="sha256:" + "ab" * 32),
        )


_finite = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)
_steps_of_axis = st.tuples(*[st.floats(min_value=0.1, max_value=10.0)] * 4)
_parts = st.builds(
    _Parts,
    axis=_steps_of_axis.map(
        lambda steps: (steps[0], steps[0] + steps[1], steps[0] + steps[1] + steps[2], 1e3)
    ),
    values=st.tuples(_finite, _finite, _finite, _finite),
    axis_unit=st.text(alphabet="abeVkm", min_size=1, max_size=6),
    value_unit=st.text(alphabet="abc.u", min_size=1, max_size=6),
    path=st.from_regex(r"d[a-z]{1,8}/f[a-z]{1,8}\.dat", fullmatch=True),
)


def _smooths(window: int, source: str, mask_policy: str, short_run: str) -> Smooth:
    return Smooth.model_validate(
        {
            "source": source,
            "method": {"method": "moving_average", "window": window},
            "mask_policy": mask_policy,
            "short_run": short_run,
        }
    )


_smooth_steps = st.builds(
    _smooths,
    window=st.integers(min_value=1, max_value=500).map(lambda half: 2 * half + 1),
    source=_hex_digests,
    mask_policy=st.sampled_from(["raise", "per_segment"]),
    short_run=st.sampled_from(["copy_unsmoothed", "mask"]),
)


def _entries_of(
    run_id: str, status: RunStatus, digests: tuple[str, str, str], reason: str
) -> RunEntry:
    stored = status == "stored"
    return RunEntry(
        run_id=run_id,
        status=status,
        spec_key=digests[0],
        result_digest=digests[1],
        content_id=digests[2],
        reason=None if stored else reason,
    )


_run_entries = st.builds(
    _entries_of,
    run_id=st.text(alphabet=_CROCKFORD, min_size=26, max_size=26),
    status=st.sampled_from(["stored", "not_reproducible", "broken_lineage"]),
    digests=st.tuples(_hex_digests, _hex_digests, _hex_digests),
    reason=st.text(min_size=1, max_size=40),
)

_node_refs = st.integers(min_value=0, max_value=5).map(lambda n: RootRef(root=n)) | st.integers(
    min_value=0, max_value=5
).map(lambda n: StepRef(step=n))
_bindings = st.builds(
    Binding,
    field=st.text(min_size=1, max_size=8),
    nodes=st.lists(_node_refs, min_size=1, max_size=3).map(tuple),
    many=st.booleans(),
)
_recipe_steps = st.builds(
    RecipeStep,
    kind=st.text(min_size=1, max_size=8),
    parameters=st.dictionaries(st.text(max_size=6), _json_values, max_size=3),
    inputs=st.lists(_bindings, max_size=3).map(tuple),
)
_recipe_roots = st.builds(RecipeRoot, content_id=_hex_digests, result_digest=_hex_digests)
_recipes = st.builds(
    Recipe,
    roots=st.lists(_recipe_roots, min_size=1, max_size=3).map(tuple),
    steps=st.lists(_recipe_steps, min_size=1, max_size=3).map(tuple),
)


@st.composite
def _mutated(draw: st.DrawFn, seed: bytes) -> bytes:
    data = bytearray(seed)
    for _ in range(draw(st.integers(min_value=1, max_value=8))):
        edit = draw(st.sampled_from(("flip", "insert", "delete", "truncate", "duplicate")))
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


def _leaf_paths(value: JsonValue, prefix: _Path = ()) -> Iterator[_Path]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _leaf_paths(child, (*prefix, key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _leaf_paths(child, (*prefix, index))
    else:
        yield prefix


def _replaced(value: JsonValue, path: _Path, new: JsonValue) -> JsonValue:
    if not path:
        return new
    head, rest = path[0], path[1:]
    if isinstance(value, dict) and isinstance(head, str):
        return {
            key: _replaced(child, rest, new) if key == head else child
            for key, child in value.items()
        }
    if isinstance(value, list) and isinstance(head, int):
        return [
            _replaced(child, rest, new) if index == head else child
            for index, child in enumerate(value)
        ]
    raise AssertionError(path)


def _reordered(value: JsonValue, rng: random.Random) -> JsonValue:
    if isinstance(value, dict):
        items = list(value.items())
        rng.shuffle(items)
        return {key: _reordered(child, rng) for key, child in items}
    if isinstance(value, list):
        return [_reordered(child, rng) for child in value]
    return value


def _decode_crockford(text: str) -> int:
    number = 0
    for character in text:
        number = number << 5 | _CROCKFORD.index(character)
    return number


@given(now_ms=_times)
def test_a_run_id_is_26_crockford_characters_and_carries_its_time(now_ms: int) -> None:
    run_id = new_run_id(now_ms=now_ms)
    assert len(run_id) == 26
    assert set(run_id) <= set(_CROCKFORD)
    assert _decode_crockford(run_id[:10]) == now_ms


@given(times=st.lists(_times, min_size=2, max_size=20, unique=True))
def test_run_ids_sort_in_the_order_of_their_times(times: list[int]) -> None:
    ordered = sorted(times)
    run_ids = [new_run_id(now_ms=now_ms) for now_ms in ordered]
    assert run_ids == sorted(run_ids)
    assert len(set(run_ids)) == len(run_ids)


@given(now_ms=st.integers().filter(lambda n: not 0 <= n < _TIME_LIMIT))
def test_a_run_id_time_outside_48_bits_is_refused_for_every_value(now_ms: int) -> None:
    with pytest.raises(ValueError, match="must fit in 48 bits"):
        new_run_id(now_ms=now_ms)


@given(spec=_json_values, rng=st.randoms(use_true_random=False))
def test_a_spec_key_ignores_the_insertion_order_of_keys(
    spec: JsonValue, rng: random.Random
) -> None:
    shuffled = _reordered(spec, rng)
    assert spec_key(shuffled) == spec_key(spec)
    assert spec_key(spec) == spec_key(json.loads(json.dumps(spec)))


@given(spec=_json_values, new=_leaves, data=st.data())
def test_a_spec_key_differs_when_any_leaf_changes(
    spec: JsonValue, new: JsonValue, data: st.DataObject
) -> None:
    paths = list(_leaf_paths(spec))
    assume(paths and paths != [()])
    path = data.draw(st.sampled_from(paths))
    changed = _replaced(spec, path, new)
    assume(canonical_json(changed) != canonical_json(spec))
    assert spec_key(changed) != spec_key(spec)


@given(spec=_json_values)
def test_a_spec_key_is_deterministic_and_a_sha256_digest(spec: JsonValue) -> None:
    key = spec_key(spec)
    assert key == spec_key(spec)
    assert len(key) == len("sha256:") + 64
    assert key.startswith("sha256:")


@given(parts=_parts)
def test_a_result_digest_is_the_same_for_a_copy(parts: _Parts) -> None:
    raw = parts.to_raw()
    assert result_digest(raw.model_copy()) == result_digest(raw)
    assert result_digest(raw) != content_hash(raw)


@pytest.mark.parametrize("field", ["axis", "values", "axis_unit", "value_unit", "path"])
@given(parts=_parts, other=_parts)
def test_a_result_digest_follows_every_body_field(field: str, parts: _Parts, other: _Parts) -> None:
    changed = parts.model_copy(update={field: getattr(other, field)})
    assume(changed != parts)
    assert result_digest(changed.to_raw()) != result_digest(parts.to_raw())


@given(entry=_run_entries)
def test_a_run_entry_round_trips_through_json(entry: RunEntry) -> None:
    assert RunEntry.model_validate_json(entry.model_dump_json()) == entry


@given(entries=st.lists(_run_entries, max_size=8))
@settings(deadline=None)
def test_a_ledger_gives_back_the_appended_entries_in_order(entries: list[RunEntry]) -> None:
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "runs").mkdir()  # an append makes no folder
        ledger = RunLedger(path=Path(folder) / "runs" / "runs.jsonl")
        assert ledger.entries() == ()
        for count, entry in enumerate(entries, start=1):
            assert ledger.append(entry) == entry
            assert ledger.entries() == tuple(entries[:count])
        assert RunLedger(path=ledger.path).entries() == tuple(entries)


@given(step=_smooth_steps)
@settings(deadline=None)
def test_the_plan_store_gives_back_the_step_it_kept(step: Smooth) -> None:
    with tempfile.TemporaryDirectory() as folder:
        plans = PlanStore(root=Path(folder) / "plans")
        digest = plans.put(step)
        assert digest == plan_hash(step)
        assert plans.put(step) == digest
        assert plans.get(digest) == step


@given(step=_smooth_steps, other=_hex_digests)
@settings(deadline=None)
def test_the_plan_store_knows_only_what_it_kept(step: Smooth, other: str) -> None:
    with tempfile.TemporaryDirectory() as folder:
        plans = PlanStore(root=Path(folder) / "plans")
        assert plans.get(plan_hash(step)) is None
        plans.put(step)
        assume(other != plan_hash(step))
        assert plans.get(other) is None


@given(recipe=_recipes)
def test_a_recipe_round_trips_through_json(recipe: Recipe) -> None:
    again = Recipe.model_validate_json(recipe.model_dump_json())
    assert again == recipe
    assert again.spec_key() == recipe.spec_key()


_LEDGER_SEED: Final = seeds("run_entries")[0]


@isolated
def _read_ledger(data: bytes) -> None:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "runs.jsonl"
        path.write_bytes(data)
        message = ""
        try:
            with unchanged(Path(folder)):
                entries = RunLedger(path=path).entries()
        except LogError as error:
            message = str(error)
        else:
            assert all(isinstance(entry, RunEntry) for entry in entries)
        assert folder not in message
        assert path.read_bytes() == data


@pytest.mark.fuzz
def test_the_ledger_seed_is_valid() -> None:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "runs.jsonl"
        path.write_bytes(_LEDGER_SEED)
        with unchanged(Path(folder)):
            assert len(isolated(RunLedger(path=path).entries)()) == 2


@pytest.mark.fuzz
@given(data=st.binary(max_size=2048))
@settings(deadline=None)
def test_the_ledger_reads_arbitrary_bytes_or_raises_a_log_error(data: bytes) -> None:
    _read_ledger(data)


@pytest.mark.fuzz
@given(data=st.data())
@settings(deadline=None)
def test_the_ledger_reads_an_edited_ledger_or_raises_a_log_error(data: st.DataObject) -> None:
    _read_ledger(data.draw(_mutated(_LEDGER_SEED)))


_PLAN_STEP: Final = Smooth(source="sha256:" + "cd" * 32, method=MovingAverage(window=5))


@isolated
def _read_plan(data: bytes) -> None:
    with tempfile.TemporaryDirectory() as folder:
        plans = PlanStore(root=Path(folder) / "plans")
        digest = plans.put(_PLAN_STEP)
        file = plans.store.object_path(digest)
        file.write_bytes(data)
        message = ""
        try:
            with unchanged(Path(folder)):
                step = plans.get(digest)
        except LineageError as error:
            message = str(error)
        else:
            assert step is not None
            assert plan_hash(step) == digest
        assert folder not in message
        assert file.read_bytes() == data


@pytest.mark.fuzz
def test_the_plan_seed_is_valid() -> None:
    with tempfile.TemporaryDirectory() as folder:
        plans = PlanStore(root=Path(folder))
        digest = plans.put(_PLAN_STEP)
        with unchanged(Path(folder)):
            assert isolated(plans.get)(digest) == _PLAN_STEP


def test_a_damaged_step_that_ends_like_another_type_is_not_taken_for_none(tmp_path: Path) -> None:
    """Found by the edited-plan test: ``"doc_type":"rtep"`` in a step gave None."""
    plans = PlanStore(root=tmp_path)
    digest = plans.put(_PLAN_STEP)
    file = plans.store.object_path(digest)
    file.write_bytes(file.read_bytes().replace(b'"doc_type":"step"', b'"doc_type":"rtep"'))
    assert plans.store.stored_type(digest) == "rtep"
    with pytest.raises(LineageError, match="does not match its digest"):
        plans.get(digest)


def test_the_id_of_a_document_names_no_step(tmp_path: Path) -> None:
    plans = PlanStore(root=tmp_path)
    raw = _Parts(axis=(1.0, 2.0, 3.0, 4.0), values=(0.0, 1.0, 4.0, 9.0)).to_raw()
    assert plans.get(plans.store.put(raw)) is None


@pytest.mark.fuzz
@given(data=st.binary(max_size=2048))
@settings(deadline=None)
def test_the_plan_store_reads_arbitrary_bytes_or_raises_a_lineage_error(data: bytes) -> None:
    _read_plan(data)


@pytest.mark.fuzz
@given(data=st.data())
@settings(deadline=None)
def test_the_plan_store_reads_an_edited_plan_or_raises_a_lineage_error(
    data: st.DataObject,
) -> None:
    with tempfile.TemporaryDirectory() as folder:
        plans = PlanStore(root=Path(folder))
        digest = plans.put(_PLAN_STEP)
        seed = plans.store.object_path(digest).read_bytes()
    _read_plan(data.draw(_mutated(seed)))


_ALPHA_STEP: Final = (SEED_ROOT / "plan_store" / "smooth.json").read_bytes()
"""The file an alpha release kept `_PLAN_STEP` in."""


@isolated
def _convert(data: bytes) -> tuple[str, ...]:
    """Convert one step file; it stays as it is, and a refusal stores nothing.

    Returns:
        tuple[str, ...]: What was converted.
    """
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name) / "plans"
        folder.mkdir()
        file = folder / (plan_hash(_PLAN_STEP).removeprefix("sha256:") + ".json")
        file.write_bytes(data)
        plans = PlanStore(root=Path(name) / "store")
        converted: tuple[str, ...] = ()
        message = ""
        with unchanged(folder):
            try:
                converted = convert_plans(folder, plans)
            except LineageError as error:
                message = str(error)
        assert name not in message
        assert plans.digests() == converted
        assert file.read_bytes() == data
        return converted


def test_the_alpha_step_seed_is_converted() -> None:
    assert _convert(_ALPHA_STEP) == (plan_hash(_PLAN_STEP),)


@pytest.mark.parametrize(
    "name", ["step-kind-empty", "step-kind-lone-surrogate", "step-parameter-lone-surrogate"]
)
def test_a_step_file_no_step_can_be_made_of_is_refused_by_its_name(
    tmp_path: Path, name: str
) -> None:
    """The file is valid JSON of format 1; only the step or its digest cannot be made of it."""
    folder = tmp_path / "plans"
    folder.mkdir()
    file = folder / f"{plan_hash(_PLAN_STEP).removeprefix('sha256:')}.json"
    file.write_bytes((SEED_ROOT / "plan_store" / f"{name}.json").read_bytes())
    plans = PlanStore(root=tmp_path / "store")
    with pytest.raises(LineageError) as refused:
        convert_plans(folder, plans)
    assert refused.value.problem == f"the step file {file.name} cannot be read as a step"
    assert isinstance(refused.value.__cause__, ValueError)
    assert plans.digests() == ()


@pytest.mark.fuzz
@given(data=st.binary(max_size=2048))
@settings(deadline=None)
def test_the_conversion_reads_arbitrary_bytes_or_raises_a_lineage_error(data: bytes) -> None:
    _convert(data)


@pytest.mark.fuzz
@given(data=st.data())
@settings(deadline=None)
def test_the_conversion_reads_an_edited_file_or_raises_a_lineage_error(
    data: st.DataObject,
) -> None:
    _convert(data.draw(_mutated(_ALPHA_STEP)))


@pytest.fixture(scope="module")
def replay_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Make the folder of the store that `replay_seed` names.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Makes the folder.

    Returns:
        Path: The folder, outside the ones `isolated` watches.
    """
    return tmp_path_factory.mktemp("replay-store")


@pytest.fixture(scope="module")
def replay_seed(replay_store: Path) -> bytes:
    """Make a valid replay request: one stored raw signal and one smoothing step.

    Args:
        replay_store (Path): The store folder.

    Returns:
        bytes: The request JSON, as the fresh process reads it on standard input.
    """
    store = ObjectStore(root=replay_store)
    raw = _Parts(axis=(1.0, 2.0, 3.0, 4.0), values=(0.0, 1.0, 4.0, 9.0)).to_raw()
    content_id: ContentHash = store.put(raw)
    request = seeds("replay_request")[0]
    assert content_id.encode() in request
    return _in_store(request, store.root)


def _in_store(request: bytes, root: Path) -> bytes:
    """Put the store folder into a kept replay request, in place of its marker.

    Returns:
        bytes: The request as a replay process reads it.
    """
    return request.replace(b'"@STORE@"', json.dumps(str(root)).encode())


@isolated
def _replay(data: bytes) -> None:
    try:
        code, out, err = main(data)
    except ValidationError:
        return
    if code == 0:
        assert ReplayReport.model_validate_json(out)
        assert err == ""
    else:
        assert code == 2
        assert out == ""
        assert err


@pytest.mark.fuzz
def test_the_replay_seed_is_valid(replay_seed: bytes, replay_store: Path) -> None:
    with unchanged(replay_store):
        code, out, err = isolated(main)(replay_seed)
    assert (code, err) == (0, "")
    assert len(ReplayReport.model_validate_json(out).step_outputs) == 1


@pytest.mark.fuzz
@given(data=st.binary(max_size=2048))
@settings(deadline=None)
def test_replay_reads_arbitrary_bytes_or_rejects_the_request(data: bytes) -> None:
    _replay(data)


@pytest.mark.fuzz
@given(data=st.data())
@settings(deadline=None)
def test_replay_reads_an_edited_request_or_rejects_it(
    replay_seed: bytes, replay_store: Path, data: st.DataObject
) -> None:
    edited = data.draw(_mutated(replay_seed))
    with unchanged(replay_store):
        _replay(edited)


@pytest.mark.fuzz
@pytest.mark.parametrize(
    "path", seed_files("run_entries", "plan_store", "replay_request"), ids=seed_id
)
def test_seed_replays_in_poe_fuzz(path: Path, tmp_path: Path) -> None:
    data = path.read_bytes()
    if path.parent.name == "run_entries":
        _read_ledger(data)
    elif path.parent.name == "plan_store":
        _ = _convert(data)
    else:
        _replay(_in_store(data, tmp_path))
