"""The replay artefact: manifest, hash catalog and step list, exported into a freeze directory.

The chain is synthetic (`tests/replay_chain.py`): two scans, each smoothed and regridded, then
merged, so one binding holds several inputs and the recipe has two roots. The step list names
inputs by graph position; it is the recipe without content ids, and the two convert into each
other without loss.
"""

import errno
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Final, cast

import jsonschema
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import JsonValue, ValidationError
from tests.replay_chain import Chain, build_chain, read_entry

from spectrafit.errors import SpectraFitError
from spectrafit.prep.base import PrepInputError
from spectrafit.project.external_data import (
    ExternalDataError,
    ExternalHashMismatchError,
    load_hash_catalog,
)
from spectrafit.project.hashing import NUMERICS_EPOCH, content_hash
from spectrafit.project.identities import result_digest
from spectrafit.project.recipe import (
    Binding,
    Lineage,
    LineageError,
    NodeRef,
    Recipe,
    RecipeRoot,
    RecipeStep,
    RootRef,
    StepRef,
)
from spectrafit.project.replay import replay_recipe, run_recipe_steps
from spectrafit.project.replay_artefact import (
    CATALOG_FILE,
    MANIFEST_FILE,
    STEP_LIST_FILE,
    ReplayArtefactError,
    ReplayArtefactWriteError,
    ReplayEpochDiffers,
    ReplaySame,
    StepListVersionError,
    _check_roots_reread,
    export_replay_artefact,
    load_step_list,
    recipe_of,
    recipe_steps_of,
    replay_frozen,
    step_list_of,
)
from spectrafit.project.step_list import (
    NAMES_REQUIRED_FROM,
    RawEntry,
    ReplayStepList,
    StepBinding,
    StepEntry,
    StepNode,
)
from spectrafit.project.tiers import ConditionError, RawSignal
from spectrafit.schema import Document, SchemaError, canonical_json, dump_envelope, parse_json
from spectrafit.schema.export import document_json_schema
from spectrafit.signal import CoordinateError, GridError


def _next_addition() -> str:
    """Return the version text one ADDITION above the code's step-list version."""
    version = ReplayStepList.SCHEMA_VERSION
    return f"{version.model}-{version.revision}-{version.addition + 1}"


SCHEMA_FILE: Final = Path(__file__).parent.parent / "schemas" / "replay_step_list.schema.json"
CONTENT_ID: Final = re.compile(r"sha256:[0-9a-f]{64}")
OWN: Final = b"# an earlier freeze file\n"

type Export = Callable[[Chain], None]


@pytest.fixture
def chain(tmp_path: Path) -> Chain:
    return build_chain(tmp_path)


def _export(chain: Chain, recipe: Recipe | None = None) -> None:
    export_replay_artefact(
        chain.lineage if recipe is None else chain.lineage.model_copy(update={"recipe": recipe}),
        chain.raw,
        manifest=chain.manifest,
        catalog=chain.catalog,
        data_root=chain.data_root,
        reader=read_entry,
        freeze_dir=chain.freeze,
    )


def _names(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


def _written(chain: Chain) -> ReplayStepList:
    _export(chain)
    return load_step_list((chain.freeze / STEP_LIST_FILE).read_bytes())


def _roots_of(chain: Chain) -> tuple[RecipeRoot, ...]:
    """Re-read the roots from the raw bytes, as a replay does, not from the recipe.

    Returns:
        tuple[RecipeRoot, ...]: The root each raw entry reads to.
    """
    documents = [
        read_entry(entry, (chain.data_root / entry.file).read_bytes()) for entry in chain.raw
    ]
    return tuple(
        RecipeRoot(content_id=content_hash(doc), result_digest=result_digest(doc))
        for doc in documents
    )


def _envelope(body: dict[str, JsonValue]) -> bytes:
    return canonical_json({"doc_type": "replay_step_list", "schema_version": "1-0-0", "body": body})


def _valid_body(chain: Chain) -> dict[str, JsonValue]:
    body = json.loads((chain.freeze / STEP_LIST_FILE).read_bytes())["body"]
    assert isinstance(body, dict)
    return cast("dict[str, JsonValue]", body)


def test_the_exporter_writes_the_three_parts_beside_the_freeze_file(chain: Chain) -> None:
    (chain.freeze / "OWN.toml").write_bytes(OWN)
    written = export_replay_artefact(
        chain.lineage,
        chain.raw,
        manifest=chain.manifest,
        catalog=chain.catalog,
        data_root=chain.data_root,
        reader=read_entry,
        freeze_dir=chain.freeze,
    )
    assert written.manifest == chain.freeze / MANIFEST_FILE
    assert written.hash_catalog == chain.freeze / CATALOG_FILE
    assert written.step_list == chain.freeze / STEP_LIST_FILE
    assert _names(chain.freeze) == sorted([MANIFEST_FILE, CATALOG_FILE, STEP_LIST_FILE, "OWN.toml"])
    assert (chain.freeze / "OWN.toml").read_bytes() == OWN
    assert (chain.freeze / MANIFEST_FILE).read_bytes() == chain.manifest.read_bytes()


def test_the_exporter_never_creates_the_freeze_file(chain: Chain) -> None:
    _export(chain)
    assert "OWN.toml" not in _names(chain.freeze)
    assert len(_names(chain.freeze)) == 3


def test_the_catalog_lists_only_the_files_the_step_list_reads_in_first_use_order(
    chain: Chain,
) -> None:
    _export(chain)
    written = load_hash_catalog(chain.freeze / CATALOG_FILE)
    assert list(written) == [entry.file for entry in chain.raw]
    assert "scans/unused.dat" in chain.catalog
    assert "scans/unused.dat" not in written
    assert all(written[path] == chain.catalog[path] for path in written)


def test_a_file_read_twice_has_one_catalog_line(chain: Chain) -> None:
    again = chain.raw[0].model_copy(update={"source_path": "raw/again.dat"})
    entries = (chain.raw[0], again)
    documents = [
        read_entry(entry, (chain.data_root / entry.file).read_bytes()) for entry in entries
    ]
    merge = RecipeStep(
        kind="merge",
        parameters={},
        inputs=(Binding(field="sources", many=True, nodes=(RootRef(root=0), RootRef(root=1))),),
    )
    recipe = Recipe(
        roots=tuple(
            RecipeRoot(content_id=content_hash(doc), result_digest=result_digest(doc))
            for doc in documents
        ),
        steps=(merge,),
    )
    stepped = run_recipe_steps(
        recipe.steps, [(content_hash(document), document) for document in documents]
    )
    export_replay_artefact(
        Lineage(recipe=recipe, step_outputs=tuple(content_id for content_id, _ in stepped)),
        entries,
        manifest=chain.manifest,
        catalog=chain.catalog,
        data_root=chain.data_root,
        reader=read_entry,
        freeze_dir=chain.freeze,
    )
    assert list(load_hash_catalog(chain.freeze / CATALOG_FILE)) == ["scans/a.dat"]
    assert len((chain.freeze / CATALOG_FILE).read_bytes().splitlines()) == 1


def test_the_exporter_refuses_a_missing_freeze_directory(chain: Chain, tmp_path: Path) -> None:
    missing = tmp_path / "nowhere"
    with pytest.raises(ReplayArtefactWriteError, match="folder of the replay files"):
        export_replay_artefact(
            chain.lineage,
            chain.raw,
            manifest=chain.manifest,
            catalog=chain.catalog,
            data_root=chain.data_root,
            reader=read_entry,
            freeze_dir=missing,
        )
    assert not missing.exists()


def test_the_exporter_refuses_a_freeze_path_that_is_a_file(chain: Chain, tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.write_bytes(b"x")
    with pytest.raises(ReplayArtefactWriteError, match="folder of the replay files"):
        export_replay_artefact(
            chain.lineage,
            chain.raw,
            manifest=chain.manifest,
            catalog=chain.catalog,
            data_root=chain.data_root,
            reader=read_entry,
            freeze_dir=plain,
        )


@pytest.mark.parametrize("part", [MANIFEST_FILE, CATALOG_FILE, STEP_LIST_FILE])
def test_the_exporter_never_overwrites_a_part_and_writes_none_of_the_others(
    chain: Chain, part: str
) -> None:
    planted = chain.freeze / part
    planted.write_bytes(b"planted")
    with pytest.raises(ReplayArtefactWriteError, match=re.escape(part)):
        _export(chain)
    assert planted.read_bytes() == b"planted"
    assert _names(chain.freeze) == [part]


def test_the_exporter_refuses_a_dangling_link_with_the_name_of_a_part(
    chain: Chain, tmp_path: Path
) -> None:
    (chain.freeze / MANIFEST_FILE).symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ReplayArtefactWriteError, match="already exists"):
        _export(chain)
    assert _names(chain.freeze) == [MANIFEST_FILE]


def test_a_manifest_is_exported_byte_for_byte(chain: Chain) -> None:
    _export(chain)
    assert (chain.freeze / "data-manifest.toml").read_bytes() == chain.manifest.read_bytes()


def test_a_damaged_manifest_stops_the_replay(chain: Chain) -> None:
    _export(chain)
    (chain.freeze / MANIFEST_FILE).write_bytes(b'schema = "x"\n')
    with pytest.raises(ExternalDataError) as caught:
        replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert caught.value.problem == f"{MANIFEST_FILE} cannot be read as a data manifest"


def test_an_export_that_fails_part_way_leaves_nothing_and_can_be_repeated(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The disk is full at the second file: no file stays, so the next export is not refused."""
    calls: list[int] = []

    def full_at_the_second(descriptor: int) -> None:
        calls.append(descriptor)
        if len(calls) == 2:
            raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr("spectrafit.project.store.os.fsync", full_at_the_second)
        with pytest.raises(ReplayArtefactWriteError, match="could not be written"):
            _export(chain)
    assert len(calls) == 2
    assert _names(chain.freeze) == []
    _export(chain)
    assert _names(chain.freeze) == sorted([MANIFEST_FILE, CATALOG_FILE, STEP_LIST_FILE])


def test_the_exporter_never_writes_through_a_link(chain: Chain, tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    (chain.freeze / STEP_LIST_FILE).symlink_to(target)
    with pytest.raises(ReplayArtefactWriteError, match="already exists"):
        _export(chain)
    assert not target.exists()
    assert _names(chain.freeze) == [STEP_LIST_FILE]


def test_the_exporter_refuses_a_root_that_does_not_reread_to_its_stored_id(chain: Chain) -> None:
    """A RawSignal edited before it was stored cannot replay from the artefact."""
    first = chain.recipe.roots[0]
    edited = first.model_copy(update={"content_id": "sha256:" + "5" * 64})
    recipe = chain.recipe.model_copy(update={"roots": (edited, chain.recipe.roots[1])})
    with pytest.raises(ReplayArtefactError, match="does not re-read"):
        _export(chain, recipe)
    assert _names(chain.freeze) == []


def test_the_exporter_refuses_a_root_whose_answer_differs_though_its_id_matches(
    chain: Chain,
) -> None:
    first = chain.recipe.roots[0]
    other = first.model_copy(update={"result_digest": "sha256:" + "6" * 64})
    recipe = chain.recipe.model_copy(update={"roots": (other, chain.recipe.roots[1])})
    with pytest.raises(ReplayArtefactError, match="does not re-read"):
        _export(chain, recipe)
    assert _names(chain.freeze) == []


def test_the_exporter_refuses_a_recipe_and_raw_entries_that_differ_in_number(
    chain: Chain,
) -> None:
    with pytest.raises(ReplayArtefactError, match="2 roots but 1 raw entries"):
        export_replay_artefact(
            chain.lineage,
            chain.raw[:1],
            manifest=chain.manifest,
            catalog=chain.catalog,
            data_root=chain.data_root,
            reader=read_entry,
            freeze_dir=chain.freeze,
        )
    assert _names(chain.freeze) == []


def test_the_exporter_refuses_a_file_the_catalog_does_not_list(chain: Chain) -> None:
    catalog = {path: file for path, file in chain.catalog.items() if path != chain.raw[1].file}
    with pytest.raises(ReplayArtefactError, match=r"scans/b\.dat"):
        export_replay_artefact(
            chain.lineage,
            chain.raw,
            manifest=chain.manifest,
            catalog=catalog,
            data_root=chain.data_root,
            reader=read_entry,
            freeze_dir=chain.freeze,
        )
    assert _names(chain.freeze) == []


def test_the_exporter_refuses_a_data_file_that_changed(chain: Chain) -> None:
    (chain.data_root / chain.raw[0].file).write_bytes(b"1 2 3\n4 5 6\n")
    with pytest.raises(ExternalHashMismatchError):
        _export(chain)
    assert _names(chain.freeze) == []


def test_the_exporter_refuses_a_catalog_key_that_is_not_the_files_own_path(chain: Chain) -> None:
    """The written catalog names a file by its path, so a replay would not find the entry."""
    entry = chain.raw[0]
    original = chain.data_root / entry.file
    alias = "scans/alias.dat"
    (chain.data_root / alias).write_bytes(original.read_bytes())
    listed = chain.catalog[entry.file]
    catalog = chain.catalog | {entry.file: listed.model_copy(update={"path": alias})}
    with pytest.raises(ReplayArtefactError, match=re.escape(entry.file)):
        export_replay_artefact(
            chain.lineage,
            chain.raw,
            manifest=chain.manifest,
            catalog=catalog,
            data_root=chain.data_root,
            reader=read_entry,
            freeze_dir=chain.freeze,
        )
    assert _names(chain.freeze) == []


def test_the_exporter_refuses_a_manifest_that_is_not_one(chain: Chain) -> None:
    chain.manifest.write_bytes(b'schema = "x"\n')
    with pytest.raises(ExternalDataError, match=r"data-manifest\.toml cannot be read"):
        _export(chain)
    assert _names(chain.freeze) == []


def test_the_exporter_refuses_a_recipe_that_would_write_a_content_id(chain: Chain) -> None:
    leaking = chain.recipe.steps[0].model_copy(
        update={"parameters": {**chain.recipe.steps[0].parameters, "note": chain.root_ids[0]}}
    )
    recipe = chain.recipe.model_copy(update={"steps": (leaking, *chain.recipe.steps[1:])})
    with pytest.raises(ReplayArtefactError, match="content id"):
        _export(chain, recipe)
    assert _names(chain.freeze) == []


def test_a_failed_write_leaves_no_part_behind(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spectrafit.project import replay_artefact  # noqa: PLC0415  # the name under test

    real = replay_artefact.write_new_file
    calls: list[Path] = []

    def failing(path: Path, data: bytes) -> None:
        calls.append(path)
        if len(calls) == len((MANIFEST_FILE, CATALOG_FILE, STEP_LIST_FILE)):
            raise OSError(errno.ENOSPC, "No space left on device")
        real(path, data)

    monkeypatch.setattr(replay_artefact, "write_new_file", failing)
    with pytest.raises(ReplayArtefactWriteError) as caught:
        _export(chain)
    assert caught.value.problem == "step-list.json could not be written (No space left on device)"
    assert caught.value.next_step == "check the folder of the replay files and write again"
    assert len(calls) == 3
    assert _names(chain.freeze) == []


def test_a_part_that_vanished_does_not_hide_why_the_write_failed(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cleanup removes what this call created, and a part already gone is not an error."""
    from spectrafit.project import replay_artefact  # noqa: PLC0415  # the name under test

    real = replay_artefact.write_new_file

    def failing(path: Path, data: bytes) -> None:
        if path.name == CATALOG_FILE:
            (chain.freeze / MANIFEST_FILE).unlink()
            raise OSError(errno.EIO, "Input/output error")
        real(path, data)

    monkeypatch.setattr(replay_artefact, "write_new_file", failing)
    with pytest.raises(ReplayArtefactWriteError) as caught:
        _export(chain)
    assert caught.value.problem == "hash-catalog.jsonl could not be written (Input/output error)"
    assert _names(chain.freeze) == []


def test_the_step_list_names_no_content_id(chain: Chain) -> None:
    _export(chain)
    text = (chain.freeze / STEP_LIST_FILE).read_text()
    assert CONTENT_ID.search(text) is None
    for content_id in (*chain.root_ids, *chain.output_ids):
        assert content_id not in text
    for content_id in (root.content_id for root in chain.recipe.roots):
        assert content_id not in text


def test_the_step_list_holds_the_steps_by_position(chain: Chain) -> None:
    step_list = _written(chain)
    assert step_list.epoch == NUMERICS_EPOCH
    assert [step.kind for step in step_list.steps] == [
        "smooth",
        "regrid",
        "smooth",
        "regrid",
        "merge",
    ]
    merge = step_list.steps[4]
    assert [(node.origin, node.index) for node in merge.inputs[0].nodes] == [
        ("step", 1),
        ("step", 3),
    ]
    assert merge.inputs[0].many is True
    assert [(node.origin, node.index) for node in step_list.steps[0].inputs[0].nodes] == [
        ("raw", 0)
    ]
    assert [(node.origin, node.index) for node in step_list.steps[2].inputs[0].nodes] == [
        ("raw", 1)
    ]
    assert [entry.file for entry in step_list.raw] == ["scans/a.dat", "scans/b.dat"]
    assert all(entry.reader == "columns" for entry in step_list.raw)


def test_the_recipe_and_the_step_list_convert_into_each_other_without_loss(chain: Chain) -> None:
    """Stored form to file to loaded form and back, equal recipe, equal key."""
    step_list = _written(chain)
    roots = _roots_of(chain)
    assert roots == chain.recipe.roots
    rebuilt = recipe_of(step_list, roots)
    assert _unnamed(rebuilt) == chain.recipe  # the first write stores kind_k names
    assert rebuilt.spec_key() == chain.recipe.spec_key()
    assert rebuilt.spec() == chain.recipe.spec()
    # the other way: the file's step list, via the recipe, is the same step list and file
    again = step_list_of(rebuilt, step_list.raw, step_list.fits, step_list.expected)
    assert again == step_list
    assert dump_envelope(again) == (chain.freeze / STEP_LIST_FILE).read_bytes()


def test_the_written_step_list_validates_against_its_committed_schema(chain: Chain) -> None:
    _export(chain)
    schema = parse_json(SCHEMA_FILE.read_bytes())
    assert isinstance(schema, dict)
    instance = json.loads((chain.freeze / STEP_LIST_FILE).read_bytes())
    jsonschema.validate(instance, schema)
    broken = {**instance, "body": {**instance["body"], "epoch": 0}}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(broken, schema)


def _null_branches(node: JsonValue) -> int:
    """Count the ``{"type": "null"}`` branches anywhere in a JSON schema node.

    Returns:
        int: The number of null branches below the node.
    """
    pending: list[JsonValue] = [node]
    found = 0
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            found += item.get("type") == "null"
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return found


def test_the_generated_schema_has_no_null_branch_for_the_optional_parts() -> None:
    schema = document_json_schema(ReplayStepList)
    envelope = schema["properties"]
    assert isinstance(envelope, dict)
    body = envelope["body"]
    assert isinstance(body, dict)
    properties = body["properties"]
    assert isinstance(properties, dict)
    assert "expected" in properties
    assert _null_branches(properties["expected"]) == 0
    definitions = schema["$defs"]
    assert isinstance(definitions, dict)
    raw = definitions["RawEntry"]
    assert isinstance(raw, dict)
    raw_properties = raw["properties"]
    assert isinstance(raw_properties, dict)
    assert "sha256" in raw_properties
    assert _null_branches(raw_properties["sha256"]) == 0
    assert _null_branches(properties["fits"]) == 0
    required = body.get("required", [])
    assert isinstance(required, list)
    assert "expected" not in required


def test_the_committed_schema_is_the_generated_one() -> None:
    assert SCHEMA_FILE.read_bytes() == canonical_json(document_json_schema(ReplayStepList)) + b"\n"


def test_a_step_list_replays_to_the_documents_the_session_made(chain: Chain) -> None:
    _export(chain)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplaySame)
    assert tuple(content_hash(doc) for doc in verdict.documents) == chain.output_ids
    report = replay_recipe(chain.recipe, chain.store)
    assert report.step_outputs == chain.output_ids


def test_a_step_list_of_another_numerics_epoch_still_loads_and_replays(chain: Chain) -> None:
    """The epoch is information; a replay never refuses on it."""
    _export(chain)
    envelope = json.loads((chain.freeze / STEP_LIST_FILE).read_bytes())
    envelope["body"]["epoch"] = NUMERICS_EPOCH + 98
    data = canonical_json(envelope)
    assert load_step_list(data).epoch == NUMERICS_EPOCH + 98
    (chain.freeze / STEP_LIST_FILE).write_bytes(data)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayEpochDiffers)
    assert tuple(content_hash(doc) for doc in verdict.documents) == chain.output_ids


def test_a_replay_reads_every_raw_file_hash_checked(chain: Chain) -> None:
    _export(chain)
    (chain.data_root / chain.raw[1].file).write_bytes(b"1 2 3\n4 5 6\n")
    with pytest.raises(ExternalHashMismatchError):
        replay_frozen(chain.freeze, chain.data_root, read_entry)


def test_a_replay_refuses_a_file_the_catalog_does_not_list(chain: Chain) -> None:
    _export(chain)
    (chain.freeze / CATALOG_FILE).write_bytes(b"")
    with pytest.raises(ReplayArtefactError, match=r"scans/a\.dat"):
        replay_frozen(chain.freeze, chain.data_root, read_entry)


@pytest.mark.parametrize("part", [MANIFEST_FILE, CATALOG_FILE, STEP_LIST_FILE])
def test_a_replay_from_the_folder_refuses_an_incomplete_artefact(chain: Chain, part: str) -> None:
    _export(chain)
    (chain.freeze / part).unlink()
    with pytest.raises(SpectraFitError):
        replay_frozen(chain.freeze, chain.data_root, read_entry)


def _with(chain: Chain, edit: Callable[[dict[str, JsonValue]], None]) -> bytes:
    body = _valid_body(chain)
    edit(body)
    return _envelope(body)


def _first_step(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    steps = body["steps"]
    assert isinstance(steps, list)
    step = steps[0]
    assert isinstance(step, dict)
    return step


def _parameters(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    parameters = _first_step(body)["parameters"]
    assert isinstance(parameters, dict)
    return parameters


ID: Final = "sha256:" + "ab" * 32


@pytest.mark.parametrize(
    "plant",
    [
        pytest.param(lambda p: p.update({"note": ID}), id="a parameter value"),
        pytest.param(lambda p: p.update({ID: 1}), id="a parameter key"),
        pytest.param(lambda p: p.update({"nest": {ID: [1]}}), id="a nested key"),
        pytest.param(lambda p: p.update({"nest": [{"deep": [ID]}]}), id="a value in a list"),
        pytest.param(lambda p: p.update({"note": f"see {ID} here"}), id="inside a longer string"),
        pytest.param(lambda p: p.update({"note": "sha256:" + "a" * 65}), id="65 hex digits"),
        pytest.param(lambda p: p.update({"note": "x" + ID}), id="after a prefix"),
    ],
)
def test_the_loader_refuses_a_content_id_wherever_it_sits(
    chain: Chain, plant: Callable[[dict[str, JsonValue]], None]
) -> None:
    _export(chain)
    data = _with(chain, lambda body: plant(_parameters(body)))
    with pytest.raises(ReplayArtefactError, match="content id"):
        load_step_list(data)


def test_the_loader_refuses_a_content_id_in_the_catalog_name_and_in_an_option(
    chain: Chain,
) -> None:
    _export(chain)

    def in_file(body: dict[str, JsonValue]) -> None:
        raw = body["raw"]
        assert isinstance(raw, list)
        entry = raw[0]
        assert isinstance(entry, dict)
        entry["source_path"] = f"raw/{ID}"

    with pytest.raises(ReplayArtefactError, match="content id"):
        load_step_list(_with(chain, in_file))


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("sha256:" + "a" * 63, id="63 hex digits"),
        pytest.param("sha256:" + "a" * 32 + "g" + "a" * 31, id="a non-hex character"),
        pytest.param("sha256:" + "A" * 64, id="upper-case digits"),
        pytest.param("sha256" + "a" * 64, id="no colon"),
        pytest.param("sha25:" + "a" * 64, id="a shorter name"),
    ],
)
def test_the_loader_accepts_what_is_not_a_content_id(chain: Chain, text: str) -> None:
    _export(chain)
    data = _with(chain, lambda body: _parameters(body).update({"note": text}))
    loaded = load_step_list(data)
    assert loaded.steps[0].parameters["note"] == text


def test_the_loader_refuses_bytes_that_are_not_json() -> None:
    with pytest.raises(ReplayArtefactError, match="not valid JSON"):
        load_step_list(b"{not json")


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        pytest.param(lambda e: e.update({"extra": 1}), "envelope", id="an extra key"),
        pytest.param(lambda e: e.pop("body"), "envelope", id="no body"),
        pytest.param(lambda e: e.update({"doc_type": "raw_signal"}), "doc_type", id="doc_type"),
        pytest.param(lambda e: e.update({"schema_version": "1-1-0"}), "newer", id="newer revision"),
        pytest.param(
            lambda e: e.update({"schema_version": _next_addition()}), "newer", id="newer addition"
        ),
        pytest.param(lambda e: e.update({"schema_version": "one"}), "version", id="bad version"),
        pytest.param(lambda e: e.update({"schema_version": 1}), "version", id="a number version"),
        pytest.param(lambda e: e.update({"body": []}), "body", id="a list body"),
        pytest.param(lambda e: e.update({"doc_type": 1}), "doc_type", id="a number doc_type"),
    ],
)
def test_the_loader_refuses_a_wrong_envelope(
    chain: Chain, edit: Callable[[dict[str, JsonValue]], None], match: str
) -> None:
    _export(chain)
    envelope = json.loads((chain.freeze / STEP_LIST_FILE).read_bytes())
    edit(envelope)
    with pytest.raises(ReplayArtefactError, match=match):
        load_step_list(canonical_json(envelope))


def test_the_loader_refuses_an_envelope_that_is_not_an_object() -> None:
    with pytest.raises(ReplayArtefactError, match="envelope"):
        load_step_list(b"[1]")


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(lambda b: b.update({"surprise": 1}), id="an unknown body field"),
        pytest.param(lambda b: b.pop("raw"), id="a missing field"),
        pytest.param(lambda b: b.update({"epoch": 0}), id="epoch zero"),
        pytest.param(lambda b: b.update({"steps": []}), id="no step"),
        pytest.param(lambda b: b.update({"raw": []}), id="no raw entry"),
        pytest.param(lambda b: _first_step(b).update({"kind": ""}), id="an empty kind"),
        pytest.param(lambda b: _first_step(b).update({"extra": 1}), id="an unknown step field"),
    ],
)
def test_the_loader_refuses_a_body_the_schema_refuses(
    chain: Chain, edit: Callable[[dict[str, JsonValue]], None]
) -> None:
    _export(chain)
    with pytest.raises(ReplayArtefactError, match="step list"):
        load_step_list(_with(chain, edit))


def test_a_loaded_step_list_is_the_exported_one_byte_for_byte(chain: Chain) -> None:
    step_list = _written(chain)
    assert dump_envelope(step_list) == (chain.freeze / STEP_LIST_FILE).read_bytes()
    assert not (chain.freeze / STEP_LIST_FILE).read_bytes().endswith(b"\n")


def _raw(file: str = "scans/a.dat") -> RawEntry:
    return RawEntry(file=file, source_path="raw/a.dat", reader="columns", options={}, signal=0)


def _bind(*nodes: tuple[str, int], field: str = "source", many: bool = False) -> StepBinding:
    return StepBinding(
        field=field,
        many=many,
        nodes=tuple(StepNode(origin="raw" if o == "raw" else "step", index=i) for o, i in nodes),
    )


def _step(*bindings: StepBinding) -> StepEntry:
    return StepEntry(kind="smooth", parameters={}, inputs=bindings)


def _list(raw: tuple[RawEntry, ...], *steps: StepEntry) -> ReplayStepList:
    return ReplayStepList(epoch=1, raw=raw, steps=steps)


def test_a_step_reading_a_raw_entry_and_an_earlier_step_is_valid() -> None:
    step_list = _list(
        (_raw("a"), _raw("b")),
        _step(_bind(("raw", 0))),
        _step(_bind(("raw", 1), ("step", 0), many=True)),
        _step(_bind(("step", 1))),
    )
    assert len(step_list.steps) == 3


@pytest.mark.parametrize(
    ("node", "match"),
    [
        pytest.param(("raw", 1), "raw entry 1", id="raw index equals the count"),
        pytest.param(("raw", 2), "raw entry 2", id="raw index beyond the count"),
        pytest.param(("step", 1), "step 1", id="step index equals the step's own"),
        pytest.param(("step", 2), "step 2", id="a later step"),
    ],
)
def test_a_position_that_does_not_exist_yet_is_refused(node: tuple[str, int], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        _list((_raw(),), _step(_bind(("raw", 0))), _step(_bind(node)))


def test_the_first_step_cannot_read_a_step() -> None:
    with pytest.raises(ValidationError, match="step 0"):
        _list((_raw(),), _step(_bind(("step", 0))))


def test_a_raw_entry_nothing_reads_is_refused() -> None:
    with pytest.raises(ValidationError, match="never read"):
        _list((_raw("a"), _raw("b")), _step(_bind(("raw", 1))))


def test_a_step_reading_step_zero_does_not_count_as_reading_raw_entry_zero() -> None:
    with pytest.raises(ValidationError, match="never read"):
        _list((_raw("a"), _raw("b")), _step(_bind(("raw", 1))), _step(_bind(("step", 0))))


def test_a_single_input_binding_names_exactly_one_node() -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        _list((_raw(),), _step(_bind(("raw", 0), ("raw", 0), many=False)))
    with pytest.raises(ValidationError):
        _bind()


def test_a_step_binds_each_field_once() -> None:
    with pytest.raises(ValidationError, match="twice"):
        _list(
            (_raw(),),
            _step(_bind(("raw", 0), field="a"), _bind(("raw", 0), field="a")),
        )


def test_a_binding_field_that_is_also_a_parameter_key_is_refused() -> None:
    clash = StepEntry(
        kind="smooth", parameters={"window": 3, "source": "x"}, inputs=(_bind(("raw", 0)),)
    )
    with pytest.raises(
        ValidationError, match="step 1: the input field 'source' is also a parameter"
    ):
        _list((_raw(),), _step(_bind(("raw", 0))), clash)


def test_a_parameter_named_differently_from_the_binding_field_is_accepted() -> None:
    other = StepEntry(
        kind="smooth", parameters={"window": 3, "sources": "x"}, inputs=(_bind(("raw", 0)),)
    )
    assert len(_list((_raw(),), other).steps) == 1


def test_a_node_index_is_not_negative() -> None:
    with pytest.raises(ValidationError):
        StepNode(origin="raw", index=-1)


@pytest.mark.parametrize(
    "file",
    [
        "/abs/a.dat",
        "a/../b.dat",
        "a//b.dat",
        "./a.dat",
        "a/.",
        "a\\b.dat",
        "a\x00b",
        "",
        "é.dat",
    ],
)
def test_a_raw_file_is_a_plain_relative_path_in_nfc(file: str) -> None:
    with pytest.raises(ValidationError):
        _raw(file)


def test_a_plain_relative_raw_file_is_accepted() -> None:
    assert _raw("sub/dir/é.dat").file == "sub/dir/é.dat"


def test_the_reader_is_one_of_the_known_readers() -> None:
    with pytest.raises(ValidationError):
        RawEntry.model_validate(
            {"file": "a", "source_path": "a", "reader": "long", "options": {}, "signal": 0}
        )
    with pytest.raises(ValidationError):
        RawEntry(file="a", source_path="a", reader="columns", options={}, signal=-1)


def test_step_list_of_refuses_a_root_no_step_reads(chain: Chain) -> None:
    recipe = chain.recipe.model_copy(update={"roots": (*chain.recipe.roots, chain.recipe.roots[0])})
    with pytest.raises(ReplayArtefactError, match="never read"):
        step_list_of(recipe, (*chain.raw, chain.raw[0]))


def test_recipe_of_refuses_roots_that_differ_in_number(chain: Chain) -> None:
    step_list = _written(chain)
    with pytest.raises(ReplayArtefactError, match="2 raw entries but 1 roots"):
        recipe_of(step_list, chain.recipe.roots[:1])


def _unnamed(recipe: Recipe) -> Recipe:
    """Drop the step names a step list stores, to compare with a recipe that has none.

    Returns:
        Recipe: The recipe without names.
    """
    steps = tuple(step.model_copy(update={"name": None}) for step in recipe.steps)
    return recipe.model_copy(update={"steps": steps})


def _recipe_from(n_roots: int, plan: list[list[tuple[bool, int]]]) -> Recipe:
    """Step 0 reads every root; step k reads the positions `plan[k]` names, kept in range.

    Returns:
        Recipe: A recipe of merge and smooth steps over the given graph.
    """
    roots = tuple(
        RecipeRoot(content_id="sha256:" + f"{i:064x}", result_digest="sha256:" + f"{i + 9:064x}")
        for i in range(n_roots)
    )
    steps = [
        RecipeStep(
            kind="merge",
            parameters={"weighting": "equal"},
            inputs=(
                Binding(
                    field="sources", many=True, nodes=tuple(RootRef(root=i) for i in range(n_roots))
                ),
            ),
        )
    ]
    for number, positions in enumerate(plan, start=1):
        nodes: list[NodeRef] = [
            RootRef(root=index % n_roots) if is_root else StepRef(step=index % number)
            for is_root, index in positions
        ]
        steps.append(
            RecipeStep(
                kind="smooth",
                parameters={"window": number},
                inputs=(Binding(field="source", many=True, nodes=tuple(nodes)),),
            )
        )
    return Recipe(roots=roots, steps=tuple(steps))


@given(
    n_roots=st.integers(min_value=1, max_value=3),
    plan=st.lists(
        st.lists(
            st.tuples(st.booleans(), st.integers(min_value=0, max_value=20)), min_size=1, max_size=3
        ),
        max_size=5,
    ),
)
def test_the_converters_are_inverse_on_any_position_graph(
    n_roots: int, plan: list[list[tuple[bool, int]]]
) -> None:
    recipe = _recipe_from(n_roots, plan)
    raw = tuple(_raw(f"scans/{i}.dat") for i in range(n_roots))
    step_list = step_list_of(recipe, raw)
    assert _unnamed(recipe_of(step_list, recipe.roots)) == recipe
    assert recipe_of(step_list, recipe.roots).spec_key() == recipe.spec_key()
    assert step_list_of(recipe_of(step_list, recipe.roots), raw) == step_list
    assert load_step_list(dump_envelope(step_list)) == step_list


def test_a_root_reference_becomes_raw_and_a_step_reference_becomes_step() -> None:
    recipe = _recipe_from(2, [[(True, 1), (False, 0)]])
    step_list = step_list_of(recipe, (_raw("a"), _raw("b")))
    nodes = step_list.steps[1].inputs[0].nodes
    assert [(node.origin, node.index) for node in nodes] == [("raw", 1), ("step", 0)]
    assert recipe_of(step_list, recipe.roots).steps[1].inputs[0].nodes == (
        RootRef(root=1),
        StepRef(step=0),
    )


def test_the_loader_error_is_the_error_family_of_the_door() -> None:
    assert issubclass(ReplayArtefactError, SpectraFitError)
    assert not issubclass(ReplayArtefactError, SchemaError)


def _envelope_edit(chain: Chain, edit: Callable[[dict[str, JsonValue]], None]) -> bytes:
    _export(chain)
    envelope = json.loads((chain.freeze / STEP_LIST_FILE).read_bytes())
    edit(envelope)
    return canonical_json(envelope)


def _refuse_manifest(chain: Chain) -> None:
    chain.manifest.write_bytes(b'schema = "x"\n')
    _export(chain)


def _refuse_missing_step_list(chain: Chain) -> None:
    _export(chain)
    (chain.freeze / STEP_LIST_FILE).unlink()
    replay_frozen(chain.freeze, chain.data_root, read_entry)


def _refuse_unconvertible(chain: Chain, monkeypatch: pytest.MonkeyPatch) -> None:
    from spectrafit.project import replay_artefact  # noqa: PLC0415  # the name under test

    other = chain.recipe.model_copy(update={"steps": chain.recipe.steps[:1]})
    monkeypatch.setattr(replay_artefact, "recipe_of", lambda _step_list, _roots: other)
    _export(chain)


def _refuse_re_read_of_second_root(chain: Chain) -> None:
    second = chain.recipe.roots[1].model_copy(update={"content_id": "sha256:" + "7" * 64})
    _export(chain, chain.recipe.model_copy(update={"roots": (chain.recipe.roots[0], second)}))


def _refuse_overwrite(chain: Chain) -> None:
    (chain.freeze / MANIFEST_FILE).write_bytes(b"planted")
    _export(chain)


def _refuse_missing_freeze(chain: Chain) -> None:
    export_replay_artefact(
        chain.lineage,
        chain.raw,
        manifest=chain.manifest,
        catalog=chain.catalog,
        data_root=chain.data_root,
        reader=read_entry,
        freeze_dir=chain.freeze / "nowhere",
    )


def _refuse_unlisted_file(chain: Chain) -> None:
    _export(chain)
    (chain.freeze / CATALOG_FILE).write_bytes(b"")
    replay_frozen(chain.freeze, chain.data_root, read_entry)


def _refuse_loose_roots(chain: Chain) -> None:
    recipe_of(_written(chain), chain.recipe.roots[:1])


def _refuse_raw_count(chain: Chain) -> None:
    step_list_of(chain.recipe, chain.raw[:1])


def _refuse_orphan_root(chain: Chain) -> None:
    recipe = chain.recipe.model_copy(update={"roots": (*chain.recipe.roots, chain.recipe.roots[0])})
    step_list_of(recipe, (*chain.raw, chain.raw[0]))


def _loader(edit: Callable[[dict[str, JsonValue]], None]) -> Callable[[Chain], None]:
    def refuse(chain: Chain) -> None:
        load_step_list(_envelope_edit(chain, edit))

    return refuse


def _loader_body(edit: Callable[[dict[str, JsonValue]], None]) -> Callable[[Chain], None]:
    def refuse(chain: Chain) -> None:
        _export(chain)
        load_step_list(_with(chain, edit))

    return refuse


_AGAIN: Final = "write the step list again with the exporter"
_REBUILD: Final = "rebuild the recipe from the result's lineage"


@pytest.mark.parametrize(
    ("refuse", "problem", "next_step"),
    [
        pytest.param(
            _refuse_raw_count,
            "the recipe has 2 roots but 1 raw entries are given",
            "give one raw entry per root, in root order",
            id="step_list_of: raw entries differ in number",
        ),
        pytest.param(
            _refuse_orphan_root,
            "the recipe does not make a valid step list: ",
            _REBUILD,
            id="step_list_of: a root no step reads",
        ),
        pytest.param(
            _refuse_loose_roots,
            "the step list has 2 raw entries but 1 roots",
            "pass the root each raw entry reads to, in order",
            id="recipe_of: roots differ in number",
        ),
        pytest.param(
            _loader(lambda e: e.update({"schema_version": 1})),
            "the step list version is not text",
            _AGAIN,
            id="version: not text",
        ),
        pytest.param(
            _loader(lambda e: e.update({"schema_version": "one"})),
            "the step list version is malformed",
            "write the step list again",
            id="version: malformed",
        ),
        pytest.param(
            _loader(lambda e: e.update({"schema_version": "1-1-0"})),
            "the step list version 1-1-0 is newer than this code's "
            f"{ReplayStepList.SCHEMA_VERSION}",
            "update SpectraFit to read it",
            id="version: newer",
        ),
        pytest.param(
            lambda chain: load_step_list(_envelope_edit(chain, lambda e: e.update({"x": 1}))),
            "the step list is not an envelope of doc_type, schema_version and body",
            _AGAIN,
            id="loader: an extra envelope key",
        ),
        pytest.param(
            lambda chain: load_step_list(
                _envelope_edit(chain, lambda e: e.update({"doc_type": "r"}))
            ),
            "the doc_type 'r' is not a replay step list",
            "pass the step-list file of the replay artefact",
            id="loader: another doc_type",
        ),
        pytest.param(
            lambda chain: load_step_list(
                _envelope_edit(chain, lambda e: e.update({"doc_type": 7}))
            ),
            "the doc_type '7' is not a replay step list",
            "pass the step-list file of the replay artefact",
            id="loader: a number as doc_type",
        ),
        pytest.param(
            _loader(lambda e: e.update({"body": []})),
            "the step list body is not an object",
            _AGAIN,
            id="loader: a list body",
        ),
        pytest.param(
            _loader_body(lambda b: b.update({"surprise": 1})),
            "the step list is invalid: ",
            _AGAIN,
            id="loader: a body the schema refuses",
        ),
        pytest.param(
            lambda _chain: load_step_list(b"{not json"),
            "the step list is not valid JSON: ",
            "write the step list again",
            id="loader: not JSON",
        ),
        pytest.param(
            _loader_body(lambda b: _parameters(b).update({"note": ID})),
            "the step list names a content id or an operation digest",
            "a step list names inputs by position only",
            id="loader: a content id",
        ),
        pytest.param(
            _refuse_unlisted_file,
            "the hash catalog does not list the raw file scans/a.dat",
            "add the size and SHA-256 of the original file to the catalog",
            id="catalog: an unlisted raw file",
        ),
        pytest.param(
            _refuse_missing_step_list,
            "step-list.json cannot be read",
            "take the replay files from an unchanged copy, or export them again",
            id="replay_frozen: no step list",
        ),
        pytest.param(
            _refuse_re_read_of_second_root,
            "root 1 does not re-read from scans/b.dat to the stored raw signal",
            "a raw signal edited before it was stored cannot replay from the raw file; "
            "read it again with the reader",
            id="re-read: the second root differs",
        ),
        pytest.param(
            _refuse_missing_freeze,
            "the folder of the replay files, nowhere, is missing or is not a folder",
            "name an existing folder",
            id="export: no freeze directory",
        ),
        pytest.param(
            _refuse_overwrite,
            "data-manifest.toml already exists in the folder of the replay files",
            "the exporter never overwrites; remove it first",
            id="export: a part exists",
        ),
    ],
)
def test_every_refusal_says_what_went_wrong_and_what_to_do_next(
    chain: Chain, refuse: Callable[[Chain], None], problem: str, next_step: str
) -> None:
    """The text is the contract of a refusal: the exact problem and the exact next step."""
    with pytest.raises((ReplayArtefactError, ReplayArtefactWriteError)) as caught:
        refuse(chain)
    assert caught.value.problem.startswith(problem)
    assert caught.value.next_step == next_step
    assert str(caught.value) == f"{caught.value.problem}. Next step: {next_step}."


def test_another_model_is_refused_with_the_typed_error_and_its_exact_text(chain: Chain) -> None:
    """Not a `ReplayArtefactError`: the file is not damaged, it is of another version."""
    _export(chain)
    envelope = json.loads((chain.freeze / STEP_LIST_FILE).read_bytes())
    envelope["schema_version"] = "2-0-0"
    with pytest.raises(StepListVersionError) as caught:
        load_step_list(canonical_json(envelope))
    assert caught.value.problem == "the step list is MODEL 2, this code reads MODEL 1"
    assert caught.value.next_step == "replay it with the SpectraFit version that wrote it"


def test_the_exporter_refuses_a_step_list_that_does_not_convert_back_to_the_recipe(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The round trip is checked before the first byte is written."""
    with pytest.raises(ReplayArtefactError) as caught:
        _refuse_unconvertible(chain, monkeypatch)
    assert caught.value.problem == "the step list does not convert back to the recipe"
    assert caught.value.next_step == _REBUILD
    assert _names(chain.freeze) == []


def test_the_re_read_check_refuses_entries_and_roots_that_differ_in_number(chain: Chain) -> None:
    with pytest.raises(ValueError, match="zip"):
        _check_roots_reread(chain.recipe, chain.raw[:1], chain.catalog, chain.data_root, read_entry)
    with pytest.raises(ValueError, match="zip"):
        _check_roots_reread(
            chain.recipe.model_copy(update={"roots": chain.recipe.roots[:1]}),
            chain.raw,
            chain.catalog,
            chain.data_root,
            read_entry,
        )


def test_a_manifest_that_is_not_one_is_refused_with_its_next_step(chain: Chain) -> None:
    with pytest.raises(ExternalDataError) as caught:
        _refuse_manifest(chain)
    assert caught.value.problem == "data-manifest.toml cannot be read as a data manifest"
    assert caught.value.next_step == (
        "check the file against the ExternalManifest model; it is TOML with schema, "
        "schema_version, root_env, root_default and [[source]] tables"
    )
    assert _names(chain.freeze) == []


_OWN_NAMES: Final = ("smooth_a", "grid_a", "smooth_b", "grid_b", "join")
"""A name per step of the chain that no first writer would choose."""


def _renamed(recipe: Recipe) -> Recipe:
    steps = tuple(
        step.model_copy(update={"name": name})
        for step, name in zip(recipe.steps, _OWN_NAMES, strict=True)
    )
    return recipe.model_copy(update={"steps": steps})


def test_a_recipe_step_s_own_name_is_kept_by_both_converters(chain: Chain) -> None:
    """A name the recipe holds reaches the step list and comes back from it unchanged."""
    recipe = _renamed(chain.recipe)
    step_list = step_list_of(recipe, chain.raw)
    assert tuple(step.name for step in step_list.steps) == _OWN_NAMES
    assert tuple(step.name for step in recipe_steps_of(step_list)) == _OWN_NAMES
    assert recipe_of(step_list, recipe.roots) == recipe


def test_a_step_list_that_leaves_a_repeated_kind_unnamed_is_refused_with_its_exact_text(
    chain: Chain,
) -> None:
    """From 1-0-3 on every step of a repeated kind stores its name; the loader says so exactly."""
    kinds = [step.kind for step in chain.recipe.steps]

    def drop_names(envelope: dict[str, JsonValue]) -> None:
        body = envelope["body"]
        assert isinstance(body, dict)
        steps = body["steps"]
        assert isinstance(steps, list)
        for step in steps:
            assert isinstance(step, dict)
            step.pop("name", None)

    repeated = [number for number, kind in enumerate(kinds) if kinds.count(kind) > 1]
    problem = (
        f"the step list is invalid: steps {repeated} repeat a kind and store no name; "
        f"from {NAMES_REQUIRED_FROM} every such step is named"
    )
    with pytest.raises(ReplayArtefactError) as caught:
        load_step_list(_envelope_edit(chain, drop_names))
    assert caught.value.problem == problem
    assert caught.value.next_step == _AGAIN
    assert str(caught.value) == f"{problem}. Next step: {_AGAIN}."


_HASHES: Final = "export with raw entries that hold file hashes and writable parameters"


def test_names_from_a_list_without_file_hashes_are_refused_with_the_exact_text(
    chain: Chain,
) -> None:
    """A committed list whose raw entries hold no hash cannot lend its names."""
    unhashed = step_list_of(chain.recipe, chain.raw)
    assert all(entry.sha256 is None for entry in unhashed.raw)
    problem = (
        "the names cannot be taken from the committed list: raw entry 0 has no sha256; "
        "a node digest needs the file's hash"
    )
    with pytest.raises(ReplayArtefactError) as caught:
        step_list_of(chain.recipe, chain.raw, names_from=unhashed)
    assert caught.value.problem == problem
    assert caught.value.next_step == _HASHES
    assert str(caught.value) == f"{problem}. Next step: {_HASHES}."


def _export_named(chain: Chain, freeze: Path, names_from: ReplayStepList) -> None:
    export_replay_artefact(
        chain.lineage,
        chain.raw,
        manifest=chain.manifest,
        catalog=chain.catalog,
        data_root=chain.data_root,
        reader=read_entry,
        freeze_dir=freeze,
        names_from=names_from,
    )


def test_the_exporter_writes_the_names_of_the_committed_list(chain: Chain) -> None:
    """A rebuilt export takes every step's name from ``names_from``, not a first writer's."""
    committed = _written(chain)
    first_names = tuple(step.name for step in committed.steps)
    steps = tuple(
        step.model_copy(update={"name": name})
        for step, name in zip(committed.steps, _OWN_NAMES, strict=True)
    )
    renamed = committed.model_copy(update={"steps": steps})
    again = chain.freeze.parent / "again"
    again.mkdir()
    _export_named(chain, again, renamed)
    written = load_step_list((again / STEP_LIST_FILE).read_bytes())
    assert tuple(step.name for step in written.steps) == _OWN_NAMES
    assert first_names != _OWN_NAMES
    assert written.expected is not None
    assert written.expected == committed.expected


def test_unusable_names_from_are_refused_before_a_raw_file_is_read(chain: Chain) -> None:
    """The draft takes its names first: a list that cannot lend them stops the export unread."""
    reads: list[str] = []

    def counting(entry: RawEntry, data: bytes) -> RawSignal:
        reads.append(entry.file)
        return read_entry(entry, data)

    unhashed = step_list_of(chain.recipe, chain.raw)
    with pytest.raises(ReplayArtefactError) as caught:
        export_replay_artefact(
            chain.lineage,
            chain.raw,
            manifest=chain.manifest,
            catalog=chain.catalog,
            data_root=chain.data_root,
            reader=counting,
            freeze_dir=chain.freeze,
            names_from=unhashed,
        )
    assert caught.value.problem.startswith("the names cannot be taken from the committed list: ")
    assert caught.value.next_step == _HASHES
    assert reads == []
    assert _names(chain.freeze) == []


def _replay_with(chain: Chain, edit: Callable[[dict[str, JsonValue]], None]) -> None:
    """Replay the exported artefact after an edit that `load_step_list` accepts."""
    _export(chain)
    data = _with(chain, edit)
    load_step_list(data)
    (chain.freeze / STEP_LIST_FILE).write_bytes(data)
    replay_frozen(chain.freeze, chain.data_root, read_entry)


def _set_step(
    position: int, kind: str, parameters: dict[str, JsonValue]
) -> Callable[[dict[str, JsonValue]], None]:
    """Make an edit that gives one step another kind and changes some of its parameters.

    Returns:
        Callable[[dict[str, JsonValue]], None]: The edit of a body.
    """

    def edit(body: dict[str, JsonValue]) -> None:
        steps = body["steps"]
        assert isinstance(steps, list)
        step = steps[position]
        assert isinstance(step, dict)
        same = step["kind"] == kind
        held = step["parameters"]
        assert isinstance(held, dict)
        step["kind"] = kind
        step["parameters"] = {**held, **parameters} if same else parameters

    return edit


def _grid(start: float, step: float, max_points: int) -> dict[str, JsonValue]:
    return {
        "target": {
            "kind": "uniform",
            "start": start,
            "stop": 95.0,
            "step": step,
            "max_points": max_points,
        }
    }


def _merge_twice(body: dict[str, JsonValue]) -> None:
    steps = body["steps"]
    assert isinstance(steps, list)
    merge = steps[4]
    assert isinstance(merge, dict)
    merge["inputs"] = [
        {
            "field": "sources",
            "many": True,
            "nodes": [{"origin": "step", "index": 3}, {"origin": "step", "index": 3}],
        }
    ]


def _condition(body: dict[str, JsonValue]) -> None:
    raw = body["raw"]
    assert isinstance(raw, list)
    entry = raw[0]
    assert isinstance(entry, dict)
    entry["conditions"] = [{"name": " furnace", "value": 295.0, "unit": "K"}]


_RESTORE: Final = (
    "take the step list from an unchanged copy, and check that the packages its steps come from "
    "are installed"
)


@pytest.mark.parametrize(
    ("edit", "cause", "problem", "next_step"),
    [
        pytest.param(
            _set_step(1, "regrid", {"edge": "secretive"}),
            ValidationError,
            "a step of the step list does not run on the raw signals (ValidationError)",
            _RESTORE,
            id="a parameter value the step does not know",
        ),
        pytest.param(
            _set_step(0, "secretive", {}),
            LineageError,
            "a step of the step list does not run on the raw signals (LineageError)",
            _RESTORE,
            id="a step kind nobody provides",
        ),
        pytest.param(
            _set_step(1, "regrid", _grid(5.0, 0.5, 1)),
            GridError,
            "a step of the step list does not run on the raw signals (GridError)",
            _RESTORE,
            id="a grid over its own cap",
        ),
        pytest.param(
            _set_step(1, "regrid", _grid(-5000.0, 0.5, 1_000_000)),
            CoordinateError,
            "a step of the step list does not run on the raw signals (CoordinateError)",
            _RESTORE,
            id="a grid beyond the data",
        ),
        pytest.param(
            _merge_twice,
            PrepInputError,
            "a step of the step list does not run on the raw signals (PrepInputError)",
            _RESTORE,
            id="a merge of one signal with itself",
        ),
        pytest.param(
            _set_step(0, "despike", {"method": {"method": "robust_whittaker", "window_x": 1e300}}),
            OverflowError,
            "a step of the step list does not run on the raw signals (OverflowError)",
            _RESTORE,
            id="a window beyond the floats",
        ),
        pytest.param(
            _set_step(1, "regrid", _grid(5.0, 1e-12, 2**52)),
            MemoryError,
            "a step of the step list needs more memory than there is",
            "take the step list from an unchanged copy, or replay it on a machine with more memory",
            id="a grid beyond the memory",
        ),
        pytest.param(
            _condition,
            ConditionError,
            "the conditions of a raw entry cannot join the signal of its file",
            "take the step list from an unchanged copy, or export it again",
            id="a condition name with outer white space",
        ),
    ],
)
def test_a_step_list_that_loads_but_does_not_run_is_refused_without_its_values(
    chain: Chain,
    edit: Callable[[dict[str, JsonValue]], None],
    cause: type[Exception],
    problem: str,
    next_step: str,
) -> None:
    """The one documented type, the cause chained, and a fixed text: no value and no path."""
    with pytest.raises(ReplayArtefactError) as caught:
        _replay_with(chain, edit)
    assert isinstance(caught.value.__cause__, cause)
    assert (caught.value.problem, caught.value.next_step) == (problem, next_step)


def test_the_exporter_refuses_a_recipe_whose_step_nobody_provides(chain: Chain) -> None:
    """The replay at export runs the same steps, so it refuses with the same type."""
    first = chain.recipe.steps[0].model_copy(update={"kind": "secretive"})
    recipe = chain.recipe.model_copy(update={"steps": (first, *chain.recipe.steps[1:])})
    with pytest.raises(ReplayArtefactError, match=r"does not run .*\(LineageError\)") as caught:
        _export(chain, recipe)
    assert isinstance(caught.value.__cause__, LineageError)
    assert _names(chain.freeze) == []


def _validation_error() -> ValidationError:
    with pytest.raises(ValidationError) as caught:
        StepNode(origin="raw", index=-1)
    return caught.value


@pytest.mark.parametrize(
    "error",
    [
        _validation_error(),
        ConditionError("p", "n"),
        SchemaError("p", "n"),
        ExternalDataError("p", "n"),
        OverflowError("too large"),
        MemoryError(),
        IndexError("no such signal"),
        OSError("gone"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_an_error_of_the_callers_reader_passes_unchanged(chain: Chain, error: Exception) -> None:
    """The reader is the caller's code, so its error is the caller's, the very same object."""
    _export(chain)

    def failing(_entry: RawEntry, _data: bytes) -> RawSignal:
        raise error

    with pytest.raises(type(error)) as caught:
        replay_frozen(chain.freeze, chain.data_root, failing)
    assert caught.value is error


@pytest.mark.parametrize(
    "error",
    [TypeError("t"), KeyError("k"), IndexError("i"), AttributeError("a"), ValueError("v")],
    ids=lambda error: type(error).__name__,
)
def test_a_programming_error_in_a_step_is_not_hidden(
    chain: Chain, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """A builtin error raised directly is a defect of the code, not of the step list."""
    _export(chain)

    def broken(*_args: object) -> tuple[tuple[str, Document], ...]:
        raise error

    monkeypatch.setattr("spectrafit.project.replay_artefact.run_recipe_steps", broken)
    with pytest.raises(type(error)) as caught:
        replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert caught.value is error


def test_a_missing_raw_file_keeps_its_own_error(chain: Chain) -> None:
    _export(chain)
    (chain.data_root / chain.raw[1].file).unlink()
    with pytest.raises(ExternalDataError):
        replay_frozen(chain.freeze, chain.data_root, read_entry)
