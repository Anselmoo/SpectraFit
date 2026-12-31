"""Golden fixtures of every registered project document type.

Each fixture is the exact canonical envelope, frozen when its type was introduced. A change
that makes one fail either breaks a contract or needs a MODEL bump. After a MODEL
bump the fixture stays as it is, under its old id: it must still read through the migration, and
what it migrates to is frozen in ``golden/project_migrated`` (`ModelledResult`
2-0-0), under the version of the code.
"""

from pathlib import Path

import pytest

from spectrafit.modules.rixs_map import Normalise, normalise_map
from spectrafit.project import registry as registry_module
from spectrafit.project.hashing import content_hash, content_hash_of_body, recorded_plan_hash
from spectrafit.project.maps import SignalMap
from spectrafit.project.metadata import MAP_DEFINITION
from spectrafit.project.registry import REGISTRY
from spectrafit.schema import SchemaVer, dump_envelope, parse_json, read_stored

GOLDEN = Path(__file__).parent / "golden" / "project"
MIGRATED = Path(__file__).parent / "golden" / "project_migrated"
# What a step made of a fixture above: one more document of a type that has two origins.
DERIVED = Path(__file__).parent / "golden" / "project_derived"
DERIVED_MAP_ID = "sha256:0ba19546c39e927457416d8ecdf0a8067a0aff0d7535e084292c78d10aa351c3"
DERIVED_EPOCH = 6  # the numerics epoch the derived map was made under

# The ids of the migrated fixtures when they are written again, at the MODEL of the code.
MIGRATED_IDS = {
    "modelled_result": "sha256:b57587852c41325da0afec95e95db834feb3869d0e31e54d91b679095e1209a6",
}

# The chain L0 -> L3, frozen: a changed id means a changed hash definition or fixture.
GOLDEN_IDS = {
    "raw_signal": "sha256:d9c956f28990dec9367e91fc79b998a5ceddd2826e7d9694888fb22f78b314ac",
    "prepared_signal": "sha256:e48e4eedda03f375b75495627f5daa667e61d069ce1f540d6badf88a349c0bc7",
    "modelled_result": "sha256:f58486f3d163b667a6c8ba6704da125804eeef6ce17fb5a4d27c7f2ccb2b9909",
    "derived_table": "sha256:b8cfafe2c3d1fdc08be6ba39882b75587d59bc6a428f6a12cf734245772c9791",
    # The log documents anchor to the chain above; their datetimes pin the serialisation
    # (Z, +01:00 with microseconds, -05:30), which is part of every log id.
    "annotation": "sha256:1c4f47027d6d730f571077984e3e432dd9a81e26b9f1bfaf31ce477f1b6686f3",
    "retraction": "sha256:9e63f8172a35a2fcc53da176a483af07b463e9fa6fddde8b208ace9f1aaf816b",
    # The replay step list names its inputs by position, so it anchors to no document.
    "replay_step_list": "sha256:36e3b8da355ab458c68a2b55e6f460eaef3b96c47dba7318f3d2465b863cf379",
    # A map read from a file anchors to no document.
    "signal_map": "sha256:d1e9053179ac8f8d4dfecf60b984e6e806cb586cba928fd82710cd774acdbe80",
}
PREDECESSOR = {
    "prepared_signal": "raw_signal",
    "modelled_result": "prepared_signal",
    "derived_table": "modelled_result",
}
LOG_ANCHORS = {
    "annotation": ("target", "raw_signal"),
    "retraction": ("entry", "annotation"),
}


def _golden_files() -> list[Path]:
    return sorted(GOLDEN.glob("*.json"))


def test_every_registered_type_has_golden() -> None:
    registered = {model.DOC_TYPE for model in REGISTRY.types()}
    assert registered
    assert registered == {path.stem for path in _golden_files()}


@pytest.mark.parametrize("path", _golden_files(), ids=lambda path: path.stem)
def test_golden_round_trip(path: Path) -> None:
    raw = path.read_bytes()
    assert not raw.endswith(b"\n")
    envelope = parse_json(raw)
    assert isinstance(envelope, dict)
    doc_type = envelope["doc_type"]
    body = envelope["body"]
    assert isinstance(doc_type, str)
    assert isinstance(body, dict)
    model = REGISTRY.model_for(doc_type)
    written = SchemaVer.parse(str(envelope["schema_version"])).model
    content_id = content_hash_of_body(doc_type, written, body)
    stored = read_stored(model, raw, REGISTRY, content_id)
    assert stored.extensions == {}
    assert stored.content_id == content_id == GOLDEN_IDS[doc_type]
    assert stored.migrated == (doc_type in MIGRATED_IDS)
    assert content_hash(stored.document) == MIGRATED_IDS.get(doc_type, content_id)
    if doc_type in PREDECESSOR:
        assert body["parents"] == [GOLDEN_IDS[PREDECESSOR[doc_type]]]
    if doc_type in LOG_ANCHORS:
        field, anchor = LOG_ANCHORS[doc_type]
        assert body[field] == GOLDEN_IDS[anchor]
    if stored.migrated:
        assert dump_envelope(stored.document) == (MIGRATED / path.name).read_bytes()
    else:
        again = dump_envelope(stored.document, stored.extensions, stored.stored_version, REGISTRY)
        assert again == raw


def test_log_golden_datetimes_keep_their_offsets() -> None:
    expected = {
        "annotation": b'"created":"2026-11-09T10:00:00Z"',
        "retraction": b'"created":"2026-11-09T10:10:00-05:30"',
    }
    for doc_type, fragment in expected.items():
        assert fragment in (GOLDEN / f"{doc_type}.json").read_bytes()


def test_derived_rows_point_at_the_modelled_result() -> None:
    envelope = parse_json((GOLDEN / "derived_table.json").read_bytes())
    assert isinstance(envelope, dict)
    body = envelope["body"]
    assert isinstance(body, dict)
    rows = body["rows"]
    assert isinstance(rows, list)
    for row in rows:
        assert isinstance(row, dict)
        assert row["provenance"] == GOLDEN_IDS["modelled_result"]


def test_raw_signal_golden_holds_whole_valued_axis_as_integers() -> None:
    raw = (GOLDEN / "raw_signal.json").read_bytes()
    assert b"7000," in raw


def test_build_returns_a_fresh_registry_of_every_project_type() -> None:
    # REGISTRY is built at import time, before mutmut can switch a mutant, so
    # calling the builder again is the only way a test can see what it does.
    built = registry_module._build()  # noqa: SLF001
    assert built is not REGISTRY
    assert built.types() == REGISTRY.types()
    assert {model.DOC_TYPE for model in built.types()} == set(GOLDEN_IDS)


def test_a_derived_map_keeps_its_bytes_and_says_how_it_was_made() -> None:
    """The normalisation of the fixture that was read; its definition gives the frozen digest."""
    raw = (DERIVED / "signal_map.json").read_bytes()
    parent = (GOLDEN / "signal_map.json").read_bytes()
    source = read_stored(SignalMap, parent, REGISTRY, GOLDEN_IDS["signal_map"]).document
    stored = read_stored(SignalMap, raw, REGISTRY, DERIVED_MAP_ID)
    made = stored.document
    assert (stored.extensions, stored.migrated) == ({}, False)
    assert dump_envelope(made) == raw
    assert made.parents == (GOLDEN_IDS["signal_map"],)
    item = made.metadata.get(MAP_DEFINITION)
    assert item is not None
    assert isinstance(item.value, str)
    assert item.value == '{"divisor":"max","window":{"half_width":120,"kind":"elastic"}}'
    assert made.operation is not None
    digest = recorded_plan_hash(made.operation.name, item.value, DERIVED_EPOCH)
    assert digest == made.operation.digest
    again = normalise_map(source, Normalise.model_validate_json(item.value)).map
    assert again.plane().tobytes() == made.plane().tobytes()
