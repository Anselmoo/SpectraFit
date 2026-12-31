"""A root with read-time conditions replays from the step list.

A condition known at read time joins a raw signal through `with_conditions` before it is
stored, so it is part of the root's content id. The raw entry of the step list carries those
conditions, and a replay joins them again after the reader, so the root re-reads to its id and
the frozen result replays. Without them in the entry the export is refused. An entry
stores its conditions only when it has some: absent is the one stored form of none, and the node
digest of an entry without conditions is unchanged.
"""

import hashlib
from pathlib import Path
from typing import Final

import pytest
from pydantic import JsonValue, ValidationError
from tests.replay_chain import Chain, build_chain, read_entry

from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import NUMERICS_EPOCH, content_hash
from spectrafit.project.replay_artefact import (
    STEP_LIST_FILE,
    ReplayArtefactError,
    ReplaySame,
    export_replay_artefact,
    load_step_list,
    replay_frozen,
)
from spectrafit.project.step_list import (
    RawEntry,
    ReplayStepList,
    StepBinding,
    StepEntry,
    StepNode,
    node_digests,
)
from spectrafit.schema import canonical_json

TEMPERATURE: Final = Condition(name="temperature", value=295.0, sigma=0.5, unit="K")


def _export(chain: Chain, raw: tuple[RawEntry, ...]) -> None:
    export_replay_artefact(
        chain.lineage,
        raw,
        manifest=chain.manifest,
        catalog=chain.catalog,
        data_root=chain.data_root,
        reader=read_entry,
        freeze_dir=chain.freeze,
    )


def test_a_root_with_read_time_conditions_replays_to_its_id(tmp_path: Path) -> None:
    chain = build_chain(tmp_path, conditions=(TEMPERATURE,))
    _export(chain, chain.raw)
    written = load_step_list((chain.freeze / STEP_LIST_FILE).read_bytes())
    assert [entry.conditions for entry in written.raw] == [(TEMPERATURE,), (TEMPERATURE,)]
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplaySame)
    assert tuple(content_hash(doc) for doc in verdict.documents) == chain.output_ids


def test_a_root_with_conditions_its_entry_lacks_is_refused(tmp_path: Path) -> None:
    chain = build_chain(tmp_path, conditions=(TEMPERATURE,))
    bare = tuple(
        RawEntry(
            file=entry.file,
            source_path=entry.source_path,
            reader=entry.reader,
            options=entry.options,
            signal=entry.signal,
        )
        for entry in chain.raw
    )
    with pytest.raises(ReplayArtefactError, match="does not re-read"):
        _export(chain, bare)


def _entry(*conditions: Condition) -> RawEntry:
    entry = RawEntry(
        file="scans/a.dat",
        source_path="raw/a.dat",
        reader="columns",
        options={},
        signal=0,
        sha256="ab" * 32,
    )
    return entry.model_copy(update={"conditions": conditions}) if conditions else entry


def test_an_entry_stores_its_conditions_only_when_it_has_some() -> None:
    assert "conditions" not in _entry().model_dump(exclude_defaults=True)
    assert _entry(TEMPERATURE).model_dump(mode="json", exclude_defaults=True)["conditions"] == [
        {"name": "temperature", "value": 295.0, "sigma": 0.5, "unit": "K"}
    ]
    with pytest.raises(ValidationError, match="absent is the one stored form of none"):
        RawEntry(file="a", source_path="a", reader="columns", options={}, signal=0, conditions=())
    with pytest.raises(ValidationError, match="duplicate condition names"):
        RawEntry(
            file="a",
            source_path="a",
            reader="columns",
            options={},
            signal=0,
            conditions=(TEMPERATURE, TEMPERATURE),
        )


def _digest(entry: RawEntry) -> str:
    binding = StepBinding(field="source", many=False, nodes=(StepNode(origin="raw", index=0),))
    step = StepEntry(kind="smooth", parameters={}, inputs=(binding,))
    (digest,) = node_digests(ReplayStepList(epoch=NUMERICS_EPOCH, raw=(entry,), steps=(step,)))
    return digest


def _documented_digest(entry: RawEntry) -> str:
    """The step digest by the preimage `node_digests` documents, for an entry without conditions.

    Returns:
        str: 64 lowercase hex digits.
    """
    raw: dict[str, JsonValue] = {
        "sha256": entry.sha256,
        "source_path": entry.source_path,
        "reader": entry.reader,
        "options": entry.options,
        "signal": entry.signal,
    }
    producer = hashlib.sha256(b"spectrafit/node/raw/v1\n" + canonical_json(raw)).hexdigest()
    step: dict[str, JsonValue] = {
        "epoch": NUMERICS_EPOCH,
        "kind": "smooth",
        "parameters": {},
        "inputs": [{"field": "source", "many": False, "producers": [producer]}],
    }
    return hashlib.sha256(b"spectrafit/node/v1\n" + canonical_json(step)).hexdigest()


def test_conditions_enter_the_node_digest_and_none_keep_it() -> None:
    bare = _digest(_entry())
    assert bare == _documented_digest(_entry())
    assert _digest(_entry(TEMPERATURE)) != bare
    warmer = TEMPERATURE.model_copy(update={"value": 300.0})
    assert _digest(_entry(warmer)) != _digest(_entry(TEMPERATURE))
