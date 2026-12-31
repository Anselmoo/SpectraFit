"""Fuzz the files of a snapshot and the index file of a project.

Whatever the files hold, a snapshot reads as what it was taken as or is refused with a
`SpectraFitError`, and a search gives the same documents as without an index file. The seed under
``tests/fuzz-seeds/snapshot`` holds the text of the five files of one snapshot by name, the one
under ``tests/fuzz-seeds/document_index`` an index file of a project with one object.
"""

import contextlib
import importlib.metadata
import json
import tempfile
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import TypeAdapter
from tests.fuzz_inputs import isolated, seed_files, seed_id, unchanged

import spectrafit as sf
from spectrafit.errors import SpectraFitError
from spectrafit.project.document_index import find_documents, record_of
from spectrafit.project.registry import REGISTRY
from spectrafit.project.session import init_project, open_project
from spectrafit.project.snapshots import (
    SnapshotError,
    TakeSnapshot,
    check_snapshot,
    read_snapshot,
)
from spectrafit.project.tiers import RawSignal
from spectrafit.schema import read_stored
from spectrafit.steps.paths import PathPolicy

fuzz = pytest.mark.fuzz

SEEDS: Final = Path(__file__).parent / "fuzz-seeds"


def _files_of(data: bytes) -> dict[str, bytes]:
    """Return the files of a kept snapshot seed, their texts by name."""
    texts = TypeAdapter(dict[str, str]).validate_json(data)
    return {name: text.encode() for name, text in texts.items()}


TAKEN: Final = _files_of((SEEDS / "snapshot" / "taken.json").read_bytes())
INDEX: Final = (SEEDS / "document_index" / "one-object.json").read_bytes()
OBJECT: Final = (SEEDS / "object_store" / "raw-signal-object.json").read_bytes().rstrip(b"\n")


@isolated
def check_file(name: str, data: bytes) -> None:
    """Read the seed snapshot with other bytes in one of its files.

    Args:
        name (str): The file.
        data (bytes): Its bytes.
    """
    if data == TAKEN[name]:
        return
    with pytest.raises(SpectraFitError):
        check_snapshot({**TAKEN, name: data})


@cache
def _taken_project() -> Mapping[str, bytes]:
    """Make a project that took the snapshot ``s`` of one document.

    Returns:
        Mapping[str, bytes]: Every file of it by its path in the project.
    """
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        init_project(root)
        session = open_project(root, policy=PathPolicy.STRICT)
        document = read_stored(RawSignal, OBJECT, REGISTRY, "sha256:" + "0" * 64).document
        (root / "uv.lock").write_text(
            'version = 1\n\n[[package]]\nname = "spectrafit-core"\n'
            f'version = "{importlib.metadata.version("spectrafit-core")}"\n',
            encoding="utf-8",
        )
        sf.snapshot(name="s", revisions=(session.store.put(document),), project=session)
        return {
            path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*")
            if path.is_file()
        }


@isolated
def check_taken(name: str, data: bytes) -> None:
    """Read a snapshot of a project back with other bytes in one of its files.

    Args:
        name (str): The file.
        data (bytes): Its bytes.
    """
    with tempfile.TemporaryDirectory() as folder:
        for relative, content in _taken_project().items():
            (Path(folder) / relative).parent.mkdir(parents=True, exist_ok=True)
            (Path(folder) / relative).write_bytes(content)
        path = Path(folder) / "verification" / "snapshots" / "s" / name
        kept = path.read_bytes()
        path.write_bytes(data)
        session = open_project(Path(folder), policy=PathPolicy.STRICT)
        with unchanged(Path(folder)):
            if data == kept:
                assert read_snapshot(session, "s").manifest.name == "s"
                return
            with pytest.raises(SnapshotError):
                read_snapshot(session, "s")


@isolated
def check_read_back(name: str, data: bytes) -> None:
    """Check the written files of a snapshot, one of which holds other bytes.

    Args:
        name (str): The file.
        data (bytes): Its bytes.
    """
    with tempfile.TemporaryDirectory() as folder:
        for file, content in {**TAKEN, name: data}.items():
            (Path(folder) / file).write_bytes(content)
        paths = tuple(Path(folder) / file for file in TAKEN)
        step = TakeSnapshot(name="s", revisions=("sha256:" + "0" * 64,))
        with unchanged(Path(folder)):
            if data == TAKEN[name]:
                step.check_written(paths)
                return
            with pytest.raises(SnapshotError):
                step.check_written(paths)


@isolated
def check_index(data: bytes) -> None:
    """Search an empty project whose index file holds any bytes.

    Args:
        data (bytes): The index file.
    """
    with tempfile.TemporaryDirectory() as folder:
        init_project(Path(folder))
        session = open_project(Path(folder), policy=PathPolicy.STRICT)
        (Path(folder) / ".spectrafit" / "cache" / "index.json").write_bytes(data)
        with unchanged(Path(folder)):
            found = find_documents(session)
    assert (found.documents, found.unreadable) == ((), ())


@isolated
def check_record(data: bytes) -> None:
    """Read the record of a document of any bytes.

    Args:
        data (bytes): The envelope.
    """
    with contextlib.suppress(SpectraFitError):
        record_of("sha256:" + "0" * 64, data)


def _edited(draw: st.DataObject, seed: bytes) -> bytes:
    data = bytearray(seed)
    for _ in range(draw.draw(st.integers(1, 8))):
        start = draw.draw(st.integers(0, len(data)))
        end = draw.draw(st.integers(start, min(len(data), start + 8)))
        data[start:end] = draw.draw(st.binary(max_size=8))
    return bytes(data)


@fuzz
@given(name=st.sampled_from(sorted(TAKEN)), data=st.binary(max_size=400))
@settings(deadline=None)
def test_raw_bytes(name: str, data: bytes) -> None:
    check_file(name, data)
    check_read_back(name, data)
    check_taken(name, data)
    check_index(data)
    check_record(data)


@fuzz
@given(name=st.sampled_from(sorted(TAKEN)), draw=st.data())
@settings(deadline=None)
def test_edits(name: str, draw: st.DataObject) -> None:
    changed = _edited(draw, TAKEN[name])
    check_file(name, changed)
    check_read_back(name, changed)
    check_taken(name, changed)
    check_index(_edited(draw, INDEX))
    check_record(_edited(draw, OBJECT))


def _replay_snapshot(data: bytes) -> None:
    for name, file in _files_of(data).items():
        check_file(name, file)
        check_read_back(name, file)
        check_taken(name, file)


_REPLAY: Final = {
    "snapshot": _replay_snapshot,
    "document_index": check_index,
    "object_store": lambda data: check_record(data.rstrip(b"\n")),
}
"""Seed folder to the check that reads such a file."""


@fuzz
@pytest.mark.parametrize("path", seed_files(*_REPLAY), ids=seed_id)
def test_seed_replays_in_poe_fuzz(path: Path) -> None:
    _REPLAY[path.parent.name](path.read_bytes())


def test_the_seeds_are_read() -> None:
    snapshot, frozen = check_snapshot(TAKEN)
    (revision,) = snapshot.manifest.revisions
    assert list(frozen) == [revision.content_id]
    (entry,) = json.loads(INDEX)["entries"]
    assert entry["record"]["doc_type"] == "raw_signal"
