"""Fuzz the readers of the data manifest, the target and the hash catalog.

Each reader takes untrusted bytes from a file. It returns its model or raises
`ExternalDataError`; any other exception, or a write in the temp tree, fails the test. Two
generators feed each reader: raw bytes, and a valid synthetic seed with 1 to 8 random edits
(flip, insert, delete, truncate, duplicate). The catalog reader also gets the seed gzipped.
No deadline: a deadline is flaky on a shared runner (as in `tests/conftest.py`).
"""

import gzip
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.fuzz_inputs import SEED_ROOT, isolated, seed_files, seed_id, seeds

from spectrafit.project.external_data import (
    ExternalDataError,
    ExternalFile,
    ExternalManifest,
    ExternalTarget,
    load_hash_catalog,
    load_manifest,
    load_target,
)

pytestmark = [
    pytest.mark.fuzz,
]

type _Model = ExternalManifest | ExternalTarget | dict[str, ExternalFile]

_READERS: Final[dict[str, tuple[Callable[[Path], _Model], str, str]]] = {
    "manifest": (load_manifest, "sources.toml", "external_manifest"),
    "target": (load_target, "target.toml", "external_target"),
    "catalog": (load_hash_catalog, "hashes.jsonl", "external_catalog"),
    "catalog-gz": (load_hash_catalog, "hashes.jsonl.gz", "external_catalog_gz"),
}
"""Reader to its function, the name of its file and its folder under ``tests/fuzz-seeds/``."""
_SEED_READERS: Final = {folder: reader for reader, (_, _, folder) in _READERS.items()}
_EDITS: Final = ("flip", "insert", "delete", "truncate", "duplicate")


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _valid(folder: str) -> bytes:
    """Read the seed of a reader that it accepts; the others hold what broke one.

    Returns:
        bytes: The file whose name starts with a count.
    """
    (path,) = (SEED_ROOT / folder).glob("[ot][nw][eo]-*")
    return path.read_bytes()


@isolated
def run_reader(read: Callable[[Path], object], path: Path, data: bytes) -> None:
    """Read untrusted bytes: a model or `ExternalDataError`, no write, no path in the message."""
    root = path.parent
    path.write_bytes(data)
    before = _snapshot(root)
    message = ""
    try:
        read(path)
    except ExternalDataError as error:
        message = str(error)
    assert str(root) not in message
    assert _snapshot(root) == before


def _run(reader: str, data: bytes, root: Path) -> None:
    function, name, _ = _READERS[reader]
    run_reader(function, root / name, data)


@st.composite
def mutated(draw: st.DrawFn, seed: bytes) -> bytes:
    """Edit a valid file at 1 to 8 places.

    Returns:
        bytes: The edited file.
    """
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


@pytest.mark.parametrize("reader", sorted(_READERS))
def test_seed_is_valid(reader: str, tmp_path: Path) -> None:
    function, name, folder = _READERS[reader]
    path = tmp_path / name
    path.write_bytes(_valid(folder))
    isolated(function)(path)


@pytest.mark.parametrize("path", seed_files(*_SEED_READERS), ids=seed_id)
def test_seed_replays_in_poe_fuzz(path: Path, tmp_path: Path) -> None:
    _run(_SEED_READERS[path.parent.name], path.read_bytes(), tmp_path)


@pytest.mark.parametrize("reader", sorted(_READERS))
@given(data=st.binary(max_size=2048))
@settings(deadline=None)
def test_raw_bytes(reader: str, data: bytes, tmp_path_factory: pytest.TempPathFactory) -> None:
    _run(reader, data, tmp_path_factory.mktemp("fuzz"))


@pytest.mark.parametrize("reader", sorted(_READERS))
@given(data=st.data())
@settings(deadline=None)
def test_mutated_seed(
    reader: str, data: st.DataObject, tmp_path_factory: pytest.TempPathFactory
) -> None:
    seed = data.draw(st.sampled_from(seeds(_READERS[reader][2])))
    edited = data.draw(mutated(seed))
    _run(reader, edited, tmp_path_factory.mktemp("fuzz"))


@pytest.mark.parametrize("reader", ["catalog-gz"])
@given(data=st.data())
@settings(deadline=None)
def test_mutated_gzip_content(
    reader: str, data: st.DataObject, tmp_path_factory: pytest.TempPathFactory
) -> None:
    edited = data.draw(mutated(_valid("external_catalog")))
    _run(reader, gzip.compress(edited, mtime=0), tmp_path_factory.mktemp("fuzz"))
