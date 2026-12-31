"""Write-once content-addressed object store: layout, verification, durability, races.

The last part holds the memos of `tests.canonical_memo` that stand in for library functions against
those functions: the one of large stored signals, with the size from which it remembers lowered,
and the one of the noise-free parts of a fit. They change no byte and no number and hide no fault.
"""

import errno
import json
import math
import os
import re
import stat
import sys
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import spectrafit_core
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, Field, JsonValue, ValidationError
from tests import canonical_memo
from tests.canonical_memo import (
    Contents,
    Kept,
    Rechecked,
    copied,
    own_copy,
    remember_fit_parts,
    remember_stored_signals,
    same_signal,
)
from tests.prep_signals import prepared, raw

from spectrafit.fitting import _core, run
from spectrafit.fitting.run import fit_signal
from spectrafit.fitting.types import FitData, FitError
from spectrafit.model import components, mossbauer
from spectrafit.model.components import (
    AreaRatioTie,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LorentzianPeak,
    OffsetTie,
    ParameterSpec,
)
from spectrafit.model.mossbauer import Doublet, MossbauerModel, Sextet
from spectrafit.modules import mossbauer_sites
from spectrafit.modules.mossbauer_sites import fit_alpha_iron, read_sites
from spectrafit.project import REGISTRY, RawSignal, SourceFile, content_hash
from spectrafit.project import store as store_module
from spectrafit.project.hashing import content_hash_of_body
from spectrafit.project.store import ObjectStore, StoreError
from spectrafit.schema import (
    Document,
    Migration,
    MigrationChain,
    MigrationStep,
    Registry,
    SchemaError,
    SchemaVer,
    Stored,
    dump_envelope,
    io,
)

SOURCE = SourceFile(path="raw/a.dat", sha256="sha256:" + "11" * 32)
UNKNOWN_ID = "sha256:" + "ab" * 32


def _signal(value: float = 0.5) -> RawSignal:
    return RawSignal(
        axis=[1.0, 2.0, 3.0],
        values=[0.1, 0.25, value],
        axis_unit="eV",
        value_unit="a.u.",
        source=SOURCE,
    )


def _path(store: ObjectStore, content_id: str) -> Path:
    digest = content_id.removeprefix("sha256:")
    return store.root / "objects" / digest[:2] / f"{digest}.json"


def _files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file())


# ---------------------------------------------------------------- put and get


def test_put_then_get_returns_equal_document_and_same_id(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    signal = _signal()
    content_id = store.put(signal)
    assert content_id == content_hash(signal)
    stored = store.get(RawSignal, content_id, REGISTRY)
    assert stored.document == signal
    assert stored.content_id == content_id
    assert stored.extensions == {}
    assert store.contains(content_id)


def test_layout_is_objects_first_two_hex_full_digest(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path / "project")
    signal = _signal()
    content_id = store.put(signal)
    digest = content_id.removeprefix("sha256:")
    path = tmp_path / "project" / "objects" / digest[:2] / f"{digest}.json"
    assert _files(tmp_path / "project") == [path]
    assert path.read_bytes() == dump_envelope(signal)


def test_putting_twice_writes_once(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    content_id = store.put(_signal())
    path = _path(store, content_id)
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    assert store.put(_signal()) == content_id
    assert path.stat().st_mtime_ns == 1_000_000_000


def test_no_temp_files_remain_after_put(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    store.put(_signal())
    store.put(_signal(0.75))
    store.put(_signal())
    assert all(path.name.endswith(".json") for path in _files(tmp_path))
    assert len(_files(tmp_path)) == 2


def test_put_refuses_divergent_existing_file(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    content_id = store.put(_signal())
    path = _path(store, content_id)
    path.write_bytes(path.read_bytes() + b" ")
    divergent = path.read_bytes()
    with pytest.raises(StoreError, match=content_id):
        store.put(_signal())
    assert path.read_bytes() == divergent
    assert len(_files(tmp_path)) == 1


def test_contains_is_false_for_unknown_id(tmp_path: Path) -> None:
    assert not ObjectStore(root=tmp_path).contains(UNKNOWN_ID)


def test_store_is_frozen(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    with pytest.raises(ValidationError, match="frozen"):
        store.root = tmp_path / "other"  # type: ignore[misc]  # ty: ignore[invalid-assignment]


# ---------------------------------------------------------------- get verifies the bytes


def test_get_of_unknown_id_names_the_id(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match=UNKNOWN_ID):
        ObjectStore(root=tmp_path).get(RawSignal, UNKNOWN_ID, REGISTRY)


def test_flipped_byte_in_a_stored_file_is_detected(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    content_id = store.put(_signal())
    path = _path(store, content_id)
    data = bytearray(path.read_bytes())
    index = data.index(b"0.25")  # still valid JSON after the flip, only another value
    data[index + 2] = ord("6")
    path.write_bytes(bytes(data))
    with pytest.raises(StoreError, match=content_id):
        store.get(RawSignal, content_id, REGISTRY)


def test_file_under_the_wrong_name_is_detected(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    first = store.put(_signal())
    other = "sha256:" + "cd" * 32
    target = _path(store, other)
    target.parent.mkdir(parents=True)
    target.write_bytes(_path(store, first).read_bytes())
    with pytest.raises(StoreError, match=other):
        store.get(RawSignal, other, REGISTRY)


@pytest.mark.parametrize(
    "raw",
    [
        b"not json",
        b"[" * 100_000,
        b"[1, 2]",
        b'{"doc_type": "raw_signal"}',
        b'{"doc_type": "raw_signal", "schema_version": "1-0-0", "body": 3}',
        b'{"doc_type": "raw_signal", "schema_version": "1-0-0", "body": {}, "extra": 1}',
        b'{"body":{},"doc_type":"raw_signal","schema_version":"one"}',
        b'{"doc_type": "raw_signal", "schema_version": "1-0-0", "body": {"a": 1e999}}',
    ],
    ids=[
        "not-json",
        "deeply-nested",
        "not-object",
        "missing-keys",
        "body-not-object",
        "extra-key",
        "bad-version",
        "non-finite",
    ],
)
def test_malformed_store_file_is_a_store_error_with_cause(tmp_path: Path, raw: bytes) -> None:
    store = ObjectStore(root=tmp_path)
    path = _path(store, UNKNOWN_ID)
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    with pytest.raises(StoreError, match=UNKNOWN_ID) as caught:
        store.get(RawSignal, UNKNOWN_ID, REGISTRY)
    assert caught.value.__cause__ is not None


def test_unreadable_store_file_is_a_store_error(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    path = _path(store, UNKNOWN_ID)
    path.mkdir(parents=True)  # a directory where the file should be
    with pytest.raises(StoreError, match=UNKNOWN_ID) as caught:
        store.get(RawSignal, UNKNOWN_ID, REGISTRY)
    assert isinstance(caught.value.__cause__, OSError)


def test_valid_object_of_another_type_is_a_schema_error_after_verification(
    tmp_path: Path,
) -> None:
    from spectrafit.project import PreparedSignal  # noqa: PLC0415  # only this test needs it

    store = ObjectStore(root=tmp_path)
    content_id = store.put(_signal())
    with pytest.raises(SchemaError, match="doc_type"):
        store.get(PreparedSignal, content_id, REGISTRY)


# ---------------------------------------------------------------- previous MODEL


class _ThingV1(Document):
    DOC_TYPE: ClassVar[str] = "thing"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-0")

    centre: float


class _ThingV2(Document):
    DOC_TYPE: ClassVar[str] = "thing"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("2-0-0")

    center: float


def _rename(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    renamed = dict(body)
    renamed["center"] = renamed.pop("centre")
    return renamed


_V1_TO_V2 = MigrationChain(
    start=_ThingV1.SCHEMA_VERSION,
    steps=(
        MigrationStep(
            source=_ThingV1.SCHEMA_VERSION, target=_ThingV2.SCHEMA_VERSION, migrate=_rename
        ),
    ),
)


def test_get_verifies_the_stored_model_then_migrates(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    v1 = _ThingV1(centre=1.5)
    old_id = store.put(v1)
    registry = Registry()
    registry.register(_ThingV2, chain=_V1_TO_V2)
    stored = store.get(_ThingV2, old_id, registry)
    assert stored.document.center == 1.5
    assert stored.content_id == old_id  # not re-hashed after the migration
    assert stored.content_id == content_hash_of_body("thing", 1, {"centre": 1.5})
    assert stored.content_id != content_hash(stored.document)


def test_get_of_previous_model_with_a_flipped_value_is_detected(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    old_id = store.put(_ThingV1(centre=1.5))
    path = _path(store, old_id)
    path.write_bytes(path.read_bytes().replace(b"1.5", b"2.5"))
    registry = Registry()
    registry.register(_ThingV2, chain=_V1_TO_V2)
    with pytest.raises(StoreError, match=old_id):
        store.get(_ThingV2, old_id, registry)


class _Line(Document):
    """A line at code version 1-0-0."""

    DOC_TYPE: ClassVar[str] = "line"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-0")

    centre: float


class _LineAdded(Document):
    """The line at code version 1-0-1, which added `label`."""

    DOC_TYPE: ClassVar[str] = "line"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-1")

    centre: float
    label: str = ""


class _LineRevised(Document):
    """The line at code version 1-1-0."""

    DOC_TYPE: ClassVar[str] = "line"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-1-0")

    centre: float
    label: str = ""


def _unchanged(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return body


def _label_written_out(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {**body, "label": ""}


def _labelled(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {**body, "label": "migrated"}


def _doubled(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    centre = body["centre"]
    assert isinstance(centre, int | float)
    return {**body, "centre": 2.0 * centre}


def _refusing(_body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    message = "no way forward"
    raise ValueError(message)


def _line_registry(model: type[Document], migrate: Migration | None = None) -> Registry:
    """Register one line type, with a single step from 1-0-0 to its version if one is given.

    Returns:
        Registry: A registry holding only ``model``.
    """
    registry = Registry()
    start = _Line.SCHEMA_VERSION
    chain = None
    if migrate is not None:
        step = MigrationStep(source=start, target=model.SCHEMA_VERSION, migrate=migrate)
        chain = MigrationChain(start=start, steps=(step,))
    registry.register(model, chain=chain)
    return registry


@pytest.mark.parametrize(
    "migrate",
    [None, _unchanged, _label_written_out],
    ids=["no-chain", "identity-step", "step-writes-the-default-out"],
)
def test_put_again_over_an_older_version_keeps_the_file_and_both_read_back(
    tmp_path: Path, migrate: Migration | None
) -> None:
    store = ObjectStore(root=tmp_path)
    old, new = _Line(centre=1.5), _LineAdded(centre=1.5)
    old_registry, new_registry = _line_registry(_Line), _line_registry(_LineAdded, migrate)
    old_id = store.put(old, old_registry)
    path = _path(store, old_id)
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))

    assert store.put(new, new_registry) == old_id

    written = b'{"body":{"centre":1.5},"doc_type":"line","schema_version":"1-0-0"}'
    assert path.read_bytes() == written
    assert path.stat().st_mtime_ns == 1_000_000_000
    assert _files(tmp_path) == [path]
    read_by_old = store.get(_Line, old_id, old_registry)
    read_by_new = store.get(_LineAdded, old_id, new_registry)
    assert read_by_old.document == old
    assert read_by_new.document == new
    assert read_by_old.content_id == read_by_new.content_id == old_id
    assert str(read_by_new.stored_version) == "1-0-0"


def test_put_by_older_code_over_a_newer_addition_keeps_the_file(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    new_registry = _line_registry(_LineAdded, _unchanged)
    content_id = store.put(_LineAdded(centre=1.5), new_registry)
    before = _path(store, content_id).read_bytes()
    assert b'"1-0-1"' in before
    assert store.put(_Line(centre=1.5), _line_registry(_Line)) == content_id
    assert _path(store, content_id).read_bytes() == before
    assert store.get(_LineAdded, content_id, new_registry).document == _LineAdded(centre=1.5)


@pytest.mark.parametrize(
    ("model", "migrate", "version"),
    [(_LineAdded, _labelled, "1-0-1"), (_LineRevised, _doubled, "1-1-0")],
    ids=["addition-fills-a-field", "revision-changes-a-value"],
)
def test_put_over_an_older_version_that_would_migrate_to_another_document_is_refused(
    tmp_path: Path, model: type[_LineAdded | _LineRevised], migrate: Migration, version: str
) -> None:
    store = ObjectStore(root=tmp_path)
    content_id = store.put(_Line(centre=1.5), _line_registry(_Line))
    path = _path(store, content_id)
    before = path.read_bytes()
    with pytest.raises(StoreError) as caught:
        store.put(model(centre=1.5), _line_registry(model, migrate))
    assert str(caught.value) == (
        f"object {content_id} is stored as line 1-0-0, and migrating it to {version} gives "
        "another document than the one to store. Next step: store this document in a new "
        "project, and report that line needs a new MODEL."
    )
    assert path.read_bytes() == before
    assert _files(tmp_path) == [path]


@pytest.mark.parametrize(
    ("stored", "registry", "doc", "next_step"),
    [
        (
            _Line(centre=1.5),
            _line_registry(_LineAdded, _refusing),
            _LineAdded(centre=1.5),
            "fix the registered migration",
        ),
        (
            _LineRevised(centre=1.5),
            _line_registry(_LineAdded, _unchanged),
            _LineAdded(centre=1.5),
            "open it with the SpectraFit version that wrote it",
        ),
        (
            _Line(centre=1.5),
            Registry(),
            _LineAdded(centre=1.5),
            "register the model",
        ),
    ],
    ids=["older-version-step-fails", "newer-revision", "type-not-registered"],
)
def test_put_over_a_version_this_code_cannot_read_is_refused_with_both_versions(
    tmp_path: Path, stored: Document, registry: Registry, doc: Document, next_step: str
) -> None:
    store = ObjectStore(root=tmp_path)
    content_id = store.put(stored)
    before = _path(store, content_id).read_bytes()
    with pytest.raises(StoreError) as caught:
        store.put(doc, registry)
    assert caught.value.problem.startswith(
        f"object {content_id} is stored as line {stored.SCHEMA_VERSION} and cannot be read "
        f"at {doc.SCHEMA_VERSION}: "
    )
    assert caught.value.next_step.startswith(next_step)
    assert isinstance(caught.value.__cause__, SchemaError)
    assert _path(store, content_id).read_bytes() == before


def test_put_over_a_damaged_older_version_is_refused_as_damage(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    content_id = store.put(_Line(centre=1.5))
    path = _path(store, content_id)
    damaged = path.read_bytes().replace(b"1.5", b"2.5")
    path.write_bytes(damaged)
    with pytest.raises(StoreError, match="already exists with different bytes"):
        store.put(_LineAdded(centre=1.5), _line_registry(_LineAdded, _unchanged))
    assert path.read_bytes() == damaged


def test_put_without_a_registry_uses_the_project_types_over_an_older_version(
    tmp_path: Path,
) -> None:
    store = ObjectStore(root=tmp_path)
    content_id = store.put(_signal())
    path = _path(store, content_id)
    current = f'"schema_version":"{RawSignal.SCHEMA_VERSION}"'.encode()
    older = path.read_bytes().replace(current, b'"schema_version":"1-0-0"')
    assert older != path.read_bytes()
    path.write_bytes(older)
    assert store.put(_signal()) == content_id
    assert path.read_bytes() == older
    assert store.get(RawSignal, content_id, REGISTRY).document == _signal()


@settings(deadline=None)
@given(
    first=st.floats(-1e6, 1e6, allow_subnormal=False),
    second=st.one_of(st.none(), st.floats(-1e6, 1e6, allow_subnormal=False)),
    doubles=st.booleans(),
)
def test_put_succeeds_over_an_older_version_only_if_the_document_reads_back(
    tmp_path_factory: pytest.TempPathFactory, first: float, second: float | None, *, doubles: bool
) -> None:
    """Either put stores a document that `get` returns, or it refuses and changes nothing.

    The expectation is arithmetic: two bodies share an id exactly if their centres are equal,
    and then the doubling step gives the same document exactly for a centre of 0.
    No deadline: every example waits for the disk to flush its files.
    """
    store = ObjectStore(root=tmp_path_factory.mktemp("versions"))
    centre = first if second is None else second
    registry = _line_registry(_LineRevised, _doubled if doubles else _unchanged)
    old_id = store.put(_Line(centre=first))
    before = _path(store, old_id).read_bytes()
    new = _LineRevised(centre=centre)
    if doubles and centre == first != 0.0:
        with pytest.raises(StoreError, match=r"line 1-0-0.* 1-1-0"):
            store.put(new, registry)
    else:
        new_id = store.put(new, registry)
        assert (new_id == old_id) == (centre == first)
        assert store.get(_LineRevised, new_id, registry).document == new
    assert _path(store, old_id).read_bytes() == before


class _ModeAdded(Document):
    """The line at code version 1-0-1, which added fields whose defaults a migration may write."""

    DOC_TYPE: ClassVar[str] = "line"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-1")

    centre: float
    mode: bool | int = False
    weight: float = 0
    limit: float | None = math.inf
    ranks: dict[str, int] = Field(default={"b": 1, "a": 2})


@pytest.mark.parametrize(
    ("written_out", "same"),
    [
        ({"mode": False}, True),
        ({"mode": 0}, False),
        ({"weight": 0.0}, True),
        ({"limit": None}, False),
        ({"ranks": {"a": 2, "b": 1}}, True),
    ],
    ids=["bool", "int-equal-to-the-bool", "same-number", "none-for-infinity", "other-key-order"],
)
def test_put_over_an_older_version_compares_values_the_envelope_leaves_out(
    tmp_path: Path, written_out: dict[str, JsonValue], *, same: bool
) -> None:
    """A default the migration writes out must be the document's own value, type included."""
    store = ObjectStore(root=tmp_path)
    content_id = store.put(_Line(centre=1.5))
    before = _path(store, content_id).read_bytes()
    registry = _line_registry(_ModeAdded, lambda body: {**body, **written_out})
    if same:
        assert store.put(_ModeAdded(centre=1.5), registry) == content_id
    else:
        with pytest.raises(StoreError, match=r"line 1-0-0, and migrating it to 1-0-1 gives anoth"):
            store.put(_ModeAdded(centre=1.5), registry)
    assert _path(store, content_id).read_bytes() == before


def _no_hard_links(source: str | os.PathLike[str], _target: str | os.PathLike[str]) -> None:
    raise OSError(errno.EPERM, "Operation not permitted", os.fspath(source))


def _before_publication(monkeypatch: pytest.MonkeyPatch, other: Callable[[], object]) -> None:
    """Run another writer once, after the next put found no object and before it publishes."""
    real_write = store_module.write_new_file

    def write_then_let_the_other_finish(path: Path, data: bytes) -> None:
        real_write(path, data)
        monkeypatch.setattr(store_module, "write_new_file", real_write)
        other()

    monkeypatch.setattr(store_module, "write_new_file", write_then_let_the_other_finish)


@pytest.mark.parametrize("hard_links", [True, False], ids=["hard-links", "no-hard-links"])
@pytest.mark.parametrize(
    ("migrate", "refused"), [(_unchanged, False), (_labelled, True)], ids=["same", "another"]
)
def test_a_put_that_loses_the_race_keeps_the_first_writers_object(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    migrate: Migration,
    *,
    refused: bool,
    hard_links: bool,
) -> None:
    store = ObjectStore(root=tmp_path)
    if not hard_links:
        monkeypatch.setattr(store_module.os, "link", _no_hard_links)
    old, new, registry = (
        _Line(centre=1.5),
        _LineAdded(centre=1.5),
        _line_registry(_LineAdded, migrate),
    )
    first: list[Path] = []
    late: list[Path] = []
    _before_publication(monkeypatch, lambda: store.put(old, created=first))
    if refused:
        with pytest.raises(StoreError, match=r"line 1-0-0.* 1-0-1"):
            store.put(new, registry, created=late)
    else:
        assert store.put(new, registry, created=late) == content_hash(old)
    path = _path(store, content_hash(old))
    assert path.read_bytes() == dump_envelope(old)
    assert _files(tmp_path) == [path]
    assert (first, late) == ([path], [])


def test_put_names_the_file_it_created_and_no_file_it_found(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    created: list[Path] = []
    content_id = store.put(_signal(), created=created)
    assert created == [_path(store, content_id)]
    store.put(_signal(), created=created)
    assert created == [_path(store, content_id)]


@pytest.mark.parametrize("code", [errno.EPERM, errno.ENOTSUP, errno.ENOSYS, errno.EINVAL])
def test_put_works_on_a_file_system_without_hard_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    def refuse(_source: str | os.PathLike[str], _target: str | os.PathLike[str]) -> None:
        raise OSError(code, "no hard links")

    monkeypatch.setattr(store_module.os, "link", refuse)
    store = ObjectStore(root=tmp_path)
    created: list[Path] = []
    content_id = store.put(_signal(), created=created)
    assert _files(tmp_path) == created == [_path(store, content_id)]
    assert store.get(RawSignal, content_id, REGISTRY).document == _signal()


# ---------------------------------------------------------------- path safety


BAD_IDS = [
    "sha256:../../x",
    "sha256:" + "ab" * 31 + "/..",
    "sha256:" + "AB" * 32,
    "sha256:" + "ab" * 31,
    "sha256:" + "ab" * 33,
    "sha256:",
    "md5:" + "ab" * 16,
    "../" + "ab" * 32,
    "",
    "sha256:" + "ab" * 32 + "\n",
    "/etc/passwd",
]


@pytest.mark.parametrize("bad", BAD_IDS)
def test_malformed_ids_never_reach_the_file_system(tmp_path: Path, bad: str) -> None:
    root = tmp_path / "project"
    store = ObjectStore(root=root)
    with pytest.raises(StoreError, match="content id"):
        store.contains(bad)
    with pytest.raises(StoreError, match="content id"):
        store.get(RawSignal, bad, REGISTRY)
    assert not root.exists()


# ---------------------------------------------------------------- durability


def test_failed_write_leaves_no_temp_file_and_no_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ObjectStore(root=tmp_path)

    def fail(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
        message = f"disk gone: {source} -> {target}"
        raise OSError(message)

    monkeypatch.setattr(store_module.os, "link", fail)
    with pytest.raises(OSError, match="disk gone"):
        store.put(_signal())
    assert _files(tmp_path) == []
    assert not store.contains(content_hash(_signal()))


def _record_calls(monkeypatch: pytest.MonkeyPatch, events: list[str | int]) -> None:
    """Record 'file', 'link' and the inode of each fsynced directory, in call order."""
    real_fsync = os.fsync
    real_link = os.link

    def spy_fsync(descriptor: int) -> None:
        info = os.fstat(descriptor)
        events.append(info.st_ino if stat.S_ISDIR(info.st_mode) else "file")
        real_fsync(descriptor)

    def spy_link(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
        events.append("link")
        real_link(source, target)

    monkeypatch.setattr(store_module.os, "fsync", spy_fsync)
    monkeypatch.setattr(store_module.os, "link", spy_link)


def _inode(path: Path) -> int:
    return path.stat().st_ino


@pytest.mark.skipif(sys.platform == "win32", reason="directories cannot be fsynced on Windows")
def test_file_is_fsynced_then_linked_then_directories_are_fsynced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str | int] = []
    _record_calls(monkeypatch, events)
    store = ObjectStore(root=tmp_path / "project")
    shard = _path(store, store.put(_signal())).parent
    assert events == [
        "file",
        "link",
        _inode(shard),  # the file's entry
        _inode(shard.parent),  # the new shard's entry in objects/
        _inode(shard.parent.parent),  # the new objects/ entry in the root
        _inode(shard.parent.parent.parent),  # the new root's entry in its parent
    ]


def _same_shard(content_id: str) -> RawSignal:
    shard = content_id.removeprefix("sha256:")[:2]
    return next(
        doc
        for doc in (_signal(2.0 + step / 1000) for step in range(100_000))
        if content_hash(doc) != content_id
        and content_hash(doc).removeprefix("sha256:")[:2] == shard
    )


@pytest.mark.skipif(sys.platform == "win32", reason="directories cannot be fsynced on Windows")
def test_only_a_new_shard_costs_an_fsync_of_objects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ObjectStore(root=tmp_path)
    first = store.put(_signal())
    shard = _path(store, first).parent
    events: list[str | int] = []
    _record_calls(monkeypatch, events)
    sibling = _same_shard(first)
    store.put(sibling)  # same shard: only the file's directory
    assert events == ["file", "link", _inode(shard)]
    events.clear()
    other = next(
        doc
        for doc in (_signal(3.0 + step / 100) for step in range(1000))
        if content_hash(doc).removeprefix("sha256:")[:2] != shard.name
    )
    new_shard = _path(store, store.put(other)).parent  # objects/ exists, the shard is new
    assert events == ["file", "link", _inode(new_shard), _inode(new_shard.parent)]


def test_directory_fsync_is_skipped_where_the_platform_cannot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store_module, "_FSYNC_DIRECTORIES", False)
    synced: list[int] = []
    monkeypatch.setattr(store_module.os, "fsync", synced.append)
    store = ObjectStore(root=tmp_path)
    content_id = store.put(_signal())
    assert len(synced) == 1
    assert store.contains(content_id)


def test_keyboard_interrupt_during_publication_leaves_no_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupt(_source: str | os.PathLike[str], _target: str | os.PathLike[str]) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(store_module.os, "link", interrupt)
    with pytest.raises(KeyboardInterrupt):
        ObjectStore(root=tmp_path).put(_signal())
    assert _files(tmp_path) == []


def test_descriptor_is_closed_if_fdopen_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[int] = []
    real_open = os.open

    def spy_open(path: str | os.PathLike[str], flags: int, mode: int = 0o777) -> int:
        descriptor = real_open(path, flags, mode)
        opened.append(descriptor)
        return descriptor

    def refuse(descriptor: int, mode: str) -> None:
        message = f"fdopen refused {descriptor} {mode}"
        raise OSError(message)

    monkeypatch.setattr(store_module.os, "open", spy_open)
    monkeypatch.setattr(store_module.os, "fdopen", refuse)
    with pytest.raises(OSError, match="fdopen refused"):
        ObjectStore(root=tmp_path).put(_signal())
    assert _files(tmp_path) == []
    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(opened[0])


def test_directory_fsync_failure_surfaces_but_the_object_is_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ObjectStore(root=tmp_path)
    real_fsync = os.fsync

    def fail_on_directories(descriptor: int) -> None:
        if stat.S_ISDIR(os.fstat(descriptor).st_mode):
            message = "directory fsync failed"
            raise OSError(message)
        real_fsync(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(store_module.os, "fsync", fail_on_directories)
        with pytest.raises(OSError, match="directory fsync failed"):
            store.put(_signal())
    content_id = content_hash(_signal())
    assert store.contains(content_id)
    assert store.put(_signal()) == content_id  # the retry is a no-op


def test_put_over_an_unreadable_object_path_is_a_store_error(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    path = _path(store, content_hash(_signal()))
    path.mkdir(parents=True)  # a directory where the file should be
    with pytest.raises(StoreError, match=content_hash(_signal())) as caught:
        store.put(_signal())
    assert isinstance(caught.value.__cause__, OSError)


def test_relative_root_is_made_absolute_at_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "work").mkdir()
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "work")
    store = ObjectStore(root=Path("rel"))
    assert store.root.is_absolute()
    monkeypatch.chdir(tmp_path / "elsewhere")
    content_id = store.put(_signal())
    assert store.contains(content_id)
    assert _path(store, content_id).is_relative_to(tmp_path / "work" / "rel")
    assert _files(tmp_path / "elsewhere") == []


# ---------------------------------------------------------------- canonical bytes


def test_get_refuses_a_valid_envelope_that_is_not_canonical(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    content_id = store.put(_signal())
    path = _path(store, content_id)
    envelope = json.loads(path.read_bytes())
    spaced = json.dumps(envelope, indent=2)
    reordered = json.dumps(dict(reversed(envelope.items())), separators=(",", ":"))
    for text in (spaced, reordered):
        path.write_text(text, encoding="utf-8")
        assert json.loads(text) == envelope  # same document, same body hash
        with pytest.raises(StoreError, match=r"is not canonical") as caught:
            store.get(RawSignal, content_id, REGISTRY)
        assert content_id in str(caught.value)


# ---------------------------------------------------------------- mutation-only cases
# File modes, the temporary name, exclusive create and message texts.


def test_divergent_object_message_is_exact(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    content_id = store.put(_signal())
    path = _path(store, content_id)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(StoreError) as caught:
        store.put(_signal())
    assert str(caught.value) == (
        f"object {content_id} already exists with different bytes. Next step: restore the "
        "object from a backup; the store never repairs or overwrites objects."
    )


def test_temporary_file_is_named_after_the_object_with_sixteen_random_hex_digits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources: list[Path] = []
    real_link = os.link

    def spy_link(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
        sources.append(Path(source))
        real_link(source, target)

    monkeypatch.setattr(store_module.os, "link", spy_link)
    store = ObjectStore(root=tmp_path)
    content_id = store.put(_signal())
    digest = content_id.removeprefix("sha256:")
    assert len(sources) == 1
    assert sources[0].parent == _path(store, content_id).parent
    assert re.fullmatch(rf"\.{digest}\.[0-9a-f]{{16}}\.tmp", sources[0].name)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_created_object_honours_the_umask_with_mode_0666(tmp_path: Path) -> None:
    old = os.umask(0o022)
    try:
        store = ObjectStore(root=tmp_path)
        content_id = store.put(_signal())
    finally:
        os.umask(old)
    assert stat.S_IMODE(_path(store, content_id).stat().st_mode) == 0o644


def test_durable_write_refuses_an_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "taken.tmp"
    path.write_bytes(b"first")
    with pytest.raises(FileExistsError):
        store_module.write_new_file(path, b"second")
    assert path.read_bytes() == b"first"


def test_a_write_that_fails_part_way_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full disk shows when the bytes are forced out: the file already exists by then."""
    path = tmp_path / "new.tmp"

    def full(_descriptor: int) -> None:
        assert path.read_bytes() == b"bytes"
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(store_module.os, "fsync", full)
    with pytest.raises(OSError, match="No space left"):
        store_module.write_new_file(path, b"bytes")
    assert not path.exists()


# --- get_any: the stored doc_type picks the model ---------------------------


def test_get_any_reads_a_document_without_its_type(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    signal = _signal()
    content_id = store.put(signal)
    stored = store.get_any(content_id, REGISTRY)
    assert type(stored.document) is RawSignal
    assert stored.document == signal
    assert stored.content_id == content_id


def test_get_any_of_an_unregistered_type_is_a_schema_error(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    content_id = store.put(_signal())
    with pytest.raises(SchemaError) as error:
        store.get_any(content_id, Registry())
    assert str(error.value) == (
        f"object {content_id} is a 'raw_signal', a type this code cannot read. "
        "Next step: read it with a version that knows this type."
    )


def test_get_any_verifies_the_bytes_first(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    content_id = store.put(_signal())
    path = _path(store, content_id)
    data = bytearray(path.read_bytes())
    index = data.index(b"0.25")
    data[index + 3] = ord("6")
    path.write_bytes(bytes(data))
    with pytest.raises(StoreError, match="is damaged"):
        store.get_any(content_id, REGISTRY)


def test_get_any_of_unknown_id_names_the_id(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match=UNKNOWN_ID):
        ObjectStore(root=tmp_path).get_any(UNKNOWN_ID, REGISTRY)


X = np.linspace(-8.0, 8.0, 160)
IRON = np.array([-5.3, -3.07, -0.84, 0.84, 3.07, 5.3])
DEPTHS = 2e4 * np.array([3.0, 2.0, 1.0, 1.0, 2.0, 3.0])


def _counts(lines: np.ndarray, depths: np.ndarray, seed: int) -> RawSignal:
    curve = np.full(X.size, 1e6)
    for line, depth in zip(lines, depths, strict=True):
        curve -= depth / (1.0 + ((X - line) / 0.15) ** 2)
    counts = np.random.default_rng(seed).poisson(curve).astype(float)
    return raw(X, counts, np.sqrt(counts), axis_unit="mm/s", value_unit="counts")


def _sextet(seed: int) -> str:
    site = Sextet(id="fe", isomer_shift=0.03, hyperfine_field=32.7, linewidth=0.33, depth=5e4)
    model = MossbauerModel(sites=(site,), baseline=1e6)
    fit = fit_signal(_counts(IRON, DEPTHS, seed), model.fit_model())
    return fit.model_dump_json() + read_sites(fit, model).model_dump_json()


def _two_doublets(seed: int) -> str:
    sites = (
        Doublet(id="a", isomer_shift=-1.0, quadrupole_splitting=0.9, linewidth=0.3, depth=4e4),
        Doublet(
            id="b",
            isomer_shift=1.6,
            quadrupole_splitting=1.4,
            linewidth=0.3,
            depth=4e4,
            intensities="free",
            fixed=("isomer_shift",),
        ),
    )
    model = MossbauerModel(sites=sites, baseline=1e6)
    lines, depths = np.array([-1.5, -0.6, 0.9, 2.3]), np.full(4, 4e4)
    fit = fit_signal(_counts(lines, depths, seed), model.fit_model())
    return fit.model_dump_json() + read_sites(fit, model).model_dump_json()


def _calibration(seed: int) -> str:
    return fit_alpha_iron(_counts(1.02 * IRON + 0.05, DEPTHS, seed)).model_dump_json()


def _tied_pair() -> FitModel:
    held = ParameterSpec(value=0.7, vary=False)
    first = GaussianPeak(
        id="a", amplitude=ParameterSpec(value=2.0), center=ParameterSpec(value=-1.0), sigma=held
    )
    second = GaussianPeak(
        id="b",
        amplitude=ParameterSpec(value=1.0, vary=False),
        center=ParameterSpec(value=1.0, vary=False),
        sigma=held,
    )
    ties = (
        OffsetTie(target=second.ref.center, source=first.ref.center, delta=2.5),
        AreaRatioTie(target_component="b", source_component="a", factor=0.5),
    )
    floor = ConstantBackground(id="floor", c=ParameterSpec(value=0.1))
    return FitModel(components=(first, second, floor), ties=ties)


def _masked(seed: int) -> str:
    noise = np.random.default_rng(seed).normal(scale=0.02, size=X.size)
    values = 2.0 * np.exp(-0.5 * ((X + 1.2) / 0.7) ** 2) + np.exp(-0.5 * ((X - 1.3) / 0.7) ** 2)
    signal = prepared(X, values + noise, masked=(3, 80))
    return fit_signal(signal, _tied_pair()).model_dump_json()


KINDS: dict[str, Callable[[int], str]] = {
    "sextet": _sextet,
    "two doublets": _two_doublets,
    "calibration": _calibration,
    "masked and tied": _masked,
}


@pytest.mark.parametrize("kind", KINDS)
def test_a_fit_with_the_memo_equals_the_fit_without_it(kind: str) -> None:
    """The whole result as text, over two seeds, also when a seed comes again.

    This test has to stay as long as any test uses the memo. The fits of one model then start from
    one remembered graph, and only the copy each fit gets keeps a change made by one of them from
    the next. If such a change reached the remembered graph, all later fits would be wrong alike,
    and a test that asks only for a warning or a spread could still pass; the comparison with fits
    that share nothing shows it.
    """
    make = KINDS[kind]
    alone = [make(seed) for seed in (1, 2, 1)]
    assert alone[0] == alone[2] != alone[1]
    with pytest.MonkeyPatch.context() as patch:
        remember_fit_parts(patch)
        assert [make(seed) for seed in (1, 2, 1)] == alone


type Ask = Callable[[], str]

REMEMBERED: dict[str, tuple[object, str, Ask]] = {
    "parameter_specs": (components, "parameter_specs", lambda: _masked(1)),
    "ordered_ties": (components, "ordered_ties", lambda: _masked(1)),
    "tie_terms": (components, "tie_terms", lambda: _masked(1)),
    "tie_terms of the engine": (_core, "tie_terms", lambda: _masked(1)),
    "to_graph": (_core, "to_graph", lambda: _masked(1)),
    "abscissa_measurement": (_core, "abscissa_measurement", lambda: _masked(1)),
    "lint_model": (run, "lint_model", lambda: _masked(1)),
    "site_map": (mossbauer, "site_map", lambda: _sextet(1)),
    "site_map of the reading": (mossbauer_sites, "site_map", lambda: _sextet(1)),
    "fit_model": (MossbauerModel, "fit_model", lambda: _sextet(1)),
}
"""Each remembered function: where it is, its name and a fit that asks it."""


def _broken(*_: object) -> None:
    message = "planted"
    raise ArithmeticError(message)


@pytest.mark.parametrize("name", REMEMBERED)
def test_a_fault_in_a_remembered_function_reaches_the_fit(name: str) -> None:
    """The memo asks the function that is in place, so a mutant of it is not passed over."""
    owner, function, fit = REMEMBERED[name]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(owner, function, _broken)
        remember_fit_parts(patch)
        with pytest.raises(ArithmeticError, match="planted"):
            fit()


def test_the_parts_of_a_model_are_worked_out_once_for_many_fits() -> None:
    """Once, and again at the second question."""
    calls: list[int] = []
    with pytest.MonkeyPatch.context() as patch:
        lint = run.lint_model

        def counted(model: FitModel, axis: list[float]) -> object:
            calls.append(len(axis))
            return lint(model, axis)

        patch.setattr(run, "lint_model", counted)
        remember_fit_parts(patch)
        for seed in range(3):
            _sextet(seed)
        assert calls == [X.size] * 2
        _masked(1)
        assert calls == [*[X.size] * 2, X.size - 2]


@pytest.mark.parametrize(
    ("one", "other", "same"),
    [
        (0.25, 0.25, True),
        (0.25, math.nextafter(0.25, 1.0), False),
        (0.25, math.nextafter(0.25, 0.0), False),
        (0.0, -0.0, False),
    ],
    ids=["equal", "next above", "next below", "minus zero"],
)
def test_two_contents_are_one_only_if_every_bit_is_equal(
    one: float, other: float, *, same: bool
) -> None:
    def peak(center: float) -> GaussianPeak:
        spec = ParameterSpec(value=1.0)
        return GaussianPeak(id="p", amplitude=spec, center=ParameterSpec(value=center), sigma=spec)

    contents = Contents()
    assert (contents.of(peak(one)) == contents.of(peak(other))) is same
    models = [FitModel(components=(peak(center),)) for center in (one, other)]
    assert (contents.of_model(models[0]) == contents.of_model(models[1])) is same


def test_the_kind_of_a_component_and_the_order_of_a_model_are_part_of_the_content() -> None:
    spec = ParameterSpec(value=1.0)
    gauss = GaussianPeak(id="p", amplitude=spec, center=spec, sigma=spec)
    lorentz = LorentzianPeak(id="p", amplitude=spec, center=spec, sigma=spec)
    floor = ConstantBackground(id="floor", c=spec)
    contents = Contents()
    assert contents.of(gauss) != contents.of(lorentz)
    there, back = FitModel(components=(gauss, floor)), FitModel(components=(floor, gauss))
    assert contents.of_model(there) != contents.of_model(back)


def test_the_answer_used_longest_ago_goes_first_and_an_error_is_not_kept() -> None:
    kept: Kept[int] = Kept(2)
    asked: list[int] = []

    def ask(number: int) -> int:
        def work() -> int:
            asked.append(number)
            if number < 0:
                problem = "no answer"
                raise FitError(problem, "ask for another number")
            return number * number

        return kept.answer((number,), (), work)

    assert [ask(1), ask(2), ask(1), ask(3), ask(1), ask(2)] == [1, 4, 1, 9, 1, 4]
    assert asked == [1, 2, 3, 2]
    for _ in range(2):
        with pytest.raises(FitError, match="no answer"):
            ask(-1)
    assert asked == [1, 2, 3, 2, -1, -1]


def test_a_function_is_asked_again_at_every_doubling() -> None:
    kept: Rechecked[int] = Rechecked(2)
    asked: list[int] = []

    def ask(number: int) -> int:
        return kept.answer((number,), (), lambda: asked.append(number) or number)

    runs = []
    for _ in range(9):
        ask(1)
        runs.append(len(asked))
    assert runs == [1, 2, 2, 3, 3, 3, 3, 4, 4]
    assert (ask(2), ask(3), ask(1)) == (2, 3, 1)
    assert asked[4:] == [2, 3, 1]
    ask(1)
    assert asked[7:] == [1]


@pytest.mark.parametrize("wrong_from", [2, 3, 4, 5])
def test_an_answer_that_changes_after_an_earlier_call_is_an_error(wrong_from: int) -> None:
    """The fault shows from one call on; the next doubling finds it."""
    kept: Rechecked[int] = Rechecked()
    calls: list[int] = []

    def work() -> int:
        calls.append(1)
        return int(len(calls) >= wrong_from)

    questions = 2 ** (wrong_from - 1)
    for _ in range(questions - 1):
        assert kept.answer((1,), (), work) == 0
    with pytest.raises(AssertionError, match="another answer to an equal question"):
        kept.answer((1,), (), work)


@pytest.mark.parametrize("name", ["axis", "values", "sigma", "value_unit"])
def test_two_reads_of_a_signal_are_equal_only_in_every_field(name: str) -> None:
    signal = raw(SMALL_AXIS, SMALL_AXIS, SMALL_AXIS + 1.0)
    changed: object = "V"
    if name != "value_unit":
        array = getattr(signal, name).copy()
        array[-1] = np.nextafter(array[-1], 9.0)
        changed = array
    reads = [
        Stored(
            content_id=UNKNOWN_ID,
            stored_version=SchemaVer.parse("1-0-0"),
            migrated=False,
            document=document,
            extensions={},
        )
        for document in (signal, signal.model_copy(), signal.model_copy(update={name: changed}))
    ]
    assert same_signal(reads[0], reads[1])
    assert not same_signal(reads[0], reads[2])


def test_the_contents_forgotten_first_get_a_new_number_and_no_old_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """More contents than the memo holds: no two of them ever share a number."""
    monkeypatch.setattr(canonical_memo, "KEPT_MODELS", 1)
    contents = Contents()
    specs = [ParameterSpec(value=float(value)) for value in range(40)]
    numbers = [contents.of(spec) for spec in specs]
    assert len(set(numbers)) == len(specs)
    assert contents.of(specs[-1]) == numbers[-1]
    assert contents.of(specs[0].model_copy()) not in numbers


def test_a_changed_graph_or_axis_does_not_change_the_next_one() -> None:
    """Core's objects can be changed; each call gets its own, and core reads what it holds."""
    model = _tied_pair()
    data = FitData(x=tuple(X.tolist()), y=(0.0,) * X.size, axis_unit="eV", value_unit="1")
    values = {name: spec.value for name, spec in components.parameter_specs(model)}
    graph, axis = _core.to_graph(model), _core.abscissa_measurement(data)
    curve = spectrafit_core.evaluate(graph, values, axis)
    with pytest.MonkeyPatch.context() as patch:
        remember_fit_parts(patch)
        for _ in range(2):
            ours, our_axis = _core.to_graph(model), _core.abscissa_measurement(data)
            assert (ours, our_axis) == (graph, axis)
            np.testing.assert_array_equal(
                spectrafit_core.evaluate(ours, values, our_axis), curve, strict=True
            )
            ours.nodes[0].parameters.clear()
            del ours.nodes[1:]
            np.testing.assert_array_equal(
                spectrafit_core.evaluate(_core.to_graph(model), values, our_axis, dataset=0),
                curve,
                strict=True,
            )
            assert isinstance(our_axis.x[0], list)
            our_axis.x[0][0] += 1.0
            changed = spectrafit_core.evaluate(_core.to_graph(model), values, our_axis)
            assert changed[0] != curve[0]
            np.testing.assert_array_equal(changed[1:], curve[1:])
            our_axis.x[0][0] -= 1.0
            our_axis.x.reverse()
            moved = spectrafit_core.evaluate(_core.to_graph(model), values, our_axis)
            np.testing.assert_allclose(moved, curve[::-1], rtol=1e-12)
            our_axis.x.clear()


def test_a_copied_graph_shares_no_list_and_no_dictionary() -> None:
    graph = _core.to_graph(_tied_pair())
    twin = own_copy(graph)
    assert twin == graph
    for ours, theirs in zip(twin.nodes, graph.nodes, strict=True):
        assert ours is not theirs
        assert ours.parameters is not theirs.parameters
        for name, parameter in ours.parameters.items():
            assert parameter is not theirs.parameters[name]


def test_an_axis_that_differs_in_the_sign_of_a_zero_is_linted_on_its_own() -> None:
    """``0.0 == -0.0``, so the values themselves cannot be the key."""
    asked: list[float] = []

    def noted(_model: FitModel, axis: list[float]) -> None:
        asked.append(math.copysign(1.0, axis[0]))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run, "lint_model", noted)
        remember_fit_parts(patch)
        for first in (0.0, -0.0):
            run.lint_model(_tied_pair(), (first, 1.0))
    assert asked == [1.0, -1.0]


SMALL_AXIS = np.linspace(0.0, 1.0, 40)
JSON_TREE: dict[str, JsonValue] = {"a": [1.0, None, "x"], "b": [{"c": [True, 2]}, []], "d": 3}


@pytest.fixture
def stored(tmp_path: Path) -> tuple[ObjectStore, str]:
    """Store one small signal.

    Args:
        tmp_path (Path): The folder of the test.

    Returns:
        tuple[ObjectStore, str]: The store and the id of the signal.
    """
    store = ObjectStore(root=tmp_path)
    signal = raw(SMALL_AXIS, np.sin(SMALL_AXIS), np.full(40, 0.1), axis_unit="ps", value_unit="mOD")
    return store, store.put(signal)


@pytest.fixture
def remembered(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Remember the reads of documents of every size.

    Args:
        monkeypatch (pytest.MonkeyPatch): Undoes the memo.

    Returns:
        pytest.MonkeyPatch: The same.
    """
    monkeypatch.setattr(canonical_memo, "LARGE_BYTES", 0)
    remember_stored_signals(monkeypatch)
    return monkeypatch


def test_a_remembered_read_equals_the_real_one(
    stored: tuple[ObjectStore, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    store, name = stored
    raw_bytes = store.envelope(name)
    body, document = io.read_envelope(raw_bytes), store.get_any(name, REGISTRY)
    monkeypatch.setattr(canonical_memo, "LARGE_BYTES", 0)
    remember_stored_signals(monkeypatch)
    for _ in range(2):
        assert io.read_envelope(raw_bytes) == body
        assert store.get_any(name, REGISTRY).model_dump_json() == document.model_dump_json()


@pytest.mark.usefixtures("remembered")
def test_a_changed_body_does_not_change_the_next_answer(stored: tuple[ObjectStore, str]) -> None:
    raw_bytes = stored[0].envelope(stored[1])
    first = io.read_envelope(raw_bytes)
    expected = first.canonical()
    values = first.body["values"]
    assert isinstance(values, list)
    values.clear()
    del first.body["axis"]
    assert io.read_envelope(raw_bytes).canonical() == expected == raw_bytes


@pytest.mark.usefixtures("remembered")
def test_two_reads_share_the_numbers_but_no_array_object(stored: tuple[ObjectStore, str]) -> None:
    """The numbers cannot be changed, the shape of an array object can."""
    store, name = stored
    first, second = (store.get(RawSignal, name, REGISTRY).document for _ in range(2))
    assert np.shares_memory(first.axis, second.axis)
    for field in ("axis", "values", "sigma"):
        ours, theirs = getattr(first, field), getattr(second, field)
        assert ours is not theirs
        assert not ours.flags.writeable
        np.testing.assert_array_equal(ours, theirs, strict=True)


def test_the_axis_is_made_anew_for_each_spectrum() -> None:
    """Two spectra on one axis: a fault that depends on the counts reaches the second."""
    asked: list[float] = []
    real = _core.abscissa_measurement

    def noted(data: FitData) -> object:
        asked.append(data.y[0])
        return real(data)

    axis = tuple(X.tolist())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_core, "abscissa_measurement", noted)
        remember_fit_parts(patch)
        for count in (1.0, 2.0, 3.0, 4.0):
            y = (count,) * X.size
            _core.abscissa_measurement(FitData(x=axis, y=y, axis_unit="1", value_unit="1"))
    assert asked == [1.0, 2.0, 3.0, 4.0]


def test_a_copied_tree_is_equal_and_shares_no_list() -> None:
    twin = copied(JSON_TREE)
    assert twin == JSON_TREE
    assert isinstance(twin, dict)
    nested = twin["b"]
    assert isinstance(nested, list)
    assert nested is not JSON_TREE["b"]
    assert isinstance(nested[0], dict)
    nested[0]["c"] = 0
    assert JSON_TREE["b"] == [{"c": [True, 2]}, []]


@pytest.mark.usefixtures("remembered")
def test_a_damaged_or_missing_object_is_refused_after_a_good_read(
    stored: tuple[ObjectStore, str],
) -> None:
    store, name = stored
    store.get_any(name, REGISTRY)
    path = store.object_path(name)
    good = path.read_bytes()
    path.chmod(0o600)
    path.write_bytes(good.replace(b"0.1", b"0.2", 1))
    with pytest.raises(StoreError):
        store.get_any(name, REGISTRY)
    path.write_bytes(good[:-1])
    with pytest.raises((StoreError, SchemaError)):
        store.get_any(name, REGISTRY)
    path.unlink()
    with pytest.raises(StoreError, match="no object"):
        store.get_any(name, REGISTRY)


@pytest.mark.parametrize("name", ["read_envelope", "check_envelope", "read_stored"])
def test_a_fault_in_a_remembered_function_reaches_the_read(
    name: str, stored: tuple[ObjectStore, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: bytes) -> None:
        message = "planted"
        raise ArithmeticError(message)

    monkeypatch.setattr(io if name == "read_envelope" else store_module, name, broken)
    monkeypatch.setattr(canonical_memo, "LARGE_BYTES", 0)
    remember_stored_signals(monkeypatch)
    with pytest.raises(ArithmeticError, match="planted"):
        stored[0].get_any(stored[1], REGISTRY)


@pytest.mark.parametrize(("over", "calls"), [(-1, 2), (0, 2), (1, 3)])
def test_a_text_is_remembered_from_the_limit_on(
    over: int, calls: int, stored: tuple[ObjectStore, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three reads of a text one byte above the limit, at it and one byte below it.

    A remembered text is read at the first question and again at the second.
    """
    raw_bytes = stored[0].envelope(stored[1])
    asked: list[bytes] = []
    real = io.read_envelope

    def counted(text: bytes) -> io.Envelope:
        asked.append(text)
        return real(text)

    monkeypatch.setattr(io, "read_envelope", counted)
    monkeypatch.setattr(canonical_memo, "LARGE_BYTES", len(raw_bytes) + over)
    remember_stored_signals(monkeypatch)
    first, second, third = (io.read_envelope(raw_bytes) for _ in range(3))
    assert first == second == third
    assert len(asked) == calls


def test_only_signals_without_a_changeable_part_are_remembered() -> None:
    """A document handed out twice is one object, so nothing in it may be a list or a dict."""

    def parts(value: object) -> list[object]:
        if isinstance(value, BaseModel):
            return [value, *(part for _, item in value for part in parts(item))]
        if isinstance(value, tuple):
            return [value, *(part for item in value for part in parts(item))]
        return [value]

    x = np.linspace(0.0, 1.0, 5)
    signals = [raw(x, x, x + 1.0), prepared(x, x, masked=(1,))]
    assert {type(signal) for signal in signals} == canonical_memo.IMMUTABLE_SIGNALS
    for signal in signals:
        for part in parts(signal):
            if isinstance(part, BaseModel):
                assert type(part).model_config.get("frozen") is True, type(part)
            else:
                assert not isinstance(part, (list, dict, set)), type(part)
                assert not (isinstance(part, np.ndarray) and part.flags.writeable)
