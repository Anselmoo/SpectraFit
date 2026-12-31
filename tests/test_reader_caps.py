"""Every reader of untrusted bytes refuses an input beyond its own cap.

`OVERSIZED` names each place where bytes enter and gives it one input just over its cap. A file is
sparse, and `tracemalloc` shows that the reader refuses it by its size: the read takes less than
`_MEMORY`. `CAPPED` names for each reader of `tests.test_reader_inventory.FUZZED` the places its
bytes pass; a new reader without a place fails.
"""

import contextlib
import errno
import gzip
import hashlib
import importlib.metadata
import os
import sys
import tempfile
import tomllib
import tracemalloc
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict
from tests.fuzz_inputs import seeds
from tests.prep_signals import raw
from tests.test_reader_inventory import FUZZED
from tests.timeresolved_fixtures import UNITS

from spectrafit.cli._adapter import _read_json_file
from spectrafit.cli._commands import MAX_OPTION_FILE_BYTES
from spectrafit.errors import LogError, LogWriteError, StoreError
from spectrafit.fitting import (
    BatchError,
    MapFitError,
    batch,
    read_map_fit_csv,
    read_results_csv,
)
from spectrafit.fitting._run_directory import MANIFEST_NAME, RunManifest, recorded_rows
from spectrafit.fitting._shard import Shard, ShardLost, result_path, shard_digest, shard_path
from spectrafit.fitting._worker import _read as worker_read
from spectrafit.fitting.executors import (
    SlurmError,
    _check_manifest,
    _place_shard,
    _Placed,
    _read_result,
)
from spectrafit.model.templates.library import MAX_TEMPLATE_BYTES, TemplateError, resolve_template
from spectrafit.prep.union import load_step_toml
from spectrafit.project import AnnotationLog, ObjectStore, RawSignal, external_data, replay
from spectrafit.project import annotations as annotations_module
from spectrafit.project import ledger as ledger_module
from spectrafit.project import store as store_module
from spectrafit.project.document_index import _load
from spectrafit.project.external_data import ExternalDataError, load_hash_catalog, load_manifest
from spectrafit.project.gc_roots import _read as read_record
from spectrafit.project.labels import LABELS_FILE, LabelIndexError, labelled_signals
from spectrafit.project.ledger import RunEntry, RunLedger
from spectrafit.project.recipe import LineageError, PlanStore, convert_plans
from spectrafit.project.recipe_views import RecipeViewError, load_recipe_file, load_recipe_toml
from spectrafit.project.replay_artefact import (
    CATALOG_FILE,
    MANIFEST_FILE,
    STEP_LIST_FILE,
    RawEntry,
    ReplayArtefactError,
    _manifest_bytes,
    replay_frozen,
)
from spectrafit.project.saved_actions import ActionError, ActionStore
from spectrafit.project.session import (
    MANIFEST,
    OPERATIONS_FILE,
    STATE_FOLDER,
    ProjectBindingError,
    ProjectSession,
    init_project,
    open_project,
)
from spectrafit.project.settings import (
    MAX_FILE_BYTES,
    PROJECT_FILE,
    SettingsError,
    effective_settings,
)
from spectrafit.project.snapshots import SnapshotError, _file_bytes, _pins
from spectrafit.reading import (
    Hdf5TooLargeError,
    KimopackHdf5Options,
    PdfTableOptions,
    PdfTooLargeError,
    ReadError,
    TableFormat,
    open_hdf5,
    read_kimopack_hdf5,
    read_pdf_tables,
)
from spectrafit.reading.columns import TableTooLargeError, check_table_size
from spectrafit.reading.hdf5 import Hdf5Limits
from spectrafit.report import bundle
from spectrafit.report.bundle import (
    CHECKSUMS_NAME,
    MAX_CHECKSUMS_BYTES,
    _record_digest,
    verify_bundle,
)
from spectrafit.report.model import ReportError
from spectrafit.report.synthetic_steps import MAX_RECORD_BYTES, SyntheticRecordError, _read_record
from spectrafit.report.verify import _NOTEBOOK_CAP, _is_own_notebook
from spectrafit.schema import dump_envelope
from spectrafit.schema.io import (
    MAX_LOG_BYTES,
    MAX_OBJECT_BYTES,
    MAX_TOML_BYTES,
    read_capped,
)
from spectrafit.steps.paths import PathPolicy

_MEMORY: Final = 700_000
"""Bytes one refusal of a file may allocate; the smallest capped file is larger than that."""
_ID: Final = "sha256:" + "ab" * 32
_DIGITS: Final = "ab" * 32
_SHARD: Final = Shard.model_validate_json(seeds("run_shard")[0])
_DIGEST: Final = shard_digest(seeds("run_shard")[0])
_MANIFEST: Final = RunManifest.model_validate_json(seeds("run_manifest")[0])
_LEDGER: Final = "runs.jsonl"


class FileCap(BaseModel):
    """A place that reads a file.

    Attributes:
        name (str): The file, below an empty folder.
        limit (int): Most bytes the place accepts.
        read (Callable[[Path], None]): Reads the file at the path.
        refusal (type[Exception] | None): The documented error; None for a place that answers with
            an empty or a lost result.
        reads_to_cap (bool): Whether the place reads up to one byte beyond the cap instead of
            looking at the size.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    limit: int
    read: Callable[[Path], None]
    refusal: type[Exception] | None
    reads_to_cap: bool = False


def _no_root(entry: RawEntry, data: bytes) -> RawSignal:
    raise AssertionError((entry, data))


def _nothing_stored(content_id: str) -> RawSignal:
    raise AssertionError(content_id)


def _project_of(state_file: Path) -> ProjectSession:
    """Open the project around a state file.

    Args:
        state_file (Path): A file in the state folder or its cache.

    Returns:
        ProjectSession: The project of the folder above.
    """
    root = next(folder.parent for folder in state_file.parents if folder.name == STATE_FOLDER)
    init_project(root)
    return open_project(root, policy=PathPolicy.STRICT)


def _index(path: Path) -> None:
    assert _load(_project_of(path)) is None


def _result(path: Path) -> None:
    placed = _Placed(shard=_SHARD, digest=_DIGEST)
    lost = _read_result(path.parents[1], 0, placed)
    assert isinstance(lost, ShardLost)
    assert "larger than" in lost.reason


def _replay(path: Path) -> object:
    (path.parent / MANIFEST_FILE).write_bytes(seeds("external_manifest")[-1])
    (path.parent / CATALOG_FILE).write_bytes(b"")
    return replay_frozen(path.parent, path.parent, reader=_no_root)


def _notebook(path: Path) -> None:
    assert not _is_own_notebook(path, "PLAN = 1")


def _dropped[T](read: Callable[[T], object]) -> Callable[[T], None]:
    """Make a reader return nothing, so that the table needs no type for its results.

    Args:
        read (Callable[[T], object]): The reader.

    Returns:
        Callable[[T], None]: The same reader without its result.
    """

    def dropped(given: T) -> None:
        read(given)

    return dropped


FILES: Final[Mapping[str, FileCap]] = {
    "action": FileCap(
        name="a/v1.json",
        limit=MAX_LOG_BYTES,
        read=_dropped(lambda path: ActionStore(root=path.parents[1]).get("a")),
        refusal=ActionError,
    ),
    "annotations": FileCap(
        name="annotations.jsonl",
        limit=MAX_LOG_BYTES,
        read=_dropped(lambda path: AnnotationLog(path=path).read()),
        refusal=LogError,
    ),
    "catalog": FileCap(
        name="hashes.jsonl",
        limit=MAX_LOG_BYTES,
        read=_dropped(load_hash_catalog),
        refusal=ExternalDataError,
    ),
    "checksums": FileCap(
        name=CHECKSUMS_NAME,
        limit=MAX_CHECKSUMS_BYTES,
        read=_dropped(lambda path: verify_bundle(path.parent)),
        refusal=ReportError,
    ),
    "driver-manifest": FileCap(
        name=MANIFEST_NAME,
        limit=MAX_OBJECT_BYTES,
        read=_dropped(lambda path: _check_manifest(path.parent, _MANIFEST.batch_key, 1)),
        refusal=SlurmError,
    ),
    "driver-result": FileCap(
        name=result_path(Path(), 0).as_posix(),
        limit=MAX_OBJECT_BYTES,
        read=_dropped(_result),
        refusal=None,
    ),
    "driver-shard": FileCap(
        name=shard_path(Path(), 0).as_posix(),
        limit=MAX_OBJECT_BYTES,
        read=_dropped(lambda path: _place_shard(path.parent, 0, _SHARD)),
        refusal=SlurmError,
    ),
    "index": FileCap(
        name=f"{STATE_FOLDER}/cache/index.json",
        limit=MAX_LOG_BYTES,
        read=_dropped(_index),
        refusal=None,
    ),
    "labels": FileCap(
        name=f"{STATE_FOLDER}/{LABELS_FILE}",
        limit=MAX_LOG_BYTES,
        read=_dropped(lambda path: labelled_signals(_project_of(path))),
        refusal=LabelIndexError,
    ),
    "notebook": FileCap(
        name="v.ipynb",
        limit=_NOTEBOOK_CAP,
        read=_dropped(_notebook),
        refusal=None,
        reads_to_cap=True,
    ),
    "object": FileCap(
        name=f"objects/ab/{_DIGITS}.json",
        limit=MAX_OBJECT_BYTES,
        read=_dropped(lambda path: ObjectStore(root=path.parents[2]).envelope(_ID)),
        refusal=StoreError,
    ),
    "operations": FileCap(
        name=f"{STATE_FOLDER}/{OPERATIONS_FILE}",
        limit=MAX_LOG_BYTES,
        read=_dropped(lambda path: _project_of(path).operations.entries()),
        refusal=LogError,
    ),
    "option": FileCap(
        name="o.json",
        limit=MAX_OPTION_FILE_BYTES,
        read=_dropped(lambda path: _read_json_file("--inner", str(path))),
        refusal=ReadError,
    ),
    "data-manifest": FileCap(
        name="sources.toml",
        limit=MAX_TOML_BYTES,
        read=_dropped(load_manifest),
        refusal=ExternalDataError,
    ),
    "frozen-manifest": FileCap(
        name="sources.toml",
        limit=MAX_TOML_BYTES,
        read=_dropped(_manifest_bytes),
        refusal=ExternalDataError,
    ),
    "plan": FileCap(
        name=f"{_DIGITS}.json",
        limit=MAX_LOG_BYTES,
        read=_dropped(
            lambda path: convert_plans(path.parent, PlanStore(root=path.parent / "store"))
        ),
        refusal=LineageError,
    ),
    "project-manifest": FileCap(
        name=f"{STATE_FOLDER}/{MANIFEST}",
        limit=MAX_LOG_BYTES,
        read=_dropped(lambda path: open_project(path.parents[1], policy=PathPolicy.STRICT)),
        refusal=ProjectBindingError,
    ),
    "recipe": FileCap(
        name="recipe.toml",
        limit=MAX_TOML_BYTES,
        read=_dropped(lambda path: load_recipe_file(path, _nothing_stored)),
        refusal=RecipeViewError,
    ),
    "record-file": FileCap(
        name="r.json",
        limit=MAX_OBJECT_BYTES,
        read=_dropped(lambda path: read_record(path, "r.json")),
        refusal=StoreError,
    ),
    "run-ledger": FileCap(
        name="ledger.jsonl",
        limit=MAX_OBJECT_BYTES,
        read=_dropped(lambda path: recorded_rows(path, _SHARD, _DIGEST)),
        refusal=LogError,
    ),
    "runs": FileCap(
        name=_LEDGER,
        limit=MAX_LOG_BYTES,
        read=_dropped(lambda path: RunLedger(path=path).entries()),
        refusal=LogError,
    ),
    "settings": FileCap(
        name=PROJECT_FILE,
        limit=MAX_FILE_BYTES,
        read=_dropped(lambda path: effective_settings(project_root=path.parent)),
        refusal=SettingsError,
        reads_to_cap=True,
    ),
    "snapshot": FileCap(
        name="revisions.jsonl",
        limit=MAX_OBJECT_BYTES,
        read=_dropped(_file_bytes),
        refusal=SnapshotError,
    ),
    "step-list": FileCap(
        name=STEP_LIST_FILE,
        limit=MAX_OBJECT_BYTES,
        read=_dropped(_replay),
        refusal=ReplayArtefactError,
    ),
    "synthetic": FileCap(
        name="a.json",
        limit=MAX_RECORD_BYTES,
        read=_dropped(_read_record),
        refusal=SyntheticRecordError,
    ),
    "template": FileCap(
        name="ti.template.json",
        limit=MAX_TEMPLATE_BYTES,
        read=_dropped(lambda path: resolve_template("user:ti", path.parent)),
        refusal=TemplateError,
    ),
    "worker": FileCap(
        name="shard.json", limit=MAX_OBJECT_BYTES, read=_dropped(worker_read), refusal=BatchError
    ),
}
"""The places that read a file, by a short name."""


def _table(data: bytes) -> None:
    check_table_size(data, TableFormat(max_bytes=len(data) - 1))


def _dist(data: bytes) -> None:
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "METADATA").write_text("Name: x\nVersion: 1\n", encoding="utf-8")
        (Path(folder) / "RECORD").write_bytes(data)
        _record_digest(importlib.metadata.PathDistribution(Path(folder)))


def _try(cap: FileCap, path: Path) -> None:
    """Read a file of one byte, whatever comes of it.

    Args:
        cap (FileCap): The place.
        path (Path): The file.
    """
    with contextlib.suppress(Exception):
        cap.read(path)


def _entries(data: bytes) -> int:
    return data.count(b"\n")


class TextCap(BaseModel):
    """A place that gets its bytes or its text from a caller.

    Attributes:
        size (int): One more than the place accepts.
        read (Callable[[bytes], None]): Reads the bytes.
        refusal (type[Exception]): The documented error.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    size: int
    read: Callable[[bytes], None]
    refusal: type[Exception]


TEXTS: Final[Mapping[str, TextCap]] = {
    "dist-record": TextCap(
        size=bundle.MAX_DIST_RECORD_CHARACTERS + 1, read=_dropped(_dist), refusal=ReportError
    ),
    "hdf5": TextCap(
        size=1000,
        read=_dropped(lambda data: open_hdf5(data, path="a.h5", limits=Hdf5Limits(max_bytes=999))),
        refusal=Hdf5TooLargeError,
    ),
    "kimopack-hdf5": TextCap(
        size=1000,
        read=_dropped(
            lambda data: read_kimopack_hdf5(
                data,
                path="a.h5",
                options=KimopackHdf5Options(units=UNITS, process=Hdf5Limits(max_bytes=999)),
            )
        ),
        refusal=Hdf5TooLargeError,
    ),
    "lockfile": TextCap(size=MAX_TOML_BYTES + 1, read=_dropped(_pins), refusal=SnapshotError),
    "pdf": TextCap(
        size=1000,
        read=_dropped(lambda data: read_pdf_tables(data, PdfTableOptions(max_bytes=999))),
        refusal=PdfTooLargeError,
    ),
    "prep-step": TextCap(
        size=MAX_TOML_BYTES + 1,
        read=_dropped(lambda data: load_step_toml(data.decode())),
        refusal=tomllib.TOMLDecodeError,
    ),
    "recipe-text": TextCap(
        size=MAX_TOML_BYTES + 1,
        read=_dropped(lambda data: load_recipe_toml(data.decode(), _nothing_stored)),
        refusal=RecipeViewError,
    ),
    "results-csv": TextCap(
        size=batch.MAX_RESULTS_CHARACTERS + 1,
        read=_dropped(lambda data: read_results_csv(data.decode())),
        refusal=BatchError,
    ),
    "map-fit-csv": TextCap(
        size=batch.MAX_RESULTS_CHARACTERS + 1,
        read=_dropped(lambda data: read_map_fit_csv(data.decode())),
        refusal=MapFitError,
    ),
    "table": TextCap(size=1000, read=_dropped(_table), refusal=TableTooLargeError),
}
"""The places that get bytes or a text, by a short name."""

_LOG_LINE: Final = ("operations",)
_TABLE: Final = ("table",)
_PDF: Final = ("pdf",)
_REPLAY: Final = "request"
CAPPED: Final[Mapping[str, tuple[str, ...]]] = {
    "cli/_adapter.py::_json_value": ("option",),
    "fitting/_run_directory.py::_line_of": ("run-ledger",),
    "fitting/_worker.py::_manifest_of": ("worker",),
    "fitting/_worker.py::_shard_of": ("worker",),
    "fitting/batch.py::read_results_csv": ("results-csv",),
    "fitting/map_fit.py::_lines_of": ("map-fit-csv",),
    "fitting/executors.py::_check_manifest": ("driver-manifest",),
    "fitting/executors.py::_place_shard": ("driver-shard",),
    "fitting/executors.py::_read_result": ("driver-result",),
    "model/templates/library.py::_read_user": ("template",),
    "prep/union.py::load_step_toml": ("prep-step",),
    "project/agent_actions.py::ProposeAction.proposed": _LOG_LINE,
    "project/agent_actions.py::_record": _LOG_LINE,
    "project/annotations.py::_read_line": ("annotations",),
    "project/annotations.py::_recorded": _LOG_LINE,
    "project/claim_ledger.py::_read": _LOG_LINE,
    "project/collection_steps.py::_after": _LOG_LINE,
    "project/commit_step.py::rebuilt_step": _LOG_LINE,
    "project/dataset_revisions.py::_given": _LOG_LINE,
    "project/document_index.py::_load": ("index",),
    "project/document_index.py::record_of": ("object", "snapshot"),
    "project/gc_roots.py::_strings": ("record-file",),
    "project/gc_roots.py::_texts": ("record-file",),
    "project/labels.py::labelled_signals": ("labels",),
    "project/ledger.py::RunLedger.entries": ("runs",),
    "project/ledger.py::_is_run_entry": ("runs",),
    "project/metadata.py::_json_objects": ("object", "snapshot"),
    "project/operation_log.py::_is_operation": _LOG_LINE,
    "project/operation_log.py::_operations_of": _LOG_LINE,
    "project/operations.py::proposed_step": _LOG_LINE,
    "project/external_data.py::_load_toml": ("data-manifest",),
    "project/external_data.py::load_hash_catalog": ("catalog",),
    "project/proposals.py::_ledger_ids": _LOG_LINE,
    "project/recipe.py::_plan_file": ("plan",),
    "project/recipe_views.py::_toml_file": ("recipe-text",),
    "project/recipe_views.py::load_recipe_file": ("recipe",),
    "project/replay.py::main": (_REPLAY,),
    "project/replay_artefact.py::_manifest_bytes": ("frozen-manifest",),
    "project/replay_artefact.py::load_step_list": ("step-list",),
    "project/saved_actions.py::ActionStore._read": ("action",),
    "project/session_export.py::_command": _LOG_LINE,
    "project/settings.py::_table_values": ("settings",),
    "project/snapshots.py::_pins": ("lockfile",),
    "project/snapshots.py::_require_no_local_path": ("lockfile",),
    "project/snapshots.py::check_snapshot": ("snapshot",),
    "project/staleness.py::_recorded": _LOG_LINE,
    "project/staleness.py::_recorded_origin": _LOG_LINE,
    "project/staleness.py::successors_in": _LOG_LINE,
    "project/store.py::ObjectStore.get": ("object",),
    "project/store.py::ObjectStore.get_any": ("object",),
    "project/store.py::ObjectStore.stored_answer": ("object",),
    "project/store.py::_hash_of_canonical_envelope": ("object",),
    "project/store.py::_require_same_after_migration": ("object",),
    "project/undo.py::_undone_by": _LOG_LINE,
    "project/watch.py::held_hashes": _LOG_LINE,
    "reading/_pdf_guard.py::read_text": _PDF,
    "reading/_pdf_text.py::read_tables": _PDF,
    "reading/_pdf_text.py::read_text_layer": _PDF,
    "reading/columns.py::read_columns": _TABLE,
    "reading/columns.py::resolve_table": _TABLE,
    "reading/detector_map.py::read_detector_map": _TABLE,
    "reading/detector_spectrum.py::read_detector_spectrum": _TABLE,
    "reading/hdf5.py::open_hdf5": ("hdf5",),
    "reading/kimopack.py::read_kimopack_hdf5": ("kimopack-hdf5",),
    "reading/kimopack.py::read_kimopack_sia": _TABLE,
    "reading/long.py::read_long": _TABLE,
    "reading/nexus.py::_opened": ("hdf5",),
    "reading/pdf_tables.py::read_pdf_tables": _PDF,
    "reading/skultrafast.py::read_skultrafast": _TABLE,
    "reading/timeresolved.py::read_delay_matrix": _TABLE,
    "report/bundle.py::_record_digest": ("dist-record",),
    "report/bundle.py::verify_bundle": ("checksums",),
    "report/synthetic_steps.py::_read_record": ("synthetic",),
    "report/synthetic_steps.py::_saved_records": _LOG_LINE,
    "report/verify.py::_is_own_notebook": ("notebook",),
    "report/verify.py::_parsed": ("notebook",),
    "schema/canonical.py::parse_json": ("object", "operations"),
    "schema/io.py::read_envelope": ("object",),
    "schema/io.py::read_stored": ("object",),
    "project/session.py::_read_manifest": ("project-manifest",),
    "fitting/_run_directory.py::recorded_rows": ("run-ledger",),
    "fitting/_worker.py::_read": ("worker",),
    "project/annotations.py::AnnotationLog._existing": ("annotations",),
    "project/annotation_export.py::log_bytes": ("annotations",),
    "project/gc_roots.py::_read": ("record-file",),
    "project/ledger.py::_whole_file": ("runs",),
    "project/external_data.py::_catalog_lines": ("catalog",),
    "project/replay_artefact.py::replay_frozen": ("step-list",),
    "project/snapshots.py::TakeSnapshot.check_written": ("snapshot",),
    "project/snapshots.py::TakeSnapshot.run": ("lockfile",),
    "project/store.py::ObjectStore._read_verified": ("object",),
    "project/store.py::ObjectStore._require_readable_as": ("object",),
}
"""Reader to the places of `FILES`, `TEXTS` or `_REPLAY` that bound what it is given."""


def test_every_fuzzed_reader_names_the_cap_of_its_input() -> None:
    assert sorted(CAPPED) == sorted(FUZZED), "name the cap of a new reader in CAPPED"
    named = {place for places in CAPPED.values() for place in places}
    assert named == {*FILES, *TEXTS, _REPLAY}


@pytest.mark.parametrize("place", sorted(FILES))
def test_a_file_over_the_cap_is_refused_unread(tmp_path: Path, place: str) -> None:
    cap = FILES[place]
    path = tmp_path / cap.name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    refuses = cap.refusal or ()
    for size in (1, cap.limit + 1):  # the first read only loads what the reader imports
        os.truncate(path, size)
        tracemalloc.start()
        try:
            if size == 1:
                _try(cap, path)
            elif refuses:
                with pytest.raises(refuses):
                    cap.read(path)
            else:
                cap.read(path)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peak < _MEMORY + (cap.limit if cap.reads_to_cap else 0)


@pytest.mark.parametrize("place", sorted(TEXTS))
def test_a_text_over_the_cap_is_refused(place: str) -> None:
    """A text of comment lines, which a parser without a cap accepts or reads whole."""
    cap = TEXTS[place]
    with pytest.raises(cap.refusal, match=r"larger|longer|more than|over|above"):
        cap.read(b"#" * cap.size)


@pytest.mark.parametrize("place", ["lockfile", "recipe-text"])
def test_a_toml_text_at_the_cap_is_parsed(place: str) -> None:
    """A comment as long as the cap is refused for what it lacks, not for its length."""
    with pytest.raises(TEXTS[place].refusal) as caught:
        TEXTS[place].read(b"#" * MAX_TOML_BYTES)
    assert str(MAX_TOML_BYTES) not in str(caught.value)


def test_a_replay_request_over_the_cap_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    request = seeds("replay_request")[0]
    monkeypatch.setattr(replay, "MAX_OBJECT_BYTES", len(request) - 1)
    code, out, err = replay.main(request)
    assert (code != 0, out) == (True, "")
    assert f"larger than {len(request) - 1} bytes" in err


@given(data=st.binary(max_size=64), limit=st.integers(0, 64))
def test_a_file_is_read_whole_or_refused(data: bytes, limit: int) -> None:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "f"
        path.write_bytes(data)
        if len(data) <= limit:
            assert read_capped(path, limit) == data
        else:
            with pytest.raises(OSError, match=f"larger than {limit} bytes") as caught:
                read_capped(path, limit)
            assert caught.value.errno == errno.EFBIG


@pytest.mark.parametrize("size", [0, 1, 9, 10, 11])
def test_the_cap_admits_its_limit_and_refuses_one_byte_more(tmp_path: Path, size: int) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"x" * size)
    if size <= 10:
        assert len(read_capped(path, 10)) == size
    else:
        with pytest.raises(OSError, match="larger than 10 bytes"):
            read_capped(path, 10)


@pytest.mark.skipif(sys.platform == "win32", reason="there are no terminal devices")
@pytest.mark.parametrize("linked", [False, True])
def test_a_terminal_without_input_is_an_error_and_not_a_wait(
    tmp_path: Path, *, linked: bool
) -> None:
    """Its read gives None, not bytes: the readers must see an OSError, not a TypeError."""
    main, terminal = os.openpty()
    try:
        path = Path(os.ttyname(terminal))
        if linked:
            path = tmp_path / "object"
            path.symlink_to(os.ttyname(terminal))
        with pytest.raises(OSError, match="gives no data") as caught:
            read_capped(path, 1000)
    finally:
        os.close(main)
        os.close(terminal)
    assert caught.value.errno == errno.EAGAIN


@pytest.mark.skipif(sys.platform == "win32", reason="there is no /dev/zero")
def test_an_endless_device_is_refused() -> None:
    with pytest.raises(OSError, match="larger than 1000 bytes"):
        read_capped(Path("/dev/zero"), 1000)


def test_a_step_text_at_the_cap_is_read_and_one_character_more_is_refused() -> None:
    step = seeds("prep_step_toml")[-1].decode()
    text = step + "#" * (MAX_TOML_BYTES - len(step))
    assert load_step_toml(text) == load_step_toml(step)
    with pytest.raises(tomllib.TOMLDecodeError, match="longer than"):
        load_step_toml(text + "#")


def test_a_results_table_at_the_cap_is_read_and_one_character_more_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = seeds("results_csv")[-1].decode()
    monkeypatch.setattr(batch, "MAX_RESULTS_CHARACTERS", len(text))
    assert read_results_csv(text)
    monkeypatch.setattr(batch, "MAX_RESULTS_CHARACTERS", len(text) - 1)
    with pytest.raises(BatchError, match="more than"):
        read_results_csv(text)


def test_blank_lines_end_the_read_of_a_results_table_at_the_first() -> None:
    header = seeds("results_csv")[-1].decode().splitlines(keepends=True)[0]
    text = header + "\n" * 5_000_000
    tracemalloc.start()
    try:
        with pytest.raises(BatchError, match="line 2 is not a row"):
            read_results_csv(text)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 8 * len(text)


def test_blank_lines_end_the_read_of_a_map_report_at_the_first() -> None:
    header = seeds("map_fit_csv")[-1].decode().splitlines(keepends=True)[0]
    text = header + "\n" * 5_000_000
    tracemalloc.start()
    try:
        with pytest.raises(MapFitError, match="line 2 has 0 cells"):
            read_map_fit_csv(text)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 8 * len(text)


def test_a_compressed_catalog_is_not_unpacked_beyond_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "hashes.jsonl.gz"
    path.write_bytes(gzip.compress(b"\n" * 10_000))
    monkeypatch.setattr(external_data, "MAX_LOG_BYTES", 10_000)
    assert load_hash_catalog(path) == {}
    monkeypatch.setattr(external_data, "MAX_LOG_BYTES", 9_999)
    with pytest.raises(ExternalDataError, match="unpacks to more than 9999 bytes"):
        load_hash_catalog(path)


def test_an_append_that_would_pass_the_cap_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ledger stays readable: one byte less room than the line needs refuses it."""
    ledger = RunLedger(path=tmp_path / "runs.jsonl")
    entry = RunEntry.model_validate_json(seeds("run_entries")[0].splitlines()[0])
    ledger.append(entry)
    size = ledger.path.stat().st_size
    for limit in (2 * size - 1, size - 1):
        monkeypatch.setattr(ledger_module, "MAX_LOG_BYTES", limit)
        with pytest.raises(LogWriteError, match=f"larger than {limit} bytes"):
            ledger.append(entry)
        assert ledger.path.stat().st_size == size
    monkeypatch.setattr(ledger_module, "MAX_LOG_BYTES", 2 * size)
    ledger.append(entry)
    assert ledger.entries() == (entry, entry)


def test_an_annotation_that_would_pass_the_cap_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = AnnotationLog(path=tmp_path / "source.jsonl")
    source.path.write_bytes(max(seeds("annotation_log"), key=_entries))
    entry = source.read()[0].entry
    log = AnnotationLog(path=tmp_path / "log.jsonl")
    log.append(entry)
    size = log.path.stat().st_size
    log.path.unlink()
    monkeypatch.setattr(annotations_module, "MAX_LOG_BYTES", size - 1)
    with pytest.raises(LogError, match="would be larger"):
        log.append(entry)
    assert not log.path.exists()
    monkeypatch.setattr(annotations_module, "MAX_LOG_BYTES", size)
    log.append(entry)
    assert len(log.read()) == 1


def test_the_store_refuses_a_document_it_could_not_read_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    signal = raw([0.0, 1.0], [2.0, 3.0])
    size = len(dump_envelope(signal))
    store = ObjectStore(root=tmp_path)
    monkeypatch.setattr(store_module, "MAX_OBJECT_BYTES", size - 1)
    with pytest.raises(StoreError, match=f"takes {size} bytes"):
        store.put(signal)
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(store_module, "MAX_OBJECT_BYTES", size)
    assert store.contains(store.put(signal))


def test_a_checksum_list_names_each_file_once(tmp_path: Path) -> None:
    """Else a short list could have one large file hashed thousands of times."""
    (tmp_path / "a").write_bytes(b"x")
    line = f"{hashlib.sha256(b'x').hexdigest()}  a\n"
    (tmp_path / CHECKSUMS_NAME).write_text(line, encoding="utf-8")
    assert verify_bundle(tmp_path) == ()
    for again in (line, line.replace("  a", "  ./a")):
        (tmp_path / CHECKSUMS_NAME).write_text(line + again, encoding="utf-8")
        with pytest.raises(ReportError, match="twice"):
            verify_bundle(tmp_path)
