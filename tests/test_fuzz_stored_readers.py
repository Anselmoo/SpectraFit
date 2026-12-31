"""Fuzz the readers of stored, recorded and hand-written files.

One check per reader: it returns, or it raises the error type its docstring names; any other
exception fails, and so does a write (`tests.fuzz_inputs`). Each reader gets raw bytes and edits
of its seeds in ``tests/fuzz-seeds/<reader>/``. `test_seed_replays` runs every kept seed in the
main gate, `test_seed_replays_in_poe_fuzz` on every run of `poe fuzz`.

| reader                | documented outcome                                       |
|-----------------------|----------------------------------------------------------|
| bundle_checksums      | the damaged paths or ReportError                         |
| cli_json              | a JSON value or BadParameter                             |
| definition_item       | the item or ValidationError                              |
| dist_record           | a digest or ReportError                                  |
| label_index           | the labelled signals or LabelIndexError                  |
| lockfile              | pins, a planned snapshot, SnapshotError or LogError      |
| external_manifest        | the same bytes or ExternalDataError                         |
| prep_step_toml        | a step, TOMLDecodeError or ValidationError               |
| recipe_toml           | a recipe or RecipeViewError                              |
| recorded_parameters   | a step, a skip, a finding or ProposalError               |
| results_csv           | the rows or BatchError                                   |
| map_fit_csv           | the report, MapFitError or BatchError                    |
| run_manifest (driver) | nothing or SlurmError                                    |
| run_shard (driver)    | the shard or SlurmError                                  |
| run_result            | the rows or a lost shard, never an error                 |
| synthetic_record      | the signal or SyntheticRecordError                       |
| user_template         | the template or TemplateError                            |
| verification_notebook | True or False, never an error                            |
| verification_plan     | a plan or an outcome, never an error                     |
"""

import atexit
import contextlib
import functools
import gc
import importlib.metadata
import json
import tempfile
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final, NoReturn

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.fuzz_inputs import SEED_ROOT, edited, isolated, seeds, unchanged
from typer import BadParameter

from spectrafit.cli._adapter import _json_value
from spectrafit.errors import LogError, StoreError
from spectrafit.fitting import BatchError, MapFitError, read_map_fit_csv, read_results_csv
from spectrafit.fitting._run_directory import MANIFEST_NAME, RunManifest
from spectrafit.fitting._shard import Shard, result_path, shard_digest, shard_path
from spectrafit.fitting.executors import (
    SlurmError,
    _check_manifest,
    _place_shard,
    _Placed,
    _read_result,
)
from spectrafit.model.templates.library import TemplateError, resolve_template
from spectrafit.prep.union import load_step_toml
from spectrafit.project.commit_step import rebuilt_step
from spectrafit.project.external_data import ExternalDataError
from spectrafit.project.labels import LABELS_FILE, LabelIndexError, labelled_signals
from spectrafit.project.metadata import MetaItem
from spectrafit.project.operation_log import Operation
from spectrafit.project.operations import plan_step_writes
from spectrafit.project.proposals import ProposalError, open_proposals
from spectrafit.project.recipe_views import RecipeViewError, load_recipe_file
from spectrafit.project.registry import REGISTRY
from spectrafit.project.replay_artefact import _manifest_bytes
from spectrafit.project.session import (
    OPERATIONS_FILE,
    STATE_FOLDER,
    ProjectSession,
    init_project,
    open_project,
)
from spectrafit.project.snapshots import (
    LOCKFILE,
    SnapshotError,
    TakeSnapshot,
    _pins,
    _require_no_local_path,
)
from spectrafit.project.tiers import RawSignal
from spectrafit.report.bundle import CHECKSUMS_NAME, _record_digest, verify_bundle
from spectrafit.report.model import ReportError
from spectrafit.report.synthetic_steps import SyntheticRecordError, _read_record, _saved_records
from spectrafit.report.verify import _is_own_notebook, _parsed
from spectrafit.schema import read_stored
from spectrafit.steps.paths import PathPolicy

fuzz = pytest.mark.fuzz

type Check = Callable[[bytes], None]

_OUTER_TEMP: Final = tempfile.gettempdir()
"""The temporary folder of the process, before `isolated` gives an example its own."""
_ENVELOPE: Final = (SEED_ROOT / "read_stored" / "raw-signal-envelope.json").read_bytes()
_ENVELOPE_ID: Final = (SEED_ROOT / "content_id" / "content-id.txt").read_text(encoding="utf-8")
_SHARD: Final = Shard.model_validate_json(seeds("run_shard")[0])
_MANIFEST: Final = RunManifest.model_validate_json(seeds("run_manifest")[0])
_PLAN_LINE: Final = next(
    line
    for line in seeds("verification_notebook")[0].decode().splitlines(keepends=True)
    if "PLAN = " in line
)


def _text(data: bytes) -> str:
    return data.decode("utf-8", errors="surrogateescape")


def _in_file(name: str, read: Callable[[Path], object], *refusals: type[Exception]) -> Check:
    """Make the check of a reader that takes the path of a file.

    Args:
        name (str): The file's name.
        read (Callable[[Path], object]): The reader.
        *refusals (type[Exception]): The documented errors; none for a reader that never raises.

    Returns:
        Check: Writes the bytes to that file, reads it, and watches the folder.
    """

    def check(data: bytes) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / name
            path.write_bytes(data)
            with unchanged(Path(folder)), contextlib.suppress(*refusals):
                read(path)

    return check


def _in_project(
    name: str, read: Callable[[ProjectSession], object], *refusals: type[Exception]
) -> Check:
    """Make the check of a reader of one state file of a project.

    Args:
        name (str): The file in the state folder.
        read (Callable[[ProjectSession], object]): The reader.
        *refusals (type[Exception]): The documented errors; none for a reader that never raises.

    Returns:
        Check: Writes the bytes to that file of a new project, reads it, and watches the project.
    """

    def check(data: bytes) -> None:
        with tempfile.TemporaryDirectory() as folder:
            init_project(Path(folder))
            session = open_project(Path(folder), policy=PathPolicy.STRICT)
            (Path(folder) / STATE_FOLDER / name).write_bytes(data)
            with unchanged(Path(folder)), contextlib.suppress(*refusals):
                read(session)

    return check


def _cli_json(data: bytes) -> None:
    for source in (data, data.decode(errors="replace")):
        with contextlib.suppress(BadParameter):
            _json_value("--options", source)


def _definition_item(data: bytes) -> None:
    """Read any text as the definition a stored map holds, one alone and several of a merge."""
    for key in ("map_definition", "cut_definition[*]"):
        with contextlib.suppress(ValidationError):
            MetaItem(key=key, value=_text(data), source="reader_derived")


def _prep_step_toml(data: bytes) -> None:
    with contextlib.suppress(tomllib.TOMLDecodeError, ValidationError):
        load_step_toml(_text(data))


def _results_csv(data: bytes) -> None:
    with contextlib.suppress(BatchError):
        read_results_csv(_text(data))


def _map_fit_csv(data: bytes) -> None:
    with contextlib.suppress(MapFitError, BatchError):
        read_map_fit_csv(_text(data))


def _nothing_stored(content_id: str) -> NoReturn:
    problem = f"no object {content_id}"
    raise StoreError(problem, "store it")


def _recipe_toml(data: bytes) -> None:
    def read(path: Path) -> None:
        with contextlib.suppress(StoreError):  # the text was read; `fetch` holds nothing
            load_recipe_file(path, _nothing_stored)

    _in_file("recipe.toml", read, RecipeViewError)(data)


def _installed_core(data: bytes) -> bytes:
    """Put the installed version of spectrafit-core where a seed lockfile says ``@VERSION@``.

    Args:
        data (bytes): The lockfile.

    Returns:
        bytes: The same with the version put in.
    """
    version = importlib.metadata.version("spectrafit-core").encode()
    return data.replace(b"@VERSION@", version)


def _project_with_a_document(folder: Path) -> tuple[ProjectSession, TakeSnapshot]:
    """Make a project that stores one document.

    Args:
        folder (Path): Takes the project.

    Returns:
        tuple[ProjectSession, TakeSnapshot]: The session and the snapshot of that document with
            the lockfile at the project root.
    """
    init_project(folder)
    session = open_project(folder, policy=PathPolicy.STRICT)
    document = read_stored(RawSignal, _ENVELOPE, REGISTRY, _ENVELOPE_ID).document
    return session, TakeSnapshot(name="s", revisions=(session.store.put(document),))


@functools.cache
def _snapshot_project() -> tuple[Path, ProjectSession, TakeSnapshot]:
    """Make the one project that every planned snapshot of a process reads.

    A plan writes nothing, so the examples can share it; only their lockfile differs. Making it
    for each example cost ten `fsync` calls. It stands outside the folders of one example.

    Returns:
        tuple[Path, ProjectSession, TakeSnapshot]: Its folder and `_project_with_a_document`.
    """
    folder = tempfile.TemporaryDirectory(dir=_OUTER_TEMP)
    atexit.register(folder.cleanup)
    return Path(folder.name), *_project_with_a_document(Path(folder.name))


def _take_snapshot(lockfile: bytes) -> None:
    """Plan a snapshot with a lockfile of any bytes; nothing is written."""
    folder, session, step = _snapshot_project()
    (folder / LOCKFILE).write_bytes(lockfile)
    with unchanged(folder), contextlib.suppress(SnapshotError, LogError):
        plan_step_writes(step, project=session, door="library")


def _lockfile(data: bytes) -> None:
    lockfile = _installed_core(data)
    with contextlib.suppress(SnapshotError):
        _pins(lockfile)
        _require_no_local_path(lockfile)
    _take_snapshot(lockfile)


_PLACES: Final = ("/", "file:", "git+file:", "\\\\", "C:\\")
"""Starts of a string that names a place on one machine."""
_ELSEWHERE: Final = ("../", "./", "https://registry.invalid/")
_VALUES: Final = st.text(
    st.characters(exclude_categories=("Cs",), exclude_characters="\x7f"), max_size=40
)
"""Any text a basic TOML string takes as `json.dumps` writes it."""


@isolated
def _refuses_a_source_path(path: str) -> bool:
    """Read the seed lockfile with one more package that comes from any path.

    The added entry keeps the bytes a lockfile, so every example passes `_pins` and reaches
    `_require_no_local_path`, which random edits of the seed rarely do.

    Args:
        path (str): The path the added package names.

    Returns:
        bool: Whether `_require_no_local_path` refuses the lockfile.
    """
    source = json.dumps(path, ensure_ascii=False)
    added = f'\n[[package]]\nname = "added"\nsource = {{ path = {source} }}\n'
    lockfile = _installed_core(_TAKEN_LOCK) + added.encode()
    assert "added" in _pins(lockfile)
    try:
        _require_no_local_path(lockfile)
    except SnapshotError:
        return True
    return False


def _operation(kind: str, parameters: str, number: int) -> Operation:
    return Operation(
        operation_id=number,
        origin="human",
        kind=kind,
        plan_hash="sha256:" + "ef" * 32,
        parameters_json=parameters,
    )


def _recorded_parameters(data: bytes) -> None:
    """Read any text as the parameters of a recorded step, by each reader of them."""
    parameters = data.decode(errors="replace")
    rebuilt_step(_operation("smooth", parameters, 1))
    _saved_records((_operation("save_synthetic", parameters, 1),))
    line = _operation("propose_code", parameters, 1).model_dump_json(exclude_none=True) + "\n"
    _in_project(OPERATIONS_FILE, open_proposals, ProposalError)(line.encode())


def _driver_manifest(data: bytes) -> None:
    count = len(_MANIFEST.shards)
    _in_file(
        MANIFEST_NAME,
        lambda path: _check_manifest(path.parent, _MANIFEST.batch_key, count),
        SlurmError,
    )(data)


def _driver_shard(data: bytes) -> None:
    with tempfile.TemporaryDirectory() as folder:
        shard_path(Path(folder), 0).write_bytes(data)
        with unchanged(Path(folder)), contextlib.suppress(SlurmError):
            placed = _place_shard(Path(folder), 0, _SHARD)
            assert placed.digest == shard_digest(data)


def _run_result(data: bytes) -> None:
    placed = _Placed(shard=_SHARD, digest=shard_digest(seeds("run_shard")[0]))
    with tempfile.TemporaryDirectory() as folder:
        path = result_path(Path(folder), 0)
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
        with unchanged(Path(folder)):
            _read_result(Path(folder), 0, placed)


def _dist_record(data: bytes) -> None:
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "METADATA").write_text("Name: x\nVersion: 1\n", encoding="utf-8")
        (Path(folder) / "RECORD").write_bytes(data)
        with unchanged(Path(folder)), contextlib.suppress(ReportError):
            _record_digest(importlib.metadata.PathDistribution(Path(folder)))


def _verification_plan(data: bytes) -> None:
    _parsed(data.decode(errors="replace"))


_CHECKS: Final[Mapping[str, Check]] = {
    "bundle_checksums": _in_file(
        CHECKSUMS_NAME, lambda path: verify_bundle(path.parent), ReportError
    ),
    "cli_json": _cli_json,
    "definition_item": _definition_item,
    "dist_record": _dist_record,
    "label_index": _in_project(LABELS_FILE, labelled_signals, LabelIndexError),
    "lockfile": _lockfile,
    "external_manifest": _in_file("sources.toml", _manifest_bytes, ExternalDataError),
    "prep_step_toml": _prep_step_toml,
    "recipe_toml": _recipe_toml,
    "recorded_parameters": _recorded_parameters,
    "results_csv": _results_csv,
    "map_fit_csv": _map_fit_csv,
    "run_manifest": _driver_manifest,
    "run_result": _run_result,
    "run_shard": _driver_shard,
    "synthetic_record": _in_file("flat.json", _read_record, SyntheticRecordError),
    "user_template": _in_file(
        "ti_2p_oxide.template.json",
        lambda path: resolve_template("user:ti_2p_oxide", path.parent),
        TemplateError,
    ),
    "verification_notebook": _in_file(
        "verify.ipynb", lambda path: _is_own_notebook(path, _PLAN_LINE)
    ),
    "verification_plan": _verification_plan,
}
"""Seed folder to the check of the reader that reads such files."""
CHECKS: Final[Mapping[str, Check]] = {name: isolated(check) for name, check in _CHECKS.items()}
_FILES: Final = [path for name in CHECKS for path in sorted((SEED_ROOT / name).iterdir())]


_TAKEN_LOCK: Final = (SEED_ROOT / "lockfile" / "this-environment.toml").read_bytes()
"""The lockfile a snapshot of this environment takes; random bytes never pass the first check."""


def test_the_lockfile_seed_is_taken() -> None:
    lockfile = _installed_core(_TAKEN_LOCK)
    assert _pins(lockfile)["spectrafit-core"] == {importlib.metadata.version("spectrafit-core")}
    _require_no_local_path(lockfile)
    with tempfile.TemporaryDirectory() as folder:
        session, step = _project_with_a_document(Path(folder))
        (Path(folder) / LOCKFILE).write_bytes(lockfile)
        planned = plan_step_writes(step, project=session, door="library")
    assert f"verification/snapshots/s/{LOCKFILE}" in [file.path for file in planned.files]


@fuzz
@given(start=st.sampled_from(_PLACES), rest=_VALUES)
@settings(deadline=None)
def test_a_lockfile_that_names_a_place_is_refused(start: str, rest: str) -> None:
    assert _refuses_a_source_path(start + rest)


@fuzz
@given(start=st.sampled_from(_ELSEWHERE), rest=_VALUES)
@settings(deadline=None)
def test_a_lockfile_that_names_no_place_is_accepted(start: str, rest: str) -> None:
    assert not _refuses_a_source_path(start + rest)


@fuzz
@pytest.mark.parametrize("reader", sorted(CHECKS))
@settings(deadline=None)
@given(data=st.binary(max_size=2048))
@example(data=_TAKEN_LOCK)
def test_raw_bytes(reader: str, data: bytes) -> None:
    CHECKS[reader](data)


@fuzz
@pytest.mark.parametrize("reader", sorted(CHECKS))
@settings(deadline=None)
@given(draw=st.data())
def test_mutated_seed(reader: str, draw: st.DataObject) -> None:
    CHECKS[reader](draw.draw(edited(seeds(reader))))


@pytest.mark.parametrize("path", _FILES, ids=lambda path: f"{path.parent.name}/{path.name}")
def test_seed_replays(path: Path) -> None:
    CHECKS[path.parent.name](path.read_bytes())


@fuzz
@pytest.mark.parametrize("path", _FILES, ids=lambda path: f"{path.parent.name}/{path.name}")
def test_seed_replays_in_poe_fuzz(path: Path) -> None:
    CHECKS[path.parent.name](path.read_bytes())


def test_the_garbage_of_other_tests_is_not_finalized_while_a_reader_runs() -> None:
    seen: list[bool] = []

    @isolated
    def check() -> None:
        seen.append(gc.isenabled())

    assert gc.isenabled()
    check()
    assert (seen, gc.isenabled()) == ([False], True)
