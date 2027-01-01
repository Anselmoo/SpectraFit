"""One store and one manifest per project, and the way of an older project to them."""

import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError
from tests.longhand_project import make_project

import spectrafit as sf
from spectrafit.model.expression_check import ExpressionCheckStep
from spectrafit.project import REGISTRY, ObjectStore, content_hash
from spectrafit.project import session as session_module
from spectrafit.project.gc import collect, plan_gc
from spectrafit.project.hashing import NUMERICS_EPOCH, plan_hash
from spectrafit.project.inventory import plan_summary, project_status
from spectrafit.project.ledger import LEDGER_FORMAT
from spectrafit.project.operation_log import OPERATION_LOG_FORMAT
from spectrafit.project.paths import ManifestPart, ProjectManifest, StoredStep
from spectrafit.project.recipe import Lineage, LineageError, PlanStore, convert_plans, lineage_of
from spectrafit.project.session import CURRENT_MANIFEST, ProjectBindingError, ProjectSession
from spectrafit.project.tiers import PreparedSignal
from spectrafit.schema import canonical_json, dump_envelope

_JSON: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])


class _Alpha(BaseModel):
    """The files of a project an older version wrote (`tests.make_model_1_project`).

    Attributes:
        files (dict[str, str]): The text of every project file by its path.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    files: dict[str, str]


_ALPHA: Final = _Alpha.model_validate_json(
    (Path(__file__).parent / "data" / "model_1_project.json").read_bytes()
)


@pytest.fixture
def alpha(tmp_path: Path) -> Path:
    """Write the project of the older version.

    Returns:
        Path: Its root.
    """
    root = tmp_path / "alpha"
    for name, text in _ALPHA.files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    return root


def _files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def _manifest(root: Path) -> Path:
    return root / ".spectrafit" / "project.json"


def _write_manifest(root: Path, manifest: ProjectManifest) -> bytes:
    data = dump_envelope(manifest)
    _manifest(root).write_bytes(data)
    return data


def _with_version(name: str, version: str) -> ProjectManifest:
    parts = [
        part.model_copy(update={"version": version}) if part.name == name else part
        for part in CURRENT_MANIFEST.parts()
    ]
    return ProjectManifest(store=parts[0], logs=tuple(parts[1:]))


def test_the_manifest_names_the_store_and_the_logs_with_their_versions(tmp_path: Path) -> None:
    sf.init_project(tmp_path)
    assert _JSON.validate_json(_manifest(tmp_path).read_bytes()) == {
        "doc_type": "project_manifest",
        "schema_version": "1-0-0",
        "body": {
            "store": {"name": "store", "path": "store", "version": "1-0-0"},
            "logs": [
                {"name": "runs", "path": "runs.jsonl", "version": f"{LEDGER_FORMAT}-0-0"},
                {
                    "name": "operations",
                    "path": "operations.jsonl",
                    "version": f"{OPERATION_LOG_FORMAT}-0-0",
                },
                {"name": "annotations", "path": "annotations.jsonl", "version": "1-0-0"},
            ],
        },
    }


def test_the_manifest_names_the_paths_the_session_uses(tmp_path: Path) -> None:
    sf.init_project(tmp_path)
    session = sf.open_project(tmp_path)
    state = session.project.root / ".spectrafit"
    assert [state / part.path for part in CURRENT_MANIFEST.parts()] == [
        session.store.root,
        session.runs.path,
        session.operations.path,
        session.annotations.path,
    ]


def test_a_committed_project_replays_from_the_one_store_after_a_cleanup(tmp_path: Path) -> None:
    """The commit replayed in a fresh process; the step is still there for the next session."""
    made = make_project(tmp_path)
    state = made.root / ".spectrafit"
    assert not (state / "plans").exists()
    session = sf.open_project(made.root)
    spare = session.plans.put(ExpressionCheckStep(expression="x"))
    plan = plan_gc(session, annotations=(), grace_seconds=0)
    assert spare in plan.delete
    removed = collect(session, plan, annotations=(), grace_seconds=0, exclusive=True)
    assert spare in removed
    fresh = sf.open_project(made.root)
    stored = fresh.store.get(PreparedSignal, content_hash(made.prepared), REGISTRY).document
    assert stored.operation.digest in fresh.plans.digests()
    assert isinstance(lineage_of(stored, fresh.workspace), Lineage)


def test_a_step_that_was_kept_long_ago_is_young_again_when_it_is_kept_again(
    tmp_path: Path,
) -> None:
    sf.init_project(tmp_path)
    session = sf.open_project(tmp_path)
    step = ExpressionCheckStep(expression="x")
    digest = session.plans.put(step)
    later = session.store.object_path(digest).stat().st_mtime + 10_000
    assert digest in plan_gc(session, annotations=(), grace_seconds=60, now=later).delete
    os.utime(session.store.object_path(digest), (1.0, 1.0))
    assert session.plans.put(step) == digest
    assert digest in plan_gc(session, annotations=(), grace_seconds=60).too_young


def test_opening_an_alpha_project_says_what_to_do_and_changes_nothing(alpha: Path) -> None:
    before = _files(alpha)
    with pytest.raises(ProjectBindingError) as caught:
        sf.open_project(alpha)
    assert str(caught.value) == (
        "the project has no .spectrafit/project.json: it has an older layout, "
        "or the file was lost. "
        "Next step: run sf project init on the folder, or sf.init_project(path), once; "
        "it brings the project up to date and removes no file"
        "."
    )
    assert _files(alpha) == before


def test_an_alpha_project_is_converted_once_and_keeps_every_file(alpha: Path) -> None:
    before = _files(alpha)
    sf.init_project(alpha)
    after = _files(alpha)
    assert {name: after[name] for name in before} == before
    names = {f"sha256:{path.stem}" for path in (alpha / ".spectrafit" / "plans").iterdir()}
    session = sf.open_project(alpha)
    assert set(session.plans.digests()) == names
    assert len(after) == len(before) + len(names) + 1
    for digest in names:
        kept = _JSON.validate_json(session.store.envelope(digest))
        body = _JSON.validate_python(kept["body"])
        old = _JSON.validate_json(
            before[f".spectrafit/plans/{digest.removeprefix('sha256:')}.json"]
        )
        assert (body["kind"], body["parameters"], body["epoch"]) == (
            old["kind"],
            old["parameters"],
            3,
        )
    sf.init_project(alpha)
    assert _files(alpha) == after


def test_a_converted_project_counts_its_documents_and_its_steps_apart(alpha: Path) -> None:
    """The folders of the alpha project say what is right: 4 documents and 3 steps."""
    state = alpha / ".spectrafit"
    documents = {f"sha256:{path.stem}" for path in (state / "store").rglob("*.json")}
    steps = sorted(f"sha256:{path.stem}" for path in (state / "plans").iterdir())
    assert (len(documents), len(steps)) == (4, 3)
    sf.init_project(alpha)
    session = sf.open_project(alpha)
    status = project_status(session)
    assert (status.stored_objects, status.stored_plans) == (4, 3)
    plans = plan_summary(session)
    assert (plans.total, plans.digests, plans.foreign) == (3, tuple(steps), 0)
    found = sf.find_documents(project=session)
    assert {document.content_id for document in found.documents} == documents
    assert found.unreadable == ()


def test_a_converted_project_needs_its_old_step_files_no_more(alpha: Path) -> None:
    sf.init_project(alpha)
    shutil.rmtree(alpha / ".spectrafit" / "plans")
    session = sf.open_project(alpha)
    for digest in session.plans.digests():
        with pytest.raises(LineageError, match="numerics epoch 3, now"):
            session.plans.get(digest)


def _damaged(path: Path) -> None:
    path.write_bytes(path.read_bytes()[:-3])


def _changed(path: Path) -> None:
    read = _JSON.validate_json(path.read_bytes())
    path.write_bytes(canonical_json({**read, "kind": "smooth"}))


def _another_format(path: Path) -> None:
    path.write_bytes(path.read_bytes().replace(b'"format":1', b'"format":2'))


def _linked(path: Path) -> None:
    moved = path.with_name("moved.txt")
    path.rename(moved)
    path.symlink_to(moved)


@pytest.mark.parametrize(
    ("spoil", "why"),
    [
        (_damaged, "cannot be read as a step"),
        (_changed, "does not match its digest"),
        (_another_format, "cannot be read as a step"),
        (_linked, "is a symbolic link"),
    ],
)
def test_an_alpha_project_with_a_bad_step_is_refused_whole(
    alpha: Path, spoil: Callable[[Path], None], why: str
) -> None:
    """The last step file is the bad one, so the good ones before it were read already."""
    path = max((alpha / ".spectrafit" / "plans").iterdir())
    spoil(path)
    before = _files(alpha)
    with pytest.raises(ProjectBindingError, match=why) as caught:
        sf.init_project(alpha)
    assert path.name in str(caught.value)
    assert _files(alpha) == before


def test_a_conversion_that_was_cut_short_is_repeated(
    alpha: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _full(path: Path, data: bytes) -> None:
        message = f"no space left for the {len(data)} bytes of {path.name}"
        raise OSError(message)

    with monkeypatch.context() as patched:
        patched.setattr(session_module, "write_new_file", _full)
        with pytest.raises(OSError, match="no space left"):
            sf.init_project(alpha)
    assert not _manifest(alpha).exists()
    with pytest.raises(ProjectBindingError, match="it has an older layout"):
        sf.open_project(alpha)
    sf.init_project(alpha)
    assert isinstance(sf.open_project(alpha), ProjectSession)


@pytest.mark.parametrize(
    "newer",
    [
        _with_version("store", "2-0-0"),
        _with_version("runs", f"{LEDGER_FORMAT}-1-0"),
        _with_version("operations", f"{OPERATION_LOG_FORMAT + 1}-0-0"),
        ProjectManifest(
            store=CURRENT_MANIFEST.store.model_copy(update={"path": "objects"}),
            logs=CURRENT_MANIFEST.logs,
        ),
        ProjectManifest(
            store=CURRENT_MANIFEST.store,
            logs=(*CURRENT_MANIFEST.logs, ManifestPart(name="x", path="x", version="1-0-0")),
        ),
    ],
    ids=["store", "revision", "operations", "place", "part"],
)
def test_a_project_of_a_newer_release_is_refused_and_left_alone(
    tmp_path: Path, newer: ProjectManifest
) -> None:
    sf.init_project(tmp_path)
    data = _write_manifest(tmp_path, newer)
    for call in (sf.open_project, sf.init_project):
        with pytest.raises(ProjectBindingError, match="written by a newer SpectraFit"):
            call(tmp_path)
    assert _manifest(tmp_path).read_bytes() == data


def test_a_newer_addition_is_opened_and_kept(tmp_path: Path) -> None:
    sf.init_project(tmp_path)
    data = _write_manifest(tmp_path, _with_version("store", "1-0-1"))
    sf.open_project(tmp_path)
    sf.init_project(tmp_path)
    assert _manifest(tmp_path).read_bytes() == data


@pytest.mark.parametrize(
    "older",
    [
        _with_version("operations", f"{OPERATION_LOG_FORMAT - 1}-0-0"),
        ProjectManifest(store=CURRENT_MANIFEST.store, logs=CURRENT_MANIFEST.logs[:-1]),
    ],
    ids=["format", "missing"],
)
def test_a_project_of_an_older_layout_is_brought_up_to_date_by_init(
    tmp_path: Path, older: ProjectManifest
) -> None:
    sf.init_project(tmp_path)
    _write_manifest(tmp_path, older)
    with pytest.raises(ProjectBindingError, match="an older SpectraFit made the project"):
        sf.open_project(tmp_path)
    sf.init_project(tmp_path)
    assert _manifest(tmp_path).read_bytes() == dump_envelope(CURRENT_MANIFEST)


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"{}",
        b'{"body":{},"doc_type":"step"}',
        b'{"body":{},"doc_type":"step","schema_version":"1-0-0"}',
        rb'{"body":{},"doc_type":"\ud800","schema_version":"1-0-0"}',
    ],
)
def test_a_damaged_manifest_is_refused_and_never_written_over(tmp_path: Path, data: bytes) -> None:
    sf.init_project(tmp_path)
    _manifest(tmp_path).write_bytes(data)
    for call in (sf.open_project, sf.init_project):
        with pytest.raises(ProjectBindingError, match=r"project\.json cannot be read"):
            call(tmp_path)
    assert _manifest(tmp_path).read_bytes() == data


def test_a_manifest_names_each_part_once_and_with_a_version() -> None:
    with pytest.raises(ValidationError, match="two parts of the manifest have one name"):
        ProjectManifest(store=CURRENT_MANIFEST.store, logs=(CURRENT_MANIFEST.store,))
    with pytest.raises(ValidationError, match="not a SchemaVer"):
        ManifestPart(name="store", path="store", version="1")
    with pytest.raises(ValidationError):
        ManifestPart(name="store", path="../store", version="1-0-0")


def test_a_kept_step_goes_by_its_operation_digest(tmp_path: Path) -> None:
    step = ExpressionCheckStep(expression="x")
    plans = PlanStore(root=tmp_path)
    digest = plans.put(step)
    assert digest == plan_hash(step)
    store = ObjectStore(root=tmp_path)
    assert store.ids() == plans.digests() == (digest,)
    assert store.stored_type(digest) == "step"
    kept = StoredStep(epoch=NUMERICS_EPOCH, kind=step.kind, parameters=step.model_dump(mode="json"))
    assert store.envelope(digest) == dump_envelope(kept)


def test_only_files_named_like_a_step_are_converted(tmp_path: Path) -> None:
    folder = tmp_path / "plans"
    plans = PlanStore(root=tmp_path / "store")
    assert convert_plans(folder, plans) == ()
    folder.mkdir()
    (folder / "notes.json").write_text(json.dumps({"format": 1}))
    assert convert_plans(folder, plans) == ()
    assert (folder / "notes.json").exists()


def test_the_logs_of_a_new_project_are_declared_at_the_start_of_their_format() -> None:
    """The manifest is stored: each log is MODEL-0-0, with the model of its line format."""
    declared = {part.name: part.version for part in CURRENT_MANIFEST.logs}
    assert declared == {
        "runs": f"{LEDGER_FORMAT}-0-0",
        "operations": f"{OPERATION_LOG_FORMAT}-0-0",
        "annotations": "1-0-0",
    }
