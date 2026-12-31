"""What a cleanup keeps: one test per kind of record that can name a document.

`NAMED_BY` holds the decision table. Each row plants two old documents that nothing names, lets one
record of the row's kind name the first, and expects that a cleanup deletes the second alone. The
id is planted by the unit that writes the record where a user can make it; the rest of the project
is empty, so no other record can keep the document.

The second half shows the other side: a record that cannot be read or that this version does not
know refuses the cleanup, and every document stays.
"""

import ast
import hashlib
import importlib
import inspect
import json
import os
import pkgutil
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, TypeAdapter
from tests.fuzz_inputs import edited, isolated, unchanged
from tests.test_dataset_revisions import again
from tests.test_migrated_document_ids import _moved_file, _next_version, _set
from tests.test_project_collections import LOCK, fit, rev
from tests.test_recipe_doors import _fresh_project
from tests.test_verdict_refs import LONG_AGO, _plant, _raw, _Rig

import spectrafit as sf
from spectrafit import project
from spectrafit.errors import SpectraFitError, StoreError
from spectrafit.prep.merge import Merge
from spectrafit.prep.smooth import MovingAverage, Smooth
from spectrafit.project import gc, gc_roots
from spectrafit.project.agent_actions import Proposal
from spectrafit.project.annotations import Annotation, AnnotationLog, DecideQc
from spectrafit.project.claim_ledger import FalsificationRule, NewClaim
from spectrafit.project.collection_steps import MoveMember, NewCollection
from spectrafit.project.commit import commit_result
from spectrafit.project.document_index import INDEX_FILE, refresh_index
from spectrafit.project.gc import DEFAULT_GRACE_SECONDS, collect, plan_gc
from spectrafit.project.gc_roots import RECORD_FOLDERS, STATE_ENTRIES, json_ids, value_ids
from spectrafit.project.gc_roots import _read as read_record
from spectrafit.project.hashing import content_hash, plan_hash
from spectrafit.project.identities import RunId, new_run_id
from spectrafit.project.labels import LABELS_FILE, LabelledSignal
from spectrafit.project.ledger import RunEntry, RunLedger
from spectrafit.project.operations import RENEW_SECONDS
from spectrafit.project.recipe import Lineage, Recipe, RecipeRoot, RecipeStep, lineage_of
from spectrafit.project.registry import REGISTRY
from spectrafit.project.session import (
    ACTIONS_FOLDER,
    CACHE_FOLDER,
    STATE_FOLDER,
    ProjectSession,
    init_project,
    open_project,
)
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import PreparedSignal, RawSignal
from spectrafit.project.watch import WatchedFile, WatchTick
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.schema import Document, canonical_json, parse_json
from spectrafit.steps import Step
from spectrafit.steps.files import PlannedFile
from spectrafit.steps.paths import PathPolicy, ProjectPath

OTHER: Final = "sha256:" + "ee" * 32
"""An id no document of these tests has."""
NOTE_TIME: Final = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)

LINE_FIELDS: Final = TypeAdapter(dict[str, object])

type NameIt = Callable[[_Rig, str], None]


@pytest.fixture
def rig(tmp_path: Path) -> _Rig:
    return _Rig(tmp_path)


def _log(rig: _Rig, step: Step) -> None:
    rig.operations.append(origin="human", step=step)


def _file(rig: _Rig, name: str, data: bytes) -> Path:
    """Write a file into the project.

    Returns:
        Path: The file.
    """
    path = rig.project.project.root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _smooth(source: str) -> Smooth:
    return Smooth(source=source, method=MovingAverage(window=3))


def _by_a_collection(rig: _Rig, target: str) -> None:
    _log(rig, NewCollection(name="fig-2", members=(target,)))


def _by_a_move_into_a_collection(rig: _Rig, target: str) -> None:
    held = rig.store.put(_raw(1.0))
    _log(rig, NewCollection(name="fig-2", members=(held,)))
    _log(rig, MoveMember(collection="fig-2", member=held, to=target))


def _by_a_member_that_was_moved_away(rig: _Rig, target: str) -> None:
    _log(rig, NewCollection(name="fig-2", members=(target,)))
    _log(rig, MoveMember(collection="fig-2", member=target, to=rig.store.put(_raw(1.0))))


def _by_a_claim(rig: _Rig, target: str) -> None:
    rule = FalsificationRule(criterion="aic", margin=2.0)
    _log(rig, NewClaim(name="line", statement="a line", falsification=rule, scope=(target,)))


def _by_a_watch_tick(rig: _Rig, target: str) -> None:
    file = WatchedFile(path="scan.csv", sha256=OTHER, results=(target,))
    _log(rig, WatchTick(folder="raw", files=(file,)))


def _by_an_agent_proposal(rig: _Rig, target: str) -> None:
    step = _smooth(target)
    record = Proposal(
        action=step.kind,
        parameters_json=canonical_json(step.model_dump(mode="json")).decode(),
        input_digest=plan_hash(step),
        rationale="less noise",
        predicted_outcome="a smoother line",
    )
    _log(rig, record)


def _by_a_dataset_revision(rig: _Rig, target: str) -> None:
    rig.operations.append(origin="human", step=_smooth(OTHER), result_ids=(target,))


def _by_a_snapshot(rig: _Rig, target: str) -> None:
    """Copy a snapshot folder from the project that took it, without that project's log."""
    root = rig.project.project.root.with_name("elsewhere")
    root.mkdir()
    init_project(root)
    (root / "uv.lock").write_text(LOCK)
    other = open_project(root, policy=PathPolicy.LOCATE)
    other.store.put(rig.store.fetch(target, REGISTRY))
    sf.snapshot(name="sent", revisions=(target,), project=other)
    folder = "verification/snapshots/sent"
    shutil.copytree(root / folder, rig.project.project.root / folder)


def _by_a_saved_action(rig: _Rig, target: str) -> None:
    step = RecipeStep(kind="smooth", parameters={"reference": target}, inputs=())
    root = RecipeRoot(content_id=OTHER, result_digest=OTHER)
    rig.project.actions.save("clean", Recipe(roots=(root,), steps=(step,)))


def _by_an_earlier_version_of_a_saved_action(rig: _Rig, target: str) -> None:
    _by_a_saved_action(rig, target)
    step = RecipeStep(kind="smooth", parameters={}, inputs=())
    root = RecipeRoot(content_id=OTHER, result_digest=OTHER)
    rig.project.actions.save("clean", Recipe(roots=(root,), steps=(step,)), overwrite=True)


def _by_a_code_proposal(rig: _Rig, target: str) -> None:
    code = f'import spectrafit as sf\n\nsf.fetch("{target}")\n'.encode()
    name = hashlib.sha256(code).hexdigest()
    _file(rig, f"{STATE_FOLDER}/proposals/{name[:2]}/{name}", code)


def _by_a_label(rig: _Rig, target: str) -> None:
    line = LabelledSignal(
        content_id=target, label="fe_foil", column=2, path="scan.csv", read_at="2026-12-21T12:00:00"
    )
    _file(rig, f"{STATE_FOLDER}/{LABELS_FILE}", line.model_dump_json().encode() + b"\n")


def _by_a_dataset_file(rig: _Rig, target: str) -> None:
    _file(rig, "datasets/fe_k.toml", f'revision = "{target}"\n'.encode())


def _by_a_claim_file(rig: _Rig, target: str) -> None:
    _file(rig, "claims/line.toml", f'scope = ["{target}"]\n'.encode())


def _by_a_kept_working_copy(rig: _Rig, target: str) -> None:
    """Record a file with a command, then change it: only an undo still brings the id back."""
    path = _file(rig, "datasets/fe_k.toml", f'revision = "{target}"\n'.encode())
    found = rig.project.take_working_copy()
    rig.operations.recording(found).append(origin="human", step=_smooth(OTHER))
    path.write_bytes(b"revision = 'none'\n")


def _by_a_verification_file(rig: _Rig, target: str) -> None:
    _file(rig, "verification/fe_k.py", f'EXPECTED = "{target}"\n'.encode())


def _by_a_longhand_script(rig: _Rig, target: str) -> None:
    _file(rig, "longhand/fe_k.py", f'RAW = "{target.removeprefix("sha256:")}"\n'.encode())


def _by_an_escaped_id_in_a_json_file(rig: _Rig, target: str) -> None:
    digits = target.removeprefix("sha256:")
    spelled = f"sha256:\\u{ord(digits[0]):04x}{digits[1:]}"
    _file(rig, "verification/evidence.json", f'{{"made_from": "{spelled}"}}'.encode())


def _by_a_recipe_file(rig: _Rig, target: str) -> None:
    _file(rig, "fit.toml", f'[inputs]\nraw = "{target}"\n'.encode())


def _by_a_promoted_procedure(rig: _Rig, target: str) -> None:
    _file(rig, "procedures/my_fit.py", f'SOURCE = "{target}"\n'.encode())


def _by_a_notebook(rig: _Rig, target: str) -> None:
    cell = {"cell_type": "code", "source": [f'sf.fit(source="{target}")\n']}
    _file(rig, "notebooks/fit.ipynb", json.dumps({"cells": [cell]}).encode())


def _by_a_file_a_step_wrote(rig: _Rig, target: str) -> None:
    data = f'{{"made_from": "{target}"}}'.encode()
    _file(rig, "tables/summary.json", data)
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    written = PlannedFile(path="tables/summary.json", size=len(data), sha256=digest)
    rig.operations.append_files(origin="human", step=_smooth(OTHER), files=(written,))


def _by_an_annotation_in_the_project(rig: _Rig, target: str) -> None:
    log = AnnotationLog(path=rig.project.project.root / "notes" / "annotations.jsonl")
    log.append(Annotation(target=target, author="a", created=NOTE_TIME, text="keep"))


def _by_an_annotation_in_a_hidden_folder(rig: _Rig, target: str) -> None:
    log = AnnotationLog(path=rig.project.project.root / ".notes" / "review.jsonl")
    log.append(Annotation(target=target, author="a", created=NOTE_TIME, text="keep"))


def _by_an_annotation_outside_the_project(rig: _Rig, target: str) -> None:
    rig.annotations.append(Annotation(target=target, author="a", created=NOTE_TIME, text="keep"))


def _by_a_qc_decision(rig: _Rig, target: str) -> None:
    _log(rig, DecideQc(target=target, state="passed", author="a", created=NOTE_TIME, reason="ok"))


def _by_a_result_of_the_session(rig: _Rig, target: str) -> None:
    workspace, _ = rig.project.workspace.run(_smooth(target))
    rig.project.replace_workspace(workspace)


def _by_the_step_that_made_a_kept_document(rig: _Rig, target: str) -> None:
    """Keep a document whose step names more than its parents, as an older release could."""
    step = Merge(sources=(OTHER, target), weighting="equal")
    digest = rig.project.plans.put(step)
    made = rig.smooth(rig.read(_raw(1.0)), 5)
    made = made.model_copy(
        update={"operation": made.operation.model_copy(update={"digest": digest})}
    )
    rig.refs.set("heads/kept", rig.store.put(made))


NAMED_BY: Final[tuple[NameIt, ...]] = (
    _by_a_collection,
    _by_a_move_into_a_collection,
    _by_a_member_that_was_moved_away,
    _by_a_claim,
    _by_a_watch_tick,
    _by_an_agent_proposal,
    _by_a_dataset_revision,
    _by_a_snapshot,
    _by_a_saved_action,
    _by_an_earlier_version_of_a_saved_action,
    _by_a_code_proposal,
    _by_a_label,
    _by_a_dataset_file,
    _by_a_claim_file,
    _by_a_kept_working_copy,
    _by_a_verification_file,
    _by_a_longhand_script,
    _by_a_file_a_step_wrote,
    _by_an_annotation_in_the_project,
    _by_an_annotation_in_a_hidden_folder,
    _by_an_escaped_id_in_a_json_file,
    _by_a_recipe_file,
    _by_a_promoted_procedure,
    _by_a_notebook,
    _by_an_annotation_outside_the_project,
    _by_a_qc_decision,
    _by_a_result_of_the_session,
    _by_the_step_that_made_a_kept_document,
)


@pytest.mark.parametrize("name_it", NAMED_BY, ids=lambda fn: fn.__name__.removeprefix("_by_"))
def test_a_document_only_this_record_names_survives_a_cleanup(rig: _Rig, name_it: NameIt) -> None:
    named, unnamed = _plant(rig, 3.0), _plant(rig, 4.0)
    assert set(rig.plan().delete) == {named, unnamed}
    name_it(rig, named)
    plan = rig.plan()
    assert plan.delete == (unnamed,)
    assert rig.collect(plan) == (unnamed,)
    assert rig.store.contains(named)


def test_a_project_used_through_its_doors_is_cleaned_up_without_a_refusal(tmp_path: Path) -> None:
    """Nothing the doors record is taken for unknown, and nothing they made or named is listed."""
    session, ids = _fresh_project(tmp_path, "used")
    root = session.project.root
    (root / "uv.lock").write_text(LOCK)
    (root / "datasets").mkdir()
    (root / "datasets" / "a.toml").write_text("name = 'a'\n")
    revision = rev(session, ids["a"], 3)
    result = fit(session, ids["a"])
    sf.commit(
        target=sf.merge(sources=(ids["a"], ids["b"]), project=session).content_id, project=session
    )
    sf.new_collection(name="fig-2", members=(revision, result), project=session)
    sf.snapshot(name="sent", collection="fig-2", project=session)
    sf.propose_code(code="x = 1\n", missing_kind="none", project=session)
    (root / "datasets" / "a.toml").write_text("name = 'b'\n")
    sf.undo(project=session)
    session.actions.save("clean", _recipe(session, result))
    for content_id in session.store.ids():
        os.utime(session.store.object_path(content_id), (LONG_AGO, LONG_AGO))
    unnamed = session.store.put(_raw(9.0))
    os.utime(session.store.object_path(unnamed), (LONG_AGO, LONG_AGO))
    fresh = again(session)
    plan = plan_gc(fresh, annotations=())
    never_used = {ids[name] for name in ids} - set(plan.roots)
    assert set(plan.delete) == {unnamed} | never_used
    assert {ids["a"], ids["b"], result} <= set(plan.keep)
    assert set(plan.keep) == set(session.store.ids()) - set(plan.delete)


def test_a_signal_of_a_recorded_read_survives_although_no_record_holds_its_id(
    rig: _Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The line of a read names its file, not the signals: without a header they have no label."""
    planted = _plant(rig)
    rows = "\n".join(f"{7100 + n},{n % 5}" for n in range(20))
    _file(rig, "scan.csv", rows.encode() + b"\n")
    options = ColumnsOptions(
        table=TableFormat(delimiter=",", header_rows=0), axis_unit="eV", value_unit="a.u."
    )
    path = ProjectPath.model_validate("scan.csv")
    made = sf.read(path=path, options=options, project=rig.project).content_ids
    for content_id in made:
        os.utime(rig.store.object_path(content_id), (LONG_AGO, LONG_AGO))
        for record in (tmp_path / "project" / STATE_FOLDER).glob("*.jsonl"):
            assert content_id not in record.read_text()
    rig.project = again(rig.project)
    plan = rig.plan()
    assert plan.delete == (planted,)
    assert set(made) <= set(plan.keep)
    _next_version(monkeypatch, RawSignal, _moved_file)
    assert rig.plan().delete == (planted,)


def test_the_document_index_keeps_nothing(rig: _Rig) -> None:
    """The index is rebuilt from the store, so what it lists is not in use for that reason."""
    planted = _plant(rig)
    refresh_index(rig.project)
    index = rig.project.project.root / STATE_FOLDER / CACHE_FOLDER / INDEX_FILE
    assert planted.encode() in index.read_bytes()
    assert rig.plan().delete == (planted,)


def _recipe(session: ProjectSession, content_id: str) -> Recipe:
    found = lineage_of(session.fetch(content_id), session.workspace)
    assert isinstance(found, Lineage)
    return found.recipe


def _state_file(name: str, data: bytes) -> Callable[[_Rig], None]:
    def write(rig: _Rig) -> None:
        _file(rig, f"{STATE_FOLDER}/{name}", data)

    return write


def _edited_line(edit: Callable[[dict[str, object]], None]) -> Callable[[_Rig], None]:
    """Give a damage that rewrites the one line of the operation log.

    Returns:
        Callable[[_Rig], None]: The damage.
    """

    def write(rig: _Rig) -> None:
        _log(rig, _smooth(OTHER))
        line = LINE_FIELDS.validate_json(rig.operations.path.read_bytes())
        edit(line)
        rig.operations.path.write_text(json.dumps(line) + "\n", encoding="utf-8")

    return write


def _a_run_the_ledger_lost(rig: _Rig) -> None:
    rig.operations.append(origin="human", step=_smooth(OTHER), run_id=new_run_id())


def _a_stored_run_without_its_object(rig: _Rig) -> None:
    rig.runs.append(RunEntry(run_id=new_run_id(), status="stored", content_id=OTHER))


def _a_ref_without_its_object(rig: _Rig) -> None:
    rig.refs.set("heads/best", OTHER)


def _a_parent_the_store_lost(rig: _Rig) -> None:
    raw = rig.read(_raw(1.0))
    rig.refs.set("heads/best", rig.store.put(rig.smooth(raw, 5)))
    rig.store.object_path(raw).unlink()


def _a_changed_snapshot(rig: _Rig) -> None:
    held = rig.store.put(_raw(1.0))
    _by_a_snapshot(rig, held)
    path = rig.project.project.root / "verification/snapshots/sent/revisions.jsonl"
    path.write_bytes(path.read_bytes().replace(b"eV", b"mV", 1))


def _an_action_with_an_unknown_step(rig: _Rig) -> None:
    step = RecipeStep(kind="from_the_future", parameters={}, inputs=())
    root = RecipeRoot(content_id=OTHER, result_digest=OTHER)
    rig.project.actions.save("clean", Recipe(roots=(root,), steps=(step,)))


def _a_changed_action(rig: _Rig) -> None:
    _by_a_saved_action(rig, OTHER)
    path = rig.project.project.root / STATE_FOLDER / ACTIONS_FOLDER / "clean" / "v1.json"
    path.write_bytes(path.read_bytes().replace(b"ee", b"dd", 1))


def _a_working_copy_that_is_gone(rig: _Rig) -> None:
    _by_a_kept_working_copy(rig, OTHER)
    shutil.rmtree(rig.project.working_copy_blobs)


def _a_linked_record_folder(rig: _Rig) -> None:
    (rig.project.project.root / "verification").symlink_to(rig.store.root / "nowhere")


def _a_dangling_shard(rig: _Rig) -> None:
    _by_a_watch_tick(rig, OTHER)
    (rig.store.root / "objects" / "ee").symlink_to(rig.store.root / "nowhere")


def _a_dangling_object_a_record_names(rig: _Rig) -> None:
    held = rig.store.put(_raw(1.0))
    _by_a_collection(rig, held)
    path = rig.store.object_path(held)
    path.unlink()
    path.symlink_to(rig.store.root / "nowhere")


def _a_linked_store(rig: _Rig) -> None:
    """Point the objects of this project at those of another one."""
    objects = rig.store.root / "objects"
    elsewhere = rig.project.project.root.with_name("objects-of-another-project")
    objects.rename(elsewhere)
    objects.symlink_to(elsewhere, target_is_directory=True)


def _a_damaged_object_nobody_names(rig: _Rig) -> None:
    path = rig.store.object_path(_plant(rig, 5.0))
    path.write_bytes(path.read_bytes()[:-5])


def _a_changed_plan_of_a_kept_document(rig: _Rig) -> None:
    raw = rig.read(_raw(1.0))
    made = rig.smooth(raw, 5)
    rig.refs.set("heads/best", rig.store.put(made))
    rig.project.plans.put(Smooth(source=raw, method=MovingAverage(window=5)))
    path = rig.store.object_path(made.operation.digest)
    path.write_bytes(path.read_bytes().replace(b'"window":5', b'"window":7'))


def _a_torn_note_in_the_project(rig: _Rig) -> None:
    _file(rig, "notes.jsonl", b'{"body":{"author":"a","target":"sha256:ab')


UNREADABLE: Final[Mapping[str, tuple[str, Callable[[_Rig], None]]]] = {
    "an unknown entry of the state folder": (
        "this version does not know",
        _state_file("bookmarks.jsonl", b"{}\n"),
    ),
    "an operation of an unknown kind": (
        "is of a kind this version does not know",
        _edited_line(lambda line: line.update(kind="later")),
    ),
    "an operation of a newer format": (
        "line 1 is not a valid entry",
        _edited_line(lambda line: line.update(format=99)),
    ),
    "changed parameters of an operation": (
        "do not match its digest",
        _edited_line(lambda line: line.update(parameters_json='{"source":"none"}')),
    ),
    "a removed line of the operation log": (
        "is numbered 2",
        _edited_line(lambda line: line.update(operation_id=2)),
    ),
    "a collected document the store lost": (
        "no longer holds it",
        lambda rig: _log(rig, NewCollection(name="fig-2", members=(OTHER,))),
    ),
    "a store behind a link": ("object store is a link", _a_linked_store),
    "a run the ledger lost": ("the run ledger does not hold", _a_run_the_ledger_lost),
    "a stored run without its object": ("no longer holds it", _a_stored_run_without_its_object),
    "a ref without its object": ("no longer holds it", _a_ref_without_its_object),
    "a parent the store lost": ("no longer holds it", _a_parent_the_store_lost),
    "a damaged label index": ("no label entry", _state_file(LABELS_FILE, b'{"label": 1}\n')),
    "a changed snapshot": ("the snapshot 'sent' cannot be read", _a_changed_snapshot),
    "a saved action with an unknown step": ("from_the_future", _an_action_with_an_unknown_step),
    "a changed saved action": ("do not match its digest", _a_changed_action),
    "a stray file among the actions": (
        "no saved action",
        _state_file("actions/clean/v2.toml", b""),
    ),
    "a stray file among the proposals": ("no proposal", _state_file("proposals/ab/code.py", b"")),
    "a working copy that is gone": ("the kept copy of", _a_working_copy_that_is_gone),
    "a linked record folder": ("verification is a link", _a_linked_record_folder),
    "a dangling folder of the store": ("cannot tell whether it holds", _a_dangling_shard),
    "a dangling object a record names": (
        "the store cannot tell whether it holds",
        _a_dangling_object_a_record_names,
    ),
    "a damaged object nobody names": ("is damaged", _a_damaged_object_nobody_names),
    "a changed step of a kept document": (
        "sha256:[0-9a-f]{64} is damaged",
        _a_changed_plan_of_a_kept_document,
    ),
    "a torn note in the project": ("annotation log is cut short", _a_torn_note_in_the_project),
    "refs that are no folder": ("refs folder cannot be listed", _state_file("refs", b"")),
}
"""What a cleanup cannot read or does not know, by name: the words of the refusal, the damage."""


@pytest.mark.parametrize(("reason", "damage"), UNREADABLE.values(), ids=UNREADABLE)
def test_what_a_cleanup_cannot_read_refuses_it_and_deletes_nothing(
    rig: _Rig, reason: str, damage: Callable[[_Rig], None]
) -> None:
    _plant(rig)
    plan = rig.plan()
    damage(rig)
    before = rig.store.ids()
    with pytest.raises(SpectraFitError, match=reason):
        rig.plan()
    with pytest.raises(SpectraFitError, match=reason):
        rig.collect(plan)
    assert rig.store.ids() == before


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs folder permissions")
@pytest.mark.parametrize("place", ["store/objects/{shard}", "actions", "working-copy"])
def test_a_folder_this_user_may_not_list_refuses_a_cleanup(rig: _Rig, place: str) -> None:
    planted = _plant(rig)
    shard = rig.store.object_path(planted).parent.name
    folder = rig.project.project.root / STATE_FOLDER / place.format(shard=shard)
    folder.mkdir(exist_ok=True)
    folder.chmod(0)
    try:
        with pytest.raises(SpectraFitError, match="cannot be listed"):
            rig.plan()
    finally:
        folder.chmod(0o755)
    assert rig.store.contains(planted)


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs folder permissions")
def test_a_kept_step_this_user_may_not_look_at_refuses_a_cleanup(rig: _Rig) -> None:
    named = _plant(rig)
    _by_the_step_that_made_a_kept_document(rig, named)
    (digest,) = rig.project.plans.digests()
    rig.store.object_path(digest).chmod(0)
    try:
        with pytest.raises(SpectraFitError, match=r"object .* cannot be read"):
            rig.plan()
    finally:
        rig.store.object_path(digest).chmod(0o644)


@pytest.mark.parametrize("line_format", [1, 6])
def test_a_document_a_recorded_step_made_survives_although_the_line_names_no_result(
    rig: _Rig, line_format: int
) -> None:
    """Releases before format 3 did not record result ids; the document names its step instead."""
    planted = _plant(rig)
    raw = rig.read(_raw(1.0))
    step = Smooth(source=raw, method=MovingAverage(window=5))
    made = rig.store.put(rig.run(step))
    os.utime(rig.store.object_path(made), (LONG_AGO, LONG_AGO))
    assert made in rig.plan().delete
    _log(rig, step)
    line = LINE_FIELDS.validate_json(rig.operations.path.read_bytes())
    line["format"] = line_format
    if line_format == 1:
        for name in ("author", "door", "result_ids", "files", "proposal_id", "working_copy"):
            del line[name]
    rig.operations.path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    plan = rig.plan()
    assert plan.delete == (planted,)
    assert made in plan.keep


def test_a_migrated_document_in_a_linked_folder_of_the_store_keeps_its_inputs(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    raw = _plant(rig)
    made = rig.store.put(rig.smooth(rig.read(_raw(9.0)), 5))
    shard = rig.store.object_path(made).parent
    assert shard != rig.store.object_path(raw).parent
    shard.rename(tmp_path / "moved")
    shard.symlink_to(tmp_path / "moved", target_is_directory=True)
    _next_version(monkeypatch, PreparedSignal, _set("value_unit", "counts"))
    view = content_hash(rig.store.get_any(made, REGISTRY).document)
    rig.operations.append(origin="human", step=_smooth(OTHER), result_ids=(view,))
    assert rig.plan().delete == ()


def test_a_named_annotation_log_that_is_not_there_refuses_a_cleanup(rig: _Rig) -> None:
    gone = AnnotationLog(path=rig.annotations.path.with_name("unmounted.jsonl"))
    with pytest.raises(SpectraFitError, match="is not there"):
        plan_gc(rig.project, annotations=(gone,))


def test_a_removed_snapshot_or_recorded_file_does_not_refuse_a_cleanup(rig: _Rig) -> None:
    planted = _plant(rig)
    _by_a_file_a_step_wrote(rig, OTHER)
    (rig.project.project.root / "tables" / "summary.json").unlink()
    assert rig.plan().delete == (planted,)


def _migrated(monkeypatch: pytest.MonkeyPatch, rig: _Rig, content_id: str) -> str:
    """Read raw signals as a release whose migration changes their body.

    Returns:
        str: The id the stored document reads as now.
    """
    _next_version(monkeypatch, RawSignal, _moved_file)
    return content_hash(rig.store.get_any(content_id, REGISTRY).document)


@pytest.mark.parametrize("which", ["stored", "view"])
def test_a_migrated_document_is_kept_under_either_of_its_ids(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    named, unnamed = _plant(rig, 3.0), _plant(rig, 4.0)
    view = _migrated(monkeypatch, rig, named)
    assert view != named
    assert not rig.store.contains(view)
    _by_a_collection(rig, named if which == "stored" else view)
    plan = rig.plan()
    assert (plan.keep, plan.delete) == ((named,), (unnamed,))
    assert rig.collect(plan) == (unnamed,)
    assert content_hash(rig.store.fetch(named, REGISTRY)) == view


def test_a_run_recorded_under_the_id_it_reads_as_is_not_taken_for_lost(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    named = _plant(rig, 3.0)
    view = _migrated(monkeypatch, rig, named)
    rig.runs.append(RunEntry(run_id=new_run_id(), status="stored", content_id=view))
    assert rig.plan().keep == (named,)


def test_an_id_only_the_migrated_document_names_is_kept(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    holder, child = _plant(rig, 3.0), _plant(rig, 4.0)
    rig.refs.set("heads/holder", holder)
    assert rig.plan().delete == (child,)
    _next_version(monkeypatch, RawSignal, _set("value_unit", child))
    assert rig.plan().delete == ()


def test_a_renewed_object_is_young_again(rig: _Rig) -> None:
    planted = _plant(rig)
    assert rig.plan(grace_seconds=60.0).delete == (planted,)
    data = rig.store.object_path(planted).read_bytes()
    assert rig.store.renew(planted)
    assert rig.plan(grace_seconds=60.0).too_young == (planted,)
    assert rig.store.object_path(planted).read_bytes() == data
    assert not rig.store.renew(OTHER)


def test_an_object_renewed_after_the_last_look_at_the_records_stays(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    planted = _plant(rig)
    plan = rig.plan()

    def renewed_after(*arguments: Path, **options: float) -> gc.GcPlan:
        del arguments, options
        assert rig.store.renew(planted)
        return plan

    monkeypatch.setattr(gc, "plan_gc", renewed_after)
    assert plan.delete == (planted,)
    assert collect(rig.project, plan, annotations=(), grace_seconds=60.0, exclusive=True) == ()
    assert rig.store.contains(planted)


def test_an_object_a_commit_renews_at_the_moment_of_deletion_comes_back(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The commit renews the file after the cleanup looked at its age and before it is gone."""
    planted = _plant(rig)
    data = rig.store.object_path(planted).read_bytes()
    plan = rig.plan()
    delete = ObjectStore.delete

    def renewed_first(store: ObjectStore, content_id: str, *, older_than: float) -> bool:
        assert store.renew(content_id)
        return delete(store, content_id, older_than=older_than)

    monkeypatch.setattr(ObjectStore, "delete", renewed_first)
    assert collect(rig.project, plan, annotations=(), grace_seconds=60.0, exclusive=True) == ()
    assert rig.store.object_path(planted).read_bytes() == data
    assert len(list(rig.store.object_path(planted).parent.iterdir())) == 1


@pytest.mark.parametrize("grace", [0.0, 60.0, 1199.0, float("nan")])
def test_a_short_grace_period_needs_the_word_that_nothing_else_runs(
    rig: _Rig, grace: float
) -> None:
    """A commit renews only files older than `RENEW_SECONDS`, so a shorter period races with it."""
    planted = _plant(rig)
    plan = rig.plan()
    assert plan.delete == (planted,)
    with pytest.raises(StoreError, match="can delete what a running commit needs"):
        collect(rig.project, plan, annotations=(), grace_seconds=grace)
    assert rig.store.contains(planted)
    assert collect(rig.project, plan, annotations=(), grace_seconds=1200.0) == (planted,)


def test_an_object_another_cleanup_removed_meanwhile_is_no_error(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    planted = _plant(rig)
    plan = rig.plan()
    listed = ObjectStore.ids

    def removed_after(store: ObjectStore) -> tuple[str, ...]:
        found = tuple(listed(store))
        store.object_path(planted).unlink(missing_ok=True)
        return found

    monkeypatch.setattr(ObjectStore, "ids", removed_after)
    assert collect(rig.project, plan, annotations=()) == ()


def test_a_step_that_only_names_an_old_document_makes_it_young(rig: _Rig) -> None:
    planted = _plant(rig)
    sf.new_collection(name="fig-2", members=(planted,), project=rig.project)
    rig.operations.path.unlink()
    assert plan_gc(again(rig.project), annotations=(), grace_seconds=60.0).too_young == (planted,)


@pytest.mark.parametrize(
    ("older_than", "removed"), [(999.0, False), (1000.0, True), (1001.0, True)]
)
def test_a_file_is_deleted_up_to_the_time_given_and_put_back_beyond_it(
    rig: _Rig, older_than: float, *, removed: bool
) -> None:
    planted = _plant(rig)
    path = rig.store.object_path(planted)
    data = path.read_bytes()
    os.utime(path, (1000.0, 1000.0))
    assert rig.store.delete(planted, older_than=older_than) is removed
    assert path.exists() is not removed
    assert removed or path.read_bytes() == data
    assert list(path.parent.glob(".*")) == []


@pytest.mark.parametrize(("older_by", "renewed"), [(-1.0, False), (0.0, False), (1.0, True)])
def test_a_commit_renews_a_document_it_names_only_past_the_limit(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch, older_by: float, *, renewed: bool
) -> None:
    """A document of exactly `RENEW_SECONDS` stays; the default grace is longer than that."""
    assert RENEW_SECONDS < DEFAULT_GRACE_SECONDS
    planted = _plant(rig)
    clock = LONG_AGO + RENEW_SECONDS + older_by
    with monkeypatch.context() as patch:
        patch.setattr(time, "time", lambda: clock)
        sf.new_collection(name="fig-2", members=(planted,), project=rig.project)
    assert (rig.store.object_path(planted).stat().st_mtime != LONG_AGO) is renewed


def test_a_grace_period_that_is_no_number_is_refused_and_an_endless_one_keeps_all(
    rig: _Rig,
) -> None:
    planted = _plant(rig)
    with pytest.raises(SpectraFitError, match="negative or no number"):
        rig.plan(grace_seconds=float("nan"))
    plan = rig.plan(grace_seconds=float("inf"))
    assert (plan.delete, plan.too_young) == ((), (planted,))


def test_a_cleanup_during_a_commit_deletes_nothing_the_commit_reuses(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every document of the commit is stored and old already; the cleanup runs before the line."""
    raw = rig.read(_raw(1.0))
    made = rig.smooth(raw, 5)
    rig.store.put(made)
    for content_id in rig.store.ids():
        os.utime(rig.store.object_path(content_id), (LONG_AGO, LONG_AGO))
    assert set(rig.plan(grace_seconds=60.0).delete) == {raw, content_hash(made)}
    seen: list[tuple[str, ...]] = []
    append = RunLedger.append

    def cleaned_first(ledger: RunLedger, entry: RunEntry) -> RunEntry:
        seen.append(rig.plan(grace_seconds=60.0).delete)
        return append(ledger, entry)

    monkeypatch.setattr(RunLedger, "append", cleaned_first)

    def storing(_run: RunId, write: Callable[[], None]) -> None:
        seen.append(tuple(i for i in rig.plan(grace_seconds=60.0).delete if i == raw))
        write()

    assert commit_result(made, rig.workspace, rig.ledger, storing=storing).stored
    assert seen == [(), ()]


def _nested(content_id: str, depth: int, *, escaped: bool) -> bytes:
    """Write an id into JSON that is kept as text inside JSON, some levels deep.

    Returns:
        bytes: The JSON.
    """
    text = json.dumps({"a": ["x", {"b": content_id}]})
    if escaped:
        text = text.replace("sha256:", "sha256\\u003a")
    for _ in range(depth):
        text = json.dumps({"parameters_json": text})
    return text.encode()


@given(
    digits=st.text("0123456789abcdef", min_size=64, max_size=64),
    depth=st.integers(0, 5),
    escaped=st.booleans(),
)
def test_an_id_is_found_at_every_depth_and_spelling(
    digits: str, depth: int, *, escaped: bool
) -> None:
    content_id = "sha256:" + digits
    data = _nested(content_id, depth, escaped=escaped)
    assert json_ids(data) == {content_id}
    assert value_ids(parse_json(data)) == {content_id}


SEED: Final = Path(__file__).parent / "fuzz-seeds" / "operation_log" / "accepted-and-rejected.jsonl"


@isolated
def _ids_or_value_error(data: bytes) -> None:
    try:
        found = json_ids(data)
    except ValueError:
        return
    assert all(len(content_id) == len(OTHER) for content_id in found)


@pytest.mark.fuzz
@given(data=st.binary(max_size=400))
def test_json_ids_reads_raw_bytes_or_raises_a_value_error(data: bytes) -> None:
    _ids_or_value_error(data)


@pytest.mark.fuzz
@given(draw=st.data())
def test_json_ids_reads_an_edited_line_or_raises_a_value_error(draw: st.DataObject) -> None:
    line = draw.draw(st.sampled_from(SEED.read_bytes().splitlines()))
    start = draw.draw(st.integers(0, len(line)))
    end = draw.draw(st.integers(start, min(len(line), start + 20)))
    _ids_or_value_error(line[:start] + draw.draw(st.binary(max_size=20)) + line[end:])


@isolated
def _record_or_store_error(data: bytes) -> None:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "runs.jsonl"
        path.write_bytes(data)
        with unchanged(Path(folder)):
            try:
                found = read_record(path, "runs.jsonl")
            except StoreError:
                return
        assert found == data


@pytest.mark.fuzz
@given(data=st.binary(max_size=400))
def test_a_record_file_of_raw_bytes_is_read_or_refused(data: bytes) -> None:
    _record_or_store_error(data)


@pytest.mark.fuzz
@given(draw=st.data())
def test_an_edited_record_file_is_read_or_refused(draw: st.DataObject) -> None:
    _record_or_store_error(draw.draw(edited((SEED.read_bytes(),))))


def _state_names() -> set[str]:
    """Find in the source every name that is joined to the state folder.

    Returns:
        set[str]: The names of the entries, such as ``runs.jsonl``.
    """
    found: set[str] = set()
    package = Path(project.__file__).parent
    for path in package.rglob("*.py"):
        module = importlib.import_module(f"spectrafit.project.{path.stem}")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names: list[ast.expr] = []
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                left = ast.unparse(node.left)
                if left == "state" or left.endswith("STATE_FOLDER"):
                    names = [node.right]
            elif isinstance(node, ast.Call) and [ast.unparse(a) for a in node.args[:1]] == [
                "STATE_FOLDER"
            ]:
                names = node.args[1:2]
            for name in names:
                if isinstance(name, ast.Name) and hasattr(module, name.id):
                    found.add(getattr(module, name.id))
                elif isinstance(name, ast.Constant):
                    found.add(str(name.value))
    return found


@pytest.mark.structural
def test_every_entry_of_the_state_folder_has_a_decision() -> None:
    """A new store or log in ``.spectrafit`` fails here until `STATE_ENTRIES` says what it means."""
    found = _state_names()
    assert found == {name for name, role in STATE_ENTRIES.items() if role != "none"}


LINE: Final = "computed; what is recorded of it is a line of the operation log, a root"
INSIDE: Final = "part of a stored document, whose envelope the walk scans"
COMPUTED: Final = "an answer or a value in memory, never written to a project"
FILE_HASH: Final = "the digest of a raw file, not a document"

DECIDED: Final[Mapping[str, str]] = {
    "agent_actions.ActionPlan": LINE,
    "annotations.QcStatus": LINE,
    "claim_ledger.ClaimVerdict": LINE,
    "claim_ledger.JudgedClaim": LINE,
    "claim_ledger._Run": COMPUTED,
    "claims.Claim": LINE,
    "claims.MemberOutcome": LINE,
    "claims.MemberStatus": COMPUTED,
    "collection_steps.Collection": LINE,
    "commit_step.Candidate": COMPUTED,
    "commit_step.CommitCandidate": COMPUTED,
    "dataset_revisions.DatasetRev": LINE,
    "document_index.DocumentRecord": "the index and a snapshot's provenance; the snapshot is read",
    "document_index.DocumentSearch": COMPUTED,
    "document_index._Entry": "the index, which is rebuilt from the store",
    "inventory.RunRow": COMPUTED,
    "labels.LabelledSignal": "labels.jsonl, a root",
    "ledger.RunEntry": "runs.jsonl, a root",
    "ledger.RunFlag": "runs.jsonl, a root",
    "metadata.Note": INSIDE,
    "operation_log.Operation": "operations.jsonl, a root",
    "operations.ReadSignals": LINE,
    "operations._Run": COMPUTED,
    "paths.CopyOffer": FILE_HASH,
    "paths.InsideProject": FILE_HASH,
    "paths.OutsideProject": FILE_HASH,
    "recipe.BrokenLineage": COMPUTED,
    "recipe.Lineage": COMPUTED,
    "recipe.RecipeRoot": "a recipe; a saved action drops the root it starts from",
    "replay.ReplayReport": COMPUTED,
    "replay.ReplayRequest": COMPUTED,
    "replay_step.RebuiltRun": LINE,
    "sameness.SamenessCheck": COMPUTED,
    "saved_actions.ActionRun": "returned to the caller; the project keeps no record of it",
    "seed_only.SeedOnlyId": COMPUTED,
    "selection.Candidate": COMPUTED,
    "selection.Selection": COMPUTED,
    "selection._Mistyped": COMPUTED,
    "snapshots.FrozenRevision": "verification/snapshots, a root",
    "staleness.Origin": COMPUTED,
    "staleness.StateOfRun": COMPUTED,
    "staleness.Supersession": LINE,
    "tiers.CurveBand": INSIDE,
    "tiers.JointSpectrum": INSIDE,
    "tiers.OperationRef": INSIDE,
    "tiers.ResultRow": INSIDE,
    "tiers.SourceFile": INSIDE,
    "watch.Decision": COMPUTED,
    "watch.SubmitOutcome": COMPUTED,
    "watch.WatchedFile": LINE,
}
"""Where each model of the project unit with a content id ends up. A step needs no row, since its
parameters stand in the operation log, and neither does a document, since the walk scans it."""


def _models_with_a_content_id() -> set[str]:
    found: set[str] = set()
    for info in pkgutil.iter_modules(project.__path__):
        module = importlib.import_module(f"spectrafit.project.{info.name}")
        for name, model in inspect.getmembers(module, inspect.isclass):
            if model.__module__ != module.__name__ or not issubclass(model, BaseModel):
                continue
            fields = (str(field.annotation) for field in model.model_fields.values())
            if not issubclass(model, Step | Document) and any("ContentHash" in f for f in fields):
                found.add(f"{info.name}.{name}")
    return found


@pytest.mark.structural
def test_every_model_that_holds_a_content_id_has_a_decision() -> None:
    """A new record model fails here until someone decides how a cleanup learns what it names."""
    assert _models_with_a_content_id() == set(DECIDED)


def test_the_names_of_the_record_folders_are_those_the_report_unit_writes() -> None:
    longhand = importlib.import_module("spectrafit.report.longhand.emit").LONGHAND_FOLDER
    verification = importlib.import_module("spectrafit.report.verify").VERIFICATION_FOLDER
    assert set(RECORD_FOLDERS) == {longhand, verification}
    assert gc_roots.project_roots is gc.project_roots
