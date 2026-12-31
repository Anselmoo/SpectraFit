"""A document whose same-MODEL migration changes its body keeps its stored id.

Parents, recipes and ledger lines were written with the id a document was stored under. Reading it
through a migration step gives a document that hashes to another id. These
tests store a project under the version before such a step, then read it under the version
after: an old recipe replays to the recorded ids and answer, the verification plan finds the
committed result, and the Longhand export finds the ledger line.

No real type has a step yet, so `_next_version` plants one. A new Python process would not have
it, so the fresh replay of a commit runs in this process, through the JSON a fresh one reads.
The expected ids are taken with `hashlib` and `rfc8785` from bodies edited here, not with the
code under test.
"""

import copy
import hashlib
import shutil
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import pytest
import rfc8785
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, JsonValue
from tests.longhand_project import (
    MODEL,
    OPERATION,
    Fitted,
    Project,
    make_project,
    run_file,
    save,
)

from spectrafit.errors import StoreError
from spectrafit.fitting import (
    FitRequest,
    FitResult,
    fit_data_from_signal,
    fit_spectrum,
    modelled_result,
)
from spectrafit.fitting.fit_step import Fit
from spectrafit.prep.base import PrepInputError
from spectrafit.prep.interpolation import UniformAxis
from spectrafit.prep.merge import Merge
from spectrafit.prep.regrid import Regrid
from spectrafit.prep.smooth import MovingAverage, Smooth
from spectrafit.project import replay
from spectrafit.project.commit import commit_result
from spectrafit.project.csv_export import export_parameters_csv
from spectrafit.project.hashing import content_hash, is_known_by, known_under, stored_id
from spectrafit.project.identities import new_run_id
from spectrafit.project.ledger import RunEntry, RunFlag, RunLedger
from spectrafit.project.metadata import Metadata, MetaItem
from spectrafit.project.recipe import (
    Lineage,
    LineageError,
    PlanStore,
    Workspace,
    document_of,
    lineage_of,
)
from spectrafit.project.registry import REGISTRY
from spectrafit.project.replay import replay_recipe
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import ModelledResult, PreparedSignal, RawSignal, SourceFile
from spectrafit.report.longhand.export import export_longhand, plan_longhand
from spectrafit.report.longhand.program import LonghandPlan, LonghandRefusedError, api_program
from spectrafit.report.verify import (
    EXIT_VERIFIED,
    VerificationPlan,
    VerificationRefusedError,
    build_verification_plan,
    close_report,
    verification_files,
    verify_plan,
)
from spectrafit.schema import Document, MigrationChain, MigrationStep, canonical_json, dump_body

pytestmark = [
    pytest.mark.xdist_group("migrated-project"),  # one worker, so `template` is built once
]

type Body = dict[str, JsonValue]
type Edit = Callable[[Body], Body]

OTHER_ID: Final = "sha256:" + "ab" * 32


def _set(field: str, value: JsonValue) -> Edit:
    """Give a migration that writes one top-level field of a body.

    Returns:
        Edit: The migration.
    """

    def edit(body: Body) -> Body:
        return {**body, field: value}

    return edit


def _moved_file(body: Body) -> Body:
    """Rename the source file a raw signal records; no prepared signal copies it.

    Returns:
        Body: The edited body.
    """
    source = body["source"]
    assert isinstance(source, dict)
    return {**body, "source": {**source, "path": "archive/fe_k.dat"}}


def _without_metadata(body: Body) -> Body:
    """Drop the metadata of a signal.

    Returns:
        Body: The edited body.
    """
    return {name: value for name, value in body.items() if name != "metadata"}


def _regrid_again(body: Body) -> Body:
    """Give the operation ``resample`` its present name.

    Returns:
        Body: The edited body.
    """
    operation = body["operation"]
    assert isinstance(operation, dict)
    name = "regrid" if operation["name"] == "resample" else operation["name"]
    return {**body, "operation": {**operation, "name": name}}


def _hand_id(doc_type: str, body: Mapping[str, JsonValue], model: int = 1) -> str:
    """Hash a body by hand as a content id, at the MODEL given.

    Returns:
        str: The content id.
    """
    preimage = f"spectrafit/content/v1\n{doc_type}\n{model}\n".encode() + rfc8785.dumps(dict(body))
    return "sha256:" + hashlib.sha256(preimage).hexdigest()


def _hand_answer(doc_type: str, body: Mapping[str, JsonValue]) -> str:
    """Hash a body as an answer, without MODEL.

    Returns:
        str: The ResultDigest.
    """
    preimage = f"spectrafit/result/v1\n{doc_type}\n".encode() + rfc8785.dumps(dict(body))
    return "sha256:" + hashlib.sha256(preimage).hexdigest()


class _ThisProcess:
    """Stands for `subprocess` in the replay module: `replay_fresh` builds the real request.

    Attributes:
        TimeoutExpired (type[subprocess.TimeoutExpired]): The real exception.
    """

    TimeoutExpired = subprocess.TimeoutExpired

    @staticmethod
    def run(
        argv: list[str],
        *,
        input: bytes,  # noqa: A002  # the name subprocess.run has
        capture_output: bool,
        timeout: float,
        check: bool,
    ) -> subprocess.CompletedProcess[bytes]:
        """Run the replay entry point on the bytes a fresh process would read.

        Returns:
            subprocess.CompletedProcess[bytes]: What the fresh process would give.
        """
        assert argv[1:] == ["-I", "-m", "spectrafit.project._replay"]
        assert (capture_output, check, timeout > 0.0) == (True, False, True)
        code, out, err = replay.main(input)
        return subprocess.CompletedProcess(argv, code, out.encode(), err.encode())


def _next_version(monkeypatch: pytest.MonkeyPatch, model: type[Document], migrate: Edit) -> None:
    """Run this process as the release whose ``model`` has one more ADDITION and a step to it.

    A fresh replay of a commit runs in this process (`_ThisProcess`).

    Args:
        monkeypatch (pytest.MonkeyPatch): Undoes the release after the test.
        model (type[Document]): The type that gets the step.
        migrate (Edit): The step.
    """
    stored = model.SCHEMA_VERSION
    step = MigrationStep(source=stored, target=stored.bump("ADDITION"), migrate=migrate)
    chain = MigrationChain(start=stored, steps=(step,))
    real_chain = REGISTRY.migration_chain

    def migration_chain(doc_type: str) -> MigrationChain | None:
        return chain if doc_type == model.DOC_TYPE else real_chain(doc_type)

    monkeypatch.setattr(model, "SCHEMA_VERSION", step.target)
    monkeypatch.setattr(REGISTRY, "migration_chain", migration_chain)
    monkeypatch.setattr(replay, "subprocess", _ThisProcess)


def _reopened(project: Project) -> Workspace:
    """Open the project as a new session does: nothing in memory, all from the stores.

    Returns:
        Workspace: The workspace.
    """
    return Workspace(store=project.workspace.store, plans=project.workspace.plans)


def _store(project: Project) -> ObjectStore:
    store = project.workspace.store
    assert store is not None
    return store


def _recipe(doc: Document, workspace: Workspace) -> Lineage:
    found = lineage_of(doc, workspace)
    assert isinstance(found, Lineage)
    return found


@pytest.fixture(scope="module", name="template")
def _template(tmp_path_factory: pytest.TempPathFactory) -> Project:
    return make_project(tmp_path_factory.mktemp("template"))


@pytest.fixture(name="project")
def _project(template: Project, tmp_path: Path) -> Project:
    """Give each test its own copy of the project, on disk and in every path it holds.

    Building it commits a step through a replay in a fresh process, about a second; the tests
    write into it and damage it, so the folder is copied and the template is only read.

    Args:
        template (Project): The project built once.
        tmp_path (Path): The test's folder.

    Returns:
        Project: The copy; its frozen documents and steps are those of the template.
    """
    root = tmp_path / "project"
    shutil.copytree(template.root, root)
    store = ObjectStore(root=root / _store(template).root.relative_to(template.root))
    (source,) = template.sources
    data = root / source.file.relative_to(template.root)
    return template.model_copy(
        update={
            "root": root,
            "workspace": template.workspace.model_copy(
                update={"store": store, "plans": PlanStore(root=store.root)}
            ),
            "ledger": RunLedger(path=root / template.ledger.path.relative_to(template.root)),
            "sources": (source.model_copy(update={"file": data}),),
        }
    )


def test_a_copy_of_the_project_leaves_the_template_as_it_was(
    template: Project, project: Project
) -> None:
    """No path of the copy points into the template, so no test can change what others get."""
    assert str(template.root) in template.model_dump_json()
    assert str(template.root) not in project.model_dump_json()
    before = sorted((path, path.read_bytes()) for path in template.root.rglob("*.json*"))
    project.ledger.append(project.ledger.entries()[0].model_copy(update={"run_id": new_run_id()}))
    _store(project).object_path(content_hash(project.raw)).unlink()
    assert sorted((path, path.read_bytes()) for path in template.root.rglob("*.json*")) == before
    assert _store(template).contains(content_hash(template.raw))


def test_an_old_recipe_replays_to_the_recorded_ids_after_its_raw_signal_migrates(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = _recipe(project.prepared, project.workspace)
    raw_id, prepared_id = content_hash(project.raw), content_hash(project.prepared)
    answer = _hand_answer("prepared_signal", dump_body(project.prepared))
    _next_version(monkeypatch, RawSignal, _moved_file)
    store = _store(project)
    view = store.get_any(raw_id, REGISTRY)
    assert view.migrated
    assert content_hash(view.document) == _hand_id(
        "raw_signal", _moved_file(dump_body(project.raw))
    )
    assert content_hash(view.document) != raw_id
    report = replay_recipe(old.recipe, store)
    assert report.step_outputs == (prepared_id,)
    assert report.result_digest == answer
    entry = commit_result(project.prepared, project.workspace, project.ledger)
    assert (entry.status, entry.content_id) == ("stored", prepared_id)


def test_an_old_recipe_replays_when_the_step_changes_what_the_output_copies(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The output is new, but it still names its input by the stored id."""
    old = _recipe(project.prepared, project.workspace)
    raw_id = content_hash(project.raw)
    _next_version(monkeypatch, RawSignal, _set("value_unit", "counts"))
    report = replay_recipe(old.recipe, _store(project))
    expected = {**dump_body(project.prepared), "value_unit": "counts"}
    assert expected["parents"] == [raw_id]
    assert report.step_outputs == (_hand_id("prepared_signal", expected),)
    assert report.result_digest == _hand_answer("prepared_signal", expected)


def test_a_recipe_walked_after_the_migration_replays_too(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    _next_version(monkeypatch, RawSignal, _moved_file)
    workspace = _reopened(project)
    prepared_id = content_hash(project.prepared)
    new = _recipe(workspace.fetch(prepared_id), workspace)
    assert new.recipe.roots[0].content_id == content_hash(project.raw)
    assert replay_recipe(new.recipe, _store(project)).step_outputs == (prepared_id,)


def test_a_recipe_with_neither_answer_of_a_migrated_root_is_refused(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = _recipe(project.prepared, project.workspace).recipe
    _next_version(monkeypatch, RawSignal, _moved_file)
    root = old.roots[0].model_copy(update={"result_digest": OTHER_ID})
    with pytest.raises(LineageError, match="the raw signal was replaced"):
        replay_recipe(old.model_copy(update={"roots": (root,)}), _store(project))


class _Chain(BaseModel):
    """A fit of a regridded signal that the project stored in an older form.

    Attributes:
        signal_id (str): The id the older form is stored under; the fit names it.
        result (ModelledResult): The fit's result, not stored yet.
        made_id (str): The content hash of what the regrid step makes today.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    signal_id: str
    result: ModelledResult
    made_id: str


def _chain(project: Project) -> _Chain:
    """Store the regridded signal with a metadata item no step writes today, and fit it.

    Returns:
        _Chain: The ids and the result.
    """
    item = MetaItem(key="regrid_rule", value="linear", source="reader_derived")
    signal = project.prepared.model_copy(update={"metadata": Metadata(items=(item,))})
    signal_id = _store(project).put(signal)
    _, output = _reopened(project).run(Fit(source=signal_id, model=MODEL))
    result = document_of(output)
    assert isinstance(result, ModelledResult)
    return _Chain(signal_id=signal_id, result=result, made_id=content_hash(project.prepared))


def test_a_fit_of_a_signal_that_migrated_since_commits_under_the_recorded_ids(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A step output is known by its stored id where today's steps make what it reads as."""
    chain = _chain(project)
    _store(project).object_path(chain.made_id).unlink()
    files = sorted(path.name for path in _store(project).root.rglob("*.json"))
    _next_version(monkeypatch, PreparedSignal, _without_metadata)
    workspace = _reopened(project).with_step(
        Fit(source=chain.signal_id, model=MODEL), (chain.result,)
    )
    found = _recipe(chain.result, workspace)
    assert found.step_outputs == (chain.signal_id, content_hash(chain.result))
    alone = replay_recipe(found.recipe, _store(project))
    assert alone.step_outputs[0] == chain.made_id
    entry = commit_result(chain.result, workspace, project.ledger)
    assert (entry.status, entry.content_id) == ("stored", content_hash(chain.result))
    added = [
        name.removeprefix("sha256:") + ".json"
        for name in (content_hash(chain.result), chain.result.operation.digest)
    ]
    assert sorted(path.name for path in _store(project).root.rglob("*.json")) == sorted(
        [*files, *added]
    )


def test_a_preparation_of_a_signal_that_migrated_since_replays_to_its_recorded_id(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prepare step checks the id of its input, which a replay gives it by the stored id."""
    operation = project.prepared.operation.model_copy(update={"name": "resample"})
    signal_id = _store(project).put(project.prepared.model_copy(update={"operation": operation}))
    step = Smooth(source=signal_id, method=MovingAverage(window=5))
    smoothed = document_of(_reopened(project).run(step)[1])
    _next_version(monkeypatch, PreparedSignal, _regrid_again)
    workspace = _reopened(project).with_step(step, (smoothed,))
    found = _recipe(smoothed, workspace)
    report = replay_recipe(found.recipe, _store(project), found.step_outputs)
    assert report.step_outputs == (signal_id, content_hash(smoothed))
    assert report.result_digest == _hand_answer("prepared_signal", dump_body(smoothed))
    assert commit_result(smoothed, workspace, project.ledger).status == "stored"


def test_a_fit_of_a_signal_its_steps_no_longer_make_is_not_stored(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    chain = _chain(project)
    _next_version(monkeypatch, PreparedSignal, _set("value_unit", "counts"))
    workspace = _reopened(project).with_step(
        Fit(source=chain.signal_id, model=MODEL), (chain.result,)
    )
    entry = commit_result(chain.result, workspace, project.ledger)
    assert entry.status == "not_reproducible"
    assert entry.reason is not None
    assert "a different result at step 1 (regrid)" in entry.reason
    assert not _store(project).contains(content_hash(chain.result))


@pytest.mark.parametrize("recorded", [(), (OTHER_ID,)])
def test_a_recorded_id_the_store_does_not_hold_is_not_used(
    project: Project, recorded: tuple[str, ...]
) -> None:
    recipe = _recipe(project.prepared, project.workspace).recipe
    report = replay_recipe(recipe, _store(project), recorded)
    assert report.step_outputs == (content_hash(project.prepared),)


def test_a_recorded_id_of_another_document_is_not_used(project: Project) -> None:
    recipe = _recipe(project.prepared, project.workspace).recipe
    report = replay_recipe(recipe, _store(project), (content_hash(project.raw),))
    assert report.step_outputs == (content_hash(project.prepared),)


def test_a_migrated_signal_is_prepared_under_its_stored_id(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_id, prepared_id = content_hash(project.raw), content_hash(project.prepared)
    _next_version(monkeypatch, RawSignal, _moved_file)
    workspace = _reopened(project)
    grid = UniformAxis(start=7105.0, stop=7135.0, step=0.25)
    step = Regrid(source=raw_id, method="linear", target=grid)
    assert content_hash(document_of(workspace.run(step)[1])) == prepared_id
    other = project.raw.model_copy(update={"source": SourceFile(path="b.dat", sha256=OTHER_ID)})
    workspace = workspace.with_document(other)
    merged = document_of(
        workspace.run(Merge(sources=(raw_id, content_hash(other)), weighting="equal", grid=grid))[1]
    )
    assert isinstance(merged, PreparedSignal)
    assert merged.parents == (raw_id, content_hash(other))


def test_an_edited_copy_of_a_migrated_signal_is_not_taken_for_it(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_id = content_hash(project.raw)
    _next_version(monkeypatch, RawSignal, _moved_file)
    view = _store(project).fetch(raw_id, REGISTRY)
    edited = view.model_copy(update={"value_unit": "edited"})
    assert stored_id(view) == raw_id
    assert copy.deepcopy(view) == view
    step = Smooth(source=raw_id, method=MovingAverage(window=5))
    with pytest.raises(PrepInputError, match="but its source is"):
        step.run(lambda _: edited)


@given(st.text(min_size=1, max_size=8), st.text(max_size=8))
def test_a_stored_id_holds_exactly_as_long_as_the_body_does(read: str, edited: str) -> None:
    raw = RawSignal.model_validate(
        {
            "axis": [1.0, 2.0],
            "values": [0.0, 1.0],
            "axis_unit": "eV",
            "value_unit": read,
            "source": {"path": "a.dat", "sha256": OTHER_ID},
        }
    )
    known = known_under(raw, OTHER_ID)
    later = known.model_copy(update={"value_unit": edited})
    assert known == raw
    assert raw.stored_name is None
    assert known_under(raw, content_hash(raw)) is raw
    assert content_hash(known) == content_hash(raw)
    assert stored_id(later) == (OTHER_ID if edited == read else content_hash(later))
    assert is_known_by(later, OTHER_ID) == (edited == read)
    assert is_known_by(later, content_hash(later))


def _renamed_operation(body: Body) -> Body:
    """Give the fit operation another name, as a later version might.

    Returns:
        Body: The edited body.
    """
    operation = body["operation"]
    assert isinstance(operation, dict)
    return {**body, "operation": {**operation, "name": "fit_spectrum"}}


def _verification(
    project: Project, workspace: Workspace, stored: ModelledResult, which: str
) -> VerificationPlan:
    fitted = project.fit_prepared if which == "prepared" else project.fit_raw
    return build_verification_plan(
        fitted.result,
        stored,
        project=project.project,
        workspace=workspace,
        ledger=project.ledger,
        sources=project.sources,
    ).plan


def _fetched(workspace: Workspace, content_id: str) -> ModelledResult:
    found = workspace.fetch(content_id)
    assert isinstance(found, ModelledResult)
    return found


def _runs(project: Project, plan: VerificationPlan) -> None:
    text = plan.model_dump_json()
    outcome = verify_plan(VerificationPlan.model_validate_json(text), project.root / "verification")
    assert (outcome.status, outcome.exit_code) == ("verified", EXIT_VERIFIED), outcome.message


def test_verify_finds_the_committed_result_by_its_stored_id(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = project.fit_prepared.stored
    old_id = content_hash(old)
    expected = _renamed_operation(dump_body(old))
    _next_version(monkeypatch, ModelledResult, _renamed_operation)
    workspace = _reopened(project)
    stored = _fetched(workspace, old_id)
    assert content_hash(stored) == _hand_id("modelled_result", expected, model=2) != old_id
    assert not _store(project).contains(content_hash(stored))
    plan = _verification(project, workspace, stored, "prepared")
    assert plan.expected == _hand_answer("modelled_result", expected)
    _runs(project, plan)
    ((file_name, _),) = verification_files(
        project.fit_prepared.result,
        stored,
        project=project.project,
        workspace=workspace,
        ledger=project.ledger,
        sources=project.sources,
    )
    assert file_name == f"verify-{old_id.removeprefix('sha256:')[:12]}.py"
    longhand = plan_longhand(
        old_id,
        project=project.project,
        workspace=workspace,
        ledger=project.ledger,
        sources=project.sources,
        fit=project.fit_prepared.result,
    )
    assert (longhand.target, longhand.expected) == (old_id, plan.expected)


def test_verify_refuses_a_result_the_store_does_not_hold(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    old_id = content_hash(project.fit_prepared.stored)
    _next_version(monkeypatch, ModelledResult, _renamed_operation)
    workspace = _reopened(project)
    stored = _fetched(workspace, old_id)
    borrowed = known_under(stored, content_hash(project.fit_raw.stored))
    assert borrowed == stored
    with pytest.raises(VerificationRefusedError, match="the fit result is not stored"):
        _verification(project, workspace, borrowed, "prepared")
    _store(project).object_path(old_id).unlink()
    with pytest.raises(VerificationRefusedError, match="the fit result is not stored"):
        _verification(project, workspace, stored, "prepared")


@pytest.mark.parametrize("which", ["raw", "prepared"])
def test_verify_closes_a_fit_whose_signal_migrated_since(
    project: Project, monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    """The file re-reads or re-makes the signal in its new form; the result names the stored id.

    The stored signal is the older form: its unit is the old spelling of what today's reader and
    steps write.
    """
    signal = project.raw if which == "raw" else project.prepared
    old = signal.model_copy(update={"value_unit": "arb"})
    old_id = _store(project).put(old)
    fitted = project.fit_raw if which == "raw" else project.fit_prepared
    stored = fitted.stored.model_copy(update={"parents": (old_id,)})
    _store(project).put(stored)
    if which == "prepared":
        project.ledger.append(
            RunEntry(
                run_id=new_run_id(),
                status="stored",
                spec_key=OTHER_ID,
                result_digest=_hand_answer("prepared_signal", dump_body(old)),
                content_id=old_id,
            )
        )
    _next_version(monkeypatch, type(signal), _set("value_unit", "a.u."))
    plan = _verification(project, _reopened(project), stored, which)
    assert plan.parents == (old_id,)
    _runs(project, plan)


def _longhand(project: Project, target: str, ledger: RunLedger | None = None) -> LonghandPlan:
    return plan_longhand(
        target,
        project=project.project,
        workspace=_reopened(project),
        ledger=project.ledger if ledger is None else ledger,
        sources=project.sources,
    )


def test_longhand_finds_the_ledger_line_of_a_signal_that_migrated(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared_id = content_hash(project.prepared)
    assert [entry.content_id for entry in project.ledger.entries()] == [prepared_id]
    _next_version(monkeypatch, PreparedSignal, _set("value_unit", "counts"))
    plan = _longhand(project, prepared_id)
    expected = {**dump_body(project.prepared), "value_unit": "counts"}
    assert plan.target == prepared_id
    assert plan.expected == _hand_answer("prepared_signal", expected)
    empty = RunLedger(path=project.root / ".spectrafit" / "empty.jsonl")
    with pytest.raises(LonghandRefusedError, match="commit it first: sf project commit --target"):
        _longhand(project, prepared_id, empty)


def test_longhand_finds_the_ledger_flag_of_a_raw_signal_that_migrated(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = project.raw.model_copy(update={"value_unit": "arb"})
    old_id = _store(project).put(old)
    _next_version(monkeypatch, RawSignal, _set("value_unit", "a.u."))
    plan = _longhand(project, old_id)
    assert plan.target == old_id
    assert plan.expected == _hand_answer("raw_signal", dump_body(project.raw))
    program = api_program(plan, form="script", file_name="f.py")
    assert program.target == old_id
    flag = RunFlag(code="raw_not_stored_when_read", content_id=old_id, message="m")
    entry = project.ledger.entries()[0]
    project.ledger.append(entry.model_copy(update={"run_id": new_run_id(), "flags": (flag,)}))
    with pytest.raises(LonghandRefusedError, match="not stored when it was read"):
        _longhand(project, old_id)


def _noted(raw: RawSignal) -> RawSignal:
    """Give a raw signal the metadata item the reader of an older version wrote.

    Returns:
        RawSignal: The signal; every prepared signal made of it copies the item.
    """
    item = MetaItem(key="reader_note", value="plain", source="reader_derived")
    return raw.model_copy(update={"metadata": Metadata(items=(item,))})


def _todays_file(body: Body) -> Body:
    """Record the source file as today's reader of the test project does.

    Returns:
        Body: The edited body.
    """
    source = body["source"]
    assert isinstance(source, dict)
    return {**body, "source": {**source, "path": "data/fe_k.dat"}}


class _OldFit(BaseModel):
    """A fit of a prepared signal, all stored by the older version.

    Attributes:
        raw_id (str): The id the raw signal is stored under.
        signal_ids (tuple[str, ...]): The id of every preparation step's output, in step order.
        fitted (Fitted): The fit of the last one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw_id: str
    signal_ids: tuple[str, ...]
    fitted: Fitted


def _fit_stored(project: Project, signal: RawSignal | PreparedSignal) -> Fitted:
    result = fit_spectrum(FitRequest(model=MODEL, data=fit_data_from_signal(signal)))
    stored = modelled_result(
        result,
        parents=(content_hash(signal),),
        operation=OPERATION,
        parent_conditions=(signal.conditions,),
    )
    _store(project).put(stored)
    return Fitted(result=result, stored=stored)


def _old_fit(project: Project, raw: RawSignal) -> _OldFit:
    """Store a raw signal, regrid and smooth it, commit the result and fit it.

    Returns:
        _OldFit: The stored ids and the fit.
    """
    raw_id = _store(project).put(raw)
    grid = UniformAxis(start=7105.0, stop=7135.0, step=0.25)
    workspace, output = _reopened(project).run(Regrid(source=raw_id, method="linear", target=grid))
    first = content_hash(document_of(output))
    workspace, output = workspace.run(Smooth(source=first, method=MovingAverage(window=3)))
    signal = document_of(output)
    assert isinstance(signal, PreparedSignal)
    assert commit_result(signal, workspace, project.ledger).stored
    return _OldFit(
        raw_id=raw_id,
        signal_ids=(first, content_hash(signal)),
        fitted=_fit_stored(project, signal),
    )


def _migrated_path(project: Project, monkeypatch: pytest.MonkeyPatch) -> _OldFit:
    """Only the raw signal migrates, in a field no preparation step copies.

    Returns:
        _OldFit: The fit stored before the migration.
    """
    source = project.raw.source.model_copy(update={"path": "old/fe_k.dat"})
    old = _old_fit(project, project.raw.model_copy(update={"source": source}))
    _next_version(monkeypatch, RawSignal, _todays_file)
    return old


def _migrated_metadata(project: Project, monkeypatch: pytest.MonkeyPatch) -> _OldFit:
    """The raw signal and every prepared one migrate.

    Returns:
        _OldFit: The fit stored before the migrations.
    """
    old = _old_fit(project, _noted(project.raw))
    _next_version(monkeypatch, RawSignal, _without_metadata)
    _next_version(monkeypatch, PreparedSignal, _without_metadata)
    return old


type Migrated = Callable[[Project, pytest.MonkeyPatch], _OldFit]


def _exit_code(project: Project, target: str, fit: FitResult | None = None) -> tuple[int, str]:
    """Export a target as an API script and run the file in a fresh process.

    Returns:
        tuple[int, str]: Its exit code and what it wrote to standard error.
    """
    text = export_longhand(
        target,
        flavour="api",
        form="script",
        project=project.project,
        workspace=_reopened(project),
        ledger=project.ledger,
        sources=project.sources,
        fit=fit,
    )
    finished = run_file(save(project, text))
    return finished.returncode, finished.stderr


@pytest.mark.parametrize("migrated", [_migrated_path, _migrated_metadata])
def test_a_report_closes_after_the_signals_below_the_fitted_one_migrate(
    project: Project, monkeypatch: pytest.MonkeyPatch, migrated: Migrated
) -> None:
    """The raw signal and the first step's output are named by stored ids in the next step."""
    old = migrated(project, monkeypatch)
    workspace = _reopened(project)
    stored = _fetched(workspace, content_hash(old.fitted.stored))
    closed = close_report(
        old.fitted.result,
        stored,
        project=project.project,
        workspace=workspace,
        ledger=project.ledger,
        sources=project.sources,
    )
    assert closed.expected == _hand_answer("modelled_result", dump_body(old.fitted.stored))


@pytest.mark.parametrize("migrated", [_migrated_path, _migrated_metadata])
def test_an_exported_longhand_file_runs_after_the_signals_migrate(
    project: Project, monkeypatch: pytest.MonkeyPatch, migrated: Migrated
) -> None:
    old = migrated(project, monkeypatch)
    assert _exit_code(project, old.signal_ids[-1]) == (0, "")
    assert _exit_code(project, old.raw_id) == (0, "")
    stored = content_hash(old.fitted.stored)
    assert _exit_code(project, stored, old.fitted.result) == (0, "")


def test_two_inputs_that_read_as_one_document_keep_their_own_names(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The names go by position: the content id alone cannot tell the two raw signals apart."""
    source = project.raw.source.model_copy(update={"path": "old/fe_k.dat"})
    old_id = _store(project).put(project.raw.model_copy(update={"source": source}))
    sources = (content_hash(project.raw), old_id)
    grid = UniformAxis(start=7105.0, stop=7135.0, step=0.25)
    step = Merge(sources=sources, weighting="equal", grid=grid)
    workspace, output = _reopened(project).run(step)
    merged = document_of(output)
    assert isinstance(merged, PreparedSignal)
    assert commit_result(merged, workspace, project.ledger).stored
    fitted = _fit_stored(project, merged)
    _next_version(monkeypatch, RawSignal, _todays_file)
    assert _exit_code(project, content_hash(merged)) == (0, "")
    plan = build_verification_plan(
        fitted.result,
        _fetched(_reopened(project), content_hash(fitted.stored)),
        project=project.project,
        workspace=_reopened(project),
        ledger=project.ledger,
        sources=project.sources,
    ).plan
    _runs(project, plan)


def test_an_exported_longhand_file_of_a_direct_fit_names_the_stored_parent(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _noted(project.raw)
    _store(project).put(raw)
    fitted = _fit_stored(project, raw)
    _next_version(monkeypatch, RawSignal, _without_metadata)
    assert _exit_code(project, content_hash(fitted.stored), fitted.result) == (0, "")


def test_a_step_output_that_is_not_the_recorded_one_still_fails_the_verification(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stored id names a re-made document only where that document is the migrated one."""
    old = _migrated_metadata(project, monkeypatch)
    workspace = _reopened(project)
    stored = _fetched(workspace, content_hash(old.fitted.stored))
    plan = build_verification_plan(
        old.fitted.result,
        stored,
        project=project.project,
        workspace=workspace,
        ledger=project.ledger,
        sources=project.sources,
    ).plan
    _runs(project, plan)
    assert [name.stored_id for name in plan.names] == [old.raw_id, *old.signal_ids]
    raw, first, last = plan.names
    first = first.model_copy(update={"view_id": OTHER_ID})
    wrong = plan.model_copy(update={"names": (raw, first, last)})
    outcome = verify_plan(wrong, project.root / "verification")
    assert outcome.status == "lineage_differs"
    for names in ((raw,), (raw, first, last, last)):
        text = plan.model_copy(update={"names": names}).model_dump_json()
        with pytest.raises(ValueError, match="one name per input and step"):
            VerificationPlan.model_validate_json(text)


def test_a_plan_without_a_migration_holds_no_names(project: Project) -> None:
    """An older SpectraFit refuses a key it does not know, so the key appears only with use."""
    plan = _verification(project, project.workspace, project.fit_prepared.stored, "prepared")
    assert plan.names == ()
    assert '"names"' not in plan.model_dump_json()


def test_a_replay_that_used_another_intermediate_is_not_stored(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The step still makes the bytes of the stored id, which now reads as another document."""
    first_step = Smooth(source=content_hash(project.raw), method=MovingAverage(window=3))
    workspace, output = _reopened(project).run(first_step)
    first = _store(project).put(document_of(output))
    plans = project.workspace.plans
    assert isinstance(plans, PlanStore)
    plans.put(first_step)
    second_step = Smooth(source=first, method=MovingAverage(window=5))
    second = document_of(workspace.run(second_step)[1])
    _next_version(monkeypatch, PreparedSignal, _set("value_unit", "counts"))
    workspace = _reopened(project).with_step(second_step, (second,))
    assert workspace.fetch(first) != document_of(output)
    entry = commit_result(second, workspace, project.ledger)
    assert entry.status == "not_reproducible"
    assert entry.reason is not None
    assert "step 1 (smooth)" in entry.reason
    assert not _store(project).contains(content_hash(second))


def _with_copy(project: Project, content_id: str, held: Document) -> Workspace:
    return _reopened(project).model_copy(update={"documents": {content_id: held}})


@pytest.mark.parametrize("damaged", ["result", "signal"])
def test_a_copy_in_the_session_does_not_stand_for_a_damaged_stored_object(
    project: Project, damaged: str
) -> None:
    stored = project.fit_prepared.stored
    held = stored if damaged == "result" else project.prepared
    _store(project).object_path(content_hash(held)).write_bytes(b"not JSON")
    workspace = project.workspace.with_document(stored).with_document(held)
    with pytest.raises(StoreError, match="is damaged"):
        _verification(project, workspace, stored, "prepared")
    with pytest.raises(StoreError, match="is damaged"):
        plan_longhand(
            content_hash(held),
            project=project.project,
            workspace=workspace,
            ledger=project.ledger,
            sources=project.sources,
            fit=project.fit_prepared.result,
        )


def test_verify_compares_with_the_stored_object_not_with_the_session_copy(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    old_id = content_hash(project.fit_prepared.stored)
    other_id = content_hash(project.fit_raw.stored)
    _next_version(monkeypatch, ModelledResult, _renamed_operation)
    borrowed = known_under(_fetched(_reopened(project), old_id), other_id)
    with pytest.raises(VerificationRefusedError, match="the fit result is not stored"):
        _verification(project, _with_copy(project, other_id, borrowed), borrowed, "prepared")


def test_a_migrated_signal_held_in_the_session_is_prepared_under_its_present_id_too(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_id = content_hash(project.raw)
    _next_version(monkeypatch, RawSignal, _moved_file)
    view = _store(project).fetch(raw_id, REGISTRY)
    view_id = content_hash(view)
    other = project.raw.model_copy(update={"source": SourceFile(path="b.dat", sha256=OTHER_ID)})
    workspace = _reopened(project).with_document(view).with_document(other)
    smooth = Smooth(source=view_id, method=MovingAverage(window=5))
    smoothed = document_of(workspace.run(smooth)[1])
    grid = UniformAxis(start=7105.0, stop=7135.0, step=0.25)
    both = Merge(sources=(view_id, content_hash(other)), weighting="equal", grid=grid)
    merged = document_of(workspace.run(both)[1])
    assert isinstance(smoothed, PreparedSignal)
    assert isinstance(merged, PreparedSignal)
    assert smoothed.parents == (view_id,)
    assert merged.parents == (view_id, content_hash(other))


def _put_newer(project: Project, doc: Document) -> str:
    """Store a document as the next ADDITION would write it, with a field this code lacks.

    Returns:
        str: The id it is stored under.
    """
    body: Body = {**dump_body(doc), "written_by_a_later_version": 1}
    stored_under = _hand_id(doc.DOC_TYPE, body)
    path = _store(project).object_path(stored_under)
    path.parent.mkdir(parents=True, exist_ok=True)
    newer = str(doc.SCHEMA_VERSION.bump("ADDITION"))
    path.write_bytes(
        canonical_json({"doc_type": doc.DOC_TYPE, "schema_version": newer, "body": body})
    )
    return stored_under


def test_a_replay_does_not_name_its_output_by_the_id_of_a_newer_document(
    project: Project,
) -> None:
    recipe = _recipe(project.prepared, project.workspace).recipe
    recorded = (_put_newer(project, project.prepared),)
    report = replay_recipe(recipe, _store(project), recorded)
    assert report.step_outputs == (content_hash(project.prepared),)


def test_a_signal_of_a_newer_version_is_not_taken_for_its_projection(project: Project) -> None:
    """No migration ran: the field this code cannot read is missing, so the id does not hold."""
    stored_under = _put_newer(project, project.raw)
    read = _store(project).get_any(stored_under, REGISTRY)
    assert (read.migrated, set(read.extensions)) == (False, {"/written_by_a_later_version"})
    step = Smooth(source=stored_under, method=MovingAverage(window=5))
    with pytest.raises(PrepInputError, match="but its source is"):
        _reopened(project).run(step)


def test_a_document_restored_without_private_state_has_no_stored_name(project: Project) -> None:
    """A pickle written before documents had a private field restores it as None."""
    result = project.fit_raw.stored.model_copy()
    object.__setattr__(result, "__pydantic_private__", None)
    assert result.stored_name is None
    assert stored_id(result) == content_hash(result)


def test_a_signal_committed_again_after_its_migration_is_exported_by_either_id(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal says to commit the signal; that commit names it by its present id."""
    old = _old_fit(project, _noted(project.raw))
    ledger = RunLedger(path=project.root / ".spectrafit" / "again.jsonl")
    project = project.model_copy(update={"ledger": ledger})
    _next_version(monkeypatch, RawSignal, _without_metadata)
    _next_version(monkeypatch, PreparedSignal, _without_metadata)
    with pytest.raises(LonghandRefusedError, match="commit it first: sf project commit --target"):
        _longhand(project, old.signal_ids[-1])
    workspace = _reopened(project)
    view = workspace.fetch(old.signal_ids[-1])
    entry = commit_result(view, workspace, ledger)
    assert (entry.status, entry.content_id) == ("stored", content_hash(view))
    assert _longhand(project, old.signal_ids[-1]).target == old.signal_ids[-1]
    stored = _fetched(workspace, content_hash(old.fitted.stored))
    plan = build_verification_plan(
        old.fitted.result,
        stored,
        project=project.project,
        workspace=workspace,
        ledger=ledger,
        sources=project.sources,
    ).plan
    _runs(project, plan)


def test_the_parameter_table_names_the_stored_result(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    old_id = content_hash(project.fit_raw.stored)
    _next_version(monkeypatch, ModelledResult, _renamed_operation)
    result = _fetched(_reopened(project), old_id)
    text = export_parameters_csv(result)
    assert old_id in text
    assert content_hash(result) not in text
