"""Run identities, lineage and the reproducible commit on a synthetic chain.

The chain is a stored raw signal (a Gaussian on a sloped background with seeded noise),
smoothed and then regridded. Every commit replays the chain in a fresh Python process; a
result is stored only if that process makes the same bytes at every step.
"""

import errno
import hashlib
import importlib.metadata
import inspect
import os
import re
import secrets
import stat
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar, Literal, TypedDict, Unpack, override

import numpy as np
import pytest
from pydantic import BaseModel
from tests import migrating_replay
from tests.batch_fixtures import template
from tests.fake_slurm import FakeCluster, unfinished_items, worker_launch

import spectrafit
from spectrafit.errors import LogError, LogWriteError
from spectrafit.fitting import executors
from spectrafit.fitting.batch import batch_key, run_batch
from spectrafit.fitting.executors import LocalPoolExecutor, SlurmExecutor
from spectrafit.prep.base import prepared_signal, read_signal
from spectrafit.prep.interpolation import UniformAxis
from spectrafit.prep.mask import Mask
from spectrafit.prep.merge import Merge
from spectrafit.prep.regrid import Regrid
from spectrafit.prep.smooth import MovingAverage, Smooth
from spectrafit.project import commit, hashing, identities, replay
from spectrafit.project import platform as platform_module
from spectrafit.project.annotations import Annotation
from spectrafit.project.commit import CommitSetupError, commit_result
from spectrafit.project.hashing import (
    NUMERICS_EPOCH,
    ContentHash,
    content_hash,
    content_hash_of_body,
    plan_hash,
)
from spectrafit.project.identities import new_run_id, result_digest, spec_key
from spectrafit.project.ledger import RunEntry, RunFlag, RunLedger
from spectrafit.project.paths import StoredStep
from spectrafit.project.recipe import (
    BrokenLineage,
    Lineage,
    LineageError,
    PlanStore,
    RootRef,
    StepRef,
    Workspace,
    document_of,
    input_fields,
    input_ids,
    lineage_of,
    step_class,
)
from spectrafit.project.registry import REGISTRY
from spectrafit.project.replay import (
    ReplayFailure,
    ReplayReport,
    ReplayRequest,
    replay_fresh,
    replay_recipe,
)
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import OperationRef, PreparedSignal, RawSignal, SourceFile
from spectrafit.schema import Document, Registry, SchemaVer, canonical_json, dump_body
from spectrafit.steps import Door, FetchDocument, Step, Unit

ULID = re.compile(r"^[0-9A-HJKMNP-TV-Z]{26}$")


def _raw_signal() -> RawSignal:
    rng = np.random.default_rng(20261117)
    axis = np.linspace(7100.0, 7140.0, 161)
    truth = 2.0 * np.exp(-0.5 * ((axis - 7120.0) / 2.5) ** 2) + 0.01 * (axis - 7100.0)
    values = truth + rng.normal(0.0, 0.02, axis.size)
    return RawSignal(
        axis=axis.tolist(),
        values=values.tolist(),
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="raw/fe_k.dat", sha256="sha256:" + "ab" * 32),
    )


def _workspace(tmp_path: Path) -> Workspace:
    return Workspace(
        store=ObjectStore(root=tmp_path / "store"), plans=PlanStore(root=tmp_path / "plans")
    )


def _read_in(workspace: Workspace, raw: RawSignal) -> Workspace:
    assert workspace.store is not None
    workspace.store.put(raw)
    return workspace.with_document(raw)


def _smooth(source: str, window: int = 5) -> Smooth:
    return Smooth(source=source, method=MovingAverage(window=window))


def _regrid(source: str) -> Regrid:
    return Regrid(
        source=source, method="linear", target=UniformAxis(start=7105.0, stop=7135.0, step=0.5)
    )


def _run(workspace: Workspace, step: Smooth | Regrid | Merge) -> tuple[Workspace, PreparedSignal]:
    updated, output = workspace.run(step)
    made = document_of(output)
    assert isinstance(made, PreparedSignal)
    return updated, made


def _chain(
    workspace: Workspace, window: int = 5
) -> tuple[Workspace, str, PreparedSignal, PreparedSignal]:
    raw = _raw_signal()
    workspace = _read_in(workspace, raw)
    raw_id = content_hash(raw)
    workspace, smoothed = _run(workspace, _smooth(raw_id, window))
    workspace, regridded = _run(workspace, _regrid(content_hash(smoothed)))
    return workspace, raw_id, smoothed, regridded


class _RunOptions(TypedDict):
    """The options `replay_fresh` passes to `subprocess.run`."""

    input: bytes
    capture_output: bool
    timeout: float
    check: bool


@pytest.fixture
def ledger(tmp_path: Path) -> RunLedger:
    return RunLedger(path=tmp_path / "runs.jsonl")


def test_run_ids_are_ulids_that_sort_by_time() -> None:
    early, late = new_run_id(now_ms=1_700_000_000_000), new_run_id(now_ms=1_700_000_000_001)
    assert ULID.match(early)
    assert ULID.match(late)
    assert early < late
    assert new_run_id(now_ms=0).startswith("0000000000")
    assert new_run_id(now_ms=(1 << 48) - 1).startswith("7ZZZZZZZZZ")
    assert len({new_run_id(now_ms=5) for _ in range(50)}) == 50
    assert ULID.match(new_run_id())


@pytest.mark.parametrize("now_ms", [-1, 1 << 48])
def test_a_run_id_time_outside_48_bits_is_refused(now_ms: int) -> None:
    with pytest.raises(ValueError, match="must fit in 48 bits"):
        new_run_id(now_ms=now_ms)


def test_rerunning_an_identical_spec_gives_a_new_run_id_and_the_same_spec_key(
    tmp_path: Path, ledger: RunLedger
) -> None:
    workspace = _workspace(tmp_path)
    workspace, *_, result = _chain(workspace)
    first = commit_result(result, workspace, ledger)
    again = _workspace(tmp_path / "again")
    again, *_, same = _chain(again)
    second = commit_result(same, again, ledger)
    assert first.stored
    assert second.stored
    assert first.run_id != second.run_id
    assert first.spec_key == second.spec_key
    assert first.result_digest == second.result_digest


def _relabel_older(store: ObjectStore, *documents: Document) -> dict[Path, bytes]:
    """Label stored signals as the first version of their MODEL would have written them.

    Returns:
        dict[Path, bytes]: The bytes now stored, by object file.
    """
    older: dict[Path, bytes] = {}
    for doc in documents:
        code = doc.SCHEMA_VERSION
        path = store.object_path(content_hash(doc))
        current = path.read_bytes()
        first = code.model_copy(update={"revision": 0, "addition": 0})
        older[path] = current.replace(str(code).encode(), str(first).encode())
        assert older[path] != current
        path.write_bytes(older[path])
    return older


def test_a_result_over_objects_of_an_older_version_is_stored_again(
    tmp_path: Path, ledger: RunLedger
) -> None:
    workspace, _, smoothed, result = _chain(_workspace(tmp_path))
    assert workspace.store is not None
    assert commit_result(result, workspace, ledger).stored
    older = _relabel_older(workspace.store, _raw_signal(), smoothed, result)
    entry = commit_result(result, workspace, ledger)
    assert (entry.status, entry.content_id) == ("stored", content_hash(result))
    assert {path: path.read_bytes() for path in older} == older


def test_a_result_over_older_objects_is_stored_again_through_the_migration_chain(
    tmp_path: Path, ledger: RunLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fresh process migrates the raw signal, this one the two results it stores again."""
    workspace, _, smoothed, result = _chain(_workspace(tmp_path))
    assert workspace.store is not None
    assert commit_result(result, workspace, ledger).stored
    older = _relabel_older(workspace.store, _raw_signal(), smoothed, result)
    calls = tmp_path / "migrations.txt"
    real_run = subprocess.run

    def run_with_chains(
        argv: list[str], **options: Unpack[_RunOptions]
    ) -> subprocess.CompletedProcess[bytes]:
        assert argv == [sys.executable, "-I", "-m", "spectrafit.project._replay"]
        return real_run([sys.executable, "-I", str(migrating_replay.SCRIPT), str(calls)], **options)

    monkeypatch.setattr(subprocess, "run", run_with_chains)
    monkeypatch.setattr(Registry, "migration_chain", migrating_replay.chain_lookup(calls))
    entry = commit_result(result, workspace, ledger)
    assert (entry.status, entry.content_id) == ("stored", content_hash(result))
    assert {path: path.read_bytes() for path in older} == older
    migrated = [line.split() for line in calls.read_text(encoding="utf-8").splitlines()]
    here = str(os.getpid())
    assert [kind for process, kind in migrated if process != here] == ["raw_signal"]
    assert [kind for process, kind in migrated if process == here] == ["prepared_signal"] * 2


def test_the_package_version_does_not_enter_the_spec_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _workspace(tmp_path)
    workspace, *_, result = _chain(workspace)
    lineage = lineage_of(result, workspace)
    assert isinstance(lineage, Lineage)
    before = lineage.recipe.spec_key()
    monkeypatch.setattr(spectrafit, "__version__", "99.0.0")
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "99.0.0")
    assert lineage.recipe.spec_key() == before


@pytest.mark.structural
def test_the_executor_and_the_platform_leave_the_spec_key_and_the_epoch_changes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    batch = unfinished_items(4, 1)
    inline = run_batch(batch, template())
    monkeypatch.setattr(executors, "_launch", worker_launch)
    pool = run_batch(batch, template(), executor=LocalPoolExecutor(workers=2))
    FakeCluster().install(monkeypatch)
    slurm = run_batch(
        batch, template(), executor=SlurmExecutor(work_dir=tmp_path / "work", shards=2)
    )
    assert {table.executor.kind for table in (inline, pool, slurm)} == {
        "inline",
        "local_pool",
        "slurm",
    }
    key = batch_key(batch, template())
    assert inline.batch_key == pool.batch_key == slurm.batch_key == key
    assert "executor" not in inspect.signature(batch_key).parameters

    workspace, *_, result = _chain(_workspace(tmp_path / "chain"))
    lineage = lineage_of(result, workspace)
    assert isinstance(lineage, Lineage)
    recipe_key = lineage.recipe.spec_key()
    here = platform_module.platform_class()
    other = platform_module.PlatformFacts(
        system="linux",
        os_release="6.1.0",
        libc="glibc2.36",
        machine="x86_64",
        numpy_version="0.0.0",
        blas_name="openblas",
        blas_version="0.3.0",
        python_version="3.13.0",
        cpu_family="x86_v3",
        core_build="0.0.0",
    )
    monkeypatch.setattr(platform_module.PlatformFacts, "current", classmethod(lambda _cls: other))
    assert platform_module.platform_class() != here
    assert lineage.recipe.spec_key() == recipe_key
    assert batch_key(batch, template()) == key

    monkeypatch.setattr(identities, "NUMERICS_EPOCH", identities.NUMERICS_EPOCH + 1)
    assert lineage.recipe.spec_key() != recipe_key
    assert batch_key(batch, template()) != key


def test_the_spec_key_follows_the_numerics_epoch_and_every_parameter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _workspace(tmp_path)
    workspace, raw_id, _, result = _chain(workspace)
    lineage = lineage_of(result, workspace)
    assert isinstance(lineage, Lineage)
    key = lineage.recipe.spec_key()
    workspace, smoothed = _run(workspace, _smooth(raw_id, window=7))
    workspace, wider = _run(workspace, _regrid(content_hash(smoothed)))
    other = lineage_of(wider, workspace)
    assert isinstance(other, Lineage)
    assert other.recipe.spec_key() != key
    monkeypatch.setattr(identities, "NUMERICS_EPOCH", identities.NUMERICS_EPOCH + 1)
    assert lineage.recipe.spec_key() != key


SPEC_PREIMAGE = b'spectrafit/spec/v1\n6\n{"a":1,"b":[2]}'
SPEC_GOLDEN = "sha256:4d6f2e98e0bd5b66dff744d0c49ba91a4a67192c6dcd6dfd1866ea337180ef35"


def test_the_spec_key_preimage_is_domain_epoch_and_canonical_json() -> None:
    assert identities.NUMERICS_EPOCH == 6, "a new epoch needs a new golden spec key"
    assert "sha256:" + hashlib.sha256(SPEC_PREIMAGE).hexdigest() == SPEC_GOLDEN
    assert spec_key({"b": [2], "a": 1}) == SPEC_GOLDEN


def test_the_result_digest_ignores_model_and_follows_the_body() -> None:
    raw = _raw_signal()
    body = dict(dump_body(raw))
    assert content_hash_of_body("raw_signal", 1, body) != content_hash_of_body(
        "raw_signal", 2, body
    )
    assert result_digest(raw) == result_digest(RawSignal.model_validate(raw.model_dump()))
    assert result_digest(raw) != result_digest(raw.model_copy(update={"value_unit": "counts"}))
    assert result_digest(raw) != content_hash(raw)


def test_the_recipe_names_inputs_by_graph_position_not_by_content_id(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    workspace, raw_id, smoothed, result = _chain(workspace)
    lineage = lineage_of(result, workspace)
    assert isinstance(lineage, Lineage)
    assert lineage.step_outputs == (content_hash(smoothed), content_hash(result))
    assert [step.kind for step in lineage.recipe.steps] == ["smooth", "regrid"]
    text = lineage.recipe.model_dump_json()
    spec_text = str(lineage.recipe.spec())
    for content_id in (content_hash(smoothed), content_hash(result)):
        assert content_id not in text
    assert raw_id not in spec_text
    assert lineage.recipe.steps[1].inputs[0].nodes[0].model_dump() == {"step": 0}


def test_a_raw_signal_alone_has_no_lineage_to_replay(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    found = lineage_of(_raw_signal(), workspace)
    assert isinstance(found, BrokenLineage)
    assert found.reason == "a raw signal has no steps to replay"


def test_replay_refuses_a_root_whose_answer_changed(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    workspace, *_, result = _chain(workspace)
    lineage = lineage_of(result, workspace)
    assert isinstance(lineage, Lineage)
    assert workspace.store is not None
    other = _raw_signal().model_copy(update={"value_unit": "counts"})
    root = lineage.recipe.roots[0].model_copy(update={"content_id": workspace.store.put(other)})
    recipe = lineage.recipe.model_copy(update={"roots": (root,)})
    with pytest.raises(LineageError, match="does not give the answer"):
        replay_recipe(recipe, workspace.store)
    failure = replay_fresh(recipe, workspace.store)
    assert isinstance(failure, ReplayFailure)
    assert failure.reason.startswith("the replay process failed with exit code 2: ")
    assert "does not give the answer" in failure.reason


def test_out_of_order_cells_then_commit_store_only_what_replays_bit_identically(
    tmp_path: Path, ledger: RunLedger
) -> None:
    """Cells re-run out of order, an intermediate changed, then commit."""
    workspace = _workspace(tmp_path)
    workspace, raw_id, _, result = _chain(workspace)  # cells 1 to 3: read, smooth, regrid
    workspace, _ = _run(workspace, _smooth(raw_id, window=9))  # cell 2 again, other window
    entry = commit_result(result, workspace, ledger)  # cell 4: commit the old result
    assert entry.stored
    assert workspace.store is not None
    assert entry.content_id == content_hash(result)
    stored = workspace.store.get(PreparedSignal, content_hash(result), REGISTRY)
    assert stored.document == result
    # a fresh session over the same project rebuilds it bit for bit in another process
    fresh = Workspace(store=workspace.store, plans=workspace.plans)
    lineage = lineage_of(stored.document, fresh)
    assert isinstance(lineage, Lineage)
    report = replay_fresh(lineage.recipe, workspace.store)
    assert not isinstance(report, ReplayFailure)
    assert report.step_outputs[-1] == content_hash(result)
    assert report.result_digest == entry.result_digest
    assert ledger.entries() == (entry,)


def test_an_array_edited_outside_a_prep_step_is_refused_and_recorded(
    tmp_path: Path, ledger: RunLedger
) -> None:
    workspace = _workspace(tmp_path)
    workspace, raw_id, smoothed, _ = _chain(workspace)
    edited_values = np.array(smoothed.values) * 1.01  # own NumPy edit between steps
    edited = smoothed.model_copy(update={"values": edited_values})
    edited = PreparedSignal.model_validate(edited.model_dump())
    workspace = workspace.with_document(edited)
    workspace, result = _run(workspace, _regrid(content_hash(edited)))
    entry = commit_result(result, workspace, ledger)
    assert entry.status == "not_reproducible"
    assert entry.reason == (
        "the fresh replay made a different result at step 1 (smooth); "
        "the session's object was not made by its recorded steps"
    )
    assert workspace.store is not None
    assert not workspace.store.contains(content_hash(result))
    assert not workspace.store.contains(content_hash(edited))
    assert workspace.store.contains(raw_id)  # the raw root is kept, as raw data
    assert ledger.entries() == (entry,)


def test_an_edited_final_result_is_refused(tmp_path: Path, ledger: RunLedger) -> None:
    workspace = _workspace(tmp_path)
    workspace, *_, result = _chain(workspace)
    edited = PreparedSignal.model_validate(
        result.model_copy(update={"values": np.array(result.values) + 0.5}).model_dump()
    )
    entry = commit_result(edited, workspace, ledger)
    assert entry.status == "not_reproducible"
    assert entry.reason is not None
    assert entry.reason.startswith("the fresh replay made a different result at step 2 (regrid)")


def test_a_result_whose_step_nobody_kept_has_broken_lineage(
    tmp_path: Path, ledger: RunLedger
) -> None:
    workspace = _workspace(tmp_path)
    workspace, *_, result = _chain(workspace)
    stranger = Workspace(store=workspace.store, plans=workspace.plans)
    entry = commit_result(result, stranger, ledger)
    assert entry.status == "broken_lineage"
    assert entry.spec_key is None
    assert entry.reason == "no step regrid with this operation was run or kept"
    assert workspace.store is not None
    assert not workspace.store.contains(content_hash(result))


def test_a_hand_made_operation_or_parents_break_the_lineage(
    tmp_path: Path, ledger: RunLedger
) -> None:
    workspace = _workspace(tmp_path)
    workspace, raw_id, smoothed, _ = _chain(workspace)
    forged = smoothed.model_copy(
        update={"operation": OperationRef(name="smooth", digest="sha256:" + "cd" * 32)}
    )
    entry = commit_result(PreparedSignal.model_validate(forged.model_dump()), workspace, ledger)
    assert entry.reason == "no step smooth with this operation was run or kept"
    other = _raw_signal().model_copy(update={"axis_unit": "keV"})
    workspace = workspace.with_document(other)
    other_parent = content_hash(other)
    moved = smoothed.model_copy(update={"parents": (other_parent,)})
    entry = commit_result(PreparedSignal.model_validate(moved.model_dump()), workspace, ledger)
    assert entry.reason == "the parents differ from the inputs of its step smooth"
    assert raw_id != other_parent


def test_a_parent_that_is_nowhere_breaks_the_lineage(tmp_path: Path, ledger: RunLedger) -> None:
    workspace = _workspace(tmp_path)
    workspace, _, smoothed, _ = _chain(workspace)
    step = workspace.step(smoothed.operation.digest)
    assert step is not None
    assert workspace.plans is not None
    workspace.plans.put(step)
    later = Workspace(store=ObjectStore(root=tmp_path / "empty"), plans=workspace.plans)
    entry = commit_result(smoothed, later, ledger)
    assert entry.status == "broken_lineage"
    assert entry.content_id == smoothed.parents[0]
    assert entry.reason == (
        "a document this result depends on is neither in the session nor stored"
    )


def test_a_kept_step_unreadable_after_an_epoch_bump_leaves_a_broken_lineage_entry(
    tmp_path: Path, ledger: RunLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _workspace(tmp_path)
    workspace, *_, result = _chain(workspace)
    assert workspace.plans is not None
    for step in workspace.steps.values():
        workspace.plans.put(step)
    stranger = Workspace(store=workspace.store, plans=workspace.plans)
    made_under = hashing.NUMERICS_EPOCH
    monkeypatch.setattr(hashing, "NUMERICS_EPOCH", made_under + 1)
    entry = commit_result(result, stranger, ledger)
    assert entry.status == "broken_lineage"
    kept = result.operation.digest.removeprefix("sha256:")
    assert entry.reason == (
        f"the kept step {kept}.json was made with an earlier calculation "
        f"(numerics epoch {made_under}, now {made_under + 1})"
    )
    assert entry.content_id == content_hash(result)
    assert entry.result_digest == result_digest(result)
    assert entry.spec_key is None
    assert ledger.entries() == (entry,)
    assert workspace.store is not None
    assert not workspace.store.contains(content_hash(result))


def test_commit_needs_a_store_and_a_plan_store(tmp_path: Path, ledger: RunLedger) -> None:
    with pytest.raises(CommitSetupError, match="no object store or no plan store"):
        commit_result(_raw_signal(), Workspace(), ledger)
    del tmp_path


def test_a_kept_step_is_read_back_and_a_tampered_one_is_refused(tmp_path: Path) -> None:
    plans = PlanStore(root=tmp_path / "plans")
    step = _smooth("sha256:" + "11" * 32)
    digest = plans.put(step)
    assert plans.put(step) == digest
    assert plans.get(digest) == step
    assert plans.get("sha256:" + "22" * 32) is None
    kept = plans.store.object_path(digest)
    kept.write_bytes(kept.read_bytes().replace(b'"window":5', b'"window":7'))
    with pytest.raises(LineageError, match="does not match its digest"):
        plans.get(digest)


def test_the_ledger_keeps_every_attempt_in_order_and_refuses_a_bad_line(
    tmp_path: Path, ledger: RunLedger
) -> None:
    assert ledger.entries() == ()
    first = ledger.append(RunEntry(run_id=new_run_id(), status="broken_lineage", reason="x"))
    second = ledger.append(RunEntry(run_id=new_run_id(), status="stored"))
    assert ledger.entries() == (first, second)
    assert not first.stored
    assert second.stored
    with ledger.path.open("ab") as handle:
        handle.write(b"{not json}\n")
    with pytest.raises(LogError, match="line 3 is not a valid entry"):
        ledger.entries()
    del tmp_path


def test_a_kept_step_that_is_not_valid_is_refused(tmp_path: Path) -> None:
    plans = PlanStore(root=tmp_path / "plans")
    parameters = _smooth("sha256:" + "11" * 32).model_dump(mode="json")
    parameters["method"] = {"method": "moving_average", "window": "five"}
    kept = StoredStep(epoch=NUMERICS_EPOCH, kind="smooth", parameters=parameters)
    registry = Registry()
    registry.register(StoredStep)
    digest = plans.store.put(kept, registry)
    with pytest.raises(LineageError, match="is not a valid step"):
        plans.get(digest)


CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
MISSING_ID = "sha256:" + "00" * 32


def _decode_time(run_id: str) -> int:
    millis = 0
    for character in run_id[:10]:
        millis = millis * 32 + CROCKFORD.index(character)
    return millis


def _second_raw() -> RawSignal:
    first = _raw_signal()
    return RawSignal.model_validate(
        first.model_copy(update={"values": np.array(first.values) * 1.05}).model_dump()
    )


def _lineage(doc: Document, workspace: Workspace) -> Lineage:
    found = lineage_of(doc, workspace)
    assert isinstance(found, Lineage)
    return found


def _merged_pair(workspace: Workspace) -> tuple[Workspace, str, str, PreparedSignal]:
    first, second = _raw_signal(), _second_raw()
    workspace = _read_in(_read_in(workspace, first), second)
    ids = (content_hash(first), content_hash(second))
    workspace, merged = _run(workspace, Merge(sources=ids, weighting="equal"))
    return workspace, ids[0], ids[1], merged


def _diamond(workspace: Workspace) -> tuple[Workspace, PreparedSignal]:
    raw = _raw_signal()
    workspace = _read_in(workspace, raw)
    workspace, narrow = _run(workspace, _smooth(content_hash(raw), 5))
    workspace, wide = _run(workspace, _smooth(content_hash(raw), 7))
    narrow_id = content_hash(narrow)
    workspace, joined = _run(
        workspace, Merge(sources=(narrow_id, content_hash(wide)), weighting="equal")
    )
    return _run(workspace, Merge(sources=(content_hash(joined), narrow_id), weighting="equal"))


def _fake_subprocess(
    monkeypatch: pytest.MonkeyPatch, outcome: subprocess.CompletedProcess[bytes] | BaseException
) -> list[tuple[list[str], dict[str, object]]]:
    calls: list[tuple[list[str], dict[str, object]]] = []

    def run(argv: list[str], **options: object) -> subprocess.CompletedProcess[bytes]:
        calls.append((argv, options))
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def _finished(code: int, stderr: bytes, stdout: bytes = b"") -> subprocess.CompletedProcess[bytes]:
    return subprocess.CompletedProcess(args=[], returncode=code, stdout=stdout, stderr=stderr)


def _stored_chain(tmp_path: Path) -> tuple[Workspace, Lineage, PreparedSignal]:
    workspace = _workspace(tmp_path)
    workspace, *_, result = _chain(workspace)
    lineage = _lineage(result, workspace)
    assert workspace.store is not None
    for root in lineage.recipe.roots:
        workspace.store.put(workspace.fetch(root.content_id))
    return workspace, lineage, result


def test_a_run_id_carries_its_time_in_the_first_ten_characters() -> None:
    assert _decode_time(new_run_id(now_ms=1_700_000_000_123)) == 1_700_000_000_123
    before = time.time_ns() // 1_000_000
    millis = _decode_time(new_run_id())
    assert before <= millis <= time.time_ns() // 1_000_000


RESULT_PREIMAGE = (
    b"spectrafit/result/v1\nraw_signal\n"
    b'{"axis":[0,1],"axis_unit":"eV","source":{"path":"raw/a.dat","sha256":"sha256:'
    + b"ab" * 32
    + b'"},"value_unit":"a.u.","values":[1,2.5]}'
)
RESULT_GOLDEN = "sha256:70c2aa136da8a6f8cacafeefa0aa2218b67ce000727e775604ccc0544404ca8c"


def test_the_result_digest_preimage_is_domain_type_and_canonical_body() -> None:
    raw = RawSignal(
        axis=[0.0, 1.0],
        values=[1.0, 2.5],
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="raw/a.dat", sha256="sha256:" + "ab" * 32),
    )
    assert "sha256:" + hashlib.sha256(RESULT_PREIMAGE).hexdigest() == RESULT_GOLDEN
    assert result_digest(raw) == RESULT_GOLDEN


def test_a_model_only_change_leaves_the_result_digest_and_a_body_change_changes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = RawSignal(
        axis=[0.0, 1.0],
        values=[1.0, 2.5],
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="raw/a.dat", sha256="sha256:" + "ab" * 32),
    )
    content = content_hash(raw)
    version = RawSignal.SCHEMA_VERSION
    monkeypatch.setattr(
        RawSignal, "SCHEMA_VERSION", SchemaVer(model=version.model + 1, revision=0, addition=0)
    )
    assert content_hash(raw) != content
    assert result_digest(raw) == RESULT_GOLDEN
    monkeypatch.undo()
    changed = raw.model_copy(update={"values": [1.0, 2.75]})
    assert result_digest(changed) != RESULT_GOLDEN
    assert result_digest(raw) == RESULT_GOLDEN


def test_replay_rebuilds_every_step_output_and_the_result_digest_in_process(
    tmp_path: Path,
) -> None:
    workspace, lineage, result = _stored_chain(tmp_path)
    assert workspace.store is not None
    report = replay_recipe(lineage.recipe, workspace.store)
    assert report.step_outputs == lineage.step_outputs
    assert report.result_digest == result_digest(result)


def test_replay_rebuilds_a_merge_of_two_raw_signals_with_a_list_binding(tmp_path: Path) -> None:
    workspace, first_id, second_id, merged = _merged_pair(_workspace(tmp_path))
    lineage = _lineage(merged, workspace)
    assert workspace.store is not None
    for root_id in (first_id, second_id):
        workspace.store.put(workspace.fetch(root_id))
    assert [root.content_id for root in lineage.recipe.roots] == [first_id, second_id]
    binding = lineage.recipe.steps[0].inputs[0]
    assert binding.field == "sources"
    assert binding.many is True
    assert binding.nodes == (RootRef(root=0), RootRef(root=1))
    report = replay_recipe(lineage.recipe, workspace.store)
    assert report.step_outputs == (content_hash(merged),)
    assert report.result_digest == result_digest(merged)


def test_a_diamond_lineage_visits_each_shared_parent_once(tmp_path: Path) -> None:
    workspace, final = _diamond(_workspace(tmp_path))
    lineage = _lineage(final, workspace)
    recipe = lineage.recipe
    assert len(recipe.roots) == 1
    assert [step.kind for step in recipe.steps] == ["smooth", "smooth", "merge", "merge"]
    assert len(lineage.step_outputs) == 4
    assert [binding.nodes for binding in (step.inputs[0] for step in recipe.steps)] == [
        (RootRef(root=0),),
        (RootRef(root=0),),
        (StepRef(step=0), StepRef(step=1)),
        (StepRef(step=2), StepRef(step=0)),
    ]


def test_a_diamond_commits_and_replays_in_a_fresh_process(
    tmp_path: Path, ledger: RunLedger
) -> None:
    workspace, final = _diamond(_workspace(tmp_path))
    lineage = _lineage(final, workspace)
    entry = commit_result(final, workspace, ledger)
    assert entry.stored
    assert entry.content_id == content_hash(final)
    assert entry.content_id == lineage.step_outputs[-1]
    assert entry.spec_key == lineage.recipe.spec_key()
    assert entry.result_digest == result_digest(final)
    assert entry.reason is None
    assert ledger.entries() == (entry,)


def test_the_input_fields_of_a_step_say_single_or_many() -> None:
    assert input_fields(Merge) == {"sources": True}
    assert input_fields(Smooth) == {"source": False}
    assert input_fields(Regrid) == {"source": False}


def test_input_ids_list_a_tuple_field_in_order_and_a_single_field_once() -> None:
    first, second = "sha256:" + "01" * 32, "sha256:" + "02" * 32
    assert input_ids(Merge(sources=(second, first))) == (second, first)
    assert input_ids(_smooth(first)) == (first,)


def test_the_spec_names_roots_by_answer_and_dumps_steps_as_json(tmp_path: Path) -> None:
    workspace, _, _, merged = _merged_pair(_workspace(tmp_path))
    spec = _lineage(merged, workspace).recipe.spec()
    assert spec == {
        "version": 1,
        "roots": [result_digest(_raw_signal()), result_digest(_second_raw())],
        "steps": [
            {
                "kind": "merge",
                "parameters": {
                    "step": "merge",
                    "weighting": "equal",
                    "grid": {"kind": "union", "step": "smallest_input", "max_points": 200000},
                    "min_contrib": 1,
                    "birge_warn": 2.0,
                    "birge_global_warn": 1.5,
                },
                "inputs": [
                    {
                        "field": "sources",
                        "nodes": [{"root": 0}, {"root": 1}],
                        "many": True,
                    }
                ],
            }
        ],
    }


def test_a_root_whose_answer_changed_is_refused_with_its_next_step(tmp_path: Path) -> None:
    workspace, lineage, _ = _stored_chain(tmp_path)
    assert workspace.store is not None
    other = _raw_signal().model_copy(update={"value_unit": "counts"})
    root = lineage.recipe.roots[0].model_copy(update={"content_id": workspace.store.put(other)})
    recipe = lineage.recipe.model_copy(update={"roots": (root,)})
    with pytest.raises(LineageError) as caught:
        replay_recipe(recipe, workspace.store)
    assert str(caught.value) == (
        "a stored raw signal does not give the answer the recipe names. "
        "Next step: check the store; the raw signal was replaced."
    )


def test_a_step_that_reads_a_document_its_recipe_does_not_provide_is_refused(
    tmp_path: Path,
) -> None:
    workspace, lineage, _ = _stored_chain(tmp_path)
    assert workspace.store is not None
    first = lineage.recipe.steps[0]
    stray = first.model_copy(update={"parameters": {**first.parameters, "source": MISSING_ID}})
    recipe = lineage.recipe.model_copy(update={"steps": (stray.model_copy(update={"inputs": ()}),)})
    with pytest.raises(LineageError) as caught:
        replay_recipe(recipe, workspace.store)
    assert str(caught.value) == (
        "a step read a document its recipe does not provide. "
        "Next step: rebuild the recipe from the result's lineage."
    )


def test_main_replays_a_request_and_prints_the_report(tmp_path: Path) -> None:
    workspace, lineage, result = _stored_chain(tmp_path)
    assert workspace.store is not None
    request = ReplayRequest(store_root=workspace.store.root, recipe=lineage.recipe)
    code, out, err = replay.main(request.model_dump_json().encode())
    assert (code, err) == (0, "")
    report = ReplayReport.model_validate_json(out)
    assert report.step_outputs == lineage.step_outputs
    assert report.result_digest == result_digest(result)


def test_main_reports_a_spectrafit_error_as_exit_code_two_on_standard_error(
    tmp_path: Path,
) -> None:
    workspace, lineage, _ = _stored_chain(tmp_path)
    assert workspace.store is not None
    other = _raw_signal().model_copy(update={"value_unit": "counts"})
    root = lineage.recipe.roots[0].model_copy(update={"content_id": workspace.store.put(other)})
    recipe = lineage.recipe.model_copy(update={"roots": (root,)})
    request = ReplayRequest(store_root=workspace.store.root, recipe=recipe)
    assert replay.main(request.model_dump_json().encode()) == (
        2,
        "",
        (
            "a stored raw signal does not give the answer the recipe names. "
            "Next step: check the store; the raw signal was replaced."
        ),
    )


@pytest.mark.parametrize("node", [RootRef(root=9), StepRef(step=0)], ids=["root", "step"])
def test_main_rejects_a_graph_position_that_does_not_exist_yet(
    tmp_path: Path, node: RootRef | StepRef
) -> None:
    workspace, lineage, _ = _stored_chain(tmp_path)
    assert workspace.store is not None
    first = lineage.recipe.steps[0]
    binding = first.inputs[0].model_copy(update={"nodes": (node,)})
    step = first.model_copy(update={"inputs": (binding,)})
    recipe = lineage.recipe.model_copy(update={"steps": (step, *lineage.recipe.steps[1:])})
    request = ReplayRequest(store_root=workspace.store.root, recipe=recipe)
    assert replay.main(request.model_dump_json().encode()) == (
        2,
        "",
        (
            "a step reads a graph position the recipe has not made yet. "
            "Next step: rebuild the recipe from the result's lineage."
        ),
    )


def test_a_fresh_replay_starts_our_interpreter_isolated_with_the_request_and_a_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, lineage, result = _stored_chain(tmp_path)
    assert workspace.store is not None
    report = ReplayReport(step_outputs=lineage.step_outputs, result_digest=result_digest(result))
    calls = _fake_subprocess(monkeypatch, _finished(0, b"", report.model_dump_json().encode()))
    assert replay_fresh(lineage.recipe, workspace.store) == report
    request = ReplayRequest(store_root=workspace.store.root, recipe=lineage.recipe)
    assert calls == [
        (
            [sys.executable, "-I", "-m", "spectrafit.project._replay"],
            {
                "input": request.model_dump_json().encode(),
                "capture_output": True,
                "timeout": replay.REPLAY_TIMEOUT_SECONDS,
                "check": False,
            },
        )
    ]


def test_a_fresh_replay_that_runs_too_long_is_a_failure_that_names_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, lineage, _ = _stored_chain(tmp_path)
    assert workspace.store is not None
    calls = _fake_subprocess(monkeypatch, subprocess.TimeoutExpired(cmd="replay", timeout=1.5))
    failure = replay_fresh(lineage.recipe, workspace.store, timeout=1.5)
    assert failure == ReplayFailure(reason="the replay took longer than 1.5 s")
    assert calls[0][1]["timeout"] == 1.5


@pytest.mark.parametrize(
    ("code", "stderr", "reason"),
    [
        (2, b"first\nlast line\n", "the replay process failed with exit code 2: last line"),
        (1, b"first\nlast line\n", "the replay process failed with exit code 1"),
        (2, b"", "the replay process failed with exit code 2"),
        (2, b" \n", "the replay process failed with exit code 2"),
        (2, b"bad \xff byte\n", "the replay process failed with exit code 2: bad � byte"),
    ],
)
def test_a_failed_fresh_replay_quotes_the_last_error_line_only_for_exit_code_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, stderr: bytes, reason: str
) -> None:
    workspace, lineage, _ = _stored_chain(tmp_path)
    assert workspace.store is not None
    _fake_subprocess(monkeypatch, _finished(code, stderr))
    assert replay_fresh(lineage.recipe, workspace.store) == ReplayFailure(reason=reason)


def test_commit_without_a_store_or_without_a_plan_store_names_the_next_step(
    tmp_path: Path, ledger: RunLedger
) -> None:
    expected = (
        "the workspace has no object store or no plan store. "
        "Next step: open the project before committing."
    )
    holds_store = Workspace(store=ObjectStore(root=tmp_path / "store"))
    holds_plans = Workspace(plans=PlanStore(root=tmp_path / "plans"))
    for workspace in (Workspace(), holds_store, holds_plans):
        with pytest.raises(CommitSetupError) as caught:
            commit_result(_raw_signal(), workspace, ledger)
        assert str(caught.value) == expected
    assert ledger.entries() == ()


def test_a_kind_nobody_installed_names_the_kind_and_the_next_step() -> None:
    assert step_class("smooth") is Smooth
    with pytest.raises(LineageError) as caught:
        step_class("nonesuch")
    assert str(caught.value) == (
        "no step of kind 'nonesuch' is installed. Next step: install the package that provides it."
    )


class _NoDocument(BaseModel):
    count: int


class _TwoDocuments(BaseModel):
    first: RawSignal
    second: RawSignal


@pytest.mark.parametrize(
    ("output", "name", "count"),
    [
        (_NoDocument(count=1), "_NoDocument", 0),
        (_TwoDocuments(first=_raw_signal(), second=_second_raw()), "_TwoDocuments", 2),
    ],
)
def test_a_step_output_must_hold_exactly_one_document(
    output: BaseModel, name: str, count: int
) -> None:
    with pytest.raises(LineageError) as caught:
        document_of(output)
    assert str(caught.value) == (
        "the output of type " + name + " holds " + str(count) + " documents. "
        "Next step: run a step that makes exactly one document."
    )


def test_a_document_that_names_no_operation_breaks_the_lineage_at_itself(tmp_path: Path) -> None:
    note = Annotation(
        target=MISSING_ID, author="a", created=datetime(2026, 1, 1, tzinfo=UTC), text="t"
    )
    found = lineage_of(note, _workspace(tmp_path))
    assert found == BrokenLineage(
        content_id=content_hash(note), reason="a annotation names no operation"
    )


def test_a_content_id_nobody_holds_is_refused_with_its_next_step(tmp_path: Path) -> None:
    expected = (
        "a document this result depends on is neither in the session nor stored. "
        "Next step: read the input file into this project, or commit the read or step that made "
        "the document."
    )
    for workspace in (Workspace(), _workspace(tmp_path)):
        with pytest.raises(LineageError) as caught:
            workspace.fetch(MISSING_ID)
        assert str(caught.value) == expected


def test_a_kept_step_is_an_object_of_the_store_named_by_its_digest(tmp_path: Path) -> None:
    root = tmp_path / "deep" / "er" / "plans"
    step = _smooth("sha256:" + "11" * 32)
    digest = PlanStore(root=root).put(step)
    digits = digest.removeprefix("sha256:")
    kept = root / "objects" / digits[:2] / f"{digits}.json"
    assert [path for path in root.rglob("*") if path.is_file()] == [kept]
    assert kept.read_bytes() == canonical_json(
        {
            "doc_type": "step",
            "schema_version": "1-0-0",
            "body": {
                "epoch": NUMERICS_EPOCH,
                "kind": "smooth",
                "parameters": {
                    "step": "smooth",
                    "source": "sha256:" + "11" * 32,
                    "method": {"method": "moving_average", "window": 5},
                    "mask_policy": "raise",
                    "short_run": "copy_unsmoothed",
                },
            },
        }
    )


def test_a_tampered_kept_step_is_refused_with_its_file_name(tmp_path: Path) -> None:
    plans = PlanStore(root=tmp_path / "plans")
    digest = plans.put(_smooth("sha256:" + "11" * 32))
    name = digest.removeprefix("sha256:") + ".json"
    kept = plans.store.object_path(digest)
    original = kept.read_bytes()
    kept.write_bytes(original.replace(b'"window":5', b'"window":7'))
    with pytest.raises(LineageError) as caught:
        plans.get(digest)
    assert str(caught.value) == (
        "the kept step " + name + " does not match its digest. "
        "Next step: delete the file; the step must be run again."
    )
    kept.write_bytes(original.replace(b'"window":5', b'"window":"five"'))
    with pytest.raises(LineageError) as caught:
        plans.get(digest)
    assert str(caught.value) == (
        "the kept step " + name + " does not match its digest. "
        "Next step: delete the file; the step must be run again."
    )


def test_the_ledger_file_is_created_in_its_folder_and_a_bad_line_names_its_number(
    tmp_path: Path,
) -> None:
    (tmp_path / "project" / "runs").mkdir(parents=True)  # an append makes no folder
    ledger = RunLedger(path=tmp_path / "project" / "runs" / "ledger.jsonl")
    ledger.append(RunEntry(run_id=new_run_id(), status="stored"))
    with ledger.path.open("ab") as handle:
        handle.write(b"{not json}\n")
    with pytest.raises(LogError) as caught:
        ledger.entries()
    assert str(caught.value) == (
        "run ledger line 2 is not a valid entry. "
        "Next step: restore the ledger from version control."
    )


def test_a_torn_last_ledger_line_is_left_out_and_cut_off_before_the_next_append(
    ledger: RunLedger, caplog: pytest.LogCaptureFixture
) -> None:
    first = ledger.append(RunEntry(run_id=new_run_id(), status="stored"))
    whole = ledger.path.read_bytes()
    torn = whole + b'{"format":1,"run_id":"01'
    ledger.path.write_bytes(torn)

    assert ledger.entries() == (first,)
    assert ledger.path.read_bytes() == torn
    second = ledger.append(RunEntry(run_id=new_run_id(), status="stored"))

    assert ledger.entries() == (first, second)
    assert ledger.path.read_bytes() == whole + second.model_dump_json().encode() + b"\n"
    assert [record.getMessage() for record in caplog.records] == [
        "run ledger runs.jsonl: left out a torn last line",
        "run ledger runs.jsonl: cut off a torn last line",
    ]


def test_only_the_torn_last_line_is_cut_off_after_several_whole_lines(
    ledger: RunLedger,
) -> None:
    kept = [ledger.append(RunEntry(run_id=new_run_id(), status="stored")) for _ in range(3)]
    whole = ledger.path.read_bytes()
    ledger.path.write_bytes(whole + b'{"format"')
    assert ledger.entries() == tuple(kept)
    last = ledger.append(RunEntry(run_id=new_run_id(), status="stored"))
    assert ledger.entries() == (*kept, last)


def test_a_valid_last_line_without_its_newline_is_kept_and_ended(
    ledger: RunLedger, caplog: pytest.LogCaptureFixture
) -> None:
    first = ledger.append(RunEntry(run_id=new_run_id(), status="stored"))
    whole = ledger.path.read_bytes()
    ledger.path.write_bytes(whole[:-1])

    assert ledger.entries() == (first,)
    second = ledger.append(RunEntry(run_id=new_run_id(), status="stored"))

    assert ledger.entries() == (first, second)
    assert ledger.path.read_bytes() == whole + second.model_dump_json().encode() + b"\n"
    assert [record.getMessage() for record in caplog.records] == [
        "run ledger runs.jsonl: ended a last line that had no newline"
    ]


def test_a_ledger_in_a_symlinked_folder_is_refused_and_nothing_outside_changes(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "runs.jsonl"
    victim.write_bytes(b"keep me")
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "runs").symlink_to(outside)
    ledger = RunLedger(path=tmp_path / "project" / "runs" / "runs.jsonl")
    with pytest.raises(LogWriteError) as caught:
        ledger.append(RunEntry(run_id=new_run_id(), status="stored"))
    assert str(caught.value) == (
        "the folder of run ledger runs.jsonl is a symbolic link. "
        "Next step: replace the link with the folder itself."
    )
    assert victim.read_bytes() == b"keep me"


def test_a_hard_linked_ledger_is_refused_and_nothing_changes(tmp_path: Path) -> None:
    victim = tmp_path / "victim.jsonl"
    victim.write_bytes(b"keep me")
    ledger = RunLedger(path=tmp_path / "runs.jsonl")
    os.link(victim, ledger.path)
    with pytest.raises(LogWriteError) as caught:
        ledger.append(RunEntry(run_id=new_run_id(), status="stored"))
    assert str(caught.value) == (
        "run ledger runs.jsonl is not a plain file of its own. "
        "Next step: replace it with a ledger file that has no other link."
    )
    assert victim.read_bytes() == b"keep me"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX named pipes")
def test_a_named_pipe_at_the_ledger_is_refused(tmp_path: Path) -> None:
    ledger = RunLedger(path=tmp_path / "runs.jsonl")
    os.mkfifo(ledger.path)
    with pytest.raises(LogWriteError, match="is not a plain file of its own"):
        ledger.append(RunEntry(run_id=new_run_id(), status="stored"))


def test_a_ledger_of_one_torn_line_reads_empty_and_takes_the_next_entry(
    ledger: RunLedger,
) -> None:
    ledger.path.write_bytes(b'{"format":1')
    assert ledger.entries() == ()
    entry = ledger.append(RunEntry(run_id=new_run_id(), status="stored"))
    assert ledger.path.read_bytes() == entry.model_dump_json().encode() + b"\n"


def test_every_ledger_line_carries_its_format_and_another_format_is_refused(
    ledger: RunLedger,
) -> None:
    entry = ledger.append(RunEntry(run_id=new_run_id(), status="stored"))
    line = ledger.path.read_bytes()
    assert line.startswith(b'{"format":1,')
    ledger.path.write_bytes(line.replace(b'"format":1', b'"format":2'))
    with pytest.raises(LogError, match="run ledger line 1 is not a valid entry"):
        ledger.entries()
    assert entry.format == 1


@pytest.mark.parametrize(
    "edit", [(b'"epoch":', b'"since":'), (b'"schema_version":"1-0-0"', b'"schema_version":"x"')]
)
def test_a_kept_step_without_its_epoch_or_version_is_refused(
    tmp_path: Path, edit: tuple[bytes, bytes]
) -> None:
    plans = PlanStore(root=tmp_path / "plans")
    digest = plans.put(_smooth("sha256:" + "11" * 32))
    kept = plans.store.object_path(digest)
    assert edit[0] in kept.read_bytes()
    kept.write_bytes(kept.read_bytes().replace(*edit))
    with pytest.raises(LineageError, match="does not match its digest"):
        plans.get(digest)


def test_a_broken_lineage_entry_keeps_the_answer_and_the_document_where_it_stopped(
    tmp_path: Path, ledger: RunLedger
) -> None:
    workspace = _workspace(tmp_path)
    workspace, *_, result = _chain(workspace)
    stranger = Workspace(store=workspace.store, plans=workspace.plans)
    entry = commit_result(result, stranger, ledger)
    assert entry.model_dump(exclude={"run_id"}) == {
        "format": 1,
        "status": "broken_lineage",
        "spec_key": None,
        "result_digest": result_digest(result),
        "content_id": content_hash(result),
        "reason": "no step regrid with this operation was run or kept",
        "flags": (),
    }
    assert ULID.match(entry.run_id)


def test_a_replay_failure_is_recorded_with_its_reason_and_nothing_is_stored(
    tmp_path: Path, ledger: RunLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, final = _diamond(_workspace(tmp_path))
    lineage = _lineage(final, workspace)
    monkeypatch.setattr(commit, "replay_fresh", lambda _recipe, _store: ReplayFailure(reason="x"))
    entry = commit_result(final, workspace, ledger)
    assert entry.model_dump(exclude={"run_id"}) == {
        "format": 1,
        "status": "not_reproducible",
        "spec_key": lineage.recipe.spec_key(),
        "result_digest": result_digest(final),
        "content_id": lineage.step_outputs[-1],
        "reason": "x",
        "flags": (),
    }
    assert workspace.store is not None
    assert not workspace.store.contains(content_hash(final))
    assert ledger.entries() == (entry,)


@pytest.mark.parametrize("which", ["digest", "outputs"])
def test_a_report_that_differs_in_either_identity_is_not_reproducible(
    tmp_path: Path, ledger: RunLedger, monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    workspace, *_, result = _chain(_workspace(tmp_path))
    lineage = _lineage(result, workspace)
    other_id: ContentHash = "sha256:" + "11" * 32
    outputs = lineage.step_outputs if which == "digest" else (lineage.step_outputs[0], other_id)
    other_digest = "sha256:" + "22" * 32
    answer = other_digest if which == "digest" else result_digest(result)
    report = ReplayReport(step_outputs=outputs, result_digest=answer)
    monkeypatch.setattr(commit, "replay_fresh", lambda _recipe, _store: report)
    entry = commit_result(result, workspace, ledger)
    assert entry.status == "not_reproducible"
    assert entry.reason == (
        "the fresh replay made a different result"
        if which == "digest"
        else "the fresh replay made a different result at step 2 (regrid); "
        "the session's object was not made by its recorded steps"
    )
    assert workspace.store is not None
    assert not workspace.store.contains(content_hash(result))


class _Stamped(Step):
    """An unregistered step with a timestamp, the one parameter whose JSON form is not Python's."""

    unit: ClassVar[Unit] = "prepare"
    kind = "stamped"
    summary = "Copy a signal under a timestamped operation."
    output_model: ClassVar[type[BaseModel]] = PreparedSignal

    step: Literal["stamped"] = "stamped"
    source: ContentHash
    stamp: datetime

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> PreparedSignal:
        signal = read_signal(self, self.source, fetch)
        return prepared_signal(
            self, self.source, signal, signal.axis, signal.values, sigma=signal.sigma
        )


STAMP = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def test_a_kept_step_and_a_recipe_hold_every_parameter_as_a_json_value(tmp_path: Path) -> None:
    raw = _raw_signal()
    workspace = _workspace(tmp_path).with_document(raw)
    step = _Stamped(source=content_hash(raw), stamp=STAMP)
    root = tmp_path / "plans"
    digest = PlanStore(root=root).put(step)
    assert ObjectStore(root=root).object_path(digest).read_bytes() == canonical_json(
        {
            "doc_type": "step",
            "schema_version": "1-0-0",
            "body": {
                "epoch": NUMERICS_EPOCH,
                "kind": "stamped",
                "parameters": {
                    "step": "stamped",
                    "source": content_hash(raw),
                    "stamp": "2026-01-02T03:04:05Z",
                },
            },
        }
    )
    workspace, output = workspace.run(step)
    lineage = _lineage(document_of(output), workspace)
    assert lineage.recipe.steps[0].parameters == {
        "step": "stamped",
        "stamp": "2026-01-02T03:04:05Z",
    }


def test_only_the_content_id_fields_of_a_step_are_inputs() -> None:
    assert input_fields(Mask) == {"source": False}
    assert input_fields(_Stamped) == {"source": False}


def test_a_diamond_replays_in_process_to_the_session_outputs(tmp_path: Path) -> None:
    workspace, final = _diamond(_workspace(tmp_path))
    lineage = _lineage(final, workspace)
    assert workspace.store is not None
    workspace.store.put(workspace.fetch(lineage.recipe.roots[0].content_id))
    report = replay_recipe(lineage.recipe, workspace.store)
    assert report.step_outputs == lineage.step_outputs
    assert report.result_digest == result_digest(final)


def test_a_symlink_planted_beside_a_kept_step_is_never_written_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"untouched\n")
    root = tmp_path / "plans"
    step = _smooth("sha256:" + "11" * 32)
    kept = ObjectStore(root=root).object_path(plan_hash(step))
    folder, stem = kept.parent, kept.stem
    folder.mkdir(parents=True)
    (folder / f"{stem}.tmp").symlink_to(outside)
    monkeypatch.setattr(secrets, "token_hex", lambda nbytes: "ab" * nbytes)
    (folder / f".{stem}.{'ab' * 8}.tmp").symlink_to(outside)
    with pytest.raises(FileExistsError):
        PlanStore(root=root).put(step)
    assert outside.read_bytes() == b"untouched\n"
    assert not kept.exists()
    monkeypatch.undo()
    digest = PlanStore(root=root).put(step)
    assert PlanStore(root=root).get(digest) == step
    assert outside.read_bytes() == b"untouched\n"


def test_a_symlink_at_the_run_ledger_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside.jsonl"
    outside.write_bytes(b"")
    ledger = RunLedger(path=tmp_path / "runs.jsonl")
    ledger.path.symlink_to(outside)
    entry = RunEntry(run_id=new_run_id(), status="stored")
    with pytest.raises(LogWriteError) as caught:
        ledger.append(entry)
    assert str(caught.value) == (
        "run ledger runs.jsonl is a symbolic link. "
        "Next step: replace the link with the ledger file itself."
    )
    monkeypatch.setattr(Path, "is_symlink", lambda _self: False)
    with pytest.raises(OSError, match=re.escape(os.strerror(errno.ELOOP))):
        ledger.append(entry)
    assert outside.read_bytes() == b""


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_a_new_run_ledger_honours_the_umask_with_mode_0666(tmp_path: Path) -> None:
    ledger = RunLedger(path=tmp_path / "runs.jsonl")
    old = os.umask(0o022)
    try:
        ledger.append(RunEntry(run_id=new_run_id(), status="stored"))
    finally:
        os.umask(old)
    assert stat.S_IMODE(ledger.path.stat().st_mode) == 0o644


def test_an_edited_raw_signal_with_its_source_unchanged_is_flagged(
    tmp_path: Path, ledger: RunLedger
) -> None:
    raw = _raw_signal()
    workspace = _read_in(_workspace(tmp_path), raw)
    edited = raw.model_copy(update={"values": np.asarray(raw.values) * 1.01})
    assert edited.source == raw.source
    workspace = workspace.with_document(edited)
    edited_id = content_hash(edited)
    flag = RunFlag(
        code="raw_not_stored_when_read",
        content_id=edited_id,
        message=(
            "the raw signal from raw/fe_k.dat was not stored when it was read, so it cannot "
            "be told from an edited copy; store raw signals when they are read"
        ),
    )
    workspace, smoothed = _run(workspace, _smooth(edited_id))
    first = commit_result(smoothed, workspace, ledger)
    assert (first.status, first.flags) == ("stored", (flag,))
    assert workspace.store is not None
    assert workspace.store.contains(edited_id)
    workspace, wider = _run(workspace, _smooth(edited_id, 7))
    again = commit_result(wider, workspace, ledger)
    assert again.flags == (flag,)
    honest, kept = _run(workspace, _smooth(content_hash(raw)))
    assert commit_result(kept, honest, ledger).flags == ()


def test_only_the_root_not_stored_when_read_is_flagged_in_a_merge(
    tmp_path: Path, ledger: RunLedger
) -> None:
    first, second = _raw_signal(), _second_raw()
    workspace = _read_in(_workspace(tmp_path), first).with_document(second)
    ids = (content_hash(first), content_hash(second))
    workspace, merged = _run(workspace, Merge(sources=ids, weighting="equal"))
    entry = commit_result(merged, workspace, ledger)
    assert entry.status == "stored"
    assert [flag.content_id for flag in entry.flags] == [ids[1]]


def test_a_chain_whose_raw_signal_is_gone_breaks_the_lineage_at_the_raw_signal(
    tmp_path: Path,
) -> None:
    workspace, raw_id, _, result = _chain(_workspace(tmp_path))
    without_raw = workspace.model_copy(
        update={
            "store": None,
            "documents": {k: v for k, v in workspace.documents.items() if k != raw_id},
        }
    )
    found = lineage_of(result, without_raw)
    assert isinstance(found, BrokenLineage)
    assert found.content_id == raw_id
    assert "neither in the session nor stored" in found.reason
