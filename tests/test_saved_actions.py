"""Named saved actions: a step sequence kept under a name in the project.

The oracle of the numbers is numpy: two regrids by a bin factor of 2 are the mean over blocks of
four points, written here by hand on dyadic values, so every sum is exact in floating point.
"""

import errno
import json
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from tests.prep_signals import raw

from spectrafit.prep.regrid import BinFactor, Regrid
from spectrafit.project import saved_actions
from spectrafit.project.hashing import content_hash
from spectrafit.project.identities import result_digest
from spectrafit.project.recipe import (
    Lineage,
    LineageError,
    PlanStore,
    Recipe,
    RootRef,
    Workspace,
    document_of,
    lineage_of,
)
from spectrafit.project.replay import ReplayFailure, ReplayReport
from spectrafit.project.saved_actions import (
    ActionError,
    ActionStore,
    replay_action_run,
    run_action,
)
from spectrafit.project.session import init_project, open_project
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import PreparedSignal, RawSignal
from spectrafit.steps.paths import PathPolicy

AXIS: Final = np.arange(8.0)
VALUES_A: Final = np.array([0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0])
VALUES_B: Final = np.array([1.0, 3.0, 5.0, 7.0, 2.0, 6.0, 10.0, 14.0])


def _bin2(source: str) -> Regrid:
    return Regrid(source=source, method="bin_mean", target=BinFactor(factor=(2,)))


def _prepared(workspace: Workspace, step: Regrid) -> tuple[Workspace, PreparedSignal]:
    workspace, output = workspace.run(step)
    made = document_of(output)
    assert isinstance(made, PreparedSignal)
    return workspace, made


def _by_hand(
    workspace: Workspace, dataset: RawSignal
) -> tuple[Workspace, tuple[str, ...], PreparedSignal]:
    """Run the two regrids as a user does, one call after the other.

    Returns:
        The workspace, the content id of each step output and the final signal.
    """
    workspace = workspace.with_document(dataset)
    workspace, first = _prepared(workspace, _bin2(content_hash(dataset)))
    first_id = content_hash(first)
    workspace, second = _prepared(workspace, _bin2(first_id))
    return workspace, (first_id, content_hash(second)), second


def _project(tmp_path: Path) -> tuple[ObjectStore, ActionStore, Workspace]:
    store = ObjectStore(root=tmp_path / "store")
    actions = ActionStore(root=tmp_path / "actions")
    workspace = Workspace(store=store, plans=PlanStore(root=tmp_path / "plans"))
    return store, actions, workspace


def _recipe_of(workspace: Workspace, final: PreparedSignal) -> Recipe:
    found = lineage_of(final, workspace)
    assert isinstance(found, Lineage), found
    return found.recipe


def _two_regrids(tmp_path: Path) -> tuple[ObjectStore, ActionStore, Recipe, RawSignal]:
    """Store dataset A, run the two regrids on it by hand and read their recipe back.

    Returns:
        The store, an action store, the recipe of the chain and dataset A.
    """
    store, actions, workspace = _project(tmp_path)
    dataset = raw(AXIS, VALUES_A)
    store.put(dataset)
    workspace, _, final = _by_hand(workspace, dataset)
    return store, actions, _recipe_of(workspace, final), dataset


def _one_regrid(tmp_path: Path) -> Recipe:
    store, _, workspace = _project(tmp_path / "one")
    dataset = raw(AXIS, VALUES_A)
    store.put(dataset)
    workspace, final = _prepared(workspace.with_document(dataset), _bin2(content_hash(dataset)))
    return _recipe_of(workspace, final)


def test_saved_action_on_second_dataset_equals_the_steps_by_hand(tmp_path: Path) -> None:
    """Saved from dataset A, run on dataset B: every id and the answer equal the hand run on B."""
    store, actions, recipe, _ = _two_regrids(tmp_path)
    actions.save("smooth_twice", recipe)
    dataset_b = raw(AXIS, VALUES_B)
    b_id = store.put(dataset_b)

    run = run_action(actions.get("smooth_twice"), b_id, store)

    _, _, workspace = _project(tmp_path / "hand")
    _, hand_ids, hand_final = _by_hand(workspace, dataset_b)
    assert run.step_outputs == hand_ids
    assert run.result_digest == result_digest(hand_final)
    expected = VALUES_B.reshape(2, 4).mean(axis=1)
    np.testing.assert_array_equal(np.asarray(hand_final.values), expected)
    assert run.dataset == b_id
    assert (run.name, run.version) == ("smooth_twice", 1)


def test_a_read_fault_never_calls_a_saved_action_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused read reaches the caller unchanged; the file itself may be good."""
    _, actions, recipe, _ = _two_regrids(tmp_path)
    saved = actions.save("smooth_twice", recipe)

    def refuse(path: Path, limit: int) -> bytes:
        raise PermissionError(errno.EACCES, f"no read up to {limit}", str(path))

    with monkeypatch.context() as patch:
        patch.setattr("spectrafit.project.saved_actions.read_capped", refuse)
        with pytest.raises(PermissionError):
            actions.get("smooth_twice")
    assert actions.get("smooth_twice") == saved


def test_a_read_fault_never_asks_to_delete_a_kept_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused read of a step says to look at the access; the step itself may be good."""
    plans = PlanStore(root=tmp_path / "plans")
    step = _bin2("sha256:" + "0" * 64)
    digest = plans.put(step)

    def refuse(path: Path, limit: int) -> bytes:
        raise PermissionError(errno.EACCES, f"no read up to {limit}", str(path))

    with monkeypatch.context() as patch:
        patch.setattr("spectrafit.project.store.read_capped", refuse)
        with pytest.raises(LineageError, match="cannot be read") as caught:
            plans.get(digest)
        assert "check that you may read" in caught.value.next_step
        assert "delete" not in str(caught.value)
    assert plans.get(digest) == step


def test_saved_action_on_the_original_dataset_replays_the_original_chain(tmp_path: Path) -> None:
    """The dataset the action was saved from gives the ids of the chain it was read from."""
    store, actions, recipe, dataset = _two_regrids(tmp_path)
    actions.save("smooth_twice", recipe)
    run = run_action(actions.get("smooth_twice"), content_hash(dataset), store)
    assert run.step_outputs == tuple(_by_hand(_project(tmp_path / "again")[2], dataset)[1])


def test_saving_under_an_existing_name_is_refused_without_overwrite(tmp_path: Path) -> None:
    """Refused, the stored version is untouched; an overwrite is version 2, version 1 stays."""
    _, actions, recipe, _ = _two_regrids(tmp_path)
    first = actions.save("smooth_twice", recipe)
    assert first.version == 1
    stored = (tmp_path / "actions").rglob("*.json")
    before = {path: path.read_bytes() for path in stored}

    with pytest.raises(ActionError, match="already exists"):
        actions.save("smooth_twice", _one_regrid(tmp_path))
    assert {path: path.read_bytes() for path in (tmp_path / "actions").rglob("*.json")} == before
    assert actions.versions("smooth_twice") == (1,)

    second = actions.save("smooth_twice", _one_regrid(tmp_path), overwrite=True)
    assert second.version == 2
    assert actions.versions("smooth_twice") == (1, 2)
    assert actions.get("smooth_twice").version == 2
    assert actions.get("smooth_twice", 1) == first
    assert second.digest != first.digest
    assert actions.names() == ("smooth_twice",)


def test_overwrite_of_a_name_that_does_not_exist_is_version_one(tmp_path: Path) -> None:
    """Overwrite is permission, not a requirement: a new name gets version 1."""
    _, actions, recipe, _ = _two_regrids(tmp_path)
    assert actions.save("fresh_name", recipe, overwrite=True).version == 1
    assert actions.save("other_name", recipe).version == 1
    assert actions.names() == ("fresh_name", "other_name")


@pytest.mark.parametrize("name", ["", "Upper", "a__b", "../escape", "a/b", "x" * 65, "_a", "a_"])
def test_a_name_that_is_not_a_step_name_is_refused(tmp_path: Path, name: str) -> None:
    """Names are lower snake case of at most 64 characters: no path can be named."""
    _, actions, recipe, _ = _two_regrids(tmp_path)
    with pytest.raises(ActionError, match="not a valid action name"):
        actions.save(name, recipe)
    assert not (tmp_path / "actions").exists()


def test_a_name_of_64_characters_is_accepted(tmp_path: Path) -> None:
    """The longest allowed name is kept."""
    _, actions, recipe, _ = _two_regrids(tmp_path)
    assert actions.save("x" * 64, recipe).name == "x" * 64


def test_a_recipe_with_two_datasets_is_not_an_action(tmp_path: Path) -> None:
    """An action has one dataset slot: a recipe with two roots is refused."""
    _, actions, recipe, _ = _two_regrids(tmp_path)
    two = recipe.model_copy(update={"roots": (*recipe.roots, recipe.roots[0])})
    with pytest.raises(ActionError, match="exactly one"):
        actions.save("two_roots", two)


def test_unknown_name_and_version_are_refused(tmp_path: Path) -> None:
    """Reading a name or version that was never saved says so."""
    _, actions, recipe, _ = _two_regrids(tmp_path)
    with pytest.raises(ActionError, match="no saved action"):
        actions.get("nothing")
    actions.save("smooth_twice", recipe)
    with pytest.raises(ActionError, match="version 2"):
        actions.get("smooth_twice", 2)
    with pytest.raises(ActionError, match="version 0"):
        actions.get("smooth_twice", 0)


def test_stored_action_replays_in_a_fresh_process_with_the_same_result(tmp_path: Path) -> None:
    """A new `ActionStore` over the folder reads the action; a new Python process replays it."""
    store, actions, recipe, _ = _two_regrids(tmp_path)
    actions.save("smooth_twice", recipe)
    b_id = store.put(raw(AXIS, VALUES_B))
    run = run_action(actions.get("smooth_twice"), b_id, store)

    reread = ActionStore(root=tmp_path / "actions")
    report = replay_action_run(run, reread, store, fresh=True)

    assert isinstance(report, ReplayReport), report
    assert report.step_outputs == run.step_outputs
    assert report.result_digest == run.result_digest
    assert run.result_digest == result_digest(
        _by_hand(_project(tmp_path / "hand")[2], raw(AXIS, VALUES_B))[2]
    )


def test_fresh_replay_refuses_a_store_without_the_dataset(tmp_path: Path) -> None:
    """A dataset the store does not hold is refused by name, not replayed to a wrong result."""
    store, actions, recipe, _ = _two_regrids(tmp_path)
    actions.save("smooth_twice", recipe)
    b_id = store.put(raw(AXIS, VALUES_B))
    run = run_action(actions.get("smooth_twice"), b_id, store)
    empty = ObjectStore(root=tmp_path / "empty")
    with pytest.raises(ActionError, match="not in the project's store"):
        replay_action_run(run, actions, empty, fresh=True)


def test_version_one_run_replays_to_version_one_after_an_overwrite(tmp_path: Path) -> None:
    """Run v1, overwrite to v2, replay the v1 run fresh: the v1 result, bit for bit, not v2's."""
    store, actions, recipe, _ = _two_regrids(tmp_path)
    actions.save("smooth_twice", recipe)
    b_id = store.put(raw(AXIS, VALUES_B))
    run_v1 = run_action(actions.get("smooth_twice"), b_id, store)

    actions.save("smooth_twice", _one_regrid(tmp_path), overwrite=True)
    run_v2 = run_action(actions.get("smooth_twice"), b_id, store)
    assert run_v2.version == 2
    assert run_v2.result_digest != run_v1.result_digest

    report = replay_action_run(run_v1, actions, store, fresh=True)
    assert isinstance(report, ReplayReport), report
    assert report.step_outputs == run_v1.step_outputs
    assert report.result_digest == run_v1.result_digest
    assert len(run_v1.step_outputs) == 2
    assert len(run_v2.step_outputs) == 1


def test_a_changed_version_file_is_refused_on_read_and_replay(tmp_path: Path) -> None:
    """A version file whose steps no longer match its digest is never replayed."""
    store, actions, recipe, _ = _two_regrids(tmp_path)
    actions.save("smooth_twice", recipe)
    b_id = store.put(raw(AXIS, VALUES_B))
    run = run_action(actions.get("smooth_twice"), b_id, store)

    path = tmp_path / "actions" / "smooth_twice" / "v1.json"
    body = json.loads(path.read_text("utf-8"))
    body["steps"][0]["parameters"]["method"] = "bin_sum"
    path.write_text(json.dumps(body), "utf-8")

    with pytest.raises(ActionError, match="do not match its digest"):
        actions.get("smooth_twice")
    with pytest.raises(ActionError, match="do not match its digest"):
        replay_action_run(run, actions, store, fresh=False)


def test_a_run_whose_version_digest_differs_is_refused(tmp_path: Path) -> None:
    """A run names the digest of its version: a version file replaced by another is caught."""
    store, actions, recipe, _ = _two_regrids(tmp_path)
    actions.save("smooth_twice", recipe)
    b_id = store.put(raw(AXIS, VALUES_B))
    run = run_action(actions.get("smooth_twice"), b_id, store)
    forged = run.model_copy(update={"action_digest": "sha256:" + "00" * 32})
    with pytest.raises(ActionError, match="differs from the one the run used"):
        replay_action_run(forged, actions, store, fresh=False)


def test_running_on_a_dataset_the_store_lacks_is_refused(tmp_path: Path) -> None:
    """The dataset must be stored: a replay in a new process reads it from there."""
    store, actions, recipe, _ = _two_regrids(tmp_path)
    saved = actions.save("smooth_twice", recipe)
    with pytest.raises(ActionError, match="not in the project's store"):
        run_action(saved, "sha256:" + "11" * 32, store)


@settings(
    max_examples=12,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(overwrites=st.integers(min_value=0, max_value=4))
def test_every_version_stays_readable_and_numbered_without_gaps(
    tmp_path: Path, overwrites: int
) -> None:
    """After n overwrites the versions are 1..n+1 and each holds the steps it was saved with."""
    base = tmp_path / f"case-{overwrites}-{len(list(tmp_path.iterdir()))}"
    _, actions, recipe, _ = _two_regrids(base)
    saved = [actions.save("smooth_twice", recipe)]
    other = _one_regrid(base)
    saved.extend(actions.save("smooth_twice", other, overwrite=True) for _ in range(overwrites))
    assert actions.versions("smooth_twice") == tuple(range(1, overwrites + 2))
    for item in saved:
        assert actions.get("smooth_twice", item.version) == item


def test_a_bound_project_keeps_its_actions_in_its_state_folder(tmp_path: Path) -> None:
    """The session's store is ``.spectrafit/actions`` below the project root."""
    project = init_project(tmp_path)
    session = open_project(tmp_path, policy=PathPolicy.LOCATE)
    _, _, recipe, _ = _two_regrids(tmp_path / "scratch")
    session.actions.save("smooth_twice", recipe)
    assert (project.root / ".spectrafit" / "actions" / "smooth_twice" / "v1.json").is_file()
    reopened = open_project(tmp_path, policy=PathPolicy.LOCATE)
    assert reopened.actions.names() == ("smooth_twice",)


@pytest.mark.parametrize(("fresh", "calls"), [(True, 1), (False, 0)])
def test_fresh_replay_starts_a_new_process_and_in_process_replay_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, fresh: bool, calls: int
) -> None:
    """``fresh`` decides whether a new Python process replays; both give the run's answer."""
    store, actions, recipe, _ = _two_regrids(tmp_path)
    actions.save("smooth_twice", recipe)
    b_id = store.put(raw(AXIS, VALUES_B))
    run = run_action(actions.get("smooth_twice"), b_id, store)
    started: list[int] = []
    real = saved_actions.replay_fresh

    def counting(given: Recipe, kept: ObjectStore) -> ReplayReport | ReplayFailure:
        started.append(1)
        return real(given, kept)

    monkeypatch.setattr(saved_actions, "replay_fresh", counting)
    report = replay_action_run(run, actions, store, fresh=fresh)
    assert len(started) == calls
    assert isinstance(report, ReplayReport), report
    assert report.result_digest == run.result_digest


def test_a_step_that_reads_a_second_dataset_is_not_run(tmp_path: Path) -> None:
    """An action has one dataset slot: a step naming another root is refused, not run on it."""
    store, actions, recipe, _ = _two_regrids(tmp_path)
    saved = actions.save("smooth_twice", recipe)
    first, second = saved.steps
    (binding,) = first.inputs
    other = binding.model_copy(update={"nodes": (RootRef(root=1),)})
    steps = (first.model_copy(update={"inputs": (other,)}), second)
    action = saved.model_copy(update={"steps": steps})

    with pytest.raises(ActionError) as raised:
        run_action(action, store.put(raw(AXIS, VALUES_B)), store)

    assert (raised.value.problem, raised.value.next_step) == (
        "a step of smooth_twice reads a dataset other than the slot",
        "save the recipe of a result made from one dataset",
    )


def test_refused_replays_say_how_to_go_on(tmp_path: Path) -> None:
    store, actions, recipe, _ = _two_regrids(tmp_path)
    actions.save("smooth_twice", recipe)
    run = run_action(actions.get("smooth_twice"), store.put(raw(AXIS, VALUES_B)), store)
    forged = run.model_copy(update={"action_digest": "sha256:" + "00" * 32})

    with pytest.raises(ActionError) as differs:
        replay_action_run(forged, actions, store, fresh=False)
    with pytest.raises(ActionError) as absent:
        replay_action_run(run, actions, ObjectStore(root=tmp_path / "empty"), fresh=False)

    assert differs.value.next_step == "restore the version file from the project's history"
    assert absent.value.next_step == "store the dataset first; a replay reads it from there"


def test_a_replay_starts_a_new_process_unless_told_otherwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default is the stronger check: nothing of this process can help the replay."""
    store, actions, recipe, _ = _two_regrids(tmp_path)
    actions.save("smooth_twice", recipe)
    run = run_action(actions.get("smooth_twice"), store.put(raw(AXIS, VALUES_B)), store)
    started: list[int] = []
    real = saved_actions.replay_fresh

    def counting(given: Recipe, kept: ObjectStore) -> ReplayReport | ReplayFailure:
        started.append(1)
        return real(given, kept)

    monkeypatch.setattr(saved_actions, "replay_fresh", counting)
    replay_action_run(run, actions, store)

    assert started == [1]
