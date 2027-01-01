"""Named saved actions: a step sequence kept in the project under a name.

An action is the steps of a `Recipe` with one open slot, the dataset: the recipe read from a
result's lineage (`lineage_of`) has the stored raw signal it started from as its one root, and
the action keeps its steps and drops that root. `ActionStore.save` files the steps as
``<name>/v<N>.json``; a name is unique, saving under a taken name needs ``overwrite=True`` and
then writes version N+1. A version file is never changed or removed, so every version stays
readable, and it carries a digest of its name, number and steps that is checked on every read.

`run_action` puts a stored dataset in the slot and runs the steps with the same loop as a
replay (`replay_recipe`), so a run equals the steps run by hand on that dataset, bit for bit.
It returns an `ActionRun`: the name, the version and its digest, the dataset, the id of each
step output and the ResultDigest. `replay_action_run` reads that version again, never the
latest, and replays it, by default in a new Python process.
"""

import errno
import hashlib
import os
import re
from pathlib import Path
from typing import ClassVar, Final

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from spectrafit.errors import SpectraFitError
from spectrafit.project.hashing import ContentHash
from spectrafit.project.identities import Digest, result_digest
from spectrafit.project.recipe import Recipe, RecipeRoot, RecipeStep, RootRef
from spectrafit.project.registry import REGISTRY
from spectrafit.project.replay import (
    ReplayFailure,
    ReplayReport,
    replay_fresh,
    replay_recipe,
)
from spectrafit.project.store import ObjectStore, temporary_beside, write_new_file
from spectrafit.schema import canonical_json, parse_json
from spectrafit.schema.io import MAX_LOG_BYTES, read_capped
from spectrafit.steps import STEP_NAME_PATTERN

ACTION_FORMAT: Final = 1
"""Format of a version file; a change of the file layout bumps it."""

_VERSION_FILE: Final = re.compile(r"^v([1-9][0-9]*)\.json$")


class ActionError(SpectraFitError):
    """A saved action cannot be saved, read or run as asked."""


class SavedAction(BaseModel):
    """One version of a named action.

    Attributes:
        name (str): The action's name, unique in the project; lower snake case.
        version (int): 1 for the first save, one more for each overwrite.
        steps (tuple[RecipeStep, ...]): The steps, parents first; their inputs name the one
            dataset slot as root 0 and earlier steps by position.
        digest (Digest): SHA-256 of the canonical name, version and steps.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    name: str
    version: int = Field(ge=1)
    steps: tuple[RecipeStep, ...] = Field(min_length=1)
    digest: Digest


class ActionRun(BaseModel):
    """What running one version of an action on one dataset made.

    Attributes:
        name (str): The action's name.
        version (int): The version that ran.
        action_digest (Digest): The digest of that version, so a replay finds the same steps.
        dataset (ContentHash): Content id of the dataset in the slot.
        step_outputs (tuple[ContentHash, ...]): Content id of each step output, in order.
        result_digest (Digest): ResultDigest of the last step's output.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    version: int = Field(ge=1)
    action_digest: Digest
    dataset: ContentHash
    step_outputs: tuple[ContentHash, ...] = Field(min_length=1)
    result_digest: Digest


class _ActionFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    format: int
    name: str
    version: int = Field(ge=1)
    steps: tuple[RecipeStep, ...] = Field(min_length=1)
    digest: Digest


def _digest(name: str, version: int, steps: tuple[RecipeStep, ...]) -> Digest:
    """Hash what makes a version: its name, number and steps.

    Args:
        name (str): The action's name.
        version (int): The version number.
        steps (tuple[RecipeStep, ...]): The steps.

    Returns:
        Digest: ``sha256:`` plus 64 hex digits.
    """
    body: dict[str, JsonValue] = {
        "name": name,
        "version": version,
        "steps": [step.model_dump(mode="json") for step in steps],
    }
    return "sha256:" + hashlib.sha256(canonical_json(body)).hexdigest()


class ActionStore(BaseModel):
    """The saved actions of a project, one folder per name and one file per version.

    Attributes:
        root (Path): Folder of the actions; created by the first save.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    root: Path

    def names(self) -> tuple[str, ...]:
        """List the saved names.

        Returns:
            tuple[str, ...]: The names, sorted.
        """
        if not self.root.is_dir():
            return ()
        return tuple(sorted(path.name for path in self.root.iterdir() if path.is_dir()))

    def versions(self, name: str) -> tuple[int, ...]:
        """List the versions of a name.

        Args:
            name (str): The action's name.

        Returns:
            tuple[int, ...]: The version numbers, ascending; empty for an unknown name.
        """
        folder = self.root / name
        if not _valid_name(name) or not folder.is_dir():
            return ()
        found = (_VERSION_FILE.match(path.name) for path in folder.iterdir())
        return tuple(sorted(int(match.group(1)) for match in found if match is not None))

    def save(self, name: str, recipe: Recipe, *, overwrite: bool = False) -> SavedAction:
        """Keep the steps of a recipe under a name.

        Args:
            name (str): The name; lower snake case of at most 64 characters.
            recipe (Recipe): A recipe with exactly one root, the dataset it was made from;
                only its steps are kept.
            overwrite (bool): Permit a new version of a name that exists.

        Returns:
            SavedAction: The version written: 1 for a new name, else one above the latest.

        Raises:
            ActionError: If the name is not valid, the recipe does not have exactly one root,
                the name exists and ``overwrite`` is False, or another save took the version
                at the same time.
        """
        _require_name(name)
        if len(recipe.roots) != 1:
            problem = f"an action has one dataset slot, the recipe has {len(recipe.roots)} roots"
            raise ActionError(problem, "save the recipe of a result made from exactly one dataset")
        taken = self.versions(name)
        if taken and not overwrite:
            problem = f"an action named {name} already exists, at version {taken[-1]}"
            raise ActionError(problem, "choose another name, or save again with overwrite")
        version = taken[-1] + 1 if taken else 1
        saved = SavedAction(
            name=name,
            version=version,
            steps=recipe.steps,
            digest=_digest(name, version, recipe.steps),
        )
        self._write(saved)
        return saved

    def get(self, name: str, version: int | None = None) -> SavedAction:
        """Read a version; the latest if none is named.

        Args:
            name (str): The action's name.
            version (int | None): The version, or None for the latest.

        Returns:
            SavedAction: The version.

        Raises:
            ActionError: If the name or the version is not saved, or the file is not a valid
                action file or does not match its digest.
            OSError: If the file cannot be read; it may still be a good action file.
        """  # noqa: DOC502  # OSError comes from the file system
        taken = self.versions(name)
        if not taken:
            problem = f"no saved action is named {name}"
            raise ActionError(problem, "list the names with the action store, or save it first")
        chosen = taken[-1] if version is None else version
        if chosen not in taken:
            problem = f"action {name} has no version {chosen}; it has {taken[0]} to {taken[-1]}"
            raise ActionError(problem, "read a version that was saved")
        return self._read(name, chosen)

    def _path(self, name: str, version: int) -> Path:
        return self.root / name / f"v{version}.json"

    def _write(self, saved: SavedAction) -> None:
        path = self._path(saved.name, saved.version)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, JsonValue] = {
            "format": ACTION_FORMAT,
            "name": saved.name,
            "version": saved.version,
            "steps": [step.model_dump(mode="json") for step in saved.steps],
            "digest": saved.digest,
        }
        temporary = temporary_beside(path)
        try:
            write_new_file(temporary, canonical_json(payload))
            try:
                os.link(temporary, path)
            except FileExistsError as error:
                problem = f"version {saved.version} of {saved.name} was saved at the same time"
                raise ActionError(problem, "read the latest version and save again") from error
        finally:
            temporary.unlink(missing_ok=True)

    def _read(self, name: str, version: int) -> SavedAction:
        path = self._path(name, version)
        try:
            body = _ActionFile.model_validate(parse_json(read_capped(path, MAX_LOG_BYTES)))
            digest = _digest(body.name, body.version, body.steps)
        except (OSError, ValueError) as error:
            if isinstance(error, OSError) and error.errno != errno.EFBIG:
                raise
            problem = f"the file of {name} version {version} is not a valid action file"
            raise ActionError(problem, "restore it from the project's history") from error
        if body.format != ACTION_FORMAT or (body.name, body.version) != (name, version):
            problem = f"the file of {name} version {version} is not a valid action file"
            raise ActionError(problem, "restore it from the project's history")
        if body.digest != digest:
            problem = f"the steps of {name} version {version} do not match its digest"
            raise ActionError(problem, "restore the file from the project's history")
        return SavedAction(
            name=body.name, version=body.version, steps=body.steps, digest=body.digest
        )


def _valid_name(name: str) -> bool:
    return re.fullmatch(STEP_NAME_PATTERN, name) is not None and len(name) <= 64  # noqa: PLR2004  # StepName's limit


def _require_name(name: str) -> None:
    """Refuse a name that is not a `StepName`, so no name can reach outside the folder.

    Args:
        name (str): The name.

    Raises:
        ActionError: If it is not lower snake case of 1 to 64 characters.
    """
    if not _valid_name(name):
        problem = f"{name!r} is not a valid action name"
        raise ActionError(
            problem, "use lower snake case of at most 64 characters, e.g. smooth_twice"
        )


def _recipe_for(action: SavedAction, dataset: ContentHash, store: ObjectStore) -> Recipe:
    """Put a stored dataset into the slot of an action's steps.

    Args:
        action (SavedAction): The version.
        dataset (ContentHash): Content id of the dataset.
        store (ObjectStore): The store that holds it.

    Returns:
        Recipe: The steps with the dataset as their one root.

    Raises:
        ActionError: If the store does not hold the dataset, or a step reads a root other
            than the slot.
    """
    if not store.contains(dataset):
        problem = f"the dataset {dataset} is not in the project's store"
        raise ActionError(problem, "store the dataset first; a replay reads it from there")
    for step in action.steps:
        for binding in step.inputs:
            if any(isinstance(node, RootRef) and node.root != 0 for node in binding.nodes):
                problem = f"a step of {action.name} reads a dataset other than the slot"
                raise ActionError(problem, "save the recipe of a result made from one dataset")
    root = RecipeRoot(
        content_id=dataset, result_digest=result_digest(store.fetch(dataset, REGISTRY))
    )
    return Recipe(roots=(root,), steps=action.steps)


def run_action(action: SavedAction, dataset: ContentHash, store: ObjectStore) -> ActionRun:
    """Run a version of an action on a stored dataset.

    Args:
        action (SavedAction): The version to run.
        dataset (ContentHash): Content id of the dataset; the store must hold it.
        store (ObjectStore): The project's object store.

    Returns:
        ActionRun: The run, which names the version, so a replay uses these steps; a dataset
            the store does not hold is refused with `ActionError`.
    """  # raised by the helper that puts the dataset in the slot
    report = replay_recipe(_recipe_for(action, dataset, store), store)
    return ActionRun(
        name=action.name,
        version=action.version,
        action_digest=action.digest,
        dataset=dataset,
        step_outputs=report.step_outputs,
        result_digest=report.result_digest,
    )


def replay_action_run(
    run: ActionRun, actions: ActionStore, store: ObjectStore, *, fresh: bool = True
) -> ReplayReport | ReplayFailure:
    """Replay a run with the version it used, not the latest.

    Args:
        run (ActionRun): The run.
        actions (ActionStore): Holds the version.
        store (ObjectStore): Holds the dataset.
        fresh (bool): Replay in a new Python process (the default), else in this one.

    Returns:
        ReplayReport | ReplayFailure: What the replay made; compare it with the run's
            ``step_outputs`` and ``result_digest``.

    Raises:
        ActionError: If the version is not saved, or its digest differs from the one the run
            used, or the store does not hold the dataset.
    """
    action = actions.get(run.name, run.version)
    if action.digest != run.action_digest:
        problem = f"version {run.version} of {run.name} differs from the one the run used"
        raise ActionError(problem, "restore the version file from the project's history")
    recipe = _recipe_for(action, run.dataset, store)
    if fresh:
        return replay_fresh(recipe, store)
    return replay_recipe(recipe, store)
