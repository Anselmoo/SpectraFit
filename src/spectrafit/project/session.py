"""A bound project: its layout, init, binding and the path walk every door runs.

A door binds at most one project per process, never by discovery from the working folder. The state
of a bound project is the ``.spectrafit`` folder below the root:
``project.json`` (`ProjectManifest`), which names the store and the logs with the version of each,
``store/`` (`ObjectStore`), which holds the documents and the steps that made them, the logs
``runs.jsonl`` (`RunLedger`), ``operations.jsonl`` (`OperationLog`) and ``annotations.jsonl``
(`AnnotationLog`), ``working-copy/`` (the bytes of the human TOML files before each command, made
with the first one) and ``cache/``, the one place for files that can be rebuilt from the others (the
project index). Every layout path is relative to the root, so a project folder moves or copies as a
whole.

Only `init_project` creates ``.spectrafit`` and its manifest; `open_project` refuses a folder
without them, and no ledger append creates them. A project of an older layout may have no manifest
and keeps its steps in ``plans/``: `init_project` converts it once and leaves every old file where
it is. `ProjectSession` holds the collaborators of one bound project and the current `Workspace`;
it writes nothing itself. `resolve_step_paths` is the one walk of a step's `ProjectPath` values,
run by the library runner before any step runs.
"""

import os
import stat
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Final, assert_never

from pydantic import BaseModel

from spectrafit.errors import LogError, SchemaError, SpectraFitError, describe, location, shorten
from spectrafit.project.annotations import AnnotationLog, old_decision_problem
from spectrafit.project.hashing import content_hash_of_body
from spectrafit.project.home import user_home
from spectrafit.project.ledger import LEDGER_FORMAT, RunLedger
from spectrafit.project.operation_log import OPERATION_LOG_FORMAT, OperationLog
from spectrafit.project.paths import (
    InsideProject,
    ManifestPart,
    OutsideProject,
    ProjectManifest,
    ProjectPathError,
    ProjectRoot,
    is_real_folder,
)
from spectrafit.project.recipe import PlanStore, Workspace, convert_plans
from spectrafit.project.refs import RefStore
from spectrafit.project.registry import STATE_REGISTRY
from spectrafit.project.saved_actions import ActionStore
from spectrafit.project.store import ObjectStore, temporary_beside, write_new_file
from spectrafit.project.tiers import _check_path
from spectrafit.project.working_copy import BLOB_FOLDER, WorkingCopy, take_working_copy
from spectrafit.schema import (
    Document,
    SchemaVer,
    dump_envelope,
    read_stored,
)
from spectrafit.schema.io import MAX_LOG_BYTES, read_capped, read_envelope
from spectrafit.steps import Step
from spectrafit.steps.paths import PathPolicy, ProjectPath

PROJECT_ENV: Final[str] = "SPECTRAFIT_PROJECT"
"""Variable a CLI or MCP door binds from when no ``--project`` is given."""

STATE_FOLDER: Final[str] = ".spectrafit"
"""Folder of a project's state, below the root."""

STORE_FOLDER: Final[str] = "store"
PLANS_FOLDER: Final[str] = "plans"
"""Where an older layout kept the steps; `init_project` reads it, nothing writes it."""

REFS_FOLDER: Final[str] = "refs"
ACTIONS_FOLDER: Final[str] = "actions"
CACHE_FOLDER: Final[str] = "cache"
RUNS_FILE: Final[str] = "runs.jsonl"
OPERATIONS_FILE: Final[str] = "operations.jsonl"
ANNOTATIONS_FILE: Final[str] = "annotations.jsonl"
MANIFEST: Final[str] = "project.json"
"""The manifest of the project, inside `STATE_FOLDER`."""

_STATE_FOLDERS: Final = (STORE_FOLDER, CACHE_FOLDER)
"""The folders `init_project` makes inside `STATE_FOLDER`; the ledgers are files."""


def _line_format(number: int) -> str:
    return str(SchemaVer(model=number, revision=0, addition=0))


CURRENT_MANIFEST: Final = ProjectManifest(
    store=ManifestPart(name="store", path=STORE_FOLDER, version="1-0-0"),
    logs=(
        ManifestPart(name="runs", path=RUNS_FILE, version=_line_format(LEDGER_FORMAT)),
        ManifestPart(
            name="operations", path=OPERATIONS_FILE, version=_line_format(OPERATION_LOG_FORMAT)
        ),
        ManifestPart(name="annotations", path=ANNOTATIONS_FILE, version="1-0-0"),
    ),
)
"""The layout this release writes; the lines of the annotation log are envelopes of documents."""

_INIT_STEP: Final = "run sf project init on the folder, or sf.init_project(path)"
_CONVERT_STEP: Final = f"{_INIT_STEP}, once; it brings the project up to date and removes no file"
_UPDATE_STEP: Final = "update SpectraFit to open it"


class ProjectBindingError(SpectraFitError):
    """No project is bound, or the folder given cannot be bound."""


class PathOutsideProjectError(SpectraFitError):
    """A path a client gave is not admitted inside the bound project."""


def project_from_environment(*, environ: Mapping[str, str] | None = None) -> Path | None:
    """Read `SPECTRAFIT_PROJECT`: unset is unbound, empty or relative is refused.

    The rule is the one of `SPECTRAFIT_HOME`: a variable that is set never
    reads as unbound. The facade never calls this; only the CLI and MCP doors do.

    Args:
        environ (Mapping[str, str] | None): For tests only; None reads ``os.environ``.

    Returns:
        Path | None: The absolute root as given, or None when the variable is unset.

    Raises:
        ProjectBindingError: If the variable is empty, relative or holds a NUL byte.
    """
    variables = os.environ if environ is None else environ
    value = variables.get(PROJECT_ENV)
    if value is None:
        return None
    if value == "":
        problem = f"{PROJECT_ENV} is set but empty"
        raise ProjectBindingError(problem, f"set {PROJECT_ENV} to an absolute folder or unset it")
    if "\0" in value:
        problem = f"{PROJECT_ENV} contains a NUL byte"
        raise ProjectBindingError(problem, f"set {PROJECT_ENV} to an absolute folder")
    if not Path(value).is_absolute():
        problem = f"{PROJECT_ENV} is a relative path"
        raise ProjectBindingError(problem, f"set {PROJECT_ENV} to an absolute folder")
    return Path(value)


def binding_root(option: Path | None, *, environ: Mapping[str, str] | None = None) -> Path | None:
    """Choose the root a CLI or MCP door binds: ``--project``, then the variable, else None.

    A relative ``--project`` (``--project .``) is read once against the working folder,
    here, so a later change of the working folder never moves the binding.

    Args:
        option (Path | None): The ``--project`` value; None when not given.
        environ (Mapping[str, str] | None): For tests only; None reads ``os.environ``.

    Returns:
        Path | None: The absolute root to bind, or None for unbound.
    """
    if option is not None:
        return option if option.is_absolute() else Path.cwd() / option
    return project_from_environment(environ=environ)


class ProjectSession:
    """One bound project: its stores, ledgers, path policy and current workspace.

    Named state: the session replaces its `Workspace` after a step run,
    so the notebook and the MCP server keep the documents made in the session. It writes
    nothing itself; the classes it holds do. Build it with `open_project`; a step never
    receives it.
    """

    def __init__(self, *, project: ProjectRoot, policy: PathPolicy) -> None:
        """Hold the collaborators of one project, all in the ``.spectrafit`` folder below the root.

        Args:
            project (ProjectRoot): The project, root resolved.
            policy (PathPolicy): How paths a client gives are admitted.
        """
        state = project.root / STATE_FOLDER
        self._project: Final = project
        self._policy: Final = policy
        self._store: Final = ObjectStore(root=state / STORE_FOLDER)
        self._plans: Final = PlanStore(root=state / STORE_FOLDER)
        self._refs: Final = RefStore(root=state / REFS_FOLDER)
        self._actions: Final = ActionStore(root=state / ACTIONS_FOLDER)
        self._runs: Final = RunLedger(path=state / RUNS_FILE)
        self._operations: Final = OperationLog(path=state / OPERATIONS_FILE)
        self._annotations: Final = AnnotationLog(path=state / ANNOTATIONS_FILE)
        self._workspace = Workspace(store=self._store, plans=self._plans, refs=self._refs)

    @property
    def project(self) -> ProjectRoot:
        """The bound project root.

        Returns:
            ProjectRoot: The root, resolved once at binding.
        """
        return self._project

    @property
    def policy(self) -> PathPolicy:
        """The path policy the door chose at binding.

        Returns:
            PathPolicy: `STRICT` at MCP, `LOCATE` at the CLI, facade and library.
        """
        return self._policy

    @property
    def store(self) -> ObjectStore:
        """The project's object store, ``.spectrafit/store``.

        Returns:
            ObjectStore: The store.
        """
        return self._store

    @property
    def plans(self) -> PlanStore:
        """The steps that the project's object store keeps.

        Returns:
            PlanStore: The steps, in the store of `store`.
        """
        return self._plans

    @property
    def refs(self) -> RefStore:
        """The project's refs, ``.spectrafit/refs``; the folder appears with the first ref.

        Returns:
            RefStore: The refs.
        """
        return self._refs

    @property
    def actions(self) -> ActionStore:
        """The project's named saved actions, ``.spectrafit/actions``.

        Returns:
            ActionStore: The store; its folder exists once an action was saved.
        """
        return self._actions

    @property
    def runs(self) -> RunLedger:
        """The project's run ledger, ``.spectrafit/runs.jsonl``.

        Returns:
            RunLedger: The ledger.
        """
        return self._runs

    @property
    def operations(self) -> OperationLog:
        """The project's operation log, ``.spectrafit/operations.jsonl``.

        Returns:
            OperationLog: The log.
        """
        return self._operations

    @property
    def annotations(self) -> AnnotationLog:
        """The project's annotation log, ``.spectrafit/annotations.jsonl``.

        Returns:
            AnnotationLog: The log; its file appears with the first entry.
        """
        return self._annotations

    @property
    def working_copy_blobs(self) -> Path:
        """The folder that keeps the working copies, ``.spectrafit/working-copy``.

        Returns:
            Path: The folder; it exists once a file was kept.
        """
        return self._project.root / STATE_FOLDER / BLOB_FOLDER

    def take_working_copy(self) -> WorkingCopy:
        """Read ``datasets/*.toml`` and ``claims/*.toml`` as they are now.

        Returns:
            WorkingCopy: The files with their bytes; nothing is written.
        """
        return take_working_copy(self._project, self.working_copy_blobs)

    @property
    def workspace(self) -> Workspace:
        """The documents and steps of this session so far.

        Returns:
            Workspace: The current value.
        """
        return self._workspace

    def replace_workspace(self, workspace: Workspace) -> None:
        """Keep the workspace a step run returned.

        Args:
            workspace (Workspace): The new value; it must read the session's stores and refs.

        Raises:
            ValueError: If it reads another store, plan store or refs.
        """
        if (
            workspace.store != self._store
            or workspace.plans != self._plans
            or workspace.refs != self._refs
        ):
            message = "a session keeps only a workspace over its own stores"
            raise ValueError(message)
        self._workspace = workspace

    def fetch(self, content_id: str) -> Document:
        """Read a document made in this session or kept in the store (`FetchDocument`).

        Args:
            content_id (str): The id.

        Returns:
            Document: The document.
        """
        return self._workspace.fetch(content_id)


def init_project(root: Path) -> ProjectRoot:
    """Create the state folder of a project in an existing folder.

    Makes the ``.spectrafit`` folder below the root with ``store/``, ``cache/`` and the manifest;
    the ledgers are created by their first append. A folder that is already a
    project is kept as it is and only gets a missing part. No symbolic link is followed or created.

    A project of an older layout is converted: each step file in ``plans/`` is
    checked and stored as a step document, then the manifest is written. The manifest comes last, so
    a conversion that was cut short is simply repeated. ``plans/`` and every other file stay as they
    were. A manifest of an older layout is replaced by the current one. An annotation log with a QC
    decision of an older format cannot be read; that is said once the project is converted, since
    the decision is recorded again in the converted project, and on each further init until the
    line is gone.

    Args:
        root (Path): The project folder; it must exist.

    Returns:
        ProjectRoot: The project, root resolved.

    Raises:
        ProjectBindingError: If the folder does not exist; if its ``.spectrafit`` would be
            the user-level folder (`user_home`, e.g. a root of the home folder with neither
            a variable that moves the user-level folder); if ``.spectrafit`` or a part of
            it is a symbolic link or not a folder; if the manifest is damaged or of a newer
            release; or if a step of a project of an older layout cannot be
            converted. Nothing is converted then. Also if the annotation log holds a QC decision of
            an older format: the text names the lines and says that the project is converted.
    """
    project = _existing_root(root, "create the folder first, then init it")
    state = project.root / STATE_FOLDER
    problem = _user_folder_problem(project)
    if problem is not None:
        raise ProjectBindingError(problem, "init a project folder below the home folder")
    _require_real(project, PurePosixPath(STATE_FOLDER), "remove the link, then init again")
    state.mkdir(exist_ok=True)
    for name in _STATE_FOLDERS:
        relative = PurePosixPath(STATE_FOLDER, name)
        _require_real(project, relative, "remove the link, then init again")
        (project.root / relative).mkdir(exist_ok=True)
    _require_no_links(project)
    _bring_up_to_date(state)
    _require_no_old_decision(state)
    return project


def _require_no_old_decision(state: Path) -> None:
    """Name the lines of the annotation log that stop every reader of it.

    Args:
        state (Path): The state folder, converted.

    Raises:
        ProjectBindingError: If the log holds a QC decision of an older format, or
            cannot be opened.
    """
    named = f"{STATE_FOLDER}/{ANNOTATIONS_FILE}"
    try:
        found = old_decision_problem(AnnotationLog(path=state / ANNOTATIONS_FILE))
    except (OSError, LogError) as error:
        problem = f"the project is converted, but {named} cannot be read ({describe(error)})"
        raise ProjectBindingError(problem, "restore the log from a backup") from error
    if found is not None:
        problem = f"the project is converted, but in {named} {found[0]}"
        raise ProjectBindingError(problem, found[1])


def _bring_up_to_date(state: Path) -> None:
    """Convert an older project and write the manifest if it is not the current one.

    Args:
        state (Path): The state folder, real and without links.

    Raises:
        ProjectBindingError: If the manifest cannot be read or is of a newer release, or a step
            file cannot be converted.
    """
    found = _read_manifest(state / MANIFEST)
    if found is not None and _is_newer(found):
        raise ProjectBindingError(_NEWER, _UPDATE_STEP)
    try:
        convert_plans(state / PLANS_FOLDER, PlanStore(root=state / STORE_FOLDER))
    except SpectraFitError as error:
        problem = f"the project has an older layout and cannot be converted: {error.problem}"
        raise ProjectBindingError(problem, error.next_step) from error
    if found is None or _is_behind(found):
        path = state / MANIFEST
        temporary = temporary_beside(path)
        try:
            write_new_file(temporary, dump_envelope(CURRENT_MANIFEST))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


_NEWER: Final = "the project was written by a newer SpectraFit"


def _read_manifest(path: Path) -> ProjectManifest | None:
    """Read the manifest of a project.

    Args:
        path (Path): The file.

    Returns:
        ProjectManifest | None: The manifest; None if there is no file.

    Raises:
        ProjectBindingError: If the file cannot be read or is no manifest this release reads.
    """
    try:
        raw = read_capped(path, MAX_LOG_BYTES)
        envelope = read_envelope(raw)
        # the type of the file is checked by read_stored; it may hold text that has no hash
        content_id = content_hash_of_body(
            ProjectManifest.DOC_TYPE, SchemaVer.parse(envelope.schema_version).model, envelope.body
        )
        return read_stored(ProjectManifest, raw, STATE_REGISTRY, content_id).document
    except FileNotFoundError:
        return None
    except (OSError, SchemaError) as error:
        problem = f"the manifest {STATE_FOLDER}/{path.name} cannot be read ({describe(error)})"
        next_step = "restore it from a backup, or update SpectraFit if a newer one wrote it"
        raise ProjectBindingError(problem, next_step) from error


def _is_newer(found: ProjectManifest) -> bool:
    """Tell whether a manifest names a part or a layout that this release does not know.

    Args:
        found (ProjectManifest): The manifest of the project.

    Returns:
        bool: True for another part, another place of a part, or a newer MODEL or REVISION of one.
            A newer ADDITION is one that this release can still work with.
    """
    known = {part.name: part for part in CURRENT_MANIFEST.parts()}
    for part in found.parts():
        mine = known.get(part.name)
        if mine is None or mine.path != part.path:
            return True
        theirs, ours = SchemaVer.parse(part.version), SchemaVer.parse(mine.version)
        if (theirs.model, theirs.revision) > (ours.model, ours.revision):
            return True
    return False


def _is_behind(found: ProjectManifest) -> bool:
    """Tell whether a manifest lacks a part of this release or has an older version of one.

    Args:
        found (ProjectManifest): The manifest of the project.

    Returns:
        bool: True if `init_project` has to write it again.
    """
    written = {part.name: SchemaVer.parse(part.version) for part in found.parts()}
    return any(
        part.name not in written or written[part.name] < SchemaVer.parse(part.version)
        for part in CURRENT_MANIFEST.parts()
    )


def _require_current(state: Path) -> None:
    """Refuse a project whose layout this release cannot work with as it is.

    Args:
        state (Path): The state folder.

    Raises:
        ProjectBindingError: If there is no manifest (an older layout has none), it is damaged, or
            it names a newer or an older layout.
    """
    found = _read_manifest(state / MANIFEST)
    if found is None:
        problem = (
            f"the project has no {STATE_FOLDER}/{MANIFEST}: it has an older layout, or the file "
            "was lost"
        )
        raise ProjectBindingError(problem, _CONVERT_STEP)
    if _is_newer(found):
        raise ProjectBindingError(_NEWER, _UPDATE_STEP)
    written = {part.name: SchemaVer.parse(part.version).model for part in found.parts()}
    for part in CURRENT_MANIFEST.parts():
        if written.get(part.name) != SchemaVer.parse(part.version).model:
            problem = f"an older SpectraFit made the project, its {part.name} has another layout"
            raise ProjectBindingError(problem, _CONVERT_STEP)


def open_project(root: Path, *, policy: PathPolicy) -> ProjectSession:
    """Bind one project for a door: the only constructor of a session from a path.

    The door wrapper chooses the policy: the CLI and the notebook facade pass `LOCATE`, the
    MCP server `STRICT`. Binding takes no lock and writes nothing.

    Args:
        root (Path): The project folder.
        policy (PathPolicy): How the session admits paths a client gives.

    Returns:
        ProjectSession: The bound project.

    Raises:
        ProjectBindingError: If the folder does not exist; if its ``.spectrafit`` is the
            user-level folder (`user_home`, e.g. `SPECTRAFIT_PROJECT` names the home folder);
            if it has no ``.spectrafit`` folder (it was never initialised); if
            ``.spectrafit`` is a symbolic link, holds one, or has a part that is no folder; or if
            it has no manifest (an older layout has none, `init_project` converts it)
            or one of a newer or an older layout.
    """
    project = _existing_root(root, "check the --project value or SPECTRAFIT_PROJECT")
    problem = _user_folder_problem(project)
    if problem is not None:
        raise ProjectBindingError(problem, "bind a project folder below the home folder")
    state = project.root / STATE_FOLDER
    if not state.is_symlink() and not state.exists():
        problem = f"{project.root.name} has no {STATE_FOLDER} folder, it is not a project"
        raise ProjectBindingError(problem, _INIT_STEP)
    _require_real(project, PurePosixPath(STATE_FOLDER), "replace the link with the folder")
    for name in (*_STATE_FOLDERS, PLANS_FOLDER):
        _require_real(
            project, PurePosixPath(STATE_FOLDER, name), "replace the link with the folder"
        )
    _require_no_links(project)
    _require_current(state)
    return ProjectSession(project=project, policy=policy)


def _user_folder_problem(project: ProjectRoot) -> str | None:
    """Say why a root is refused when its ``.spectrafit`` is the user-level folder.

    Init and binding share the rule: a root of the home folder, with no variable
    that moves the user-level folder, would put the project's ledgers and stores into
    `user_home`. Each caller raises `ProjectBindingError` with its own next step.

    Args:
        project (ProjectRoot): The project, root resolved.

    Returns:
        str | None: The problem when the root's state folder is `user_home`, else None.
    """
    if project.root / STATE_FOLDER != user_home():
        return None
    return f"the {STATE_FOLDER} folder of {project.root.name} is the user-level folder"


def _existing_root(root: Path, next_step: str) -> ProjectRoot:
    """Resolve a root once and require an existing folder.

    Args:
        root (Path): The folder as given.
        next_step (str): What the caller can do when it is missing.

    Returns:
        ProjectRoot: The project, root resolved.

    Raises:
        ProjectBindingError: If the folder does not exist or is not a folder.
    """
    resolved = root.resolve()
    if not resolved.is_dir():
        problem = f"the project folder {resolved.name} does not exist or is not a folder"
        raise ProjectBindingError(problem, next_step)
    return ProjectRoot(root=resolved)


def _require_real(project: ProjectRoot, relative: PurePosixPath, next_step: str) -> None:
    """Refuse a state folder that is a link, passes one, or exists as something else.

    Args:
        project (ProjectRoot): The project.
        relative (PurePosixPath): The folder below the root.
        next_step (str): What the caller can do.

    Raises:
        ProjectBindingError: If the folder is or passes a symbolic link, or is a file.
    """
    target = project.root / relative
    if not is_real_folder(project, relative):
        problem = f"{relative.as_posix()} is or passes a symbolic link"
        raise ProjectBindingError(problem, next_step)
    if target.exists() and not target.is_dir():
        problem = f"{relative.as_posix()} exists and is not a folder"
        raise ProjectBindingError(problem, "move the file away, then init again")


def _require_no_links(project: ProjectRoot) -> None:
    """Refuse a state folder that holds more than files and folders where a commit writes.

    A project folder may come from somebody else, and an archive keeps its links and named pipes: a
    commit would write through a link to a place outside the project, and reading a pipe waits for
    ever. The files of an object shard are not looked at, since they are replaced and never written
    through, so binding takes the same time for a store of any size. Nor are those of ``plans``:
    the conversion refuses both there. A link made after this check is not seen.

    Args:
        project (ProjectRoot): The project, its state folder present and real.

    Raises:
        ProjectBindingError: If there is a link, a pipe, a socket or a device; the text names it.
    """
    state = project.root / STATE_FOLDER
    flat = {state / PLANS_FOLDER, *(state / STORE_FOLDER / "objects").glob("??")}
    folders = [state]
    while folders:
        folder = folders.pop()
        for entry in sorted(folder.iterdir()):
            named = entry.relative_to(project.root).as_posix()
            if entry.is_symlink():
                problem = f"{shorten(named)} is a symbolic link"
                raise ProjectBindingError(
                    problem, "replace the link with what it leads to, or remove it"
                )
            if entry.is_dir():
                folders += [] if entry in flat else [entry]
            elif not entry.is_file():
                problem = f"{shorten(named)} is neither a file nor a folder"
                raise ProjectBindingError(problem, "remove it, or restore the file from a backup")


type _Location = tuple[str | int, ...]
"""Where a value sits in a step: field names and positions."""


def resolve_step_paths[S: Step](step: S, *, project: ProjectSession | None) -> S:
    """Check every `ProjectPath` of a step and return a copy whose values are resolved.

    The one walk over the paths of a step: the library runner calls it before a step runs. It walks
    the field values at any depth (nested models, tuples, lists, mapping values). Without a
    `ProjectPath` the step comes back unchanged. The copy holds new `ProjectPath` values;
    the given step is never changed, and its `plan_hash` is the copy's unless the step was read
    from a record that does not know all its fields (`Step.as_recorded`).

    Args:
        step (S): The step as the client gave it.
        project (ProjectSession | None): The bound project; None is unbound.

    Returns:
        S: The step, or its copy with every path resolved under the session's policy.

    Raises:
        ProjectBindingError: If the step has a `ProjectPath` and no project is bound.
        PathOutsideProjectError: Under `STRICT`, if a path is not portable and
            project-relative, is in the state folder, passes a symbolic link, or is not a
            regular file; nothing is opened or read.
        ProjectPathError: Under `LOCATE`, if `ProjectRoot.locate` refuses the path.
    """  # noqa: DOC502  # raised by the helpers of the walk
    found = _paths_in(step, ())
    if not found:
        return step
    if project is None:
        where = location(found[0])
        problem = f"the step {step.kind} names a file in {where} and no project is bound"
        raise ProjectBindingError(problem, "pass --project, or open a project with sf.open_project")
    return _resolved_model(step, project, ())


def _paths_in(value: object, where: _Location) -> list[_Location]:
    """List where `ProjectPath` values sit inside a value.

    Args:
        value (object): A field value.
        where (_Location): Its location.

    Returns:
        list[_Location]: The location of every `ProjectPath`, in field order.
    """
    if isinstance(value, ProjectPath):
        return [where]
    if isinstance(value, BaseModel):
        return [
            found
            for name in type(value).model_fields
            for found in _paths_in(getattr(value, name), (*where, name))
        ]
    if isinstance(value, tuple | list):
        return [
            found for index, item in enumerate(value) for found in _paths_in(item, (*where, index))
        ]
    if isinstance(value, Mapping):
        return [
            found for key, item in value.items() for found in _paths_in(item, (*where, str(key)))
        ]
    return []


def _resolved_model[M: BaseModel](model: M, project: ProjectSession, where: _Location) -> M:
    """Rebuild a model whose fields hold `ProjectPath` values, each one resolved.

    Only the fields that hold a path are rebuilt; every other field keeps its value (a
    validated model is kept as the same object), and a field left at its default stays
    unset.

    Args:
        model (M): The model.
        project (ProjectSession): The bound project.
        where (_Location): The model's location in the step.

    Returns:
        M: A new model of the same type.
    """
    data: dict[str, object] = {}
    for name in type(model).model_fields:
        value = getattr(model, name)
        if _paths_in(value, ()):
            data[name] = _resolved_value(value, project, (*where, name))
        elif name in model.model_fields_set:
            data[name] = value
    return type(model).model_validate(data, by_name=True)


def _resolved_value(value: object, project: ProjectSession, where: _Location) -> object:
    """Resolve every `ProjectPath` inside one field value.

    Args:
        value (object): The value.
        project (ProjectSession): The bound project.
        where (_Location): Its location in the step.

    Returns:
        object: The value with each path replaced by its resolved copy.
    """
    if isinstance(value, ProjectPath):
        return _admitted(value, project, where)
    if isinstance(value, BaseModel):
        return _resolved_model(value, project, where)
    if isinstance(value, tuple):
        return tuple(_resolved_value(item, project, (*where, i)) for i, item in enumerate(value))
    if isinstance(value, list):
        return [_resolved_value(item, project, (*where, i)) for i, item in enumerate(value)]
    if isinstance(value, Mapping):
        return {k: _resolved_value(item, project, (*where, str(k))) for k, item in value.items()}
    return value


_CHECK_INSIDE: Final = "check the path inside the project"
_LOCKFILE_FIELD: Final = "lockfile"
_LOCKFILE_NEXT: Final = (
    "lockfile (--lockfile): give the uv.lock this environment was installed from"
)
"""The next step of a missing lockfile: its default is a file a user without uv does not have,
and a file created to satisfy a path check is refused later."""


def _admitted(value: ProjectPath, project: ProjectSession, where: _Location) -> ProjectPath:
    """Check one given path under the session's policy and build its resolved copy.

    The copy is made from the given string; any private state the value already holds is
    ignored, so a client can never hand in a resolved path.

    Args:
        value (ProjectPath): The path as given.
        project (ProjectSession): The bound project.
        where (_Location): Its location in the step, for messages.

    Returns:
        ProjectPath: A new value that carries the resolved path and the policy.

    Raises:
        PathOutsideProjectError: As `_strict_target`; a missing ``lockfile`` names the field.
        ProjectPathError: As `_located_target`; a missing ``lockfile`` names the field.
    """
    policy = project.policy
    try:
        match policy:
            case PathPolicy.STRICT:
                target = _strict_target(project.project, value.given, location(where))
            case PathPolicy.LOCATE:
                target = _located_target(project.project, value.given)
            case _:
                assert_never(policy)
    except (PathOutsideProjectError, ProjectPathError) as error:
        missing = isinstance(error, ProjectPathError) or error.next_step == _CHECK_INSIDE
        if location(where) != _LOCKFILE_FIELD or not missing:
            raise
        raise type(error)(error.problem, _LOCKFILE_NEXT) from None
    fresh = ProjectPath.model_validate(value.given)
    fresh._resolved = target  # noqa: SLF001  # the one writer of the carrier
    fresh._policy = policy  # noqa: SLF001  # the same one writer
    return fresh


def _strict_target(project: ProjectRoot, given: str, where: str) -> Path:
    """Admit a path under `STRICT`: the form first, then ``lstat`` of each component.

    No call resolves, follows, opens or stats the path through a link: the form check
    needs no file system, and every component below the root is read with ``lstat``.

    Args:
        project (ProjectRoot): The bound project.
        given (str): The path as given.
        where (str): The field it came in, for messages.

    Returns:
        Path: The file below the root.

    Raises:
        PathOutsideProjectError: If the path is not portable and project-relative, is in the
            state folder (`_refuse_state_folder`), a component is missing or a symbolic link,
            or the file is not regular.
    """
    try:
        _check_path(given)
    except ValueError:
        problem = f"the path in {where} is not a portable project-relative path"
        raise PathOutsideProjectError(
            problem,
            "give a path relative to the project root, without '..', a drive or a backslash",
        ) from None
    _refuse_state_folder(given, where)
    current = project.root
    facts: os.stat_result | None = None
    for part in given.split("/"):
        current = current / part
        try:
            facts = os.lstat(current)
        except OSError:
            problem = f"the path in {where} does not name a file of the project"
            raise PathOutsideProjectError(problem, _CHECK_INSIDE) from None
        if stat.S_ISLNK(facts.st_mode):
            problem = f"the path in {where} is or passes a symbolic link"
            raise PathOutsideProjectError(problem, "name the file itself, not a link to it")
    if facts is None or not stat.S_ISREG(facts.st_mode):
        problem = f"the path in {where} is not a regular file"
        raise PathOutsideProjectError(problem, "name a regular file inside the project")
    return current


def _refuse_state_folder(given: str, where: str) -> None:
    """Refuse a client's path into the project's state folder, before any file system call.

    The first segment is compared without regard to case, because some file systems open the
    folder under any spelling of its letters. One value passes: the project's run ledger in
    the field ``ledger`` of a report step. The step admits no other value there, so the client
    chooses nothing with it.

    Args:
        given (str): A portable project-relative path as given.
        where (str): The field it came in.

    Raises:
        PathOutsideProjectError: If the first segment names the state folder.
    """
    if where == "ledger" and given == f"{STATE_FOLDER}/{RUNS_FILE}":
        return
    if given.split("/", 1)[0].casefold() == STATE_FOLDER:
        problem = f"the path in {where} is in the project's state folder"
        raise PathOutsideProjectError(problem, f"name a file outside {STATE_FOLDER}")


def _located_target(project: ProjectRoot, given: str) -> Path:
    """Admit a path under `LOCATE`: `ProjectRoot.locate`, inside or outside as today.

    An outside file gives the warning and the copy offer of `locate`; the copy
    happens only in a commit with ``copy_outside``.

    Args:
        project (ProjectRoot): The bound project.
        given (str): The path as given.

    Returns:
        Path: The resolved file, inside or outside the project.
    """
    located = project.locate(given)
    match located:
        case InsideProject():
            return project.root / located.relative
        case OutsideProject():
            return Path(located.absolute)
        case _:
            assert_never(located)
