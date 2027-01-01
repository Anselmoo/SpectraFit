"""Binding one project: layout, explicit init, the session and `SPECTRAFIT_PROJECT`."""

from pathlib import Path

import pytest

from spectrafit.cli import exit_code
from spectrafit.cli._exit_codes import SETUP
from spectrafit.project import session as session_module
from spectrafit.project.annotations import AnnotationLog
from spectrafit.project.hashing import content_hash
from spectrafit.project.identities import new_run_id
from spectrafit.project.ledger import RunEntry
from spectrafit.project.paths import ProjectRoot
from spectrafit.project.recipe import PlanStore, Workspace
from spectrafit.project.refs import RefStore
from spectrafit.project.session import (
    PROJECT_ENV,
    ProjectBindingError,
    ProjectSession,
    binding_root,
    init_project,
    open_project,
    project_from_environment,
)
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import RawSignal, SourceFile
from spectrafit.schema.document import Document
from spectrafit.steps.paths import PathPolicy


@pytest.fixture(autouse=True)
def _home_elsewhere(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the user-level folder out of every test folder unless a test moves it."""
    monkeypatch.setenv("SPECTRAFIT_HOME", str(tmp_path_factory.mktemp("home") / "sf"))


@pytest.fixture
def root(tmp_path: Path) -> Path:
    folder = tmp_path / "project"
    folder.mkdir()
    return folder


def test_an_unset_variable_is_unbound() -> None:
    assert project_from_environment(environ={}) is None


def test_an_absolute_variable_names_the_root() -> None:
    assert project_from_environment(environ={PROJECT_ENV: "/srv/p"}) == Path("/srv/p")


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (
            "",
            (
                "SPECTRAFIT_PROJECT is set but empty. Next step: set SPECTRAFIT_PROJECT to an "
                "absolute folder or unset it."
            ),
        ),
        (
            "relative/p",
            (
                "SPECTRAFIT_PROJECT is a relative path. Next step: set "
                "SPECTRAFIT_PROJECT to an absolute folder."
            ),
        ),
        (
            "~/p",
            (
                "SPECTRAFIT_PROJECT is a relative path. Next step: set SPECTRAFIT_PROJECT to "
                "an absolute folder."
            ),
        ),
        (
            "/srv/\0p",
            (
                "SPECTRAFIT_PROJECT contains a NUL byte. Next step: set "
                "SPECTRAFIT_PROJECT to an absolute folder."
            ),
        ),
    ],
    ids=["empty", "relative", "tilde", "nul"],
)
def test_a_set_variable_that_is_empty_or_relative_is_refused(value: str, message: str) -> None:
    with pytest.raises(ProjectBindingError) as caught:
        project_from_environment(environ={PROJECT_ENV: value})
    assert str(caught.value) == message


def test_the_variable_is_read_from_the_process_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(PROJECT_ENV, "/srv/q")
    assert project_from_environment() == Path("/srv/q")
    monkeypatch.delenv(PROJECT_ENV)
    assert project_from_environment() is None


def test_the_option_wins_over_the_variable() -> None:
    chosen = binding_root(Path("/a"), environ={PROJECT_ENV: "/b"})
    assert chosen == Path("/a")


def test_a_relative_option_is_read_once_against_the_working_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert binding_root(Path(), environ={}) == tmp_path / "."
    assert binding_root(Path("sub"), environ={}) == tmp_path / "sub"


def test_an_absolute_option_binds_even_when_the_working_folder_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An absolute ``--project`` never reads the working folder, so a deleted one is harmless."""
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    assert binding_root(tmp_path / "p", environ={}) == tmp_path / "p"


def test_without_option_the_variable_decides() -> None:
    assert binding_root(None, environ={PROJECT_ENV: "/b"}) == Path("/b")
    assert binding_root(None, environ={}) is None
    with pytest.raises(ProjectBindingError):
        binding_root(None, environ={PROJECT_ENV: ""})


def test_init_makes_the_state_folders_and_no_ledger(root: Path) -> None:
    project = init_project(root)
    assert project == ProjectRoot(root=root)
    state = root / ".spectrafit"
    assert sorted(p.name for p in state.iterdir()) == ["cache", "project.json", "store"]
    assert all((state / name).is_dir() for name in ("cache", "store"))


def test_init_twice_keeps_the_project_and_adds_a_missing_part(root: Path) -> None:
    init_project(root)
    (root / ".spectrafit" / "store" / "kept").write_bytes(b"x")
    (root / ".spectrafit" / "cache").rmdir()
    init_project(root)
    assert (root / ".spectrafit" / "store" / "kept").read_bytes() == b"x"
    assert (root / ".spectrafit" / "cache").is_dir()


def test_init_refuses_a_missing_folder(tmp_path: Path) -> None:
    with pytest.raises(ProjectBindingError) as caught:
        init_project(tmp_path / "nope")
    assert str(caught.value) == (
        "the project folder nope does not exist or is not a folder. "
        "Next step: create the folder first, then init it."
    )
    assert not (tmp_path / "nope").exists()


def test_init_refuses_the_home_folder_whose_state_is_the_user_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.delenv("SPECTRAFIT_HOME")
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setenv("HOME", str(home))
    with pytest.raises(ProjectBindingError) as caught:
        init_project(home)
    assert str(caught.value) == (
        "the .spectrafit folder of home is the user-level folder. "
        "Next step: init a project folder below the home folder."
    )
    assert list(home.iterdir()) == []
    init_project(_made(home / "work"))  # a folder below the home folder is fine


def test_init_refuses_a_root_whose_state_folder_is_spectrafit_home(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPECTRAFIT_HOME", str(root / ".spectrafit"))
    with pytest.raises(ProjectBindingError, match="is the user-level folder"):
        init_project(root)


def test_init_does_not_follow_a_linked_state_folder(root: Path, tmp_path: Path) -> None:
    elsewhere = _made(tmp_path / "elsewhere")
    (root / ".spectrafit").symlink_to(elsewhere)
    with pytest.raises(ProjectBindingError) as caught:
        init_project(root)
    assert str(caught.value) == (
        ".spectrafit is or passes a symbolic link. Next step: remove the link, then init again."
    )
    assert list(elsewhere.iterdir()) == []


def test_init_refuses_a_linked_part_of_the_state_folder(root: Path, tmp_path: Path) -> None:
    elsewhere = _made(tmp_path / "elsewhere")
    (root / ".spectrafit").mkdir()
    (root / ".spectrafit" / "store").symlink_to(elsewhere)
    with pytest.raises(ProjectBindingError) as caught:
        init_project(root)
    assert str(caught.value) == (
        ".spectrafit/store is or passes a symbolic link. "
        "Next step: remove the link, then init again."
    )
    assert not (root / ".spectrafit" / "cache").exists()
    assert not (root / ".spectrafit" / "project.json").exists()


def test_init_refuses_a_state_folder_that_is_a_file(root: Path) -> None:
    (root / ".spectrafit").write_bytes(b"")
    with pytest.raises(ProjectBindingError) as caught:
        init_project(root)
    assert str(caught.value) == (
        ".spectrafit exists and is not a folder. Next step: move the file away, then init again."
    )


def test_open_refuses_a_folder_that_was_never_initialised(root: Path) -> None:
    with pytest.raises(ProjectBindingError) as caught:
        open_project(root, policy=PathPolicy.LOCATE)
    assert str(caught.value) == (
        "project has no .spectrafit folder, it is not a project. "
        "Next step: run sf project init on the folder, or sf.init_project(path)."
    )
    assert list(root.iterdir()) == []


@pytest.mark.parametrize("policy", [PathPolicy.STRICT, PathPolicy.LOCATE])
def test_open_refuses_a_home_root_whose_state_is_the_user_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: PathPolicy
) -> None:
    """``SPECTRAFIT_PROJECT=$HOME`` never binds the user-level folder.

    The scratch home holds a complete ``.spectrafit`` with every state folder, so the
    user-level folder is the only reason left to refuse. The refusal is a setup fault
    (exit code 78) and the home folder keeps exactly what it held.
    """
    home = tmp_path / "home"
    for name in ("store", "plans", "cache"):
        _made(home / ".spectrafit" / name)
    monkeypatch.delenv("SPECTRAFIT_HOME")
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setenv("HOME", str(home))
    before = sorted(home.rglob("*"))
    bound = binding_root(None, environ={PROJECT_ENV: str(home)})
    assert bound == home
    with pytest.raises(ProjectBindingError) as caught:
        open_project(bound, policy=policy)
    assert str(caught.value) == (
        "the .spectrafit folder of home is the user-level folder. "
        "Next step: bind a project folder below the home folder."
    )
    assert exit_code(caught.value) == SETUP
    assert sorted(home.rglob("*")) == before
    work = _made(home / "work")
    init_project(work)
    assert open_project(work, policy=policy).project.root == work.resolve()


def test_open_refuses_a_missing_folder(tmp_path: Path) -> None:
    with pytest.raises(ProjectBindingError) as caught:
        open_project(tmp_path / "gone", policy=PathPolicy.STRICT)
    assert str(caught.value) == (
        "the project folder gone does not exist or is not a folder. "
        "Next step: check the --project value or SPECTRAFIT_PROJECT."
    )


def test_open_refuses_a_linked_state_folder(root: Path, tmp_path: Path) -> None:
    elsewhere = _made(tmp_path / "elsewhere")
    init_project(elsewhere)
    (root / ".spectrafit").symlink_to(elsewhere / ".spectrafit")
    with pytest.raises(ProjectBindingError) as caught:
        open_project(root, policy=PathPolicy.LOCATE)
    assert str(caught.value) == (
        ".spectrafit is or passes a symbolic link. Next step: replace the link with the folder."
    )


def test_open_refuses_a_dangling_linked_state_folder(root: Path, tmp_path: Path) -> None:
    (root / ".spectrafit").symlink_to(tmp_path / "missing")
    with pytest.raises(ProjectBindingError, match="is or passes a symbolic link"):
        open_project(root, policy=PathPolicy.LOCATE)


@pytest.mark.parametrize("part", ["store", "plans", "cache"])
def test_open_refuses_a_linked_part_of_the_state_folder(
    root: Path, tmp_path: Path, part: str
) -> None:
    init_project(root)
    folder = root / ".spectrafit" / part
    if folder.exists():
        folder.rmdir()
    folder.symlink_to(_made(tmp_path / "elsewhere"))
    with pytest.raises(ProjectBindingError) as caught:
        open_project(root, policy=PathPolicy.STRICT)
    assert str(caught.value) == (
        f".spectrafit/{part} is or passes a symbolic link. "
        "Next step: replace the link with the folder."
    )


def test_open_accepts_a_root_reached_through_a_link_above_it(root: Path, tmp_path: Path) -> None:
    init_project(root)
    (tmp_path / "alias").symlink_to(root)
    bound = open_project(tmp_path / "alias", policy=PathPolicy.STRICT)
    assert bound.project.root == root.resolve()


def test_a_session_holds_the_layout_below_the_state_folder(root: Path) -> None:
    init_project(root)
    bound = open_project(root, policy=PathPolicy.STRICT)
    state = root.resolve() / ".spectrafit"
    assert isinstance(bound, ProjectSession)
    assert bound.project == ProjectRoot(root=root)
    assert bound.policy is PathPolicy.STRICT
    assert bound.store == ObjectStore(root=state / "store")
    assert bound.plans == PlanStore(root=state / "store")
    assert bound.annotations == AnnotationLog(path=state / "annotations.jsonl")
    assert bound.runs.path == state / "runs.jsonl"
    assert bound.operations.path == state / "operations.jsonl"
    assert bound.refs == RefStore(root=state / "refs")
    assert bound.workspace == Workspace(store=bound.store, plans=bound.plans, refs=bound.refs)


def test_binding_writes_nothing(root: Path) -> None:
    init_project(root)
    before = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
    open_project(root, policy=PathPolicy.LOCATE)
    assert sorted(str(p.relative_to(root)) for p in root.rglob("*")) == before


def test_the_session_ledgers_append_into_the_initialised_folder(root: Path) -> None:
    init_project(root)
    bound = open_project(root, policy=PathPolicy.LOCATE)
    entry = bound.runs.append(RunEntry(run_id=new_run_id(), status="stored"))
    assert bound.runs.entries() == (entry,)


def test_the_session_keeps_a_replaced_workspace_and_fetches_from_it(root: Path) -> None:
    init_project(root)
    bound = open_project(root, policy=PathPolicy.LOCATE)
    doc = _raw()
    updated = bound.workspace.with_document(doc)
    bound.replace_workspace(updated)
    assert bound.workspace is updated
    assert bound.fetch(content_hash(doc)) == doc


def test_a_workspace_over_other_stores_is_refused(root: Path, tmp_path: Path) -> None:
    init_project(root)
    bound = open_project(root, policy=PathPolicy.LOCATE)
    foreign = Workspace(store=ObjectStore(root=tmp_path / "other"), plans=bound.plans)
    with pytest.raises(ValueError, match=r"^a session keeps only a workspace over its own stores$"):
        bound.replace_workspace(foreign)
    other_plans = Workspace(store=bound.store, plans=PlanStore(root=tmp_path / "p"))
    with pytest.raises(ValueError, match="only a workspace over its own stores"):
        bound.replace_workspace(other_plans)
    assert bound.workspace == Workspace(store=bound.store, plans=bound.plans, refs=bound.refs)


def test_the_layout_names_are_the_decided_ones() -> None:
    assert (
        session_module.STATE_FOLDER,
        session_module.STORE_FOLDER,
        session_module.PLANS_FOLDER,
        session_module.CACHE_FOLDER,
        session_module.RUNS_FILE,
        session_module.OPERATIONS_FILE,
        session_module.ANNOTATIONS_FILE,
        session_module.MANIFEST,
        session_module.PROJECT_ENV,
    ) == (
        ".spectrafit",
        "store",
        "plans",
        "cache",
        "runs.jsonl",
        "operations.jsonl",
        "annotations.jsonl",
        "project.json",
        "SPECTRAFIT_PROJECT",
    )


def _made(folder: Path) -> Path:
    folder.mkdir(parents=True)
    return folder


def _raw() -> Document:
    return RawSignal(
        axis=[1.0, 2.0, 3.0],
        values=[0.5, 0.25, 0.125],
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="raw/a.dat", sha256="sha256:" + "ab" * 32),
    )


@pytest.mark.parametrize(
    "part",
    [
        "refs",
        "refs/verdict",
        "store/objects",
        "store/objects/ab",
        "actions",
        "actions/smooth",
        "working-copy",
        "runs.jsonl",
        "labels.jsonl",
        "cache/index.json",
    ],
)
def test_a_link_anywhere_in_the_state_folder_is_refused_and_nothing_leaves_the_project(
    tmp_path: Path, part: str
) -> None:
    """A project from somebody else may bring links; a commit must not write through one."""
    root, outside = _made(tmp_path / "project"), _made(tmp_path / "outside")
    init_project(root)
    link = root / ".spectrafit" / part
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside)
    for policy in PathPolicy:
        with pytest.raises(ProjectBindingError, match=rf"{part}' is a symbolic link"):
            open_project(root, policy=policy)
    with pytest.raises(ProjectBindingError, match="is a symbolic link"):
        init_project(root)
    assert list(outside.iterdir()) == []


def test_the_link_check_does_not_read_the_objects_of_the_store(tmp_path: Path) -> None:
    """The files of a shard are replaced, never written through, so binding does not list them."""
    root = _made(tmp_path / "project")
    init_project(root)
    shard = _made(root / ".spectrafit" / "store" / "objects" / "ab")
    (shard / "x.json").symlink_to(tmp_path / "missing")
    assert open_project(root, policy=PathPolicy.STRICT).project.root == root.resolve()
