"""Path fields of steps are resolved by the library runner under the door's policy.

The path policy is tested at library level here, not through the MCP client or the CLI.
"""

import ast
import itertools
import os
import stat
import sys
import threading
import types
import typing
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path, PurePath
from typing import ClassVar, Final, Self, override

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from spectrafit.project import session as session_module
from spectrafit.project.hashing import plan_hash
from spectrafit.project.operations import run_view_step
from spectrafit.project.paths import ProjectPathError
from spectrafit.project.session import (
    PathOutsideProjectError,
    ProjectBindingError,
    ProjectSession,
    init_project,
    open_project,
    resolve_step_paths,
)
from spectrafit.project.snapshots import TakeSnapshot
from spectrafit.reading.hdf5_step import ExplainHdf5
from spectrafit.reading.read_step import Read
from spectrafit.report.close_step import CloseReport
from spectrafit.report.longhand.step import LonghandExport, LonghandSource
from spectrafit.steps import Door, FetchDocument, Step, Unit, registered_steps
from spectrafit.steps.paths import PathPolicy, ProjectPath, UnresolvedPathError

ROOT: Final = Path(__file__).resolve().parents[1]


class _Out(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str


class _Source(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    file: ProjectPath
    label: str = "raw"


class _Reads(Step):
    """A step whose nested field names a file; its run reads through ``.path``."""

    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "reads_a_file"
    summary: ClassVar[str] = "A test step."
    output_model: ClassVar[type[BaseModel]] = _Out

    sources: tuple[_Source, ...]
    note: str = "n"

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Out:
        del fetch, door
        return _Out(text=self.sources[0].file.path.read_text())


class _Planted(Step):
    """A planted step that bypasses ``.path`` and opens the given string itself."""

    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "planted_reader"
    summary: ClassVar[str] = "A test step."
    output_model: ClassVar[type[BaseModel]] = _Out
    entered: ClassVar[list[str]] = []

    sources: tuple[_Source, ...]

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Out:
        del fetch, door
        _Planted.entered.append("run")
        return _Out(text=Path(self.sources[0].file.given).read_text())


class _Many(Step):
    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "many_paths"
    summary: ClassVar[str] = "A test step."
    output_model: ClassVar[type[BaseModel]] = _Out

    first: ProjectPath
    listed: list[ProjectPath] = []  # noqa: RUF012  # a pydantic field default, copied
    named: dict[str, ProjectPath] = {}  # noqa: RUF012  # a pydantic field default, copied
    optional: ProjectPath | None = None
    mixed: tuple[ProjectPath | int, ...] = ()


class _Plain(Step):
    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "no_paths"
    summary: ClassVar[str] = "A test step."
    output_model: ClassVar[type[BaseModel]] = _Out

    text: str = "plain"

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Out:
        del door
        return _Out(text=f"{self.text}:{fetch is None}")


@pytest.fixture
def bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[PathPolicy], ProjectSession]:
    monkeypatch.setenv("SPECTRAFIT_HOME", str(tmp_path / "home"))
    root = tmp_path / "project"
    (root / "raw").mkdir(parents=True)
    (root / "raw" / "a.dat").write_text("inside")
    (tmp_path / "outside.dat").write_text("outside")
    init_project(root)

    def bind(policy: PathPolicy) -> ProjectSession:
        return open_project(root, policy=policy)

    return bind


def _reads(path: str) -> _Reads:
    return _Reads.model_validate({"sources": [{"file": path}]})


_PATH_FIELDS: Final[tuple[tuple[type[Step], str], ...]] = (
    (Read, "path"),
    (ExplainHdf5, "path"),
    (LonghandExport, "sources.0.path"),
    (LonghandExport, "ledger"),
    (CloseReport, "sources.0.path"),
    (CloseReport, "ledger"),
    (TakeSnapshot, "lockfile"),
)
"""Every path field of a shipped step; a test below keeps the list complete."""


def _with_path(step: type[Step], field: str, given: str) -> Step:
    """Build a step that names ``given`` in one field, without the checks of the other fields.

    Args:
        step (type[Step]): The step class.
        field (str): Its path field, one of `_PATH_FIELDS`.
        given (str): The path the field names.

    Returns:
        Step: The step; its other required fields are None.
    """

    def blank(model: type[BaseModel]) -> dict[str, object]:
        return {name: None for name, info in model.model_fields.items() if info.is_required()}

    values = blank(step)
    name = field.split(".", maxsplit=1)[0]
    value = ProjectPath.model_validate(given)
    source = LonghandSource.model_construct().model_copy(
        update=blank(LonghandSource) | {"path": value}
    )
    values[name] = (source,) if name == "sources" else value
    return step.model_construct().model_copy(update=values)


@pytest.mark.structural
def test_the_state_folder_tests_cover_every_path_field() -> None:
    def found(model: type[BaseModel], prefix: str) -> Iterator[str]:
        for name, info in model.model_fields.items():
            for leaf in _leaves(info.annotation):
                if leaf is ProjectPath:
                    yield prefix + name
                elif isinstance(leaf, type) and issubclass(leaf, BaseModel):
                    yield from found(leaf, f"{prefix}{name}.0.")

    shipped = [s for s in registered_steps() if s.__module__.startswith("spectrafit.")]
    assert {(s, f) for s in shipped for f in found(s, "")} == set(_PATH_FIELDS)


@pytest.mark.parametrize(
    "folder",
    [".spectrafit", ".SpectraFit", ".SPECTRAFIT", ".\u017fpectrafit"],
    ids=["lower", "mixed", "upper", "long-s"],
)
@pytest.mark.parametrize(
    ("step", "field"), _PATH_FIELDS, ids=[f"{s.__name__}.{f}" for s, f in _PATH_FIELDS]
)
def test_strict_refuses_the_state_folder_in_every_path_field(
    bound: Callable[[PathPolicy], ProjectSession],
    monkeypatch: pytest.MonkeyPatch,
    step: type[Step],
    field: str,
    folder: str,
) -> None:
    project = bound(PathPolicy.STRICT)
    calls = _spy_stats(monkeypatch)
    with pytest.raises(PathOutsideProjectError) as caught:
        resolve_step_paths(_with_path(step, field, f"{folder}/x.csv"), project=project)
    monkeypatch.undo()
    assert str(caught.value) == (
        f"the path in {field} is in the project's state folder. Next step: name a file "
        "outside .spectrafit."
    )
    assert calls == []


@pytest.mark.parametrize("given", [".spectrafit", ".spectrafit/runs.jsonl", ".spectrafit/store/x"])
def test_strict_refuses_the_state_folder_itself_and_the_run_ledger_as_data(
    bound: Callable[[PathPolicy], ProjectSession], given: str
) -> None:
    project = bound(PathPolicy.STRICT)
    with pytest.raises(PathOutsideProjectError, match="state folder"):
        resolve_step_paths(_reads(given), project=project)


@pytest.mark.parametrize(
    "given", ["raw/.spectrafit/x.csv", ".spectrafit2/x.csv", ".spectrafi/x.csv", "spectrafit"]
)
def test_strict_admits_names_next_to_the_state_folder_state_folder(
    bound: Callable[[PathPolicy], ProjectSession], given: str
) -> None:
    project = bound(PathPolicy.STRICT)
    file = project.project.root / given
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("data")
    assert resolve_step_paths(_reads(given), project=project).sources[0].file.path == file


def test_strict_refuses_every_spelling_of_the_state_folder(
    bound: Callable[[PathPolicy], ProjectSession],
) -> None:
    project = bound(PathPolicy.STRICT)
    cases = ((letter, letter.upper()) for letter in "spectrafit")
    spellings = ["." + "".join(letters) for letters in itertools.product(*cases)]
    assert len(set(spellings)) == 1024
    for folder in spellings:
        with pytest.raises(PathOutsideProjectError, match="state folder"):
            resolve_step_paths(_reads(f"{folder}/x.csv"), project=project)


class _Ledgered(Step):
    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "ledger_and_file"
    summary: ClassVar[str] = "A test step."
    output_model: ClassVar[type[BaseModel]] = _Out

    ledger: ProjectPath


def test_strict_admits_the_run_ledger_as_the_ledger_of_a_report_in_the_state_folder(
    bound: Callable[[PathPolicy], ProjectSession],
) -> None:
    project = bound(PathPolicy.STRICT)
    project.runs.path.touch()
    step = _Ledgered.model_validate({"ledger": ".spectrafit/runs.jsonl"})
    assert resolve_step_paths(step, project=project).ledger.path == project.runs.path


@pytest.mark.parametrize("given", [".SpectraFit/runs.jsonl", ".spectrafit/operations.jsonl"])
def test_strict_admits_no_other_state_folder_file_as_a_ledger(
    bound: Callable[[PathPolicy], ProjectSession], given: str
) -> None:
    project = bound(PathPolicy.STRICT)
    with pytest.raises(PathOutsideProjectError, match="state folder"):
        resolve_step_paths(_Ledgered.model_validate({"ledger": given}), project=project)


def test_the_project_path_schema_is_exactly_one_non_empty_string() -> None:
    schema = _Source.model_json_schema()["$defs"]["ProjectPath"]
    assert schema == {
        "type": "string",
        "minLength": 1,
        "title": "ProjectPath",
        "description": "A path to a file of the bound project, as given.",
    }


class _Named(Step):
    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "named_paths"
    summary: ClassVar[str] = "A test step."
    output_model: ClassVar[type[BaseModel]] = _Out

    named: dict[str, ProjectPath]


def test_unbound_a_path_in_a_mapping_is_named_by_its_key() -> None:
    step = _Named.model_validate({"named": {"raw_file": "raw/a.dat"}})
    with pytest.raises(ProjectBindingError, match=r"names a file in named\.raw_file and no"):
        resolve_step_paths(step, project=None)


class _Aliased(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    file: ProjectPath = Field(alias="sourceFile")
    label: str = Field(default="raw", alias="sourceLabel")


class _ReadsAliased(Step):
    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "reads_aliased"
    summary: ClassVar[str] = "A test step."
    output_model: ClassVar[type[BaseModel]] = _Out

    source: _Aliased


def test_a_model_with_aliased_fields_is_rebuilt_by_field_name(
    bound: Callable[[PathPolicy], ProjectSession],
) -> None:
    step = _ReadsAliased.model_validate({"source": {"sourceFile": "raw/a.dat", "sourceLabel": "x"}})
    resolved = resolve_step_paths(step, project=bound(PathPolicy.STRICT))
    assert resolved.source.label == "x"
    assert resolved.source.file.path.name == "a.dat"


def test_a_project_path_is_one_string_in_both_schemas() -> None:
    for mode in ("validation", "serialization"):
        schema = _Source.model_json_schema(mode=mode)
        assert schema["$defs"]["ProjectPath"]["type"] == "string"
        assert "properties" not in schema["$defs"]["ProjectPath"]


def test_a_project_path_dumps_as_given_and_reads_back() -> None:
    step = _reads("raw/a.dat")
    assert step.model_dump(mode="json") == {
        "sources": [{"file": "raw/a.dat", "label": "raw"}],
        "note": "n",
    }
    assert _Reads.model_validate_json(step.model_dump_json()) == step


@pytest.mark.parametrize("value", [{"given": "raw/a.dat"}, 7, ["raw/a.dat"], ""])
def test_a_project_path_is_read_only_from_a_non_empty_string(value: object) -> None:
    with pytest.raises(ValidationError):
        _Source.model_validate({"file": value})


def test_an_unresolved_path_refuses_to_give_its_path_and_policy() -> None:
    value = ProjectPath.model_validate("raw/a.dat")
    expected = (
        "a step read a project path that the runner did not resolve. Next step: run the step "
        "through run_view_step or commit_step, never through Step.run."
    )
    with pytest.raises(UnresolvedPathError) as caught:
        _ = value.path
    assert str(caught.value) == expected
    with pytest.raises(UnresolvedPathError) as caught:
        _ = value.policy
    assert str(caught.value) == expected


def test_a_step_run_directly_cannot_read_its_path() -> None:
    with pytest.raises(UnresolvedPathError):
        _reads("raw/a.dat").run()


def test_a_step_without_paths_comes_back_as_the_same_object() -> None:
    step = _Plain()
    assert resolve_step_paths(step, project=None) is step


def test_unbound_a_step_with_a_path_is_refused_and_names_the_field() -> None:
    with pytest.raises(ProjectBindingError) as caught:
        resolve_step_paths(_reads("raw/a.dat"), project=None)
    assert str(caught.value) == (
        "the step reads_a_file names a file in sources.0.file and no project is bound. "
        "Next step: pass --project, or open a project with sf.open_project."
    )


@pytest.mark.parametrize("policy", list(PathPolicy))
def test_the_copy_is_resolved_and_the_given_step_is_untouched(
    bound: Callable[[PathPolicy], ProjectSession], policy: PathPolicy
) -> None:
    project = bound(policy)
    step = _reads("raw/a.dat")
    resolved = resolve_step_paths(step, project=project)
    assert type(resolved) is _Reads
    assert resolved.sources[0].file.path == project.project.root / "raw" / "a.dat"
    assert resolved.sources[0].file.policy is policy
    with pytest.raises(UnresolvedPathError):
        _ = step.sources[0].file.path
    assert resolved != step  # a resolved value is never mistaken for the given one
    assert plan_hash(resolved) == plan_hash(step)
    assert resolved.model_dump() == step.model_dump()
    assert resolved.model_fields_set == step.model_fields_set == {"sources"}
    assert resolved.sources[0].model_fields_set == {"file"}


def test_every_container_is_walked(bound: Callable[[PathPolicy], ProjectSession]) -> None:
    project = bound(PathPolicy.STRICT)
    step = _Many.model_validate(
        {
            "first": "raw/a.dat",
            "listed": ["raw/a.dat"],
            "named": {"k": "raw/a.dat"},
            "optional": "raw/a.dat",
        }
    )
    resolved = resolve_step_paths(step, project=project)
    target = project.project.root / "raw" / "a.dat"
    assert resolved.first.path == target
    assert resolved.listed[0].path == target
    assert resolved.named["k"].path == target
    assert resolved.optional is not None
    assert resolved.optional.path == target


def test_set_fields_without_paths_and_plain_items_are_kept(
    bound: Callable[[PathPolicy], ProjectSession],
) -> None:
    project = bound(PathPolicy.LOCATE)
    step = _Reads.model_validate({"sources": [{"file": "raw/a.dat", "label": "x"}], "note": "m"})
    resolved = resolve_step_paths(step, project=project)
    assert (resolved.note, resolved.sources[0].label) == ("m", "x")
    assert resolved.model_fields_set == {"sources", "note"}
    mixed = _Many.model_validate({"first": "raw/a.dat", "mixed": [3, "raw/a.dat", 4]})
    again = resolve_step_paths(mixed, project=project)
    assert again.mixed[0] == 3
    assert again.mixed[2] == 4
    second = again.mixed[1]
    assert isinstance(second, ProjectPath)
    assert second.path == project.project.root / "raw" / "a.dat"


def test_a_bad_value_deep_in_a_container_is_named(
    bound: Callable[[PathPolicy], ProjectSession],
) -> None:
    project = bound(PathPolicy.STRICT)
    step = _Many.model_validate({"first": "raw/a.dat", "named": {"k": "/etc/passwd"}})
    with pytest.raises(PathOutsideProjectError, match=r"^the path in named\.k is not a portable"):
        resolve_step_paths(step, project=project)


def test_private_state_handed_in_is_ignored(bound: Callable[[PathPolicy], ProjectSession]) -> None:
    project = bound(PathPolicy.STRICT)
    value = ProjectPath.model_validate("raw/a.dat")
    value._resolved = Path("/etc/passwd")  # noqa: SLF001  # what a forged value would carry
    step = _Reads.model_validate({"sources": [{"file": value}]})
    resolved = resolve_step_paths(step, project=project)
    assert resolved.sources[0].file.path == project.project.root / "raw" / "a.dat"


@pytest.mark.parametrize(
    "given",
    [
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "C:/x",
        "\\\\server\\share\\x",
        "raw\\a.dat",
        "raw/../raw/a.dat",
        "../outside.dat",
        "./raw/a.dat",
        "~/a.dat",
        "raw//a.dat",
        "raw/a.dat\n",
        "raw\u2215a.dat",
    ],
)
def test_strict_refuses_a_path_by_its_form_before_any_file_system_call(
    bound: Callable[[PathPolicy], ProjectSession],
    monkeypatch: pytest.MonkeyPatch,
    given: str,
) -> None:
    project = bound(PathPolicy.STRICT)
    calls = _spy_stats(monkeypatch)
    with pytest.raises(PathOutsideProjectError) as caught:
        resolve_step_paths(_reads(given), project=project)
    monkeypatch.undo()
    assert str(caught.value) == (
        "the path in sources.0.file is not a portable project-relative path. Next step: give "
        "a path relative to the project root, without '..', a drive or a backslash."
    )
    assert calls == []


def test_strict_accepts_an_absolute_path_only_at_locate(
    bound: Callable[[PathPolicy], ProjectSession],
) -> None:
    inside = str(bound(PathPolicy.STRICT).project.root / "raw" / "a.dat")
    with pytest.raises(PathOutsideProjectError):
        resolve_step_paths(_reads(inside), project=bound(PathPolicy.STRICT))
    resolved = resolve_step_paths(_reads(inside), project=bound(PathPolicy.LOCATE))
    assert resolved.sources[0].file.path == Path(inside)


def test_a_tilde_user_segment_is_a_literal_folder_and_never_expanded(
    bound: Callable[[PathPolicy], ProjectSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    project = bound(PathPolicy.STRICT)
    folder = project.project.root / "~user"
    folder.mkdir()
    (folder / "a.dat").write_text("tilde")
    expanded: list[str] = []
    real_expand = os.path.expanduser

    def expanduser(path: str) -> str:
        expanded.append(path)
        return real_expand(path)

    monkeypatch.setattr(os.path, "expanduser", expanduser)
    resolved = resolve_step_paths(_reads("~user/a.dat"), project=project)
    assert resolved.sources[0].file.path == folder / "a.dat"
    assert expanded == []


@pytest.mark.parametrize("where", ["file", "folder"])
def test_strict_refuses_a_link_below_the_root_even_when_it_points_inside(
    bound: Callable[[PathPolicy], ProjectSession], where: str
) -> None:
    project = bound(PathPolicy.STRICT)
    root = project.project.root
    if where == "file":
        (root / "raw" / "link.dat").symlink_to(root / "raw" / "a.dat")
        given = "raw/link.dat"
    else:
        (root / "alias").symlink_to(root / "raw")
        given = "alias/a.dat"
    with pytest.raises(PathOutsideProjectError) as caught:
        resolve_step_paths(_reads(given), project=project)
    assert str(caught.value) == (
        "the path in sources.0.file is or passes a symbolic link. "
        "Next step: name the file itself, not a link to it."
    )
    resolved = resolve_step_paths(_reads(given), project=bound(PathPolicy.LOCATE))
    assert resolved.sources[0].file.path == root / "raw" / "a.dat"


def test_a_link_swapped_in_after_the_dry_run_is_refused_by_the_second_walk(
    bound: Callable[[PathPolicy], ProjectSession], tmp_path: Path
) -> None:
    project = bound(PathPolicy.STRICT)
    step = _reads("raw/a.dat")
    resolve_step_paths(step, project=project)
    target = project.project.root / "raw" / "a.dat"
    target.unlink()
    target.symlink_to(tmp_path / "outside.dat")
    with pytest.raises(PathOutsideProjectError, match="is or passes a symbolic link"):
        resolve_step_paths(step, project=project)


@pytest.mark.parametrize(
    ("given", "message"),
    [
        (
            "raw/missing.dat",
            "does not name a file of the project. Next step: check the path inside the project.",
        ),
        ("raw", "is not a regular file. Next step: name a regular file inside the project."),
        (
            "raw/a.dat/x",
            "does not name a file of the project. Next step: check the path inside the project.",
        ),
        (
            "nowhere/a.dat",
            "does not name a file of the project. Next step: check the path inside the project.",
        ),
    ],
)
def test_strict_refuses_what_is_not_an_existing_regular_file(
    bound: Callable[[PathPolicy], ProjectSession], given: str, message: str
) -> None:
    with pytest.raises(PathOutsideProjectError) as caught:
        resolve_step_paths(_reads(given), project=bound(PathPolicy.STRICT))
    assert str(caught.value) == f"the path in sources.0.file {message}"


def test_strict_refuses_a_fifo_and_a_link_to_dev_zero_without_reading(
    bound: Callable[[PathPolicy], ProjectSession],
) -> None:
    project = bound(PathPolicy.STRICT)
    root = project.project.root
    os.mkfifo(root / "raw" / "pipe")
    (root / "raw" / "zero").symlink_to("/dev/zero")
    opened = _AuditOpens()
    with opened:
        for given, message in (
            ("raw/pipe", "is not a regular file"),
            ("raw/zero", "is or passes a symbolic link"),
        ):
            with pytest.raises(PathOutsideProjectError, match=message):
                resolve_step_paths(_reads(given), project=project)
    assert opened.paths == []


def test_a_hard_link_to_an_outside_inode_is_accepted_as_inside(
    bound: Callable[[PathPolicy], ProjectSession], tmp_path: Path
) -> None:
    project = bound(PathPolicy.STRICT)
    os.link(tmp_path / "outside.dat", project.project.root / "raw" / "hard.dat")
    resolved = resolve_step_paths(_reads("raw/hard.dat"), project=project)
    assert resolved.sources[0].file.path == project.project.root / "raw" / "hard.dat"
    assert stat.S_ISREG(os.lstat(resolved.sources[0].file.path).st_mode)


_SEGMENTS: Final = st.sampled_from(["..", "raw", "a.dat", "x", ".", "~", "etc", "passwd"])


@given(segments=st.lists(_SEGMENTS, min_size=1, max_size=6).filter(lambda s: ".." in s))
@settings(
    max_examples=50, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
def test_a_dot_dot_path_opens_and_stats_nothing_outside_the_root(
    bound: Callable[[PathPolicy], ProjectSession],
    monkeypatch: pytest.MonkeyPatch,
    segments: list[str],
) -> None:
    project = bound(PathPolicy.STRICT)
    root = project.project.root
    statted = _spy_stats(monkeypatch)
    opened = _AuditOpens()
    with opened, pytest.raises(PathOutsideProjectError) as caught:
        resolve_step_paths(_reads("/".join(segments)), project=project)
    monkeypatch.undo()
    assert caught.value.next_step
    assert opened.paths == []
    assert all(Path(path).is_relative_to(root) for path in statted)


def _from_code_under_test(owner: int) -> bool:
    """Tell whether a spied call comes from the test's thread and not from coverage.

    Args:
        owner (int): The ident of the thread that installed the spy.

    Returns:
        bool: True on the owner thread with no frame of the ``coverage`` package on the stack.
    """
    if threading.get_ident() != owner:
        return False
    frame = sys._getframe(2)  # noqa: SLF001  # the spy's caller and everything above it
    while frame is not None:
        if str(frame.f_globals.get("__name__", "")).split(".")[0] == "coverage":
            return False
        frame = frame.f_back
    return True


def _spy_stats(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the ``os.lstat`` and ``os.stat`` calls of the code under test; pass all on.

    The patch is process-wide, so two kinds of call are not the resolver's and are not
    recorded. Coverage's: the first time a traced frame enters a code file, coverage resolves
    the file with ``os.path.realpath``, one ``lstat`` per parent folder, on the test's own
    thread. Under ``--cov`` the first ``pytest.raises`` of a worker made 22 such calls for
    ``_pytest/raises.py`` inside the window; whether an earlier test of the same worker had
    entered that file first decided pass or fail. And those of other threads (a ledger lock
    helper, an HDF5 or PDF exchange thread still alive from an earlier test). A call the
    resolver makes has no coverage frame on its stack and runs on the caller's thread (it
    starts none), so it is still recorded.

    Args:
        monkeypatch (pytest.MonkeyPatch): Undoes the spies.

    Returns:
        list[str]: The paths stat-ed by the code under test, in call order.
    """
    calls: list[str] = []
    real_lstat, real_stat = os.lstat, os.stat
    owner = threading.get_ident()

    def lstat(path: str | Path, *, dir_fd: int | None = None) -> os.stat_result:
        if _from_code_under_test(owner):
            calls.append(str(path))
        return real_lstat(path, dir_fd=dir_fd)

    def spy_stat(
        path: str | Path, *, dir_fd: int | None = None, follow_symlinks: bool = True
    ) -> os.stat_result:
        if _from_code_under_test(owner):
            calls.append(str(path))
        return real_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(os, "stat", spy_stat)
    return calls


def test_locate_reads_an_outside_file_in_place_with_the_warning(
    bound: Callable[[PathPolicy], ProjectSession],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    resolved = resolve_step_paths(
        _reads(str(tmp_path / "outside.dat")), project=bound(PathPolicy.LOCATE)
    )
    assert resolved.sources[0].file.path == (tmp_path / "outside.dat").resolve()
    assert "outside.dat is outside the project folder project" in caplog.text


def test_locate_refuses_a_missing_file(bound: Callable[[PathPolicy], ProjectSession]) -> None:
    with pytest.raises(ProjectPathError, match=r"missing\.dat is not an existing file"):
        resolve_step_paths(_reads("raw/missing.dat"), project=bound(PathPolicy.LOCATE))


def test_run_view_step_runs_a_step_on_its_resolved_paths(
    bound: Callable[[PathPolicy], ProjectSession],
) -> None:
    out = run_view_step(_reads("raw/a.dat"), _Out, project=bound(PathPolicy.STRICT), door="library")
    assert out == _Out(text="inside")


def test_run_view_step_passes_the_session_fetch_only_when_bound(
    bound: Callable[[PathPolicy], ProjectSession],
) -> None:
    assert run_view_step(_Plain(), _Out, project=None, door="library") == _Out(text="plain:True")
    assert run_view_step(_Plain(), _Out, project=bound(PathPolicy.LOCATE), door="library") == _Out(
        text="plain:False"
    )


def test_a_planted_step_never_runs_on_an_outside_path(
    bound: Callable[[PathPolicy], ProjectSession], tmp_path: Path
) -> None:
    _Planted.entered.clear()
    planted = _Planted.model_validate({"sources": [{"file": str(tmp_path / "outside.dat")}]})
    project = bound(PathPolicy.STRICT)  # binding reads the manifest, before the step is given
    opened = _AuditOpens()
    with opened, pytest.raises(PathOutsideProjectError):
        run_view_step(planted, _Out, project=project, door="library")
    with opened, pytest.raises(ProjectBindingError):
        run_view_step(planted, _Out, project=None, door="library")
    assert _Planted.entered == []
    assert opened.paths == []


class _AuditOpens:
    """Record every file opened while active (audit hook ``open``; the hook stays installed)."""

    _active: ClassVar[list["_AuditOpens"]] = []
    _installed: ClassVar[bool] = False

    def __init__(self) -> None:
        self.paths: list[str] = []

    def __enter__(self) -> Self:
        if not _AuditOpens._installed:
            sys.addaudithook(_AuditOpens._hook)
            _AuditOpens._installed = True
        _AuditOpens._active.append(self)
        return self

    def __exit__(self, *exc: object) -> None:
        _AuditOpens._active.remove(self)

    @staticmethod
    def _hook(event: str, args: tuple[object, ...]) -> None:
        if event == "open" and _AuditOpens._active and isinstance(args[0], str | Path):
            for spy in _AuditOpens._active:
                spy.paths.append(str(args[0]))


def path_field_findings(model: type[BaseModel], seen: set[type] | None = None) -> list[str]:
    """List the fields of a model, at any depth, annotated `Path` or `PurePath`.

    Args:
        model (type[BaseModel]): The step or nested model.
        seen (set[type] | None): Models already walked.

    Returns:
        list[str]: ``Model.field`` for each such field.
    """
    seen = set() if seen is None else seen
    if model in seen:
        return []
    seen.add(model)
    found: list[str] = []
    for name, field in model.model_fields.items():
        for leaf in _leaves(field.annotation):
            if isinstance(leaf, type) and issubclass(leaf, PurePath):
                found.append(f"{model.__name__}.{name}")
            elif isinstance(leaf, type) and issubclass(leaf, BaseModel) and leaf is not ProjectPath:
                found.extend(path_field_findings(leaf, seen))
    return found


def _leaves(annotation: object) -> Iterator[object]:
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        yield from _leaves(typing.get_args(annotation)[0])
    elif origin is not None or isinstance(annotation, types.UnionType):
        for argument in typing.get_args(annotation):
            yield from _leaves(argument)
        if isinstance(origin, type) and not issubclass(origin, tuple | list | dict | Mapping):
            yield origin
    else:
        yield annotation


@pytest.mark.structural
def test_no_registered_step_has_a_path_field_that_is_not_a_project_path() -> None:
    assert [f for step in registered_steps() for f in path_field_findings(step)] == []


def test_the_gate_sees_a_path_annotation_at_any_depth() -> None:
    class Inner(BaseModel):
        file: Path

    class Bad(Step):
        unit: ClassVar[Unit] = "report"
        kind: ClassVar[str] = "bad_path"
        summary: ClassVar[str] = "A test step."
        output_model: ClassVar[type[BaseModel]] = _Out

        direct: PurePath | None = None
        nested: tuple[Inner, ...] = ()
        fine: ProjectPath | None = None

    assert path_field_findings(Bad) == ["Bad.direct", "Inner.file"]
    assert path_field_findings(_Reads) == []


@pytest.mark.structural
def test_only_the_runner_writes_the_resolved_path_and_policy() -> None:
    writers = sorted(
        f"{path.relative_to(ROOT)}:{node.lineno}"
        for path in (ROOT / "src" / "spectrafit").rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Attribute)
        and isinstance(node.ctx, ast.Store)
        and node.attr in {"_resolved", "_policy"}
        and not (isinstance(node.value, ast.Name) and node.value.id == "self")
    )
    assert [w.split(":")[0] for w in writers] == ["src/spectrafit/project/session.py"] * 2
    assert session_module.resolve_step_paths is resolve_step_paths


def _stat_twice(path: Path) -> None:
    path.stat()
    path.lstat()


def test_the_stat_spy_counts_the_code_under_test_and_not_another_thread_or_coverage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    as_coverage = types.FunctionType(_stat_twice.__code__, {"__name__": "coverage.files"})
    calls = _spy_stats(monkeypatch)
    other = threading.Thread(target=_stat_twice, args=(tmp_path,))
    other.start()
    other.join()
    as_coverage(tmp_path)
    _stat_twice(tmp_path)
    monkeypatch.undo()
    assert calls == [str(tmp_path), str(tmp_path)]
