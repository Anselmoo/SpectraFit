"""Files inside and outside the project: relative path, or warning and copy offer."""

import hashlib
import logging
import os
import re
import shutil
from pathlib import Path, PurePosixPath

import pytest
from pydantic import ValidationError

from spectrafit.project.paths import (
    IMPORT_FOLDER,
    CopyOffer,
    InsideProject,
    OutsideProject,
    ProjectPathError,
    ProjectRoot,
    is_real_folder,
    undo_created,
)

HASH_PATTERN = re.compile(r"[0-9a-f]{16,}")
NEXT_STEP = f"copy the file to {IMPORT_FOLDER}/b.dat in the project"


def _sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


@pytest.fixture
def layout(tmp_path: Path) -> tuple[ProjectRoot, Path]:
    project = tmp_path / "project"
    (project / "raw").mkdir(parents=True)
    (project / "raw" / "a.dat").write_bytes(b"1 2\n3 4\n")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "b.dat").write_bytes(b"5 6\n")
    return ProjectRoot(root=project), elsewhere


def test_a_file_inside_is_referenced_by_its_relative_posix_path(
    layout: tuple[ProjectRoot, Path],
) -> None:
    project, _ = layout
    for given in ("raw/a.dat", project.root / "raw" / "a.dat", "raw/../raw/a.dat"):
        located = project.locate(given)
        assert located == InsideProject(relative="raw/a.dat", sha256=_sha(b"1 2\n3 4\n"))


def test_an_outside_file_emits_the_warning_and_offers_the_copy(
    layout: tuple[ProjectRoot, Path], caplog: pytest.LogCaptureFixture
) -> None:
    project, elsewhere = layout
    with caplog.at_level(logging.WARNING, logger="spectrafit.project.paths"):
        located = project.locate(elsewhere / "b.dat")
    assert isinstance(located, OutsideProject)
    assert located.absolute == str((elsewhere / "b.dat").resolve())
    assert located.warning.code == "outside_project"
    assert located.warning.message == "b.dat is outside the project folder project"
    assert located.warning.next_step == NEXT_STEP
    assert located.offer == CopyOffer(
        source=located.absolute, target=f"{IMPORT_FOLDER}/b.dat", sha256=_sha(b"5 6\n")
    )
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    assert caplog.records[0].getMessage() == (
        f"b.dat is outside the project folder project; {NEXT_STEP}"
    )
    # porcelain names no hash
    assert not HASH_PATTERN.search(located.warning.message + located.warning.next_step)


def test_accepting_the_offer_copies_the_bytes_and_relocates_inside(
    layout: tuple[ProjectRoot, Path],
) -> None:
    project, elsewhere = layout
    located = project.locate(elsewhere / "b.dat")
    assert isinstance(located, OutsideProject)
    copied = project.copy_into_project(located.offer)
    assert copied == InsideProject(relative=f"{IMPORT_FOLDER}/b.dat", sha256=_sha(b"5 6\n"))
    assert (project.root / copied.relative).read_bytes() == b"5 6\n"
    assert project.locate(copied.relative) == copied
    assert project.copy_into_project(located.offer) == copied  # same bytes: kept
    assert not list((project.root / IMPORT_FOLDER).glob(".copy-*"))


def test_nothing_is_copied_until_the_offer_is_accepted(layout: tuple[ProjectRoot, Path]) -> None:
    project, elsewhere = layout
    project.locate(elsewhere / "b.dat")
    assert not (project.root / IMPORT_FOLDER).exists()


def test_a_symlink_leaving_the_project_counts_as_outside(
    layout: tuple[ProjectRoot, Path],
) -> None:
    project, elsewhere = layout
    (project.root / "raw" / "link.dat").symlink_to(elsewhere / "b.dat")
    located = project.locate("raw/link.dat")
    assert isinstance(located, OutsideProject)
    assert located.absolute == str((elsewhere / "b.dat").resolve())


def test_a_dot_dot_path_leaving_the_project_counts_as_outside(
    layout: tuple[ProjectRoot, Path],
) -> None:
    project, _ = layout
    assert isinstance(project.locate("../elsewhere/b.dat"), OutsideProject)


def test_a_changed_source_is_not_copied(layout: tuple[ProjectRoot, Path]) -> None:
    project, elsewhere = layout
    located = project.locate(elsewhere / "b.dat")
    assert isinstance(located, OutsideProject)
    (elsewhere / "b.dat").write_bytes(b"changed\n")
    with pytest.raises(ProjectPathError) as caught:
        project.copy_into_project(located.offer)
    assert str(caught.value) == (
        "b.dat changed or vanished since the copy was offered. Next step: locate the file again."
    )
    assert not (project.root / IMPORT_FOLDER / "b.dat").exists()


def test_a_target_with_other_bytes_is_never_overwritten(
    layout: tuple[ProjectRoot, Path],
) -> None:
    project, elsewhere = layout
    (project.root / IMPORT_FOLDER).mkdir()
    (project.root / IMPORT_FOLDER / "b.dat").write_bytes(b"mine\n")
    located = project.locate(elsewhere / "b.dat")
    assert isinstance(located, OutsideProject)
    with pytest.raises(ProjectPathError) as caught:
        project.copy_into_project(located.offer)
    assert str(caught.value) == (
        f"{IMPORT_FOLDER}/b.dat already exists with other content. Next step: move it away or "
        "rename the outside file, then locate it again."
    )
    assert (project.root / IMPORT_FOLDER / "b.dat").read_bytes() == b"mine\n"


def test_a_target_leaving_the_project_is_refused(layout: tuple[ProjectRoot, Path]) -> None:
    project, elsewhere = layout
    offer = CopyOffer(
        source=str((elsewhere / "b.dat").resolve()), target="../b.dat", sha256=_sha(b"5 6\n")
    )
    with pytest.raises(ProjectPathError) as caught:
        project.copy_into_project(offer)
    assert str(caught.value) == (
        "copy target ../b.dat leaves the project. Next step: locate the file again."
    )


def test_a_missing_file_is_refused_with_a_next_step(layout: tuple[ProjectRoot, Path]) -> None:
    project, _ = layout
    with pytest.raises(ProjectPathError) as caught:
        project.locate("raw/missing.dat")
    assert str(caught.value) == (
        "missing.dat is not an existing file. Next step: check the path or create the file first."
    )


def test_the_root_must_be_an_existing_folder(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="not an existing folder"):
        ProjectRoot(root=tmp_path / "nowhere")


def test_the_copy_is_staged_beside_the_target_and_cleaned_up(
    layout: tuple[ProjectRoot, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    project, elsewhere = layout
    located = project.locate(elsewhere / "b.dat")
    assert isinstance(located, OutsideProject)
    staged: list[Path] = []
    real_copyfile = shutil.copyfile

    def spy(source: Path, destination: str) -> object:
        staged.append(Path(destination))
        return real_copyfile(source, destination)

    monkeypatch.setattr(shutil, "copyfile", spy)
    project.copy_into_project(located.offer)
    assert len(staged) == 1
    assert staged[0].parent == project.root / IMPORT_FOLDER
    assert staged[0].name.startswith(".copy-")
    assert not staged[0].exists()


def test_a_source_changing_during_the_copy_is_refused(
    layout: tuple[ProjectRoot, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    project, elsewhere = layout
    located = project.locate(elsewhere / "b.dat")
    assert isinstance(located, OutsideProject)

    def changing_copy(source: Path, destination: str) -> object:
        del source
        return Path(destination).write_bytes(b"changed underway\n")

    monkeypatch.setattr(shutil, "copyfile", changing_copy)
    with pytest.raises(ProjectPathError) as caught:
        project.copy_into_project(located.offer)
    assert str(caught.value) == (
        "b.dat changed while it was copied. Next step: locate the file again."
    )
    assert not (project.root / IMPORT_FOLDER / "b.dat").exists()
    assert not list((project.root / IMPORT_FOLDER).glob(".copy-*"))


def test_a_target_appearing_during_the_copy_is_not_overwritten(
    layout: tuple[ProjectRoot, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    project, elsewhere = layout
    located = project.locate(elsewhere / "b.dat")
    assert isinstance(located, OutsideProject)
    real_link = os.link

    def racing_link(source: str, target: Path) -> None:
        Path(target).write_bytes(b"racer\n")
        real_link(source, target)

    monkeypatch.setattr(os, "link", racing_link)
    with pytest.raises(ProjectPathError) as caught:
        project.copy_into_project(located.offer)
    assert str(caught.value) == (
        f"{IMPORT_FOLDER}/b.dat appeared while copying. Next step: locate the file again."
    )
    assert (project.root / IMPORT_FOLDER / "b.dat").read_bytes() == b"racer\n"
    assert not list((project.root / IMPORT_FOLDER).glob(".copy-*"))


def test_a_copy_goes_into_an_existing_folder_and_creates_missing_ones(
    layout: tuple[ProjectRoot, Path],
) -> None:
    project, elsewhere = layout
    (project.root / IMPORT_FOLDER).mkdir()
    located = project.locate(elsewhere / "b.dat")
    assert isinstance(located, OutsideProject)
    assert project.copy_into_project(located.offer).relative == f"{IMPORT_FOLDER}/b.dat"
    nested = located.offer.model_copy(update={"target": "deep/er/b.dat"})
    assert project.copy_into_project(nested).relative == "deep/er/b.dat"
    assert (project.root / "deep" / "er" / "b.dat").read_bytes() == b"5 6\n"


def test_a_real_folder_inside_the_project_counts_and_may_not_exist_yet(tmp_path: Path) -> None:
    project = ProjectRoot(root=tmp_path)
    (tmp_path / "verification").mkdir()
    assert is_real_folder(project, PurePosixPath("verification"))
    assert is_real_folder(project, PurePosixPath("verification/not/yet"))
    assert is_real_folder(project, PurePosixPath())


@pytest.mark.parametrize("where", ["verification", "verification/inner"])
def test_a_link_anywhere_on_the_way_is_no_real_folder(tmp_path: Path, where: str) -> None:
    (tmp_path / "project" / "verification").mkdir(parents=True)
    project = ProjectRoot(root=tmp_path / "project")
    (tmp_path / "elsewhere").mkdir()
    link = tmp_path / "project" / where
    if where == "verification":
        link.rmdir()
    link.symlink_to(tmp_path / "elsewhere")
    assert not is_real_folder(project, PurePosixPath("verification/inner/deeper"))
    assert is_real_folder(project, PurePosixPath("raw"))


def test_a_folder_that_leaves_the_project_is_no_real_folder(tmp_path: Path) -> None:
    (tmp_path / "project").mkdir()
    project = ProjectRoot(root=tmp_path / "project")
    assert not is_real_folder(project, PurePosixPath("../elsewhere"))


def test_undo_removes_the_created_files_then_the_empty_created_folders(tmp_path: Path) -> None:
    project = ProjectRoot(root=tmp_path)
    kept = tmp_path / "verification"
    kept.mkdir()
    (kept / "old.py").write_text("old")
    made = kept / "new"
    made.mkdir()
    deeper = made / "deeper"
    deeper.mkdir()
    files = [made / "a.py", deeper / "b.py", kept / "c.py"]
    for path in files:
        path.write_text("x")
    undo_created(project, files, [made, deeper])
    assert sorted(p.name for p in kept.iterdir()) == ["old.py"]


def test_undo_keeps_a_created_folder_that_is_not_empty(tmp_path: Path) -> None:
    project = ProjectRoot(root=tmp_path)
    made = tmp_path / "made"
    made.mkdir()
    (made / "foreign.txt").write_text("not ours")
    undo_created(project, [made / "missing.py"], [made])
    assert (made / "foreign.txt").read_text() == "not ours"


def test_undo_never_removes_through_a_folder_that_became_a_link(tmp_path: Path) -> None:
    (tmp_path / "project").mkdir()
    project = ProjectRoot(root=tmp_path / "project")
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "a.py").write_text("keep me")
    (victim / "empty").mkdir()
    swapped = tmp_path / "project" / "verification"
    swapped.symlink_to(victim)
    undo_created(project, [swapped / "a.py"], [swapped, swapped / "empty"])
    assert (victim / "a.py").read_text() == "keep me"
    assert (victim / "empty").is_dir()


def test_undo_leaves_a_file_outside_the_project_alone(tmp_path: Path) -> None:
    (tmp_path / "project").mkdir()
    project = ProjectRoot(root=tmp_path / "project")
    outside = tmp_path / "outside.py"
    outside.write_text("keep")
    undo_created(project, [outside], [tmp_path])
    assert outside.read_text() == "keep"
