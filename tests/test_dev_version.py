"""The version of a development state, from the commit it is built from."""

import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tools import dev_version as module
from tools.dev_version import (
    DevVersionError,
    dev_version,
    read_head,
    refuse_released,
    source_state,
)
from tools.index_state import Answer, Ask, Index, IndexStateError
from tools.release_names import version_refusal

pytestmark = [pytest.mark.terminal_output]

DIGEST: Final = "0123456789abcdef" * 4
LINE: Final = f"Source-State: {DIGEST}"
RELEASER: Final = "1+a-release[bot]@users.noreply.github.com"
"""A made-up address, so that the tests do not depend on the chosen one."""
HOSTS: Final[dict[Index, str]] = {"pypi": "pypi.org", "testpypi": "test.pypi.org"}
PAGE: Final = "/pypi/spectrafit/2.0.0a1/json"


def _ask(answers: Mapping[str, Answer], asked: list[str] | None = None) -> Ask:
    """Answer the page of 2.0.0a1 by host; anything else is not found.

    Returns:
        Ask: The connection.
    """

    def ask(host: str, path: str) -> Answer:
        if asked is not None:
            asked.append(host + path)
        return answers.get(host, Answer(status=404)) if path == PAGE else Answer(status=404)

    return ask


def _page(*, yanked: bool = False, files: int = 1) -> Answer:
    file = {"filename": "x.whl", "digests": {"sha256": "0"}, "yanked": yanked}
    return Answer(status=200, body=json.dumps({"urls": [file] * files}).encode())


@pytest.fixture(autouse=True)
def _a_chosen_committer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "RELEASE_COMMITTER", RELEASER)


def main(arguments: Sequence[str], ask: Ask | None = None) -> int:
    """Run the command with indexes that hold nothing, unless a test plants an answer.

    Returns:
        int: The exit code.
    """
    return module.main(arguments, _ask({}) if ask is None else ask)


@given(
    seconds=st.integers(0, 60 * 365 * 24 * 3600),
    hours=st.integers(-12, 14),
)
def test_the_version_holds_the_time_in_utc_whatever_the_zone(seconds: int, hours: int) -> None:
    moment = datetime(2020, 1, 1, tzinfo=UTC) + timedelta(seconds=seconds)
    name = dev_version("2.0.0a1", moment.astimezone(timezone(timedelta(hours=hours))))
    base, _, stamp = name.rpartition(".dev")
    assert base == "2.0.0a1"
    assert datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=UTC) == moment
    assert version_refusal(name, "testpypi") is None
    assert version_refusal(name, "pypi") is not None


@pytest.mark.parametrize("base", ["2.0.0", "1.5.2", "2.0.0a1.dev1", "2.1.0b1", "x"])
def test_a_version_without_a_name_for_its_states_is_refused(base: str) -> None:
    with pytest.raises(DevVersionError):
        dev_version(base, datetime(2026, 12, 26, tzinfo=UTC))


def _commit(
    folder: Path, message: str, version: str = "2.0.0a1", committer: str = RELEASER
) -> Path:
    """Make a repository with one commit.

    Returns:
        Path: Its project file.
    """
    project = folder / "pyproject.toml"
    project.write_text(f'[project]\nversion = "{version}"\n', encoding="utf-8")
    given_names = {
        "GIT_AUTHOR_NAME": "a",
        "GIT_AUTHOR_EMAIL": "a@example.org",
        "GIT_AUTHOR_DATE": "2020-01-01T00:00:00+00:00",
        "GIT_COMMITTER_NAME": "a",
        "GIT_COMMITTER_EMAIL": committer,
        "GIT_COMMITTER_DATE": "2026-12-26T23:30:05+02:00",
    }
    for call in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", message]):
        subprocess.run(  # noqa: S603  # fixed arguments
            ["git", "-C", str(folder), *call],  # noqa: S607  # git from PATH
            env={"PATH": os.environ["PATH"], "HOME": str(folder), **given_names},
            check=True,
        )
    return project


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(f"Release\n\n{LINE}", id="alone"),
        pytest.param(
            f"Release\n\nText.\n\n{LINE}\nCo-Authored-By: A <a@example.org>", id="with another"
        ),
    ],
)
def test_the_line_of_a_release_commit_is_read(tmp_path: Path, message: str) -> None:
    assert source_state(read_head(_commit(tmp_path, message).parent)) == DIGEST


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(f"Fix a typo\n\n{LINE}", id="at the end"),
        pytest.param(f"Fix a typo\n\n{LINE}\n{LINE}", id="twice"),
        pytest.param(f"Fix a typo\n\n{LINE}\n\nThanks.", id="in the middle"),
        pytest.param(f"Fix a typo\n\n{LINE[:-1]}", id="damaged"),
    ],
)
@pytest.mark.parametrize(
    "committer",
    [
        "noreply@github.com",
        "x@example.org",
        f"x{RELEASER}",
        RELEASER.upper(),
        f"{RELEASER} {RELEASER}",
    ],
)
def test_the_line_in_the_commit_of_anybody_else_uploads_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], message: str, committer: str
) -> None:
    project = _commit(tmp_path, message, committer=committer)
    assert main(["--pyproject", str(project)], _silent) == 0
    assert capsys.readouterr().out == "upload=false\n"


@pytest.mark.parametrize(
    "message", ["Release", f"See {LINE}", f"Release\n\n> {LINE}", f"Release\n\n`{LINE}`"]
)
def test_a_release_commit_without_the_line_uploads_nothing(tmp_path: Path, message: str) -> None:
    assert source_state(read_head(_commit(tmp_path, message).parent)) is None


@pytest.mark.parametrize("committer", ["", "a@example.org"])
def test_without_a_chosen_committer_no_commit_is_a_release_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, committer: str
) -> None:
    monkeypatch.setattr(module, "RELEASE_COMMITTER", "")
    project = _commit(tmp_path, f"Release\n\n{LINE}", committer=committer)
    assert source_state(read_head(project.parent)) is None


@pytest.mark.parametrize(
    "trailers",
    [
        pytest.param(LINE[:-1], id="63 digits"),
        pytest.param(f"{LINE}0", id="65 digits"),
        pytest.param(f"Source-State: {DIGEST.upper()}", id="capitals"),
        pytest.param(f"{LINE}\n{LINE}", id="twice"),
        pytest.param(f"{LINE}\n and more", id="two lines"),
        pytest.param("Source-State:", id="empty"),
    ],
)
def test_a_damaged_line_of_a_release_commit_is_an_error_and_no_silent_no(
    tmp_path: Path, trailers: str
) -> None:
    commit = read_head(_commit(tmp_path, f"Release\n\n{trailers}").parent)
    with pytest.raises(DevVersionError, match="exactly one line"):
        source_state(commit)


def _raw_commit(folder: Path, committer: bytes, message: bytes) -> Path:
    """Make a commit that git itself would not write.

    Returns:
        Path: Its project file.
    """
    project = _commit(folder, "first")
    git = ["git", "-C", str(folder)]
    show = [*git, "rev-parse", "HEAD^{tree}"]
    tree = subprocess.run(show, capture_output=True, check=True).stdout.strip()  # noqa: S603  # fixed arguments
    who = b"a <%s> 1766784605 +0000"
    lines = (b"tree " + tree, b"author " + who % b"a@example.org", b"committer " + who % committer)
    write = [*git, "hash-object", "-t", "commit", "-w", "--literally", "--stdin"]
    data = b"\n".join(lines) + b"\n\n" + message
    made = subprocess.run(write, input=data, capture_output=True, check=True).stdout.strip()  # noqa: S603  # fixed arguments
    subprocess.run([*git, "update-ref", "HEAD", made.decode()], check=True)  # noqa: S603  # fixed arguments
    return project


@pytest.mark.parametrize("end", [b"\r", b"\x0b", b"\xc2\x85", b"\xe2\x80\xa8"])
def test_a_line_break_in_the_address_of_the_committer_brings_no_mark(
    tmp_path: Path, end: bytes
) -> None:
    project = _raw_commit(tmp_path, RELEASER.encode() + end + LINE.encode(), b"Release\n")
    commit = read_head(project.parent)
    assert commit.marks == ()
    assert source_state(commit) is None


def test_bytes_that_are_no_text_are_an_answer_and_no_crash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    message = b"Release\n\nSource-State: \xff\xfe\n"
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    other = _raw_commit(tmp_path / "a", b"\xff@example.org", message)
    assert main(["--pyproject", str(other)], _silent) == 0
    assert capsys.readouterr().out == "upload=false\n"
    ours = _raw_commit(tmp_path / "b", RELEASER.encode(), message)
    assert main(["--pyproject", str(ours)], _silent) == 2
    assert capsys.readouterr().out == ""


def test_the_command_takes_the_time_of_the_commit_not_of_its_author(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = _commit(tmp_path, f"Release\n\n{LINE}")
    assert main(["--pyproject", str(project)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["upload=true", "version=2.0.0a1.dev20261226213005", f"state={DIGEST}"]


def test_the_command_ends_well_without_the_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = _commit(tmp_path, "A change", version="2.0.0")
    assert main(["--pyproject", str(project)]) == 0
    shown = capsys.readouterr()
    assert shown.out == "upload=false\n"
    assert "nothing is uploaded" in shown.err


@pytest.mark.parametrize(
    ("message", "version"),
    [("Release\n\nSource-State: x", "2.0.0a1"), (f"Release\n\n{LINE}", "2.0.0")],
)
def test_the_command_stops_on_a_damaged_line_or_a_refused_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], message: str, version: str
) -> None:
    project = _commit(tmp_path, message, version)
    assert main(["--pyproject", str(project)]) == 2
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("index", ["pypi", "testpypi"])
@pytest.mark.parametrize(
    "page",
    [
        pytest.param(_page(), id="released"),
        pytest.param(_page(yanked=True), id="withdrawn, so its number is used up"),
        pytest.param(_page(files=0), id="without files, so its number is used up"),
    ],
)
def test_a_state_of_an_alpha_that_is_already_out_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], index: Index, page: Answer
) -> None:
    project = _commit(tmp_path, f"Release\n\n{LINE}")
    assert main(["--pyproject", str(project)], _ask({HOSTS[index]: page})) == 2
    shown = capsys.readouterr()
    assert shown.out == ""
    title = {"pypi": "PyPI", "testpypi": "TestPyPI"}[index]
    assert shown.err == (
        f"2.0.0a1 is already on {title}. A development version of it would sort before that "
        "release, and nobody would get it: raise the version in pyproject.toml to the next one.\n"
    )


def test_both_indexes_are_asked_for_the_alpha_and_not_for_the_state(tmp_path: Path) -> None:
    asked: list[str] = []
    project = _commit(tmp_path, f"Release\n\n{LINE}")
    assert main(["--pyproject", str(project)], _ask({}, asked)) == 0
    assert asked == [f"pypi.org{PAGE}", f"test.pypi.org{PAGE}"]


@pytest.mark.parametrize("index", ["pypi", "testpypi"])
@pytest.mark.parametrize(
    ("answer", "said"),
    [
        (Answer(status=503), "answered with status 503"),
        (Answer(status=301), "answered with status 301"),
        (Answer(status=200, body=b"<html>"), "cannot be read"),
    ],
)
def test_an_index_that_cannot_be_asked_stops_the_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], index: Index, answer: Answer, said: str
) -> None:
    project = _commit(tmp_path, f"Release\n\n{LINE}")
    assert main(["--pyproject", str(project)], _ask({HOSTS[index]: answer})) == 2
    shown = capsys.readouterr()
    assert shown.out == ""
    assert said in shown.err


def _silent(host: str, path: str) -> Answer:
    msg = f"{host} does not answer to {path}"
    raise IndexStateError(msg)


def test_an_index_without_an_answer_stops_the_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = _commit(tmp_path, f"Release\n\n{LINE}")
    assert main(["--pyproject", str(project)], _silent) == 2
    shown = capsys.readouterr()
    assert (shown.out, "does not answer" in shown.err) == ("", True)


def test_a_commit_that_is_no_copy_asks_no_index(tmp_path: Path) -> None:
    project = _commit(tmp_path, "A change")
    assert main(["--pyproject", str(project)], _silent) == 0


def test_only_the_alpha_itself_counts_as_released() -> None:
    held = _ask({"pypi.org": _page()})
    refuse_released("2.0.0a2", held)
    refuse_released("2.0.0a11", held)
    with pytest.raises(DevVersionError, match="already on PyPI"):
        refuse_released("2.0.0a1", held)


def test_the_command_stops_outside_a_checkout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert main(["--pyproject", str(tmp_path / "pyproject.toml")]) == 2
    assert "git cannot read" in capsys.readouterr().err
