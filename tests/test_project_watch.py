"""`sf watch`: the pure poll step, the thin loop and the restart rule.

The oracles are hand-written expectations and `hashlib` on the file bytes, never our own hash
function: a file's hash in a reason is compared with the SHA-256 of the bytes the test wrote.
"""

import hashlib
import math
import os
import stat
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import FunctionType
from typing import Final

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from spectrafit import _facade as facade
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import main
from spectrafit.cli.watch import submit_with
from spectrafit.errors import SpectraFitError
from spectrafit.fitting import FitResult
from spectrafit.model.components import ConstantBackground, FitModel, GaussianPeak, ParameterSpec
from spectrafit.project.hashing import ContentHash, SourceRef
from spectrafit.project.identities import new_run_id
from spectrafit.project.ledger import RunEntry
from spectrafit.project.operation_log import RECORD_KINDS
from spectrafit.project.session import (
    PathOutsideProjectError,
    ProjectBindingError,
    ProjectSession,
    init_project,
    open_project,
)
from spectrafit.project.session_export import session_script
from spectrafit.project.snapshots import _file_bytes
from spectrafit.project.undo import newest_in_effect
from spectrafit.project.watch import (
    MAX_WATCHED_BYTES,
    WATCH_TICK_KIND,
    Decision,
    FileObservation,
    Seen,
    SubmitOutcome,
    TickReport,
    WatchedFile,
    WatchError,
    WatchPollOnce,
    WatchTick,
    held_hashes,
    list_folder,
    poll_once,
    sha256_of_file,
    watch_loop,
)
from spectrafit.reading.columns import MAX_TABLE_BYTES_CEILING, ColumnsOptions, TableFormat
from spectrafit.report.methods_facts import methods_facts
from spectrafit.steps.paths import PathPolicy, ProjectPath

OPTIONS: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
)
MODEL: Final = FitModel(
    components=(
        GaussianPeak(
            id="p1",
            amplitude=ParameterSpec(value=4.0),
            center=ParameterSpec(value=7109.5),
            sigma=ParameterSpec(value=1.0, min=0.01),
        ),
        ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),
    )
)
INTERVAL: Final = 10.0


def _write_csv(folder: Path, name: str, seed: int) -> bytes:
    x = np.linspace(7100.0, 7120.0, 201)
    y = 5.0 * np.exp(-0.5 * ((x - 7110.0) / 1.2) ** 2) + 0.3
    y = y + np.random.default_rng(seed).normal(0.0, 0.05, x.size)
    lines = ["energy,intensity", *(f"{a:.3f},{b:.6f}" for a, b in zip(x, y, strict=True))]
    raw = ("\n".join(lines) + "\n").encode()
    (folder / name).write_bytes(raw)
    return raw


def _sha(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project with an empty folder ``incoming``.

    Returns:
        Path: The project root.
    """
    folder = tmp_path / "project"
    (folder / "incoming").mkdir(parents=True)
    init_project(folder)
    return folder


def _no_submit(path: Path, sha256: ContentHash) -> SubmitOutcome:
    """Submit nothing: the loop's function for a test that only looks at decisions.

    Args:
        path (Path): The file, unused.
        sha256 (ContentHash): Its hash, unused.

    Returns:
        SubmitOutcome: No results.
    """
    del path, sha256
    return SubmitOutcome()


def _no_sleep(seconds: float) -> None:
    """Wait for no time, so a test never sleeps.

    Args:
        seconds (float): The interval, unused.
    """
    del seconds


def _hash_by_table(table: dict[str, str]) -> Callable[[str], ContentHash]:
    def hash_file(path: str) -> ContentHash:
        return "sha256:" + table[path] * 64

    return hash_file


def _file(path: str, size: int = 10, mtime_ns: int = 5) -> FileObservation:
    return FileObservation(path=path, size=size, mtime_ns=mtime_ns)


def _actions(result_decisions: tuple[Decision, ...]) -> list[str]:
    return [decision.action for decision in result_decisions]


def test_a_new_stable_file_is_submitted_on_the_second_poll_with_one_watch_tick(
    root: Path,
) -> None:
    """With ``stable_polls`` 2 a new file waits, is submitted on poll 2 and one tick names it.

    Interval 10 s: the run exists after one wait of 10 s, within the 20 s (2 x interval) bound.
    """
    raw = _write_csv(root / "incoming", "a.csv", 7)
    session = open_project(root, policy=PathPolicy.LOCATE)
    waits: list[float] = []
    reports = _run_with_sleep(session, waits, ticks=3)
    first, second, third = reports
    assert [(d.path, d.action) for d in first.decisions] == [("a.csv", "wait")]
    assert [(d.path, d.action) for d in second.decisions] == [("a.csv", "submit")]
    assert second.decisions[0].sha256 == _sha(raw)
    assert [(d.path, d.action) for d in third.decisions] == [("a.csv", "skip")]
    assert waits == [INTERVAL, INTERVAL]
    ticks = [e for e in session.operations.entries() if e.kind == WATCH_TICK_KIND]
    assert len(ticks) == 1
    assert ticks[0].origin == "human"
    tick = WatchTick.model_validate_json(ticks[0].parameters_json)
    assert [file.path for file in tick.files] == ["a.csv"]
    assert tick.files[0].sha256 == _sha(raw)
    assert [r.status for r in session.runs.entries()] == ["stored"]
    assert tick.files[0].results == (session.runs.entries()[0].content_id,)
    assert [report.operation_id is not None for report in reports] == [False, True, False]


def _run_with_sleep(
    session: ProjectSession, waits: list[float], *, ticks: int
) -> tuple[TickReport, ...]:
    return watch_loop(
        session,
        "incoming",
        submit_with(session, OPTIONS, MODEL),
        interval=INTERVAL,
        ticks=ticks,
        sleep=waits.append,
    )


def test_a_tick_that_submits_nothing_writes_nothing(root: Path) -> None:
    session = open_project(root, policy=PathPolicy.LOCATE)
    reports = watch_loop(session, "incoming", _no_submit, ticks=3, sleep=_no_sleep)
    assert [report.operation_id for report in reports] == [None, None, None]
    assert session.operations.entries() == ()


def test_a_failed_submit_is_reported_recorded_nowhere_and_not_tried_again(root: Path) -> None:
    _write_csv(root / "incoming", "a.csv", 1)
    session = open_project(root, policy=PathPolicy.LOCATE)
    calls: list[Path] = []

    problem = "no fit"

    def refuse(path: Path, sha256: ContentHash) -> SubmitOutcome:
        del sha256
        calls.append(path)
        raise SpectraFitError(problem, "change the model")

    reports = watch_loop(session, "incoming", refuse, ticks=4, sleep=_no_sleep)
    assert len(calls) == 1
    assert [(f.path, f.reason) for f in reports[1].failed] == [
        ("a.csv", "no fit. Next step: change the model.")
    ]
    third = reports[2].decisions[0]
    assert third.action == "skip"
    assert third.reason.startswith("left alone: its submit failed (no fit")
    assert "already submitted" not in third.reason
    assert [report.operation_id for report in reports] == [None] * 4
    assert session.operations.entries() == ()


@pytest.mark.parametrize("stable_polls", [2, 3, 5])
def test_every_file_ends_in_submit_or_skip_and_a_changing_file_waits(stable_polls: int) -> None:
    """After ``stable_polls`` + 1 polls of an unchanged listing of 30 files each is submit or skip.

    Decision table (rows: poll number k of an unchanged file, ``n`` = stable_polls):

    | k            | known hash | decision                         |
    |--------------|------------|----------------------------------|
    | 1 .. n-1     | any        | wait                             |
    | n            | no         | submit                           |
    | n            | yes        | skip, reason names the hash      |
    | n+1          | no         | skip (already submitted)         |
    | n+1          | yes        | skip                             |

    A file whose size, or whose mtime, differs from the previous poll is ``wait``.
    """
    names = [f"f{index:02d}.csv" for index in range(30)]
    hashes = {name: _sha(name.encode()) for name in names}
    known = {hashes[name] for name in names[:10]}
    listing = [_file(name) for name in names]

    def hashed(path: str) -> ContentHash:
        return hashes[path]

    seen: tuple[Seen, ...] = ()
    history = []
    for _ in range(stable_polls + 1):
        result = poll_once(listing, seen, known, hashed, stable_polls=stable_polls)
        seen = result.seen
        history.append(result.decisions)
    for poll, decisions in enumerate(history[: stable_polls - 1], start=1):
        assert set(_actions(decisions)) == {"wait"}, poll
    at_stable = history[stable_polls - 1]
    assert len(at_stable) == 30
    for index, decision in enumerate(at_stable):
        assert decision.action == ("skip" if index < 10 else "submit"), decision
        assert decision.sha256 == hashes[names[index]]
    last = history[stable_polls]
    assert [d.action for d in last] == ["skip"] * 30
    for decision in last:
        assert decision.reason.strip() != ""
    for decisions in history:
        assert all(decision.reason.strip() for decision in decisions)
    changed_size = [_file(names[0], size=11), *listing[1:]]
    changed_time = [_file(names[0], mtime_ns=6), *listing[1:]]
    for changed in (changed_size, changed_time):
        result = poll_once(changed, seen, known, hashed, stable_polls=stable_polls)
        assert result.decisions[0].action == "wait"
        assert result.decisions[0].reason == "size or time changed since last poll"
        assert result.seen[0].stable == 1
        assert {d.action for d in result.decisions[1:]} == {"skip"}


def test_a_file_that_changes_after_it_was_submitted_waits_and_is_submitted_again() -> None:
    hashed = _hash_by_table({"a": "a"})
    first = poll_once([_file("a")], (), set(), hashed)
    second = poll_once([_file("a")], first.seen, set(), hashed)
    assert second.decisions[0].action == "submit"
    third = poll_once([_file("a", size=11)], second.seen, set(), hashed)
    assert third.decisions[0].action == "wait"
    fourth = poll_once([_file("a", size=11)], third.seen, set(), hashed)
    assert fourth.decisions[0].action == "submit"


def test_a_file_that_leaves_the_listing_is_forgotten() -> None:
    hashed = _hash_by_table({"a": "a"})
    first = poll_once([_file("a")], (), set(), hashed)
    gone = poll_once([], first.seen, set(), hashed)
    assert gone.decisions == ()
    assert gone.seen == ()
    again = poll_once([_file("a")], gone.seen, set(), hashed)
    assert again.decisions[0].action == "wait"


@pytest.mark.parametrize(
    ("stable_polls", "accepted"), [(0, False), (1, False), (2, True), (3, True)]
)
def test_stable_polls_has_a_minimum_of_two(*, stable_polls: int, accepted: bool) -> None:
    hashed = _hash_by_table({"a": "a"})
    if accepted:
        assert poll_once([_file("a")], (), set(), hashed, stable_polls=stable_polls).decisions
    else:
        with pytest.raises(WatchError, match="below the minimum 2"):
            poll_once([_file("a")], (), set(), hashed, stable_polls=stable_polls)


def test_an_empty_and_a_one_file_listing_and_a_duplicate_path() -> None:
    hashed = _hash_by_table({"a": "a"})
    assert poll_once([], (), set(), hashed).decisions == ()
    assert len(poll_once([_file("a")], (), set(), hashed).decisions) == 1
    with pytest.raises(WatchError, match="listed twice"):
        poll_once([_file("a"), _file("a", size=3)], (), set(), hashed)


def test_each_decision_says_why_and_a_repeat_keeps_the_hash_and_the_first_decision() -> None:
    """The reasons of wait, submit and the repeated skip, and the state carried after them.

    A repeated skip names the hash of the content it leaves alone, and ``Seen.decided`` stays
    the ``submit`` that was taken, not the ``skip`` that repeats it.
    """
    sha256 = "sha256:" + "a" * 64
    hashed = _hash_by_table({"a": "a"})
    first = poll_once([_file("a")], (), set(), hashed)
    assert first.decisions[0].reason == "new file, seen once"
    second = poll_once([_file("a")], first.seen, set(), hashed)
    submit = second.decisions[0]
    assert submit.reason == f"unchanged in 2 polls and sha256 {sha256} is not in the store"
    third = poll_once([_file("a")], second.seen, set(), hashed)
    repeat = third.decisions[0]
    assert (repeat.action, repeat.sha256) == ("skip", sha256)
    assert repeat.reason == f"already submitted by this watcher (sha256 {sha256})"
    assert third.seen[0].decided == submit


def test_a_path_listed_twice_is_refused_with_the_problem_and_the_next_step() -> None:
    with pytest.raises(WatchError) as refused:
        poll_once([_file("a"), _file("a", size=3)], (), set(), _hash_by_table({"a": "a"}))
    assert str(refused.value) == "a path is listed twice. Next step: list each file once."


def test_a_twin_left_alone_stays_left_alone_and_is_not_hashed_again() -> None:
    """The skip of the second file with equal bytes is carried as its decision."""
    asked: list[str] = []

    def hash_file(path: str) -> ContentHash:
        asked.append(path)
        return "sha256:" + "a" * 64

    listing = [_file("a"), _file("b")]
    first = poll_once(listing, (), set(), hash_file)
    second = poll_once(listing, first.seen, set(), hash_file)
    twin = second.decisions[1]
    assert (twin.path, twin.action) == ("b", "skip")
    assert second.seen[1].decided == twin
    third = poll_once(listing, second.seen, set(), hash_file)
    assert third.decisions[1] == twin
    assert asked == ["a", "b"]


def test_the_hash_is_asked_once_and_only_for_a_file_that_just_became_stable() -> None:
    asked: list[str] = []

    def spy(path: str) -> ContentHash:
        asked.append(path)
        return "sha256:" + "a" * 64

    seen: tuple[Seen, ...] = ()
    counts = []
    for _ in range(4):
        seen = poll_once([_file("a")], seen, set(), spy, stable_polls=3).seen
        counts.append(len(asked))
    assert counts == [0, 0, 1, 1]


def test_poll_once_touches_nothing_but_the_injected_hash_function(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With the file system, the clock and the environment made to raise, a poll still runs.

    The patches hold only around the two polls, so a hit is this assertion, not a crash of a
    test worker. It shows purity for these calls only; the code check below covers every name.
    """
    (tmp_path / "real.csv").write_bytes(b"x")

    def forbidden(*args: object, **kwargs: object) -> object:
        del args, kwargs
        message = "poll_once touched the outside world"
        raise AssertionError(message)

    outside = (
        (os, "stat"),
        (os, "lstat"),
        (os, "listdir"),
        (os, "scandir"),
        (os, "getenv"),
        (Path, "open"),
        (Path, "stat"),
        (Path, "read_bytes"),
        (Path, "glob"),
        (os, "open"),
        (__import__("time"), "time"),
        (__import__("time"), "monotonic"),
        (__import__("time"), "sleep"),
    )
    listing = [_file("b"), _file("a")]
    hashed = _hash_by_table({"a": "a", "b": "b"})
    with monkeypatch.context() as patch:
        for owner, name in outside:
            patch.setattr(owner, name, forbidden)
        first = poll_once(listing, (), set(), hashed)
        second = poll_once(listing, first.seen, {"sha256:" + "b" * 64}, hashed)
    assert [(d.path, d.action) for d in second.decisions] == [("a", "submit"), ("b", "skip")]
    assert listing == [_file("b"), _file("a")]


@given(
    names=st.lists(st.text("abcdef", min_size=1, max_size=4), min_size=0, max_size=12, unique=True),
    stable_polls=st.integers(min_value=2, max_value=5),
    known_share=st.integers(min_value=0, max_value=3),
)
@settings(max_examples=60, deadline=None)
def test_property_an_unchanged_listing_settles_and_each_file_is_hashed_once(
    names: list[str], stable_polls: int, known_share: int
) -> None:
    """Invariant: after n polls each unchanged file is submit or skip, never wait, hashed once."""
    asked: list[str] = []

    def hash_file(path: str) -> ContentHash:
        asked.append(path)
        return "sha256:" + hashlib.sha256(path.encode()).hexdigest()

    held = {
        "sha256:" + hashlib.sha256(name.encode()).hexdigest()
        for index, name in enumerate(names)
        if index % 4 < known_share
    }
    listing = [_file(name) for name in names]
    seen: tuple[Seen, ...] = ()
    for poll in range(1, stable_polls + 2):
        result = poll_once(listing, seen, held, hash_file, stable_polls=stable_polls)
        seen = result.seen
        actions = {decision.action for decision in result.decisions}
        if poll < stable_polls:
            assert actions <= {"wait"}
        else:
            assert actions <= {"submit", "skip"}
        assert all(decision.reason for decision in result.decisions)
    assert sorted(asked) == sorted(names)


@given(
    contents=st.dictionaries(st.text("abcdef", min_size=1, max_size=3), st.sampled_from("xyz")),
    held_contents=st.sets(st.sampled_from("xyz")),
)
@settings(max_examples=60, deadline=None)
def test_property_each_unknown_content_is_submitted_once_by_its_first_path(
    contents: dict[str, str], held_contents: set[str]
) -> None:
    """Invariant: one submit per content not held, by the first path; every other file is a skip."""
    expected: dict[str, str] = {}
    for path in sorted(contents):
        if contents[path] not in held_contents:
            expected.setdefault(contents[path], path)

    def hash_file(path: str) -> ContentHash:
        return _sha(contents[path].encode())

    held = {_sha(content.encode()) for content in held_contents}
    listing = [_file(path) for path in contents]
    first = poll_once(listing, (), held, hash_file)
    second = poll_once(listing, first.seen, held, hash_file)
    submitted = {d.path for d in second.decisions if d.action == "submit"}
    assert submitted == set(expected.values())
    for decision in second.decisions:
        content = contents[decision.path]
        sha256 = _sha(content.encode())
        assert decision.sha256 == sha256
        if content in held_contents:
            assert decision.reason == f"already in the store (sha256 {sha256})"
        elif decision.path not in submitted:
            first_path = expected[content]
            assert decision.action == "skip"
            assert (
                decision.reason == f"same bytes as {first_path}, which is taken (sha256 {sha256})"
            )
    third = poll_once(listing, second.seen, held, hash_file)
    assert {d.action for d in third.decisions} <= {"skip"}


def _sf_watch(root: Path, *, ticks: int) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if key != "SPECTRAFIT_PROJECT"}
    args = [
        sys.executable,
        "-m",
        "spectrafit",
        "watch",
        "--project",
        str(root),
        "--folder",
        "incoming",
        "--pattern",
        "*.csv",
        "--options",
        OPTIONS.model_dump_json(),
        "--model",
        MODEL.model_dump_json(),
        "--interval",
        "0.05",
        "--ticks",
        str(ticks),
    ]
    return subprocess.run(args, capture_output=True, text=True, check=False, env=env, timeout=300)  # noqa: S603  our own interpreter and module


def test_a_restarted_watcher_refits_nothing_already_in_the_store(root: Path) -> None:
    """Two real ``sf watch`` processes of 3 ticks over 2 files leave exactly 2 stored runs.

    Process 1 submits both files on its poll 2. Process 2 starts from nothing but the project:
    on its poll 2 both files are stable and it decides ``skip`` naming the SHA-256 of the bytes.
    """
    raws = {
        name: _write_csv(root / "incoming", name, seed)
        for name, seed in (("a.csv", 3), ("b.csv", 4))
    }
    first = _sf_watch(root, ticks=3)
    assert first.returncode == 0, first.stderr
    session = open_project(root, policy=PathPolicy.LOCATE)
    assert [entry.status for entry in session.runs.entries()] == ["stored", "stored"]
    second = _sf_watch(root, ticks=3)
    assert second.returncode == 0, second.stderr
    session = open_project(root, policy=PathPolicy.LOCATE)
    assert len(session.runs.entries()) == 2
    assert len([e for e in session.operations.entries() if e.kind == WATCH_TICK_KIND]) == 1
    for name, raw in raws.items():
        assert f"submit {name}: " in first.stdout
        assert f"skip {name}: already in the store (sha256 {_sha(raw)})" in second.stdout
        assert f"submit {name}" not in second.stdout


def test_a_restart_in_process_skips_by_hash_even_if_the_file_was_touched(root: Path) -> None:
    raw = _write_csv(root / "incoming", "a.csv", 3)
    session = open_project(root, policy=PathPolicy.LOCATE)
    calls: list[Path] = []

    def submit(path: Path, sha256: ContentHash) -> SubmitOutcome:
        del sha256
        calls.append(path)
        return SubmitOutcome(results=("sha256:" + "1" * 64,))

    watch_loop(session, "incoming", submit, ticks=2, sleep=_no_sleep)
    (root / "incoming" / "a.csv").write_bytes(raw)
    os.utime(root / "incoming" / "a.csv", ns=(1, 2))
    again = watch_loop(session, "incoming", submit, ticks=3, sleep=_no_sleep)
    assert len(calls) == 1
    assert [d.action for report in again for d in report.decisions] == ["wait", "skip", "skip"]


def test_the_pattern_and_the_folder_stay_inside_the_project(root: Path, tmp_path: Path) -> None:
    session = open_project(root, policy=PathPolicy.LOCATE)
    for pattern in ("../*.csv", "a/b", "", "..", "x\\y"):
        with pytest.raises(WatchError, match="no folder part"):
            watch_loop(session, "incoming", _no_submit, pattern=pattern, ticks=1, sleep=_no_sleep)
    (tmp_path / "outside").mkdir()
    (root / "link").symlink_to(tmp_path / "outside")
    for folder in ("..", "../outside", "/etc", "link", "missing", "a//b", "a\\b", ""):
        with pytest.raises(PathOutsideProjectError):
            watch_loop(session, folder, _no_submit, ticks=1, sleep=_no_sleep)
    (root / "plain.txt").write_text("x")
    with pytest.raises(PathOutsideProjectError, match="not a folder"):
        watch_loop(session, "plain.txt", _no_submit, ticks=1, sleep=_no_sleep)
    assert watch_loop(session, ".", _no_submit, ticks=1, sleep=_no_sleep)


def test_the_loop_waits_between_polls_only_and_refuses_bad_numbers(root: Path) -> None:
    session = open_project(root, policy=PathPolicy.LOCATE)
    waits: list[float] = []
    assert len(watch_loop(session, "incoming", _no_submit, ticks=1, sleep=waits.append)) == 1
    assert waits == []
    assert watch_loop(session, "incoming", _no_submit, ticks=0, sleep=waits.append) == ()
    for interval, ticks in ((0.0, 1), (-1.0, 1), (1.0, -1)):
        with pytest.raises(WatchError):
            watch_loop(session, "incoming", _no_submit, interval=interval, ticks=ticks)


def test_list_folder_takes_regular_files_that_match_and_no_folder_or_link(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.csv").write_bytes(b"abc")
    (tmp_path / "b.txt").write_bytes(b"x")
    (tmp_path / "dir.csv").mkdir()
    (tmp_path / "link.csv").symlink_to(tmp_path / "a.csv")
    listed = list_folder(tmp_path, "*.csv")
    assert [(f.path, f.size) for f in listed] == [("a.csv", 3)]
    assert listed[0].mtime_ns == (tmp_path / "a.csv").stat().st_mtime_ns


def test_a_watch_tick_is_a_record_that_undo_and_commit_never_take() -> None:
    assert WATCH_TICK_KIND in RECORD_KINDS
    with pytest.raises(WatchError):
        WatchTick(folder="incoming", files=(_tick_file(),)).run()
    with pytest.raises(ValueError, match="at least 1"):
        WatchTick(folder="incoming", files=())


def _tick_file() -> WatchedFile:
    return WatchedFile(path="a.csv", sha256="sha256:" + "a" * 64)


def test_undo_skips_a_watch_tick_and_finds_the_command_before_it(root: Path) -> None:
    _write_csv(root / "incoming", "a.csv", 1)
    session = open_project(root, policy=PathPolicy.LOCATE)
    session.operations.append(
        origin="human",
        step=WatchTick(
            folder="incoming", files=(WatchedFile(path="a.csv", sha256="sha256:" + "a" * 64),)
        ),
    )
    assert newest_in_effect(session.operations.entries()) is None


def test_the_view_step_is_a_view_with_the_names_the_doors_generate() -> None:
    assert (WatchPollOnce.unit, WatchPollOnce.kind, WatchPollOnce.effect) == (
        "project",
        "watch_poll_once",
        "view",
    )
    assert WatchPollOnce.view_only
    with pytest.raises(ValueError, match="no folder part"):
        WatchPollOnce(folder="incoming", pattern="../x")
    with pytest.raises(ValueError, match="greater than or equal to 2"):
        WatchPollOnce(folder="incoming", stable_polls=1)


def test_the_view_step_needs_a_bound_project() -> None:
    with pytest.raises(ProjectBindingError, match="bound project"):
        WatchPollOnce(folder="incoming").run(None)


def test_the_view_step_polls_the_folder_without_writing(root: Path) -> None:
    raw = _write_csv(root / "incoming", "a.csv", 1)
    (root / "incoming" / "skip.txt").write_text("x")
    session = open_project(root, policy=PathPolicy.LOCATE)
    before = session.operations.path.exists()
    step = WatchPollOnce(folder="incoming", pattern="*.csv")
    first = step.run(session.fetch)
    assert [(d.path, d.action) for d in first.decisions] == [("a.csv", "wait")]
    second = WatchPollOnce(folder="incoming", pattern="*.csv", previous=first.seen).run(
        session.fetch
    )
    assert second.decisions[0].action == "submit"
    assert second.decisions[0].sha256 == _sha(raw)
    assert session.operations.path.exists() == before
    assert session.runs.entries() == ()


def test_a_submit_that_stores_no_run_is_a_failure_and_its_hash_is_not_held(root: Path) -> None:
    _write_csv(root / "incoming", "a.csv", 1)
    session = open_project(root, policy=PathPolicy.LOCATE)
    reports = watch_loop(session, "incoming", _no_submit, ticks=3, sleep=_no_sleep)
    assert [f.reason for f in reports[1].failed] == ["it stored no run"]
    assert session.operations.entries() == ()
    assert held_hashes(session) == frozenset()


def test_a_stable_file_that_cannot_be_hashed_is_skipped_hashed_again_and_others_are_taken() -> None:
    """A stable file never keeps `wait`; an unreadable one is a `skip` with a reason.

    It keeps no decision, so the next poll hashes it again and submits it once it is readable.
    """
    readable = {"a": False}

    def hash_file(path: str) -> ContentHash:
        if path == "a" and not readable["a"]:
            raise PermissionError(13, "Permission denied", path)
        return "sha256:" + path * 64

    first = poll_once([_file("a"), _file("b")], (), set(), hash_file)
    second = poll_once([_file("a"), _file("b")], first.seen, set(), hash_file)
    assert [(d.path, d.action) for d in second.decisions] == [("a", "skip"), ("b", "submit")]
    assert second.decisions[0].reason == "the file cannot be read now (Permission denied)"
    assert second.decisions[0].sha256 is None
    assert second.seen[0].decided is None
    third = poll_once([_file("a"), _file("b")], second.seen, set(), hash_file)
    assert [d.action for d in third.decisions] == ["skip", "skip"]
    readable["a"] = True
    fourth = poll_once([_file("a"), _file("b")], third.seen, set(), hash_file)
    assert [d.action for d in fourth.decisions] == ["submit", "skip"]
    without_reason = poll_once(
        [_file("c")],
        [Seen(path="c", size=10, mtime_ns=5, stable=1)],
        set(),
        _raise_os_error,
    )
    assert without_reason.decisions[0].reason == "the file cannot be read now (no reason given)"


def _raise_os_error(path: str) -> ContentHash:
    raise OSError(path)


def test_a_recursive_pattern_never_lists_a_subfolder(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.csv").write_bytes(b"x")
    (tmp_path / "top.csv").write_bytes(b"x")
    assert list_folder(tmp_path, "**") == list_folder(tmp_path, "*")
    assert [f.path for f in list_folder(tmp_path, "**")] == ["top.csv"]
    assert [f.path for f in list_folder(tmp_path, "*.CSV")] == []


def test_a_file_replaced_after_the_poll_hashed_it_is_refused_and_recorded_nowhere(
    root: Path,
) -> None:
    _write_csv(root / "incoming", "a.csv", 1)
    session = open_project(root, policy=PathPolicy.LOCATE)
    real = submit_with(session, OPTIONS, MODEL)

    def swap_then_submit(path: Path, sha256: ContentHash) -> SubmitOutcome:
        _write_csv(root / "incoming", "a.csv", 2)
        return real(path, sha256)

    reports = watch_loop(session, "incoming", swap_then_submit, ticks=2, sleep=_no_sleep)
    assert [f.path for f in reports[1].failed] == ["a.csv"]
    assert "changed after the poll decided on it" in reports[1].failed[0].reason
    assert session.runs.entries() == ()
    assert [e for e in session.operations.entries() if e.kind == WATCH_TICK_KIND] == []


def _write_two_signals(root: Path) -> None:
    x = np.linspace(7100.0, 7120.0, 201)
    peak = 5.0 * np.exp(-0.5 * ((x - 7110.0) / 1.2) ** 2) + 0.3
    noise = np.random.default_rng(5).normal(0.0, 0.05, x.size)
    rows = (
        f"{e:.3f},{a:.6f},{b:.6f}" for e, a, b in zip(x, peak + noise, peak - noise, strict=True)
    )
    (root / "incoming" / "t.csv").write_text("\n".join(["E,A,B", *rows]) + "\n", encoding="utf-8")


def _fail_fits(monkeypatch: pytest.MonkeyPatch, failing: frozenset[int]) -> list[str]:
    """Make the fits with these 0-based call numbers fail; the others run for real.

    Args:
        monkeypatch (pytest.MonkeyPatch): Patches the facade's `fit`.
        failing (frozenset[int]): The calls that raise.

    Returns:
        list[str]: The sources asked for, filled as the fits are called.
    """
    real_fit = facade.fit
    asked: list[str] = []

    def fit(
        *, source: SourceRef, model: FitModel, project: ProjectSession, start_check: bool
    ) -> FitResult:
        call = len(asked)
        asked.append(source)
        if call in failing:
            problem = f"fit {call} does not converge"
            raise SpectraFitError(problem, "change the model")
        return real_fit(source=source, model=model, project=project, start_check=start_check)

    monkeypatch.setattr(facade, "fit", fit)
    return asked


@pytest.mark.parametrize(("failing", "signal"), [(0, "A"), (1, "B")])
def test_a_signal_that_fails_is_shown_like_a_failed_file_and_the_other_is_stored(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failing: int,
    signal: str,
) -> None:
    """`sf watch` names the file, the signal and the reason on standard error, once."""
    _write_two_signals(root)
    asked = _fail_fits(monkeypatch, frozenset({failing}))
    code = main(
        [
            "watch",
            *("--project", str(root)),
            *("--folder", "incoming"),
            *("--options", OPTIONS.model_dump_json()),
            *("--model", MODEL.model_dump_json()),
            *("--interval", "0.01"),
            *("--ticks", "3"),
        ]
    )
    shown = capsys.readouterr()
    assert code == 0
    assert len(asked) == 2
    reason = f"fit {failing} does not converge. Next step: change the model."
    assert [line for line in shown.err.splitlines() if line.startswith("failed ")] == [
        f"failed t.csv, signal {signal}: {reason}"
    ]
    session = open_project(root, policy=PathPolicy.LOCATE)
    assert [e.status for e in session.runs.entries()] == ["stored"]


def test_a_file_whose_every_signal_fails_is_one_failed_file_that_names_each_signal(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_two_signals(root)
    session = open_project(root, policy=PathPolicy.LOCATE)
    _fail_fits(monkeypatch, frozenset({0, 1}))
    reports = watch_loop(
        session, "incoming", submit_with(session, OPTIONS, MODEL), ticks=2, sleep=_no_sleep
    )
    step = "does not converge. Next step: change the model."
    reason = f"signal A: fit 0 {step}; signal B: fit 1 {step}"
    assert [(f.path, f.reason) for f in reports[1].failed] == [("t.csv", reason)]
    assert reports[1].failed_signals == ()
    assert reports[1].submitted == ()
    assert held_hashes(session) == frozenset()


def test_a_signal_without_a_header_label_is_named_by_its_number(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_two_signals(root)
    path = root / "incoming" / "t.csv"
    path.write_text(path.read_text(encoding="utf-8").split("\n", 1)[1], encoding="utf-8")
    session = open_project(root, policy=PathPolicy.LOCATE)
    _fail_fits(monkeypatch, frozenset({1}))
    options = OPTIONS.model_copy(update={"table": TableFormat(delimiter=",", header_rows=0)})
    reports = watch_loop(
        session, "incoming", submit_with(session, options, MODEL), ticks=2, sleep=_no_sleep
    )
    assert [(f.path, f.signal) for f in reports[1].failed_signals] == [("t.csv", "2")]
    assert len(reports[1].submitted[0].results) == 1


def test_equal_bytes_in_one_poll_are_submitted_once(root: Path) -> None:
    """Of three files that become stable together, the two with equal bytes make one run."""
    raw = _write_csv(root / "incoming", "a.csv", 1)
    (root / "incoming" / "b.csv").write_bytes(raw)
    _write_csv(root / "incoming", "c.csv", 2)
    session = open_project(root, policy=PathPolicy.LOCATE)
    reports = _run_with_sleep(session, [], ticks=3)
    assert [(d.path, d.action) for d in reports[1].decisions] == [
        ("a.csv", "submit"),
        ("b.csv", "skip"),
        ("c.csv", "submit"),
    ]
    twin = reports[1].decisions[1]
    assert twin.reason == f"same bytes as a.csv, which is taken (sha256 {_sha(raw)})"
    assert twin.sha256 == _sha(raw)
    assert reports[2].decisions[1] == twin
    assert [e.status for e in session.runs.entries()] == ["stored", "stored"]


def test_a_file_settled_earlier_keeps_its_reason_when_a_new_file_has_its_bytes() -> None:
    """``b`` was taken two polls before ``a``, with equal bytes, becomes stable."""
    hashed = _hash_by_table({"a": "c", "b": "c"})
    first = poll_once([_file("b")], (), set(), hashed)
    second = poll_once([_file("b")], first.seen, set(), hashed)
    third = poll_once([_file("a"), _file("b")], second.seen, set(), hashed)
    fourth = poll_once([_file("a"), _file("b")], third.seen, set(), hashed)
    assert [(d.path, d.action) for d in fourth.decisions] == [("a", "submit"), ("b", "skip")]
    assert fourth.decisions[1] == third.decisions[1]
    assert fourth.decisions[1].reason.startswith("already submitted by this watcher")


def test_a_twin_of_a_file_whose_submit_failed_is_tried_itself_and_each_path_only_once(
    root: Path,
) -> None:
    """A failure may belong to the path (it changed or vanished), so its twin is not given up.

    ``a`` fails, then its twin ``b`` is submitted on the next poll and fails, then ``c``, which
    is stored; afterwards no poll submits anything.
    """
    for name in ("a.csv", "b.csv", "c.csv"):
        _write_csv(root / "incoming", name, 1)
    session = open_project(root, policy=PathPolicy.LOCATE)
    calls: list[str] = []
    problem = "gone"

    def submit(path: Path, sha256: ContentHash) -> SubmitOutcome:
        del sha256
        calls.append(path.name)
        if path.name != "c.csv":
            raise SpectraFitError(problem, "look")
        return SubmitOutcome(results=("sha256:" + "1" * 64,))

    reports = watch_loop(session, "incoming", submit, ticks=7, sleep=_no_sleep)
    assert calls == ["a.csv", "b.csv", "c.csv"]
    assert [[f.path for f in r.failed] for r in reports[1:4]] == [["a.csv"], ["b.csv"], []]
    assert [[f.path for f in r.submitted] for r in reports[1:5]] == [[], [], ["c.csv"], []]
    assert [d.action for d in reports[-1].decisions] == ["skip"] * 3


def test_a_failure_leaves_an_unrelated_file_and_an_earlier_failure_alone(root: Path) -> None:
    """Only a twin decided in the same poll is tried again, so two equal files never alternate."""
    raw = _write_csv(root / "incoming", "a.csv", 1)
    (root / "incoming" / "b.csv").write_bytes(raw)
    _write_csv(root / "incoming", "c.csv", 2)
    session = open_project(root, policy=PathPolicy.LOCATE)
    calls: list[str] = []
    problem = "no"

    def submit(path: Path, sha256: ContentHash) -> SubmitOutcome:
        del sha256
        calls.append(path.name)
        if path.name == "c.csv":
            return SubmitOutcome(results=("sha256:" + "1" * 64,))
        raise SpectraFitError(problem, "look")

    watch_loop(session, "incoming", submit, ticks=8, sleep=_no_sleep)
    assert calls == ["a.csv", "c.csv", "b.csv"]


def test_a_tick_between_commands_hides_neither_from_undo_nor_from_the_methods_facts(
    root: Path,
) -> None:
    _write_csv(root / "incoming", "a.csv", 1)
    session = open_project(root, policy=PathPolicy.LOCATE)
    facade.read(path=ProjectPath.model_validate("incoming/a.csv"), options=OPTIONS, project=session)
    session.operations.append(
        origin="human", step=WatchTick(folder="incoming", files=(_tick_file(),))
    )
    entries = session.operations.entries()
    assert [e.kind for e in entries] == ["read", WATCH_TICK_KIND]
    assert newest_in_effect(entries) == 1
    assert [(c.kind, c.commits) for c in methods_facts(session).committed_steps] == [("read", 1)]


def _write_far_peak(folder: Path) -> None:
    """Write a peak at 7101.5 eV, far from the model's start at 7109.5 eV, so the fit diverges."""
    x = np.linspace(7100.0, 7120.0, 201)
    y = 5.0 * np.exp(-0.5 * ((x - 7101.5) / 0.2) ** 2) + 0.3
    y = y + np.random.default_rng(1).normal(0.0, 0.05, x.size)
    lines = ["energy,intensity", *(f"{a:.3f},{b:.6f}" for a, b in zip(x, y, strict=True))]
    (folder / "far.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _watch_args(root: Path, ticks: int) -> list[str]:
    return [
        "watch",
        *("--project", str(root)),
        *("--folder", "incoming"),
        *("--options", OPTIONS.model_dump_json()),
        *("--model", MODEL.model_dump_json()),
        *("--interval", "0.01"),
        *("--ticks", str(ticks)),
    ]


def test_a_stored_fit_with_warnings_is_shown_on_standard_error_and_in_the_tick_report(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A diverged fit is stored as `sf fit` and `sf commit` store it, and its warnings are shown.

    The oracle is `FitResult.shown_warnings` of `sf.fit` on the same stored signal: every
    warning it lists appears once on standard error, led by the file and the signal.
    """
    _write_far_peak(root / "incoming")
    session = open_project(root, policy=PathPolicy.LOCATE)
    read = facade.read(
        path=ProjectPath.model_validate("incoming/far.csv"), options=OPTIONS, project=session
    )
    oracle = facade.fit(source=read.content_ids[0], model=MODEL, project=session)
    assert not oracle.outcome.success
    expected = [
        f"warning far.csv, signal intensity: {w.kind}: {w.message}" for w in oracle.shown_warnings
    ]
    assert any("engine_not_converged" in line for line in expected)
    code = main(_watch_args(root, 3))
    shown = capsys.readouterr()
    assert code == 0
    assert [line for line in shown.err.splitlines() if line.startswith("warning ")] == expected
    session = open_project(root, policy=PathPolicy.LOCATE)
    assert [e.status for e in session.runs.entries()] == ["stored"]


def test_a_tick_report_names_each_warning_of_a_stored_signal(root: Path) -> None:
    _write_far_peak(root / "incoming")
    session = open_project(root, policy=PathPolicy.LOCATE)
    reports = watch_loop(
        session, "incoming", submit_with(session, OPTIONS, MODEL), ticks=2, sleep=_no_sleep
    )
    warned = reports[1].warned_signals
    assert warned
    assert {(w.path, w.signal) for w in warned} == {("far.csv", "intensity")}
    assert warned[0].kind == "engine_not_converged"
    assert all(w.message for w in warned)
    assert [f.path for f in reports[1].submitted] == ["far.csv"]
    assert reports[0].warned_signals == ()


def test_an_interrupted_tick_still_records_the_files_it_stored_and_a_restart_skips_them(
    root: Path,
) -> None:
    """Ctrl-C after 2 of 4 files: the tick names the 2, and a restart submits only the other 2."""
    raws = {f"f{i}.csv": _write_csv(root / "incoming", f"f{i}.csv", i) for i in range(4)}
    session = open_project(root, policy=PathPolicy.LOCATE)
    calls: list[str] = []

    def submit(path: Path, sha256: ContentHash) -> SubmitOutcome:
        del sha256
        if len(calls) == 2:
            raise KeyboardInterrupt
        calls.append(path.name)
        return SubmitOutcome(results=("sha256:" + str(len(calls)) * 64,))

    with pytest.raises(KeyboardInterrupt):
        watch_loop(session, "incoming", submit, ticks=3, sleep=_no_sleep)
    ticks = [e for e in session.operations.entries() if e.kind == WATCH_TICK_KIND]
    assert len(ticks) == 1
    tick = WatchTick.model_validate_json(ticks[0].parameters_json)
    assert [(f.path, f.sha256) for f in tick.files] == [
        ("f0.csv", _sha(raws["f0.csv"])),
        ("f1.csv", _sha(raws["f1.csv"])),
    ]
    restarted: list[str] = []

    def submit_again(path: Path, sha256: ContentHash) -> SubmitOutcome:
        del sha256
        restarted.append(path.name)
        return SubmitOutcome(results=("sha256:" + "9" * 64,))

    watch_loop(session, "incoming", submit_again, ticks=3, sleep=_no_sleep)
    assert restarted == ["f2.csv", "f3.csv"]


def test_a_file_fitted_and_committed_by_hand_is_skipped_as_already_in_the_store(
    root: Path,
) -> None:
    """The store, not only the watch ticks, says which files are held."""
    raw = _write_csv(root / "incoming", "a.csv", 3)
    session = open_project(root, policy=PathPolicy.LOCATE)
    read = facade.read(
        path=ProjectPath.model_validate("incoming/a.csv"), options=OPTIONS, project=session
    )
    fitted = facade.fit(source=read.content_ids[0], model=MODEL, project=session)
    assert fitted.result_id is not None
    facade.commit(target=fitted.result_id, project=session)
    assert held_hashes(session) == frozenset({_sha(raw)})
    reports = _run_with_sleep(session, [], ticks=3)
    assert reports[1].decisions[0].action == "skip"
    assert reports[1].decisions[0].reason == f"already in the store (sha256 {_sha(raw)})"
    assert len(session.runs.entries()) == 1


def test_a_file_read_but_never_fitted_is_not_held(root: Path) -> None:
    _write_csv(root / "incoming", "a.csv", 3)
    session = open_project(root, policy=PathPolicy.LOCATE)
    facade.read(path=ProjectPath.model_validate("incoming/a.csv"), options=OPTIONS, project=session)
    assert held_hashes(session) == frozenset()


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="root reads a file of mode 000, and Windows has no such modes",
)
def test_a_stable_file_that_cannot_be_read_is_skipped_with_a_reason_and_taken_once_readable(
    root: Path,
) -> None:
    """An unchanged file never keeps `wait`; once readable it is submitted."""
    path = root / "incoming" / "a.csv"
    raw = _write_csv(root / "incoming", "a.csv", 1)
    path.chmod(0)
    session = open_project(root, policy=PathPolicy.LOCATE)
    calls: list[str] = []

    def submit(file: Path, sha256: ContentHash) -> SubmitOutcome:
        del sha256
        calls.append(file.name)
        return SubmitOutcome(results=("sha256:" + "1" * 64,))

    try:
        reports = watch_loop(session, "incoming", submit, ticks=4, sleep=_no_sleep)
        assert [d.action for r in reports for d in r.decisions] == ["wait", "skip", "skip", "skip"]
        for report in reports[1:]:
            assert report.decisions[0].reason.startswith("the file cannot be read now")
        assert calls == []
    finally:
        path.chmod(0o644)
    again = watch_loop(session, "incoming", submit, ticks=2, sleep=_no_sleep)
    assert [d.action for r in again for d in r.decisions] == ["wait", "submit"]
    assert again[1].decisions[0].sha256 == _sha(raw)
    assert calls == ["a.csv"]


def _code_names(function: FunctionType) -> set[str]:
    """Collect every global, builtin and attribute name a function's code and inner code name.

    Returns:
        set[str]: The names, of the function and of each nested function or lambda in it.
    """
    names: set[str] = set()
    codes = [function.__code__]
    while codes:
        code = codes.pop()
        names.update(code.co_names)
        codes.extend(const for const in code.co_consts if isinstance(const, type(code)))
    return names


@pytest.mark.structural
def test_poll_once_and_its_helpers_name_no_module_clock_file_or_logger() -> None:
    """Purity by reading the code: no name of the poll leads to `os`, `time`, files or logging.

    Every module-level name that `poll_once` and the helpers it calls use must be one of the
    models, the error, the minimum or another helper of the poll; the builtins they use must be
    pure ones. A call of ``time.monotonic()`` or ``os.open`` anywhere in them fails here.
    """
    from spectrafit.project import watch as module  # noqa: PLC0415  the module's own globals

    helpers = {"_decide", "_hashed", "_again", "_taken", "_submitted_once", "_unreadable"}
    allowed_globals = {
        *helpers,
        "Decision",
        "Seen",
        "PollResult",
        "WatchError",
        "MIN_STABLE_POLLS",
        "ContentHash",
    }
    pure_builtins = {"sorted", "len", "min", "OSError", "isinstance", "str", "tuple", "dict"}
    functions = [module.poll_once, *(getattr(module, name) for name in helpers)]
    module_names = set(vars(module))
    builtin_names = set(dir(__import__("builtins")))
    for function in functions:
        names = _code_names(function)
        assert names & module_names <= allowed_globals, function.__qualname__
        assert names & builtin_names - module_names <= pure_builtins | {"path", "format"}, (
            function.__qualname__
        )


@pytest.mark.parametrize("interval", [math.nan, math.inf, -math.inf])
def test_an_interval_that_is_not_finite_is_refused(root: Path, interval: float) -> None:
    session = open_project(root, policy=PathPolicy.LOCATE)
    with pytest.raises(WatchError, match="interval must be positive"):
        watch_loop(session, "incoming", _no_submit, interval=interval, ticks=2)


def test_a_watched_folder_that_vanishes_is_a_watch_error(root: Path) -> None:
    session = open_project(root, policy=PathPolicy.LOCATE)

    def remove_folder(seconds: float) -> None:
        del seconds
        (root / "incoming").rmdir()

    with pytest.raises(WatchError, match="cannot be listed"):
        watch_loop(session, "incoming", _no_submit, ticks=2, sleep=remove_folder)


def test_a_file_from_before_1970_and_a_name_that_is_not_utf8_stop_no_other_file(
    tmp_path: Path,
) -> None:
    (tmp_path / "old.csv").write_bytes(b"x")
    os.utime(tmp_path / "old.csv", ns=(-5_000_000_000, -5_000_000_000))
    (tmp_path / "good.csv").write_bytes(b"y")
    os.close(os.open(os.fsencode(tmp_path) + b"/bad\xff.csv", os.O_CREAT | os.O_WRONLY, 0o644))
    listed = list_folder(tmp_path, "*.csv")
    assert [(f.path, f.mtime_ns) for f in listed] == [
        ("good.csv", (tmp_path / "good.csv").stat().st_mtime_ns),
        ("old.csv", -5_000_000_000),
    ]
    first = poll_once(listed, (), set(), _hash_by_table({"good.csv": "a", "old.csv": "b"}))
    second = poll_once(listed, first.seen, set(), _hash_by_table({"good.csv": "a", "old.csv": "b"}))
    assert _actions(second.decisions) == ["submit", "submit"]


def test_a_run_that_is_not_stored_or_whose_object_is_missing_holds_no_file(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Only a stored run counts, and a stored run the store cannot give is logged, not fatal."""
    session = open_project(root, policy=PathPolicy.LOCATE)
    missing = "sha256:" + "e" * 64
    session.runs.append(
        RunEntry(run_id=new_run_id(), status="broken_lineage", reason="seed", content_id=missing)
    )
    assert held_hashes(session) == frozenset()
    assert caplog.records == []
    session.runs.append(RunEntry(run_id=new_run_id(), status="stored", content_id=missing))
    known: dict[ContentHash, frozenset[ContentHash]] = {}
    with caplog.at_level("WARNING", logger="spectrafit.project.watch"):
        assert held_hashes(session, known) == frozenset()
    assert known == {missing: frozenset()}
    assert [r.getMessage().split(":")[0] for r in caplog.records] == ["watch"]
    assert f"the lineage of {missing} cannot be read" in caplog.records[0].getMessage()


def test_a_damaged_tick_in_the_log_stops_the_watch_and_names_the_operation(root: Path) -> None:
    """The files of a tick that cannot be read are unknown, so nothing is fitted again."""
    _write_csv(root / "incoming", "a.csv", 1)
    session = open_project(root, policy=PathPolicy.LOCATE)
    session.operations.append(
        origin="human", step=WatchTick(folder="incoming", files=(_tick_file(),))
    )
    log = session.operations.path
    log.write_text(log.read_text(encoding="utf-8").replace('\\"files\\"', '\\"fles\\"'), "utf-8")
    (entry,) = session.operations.entries()
    with pytest.raises(WatchError, match=rf"operation {entry.operation_id} of the log"):
        watch_loop(
            session, "incoming", submit_with(session, OPTIONS, MODEL), ticks=2, sleep=_no_sleep
        )
    assert session.runs.entries() == ()


@pytest.mark.parametrize("flag", ["--options", "--model"])
@pytest.mark.parametrize("text", ["{", '{"nothing": 1}'])
def test_a_bad_option_of_the_watch_command_is_a_usage_error(
    root: Path, capsys: pytest.CaptureFixture[str], flag: str, text: str
) -> None:
    """As for a generated command: the usage exit code, no traceback."""
    args = _watch_args(root, 1)
    args[args.index(flag) + 1] = text
    code = main(args)
    assert code == codes.USAGE
    shown = capsys.readouterr().err
    assert "Traceback" not in shown
    assert ("nothing" if "nothing" in text else flag) in shown


def test_a_session_with_a_watched_folder_exports_and_names_what_it_leaves_out(root: Path) -> None:
    _write_csv(root / "incoming", "a.csv", 1)
    session = open_project(root, policy=PathPolicy.LOCATE)
    watch_loop(session, "incoming", submit_with(session, OPTIONS, MODEL), ticks=2, sleep=_no_sleep)
    entries = session.operations.entries()
    assert [entry.kind for entry in entries] == ["read", "fit", "commit", WATCH_TICK_KIND]
    script = session_script(entries)
    for command in ("sf read read", "sf fit fit", "sf project commit"):
        assert script.count(f"\n{command} ") == 1
    assert f"# operation {entries[-1].operation_id} (watch_tick) is left out" in script


def _write_blank_table(folder: Path, name: str) -> bytes:
    """Write a headerless table of three columns in blanks: a delay matrix to a second reader.

    Returns:
        bytes: The file's bytes.
    """
    x = np.linspace(7100.0, 7120.0, 201)
    y = 5.0 * np.exp(-0.5 * ((x - 7110.0) / 1.2) ** 2) + 0.3
    rows = (f"{a:.3f} {b:.6f} {b + 0.1:.6f}" for a, b in zip(x, y, strict=True))
    raw = ("\n".join(rows) + "\n").encode()
    (folder / name).write_bytes(raw)
    return raw


def _watch_ticks(root: Path, options: ColumnsOptions) -> tuple[TickReport, ...]:
    """Run the watch loop over ``incoming`` until its file was submitted.

    Returns:
        tuple[TickReport, ...]: One report per tick.
    """
    session = open_project(root, policy=PathPolicy.LOCATE)
    return watch_loop(
        session,
        "incoming",
        submit_with(session, options, MODEL),
        interval=INTERVAL,
        ticks=3,
        sleep=_no_sleep,
    )


@pytest.mark.parametrize("given", [False, True], ids=["detected", "table-given"])
def test_the_watch_shows_the_warning_of_a_table_that_could_be_another_format(
    root: Path, *, given: bool
) -> None:
    """`sf watch` reads like `sf read`: a detected table that fits a matrix reader warns."""
    _write_blank_table(root / "incoming", "t.dat")
    table = TableFormat(delimiter="whitespace") if given else TableFormat()
    reports = _watch_ticks(root, ColumnsOptions(table=table, axis_unit="eV", value_unit="a.u."))
    warned = [w for report in reports for w in report.warned_signals]
    ambiguity = [w for w in warned if w.kind == "could_be_another_format"]
    assert [len(report.submitted) for report in reports] == [0, 1, 0]
    if given:
        assert ambiguity == []
    else:
        (warning,) = ambiguity
        assert (warning.path, warning.signal) == ("t.dat", "t.dat")
        assert "skultrafast" in warning.message
        assert 'file_type="columns" confirms the table' in warning.message


def test_the_watch_reports_the_warning_of_a_file_whose_fits_all_fail(root: Path) -> None:
    """A file that stores no run still tells that it could have been read as another format.

    The warning is reported as a failure named after the file, because a failed file has no
    warnings of its own in the tick report.
    """
    (root / "incoming" / "t.dat").write_bytes(b"7100.0 0.01 0.02\n7101.0 0.02 0.03\n")
    reports = _watch_ticks(root, ColumnsOptions(axis_unit="eV", value_unit="a.u."))
    (failed,) = [f for report in reports for f in report.failed]
    assert failed.path == "t.dat"
    assert "t.dat: could_be_another_format: " in failed.reason.replace("signal ", "")
    assert "skultrafast" in failed.reason


def test_dot_files_are_not_listed_so_they_are_never_hashed(tmp_path: Path) -> None:
    for name in (".env", ".hidden.csv", "a.csv"):
        (tmp_path / name).write_bytes(b"x")
    assert [file.path for file in list_folder(tmp_path, "*")] == ["a.csv"]
    assert [file.path for file in list_folder(tmp_path, ".*")] == []


def test_the_watch_hashes_up_to_the_largest_cap_a_table_reader_accepts() -> None:
    assert MAX_WATCHED_BYTES == MAX_TABLE_BYTES_CEILING


@pytest.mark.parametrize("size", [0, 7, 8])
def test_a_file_within_the_size_limit_is_hashed(tmp_path: Path, size: int) -> None:
    (tmp_path / "a.csv").write_bytes(b"x" * size)
    expected = "sha256:" + hashlib.sha256(b"x" * size).hexdigest()
    assert sha256_of_file(tmp_path / "a.csv", limit=8) == expected


def test_a_file_over_the_size_limit_is_not_hashed(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_bytes(b"x" * 9)
    with pytest.raises(OSError, match="larger than 8 bytes"):
        sha256_of_file(tmp_path / "a.csv", limit=8)


def test_a_link_put_in_place_after_the_listing_is_not_followed(tmp_path: Path) -> None:
    (tmp_path / "secret").write_bytes(b"not listed")
    (tmp_path / "a.csv").symlink_to(tmp_path / "secret")
    with pytest.raises(OSError, match="symbolic link"):
        sha256_of_file(tmp_path / "a.csv")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on this system")
def test_a_named_pipe_put_in_place_after_the_listing_does_not_block(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "a.csv")
    with pytest.raises(OSError, match="not a regular file"):
        sha256_of_file(tmp_path / "a.csv")


def test_a_file_that_grows_past_the_limit_is_not_hashed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.csv").write_bytes(b"x" * 9)
    real = os.fstat

    def before_it_grew(descriptor: int) -> os.stat_result:
        facts = list(real(descriptor))
        facts[stat.ST_SIZE] = 1
        return os.stat_result(facts)

    monkeypatch.setattr(os, "fstat", before_it_grew)
    with pytest.raises(OSError, match="larger than 8 bytes"):
        sha256_of_file(tmp_path / "a.csv", limit=8)


def test_a_snapshot_file_swapped_for_a_link_is_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "other").write_bytes(b"elsewhere")
    link = tmp_path / "snapshot.json"
    link.symlink_to(tmp_path / "other")
    facts = (tmp_path / "other").stat()
    # an earlier look saw a regular file; the link came after it
    monkeypatch.setattr(Path, "lstat", lambda _self: facts)
    assert _file_bytes(link) is None


def test_a_linked_snapshot_file_is_not_read_where_an_open_cannot_refuse_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "other").write_bytes(b"elsewhere")
    (tmp_path / "snapshot.json").symlink_to(tmp_path / "other")
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    assert _file_bytes(tmp_path / "snapshot.json") is None
