"""A watched file whose axis looks like the wrong column waits: unread, unfitted and told once."""

import json
import re
import shlex
from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np
import pytest

from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.cli import watch as watch_door
from spectrafit.cli.watch import submit_with
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
)
from spectrafit.project import watch
from spectrafit.project.session import (
    PROJECT_ENV,
    STATE_FOLDER,
    ProjectSession,
    init_project,
    open_project,
)
from spectrafit.project.watch import (
    FileObservation,
    TickReport,
    WatchPollOnce,
    list_folder,
    watch_loop,
)
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.steps.paths import PathPolicy

KIND: Final = "axis_may_be_wrong_column"
AS_IT_STANDS: Final = ColumnsOptions(
    axis_unit="eV", value_unit="a.u.", table=TableFormat(delimiter=",", header_rows=1)
)
CORRECTED: Final = AS_IT_STANDS.model_copy(update={"axis_index": 1})
MODEL: Final = FitModel(
    components=(
        GaussianPeak(
            id="p",
            amplitude=ParameterSpec(value=2.0),
            center=ParameterSpec(value=5.0),
            sigma=ParameterSpec(value=0.7, min=0.05),
        ),
        ConstantBackground(id="bg", c=ParameterSpec(value=1.0)),
    )
)
LEVEL: Final = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=1.0)),))


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    folder = tmp_path / "my project"
    (folder / "incoming").mkdir(parents=True)
    init_project(folder)
    return folder


def _write(root: Path, name: str, *, swapped: bool, seed: int = 1, second: bool = False) -> None:
    x = np.linspace(0.0, 10.0, 81)
    noise = np.random.default_rng(seed).normal(0.0, 0.02, x.size)
    y = 1.0 + 2.0 * np.exp(-0.5 * ((x - 5.0) / 0.5) ** 2) + noise
    columns = [("intensity", y), ("energy", x)] if swapped else [("energy", x), ("intensity", y)]
    columns += [("reference", y[::-1])] if second else []
    lines = [",".join(name for name, _ in columns)]
    lines += [
        ",".join(f"{v:.6f}" for v in row) for row in zip(*(c for _, c in columns), strict=True)
    ]
    (root / "incoming" / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _args(root: Path, options: ColumnsOptions, *, ticks: int = 4) -> list[str]:
    args = ["watch", "--project", str(root), "--folder", "incoming", "--interval", "0.01"]
    args += ["--options", options.model_dump_json()]
    return [*args, "--model", MODEL.model_dump_json(), "--ticks", str(ticks)]


def _cli(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = run_cli(app, list(args))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _state(root: Path) -> dict[str, bytes]:
    """Read every file below the state folder.

    Returns:
        dict[str, bytes]: The bytes by relative path.
    """
    folder = root / STATE_FOLDER
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def _session(root: Path) -> ProjectSession:
    return open_project(root, policy=PathPolicy.LOCATE)


def _stored(root: Path) -> int:
    return len(_session(root).runs.entries())


def test_a_file_that_waits_is_told_once_and_leaves_no_trace_in_the_project(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(root, "a.csv", swapped=True)
    before = _state(root)
    code, out, err = _cli(capsys, *_args(root, AS_IT_STANDS, ticks=6))
    assert _state(root) == before
    assert err.count(KIND) == 1
    assert "column 1 ('intensity')" in err
    assert "axis_index 1" in err
    assert "submit a.csv" not in out
    assert out.count("a.csv") == 1, "only the first sight of the file"
    assert err.splitlines()[-1].startswith("waiting at the end: a.csv")
    assert code == codes.DATA


def test_the_same_options_wait_again_with_the_same_words(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(root, "a.csv", swapped=True)
    first = _cli(capsys, *_args(root, AS_IT_STANDS))
    assert _cli(capsys, *_args(root, AS_IT_STANDS)) == first
    assert KIND in first[2]


def test_corrected_options_take_the_unchanged_file(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(root, "a.csv", swapped=True)
    assert _cli(capsys, *_args(root, AS_IT_STANDS))[0] == codes.DATA
    assert _stored(root) == 0
    code, out, err = _cli(capsys, *_args(root, CORRECTED))
    assert (code, err) == (codes.OK, "")
    assert "submit a.csv" in out
    assert _stored(root) == 1
    code, shown, err = _cli(capsys, "show", "result", "--project", str(root))
    assert code == codes.OK, err
    assert "'intensity' from incoming/a.csv" in shown


def test_a_file_that_waits_stops_no_other_file(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(root, "a.csv", swapped=True)
    _write(root, "b.csv", swapped=False, seed=2)
    _write(root, "c.csv", swapped=True, seed=3)
    code, out, err = _cli(capsys, *_args(root, AS_IT_STANDS))
    assert code == codes.DATA
    assert "submit b.csv" in out
    assert _stored(root) == 1
    assert err.count(KIND) == 2
    assert err.splitlines()[-1].startswith("waiting at the end: a.csv, c.csv")


def test_a_folder_without_such_a_file_ends_as_before(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(root, "b.csv", swapped=False)
    code, _, err = _cli(capsys, *_args(root, AS_IT_STANDS))
    assert (code, err) == (codes.OK, "")


def test_a_file_that_failed_keeps_its_exit_code_and_does_not_count_as_waiting(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "incoming" / "a.csv").write_text("energy,intensity\nx,y\n", encoding="utf-8")
    code, _, err = _cli(capsys, *_args(root, AS_IT_STANDS))
    assert code == codes.OK
    assert "failed a.csv" in err
    assert "waiting" not in err


def _loop(
    root: Path,
    options: ColumnsOptions,
    ticks: int,
    between: Callable[[int], None] = lambda _: None,
) -> tuple[TickReport, ...]:
    """Run the watch in this process.

    Args:
        root (Path): The project.
        options (ColumnsOptions): How the files are read.
        ticks (int): Polls to make.
        between (Callable[[int], None]): Called before each poll but the first, with its number.

    Returns:
        tuple[TickReport, ...]: One report per tick.
    """
    session = _session(root)
    calls = iter(range(1, ticks))
    return watch_loop(
        session,
        "incoming",
        submit_with(session, options, MODEL),
        ticks=ticks,
        sleep=lambda _: between(next(calls)),
    )


def test_a_file_with_several_signals_waits_as_a_whole(root: Path) -> None:
    _write(root, "a.csv", swapped=True, second=True)
    before = _state(root)
    (told,) = [w for report in _loop(root, AS_IT_STANDS, 5) for w in report.waiting]
    assert (told.path, told.labels) == ("a.csv", ("energy", "reference"))
    assert _state(root) == before


def test_a_file_that_waits_is_told_again_when_it_changed_and_taken_when_it_is_right(
    root: Path,
) -> None:
    _write(root, "a.csv", swapped=True)

    def replace(tick: int) -> None:
        if tick == 3:
            _write(root, "a.csv", swapped=True, seed=22)
        if tick == 6:
            (root / "incoming" / "a.csv").unlink()
            _write(root, "a.csv", swapped=False, seed=333, second=True)

    reports = _loop(root, AS_IT_STANDS, 9, replace)
    assert [at for at, report in enumerate(reports) if report.waiting] == [1, 4]
    assert [at for at, report in enumerate(reports) if report.submitted] == [7]
    assert reports[-1].still_waiting == ()


def test_equal_files_that_wait_are_each_told_once(root: Path) -> None:
    for name in ("a.csv", "b.csv"):
        _write(root, name, swapped=True)
    reports = _loop(root, AS_IT_STANDS, 6)
    assert [w.path for report in reports for w in report.waiting] == ["a.csv", "b.csv"]
    assert reports[-1].still_waiting == ("a.csv", "b.csv")


def test_equal_files_that_change_together_are_each_told_again(root: Path) -> None:
    def write(seed: int) -> None:
        for name in ("a.csv", "b.csv"):
            _write(root, name, swapped=True, seed=seed)

    write(1)
    reports = _loop(root, AS_IT_STANDS, 9, lambda tick: write(22) if tick == 4 else None)
    told = [(at, w.path) for at, report in enumerate(reports) for w in report.waiting]
    assert told == [(1, "a.csv"), (2, "b.csv"), (5, "a.csv"), (6, "b.csv")]
    assert reports[-1].still_waiting == ("a.csv", "b.csv")


def test_a_watch_that_is_interrupted_names_the_files_that_wait(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(root, "a.csv", swapped=True)
    polls: list[str] = []

    def listed(folder: Path, pattern: str) -> tuple[FileObservation, ...]:
        polls.append(pattern)
        if len(polls) == 4:
            raise KeyboardInterrupt
        return list_folder(folder, pattern)

    monkeypatch.setattr(watch, "list_folder", listed)
    code, _, err = _cli(capsys, *_args(root, AS_IT_STANDS, ticks=9))
    assert code not in {codes.OK, codes.DATA}
    assert sum(line.startswith("waiting at the end: a.csv") for line in err.splitlines()) == 1


@pytest.mark.parametrize(
    ("count", "named", "more"), [(1, 1, ""), (10, 10, ""), (11, 10, "and 1 more")]
)
def test_the_last_line_names_ten_files_and_counts_the_others(
    root: Path, capsys: pytest.CaptureFixture[str], count: int, named: int, more: str
) -> None:
    for number in range(count):
        _write(root, f"f{number:02d}.csv", swapped=True, seed=number)
    _, _, err = _cli(capsys, *_args(root, AS_IT_STANDS, ticks=2))
    last = err.splitlines()[-1]
    assert last.count(".csv") == named
    assert more in last
    assert ("more" in last) is bool(more)


@pytest.mark.parametrize("signals", [1, 3, 4])
def test_the_watch_writes_at_most_three_fits_and_says_how_many_signals_there_are(
    root: Path, capsys: pytest.CaptureFixture[str], signals: int
) -> None:
    x = np.linspace(0.0, 10.0, 41)
    y = np.sin(x)
    header = ",".join(["value", *(f"s{n}" for n in range(signals))])
    rows = [",".join([f"{b:.5f}", *([f"{a:.5f}"] * signals)]) for a, b in zip(x, y, strict=True)]
    (root / "incoming" / "a.csv").write_text("\n".join([header, *rows, ""]), encoding="utf-8")
    _, _, err = _cli(capsys, *_args(root, AS_IT_STANDS, ticks=2))
    fits = [args for args in _typed(err) if args[0] == "fit"]
    assert [args[args.index("--source") + 1] for args in fits] == ["s0", "s1", "s2"][:signals]
    assert (f"The file has {signals} signals" in err) is (signals > 3)


def test_a_file_a_person_fitted_meanwhile_no_longer_waits(root: Path) -> None:
    _write(root, "a.csv", swapped=True)

    def fit_by_hand(tick: int) -> None:
        if tick == 3:
            _loop(root, CORRECTED, 2)

    reports = _loop(root, AS_IT_STANDS, 5, fit_by_hand)
    assert [report.still_waiting for report in reports] == [(), ("a.csv",), ("a.csv",), (), ()]
    assert reports[-1].decisions[0].reason.startswith("already in the store")


def test_a_file_replaced_between_the_poll_and_the_look_stores_nothing(
    root: Path,
) -> None:
    """The bytes that were looked at are those the poll decided on, or nothing is read in."""
    _write(root, "a.csv", swapped=False)
    before = _state(root)
    real = watch_door.submit_with(_session(root), AS_IT_STANDS, MODEL)

    def swap(path: Path, sha256: str) -> watch_door.SubmitOutcome:
        _write(root, "a.csv", swapped=False, seed=9)
        return real(path, sha256)

    reports = watch_loop(_session(root), "incoming", swap, ticks=2, sleep=lambda _: None)
    assert "changed after the poll decided on it" in reports[1].failed[0].reason
    assert _state(root) == before


def _typed(err: str) -> list[list[str]]:
    """Take the commands the watch names.

    Returns:
        list[list[str]]: The arguments after ``sf`` of each, as a shell splits them.
    """
    return [shlex.split(line)[1:] for line in err.splitlines() if re.match(r"\s+sf ", line)]


@pytest.mark.parametrize("bound", ["option", "environment"])
def test_the_commands_the_watch_names_fit_the_file_as_it_stands(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, bound: str
) -> None:
    """A true loop beside a column that only rises: a person reads and fits it with these lines."""
    _write(root, "it's a.csv", swapped=True)
    files = {"options.json": AS_IT_STANDS, "model.json": LEVEL}
    for name, value in files.items():
        (root / name).write_text(value.model_dump_json(), encoding="utf-8")
    monkeypatch.chdir(root)
    args = ["watch", "--folder", "incoming", "--interval", "0.01", "--ticks", "2"]
    args += ["--options", "@options.json", "--model", "@model.json"]
    if bound == "option":
        args += ["--project", "."]
    else:
        monkeypatch.setenv(PROJECT_ENV, str(root))
    code, _, err = _cli(capsys, *args)
    assert code == codes.DATA
    read, fit = _typed(err)
    assert (read[:2], fit[:2]) == (["read", "read"], ["fit", "fit"])
    assert ("--project" in read, "--project" in fit) == (bound == "option",) * 2
    assert "--yes" not in [*read, *fit], "a person confirms"
    code, _, err = _cli(capsys, *read, "--yes")
    assert code == codes.OK, err
    code, out, err = _cli(capsys, *fit, "--yes", "--json")
    assert code == codes.OK, err
    target = json.loads(out)["result_id"]
    code, _, err = _cli(capsys, "project", "commit", "--project", ".", "--target", target, "--yes")
    assert code == codes.OK, err
    code, out, err = _cli(capsys, *args)
    assert (code, err) == (codes.OK, "")
    assert "already in the store" in out


def test_a_name_that_another_file_has_too_is_replaced_by_the_id_as_the_watch_says(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Files of one folder often share the names of their columns."""
    _write(root, "good.csv", swapped=False)
    _write(root, "odd.csv", swapped=True, seed=1)
    header = (root / "incoming" / "good.csv").read_text(encoding="utf-8").split("\n", 1)[0]
    odd = root / "incoming" / "odd.csv"
    rows = odd.read_text(encoding="utf-8").split("\n", 1)[1]
    odd.write_text(f"{header}\n{rows}", encoding="utf-8")
    code, _, err = _cli(capsys, *_args(root, AS_IT_STANDS))
    assert code == codes.DATA
    assert "give the id in place of the name" in err
    read, fit = _typed(err)
    code, out, err = _cli(capsys, *read, "--yes", "--json")
    assert code == codes.OK, err
    (signal,) = json.loads(out)["planned"]["signals"]
    assert _cli(capsys, *fit, "--yes")[0] == codes.DATA, "the name alone is not enough here"
    fit[fit.index("--source") + 1] = signal["content_id"]
    code, _, err = _cli(capsys, *fit, "--yes")
    assert code == codes.OK, err


def test_without_a_header_the_watch_says_where_the_name_for_the_fit_is(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(root, "a.csv", swapped=True)
    path = root / "incoming" / "a.csv"
    path.write_text(path.read_text(encoding="utf-8").split("\n", 1)[1], encoding="utf-8")
    plain = AS_IT_STANDS.model_copy(update={"table": TableFormat(delimiter=",")})
    code, _, err = _cli(capsys, *_args(root, plain))
    assert code == codes.DATA
    read, fit = _typed(err)
    assert fit[fit.index("--source") + 1] == "SIGNAL_ID"
    assert "SIGNAL_ID is the content_id that the read shows with --json" in err
    code, out, err = _cli(capsys, *read, "--yes", "--json")
    assert code == codes.OK, err
    (signal,) = json.loads(out)["planned"]["signals"]
    fit[fit.index("SIGNAL_ID")] = signal["content_id"]
    assert _cli(capsys, *fit, "--yes")[0] == codes.OK


def test_the_poll_of_an_agent_calls_such_a_file_ready_since_it_reads_no_file(root: Path) -> None:
    _write(root, "a.csv", swapped=True)
    session = _session(root)
    step = WatchPollOnce(folder="incoming")
    first = step.run(session.fetch)
    (decision,) = step.model_copy(update={"previous": first.seen}).run(session.fetch).decisions
    assert decision.action == "submit"
