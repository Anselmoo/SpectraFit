"""What a user who takes a wrong turn with ``sf`` is told, and where the next line leads."""

import json
import os
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Final

import numpy as np
import pytest
import typer

from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.cli._commands import MAX_OPTION_FILE_BYTES
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    qualified,
)
from spectrafit.project.session import PROJECT_ENV, init_project
from spectrafit.reading.columns import ColumnsOptions, TableFormat

PEAK: Final = GaussianPeak(
    id="p",
    amplitude=ParameterSpec(value=4.0),
    center=ParameterSpec(value=0.0),
    sigma=ParameterSpec(value=1.0, min=0.05),
)
STRAY: Final = GaussianPeak(
    id="stray",
    amplitude=ParameterSpec(value=0.1),
    center=ParameterSpec(value=3.0, vary=False),
    sigma=ParameterSpec(value=0.4, vary=False),
)
BACKGROUND: Final = ConstantBackground(id="bg", c=ParameterSpec(value=0.0))
MODEL: Final = FitModel(components=(PEAK, BACKGROUND))
OPTIONS: Final = ColumnsOptions(
    axis_unit="eV", value_unit="a.u.", table=TableFormat(delimiter=",", header_rows=1)
)
NOT_SIGNIFICANT: Final = "its amplitude is within about two sigma of zero"


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


def _csv(path: Path, label: str, seed: int, *, stray: float = 0.0) -> None:
    x = np.linspace(-5.0, 5.0, 101)
    y = 4.0 * np.exp(-0.5 * x**2) + stray * np.exp(-0.5 * ((x - 3.0) / 0.4) ** 2) + 0.3
    y = y + np.random.default_rng(seed).normal(0.0, 0.05, x.size)
    lines = [f"energy,{label}", *(f"{a:.3f},{b:.6f}" for a, b in zip(x, y, strict=True))]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    folder = tmp_path / "my project"
    folder.mkdir()
    init_project(folder)
    _csv(folder / "one.csv", "scan1", 3, stray=2.0)
    _csv(folder / "two.csv", "scan2", 4)
    (folder / "incoming").mkdir()
    return folder


def _cli(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = run_cli(app, list(args))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _read(capsys: pytest.CaptureFixture[str], root: Path, name: str) -> str:
    """Read one file into the project.

    Returns:
        str: The content id of its signal.
    """
    args = ("read", "read", "--project", str(root), "--path", name)
    args = (*args, "--options", OPTIONS.model_dump_json(), "--yes", "--json")
    code, out, err = _cli(capsys, *args)
    assert code == codes.OK, err
    (signal,) = json.loads(out)["planned"]["documents"]
    return str(signal)


def _command(command: str, root: Path, value: str) -> list[str]:
    """Give the command line whose one JSON option under test is ``value``.

    Returns:
        list[str]: The arguments.
    """
    if command == "read":
        args = ["read", "read", "--project", str(root), "--path", "one.csv"]
        return [*args, "--options", value, "--yes"]
    options = value if command == "watch-options" else OPTIONS.model_dump_json()
    model = value if command == "watch-model" else MODEL.model_dump_json()
    args = ["watch", "--project", str(root), "--folder", "incoming", "--ticks", "1"]
    return [*args, "--options", options, "--model", model]


FLAGS: Final = {"read": "--options", "watch-options": "--options", "watch-model": "--model"}


@pytest.mark.parametrize("command", FLAGS)
@pytest.mark.parametrize(
    ("name", "exists"),
    [("my options", True), ("absent.json", False), ("ABSENT.JSON", False)],
    ids=["existing", "json-name", "upper-case"],
)
def test_a_file_name_without_its_at_sign_is_answered_with_the_option_as_written(  # noqa: PLR0913, PLR0917  fixtures and the two tables
    root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    name: str,
    exists: bool,  # noqa: FBT001  a parametrised case
) -> None:
    monkeypatch.chdir(root)
    if exists:
        (root / name).write_text("CONTENT-OF-THE-FILE", encoding="utf-8")
    code, out, err = _cli(capsys, *_command(command, root, name))
    assert (code, out) == (codes.USAGE, "")
    assert f"{FLAGS[command]} {shlex.quote('@' + name)}" in err
    assert "file name" in err
    assert "quotes" not in err
    assert "CONTENT" not in err


@pytest.mark.parametrize("text", ["set1", "a" * 5000 + ".json"], ids=["word", "too-long-a-name"])
def test_a_text_that_names_no_file_is_not_called_a_file_name(
    root: Path, capsys: pytest.CaptureFixture[str], text: str
) -> None:
    code, _, err = _cli(capsys, *_command("read", root, text))
    assert code == codes.USAGE
    assert "file name" not in err
    assert "its quotes" in err


@pytest.mark.parametrize("command", ["watch-options", "watch-model"])
@pytest.mark.parametrize(
    ("name", "code", "words"),
    [
        ("absent.json", codes.NOT_FOUND, "cannot be read"),
        (".", codes.DATA, "is not a regular file"),
        ("large.json", codes.DATA, "is larger than"),
    ],
    ids=["missing", "folder", "too-large"],
)
def test_watch_refuses_an_option_file_as_the_other_commands_do(  # noqa: PLR0913, PLR0917  fixtures and the table
    root: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
    name: str,
    code: int,
    words: str,
) -> None:
    with (root / "large.json").open("wb") as stream:
        stream.truncate(MAX_OPTION_FILE_BYTES + 1)
    found, out, err = _cli(capsys, *_command(command, root, f"@{root / name}"))
    assert (found, out) == (code, "")
    assert words in err
    assert FLAGS[command] in err


def test_watch_reads_options_and_model_from_files(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "options.json").write_text(OPTIONS.model_dump_json(), encoding="utf-8")
    (root / "model.json").write_text(MODEL.model_dump_json(), encoding="utf-8")
    _csv(root / "incoming" / "new.csv", "arrived", 5)
    args = ["watch", "--project", str(root), "--folder", "incoming", "--ticks", "2"]
    args += ["--interval", "0.01", "--options", f"@{root / 'options.json'}"]
    code, _, err = _cli(capsys, *args, "--model", f"@{root / 'model.json'}")
    assert (code, err) == (codes.OK, "")
    code, out, err = _cli(capsys, "show", "result", "--project", str(root))
    assert code == codes.OK, err
    assert "arrived" in out


def test_a_joint_fit_names_the_component_and_spectrum_that_are_not_significant(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sources = [_read(capsys, root, name) for name in ("one.csv", "two.csv")]
    model = FitModel(components=(PEAK, STRAY, BACKGROUND))
    args = ["fit", "joint", "--project", str(root), "--sources", json.dumps(sources)]
    args += [
        "--model",
        model.model_dump_json(),
        "--shared",
        json.dumps([qualified(PEAK, "sigma")]),
        "--yes",
    ]
    code, out, err = _cli(capsys, *args)
    assert code == codes.OK, err
    (line,) = [line for line in out.splitlines() if NOT_SIGNIFICANT in line]
    named = "not significant here: stray in s{} ('scan2' from two.csv)"
    assert line.endswith((named.format(0), named.format(1))), line
    assert "scan1" not in line


def test_a_stored_joint_fit_is_shown_with_a_shared_component_named_for_all_spectra(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _csv(root / "three.csv", "scan3", 6)
    sources = [_read(capsys, root, name) for name in ("two.csv", "three.csv")]
    model = FitModel(components=(PEAK, STRAY, BACKGROUND))
    shared = [qualified(PEAK, "sigma"), qualified(STRAY, "amplitude")]
    args = ["fit", "joint", "--project", str(root), "--sources", json.dumps(sources)]
    args += ["--model", model.model_dump_json(), "--shared", json.dumps(shared), "--yes"]
    code, out, err = _cli(capsys, *args, "--json")
    assert code == codes.OK, err
    target = json.loads(out)["result_id"]
    args = ["project", "commit", "--project", str(root), "--target", target, "--yes"]
    code, out, err = _cli(capsys, *args)
    assert code == codes.OK, err
    assert f"next: sf show result --project {shlex.quote(str(root))}" in out.splitlines()
    assert "write-report" not in out  # there is no report of a joint fit
    code, shown, err = _cli(capsys, "show", "result", "--project", str(root))
    assert code == codes.OK, err
    (line,) = [line for line in shown.splitlines() if NOT_SIGNIFICANT in line]
    assert line.endswith("not significant here: stray in all spectra"), line


def _stored_fit(capsys: pytest.CaptureFixture[str], root: Path) -> str:
    _read(capsys, root, "one.csv")
    args = ["fit", "fit", "--project", str(root), "--source", "scan1"]
    code, out, err = _cli(capsys, *args, "--model", MODEL.model_dump_json(), "--yes", "--json")
    assert code == codes.OK, err
    result = FitResult.model_validate_json(out)
    assert result.result_id is not None
    return result.result_id


@pytest.mark.parametrize("bound", ["option", "environment"])
def test_after_the_commit_of_a_fit_the_next_line_shows_that_result(
    root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    bound: str,
) -> None:
    target = _stored_fit(capsys, root)
    project: list[str] = ["--project", str(root)] if bound == "option" else []
    if bound == "environment":
        monkeypatch.setenv(PROJECT_ENV, str(root))
    code, out, err = _cli(capsys, "project", "commit", *project, "--target", target, "--yes")
    assert code == codes.OK, err
    assert "sf fit fit" not in out
    assert "sha256:" not in out
    (line,) = [line for line in out.splitlines() if line.startswith("next: ")]
    typed = shlex.split(line.removeprefix("next: "))
    assert typed == ["sf", "show", "result", *project]
    code, shown, err = _cli(capsys, *typed[1:])
    assert code == codes.OK, err
    assert "'scan1' from one.csv" in shown
    (line,) = [line for line in out.splitlines() if line.startswith("or: ")]
    typed = shlex.split(line.removeprefix("or: "))
    assert typed == ["sf", "report", "write-report", *project]
    code, _, err = _cli(capsys, *typed[1:], "--yes")
    assert code == codes.OK, err
    assert (root / "report" / "report.html").is_file()


@pytest.mark.parametrize("fit_before", [False, True], ids=["empty", "after-a-stored-fit"])
def test_after_the_commit_of_a_prepared_signal_the_next_line_stays(
    root: Path,
    capsys: pytest.CaptureFixture[str],
    fit_before: bool,  # noqa: FBT001  a parametrised case
) -> None:
    if fit_before:
        target = _stored_fit(capsys, root)
        args = ["project", "commit", "--project", str(root), "--target", target, "--yes"]
        assert _cli(capsys, *args)[0] == codes.OK
    source = _read(capsys, root, "one.csv")
    method = '{"method": "moving_average", "window": 5}'
    args = ["prepare", "smooth", "--project", str(root), "--source", source, "--method", method]
    code, out, err = _cli(capsys, *args, "--yes", "--json")
    assert code == codes.OK, err
    target = json.loads(out)["content_id"]
    args = ["project", "commit", "--project", str(root), "--target", target, "--yes"]
    code, out, err = _cli(capsys, *args)
    assert code == codes.OK, err
    assert "next: sf fit fit --source scan1 --model" in out


def test_an_argument_arrives_as_it_was_typed_on_windows_too(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Typer replaces patterns, home folders and variables there, also in quotes."""
    monkeypatch.setattr("typer.core.os", SimpleNamespace(name="nt", environ=os.environ))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PLANTED", "value of the variable")
    for name in ("one.csv", "two.csv"):
        (tmp_path / name).touch()
    typed = ["*.csv", "[ot]*.csv", "~", "sample $PLANTED"]
    monkeypatch.setattr(sys, "argv", ["sf", *typed])
    small, arrived = typer.Typer(), list[str]()

    @small.command()
    def words(given: list[str]) -> None:
        arrived.extend(given)

    assert run_cli(small) == codes.OK
    assert arrived == typed
