"""No text of a file, a user or an agent can steer the terminal `sf` prints on.

A unit, a label, a file name or a message can hold escape sequences, line breaks and direction
marks. Sent to a terminal they clear the screen, set its title or fake a line of a result. Every
command is run here with such a text in its result, in its error and in its arguments.
"""

import ast
import io
import json
import logging
import os
import subprocess
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Final, override

import pytest

import spectrafit
from spectrafit.cli import _adapter, app, main, run_cli
from spectrafit.cli._manifest import MANIFEST
from spectrafit.errors import (
    SpectraFitError,
    terminal_line,
    terminal_text,
    terminal_traceback,
    warnings_on_stderr,
)
from spectrafit.fitting import _worker
from spectrafit.mcp import _adapter as mcp_adapter
from spectrafit.mcp import _run_worker
from spectrafit.mcp._runs import REQUEST_FILE, RunRequest
from spectrafit.project.session import init_project
from spectrafit.project.settings import SettingsReport
from spectrafit.project.watch import (
    Decision,
    FailedFile,
    FailedSignal,
    TickReport,
    WarnedSignal,
)
from spectrafit.report.synthetic_steps import SYNTHETIC_FOLDER
from spectrafit.schema.strict_json import strict_json
from spectrafit.steps import TextView

HOSTILE: Final = "a\x1b[2J\x1b]0;t\x07\r\nparameters: passed\u202e\x9b2J\x7f\u2028z"
SHOWN: Final = (
    r"a\x1b[2J\x1b]0;t\x07\r\nparameters: passed\u202e\x9b2J\x7f\u2028z"  # one line of plain text
)
ENTRIES: Final = pytest.mark.parametrize("entry", MANIFEST, ids=lambda e: f"{e.unit}-{e.command}")

type Capture = pytest.CaptureFixture[str]


class _Terminal(io.StringIO):
    """A text stream that says it is a terminal."""

    @override
    def isatty(self) -> bool:
        return True


def _steering(text: str) -> list[str]:
    """Return the characters that a terminal acts on, line feeds left out."""
    return [c for c in text if c != "\n" and not c.isprintable()]


def _assert_safe(text: str) -> None:
    assert _steering(text) == []
    assert not any(line.startswith("parameters: passed") for line in text.splitlines())


def _give(monkeypatch: pytest.MonkeyPatch, run: Callable[..., object]) -> None:
    """Let every command skip its step and end as ``run`` does."""
    monkeypatch.setattr(_adapter, "_step_input", lambda *_: None)
    monkeypatch.setattr(_adapter, "_run_guarded", run)


def test_the_planted_text_steers_a_terminal_and_its_shown_form_does_not() -> None:
    assert len(_steering(HOSTILE)) == 8
    assert terminal_line(HOSTILE) == SHOWN
    assert terminal_line(SHOWN) == SHOWN
    assert terminal_line("2.1 \u00b1 0.1 \u00c5\u207b\u00b9 \u2192 M\u00fcller") == (
        "2.1 \u00b1 0.1 \u00c5\u207b\u00b9 \u2192 M\u00fcller"
    )
    assert terminal_text("a\tb\n\x1b") == "a\tb\n\\x1b"


@ENTRIES
def test_a_result_of_any_command_cannot_steer_the_terminal(
    entry: _adapter.CommandEntry, monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    _give(monkeypatch, lambda *_: (SettingsReport(settings=()), None))
    monkeypatch.setattr(_adapter, "_number_lines", lambda _: [f"unit: {HOSTILE}"])
    assert run_cli(app, [entry.unit, entry.command]) == 0
    out, err = capsys.readouterr()
    assert out.splitlines()[1:] == [f"unit: {SHOWN}"]
    assert err == ""


@ENTRIES
@pytest.mark.parametrize("debug", [False, True], ids=["plain", "debug"])
def test_an_error_of_any_command_cannot_steer_the_terminal(
    entry: _adapter.CommandEntry, monkeypatch: pytest.MonkeyPatch, capsys: Capture, *, debug: bool
) -> None:
    def fail(*_: object) -> None:
        raise SpectraFitError(HOSTILE, f"look at {HOSTILE}")

    _give(monkeypatch, fail)
    before = ["--debug"] if debug else []
    assert run_cli(app, [*before, entry.unit, entry.command]) != 0
    out, err = capsys.readouterr()
    assert out == ""
    assert err.splitlines()[-1] == f"{SHOWN}. Next step: look at {SHOWN}."
    assert _steering(err) == []


@ENTRIES
def test_an_argument_of_any_command_cannot_steer_the_terminal(
    entry: _adapter.CommandEntry, capsys: Capture
) -> None:
    given = [[f"--{HOSTILE}"], [HOSTILE], *([option.flag, HOSTILE] for option in entry.options)]
    for arguments in given:
        run_cli(app, [entry.unit, entry.command, *arguments])
        out, err = capsys.readouterr()
        _assert_safe(out)
        _assert_safe(err)


@pytest.mark.parametrize(
    "arguments",
    [
        ["project", "init", HOSTILE],
        ["project", "show", "--project", HOSTILE],
        ["project", "accept-action", HOSTILE],
        ["project", "accept-action", "1", "--project", HOSTILE],
        ["project", "promote-code", HOSTILE, "--to", HOSTILE],
        ["model", "show", HOSTILE],
        ["model", "show", HOSTILE, "--project", HOSTILE],
        ["config", "show", "--set", HOSTILE],
        ["config", "show", "--set", f"fit.{HOSTILE}=1"],
        ["watch", "--folder", HOSTILE, "--project", HOSTILE, "--options", "{}", "--model", "{}"],
        ["mcp", "--project", HOSTILE],
        ["mcp", "--units", HOSTILE],
        [HOSTILE],
        [f"--{HOSTILE}"],
    ],
    ids=lambda a: "-".join("x" if HOSTILE in part else part for part in a),
)
def test_a_command_with_its_own_function_cannot_steer_the_terminal(
    arguments: list[str], capfd: Capture
) -> None:
    assert run_cli(app, arguments) != 0
    out, err = capfd.readouterr()  # the MCP server is a process of its own
    assert err
    _assert_safe(out)
    _assert_safe(err)


def test_an_expression_keeps_the_lines_of_its_error_and_cannot_add_one(capsys: Capture) -> None:
    planted = "a\x1b[2J\r\nparameters: passed"
    assert run_cli(app, ["model", "expression-check", "--expression", planted]) == 65
    message, source, caret, _ = capsys.readouterr().err.splitlines()
    assert message == r"unexpected character '\x1b' at column 2"
    assert source == r"  a\x1b[2J\r\nparameters: passed"
    assert caret == "   ^"


def test_an_expression_outside_ascii_keeps_one_line_for_each_character(capsys: Capture) -> None:
    assert run_cli(app, ["model", "expression-check", "--expression", "a\u202e+\x9b"]) == 65
    err = capsys.readouterr().err
    _assert_safe(err)
    assert [line[:8] for line in err.splitlines()[1:]] == ["- U+202E", "- U+009B"]


@pytest.mark.parametrize("command", [["verify"], ["report", "verify"]], ids=" ".join)
def test_a_file_name_cannot_fake_a_line_of_a_verdict(
    tmp_path: Path, capsys: Capture, command: list[str]
) -> None:
    init_project(tmp_path)
    folder = tmp_path / SYNTHETIC_FOLDER
    folder.mkdir(parents=True)
    passed = "3 generated signals regenerate bit for bit"
    (folder / f"x\x1b[2J\n{passed}.json").write_text("{}", encoding="utf-8")
    assert main([*command, "--project", str(tmp_path)]) == 3
    out = capsys.readouterr().out
    assert _steering(out) == []
    assert out.count(rf"x\x1b[2J\n{passed}") == 2
    assert not any(line.startswith(passed) for line in out.splitlines())


def test_a_folder_name_cannot_steer_the_terminal(tmp_path: Path, capsys: Capture) -> None:
    folder = tmp_path / HOSTILE.replace("/", "")
    folder.mkdir()
    for arguments in (
        ["project", "init", str(folder)],
        ["project", "show", "--project", str(folder)],
    ):
        assert run_cli(app, arguments) == 0
        out, err = capsys.readouterr()
        assert SHOWN in out
        _assert_safe(out)
        assert err == ""


def test_the_lines_of_a_watch_cannot_steer_the_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    tick = TickReport(
        decisions=(Decision(path=HOSTILE, action="wait", reason=HOSTILE),),
        failed=(FailedFile(path=HOSTILE, reason=HOSTILE),),
        failed_signals=(FailedSignal(path=HOSTILE, signal=HOSTILE, reason=HOSTILE),),
        warned_signals=(WarnedSignal(path=HOSTILE, signal=HOSTILE, kind=HOSTILE, message=HOSTILE),),
    )
    monkeypatch.setattr(
        "spectrafit.cli.watch.run_watch",
        lambda *_args, on_tick, **_options: on_tick(tick),
    )
    monkeypatch.setattr(_adapter, "_model_option", lambda *_: None)
    (tmp_path / "in").mkdir()
    assert run_cli(app, ["project", "init", str(tmp_path)]) == 0
    capsys.readouterr()
    options = ["--folder", "in", "--options", "{}", "--model", "{}"]
    assert run_cli(app, ["watch", "--project", str(tmp_path), *options]) == 0
    out, err = capsys.readouterr()
    assert out == f"wait {SHOWN}: {SHOWN}\n"
    assert len(err.splitlines()) == 3
    _assert_safe(err)


def test_the_line_of_a_failed_worker_cannot_steer_the_terminal(
    monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    monkeypatch.setattr(_worker, "main", lambda *_: (65, HOSTILE))
    monkeypatch.setattr(_worker, "stop_on_sigterm", lambda: None)
    assert run_cli(app, ["worker"]) == 65
    assert capsys.readouterr().err == f"{SHOWN}\n"


def test_a_logged_warning_cannot_steer_the_terminal(
    monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    def warn(*_: object) -> tuple[SettingsReport, None]:
        cause = ValueError(HOSTILE)
        logging.getLogger("spectrafit.reading").warning("unit %s", HOSTILE, exc_info=cause)
        return SettingsReport(settings=()), None

    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    _give(monkeypatch, warn)
    entry = MANIFEST[0]
    assert main([entry.unit, entry.command]) == 0
    err = capsys.readouterr().err
    assert err.splitlines()[0] == f"unit {SHOWN}"
    assert "ValueError" in err
    assert _steering(err) == []


def test_a_python_warning_cannot_steer_the_terminal(
    monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    before = warnings.showwarning
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        with warnings_on_stderr():
            warnings.warn(HOSTILE, UserWarning, stacklevel=1)
    assert capsys.readouterr().err == f"UserWarning: {SHOWN}\n"
    assert warnings.showwarning is before


def test_a_message_cannot_begin_a_line_of_a_traceback() -> None:
    def fail() -> None:
        try:
            int("x")
        except ValueError as cause:
            error = ValueError(HOSTILE)
            error.add_note("note\nparameters: passed")
            raise error from cause

    with pytest.raises(ValueError, match="parameters") as caught:
        fail()
    text = terminal_traceback(caught.value)
    _assert_safe(text)
    assert text.count("  | parameters: passed") == 2
    assert "The above exception was the direct cause" in text


class _MuteError(Exception):
    """An exception whose text cannot be made, with a note that is no text."""

    @override
    def __str__(self) -> str:
        raise RuntimeError


def test_a_traceback_is_shown_for_every_kind_of_exception() -> None:
    passed = "parameters: passed"
    mute = _MuteError()
    mute.__notes__ = [3, f"n\n{passed}"]  # ty: ignore[invalid-assignment]  a note that is no text
    source = SyntaxError(f"bad\n{passed}", (f"f\n{passed}.py", 1, 1, f"x\n{passed}"))
    inner = ValueError("ValueError")
    inner.__cause__ = mute
    mute.__cause__ = inner
    for error in (mute, source, inner, ExceptionGroup(f"g\n{passed}", [source, inner]), OSError()):
        text = terminal_traceback(error)
        _assert_safe(text)
        assert type(error).__name__ in text
    assert terminal_traceback(ValueError("\n")) == "ValueError: \n\n"


def test_a_message_cannot_fake_an_indented_result_line_in_a_traceback() -> None:
    faked = "  p.sigma: 1.0 \u00b1 0.1 eV"
    error = ValueError(f"no\nparameters\n{faked}\nTraceback (most recent call last): passed")
    error.add_note(f"{faked}\n    {faked}")
    with pytest.raises(ValueError, match="parameters") as caught:
        raise error
    lines = terminal_traceback(caught.value).splitlines()
    assert lines[0] == "Traceback (most recent call last):"
    assert lines[1].startswith('  File "')
    assert lines[lines.index("ValueError: no") + 1 :] == [
        "  | parameters",
        f"  | {faked}",
        "  | Traceback (most recent call last): passed",
        f"  | {faked}",
        f"  |     {faked}",
    ]


def test_a_background_run_that_stops_cannot_steer_the_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    def fail(*_: object) -> None:
        raise ValueError(HOSTILE)

    monkeypatch.setattr(_run_worker, "step_class", fail)
    request = RunRequest(kind="fit", parameters={}, project=None)
    (tmp_path / REQUEST_FILE).write_text(request.model_dump_json(), encoding="utf-8")
    _run_worker.run_request(tmp_path)
    err = capsys.readouterr().err
    assert "ValueError" in err
    _assert_safe(err)


def test_the_mcp_server_names_a_bad_unit_as_plain_text(capsys: Capture) -> None:
    with pytest.raises(SystemExit):
        mcp_adapter.serve(["--units", HOSTILE])
    _assert_safe(capsys.readouterr().err)


def test_a_document_keeps_its_bytes_in_a_pipe_and_is_safe_on_a_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = f"# {HOSTILE}\n\tx = 1"
    view = TextView(text=document)
    entry = MANIFEST[0]
    _give(monkeypatch, lambda *_: (view, None))
    pipe, terminal = io.StringIO(newline=""), _Terminal(newline="")
    for stream, arguments in ((pipe, []), (terminal, [])):
        monkeypatch.setattr(sys, "stdout", stream)
        assert run_cli(app, [entry.unit, entry.command, *arguments]) == 0
    assert pipe.getvalue() == document + "\n"
    assert terminal.getvalue() == terminal_text(document) + "\n"
    assert set(_steering(terminal.getvalue())) == {"\t"}


def test_json_keeps_its_bytes_in_a_pipe_and_its_meaning_on_a_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = TextView(text=f"{HOSTILE}\U000e0001\u00e9")
    entry = next(entry for entry in MANIFEST if entry.command != "read")
    _give(monkeypatch, lambda *_: (view, None))
    pipe, terminal = io.StringIO(newline=""), _Terminal(newline="")
    for stream in (pipe, terminal):
        monkeypatch.setattr(sys, "stdout", stream)
        assert run_cli(app, [entry.unit, entry.command, "--json"]) == 0
    assert pipe.getvalue() == strict_json(view) + "\n"
    assert _steering(terminal.getvalue()) == []
    assert json.loads(terminal.getvalue()) == json.loads(pipe.getvalue())


WRITERS: Final = {
    "cli/_adapter.py": {"_send", "_tell", "_approve", "_report_error"},
    "fitting/_worker.py": {""},
    "errors.py": {"warnings_on_stderr"},
    "mcp/_adapter.py": {"serve"},
    "mcp/_run_worker.py": {"run_request"},
    "notebook/_notices.py": {""},
    "project/_replay.py": {""},
}
"""The functions that write to a standard stream or attach a handler that does, "" for a module's
own code. Each sends a text made safe above, except two kinds: a replay child writes to the pipe
of its parent, and the handler of the notebook shows fixed words and a count."""

WRITING: Final = (
    "sys.stdout.write",
    "sys.stderr.write",
    "sys.stdout.buffer.write",
    "sys.stderr.buffer.write",
    "sys.__std",
    "traceback.print_",
    "logging.StreamHandler",
    "logging.basicConfig",
)


@pytest.mark.structural
def test_no_other_function_writes_to_a_standard_stream() -> None:
    root = Path(spectrafit.__file__).parent
    found: dict[str, set[str]] = {}
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for top in tree.body:
            for node in ast.walk(top):
                if not isinstance(node, ast.Call):
                    continue
                call = ast.unparse(node.func)
                if call in {"print", "typer.echo", "typer.secho"} or call.startswith(WRITING):
                    name = top.name if isinstance(top, ast.FunctionDef) else ""
                    found.setdefault(path.relative_to(root).as_posix(), set()).add(name)
    assert found == WRITERS


# What reaches a pipe or a file is the same on every system: UTF-8, line ends unchanged.

_TEXT: Final = "\u03bc = 1 \u00b1 0.1, \u00e9\r\nnext\n"
"""A Greek mu, which cp1252 does not have, two characters it writes as one byte, both line ends."""


class _ByteTerminal(io.BytesIO):
    """Bytes that say they are a terminal."""

    @override
    def isatty(self) -> bool:
        return True


def _sent(monkeypatch: pytest.MonkeyPatch, raw: io.BytesIO, encoding: str) -> bytes:
    """Send `_TEXT` through a standard output as Windows has it.

    Returns:
        bytes: What arrived.
    """
    stream = io.TextIOWrapper(raw, encoding=encoding, newline="\r\n")
    with monkeypatch.context() as patched:
        patched.setattr(sys, "stdout", stream)
        stream.write("before ")
        _adapter._send(_TEXT)  # noqa: SLF001  the one place that writes to standard output
    return raw.getvalue()


@pytest.mark.parametrize("encoding", ["cp1252", "ascii", "utf-8"])
def test_a_pipe_gets_utf8_and_unchanged_line_ends(
    monkeypatch: pytest.MonkeyPatch, encoding: str
) -> None:
    assert _sent(monkeypatch, io.BytesIO(), encoding) == b"before " + _TEXT.encode()


def test_a_terminal_without_a_character_shows_its_escape(monkeypatch: pytest.MonkeyPatch) -> None:
    shown = _sent(monkeypatch, _ByteTerminal(), "cp1252").decode("cp1252")
    assert shown.startswith("before \\u03bc = 1 \u00b1 0.1, \u00e9")


def test_the_command_line_writes_utf8_where_the_system_has_cp1252(tmp_path: Path) -> None:
    label = "\u03bc \u00e9 \u00b1"
    target = tmp_path / "out.json"
    run = [sys.executable, "-c", _ECHO, label]
    with target.open("wb") as out:
        subprocess.run(  # noqa: S603  this interpreter, fixed arguments
            run, stdout=out, check=True, env={**os.environ, "PYTHONIOENCODING": "cp1252"}
        )
    assert json.loads(target.read_bytes()) == {"label": label}


def test_the_replay_process_writes_its_error_as_utf8() -> None:
    problem = "the unit \u00e9"
    script = (
        "import runpy, sys, spectrafit.project.replay as replay\n"
        "replay.main = lambda _request: (65, '', sys.argv[1])\n"
        "runpy.run_module('spectrafit.project._replay', run_name='__main__')\n"
    )
    run = subprocess.run(  # noqa: S603  this interpreter, fixed arguments
        [sys.executable, "-c", script, problem],
        input=b"",
        capture_output=True,
        check=False,
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
    )
    assert (run.returncode, run.stderr) == (65, problem.encode())


_ECHO: Final = """\
import json
import sys

from spectrafit.cli import _adapter

_adapter._write_json(json.dumps({"label": sys.argv[1]}, ensure_ascii=False))
"""
