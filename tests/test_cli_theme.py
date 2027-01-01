"""The terminal colours of the CLI: three roles, contrast-safe, none off a terminal.

Every role must clear 3:1 against black, since the colours are made for a dark terminal. Only the
status word of the summary line and an error line are painted. A stream that is not a terminal,
``NO_COLOR`` (set, even empty) and ``TERM=dumb`` give the text back byte for byte; a terminal
gets 24-bit colour when ``COLORTERM`` says so and the 16-colour code otherwise. The ``--json``
output is never painted.
"""

import io
import json
from typing import ClassVar, Final, get_args, override

import pytest
from pydantic import BaseModel, ConfigDict

from spectrafit._design_tokens import DANGER, SUCCESS, WARNING
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import _theme, build_cli, run_cli
from spectrafit.cli._theme import THEME, Role, colour_enabled, paint
from spectrafit.report import _style as report_style
from spectrafit.show.palette import contrast_ratio
from spectrafit.steps import Door, FetchDocument, Step, Unit

ESC: Final = "\x1b"
RESET: Final = "\x1b[0m"
MIN_CONTRAST: Final = 3.0


class _Tty(io.StringIO):
    """A text stream that claims to be a terminal."""

    @override
    def isatty(self) -> bool:
        return True


class _ClosedTty(io.StringIO):
    """A text stream whose ``isatty`` raises, as a closed file does."""

    @override
    def isatty(self) -> bool:
        message = "I/O operation on closed file"
        raise ValueError(message)


class _Seen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str


class _Plant(Step):
    unit: ClassVar[Unit] = "model"
    kind: ClassVar[str] = "planted_theme"
    summary: ClassVar[str] = "Echo the label."
    output_model: ClassVar[type[BaseModel]] = _Seen

    label: str

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Seen:
        return _Seen(label=self.label)


@pytest.fixture(autouse=True)
def plain_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test with no colour variable set, whatever the developer's shell has."""
    for name in ("NO_COLOR", "TERM", "COLORTERM"):
        monkeypatch.delenv(name, raising=False)


def _colour(role: Role) -> _theme.TerminalColour:
    return next(colour for colour in THEME if colour.role == role)


def test_the_theme_has_exactly_one_colour_per_role() -> None:
    assert sorted(colour.role for colour in THEME) == sorted(get_args(Role.__value__))


@pytest.mark.parametrize("colour", THEME, ids=lambda colour: colour.role)
def test_every_role_clears_three_to_one_on_black(colour: _theme.TerminalColour) -> None:
    assert contrast_ratio(colour.hex, "#000000") >= MIN_CONTRAST


@pytest.mark.parametrize("colour", THEME, ids=lambda colour: colour.role)
def test_a_role_names_its_design_system_source_and_a_plain_hex(
    colour: _theme.TerminalColour,
) -> None:
    assert colour.source
    assert len(colour.hex) == 7
    assert colour.hex.startswith("#")
    assert int(colour.hex[1:], 16) >= 0


def test_the_roles_are_the_dark_values_of_the_one_token_source() -> None:
    assert {colour.role: colour.hex for colour in THEME} == {
        "success": SUCCESS.dark,
        "warning": WARNING.dark,
        "danger": DANGER.dark,
    }
    assert _colour("warning").hex == report_style.WARNING.value("dark")


def test_the_roles_have_the_values_of_the_design() -> None:
    assert {colour.role: (colour.hex, colour.basic) for colour in THEME} == {
        "success": ("#30d158", 32),
        "warning": ("#cda76b", 33),
        "danger": ("#ff453a", 31),
    }


def test_a_stream_that_is_not_a_terminal_gets_the_text_back() -> None:
    stream = io.StringIO()
    assert colour_enabled(stream) is False
    assert paint("done", "success", stream) == "done"


@pytest.mark.parametrize("value", ["1", "", "0"])
def test_no_color_set_to_anything_disables_colour(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("NO_COLOR", value)
    stream = _Tty()
    assert colour_enabled(stream) is False
    assert paint("done", "success", stream) == "done"


def test_a_dumb_terminal_gets_the_text_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERM", "dumb")
    stream = _Tty()
    assert colour_enabled(stream) is False
    assert paint("done", "success", stream) == "done"


def test_a_stream_whose_isatty_raises_is_not_a_terminal() -> None:
    assert colour_enabled(_ClosedTty()) is False


def test_another_terminal_type_keeps_colour_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    assert colour_enabled(_Tty()) is True


@pytest.mark.parametrize("value", ["truecolor", "24bit"])
def test_a_true_colour_terminal_gets_the_24_bit_sequence(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("COLORTERM", value)
    assert paint("x", "success", _Tty()) == f"{ESC}[38;2;48;209;88mx{RESET}"


@pytest.mark.parametrize(
    ("role", "code"),
    [("success", 32), ("warning", 33), ("danger", 31)],
)
def test_a_16_colour_terminal_gets_the_basic_code(role: Role, code: int) -> None:
    assert paint("x", role, _Tty()) == f"{ESC}[{code}mx{RESET}"


def test_an_unknown_colour_depth_falls_back_to_the_basic_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COLORTERM", "yes")
    assert paint("x", "danger", _Tty()) == f"{ESC}[31mx{RESET}"


def _run_planted(stream: io.StringIO, monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    monkeypatch.setattr("sys.stdout", stream)
    return run_cli(build_cli([_Plant]), ["model", "planted-theme", "--label", "x", *args])


def test_the_porcelain_line_off_a_terminal_has_no_escape_and_is_unchanged(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = run_cli(build_cli([_Plant]), ["model", "planted-theme", "--label", "x"])
    captured = capsys.readouterr()
    assert code == codes.OK
    assert captured.err == ""
    assert captured.out == (
        "model planted-theme: dry run (_Seen), nothing was stored; add --json for the output\n"
    )


def test_on_a_terminal_only_the_status_word_of_the_porcelain_line_is_painted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _Tty()
    assert _run_planted(stream, monkeypatch) == codes.OK
    assert stream.getvalue() == (
        f"model planted-theme: {ESC}[33mdry run{RESET} (_Seen), nothing was stored"
        "; add --json for the output\n"
    )


def test_the_porcelain_line_with_no_color_is_the_plain_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    stream = _Tty()
    assert _run_planted(stream, monkeypatch) == codes.OK
    assert stream.getvalue() == (
        "model planted-theme: dry run (_Seen), nothing was stored; add --json for the output\n"
    )


def test_json_output_is_never_painted(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = _Tty()
    assert _run_planted(stream, monkeypatch, "--json") == codes.OK
    assert ESC not in stream.getvalue()
    assert json.loads(stream.getvalue()) == {"label": "x"}


def test_an_error_line_on_a_terminal_is_painted_danger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _Tty()
    monkeypatch.setattr("sys.stderr", stream)
    code = run_cli(build_cli([_Plant]), ["model", "no-such-command"])
    assert code == codes.USAGE
    assert stream.getvalue() == (
        f"{ESC}[31mUsage error: No such command 'no-such-command'.{RESET}\n"
    )


def test_an_error_line_off_a_terminal_is_plain(capsys: pytest.CaptureFixture[str]) -> None:
    code = run_cli(build_cli([_Plant]), ["model", "no-such-command"])
    assert code == codes.USAGE
    assert capsys.readouterr().err == "Usage error: No such command 'no-such-command'.\n"


def test_each_output_is_painted_only_where_it_is_a_terminal_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pipe beside a terminal stays plain, and the terminal keeps its colour."""
    piped, terminal = io.StringIO(), _Tty()
    monkeypatch.setattr("sys.stderr", terminal)
    assert _run_planted(piped, monkeypatch) == codes.OK
    assert run_cli(build_cli([_Plant]), ["model", "no-such-command"]) == codes.USAGE
    assert "dry run" in piped.getvalue()
    assert ESC not in piped.getvalue()
    assert terminal.getvalue().startswith(f"{ESC}[31mUsage error: ")
    piped_error = io.StringIO()
    monkeypatch.setattr("sys.stderr", piped_error)
    shown = _Tty()
    assert _run_planted(shown, monkeypatch) == codes.OK
    assert run_cli(build_cli([_Plant]), ["model", "no-such-command"]) == codes.USAGE
    assert ESC in shown.getvalue()
    assert piped_error.getvalue().startswith("Usage error: ")
    assert ESC not in piped_error.getvalue()


def test_the_help_of_a_group_without_a_command_is_not_painted_as_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _Tty()
    monkeypatch.setattr("sys.stderr", stream)
    run_cli(build_cli([_Plant]), ["model"])
    assert "planted-theme" in stream.getvalue()
    assert ESC not in stream.getvalue()
