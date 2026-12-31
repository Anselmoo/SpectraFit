"""Pin `tools/ocr_doctor.py`: the check that tesseract and its language data are installed.

The program lookup and the tesseract calls go to fakes, so every verdict is reached without the
real program; `run_tesseract` itself runs the Python interpreter as a stand-in program. The
falsifiers: a missing program, a failed call or a missing language that still exits 0, a header
line counted as a language, a data folder read from a header without quotes, a usage error that
does not exit 2.
"""

import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tools import ocr_doctor
from tools.ocr_doctor import (
    CallResult,
    OcrDoctorReport,
    diagnose,
    main,
    parse_languages,
    render,
    run_tesseract,
)

PATH = "/opt/bin/tesseract"
VERSION_OUTPUT = "tesseract 5.5.5\n leptonica-1.85.0\n"
LANGS_OUTPUT = 'List of available languages in "/opt/share/tessdata/" (2):\neng\nosd\n'
VERSION_OK = CallResult(returncode=0, output=VERSION_OUTPUT)
LANGS_OK = CallResult(returncode=0, output=LANGS_OUTPUT)
USAGE_ERROR = 2


def _found(program: str) -> str | None:
    """Find tesseract at `PATH` and nothing else.

    Args:
        program (str): The program looked up.

    Returns:
        str | None: `PATH` for tesseract, None otherwise.
    """
    return PATH if program == "tesseract" else None


def _missing(program: str) -> str | None:
    """Find no program.

    Args:
        program (str): The program looked up.

    Returns:
        str | None: Always None.
    """
    del program
    return None


class FakeTesseract:
    """A scripted tesseract that answers ``--version`` and ``--list-langs``.

    Attributes:
        version (CallResult): The answer to ``--version``.
        langs (CallResult): The answer to ``--list-langs``.
        calls (list[tuple[str, ...]]): Every argv it was called with, in order.
    """

    def __init__(
        self,
        version: CallResult = VERSION_OK,
        langs: CallResult = LANGS_OK,
    ) -> None:
        """Store the two answers.

        Args:
            version (CallResult): The answer to ``--version``.
            langs (CallResult): The answer to ``--list-langs``.
        """
        self.version = version
        self.langs = langs
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, argv: Sequence[str]) -> CallResult:
        """Record the call and answer it.

        Args:
            argv (Sequence[str]): The program path and one flag.

        Returns:
            CallResult: The scripted answer for the flag.
        """
        self.calls.append(tuple(argv))
        return self.version if argv[-1] == "--version" else self.langs


def test_all_checks_pass_with_program_version_and_languages() -> None:
    """A found program with a version and eng installed reports no problem."""
    fake = FakeTesseract()
    report = diagnose(which=_found, run=fake)
    assert report == OcrDoctorReport(
        path=PATH,
        version="tesseract 5.5.5",
        data_dir="/opt/share/tessdata/",
        languages=("eng", "osd"),
        problems=(),
    )
    assert fake.calls == [(PATH, "--version"), (PATH, "--list-langs")]


def test_missing_program_is_one_problem_with_an_install_hint() -> None:
    """No program on PATH: nothing is called and the problem names how to install it."""
    report = diagnose(which=_missing, run=FakeTesseract())
    assert report.path is None
    assert report.languages == ()
    (problem,) = report.problems
    assert problem.startswith("tesseract is not on PATH")
    assert "brew install tesseract" in problem


def test_failed_version_call_is_a_problem_and_languages_are_still_read() -> None:
    """A non-zero ``--version`` exit is reported; ``--list-langs`` still runs."""
    fake = FakeTesseract(version=CallResult(returncode=3, output="tesseract 5.5.5\n"))
    report = diagnose(which=_found, run=fake)
    assert report.version is None
    assert report.problems == ("tesseract --version failed with exit code 3",)
    assert report.languages == ("eng", "osd")


def test_empty_version_output_is_a_problem() -> None:
    """A zero exit that prints nothing gives no version and its own problem sentence."""
    fake = FakeTesseract(version=CallResult(returncode=0, output="  \n"))
    report = diagnose(which=_found, run=fake)
    assert report.version is None
    assert report.problems == ("tesseract --version printed nothing",)


def test_failed_list_langs_call_reports_the_call_and_the_missing_language() -> None:
    """A failed ``--list-langs`` leaves no languages, so the required one is missing too."""
    fake = FakeTesseract(langs=CallResult(returncode=1, output=LANGS_OUTPUT))
    report = diagnose(which=_found, run=fake)
    assert report.data_dir is None
    assert report.languages == ()
    assert report.problems == (
        "tesseract --list-langs failed with exit code 1",
        "language data 'eng' is not installed",
    )


def test_missing_required_language_is_named() -> None:
    """Each required language absent from the list is one problem; present ones are none."""
    report = diagnose(["eng", "deu", "fra"], which=_found, run=FakeTesseract())
    assert report.problems == (
        "language data 'deu' is not installed",
        "language data 'fra' is not installed",
    )


def test_parse_languages_reads_folder_and_languages_after_the_header() -> None:
    """The quoted folder of the header is the data folder; the lines after it are languages."""
    output = "Warning: something\n" + LANGS_OUTPUT + "\n"
    assert parse_languages(output) == ("/opt/share/tessdata/", ("eng", "osd"))


def test_parse_languages_without_a_header_returns_every_line() -> None:
    """Without a header every non-blank line is a language and the folder is unknown."""
    assert parse_languages(" eng\n\nosd \n") == (None, ("eng", "osd"))


@pytest.mark.parametrize(
    "header",
    ["List of available languages (2):", 'List of available languages in "/tessdata (2):'],
)
def test_parse_languages_with_unquoted_folder_has_no_folder(header: str) -> None:
    """A header without a closed pair of quotes names no folder; the languages still count."""
    assert parse_languages(f"{header}\neng\nosd\n") == (None, ("eng", "osd"))


@given(
    folder=st.text(st.characters(categories=["L", "N"], include_characters="/._-"), min_size=1),
    languages=st.lists(
        st.text(st.characters(categories=["Ll"]), min_size=1, max_size=8), max_size=6
    ),
)
def test_parse_languages_round_trips_tesseract_output(folder: str, languages: list[str]) -> None:
    """Any folder and language list written in tesseract's format reads back unchanged."""
    output = f'List of available languages in "{folder}" ({len(languages)}):\n'
    output += "".join(f"{language}\n" for language in languages)
    assert parse_languages(output) == (folder, tuple(languages))


def test_render_writes_every_field_and_an_ok_verdict() -> None:
    """A passing report renders its fields and ``verdict: ok``."""
    report = diagnose(which=_found, run=FakeTesseract())
    assert render(report) == (
        f"program: {PATH}\n"
        "version: tesseract 5.5.5\n"
        "data: /opt/share/tessdata/\n"
        "languages: eng, osd\n"
        "verdict: ok\n"
    )


def test_render_marks_unknown_fields_and_each_problem() -> None:
    """A report of a missing program renders placeholders, one problem line and FAILED."""
    report = OcrDoctorReport(
        path=None, version=None, data_dir=None, languages=(), problems=("a", "b")
    )
    assert render(report) == (
        "program: missing\n"
        "version: unknown\n"
        "data: unknown\n"
        "languages: none\n"
        "problem: a\n"
        "problem: b\n"
        "verdict: FAILED\n"
    )


def test_main_returns_zero_and_prints_ok_when_all_checks_pass(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every check passed: exit 0 and the rendered report on stdout."""
    assert main([], which=_found, run=FakeTesseract()) == 0
    out = capsys.readouterr().out
    assert out.endswith("verdict: ok\n")
    assert "version: tesseract 5.5.5\n" in out


def test_main_returns_one_for_a_missing_program(capsys: pytest.CaptureFixture[str]) -> None:
    """A missing program: exit 1 and the problem on stdout."""
    assert main([], which=_missing, run=FakeTesseract()) == 1
    out = capsys.readouterr().out
    assert "problem: tesseract is not on PATH" in out
    assert out.endswith("verdict: FAILED\n")


def test_main_checks_every_lang_option(capsys: pytest.CaptureFixture[str]) -> None:
    """``--lang`` replaces the default: osd alone passes, osd and deu fails on deu only."""
    assert main(["--lang", "osd"], which=_found, run=FakeTesseract()) == 0
    capsys.readouterr()
    assert main(["--lang", "osd", "--lang", "deu"], which=_found, run=FakeTesseract()) == 1
    out = capsys.readouterr().out
    assert "problem: language data 'deu' is not installed\n" in out
    assert "'osd'" not in out


def test_main_exits_two_on_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    """An unknown option is a usage error: argparse exits 2 before any check runs."""
    fake = FakeTesseract()
    with pytest.raises(SystemExit) as raised:
        main(["--bogus"], which=_found, run=fake)
    assert raised.value.code == USAGE_ERROR
    assert fake.calls == []
    assert "usage: ocr-doctor" in capsys.readouterr().err


def test_run_tesseract_returns_exit_code_and_stdout_then_stderr() -> None:
    """A finished call keeps its exit code and joins stdout before stderr."""
    script = "import sys; sys.stdout.write('out|'); sys.stderr.write('err'); sys.exit(4)"
    assert run_tesseract([sys.executable, "-c", script]) == CallResult(
        returncode=4, output="out|err"
    )


def test_run_tesseract_reports_a_program_that_cannot_start(
    tmp_path: Path,
) -> None:
    """A path that is not a program gives exit code -1 and the error text."""
    result = run_tesseract([str(tmp_path / "no-such-tesseract"), "--version"])
    assert result.returncode == -1
    assert "no-such-tesseract" in result.output


def test_run_tesseract_reports_a_call_that_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """A call that outlives `TIMEOUT_SECONDS` gives exit code -1 and the timeout text."""
    monkeypatch.setattr(ocr_doctor, "TIMEOUT_SECONDS", 0.5)
    result = run_tesseract([sys.executable, "-c", "import time; time.sleep(30)"])
    assert result.returncode == -1
    assert "timed out" in result.output
