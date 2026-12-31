"""The `sf` exit codes come from one closed table of exact own classes.

Every subclass of `SpectraFitError` in the package, private modules included, has exactly one
entry; nothing inherits a code and nothing foreign gets one except `INTERNAL`. The paths that
are not own errors (usage, abort, Ctrl-C, `typer.Exit`, a failed output write) run through the
real command line on planted steps. Every assert reads its code from the table module.
"""

import errno
import importlib
import io
import os
import pkgutil
import signal
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from typing import ClassVar, Literal, assert_never, get_args, override

import pytest
import typer
from pydantic import BaseModel, ConfigDict

import spectrafit
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, build_cli, exit_code, run_cli
from spectrafit.errors import OutputWriteError, SpectraFitError
from spectrafit.fitting import _worker
from spectrafit.project.approval import ApprovalDeniedError, Reason
from spectrafit.report.model import ReportError
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit

type Failure = Literal[
    "none",
    "report",
    "approval",
    "foreign",
    "validation",
    "keyboard",
    "eof",
    "epipe",
    "abort",
    "exit",
    "subclass",
]


class _Done(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    door: Door


class _PlantedReportError(ReportError):
    """An own class outside the package: it inherits no code from `ReportError`."""


class _Fail(Step):
    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "fail_planted"
    summary: ClassVar[str] = "Fail in the chosen way."
    output_model: ClassVar[type[BaseModel]] = _Done
    effect: ClassVar[Effect] = "view"

    failure: Failure = "none"

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Done:
        match self.failure:
            case "none":
                return _Done(door=door)
            case "report":
                problem, next_step = "the report broke", "fix it"
                raise ReportError(problem, next_step)
            case "approval":
                raise ApprovalDeniedError(Reason.PLAN_MISMATCH)
            case "foreign":
                detail = "leaked detail 4711"
                raise ZeroDivisionError(detail)
            case "validation":
                return _Done.model_validate({"door": "nowhere"})
            case "keyboard":
                raise KeyboardInterrupt
            case "eof" | "epipe" | "abort":
                raise _typer_handled(self.failure)
            case "exit":
                raise typer.Exit(code=5)
            case "subclass":
                problem, next_step = "p", "n"
                raise _PlantedReportError(problem, next_step)
            case _:
                pytest.fail(f"unknown failure {self.failure}")


def _typer_handled(failure: Literal["eof", "epipe", "abort"]) -> Exception:
    """Return one of the exceptions that Typer handles by itself when they reach it.

    Args:
        failure (Literal["eof", "epipe", "abort"]): Which one.

    Returns:
        Exception: An end of input, a broken pipe, or the abort of a prompt.
    """
    match failure:
        case "eof":
            return EOFError()
        case "epipe":
            return BrokenPipeError(errno.EPIPE, "Broken pipe")
        case "abort":
            return typer.Abort()
        case _:
            assert_never(failure)


def _run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = run_cli(build_cli([_Fail]), ["report", "fail-planted", *args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _own_error_classes() -> Iterator[type[SpectraFitError]]:
    """Import every module of `spectrafit`, private ones too, and walk the error tree.

    Yields:
        type[SpectraFitError]: Each subclass defined in the package.
    """
    for info in pkgutil.walk_packages(spectrafit.__path__, prefix="spectrafit."):
        if not info.name.endswith("__main__"):
            importlib.import_module(info.name)
    stack = list(SpectraFitError.__subclasses__())
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        if cls.__module__.startswith("spectrafit."):
            yield cls


@pytest.mark.structural
def test_every_own_error_class_has_exactly_one_entry() -> None:
    defined = {codes.class_key(cls) for cls in _own_error_classes()}
    assert sorted(defined - set(codes.EXIT_CODES)) == []
    assert sorted(set(codes.EXIT_CODES) - defined) == []
    assert len(codes.EXIT_CODES) == 144


def test_the_table_has_the_accepted_distribution_of_codes() -> None:
    counts = Counter(codes.EXIT_CODES.values())
    assert sorted(counts.items()) == [
        (codes.USAGE, 1),
        (codes.DATA, 90),
        (codes.NOT_FOUND, 9),
        (codes.UNAVAILABLE, 11),
        (codes.INTERNAL, 7),
        (codes.IO_ERROR, 6),
        (codes.TEMPORARY, 3),
        (codes.NOT_PERMITTED, 5),
        (codes.SETUP, 5),
        (codes.NOT_COMPLETED, 7),
    ]


def test_every_code_in_the_table_is_a_declared_code() -> None:
    declared = set(get_args(codes.ExitCode.__value__))
    assert set(codes.EXIT_CODES.values()) <= declared
    named = {
        codes.OK,
        codes.ABORTED,
        codes.USAGE,
        codes.DATA,
        codes.NOT_FOUND,
        codes.UNAVAILABLE,
        codes.INTERNAL,
        codes.IO_ERROR,
        codes.TEMPORARY,
        codes.NOT_PERMITTED,
        codes.SETUP,
        codes.NOT_COMPLETED,
        codes.INTERRUPTED,
    }
    assert named == declared


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ReportError("p", "n"), codes.DATA),
        (ApprovalDeniedError(Reason.PLAN_MISMATCH), codes.NOT_PERMITTED),
        (OutputWriteError("p", "n"), codes.IO_ERROR),
        (ValueError("x"), codes.INTERNAL),
        (_PlantedReportError("p", "n"), codes.INTERNAL),
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, BaseException) else str(value),
)
def test_the_code_is_the_entry_of_the_exact_class(error: BaseException, expected: int) -> None:
    assert exit_code(error) == expected
    assert codes.exit_code_of_class(type(error)) == expected


def test_ctrl_c_that_reaches_the_door_is_interrupted() -> None:
    assert exit_code(KeyboardInterrupt()) == codes.INTERRUPTED
    assert codes.exit_code_of_class(KeyboardInterrupt) == codes.INTERNAL


def _abort(origin: BaseException | None, *, as_cause: bool) -> typer.Abort:
    error = typer.Abort()
    if as_cause:
        error.__cause__ = origin
    else:
        error.__context__ = origin
        error.__suppress_context__ = True
    return error


@pytest.mark.parametrize(
    ("origin", "as_cause", "expected"),
    [
        (KeyboardInterrupt(), True, codes.INTERRUPTED),
        (KeyboardInterrupt(), False, codes.INTERRUPTED),
        (EOFError(), True, codes.ABORTED),
        (EOFError(), False, codes.ABORTED),
        (None, True, codes.ABORTED),
    ],
    ids=["ctrl-c-cause", "ctrl-c-context-from-none", "eof-cause", "eof-context", "bare"],
)
def test_an_abort_is_coded_by_its_origin(
    origin: BaseException | None, *, as_cause: bool, expected: int
) -> None:
    assert exit_code(_abort(origin, as_cause=as_cause)) == expected


def test_a_run_that_succeeds_exits_ok_and_records_the_cli_door(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, err = _run(capsys, "--json")
    assert (code, err) == (codes.OK, "")
    assert _Done.model_validate_json(out).door == "cli"


def test_the_default_output_is_one_porcelain_line(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run(capsys)
    assert (code, err) == (codes.OK, "")
    assert out == "report fail-planted: done (_Done); add --json for the output\n"


@pytest.mark.parametrize(
    ("failure", "expected", "message"),
    [
        ("report", codes.DATA, "the report broke. Next step: fix it."),
        ("subclass", codes.INTERNAL, "p. Next step: n."),
        (
            "foreign",
            codes.INTERNAL,
            "Internal error (ZeroDivisionError). Next step: report it with the command you ran.",
        ),
        (
            "validation",
            codes.INTERNAL,
            "Internal error (ValidationError). Next step: report it with the command you ran.",
        ),
    ],
)
def test_a_failing_run_writes_one_line_and_exits_with_its_code(
    capsys: pytest.CaptureFixture[str], failure: str, expected: int, message: str
) -> None:
    code, out, err = _run(capsys, "--failure", failure)
    assert (code, out, err) == (expected, "", message + "\n")


@pytest.mark.parametrize(
    ("failure", "name"), [("eof", "EOFError"), ("epipe", "BrokenPipeError")], ids=["eof", "epipe"]
)
def test_an_end_of_input_or_a_broken_pipe_inside_a_step_is_internal(
    capsys: pytest.CaptureFixture[str], failure: str, name: str
) -> None:
    streams = (sys.stdout, sys.stderr)
    code, out, err = _run(capsys, "--failure", failure)
    assert (code, out, err) == (
        codes.INTERNAL,
        "",
        f"Internal error ({name}). Next step: report it with the command you ran.\n",
    )
    assert (sys.stdout, sys.stderr) == streams


def test_a_prompt_abort_inside_a_step_aborts(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run(capsys, "--failure", "abort")
    assert (code, out, err) == (codes.ABORTED, "", "Aborted.\n")


def test_an_approval_refusal_is_not_permitted(capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = _run(capsys, "--failure", "approval")
    assert code == codes.NOT_PERMITTED
    assert err == str(ApprovalDeniedError(Reason.PLAN_MISMATCH)) + "\n"


def test_ctrl_c_in_a_run_exits_interrupted(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = _run(capsys, "--failure", "keyboard")
    assert (code, out) == (codes.INTERRUPTED, "")


def test_a_typer_exit_passes_its_code_through(capsys: pytest.CaptureFixture[str]) -> None:
    code, _, _ = _run(capsys, "--failure", "exit")
    assert code == 5


@pytest.mark.parametrize(
    "args",
    [("--nope",), ("--failure", "unknown-failure")],
    ids=["unknown-option", "invalid-step-input"],
)
def test_usage_errors_and_invalid_step_input_exit_usage(
    capsys: pytest.CaptureFixture[str], args: tuple[str, ...]
) -> None:
    code, out, err = _run(capsys, *args)
    assert (code, out) == (codes.USAGE, "")
    assert err.startswith(("Usage error: ", "the input has 1 error: failure: "))


def test_help_exits_ok(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = _run(capsys, "--help")
    assert code == codes.OK
    assert "--failure" in out


def test_a_group_without_a_command_shows_its_help_and_exits_usage(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = run_cli(build_cli([_Fail]), ["report"])
    captured = capsys.readouterr()
    assert code == codes.USAGE
    assert captured.err.startswith("Usage: sf report")
    assert "fail-planted" in captured.err


class _BrokenStream(io.StringIO):
    @override
    def write(self, s: str, /) -> int:
        raise BrokenPipeError(errno.EPIPE, "Broken pipe")


def test_a_failed_output_write_is_an_io_error(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.stdout", _BrokenStream())
    code = run_cli(build_cli([_Fail]), ["report", "fail-planted"])
    err = capsys.readouterr().err
    assert code == codes.IO_ERROR
    assert err == (
        "the output cannot be written to standard output. "
        "Next step: check the pipe or the disk the output goes to.\n"
    )


@pytest.mark.parametrize(("code", "text"), [(0, ""), (65, "the manifest is refused\n")])
def test_sf_worker_passes_on_the_line_and_the_refusal_of_the_worker(
    code: int,
    text: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The shard can be asked to stop; a refusal is one line on standard error and exit 65."""
    asked: list[bool] = []

    def run(argv: object, environ: object, stopping: Callable[[], bool]) -> tuple[int, str]:
        assert not argv
        assert environ is os.environ
        asked.append(stopping())
        return code, text

    monkeypatch.setattr(_worker, "main", run)
    before = signal.getsignal(signal.SIGTERM)
    try:
        returned = run_cli(app, ["worker"])
    finally:
        signal.signal(signal.SIGTERM, before)
    assert returned == (codes.OK if code == 0 else codes.DATA)
    assert asked == [False]
    assert capsys.readouterr().err == text
