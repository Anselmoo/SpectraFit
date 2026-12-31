"""A purposeful library error reaches an MCP client as a readable message with a next step.

StoreError, SchemaError and LogError are SpectraFitErrors, so the adapter translates them
into tool errors; FastMCP's mask_error_details=True still hides every other exception. The
messages name no absolute path, and a malformed content id is a SchemaError.
"""

import asyncio
import ensurepip
import importlib.metadata
import os
import pickle
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import ClassVar, NoReturn, override

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, ValidationError

import spectrafit
from spectrafit.cli import _adapter as cli_adapter
from spectrafit.cli import run_cli
from spectrafit.cli._adapter import build_cli
from spectrafit.cli._exit_codes import EXIT_CODES, UNAVAILABLE, ExitCode
from spectrafit.errors import (
    LogError,
    SchemaError,
    SpectraFitError,
    StoreError,
    raised_in_validation,
    shorten,
)
from spectrafit.mcp import _adapter as mcp_adapter
from spectrafit.mcp import build_server
from spectrafit.model.ascii_names import AsciiExpression, NonAsciiExpressionError
from spectrafit.project import REGISTRY, RawSignal
from spectrafit.project.annotations import AnnotationLog
from spectrafit.project.approval import ApprovalDeniedError, Reason
from spectrafit.project.store import ObjectStore
from spectrafit.schema import read_stored
from spectrafit.steps import _REGISTRY, Door, FetchDocument, Step, registered_steps
from spectrafit.steps.plugins import PluginNotInstalledError, plugin_installed, require_plugin

pytestmark = [pytest.mark.anyio]

NEXT = "Next step: "
MISSING_ID = "sha256:" + "0" * 64


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class _Nothing(BaseModel):
    ok: bool


class _ReadStore(Step):
    unit = "prepare"
    kind = "read_store"
    summary = "Read a missing object from a store."
    output_model: ClassVar[type[BaseModel]] = _Nothing

    root: str

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Nothing:
        ObjectStore(root=Path(self.root)).get(RawSignal, MISSING_ID, REGISTRY)
        return _Nothing(ok=True)


class _ReadSchema(Step):
    unit = "prepare"
    kind = "read_schema"
    summary = "Read bytes that are not a stored document."
    output_model: ClassVar[type[BaseModel]] = _Nothing

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Nothing:
        read_stored(RawSignal, b"not json", REGISTRY, MISSING_ID)
        return _Nothing(ok=True)


class _ReadLog(Step):
    unit = "prepare"
    kind = "read_log"
    summary = "Read a log whose last line is cut off."
    output_model: ClassVar[type[BaseModel]] = _Nothing

    path: str

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Nothing:
        AnnotationLog(path=Path(self.path)).read()
        return _Nothing(ok=True)


class _ReadBadId(Step):
    unit = "prepare"
    kind = "read_bad_id"
    summary = "Read with a malformed content id."
    output_model: ClassVar[type[BaseModel]] = _Nothing

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Nothing:
        read_stored(RawSignal, b"{}", REGISTRY, "not-an-id")
        return _Nothing(ok=True)


class _ReadHugeId(Step):
    unit = "prepare"
    kind = "read_huge_id"
    summary = "Read with the content id the client sends."
    output_model: ClassVar[type[BaseModel]] = _Nothing

    content_id: str

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Nothing:
        read_stored(RawSignal, b"{}", REGISTRY, self.content_id)
        return _Nothing(ok=True)


class _Bug(Step):
    unit = "prepare"
    kind = "bug"
    summary = "Fail with a programming error."
    output_model: ClassVar[type[BaseModel]] = _Nothing

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Nothing:
        msg = "internal detail /srv/someone/secret"
        raise RuntimeError(msg)


async def _message(step: type[Step], arguments: dict[str, str]) -> str:
    async with Client(build_server(steps=(step,)), mode="auto") as client:
        with pytest.raises(ToolError) as caught:
            await client.call_tool(f"prep_{step.kind}", {"step": arguments})
    return str(caught.value)


def _assert_readable(message: str, *, names: str, private: Path) -> None:
    assert names in message, message
    assert NEXT in message, message
    assert message.split(NEXT, 1)[1].strip(), message
    assert str(private) not in message, message


async def test_store_error_reaches_the_client_with_a_next_step(tmp_path: Path) -> None:
    message = await _message(_ReadStore, {"root": str(tmp_path)})
    _assert_readable(message, names=MISSING_ID, private=tmp_path)


async def test_schema_error_reaches_the_client_with_a_next_step(tmp_path: Path) -> None:
    message = await _message(_ReadSchema, {})
    _assert_readable(message, names="not valid JSON", private=tmp_path)


async def test_log_error_reaches_the_client_with_a_next_step(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    log.write_bytes(b'{"cut off')
    message = await _message(_ReadLog, {"path": str(log)})
    _assert_readable(message, names="line 1", private=tmp_path)


async def test_malformed_content_id_is_a_schema_error_not_a_validation_error(
    tmp_path: Path,
) -> None:
    message = await _message(_ReadBadId, {})
    _assert_readable(message, names="not-an-id", private=tmp_path)


async def test_programming_errors_stay_masked() -> None:
    message = await _message(_Bug, {})
    assert "secret" not in message
    assert "/srv/" not in message


async def test_a_huge_content_id_comes_back_bounded(tmp_path: Path) -> None:
    huge = "sha256:" + "a" * (4 * 1024 * 1024)
    message = await _message(_ReadHugeId, {"content_id": huge})
    _assert_readable(message, names=shorten(huge), private=tmp_path)
    assert len(message) < 300, message[:300]


PLUGIN = "spectrafit-plugin-that-is-not-installed"
PLUGIN_KIND = "needs_missing_plugin"


class _NeedsPlugin(Step):
    unit = "prepare"
    kind = PLUGIN_KIND
    summary = "Use a plugin that is not installed."
    output_model: ClassVar[type[BaseModel]] = _Nothing

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Nothing:
        require_plugin(PLUGIN)
        return _Nothing(ok=True)


_ACTIVE_SPY: list["_Spy"] = []
_REFUSED_EVENTS = frozenset(
    {
        "subprocess.Popen",
        "os.system",
        "os.posix_spawn",
        "os.exec",
        "os.fork",
        "os.forkpty",
        "os.spawn",
        "ensurepip.bootstrap",
    }
)
_INSTALLERS = ("pip", "uv", "ensurepip")


def _audit(event: str, args: tuple[object, ...]) -> None:
    """Audit hook of the spy: it sees a process start through a callable imported before the spy.

    An audit hook cannot be removed, so it acts only while a spy is active.
    """
    if not _ACTIVE_SPY:
        return
    if event in _REFUSED_EVENTS:
        _ACTIVE_SPY[-1].refuse(event)
    if event == "import" and str(args[0]).split(".")[0] in _INSTALLERS:
        _ACTIVE_SPY[-1].refuse(f"import {args[0]}")


sys.addaudithook(_audit)


class _Spy:
    """Counts every route by which a process could start or a package could be installed.

    Names are replaced on their modules, and an audit hook catches the same events for a
    callable that was imported before the spy (`spawn = os.posix_spawn`, `ensurepip._main`).
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[str] = []
        for owner, name in (
            (subprocess.Popen, "__init__"),
            (os, "system"),
            (os, "posix_spawn"),
            (os, "posix_spawnp"),
            (os, "fork"),
            (os, "execv"),
            (os, "execve"),
            (os, "execvp"),
            (ensurepip, "bootstrap"),
            (ensurepip, "_main"),
            (asyncio, "create_subprocess_exec"),
            (asyncio, "create_subprocess_shell"),
        ):
            monkeypatch.setattr(owner, name, self._record(f"{owner.__name__}.{name}"))
        for hidden in ("pip", "uv"):
            monkeypatch.setitem(sys.modules, hidden, None)
        _ACTIVE_SPY.append(self)

    def refuse(self, label: str) -> NoReturn:
        self.calls.append(label)
        raise AssertionError(label)

    def _record(self, label: str) -> Callable[..., NoReturn]:
        def refuse(*_args: object, **_kwargs: object) -> NoReturn:
            self.refuse(label)

        return refuse


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Spy]:
    """Install the spy after the step modules are imported, so a cold import is not counted.

    Importing the steps loads Matplotlib, which runs `fc-list` once on a cold font cache; that
    is the import of the library, not the plugin check, so it happens before the spy starts.

    Args:
        monkeypatch (pytest.MonkeyPatch): The pytest patcher the spy uses.

    Yields:
        _Spy: The active spy; it is released afterwards.
    """
    registered_steps()
    found = _Spy(monkeypatch)
    yield found
    _ACTIVE_SPY.remove(found)


def _installed() -> list[tuple[str, str]]:
    return sorted(
        (str(dist.metadata["Name"]), dist.version) for dist in importlib.metadata.distributions()
    )


def _library_text() -> str:
    with pytest.raises(PluginNotInstalledError) as caught:
        getattr(spectrafit, PLUGIN_KIND)()
    return str(caught.value)


def _cli_text(capsys: pytest.CaptureFixture[str]) -> str:
    code = run_cli(build_cli((_NeedsPlugin,)), ["prepare", PLUGIN_KIND.replace("_", "-")])
    assert code == UNAVAILABLE
    return capsys.readouterr().err.removesuffix("\n")


_PLUGIN_TEXT = (
    f"the plugin '{PLUGIN}' is not installed. Next step: install it yourself with: "
    f"pip install '{PLUGIN}' (SpectraFit never installs one)."
)


class Raised:
    """The error classes the CLI looked up and the tool errors the MCP adapter built."""

    def __init__(self) -> None:
        """Start with nothing recorded."""
        self.cli: list[type[BaseException]] = []
        self.mcp: list[ToolError] = []


@pytest.fixture
def raised(monkeypatch: pytest.MonkeyPatch) -> "Raised":
    """Record the exception each door turns into its own form: the CLI class, the MCP cause.

    Args:
        monkeypatch (pytest.MonkeyPatch): The pytest patcher.

    Returns:
        Raised: What the doors recorded during the test.
    """
    seen = Raised()
    real_code = cli_adapter.exit_code_of_class

    def record_class(error_class: type[BaseException]) -> ExitCode:
        seen.cli.append(error_class)
        return real_code(error_class)

    class RecordedToolError(ToolError):
        def __init__(self, *args: object) -> None:
            super().__init__(*args)
            seen.mcp.append(self)

    monkeypatch.setattr(cli_adapter, "exit_code_of_class", record_class)
    monkeypatch.setattr(mcp_adapter, "ToolError", RecordedToolError)
    return seen


async def test_the_three_doors_give_one_error_text_naming_the_plugin_and_how_to_install(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], spy: _Spy
) -> None:
    """The planted step stands in for a plugin reference: the tree has no production caller yet."""
    monkeypatch.setitem(_REGISTRY, PLUGIN_KIND, _NeedsPlugin)
    opening = _installed()
    with pytest.raises(PluginNotInstalledError) as caught:
        getattr(spectrafit, PLUGIN_KIND)()
    library = str(caught.value)
    cli = _cli_text(capsys)
    mcp = await _message(_NeedsPlugin, {})
    assert (library, cli, mcp) == (_PLUGIN_TEXT, _PLUGIN_TEXT, _PLUGIN_TEXT)
    assert EXIT_CODES[("spectrafit.steps.plugins", "PluginNotInstalledError")] == UNAVAILABLE
    assert spy.calls == []
    assert _installed() == opening


async def test_cli_and_mcp_carry_the_plugin_error_type_not_just_a_shared_code(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    raised: Raised,
) -> None:
    monkeypatch.setitem(_REGISTRY, PLUGIN_KIND, _NeedsPlugin)
    _cli_text(capsys)
    await _message(_NeedsPlugin, {})
    assert raised.cli == [PluginNotInstalledError]
    assert [type(error.__cause__) for error in raised.mcp] == [PluginNotInstalledError]


async def test_a_missing_plugin_starts_no_process_calls_no_installer_and_changes_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], spy: _Spy
) -> None:
    monkeypatch.setitem(_REGISTRY, PLUGIN_KIND, _NeedsPlugin)
    opening = _installed()
    calls: tuple[Callable[[], str], ...] = (_library_text, lambda: _cli_text(capsys))
    for call in calls:
        assert PLUGIN in call()
        assert _installed() == opening
    assert PLUGIN in await _message(_NeedsPlugin, {})
    assert _installed() == opening
    assert spy.calls == []
    assert PLUGIN not in {name for name, _ in opening}


@pytest.mark.structural
def test_the_spy_sees_a_process_started_through_a_callable_imported_before_it(
    spy: _Spy,
) -> None:
    spawn = os.posix_spawn
    with pytest.raises(AssertionError):
        spawn("/bin/true", ["/bin/true"], os.environ)
    with pytest.raises(AssertionError):
        vars(ensurepip)["_main"](["--version"])  # the entry point `python -m ensurepip` runs
    assert spy.calls
    assert "os.posix_spawn" in spy.calls[0]


def test_an_installed_plugin_passes_and_a_missing_one_stops() -> None:
    require_plugin("pydantic")
    assert plugin_installed("pydantic")
    assert not plugin_installed(PLUGIN)
    with pytest.raises(PluginNotInstalledError, match=PLUGIN):
        require_plugin(PLUGIN)
    assert pickle.loads(pickle.dumps(PluginNotInstalledError(PLUGIN))).plugin == PLUGIN  # noqa: S301  round trip of our own error


_FIVE_KINDS = ("store", "schema", "log", "approval", "ascii")
_GREEK = "x \u00b5"


class _Refuse(Step):
    unit = "prepare"
    kind = "refuse_commit"
    summary = "Refuse as the approval gate does."
    output_model: ClassVar[type[BaseModel]] = _Nothing

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Nothing:
        raise ApprovalDeniedError(Reason.PREVIEW_MISSING)


class _Ascii(Step):
    unit = "prepare"
    kind = "ascii_guard"
    summary = "Take a model expression."
    output_model: ClassVar[type[BaseModel]] = _Nothing

    expression: AsciiExpression

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Nothing:
        return _Nothing(ok=True)


class _Case(BaseModel):
    """One of the five errors checked at every door: the step and the input that raise it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step: type[Step]
    arguments: dict[str, str]
    error: type[SpectraFitError]


def _case(kind: str, folder: Path) -> _Case:
    match kind:
        case "store":
            return _Case(step=_ReadStore, arguments={"root": str(folder)}, error=StoreError)
        case "schema":
            return _Case(step=_ReadSchema, arguments={}, error=SchemaError)
        case "log":
            log = folder / "log.jsonl"
            log.write_bytes(b'{"cut off')
            return _Case(step=_ReadLog, arguments={"path": str(log)}, error=LogError)
        case "approval":
            return _Case(step=_Refuse, arguments={}, error=ApprovalDeniedError)
        case _:
            return _Case(
                step=_Ascii, arguments={"expression": _GREEK}, error=NonAsciiExpressionError
            )


def _library_error(case: _Case) -> SpectraFitError:
    try:
        case.step.model_validate(case.arguments).run()
    except ValidationError as error:
        found = raised_in_validation(error, case.error)
        assert found is not None
        return found
    except SpectraFitError as error:
        return error
    pytest.fail(f"{case.step.kind} raised nothing")


def _command_line(case: _Case) -> list[str]:
    options = [part for name, value in case.arguments.items() for part in (f"--{name}", value)]
    return ["prepare", case.step.kind.replace("_", "-"), *options]


@pytest.mark.structural
@pytest.mark.parametrize("kind", _FIVE_KINDS)
async def test_every_door_prints_the_text_of_the_library_error(
    kind: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case = _case(kind, tmp_path)
    library = _library_error(case)
    assert type(library) is case.error
    code = run_cli(build_cli((case.step,)), _command_line(case))
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", f"{library}\n")
    assert code == EXIT_CODES[(case.error.__module__, case.error.__qualname__)]
    assert await _message(case.step, case.arguments) == str(library)


def test_the_ascii_guard_writes_its_arrow_for_a_cp1252_console() -> None:
    run = subprocess.run(  # noqa: S603  this interpreter, fixed arguments
        [
            sys.executable,
            "-c",
            "import sys; from spectrafit.cli import main; sys.exit(main(sys.argv[1:]))",
            "model",
            "expression-check",
            "--expression",
            _GREEK,
        ],
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
        capture_output=True,
        check=False,
    )
    text = run.stderr.decode("cp1252")
    assert (run.returncode, run.stdout) == (65, b"")
    assert "-> use 'mu'" in text
    assert "\\u2192" not in text
    assert "Traceback" not in text


@pytest.mark.parametrize("planted", [_ReadSchema, _Bug])
def test_debug_shows_the_traceback_before_the_line_and_only_then(
    planted: type[Step], capsys: pytest.CaptureFixture[str]
) -> None:
    command = ["prepare", planted.kind.replace("_", "-")]
    code = run_cli(build_cli((planted,)), command)
    quiet = capsys.readouterr().err
    debugged = run_cli(build_cli((planted,)), ["--debug", *command])
    shown = capsys.readouterr().err
    again = run_cli(build_cli((planted,)), command)
    assert code == debugged == again
    assert (quiet.count("\n"), "Traceback" in quiet) == (1, False)
    assert shown.startswith("Traceback (most recent call last):\n")
    assert shown.endswith(quiet)
    assert capsys.readouterr().err == quiet
