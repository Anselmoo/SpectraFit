"""Each setting says its state, and the two connected settings reach what they name.

The states are written by hand here and never taken from `DECLARATIONS`. A setting that is
declared to have an effect must be read somewhere in the package and needs a behaviour test in
`EFFECT`; a setting declared without one must be read nowhere.
"""

import ast
import hashlib
import io
import json
import logging
import os
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Final, override

import numpy as np
import pytest
from fastmcp import Client
from fastmcp.exceptions import MCPError
from pydantic import BaseModel, ValidationError

import spectrafit as sf
from spectrafit.cli import _adapter, app, main, run_cli
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli._theme import colour_enabled
from spectrafit.errors import KEPT, StoreError, set_program_log_level, warnings_on_stderr
from spectrafit.mcp import _adapter as mcp_adapter
from spectrafit.mcp import _run_worker, build_server
from spectrafit.mcp._runs import REQUEST_FILE, RunRequest
from spectrafit.project import document_index, promote
from spectrafit.project import settings as settings_module
from spectrafit.project.approval import HumanApproval
from spectrafit.project.operations import commit_step
from spectrafit.project.proposals import ProposeCode
from spectrafit.project.session import PROJECT_ENV, init_project, open_project
from spectrafit.project.settings import (
    DECLARATIONS,
    SettingDeclaration,
    SettingsError,
    SettingsReport,
    apply_log_level,
    effective_settings,
)
from spectrafit.steps.paths import PathPolicy

pytestmark = [pytest.mark.anyio]

REPO: Final = Path(__file__).resolve().parents[1]
ESC: Final = "\x1b"

STATES: Final[dict[str, str]] = {
    "read.preview_rows": "no effect yet",
    "prepare.preview_points": "no effect yet",
    "model.expression_style": "no effect yet",
    "fit.progress": "no effect yet",
    "fit.kind": "fit step default",
    "fit.iteration_limit": "fit step default",
    "fit.convergence_tolerance": "fit step default",
    "assess.top_warnings": "no effect yet",
    "show.figure_format": "no effect yet",
    "show.dpi": "no effect yet",
    "show.color": "in effect",
    "report.language": "no effect yet",
    "report.author": "no effect yet",
    "project.log_level": "in effect",
}


class _Tty(io.StringIO):
    @override
    def isatty(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def user_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Clear every variable that could change a result here; an empty user folder.

    Returns:
        Path: The user-level folder.
    """
    for name in [name for name in os.environ if name.startswith("SPECTRAFIT_")]:
        monkeypatch.delenv(name)
    for name in ("NO_COLOR", "TERM", "COLORTERM"):
        monkeypatch.delenv(name, raising=False)
    home = tmp_path / "user-home"
    home.mkdir()
    monkeypatch.setenv("SPECTRAFIT_HOME", str(home))
    return home


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """An initialised project folder.

    Returns:
        Path: The folder.
    """
    folder = tmp_path / "project"
    folder.mkdir()
    init_project(folder)
    return folder


def _bare_logging(monkeypatch: pytest.MonkeyPatch) -> logging.Logger:
    """Take the handlers of pytest away, as in a fresh process.

    Returns:
        logging.Logger: The package's logger with its one NullHandler and no level.
    """
    logger = logging.getLogger("spectrafit")
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    monkeypatch.setattr(logger, "handlers", [logging.NullHandler()])
    monkeypatch.setattr(logger, "level", logging.NOTSET)
    logger.setLevel(logging.NOTSET)  # also empties the level cache of `isEnabledFor`
    return logger


def _source(  # noqa: PLR0913, PLR0917  # the level, the setting and where each level writes
    level: str, key: str, value: str, root: Path, home: Path, env: pytest.MonkeyPatch
) -> None:
    """Give a setting a value at one level of the order.

    Args:
        level (str): ``environment``, ``project-file`` or ``user-folder``.
        key (str): ``unit.name``.
        value (str): The value as text.
        root (Path): The project folder.
        home (Path): The user folder.
        env (pytest.MonkeyPatch): Sets the variable.
    """
    unit, name = key.split(".")
    if level == "environment":
        env.setenv(f"SPECTRAFIT_{unit}_{name}".upper(), value)
        return
    text = f'[{unit}]\n{name} = "{value}"\n'
    path = root / "spectrafit.toml" if level == "project-file" else home / "settings.toml"
    path.write_text(text, encoding="utf-8")


LEVELS: Final = ["environment", "project-file", "user-folder"]


# State of every setting


def test_every_setting_has_the_state_written_here() -> None:
    assert {item.key: item.state for item in effective_settings().settings} == STATES


def test_a_missing_sentence_is_written_exactly_for_a_setting_without_effect() -> None:
    for item in effective_settings().settings:
        assert bool(item.missing) == (item.state == "no effect yet"), item.key
        assert "\n" not in item.missing


@pytest.mark.parametrize(
    ("state", "missing", "changes_number"),
    [
        ("no effect yet", "", False),
        ("in effect", "something is missing", False),
        ("fit step default", "something is missing", True),
        ("fit step default", "", False),
        ("in effect", "", True),
    ],
)
def test_a_declaration_with_a_contradicting_state_is_refused(
    state: str, missing: str, *, changes_number: bool
) -> None:
    with pytest.raises(ValidationError):
        SettingDeclaration.model_validate(
            {
                "unit": "show",
                "name": "x",
                "kind": "int",
                "default": 1,
                "summary": "s",
                "state": state,
                "missing": missing,
                "changes_number": changes_number,
            }
        )


def _keys_named_in_the_package() -> set[str]:
    keys = {decl.key for decl in DECLARATIONS}
    named: set[str] = set()
    for path in (REPO / "src" / "spectrafit").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value in keys
            ):
                named.add(node.value)
    return named


@pytest.mark.structural
def test_the_settings_the_package_reads_are_exactly_those_in_effect() -> None:
    """A read names its key as a text of its own; a key read nowhere has no effect."""
    assert _keys_named_in_the_package() == {
        k for k, state in STATES.items() if state == "in effect"
    }


# The notice of a value that does nothing


@pytest.mark.parametrize(
    ("level", "where"),
    [
        ("environment", "SPECTRAFIT_REPORT_AUTHOR"),
        ("project-file", "spectrafit.toml [report]"),
        ("user-folder", "settings.toml [report]"),
    ],
)
async def test_a_set_value_without_effect_is_reported_with_its_source_in_every_door(  # noqa: PLR0913, PLR0917  # pytest fixtures and parameters
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    user_folder: Path,
    capsys: pytest.CaptureFixture[str],
    level: str,
    where: str,
) -> None:
    _source(level, "report.author", "A. Writer", root, user_folder, monkeypatch)
    notice = f"set by {where}, but it changes nothing"
    missing = "a report has no author field yet"
    session = open_project(root, policy=PathPolicy.STRICT)
    assert run_cli(app, ["config", "show", "--project", str(root)]) == codes.OK
    out, err = capsys.readouterr()
    (line,) = [line for line in out.splitlines() if line.startswith("report.author ")]
    assert line == (
        f'report.author = "A. Writer"  ({level}: {where})  [no effect yet: {missing}]  -> {notice}'
    )
    assert err == ""
    async with Client(build_server(project=session), mode="auto") as client:
        (content,) = await client.read_resource("spectrafit://project/settings")
    on_mcp = SettingsReport.model_validate_json(str(getattr(content, "text", "")))
    for report in (sf.settings(project=sf.open_project(root)), on_mcp):
        found = report.of("report.author")
        assert (found.state, found.missing, found.notice) == ("no effect yet", missing, notice)
    assert on_mcp.lines() == tuple(out.splitlines())
    assert sf.settings(project=sf.open_project(root)).lines() == on_mcp.lines()


def test_no_notice_for_a_default_an_argument_or_a_setting_in_effect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SPECTRAFIT_SHOW_COLOR", "never")
    report = effective_settings(arguments={"show.dpi": 600, "fit.kind": "lm"})
    assert [item.notice for item in report.settings if item.notice] == []


def test_an_ignored_variable_of_a_fit_default_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPECTRAFIT_FIT_KIND", "lm")
    found = effective_settings().of("fit.kind")
    assert (found.value, found.source) == ("trf", "default")
    assert found.notice == "SPECTRAFIT_FIT_KIND is set and ignored"
    assert found.line().endswith("[fit step default]  -> SPECTRAFIT_FIT_KIND is set and ignored")


# show.color


COLOUR_TABLE: Final = [
    ("auto", False, False, True, True),
    ("auto", False, False, False, False),
    ("auto", False, True, True, False),
    ("auto", False, True, False, False),
    ("auto", True, False, True, False),
    ("auto", True, False, False, False),
    ("auto", True, True, True, False),
    ("auto", True, True, False, False),
    ("always", False, False, True, True),
    ("always", False, False, False, False),
    ("always", False, True, True, True),
    ("always", False, True, False, False),
    ("always", True, False, True, False),
    ("always", True, False, False, False),
    ("always", True, True, True, False),
    ("always", True, True, False, False),
    ("never", False, False, True, False),
    ("never", False, False, False, False),
    ("never", False, True, True, False),
    ("never", False, True, False, False),
    ("never", True, False, True, False),
    ("never", True, False, False, False),
    ("never", True, True, True, False),
    ("never", True, True, False, False),
]


@pytest.mark.parametrize(("choice", "no_color", "dumb", "terminal", "coloured"), COLOUR_TABLE)
def test_the_colour_decision_table(  # noqa: PLR0913  # one column of the table each
    monkeypatch: pytest.MonkeyPatch,
    choice: str,
    *,
    no_color: bool,
    dumb: bool,
    terminal: bool,
    coloured: bool,
) -> None:
    """Columns: the setting, NO_COLOR, TERM=dumb, a terminal, coloured.

    ``NO_COLOR`` and a stream that is no terminal are never coloured.

    ``never`` removes colour; ``always`` differs from ``auto`` only where ``TERM`` is ``dumb``.
    """
    monkeypatch.setenv("SPECTRAFIT_SHOW_COLOR", choice)
    if no_color:
        monkeypatch.setenv("NO_COLOR", "")
    if dumb:
        monkeypatch.setenv("TERM", "dumb")
    assert colour_enabled(_Tty() if terminal else io.StringIO()) is coloured


def test_a_refused_settings_file_leaves_colour_on_auto(user_folder: Path) -> None:
    (user_folder / "settings.toml").write_text("not toml [", encoding="utf-8")
    assert colour_enabled(_Tty()) is True


def _error_of(monkeypatch: pytest.MonkeyPatch, *args: str) -> tuple[int, str]:
    stream = _Tty()
    monkeypatch.setattr(sys, "stderr", stream)
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    code = run_cli(app, list(args))
    return code, stream.getvalue()


@pytest.mark.parametrize("level", LEVELS)
def test_never_takes_the_colour_from_an_error_line_from_every_level(
    monkeypatch: pytest.MonkeyPatch, root: Path, user_folder: Path, level: str
) -> None:
    args = ("config", "show", "--project", str(root), "--set", "nonsense")
    coloured = _error_of(monkeypatch, *args)
    assert ESC in coloured[1]
    _source(level, "show.color", "never", root, user_folder, monkeypatch)
    plain = _error_of(monkeypatch, *args)
    assert plain[0] == coloured[0] != codes.OK
    assert ESC not in plain[1]


def test_the_project_of_one_run_does_not_colour_the_next(
    monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    (root / "spectrafit.toml").write_text('[show]\ncolor = "never"\n', encoding="utf-8")
    assert (
        ESC not in _error_of(monkeypatch, "config", "show", "--project", str(root), "--set", "x")[1]
    )
    assert colour_enabled(_Tty()) is True
    assert ESC in _error_of(monkeypatch, "config", "show", "--no-such-option")[1]


def test_no_json_output_has_an_escape_code_under_always(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SPECTRAFIT_SHOW_COLOR", "always")
    stream = _Tty()
    monkeypatch.setattr(sys, "stdout", stream)
    assert run_cli(app, ["config", "show", "--json"]) == codes.OK
    assert ESC not in stream.getvalue()
    json.loads(stream.getvalue())


# project.log_level


def _log_one_of_each() -> None:
    log = logging.getLogger("spectrafit.probe")
    log.debug("a debug")
    log.info("an info")
    log.warning("a warning")
    log.warning("a result warning", extra=KEPT)
    log.error("an error")
    warnings.warn_explicit("from python", UserWarning, "probe.py", 1)


@pytest.mark.parametrize(
    ("level", "seen"),
    [
        ("debug", ["a debug", "an info", "a warning", "a result warning", "an error"]),
        ("info", ["an info", "a warning", "a result warning", "an error"]),
        ("warning", ["a warning", "a result warning", "an error"]),
        ("error", ["a result warning", "an error"]),
    ],
)
def test_the_program_level_takes_the_records_of_its_level_and_keeps_result_warnings(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    level: str,
    seen: list[str],
) -> None:
    logger = _bare_logging(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        with warnings_on_stderr():
            set_program_log_level(level)
            _log_one_of_each()
    assert capsys.readouterr().err.splitlines() == [*seen, "UserWarning: from python"]
    assert logger.level == logging.NOTSET


def test_a_level_set_twice_follows_the_last(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    logger = _bare_logging(monkeypatch)
    with warnings_on_stderr():
        set_program_log_level("debug")
        set_program_log_level("warning")
        logger.info("quiet")
        assert logger.level == logging.NOTSET
    assert capsys.readouterr().err == ""


def test_a_level_someone_set_on_the_logger_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    logger = _bare_logging(monkeypatch)
    logger.setLevel(logging.INFO)
    with warnings_on_stderr():
        set_program_log_level("debug")
        assert logger.level == logging.INFO
        set_program_log_level("error")
        assert logger.level == logging.INFO
    assert logger.level == logging.INFO


def test_a_caller_with_its_own_logging_is_never_changed(
    monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    logger = _bare_logging(monkeypatch)
    own = logging.StreamHandler(io.StringIO())
    logger.addHandler(own)
    (root / "spectrafit.toml").write_text('[project]\nlog_level = "debug"\n', encoding="utf-8")
    before = (list(logger.handlers), logger.level, own.level)
    with warnings_on_stderr():
        apply_log_level(root)
        assert (list(logger.handlers), logger.level, own.level) == before
    apply_log_level(root)
    sf.settings(project=sf.open_project(root))
    assert (list(logger.handlers), logger.level, own.level) == before


def test_the_library_stays_silent_outside_a_program(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    logger = _bare_logging(monkeypatch)
    monkeypatch.setenv("SPECTRAFIT_PROJECT_LOG_LEVEL", "debug")
    apply_log_level(None)
    logger.debug("quiet")
    assert logger.level == logging.NOTSET
    assert capsys.readouterr() == ("", "")


def _spectrum(folder: Path) -> None:
    x = np.linspace(7100.0, 7120.0, 201)
    y = 5.0 * np.exp(-0.5 * ((x - 7110.0) / 1.2) ** 2) + 0.3
    y = y + np.random.default_rng(7).normal(0.0, 0.05, x.size)
    lines = ["energy,intensity", *(f"{a:.3f},{b:.6f}" for a, b in zip(x, y, strict=True))]
    (folder / "spectrum.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


READ_OPTIONS: Final = json.dumps(
    {"table": {"delimiter": ",", "header_rows": 1}, "axis_unit": "eV", "value_unit": "a.u."}
)
FIT_MODEL: Final = json.dumps(
    {
        "components": [
            {
                "kind": "gaussian",
                "id": "p1",
                "amplitude": {"value": 4.0},
                "center": {"value": 7109.5},
                "sigma": {"value": 1.0, "min": 0.01},
            }
        ]
    }
)


def _read_and_fit(
    folder: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> tuple[list[str], str]:
    """Read and fit one spectrum with ``sf`` as a program.

    Returns:
        tuple[list[str], str]: The content ids of the signals and of the fit, and what the fit
            wrote to standard error.
    """
    _spectrum(folder)
    _bare_logging(monkeypatch)
    at = ["--project", str(folder), "--json", "--yes"]
    assert main(["read", "read", "--path", "spectrum.csv", "--options", READ_OPTIONS, *at]) == 0
    read = json.loads(capsys.readouterr().out)
    signals = [str(entry) for entry in read["planned"]["documents"]]
    assert main(["fit", "fit", "--source", signals[0], "--model", FIT_MODEL, *at]) == 0
    out, err = capsys.readouterr()
    result_id = str(json.loads(out)["result_id"])
    assert main(["project", "commit", "--target", result_id, *at]) == 0
    capsys.readouterr()
    return [*signals, result_id], err


@pytest.mark.parametrize("level", LEVELS)
def test_the_two_connected_settings_change_the_output_and_no_content_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    user_folder: Path,
    capsys: pytest.CaptureFixture[str],
    level: str,
) -> None:
    plain, loud = tmp_path / "plain", tmp_path / "loud"
    for folder in (plain, loud):
        folder.mkdir()
        init_project(folder)
    plain_ids, plain_err = _read_and_fit(plain, monkeypatch, capsys)
    _source(level, "project.log_level", "debug", loud, user_folder, monkeypatch)
    monkeypatch.setenv("SPECTRAFIT_SHOW_COLOR", "always")
    loud_ids, loud_err = _read_and_fit(loud, monkeypatch, capsys)
    assert loud_ids == plain_ids
    assert len(loud_err.splitlines()) > len(plain_err.splitlines())
    assert _stored_objects(loud) == _stored_objects(plain)


def _stored_objects(folder: Path) -> list[str]:
    found = sorted(
        path.name
        for path in (folder / ".spectrafit" / "store" / "objects").rglob("*")
        if path.is_file()
    )
    assert found
    return found


def test_a_refused_settings_file_costs_another_command_one_line_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "spectrafit.toml").write_text('[fit]\nkind = "lm"\n', encoding="utf-8")
    _bare_logging(monkeypatch)
    assert main(["project", "show", "--project", str(root)]) == codes.OK
    (line,) = capsys.readouterr().err.splitlines()
    assert line.startswith("left out of the settings: spectrafit.toml (fit.kind changes a number")
    assert main(["config", "show", "--project", str(root)]) == 78
    assert len(capsys.readouterr().err.splitlines()) == 1


def test_the_mcp_server_takes_the_level_of_its_project(
    monkeypatch: pytest.MonkeyPatch, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "spectrafit.toml").write_text('[project]\nlog_level = "debug"\n', encoding="utf-8")
    logger = _bare_logging(monkeypatch)

    class _Server:
        def run(self, *, show_banner: bool) -> None:
            logger.debug("from the server %s", show_banner)

    monkeypatch.setattr(mcp_adapter, "build_server", lambda **_: _Server())
    with warnings_on_stderr():
        mcp_adapter.serve(["--project", str(root)])
    assert capsys.readouterr() == ("", "from the server False\n")


# The manual


def _manual_rows() -> dict[str, tuple[str, str]]:
    page = (REPO / "docs" / "manual" / "project.md").read_text(encoding="utf-8")
    rows: dict[str, tuple[str, str]] = {}
    for line in page.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.startswith("| `") and len(cells) == 4:
            rows[cells[0].strip("`")] = (cells[1].strip("`"), f"{cells[2]}|{cells[3]}")
    return rows


def test_the_table_of_the_manual_is_the_list_of_the_code() -> None:
    expected = {
        item.key: (json.dumps(item.value), f"{item.state}|{item.missing}")
        for item in effective_settings().settings
    }
    assert _manual_rows() == expected
    assert list(_manual_rows()) == [decl.key for decl in DECLARATIONS]


EFFECT: Final[dict[str, Callable[..., None]]] = {
    "show.color": test_never_takes_the_colour_from_an_error_line_from_every_level,
    "project.log_level": test_the_two_connected_settings_change_the_output_and_no_content_id,
}


def test_every_setting_in_effect_has_a_behaviour_test_here() -> None:
    assert set(EFFECT) == {key for key, state in STATES.items() if state == "in effect"}


HIDDEN_AT_ERROR: Final = {"project/document_index.py": 2}
"""The library's warnings that ``log_level = "error"`` hides, by module: the two that say the
document index, a cache SpectraFit rebuilds, was not written. Every other one is about a result
or stored data and carries `KEPT`."""


@pytest.mark.structural
def test_every_other_warning_of_the_library_is_kept_at_every_level() -> None:
    """A new warning call needs `KEPT` or a place in the list above."""
    source = REPO / "src" / "spectrafit"
    hidable: dict[str, int] = {}
    for path in source.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "warning"
                and not any(ast.unparse(word) == "extra=KEPT" for word in node.keywords)
            ):
                name = path.relative_to(source).as_posix()
                hidable[name] = hidable.get(name, 0) + 1
    assert hidable == HIDDEN_AT_ERROR


def test_the_run_worker_takes_the_level_of_its_project(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (root / "spectrafit.toml").write_text('[project]\nlog_level = "debug"\n', encoding="utf-8")
    logger = _bare_logging(monkeypatch)
    folder = tmp_path / "run"
    folder.mkdir()
    request = RunRequest(kind="expression_check", parameters={"expression": "a*x"}, project=root)
    (folder / REQUEST_FILE).write_text(request.model_dump_json(), encoding="utf-8")

    def handler(*_: object) -> Callable[[BaseModel], BaseModel]:
        logger.debug("from the worker")
        return lambda step: step

    monkeypatch.setattr(_run_worker, "_view_handler", handler)
    with warnings_on_stderr():
        _run_worker.run_request(folder)
    assert capsys.readouterr().err == "from the worker\n"


def _program_error_lines(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *args: str
) -> tuple[int, str]:
    _bare_logging(monkeypatch)
    code = main(list(args))
    return code, capsys.readouterr().err


def test_a_damaged_label_index_is_reported_at_every_level(
    monkeypatch: pytest.MonkeyPatch, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _spectrum(root)
    (root / ".spectrafit" / "labels.jsonl").write_text("garbage\n", encoding="utf-8")
    (root / "spectrafit.toml").write_text('[project]\nlog_level = "error"\n', encoding="utf-8")
    read = ("read", "read", "--path", "spectrum.csv", "--options", READ_OPTIONS)
    code, err = _program_error_lines(monkeypatch, capsys, *read, "--project", str(root), "--yes")
    assert code == codes.OK
    assert "the read is committed but its labels were not indexed" in err
    assert "no next step is named" in err


@pytest.mark.parametrize(("failure", "shown"), [(StoreError, True), (OSError, False)])
def test_at_error_only_the_cache_of_the_document_index_may_fail_silently(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    capsys: pytest.CaptureFixture[str],
    failure: type[Exception],
    *,
    shown: bool,
) -> None:
    """A store that cannot be listed is the user's data; a cache that cannot be written is not."""

    def refuse(*_: object) -> None:
        raise failure("cannot", "do it") if failure is StoreError else failure("cannot")

    _bare_logging(monkeypatch)
    monkeypatch.setattr(document_index, "_current", refuse)
    with warnings_on_stderr():
        set_program_log_level("error")
        document_index.refresh_index(open_project(root, policy=PathPolicy.STRICT))
    assert ("the index was not written" in capsys.readouterr().err) is shown


# The project of an error raised before it is bound

PREBIND: Final = {
    "validation": ("fit", "fit", "--source", "counts", "--model", "{}"),
    "usage": ("config", "show", "--no-such-option"),
}


@pytest.mark.parametrize("how", ["option", "option=", "variable"])
@pytest.mark.parametrize("kind", sorted(PREBIND))
def test_the_project_colour_reaches_an_error_raised_before_the_project_is_bound(
    monkeypatch: pytest.MonkeyPatch, root: Path, kind: str, how: str
) -> None:
    named = {"option": ["--project", str(root)], "option=": [f"--project={root}"]}.get(how, [])
    if how == "variable":
        monkeypatch.setenv(PROJECT_ENV, str(root))
    args = (*PREBIND[kind], *named)
    coloured = _error_of(monkeypatch, *args)
    assert ESC in coloured[1]
    (root / "spectrafit.toml").write_text('[show]\ncolor = "never"\n', encoding="utf-8")
    plain = _error_of(monkeypatch, *args)
    assert plain == (coloured[0], coloured[1].replace("\x1b[31m", "").replace("\x1b[0m", ""))


def test_a_project_always_reaches_a_validation_error_on_a_dumb_terminal(
    monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    monkeypatch.setenv("TERM", "dumb")
    (root / "spectrafit.toml").write_text('[show]\ncolor = "always"\n', encoding="utf-8")
    assert ESC in _error_of(monkeypatch, *PREBIND["validation"], "--project", str(root))[1]


@pytest.mark.parametrize("folder", ["missing", "a-file", "uninitialised", "broken-settings"])
def test_a_bad_project_folder_leaves_the_error_and_its_code_as_they_are(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, folder: str
) -> None:
    target = tmp_path / folder
    if folder == "a-file":
        target.write_text("x", encoding="utf-8")
    elif folder != "missing":
        target.mkdir()
    if folder == "broken-settings":
        (target / "spectrafit.toml").write_text("x=[", encoding="utf-8")
    alone = _error_of(monkeypatch, *PREBIND["validation"])
    assert _error_of(monkeypatch, *PREBIND["validation"], "--project", str(target)) == alone


def test_a_relative_project_variable_colours_nothing_as_the_binding_refuses_it(
    monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    (root / "spectrafit.toml").write_text('[show]\ncolor = "never"\n', encoding="utf-8")
    monkeypatch.chdir(root.parent)
    monkeypatch.setenv(PROJECT_ENV, root.name)
    assert ESC in _error_of(monkeypatch, *PREBIND["usage"])[1]


def test_the_variable_of_the_project_is_the_one_the_binding_reads() -> None:
    assert _adapter._PROJECT_VARIABLE == PROJECT_ENV  # noqa: SLF001  the two must not drift


# A refused place is left out, the others still count

REFUSED_PROJECT: Final = {
    "syntax": "x=[",
    "value of a setting without effect": "[report]\nauthor = 5\n",
    "unknown key": "[show]\nnope = 1\n",
}


@pytest.mark.parametrize("content", list(REFUSED_PROJECT.values()), ids=list(REFUSED_PROJECT))
def test_a_refused_project_file_leaves_the_variable_and_the_user_file_in_force(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    user_folder: Path,
    capsys: pytest.CaptureFixture[str],
    content: str,
) -> None:
    (root / "spectrafit.toml").write_text(content, encoding="utf-8")
    (user_folder / "settings.toml").write_text('[show]\ncolor = "never"\n', encoding="utf-8")
    monkeypatch.setenv("SPECTRAFIT_PROJECT_LOG_LEVEL", "debug")
    logger = _bare_logging(monkeypatch)
    with warnings_on_stderr():
        apply_log_level(root)
        logger.debug("a debug")
    line, debug = capsys.readouterr().err.splitlines()
    assert line.startswith("left out of the settings: spectrafit.toml (")
    assert debug == "a debug"
    assert ESC not in _error_of(monkeypatch, "config", "show", "--project", str(root))[1]


def test_a_refused_variable_is_left_out_alone_and_every_place_is_named(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    user_folder: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("SPECTRAFIT_SHOW_DPI", "abc")
    monkeypatch.setenv("SPECTRAFIT_PROJECT_LOG_LEVEL", "info")
    (user_folder / "settings.toml").write_text("x=[", encoding="utf-8")
    (root / "spectrafit.toml").write_text('[show]\ncolor = "never"\n', encoding="utf-8")
    logger = _bare_logging(monkeypatch)
    with warnings_on_stderr():
        apply_log_level(root)
        logger.info("an info")
    line, info = capsys.readouterr().err.splitlines()
    assert "settings.toml (" in line
    assert "; SPECTRAFIT_SHOW_DPI (" in line
    assert info == "an info"


# The display lists every setting, whatever is refused


@pytest.mark.parametrize(
    ("content", "variable", "argument", "named"),
    [
        ('[show]\ndpi = 0\ncolor = "never"\n', None, None, "spectrafit.toml [show]"),
        ("x=[", None, None, "spectrafit.toml"),
        ("", "abc", None, "SPECTRAFIT_SHOW_DPI"),
        ("", None, "show.dpi=0", "(argument)"),
    ],
    ids=["value", "file", "variable", "argument"],
)
def test_config_show_lists_all_settings_and_exits_78_for_a_refused_place(  # noqa: PLR0913, PLR0917  # pytest fixtures and parameters
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    capsys: pytest.CaptureFixture[str],
    content: str,
    variable: str | None,
    argument: str | None,
    named: str,
) -> None:
    (root / "spectrafit.toml").write_text(content, encoding="utf-8")
    if variable is not None:
        monkeypatch.setenv("SPECTRAFIT_SHOW_DPI", variable)
    given = [] if argument is None else ["--set", argument]
    assert run_cli(app, ["config", "show", "--project", str(root), *given]) == 78
    out, err = capsys.readouterr()
    assert [line.split(" = ")[0] for line in out.splitlines()] == list(STATES)
    assert "show.dpi = 300  (default: built-in default)" in out
    assert 'show.color = "auto"' in out
    (line,) = err.splitlines()
    assert named in line
    assert "is left out" in line
    assert run_cli(app, ["config", "show", "--project", str(root), "--json", *given]) == 78
    report = SettingsReport.model_validate_json(capsys.readouterr().out)
    assert report.of("show.dpi").value == 300


HUGE: Final = "0x" + "f" * 5000


@pytest.mark.parametrize(("value", "refused"), [(2**53, False), (2**53 + 1, True)])
def test_the_largest_integer_of_a_setting_is_its_boundary(value: int, *, refused: bool) -> None:
    if refused:
        with pytest.raises(SettingsError, match=f"a value of at most {2**53}"):
            effective_settings(arguments={"show.dpi": value})
    else:
        assert effective_settings(arguments={"show.dpi": value}).of("show.dpi").value == value


async def test_a_huge_integer_is_refused_the_ordinary_way_in_all_three_doors(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "spectrafit.toml").write_text(f"[show]\ndpi = {HUGE}\n", encoding="utf-8")
    assert run_cli(app, ["config", "show", "--project", str(root)]) == 78
    out, err = capsys.readouterr()
    assert len(out.splitlines()) == len(STATES)
    assert "show.dpi is outside its range" in err
    with pytest.raises(SettingsError, match=r"show\.dpi is outside its range"):
        sf.settings(project=sf.open_project(root))
    session = open_project(root, policy=PathPolicy.STRICT)
    async with Client(build_server(project=session), mode="auto") as client:
        with pytest.raises(MCPError, match=r"show\.dpi is outside its range"):
            await client.read_resource("spectrafit://project/settings")


def test_a_file_that_fails_while_it_is_read_is_left_out_like_any_refused_one(
    monkeypatch: pytest.MonkeyPatch, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A disk error after the file was opened, which no open check catches."""
    (root / "spectrafit.toml").write_text("[show]\ndpi = 7\n", encoding="utf-8")
    read = settings_module._read_file  # noqa: SLF001  the seam of the disk error

    def failing(path: Path, label: str) -> bytes | None:
        if label == "spectrafit.toml":
            message = "input/output error"
            raise OSError(message)
        return read(path, label)

    monkeypatch.setattr(settings_module, "_read_file", failing)
    assert run_cli(app, ["config", "show", "--project", str(root)]) == 78
    out, err = capsys.readouterr()
    assert "show.dpi = 300  (default: built-in default)" in out
    (line,) = err.splitlines()
    assert line.startswith("spectrafit.toml cannot be read; spectrafit.toml is left out.")
    assert colour_enabled(_Tty()) is True
    _bare_logging(monkeypatch)
    with warnings_on_stderr():
        apply_log_level(root)
    assert "left out of the settings: spectrafit.toml (" in capsys.readouterr().err


# Readers


def _imports_settings(node: ast.AST) -> bool:
    module = "spectrafit.project.settings"
    if isinstance(node, ast.ImportFrom):
        named = {f"{node.module}.{alias.name}" for alias in node.names}
        return node.module == module or module in named
    return isinstance(node, ast.Import) and module in {alias.name for alias in node.names}


@pytest.mark.structural
def test_only_the_known_modules_import_the_settings_and_read_them_by_a_literal_key() -> None:
    """A reader in another module, or one that composes its key, is noticed here.

    Not noticed: a composed comparison over ``report.settings`` inside a listed module.
    """
    source = REPO / "src" / "spectrafit"
    importers: set[str] = set()
    composed: list[str] = []
    for path in source.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        name = path.relative_to(source).as_posix()
        if any(_imports_settings(node) for node in ast.walk(tree)):
            importers.add(name)
        if name in {"cli/_theme.py", "project/settings.py"}:
            composed += [
                f"{name}:{node.lineno}"
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "of"
                and not isinstance(node.args[0], ast.Constant)
            ]
    assert importers == {
        "_facade.py",
        "cli/_adapter.py",
        "cli/_theme.py",
        "mcp/_adapter.py",
        "mcp/_resources.py",
        "mcp/_run_worker.py",
    }
    assert composed == []


def test_promote_code_takes_the_log_level_of_its_project(
    monkeypatch: pytest.MonkeyPatch, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = open_project(root, policy=PathPolicy.STRICT)
    step = ProposeCode(code="x = 1\n", missing_kind="probe_reader")
    commit_step(
        step,
        approval=HumanApproval(preview_digest=None),
        project=session,
        gate=None,
        door="library",
    )
    proposal_id = hashlib.sha256(b"x = 1\n").hexdigest()
    (root / "spectrafit.toml").write_text('[project]\nlog_level = "debug"\n', encoding="utf-8")
    logger = _bare_logging(monkeypatch)
    preview = promote.promote_preview

    def told(*args: object) -> object:
        logger.debug("from the preview")
        return preview(*args)  # ty: ignore[invalid-argument-type]  # passed through unchanged

    class _Input(io.StringIO):
        @override
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(promote, "promote_preview", told)
    monkeypatch.setattr(sys, "stdin", _Input("n\n"))
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    code = main(["project", "promote-code", proposal_id, "--to", "helper", "--project", str(root)])
    assert code == 77
    assert "from the preview" in capsys.readouterr().err
