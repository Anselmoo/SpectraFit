"""`sf config show` names a variable that begins like a setting and that nothing reads.

The command line, Python and the settings resource of the MCP server give the same names, and
none of them gives a value: a misspelled variable may hold anything.
"""

import ast
import json
import os
from pathlib import Path
from typing import Final

import pytest
import spectrafit_core
from fastmcp import Client
from hypothesis import given
from hypothesis import strategies as st
from tests.test_settings_state import root, user_folder

from spectrafit import _facade as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.mcp import build_server
from spectrafit.project.session import open_project
from spectrafit.project.settings import (
    DECLARATIONS,
    OTHER_VARIABLES,
    SettingsReport,
    effective_settings,
)
from spectrafit.steps.paths import PathPolicy

__all__ = ["root", "user_folder"]

pytestmark = [
    pytest.mark.anyio,
]
REPO: Final = Path(__file__).parents[1]
PLANTED: Final = "a-value-nobody-may-see"
ENDS: Final = "is set, but SpectraFit reads no variable of this name"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def _no_variable_from_outside(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start without the variables of the developer's shell; names only are looked at."""
    for name in tuple(os.environ):
        if name.upper().startswith("SPECTRAFIT_"):
            monkeypatch.delenv(name)


async def test_every_door_names_a_misspelled_variable_and_never_its_value(
    monkeypatch: pytest.MonkeyPatch, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    names = ("SPECTRAFIT_PROYECT", "SPECTRAFIT_SHOW_DPII", "SPECTRAFIT_SHWO_DPI", "spectrafit_x")
    for name in reversed(names):
        monkeypatch.setenv(name, PLANTED)
    lines = [f"{name} {ENDS}" for name in names]
    assert run_cli(app, ["config", "show", "--project", str(root)]) == codes.OK
    out, err = capsys.readouterr()
    assert (out.splitlines()[len(DECLARATIONS) :], err) == (lines, "")
    assert run_cli(app, ["config", "show", "--project", str(root), "--json"]) == codes.OK
    in_json = capsys.readouterr().out
    assert json.loads(in_json)["unknown_variables"] == list(names)
    session = open_project(root, policy=PathPolicy.STRICT)
    async with Client(build_server(project=session), mode="auto") as client:
        (content,) = await client.read_resource("spectrafit://project/settings")
    by_agent = str(getattr(content, "text", ""))
    in_python = sf.settings(project=sf.open_project(root))
    assert SettingsReport.model_validate_json(by_agent) == in_python
    assert SettingsReport.model_validate_json(in_json) == in_python
    assert in_python.lines() == tuple(out.splitlines())
    assert PLANTED not in out + in_json + by_agent + repr(in_python)


def test_no_variable_the_package_reads_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Also one that is read and then ignored, as that of a default of the fit step."""
    monkeypatch.setenv("SPECTRAFIT_SHOW_COLOR", "never")
    monkeypatch.setenv("SPECTRAFIT_FIT_KIND", "lm")
    for name in OTHER_VARIABLES - {"SPECTRAFIT_HOME"}:
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("SPECTRA_FIT_SHOW_DPI", "x")
    monkeypatch.setenv("MY_SPECTRAFIT_SHOW_DPI", "x")
    report = effective_settings()
    assert report.unknown_variables == ()
    assert len(report.lines()) == len(DECLARATIONS)


@pytest.mark.structural
def test_the_other_variables_are_those_the_package_names() -> None:
    settings = {decl.variable for decl in DECLARATIONS}
    named = {
        node.value
        for path in (REPO / "src" / "spectrafit").rglob("*.py")
        if path.name != "settings.py"
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.startswith("SPECTRAFIT_")
        and node.value.isupper()
        and node.value != "SPECTRAFIT_"
        and " " not in node.value
    }
    end_of_a_shell_text = {"SPECTRAFIT_JSON"}
    read_by_the_engine = {"SPECTRAFIT_PROFILE"}
    assert (named - settings - end_of_a_shell_text) | read_by_the_engine == OTHER_VARIABLES


@pytest.mark.structural
def test_the_variable_the_engine_reads_is_not_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine is a compiled library, so its variable is in no Python file of the package."""
    files = Path(spectrafit_core.__file__).parent.glob("_core.*")
    (library,) = (path for path in files if path.suffix != ".pyi")
    assert b"SPECTRAFIT_PROFILE" in library.read_bytes()
    monkeypatch.setenv("SPECTRAFIT_PROFILE", "0")
    assert effective_settings().unknown_variables == ()


@pytest.mark.parametrize(
    ("name", "shown"),
    [
        ("SPECTRAFIT_" + "A" * 69, "SPECTRAFIT_" + "A" * 69),
        ("SPECTRAFIT_" + "A" * 70, repr("SPECTRAFIT_" + "A" * 69)),
        ("SPECTRAFIT_A\nB", r"'SPECTRAFIT_A\nB'"),
        ("SPECTRAFIT_A\udcff", r"'SPECTRAFIT_A\udcff'"),
    ],
    ids=["80 characters", "81 characters", "a line break", "undecodable bytes"],
)
def test_a_name_is_one_short_line_that_can_be_printed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], name: str, shown: str
) -> None:
    monkeypatch.setenv(name, PLANTED)
    assert run_cli(app, ["config", "show"]) == codes.OK
    assert capsys.readouterr().out.splitlines()[-1] == f"{shown} {ENDS}"
    assert run_cli(app, ["config", "show", "--json"]) == codes.OK
    assert json.loads(capsys.readouterr().out)["unknown_variables"] == [shown]


def test_a_report_without_the_field_still_opens() -> None:
    """A report written before says nothing about variables."""
    assert SettingsReport.model_validate_json('{"settings": []}').unknown_variables == ()


@given(tail=st.text(st.sampled_from("ABCDEFGHIJKLMNOPQRSTUVWXYZ_"), max_size=30))
def test_a_name_is_unknown_exactly_when_nothing_reads_it(tail: str) -> None:
    name = f"SPECTRAFIT_{tail}"
    read = {decl.variable for decl in DECLARATIONS} | OTHER_VARIABLES
    with pytest.MonkeyPatch.context() as patch:
        if name not in read:
            patch.setenv(name, PLANTED)
        assert effective_settings().unknown_variables == (() if name in read else (name,))
