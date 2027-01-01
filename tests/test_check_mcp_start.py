"""The start of the MCP server is judged by the tools it lists."""

import shutil
import sys
import sysconfig
from pathlib import Path

import pytest

from tools import check_mcp_start

pytestmark = pytest.mark.terminal_output

_SERVER = """\
#!{python}
from fastmcp import FastMCP

server = FastMCP("planted")


@server.tool
def {name}({arguments}) -> str:
    return "done"


server.run(show_banner=False)
"""


def _plant(folder: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    program = folder / "sf"
    program.write_text(text, encoding="utf-8")
    program.chmod(0o755)
    monkeypatch.setattr(shutil, "which", lambda _name, path: str(program) if path else None)


def test_the_server_of_this_environment_starts(capfd: pytest.CaptureFixture[str]) -> None:
    assert check_mcp_start.main() == 0

    assert "the server started and has " in capfd.readouterr().out


def test_a_unit_without_a_tool_and_a_tool_without_arguments_are_problems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    text = _SERVER.format(python=sys.executable, name="read_nothing", arguments="")
    _plant(tmp_path, monkeypatch, text)

    assert check_mcp_start.main() == 1

    printed = capfd.readouterr().err
    assert "the unit fit has no tool" in printed
    assert "the unit read has no tool" not in printed
    assert "read_nothing does not describe its arguments" in printed


def test_a_server_that_ends_at_once_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _plant(tmp_path, monkeypatch, f"#!{sys.executable}\nraise SystemExit(3)\n")

    with pytest.raises(Exception, match=r"(?i)clos|connect|initial"):
        check_mcp_start.main()


def test_an_environment_without_the_program_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sysconfig, "get_path", lambda _name: str(tmp_path))

    assert check_mcp_start.main() == 1

    assert "no program sf" in capfd.readouterr().err
