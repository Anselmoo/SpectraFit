"""The MCP adapter parses its arguments without argparse.

- Importing `spectrafit.mcp._adapter` in a fresh interpreter runs no `import argparse` of a
  `spectrafit` module: no module of `src/` imports argparse. The
  check records the importer of each request, not `sys.modules`, because a dependency of
  FastMCP (`pydantic_settings`) imports argparse itself.
- The server arguments parse as argparse would parse them. The table below was recorded from an
  argparse parser (`add_help=False`, `exit_on_error=False`, `--project`, `--units` with
  `action="append"`, `parse_known_args`): `=` forms, unique prefixes (`--p`, `--unit`), the last
  `--project` wins, `--units` collects; a value that starts with `-` is taken only if it is `-`, a
  negative number or contains a space. Every other argv, `--help` and `-h` included, is refused with
  the one "takes only" binding error.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import spectrafit
from spectrafit.mcp import _adapter
from spectrafit.project.session import ProjectBindingError

_SRC = Path(spectrafit.__file__).resolve().parents[1]
_TAKES_ONLY = (
    "the server takes only --project <folder>, --units <prefix,...>, --output-schemas and "
    "--allow-agent-commits"
)


_PROBE = """
import builtins, sys
importers = set()
original = builtins.__import__
def recording(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "argparse" or name.startswith("argparse."):
        importers.add((globals or {}).get("__name__", "?"))
    return original(name, globals, locals, fromlist, level)
builtins.__import__ = recording
import spectrafit.mcp._adapter as adapter
print(adapter.__file__)
print(",".join(sorted(importers)))
"""


@pytest.mark.structural
def test_importing_the_adapter_imports_argparse_from_no_spectrafit_module() -> None:
    env = {**os.environ, "PYTHONPATH": str(_SRC)}
    done = subprocess.run(  # noqa: S603  fixed interpreter and argument list, no shell
        [sys.executable, "-c", _PROBE], capture_output=True, text=True, check=True, env=env
    )
    module_file, importers = [*done.stdout.splitlines(), ""][:2]
    assert Path(module_file).resolve().is_relative_to(_SRC)
    ours = [name for name in importers.split(",") if name.split(".")[0] == "spectrafit"]
    assert ours == []


@pytest.fixture
def raw_args(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass the parsed `--project` and `--units` values through unchanged.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replaces the binding and the unit selection.
    """
    monkeypatch.setattr(_adapter, "_bound_session", lambda value: value)
    monkeypatch.setattr(_adapter, "parse_units", tuple)


_ACCEPTED: list[tuple[list[str], str | None, tuple[str, ...] | None]] = [
    ([], None, None),
    (["--project", "a"], "a", None),
    (["--project=a"], "a", None),
    (["--project", ""], "", None),
    (["--project="], "", None),
    (["--project", "a", "--project", "b"], "b", None),
    (["--project=a=b"], "a=b", None),
    (["--project", "a=b"], "a=b", None),
    (["--project", "a b"], "a b", None),
    (["--proj", "a"], "a", None),
    (["--p", "a"], "a", None),
    (["--pr=a"], "a", None),
    (["--project", "-"], "-", None),
    (["--project", "-1"], "-1", None),
    (["--project", "-1.5"], "-1.5", None),
    (["--project", "-.5"], "-.5", None),
    (["--project", "-x y"], "-x y", None),
    (["--project", "-a=b c"], "-a=b c", None),
    (["--project", "--x y"], "--x y", None),
    (["--project=--units"], "--units", None),
    (["--units", "fit"], None, ("fit",)),
    (["--units=fit"], None, ("fit",)),
    (["--units="], None, ("",)),
    (["--units", "fit", "--units", "prep"], None, ("fit", "prep")),
    (["--u", "fit"], None, ("fit",)),
    (["--unit=fit"], None, ("fit",)),
    (["--units", "-"], None, ("-",)),
    (["--units", "-1"], None, ("-1",)),
    (["--units", "--project x"], None, ("--project x",)),
    (["--project=a", "--units=fit"], "a", ("fit",)),
    (["--units", "fit", "--p", "a", "--u=prep"], "a", ("fit", "prep")),
    (["--project", "-1", "--units", "-2"], "-1", ("-2",)),
]

_REFUSED: list[list[str]] = [
    ["--project"],
    ["--units"],
    ["--pro"],
    ["--project", "--units", "fit"],
    ["--units", "--project", "a"],
    ["--project", "-x"],
    ["--project", "-x", "y"],
    ["--project", "-1e3"],
    ["--project", "-1."],
    ["--project", "-a=b"],
    ["--project", "--"],
    ["--p", "--"],
    ["--units", "---"],
    ["--project", "--p=a b"],
    ["--project", "--project=x y"],
    ["--help"],
    ["-h"],
    ["x"],
    ["-"],
    ["--unknown"],
    ["--"],
    ["--", "x"],
    ["--", "--project", "a"],
    ["--project", "a", "--"],
    ["--project", "a", "extra"],
    ["--Project", "a"],
    ["--projects", "a"],
    ["-p", "a"],
    ["-project", "a"],
    ["---project", "a"],
    ["--=x"],
]


@pytest.mark.usefixtures("raw_args")
@pytest.mark.parametrize(("argv", "project", "units"), _ACCEPTED)
def test_accepted_arguments_parse_as_under_argparse(
    argv: list[str], project: str | None, units: tuple[str, ...] | None
) -> None:
    assert _adapter._server_args(argv) == (project, units)  # noqa: SLF001  the parser under test


@pytest.mark.usefixtures("raw_args")
@pytest.mark.parametrize("argv", _REFUSED)
def test_refused_arguments_raise_the_one_binding_error(argv: list[str]) -> None:
    with pytest.raises(ProjectBindingError, match="takes only") as refused:
        _adapter._server_args(argv)  # noqa: SLF001  the parser under test
    assert _TAKES_ONLY in str(refused.value)


@pytest.mark.parametrize("argv", [["--help"], ["-h"]])
def test_help_is_no_option_and_exits_78_on_stderr(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)
    monkeypatch.setattr("fastmcp.FastMCP.run", lambda _self: pytest.fail("must not serve"))
    with pytest.raises(SystemExit) as stopped:
        _adapter.serve(argv)
    assert stopped.value.code == 78
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("spectrafit mcp: the server takes only --project")
