"""A missing optional extra fails the same way in CLI and notebook as MCP reports it.

The `hdf5` extra stands for all: its step (the one registered step with
``requires_extra == "hdf5"``) runs from the notebook facade and from `sf` with the import of
``h5py`` blocked, and both raise the one typed `Hdf5ExtraMissingError`, with the install hint the
MCP status resource gives for the tool that the same block hides.
"""

import sys
import tomllib
import typing
from pathlib import Path

import pytest
from fastmcp import Client

import spectrafit
from spectrafit.assess.datatree import ArvizExtraMissingError
from spectrafit.cli import app, run_cli
from spectrafit.cli._exit_codes import EXIT_CODES, UNAVAILABLE
from spectrafit.errors import SpectraFitError
from spectrafit.fitting.doe import ScipyExtraMissingError
from spectrafit.mcp import build_server
from spectrafit.mcp._models import ToolStatus
from spectrafit.modules.image_start import ImageExtraMissingError
from spectrafit.notebook.marimo import MarimoExtraMissingError
from spectrafit.project.session import PROJECT_ENV, init_project, open_project
from spectrafit.reading.nexus import Hdf5ExtraMissingError
from spectrafit.reading.pdf_tables import PdfExtraMissingError
from spectrafit.report.orient import PolarsExtraMissingError, PyarrowExtraMissingError
from spectrafit.steps import Step, registered_steps
from spectrafit.steps.extras import Extra
from spectrafit.steps.paths import PathPolicy

STATUS_URI = "spectrafit://server/tool-status"
HINT = "pip install 'spectrafit[hdf5]'"

EXTRA_ERRORS: dict[Extra, type[SpectraFitError]] = {
    "arviz": ArvizExtraMissingError,
    "doe": ScipyExtraMissingError,
    "hdf5": Hdf5ExtraMissingError,
    "image": ImageExtraMissingError,
    "marimo": MarimoExtraMissingError,
    "pdf": PdfExtraMissingError,
    "polars": PolarsExtraMissingError,
    "pyarrow": PyarrowExtraMissingError,
}
"""One row per declared extra: the typed error its feature raises when the extra is missing."""


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def no_h5py(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "h5py", None)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    folder = tmp_path / "project"
    folder.mkdir()
    init_project(folder)
    (folder / "scan.h5").write_bytes(b"\x89HDF\r\n\x1a\n")
    return folder


def _hdf5_steps() -> tuple[type[Step], ...]:
    return tuple(cls for cls in registered_steps() if cls.requires_extra == "hdf5")


def _hdf5_step() -> type[Step]:
    found = _hdf5_steps()
    assert len(found) == 1, f"expected one registered step behind the hdf5 extra, got {found}"
    return found[0]


def _facade_error(folder: Path) -> Hdf5ExtraMissingError:
    step_cls = _hdf5_step()
    session = open_project(folder, policy=PathPolicy.LOCATE)
    with pytest.raises(Hdf5ExtraMissingError) as raised:
        getattr(spectrafit, step_cls.kind)(path="scan.h5", project=session)
    return raised.value


@pytest.mark.usefixtures("no_h5py")
def test_the_notebook_raises_the_typed_error_with_the_install_command(project: Path) -> None:
    error = _facade_error(project)
    assert HINT in error.next_step
    assert "hdf5" in error.problem


@pytest.mark.usefixtures("no_h5py")
@pytest.mark.structural
def test_the_cli_fails_with_the_same_line_and_the_code_of_that_class(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    error = _facade_error(project)
    command = _hdf5_step().kind.replace("_", "-")
    code = run_cli(app, ["read", command, "--path", "scan.h5", "--project", str(project)])
    err = capsys.readouterr().err
    key = (Hdf5ExtraMissingError.__module__, Hdf5ExtraMissingError.__qualname__)
    assert (code, err) == (EXIT_CODES[key], f"{error}\n")
    assert code == UNAVAILABLE


@pytest.mark.anyio
@pytest.mark.usefixtures("no_h5py")
async def test_mcp_hides_the_tool_and_names_the_extra_with_the_same_hint(project: Path) -> None:
    step_cls = _hdf5_step()
    async with Client(build_server(steps=(step_cls,))) as client:
        names = {str(tool.name) for tool in await client.list_tools()}
        (content,) = await client.read_resource(STATUS_URI)
    status = ToolStatus.model_validate_json(str(getattr(content, "text", "")))
    assert names == set()
    assert status.missing_extras == ("hdf5",)
    assert {item.next_step for item in status.hidden_tools} == {_facade_error(project).next_step}


@pytest.mark.usefixtures("no_h5py")
def test_help_still_lists_the_command_marked_as_needing_the_extra(
    capsys: pytest.CaptureFixture[str],
) -> None:
    command = _hdf5_step().kind.replace("_", "-")
    code = run_cli(app, ["read", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert code == 0
    assert command in out
    assert "needs the hdf5 extra" in out


def test_with_h5py_the_step_explains_the_file(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    folder = tmp_path / "project"
    folder.mkdir()
    init_project(folder)
    with h5py.File(folder / "scan.h5", "w") as handle:
        handle.create_dataset("signal", data=[1.0, 2.0, 3.0])
    session = open_project(folder, policy=PathPolicy.LOCATE)
    explained = getattr(spectrafit, _hdf5_step().kind)(path="scan.h5", project=session)
    assert "signal" in explained.model_dump_json()


@pytest.mark.parametrize("extra", typing.get_args(Extra.__value__))
@pytest.mark.structural
def test_every_declared_extra_has_a_row_whose_error_exits_unavailable(extra: Extra) -> None:
    error = EXTRA_ERRORS[extra]
    assert EXIT_CODES[(error.__module__, error.__qualname__)] == UNAVAILABLE


@pytest.mark.structural
def test_a_new_extra_without_a_row_fails() -> None:
    pyproject = Path(spectrafit.__file__).resolve().parents[2] / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    assert set(declared["optional-dependencies"]) == set(EXTRA_ERRORS)
    assert set(typing.get_args(Extra.__value__)) == set(EXTRA_ERRORS)
