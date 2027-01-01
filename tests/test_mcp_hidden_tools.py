"""Tools whose optional extra is missing are hidden, with the reason in a resource.

This is shown on a step made for the test, whose extra is made missing or present by replacing the
module list of that extra, independent of the installed extras; the registered step behind the
`hdf5` extra is tested in `tests/test_missing_extras.py`.
"""

import tomllib
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar, Literal, override

import pytest
from fastmcp import Client
from pydantic import BaseModel

import spectrafit
from spectrafit.mcp import build_server
from spectrafit.mcp._generator import hidden_tools
from spectrafit.mcp._models import HiddenToolStatus, ToolStatus
from spectrafit.steps import Door, FetchDocument, Step, registered_steps
from spectrafit.steps import extras as extras_module
from spectrafit.steps.extras import EXTRA_MODULES, Extra, extra_available

pytestmark = [pytest.mark.anyio]

STATUS_URI = "spectrafit://server/tool-status"
type Mode = Literal["legacy", "auto"]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(params=["legacy", "auto"])
def mode(request: pytest.FixtureRequest) -> Mode:
    return "legacy" if request.param == "legacy" else "auto"


class _Report(BaseModel):
    pages: int


class _PlantedPdfStep(Step):
    unit = "read"
    kind = "planted_tables"
    summary = "Read planted tables."
    output_model = _Report
    requires_extra: ClassVar[Extra | None] = "pdf"

    pages: int

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Report:
        return _Report(pages=self.pages)


class _PlainStep(Step):
    unit = "read"
    kind = "planted_plain"
    summary = "A step without an extra."
    output_model = _Report

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Report:
        return _Report(pages=0)


GATING: tuple[Extra, ...] = tuple(
    sorted({cls.requires_extra for cls in registered_steps() if cls.requires_extra is not None})
)
"""The optional extras that gate a registered step, so a tool of the server."""


def _plant_extra(
    monkeypatch: pytest.MonkeyPatch, modules: tuple[str, ...], extra: Extra = "pdf"
) -> None:
    planted = MappingProxyType({**EXTRA_MODULES, extra: modules})
    monkeypatch.setattr(extras_module, "EXTRA_MODULES", planted)


@pytest.fixture
def missing(monkeypatch: pytest.MonkeyPatch) -> None:
    _plant_extra(monkeypatch, ("spectrafit_planted_module_that_is_not_installed",))


@pytest.fixture
def installed(monkeypatch: pytest.MonkeyPatch) -> None:
    _plant_extra(monkeypatch, ("json",))


async def _names_and_status(mode: Mode) -> tuple[set[str], ToolStatus]:
    async with Client(build_server(steps=(_PlantedPdfStep, _PlainStep)), mode=mode) as client:
        names: set[str] = {str(tool.name) for tool in await client.list_tools()}
        (content,) = await client.read_resource(STATUS_URI)
    return names, ToolStatus.model_validate_json(str(getattr(content, "text", "")))


@pytest.mark.usefixtures("missing")
async def test_without_the_extra_its_tools_are_hidden_and_named_in_the_status(
    mode: Mode,
) -> None:
    names, status = await _names_and_status(mode)
    assert {"read_planted_plain", "read_planted_plain_commit"} <= names
    assert not {n for n in names if n.startswith("read_planted_tables")}
    assert status.missing_extras == ("pdf",)
    step = "install the extra: pip install 'spectrafit[pdf]'"
    assert status.hidden_tools == (
        HiddenToolStatus(tool="read_planted_tables", extra="pdf", next_step=step),
        HiddenToolStatus(tool="read_planted_tables_commit", extra="pdf", next_step=step),
    )
    assert status.listed_tools == len(names)


async def _registered_tools() -> tuple[set[str], ToolStatus]:
    async with Client(build_server()) as client:
        names: set[str] = {str(tool.name) for tool in await client.list_tools()}
        (content,) = await client.read_resource(STATUS_URI)
    return names, ToolStatus.model_validate_json(str(getattr(content, "text", "")))


@pytest.mark.parametrize("extra", GATING)
async def test_without_a_gating_extra_the_server_lists_none_of_its_tools(
    extra: Extra, monkeypatch: pytest.MonkeyPatch
) -> None:
    gated = [cls for cls in registered_steps() if cls.requires_extra == extra]
    _plant_extra(monkeypatch, ("json",), extra)
    with_extra, _ = await _registered_tools()
    _plant_extra(monkeypatch, ("spectrafit_planted_module_that_is_not_installed",), extra)
    without_extra, status = await _registered_tools()
    hidden = with_extra - without_extra
    assert without_extra < with_extra
    assert {name for name in hidden if not name.endswith("_commit")} == {
        f"{cls.unit}_{cls.kind}" for cls in gated
    }
    assert extra in status.missing_extras
    named = {item.tool for item in status.hidden_tools if item.extra == extra}
    assert named == hidden


def test_hdf5_is_an_extra_that_gates_a_tool() -> None:
    assert "hdf5" in GATING  # the parametrised test above runs on a real extra


@pytest.mark.usefixtures("installed")
async def test_with_the_extra_the_tools_are_listed_and_none_is_hidden(mode: Mode) -> None:
    names, status = await _names_and_status(mode)
    assert {"read_planted_tables", "read_planted_tables_commit"} <= names
    assert status.missing_extras == ()
    assert status.hidden_tools == ()


def test_every_registered_step_is_listed_in_this_environment() -> None:
    assert hidden_tools(registered_steps()) == ()


def test_an_extra_counts_only_when_every_module_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    _plant_extra(monkeypatch, ("json", "spectrafit_planted_module_that_is_not_installed"))
    assert extra_available("pdf") is False
    _plant_extra(monkeypatch, ("json", "os"))
    assert extra_available("pdf") is True


@pytest.mark.structural
def test_every_declared_extra_names_its_modules() -> None:
    pyproject = Path(spectrafit.__file__).resolve().parents[2] / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    assert set(EXTRA_MODULES) == set(declared["optional-dependencies"])
    assert all(EXTRA_MODULES[extra] for extra in EXTRA_MODULES)
