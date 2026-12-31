"""Read-only MCP resources: stable and never writing.

This file covers the items that need no bound project: kernels, the method ids,
the tool status, the JSON schemas and the host info. The project
items are in `tests/test_mcp_project_resources.py`.
"""

import json
import os
import typing
from pathlib import Path
from typing import Final, Literal

import pytest
from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport
from fastmcp.exceptions import MCPError

import spectrafit
from spectrafit.mcp import build_server
from spectrafit.model.catalogue import COMPONENT_CLASSES, kernel_catalogue
from spectrafit.model.components import ComponentModel
from spectrafit.project.registry import REGISTRY, STATE_REGISTRY
from spectrafit.report.method_ids import method_ids

pytestmark = [pytest.mark.anyio]

type Mode = Literal["legacy", "auto"]
ROOT: Final = Path(spectrafit.__file__).resolve().parents[2]
STATIC_URIS: Final = (
    "spectrafit://expressions/ascii-names",
    "spectrafit://host_info",
    "spectrafit://model/kernels",
    "spectrafit://report/methods",
    "spectrafit://schema/documents",
    "spectrafit://server/tool-status",
)
UNBOUND_URIS: Final = (
    "spectrafit://expressions/ascii-names",
    "spectrafit://host_info",
    "spectrafit://model/kernels",
    "spectrafit://project/operations",
    "spectrafit://project/proposals",
    "spectrafit://project/recipes",
    "spectrafit://project/runs",
    "spectrafit://project/settings",
    "spectrafit://project/status",
    "spectrafit://report/methods",
    "spectrafit://report/methods-facts",
    "spectrafit://schema/documents",
    "spectrafit://server/tool-status",
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(params=["legacy", "auto"])
def mode(request: pytest.FixtureRequest) -> Mode:
    return "legacy" if request.param == "legacy" else "auto"


async def _text(client: Client[FastMCPTransport], uri: str) -> str:
    (content,) = await client.read_resource(uri)
    return str(getattr(content, "text", ""))


async def test_the_unbound_server_lists_the_resources_of_its_items(mode: Mode) -> None:
    async with Client(build_server(), mode=mode) as client:
        listed = {str(r.uri) for r in await client.list_resources()}
        templates = {t.uri_template for t in await client.list_resource_templates()}
    assert listed == set(UNBOUND_URIS)
    assert templates == {"spectrafit://schema/documents/{item}"} | {
        f"spectrafit://{prefix}/result/{{content_id}}/{{page}}"
        for prefix in ("read", "prep", "model", "fit", "assess", "show", "report", "project")
    } | {
        f"spectrafit://{prefix}/output-schema/{{tool}}"
        for prefix in ("read", "prep", "model", "fit", "assess", "show", "report", "project")
    }


async def test_reading_a_resource_twice_gives_equal_content(mode: Mode) -> None:
    async with Client(build_server(), mode=mode) as client:
        for uri in (*STATIC_URIS, "spectrafit://schema/documents/raw_signal"):
            assert await _text(client, uri) == await _text(client, uri)


@pytest.mark.structural
async def test_each_schema_resource_equals_the_committed_file(mode: Mode) -> None:
    async with Client(build_server(), mode=mode) as client:
        index = json.loads(await _text(client, "spectrafit://schema/documents"))
        assert [entry["doc_type"] for entry in index] == [m.DOC_TYPE for m in REGISTRY.types()]
        committed = sorted(p.name for p in (ROOT / "schemas").glob("*.schema.json"))
        # the two types of the project folder itself have a schema, but no door lists them
        internal = {model.DOC_TYPE for model in STATE_REGISTRY.types()}
        listed = {entry["doc_type"] for entry in index}
        assert internal == {"project_manifest", "step"}
        assert committed == sorted(f"{name}.schema.json" for name in listed | internal)
        assert not listed & internal
        for entry in index:
            served = await _text(client, entry["uri"])
            path = ROOT / "schemas" / f"{entry['doc_type']}.schema.json"
            assert served.encode() == path.read_bytes()


@pytest.mark.parametrize("item", ["no_such_type", "x" * 10_000, "../raw_signal"])
async def test_an_unknown_schema_id_is_refused_with_a_bounded_echo(item: str) -> None:
    async with Client(build_server(), mode="legacy") as client:
        with pytest.raises(MCPError) as caught:
            await client.read_resource(f"spectrafit://schema/documents/{item}")
    assert len(str(caught.value)) < 400
    assert "x" * 200 not in str(caught.value)


async def test_the_kernel_resource_lists_every_component_kind(mode: Mode) -> None:
    async with Client(build_server(), mode=mode) as client:
        kernels = json.loads(await _text(client, "spectrafit://model/kernels"))
    assert [k["kind"] for k in kernels] == [entry.kind for entry in kernel_catalogue()]
    gaussian = next(k for k in kernels if k["kind"] == "gaussian")
    assert gaussian["parameters"] == ["amplitude", "center", "sigma"]
    assert gaussian["role"] == "peak"
    edges = {k["kind"]: k["role"] for k in kernels if k["kind"] in {"arctan_step", "erfc_step"}}
    assert edges == {"arctan_step": "edge", "erfc_step": "edge"}
    voigt = next(k for k in kernels if k["kind"] == "true_voigt")
    assert voigt["method_id"] == "lineshape-true-voigt"


def test_the_component_list_equals_the_union() -> None:
    assert typing.get_args(ComponentModel.__value__) == COMPONENT_CLASSES


@pytest.mark.structural
def test_the_method_resource_holds_every_marker_in_the_source() -> None:
    import ast  # noqa: PLC0415  # only this test reads the source

    found: set[str] = set()
    for path in (ROOT / "src" / "spectrafit").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            targets = (
                [node.target]
                if isinstance(node, ast.AnnAssign)
                else node.targets
                if isinstance(node, ast.Assign)
                else []
            )
            value = getattr(node, "value", None)
            if any(isinstance(t, ast.Name) and t.id == "METHOD_ID" for t in targets) and (
                isinstance(value, ast.Constant) and isinstance(value.value, str)
            ):
                found.add(value.value)
    assert {entry.method_id for entry in method_ids()} == found


async def test_the_method_resource_names_ids_and_summaries(mode: Mode) -> None:
    async with Client(build_server(), mode=mode) as client:
        methods = json.loads(await _text(client, "spectrafit://report/methods"))
    ids = [m["method_id"] for m in methods]
    assert ids == sorted(ids)
    assert "t0-svd-covariance" in ids
    assert all(m["summary"] for m in methods)


async def test_host_info_reports_cores_and_the_core_build(mode: Mode) -> None:
    async with Client(build_server(), mode=mode) as client:
        info = json.loads(await _text(client, "spectrafit://host_info"))
    assert info["cores"] == os.process_cpu_count()
    assert info["core_build_sha"] is None
