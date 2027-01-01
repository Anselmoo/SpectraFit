"""A warning kind this app does not know reaches the command line and MCP.

The real engine fits; only its answer gains one warning of a kind no pinned wheel sends, as a
newer spectrafit-core would add it. Both doors must end normally and show core's own kind and
sentence.
"""

import json
from pathlib import Path
from typing import Final

import pytest
import spectrafit_core
from fastmcp import Client
from mcp_types import TextResourceContents
from tests.prep_signals import raw
from tests.test_seed_step_door import X, spectrum, template

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.mcp import build_server
from spectrafit.mcp._bounds import ResultPage
from spectrafit.project.hashing import ContentHash
from spectrafit.project.session import init_project, open_project
from spectrafit.steps.paths import PathPolicy

pytestmark = [pytest.mark.anyio]

KIND: Final = "a_kind_of_a_newer_core"
SAID: Final = "the newer core has something to say"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def _newer_core(monkeypatch: pytest.MonkeyPatch) -> None:
    real = spectrafit_core.fit

    def fit(
        graph: spectrafit_core.FitGraph,
        data: spectrafit_core.MeasurementData,
        options: spectrafit_core.FitOptions,
    ) -> spectrafit_core.FitResult:
        result = real(graph, data, options)
        said = spectrafit_core.ResultWarning.model_construct(kind=KIND, message=SAID)
        return result.model_copy(update={"warnings": [*result.warnings, said]})

    monkeypatch.setattr(spectrafit_core, "fit", fit)


@pytest.fixture
def stored(tmp_path: Path) -> tuple[Path, ContentHash]:
    """Store one raw signal in a fresh project.

    Returns:
        tuple[Path, ContentHash]: The project folder and the id of the signal.
    """
    root = tmp_path / "project"
    root.mkdir()
    init_project(root)
    return root, sf.open_project(root).store.put(raw(X, spectrum()))


def test_the_command_line_shows_it_and_ends_normally(
    stored: tuple[Path, ContentHash], capsys: pytest.CaptureFixture[str]
) -> None:
    root, source = stored
    argv = ["fit", "fit", "--yes", "--project", str(root), "--source", source]
    argv += ["--model", template().model_dump_json()]
    assert run_cli(app, argv) == codes.OK
    shown = " ".join(capsys.readouterr().out.split())
    assert f"{KIND}: {SAID}" in shown
    assert run_cli(app, [*argv, "--json"]) == codes.OK
    outcome = json.loads(capsys.readouterr().out)["outcome"]
    assert outcome["success"]
    assert {"kind": "other", "engine_kind": KIND, "message": SAID, "parameters": []} in outcome[
        "warnings"
    ]


async def test_the_mcp_tool_shows_it_and_ends_normally(stored: tuple[Path, ContentHash]) -> None:
    root, source = stored
    session = open_project(root, policy=PathPolicy.STRICT)
    step = {"source": source, "model": json.loads(template().model_dump_json())}
    async with Client(build_server(project=session)) as client:
        done = await client.call_tool("fit_fit", {"step": step})
        summary = done.structured_content
        assert summary is not None
        count, uri = summary["n_pages"], summary["uri"]
        assert isinstance(count, int)
        assert isinstance(uri, str)
        pages: list[ResultPage] = []
        for number in range(count):
            (page,) = await client.read_resource(uri.replace("{page}", str(number)))
            assert isinstance(page, TextResourceContents)
            pages.append(ResultPage.model_validate_json(page.text))
    assert pages[0].head["/outcome/success"] is True
    said = {p.path: p.values[0] for read in pages for p in read.slices if not p.array}
    (kind_at,) = [path for path, value in said.items() if value == KIND and "/outcome/" in path]
    warning = kind_at.removesuffix("/engine_kind")
    assert said[f"{warning}/kind"] == "other"
    assert said[f"{warning}/message"] == SAID
