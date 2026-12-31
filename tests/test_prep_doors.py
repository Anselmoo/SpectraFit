"""The four steps reach the MCP door and TOML as typed steps, with no logic of their own."""

import numpy as np
import pytest
from fastmcp import Client
from tests.agent_proposals import committed, file_tool_proposal
from tests.prep_signals import raw

from spectrafit.mcp import build_server
from spectrafit.prep.mask import Mask
from spectrafit.prep.merge import Merge
from spectrafit.prep.regrid import Regrid
from spectrafit.prep.smooth import Smooth
from spectrafit.prep.union import PREP_STEP, load_step_toml
from spectrafit.project import RawSignal
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.hashing import plan_hash
from spectrafit.project.session import ProjectSession

pytestmark = [
    pytest.mark.anyio,
]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _scan(seed: int) -> RawSignal:
    values = np.random.default_rng(seed).normal(0.0, 1.0, 40)
    return raw(np.arange(40.0), values, np.ones(40))


async def test_mcp_lists_every_step_as_a_view_and_a_commit_tool(
    mcp_project: ProjectSession,
) -> None:
    server = build_server(project=mcp_project)
    async with Client(server) as client:
        names = {tool.name for tool in await client.list_tools()}
    kinds = ("mask", "smooth", "regrid", "merge")
    assert {f"prep_{kind}" for kind in kinds} | {f"prep_{kind}_commit" for kind in kinds} <= names


async def test_mcp_previews_and_commits_each_step(mcp_project: ProjectSession) -> None:
    store = mcp_project.store
    first, second = store.put(_scan(1)), store.put(_scan(2))
    steps = {
        "mask": {
            "source": first,
            "methods": [{"method": "value_range", "hi": 1.0}],
            "reason": "clip",
        },
        "smooth": {"source": first, "method": {"method": "gaussian", "sigma_points": 1.5}},
        "regrid": {
            "source": first,
            "method": "bin_mean",
            "target": {"kind": "factor", "factor": [4]},
        },
        "merge": {"sources": [first, second], "weighting": "equal"},
    }
    server = build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True))
    async with Client(server) as client:
        for kind, step in steps.items():
            view = await client.call_tool(f"prep_{kind}", {"step": step})
            assert view.structured_content is not None
            assert view.structured_content["signal"]["operation"]["name"] == kind
            assert view.structured_content["content_id"].startswith("sha256:")
            assert "report" in view.structured_content
            file_tool_proposal(mcp_project, f"prep_{kind}", step)
            dry = await client.call_tool(f"prep_{kind}_commit", {"step": step})
            assert dry.structured_content is not None
            token = dry.structured_content["confirm_token"]
            await client.call_tool(f"prep_{kind}_commit", {"step": step, "confirm_token": token})
    assert [entry.kind for entry in committed(mcp_project)] == [
        "mask",
        "smooth",
        "regrid",
        "merge",
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            (
                'step = "mask"\nsource = "{a}"\nreason = "spike"\n'
                '[[methods]]\nmethod = "median_deglitch"\nwindow_x = 1.0\n'
            ),
            Mask,
        ),
        (
            (
                'step = "smooth"\nsource = "{a}"\nmask_policy = "per_segment"\n'
                '[method]\nmethod = "savitzky_golay"\nwindow = 7\npolyorder = 2\n'
            ),
            Smooth,
        ),
        (
            (
                'step = "regrid"\nsource = "{a}"\nmethod = "linear"\n'
                '[target]\nkind = "uniform"\nstart = 0.0\nstop = 1.0\nstep = 0.1\n'
            ),
            Regrid,
        ),
        (
            (
                'step = "merge"\nsources = ["{a}", "{b}"]\nweighting = "equal"\n'
                '[grid]\nkind = "union"\nstep = 0.5\n'
            ),
            Merge,
        ),
    ],
    ids=["mask", "smooth", "regrid", "merge"],
)
def test_toml_reads_each_step_and_json_keeps_its_plan_hash(text: str, expected: type) -> None:
    step = load_step_toml(text.format(a="sha256:" + "ab" * 32, b="sha256:" + "cd" * 32))
    assert isinstance(step, expected)
    again = PREP_STEP.validate_json(step.model_dump_json())
    assert again == step
    assert plan_hash(again) == plan_hash(step)
