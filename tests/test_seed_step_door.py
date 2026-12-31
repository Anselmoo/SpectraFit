"""The seeding steps reach the MCP door as typed steps.

`SeedPeaks` only reads and proposes, so it has a view tool and no commit tool and writes no
operation. `ApplyPatch` returns the patched model and commits as one operation. Both have no
logic of their own: the tools call `Step.run` and `commit_step`.
"""

import numpy as np
import pytest
from fastmcp import Client
from tests.agent_proposals import committed, file_tool_proposal
from tests.prep_signals import fetcher, prepared, raw

from spectrafit.fitting.seed import (
    PeakFinding,
    SeedProposal,
    SetStart,
    apply_patches,
    propose,
)
from spectrafit.fitting.seed_step import ApplyPatch, SeedPeaks
from spectrafit.mcp import build_server
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    get,
)
from spectrafit.prep.base import NoDocumentSourceError, PrepInputError
from spectrafit.project import PreparedSignal, content_hash
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.recipe import input_fields
from spectrafit.project.session import ProjectSession
from spectrafit.steps import registered_steps

pytestmark = [pytest.mark.anyio]

X = np.linspace(0.0, 100.0, 1001)
SPIKE_INDEX = 500


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def spectrum() -> np.ndarray:
    """Two Gaussians (heights 80 and 50 at 30 and 70, sigma 3) on a level of 5, noise SD 1.

    Returns:
        np.ndarray: The values on `X`.
    """
    y = 5.0 + np.random.default_rng(3).normal(0.0, 1.0, X.size)
    y += 80.0 * np.exp(-0.5 * ((X - 30.0) / 3.0) ** 2)
    y += 50.0 * np.exp(-0.5 * ((X - 70.0) / 3.0) ** 2)
    return y


def with_masked_spike() -> PreparedSignal:
    """Build the signal as a prepared one whose point 500 is masked and holds a huge value.

    Returns:
        PreparedSignal: The signal.
    """
    y = spectrum()
    y[SPIKE_INDEX] = 1e4
    return prepared(X, y, masked=(SPIKE_INDEX,))


def template() -> FitModel:
    """Build a template of two Gaussians in reverse order and a level.

    Returns:
        FitModel: Two peaks and a free level.
    """
    spec = ParameterSpec
    return FitModel(
        components=(
            GaussianPeak(
                id="late",
                amplitude=spec(value=1.0, min=0.0),
                center=spec(value=80.0, min=0.0, max=100.0),
                sigma=spec(value=1.0, min=0.1),
            ),
            GaussianPeak(
                id="early",
                amplitude=spec(value=1.0, min=0.0),
                center=spec(value=20.0, min=0.0, max=100.0),
                sigma=spec(value=1.0, min=0.1),
            ),
            ConstantBackground(id="level", c=spec(value=3.0)),
        )
    )


async def test_the_seed_view_is_listed_and_its_commit_tool_is_not(
    mcp_project: ProjectSession,
) -> None:
    server = build_server(project=mcp_project)
    async with Client(server) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
    assert {"fit_seed_peaks", "fit_apply_patch", "fit_apply_patch_commit"} <= set(tools)
    assert "fit_seed_peaks_commit" not in tools
    view = tools["fit_seed_peaks"]
    assert view.annotations is not None
    assert view.annotations.read_only_hint is True
    assert view.annotations.open_world_hint is False


async def test_calling_the_seed_view_proposes_patches_and_writes_nothing(
    mcp_project: ProjectSession,
) -> None:
    store = mcp_project.store
    source = store.put(with_masked_spike())
    server = build_server(project=mcp_project)
    step = {"source": source, "template": template().model_dump(mode="json")}
    async with Client(server) as client:
        view = await client.call_tool("fit_seed_peaks", {"step": step})
    assert view.structured_content is not None
    proposal = SeedProposal.model_validate(view.structured_content)
    assert [p.component for p in proposal.patches if isinstance(p, SetStart)][:3] == ["early"] * 3
    assert len(proposal.peaks.peaks) == 2
    assert mcp_project.operations.entries() == ()


async def test_committing_apply_patch_appends_exactly_one_operation(
    mcp_project: ProjectSession,
) -> None:
    patches = propose(X, spectrum(), template=template()).patches
    step = {
        "template": template().model_dump(mode="json"),
        "patches": [patch.model_dump(mode="json") for patch in patches],
    }
    server = build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True))
    async with Client(server) as client:
        view = await client.call_tool("fit_apply_patch", {"step": step})
        assert mcp_project.operations.entries() == ()
        file_tool_proposal(mcp_project, "fit_apply_patch", step)
        dry = await client.call_tool("fit_apply_patch_commit", {"step": step})
        assert dry.structured_content is not None
        assert committed(mcp_project) == ()
        token = dry.structured_content["confirm_token"]
        done = await client.call_tool(
            "fit_apply_patch_commit", {"step": step, "confirm_token": token}
        )
    assert view.structured_content is not None
    assert FitModel.model_validate(view.structured_content) == apply_patches(template(), patches)
    assert done.structured_content is not None
    assert done.structured_content["status"] == "committed"
    (entry,) = committed(mcp_project)
    assert entry.kind == "apply_patch"
    assert entry.operation_id == 2  # 1 is its proposal


def test_the_seed_view_leaves_the_masked_points_out() -> None:
    signal = with_masked_spike()
    fetch = fetcher(signal)
    proposal = SeedPeaks(source=content_hash(signal)).run(fetch)
    assert isinstance(proposal, SeedProposal)
    assert len(proposal.peaks.peaks) == 2
    assert max(p.height for p in proposal.peaks.peaks) < 200.0
    assert all(p.index < X.size - 1 for p in proposal.peaks.peaks)


def test_the_seed_step_without_a_template_adds_peaks_and_takes_the_settings() -> None:
    signal = raw(X, spectrum(), np.ones(X.size))
    fetch = fetcher(signal)
    source = content_hash(signal)
    free = SeedPeaks(source=source).run(fetch)
    assert [p.op for p in free.patches] == ["add_peak", "add_peak"]
    one = SeedPeaks(source=source, finding=PeakFinding(max_peaks=1), peak_kind="lorentzian").run(
        fetch
    )
    assert [p.peak.kind for p in one.patches if p.op == "add_peak"] == ["lorentzian"]


def test_the_seed_step_needs_a_project_and_a_signal() -> None:
    step = SeedPeaks(source="sha256:" + "ab" * 32)
    with pytest.raises(NoDocumentSourceError):
        step.run()
    other = template()  # a model is not a signal
    with pytest.raises(PrepInputError):
        step.run(lambda _id: other)


def test_apply_patch_equals_the_library_function() -> None:
    patches = propose(X, spectrum(), template=template()).patches
    step = ApplyPatch(template=template(), patches=patches)
    assert step.run() == apply_patches(template(), patches)
    assert get(step.run(), "level", ConstantBackground).c.value == 3.0
    from_scratch = propose(X, spectrum()).patches
    assert ApplyPatch(template=None, patches=from_scratch).run() == apply_patches(
        None, from_scratch
    )


def test_the_steps_are_registered_in_the_fit_unit_and_name_their_inputs() -> None:
    steps = {step.kind: step for step in registered_steps()}
    assert (steps["seed_peaks"].unit, steps["apply_patch"].unit) == ("fit", "fit")
    assert steps["seed_peaks"].view_only is True
    assert steps["apply_patch"].view_only is False
    assert input_fields(SeedPeaks) == {"source": False}
    assert input_fields(ApplyPatch) == {}
