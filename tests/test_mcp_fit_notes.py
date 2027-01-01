"""What an agent reads next to a fit, and how the MCP server introduces itself.

An answer over MCP holds the stored warnings of a fit in ``warnings``. The warnings a person sees
also hold an engine that did not converge, widths at or below zero and the reasons of the T0
verdict; the server sends those as a text block, so that the kinds in the answer are the kinds of
`FitResult.shown_warnings`. An answer too large to send is a summary without a single parameter;
next to it stands a block with the parameters, the success flag and the id that ``project_commit``
takes. The spectra are two Gaussians on a line with noise of 0.02 and a fixed seed.
"""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pytest
from fastmcp import Client
from hypothesis import example, given
from hypothesis import strategies as st
from mcp_types import TextContent
from pydantic import BaseModel, ConfigDict, JsonValue
from pydantic_core import to_json
from tests.prep_signals import raw

import spectrafit
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.joint_step import Joint
from spectrafit.fitting.sigma_policy import parameter_text
from spectrafit.fitting.types import (
    FitResult,
    JointFitResult,
    ShownWarning,
    TrfSettings,
)
from spectrafit.mcp import _adapter, build_server
from spectrafit.mcp._bounds import MAX_INLINE_BYTES
from spectrafit.mcp._generator import parse_units
from spectrafit.mcp._notes import MAX_NOTE_CHARS, values_note, warning_note
from spectrafit.model.components import (
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParamRef,
    RatioTie,
)
from spectrafit.model.components import ParameterSpec as P
from spectrafit.project.agent_actions import PROPOSE_TOOL, ProposalRequiredError
from spectrafit.project.operations import run_view_step
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.steps.paths import PathPolicy

pytestmark = pytest.mark.anyio

DOCS: Final = Path(__file__).resolve().parents[1] / "docs" / "mcp.md"
NOISE: Final = 0.02
OTHER_WARNINGS: Final = "more warnings of this fit"
VALUES: Final = "values of this fit"


class _Case(BaseModel):
    """A fit asked for over MCP.

    Attributes:
        points (int): Points of each spectrum; 401 are too many for an inline answer.
        sigma (float): The stated error bar; the noise is `NOISE`.
        centers (tuple[float, float]): Start values of the two centres; the truth is 8 and 11.
        spectra (int): How many spectra are fitted.
        joint (bool): Whether they are fitted by the joint step.
        settings (TrfSettings): The solver settings.
        summarised (bool): Whether the answer is too large to be sent whole.
        extra (frozenset[str]): The shown kinds that are in no stored warning.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    points: int
    sigma: float
    centers: tuple[float, float] = (8.1, 10.8)
    spectra: int = 1
    joint: bool = False
    settings: TrfSettings = TrfSettings()
    summarised: bool
    extra: frozenset[str]


OFF: Final = frozenset({"chi2_inconsistent_with_sigma"})
FAILED: Final = OFF | {"engine_not_converged", "component_not_required"}
CASES: Final[dict[str, _Case]] = {
    "sigma-too-small-summary": _Case(points=401, sigma=0.005, summarised=True, extra=OFF),
    "sigma-too-small-inline": _Case(points=121, sigma=0.005, summarised=False, extra=OFF),
    "bad-start-inline": _Case(
        points=121, sigma=NOISE, centers=(40.0, 60.0), summarised=False, extra=FAILED
    ),
    "bad-start-summary": _Case(
        points=401,
        sigma=NOISE,
        centers=(9.5, 13.0),
        settings=TrfSettings(iteration_limit=1),
        summarised=True,
        extra=FAILED,
    ),
    "joint-summary": _Case(
        points=121, sigma=0.005, spectra=2, joint=True, summarised=True, extra=OFF
    ),
    "joint-inline": _Case(points=61, sigma=0.005, joint=True, summarised=False, extra=OFF),
    "clean-summary": _Case(points=401, sigma=NOISE, summarised=True, extra=frozenset()),
    "clean-inline": _Case(points=121, sigma=NOISE, summarised=False, extra=frozenset()),
    "clean-joint": _Case(
        points=121, sigma=NOISE, spectra=2, joint=True, summarised=True, extra=frozenset()
    ),
}
EACH_CASE: Final = pytest.mark.parametrize("case", CASES.values(), ids=CASES)


class _Answer(BaseModel):
    """An answer of the server and the same fit from the library.

    Attributes:
        content (dict[str, JsonValue]): The structured content.
        texts (tuple[str, ...]): The text blocks, the copy of the content first.
        fit (FitResult | JointFitResult): What the library returns for the same step.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    content: dict[str, JsonValue]
    texts: tuple[str, ...]
    fit: FitResult | JointFitResult

    def block(self, start: str) -> str | None:
        """Give the text block that starts with some words.

        Args:
            start (str): The words.

        Returns:
            str | None: The block; None where the answer has none.
        """
        return next((text for text in self.texts[1:] if text.startswith(start)), None)

    def sent_bytes(self) -> int:
        """Count the bytes of the answer as the inline budget counts them.

        Returns:
            int: The structured content and every text block, each as JSON.
        """
        return len(to_json(self.content)) + sum(len(to_json(text)) for text in self.texts)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def project(tmp_path: Path) -> ProjectSession:
    init_project(tmp_path)
    return open_project(tmp_path, policy=PathPolicy.STRICT)


def _peak(identifier: str, amplitude: float, center: float) -> GaussianPeak:
    return GaussianPeak(
        id=identifier, amplitude=P(value=amplitude), center=P(value=center), sigma=P(value=0.7)
    )


def _model(centers: tuple[float, float]) -> FitModel:
    line = LinearBackground(id="bg", slope=P(value=0.0), intercept=P(value=1.0))
    return FitModel(components=(_peak("a", 1.5, centers[0]), _peak("b", 1.0, centers[1]), line))


def _stored(project: ProjectSession, points: int, sigma: float, seed: int = 11) -> str:
    x = np.linspace(0.0, 20.0, points)
    y = 1.0 + 0.02 * x + 2.0 * np.exp(-0.5 * ((x - 8.0) / 0.6) ** 2)
    y += 1.2 * np.exp(-0.5 * ((x - 11.0) / 0.8) ** 2)
    y += np.random.default_rng(seed).normal(0.0, NOISE, points)
    return project.store.put(raw(x, y, np.full(points, sigma)))


async def _asked(project: ProjectSession, tool: str, step: dict[str, JsonValue]) -> _Answer:
    """Ask the server for a fit and the library for the same one.

    Args:
        project (ProjectSession): The project.
        tool (str): ``fit_fit`` or ``fit_joint``.
        step (dict[str, JsonValue]): Its argument.

    Returns:
        _Answer: Both.
    """
    text = json.dumps(step)
    fit: FitResult | JointFitResult = (
        run_view_step(Joint.model_validate_json(text), JointFitResult, project=project, door="mcp")
        if tool == "fit_joint"
        else run_view_step(Fit.model_validate_json(text), FitResult, project=project, door="mcp")
    )
    async with Client(build_server(project=project)) as client:
        shown = await client.call_tool(tool, {"step": step})
    assert shown.structured_content is not None
    texts = tuple(block.text for block in shown.content if isinstance(block, TextContent))
    return _Answer(content=shown.structured_content, texts=texts, fit=fit)


def _step(model: FitModel, settings: TrfSettings) -> dict[str, JsonValue]:
    return {
        "model": json.loads(model.model_dump_json()),
        "settings": json.loads(settings.model_dump_json()),
    }


async def _answer(project: ProjectSession, case: _Case) -> _Answer:
    sources: list[JsonValue] = [
        _stored(project, case.points, case.sigma, 11 + number) for number in range(case.spectra)
    ]
    step = _step(_model(case.centers), case.settings)
    if case.joint:
        return await _asked(project, "fit_joint", {**step, "sources": sources})
    (source,) = sources
    return await _asked(project, "fit_fit", {**step, "source": source})


def _listed(answer: _Answer) -> set[str]:
    warnings = answer.content["warnings"]
    assert isinstance(warnings, list)
    return {str(entry["kind"]) for entry in warnings if isinstance(entry, dict)}


@EACH_CASE
async def test_the_kinds_in_the_answer_are_the_kinds_a_person_is_shown(
    case: _Case, project: ProjectSession
) -> None:
    answer = await _answer(project, case)
    assert ("size_bytes" in answer.content) is case.summarised
    shown = {warning.kind: warning.message for warning in answer.fit.shown_warnings}
    listed = _listed(answer)
    assert set(shown) - listed == case.extra
    note = answer.block(OTHER_WARNINGS)
    if not case.extra:
        assert note is None
        return
    assert note is not None
    told = dict(line.strip().split(": ", 1) for line in note.splitlines()[1:])
    assert told == {kind: shown[kind] for kind in case.extra}
    assert listed | set(told) == set(shown)


@EACH_CASE
async def test_a_summarised_fit_comes_with_its_values_and_an_inline_one_without(
    case: _Case, project: ProjectSession
) -> None:
    answer = await _answer(project, case)
    block = answer.block(VALUES)
    assert answer.sent_bytes() <= MAX_INLINE_BYTES
    if not case.summarised:
        assert block is None
        return
    assert block is not None
    lines = block.splitlines()
    fit = answer.fit
    assert f"  success: {str(fit.outcome.success).lower()}" in lines
    assert any(line.startswith(f"  result_id: {fit.result_id} ") for line in lines)
    start = lines.index("  parameters:") + 1
    units = fit.parameter_units
    texts = {
        p.name: parameter_text(p.value, fit.sigmas.of(p.name), units[p.name])
        for p in fit.outcome.parameters
    }
    assert lines[start:] == [f"    {name}: {text}" for name, text in texts.items()]


async def test_the_values_block_holds_the_numbers_the_data_were_made_with(
    project: ProjectSession,
) -> None:
    answer = await _answer(project, CASES["clean-summary"])
    found = re.findall(
        r"^    (\w+)\.(\w+): (\S+) ± (\S+)", answer.block(VALUES) or "", re.MULTILINE
    )
    truth = {
        ("a", "amplitude"): 2.0,
        ("a", "center"): 8.0,
        ("a", "sigma"): 0.6,
        ("b", "amplitude"): 1.2,
        ("b", "center"): 11.0,
        ("b", "sigma"): 0.8,
        ("bg", "slope"): 0.02,
        ("bg", "intercept"): 1.0,
    }
    assert {(peak, name) for peak, name, _, _ in found} == set(truth)
    for peak, name, value, error in found:
        assert 0.0 < float(error) < 0.05, (peak, name)
        assert abs(float(value) - truth[peak, name]) < 4.0 * float(error), (peak, name)


async def test_project_commit_takes_the_id_of_the_block(
    project: ProjectSession,
) -> None:
    case = CASES["clean-summary"]
    source = _stored(project, case.points, case.sigma)
    step = {"source": source, "model": json.loads(_model(case.centers).model_dump_json())}
    async with Client(build_server(project=project)) as client:
        shown = await client.call_tool("fit_fit", {"step": step})
        texts = [block.text for block in shown.content if isinstance(block, TextContent)]
        block = next(text for text in texts if text.startswith(VALUES))
        (target,) = re.findall(r"result_id: (sha256:[0-9a-f]{64}) ", block)
        assert "target of project_commit" in block
        planned = await client.call_tool("project_commit", {"step": {"target": target}})
    assert shown.structured_content is not None
    assert target != shown.structured_content["content_id"]
    assert planned.structured_content is not None
    assert target in planned.structured_content["documents"]
    assert planned.structured_content.get("broken") is None


async def test_a_fit_with_many_parameters_keeps_the_id_and_stays_within_the_limit(
    project: ProjectSession,
) -> None:
    peaks = tuple(
        _peak(f"a_peak_with_quite_a_long_name_{number:02d}", 0.1, 0.8 * number)
        for number in range(25)
    )
    source = _stored(project, 401, NOISE)
    step = _step(FitModel(components=peaks), TrfSettings(iteration_limit=1))
    answer = await _asked(project, "fit_fit", {**step, "source": source})
    block = answer.block(VALUES)
    assert block is not None
    assert f"result_id: {answer.fit.result_id} " in block
    assert len(block) <= MAX_NOTE_CHARS
    lines = block.splitlines()
    (left_out,) = re.findall(r"^\.\.\. (\d+) more lines in the output$", lines[-1])
    kept = len(lines) - 1 - (lines.index("  parameters:") + 1)
    assert kept > 0
    assert kept + int(left_out) == len(answer.fit.outcome.parameters) == 75
    assert answer.sent_bytes() <= MAX_INLINE_BYTES


@pytest.mark.parametrize("name", ["sigma-too-small-inline", "bad-start-inline"])
async def test_the_warning_block_counts_in_the_inline_limit(
    name: str, project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A limit of exactly the bytes of an answer with its block sends it whole, one less does not.

    Without its block the answer is below both limits, so only the block takes it over.
    """
    whole = await _answer(project, CASES[name])
    block = whole.block(OTHER_WARNINGS)
    assert block is not None
    size = whole.sent_bytes()
    monkeypatch.setattr(_adapter, "MAX_INLINE_BYTES", size)
    assert await _answer(project, CASES[name]) == whole
    monkeypatch.setattr(_adapter, "MAX_INLINE_BYTES", size - 1)
    over = await _answer(project, CASES[name])
    assert "size_bytes" in over.content
    assert over.block(OTHER_WARNINGS) == block
    assert over.sent_bytes() < size


async def test_a_summary_lists_fewer_arrays_to_make_room_for_its_blocks(
    project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One byte less than a summary with its blocks takes leaves out arrays, never a block."""
    case = CASES["sigma-too-small-summary"]
    roomy = await _answer(project, case)
    limit = roomy.sent_bytes() - 1
    monkeypatch.setattr(_adapter, "MAX_INLINE_BYTES", limit)
    tight = await _answer(project, case)
    assert tight.sent_bytes() <= limit
    assert tight.texts[1:] == roomy.texts[1:]
    arrays, fewer = roomy.content["arrays"], tight.content["arrays"]
    assert isinstance(arrays, list)
    assert isinstance(fewer, list)
    assert fewer == arrays[: len(fewer)]
    assert 0 < len(fewer) < len(arrays)


def test_a_tied_parameter_names_what_it_follows(project: ProjectSession) -> None:
    source = _stored(project, 60, NOISE)
    model = _model((8.1, 10.8))
    a, b, line = model.components
    assert isinstance(b, GaussianPeak)
    held = b.model_copy(update={"amplitude": P(value=0.9, vary=False)})
    tie = RatioTie(
        target=ParamRef(kind="gaussian", id="b", param="amplitude"),
        source=ParamRef(kind="gaussian", id="a", param="amplitude"),
        factor=0.6,
    )
    tied = FitModel(components=(a, held, line), ties=(tie,))
    fit = run_view_step(Fit(source=source, model=tied), FitResult, project=project, door="mcp")
    note = values_note(fit)
    assert note is not None
    [said] = [text for text in note.splitlines() if text.strip().startswith("b.amplitude:")]
    assert said.endswith("tied to a.amplitude)")
    assert "fixed" not in note


_KINDS: Final = st.sampled_from([f"kind_{number}" for number in range(12)])
_SHOWN: Final = st.lists(
    st.builds(ShownWarning, kind=_KINDS, message=st.text("ab ,", min_size=1, max_size=5_000)),
    max_size=12,
)


@given(shown=_SHOWN, stored=st.frozensets(_KINDS))
@example(
    shown=[ShownWarning(kind=f"kind_{n}", message="m" * 3_000) for n in range(3)],
    stored=frozenset(),
)
def test_the_note_names_exactly_the_kinds_that_are_not_stored(
    shown: list[ShownWarning], stored: frozenset[str]
) -> None:
    """However long the messages are, no kind is lost and the note keeps its length."""
    note = warning_note(shown, stored)
    missing = {warning.kind for warning in shown} - stored
    if not missing:
        assert note is None
        return
    assert note is not None
    assert len(note) <= MAX_NOTE_CHARS
    assert {line.strip().partition(":")[0] for line in note.splitlines()[1:]} == missing


@pytest.mark.parametrize("length", [100, 4_000, 5_000])
def test_a_note_cuts_only_messages_that_do_not_fit(length: int) -> None:
    note = warning_note([ShownWarning(kind="long", message="m" * length)], frozenset())
    assert note is not None
    whole = f"  long: {'m' * length}" in note.splitlines()
    assert whole is (length < MAX_NOTE_CHARS)
    assert note.endswith("…") is not whole


async def test_the_server_gives_the_version_of_spectrafit() -> None:
    async with Client(build_server(steps=()), mode="legacy") as client:
        result = client.initialize_result
    assert result is not None
    assert result.server_info.name == "SpectraFit"
    assert result.server_info.version == spectrafit.__version__


def test_a_started_server_prints_no_banner_of_its_framework() -> None:
    """The input is closed at once, so the server starts, finds no client and ends by itself."""
    done = subprocess.run(  # fixed arguments, this interpreter
        [sys.executable, "-m", "spectrafit.mcp", "--units", "assess"],
        input="",
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "Update available" not in done.stderr
    assert "gofastmcp" not in done.stderr
    assert "FastMCP" not in done.stderr


def _documented_units() -> list[str]:
    found = re.finditer(r"`--units ([a-z,]+)`", DOCS.read_text(encoding="utf-8"))
    return [str(match[1]) for match in found]


async def test_the_documented_units_serve_the_tool_the_refusal_names() -> None:
    (example, *others) = _documented_units()
    assert example == "fit,prep,project"
    assert others == []
    for units, served in ((example, True), ("fit,prep", False)):
        async with Client(build_server(units=parse_units([units]))) as client:
            names = {tool.name for tool in await client.list_tools()}
        assert "prep_smooth_commit" in names
        assert (PROPOSE_TOOL in names) is served


def test_a_commit_without_a_proposal_says_which_unit_serves_the_tool() -> None:
    step = ProposalRequiredError("smooth").next_step
    assert step == (
        "propose it with project_propose_action_commit, a tool of the unit project, which "
        "--units must include (give the step, a rationale and a predicted outcome), then run the "
        "dry run again"
    )


@pytest.mark.parametrize("mode", ["legacy", "auto"])
async def test_the_page_states_the_size_of_the_tool_list(mode: Literal["legacy", "auto"]) -> None:
    """The page says how many tools, 0.5 MB, 1 MB with the output schemas, and show's one tool."""
    sizes = []
    for output_schemas in (True, False):
        server = build_server(output_schemas=output_schemas)
        async with Client(server, mode=mode) as client:
            tools = await client.list_tools()
        listed = [tool.model_dump_json(by_alias=True, exclude_none=True) for tool in tools]
        sizes.append(sum(map(len, listed)))
    text = " ".join(DOCS.read_text(encoding="utf-8").split())
    assert f"all {len(tools)} tools" in text
    assert "is about 0.5 MB of text" in text
    assert "The list is then about 1 MB" in text
    assert 0.9e6 < sizes[0] < 1.1e6
    assert 0.45e6 < sizes[1] < 0.55e6
    assert [tool.name for tool in tools if tool.name.startswith("show_")] == ["show_result"]
    assert "`show` has one tool, `show_result`" in text
