"""The MCP tools that need a stored fit of the golden signal stay small too.

``test_mcp_bounds.py`` calls every generated tool; those of its table ``REFUSED`` it can only ask
for a refusal, because its project holds no fit. Here the project holds two stored fits of the
same signal of 1e6 points, two claims about them and a collection, so each of these tools must
answer and its commit must write. Together the two files call every listed tool on the golden
signal.

A step that neither file names is called with the example of its own test module
(`examples_of_new_tools`), so a new step is covered without a change here, and a step without an
example stops the collection of this file. Of a long-running step the start, the end of its run in
``run_status`` and ``run_cancel`` are called.

To keep the file short, pure functions remember their answers while it runs: the canonical JSON of
a value, the parsing and the check of large stored bytes, the document of an id, the fit of a step
or a request and the noise-free parts of a fit. The replay of a commit runs in this process. None
of them changes what a tool answers, and the size of the answer is what is measured.
"""

import asyncio
import hashlib
import json
import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import ClassVar, Final, override

import numpy as np
import pytest
import rfc8785
from fastmcp import Client
from fastmcp.client.client import CallToolResult
from fastmcp.server.middleware import CallNext, MiddlewareContext
from fastmcp.tools.base import ToolResult
from mcp_types import CallToolRequestParams, TextContent
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter
from tests.agent_proposals import file_tool_proposal
from tests.canonical_memo import (
    CanonicalMemo,
    remember_fit_parts,
    remember_stored_signals,
    write_canonical,
)
from tests.mcp_long_step import GO_ON
from tests.mcp_new_tools import RUN_TOOLS, tool_base, tools_called_elsewhere
from tests.mcp_runs import PLANTED, ended, planted_command
from tests.step_examples import (
    EXAMPLE_NAME,
    StepExample,
    examples_of_new_tools,
    filled,
)
from tests.test_mcp_bounds import (
    GOLDEN_POINTS,
    HELD,
    OTHER,
    PREPARE,
    REFUSED,
    SIGMA,
    assert_inline,
)
from tests.test_mcp_long_running import LONG_STEPS

import spectrafit as sf
from spectrafit.fitting import run as run_module
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.run import fit_spectrum
from spectrafit.fitting.types import FitRequest, FitResult
from spectrafit.mcp import _runs, build_server
from spectrafit.mcp._adapter import _Bounds
from spectrafit.mcp._generator import step_tool_names
from spectrafit.mcp._runs import RUN_CANCEL, RUN_STATUS
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
)
from spectrafit.project import commit as commit_module
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.claim_ledger import FalsificationRule
from spectrafit.project.hashing import ContentHash
from spectrafit.project.registry import Registry
from spectrafit.project.replay import replay_recipe
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import RawSignal
from spectrafit.reading.columns import ColumnsOptions, read_columns
from spectrafit.report import close_step
from spectrafit.report.longhand import step as longhand_step
from spectrafit.schema import Document
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, registered_steps
from spectrafit.steps.paths import PathPolicy

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.xdist_group("mcp-golden-results"),  # one worker, so the project is built once
]

type Arguments = dict[str, JsonValue]

_ARGUMENTS: Final[TypeAdapter[Arguments]] = TypeAdapter(Arguments)

GOLDEN_FILE: Final = "golden.csv"
COLUMNS: Final[Arguments] = {
    "table": {"delimiter": ","},
    "value_indices": [1],
    "sigma_indices": [2],
    "axis_unit": "ps",
    "value_unit": "mOD",
}
COLLECTION: Final = "fits"

_PEAK: Final = GaussianPeak(
    id="p",
    amplitude=ParameterSpec(value=5.0),
    center=ParameterSpec(value=30.0, vary=False),
    sigma=ParameterSpec(value=2.0, vary=False),
)
PEAK: Final = FitModel(components=(_PEAK,))
PEAK_ON_LEVEL: Final = FitModel(
    components=(_PEAK, ConstantBackground(id="b", c=ParameterSpec(value=0.1)))
)


class Golden(BaseModel):
    """The golden project and the content ids the tools are called with.

    Attributes:
        root (Path): The project folder.
        source (str): The golden signal, read from `GOLDEN_FILE`.
        peak (str): The stored fit of `PEAK` to ``source``.
        level (str): The stored fit of `PEAK_ON_LEVEL` to ``source``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    root: Path
    source: str
    peak: str
    level: str

    def open(self) -> ProjectSession:
        """Open the project as the server does.

        Returns:
            ProjectSession: A new session.
        """
        return open_project(self.root, policy=PathPolicy.STRICT)

    def revised(self) -> str:
        """Store the same signal a little higher; only the calls that need it pay for it.

        Returns:
            str: Its content id; nothing supersedes ``source`` yet.
        """
        session = self.open()
        signal = session.fetch(self.source)
        assert isinstance(signal, RawSignal)
        return session.store.put(signal.model_copy(update={"values": signal.values + 1e-3}))


def _json(model: BaseModel) -> Arguments:
    return _ARGUMENTS.validate_json(model.model_dump_json())


def _target(golden: Golden) -> Arguments:
    return {"target": golden.peak}


def _report(golden: Golden) -> Arguments:
    sources: list[JsonValue] = [{"path": GOLDEN_FILE, "options": COLUMNS}]
    return {"target": golden.peak, "sources": sources, "model": _json(PEAK)}


def _patch(golden: Golden) -> Arguments:
    """Seed the template from the golden signal and hand the patches on, as an agent does.

    Args:
        golden (Golden): The golden project.

    Returns:
        Arguments: The template and the patches of `sf.seed_peaks`.
    """
    seeded = sf.seed_peaks(source=golden.source, template=PEAK, project=golden.open())
    return {"template": _json(PEAK), "patches": _json(seeded)["patches"]}


CASES: Final[dict[str, Callable[[Golden], Arguments]]] = {
    "assess_audit_consistency": lambda golden: {"runs": [golden.peak, golden.level]},
    "fit_apply_patch": _patch,
    "project_commit": _target,
    "project_move_member": lambda golden: {
        "collection": COLLECTION,
        "member": golden.peak,
        "to": golden.level,
    },
    "project_recipe_export": _target,
    "project_recipe_show": _target,
    "project_replay": _target,
    "project_select_claim": lambda golden: {
        "claims": ["peak", "level"],
        "runs": [golden.peak, golden.level],
    },
    "report_close_report": _report,
    "report_export_longhand": _report,
}
"""The ``step`` argument of each view tool that needs more than a signal, and of its commit."""

LONG_RUNNING: Final = frozenset(tool_base(cls) for cls in registered_steps() if cls.long_running)
"""The base names of the long-running steps, whose runs only this file follows to their end."""

BOUNDS_FILE_ANSWERS: Final = frozenset({*PREPARE, *OTHER, *HELD}) - LONG_RUNNING
"""The view tools `test_mcp_bounds.py` gets an answer from, not a refusal."""


def _example(example: StepExample) -> Callable[[Golden], Arguments]:
    def make(golden: Golden) -> Arguments:
        ids = {
            "a": golden.source,
            "k": golden.source,
            "fit": golden.peak,
            "other_fit": golden.level,
        }
        if '"@b"' in example.model_dump_json():
            ids["b"] = golden.revised()
        return {name: filled(value, ids) for name, value in example.step.items()}

    return make


CALLS: Final[dict[str, Callable[[Golden], Arguments]]] = CASES | {
    tool: _example(example)
    for tool, example in examples_of_new_tools(
        {*BOUNDS_FILE_ANSWERS, *CASES}, registered_steps()
    ).items()
}
"""`CASES` and the example of every step no table names."""


VIEW_OF: Final = {
    tool: tool_base(cls) for cls in registered_steps() for tool in step_tool_names(cls)
}
"""The base name of each tool; ``project_commit`` is a view for all that its name says."""


async def _listed() -> frozenset[str]:
    async with Client(build_server()) as client:
        return frozenset(tool.name for tool in await client.list_tools())


LISTED: Final = asyncio.run(_listed()) - RUN_TOOLS
"""The tools of the steps; the run tools are called with each start."""
TOOLS: Final = tuple(sorted(tool for tool in LISTED if VIEW_OF[tool] in CALLS))


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="module", autouse=True)
def _pure_functions_remember() -> Iterator[None]:
    """Let canonical JSON, the store's read and the fit step answer an equal question once.

    Yields:
        None: While the module's tests run.
    """
    documents: dict[str, Document] = {}
    fits: dict[str, FitResult] = {}
    fetch_stored, run_fit = ObjectStore.fetch, Fit.run

    def fetch(store: ObjectStore, content_id: str, registry: Registry) -> Document:
        if content_id not in documents:
            documents[content_id] = fetch_stored(store, content_id, registry)
        return documents[content_id]

    def run(step: Fit, fetch: FetchDocument | None = None, *, door: Door = "library") -> FitResult:
        asked = step.model_dump_json()
        if asked not in fits:
            fits[asked] = run_fit(step, fetch, door=door)
        return fits[asked]

    def fit(request: FitRequest) -> FitResult:
        asked = hashlib.sha256(request.model_dump_json().encode()).hexdigest()
        if asked not in fits:
            fits[asked] = fit_spectrum(request)
        return fits[asked]

    with pytest.MonkeyPatch.context() as patch:
        for module in (run_module, close_step, longhand_step):
            patch.setattr(module, "fit_spectrum", fit)
        patch.setattr(rfc8785, "dumps", CanonicalMemo(write_canonical, parts=True))
        remember_fit_parts(patch)
        remember_stored_signals(patch)
        patch.setattr(ObjectStore, "fetch", fetch)
        patch.setattr(Fit, "run", run)
        patch.setattr(commit_module, "replay_fresh", replay_recipe)
        yield


def _table() -> bytes:
    x = np.linspace(-10.0, 90.0, GOLDEN_POINTS)
    y = 5.0 * np.exp(-((x - 30.0) ** 2) / 8.0) + 0.5 * np.sin(x)
    rows = zip(x.tolist(), y.tolist(), strict=True)
    return "".join(f"{a!r},{b!r},{SIGMA}\n" for a, b in rows).encode("ascii")


def _stored_fit(session: ProjectSession, source: str, model: FitModel) -> str:
    made = sf.fit(source=source, model=model, project=session, start_check=False).result_id
    assert made is not None
    sf.commit(target=made, project=session)
    return made


@pytest.fixture(scope="module")
def golden(tmp_path_factory: pytest.TempPathFactory) -> Golden:
    """Build the project once: the file, the signal, two stored fits, two claims, a collection.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Makes the project folder.

    Returns:
        Golden: The folder and the ids.
    """
    root = tmp_path_factory.mktemp("golden-results") / "project"
    root.mkdir()
    init_project(root)
    session = open_project(root, policy=PathPolicy.STRICT)
    data = _table()
    (root / GOLDEN_FILE).write_bytes(data)
    options = ColumnsOptions.model_validate_json(json.dumps(COLUMNS))
    (signal,) = read_columns(data, path=GOLDEN_FILE, options=options).signals
    assert signal.values.size == GOLDEN_POINTS
    source = session.store.put(signal)
    made = Golden(
        root=root,
        source=source,
        peak=_stored_fit(session, source, PEAK),
        level=_stored_fit(session, source, PEAK_ON_LEVEL),
    )
    for name in ("peak", "level"):
        sf.new_claim(
            name=name,
            statement=f"the signal needs a {name}",
            falsification=FalsificationRule(criterion="aic", margin=10.0),
            scope=(source,),
            project=session,
        )
    sf.new_collection(name=COLLECTION, members=(made.peak,), project=session)
    return made


def _own_copy(golden: Golden, folder: Path) -> Golden:
    shutil.copytree(golden.root, folder)
    return golden.model_copy(update={"root": folder})


async def _answer(session: ProjectSession, tool: str, step: Arguments) -> CallToolResult:
    """Call a tool; a commit tool as a dry run and then with its confirm token.

    Args:
        session (ProjectSession): The project of the server.
        tool (str): The tool.
        step (Arguments): Its ``step`` argument.

    Returns:
        CallToolResult: The answer, of a commit tool that of the confirmed call; the dry run is
            checked to be inline here.
    """
    gate = ApprovalGate(agent_commits=True)
    async with Client(build_server(project=session, gate=gate)) as client:
        if tool != f"{VIEW_OF[tool]}_commit":
            viewed = await client.call_tool(tool, {"step": step}, raise_on_error=False)
            assert isinstance(viewed, CallToolResult)
            return viewed
        file_tool_proposal(session, tool, step)
        dry = await client.call_tool(tool, {"step": step})
        assert_inline(dry)
        assert dry.structured_content is not None
        token = dry.structured_content["confirm_token"]
        done = await client.call_tool(
            tool, {"step": step, "confirm_token": token}, raise_on_error=False
        )
        assert isinstance(done, CallToolResult)
        return done


async def _run_answer(
    session: ProjectSession, tool: str, step: Arguments, steps: tuple[type[Step], ...]
) -> CallToolResult:
    """Start a long-running step, wait for its end and ask to cancel it then.

    Args:
        session (ProjectSession): The project of the server.
        tool (str): The start tool.
        step (Arguments): Its ``step`` argument.
        steps (tuple[type[Step], ...]): The steps of the server.

    Returns:
        CallToolResult: What ``run_status`` tells of the finished run, checked to be inline like
            the other answers.
    """
    async with Client(build_server(steps=steps, project=session)) as client:
        begun = await client.call_tool(tool, {"step": step})
        assert_inline(begun)
        assert begun.structured_content is not None
        run: Arguments = {"run_id": begun.structured_content["run_id"]}
        end = await ended(client, run["run_id"], minutes=5)
        assert end.get("state", "finished") == "finished", end  # a paged report names no state
        status = await client.call_tool(RUN_STATUS, run)
        assert_inline(status)
        assert_inline(await client.call_tool(RUN_CANCEL, run))
    assert isinstance(status, CallToolResult)
    return status


def _said(result: CallToolResult) -> str:
    return " ".join(block.text for block in result.content if isinstance(block, TextContent))


def test_every_listed_tool_answers_in_one_of_the_two_files() -> None:
    """No listed tool is left with a refusal only, and no tool of the tables is gone."""
    assert not BOUNDS_FILE_ANSWERS & CASES.keys()
    assert {VIEW_OF[tool] for tool in LISTED} == BOUNDS_FILE_ANSWERS | CALLS.keys()


@pytest.mark.parametrize("tool", TOOLS)
async def test_a_tool_on_a_stored_golden_fit_answers_within_the_inline_budget(
    tool: str, golden: Golden, tmp_path: Path
) -> None:
    """The tool succeeds on the golden project, and a commit writes; each answer fits the budget."""
    replayed = VIEW_OF[tool] == "project_replay"
    commits = tool == f"{VIEW_OF[tool]}_commit"
    if commits or replayed:
        golden = _own_copy(golden, tmp_path / "project")
    if replayed:  # only a stale run can be replayed
        sf.supersede(old=golden.source, new=golden.revised(), project=golden.open())
    step = CALLS[VIEW_OF[tool]](golden)
    if VIEW_OF[tool] in LONG_RUNNING and not commits:
        result = await _run_answer(golden.open(), tool, step, registered_steps())
    else:
        result = await _answer(golden.open(), tool, step)
    assert not result.is_error, _said(result)
    assert_inline(result)
    assert result.structured_content is not None
    if commits:
        assert result.structured_content["status"] == "committed"


class _Values(BaseModel):
    """What the planted step returns: every value of its signal.

    Attributes:
        values (tuple[float, ...]): The values.
    """

    values: tuple[float, ...]


class _PlantedStep(Step):
    """A step no table names, with an answer far above the budget.

    Attributes:
        source (ContentHash): The signal.
    """

    unit: ClassVar[Unit] = "show"
    kind: ClassVar[str] = "planted_values"
    summary: ClassVar[str] = "Give every value of a signal."
    output_model: ClassVar[type[BaseModel]] = _Values
    effect: ClassVar[Effect] = "view"

    source: ContentHash

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Values:
        assert fetch is not None
        signal = fetch(self.source)
        assert isinstance(signal, RawSignal)
        return _Values(values=tuple(signal.values.tolist()))


async def _pass_on(
    _bounds: _Bounds,
    context: MiddlewareContext[CallToolRequestParams],
    call_next: CallNext[CallToolRequestParams, ToolResult],
) -> ToolResult:
    return await call_next(context)


async def test_a_planted_new_step_is_called_and_fails_when_its_answer_is_not_bounded(
    golden: Golden, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its example alone brings it here; the budget check passes only through the bound.

    The search is asked about the planted step only: a registered step that is new has a case of
    its own through `CALLS` and must not change this one.
    """
    written = {*BOUNDS_FILE_ANSWERS, *CASES}
    steps = (_PlantedStep,)
    with pytest.raises(ModuleNotFoundError, match="test_show_planted_values"):
        examples_of_new_tools(written, steps)
    module = ModuleType("tests.test_show_planted_values")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(TypeError, match="needs DOOR_EXAMPLE"):
        examples_of_new_tools(written, steps)
    setattr(module, EXAMPLE_NAME, StepExample(step={"source": "@a"}))
    ((tool, example),) = examples_of_new_tools(written, steps).items()
    assert tool == "show_planted_values"

    async def call() -> CallToolResult:
        async with Client(build_server(steps=(_PlantedStep,), project=golden.open())) as client:
            result = await client.call_tool(tool, {"step": _example(example)(golden)})
        assert isinstance(result, CallToolResult)
        return result

    bounded = await call()
    assert_inline(bounded)
    assert bounded.structured_content is not None
    assert bounded.structured_content["n_points"] == GOLDEN_POINTS
    monkeypatch.setattr(_Bounds, "on_call_tool", _pass_on)
    with pytest.raises(AssertionError, match="more than 65536"):
        assert_inline(await call())


async def test_a_run_with_an_answer_above_the_budget_is_followed_to_its_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The call a long-running step gets here, on a planted one that returns 1e6 values.

    Its answers fit the budget only through the bound.
    """
    monkeypatch.setattr(_runs, "_command", planted_command)
    init_project(tmp_path)
    (tmp_path / GO_ON).touch()
    session = open_project(tmp_path, policy=PathPolicy.STRICT)
    step: Arguments = {"folder": str(tmp_path), "count": GOLDEN_POINTS}
    status = await _run_answer(session, PLANTED, step, LONG_STEPS)
    assert status.structured_content is not None
    assert status.structured_content["n_points"] == GOLDEN_POINTS
    monkeypatch.setattr(_Bounds, "on_call_tool", _pass_on)
    with pytest.raises(AssertionError, match="more than 65536"):
        await _run_answer(session, PLANTED, step, LONG_STEPS)


def test_the_bounds_file_leaves_new_and_long_running_steps_to_this_one() -> None:
    """Nothing while the tables name every step; else the names of the step, and the run tools."""
    written = {*PREPARE, *OTHER, *HELD, *REFUSED}
    plain = tuple(cls for cls in registered_steps() if tool_base(cls) in written - LONG_RUNNING)
    assert tools_called_elsewhere(written, plain) == frozenset()
    assert tools_called_elsewhere(written, (*plain, _PlantedStep)) == {"show_planted_values"}
    assert tools_called_elsewhere({*written, *map(tool_base, LONG_STEPS)}, LONG_STEPS) == {
        "fit_planted_batch",
        "fit_planted_batch_start",
        "fit_planted_batch_commit",
        "fit_planted_design",
        "fit_planted_design_start",
        *RUN_TOOLS,
    }
