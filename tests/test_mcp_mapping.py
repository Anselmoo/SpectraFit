"""Each generated MCP tool maps to exactly one public library function.

The mapping is read from the generator, not written by hand: for every registered step the
generator makes a view tool and, unless the step is view-only, a commit tool. Each tool handler is
called with a recording stand-in for the library, and must reach exactly one public function: the
view tool `run_view_step` (`plan_step_writes` for a `files` step), the commit tool `commit_step`.
The commit tool also reads its argument with `approval_from_token`, the library's "no token is a
dry run" rule that sits in front of `commit_step`; at a client that can be asked it
reaches `commit_after_consent` instead. The check drives the function the adapter registers with
FastMCP, not the generator's handler, so a call the adapter adds is found. The server must offer
no tool the generator did not make. The check runs on planted violations too, so it can fail.
"""

import asyncio
import inspect
import sys
import types
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar, Final, cast, override

import pytest
from fastmcp import Client, Context, FastMCP
from fastmcp.tools.function_tool import FunctionTool
from pydantic import BaseModel

import spectrafit
from spectrafit.mcp import _adapter, _generator, build_server
from spectrafit.mcp._adapter import _can_elicit, _register, _translated
from spectrafit.mcp._generator import MCP_PREFIX, GeneratedTool, generate_tools
from spectrafit.project import approval, operations
from spectrafit.project.approval import ApprovalGate, DryRun
from spectrafit.project.operations import CommitOutcome
from spectrafit.project.session import ProjectSession
from spectrafit.steps import Door, FetchDocument, Step, Unit, registered_steps
from spectrafit.steps.files import PlannedWrites

SRC: Final = Path(spectrafit.__file__).resolve().parent
PLANTS: Final = Path(__file__).resolve()
COMMIT_SUFFIX: Final = "_commit"
COMMIT_TARGET: Final = "spectrafit.project.operations.commit_step"
APPROVAL_TARGET: Final = "spectrafit.project.approval.approval_from_token"
VIEW_TARGET: Final = "spectrafit.project.operations.run_view_step"
FILES_TARGET: Final = "spectrafit.project.operations.plan_step_writes"
CONSENT_TARGET: Final = "spectrafit.project.operations.commit_after_consent"


def _generated(steps: tuple[type[Step], ...]) -> tuple[GeneratedTool, ...]:
    return generate_tools(steps, project=None, gate=ApprovalGate())


def _is_public(name: str) -> bool:
    """Tell whether a dotted module or qualified name has no private part.

    Args:
        name (str): A module name or a function qualname, e.g. `spectrafit.steps` or
            `ApprovalGate.issue`.

    Returns:
        bool: True when no part starts with an underscore and none is a `<locals>` or `<lambda>`
        scope. `__init__` is judged by its class (see `_library_name`).
    """
    return not any(part.startswith(("_", "<")) for part in name.split("."))


def _library_name(frame: types.FrameType) -> str | None:
    """Name the public spectrafit function or class a profile `call` event enters.

    The rule: the code lives under `src/spectrafit`, its module and qualified name have no
    private part, and `Class.__init__` stands for the construction of the public `Class`. Any other
    dunder method, a nested function and everything private is not a public function.

    Args:
        frame (types.FrameType): The frame of the called code.

    Returns:
        str | None: The dotted public name, or None when the call is not into the public library.
    """
    code = frame.f_code
    module = str(frame.f_globals.get("__name__", ""))
    if not Path(code.co_filename).is_relative_to(SRC) or not _is_public(module):
        return None
    qualname = code.co_qualname
    if qualname.endswith(".__init__"):
        owner = type(frame.f_locals.get("self"))
        qualname = owner.__qualname__
        module = owner.__module__
        if not Path(inspect.getfile(inspect.getmodule(owner) or spectrafit)).is_relative_to(SRC):
            return None
    return f"{module}.{qualname}" if _is_public(qualname) and _is_public(module) else None


def _made_by(frame: types.FrameType, handler_code: types.CodeType) -> bool:
    """Tell whether the handler itself made the call that entered `frame`.

    The caller chain may pass through private spectrafit frames (a private helper of the
    library) and through the planted handlers of this file, which stand for adapter or
    generator code, but ends at the handler. A call made by a public function or by code outside
    `src/spectrafit` is that function's own business and not the handler's.

    Args:
        frame (types.FrameType): The called frame.
        handler_code (types.CodeType): The code object of the handler.

    Returns:
        bool: True when the handler is the first non-private caller.
    """
    caller = frame.f_back
    while caller is not None and caller.f_code is not handler_code:
        filename = Path(caller.f_code.co_filename)
        private = filename.is_relative_to(SRC) and _library_name(caller) is None
        if not private and filename != PLANTS:
            return False
        caller = caller.f_back
    return caller is not None


LEGACY_VERSION: Final = "2025-06-18"
"""A legacy-era protocol version: a client of this era can be asked (elicitation)."""


def _context(*, elicit: bool) -> SimpleNamespace:
    """A stand-in for the FastMCP request context, as far as the commit wrapper reads it.

    Args:
        elicit (bool): Whether the client declared elicitation.

    Returns:
        SimpleNamespace: The protocol version and the client capabilities.
    """
    capabilities = SimpleNamespace(elicitation=SimpleNamespace() if elicit else None)
    return SimpleNamespace(
        request_context=SimpleNamespace(protocol_version=LEGACY_VERSION),
        session=SimpleNamespace(client_capabilities=capabilities),
    )


def _registered(tool: GeneratedTool) -> Callable[..., object]:
    """Give the function `_register` hands to FastMCP for one tool: what the server runs.

    Args:
        tool (GeneratedTool): The generated tool.

    Returns:
        Callable[..., object]: The registered function.
    """
    server = FastMCP("mapping")
    _register(server, tool)
    registered = asyncio.run(server.get_tool(tool.name))
    assert isinstance(registered, FunctionTool)
    return registered.fn


def _called_functions(
    monkeypatch: pytest.MonkeyPatch,
    tool: GeneratedTool,
    step_cls: type[Step],
    *,
    elicit: bool = False,
) -> list[str]:
    """Call the function the server registers for one tool and list the public calls it makes.

    `run_view_step`, `plan_step_writes`, `commit_step` and `commit_after_consent` are replaced
    by empty stand-ins that stay in the record under their real names, so a step's own body is
    not run. A sys.setprofile hook then records each call into the public library that the
    registered function makes itself: directly or through private spectrafit helpers (the
    adapter's and the generator's), but not what a public function calls in turn. Code outside
    `src/spectrafit` (pydantic, FastMCP, the standard library) is not recorded.

    Args:
        monkeypatch (pytest.MonkeyPatch): Installs and removes the stand-ins.
        tool (GeneratedTool): The generated tool; a tool that is not read-only is called as a
            commit tool, with a token and a context. `_problems` checks that role by name.
        step_cls (type[Step]): The step class the tool was generated from.
        elicit (bool): For a commit tool, whether the client can be asked.

    Returns:
        list[str]: The dotted name of each public library function called, in call order.
    """

    def run_view_step(step: Step, output: type[BaseModel], **_: object) -> BaseModel:
        del step
        return output.model_construct()

    def plan_step_writes(step: Step, **_: object) -> BaseModel:
        del step
        return PlannedWrites.model_construct()

    def commit_step(step: Step, **_: object) -> CommitOutcome:
        del step
        return CommitOutcome.model_construct()

    async def commit_after_consent(step: Step, **_: object) -> CommitOutcome:
        del step
        return CommitOutcome.model_construct()

    standins = {
        run_view_step.__code__: VIEW_TARGET,
        plan_step_writes.__code__: FILES_TARGET,
        commit_step.__code__: COMMIT_TARGET,
        commit_after_consent.__code__: CONSENT_TARGET,
    }
    function = _registered(tool)
    assert isinstance(function, types.FunctionType)
    handler_code = function.__code__
    calls: list[str] = []

    def entered(frame: types.FrameType) -> str | None:
        return standins.get(frame.f_code) or _library_name(frame)

    def profile(frame: types.FrameType, event: str, _arg: object) -> None:
        name = entered(frame) if event == "call" else None
        if name is not None and _made_by(frame, handler_code):
            calls.append(name)

    monkeypatch.setattr(_generator, "run_view_step", run_view_step)
    monkeypatch.setattr(_generator, "plan_step_writes", plan_step_writes)
    monkeypatch.setattr(_generator, "commit_step", commit_step)
    monkeypatch.setattr(_generator, "commit_after_consent", commit_after_consent)
    step = step_cls.model_construct()
    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        if not tool.read_only:
            asyncio.run(function(step, None, _context(elicit=elicit)))
        else:
            function(step)
    finally:
        sys.setprofile(previous)
    return calls


def _problems(
    monkeypatch: pytest.MonkeyPatch,
    steps: tuple[type[Step], ...],
    tools: tuple[GeneratedTool, ...],
) -> list[str]:
    """Check the tools against their steps; an empty list means every tool maps to one function.

    Args:
        monkeypatch (pytest.MonkeyPatch): Installs the recording stand-ins.
        steps (tuple[type[Step], ...]): The steps the tools were generated from.
        tools (tuple[GeneratedTool, ...]): The tools to check.

    Returns:
        list[str]: One sentence per violation.
    """
    by_name: dict[str, tuple[type[Step], list[str]]] = {}
    commits: set[str] = set()
    for step_cls in steps:
        base = f"{MCP_PREFIX[step_cls.unit]}_{step_cls.kind}"
        view = FILES_TARGET if step_cls.effect == "files" else VIEW_TARGET
        by_name[base] = (step_cls, [view])
        if not step_cls.view_only:
            by_name[f"{base}{COMMIT_SUFFIX}"] = (step_cls, [APPROVAL_TARGET, COMMIT_TARGET])
            commits.add(f"{base}{COMMIT_SUFFIX}")
    problems: list[str] = []
    names = [tool.name for tool in tools]
    problems.extend(
        f"{name}: two tools share the name" for name in set(names) if names.count(name) > 1
    )
    problems.extend(
        f"{name}: no tool for a step of the registry" for name in by_name.keys() - set(names)
    )
    for tool in tools:
        if tool.name not in by_name:
            problems.append(f"{tool.name}: not generated from any step")
            continue
        step_cls, targets = by_name[tool.name]
        reached = _called_functions(monkeypatch, tool, step_cls)
        if reached != targets:
            problems.append(f"{tool.name}: reaches {reached}, expected exactly {targets!r}")
        if tool.name in commits:
            asked = _called_functions(monkeypatch, tool, step_cls, elicit=True)
            if asked != [CONSENT_TARGET]:
                problems.append(f"{tool.name}: asking reaches {asked}, expected {CONSENT_TARGET}")
        problems.extend(
            f"{tool.name}: target {target} is not public"
            for target in targets
            if any(part.startswith("_") for part in target.split("."))
        )
        if tool.read_only == (tool.name in commits):
            problems.append(f"{tool.name}: read_only does not match the view/commit role")
    return problems


@pytest.mark.structural
def test_every_generated_tool_maps_to_exactly_one_public_library_function(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = registered_steps()
    tools = _generated(steps)
    assert len(steps) > 0
    assert len(tools) == len(steps) + sum(not step.view_only for step in steps)
    assert _problems(monkeypatch, steps, tools) == []


def test_the_public_targets_exist_with_public_names() -> None:
    for function, target in (
        (operations.commit_step, COMMIT_TARGET),
        (operations.run_view_step, VIEW_TARGET),
        (operations.plan_step_writes, FILES_TARGET),
        (approval.approval_from_token, APPROVAL_TARGET),
    ):
        assert inspect.isfunction(function)
        assert f"{function.__module__}.{function.__name__}" == target
    for step_cls in registered_steps():
        assert step_cls.run is not Step.run, f"{step_cls.kind} does not override Step.run"
        assert _is_public(step_cls.run.__qualname__)


def test_the_server_offers_exactly_the_generated_tools() -> None:
    steps = registered_steps()
    expected = {tool.name for tool in _generated(steps)}

    async def offered() -> list[str]:
        async with Client(build_server(steps=steps)) as client:
            return [tool.name for tool in await client.list_tools()]

    names = asyncio.run(offered())
    assert len(names) == len(set(names))
    assert set(names) == expected


class PlantedOut(BaseModel):
    """Output of the planted step."""

    value: int = 0


class PlantedStep(Step):
    """A step used only to plant violations."""

    unit: ClassVar[Unit] = "read"
    kind: ClassVar[str] = "planted_mapping"
    summary: ClassVar[str] = "A planted step."
    output_model: ClassVar[type[BaseModel]] = PlantedOut

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> BaseModel:
        """Return a fixed output."""
        del fetch
        return PlantedOut()


def _two_functions_view(
    step_cls: type[Step], name: str, project: ProjectSession | None
) -> Callable[[Step], BaseModel]:
    del step_cls, name

    def handler(step: Step) -> BaseModel:
        _generator.run_view_step(step, PlantedOut, project=project, door="mcp")
        _generator.commit_step(
            step, approval=DryRun(), project=project, gate=ApprovalGate(), door="mcp"
        )
        return _generator.run_view_step(step, PlantedOut, project=project, door="mcp")

    return handler


@pytest.mark.structural
def test_a_view_tool_that_reaches_two_library_functions_is_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = (PlantedStep,)
    assert _problems(monkeypatch, steps, _generated(steps)) == []
    monkeypatch.setattr(_generator, "_view_handler", _two_functions_view)
    problems = _problems(monkeypatch, steps, _generated(steps))
    assert len(problems) == 1
    assert problems[0].startswith("read_planted_mapping: reaches")


def _scratch_view(
    step_cls: type[Step], name: str, project: ProjectSession | None
) -> Callable[[Step], BaseModel]:
    del step_cls, name

    def handler(step: Step) -> BaseModel:
        registered_steps()
        ApprovalGate()
        return _generator.run_view_step(step, PlantedOut, project=project, door="mcp")

    return handler


@pytest.mark.structural
def test_a_view_tool_that_calls_other_public_functions_before_run_is_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = (PlantedStep,)
    monkeypatch.setattr(_generator, "_view_handler", _scratch_view)
    (tool, _commit) = _generated(steps)
    reached = _called_functions(monkeypatch, tool, PlantedStep)
    assert reached == [
        "spectrafit.steps.registered_steps",
        "spectrafit.project.approval.ApprovalGate",
        VIEW_TARGET,
    ]
    problems = _problems(monkeypatch, steps, _generated(steps))
    assert len(problems) == 1
    assert problems[0].startswith("read_planted_mapping: reaches")


@pytest.mark.structural
def test_a_private_helper_does_not_hide_a_public_call(monkeypatch: pytest.MonkeyPatch) -> None:
    steps = (PlantedStep,)

    def through_helper(
        step_cls: type[Step], name: str, project: ProjectSession | None
    ) -> Callable[[Step], BaseModel]:
        del step_cls, name
        # the private `_translated` wrapper of the adapter calls the public function
        hidden = _translated(cast("Callable[[], BaseModel]", registered_steps))

        def handler(step: Step) -> BaseModel:
            hidden()
            return _generator.run_view_step(step, PlantedOut, project=project, door="mcp")

        return handler

    monkeypatch.setattr(_generator, "_view_handler", through_helper)
    (tool, _commit) = _generated(steps)
    assert _called_functions(monkeypatch, tool, PlantedStep) == [
        "spectrafit.steps.registered_steps",
        VIEW_TARGET,
    ]


@pytest.mark.structural
def test_a_tool_without_a_step_and_a_missing_tool_are_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = (PlantedStep,)
    tools = _generated(steps)
    stray = tools[0].model_copy(update={"name": "read_hand_written"})
    problems = _problems(monkeypatch, steps, (stray, tools[0], tools[0]))
    assert "read_hand_written: not generated from any step" in problems
    assert "read_planted_mapping: two tools share the name" in problems
    assert "read_planted_mapping_commit: no tool for a step of the registry" in problems


@pytest.mark.structural
def test_a_tool_that_does_not_call_its_library_function_is_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = (PlantedStep,)

    def silent(
        step_cls: type[Step], name: str, project: ProjectSession | None
    ) -> Callable[[Step], BaseModel]:
        del step_cls, name, project

        def handler(step: Step) -> BaseModel:  # own logic instead of calling run_view_step
            del step
            return PlantedOut(value=1)

        return handler

    monkeypatch.setattr(_generator, "_view_handler", silent)
    problems = _problems(monkeypatch, steps, _generated(steps))
    assert len(problems) == 1
    assert "reaches []" in problems[0]


@pytest.mark.structural
@pytest.mark.parametrize("elicit", [False, True])
def test_a_public_call_planted_in_the_registered_commit_wrapper_is_found(
    monkeypatch: pytest.MonkeyPatch, *, elicit: bool
) -> None:
    steps = (PlantedStep,)
    assert _problems(monkeypatch, steps, _generated(steps)) == []
    can_elicit = _can_elicit

    def planted(ctx: Context) -> bool:
        registered_steps()
        return can_elicit(ctx)

    monkeypatch.setattr(_adapter, "_can_elicit", planted)
    (_view, commit) = _generated(steps)
    assert _called_functions(monkeypatch, commit, PlantedStep, elicit=elicit)[0] == (
        "spectrafit.steps.registered_steps"
    )
    problems = _problems(monkeypatch, steps, _generated(steps))
    assert any(p.startswith("read_planted_mapping_commit:") for p in problems), problems


def test_the_error_translation_keeps_annotations_that_were_assigned() -> None:
    """The tool schema is read from them; `functools.wraps` alone drops them from Python 3.14 on."""

    def handler(step: BaseModel) -> BaseModel:
        return step

    handler.__annotations__ = {"step": PlantedStep, "return": PlantedOut}

    assert _translated(handler).__annotations__ == {"step": PlantedStep, "return": PlantedOut}
