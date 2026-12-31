"""Generate tool handlers from step models; free of framework imports.

For each registered step the generator makes a read-only view tool `<prefix>_<kind>` and a
write-like tool `<prefix>_<kind>_commit` guarded by a confirm token, where the prefix is the
step's unit; a view-only step gets the view tool only. Neither contains logic and
neither calls `Step.run`: the view calls `run_view_step` (a `files` step's view calls
`plan_step_writes`), the commit calls `commit_step` with the approval `approval_from_token`
reads, the bound session and the gate, or, at a door that can ask the
user, `commit_after_consent`.

A step that says ``long_running`` gets `<prefix>_<kind>_start` in place of the blocking view, and
a server with such a step has `run_status` and `run_cancel`, once for all of them.
"""

import re
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Mapping
from types import MappingProxyType
from typing import Annotated, Final, Literal, assert_never

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from spectrafit.errors import SpectraFitError, shorten
from spectrafit.mcp._notes import keep_output
from spectrafit.mcp._runs import (
    RUN_CANCEL,
    RUN_STATUS,
    RunInfo,
    RunTable,
    report_model,
    view_output,
)
from spectrafit.project.agent_actions import PROPOSE_TOOL, needs_proposal
from spectrafit.project.approval import ApprovalGate, approval_from_token
from spectrafit.project.operations import (
    Ask,
    CommitOutcome,
    commit_after_consent,
    commit_step,
    plan_step_writes,
    run_view_step,
)
from spectrafit.project.session import ProjectSession
from spectrafit.steps import UNIT_PREFIX, UNITS, Effect, Step, Unit
from spectrafit.steps.extras import Extra, extra_available

_WRITES: Final[Mapping[Effect, str]] = {
    "view": "",
    "operation": "Writes one operation.",
    "files": "Writes the planned files into the project and one operation.",
}

MCP_PREFIX: Final[Mapping[Unit, str]] = UNIT_PREFIX
"""Tool prefix of each unit: its name, so prepare is the `prep_*` group."""

PREFIX_UNIT: Final[Mapping[str, Unit]] = MappingProxyType(
    {MCP_PREFIX[unit]: unit for unit in UNITS}
)
"""The unit of each tool prefix, the inverse of `MCP_PREFIX`."""


class ToolAlias(BaseModel):
    """A tool name fixed by hand.

    Attributes:
        unit (Unit | None): The unit whose prefix the name belongs to, so ``--units`` can place
            it; None for the two run tools, which belong to the whole server.
        tool (str | None): The generated tool that does the name's work; None while no
            registered step does it yet.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    unit: Unit | None
    tool: str | None = None


MCP_ALIASES: Final[Mapping[str, ToolAlias]] = MappingProxyType(
    {
        "fit_batch": ToolAlias(unit="fit"),
        "batch_table": ToolAlias(unit="fit"),
        "watch_poll_once": ToolAlias(unit="project", tool="project_watch_poll_once"),
        "calibration_define": ToolAlias(unit="prepare"),
        "calibration_get": ToolAlias(unit="prepare"),
        "synthetic_generate": ToolAlias(unit="report", tool="report_simulate"),
        "synthetic_scenario": ToolAlias(unit="report", tool="report_synthetic_scenario"),
        "paper_extract": ToolAlias(unit="project"),
        "provenance_link": ToolAlias(unit="project"),
        "project_inventory": ToolAlias(unit="project"),
        "show_figure_render": ToolAlias(unit="show"),
        "prep_apply": ToolAlias(unit="prepare"),
        "prep_chirp_correct": ToolAlias(unit="prepare"),
        "run_status": ToolAlias(unit=None),
        "run_cancel": ToolAlias(unit=None),
    }
)
"""The one table of hand-named tools: name, unit and the generated tool that does its work.

A name here is no extra tool of the server. The synthetic generators are steps of the report unit,
so their tools have the prefix `report`; the calibration names take the prefix `prep`, the prefix of
the prepare unit, so their step tools are ``prep_calibration_*``."""

MAX_LISTED_TOOLS: Final = 120
"""Most tools the default server lists."""

MAX_FIRST_SENTENCE: Final = 160
"""Most characters of the first sentence of a tool description."""


MAX_LISTED_BYTES: Final = 1_000_000
"""Most bytes of the default tool list as compact JSON."""

type Prose = Literal["fields", "none"]
"""How much text a schema keeps: a sentence per class and each field's meaning, or none."""


class UnitSelectionError(SpectraFitError):
    """A `--units` value names no unit prefix, or none at all."""


class ToolBudgetError(SpectraFitError):
    """The server would list more tools, or more bytes, than its budget."""


def _valid_prefixes() -> str:
    return ", ".join(sorted(PREFIX_UNIT))


def parse_units(values: Iterable[str], *, source: str = "--units") -> frozenset[Unit]:
    """Read the unit prefixes of `--units`: each value one prefix or a comma-separated list.

    Args:
        values (Iterable[str]): The values given, e.g. ``["fit"]`` or ``["fit,prep"]``; empty
            parts are skipped.
        source (str): Where the values come from, for the message: the option or the
            environment variable.

    Returns:
        frozenset[Unit]: The selected units.

    Raises:
        UnitSelectionError: A prefix is unknown, or no prefix is given; the message names
            the valid prefixes.
    """
    parts = (part.strip() for value in values for part in value.split(","))
    prefixes = [part for part in parts if part]
    unknown = sorted({prefix for prefix in prefixes if prefix not in PREFIX_UNIT})
    if unknown:
        problem = f"{source} names no unit prefix {', '.join(shorten(p, 32) for p in unknown)}"
        raise UnitSelectionError(problem, f"use one or more of {_valid_prefixes()}")
    if not prefixes:
        problem = f"{source} names no unit"
        raise UnitSelectionError(problem, f"use one or more of {_valid_prefixes()}")
    return frozenset(PREFIX_UNIT[prefix] for prefix in prefixes)


def tools_per_prefix(names: Iterable[str]) -> tuple[tuple[str, int], ...]:
    """Count tools per unit prefix, largest first, ties by prefix.

    Args:
        names (Iterable[str]): Tool names, `<prefix>_<kind>[...]`.

    Returns:
        tuple[tuple[str, int], ...]: Each prefix with its tool count.
    """
    counts = Counter(name.partition("_")[0] for name in names)
    return tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def check_tool_budget(names: Iterable[str], limit: int = MAX_LISTED_TOOLS) -> None:
    """Refuse a tool list longer than the budget, naming the units responsible.

    Args:
        names (Iterable[str]): The listed tool names.
        limit (int): Most tools allowed.

    Raises:
        ToolBudgetError: More than `limit` tools; the message names each unit prefix with
            its count, largest first.
    """
    listed = tuple(names)
    if len(listed) <= limit:
        return
    units = ", ".join(f"{prefix} {count}" for prefix, count in tools_per_prefix(listed))
    problem = f"the server lists {len(listed)} tools, more than {limit} ({units})"
    raise ToolBudgetError(problem, "move steps of the largest units behind --units or merge them")


def check_list_bytes(sizes: Mapping[str, int], limit: int = MAX_LISTED_BYTES) -> None:
    """Refuse a tool list larger than the budget, naming its largest tools.

    Args:
        sizes (Mapping[str, int]): The bytes of each listed tool as compact JSON.
        limit (int): Most bytes allowed for all of them.

    Raises:
        ToolBudgetError: The tools take more than `limit` bytes.
    """
    total = sum(sizes.values())
    if total <= limit:
        return
    largest = sorted(sizes.items(), key=lambda item: (-item[1], item[0]))[:_NAMED_TOOLS]
    named = ", ".join(f"{name} {size}" for name, size in largest)
    problem = f"the tool list takes {total} bytes, more than {limit} (largest: {named})"
    raise ToolBudgetError(problem, "return fewer nested models from the largest tools")


_NAMED_TOOLS: Final = 5
"""How many of the largest tools a refusal names."""

_SENTENCE_END: Final = re.compile(r"(?<=[.!?])(?<!\be\.g\.)(?<!\bi\.e\.)\s")
"""The space after a sentence; one after ``e.g.`` or ``i.e.`` ends none."""
_ATTRIBUTES: Final = "\nAttributes:\n"
_ATTRIBUTE: Final = re.compile(r"^ {4}(\w+)(?: \(.*?\))?: (.*(?:\n {8,}.*)*)", re.MULTILINE)
"""One entry of a Google-style ``Attributes:`` section: the name and its text."""

_VERBATIM: Final = frozenset({"const", "default", "enum", "examples"})
"""Keywords that hold data of the model, not schemas."""
_MAPS: Final = frozenset({"$defs", "patternProperties", "properties"})
"""Keywords that map names to schemas; a name there is never a keyword."""


def _first_sentence(text: str) -> str:
    line = " ".join(text.split())
    end = _SENTENCE_END.search(line)
    return line if end is None else line[: end.start()]


def _field_texts(description: str) -> dict[str, str]:
    """Read the first sentence of each entry in the ``Attributes:`` section of a docstring.

    Args:
        description (str): The docstring of a model, as its schema carries it.

    Returns:
        dict[str, str]: The sentence by field name; empty without such a section.
    """
    section = description.partition(_ATTRIBUTES)[2].partition("\n\n")[0]
    return {name: _first_sentence(text) for name, text in _ATTRIBUTE.findall(section)}


def _text_of(node: Mapping[str, JsonValue], prose: Prose) -> str | None:
    """Choose the description a node keeps.

    Args:
        node (Mapping[str, JsonValue]): The node.
        prose (Prose): How much text the schema keeps.

    Returns:
        str | None: The first sentence of a class, the whole text of a field, or None.
    """
    text = node.get("description")
    if prose == "none" or not isinstance(text, str):
        return None
    return _first_sentence(text) if "properties" in node else text


def _documented(field: JsonValue, text: str | None) -> JsonValue:
    if text is None or not isinstance(field, dict) or {"const", "description"} & field.keys():
        return field
    return {**field, "description": text}


def _compact_map(
    items: Mapping[str, JsonValue], prose: Prose, texts: Mapping[str, str]
) -> dict[str, JsonValue]:
    """Compact each schema of a map; the title of a definition that repeats its name goes.

    Args:
        items (Mapping[str, JsonValue]): The schemas by name.
        prose (Prose): How much text they keep.
        texts (Mapping[str, str]): The docstring's sentence for each field that has one.

    Returns:
        dict[str, JsonValue]: The compact schemas by the same names.
    """
    found: dict[str, JsonValue] = {}
    for name, item in items.items():
        small = _compact(item, prose)
        if isinstance(small, dict) and small.get("title") == name:
            del small["title"]
        found[name] = _documented(small, texts.get(name))
    return found


def _compact(node: JsonValue, prose: Prose) -> JsonValue:
    if isinstance(node, list):
        return [_compact(item, prose) for item in node]
    return compact_schema(node, prose) if isinstance(node, dict) else node


def compact_schema(schema: Mapping[str, JsonValue], prose: Prose) -> dict[str, JsonValue]:
    """Shorten the texts of a tool schema; what it accepts stays exactly the same.

    Pydantic puts whole docstrings into a schema, and a tool list repeats them for every tool.
    Only annotations change: a class keeps the first sentence of its docstring, a field without
    a text of its own gets its sentence from the ``Attributes:`` section, and titles that repeat
    a name go, as does OpenAPI's ``discriminator``, which is no JSON Schema keyword and repeats
    the constants of the alternatives. The full text of a stored type stays in the schema
    resource (``spectrafit://schemas/...``).

    Args:
        schema (Mapping[str, JsonValue]): The schema of the arguments or of the result.
        prose (Prose): ``fields`` for the arguments of a view, ``none`` where a view describes
            the same step already and for results.

    Returns:
        dict[str, JsonValue]: The compact schema.
    """
    described = schema.get("description")
    texts = _field_texts(described) if prose == "fields" and isinstance(described, str) else {}
    found: dict[str, JsonValue] = {}
    for key, value in schema.items():
        if key in _VERBATIM:
            found[key] = value
        elif key in _MAPS and isinstance(value, dict):
            found[key] = _compact_map(value, prose, texts if key == "properties" else {})
        elif key == "description":
            text = _text_of(schema, prose)
            if text is not None:
                found[key] = text
        elif key == "discriminator" or (key == "title" and "properties" not in schema):
            continue
        else:
            found[key] = _compact(value, prose)
    return found


_START_CHECK_TEXT: Final = (
    "Repeat the fit from 8 other start values and warn if one ends clearly lower. The result "
    "stays the same; false leaves it out."
)
"""What the tool of a single fit says of its switch."""


type ViewHandler = Callable[[Step], BaseModel]
"""A view tool: runs the step it is given and returns the step's output."""

type CommitHandler = Callable[[Step, str | None], CommitOutcome]
"""A commit tool: dry-runs or commits the step it is given, with an optional confirm token."""

type ConsentedHandler = Callable[[Step, Ask], Awaitable[CommitOutcome]]
"""The dry run of a commit tool at a door that can ask the user: the token only after a yes."""

type RunHandler = Callable[[str], BaseModel]
"""`run_status` or `run_cancel`: takes the id of a run and tells how it stands."""

type ToolHandler = ViewHandler | CommitHandler | RunHandler
"""Every handler the generator makes. The static type names the base `Step`; the run-time
annotations name the concrete step model, which is what FastMCP reads for the schema."""


class GeneratedTool(BaseModel):
    """A tool ready to be registered by the adapter.

    Attributes:
        name (str): Tool name, `<prefix>_<kind>`, `<prefix>_<kind>_start`,
            `<prefix>_<kind>_commit` or one of the two run tools.
        description (str): English description for the client.
        read_only (bool): True for views, starts and `run_status`, which leave the project as it
            is; False for the write-like commit and for `run_cancel`, which ends work.
        handler (ToolHandler): Typed function whose run-time annotations carry the schema.
        step_cls (type[Step] | None): The step the tool runs; None for a hand-made tool and the
            two run tools.
        consented (ConsentedHandler | None): For a commit tool, its dry run through
            `commit_after_consent`; None for a view.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    name: str
    description: str
    read_only: bool
    handler: ToolHandler
    step_cls: type[Step] | None = None
    consented: ConsentedHandler | None = None


class HiddenTool(BaseModel):
    """A tool the server does not list because its step's optional extra is missing.

    Attributes:
        tool (str): The tool name it would have.
        extra (Extra): The missing extra.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool: str
    extra: Extra


def _needs(step_cls: type[Step]) -> str:
    if not needs_proposal(step_cls):
        return ""
    return f"Propose the same step and parameters first with {PROPOSE_TOOL}. "


def step_tool_names(step_cls: type[Step]) -> tuple[str, ...]:
    """Name the tools of a step: the view and, for a step that writes, the commit twin.

    Args:
        step_cls (type[Step]): The step class.

    Returns:
        tuple[str, ...]: ``<prefix>_<kind>``, or ``<prefix>_<kind>_start`` for a long-running
            step, then ``<prefix>_<kind>_commit`` unless view-only.
    """
    base = f"{MCP_PREFIX[step_cls.unit]}_{step_cls.kind}"
    view = f"{base}_start" if step_cls.long_running else base
    return (view,) if step_cls.view_only else (view, f"{base}_commit")


def _missing_extra(step_cls: type[Step]) -> Extra | None:
    extra = step_cls.requires_extra
    if extra is None or extra_available(extra):
        return None
    return extra


def hidden_tools(steps: Iterable[type[Step]]) -> tuple[HiddenTool, ...]:
    """List the tools of the steps whose extra is missing, in step order.

    Args:
        steps (Iterable[type[Step]]): Step classes to expose.

    Returns:
        tuple[HiddenTool, ...]: Each hidden tool with the extra it waits for.
    """
    hidden: list[HiddenTool] = []
    for step_cls in steps:
        extra = _missing_extra(step_cls)
        if extra is not None:
            hidden += [HiddenTool(tool=name, extra=extra) for name in step_tool_names(step_cls)]
    return tuple(hidden)


def _view_handler(step_cls: type[Step], name: str, project: ProjectSession | None) -> ViewHandler:
    """Make the function that runs the view of a step: a view tool, or the work of a run.

    Args:
        step_cls (type[Step]): The step class.
        name (str): The name the function gets.
        project (ProjectSession | None): The bound project.

    Returns:
        ViewHandler: Calls `run_view_step`, or `plan_step_writes` for a step that writes files; its
            annotations name the step class and the output model.
    """
    effect = step_cls.effect
    match effect:
        case "files":

            def handler(step: Step) -> BaseModel:
                return plan_step_writes(step, project=project, door="mcp")

        case "view" | "operation":
            output = step_cls.output_model
            if step_cls.repeats_starts:
                return _fit_handler(step_cls, name, project)

            def handler(step: Step) -> BaseModel:
                made = run_view_step(step, output, project=project, door="mcp")
                keep_output(made)
                return made

        case _:
            assert_never(effect)
    # The schema comes from the annotations, which must name the concrete step model.
    handler.__annotations__ = {"step": step_cls, "return": view_output(step_cls)}
    handler.__name__ = handler.__qualname__ = name  # shown in validation errors
    return handler


def _fit_handler(step_cls: type[Step], name: str, project: ProjectSession | None) -> ViewHandler:
    """Make the function of a single fit, which also repeats the fit from other start values.

    Args:
        step_cls (type[Step]): The step class.
        name (str): The name the function gets.
        project (ProjectSession | None): The bound project.

    Returns:
        ViewHandler: Runs the step as every view does. Its second argument ``start_check``, beside
            ``step`` since it is no field of the step, leaves the repeats out.
    """
    output = step_cls.output_model

    def handler(step: Step, start_check: bool = True) -> BaseModel:  # noqa: FBT001, FBT002  # the tool argument
        made = run_view_step(step, output, project=project, door="mcp", start_check=start_check)
        keep_output(made)
        return made

    handler.__annotations__ = {
        "step": step_cls,
        "start_check": Annotated[bool, Field(description=_START_CHECK_TEXT)],
        "return": view_output(step_cls),
    }
    handler.__name__ = handler.__qualname__ = name
    return handler


def _start_handler(step_cls: type[Step], name: str, runs: RunTable) -> ViewHandler:
    def handler(step: Step) -> BaseModel:
        return runs.start(name, step)

    handler.__annotations__ = {"step": step_cls, "return": RunInfo}
    handler.__name__ = handler.__qualname__ = name
    return handler


def _view_tool(
    step_cls: type[Step], name: str, project: ProjectSession | None, runs: RunTable
) -> GeneratedTool:
    if not step_cls.long_running:
        handler, description = _view_handler(step_cls, name, project), step_cls.summary
    else:
        handler = _start_handler(step_cls, name, runs)
        description = (
            f"{step_cls.summary} It runs in the background and returns a run_id at once: "
            f"{RUN_STATUS} gives the result, {RUN_CANCEL} stops it."
        )
    return GeneratedTool(
        name=name, description=description, read_only=True, handler=handler, step_cls=step_cls
    )


def _run_tools(step_classes: tuple[type[Step], ...], runs: RunTable) -> tuple[GeneratedTool, ...]:
    """Make the two tools of the background runs, one pair for all long-running steps.

    Args:
        step_classes (tuple[type[Step], ...]): The long-running steps the server exposes.
        runs (RunTable): The runs of the server.

    Returns:
        tuple[GeneratedTool, ...]: `run_status` and `run_cancel`; none without such a step.
    """
    if not step_classes:
        return ()

    def status(run_id: str) -> BaseModel:
        return runs.status(run_id)

    def cancel(run_id: str) -> BaseModel:
        return runs.cancel(run_id)

    status.__annotations__ = {"run_id": str, "return": report_model(step_classes)}
    cancel.__annotations__ = {"run_id": str, "return": RunInfo}
    status.__name__ = status.__qualname__ = RUN_STATUS
    cancel.__name__ = cancel.__qualname__ = RUN_CANCEL
    return (
        GeneratedTool(
            name=RUN_STATUS,
            description=(
                "Tell how a background run stands and, once it is finished, give its output. "
                "run_id is the id a _start tool returned; ask again while the state is running."
            ),
            read_only=True,
            handler=status,
        ),
        GeneratedTool(
            name=RUN_CANCEL,
            description=(
                "Stop a background run; its work ends and its output is lost. run_id is the id a "
                "_start tool returned. A run that has ended stays as it is."
            ),
            read_only=False,
            handler=cancel,
        ),
    )


def _commit_handler(
    step_cls: type[Step],
    name: str,
    project: ProjectSession | None,
    gate: ApprovalGate,
) -> CommitHandler:
    def handler(step: Step, confirm_token: str | None = None) -> CommitOutcome:
        return commit_step(
            step,
            approval=approval_from_token(confirm_token),
            project=project,
            gate=gate,
            door="mcp",
        )

    handler.__annotations__ = {
        "step": step_cls,
        "confirm_token": str | None,
        "return": CommitOutcome,
    }
    handler.__name__ = handler.__qualname__ = name
    return handler


def _consented_handler(project: ProjectSession | None, gate: ApprovalGate) -> ConsentedHandler:
    async def handler(step: Step, ask: Ask) -> CommitOutcome:
        return await commit_after_consent(step, ask=ask, project=project, gate=gate)

    return handler


def generate_tools(
    steps: Iterable[type[Step]],
    *,
    project: ProjectSession | None,
    gate: ApprovalGate,
) -> tuple[GeneratedTool, ...]:
    """Generate the view tool of every step class and the commit tool of every step that writes.

    The view tool of a long-running step only starts the work, and the two run tools follow the
    tools of the steps where there is such a step.

    Args:
        steps (Iterable[type[Step]]): Step classes to expose.
        project (ProjectSession | None): The bound project of the server; None is unbound,
            which refuses every commit and every path field.
        gate (ApprovalGate): Confirm-token gate shared by all commit tools.

    Returns:
        tuple[GeneratedTool, ...]: A view and a commit tool per step, in step order; a view-only
            step has no commit tool, and a step whose extra is missing has none.
    """
    tools: list[GeneratedTool] = []
    runs = RunTable(project)
    # a step whose extra is missing is hidden; `hidden_tools` names it in the status resource
    offered = tuple(step_cls for step_cls in steps if _missing_extra(step_cls) is None)
    for step_cls in offered:
        view, *commits = step_tool_names(step_cls)
        tools.append(_view_tool(step_cls, view, project, runs))
        tools += [
            GeneratedTool(
                name=name,
                description=(
                    f"{step_cls.summary} {_WRITES[step_cls.effect]} {_needs(step_cls)}Without "
                    "confirm_token this is a dry run that writes nothing. It returns a single-use "
                    "confirm_token bound to these exact parameters, to call again with, or the "
                    f"reason why there is none and the next step. {view} describes the fields."
                ),
                read_only=False,
                handler=_commit_handler(step_cls, name, project, gate),
                step_cls=step_cls,
                consented=_consented_handler(project, gate),
            )
            for name in commits
        ]
    long_running = tuple(step_cls for step_cls in offered if step_cls.long_running)
    return (*tools, *_run_tools(long_running, runs))
