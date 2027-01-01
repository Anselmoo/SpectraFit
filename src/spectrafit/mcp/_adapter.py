"""The only module that imports FastMCP.

Everything else is a library type. This adapter builds the server, registers the generated
tools, the `host_info` and name-table resources, and translates library errors into tool
errors.
"""

import base64
import functools
import inspect
import json
import os
import re
import sys
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Final, TypeIs, override

from fastmcp import Context, FastMCP
from fastmcp.dependencies import CurrentContext
from fastmcp.exceptions import MCPError, PromptError, ResourceError, ToolError
from fastmcp.exceptions import ValidationError as ArgumentsError
from fastmcp.prompts import Prompt
from fastmcp.prompts.function_prompt import FunctionPrompt
from fastmcp.server.elicitation import AcceptedElicitation
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import ToolResult
from fastmcp.tools.function_tool import FunctionTool
from mcp_types import (
    CallToolRequestParams,
    ContentBlock,
    ImageContent,
    TextContent,
    ToolAnnotations,
)
from mcp_types.version import MODERN_PROTOCOL_VERSIONS
from pydantic import BaseModel, Field, JsonValue, ValidationError
from pydantic_core import to_json

import spectrafit
from spectrafit.errors import (
    SpectraFitError,
    raised_in_validation,
    shorten,
    spec_error,
    terminal_line,
)
from spectrafit.mcp._bounds import (
    MAX_INLINE_BYTES,
    PAGE_BYTES,
    PAGE_POINTS,
    OversizeSummary,
    ResultCache,
    bound,
    read_page,
    within,
)
from spectrafit.mcp._generator import (
    CommitHandler,
    GeneratedTool,
    RunHandler,
    ToolHandler,
    UnitSelectionError,
    ViewHandler,
    compact_schema,
    generate_tools,
    hidden_tools,
    parse_units,
)
from spectrafit.mcp._models import Era, HostInfo
from spectrafit.mcp._notes import (
    fit_note,
    fit_of,
    noise_note,
    outputs_kept,
    start_check_note,
    values_note,
    warning_note,
)
from spectrafit.mcp._preview import preview_png
from spectrafit.mcp._prompts import (
    ARGUMENT_SCHEMA_KEY,
    PromptSpec,
    listed_prompts,
    render_prompt,
)
from spectrafit.mcp._resources import (
    ResourceSpec,
    TemplateSpec,
    project_resources,
    static_resources,
    static_templates,
    tool_status,
    tool_status_resource,
)
from spectrafit.mcp._runs import RUN_STATUS
from spectrafit.project.annotation_export import notices_heard
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.operations import Ask, CommitOutcome
from spectrafit.project.session import (
    ProjectBindingError,
    ProjectSession,
    binding_root,
    open_project,
)
from spectrafit.project.settings import apply_log_level
from spectrafit.steps import UNIT_PREFIX, UNITS, Step, Unit, registered_steps
from spectrafit.steps.paths import PathPolicy

SERVER_NAME = "SpectraFit"
HOST_INFO_URI = "spectrafit://host_info"
_JSON = "application/json"
_CONTEXT: Final = CurrentContext()
"""FastMCP injects the request context into a parameter with this default; not in the schema."""


def _translated[**P, T: BaseModel](handler: Callable[P, T]) -> Callable[P, T]:
    # Library errors become client-visible tool errors; the tool keeps the handler's signature.
    @functools.wraps(handler)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        try:
            return handler(*args, **kwargs)
        except SpectraFitError as error:
            raise ToolError(str(error)) from error

    # From Python 3.14 on, wraps() leaves out annotations that were assigned, as the handlers' are.
    wrapper.__annotations__ = handler.__annotations__
    return wrapper


def _is_run(handler: ToolHandler) -> TypeIs[RunHandler]:
    # the two run tools take the id of a run and no step
    return "run_id" in inspect.signature(handler).parameters


def _is_view(handler: ToolHandler) -> TypeIs[ViewHandler]:
    # a view takes the step, and for a single fit a switch; a commit takes the confirm token
    return not _is_run(handler) and "confirm_token" not in inspect.signature(handler).parameters


def _translated_tool(handler: ToolHandler) -> ToolHandler:
    # each branch wraps one exact handler shape, so no signature is widened to `...`
    if _is_run(handler):
        return _translated(handler)
    if _is_view(handler):
        return _translated(handler)
    return _translated(handler)


def _annotations(read_only: bool) -> ToolAnnotations | None:  # noqa: FBT001 -- one flag, one hint set
    # Hints only: the confirm-token gate refuses, never the client UI.
    if read_only:
        return ToolAnnotations(read_only_hint=True, open_world_hint=False)
    return ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)


def _can_elicit(ctx: Context) -> bool:
    # Legacy push only: a modern-era connection has no back-channel to ask on.
    request = ctx.request_context
    if request is None or request.protocol_version in MODERN_PROTOCOL_VERSIONS:
        return False
    capabilities = getattr(ctx.session, "client_capabilities", None)
    return getattr(capabilities, "elicitation", None) is not None


def _asker(ctx: Context) -> Ask:
    # Maps the client's answer to the library's yes/no: only accept with true is a yes.
    async def ask(question: str) -> bool:
        try:
            answer = await ctx.elicit(question, bool)
        except (ToolError, MCPError, ValueError):  # ValueError: content that is no bool
            return False
        return isinstance(answer, AcceptedElicitation) and answer.data is True

    return ask


def _is_commit(handler: ToolHandler) -> TypeIs[CommitHandler]:
    return not _is_run(handler) and not _is_view(handler)


def _commit_with_consent(
    tool: GeneratedTool,
) -> Callable[[Step, str | None, Context], Awaitable[CommitOutcome]]:
    handler, consented, step_cls = tool.handler, tool.consented, tool.step_cls
    if consented is None or step_cls is None or not _is_commit(handler):
        message = f"{tool.name} is no generated commit tool"
        raise TypeError(message)

    async def commit(
        step: Step, confirm_token: str | None = None, ctx: Context = _CONTEXT
    ) -> CommitOutcome:
        try:
            if confirm_token is None and _can_elicit(ctx):
                return await consented(step, _asker(ctx))
            return handler(step, confirm_token)
        except SpectraFitError as error:
            raise ToolError(str(error)) from error

    commit.__annotations__ = {
        "step": step_cls,
        "confirm_token": str | None,
        "ctx": Context,
        "return": CommitOutcome,
    }
    commit.__name__ = commit.__qualname__ = tool.name
    return commit


def _output_schema(returned: object) -> dict[str, JsonValue] | None:
    """Give the output schema of a tool: its output model or an `OversizeSummary`.

    Args:
        returned (object): The return annotation of the tool's handler.

    Returns:
        dict[str, JsonValue] | None: An object schema with the two alternatives, their
            definitions hoisted to the root where the references point; None when the handler
            returns no concrete model, so FastMCP declares none.
    """
    if (
        not (isinstance(returned, type) and issubclass(returned, BaseModel))
        or returned is BaseModel
    ):
        return None
    own = returned.model_json_schema(mode="serialization")
    summary = OversizeSummary.model_json_schema(mode="serialization")
    definitions = {**own.pop("$defs", {}), **summary.pop("$defs", {})}
    schema: dict[str, JsonValue] = {"type": "object", "anyOf": [own, summary]}
    if definitions:
        schema["$defs"] = definitions
    return schema


def _register(
    server: FastMCP, tool: GeneratedTool, *, output_schemas: bool = False
) -> dict[str, JsonValue] | None:
    """Add one generated tool with schemas short enough for the list budget.

    A view describes its fields; its commit twin takes the same step, so its schema repeats the
    structure without the texts. `compact_schema` changes no constraint. The schema of the results
    is almost half of the list and a client needs none to read a result, so the tool names it only
    where the server was asked to; the structured result is the same either way.

    Args:
        server (FastMCP): The server.
        tool (GeneratedTool): The tool.
        output_schemas (bool): Whether the tool list carries the schema of the results.

    Returns:
        dict[str, JsonValue] | None: The schema of the results, for the resource that gives it;
            None when the handler returns no concrete model.
    """
    function = (
        _translated_tool(tool.handler) if tool.consented is None else _commit_with_consent(tool)
    )
    output = _output_schema(function.__annotations__.get("return"))
    listed = output if output_schemas else None
    made = FunctionTool.from_function(
        function,
        name=tool.name,
        description=tool.description,
        annotations=_annotations(tool.read_only),
        output_schema=None if listed is None else compact_schema(listed, "none"),
    )
    arguments = compact_schema(made.parameters, "fields" if tool.read_only else "none")
    server.add_tool(made.model_copy(update={"parameters": arguments}))
    return output


def _register_output_schemas(
    server: FastMCP, prefix: str, schemas: Mapping[str, dict[str, JsonValue]]
) -> None:
    """Register the resource that gives the schema of a tool's results, its fields described.

    It belongs to the unit by its URI prefix, so ``--units`` lists it with that unit's tools.

    Args:
        server (FastMCP): The server.
        prefix (str): The unit's tool prefix.
        schemas (Mapping[str, dict[str, JsonValue]]): The schema of each tool of the unit by name.
    """

    def reader(tool: str) -> str:
        schema = schemas.get(tool)
        if schema is None:
            problem = f"{prefix} has no tool {shorten(tool)} with an output schema"
            message = f"{problem}. Next step: name a tool of the tool list, such as {min(schemas)}"
            raise ResourceError(message)
        return json.dumps(compact_schema(schema, "fields"), separators=(",", ":"))

    server.resource(
        f"spectrafit://{prefix}/output-schema/{{tool}}",
        name=f"{prefix}/output-schema",
        mime_type=_JSON,
        description=(
            f"The JSON Schema of the structured result of one {prefix} tool, named as in the tool "
            "list, which leaves these schemas out."
        ),
    )(reader)


def _shown(tool: str, tree: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Give the step output a result carries: of a finished run its output, else the result itself.

    Args:
        tool (str): The tool that was called.
        tree (dict[str, JsonValue]): Its structured content.

    Returns:
        dict[str, JsonValue]: What the note and the image are made from.
    """
    output = tree.get("output") if tool == RUN_STATUS else None
    return output if isinstance(output, dict) else tree


def _fit_notes(shown: dict[str, JsonValue]) -> tuple[list[str], list[str]]:
    """Write the text blocks of a fit.

    Args:
        shown (dict[str, JsonValue]): The step output a result carries.

    Returns:
        tuple[list[str], list[str]]: The notes of every answer, then the one that only a summary
            needs; both empty for an output that is no fit.
    """
    fit = fit_of(shown)
    if fit is None:
        return [], []
    always = (warning_note(fit.shown_warnings, {w.kind for w in fit.warnings}), fit_note(fit))
    values = values_note(fit)
    return [note for note in always if note is not None], [] if values is None else [values]


class _Bounds(Middleware):
    """Keep every tool result within the inline budget and give a preview as an image.

    A result whose structured content and text blocks together exceed `MAX_INLINE_BYTES` is
    replaced by an `OversizeSummary`, and its full output is kept for the paged resource of the
    tool's unit. A fit also gets a text block with its profile intervals and the call for a missing
    one (`fit_note`) and one with the shown warnings its list leaves out (`warning_note`); a
    summarised fit one with its values and the id to commit (`values_note`); a checked fit, a joint
    fit and a report one on other start values (`start_check_note`); and an export that
    carries notes of the project one that says so (`notices_heard`); all count in the
    budget, the values only in that of the summary, so they turn no inline answer into one. A
    result that carries a prepared signal also gets a PNG of it as image content, which
    is no part of the inline budget and has its own (`MAX_IMAGE_BYTES`).
    """

    def __init__(self, cache: ResultCache) -> None:
        """Keep the server's cache of oversize outputs.

        Args:
            cache (ResultCache): Where an oversize output is kept for its pages.
        """
        self._cache = cache

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[CallToolRequestParams],
        call_next: CallNext[CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        """Run the tool; replace an oversize result by its summary, add the notes and the image.

        Args:
            context (MiddlewareContext[CallToolRequestParams]): The call.
            call_next (CallNext[CallToolRequestParams, ToolResult]): The rest of the chain.

        Returns:
            ToolResult: The tool's result, or its summary, and the notes and the image it has.
        """
        with notices_heard() as notices, outputs_kept() as outputs:
            result = await call_next(context)
        tree = result.structured_content
        if tree is None:
            return result
        prefix = context.message.name.partition("_")[0]
        texts = [block.text for block in result.content if isinstance(block, TextContent)]
        shown = _shown(context.message.name, tree)
        fitted, values = _fit_notes(shown)
        starts = [note for note in map(start_check_note, outputs) if note is not None]
        notes = [*starts, *fitted, *notices]
        limit = MAX_INLINE_BYTES - sum(len(to_json(note)) for note in notes)
        noise = noise_note(shown)
        kept = 0 if noise is None else 2 * len(to_json(noise))
        room = limit - kept
        summary = bound(tree, texts, cache=self._cache, uri_prefix=prefix, limit=room)
        image = preview_png(shown)
        if summary is None and image is None and not notes:
            return result
        content: list[ContentBlock] = list(result.content)
        if summary is not None:
            summary = within(summary, room - sum(len(to_json(note)) for note in values))
            if noise is not None:
                summary = summary.model_copy(update={"note": f"{summary.note} {noise}"})
            content = [TextContent(type="text", text=summary.model_dump_json())]
            tree = summary.model_dump(mode="json")
            notes = [*values, *notes]
        content += [TextContent(type="text", text=note) for note in notes]
        if image is not None:
            data = base64.b64encode(image).decode("ascii")
            content.append(ImageContent(type="image", data=data, mime_type="image/png"))
        return ToolResult(content=content, structured_content=tree, meta=result.meta)


def _prompt(spec: PromptSpec) -> FunctionPrompt:
    # One str keyword per argument, so FastMCP lists exactly the spec's arguments.
    def render(**arguments: str | None) -> str:
        given = {name: value for name, value in arguments.items() if value is not None}
        try:
            return render_prompt(spec, given)
        except SpectraFitError as error:
            raise PromptError(str(error)) from error

    parameters = [
        inspect.Parameter(
            argument.name,
            inspect.Parameter.KEYWORD_ONLY,
            default=inspect.Parameter.empty if argument.required else None,
            annotation=(
                Annotated[str, Field(description=argument.description)]
                if argument.required
                else Annotated[str | None, Field(description=argument.description)]
            ),
        )
        for argument in spec.arguments
    ]
    signature = inspect.Signature(parameters, return_annotation=str)
    render.__signature__ = signature  # ty: ignore[missing-attribute]  FastMCP reads the signature
    render.__annotations__ = {p.name: p.annotation for p in parameters} | {"return": str}
    render.__name__ = render.__qualname__ = spec.name
    meta = {ARGUMENT_SCHEMA_KEY: spec.argument_schema()}
    return Prompt.from_function(render, name=spec.name, description=spec.description, meta=meta)


def _register_resource(server: FastMCP, spec: ResourceSpec) -> None:
    read = spec.read

    def reader() -> str:
        try:
            return read()
        except SpectraFitError as error:
            raise ResourceError(str(error)) from error

    server.resource(
        spec.uri,
        name=spec.uri.removeprefix("spectrafit://"),
        mime_type=_JSON,
        description=spec.description,
    )(reader)


def _register_template(server: FastMCP, spec: TemplateSpec) -> None:
    read = spec.read

    def reader(item: str) -> str:
        try:
            return read(item)
        except SpectraFitError as error:
            raise ResourceError(str(error)) from error

    server.resource(
        spec.uri,
        name=spec.uri.removeprefix("spectrafit://").removesuffix("/{item}"),
        mime_type=_JSON,
        description=spec.description,
    )(reader)


def _register_result_pages(server: FastMCP, prefix: str, cache: ResultCache) -> None:
    """Register the resource that pages the oversize outputs of one unit's tools.

    It belongs to the unit by its URI prefix, so ``--units`` lists it with that unit's tools.

    Args:
        server (FastMCP): The server.
        prefix (str): The unit's tool prefix.
        cache (ResultCache): The server's kept outputs.
    """

    def reader(content_id: str, page: str) -> str:
        try:
            return read_page(cache, content_id, page)
        except SpectraFitError as error:
            raise ResourceError(str(error)) from error

    server.resource(
        f"spectrafit://{prefix}/result/{{content_id}}/{{page}}",
        name=f"{prefix}/result",
        mime_type=_JSON,
        description=(
            f"One page of a {prefix} tool result that was too large to send: at most "
            f"{PAGE_POINTS} points and {PAGE_BYTES} bytes of JSON; the summary the tool returned "
            "names the id and the page count."
        ),
    )(reader)


def _host_info(ctx: Context) -> HostInfo:
    request = ctx.request_context
    negotiated = request.protocol_version if request is not None else "unknown"
    era: Era = "modern" if negotiated in MODERN_PROTOCOL_VERSIONS else "legacy"
    params = getattr(ctx.session, "client_params", None)
    client = getattr(params, "client_info", None)
    return HostInfo(
        protocol_version=negotiated,
        era=era,
        client_name=getattr(client, "name", None),
        client_version=getattr(client, "version", None),
        spectrafit_version=spectrafit.__version__,
        fastmcp_version=version("fastmcp"),
        core_version=version("spectrafit-core"),
        cores=os.process_cpu_count(),
        core_build_sha=None,
    )


class _SpecErrors(Middleware):
    """Report every error of a tool's ``step`` argument at once, as the other doors do.

    FastMCP validates the arguments before the tool runs and raises its own error with the
    pydantic text, which holds the values the client sent. This turns that error into the
    `SpecError` text of the library. A single error that a validator raised as its
    own `SpectraFitError` (a non-ASCII expression, an expression over a limit) becomes a tool error
    with exactly that error's text, as at the other doors.
    """

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[CallToolRequestParams],
        call_next: CallNext[CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        """Run the tool; give an argument error the text of `SpecError`.

        Args:
            context (MiddlewareContext[CallToolRequestParams]): The call.
            call_next (CallNext[CallToolRequestParams, ToolResult]): The rest of the chain.

        Returns:
            ToolResult: The tool's result.

        Raises:
            ToolError: The arguments do not validate; the text lists every path. Or a
                validator raised an own error that Pydantic does not wrap (a `LookupError`,
                such as an unknown component); the text is that error's.
            ValidationError: The failure has no pydantic cause; passed on unchanged.
        """
        try:
            return await call_next(context)
        except ToolError as error:
            cause = error.__cause__
            if not isinstance(cause, SpectraFitError) or str(error) == str(cause):
                raise  # not ours, or translated already
            raise ToolError(str(cause)) from cause
        except ArgumentsError as error:
            cause = error.__cause__
            if not isinstance(cause, ValidationError):
                raise
            own = raised_in_validation(cause, SpectraFitError)
            if own is not None:
                raise ToolError(str(own)) from error
            arguments = context.message.arguments or {}
            report = spec_error(cause, arguments.get(_STEP_ARGUMENT), _STEP_ARGUMENT)
            raise ToolError(str(report)) from error


def _register_tools(
    server: FastMCP,
    tools: Sequence[GeneratedTool],
    units: frozenset[Unit] | None,
    *,
    output_schemas: bool,
) -> None:
    """Register the tools and, for each unit, the resources of its oversize pages and its schemas.

    The run tools belong to no unit, so the pages of a run's output have a resource of their own.

    Args:
        server (FastMCP): The server.
        tools (Sequence[GeneratedTool]): The generated tools.
        units (frozenset[Unit] | None): The `--units` selection; None selects every unit.
        output_schemas (bool): Whether the tool list carries the schemas of the results too.
    """
    cache = ResultCache()
    server.add_middleware(_Bounds(cache))
    schemas: dict[str, dict[str, dict[str, JsonValue]]] = {}
    for tool in tools:
        schema = _register(server, tool, output_schemas=output_schemas)
        if schema is not None:
            schemas.setdefault(tool.name.partition("_")[0], {})[tool.name] = schema
    for prefix, of_unit in schemas.items():
        _register_output_schemas(server, prefix, of_unit)
    for unit in UNITS if units is None else sorted(units, key=UNITS.index):
        _register_result_pages(server, UNIT_PREFIX[unit], cache)
    if any(tool.name == RUN_STATUS for tool in tools):
        _register_result_pages(server, RUN_STATUS.partition("_")[0], cache)


def build_server(
    *,
    steps: Iterable[type[Step]] | None = None,
    project: ProjectSession | None = None,
    gate: ApprovalGate | None = None,
    units: frozenset[Unit] | None = None,
    output_schemas: bool = False,
) -> FastMCP:
    """Build the SpectraFit MCP server.

    Args:
        steps (Iterable[type[Step]] | None): Steps to expose; None means every registered step.
        project (ProjectSession | None): The bound project (`STRICT` policy); None is unbound:
            no commit persists, so every commit refuses, and a step with a path field or a
            stored document refuses to run.
        gate (ApprovalGate | None): Confirm-token gate, in memory for the life of the
            process; None creates a fresh one, which gives an agent no token for its own
            proposal at a client that cannot ask the user (`ApprovalGate.agent_commits`).
        units (frozenset[Unit] | None): Expose only the tools and resources of these units
            (`--units`); a resource belongs to the unit of its URI prefix, so the
            server-wide ones (`host_info`, tool status, ASCII names, schemas) are left out.
            None exposes everything.
        output_schemas (bool): Put the schema of each tool's results into the tool list
            (`--output-schemas`). Left out by default, which almost halves the list; the resource
            ``spectrafit://<prefix>/output-schema/{tool}`` gives the schema of one tool either way.

    The schemas keep their ``$defs`` and refer to them, as JSON Schema 2020-12 has it: written out
    at each place of use they made the tool list four times as large.

    Returns:
        FastMCP: The configured server, ready for `run()` or an in-memory client.

    Raises:
        ProjectBindingError: The session's path policy is not `STRICT`.
    """
    if project is not None and project.policy is not PathPolicy.STRICT:
        problem = f"the MCP server binds a project only under STRICT, not {project.policy}"
        raise ProjectBindingError(problem, "open the project with PathPolicy.STRICT")
    server = FastMCP(
        SERVER_NAME,
        version=spectrafit.__version__,
        strict_input_validation=True,
        mask_error_details=True,
        on_duplicate="error",
        dereference_schemas=False,
    )
    server.add_middleware(_SpecErrors())
    selected = tuple(
        step_cls
        for step_cls in (registered_steps() if steps is None else steps)
        if units is None or step_cls.unit in units
    )
    gate = gate or ApprovalGate()
    tools = generate_tools(selected, project=project, gate=gate)
    _register_tools(server, tools, units, output_schemas=output_schemas)

    if units is None:

        @server.resource(
            HOST_INFO_URI,
            mime_type=_JSON,
            description="Negotiated MCP protocol version, era, client and build versions.",
        )
        def host_info(ctx: Context) -> str:
            return _host_info(ctx).model_dump_json()

    prompts, hidden_prompts = listed_prompts(frozenset(tool.name for tool in tools))
    for prompt in prompts:
        server.add_prompt(_prompt(prompt))
    status = tool_status(len(tools), hidden_tools(selected), hidden_prompts)
    for spec in (*static_resources(), *project_resources(project), tool_status_resource(status)):
        if units is None or spec.unit in units:
            _register_resource(server, spec)
    for template in static_templates():
        if units is None or template.unit in units:
            _register_template(server, template)
    return server


_STEP_ARGUMENT: Final = "step"
_OPTIONS: Final = ("--project", "--units")
_NEGATIVE_NUMBER: Final = re.compile(r"-\d+|-\d*\.\d+")
AGENT_COMMITS_FLAG: Final = "--allow-agent-commits"
"""Lets an agent commit its own proposal at a client that cannot ask the user. It is
written out in full and has no environment variable, so nobody gives this right by accident."""
OUTPUT_SCHEMAS_FLAG: Final = "--output-schemas"
"""Puts the schema of each tool's results into the tool list, for a client that wants them there."""
_FLAGS: Final = frozenset({AGENT_COMMITS_FLAG, OUTPUT_SCHEMAS_FLAG})
_USAGE: Final = (
    "the server takes only --project <folder>, --units <prefix,...>, "
    f"{OUTPUT_SCHEMAS_FLAG} and {AGENT_COMMITS_FLAG}"
)
_USAGE_NEXT: Final = "pass one or more of these options, or no argument"

UNITS_ENV: Final = "SPECTRAFIT_UNITS"
"""The environment variable that selects units where ``--units`` is not given, so that a container
starts the server without arguments."""


def _option(argument: str) -> tuple[str, str | None] | None:
    """Name the option an argument starts, as the earlier argparse parser did.

    An argument names an option when it starts with ``--`` and the part before the first ``=`` is a
    non-empty prefix of ``--project`` or ``--units`` (``--p``, ``--unit``); the two share no
    prefix, so a match is unique.

    Args:
        argument (str): One command-line argument.

    Returns:
        tuple[str, str | None] | None: The full option name and the inline value after ``=``
            (None: the value is the next argument), or None when the argument names no option.
    """
    name, equals, inline = argument.partition("=")
    if len(name) <= len("--") or not name.startswith("--"):
        return None
    full = next((option for option in _OPTIONS if option.startswith(name)), None)
    if full is None:
        return None
    return full, inline if equals else None


def _is_value(argument: str) -> bool:
    """Tell whether an argument may follow an option as its value.

    Mirrors argparse: an argument is a value unless it starts with ``-``, is longer than ``-``
    alone, and either names an option or is neither a negative number nor contains a space.

    Args:
        argument (str): The argument after an option without an inline value.

    Returns:
        bool: True when the argument is taken as the option's value.
    """
    if _option(argument) is not None:
        return False
    if not argument.startswith("-") or argument == "-":
        return True
    return _NEGATIVE_NUMBER.fullmatch(argument) is not None or " " in argument


def _option_values(argv: Sequence[str]) -> tuple[str | None, list[str] | None]:
    """Collect the raw values of ``--project`` and ``--units``.

    ``--project <folder>`` or ``--project=<folder>`` may repeat, the last one wins; each
    ``--units`` adds one value. The flags of `_FLAGS` have no value and are passed over here. Any
    other argument, a missing value, and ``--help`` or ``-h`` are refused.

    Args:
        argv (Sequence[str]): The command-line arguments after the module name.

    Returns:
        tuple[str | None, list[str] | None]: The last ``--project`` value and the ``--units``
            values in order, each None when the option is absent.

    Raises:
        ProjectBindingError: An argument is unknown or a value is missing.
    """
    project: str | None = None
    units: list[str] | None = None
    arguments = iter(argv)
    for argument in arguments:
        if argument in _FLAGS:
            continue
        option = _option(argument)
        if option is None:
            raise ProjectBindingError(_USAGE, _USAGE_NEXT)
        name, value = option
        if value is None:
            value = next(arguments, None)
            if value is None or not _is_value(value):
                raise ProjectBindingError(_USAGE, _USAGE_NEXT)
        if name == "--project":
            project = value
        else:
            units = [*(units or []), value]
    return project, units


def _server_args(argv: Sequence[str]) -> tuple[ProjectSession | None, frozenset[Unit] | None]:
    """Read the server arguments; an unknown or malformed one raises `ProjectBindingError`.

    Args:
        argv (Sequence[str]): The command-line arguments after the module name.

    Returns:
        tuple[ProjectSession | None, frozenset[Unit] | None]: The bound project and the units
            of ``--units``, else of `UNITS_ENV` (None: every unit). A variable that is set but
            names no unit is refused like the option.
    """
    project, given = _option_values(argv)
    if given is not None:
        units = parse_units(given)
    elif UNITS_ENV in os.environ:
        units = parse_units([os.environ[UNITS_ENV]], source=UNITS_ENV)
    else:
        units = None
    return _bound_session(project), units


def _bound_session(value: object) -> ProjectSession | None:
    if value == "":
        problem = "--project is empty"
        raise ProjectBindingError(problem, "pass --project <folder> or no argument")
    try:
        root = binding_root(Path(value) if isinstance(value, str) else None)
        return None if root is None else open_project(root, policy=PathPolicy.STRICT)
    except OSError as error:
        reason = error.strerror or type(error).__name__
        problem = f"the project cannot be read ({reason})"
        raise ProjectBindingError(problem, "check the --project value and its access") from None


def serve(argv: Sequence[str] | None = None) -> None:
    """Run the server over stdio until the client disconnects.

    The framework's banner stays off: it advertises an upgrade that would break the pinned
    version, and looks for one on the network at every start.

    Binds the project of ``--project``, else of `SPECTRAFIT_PROJECT`, else none.
    ``--units fit,prep,project`` (or repeated), else `SPECTRAFIT_UNITS`, exposes only those unit
    prefixes, and ``--output-schemas`` lists the schemas of the results too. With
    ``--allow-agent-commits`` an agent may commit its own proposal at a
    client that cannot ask the user; the log then says that nobody was asked. A binding or unit
    selection that fails is written to stderr, never to stdout
    (the protocol channel), and the process exits with the setup code 78.

    Args:
        argv (Sequence[str] | None): Server arguments; None reads ``sys.argv[1:]``.

    Raises:
        SystemExit: With 78 and one stderr line when the project cannot be bound, an
            `OSError` of the binding included, or the unit selection names no known prefix.
    """
    given = sys.argv[1:] if argv is None else argv
    try:
        project, units = _server_args(given)
    except (ProjectBindingError, UnitSelectionError) as error:
        line = " ".join(str(error).split())
        sys.stderr.write(f"spectrafit mcp: {terminal_line(line)}\n")
        raise SystemExit(78) from None
    apply_log_level(None if project is None else project.project.root)
    gate = ApprovalGate(agent_commits=AGENT_COMMITS_FLAG in given)
    server = build_server(
        project=project, gate=gate, units=units, output_schemas=OUTPUT_SCHEMAS_FLAG in given
    )
    server.run(show_banner=False)
