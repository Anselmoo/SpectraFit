"""Read-only MCP resources as plain specs; free of framework imports.

Each resource is one `ResourceSpec`: a fixed URI, an English description and a reader that
returns JSON text. A `TemplateSpec` is a resource whose URI holds one typed id. The adapter
registers every spec in one loop, so a FastMCP upgrade touches that loop only. A
reader is a thin call of one library read function; it never writes.
"""

from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from spectrafit.errors import SchemaError, shorten
from spectrafit.mcp._generator import PREFIX_UNIT, HiddenTool
from spectrafit.mcp._models import HiddenPromptStatus, HiddenToolStatus, ToolStatus
from spectrafit.model.ascii_names import NAME_TABLE
from spectrafit.model.catalogue import KernelEntry, kernel_catalogue
from spectrafit.project.inventory import (
    operation_summary,
    plan_summary,
    project_status,
    proposal_summary,
    run_summary,
)
from spectrafit.project.registry import REGISTRY
from spectrafit.project.session import ProjectBindingError, ProjectSession
from spectrafit.project.settings import effective_settings
from spectrafit.report.method_ids import MethodEntry, method_ids
from spectrafit.report.methods_facts import methods_facts
from spectrafit.schema.export import schema_file_bytes
from spectrafit.schema.strict_json import strict_json
from spectrafit.steps import Unit
from spectrafit.steps.extras import install_hint

ASCII_NAMES_URI = "spectrafit://expressions/ascii-names"
TOOL_STATUS_URI = "spectrafit://server/tool-status"

type ReadText = Callable[[], str]
"""Read a fixed resource: returns its JSON text."""

type ReadById = Callable[[str], str]
"""Read one item of a resource template by the id in its URI: returns its JSON text."""

KERNELS_URI = "spectrafit://model/kernels"
METHODS_URI = "spectrafit://report/methods"
SCHEMAS_URI = "spectrafit://schema/documents"
SCHEMA_URI = "spectrafit://schema/documents/{item}"
PROJECT_STATUS_URI = "spectrafit://project/status"
RUNS_URI = "spectrafit://project/runs"
RECIPES_URI = "spectrafit://project/recipes"
OPERATIONS_URI = "spectrafit://project/operations"
PROPOSALS_URI = "spectrafit://project/proposals"
SETTINGS_URI = "spectrafit://project/settings"
METHODS_FACTS_URI = "spectrafit://report/methods-facts"
MAX_ID_LENGTH = 64
"""Longest id a resource template accepts; a longer one is refused before any lookup."""


def resource_unit(uri: str) -> Unit | None:
    """The unit a resource belongs to: the unit whose tool prefix is its URI's first segment.

    `spectrafit://report/methods` belongs to report; `expressions/`, `schema/`, `server/` and
    `host_info` match no prefix and belong to none, so `--units` lists them for no unit.

    Args:
        uri (str): The resource URI or URI template.

    Returns:
        Unit | None: The owning unit, or None for a server-wide resource.
    """
    segment = uri.removeprefix("spectrafit://").partition("/")[0]
    return PREFIX_UNIT.get(segment)


class DocumentSchemaEntry(BaseModel):
    """One document type in the schema index.

    Attributes:
        doc_type (str): The document type.
        schema_version (str): Its SchemaVer.
        uri (str): The resource that returns its JSON Schema.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_type: str
    schema_version: str
    uri: str


class ResourceSpec(BaseModel):
    """One fixed resource.

    Attributes:
        uri (str): The resource URI, `spectrafit://<prefix>/<name>`.
        description (str): English description for the client.
        read (ReadText): Returns the JSON text; reads only.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    uri: str
    description: str
    read: ReadText

    @property
    def unit(self) -> Unit | None:
        """The unit of the URI prefix (`resource_unit`)."""
        return resource_unit(self.uri)


class TemplateSpec(BaseModel):
    """One resource template whose URI holds exactly one id, `{item}`.

    Attributes:
        uri (str): The URI template, ending in ``{item}``.
        description (str): English description for the client.
        read (ReadById): Validates the id, then returns the JSON text; reads only.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    uri: str = Field(pattern=r"^spectrafit://[a-z/_-]+/\{item\}$")
    description: str
    read: ReadById

    @property
    def unit(self) -> Unit | None:
        """The unit of the URI prefix (`resource_unit`)."""
        return resource_unit(self.uri)


def _ascii_names() -> str:
    return "[" + ",".join(entry.model_dump_json() for entry in NAME_TABLE) + "]"


def _kernels() -> str:
    return _KERNELS.dump_json(kernel_catalogue()).decode()


def _methods() -> str:
    return _METHODS.dump_json(method_ids()).decode()


def _schema_index() -> str:
    entries = tuple(
        DocumentSchemaEntry(
            doc_type=model.DOC_TYPE,
            schema_version=str(model.SCHEMA_VERSION),
            uri=SCHEMA_URI.replace("{item}", model.DOC_TYPE),
        )
        for model in REGISTRY.types()
    )
    return _SCHEMAS.dump_json(entries).decode()


def _schema(item: str) -> str:
    known = {model.DOC_TYPE: model for model in REGISTRY.types()}
    model = known.get(item) if len(item) <= MAX_ID_LENGTH else None
    if model is None:
        problem = f"no document type {shorten(item, 64)}"
        raise SchemaError(problem, f"read {SCHEMAS_URI} for the document types")
    return schema_file_bytes(model).decode()


_KERNELS = TypeAdapter(tuple[KernelEntry, ...])
_METHODS = TypeAdapter(tuple[MethodEntry, ...])
_SCHEMAS = TypeAdapter(tuple[DocumentSchemaEntry, ...])


def static_templates() -> tuple[TemplateSpec, ...]:
    """List the resource templates that need neither a project nor a connection.

    Returns:
        tuple[TemplateSpec, ...]: The specs in registration order.
    """
    return (
        TemplateSpec(
            uri=SCHEMA_URI,
            description=(
                "The JSON Schema of one stored document type, as committed under schemas/; "
                f"the types are listed in {SCHEMAS_URI}."
            ),
            read=_schema,
        ),
    )


def static_resources() -> tuple[ResourceSpec, ...]:
    """List the resources that need neither a project nor a connection.

    Returns:
        tuple[ResourceSpec, ...]: The specs in registration order.
    """
    return (
        ResourceSpec(
            uri=ASCII_NAMES_URI,
            description=(
                "ASCII spellings for Greek letters and operators, and unsupported symbols."
            ),
            read=_ascii_names,
        ),
        ResourceSpec(
            uri=KERNELS_URI,
            description="Every component kind a model can name: role, parameters, method id.",
            read=_kernels,
        ),
        ResourceSpec(
            uri=METHODS_URI,
            description="The ids of the methods the installed code implements, with summaries.",
            read=_methods,
        ),
        ResourceSpec(
            uri=SCHEMAS_URI,
            description="The stored document types with their SchemaVer and schema resource.",
            read=_schema_index,
        ),
    )


def tool_status(
    listed: int,
    hidden: tuple[HiddenTool, ...],
    hidden_prompts: tuple[HiddenPromptStatus, ...] = (),
) -> ToolStatus:
    """Build the tool status: hidden tools with their missing extra, hidden prompts.

    Args:
        listed (int): How many tools the server lists.
        hidden (tuple[HiddenTool, ...]): The tools the generator left out.
        hidden_prompts (tuple[HiddenPromptStatus, ...]): The prompts left out.

    Returns:
        ToolStatus: The status the resource returns.
    """
    return ToolStatus(
        listed_tools=listed,
        missing_extras=tuple(sorted({item.extra for item in hidden})),
        hidden_tools=tuple(
            HiddenToolStatus(
                tool=item.tool,
                extra=item.extra,
                next_step=install_hint(item.extra),
            )
            for item in hidden
        ),
        hidden_prompts=hidden_prompts,
    )


def tool_status_resource(status: ToolStatus) -> ResourceSpec:
    """The `spectrafit://server/tool-status` resource of one built server.

    Args:
        status (ToolStatus): The status, fixed when the server is built.

    Returns:
        ResourceSpec: The spec.
    """
    text = status.model_dump_json()
    return ResourceSpec(
        uri=TOOL_STATUS_URI,
        description=(
            "Tools and prompts the server does not list, each with the missing optional extra "
            "or tool and the next step."
        ),
        read=lambda: text,
    )


def _bound(project: ProjectSession | None) -> ProjectSession:
    if project is None:
        problem = "no project is bound to this server"
        raise ProjectBindingError(problem, "start the server with --project <folder>")
    return project


def _settings(project: ProjectSession | None) -> str:
    """Read the effective settings; an unbound server still shows every level but the project file.

    Args:
        project (ProjectSession | None): The server's bound project.

    Returns:
        str: The `SettingsReport` as JSON.
    """
    root = None if project is None else project.project.root
    return strict_json(effective_settings(project_root=root))


def project_resources(project: ProjectSession | None) -> tuple[ResourceSpec, ...]:
    """List the resources that read the bound project; unbound, each refuses with a next step.

    Args:
        project (ProjectSession | None): The server's bound project.

    Returns:
        tuple[ResourceSpec, ...]: The specs in registration order.
    """
    return (
        ResourceSpec(
            uri=PROJECT_STATUS_URI,
            description="The bound project: counts of stored objects, plans, runs, operations.",
            read=lambda: strict_json(project_status(_bound(project))),
        ),
        ResourceSpec(
            uri=RUNS_URI,
            description="The newest runs of the run ledger with their status and digests.",
            read=lambda: strict_json(run_summary(_bound(project))),
        ),
        ResourceSpec(
            uri=RECIPES_URI,
            description="The steps (recipes) the object store keeps, by digest.",
            read=lambda: strict_json(plan_summary(_bound(project))),
        ),
        ResourceSpec(
            uri=OPERATIONS_URI,
            description="The committed operations, newest last, without their parameters.",
            read=lambda: strict_json(operation_summary(_bound(project))),
        ),
        ResourceSpec(
            uri=PROPOSALS_URI,
            description="The open agent code proposals by id and size; never their text.",
            read=lambda: strict_json(proposal_summary(_bound(project))),
        ),
        ResourceSpec(
            uri=SETTINGS_URI,
            description=(
                "Every effective setting with its value and source: environment, spectrafit.toml "
                "of the project, user folder or built-in default."
            ),
            read=lambda: _settings(project),
        ),
        ResourceSpec(
            uri=METHODS_FACTS_URI,
            description=(
                "Facts a methods section may cite: versions, method ids, committed steps, runs."
            ),
            read=lambda: strict_json(methods_facts(_bound(project))),
        ),
    )
