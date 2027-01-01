"""The MCP prompts of SpectraFit 2 as plain specs; free of framework imports.

A prompt is a static template: it renders its argument text into a message and does nothing
else. It reads no file, resolves no path and calls no library function; a path is checked only
when the agent passes it to a tool (STRICT). Every argument is a `str` of at most
`MAX_ARGUMENT_LENGTH` characters; a refusal echoes at most `MAX_ECHO` escaped characters of the
value. Control and format characters of an argument are written escaped.

A template names a tool as `` `name` `` and a resource by its `spectrafit://` URI. A prompt is
listed only when every tool it names is listed; otherwise the tool status names it.
"""

import re
import unicodedata
from collections.abc import Mapping
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from spectrafit.errors import SchemaError, shorten
from spectrafit.mcp._models import HiddenPromptStatus

MAX_ARGUMENT_LENGTH: Final = 256
"""Most characters of one prompt argument."""

MAX_ECHO: Final = 64
"""Most characters of an argument value a refusal shows, escaped."""

TOOL_PATTERN: Final = re.compile(r"`([a-z][a-z0-9_]*)`")
"""How a template names a tool."""

RESOURCE_PATTERN: Final = re.compile(r"spectrafit://[a-z_/{}.-]+[a-z_}-]")
"""How a template names a resource."""

ARGUMENT_SCHEMA_KEY: Final = "spectrafit/argument_schema"
"""The `_meta` key of a listed prompt that holds the JSON Schema of its arguments."""

_FIELD: Final = re.compile(r"\{([a-z_]+)\}")


class PromptArgumentSpec(BaseModel):
    """One argument of a prompt; always text.

    Attributes:
        name (str): The argument name.
        description (str): What to pass.
        required (bool): Whether the prompt needs it.
        example (str): An example value, used by the tests and shown in the description.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z_]*$")
    description: str
    required: bool = True
    example: str


class PromptSpec(BaseModel):
    """One prompt.

    Attributes:
        name (str): The prompt name.
        description (str): What the prompt is for.
        arguments (tuple[PromptArgumentSpec, ...]): Its arguments.
        template (str): The message; ``{name}`` marks where an argument's text goes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z_]*$")
    description: str
    arguments: tuple[PromptArgumentSpec, ...]
    template: str

    def argument_schema(self) -> dict[str, JsonValue]:
        """Give the JSON Schema of the arguments: an object of bounded strings.

        Returns:
            dict[str, JsonValue]: The schema the server lists in the prompt's `_meta`.
        """
        properties: dict[str, JsonValue] = {
            argument.name: {
                "type": "string",
                "maxLength": MAX_ARGUMENT_LENGTH,
                "description": argument.description,
            }
            for argument in self.arguments
        }
        required: list[JsonValue] = [a.name for a in self.arguments if a.required]
        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }

    def tools(self) -> tuple[str, ...]:
        """Name the tools the template names, in order of first use.

        Returns:
            tuple[str, ...]: The tool names.
        """
        return tuple(dict.fromkeys(TOOL_PATTERN.findall(self.template)))

    def resources(self) -> tuple[str, ...]:
        """Name the resources the template names, in order of first use.

        Returns:
            tuple[str, ...]: The resource URIs.
        """
        return tuple(dict.fromkeys(RESOURCE_PATTERN.findall(self.template)))


def _escaped(text: str) -> str:
    return "".join(
        f"\\u{ord(c):04x}" if unicodedata.category(c).startswith("C") else c for c in text
    )


def render_prompt(spec: PromptSpec, arguments: Mapping[str, object]) -> str:
    """Render a prompt with the client's arguments, after checking each one.

    Args:
        spec (PromptSpec): The prompt.
        arguments (Mapping[str, object]): The arguments as the client sent them.

    Returns:
        str: The message text.

    Raises:
        SchemaError: An argument is unknown, missing, not text or too long.
    """
    known = {argument.name: argument for argument in spec.arguments}
    unknown = sorted(set(arguments) - set(known))
    if unknown:
        problem = f"the prompt {spec.name} has no argument {shorten(unknown[0], MAX_ECHO)}"
        raise SchemaError(problem, f"pass only {', '.join(known) or 'no argument'}")
    values: dict[str, str] = {}
    for name, argument in known.items():
        value = arguments.get(name)
        if value is None:
            if argument.required:
                problem = f"the prompt {spec.name} needs the argument {name}"
                raise SchemaError(problem, f"pass {name}, e.g. {argument.example!r}")
            values[name] = "(not given)"
            continue
        if not isinstance(value, str):
            problem = f"the argument {name} of {spec.name} is not text"
            raise SchemaError(problem, "pass every prompt argument as a string")
        if len(value) > MAX_ARGUMENT_LENGTH:
            problem = (
                f"the argument {name} of {spec.name} is {len(value)} characters long, "
                f"starting {shorten(_escaped(value), MAX_ECHO)}"
            )
            raise SchemaError(problem, f"pass at most {MAX_ARGUMENT_LENGTH} characters")
        values[name] = _escaped(value)
    return _FIELD.sub(lambda match: values[match.group(1)], spec.template)


def _argument(
    name: str, description: str, example: str, *, required: bool = True
) -> PromptArgumentSpec:
    return PromptArgumentSpec(
        name=name, description=description, example=example, required=required
    )


_SOURCE: Final = _argument(
    "source", "Content id of the stored signal, sha256:<64 hex>.", "sha256:" + "ab" * 32
)

PROMPTS: Final[tuple[PromptSpec, ...]] = (
    PromptSpec(
        name="folder_to_fit",
        description="From a data folder and its logbook to a defensible fit.",
        arguments=(
            _argument("folder", "Project-relative folder with the raw scans.", "raw/fe-k-edge"),
            _argument(
                "logbook",
                "What the logbook says about the scans.",
                "scans 3-7 at 20 K",
                required=False,
            ),
        ),
        template=(
            "Fit the scans in the project folder {folder}. Logbook notes: {logbook}.\n"
            "1. Read spectrafit://project/status and spectrafit://server/tool-status first.\n"
            "2. Read each file with `read_read`, giving its columns and units, and store it with "
            "`read_read_commit`; the content ids it returns are the source of the next steps.\n"
            "3. Prepare each stored scan with `prep_mask`, `prep_smooth` or `prep_regrid` and "
            "merge repeats with `prep_merge`; each view is a dry preview.\n"
            "4. Propose start values with `fit_seed_peaks` and apply them with "
            "`fit_apply_patch`, choosing line shapes from spectrafit://model/kernels.\n"
            "5. Fit with `fit_fit`, read its warnings, store the fit with `fit_fit_commit` and "
            "commit its result_id with `project_commit_commit`, which replays it.\n"
            "6. Build the report with `report_build_report`, giving that result_id as target, and "
            "state every warning it gives.\n"
            "File each step you want to commit with `project_propose_action_commit`, its rationale "
            "and its predicted outcome, then commit it only with its `_commit` tool and the "
            "confirm token of its dry run. The user reads your rationale and your predicted "
            "outcome in the approval question and answers for the yes: say plainly what the step "
            "does and what may be wrong with it, and do not argue for a yes."
        ),
    ),
    PromptSpec(
        name="legacy_reanalysis",
        description="Re-analyse old raw data files with a recorded, re-runnable chain.",
        arguments=(
            _argument("files", "Which old raw files, inside the project.", "legacy/2019/*.dat"),
        ),
        template=(
            "Re-analyse the old raw files {files} as raw data, never as old fit settings.\n"
            "Check spectrafit://schema/documents for the document types, prepare with "
            "`prep_regrid` and `prep_merge`, and record each step so the chain replays; "
            "see spectrafit://project/recipes for what is stored already."
        ),
    ),
    PromptSpec(
        name="model_space_ranking",
        description="Declare the model space and its ranking rule before any fit.",
        arguments=(
            _argument("models", "The candidate models in words.", "1 to 3 Gaussians on a line"),
            _argument("criterion", "How they are ranked.", "AIC", required=False),
        ),
        template=(
            "Before fitting, write down the model space: {models}; ranking rule: {criterion}.\n"
            "Check every expression with `model_expression_check` (ASCII names from "
            "spectrafit://expressions/ascii-names) and the kinds in spectrafit://model/kernels. "
            "Do not change the space after seeing a fit."
        ),
    ),
    PromptSpec(
        name="methods_section",
        description="Draft a methods section and SI text from the recorded provenance.",
        arguments=(_argument("audience", "Journal or reader of the text.", "J. Phys. Chem. A"),),
        template=(
            "Draft a methods section and SI for {audience} from recorded facts only.\n"
            "Read spectrafit://report/methods-facts (versions, method ids, committed steps) "
            "and spectrafit://report/methods for what each method id means. Cite nothing the "
            "facts do not contain; mark every gap as a gap."
        ),
    ),
    PromptSpec(
        name="qc_before_fit",
        description="Check a prepared signal before it is fitted.",
        arguments=(_SOURCE,),
        template=(
            "Check the signal {source} before any fit: masked points, units, noise model.\n"
            "Preview a mask with `prep_mask` and the peaks with `fit_seed_peaks`; report what "
            "you find and fit nothing yet."
        ),
    ),
    PromptSpec(
        name="method_break_audit",
        description="Audit what a change of method or version does to stored results.",
        arguments=(_argument("change", "The change to audit.", "smoothing width 1.5 -> 3 points"),),
        template=(
            "Audit the change {change}. List the affected runs from spectrafit://project/runs "
            "and the committed steps from spectrafit://project/operations, compare the "
            "versions in spectrafit://host_info, and re-run the preview with `prep_smooth` "
            "for one affected signal."
        ),
    ),
    PromptSpec(
        name="literature_comparison",
        description="Compare fitted values with a published table.",
        arguments=(
            _argument("paper", "The publication, as a citation.", "Doe et al. 2020, Table 2"),
        ),
        template=(
            "Compare the stored results with {paper}. Use the values and sigmas of "
            "`report_build_report`; a difference is significant only beyond the combined "
            "sigma. Say where the paper gives no sigma."
        ),
    ),
    PromptSpec(
        name="reviewer_variant",
        description="Answer a reviewer with a variant analysis next to the original one.",
        arguments=(_argument("comment", "The reviewer's request.", "try a Lorentzian line shape"),),
        template=(
            "A reviewer asks: {comment}. Build the variant as a new plan next to the original "
            "(spectrafit://project/recipes), check its expressions with "
            "`model_expression_check`, and report both side by side with "
            "`report_build_report`; never overwrite the original."
        ),
    ),
    PromptSpec(
        name="alternative_metrics",
        description="Propose alternatives under other target metrics, only those available.",
        arguments=(_SOURCE,),
        template=(
            "For the signal {source}, propose fits under other target metrics.\n"
            "Available in this version: weighted least squares (chi-square) as "
            "`report_build_report` runs it, and the methods listed in "
            "spectrafit://report/methods. Robust losses, Poisson likelihood "
            "and cross-validation are not available in this version unless that resource "
            "lists them; say so instead of approximating them."
        ),
    ),
)
"""The nine prompts, in the order they are listed."""


def listed_prompts(
    tools: frozenset[str],
) -> tuple[tuple[PromptSpec, ...], tuple[HiddenPromptStatus, ...]]:
    """Split the prompts into the listed ones and the ones whose tools are not all listed.

    Args:
        tools (frozenset[str]): The names of the tools the server lists.

    Returns:
        tuple[tuple[PromptSpec, ...], tuple[HiddenPromptStatus, ...]]: The prompts to list,
            and the hidden ones with the tools they lack.
    """
    listed: list[PromptSpec] = []
    hidden: list[HiddenPromptStatus] = []
    for spec in PROMPTS:
        missing = tuple(name for name in spec.tools() if name not in tools)
        if missing:
            hidden.append(HiddenPromptStatus(prompt=spec.name, missing_tools=missing))
        else:
            listed.append(spec)
    return tuple(listed), tuple(hidden)
