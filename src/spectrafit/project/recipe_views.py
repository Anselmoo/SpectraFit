"""Views of a recipe: TOML, Python, MCP tool calls and a graph, each lossless or refused.

A recipe (`spectrafit.project.recipe.Recipe`) is read from the lineage of a result; its roots
are stored raw signals by content id and its steps name their inputs by graph position. The
views write the same recipe four ways:

* TOML, notation C: ``version = 1``, then one table ``[steps.<name>]`` per step
  in run order with ``kind``, ``inputs`` and the step's parameters. An input is the name of an
  earlier step or the content id of a stored raw signal; the inputs fill the step's input
  fields in declaration order, one id per single field and the rest for its one tuple field.
  The ``step`` discriminator is not written (it equals ``kind``), and an object key whose value
  is null is left out, because TOML has no null; `load_recipe_toml` reads the text back and
  restores both by validating each table through its registered step model.
* Python, notation E': one facade call ``<name> = sf.<kind>(...)`` per step on a project
  bound from the current folder, with every parameter that differs from the model's default.
  Executed, it makes the same lineage, so its TOML view is the same text.
* MCP: the commit tool call of each step in run order, with the content ids of the roots and
  of every step output written in. A replay sends each call's dry run, then its commit.
* Graph: an export-only typed DAG whose nodes are the roots and steps and whose edges are the
  explicit inputs, one to one with the step list.

The annotation log of the project is no part of a recipe. The TOML and the Python view
get it as comment lines where they are exported (`spectrafit.project.recipe_step`). JSON has no
comments, so the MCP view carries it as the key ``annotations`` of its last call and the graph as a
key ``annotations`` of its own, one text per line of the log; without an entry the key is left out.

Names follow the step list: `named_recipe` stores ``kind_k`` for every step
of a repeated kind and drops a name that only repeats a unique kind. Every view either converts
losslessly or raises `RecipeViewError`: the TOML view reads its own text back and compares, and
the Python and MCP views refuse a recipe whose names or step order a run cannot make again.
"""

import enum
import json
import keyword
import math
import re
import tomllib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError

from spectrafit.errors import SpectraFitError, describe, spec_error
from spectrafit.project.annotation_export import log_lines, tell_of_notes, with_log_comments
from spectrafit.project.annotations import AnnotationLog
from spectrafit.project.hashing import NUMERICS_EPOCH
from spectrafit.project.identities import result_digest
from spectrafit.project.recipe import (
    Binding,
    Lineage,
    LineageError,
    NodeRef,
    Recipe,
    RecipeRoot,
    RecipeStep,
    RootRef,
    StepRef,
    input_fields,
    step_class,
)
from spectrafit.project.step_list import (
    RawEntry,
    ReplayStepList,
    StepBinding,
    StepEntry,
    StepNode,
    canonical_names,
    materialise_names,
)
from spectrafit.project.tiers import RawSignal
from spectrafit.schema.human_files import require_toml_name
from spectrafit.schema.io import MAX_TOML_BYTES, checked_toml, read_capped
from spectrafit.steps import UNIT_PREFIX, FetchDocument, Step, StepName

type RecipeForm = Literal["toml", "python", "mcp", "graph"]
"""The views ``sf recipe export --to`` writes."""

RECIPE_TOML_VERSION: Final = 1
"""The ``version`` of the TOML view; a change of its layout bumps it."""


_CONTENT_ID: Final = re.compile(r"^sha256:[0-9a-f]{64}$")
_BARE_KEY: Final = re.compile(r"^[A-Za-z0-9_-]+$")
_TOML_ESCAPES: Final = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\t": "\\t", "\n": "\\n"} | {
    "\f": "\\f",
    "\r": "\\r",
}
_INT64: Final = 2**63
_SURROGATES: Final = range(0xD800, 0xE000)
_FIRST_PRINTABLE: Final = 0x20
_DELETE: Final = 0x7F
_RESERVED_KEYS: Final = frozenset({"kind", "inputs"})
_PYTHON_TAKEN: Final = frozenset({"sf", "project", "Path"})
_STEP_NAME: Final[TypeAdapter[StepName]] = TypeAdapter(StepName)
_JSON_OBJECT: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])


def _is_empty(lines: tuple[str, ...]) -> bool:
    # a view without an annotation has no key for the log
    return not lines


class RecipeViewError(SpectraFitError, ValueError):
    """A recipe cannot be written as, or read from, a view without losing a part of it."""


class McpCall(BaseModel):
    """One MCP tool call of the MCP view.

    Attributes:
        tool (str): The tool name, ``<prefix>_<kind>_commit`` for a writing step.
        arguments (dict[str, JsonValue]): The call's arguments: ``step``, the step with its
            inputs as content ids. No confirm token: a replay asks for one by a dry run.
        annotations (tuple[str, ...]): In the last call of a view, the annotation log of the
            project, one text per entry; it is no argument of the tool.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool: str = Field(min_length=1)
    arguments: dict[str, JsonValue]
    annotations: tuple[str, ...] = Field(default=(), exclude_if=_is_empty)


class GraphRoot(BaseModel):
    """A root of the graph view: a stored raw signal.

    Attributes:
        id (str): ``raw:<index>``, the position of the raw entry in the step list.
        content_id (str): The raw signal's content id.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^raw:[0-9]+$")
    content_id: str = Field(pattern=_CONTENT_ID.pattern)


class GraphStep(BaseModel):
    """A step of the graph view.

    Attributes:
        id (StepName): The step's effective name.
        kind (str): The step kind.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: StepName
    kind: str = Field(min_length=1)


class GraphEdge(BaseModel):
    """An explicit input: the producer's output fills one slot of a consumer's field.

    Attributes:
        producer (str): A root id or a step name.
        consumer (StepName): The reading step's name.
        field (str): The input field of the consumer.
        slot (int): Position within the field; 0 for a single input.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    producer: str = Field(min_length=1)
    consumer: StepName
    field: str = Field(min_length=1)
    slot: int = Field(ge=0)


class RecipeGraph(BaseModel):
    """The graph view: an export-only typed DAG, one node per root and step, one edge per input.

    Attributes:
        roots (tuple[GraphRoot, ...]): The roots, in root order.
        steps (tuple[GraphStep, ...]): The steps, in run order.
        edges (tuple[GraphEdge, ...]): The inputs, by consumer, field and slot.
        annotations (tuple[str, ...]): The annotation log of the project, one text per entry.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    roots: tuple[GraphRoot, ...]
    steps: tuple[GraphStep, ...]
    edges: tuple[GraphEdge, ...]
    annotations: tuple[str, ...] = Field(default=(), exclude_if=_is_empty)


_CALLS: Final[TypeAdapter[tuple[McpCall, ...]]] = TypeAdapter(tuple[McpCall, ...])


class _TomlFile(BaseModel):
    """The top level of a TOML view as `tomllib` reads it.

    Attributes:
        version (Literal[1]): `RECIPE_TOML_VERSION`.
        steps (dict[str, dict[str, JsonValue]]): Each table by name, in file order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1]
    steps: dict[str, dict[str, JsonValue]] = Field(min_length=1)


class _Parsed(BaseModel):
    """A TOML view read back without the store: root ids and canonical steps.

    Attributes:
        roots (tuple[str, ...]): Content ids of the roots, in lineage order.
        steps (tuple[RecipeStep, ...]): The steps, names canonical.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    roots: tuple[str, ...] = Field(min_length=1)
    steps: tuple[RecipeStep, ...] = Field(min_length=1)


def _registered(kind: str) -> type[Step]:
    """Find the step class of a kind, refused as a view error when none is registered.

    Args:
        kind (str): The step kind.

    Returns:
        type[Step]: The registered class.

    Raises:
        RecipeViewError: If no step of that kind is registered.
    """
    try:
        return step_class(kind)
    except LineageError as error:
        raise RecipeViewError(error.problem, error.next_step) from error


def _entries(steps: Iterable[RecipeStep]) -> tuple[StepEntry, ...]:
    """Write recipe steps as step-list entries, names kept.

    Args:
        steps (Iterable[RecipeStep]): The steps.

    Returns:
        tuple[StepEntry, ...]: The entries.
    """
    return tuple(
        StepEntry.model_validate(
            {
                "kind": step.kind,
                "parameters": step.parameters,
                "inputs": [
                    StepBinding(
                        field=binding.field,
                        many=binding.many,
                        nodes=tuple(
                            StepNode(origin="raw", index=node.root)
                            if isinstance(node, RootRef)
                            else StepNode(origin="step", index=node.step)
                            for node in binding.nodes
                        ),
                    )
                    for binding in step.inputs
                ],
                **({} if step.name is None else {"name": step.name}),
            }
        )
        for step in steps
    )


def _with_names(
    steps: tuple[RecipeStep, ...], names: Iterable[str | None]
) -> tuple[RecipeStep, ...]:
    return tuple(
        RecipeStep(kind=step.kind, parameters=step.parameters, inputs=step.inputs, name=name)
        for step, name in zip(steps, names, strict=True)
    )


def _canonical(steps: tuple[RecipeStep, ...]) -> tuple[RecipeStep, ...]:
    """Name steps as a step list stores them: ``kind_k`` for repeats, no name for a lone kind.

    Args:
        steps (tuple[RecipeStep, ...]): The steps; a given name is kept.

    Returns:
        tuple[RecipeStep, ...]: The steps with stored-form names.
    """
    named = materialise_names(canonical_names(_entries(steps)))
    return _with_names(steps, (entry.name for entry in named))


def named_recipe(recipe: Recipe) -> Recipe:
    """Name the steps of a recipe as its step list does.

    A step of a repeated kind without a name gets the first free ``kind_k``; a name that only
    repeats the kind of a step whose kind occurs once is dropped; any other name is kept.

    Args:
        recipe (Recipe): The recipe, for example from `lineage_of`, which names no step.

    Returns:
        Recipe: The same recipe with stored-form names.
    """
    return Recipe(roots=recipe.roots, steps=_canonical(recipe.steps))


def _names(recipe: Recipe) -> tuple[str, ...]:
    """The effective name of every step of a named recipe: its name, else its kind.

    Args:
        recipe (Recipe): A recipe from `named_recipe`.

    Returns:
        tuple[str, ...]: One name per step.
    """
    return tuple(step.kind if step.name is None else step.name for step in recipe.steps)


def _checked(recipe: Recipe) -> Recipe:
    """Name a recipe and require it to make a valid step list.

    Args:
        recipe (Recipe): The recipe.

    Returns:
        Recipe: The named recipe.

    Raises:
        RecipeViewError: If two steps share a name, two nodes are equal, or an input points at
            a step that is not earlier.
    """
    named = named_recipe(recipe)
    stand_ins = tuple(
        RawEntry(
            file=f"root/{index}",
            source_path=f"root/{index}",
            reader="columns",
            options={},
            signal=0,
            sha256=format(index, "064x"),
        )
        for index in range(len(named.roots))
    )
    try:
        ReplayStepList(epoch=NUMERICS_EPOCH, raw=stand_ins, steps=_entries(named.steps))
    except ValidationError as error:
        problem = f"the recipe is not a valid step list: {describe(error)}"
        raise RecipeViewError(problem, "export the recipe of a result's lineage") from error
    return named


def _placeholders(fields: Mapping[str, bool], counts: Mapping[str, int]) -> dict[str, JsonValue]:
    """Stand-in content ids for the input fields, so a step model validates without its data.

    Args:
        fields (Mapping[str, bool]): Each input field, True for a tuple field.
        counts (Mapping[str, int]): The number of ids each field holds.

    Returns:
        dict[str, JsonValue]: Distinct ids per field and slot.
    """
    found: dict[str, JsonValue] = {}
    number = 0
    for field, many in fields.items():
        ids: list[JsonValue] = []
        for _ in range(counts.get(field, 1)):
            number += 1
            ids.append("sha256:" + format(number, "064x"))
        found[field] = ids if many else ids[0]
    return found


def _validated(
    step_cls: type[Step], parameters: Mapping[str, JsonValue], counts: Mapping[str, int], where: str
) -> Step:
    """Validate parameters through the step model with stand-in inputs.

    Args:
        step_cls (type[Step]): The step class.
        parameters (Mapping[str, JsonValue]): The parameters, without the input fields.
        counts (Mapping[str, int]): The number of ids each input field holds.
        where (str): The step's name, for the message.

    Returns:
        Step: The step.

    Raises:
        RecipeViewError: If a parameter names an input field or the model refuses them.
    """
    fields = input_fields(step_cls)
    clash = sorted(set(parameters) & set(fields))
    if clash:
        problem = f"step {where} gives its input field {clash[0]} as a parameter"
        raise RecipeViewError(problem, "name inputs in the inputs list only")
    payload: dict[str, JsonValue] = {**parameters, **_placeholders(fields, counts)}
    if "step" in step_cls.model_fields:
        payload["step"] = step_cls.kind
    try:
        return step_cls.model_validate(payload)
    except ValidationError as error:
        errors = "; ".join(found.line() for found in spec_error(error, payload).problems)
        problem = f"step {where} ({step_cls.kind}) refuses its parameters: {errors}"
        raise RecipeViewError(problem, "correct the parameters of that step") from error


def _canonical_parameters(step_cls: type[Step], step: Step) -> dict[str, JsonValue]:
    return _JSON_OBJECT.validate_python(
        step.model_dump(mode="json", exclude=set(input_fields(step_cls)))
    )


def _strict(parameters: Mapping[str, JsonValue]) -> str:
    """Write parameters as JSON that tells ``1`` from ``1.0`` and keeps the key order.

    Python's ``==`` takes them as equal, but the TOML view writes them differently, so every
    lossless check compares this text.

    Args:
        parameters (Mapping[str, JsonValue]): The parameters.

    Returns:
        str: The JSON text.
    """
    return json.dumps(dict(parameters))


def _counts(step: RecipeStep) -> dict[str, int]:
    return {binding.field: len(binding.nodes) for binding in step.inputs}


def _require_canonical(step: RecipeStep, name: str) -> type[Step]:
    """Require a step's inputs in field order and its parameters in the model's canonical form.

    Args:
        step (RecipeStep): The step.
        name (str): Its effective name.

    Returns:
        type[Step]: Its registered class.

    Raises:
        RecipeViewError: If the kind is not registered, the bindings are not the input fields
            in declaration order, or the parameters differ from the model's own dump of them.
    """
    step_cls = _registered(step.kind)
    fields = input_fields(step_cls)
    if [(b.field, b.many) for b in step.inputs] != list(fields.items()):
        problem = f"step {name} binds {[b.field for b in step.inputs]}, not {list(fields)}"
        raise RecipeViewError(problem, "export the recipe of a result's lineage")
    given = {key: value for key, value in step.parameters.items() if key != "step"}
    built = _validated(step_cls, given, _counts(step), name)
    if _strict(_canonical_parameters(step_cls, built)) != _strict(step.parameters):
        problem = f"the parameters of step {name} are not the {step.kind} model's own form"
        raise RecipeViewError(problem, "export the recipe of a result's lineage")
    return step_cls


def _toml_string(text: str) -> str:
    """Write a TOML basic string.

    Args:
        text (str): The string.

    Returns:
        str: The quoted string with every character TOML requires escaped.

    Raises:
        RecipeViewError: If the string holds a lone surrogate, which TOML cannot write.
    """
    out: list[str] = []
    for char in text:
        code = ord(char)
        if code in _SURROGATES:
            problem = "a string of the recipe holds a lone surrogate, which TOML cannot write"
            raise RecipeViewError(problem, "use a string of valid Unicode")
        if char in _TOML_ESCAPES:
            out.append(_TOML_ESCAPES[char])
        elif code < _FIRST_PRINTABLE or code == _DELETE:
            out.append(f"\\u{code:04X}")
        else:
            out.append(char)
    return '"' + "".join(out) + '"'


def _toml_key(key: str) -> str:
    return key if _BARE_KEY.match(key) else _toml_string(key)


def _toml_value(value: JsonValue, where: str) -> str:
    """Write one JSON value as an inline TOML value; an object drops its null keys.

    Args:
        value (JsonValue): The value.
        where (str): The step and parameter, for the message.

    Returns:
        str: The TOML text.

    Raises:
        RecipeViewError: If the value is null, or an integer outside 64 bits.
    """
    match value:
        case None:
            problem = f"{where} holds a null inside a list, which TOML cannot write"
            raise RecipeViewError(problem, "export a recipe without null list items")
        case bool():
            return "true" if value else "false"
        case int():
            if not -_INT64 <= value < _INT64:
                problem = f"{where} holds an integer beyond 64 bits, which TOML cannot write"
                raise RecipeViewError(problem, "use a smaller integer")
            return str(value)
        case float():
            return _toml_float(value)
        case str():
            return _toml_string(value)
        case list():
            return "[" + ", ".join(_toml_value(item, where) for item in value) + "]"
        case dict():
            items = [
                f"{_toml_key(key)} = {_toml_value(item, where)}"
                for key, item in value.items()
                if item is not None
            ]
            return "{ " + ", ".join(items) + " }" if items else "{}"


def _toml_float(value: float) -> str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return repr(value)


def _input_text(node: NodeRef, recipe: Recipe, names: tuple[str, ...]) -> str:
    if isinstance(node, RootRef):
        return recipe.roots[node.root].content_id
    return names[node.step]


def _step_table(step: RecipeStep, name: str, recipe: Recipe, names: tuple[str, ...]) -> str:
    """Write one ``[steps.<name>]`` table.

    Args:
        step (RecipeStep): The step.
        name (str): Its effective name.
        recipe (Recipe): The recipe, for the root ids.
        names (tuple[str, ...]): Every step's effective name.

    Returns:
        str: The table, ending with a newline.

    Raises:
        RecipeViewError: If a parameter is called ``kind`` or ``inputs``.
    """
    _require_canonical(step, name)
    inputs = [
        _toml_string(_input_text(node, recipe, names))
        for binding in step.inputs
        for node in binding.nodes
    ]
    lines = [
        f"[steps.{name}]",
        f"kind = {_toml_string(step.kind)}",
        f"inputs = [{', '.join(inputs)}]",
    ]
    for key, value in step.parameters.items():
        if key == "step" or value is None:
            continue
        if key in _RESERVED_KEYS:
            problem = f"step {name} has a parameter {key}, a key of the TOML view itself"
            raise RecipeViewError(problem, "export this recipe as Python or MCP calls")
        lines.append(f"{_toml_key(key)} = {_toml_value(value, f'step {name}, {key}')}")
    return "\n".join(lines) + "\n"


def recipe_toml(recipe: Recipe) -> str:
    """Write a recipe as its TOML view, notation C.

    Args:
        recipe (Recipe): The recipe.

    Returns:
        str: The TOML text; `load_recipe_toml` reads it back to `named_recipe` of the recipe.

    Raises:
        RecipeViewError: If the recipe is not a valid step list, a step is not registered or not
            in its model's canonical form, a value has no TOML form, or the text does not read
            back to the same recipe.
    """
    named = _checked(recipe)
    names = _names(named)
    tables = [
        _step_table(step, name, named, names) for step, name in zip(named.steps, names, strict=True)
    ]
    text = "\n".join([f"version = {RECIPE_TOML_VERSION}\n", *tables])
    back = _parse(text)
    same_steps = [step.model_dump_json() for step in back.steps] == [
        step.model_dump_json() for step in named.steps
    ]
    if back.roots != tuple(root.content_id for root in named.roots) or not same_steps:
        problem = "the recipe does not read back from its TOML view"
        raise RecipeViewError(problem, "export the recipe of a result's lineage")
    return text


def _toml_file(text: str) -> _TomlFile:
    """Read the top level of a TOML view.

    Args:
        text (str): The text.

    Returns:
        _TomlFile: The version and the tables.

    Raises:
        RecipeViewError: If the text is longer than `MAX_TOML_BYTES`, not TOML or not a recipe
            view.
    """
    if len(text) > MAX_TOML_BYTES:
        problem = f"the recipe is longer than {MAX_TOML_BYTES} characters"
        raise RecipeViewError(problem, "split the recipe into smaller ones")
    try:
        tables = tomllib.loads(checked_toml(text))
    except (ValueError, RecursionError) as error:
        problem = f"the recipe is not TOML: {error}"
        raise RecipeViewError(problem, "correct the TOML syntax") from error
    try:
        return _TomlFile.model_validate(tables)
    except ValidationError as error:
        problem = f"the TOML is not a recipe view: {describe(error)}"
        raise RecipeViewError(
            problem, "write version = 1 and at least one [steps.<name>] table"
        ) from error


class _Ref(BaseModel):
    """An input as the TOML names it, resolved: an earlier step or a root content id.

    Attributes:
        step (int | None): Position of the earlier step.
        root (str | None): Content id of the root.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    step: int | None = None
    root: str | None = None


def _ref(text: JsonValue, earlier: Mapping[str, int], where: str) -> _Ref:
    if isinstance(text, str) and text in earlier:
        return _Ref(step=earlier[text])
    if isinstance(text, str) and _CONTENT_ID.match(text):
        return _Ref(root=text)
    problem = f"step {where} reads {text!r}, which is no earlier step and no content id"
    raise RecipeViewError(problem, "name a step defined above it or a stored raw signal")


def _split(
    fields: Mapping[str, bool], refs: tuple[_Ref, ...], where: str
) -> dict[str, tuple[_Ref, ...]]:
    """Fill the input fields from the flat inputs list: one per single field, rest to the tuple.

    Args:
        fields (Mapping[str, bool]): The input fields in declaration order.
        refs (tuple[_Ref, ...]): The inputs as written.
        where (str): The step's name.

    Returns:
        dict[str, tuple[_Ref, ...]]: The inputs of each field.

    Raises:
        RecipeViewError: If the number of inputs does not fit the fields.
    """
    singles = sum(not many for many in fields.values())
    has_many = any(fields.values())
    spare = len(refs) - singles
    if spare < 1 if has_many else spare != 0:
        problem = f"step {where} gives {len(refs)} inputs for its fields {list(fields)}"
        next_step = "give one input per single field and one or more for a tuple field"
        raise RecipeViewError(problem, next_step)
    found: dict[str, tuple[_Ref, ...]] = {}
    position = 0
    for field, many in fields.items():
        take = spare if many else 1
        found[field] = refs[position : position + take]
        position += take
    return found


class _Table(BaseModel):
    """One step table as read, its inputs resolved to fields.

    Attributes:
        name (str): The table's name.
        kind (str): The step kind.
        bound (dict[str, tuple[_Ref, ...]]): The inputs per field.
        parameters (dict[str, JsonValue]): The canonical parameters.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    kind: str
    bound: dict[str, tuple[_Ref, ...]]
    parameters: dict[str, JsonValue]


def _table(name: str, body: dict[str, JsonValue], earlier: Mapping[str, int]) -> _Table:
    """Read one ``[steps.<name>]`` table.

    Args:
        name (str): The table's name.
        body (dict[str, JsonValue]): Its keys.
        earlier (Mapping[str, int]): The names defined above it, by position.

    Returns:
        _Table: The table.

    Raises:
        RecipeViewError: If the name is no step name, or ``kind`` or ``inputs`` is missing or
            of the wrong type.
    """
    try:
        _STEP_NAME.validate_python(name)
    except ValidationError as error:
        problem = f"{name!r} is not a step name (lower snake case, no double underscore)"
        raise RecipeViewError(problem, "rename the table") from error
    kind, inputs = body.get("kind"), body.get("inputs")
    if not isinstance(kind, str) or not isinstance(inputs, list):
        problem = f"step {name} needs kind as a string and inputs as a list"
        raise RecipeViewError(problem, 'write kind = "<kind>" and inputs = [...]')
    step_cls = _registered(kind)
    fields = input_fields(step_cls)
    bound = _split(fields, tuple(_ref(item, earlier, name) for item in inputs), name)
    given = {key: value for key, value in body.items() if key not in _RESERVED_KEYS}
    step = _validated(step_cls, given, {field: len(refs) for field, refs in bound.items()}, name)
    return _Table(
        name=name, kind=kind, bound=bound, parameters=_canonical_parameters(step_cls, step)
    )


def _lineage_order(
    inputs: tuple[tuple[tuple[str, int | str], ...], ...],
) -> tuple[list[int], list[str]]:
    """Visit the steps from the last one, parents first, as `lineage_of` walks a result.

    Args:
        inputs (tuple[tuple[tuple[str, int | str], ...], ...]): Per step, its inputs in field
            order as ``("step", position)`` or ``("root", content id)``.

    Returns:
        tuple[list[int], list[str]]: The steps in visit order and the roots in first-visit
            order; a step the last one does not read is not visited.
    """
    steps: list[int] = []
    roots: list[str] = []
    seen: set[int] = set()
    pending: list[tuple[int, int]] = [(len(inputs) - 1, 0)]
    while pending:
        step, at = pending.pop()
        if at < len(inputs[step]):
            pending.append((step, at + 1))
            origin, value = inputs[step][at]
            if origin == "root" and isinstance(value, str) and value not in roots:
                roots.append(value)
            elif origin == "step" and isinstance(value, int) and value not in seen:
                seen.add(value)
                pending.append((value, 0))
        else:
            steps.append(step)
    return steps, roots


def _parse(text: str) -> _Parsed:
    """Read a TOML view back without the store.

    Args:
        text (str): The text.

    Returns:
        _Parsed: The root ids in lineage order (roots no walk reaches follow in file order)
            and the steps with canonical names.

    Raises:
        RecipeViewError: If no step names a raw signal, so a replay had nothing to start from.
    """
    tables: list[_Table] = []
    for name, body in _toml_file(text).steps.items():
        tables.append(
            _table(name, body, {table.name: number for number, table in enumerate(tables)})
        )
    flat = tuple(
        tuple(
            ("step", ref.step) if ref.step is not None else ("root", str(ref.root))
            for refs in table.bound.values()
            for ref in refs
        )
        for table in tables
    )
    _, visited = _lineage_order(flat)
    file_order = [value for step in flat for origin, value in step if origin == "root"]
    roots = list(dict.fromkeys([*visited, *(str(value) for value in file_order)]))
    if not roots:
        problem = f"no step reads a stored raw signal: {', '.join(table.name for table in tables)}"
        raise RecipeViewError(problem, "write the content id of a raw signal into inputs")
    steps = tuple(
        RecipeStep(
            kind=table.kind,
            parameters=table.parameters,
            inputs=tuple(
                Binding(
                    field=field,
                    many=input_fields(_registered(table.kind))[field],
                    nodes=tuple(
                        StepRef(step=ref.step)
                        if ref.step is not None
                        else RootRef(root=roots.index(str(ref.root)))
                        for ref in refs
                    ),
                )
                for field, refs in table.bound.items()
            ),
            name=table.name,
        )
        for table in tables
    )
    return _Parsed(roots=tuple(roots), steps=_canonical(steps))


def load_recipe_toml(text: str, fetch: FetchDocument) -> Recipe:
    """Read a TOML view back into a recipe whose roots are stored raw signals.

    Args:
        text (str): The TOML view.
        fetch (FetchDocument): Reads the raw signals the inputs name.

    Returns:
        Recipe: The recipe, names in stored form; `recipe_toml` writes the same text again for
            a text that it wrote.

    Raises:
        RecipeViewError: If the text is not a recipe view, a kind is not registered, a step
            refuses its parameters, an input names no earlier step, a content id is no raw
            signal, no step names a raw signal, or the steps do not make a valid step list.
    """
    parsed = _parse(text)
    roots: list[RecipeRoot] = []
    for content_id in parsed.roots:
        doc = fetch(content_id)
        if not isinstance(doc, RawSignal):
            problem = f"the input {content_id} is a {type(doc).__name__}, not a stored raw signal"
            raise RecipeViewError(problem, "name the raw signal a lineage starts from")
        roots.append(RecipeRoot(content_id=content_id, result_digest=result_digest(doc)))
    return _checked(Recipe(roots=tuple(roots), steps=parsed.steps))


def load_recipe_file(path: Path, fetch: FetchDocument) -> Recipe:
    """Read a recipe from a TOML file a person wrote.

    Args:
        path (Path): The file; ``.yaml``, ``.yml`` and ``.json`` names are refused unread.
        fetch (FetchDocument): Reads the raw signals the inputs name.

    Returns:
        Recipe: What `load_recipe_toml` returns for the file's text.

    Raises:
        HumanFileFormatError: The file is named ``.yaml``, ``.yml`` or ``.json``.
        RecipeViewError: The file cannot be read as UTF-8 text, or `load_recipe_toml` refuses it.
    """  # noqa: DOC502  # the first by require_toml_name
    require_toml_name(path)
    try:
        text = read_capped(path, MAX_TOML_BYTES).decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        problem = f"the recipe file {path.name} cannot be read as UTF-8 text: {describe(error)}"
        raise RecipeViewError(problem, "name a readable TOML file") from error
    return load_recipe_toml(text, fetch)


def _inputs_of(recipe: Recipe) -> tuple[tuple[tuple[str, int | str], ...], ...]:
    return tuple(
        tuple(
            ("root", recipe.roots[node.root].content_id)
            if isinstance(node, RootRef)
            else ("step", node.step)
            for binding in step.inputs
            for node in binding.nodes
        )
        for step in recipe.steps
    )


def _require_replayable(recipe: Recipe) -> None:
    """Require what a run cannot change: lineage order of steps and roots and derived names.

    The Python and MCP views carry no step name, and a run's recipe is read from the lineage
    of its last result, so only a recipe in that order with derived names comes back.

    Args:
        recipe (Recipe): A named recipe.

    Raises:
        RecipeViewError: If a step is not read by the last one, the order is not the lineage's,
            or a step has a name the run would not give it.
    """
    steps, roots = _lineage_order(_inputs_of(recipe))
    if steps != list(range(len(recipe.steps))) or roots != [r.content_id for r in recipe.roots]:
        problem = "the steps are not in the order the lineage of the last step gives"
        raise RecipeViewError(
            problem, "export the recipe of a result's lineage, or use the TOML view"
        )
    unnamed = _with_names(recipe.steps, (None for _ in recipe.steps))
    derived = _names(Recipe(roots=recipe.roots, steps=_canonical(unnamed)))
    if derived != _names(recipe):
        problem = f"the step names {list(_names(recipe))} are not the derived names {list(derived)}"
        raise RecipeViewError(
            problem, "keep chosen names in the TOML view; a run derives the names"
        )


class _Imports(BaseModel):
    """The classes a Python view imports, each under one unique name.

    Attributes:
        names (dict[str, str]): ``module:qualname`` to the name the script uses.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    names: dict[str, str] = Field(default_factory=dict)

    def use(self, cls: type) -> str:
        """Name a class in the script, aliased when its name is already taken.

        Args:
            cls (type): A top-level class.

        Returns:
            str: Its name in the script.

        Raises:
            RecipeViewError: If the class is not importable by module and name.
        """
        if "." in cls.__qualname__ or "[" in cls.__name__:
            problem = f"the value type {cls.__qualname__} cannot be imported by name"
            raise RecipeViewError(problem, "export this recipe as TOML or MCP calls")
        key = f"{cls.__module__}:{cls.__name__}"
        if key not in self.names:
            taken = set(self.names.values()) | _PYTHON_TAKEN
            alias = cls.__name__
            if alias in taken:
                alias = f"{cls.__module__.rsplit('.', 1)[-1]}_{cls.__name__}"
            self.names[key] = alias
        return self.names[key]

    def lines(self) -> list[str]:
        """Write the import lines: one per module, both sorted.

        Returns:
            list[str]: One ``from <module> import ...`` per module.
        """
        by_module: dict[str, list[str]] = {}
        for key, alias in sorted(self.names.items()):
            module, name = key.split(":")
            by_module.setdefault(module, []).append(name if alias == name else f"{name} as {alias}")
        return [f"from {module} import {', '.join(names)}" for module, names in by_module.items()]


def _is_default(model: type[BaseModel], field: str, value: object) -> bool:
    info = model.model_fields[field]
    if info.is_required():
        return False
    default: object = info.get_default(call_default_factory=True)
    return value == default


def _python_container(
    value: tuple[object, ...] | list[object] | dict[object, object], imports: _Imports, where: str
) -> str:
    """Write a tuple, list or dict as a Python display of its items.

    Args:
        value (tuple[object, ...] | list[object] | dict[object, object]): The container.
        imports (_Imports): Collects the classes used.
        where (str): The step and field, for the message.

    Returns:
        str: The display.
    """
    if isinstance(value, dict):
        pairs = (
            f"{_python(k, imports, where)}: {_python(v, imports, where)}" for k, v in value.items()
        )
        return "{" + ", ".join(pairs) + "}"
    items = [_python(item, imports, where) for item in value]
    if isinstance(value, list):
        return "[" + ", ".join(items) + "]"
    return "(" + ", ".join(items) + ("," if len(items) == 1 else "") + ")"


def _python_model(value: BaseModel, imports: _Imports, where: str) -> str:
    """Write a model as its constructor call with every field that differs from its default.

    Args:
        value (BaseModel): The model.
        imports (_Imports): Collects the classes used.
        where (str): The step and field, for the message.

    Returns:
        str: The call.
    """
    model = type(value)
    arguments = [
        f"{field}={_python(getattr(value, field), imports, where)}"
        for field in model.model_fields
        if not _is_default(model, field, getattr(value, field))
    ]
    return f"{imports.use(model)}({', '.join(arguments)})"


def _python(value: object, imports: _Imports, where: str) -> str:
    """Write a field value as a Python expression: literals and model constructors only.

    A float is always finite here: the parameters come from a JSON dump, which has no
    infinity or NaN, so ``repr`` writes every scalar.

    Args:
        value (object): The value of a validated step field.
        imports (_Imports): Collects the classes used.
        where (str): The step and field, for the message.

    Returns:
        str: The expression.

    Raises:
        RecipeViewError: If the value has a type the view does not write.
    """
    match value:
        case enum.Enum():
            return f"{imports.use(type(value))}.{value.name}"
        case None | bool() | int() | float() | str():
            return repr(value)
        case BaseModel():
            return _python_model(value, imports, where)
        case tuple() | list() | dict():
            return _python_container(value, imports, where)
        case _:
            problem = (
                f"{where} holds a {type(value).__name__}, which the Python view does not write"
            )
            raise RecipeViewError(problem, "export this recipe as TOML or MCP calls")


def _python_input(node: NodeRef, recipe: Recipe, names: tuple[str, ...]) -> str:
    if isinstance(node, RootRef):
        return repr(recipe.roots[node.root].content_id)
    return f"{names[node.step]}.content_id"


def _python_call(
    step: RecipeStep, name: str, recipe: Recipe, names: tuple[str, ...], imports: _Imports
) -> str:
    """Write one step as an E' call bound to its name.

    Args:
        step (RecipeStep): The step.
        name (str): Its name, the variable.
        recipe (Recipe): The recipe.
        names (tuple[str, ...]): Every step's name.
        imports (_Imports): Collects the classes used.

    Returns:
        str: The line.

    Raises:
        RecipeViewError: If the name is a Python keyword or a name the script uses, or the
            written fields do not make the same step again.
    """
    if keyword.iskeyword(name) or name in _PYTHON_TAKEN:
        problem = f"the step name {name!r} cannot be a Python variable"
        raise RecipeViewError(problem, "rename the step in the TOML view")
    step_cls = _require_canonical(step, name)
    built = _validated(
        step_cls, {k: v for k, v in step.parameters.items() if k != "step"}, _counts(step), name
    )
    bindings = {binding.field: binding for binding in step.inputs}
    arguments: list[str] = []
    kept: dict[str, object] = {}
    for field in step_cls.model_fields:
        if field in bindings:
            refs = [_python_input(node, recipe, names) for node in bindings[field].nodes]
            many = bindings[field].many
            arguments.append(
                f"{field}="
                + (f"({', '.join(refs)}{',' if len(refs) == 1 else ''})" if many else refs[0])
            )
        elif field != "step" and not _is_default(step_cls, field, value := getattr(built, field)):
            kept[field] = value
            arguments.append(f"{field}={_python(value, imports, f'step {name}, {field}')}")
    again = step_cls.model_validate(
        {**kept, **_placeholders(input_fields(step_cls), _counts(step))}
    )
    if _strict(_canonical_parameters(step_cls, again)) != _strict(step.parameters):
        problem = f"step {name} does not come back from the fields its call writes"
        raise RecipeViewError(problem, "export this recipe as TOML")
    return f"{name} = sf.{step.kind}({', '.join([*arguments, 'project=project'])})"


def recipe_python(recipe: Recipe) -> str:
    """Write a recipe as its Python view, notation E'.

    A recipe that is not a valid step list, not in lineage order, has a chosen step name, or
    holds a step or value without a Python form is refused with `RecipeViewError`.

    Args:
        recipe (Recipe): The recipe.

    Returns:
        str: A script that binds the project of the current folder and makes the recipe's
            steps with the notebook functions; run, its last result has this recipe.
    """
    named = _checked(recipe)
    _require_replayable(named)
    names = _names(named)
    imports = _Imports()
    calls = [
        _python_call(step, name, named, names, imports)
        for step, name in zip(named.steps, names, strict=True)
    ]
    header = [
        '"""A SpectraFit recipe in notebook notation; run it in the folder of its project."""',
        "",
        "from pathlib import Path",
        "",
        "import spectrafit as sf",
        *imports.lines(),
        "",
        'project = sf.open_project(Path("."))',
    ]
    return "\n".join([*header, *calls]) + "\n"


def recipe_mcp(lineage: Lineage, annotations: tuple[str, ...] = ()) -> tuple[McpCall, ...]:
    """Write the recipe of a lineage as the MCP tool calls that make it again.

    Every step of a lineage made a document, so none is a view and each call is the step's
    commit tool. A field its model leaves out of the parameters (``seeded_from`` of a fit that has
    no seed) is left out of the call, where the tool gives it the same default. A recipe that is
    not a valid step list or holds a step that is not canonical is refused with
    `RecipeViewError`.

    Args:
        lineage (Lineage): The lineage; its step outputs name the inputs of later calls.
        annotations (tuple[str, ...]): The lines of the annotation log, for the last call.

    Returns:
        tuple[McpCall, ...]: One call per step, in run order.
    """
    named = _checked(lineage.recipe)
    _require_replayable(named)
    names = _names(named)
    calls: list[McpCall] = []
    for step, name in zip(named.steps, names, strict=True):
        step_cls = _require_canonical(step, name)
        bindings = {binding.field: binding for binding in step.inputs}
        arguments: dict[str, JsonValue] = {}
        for field in step_cls.model_fields:
            if field in bindings:
                ids: list[JsonValue] = [
                    named.roots[node.root].content_id
                    if isinstance(node, RootRef)
                    else lineage.step_outputs[node.step]
                    for node in bindings[field].nodes
                ]
                arguments[field] = ids if bindings[field].many else ids[0]
            elif field in step.parameters:
                arguments[field] = step.parameters[field]
        tool = f"{UNIT_PREFIX[step_cls.unit]}_{step.kind}_commit"
        calls.append(McpCall(tool=tool, arguments={"step": arguments}))
    if annotations:
        calls[-1] = calls[-1].model_copy(update={"annotations": annotations})
    return tuple(calls)


def recipe_graph(recipe: Recipe, annotations: tuple[str, ...] = ()) -> RecipeGraph:
    """Write a recipe as its graph view: roots, steps and every explicit input.

    A recipe that is not a valid step list is refused with `RecipeViewError`.

    Args:
        recipe (Recipe): The recipe.
        annotations (tuple[str, ...]): The lines of the annotation log.

    Returns:
        RecipeGraph: One node per root and step and one edge per input slot; export only.
    """
    named = _checked(recipe)
    names = _names(named)
    edges = tuple(
        GraphEdge(
            producer=f"raw:{node.root}" if isinstance(node, RootRef) else names[node.step],
            consumer=names[number],
            field=binding.field,
            slot=slot,
        )
        for number, step in enumerate(named.steps)
        for binding in step.inputs
        for slot, node in enumerate(binding.nodes)
    )
    return RecipeGraph(
        roots=tuple(
            GraphRoot(id=f"raw:{number}", content_id=root.content_id)
            for number, root in enumerate(named.roots)
        ),
        steps=tuple(
            GraphStep(id=name, kind=step.kind)
            for step, name in zip(named.steps, names, strict=True)
        ),
        edges=edges,
        annotations=annotations,
    )


def recipe_view(
    lineage: Lineage, form: RecipeForm, annotations: AnnotationLog | None = None
) -> str:
    """Write the recipe of a lineage in one view as text, the same from every door.

    Args:
        lineage (Lineage): The lineage of a result.
        form (RecipeForm): The view.
        annotations (AnnotationLog | None): The annotation log of the project to carry; None shows
            the recipe alone.

    Returns:
        str: The TOML or Python text, or the MCP calls or the graph as indented JSON.
    """
    match form:
        case "toml":
            return with_log_comments(recipe_toml(lineage.recipe), annotations)
        case "python":
            return with_log_comments(recipe_python(lineage.recipe), annotations)
        case "mcp":
            lines = log_lines(annotations)
            text = _CALLS.dump_json(recipe_mcp(lineage, lines), indent=2).decode()
        case "graph":
            lines = log_lines(annotations)
            text = recipe_graph(lineage.recipe, lines).model_dump_json(indent=2)
    tell_of_notes("\n".join(lines))
    return text
