"""The MCP tool list does not break from 2.1.0b1, the first beta, on.

From 2.1.0b1 a removed or renamed tool, a removed field or a changed type against the stored tool
list fails; adding a tool or an optional field passes. The baseline is taken with:

    uv run python -m tests.test_mcp_contract_freeze

It writes `BASELINE` and refuses to write over it. The baseline was taken before the version
is set, so the comparison already runs. A wanted break before 2.1.0b1 takes it anew:
delete the file and write it again. From 2.1.0b1 on it stays. The stored schemas are checked by
`tools/check_schemas.py`.
"""

import asyncio
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal

import pytest
from fastmcp import Client
from packaging.version import Version
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

import spectrafit
from spectrafit.mcp import _generator, build_server

BASELINE: Final = Path(__file__).parent / "data" / "mcp_contract_b1.json"
"""The tool list that is fixed from 2.1.0b1 on."""
FIRST_FROZEN: Final = Version("2.1.0b1")

type Side = Literal["input", "output"]
type Schema = dict[str, JsonValue]


class Field(BaseModel):
    """One place in the schema of a tool: what may stand there.

    Attributes:
        kinds (tuple[str, ...]): The alternatives: a JSON type, or an object named by its
            constant fields, else by its class where two alternatives would be named alike.
        values (tuple[str, ...]): The allowed values of an enum or a constant, each with its
            alternative; empty for an open field.
        required (bool): Whether its object requires it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kinds: tuple[str, ...]
    values: tuple[str, ...]
    required: bool


class Tool(BaseModel):
    """The contract of one tool: its fields by their path, for each direction.

    Attributes:
        input (dict[str, Field]): The arguments.
        output (dict[str, Field]): The result.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    input: dict[str, Field]
    output: dict[str, Field]


_CONTRACT: Final = TypeAdapter(dict[str, Tool])
_SCHEMA: Final = TypeAdapter(Schema)


def _object(value: JsonValue) -> Schema:
    return _SCHEMA.validate_python(value)


def _list(value: JsonValue) -> list[JsonValue]:
    assert isinstance(value, list)
    return value


def _alternatives(node: Schema, definitions: Schema) -> list[tuple[str | None, Schema]]:
    """Expand a node into the schemas that may stand there.

    Args:
        node (Schema): A node of the schema.
        definitions (Schema): The ``$defs`` of the schema.

    Returns:
        list[tuple[str | None, Schema]]: Each schema with its class name, if it has one. The
            title of a list or a map is that of its field, not of a class.
    """
    reference = node.get("$ref")
    if isinstance(reference, str):
        name = reference.rsplit("/", 1)[-1]
        found = _alternatives(_object(definitions[name]), definitions)
        return [(inner or name, schema) for inner, schema in found]
    for union in ("anyOf", "oneOf"):
        if union in node:
            return [
                alternative
                for member in _list(node[union])
                for alternative in _alternatives(_object(member), definitions)
            ]
    title = node.get("title")
    return [(title if isinstance(title, str) and "properties" in node else None, node)]


def _key(schema: Schema) -> str:
    """Name an alternative by its type and, for an object, its constant fields.

    Args:
        schema (Schema): One alternative.

    Returns:
        str: The name.
    """
    named = str(schema.get("type", "any"))
    constants = [
        f"{name}={_object(field)['const']}"
        for name, field in sorted(_object(schema.get("properties", {})).items())
        if "const" in _object(field)
    ]
    return f"{named}[{','.join(constants)}]" if constants else named


def _keyed(node: Schema, definitions: Schema) -> list[tuple[str, str | None, Schema]]:
    found = [(_key(schema), name, schema) for name, schema in _alternatives(node, definitions)]
    keys = [key for key, _, _ in found]
    return [
        (f"{key}:{name}" if keys.count(key) > 1 and name is not None else key, name, schema)
        for key, name, schema in found
    ]


def _walk(
    node: Schema, path: str, definitions: Schema, seen: tuple[str, ...], *, required: bool
) -> dict[str, Field]:
    """Give the field at ``path`` and everything below it; a recursive class is cut.

    Args:
        node (Schema): The node at the path.
        path (str): Its path.
        definitions (Schema): The ``$defs`` of the schema.
        seen (tuple[str, ...]): The classes above the node.
        required (bool): Whether its object requires it.

    Returns:
        dict[str, Field]: The fields by path.
    """
    kinds: set[str] = set()
    values: set[str] = set()
    found: dict[str, Field] = {}
    for key, name, schema in _keyed(node, definitions):
        kinds.add(key)
        allowed = schema.get("enum", [schema["const"]] if "const" in schema else [])
        values |= {f"{key}:{value!r}" for value in _list(allowed)}
        if name is not None and name in seen:
            continue
        below = f"{path}<{key}>"
        inner = (*seen, name) if name is not None else seen
        needed = _list(schema.get("required", []))
        for field, child in _object(schema.get("properties", {})).items():
            at = f"{below}/{field}"
            found |= _walk(_object(child), at, definitions, inner, required=field in needed)
        for suffix, child in _containers(schema):
            found |= _walk(child, f"{below}{suffix}", definitions, inner, required=False)
    found[path] = Field(kinds=tuple(sorted(kinds)), values=tuple(sorted(values)), required=required)
    return found


def _containers(schema: Schema) -> list[tuple[str, Schema]]:
    """Give the schemas of the items of an array and of the values of a map.

    Args:
        schema (Schema): One alternative.

    Returns:
        list[tuple[str, Schema]]: Each schema with the suffix of its path.
    """
    found: list[tuple[str, Schema]] = []
    if isinstance(schema.get("items"), dict):
        found.append(("[]", _object(schema["items"])))
    found += [
        (f"[{place}]", _object(item))
        for place, item in enumerate(_list(schema.get("prefixItems", [])))
    ]
    if isinstance(schema.get("additionalProperties"), dict):
        found.append(("{}", _object(schema["additionalProperties"])))
    return found


def fields_of(schema: Schema) -> dict[str, Field]:
    """Flatten a JSON schema into its fields by path.

    Args:
        schema (Schema): The schema of the arguments or of the result of a tool.

    Returns:
        dict[str, Field]: The fields; the schema itself is at the empty path.
    """
    return _walk(schema, "", _object(schema.get("$defs", {})), (), required=True)


def _field_problems(old: Field, new: Field, side: Side) -> list[str]:
    found: list[str] = []
    if lost := sorted(set(old.kinds) - set(new.kinds)):
        found.append(f"changed type: {', '.join(lost)} is gone")
    added = sorted(set(new.kinds) - set(old.kinds))
    another_variant = len(old.kinds) > 1 and all(kind.startswith("object") for kind in added)
    if side == "output" and added and not another_variant:
        found.append(f"changed type: may now be {', '.join(added)}")
    if (removed := sorted(set(old.values) - set(new.values))) and new.values:
        found.append(f"removed value: {', '.join(removed)}")
    if side == "input" and new.values and not old.values:
        found.append("changed type: now limited to fixed values")
    if side == "input" and new.required and not old.required:
        found.append("now required")
    if side == "output" and old.required and not new.required:
        found.append("no longer always present")
    return found


def _side_problems(
    old: Mapping[str, Field], new: Mapping[str, Field], side: Side
) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for path, field in old.items():
        if path not in new:
            found.append((path, "removed field"))
            continue
        found += [(path, problem) for problem in _field_problems(field, new[path], side)]
    objects = {f"{path}<{key}>" for path, field in old.items() for key in field.kinds}
    found += [
        (path, "new required field")
        for path, field in new.items()
        if side == "input" and field.required and path not in old
        if path.rpartition("/")[0] in objects
    ]
    return found


def breaking_changes(old: Mapping[str, Tool], new: Mapping[str, Tool]) -> list[str]:
    """List what a client written for the tools of ``old`` would miss in ``new``.

    Args:
        old (Mapping[str, Tool]): The frozen tools.
        new (Mapping[str, Tool]): The tools of now.

    Returns:
        list[str]: One line per removed tool, removed field, changed type or new demand.
    """
    found: list[str] = []
    for name, tool in sorted(old.items()):
        if name not in new:
            found.append(f"{name}: removed or renamed tool")
            continue
        sides: tuple[tuple[Side, dict[str, Field], dict[str, Field]], ...] = (
            ("input", tool.input, new[name].input),
            ("output", tool.output, new[name].output),
        )
        for side, frozen, current in sides:
            found += [
                f"{name} {side} {path}: {problem}"
                for path, problem in _side_problems(frozen, current, side)
            ]
    return found


def baseline_problems(version: str, baseline: Path, current: Mapping[str, Tool]) -> list[str]:
    """Check the tools of a version against the baseline.

    Args:
        version (str): The version of the package.
        baseline (Path): The stored tool list.
        current (Mapping[str, Tool]): The tools of now.

    Returns:
        list[str]: The breaking changes; a missing baseline is one from 2.1.0b1 on and none
            before it.
    """
    if baseline.exists():
        return breaking_changes(_CONTRACT.validate_json(baseline.read_bytes()), current)
    if Version(version) < FIRST_FROZEN:
        return []
    return [f"{baseline.name} is missing: take the tool list of the first beta"]


async def _listed() -> dict[str, Tool]:
    # the list leaves the output schemas out by default; what a result holds is frozen all the same
    async with Client(build_server(output_schemas=True)) as client:
        return {
            tool.name: Tool(
                input=fields_of(_object(tool.input_schema)),
                output=fields_of(_object(tool.output_schema or {})),
            )
            for tool in await client.list_tools()
        }


def live_contract() -> dict[str, Tool]:
    """Give the tools the server lists, those of a missing extra included.

    Returns:
        dict[str, Tool]: The contract of each tool.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_generator, "extra_available", lambda _extra: True)
        return asyncio.run(_listed())


def write_baseline(path: Path) -> None:
    """Take the tool list of 2.1.0b1; an existing one is never written over.

    Args:
        path (Path): Where the list goes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _CONTRACT.dump_json(live_contract(), indent=1).decode() + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)


@pytest.fixture(scope="module")
def current() -> dict[str, Tool]:
    return live_contract()


def test_the_tools_keep_the_contract_of_the_first_beta(current: dict[str, Tool]) -> None:
    assert baseline_problems(spectrafit.__version__, BASELINE, current) == []


def test_the_taken_baseline_agrees_with_the_tools_and_is_not_overwritten(
    current: dict[str, Tool], tmp_path: Path
) -> None:
    taken = tmp_path / "data" / "b1.json"
    write_baseline(taken)
    assert len(current) > 50
    assert baseline_problems("2.1.0b1", taken, current) == []
    with pytest.raises(FileExistsError):
        write_baseline(taken)


@pytest.mark.parametrize(
    ("version", "problems"),
    [
        ("2.0.0a1", 0),
        ("2.0.0a9", 0),
        ("2.1.0a1", 0),
        ("2.1.0b1.dev3", 0),
        ("2.1.0b1", 1),
        ("2.1.0rc1", 1),
        ("2.1.0", 1),
    ],
)
def test_from_the_first_beta_the_baseline_must_exist(
    version: str, problems: int, tmp_path: Path
) -> None:
    assert len(baseline_problems(version, tmp_path / "gone.json", {})) == problems


class _Schemas(BaseModel):
    """The schemas of one planted tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = "fit_fit"
    properties: dict[str, JsonValue]
    required: list[str]


BASE: Final[dict[str, JsonValue]] = {
    "source": {"type": "string"},
    "method": {"enum": ["a", "b"], "type": "string"},
    "width": {"anyOf": [{"type": "number"}, {"type": "null"}]},
    "model": {"$ref": "#/$defs/Model"},
}
DEFINITIONS: Final[dict[str, JsonValue]] = {
    "Model": {
        "type": "object",
        "properties": {"components": {"type": "array", "items": {"$ref": "#/$defs/Peak"}}},
    },
    "Peak": {
        "type": "object",
        "properties": {"kind": {"const": "gauss"}, "sigma": {"type": "number"}},
        "required": ["sigma"],
    },
}


def _tools(
    properties: Mapping[str, JsonValue],
    *,
    required: tuple[str, ...] = ("source",),
    name: str = "fit_fit",
    definitions: Mapping[str, JsonValue] = DEFINITIONS,
) -> dict[str, Tool]:
    schema: Schema = {
        "type": "object",
        "properties": dict(properties),
        "required": list(required),
        "$defs": dict(definitions),
    }
    return {name: Tool(input=fields_of(schema), output=fields_of(schema))}


def _without(field: str) -> dict[str, JsonValue]:
    return {name: schema for name, schema in BASE.items() if name != field}


def _peak(**fields: JsonValue) -> dict[str, JsonValue]:
    return {**DEFINITIONS, "Peak": {**_object(DEFINITIONS["Peak"]), **fields}}


LOR: Final[dict[str, JsonValue]] = {
    "type": "object",
    "properties": {"kind": {"const": "lor"}, "gamma": {"type": "number"}},
    "required": ["gamma"],
}
EITHER_PEAK: Final[dict[str, JsonValue]] = {
    **DEFINITIONS,
    "Model": {
        "type": "object",
        "properties": {
            "components": {
                "type": "array",
                "items": {"oneOf": [{"$ref": "#/$defs/Peak"}, {"$ref": "#/$defs/Lor"}]},
            }
        },
    },
    "Lor": LOR,
}


@pytest.mark.parametrize(
    ("changed", "fragment"),
    [
        (_tools(BASE, name="fit_refit"), "removed or renamed tool"),
        (_tools(_without("width")), "removed field"),
        (_tools({**_without("source"), "path": {"type": "string"}}), "removed field"),
        (_tools({**BASE, "source": {"type": "integer"}}), "changed type: string is gone"),
        (_tools({**BASE, "width": {"type": "number"}}), "changed type: null is gone"),
        (_tools({**BASE, "method": {"enum": ["a"], "type": "string"}}), "removed value"),
        (_tools(BASE, required=("source", "width")), "now required"),
        (
            _tools({**BASE, "extra": {"type": "string"}}, required=("source", "extra")),
            "new required",
        ),
        (
            _tools(BASE, definitions=_peak(properties={"kind": {"const": "gauss"}})),
            "removed field",
        ),
    ],
    ids=[
        "renamed-tool",
        "removed-field",
        "renamed-field",
        "changed-type",
        "not-nullable",
        "removed-value",
        "made-required",
        "new-required",
        "removed-nested-field",
    ],
)
def test_a_planted_breaking_change_is_named(changed: dict[str, Tool], fragment: str) -> None:
    found = breaking_changes(_tools(BASE), changed)
    assert any(fragment in line for line in found), found


@pytest.mark.parametrize(
    "changed",
    [
        _tools(BASE),
        {**_tools(BASE), **_tools(BASE, name="fit_more")},
        _tools({**BASE, "extra": {"type": "string"}}),
        _tools({**BASE, "source": {"type": "string", "description": "another text"}}),
        _tools({**BASE, "method": {"enum": ["a", "b", "c"], "type": "string"}}),
    ],
    ids=["same", "new-tool", "new-optional-field", "new-description", "new-enum-value"],
)
def test_an_addition_passes(changed: dict[str, Tool]) -> None:
    assert breaking_changes(_tools(BASE), changed) == []


def test_a_new_variant_of_a_union_passes_and_a_removed_one_does_not() -> None:
    one = _tools(BASE, definitions=EITHER_PEAK)
    spline: Schema = {
        "type": "object",
        "properties": {"kind": {"const": "spline"}, "knots": {"type": "integer"}},
        "required": ["knots"],
    }
    union: list[JsonValue] = [{"$ref": f"#/$defs/{name}"} for name in ("Peak", "Lor", "Spline")]
    model: Schema = {
        "type": "object",
        "properties": {"components": {"type": "array", "items": {"oneOf": union}}},
    }
    two = _tools(BASE, definitions={**EITHER_PEAK, "Model": model, "Spline": spline})
    assert breaking_changes(one, two) == []
    assert any("changed type" in line for line in breaking_changes(two, one))


@pytest.mark.parametrize(
    ("changed", "fragment"),
    [
        ({**BASE, "width": {"type": "number"}}, ""),
        ({**BASE, "source": {"anyOf": [{"type": "string"}, {"type": "null"}]}}, "may now be null"),
    ],
)
def test_an_output_may_narrow_but_not_widen(changed: dict[str, JsonValue], fragment: str) -> None:
    lines = breaking_changes(_tools(BASE), _tools(changed))
    outputs = [line for line in lines if " output " in line and "gone" not in line]
    assert any(fragment in line for line in outputs) is bool(fragment), lines


@pytest.mark.parametrize(
    "holder",
    [
        {"type": "array", "items": {"$ref": "#/$defs/Axis"}},
        {"type": "object", "additionalProperties": {"$ref": "#/$defs/Axis"}},
    ],
    ids=["list", "map"],
)
def test_a_field_titled_like_the_class_it_holds_hides_no_field(
    holder: dict[str, JsonValue],
) -> None:
    def tools(*fields: str) -> dict[str, Tool]:
        inside: dict[str, JsonValue] = {name: {"type": "number"} for name in fields}
        axis: Schema = {"title": "Axis", "type": "object", "properties": inside}
        return _tools(
            {"source": {}, "axis": {"title": "Axis", **holder}}, definitions={"Axis": axis}
        )

    found = breaking_changes(tools("low", "high"), tools("low"))
    assert any("high: removed field" in line for line in found), found


if __name__ == "__main__":
    write_baseline(BASELINE)
    sys.stdout.write(f"wrote {BASELINE}\n")
