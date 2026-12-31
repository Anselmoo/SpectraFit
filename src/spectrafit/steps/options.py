"""How a step field is written as a command-line option: its flag and its text form.

The CLI door builds its options from these rules and the session export writes its commands with
them, so a written command is always one the CLI reads back as the same field value.
"""

from collections.abc import Mapping
from typing import Final, Literal

from pydantic import JsonValue, TypeAdapter

from spectrafit.steps import Step

type OptionKind = Literal["text", "json"]
"""How an option's value becomes the field value: as a string, or parsed as JSON."""

_REF_PREFIX: Final = "#/$defs/"
_SCHEMA: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])


MAX_TEXT_BYTES: Final = 100_000
"""Most UTF-8 bytes of a text option a written command carries: one argument of a process is
limited to 128 KiB on Linux, and a text, unlike JSON, has no ``@file`` form."""


def option_flag(field: str) -> str:
    """Return the option of a step field.

    Args:
        field (str): The field name.

    Returns:
        str: ``--`` and the field name with dashes for underscores.

    Examples:
        >>> option_flag("mask_policy")
        '--mask-policy'
    """
    return "--" + field.replace("_", "-")


def command_name(kind: str) -> str:
    """Return the command of a step kind inside its unit group.

    Args:
        kind (str): The step kind.

    Returns:
        str: The kind with dashes for underscores.

    Examples:
        >>> command_name("recipe_show")
        'recipe-show'
    """
    return kind.replace("_", "-")


def kind_of_schema(schema: JsonValue, definitions: JsonValue) -> OptionKind:
    """Return the option kind of a field from its JSON Schema.

    A local reference ``#/$defs/<name>`` (a type alias or a nested model) is followed into the
    model's definitions first, so an alias of a constrained string is still text.

    Args:
        schema (JsonValue): The field's property schema.
        definitions (JsonValue): The model schema's ``$defs``.

    Returns:
        OptionKind: ``text`` when the schema is exactly a string type, else ``json``.
    """
    seen: set[str] = set()
    while isinstance(schema, dict):
        reference = schema.get("$ref")
        if not (isinstance(reference, str) and reference.startswith(_REF_PREFIX)):
            break
        name = reference.removeprefix(_REF_PREFIX)
        if name in seen or not isinstance(definitions, dict):
            break
        seen.add(name)
        schema = definitions.get(name)
    if isinstance(schema, dict) and schema.get("type") == "string":
        return "text"
    return "json"


def option_kinds(step_cls: type[Step]) -> Mapping[str, OptionKind]:
    """Give the option kind of every field of a step class.

    Args:
        step_cls (type[Step]): The step class.

    Returns:
        Mapping[str, OptionKind]: The kind by field name, in field order.
    """
    schema = _SCHEMA.validate_python(step_cls.model_json_schema())
    properties = schema.get("properties")
    definitions = schema.get("$defs")
    return {
        name: kind_of_schema(
            properties.get(name) if isinstance(properties, dict) else None, definitions
        )
        for name in step_cls.model_fields
    }


def argument_problem(step: Step) -> str | None:
    """Say why a step cannot be written as one command line, if it cannot.

    Args:
        step (Step): The step.

    Returns:
        str | None: The problem, naming the field: a text over `MAX_TEXT_BYTES` or with a NUL
            character, which no process argument holds; None if every field can be written.
    """
    for name, kind in option_kinds(type(step)).items():
        value = getattr(step, name)
        if kind != "text" or not isinstance(value, str):
            continue
        size = len(value.encode("utf-8", "surrogatepass"))
        if size > MAX_TEXT_BYTES:
            return f"the text {name} is {size} bytes; a command carries at most {MAX_TEXT_BYTES}"
        if "\0" in value:
            return f"the text {name} holds a NUL character, which no command carries"
    return None
