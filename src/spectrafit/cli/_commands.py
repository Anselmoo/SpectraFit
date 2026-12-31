"""The command table of the CLI door: one entry per step, plain data, free of Typer.

`command_entry` turns a step class into its entry; `tools/gen_doors.py` writes the entries of
the in-tree registry into `spectrafit/cli/_manifest.py`, so `sf --help` builds its commands
without importing a unit module. Every option is one field of the step model: a
field whose JSON Schema is a string takes the text as given, every other field takes JSON, or
``@file`` for JSON read from a file. An option that takes a stored signal takes its name or its id.
"""

import json
import typing
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pydantic import BaseModel, ConfigDict
from pydantic.fields import FieldInfo

from spectrafit.steps import Step, Unit
from spectrafit.steps.extras import Extra
from spectrafit.steps.options import OptionKind, command_name, option_flag, option_kinds

JSON_OUTPUT_FLAG: Final = "--json"
"""The flag that prints the step's output model as JSON; no step field may claim it."""

PROJECT_FLAG: Final = "--project"
"""The flag that binds a project folder; a door collaborator, not a field."""

DRY_RUN_FLAG: Final = "--dry-run"
"""The flag that runs a writing command as a dry run; not a field."""

YES_FLAG: Final = "--yes"
"""The flag that approves a commit ahead, off a terminal too; not a field."""

NO_START_CHECK_FLAG: Final = "--no-start-check"
"""The flag that leaves out the repeats of a single fit from other start values; not a field."""

DOOR_FLAGS: Final = frozenset(
    {JSON_OUTPUT_FLAG, PROJECT_FLAG, DRY_RUN_FLAG, YES_FLAG, NO_START_CHECK_FLAG}
)
"""The door's own options; no step field may claim one."""

FILE_PREFIX: Final = "@"
"""A JSON option value that starts with it names a file holding the JSON."""

RESULT_FIELDS: Final = frozenset(
    {
        ("audit_consistency", "runs"),
        ("build_report", "target"),
        ("close_report", "target"),
        ("commit", "target"),
        ("export_longhand", "target"),
        ("fit", "seeded_from"),
        ("recipe_export", "target"),
        ("recipe_show", "target"),
        ("replay", "replaces"),
        ("replay", "target"),
        ("select_claim", "runs"),
    }
)
"""Step kind and field of each content id that is a result or a run and no signal; it has no name.

Every other field that holds a content id takes the name of a signal too, also one of a new step."""

MAX_OPTION_FILE_BYTES: Final = 64 * 1024 * 1024
"""The largest ``@file`` the CLI reads: the table cap of the read unit (`MAX_TABLE_BYTES`),
written out so that `sf --help` imports no unit module; a test keeps the two equal."""

_READ_OPTIONS: Final = (
    '{"axis_unit": "eV", "value_unit": "counts", "table": {"delimiter": ",", "header_rows": 1}}'
)
_WINDOW: Final = (
    '[{"method": "ranges", "ranges": [{"lo": 700.0, "hi": 716.0}], "where": "outside"}]'
)
_ONE_PEAK: Final = (
    '{"components": [{"kind": "linear", "id": "bg", "slope": {"value": 0.0}, '
    '"intercept": {"value": 250.0}}, {"kind": "gaussian", "id": "peak", "amplitude": '
    '{"value": 1500.0}, "center": {"value": 707.0}, "sigma": {"value": 0.8}}]}'
)

OPTION_EXAMPLES: Final[Mapping[tuple[str, str], str]] = MappingProxyType(
    {
        ("fit", "model"): _ONE_PEAK,
        ("joint", "model"): _ONE_PEAK,
        ("mask", "methods"): _WINDOW,
        ("read", "options"): _READ_OPTIONS,
    }
)
"""A JSON value that works, by step kind and field; the help of the option shows it.

JSON takes a line break wherever these have a blank, so an example the help wraps can be copied."""

COMMAND_ALIASES: Final[Mapping[str, Mapping[str, str] | str | None]] = MappingProxyType(
    {
        "recipe": MappingProxyType({"show": "recipe_show", "export": "recipe_export"}),
        "claim": MappingProxyType(
            {"new": "new_claim", "select": "select_claim", "list": "list_claims"}
        ),
        "verify": "verify",
        "watch": None,
        "worker": None,
        "mcp": None,
        "config": None,
    }
)
"""Every command word outside the unit groups, all of them in this one table.

A word that maps to a table is the group ``sf <word> <name>`` whose names run the steps of those
kinds, built from the same entry as ``sf <unit> <kind>``. A word that maps to a kind is the bare
command ``sf <word>``: ``sf verify`` is ``sf report verify``. A word that maps
to None runs no step: the CLI door has its own command for it. ``sf --help`` lists every word
beside the eight unit groups."""


class OptionEntry(BaseModel):
    """One option of a command: one field of the step model.

    Attributes:
        field (str): The field name.
        flag (str): The option, ``--`` and the field name with dashes for underscores.
        kind (OptionKind): ``text`` for a field whose schema is a string, else ``json``.
        required (bool): True for a field without default.
        names_signal (bool): True for a field that takes the id of a stored signal
            (`holds_id`, without `RESULT_FIELDS`): the command line takes its name there too.
        default (str): The value the step takes when the option is left out, as one would write it
            on the command line; empty for a required field and for a default that is nothing: none,
            an empty list or an empty text.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    field: str
    flag: str
    kind: OptionKind
    required: bool
    names_signal: bool = False
    default: str = ""


class CommandEntry(BaseModel):
    """One command: `sf <unit> <command>` for one registered step.

    Attributes:
        unit (Unit): The step's unit; the command group.
        kind (str): The step's kind.
        command (str): The command name, the kind with dashes for underscores.
        summary (str): The step's summary, the command's help.
        module (str): The module that defines the step class.
        class_name (str): The step class's name in that module.
        options (tuple[OptionEntry, ...]): One option per field, in field order.
        view_only (bool): The step's effect: True for a view, which writes nothing; False for
            an operation, which the CLI runs as a dry run until a project is bound.
        requires_extra (Extra | None): The optional extra the step needs, or None; `sf --help`
            keeps the command listed and marks it with the extra.
        repeats_starts (bool): Whether the command repeats the fit it shows from other start
            values; it then has the option `NO_START_CHECK_FLAG`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    unit: Unit
    kind: str
    command: str
    summary: str
    module: str
    class_name: str
    options: tuple[OptionEntry, ...]
    view_only: bool
    requires_extra: Extra | None = None
    repeats_starts: bool = False


def holds_id(annotation: object) -> bool:
    """Tell whether a type holds the content id of a stored document, alone or in a list.

    Args:
        annotation (object): The type of a step field.

    Returns:
        bool: True for ``ContentHash`` and ``SourceRef``, a tuple of them, and either or None.
    """
    from spectrafit.project.hashing import ContentHash, SourceRef  # noqa: PLC0415 -- `sf --help` imports no unit

    if annotation is ContentHash or annotation is SourceRef:
        return True
    return any(holds_id(part) for part in typing.get_args(annotation))


def _default_text(field: FieldInfo, kind: OptionKind) -> str:
    """Write the default of a step field the way the command line takes it.

    Args:
        field (FieldInfo): The field.
        kind (OptionKind): How its option is written.

    Returns:
        str: A text as it is, any other value as JSON; empty for a required field, none, an empty
            list and an empty text.
    """
    from pydantic_core import to_jsonable_python  # noqa: PLC0415 -- only a step without a line in the table needs it

    if field.is_required():
        return ""
    value = to_jsonable_python(field.get_default(call_default_factory=True))
    if value is None or value in ("", []):
        return ""
    return value if kind == "text" and isinstance(value, str) else json.dumps(value)


def command_entry(step_cls: type[Step]) -> CommandEntry:
    """Describe the command of one step class.

    Args:
        step_cls (type[Step]): The step class.

    Returns:
        CommandEntry: Its command, with one option per field of the model.

    Raises:
        ValueError: A field's option would be one of `DOOR_FLAGS`, such as ``--json``.
    """
    kinds = option_kinds(step_cls)
    options: list[OptionEntry] = []
    for name, field in step_cls.model_fields.items():
        flag = option_flag(name)
        if flag in DOOR_FLAGS:
            message = f"the field {name!r} of {step_cls.kind} would be the door option {flag}"
            raise ValueError(message)
        options.append(
            OptionEntry(
                field=name,
                flag=flag,
                kind=kinds[name],
                required=field.is_required(),
                names_signal=(step_cls.kind, name) not in RESULT_FIELDS
                and holds_id(field.annotation),
                default=_default_text(field, kinds[name]),
            )
        )
    return CommandEntry(
        unit=step_cls.unit,
        kind=step_cls.kind,
        command=command_name(step_cls.kind),
        summary=step_cls.summary,
        module=step_cls.__module__,
        class_name=step_cls.__qualname__,
        options=tuple(options),
        view_only=step_cls.view_only,
        requires_extra=step_cls.requires_extra,
        repeats_starts=step_cls.repeats_starts,
    )
