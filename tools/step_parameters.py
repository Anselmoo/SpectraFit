"""Keep the parameters of every step readable once projects store them.

A stored step (`StoredStep`), a line of the operation log and the QC state computed from it hold the
parameters of a step as plain JSON, and are read back with the step class of today. The document
schemas do not show those fields, so this module compares them with a baseline of their own,
``schemas/step-parameters.json``: one JSON Schema per step kind, without titles, descriptions,
examples and defaults. A record holds the value of every parameter its step had, so a changed
default does not touch it.

A field that a step gains later is in no earlier record. A kept step still runs with the default of
such a field and keeps its digest (`spectrafit.steps.Step.as_recorded`), so that default must go on
meaning what the step did without the field. The field has to say so, or a later version with
another default could not tell: ``json_schema_extra={"absent-means": <default>}``
(`spectrafit.steps.ABSENT_MEANS`) or an ``exclude_if`` that leaves the default out of the record.
The baseline holds the default of such a field under ``absent-means``. A field without either still
runs, but this check refuses it.

Every step class of the package counts, registered or not. A class that no door offers but a
record names, such as `DecideQc`, stands under ``<kind>:recorded``.

A map, a cut and a reduction hold the parameters of their operation or their reader as text
(`DEFINITIONS`). They are no steps, but the text has to stay readable in the same way, so they
stand under ``<name>:definition`` and follow the same rules.

`tools.check_schemas` runs the comparison. A change is breaking when `spectrafit.schema.classify`
calls it MODEL or REVISION: a field renamed, removed, retyped or narrowed, a new field without a
default, a kind that is gone. So is a new optional field that does not say what its absence means,
another default for one that does, and an earlier field that begins or ceases to say it. A new
optional field that says it or a wider type is none: the record still validates and the step runs.

Not seen is what a JSON Schema and a default do not say: a change that only a validator or a
serializer makes, an ``exclude_if`` that leaves out more values than the default, a default that a
factory makes from other fields, and whether a step with the new default really does what it did
before. What a step calculates is the matter of `NUMERICS_EPOCH`.

Before 2.1.0b1 the baseline is a draft (``frozen`` is false): a breaking change fails until
``--write`` renews the baseline. The first ``--write`` with a package version from 2.1.0b1 on
freezes it, and the check fails until that has happened. From then on ``--write`` refuses a breaking
change, the merge base's baseline is compared too, and any difference from the committed file fails.
The way out for a rename is a row in `RENAMED`, with the function that reads the old name.
"""

import copy
import pkgutil
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Final, override

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError
from pydantic.fields import FieldInfo
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue
from pydantic_core import core_schema, to_jsonable_python

from spectrafit.modules.flat_field import FlatFieldDefinition
from spectrafit.modules.line_straighten import LineShape
from spectrafit.modules.map_reduce import BlockBin, MapReduction
from spectrafit.modules.rixs_map import EnergyTransfer, MapCut, Normalise, PathCut
from spectrafit.reading.detector_map import DetectorReadDefinition
from spectrafit.schema import canonical_json
from spectrafit.schema.classify import classify, undeclared
from spectrafit.steps import ABSENT_MEANS, Step, absence_means, registered_steps

FILE_NAME: Final = "step-parameters.json"
RECORDED: Final = ":recorded"
DEFINITION: Final = ":definition"
_PACKAGE: Final = "spectrafit."
_DROPPED: Final = frozenset({"title", "description", "examples", "default"})
_FIELD_MAPS: Final = frozenset({"properties", "$defs"})
_REINTERPRETS: Final = "x-reinterprets"
_VALUES: Final = frozenset({"enum", "const", ABSENT_MEANS})
_OBJECT: Final = TypeAdapter(dict[str, JsonValue])

type Schema = dict[str, JsonValue]


class Renamed(BaseModel):
    """One rename that stored steps survive, because a function reads the old name.

    Attributes:
        kind (str): The step kind, as the baseline names it.
        old (str): JSON pointer to the field in the baseline schema of the kind, for example
            ``/$defs/LmSettings/properties/tolerance``; empty when the kind itself is renamed.
        new (str): The new name of the field or of the kind.
        reader (str): ``module:function`` that gives a stored record the new name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    old: str
    new: str
    reader: str


RENAMED: Final[tuple[Renamed, ...]] = ()
"""Every rename since 2.1.0b1. A row is never removed: projects with the old name stay."""


class Baseline(BaseModel):
    """The committed parameters of every step kind.

    Attributes:
        frozen (bool): Whether projects may rely on it: true from 2.1.0b1 on.
        steps (dict[str, Schema]): The JSON Schema of the parameters per kind; ``:recorded`` and
            ``:definition`` mark what is no registered step.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    frozen: bool
    steps: dict[str, Schema]

    def file_bytes(self) -> bytes:
        """Give the bytes of the committed file, one line per kind so that a diff names it.

        Returns:
            bytes: Canonical JSON but for the line breaks.
        """
        lines = [
            canonical_json(kind).decode() + ":" + canonical_json(self.steps[kind]).decode()
            for kind in sorted(self.steps)
        ]
        frozen = "true" if self.frozen else "false"
        return f'{{"frozen":{frozen},"steps":{{\n{",\n".join(lines)}\n}}}}\n'.encode()


DEFINITIONS: Final[Mapping[str, type[BaseModel]]] = {
    "flat_field": FlatFieldDefinition,
    "map_bin": BlockBin,
    "map_reduce": MapReduction,
    "read_detector_map": DetectorReadDefinition,
    "rixs_cut": MapCut,
    "rixs_energy_transfer": EnergyTransfer,
    "rixs_normalise": Normalise,
    "rixs_path_cut": PathCut,
    "straighten_line": LineShape,
}
"""The parameters a map, a cut or a reduction holds, by the name of its operation or its reader."""


def _says_default(info: FieldInfo) -> bool:
    """Tell whether a field says that its absence from a record means its default.

    Args:
        info (FieldInfo): The field.

    Returns:
        bool: True for an optional field with a fixed default that `absence_means` confirms.
    """
    if info.is_required() or info.default_factory is not None:
        return False
    return absence_means(info, info.default) is True


class _WithSilence(GenerateJsonSchema):
    """A JSON Schema whose fields say what their absence from a record means."""

    @override
    def model_schema(self, schema: core_schema.ModelSchema) -> JsonSchemaValue:
        """Write the default of each field of a model that says its absence means it.

        A field that names another value than its default gets no key, so it counts as one that
        does not say what its absence means.

        Args:
            schema (core_schema.ModelSchema): The model.

        Returns:
            JsonSchemaValue: Its JSON Schema.
        """
        written = super().model_schema(schema)
        for name, info in schema["cls"].model_fields.items():
            field = written.get("properties", {}).get(name, {})
            field.pop(ABSENT_MEANS, None)
            if _says_default(info):
                field[ABSENT_MEANS] = to_jsonable_python(info.default)
        return written


def _bare(node: JsonValue) -> JsonValue:
    """Drop from a schema what no stored record can notice.

    Args:
        node (JsonValue): A schema or a part of one.

    Returns:
        JsonValue: The part without annotations and defaults; of a tagged union only the name of
            the tag is kept, since the classifier judges the branches themselves.
    """
    if isinstance(node, list):
        return [_bare(item) for item in node]
    if not isinstance(node, dict):
        return node
    kept: Schema = {}
    for key, value in node.items():
        if key in _FIELD_MAPS and isinstance(value, dict):
            kept[key] = {name: _bare(field) for name, field in value.items()}
        elif key == "discriminator" and isinstance(value, dict):
            kept[key] = {"propertyName": value.get("propertyName")}
        elif key in _VALUES:
            kept[key] = value
        elif key not in _DROPPED:
            kept[key] = _bare(value)
    return kept


def parameters_schema(step: type[BaseModel]) -> Schema:
    """Give the schema a stored record of a step is read with.

    Args:
        step (type[BaseModel]): The step class, or the parameters of an operation of `DEFINITIONS`.

    Returns:
        Schema: Its JSON Schema for reading, reduced to what a record can notice.
    """
    written = step.model_json_schema(schema_generator=_WithSilence)
    return _OBJECT.validate_python(_bare(_OBJECT.validate_python(written)))


def _below(step: type[Step]) -> Iterator[type[Step]]:
    for below in step.__subclasses__():
        yield below
        yield from _below(below)


def package_steps() -> dict[str, type[Step]]:
    """List the step classes of the package by the name the baseline gives them.

    Returns:
        dict[str, type[Step]]: The registered steps by kind, and every other class with a kind
            under ``<kind>:recorded``.

    Raises:
        ValueError: If two classes that are not registered have one kind.
    """
    registered = {step.kind: step for step in registered_steps() if _is_own(step)}
    found = dict(registered)
    for step in set(_below(Step)) - set(registered.values()):
        kind = getattr(step, "kind", None)
        if kind is None or not _is_own(step):
            continue
        name = f"{kind}{RECORDED}"
        if name in found:
            message = f"two recorded steps have the kind {kind}"
            raise ValueError(message)
        found[name] = step
    return found


def _is_own(step: type[Step]) -> bool:
    """Tell whether a class is a step of the package as it is loaded now.

    Args:
        step (type[Step]): The class.

    Returns:
        bool: False for a class of another package, and for one left over from an earlier import
            of its module, which now holds another class under that name.
    """
    module = sys.modules.get(step.__module__)
    return step.__module__.startswith(_PACKAGE) and getattr(module, step.__name__, step) is step


def _owner(schema: Schema, pointer: str) -> tuple[Schema, Schema, str] | None:
    """Find the field a pointer names.

    Args:
        schema (Schema): The schema.
        pointer (str): A JSON pointer that ends in ``/properties/<field>``.

    Returns:
        tuple[Schema, Schema, str] | None: The object that has the ``properties``, these
            ``properties`` and the field's name, all parts of ``schema`` itself; None if there is
            no such field.
    """
    above, _, last = pointer.rpartition("/properties/")
    node: JsonValue = schema
    for part in above.split("/")[1:]:
        node = node.get(_unescaped(part)) if isinstance(node, dict) else None
    fields = node.get("properties") if isinstance(node, dict) else None
    if not isinstance(node, dict) or not isinstance(fields, dict) or _unescaped(last) not in fields:
        return None
    return node, fields, _unescaped(last)


def _unescaped(part: str) -> str:
    return part.replace("~1", "/").replace("~0", "~")


def _with_field_renamed(schema: Schema, row: Renamed) -> Schema:
    """Give an earlier schema the new name of one field.

    A tagged union whose tag was that field, and whose branches all have the new name only, gets
    the new tag.

    Args:
        schema (Schema): The earlier schema; not changed.
        row (Renamed): The rename.

    Returns:
        Schema: The schema with the new name; the same schema if it does not have the old one.
    """
    changed = copy.deepcopy(schema)
    found = _owner(changed, row.old)
    if found is None:
        return schema
    owner, fields, name = found
    fields[row.new] = fields.pop(name)
    required = owner.get("required")
    if isinstance(required, list):
        required[:] = [row.new if item == name else item for item in required]
    _retag(changed, changed.get("$defs"), name, row.new)
    return changed


def _retag(node: JsonValue, defs: JsonValue, old: str, new: str) -> None:
    """Rename the tag of each union below a node whose branches no longer have the old tag.

    Args:
        node (JsonValue): A schema or a part of one; changed in place.
        defs (JsonValue): The definitions its branches refer to.
        old (str): The old tag.
        new (str): The new tag.
    """
    if isinstance(node, list):
        for item in node:
            _retag(item, defs, old, new)
    if not isinstance(node, dict):
        return
    for value in node.values():
        _retag(value, defs, old, new)
    branches = node.get("oneOf")
    if node.get("discriminator") == {"propertyName": old} and isinstance(branches, list):
        fields = [_fields(branch, defs) for branch in branches]
        if all(new in names and old not in names for names in fields):
            node["discriminator"] = {"propertyName": new}


def _fields(branch: JsonValue, defs: JsonValue) -> frozenset[str]:
    if isinstance(branch, dict) and isinstance(defs, dict):
        named = defs.get(str(branch.get("$ref", "")).removeprefix("#/$defs/"), branch)
        properties = named.get("properties") if isinstance(named, dict) else None
        if isinstance(properties, dict):
            return frozenset(properties)
    return frozenset()


def _translated(earlier: Mapping[str, Schema], renamed: tuple[Renamed, ...]) -> dict[str, Schema]:
    """Apply every row of the rename table to an earlier baseline, in table order.

    Args:
        earlier (Mapping[str, Schema]): The earlier schemas.
        renamed (tuple[Renamed, ...]): The table; a row whose old name is not there does nothing.

    Returns:
        dict[str, Schema]: The schemas under the new names.
    """
    steps = dict(earlier)
    for row in renamed:
        if row.kind not in steps:
            continue
        if row.old:
            steps[row.kind] = _with_field_renamed(steps[row.kind], row)
        else:
            steps[row.new] = steps.pop(row.kind)
    return steps


def _declared(node: JsonValue) -> JsonValue:
    """Mark the fields that say what their absence means with the key `undeclared` looks for.

    Args:
        node (JsonValue): A schema or a part of one; not changed.

    Returns:
        JsonValue: The part, with an empty ``x-reinterprets`` on each such field and on no
            other place.
    """
    if isinstance(node, list):
        return [_declared(item) for item in node]
    if not isinstance(node, dict):
        return node
    kept = {
        key: value if key in _VALUES else _declared(value)
        for key, value in node.items()
        if key != _REINTERPRETS
    }
    return {**kept, _REINTERPRETS: []} if ABSENT_MEANS in node else kept


def _unsaid(earlier: Schema, now: Schema) -> frozenset[str]:
    """Name the fields a step gained that do not say what their absence from a record means.

    Args:
        earlier (Schema): The baseline of the kind.
        now (Schema): The schema of today's code.

    Returns:
        frozenset[str]: The JSON pointers `classify` gives them.
    """
    declared = _OBJECT.validate_python(_declared(now))
    return frozenset(fault.pointer for fault in undeclared(earlier, declared))


def breaking_changes(
    earlier: Mapping[str, Schema],
    now: Mapping[str, Schema],
    renamed: tuple[Renamed, ...] = RENAMED,
) -> tuple[str, ...]:
    """Name every change that stops a stored step from being read or from running again.

    Args:
        earlier (Mapping[str, Schema]): The baseline.
        now (Mapping[str, Schema]): The schemas of today's code.
        renamed (tuple[Renamed, ...]): The renames that have a reader.

    Returns:
        tuple[str, ...]: One text per change, ``<kind> <pointer>: <reason>``.
    """
    found: list[str] = []
    for kind, schema in sorted(_translated(earlier, renamed).items()):
        if kind not in now:
            found.append(f"{kind}: the step kind is gone")
            continue
        unsaid = _unsaid(schema, now[kind])
        for change in classify(schema, now[kind]):
            text = f"{kind} {change.pointer or '/'}: {change.reason}"
            if change.kind in {"MODEL", "REVISION"}:
                found.append(text)
            elif change.pointer in unsaid:
                found.append(f"{text} that does not say what its absence means")
    return tuple(found)


def _read(path: Path) -> Baseline | str | None:
    """Read a baseline.

    Args:
        path (Path): The file.

    Returns:
        Baseline | str | None: The baseline, why it cannot be read, or None if there is none.
    """
    try:
        return Baseline.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return None
    except OSError:
        return "cannot be read"
    except ValidationError:
        return "is no baseline of step parameters"


def _without_reader(renamed: tuple[Renamed, ...]) -> Iterator[str]:
    for row in renamed:
        try:
            pkgutil.resolve_name(row.reader)
        except (ImportError, AttributeError, ValueError):
            yield f"{row.kind} {row.old or '/'}: the reader {row.reader} does not exist"


def current_baseline(*, frozen: bool) -> Baseline:
    """Give the baseline of today's code.

    Args:
        frozen (bool): Whether the package version has reached 2.1.0b1.

    Returns:
        Baseline: The parameters of every step class of the package, and of every operation of
            `DEFINITIONS` under ``<name>:definition``.
    """
    steps = {name: parameters_schema(step) for name, step in package_steps().items()}
    steps |= {f"{name}{DEFINITION}": parameters_schema(m) for name, m in DEFINITIONS.items()}
    return Baseline(frozen=frozen, steps=steps)


def _refusals(
    read: Baseline | str | None, name: str, now: Baseline, renamed: tuple[Renamed, ...]
) -> tuple[str, ...]:
    """Say what forbids today's parameters, whether they are only checked or written.

    Args:
        read (Baseline | str | None): An earlier baseline as `_read` gives it.
        name (str): What the file is called in a message.
        now (Baseline): The baseline of today's code.
        renamed (tuple[Renamed, ...]): The renames that have a reader.

    Returns:
        tuple[str, ...]: One line per breaking change of a frozen baseline, or why the file cannot
            be read; empty for a draft and for no file.
    """
    if isinstance(read, str):
        return (f"{name} {read}",)
    if read is None or not read.frozen:
        return ()
    return tuple(
        f"{text}; a stored step no longer reads or runs again: keep the field and its default, "
        "give a new one its default under absent-means, or give a rename its row in RENAMED"
        for text in breaking_changes(read.steps, now.steps, renamed)
    )


def check_step_parameters(
    directory: Path,
    now: Baseline,
    *,
    write: bool,
    base: Path | None = None,
    renamed: tuple[Renamed, ...] = RENAMED,
) -> tuple[str, ...]:
    """Compare the parameters of every step with the committed baseline, or renew it.

    Args:
        directory (Path): The folder of the committed file.
        now (Baseline): The baseline of today's code (`current_baseline`).
        write (bool): Renew the file, unless a frozen baseline forbids the change. A frozen file
            stays frozen.
        base (Path | None): The folder with the merge base's file; it counts once it is frozen.
        renamed (tuple[Renamed, ...]): The renames that have a reader.

    Returns:
        tuple[str, ...]: One line per finding; empty when the check passes.
    """
    path = directory / FILE_NAME
    committed, merged = _read(path), None if base is None else _read(base / FILE_NAME)
    refused = (
        *_without_reader(renamed),
        *_refusals(committed, FILE_NAME, now, renamed),
        *_refusals(merged, f"the base's {FILE_NAME}", now, renamed),
    )
    if refused:
        return refused
    if isinstance(committed, Baseline) and committed.frozen:
        now = now.model_copy(update={"frozen": True})
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(now.file_bytes())
        return ()
    return _outdated(committed if isinstance(committed, Baseline) else None, now, renamed)


def _outdated(
    committed: Baseline | None, now: Baseline, renamed: tuple[Renamed, ...]
) -> tuple[str, ...]:
    """Say why a baseline that forbids nothing has to be renewed.

    Args:
        committed (Baseline | None): The committed baseline; None if there is none.
        now (Baseline): The baseline of today's code.
        renamed (tuple[Renamed, ...]): The renames that have a reader.

    Returns:
        tuple[str, ...]: One line for a missing file or, once frozen, for any difference; before
            that one line per breaking change.
    """
    renew = "run `uv run poe schema-write`"
    if committed is None:
        return (f"{FILE_NAME}: no committed baseline of the step parameters; {renew}",)
    if now.frozen:
        return () if committed == now else (f"{FILE_NAME}: out of date; {renew}",)
    lost = breaking_changes(committed.steps, now.steps, renamed)
    return tuple(f"{text}; before 2.1.0b1 {renew}" for text in lost)
