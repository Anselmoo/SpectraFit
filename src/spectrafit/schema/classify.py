"""Classify the change between two JSON Schemas of one document type.

A change is named by the SchemaVer component it needs, judged by what it does to documents
already stored:

| Change | Kind |
|---|---|
| only ``title``, ``description``, ``examples`` or an ``x-`` key other than
  ``x-reinterprets`` differ | NONE |
| property removed; required property added; property became required; ``type`` changed or
  narrowed; ``enum``/``const`` added or a value removed; ``default`` changed, added or
  removed; ``additionalProperties`` changed; ``items`` added; union branch removed or a
  union added or removed; any keyword this module does not know | MODEL |
| bound tightened or added (``minimum``/``exclusiveMinimum``/``minLength``/``minItems`` up,
  their ``max`` partners down); ``pattern`` or ``format`` added or changed; ``uniqueItems``
  set; a property added, or marked later, whose ``x-reinterprets`` names a property the old
  schema had | REVISION |
| optional property added; property became optional; ``type`` widened (``integer`` →
  ``number`` too); ``enum`` value added; ``enum``/``const``/``type``/``items`` removed;
  union branch added, and its tag in the ``discriminator``; bound, ``pattern``, ``format`` or
  ``uniqueItems`` loosened | ADDITION |

References into ``$defs`` are expanded on both sides, so a changed definition is reported at
the property that uses it. A reference that cannot be expanded (external, unknown, or
already being expanded on this path) is compared as text. An unchanged keyword whose
subschemas are not expanded (``allOf``, ``not``, ``propertyNames`` and the rest) is MODEL
when a definition it refers to changed, judged by these rules, so a reworded docstring stays
NONE. ``enum`` values are compared as JSON: ``"1"`` is not ``1``. A ``const`` replaced by
an ``enum`` (one ``Literal`` value widened to several) is judged as an ``enum`` whose old
values were the ``const``: an ADDITION where the new values hold it, MODEL where they drop
it. Union branches are first matched to an unchanged partner, the rest by position; a
mismatch is over-reported, never missed.
A newly added property is not looked into: everything in it is new, except the
``x-reinterprets`` on it and below it. That key lists the properties whose stored values the
property qualifies (a mask that makes values partly invalid): an older reader would drop the new
property and misread them as valid, so naming a property the old schema had is a REVISION,
not an ADDITION. Naming only new properties changes nothing for old readers; removing the
marker or a name is not a change.

The names are JSON pointers (RFC 6901) into the schema of the document, to a property at any
level: ``/properties/body/properties/values`` or ``/$defs/ParameterValue/properties/sigma``.
A name without a leading ``/`` names a sibling; it is still read, so that a schema stored with it
compares equal to one with the pointer. A pointer into a definition the old schema did not have
counts as a property it had: the definition may be an old one renamed, and a mismatch is
over-reported, never missed.

`classify` labels; `undeclared` and `marker_faults` refuse. The first names every added property
without the key (an empty list says that it re-reads nothing), the second every key that is no
list of pointers or points to no property. A property inside a wholly new object is covered by the
declaration of the property that holds the object. An added property behind a keyword whose
subschemas are not expanded is reported as the MODEL change of that keyword only.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Final

from pydantic import BaseModel, ConfigDict, JsonValue

from spectrafit.schema.canonical import canonical_json
from spectrafit.schema.version import CHANGE_ORDER, ChangeKind

type _Object = dict[str, JsonValue]
#: The old and new schema as a whole, and the definitions being expanded on each side.
type _Scope = tuple[tuple[_Object, _Object], tuple[frozenset[str], frozenset[str]]]

_ANNOTATIONS: Final = frozenset({"title", "description", "examples", "$defs"})
_STRUCTURE: Final = frozenset({"properties", "required"})
_LOWER_BOUNDS: Final = frozenset(
    {"minimum", "exclusiveMinimum", "minLength", "minItems", "minProperties"}
)
_UPPER_BOUNDS: Final = frozenset(
    {"maximum", "exclusiveMaximum", "maxLength", "maxItems", "maxProperties"}
)
_RESTRICTIONS: Final = frozenset({"pattern", "format"})
_UNIONS: Final = frozenset({"anyOf", "oneOf"})
_SUBSCHEMAS: Final = frozenset({"items", "additionalProperties", "prefixItems"}) | _UNIONS
_REF_PREFIX: Final = "#/$defs/"
_REINTERPRETS: Final = "x-reinterprets"
_SCHEMA_MAPS: Final = frozenset({"properties", "patternProperties", "dependentSchemas", "$defs"})
_SCHEMA_LISTS: Final = frozenset({"anyOf", "oneOf", "allOf", "prefixItems"})
_SCHEMA_VALUES: Final = frozenset(
    {"items", "additionalProperties", "propertyNames", "contains", "not", "if", "then", "else"}
)
_REQUIRED_ADDED: Final = "required property added"
_OPTIONAL_ADDED: Final = "optional property added"
_REREADING_ADDED: Final = "added property changes how existing fields are read"
#: How the reason of every change `_added` reports begins; no other change begins so.
_ADDED_REASONS: Final = (_REQUIRED_ADDED, _OPTIONAL_ADDED, _REREADING_ADDED)


class SchemaChange(BaseModel):
    """One difference between an old and a new schema, with the SchemaVer kind it needs.

    Attributes:
        pointer (str): JSON pointer (RFC 6901) to the changed place, ``""`` for the root;
            references are expanded, so it follows properties, not ``$defs``.
        kind (ChangeKind): The SchemaVer component the change needs.
        reason (str): What changed, in a few words.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pointer: str
    kind: ChangeKind
    reason: str


class DeclarationFault(BaseModel):
    """A property whose ``x-reinterprets`` is missing or cannot be right.

    Attributes:
        pointer (str): JSON pointer to the property, or to the schema that carries the key.
        problem (str): What is wrong, in a few words.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pointer: str
    problem: str


def classify(
    old: Mapping[str, JsonValue], new: Mapping[str, JsonValue]
) -> tuple[SchemaChange, ...]:
    """List every difference from ``old`` to ``new`` that a stored document could notice.

    Args:
        old (Mapping[str, JsonValue]): The committed schema.
        new (Mapping[str, JsonValue]): The schema the code generates now.

    Returns:
        tuple[SchemaChange, ...]: The changes in schema order; empty when only annotations
            differ.
    """
    old_root, new_root = dict(old), dict(new)
    scope: _Scope = ((old_root, new_root), (frozenset(), frozenset()))
    return tuple(_compare(old_root, new_root, "", scope))


def undeclared(
    old: Mapping[str, JsonValue], new: Mapping[str, JsonValue]
) -> tuple[DeclarationFault, ...]:
    """List the properties added from ``old`` to ``new`` that carry no ``x-reinterprets``.

    The rule holds for a required property too, whose MODEL change an older reader refuses
    anyway: there is no exception. It also holds for a property whose inner fields name
    fields of ``old``: their declaration makes the change a REVISION but is not its own.

    Args:
        old (Mapping[str, JsonValue]): The earlier schema.
        new (Mapping[str, JsonValue]): The schema the code generates now.

    Returns:
        tuple[DeclarationFault, ...]: One fault per property, in schema order.
    """
    root = dict(new)
    problem = f"added without {_REINTERPRETS}; an empty list says that it re-reads no field"
    return tuple(
        DeclarationFault(pointer=change.pointer, problem=problem)
        for change in classify(old, new)
        if change.reason.startswith(_ADDED_REASONS) and not _declares(root, change.pointer)
    )


def marker_faults(schema: Mapping[str, JsonValue]) -> tuple[DeclarationFault, ...]:
    """List the ``x-reinterprets`` keys of a schema that name no field.

    Args:
        schema (Mapping[str, JsonValue]): The schema of a document, with its ``$defs``.

    Returns:
        tuple[DeclarationFault, ...]: One fault per key that is no list of strings and per
            name that is no JSON pointer to a property of this schema, sorted by pointer.
    """
    root = dict(schema)
    faults: list[DeclarationFault] = []
    stack: list[tuple[str, _Object]] = [("", root)]
    while stack:
        pointer, node = stack.pop()
        stack.extend((f"{pointer}/{tail}", child) for tail, child in _children(node))
        if _REINTERPRETS in node:
            faults += (
                DeclarationFault(pointer=pointer, problem=problem)
                for problem in _marker_problems(root, node[_REINTERPRETS])
            )
    return tuple(sorted(faults, key=lambda fault: (fault.pointer, fault.problem)))


def required_kind(changes: Iterable[SchemaChange]) -> ChangeKind:
    """Return the most breaking kind among ``changes``.

    Args:
        changes (Iterable[SchemaChange]): Changes from `classify`.

    Returns:
        ChangeKind: The largest kind by `CHANGE_ORDER`, or NONE when there is none.
    """
    kinds = [change.kind for change in changes]
    return max(kinds, key=CHANGE_ORDER.index) if kinds else "NONE"


def _marker_problems(root: _Object, marker: JsonValue) -> list[str]:
    """Say what is wrong with one ``x-reinterprets`` value.

    Args:
        root (_Object): The whole schema its pointers lead into.
        marker (JsonValue): The value of the key.

    Returns:
        list[str]: One text per problem; empty if every name points to a property.
    """
    if not isinstance(marker, list) or not all(isinstance(name, str) for name in marker):
        return [f"{_REINTERPRETS} is not a list of JSON pointers"]
    return [
        f"{_REINTERPRETS} names no field: {_text(name)}"
        for name in marker
        if isinstance(name, str) and _field_at(root, name) is None
    ]


def _declares(root: _Object, pointer: str) -> bool:
    """Tell whether the property at a classifier pointer carries ``x-reinterprets``.

    Args:
        root (_Object): The whole new schema.
        pointer (str): The pointer of a property `classify` calls added.

    Returns:
        bool: True if the key is on the property or on the definition it refers to.
    """
    field = _field_at(root, pointer)
    if field is None:
        return False
    properties, name = field
    node = properties[name]
    resolved = _resolve(node, _defs(root), frozenset()) if isinstance(node, dict) else None
    return resolved is not None and _REINTERPRETS in resolved[0]


def _children(node: _Object) -> Iterator[tuple[str, _Object]]:
    """Give the schemas directly inside a schema, references not followed.

    Only keywords that hold schemas are entered, so a ``default`` or ``const`` that looks like a
    schema is not taken for one.

    Args:
        node (_Object): A schema.

    Yields:
        tuple[str, _Object]: The pointer from ``node`` to the inner schema, without its leading
            ``/``, and the inner schema.
    """
    for key, value in node.items():
        if key in _SCHEMA_VALUES and isinstance(value, dict):
            yield key, value
        elif key in _SCHEMA_MAPS and isinstance(value, dict):
            named = ((_escape(name), child) for name, child in value.items())
            yield from ((f"{key}/{name}", c) for name, c in named if isinstance(c, dict))
        elif key in _SCHEMA_LISTS and isinstance(value, list):
            yield from ((f"{key}/{i}", c) for i, c in enumerate(value) if isinstance(c, dict))


def _field_at(root: _Object, pointer: str) -> tuple[_Object, str] | None:
    """Find the property a JSON pointer into a schema leads to, following references.

    Args:
        root (_Object): The whole schema.
        pointer (str): The pointer, e.g. ``/properties/body/properties/values``.

    Returns:
        tuple[_Object, str] | None: The ``properties`` map that holds the property, the very
            object of the schema, and the name of the property in it; None if the pointer
            leads to nothing or to something that is no property.
    """
    head, *tokens = pointer.split("/")
    if head or not tokens:
        return None
    node, found = root, None
    while tokens:
        resolved = _resolve(node, _defs(root), frozenset())
        if resolved is None:
            return None
        inner = dict(_children(resolved[0]))
        size = 1 if tokens[0] in _SCHEMA_VALUES else 2
        step = "/".join(tokens[:size])
        if step not in inner:
            return None
        found = None
        if tokens[0] == "properties":
            name = tokens[1].replace("~1", "/").replace("~0", "~")
            found = (_object(resolved[0]["properties"]), name)
        node, tokens = inner[step], tokens[size:]
    return found


def _defs(schema: Mapping[str, JsonValue]) -> _Object:
    defs = schema.get("$defs")
    return defs if isinstance(defs, dict) else {}


def _escape(name: str) -> str:
    return name.replace("~", "~0").replace("/", "~1")


def _text(value: JsonValue) -> str:
    return value if isinstance(value, str) else canonical_json(value).decode()


def _same(old: JsonValue, new: JsonValue) -> bool:
    # JSON equality: true is not 1 (Python says it is), 1 and 1.0 are the same number
    return canonical_json(old) == canonical_json(new)


def _change(pointer: str, kind: ChangeKind, reason: str) -> list[SchemaChange]:
    return [SchemaChange(pointer=pointer, kind=kind, reason=reason)]


def _resolve(
    node: _Object, defs: _Object, seen: frozenset[str]
) -> tuple[_Object, frozenset[str]] | None:
    while "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith(_REF_PREFIX):
            return None
        name = ref.removeprefix(_REF_PREFIX)
        target = defs.get(name)
        if name in seen or not isinstance(target, dict):
            return None
        merged: _Object = dict(target)
        merged.update((key, value) for key, value in node.items() if key != "$ref")
        node, seen = merged, seen | {name}
    return node, seen


def _compare(old: JsonValue, new: JsonValue, pointer: str, scope: _Scope) -> list[SchemaChange]:
    if not isinstance(old, dict) or not isinstance(new, dict):
        return [] if _same(old, new) else _change(pointer, "MODEL", "schema replaced")
    roots, (old_seen, new_seen) = scope
    old_side = _resolve(old, _defs(roots[0]), old_seen)
    new_side = _resolve(new, _defs(roots[1]), new_seen)
    if old_side is None or new_side is None:
        return [] if _same(old, new) else _change(pointer, "MODEL", "reference changed")
    (old_node, old_seen), (new_node, new_seen) = old_side, new_side
    inner: _Scope = (roots, (old_seen, new_seen))
    changes = _properties(old_node, new_node, pointer, inner)
    keys = (old_node.keys() | new_node.keys()) - _ANNOTATIONS - _STRUCTURE
    for key in sorted(keys):
        if not key.startswith("x-"):
            changes += _keyword(key, old_node, new_node, pointer, inner)
    return changes


def _properties(old: _Object, new: _Object, pointer: str, scope: _Scope) -> list[SchemaChange]:
    old_props, new_props = _object(old.get("properties")), _object(new.get("properties"))
    old_req, new_req = _names(old.get("required")), _names(new.get("required"))
    changes: list[SchemaChange] = []
    for name in sorted(old_props.keys() | new_props.keys()):
        here = f"{pointer}/properties/{_escape(name)}"
        if name not in new_props:
            changes += _change(here, "MODEL", "property removed")
        elif name not in old_props:
            siblings = (old_props, new_props)
            changes += _added(here, new_props[name], siblings, scope, required=name in new_req)
        else:
            if name in new_req and name not in old_req:
                changes += _change(here, "MODEL", "property became required")
            elif name in old_req and name not in new_req:
                changes += _change(here, "ADDITION", "property became optional")
            changes += _marker_added(here, name, (old_props, new_props), scope)
            changes += _compare(old_props[name], new_props[name], here, scope)
    old_bare, new_bare = old_req - old_props.keys(), new_req - new_props.keys()
    for name in sorted(new_bare - old_bare):
        changes += _change(f"{pointer}/required", "MODEL", f"required without a property: {name}")
    for name in sorted(old_bare - new_bare):
        changes += _change(f"{pointer}/required", "ADDITION", f"no longer required: {name}")
    return changes


def _added(
    here: str,
    new: JsonValue,
    siblings: tuple[_Object, _Object],
    scope: _Scope,
    *,
    required: bool,
) -> list[SchemaChange]:
    if required:
        return _change(here, "MODEL", _REQUIRED_ADDED)
    (old_root, new_root), _ = scope
    names = _marked(new, new_root, siblings[1]) | _marked_below(new, new_root)
    if reread := _known(names, old_root, siblings[0]):
        return _change(here, "REVISION", f"{_REREADING_ADDED}: {reread}")
    return _change(here, "ADDITION", _OPTIONAL_ADDED)


def _marker_added(
    here: str, name: str, siblings: tuple[_Object, _Object], scope: _Scope
) -> list[SchemaChange]:
    (old_root, new_root), _ = scope
    old_props, new_props = siblings
    before = _marked(old_props[name], old_root, old_props)
    if reread := _known(
        _marked(new_props[name], new_root, new_props) - before, old_root, old_props
    ):
        reason = f"property now changes how existing fields are read: {reread}"
        return _change(here, "REVISION", reason)
    return []


def _marked(node: JsonValue, root: _Object, siblings: _Object) -> frozenset[str]:
    """Name the fields a property schema says it reinterprets, behind a reference too.

    Args:
        node (JsonValue): The property schema.
        root (_Object): The whole schema it is part of.
        siblings (_Object): The ``properties`` map that holds it.

    Returns:
        frozenset[str]: The ``x-reinterprets`` names, a pointer to a sibling as the name of that
            sibling; empty if there are none or a reference does not resolve.
    """
    resolved = _resolve(node, _defs(root), frozenset()) if isinstance(node, dict) else None
    if resolved is None:
        return frozenset()
    names: set[str] = set()
    for name in _names(resolved[0].get(_REINTERPRETS)):
        field = _field_at(root, name)
        names.add(field[1] if field is not None and field[0] is siblings else name)
    return frozenset(names)


def _marked_below(node: JsonValue, root: _Object) -> frozenset[str]:
    """Name the fields outside a new schema that properties inside it say they reinterpret.

    Args:
        node (JsonValue): A schema that the old side does not have.
        root (_Object): The whole new schema.

    Returns:
        frozenset[str]: The pointers; a name of a sibling inside the new schema is left out,
            because it is as new as the property that names it.
    """
    found: set[str] = set()
    visited: set[str] = set()
    stack = [node]
    while stack:
        item = stack.pop()
        resolved = _resolve(item, _defs(root), frozenset()) if isinstance(item, dict) else None
        if resolved is None or (resolved[1] and resolved[1] <= visited):
            continue
        visited |= resolved[1]
        inside = _object(resolved[0].get("properties"))
        for _, child in _children(resolved[0]):
            found |= {name for name in _marked(child, root, inside) if name.startswith("/")}
            stack.append(child)
    return frozenset(found)


def _known(names: frozenset[str], old_root: _Object, old_siblings: _Object) -> str:
    """Keep the names of fields the old schema had.

    Args:
        names (frozenset[str]): Sibling names and pointers, as `_marked` gives them.
        old_root (_Object): The whole old schema.
        old_siblings (_Object): The old ``properties`` map at the level of the marker.

    Returns:
        str: The names, sorted and joined by ``, ``; empty if there are none. A pointer into a
            definition the old schema does not have is kept.
    """
    return ", ".join(sorted(n for n in names if _was_there(n, old_root, old_siblings)))


def _was_there(name: str, old_root: _Object, old_siblings: _Object) -> bool:
    if not name.startswith("/"):
        return name in old_siblings
    if _field_at(old_root, name) is not None:
        return True
    _, first, *rest = name.split("/")
    return first == "$defs" and rest[:1] != [] and rest[0] not in _defs(old_root)


def _object(value: JsonValue) -> _Object:
    return value if isinstance(value, dict) else {}


def _names(value: JsonValue) -> frozenset[str]:
    if not isinstance(value, list):
        return frozenset()
    return frozenset(name for name in value if isinstance(name, str))


def _keyword(
    key: str, old: _Object, new: _Object, pointer: str, scope: _Scope
) -> list[SchemaChange]:
    here = f"{pointer}/{_escape(key)}"
    if key in _SUBSCHEMAS:
        return _subschema(key, old, new, here, scope)
    if (key in old) == (key in new) and _same(old.get(key), new.get(key)):
        return _behind_refs(key, old.get(key), here, scope)
    return _HANDLERS.get(key, _other)(key, old, new, here)


def _ref_names(value: JsonValue) -> frozenset[str]:
    found: set[str] = set()
    stack: list[JsonValue] = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, dict):
            ref = item.get("$ref")
            if isinstance(ref, str) and ref.startswith(_REF_PREFIX):
                found.add(ref.removeprefix(_REF_PREFIX))
            stack.extend(item.values())
    return frozenset(found)


def _behind_refs(key: str, value: JsonValue, here: str, scope: _Scope) -> list[SchemaChange]:
    # an unchanged keyword whose references this module does not expand (allOf, not,
    # propertyNames, ...): a definition it reaches may still have changed
    (old_root, new_root), (old_seen, new_seen) = scope
    old_defs, new_defs = _defs(old_root), _defs(new_root)
    for name in sorted(_ref_names(value) - old_seen - new_seen):
        old_def, new_def = old_defs.get(name), new_defs.get(name)
        if isinstance(old_def, dict) and isinstance(new_def, dict):
            inner: _Scope = (scope[0], (old_seen | {name}, new_seen | {name}))
            changed = bool(_compare(old_def, new_def, here, inner))
        else:
            changed = not _same(old_def, new_def)
        if changed:
            return _change(here, "MODEL", f"{key} refers to a changed definition: {name}")
    return []


def _other(key: str, old: _Object, new: _Object, here: str) -> list[SchemaChange]:
    # default added, removed or changed, and every keyword this module does not know
    del old, new
    return _change(here, "MODEL", f"{key} changed")


def _const(key: str, old: _Object, new: _Object, here: str) -> list[SchemaChange]:
    if key not in new and "enum" in new:
        return []
    if key not in new:
        return _change(here, "ADDITION", "const removed")
    return _change(here, "MODEL", "const changed" if key in old else "const added")


def _items(value: JsonValue) -> list[JsonValue]:
    return value if isinstance(value, list) else [value]


def _values(value: JsonValue) -> frozenset[str]:
    # as JSON, so the string "1" and the number 1 stay different values
    return frozenset(canonical_json(item).decode() for item in _items(value))


def _types(value: JsonValue) -> frozenset[str]:
    found = frozenset(_text(item) for item in _items(value))
    return found | {"integer"} if "number" in found else found


def _type(key: str, old: _Object, new: _Object, here: str) -> list[SchemaChange]:
    if key not in new:
        return _change(here, "ADDITION", "type removed")
    if key not in old:
        return _change(here, "MODEL", "type added")
    old_types, new_types = _types(old[key]), _types(new[key])
    shown = f"from {_text(old[key])} to {_text(new[key])}"
    if old_types == new_types:
        return []
    if new_types > old_types:
        return _change(here, "ADDITION", f"type widened {shown}")
    if new_types < old_types:
        return _change(here, "MODEL", f"type narrowed {shown}")
    return _change(here, "MODEL", f"type changed {shown}")


def _enum(key: str, old: _Object, new: _Object, here: str) -> list[SchemaChange]:
    if key not in new:
        return _change(here, "ADDITION", "enum removed")
    if key not in old and "const" not in old:
        return _change(here, "MODEL", "enum added")
    old_values = _values(old[key] if key in old else old["const"])
    new_values = _values(new[key])
    changes: list[SchemaChange] = []
    if removed := sorted(old_values - new_values):
        changes += _change(here, "MODEL", f"enum value removed: {', '.join(removed)}")
    if added := sorted(new_values - old_values):
        changes += _change(here, "ADDITION", f"enum value added: {', '.join(added)}")
    return changes


def _number(value: JsonValue) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return value


def _bound(key: str, old: _Object, new: _Object, here: str) -> list[SchemaChange]:
    if key not in new:
        return _change(here, "ADDITION", f"{key} removed")
    new_value = _number(new[key])
    old_value = _number(old[key]) if key in old else None
    if new_value is None or (key in old and old_value is None):
        return _change(here, "MODEL", f"{key} is not a number")
    if old_value is None:
        return _change(here, "REVISION", f"{key} added")
    tightened = new_value > old_value if key in _LOWER_BOUNDS else new_value < old_value
    shown = f"{key} from {_text(old[key])} to {_text(new[key])}"
    if tightened:
        return _change(here, "REVISION", f"tightened {shown}")
    return _change(here, "ADDITION", f"loosened {shown}")


def _restriction(key: str, old: _Object, new: _Object, here: str) -> list[SchemaChange]:
    if key not in new:
        return _change(here, "ADDITION", f"{key} removed")
    return _change(here, "REVISION", f"{key} changed" if key in old else f"{key} added")


def _unique(key: str, old: _Object, new: _Object, here: str) -> list[SchemaChange]:
    del old
    if new.get(key) is True:
        return _change(here, "REVISION", "uniqueItems set")
    return _change(here, "ADDITION", "uniqueItems dropped")


def _discriminator(key: str, old: _Object, new: _Object, here: str) -> list[SchemaChange]:
    # the table of a tagged union: `_union` judges the branches, so only a lost or moved tag counts
    before, after = _object(old.get(key)), _object(new.get(key))
    tags, new_tags = _object(before.get("mapping")), _object(after.get("mapping"))
    kept = tags.items() <= new_tags.items()
    if tags and kept and _same({**before, "mapping": None}, {**after, "mapping": None}):
        added = ", ".join(sorted(new_tags.keys() - tags.keys()))
        return _change(here, "ADDITION", f"tag added: {added}")
    return _other(key, old, new, here)


type _Handler = Callable[[str, _Object, _Object, str], list[SchemaChange]]

_HANDLERS: Final[dict[str, _Handler]] = {
    "type": _type,
    "enum": _enum,
    "const": _const,
    "uniqueItems": _unique,
    "discriminator": _discriminator,
    **dict.fromkeys(_LOWER_BOUNDS | _UPPER_BOUNDS, _bound),
    **dict.fromkeys(_RESTRICTIONS, _restriction),
}


def _subschema(
    key: str, old: _Object, new: _Object, here: str, scope: _Scope
) -> list[SchemaChange]:
    if key not in new:
        return _change(here, "ADDITION" if key == "items" else "MODEL", f"{key} removed")
    if key not in old:
        return _change(here, "MODEL", f"{key} added")
    if key in _UNIONS:
        return _union(old[key], new[key], here, scope)
    if key == "prefixItems":
        return _sequence(old[key], new[key], here, scope)
    return _compare(old[key], new[key], here, scope)


def _sequence(old: JsonValue, new: JsonValue, here: str, scope: _Scope) -> list[SchemaChange]:
    if not isinstance(old, list) or not isinstance(new, list) or len(old) != len(new):
        return [] if _same(old, new) else _change(here, "MODEL", "prefixItems changed")
    changes: list[SchemaChange] = []
    for index, (old_item, new_item) in enumerate(zip(old, new, strict=True)):
        changes += _compare(old_item, new_item, f"{here}/{index}", scope)
    return changes


def _union(old: JsonValue, new: JsonValue, here: str, scope: _Scope) -> list[SchemaChange]:
    if not isinstance(old, list) or not isinstance(new, list):
        return [] if _same(old, new) else _change(here, "MODEL", "union changed")
    unmatched = list(range(len(new)))
    left: list[JsonValue] = []
    for branch in old:
        same = (j for j in unmatched if not _compare(branch, new[j], here, scope))
        partner = next(same, None)
        if partner is None:
            left.append(branch)
        else:
            unmatched.remove(partner)
    changes: list[SchemaChange] = []
    for branch, index in zip(left, unmatched, strict=False):
        changes += _compare(branch, new[index], f"{here}/{index}", scope)
    for _ in left[len(unmatched) :]:
        changes += _change(here, "MODEL", "union branch removed")
    for index in unmatched[len(left) :]:
        changes += _branch_added(new[index], f"{here}/{index}", scope)
    return changes


def _branch_added(branch: JsonValue, here: str, scope: _Scope) -> list[SchemaChange]:
    (old_root, new_root), _ = scope
    if reread := _known(_marked_below(branch, new_root), old_root, {}):
        reason = f"added union branch changes how existing fields are read: {reread}"
        return _change(here, "REVISION", reason)
    return _change(here, "ADDITION", "union branch added")
