"""JSON Schema export and the SchemaVer change classifier.

One test per rule row of the classifier, on hand-written schemas, and the
acceptance cases on the schemas pydantic really generates for two versions of a toy
document: an added optional field is ADDITION, a removed field is MODEL, a docstring-only
change is NONE.
"""

from enum import StrEnum
from pathlib import Path
from typing import ClassVar, Final

import pytest
from pydantic import JsonValue, ValidationError

from spectrafit.project.registry import REGISTRY
from spectrafit.project.step_list import ReplayStepList
from spectrafit.project.tiers import ModelledResult, PreparedSignal, RawSignal
from spectrafit.schema import Document, SchemaVer, canonical_json, parse_json
from spectrafit.schema.classify import (
    DeclarationFault,
    SchemaChange,
    classify,
    marker_faults,
    required_kind,
    undeclared,
)
from spectrafit.schema.export import document_json_schema
from spectrafit.schema.version import ChangeKind

type Schema = dict[str, JsonValue]

V1: SchemaVer = SchemaVer(model=1, revision=0, addition=0)


def _obj(properties: Schema, required: list[JsonValue] | None = None) -> Schema:
    """An object schema with the given properties and required names.

    Args:
        properties (Schema): Property name to schema.
        required (list[JsonValue] | None): Required names; none when omitted.

    Returns:
        Schema: The object schema.
    """
    schema: Schema = {"type": "object", "properties": properties}
    if required is not None:
        schema["required"] = required
    return schema


def _object_of(schema: Schema) -> Schema:
    """The properties of an object schema.

    Args:
        schema (Schema): An object schema made by `_obj`.

    Returns:
        Schema: Its ``properties`` mapping.
    """
    properties = schema["properties"]
    assert isinstance(properties, dict)
    return properties


ROWS: list[tuple[str, Schema, Schema, ChangeKind, str]] = [
    # (id, old, new, required kind, pointer of the most breaking change; "" = none)
    ("title-only", {"type": "string", "title": "A"}, {"type": "string", "title": "B"}, "NONE", ""),
    (
        "description-only",
        {"type": "string", "description": "old"},
        {"type": "string", "description": "new"},
        "NONE",
        "",
    ),
    ("examples-only", {"type": "string"}, {"type": "string", "examples": ["x"]}, "NONE", ""),
    ("extension-key-only", {"x-schemaver": "1-0-0"}, {"x-schemaver": "1-0-1"}, "NONE", ""),
    (
        "property-removed",
        _obj({"a": {"type": "string"}, "b": {"type": "string"}}, ["a", "b"]),
        _obj({"a": {"type": "string"}}, ["a"]),
        "MODEL",
        "/properties/b",
    ),
    (
        "required-property-added",
        _obj({"a": {"type": "string"}}, ["a"]),
        _obj({"a": {"type": "string"}, "b": {"type": "string"}}, ["a", "b"]),
        "MODEL",
        "/properties/b",
    ),
    (
        "optional-property-added",
        _obj({"a": {"type": "string"}}, ["a"]),
        _obj({"a": {"type": "string"}, "b": {"type": "string", "default": "x"}}, ["a"]),
        "ADDITION",
        "/properties/b",
    ),
    (
        "marker-naming-only-a-new-property",
        _obj({"a": {"type": "string"}}, ["a"]),
        _obj(
            {
                "a": {"type": "string"},
                "b": {"type": "string", "default": "x"},
                "c": {"type": "string", "default": "x", "x-reinterprets": ["b"]},
            },
            ["a"],
        ),
        "ADDITION",
        "/properties/c",
    ),
    (
        "marker-removed",
        _obj({"a": {"type": "string"}, "b": {"type": "string", "x-reinterprets": ["a"]}}),
        _obj({"a": {"type": "string"}, "b": {"type": "string"}}),
        "NONE",
        "",
    ),
    (
        "marker-name-dropped",
        _obj({"a": {"type": "string"}, "b": {"type": "string", "x-reinterprets": ["a", "z"]}}),
        _obj({"a": {"type": "string"}, "b": {"type": "string", "x-reinterprets": ["a"]}}),
        "NONE",
        "",
    ),
    (
        "marker-unchanged",
        _obj({"a": {"type": "string"}, "b": {"type": "string", "x-reinterprets": ["a"]}}),
        _obj({"a": {"type": "string"}, "b": {"type": "string", "x-reinterprets": ["a"]}}),
        "NONE",
        "",
    ),
    (
        "added-property-reinterprets-an-old-one",
        _obj({"a": {"type": "string"}}, ["a"]),
        _obj(
            {
                "a": {"type": "string"},
                "b": {"type": "string", "default": "x", "x-reinterprets": ["a"]},
            },
            ["a"],
        ),
        "REVISION",
        "/properties/b",
    ),
    (
        "marker-added-to-an-existing-property",
        _obj({"a": {"type": "string"}, "b": {"type": "string"}}),
        _obj({"a": {"type": "string"}, "b": {"type": "string", "x-reinterprets": ["a"]}}),
        "REVISION",
        "/properties/b",
    ),
    (
        "marker-extended-to-an-old-property",
        _obj({"a": {"type": "string"}, "b": {"type": "string", "x-reinterprets": ["z"]}}),
        _obj({"a": {"type": "string"}, "b": {"type": "string", "x-reinterprets": ["z", "a"]}}),
        "REVISION",
        "/properties/b",
    ),
    (
        "marker-changed-to-an-old-property",
        _obj({"a": {"type": "string"}, "b": {"type": "string", "x-reinterprets": ["z"]}}),
        _obj({"a": {"type": "string"}, "b": {"type": "string", "x-reinterprets": ["a"]}}),
        "REVISION",
        "/properties/b",
    ),
    (
        "marker-through-a-reference",
        {
            "$defs": {"Mask": {"type": "string", "x-reinterprets": ["a"]}},
            **_obj({"a": {"type": "string"}}),
        },
        {
            "$defs": {"Mask": {"type": "string", "x-reinterprets": ["a"]}},
            **_obj({"a": {"type": "string"}, "b": {"$ref": "#/$defs/Mask"}}),
        },
        "REVISION",
        "/properties/b",
    ),
    (
        "property-became-required",
        _obj({"a": {"type": "string"}}),
        _obj({"a": {"type": "string"}}, ["a"]),
        "MODEL",
        "/properties/a",
    ),
    (
        "property-became-optional",
        _obj({"a": {"type": "string"}}, ["a"]),
        _obj({"a": {"type": "string"}}),
        "ADDITION",
        "/properties/a",
    ),
    ("type-changed", {"type": "string"}, {"type": "integer"}, "MODEL", "/type"),
    ("type-narrowed", {"type": ["string", "null"]}, {"type": "string"}, "MODEL", "/type"),
    ("type-widened-to-number", {"type": "integer"}, {"type": "number"}, "ADDITION", "/type"),
    ("number-narrowed-to-integer", {"type": "number"}, {"type": "integer"}, "MODEL", "/type"),
    (
        "type-widened-with-null",
        {"type": "string"},
        {"type": ["string", "null"]},
        "ADDITION",
        "/type",
    ),
    ("type-added", {}, {"type": "string"}, "MODEL", "/type"),
    ("type-removed", {"type": "string"}, {}, "ADDITION", "/type"),
    ("enum-value-removed", {"enum": ["a", "b"]}, {"enum": ["a"]}, "MODEL", "/enum"),
    ("enum-value-added", {"enum": ["a"]}, {"enum": ["a", "b"]}, "ADDITION", "/enum"),
    ("enum-added", {"type": "string"}, {"type": "string", "enum": ["a"]}, "MODEL", "/enum"),
    ("enum-removed", {"enum": ["a"]}, {}, "ADDITION", "/enum"),
    ("const-changed", {"const": "a"}, {"const": "b"}, "MODEL", "/const"),
    ("const-added", {"type": "string"}, {"type": "string", "const": "a"}, "MODEL", "/const"),
    ("const-removed", {"const": "a"}, {}, "ADDITION", "/const"),
    ("const-widened-to-enum", {"const": "a"}, {"enum": ["a", "b"]}, "ADDITION", "/enum"),
    ("const-replaced-by-enum", {"const": "a"}, {"enum": ["b", "c"]}, "MODEL", "/enum"),
    ("default-changed", {"default": 1}, {"default": 2}, "MODEL", "/default"),
    ("default-added", {"type": "integer"}, {"type": "integer", "default": 0}, "MODEL", "/default"),
    (
        "additional-properties-opened",
        {"additionalProperties": False},
        {"additionalProperties": True},
        "MODEL",
        "/additionalProperties",
    ),
    (
        "additional-properties-closed",
        {"additionalProperties": True},
        {"additionalProperties": False},
        "MODEL",
        "/additionalProperties",
    ),
    (
        "additional-properties-schema-changed",
        {"additionalProperties": {"type": "string"}},
        {"additionalProperties": {"type": "integer"}},
        "MODEL",
        "/additionalProperties/type",
    ),
    ("unknown-keyword-changed", {"multipleOf": 2}, {"multipleOf": 3}, "MODEL", "/multipleOf"),
    ("minimum-raised", {"minimum": 0}, {"minimum": 1}, "REVISION", "/minimum"),
    ("minimum-lowered", {"minimum": 1}, {"minimum": 0}, "ADDITION", "/minimum"),
    (
        "exclusive-minimum-raised",
        {"exclusiveMinimum": 0},
        {"exclusiveMinimum": 1},
        "REVISION",
        "/exclusiveMinimum",
    ),
    (
        "min-length-added",
        {"type": "string"},
        {"type": "string", "minLength": 1},
        "REVISION",
        "/minLength",
    ),
    ("min-items-removed", {"minItems": 2}, {}, "ADDITION", "/minItems"),
    ("maximum-lowered", {"maximum": 10}, {"maximum": 5}, "REVISION", "/maximum"),
    ("maximum-raised", {"maximum": 5}, {"maximum": 10}, "ADDITION", "/maximum"),
    (
        "max-items-added",
        {"type": "array"},
        {"type": "array", "maxItems": 3},
        "REVISION",
        "/maxItems",
    ),
    ("max-length-removed", {"maxLength": 3}, {}, "ADDITION", "/maxLength"),
    ("bound-not-a-number", {"minimum": 0}, {"minimum": "1"}, "MODEL", "/minimum"),
    ("pattern-changed", {"pattern": "^a$"}, {"pattern": "^b$"}, "REVISION", "/pattern"),
    (
        "pattern-added",
        {"type": "string"},
        {"type": "string", "pattern": "^a$"},
        "REVISION",
        "/pattern",
    ),
    ("pattern-removed", {"pattern": "^a$"}, {}, "ADDITION", "/pattern"),
    (
        "format-added",
        {"type": "string"},
        {"type": "string", "format": "date-time"},
        "REVISION",
        "/format",
    ),
    ("format-removed", {"format": "date-time"}, {}, "ADDITION", "/format"),
    (
        "unique-items-added",
        {"type": "array"},
        {"type": "array", "uniqueItems": True},
        "REVISION",
        "/uniqueItems",
    ),
    (
        "unique-items-dropped",
        {"uniqueItems": True},
        {"uniqueItems": False},
        "ADDITION",
        "/uniqueItems",
    ),
    (
        "any-of-widened",
        {"anyOf": [{"type": "string"}]},
        {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "ADDITION",
        "/anyOf/1",
    ),
    (
        "any-of-narrowed",
        {"anyOf": [{"type": "string"}, {"type": "null"}]},
        {"anyOf": [{"type": "string"}]},
        "MODEL",
        "/anyOf",
    ),
    (
        "any-of-branch-changed",
        {"anyOf": [{"type": "string"}, {"type": "null"}]},
        {"anyOf": [{"type": "string", "minLength": 1}, {"type": "null"}]},
        "REVISION",
        "/anyOf/0/minLength",
    ),
    (
        "any-of-reordered",
        {"anyOf": [{"type": "string"}, {"type": "null"}]},
        {"anyOf": [{"type": "null"}, {"type": "string"}]},
        "NONE",
        "",
    ),
    (
        "discriminator-tag-added",
        {"discriminator": {"propertyName": "kind", "mapping": {"a": "#/$defs/A"}}},
        {
            "discriminator": {
                "propertyName": "kind",
                "mapping": {"a": "#/$defs/A", "b": "#/$defs/B"},
            }
        },
        "ADDITION",
        "/discriminator",
    ),
    (
        "discriminator-tag-removed",
        {
            "discriminator": {
                "propertyName": "kind",
                "mapping": {"a": "#/$defs/A", "b": "#/$defs/B"},
            }
        },
        {"discriminator": {"propertyName": "kind", "mapping": {"a": "#/$defs/A"}}},
        "MODEL",
        "/discriminator",
    ),
    (
        "discriminator-tag-moved",
        {"discriminator": {"propertyName": "kind", "mapping": {"a": "#/$defs/A"}}},
        {
            "discriminator": {
                "propertyName": "kind",
                "mapping": {"a": "#/$defs/B", "b": "#/$defs/A"},
            }
        },
        "MODEL",
        "/discriminator",
    ),
    (
        "discriminator-property-renamed",
        {"discriminator": {"propertyName": "kind", "mapping": {"a": "#/$defs/A"}}},
        {
            "discriminator": {
                "propertyName": "type",
                "mapping": {"a": "#/$defs/A", "b": "#/$defs/B"},
            }
        },
        "MODEL",
        "/discriminator",
    ),
    (
        "discriminator-added",
        {},
        {"discriminator": {"propertyName": "kind", "mapping": {"a": "#/$defs/A"}}},
        "MODEL",
        "/discriminator",
    ),
    ("any-of-added", {"type": "string"}, {"anyOf": [{"type": "string"}]}, "MODEL", "/anyOf"),
    (
        "one-of-widened",
        {"oneOf": [{"type": "string"}]},
        {"oneOf": [{"type": "string"}, {"type": "null"}]},
        "ADDITION",
        "/oneOf/1",
    ),
    (
        "items-changed",
        {"items": {"type": "string"}},
        {"items": {"type": "integer"}},
        "MODEL",
        "/items/type",
    ),
    (
        "items-added",
        {"type": "array"},
        {"type": "array", "items": {"type": "string"}},
        "MODEL",
        "/items",
    ),
    ("items-removed", {"items": {"type": "string"}}, {}, "ADDITION", "/items"),
    (
        "prefix-items-length-changed",
        {"prefixItems": [{"type": "string"}]},
        {"prefixItems": [{"type": "string"}, {"type": "string"}]},
        "MODEL",
        "/prefixItems",
    ),
    (
        "prefix-items-element-changed",
        {"prefixItems": [{"type": "string"}, {"maximum": 1}]},
        {"prefixItems": [{"type": "string"}, {"maximum": 2}]},
        "ADDITION",
        "/prefixItems/1/maximum",
    ),
    ("boolean-schema-changed", {"items": True}, {"items": False}, "MODEL", "/items"),
    (
        "escaped-pointer",
        _obj({"a/b~c": {"type": "string"}}),
        _obj({}),
        "MODEL",
        "/properties/a~1b~0c",
    ),
]


@pytest.mark.parametrize(
    ("old", "new", "kind", "pointer"),
    [pytest.param(old, new, kind, pointer, id=name) for name, old, new, kind, pointer in ROWS],
)
def test_rule_row(old: Schema, new: Schema, kind: ChangeKind, pointer: str) -> None:
    changes = classify(old, new)

    assert required_kind(changes) == kind
    if pointer:
        assert pointer in [c.pointer for c in changes if c.kind == kind]
    else:
        assert changes == ()


def test_identical_schemas_have_no_change() -> None:
    schema: Schema = _obj({"a": {"type": "string", "minLength": 1}}, ["a"])

    assert classify(schema, schema) == ()


def test_change_carries_a_reason() -> None:
    (change,) = classify({"type": "string"}, {"type": "integer"})

    assert change == SchemaChange(
        pointer="/type", kind="MODEL", reason="type changed from string to integer"
    )


def test_ref_to_a_changed_def_is_classified_at_the_referencing_property() -> None:
    def schema(values: list[JsonValue]) -> Schema:
        return {
            "$defs": {"State": {"enum": values, "type": "string"}},
            "type": "object",
            "properties": {"state": {"$ref": "#/$defs/State"}},
        }

    changes = classify(schema(["a", "b"]), schema(["a"]))

    assert [(c.pointer, c.kind) for c in changes] == [("/properties/state/enum", "MODEL")]


def test_ref_siblings_are_compared_with_the_resolved_def() -> None:
    old: Schema = {"$defs": {"N": {"type": "integer"}}, "items": {"$ref": "#/$defs/N"}}
    new: Schema = {
        "$defs": {"N": {"type": "integer"}},
        "items": {"$ref": "#/$defs/N", "minimum": 0},
    }

    assert required_kind(classify(old, new)) == "REVISION"


def test_ref_to_a_ref_is_followed() -> None:
    def schema(kind: str) -> Schema:
        return {
            "$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"type": kind}},
            "items": {"$ref": "#/$defs/A"},
        }

    assert [c.pointer for c in classify(schema("string"), schema("integer"))] == ["/items/type"]


def test_recursive_defs_terminate() -> None:
    node: Schema = {
        "$defs": {"Node": _obj({"next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}})},
        "$ref": "#/$defs/Node",
    }

    assert classify(node, node) == ()


def test_recursive_def_change_is_found_once() -> None:
    def schema(kind: str) -> Schema:
        return {
            "$defs": {
                "Node": _obj({"value": {"type": kind}, "next": {"$ref": "#/$defs/Node"}}),
            },
            "$ref": "#/$defs/Node",
        }

    changes = classify(schema("string"), schema("integer"))

    assert [(c.pointer, c.kind) for c in changes] == [("/properties/value/type", "MODEL")]


def test_unresolvable_ref_is_compared_as_text() -> None:
    same: Schema = {"items": {"$ref": "#/$defs/Missing"}}
    other: Schema = {"items": {"$ref": "#/$defs/Gone"}}

    assert classify(same, same) == ()
    assert [(c.pointer, c.kind) for c in classify(same, other)] == [("/items", "MODEL")]


def test_external_ref_is_compared_as_text() -> None:
    old: Schema = {"items": {"$ref": "other.json#/x"}}
    new: Schema = {"items": {"$ref": "other.json#/y"}}

    assert required_kind(classify(old, new)) == "MODEL"


def test_required_kind_is_the_most_breaking_change() -> None:
    changes = (
        SchemaChange(pointer="/a", kind="ADDITION", reason="a"),
        SchemaChange(pointer="/b", kind="MODEL", reason="b"),
        SchemaChange(pointer="/c", kind="REVISION", reason="c"),
    )

    assert required_kind(changes) == "MODEL"
    assert required_kind(changes[::2]) == "REVISION"
    assert required_kind(()) == "NONE"


def test_schema_change_is_frozen_and_forbids_extra_keys() -> None:
    change = SchemaChange(pointer="", kind="NONE", reason="r")

    with pytest.raises(ValidationError):
        change.kind = "MODEL"  # ty: ignore[invalid-assignment]
    with pytest.raises(ValidationError):
        SchemaChange.model_validate({"pointer": "", "kind": "NONE", "reason": "r", "x": 1})


# ---------------------------------------------------------------- real pydantic output


class _ToyV1(Document):
    """A toy document, version 1.

    Attributes:
        name (str): A name.
        count (int): A count.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1

    name: str
    count: int


class _ToyWithNote(Document):
    """A toy document with an optional note.

    Attributes:
        name (str): A name.
        count (int): A count.
        note (str | None): An optional note.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1.bump("ADDITION")

    name: str
    count: int
    note: str | None = None


class _ToyWithoutCount(Document):
    """A toy document without its count.

    Attributes:
        name (str): A name.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1.bump("MODEL")

    name: str


class _ToyReworded(Document):
    """The same toy document, described in other words.

    Attributes:
        name (str): What it is called.
        count (int): How many there are.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1

    name: str
    count: int


def test_added_optional_field_is_an_addition() -> None:
    changes = classify(document_json_schema(_ToyV1), document_json_schema(_ToyWithNote))

    assert [(c.pointer, c.kind) for c in changes] == [
        ("/properties/body/properties/note", "ADDITION")
    ]


def test_added_reinterpreting_field_is_a_revision_naming_only_old_fields() -> None:
    old = _obj({"values": {"type": "array"}}, ["values"])
    new = _obj(
        {
            "values": {"type": "array"},
            "sigma": {"type": "array", "default": []},
            "masked": {
                "type": "array",
                "default": [],
                "x-reinterprets": ["sigma", "values"],
            },
        },
        ["values"],
    )

    assert classify(old, new) == (
        SchemaChange(
            pointer="/properties/masked",
            kind="REVISION",
            reason="added property changes how existing fields are read: values",
        ),
        SchemaChange(
            pointer="/properties/sigma", kind="ADDITION", reason="optional property added"
        ),
    )


def test_the_reason_joins_several_reinterpreted_names_sorted_with_a_comma_and_space() -> None:
    old = _obj({"values": {"type": "array"}, "sigma": {"type": "array"}})
    new = _obj(
        {
            "values": {"type": "array"},
            "sigma": {"type": "array"},
            "masked": {"type": "array", "x-reinterprets": ["values", "sigma"]},
        }
    )

    assert classify(old, new) == (
        SchemaChange(
            pointer="/properties/masked",
            kind="REVISION",
            reason="added property changes how existing fields are read: sigma, values",
        ),
    )


@pytest.mark.parametrize(
    "ref", ["#/$defs/Missing", "https://example.com/mask.json", "#/$defs/Loop"]
)
def test_an_unresolvable_reference_carries_no_marker(ref: str) -> None:
    defs: Schema = {"Loop": {"$ref": "#/$defs/Loop"}}
    unresolved: Schema = {"$ref": ref, "x-reinterprets": ["a"]}
    old = {**_obj({"a": {"type": "string"}}), "$defs": defs}

    added = {**_obj({"a": {"type": "string"}, "b": unresolved}), "$defs": defs}
    assert classify(old, added) == (
        SchemaChange(pointer="/properties/b", kind="ADDITION", reason="optional property added"),
    )

    marked_later = {**_obj({"a": {"type": "string"}, "b": {"type": "string"}}), "$defs": defs}
    now_unresolved = {**_obj({"a": {"type": "string"}, "b": unresolved}), "$defs": defs}
    assert [(c.pointer, c.kind) for c in classify(marked_later, now_unresolved)] == [
        ("/properties/b", "MODEL")
    ]


def test_the_marker_of_a_nested_object_names_its_own_level() -> None:
    # `values` exists at the top level of the old schema, but not beside `mask`
    old = _obj({"values": {"type": "array"}, "inner": _obj({"other": {"type": "string"}})})
    sibling = _obj({"other": {"type": "string"}, "mask": {"x-reinterprets": ["values"]}})
    own = _obj(
        {"other": {"type": "string"}, "values": {"type": "array"}},
    )
    nested_new = _obj({"values": {"type": "array"}, "inner": sibling})

    assert [(c.pointer, c.kind) for c in classify(old, nested_new)] == [
        ("/properties/inner/properties/mask", "ADDITION")
    ]
    own_old = _obj({"inner": own})
    own_new = _obj({"inner": _obj({**_object_of(own), "mask": {"x-reinterprets": ["values"]}})})
    assert required_kind(classify(own_old, own_new)) == "REVISION"


def test_removed_field_is_a_model_change() -> None:
    changes = classify(document_json_schema(_ToyV1), document_json_schema(_ToyWithoutCount))

    assert [(c.pointer, c.kind) for c in changes] == [
        ("/properties/body/properties/count", "MODEL")
    ]


def test_docstring_only_change_is_none() -> None:
    old, new = document_json_schema(_ToyV1), document_json_schema(_ToyReworded)

    assert old != new
    assert classify(old, new) == ()


# ---------------------------------------------------------------- export


def test_export_wraps_the_body_in_the_stored_envelope() -> None:
    schema = document_json_schema(_ToyWithNote)

    assert schema["x-doc-type"] == "toy"
    assert schema["x-schemaver"] == "1-0-1"
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["doc_type", "schema_version", "body"]
    properties = schema["properties"]
    assert isinstance(properties, dict)
    assert properties["doc_type"] == {"const": "toy", "type": "string"}
    assert properties["schema_version"] == {
        "pattern": "^[1-9][0-9]*-(0|[1-9][0-9]*)-(0|[1-9][0-9]*)$",
        "type": "string",
    }
    body = properties["body"]
    assert isinstance(body, dict)
    assert body["required"] == ["name", "count"]
    assert body["additionalProperties"] is False


class _Inner(Document):
    """A nested model.

    Attributes:
        value (int): A value.
    """

    value: int


class _Outer(Document):
    """A document with a nested model.

    Attributes:
        inner (_Inner): The nested model.
    """

    DOC_TYPE: ClassVar[str] = "outer"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1

    inner: _Inner


def test_export_hoists_the_body_defs_so_every_ref_resolves() -> None:
    schema = document_json_schema(_Outer)
    properties = schema["properties"]
    assert isinstance(properties, dict)
    body = properties["body"]
    assert isinstance(body, dict)
    assert "$defs" not in body
    defs = schema["$defs"]
    assert isinstance(defs, dict)
    assert body["properties"] == {"inner": {"$ref": "#/$defs/_Inner"}}
    assert set(defs) == {"_Inner"}


def test_export_without_defs_has_no_defs_key() -> None:
    assert "$defs" not in document_json_schema(_ToyV1)


def test_export_is_deterministic() -> None:
    assert document_json_schema(_ToyV1) == document_json_schema(_ToyV1)


EDGE_ROWS: list[tuple[str, Schema, Schema, ChangeKind]] = [
    ("number-and-integer-is-number", {"type": ["integer", "number"]}, {"type": "number"}, "NONE"),
    ("bare-required-added", {"required": []}, {"required": ["a"]}, "MODEL"),
    ("bare-required-dropped", {"required": ["a"]}, {"required": []}, "ADDITION"),
    ("required-not-a-list", {"required": "a"}, {"required": "b"}, "NONE"),
    ("properties-not-an-object", {"properties": True}, {"properties": False}, "NONE"),
    ("prefix-items-not-a-list-same", {"prefixItems": True}, {"prefixItems": True}, "NONE"),
    ("prefix-items-not-a-list-changed", {"prefixItems": True}, {"prefixItems": False}, "MODEL"),
    ("union-not-a-list-same", {"anyOf": True}, {"anyOf": True}, "NONE"),
    ("union-not-a-list-changed", {"anyOf": True}, {"anyOf": False}, "MODEL"),
    ("ref-not-a-string", {"items": {"$ref": 5}}, {"items": {"$ref": 6}}, "MODEL"),
    ("old-bound-not-a-number", {"maximum": "1"}, {"maximum": 1}, "MODEL"),
    ("boolean-bound-is-not-a-number", {"maxItems": 1}, {"maxItems": True}, "MODEL"),
    ("enum-value-swapped", {"enum": ["a"]}, {"enum": ["b"]}, "MODEL"),
    ("format-changed", {"format": "date"}, {"format": "date-time"}, "REVISION"),
    ("additional-properties-removed", {"additionalProperties": False}, {}, "MODEL"),
    ("additional-properties-added", {}, {"additionalProperties": False}, "MODEL"),
]


@pytest.mark.parametrize(
    ("old", "new", "kind"),
    [pytest.param(old, new, kind, id=name) for name, old, new, kind in EDGE_ROWS],
)
def test_edge_row(old: Schema, new: Schema, kind: ChangeKind) -> None:
    assert required_kind(classify(old, new)) == kind


def test_swapped_enum_value_reports_removal_and_addition() -> None:
    changes = classify({"enum": ["a"]}, {"enum": ["b"]})

    assert [(c.kind, c.reason) for c in changes] == [
        ("MODEL", 'enum value removed: "a"'),
        ("ADDITION", 'enum value added: "b"'),
    ]


def test_reasons_name_the_bound_and_its_values() -> None:
    (tightened,) = classify({"minimum": 0}, {"minimum": 1})
    (loosened,) = classify({"maxLength": 3}, {"maxLength": 5})

    assert tightened.reason == "tightened minimum from 0 to 1"
    assert loosened.reason == "loosened maxLength from 3 to 5"


_S: Schema = {"type": "string"}

EXACT_ROWS: list[tuple[str, Schema, Schema, list[tuple[str, ChangeKind, str]]]] = [
    # (id, old, new, every change in order as (pointer, kind, reason))
    (
        "every-property-rule-in-one-object",
        _obj({"a": _S, "b": _S, "e": _S, "f": _S}, ["a", "f", "h"]),
        _obj({"a": _S, "c": _S, "d": _S, "e": _S, "f": _S}, ["c", "e", "g"]),
        [
            ("/properties/a", "ADDITION", "property became optional"),
            ("/properties/b", "MODEL", "property removed"),
            ("/properties/c", "MODEL", "required property added"),
            ("/properties/d", "ADDITION", "optional property added"),
            ("/properties/e", "MODEL", "property became required"),
            ("/properties/f", "ADDITION", "property became optional"),
            ("/required", "MODEL", "required without a property: g"),
            ("/required", "ADDITION", "no longer required: h"),
        ],
    ),
    (
        "boolean-schema-became-object",
        {"items": True},
        {"items": _S},
        [
            ("/items", "MODEL", "schema replaced"),
        ],
    ),
    (
        "ref-unresolvable-on-one-side",
        {"items": {"$ref": "#/$defs/Missing"}},
        {"items": _S},
        [("/items", "MODEL", "reference changed")],
    ),
    ("const-changed", {"const": "a"}, {"const": "b"}, [("/const", "MODEL", "const changed")]),
    ("const-added", {}, {"const": "a"}, [("/const", "MODEL", "const added")]),
    ("const-removed", {"const": "a"}, {}, [("/const", "ADDITION", "const removed")]),
    ("type-added", {}, _S, [("/type", "MODEL", "type added")]),
    ("type-removed", _S, {}, [("/type", "ADDITION", "type removed")]),
    ("enum-added", {}, {"enum": ["a"]}, [("/enum", "MODEL", "enum added")]),
    ("enum-removed", {"enum": ["a"]}, {}, [("/enum", "ADDITION", "enum removed")]),
    (
        "enum-values-are-named-as-json",
        {"enum": [1, 2, "a"]},
        {"enum": ["b", "c"]},
        [
            ("/enum", "MODEL", 'enum value removed: "a", 1, 2'),
            ("/enum", "ADDITION", 'enum value added: "b", "c"'),
        ],
    ),
    (
        "pattern-changed",
        {"pattern": "a"},
        {"pattern": "b"},
        [
            ("/pattern", "REVISION", "pattern changed"),
        ],
    ),
    ("pattern-added", {}, {"pattern": "a"}, [("/pattern", "REVISION", "pattern added")]),
    (
        "unique-items-set",
        {},
        {"uniqueItems": True},
        [
            ("/uniqueItems", "REVISION", "uniqueItems set"),
        ],
    ),
    (
        "unique-items-dropped",
        {"uniqueItems": True},
        {},
        [
            ("/uniqueItems", "ADDITION", "uniqueItems dropped"),
        ],
    ),
    (
        "prefix-items-became-an-object",
        {"prefixItems": [{}]},
        {"prefixItems": {"a": {}}},
        [("/prefixItems", "MODEL", "prefixItems changed")],
    ),
    (
        "every-prefix-item-changed",
        {"prefixItems": [{"maximum": 1}, {"maximum": 1}]},
        {"prefixItems": [{"maximum": 2}, {"maximum": 2}]},
        [
            ("/prefixItems/0/maximum", "ADDITION", "loosened maximum from 1 to 2"),
            ("/prefixItems/1/maximum", "ADDITION", "loosened maximum from 1 to 2"),
        ],
    ),
    (
        "union-became-an-object",
        {"anyOf": [_S]},
        {"anyOf": {"type": "string"}},
        [("/anyOf", "MODEL", "union changed")],
    ),
    (
        "every-union-branch-changed",
        {"anyOf": [{"minLength": 1}, {"minimum": 1}]},
        {"anyOf": [{"minLength": 2}, {"minimum": 2}]},
        [
            ("/anyOf/0/minLength", "REVISION", "tightened minLength from 1 to 2"),
            ("/anyOf/1/minimum", "REVISION", "tightened minimum from 1 to 2"),
        ],
    ),
    (
        "union-branches-removed-after-a-change",
        {"anyOf": [{"minLength": 1}, {"type": "null"}, {"type": "integer"}]},
        {"anyOf": [{"minLength": 2}]},
        [
            ("/anyOf/0/minLength", "REVISION", "tightened minLength from 1 to 2"),
            ("/anyOf", "MODEL", "union branch removed"),
            ("/anyOf", "MODEL", "union branch removed"),
        ],
    ),
    (
        "union-branches-added-after-a-change",
        {"anyOf": [{"minLength": 1}]},
        {"anyOf": [{"minLength": 2}, {"type": "null"}, {"type": "integer"}]},
        [
            ("/anyOf/0/minLength", "REVISION", "tightened minLength from 1 to 2"),
            ("/anyOf/1", "ADDITION", "union branch added"),
            ("/anyOf/2", "ADDITION", "union branch added"),
        ],
    ),
]


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [pytest.param(old, new, expected, id=name) for name, old, new, expected in EXACT_ROWS],
)
def test_exact_changes(
    old: Schema, new: Schema, expected: list[tuple[str, ChangeKind, str]]
) -> None:
    changes = classify(old, new)

    assert [(c.pointer, c.kind, c.reason) for c in changes] == expected


_X: Schema = {"$defs": {"X": {"type": "string"}}}
_X_CHANGED: Schema = {"$defs": {"X": {"type": "integer"}}}
_X_REWORDED: Schema = {"$defs": {"X": {"type": "string", "description": "other words"}}}


def _behind(keyword: str, value: JsonValue, defs: Schema) -> Schema:
    """A schema whose only property reaches ``#/$defs/X`` through ``keyword``.

    Args:
        keyword (str): The keyword that holds the reference.
        value (JsonValue): The keyword's value, containing the reference.
        defs (Schema): A schema whose ``$defs`` are used.

    Returns:
        Schema: The schema.
    """
    return {**_obj({"a": {keyword: value}}), "$defs": defs["$defs"]}


_REF: Schema = {"$ref": "#/$defs/X"}

HIDDEN_REF_ROWS: list[tuple[str, str, JsonValue]] = [
    ("property-names", "propertyNames", _REF),
    ("all-of", "allOf", [_REF]),
    ("not", "not", _REF),
    ("contains", "contains", _REF),
    ("pattern-properties", "patternProperties", {"^a": _REF}),
]


@pytest.mark.parametrize(
    ("keyword", "value"),
    [pytest.param(keyword, value, id=name) for name, keyword, value in HIDDEN_REF_ROWS],
)
def test_definition_change_behind_any_keyword_is_found(keyword: str, value: JsonValue) -> None:
    changes = classify(_behind(keyword, value, _X), _behind(keyword, value, _X_CHANGED))

    assert [(c.pointer, c.kind, c.reason) for c in changes] == [
        (f"/properties/a/{keyword}", "MODEL", f"{keyword} refers to a changed definition: X")
    ]


@pytest.mark.parametrize(
    ("keyword", "value"),
    [pytest.param(keyword, value, id=name) for name, keyword, value in HIDDEN_REF_ROWS],
)
def test_reworded_definition_behind_any_keyword_is_none(keyword: str, value: JsonValue) -> None:
    assert classify(_behind(keyword, value, _X), _behind(keyword, value, _X_REWORDED)) == ()


def test_definition_on_one_side_only_is_a_change() -> None:
    old = _behind("not", _REF, _X)
    new = {**old, "$defs": {}}

    assert required_kind(classify(old, new)) == "MODEL"
    assert required_kind(classify(new, old)) == "MODEL"


def test_missing_definition_on_both_sides_is_no_change() -> None:
    schema = {**_behind("not", _REF, _X), "$defs": {}}

    assert classify(schema, schema) == ()


def test_change_behind_a_chain_of_definitions_is_found() -> None:
    def schema(kind: str) -> Schema:
        return {
            **_obj({"a": {"not": {"$ref": "#/$defs/A"}}}),
            "$defs": {"A": {"allOf": [{"$ref": "#/$defs/B"}]}, "B": {"type": kind}},
        }

    assert required_kind(classify(schema("string"), schema("integer"))) == "MODEL"


def test_self_referencing_definition_behind_a_keyword_terminates() -> None:
    def schema(kind: str) -> Schema:
        node: Schema = {"type": kind, "not": {"$ref": "#/$defs/N"}}
        return {**_obj({"a": {"not": {"$ref": "#/$defs/N"}}}), "$defs": {"N": node}}

    assert classify(schema("string"), schema("string")) == ()
    assert required_kind(classify(schema("string"), schema("integer"))) == "MODEL"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param(["1"], [1], id="string-to-number"),
        pytest.param(["null"], [None], id="string-to-null"),
        pytest.param(["true"], [True], id="string-to-boolean"),
    ],
)
def test_enum_values_are_compared_as_json(old: list[JsonValue], new: list[JsonValue]) -> None:
    assert required_kind(classify({"enum": old}, {"enum": new})) == "MODEL"


def test_type_list_is_shown_as_json() -> None:
    (change,) = classify({"type": ["string", "null"]}, {"type": "string"})

    assert change.reason == 'type narrowed from ["string","null"] to string'


def _red_and_blue() -> type[StrEnum]:
    class Colour(StrEnum):
        """Colours."""

        RED = "red"
        BLUE = "blue"

    return Colour


def _red() -> type[StrEnum]:
    class Colour(StrEnum):
        """Colours."""

        RED = "red"

    return Colour


def _red_reworded() -> type[StrEnum]:
    class Colour(StrEnum):
        """The colours a count can have, in other words."""

        RED = "red"

    return Colour


def _counts(colour: type[StrEnum]) -> type[Document]:
    """A document type with a ``dict[colour, int]`` field, as pydantic generates it.

    Args:
        colour (type[StrEnum]): The key enum.

    Returns:
        type[Document]: The document type.
    """

    class Counts(Document):
        """Counts per colour.

        Attributes:
            counts (dict[colour, int]): Count per colour.
        """

        DOC_TYPE: ClassVar[str] = "counts"
        SCHEMA_VERSION: ClassVar[SchemaVer] = V1

        counts: dict[colour, int]  # ty: ignore[invalid-type-form]

    return Counts


def test_enum_value_removed_behind_property_names_is_a_model_change() -> None:
    old = document_json_schema(_counts(_red_and_blue()))
    new = document_json_schema(_counts(_red()))

    assert "propertyNames" in canonical_json(old).decode()
    assert required_kind(classify(old, new)) == "MODEL"


def test_reworded_enum_behind_property_names_is_none() -> None:
    old = document_json_schema(_counts(_red()))
    new = document_json_schema(_counts(_red_reworded()))

    assert old != new
    assert classify(old, new) == ()


HISTORY = Path(__file__).parent / "golden" / "schema_history"


def _history(name: str) -> Schema:
    parsed = parse_json((HISTORY / name).read_bytes())
    assert isinstance(parsed, dict)
    return parsed


_V1_1_4: Final = SchemaVer.parse("1-1-4")
_LAST_OF_MODEL_1: Final = _history("modelled_result-1-1-4.schema.json")
"""The last schema of `ModelledResult` before MODEL 2; the history of MODEL 1 ends at it."""


def test_prepared_signal_1_0_0_to_1_1_1_is_a_revision_naming_the_mask_fields() -> None:
    old = _history("prepared_signal-1-0-0.schema.json")
    assert old["x-schemaver"] == "1-0-0"

    new = _history("prepared_signal-1-1-1.schema.json")
    changes = classify(old, new)

    assert required_kind(changes) == "REVISION"
    body = "/properties/body/properties"
    revisions = {c.pointer: c.reason for c in changes if c.kind == "REVISION"}
    assert revisions == {
        f"{body}/masked": "added property changes how existing fields are read: values",
        f"{body}/n_contrib": "added property changes how existing fields are read: values",
    }
    # sigma did not exist in 1-0-0, so the flag that qualifies it changes nothing there
    assert {c.pointer for c in changes if c.kind == "ADDITION"} >= {
        f"{body}/sigma_correlated",
        f"{body}/sigma",
    }
    assert SchemaVer.parse(str(old["x-schemaver"])).kind_to(
        SchemaVer.parse(str(new["x-schemaver"]))
    ) == ("REVISION")


def test_raw_signal_1_0_1_to_1_0_3_is_an_addition() -> None:
    old = _history("raw_signal-1-0-1.schema.json")
    new = _history("raw_signal-1-0-3.schema.json")
    assert old["x-schemaver"] == "1-0-1"

    assert required_kind(classify(old, new)) == "ADDITION"
    assert new["x-schemaver"] == "1-0-3"


@pytest.mark.parametrize(
    ("model", "history", "version"),
    [(RawSignal, "raw_signal-1-0-3", "1-1-0"), (PreparedSignal, "prepared_signal-1-1-1", "1-2-0")],
)
def test_a_unit_that_may_not_be_empty_is_one_revision_per_signal_document(
    model: type[RawSignal] | type[PreparedSignal], history: str, version: str
) -> None:
    """Before 2.1.0b1 it ships with its version bump and no migration."""
    old = _history(f"{history}.schema.json")

    changes = classify(old, document_json_schema(model))

    body = "/properties/body/properties"
    assert {(c.kind, c.pointer, c.reason) for c in changes} == {
        ("REVISION", f"{body}/{field}/minLength", "minLength added")
        for field in ("axis_unit", "value_unit")
    }
    assert str(model.SCHEMA_VERSION) == version
    assert SchemaVer.parse(str(old["x-schemaver"])).kind_to(model.SCHEMA_VERSION) == "REVISION"


def _null_branches(node: JsonValue, pointer: str = "") -> list[str]:
    """Return every place in a JSON Schema that allows null: a ``null`` type or a null branch."""
    found: list[str] = []
    if isinstance(node, dict):
        kind = node.get("type")
        if kind == "null" or (isinstance(kind, list) and "null" in kind):
            found.append(pointer)
        for key, child in node.items():
            found += _null_branches(child, f"{pointer}/{key}")
    elif isinstance(node, list):
        for index, child in enumerate(node):
            found += _null_branches(child, f"{pointer}/{index}")
    return found


def _at(node: JsonValue, *keys: str) -> JsonValue:
    """Follow object keys down a JSON Schema.

    Returns:
        JsonValue: The node at the end of the path.
    """
    for key in keys:
        assert isinstance(node, dict)
        node = node[key]
    return node


def test_the_step_list_schema_has_no_null_branch_for_expected_and_sha256() -> None:
    schema = document_json_schema(ReplayStepList)

    expected = _at(schema, "properties", "body", "properties", "expected")
    sha256 = _at(schema, "$defs", "RawEntry", "properties", "sha256")
    assert expected == {"$ref": "#/$defs/ExpectedAnswer", "default": None, "title": "Expected"}
    assert sha256 == {"$ref": "#/$defs/Sha256Hex", "default": None, "title": "Sha256"}
    # the one null is the shared Condition's unknown sigma (raw entry conditions)
    assert _null_branches(schema) == ["/$defs/Condition/properties/sigma/anyOf/1"]


def test_modelled_result_1_0_1_to_current_is_an_addition() -> None:
    old = _history("modelled_result-1-0-1.schema.json")
    assert old["x-schemaver"] == "1-0-1"

    changes = classify(old, _LAST_OF_MODEL_1)

    assert required_kind(changes) == "REVISION"
    assert {c.pointer for c in changes if c.kind == "ADDITION"} >= {
        "/properties/body/properties/uncertainty"
    }
    assert {(c.kind, c.pointer) for c in changes if c.kind == "REVISION"} == _POLICY
    assert _LAST_OF_MODEL_1["x-schemaver"] == "1-1-4"
    assert SchemaVer.parse(str(old["x-schemaver"])).kind_to(_V1_1_4) == "REVISION"


_FIT_SETTINGS = "/properties/body/properties/fit_settings"
"""Pointer of the solver settings that 1-0-5 adds."""

_PARAMETER = "/properties/body/properties/parameters/items/properties"
"""Pointer of the stored parameter, which 1-1-0 gives the sigma policy's reason and mark."""

_POLICY = frozenset(
    {
        ("REVISION", f"{_PARAMETER}/conditional_on"),
        ("REVISION", f"{_PARAMETER}/sigma_withheld"),
    }
)
"""The two changes of 1-1-0: each new field re-reads ``sigma``, so a REVISION."""

_POLICY_METHOD = ("ADDITION", f"{_PARAMETER}/sigma_method/anyOf/0/enum")
"""The third change of 1-1-0: a stored sigma may name T0's method where the engine's
and T0's scales cannot be matched, so the one ``engine_covariance`` widens to an enum."""

_METHOD_REASON = 'enum value added: "t0_covariance_absolute", "t0_covariance_scaled"'
"""The reason `classify` gives for `_POLICY_METHOD` from before 1-1-0: T0's scaled method came
with 1-1-0, its absolute one with 1-1-2."""

_ABSOLUTE_METHOD = (*_POLICY_METHOD, 'enum value added: "t0_covariance_absolute"')
"""The change of 1-1-2: a stored sigma may name T0's absolute method where the engine
and T0 hold different parameters, so the method enum gains it, an ADDITION."""

_ADDED = "optional property added"
"""The reason `classify` gives for `_SUBTRACTION`."""

_UNCERTAINTY = "/properties/body/properties/uncertainty/items/properties"
"""Pointer of a stored uncertainty result's properties."""

_REQUIRED_LIST = f"{_UNCERTAINTY}/diagnostics/oneOf/0/properties/not_required"
"""Pointer of the T0 diagnostics' list of components that are not required."""

_REQUIRED_REASON = f"{_UNCERTAINTY}/verdict/properties/reasons/items/enum"
"""Pointer of the verdict reasons, which gain ``component_not_required``."""

_NOT_REQUIRED = frozenset(
    {
        ("ADDITION", _REQUIRED_LIST, _ADDED),
        (
            "ADDITION",
            _REQUIRED_REASON,
            'enum value added: "component_not_required", "vertex_undefined"',
        ),
    }
)
"""The changes from before 1-1-3: the optional list of components that are not required and two
verdict reasons, which `classify` joins to one enum ADDITION."""

_VERTEX_REASON = ("ADDITION", _REQUIRED_REASON, 'enum value added: "vertex_undefined"')
"""The change of 1-1-4: the verdict reasons gain ``vertex_undefined``, an ADDITION."""

_CORRELATION = ("ADDITION", "/properties/body/properties/residual_correlation")
"""The optional verdict on correlated residuals, part of 2-0-0."""

_SUBTRACTION = ("ADDITION", "/properties/body/properties/static_subtraction")
"""The change of 1-1-1: the optional copy of the declared static subtraction."""

_NO_SIGMA_REASONS = (
    "/properties/body/properties/uncertainty/items/properties/parameters/items/properties/sigma"
    "/oneOf/1/properties/reason/enum"
)
"""Pointer of the no-sigma reasons that 1-0-6 extends with the derived-quantity reasons."""


def test_modelled_result_1_0_2_to_current_adds_unflagged_and_the_passed_checks() -> None:
    """``unflagged``, the passed checks and the significance list are additions."""
    old = _history("modelled_result-1-0-2.schema.json")
    assert old["x-schemaver"] == "1-0-2"

    changes = classify(old, _LAST_OF_MODEL_1)

    verdict = "/properties/body/properties/uncertainty/items/properties/verdict/properties"
    assert required_kind(changes) == "REVISION"
    diagnostics = "/properties/body/properties/uncertainty/items/properties/diagnostics/oneOf/0"
    assert {(c.kind, c.pointer) for c in changes} == {
        ("ADDITION", f"{diagnostics}/properties/not_significant"),
        ("ADDITION", _REQUIRED_LIST),
        ("ADDITION", f"{verdict}/passed"),
        ("ADDITION", f"{verdict}/reasons/items/enum"),
        ("ADDITION", f"{verdict}/status/enum"),
        ("ADDITION", _FIT_SETTINGS),
        ("ADDITION", _NO_SIGMA_REASONS),
        _POLICY_METHOD,
        _SUBTRACTION,
        *_POLICY,
    }
    assert SchemaVer.parse(str(old["x-schemaver"])).kind_to(_V1_1_4) == "REVISION"


def test_modelled_result_1_0_3_to_current_adds_only_the_not_checked_reason() -> None:
    """``stationarity_not_checked`` is the one change from 1-0-3, an addition.

    That a T0 result is never ``defensible`` changes no stored field: ``defensible`` stays in the
    status enum for a coverage-measuring check of a later tier.
    """
    old = _history("modelled_result-1-0-3.schema.json")
    assert old["x-schemaver"] == "1-0-3"

    changes = classify(old, _LAST_OF_MODEL_1)

    verdict = "/properties/body/properties/uncertainty/items/properties/verdict/properties"
    assert {(c.kind, c.pointer) for c in changes} == {
        ("ADDITION", f"{verdict}/reasons/items/enum"),
        ("ADDITION", _REQUIRED_LIST),
        ("ADDITION", _FIT_SETTINGS),
        ("ADDITION", _NO_SIGMA_REASONS),
        _POLICY_METHOD,
        _SUBTRACTION,
        *_POLICY,
    }
    assert SchemaVer.parse(str(old["x-schemaver"])).kind_to(_V1_1_4) == "REVISION"


def test_modelled_result_1_0_4_to_current_adds_only_the_optional_fit_settings() -> None:
    """The solver settings of the run are one optional property, an ADDITION.

    Before 2.1.0b1 an ADDITION ships with its version bump and no migration.
    """
    old = _history("modelled_result-1-0-4.schema.json")
    assert old["x-schemaver"] == "1-0-4"

    changes = classify(old, _LAST_OF_MODEL_1)

    assert {(c.kind, c.pointer) for c in changes} == {
        ("ADDITION", _FIT_SETTINGS),
        ("ADDITION", _NO_SIGMA_REASONS),
        ("ADDITION", _REQUIRED_LIST),
        ("ADDITION", _REQUIRED_REASON),
        _POLICY_METHOD,
        _SUBTRACTION,
        *_POLICY,
    }
    assert SchemaVer.parse(str(old["x-schemaver"])).kind_to(_V1_1_4) == "REVISION"


def test_modelled_result_1_0_5_to_current_adds_only_the_derived_quantity_reasons() -> None:
    """The four no-sigma reasons of a derived quantity are one enum ADDITION.

    ``tied_dependency``, ``near_fold`` and ``fit_failed``
    name why spectrafit-core withholds the sigma of an area, FWHM or height, and
    ``non_stationary`` that the endpoint failed the stationarity check.
    Before 2.1.0b1 an ADDITION ships with its version bump and no migration.
    """
    old = _history("modelled_result-1-0-5.schema.json")
    assert old["x-schemaver"] == "1-0-5"

    changes = classify(old, _LAST_OF_MODEL_1)

    assert {(c.kind, c.pointer, c.reason) for c in changes if c.kind == "ADDITION"} == {
        (
            "ADDITION",
            _NO_SIGMA_REASONS,
            'enum value added: "fit_failed", "near_fold", "non_stationary", "tied_dependency"',
        ),
        (*_POLICY_METHOD, _METHOD_REASON),
        (*_SUBTRACTION, _ADDED),
        *_NOT_REQUIRED,
    }
    assert {(c.kind, c.pointer) for c in changes if c.kind == "REVISION"} == _POLICY
    assert SchemaVer.parse(str(old["x-schemaver"])).kind_to(_V1_1_4) == "REVISION"


def test_modelled_result_1_0_6_to_current_re_reads_sigma_by_the_sigma_policy() -> None:
    """The withheld reason and the conditional mark each re-read ``sigma``: a REVISION.

    The sigma method widens from ``engine_covariance`` to the policy's methods, an ADDITION.

    Before 2.1.0b1 a same-MODEL REVISION ships with its version bump and no
    migration; a result stored at 1-0-6 reads with neither field, its sigma the engine's own.
    """
    old = _history("modelled_result-1-0-6.schema.json")
    assert old["x-schemaver"] == "1-0-6"

    changes = classify(old, _LAST_OF_MODEL_1)

    assert {(c.kind, c.pointer, c.reason) for c in changes} == {
        (kind, pointer, "added property changes how existing fields are read: sigma")
        for kind, pointer in _POLICY
    } | {(*_POLICY_METHOD, _METHOD_REASON), (*_SUBTRACTION, _ADDED), *_NOT_REQUIRED}
    assert required_kind(changes) == "REVISION"
    assert _LAST_OF_MODEL_1["x-schemaver"] == "1-1-4"
    assert SchemaVer.parse(str(old["x-schemaver"])).kind_to(_V1_1_4) == "REVISION"


@pytest.mark.parametrize(
    ("history", "new", "version", "later"),
    [
        ("raw_signal-1-0-2", _history("raw_signal-1-0-3.schema.json"), "1-0-3", frozenset()),
        (
            "prepared_signal-1-1-0",
            _history("prepared_signal-1-1-1.schema.json"),
            "1-1-1",
            frozenset(),
        ),
        (
            "modelled_result-1-1-0",
            _LAST_OF_MODEL_1,
            "1-1-4",
            frozenset({_ABSOLUTE_METHOD, *_NOT_REQUIRED}),
        ),
    ],
)
def test_the_declared_static_subtraction_is_one_addition_per_document(
    history: str,
    new: dict[str, JsonValue],
    version: str,
    later: frozenset[tuple[str, str, str]],
) -> None:
    """The raw and prepared signals and the fit result each gain one optional field.

    Before 2.1.0b1 an ADDITION ships with its version bump and no migration; a
    document stored before reads with no declaration, and its body and content id are unchanged.
    """
    old = _history(f"{history}.schema.json")

    changes = classify(old, new)

    assert {(c.kind, c.pointer, c.reason) for c in changes} == {(*_SUBTRACTION, _ADDED)} | later
    assert new["x-schemaver"] == version
    assert SchemaVer.parse(str(old["x-schemaver"])).kind_to(SchemaVer.parse(version)) == "ADDITION"


def test_t0s_absolute_method_is_one_addition_of_the_fit_result() -> None:
    """The stored sigma method may name ``t0_covariance_absolute``, an enum ADDITION.

    Before 2.1.0b1 an ADDITION ships with its version bump and no migration; a result
    stored at 1-1-1 reads unchanged, since its methods are a subset of the new enum.
    """
    old = _history("modelled_result-1-1-1.schema.json")
    assert old["x-schemaver"] == "1-1-1"

    changes = classify(old, _LAST_OF_MODEL_1)

    assert {(c.kind, c.pointer, c.reason) for c in changes} == {_ABSOLUTE_METHOD, *_NOT_REQUIRED}
    assert _LAST_OF_MODEL_1["x-schemaver"] == "1-1-4"
    assert SchemaVer.parse(str(old["x-schemaver"])).kind_to(_V1_1_4) == "ADDITION"


def test_the_component_not_required_reason_is_one_addition_of_the_fit_result() -> None:
    """``component_not_required`` and the diagnostics' list are two ADDITIONs.

    Before 2.1.0b1 an ADDITION ships with its version bump and no migration; a result
    stored at 1-1-2 reads unchanged, since its reasons are a subset of the new enum and the
    empty list is left out of the stored form.
    """
    old = _history("modelled_result-1-1-2.schema.json")
    assert old["x-schemaver"] == "1-1-2"

    changes = classify(old, _LAST_OF_MODEL_1)

    assert {(c.kind, c.pointer, c.reason) for c in changes} == _NOT_REQUIRED
    assert _LAST_OF_MODEL_1["x-schemaver"] == "1-1-4"
    assert SchemaVer.parse(str(old["x-schemaver"])).kind_to(_V1_1_4) == "ADDITION"


def test_the_vertex_undefined_reason_is_one_addition_of_the_fit_result() -> None:
    """``vertex_undefined`` is a new value of the stored verdict reasons, no new field.

    Before 2.1.0b1 an ADDITION ships with its version bump and no migration; a result
    stored at 1-1-3 reads unchanged, since its reasons are a subset of the new enum.
    """
    old = _history("modelled_result-1-1-3.schema.json")
    assert old["x-schemaver"] == "1-1-3"

    changes = classify(old, _LAST_OF_MODEL_1)

    assert {(c.kind, c.pointer, c.reason) for c in changes} == {_VERTEX_REASON}
    assert _LAST_OF_MODEL_1["x-schemaver"] == "1-1-4"
    assert SchemaVer.parse(str(old["x-schemaver"])).kind_to(_V1_1_4) == "ADDITION"


_BOOTSTRAP_REASON = (
    "ADDITION",
    _REQUIRED_REASON,
    'enum value added: "bootstrap_refit_failed", "derivative_unresolved"',
)
"""The change of the verdict reasons from 1-1-4."""

_REREADS = "added property changes how existing fields are read: "
"""How `classify` begins the reason of a property that carries ``x-reinterprets``."""

_RC1 = frozenset(
    {
        (
            "REVISION",
            "/properties/body/properties/spectra",
            f"{_REREADS}conditions, parameters, static_subtraction",
        ),
        ("REVISION", "/properties/body/properties/noise_model", f"{_REREADS}uncertainty"),
        (
            "REVISION",
            "/properties/body/properties/likelihood",
            f"{_REREADS}parameters, uncertainty",
        ),
        ("REVISION", f"{_PARAMETER}/prior", f"{_REREADS}sigma, value"),
        ("ADDITION", "/properties/body/properties/deviance", _ADDED),
        ("ADDITION", "/properties/body/properties/bands", _ADDED),
        ("ADDITION", f"{_UNCERTAINTY}/parameters/items/properties/open_intervals", _ADDED),
        ("ADDITION", f"{_UNCERTAINTY}/diagnostics/oneOf/2", "union branch added"),
        ("ADDITION", f"{_UNCERTAINTY}/diagnostics/oneOf/3", "union branch added"),
        (
            "ADDITION",
            f"{_UNCERTAINTY}/method/enum",
            (
                'enum value added: "t0_correlated_noise", "t2b_block_bootstrap", '
                '"t2b_parametric_bootstrap", "t2b_residual_bootstrap"'
            ),
        ),
        (
            "ADDITION",
            f"{_UNCERTAINTY}/parameters/items/properties/sigma/oneOf/0/properties/method/enum",
            (
                'enum value added: "block_bootstrap", "correlated_noise_covariance", '
                '"parametric_bootstrap", "residual_bootstrap"'
            ),
        ),
    }
)
"""What 2-0-0 adds for further uncertainty methods, but the verdict reason: optional fields. Four
re-read stored fields, so together they are a REVISION."""


def test_the_solver_options_under_their_own_names_are_a_model_bump_of_the_fit_result() -> None:
    """The stored solver settings lose the engine's option names, so MODEL 2.

    Outside the settings it adds the optional verdict on correlated residuals and the optional
    fields of further uncertainty methods; a result of MODEL 1 is migrated when it is read.
    """
    first = _history("modelled_result-2-0-0.schema.json")
    changes = classify(_LAST_OF_MODEL_1, first)

    outside = {
        (c.kind, c.pointer, c.reason) for c in changes if not c.pointer.startswith(_FIT_SETTINGS)
    }
    assert outside == {(*_CORRELATION, _ADDED), _BOOTSTRAP_REASON, *_RC1}
    assert required_kind(changes) == "MODEL"
    assert first["x-schemaver"] == "2-0-0"


def test_the_shifted_estimates_reason_is_one_addition_of_the_fit_result() -> None:
    """``shifted_estimates`` is a new value of the stored verdict reasons, no new field.

    The migration chain, which starts before 2-0-0, takes a stored body over it unchanged.
    """
    second = _history("modelled_result-2-0-1.schema.json")
    changes = classify(_history("modelled_result-2-0-0.schema.json"), second)

    added = ("ADDITION", _REQUIRED_REASON, 'enum value added: "shifted_estimates"')
    assert {(c.kind, c.pointer, c.reason) for c in changes} == {added}
    assert second["x-schemaver"] == "2-0-1"


def test_the_tied_reason_is_two_additions_of_the_fit_result() -> None:
    """``tied`` is a new value where a parameter states why it has no sigma, and no new field.

    A stored ``fixed`` stays as it is: the document does not say which of the two it was.
    """
    changes = classify(
        _history("modelled_result-2-0-1.schema.json"), document_json_schema(ModelledResult)
    )

    withheld = "/properties/body/properties/parameters/items/properties/sigma_withheld/anyOf/0/enum"
    reason = f"{_UNCERTAINTY}/parameters/items/properties/sigma/oneOf/1/properties/reason/enum"
    assert {(c.kind, c.pointer, c.reason) for c in changes} == {
        ("ADDITION", pointer, 'enum value added: "tied"') for pointer in (withheld, reason)
    }
    assert str(ModelledResult.SCHEMA_VERSION) == "2-0-2"


_UNDECLARED = "added without x-reinterprets; an empty list says that it re-reads no field"


def _document(point: Schema, body: Schema | None = None) -> Schema:
    """A document schema with a list of points, each a reference to one definition.

    Args:
        point (Schema): The properties of the point.
        body (Schema | None): Further properties of the body.

    Returns:
        Schema: The envelope with the body and the definition ``Point``.
    """
    points: Schema = {"type": "array", "items": {"$ref": "#/$defs/Point"}}
    inner = _obj({"values": {"type": "array"}, "points": points, **(body or {})})
    return {**_obj({"body": inner}), "$defs": {"Point": _obj(point)}}


def _added_mark(*names: JsonValue) -> Schema:
    return {"type": "string", "default": "", "x-reinterprets": list(names)}


_SIGMA: Final[Schema] = {"sigma": {"type": "number"}}
_VALUES_POINTER: Final = "/properties/body/properties/values"
_SIGMA_POINTER: Final = "/$defs/Point/properties/sigma"
_SIGMA_BY_PATH: Final = "/properties/body/properties/points/items/properties/sigma"


@pytest.mark.parametrize("required", [False, True], ids=["optional", "required"])
def test_an_added_property_without_x_reinterprets_is_refused(*, required: bool) -> None:
    old = _obj({"a": {"type": "string"}}, ["a"])
    names: list[JsonValue] = ["a", "b"] if required else ["a"]
    silent = _obj({"a": {"type": "string"}, "b": {"type": "string"}}, names)
    declared = _obj({"a": {"type": "string"}, "b": _added_mark()}, names)

    assert undeclared(old, silent) == (
        DeclarationFault(pointer="/properties/b", problem=_UNDECLARED),
    )
    assert undeclared(old, declared) == ()
    assert undeclared(silent, silent) == ()


def test_x_reinterprets_is_required_at_every_level_that_existed() -> None:
    old = _document(_SIGMA)
    nested = _document({**_SIGMA, "a/b": {"type": "string"}})
    union_old = _obj({"u": {"anyOf": [_obj({"a": {"type": "string"}}), {"type": "null"}]}})
    union_new = _obj({"u": {"anyOf": [_obj({"a": {"type": "string"}, "b": {}}), {"type": "null"}]}})

    assert [f.pointer for f in undeclared(old, nested)] == [
        "/properties/body/properties/points/items/properties/a~1b"
    ]
    assert [f.pointer for f in undeclared(union_old, union_new)] == [
        "/properties/u/anyOf/0/properties/b"
    ]


def test_x_reinterprets_of_a_new_object_covers_the_properties_inside_it() -> None:
    old = _obj({"a": {"type": "string"}})
    inside = _obj({"c": {"type": "string"}})
    declared = _obj({"a": {"type": "string"}, "b": {**inside, "x-reinterprets": []}})

    assert undeclared(old, declared) == ()
    assert [f.pointer for f in undeclared(old, _obj({"a": {"type": "string"}, "b": inside}))] == [
        "/properties/b"
    ]


def test_x_reinterprets_behind_a_reference_declares_the_property() -> None:
    old: Schema = {**_obj({}), "$defs": {"Mask": _added_mark()}}
    new: Schema = {**_obj({"b": {"$ref": "#/$defs/Mask"}}), "$defs": {"Mask": _added_mark()}}
    lost: Schema = {**_obj({"b": {"$ref": "#/$defs/Gone", "x-reinterprets": []}}), "$defs": {}}

    assert undeclared(old, new) == ()
    assert [f.pointer for f in undeclared(old, lost)] == ["/properties/b"]


@pytest.mark.parametrize(
    ("pointer", "found"),
    [
        (_VALUES_POINTER, True),
        (_SIGMA_POINTER, True),
        (_SIGMA_BY_PATH, True),
        ("/properties/body/properties/valuse", False),
        ("/$defs/Piont/properties/sigma", False),
        ("/$defs/Point", False),
        ("/properties/body/properties/points/items", False),
        ("/properties/body/properties/values/type", False),
        ("/properties/body/properties", False),
        ("values", False),
        ("", False),
        ("/", False),
        ("#/properties/body/properties/values", False),
    ],
)
def test_a_name_in_x_reinterprets_that_matches_no_field_is_refused(
    pointer: str, *, found: bool
) -> None:
    schema = _document({**_SIGMA, "mask": _added_mark(pointer)})
    fault = DeclarationFault(
        pointer="/$defs/Point/properties/mask",
        problem=f"x-reinterprets names no field: {pointer}",
    )

    assert marker_faults(schema) == (() if found else (fault,))


@pytest.mark.parametrize("value", ["values", None, [1], {"values": True}])
def test_x_reinterprets_that_is_no_list_of_names_is_refused(value: JsonValue) -> None:
    schema = _obj({"a": {"type": "string"}, "b": {"x-reinterprets": value}})

    assert marker_faults(schema) == (
        DeclarationFault(
            pointer="/properties/b", problem="x-reinterprets is not a list of JSON pointers"
        ),
    )


def test_only_schemas_carry_x_reinterprets_not_a_default_or_a_field_of_that_name() -> None:
    schema = _obj(
        {
            "x-reinterprets": {"type": "string"},
            "a": {"default": {"x-reinterprets": ["gone"]}, "const": {"x-reinterprets": 1}},
        }
    )

    assert marker_faults(schema) == ()


def test_a_nested_field_that_reinterprets_a_top_level_one_is_a_revision() -> None:
    old = _document(_SIGMA)
    new = _document({**_SIGMA, "mask": _added_mark(_VALUES_POINTER)})

    assert [(c.kind, c.reason) for c in classify(old, new)] == [
        ("REVISION", f"added property changes how existing fields are read: {_VALUES_POINTER}")
    ]
    assert (undeclared(old, new), marker_faults(new)) == ((), ())


@pytest.mark.parametrize("pointer", [_SIGMA_POINTER, _SIGMA_BY_PATH])
def test_a_pointer_that_reinterprets_a_sibling_reads_as_its_name(pointer: str) -> None:
    before = _document({**_SIGMA, "mask": _added_mark("sigma")})
    after = _document({**_SIGMA, "mask": _added_mark(pointer)})

    assert classify(before, after) == ()
    assert [(c.kind, c.reason) for c in classify(_document(_SIGMA), after)] == [
        ("REVISION", "added property changes how existing fields are read: sigma")
    ]


def test_a_pointer_that_reinterprets_a_sibling_new_in_the_same_change_is_an_addition() -> None:
    mask = _added_mark("/$defs/Point/properties/b")
    new = _document({**_SIGMA, "b": _added_mark(), "mask": mask})

    assert {c.kind for c in classify(_document(_SIGMA), new)} == {"ADDITION"}


def test_a_field_inside_a_new_object_that_reinterprets_an_old_one_is_a_revision() -> None:
    inside = _obj({"mask": _added_mark(_VALUES_POINTER)})
    flagged: Schema = {"type": "array", "items": inside, "x-reinterprets": []}
    old, new = _document(_SIGMA), _document(_SIGMA, {"flags": flagged})

    assert [(c.pointer, c.kind) for c in classify(old, new)] == [
        ("/properties/body/properties/flags", "REVISION")
    ]


@pytest.mark.parametrize("required", [False, True], ids=["optional", "required"])
@pytest.mark.parametrize("names", [(), (_VALUES_POINTER,)], ids=["re-reads-nothing", "re-reads"])
@pytest.mark.parametrize("shape", ["object", "reference", "optional-reference", "list"])
def test_a_declaration_inside_a_new_object_does_not_declare_the_object(
    shape: str, names: tuple[str, ...], *, required: bool
) -> None:
    """The property that holds a new object is refused without its own ``x-reinterprets``.

    What a field inside the object declares changes the kind of the change, never this answer.
    """
    reference: Schema = {"$ref": "#/$defs/Flags"}
    flags = _obj({"mask": _added_mark(*names)})
    shapes: dict[str, Schema] = {
        "object": flags,
        "reference": reference,
        "optional-reference": {"anyOf": [reference, {"type": "null"}], "default": None},
        "list": {"type": "array", "items": reference},
    }

    def added(marker: Schema) -> Schema:
        body = _obj({"values": {}, "flags": {**shapes[shape], **marker}}, ["flags"] * required)
        return {**_obj({"body": body}), "$defs": {"Flags": flags}}

    old = _obj({"body": _obj({"values": {}})})

    assert undeclared(old, added({})) == (
        DeclarationFault(pointer="/properties/body/properties/flags", problem=_UNDECLARED),
    )
    assert undeclared(old, added({"x-reinterprets": []})) == ()


def test_a_marker_put_on_an_old_property_is_no_undeclared_property() -> None:
    old = _obj({"a": {"type": "string"}, "b": {"type": "string"}})
    new = _obj({"a": {"type": "string"}, "b": {"type": "string", "x-reinterprets": ["a"]}})

    assert required_kind(classify(old, new)) == "REVISION"
    assert undeclared(old, new) == ()


def test_a_new_union_branch_that_reinterprets_an_old_field_is_a_revision() -> None:
    plain = _obj({"a": {"type": "string"}})
    branch = _obj({"mask": _added_mark(_VALUES_POINTER)})
    harmless = _obj({"b": {"type": "string"}, "mask": _added_mark("b")})

    def changes(added: Schema) -> list[tuple[str, ChangeKind]]:
        old = _document(_SIGMA, {"u": {"oneOf": [plain]}})
        new = _document(_SIGMA, {"u": {"oneOf": [plain, added]}})
        return [(c.pointer, c.kind) for c in classify(old, new)]

    assert changes(branch) == [("/properties/body/properties/u/oneOf/1", "REVISION")]
    assert changes(harmless) == [("/properties/body/properties/u/oneOf/1", "ADDITION")]


def test_a_pointer_that_reinterprets_a_field_of_a_renamed_definition_is_a_revision() -> None:
    old = _document(_SIGMA)
    new = _document(_SIGMA, {"mask": _added_mark("/$defs/Dot/properties/sigma")})
    definitions = _defs_of(new)
    definitions["Dot"] = definitions["Point"]

    assert [(c.pointer, c.kind) for c in classify(old, new)] == [
        ("/properties/body/properties/mask", "REVISION")
    ]


def _defs_of(schema: Schema) -> Schema:
    definitions = schema["$defs"]
    assert isinstance(definitions, dict)
    return definitions


def test_a_recursive_new_object_ends_the_search_for_x_reinterprets() -> None:
    old = _document(_SIGMA)
    new = _document(_SIGMA, {"tree": {"$ref": "#/$defs/Node", "x-reinterprets": []}})
    _defs_of(new)["Node"] = _obj({"next": {"$ref": "#/$defs/Node"}})

    assert [(c.pointer, c.kind) for c in classify(old, new)] == [
        ("/properties/body/properties/tree", "ADDITION")
    ]


@pytest.mark.parametrize("doc_type", [model.DOC_TYPE for model in REGISTRY.types()])
def test_every_x_reinterprets_of_the_project_documents_points_to_a_field(doc_type: str) -> None:
    assert marker_faults(document_json_schema(REGISTRY.model_for(doc_type))) == ()


def test_a_parameter_of_the_fit_result_points_to_its_own_fields() -> None:
    parameter = "/$defs/ParameterValue/properties"
    nested = _defs_of(document_json_schema(ModelledResult))["ParameterValue"]
    assert isinstance(nested, dict)
    pointed = {
        name: schema["x-reinterprets"]
        for name, schema in _object_of(nested).items()
        if isinstance(schema, dict) and "x-reinterprets" in schema
    }

    assert pointed == {
        "sigma_withheld": [f"{parameter}/sigma"],
        "conditional_on": [f"{parameter}/sigma"],
        "prior": [f"{parameter}/value", f"{parameter}/sigma"],
    }


def test_a_new_solver_of_the_fit_settings_is_only_an_addition() -> None:
    now = canonical_json(document_json_schema(ModelledResult))
    before = now
    for entry in (b',"trf":"#/$defs/TrfSettingsRecord"', b',{"$ref":"#/$defs/TrfSettingsRecord"}'):
        assert before.count(entry) == 1
        before = before.replace(entry, b"")
    old, new = parse_json(before), parse_json(now)
    assert isinstance(old, dict)
    assert isinstance(new, dict)
    changes = classify(old, new)
    assert {change.reason for change in changes} == {"union branch added", "tag added: trf"}
    assert required_kind(changes) == "ADDITION"
