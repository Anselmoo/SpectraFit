"""JSON Schema of a stored document, generated from its Pydantic model.

The model is the source of truth; the schema describes the stored envelope
``{doc_type, schema_version, body}`` and carries the type and its SchemaVer as ``x-doc-type``
and ``x-schemaver``. `tools.check_schemas` keeps the committed copies under ``schemas/`` in
step with the models and classifies every change.
"""

from typing import Final

from pydantic import JsonValue, TypeAdapter

from spectrafit.schema.canonical import canonical_json
from spectrafit.schema.document import Document

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_SCHEMAVER_PATTERN: Final = "^[1-9][0-9]*-(0|[1-9][0-9]*)-(0|[1-9][0-9]*)$"


def document_json_schema(model: type[Document]) -> dict[str, JsonValue]:
    """Return the JSON Schema of the stored envelope of one document type.

    The body schema is Pydantic's serialization schema of ``model``; its ``$defs`` move to
    the top level so every ``#/$defs/...`` reference still resolves inside the envelope.

    Args:
        model (type[Document]): A concrete document type with DOC_TYPE and SCHEMA_VERSION.

    Returns:
        dict[str, JsonValue]: The envelope schema, with ``x-doc-type`` and ``x-schemaver``.
    """
    body = _JSON_OBJECT.validate_python(model.model_json_schema(mode="serialization"))
    defs = body.pop("$defs", None)
    schema: dict[str, JsonValue] = {
        "x-doc-type": model.DOC_TYPE,
        "x-schemaver": str(model.SCHEMA_VERSION),
        "title": model.DOC_TYPE,
        "type": "object",
        "additionalProperties": False,
        "required": ["doc_type", "schema_version", "body"],
        "properties": {
            "doc_type": {"const": model.DOC_TYPE, "type": "string"},
            "schema_version": {"pattern": _SCHEMAVER_PATTERN, "type": "string"},
            "body": body,
        },
    }
    if defs is not None:
        schema["$defs"] = defs
    return schema


def schema_file_bytes(model: type[Document]) -> bytes:
    """Return the exact bytes of the committed ``schemas/<doc_type>.schema.json`` of a type.

    Args:
        model (type[Document]): A concrete document type with DOC_TYPE and SCHEMA_VERSION.

    Returns:
        bytes: RFC 8785 JSON of `document_json_schema` and one final newline.
    """
    return canonical_json(document_json_schema(model)) + b"\n"
