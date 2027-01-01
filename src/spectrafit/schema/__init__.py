"""Shared kernel for stored documents: versions, canonical JSON, documents and their I/O.

Imports nothing from other spectrafit subpackages; only `spectrafit.errors`, which sits below.
"""

from spectrafit.schema.canonical import canonical_json, parse_json
from spectrafit.schema.document import (
    Document,
    Migration,
    MigrationChain,
    MigrationStep,
    Registry,
    StoredName,
)
from spectrafit.schema.io import (
    SchemaError,
    Stored,
    dump_body,
    dump_envelope,
    load_input,
    read_stored,
)
from spectrafit.schema.version import CHANGE_ORDER, ChangeKind, SchemaVer

__all__ = [
    "CHANGE_ORDER",
    "ChangeKind",
    "Document",
    "Migration",
    "MigrationChain",
    "MigrationStep",
    "Registry",
    "SchemaError",
    "SchemaVer",
    "Stored",
    "StoredName",
    "canonical_json",
    "dump_body",
    "dump_envelope",
    "load_input",
    "parse_json",
    "read_stored",
]
