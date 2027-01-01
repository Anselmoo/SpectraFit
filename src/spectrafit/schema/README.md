# `spectrafit.schema`

<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

The shared kernel for stored documents: SchemaVer versions, RFC 8785 canonical JSON, the document base class with its registry and migrations, and the reader and writer that keep unknown keys of newer documents. Imports nothing from other spectrafit packages except `errors`.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
schema/
├── README.md
├── __init__.py
├── canonical.py
├── classify.py
├── document.py
├── export.py
├── human_files.py
├── io.py
├── strict_json.py
└── version.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->

## Migrations

A document type is registered with one migration per version step and the version its chain starts at.
`read_stored` runs the steps in order from the stored version to the code's version:

```python
registry.register(
    Peak,  # SCHEMA_VERSION 1-1-0
    chain=MigrationChain(
        start=SchemaVer.parse("1-0-1"),
        steps=(
            MigrationStep(
                source=SchemaVer.parse("1-0-1"), target=SchemaVer.parse("1-1-0"), migrate=rescale
            ),
        ),
    ),
)
```

- From the start on, every version needs a complete path; a version whose body needs no change gets a step
  that returns it as it is. A missing step is refused by name, also the first one.
- A version older than the start, of the same MODEL as the start, has no migrations. Its
  body enters the chain at the start. The reader cannot check it against the start version's schema, so the
  first step must raise on a body it cannot take. A type without a chain reads such a document unchanged.
- `register` refuses a chain that starts past `SCHEMA_VERSION`, a step that leads backwards, skips a version,
  leads past `SCHEMA_VERSION` or leaves a version before the start, and steps that repeat or overlap.
- Documents two or more MODELs behind are refused.
- The content id of the stored body is kept. `Stored.migrated` says that a step ran; such a document is written
  at the code's version. `dump_envelope` takes an older version only with the registry the document was read with, and refuses it if the
  next read would migrate the body again.
