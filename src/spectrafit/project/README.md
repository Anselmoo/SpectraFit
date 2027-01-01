# `spectrafit.project`

<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

The project unit: the object store, content hashes, frozen and nullable arrays, the L0-L3 tier documents with their typed metadata and notes (`metadata.py`), measurement conditions with sigma (`conditions.py`), the stored covariance and `corr` (`uncertainty.py`), the CSV export of a result (`csv_export.py`), the stored map of one spectrum per pixel (`maps.py`), the append-only annotation log, the write approval flow (confirm tokens in `approval.py`, dry run and commit in `operations.py`, the operation log file of a bound project in `operation_log.py`), the bound project (`session.py`: its `.spectrafit/` layout, `init_project`, `open_project`, `ProjectSession` and `resolve_step_paths`), external data listed in a manifest, read in place and hash-checked (`external_data.py`), the sameness of two signals by named aspect (`sameness.py`) and the value(sigma) formatter that every renderer shares (`numbers.py`); `source.py` binds the object store as the `FetchDocument` a door passes to steps; `home.py` resolves the user-level folder (`SPECTRAFIT_HOME`, then `XDG_DATA_HOME`, then `~/.spectrafit`). `settings.py` is the one precedence of effective settings (explicit argument, `SPECTRAFIT_<UNIT>_<NAME>`, the project's `spectrafit.toml`, the user folder's `settings.toml`, built-in default) with the value and source of each; a setting that changes a number is never read from the environment or a file and is refused there with a typed error; `sf config show`, `sf.settings()` and the `spectrafit://project/settings` resource only render it. Imports only from `steps`, `schema` and `errors`.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
project/
├── README.md
├── __init__.py
├── _replay.py
├── agent_actions.py
├── agent_words.py
├── annotation_export.py
├── annotations.py
├── approval.py
├── arrays.py
├── claim_ledger.py
├── claims.py
├── collection_steps.py
├── commit.py
├── commit_step.py
├── conditions.py
├── csv_export.py
├── dataset_revisions.py
├── diff_basis.py
├── document_index.py
├── external_data.py
├── gc.py
├── gc_roots.py
├── hashing.py
├── home.py
├── identities.py
├── inventory.py
├── labels.py
├── ledger.py
├── maps.py
├── metadata.py
├── numbers.py
├── operation_log.py
├── operations.py
├── paths.py
├── platform.py
├── promote.py
├── promote_display.py
├── proposals.py
├── recipe.py
├── recipe_step.py
├── recipe_views.py
├── refs.py
├── registry.py
├── replay.py
├── replay_artefact.py
├── replay_step.py
├── sameness.py
├── saved_actions.py
├── seed_only.py
├── selection.py
├── session.py
├── session_export.py
├── settings.py
├── snapshots.py
├── source.py
├── staleness.py
├── step_list.py
├── store.py
├── tiers.py
├── uncertainty.py
├── undo.py
├── watch.py
└── working_copy.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->

## Value formatting

`numbers.py` holds `format_value` and `render`, the one rule for the digits of a value that comes with an
uncertainty. It lives here, below `show` and `report`, so that figure annotations and the
report renderers call the same function; `spectrafit.report.numbers` re-exports every name
under the same name. It imports only `errors` and `uncertainty.py`. Machine outputs (the CSV export)
never call it and keep full precision.

## The annotation log in the exports

`annotation_export.py` gives the log to every export that carries it. A snapshot gets it as
`annotations.jsonl`, the bytes of the log, covered by the checksum list. `export_replay_artefact(...,
annotations=session.annotations)` writes the same file beside the step list; without the argument there
is none, because a lineage does not know its project. The TOML and the Python form of
`sf project recipe-export` and the script of `sf project session-export` end with the log as comment
lines; its two JSON forms hold it as the key `annotations`: the graph at the top, the MCP
calls in the last call, one text per entry. The whole log goes in, notes on other results and withdrawn
ones included, so read it before you give an export away; the export says so (below). An empty log changes no byte, a snapshot or
an artefact without the file still reads, and a damaged log raises `LogError` and nothing is written.
`recipe-show` shows the recipe alone.

A table, a map or a result does not know its project either, so these take the log as
`annotations=session.annotations` and carry none without it: `results_csv`, `map_fit_csv`,
`map_to_long` (comment lines after an empty line; `read_results_csv` and `read_map_fit_csv` skip them,
another program has to skip the lines that start with `#`), `map_to_nexus` (the `NXnote` group
`/entry/annotations`), `to_datatree` (the node `/annotation_log`), `render_experiment_markdown`,
`render_sites_markdown` and `render_decompositions_markdown` (one HTML comment per entry). The parameter
CSV is the one exception. `tests/test_annotation_log_formats.py` finds every export in the code and
fails for a new one without the log.

An export that carries a note says so once, when it is done: how many notes go out and that they
may hold names and sample data, never what they say. It is a warning in the package's log, so it changes
no byte of an export and is stored nowhere. `sf` writes it to standard error, a notebook with the views
shows it below the cell, and the MCP server sends it as a text block beside the tool result. A script
sees it once it sets up `logging`. A dry run writes nothing and says nothing. A new export calls
`tell_of_notes`; `tests/test_export_notice.py` finds every export in the code and fails for one that
does not.

## Cleanup

`gc.py` lists the stored documents that nothing uses and deletes only those; `gc_roots.py`
decides what is in use, by reading every record that can name a document. A new file or folder in
`.spectrafit/` needs an entry in `STATE_ENTRIES`, and a new model with a content id a row in
`tests/test_cleanup_roots.py`; until then the tests fail and a cleanup refuses the project.
A commit renews the file time of the stored documents it names, so a cleanup with the default grace
period can run beside it; `collect` refuses a period under 20 minutes unless `exclusive=True` says
that nothing else works on the project. Neither the CLI, the notebook nor the MCP server offers a cleanup yet; call `plan_gc` and `collect`.
