# `spectrafit.notebook`

<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

The notebook views: one registered mime bundle per result type, so no result shows as a raw Python repr. `views.py` holds the registry and builds each bundle from the `output_model` JSON the MCP tool returns, `text/plain` and `text/html` always, `image/svg+xml` for a figure, every number through the report unit's one `format_value`; `_render.py` holds the renderers of the step outputs and the five top-level result types. `install` registers the views with a running IPython shell (`%load_ext spectrafit.notebook`). No domain logic lives here.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
notebook/
├── README.md
├── __init__.py
├── _cells.py
├── _notices.py
├── _render.py
├── marimo.py
└── views.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->

## Use

In Jupyter or IPython, run `%load_ext spectrafit.notebook` once per kernel; every result of
`sf.<kind>(...)` then displays as its view. `mime_bundle(result)` gives the bundle directly;
`missing_views(steps)` names the steps whose output model has no view. A plugin step registers the
view of its output model with `register_view(OutputModel, field_view)` or its own renderer, then
calls `install` again. After that an export that carries notes of the project says so below its cell
(`_notices.py`); in marimo it does once `notebook_project()` ran.

In marimo (`pip install 'spectrafit[marimo]'`), write one step per cell and name its inputs by the
outputs of other cells: marimo then re-runs exactly the cells below an edit, and
`python notebook.py` runs the same graph headless. Bind the project in a cell of its own with
`project = notebook_project()` and end a cell with `show(result)`, both from
`spectrafit.notebook.marimo`. Each notebook binds its own project, also when another notebook runs
it. With marimo's `on_cell_change = "lazy"` the cells below an edit wait, and marimo's editor marks
their outputs as stale.
