# `spectrafit.steps`

<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

Typed steps: the `Step` base class, the registry, the unit tables, `FetchDocument`, the function a door passes to `Step.run` to read stored documents by content id, and `Door`, the door a caller injects into `Step.run` beside it (never a step field). A new step is one module in the package of its activity unit with one `@register_step` class that names the unit; every door generates its entry point from the step model. This package holds no steps.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
steps/
├── README.md
├── __init__.py
├── extras.py
├── files.py
├── options.py
├── paths.py
└── plugins.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->
