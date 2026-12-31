# `spectrafit.cli`

<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

The CLI door `sf`: a thin Typer adapter over library types. `_adapter.py` is the only module that imports typer; it builds one group per unit and one command `sf <unit> <kind-with-dashes>` per registered step from the generated table `_manifest.py` (`poe cli-manifest`), so `--help` imports no unit module. Each option is one step field; a command validates its options into the step model and runs it with `door="cli"`. `_commands.py` is the plain-data command table; `_exit_codes.py` is the one closed exit-code table. No domain logic lives here.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
cli/
├── README.md
├── __init__.py
├── _adapter.py
├── _commands.py
├── _exit_codes.py
├── _manifest.py
├── _theme.py
└── watch.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->
