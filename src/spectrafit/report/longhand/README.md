# `spectrafit.report.longhand`

<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

Longhand export: a committed ledger target (a raw signal, a prepared signal or a fit result, `targets.py`) as documented, hard-coded Python. `export.py` holds the one handler every door calls, `export_longhand`, and the writer `write_longhand` (into the project's `longhand` folder, never over a file, never through a link). `program.py` turns the target's lineage into a typed program (`ir.py`) of either flavour: `api` calls SpectraFit's public names and reproduces the stored ResultDigest; `standalone` uses only NumPy, SciPy and the standard library, with the NumPy reference of every kernel it exports (`references.py`; `true_voigt` is refused). `unexposed_references.py` and `kinetic_references.py` hold the references of core kernels that no component builds; only tests call them. `emit.py` writes every code cell as `ast` nodes rendered by `ast.unparse`, never as a string template; `layout.py` joins the cells as a jupytext percent script (`.py`) or an nbformat 4.4 notebook (`.ipynb`). Inputs inside the project are named relative to the project root and outside it by absolute path, each checked by sha256 before any read. `step.py` is the view step `LonghandExport` the CLI, the notebook facade and the MCP tool are generated from; every generated door reaches it through the library runner `run_view_step`. Imports `fit`, `model`, `project`, `read`, `report.verify` and the foundation.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
longhand/
├── README.md
├── __init__.py
├── emit.py
├── export.py
├── ir.py
├── kinetic_references.py
├── layout.py
├── program.py
├── references.py
├── step.py
├── targets.py
└── unexposed_references.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->

## What a Longhand export is

A Longhand export is a linear script: it runs top to bottom, once, without user input, with
`python -I <file>`, and its notebook form runs all cells in order from any folder of its
project. It is not a reactive notebook. For a reactive notebook, marimo is the recommended
tool: open the script in marimo, or rebuild the analysis there with the same public names.

The file ends with the annotation log of the project as comment lines: a heading and
one line `# annotation: <JSON>` per entry, with every character outside printable ASCII written as
its JSON escape, so a note can never become code. A project without annotations has no such lines.

Exit codes are those of the verification file (`spectrafit.report.verify`): 0 reproduced,
2 an inside input resolves outside the project, 3 an input is missing or has another hash
(nothing was read), 4 a file or a step no longer makes the document it made, 5 the
ResultDigest or the standalone check differs, 9 a notebook cannot find its own file.

The `standalone` flavour writes a raw signal or a fit of one raw signal; it refuses, with a
typed error, preparation steps, a true Voigt, a tie by area, a weighted fit
and read options it has no NumPy rendition of. Its check: the residual sum of squares at the
stored values matches the stored one to a relative 1e-9, and the refit from the start values
lies within 0.1 standard uncertainties of every stored parameter.
