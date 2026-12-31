# `spectrafit.model`

<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

The model unit: typed model components with their parameter roles (`components.py`), background variants and the static-subtraction flag (`background.py`), 57Fe doublets and sextets lowered to tied lines (`mossbauer.py`), the expression language and the steps that build models. Expression strings are plain ASCII, and the name table (`ascii_names.py`) tells a user or agent the ASCII spelling of every rejected character. Steps here declare `unit = "model"` and get the tool prefix `model_`.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
model/
├── ir/
├── reference_values/
├── templates/
├── README.md
├── __init__.py
├── ascii_names.py
├── background.py
├── catalogue.py
├── components.py
├── expression_check.py
├── feature_scale.py
└── mossbauer.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->

Every component has one role: `peak`, `edge` (`ArctanStep`, `ErfcStep`, `TanhStep`, `GeneralisedLogistic`, `TaucEdge`) or `background`. A background-variant design keeps the peaks and the edges of its base in every variant and replaces only the background components; the base needs at least one peak, an edge alone is not enough. The peak height and the signal-to-noise ratio of a synthetic template count the peaks only, never the edge. The kernel catalogue (`catalogue.py`, MCP resource `spectrafit://model/kernels`) reports the role of every kind.

A static background subtraction done before SpectraFit saw the data is declared as a `DeclaredSubtraction` (`method` from a closed list, `program`, `version`) on the fit input. `static_subtraction_flag(model, declaration)` returns the report flag for it, or None for no declaration; its message names the method, the program and its version, and the background components the model still fits.
