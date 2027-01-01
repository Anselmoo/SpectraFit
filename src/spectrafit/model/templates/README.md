<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

The template library of the model unit: a `Template` is a named `FitModel` whose every value carries a `ValueSource` and whose components say whether they are taken from the literature (`library.py`). Module-shipped templates resolve by name without copying; user templates are JSON files in an explicit user directory. Spin-orbit doublets and multiplets lower to plain peaks plus typed ties (`multiplet.py`); `ti_2p.py` ships the Ti 2p doublet of titanium oxide and `techniques.py` the starting values of the XAS, XES, RIXS and Moessbauer modules.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
templates/
├── README.md
├── __init__.py
├── library.py
├── multiplet.py
├── techniques.py
└── ti_2p.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->
