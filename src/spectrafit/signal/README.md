# `spectrafit.signal`

<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

Coordinates: `_coords.py` is the one module that decides whether an axis is uniform and turns a coordinate into an index, with one documented tie rule; the window, bracket, union-grid and mask-run helpers of the prepare steps live there too. `integral.py` is the sum and the trapezoid integral over a range with their sigma, `roots.py` every root of a polynomial with its multiplicity. Imports only `errors`.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
signal/
├── README.md
├── __init__.py
├── _coords.py
├── integral.py
├── roots.py
└── zero.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->
