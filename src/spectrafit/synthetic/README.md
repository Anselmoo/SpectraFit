# `spectrafit.synthetic`

<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

Public, seeded synthetic signals with their recorded truth and provenance, for tutorials, tests and the coverage gate. Sits above `fit`: truth curves come from `Engine.evaluate`. Same seed, same bytes on one platform class.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
synthetic/
├── README.md
├── __init__.py
├── gate.py
├── gate_cases.py
├── generate.py
├── scenarios.py
├── spec.py
└── template.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->

## Scenarios beyond G1 to G8

- `DriftSeries` with `drift_series` and `drift_series_specs`: one scenario repeated `n_items` times while one typed parameter (`ParamRef`) moves linearly from `start` to `stop`; every item carries the truth of its own parameter values. Item `k` is seeded from the stream `2000 + <scenario number>` of `replicate_seed`.
- `XpsDoublet` with `xps_doublet` and `xps_doublet_spec`: two Gaussians of equal width, `partner` `splitting` above `main`, with `area_ratio = area(main) / area(partner)`. Splitting and area ratio are read from the parameter truth, see the class docstring.
