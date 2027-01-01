<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

The assess unit: uncertainty methods beyond the T0 covariance that every fit carries (the T1 bound-aware profile likelihood) and the ArviZ DataTree export of an `UncertaintyResult` (`datatree.py`). The frozen result type itself lives in `project/uncertainty.py`. The export holds no posterior and invents no draws; it needs the optional `arviz` extra and says so when it is missing. `audit.py` is the consistency audit of a project's runs for method breaks (calibration, normalisation, recipe, solver) over typed per-run records with a state digest, and `audit_step.py` its view step. `budget.py` is the uncertainty budget of a run (noise, calibration, background choice, model choice), with its types in `budget_types.py` and its formulas in `budget_rules.py`. Imports `fit` and `project`.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
assess/
├── lenses/
├── series/
├── README.md
├── __init__.py
├── audit.py
├── audit_step.py
├── budget.py
├── budget_rules.py
├── budget_types.py
├── covariance.py
├── datatree.py
├── literature.py
└── profile.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->
