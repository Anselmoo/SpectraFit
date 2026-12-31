<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

The technique modules on top of the eight activity units, a package without steps and without door code. `contract.py` holds `TechniqueModule`, six slots of typed data: kernels (required), readers, prep recipes, starting values and constraints, report lenses, and example data with tests; each slot holds values the existing steps take. `registry.py` registers a module that meets the contract, refuses any other with `ModuleContractError` naming the slot, and lists every installed module with its six slots (`module_entries`). `recipes.py` is a prep recipe without data (PrepSteps with inputs by position) and `examples.py` runs an example of a module through its own slots (`run_example`). `xas.py`, `xes.py` and `rixs.py` are the three reference modules; RIXS fits 1-D cuts; `rixs_map.py` makes them from a stored plane (energy transfer, normalisation, cuts, figure). `image_start.py` finds start values for the peaks of an image with the optional extra `spectrafit[image]`. `loss_axis.py` finds the elastic line of a spectrum and gives the zero of its energy-loss axis with its uncertainty; `detector_axis.py` is the imaging correction of a planar detector, the energy of each pixel from elastic lines at several incident energies. `mossbauer.py` is the Moessbauer module of 57Fe and `mossbauer_sites.py` its numerics: the velocity calibration on alpha-iron and the isomer shift, splittings and field of a fit with typed warnings, each field with its conversion constant, and the comparison of several site models of one spectrum. `stacked.py` fits a series of 1-D spectra together, on an energy-loss axis (RIXS) or without one (MCD), and carries the uncertainty of the zeros into the parameters. Imports every unit, never a door.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
modules/
├── README.md
├── __init__.py
├── contract.py
├── detector_axis.py
├── examples.py
├── flat_field.py
├── image_common.py
├── image_fit.py
├── image_start.py
├── image_surface.py
├── line_straighten.py
├── loss_axis.py
├── map_definition.py
├── map_export.py
├── map_reduce.py
├── map_region.py
├── mossbauer.py
├── mossbauer_sites.py
├── recipes.py
├── registry.py
├── rixs.py
├── rixs_map.py
├── stacked.py
├── xas.py
└── xes.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->
