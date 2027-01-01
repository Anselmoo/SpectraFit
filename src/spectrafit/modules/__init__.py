"""Technique modules on top of the eight activity units.

A technique module is a `TechniqueModule`: six slots of typed data that the activity units
already understand (`contract`). `module_entries` lists every installed module with its six
slots, `technique_module` gives one by name, and `run_example` runs its example data through
its own reader, recipe, starting values and lens. Shipped: `xas`, `xes`, `rixs` (1-D
cuts) and `mossbauer`.

The slots are used as the parameters of the steps every door has::

    xas = technique_module("xas")
    sf.read(path="edge.dat", options=xas.readers[0].options)
    sf.fit(source=..., model=xas.starting_values[0].model)

The package registers no step and imports no door. The five names it exports are what a module
author needs and are fixed from 2.1.0b1, the first beta, on; everything below them, in `contract`,
`examples`, `recipes` and `registry`, may change.
"""

from spectrafit.modules.contract import TechniqueModule
from spectrafit.modules.examples import run_example
from spectrafit.modules.registry import module_entries, register_module, technique_module

__all__ = [
    "TechniqueModule",
    "module_entries",
    "register_module",
    "run_example",
    "technique_module",
]
