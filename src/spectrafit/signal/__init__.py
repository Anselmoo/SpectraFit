"""Coordinates: the one module that turns axis values into indices.

`_coords.py` holds the rules; this package re-exports them. Every coordinate-to-index
conversion in SpectraFit goes through `nearest_index` or `within`.
"""

from spectrafit.signal._coords import (
    MAX_GRID_POINTS,
    UNIFORM_RTOL,
    AxisError,
    CoordinateError,
    GridError,
    NonUniformAxisError,
    UniformityTest,
    bracket,
    check_axis,
    check_uniform,
    identical_axes,
    mask_array,
    nearest_index,
    nearest_indices,
    require_uniform,
    true_runs,
    uniform_grid,
    union_grid,
    unmasked_runs,
    whole_distance,
    window_bounds,
    within,
)

__all__ = [
    "MAX_GRID_POINTS",
    "UNIFORM_RTOL",
    "AxisError",
    "CoordinateError",
    "GridError",
    "NonUniformAxisError",
    "UniformityTest",
    "bracket",
    "check_axis",
    "check_uniform",
    "identical_axes",
    "mask_array",
    "nearest_index",
    "nearest_indices",
    "require_uniform",
    "true_runs",
    "uniform_grid",
    "union_grid",
    "unmasked_runs",
    "whole_distance",
    "window_bounds",
    "within",
]
