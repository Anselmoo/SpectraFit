# `spectrafit.prep`

<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

The prepare unit: PrepSteps that turn a stored L0/L1 signal, named by content hash, into a prepared signal. `base.py` is the prep pump: the input check, lineage, units, conditions, metadata, mask and preview (one input or several) every PrepStep shares; each step's numerics are a pure module-level function, and `union.py` holds the closed PrepStep union and the TOML reader. The steps: `time.py` (ShiftT0, ChirpCorrect), `mask.py` (Mask: blank, never delete), `smooth.py` (Smooth with the equivalent FWHM), `regrid.py` (Regrid: linear and block binning) and `merge.py` (Merge with per-point scan count and Birge ratio); `velocity.py` (CalibrateVelocity: a velocity axis corrected with a calibration on alpha-iron); `interpolation.py` is the linear interpolation with sigma and mask that Regrid and Merge share. `background_slot.py` (SubtractBackground) is a contract slot that refuses to run in this version. Every preparation a fit can depend on is a PrepStep; steps declare `unit = "prepare"` and get the tool prefix `prep_`. Imports `model`, `project`, `signal` and the foundation.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
prep/
├── README.md
├── __init__.py
├── background_slot.py
├── base.py
├── combine.py
├── derivative.py
├── despike.py
├── interpolation.py
├── mask.py
├── merge.py
├── regrid.py
├── smooth.py
├── time.py
├── union.py
├── units.py
└── velocity.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->

## Despiking

`Despike` flags spikes as a mask and never removes a point or replaces a value. Record replicate
scans of every condition: a spike is absent from the other scans, so comparing them is the
reliable way to tell a spike from a narrow real feature, and no single-scan filter can do that.
`Hampel` (a global noise floor of 1.4826 times the MAD of the first differences over the square
root of 2, threshold `k = 6`, `window_x` the full window in axis units) is the recommended method
and warns of nothing. `RunningMedian`, `Tukey3RS3R` and `RobustWhittaker` flag the distance from a
reference curve on a uniform axis, need every point usable, and each adds one warning to the
report naming the method.
