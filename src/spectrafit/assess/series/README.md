<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

Series assessments: quantification from a calibration series, multivariate analysis of a series of spectra and control charts of one scalar result over an ordered group key. `quantification.py` fits the calibration line and computes LOD/LOQ through one limit L = k * sigma / S, with the `ich` (default) and `currie` presets as data. The multivariate methods take one spectrum per row: `principal_components.py` is the PCA by the SVD of the centred matrix, `rank.py` the broken-stick count of significant components, `rotation.py` the varimax rotation of loadings and `clustering.py` k-means from given start centres; `_matrix.py` holds the input checks and the error they share. `control_charts.py` judges a result per group against a declared reference (3 sigma limits, a chi-squared consistency test), gives the individuals and moving-range limits once 20 groups exist, and derives the false-alarm and detection rates from its rule; the beamtime chart is its preset. Library functions only: nothing here is a step.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
series/
├── README.md
├── __init__.py
├── _matrix.py
├── clustering.py
├── control_charts.py
├── principal_components.py
├── quantification.py
├── rank.py
└── rotation.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->
