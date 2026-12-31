<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

Lenses: read-only views that judge a stored fit without changing it. `_residuals.py` forms the residual vector of a fit (masked points left out, ascending x, normalised by sigma or by_rms) and the runs test the residual lenses share. `residuals.py` is the residual diagnostics of every report (Q-Q pairs, Jarque-Bera, Ljung-Box, versioned thresholds); `correlation.py` the parameter correlation of a batch ensemble (Pearson matrix, bimodality) and of one fit (covariance ellipses). `residual_spectrum.py` holds the Welch PSD of the residuals and the cross spectral density of two fits' residuals, the only CSD in the package; `filter_response.py` the |H(f)| of every linear filtering step of a recipe on the freqz grid. A lens recomputes its verdict from the stored result at every call and never stores one; the Ljung-Box statistic and its level live in `fitting/autocorrelation.py`, where every fit is judged by them too. Imports `fit` and `project`.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
lenses/
├── README.md
├── __init__.py
├── _residuals.py
├── correlation.py
├── cross_check.py
├── filter_response.py
├── residual_spectrum.py
└── residuals.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->
