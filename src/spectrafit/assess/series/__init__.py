"""Series assessments: quantification, multivariate analysis and control charts.

`quantification` holds the calibration line and the LOD/LOQ presets, all through one
limit function L = k * sigma / S. The multivariate methods take a series as a matrix
with one spectrum per row on one common axis: `pca` gives its principal components,
`broken_stick_rank` the number of significant ones, `varimax` rotates their loadings, and `kmeans`
groups the spectra from given start centres. `control_chart` follows one scalar result over an
ordered group key from metadata, with `beamtime_chart` as its preset and `signal_rate` for its
false-alarm and detection rates. Every input they cannot judge is refused with
`SeriesError`. Library functions only: nothing here is a step.
"""

from spectrafit.assess.series._matrix import SeriesError
from spectrafit.assess.series.clustering import KMeansResult, kmeans
from spectrafit.assess.series.control_charts import (
    ChartRow,
    ControlChart,
    beamtime_chart,
    control_chart,
    signal_rate,
)
from spectrafit.assess.series.principal_components import PcaResult, pca
from spectrafit.assess.series.quantification import (
    DEFINITION,
    ICH,
    CalibrationError,
    LimitConstants,
    QuantificationSpec,
    calibration_curve,
    currie,
    detection_limits,
    limit,
    preset_constants,
)
from spectrafit.assess.series.rank import broken_stick_rank
from spectrafit.assess.series.rotation import VarimaxResult, varimax

__all__ = [
    "DEFINITION",
    "ICH",
    "CalibrationError",
    "ChartRow",
    "ControlChart",
    "KMeansResult",
    "LimitConstants",
    "PcaResult",
    "QuantificationSpec",
    "SeriesError",
    "VarimaxResult",
    "beamtime_chart",
    "broken_stick_rank",
    "calibration_curve",
    "control_chart",
    "currie",
    "detection_limits",
    "kmeans",
    "limit",
    "pca",
    "preset_constants",
    "signal_rate",
    "varimax",
]
