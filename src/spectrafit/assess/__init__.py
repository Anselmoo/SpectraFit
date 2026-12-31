"""The `assess` activity unit.

Steps of this unit live in this package, one module per step, and declare the unit;
`registered_steps()` discovers them and the MCP door names their tools `assess_<kind>`.
`to_datatree` exports an `UncertaintyResult` as an ArviZ-readable `xarray.DataTree`;
it needs the optional ``arviz`` extra. `t0_covariance` re-reads the T0 covariance of a fit under
an explicit scaling; `profile_likelihood` is the T1 bound-aware profile likelihood,
which refits the model at a grid of each parameter's values.
`compare_with_literature` lists fitted against published values per quantity. The
lenses in `spectrafit.assess.lenses` judge a stored fit without changing it: `residual_diagnostics`,
the parameter correlation of an ensemble or one fit,
`numeric_cross_check`, which measures each peak again over a chord baseline, and
`residual_spectrum`, the Welch PSD of the residuals. `calibration_curve` and
`detection_limits` in `spectrafit.assess.series` give the calibration line and LOD/LOQ through one
limit L = k * sigma / S with the `ich` (default) and `currie` presets. `pca`,
`broken_stick_rank`, `varimax` and `kmeans` there analyse a whole series of spectra, and
`control_chart` there follows one scalar result over beamtimes or any ordered group.
`audit_consistency` audits the runs of a bound project for method breaks (calibration,
normalisation, recipe, solver), each named by the two runs it splits, and the view step
`AuditConsistency` is its door entry; a report refuses an audit that does not
carry the current state digest with `StaleAuditError`. `run_budget` gives the uncertainty budget of
a run per quantity: what noise, calibration and the choice of background or model contribute, and
how the variants of a `VariantDesign` stand beside or inside the headline.
May import `spectrafit.fitting` and `spectrafit.project`.
"""

from spectrafit.assess.audit import ConsistencyAudit, StaleAuditError, audit_consistency
from spectrafit.assess.budget import (
    BudgetError,
    quantity_budget,
    run_budget,
    variant_estimates,
)
from spectrafit.assess.budget_types import (
    Calibration,
    InputCorrelation,
    InputQuantity,
    QuantitySources,
    SourceCorrelation,
    UncertaintyBudget,
    VariantDesign,
    VariantEstimate,
)
from spectrafit.assess.covariance import t0_covariance
from spectrafit.assess.datatree import ArvizExtraMissingError, to_datatree
from spectrafit.assess.lenses.correlation import (
    ensemble_correlation,
    ensemble_from_table,
    fit_correlation,
)
from spectrafit.assess.lenses.cross_check import (
    FittedQuantity,
    NumericCrossCheck,
    numeric_cross_check,
)
from spectrafit.assess.lenses.residual_spectrum import ResidualSpectrum, residual_spectrum
from spectrafit.assess.lenses.residuals import residual_diagnostics
from spectrafit.assess.literature import (
    LiteratureComparison,
    PublishedValue,
    compare_with_literature,
)
from spectrafit.assess.profile import profile_likelihood
from spectrafit.assess.series import (
    CalibrationError,
    ChartRow,
    ControlChart,
    LimitConstants,
    QuantificationSpec,
    SeriesError,
    beamtime_chart,
    broken_stick_rank,
    calibration_curve,
    control_chart,
    currie,
    detection_limits,
    kmeans,
    pca,
    signal_rate,
    varimax,
)
from spectrafit.project.uncertainty import UncertaintyError

__all__ = [
    "ArvizExtraMissingError",
    "BudgetError",
    "Calibration",
    "CalibrationError",
    "ChartRow",
    "ConsistencyAudit",
    "ControlChart",
    "FittedQuantity",
    "InputCorrelation",
    "InputQuantity",
    "LimitConstants",
    "LiteratureComparison",
    "NumericCrossCheck",
    "PublishedValue",
    "QuantificationSpec",
    "QuantitySources",
    "ResidualSpectrum",
    "SeriesError",
    "SourceCorrelation",
    "StaleAuditError",
    "UncertaintyBudget",
    "UncertaintyError",
    "VariantDesign",
    "VariantEstimate",
    "audit_consistency",
    "beamtime_chart",
    "broken_stick_rank",
    "calibration_curve",
    "compare_with_literature",
    "control_chart",
    "currie",
    "detection_limits",
    "ensemble_correlation",
    "ensemble_from_table",
    "fit_correlation",
    "kmeans",
    "numeric_cross_check",
    "pca",
    "profile_likelihood",
    "quantity_budget",
    "residual_diagnostics",
    "residual_spectrum",
    "run_budget",
    "signal_rate",
    "t0_covariance",
    "to_datatree",
    "variant_estimates",
    "varimax",
]
