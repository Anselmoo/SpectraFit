"""Coverage of the T0 and T1 95 % intervals of a fit without sigma, at small dof.

The case is a straight line ``y = a + b x`` at ``x = 0..7`` (n = 8, dof 6)
with Gaussian noise of unknown scale, 2000 seeded replicates. Without sigma the interval is
``estimate -+ t_dof(0.95) * sigma``; the T0 interval and the T1 profile interval must both cover
the truth inside the exact binomial 99.9 % band around 0.95, and the normal interval
``estimate -+ 1.96 * sigma`` (coverage ``P(|t_6| < 1.96)`` = 0.90) must not.
"""

import time

import numpy as np
from tests.binomial import binomial_band

from spectrafit.assess import profile_likelihood
from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.model.components import FitModel, LinearBackground, ParameterSpec, qualified
from spectrafit.project.uncertainty import (
    CovarianceScaling,
    IntervalEstimate,
    ParameterInterval,
    as_interval_estimate,
)

SEED = 20261122
N_REPLICATES = 2000
N_REPLICATES_MR = 600
BAND = 0.999
LEVEL = 0.95
INTERCEPT_TRUE, SLOPE_TRUE = 4.0, 1.3
NOISE_SD = 1.0
Z_95 = 1.959963984540054

_X = np.arange(8.0)
_LINE = LinearBackground(
    id="bg", slope=ParameterSpec(value=SLOPE_TRUE), intercept=ParameterSpec(value=INTERCEPT_TRUE)
)
_TRUTH = {qualified(_LINE, "slope"): SLOPE_TRUE, qualified(_LINE, "intercept"): INTERCEPT_TRUE}


def _covers(row: ParameterInterval) -> bool:
    assert row.lower is not None
    assert row.upper is not None
    return row.lower <= _TRUTH[row.name] <= row.upper


def _normal_covers(row: ParameterInterval) -> bool:
    assert row.sigma is not None
    return abs(row.estimate - _TRUTH[row.name]) <= Z_95 * row.sigma


def _counts(estimate: IntervalEstimate) -> dict[str, int]:
    return {row.name: int(_covers(row)) for row in estimate.parameters}


def _scaled_95_intervals_cover_and_the_normal_interval_does_not(n_replicates: int) -> None:
    """Check T0 and T1 inside the 99.9 % band around 0.95 and the normal interval below it.

    Args:
        n_replicates: Number of seeded replicates; the band widens as it shrinks, so it must stay
            large enough for the normal coverage 0.90 to fall outside the band.
    """
    rng = np.random.Generator(np.random.PCG64(SEED))
    model = FitModel(components=(_LINE,))
    scaling: CovarianceScaling = "scaled"
    t0_hits = dict.fromkeys(_TRUTH, 0)
    t1_hits = dict.fromkeys(_TRUTH, 0)
    normal_hits = dict.fromkeys(_TRUTH, 0)
    seconds = 0.0
    for _ in range(n_replicates):
        y = INTERCEPT_TRUE + SLOPE_TRUE * _X + rng.normal(0.0, NOISE_SD, _X.size)
        result = fit_spectrum(
            FitRequest(
                model=model, data=FitData(x=tuple(_X), y=tuple(y), axis_unit="1", value_unit="1")
            )
        )
        assert result.uncertainty.diagnostics.scaling == scaling
        t0 = as_interval_estimate(result.uncertainty, LEVEL)
        started = time.perf_counter()
        t1 = as_interval_estimate(profile_likelihood(result), LEVEL)
        seconds += time.perf_counter() - started
        for name, hit in _counts(t0).items():
            t0_hits[name] += hit
        for name, hit in _counts(t1).items():
            t1_hits[name] += hit
        for row in t0.parameters:
            normal_hits[row.name] += int(_normal_covers(row))
    lo, hi = binomial_band(n_replicates, LEVEL, BAND)
    for name in _TRUTH:
        assert lo <= t0_hits[name] <= hi, ("t0", name, t0_hits[name], (lo, hi))
        assert lo <= t1_hits[name] <= hi, ("t1", name, t1_hits[name], (lo, hi), seconds)
        assert not lo <= normal_hits[name] <= hi, ("normal", name, normal_hits[name], (lo, hi))


def test_scaled_95_intervals_cover_at_95_percent_in_600_replicates() -> None:
    """The short variant: property and band of the nightly one, 600 instead of 2000 replicates."""
    _scaled_95_intervals_cover_and_the_normal_interval_does_not(N_REPLICATES_MR)
