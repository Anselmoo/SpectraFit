"""OSS-oracle tests of the profile likelihood.

`spectrafit.assess.profile_likelihood` profiles chi-squared parameter by parameter and reads the
intervals at `GATE_LEVELS` from the rises 1.0 and 3.8414588206941254 (chi-squared, one degree of
freedom) with sigma, and from ``t_dof(level) ** 2`` without (Student t). Its Sigma is the
half-width of the crossing at the rise 1.0 (method ``profile_likelihood``); a bound inside an
interval truncates it (``lower_at_bound`` or ``upper_at_bound``) and leaves
``NoSigma("at_bound")``; the result has ``NoCovariance("not_a_covariance_method")``.

Oracles (numpy 2.5.4 and scipy 1.18.1, BSD-3-Clause; the scipy engine of
``tests/oracle/engine_scipy.py``):

1. For a model linear in θ, chi-squared is exactly quadratic, so the profile interval is the
   Wald interval ``estimate ± z sigma`` with ``z = NormalDist().inv_cdf((1 + level) / 2)``.
   ``sigma`` comes from a numpy normal-equation oracle, ``inv(X^T W X)`` (absolute) with sigma
   and ``(RSS / dof) inv(X^T X)`` (scaled) without; ``z`` is the normal quantile with sigma and
   the Student t quantile with ``dof = n - 2`` without. Tolerance: relative <= 1e-6 on each
   half-width (``upper - estimate`` and ``estimate - lower``), the denominator being ``z sigma``;
   the true values keep every edge far from 0. Run with the default engine (spectrafit-core)
   and with the scipy oracle engine.
2. A lower bound 0.5 sigma inside the 68 % Wald edge truncates both intervals at the bound.
3. A coverage smoke test on a straight line: N = 100 seeded replicates, counts inside exact
   binomial 99.9 % bands. The coverage gate (`spectrafit.synthetic.gate`, N = 500 or 2000)
   is a separate check, not this test.

Every fit used is checked stationary by the SpectraFit 2 check (``FitResult.stationarity``,
tau 1e-3), not by the engine's success flag alone.
"""

import math
from collections.abc import Callable
from statistics import NormalDist

import numpy as np
import numpy.typing as npt
import pytest
from tests.binomial import binomial_band
from tests.oracle.engine_scipy import ScipyEngine

from spectrafit.assess import profile_likelihood
from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum
from spectrafit.fitting.engine import Engine
from spectrafit.model.components import FitModel, LinearBackground, ParameterSpec, qualified
from spectrafit.project.uncertainty import (
    GATE_LEVELS,
    Interval,
    NoCovariance,
    NoSigma,
    ParameterUncertainty,
    Sigma,
    UncertaintyResult,
    coverage_quantile,
)

type Matrix = npt.NDArray[np.float64]

WALD_REL = 1e-6
"""Relative tolerance of a profile half-width against ``z sigma`` for a linear model."""

THRESHOLDS = (1.0, 3.8414588206941254)
"""The chi-squared rises of `GATE_LEVELS`."""

SEED_WALD = 20261121
SEED_COVERAGE = 4242
N_COVERAGE = 100
"""Replicates of the smoke test; the coverage gate has its own N = 500 or 2000."""

BAND = 0.999
"""Two-sided probability of the exact binomial band."""

SLOPE_TRUE, INTERCEPT_TRUE = 1.3, 4.0

ENGINES: dict[str, Callable[[], Engine | None]] = {
    "core": lambda: None,
    "scipy": ScipyEngine,
}
"""The engine of fit and profile; None is the default (spectrafit-core)."""


def _line(*, intercept_min: float | None = None) -> tuple[FitModel, str, str]:
    bg = LinearBackground(
        id="bg",
        slope=ParameterSpec(value=SLOPE_TRUE),
        intercept=ParameterSpec(value=INTERCEPT_TRUE, min=intercept_min),
    )
    return FitModel(components=(bg,)), qualified(bg, "slope"), qualified(bg, "intercept")


def _data(x: Matrix, sigma: Matrix, *, seed: int, weighted: bool) -> FitData:
    rng = np.random.Generator(np.random.PCG64(seed))
    y = SLOPE_TRUE * x + INTERCEPT_TRUE + rng.normal(0.0, 1.0, x.size) * sigma
    return FitData(
        x=tuple(x),
        y=tuple(y),
        sigma=tuple(sigma) if weighted else None,
        axis_unit="1",
        value_unit="1",
    )


def _wald_sd(data: FitData) -> tuple[float, float]:
    """Return the oracle's (slope, intercept) standard errors of a weighted straight line."""
    x, y = np.asarray(data.x), np.asarray(data.y)
    design = np.column_stack([x, np.ones_like(x)])
    w = np.ones_like(x) if data.sigma is None else 1.0 / np.asarray(data.sigma) ** 2
    bread = np.linalg.inv(design.T @ (w[:, None] * design))
    theta = bread @ design.T @ (w * y)
    cov = bread
    if data.sigma is None:
        residual = y - design @ theta
        cov = bread * float(residual @ residual) / (x.size - 2)
    return float(math.sqrt(cov[0, 0])), float(math.sqrt(cov[1, 1]))


def _z(level: float) -> float:
    return NormalDist().inv_cdf((1.0 + level) / 2.0)


def _quantile(level: float, dof: int | None) -> float:
    """Return the normal quantile (``dof`` None) or the Student t quantile of a level."""
    return _z(level) if dof is None else coverage_quantile(level, "student_t", dof)


def _fit(model: FitModel, data: FitData, engine: Engine | None) -> FitResult:
    """Return a fit whose endpoint passed the stationarity check, not only the engine's flag."""
    result = fit_spectrum(FitRequest(model=model, data=data), engine=engine)
    assert result.stationarity.passed, (result.stationarity.gn_rel, result.stationarity.tau)
    return result


def _parameter(result: UncertaintyResult, name: str) -> ParameterUncertainty:
    (found,) = [p for p in result.parameters if p.name == name]
    return found


def _interval(parameter: ParameterUncertainty, level: float) -> Interval:
    (found,) = [i for i in parameter.intervals if math.isclose(i.level, level, abs_tol=1e-12)]
    return found


def _assert_profile_contract(result: UncertaintyResult) -> None:
    assert result.method == "t1_profile_likelihood"
    assert result.covariance == NoCovariance(reason="not_a_covariance_method")


def _assert_wald(parameter: ParameterUncertainty, sd: float, dof: int | None = None) -> None:
    """Assert both gate intervals are the Wald intervals and Sigma is the standard error.

    Args:
        parameter: The profiled parameter.
        sd: The oracle's standard error.
        dof: None for the normal quantile (sigma given); else the degrees of freedom of the
            Student t quantile (scaled fit).
    """
    for level in GATE_LEVELS:
        interval = _interval(parameter, level)
        half = _quantile(level, dof) * sd
        assert not interval.lower_at_bound
        assert not interval.upper_at_bound
        assert abs((interval.upper - parameter.estimate) - half) <= WALD_REL * half, level
        assert abs((parameter.estimate - interval.lower) - half) <= WALD_REL * half, level
    one_sigma = _interval(parameter, GATE_LEVELS[0])
    assert isinstance(parameter.sigma, Sigma)
    assert parameter.sigma.method == "profile_likelihood"
    if dof is None:
        assert parameter.sigma.value == pytest.approx(
            (one_sigma.upper - one_sigma.lower) / 2.0, rel=1e-12
        )
    assert parameter.sigma.value == pytest.approx(sd, rel=WALD_REL)


def test_gate_levels_and_thresholds_agree() -> None:
    """The thresholds are the chi-squared(1) quantiles of the gate levels: z^2."""
    for level, threshold in zip(GATE_LEVELS, THRESHOLDS, strict=True):
        assert _z(level) ** 2 == pytest.approx(threshold, rel=1e-12)


X_WALD = np.linspace(0.5, 9.5, 31)
SIGMA_WALD = 0.2 + 0.3 * (1.0 + np.sin(1.1 * X_WALD))


@pytest.mark.parametrize("weighted", [True, False], ids=["sigma", "no_sigma"])
@pytest.mark.parametrize("engine_id", sorted(ENGINES))
def test_profile_equals_wald_for_a_linear_model(engine_id: str, *, weighted: bool) -> None:
    """Relative <= 1e-6 on every half-width; absolute Wald with sigma, scaled without."""
    engine = ENGINES[engine_id]()
    model, slope, intercept = _line()
    data = _data(X_WALD, SIGMA_WALD, seed=SEED_WALD, weighted=weighted)
    result = _fit(model, data, engine)
    profile = profile_likelihood(result, engine=engine)
    _assert_profile_contract(profile)
    sd_slope, sd_intercept = _wald_sd(data)
    dof = None if weighted else X_WALD.size - 2
    _assert_wald(_parameter(profile, slope), sd_slope, dof)
    _assert_wald(_parameter(profile, intercept), sd_intercept, dof)


@pytest.mark.parametrize("engine_id", sorted(ENGINES))
def test_a_bound_inside_the_interval_truncates_it(engine_id: str) -> None:
    """A lower bound 0.5 sigma inside the 68 % edge: both lower edges at the bound, no Sigma.

    Symmetric x makes slope and intercept uncorrelated, so the slope's profile never meets the
    intercept's bound and stays the Wald interval; the intercept's upper edges stay Wald too.
    """
    engine = ENGINES[engine_id]()
    x = np.linspace(-5.0, 5.0, 31)
    sigma = np.full(x.size, 0.4)
    free, slope, intercept = _line()
    data = _data(x, sigma, seed=SEED_WALD, weighted=True)
    unbounded = _fit(free, data, engine)
    estimate = {p.name: p.value for p in unbounded.outcome.parameters}[intercept]
    sd_slope, sd_intercept = _wald_sd(data)
    bound = estimate - (1.0 - 0.5) * sd_intercept
    model, _, _ = _line(intercept_min=bound)
    result = _fit(model, data, engine)
    assert not result.stationarity.active  # the endpoint is inside the box
    profile = profile_likelihood(result, engine=engine)
    _assert_profile_contract(profile)

    truncated = _parameter(profile, intercept)
    assert truncated.sigma == NoSigma(reason="at_bound")
    for level in GATE_LEVELS:
        interval = _interval(truncated, level)
        assert interval.lower_at_bound
        assert not interval.upper_at_bound
        assert interval.lower == pytest.approx(bound, rel=0.0, abs=1e-9 * sd_intercept)
        half = _z(level) * sd_intercept
        assert abs((interval.upper - truncated.estimate) - half) <= WALD_REL * half, level
    _assert_wald(_parameter(profile, slope), sd_slope)


def test_binomial_band_is_exact() -> None:
    """The band of N = 100 at the gate levels; tails checked against the definition."""
    for level in GATE_LEVELS:
        lo, hi = binomial_band(N_COVERAGE, level, BAND)
        pmf = [
            math.comb(N_COVERAGE, k) * level**k * (1 - level) ** (N_COVERAGE - k)
            for k in range(N_COVERAGE + 1)
        ]
        tail = (1.0 - BAND) / 2.0
        assert sum(pmf[:lo]) <= tail < sum(pmf[: lo + 1])
        assert sum(pmf[hi + 1 :]) <= tail < sum(pmf[hi:])


def test_profile_coverage_smoke() -> None:
    """Straight line, known sigma, PCG64 seed 4242, N = 100: counts inside 99.9 % bands.

    A smoke test only (budget: under 10 s); the coverage gate (N = 500 or 2000) is a
    separate check. Only the slope is profiled (``names``).
    """
    x = np.linspace(0.0, 10.0, 21)
    sigma = np.full(x.size, 0.5)
    model, slope, _ = _line()
    rng = np.random.Generator(np.random.PCG64(SEED_COVERAGE))
    hits = dict.fromkeys(GATE_LEVELS, 0)
    for _ in range(N_COVERAGE):
        y = SLOPE_TRUE * x + INTERCEPT_TRUE + rng.normal(0.0, 1.0, x.size) * sigma
        data = FitData(x=tuple(x), y=tuple(y), sigma=tuple(sigma), axis_unit="1", value_unit="1")
        result = _fit(model, data, None)
        profile = profile_likelihood(result, names=(slope,))
        parameter = _parameter(profile, slope)
        for level in GATE_LEVELS:
            interval = _interval(parameter, level)
            hits[level] += int(interval.lower <= SLOPE_TRUE <= interval.upper)
    for level in GATE_LEVELS:
        lo, hi = binomial_band(N_COVERAGE, level, BAND)
        assert lo <= hits[level] <= hi, (level, hits[level], (lo, hi))
