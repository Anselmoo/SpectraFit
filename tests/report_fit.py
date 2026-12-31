"""Synthetic fits for the report tests: one real fit through spectrafit-core and hand-built results.

The real fit is a Gaussian peak on a linear background with known truth and a fixed seed.
The hand-built results need no engine and reach the cases a good fit does not: a fixed
parameter, a missing or zero sigma, a parameter at a bound, a failed stationarity check and a
masked point with no value.
"""

import functools
import math

import numpy as np
from tests.uncertainty_fixtures import uncertainty_for_cells

from spectrafit.assess.audit import single_request_audit
from spectrafit.assess.lenses.residuals import (
    DEFAULT_THRESHOLDS,
    JarqueBera,
    LjungBox,
    QQPair,
    ResidualDiagnostics,
)
from spectrafit.fitting import FitData, FitRequest, TrfSettings, fit_spectrum
from spectrafit.fitting.sigma_policy import parameter_sigmas
from spectrafit.fitting.types import (
    ActiveBound,
    EngineInfo,
    EngineOutcome,
    FitResult,
    StationarityCheck,
    StationarityWarning,
)
from spectrafit.model.components import (
    FitModel,
    FittedParameter,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    qualified,
)
from spectrafit.report.model import (
    DoorMetadata,
    FitStatistics,
    ParameterRow,
    Provenance,
    Report,
    ReportWarning,
)

SEED = 20261117
NOISE = 0.5
PEAK = GaussianPeak(
    id="g",
    amplitude=ParameterSpec(value=30.0, min=0.0),
    center=ParameterSpec(value=709.0, min=700.0, max=720.0),
    sigma=ParameterSpec(value=2.0, min=0.05),
)
BACKGROUND = LinearBackground(
    id="bg",
    slope=ParameterSpec(value=0.0),
    intercept=ParameterSpec(value=0.0),
)
AMPLITUDE = qualified(PEAK, "amplitude")
CENTER = qualified(PEAK, "center")
SIGMA = qualified(PEAK, "sigma")
SLOPE = qualified(BACKGROUND, "slope")
INTERCEPT = qualified(BACKGROUND, "intercept")
TRUTH = {AMPLITUDE: 50.0, CENTER: 710.0, SIGMA: 1.2, SLOPE: 0.2, INTERCEPT: -135.0}
UNITS = {AMPLITUDE: "counts", CENTER: "eV", SIGMA: "eV", SLOPE: "counts/eV", INTERCEPT: "counts"}


def model() -> FitModel:
    """Build a Gaussian on a free linear background, started away from the truth.

    Returns:
        FitModel: Two components, five free parameters.
    """
    return FitModel(components=(PEAK, BACKGROUND))


@functools.cache
def gaussian_request() -> FitRequest:
    """Build the request of a seeded synthetic Gaussian peak on a line, sigma on the data.

    No point is masked, so the request has no NaN and survives a JSON round trip unchanged.

    Returns:
        FitRequest: Model, data and solver; cached, so every caller shares one request.
    """
    x = np.linspace(700.0, 720.0, 81)
    t = TRUTH
    clean = t[AMPLITUDE] * np.exp(-0.5 * ((x - t[CENTER]) / t[SIGMA]) ** 2)
    clean += t[SLOPE] * x + t[INTERCEPT]
    y = clean + np.random.default_rng(SEED).normal(0.0, NOISE, x.size)
    data = FitData(
        x=tuple(float(v) for v in x),
        y=tuple(float(v) for v in y),
        sigma=(NOISE,) * x.size,
        axis_unit="eV",
        value_unit="counts",
    )
    return FitRequest(model=model(), data=data, settings=TrfSettings())


@functools.cache
def gaussian_fit() -> FitResult:
    """Fit the seeded synthetic Gaussian peak on a line with spectrafit-core.

    Returns:
        FitResult: A converged fit of `gaussian_request`; cached, so every test of a module
            shares one fit.
    """
    return fit_spectrum(gaussian_request())


def hand_built(  # noqa: PLR0913  # one switch per edge case the tests need
    parameters: tuple[FittedParameter, ...],
    *,
    active: tuple[ActiveBound, ...] = (),
    passed: bool = True,
    dof: int = 3,
    masked_nan: bool = False,
    message: str = "converged",
) -> FitResult:
    """Build a result without an engine.

    Args:
        parameters (tuple[FittedParameter, ...]): The cells the outcome lists.
        active (tuple[ActiveBound, ...]): Parameters at a bound.
        passed (bool): Whether the stationarity check passed; a failed one carries its warning.
        dof (int): Degrees of freedom of the outcome and the check.
        masked_nan (bool): Whether the data has a masked point with NaN value and sigma.
        message (str): The engine's termination message.

    Returns:
        FitResult: A result of a stub engine named ``stub``.
    """
    y = (1.0, math.nan if masked_nan else 2.0, 3.0, 4.0)
    sigma = (0.1, math.nan if masked_nan else 0.1, 0.1, 0.1)
    data = FitData(
        x=(0.0, 1.0, 2.0, 3.0),
        y=y,
        sigma=sigma,
        masked=(1,) if masked_nan else (),
        axis_unit="1",
        value_unit="1",
    )
    request = FitRequest(model=model(), data=data)
    outcome = EngineOutcome(
        engine=EngineInfo(name="stub", version="0.1"),
        success=True,
        message=message,
        parameters=parameters,
        rss=2.5,
        dof=dof,
        n_iterations=7,
        n_evaluations=40,
    )
    tau = 1e-6
    check = StationarityCheck(
        chi2=2.5,
        dof=dof,
        decrease_kind="delta_chi2",
        predicted_decrease=0.0 if passed else 1.0,
        gn_rel=0.0,
        realised_decrease=0.0,
        tau=tau,
        passed=passed,
        active=active,
    )
    warnings = (
        ()
        if passed
        else (
            StationarityWarning(
                predicted_decrease=1.0,
                realised_decrease=0.0,
                tau=tau,
                message="the endpoint is not stationary",
            ),
        )
    )
    uncertainty = uncertainty_for_cells(data, parameters, active)
    return FitResult(
        request=request,
        outcome=outcome,
        stationarity=check,
        warnings=warnings,
        uncertainty=uncertainty,
        sigmas=parameter_sigmas(outcome, uncertainty),
    )


PINNED_RESIDUALS = ResidualDiagnostics(
    status="computed",
    normalised="sigma",
    n_points=81,
    qq=(
        QQPair(theoretical=-1.5, sample=-1.25),
        QQPair(theoretical=0.0, sample=0.125),
        QQPair(theoretical=1.5, sample=2.5),
    ),
    qq_max_deviation=1.0,
    normality=JarqueBera(statistic=2.0, skewness=0.5, excess_kurtosis=0.25, p_value=math.exp(-1.0)),
    autocorrelation=LjungBox(lags=10, lag1=0.5, statistic=40.0, p_value=0.001),
    thresholds=DEFAULT_THRESHOLDS,
    flags=("AUTOCORRELATED",),
)
"""A hand-written residual section of the pinned report: three Q-Q pairs, one flag."""


def pinned_report(*, warning: bool = False) -> Report:
    """Build a small report whose every field is written out, so its renderings can be pinned.

    The title, one parameter text and the message carry characters that Markdown and HTML must
    escape; one parameter is fixed and sits at a bound, the other has a sigma.

    Args:
        warning (bool): Whether the report carries one warning.

    Returns:
        Report: A report of the ``cli`` door; its provenance names version ``2.0.0a1`` and a
            made-up request digest, so no installed version enters the text.
    """
    rows = (
        ParameterRow(
            name=AMPLITUDE,
            value=50.0,
            sigma=0.125,
            sigma_method="engine_covariance",
            vary=True,
            unit="counts",
            text="50.00 \u00b1 0.12 counts",
            dependency=0.25,
            dependency_text="0.25",
        ),
        ParameterRow(
            name=CENTER,
            value=710.5,
            vary=False,
            unit="eV",
            at_bound="lower",
            text="710.5 (\u03c3 not available: fixed) eV",
            dependency_withheld="fixed",
            dependency_text="not available (fixed)",
        ),
    )
    statistics = FitStatistics(
        n_points=81,
        n_varied=1,
        dof=5,
        rss=2.5,
        chi2=2.5,
        reduced_chi2=0.5,
        success=True,
        message="converged: <tol> & done",
        n_iterations=7,
        engine_name="stub",
        engine_version="0.1",
        stationarity_passed=True,
        predicted_decrease=0.0,
        tau=1e-06,
    )
    warnings = (
        (ReportWarning(kind="non_stationary_endpoint", message="the endpoint is not stationary"),)
        if warning
        else ()
    )
    return Report(
        title="Pinned <fit> | _report_",
        parameters=rows,
        statistics=statistics,
        warnings=warnings,
        residual_diagnostics=PINNED_RESIDUALS,
        audit=single_request_audit(),
        provenance=Provenance(
            request_digest="0123456789abcdef" * 4,
            engine_name="stub",
            engine_version="0.1",
            spectrafit_version="2.0.0a1",
            epoch=1,
        ),
        door=DoorMetadata(door="cli"),
    )
