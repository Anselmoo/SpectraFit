"""Background fitted by spectrafit-core and by the scipy oracle.

Two parts, each fitted once with the default engine (spectrafit-core) and once with the
open-source oracle engine of `tests/oracle/engine_scipy.py` (`scipy.optimize.least_squares`,
trf, analytic numpy Jacobians; scipy, BSD-3-Clause; the installed version is in
`ScipyEngine().info`). The two engines share no code.

The default joint fit: the synthetic step-plus-peak gate cases E1 (arctan edge) and E2 (erfc edge)
of `spectrafit.synthetic.gate`, each a linear background, an edge and a Gaussian pre-edge on 401
points, replicate 0 with its gate start, fitted through the product path `spectrafit.build_report`
with and without the true sigma. Their linear background is already a background component of the
FitModel, with the default `ParameterSpec`, so nothing is added. The background parameters are the
parameters of the components whose role is ``background``; every one of them is free in the request
and in the report, except a quadratic background's centre that the model fixes on purpose (none in
E1 or E2), and each report value lies within 0.01 of its standard error of the oracle's value at the
same data, model and start. Measured on arm64 macOS with scipy 1.18.1 and an earlier
spectrafit-core: at most 5.3e-7 SE on a background parameter (E1, intercept) and 4.4e-6 SE on any
parameter.

The variant designs: `fit_background_variants` is run on seeded synthetic spectra with a
known truth.

Cases, every one with a known constant sigma on a sloped background ``intercept + slope * x``:

- ``one_peak``: one Gaussian (5, 0.3, 1.2) on ``1 + 0.05 x``, 201 points on [-10, 10],
  sigma 0.02, seed 20261122; variants ``constant`` (wrong form) and ``linear`` (true form).
- ``two_peaks``: Gaussians (10, 30, 8) and (6, 65, 3) on ``1 + 0.02 x``, 201 points on
  [0, 100], sigma 0.1, seed 20261123; variants ``constant``, ``linear`` and ``quadratic``,
  three, so that the sample SD (divisor ``n - 1``) is not the two-variant special case. The
  vertex of the quadratic is held at x = 50: with a free vertex a straight background is the
  limit vertex -> infinity, curvature -> 0, the problem is degenerate (core ran to its budget,
  reported no success and failed the check; the oracle's covariance was refused as
  asymmetric), and engines are compared only where both end stationary.
- ``control``: the ``one_peak`` data with two true-form variants that differ only in their
  start values; its spread measures what fitting alone adds.

Tolerances, fixed before the assertions were written:

- Engine agreement: ``|theta_core - theta_scipy| <= 0.01`` standard errors on
  every peak parameter, where both engines end stationary and interior (no active bound).
  Measured on arm64 macOS with spectrafit-core 0.1.3, scipy 1.18.1, numpy 2.5.4: at most
  7.9e-4 SE (``two_peaks``, ``quadratic``, ``g1`` width); the true-form variants agree to
  1e-6 SE. The bound holds as measured, not by construction: core stops at a relative chi2
  change of 1e-8, which bounds its distance from the optimum only by ``sqrt(1e-8 * chi2)``
  SE, above 0.01 SE once chi2 > 1e4 (``one_peak``, ``constant``: chi2 = 41668). Standard
  errors agree to a relative 1e-4 (measured at most 2.8e-6).
- Recovery: the true-form variant lies within 3 standard errors of the truth for every peak
  parameter (measured at most 2.1 SE).
- Spreads: mean, minimum, maximum and sample SD are recomputed with numpy (``ddof=1``) from
  the per-variant values; agreement to rounding (relative 1e-12, plus 16 ulp of the largest
  value for an SD near zero).

Tolerance class: threshold assertions, not bitwise pins, so they hold across
platform classes; the 0.01 SE agreement bound is looser than the 1e-3 SE bound across platform
classes, which these engines meet here with a margin of only 1.3.

The success flag of either engine is never the evidence: every claim of a stationary endpoint
asserts the stationarity check of `fit_spectrum`, and one case makes the engine
claim success at a non-stationary endpoint.
"""

import math
from collections.abc import Mapping
from functools import cache
from typing import Literal

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict
from tests.oracle.engine_scipy import ScipyEngine

import spectrafit as sf
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.derived import DERIVED_QUANTITIES
from spectrafit.fitting.engine import Engine, Vector
from spectrafit.fitting.run import BackgroundVariantFit, fit_background_variants, fit_spectrum
from spectrafit.fitting.types import (
    EngineInfo,
    EngineOutcome,
    FitData,
    FitError,
    FitRequest,
    FitResult,
)
from spectrafit.fitting.values import values_of
from spectrafit.model.background import (
    BackgroundVariant,
    BackgroundVariants,
    ExcludedVariant,
    QuantitySpread,
)
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    FittedParameter,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    PeakParams,
    QuadraticBackground,
    component_parameters,
    qualified,
)
from spectrafit.report.model import ParameterRow, Report
from spectrafit.synthetic.gate import CaseName as GateCaseName
from spectrafit.synthetic.gate import Scaling, case_request

type CaseName = Literal["one_peak", "two_peaks", "control"]
"""The seeded designs of this module."""

type EngineName = Literal["core", "scipy"]
"""spectrafit-core or the scipy oracle."""

type PeakField = Literal["amplitude", "center", "sigma"]
"""A parameter of a Gaussian peak."""

PEAK_FIELDS: tuple[PeakField, ...] = ("amplitude", "center", "sigma")
AGREEMENT_SE = 0.01
STDERR_RTOL = 1e-4
RECOVERY_SE = 3.0
STALL_SE = 10.0
SPREAD_RTOL = 1e-12
SPREAD_ULPS = 16.0
ONE_PEAK_SEED = 20261122
TWO_PEAKS_SEED = 20261123
TRUE_FORM = "linear"
WRONG_FORM = "constant"
EPS = float(np.finfo(np.float64).eps)


class PeakTruth(BaseModel):
    """The true parameters of one synthetic Gaussian.

    Attributes:
        amplitude (float): Peak height.
        center (float): Peak position.
        sigma (float): Standard deviation of the Gaussian.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    amplitude: float
    center: float
    sigma: float


class Case(BaseModel):
    """A seeded design with the data it is fitted to and the truth behind the data.

    Attributes:
        design (BackgroundVariants): The peaks and the background variants.
        data (FitData): The synthetic spectrum with its sigma.
        peaks (tuple[GaussianPeak, ...]): The peak components of the design, in model order.
        truths (tuple[PeakTruth, ...]): The truth of each peak, in the same order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    design: BackgroundVariants
    data: FitData
    peaks: tuple[GaussianPeak, ...]
    truths: tuple[PeakTruth, ...]


def _gaussian(x: Vector, truth: PeakTruth) -> Vector:
    """Evaluate a true Gaussian with numpy.

    Args:
        x (Vector): Abscissa.
        truth (PeakTruth): Height, position and width.

    Returns:
        Vector: ``A * exp(-((x - c) / s)**2 / 2)``.
    """
    return truth.amplitude * np.exp(-0.5 * ((x - truth.center) / truth.sigma) ** 2)


def _spectrum(
    x: Vector, truths: tuple[PeakTruth, ...], background: Vector, noise: float, seed: int
) -> FitData:
    """Build seeded data: the true peaks on a background plus Gaussian noise of known sigma.

    Args:
        x (Vector): Abscissa.
        truths (tuple[PeakTruth, ...]): The true peaks.
        background (Vector): The true background at ``x``.
        noise (float): Standard deviation of the noise, also passed as sigma.
        seed (int): Seed of the noise generator.

    Returns:
        FitData: The spectrum with a constant sigma.
    """
    y = background + sum((_gaussian(x, t) for t in truths), np.zeros_like(x))
    y = y + np.random.default_rng(seed).normal(0.0, noise, x.size)
    return FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(noise,) * x.size,
        axis_unit="1",
        value_unit="1",
    )


def _peak(component_id: str, start: PeakTruth) -> GaussianPeak:
    """Return a free Gaussian peak with a non-negative height and a positive width.

    Args:
        component_id (str): Component id.
        start (PeakTruth): Start values.

    Returns:
        GaussianPeak: The peak.
    """
    return GaussianPeak(
        id=component_id,
        amplitude=ParameterSpec(value=start.amplitude, min=0.0),
        center=ParameterSpec(value=start.center),
        sigma=ParameterSpec(value=start.sigma, min=0.1),
    )


def _linear(name: str, slope: float, intercept: float) -> BackgroundVariant:
    """Return a variant with a free linear background.

    Args:
        name (str): Variant name.
        slope (float): Start slope.
        intercept (float): Start intercept.

    Returns:
        BackgroundVariant: The variant.
    """
    background = LinearBackground(
        id="bg", slope=ParameterSpec(value=slope), intercept=ParameterSpec(value=intercept)
    )
    return BackgroundVariant(name=name, components=(background,))


def _constant() -> BackgroundVariant:
    """Return the variant with a free constant background, the wrong form here.

    Returns:
        BackgroundVariant: The variant named ``constant``.
    """
    return BackgroundVariant(
        name=WRONG_FORM, components=(ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),)
    )


def _quadratic() -> BackgroundVariant:
    """Return the variant with a parabola whose vertex is held at x = 50, a wrong form.

    Returns:
        BackgroundVariant: The variant named ``quadratic``.
    """
    background = QuadraticBackground(
        id="bg",
        amplitude=ParameterSpec(value=0.0),
        center=ParameterSpec(value=50.0, vary=False),
        offset=ParameterSpec(value=1.0),
    )
    return BackgroundVariant(name="quadratic", components=(background,))


@cache
def _case(name: CaseName) -> Case:
    """Build one seeded case.

    Args:
        name (CaseName): Which case.

    Returns:
        Case: Design, data, peaks and truth.
    """
    if name == "two_peaks":
        truths = (
            PeakTruth(amplitude=10.0, center=30.0, sigma=8.0),
            PeakTruth(amplitude=6.0, center=65.0, sigma=3.0),
        )
        peaks = (
            _peak("g1", PeakTruth(amplitude=8.0, center=31.0, sigma=7.0)),
            _peak("g2", PeakTruth(amplitude=5.0, center=64.0, sigma=2.5)),
        )
        x = np.linspace(0.0, 100.0, 201)
        data = _spectrum(x, truths, 1.0 + 0.02 * x, 0.1, TWO_PEAKS_SEED)
        variants = (_constant(), _linear(TRUE_FORM, 0.0, 0.0), _quadratic())
    else:
        truths = (PeakTruth(amplitude=5.0, center=0.3, sigma=1.2),)
        peaks = (_peak("g1", PeakTruth(amplitude=4.0, center=0.0, sigma=1.0)),)
        x = np.linspace(-10.0, 10.0, 201)
        data = _spectrum(x, truths, 1.0 + 0.05 * x, 0.02, ONE_PEAK_SEED)
        variants = (
            (_linear(TRUE_FORM, 0.0, 0.0), _linear("linear_far_start", 0.2, 3.0))
            if name == "control"
            else (_constant(), _linear(TRUE_FORM, 0.0, 0.0))
        )
    design = BackgroundVariants(base=FitModel(components=peaks), variants=variants)
    return Case(design=design, data=data, peaks=peaks, truths=truths)


def _engine(name: EngineName) -> Engine | None:
    """Return the engine to pass to `fit_background_variants`.

    Args:
        name (EngineName): Which engine.

    Returns:
        Engine | None: The scipy oracle, or None for the default spectrafit-core.
    """
    return ScipyEngine() if name == "scipy" else None


@cache
def _fit(case: CaseName, engine: EngineName) -> BackgroundVariantFit:
    """Fit a case with one engine, once per test session.

    Args:
        case (CaseName): Which case.
        engine (EngineName): Which engine.

    Returns:
        BackgroundVariantFit: Every variant fit and the spreads.
    """
    chosen = _case(case)
    return fit_background_variants(chosen.design, chosen.data, engine=_engine(engine))


def _cells(view: PeakParams[FittedParameter]) -> tuple[tuple[PeakField, FittedParameter], ...]:
    """List the three fitted cells of a peak with their parameter names.

    Args:
        view (PeakParams[FittedParameter]): The typed view from `values_of`.

    Returns:
        tuple[tuple[PeakField, FittedParameter], ...]: Amplitude, center and width cells.
    """
    return (("amplitude", view.amplitude), ("center", view.center), ("sigma", view.sigma))


def _true_value(truth: PeakTruth, field: PeakField) -> float:
    """Return one true parameter.

    Args:
        truth (PeakTruth): The truth of a peak.
        field (PeakField): Which parameter.

    Returns:
        float: Its true value.
    """
    return {"amplitude": truth.amplitude, "center": truth.center, "sigma": truth.sigma}[field]


def _stderr(cell: FittedParameter) -> float:
    """Return the standard error of a fitted cell, which every case here must have.

    Args:
        cell (FittedParameter): A free fitted parameter.

    Returns:
        float: Its standard error, positive.
    """
    assert cell.engine_sigma is not None
    assert cell.engine_sigma > 0.0
    return cell.engine_sigma


def _variant(fit: BackgroundVariantFit, name: str) -> FitResult:
    """Return the fit of one variant by name.

    Args:
        fit (BackgroundVariantFit): The fitted design.
        name (str): Variant name.

    Returns:
        FitResult: That variant's fit.
    """
    (result,) = [v.result for v in fit.variants if v.name == name]
    return result


def _spreads(fit: BackgroundVariantFit) -> Mapping[str, QuantitySpread]:
    """Index the spreads by quantity name.

    Args:
        fit (BackgroundVariantFit): The fitted design.

    Returns:
        Mapping[str, QuantitySpread]: Qualified name to spread.
    """
    return {s.name: s for s in fit.spreads}


@pytest.mark.parametrize("engine", ["core", "scipy"])
@pytest.mark.parametrize("case", ["one_peak", "two_peaks", "control"])
def test_every_variant_ends_stationary_and_interior_by_the_check(
    case: CaseName, engine: EngineName
) -> None:
    """The check of `fit_spectrum` passes on every variant with no active bound.

    Args:
        case (CaseName): Which case.
        engine (EngineName): Which engine.
    """
    fit = _fit(case, engine)
    assert [v.name for v in fit.variants] == [v.name for v in _case(case).design.variants]
    for variant in fit.variants:
        check = variant.result.stationarity
        assert check.passed, variant.name
        assert check.predicted_decrease <= check.tau
        assert check.decrease_kind == "delta_chi2"
        assert check.active == ()
    assert fit.warnings == ()


@pytest.mark.parametrize("case", ["one_peak", "two_peaks", "control"])
def test_core_and_the_oracle_agree_on_every_background_variant_within_a_hundredth_of_an_se(
    case: CaseName,
) -> None:
    """Per variant and peak parameter: values within 0.01 SE, standard errors within 1e-4.

    Args:
        case (CaseName): Which case.
    """
    core, oracle = _fit(case, "core"), _fit(case, "scipy")
    for ours, theirs in zip(core.variants, oracle.variants, strict=True):
        assert ours.name == theirs.name
        assert ours.result.stationarity.passed
        assert theirs.result.stationarity.passed
        for peak in _case(case).peaks:
            ours_cells = _cells(values_of(ours.result, peak))
            theirs_cells = _cells(values_of(theirs.result, peak))
            for (field, a), (_, b) in zip(ours_cells, theirs_cells, strict=True):
                se = _stderr(a)
                assert abs(a.value - b.value) <= AGREEMENT_SE * se, (ours.name, peak.id, field)
                assert _stderr(b) == pytest.approx(se, rel=STDERR_RTOL)


STEP_CASES: tuple[GateCaseName, ...] = ("E1", "E2")
"""The synthetic step-plus-peak gate cases: linear background, edge, Gaussian pre-edge."""


class BackgroundParameter(BaseModel):
    """One parameter of a background component of a model, as the request declares it.

    Attributes:
        name (str): Qualified name, ``<component id>.<parameter>``.
        spec (ParameterSpec): Start value, bounds and vary flag in the request.
        may_be_fixed (bool): The model may hold it fixed by design: only the centre of a
            quadratic background; every other one must be free.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    spec: ParameterSpec
    may_be_fixed: bool


def _background_parameters(model: FitModel) -> tuple[BackgroundParameter, ...]:
    """List the parameters of every component whose role is ``background``, in model order.

    Args:
        model (FitModel): The model of the request.

    Returns:
        tuple[BackgroundParameter, ...]: One entry per background parameter.
    """
    return tuple(
        BackgroundParameter(
            name=qualified(component, name),
            spec=spec,
            may_be_fixed=isinstance(component, QuadraticBackground) and name == "center",
        )
        for component in model.components
        if component.ROLE == "background"
        for name, spec in component_parameters(component)
    )


def _rows(report: Report) -> Mapping[str, ParameterRow]:
    """Index the parameter rows of a report by qualified name.

    Args:
        report (Report): The report.

    Returns:
        Mapping[str, ParameterRow]: Name to row.
    """
    return {row.name: row for row in report.parameters}


@pytest.mark.parametrize("scaling", ["absolute", "scaled"])
@pytest.mark.parametrize("case", STEP_CASES)
def test_core_and_the_scipy_oracle_agree_within_a_hundredth_of_a_standard_error(
    case: GateCaseName, scaling: Scaling
) -> None:
    """The default fit varies the background with the peaks and matches scipy within 0.01 SE.

    The gate request of replicate 0 goes through `spectrafit.build_report`, the notebook door
    of the fit. Every background parameter is free in the request and stays free in the
    report; a fixed one is allowed only where the model fixes it by design, and then the
    report shows it fixed because the request declared it so. Both engines end stationary
    with no warning, and each free background row sits within
    0.01 of its standard error of the scipy oracle's value for the same request.

    Args:
        case (GateCaseName): E1 or E2.
        scaling (Scaling): Absolute passes the true sigma, scaled none.
    """
    request = case_request(case, 0, scaling)
    background = _background_parameters(request.model)
    (component,) = [c for c in request.model.components if c.ROLE == "background"]
    assert isinstance(component, LinearBackground)
    expected = (qualified(component, "slope"), qualified(component, "intercept"))
    assert tuple(p.name for p in background) == expected
    for parameter in background:
        assert parameter.spec.vary or parameter.may_be_fixed, parameter.name
    report = sf.build_report(request=request, title=f"{case} default joint fit")
    oracle = fit_spectrum(request, engine=ScipyEngine())
    assert report.statistics.stationarity_passed
    told = ["reduced_chi2_unavailable"] if scaling == "scaled" else []
    assert [warning.kind for warning in report.warnings] == told
    assert oracle.stationarity.passed
    rows = _rows(report)
    theirs = {p.name: p.value for p in oracle.outcome.parameters}
    for parameter in background:
        row = rows[parameter.name]
        assert row.vary is parameter.spec.vary, parameter.name
        if not row.vary:
            continue
        assert row.at_bound is None, parameter.name
        assert row.sigma is not None, parameter.name
        assert row.sigma > 0.0, parameter.name
        assert abs(row.value - theirs[parameter.name]) <= AGREEMENT_SE * row.sigma, parameter.name


def _value_of(result: FitResult, name: str) -> float:
    """Return a fitted parameter or a derived quantity of a variant fit by name.

    Args:
        result (FitResult): The variant fit.
        name (str): ``<component id>.<parameter>`` or ``<component id>.<quantity>``.

    Returns:
        float: The value.
    """
    cells = {p.name: p.value for p in result.outcome.parameters}
    cells.update({d.name: d.value for d in result.derived if d.value is not None})
    return cells[name]


@pytest.mark.parametrize("engine", ["core", "scipy"])
@pytest.mark.parametrize("case", ["one_peak", "two_peaks", "control"])
def test_each_spread_is_the_numpy_mean_extremes_and_sample_sd_of_the_variant_values(
    case: CaseName, engine: EngineName
) -> None:
    """One spread per peak parameter, equal to numpy statistics of the per-variant values.

    With spectrafit-core, which derives each peak's height, area and FWHM, those follow the
    parameters with the same statistics; the scipy oracle engine derives none.

    Args:
        case (CaseName): Which case.
        engine (EngineName): Which engine.
    """
    fit = _fit(case, engine)
    peaks = _case(case).peaks
    expected_names = [qualified(peak, field) for peak in peaks for field in PEAK_FIELDS]
    derived_names = [f"{peak.id}.{q}" for peak in peaks for q in DERIVED_QUANTITIES]
    expected_names += derived_names if engine == "core" else []
    assert [s.name for s in fit.spreads] == expected_names
    spreads = _spreads(fit)
    for name in derived_names if engine == "core" else []:
        values = np.array([_value_of(v.result, name) for v in fit.variants])
        floor = SPREAD_ULPS * EPS * float(np.max(np.abs(values)))
        spread = spreads[name]
        assert (spread.min, spread.max) == (float(np.min(values)), float(np.max(values)))
        assert spread.mean == pytest.approx(float(np.mean(values)), rel=SPREAD_RTOL)
        assert spread.sd == pytest.approx(float(np.std(values, ddof=1)), rel=SPREAD_RTOL, abs=floor)
    for peak in peaks:
        per_variant = [_cells(values_of(v.result, peak)) for v in fit.variants]
        for index, field in enumerate(PEAK_FIELDS):
            values = np.array([cells[index][1].value for cells in per_variant])
            spread = spreads[qualified(peak, field)]
            floor = SPREAD_ULPS * EPS * float(np.max(np.abs(values)))
            assert spread.n_variants == len(fit.variants)
            assert spread.min == float(np.min(values))
            assert spread.max == float(np.max(values))
            assert spread.mean == pytest.approx(float(np.mean(values)), rel=SPREAD_RTOL)
            assert spread.sd == pytest.approx(
                float(np.std(values, ddof=1)), rel=SPREAD_RTOL, abs=floor
            )


@pytest.mark.parametrize("engine", ["core", "scipy"])
@pytest.mark.parametrize("case", ["one_peak", "two_peaks"])
def test_the_true_background_form_recovers_the_truth_within_three_standard_errors(
    case: CaseName, engine: EngineName
) -> None:
    """The linear variant, the form the data were made with, recovers every peak parameter.

    Args:
        case (CaseName): Which case.
        engine (EngineName): Which engine.
    """
    chosen = _case(case)
    result = _variant(_fit(case, engine), TRUE_FORM)
    assert result.stationarity.passed
    for peak, truth in zip(chosen.peaks, chosen.truths, strict=True):
        for field, cell in _cells(values_of(result, peak)):
            pull = (cell.value - _true_value(truth, field)) / _stderr(cell)
            assert abs(pull) <= RECOVERY_SE, (peak.id, field, pull)


@pytest.mark.parametrize("engine", ["core", "scipy"])
def test_the_wrong_background_form_offsets_each_peak_quantity_and_that_offset_is_the_spread(
    engine: EngineName,
) -> None:
    """With two variants the spread is the constant variant's offset from the linear one.

    The constant background misses the slope, so every peak quantity moves by more than 3 of
    its own standard errors from the truth while the linear variant stays within 3; the
    spread SD is that per-variant difference over sqrt(2), many times the noise-only spread
    of the control.

    Args:
        engine (EngineName): Which engine.
    """
    chosen = _case("one_peak")
    fit = _fit("one_peak", engine)
    control = _spreads(_fit("control", engine))
    spreads = _spreads(fit)
    (peak,), (truth,) = chosen.peaks, chosen.truths
    wrong = _cells(values_of(_variant(fit, WRONG_FORM), peak))
    right = _cells(values_of(_variant(fit, TRUE_FORM), peak))
    for (field, bad), (_, good) in zip(wrong, right, strict=True):
        true_value = _true_value(truth, field)
        assert abs(bad.value - true_value) > RECOVERY_SE * _stderr(bad), field
        assert abs(good.value - true_value) <= RECOVERY_SE * _stderr(good), field
        spread = spreads[qualified(peak, field)]
        difference = abs(bad.value - good.value)
        assert spread.sd > 0.0
        assert spread.sd == pytest.approx(difference / math.sqrt(2.0), rel=SPREAD_RTOL)
        assert spread.sd > 100.0 * control[qualified(peak, field)].sd, field


@pytest.mark.parametrize("engine", ["core", "scipy"])
def test_two_variants_of_the_true_form_have_no_spread_beyond_a_hundredth_of_a_standard_error(
    engine: EngineName,
) -> None:
    """Different start values, same background form: the spread is fitting noise only.

    Args:
        engine (EngineName): Which engine.
    """
    chosen = _case("control")
    fit = _fit("control", engine)
    spreads = _spreads(fit)
    (peak,) = chosen.peaks
    for field, cell in _cells(values_of(_variant(fit, TRUE_FORM), peak)):
        assert spreads[qualified(peak, field)].sd <= AGREEMENT_SE * _stderr(cell), field


class _ClaimsSuccessEngine:
    """spectrafit-core that moves the constant variant off its optimum and claims success.

    Every other variant is solved by core unchanged, and so is each drop-one refit (a
    request with a held peak centre): only the variant's own fit is stalled. For a model with a
    constant background the peak centre of core's endpoint is moved by `STALL_SE` of its
    standard errors and the outcome says ``success=True`` with a convergence message, so only
    the stationarity check can catch it. (A budget stop is no such case here: core stops this
    variant after one budget unit with ``success=False`` at an endpoint the check already calls
    stationary.)
    """

    def __init__(self) -> None:
        """Wrap a fresh core engine."""
        self._core = CoreEngine()

    @property
    def info(self) -> EngineInfo:
        """Return the wrapped engine's identity.

        Returns:
            EngineInfo: Name and version of spectrafit-core.
        """
        return self._core.info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate with core.

        Args:
            model (FitModel): The model.
            data (FitData): The abscissa.
            values (Mapping[str, float]): A value for every parameter.

        Returns:
            Vector: The model at ``data.x``.
        """
        return self._core.evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        """Solve with core; move a constant-background endpoint off its optimum, claim success.

        Args:
            request (FitRequest): Model, data and settings.

        Returns:
            EngineOutcome: Core's outcome, or the moved endpoint labelled as converged.
        """
        outcome = self._core.solve(request)
        components = request.model.components
        peaks = [c for c in components if isinstance(c, GaussianPeak)]
        if not any(isinstance(c, ConstantBackground) for c in components):
            return outcome
        if not all(c.center.vary for c in peaks):
            return outcome
        peak = peaks[0]
        centre = qualified(peak, "center")
        moved = tuple(
            p.model_copy(update={"value": p.value + STALL_SE * _stderr(p)})
            if p.name == centre
            else p
            for p in outcome.parameters
        )
        return outcome.model_copy(
            update={"parameters": moved, "success": True, "message": "converged_ftol"}
        )


def test_a_success_claim_at_a_non_stationary_endpoint_is_caught_by_the_check() -> None:
    """The engine's success flag is not trusted: the check fails, the fit names the variant.

    With two variants and one of them non-stationary, fewer than two are left for the
    spreads, so the fit refuses.
    """
    chosen = _case("one_peak")
    with pytest.raises(FitError, match="only 1 of 2 background variants") as caught:
        fit_background_variants(chosen.design, chosen.data, engine=_ClaimsSuccessEngine())
    assert f"left out as not at rest: {WRONG_FORM}" in str(caught.value)


def test_a_non_stationary_variant_is_left_out_of_every_spread_and_listed() -> None:
    """A stalled variant is left out: the spreads cover the two sound variants.

    Of three variants one is moved 10 SE off and claims success; the spreads are numpy's
    statistics over the other two, and each lists the stalled one.
    """
    chosen = _case("two_peaks")
    fit = fit_background_variants(chosen.design, chosen.data, engine=_ClaimsSuccessEngine())
    stalled = _variant(fit, WRONG_FORM)
    assert stalled.outcome.success is True
    assert stalled.stationarity.passed is False
    assert stalled.stationarity.predicted_decrease > stalled.stationarity.tau
    assert [(w.kind, w.variant) for w in fit.warnings] == [("variant_non_stationary", WRONG_FORM)]
    assert "left out of the spread" in fit.warnings[0].message
    sound = [v.name for v in fit.variants if v.name != WRONG_FORM]
    assert len(sound) == 2
    honest = _fit("two_peaks", "core")
    listed = (ExcludedVariant(variant=WRONG_FORM),)
    for spread in fit.spreads:
        values = np.array([_value_of(_variant(honest, n), spread.name) for n in sound])
        assert spread.n_variants == 2
        assert spread.excluded == listed
        assert (spread.min, spread.max) == (float(values.min()), float(values.max()))
        assert spread.mean == pytest.approx(float(values.mean()), rel=SPREAD_RTOL)
        assert spread.sd == pytest.approx(
            float(np.std(values, ddof=1)), rel=SPREAD_RTOL, abs=SPREAD_ULPS * EPS
        )


BOUNDED_SLOPE_MAX = 0.03
"""Below the true slope 0.05 of the one-peak case, so the bounded variant ends at its bound."""


@pytest.mark.parametrize("engine", ["core", "scipy"])
def test_a_bound_active_variant_agrees_between_core_and_the_oracle(engine: EngineName) -> None:
    """A slope pinned at its upper bound: both engines stop there and agree within 0.01 SE.

    At an active bound too the check names the bound, passes, and the peak
    values of core and the scipy oracle differ by at most 0.01 of core's standard error.

    Args:
        engine (EngineName): The engine whose check result is asserted.
    """
    chosen = _case("one_peak")
    bounded = BackgroundVariant(
        name="linear_bounded",
        components=(
            LinearBackground(
                id="bg",
                slope=ParameterSpec(value=0.0, max=BOUNDED_SLOPE_MAX),
                intercept=ParameterSpec(value=0.0),
            ),
        ),
    )
    design = BackgroundVariants(
        base=chosen.design.base, variants=(_linear(TRUE_FORM, 0.0, 0.0), bounded)
    )
    core = fit_background_variants(design, chosen.data)
    oracle = fit_background_variants(design, chosen.data, engine=ScipyEngine())
    checked = core if engine == "core" else oracle
    check = _variant(checked, "linear_bounded").stationarity
    assert check.passed
    (background,) = bounded.components
    assert [(b.name, b.side) for b in check.active] == [(qualified(background, "slope"), "upper")]
    (peak,) = chosen.peaks
    for name in ("linear_bounded", TRUE_FORM):
        ours = _cells(values_of(_variant(core, name), peak))
        theirs = _cells(values_of(_variant(oracle, name), peak))
        for (field, a), (_, b) in zip(ours, theirs, strict=True):
            assert abs(a.value - b.value) <= AGREEMENT_SE * _stderr(a), (name, field)
