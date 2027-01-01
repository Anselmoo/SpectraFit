"""Both engines against each other and against the truth.

The scipy oracle (`tests/oracle/engine_scipy.py`) and the spectrafit-core adapter
(`spectrafit.fitting._core`) must agree on the model and recover known parameters.
Tolerances are those of the coverage gate:
|bias| <= 0.1 SD_emp, relative bias <= 1 % (the gate asks this above S/N 50; the peaks here
have 75), 68 % coverage in [0.64, 0.73], 95 % in [0.93, 0.97], pull SD in [0.90, 1.10].

Coverage, N and resolution. The default run uses N = 1000 seeded spectra per line shape and engine
(about 10 s for both shapes and both engines). Binomial standard errors at N = 1000: 68 % coverage
0.015 (band margins 0.04 and 0.05, i.e. 2.7 and 3.4 SE), 95 % coverage 0.0069 (margins 0.02, 2.9
SE); pull SD about 0.022 (margins 0.10, 4.5 SE); the mean has SE 0.032 SD_emp against the bias limit
0.1 SD_emp (3.2 SE). So every band is resolved at >= 2.7 SE. The full run (N = 10000, >= 8.6 SE)
runs when ``SPECTRAFIT_FULL_COVERAGE=1`` is set.

Metamorphic relations, one Hypothesis test each:

- scaling y and sigma by c scales amplitude, slope and intercept by c and leaves centre and
  width unchanged: `test_scaling_y_and_sigma_scales_the_linear_parameters`;
- permuting the component order leaves the fit unchanged:
  `test_component_order_does_not_change_the_fit`;
- the model is linear in each peak amplitude: `test_evaluate_is_linear_in_the_amplitude`.

Stopping-rule tolerance for the metamorphic relations, fixed before the first run: an engine
that stops when the relative χ² change falls below `tol` leaves each parameter within
``sqrt(tol * chi2)`` standard errors of the optimum (quadratic model); two such endpoints
differ by at most twice that. core: ``tol = 1e-8`` (its default); scipy oracle: ``1e-15``.
"""

import math
import os
from collections.abc import Sequence
from typing import assert_type

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict
from tests.oracle.engine_scipy import (
    ORACLE_TOLERANCE,
    STATIONARY_DECREASE,
    ScipyEngine,
    model_values,
    polish,
    with_values,
)
from tests.oracle.synthetic import SET_B_X, bounded_set_b, set_b_sigma, set_b_truth, width_at_bound

from spectrafit.fitting import (
    Engine,
    EngineInfo,
    EngineOutcome,
    FitData,
    FitRequest,
    TrfSettings,
)
from spectrafit.fitting._core import CoreEngine
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    LorentzianPeak,
    ParameterSpec,
    parameter_names,
)

type Vector = npt.NDArray[np.float64]
type PeakKind = type[GaussianPeak | LorentzianPeak]

ENGINES: tuple[Engine, ...] = (CoreEngine(), ScipyEngine())
ENGINE_IDS = ("core", "scipy")
CORE_TOLERANCE = TrfSettings().convergence_tolerance
FIT_SETTINGS = TrfSettings()

# ---------------------------------------------------------------- the port


def test_scipy_engine_satisfies_the_engine_port() -> None:
    engine: Engine = ScipyEngine()
    assert_type(engine.info, EngineInfo)
    assert engine.info.name == "scipy.optimize.least_squares"
    outcome = engine.solve(FitRequest(model=_peak_model(GaussianPeak, TRUE), data=_data(seed=0)))
    assert_type(outcome, EngineOutcome)
    assert [p.name for p in outcome.parameters] == list(parameter_names(_peak_model(GaussianPeak)))


def test_scipy_engine_leaves_fixed_parameters_out_of_the_covariance() -> None:
    model = _peak_model(GaussianPeak, TRUE, fixed=("bg.intercept",))
    outcome = ScipyEngine().solve(FitRequest(model=model, data=_data(seed=0)))
    by_name = {p.name: p for p in outcome.parameters}
    assert by_name["bg.intercept"].engine_sigma is None
    assert not by_name["bg.intercept"].vary
    assert by_name["bg.intercept"].value == TRUE["bg.intercept"]
    assert outcome.covariance is not None
    assert "bg.intercept" not in outcome.covariance.names
    assert outcome.dof == SPECTRUM_X.size - 4


def test_scipy_engine_scales_the_covariance_without_sigma() -> None:
    data = _data(seed=0)
    unweighted = FitData(x=data.x, y=data.y, axis_unit="1", value_unit="1")
    outcome = ScipyEngine().solve(FitRequest(model=_peak_model(GaussianPeak), data=unweighted))
    reference = CoreEngine().solve(FitRequest(model=_peak_model(GaussianPeak), data=unweighted))
    for ours, theirs in zip(outcome.parameters, reference.parameters, strict=True):
        assert ours.engine_sigma is not None
        assert theirs.engine_sigma is not None
        assert ours.engine_sigma == pytest.approx(theirs.engine_sigma, rel=1e-4)


@pytest.mark.parametrize("engine", ENGINES, ids=ENGINE_IDS)
def test_two_identical_solves_give_equal_outcomes(engine: Engine) -> None:
    # spectrafit-core 0.1.2 returns its parameter dict in a varying key order; the adapter
    # orders parameters by the model, so equal requests still give equal outcomes.
    case = bounded_set_b(3)
    request = FitRequest(model=case.model, data=case.data, settings=FIT_SETTINGS)
    first, second = engine.solve(request), engine.solve(request)
    assert first == second
    assert [p.name for p in first.parameters] == list(parameter_names(case.model))


# ---------------------------------------------------------------- line shapes against core

GRID = np.linspace(-100.0, 100.0, 801)
GRID_DATA = FitData(
    x=tuple(GRID.tolist()), y=tuple(np.zeros_like(GRID).tolist()), axis_unit="1", value_unit="1"
)


def _single(kind: PeakKind, amplitude: float, center: float, sigma: float) -> FitModel:
    peak = kind(
        id="p",
        amplitude=ParameterSpec(value=amplitude),
        center=ParameterSpec(value=center),
        sigma=ParameterSpec(value=sigma),
    )
    return FitModel(components=(peak,))


def _relative_gap(a: Vector, b: Vector) -> float:
    scale = max(float(np.max(np.abs(b))), np.finfo(np.float64).tiny)
    return float(np.max(np.abs(a - b))) / scale


@settings(max_examples=60, deadline=None)
@given(
    kind=st.sampled_from([GaussianPeak, LorentzianPeak]),
    amplitude=st.floats(-1e4, 1e4).filter(lambda a: abs(a) > 1e-6),
    center=st.floats(-80.0, 80.0),
    sigma=st.floats(0.05, 50.0),
)
def test_oracle_line_shapes_equal_core(
    kind: PeakKind, amplitude: float, center: float, sigma: float
) -> None:
    model = _single(kind, amplitude, center, sigma)
    values = {"p.amplitude": amplitude, "p.center": center, "p.sigma": sigma}
    ours = ScipyEngine().evaluate(model, GRID_DATA, values)
    core = CoreEngine().evaluate(model, GRID_DATA, values)
    assert _relative_gap(ours, core) <= 1e-12


@settings(max_examples=30, deadline=None)
@given(slope=st.floats(-1e3, 1e3), intercept=st.floats(-1e3, 1e3))
def test_oracle_linear_background_equals_core(slope: float, intercept: float) -> None:
    p = ParameterSpec(value=0.0)
    model = FitModel(components=(LinearBackground(id="bg", slope=p, intercept=p),))
    values = {"bg.slope": slope, "bg.intercept": intercept}
    ours = ScipyEngine().evaluate(model, GRID_DATA, values)
    core = CoreEngine().evaluate(model, GRID_DATA, values)
    assert float(np.max(np.abs(ours - core))) <= 1e-12 * max(1.0, float(np.max(np.abs(core))))


@settings(max_examples=30, deadline=None)
@given(c=st.floats(-1e3, 1e3))
def test_oracle_constant_background_equals_core(c: float) -> None:
    model = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),))
    ours = ScipyEngine().evaluate(model, GRID_DATA, {"bg.c": c})
    core = CoreEngine().evaluate(model, GRID_DATA, {"bg.c": c})
    assert ours.shape == core.shape == GRID.shape
    assert float(np.max(np.abs(ours - core))) <= 1e-12 * max(1.0, abs(c))


def test_lorentzian_convention_is_height_and_half_width() -> None:
    model = _single(LorentzianPeak, 2.0, 0.0, 3.0)
    data = FitData(x=(0.0, 3.0, -3.0), y=(0.0, 0.0, 0.0), axis_unit="1", value_unit="1")
    values = {"p.amplitude": 2.0, "p.center": 0.0, "p.sigma": 3.0}
    for engine in ENGINES:
        assert engine.evaluate(model, data, values).tolist() == pytest.approx([2.0, 1.0, 1.0])


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    engine=st.sampled_from(ENGINES),
    kind=st.sampled_from([GaussianPeak, LorentzianPeak]),
    amplitude=st.floats(-1e3, 1e3),
    factor=st.floats(-100.0, 100.0),
    shape=st.tuples(st.floats(-50.0, 50.0), st.floats(0.1, 20.0)),
)
def test_evaluate_is_linear_in_the_amplitude(
    engine: Engine, kind: PeakKind, amplitude: float, factor: float, shape: tuple[float, float]
) -> None:
    center, sigma = shape
    p = ParameterSpec(value=0.0)
    model = FitModel(
        components=(
            _single(kind, amplitude, center, sigma).components[0],
            LinearBackground(id="bg", slope=p, intercept=p),
        )
    )
    base = {"p.center": center, "p.sigma": sigma, "bg.slope": 0.3, "bg.intercept": -1.0}
    zero = engine.evaluate(model, GRID_DATA, {**base, "p.amplitude": 0.0})
    one = engine.evaluate(model, GRID_DATA, {**base, "p.amplitude": amplitude})
    scaled = engine.evaluate(model, GRID_DATA, {**base, "p.amplitude": factor * amplitude})
    expected = factor * (one - zero)
    scale = max(1.0, float(np.max(np.abs(expected))), float(np.max(np.abs(zero))))
    assert float(np.max(np.abs((scaled - zero) - expected))) <= 1e-12 * scale


# ---------------------------------------------------------------- noise-free recovery

SPECTRUM_X = np.linspace(0.0, 100.0, 201)
TRUE: dict[str, float] = {
    "p.amplitude": 100.0,
    "p.center": 50.0,
    "p.sigma": 5.0,
    "bg.slope": 0.05,
    "bg.intercept": 10.0,
}
START: dict[str, float] = {
    "p.amplitude": 80.0,
    "p.center": 51.5,
    "p.sigma": 6.0,
    "bg.slope": 0.04,
    "bg.intercept": 11.0,
}


def _peak_model(
    kind: PeakKind, values: dict[str, float] = START, fixed: Sequence[str] = ()
) -> FitModel:
    """Return a peak plus linear background with no bounds.

    Args:
        kind (PeakKind): Gaussian or Lorentzian.
        values (dict[str, float]): Start values.
        fixed (Sequence[str]): Qualified names held fixed.

    Returns:
        FitModel: p, bg.
    """

    def spec(name: str) -> ParameterSpec:
        return ParameterSpec(value=values[name], vary=name not in fixed)

    peak = kind(
        id="p", amplitude=spec("p.amplitude"), center=spec("p.center"), sigma=spec("p.sigma")
    )
    background = LinearBackground(id="bg", slope=spec("bg.slope"), intercept=spec("bg.intercept"))
    return FitModel(components=(peak, background))


def _truth(kind: PeakKind) -> Vector:
    return model_values(_peak_model(kind, TRUE), SPECTRUM_X, TRUE)


def _sigma(kind: PeakKind) -> Vector:
    return 0.2 + 0.01 * _truth(kind)


def _data(seed: int, kind: PeakKind = GaussianPeak, *, noise: bool = True) -> FitData:
    """Return a seeded spectrum: truth plus sigma-scaled normal noise.

    Args:
        seed (int): Seed of ``default_rng([2026, 11, seed])``.
        kind (PeakKind): Line shape.
        noise (bool): Whether to add noise.

    Returns:
        FitData: x, y and sigma (S/N at the peak 75).
    """
    sigma = _sigma(kind)
    y = _truth(kind)
    if noise:
        y = y + sigma * np.random.default_rng([2026, 11, seed]).standard_normal(SPECTRUM_X.size)
    return FitData(
        x=tuple(SPECTRUM_X.tolist()),
        y=tuple(y.tolist()),
        sigma=tuple(sigma.tolist()),
        axis_unit="1",
        value_unit="1",
    )


def _values(outcome: EngineOutcome) -> dict[str, float]:
    return {p.name: p.value for p in outcome.parameters}


@pytest.mark.parametrize("kind", [GaussianPeak, LorentzianPeak], ids=["gaussian", "lorentzian"])
def test_noise_free_recovery_by_both_engines(kind: PeakKind) -> None:
    data = _data(seed=0, kind=kind, noise=False)
    fitted = [
        _values(engine.solve(FitRequest(model=_peak_model(kind), data=data, settings=FIT_SETTINGS)))
        for engine in ENGINES
    ]
    for values in fitted:
        for name, true in TRUE.items():
            assert values[name] == pytest.approx(true, rel=1e-8), name
    core, oracle = fitted
    for name in TRUE:
        assert core[name] == pytest.approx(oracle[name], rel=1e-8), name


# ---------------------------------------------------------------- noisy recovery and coverage

Z68 = 1.0
Z95 = 1.959963984540054


class ParameterStats(BaseModel):
    """Recovery and coverage of one parameter over N seeded fits.

    Attributes:
        name (str): Qualified parameter name.
        n (int): Number of fits.
        bias_over_sd (float): ``(mean - true) / SD_emp``.
        relative_bias (float): ``(mean - true) / true``.
        coverage_68 (float): Fraction with ``|pull| <= 1``.
        coverage_95 (float): Fraction with ``|pull| <= 1.96``.
        pull_sd (float): SD of ``(estimate - true) / stderr``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    n: int
    bias_over_sd: float
    relative_bias: float
    coverage_68: float
    coverage_95: float
    pull_sd: float


def coverage_stats(
    engine: Engine, kind: PeakKind, n: int, start_seed: int = 0
) -> tuple[ParameterStats, ...]:
    """Fit ``n`` seeded spectra and return recovery and coverage per parameter.

    Starts are the true values times ``1 + 0.05 N(0, 1)``, drawn after the noise.

    Args:
        engine (Engine): The engine.
        kind (PeakKind): Line shape.
        n (int): Number of spectra.
        start_seed (int): First seed.

    Returns:
        tuple[ParameterStats, ...]: One per parameter, in `TRUE` order.

    Raises:
        AssertionError: If a fit reports failure or no standard error.
    """
    truth, sigma = _truth(kind), _sigma(kind)
    estimates: dict[str, list[float]] = {name: [] for name in TRUE}
    errors: dict[str, list[float]] = {name: [] for name in TRUE}
    for seed in range(start_seed, start_seed + n):
        rng = np.random.default_rng([2026, 11, seed])
        y = truth + sigma * rng.standard_normal(SPECTRUM_X.size)
        start = {name: v * (1.0 + 0.05 * float(rng.standard_normal())) for name, v in TRUE.items()}
        data = FitData(
            x=tuple(SPECTRUM_X.tolist()),
            y=tuple(y.tolist()),
            sigma=tuple(sigma.tolist()),
            axis_unit="1",
            value_unit="1",
        )
        outcome = engine.solve(
            FitRequest(model=_peak_model(kind, start), data=data, settings=FIT_SETTINGS)
        )
        if not outcome.success:
            message = f"seed {seed}: {outcome.message}"
            raise AssertionError(message)
        for p in outcome.parameters:
            if p.engine_sigma is None:
                message = f"seed {seed}: no stderr for {p.name}"
                raise AssertionError(message)
            estimates[p.name].append(p.value)
            errors[p.name].append(p.engine_sigma)
    out = []
    for name, true in TRUE.items():
        e = np.asarray(estimates[name])
        pull = (e - true) / np.asarray(errors[name])
        sd = float(np.std(e, ddof=1))
        bias = float(np.mean(e)) - true
        out.append(
            ParameterStats(
                name=name,
                n=n,
                bias_over_sd=bias / sd,
                relative_bias=bias / true,
                coverage_68=float(np.mean(np.abs(pull) <= Z68)),
                coverage_95=float(np.mean(np.abs(pull) <= Z95)),
                pull_sd=float(np.std(pull, ddof=1)),
            )
        )
    return tuple(out)


def _assert_release_bands(stats: Sequence[ParameterStats]) -> None:
    for s in stats:
        assert abs(s.bias_over_sd) <= 0.1, s
        assert abs(s.relative_bias) <= 0.01, s
        assert 0.64 <= s.coverage_68 <= 0.73, s
        assert 0.93 <= s.coverage_95 <= 0.97, s
        assert 0.90 <= s.pull_sd <= 1.10, s


@pytest.mark.parametrize("engine", ENGINES, ids=ENGINE_IDS)
@pytest.mark.parametrize("kind", [GaussianPeak, LorentzianPeak], ids=["gaussian", "lorentzian"])
def test_recovery_and_coverage_meet_the_release_bands(engine: Engine, kind: PeakKind) -> None:
    peak_snr = TRUE["p.amplitude"] / float(np.max(_sigma(kind)))
    assert peak_snr >= 50.0
    _assert_release_bands(coverage_stats(engine, kind, n=1000))


@pytest.mark.skipif(
    os.environ.get("SPECTRAFIT_FULL_COVERAGE") != "1",
    reason="full coverage run (N = 10000, about 90 s); set SPECTRAFIT_FULL_COVERAGE=1",
)
@pytest.mark.parametrize("engine", ENGINES, ids=ENGINE_IDS)
@pytest.mark.parametrize("kind", [GaussianPeak, LorentzianPeak], ids=["gaussian", "lorentzian"])
def test_recovery_and_coverage_meet_the_release_bands_at_n_10000(
    engine: Engine, kind: PeakKind
) -> None:
    _assert_release_bands(coverage_stats(engine, kind, n=10_000, start_seed=100_000))


# ---------------------------------------------------------------- bounded cases


@pytest.mark.parametrize("seed", [45, *range(10)])
def test_oracle_reaches_one_stationary_optimum_on_the_bounded_set(seed: int) -> None:
    case = bounded_set_b(seed)
    oracle = ScipyEngine().solve(FitRequest(model=case.model, data=case.data))
    assert oracle.success
    end = _values(oracle)
    assert polish(case.model, case.data, end).decrease <= STATIONARY_DECREASE
    assert end["g3.amplitude"] >= 0.0
    assert min(end["g1.sigma"], end["g2.sigma"]) >= 0.1
    core = CoreEngine().solve(FitRequest(model=case.model, data=case.data, settings=FIT_SETTINGS))
    from_core = polish(case.model, case.data, _values(core))
    assert from_core.chi2_end == pytest.approx(oracle.rss, rel=1e-12, abs=1e-9)
    for name, value in end.items():
        assert from_core.values[name] == pytest.approx(value, rel=1e-6, abs=1e-6), name


def test_oracle_holds_an_active_width_bound() -> None:
    case = width_at_bound(0)
    oracle = ScipyEngine().solve(FitRequest(model=case.model, data=case.data))
    end = _values(oracle)
    assert oracle.success
    assert end["g.sigma"] == pytest.approx(1.5, abs=1e-9)
    assert polish(case.model, case.data, end).decrease <= STATIONARY_DECREASE


def test_set_b_spectrum_has_the_stated_snr() -> None:
    sigma = set_b_sigma()
    truth = set_b_truth()
    peaks = [int(np.argmin(np.abs(SET_B_X - c))) for c in (40.0, 55.0)]
    snr = [float(truth[i] - (10.0 + 0.05 * SET_B_X[i])) / float(sigma[i]) for i in peaks]
    assert min(snr) >= 50.0


# ---------------------------------------------------------------- metamorphic relations

FREE_TRUE: dict[str, float] = {
    "bg.slope": 0.05,
    "bg.intercept": 10.0,
    "g1.amplitude": 100.0,
    "g1.center": 40.0,
    "g1.sigma": 4.0,
    "g2.amplitude": 60.0,
    "g2.center": 55.0,
    "g2.sigma": 6.0,
}
LINEAR_PARAMETERS = ("bg.slope", "bg.intercept", "g1.amplitude", "g2.amplitude")


def _free_model(start: dict[str, float], order: Sequence[int] = (0, 1, 2)) -> FitModel:
    """Return two Gaussians on a linear background, unbounded, components in ``order``.

    Args:
        start (dict[str, float]): Start values.
        order (Sequence[int]): Permutation of (bg, g1, g2).

    Returns:
        FitModel: The model.
    """
    p = ParameterSpec(value=1.0)
    template = FitModel(
        components=(
            LinearBackground(id="bg", slope=p, intercept=p),
            GaussianPeak(id="g1", amplitude=p, center=p, sigma=p),
            GaussianPeak(id="g2", amplitude=p, center=p, sigma=p),
        )
    )
    model = with_values(template, start)
    return FitModel(components=tuple(model.components[i] for i in order))


def _free_data(scale: float = 1.0, seed: int = 3) -> FitData:
    case = bounded_set_b(seed)
    return FitData(
        x=case.data.x,
        y=tuple(scale * v for v in case.data.y),
        sigma=tuple(scale * v for v in set_b_sigma().tolist()),
        axis_unit="1",
        value_unit="1",
    )


def _start(scale: float = 1.0) -> dict[str, float]:
    perturbed = {
        "bg.slope": 0.06,
        "bg.intercept": 9.0,
        "g1.amplitude": 90.0,
        "g1.center": 41.0,
        "g1.sigma": 4.4,
        "g2.amplitude": 66.0,
        "g2.center": 54.0,
        "g2.sigma": 5.5,
    }
    return {k: v * scale if k in LINEAR_PARAMETERS else v for k, v in perturbed.items()}


def _stop_tolerance(engine: Engine, chi2: float) -> float:
    """Return the allowed difference of two endpoints in standard errors (module docstring).

    Args:
        engine (Engine): The engine.
        chi2 (float): χ² at the endpoint.

    Returns:
        float: ``2 * sqrt(tol * chi2)``.
    """
    tol = ORACLE_TOLERANCE if isinstance(engine, ScipyEngine) else CORE_TOLERANCE
    return 2.0 * math.sqrt(tol * chi2)


def _stderr(outcome: EngineOutcome) -> dict[str, float]:
    out = {}
    for p in outcome.parameters:
        assert p.engine_sigma is not None
        out[p.name] = p.engine_sigma
    return out


@settings(max_examples=100, deadline=None)
@given(
    engine=st.sampled_from(ENGINES),
    scale=st.floats(1e-3, 1e3).filter(lambda c: abs(c - 1.0) > 1e-9),
)
def test_scaling_y_and_sigma_scales_the_linear_parameters(engine: Engine, scale: float) -> None:
    base = engine.solve(
        FitRequest(model=_free_model(_start()), data=_free_data(), settings=FIT_SETTINGS)
    )
    scaled = engine.solve(
        FitRequest(model=_free_model(_start(scale)), data=_free_data(scale), settings=FIT_SETTINGS)
    )
    assert scaled.rss == pytest.approx(base.rss, rel=1e-6)
    tolerance = _stop_tolerance(engine, base.rss)
    stderr = _stderr(base)
    b, s = _values(base), _values(scaled)
    for name in FREE_TRUE:
        expected = b[name] * scale if name in LINEAR_PARAMETERS else b[name]
        back = s[name] / scale if name in LINEAR_PARAMETERS else s[name]
        assert abs(back - b[name]) <= tolerance * stderr[name], (name, expected, s[name])


@settings(max_examples=100, deadline=None)
@given(
    engine=st.sampled_from(ENGINES),
    order=st.permutations([0, 1, 2]),
    seed=st.integers(0, 249),
)
@example(engine=ENGINES[0], order=[2, 1, 0], seed=3)
@example(engine=ENGINES[1], order=[2, 1, 0], seed=3)
def test_component_order_does_not_change_the_fit(
    engine: Engine, order: list[int], seed: int
) -> None:
    """Permute the components of the two-peak fit of one of the 250 set-B spectra.

    Two engines and six orders are only twelve cases, so the spectrum varies too: without it no
    setting reaches 100 examples.
    """
    data = _free_data(seed=seed)
    base = engine.solve(FitRequest(model=_free_model(_start()), data=data, settings=FIT_SETTINGS))
    permuted = engine.solve(
        FitRequest(model=_free_model(_start(), order), data=data, settings=FIT_SETTINGS)
    )
    tolerance = _stop_tolerance(engine, base.rss)
    stderr = _stderr(base)
    b, p = _values(base), _values(permuted)
    assert set(p) == set(b)
    for name in FREE_TRUE:
        assert abs(p[name] - b[name]) <= tolerance * stderr[name], name
