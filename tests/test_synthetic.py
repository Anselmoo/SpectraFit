"""Seeded synthetic signals with recorded truth and their oracle check.

Statistical tolerances, fixed before the first run. Residuals are normalised by the true
sigma, ``r = (y - f) / sigma``, and pooled over ``R = 200`` replicates of ``n`` points
(``N = R n``). For iid standard normals the sample SD has SE ``1 / sqrt(2N)`` and the mean
SE ``1 / sqrt(N)``. Inflation, applied as an upper bound:

- AR(1) with ``rho``: the mean's variance grows by ``(1 + rho) / (1 - rho)`` (3 at 0.5) and
  the sample variance's by ``(1 + rho^2) / (1 - rho^2)`` (1.67 at 0.5);
- Poisson at rate ``lam``: the sample variance's variance grows by ``(2 + 1/lam) / 2``,
  at most 1.25 for ``lam >= 2`` (G5's smallest rate);
- heteroscedastic Gaussian noise is iid after normalising, so no inflation.

Every bound is 6 SE with the inflation. With ``SE = 1 / sqrt(2N)`` for the SD, G1 to G3 and
G6 to G8 (n = 401, N = 80 200) have the SD bound 0.0150, G5 0.0167 and G7 0.0193; the mean
bound is 0.021, and 0.037 for G7. G4 has an 81-point axis, so N = 16 200, the SD bound 0.033
and the mean bound 0.047. G5's clean curve peaks at 17 counts (2 + 15); the test asserts at
most 20. The lag-1 correlation of AR(1) is estimated per replicate with the true mean; its SE
is ``sqrt((1 - rho^2) / n) = 0.043`` per replicate and 0.0031 for the mean over 200, its bias
about -0.0038 (about ``-3 rho / n``, from a Monte Carlo of this test's own estimator): the
bound 0.02 leaves a margin of about 5.3 SE beyond the bias. Independence
of replicates: the mean correlation of 100 neighbouring pairs has SE
``1 / sqrt(100 n) = 0.005``; the bound is 0.03, 6 SE.
"""

import ast
import importlib
import math
import pkgutil
import statistics
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from tests.oracle.engine_scipy import ScipyEngine, model_values

import spectrafit
from spectrafit.errors import SpectraFitError
from spectrafit.fitting import EngineInfo, EngineOutcome, FitData, FitRequest
from spectrafit.fitting._core import CoreEngine
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    ParamRef,
    UnknownComponentError,
    UnknownParameterError,
    parameter_names,
    parameter_specs,
)
from spectrafit.prep.despike import DEFAULT_K
from spectrafit.prep.mask import MedianDeglitch, flag_deglitch
from spectrafit.synthetic import (
    BASE_SEED,
    GAUSS_FWHM,
    SCENARIO_NAMES,
    SEED_MAX,
    AR1Noise,
    AxisGrid,
    GaussianNoise,
    HeteroNoise,
    Noise,
    PeakSuite,
    PoissonNoise,
    ScenarioName,
    SyntheticError,
    SyntheticSignal,
    SyntheticSpec,
    ar1,
    generate,
    peak_suite,
    peak_suite_spec,
    replicate_seed,
    scenario,
    scenario_spec,
    spec_digest,
)
from spectrafit.synthetic.scenarios import (
    DriftSeries,
    XpsDoublet,
    drift_series,
    drift_series_specs,
    xps_doublet,
    xps_doublet_spec,
)

type Vector = npt.NDArray[np.float64]

REPLICATES = 200
SE_BOUND = 6.0
AXIS = AxisGrid(lo=0.0, hi=10.0, n=21, unit="eV")


def _constant(c: float) -> FitModel:
    return FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=c)),))


def _spec(
    noise: Noise | None = None, *, seed: int = 3, model: FitModel | None = None
) -> SyntheticSpec:
    return SyntheticSpec(
        axis=AXIS,
        model=model or _constant(5.0),
        noise=noise or GaussianNoise(sigma=0.5),
        seed=seed,
        value_unit="a.u.",
    )


def _residuals(signal: SyntheticSignal) -> Vector:
    return (np.array(signal.values) - np.array(signal.clean)) / np.array(signal.sigma)


def _pooled(name: ScenarioName) -> Vector:
    return np.concatenate([_residuals(scenario(name, replicate=k)) for k in range(REPLICATES)])


def test_the_seed_is_required() -> None:
    with pytest.raises(ValidationError, match="seed"):
        SyntheticSpec.model_validate(
            {
                "axis": AXIS.model_dump(),
                "model": _constant(1.0).model_dump(),
                "noise": {"kind": "gaussian", "sigma": 0.1},
            }
        )


@pytest.mark.parametrize("seed", [-1, SEED_MAX + 1])
def test_seeds_are_uint32(seed: int) -> None:
    with pytest.raises(ValidationError):
        _spec(seed=seed)


def test_the_largest_seed_is_accepted() -> None:
    assert _spec(seed=SEED_MAX).seed == 2**32 - 1


@pytest.mark.parametrize(
    "noise",
    [
        {"kind": "gaussian", "sigma": 0.0},
        {"kind": "poisson", "scale": 0.0},
        {"kind": "hetero", "a": 0.0, "b": 0.0},
        {"kind": "hetero", "a": -1.0, "b": 1.0},
        {"kind": "ar1", "sigma": 1.0, "rho": 1.0},
        {"kind": "ar1", "sigma": 1.0, "rho": -1.0},
    ],
    ids=["sigma-0", "scale-0", "hetero-0", "hetero-negative", "rho-1", "rho--1"],
)
def test_degenerate_noise_is_refused(noise: dict[str, float | str]) -> None:
    with pytest.raises(ValidationError):
        _spec().model_validate({**_spec().model_dump(), "noise": noise})


def test_hetero_with_only_a_or_only_b_is_accepted() -> None:
    assert HeteroNoise(a=0.0, b=1.0).b == 1.0
    assert HeteroNoise(a=1.0, b=0.0).a == 1.0


@pytest.mark.parametrize(("lo", "hi"), [(1.0, 1.0), (2.0, 1.0)])
def test_an_axis_must_ascend(lo: float, hi: float) -> None:
    with pytest.raises(ValidationError, match=f"hi \\({hi}\\) must be above lo \\({lo}\\)"):
        AxisGrid(lo=lo, hi=hi, n=3, unit="eV")


def test_a_negative_jitter_is_refused() -> None:
    with pytest.raises(ValidationError):
        SyntheticSpec(
            axis=AXIS,
            model=_constant(1.0),
            noise=GaussianNoise(sigma=1.0),
            seed=1,
            x_jitter=-0.1,
            value_unit="a.u.",
        )


NOISES = st.one_of(
    st.builds(GaussianNoise, sigma=st.floats(0.01, 10.0)),
    st.builds(PoissonNoise, scale=st.floats(0.1, 100.0)),
    st.builds(HeteroNoise, a=st.floats(0.01, 1.0), b=st.floats(0.0, 1.0)),
    st.builds(AR1Noise, sigma=st.floats(0.01, 10.0), rho=st.floats(-0.95, 0.95)),
)


@settings(max_examples=40, deadline=None)
@given(
    noise=NOISES,
    seed=st.integers(0, SEED_MAX),
    level=st.floats(0.5, 100.0),
    jitter=st.sampled_from([0.0, 0.1]),
)
def test_generate_is_a_pure_function_of_the_spec(
    noise: Noise, seed: int, level: float, jitter: float
) -> None:
    spec = SyntheticSpec(
        axis=AXIS,
        model=_constant(level),
        noise=noise,
        seed=seed,
        x_jitter=jitter,
        value_unit="a.u.",
    )
    first, second = generate(spec), generate(spec)
    assert first == second
    assert first.values == second.values  # bit for bit, not approximately


def test_a_different_seed_gives_different_values() -> None:
    assert generate(_spec(seed=1)).values != generate(_spec(seed=2)).values


def test_provenance_names_what_the_bytes_depend_on() -> None:
    spec = _spec()
    signal = generate(spec)
    assert signal.provenance.generator == "spectrafit.synthetic"
    assert signal.provenance.generator_version == spectrafit.__version__
    assert signal.provenance.engine == CoreEngine().info
    assert signal.provenance.numpy_version == np.__version__
    assert signal.provenance.spec_digest == spec_digest(spec)
    assert signal.spec == spec


def test_the_engine_given_is_the_engine_recorded() -> None:
    signal = generate(_spec(), engine=ScipyEngine())
    assert signal.provenance.engine == ScipyEngine().info
    assert signal.provenance.engine != EngineInfo(name="spectrafit-core", version="0.1.2")


def test_the_spec_digest_covers_every_field() -> None:
    base = _spec()
    changed = [
        base.model_copy(update={"seed": 4}),
        base.model_copy(update={"x_jitter": 0.1}),
        base.model_copy(update={"value_unit": "counts"}),
        base.model_copy(update={"noise": GaussianNoise(sigma=0.6)}),
        base.model_copy(update={"model": _constant(5.5)}),
        base.model_copy(update={"axis": AXIS.model_copy(update={"n": 22})}),
    ]
    digests = {spec_digest(spec) for spec in [base, *changed]}
    assert len(digests) == 1 + len(changed)
    assert spec_digest(base) == spec_digest(_spec())
    assert spec_digest(base).startswith("sha256:")
    assert len(spec_digest(base)) == len("sha256:") + 64


def test_the_axis_is_exact_and_the_truth_is_recorded() -> None:
    model = FitModel(
        components=(
            LinearBackground(
                id="bg", slope=ParameterSpec(value=0.5), intercept=ParameterSpec(value=2.0)
            ),
        )
    )
    signal = generate(_spec(model=model))
    assert signal.axis == tuple(np.linspace(0.0, 10.0, 21).tolist())
    assert [(t.name, t.value) for t in signal.truth] == [("bg.slope", 0.5), ("bg.intercept", 2.0)]
    assert signal.clean == tuple((0.5 * np.array(signal.axis) + 2.0).tolist())


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_the_clean_curve_equals_the_open_source_oracle(name: ScenarioName) -> None:
    signal = scenario(name, replicate=0)
    truth = {t.name: t.value for t in signal.truth}
    oracle = model_values(signal.spec.model, np.array(signal.axis), truth)
    clean = np.array(signal.clean)
    assert float(np.max(np.abs(clean - oracle))) <= 1e-12 * float(np.max(np.abs(oracle)))


def test_both_engines_give_the_same_signal_up_to_rounding() -> None:
    spec = scenario_spec("G2", replicate=0)
    core, oracle = generate(spec), generate(spec, engine=ScipyEngine())
    gap = np.max(np.abs(np.array(core.values) - np.array(oracle.values)))
    assert gap <= 1e-12 * np.max(np.abs(core.clean))
    assert core.sigma == oracle.sigma


def _sd_bound(n_total: int, inflation: float) -> float:
    return SE_BOUND * math.sqrt(inflation) / math.sqrt(2.0 * n_total)


def _mean_bound(n_total: int, inflation: float) -> float:
    return SE_BOUND * math.sqrt(inflation) / math.sqrt(n_total)


#: (variance inflation of the mean, of the sample variance) per scenario; see the docstring.
INFLATION: dict[ScenarioName, tuple[float, float]] = {
    "G1": (1.0, 1.0),
    "G2": (1.0, 1.0),
    "G3": (1.0, 1.0),
    "G4": (1.0, 1.0),
    "G5": (1.0, 1.25),
    "G6": (1.0, 1.0),
    "G7": (3.0, 1.25 / 0.75),
    "G8": (1.0, 1.0),
}


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_noise_has_the_stated_mean_and_sd(name: ScenarioName) -> None:
    r = _pooled(name)
    mean_inflation, var_inflation = INFLATION[name]
    assert abs(float(r.mean())) <= _mean_bound(r.size, mean_inflation)
    assert abs(float(r.std()) - 1.0) <= _sd_bound(r.size, var_inflation)


def test_ar1_noise_has_lag_one_correlation_rho() -> None:
    lags = []
    for k in range(REPLICATES):
        e = np.array(scenario("G7", replicate=k).values) - np.array(
            scenario("G7", replicate=k).clean
        )
        lags.append(float(np.sum(e[1:] * e[:-1]) / np.sum(e * e)))
    assert abs(float(np.mean(lags)) - 0.5) <= 0.02


def test_ar1_recursion() -> None:
    assert ar1(np.array([1.0, 0.0, 0.0]), 2.0, 0.5).tolist() == [2.0, 1.0, 0.5]
    out = ar1(np.array([0.0, 1.0]), 1.0, 0.6)
    assert out.tolist() == [0.0, 0.8]


def test_replicates_are_independent() -> None:
    residuals = [_residuals(scenario("G1", replicate=k)) for k in range(101)]
    correlations = [float(np.corrcoef(residuals[k], residuals[k + 1])[0, 1]) for k in range(100)]
    assert abs(float(np.mean(correlations))) <= 0.03


def test_poisson_values_are_counts_over_scale() -> None:
    signal = scenario("G5", replicate=0)
    noise = signal.spec.noise
    assert isinstance(noise, PoissonNoise)
    counts = np.array(signal.values) * noise.scale
    assert np.array_equal(counts, np.round(counts))
    assert np.allclose(np.array(signal.sigma) ** 2, np.array(signal.clean))


def test_hetero_sigma_follows_the_clean_curve() -> None:
    signal = scenario("G6", replicate=0)
    expected = np.sqrt(0.25 + 0.05 * np.array(signal.clean))
    assert np.array(signal.sigma).tolist() == expected.tolist()


def test_jitter_shifts_the_sampling_points_with_the_stated_sd() -> None:
    model = FitModel(
        components=(
            LinearBackground(
                id="bg", slope=ParameterSpec(value=1.0), intercept=ParameterSpec(value=0.0)
            ),
        )
    )
    axis = AxisGrid(lo=0.0, hi=1000.0, n=20001, unit="eV")
    spec = SyntheticSpec(
        axis=axis,
        model=model,
        noise=GaussianNoise(sigma=1.0),
        seed=5,
        x_jitter=0.2,
        value_unit="a.u.",
    )
    signal = generate(spec)
    shift = np.array(signal.clean) - np.array(signal.axis)
    # SE of the sample SD over 20001 points: 0.2 / sqrt(40002) = 0.001; bound 6 SE.
    assert abs(float(shift.std()) - 0.2) <= 0.006
    assert signal.axis == tuple(np.linspace(0.0, 1000.0, 20001).tolist())


def test_no_jitter_draws_nothing_for_the_axis() -> None:
    plain = generate(_spec(seed=9))
    rng = np.random.Generator(np.random.PCG64(9))
    expected = 5.0 + 0.5 * rng.standard_normal(AXIS.n)
    assert np.array(plain.values).tolist() == expected.tolist()


def test_poisson_noise_refuses_a_negative_curve() -> None:
    with pytest.raises(SyntheticError) as error:
        generate(_spec(PoissonNoise(scale=1.0), model=_constant(-1.0)))
    assert str(error.value) == (
        "Poisson noise needs a curve > 0; it is not positive at point 0. "
        "Next step: add a constant background or use hetero noise."
    )


def test_poisson_noise_refuses_a_zero_curve() -> None:
    # A point at 0 has a true sigma of 0, which `FitData` refuses far from the cause.
    with pytest.raises(SyntheticError) as error:
        generate(_spec(PoissonNoise(scale=1.0), model=_constant(0.0)))
    assert str(error.value) == (
        "Poisson noise needs a curve > 0; it is not positive at point 0. "
        "Next step: add a constant background or use hetero noise."
    )


def test_hetero_noise_refuses_a_non_positive_variance() -> None:
    with pytest.raises(SyntheticError) as error:
        generate(_spec(HeteroNoise(a=0.0, b=1.0), model=_constant(0.0)))
    assert str(error.value) == (
        "the variance a + b*f is not positive at point 0. "
        "Next step: raise a, or keep the curve above -a/b."
    )


def test_a_model_that_overflows_is_refused() -> None:
    peak = GaussianPeak(
        id="g",
        amplitude=ParameterSpec(value=1e308),
        center=ParameterSpec(value=5.0),
        sigma=ParameterSpec(value=1.0),
    )
    model = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=1e308)), peak))
    with pytest.raises(SyntheticError) as error:
        generate(_spec(model=model))
    assert str(error.value) == (
        "the model is not finite at point 9. "  # x = 4.5: 1e308 (1 + e^(-1/8)) > max float
        "Next step: check the true parameter values of the model."
    )


def test_replicate_seeds_are_distinct_uint32() -> None:
    seeds = {replicate_seed(BASE_SEED, s, k) for s in range(1, 9) for k in range(1000)}
    assert len(seeds) == 8000
    assert all(0 <= seed <= SEED_MAX for seed in seeds)


@pytest.mark.parametrize("name", ["base_seed", "stream", "replicate"])
@pytest.mark.parametrize("value", [-1, SEED_MAX + 1])
def test_replicate_seed_refuses_an_argument_outside_the_uint32_range(name: str, value: int) -> None:
    arguments = {"base_seed": 1, "stream": 2, "replicate": 3, name: value}
    with pytest.raises(SyntheticError) as error:
        replicate_seed(**arguments)
    assert str(error.value) == (
        f"{name} {value} is outside 0 to {SEED_MAX}. Next step: pass a {name} from 0 to {SEED_MAX}."
    )


@pytest.mark.parametrize("name", ["base_seed", "stream", "replicate"])
@pytest.mark.parametrize("value", [0, SEED_MAX])
def test_replicate_seed_accepts_the_range_ends(name: str, value: int) -> None:
    arguments = {"base_seed": 1, "stream": 2, "replicate": 3, name: value}
    assert 0 <= replicate_seed(**arguments) <= SEED_MAX


def test_replicate_seed_no_longer_collides_across_arguments() -> None:
    with pytest.raises(SyntheticError):
        replicate_seed(1, 2**32 + 1, 0)
    with pytest.raises(SyntheticError):
        replicate_seed(2**32 + 1, 1, 0)


def test_scenario_seeds_depend_on_the_scenario_the_replicate_and_the_base() -> None:
    seed = scenario_spec("G1", replicate=0).seed
    assert seed == replicate_seed(BASE_SEED, 1, 0)
    assert scenario_spec("G2", replicate=0).seed == replicate_seed(BASE_SEED, 2, 0)
    assert scenario_spec("G1", replicate=1).seed != seed
    assert scenario_spec("G1", replicate=0, base_seed=1).seed == replicate_seed(1, 1, 0)


def test_a_scenario_regenerates_from_its_spec() -> None:
    signal = scenario("G3", replicate=7)
    assert generate(signal.spec) == signal


def _true(signal: SyntheticSignal) -> dict[str, float]:
    return {t.name: t.value for t in signal.truth}


def test_g1_has_snr_100_on_a_constant() -> None:
    signal = scenario("G1", replicate=0)
    assert _true(signal) == {"bg.c": 10.0, "g.amplitude": 100.0, "g.center": 50.0, "g.sigma": 4.0}
    assert _true(signal)["g.amplitude"] / signal.sigma[0] == 100.0


def test_g2_peaks_are_three_quarters_of_a_fwhm_apart() -> None:
    truth = _true(scenario("G2", replicate=0))
    fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * truth["g.sigma"]
    assert truth["l.center"] - truth["g.center"] == pytest.approx(0.75 * fwhm)


def test_g3_shoulder_is_three_percent_and_bounded_at_zero() -> None:
    signal = scenario("G3", replicate=0)
    truth = _true(signal)
    assert truth["shoulder.amplitude"] / truth["main.amplitude"] == pytest.approx(0.03)
    shoulder = signal.spec.model.components[2]
    assert isinstance(shoulder, GaussianPeak)
    assert shoulder.amplitude.min == 0.0


def test_g4_width_is_near_its_lower_bound() -> None:
    peak = scenario_spec("G4", replicate=0).model.components[1]
    assert isinstance(peak, GaussianPeak)
    assert peak.sigma.min == 0.5
    assert peak.sigma.value == 0.6


def test_g5_has_at_most_twenty_counts_per_bin() -> None:
    signal = scenario("G5", replicate=0)
    assert max(signal.clean) <= 20.0
    assert isinstance(signal.spec.noise, PoissonNoise)


LADDER_SEEDS: Final = 200
LADDER_WINDOW: Final = 2.0
"""Full window of the ladder in eV: nine points, half a peak sigma."""


def _ladder_signal(mean: float, seed: int) -> SyntheticSignal:
    # G5 with its curve scaled to ``mean`` counts per bin
    spec = scenario_spec("G5", replicate=0)
    height = 15.0
    unit = float(np.mean(scenario("G5", replicate=0).clean))
    model = FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=2.0 * mean / unit)),
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=height * mean / unit),
                center=ParameterSpec(value=50.0),
                sigma=ParameterSpec(value=4.0),
            ),
        )
    )
    return generate(
        SyntheticSpec(
            axis=spec.axis, model=model, noise=spec.noise, seed=seed, value_unit=spec.value_unit
        )
    )


def _sigma_aware_flags(axis: Vector, values: Vector, sigma: Vector) -> npt.NDArray[np.bool_]:
    # the same Hampel rule with the known sigma of each point as the least scale
    flags = np.zeros(values.size, dtype=np.bool_)
    for i, x in enumerate(axis):
        near = np.abs(axis - x) <= 0.5 * LADDER_WINDOW + 1e-9
        near[i] = False
        centre = np.median(values[near])
        spread = 1.4826 * np.median(np.abs(values[near] - centre))
        flags[i] = abs(values[i] - centre) > DEFAULT_K * max(spread, sigma[i])
    return flags


def _floor_is_zero(values: Vector) -> bool:
    # the refusal in words: more than half of the first differences equal their median
    steps = [float(step) for step in np.diff(values)]
    middle = statistics.median(steps)
    return 2 * steps.count(middle) > len(steps)


class _Rung(BaseModel):
    # what the seeds of one rung gave
    model_config = ConfigDict(frozen=True, extra="forbid")

    refused: tuple[int, ...]
    predicted: tuple[int, ...]
    recovered: int
    recovered_from_counts: int


def _rung(mean: float) -> _Rung:
    method = MedianDeglitch(window_x=LADDER_WINDOW)
    refused: list[int] = []
    predicted: list[int] = []
    recovered = {"known": 0, "counts": 0}
    for seed in range(LADDER_SEEDS):
        signal = _ladder_signal(mean, seed)
        axis, values, sigma = (np.asarray(v) for v in (signal.axis, signal.values, signal.sigma))
        spike = int(np.random.default_rng([seed, 40]).integers(20, values.size - 20))
        values[spike] = round(signal.clean[spike] + 10.0 * sigma[spike])
        if _floor_is_zero(values):
            predicted.append(seed)
        try:
            flag_deglitch(method, axis, values, np.zeros(values.size, dtype=np.bool_))
        except SpectraFitError:
            refused.append(seed)
        for name, known in (("known", sigma), ("counts", np.sqrt(np.maximum(values, 1.0)))):
            flags = _sigma_aware_flags(axis, values, known)
            recovered[name] += bool(flags[spike]) and int(flags.sum()) <= 2
    return _Rung(
        refused=tuple(refused),
        predicted=tuple(predicted),
        recovered=recovered["known"],
        recovered_from_counts=recovered["counts"],
    )


@pytest.mark.parametrize("mean", [1000, 300, 100, 30, 10, 3, 1])
def test_hampel_low_count_poisson_ladder(
    mean: int, record_property: Callable[[str, object], None]
) -> None:
    """Whether refusing on a zero noise floor costs truth that a sigma-aware floor recovers.

    The rates and the finding are recorded in the test report. They fail nothing: a rung where the
    deglitch refuses and the sigma-aware floor recovers the spike is a reason to rethink the
    refusal, it is no error. What must hold is that the deglitch refuses exactly where its rule says
    so.

    Two sigmas are recorded, because the recovery depends on the choice: the known one, the square
    root of the expected counts, and the one a user has, the square root of the measured counts (at
    least 1), which a spike raises at its own point. The finding takes the better of the two.
    """
    rung = _rung(float(mean))
    recovers = max(rung.recovered, rung.recovered_from_counts) >= 0.95 * LADDER_SEEDS
    record_property("refusal_rate", len(rung.refused) / LADDER_SEEDS)
    record_property("sigma_aware_recovery_rate", rung.recovered / LADDER_SEEDS)
    record_property("sigma_from_counts_recovery_rate", rung.recovered_from_counts / LADDER_SEEDS)
    record_property("sigma_aware_recovers", recovers)
    record_property("finding", bool(rung.refused) and recovers)
    assert rung.refused == rung.predicted


def test_the_ladder_sees_a_refusal_below_its_lowest_rung() -> None:
    """At 0.6 counts per bin about half of the seeds refuse: the limit of the rule is tested."""
    rung = _rung(0.6)
    assert rung.refused == rung.predicted
    assert 0.3 * LADDER_SEEDS < len(rung.refused) < 0.7 * LADDER_SEEDS


def test_g8_has_twelve_parameters() -> None:
    assert len(parameter_names(scenario_spec("G8", replicate=0).model)) == 12


def test_g6_and_g7_share_the_g1_curve() -> None:
    g1 = scenario("G1", replicate=0)
    assert scenario("G6", replicate=0).clean == g1.clean
    assert scenario("G7", replicate=0).clean == g1.clean


def test_a_peak_suite_spaces_its_peaks() -> None:
    signal = peak_suite(PeakSuite(n_peaks=3, snr=50.0, min_separation_fwhm=2.5), seed=1)
    truth = _true(signal)
    fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * 2.0
    centres = [truth[f"p{k}.center"] for k in (1, 2, 3)]
    assert centres[0] == pytest.approx(3.0 * fwhm)
    assert np.diff(centres) == pytest.approx([2.5 * fwhm, 2.5 * fwhm])
    assert signal.axis[-1] == pytest.approx(centres[-1] + 3.0 * fwhm)
    assert signal.sigma[0] == pytest.approx(100.0 / 50.0)
    assert signal.axis[1] - signal.axis[0] <= fwhm / 10.0


def test_a_peak_suite_takes_heights_and_width() -> None:
    signal = peak_suite(PeakSuite(n_peaks=2, snr=10.0, heights=(40.0, 80.0), width=1.0), seed=2)
    truth = _true(signal)
    assert (truth["p1.amplitude"], truth["p2.amplitude"]) == (40.0, 80.0)
    assert truth["p1.sigma"] == 1.0
    assert signal.sigma[0] == pytest.approx(8.0)


def test_a_peak_suite_needs_one_height_per_peak() -> None:
    with pytest.raises(ValidationError, match="1 heights for 2 peaks"):
        PeakSuite(n_peaks=2, snr=10.0, heights=(1.0,))


SRC = Path(spectrafit.__file__).parent


def test_no_source_module_seeds_or_draws_from_global_state() -> None:
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            unseeded = node.func.attr in {"default_rng", "PCG64", "SeedSequence"} and not (
                node.args or node.keywords
            )
            if unseeded or node.func.attr == "seed":
                offenders.append(f"{path.relative_to(SRC)}:{node.lineno}")
    assert offenders == []


def _line(slope: float, intercept: float) -> FitModel:
    return FitModel(
        components=(
            LinearBackground(
                id="bg", slope=ParameterSpec(value=slope), intercept=ParameterSpec(value=intercept)
            ),
        )
    )


class _CountingEngine(BaseModel):
    """spectrafit-core, recording each evaluate call."""

    model_config = ConfigDict(frozen=True)

    calls: list[str] = Field(default_factory=list)

    @property
    def info(self) -> EngineInfo:
        return CoreEngine().info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        self.calls.append("evaluate")
        return CoreEngine().evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        return CoreEngine().solve(request)


def test_the_g1_model_is_the_stated_truth() -> None:
    expected = FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=10.0)),
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=100.0, min=0.0),
                center=ParameterSpec(value=50.0),
                sigma=ParameterSpec(value=4.0, min=0.1),
            ),
        )
    )
    assert scenario_spec("G1", replicate=0).model == expected


def test_the_g4_width_sits_above_its_bound() -> None:
    peak = scenario_spec("G4", replicate=0).model.components[1]
    assert isinstance(peak, GaussianPeak)
    assert (peak.sigma.value, peak.sigma.min) == (0.6, 0.5)


def test_scenario_and_peak_suite_use_the_engine_given() -> None:
    engine = _CountingEngine()
    scenario("G1", replicate=0, engine=engine)
    peak_suite(PeakSuite(n_peaks=1, snr=10.0), seed=1, engine=engine)
    assert engine.calls == ["evaluate", "evaluate"]


def test_scenario_passes_the_base_seed() -> None:
    signal = scenario("G1", replicate=2, base_seed=7)
    assert signal.spec.seed == replicate_seed(7, 1, 2)
    assert scenario_spec("G3", replicate=2, base_seed=7).seed == replicate_seed(7, 3, 2)


def test_a_peak_suite_samples_ten_points_per_fwhm_from_zero() -> None:
    suite = PeakSuite(n_peaks=2, snr=10.0, width=1.5)
    axis = peak_suite_spec(suite, seed=0).axis
    fwhm = GAUSS_FWHM * 1.5
    assert (axis.lo, axis.unit) == (0.0, "eV")
    assert axis.n == math.ceil(axis.hi / (fwhm / 10.0)) + 1


def test_the_spec_digest_is_stable() -> None:
    # pinned: a change here changes the identity of every stored synthetic signal
    assert spec_digest(scenario_spec("G1", replicate=0)) == (
        "sha256:0a1b74d303f1d6baf48a571c325a5706417a61ed4fdc87a512a9b88cfdba5b3a"
    )


def test_jitter_and_gaussian_noise_replay_from_the_seed() -> None:
    spec = SyntheticSpec(
        axis=AXIS,
        model=_line(1.0, 0.0),
        noise=GaussianNoise(sigma=0.5),
        seed=11,
        x_jitter=0.3,
        value_unit="a.u.",
    )
    signal = generate(spec)
    rng = np.random.Generator(np.random.PCG64(11))
    points = np.linspace(0.0, 10.0, 21) + 0.3 * rng.standard_normal(21)
    noisy = points + 0.5 * rng.standard_normal(21)
    assert np.array(signal.clean) == pytest.approx(points, abs=1e-12)
    assert np.array(signal.values) == pytest.approx(noisy, abs=1e-12)


def test_ar1_noise_replays_from_the_seed() -> None:
    signal = generate(_spec(AR1Noise(sigma=0.5, rho=0.7), seed=12))
    rng = np.random.Generator(np.random.PCG64(12))
    expected = 5.0 + ar1(rng.standard_normal(21), 0.5, 0.7)
    assert np.array(signal.values).tolist() == expected.tolist()


def test_poisson_noise_replays_from_the_seed_with_its_scale() -> None:
    signal = generate(_spec(PoissonNoise(scale=4.0), seed=13))
    rng = np.random.Generator(np.random.PCG64(13))
    assert np.array(signal.values).tolist() == (rng.poisson(20.0, 21) / 4.0).tolist()
    assert set(signal.sigma) == {math.sqrt(5.0 / 4.0)}


@pytest.mark.parametrize(
    ("intercept", "first"),
    [(0.0, 0), (0.6, 2)],
    ids=["zero-is-not-positive", "small-positive-is-positive"],
)
def test_poisson_noise_names_the_first_point_that_is_not_positive(
    intercept: float, first: int
) -> None:
    with pytest.raises(SyntheticError) as error:
        generate(_spec(PoissonNoise(scale=1.0), model=_line(-1.0, intercept)))
    assert str(error.value) == (
        f"Poisson noise needs a curve > 0; it is not positive at point {first}. "
        "Next step: add a constant background or use hetero noise."
    )


def test_hetero_noise_names_the_first_non_positive_variance() -> None:
    # variance 0.5 - x: 0.5 at x = 0 (positive, below 1), 0 at x = 0.5
    with pytest.raises(SyntheticError) as error:
        generate(_spec(HeteroNoise(a=0.5, b=1.0), model=_line(-1.0, 0.0)))
    assert str(error.value) == (
        "the variance a + b*f is not positive at point 1. "
        "Next step: raise a, or keep the curve above -a/b."
    )


def test_peak_suite_peaks_carry_the_bounds() -> None:
    peaks = peak_suite_spec(PeakSuite(n_peaks=2, snr=10.0), seed=0).model.components
    for peak in peaks:
        assert isinstance(peak, GaussianPeak)
        assert (peak.amplitude.min, peak.amplitude.max) == (0.0, None)
        assert (peak.sigma.min, peak.sigma.max) == (0.1, None)


def test_hetero_noise_replays_from_the_seed() -> None:
    signal = generate(_spec(HeteroNoise(a=0.25, b=0.05), seed=14))
    rng = np.random.Generator(np.random.PCG64(14))
    sigma = math.sqrt(0.25 + 0.05 * 5.0)
    expected = 5.0 + sigma * rng.standard_normal(21)
    assert np.array(signal.values) == pytest.approx(expected, abs=1e-12)


def _g1_peak() -> GaussianPeak:
    peak = scenario_spec("G1", replicate=0).model.components[1]
    assert isinstance(peak, GaussianPeak)
    return peak


_G1_PEAK = _g1_peak()
_CENTRE = _G1_PEAK.ref.center
#: The drift series of the tests below: the centre of the G1 peak from 50.0 to 52.0 in eight
#: steps of 0.25. Start, stop and step are binary-exact, so ``start + k * step`` carries no
#: rounding and the truth of item k is compared with ``==``.
_DRIFT = DriftSeries(scenario="G1", parameter=_CENTRE, start=50.0, stop=52.0, n_items=9)


def _name(ref: ParamRef) -> str:
    return f"{ref.id}.{ref.param}"


def _value_of(spec: SyntheticSpec, ref: ParamRef) -> float:
    return dict(parameter_specs(spec.model))[_name(ref)].value


def test_a_drift_series_records_the_truth_of_every_item() -> None:
    items = drift_series(_DRIFT)
    base = _true(scenario("G1", replicate=0))
    drifting = _name(_CENTRE)
    assert len(items) == 9
    for k, item in enumerate(items):
        truth = _true(item)
        assert truth[drifting] == 50.0 + 0.25 * k
        assert {n: v for n, v in truth.items() if n != drifting} == {
            n: v for n, v in base.items() if n != drifting
        }
        assert generate(item.spec) == item
        assert item.spec.seed == replicate_seed(BASE_SEED, 2001, k)
        oracle = model_values(item.spec.model, np.array(item.axis), truth)
        assert float(np.max(np.abs(np.array(item.clean) - oracle))) <= 1e-12 * float(
            np.max(np.abs(oracle))
        )
    assert len({item.spec.seed for item in items}) == 9
    assert len({item.values for item in items}) == 9


def test_a_drift_series_keeps_the_scenario_axis_noise_and_bounds() -> None:
    reference = scenario_spec("G1", replicate=0)
    for spec in drift_series_specs(_DRIFT):
        assert (spec.axis, spec.noise) == (reference.axis, reference.noise)
        peak = spec.model.components[1]
        assert isinstance(peak, GaussianPeak)
        assert (peak.center.min, peak.center.max, peak.sigma.min) == (None, None, 0.1)


def test_a_drift_series_can_drift_a_background_and_take_another_base_seed() -> None:
    background = scenario_spec("G3", replicate=0).model.components[0]
    assert isinstance(background, ConstantBackground)
    series = DriftSeries(
        scenario="G3", parameter=background.ref.c, start=10.0, stop=14.0, n_items=3
    )
    specs = drift_series_specs(series, base_seed=7)
    assert [_value_of(spec, background.ref.c) for spec in specs] == [10.0, 12.0, 14.0]
    assert [spec.seed for spec in specs] == [replicate_seed(7, 2003, k) for k in range(3)]
    assert drift_series_specs(series, base_seed=8)[0].seed != specs[0].seed


def test_a_drift_series_uses_the_engine_given() -> None:
    engine = _CountingEngine()
    drift_series(_DRIFT, engine=engine)
    assert engine.calls == ["evaluate"] * 9


_BOUND = (
    "the drift gives g.sigma = 0.05 at item {item}, outside its bounds [0.1, None]. "
    "Next step: keep start and stop inside the bounds of the parameter."
)


@pytest.mark.parametrize(
    ("start", "stop", "item"), [(4.0, 0.05, 2), (0.05, 4.0, 0)], ids=["stop-below", "start-below"]
)
def test_a_drift_below_a_bound_is_refused(start: float, stop: float, item: int) -> None:
    series = DriftSeries(
        scenario="G1", parameter=_G1_PEAK.ref.sigma, start=start, stop=stop, n_items=3
    )
    with pytest.raises(SyntheticError) as error:
        drift_series_specs(series)
    assert str(error.value) == _BOUND.format(item=item)


def test_a_drift_up_to_a_bound_is_accepted() -> None:
    series = DriftSeries(
        scenario="G1", parameter=_G1_PEAK.ref.sigma, start=4.0, stop=0.1, n_items=3
    )
    assert _value_of(drift_series_specs(series)[-1], _G1_PEAK.ref.sigma) == 0.1


def test_a_drift_of_an_unknown_parameter_is_refused() -> None:
    ref = ParamRef(kind="gaussian", id="g", param="nope")
    series = DriftSeries(scenario="G1", parameter=ref, start=1.0, stop=2.0, n_items=2)
    with pytest.raises(UnknownParameterError, match="component 'g' has no parameter 'nope'"):
        drift_series_specs(series)


def test_a_drift_of_an_unknown_component_is_refused() -> None:
    ref = ParamRef(kind="gaussian", id="h", param="center")
    series = DriftSeries(scenario="G1", parameter=ref, start=1.0, stop=2.0, n_items=2)
    with pytest.raises(UnknownComponentError, match="the model has no component 'h'"):
        drift_series_specs(series)


def test_a_drift_reference_of_the_wrong_kind_is_refused() -> None:
    ref = ParamRef(kind="lorentzian", id="g", param="center")
    series = DriftSeries(scenario="G1", parameter=ref, start=1.0, stop=2.0, n_items=2)
    with pytest.raises(SyntheticError) as error:
        drift_series_specs(series)
    assert str(error.value) == (
        "component g is a gaussian, not a lorentzian. "
        "Next step: give the reference of the component's own kind."
    )


@pytest.mark.parametrize("n_items", [0, 1])
def test_a_drift_series_has_at_least_two_items(n_items: int) -> None:
    with pytest.raises(ValidationError):
        DriftSeries(scenario="G1", parameter=_CENTRE, start=1.0, stop=2.0, n_items=n_items)


@settings(max_examples=60, deadline=None)
@given(n_items=st.integers(2, 12), start=st.floats(30.0, 70.0), stop=st.floats(30.0, 70.0))
def test_a_drift_is_linear_from_start_to_stop(n_items: int, start: float, stop: float) -> None:
    series = DriftSeries(scenario="G1", parameter=_CENTRE, start=start, stop=stop, n_items=n_items)
    centres = [_value_of(spec, _CENTRE) for spec in drift_series_specs(series)]
    assert (centres[0], centres[-1]) == (start, stop)
    step = (stop - start) / (n_items - 1)
    assert centres == pytest.approx([start + k * step for k in range(n_items)], abs=1e-12)


#: Spin-orbit doublet of the tests below: area ratio 3:2 (a 3d-like doublet), splitting 3.67 eV
#: (the Au 4f value, used here as a plain number), Gaussian width 0.8 eV.
_DOUBLET = XpsDoublet(
    splitting=3.67, area_ratio=1.5, main_center=50.0, main_height=100.0, width=0.8
)


def _doublet_peaks(signal: SyntheticSignal) -> tuple[GaussianPeak, GaussianPeak]:
    _, main, partner = signal.spec.model.components
    assert isinstance(main, GaussianPeak)
    assert isinstance(partner, GaussianPeak)
    return main, partner


def test_an_xps_doublet_records_its_splitting_and_area_ratio() -> None:
    signal = xps_doublet(_DOUBLET, seed=3)
    main, partner = _doublet_peaks(signal)
    truth = _true(signal)

    def value(ref: ParamRef) -> float:
        return truth[_name(ref)]

    assert (main.id, partner.id) == ("main", "partner")
    assert value(partner.ref.center) - value(main.ref.center) == pytest.approx(3.67, abs=1e-12)
    # Peak area is A * sigma * sqrt(2 pi): the analytic integral of A exp(-z^2 / 2).
    area = {
        peak.id: value(peak.ref.amplitude) * value(peak.ref.sigma) * math.sqrt(2.0 * math.pi)
        for peak in (main, partner)
    }
    assert area["main"] / area["partner"] == pytest.approx(1.5, rel=1e-12)
    assert value(main.ref.sigma) == value(partner.ref.sigma) == 0.8
    assert (value(main.ref.center), value(main.ref.amplitude)) == (50.0, 100.0)


def test_an_xps_doublet_has_the_recorded_areas_when_integrated_numerically() -> None:
    signal = xps_doublet(_DOUBLET, seed=3)
    truth, axis = _true(signal), np.array(signal.axis)
    areas = {
        c.id: float(np.trapezoid(model_values(FitModel(components=(c,)), axis, truth), axis))
        for c in signal.spec.model.components[1:]
    }
    # Axis margin 8 sigma: the cut tail is erfc(8 / sqrt 2) ~ 1e-15 of the area; the trapezoid
    # error of a Gaussian with 8 points per sigma is ~ exp(-2 pi^2 64). 1e-9 is generous.
    assert areas["main"] / areas["partner"] == pytest.approx(1.5, rel=1e-9)
    assert areas["main"] == pytest.approx(100.0 * 0.8 * math.sqrt(2.0 * math.pi), rel=1e-9)


def test_an_xps_doublet_axis_covers_both_peaks_with_a_margin() -> None:
    spec = xps_doublet_spec(_DOUBLET, seed=3)
    assert spec.axis.lo == pytest.approx(50.0 - 8.0 * 0.8)
    assert spec.axis.hi == pytest.approx(50.0 + 3.67 + 8.0 * 0.8)
    assert spec.axis.unit == "eV"
    assert (spec.axis.hi - spec.axis.lo) / (spec.axis.n - 1) <= 0.8 / 8.0
    assert (spec.seed, spec.noise) == (3, GaussianNoise(sigma=1.0))
    assert generate(spec) == xps_doublet(_DOUBLET, seed=3)


def test_an_xps_doublet_uses_the_engine_given() -> None:
    engine = _CountingEngine()
    xps_doublet(_DOUBLET, seed=3, engine=engine)
    assert engine.calls == ["evaluate"]


@pytest.mark.parametrize(
    "field", ["splitting", "area_ratio", "main_height", "width", "noise_sigma"]
)
@pytest.mark.parametrize("value", [0.0, -1.0, math.inf, math.nan])
def test_an_xps_doublet_needs_positive_finite_numbers(field: str, value: float) -> None:
    fields = {"splitting": 3.0, "area_ratio": 1.5, "main_height": 10.0, "width": 1.0}
    with pytest.raises(ValidationError):
        XpsDoublet.model_validate({**fields, "noise_sigma": 1.0, field: value})


def _synthetic_models() -> list[type[BaseModel]]:
    package = importlib.import_module("spectrafit.synthetic")
    found: list[type[BaseModel]] = []
    for info in pkgutil.iter_modules(package.__path__):
        module = importlib.import_module(f"spectrafit.synthetic.{info.name}")
        found.extend(
            obj
            for obj in vars(module).values()
            if isinstance(obj, type)
            and issubclass(obj, BaseModel)
            and obj.__module__ == module.__name__
        )
    return found


def test_every_synthetic_model_is_frozen() -> None:
    models = _synthetic_models()
    names = {model.__name__ for model in models}
    assert {"SyntheticSpec", "SyntheticSignal", "PeakSuite", "DriftSeries", "XpsDoublet"} <= names
    assert len(models) >= 20
    assert [m.__name__ for m in models if m.model_config.get("frozen") is not True] == []
    attribute, signal = "values", generate(_spec())
    with pytest.raises(ValidationError, match="frozen"):
        setattr(signal, attribute, ())


_SEEDED_CONSTRUCTORS = {"default_rng", "PCG64", "SeedSequence"}
_ALWAYS_ALLOWED = {"Generator"}


def _global_random_calls(source: str) -> list[int]:
    """Return the lines that call a ``numpy.random`` module function or import one by name.

    Allowed: ``Generator(...)`` and the constructors ``default_rng``, ``PCG64`` and
    ``SeedSequence`` with at least one argument (the seed). Everything else, such as
    ``np.random.normal(...)`` or ``numpy.random.seed(...)``, draws from or sets global state.
    """
    lines: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "random"
            and isinstance(node.func.value.value, ast.Name)
            and node.func.value.value.id in {"np", "numpy"}
        ):
            name = node.func.attr
            seeded = bool(node.args or node.keywords)
            if name not in _ALWAYS_ALLOWED and not (name in _SEEDED_CONSTRUCTORS and seeded):
                lines.append(node.lineno)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _SEEDED_CONSTRUCTORS
            and not (node.args or node.keywords)
        ) or (
            isinstance(node, ast.ImportFrom)
            and (
                (
                    node.module == "numpy.random"
                    and any(
                        a.name not in _ALWAYS_ALLOWED | _SEEDED_CONSTRUCTORS for a in node.names
                    )
                )
                or (node.module == "numpy" and any(a.name == "random" for a in node.names))
            )
        ):
            lines.append(node.lineno)
    return lines


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("np.random.normal(0, 1)", [1]),
        ("numpy.random.seed(1)", [1]),
        ("x = 1\nnp.random.rand()", [2]),
        ("np.random.default_rng()", [1]),
        ("numpy.random.PCG64()", [1]),
        ("np.random.SeedSequence()", [1]),
        ("from numpy.random import normal", [1]),
        ("from numpy import random", [1]),
        ("from numpy.random import default_rng\ndefault_rng()", [2]),
        ("from numpy.random import normal, Generator", [1]),
        ("from numpy.random import default_rng, PCG64, SeedSequence", []),
        ("from numpy.random import default_rng\ndefault_rng(3)", []),
        ("np.random.default_rng(3)", []),
        ("np.random.default_rng(seed=3)", []),
        ("np.random.Generator(np.random.PCG64(s))", []),
        ("np.random.SeedSequence([a, b])", []),
        ("from numpy.random import Generator", []),
        ("rng.normal(0, 1)", []),
        ("np.random.default_rng(1).normal(0.0, 2.0, 2000)", []),
        ("def f(rng: np.random.Generator) -> None: ...", []),
    ],
)
def test_the_global_random_scanner_flags_exactly_the_global_calls(
    source: str, expected: list[int]
) -> None:
    assert _global_random_calls(source) == expected


def test_no_source_module_calls_a_numpy_random_module_function() -> None:
    files = sorted(SRC.rglob("*.py"))
    assert len(files) > 50
    offenders = [
        f"{path.relative_to(SRC)}:{line}"
        for path in files
        for line in _global_random_calls(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
